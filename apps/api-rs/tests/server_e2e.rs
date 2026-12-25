//! End-to-end checks of the real `anygpt-api` binary (`server.ts` port): it is started
//! with `NODE_ENV=test` over a temp data dir and an axum mock of the OpenAI API, then
//! exercised over HTTP and WebSocket:
//! - health routes (`/healthz`, `/livez`, `/readyz` and the `/api/*` aliases) and the
//!   instance-id header;
//! - the 404 handler's JSON shape;
//! - `/ws`: ping before auth, the unauthenticated rate limit, bad and good auth,
//!   `chat.completions` (plain and streaming) against the mock;
//! - draining: SIGTERM while a slow request is in flight -> 503 + `Retry-After` for new
//!   requests, `/readyz` 503, the in-flight request still completes, the process exits
//!   0, and the token usage recorded during the run was flushed to keys.json;
//! - `/ws` with Redis: the tier limit is enforced fleet-wide through the shared
//!   counters and admits exactly `rpm` messages per window (skipped without
//!   `/usr/bin/redis-server`).

use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::State;
use axum::http::Uri;
use axum::response::Response as AxumResponse;
use bytes::Bytes;
use futures::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio_tungstenite::tungstenite::Message;

const API_KEY: &str = "e2e-test-key-0123456789abcdef";
const API_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../api");

#[derive(Default)]
struct MockState {
    chat_calls: AtomicUsize,
}

async fn mock_handler(State(st): State<Arc<MockState>>, uri: Uri, body: Bytes) -> AxumResponse {
    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    if !uri.path().ends_with("/chat/completions") {
        return AxumResponse::builder().status(404).body(Body::from("{}")).unwrap();
    }
    st.chat_calls.fetch_add(1, Ordering::SeqCst);
    let model = parsed.get("model").and_then(Value::as_str).unwrap_or("").to_string();
    if model == "slow-model" {
        tokio::time::sleep(Duration::from_millis(2500)).await;
    }
    if parsed.get("stream") == Some(&Value::Bool(true)) {
        let chunks = vec![
            format!("data: {}\n\n", json!({"id": "c1", "object": "chat.completion.chunk", "model": model, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello"}, "finish_reason": null}]})),
            format!("data: {}\n\n", json!({"id": "c1", "object": "chat.completion.chunk", "model": model, "choices": [{"index": 0, "delta": {"content": " from mock"}, "finish_reason": null}]})),
            format!("data: {}\n\n", json!({"id": "c1", "object": "chat.completion.chunk", "model": model, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}})),
            "data: [DONE]\n\n".to_string(),
        ];
        let stream = futures::stream::iter(chunks).then(|c| async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            Ok::<Bytes, Infallible>(Bytes::from(c))
        });
        return AxumResponse::builder().status(200).header("content-type", "text/event-stream").body(Body::from_stream(stream)).unwrap();
    }
    let body = json!({
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello from mock"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9},
    });
    AxumResponse::builder().status(200).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()
}

async fn start_mock() -> (String, Arc<MockState>) {
    let st = Arc::new(MockState::default());
    let app = axum::Router::new().fallback(mock_handler).with_state(st.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (format!("http://{addr}"), st)
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn write_data(dir: &Path, base: &str) {
    let models_map = |ids: &[&str]| -> serde_json::Map<String, Value> { ids.iter().map(|m| (m.to_string(), json!({"id": m}))).collect() };
    let providers = json!([{
        "id": "openai-mock",
        "apiKey": "prov-key-mock",
        "provider_url": format!("{base}/v1"),
        "models": models_map(&["gpt-4o-mini", "slow-model"]),
        "provider_score": 50,
        "disabled": false,
    }]);
    let model = |id: &str| json!({"id": id, "object": "model", "owned_by": "openai", "providers": 1, "capabilities": ["text"]});
    let models = json!({"object": "list", "data": [model("gpt-4o-mini"), model("slow-model")]});
    let keys = json!({ API_KEY: {"userId": "e2e-user", "role": "user", "tier": "enterprise", "tokenUsage": 0, "requestCount": 0} });
    std::fs::write(dir.join("providers.json"), serde_json::to_string_pretty(&providers).unwrap()).unwrap();
    std::fs::write(dir.join("models.json"), serde_json::to_string_pretty(&models).unwrap()).unwrap();
    std::fs::write(dir.join("keys.json"), serde_json::to_string_pretty(&keys).unwrap()).unwrap();
    for f in ["tiers.json", "providers.schema.json", "models.schema.json"] {
        std::fs::copy(Path::new(API_DIR).join(f), dir.join(f)).unwrap();
    }
}

struct ServerProc {
    child: Child,
    port: u16,
    log: PathBuf,
}

impl Drop for ServerProc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn spawn_server(dir: &Path, port: u16) -> ServerProc {
    spawn_server_with(dir, port, &[])
}

fn spawn_server_with(dir: &Path, port: u16, extra_env: &[(&str, String)]) -> ServerProc {
    let log = dir.join("server.log");
    let out = std::fs::File::create(&log).unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_anygpt-api"));
    cmd.env_clear();
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    let child = cmd
        .current_dir(dir)
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", dir)
        .env("NODE_ENV", "test")
        .env("PORT", port.to_string())
        .env("HOST", "127.0.0.1")
        .env("API_PROVIDERS_FILE", dir.join("providers.json"))
        .env("API_KEYS_FILE", dir.join("keys.json"))
        .env("API_MODELS_FILE", dir.join("models.json"))
        .env("API_TIERS_FILE", dir.join("tiers.json"))
        .env("DATA_TMP_DIR", dir.join(".tmp"))
        .env("ANYGPT_LOG_DIR", dir.join("logs"))
        .env("ANYGPT_RUNTIME_DIR", dir.join("run"))
        .env("DATA_SOURCE_PREFERENCE", "filesystem")
        .env("SKIP_ADMIN_KEY_SYNC", "1")
        .env("DISABLE_MODEL_SYNC", "1")
        .env("SHUTDOWN_GRACE_MS", "8000")
        // Long debounce: only the shutdown flush can get usage into keys.json.
        .env("KEYS_FS_SYNC_INTERVAL_MS", "600000")
        .env("API_KEY_HASH_SECRET", "e2e-secret")
        .env("RUST_LOG", "info")
        .stdout(Stdio::from(out.try_clone().unwrap()))
        .stderr(Stdio::from(out))
        .spawn()
        .expect("spawn anygpt-api");
    ServerProc { child, port, log }
}

async fn wait_ready(client: &reqwest::Client, srv: &mut ServerProc) {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if let Ok(Some(status)) = srv.child.try_wait() {
            panic!("server exited early ({status}):\n{}", std::fs::read_to_string(&srv.log).unwrap_or_default());
        }
        if let Ok(r) = client.get(format!("http://127.0.0.1:{}/readyz", srv.port)).send().await {
            if r.status() == 200 {
                return;
            }
        }
        assert!(Instant::now() < deadline, "server not ready:\n{}", std::fs::read_to_string(&srv.log).unwrap_or_default());
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

async fn get_json(client: &reqwest::Client, url: &str) -> (u16, reqwest::header::HeaderMap, Value) {
    let r = client.get(url).send().await.unwrap();
    let status = r.status().as_u16();
    let headers = r.headers().clone();
    let body: Value = serde_json::from_slice(&r.bytes().await.unwrap()).unwrap_or(Value::Null);
    (status, headers, body)
}

type Ws = tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn ws_send(ws: &mut Ws, v: Value) {
    ws.send(Message::Text(v.to_string())).await.unwrap();
}

async fn ws_recv(ws: &mut Ws) -> Value {
    loop {
        let msg = tokio::time::timeout(Duration::from_secs(20), ws.next()).await.expect("ws message in time").expect("ws open").unwrap();
        match msg {
            Message::Text(t) => return serde_json::from_str(&t).unwrap(),
            Message::Binary(b) => return serde_json::from_slice(&b).unwrap(),
            _ => continue,
        }
    }
}

/// Collect messages until a `chat.complete` / `error`.
async fn ws_collect_chat(ws: &mut Ws) -> Vec<Value> {
    let mut out = Vec::new();
    loop {
        let v = ws_recv(ws).await;
        let done = matches!(v.get("type").and_then(Value::as_str), Some("chat.complete") | Some("error"));
        out.push(v);
        if done {
            return out;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn server_binary_end_to_end() {
    let (base, mock) = start_mock().await;
    let dir = tempfile::tempdir().unwrap();
    write_data(dir.path(), &base);
    let port = free_port();
    let mut srv = spawn_server(dir.path(), port);
    let client = reqwest::Client::builder().timeout(Duration::from_secs(30)).build().unwrap();
    wait_ready(&client, &mut srv).await;
    let url = |p: &str| format!("http://127.0.0.1:{port}{p}");

    // --- health routes
    for path in ["/healthz", "/livez", "/readyz", "/api/healthz", "/api/livez", "/api/readyz"] {
        let (status, headers, body) = get_json(&client, &url(path)).await;
        assert_eq!(status, 200, "{path}: {body}");
        assert_eq!(body["ok"], true, "{path}");
        assert_eq!(body["port"], port, "{path}");
        assert_eq!(body["ready"], true, "{path}");
        assert_eq!(body["draining"], false, "{path}");
        assert!(body["instanceId"].as_str().is_some_and(|s| !s.is_empty()), "{path}");
        assert!(body["uptimeSeconds"].is_u64(), "{path}");
        assert!(body["timestamp"].as_str().is_some(), "{path}");
        let keys: Vec<&str> = body.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(keys, ["ok", "instanceId", "port", "ready", "draining", "activeRequests", "uptimeSeconds", "timestamp"]);
        assert_eq!(headers.get("x-anygpt-instance-id").and_then(|v| v.to_str().ok()), body["instanceId"].as_str(), "{path}");
    }

    // --- 404 shape
    let (status, headers, body) = get_json(&client, &url("/definitely/not/here")).await;
    assert_eq!(status, 404);
    let request_id = headers.get("x-request-id").and_then(|v| v.to_str().ok()).unwrap().to_string();
    assert_eq!(body["error"], format!("Not Found (error_id: {request_id})"));
    assert_eq!(body["message"], "Not Found: The requested resource '/definitely/not/here' was not found on this server.");
    assert_eq!(body["error_id"], request_id);
    assert!(body["timestamp"].as_str().is_some());

    // Routers mounted: openapi + models.
    let (status, _, body) = get_json(&client, &url("/openapi.json")).await;
    assert_eq!(status, 200);
    assert!(body.get("openapi").is_some());
    let (status, _, body) = get_json(&client, &url("/v1/models")).await;
    assert_eq!(status, 200, "{body}");
    assert!(body["data"].as_array().unwrap().iter().any(|m| m["id"] == "gpt-4o-mini"));

    // --- /ws
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://127.0.0.1:{port}/ws")).await.expect("ws connect");
    ws_send(&mut ws, json!({"type": "ping"})).await;
    assert_eq!(ws_recv(&mut ws).await, json!({"type": "pong"}));
    // Unauthenticated: 1 message per second.
    ws_send(&mut ws, json!({"type": "ping"})).await;
    assert_eq!(ws_recv(&mut ws).await, json!({"type": "error", "code": "rate_limited", "message": "Rate limit exceeded"}));
    tokio::time::sleep(Duration::from_millis(1100)).await;
    ws_send(&mut ws, json!({"type": "chat.completions", "model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]})).await;
    assert_eq!(ws_recv(&mut ws).await["code"], "auth_required");
    tokio::time::sleep(Duration::from_millis(1100)).await;
    ws_send(&mut ws, json!({"type": "auth", "apiKey": "not-a-real-key"})).await;
    let v = ws_recv(&mut ws).await;
    assert_eq!(v["type"], "error");
    assert_eq!(v["code"], "auth");
    assert_eq!(v["message"], "API key not found.");
    tokio::time::sleep(Duration::from_millis(1100)).await;
    ws_send(&mut ws, json!({"type": "auth", "apiKey": API_KEY})).await;
    assert_eq!(ws_recv(&mut ws).await, json!({"type": "auth.ok", "tier": "enterprise", "role": "user"}));
    ws_send(&mut ws, json!({"type": "auth", "apiKey": API_KEY})).await;
    assert_eq!(ws_recv(&mut ws).await, json!({"type": "auth.ok", "already": true}));
    ws_send(&mut ws, json!({"type": "bogus"})).await;
    assert_eq!(ws_recv(&mut ws).await["code"], "unknown_type");
    ws.send(Message::Text("{not json".into())).await.unwrap();
    assert_eq!(ws_recv(&mut ws).await, json!({"type": "error", "code": "bad_json", "message": "Invalid JSON payload"}));
    ws_send(&mut ws, json!({"type": "chat.completions", "model": "gpt-4o-mini", "messages": [], "requestId": "bad1"})).await;
    assert_eq!(
        ws_recv(&mut ws).await,
        json!({"type": "error", "code": "bad_request", "message": "model and messages[] required", "requestId": "bad1"})
    );

    // Non-streaming chat.
    ws_send(&mut ws, json!({"type": "chat.completions", "model": "gpt-4o-mini", "requestId": "r1", "messages": [{"role": "user", "content": "Say hello"}]})).await;
    let msgs = ws_collect_chat(&mut ws).await;
    assert_eq!(msgs[0], json!({"type": "chat.start", "requestId": "r1"}), "{msgs:?}");
    let done = msgs.last().unwrap();
    assert_eq!(done["type"], "chat.complete", "{msgs:?}");
    assert_eq!(done["requestId"], "r1");
    assert_eq!(done["providerId"], "openai-mock");
    assert_eq!(done["response"]["id"], "chatcmpl-r1");
    assert_eq!(done["response"]["object"], "chat.completion");
    assert_eq!(done["response"]["model"], "gpt-4o-mini");
    assert_eq!(done["response"]["choices"][0]["message"]["content"], "Hello from mock");
    assert_eq!(done["response"]["choices"][0]["finish_reason"], "stop");
    assert!(done["response"]["usage"]["total_tokens"].as_f64().unwrap() > 0.0);
    assert!(done["latencyMs"].is_i64() || done["latencyMs"].is_u64());

    // Streaming chat.
    ws_send(&mut ws, json!({"type": "chat.completions", "model": "gpt-4o-mini", "requestId": "r2", "stream": true, "messages": [{"role": "user", "content": "Stream hello"}]})).await;
    let msgs = ws_collect_chat(&mut ws).await;
    assert_eq!(msgs[0]["type"], "chat.start");
    let chunks: Vec<&Value> = msgs.iter().filter(|m| m["object"] == "chat.completion.chunk").collect();
    assert!(!chunks.is_empty(), "{msgs:?}");
    let streamed: String = chunks.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(streamed, "Hello from mock", "{msgs:?}");
    assert!(chunks.iter().all(|c| c["id"] == "chatcmpl-r2" && c["model"] == "gpt-4o-mini"));
    let done = msgs.last().unwrap();
    assert_eq!(done["type"], "chat.complete", "{msgs:?}");
    assert_eq!(done["response"]["choices"][0]["message"]["content"], "Hello from mock");
    assert_eq!(done["response"]["choices"][0]["finish_reason"], "stop");
    assert_eq!(done["providerId"], "openai-mock");
    assert!(mock.chat_calls.load(Ordering::SeqCst) >= 2);
    drop(ws);

    // --- draining
    let slow_client = client.clone();
    let slow_url = url("/native/openai/v1/chat/completions");
    let slow = tokio::spawn(async move {
        let r = slow_client
            .post(slow_url)
            .bearer_auth(API_KEY)
            .json(&json!({"model": "slow-model", "messages": [{"role": "user", "content": "slow"}]}))
            .send()
            .await
            .unwrap();
        (r.status().as_u16(), r.text().await.unwrap_or_default())
    });
    // Wait until the slow request is in flight.
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let (_, _, body) = get_json(&client, &url("/healthz")).await;
        if body["activeRequests"].as_u64().unwrap_or(0) >= 1 {
            break;
        }
        assert!(Instant::now() < deadline, "slow request never became active");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    // SAFETY: signalling our own child process.
    unsafe {
        libc::kill(srv.child.id() as libc::pid_t, libc::SIGTERM);
    }
    tokio::time::sleep(Duration::from_millis(300)).await;
    let r = client.get(url("/v1/models")).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 503);
    assert_eq!(r.headers().get("retry-after").and_then(|v| v.to_str().ok()), Some("8"));
    let body: Value = r.json().await.unwrap();
    assert!(body["error"].as_str().unwrap().starts_with("Service Unavailable"));
    assert_eq!(body["message"].as_str().unwrap().split(" (error_id").next().unwrap(), "This API instance is draining for restart. Retry shortly.");
    assert_eq!(body["draining"], true);
    assert_eq!(body["ready"], false);
    let (status, _, body) = get_json(&client, &url("/readyz")).await;
    assert_eq!(status, 503);
    assert_eq!(body["ok"], false);
    assert_eq!(body["draining"], true);
    let (status, _, body) = get_json(&client, &url("/healthz")).await;
    assert_eq!(status, 200);
    assert_eq!(body["draining"], true);

    let (slow_status, slow_body) = slow.await.unwrap();
    assert_eq!(slow_status, 200, "{slow_body}");
    assert!(slow_body.contains("Hello from mock"), "{slow_body}");

    let deadline = Instant::now() + Duration::from_secs(15);
    let status = loop {
        if let Some(s) = srv.child.try_wait().unwrap() {
            break s;
        }
        assert!(Instant::now() < deadline, "server did not exit after SIGTERM:\n{}", std::fs::read_to_string(&srv.log).unwrap_or_default());
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    assert_eq!(status.code(), Some(0), "{}", std::fs::read_to_string(&srv.log).unwrap_or_default());

    // Usage recorded by the WS chats reached keys.json (debounced write flushed on exit).
    let keys: Value = serde_json::from_str(&std::fs::read_to_string(dir.path().join("keys.json")).unwrap()).unwrap();
    let user = &keys[API_KEY];
    assert!(user["requestCount"].as_f64().unwrap_or(0.0) >= 2.0, "{user}");
    assert!(user["tokenUsage"].as_f64().unwrap_or(0.0) > 0.0, "{user}");
    // The launch lock was released.
    assert!(!dir.path().join("run").join(format!("server-launcher.test.{port}.lock.json")).exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn duplicate_launcher_exits_75() {
    let dir = tempfile::tempdir().unwrap();
    let (base, _mock) = start_mock().await;
    write_data(dir.path(), &base);
    let port = free_port();
    let mut first = spawn_server(dir.path(), port);
    let client = reqwest::Client::new();
    wait_ready(&client, &mut first).await;
    let mut second = spawn_server(dir.path(), port);
    let deadline = Instant::now() + Duration::from_secs(20);
    let status = loop {
        if let Some(s) = second.child.try_wait().unwrap() {
            break s;
        }
        assert!(Instant::now() < deadline, "duplicate launcher kept running");
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    assert_eq!(status.code(), Some(75));
}

struct RedisProc {
    child: Child,
    _dir: tempfile::TempDir,
}

impl Drop for RedisProc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn start_redis(port: u16) -> Option<RedisProc> {
    let dir = tempfile::tempdir().ok()?;
    let child = Command::new("/usr/bin/redis-server")
        .args(["--port", &port.to_string(), "--bind", "127.0.0.1", "--save", "", "--appendonly", "no", "--dir"])
        .arg(dir.path())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let proc = RedisProc { child, _dir: dir };
    for _ in 0..100 {
        if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return Some(proc);
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    None
}

/// With Redis the WS tier limit goes through the shared counters, which already
/// include the current message: a tier with `rpm: 3` must admit exactly 3 messages
/// (the TS compared with `>=` and admitted 2).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ws_shared_rate_limit_admits_exactly_the_tier_limit() {
    if !Path::new("/usr/bin/redis-server").exists() {
        eprintln!("redis-server unavailable; skipping");
        return;
    }
    let redis_port = free_port();
    let Some(_redis) = start_redis(redis_port) else {
        eprintln!("redis-server did not start; skipping");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let (base, _mock) = start_mock().await;
    write_data(dir.path(), &base);
    let mut tiers: Value = serde_json::from_str(&std::fs::read_to_string(dir.path().join("tiers.json")).unwrap()).unwrap();
    tiers["ws-e2e-small"] = json!({"rps": 0, "rpm": 3, "rpd": 0, "max_tokens": null, "min_provider_score": 0, "max_provider_score": null});
    std::fs::write(dir.path().join("tiers.json"), serde_json::to_string_pretty(&tiers).unwrap()).unwrap();
    let mut keys: Value = serde_json::from_str(&std::fs::read_to_string(dir.path().join("keys.json")).unwrap()).unwrap();
    keys[API_KEY]["tier"] = json!("ws-e2e-small");
    std::fs::write(dir.path().join("keys.json"), serde_json::to_string_pretty(&keys).unwrap()).unwrap();

    let port = free_port();
    let mut srv = spawn_server_with(
        dir.path(),
        port,
        &[("REDIS_URL", format!("redis://127.0.0.1:{redis_port}")), ("REDIS_DB", "0".into()), ("RATE_LIMIT_HASH_SECRET", "e2e-rate".into())],
    );
    let client = reqwest::Client::new();
    wait_ready(&client, &mut srv).await;
    let log = || std::fs::read_to_string(&srv.log).unwrap_or_default();
    assert!(log().contains("Redis connection is ready"), "server did not use Redis:\n{}", log());

    // Stay clear of a minute boundary so the three pings share one minute bucket.
    while chrono::Utc::now().timestamp() % 60 > 50 {
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://127.0.0.1:{port}/ws")).await.unwrap();
    ws_send(&mut ws, json!({"type": "auth", "apiKey": API_KEY})).await;
    let auth = ws_recv(&mut ws).await;
    assert_eq!(auth["type"], "auth.ok", "{auth}");
    assert_eq!(auth["tier"], "ws-e2e-small");
    let mut replies = Vec::new();
    for _ in 0..4 {
        ws_send(&mut ws, json!({"type": "ping"})).await;
        replies.push(ws_recv(&mut ws).await);
    }
    let pongs = replies.iter().filter(|r| r["type"] == "pong").count();
    assert_eq!(pongs, 3, "{replies:?}");
    assert_eq!(replies[3], json!({"type": "error", "code": "rate_limited", "message": "Rate limit exceeded"}));

    // A second connection with the same key shares the fleet-wide count.
    let (mut ws2, _) = tokio_tungstenite::connect_async(format!("ws://127.0.0.1:{port}/ws")).await.unwrap();
    ws_send(&mut ws2, json!({"type": "auth", "apiKey": API_KEY})).await;
    assert_eq!(ws_recv(&mut ws2).await["type"], "auth.ok");
    ws_send(&mut ws2, json!({"type": "ping"})).await;
    assert_eq!(ws_recv(&mut ws2).await["code"], "rate_limited");
}
