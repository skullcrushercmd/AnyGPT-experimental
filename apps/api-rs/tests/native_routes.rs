//! End-to-end checks of `routes/models.ts`, `routes/openapi.ts` and
//! `routes/nativeProviders.ts` over a real HTTP server (compat server bound on
//! 127.0.0.1), a temp data dir and an axum mock upstream that speaks the OpenAI,
//! Anthropic and Gemini native protocols (JSON + SSE).
//!
//! With `NATIVE_TS_COMPARE=1` (and `bun` on the PATH) the TypeScript server from
//! `apps/api` is started against the same data and mock, and every shared scenario is
//! sent to both servers; status, the relevant headers and the normalized bodies must
//! match (intentional differences are listed at the scenario).

use std::convert::Infallible;
use std::net::TcpListener as StdListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use axum::response::Response as AxumResponse;
use bytes::Bytes;
use futures::StreamExt;
use parking_lot::Mutex;
use serde_json::{json, Value};

use anygpt_api::modules::user_data::generate_user_api_key;
use anygpt_api::routes::models::models_router;
use anygpt_api::routes::native_providers::native_provider_router;
use anygpt_api::routes::openapi::openapi_router;
use anygpt_api::support::compat::{listen, Server, ServerOptions};

// ---------------------------------------------------------------------------
// Mock upstream
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Recorded {
    path: String,
    query: Option<String>,
    headers: HeaderMap,
    body: Bytes,
}

#[derive(Default)]
struct MockState {
    requests: Mutex<Vec<Recorded>>,
    leak_hits: AtomicUsize,
    responses_counter: AtomicUsize,
    slow_dropped: AtomicBool,
    port: AtomicUsize,
}

impl MockState {
    fn last_for(&self, server: &str, path_suffix: &str) -> Option<Recorded> {
        self.requests
            .lock()
            .iter()
            .rev()
            .find(|r| r.path.ends_with(path_suffix) && r.headers.get("x-trace-server").and_then(|v| v.to_str().ok()) == Some(server))
            .cloned()
    }
}

struct DropFlag(Arc<MockState>);
impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.slow_dropped.store(true, Ordering::SeqCst);
    }
}

fn sse_response(chunks: Vec<String>, delay_ms: u64) -> AxumResponse {
    let stream = futures::stream::iter(chunks).then(move |c| async move {
        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
        Ok::<Bytes, Infallible>(Bytes::from(c))
    });
    AxumResponse::builder()
        .status(200)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .header("set-cookie", "upstream=1")
        .header("x-upstream-secret", "s3cret")
        .body(Body::from_stream(stream))
        .unwrap()
}

fn json_response(status: u16, body: Value) -> AxumResponse {
    AxumResponse::builder()
        .status(status)
        .header("content-type", "application/json")
        .header("set-cookie", "upstream=1")
        .header("x-upstream-secret", "s3cret")
        .header("www-authenticate", "Bearer")
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn mock_handler(State(st): State<Arc<MockState>>, method: Method, uri: Uri, headers: HeaderMap, body: Bytes) -> AxumResponse {
    let path = uri.path().to_string();
    st.requests.lock().push(Recorded { path: path.clone(), query: uri.query().map(str::to_string), headers: headers.clone(), body: body.clone() });
    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let stream = parsed.get("stream") == Some(&Value::Bool(true)) || uri.query().is_some_and(|q| q.contains("alt=sse"));
    let tag = path.trim_start_matches('/').split('/').next().unwrap_or("").to_string();

    if path == "/leak" {
        st.leak_hits.fetch_add(1, Ordering::SeqCst);
        return json_response(200, json!({"leaked": true}));
    }
    match tag.as_str() {
        "flaky" => {
            return AxumResponse::builder()
                .status(429)
                .header("retry-after", "1")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"error":{"message":"Rate limit reached for requests"}}"#))
                .unwrap()
        }
        "redirect" => {
            let port = st.port.load(Ordering::SeqCst);
            return AxumResponse::builder().status(302).header("location", format!("http://127.0.0.1:{port}/leak")).body(Body::empty()).unwrap();
        }
        "bad" => return json_response(400, json!({"error": {"message": "secret upstream detail: invalid prompt"}})),
        "slow" => {
            let flag = DropFlag(st.clone());
            let stream = futures::stream::unfold((0u8, flag), |(i, flag)| async move {
                if i == 0 {
                    return Some((Ok::<Bytes, Infallible>(Bytes::from_static(b"data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n")), (1, flag)));
                }
                tokio::time::sleep(Duration::from_secs(30)).await;
                drop(flag);
                None
            });
            return AxumResponse::builder().status(200).header("content-type", "text/event-stream").body(Body::from_stream(stream)).unwrap();
        }
        _ => {}
    }

    if path.ends_with("/chat/completions") && headers.contains_key("x-no-usage") {
        if stream {
            return sse_response(vec!["data: {\"id\":\"c\",\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n".into(), "data: [DONE]\n\n".into()], 0);
        }
        return json_response(200, json!({"id": "c", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": "x"}}]}));
    }
    if path.ends_with("/chat/completions") {
        let model = parsed.get("model").and_then(Value::as_str).unwrap_or("gpt-4o").to_string();
        if stream {
            return sse_response(
                vec![
                    format!("data: {{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"Hel\"}}}}]}}\n\n"),
                    format!("data: {{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"lo\"}}}}]}}\n\n: keep-alive\n\n"),
                    "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"total_tokens\":5}}\n\ndata: [DONE]\n\n".into(),
                ],
                20,
            );
        }
        return json_response(
            200,
            json!({"id": "chatcmpl-1", "object": "chat.completion", "model": model, "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}),
        );
    }
    if path.ends_with("/responses") {
        let n = st.responses_counter.fetch_add(1, Ordering::SeqCst) + 1;
        let id = format!("resp_up_{n}");
        let output = json!([{"type": "message", "id": "msg_1", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": "Hi"}]}]);
        if stream {
            let created = json!({"type": "response.created", "response": {"id": id, "object": "response", "created": 1700000000, "status": "in_progress", "output": []}});
            let delta = json!({"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0, "delta": "Hi"});
            let done = json!({"type": "response.completed", "response": {"id": id, "object": "response", "created": 1700000000, "status": "completed", "output": output, "output_text": "Hi", "usage": {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5}}});
            return sse_response(
                vec![
                    format!("event: response.created\ndata: {created}\n\n"),
                    format!("event: response.output_text.delta\ndata: {delta}\n\n"),
                    format!("event: response.completed\ndata: {done}\n\n"),
                ],
                10,
            );
        }
        return json_response(
            200,
            json!({"id": id, "object": "response", "created": 1700000000, "status": "completed", "model": parsed.get("model"), "output": output, "output_text": "Hi", "usage": {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5}}),
        );
    }
    if path.ends_with("/messages") {
        if stream {
            return sse_response(
                vec![
                    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"usage\":{\"input_tokens\":3,\"output_tokens\":0}}}\n\n".into(),
                    "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n".into(),
                    "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n".into(),
                ],
                10,
            );
        }
        return json_response(
            200,
            json!({"id": "msg_1", "type": "message", "role": "assistant", "model": parsed.get("model"), "content": [{"type": "text", "text": "Hi"}], "usage": {"input_tokens": 3, "output_tokens": 2}}),
        );
    }
    if path.contains(":streamGenerateContent") {
        return sse_response(
            vec![
                "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hi\"}],\"role\":\"model\"}}]}\r\n\r\n".into(),
                "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"!\"}],\"role\":\"model\"},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":2,\"candidatesTokenCount\":3,\"totalTokenCount\":5}}\r\n\r\n".into(),
            ],
            10,
        );
    }
    if path.contains(":generateContent") {
        return json_response(
            200,
            json!({"candidates": [{"content": {"parts": [{"text": "Hi"}], "role": "model"}, "finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 3, "totalTokenCount": 5}}),
        );
    }
    if path.ends_with("/audio/speech") {
        let chunks: Vec<Result<Bytes, Infallible>> = (0..4u8).map(|i| Ok(Bytes::from(vec![i; 64 * 1024]))).collect();
        return AxumResponse::builder()
            .status(200)
            .header("content-type", "audio/mpeg")
            .header("content-disposition", "attachment; filename=speech.mp3")
            .header("set-cookie", "upstream=1")
            .body(Body::from_stream(futures::stream::iter(chunks)))
            .unwrap();
    }
    if method == Method::DELETE {
        return AxumResponse::builder().status(StatusCode::NO_CONTENT).body(Body::empty()).unwrap();
    }
    json_response(404, json!({"error": "not found"}))
}

fn free_port() -> u16 {
    StdListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

async fn wait_for_port(port: u16, timeout: Duration) -> bool {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if tokio::net::TcpStream::connect(("127.0.0.1", port)).await.is_ok() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    false
}

// ---------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------

fn write_fixture(dir: &Path, mock_port: u16) {
    let base = format!("http://127.0.0.1:{mock_port}");
    let provider = |id: &str, url: String, models: &[&str], score: f64| {
        let models: serde_json::Map<String, Value> = models.iter().map(|m| (m.to_string(), json!({"id": m}))).collect();
        json!({"id": id, "apiKey": format!("prov-key-{id}"), "provider_url": url, "models": models, "provider_score": score, "disabled": false})
    };
    let providers = json!([
        provider("openai-flaky", format!("{base}/flaky/v1/chat/completions"), &["gpt-4o"], 100.0),
        provider("openai-main", format!("{base}/main/v1"), &["gpt-4o", "gpt-5.4", "tts-1"], 50.0),
        provider("openai-bad", format!("{base}/bad/v1"), &["gpt-4o-mini"], 10.0),
        provider("anthropic-main", format!("{base}/anth/v1"), &["claude-sonnet-4.5"], 50.0),
        provider("gemini-main", format!("{base}/gem/v1beta"), &["gemini-2.5-flash"], 50.0),
        provider("xai-redirect", format!("{base}/redirect/v1"), &["grok-4"], 50.0),
        provider("deepseek-slow", format!("{base}/slow/v1"), &["deepseek-chat"], 50.0),
    ]);
    let model = |id: &str, owned: &str| json!({"id": id, "object": "model", "owned_by": owned, "providers": 0, "capabilities": ["text"]});
    let models = json!({
        "object": "list",
        "updated_at": "2026-01-01T00:00:00.000Z",
        "data": [
            model("gpt-4o", "openai"),
            model("gpt-5.4", "openai"),
            model("gpt-4o-mini", "openai"),
            model("tts-1", "openai"),
            model("claude-sonnet-4.5", "anthropic"),
            model("gemini-2.5-flash", "google"),
            model("grok-4", "xai"),
            model("deepseek-chat", "deepseek"),
            model("unserved-model", "nobody"),
        ]
    });
    let mut tiers: Value = serde_json::from_str(&std::fs::read_to_string("/home/claude/anygpt-experimental/apps/api/tiers.json").unwrap()).unwrap();
    let mut restricted = tiers["free"].clone();
    restricted["allowed_models"] = json!(["gpt-4o"]);
    tiers["restricted"] = restricted;
    std::fs::write(dir.join("providers.json"), serde_json::to_string_pretty(&providers).unwrap()).unwrap();
    std::fs::write(dir.join("models.json"), serde_json::to_string_pretty(&models).unwrap()).unwrap();
    std::fs::write(dir.join("tiers.json"), serde_json::to_string_pretty(&tiers).unwrap()).unwrap();
    std::fs::write(dir.join("keys.json"), "{}").unwrap();
}

// ---------------------------------------------------------------------------
// HTTP helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Reply {
    status: u16,
    headers: reqwest::header::HeaderMap,
    body: Bytes,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or(Value::Null)
    }
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
    fn header(&self, name: &str) -> Option<String> {
        self.headers.get(name).and_then(|v| v.to_str().ok()).map(str::to_string)
    }
}

#[derive(Clone)]
struct Call {
    method: &'static str,
    path: String,
    headers: Vec<(String, String)>,
    body: Option<Value>,
}

fn call(method: &'static str, path: &str, headers: &[(&str, &str)], body: Option<Value>) -> Call {
    Call { method, path: path.into(), headers: headers.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(), body }
}

async fn send(client: &reqwest::Client, port: u16, server: &str, c: &Call) -> Reply {
    let url = format!("http://127.0.0.1:{port}{}", c.path);
    let mut rb = client.request(reqwest::Method::from_bytes(c.method.as_bytes()).unwrap(), url).header("x-trace-server", server);
    for (k, v) in &c.headers {
        rb = rb.header(k.as_str(), v.as_str());
    }
    if let Some(b) = &c.body {
        rb = rb.header("content-type", "application/json").body(b.to_string());
    }
    let resp = rb.send().await.expect("request");
    let status = resp.status().as_u16();
    let headers = resp.headers().clone();
    let body = resp.bytes().await.unwrap_or_default();
    Reply { status, headers, body }
}

/// Replace values that legitimately differ between runs / servers.
fn normalize_text(s: &str) -> String {
    let re_err = regex::Regex::new(r" ?\(error_id: [^)]*\)").unwrap();
    let re_resp = regex::Regex::new(r"resp_[A-Za-z0-9]{6,}").unwrap();
    let re_ts = regex::Regex::new(r#""(timestamp|provider_counts_updated_at)":"[^"]*""#).unwrap();
    let re_eid = regex::Regex::new(r#""error_id":"[^"]*""#).unwrap();
    let re_id = regex::Regex::new(r#","id":"req_[^"]*""#).unwrap();
    let re_hb = regex::Regex::new(r": heartbeat [^\n]*").unwrap();
    let s = re_err.replace_all(s, "");
    let s = re_resp.replace_all(&s, "resp_X");
    let s = re_ts.replace_all(&s, "\"$1\":\"T\"");
    let s = re_eid.replace_all(&s, "\"error_id\":\"E\"");
    let s = re_id.replace_all(&s, "");
    re_hb.replace_all(&s, ": heartbeat T").into_owned()
}

const COMPARED_HEADERS: &[&str] = &[
    "content-type",
    "cache-control",
    "content-disposition",
    "retry-after",
    "access-control-allow-origin",
    "access-control-allow-methods",
    "access-control-allow-headers",
    "access-control-expose-headers",
    "access-control-max-age",
    "vary",
    "x-anygpt-routed-family",
    "x-anygpt-native-proxy-mode",
    "x-anygpt-models-filtered",
    "x-anygpt-models-truncated",
    "x-anygpt-models-limit",
    "x-anygpt-models-total-before-truncation",
    "x-anygpt-plan",
    "x-anygpt-visible-models",
    "x-anygpt-total-models",
    "x-anygpt-visible-providers",
    "x-anygpt-total-providers",
    "x-anygpt-models-catalog-state",
    "x-anygpt-plan-included",
    "x-anygpt-provider-counts-live",
    "set-cookie",
    "x-upstream-secret",
    "www-authenticate",
];

fn compare(name: &str, rust: &Reply, ts: &Reply) {
    assert_eq!(rust.status, ts.status, "[{name}] status (rust body: {} / ts body: {})", rust.text(), ts.text());
    for h in COMPARED_HEADERS {
        let r = rust.header(h).map(|v| normalize_text(&v));
        // Intentional difference: the TS compat's case-sensitive getHeader made the JSON
        // passthrough set `content-type` twice ("application/json, application/json").
        let t = ts.header(h).map(|v| {
            let v = normalize_text(&v);
            if *h == "content-type" {
                let parts: Vec<&str> = v.split(", ").collect();
                if parts.len() > 1 && parts.iter().all(|p| *p == parts[0]) {
                    return parts[0].to_string();
                }
            }
            v
        });
        assert_eq!(r, t, "[{name}] header {h}");
    }
    let (rb, tb) = (normalize_text(&rust.text()), normalize_text(&ts.text()));
    // JSON bodies compare structurally (key order and spacing included via the text when
    // both parse to the same value); SSE / raw compare as text.
    match (serde_json::from_str::<Value>(&rb), serde_json::from_str::<Value>(&tb)) {
        (Ok(a), Ok(b)) => assert_eq!(a, b, "[{name}] json body"),
        _ => assert_eq!(rb, tb, "[{name}] body"),
    }
}

fn start_ts_server(dir: &Path, port: u16) -> Option<std::process::Child> {
    if std::env::var("NATIVE_TS_COMPARE").ok().as_deref() != Some("1") {
        return None;
    }
    let api_dir = PathBuf::from("/home/claude/anygpt-experimental/apps/api");
    let log = std::fs::File::create(dir.join("ts-server.log")).ok()?;
    let child = std::process::Command::new("bun")
        .arg("run")
        .arg("server.bun.ts")
        .current_dir(&api_dir)
        .env("NODE_ENV", "test")
        .env("PORT", port.to_string())
        .env("DATA_SOURCE_PREFERENCE", "filesystem")
        .env("API_PROVIDERS_FILE", dir.join("providers.json"))
        .env("API_KEYS_FILE", dir.join("keys.json"))
        .env("API_MODELS_FILE", dir.join("models.json"))
        .env("API_TIERS_FILE", dir.join("tiers.json"))
        .env("CLUSTER_WORKERS", "0")
        .env("PORT_RETRY_COUNT", "0")
        .env("REDIS_URL", "")
        .env("SKIP_ADMIN_KEY_SYNC", "1")
        .env("SKIP_INITIAL_ADMIN_KEY_CHECK", "1")
        .env("ERROR_LOG_TO_REDIS", "false")
        .env("MODELS_LIVE_POLL_MS", "500")
        .env("ENABLE_DEBUG_IP_ROUTE", "1")
        .env("API_KEY_HASH_SECRET", "native-routes-test-secret")
        .env("ANYGPT_LOG_DIR", dir.join("ts-logs"))
        .stdout(log.try_clone().ok()?)
        .stderr(log)
        .spawn()
        .ok()?;
    Some(child)
}

// ---------------------------------------------------------------------------
// The test
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn native_models_and_openapi_routes_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let dir_path = dir.path().to_path_buf();

    let mock_state = Arc::new(MockState::default());
    let mock_port = free_port();
    mock_state.port.store(mock_port as usize, Ordering::SeqCst);
    let app = axum::Router::new().fallback(mock_handler).with_state(mock_state.clone());
    let mock_listener = tokio::net::TcpListener::bind(("127.0.0.1", mock_port)).await.unwrap();
    tokio::spawn(async move { axum::serve(mock_listener, app).await.unwrap() });

    write_fixture(&dir_path, mock_port);
    for (var, name) in [("API_KEYS_FILE", "keys.json"), ("API_PROVIDERS_FILE", "providers.json"), ("API_MODELS_FILE", "models.json"), ("API_TIERS_FILE", "tiers.json")] {
        std::env::set_var(var, dir_path.join(name));
    }
    std::env::set_var("DATA_SOURCE_PREFERENCE", "filesystem");
    std::env::set_var("DATA_TMP_DIR", dir_path.join(".tmp"));
    std::env::set_var("ANYGPT_LOG_DIR", dir_path.join("logs"));
    std::env::set_var("API_KEY_HASH_SECRET", "native-routes-test-secret");
    std::env::set_var("MODELS_LIVE_POLL_MS", "500");
    std::env::set_var("NATIVE_UPSTREAM_IDLE_TIMEOUT_MS", "2000");
    std::env::set_var("HOST", "127.0.0.1");
    std::env::set_var("ENABLE_DEBUG_IP_ROUTE", "1");
    std::env::set_var("LOG_LEVEL", std::env::var("LOG_LEVEL").unwrap_or_else(|_| "info".into()));
    std::env::remove_var("REDIS_URL");

    let key = generate_user_api_key("native-user", None, None).await.unwrap();
    let restricted_key = generate_user_api_key("native-restricted", None, Some("restricted")).await.unwrap();
    let enterprise_key = generate_user_api_key("native-enterprise", None, Some("enterprise")).await.unwrap();
    let admin_key = anygpt_api::modules::user_data::generate_admin_api_key("native-admin").await.unwrap();
    anygpt_api::modules::data_manager::data_manager().flush_pending_writes().await;

    let mut server = Server::new(ServerOptions::default());
    server.mount("/", openapi_router());
    server.mount("/api", openapi_router());
    server.mount("/api", models_router());
    server.mount("/", models_router());
    server.mount("/native/openai", models_router());
    server.mount("/native", native_provider_router());
    let rust_port = free_port();
    tokio::spawn(listen(server.compile(), rust_port, std::future::pending()));
    assert!(wait_for_port(rust_port, Duration::from_secs(10)).await);

    let ts_port = free_port();
    let mut ts_child = start_ts_server(&dir_path, ts_port);
    let ts_ready = match &ts_child {
        Some(_) => {
            let ok = wait_for_port(ts_port, Duration::from_secs(90)).await;
            assert!(ok, "TS server did not start; see {}", dir_path.join("ts-server.log").display());
            // Routers are registered after startup data initialization.
            let client = reqwest::Client::new();
            let start = Instant::now();
            loop {
                let r = client.get(format!("http://127.0.0.1:{ts_port}/openapi.json")).send().await;
                if r.map(|r| r.status().as_u16() == 200).unwrap_or(false) || start.elapsed() > Duration::from_secs(60) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
            true
        }
        None => false,
    };

    let client = reqwest::Client::builder().redirect(reqwest::redirect::Policy::none()).build().unwrap();
    let bearer = format!("Bearer {key}");
    let restricted_bearer = format!("Bearer {restricted_key}");
    let auth: &[(&str, &str)] = &[("authorization", bearer.as_str())];
    let admin_bearer = format!("Bearer {admin_key}");
    let query_key_path = format!("/native/openai/v1/chat/completions?api_key={key}&foo=1");

    // Shared scenarios: (name, call). Sent to Rust, and to TS when enabled.
    let scenarios: Vec<(&str, Call)> = vec![
        ("openapi", call("GET", "/openapi.json", &[], None)),
        ("debug-ip-missing-key", call("GET", "/debug/ip", &[], None)),
        ("debug-ip-user-key", call("GET", "/debug/ip", auth, None)),
        ("debug-ip-admin", call("GET", "/api/debug/ip", &[("authorization", admin_bearer.as_str()), ("x-forwarded-for", "203.0.113.9")], None)),
        ("openapi-api", call("GET", "/api/openapi.json", &[], None)),
        ("models-public", call("GET", "/v1/models", &[("origin", "https://app.test")], None)),
        ("models-alias", call("GET", "/v1/chat/completions/models", &[], None)),
        ("models-keyed", call("GET", "/v1/models?include_plan=1", auth, None)),
        ("models-bad-key", call("GET", "/v1/models", &[("authorization", "Bearer nope-not-a-key")], None)),
        ("models-preflight", call("OPTIONS", "/v1/models", &[("origin", "https://app.test"), ("access-control-request-headers", "X-Custom, authorization, x-custom")], None)),
        ("native-openai-models-alias", call("GET", "/native/openai/v1/models", &[], None)),
        ("native-gemini-models", call("GET", "/native/gemini/models?limit=1", auth, None)),
        ("native-preflight", call("OPTIONS", "/native/openai/v1/chat/completions", &[("origin", "https://x.test")], None)),
        ("native-missing-key", call("POST", "/native/openai/v1/chat/completions", &[], Some(json!({"model": "gpt-4o", "messages": []})))),
        ("native-bad-key", call("POST", "/native/openai/v1/chat/completions", &[("authorization", "Bearer nope-not-a-key")], Some(json!({"model": "gpt-4o"})))),
        ("native-unknown-family", call("POST", "/native/llama/v1/chat/completions", auth, Some(json!({"model": "gpt-4o"})))),
        (
            "native-openai-chat-failover",
            call(
                "POST",
                "/native/openai/v1/chat/completions",
                &[("authorization", bearer.as_str()), ("cookie", "sid=abc"), ("api-key", "client-key"), ("x-forwarded-for", "9.9.9.9")],
                Some(json!({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})),
            ),
        ),
        (
            "native-openai-chat-sse",
            call("POST", "/native/openai/v1/chat/completions", auth, Some(json!({"model": "gpt-4o", "stream": true, "messages": [{"role": "user", "content": "hi"}]}))),
        ),
        ("native-openai-bad-request", call("POST", "/native/openai/v1/chat/completions", auth, Some(json!({"model": "gpt-4o-mini", "messages": []})))),
        ("native-no-provider", call("POST", "/native/openai/v1/chat/completions", auth, Some(json!({"model": "unserved-model"})))),
        (
            "native-anthropic-json",
            call(
                "POST",
                "/native/claude/v1/messages",
                &[("x-api-key", key.as_str()), ("anthropic-beta", "tools-1")],
                Some(json!({"model": "claude-sonnet-4.5", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]})),
            ),
        ),
        (
            "native-anthropic-sse",
            call("POST", "/native/anthropic/v1/messages", auth, Some(json!({"model": "claude-sonnet-4.5", "stream": true, "messages": []}))),
        ),
        (
            "native-gemini-json",
            call("POST", "/native/gemini/v1beta/models/gemini-2.5-flash:generateContent?key=client-key", &[("x-goog-api-key", key.as_str())], Some(json!({"contents": []}))),
        ),
        (
            "native-gemini-sse",
            call("POST", "/native/google/models/gemini-2.5-flash:streamGenerateContent?alt=sse", auth, Some(json!({"contents": []}))),
        ),
        (
            "native-auto-anthropic",
            call("POST", "/native/auto/v1/messages", auth, Some(json!({"model": "claude-sonnet-4.5", "messages": []}))),
        ),
        ("native-auto-no-model", call("POST", "/native/auto/v9/unknown", auth, Some(json!({"x": 1})))),
        ("native-auto-path-only", call("GET", "/native/mutual/models", auth, None)),
        (
            "native-restricted-model",
            call("POST", "/native/anthropic/v1/messages", &[("authorization", restricted_bearer.as_str())], Some(json!({"model": "claude-sonnet-4.5"}))),
        ),
        ("native-openai-query-key", call("POST", &query_key_path, auth, Some(json!({"model": "gpt-4o", "messages": []})))),
        ("native-delete-204", call("DELETE", "/native/openai/v1/files/file-1", auth, None)),
        ("native-audio-binary", call("POST", "/native/openai/v1/audio/speech", auth, Some(json!({"model": "tts-1", "input": "hi"})))),
        ("native-responses-json", call("POST", "/native/openai/v1/responses", auth, Some(json!({"model": "gpt-5.4", "input": "hello"})))),
        ("native-responses-sse", call("POST", "/native/openai/v1/responses", auth, Some(json!({"model": "gpt-5.4", "input": "hello", "stream": true})))),
        (
            "native-responses-bad-input",
            call("POST", "/native/openai/v1/responses", auth, Some(json!({"model": "gpt-5.4", "input": 5}))),
        ),
        (
            "native-responses-unknown-previous",
            call("POST", "/native/openai/v1/responses", auth, Some(json!({"model": "gpt-5.4", "input": "x", "previous_response_id": "resp_doesnotexist"}))),
        ),
    ];

    for (name, c) in &scenarios {
        let rust = send(&client, rust_port, "rust", c).await;
        // Rust-side expectations.
        match *name {
            "openapi" | "openapi-api" => {
                assert_eq!(rust.status, 200);
                assert_eq!(rust.header("cache-control").as_deref(), Some("public, max-age=60"));
                assert!(rust.json().get("paths").is_some());
            }
            "debug-ip-missing-key" => assert_eq!(rust.status, 401),
            "debug-ip-user-key" => assert_eq!(rust.status, 403),
            "debug-ip-admin" => {
                assert_eq!(rust.status, 200, "{}", rust.text());
                assert_eq!(rust.json()["xForwardedFor"], "203.0.113.9");
                assert_eq!(rust.header("cache-control").as_deref(), Some("no-store"));
            }
            "models-public" => {
                assert_eq!(rust.status, 200, "{}", rust.text());
                assert_eq!(rust.header("access-control-allow-origin").as_deref(), Some("https://app.test"));
                assert_eq!(rust.header("x-anygpt-provider-counts-live").as_deref(), Some("1"));
                assert_eq!(rust.json()["provider_counts_live"], true);
                let ids: Vec<String> = rust.json()["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap().to_string()).collect();
                assert!(ids.contains(&"gpt-4o".to_string()));
            }
            "models-keyed" => {
                assert_eq!(rust.status, 200, "{}", rust.text());
                assert_eq!(rust.header("x-anygpt-plan").as_deref(), Some("free"));
                assert_eq!(rust.header("x-anygpt-plan-included").as_deref(), Some("1"));
                assert_eq!(rust.json()["plan"]["id"], "free");
            }
            "models-bad-key" => {
                assert_eq!(rust.status, 401);
                assert!(rust.json()["error"].as_str().unwrap().starts_with("Unauthorized"));
            }
            "models-preflight" => {
                assert_eq!(rust.status, 204);
                assert_eq!(rust.header("access-control-allow-headers").as_deref(), Some("X-Custom, authorization"));
            }
            "native-gemini-models" => {
                assert_eq!(rust.status, 200, "{}", rust.text());
                assert_eq!(rust.header("x-anygpt-routed-family").as_deref(), Some("gemini"));
                let data = rust.json()["data"].as_array().unwrap().clone();
                assert_eq!(data.len(), 1);
                assert_eq!(data[0]["id"], "gemini-2.5-flash");
            }
            "native-preflight" => {
                assert_eq!(rust.status, 204);
                assert_eq!(rust.header("access-control-allow-methods").as_deref(), Some("GET, HEAD, POST, PUT, PATCH, DELETE, OPTIONS"));
            }
            "native-missing-key" => {
                assert_eq!(rust.status, 401);
                assert!(rust.json()["error"].as_str().unwrap().starts_with("Authentication or configuration failed"));
            }
            "native-bad-key" => assert_eq!(rust.status, 401),
            "native-unknown-family" => {
                assert_eq!(rust.status, 404);
                assert!(rust.json()["error"].as_str().unwrap().starts_with("Unsupported native provider family 'llama'."));
            }
            "native-openai-chat-failover" => {
                assert_eq!(rust.status, 200, "{}", rust.text());
                assert_eq!(rust.json()["choices"][0]["message"]["content"], "Hello");
                assert_eq!(rust.header("x-anygpt-native-proxy-mode").as_deref(), Some("strict-passthrough"));
                assert!(rust.header("set-cookie").is_none() && rust.header("x-upstream-secret").is_none() && rust.header("www-authenticate").is_none());
                let flaky = mock_state.last_for("rust", "/flaky/v1/chat/completions").expect("flaky attempt");
                assert_eq!(flaky.headers.get("authorization").unwrap(), "Bearer prov-key-openai-flaky");
                let main = mock_state.last_for("rust", "/main/v1/chat/completions").expect("failover attempt");
                assert_eq!(main.headers.get("authorization").unwrap(), "Bearer prov-key-openai-main");
                for blocked in ["cookie", "api-key", "x-forwarded-for", "x-api-key"] {
                    assert!(main.headers.get(blocked).is_none(), "{blocked} forwarded upstream");
                }
                assert_eq!(serde_json::from_slice::<Value>(&main.body).unwrap(), c.body.clone().unwrap());
            }
            "native-openai-chat-sse" => {
                assert_eq!(rust.status, 200);
                assert_eq!(rust.header("content-type").as_deref(), Some("text/event-stream"));
                let text = rust.text();
                assert!(text.starts_with("data: {\"id\":\"chatcmpl-1\""), "{text}");
                assert!(text.contains(": keep-alive\n\n") && text.ends_with("data: [DONE]\n\n"), "raw SSE bytes are relayed as-is: {text}");
                let rec = mock_state.last_for("rust", "/main/v1/chat/completions").unwrap();
                // The client's own Accept (reqwest sends */*) is kept; text/event-stream is only
                // added when the client sent none.
                assert_eq!(rec.headers.get("accept").unwrap(), "*/*");
            }
            "native-openai-bad-request" => {
                assert_eq!(rust.status, 400);
                let err = rust.json()["error"].as_str().unwrap().to_string();
                assert!(err.starts_with("openai native request failed at the upstream provider."), "{err}");
                assert!(!rust.text().contains("secret upstream detail"));
            }
            "native-openai-query-key" => {
                assert_eq!(rust.status, 200, "{}", rust.text());
                let rec = mock_state.last_for("rust", "/main/v1/chat/completions").unwrap();
                assert_eq!(rec.query.as_deref(), Some("foo=1"), "client key forwarded in the query");
            }
            "native-delete-204" => assert_eq!(rust.status, 204),
            "native-no-provider" => {
                assert_eq!(rust.status, 404);
                assert!(rust.json()["error"].as_str().unwrap().starts_with("No active openai-compatible provider is available for model 'unserved-model'."));
            }
            "native-anthropic-json" => {
                assert_eq!(rust.status, 200, "{}", rust.text());
                let rec = mock_state.last_for("rust", "/anth/v1/messages").unwrap();
                assert_eq!(rec.headers.get("x-api-key").unwrap(), "prov-key-anthropic-main");
                assert_eq!(rec.headers.get("anthropic-version").unwrap(), "2023-06-01");
                assert_eq!(rec.headers.get("anthropic-beta").unwrap(), "tools-1");
                assert!(rec.headers.get("authorization").is_none());
            }
            "native-anthropic-sse" => {
                assert_eq!(rust.status, 200);
                assert!(rust.text().contains("event: message_stop"));
            }
            "native-gemini-json" => {
                assert_eq!(rust.status, 200, "{}", rust.text());
                let rec = mock_state.last_for("rust", ":generateContent").unwrap();
                assert_eq!(rec.path, "/gem/v1beta/models/gemini-2.5-flash:generateContent");
                assert_eq!(rec.query.as_deref(), Some("key=prov-key-gemini-main"));
                assert!(rec.headers.get("x-goog-api-key").is_none());
            }
            "native-gemini-sse" => {
                assert_eq!(rust.status, 200);
                let rec = mock_state.last_for("rust", ":streamGenerateContent").unwrap();
                assert_eq!(rec.query.as_deref(), Some("alt=sse&key=prov-key-gemini-main"));
                assert!(rust.text().contains("\"totalTokenCount\":5"));
            }
            "native-auto-anthropic" => {
                assert_eq!(rust.status, 200, "{}", rust.text());
                assert_eq!(rust.header("x-anygpt-routed-family").as_deref(), Some("anthropic"));
            }
            "native-auto-no-model" => assert_eq!(rust.status, 400),
            "native-auto-path-only" => {
                assert_eq!(rust.status, 200, "{}", rust.text());
                assert_eq!(rust.header("x-anygpt-routed-family").as_deref(), Some("openai"));
            }
            "native-restricted-model" => {
                assert_eq!(rust.status, 403, "{}", rust.text());
                assert_eq!(rust.json()["error"]["code"], "model_not_allowed");
            }
            "native-audio-binary" => {
                assert_eq!(rust.status, 200, "{}", rust.text());
                assert_eq!(rust.body.len(), 4 * 64 * 1024);
                assert_eq!(rust.header("content-type").as_deref(), Some("audio/mpeg"));
                assert_eq!(rust.header("content-disposition").as_deref(), Some("attachment; filename=speech.mp3"));
                assert!(rust.header("set-cookie").is_none());
            }
            "native-responses-json" => {
                assert_eq!(rust.status, 200, "{}", rust.text());
                let body = rust.json();
                let id = body["id"].as_str().unwrap();
                assert!(id.starts_with("resp_") && !id.starts_with("resp_up_"), "{id}");
            }
            "native-responses-sse" => {
                assert_eq!(rust.status, 200);
                let text = rust.text();
                assert!(!text.contains("resp_up_"), "upstream id leaked: {text}");
                assert!(text.contains("event: response.completed\ndata: "));
            }
            "native-responses-bad-input" => {
                assert_eq!(rust.status, 400);
                assert!(rust.json()["error"].as_str().unwrap().starts_with("input must be a string, array, or object."));
            }
            "native-responses-unknown-previous" => assert_eq!(rust.status, 400),
            _ => {}
        }
        if ts_ready {
            let ts = send(&client, ts_port, "ts", c).await;
            compare(name, &rust, &ts);
            if *name == "native-openai-chat-failover" {
                // Header filtering differs on purpose: the TS forwarded cookie / api-key /
                // x-forwarded-for upstream.
                let main = mock_state.last_for("ts", "/main/v1/chat/completions").unwrap();
                assert!(main.headers.get("cookie").is_some(), "TS forwards cookies (fixed in Rust)");
            }
        }
    }

    // Responses continuation: the proxy id resolves to the stored upstream id.
    let first = send(&client, rust_port, "rust", &call("POST", "/native/openai/v1/responses", auth, Some(json!({"model": "gpt-5.4", "input": "turn 1"})))).await;
    let proxy_id = first.json()["id"].as_str().unwrap().to_string();
    let upstream_first = first.json()["output_text"].clone();
    assert_eq!(upstream_first, "Hi");
    let second = send(
        &client,
        rust_port,
        "rust",
        &call("POST", "/native/openai/v1/responses", auth, Some(json!({"model": "gpt-5.4", "input": "turn 2", "previous_response_id": proxy_id}))),
    )
    .await;
    assert_eq!(second.status, 200, "{}", second.text());
    let rec = mock_state.last_for("rust", "/main/v1/responses").unwrap();
    let sent: Value = serde_json::from_slice(&rec.body).unwrap();
    assert!(sent["previous_response_id"].as_str().unwrap().starts_with("resp_up_"), "{sent}");
    // Another key can't continue someone else's thread.
    let other = send(
        &client,
        rust_port,
        "rust",
        &call("POST", "/native/openai/v1/responses", &[("authorization", restricted_bearer.as_str())], Some(json!({"model": "gpt-4o", "input": "x", "previous_response_id": proxy_id}))),
    )
    .await;
    assert_eq!(other.status, 400, "{}", other.text());

    // Streamed continuation is stored too (the proxy id from SSE can be continued).
    let sse = send(&client, rust_port, "rust", &call("POST", "/native/openai/v1/responses", auth, Some(json!({"model": "gpt-5.4", "input": "s", "stream": true})))).await;
    let sse_text = sse.text();
    let re = regex::Regex::new(r#""id":"(resp_[A-Za-z0-9]+)""#).unwrap();
    let sse_proxy = re.captures(&sse_text).unwrap()[1].to_string();
    let cont = send(
        &client,
        rust_port,
        "rust",
        &call("POST", "/native/openai/v1/responses", auth, Some(json!({"model": "gpt-5.4", "input": "t", "previous_response_id": sse_proxy}))),
    )
    .await;
    assert_eq!(cont.status, 200, "{}", cont.text());

    // Redirects are not followed (TS followed them to /leak).
    let leak_before = mock_state.leak_hits.load(Ordering::SeqCst);
    let redirect = send(&client, rust_port, "rust", &call("POST", "/native/xai/v1/chat/completions", auth, Some(json!({"model": "grok-4"})))).await;
    assert_eq!(redirect.status, 302, "{}", redirect.text());
    assert!(redirect.header("location").is_none());
    assert_eq!(mock_state.leak_hits.load(Ordering::SeqCst), leak_before);

    // Live models SSE: first event arrives, framing as in the TS.
    let live = client.get(format!("http://127.0.0.1:{rust_port}/v1/models/live")).send().await.unwrap();
    assert_eq!(live.status(), 200);
    assert_eq!(live.headers().get("content-type").unwrap(), "text/event-stream; charset=utf-8");
    let mut stream = live.bytes_stream();
    let first_chunk = tokio::time::timeout(Duration::from_secs(5), stream.next()).await.unwrap().unwrap().unwrap();
    let first_text = String::from_utf8_lossy(&first_chunk).to_string();
    assert!(first_text.starts_with("event: models\ndata: {"), "{first_text}");
    drop(stream);

    // Client disconnect stops the upstream read.
    mock_state.slow_dropped.store(false, Ordering::SeqCst);
    let slow = client
        .post(format!("http://127.0.0.1:{rust_port}/native/deepseek/v1/chat/completions"))
        .header("authorization", bearer.as_str())
        .header("content-type", "application/json")
        .body(json!({"model": "deepseek-chat", "stream": true}).to_string())
        .send()
        .await
        .unwrap();
    let mut s = slow.bytes_stream();
    let chunk = tokio::time::timeout(Duration::from_secs(5), s.next()).await.unwrap().unwrap().unwrap();
    assert!(String::from_utf8_lossy(&chunk).contains("\"content\":\"x\""));
    drop(s);
    let t0 = Instant::now();
    while !mock_state.slow_dropped.load(Ordering::SeqCst) && t0.elapsed() < Duration::from_millis(1500) {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(mock_state.slow_dropped.load(Ordering::SeqCst), "upstream kept streaming after the client left");
    assert!(t0.elapsed() < Duration::from_millis(1500));

    // Idle timeout ends a stalled stream.
    let t0 = Instant::now();
    let stalled = send(&client, rust_port, "rust", &call("POST", "/native/deepseek/v1/chat/completions", auth, Some(json!({"model": "deepseek-chat", "stream": true})))).await;
    assert_eq!(stalled.status, 200);
    assert!(stalled.text().contains("\"content\":\"x\""));
    let elapsed = t0.elapsed();
    assert!(elapsed >= Duration::from_millis(1800) && elapsed < Duration::from_secs(10), "{elapsed:?}");

    // Throughput: concurrent native passthrough requests (JSON and SSE) on a key whose
    // tier allows the load; every request must succeed.
    let enterprise_bearer = format!("Bearer {enterprise_key}");
    let total = 2000usize;
    let concurrency = 100usize;
    let mut targets = vec![("rust", rust_port)];
    if ts_ready {
        targets.push(("ts", ts_port));
    }
    for (server_name, port) in targets.clone() {
    for (label, no_usage) in [("with usage accounting", false), ("no usage in upstream answer", true)] {
    let t0 = Instant::now();
    let results = futures::stream::iter(0..total)
        .map(|i| {
            let client = client.clone();
            let bearer = enterprise_bearer.clone();
            async move {
                let body = if i % 2 == 0 {
                    json!({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
                } else {
                    json!({"model": "gpt-4o", "stream": true, "messages": [{"role": "user", "content": "hi"}]})
                };
                let mut rb = client
                    .post(format!("http://127.0.0.1:{port}/native/openai/v1/chat/completions"))
                    .header("authorization", bearer)
                    .header("content-type", "application/json");
                if no_usage {
                    rb = rb.header("x-no-usage", "1");
                }
                let r = rb.body(body.to_string()).send().await.unwrap();
                let status = r.status().as_u16();
                let body = r.bytes().await.unwrap();
                (i, status, body)
            }
        })
        .buffer_unordered(concurrency)
        .collect::<Vec<_>>()
        .await;
    let elapsed = t0.elapsed();
    for (i, status, body) in &results {
        assert_eq!(*status, 200, "request {i}: {}", String::from_utf8_lossy(body));
        if i % 2 == 1 {
            assert!(body.ends_with(b"data: [DONE]\n\n"));
        }
    }
    eprintln!(
        "[native throughput] {server_name} {label}: {total} passthrough requests (half SSE), concurrency {concurrency}: {:?} ({:.0} req/s)",
        elapsed,
        total as f64 / elapsed.as_secs_f64()
    );
    }
    }

    // The per-tier limiter still applies (free tier: 30 rps).
    let mut limited = 0;
    let burst = futures::stream::iter(0..60)
        .map(|_| {
            let client = client.clone();
            let bearer = bearer.clone();
            async move {
                client
                    .post(format!("http://127.0.0.1:{rust_port}/native/openai/v1/chat/completions"))
                    .header("authorization", bearer)
                    .header("content-type", "application/json")
                    .body(json!({"model": "gpt-4o", "messages": []}).to_string())
                    .send()
                    .await
                    .unwrap()
                    .status()
                    .as_u16()
            }
        })
        .buffer_unordered(60)
        .collect::<Vec<_>>()
        .await;
    for s in burst {
        if s == 429 {
            limited += 1;
        }
    }
    assert!(limited >= 25, "burst of 60 on a 30 rps tier: {limited} limited");

    if let Some(child) = ts_child.as_mut() {
        let _ = child.kill();
        let _ = child.wait();
    }
}
