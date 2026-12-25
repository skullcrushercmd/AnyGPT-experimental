//! Shared harness of `admin_routes.rs` / `compat_routes.rs`: an OpenAI-compatible axum
//! mock upstream, fixture data dirs, the server's `generalAuthMiddleware` equivalent,
//! HTTP helpers, and (with `LEGACY_TS_COMPARE=1` and `bun` on the PATH) the TypeScript
//! server from `apps/api` started on its own copy of the same fixture.

#![allow(dead_code)]

use std::net::TcpListener as StdListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, Method, Uri};
use axum::response::Response as AxumResponse;
use bytes::Bytes;
use parking_lot::Mutex;
use serde_json::{json, Value};

use anygpt_api::modules::middleware_factory::{extract_bearer_token, normalize_api_key};
use anygpt_api::modules::user_data::validate_api_key_and_usage;
use anygpt_api::support::compat::{handler, Handler};

pub const API_DIR: &str = "/home/claude/anygpt-experimental/apps/api";

// ---------------------------------------------------------------------------
// Mock upstream
// ---------------------------------------------------------------------------

#[derive(Default)]
pub struct MockState {
    pub chat_calls: AtomicUsize,
    pub bodies: Mutex<Vec<Value>>,
}

fn json_response(status: u16, body: Value) -> AxumResponse {
    AxumResponse::builder().status(status).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()
}

async fn mock_handler(State(st): State<Arc<MockState>>, method: Method, uri: Uri, _headers: HeaderMap, body: Bytes) -> AxumResponse {
    let path = uri.path().to_string();
    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    if method == Method::GET && path.ends_with("/models") {
        return json_response(200, json!({"object": "list", "data": [{"id": "mock-model-a"}, {"id": "mock-model-b"}]}));
    }
    if path.ends_with("/chat/completions") {
        st.chat_calls.fetch_add(1, Ordering::SeqCst);
        st.bodies.lock().push(parsed.clone());
        if path.starts_with("/fail/") {
            return json_response(401, json!({"error": {"message": "Unauthorized: upstream provider key revoked", "type": "invalid_request_error"}}));
        }
        let model = parsed.get("model").and_then(Value::as_str).unwrap_or("gpt-4o").to_string();
        let stream = parsed.get("stream") == Some(&Value::Bool(true));
        if stream {
            let chunks = [
                format!("data: {{\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"Hello\"}}}}]}}\n\n"),
                "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"total_tokens\":5}}\n\ndata: [DONE]\n\n".to_string(),
            ];
            return AxumResponse::builder()
                .status(200)
                .header("content-type", "text/event-stream")
                .body(Body::from(chunks.concat()))
                .unwrap();
        }
        return json_response(
            200,
            json!({
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": 1700000000,
                "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
            }),
        );
    }
    json_response(404, json!({"error": "not found"}))
}

/// Start the mock on a free port; returns (port, state).
pub async fn start_mock() -> (u16, Arc<MockState>) {
    let state = Arc::new(MockState::default());
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let app = axum::Router::new().fallback(mock_handler).with_state(state.clone());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (port, state)
}

pub fn free_port() -> u16 {
    StdListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

pub async fn wait_for_port(port: u16, timeout: Duration) -> bool {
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

pub fn key_record(user_id: &str, role: &str, tier: &str) -> Value {
    json!({
        "userId": user_id,
        "role": role,
        "tier": tier,
        "tokenUsage": 120,
        "requestCount": 4,
        "estimatedCost": 0.25,
        "paidTokenUsage": 0,
        "paidRequestCount": 0,
        "paidEstimatedCost": 0,
        "billingPeriodStartedAt": "2026-01-01T00:00:00.000Z",
    })
}

pub fn base_tiers() -> Value {
    serde_json::from_str(&std::fs::read_to_string(format!("{API_DIR}/tiers.json")).unwrap()).unwrap()
}

/// Write the same fixture into `dir`.
pub fn write_fixture(dir: &Path, providers: &Value, models: &Value, tiers: &Value, keys: &Value) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("providers.json"), serde_json::to_string_pretty(providers).unwrap()).unwrap();
    std::fs::write(dir.join("models.json"), serde_json::to_string_pretty(models).unwrap()).unwrap();
    std::fs::write(dir.join("tiers.json"), serde_json::to_string_pretty(tiers).unwrap()).unwrap();
    std::fs::write(dir.join("keys.json"), serde_json::to_string_pretty(keys).unwrap()).unwrap();
}

/// Point the process-wide data manager / tier manager / logs at `dir`.
pub fn set_rust_env(dir: &Path) {
    for (var, name) in [("API_KEYS_FILE", "keys.json"), ("API_PROVIDERS_FILE", "providers.json"), ("API_MODELS_FILE", "models.json"), ("API_TIERS_FILE", "tiers.json")] {
        std::env::set_var(var, dir.join(name));
    }
    std::env::set_var("DATA_SOURCE_PREFERENCE", "filesystem");
    std::env::set_var("DATA_TMP_DIR", dir.join(".tmp"));
    std::env::set_var("ANYGPT_LOG_DIR", dir.join("logs"));
    std::env::set_var("ANYGPT_API_DIR", dir);
    std::env::set_var("API_KEY_HASH_SECRET", "legacy-routes-test-secret");
    std::env::set_var("ADMIN_KEY_SYNC_ENABLED", "0");
    std::env::set_var("ERROR_LOG_TO_REDIS", "false");
    std::env::set_var("HOST", "127.0.0.1");
    if std::env::var("LOG_LEVEL").is_err() {
        std::env::set_var("LOG_LEVEL", "warn");
    }
    std::env::remove_var("REDIS_URL");
}

/// The server's `generalAuthMiddleware`: attaches the auth context of a valid key
/// (`Authorization: Bearer`, `x-api-key`, `api-key`), never rejects.
pub fn general_auth_middleware() -> Handler {
    handler(|req, _res| async move {
        let raw = extract_bearer_token(req.header("authorization"))
            .or_else(|| req.header("x-api-key").map(|s| s.trim().to_string()).filter(|s| !s.is_empty()))
            .or_else(|| req.header("api-key").map(|s| s.trim().to_string()).filter(|s| !s.is_empty()));
        if let Some(key) = normalize_api_key(raw.as_deref()) {
            if let Ok(v) = validate_api_key_and_usage(&key).await {
                if let (true, Some(user), Some(tier)) = (v.valid, v.user_data.as_ref(), v.tier_limits.as_ref()) {
                    let (uid, role, usage, t) = (user.user_id(), user.role(), user.token_usage(), user.tier());
                    let tier = Value::Object(tier.clone());
                    req.update_auth(|a| {
                        a.api_key = Some(key);
                        a.user_id = uid;
                        a.user_role = role;
                        a.user_token_usage = usage;
                        a.user_tier = t;
                        a.tier_limits = Some(tier);
                    });
                }
            }
        }
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// TS server
// ---------------------------------------------------------------------------

pub fn ts_compare_enabled() -> bool {
    std::env::var("LEGACY_TS_COMPARE").ok().as_deref() == Some("1")
}

pub struct TsServer {
    pub child: std::process::Child,
    pub port: u16,
}

impl Drop for TsServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Start the TS server on `dir` (its own fixture copy) with extra env.
pub async fn start_ts_server(dir: &Path, extra_env: &[(&str, String)]) -> Option<TsServer> {
    if !ts_compare_enabled() {
        return None;
    }
    let port = free_port();
    let log = std::fs::File::create(dir.join("ts-server.log")).ok()?;
    let mut cmd = std::process::Command::new("bun");
    cmd.arg("run")
        .arg("server.bun.ts")
        .current_dir(PathBuf::from(API_DIR))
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
        .env("ADMIN_KEY_SYNC_ENABLED", "0")
        .env("SKIP_INITIAL_ADMIN_KEY_CHECK", "1")
        .env("ERROR_LOG_TO_REDIS", "false")
        .env("API_KEY_HASH_SECRET", "legacy-routes-test-secret")
        .env("ANYGPT_LOG_DIR", dir.join("logs"))
        .env("DISABLE_MODEL_SYNC", "1")
        .stdout(log.try_clone().ok()?)
        .stderr(log);
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    let child = cmd.spawn().ok()?;
    let server = TsServer { child, port };
    assert!(wait_for_port(port, Duration::from_secs(90)).await, "TS server did not start; see {}", dir.join("ts-server.log").display());
    let client = reqwest::Client::new();
    let start = Instant::now();
    loop {
        let r = client.get(format!("http://127.0.0.1:{port}/openapi.json")).send().await;
        if r.map(|r| r.status().as_u16() == 200).unwrap_or(false) || start.elapsed() > Duration::from_secs(60) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    Some(server)
}

// ---------------------------------------------------------------------------
// HTTP helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Reply {
    pub status: u16,
    pub headers: reqwest::header::HeaderMap,
    pub body: Bytes,
}

impl Reply {
    /// The JSON body without the compat server's `error_id` decorations.
    pub fn json(&self) -> Value {
        strip_error_ids(&serde_json::from_slice(&self.body).unwrap_or(Value::Null))
    }
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
    pub fn header(&self, name: &str) -> Option<String> {
        self.headers.get(name).and_then(|v| v.to_str().ok()).map(str::to_string)
    }
}

#[derive(Clone, Debug)]
pub struct Call {
    pub method: &'static str,
    pub path: String,
    pub headers: Vec<(String, String)>,
    /// Raw body (sent as is).
    pub body: Option<String>,
}

pub fn call(method: &'static str, path: &str, headers: &[(&str, &str)], body: Option<Value>) -> Call {
    let mut headers: Vec<(String, String)> = headers.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    if body.is_some() && !headers.iter().any(|(k, _)| k.eq_ignore_ascii_case("content-type")) {
        headers.push(("content-type".into(), "application/json".into()));
    }
    Call { method, path: path.into(), headers, body: body.map(|b| b.to_string()) }
}

pub fn raw_call(method: &'static str, path: &str, headers: &[(&str, &str)], body: &str) -> Call {
    Call { method, path: path.into(), headers: headers.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(), body: Some(body.to_string()) }
}

pub async fn send(client: &reqwest::Client, port: u16, c: &Call) -> Reply {
    let url = format!("http://127.0.0.1:{port}{}", c.path);
    let mut rb = client.request(reqwest::Method::from_bytes(c.method.as_bytes()).unwrap(), url);
    for (k, v) in &c.headers {
        rb = rb.header(k.as_str(), v.as_str());
    }
    if let Some(b) = &c.body {
        rb = rb.body(b.clone());
    }
    let resp = rb.send().await.expect("request");
    let status = resp.status().as_u16();
    let headers = resp.headers().clone();
    let body = resp.bytes().await.unwrap_or_default();
    Reply { status, headers, body }
}

/// Replace values that legitimately differ between runs / servers.
pub fn normalize(v: &Value, volatile_keys: &[&str]) -> Value {
    let iso = regex::Regex::new(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$").unwrap();
    match v {
        Value::Object(m) => Value::Object(
            m.iter()
                .map(|(k, v)| {
                    if volatile_keys.contains(&k.as_str()) || k == "error_id" {
                        (k.clone(), json!("<volatile>"))
                    } else {
                        (k.clone(), normalize(v, volatile_keys))
                    }
                })
                .collect(),
        ),
        Value::Array(a) => Value::Array(a.iter().map(|x| normalize(x, volatile_keys)).collect()),
        Value::String(s) if iso.is_match(s) => json!("<iso>"),
        Value::String(s) => Value::String(strip_error_id(s)),
        other => other.clone(),
    }
}

fn strip_error_ids(v: &Value) -> Value {
    match v {
        Value::Object(m) => Value::Object(m.iter().filter(|(k, _)| k.as_str() != "error_id").map(|(k, v)| (k.clone(), strip_error_ids(v))).collect()),
        Value::Array(a) => Value::Array(a.iter().map(strip_error_ids).collect()),
        Value::String(s) => Value::String(strip_error_id(s)),
        other => other.clone(),
    }
}

/// The compat server appends ` (error_id: ...)` to error strings and adds `error_id`.
pub fn strip_error_id(s: &str) -> String {
    regex::Regex::new(r" ?\(error_id: [^)]*\)").unwrap().replace_all(s, "").into_owned()
}

pub fn compare(name: &str, rust: &Reply, ts: &Reply, volatile_keys: &[&str]) {
    assert_eq!(rust.status, ts.status, "[{name}] status (rust: {} / ts: {})", rust.text(), ts.text());
    assert_eq!(rust.header("retry-after"), ts.header("retry-after"), "[{name}] retry-after");
    let (a, b) = (normalize(&rust.json(), volatile_keys), normalize(&ts.json(), volatile_keys));
    assert_eq!(a, b, "[{name}] body\nrust: {a}\n  ts: {b}");
}
