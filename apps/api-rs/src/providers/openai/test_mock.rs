//! Test-only mock upstream (axum on 127.0.0.1:0) serving the scenarios in
//! `parity_scenarios.json` exactly like the bun mock that produced
//! `parity_expected.json`: requests to `/sc_<scenario><path>` get the scenario's next
//! unused response for `<path>` (JSON, raw text, or SSE pieces sent ~15ms apart), and
//! every request (path, Authorization header, parsed JSON body) is recorded.

use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::response::Response;
use bytes::Bytes;
use futures::StreamExt;
use parking_lot::Mutex;
use serde_json::{json, Value};

#[derive(Default)]
struct MockState {
    scenarios: Vec<Value>,
    records: Mutex<HashMap<String, Vec<Value>>>,
    consumed: Mutex<HashMap<String, HashSet<usize>>>,
}

pub(crate) struct MockServer {
    pub base: String,
    state: Arc<MockState>,
    handle: tokio::task::JoinHandle<()>,
}

impl MockServer {
    /// Recorded requests of one scenario: `[{ path, auth, body }]`.
    pub fn records(&self, scenario: &str) -> Vec<Value> {
        self.state.records.lock().get(scenario).cloned().unwrap_or_default()
    }

    /// Endpoint URL for a scenario (`<base>/sc_<name><endpointPath>`).
    pub fn endpoint(&self, scenario: &str, endpoint_path: &str) -> String {
        format!("{}/sc_{scenario}{endpoint_path}", self.base)
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

fn json_response(status: u16, body: Value) -> Response {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("response")
}

async fn handle(State(state): State<Arc<MockState>>, req: Request) -> Response {
    let path = req.uri().path().to_string();
    let Some(rest) = path.strip_prefix("/sc_") else { return json_response(404, json!({"error": "nope"})) };
    let (name, sub) = match rest.find('/') {
        Some(i) => (rest[..i].to_string(), rest[i..].to_string()),
        None => (rest.to_string(), "/".to_string()),
    };
    let auth = req.headers().get("authorization").and_then(|v| v.to_str().ok()).map(str::to_string);
    let raw = axum::body::to_bytes(req.into_body(), usize::MAX).await.unwrap_or_default();
    let body: Value = serde_json::from_slice(&raw).unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&raw).into()));
    state.records.lock().entry(name.clone()).or_default().push(json!({ "path": sub, "auth": auth, "body": body }));

    let Some(sc) = state.scenarios.iter().find(|s| s["name"] == name.as_str()) else {
        return json_response(404, json!({"error": {"message": "mock: unknown scenario"}}));
    };
    let responses = sc["responses"].as_array().cloned().unwrap_or_default();
    let picked = {
        let mut consumed = state.consumed.lock();
        let used = consumed.entry(name.clone()).or_default();
        let idx = responses.iter().enumerate().position(|(i, r)| r["path"] == sub.as_str() && !used.contains(&i));
        if let Some(i) = idx {
            used.insert(i);
        }
        idx.map(|i| responses[i].clone())
    };
    let Some(r) = picked else {
        return json_response(404, json!({"error": {"message": format!("mock: no response for {sub}")}}));
    };
    let status = r["status"].as_u64().unwrap_or(200) as u16;
    if let Some(pieces) = r["sse"].as_array() {
        let pieces: Vec<String> = pieces.iter().filter_map(|p| p.as_str().map(str::to_string)).collect();
        let stream = futures::stream::iter(pieces).then(|p| async move {
            tokio::time::sleep(Duration::from_millis(15)).await;
            Ok::<Bytes, Infallible>(Bytes::from(p))
        });
        return Response::builder()
            .status(status)
            .header("content-type", "text/event-stream")
            .body(Body::from_stream(stream))
            .expect("response");
    }
    if let Some(text) = r["text"].as_str() {
        return Response::builder()
            .status(status)
            .header("content-type", r["contentType"].as_str().unwrap_or("text/plain"))
            .body(Body::from(text.to_string()))
            .expect("response");
    }
    json_response(status, r["json"].clone())
}

/// Start the mock for the given scenarios.
pub(crate) async fn start(scenarios: Vec<Value>) -> MockServer {
    let state = Arc::new(MockState { scenarios, ..Default::default() });
    let app = axum::Router::new().fallback(handle).with_state(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    MockServer { base: format!("http://{addr}"), state, handle }
}

/// Route the error logger's files to a temp dir so tests never write into the repo.
pub(crate) fn isolate_logs() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let dir = std::env::temp_dir().join(format!("anygpt-provider-tests-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::env::set_var("ANYGPT_LOG_DIR", dir);
    });
}
