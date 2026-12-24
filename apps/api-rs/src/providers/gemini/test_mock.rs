//! Scripted mock upstream for provider tests (axum on 127.0.0.1:0).
//!
//! Routes are JSON objects: `{method, path, status, json | text | sse: [..] | chunks: [..],
//! times?, delayMs?, chunkDelayMs?, stallMs?}`. The first route matching method + path that
//! still has uses left answers. `sse`/`chunks` bodies are sent one element at a time
//! (`chunkDelayMs`, default 5); `stallMs` keeps the body open afterwards; `delayMs` delays
//! the response headers. Every request is captured in the same normalized form the bun
//! generator (`parity_gen.ts`) records.

use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::response::Response;
use bytes::Bytes;
use parking_lot::Mutex;
use serde_json::{json, Value};

struct MockState {
    routes: Vec<Value>,
    used: Mutex<Vec<usize>>,
    captured: Mutex<Vec<Value>>,
}

pub(crate) struct MockServer {
    pub base: String,
    state: Arc<MockState>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl MockServer {
    pub(crate) async fn start(routes: Vec<Value>) -> Self {
        let state = Arc::new(MockState { used: Mutex::new(vec![0; routes.len()]), routes, captured: Mutex::new(Vec::new()) });
        let app = axum::Router::new().fallback(handle).with_state(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
        let addr = listener.local_addr().expect("addr");
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Self { base: format!("http://{addr}"), state, task }
    }

    /// Requests seen so far, normalized.
    pub(crate) fn captured(&self) -> Vec<Value> {
        self.state.captured.lock().clone()
    }

    /// Raw query strings seen so far.
    pub(crate) fn queries(&self) -> Vec<String> {
        self.state.captured.lock().iter().map(|c| c["query"].as_str().unwrap_or("").to_string()).collect()
    }
}

fn header(req: &Request, name: &str) -> Value {
    req.headers().get(name).and_then(|v| v.to_str().ok()).map(|s| json!(s)).unwrap_or(Value::Null)
}

async fn handle(State(st): State<Arc<MockState>>, req: Request) -> Response {
    let method = req.method().as_str().to_string();
    let path = req.uri().path().to_string();
    let query = req.uri().query().unwrap_or("").to_string();
    let key_in_query = form_urlencoded::parse(query.as_bytes()).find(|(k, _)| k == "key").map(|(_, v)| v.into_owned());
    let api_key = key_in_query.map(Value::String).unwrap_or_else(|| header(&req, "x-goog-api-key"));
    let authorization = header(&req, "authorization");
    let referer = header(&req, "http-referer");
    let title = header(&req, "x-title");
    let content_type = header(&req, "content-type");
    let bytes = axum::body::to_bytes(req.into_body(), usize::MAX).await.unwrap_or_default();
    let body = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice::<Value>(&bytes).unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&bytes).into_owned()))
    };
    st.captured.lock().push(json!({
        "method": method, "path": path, "apiKey": api_key, "authorization": authorization, "referer": referer,
        "title": title, "contentType": content_type, "body": body, "query": query,
    }));

    let route = {
        let mut used = st.used.lock();
        let idx = st.routes.iter().enumerate().position(|(i, r)| {
            r["method"].as_str() == Some(method.as_str())
                && r["path"].as_str() == Some(path.as_str())
                && r.get("times").and_then(Value::as_u64).map(|t| (used[i] as u64) < t).unwrap_or(true)
        });
        idx.map(|i| {
            used[i] += 1;
            st.routes[i].clone()
        })
    };
    let Some(r) = route else {
        return Response::builder().status(418).body(Body::from(r#"{"error":{"message":"unmatched mock route"}}"#)).unwrap();
    };
    if let Some(ms) = r.get("delayMs").and_then(Value::as_u64) {
        tokio::time::sleep(Duration::from_millis(ms)).await;
    }
    let status = r["status"].as_u64().unwrap_or(200) as u16;
    let stall = r.get("stallMs").and_then(Value::as_u64).unwrap_or(0);
    let delay = r.get("chunkDelayMs").and_then(Value::as_u64).unwrap_or(5);
    let streamed = r.get("sse").or_else(|| r.get("chunks")).and_then(Value::as_array).cloned();
    if let Some(items) = streamed {
        let ct = if r.get("sse").is_some() { "text/event-stream" } else { "application/octet-stream" };
        let pieces: Vec<Bytes> = items.iter().map(|v| Bytes::from(v.as_str().unwrap_or("").to_string())).collect();
        let stream = futures::stream::unfold((pieces.into_iter(), false), move |(mut it, stalled)| async move {
            match it.next() {
                Some(b) => {
                    tokio::time::sleep(Duration::from_millis(delay)).await;
                    Some((Ok::<Bytes, std::io::Error>(b), (it, stalled)))
                }
                None if stall > 0 && !stalled => {
                    tokio::time::sleep(Duration::from_millis(stall)).await;
                    Some((Ok(Bytes::new()), (it, true)))
                }
                None => None,
            }
        });
        return Response::builder().status(status).header("content-type", ct).body(Body::from_stream(stream)).unwrap();
    }
    if let Some(j) = r.get("json") {
        return Response::builder().status(status).header("content-type", "application/json").body(Body::from(j.to_string())).unwrap();
    }
    let text = r.get("text").and_then(Value::as_str).unwrap_or("").to_string();
    Response::builder().status(status).header("content-type", "text/plain").body(Body::from(text)).unwrap()
}
