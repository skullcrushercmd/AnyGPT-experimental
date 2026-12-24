//! Scripted mock upstream for the media tests (axum on 127.0.0.1:0).
//!
//! Routes are JSON objects: `{method, path, status, json | text | base64 | chunks: [..],
//! headers?: {..}, times?, chunkDelayMs?, stallMs?}`. `{{BASE}}` in a route's body or
//! headers is replaced with the mock's base URL. The first route matching method + path
//! that still has uses left answers; unmatched requests get a 418. Every request is
//! captured in the same normalized form the bun generator (`parity_gen.ts`) records:
//! `{method, path, query, apiKey, authorization, contentType, body}`, where a multipart
//! body becomes `{multipart: [{name, value} | {name, filename, contentType, base64}]}`.

use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::response::Response;
use base64::Engine;
use bytes::Bytes;
use parking_lot::Mutex;
use serde_json::{json, Value};

struct MockState {
    routes: Vec<Value>,
    used: Mutex<Vec<usize>>,
    captured: Mutex<Vec<Value>>,
    base: Mutex<String>,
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
        let state = Arc::new(MockState {
            used: Mutex::new(vec![0; routes.len()]),
            routes,
            captured: Mutex::new(Vec::new()),
            base: Mutex::new(String::new()),
        });
        let app = axum::Router::new().fallback(handle).with_state(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
        let addr = listener.local_addr().expect("addr");
        let base = format!("http://{addr}");
        *state.base.lock() = base.clone();
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Self { base, state, task }
    }

    pub(crate) fn captured(&self) -> Vec<Value> {
        self.state.captured.lock().clone()
    }
}

fn header(req: &Request, name: &str) -> Value {
    req.headers().get(name).and_then(|v| v.to_str().ok()).map(|s| json!(s)).unwrap_or(Value::Null)
}

fn b64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    (from..=hay.len() - needle.len()).find(|&i| &hay[i..i + needle.len()] == needle)
}

fn disposition_param(disposition: &str, key: &str) -> Option<String> {
    let pat = format!("{key}=\"");
    let mut search = 0;
    while let Some(rel) = disposition[search..].find(&pat) {
        let i = search + rel;
        // Make sure `name=` is not the tail of `filename=`.
        if i == 0 || matches!(disposition.as_bytes()[i - 1], b' ' | b';') {
            let rest = &disposition[i + pat.len()..];
            return rest.find('"').map(|end| rest[..end].to_string());
        }
        search = i + pat.len();
    }
    None
}

/// Minimal multipart/form-data parser (enough for reqwest / undici / bun output).
pub(crate) fn parse_multipart(body: &[u8], boundary: &str) -> Vec<Value> {
    let delim = format!("--{boundary}");
    let mut parts = Vec::new();
    let mut pos = match find(body, delim.as_bytes(), 0) {
        Some(p) => p + delim.len(),
        None => return parts,
    };
    loop {
        if body[pos..].starts_with(b"--") {
            break;
        }
        let start = pos + 2; // skip CRLF
        let Some(head_end) = find(body, b"\r\n\r\n", start) else { break };
        let head = String::from_utf8_lossy(&body[start..head_end]).into_owned();
        let data_start = head_end + 4;
        let Some(next) = find(body, format!("\r\n{delim}").as_bytes(), data_start) else { break };
        let data = &body[data_start..next];
        let mut name = None;
        let mut filename = None;
        let mut content_type = None;
        for line in head.split("\r\n") {
            let (k, v) = line.split_once(':').unwrap_or((line, ""));
            let v = v.trim();
            if k.eq_ignore_ascii_case("content-disposition") {
                name = disposition_param(v, "name");
                filename = disposition_param(v, "filename");
            } else if k.eq_ignore_ascii_case("content-type") {
                content_type = Some(v.to_string());
            }
        }
        if let Some(filename) = filename {
            parts.push(json!({"name": name, "filename": filename, "contentType": content_type, "base64": b64(data)}));
        } else {
            parts.push(json!({"name": name, "value": String::from_utf8_lossy(data)}));
        }
        pos = next + 2 + delim.len();
    }
    parts
}

fn subst(v: &Value, base: &str) -> Value {
    match v {
        Value::String(s) => Value::String(s.replace("{{BASE}}", base)),
        Value::Array(a) => Value::Array(a.iter().map(|x| subst(x, base)).collect()),
        Value::Object(m) => Value::Object(m.iter().map(|(k, x)| (k.clone(), subst(x, base))).collect()),
        other => other.clone(),
    }
}

async fn handle(State(st): State<Arc<MockState>>, req: Request) -> Response {
    let base = st.base.lock().clone();
    let method = req.method().as_str().to_string();
    let path = req.uri().path().to_string();
    let query = req.uri().query().unwrap_or("").to_string();
    let api_key = header(&req, "x-goog-api-key");
    let authorization = header(&req, "authorization");
    let raw_ct = req.headers().get("content-type").and_then(|v| v.to_str().ok()).map(str::to_string);
    let bytes = axum::body::to_bytes(req.into_body(), usize::MAX).await.unwrap_or_default();
    let (content_type, body) = match raw_ct.as_deref() {
        Some(ct) if ct.to_ascii_lowercase().starts_with("multipart/form-data") => {
            let boundary = ct.split("boundary=").nth(1).unwrap_or("").trim_matches('"').to_string();
            (json!("multipart/form-data"), json!({ "multipart": parse_multipart(&bytes, &boundary) }))
        }
        _ => {
            let body = if bytes.is_empty() {
                Value::Null
            } else {
                serde_json::from_slice::<Value>(&bytes).unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&bytes).into_owned()))
            };
            (raw_ct.map(Value::String).unwrap_or(Value::Null), body)
        }
    };
    st.captured.lock().push(json!({
        "method": method, "path": path, "query": query, "apiKey": api_key,
        "authorization": authorization, "contentType": content_type, "body": body,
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
            subst(&st.routes[i], &base)
        })
    };
    let Some(r) = route else {
        return Response::builder().status(418).body(Body::from(r#"{"error":{"message":"unmatched mock route"}}"#)).unwrap();
    };
    let status = r["status"].as_u64().unwrap_or(200) as u16;
    let mut builder = Response::builder().status(status);
    let mut has_ct = false;
    if let Some(Value::Object(h)) = r.get("headers") {
        for (k, v) in h {
            has_ct |= k.eq_ignore_ascii_case("content-type");
            builder = builder.header(k.as_str(), v.as_str().unwrap_or(""));
        }
    }
    if let Some(chunks) = r.get("chunks").and_then(Value::as_array) {
        let delay = r.get("chunkDelayMs").and_then(Value::as_u64).unwrap_or(5);
        let stall = r.get("stallMs").and_then(Value::as_u64).unwrap_or(0);
        let pieces: Vec<Bytes> = chunks.iter().map(|v| Bytes::from(v.as_str().unwrap_or("").to_string())).collect();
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
        return builder.body(Body::from_stream(stream)).unwrap();
    }
    if let Some(j) = r.get("json") {
        if !has_ct {
            builder = builder.header("content-type", "application/json");
        }
        return builder.body(Body::from(j.to_string())).unwrap();
    }
    if let Some(b) = r.get("base64").and_then(Value::as_str) {
        let data = base64::engine::general_purpose::STANDARD.decode(b).unwrap_or_default();
        if !has_ct && !data.is_empty() {
            // Bun's server labels untyped binary bodies like this; mirror it.
            builder = builder.header("content-type", "application/octet-stream");
        }
        return builder.body(Body::from(data)).unwrap();
    }
    let text = r.get("text").and_then(Value::as_str).unwrap_or("").to_string();
    if !has_ct {
        builder = builder.header("content-type", "text/plain;charset=utf-8");
    }
    builder.body(Body::from(text)).unwrap()
}
