//! Rust port of `apps/api/lib/uws-compat.ts`.
//!
//! The TypeScript server runs a small HyperExpress-like layer on top of `Bun.serve`.
//! Route code across the API is written imperatively against that layer
//! (`response.status(400).json({...})`, `response.write(chunk)`, middleware stacks that
//! run in order until a response completes). This module keeps the same model so the
//! route ports stay close to the original, while running on hyper/axum + tokio.
//!
//! Semantics kept from the original:
//! - Routes are matched first-match in registration order (`:param` and trailing `*`).
//! - Middleware registered with `use(path, ..)` applies when the full route path starts
//!   with the middleware path, and the stack runs in order until the response completes.
//! - Every response carries `x-request-id`; error bodies get `error_id` attached.
//! - Status codes outside 200..=599 are coerced to 500.
//! - A handler that never starts a response gets an empty 200 (as `response.end()`).
//!
//! Changes from the original (documented fixes):
//! - `x-forwarded-for` / `x-real-ip` are only trusted when the TCP peer is a loopback or
//!   private address (i.e. a local reverse proxy), or when `TRUST_PROXY_HEADERS=1`.
//!   The original trusted them from anyone, which let clients spoof their IP and dodge
//!   per-IP rate limits. `TRUST_PROXY_HEADERS=0` disables trusting them entirely.
//! - Streaming writes apply backpressure (bounded channel) instead of buffering without
//!   limit, and a closed client connection is visible via `Response::is_client_closed()`.
//! - WebSocket upgrades echo the client's first requested subprotocol in
//!   `Sec-WebSocket-Protocol`, as `Bun.serve`'s `server.upgrade()` does (without it,
//!   browsers and tungstenite clients that request a subprotocol abort the handshake).
//!   Unlike Bun, a protocol that carries a credential (`openai-insecure-api-key.*`, or
//!   any containing `api-key`/`apikey`/`token`/`secret`) is never echoed; the next
//!   offered protocol is chosen instead.
//! - WebSocket routes can set their own inbound message size limit and queue depths
//!   (`Server::ws_with_options`); `Server::ws` keeps the defaults (50 MiB messages,
//!   256-message queues each way).

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::ws::{Message as AxumWsMessage, WebSocket, WebSocketUpgrade};
use axum::extract::{ConnectInfo, FromRequestParts};
use bytes::Bytes;
use futures::future::BoxFuture;
use futures::{SinkExt, StreamExt};
use http::{HeaderName, HeaderValue, StatusCode};
use indexmap::IndexMap;
use parking_lot::Mutex;
use serde_json::{Map, Value};
use tokio::sync::{mpsc, oneshot, Notify};

pub const DEFAULT_MAX_BODY_LENGTH: usize = 50 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Path helpers (normalizePath / joinPaths / matchPath)
// ---------------------------------------------------------------------------

pub fn normalize_path(path: &str) -> String {
    if path.is_empty() {
        return "/".to_string();
    }
    let mut normalized = if path.starts_with('/') { path.to_string() } else { format!("/{path}") };
    if normalized.len() > 1 && normalized.ends_with('/') {
        normalized.pop();
    }
    normalized
}

pub fn join_paths(prefix: &str, suffix: &str) -> String {
    let a = normalize_path(prefix);
    let b = normalize_path(suffix);
    if a == "/" {
        return b;
    }
    if b == "/" {
        return a;
    }
    format!("{a}{b}")
}

fn split_path(path: &str) -> Vec<String> {
    normalize_path(path).split('/').filter(|s| !s.is_empty()).map(|s| s.to_string()).collect()
}

/// Returns route params when `actual` matches `pattern`. A `*` segment matches the rest;
/// the remainder is exposed as the `*` param (the TS version dropped it; routes that need
/// it used `request.path`, which still works).
pub fn match_path(pattern: &str, actual: &str) -> Option<HashMap<String, String>> {
    let pattern_parts = split_path(pattern);
    let actual_parts = split_path(actual);
    let mut params = HashMap::new();
    let mut j = 0usize;
    for part in pattern_parts.iter() {
        if part == "*" {
            params.insert("*".to_string(), actual_parts[j.min(actual_parts.len())..].join("/"));
            return Some(params);
        }
        let actual_part = actual_parts.get(j)?;
        if let Some(name) = part.strip_prefix(':') {
            let decoded = percent_encoding::percent_decode_str(actual_part).decode_utf8_lossy().to_string();
            params.insert(name.to_string(), decoded);
        } else if part != actual_part {
            return None;
        }
        j += 1;
    }
    if j != actual_parts.len() {
        return None;
    }
    Some(params)
}

fn parse_query(qs: &str) -> IndexMap<String, QueryValue> {
    let mut result: IndexMap<String, QueryValue> = IndexMap::new();
    for (k, v) in form_urlencoded::parse(qs.as_bytes()) {
        let k = k.to_string();
        let v = v.to_string();
        match result.get_mut(&k) {
            Some(QueryValue::One(cur)) => {
                let first = std::mem::take(cur);
                result.insert(k, QueryValue::Many(vec![first, v]));
            }
            Some(QueryValue::Many(list)) => list.push(v),
            None => {
                result.insert(k, QueryValue::One(v));
            }
        }
    }
    result
}

#[derive(Debug, Clone, PartialEq)]
pub enum QueryValue {
    One(String),
    Many(Vec<String>),
}

impl QueryValue {
    /// First value (what most TS code reads via `String(query.x)` / `query.x as string`).
    pub fn first(&self) -> &str {
        match self {
            QueryValue::One(s) => s,
            QueryValue::Many(v) => v.first().map(|s| s.as_str()).unwrap_or(""),
        }
    }
    pub fn to_value(&self) -> Value {
        match self {
            QueryValue::One(s) => Value::String(s.clone()),
            QueryValue::Many(v) => Value::Array(v.iter().cloned().map(Value::String).collect()),
        }
    }
}

pub fn normalize_http_status_code(raw: i64) -> u16 {
    if (200..=599).contains(&raw) {
        raw as u16
    } else {
        500
    }
}

/// Same as `normalizeHttpStatusCode` for string inputs ("404 Not Found" -> 404).
pub fn normalize_http_status_str(raw: &str) -> u16 {
    let trimmed = raw.trim();
    if trimmed.len() >= 3 {
        let lead = &trimmed[..3];
        let boundary_ok = trimmed.len() == 3 || !trimmed.as_bytes()[3].is_ascii_alphanumeric();
        if lead.bytes().all(|b| b.is_ascii_digit()) && boundary_ok {
            if let Ok(n) = lead.parse::<i64>() {
                if (200..=599).contains(&n) {
                    return n as u16;
                }
            }
        }
    }
    trimmed.parse::<i64>().map(normalize_http_status_code).unwrap_or(500)
}

// ---------------------------------------------------------------------------
// Request
// ---------------------------------------------------------------------------

/// Auth/user context that middleware attaches to the request
/// (`request.apiKey`, `request.userId`, ... in the TS code).
#[derive(Debug, Clone, Default)]
pub struct AuthContext {
    pub api_key: Option<String>,
    pub user_id: Option<String>,
    pub user_role: Option<String>,
    pub user_token_usage: Option<f64>,
    pub user_tier: Option<String>,
    /// Tier limits object (TierData) as JSON, so modules can read any tier field.
    pub tier_limits: Option<Value>,
}

pub struct RequestInner {
    pub path: String,
    pub url: String,
    pub method: String,
    pub params: HashMap<String, String>,
    pub query: IndexMap<String, QueryValue>,
    /// Lower-cased header names; multiple values joined with ", ".
    pub headers: IndexMap<String, String>,
    pub ip: Option<String>,
    pub request_id: String,
    pub peer_addr: Option<SocketAddr>,
    max_body_length: usize,
    body: tokio::sync::Mutex<BodyState>,
    pub auth: Mutex<AuthContext>,
    /// Free-form per-request values (`(request as any).foo = ...` in TS).
    pub locals: Mutex<HashMap<String, Value>>,
}

enum BodyState {
    Unread(Body),
    Read(Bytes),
    Released,
    Failed(String),
}

#[derive(Clone)]
pub struct Request(pub Arc<RequestInner>);

impl std::ops::Deref for Request {
    type Target = RequestInner;
    fn deref(&self) -> &RequestInner {
        &self.0
    }
}

#[derive(Debug, thiserror::Error)]
pub enum BodyError {
    #[error("Payload too large")]
    TooLarge,
    #[error("Request body cache was released and cannot be read again.")]
    Released,
    #[error("{0}")]
    Read(String),
    #[error("Invalid JSON: {0}")]
    Json(String),
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(&name.to_ascii_lowercase()).map(|s| s.as_str())
    }
    pub fn param(&self, name: &str) -> Option<&str> {
        self.params.get(name).map(|s| s.as_str())
    }
    pub fn query_str(&self, name: &str) -> Option<&str> {
        self.query.get(name).map(|q| q.first())
    }
    pub fn query_json(&self) -> Value {
        let mut m = Map::new();
        for (k, v) in self.query.iter() {
            m.insert(k.clone(), v.to_value());
        }
        Value::Object(m)
    }

    pub async fn buffer(&self) -> Result<Bytes, BodyError> {
        let mut guard = self.body.lock().await;
        match &mut *guard {
            BodyState::Read(b) => return Ok(b.clone()),
            BodyState::Released => return Err(BodyError::Released),
            BodyState::Failed(e) => {
                if e == "Payload too large" {
                    return Err(BodyError::TooLarge);
                }
                return Err(BodyError::Read(e.clone()));
            }
            BodyState::Unread(_) => {}
        }
        let body = match std::mem::replace(&mut *guard, BodyState::Released) {
            BodyState::Unread(b) => b,
            _ => unreachable!(),
        };
        match axum::body::to_bytes(body, self.max_body_length).await {
            Ok(bytes) => {
                *guard = BodyState::Read(bytes.clone());
                Ok(bytes)
            }
            Err(err) => {
                let too_large = err_is_length_limit(&err);
                let msg = if too_large { "Payload too large".to_string() } else { err.to_string() };
                *guard = BodyState::Failed(msg.clone());
                if too_large {
                    Err(BodyError::TooLarge)
                } else {
                    Err(BodyError::Read(msg))
                }
            }
        }
    }

    pub async fn text(&self) -> Result<String, BodyError> {
        let b = self.buffer().await?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }

    pub async fn json(&self) -> Result<Value, BodyError> {
        let b = self.buffer().await?;
        serde_json::from_slice(&b).map_err(|e| BodyError::Json(e.to_string()))
    }

    pub async fn release_body_cache(&self) {
        *self.body.lock().await = BodyState::Released;
    }

    pub fn auth(&self) -> AuthContext {
        self.0.auth.lock().clone()
    }
    pub fn set_auth(&self, ctx: AuthContext) {
        *self.0.auth.lock() = ctx;
    }
    pub fn update_auth(&self, f: impl FnOnce(&mut AuthContext)) {
        f(&mut self.0.auth.lock());
    }
    pub fn api_key(&self) -> Option<String> {
        self.0.auth.lock().api_key.clone()
    }
    pub fn user_id(&self) -> Option<String> {
        self.0.auth.lock().user_id.clone()
    }
    pub fn user_role(&self) -> Option<String> {
        self.0.auth.lock().user_role.clone()
    }
    pub fn user_tier(&self) -> Option<String> {
        self.0.auth.lock().user_tier.clone()
    }
    pub fn tier_limits(&self) -> Option<Value> {
        self.0.auth.lock().tier_limits.clone()
    }
    pub fn local(&self, key: &str) -> Option<Value> {
        self.locals.lock().get(key).cloned()
    }
    pub fn set_local(&self, key: &str, value: Value) {
        self.locals.lock().insert(key.to_string(), value);
    }

    /// Build a request for tests or internal dispatch.
    pub fn synthetic(method: &str, path: &str, headers: Vec<(&str, &str)>, body: Bytes) -> Request {
        let (p, q) = match path.split_once('?') {
            Some((p, q)) => (p, q),
            None => (path, ""),
        };
        let mut hm = IndexMap::new();
        for (k, v) in headers {
            hm.insert(k.to_ascii_lowercase(), v.to_string());
        }
        let request_id = hm.get("x-request-id").cloned().unwrap_or_else(|| format!("req_{}", uuid::Uuid::new_v4()));
        Request(Arc::new(RequestInner {
            path: normalize_path(p),
            url: path.to_string(),
            method: method.to_ascii_uppercase(),
            params: HashMap::new(),
            query: parse_query(q),
            headers: hm,
            ip: Some("127.0.0.1".into()),
            request_id,
            peer_addr: None,
            max_body_length: DEFAULT_MAX_BODY_LENGTH,
            body: tokio::sync::Mutex::new(BodyState::Read(body)),
            auth: Mutex::new(AuthContext::default()),
            locals: Mutex::new(HashMap::new()),
        }))
    }
}

fn err_is_length_limit(err: &axum::Error) -> bool {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = source {
        if e.is::<http_body_util::LengthLimitError>() {
            return true;
        }
        source = e.source();
    }
    err.to_string().to_ascii_lowercase().contains("length limit")
}

// ---------------------------------------------------------------------------
// Response
// ---------------------------------------------------------------------------

struct ResponseHead {
    status: u16,
    headers: Vec<(String, String)>,
    body: HeadBody,
}

enum HeadBody {
    Full(Bytes),
    Stream(mpsc::Receiver<Bytes>),
}

struct ResponseState {
    status: u16,
    headers: IndexMap<String, String>,
    error_id: Option<String>,
    started: bool,
    completed: bool,
    head_tx: Option<oneshot::Sender<ResponseHead>>,
    body_tx: Option<mpsc::Sender<Bytes>>,
}

#[derive(Clone)]
pub struct Response {
    state: Arc<Mutex<ResponseState>>,
    client_closed: Arc<AtomicBool>,
    closed_notify: Arc<Notify>,
}

const STREAM_CHANNEL_CAPACITY: usize = 64;

impl Response {
    fn new() -> (Response, oneshot::Receiver<ResponseHead>) {
        let (tx, rx) = oneshot::channel();
        (
            Response {
                state: Arc::new(Mutex::new(ResponseState {
                    status: 200,
                    headers: IndexMap::new(),
                    error_id: None,
                    started: false,
                    completed: false,
                    head_tx: Some(tx),
                    body_tx: None,
                })),
                client_closed: Arc::new(AtomicBool::new(false)),
                closed_notify: Arc::new(Notify::new()),
            },
            rx,
        )
    }

    /// Detached response used by tests/internal calls; returns the full captured output.
    pub fn detached() -> (Response, CapturedResponse) {
        let (res, rx) = Response::new();
        (res, CapturedResponse { rx })
    }

    pub fn status(&self, code: u16) -> &Self {
        let normalized = normalize_http_status_code(code as i64);
        if normalized != code {
            tracing::warn!("[uws-compat] Coerced invalid status code '{code}' to {normalized}");
        }
        self.state.lock().status = normalized;
        self
    }

    pub fn status_i64(&self, code: i64) -> &Self {
        self.state.lock().status = normalize_http_status_code(code);
        self
    }

    pub fn get_status(&self) -> u16 {
        self.state.lock().status
    }

    pub fn set_header(&self, name: &str, value: &str) -> &Self {
        self.state.lock().headers.insert(name.to_string(), value.to_string());
        self
    }

    pub fn get_header(&self, name: &str) -> Option<String> {
        let st = self.state.lock();
        st.headers.get(name).cloned().or_else(|| {
            st.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.clone())
        })
    }

    pub fn set_error_id(&self, id: &str) -> &Self {
        self.state.lock().error_id = Some(id.to_string());
        self
    }

    pub fn completed(&self) -> bool {
        self.state.lock().completed
    }
    pub fn started(&self) -> bool {
        self.state.lock().started
    }

    /// True once the client went away while streaming.
    pub fn is_client_closed(&self) -> bool {
        if self.client_closed.load(Ordering::Relaxed) {
            return true;
        }
        let st = self.state.lock();
        if let Some(tx) = &st.body_tx {
            if tx.is_closed() {
                self.client_closed.store(true, Ordering::Relaxed);
                return true;
            }
        }
        false
    }

    /// Resolves when the client disconnects during a streamed response.
    pub async fn closed(&self) {
        loop {
            if self.is_client_closed() {
                return;
            }
            let tx = self.state.lock().body_tx.clone();
            match tx {
                Some(tx) => {
                    tx.closed().await;
                    self.client_closed.store(true, Ordering::Relaxed);
                    return;
                }
                None => {
                    // Not streaming yet; wait for a state change.
                    let _ = tokio::time::timeout(Duration::from_millis(250), self.closed_notify.notified()).await;
                }
            }
        }
    }

    fn attach_error_id_to_payload(error_id: &str, payload: &mut Value) {
        if let Value::Object(record) = payload {
            if !record.contains_key("error_id") {
                record.insert("error_id".into(), Value::String(error_id.to_string()));
            }
            let mut handled = false;
            if let Some(Value::String(err)) = record.get_mut("error") {
                if !err.contains(error_id) {
                    *err = format!("{err} (error_id: {error_id})");
                }
                handled = true;
            } else if let Some(Value::Object(err_obj)) = record.get_mut("error") {
                if !err_obj.contains_key("id") {
                    err_obj.insert("id".into(), Value::String(error_id.to_string()));
                }
                if let Some(Value::String(msg)) = err_obj.get_mut("message") {
                    if !msg.contains(error_id) {
                        *msg = format!("{msg} (error_id: {error_id})");
                    }
                }
                handled = true;
            }
            if !handled {
                if let Some(Value::String(msg)) = record.get_mut("message") {
                    if !msg.contains(error_id) {
                        *msg = format!("{msg} (error_id: {error_id})");
                    }
                }
            }
        }
    }

    fn attach_error_id_to_body(error_id: &str, body: &str) -> String {
        if let Ok(mut parsed) = serde_json::from_str::<Value>(body) {
            if parsed.is_object() {
                Self::attach_error_id_to_payload(error_id, &mut parsed);
                return parsed.to_string();
            }
        }
        if body.contains(error_id) {
            return body.to_string();
        }
        let suffix = format!("error_id: {error_id}");
        if body.ends_with('\n') {
            format!("{body}{suffix}")
        } else {
            format!("{body}\n{suffix}")
        }
    }

    /// `response.json(payload)` — completes the response.
    pub fn json(&self, payload: impl serde::Serialize) {
        let mut value = match serde_json::to_value(payload) {
            Ok(v) => v,
            Err(e) => Value::String(format!("serialization error: {e}")),
        };
        let mut st = self.state.lock();
        if st.completed {
            return;
        }
        st.headers.insert("Content-Type".into(), "application/json".into());
        if let Some(error_id) = st.error_id.clone() {
            let should = match &value {
                Value::Object(m) => {
                    st.status >= 400 || m.contains_key("error") || m.get("type").and_then(|v| v.as_str()) == Some("error")
                }
                _ => false,
            };
            if should {
                Self::attach_error_id_to_payload(&error_id, &mut value);
            }
        }
        let body = Bytes::from(serde_json::to_vec(&value).unwrap_or_default());
        Self::finish_locked(&mut st, Some(body));
        drop(st);
        self.closed_notify.notify_waiters();
    }

    /// Start a streamed response if not started; returns the sender.
    fn ensure_stream_locked(st: &mut ResponseState) -> Option<mpsc::Sender<Bytes>> {
        if st.body_tx.is_none() {
            if let Some(head_tx) = st.head_tx.take() {
                let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAPACITY);
                let head = ResponseHead {
                    status: st.status,
                    headers: st.headers.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
                    body: HeadBody::Stream(rx),
                };
                let _ = head_tx.send(head);
                st.body_tx = Some(tx);
                st.started = true;
            }
        }
        st.body_tx.clone()
    }

    fn finish_locked(st: &mut ResponseState, chunk: Option<Bytes>) {
        if let Some(head_tx) = st.head_tx.take() {
            let head = ResponseHead {
                status: st.status,
                headers: st.headers.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
                body: HeadBody::Full(chunk.unwrap_or_default()),
            };
            let _ = head_tx.send(head);
        } else if let Some(tx) = st.body_tx.take() {
            if let Some(c) = chunk {
                if !c.is_empty() {
                    // Best effort; channel drop after this closes the stream.
                    match tx.try_send(c) {
                        Ok(()) => {}
                        Err(mpsc::error::TrySendError::Full(c)) => {
                            // Hand the final chunk to a task so we don't block under the lock.
                            tokio::spawn(async move {
                                let _ = tx.send(c).await;
                            });
                        }
                        Err(mpsc::error::TrySendError::Closed(_)) => {}
                    }
                }
            }
        }
        st.started = true;
        st.completed = true;
    }

    /// `response.write(chunk)`; starts streaming headers on the first call.
    /// Returns false when the client disconnected or the response is complete.
    pub async fn write(&self, chunk: impl Into<Bytes>) -> bool {
        let tx = {
            let mut st = self.state.lock();
            if st.completed {
                return false;
            }
            Self::ensure_stream_locked(&mut st)
        };
        self.closed_notify.notify_waiters();
        let Some(tx) = tx else { return false };
        let bytes: Bytes = chunk.into();
        if bytes.is_empty() {
            return !tx.is_closed();
        }
        if tx.send(bytes).await.is_err() {
            self.client_closed.store(true, Ordering::Relaxed);
            let mut st = self.state.lock();
            st.completed = true;
            st.body_tx = None;
            return false;
        }
        true
    }

    pub async fn write_str(&self, chunk: &str) -> bool {
        self.write(Bytes::copy_from_slice(chunk.as_bytes())).await
    }

    /// Flush headers immediately (useful for SSE before the first event).
    pub fn start_stream(&self) {
        let mut st = self.state.lock();
        if !st.completed {
            Self::ensure_stream_locked(&mut st);
        }
        drop(st);
        self.closed_notify.notify_waiters();
    }

    /// `response.end(chunk?)` — completes the response.
    pub fn end(&self, chunk: Option<Bytes>) {
        let mut st = self.state.lock();
        if st.completed {
            return;
        }
        let mut output = chunk;
        if let (Some(error_id), Some(c)) = (st.error_id.clone(), output.as_ref()) {
            if st.status >= 400 {
                let s = String::from_utf8_lossy(c).into_owned();
                output = Some(Bytes::from(Self::attach_error_id_to_body(&error_id, &s)));
            }
        }
        Self::finish_locked(&mut st, output);
        drop(st);
        self.closed_notify.notify_waiters();
    }

    pub fn end_str(&self, chunk: &str) {
        self.end(Some(Bytes::copy_from_slice(chunk.as_bytes())));
    }

    pub fn end_empty(&self) {
        self.end(None);
    }

    /// `response.send(text)` alias.
    pub fn send(&self, body: impl Into<Bytes>) {
        self.end(Some(body.into()));
    }
}

/// Output captured from a detached response.
pub struct CapturedResponse {
    rx: oneshot::Receiver<ResponseHead>,
}

impl CapturedResponse {
    pub async fn collect(self) -> (u16, Vec<(String, String)>, Bytes) {
        match self.rx.await {
            Ok(head) => {
                let body = match head.body {
                    HeadBody::Full(b) => b,
                    HeadBody::Stream(mut rx) => {
                        let mut buf = Vec::new();
                        while let Some(c) = rx.recv().await {
                            buf.extend_from_slice(&c);
                        }
                        Bytes::from(buf)
                    }
                };
                (head.status, head.headers, body)
            }
            Err(_) => (200, vec![], Bytes::new()),
        }
    }
}

// ---------------------------------------------------------------------------
// Handlers, routers, server
// ---------------------------------------------------------------------------

pub type HandlerResult = anyhow::Result<()>;
pub type Handler = Arc<dyn Fn(Request, Response) -> BoxFuture<'static, HandlerResult> + Send + Sync>;
pub type ErrorHandler = Arc<dyn Fn(Request, Response, anyhow::Error) -> BoxFuture<'static, ()> + Send + Sync>;
pub type NotFoundHandler = Arc<dyn Fn(Request, Response) -> BoxFuture<'static, ()> + Send + Sync>;

/// Wrap an async fn into a `Handler`.
pub fn handler<F, Fut>(f: F) -> Handler
where
    F: Fn(Request, Response) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = HandlerResult> + Send + 'static,
{
    Arc::new(move |req, res| Box::pin(f(req, res)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Get,
    Post,
    Put,
    Patch,
    Delete,
    Options,
    Head,
    Any,
}

impl Method {
    fn matches(&self, m: &str) -> bool {
        match self {
            Method::Any => true,
            Method::Get => m.eq_ignore_ascii_case("GET"),
            Method::Post => m.eq_ignore_ascii_case("POST"),
            Method::Put => m.eq_ignore_ascii_case("PUT"),
            Method::Patch => m.eq_ignore_ascii_case("PATCH"),
            Method::Delete => m.eq_ignore_ascii_case("DELETE"),
            Method::Options => m.eq_ignore_ascii_case("OPTIONS"),
            Method::Head => m.eq_ignore_ascii_case("HEAD"),
        }
    }
}

#[derive(Clone)]
struct MiddlewareDef {
    path: String,
    handlers: Vec<Handler>,
}

#[derive(Clone)]
struct RouteDef {
    method: Method,
    path: String,
    handlers: Vec<Handler>,
}

#[derive(Clone, Default)]
pub struct Router {
    middlewares: Vec<MiddlewareDef>,
    routes: Vec<RouteDef>,
}

impl Router {
    pub fn new() -> Self {
        Self::default()
    }
    /// `router.use(path, ...handlers)`
    pub fn use_at(&mut self, path: &str, handlers: Vec<Handler>) -> &mut Self {
        self.middlewares.push(MiddlewareDef { path: normalize_path(path), handlers });
        self
    }
    /// `router.use(handler)`
    pub fn use_all(&mut self, h: Handler) -> &mut Self {
        self.middlewares.push(MiddlewareDef { path: "/".into(), handlers: vec![h] });
        self
    }
    pub fn route(&mut self, method: Method, path: &str, handlers: Vec<Handler>) -> &mut Self {
        self.routes.push(RouteDef { method, path: normalize_path(path), handlers });
        self
    }
    pub fn get(&mut self, path: &str, handlers: Vec<Handler>) -> &mut Self {
        self.route(Method::Get, path, handlers)
    }
    pub fn post(&mut self, path: &str, handlers: Vec<Handler>) -> &mut Self {
        self.route(Method::Post, path, handlers)
    }
    pub fn put(&mut self, path: &str, handlers: Vec<Handler>) -> &mut Self {
        self.route(Method::Put, path, handlers)
    }
    pub fn patch(&mut self, path: &str, handlers: Vec<Handler>) -> &mut Self {
        self.route(Method::Patch, path, handlers)
    }
    pub fn delete(&mut self, path: &str, handlers: Vec<Handler>) -> &mut Self {
        self.route(Method::Delete, path, handlers)
    }
    pub fn options(&mut self, path: &str, handlers: Vec<Handler>) -> &mut Self {
        self.route(Method::Options, path, handlers)
    }
    pub fn head(&mut self, path: &str, handlers: Vec<Handler>) -> &mut Self {
        self.route(Method::Head, path, handlers)
    }
    pub fn any(&mut self, path: &str, handlers: Vec<Handler>) -> &mut Self {
        self.route(Method::Any, path, handlers)
    }

    fn register(&self, out: &mut Vec<RegisteredRoute>, prefix: &str, inherited: &[MiddlewareDef], max_body: usize, error_handler: Option<ErrorHandler>) {
        let base = normalize_path(prefix);
        for route in &self.routes {
            let full_path = join_paths(&base, &route.path);
            let mut stack: Vec<Handler> = Vec::new();
            for mw in inherited {
                let p = normalize_path(&mw.path);
                if p == "/" || full_path.starts_with(&p) {
                    stack.extend(mw.handlers.iter().cloned());
                }
            }
            for mw in &self.middlewares {
                let p = join_paths(&base, &mw.path);
                if full_path.starts_with(&p) {
                    stack.extend(mw.handlers.iter().cloned());
                }
            }
            stack.extend(route.handlers.iter().cloned());
            out.push(RegisteredRoute { method: route.method, full_path, stack, max_body, error_handler: error_handler.clone() });
        }
    }
}

struct RegisteredRoute {
    method: Method,
    full_path: String,
    stack: Vec<Handler>,
    max_body: usize,
    error_handler: Option<ErrorHandler>,
}

/// Incoming WebSocket message.
#[derive(Debug, Clone)]
pub enum WsMessage {
    Text(String),
    Binary(Bytes),
}

/// Request context passed to WebSocket handlers.
#[derive(Debug, Clone)]
pub struct WsRequestContext {
    pub path: String,
    pub url: String,
    pub method: String,
    pub query: IndexMap<String, QueryValue>,
    pub headers: IndexMap<String, String>,
    pub ip: Option<String>,
}

/// Outgoing half of a WebSocket (cloneable).
#[derive(Clone)]
pub struct WsSender {
    tx: mpsc::Sender<WsOut>,
}

enum WsOut {
    Msg(AxumWsMessage),
    Close(u16, String),
}

impl WsSender {
    pub async fn send_text(&self, text: impl Into<String>) -> bool {
        self.tx.send(WsOut::Msg(AxumWsMessage::Text(text.into().into()))).await.is_ok()
    }
    pub async fn send_json(&self, v: &Value) -> bool {
        self.send_text(v.to_string()).await
    }
    pub async fn send_binary(&self, data: Bytes) -> bool {
        self.tx.send(WsOut::Msg(AxumWsMessage::Binary(data))).await.is_ok()
    }
    pub async fn close(&self, code: u16, reason: &str) {
        let _ = self.tx.send(WsOut::Close(code, reason.to_string())).await;
    }
    pub fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }
}

/// A WebSocket connection: send via `sender`, receive via `recv()`.
/// `recv()` returns `None` once the socket closes.
pub struct WsConn {
    pub sender: WsSender,
    rx: mpsc::Receiver<WsMessage>,
    close_code: Arc<Mutex<Option<(u16, String)>>>,
}

impl WsConn {
    pub async fn recv(&mut self) -> Option<WsMessage> {
        self.rx.recv().await
    }
    pub fn close_info(&self) -> Option<(u16, String)> {
        self.close_code.lock().clone()
    }
}

pub type WsHandler = Arc<dyn Fn(WsConn, WsRequestContext) -> BoxFuture<'static, ()> + Send + Sync>;

/// Per-route WebSocket limits (see [`Server::ws_with_options`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WsRouteOptions {
    /// Largest message (and frame) accepted from the client; bigger ones fail the
    /// connection with close code 1009.
    pub max_message_size: usize,
    /// Messages read from the client but not yet taken by `WsConn::recv` (the reader
    /// stops reading the socket when full, so TCP backpressure reaches the client).
    pub inbound_queue: usize,
    /// Messages queued by `WsSender` but not yet written to the socket (senders wait
    /// when full).
    pub outbound_queue: usize,
}

impl Default for WsRouteOptions {
    fn default() -> Self {
        Self { max_message_size: DEFAULT_MAX_BODY_LENGTH, inbound_queue: 256, outbound_queue: 256 }
    }
}

/// True for a subprotocol value that carries a credential and must never be echoed
/// back in the handshake response (it would end up in proxy / access logs).
pub fn is_credential_subprotocol(proto: &str) -> bool {
    let lower = proto.to_ascii_lowercase();
    lower.starts_with("openai-insecure-api-key.")
        || lower.contains("api-key")
        || lower.contains("apikey")
        || lower.contains("api_key")
        || lower.contains("token")
        || lower.contains("secret")
}

/// The subprotocol to echo for a raw `Sec-WebSocket-Protocol` request header: Bun
/// echoes the first one offered; credential-bearing values are skipped.
pub fn select_ws_subprotocol(header: Option<&str>) -> Option<String> {
    header?
        .split(',')
        .map(str::trim)
        .find(|p| !p.is_empty() && !is_credential_subprotocol(p) && HeaderValue::from_str(p).is_ok())
        .map(str::to_string)
}

pub fn ws_handler<F, Fut>(f: F) -> WsHandler
where
    F: Fn(WsConn, WsRequestContext) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    Arc::new(move |c, r| Box::pin(f(c, r)))
}

pub struct ServerOptions {
    pub max_body_length: usize,
    pub idle_timeout_secs: u64,
}

impl Default for ServerOptions {
    fn default() -> Self {
        Self { max_body_length: DEFAULT_MAX_BODY_LENGTH, idle_timeout_secs: 120 }
    }
}

/// The server: holds its own routes/middleware plus mounted routers.
pub struct Server {
    root: Router,
    options: ServerOptions,
    error_handler: Option<ErrorHandler>,
    not_found_handler: Option<NotFoundHandler>,
    mounted: Vec<(String, Router, Vec<Handler>)>,
    ws_routes: Vec<(String, WsHandler, WsRouteOptions)>,
}

pub struct CompiledServer {
    routes: Vec<RegisteredRoute>,
    fallbacks: Vec<(String, NotFoundHandler, usize)>,
    ws_routes: Vec<(String, WsHandler, WsRouteOptions)>,
}

impl Server {
    pub fn new(options: ServerOptions) -> Self {
        Self { root: Router::new(), options, error_handler: None, not_found_handler: None, mounted: Vec::new(), ws_routes: Vec::new() }
    }
    pub fn root(&mut self) -> &mut Router {
        &mut self.root
    }
    pub fn use_at(&mut self, path: &str, handlers: Vec<Handler>) -> &mut Self {
        self.root.use_at(path, handlers);
        self
    }
    pub fn use_all(&mut self, h: Handler) -> &mut Self {
        self.root.use_all(h);
        self
    }
    pub fn get(&mut self, path: &str, handlers: Vec<Handler>) -> &mut Self {
        self.root.get(path, handlers);
        self
    }
    /// `app.use(prefix, ...leadingMiddleware, router)`
    pub fn mount(&mut self, prefix: &str, router: Router) -> &mut Self {
        self.mounted.push((normalize_path(prefix), router, Vec::new()));
        self
    }
    pub fn mount_with(&mut self, prefix: &str, leading: Vec<Handler>, router: Router) -> &mut Self {
        self.mounted.push((normalize_path(prefix), router, leading));
        self
    }
    pub fn ws(&mut self, path: &str, h: WsHandler) -> &mut Self {
        self.ws_routes.push((normalize_path(path), h, WsRouteOptions::default()));
        self
    }
    /// `ws(path, handler)` with route-specific limits.
    pub fn ws_with_options(&mut self, path: &str, h: WsHandler, options: WsRouteOptions) -> &mut Self {
        self.ws_routes.push((normalize_path(path), h, options));
        self
    }
    pub fn set_error_handler(&mut self, h: ErrorHandler) {
        self.error_handler = Some(h);
    }
    pub fn set_not_found_handler(&mut self, h: NotFoundHandler) {
        self.not_found_handler = Some(h);
    }

    pub fn compile(self) -> CompiledServer {
        let max = self.options.max_body_length;
        let mut routes = Vec::new();
        let mut fallbacks = Vec::new();
        self.root.register(&mut routes, "/", &[], max, self.error_handler.clone());
        if let Some(nf) = &self.not_found_handler {
            fallbacks.push((join_paths("/", "/*"), nf.clone(), max));
        }
        for (prefix, router, leading) in &self.mounted {
            let mut inherited = self.root.middlewares.clone();
            if !leading.is_empty() {
                inherited.push(MiddlewareDef { path: prefix.clone(), handlers: leading.clone() });
            }
            router.register(&mut routes, prefix, &inherited, max, self.error_handler.clone());
        }
        CompiledServer { routes, fallbacks, ws_routes: self.ws_routes }
    }
}

pub fn trust_proxy_headers(peer: Option<&SocketAddr>) -> bool {
    match std::env::var("TRUST_PROXY_HEADERS").ok().as_deref().map(str::trim) {
        Some("1") | Some("true") => return true,
        Some("0") | Some("false") => return false,
        _ => {}
    }
    match peer.map(|p| p.ip()) {
        None => true,
        Some(IpAddr::V4(v4)) => v4.is_loopback() || v4.is_private() || v4.is_link_local(),
        Some(IpAddr::V6(v6)) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return v4.is_loopback() || v4.is_private();
            }
            v6.is_loopback() || (v6.segments()[0] & 0xfe00) == 0xfc00
        }
    }
}

fn resolve_client_ip(peer: Option<&SocketAddr>, headers: &IndexMap<String, String>) -> Option<String> {
    if trust_proxy_headers(peer) {
        let forwarded = headers.get("x-forwarded-for").or_else(|| headers.get("x-real-ip"));
        if let Some(f) = forwarded {
            let first = f.split(',').next().unwrap_or("").trim();
            if !first.is_empty() {
                return Some(first.to_string());
            }
        }
    }
    peer.map(|p| match p.ip() {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map(|v4| v4.to_string()).unwrap_or_else(|| v6.to_string()),
        ip => ip.to_string(),
    })
}

fn headers_record(h: &http::HeaderMap) -> IndexMap<String, String> {
    let mut rec: IndexMap<String, String> = IndexMap::new();
    for (k, v) in h.iter() {
        let key = k.as_str().to_ascii_lowercase();
        let val = String::from_utf8_lossy(v.as_bytes()).into_owned();
        match rec.get_mut(&key) {
            Some(existing) => {
                existing.push_str(", ");
                existing.push_str(&val);
            }
            None => {
                rec.insert(key, val);
            }
        }
    }
    rec
}

fn build_http_response(head: ResponseHead) -> http::Response<Body> {
    let status = StatusCode::from_u16(head.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let body = match head.body {
        HeadBody::Full(b) => Body::from(b),
        HeadBody::Stream(rx) => {
            let stream = tokio_stream::wrappers::ReceiverStream::new(rx).map(Ok::<Bytes, std::io::Error>);
            Body::from_stream(stream)
        }
    };
    let mut resp = http::Response::new(body);
    *resp.status_mut() = status;
    let hm = resp.headers_mut();
    for (k, v) in head.headers {
        if let (Ok(name), Ok(val)) = (HeaderName::from_bytes(k.as_bytes()), HeaderValue::from_str(&v)) {
            hm.insert(name, val);
        }
    }
    resp
}

async fn run_stack(stack: &[Handler], req: &Request, res: &Response) -> anyhow::Result<()> {
    for h in stack {
        if res.completed() {
            break;
        }
        h(req.clone(), res.clone()).await?;
    }
    Ok(())
}

impl CompiledServer {
    fn find_route(&self, method: &str, path: &str) -> Option<(&RegisteredRoute, HashMap<String, String>)> {
        let p = normalize_path(path);
        for r in &self.routes {
            if !r.method.matches(method) {
                continue;
            }
            if let Some(params) = match_path(&r.full_path, &p) {
                return Some((r, params));
            }
        }
        None
    }

    pub async fn handle(self: Arc<Self>, req: http::Request<Body>) -> http::Response<Body> {
        let peer = req.extensions().get::<ConnectInfo<SocketAddr>>().map(|c| c.0);
        let uri = req.uri().clone();
        let raw_path = uri.path().to_string();
        let path = normalize_path(&raw_path);
        let search = uri.query().map(|q| format!("?{q}")).unwrap_or_default();

        let is_upgrade = req
            .headers()
            .get(http::header::UPGRADE)
            .and_then(|v| v.to_str().ok())
            .map(|v| v.eq_ignore_ascii_case("websocket"))
            .unwrap_or(false);
        if is_upgrade {
            let ws_route = self
                .ws_routes
                .iter()
                .find(|(p, _, _)| *p == path || match_path(p, &path).is_some())
                .map(|(_, h, o)| (h.clone(), *o));
            if let Some((h, opts)) = ws_route {
                let headers = headers_record(req.headers());
                let ip = resolve_client_ip(peer.as_ref(), &headers);
                let ctx = WsRequestContext {
                    path: path.clone(),
                    url: format!("{path}{search}"),
                    method: req.method().as_str().to_ascii_uppercase(),
                    query: parse_query(uri.query().unwrap_or("")),
                    headers,
                    ip,
                };
                let (mut parts, _body) = req.into_parts();
                let protocol = select_ws_subprotocol(ctx.headers.get("sec-websocket-protocol").map(String::as_str));
                match WebSocketUpgrade::from_request_parts(&mut parts, &()).await {
                    Ok(upgrade) => {
                        let upgrade = match protocol {
                            Some(p) => upgrade.protocols([p]),
                            None => upgrade,
                        };
                        let max = opts.max_message_size.max(1);
                        // tungstenite's default frame cap (16 MiB) stays unless the
                        // route's message cap is lower.
                        return upgrade
                            .max_message_size(max)
                            .max_frame_size(max.min(16 << 20))
                            .on_upgrade(move |socket| run_ws(socket, h, ctx, opts))
                            .into_response_compat();
                    }
                    Err(_) => {}
                }
            }
            let mut r = http::Response::new(Body::from("WebSocket upgrade failed"));
            *r.status_mut() = StatusCode::BAD_REQUEST;
            return r;
        }

        let method = req.method().as_str().to_ascii_uppercase();
        let headers = headers_record(req.headers());
        let ip = resolve_client_ip(peer.as_ref(), &headers);
        let request_id = headers.get("x-request-id").cloned().unwrap_or_else(|| format!("req_{}", uuid::Uuid::new_v4()));

        let matched = self.find_route(&method, &path);
        let (stack, params, max_body, error_handler, fallback) = match matched {
            Some((route, params)) => (Some(route.stack.clone()), params, route.max_body, route.error_handler.clone(), None),
            None => {
                let fb = self.fallbacks.iter().find(|(p, _, _)| match_path(p, &path).is_some());
                match fb {
                    Some((_, h, max)) => (None, HashMap::new(), *max, None, Some(h.clone())),
                    None => {
                        let mut r = http::Response::new(Body::from("Not Found"));
                        *r.status_mut() = StatusCode::NOT_FOUND;
                        return r;
                    }
                }
            }
        };

        let body = req.into_body();
        let request = Request(Arc::new(RequestInner {
            path: path.clone(),
            url: format!("{path}{search}"),
            method,
            params,
            query: parse_query(uri.query().unwrap_or("")),
            headers,
            ip,
            request_id: request_id.clone(),
            peer_addr: peer,
            max_body_length: max_body,
            body: tokio::sync::Mutex::new(BodyState::Unread(body)),
            auth: Mutex::new(AuthContext::default()),
            locals: Mutex::new(HashMap::new()),
        }));
        let (response, head_rx) = Response::new();
        response.set_header("x-request-id", &request_id);
        response.set_error_id(&request_id);

        let req2 = request.clone();
        let res2 = response.clone();
        let task = tokio::spawn(async move {
            if let Some(nf) = fallback {
                nf(req2.clone(), res2.clone()).await;
                if !res2.started() && !res2.completed() {
                    res2.status(404).end_empty();
                }
                return;
            }
            let stack = stack.unwrap_or_default();
            let result = run_stack(&stack, &req2, &res2).await;
            if let Err(err) = result {
                res2.set_error_id(&req2.request_id);
                if let Some(eh) = error_handler {
                    eh(req2.clone(), res2.clone(), err).await;
                } else {
                    tracing::error!("[uws-compat] Unhandled route error on {}: {err:#}", req2.path);
                }
                if !res2.completed() {
                    res2.status(500).json(serde_json::json!({"error": "Internal Server Error"}));
                }
            }
            if !res2.started() && !res2.completed() {
                res2.end_empty();
            } else if res2.started() && !res2.completed() {
                // Handler returned while streaming without end(): close the stream.
                res2.end_empty();
            }
        });

        match head_rx.await {
            Ok(head) => build_http_response(head),
            Err(_) => {
                // The handler task panicked before producing a response.
                let panic_msg = match task.await {
                    Err(e) if e.is_panic() => "handler panicked",
                    _ => "no response produced",
                };
                tracing::error!("[uws-compat] {panic_msg} for {path}");
                let mut r = http::Response::new(Body::from(
                    serde_json::json!({"error": "Internal Server Error", "error_id": request_id}).to_string(),
                ));
                *r.status_mut() = StatusCode::INTERNAL_SERVER_ERROR;
                r.headers_mut().insert(http::header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
                if let Ok(v) = HeaderValue::from_str(&request_id) {
                    r.headers_mut().insert("x-request-id", v);
                }
                r
            }
        }
    }
}

trait IntoResponseCompat {
    fn into_response_compat(self) -> http::Response<Body>;
}
impl<T: axum::response::IntoResponse> IntoResponseCompat for T {
    fn into_response_compat(self) -> http::Response<Body> {
        self.into_response()
    }
}

async fn run_ws(socket: WebSocket, handler: WsHandler, ctx: WsRequestContext, opts: WsRouteOptions) {
    let (mut sink, mut stream) = socket.split();
    let (out_tx, mut out_rx) = mpsc::channel::<WsOut>(opts.outbound_queue.max(1));
    let (in_tx, in_rx) = mpsc::channel::<WsMessage>(opts.inbound_queue.max(1));
    let close_code = Arc::new(Mutex::new(None));
    let conn = WsConn { sender: WsSender { tx: out_tx.clone() }, rx: in_rx, close_code: close_code.clone() };

    let writer = tokio::spawn(async move {
        while let Some(out) = out_rx.recv().await {
            match out {
                WsOut::Msg(m) => {
                    if sink.send(m).await.is_err() {
                        break;
                    }
                }
                WsOut::Close(code, reason) => {
                    let _ = sink
                        .send(AxumWsMessage::Close(Some(axum::extract::ws::CloseFrame { code, reason: reason.into() })))
                        .await;
                    break;
                }
            }
        }
        let _ = sink.close().await;
    });

    let cc = close_code.clone();
    let close_tx = out_tx.clone();
    let reader = tokio::spawn(async move {
        while let Some(msg) = stream.next().await {
            match msg {
                Ok(AxumWsMessage::Text(t)) => {
                    if in_tx.send(WsMessage::Text(t.to_string())).await.is_err() {
                        break;
                    }
                }
                Ok(AxumWsMessage::Binary(b)) => {
                    if in_tx.send(WsMessage::Binary(b)).await.is_err() {
                        break;
                    }
                }
                Ok(AxumWsMessage::Close(frame)) => {
                    *cc.lock() = Some(frame.map(|f| (f.code, f.reason.to_string())).unwrap_or((1005, String::new())));
                    break;
                }
                Ok(_) => {}
                Err(err) => {
                    // tungstenite reports an over-limit message as a capacity error
                    // ("Space limit exceeded: ...") without closing; answer 1009 as
                    // Bun does for messages over `maxPayloadLength`.
                    if err.to_string().contains("Space limit exceeded") {
                        *cc.lock() = Some((1009, String::new()));
                        let _ = close_tx.send(WsOut::Close(1009, "Message too big".to_string())).await;
                    } else {
                        *cc.lock() = Some((1006, String::new()));
                    }
                    break;
                }
            }
        }
    });

    handler(conn, ctx).await;
    drop(out_tx);
    reader.abort();
    let _ = tokio::time::timeout(Duration::from_secs(2), writer).await;
}

/// Serve the compiled server on `port`.
pub async fn listen(
    server: CompiledServer,
    port: u16,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    let compiled = Arc::new(server);
    let app = axum::Router::new().fallback(move |req: http::Request<Body>| {
        let c = compiled.clone();
        async move { c.handle(req).await }
    });
    let listener = bind_listener(port)?;
    axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>())
        .with_graceful_shutdown(shutdown)
        .await
}

fn bind_listener(port: u16) -> std::io::Result<tokio::net::TcpListener> {
    let reuse = std::env::var("BUN_REUSE_PORT").ok().as_deref() == Some("1")
        || std::env::var("REUSE_PORT").ok().as_deref() == Some("1");
    let host = std::env::var("HOST").ok().filter(|h| !h.trim().is_empty());
    let addr: SocketAddr = match host {
        Some(h) => format!("{h}:{port}").parse().unwrap_or_else(|_| SocketAddr::from(([0, 0, 0, 0], port))),
        None => SocketAddr::from(([0, 0, 0, 0], port)),
    };
    let socket = if addr.is_ipv4() { tokio::net::TcpSocket::new_v4()? } else { tokio::net::TcpSocket::new_v6()? };
    socket.set_reuseaddr(true)?;
    #[cfg(unix)]
    if reuse {
        socket.set_reuseport(true)?;
    }
    socket.set_nodelay(true)?;
    socket.bind(addr)?;
    socket.listen(4096)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_matching() {
        assert!(match_path("/v1/models", "/v1/models/").is_some());
        let p = match_path("/videos/:id/content", "/videos/abc%20d/content").unwrap();
        assert_eq!(p["id"], "abc d");
        assert!(match_path("/native/:family/*", "/native/openai/v1/chat").is_some());
        assert!(match_path("/a/:b", "/a/b/c").is_none());
        assert_eq!(join_paths("/", "/v1"), "/v1");
        assert_eq!(join_paths("/api", "/"), "/api");
    }

    #[test]
    fn status_normalization() {
        assert_eq!(normalize_http_status_str("404 Not Found"), 404);
        assert_eq!(normalize_http_status_code(99), 500);
        assert_eq!(normalize_http_status_str("abc"), 500);
    }

    #[tokio::test]
    async fn json_error_id_attached() {
        let (res, cap) = Response::detached();
        res.set_error_id("req_1");
        res.status(400).json(serde_json::json!({"error": {"message": "bad"}}));
        let (status, _h, body) = cap.collect().await;
        assert_eq!(status, 400);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error_id"], "req_1");
        assert_eq!(v["error"]["message"], "bad (error_id: req_1)");
    }

    #[tokio::test]
    async fn streaming_write() {
        let (res, cap) = Response::detached();
        let r2 = res.clone();
        tokio::spawn(async move {
            r2.set_header("Content-Type", "text/event-stream");
            r2.write_str("data: 1\n\n").await;
            r2.write_str("data: 2\n\n").await;
            r2.end_str("data: [DONE]\n\n");
        });
        let (_s, _h, body) = cap.collect().await;
        assert_eq!(std::str::from_utf8(&body).unwrap(), "data: 1\n\ndata: 2\n\ndata: [DONE]\n\n");
    }
}
