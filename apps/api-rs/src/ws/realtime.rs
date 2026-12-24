//! Port of `apps/api/ws/realtime.ts`.
//!
//! OpenAI Realtime-compatible WebSocket endpoint at `/v1/realtime`: the client
//! authenticates with its AnyGPT key (`Authorization: Bearer …` / `api-key` header,
//! `api-key` / `apikey` query parameter, or the `openai-insecure-api-key.<key>`
//! subprotocol browsers use), picks a model with `?model=`, and the gateway opens a
//! WebSocket to an OpenAI(-compatible) provider with the provider's own key and relays
//! frames both ways. `response.done` events with usage are billed to the client key.
//!
//! Fixes:
//! - Text frames the client sent before the upstream was open were buffered as
//!   `Buffer`s and so flushed upstream as *binary* frames (OpenAI rejects those); the
//!   buffer now keeps each frame's type.
//! - Upstream binary frames were forwarded to the client as (lossy UTF-8) text; they
//!   are now forwarded as binary.
//! - Close codes are propagated: an upstream close frame's code/reason reaches the
//!   client (instead of always 1000) and the client's code reaches the upstream
//!   (instead of an empty close frame). Codes that may not be sent on the wire
//!   (1005/1006/1015, out-of-range) become 1000 towards the client and 1001 (going
//!   away) towards the upstream. An upstream error or abnormal drop mid-session
//!   closes the client with 1011 instead of 1000.
//! - Unbounded buffering: Bun's `ws.send` and the `ws` client queue without limit
//!   when the other side reads slowly. The relay now awaits each send on bounded
//!   queues (64 frames per direction), so a slow reader pushes back through TCP onto
//!   the fast writer instead of growing memory.
//! - The pre-connection buffer was capped only by message count (100 x 16 MiB); it
//!   is now also capped by total bytes (32 MiB), and overflowing it after
//!   authentication (while the upstream is still connecting) closes the session with
//!   an error instead of silently dropping frames (which corrupted the session).
//! - Inbound frames are capped at `REALTIME_MAX_MESSAGE_BYTES` (default 16 MiB, Bun's
//!   default `maxPayloadLength`; the compat default is 50 MiB): bigger ones close the
//!   client with 1009. Upstream frames are capped the same way.
//! - The model id was concatenated into the upstream URL unencoded (`&`, `#`, `/`…
//!   could inject query parameters or change the target); it is now query-encoded,
//!   and a provider URL that already has a query string gets `&model=` instead of a
//!   second `?`.
//! - The usage-update failure log contained the client's full API key; it now logs a
//!   redacted form.
//! - An exception from key validation (e.g. storage failure) left the TS promise
//!   rejected and the client hanging; it now sends a `server_error` and closes.
//! - On a missing/invalid key the TS sent two error events (the specific one and a
//!   generic "Authentication failed."); only the specific one is sent.
//! - A provider record without an `id` threw inside the selection (client hung);
//!   it is now treated as an empty id.
//! - `Bearer` is matched case-insensitively and the key is trimmed; browser clients
//!   can authenticate with the `openai-insecure-api-key.<key>` subprotocol (they can't
//!   set headers).
//! - The client's own key, query string and subprotocols are never forwarded upstream
//!   (only the provider key is sent), and a credential-bearing subprotocol is never
//!   echoed back in the handshake (see `compat::select_ws_subprotocol`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use indexmap::IndexMap;
use once_cell::sync::Lazy;
use rand::Rng;
use serde_json::{json, Value};
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;
use tokio_tungstenite::tungstenite::protocol::{CloseFrame, WebSocketConfig};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

use crate::modules::data_manager::{data_manager, DataManager, DataType};
use crate::modules::error_classification::anyhow_to_value;
use crate::modules::error_logger::log_error;
use crate::modules::redaction::redact_token;
use crate::modules::user_data::{update_user_token_usage_with, validate_api_key_and_usage_with, TokenUsageOptions};
use crate::support::compat::{self, QueryValue, WsConn, WsMessage, WsRequestContext, WsRouteOptions, WsSender};
use crate::support::env;
use crate::support::js::truthy;

/// Route path.
pub const REALTIME_PATH: &str = "/v1/realtime";
/// TS `MAX_BUFFERED_MESSAGES`.
pub const MAX_BUFFERED_MESSAGES: usize = 100;
/// Byte cap of the pre-connection buffer (new).
pub const MAX_BUFFERED_BYTES: usize = 32 * 1024 * 1024;
/// TS `UPSTREAM_CONNECT_TIMEOUT_MS`.
pub const UPSTREAM_CONNECT_TIMEOUT_MS: u64 = 15_000;
/// Default inbound / upstream message cap (Bun's default `maxPayloadLength`).
pub const DEFAULT_MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;
/// Frames queued per direction before the relay waits for the slow side.
pub const RELAY_QUEUE_DEPTH: usize = 64;
/// Subprotocol prefix the OpenAI browser SDK uses to carry the key.
pub const KEY_SUBPROTOCOL_PREFIX: &str = "openai-insecure-api-key.";

const DEFAULT_REALTIME_BASE_URL: &str = "wss://api.openai.com/v1/realtime";
const MAX_CLOSE_REASON_BYTES: usize = 123;

static MAX_MESSAGE_BYTES: Lazy<usize> = Lazy::new(|| {
    let n = env::number("REALTIME_MAX_MESSAGE_BYTES", DEFAULT_MAX_MESSAGE_BYTES as f64);
    if n.is_finite() && n >= 1.0 {
        n as usize
    } else {
        DEFAULT_MAX_MESSAGE_BYTES
    }
});

/// TS `RealtimeConfig`: where to connect and with which provider key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RealtimeConfig {
    pub url: String,
    pub api_key: String,
    pub model: String,
}

/// Limits and timeouts of the endpoint (defaults = the TS constants).
#[derive(Debug, Clone)]
pub struct RealtimeSettings {
    pub max_message_size: usize,
    pub max_buffered_messages: usize,
    pub max_buffered_bytes: usize,
    pub upstream_connect_timeout: Duration,
    /// How long to wait for the upstream close handshake after the client left.
    pub close_handshake_timeout: Duration,
    pub queue_depth: usize,
}

impl Default for RealtimeSettings {
    fn default() -> Self {
        let max = *MAX_MESSAGE_BYTES;
        Self {
            max_message_size: max,
            max_buffered_messages: MAX_BUFFERED_MESSAGES,
            max_buffered_bytes: MAX_BUFFERED_BYTES.max(max),
            upstream_connect_timeout: Duration::from_millis(UPSTREAM_CONNECT_TIMEOUT_MS),
            close_handshake_timeout: Duration::from_secs(2),
            queue_depth: RELAY_QUEUE_DEPTH,
        }
    }
}

// ---------------------------------------------------------------------------
// Provider selection
// ---------------------------------------------------------------------------

/// TS `isOpenAIHost`: `api.openai.com`, `openai.com` or any `*.openai.com`.
pub fn is_openai_host(url: Option<&str>) -> bool {
    let Some(s) = url.filter(|s| !s.is_empty()) else { return false };
    let Ok(u) = url::Url::parse(s) else { return false };
    let Some(host) = u.host_str() else { return false };
    let host = host.to_ascii_lowercase();
    host == "api.openai.com" || host == "openai.com" || host.ends_with(".openai.com")
}

/// The upstream Realtime URL for a provider's `provider_url` and a model.
pub fn build_realtime_url(provider_url: Option<&str>, model_id: &str) -> String {
    let mut base = DEFAULT_REALTIME_BASE_URL.to_string();
    if let Some(pu) = provider_url.filter(|s| !s.is_empty()) {
        if let Ok(u) = url::Url::parse(pu) {
            if is_openai_host(Some(pu)) {
                base = format!("wss://{}/v1/realtime", u.host_str().unwrap_or("api.openai.com"));
            } else {
                // `replace(/^https?/, 'wss').replace(/\/chat\/completions$/, '/realtime')`
                let mut s = pu.to_string();
                if s.starts_with("https") {
                    s.replace_range(..5, "wss");
                } else if s.starts_with("http") {
                    s.replace_range(..4, "wss");
                }
                if let Some(stripped) = s.strip_suffix("/chat/completions") {
                    s = format!("{stripped}/realtime");
                }
                base = s;
            }
        }
    }
    // A fragment never reaches the server; drop it rather than append after it.
    if let Some(i) = base.find('#') {
        base.truncate(i);
    }
    let sep = match base.find('?') {
        None => "?",
        Some(_) if base.ends_with('?') || base.ends_with('&') => "",
        Some(_) => "&",
    };
    let encoded: String = form_urlencoded::byte_serialize(model_id.as_bytes()).collect();
    format!("{base}{sep}model={encoded}")
}

fn provider_is_realtime_capable(p: &Value) -> bool {
    let id = p.get("id").and_then(Value::as_str).unwrap_or("");
    !truthy(p.get("disabled"))
        && truthy(p.get("apiKey"))
        && (id.contains("openai") || is_openai_host(p.get("provider_url").and_then(Value::as_str)))
}

/// TS `pickRealtimeProvider` over an already loaded providers list: a random enabled
/// OpenAI provider listing the model, else a random enabled OpenAI provider.
pub fn pick_realtime_provider_from(providers: &Value, model_id: &str) -> Option<RealtimeConfig> {
    let list = providers.as_array()?;
    let capable: Vec<&Value> = list.iter().filter(|p| provider_is_realtime_capable(p)).collect();
    let listing: Vec<&Value> = capable
        .iter()
        .copied()
        .filter(|p| p.get("models").and_then(Value::as_object).is_some_and(|m| m.contains_key(model_id)))
        .collect();
    let pool = if listing.is_empty() { capable } else { listing };
    if pool.is_empty() {
        return None;
    }
    let selected = pool[rand::thread_rng().gen_range(0..pool.len())];
    let api_key = selected.get("apiKey").and_then(Value::as_str).filter(|k| !k.is_empty())?;
    Some(RealtimeConfig {
        url: build_realtime_url(selected.get("provider_url").and_then(Value::as_str), model_id),
        api_key: api_key.to_string(),
        model: model_id.to_string(),
    })
}

/// TS `pickRealtimeProvider(modelId)`.
pub async fn pick_realtime_provider(model_id: &str) -> Option<RealtimeConfig> {
    pick_realtime_provider_with(data_manager(), model_id).await
}

/// `pick_realtime_provider` over an explicit data manager.
pub async fn pick_realtime_provider_with(dm: &DataManager, model_id: &str) -> Option<RealtimeConfig> {
    let providers = dm.load(DataType::Providers).await;
    pick_realtime_provider_from(&providers, model_id)
}

// ---------------------------------------------------------------------------
// Client authentication / usage parsing / close codes
// ---------------------------------------------------------------------------

fn strip_bearer(v: &str) -> &str {
    let t = v.trim();
    match t.get(..6) {
        Some(prefix) if prefix.eq_ignore_ascii_case("bearer") && (t.len() == 6 || t[6..].starts_with(char::is_whitespace)) => t[6..].trim(),
        _ => t,
    }
}

fn key_from_subprotocol(p: &str) -> Option<&str> {
    let prefix = p.get(..KEY_SUBPROTOCOL_PREFIX.len())?;
    prefix.eq_ignore_ascii_case(KEY_SUBPROTOCOL_PREFIX).then(|| &p[KEY_SUBPROTOCOL_PREFIX.len()..])
}

/// The client's key: `authorization` (Bearer stripped) or `api-key` header, then the
/// `api-key` / `apikey` query parameter, then an `openai-insecure-api-key.<key>`
/// subprotocol. Empty values are skipped.
pub fn extract_client_api_key(headers: &IndexMap<String, String>, query: &IndexMap<String, QueryValue>) -> Option<String> {
    let from_headers = ["authorization", "api-key"].into_iter().filter_map(|h| headers.get(h)).map(|v| strip_bearer(v).to_string());
    let from_query = ["api-key", "apikey"].into_iter().filter_map(|q| query.get(q)).map(|v| v.first().trim().to_string());
    let from_protocol = headers
        .get("sec-websocket-protocol")
        .into_iter()
        .flat_map(|h| h.split(',').map(str::trim).filter_map(key_from_subprotocol).map(str::to_string).collect::<Vec<_>>());
    from_headers.chain(from_query).chain(from_protocol).find(|k| !k.is_empty())
}

/// Tokens to bill for an upstream text frame: `input_tokens + output_tokens` of a
/// `response.done` event's `response.usage`, when positive.
pub fn realtime_usage_total(text: &str) -> Option<f64> {
    if !text.contains("response.done") {
        return None;
    }
    let event: Value = serde_json::from_str(text).ok()?;
    if event.get("type").and_then(Value::as_str) != Some("response.done") {
        return None;
    }
    let usage = event.get("response")?.get("usage").filter(|u| truthy(Some(u)))?;
    let count = |k: &str| usage.get(k).and_then(Value::as_f64).filter(|f| f.is_finite()).unwrap_or(0.0);
    let total = count("input_tokens") + count("output_tokens");
    (total > 0.0).then_some(total)
}

/// True for a close code that may appear in a close frame.
pub fn is_sendable_close_code(code: u16) -> bool {
    matches!(code, 1000..=1003 | 1007..=1014 | 3000..=4999)
}

fn truncate_reason(reason: &str) -> String {
    if reason.len() <= MAX_CLOSE_REASON_BYTES {
        return reason.to_string();
    }
    let mut end = MAX_CLOSE_REASON_BYTES;
    while !reason.is_char_boundary(end) {
        end -= 1;
    }
    reason[..end].to_string()
}

/// Close code + reason for the client after the upstream closed with `frame`.
pub fn client_close_for_upstream_close(frame: Option<(u16, &str)>) -> (u16, String) {
    match frame {
        Some((code, reason)) if is_sendable_close_code(code) => (code, truncate_reason(reason)),
        _ => (1000, String::new()),
    }
}

/// Close frame for the upstream after the client closed (`info` = compat close info:
/// None / 1006 when the client vanished, 1005 when it sent an empty close frame).
pub fn upstream_close_for_client_close(info: Option<(u16, String)>) -> Option<CloseFrame<'static>> {
    match info {
        Some((1005, _)) => None,
        Some((code, reason)) if is_sendable_close_code(code) => Some(CloseFrame { code: CloseCode::from(code), reason: truncate_reason(&reason).into() }),
        _ => Some(CloseFrame { code: CloseCode::Away, reason: "".into() }),
    }
}

fn error_event(kind: &str, message: &str) -> Value {
    json!({ "type": "error", "error": { "type": kind, "message": message } })
}

async fn send_error_and_close(sender: &WsSender, kind: &str, message: &str, code: u16) {
    sender.send_json(&error_event(kind, message)).await;
    sender.close(code, "").await;
}

fn message_len(m: &WsMessage) -> usize {
    match m {
        WsMessage::Text(t) => t.len(),
        WsMessage::Binary(b) => b.len(),
    }
}

fn to_upstream(m: WsMessage) -> Message {
    match m {
        WsMessage::Text(t) => Message::Text(t),
        WsMessage::Binary(b) => Message::Binary(b.to_vec()),
    }
}

// ---------------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------------

type Upstream = WebSocketStream<MaybeTlsStream<TcpStream>>;

struct Endpoint {
    dm: Option<DataManager>,
    settings: RealtimeSettings,
}

impl Endpoint {
    fn dm(&self) -> &DataManager {
        self.dm.as_ref().unwrap_or_else(|| data_manager())
    }
}

struct SetupError {
    kind: &'static str,
    message: &'static str,
}

struct Ready {
    upstream: Upstream,
    api_key: String,
    user_id: Option<String>,
}

/// Messages received before the upstream is open, with count and byte caps.
struct PendingBuffer {
    items: Vec<WsMessage>,
    bytes: usize,
}

impl PendingBuffer {
    fn push(&mut self, m: WsMessage, s: &RealtimeSettings) -> bool {
        let len = message_len(&m);
        if self.items.len() >= s.max_buffered_messages || self.bytes + len > s.max_buffered_bytes {
            return false;
        }
        self.bytes += len;
        self.items.push(m);
        true
    }
}

fn upstream_ws_config(s: &RealtimeSettings) -> WebSocketConfig {
    WebSocketConfig {
        max_message_size: Some(s.max_message_size.max(1)),
        max_frame_size: Some(s.max_message_size.clamp(1, 16 << 20)),
        ..WebSocketConfig::default()
    }
}

async fn connect_upstream(config: &RealtimeConfig, s: &RealtimeSettings) -> Result<Upstream, SetupError> {
    let build = || -> anyhow::Result<_> {
        let mut request = config.url.as_str().into_client_request()?;
        let headers = request.headers_mut();
        let mut auth = HeaderValue::from_str(&format!("Bearer {}", config.api_key))?;
        auth.set_sensitive(true);
        headers.insert("Authorization", auth);
        headers.insert("OpenAI-Beta", HeaderValue::from_static("realtime=v1"));
        Ok(request)
    };
    let request = match build() {
        Ok(r) => r,
        Err(err) => {
            log_error(&json!({ "message": "Realtime Connection Setup Error", "error": { "message": err.to_string() } }), None);
            return Err(SetupError { kind: "server_error", message: "Failed to connect to provider." });
        }
    };
    let connect = tokio_tungstenite::connect_async_with_config(request, Some(upstream_ws_config(s)), true);
    match tokio::time::timeout(s.upstream_connect_timeout, connect).await {
        Err(_) => Err(SetupError { kind: "connection_error", message: "Upstream connection failed to establish in time." }),
        Ok(Err(err)) => {
            log_error(&json!({ "message": "Realtime Upstream Error", "error": { "message": err.to_string() } }), None);
            Err(SetupError { kind: "server_error", message: "Upstream connection error." })
        }
        Ok(Ok((ws, _response))) => Ok(ws),
    }
}

async fn setup(ep: &Endpoint, ctx: &WsRequestContext, candidate: Option<String>, authenticated: &AtomicBool) -> Result<Ready, SetupError> {
    let Some(api_key) = candidate else {
        return Err(SetupError { kind: "invalid_request_error", message: "Missing API key." });
    };
    let validation = match validate_api_key_and_usage_with(ep.dm(), &api_key).await {
        Ok(v) => v,
        Err(err) => {
            log_error(&json!({ "message": "Realtime API key validation failed", "error": anyhow_to_value(&err) }), None);
            return Err(SetupError { kind: "server_error", message: "Failed to validate API key." });
        }
    };
    let user = match (validation.valid, validation.user_data) {
        (true, Some(user)) => user,
        _ => return Err(SetupError { kind: "invalid_request_error", message: "Invalid API key." }),
    };
    authenticated.store(true, Ordering::Release);

    let model_id = ctx.query.get("model").map(|v| v.first().to_string()).unwrap_or_default();
    if model_id.is_empty() {
        return Err(SetupError { kind: "invalid_request_error", message: "Model parameter is required." });
    }
    let Some(config) = pick_realtime_provider_with(ep.dm(), &model_id).await else {
        return Err(SetupError { kind: "server_error", message: "No available provider for Realtime API." });
    };
    let upstream = connect_upstream(&config, &ep.settings).await?;
    Ok(Ready { upstream, api_key, user_id: user.user_id() })
}

enum RelayEnd {
    /// The client closed or went away.
    Client,
    /// The upstream sent a close frame.
    UpstreamClosed(Option<(u16, String)>),
    /// The upstream failed (read/write error).
    UpstreamError(String),
    /// The upstream connection ended without a close frame.
    UpstreamDropped,
}

fn track_usage(ep: &Endpoint, text: &str, api_key: &str, user_id: &Option<String>) {
    let Some(total) = realtime_usage_total(text) else { return };
    let dm = ep.dm().clone();
    let api_key = api_key.to_string();
    let user_id = user_id.clone();
    tokio::spawn(async move {
        if let Err(err) = update_user_token_usage_with(&dm, total, &api_key, TokenUsageOptions::default()).await {
            log_error(
                &json!({
                    "message": "Realtime usage update failed",
                    "error": anyhow_to_value(&err),
                    "apiKey": redact_token(Some(&api_key)),
                    "userId": user_id,
                    "totalTokens": total,
                }),
                None,
            );
        }
    });
}

async fn run_session(ep: Arc<Endpoint>, mut conn: WsConn, ctx: WsRequestContext) {
    let sender = conn.sender.clone();
    let candidate = extract_client_api_key(&ctx.headers, &ctx.query);
    let authenticated = AtomicBool::new(false);
    let mut pending = PendingBuffer { items: Vec::new(), bytes: 0 };

    // 1-3. Authenticate and connect upstream while buffering client frames.
    let ready = {
        let fut = setup(&ep, &ctx, candidate, &authenticated);
        tokio::pin!(fut);
        loop {
            tokio::select! {
                biased;
                r = &mut fut => break r,
                m = conn.recv() => match m {
                    // Client left: dropping the setup future aborts the upstream connect.
                    None => return,
                    Some(m) => {
                        if !pending.push(m, &ep.settings) {
                            let message = if authenticated.load(Ordering::Acquire) {
                                "Message buffer limit exceeded before upstream connection."
                            } else {
                                "Message buffer limit exceeded before authentication."
                            };
                            send_error_and_close(&sender, "rate_limit_error", message, 1000).await;
                            return;
                        }
                    }
                }
            }
        }
    };
    let Ready { upstream, api_key, user_id } = match ready {
        Ok(r) => r,
        Err(e) => {
            send_error_and_close(&sender, e.kind, e.message, 1000).await;
            return;
        }
    };

    let (mut up_tx, mut up_rx) = upstream.split();
    let mut flush_error = None;
    for m in pending.items.drain(..) {
        if let Err(err) = up_tx.send(to_upstream(m)).await {
            flush_error = Some(RelayEnd::UpstreamError(err.to_string()));
            break;
        }
    }

    // 4. Relay both directions; each send awaits its bounded queue (backpressure).
    let end = match flush_error {
        Some(e) => e,
        None => {
            let c2u = async {
                while let Some(m) = conn.recv().await {
                    if let Err(err) = up_tx.send(to_upstream(m)).await {
                        return RelayEnd::UpstreamError(err.to_string());
                    }
                }
                RelayEnd::Client
            };
            let u2c = async {
                while let Some(frame) = up_rx.next().await {
                    let delivered = match frame {
                        Ok(Message::Text(text)) => {
                            track_usage(&ep, &text, &api_key, &user_id);
                            sender.send_text(text).await
                        }
                        Ok(Message::Binary(data)) => sender.send_binary(data.into()).await,
                        Ok(Message::Close(frame)) => {
                            return RelayEnd::UpstreamClosed(frame.map(|f| (u16::from(f.code), f.reason.into_owned())));
                        }
                        Ok(_) => true, // ping/pong are answered by tungstenite
                        Err(err) => return RelayEnd::UpstreamError(err.to_string()),
                    };
                    if !delivered {
                        return RelayEnd::Client;
                    }
                }
                RelayEnd::UpstreamDropped
            };
            tokio::select! {
                e = c2u => e,
                e = u2c => e,
            }
        }
    };

    let grace = ep.settings.close_handshake_timeout;
    match end {
        RelayEnd::Client => {
            let frame = upstream_close_for_client_close(conn.close_info());
            let _ = tokio::time::timeout(grace, async {
                if up_tx.send(Message::Close(frame)).await.is_err() {
                    return;
                }
                while let Some(Ok(m)) = up_rx.next().await {
                    if m.is_close() {
                        break;
                    }
                }
            })
            .await;
        }
        RelayEnd::UpstreamClosed(frame) => {
            let (code, reason) = client_close_for_upstream_close(frame.as_ref().map(|(c, r)| (*c, r.as_str())));
            sender.close(code, &reason).await;
            // Flush tungstenite's queued close reply to the upstream.
            let _ = tokio::time::timeout(grace, up_tx.close()).await;
        }
        RelayEnd::UpstreamError(err) => {
            log_error(&json!({ "message": "Realtime Upstream Error", "error": { "message": err } }), None);
            send_error_and_close(&sender, "server_error", "Upstream connection error.", 1011).await;
        }
        RelayEnd::UpstreamDropped => {
            sender.close(1011, "Upstream connection closed unexpectedly").await;
        }
    }
}

/// Route options for `/v1/realtime` (message cap and per-direction queue depths).
pub fn realtime_route_options(s: &RealtimeSettings) -> WsRouteOptions {
    WsRouteOptions { max_message_size: s.max_message_size.max(1), inbound_queue: s.queue_depth.max(1), outbound_queue: s.queue_depth.max(1) }
}

/// TS `attachRealtimeWebSocket(app)`: registers `/v1/realtime`.
pub fn attach_realtime_web_socket(server: &mut compat::Server) {
    attach_realtime_web_socket_with(server, None, RealtimeSettings::default());
}

/// `attach_realtime_web_socket` with an explicit data manager (None = process-wide)
/// and limits.
pub fn attach_realtime_web_socket_with(server: &mut compat::Server, dm: Option<DataManager>, settings: RealtimeSettings) {
    let options = realtime_route_options(&settings);
    let ep = Arc::new(Endpoint { dm, settings });
    server.ws_with_options(
        REALTIME_PATH,
        compat::ws_handler(move |conn, ctx| {
            let ep = ep.clone();
            async move { run_session(ep, conn, ctx).await }
        }),
        options,
    );
}

#[cfg(test)]
mod tests;
