//! Port of `apps/api/ws/wsServer.ts`.
//!
//! JSON-over-WebSocket chat endpoint at `/ws`:
//! - `{ "type": "auth", "apiKey": "..." }` -> `{ "type": "auth.ok", "tier", "role" }`
//!   (or `{ "type": "auth.ok", "already": true }` on a second auth);
//! - `{ "type": "ping" }` -> `{ "type": "pong" }`;
//! - `{ "type": "chat.completions", "model", "messages", "requestId"?, "stream"?,
//!   "tools"?, "tool_choice"?, "reasoning"?, "reasoning_effort"? }` ->
//!   `chat.start`, then (when streaming) OpenAI `chat.completion.chunk` objects, then
//!   `chat.complete` with an OpenAI `chat.completion` body, `latencyMs`, `providerId`;
//!   image/video generation models are served through `openai_fallbacks`;
//! - errors are `{ "type": "error", "code", "message", "requestId"? }`.
//!
//! Every message counts against a rate limit: before authentication 1/s, 5/min and
//! 50/day per connection; after it the key's tier `rps`/`rpm`/`rpd`, counted fleet-wide
//! through the shared Redis counters (`ws:ratelimit:*`) when Redis is ready, otherwise
//! per connection. Messages published with [`publish_ws_broadcast`] on the Redis channel
//! `anygpt:ws:broadcast` are delivered to every connected client of every instance.
//!
//! Fixes:
//! - Video jobs started over `/ws` are put in the video request cache, so they can be
//!   polled at `GET /v1/videos/:id` (the TS never cached them).
//! - Rate-limit bypass: the TS cached the shared Redis snapshot per connection for
//!   150 ms and admitted every message in that window against the cached counts
//!   without incrementing them, so a burst (or many connections) could exceed the
//!   tier's `rps`. Every message now increments the shared counters.
//! - Off-by-one in the shared (Redis) limit: the counters are read after this
//!   message's increment, but were compared with `>=`, so a tier admitted only
//!   `limit - 1` messages per window (`rps: 1` rejected everything once Redis was
//!   up). They are compared with `>` now, matching the per-connection fallback.
//! - Streaming chat could select a provider in passthrough mode, whose raw SSE the WS
//!   loop ignored (the client got an empty completion); passthrough is disabled here.
//! - A non-string `model` threw inside the message handler (unhandled rejection, the
//!   client never got an answer); it is now a `bad_request`.
//! - `UPSTREAM_TIMEOUT_MS` that isn't a number gave a `NaN` timeout; it falls back to
//!   120000 ms.
//! - Inbound messages are capped at `WS_MAX_MESSAGE_BYTES` (default 16 MiB, Bun's
//!   default `maxPayloadLength`, which the TS relied on); bigger ones close with 1009.
//! - Messages of one connection are still handled concurrently (as the TS event
//!   handlers were), but at most `WS_MAX_CONCURRENT_MESSAGES` (default 16) at a time;
//!   further messages wait, so one socket can't start unbounded upstream work.
//! - The rate check of a connection is serialized, so concurrent messages can't both
//!   pass a window that only had room for one.
//! - Broadcast delivery doesn't block on a slow client: each send is bounded by a
//!   timeout (2 s) and clients are served concurrently.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::{json, Map, Value};

use crate::modules::content_extraction::{extract_image_url_from_messages, extract_text_from_messages};
use crate::modules::db;
use crate::modules::error_logger::log_error;
use crate::modules::middleware_factory::normalize_api_key;
use crate::modules::openai_fallbacks::{
    build_video_generation_started_content, request_image_edit_from_reference, request_image_generation, request_video_generation,
    RequestImageEditFromReferenceParams, RequestImageGenerationParams, RequestVideoGenerationParams,
};
use crate::modules::openai_route_utils::{compose_assistant_content, is_nano_banana_model, is_non_chat_model, NonChatModelKind};
use crate::modules::rate_limit_redis::increment_shared_rate_limit_counters;
use crate::modules::token_estimation::{estimate_tokens_from_text, Direction};
use crate::modules::user_data::{normalize_tier_rate_limits, update_user_token_usage, validate_api_key_and_usage, TokenUsageOptions};
use crate::providers::handler::{handle_messages, handle_streaming_messages, HandleOptions, StreamEvent};
use crate::providers::interfaces::{IMessage, MessageModel};
use crate::support::compat::{self, WsConn, WsMessage, WsRequestContext, WsRouteOptions, WsSender};
use crate::support::env;
use crate::support::js::{js_number, js_string, now_ms, truthy};

/// Route path.
pub const WS_PATH: &str = "/ws";
/// Redis pub/sub channel for cross-instance broadcasts.
pub const WS_BROADCAST_CHANNEL: &str = "anygpt:ws:broadcast";
const WS_RATE_PREFIX: &str = "ws:ratelimit:";
const UNAUTH_RPS: usize = 1;
const UNAUTH_RPM: usize = 5;
const UNAUTH_RPD: usize = 50;
const BROADCAST_SEND_TIMEOUT: Duration = Duration::from_secs(2);

/// `Math.max(1000, Number(process.env.UPSTREAM_TIMEOUT_MS ?? 120_000))`
static WS_UPSTREAM_TIMEOUT_MS: Lazy<u64> = Lazy::new(|| {
    let n = env::number("UPSTREAM_TIMEOUT_MS", 120_000.0);
    if n.is_nan() {
        120_000
    } else {
        n.max(1000.0).min(u64::MAX as f64) as u64
    }
});

static WS_MAX_MESSAGE_BYTES: Lazy<usize> =
    Lazy::new(|| env::number_or_default_min("WS_MAX_MESSAGE_BYTES", 16.0 * 1024.0 * 1024.0, 1024.0) as usize);
static WS_MAX_CONCURRENT_MESSAGES: Lazy<usize> =
    Lazy::new(|| env::number_or_default_min("WS_MAX_CONCURRENT_MESSAGES", 16.0, 1.0) as usize);

/// Connected clients (`wsClients`).
static WS_CLIENTS: Lazy<Mutex<HashMap<u64, WsSender>>> = Lazy::new(|| Mutex::new(HashMap::new()));
static NEXT_CLIENT_ID: AtomicU64 = AtomicU64::new(1);
static SUBSCRIBER_STARTED: AtomicBool = AtomicBool::new(false);

/// Number of connected `/ws` clients.
pub fn ws_client_count() -> usize {
    WS_CLIENTS.lock().len()
}

/// The JS number form of `n` (whole numbers as integers).
fn js_num(n: f64) -> Value {
    if n.is_finite() && n.fract() == 0.0 && n.abs() < 9.007_199_254_740_992e15 {
        Value::from(n as i64)
    } else {
        serde_json::Number::from_f64(n).map(Value::Number).unwrap_or(Value::Null)
    }
}

/// Redact an API key for logs (`***` + last 4).
fn redact_api_key(api_key: Option<&str>) -> Option<String> {
    let k = api_key?;
    if k.is_empty() {
        return None;
    }
    let chars: Vec<char> = k.chars().collect();
    Some(if chars.len() > 4 { format!("***{}", chars[chars.len() - 4..].iter().collect::<String>()) } else { "***".to_string() })
}

/// `validateContentItems(content)`
pub fn validate_content_items(content: &[Value]) -> bool {
    content.iter().all(|item| {
        let Some(obj) = item.as_object() else { return false };
        let Some(t) = obj.get("type").and_then(Value::as_str) else { return false };
        !(t == "text" && !obj.get("text").map(Value::is_string).unwrap_or(false))
    })
}

/// `mergeToolCalls(accumulated, calls)`
fn merge_tool_calls(accumulated: Option<Vec<Value>>, calls: Option<&Vec<Value>>) -> Option<Vec<Value>> {
    match calls {
        Some(c) if !c.is_empty() => {
            let mut acc = accumulated.unwrap_or_default();
            acc.extend(c.iter().cloned());
            Some(acc)
        }
        _ => accumulated,
    }
}

/// `computeFinishReason(explicit, toolCalls)`
pub fn compute_finish_reason(explicit: Option<&str>, tool_calls: Option<&Vec<Value>>) -> String {
    if let Some(e) = explicit.filter(|s| !s.is_empty()) {
        return e.to_string();
    }
    if tool_calls.is_some_and(|t| !t.is_empty()) {
        "tool_calls".into()
    } else {
        "stop".into()
    }
}

/// `computeTokenUsage(usage, text)`
pub fn compute_token_usage(usage: Option<f64>, text: &str) -> f64 {
    match usage {
        Some(u) if u.is_finite() && u >= 0.0 => u,
        _ => estimate_tokens_from_text(text, Direction::Output),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct TierLimits {
    rps: f64,
    rpm: f64,
    rpd: f64,
}

#[derive(Default)]
struct RateWindows {
    second: VecDeque<i64>,
    minute: VecDeque<i64>,
    day: VecDeque<i64>,
}

impl RateWindows {
    fn prune(&mut self, now: i64) {
        for (w, span) in [(&mut self.second, 1000), (&mut self.minute, 60_000), (&mut self.day, 86_400_000)] {
            let cutoff = now - span;
            while w.front().is_some_and(|t| *t < cutoff) {
                w.pop_front();
            }
        }
    }
    fn push(&mut self, now: i64) {
        self.second.push_back(now);
        self.minute.push_back(now);
        self.day.push_back(now);
    }
}

#[derive(Default)]
struct WsClientContext {
    api_key: Option<String>,
    user_id: Option<String>,
    user_tier: Option<String>,
    tier_limits: Option<TierLimits>,
    authenticated: bool,
}

struct Connection {
    sender: WsSender,
    headers: indexmap::IndexMap<String, String>,
    ctx: Mutex<WsClientContext>,
    rate: tokio::sync::Mutex<RateWindows>,
}

impl Connection {
    async fn send(&self, data: Value) {
        // A closed socket just drops the message (Bun's `send` doesn't throw either).
        let _ = self.sender.send_text(data.to_string()).await;
    }

    async fn send_error(&self, code: &str, message: &str, request_id: Option<&Value>) {
        let mut m = Map::new();
        m.insert("type".into(), json!("error"));
        m.insert("code".into(), json!(code));
        m.insert("message".into(), json!(message));
        if let Some(r) = request_id {
            m.insert("requestId".into(), r.clone());
        }
        self.send(Value::Object(m)).await;
    }

    /// `rateCheck()`
    async fn rate_check(&self) -> bool {
        let mut rate = self.rate.lock().await;
        let now = now_ms();
        rate.prune(now);
        let (api_key, limits) = {
            let c = self.ctx.lock();
            (c.api_key.clone(), c.tier_limits)
        };
        let (Some(api_key), Some(limits)) = (api_key, limits) else {
            if rate.second.len() >= UNAUTH_RPS || rate.minute.len() >= UNAUTH_RPM || rate.day.len() >= UNAUTH_RPD {
                return false;
            }
            rate.push(now);
            return true;
        };
        if limits.rps < 0.0 || limits.rpm < 0.0 || limits.rpd < 0.0 {
            let msg = "Invalid rate limit configuration detected";
            log_error(
                &json!({ "message": msg, "errorMessage": msg, "tierLimits": { "rps": limits.rps, "rpm": limits.rpm, "rpd": limits.rpd } }),
                None,
            );
            self.send(json!({
                "type": "error",
                "code": "config",
                "message": "Server rate limit configuration is invalid. Please contact support.",
            }))
            .await;
            return false;
        }
        let redis = db::redis();
        let shared = increment_shared_rate_limit_counters(redis.as_deref(), WS_RATE_PREFIX, &api_key, None).await;
        if let Some(shared) = shared {
            // The shared counts already include this message (post-increment), so
            // the message fits while the count is within the limit.
            if limits.rps > 0.0 && shared.rps > limits.rps {
                return false;
            }
            if limits.rpm > 0.0 && shared.rpm > limits.rpm {
                return false;
            }
            if limits.rpd > 0.0 && shared.rpd > limits.rpd {
                return false;
            }
            rate.push(now);
            return true;
        }
        let over = |n: usize, limit: f64| limit > 0.0 && n as f64 >= limit;
        if over(rate.second.len(), limits.rps) || over(rate.minute.len(), limits.rpm) || over(rate.day.len(), limits.rpd) {
            return false;
        }
        rate.push(now);
        true
    }
}

/// `publishWsBroadcast(payload)`: publish to every instance's `/ws` clients.
pub async fn publish_ws_broadcast(payload: &Value) {
    let Some(redis) = db::redis_ready() else { return };
    if let Err(err) = redis.publish(WS_BROADCAST_CHANNEL, &payload.to_string()).await {
        tracing::warn!("[WS PubSub] Failed to publish broadcast: {err:#}");
    }
}

/// Deliver one broadcast payload (already-serialized JSON text) to every local client.
pub async fn deliver_ws_broadcast_locally(text: &str) {
    let parsed: Value = match serde_json::from_str(text) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!("[WS PubSub] Failed to process incoming broadcast: {err}");
            return;
        }
    };
    let out = parsed.to_string();
    let senders: Vec<WsSender> = WS_CLIENTS.lock().values().cloned().collect();
    futures::future::join_all(senders.into_iter().map(|s| {
        let out = out.clone();
        async move {
            let _ = tokio::time::timeout(BROADCAST_SEND_TIMEOUT, s.send_text(out)).await;
        }
    }))
    .await;
}

/// Subscribe (once per process) to the broadcast channel.
fn start_broadcast_subscriber() {
    if SUBSCRIBER_STARTED.swap(true, Ordering::SeqCst) {
        return;
    }
    let Some(redis) = db::redis() else { return };
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        SUBSCRIBER_STARTED.store(false, Ordering::SeqCst);
        return;
    };
    handle.spawn(async move {
        let mut rx = redis.on_message();
        if let Err(err) = redis.subscribe(WS_BROADCAST_CHANNEL).await {
            tracing::warn!("[WS PubSub] Failed to subscribe to channel: {err:#}");
            log_error(&json!({ "message": "[WS PubSub] Redis subscriber client error", "errorMessage": format!("{err:#}") }), None);
            return;
        }
        tracing::info!("[WS PubSub] Redis subscriber client is ready");
        loop {
            match rx.recv().await {
                Ok(msg) if msg.channel == WS_BROADCAST_CHANNEL => deliver_ws_broadcast_locally(&msg.message).await,
                Ok(_) => {}
                Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                    tracing::warn!("[WS PubSub] Dropped {n} broadcast messages (subscriber lagging).");
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => return,
            }
        }
    });
}

/// Route options for `/ws`.
pub fn ws_route_options() -> WsRouteOptions {
    WsRouteOptions { max_message_size: *WS_MAX_MESSAGE_BYTES, ..WsRouteOptions::default() }
}

/// `attachWebSocket(app)`: register `/ws` and start the broadcast subscriber.
pub fn attach_web_socket(server: &mut compat::Server) {
    start_broadcast_subscriber();
    server.ws_with_options(WS_PATH, compat::ws_handler(handle_connection), ws_route_options());
}

async fn handle_connection(mut conn: WsConn, req: WsRequestContext) {
    let id = NEXT_CLIENT_ID.fetch_add(1, Ordering::Relaxed);
    let connection = Arc::new(Connection {
        sender: conn.sender.clone(),
        headers: req.headers.clone(),
        ctx: Mutex::new(WsClientContext::default()),
        rate: tokio::sync::Mutex::new(RateWindows::default()),
    });
    WS_CLIENTS.lock().insert(id, conn.sender.clone());
    let permits = Arc::new(tokio::sync::Semaphore::new(*WS_MAX_CONCURRENT_MESSAGES));
    let mut tasks = tokio::task::JoinSet::new();

    while let Some(msg) = conn.recv().await {
        let Ok(permit) = permits.clone().acquire_owned().await else { break };
        let c = connection.clone();
        tasks.spawn(async move {
            handle_message(&c, msg).await;
            drop(permit);
        });
        // Reap finished tasks so the set doesn't grow on long-lived sockets.
        while tasks.try_join_next().is_some() {}
    }
    WS_CLIENTS.lock().remove(&id);
    // The socket is gone: in-flight work has nobody to answer.
    tasks.abort_all();
}

async fn handle_message(conn: &Connection, raw: WsMessage) {
    let text = match raw {
        WsMessage::Text(t) => t,
        WsMessage::Binary(b) => String::from_utf8_lossy(&b).into_owned(),
    };
    let payload: Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(_) => return conn.send_error("bad_json", "Invalid JSON payload", None).await,
    };
    if !conn.rate_check().await {
        return conn.send_error("rate_limited", "Rate limit exceeded", None).await;
    }
    match payload.get("type").and_then(Value::as_str) {
        Some("ping") => conn.send(json!({ "type": "pong" })).await,
        Some("auth") => handle_auth(conn, &payload).await,
        Some("chat.completions") => handle_chat(conn, &payload).await,
        _ => conn.send_error("unknown_type", "Unknown message type", None).await,
    }
}

async fn handle_auth(conn: &Connection, payload: &Value) {
    if conn.ctx.lock().authenticated {
        return conn.send(json!({ "type": "auth.ok", "already": true })).await;
    }
    let Some(api_key) = normalize_api_key(payload.get("apiKey").and_then(Value::as_str)) else {
        return conn.send_error("auth", "apiKey required", None).await;
    };
    match validate_api_key_and_usage(&api_key).await {
        Ok(v) => {
            let (Some(user), Some(limits), true) = (v.user_data.as_ref(), v.tier_limits.as_ref(), v.valid) else {
                return conn.send_error("auth", v.error.as_deref().unwrap_or("Invalid key"), None).await;
            };
            let normalized = normalize_tier_rate_limits(limits);
            let num = |k: &str| normalized.get(k).map(js_number).unwrap_or(0.0);
            {
                let mut c = conn.ctx.lock();
                c.api_key = Some(api_key);
                c.user_id = user.user_id();
                c.user_tier = user.tier();
                c.tier_limits = Some(TierLimits { rps: num("rps"), rpm: num("rpm"), rpd: num("rpd") });
                c.authenticated = true;
            }
            let mut m = Map::new();
            m.insert("type".into(), json!("auth.ok"));
            if let Some(t) = user.get("tier") {
                m.insert("tier".into(), t.clone());
            }
            if let Some(r) = user.get("role") {
                m.insert("role".into(), r.clone());
            }
            conn.send(Value::Object(m)).await;
        }
        Err(err) => {
            log_error(&json!({ "message": "WS auth error", "errorMessage": err.to_string(), "errorStack": format!("{err:?}") }), None);
            conn.send_error("auth", "Internal auth error", None).await;
        }
    }
}

/// `chatcmpl-${requestId || Date.now()}`
fn completion_id(request_id: Option<&Value>) -> String {
    match request_id {
        Some(r) if truthy(Some(r)) => format!("chatcmpl-{}", js_string(r)),
        _ => format!("chatcmpl-{}", now_ms()),
    }
}

/// The `chat.complete` envelope.
fn chat_complete(request_id: Option<&Value>, response: Value, latency_ms: i64, provider_id: Option<&str>) -> Value {
    let mut m = Map::new();
    m.insert("type".into(), json!("chat.complete"));
    if let Some(r) = request_id {
        m.insert("requestId".into(), r.clone());
    }
    m.insert("response".into(), response);
    m.insert("latencyMs".into(), json!(latency_ms));
    if let Some(p) = provider_id {
        m.insert("providerId".into(), json!(p));
    }
    Value::Object(m)
}

fn completion_body(id: String, created: i64, model: &Value, content: &str, tool_calls: Option<&Vec<Value>>, finish_reason: &str, total_tokens: f64) -> Value {
    let mut message = Map::new();
    message.insert("role".into(), json!("assistant"));
    message.insert("content".into(), json!(content));
    if let Some(tc) = tool_calls.filter(|t| !t.is_empty()) {
        message.insert("tool_calls".into(), json!(tc));
    }
    json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{ "index": 0, "message": Value::Object(message), "finish_reason": finish_reason }],
        "usage": { "total_tokens": js_num(total_tokens) },
    })
}

fn stream_chunk(id: &str, created: i64, model: &Value, delta: Map<String, Value>, finish_reason: Option<&str>) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{ "index": 0, "delta": Value::Object(delta), "finish_reason": finish_reason }],
    })
}

async fn record_usage(tokens: f64, api_key: &str) -> anyhow::Result<()> {
    update_user_token_usage(tokens, api_key, TokenUsageOptions::default()).await
}

fn error_text(err: &anyhow::Error, fallback: &str) -> String {
    let msg = err.to_string();
    if msg.is_empty() {
        fallback.to_string()
    } else {
        msg
    }
}

fn log_ws_error(message: &str, err: &anyhow::Error) {
    log_error(&json!({ "message": message, "errorMessage": err.to_string(), "errorStack": format!("{err:?}") }), None);
}

async fn handle_chat(conn: &Connection, payload: &Value) {
    let (authenticated, api_key, user_tier, user_id) = {
        let c = conn.ctx.lock();
        (c.authenticated, c.api_key.clone(), c.user_tier.clone(), c.user_id.clone())
    };
    let (true, Some(api_key)) = (authenticated, api_key) else {
        return conn.send_error("auth_required", "Authenticate first", None).await;
    };
    let model_value = payload.get("model").cloned().unwrap_or(Value::Null);
    let messages = payload.get("messages").and_then(Value::as_array);
    let request_id = payload.get("requestId");
    let stream = truthy(payload.get("stream"));
    let model = match (&model_value, messages) {
        (Value::String(s), Some(m)) if !s.is_empty() && !m.is_empty() => s.clone(),
        _ => return conn.send_error("bad_request", "model and messages[] required", request_id).await,
    };
    let messages = messages.cloned().unwrap_or_default();
    match messages.last().and_then(|m| m.get("content")) {
        Some(Value::String(_)) => {}
        Some(Value::Array(items)) => {
            if !validate_content_items(items) {
                return conn.send_error("bad_request", "Last message content array contains invalid items", request_id).await;
            }
        }
        _ => return conn.send_error("bad_request", "Last message content must be string or array", request_id).await,
    }

    // `reasoning_effort` overrides the legacy `reasoning` object's effort.
    let mut reasoning = match payload.get("reasoning") {
        Some(Value::Object(o)) => o.clone(),
        Some(Value::Array(a)) => a.iter().enumerate().map(|(i, v)| (i.to_string(), v.clone())).collect(),
        _ => Map::new(),
    };
    if let Some(effort) = payload.get("reasoning_effort") {
        reasoning.insert("effort".into(), effort.clone());
    }
    let mut overrides = Map::new();
    if let Some(tools) = payload.get("tools").filter(|t| t.is_array()) {
        overrides.insert("tools".into(), tools.clone());
    }
    if let Some(tc) = payload.get("tool_choice") {
        overrides.insert("tool_choice".into(), tc.clone());
    }
    overrides.insert("reasoning".into(), Value::Object(reasoning));
    let service_tier = if user_tier.as_deref().unwrap_or("").to_lowercase() == "free" { "standard" } else { "priority" };
    overrides.insert("service_tier".into(), json!(service_tier));
    let handle_options = HandleOptions {
        request_id: request_id.map(js_string),
        disable_passthrough: true,
        message_overrides: overrides,
        ..Default::default()
    };

    let formatted_json = Value::Array(
        messages
            .iter()
            .map(|m| json!({ "role": m.get("role").cloned().unwrap_or(Value::Null), "content": m.get("content").cloned().unwrap_or(Value::Null) }))
            .collect(),
    );
    let formatted: Vec<IMessage> = messages
        .iter()
        .map(|m| IMessage {
            role: m.get("role").and_then(Value::as_str).map(str::to_string),
            content: m.get("content").cloned().unwrap_or(Value::Null),
            model: MessageModel { id: model.clone() },
            ..Default::default()
        })
        .collect();

    let started = now_ms();
    let mut start = Map::new();
    start.insert("type".into(), json!("chat.start"));
    if let Some(r) = request_id {
        start.insert("requestId".into(), r.clone());
    }
    conn.send(Value::Object(start)).await;
    let headers = Some(&conn.headers);
    let prompt_estimate = |prompt: &str| (prompt.encode_utf16().count() as f64 / 4.0).ceil() + 500.0;

    let non_chat = is_non_chat_model(&model);
    if non_chat == Some(NonChatModelKind::ImageGen) && !is_nano_banana_model(&model) {
        let prompt = extract_text_from_messages(&formatted_json);
        if prompt.is_empty() {
            return conn.send_error("bad_request", "prompt is required for image generation", request_id).await;
        }
        let generated = async {
            let image = match extract_image_url_from_messages(&formatted_json) {
                Some(image_url) => {
                    request_image_edit_from_reference(RequestImageEditFromReferenceParams {
                        model_id: model.clone(),
                        prompt: prompt.clone(),
                        image_url,
                        request_body: payload.clone(),
                        upstream_timeout_ms: *WS_UPSTREAM_TIMEOUT_MS,
                    })
                    .await?
                }
                None => {
                    request_image_generation(RequestImageGenerationParams {
                        model_id: model.clone(),
                        prompt: prompt.clone(),
                        request_body: payload.clone(),
                        upstream_timeout_ms: *WS_UPSTREAM_TIMEOUT_MS,
                        user_api_key: Some(api_key.clone()),
                        request_id: request_id.map(js_string),
                    })
                    .await?
                }
            };
            let mut content_text = compose_assistant_content(image.image_ref.as_deref().unwrap_or(""), None, headers);
            if content_text.is_empty() {
                content_text = "Image generation completed.".into();
            }
            let token_estimate = prompt_estimate(&prompt);
            record_usage(token_estimate, &api_key).await?;
            anyhow::Ok((content_text, token_estimate))
        }
        .await;
        return match generated {
            Ok((text, tokens)) => send_generated(conn, request_id, &model_value, started, stream, &text, tokens).await,
            Err(err) => {
                log_ws_error("WS image generation error", &err);
                conn.send_error("image_generation_error", &error_text(&err, "Image generation failed"), request_id).await
            }
        };
    }

    if non_chat == Some(NonChatModelKind::VideoGen) {
        let prompt = extract_text_from_messages(&formatted_json);
        if prompt.is_empty() {
            return conn.send_error("bad_request", "prompt is required for video generation", request_id).await;
        }
        let generated = async {
            let video = request_video_generation(RequestVideoGenerationParams {
                model_id: model.clone(),
                prompt: prompt.clone(),
                image_url: extract_image_url_from_messages(&formatted_json),
                request_body: payload.clone(),
                upstream_timeout_ms: *WS_UPSTREAM_TIMEOUT_MS,
                exclude_providers: None,
            })
            .await?;
            // Fix: the TS never cached WS-started video jobs, so `GET /v1/videos/:id`
            // could not find them. Cache them like the HTTP routes do.
            crate::routes::openai::media::video_cache::set_video_request_cache(&video.request_id, &video.provider).await;
            if let Some(owner) = user_id.as_deref() {
                crate::modules::video_ownership::record_owner(&video.request_id, owner).await;
            }
            let content_text = build_video_generation_started_content(&video.request_id);
            let token_estimate = prompt_estimate(&prompt);
            record_usage(token_estimate, &api_key).await?;
            anyhow::Ok((content_text, token_estimate))
        }
        .await;
        return match generated {
            Ok((text, tokens)) => send_generated(conn, request_id, &model_value, started, stream, &text, tokens).await,
            Err(err) => {
                log_ws_error("WS video generation error", &err);
                conn.send_error("video_generation_error", &error_text(&err, "Video generation failed"), request_id).await
            }
        };
    }

    if stream {
        let result: anyhow::Result<()> = async {
            use futures::StreamExt;
            let mut events = handle_streaming_messages(formatted, &model, &api_key, handle_options);
            let created = started / 1000;
            let mut explicit_usage: Option<f64> = None;
            let mut provider_id: Option<String> = None;
            let mut tool_calls: Option<Vec<Value>> = None;
            let mut finish_reason: Option<String> = None;
            let mut full_content = String::new();
            let mut pending_reasoning = String::new();
            while let Some(event) = events.next().await {
                match event? {
                    StreamEvent::Chunk(chunk) => {
                        if let Some(r) = chunk.reasoning.as_deref().filter(|r| !r.is_empty()) {
                            pending_reasoning.push_str(r);
                        }
                        let has_tool_calls = chunk.tool_calls.as_ref().is_some_and(|t| !t.is_empty());
                        let mut visible = if has_tool_calls { String::new() } else { chunk.chunk.clone() };
                        if !visible.is_empty() && !pending_reasoning.is_empty() {
                            visible = compose_assistant_content(&visible, Some(&pending_reasoning), headers);
                            pending_reasoning.clear();
                        }
                        if has_tool_calls {
                            tool_calls = merge_tool_calls(tool_calls, chunk.tool_calls.as_ref());
                        }
                        full_content.push_str(&visible);
                        let fr = chunk.finish_reason.as_deref().filter(|f| !f.is_empty());
                        if let Some(f) = fr {
                            finish_reason = Some(f.to_string());
                        }
                        let mut delta = Map::new();
                        if !visible.is_empty() {
                            delta.insert("content".into(), json!(visible));
                        }
                        if let Some(tc) = chunk.tool_calls.as_ref().filter(|t| !t.is_empty()) {
                            delta.insert("tool_calls".into(), json!(tc));
                        }
                        conn.send(stream_chunk(&completion_id(request_id), created, &model_value, delta, fr)).await;
                    }
                    StreamEvent::Final(f) => {
                        explicit_usage = Some(f.token_usage);
                        if !f.provider_id.is_empty() {
                            provider_id = Some(f.provider_id.clone());
                        }
                        if f.tool_calls.as_ref().is_some_and(|t| !t.is_empty()) {
                            tool_calls = merge_tool_calls(tool_calls, f.tool_calls.as_ref());
                        }
                        if let Some(fr) = f.finish_reason.as_deref().filter(|f| !f.is_empty()) {
                            finish_reason = Some(fr.to_string());
                        }
                    }
                    // Not produced with passthrough disabled.
                    StreamEvent::Passthrough { .. } => {}
                }
            }
            let has_tools = tool_calls.as_ref().is_some_and(|t| !t.is_empty());
            if !has_tools {
                full_content = compose_assistant_content(&full_content, Some(&pending_reasoning), headers);
            }
            let total = compute_token_usage(explicit_usage, &full_content);
            if let Err(err) = record_usage(total, &api_key).await {
                log_error(
                    &json!({
                        "message": "Failed to update user token usage in WebSocket handler",
                        "apiKey": redact_api_key(Some(&api_key)),
                        "totalTokenUsage": js_num(total),
                        "requestId": request_id,
                        "error": err.to_string(),
                    }),
                    None,
                );
            }
            let body = completion_body(
                completion_id(request_id),
                created,
                &model_value,
                if has_tools { "" } else { &full_content },
                tool_calls.as_ref(),
                &compute_finish_reason(finish_reason.as_deref(), tool_calls.as_ref()),
                total,
            );
            conn.send(chat_complete(request_id, body, now_ms() - started, provider_id.as_deref())).await;
            Ok(())
        }
        .await;
        if let Err(err) = result {
            log_ws_error("WS stream error", &err);
            conn.send_error("stream_error", &error_text(&err, "Stream failed"), request_id).await;
        }
        return;
    }

    match handle_messages(&formatted, &model, &api_key, handle_options).await {
        Ok(result) => {
            let total = if result.token_usage.is_finite() { result.token_usage } else { estimate_tokens_from_text(&result.response, Direction::Output) };
            if let Err(err) = record_usage(total, &api_key).await {
                log_error(
                    &json!({
                        "message": "WS token usage update error (non-streaming)",
                        "errorMessage": err.to_string(),
                        "errorStack": format!("{err:?}"),
                        "context": { "apiKey": redact_api_key(Some(&api_key)), "totalTokens": js_num(total), "requestId": request_id },
                    }),
                    None,
                );
            }
            let has_tools = result.tool_calls.as_ref().is_some_and(|t| !t.is_empty());
            let content = if has_tools { String::new() } else { compose_assistant_content(&result.response, result.reasoning.as_deref(), headers) };
            let finish = match result.finish_reason.as_deref().filter(|f| !f.is_empty()) {
                Some(f) => f.to_string(),
                None if has_tools => "tool_calls".into(),
                None => "stop".into(),
            };
            let body = completion_body(completion_id(request_id), now_ms() / 1000, &model_value, &content, result.tool_calls.as_ref(), &finish, total);
            conn.send(chat_complete(request_id, body, now_ms() - started, Some(&result.provider_id))).await;
        }
        Err(err) => {
            log_ws_error("WS message error", &err);
            conn.send_error("internal", "Processing error", request_id).await;
        }
    }
}

/// The answer of the image/video generation paths (optional two stream chunks, then
/// `chat.complete` without `providerId`).
async fn send_generated(conn: &Connection, request_id: Option<&Value>, model: &Value, started: i64, stream: bool, content_text: &str, token_estimate: f64) {
    if stream {
        let id = completion_id(request_id);
        let created = started / 1000;
        let mut delta = Map::new();
        delta.insert("content".into(), json!(content_text));
        conn.send(stream_chunk(&id, created, model, delta, None)).await;
        conn.send(stream_chunk(&id, created, model, Map::new(), Some("stop"))).await;
    }
    let body = completion_body(completion_id(request_id), now_ms() / 1000, model, content_text, None, "stop", token_estimate);
    conn.send(chat_complete(request_id, body, now_ms() - started, None)).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_items_validation() {
        assert!(validate_content_items(&[json!({"type": "text", "text": "hi"}), json!({"type": "image_url"})]));
        assert!(!validate_content_items(&[json!({"type": "text"})]));
        assert!(!validate_content_items(&[json!("x")]));
        assert!(!validate_content_items(&[json!({"text": "x"})]));
    }

    #[test]
    fn finish_reason_and_usage() {
        assert_eq!(compute_finish_reason(Some("length"), None), "length");
        assert_eq!(compute_finish_reason(None, Some(&vec![json!({})])), "tool_calls");
        assert_eq!(compute_finish_reason(None, None), "stop");
        assert_eq!(compute_token_usage(Some(12.0), "abc"), 12.0);
        assert!(compute_token_usage(Some(-1.0), "hello world") > 0.0);
    }

    #[test]
    fn ids_and_redaction() {
        assert_eq!(completion_id(Some(&json!("r1"))), "chatcmpl-r1");
        assert!(completion_id(Some(&json!(""))).starts_with("chatcmpl-1"));
        assert_eq!(redact_api_key(Some("abcdefgh")).as_deref(), Some("***efgh"));
        assert_eq!(redact_api_key(Some("abc")).as_deref(), Some("***"));
    }

    #[test]
    fn rate_windows_prune() {
        let mut w = RateWindows::default();
        w.push(0);
        w.push(500);
        w.push(1500);
        w.prune(2000);
        assert_eq!(w.second.len(), 1);
        assert_eq!(w.minute.len(), 3);
    }
}
