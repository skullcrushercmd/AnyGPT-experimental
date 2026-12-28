//! Port of `apps/api/providers/openai.ts`.
//!
//! OpenAI-compatible provider client: Chat Completions and Responses API paths, tool
//! calls, reasoning, audio/image outputs, SSE streaming, usage extraction, the
//! unsupported-parameter strip-and-retry, the Responses<->Chat fallbacks, and the
//! streaming error flags (`retryable`, `failureOrigin`, `providerSwitchWorthless`, ...)
//! the handler reads.
//!
//! The TS class worked on loose `any` objects; this port converts the typed
//! [`IMessage`] to a `serde_json::Value` once per call and mirrors the JS logic over
//! JSON (`?.`, `??`, `||`, `typeof`) so payloads and extracted results stay identical.
//! Request bodies are serialized with `js_json_stringify` (JS number formatting, so
//! `max_tokens: 100` is not sent as `100.0`).
//!
//! The TS `axios` errors are modelled by [`UpstreamError`] (message, code, status,
//! response data) so the same error-message extraction and transient checks apply.
//! Errors returned to callers are [`DetailedError`]s carrying the same message text and
//! the same extra fields as the TS (`__providerUniqueLogged`, `retryable`, `status`,
//! `code`, `failureOrigin`, `providerSwitchWorthless`, `requestRetryWorthless`).
//!
//! `sendMessageStream` (an async generator in TS) becomes a stream fed by a spawned
//! task through a bounded channel (backpressure; dropping the stream stops the task and
//! closes the upstream connection). Errors arrive as an `Err` item, like the generator
//! throwing during iteration. `anystream` carries the parsed upstream event (the TS put
//! the raw Node stream there; nothing reads it).
//!
//! The SSE consumer is line-based exactly like the TS `createSseConsumer` (every
//! `data:` line is one payload, blank lines are not required); the event-based parser
//! in `openai_request_support` joins multi-line events and needs a blank line, which
//! would change what is emitted, so a bounded line consumer lives here instead.
//!
//! `assertSupportedXaiChatCompletionsRequest` and `isMeaningfulTextContent` are never
//! called in the TS; they are ported but stay unused (calling them would change
//! behaviour).
//!
//! Fixes:
//! - Upstream HTTP errors were logged with `console.error(msg, axiosError)`, which prints
//!   the request config including the `Authorization: Bearer <provider key>` header.
//!   Logs now carry only the sanitized message/status/body.
//! - The provider's own API key is redacted from every error message this client returns
//!   or logs (some OpenAI-compatible upstreams echo the full key in their error text,
//!   which then reached API clients and logs). Logged URLs are sanitized too.
//! - reqwest error texts drop the request URL so a key in an endpoint query string never
//!   lands in an error message.
//! - Non-streaming response bodies are read with a size cap
//!   (`OPENAI_MAX_RESPONSE_BYTES`, default 256 MiB) instead of unbounded buffering; error
//!   bodies of streaming requests stay capped at 64 KiB as in the TS.
//! - The SSE line buffer is capped (64 MiB without a newline is dropped with a warning).
//! - Streams decode UTF-8 across chunk boundaries (the TS decoded each network chunk on
//!   its own, corrupting multi-byte characters split between chunks).
//! - Streaming requests bound time-to-headers and the idle time between chunks
//!   (`OPENAI_TIMEOUT_MS` / `UPSTREAM_TIMEOUT_MS`, the budget axios applied as a socket
//!   timeout) instead of a total timeout, so long streams are not cut.
//! - `unsupportedParamsByModel` is bounded (1024 models x 64 params) so upstream error
//!   texts cannot grow it without limit.
//! - "Unexpected response structure" logs are truncated and sanitized (the TS dumped whole
//!   bodies, which can be many MB of base64).
//! - The constructor cannot panic: invalid arguments (no key and no endpoint, or a
//!   non-`sk-` key without an endpoint) produce a client whose calls fail with the same
//!   error message the TS constructor threw (`try_new` returns it directly).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use rand::Rng;
use regex::Regex;
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;

use crate::local_models;
use crate::modules::error_classification::DetailedError;
use crate::modules::error_logger::{sanitize_provider_error_text, spawn_log_unique_provider_error, ProviderErrorLogContext};
use crate::modules::http;
use crate::modules::openai_request_support::MAX_SSE_PENDING_BYTES;
use crate::modules::token_estimation::js_json_stringify;
use crate::providers::interfaces::{
    AiProvider, IMessage, ProviderChunkStream, ProviderResponse, ProviderStreamChunk, ProviderStreamPassthrough,
    ProviderUsage, StreamPassthroughMode,
};
use crate::support::js::{js_number_str, js_string, truthy};

pub const OPENAI_CHAT_ENDPOINT: &str = "https://api.openai.com/v1/chat/completions";
pub const OPENAI_RESPONSES_ENDPOINT: &str = "https://api.openai.com/v1/responses";

const SELECTING_TOOL_REASONING: &str = "Selecting the best tool and preparing its arguments.";
const PLANNING_REASONING: &str = "Planning the response before generating the final answer.";
const MAX_ERROR_BODY_BYTES: usize = 65536;
const MAX_TRACKED_MODELS: usize = 1024;
const MAX_TRACKED_PARAMS_PER_MODEL: usize = 64;
pub(crate) const STREAM_CHANNEL_CAPACITY: usize = 64;

// ---------------------------------------------------------------------------------------
// JS-semantics helpers over serde_json values (shared with the DeepSeek client)
// ---------------------------------------------------------------------------------------

/// `v?.k` (only objects have properties here).
pub(crate) fn g<'a>(v: Option<&'a Value>, k: &str) -> Option<&'a Value> {
    v?.as_object()?.get(k)
}

/// `v?.[i]`
pub(crate) fn gi(v: Option<&Value>, i: usize) -> Option<&Value> {
    v?.as_array()?.get(i)
}

/// Value that is neither `undefined` nor `null`.
pub(crate) fn nn(v: Option<&Value>) -> Option<&Value> {
    v.filter(|x| !x.is_null())
}

/// `a ?? b ?? ... ?? last`: the first non-nullish operand, else the last operand as-is.
pub(crate) fn nullish<'a>(vals: &[Option<&'a Value>]) -> Option<&'a Value> {
    for v in vals {
        if nn(*v).is_some() {
            return *v;
        }
    }
    vals.last().copied().flatten()
}

/// `a || b || ...`: the first truthy operand (None when all are falsy).
pub(crate) fn first_truthy<'a>(vals: &[Option<&'a Value>]) -> Option<&'a Value> {
    vals.iter().copied().find(|v| truthy(*v)).flatten()
}

/// `typeof v === 'object'` for a defined value (arrays and null included, as in JS).
fn is_objlike(v: &Value) -> bool {
    matches!(v, Value::Object(_) | Value::Array(_) | Value::Null)
}

/// `v && typeof v === 'object'`
pub(crate) fn is_obj(v: Option<&Value>) -> bool {
    matches!(v, Some(Value::Object(_)) | Some(Value::Array(_)))
}

pub(crate) fn as_str(v: Option<&Value>) -> Option<&str> {
    v.and_then(Value::as_str)
}

/// `typeof v === 'string' && v.length > 0`
fn ne_str(v: Option<&Value>) -> Option<&str> {
    as_str(v).filter(|s| !s.is_empty())
}

/// `typeof v === 'string' && v.trim()` -> the trimmed text.
pub(crate) fn trimmed(v: Option<&Value>) -> Option<&str> {
    as_str(v).map(str::trim).filter(|s| !s.is_empty())
}

/// `String(v || '')`
fn str_or_empty(v: Option<&Value>) -> String {
    if truthy(v) {
        v.map(js_string).unwrap_or_default()
    } else {
        String::new()
    }
}

/// `Array.isArray(v) && v.length > 0`
pub(crate) fn non_empty_array(v: Option<&Value>) -> Option<&Vec<Value>> {
    v.and_then(Value::as_array).filter(|a| !a.is_empty())
}

fn js_random_suffix() -> String {
    // `Math.random().toString(36).slice(2, 10)`
    const ALPHABET: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut rng = rand::thread_rng();
    (0..8).map(|_| ALPHABET[rng.gen_range(0..36)] as char).collect()
}

/// Replace every occurrence of `secret` (when it is long enough to be a real key).
pub(crate) fn redact_secret(text: &str, secret: &str) -> String {
    if secret.len() >= 8 && text.contains(secret) {
        text.replace(secret, "[redacted-api-key]")
    } else {
        text.to_string()
    }
}

pub(crate) fn truncate_for_log(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_string();
    }
    let mut end = max;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}… ({} bytes)", &text[..end], text.len())
}

fn read_env_number(name: &str, fallback: f64) -> f64 {
    match std::env::var(name) {
        Err(_) => fallback,
        Ok(raw) => {
            let value = js_number_str(&raw);
            if value.is_finite() && value >= 0.0 {
                value
            } else {
                fallback
            }
        }
    }
}

/// `getRequestTimeoutMs()`: `OPENAI_TIMEOUT_MS`, defaulting to `UPSTREAM_TIMEOUT_MS` (30s).
pub fn get_request_timeout_ms() -> u64 {
    let upstream = read_env_number("UPSTREAM_TIMEOUT_MS", 30_000.0);
    read_env_number("OPENAI_TIMEOUT_MS", upstream) as u64
}

pub(crate) fn max_response_bytes() -> usize {
    read_env_number("OPENAI_MAX_RESPONSE_BYTES", 256.0 * 1024.0 * 1024.0) as usize
}

// ---------------------------------------------------------------------------------------
// Upstream error model (the TS axios error)
// ---------------------------------------------------------------------------------------

/// The parts of an axios error the TS read: `message`, `code`, `response.status`,
/// `response.data`.
#[derive(Debug, Clone, Default)]
pub(crate) struct UpstreamError {
    pub message: String,
    pub code: Option<String>,
    pub status: Option<u16>,
    pub status_text: Option<String>,
    /// `error.response.data` (parsed JSON, or the raw text when not JSON).
    pub data: Option<Value>,
    /// True for transport/HTTP errors (axios), false for plain `new Error(...)`.
    pub is_http: bool,
    pub url: Option<String>,
    pub timeout_ms: Option<u64>,
}

impl UpstreamError {
    pub fn plain(message: impl Into<String>) -> Self {
        Self { message: message.into(), ..Default::default() }
    }

    fn timeout(timeout_ms: u64, url: &str) -> Self {
        Self {
            message: format!("timeout of {timeout_ms}ms exceeded"),
            code: Some("ECONNABORTED".into()),
            is_http: true,
            url: Some(url.into()),
            timeout_ms: Some(timeout_ms),
            ..Default::default()
        }
    }

    /// JSON view for the error logger / classifiers (an axios-like error object).
    pub fn to_value(&self, secret: &str) -> Value {
        let mut m = Map::new();
        m.insert("name".into(), json!(if self.is_http { "AxiosError" } else { "Error" }));
        m.insert("message".into(), json!(redact_secret(&self.message, secret)));
        if let Some(c) = &self.code {
            m.insert("code".into(), json!(c));
        }
        if let Some(s) = self.status {
            m.insert("status".into(), json!(s));
        }
        if self.status.is_some() || self.data.is_some() {
            let mut r = Map::new();
            if let Some(s) = self.status {
                r.insert("status".into(), json!(s));
            }
            if let Some(t) = &self.status_text {
                r.insert("statusText".into(), json!(t));
            }
            if let Some(d) = &self.data {
                let text = redact_secret(&js_json_stringify(d), secret);
                r.insert("data".into(), serde_json::from_str(&text).unwrap_or(Value::String(text)));
            }
            m.insert("response".into(), Value::Object(r));
        }
        if self.is_http {
            let mut c = Map::new();
            c.insert("method".into(), json!("post"));
            if let Some(u) = &self.url {
                c.insert("url".into(), json!(sanitize_provider_error_text(&redact_secret(u, secret))));
            }
            if let Some(t) = self.timeout_ms {
                c.insert("timeout".into(), json!(t));
            }
            m.insert("config".into(), Value::Object(c));
        }
        Value::Object(m)
    }

    /// Short, secret-free description for logs.
    pub fn log_summary(&self, secret: &str) -> String {
        let mut out = sanitize_provider_error_text(&redact_secret(&self.message, secret));
        if let Some(s) = self.status {
            out.push_str(&format!(" (status {s})"));
        }
        if let Some(d) = &self.data {
            let body = sanitize_provider_error_text(&redact_secret(&js_json_stringify(d), secret));
            out.push_str(&format!(" data: {}", truncate_for_log(&body, 2000)));
        }
        out
    }
}

fn io_error_code(err: &(dyn std::error::Error + 'static)) -> Option<&'static str> {
    let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = cur {
        if let Some(io) = e.downcast_ref::<std::io::Error>() {
            use std::io::ErrorKind::*;
            return Some(match io.kind() {
                ConnectionRefused => "ECONNREFUSED",
                ConnectionReset | UnexpectedEof => "ECONNRESET",
                ConnectionAborted => "ECONNABORTED",
                TimedOut => "ETIMEDOUT",
                BrokenPipe => "EPIPE",
                NotConnected => "ENOTCONN",
                AddrNotAvailable => "EADDRNOTAVAIL",
                _ => return None,
            });
        }
        cur = e.source();
    }
    None
}

/// reqwest error text with the URL removed, followed by its sources.
fn describe_reqwest_error(err: &reqwest::Error) -> String {
    let mut text = String::new();
    let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err);
    let mut first = true;
    while let Some(e) = cur {
        let mut piece = e.to_string();
        if first {
            if let Some(idx) = piece.find(" for url (") {
                piece.truncate(idx);
            }
        }
        if !piece.is_empty() && !text.contains(&piece) {
            if !text.is_empty() {
                text.push_str(": ");
            }
            text.push_str(&piece);
        }
        first = false;
        cur = e.source();
    }
    text
}

/// Map a reqwest error the way axios would describe it.
pub(crate) fn map_reqwest_error(err: &reqwest::Error, timeout_ms: u64, url: &str) -> UpstreamError {
    if err.is_timeout() {
        return UpstreamError::timeout(timeout_ms, url);
    }
    let code = io_error_code(err).map(str::to_string);
    let base = describe_reqwest_error(err);
    let message = match code.as_deref() {
        Some("ECONNREFUSED") if err.is_connect() => {
            let host = reqwest::Url::parse(url)
                .ok()
                .map(|u| format!("{}:{}", u.host_str().unwrap_or(""), u.port_or_known_default().unwrap_or(0)))
                .unwrap_or_default();
            format!("connect ECONNREFUSED {host}")
        }
        Some("ECONNRESET") => format!("aborted: {base}"),
        _ => base,
    };
    UpstreamError { message, code, is_http: true, url: Some(url.into()), timeout_ms: Some(timeout_ms), ..Default::default() }
}

/// `response.data` as axios produces it with the default `responseType: 'json'`.
pub(crate) fn parse_axios_data(bytes: &[u8]) -> Value {
    if bytes.is_empty() {
        return Value::String(String::new());
    }
    match serde_json::from_slice::<Value>(bytes) {
        Ok(v) => v,
        Err(_) => Value::String(String::from_utf8_lossy(bytes).into_owned()),
    }
}

/// Read a body with a byte cap; `Err` once the cap is exceeded (axios `maxContentLength`).
pub(crate) async fn read_body_limited(
    mut resp: reqwest::Response,
    max: usize,
    timeout_ms: u64,
    url: &str,
) -> Result<Vec<u8>, UpstreamError> {
    let mut out: Vec<u8> = Vec::new();
    loop {
        match resp.chunk().await {
            Ok(Some(chunk)) => {
                if out.len() + chunk.len() > max {
                    return Err(UpstreamError {
                        message: format!("maxContentLength size of {max} exceeded"),
                        code: Some("ERR_BAD_RESPONSE".into()),
                        is_http: true,
                        url: Some(url.into()),
                        ..Default::default()
                    });
                }
                out.extend_from_slice(&chunk);
            }
            Ok(None) => return Ok(out),
            Err(e) => return Err(map_reqwest_error(&e, timeout_ms, url)),
        }
    }
}

/// `readStreamBody(stream, 65536)`: at most `max` bytes; a read error ends the read.
pub(crate) async fn read_stream_body_capped(mut resp: reqwest::Response, max: usize) -> String {
    let mut out: Vec<u8> = Vec::new();
    while let Ok(Some(chunk)) = resp.chunk().await {
        if out.len() + chunk.len() > max {
            let remain = max.saturating_sub(out.len());
            out.extend_from_slice(&chunk[..remain]);
            break;
        }
        out.extend_from_slice(&chunk);
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Next body chunk, failing after `idle_ms` without data (0 = no idle limit).
pub(crate) async fn next_chunk_idle(
    resp: &mut reqwest::Response,
    idle_ms: u64,
    url: &str,
) -> Result<Option<bytes::Bytes>, UpstreamError> {
    let res = if idle_ms > 0 {
        match tokio::time::timeout(Duration::from_millis(idle_ms), resp.chunk()).await {
            Ok(r) => r,
            Err(_) => return Err(UpstreamError::timeout(idle_ms, url)),
        }
    } else {
        resp.chunk().await
    };
    res.map_err(|e| map_reqwest_error(&e, idle_ms, url))
}

/// Send a request bounding only the time to response headers.
pub(crate) async fn send_headers_timeout(
    req: reqwest::RequestBuilder,
    timeout_ms: u64,
    url: &str,
) -> Result<reqwest::Response, UpstreamError> {
    match http::fetch_headers_with_timeout(req, Some(timeout_ms)).await {
        Ok(r) => Ok(r),
        Err(e) => match e.downcast_ref::<reqwest::Error>() {
            Some(re) => Err(map_reqwest_error(re, timeout_ms, url)),
            // fetch_headers_with_timeout's own deadline -> axios' timeout error.
            None => Err(UpstreamError::timeout(timeout_ms, url)),
        },
    }
}

// ---------------------------------------------------------------------------------------
// SSE line consumer (`createSseConsumer`)
// ---------------------------------------------------------------------------------------

/// Stateful line consumer: feed raw bytes, get complete lines (`\r` before `\n`
/// stripped). Partial UTF-8 sequences wait for the next chunk.
pub(crate) struct SseLineConsumer {
    buffer: Vec<u8>,
}

impl SseLineConsumer {
    pub fn new() -> Self {
        Self { buffer: Vec::new() }
    }

    /// All complete lines of the data fed so far.
    pub fn feed_lines(&mut self, chunk: &[u8]) -> Vec<String> {
        self.buffer.extend_from_slice(chunk);
        let mut lines = Vec::new();
        let mut start = 0;
        while let Some(rel) = self.buffer[start..].iter().position(|b| *b == b'\n') {
            let end = start + rel;
            let mut line_end = end;
            if line_end > start && self.buffer[line_end - 1] == b'\r' {
                line_end -= 1;
            }
            lines.push(String::from_utf8_lossy(&self.buffer[start..line_end]).into_owned());
            start = end + 1;
        }
        if start > 0 {
            self.buffer.drain(..start);
        }
        if self.buffer.len() > MAX_SSE_PENDING_BYTES {
            tracing::warn!(
                "[SSE] Dropping oversized pending SSE line ({} bytes buffered without a newline).",
                self.buffer.len()
            );
            self.buffer.clear();
        }
        lines
    }

    /// `data:` payloads (prefix removed, leading whitespace trimmed).
    pub fn feed(&mut self, chunk: &[u8]) -> Vec<String> {
        self.feed_lines(chunk)
            .into_iter()
            .filter_map(|line| line.strip_prefix("data:").map(|rest| rest.trim_start().to_string()))
            .collect()
    }
}

impl Default for SseLineConsumer {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------------------
// Module-level helpers
// ---------------------------------------------------------------------------------------

static XAI_BASE_URL: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)(^https?://)?([^/]*\.)?x\.ai(?::[0-9]+)?(/|$)").expect("regex"));
static PRO_MODEL: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?:^|[-_])pro(?:$|[-_])").expect("regex"));
static UNSUPPORTED_PATTERNS: Lazy<Vec<Regex>> = Lazy::new(|| {
    [
        r#"(?i)Unsupported parameter:?\s*['"]([^'"]+)['"]"#,
        r#"(?i)Unrecognized request argument supplied:?\s*['"]?([^'"\s]+)['"]?"#,
        r#"(?i)Unknown parameter:?\s*['"]?([^'"\s]+)['"]?"#,
        r#"(?i)Invalid request.*?['"]([^'"]+)['"] is not supported"#,
    ]
    .iter()
    .map(|p| Regex::new(p).expect("regex"))
    .collect()
});
static UNSUPPORTED_LIST: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)Unsupported parameters?:\s*([^\.\[]+)").expect("regex"));
static FORMAT_NAME_INVALID: Lazy<Regex> = Lazy::new(|| Regex::new(r"[^A-Za-z0-9_-]+").expect("regex"));
static EMPTY_STREAMING: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)empty streaming response").expect("regex"));
static AUTH_ERROR: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)invalid api key|incorrect api key provided|invalid_api_key").expect("regex"));
static GATEWAY_ERROR: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)bad gateway|gateway timeout|service unavailable|cloudflare|<html").expect("regex"));

/// `isXaiBaseUrl(baseUrl)`
pub fn is_xai_base_url(base_url: Option<&str>) -> bool {
    XAI_BASE_URL.is_match(base_url.unwrap_or(""))
}

/// `isXaiMultiAgentModel(modelId)`
pub fn is_xai_multi_agent_model(model_id: Option<&str>) -> bool {
    model_id.unwrap_or("").to_lowercase().trim().contains("multi-agent")
}

/// `assertSupportedXaiChatCompletionsRequest` (unused in the TS as well).
#[allow(dead_code)]
pub(crate) fn assert_supported_xai_chat_completions_request(
    base_url: Option<&str>,
    model_id: Option<&str>,
    operation: &str,
) -> Result<(), DetailedError> {
    if !is_xai_base_url(base_url) || !is_xai_multi_agent_model(model_id) {
        return Ok(());
    }
    let normalized = model_id.map(str::trim).filter(|s| !s.is_empty()).unwrap_or("unknown");
    Err(DetailedError::new(format!(
        "xAI chat completions do not support multi-agent model {normalized} for {operation}; route this model to a compatible endpoint instead."
    ))
    .with("status", 400)
    .with("statusCode", 400)
    .with("code", "xai_multi_agent_chat_completions_unsupported")
    .with("retryable", false)
    .with("providerSwitchWorthless", true))
}

/// `isTransientOpenAIError(error)` (with the message override the TS applied via spread).
fn is_transient_openai_error(error: &UpstreamError, message_override: Option<&str>) -> bool {
    let status = error.status.map(f64::from).unwrap_or(0.0);
    if status == 520.0 {
        return true;
    }
    let code = error.code.clone().unwrap_or_default().to_uppercase();
    let data = error.data.as_ref();
    let own_message = Value::String(message_override.unwrap_or(&error.message).to_string());
    let message =
        str_or_empty(first_truthy(&[g(g(data, "error"), "message"), g(data, "message"), Some(&own_message)])).to_lowercase();
    if status == 408.0 || status == 409.0 || status == 425.0 || status == 429.0 {
        return true;
    }
    if (500.0..=599.0).contains(&status) {
        return true;
    }
    if matches!(code.as_str(), "ECONNABORTED" | "ETIMEDOUT" | "ECONNRESET" | "ERR_BAD_RESPONSE") {
        return true;
    }
    message.contains("rate limit")
        || message.contains("timeout")
        || message.contains("timed out")
        || message.contains("temporarily unavailable")
        || message.contains("overloaded")
}

/// `normalizeResponsesFunctionItemId(rawId, callId)`
fn normalize_responses_function_item_id(raw_id: Option<&Value>, call_id: Option<&str>) -> String {
    let value = trimmed(raw_id).unwrap_or("");
    if value.starts_with("fc_") {
        return value.to_string();
    }
    if let Some(rest) = value.strip_prefix("call_") {
        return format!("fc_{rest}");
    }
    let normalized_call_id = call_id.map(str::trim).unwrap_or("");
    if let Some(rest) = normalized_call_id.strip_prefix("call_") {
        return format!("fc_{rest}");
    }
    if !value.is_empty() {
        return format!("fc_{value}");
    }
    format!("fc_{}", js_random_suffix())
}

/// `normalizeModelId(modelId)`: lower-case, without the `vendor/` prefix.
pub fn normalize_model_id(model_id: &str) -> String {
    let id = model_id.to_lowercase();
    match id.find('/') {
        Some(idx) => id[idx + 1..].to_string(),
        None => id,
    }
}

fn is_audio_model(model_id: &str) -> bool {
    normalize_model_id(model_id).contains("audio")
}

#[allow(dead_code)]
fn is_meaningful_text_content(value: Option<&Value>) -> bool {
    trimmed(value).is_some()
}

fn is_computer_use_model(model_id: &str) -> bool {
    normalize_model_id(model_id).contains("computer-use")
}

fn is_responses_only_model(model_id: &str) -> bool {
    let n = normalize_model_id(model_id);
    n.starts_with("o3") || n.starts_with("o4") || n.contains("deep-research") || n.contains("computer-use")
}

fn supports_reasoning_param(model_id: &str) -> bool {
    let n = normalize_model_id(model_id);
    n.starts_with("o1")
        || n.starts_with("o3")
        || n.starts_with("o4")
        || n.contains("gpt-5.4")
        || n.contains("omni")
        || n.contains("deep-research")
        || n.contains("gpt-5")
}

fn supports_sampling_params(model_id: &str) -> bool {
    let n = normalize_model_id(model_id);
    !(n.starts_with("gpt-5") || n.starts_with("o3") || n.starts_with("o4"))
}

fn is_responses_endpoint(url: &str) -> bool {
    url.contains("/v1/responses") || url.contains("/responses")
}

/// `shouldUseResponsesApi(modelId, force)`
pub fn should_use_responses_api(model_id: &str, force: bool) -> bool {
    if force {
        return true;
    }
    let n = normalize_model_id(model_id);
    if is_computer_use_model(&n) {
        return true;
    }
    if n.contains("codex") || n.contains("multi-agent") || n.contains("gpt-5") || n.contains("gpt-4.1") {
        return true;
    }
    if n.contains("o3") || n.contains("omni") {
        return true;
    }
    PRO_MODEL.is_match(&n)
}

/// `normalizeContent(val)`; `None` is JS `undefined`.
pub(crate) fn normalize_content(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.clone(),
        Some(arr @ Value::Array(parts)) => {
            for part in parts {
                let ty = as_str(g(Some(part), "type"));
                if ty == Some("image_url") {
                    if let Some(url) = g(g(Some(part), "image_url"), "url").filter(|u| truthy(Some(u))) {
                        return js_string(url);
                    }
                }
                if ty == Some("text") || ty == Some("input_text") {
                    if let Some(t) = as_str(g(Some(part), "text")) {
                        return t.to_string();
                    }
                }
            }
            js_json_stringify(arr)
        }
        None => "undefined".into(),
        Some(v) if is_objlike(v) => js_json_stringify(v),
        Some(v) => js_string(v),
    }
}

fn type_lower(part: &Value) -> String {
    str_or_empty(g(Some(part), "type")).to_lowercase()
}

fn normalize_chat_content(content: &Value) -> Value {
    let Some(parts) = content.as_array() else { return content.clone() };
    Value::Array(
        parts
            .iter()
            .map(|part| {
                if !is_obj(Some(part)) {
                    return part.clone();
                }
                let ty = type_lower(part);
                if ty == "input_text" {
                    let text = nn(g(Some(part), "text")).cloned().unwrap_or(json!(""));
                    return json!({ "type": "text", "text": text });
                }
                if ty == "input_image" && truthy(g(Some(part), "image_url")) {
                    return json!({ "type": "image_url", "image_url": part["image_url"].clone() });
                }
                part.clone()
            })
            .collect(),
    )
}

/// `normalizeChatTools(tools)` (shared with DeepSeek).
pub(crate) fn normalize_chat_tools(tools: Option<&Value>) -> Option<Value> {
    let arr = tools?.as_array()?;
    Some(Value::Array(
        arr.iter()
            .map(|tool| {
                let t = Some(tool);
                if !is_obj(t) || is_obj(g(t, "function")) {
                    return tool.clone();
                }
                let name = g(t, "name");
                if !truthy(name) {
                    return tool.clone();
                }
                let mut function = Map::new();
                function.insert("name".into(), name.cloned().unwrap_or(Value::Null));
                if let Some(d) = g(t, "description").filter(|v| truthy(Some(v))) {
                    function.insert("description".into(), d.clone());
                }
                if let Some(p) = g(t, "parameters").filter(|v| truthy(Some(v))) {
                    function.insert("parameters".into(), p.clone());
                }
                if let Some(s) = g(t, "strict") {
                    function.insert("strict".into(), s.clone());
                }
                let mut normalized = Map::new();
                normalized.insert("type".into(), nn(g(t, "type")).cloned().unwrap_or(json!("function")));
                normalized.insert("function".into(), Value::Object(function));
                Value::Object(normalized)
            })
            .collect(),
    ))
}

/// `normalizeChatToolChoice(toolChoice)` (shared with DeepSeek).
pub(crate) fn normalize_chat_tool_choice(tool_choice: &Value) -> Value {
    let tc = Some(tool_choice);
    if !is_obj(tc) || tool_choice.is_array() || is_obj(g(tc, "function")) {
        return tool_choice.clone();
    }
    if let Some(name) = g(tc, "name").filter(|v| truthy(Some(v))) {
        let ty = nn(g(tc, "type")).cloned().unwrap_or(json!("function"));
        return json!({ "type": ty, "function": { "name": name.clone() } });
    }
    tool_choice.clone()
}

fn normalize_responses_tools(tools: Option<&Value>) -> Option<Value> {
    let arr = tools?.as_array()?;
    Some(Value::Array(
        arr.iter()
            .map(|tool| {
                let t = Some(tool);
                let func = g(t, "function");
                if !is_obj(t) || !is_obj(func) {
                    return tool.clone();
                }
                let name = nullish(&[g(func, "name"), g(t, "name")]);
                let description = nullish(&[g(func, "description"), g(t, "description")]);
                let parameters = nullish(&[g(func, "parameters"), g(t, "parameters")]);
                let mut normalized = Map::new();
                normalized.insert("type".into(), nn(g(t, "type")).cloned().unwrap_or(json!("function")));
                if let Some(n) = name.filter(|v| truthy(Some(v))) {
                    normalized.insert("name".into(), n.clone());
                }
                if let Some(d) = description.filter(|v| truthy(Some(v))) {
                    normalized.insert("description".into(), d.clone());
                }
                if let Some(p) = parameters.filter(|v| truthy(Some(v))) {
                    normalized.insert("parameters".into(), p.clone());
                }
                if let Some(s) = g(t, "strict") {
                    normalized.insert("strict".into(), s.clone());
                } else if let Some(s) = g(func, "strict") {
                    normalized.insert("strict".into(), s.clone());
                }
                Value::Object(normalized)
            })
            .collect(),
    ))
}

fn normalize_responses_tool_choice(tool_choice: &Value) -> Value {
    let tc = Some(tool_choice);
    if !is_obj(tc) || tool_choice.is_array() {
        return tool_choice.clone();
    }
    let func = g(tc, "function");
    if is_obj(func) {
        let ty = nn(g(tc, "type")).cloned().unwrap_or(json!("function"));
        if let Some(n) = nullish(&[g(func, "name"), g(tc, "name")]).filter(|v| truthy(Some(v))) {
            return json!({ "type": ty, "name": n.clone() });
        }
        return json!({ "type": ty });
    }
    tool_choice.clone()
}

fn has_audio_input_content(content: Option<&Value>) -> bool {
    let Some(parts) = content.and_then(Value::as_array) else { return false };
    parts.iter().any(|part| {
        let p = Some(part);
        if !is_obj(p) {
            return false;
        }
        let ty = type_lower(part);
        ty == "input_audio"
            || (ty == "audio" && truthy(g(p, "audio")))
            || (truthy(g(p, "input_audio")) && as_str(g(g(p, "input_audio"), "data")).is_some())
    })
}

fn sanitize_responses_format_name(raw: &str) -> String {
    let replaced = FORMAT_NAME_INVALID.replace_all(raw.trim(), "_");
    let normalized = replaced.trim_matches('_');
    let name = if normalized.is_empty() { "structured_response" } else { normalized };
    name.chars().take(64).collect()
}

fn normalize_responses_text_format(response_format: Option<&Value>) -> Option<Value> {
    let rf = response_format.filter(|v| is_obj(Some(v)))?;
    let r = Some(rf);
    let ty = as_str(g(r, "type")).map(|s| s.trim().to_lowercase()).unwrap_or_default();
    if ty == "json_object" {
        return Some(json!({ "type": "json_object" }));
    }
    if ty == "text" {
        return Some(json!({ "type": "text" }));
    }
    let container = g(r, "json_schema").filter(|v| is_obj(Some(v))).unwrap_or(rf);
    let c = Some(container);
    let schema = if let Some(s) = g(c, "schema").filter(|v| is_obj(Some(v))) {
        Some(s)
    } else if ty.is_empty() && is_obj(g(r, "properties")) {
        Some(rf)
    } else {
        None
    };
    if ty != "json_schema" && !(ty.is_empty() && schema.is_some()) {
        return None;
    }
    let schema = schema?;
    let mut format = Map::new();
    format.insert("type".into(), json!("json_schema"));
    format.insert("name".into(), json!(sanitize_responses_format_name(as_str(g(c, "name")).unwrap_or("structured_response"))));
    format.insert("schema".into(), schema.clone());
    if let Some(d) = trimmed(g(c, "description")) {
        format.insert("description".into(), json!(d));
    }
    if let Some(b) = g(c, "strict").and_then(Value::as_bool) {
        format.insert("strict".into(), json!(b));
    }
    Some(Value::Object(format))
}

fn normalize_responses_content_parts(content: Option<&Value>) -> Vec<Value> {
    let parts: &[Value] = match content {
        Some(Value::Array(a)) => a,
        Some(v) => std::slice::from_ref(v),
        None => &[],
    };
    let mut normalized = Vec::new();
    for part in parts {
        match part {
            Value::String(s) => {
                normalized.push(json!({ "type": "input_text", "text": s }));
                continue;
            }
            Value::Number(_) | Value::Bool(_) => {
                normalized.push(json!({ "type": "input_text", "text": js_string(part) }));
                continue;
            }
            Value::Null => continue,
            _ => {}
        }
        let p = Some(part);
        let ty = type_lower(part);
        if ty.is_empty() {
            if let Some(t) = as_str(g(p, "text")) {
                normalized.push(json!({ "type": "input_text", "text": t }));
                continue;
            }
        }
        if ty == "text" || ty == "input_text" {
            if let Some(t) = as_str(g(p, "text")) {
                normalized.push(json!({ "type": "input_text", "text": t }));
                continue;
            }
        }
        if ty == "output_text" {
            if let Some(t) = as_str(g(p, "text")).or_else(|| as_str(g(p, "output_text"))) {
                normalized.push(json!({ "type": "output_text", "text": t }));
            }
            continue;
        }
        if (ty == "input_image" || ty == "image_url") && truthy(g(p, "image_url")) {
            let image_url = g(p, "image_url");
            if let Some(s) = as_str(image_url) {
                normalized.push(json!({ "type": "input_image", "image_url": s }));
            } else if let Some(u) = as_str(g(image_url, "url")) {
                normalized.push(json!({ "type": "input_image", "image_url": u }));
            }
            continue;
        }
        if ty == "input_audio" {
            let ia = g(p, "input_audio");
            if truthy(ia) && as_str(g(ia, "data")).is_some() && as_str(g(ia, "format")).is_some() {
                normalized.push(json!({ "type": "input_audio", "input_audio": ia.cloned().unwrap_or(Value::Null) }));
            }
        }
    }
    normalized
}

/// `stringifyResponsesValue(value, fallback)`; `None` is `undefined`.
fn stringify_responses_value(value: Option<&Value>, fallback: &str) -> String {
    match value {
        Some(Value::String(s)) => s.clone(),
        None => fallback.to_string(),
        Some(v) => js_json_stringify(v),
    }
}

fn normalize_responses_special_input_item(entry: &Value) -> Option<Value> {
    let e = Some(entry);
    if !is_obj(e) {
        return None;
    }
    let ty = type_lower(entry);
    if ty == "reasoning" {
        let summary: Vec<Value> = g(e, "summary")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter(|part| is_obj(Some(part)) && as_str(g(Some(part), "type")).is_some()).cloned().collect())
            .unwrap_or_default();
        let mut normalized = Map::new();
        normalized.insert("type".into(), json!("reasoning"));
        normalized.insert("summary".into(), Value::Array(summary));
        if let Some(id) = trimmed(g(e, "id")) {
            normalized.insert("id".into(), json!(id));
        }
        if let Some(s) = trimmed(g(e, "status")) {
            normalized.insert("status".into(), json!(s));
        }
        if let Some(c) = trimmed(g(e, "encrypted_content")) {
            normalized.insert("encrypted_content".into(), json!(c));
        }
        if let Some(c) = g(e, "content").filter(|v| v.is_array()) {
            normalized.insert("content".into(), c.clone());
        }
        return Some(Value::Object(normalized));
    }
    if ty == "function_call_output" {
        let call_id = trimmed(g(e, "call_id"))?;
        return Some(json!({
            "type": "function_call_output",
            "call_id": call_id,
            "output": stringify_responses_value(g(e, "output"), ""),
        }));
    }
    if ty == "function_call" {
        let call_id = trimmed(g(e, "call_id"))
            .or_else(|| trimmed(g(e, "tool_call_id")))
            .or_else(|| trimmed(g(e, "id")).filter(|s| s.starts_with("call_")));
        let name = trimmed(g(e, "name")).or_else(|| trimmed(g(g(e, "function"), "name")))?;
        let mut normalized = Map::new();
        normalized.insert("id".into(), json!(normalize_responses_function_item_id(g(e, "id"), call_id)));
        normalized.insert("type".into(), json!("function_call"));
        normalized.insert("name".into(), json!(name));
        let args = nullish(&[g(e, "arguments"), g(g(e, "function"), "arguments"), g(e, "args"), g(e, "parameters")]);
        normalized.insert("arguments".into(), json!(stringify_responses_value(args, "{}")));
        if let Some(c) = call_id {
            normalized.insert("call_id".into(), json!(c));
        }
        if let Some(s) = trimmed(g(e, "status")) {
            normalized.insert("status".into(), json!(s));
        }
        return Some(Value::Object(normalized));
    }
    None
}

fn has_meaningful_responses_content(content: Option<&Value>) -> bool {
    match content {
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Number(_)) | Some(Value::Bool(_)) => true,
        Some(Value::Array(parts)) => parts.iter().any(|part| match part {
            Value::String(s) => !s.is_empty(),
            Value::Number(_) | Value::Bool(_) => true,
            Value::Null => false,
            _ => {
                let p = Some(part);
                let ty = type_lower(part);
                if ty == "text" || ty == "input_text" || ty == "output_text" {
                    if let Some(t) = as_str(g(p, "text")) {
                        return !t.is_empty();
                    }
                }
                match ty.as_str() {
                    "image_url" => ne_str(nullish(&[g(g(p, "image_url"), "url"), g(p, "image_url")])).is_some(),
                    "input_image" => ne_str(g(p, "image_url")).is_some(),
                    "input_audio" => ne_str(g(g(p, "input_audio"), "data")).is_some(),
                    _ => true,
                }
            }
        }),
        Some(Value::Null) | None => false,
        Some(_) => true,
    }
}

fn normalize_responses_tool_call_input_item(raw: &Value) -> Option<Value> {
    let r = Some(raw);
    if !is_obj(r) {
        return None;
    }
    let name = trimmed(g(g(r, "function"), "name")).or_else(|| trimmed(g(r, "name")))?;
    let call_id = trimmed(nullish(&[g(r, "call_id"), g(r, "id"), g(r, "tool_call_id"), g(g(r, "tool_call"), "id")]));
    let args = nullish(&[
        g(g(r, "function"), "arguments"),
        g(r, "arguments"),
        g(g(r, "tool"), "arguments"),
        g(g(r, "tool_call"), "arguments"),
        g(r, "args"),
        g(r, "parameters"),
    ]);
    let mut normalized = Map::new();
    normalized.insert("id".into(), json!(normalize_responses_function_item_id(g(r, "id"), call_id)));
    normalized.insert("type".into(), json!("function_call"));
    normalized.insert("name".into(), json!(name));
    normalized.insert("arguments".into(), json!(stringify_responses_value(args, "{}")));
    if let Some(c) = call_id {
        normalized.insert("call_id".into(), json!(c));
    }
    Some(Value::Object(normalized))
}

fn normalize_responses_tool_output_input_item(raw: &Value) -> Option<Value> {
    let r = Some(raw);
    if !is_obj(r) {
        return None;
    }
    let call_id = trimmed(g(r, "tool_call_id")).or_else(|| trimmed(g(r, "call_id")))?;
    let output = match g(r, "output") {
        Some(o) => stringify_responses_value(Some(o), ""),
        None => normalize_content(g(r, "content")),
    };
    Some(json!({ "type": "function_call_output", "call_id": call_id, "output": output }))
}

fn has_stateful_responses_input_entry(entry: &Value) -> bool {
    let e = Some(entry);
    if !is_obj(e) {
        return false;
    }
    let ty = type_lower(entry);
    if ty == "function_call" || ty == "function_call_output" || ty == "reasoning" {
        return true;
    }
    let role = as_str(g(e, "role")).map(|s| s.trim().to_lowercase()).unwrap_or_default();
    if role == "assistant" || role == "tool" || role == "function" {
        return true;
    }
    if non_empty_array(g(e, "tool_calls")).is_some() || trimmed(g(e, "tool_call_id")).is_some() {
        return true;
    }
    g(e, "content").and_then(Value::as_array).is_some_and(|content| {
        content.iter().any(|part| {
            if !is_obj(Some(part)) {
                return false;
            }
            let pt = type_lower(part);
            pt == "function_call" || pt == "function_call_output" || non_empty_array(g(Some(part), "tool_calls")).is_some()
        })
    })
}

fn with_optional_name(mut item: Map<String, Value>, entry: &Value) -> Value {
    if let Some(n) = trimmed(g(Some(entry), "name")) {
        item.insert("name".into(), json!(n));
    }
    Value::Object(item)
}

fn flush_buffered(items: &mut Vec<Value>, buffered: &mut Vec<Value>) {
    if !buffered.is_empty() {
        items.push(json!({ "role": "user", "content": std::mem::take(buffered) }));
    }
}

fn normalize_responses_input(raw_input: Option<&Value>) -> Vec<Value> {
    if let Some(entries) = non_empty_array(raw_input) {
        let mut items: Vec<Value> = Vec::new();
        let mut buffered: Vec<Value> = Vec::new();
        for entry in entries {
            let role = if is_obj(Some(entry)) { as_str(g(Some(entry), "role")).map(str::trim).unwrap_or("") } else { "" };
            if !role.is_empty() {
                flush_buffered(&mut items, &mut buffered);
                let normalized_role = role.to_lowercase();
                let content = g(Some(entry), "content");
                if normalized_role == "tool" || normalized_role == "function" {
                    if let Some(item) = normalize_responses_tool_output_input_item(entry) {
                        items.push(item);
                    } else if has_meaningful_responses_content(content) {
                        let mut m = Map::new();
                        m.insert("role".into(), json!("assistant"));
                        m.insert("content".into(), Value::Array(normalize_responses_content_parts(content)));
                        items.push(with_optional_name(m, entry));
                    }
                    continue;
                }
                if has_meaningful_responses_content(content) {
                    let mut m = Map::new();
                    m.insert("role".into(), json!(role));
                    m.insert("content".into(), Value::Array(normalize_responses_content_parts(content)));
                    items.push(with_optional_name(m, entry));
                }
                if normalized_role == "assistant" {
                    if let Some(calls) = non_empty_array(g(Some(entry), "tool_calls")) {
                        items.extend(calls.iter().filter_map(normalize_responses_tool_call_input_item));
                    }
                }
                continue;
            }
            if let Some(special) = normalize_responses_special_input_item(entry) {
                flush_buffered(&mut items, &mut buffered);
                items.push(special);
                continue;
            }
            buffered.extend(normalize_responses_content_parts(Some(entry)));
        }
        flush_buffered(&mut items, &mut buffered);
        if !items.is_empty() {
            return items;
        }
    }
    let content = normalize_responses_content_parts(raw_input);
    if content.is_empty() {
        return vec![json!({
            "role": "user",
            "content": [{ "type": "input_text", "text": normalize_content(raw_input) }],
        })];
    }
    vec![json!({ "role": "user", "content": content })]
}

fn summarize_responses_payload(data: &Value) -> Value {
    let mut keys: Vec<&String> = data.as_object().map(|o| o.keys().collect()).unwrap_or_default();
    keys.sort_by(|a, b| a.encode_utf16().cmp(b.encode_utf16()));
    let input = g(Some(data), "input").and_then(Value::as_array);
    let first = input.and_then(|a| a.first());
    let content = g(first, "content").and_then(Value::as_array);
    let first_type = content.and_then(|c| c.first()).and_then(|p| as_str(g(Some(p), "type")));
    json!({
        "keys": keys,
        "inputItems": input.map(|a| a.len()).unwrap_or(0),
        "firstRole": as_str(g(first, "role")),
        "contentItems": content.map(|c| c.len()).unwrap_or(0),
        "firstContentType": first_type,
    })
}

fn normalize_mime_type(raw: Option<&Value>, kind: &str, fallback_subtype: &str) -> String {
    let value = as_str(raw).map(str::trim).unwrap_or("");
    if value.is_empty() {
        format!("{kind}/{fallback_subtype}")
    } else if value.contains('/') {
        value.to_string()
    } else {
        format!("{kind}/{value}")
    }
}

fn to_data_url(data: &str, mime: &str) -> String {
    format!("data:{mime};base64,{data}")
}

fn extract_image_from_part(part: Option<&Value>) -> Option<String> {
    if !is_obj(part) {
        return None;
    }
    let direct = nullish(&[g(g(part, "image_url"), "url"), g(part, "image_url"), g(part, "url"), g(g(part, "image"), "url")]);
    if let Some(u) = ne_str(direct) {
        return Some(u.to_string());
    }
    let image_obj = nn(nullish(&[g(part, "image"), g(part, "output_image")]));
    let b64 = first_truthy(&[
        g(part, "b64_json"),
        g(part, "image_base64"),
        g(part, "image_bytes"),
        g(image_obj, "b64_json"),
        g(image_obj, "data"),
        g(image_obj, "base64"),
    ]);
    if let Some(data) = ne_str(b64) {
        let mime_raw = first_truthy(&[
            g(part, "mime_type"),
            g(part, "mimeType"),
            g(part, "format"),
            g(image_obj, "mime_type"),
            g(image_obj, "mimeType"),
            g(image_obj, "format"),
        ]);
        return Some(to_data_url(data, &normalize_mime_type(mime_raw, "image", "png")));
    }
    ne_str(nullish(&[g(g(image_obj, "image_url"), "url"), g(image_obj, "url")])).map(str::to_string)
}

fn extract_audio_from_part(part: Option<&Value>) -> Option<String> {
    if !is_obj(part) {
        return None;
    }
    let audio_obj = nn(nullish(&[g(part, "audio"), g(part, "output_audio"), g(part, "audio_output")]));
    let data = first_truthy(&[
        g(audio_obj, "data"),
        g(audio_obj, "b64_json"),
        g(audio_obj, "base64"),
        g(part, "audio_data"),
        g(part, "audio_base64"),
    ]);
    if let Some(d) = ne_str(data) {
        let mime_raw = first_truthy(&[
            g(audio_obj, "mime_type"),
            g(audio_obj, "mimeType"),
            g(audio_obj, "format"),
            g(part, "mime_type"),
            g(part, "mimeType"),
            g(part, "format"),
        ]);
        return Some(to_data_url(d, &normalize_mime_type(mime_raw, "audio", "wav")));
    }
    ne_str(nullish(&[
        g(audio_obj, "url"),
        g(g(audio_obj, "audio_url"), "url"),
        g(g(part, "audio_url"), "url"),
        g(part, "audio_url"),
    ]))
    .map(str::to_string)
}

fn extract_media_from_parts(parts: Option<&Value>) -> Option<String> {
    non_empty_array(parts)?
        .iter()
        .find_map(|part| extract_image_from_part(Some(part)).or_else(|| extract_audio_from_part(Some(part))))
}

fn as_list(v: Option<&Value>) -> Vec<&Value> {
    match v {
        Some(Value::Array(a)) => a.iter().collect(),
        Some(x) if truthy(Some(x)) => vec![x],
        _ => Vec::new(),
    }
}

fn extract_media_from_responses_output(output: Option<&Value>) -> Option<String> {
    as_list(output).into_iter().find_map(|entry| {
        extract_media_from_parts(g(Some(entry), "content"))
            .or_else(|| extract_image_from_part(Some(entry)))
            .or_else(|| extract_audio_from_part(Some(entry)))
    })
}

fn extract_media_from_chat_message(message: Option<&Value>) -> Option<String> {
    if !is_obj(message) {
        return None;
    }
    if let Some(a) = extract_audio_from_part(nullish(&[g(message, "audio"), message])) {
        return Some(a);
    }
    let content = g(message, "content");
    if content.is_some_and(Value::is_array) {
        return extract_media_from_parts(content);
    }
    None
}

fn extract_chat_tool_calls(data: &Value) -> Option<Vec<Value>> {
    non_empty_array(g(g(gi(g(Some(data), "choices"), 0), "message"), "tool_calls")).cloned()
}

fn build_responses_tool_call(raw: &Value) -> Option<Value> {
    let r = Some(raw);
    if !is_obj(r) {
        return None;
    }
    let name = nullish(&[
        g(r, "name"),
        g(g(r, "function"), "name"),
        g(g(r, "tool"), "name"),
        g(r, "tool_name"),
        g(g(g(r, "tool"), "function"), "name"),
    ]);
    let name = ne_str(name)?;
    let raw_args = nullish(&[
        g(r, "arguments"),
        g(g(r, "function"), "arguments"),
        g(g(r, "tool"), "arguments"),
        g(g(r, "tool_call"), "arguments"),
        g(r, "args"),
        g(r, "parameters"),
    ]);
    let arguments = match raw_args {
        Some(Value::String(s)) => s.clone(),
        None => "{}".to_string(),
        Some(v) => js_json_stringify(v),
    };
    let id = nullish(&[g(r, "call_id"), g(r, "id"), g(r, "tool_call_id"), g(g(r, "tool_call"), "id")]);
    let id = ne_str(id).map(str::to_string).unwrap_or_else(|| format!("call_{}", js_random_suffix()));
    Some(json!({ "id": id, "type": "function", "function": { "name": name, "arguments": arguments } }))
}

fn extract_responses_tool_calls(data: &Value) -> Option<Vec<Value>> {
    let d = Some(data);
    let resp = g(d, "response");
    if let Some(tc) = non_empty_array(g(d, "tool_calls")).or_else(|| non_empty_array(g(resp, "tool_calls"))) {
        return Some(tc.clone());
    }
    let mut candidates: Vec<&Value> = as_list(g(d, "output"));
    candidates.extend(as_list(g(resp, "output")));
    candidates.extend([g(d, "item"), g(d, "output_item"), g(resp, "output_item")].into_iter().flatten().filter(|v| truthy(Some(v))));
    let mut collected = Vec::new();
    for entry in candidates {
        let e = Some(entry);
        if !is_obj(e) {
            continue;
        }
        if let Some(tc) = non_empty_array(g(e, "tool_calls")) {
            return Some(tc.clone());
        }
        let ty = as_str(g(e, "type"));
        if ty == Some("tool_call") || ty == Some("function_call") {
            collected.extend(build_responses_tool_call(entry));
            continue;
        }
        for part in g(e, "content").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]) {
            let p = Some(part);
            if !is_obj(p) {
                continue;
            }
            if let Some(tc) = non_empty_array(g(p, "tool_calls")) {
                return Some(tc.clone());
            }
            let pt = as_str(g(p, "type"));
            if pt == Some("tool_call") || pt == Some("function_call") {
                collected.extend(build_responses_tool_call(part));
            }
        }
    }
    if collected.is_empty() {
        None
    } else {
        Some(collected)
    }
}

fn extract_tool_calls(data: &Value, use_responses_api: bool) -> Option<Vec<Value>> {
    if use_responses_api {
        extract_responses_tool_calls(data)
    } else {
        extract_chat_tool_calls(data)
    }
}

fn value_to_opt_string(v: Option<&Value>) -> Option<String> {
    match nn(v) {
        Some(Value::String(s)) => Some(s.clone()),
        Some(other) => Some(js_string(other)),
        None => None,
    }
}

fn extract_finish_reason(data: &Value, use_responses_api: bool) -> Option<String> {
    let d = Some(data);
    if use_responses_api {
        return value_to_opt_string(first_truthy(&[g(d, "status"), g(g(d, "response"), "status")]));
    }
    value_to_opt_string(g(gi(g(d, "choices"), 0), "finish_reason"))
}

fn has_text(s: &str) -> bool {
    !s.trim().is_empty()
}

fn join_non_empty(parts: Vec<String>, sep: &str) -> Option<String> {
    let parts: Vec<String> = parts.into_iter().filter(|s| !s.is_empty()).collect();
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(sep))
    }
}

fn collect_text(value: Option<&Value>) -> Option<String> {
    match value {
        Some(Value::String(s)) if has_text(s) => Some(s.clone()),
        Some(Value::Array(a)) => join_non_empty(a.iter().filter_map(|e| collect_text(Some(e))).collect(), ""),
        Some(Value::Object(_)) => [
            "text",
            "summary_text",
            "reasoning",
            "reasoning_text",
            "reasoning_content",
            "content",
            "output_text",
            "description",
        ]
        .iter()
        .find_map(|key| as_str(g(value, key)).filter(|s| has_text(s)).map(str::to_string)),
        _ => None,
    }
}

fn collect_reasoning_from_output(output: Option<&Value>) -> Option<String> {
    let mut parts = Vec::new();
    for entry in as_list(output) {
        let e = Some(entry);
        if !is_obj(e) || as_str(g(e, "type")) != Some("reasoning") {
            continue;
        }
        parts.extend(collect_text(g(e, "summary")));
        parts.extend(collect_text(g(e, "content")));
        parts.extend(collect_text(e));
    }
    join_non_empty(parts, "")
}

fn collect_from_response_summary(summary: Option<&Value>) -> Option<String> {
    let parts = as_list(summary)
        .into_iter()
        .filter_map(|entry| {
            let e = Some(entry);
            if !is_obj(e) {
                return None;
            }
            let ty = type_lower(entry);
            if ty != "summary_text" && ty != "reasoning_text" && ty != "text" {
                return collect_text(e);
            }
            collect_text(nullish(&[g(e, "text"), g(e, "summary_text"), g(e, "reasoning_text")]))
        })
        .collect();
    join_non_empty(parts, "")
}

fn extract_responses_reasoning_text(data: &Value) -> Option<String> {
    let d = Some(data);
    if !is_obj(d) {
        return None;
    }
    match as_str(g(d, "type")) {
        Some("response.reasoning_summary_text.delta") | Some("response.reasoning.delta") => {
            if let Some(delta) = as_str(g(d, "delta")) {
                return Some(delta.to_string());
            }
        }
        Some("response.reasoning_summary_text.done") | Some("response.reasoning.done") => {
            if let Some(text) = as_str(g(d, "text")) {
                return Some(text.to_string());
            }
        }
        _ => {}
    }
    let resp = g(d, "response");
    let candidates: Vec<String> = [
        collect_reasoning_from_output(g(d, "output")),
        collect_reasoning_from_output(g(resp, "output")),
        collect_from_response_summary(g(g(d, "reasoning"), "summary")),
        collect_from_response_summary(g(g(resp, "reasoning"), "summary")),
        collect_text(g(d, "reasoning")),
        collect_text(g(d, "reasoning_text")),
        collect_text(g(d, "reasoning_content")),
        collect_text(g(d, "reasoning_summary")),
        collect_text(g(resp, "reasoning")),
        collect_text(g(resp, "reasoning_text")),
        collect_text(g(resp, "reasoning_content")),
        collect_text(g(resp, "reasoning_summary")),
    ]
    .into_iter()
    .flatten()
    .filter(|s| has_text(s))
    .collect();
    if !candidates.is_empty() {
        return Some(candidates.join(" "));
    }
    let output_text = trimmed(g(d, "output_text")).or_else(|| trimmed(g(resp, "output_text")));
    let output_items: &[Value] = g(d, "output")
        .and_then(Value::as_array)
        .or_else(|| g(resp, "output").and_then(Value::as_array))
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let has_item = |t: &str| output_items.iter().any(|e| is_obj(Some(e)) && as_str(g(Some(e), "type")) == Some(t));
    if has_item("reasoning") || output_text.is_none() {
        return None;
    }
    if has_item("function_call") {
        return Some(SELECTING_TOOL_REASONING.into());
    }
    Some(PLANNING_REASONING.into())
}

fn extract_responses_reasoning_delta(data: &Value) -> Option<String> {
    let d = Some(data);
    match as_str(g(d, "type"))? {
        "response.reasoning_summary_text.delta" | "response.reasoning.delta" => as_str(g(d, "delta")).map(str::to_string),
        _ => None,
    }
}

/// `extractReasoningText(raw)` (DeepSeek's `extractReasoning` is identical).
pub(crate) fn extract_reasoning_text(raw: Option<&Value>) -> Option<String> {
    match raw {
        Some(Value::String(s)) => Some(s.trim().to_string()).filter(|s| !s.is_empty()),
        Some(Value::Array(a)) => {
            let joined: String = a.iter().filter_map(|e| extract_reasoning_text(Some(e))).collect();
            Some(joined).filter(|s| !s.is_empty())
        }
        Some(Value::Object(_)) => ["text", "reasoning", "reasoning_content"]
            .iter()
            .find_map(|key| as_str(g(raw, key)))
            .and_then(|s| Some(s.trim().to_string()).filter(|s| !s.is_empty())),
        _ => None,
    }
}

fn extract_chat_reasoning(data: &Value) -> Option<String> {
    let choice = gi(g(Some(data), "choices"), 0);
    let delta = g(choice, "delta");
    let message = g(choice, "message");
    extract_reasoning_text(nullish(&[
        g(delta, "reasoning"),
        g(delta, "reasoning_content"),
        g(delta, "reasoning_details"),
        g(message, "reasoning"),
        g(message, "reasoning_content"),
        g(message, "reasoning_details"),
    ]))
}

fn extract_response_text(data: &Value, use_responses_api: bool) -> Option<String> {
    let d = Some(data);
    if use_responses_api {
        let resp = g(d, "response");
        if let Some(m) = extract_media_from_responses_output(g(d, "output")).or_else(|| extract_media_from_responses_output(g(resp, "output"))) {
            return Some(m);
        }
        if let Some(t) = ne_str(g(d, "output_text")).or_else(|| ne_str(g(resp, "output_text"))) {
            return Some(t.to_string());
        }
        for entry in non_empty_array(g(d, "output")).map(Vec::as_slice).unwrap_or(&[]) {
            for part in g(Some(entry), "content").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]) {
                if let Some(t) = ne_str(g(Some(part), "text")).or_else(|| ne_str(g(Some(part), "delta"))) {
                    return Some(t.to_string());
                }
            }
        }
        if extract_responses_tool_calls(data).is_some() {
            return Some(String::new());
        }
        return None;
    }
    let message = g(gi(g(d, "choices"), 0), "message");
    if let Some(m) = extract_media_from_chat_message(message) {
        return Some(m);
    }
    let raw = g(message, "content");
    if let Some(s) = ne_str(raw) {
        return Some(s.to_string());
    }
    if let Some(parts) = raw.and_then(Value::as_array) {
        let normalized = normalize_content(raw);
        if !normalized.is_empty() {
            return Some(normalized);
        }
        for part in parts {
            let p = Some(part);
            if !is_obj(p) {
                continue;
            }
            for t in [g(p, "text"), g(p, "transcript"), g(p, "output_text"), g(g(p, "audio"), "transcript")] {
                if let Some(s) = ne_str(t) {
                    return Some(s.to_string());
                }
            }
        }
    }
    if let Some(t) = ne_str(g(g(message, "audio"), "transcript")) {
        return Some(t.to_string());
    }
    if truthy(g(message, "audio")) || raw.is_some_and(Value::is_array) {
        return Some("[Audio output generated]".into());
    }
    if non_empty_array(g(message, "tool_calls")).is_some() {
        return Some(String::new());
    }
    None
}

/// `String(x)` of the `a || b || ''` result the TS appended to the full response.
pub(crate) fn chunk_text(v: Option<&Value>) -> String {
    match v {
        Some(x) if truthy(Some(x)) => js_string(x),
        _ => String::new(),
    }
}

fn extract_responses_stream_chunk(parsed: &Value) -> String {
    let p = Some(parsed);
    let event_type = as_str(g(p, "type")).unwrap_or("");
    if event_type == "response.output_text.delta" || event_type == "response.refusal.delta" {
        return as_str(g(p, "delta")).unwrap_or("").to_string();
    }
    if event_type == "response.output_text.done"
        || event_type.starts_with("response.function_call_arguments")
        || event_type.starts_with("response.reasoning")
        || event_type == "response.output_item.added"
        || event_type == "response.output_item.done"
        || event_type == "response.content_part.added"
        || event_type == "response.content_part.done"
    {
        return String::new();
    }
    let resp = g(p, "response");
    if let Some(m) = extract_media_from_responses_output(g(p, "output"))
        .or_else(|| extract_media_from_responses_output(g(resp, "output")))
        .or_else(|| extract_media_from_parts(g(p, "content").filter(|c| c.is_array())))
    {
        return m;
    }
    if let Some(a) = extract_audio_from_part(nullish(&[g(p, "audio"), g(p, "output_audio"), p])) {
        return a;
    }
    if extract_responses_tool_calls(parsed).is_some() {
        return String::new();
    }
    let first_content = gi(g(gi(g(p, "output"), 0), "content"), 0);
    chunk_text(first_truthy(&[
        g(p, "delta"),
        g(p, "output_text_delta"),
        g(p, "output_text"),
        g(resp, "delta"),
        g(resp, "output_text_delta"),
        g(resp, "output_text"),
        g(first_content, "delta"),
        g(first_content, "text"),
    ]))
}

fn extract_chat_stream_chunk(parsed: &Value) -> String {
    let choice = gi(g(Some(parsed), "choices"), 0);
    let delta = g(choice, "delta");
    let message = g(choice, "message");
    let media = extract_media_from_parts(g(delta, "content").filter(|c| c.is_array()))
        .or_else(|| extract_audio_from_part(nullish(&[g(delta, "audio"), delta])))
        .or_else(|| extract_media_from_parts(g(message, "content").filter(|c| c.is_array())))
        .or_else(|| extract_audio_from_part(nullish(&[g(message, "audio"), message])));
    if let Some(m) = media {
        return m;
    }
    chunk_text(first_truthy(&[
        g(delta, "content"),
        g(delta, "text"),
        g(delta, "transcript"),
        g(g(delta, "audio"), "transcript"),
        g(g(message, "audio"), "transcript"),
    ]))
}

fn usage_num(usage: Option<&Value>, key: &str) -> Option<f64> {
    g(usage, key).and_then(Value::as_f64)
}

fn extract_usage(data: &Value, use_responses_api: bool) -> Option<ProviderUsage> {
    let d = Some(data);
    let (prompt, completion, total) = if use_responses_api {
        let usage = first_truthy(&[g(d, "usage"), g(g(d, "response"), "usage")]);
        usage?;
        (
            usage_num(usage, "input_tokens").or_else(|| usage_num(usage, "prompt_tokens")),
            usage_num(usage, "output_tokens").or_else(|| usage_num(usage, "completion_tokens")),
            usage_num(usage, "total_tokens"),
        )
    } else {
        let usage = g(d, "usage").filter(|u| truthy(Some(u)));
        usage?;
        (usage_num(usage, "prompt_tokens"), usage_num(usage, "completion_tokens"), usage_num(usage, "total_tokens"))
    };
    if prompt.is_none() && completion.is_none() && total.is_none() {
        return None;
    }
    Some(ProviderUsage { prompt_tokens: prompt, completion_tokens: completion, total_tokens: total })
}

fn code_suffix(code: Option<&Value>) -> String {
    code.filter(|c| truthy(Some(c))).map(|c| format!(" (code: {})", js_string(c))).unwrap_or_default()
}

fn extract_api_error_message(error: &UpstreamError) -> String {
    let data = error.data.as_ref();
    let api_error = g(data, "error");
    if let Some(s) = as_str(api_error) {
        return format!("{s}{}", code_suffix(g(data, "code")));
    }
    if is_obj(api_error) {
        let mut out = first_truthy(&[g(api_error, "message"), g(api_error, "error"), g(data, "message")])
            .map(js_string)
            .unwrap_or_else(|| "Unknown API error".into());
        out.push_str(&code_suffix(first_truthy(&[g(api_error, "code"), g(data, "code")])));
        if let Some(t) = g(api_error, "type").filter(|t| truthy(Some(t))) {
            out.push_str(&format!(" [{}]", js_string(t)));
        }
        return out;
    }
    if let Some(m) = ne_str(g(data, "message")) {
        return format!("{m}{}", code_suffix(g(data, "code")));
    }
    if error.message.is_empty() {
        "Unknown API error".into()
    } else {
        error.message.clone()
    }
}

/// `normalizeUnsupportedParamName(raw)`
fn normalize_unsupported_param_name(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let quotes: &[char] = &['\'', '"', '`'];
    let unquoted = trimmed.trim_start_matches(quotes).trim_end_matches(quotes);
    let base = unquoted.split(['.', '[']).next().unwrap_or("").trim();
    if base.is_empty() {
        return None;
    }
    Some(base.to_lowercase())
}

fn push_unique(list: &mut Vec<String>, v: String) {
    if !list.contains(&v) {
        list.push(v);
    }
}

fn extract_unsupported_params(error: &UpstreamError) -> Vec<String> {
    let mut results: Vec<String> = Vec::new();
    let data = error.data.as_ref();
    if let Some(p) = as_str(first_truthy(&[g(g(data, "error"), "param"), g(data, "param")])) {
        if let Some(n) = normalize_unsupported_param_name(p) {
            push_unique(&mut results, n);
        }
    }
    let message = extract_api_error_message(error);
    for pattern in UNSUPPORTED_PATTERNS.iter() {
        if let Some(n) = pattern.captures(&message).and_then(|c| c.get(1)).and_then(|m| normalize_unsupported_param_name(m.as_str())) {
            push_unique(&mut results, n);
        }
    }
    if results.is_empty() {
        if let Some(list) = UNSUPPORTED_LIST.captures(&message).and_then(|c| c.get(1)) {
            for entry in list.as_str().split(',') {
                if let Some(n) = normalize_unsupported_param_name(entry) {
                    push_unique(&mut results, n);
                }
            }
        }
    }
    results
}

fn is_missing_messages_error(error: &UpstreamError) -> bool {
    let m = extract_api_error_message(error).to_lowercase();
    m.contains("missing required parameter: 'messages'") || m.contains("missing required parameter: \"messages\"")
}

fn is_missing_input_error(error: &UpstreamError) -> bool {
    let m = extract_api_error_message(error).to_lowercase();
    m.contains("missing required parameter: 'input'") || m.contains("missing required parameter: \"input\"")
}

/// Propagated (unwrapped) upstream error as a [`DetailedError`]: message plus the axios
/// fields the classifiers read (`code`, `status`, `response.status`, `response.data`).
pub(crate) fn upstream_to_detailed(e: &UpstreamError, secret: &str) -> DetailedError {
    let mut d = DetailedError::new(redact_secret(&e.message, secret));
    if let Value::Object(fields) = e.to_value(secret) {
        for (k, v) in fields {
            if k != "message" && k != "name" && k != "config" {
                d = d.with(&k, v);
            }
        }
    }
    d
}

// ---------------------------------------------------------------------------------------
// Payload builders
// ---------------------------------------------------------------------------------------

fn model_id_of(m: &Value) -> String {
    as_str(g(g(Some(m), "model"), "id")).unwrap_or("").to_string()
}

fn stream_options(m: &Value, drop_include_usage: bool) -> Option<Value> {
    let mut existing = g(Some(m), "stream_options").and_then(Value::as_object).cloned().unwrap_or_default();
    if drop_include_usage {
        existing.shift_remove("include_usage");
    }
    if existing.is_empty() {
        None
    } else {
        Some(Value::Object(existing))
    }
}

/// `normalizeChatMessages(message)` (DeepSeek's `buildMessages` differs only in content
/// normalization, see `normalize_content_parts`).
pub(crate) fn build_chat_messages(m: &Value, normalize_content_parts: bool) -> Vec<Value> {
    let msg = Some(m);
    let synthesized;
    let source: Vec<&Value> = match non_empty_array(g(msg, "messages")) {
        Some(list) => list.iter().collect(),
        None => {
            let mut entry = Map::new();
            entry.insert("role".into(), first_truthy(&[g(msg, "role")]).cloned().unwrap_or(json!("user")));
            if let Some(c) = g(msg, "content") {
                entry.insert("content".into(), c.clone());
            }
            if let Some(tc) = non_empty_array(g(msg, "tool_calls")) {
                entry.insert("tool_calls".into(), Value::Array(tc.clone()));
            }
            if let Some(id) = trimmed(g(msg, "tool_call_id")) {
                entry.insert("tool_call_id".into(), json!(id));
            }
            if let Some(n) = trimmed(g(msg, "name")) {
                entry.insert("name".into(), json!(n));
            }
            synthesized = Value::Object(entry);
            vec![&synthesized]
        }
    };
    source
        .into_iter()
        .map(|entry| {
            let e = Some(entry);
            let mut normalized = Map::new();
            if normalize_content_parts {
                let raw_role = as_str(g(e, "role")).map(str::trim).unwrap_or("");
                normalized.insert("role".into(), json!(if raw_role.is_empty() { "user" } else { raw_role }));
            } else {
                // DeepSeek: `typeof role === 'string' && role.trim() ? role : 'user'` (untrimmed).
                let role = as_str(g(e, "role")).filter(|r| !r.trim().is_empty()).unwrap_or("user");
                normalized.insert("role".into(), json!(role));
            }
            if let Some(c) = g(e, "content") {
                normalized.insert("content".into(), if normalize_content_parts { normalize_chat_content(c) } else { c.clone() });
            }
            if let Some(tc) = non_empty_array(g(e, "tool_calls")) {
                normalized.insert("tool_calls".into(), Value::Array(tc.clone()));
            }
            if let Some(id) = trimmed(g(e, "tool_call_id")) {
                normalized.insert("tool_call_id".into(), json!(id));
            }
            if let Some(n) = trimmed(g(e, "name")) {
                normalized.insert("name".into(), json!(n));
            }
            Value::Object(normalized)
        })
        .collect()
}

fn insert_if(target: &mut Map<String, Value>, key: &str, v: Option<&Value>, pred: impl Fn(&Value) -> bool) {
    if let Some(v) = v.filter(|x| pred(x)) {
        target.insert(key.into(), v.clone());
    }
}

fn is_truthy_value(v: &Value) -> bool {
    truthy(Some(v))
}

fn attach_chat_optional_params(target: &mut Map<String, Value>, m: &Value) {
    let msg = Some(m);
    let model_id = model_id_of(m);
    let sampling = supports_sampling_params(&model_id);
    insert_if(target, "system", g(msg, "system"), is_truthy_value);
    insert_if(target, "response_format", g(msg, "response_format"), is_truthy_value);
    insert_if(target, "max_tokens", g(msg, "max_tokens"), Value::is_number);
    if sampling {
        insert_if(target, "temperature", g(msg, "temperature"), Value::is_number);
        insert_if(target, "top_p", g(msg, "top_p"), Value::is_number);
    }
    insert_if(target, "metadata", g(msg, "metadata"), is_truthy_value);
    if let Some(tools) = g(msg, "tools") {
        target.insert("tools".into(), normalize_chat_tools(Some(tools)).unwrap_or_else(|| tools.clone()));
    }
    if let Some(tc) = g(msg, "tool_choice") {
        target.insert("tool_choice".into(), normalize_chat_tool_choice(tc));
    }
    if let Some(r) = g(msg, "reasoning") {
        if supports_reasoning_param(&model_id) {
            target.insert("reasoning".into(), r.clone());
        }
    }
    if let Some(st) = trimmed(g(msg, "service_tier")) {
        target.insert("service_tier".into(), json!(st));
    }
    let has_audio_input = has_audio_input_content(g(msg, "content"));
    let has_audio_modality = g(msg, "modalities")
        .and_then(Value::as_array)
        .is_some_and(|a| a.iter().any(|x| js_string(x).to_lowercase() == "audio"));
    if is_audio_model(&model_id) && !has_audio_input && !has_audio_modality {
        target.insert("modalities".into(), json!(["text", "audio"]));
        let audio = g(msg, "audio").filter(|v| truthy(Some(v))).cloned().unwrap_or(json!({ "voice": "alloy", "format": "wav" }));
        target.insert("audio".into(), audio);
    } else {
        insert_if(target, "modalities", g(msg, "modalities"), is_truthy_value);
        insert_if(target, "audio", g(msg, "audio"), is_truthy_value);
    }
}

fn build_chat_payload(m: &Value, stream: bool, has_custom_endpoint: bool) -> Value {
    let model_id = model_id_of(m);
    let mut payload = Map::new();
    payload.insert("model".into(), g(g(Some(m), "model"), "id").cloned().unwrap_or(Value::Null));
    payload.insert("messages".into(), Value::Array(build_chat_messages(m, true)));
    if stream {
        payload.insert("stream".into(), json!(true));
        if let Some(so) = stream_options(m, has_custom_endpoint) {
            payload.insert("stream_options".into(), so);
        }
    }
    attach_chat_optional_params(&mut payload, m);
    if is_audio_model(&model_id) {
        if let Some(Value::Object(audio)) = payload.get_mut("audio") {
            let requested = audio.get("format").and_then(Value::as_str).map(str::to_lowercase).unwrap_or_default();
            if stream {
                if requested != "pcm16" {
                    audio.insert("format".into(), json!("pcm16"));
                }
            } else if requested.is_empty() {
                audio.insert("format".into(), json!("wav"));
            }
        }
    }
    Value::Object(payload)
}

fn attach_responses_optional_params(target: &mut Map<String, Value>, m: &Value) {
    let msg = Some(m);
    let model_id = model_id_of(m);
    let sampling = supports_sampling_params(&model_id);
    if let Some(fmt) = normalize_responses_text_format(g(msg, "response_format")) {
        let mut text = target.get("text").and_then(Value::as_object).cloned().unwrap_or_default();
        text.insert("format".into(), fmt);
        target.insert("text".into(), Value::Object(text));
    }
    let max_output = g(msg, "max_output_tokens").filter(|v| v.is_number());
    insert_if(target, "max_output_tokens", max_output, |_| true);
    if max_output.is_none() {
        insert_if(target, "max_output_tokens", g(msg, "max_tokens"), Value::is_number);
    }
    if sampling {
        insert_if(target, "temperature", g(msg, "temperature"), Value::is_number);
        insert_if(target, "top_p", g(msg, "top_p"), Value::is_number);
    }
    insert_if(target, "metadata", g(msg, "metadata"), is_truthy_value);
    if let Some(tools) = g(msg, "tools") {
        target.insert("tools".into(), normalize_responses_tools(Some(tools)).unwrap_or_else(|| tools.clone()));
    }
    if let Some(tc) = g(msg, "tool_choice") {
        target.insert("tool_choice".into(), normalize_responses_tool_choice(tc));
    }
    if let Some(r) = g(msg, "reasoning") {
        if supports_reasoning_param(&model_id) {
            let value = match trimmed(Some(r)) {
                Some(effort) => json!({ "effort": effort }),
                None => r.clone(),
            };
            target.insert("reasoning".into(), value);
        }
    }
    if let Some(st) = trimmed(g(msg, "service_tier")) {
        target.insert("service_tier".into(), json!(st));
    }
    for key in ["instructions", "modalities", "audio"] {
        insert_if(target, key, g(msg, key), is_truthy_value);
    }
    if is_computer_use_model(&model_id) && !target.contains_key("truncation") {
        target.insert("truncation".into(), json!("auto"));
    }
}

fn role_is(e: &Value, r: &str) -> bool {
    as_str(g(Some(e), "role")) == Some(r)
}

fn build_responses_payload(m: &Value, stream: bool) -> Value {
    let msg = Some(m);
    let input_source = if non_empty_array(g(msg, "messages")).is_some() { g(msg, "messages") } else { g(msg, "content") };
    let mut normalized_input: Vec<Value> = normalize_responses_input(input_source)
        .into_iter()
        .map(|entry| {
            let Some(obj) = entry.as_object() else { return entry };
            let Some(role) = obj.get("role") else { return entry };
            let mut cleaned = Map::new();
            cleaned.insert("role".into(), if role.as_str() == Some("tool") { json!("assistant") } else { role.clone() });
            cleaned.insert("content".into(), obj.get("content").cloned().unwrap_or(Value::Null));
            if let Some(n) = trimmed(obj.get("name")) {
                cleaned.insert("name".into(), json!(n));
            }
            Value::Object(cleaned)
        })
        .collect();
    let normalized_model_id = normalize_model_id(&model_id_of(m));
    let is_codex = normalized_model_id.contains("codex");
    let codex_single_turn_env = std::env::var("CODEX_SINGLE_TURN_ONLY").ok().as_deref() == Some("1");
    let responses_single_turn_enabled = std::env::var("RESPONSES_SINGLE_TURN_ONLY").ok().as_deref() != Some("0");
    let is_single_turn_model = is_codex || normalized_model_id.contains("gpt-5") || normalized_model_id.contains("gpt-4.1");
    let has_tool_definitions = non_empty_array(g(msg, "tools")).is_some();
    let has_tool_choice = g(msg, "tool_choice").is_some();
    let has_stateful_input =
        truthy(g(msg, "previous_response_id")) || normalized_input.iter().any(has_stateful_responses_input_entry);
    let can_collapse = !has_tool_definitions && !has_tool_choice && !has_stateful_input;
    let user_count = normalized_input.iter().filter(|e| role_is(e, "user")).count();
    let should_collapse = can_collapse
        && ((is_codex && codex_single_turn_env) || (responses_single_turn_enabled && is_single_turn_model && user_count > 1));
    if should_collapse {
        if let Some(last_user) = normalized_input.iter().rev().find(|e| role_is(e, "user")).cloned() {
            let mut collapsed: Vec<Value> =
                normalized_input.iter().filter(|e| role_is(e, "system") || role_is(e, "developer")).cloned().collect();
            collapsed.push(last_user);
            normalized_input = collapsed;
        }
    }
    for entry in normalized_input.iter_mut() {
        if !role_is(entry, "assistant") {
            continue;
        }
        let Some(Value::Array(content)) = entry.as_object_mut().and_then(|o| o.get_mut("content")) else { continue };
        for part in content.iter_mut() {
            if !is_obj(Some(part)) {
                continue;
            }
            let ty = type_lower(part);
            let text = as_str(g(Some(part), "text")).map(str::to_string);
            if (ty == "input_text" || ty == "text") && text.is_some() {
                *part = json!({ "type": "output_text", "text": text });
            } else if ty == "output_text" && text.is_none() {
                if let Some(ot) = as_str(g(Some(part), "output_text")).map(str::to_string) {
                    *part = json!({ "type": "output_text", "text": ot });
                }
            }
        }
    }
    let mut payload = Map::new();
    payload.insert("model".into(), g(g(msg, "model"), "id").cloned().unwrap_or(Value::Null));
    payload.insert("input".into(), Value::Array(normalized_input));
    if stream {
        payload.insert("stream".into(), json!(true));
    }
    if let Some(prev) = trimmed(g(msg, "previous_response_id")) {
        payload.insert("previous_response_id".into(), json!(prev));
    }
    if stream {
        if let Some(so) = stream_options(m, true) {
            payload.insert("stream_options".into(), so);
        }
    }
    attach_responses_optional_params(&mut payload, m);
    Value::Object(payload)
}

fn latency_ms(start: Instant) -> f64 {
    start.elapsed().as_millis() as f64
}

// ---------------------------------------------------------------------------------------
// The client
// ---------------------------------------------------------------------------------------

struct Inner {
    api_key: String,
    endpoint_url: String,
    has_custom_endpoint: bool,
    unsupported_params_by_model: Mutex<HashMap<String, HashSet<String>>>,
    init_error: Option<String>,
}

/// OpenAI-compatible provider client (`class OpenAI`). Cheap to clone; clones share the
/// learned unsupported-parameter state, as calls on one TS instance did.
#[derive(Clone)]
pub struct OpenAI {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for OpenAI {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAI")
            .field("endpoint_url", &sanitize_provider_error_text(&self.inner.endpoint_url))
            .field("has_custom_endpoint", &self.inner.has_custom_endpoint)
            .field("has_api_key", &!self.inner.api_key.is_empty())
            .finish()
    }
}

/// How a stream's events are turned into chunks.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamMode {
    /// Primary / unsupported-param retry / chat fallback.
    Standard { responses: bool },
    /// The Responses fallback after a chat "missing messages" error: text only.
    MinimalResponses,
}

enum PumpError {
    ConsumerGone,
    Upstream(UpstreamError),
}

pub(crate) type ChunkTx = mpsc::Sender<anyhow::Result<ProviderStreamChunk>>;

struct CallPlan {
    forced_responses: bool,
    use_responses_api: bool,
    url: String,
}

impl OpenAI {
    /// `new OpenAI(apiKey, endpointUrl)`, returning the constructor's error instead of
    /// throwing.
    pub fn try_new(api_key: &str, endpoint_url: Option<&str>) -> anyhow::Result<Self> {
        let client = Self::new(api_key, endpoint_url);
        if let Some(e) = &client.inner.init_error {
            anyhow::bail!("{e}");
        }
        Ok(client)
    }

    /// `new OpenAI(apiKey, endpointUrl)`. Invalid arguments yield a client whose calls
    /// fail with the constructor's error message (see [`OpenAI::try_new`]).
    pub fn new(api_key: &str, endpoint_url: Option<&str>) -> Self {
        let endpoint = endpoint_url.filter(|u| !u.is_empty());
        let mut init_error = None;
        let endpoint_value = if api_key.is_empty() && endpoint.is_none() {
            init_error = Some("Either an OpenAI API key or an endpoint URL must be provided".to_string());
            String::new()
        } else if api_key.starts_with("sk-") {
            endpoint.unwrap_or(OPENAI_CHAT_ENDPOINT).to_string()
        } else if let Some(e) = endpoint {
            e.to_string()
        } else {
            init_error = Some("Endpoint URL must be provided if API key is not an OpenAI API key".to_string());
            String::new()
        };
        Self {
            inner: Arc::new(Inner {
                api_key: api_key.to_string(),
                endpoint_url: endpoint_value,
                has_custom_endpoint: endpoint.is_some(),
                unsupported_params_by_model: Mutex::new(HashMap::new()),
                init_error,
            }),
        }
    }

    /// The configured endpoint URL (`this.endpointUrl`).
    pub fn endpoint_url(&self) -> &str {
        &self.inner.endpoint_url
    }

    /// `resolveChatEndpoint()`
    pub fn resolve_chat_endpoint(&self) -> String {
        self.inner.resolve_chat_endpoint()
    }

    /// `resolveResponsesEndpoint()`
    pub fn resolve_responses_endpoint(&self) -> String {
        self.inner.resolve_responses_endpoint()
    }

    /// `resolveEndpoint(modelId, forceResponses)`
    pub fn resolve_endpoint(&self, model_id: &str, force_responses: bool) -> String {
        self.inner.resolve_endpoint(model_id, force_responses)
    }

    /// Whether a call for this message goes to the Responses API.
    pub fn uses_responses_api(&self, message: &IMessage) -> anyhow::Result<bool> {
        Ok(self.inner.plan(&serde_json::to_value(message)?).use_responses_api)
    }

    /// `buildChatPayload(message, stream)`.
    pub fn build_chat_payload(&self, message: &IMessage, stream: bool) -> anyhow::Result<Value> {
        Ok(build_chat_payload(&serde_json::to_value(message)?, stream, self.inner.has_custom_endpoint))
    }

    /// `buildResponsesPayload(message, stream)`.
    pub fn build_responses_payload(&self, message: &IMessage, stream: bool) -> anyhow::Result<Value> {
        Ok(build_responses_payload(&serde_json::to_value(message)?, stream))
    }
}

impl Inner {
    fn redact(&self, text: &str) -> String {
        redact_secret(text, &self.api_key)
    }

    fn log_url(&self, url: &str) -> String {
        sanitize_provider_error_text(&self.redact(url))
    }

    fn resolve_chat_endpoint(&self) -> String {
        if !self.has_custom_endpoint {
            return OPENAI_CHAT_ENDPOINT.into();
        }
        let url = &self.endpoint_url;
        if url.contains("/responses") {
            return url.replacen("/responses", "/chat/completions", 1);
        }
        if url.ends_with("/v1") {
            return format!("{url}/chat/completions");
        }
        if let Some(idx) = url.find("/v1/") {
            return format!("{}chat/completions", &url[..idx + 4]);
        }
        url.clone()
    }

    fn resolve_responses_endpoint(&self) -> String {
        if !self.has_custom_endpoint {
            return OPENAI_RESPONSES_ENDPOINT.into();
        }
        let url = &self.endpoint_url;
        if url.contains("/chat/completions") {
            return url.replacen("/chat/completions", "/responses", 1);
        }
        if url.ends_with("/v1") {
            return format!("{url}/responses");
        }
        if let Some(idx) = url.find("/v1/") {
            return format!("{}responses", &url[..idx + 4]);
        }
        url.clone()
    }

    fn resolve_endpoint(&self, model_id: &str, force_responses: bool) -> String {
        if should_use_responses_api(model_id, force_responses) {
            self.resolve_responses_endpoint()
        } else {
            self.resolve_chat_endpoint()
        }
    }

    fn plan(&self, m: &Value) -> CallPlan {
        if self.is_local() {
            // Whatever a local model is called, its server speaks chat completions.
            return CallPlan { forced_responses: false, use_responses_api: false, url: self.endpoint_url.clone() };
        }
        let model_id = model_id_of(m);
        let forced_responses = self.has_custom_endpoint && is_responses_endpoint(&self.endpoint_url);
        let force = forced_responses || truthy(g(Some(m), "useResponsesApi"));
        CallPlan {
            forced_responses,
            use_responses_api: should_use_responses_api(&model_id, force),
            url: self.resolve_endpoint(&model_id, force),
        }
    }

    fn build_payload(&self, m: &Value, use_responses_api: bool, stream: bool) -> Value {
        if use_responses_api {
            build_responses_payload(m, stream)
        } else {
            build_chat_payload(m, stream, self.has_custom_endpoint)
        }
    }

    // -- unsupported params -------------------------------------------------------------

    fn record_unsupported_params(&self, model_id: &str, params: &[String]) -> Vec<String> {
        let key = normalize_model_id(model_id);
        let mut map = self.unsupported_params_by_model.lock();
        if !map.contains_key(&key) && map.len() >= MAX_TRACKED_MODELS {
            return Vec::new();
        }
        let set = map.entry(key).or_default();
        let mut added = Vec::new();
        for p in params {
            let Some(n) = normalize_unsupported_param_name(p) else { continue };
            if set.len() >= MAX_TRACKED_PARAMS_PER_MODEL {
                break;
            }
            if set.insert(n.clone()) {
                added.push(n);
            }
        }
        added
    }

    /// `stripUnsupportedParamsFromPayload(payload, modelId, extraParams)` -> (cleaned, removed).
    fn strip_unsupported_params_from_payload(
        &self,
        payload: Value,
        model_id: &str,
        extra_params: Option<&[String]>,
    ) -> (Value, Vec<String>) {
        let mut unsupported: HashSet<String> =
            self.unsupported_params_by_model.lock().get(&normalize_model_id(model_id)).cloned().unwrap_or_default();
        for p in extra_params.unwrap_or(&[]) {
            if let Some(n) = normalize_unsupported_param_name(p) {
                unsupported.insert(n);
            }
        }
        let Value::Object(mut cleaned) = payload else { return (payload, Vec::new()) };
        if unsupported.is_empty() {
            return (Value::Object(cleaned), Vec::new());
        }
        let mut removed: Vec<String> = Vec::new();
        let mut remove_key = |cleaned: &mut Map<String, Value>, key: &str| {
            if cleaned.shift_remove(key).is_some() {
                push_unique(&mut removed, key.to_string());
            }
        };
        let keys: Vec<String> = cleaned.keys().cloned().collect();
        for key in keys {
            let lower = key.to_lowercase();
            if ["model", "messages", "input", "stream"].contains(&lower.as_str()) {
                continue;
            }
            if unsupported.contains(&lower) {
                remove_key(&mut cleaned, &key);
            }
        }
        if unsupported.contains("max_tokens") {
            remove_key(&mut cleaned, "max_output_tokens");
        }
        if unsupported.contains("max_output_tokens") {
            remove_key(&mut cleaned, "max_tokens");
        }
        if unsupported.contains("tools") || unsupported.contains("tool_choice") {
            remove_key(&mut cleaned, "tools");
            remove_key(&mut cleaned, "tool_choice");
        }
        if unsupported.contains("audio") || unsupported.contains("modalities") {
            remove_key(&mut cleaned, "audio");
            remove_key(&mut cleaned, "modalities");
        }
        (Value::Object(cleaned), removed)
    }

    // -- HTTP ---------------------------------------------------------------------------

    /// Whether this provider is the models on this machine (`crate::local_models`).
    fn is_local(&self) -> bool {
        local_models::is_local_url(&self.endpoint_url)
    }

    /// A local model may have to wait for others and to be loaded first.
    fn timeout_ms(&self) -> u64 {
        if self.is_local() { local_models::request_timeout_ms() } else { get_request_timeout_ms() }
    }

    /// The error of a local model: its own words and status, which are meant for the
    /// person who asked ("doesn't fit", "the prompt is too long").
    fn local_error(&self, error: &UpstreamError) -> anyhow::Error {
        let api = g(error.data.as_ref(), "error");
        let message = match g(api, "message").filter(|v| truthy(Some(v))) {
            Some(m) => js_string(m),
            None => format!("The local model didn't answer: {}", error.message),
        };
        let status = error.status.or_else(|| (error.code.as_deref() == Some("ECONNABORTED")).then_some(504));
        anyhow::Error::new(local_models::error(status, as_str(g(api, "code")), &self.redact(&message)))
    }

    fn request(&self, url: &str, body: &Value) -> reqwest::RequestBuilder {
        let client = if self.is_local() { local_models::client() } else { http::http_client() };
        let mut req = client
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header(reqwest::header::ACCEPT, "application/json, text/plain, */*");
        if !self.api_key.is_empty() {
            req = req.header(reqwest::header::AUTHORIZATION, format!("Bearer {}", self.api_key));
        }
        req.body(js_json_stringify(body))
    }

    /// `axios.post(url, data, { headers, timeout })` -> `response.data`.
    async fn post_json(&self, url: &str, body: &Value) -> Result<Value, UpstreamError> {
        post_json_with(self.request(url, body), url, Some(self.timeout_ms())).await
    }

    /// `postSseRequest(url, data, headers)`
    async fn post_sse(&self, url: &str, body: &Value) -> Result<reqwest::Response, UpstreamError> {
        let timeout = self.timeout_ms();
        let resp = send_headers_timeout(self.request(url, body), timeout, url).await?;
        let status = resp.status().as_u16();
        if status < 400 {
            return Ok(resp);
        }
        let raw = read_stream_body_capped(resp, MAX_ERROR_BODY_BYTES).await;
        if self.is_local() {
            let data = serde_json::from_str(&raw).unwrap_or(Value::String(raw));
            return Err(UpstreamError { status: Some(status), data: Some(data), ..UpstreamError::plain(format!("HTTP {status}")) });
        }
        let mut message = format!("HTTP {status}");
        if !raw.is_empty() {
            message = match serde_json::from_str::<Value>(&raw) {
                Ok(parsed) => {
                    let api_error = g(Some(&parsed), "error");
                    match g(api_error, "message").filter(|v| truthy(Some(v))) {
                        Some(m) => {
                            let ty = g(api_error, "type")
                                .filter(|v| truthy(Some(v)))
                                .map(|t| format!(" [{}]", js_string(t)))
                                .unwrap_or_default();
                            format!("{}{}{ty}", js_string(m), code_suffix(g(api_error, "code")))
                        }
                        None => raw,
                    }
                }
                Err(_) => raw,
            };
        }
        Err(UpstreamError::plain(format!("API stream call failed: {message}")))
    }

    // -- sendMessage --------------------------------------------------------------------

    fn response_from(&self, data: &Value, use_responses_api: bool, latency: f64, with_reasoning: bool) -> Option<ProviderResponse> {
        let text = extract_response_text(data, use_responses_api)?;
        let reasoning = match (with_reasoning, use_responses_api) {
            (false, _) => None,
            (true, true) => extract_responses_reasoning_text(data),
            (true, false) => extract_chat_reasoning(data),
        };
        Some(ProviderResponse {
            response: text,
            latency,
            usage: extract_usage(data, use_responses_api),
            tool_calls: extract_tool_calls(data, use_responses_api),
            finish_reason: extract_finish_reason(data, use_responses_api),
            reasoning,
            ..Default::default()
        })
    }

    async fn primary_send(&self, url: &str, request_data: &Value, use_responses_api: bool, start: Instant) -> Result<ProviderResponse, UpstreamError> {
        let body = self.post_json(url, request_data).await?;
        let latency = latency_ms(start);
        let Some(response_text) = extract_response_text(&body, use_responses_api) else {
            let dump = sanitize_provider_error_text(&self.redact(&js_json_stringify(&body)));
            tracing::error!("Unexpected response structure from API: {}", truncate_for_log(&dump, 4000));
            return Err(UpstreamError::plain("Unexpected response structure from the API"));
        };
        let tool_calls = extract_tool_calls(&body, use_responses_api);
        let extracted = if use_responses_api { extract_responses_reasoning_text(&body) } else { extract_chat_reasoning(&body) }
            .filter(|s| !s.is_empty());
        let fallback = if use_responses_api && extracted.is_none() {
            if tool_calls.as_ref().is_some_and(|t| !t.is_empty()) {
                Some(SELECTING_TOOL_REASONING.to_string())
            } else if has_text(&response_text) {
                Some(PLANNING_REASONING.to_string())
            } else {
                None
            }
        } else {
            None
        };
        Ok(ProviderResponse {
            response: response_text,
            latency,
            usage: extract_usage(&body, use_responses_api),
            tool_calls,
            finish_reason: extract_finish_reason(&body, use_responses_api),
            reasoning: extracted.or(fallback),
            ..Default::default()
        })
    }

    async fn send_message(&self, message: &IMessage) -> anyhow::Result<ProviderResponse> {
        if let Some(e) = &self.init_error {
            anyhow::bail!("{e}");
        }
        let start = Instant::now();
        let m = serde_json::to_value(message)?;
        let model_id = model_id_of(&m);
        let plan = self.plan(&m);
        let use_responses_api = plan.use_responses_api;
        let url = plan.url.clone();
        let data = self.build_payload(&m, use_responses_api, false);
        let (request_data, _) = self.strip_unsupported_params_from_payload(data, &model_id, None);

        let error = match self.primary_send(&url, &request_data, use_responses_api, start).await {
            Ok(r) => return Ok(r),
            Err(e) if self.is_local() => return Err(self.local_error(&e)),
            Err(e) => e,
        };

        let missing_input = use_responses_api && is_missing_input_error(&error);
        let missing_messages = !use_responses_api && is_missing_messages_error(&error);
        if use_responses_api && (error.status == Some(400) || missing_input) {
            tracing::error!("[OpenAI][Responses] 400 payload summary: {}", summarize_responses_payload(&request_data));
        }

        let unsupported = extract_unsupported_params(&error);
        if !unsupported.is_empty() {
            self.record_unsupported_params(&model_id, &unsupported);
            let (cleaned, removed) = self.strip_unsupported_params_from_payload(request_data.clone(), &model_id, Some(&unsupported));
            if !removed.is_empty() {
                let retry_start = Instant::now();
                match self.post_json(&url, &cleaned).await {
                    Ok(body) => {
                        if let Some(r) = self.response_from(&body, use_responses_api, latency_ms(retry_start), true) {
                            return Ok(r);
                        }
                    }
                    Err(re) => {
                        tracing::error!("Retry after stripping unsupported params failed: {}", re.log_summary(&self.api_key))
                    }
                }
            }
        }

        let responses_only = is_responses_only_model(&model_id);
        if use_responses_api && (error.status == Some(400) || missing_input) && !plan.forced_responses && !responses_only {
            let chat_url = self.resolve_chat_endpoint();
            let chat_payload = build_chat_payload(&m, false, self.has_custom_endpoint);
            let (chat_cleaned, _) = self.strip_unsupported_params_from_payload(chat_payload, &model_id, None);
            let chat_start = Instant::now();
            match self.post_json(&chat_url, &chat_cleaned).await {
                Ok(body) => {
                    if let Some(r) = self.response_from(&body, false, latency_ms(chat_start), true) {
                        return Ok(r);
                    }
                }
                Err(fe) => tracing::error!("Chat fallback after responses API 400 failed: {}", fe.log_summary(&self.api_key)),
            }
        }
        if !use_responses_api && missing_messages {
            let responses_url = self.resolve_responses_endpoint();
            let responses_payload = build_responses_payload(&m, false);
            let (responses_cleaned, _) = self.strip_unsupported_params_from_payload(responses_payload, &model_id, None);
            let responses_start = Instant::now();
            match self.post_json(&responses_url, &responses_cleaned).await {
                Ok(body) => {
                    if let Some(r) = self.response_from(&body, true, latency_ms(responses_start), false) {
                        return Ok(r);
                    }
                }
                Err(fe) => {
                    tracing::error!("Responses fallback after chat missing messages failed: {}", fe.log_summary(&self.api_key))
                }
            }
        }

        let latency = latency_ms(start);
        spawn_log_unique_provider_error(ProviderErrorLogContext {
            provider: "openai".into(),
            operation: "sendMessage".into(),
            model_id: Some(model_id.clone()),
            endpoint: Some(self.log_url(&url)),
            latency_ms: Some(latency),
            error: error.to_value(&self.api_key),
            extra: None,
        });
        tracing::error!(
            "Error during sendMessage to {} (Latency: {latency}ms): {}",
            self.log_url(&url),
            error.log_summary(&self.api_key)
        );
        let error_message = self.redact(&extract_api_error_message(&error));
        Err(anyhow::Error::new(DetailedError::new(format!("API call failed: {error_message}")).with("__providerUniqueLogged", true)))
    }

    // -- streaming ----------------------------------------------------------------------

    async fn emit(&self, tx: &ChunkTx, chunk: ProviderStreamChunk) -> Result<(), PumpError> {
        tx.send(Ok(chunk)).await.map_err(|_| PumpError::ConsumerGone)
    }

    /// Consume one SSE response, forwarding chunks. `Ok(())` on `[DONE]`,
    /// `response.completed` or the end of the body.
    async fn pump(
        &self,
        mut resp: reqwest::Response,
        mode: StreamMode,
        start: Instant,
        url: &str,
        tx: &ChunkTx,
        parse_error_label: &str,
    ) -> Result<(), PumpError> {
        let idle_ms = self.timeout_ms();
        let mut consumer = SseLineConsumer::new();
        let mut full = String::new();
        loop {
            let Some(chunk) = next_chunk_idle(&mut resp, idle_ms, url).await.map_err(PumpError::Upstream)? else {
                return Ok(());
            };
            for data_message in consumer.feed(&chunk) {
                if tx.is_closed() {
                    return Err(PumpError::ConsumerGone);
                }
                if data_message == "[DONE]" {
                    let out = ProviderStreamChunk { latency: latency_ms(start), response: full.clone(), ..Default::default() };
                    self.emit(tx, out).await?;
                    return Ok(());
                }
                let parsed: Value = match serde_json::from_str(&data_message) {
                    Ok(v) => v,
                    Err(e) => {
                        tracing::error!("{parse_error_label} {e}");
                        continue;
                    }
                };
                let completed = as_str(g(Some(&parsed), "type")) == Some("response.completed");
                let out = match mode {
                    StreamMode::Standard { responses } => {
                        let tool_calls = extract_tool_calls(&parsed, responses);
                        let finish_reason = extract_finish_reason(&parsed, responses);
                        let reasoning =
                            if responses { extract_responses_reasoning_delta(&parsed) } else { extract_chat_reasoning(&parsed) };
                        if responses && completed {
                            let reasoning = reasoning.filter(|r| !r.is_empty()).or_else(|| {
                                if tool_calls.as_ref().is_some_and(|t| !t.is_empty()) {
                                    Some(SELECTING_TOOL_REASONING.to_string())
                                } else if has_text(&full) {
                                    Some(PLANNING_REASONING.to_string())
                                } else {
                                    None
                                }
                            });
                            let out = ProviderStreamChunk {
                                latency: latency_ms(start),
                                response: full.clone(),
                                anystream: parsed,
                                reasoning,
                                tool_calls,
                                finish_reason,
                                ..Default::default()
                            };
                            self.emit(tx, out).await?;
                            return Ok(());
                        }
                        let text = if responses { extract_responses_stream_chunk(&parsed) } else { extract_chat_stream_chunk(&parsed) };
                        full.push_str(&text);
                        ProviderStreamChunk {
                            chunk: text,
                            latency: latency_ms(start),
                            response: full.clone(),
                            anystream: parsed,
                            reasoning,
                            tool_calls,
                            finish_reason,
                            ..Default::default()
                        }
                    }
                    StreamMode::MinimalResponses => {
                        if completed {
                            let out = ProviderStreamChunk {
                                latency: latency_ms(start),
                                response: full.clone(),
                                anystream: parsed,
                                ..Default::default()
                            };
                            self.emit(tx, out).await?;
                            return Ok(());
                        }
                        let text = extract_responses_stream_chunk(&parsed);
                        full.push_str(&text);
                        ProviderStreamChunk {
                            chunk: text,
                            latency: latency_ms(start),
                            response: full.clone(),
                            anystream: parsed,
                            ..Default::default()
                        }
                    }
                };
                self.emit(tx, out).await?;
            }
        }
    }

    /// Post + pump. `Ok(())` = finished or consumer gone (nothing more to do).
    async fn attempt_stream(
        &self,
        url: &str,
        body: &Value,
        mode: StreamMode,
        start: Instant,
        tx: &ChunkTx,
        parse_error_label: &str,
    ) -> Result<(), UpstreamError> {
        let resp = self.post_sse(url, body).await?;
        match self.pump(resp, mode, start, url, tx, parse_error_label).await {
            Ok(()) | Err(PumpError::ConsumerGone) => Ok(()),
            Err(PumpError::Upstream(e)) => Err(e),
        }
    }

    async fn run_stream(self: Arc<Self>, m: Value, tx: ChunkTx) {
        let start = Instant::now();
        let model_id = model_id_of(&m);
        let plan = self.plan(&m);
        let use_responses_api = plan.use_responses_api;
        let url = plan.url.clone();
        let data = self.build_payload(&m, use_responses_api, true);
        let (request_data, _) = self.strip_unsupported_params_from_payload(data, &model_id, None);
        let standard = StreamMode::Standard { responses: use_responses_api };

        let error = match self.attempt_stream(&url, &request_data, standard, start, &tx, "Error parsing stream chunk:").await {
            Ok(()) => return,
            Err(e) if self.is_local() => {
                let _ = tx.send(Err(self.local_error(&e))).await;
                return;
            }
            Err(e) => e,
        };

        let missing_input = use_responses_api && is_missing_input_error(&error);
        let missing_messages = !use_responses_api && is_missing_messages_error(&error);
        if use_responses_api && (error.status == Some(400) || missing_input) {
            tracing::error!("[OpenAI][Responses][Stream] 400 payload summary: {}", summarize_responses_payload(&request_data));
        }

        let unsupported = extract_unsupported_params(&error);
        if !unsupported.is_empty() {
            self.record_unsupported_params(&model_id, &unsupported);
            let (cleaned, removed) = self.strip_unsupported_params_from_payload(request_data.clone(), &model_id, Some(&unsupported));
            if !removed.is_empty() {
                match self.attempt_stream(&url, &cleaned, standard, start, &tx, "Error parsing retry stream chunk:").await {
                    Ok(()) => return,
                    Err(re) => tracing::error!(
                        "Retry stream after stripping unsupported params failed: {}",
                        re.log_summary(&self.api_key)
                    ),
                }
            }
        }

        let responses_only = is_responses_only_model(&model_id);
        if use_responses_api && (error.status == Some(400) || missing_input) && !plan.forced_responses && !responses_only {
            let chat_url = self.resolve_chat_endpoint();
            let chat_payload = build_chat_payload(&m, true, self.has_custom_endpoint);
            let (chat_cleaned, _) = self.strip_unsupported_params_from_payload(chat_payload, &model_id, None);
            let mode = StreamMode::Standard { responses: false };
            match self.attempt_stream(&chat_url, &chat_cleaned, mode, start, &tx, "Error parsing chat fallback stream chunk:").await {
                Ok(()) => return,
                Err(fe) => tracing::error!(
                    "Chat stream fallback after responses API 400 failed: {}",
                    fe.log_summary(&self.api_key)
                ),
            }
        }
        if !use_responses_api && missing_messages {
            let responses_url = self.resolve_responses_endpoint();
            let responses_payload = build_responses_payload(&m, true);
            let (responses_cleaned, _) = self.strip_unsupported_params_from_payload(responses_payload, &model_id, None);
            let mode = StreamMode::MinimalResponses;
            let label = "Error parsing responses fallback stream chunk:";
            match self.attempt_stream(&responses_url, &responses_cleaned, mode, start, &tx, label).await {
                Ok(()) => return,
                Err(fe) => tracing::error!(
                    "Responses stream fallback after chat missing messages failed: {}",
                    fe.log_summary(&self.api_key)
                ),
            }
        }

        let latency = latency_ms(start);
        spawn_log_unique_provider_error(ProviderErrorLogContext {
            provider: "openai".into(),
            operation: "sendMessageStream".into(),
            model_id: Some(model_id.clone()),
            endpoint: Some(self.log_url(&url)),
            latency_ms: Some(latency),
            error: error.to_value(&self.api_key),
            extra: None,
        });
        tracing::error!(
            "Error during sendMessageStream to {} (Latency: {latency}ms): {}",
            self.log_url(&url),
            error.log_summary(&self.api_key)
        );
        let _ = tx.send(Err(anyhow::Error::new(self.wrap_stream_error(&error)))).await;
    }

    /// The flagging at the end of the TS `sendMessageStream` catch block.
    fn wrap_stream_error(&self, error: &UpstreamError) -> DetailedError {
        let error_message =
            self.redact(&if error.message.is_empty() { extract_api_error_message(error) } else { error.message.clone() });
        let is_empty_streaming = EMPTY_STREAMING.is_match(&error_message);
        let (wrapped_message, already_wrapped) = if error_message.starts_with("API stream call failed:") {
            (error_message.clone(), true)
        } else {
            (format!("API stream call failed: {error_message}"), false)
        };
        let mut d = DetailedError::new(wrapped_message.clone()).with("__providerUniqueLogged", true);
        let transient = is_transient_openai_error(error, Some(&wrapped_message));
        let auth = AUTH_ERROR.is_match(&wrapped_message);
        if already_wrapped {
            let empty = is_empty_streaming || EMPTY_STREAMING.is_match(&wrapped_message);
            if empty || transient {
                d = d.with("retryable", true).with("failureOrigin", "upstream_provider");
            }
            if auth {
                d = d
                    .with("retryable", false)
                    .with("status", 401)
                    .with("statusCode", 401)
                    .with("code", "invalid_api_key")
                    .with("failureOrigin", "provider_auth")
                    .with("providerSwitchWorthless", true)
                    .with("requestRetryWorthless", true);
            }
            if empty || transient {
                d = d.with("providerSwitchWorthless", true).with("requestRetryWorthless", true);
            }
            return d;
        }
        let gateway = GATEWAY_ERROR.is_match(&wrapped_message);
        if is_empty_streaming || transient || gateway {
            d = d.with("retryable", true).with("failureOrigin", "upstream_provider");
        }
        if auth {
            d = d
                .with("retryable", false)
                .with("failureOrigin", "provider_auth")
                .with("providerSwitchWorthless", true)
                .with("requestRetryWorthless", true);
        }
        if is_empty_streaming || transient {
            d = d.with("providerSwitchWorthless", true).with("requestRetryWorthless", true);
        }
        d
    }

    async fn create_passthrough_stream(&self, message: &IMessage) -> anyhow::Result<Option<ProviderStreamPassthrough>> {
        if let Some(e) = &self.init_error {
            anyhow::bail!("{e}");
        }
        if is_audio_model(&message.model.id) {
            return Ok(None);
        }
        let m = serde_json::to_value(message)?;
        let model_id = model_id_of(&m);
        let plan = self.plan(&m);
        let data = self.build_payload(&m, plan.use_responses_api, true);
        let (request_data, _) = self.strip_unsupported_params_from_payload(data, &model_id, None);
        match self.post_sse(&plan.url, &request_data).await {
            Ok(upstream) => Ok(Some(ProviderStreamPassthrough {
                upstream,
                mode: if plan.use_responses_api {
                    StreamPassthroughMode::OpenAiResponsesSse
                } else {
                    StreamPassthroughMode::OpenAiChatSse
                },
            })),
            Err(e) if self.is_local() => Err(self.local_error(&e)),
            Err(e) => Err(anyhow::Error::new(upstream_to_detailed(&e, &self.api_key))),
        }
    }
}

/// `axios.post(...)` with the default status validation (2xx), returning `response.data`.
pub(crate) async fn post_json_with(req: reqwest::RequestBuilder, url: &str, timeout_ms: Option<u64>) -> Result<Value, UpstreamError> {
    let timeout = timeout_ms.unwrap_or_else(http::get_upstream_timeout_ms);
    let resp = http::fetch_with_timeout(req, Some(timeout)).await.map_err(|e| map_reqwest_error(&e, timeout, url))?;
    let status = resp.status();
    let bytes = read_body_limited(resp, max_response_bytes(), timeout, url).await?;
    let data = parse_axios_data(&bytes);
    if !status.is_success() {
        return Err(http_status_error(status, Some(data), url, timeout));
    }
    Ok(data)
}

/// The axios error for a non-2xx response.
pub(crate) fn http_status_error(status: reqwest::StatusCode, data: Option<Value>, url: &str, timeout: u64) -> UpstreamError {
    let code = match status.as_u16() / 100 {
        4 => Some("ERR_BAD_REQUEST".to_string()),
        5 => Some("ERR_BAD_RESPONSE".to_string()),
        _ => None,
    };
    UpstreamError {
        message: format!("Request failed with status code {}", status.as_u16()),
        code,
        status: Some(status.as_u16()),
        status_text: status.canonical_reason().map(str::to_string),
        data,
        is_http: true,
        url: Some(url.into()),
        timeout_ms: Some(timeout),
    }
}

#[async_trait::async_trait]
impl AiProvider for OpenAI {
    async fn send_message(&self, message: &IMessage) -> anyhow::Result<ProviderResponse> {
        self.inner.send_message(message).await
    }

    fn supports_streaming(&self) -> bool {
        true
    }

    async fn send_message_stream(&self, message: &IMessage) -> anyhow::Result<ProviderChunkStream> {
        if let Some(e) = &self.inner.init_error {
            anyhow::bail!("{e}");
        }
        let m = serde_json::to_value(message)?;
        let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAPACITY);
        tokio::spawn(self.inner.clone().run_stream(m, tx));
        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }

    fn supports_passthrough(&self) -> bool {
        true
    }

    async fn create_passthrough_stream(&self, message: &IMessage) -> anyhow::Result<Option<ProviderStreamPassthrough>> {
        self.inner.create_passthrough_stream(message).await
    }
}

#[cfg(test)]
pub(crate) mod test_mock;

#[cfg(test)]
mod parity_tests;

#[cfg(test)]
mod tests;
