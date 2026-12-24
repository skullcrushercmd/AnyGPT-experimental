//! Port of `apps/api/providers/gemini.ts`.
//!
//! `GeminiAI` talks to the Gemini REST API (`generativelanguage.googleapis.com/v1beta`)
//! directly, like the TS (which used `fetch`, not the SDK): `models` (catalog + token
//! limits), `models/{id}:generateContent` and `models/{id}:streamGenerateContent?alt=sse`.
//! It maps OpenAI-style `IMessage`s to Gemini `contents` / `systemInstruction` /
//! `generationConfig` (temperature, topP, maxOutputTokens clamped to the model's output
//! limit, responseModalities, audio responseMimeType + prebuilt voice) / `tools`
//! (functionDeclarations) / `toolConfig`, and maps responses back (text, `thought`
//! parts as reasoning, the first inline-data part as a `data:` URL for image/audio
//! output, function calls as OpenAI tool calls, finish reasons, usageMetadata,
//! prompt/candidate block outcomes). Errors keep the TS messages and metadata fields
//! (`status`, `statusCode`, `code`, `retryable`, `authFailure`, `providerSwitchWorthless`,
//! `requestRetryWorthless`, `clientMessage`, `__providerUniqueLogged`) as a
//! [`DetailedError`].
//!
//! `send_message_stream` performs everything up to the upstream response headers before
//! it returns (so request errors come back as `Err` right away, already wrapped exactly
//! like the TS generator's first `next()` would throw); errors while reading the body
//! are yielded as the stream's last item.
//!
//! Fixes:
//! - The API key is sent in the `x-goog-api-key` header instead of the `?key=` query
//!   string, so it no longer appears in URLs (proxy/access logs, reqwest error text).
//! - The catalog auth-failure cache was keyed by the first 12 characters of the key
//!   (`AIzaSy` + 6 chars), so two keys sharing that prefix poisoned each other; it is now
//!   keyed by a SHA-256 fingerprint of the full key. A non-numeric
//!   `GEMINI_CATALOG_AUTH_FAILURE_CACHE_MS` made the TS cache entry never expire
//!   (`Math.max(30000, NaN)`); it now falls back to the default.
//! - `sendMessage` fetched every `fileData.fileUri` in `message.parts` / message contents
//!   with no SSRF guard and no size cap, and the fetched data never reached the request
//!   (type-less parts map to `{text:''}` in `toGeminiContent`). The fetch is removed:
//!   same request body, no server-side requests to user-supplied URLs.
//! - Response bodies are read with a size cap (`PROVIDER_MAX_RESPONSE_BYTES`, 64 MiB) and
//!   an idle timeout between chunks (`UPSTREAM_TIMEOUT_MS`); the TS `response.json()` had
//!   neither. The SSE line buffer has the same cap. Error bodies are capped at 64 KiB.
//! - ListModels only read the first page (50 models), so models beyond it never got token
//!   limits or method checks; the catalog now asks for `pageSize=1000` and follows
//!   `nextPageToken` (up to 10 pages). Concurrent cold-cache requests for one key share a
//!   single ListModels call.
//! - In streaming, the remote-media pre-check error was re-wrapped by the generator's own
//!   catch, giving `Gemini API stream call failed: Gemini API stream call failed: ...` and
//!   dropping `requestRetryWorthless`/`clientMessage`. It is now classified like a Gemini
//!   "cannot fetch content" rejection (single prefix, `requestRetryWorthless: true`).
//! - Malformed input no longer throws `TypeError`s: a `null`/non-object content part maps
//!   to `{text:''}`, an `image_url` part without a string URL to `{text:''}`, and a
//!   non-array, non-string `content` fails with a normal provider error.
//!
//! Not ported: module-private helpers of the TS file that nothing calls
//! (`isLikelyFetchableRemoteMediaUrl`, `canGeminiFetchRemoteMediaUrl`,
//! `assertGeminiRemoteMediaAccessible`, `collectRemoteMediaUrls`,
//! `isLikelyUnsupportedRemoteMediaUrl`, `isGeminiProjectAuthFailureMessage`,
//! `isGeminiCatalogAuthFailureMessage`, `isUnsupportedRemoteMediaUrlError`,
//! `sanitizeGeminiContentParts`, `extractOutputFromParts`, the fetchability cache). They
//! had no observable behaviour.

pub(crate) mod upstream;

#[cfg(test)]
pub(crate) mod test_mock;
#[cfg(test)]
mod parity_tests;

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use anyhow::Result;
use dashmap::DashMap;
use futures::StreamExt;
use once_cell::sync::Lazy;
use parking_lot::{Mutex, RwLock};
use regex::Regex;
use serde_json::{json, Map, Value};

use crate::modules::error_classification::{anyhow_to_value, is_js_whitespace, js_trim, DetailedError};
use crate::modules::error_logger::{spawn_log_unique_provider_error, ProviderErrorLogContext};
use crate::modules::http::{get_upstream_timeout_ms, http_client};
use crate::modules::token_estimation::js_json_stringify;
use crate::providers::interfaces::{
    AiProvider, IMessage, ProviderChunkStream, ProviderResponse, ProviderStreamChunk, ProviderStreamPassthrough, ProviderUsage,
};
use crate::support::env;
use crate::support::js::{js_number, js_number_str, js_number_to_string, js_string, now_ms, truthy};

use upstream::{
    encode_uri_component, key_fingerprint, next_chunk, read_body_limited, read_error_text, redact_secret, send_with_header_timeout,
    status_text, BodyError, LineSplitter, SendError, MAX_RESPONSE_BYTES,
};

/// `GEMINI_API_BASE`
pub const GEMINI_API_BASE: &str = "https://generativelanguage.googleapis.com/v1beta";
const MODEL_CATALOG_TTL_MS: i64 = 5 * 60 * 1000;
const LIST_MODELS_MAX_PAGES: usize = 10;

const UNSUPPORTED_REMOTE_MEDIA_CLIENT_MESSAGE: &str =
    "Invalid request: one or more remote media URLs could not be fetched by Gemini. Use a publicly accessible URL or inline/base64 media content.";

/// `GEMINI_STREAM_IDLE_TIMEOUT_MS` (default 30s, `0` disables).
static GEMINI_STREAM_IDLE_TIMEOUT_MS: Lazy<u64> = Lazy::new(|| match env::raw("GEMINI_STREAM_IDLE_TIMEOUT_MS") {
    Some(raw) => {
        let v = js_number_str(&raw);
        if v.is_finite() && v >= 0.0 {
            v.floor() as u64
        } else {
            30_000
        }
    }
    None => 30_000,
});

/// `GEMINI_CATALOG_AUTH_FAILURE_CACHE_MS` (min 30s, default 5 min).
static GEMINI_CATALOG_AUTH_FAILURE_CACHE_MS: Lazy<i64> = Lazy::new(|| {
    let v = env::number("GEMINI_CATALOG_AUTH_FAILURE_CACHE_MS", 5.0 * 60_000.0);
    if v.is_nan() {
        5 * 60_000
    } else {
        v.clamp(30_000.0, 1.0e15) as i64
    }
});

// ---------------------------------------------------------------------------
// Static state
// ---------------------------------------------------------------------------

/// Token limits reported by ListModels or learned from error messages.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ModelTokenLimits {
    pub input_token_limit: Option<f64>,
    pub output_token_limit: Option<f64>,
}

#[derive(Debug, Clone)]
struct CatalogItem {
    id: String,
    supported_methods: HashSet<String>,
}

struct CatalogEntry {
    expires_at: i64,
    models: Arc<Vec<CatalogItem>>,
}

static MODEL_TOKEN_LIMITS: Lazy<RwLock<HashMap<String, ModelTokenLimits>>> = Lazy::new(|| RwLock::new(HashMap::new()));
static MODEL_CATALOG_CACHE: Lazy<Mutex<HashMap<String, CatalogEntry>>> = Lazy::new(|| Mutex::new(HashMap::new()));
static CATALOG_FETCH_LOCKS: Lazy<DashMap<String, Arc<tokio::sync::Mutex<()>>>> = Lazy::new(DashMap::new);
static CATALOG_AUTH_FAILURE_CACHE: Lazy<Mutex<HashMap<String, (i64, DetailedError)>>> = Lazy::new(|| Mutex::new(HashMap::new()));

const COPIED_ERROR_KEYS: [&str; 8] =
    ["status", "statusCode", "code", "retryable", "authFailure", "providerSwitchWorthless", "clientMessage", "requestRetryWorthless"];

// ---------------------------------------------------------------------------
// Regexes
// ---------------------------------------------------------------------------

static RE_INPUT_LIMIT: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)input token count exceeds the maximum number of tokens allowed\s+([0-9]+)").unwrap());
static RE_OUTPUT_LIMIT: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)output token count exceeds the maximum number of tokens allowed\s+([0-9]+)").unwrap());
static RE_MAX_OUTPUT: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)max\s*output\s*tokens[^0-9]*([0-9]+)").unwrap());
static RE_GENERIC_LIMIT: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)maximum number of tokens allowed\s+([0-9]+)").unwrap());
static RE_DATA_URL: Lazy<Regex> = Lazy::new(|| Regex::new(r"^data:([^;]+);base64,([^\n\r\u{2028}\u{2029}]+)$").unwrap());
static RE_UNSUPPORTED_MEDIA_CALL: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)cannot fetch content from the provided url|unsupported_remote_media_url").unwrap());
static RE_UNSUPPORTED_MEDIA_STREAM: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)cannot fetch content from the provided url").unwrap());
static RE_PROJECT_AUTH_CALL: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)generative language api has not been used in project|api\s+has\s+not\s+been\s+used\s+in\s+project|service disabled|api_disabled|accessnotconfigured").unwrap()
});
static RE_PROJECT_AUTH_STREAM: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)generative language api has not been used in project|it is disabled\. enable it by visiting|permission_denied").unwrap()
});
static RE_INVALID_KEY: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)api key not found|api key not valid|api_key_invalid").unwrap());
static RE_MODEL_UNAVAILABLE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)no longer available to new users|update your code to use a newer model|model[_\s]?not[_\s]?found").unwrap()
});
static RE_INVALID_STRUCTURE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)invalid response structure received from gemini api").unwrap());

// ---------------------------------------------------------------------------
// Small JSON helpers
// ---------------------------------------------------------------------------

/// `v?.a?.b` over objects.
pub(crate) fn gp<'a>(v: &'a Value, path: &[&str]) -> Option<&'a Value> {
    let mut cur = v;
    for seg in path {
        cur = cur.as_object()?.get(*seg)?;
    }
    Some(cur)
}

/// `result?.candidates?.[0]`
fn first_candidate(result: &Value) -> Option<&Value> {
    gp(result, &["candidates"])?.as_array()?.first()
}

/// `typeof x === 'string' ? x.trim() : ''`
pub(crate) fn trimmed_str(v: Option<&Value>) -> String {
    v.and_then(Value::as_str).map(|s| js_trim(s).to_string()).unwrap_or_default()
}

/// A JSON number from an f64, integral values as integers (JS has one number type).
pub(crate) fn num(n: f64) -> Value {
    if n.is_finite() && n.fract() == 0.0 && n.abs() < 9.0e15 {
        Value::from(n as i64)
    } else {
        serde_json::Number::from_f64(n).map(Value::Number).unwrap_or(Value::Null)
    }
}

pub(crate) fn detailed_error(message: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(DetailedError::new(message))
}

/// `copyGeminiErrorMetadata(target, source)`
fn copy_gemini_error_metadata(mut target: DetailedError, source: &Value) -> DetailedError {
    for key in COPIED_ERROR_KEYS {
        if let Some(v) = source.get(key) {
            target.fields.insert(key.to_string(), v.clone());
        }
    }
    target
}

pub(crate) fn set(e: &mut DetailedError, key: &str, value: impl Into<Value>) {
    e.fields.insert(key.to_string(), value.into());
}

// ---------------------------------------------------------------------------
// Catalog auth-failure cache
// ---------------------------------------------------------------------------

fn catalog_auth_failure_cache_key(api_key: &str, endpoint: &str) -> String {
    format!("{endpoint}::{}", key_fingerprint(api_key))
}

/// `String(error?.message || error?.response?.data?.error?.message || fallback)`
fn message_or_response_message(error: &Value, fallback: &str) -> String {
    let m = error.get("message");
    if truthy(m) {
        return m.map(js_string).unwrap_or_default();
    }
    match gp(error, &["response", "data", "error", "message"]).filter(|v| truthy(Some(v))) {
        Some(v) => js_string(v),
        None => fallback.to_string(),
    }
}

/// `error?.response?.status ?? error?.status`
fn response_status_or_status(error: &Value) -> Option<&Value> {
    gp(error, &["response", "status"]).filter(|v| !v.is_null()).or_else(|| error.get("status").filter(|v| !v.is_null()))
}

/// `isGeminiCatalogAuthFailure(error)`
fn is_gemini_catalog_auth_failure(error: &Value) -> bool {
    let status = response_status_or_status(error).map(js_number).unwrap_or(0.0);
    let message = message_or_response_message(error, "").to_lowercase();
    status == 401.0
        || status == 403.0
        || [
            "api key not found",
            "api_key_invalid",
            "generative language api has not been used",
            "service_disabled",
            "api key not valid",
            "permission denied",
            "forbidden",
        ]
        .iter()
        .any(|n| message.contains(n))
}

/// `getCachedGeminiCatalogAuthFailure(apiKey, endpoint)`
fn get_cached_gemini_catalog_auth_failure(api_key: &str, endpoint: &str) -> Option<DetailedError> {
    let key = catalog_auth_failure_cache_key(api_key, endpoint);
    let mut cache = CATALOG_AUTH_FAILURE_CACHE.lock();
    let (expires_at, err) = cache.get(&key)?;
    if *expires_at <= now_ms() {
        cache.remove(&key);
        return None;
    }
    Some(copy_gemini_error_metadata(DetailedError::new(err.message.clone()), &err.to_value()))
}

/// `cacheGeminiCatalogAuthFailure(apiKey, endpoint, error)`
fn cache_gemini_catalog_auth_failure(api_key: &str, endpoint: &str, error: &Value) {
    let key = catalog_auth_failure_cache_key(api_key, endpoint);
    let message = message_or_response_message(error, "Gemini ListModels failed");
    let mut wrapped = copy_gemini_error_metadata(DetailedError::new(message), error);
    let status = response_status_or_status(error)
        .cloned()
        .or_else(|| wrapped.fields.get("status").filter(|v| !v.is_null()).cloned())
        .map(|v| js_number(&v))
        .unwrap_or(403.0);
    set(&mut wrapped, "status", num(status));
    set(&mut wrapped, "statusCode", num(status));
    set(&mut wrapped, "code", "GEMINI_CATALOG_AUTH_DISABLED");
    set(&mut wrapped, "retryable", false);
    set(&mut wrapped, "authFailure", true);
    CATALOG_AUTH_FAILURE_CACHE.lock().insert(key, (now_ms() + *GEMINI_CATALOG_AUTH_FAILURE_CACHE_MS, wrapped));
}

// ---------------------------------------------------------------------------
// Pure request/response mapping (no network)
// ---------------------------------------------------------------------------

/// `normalizeModelIdStatic`: strips `google/` then `models/`.
pub fn normalize_model_id(model_id: &str) -> String {
    let mut s = model_id;
    if let Some(r) = s.strip_prefix("google/") {
        s = r;
    }
    if let Some(r) = s.strip_prefix("models/") {
        s = r;
    }
    s.to_string()
}

fn record_model_token_limits(model_id: &str, input: Option<f64>, output: Option<f64>) {
    let normalized = normalize_model_id(model_id);
    let mut map = MODEL_TOKEN_LIMITS.write();
    let mut next = map.get(&normalized).copied().unwrap_or_default();
    if let Some(i) = input.filter(|v| v.is_finite() && *v > 0.0) {
        next.input_token_limit = Some(i);
    }
    if let Some(o) = output.filter(|v| v.is_finite() && *v > 0.0) {
        next.output_token_limit = Some(o);
    }
    if next.input_token_limit.is_some() || next.output_token_limit.is_some() {
        map.insert(normalized, next);
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum LimitKind {
    Input,
    Output,
}

fn extract_token_limit_from_message(message: &str) -> Option<(LimitKind, f64)> {
    let parse = |re: &Regex| re.captures(message).and_then(|c| c.get(1)).map(|m| js_number_str(m.as_str()));
    if let Some(l) = parse(&RE_INPUT_LIMIT).filter(|l| l.is_finite()) {
        return Some((LimitKind::Input, l));
    }
    if let Some(l) = parse(&RE_OUTPUT_LIMIT).filter(|l| l.is_finite()) {
        return Some((LimitKind::Output, l));
    }
    if let Some(l) = parse(&RE_MAX_OUTPUT).filter(|l| l.is_finite()) {
        return Some((LimitKind::Output, l));
    }
    if let Some(l) = parse(&RE_GENERIC_LIMIT) {
        if !l.is_finite() {
            return None;
        }
        let lowered = message.to_lowercase();
        if lowered.contains("input") {
            return Some((LimitKind::Input, l));
        }
        if lowered.contains("output") {
            return Some((LimitKind::Output, l));
        }
    }
    None
}

/// `extractGeminiErrorMessage`: the `error.message` of a JSON body embedded in the text.
fn extract_gemini_error_message(error_message: &str) -> String {
    if let (Some(start), Some(end)) = (error_message.find('{'), error_message.rfind('}')) {
        if end > start {
            if let Ok(parsed) = serde_json::from_str::<Value>(&error_message[start..=end]) {
                if let Some(m) = gp(&parsed, &["error", "message"]).and_then(Value::as_str) {
                    if !js_trim(m).is_empty() {
                        return m.to_string();
                    }
                }
            }
        }
    }
    error_message.to_string()
}

/// `contentToText(content)`
fn content_to_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| {
                let obj = part.as_object()?;
                match obj.get("type").and_then(Value::as_str) {
                    Some("text") | Some("input_text") => match obj.get("text") {
                        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
                        Some(v @ Value::Array(_)) => Some(js_string(v)).filter(|s| !s.is_empty()),
                        _ => None,
                    },
                    _ => None,
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Null => String::new(),
        other => js_string(other),
    }
}

/// `toGeminiContent(content)`
fn to_gemini_content(content: &Value) -> Result<Vec<Value>> {
    let parts = match content {
        Value::String(s) => return Ok(vec![json!({ "text": s })]),
        Value::Array(parts) => parts,
        _ => return Err(detailed_error("content.map is not a function")),
    };
    Ok(parts
        .iter()
        .map(|part| {
            let Some(obj) = part.as_object() else { return json!({ "text": "" }) };
            match obj.get("type").and_then(Value::as_str) {
                Some("text") | Some("input_text") => {
                    let mut m = Map::new();
                    if let Some(t) = obj.get("text").filter(|t| !t.is_null()) {
                        m.insert("text".into(), t.clone());
                    }
                    Value::Object(m)
                }
                Some("image_url") => {
                    let Some(url) = gp(part, &["image_url", "url"]).and_then(Value::as_str) else {
                        return json!({ "text": "" });
                    };
                    if url.starts_with("data:") {
                        let caps = RE_DATA_URL.captures(url);
                        let mime = caps.as_ref().and_then(|c| c.get(1)).map(|m| m.as_str()).unwrap_or("image/jpeg");
                        let data = caps.as_ref().and_then(|c| c.get(2)).map(|m| m.as_str()).unwrap_or("");
                        return json!({ "inlineData": { "data": data, "mimeType": mime } });
                    }
                    json!({ "fileData": { "fileUri": url, "mimeType": "image/jpeg" } })
                }
                Some("input_audio") => {
                    let format = gp(part, &["input_audio", "format"]).filter(|v| !v.is_null()).map(|v| match v {
                        Value::String(s) => s.clone(),
                        other => js_string(other),
                    });
                    let Some(format) = format else { return json!({ "text": "" }) };
                    let mime = if format.starts_with("audio/") { format } else { format!("audio/{format}") };
                    let mut inline = Map::new();
                    if let Some(d) = gp(part, &["input_audio", "data"]).filter(|d| !d.is_null()) {
                        inline.insert("data".into(), d.clone());
                    }
                    inline.insert("mimeType".into(), Value::String(mime));
                    json!({ "inlineData": inline })
                }
                _ => json!({ "text": "" }),
            }
        })
        .collect())
}

/// `true` when a content array holds an `image_url`/`file_url` part with an http(s) URL
/// (`sanitizeUnsupportedRemoteMediaContent(...).changed`).
fn content_has_remote_media(content: &Value) -> bool {
    let Value::Array(parts) = content else { return false };
    parts.iter().any(|part| {
        let candidate = gp(part, &["image_url", "url"])
            .and_then(Value::as_str)
            .or_else(|| gp(part, &["file_url", "url"]).and_then(Value::as_str));
        match candidate.map(url::Url::parse) {
            Some(Ok(u)) => u.scheme() == "http" || u.scheme() == "https",
            _ => false,
        }
    })
}

/// `hasUnsupportedRemoteMediaUrl(message)` / `stripUnsupportedRemoteMediaParts(...).changed`
fn has_unsupported_remote_media_url(message: &IMessage) -> bool {
    content_has_remote_media(&message.content)
        || message.messages.as_ref().map(|ms| ms.iter().any(|m| content_has_remote_media(&m.content))).unwrap_or(false)
}

fn build_unsupported_remote_media_error(stream: bool) -> DetailedError {
    let msg = if stream {
        "Gemini API stream call failed: gemini:invalid_argument:unsupported_remote_media_url"
    } else {
        "Gemini API call failed: gemini:invalid_argument:unsupported_remote_media_url"
    };
    DetailedError::new(msg)
        .with("__providerUniqueLogged", true)
        .with("status", 400)
        .with("code", "GEMINI_UNSUPPORTED_REMOTE_MEDIA_URL")
        .with("retryable", false)
        .with("providerSwitchWorthless", true)
        .with("requestRetryWorthless", true)
        .with("clientMessage", UNSUPPORTED_REMOTE_MEDIA_CLIENT_MESSAGE)
}

/// `buildGenerationConfig(message)`
fn build_generation_config(message: &IMessage) -> Value {
    let limits = GeminiAI::get_model_token_limits(&message.model.id);
    let output_limit = limits.and_then(|l| l.output_token_limit);
    let default_max = output_limit.filter(|l| *l > 0.0).unwrap_or(8192.0);
    let mut max_output = message.max_output_tokens.or(message.max_tokens).unwrap_or(default_max);
    if let Some(limit) = output_limit.filter(|l| *l > 0.0) {
        if max_output > limit {
            tracing::warn!(
                "Gemini maxOutputTokens clamped from {} to {} for model {}.",
                js_number_to_string(max_output),
                js_number_to_string(limit),
                if message.model.id.is_empty() { "unknown" } else { &message.model.id }
            );
            max_output = limit;
        }
    }
    let mut config = Map::new();
    config.insert("temperature".into(), num(message.temperature.unwrap_or(1.0)));
    config.insert("topP".into(), num(message.top_p.unwrap_or(0.95)));
    config.insert("maxOutputTokens".into(), num(max_output));

    if let Some(modalities) = message.modalities.as_ref().filter(|m| !m.is_empty()) {
        config.insert(
            "responseModalities".into(),
            Value::Array(modalities.iter().map(|m| Value::String(js_trim(m).to_lowercase().to_uppercase())).collect()),
        );
    }

    if let Some(audio) = message.audio.as_ref().filter(|a| a.is_object() || a.is_array()) {
        let format = trimmed_str(audio.get("format")).to_lowercase();
        if !format.is_empty() {
            let mime = if format.contains('/') { format } else { format!("audio/{format}") };
            config.insert("responseMimeType".into(), Value::String(mime));
        }
        let voice = trimmed_str(audio.get("voice"));
        if !voice.is_empty() {
            config.insert("speechConfig".into(), json!({ "voiceConfig": { "prebuiltVoiceConfig": { "voiceName": voice } } }));
        }
    }
    Value::Object(config)
}

/// `normalizeGeminiTools(message)`
fn normalize_gemini_tools(message: &IMessage) -> Option<Value> {
    let tools = message.tools.as_ref()?;
    let decls: Vec<Value> = tools
        .iter()
        .filter_map(|tool| {
            if !(tool.is_object() || tool.is_array()) {
                return None;
            }
            let payload = match tool.get("function") {
                Some(f) if f.is_object() || f.is_array() => f,
                _ => tool,
            };
            let name = trimmed_str(payload.get("name"));
            if name.is_empty() {
                return None;
            }
            let mut d = Map::new();
            d.insert("name".into(), Value::String(name));
            let desc = trimmed_str(payload.get("description"));
            if !desc.is_empty() {
                d.insert("description".into(), Value::String(desc));
            }
            if let Some(p) = payload.get("parameters").filter(|p| p.is_object() || p.is_array()) {
                d.insert("parameters".into(), p.clone());
            }
            Some(Value::Object(d))
        })
        .collect();
    if decls.is_empty() {
        return None;
    }
    Some(json!([{ "functionDeclarations": decls }]))
}

/// `normalizeGeminiToolConfig(message)`
fn normalize_gemini_tool_config(message: &IMessage) -> Option<Value> {
    let tc = message.tool_choice.as_ref()?;
    match tc {
        Value::String(s) if s == "none" => return Some(json!({ "functionCallingConfig": { "mode": "NONE" } })),
        Value::String(s) if s == "required" => return Some(json!({ "functionCallingConfig": { "mode": "ANY" } })),
        Value::Object(_) | Value::Array(_) => {
            let name = trimmed_str(gp(tc, &["function", "name"]));
            if !name.is_empty() {
                return Some(json!({ "functionCallingConfig": { "mode": "ANY", "allowedFunctionNames": [name] } }));
            }
        }
        _ => {}
    }
    if tc.as_str() == Some("auto") {
        return Some(json!({ "functionCallingConfig": { "mode": "AUTO" } }));
    }
    None
}

/// `extractGeminiToolCalls(result)`
fn extract_gemini_tool_calls(result: &Value) -> Option<Vec<Value>> {
    let mut collected = Vec::new();
    let mut push = |call: &Value| {
        let name = trimmed_str(call.get("name"));
        if name.is_empty() {
            return;
        }
        let args = match call.get("args") {
            Some(a) if a.is_object() || a.is_array() => a.clone(),
            _ => json!({}),
        };
        let mut tc = Map::new();
        let id = trimmed_str(call.get("id"));
        if !id.is_empty() {
            tc.insert("id".into(), Value::String(id));
        }
        tc.insert("type".into(), Value::String("function".into()));
        tc.insert("function".into(), json!({ "name": name, "arguments": js_json_stringify(&args) }));
        collected.push(Value::Object(tc));
    };
    if let Some(Value::Array(calls)) = result.get("functionCalls") {
        calls.iter().for_each(&mut push);
    }
    if let Some(Value::Array(parts)) = candidate_parts(result) {
        for part in parts {
            if let Some(fc) = part.get("functionCall").filter(|f| f.is_object() || f.is_array()) {
                push(fc);
            }
        }
    }
    if collected.is_empty() {
        None
    } else {
        Some(collected)
    }
}

/// `extractOutputAndReasoningFromParts(parts)`
fn extract_output_and_reasoning_from_parts(parts: Option<&Value>) -> (String, String) {
    let Some(Value::Array(parts)) = parts else { return (String::new(), String::new()) };
    if let Some(inline) = parts.iter().find_map(|p| gp(p, &["inlineData"]).filter(|i| truthy(i.get("data")))) {
        let mime = inline.get("mimeType").and_then(Value::as_str).unwrap_or("application/octet-stream");
        let data = inline.get("data").map(js_string).unwrap_or_default();
        return (format!("data:{mime};base64,{data}"), String::new());
    }
    let mut content = String::new();
    let mut reasoning = String::new();
    for part in parts {
        let Some(text) = part.get("text").and_then(Value::as_str).filter(|t| !t.is_empty()) else { continue };
        if part.get("thought") == Some(&Value::Bool(true)) {
            reasoning.push_str(text);
        } else {
            content.push_str(text);
        }
    }
    (content, reasoning)
}

fn candidate_parts(result: &Value) -> Option<&Value> {
    first_candidate(result).and_then(|c| gp(c, &["content", "parts"]))
}

/// `humanizeGeminiEnum(value)`: trim, lowercase, `_` -> space, collapse whitespace.
fn humanize_gemini_enum(value: &str) -> String {
    let lowered = js_trim(value).to_lowercase().replace('_', " ");
    let mut out = String::with_capacity(lowered.len());
    let mut in_ws = false;
    for c in lowered.chars() {
        if is_js_whitespace(c) {
            if !in_ws {
                out.push(' ');
            }
            in_ws = true;
        } else {
            in_ws = false;
            out.push(c);
        }
    }
    out
}

const FILTERED_FINISH_REASONS: [&str; 9] = [
    "SAFETY",
    "RECITATION",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "LANGUAGE",
    "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT",
    "IMAGE_RECITATION",
];

/// `normalizeGeminiFinishReason(value)`: `length` / `content_filter` / `stop`.
pub fn normalize_gemini_finish_reason(value: Option<&Value>) -> Option<String> {
    let normalized = trimmed_str(value).to_uppercase();
    if normalized.is_empty() {
        return None;
    }
    if normalized == "MAX_TOKENS" {
        return Some("length".into());
    }
    if FILTERED_FINISH_REASONS.contains(&normalized.as_str()) {
        return Some("content_filter".into());
    }
    Some("stop".into())
}

fn is_gemini_filtered_finish_reason(value: &str) -> bool {
    FILTERED_FINISH_REASONS.contains(&js_trim(value).to_uppercase().as_str())
}

#[derive(Debug, Clone)]
struct NoContentOutcome {
    response: String,
    finish_reason: Option<String>,
}

/// `buildGeminiNoContentOutcome(result)`
fn build_gemini_no_content_outcome(result: &Value) -> Option<NoContentOutcome> {
    let block_reason = trimmed_str(gp(result, &["promptFeedback", "blockReason"]));
    let block_message = trimmed_str(gp(result, &["promptFeedback", "blockReasonMessage"]));
    if !block_reason.is_empty() {
        let response = if block_message.is_empty() {
            format!("Gemini blocked the prompt due to {}.", humanize_gemini_enum(&block_reason))
        } else {
            block_message
        };
        return Some(NoContentOutcome { response, finish_reason: Some("content_filter".into()) });
    }
    let candidate = first_candidate(result);
    let raw_finish = trimmed_str(candidate.and_then(|c| c.get("finishReason")));
    let finish_message = trimmed_str(candidate.and_then(|c| c.get("finishMessage")));
    if raw_finish.is_empty() {
        return None;
    }
    if is_gemini_filtered_finish_reason(&raw_finish) {
        let response = if finish_message.is_empty() {
            format!("Gemini blocked the response due to {}.", humanize_gemini_enum(&raw_finish))
        } else {
            finish_message
        };
        return Some(NoContentOutcome { response, finish_reason: Some("content_filter".into()) });
    }
    if !finish_message.is_empty() {
        return Some(NoContentOutcome {
            response: finish_message,
            finish_reason: normalize_gemini_finish_reason(Some(&Value::String(raw_finish))),
        });
    }
    if raw_finish.to_uppercase() == "MAX_TOKENS" {
        return Some(NoContentOutcome {
            response: "Gemini reached the maximum output token limit before returning text.".into(),
            finish_reason: Some("length".into()),
        });
    }
    None
}

/// `buildGeminiNoContentError(result)`
fn build_gemini_no_content_error(result: &Value) -> DetailedError {
    let block_reason = trimmed_str(gp(result, &["promptFeedback", "blockReason"]));
    let candidate = first_candidate(result);
    let raw_finish = trimmed_str(candidate.and_then(|c| c.get("finishReason")));
    let finish_message = trimmed_str(candidate.and_then(|c| c.get("finishMessage")));
    let mut details = Vec::new();
    if !block_reason.is_empty() {
        details.push(format!("prompt blockReason={block_reason}"));
    }
    if !raw_finish.is_empty() {
        details.push(format!("finishReason={raw_finish}"));
    }
    if !finish_message.is_empty() {
        details.push(format!("finishMessage={finish_message}"));
    }
    let msg = if details.is_empty() {
        "Gemini returned no text, reasoning, or tool calls.".to_string()
    } else {
        format!("Gemini returned no text, reasoning, or tool calls ({}).", details.join(", "))
    };
    DetailedError::new(msg)
        .with("code", if raw_finish.is_empty() { "GEMINI_INVALID_RESPONSE_STRUCTURE" } else { "GEMINI_EMPTY_CANDIDATE" })
        .with("retryable", true)
        .with("providerSwitchWorthless", false)
        .with("requestRetryWorthless", false)
}

/// `extractUsage(usageMetadata)` as a `ProviderUsage`.
fn extract_usage(result: &Value) -> ProviderUsage {
    let n = |k: &str| gp(result, &["usageMetadata", k]).and_then(Value::as_f64);
    ProviderUsage { prompt_tokens: n("promptTokenCount"), completion_tokens: n("candidatesTokenCount"), total_tokens: n("totalTokenCount") }
}

/// `buildContentsFromMessages(message)` -> (contents, systemText)
fn build_contents_from_messages(message: &IMessage) -> Result<(Vec<Value>, String)> {
    let mut contents = Vec::new();
    let mut system_texts = Vec::new();
    let mut handle = |role: &str, content: &Value| -> Result<()> {
        let role_raw = role.to_lowercase();
        if role_raw == "system" || role_raw == "developer" {
            let text = content_to_text(content);
            if !text.is_empty() {
                system_texts.push(text);
            }
            return Ok(());
        }
        let gemini_role = if role_raw == "assistant" || role_raw == "model" { "model" } else { "user" };
        contents.push(json!({ "role": gemini_role, "parts": to_gemini_content(content)? }));
        Ok(())
    };
    match message.messages.as_ref().filter(|m| !m.is_empty()) {
        Some(ms) => {
            for m in ms {
                handle(&m.role, &m.content)?;
            }
        }
        None => {
            let role = message.role.as_deref().filter(|r| !r.is_empty()).unwrap_or("user");
            handle(role, &message.content)?;
        }
    }
    if contents.is_empty() {
        contents.push(json!({ "role": "user", "parts": to_gemini_content(&message.content)? }));
    }
    Ok((contents, system_texts.join("\n\n")))
}

/// `buildRequestBody(message)`
fn build_request_body(message: &IMessage) -> Result<Value> {
    let (contents, system_from_messages) = build_contents_from_messages(message)?;
    let mut body = Map::new();
    body.insert("contents".into(), Value::Array(contents));
    body.insert("generationConfig".into(), build_generation_config(message));

    let system_text = match &message.system {
        Some(Value::Array(items)) => {
            items.iter().filter_map(Value::as_str).filter(|s| !js_trim(s).is_empty()).collect::<Vec<_>>().join("\n")
        }
        Some(Value::String(s)) => s.clone(),
        _ => String::new(),
    };
    let instructions = message.instructions.as_deref().map(js_trim).unwrap_or("").to_string();
    let instruction_text =
        [system_from_messages, system_text, instructions].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join("\n\n");
    if !instruction_text.is_empty() {
        body.insert("systemInstruction".into(), json!({ "parts": [{ "text": instruction_text }] }));
    }
    if let Some(tools) = normalize_gemini_tools(message) {
        body.insert("tools".into(), tools);
        if let Some(tc) = normalize_gemini_tool_config(message) {
            body.insert("toolConfig".into(), tc);
        }
    }
    Ok(Value::Object(body))
}

// ---------------------------------------------------------------------------
// Error wrapping (the TS catch blocks)
// ---------------------------------------------------------------------------

fn error_message_of(v: &Value) -> String {
    let m = v.get("message");
    if truthy(m) {
        m.map(js_string).unwrap_or_default()
    } else {
        "Unknown Gemini API error".to_string()
    }
}

fn log_provider_error(base: &str, operation: &str, model_id: &str, latency: f64, error: &Value) {
    spawn_log_unique_provider_error(ProviderErrorLogContext {
        provider: "gemini".into(),
        operation: operation.into(),
        model_id: Some(model_id.to_string()),
        endpoint: Some(base.to_string()),
        latency_ms: Some(latency),
        error: error.clone(),
        extra: None,
    });
}

/// `Number(w.status ?? w.statusCode ?? fallback)`
fn status_or(w: &DetailedError, fallback: f64) -> f64 {
    w.fields
        .get("status")
        .filter(|x| !x.is_null())
        .or_else(|| w.fields.get("statusCode").filter(|x| !x.is_null()))
        .map(js_number)
        .unwrap_or(fallback)
}

/// The `sendMessage` catch block.
fn wrap_call_error(base: &str, model_id: &str, err: anyhow::Error, start: i64) -> anyhow::Error {
    let latency = (now_ms() - start) as f64;
    let ev = anyhow_to_value(&err);
    log_provider_error(base, "sendMessage", model_id, latency, &ev);
    let error_message = error_message_of(&ev);
    tracing::error!("Error during sendMessage with Gemini model {model_id} (Latency: {latency}ms): {error_message}");
    GeminiAI::update_model_token_limits_from_error(model_id, &error_message);
    if ev.get("code").and_then(Value::as_str) == Some("GEMINI_UNSUPPORTED_REMOTE_MEDIA_URL") || RE_UNSUPPORTED_MEDIA_CALL.is_match(&error_message) {
        return anyhow::Error::new(build_unsupported_remote_media_error(false));
    }
    let is_project_auth = RE_PROJECT_AUTH_CALL.is_match(&error_message);
    let is_invalid_key = RE_INVALID_KEY.is_match(&error_message);
    let is_model_unavailable = RE_MODEL_UNAVAILABLE.is_match(&error_message);
    let mut w = copy_gemini_error_metadata(DetailedError::new(format!("Gemini API call failed: {error_message}")), &ev);
    set(&mut w, "__providerUniqueLogged", true);
    if is_project_auth {
        set(&mut w, "status", 403);
        set(&mut w, "statusCode", 403);
        set(&mut w, "code", "GEMINI_API_DISABLED");
        set(&mut w, "retryable", false);
        set(&mut w, "authFailure", true);
    } else if is_invalid_key {
        let s = num(status_or(&w, 400.0));
        set(&mut w, "status", s.clone());
        set(&mut w, "statusCode", s);
        set(&mut w, "code", "GEMINI_INVALID_API_KEY");
        set(&mut w, "retryable", false);
        set(&mut w, "authFailure", true);
    } else if is_model_unavailable {
        let s = num(status_or(&w, 404.0));
        set(&mut w, "status", s.clone());
        set(&mut w, "statusCode", s);
        set(&mut w, "code", "model_not_found");
        set(&mut w, "retryable", false);
    } else if RE_INVALID_STRUCTURE.is_match(&error_message) && !w.fields.contains_key("code") {
        set(&mut w, "code", "GEMINI_INVALID_RESPONSE_STRUCTURE");
        set(&mut w, "retryable", false);
    }
    anyhow::Error::new(w)
}

/// The `sendMessageStream` catch block.
fn wrap_stream_error(base: &str, model_id: &str, err: anyhow::Error, start: i64) -> anyhow::Error {
    let latency = (now_ms() - start) as f64;
    let ev = anyhow_to_value(&err);
    log_provider_error(base, "sendMessageStream", model_id, latency, &ev);
    let error_message = error_message_of(&ev);
    tracing::error!("Error during sendMessageStream with Gemini model {model_id} (Latency: {latency}ms): {error_message}");
    GeminiAI::update_model_token_limits_from_error(model_id, &error_message);
    // Fix: the pre-check error carries the code; treat it like Gemini's own rejection.
    let is_unsupported = RE_UNSUPPORTED_MEDIA_STREAM.is_match(&error_message)
        || ev.get("code").and_then(Value::as_str) == Some("GEMINI_UNSUPPORTED_REMOTE_MEDIA_URL");
    let is_project_auth = RE_PROJECT_AUTH_STREAM.is_match(&error_message);
    let is_invalid_key = RE_INVALID_KEY.is_match(&error_message);
    let is_model_unavailable = RE_MODEL_UNAVAILABLE.is_match(&error_message);
    let normalized = if is_unsupported {
        "gemini:invalid_argument:unsupported_remote_media_url".to_string()
    } else if is_project_auth {
        "gemini:auth_failure:project_api_disabled_or_unavailable".to_string()
    } else if is_invalid_key {
        "gemini:auth_failure:invalid_api_key".to_string()
    } else if is_model_unavailable {
        "gemini:model_not_found".to_string()
    } else {
        error_message.clone()
    };
    let mut w = copy_gemini_error_metadata(DetailedError::new(format!("Gemini API stream call failed: {normalized}")), &ev);
    set(&mut w, "__providerUniqueLogged", true);
    let status = if is_unsupported {
        400.0
    } else if is_project_auth || is_invalid_key {
        status_or(&w, if is_project_auth { 403.0 } else { 400.0 })
    } else {
        status_or(&w, if is_model_unavailable { 404.0 } else { 400.0 })
    };
    set(&mut w, "status", num(status));
    set(&mut w, "statusCode", num(status));
    if is_unsupported {
        set(&mut w, "code", "GEMINI_UNSUPPORTED_REMOTE_MEDIA_URL");
        set(&mut w, "retryable", false);
    } else if is_project_auth {
        set(&mut w, "code", "GEMINI_PROJECT_AUTH_FAILURE");
        set(&mut w, "retryable", false);
    } else if is_invalid_key {
        set(&mut w, "code", "GEMINI_INVALID_API_KEY");
        set(&mut w, "retryable", false);
    } else if is_model_unavailable {
        set(&mut w, "code", "model_not_found");
        set(&mut w, "retryable", false);
    } else {
        if !w.fields.contains_key("code") {
            set(&mut w, "code", "GEMINI_API_ERROR");
        }
        if !w.fields.contains_key("retryable") {
            set(&mut w, "retryable", false);
        }
    }
    set(&mut w, "authFailure", is_project_auth || is_invalid_key);
    set(&mut w, "providerSwitchWorthless", false);
    set(&mut w, "requestRetryWorthless", is_unsupported);
    if is_unsupported {
        set(&mut w, "clientMessage", UNSUPPORTED_REMOTE_MEDIA_CLIENT_MESSAGE);
    }
    anyhow::Error::new(w)
}

pub(crate) fn send_error_to_anyhow(e: SendError) -> anyhow::Error {
    match e {
        SendError::Timeout(ms) => detailed_error(format!("Request timed out after {ms}ms")),
        SendError::Transport(m) => detailed_error(m),
    }
}

pub(crate) fn body_error_to_anyhow(e: BodyError) -> anyhow::Error {
    detailed_error(e.to_string())
}

fn parse_json_body(bytes: &[u8]) -> Result<Value> {
    serde_json::from_slice(bytes).map_err(|e| detailed_error(format!("Invalid JSON response from Gemini: {e}")))
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

/// `GeminiAI` provider client.
#[derive(Clone)]
pub struct GeminiAI {
    api_key: String,
    base_url: String,
    stream_idle_timeout_ms: u64,
}

impl std::fmt::Debug for GeminiAI {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeminiAI").field("base_url", &self.base_url).finish_non_exhaustive()
    }
}

enum StreamStart {
    /// `streamGenerateContent` is not supported: one chunk from `generateContent`.
    Single(ProviderStreamChunk),
    Live(reqwest::Response),
}

impl GeminiAI {
    /// `new GeminiAI(apiKey)`
    pub fn new(api_key: &str) -> Result<Self> {
        Self::with_base_url(api_key, GEMINI_API_BASE)
    }

    /// Same as [`GeminiAI::new`] against another API base (tests, proxies).
    pub fn with_base_url(api_key: &str, base_url: &str) -> Result<Self> {
        if api_key.is_empty() {
            anyhow::bail!("Gemini API key is required");
        }
        Ok(Self {
            api_key: api_key.to_string(),
            base_url: base_url.trim_end_matches('/').to_string(),
            stream_idle_timeout_ms: *GEMINI_STREAM_IDLE_TIMEOUT_MS,
        })
    }

    /// Override `GEMINI_STREAM_IDLE_TIMEOUT_MS` for this client (`0` disables).
    pub fn with_stream_idle_timeout_ms(mut self, ms: u64) -> Self {
        self.stream_idle_timeout_ms = ms;
        self
    }

    /// `GeminiAI.getModelTokenLimits(modelId)`
    pub fn get_model_token_limits(model_id: &str) -> Option<ModelTokenLimits> {
        MODEL_TOKEN_LIMITS.read().get(&normalize_model_id(model_id)).copied()
    }

    /// `GeminiAI.updateModelTokenLimitsFromError(modelId, errorMessage)`
    pub fn update_model_token_limits_from_error(model_id: &str, error_message: &str) {
        let api_message = extract_gemini_error_message(error_message);
        match extract_token_limit_from_message(&api_message) {
            Some((LimitKind::Input, l)) => record_model_token_limits(model_id, Some(l), None),
            Some((LimitKind::Output, l)) => record_model_token_limits(model_id, None, Some(l)),
            None => {}
        }
    }

    fn redact(&self, text: &str) -> String {
        redact_secret(text, &self.api_key)
    }

    fn catalog_cache_key(&self) -> String {
        key_fingerprint(&format!("{}\n{}", self.base_url, self.api_key))
    }

    fn cached_auth_failure(&self) -> Option<anyhow::Error> {
        let mut cached = get_cached_gemini_catalog_auth_failure(&self.api_key, &self.base_url)?;
        set(&mut cached, "retryable", false);
        set(&mut cached, "providerSwitchWorthless", true);
        Some(anyhow::Error::new(cached))
    }

    /// `getModelCatalog()`
    async fn get_model_catalog(&self) -> Result<Arc<Vec<CatalogItem>>> {
        let cache_key = self.catalog_cache_key();
        if let Some(models) = self.cached_catalog(&cache_key) {
            return Ok(models);
        }
        if let Some(e) = self.cached_auth_failure() {
            return Err(e);
        }
        // Single-flight: concurrent cold-cache callers wait for one ListModels call.
        let lock = CATALOG_FETCH_LOCKS.entry(cache_key.clone()).or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))).clone();
        let _guard = lock.lock().await;
        if let Some(models) = self.cached_catalog(&cache_key) {
            return Ok(models);
        }
        if let Some(e) = self.cached_auth_failure() {
            return Err(e);
        }
        let now = now_ms();
        match self.fetch_catalog().await {
            Ok(models) => {
                let models = Arc::new(models);
                MODEL_CATALOG_CACHE.lock().insert(cache_key, CatalogEntry { expires_at: now + MODEL_CATALOG_TTL_MS, models: models.clone() });
                Ok(models)
            }
            Err(err) => {
                let ev = anyhow_to_value(&err);
                if is_gemini_catalog_auth_failure(&ev) {
                    cache_gemini_catalog_auth_failure(&self.api_key, &self.base_url, &ev);
                    if let Some(cached) = get_cached_gemini_catalog_auth_failure(&self.api_key, &self.base_url) {
                        return Err(anyhow::Error::new(cached));
                    }
                }
                Err(err)
            }
        }
    }

    fn cached_catalog(&self, cache_key: &str) -> Option<Arc<Vec<CatalogItem>>> {
        let cache = MODEL_CATALOG_CACHE.lock();
        cache.get(cache_key).filter(|e| e.expires_at > now_ms()).map(|e| e.models.clone())
    }

    async fn fetch_catalog(&self) -> Result<Vec<CatalogItem>> {
        let timeout = get_upstream_timeout_ms();
        let mut models = Vec::new();
        let mut page_token: Option<String> = None;
        for _ in 0..LIST_MODELS_MAX_PAGES {
            let mut url = format!("{}/models?pageSize=1000", self.base_url);
            if let Some(t) = &page_token {
                url.push_str("&pageToken=");
                url.push_str(&encode_uri_component(t));
            }
            let req = http_client().get(&url).header("x-goog-api-key", &self.api_key);
            let resp = send_with_header_timeout(req, timeout).await.map_err(send_error_to_anyhow)?;
            if !resp.status().is_success() {
                return Err(anyhow::Error::new(self.list_models_error(resp, timeout).await));
            }
            let bytes = read_body_limited(resp, *MAX_RESPONSE_BYTES, timeout).await.map_err(body_error_to_anyhow)?;
            let payload = parse_json_body(&bytes)?;
            if let Some(Value::Array(raw)) = payload.get("models") {
                for model in raw {
                    let name = model.get("name").and_then(Value::as_str).unwrap_or("");
                    let id = name.strip_prefix("models/").unwrap_or(name).to_string();
                    let input = model.get("inputTokenLimit").and_then(Value::as_f64);
                    let output = model.get("outputTokenLimit").and_then(Value::as_f64);
                    let supported_methods = model
                        .get("supportedGenerationMethods")
                        .and_then(Value::as_array)
                        .map(|ms| ms.iter().filter_map(Value::as_str).filter(|m| !m.is_empty()).map(str::to_lowercase).collect())
                        .unwrap_or_default();
                    if input.is_some() || output.is_some() {
                        record_model_token_limits(&id, input, output);
                    }
                    if !id.is_empty() {
                        models.push(CatalogItem { id, supported_methods });
                    }
                }
            }
            page_token = payload.get("nextPageToken").and_then(Value::as_str).filter(|t| !t.is_empty()).map(str::to_string);
            if page_token.is_none() {
                break;
            }
        }
        Ok(models)
    }

    /// The non-OK branch of `getModelCatalog`.
    async fn list_models_error(&self, resp: reqwest::Response, timeout: u64) -> DetailedError {
        let status = resp.status();
        let code = status.as_u16();
        let reason = status_text(status);
        let text = self.redact(&read_error_text(resp, timeout).await);
        tracing::error!("Gemini ListModels raw error response: {text}");
        let mut e = DetailedError::new(format!("Gemini ListModels failed: [{code} {reason}] {text}")).with("status", code).with("statusCode", code);
        let lowered = format!("{code} {reason} {text}").to_lowercase();
        let is_auth_or_governance = matches!(code, 400 | 401 | 403);
        let is_invalid_key = ["api key not valid", "api_key_invalid", "invalid api key"].iter().any(|n| lowered.contains(n));
        let is_disabled = [
            "generative language api has not been used in project",
            "generative language api is disabled",
            "service_disabled",
            "accessnotconfigured",
            "forbidden",
            "permission denied",
            "permission_denied",
            "api has not been used in project",
            "enable it by visiting",
        ]
        .iter()
        .any(|n| lowered.contains(n));
        if is_auth_or_governance && (is_invalid_key || is_disabled) {
            set(&mut e, "retryable", false);
            set(&mut e, "providerSwitchWorthless", true);
            set(&mut e, "requestRetryWorthless", true);
            set(&mut e, "failureOrigin", "upstream_provider");
        }
        if code == 401 || code == 403 || (code == 400 && is_invalid_key) {
            set(&mut e, "retryable", false);
            set(&mut e, "requestRetryWorthless", true);
            set(&mut e, "providerSwitchWorthless", true);
            cache_gemini_catalog_auth_failure(&self.api_key, &self.base_url, &e.to_value());
        }
        e
    }

    /// `resolveModelIdForMethod(...)` -> (modelId, usesStreamMethod)
    async fn resolve_model_id_for_method(&self, requested: &str, stream: bool, allow_generate_fallback: bool) -> Result<(String, bool)> {
        let normalized = normalize_model_id(requested);
        let models = self.get_model_catalog().await?;
        let method = if stream { "streamGenerateContent" } else { "generateContent" };
        let Some(exact) = models.iter().find(|m| m.id == normalized) else { return Ok((normalized, stream)) };
        if exact.supported_methods.contains(&method.to_lowercase()) {
            return Ok((normalized, stream));
        }
        if allow_generate_fallback && stream && exact.supported_methods.contains("generatecontent") {
            return Ok((normalized, false));
        }
        let examples = models.iter().take(5).map(|m| m.id.as_str()).collect::<Vec<_>>().join(", ");
        Err(detailed_error(format!("Gemini model '{normalized}' does not support '{method}'. Available examples: {examples}")))
    }

    /// `requestGemini(modelId, endpointSuffix, body)` (headers bounded by `UPSTREAM_TIMEOUT_MS`).
    async fn request_gemini(&self, model_id: &str, endpoint_suffix: &str, body: &Value) -> Result<reqwest::Response> {
        let encoded = encode_uri_component(model_id);
        let name = if encoded.starts_with("models/") { encoded } else { format!("models/{encoded}") };
        let url = format!("{}/{name}:{endpoint_suffix}", self.base_url);
        let req = http_client()
            .post(&url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header("x-goog-api-key", &self.api_key)
            .body(js_json_stringify(body));
        send_with_header_timeout(req, get_upstream_timeout_ms()).await.map_err(send_error_to_anyhow)
    }

    /// `throwGeminiHttpError(response, context)`
    async fn gemini_http_error(&self, resp: reqwest::Response, context: &str) -> anyhow::Error {
        let status = resp.status();
        let text = read_error_text(resp, get_upstream_timeout_ms()).await;
        let details = if text.is_empty() { String::new() } else { format!(" {}", self.redact(&text)) };
        detailed_error(format!("Gemini API {context} failed: [{} {}]{details}", status.as_u16(), status_text(status)))
    }

    async fn read_json(&self, resp: reqwest::Response) -> Result<Value> {
        let bytes = read_body_limited(resp, *MAX_RESPONSE_BYTES, get_upstream_timeout_ms()).await.map_err(body_error_to_anyhow)?;
        parse_json_body(&bytes)
    }

    /// The `try` body of `sendMessage`.
    async fn send_message_inner(&self, message: &IMessage, start: i64) -> Result<ProviderResponse> {
        if has_unsupported_remote_media_url(message) {
            return Err(anyhow::Error::new(build_unsupported_remote_media_error(false)));
        }
        let (model_id, _) = self.resolve_model_id_for_method(&message.model.id, false, false).await?;
        let body = build_request_body(message)?;
        let resp = self.request_gemini(&model_id, "generateContent", &body).await?;
        if !resp.status().is_success() {
            return Err(self.gemini_http_error(resp, "generateContent").await);
        }
        let result = self.read_json(resp).await?;
        let (content, reasoning) = extract_output_and_reasoning_from_parts(candidate_parts(&result));
        let tool_calls = extract_gemini_tool_calls(&result);
        if content.is_empty() && reasoning.is_empty() && tool_calls.is_none() {
            if let Some(outcome) = build_gemini_no_content_outcome(&result) {
                return Ok(ProviderResponse {
                    response: outcome.response,
                    latency: (now_ms() - start) as f64,
                    reasoning: None,
                    tool_calls,
                    finish_reason: outcome.finish_reason,
                    usage: Some(extract_usage(&result)),
                    ..Default::default()
                });
            }
            return Err(anyhow::Error::new(build_gemini_no_content_error(&result)));
        }
        Ok(ProviderResponse {
            response: content,
            latency: (now_ms() - start) as f64,
            reasoning: if reasoning.is_empty() { None } else { Some(reasoning) },
            tool_calls,
            usage: Some(extract_usage(&result)),
            ..Default::default()
        })
    }

    /// The part of `sendMessageStream` before the body is read.
    async fn stream_start(&self, message: &IMessage, start: i64) -> Result<StreamStart> {
        if has_unsupported_remote_media_url(message) {
            return Err(anyhow::Error::new(build_unsupported_remote_media_error(true)));
        }
        let (model_id, uses_stream) = self.resolve_model_id_for_method(&message.model.id, true, true).await?;
        let body = build_request_body(message)?;
        if !uses_stream {
            let resp = self.request_gemini(&model_id, "generateContent", &body).await?;
            if !resp.status().is_success() {
                return Err(self.gemini_http_error(resp, "generateContent (stream fallback)").await);
            }
            let json = self.read_json(resp).await?;
            let (content, reasoning) = extract_output_and_reasoning_from_parts(candidate_parts(&json));
            let tool_calls = extract_gemini_tool_calls(&json);
            let finish_reason = normalize_gemini_finish_reason(first_candidate(&json).and_then(|c| c.get("finishReason")));
            let latency = (now_ms() - start) as f64;
            if !content.is_empty() || !reasoning.is_empty() || tool_calls.is_some() {
                return Ok(StreamStart::Single(ProviderStreamChunk {
                    chunk: content.clone(),
                    latency,
                    response: content,
                    reasoning: if reasoning.is_empty() { None } else { Some(reasoning) },
                    anystream: Value::Null,
                    tool_calls,
                    finish_reason,
                    response_id: None,
                }));
            }
            if let Some(outcome) = build_gemini_no_content_outcome(&json) {
                return Ok(StreamStart::Single(ProviderStreamChunk {
                    chunk: outcome.response.clone(),
                    latency,
                    response: outcome.response,
                    reasoning: None,
                    anystream: Value::Null,
                    tool_calls,
                    finish_reason: outcome.finish_reason,
                    response_id: None,
                }));
            }
            return Err(anyhow::Error::new(build_gemini_no_content_error(&json)));
        }
        let resp = self.request_gemini(&model_id, "streamGenerateContent?alt=sse", &body).await?;
        if !resp.status().is_success() {
            return Err(self.gemini_http_error(resp, "streamGenerateContent").await);
        }
        Ok(StreamStart::Live(resp))
    }
}

// ---------------------------------------------------------------------------
// SSE body reader
// ---------------------------------------------------------------------------

struct LiveStream {
    resp: reqwest::Response,
    splitter: LineSplitter,
    full_response: String,
    saw_meaningful_output: bool,
    last_structured: Option<NoContentOutcome>,
    last_no_content_payload: Option<Value>,
    pending: VecDeque<ProviderStreamChunk>,
    done: bool,
    start: i64,
    base: String,
    model_id: String,
    idle_timeout_ms: u64,
}

impl LiveStream {
    /// Handle one SSE line (the inner `while` of the TS reader loop).
    fn process_line(&mut self, line: &str) {
        let line = line.strip_suffix('\r').unwrap_or(line);
        let Some(data) = line.strip_prefix("data:") else { return };
        let data = data.trim_start_matches(is_js_whitespace);
        if data.is_empty() || data == "[DONE]" {
            return;
        }
        let Ok(parsed) = serde_json::from_str::<Value>(data) else { return };
        let (chunk_output, reasoning_output) = extract_output_and_reasoning_from_parts(candidate_parts(&parsed));
        let tool_calls = extract_gemini_tool_calls(&parsed);
        let finish_reason = normalize_gemini_finish_reason(first_candidate(&parsed).and_then(|c| c.get("finishReason")));
        if chunk_output.is_empty() && reasoning_output.is_empty() && tool_calls.is_none() {
            if let Some(outcome) = build_gemini_no_content_outcome(&parsed) {
                self.last_structured = Some(outcome);
            }
            self.last_no_content_payload = Some(parsed);
            return;
        }
        self.full_response.push_str(&chunk_output);
        self.saw_meaningful_output = true;
        self.pending.push_back(ProviderStreamChunk {
            chunk: chunk_output,
            latency: (now_ms() - self.start) as f64,
            response: self.full_response.clone(),
            reasoning: if reasoning_output.is_empty() { None } else { Some(reasoning_output) },
            anystream: Value::Null,
            tool_calls,
            finish_reason,
            response_id: None,
        });
    }

    fn fail(&mut self, err: anyhow::Error) -> anyhow::Error {
        self.done = true;
        self.pending.clear();
        wrap_stream_error(&self.base, &self.model_id, err, self.start)
    }

    async fn next_item(&mut self) -> Option<Result<ProviderStreamChunk>> {
        loop {
            if let Some(c) = self.pending.pop_front() {
                return Some(Ok(c));
            }
            if self.done {
                return None;
            }
            match next_chunk(&mut self.resp, self.idle_timeout_ms).await {
                Err(BodyError::Idle(ms)) => {
                    return Some(Err(self.fail(detailed_error(format!("Gemini stream idle timeout after {ms}ms")))));
                }
                Err(e) => return Some(Err(self.fail(body_error_to_anyhow(e)))),
                Ok(Some(bytes)) => match self.splitter.feed(&bytes) {
                    Ok(lines) => {
                        for line in lines {
                            self.process_line(&line);
                        }
                    }
                    Err(e) => return Some(Err(self.fail(body_error_to_anyhow(e)))),
                },
                Ok(None) => {
                    self.done = true;
                    if !self.saw_meaningful_output {
                        if let Some(outcome) = self.last_structured.take() {
                            return Some(Ok(ProviderStreamChunk {
                                chunk: outcome.response.clone(),
                                latency: (now_ms() - self.start) as f64,
                                response: outcome.response,
                                reasoning: None,
                                anystream: Value::Null,
                                tool_calls: None,
                                finish_reason: outcome.finish_reason,
                                response_id: None,
                            }));
                        }
                        if let Some(payload) = self.last_no_content_payload.take() {
                            let err = anyhow::Error::new(build_gemini_no_content_error(&payload));
                            return Some(Err(wrap_stream_error(&self.base, &self.model_id, err, self.start)));
                        }
                    }
                    return None;
                }
            }
        }
    }
}

#[async_trait::async_trait]
impl AiProvider for GeminiAI {
    /// `sendMessage(message)`
    async fn send_message(&self, message: &IMessage) -> Result<ProviderResponse> {
        let start = now_ms();
        match self.send_message_inner(message, start).await {
            Ok(r) => Ok(r),
            Err(e) => Err(wrap_call_error(&self.base_url, &message.model.id, e, start)),
        }
    }

    fn supports_streaming(&self) -> bool {
        true
    }

    /// `sendMessageStream(message)`
    async fn send_message_stream(&self, message: &IMessage) -> Result<ProviderChunkStream> {
        let start = now_ms();
        let started = match self.stream_start(message, start).await {
            Ok(s) => s,
            Err(e) => return Err(wrap_stream_error(&self.base_url, &message.model.id, e, start)),
        };
        match started {
            StreamStart::Single(chunk) => Ok(futures::stream::once(async move { Ok(chunk) }).boxed()),
            StreamStart::Live(resp) => {
                let state = LiveStream {
                    resp,
                    splitter: LineSplitter::new(*MAX_RESPONSE_BYTES),
                    full_response: String::new(),
                    saw_meaningful_output: false,
                    last_structured: None,
                    last_no_content_payload: None,
                    pending: VecDeque::new(),
                    done: false,
                    start,
                    base: self.base_url.clone(),
                    model_id: message.model.id.clone(),
                    idle_timeout_ms: self.stream_idle_timeout_ms,
                };
                Ok(futures::stream::unfold(state, |mut st| async move { st.next_item().await.map(|item| (item, st)) }).boxed())
            }
        }
    }

    fn supports_passthrough(&self) -> bool {
        true
    }

    /// `createPassthroughStream()` — Gemini has no OpenAI-compatible passthrough.
    async fn create_passthrough_stream(&self, _message: &IMessage) -> Result<Option<ProviderStreamPassthrough>> {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(v: Value) -> IMessage {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn token_limits_from_error_messages() {
        GeminiAI::update_model_token_limits_from_error(
            "google/unit-limit-a",
            r#"Gemini API generateContent failed: [400 Bad Request] {"error":{"message":"The input token count exceeds the maximum number of tokens allowed 1048576."}}"#,
        );
        assert_eq!(GeminiAI::get_model_token_limits("models/unit-limit-a").unwrap().input_token_limit, Some(1048576.0));
        GeminiAI::update_model_token_limits_from_error("unit-limit-b", "max output tokens must be <= 65536");
        assert_eq!(GeminiAI::get_model_token_limits("unit-limit-b").unwrap().output_token_limit, Some(65536.0));
        GeminiAI::update_model_token_limits_from_error("unit-limit-c", "maximum number of tokens allowed 10 for output");
        assert_eq!(GeminiAI::get_model_token_limits("unit-limit-c").unwrap().output_token_limit, Some(10.0));
        GeminiAI::update_model_token_limits_from_error("unit-limit-d", "maximum number of tokens allowed 10");
        assert!(GeminiAI::get_model_token_limits("unit-limit-d").is_none());
    }

    #[test]
    fn request_body_mapping() {
        record_model_token_limits("unit-body-model", None, Some(1000.0));
        let m = msg(json!({
            "model": {"id": "google/unit-body-model"},
            "content": "",
            "max_tokens": 5000,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": "be nice"},
                {"role": "developer", "content": [{"type": "text", "text": "dev"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}]},
                {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}, {"type": "input_audio", "input_audio": {"data": "UklG", "format": "wav"}}, {"type": "weird"}]},
                {"role": "assistant", "content": "hello"},
                {"role": "tool", "content": "result"}
            ],
            "system": ["  ", "sys2"],
            "instructions": "  inst  ",
            "modalities": [" Text ", "image"],
            "audio": {"format": "MP3", "voice": " Kore "},
            "tools": [{"type": "function", "function": {"name": " f ", "description": " d ", "parameters": {"type": "object"}}}, {"name": ""}, 5],
            "tool_choice": {"type": "function", "function": {"name": "f"}}
        }));
        let body = build_request_body(&m).unwrap();
        assert_eq!(
            body,
            json!({
                "contents": [
                    {"role": "user", "parts": [{"text": "hi"}, {"inlineData": {"data": "QUJD", "mimeType": "image/png"}}, {"inlineData": {"data": "UklG", "mimeType": "audio/wav"}}, {"text": ""}]},
                    {"role": "model", "parts": [{"text": "hello"}]},
                    {"role": "user", "parts": [{"text": "result"}]}
                ],
                "generationConfig": {"temperature": 0.2, "topP": 0.95, "maxOutputTokens": 1000, "responseModalities": ["TEXT", "IMAGE"], "responseMimeType": "audio/mp3", "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}}},
                "systemInstruction": {"parts": [{"text": "be nice\n\ndev\n\nsys2\n\ninst"}]},
                "tools": [{"functionDeclarations": [{"name": "f", "description": "d", "parameters": {"type": "object"}}]}],
                "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["f"]}}
            })
        );
    }

    #[test]
    fn tool_config_modes() {
        let with = |tc: Value| {
            let m = msg(json!({"model": {"id": "x"}, "content": "hi", "tools": [{"name": "f"}], "tool_choice": tc}));
            build_request_body(&m).unwrap().get("toolConfig").cloned()
        };
        assert_eq!(with(json!("none")), Some(json!({"functionCallingConfig": {"mode": "NONE"}})));
        assert_eq!(with(json!("required")), Some(json!({"functionCallingConfig": {"mode": "ANY"}})));
        assert_eq!(with(json!("auto")), Some(json!({"functionCallingConfig": {"mode": "AUTO"}})));
        assert_eq!(with(json!({"type": "function", "name": "f"})), None);
    }

    #[test]
    fn response_mapping() {
        let r = json!({"candidates": [{"content": {"parts": [
            {"text": "think", "thought": true}, {"text": "a"}, {"text": "b"},
            {"functionCall": {"name": " get ", "args": {"x": 1.0}, "id": "c1"}},
            {"functionCall": {"name": "n2"}}
        ]}, "finishReason": "STOP"}]});
        let (c, rz) = extract_output_and_reasoning_from_parts(candidate_parts(&r));
        assert_eq!((c.as_str(), rz.as_str()), ("ab", "think"));
        assert_eq!(
            extract_gemini_tool_calls(&r).unwrap(),
            vec![
                json!({"id": "c1", "type": "function", "function": {"name": "get", "arguments": "{\"x\":1}"}}),
                json!({"type": "function", "function": {"name": "n2", "arguments": "{}"}})
            ]
        );
        let img = json!({"candidates": [{"content": {"parts": [{"text": "here"}, {"inlineData": {"mimeType": "image/png", "data": "iVBOR"}}]}}]});
        assert_eq!(extract_output_and_reasoning_from_parts(candidate_parts(&img)).0, "data:image/png;base64,iVBOR");
        assert_eq!(normalize_gemini_finish_reason(Some(&json!("max_tokens"))).as_deref(), Some("length"));
        assert_eq!(normalize_gemini_finish_reason(Some(&json!("IMAGE_SAFETY"))).as_deref(), Some("content_filter"));
        assert_eq!(normalize_gemini_finish_reason(Some(&json!("OTHER"))).as_deref(), Some("stop"));
        assert_eq!(normalize_gemini_finish_reason(Some(&json!(""))), None);
    }

    #[test]
    fn no_content_outcomes() {
        let o = build_gemini_no_content_outcome(&json!({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}})).unwrap();
        assert_eq!(o.response, "Gemini blocked the prompt due to prohibited content.");
        assert_eq!(o.finish_reason.as_deref(), Some("content_filter"));
        let o = build_gemini_no_content_outcome(&json!({"candidates": [{"finishReason": "MAX_TOKENS"}]})).unwrap();
        assert_eq!(o.finish_reason.as_deref(), Some("length"));
        assert!(build_gemini_no_content_outcome(&json!({"candidates": [{"finishReason": "STOP"}]})).is_none());
        let e = build_gemini_no_content_error(&json!({"candidates": [{"finishReason": "STOP"}]}));
        assert_eq!(e.message, "Gemini returned no text, reasoning, or tool calls (finishReason=STOP).");
        assert_eq!(e.fields["code"], "GEMINI_EMPTY_CANDIDATE");
        let e = build_gemini_no_content_error(&json!({}));
        assert_eq!(e.fields["code"], "GEMINI_INVALID_RESPONSE_STRUCTURE");
    }

    #[test]
    fn remote_media_detection_and_bad_content() {
        let m = msg(json!({"model": {"id": "x"}, "content": [{"type": "image_url", "image_url": {"url": "HTTPS://example.com/a.png"}}]}));
        assert!(has_unsupported_remote_media_url(&m));
        let m = msg(json!({"model": {"id": "x"}, "content": [{"type": "image_url", "image_url": {"url": "gs://bucket/a.png"}}]}));
        assert!(!has_unsupported_remote_media_url(&m));
        assert_eq!(to_gemini_content(&m.content).unwrap(), vec![json!({"fileData": {"fileUri": "gs://bucket/a.png", "mimeType": "image/jpeg"}})]);
        assert!(to_gemini_content(&json!({"a": 1})).is_err());
        assert_eq!(to_gemini_content(&json!([null, {"type": "image_url"}])).unwrap(), vec![json!({"text": ""}), json!({"text": ""})]);
        assert_eq!(
            to_gemini_content(&json!([{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA\nBB"}}])).unwrap(),
            vec![json!({"inlineData": {"data": "", "mimeType": "image/jpeg"}})]
        );
    }

    #[test]
    fn constructor_requires_key() {
        assert_eq!(GeminiAI::new("").unwrap_err().to_string(), "Gemini API key is required");
        assert!(GeminiAI::new("k").is_ok());
        assert!(!format!("{:?}", GeminiAI::new("secret-key").unwrap()).contains("secret-key"));
    }
}
