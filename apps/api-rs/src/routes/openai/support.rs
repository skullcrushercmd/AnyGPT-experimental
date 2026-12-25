//! Port of `apps/api/routes/openai.ts` lines 226–1013: module-level state and the
//! helpers shared by the OpenAI-compatible text routes (SSE writers, request body
//! parsing, Responses request extraction, handler options, forge tracing, error
//! metadata). The embeddings helpers, `getBaselineTierRps` and the embeddings queue of
//! this range are in `super::media` (their only users).
//!
//! Fixes:
//! - `parseChatCompletionsRequestBody` raw fallback: the TS re-encoded a base64 text
//!   body through `Buffer.from(text, 'base64')`, silently dropping invalid characters;
//!   the same lenient decode is kept, but the `[RawFallback]` logs no longer print body
//!   sizes at info level for every request (debug level instead).
//! - Errors are classified from typed Rust errors (queue/memory backpressure, invalid
//!   JSON, plan access) instead of duck-typed fields, so every route maps them the same.

use std::sync::atomic::{AtomicI64, Ordering};

use base64::Engine;
use bytes::Bytes;
use once_cell::sync::Lazy;
use rand::Rng;
use regex::Regex;
use serde_json::{json, Map, Value};

use crate::modules::content_extraction::extract_text_from_responses_input;
use crate::modules::error_classification::{anyhow_to_value, extract_retry_after_seconds};
use crate::modules::image_fetch::ImageFetchConfig;
use crate::modules::media_parsing::{detect_mime_type_from_base64, detect_mime_type_from_buffer, is_likely_base64, lenient_base64_decode, parse_multipart_body};
use crate::modules::openai_request_support::{get_header_value, SseHeartbeat};
use crate::modules::plan_access::{build_model_access_error, ModelAccessError};
use crate::modules::request_intake::{with_buffered_request_body, InvalidJsonBodyError, RequestBodyOptions};
use crate::modules::request_queue::{backpressure_error_code, RequestQueue, RequestQueueSnapshot};
use crate::modules::token_estimation::{js_json_stringify, read_env_bool, read_env_csv, read_env_number};
use crate::providers::handler::HandleOptions;
use crate::providers::interfaces::{IMessage, MessageModel};
use crate::support::compat::{Request, Response};
use crate::support::js::{js_number, js_string, now_iso, now_ms};

// ---------------------------------------------------------------------------
// Constants / module state
// ---------------------------------------------------------------------------

pub(crate) const INTERACTIONS_TOKEN_TTL_SECONDS: i64 = 15 * 60;
pub(crate) const CHAT_COMPLETIONS_INTAKE_LABEL: &str = "chat-completions:intake";
pub(crate) const RESPONSES_INTAKE_LABEL: &str = "responses:intake";
pub(crate) const RESPONSES_COMPACT_INTAKE_LABEL: &str = "responses-compact:intake";
pub(crate) const AZURE_CHAT_COMPLETIONS_INTAKE_LABEL: &str = "azure-chat-completions:intake";

pub(crate) static LOG_SENSITIVE_PAYLOADS: Lazy<bool> = Lazy::new(|| {
    let v = read_env_bool("LOG_SENSITIVE_PAYLOADS", false);
    if v {
        tracing::warn!("[Security] LOG_SENSITIVE_PAYLOADS is enabled. Disable in production to avoid logging sensitive data.");
    }
    v
});

pub(crate) static UPSTREAM_TIMEOUT_MS: Lazy<f64> = Lazy::new(|| read_env_number("UPSTREAM_TIMEOUT_MS", 120_000.0));
pub(crate) static IMAGE_FETCH_TIMEOUT_MS: Lazy<f64> = Lazy::new(|| read_env_number("IMAGE_FETCH_TIMEOUT_MS", 15_000.0));
pub(crate) static IMAGE_FETCH_MAX_BYTES: Lazy<f64> = Lazy::new(|| read_env_number("IMAGE_FETCH_MAX_BYTES", 8.0 * 1024.0 * 1024.0));
pub(crate) static IMAGE_FETCH_MAX_REDIRECTS: Lazy<f64> = Lazy::new(|| read_env_number("IMAGE_FETCH_MAX_REDIRECTS", 3.0));
pub(crate) static IMAGE_FETCH_ALLOW_PRIVATE: Lazy<bool> = Lazy::new(|| read_env_bool("IMAGE_FETCH_ALLOW_PRIVATE", false));
pub(crate) static IMAGE_FETCH_FORWARD_AUTH: Lazy<bool> = Lazy::new(|| read_env_bool("IMAGE_FETCH_FORWARD_AUTH", false));
pub(crate) static IMAGE_FETCH_USER_AGENT: Lazy<String> = Lazy::new(|| {
    std::env::var("IMAGE_FETCH_USER_AGENT").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| {
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36".to_string()
    })
});
pub(crate) static IMAGE_FETCH_REFERER: Lazy<Option<String>> = Lazy::new(|| std::env::var("IMAGE_FETCH_REFERER").ok());
pub(crate) static IMAGE_FETCH_ALLOWED_PROTOCOLS: Lazy<Vec<String>> = Lazy::new(|| {
    read_env_csv("IMAGE_FETCH_ALLOWED_PROTOCOLS")
        .unwrap_or_else(|| vec!["http".into(), "https".into()])
        .into_iter()
        .map(|p| p.to_lowercase())
        .collect()
});
pub(crate) static IMAGE_FETCH_ALLOWED_HOSTS: Lazy<Option<Vec<String>>> = Lazy::new(|| read_env_csv("IMAGE_FETCH_ALLOWED_HOSTS"));

/// The image-fetch options passed to `inlineImageUrls` by the chat route.
pub(crate) fn image_fetch_config() -> ImageFetchConfig {
    ImageFetchConfig {
        allowed_hosts: IMAGE_FETCH_ALLOWED_HOSTS.clone(),
        allowed_protocols: IMAGE_FETCH_ALLOWED_PROTOCOLS.clone(),
        allow_private: *IMAGE_FETCH_ALLOW_PRIVATE,
        forward_auth: *IMAGE_FETCH_FORWARD_AUTH,
        user_agent: Some(IMAGE_FETCH_USER_AGENT.clone()),
        referer: IMAGE_FETCH_REFERER.clone(),
        timeout_ms: (*IMAGE_FETCH_TIMEOUT_MS).max(0.0) as u64,
        max_redirects: (*IMAGE_FETCH_MAX_REDIRECTS).max(0.0) as u32,
        max_bytes: (*IMAGE_FETCH_MAX_BYTES).max(0.0) as u64,
        log_sensitive_payloads: *LOG_SENSITIVE_PAYLOADS,
    }
}

pub(crate) static INTERNAL_CONTROL_PLANE_RATE_LIMIT_WAIT_BUDGET_MS: Lazy<f64> =
    Lazy::new(|| read_env_number("INTERNAL_CONTROL_PLANE_RATE_LIMIT_WAIT_BUDGET_MS", 60_000.0).max(0.0));
pub(crate) static FORGE_TRACE_ENABLED: Lazy<bool> = Lazy::new(|| {
    static RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)^(1|true|yes|on)$").expect("regex"));
    RE.is_match(std::env::var("ANYGPT_FORGE_TRACE").unwrap_or_default().trim())
});

// ---------------------------------------------------------------------------
// Small JS helpers
// ---------------------------------------------------------------------------

/// A JSON number printed like JS (`1` not `1.0`).
pub(crate) fn num(x: f64) -> Value {
    if x.is_finite() && x.fract() == 0.0 && x.abs() < 9.007_199_254_740_992e15 {
        Value::from(x as i64)
    } else {
        serde_json::Number::from_f64(x).map(Value::Number).unwrap_or(Value::Null)
    }
}

/// `undefined`-aware number: `None` becomes `null` (JSON.stringify drops undefined object
/// members, so callers that need omission use [`insert_opt_num`]).
pub(crate) fn opt_num(x: Option<f64>) -> Value {
    x.map(num).unwrap_or(Value::Null)
}

pub(crate) fn insert_opt_num(m: &mut Map<String, Value>, key: &str, x: Option<f64>) {
    if let Some(x) = x {
        m.insert(key.into(), num(x));
    }
}

/// `Math.random().toString(36).substring(2, 2 + len)`
pub(crate) fn random_base36(len: usize) -> String {
    const CHARS: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut rng = rand::thread_rng();
    (0..len).map(|_| CHARS[rng.gen_range(0..CHARS.len())] as char).collect()
}

/// `Math.floor(Date.now() / 1000)`
pub(crate) fn now_secs() -> i64 {
    now_ms().div_euclid(1000)
}

/// `typeof v === 'number'` (finite or not, JSON can only carry finite numbers).
pub(crate) fn as_num(v: Option<&Value>) -> Option<f64> {
    match v {
        Some(Value::Number(n)) => n.as_f64(),
        _ => None,
    }
}

/// `typeof v === 'string' && v.trim()` -> trimmed.
pub(crate) fn trimmed_str(v: Option<&Value>) -> Option<String> {
    v.and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string)
}

/// `v !== undefined` for a JSON member (null counts as defined).
pub(crate) fn is_defined(v: Option<&Value>) -> bool {
    v.is_some()
}

/// `JSON.stringify(v)` with JS number formatting.
pub(crate) fn stringify(v: &Value) -> String {
    js_json_stringify(v)
}

/// `response.json(body)` for success payloads, keeping JS number formatting.
pub(crate) fn send_json(res: &Response, body: &Value) {
    crate::routes::models::send_js_json(res, body);
}

/// `{ error, timestamp }`
pub(crate) fn error_json(error: impl Into<Value>) -> Value {
    json!({ "error": error.into(), "timestamp": now_iso() })
}

/// `{ error: { message, type, param?, code? }, timestamp }`
pub(crate) fn typed_error_json(message: &str, ty: &str, param: Option<&str>, code: Option<&str>) -> Value {
    let mut e = Map::new();
    e.insert("message".into(), json!(message));
    e.insert("type".into(), json!(ty));
    if let Some(p) = param {
        e.insert("param".into(), json!(p));
    }
    if let Some(c) = code {
        e.insert("code".into(), json!(c));
    }
    json!({ "error": Value::Object(e), "timestamp": now_iso() })
}

// ---------------------------------------------------------------------------
// SSE writer
// ---------------------------------------------------------------------------

/// The streaming response plus its heartbeat. Writes go through the heartbeat's write
/// tracking (the TS patched `response.write`) and the Responses sequence counter
/// (`response.__responsesSequenceNumber`).
pub(crate) struct SseWriter {
    pub res: Response,
    pub hb: Option<SseHeartbeat>,
    seq: AtomicI64,
}

impl SseWriter {
    pub fn new(res: &Response, hb: Option<SseHeartbeat>) -> Self {
        SseWriter { res: res.clone(), hb, seq: AtomicI64::new(0) }
    }

    pub async fn write(&self, chunk: impl Into<Bytes>) -> bool {
        let ok = self.res.write(chunk).await;
        if let Some(hb) = &self.hb {
            if ok {
                hb.note_write();
            }
        }
        ok
    }

    pub async fn write_str(&self, s: &str) -> bool {
        self.write(Bytes::copy_from_slice(s.as_bytes())).await
    }

    /// `data: <json>\n\n`
    pub async fn data(&self, v: &Value) -> bool {
        self.write(Bytes::from(format!("data: {}\n\n", stringify(v)))).await
    }

    pub fn stop_heartbeat(&self) {
        if let Some(hb) = &self.hb {
            hb.stop();
        }
    }

    /// `writeResponsesSseEvent(response, payload)`
    pub async fn responses_event(&self, payload: Value) -> bool {
        let explicit = match payload.get("sequence_number") {
            Some(Value::Number(n)) => n.as_f64().filter(|f| f.is_finite()),
            _ => None,
        };
        let sequence_number = match explicit {
            Some(f) => f.floor().max(0.0) as i64,
            None => self.seq.load(Ordering::Relaxed) + 1,
        };
        self.seq.store(sequence_number, Ordering::Relaxed);
        let mut payload = payload;
        let matches = explicit.map(|f| f == sequence_number as f64).unwrap_or(false);
        if !matches {
            if let Value::Object(m) = &mut payload {
                m.insert("sequence_number".into(), json!(sequence_number));
            }
        }
        let ty = payload.get("type").map(js_string).unwrap_or_else(|| "undefined".into());
        let text = format!("event: {ty}\ndata: {}\n\n", stringify(&payload));
        self.write(Bytes::from(text)).await
    }
}

/// `sendOpenAiPlanModelDenied(response, modelId, tierLimits)`
pub(crate) fn send_open_ai_plan_model_denied(res: &Response, model_id: &str, tier_limits: Option<&Value>) {
    let d = build_model_access_error(model_id, tier_limits);
    let status = d.get("statusCode").and_then(Value::as_u64).unwrap_or(403) as u16;
    res.status(status).json(json!({
        "error": {
            "message": d.get("message").cloned().unwrap_or(Value::Null),
            "type": d.get("type").cloned().unwrap_or(Value::Null),
            "code": d.get("code").cloned().unwrap_or(Value::Null),
            "plan_model_access_mode": d.get("plan_model_access_mode").cloned().unwrap_or(Value::Null),
            "allowed_models": d.get("allowed_models").cloned().unwrap_or(Value::Null),
            "blocked_models": d.get("blocked_models").cloned().unwrap_or(Value::Null),
        },
        "timestamp": now_iso()
    }));
}

/// Options of `writeStreamingErrorAndClose`.
#[derive(Default)]
pub(crate) struct StreamingErrorOptions {
    pub message: String,
    pub status_code: Option<u16>,
    pub code: Option<String>,
    pub reference: Option<String>,
    pub timestamp: Option<String>,
}

/// `writeStreamingErrorAndClose(response, options)`
pub(crate) async fn write_streaming_error_and_close(res: &Response, options: StreamingErrorOptions) {
    if res.completed() {
        return;
    }
    let status_code = options.status_code.unwrap_or(500);
    let error_type = if status_code == 429 {
        "rate_limit_error"
    } else if status_code >= 500 {
        "server_error"
    } else {
        "invalid_request_error"
    };
    let message = if options.message.trim().is_empty() { "An error occurred during streaming.".to_string() } else { options.message.clone() };
    let mut error = Map::new();
    error.insert("message".into(), json!(message));
    error.insert("type".into(), json!(error_type));
    if let Some(code) = options.code.as_deref().map(str::trim).filter(|c| !c.is_empty()) {
        error.insert("code".into(), json!(code));
    }
    let mut payload = Map::new();
    payload.insert("error".into(), Value::Object(error));
    if let Some(r) = options.reference.as_deref().map(str::trim).filter(|c| !c.is_empty()) {
        payload.insert("reference".into(), json!(r));
    }
    if let Some(t) = options.timestamp.as_deref().map(str::trim).filter(|c| !c.is_empty()) {
        payload.insert("timestamp".into(), json!(t));
    }
    let text = format!("event: error\ndata: {}\n\ndata: [DONE]\n\n", stringify(&Value::Object(payload)));
    res.write(Bytes::from(text)).await;
    if !res.completed() {
        res.end(None);
    }
}

/// `shouldStripSamplingParamsForModel(modelId)`: gpt-5 / o3 / o4 reject temperature/top_p.
pub(crate) fn should_strip_sampling_params_for_model(model_id: &str) -> bool {
    let lower = model_id.trim().to_lowercase();
    let normalized = lower.strip_prefix("openai/").unwrap_or(&lower);
    if normalized.is_empty() {
        return false;
    }
    normalized.starts_with("gpt-5") || normalized.starts_with("o3") || normalized.starts_with("o4")
}

/// `normalizeToolCallsForStream(toolCalls)`: index each call and stringify arguments.
pub(crate) fn normalize_tool_calls_for_stream(tool_calls: Option<&[Value]>) -> Option<Vec<Value>> {
    let calls = tool_calls.filter(|c| !c.is_empty())?;
    Some(
        calls
            .iter()
            .enumerate()
            .map(|(index, call)| {
                let mut c = match call {
                    Value::Object(m) => m.clone(),
                    _ => {
                        let mut m = Map::new();
                        m.insert("type".into(), json!("function"));
                        m
                    }
                };
                if !matches!(c.get("index"), Some(Value::Number(_))) {
                    c.insert("index".into(), json!(index));
                }
                if let Some(Value::Object(f)) = c.get("function").cloned() {
                    let mut f = f;
                    let args = match f.get("arguments") {
                        Some(Value::String(s)) => s.clone(),
                        Some(Value::Null) | None => "{}".to_string(),
                        Some(other) => stringify(other),
                    };
                    f.insert("arguments".into(), json!(args));
                    c.insert("function".into(), Value::Object(f));
                }
                Value::Object(c)
            })
            .collect(),
    )
}

// ---------------------------------------------------------------------------
// Body parsing
// ---------------------------------------------------------------------------

/// A JSON parse failure rethrown from the chat body fallback (`SyntaxError` in the TS).
#[derive(Debug)]
pub(crate) struct JsonSyntaxError(pub String);
impl std::fmt::Display for JsonSyntaxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for JsonSyntaxError {}

fn bad_request_400(res: &Response, msg: &str) {
    if !res.completed() {
        res.status(400).json(error_json(msg));
    }
}

/// `parseChatCompletionsRequestBody(request, response)`: JSON, else multipart (model +
/// messages + image files), else a raw image body (`?model=` required). `Ok(None)` when
/// a 400 was already sent.
pub(crate) async fn parse_chat_completions_request_body(req: &Request, res: &Response) -> anyhow::Result<Option<Value>> {
    let mut options = RequestBodyOptions::new(CHAT_COMPLETIONS_INTAKE_LABEL);
    let mut extra = Map::new();
    extra.insert("route".into(), json!("/v1/chat/completions"));
    options.extra = Some(extra);
    let req2 = req.clone();
    let res2 = res.clone();
    with_buffered_request_body(req, options, move |raw, _| async move { parse_chat_body_raw(&req2, &res2, &raw) }).await
}

fn parse_chat_body_raw(req: &Request, res: &Response, raw: &[u8]) -> anyhow::Result<Option<Value>> {
    let text = String::from_utf8_lossy(raw);
    let parse_error = match serde_json::from_str::<Value>(&text) {
        Ok(v) => return Ok(Some(v)),
        Err(e) => e,
    };
    let content_type = req.header("content-type").unwrap_or("").to_string();
    if content_type.contains("multipart/form-data") {
        let boundary = content_type.split("boundary=").nth(1).map(str::trim).unwrap_or("");
        if !boundary.is_empty() {
            let parsed = parse_multipart_body(raw, boundary);
            let mut body = Map::new();
            if let Some(m) = parsed.fields.get("model").filter(|s| !s.is_empty()) {
                body.insert("model".into(), json!(m));
            }
            if let Some(m) = parsed.fields.get("messages").filter(|s| !s.is_empty()) {
                if let Ok(v) = serde_json::from_str::<Value>(m) {
                    body.insert("messages".into(), v);
                }
            }
            if let Some(s) = parsed.fields.get("stream").filter(|s| !s.is_empty()) {
                body.insert("stream".into(), json!(s == "true"));
            }
            if !parsed.files.is_empty() {
                if let Some(Value::Array(msgs)) = body.get_mut("messages") {
                    if let Some(last) = msgs.last_mut() {
                        if last.get("role").and_then(Value::as_str) == Some("user") {
                            if let Some(Value::String(s)) = last.get("content").cloned() {
                                last["content"] = json!([{ "type": "text", "text": s }]);
                            }
                            if let Some(Value::Array(parts)) = last.get_mut("content") {
                                for file in &parsed.files {
                                    let b64 = base64::engine::general_purpose::STANDARD.encode(&file.data);
                                    tracing::info!("[Multipart] Injecting image. Type: {}, Size: {}", file.content_type, file.data.len());
                                    parts.push(json!({
                                        "type": "image_url",
                                        "image_url": { "url": format!("data:{};base64,{}", file.content_type, b64) }
                                    }));
                                }
                            }
                        }
                    }
                }
            }
            if !crate::support::js::truthy(body.get("model")) {
                bad_request_400(res, "Bad Request: Model field is required for multipart uploads.");
                return Ok(None);
            }
            if !crate::support::js::truthy(body.get("messages")) {
                body.insert("messages".into(), json!([{ "role": "user", "content": "Image uploaded" }]));
            }
            return Ok(Some(Value::Object(body)));
        }
    }

    tracing::debug!("[RawFallback] Buffer size: {}", raw.len());
    if raw.len() <= 10 {
        return Err(JsonSyntaxError(parse_error.to_string()).into());
    }
    if raw[0] == b'{' || raw[0] == b'[' {
        return Err(JsonSyntaxError(parse_error.to_string()).into());
    }

    let is_base64 = is_likely_base64(raw);
    let mut mime_type = "image/jpeg".to_string();
    let mut base64_data = String::new();
    let utf8_text = text.to_string();
    if utf8_text.starts_with("data:image") {
        tracing::debug!("[RawFallback] Detected Data URI body.");
        if let Some(comma) = utf8_text.find(',') {
            base64_data = utf8_text[comma + 1..].chars().filter(|c| !c.is_whitespace()).collect();
            if let Some(m) = detect_mime_type_from_base64(&base64_data) {
                mime_type = m.to_string();
            } else {
                let prefix = &utf8_text[..comma];
                static MIME: Lazy<Regex> = Lazy::new(|| Regex::new(r"data:([^;]+)").expect("regex"));
                mime_type = MIME.captures(prefix).and_then(|c| c.get(1)).map(|m| m.as_str().to_string()).unwrap_or_else(|| "image/jpeg".into());
            }
        }
    } else if is_base64 {
        tracing::debug!("[RawFallback] Detected Base64 text body.");
        base64_data = base64::engine::general_purpose::STANDARD.encode(lenient_base64_decode(&utf8_text));
        mime_type = detect_mime_type_from_base64(&base64_data).unwrap_or("image/jpeg").to_string();
    } else {
        tracing::debug!("[RawFallback] Detected Binary body.");
        base64_data = base64::engine::general_purpose::STANDARD.encode(raw);
        mime_type = detect_mime_type_from_buffer(raw).unwrap_or("image/jpeg").to_string();
    }
    tracing::debug!("[RawFallback] Type: {mime_type}, Base64Len: {}", base64_data.len());

    let query_model = req.query_str("model").filter(|m| !m.is_empty()).map(str::to_string);
    let Some(query_model) = query_model else {
        bad_request_400(res, "Bad Request: Model parameter is required for raw uploads.");
        return Ok(None);
    };
    Ok(Some(json!({
        "model": query_model,
        "messages": [{
            "role": "user",
            "content": [
                { "type": "text", "text": "Analyze this image." },
                { "type": "image_url", "image_url": { "url": format!("data:{mime_type};base64,{base64_data}") } }
            ]
        }]
    })))
}

/// `normalizeResponsesInputValue(rawInput)`
pub(crate) fn normalize_responses_input_value(raw_input: &Value) -> anyhow::Result<Vec<Value>> {
    match raw_input {
        Value::Array(a) => Ok(a.clone()),
        Value::String(s) => Ok(vec![json!({ "type": "input_text", "text": s })]),
        Value::Object(_) => Ok(vec![raw_input.clone()]),
        _ => anyhow::bail!("input must be a string, array, or object."),
    }
}

/// Result of `extractResponsesRequestBody`.
pub(crate) struct ExtractedResponsesRequest {
    pub message: IMessage,
    pub model_id: String,
    pub stream: bool,
}

pub(crate) fn opt_obj(v: Option<&Value>) -> Option<Map<String, Value>> {
    v.and_then(Value::as_object).cloned()
}

pub(crate) fn opt_array(v: Option<&Value>) -> Option<Vec<Value>> {
    v.and_then(Value::as_array).cloned()
}

/// `modalities` as an array of strings (TS passed the array through).
pub(crate) fn opt_string_array(v: Option<&Value>) -> Option<Vec<String>> {
    v.and_then(Value::as_array).map(|a| a.iter().map(js_string).collect())
}

/// A value passed through as `any` (`undefined` / `null` -> None).
pub(crate) fn opt_any(v: Option<&Value>) -> Option<Value> {
    v.filter(|x| !x.is_null()).cloned()
}

/// `instructions` (a string in the IMessage; non-strings are stringified for the
/// providers, which only read it as text).
pub(crate) fn opt_instructions(v: Option<&Value>) -> Option<String> {
    match v {
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Null) | None => None,
        Some(other) => Some(stringify(other)),
    }
}

/// `extractResponsesRequestBody(requestBody)`: validates and maps a Responses request
/// to the handler message. Mutates `reasoning` like the TS (`reasoning_effort` alias).
pub(crate) fn extract_responses_request_body(request_body: &mut Value) -> anyhow::Result<ExtractedResponsesRequest> {
    let Some(body) = request_body.as_object_mut() else {
        anyhow::bail!("Invalid request body.");
    };
    if !body.contains_key("reasoning") {
        if let Some(effort) = body.get("reasoning_effort").cloned() {
            body.insert("reasoning".into(), effort);
        }
    }
    let model_id = match body.get("model") {
        Some(Value::String(s)) if !s.trim().is_empty() => s.trim().to_string(),
        _ => anyhow::bail!("model parameter is required."),
    };
    let strip = should_strip_sampling_params_for_model(&model_id);
    let raw_input = body.get("input").filter(|v| !v.is_null());
    let Some(raw_input) = raw_input else {
        anyhow::bail!("input is required for the responses API.");
    };
    let normalized_input = normalize_responses_input_value(raw_input)?;
    let previous_response_id = trimmed_str(body.get("previous_response_id"));
    let message = IMessage {
        content: Value::Array(normalized_input),
        model: MessageModel { id: model_id.clone() },
        use_responses_api: Some(true),
        system: opt_any(body.get("system")),
        response_format: opt_any(body.get("response_format")),
        max_tokens: as_num(body.get("max_tokens")),
        max_output_tokens: as_num(body.get("max_output_tokens")),
        temperature: if strip { None } else { as_num(body.get("temperature")) },
        top_p: if strip { None } else { as_num(body.get("top_p")) },
        metadata: opt_obj(body.get("metadata")),
        modalities: opt_string_array(body.get("modalities")),
        audio: opt_any(body.get("audio")),
        tools: opt_array(body.get("tools")),
        tool_choice: opt_any(body.get("tool_choice")),
        reasoning: opt_any(body.get("reasoning")),
        instructions: opt_instructions(body.get("instructions")),
        previous_response_id,
        stream_options: opt_obj(body.get("stream_options")),
        ..Default::default()
    };
    let stream = crate::support::js::truthy(body.get("stream"));
    Ok(ExtractedResponsesRequest { message, model_id, stream })
}

/// `unwrapResponsesPlainText(text)`: strips up to three `<task>`/`<user_prompt>`/
/// `<prompt>`/`<message>` wrappers.
pub(crate) fn unwrap_responses_plain_text(text: &str) -> String {
    static OPEN: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?is)^<(task|user_prompt|prompt|message)>\s*(.*?)\s*</([a-z_]+)>$").expect("regex"));
    let mut value = text.trim().to_string();
    if value.is_empty() {
        return String::new();
    }
    for _ in 0..3 {
        let Some(caps) = OPEN.captures(&value) else { break };
        let open = caps.get(1).map(|m| m.as_str().to_lowercase()).unwrap_or_default();
        let close = caps.get(3).map(|m| m.as_str().to_lowercase()).unwrap_or_default();
        if open != close {
            break;
        }
        value = caps.get(2).map(|m| m.as_str().trim().to_string()).unwrap_or_default();
    }
    value
}

/// `detectSimpleGreetingResponse(message)`
pub(crate) fn detect_simple_greeting_response(message: &IMessage) -> Option<&'static str> {
    if message.previous_response_id.as_deref().map(|s| !s.trim().is_empty()).unwrap_or(false) {
        return None;
    }
    let content = if message.content.is_array() { message.content.clone() } else { json!([]) };
    let raw_text = unwrap_responses_plain_text(&extract_text_from_responses_input(&content));
    if raw_text.is_empty() {
        return None;
    }
    static PUNCT: Lazy<Regex> = Lazy::new(|| Regex::new(r#"[`"'*_#]+"#).expect("regex"));
    static TRAIL: Lazy<Regex> = Lazy::new(|| Regex::new(r"[.!?]+$").expect("regex"));
    static WS: Lazy<Regex> = Lazy::new(|| Regex::new(r"\s+").expect("regex"));
    let lower = raw_text.to_lowercase();
    let s = PUNCT.replace_all(&lower, " ");
    let s = TRAIL.replace_all(&s, "");
    let s = WS.replace_all(&s, " ");
    let normalized = s.trim();
    const GREETINGS: &[&str] = &["hi", "hello", "hey", "hey there", "hellos", "yo", "sup", "good morning", "good afternoon", "good evening"];
    if !GREETINGS.contains(&normalized) {
        return None;
    }
    Some("Hi! What would you like help with?")
}

// ---------------------------------------------------------------------------
// Handler options / internal clients
// ---------------------------------------------------------------------------

const INTERNAL_CLIENTS: &[&str] = &["control-plane", "langgraph-control-plane", "autonomous-runner"];

fn internal_client(req: &Request) -> String {
    get_header_value(&req.headers, "x-anygpt-internal-client").unwrap_or_default().trim().to_lowercase()
}

/// `resolveInternalRateLimitWaitBudgetMs(request)`
pub(crate) fn resolve_internal_rate_limit_wait_budget_ms(req: &Request) -> Option<f64> {
    if !INTERNAL_CLIENTS.contains(&internal_client(req).as_str()) {
        return None;
    }
    let raw = get_header_value(&req.headers, "x-anygpt-rate-limit-wait-budget-ms").unwrap_or_default();
    let requested = crate::support::js::js_number_str(&raw);
    if requested.is_finite() && requested >= 0.0 {
        return Some(requested.floor());
    }
    let budget = *INTERNAL_CONTROL_PLANE_RATE_LIMIT_WAIT_BUDGET_MS;
    if budget > 0.0 {
        Some(budget)
    } else {
        None
    }
}

/// `buildHandlerRequestOptions(request, extra)`
pub(crate) fn build_handler_request_options(req: &Request, disable_passthrough: bool) -> HandleOptions {
    HandleOptions {
        request_id: Some(req.request_id.clone()),
        rate_limit_wait_budget_ms: resolve_internal_rate_limit_wait_budget_ms(req),
        allow_stale_cooldown_probe: INTERNAL_CLIENTS.contains(&internal_client(req).as_str()),
        disable_passthrough,
        ..Default::default()
    }
}

/// `detectForgeTraceClient(request)`
pub(crate) fn detect_forge_trace_client(req: &Request) -> Option<String> {
    let candidates: Vec<String> = ["user-agent", "x-client", "x-requested-with", "x-anygpt-internal-client"]
        .iter()
        .filter_map(|h| get_header_value(&req.headers, h))
        .filter(|s| !s.is_empty())
        .collect();
    let haystack = candidates.join(" | ").to_lowercase();
    if haystack.is_empty() {
        return None;
    }
    if haystack.contains("forge") {
        return Some("forge".into());
    }
    if haystack.contains("copilot") {
        return Some("copilot".into());
    }
    if haystack.contains("github") {
        return Some("github".into());
    }
    candidates.into_iter().next()
}

/// `summarizeForgeTraceOutput(output)`
pub(crate) fn summarize_forge_trace_output(output: &Value) -> Vec<String> {
    let Some(a) = output.as_array() else { return Vec::new() };
    a.iter()
        .map(|item| match item.get("type") {
            Some(Value::String(t)) if item.is_object() => t.clone(),
            _ => js_typeof(item).to_string(),
        })
        .take(12)
        .collect()
}

pub(crate) fn js_typeof(v: &Value) -> &'static str {
    match v {
        Value::Null | Value::Array(_) | Value::Object(_) => "object",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
    }
}

/// `countForgeTraceToolCalls(output)`
pub(crate) fn count_forge_trace_tool_calls(output: &Value) -> usize {
    let Some(a) = output.as_array() else { return 0 };
    let mut count = 0;
    for item in a {
        if !item.is_object() {
            continue;
        }
        if item.get("type").and_then(Value::as_str) == Some("function_call") {
            count += 1;
            continue;
        }
        let Some(Value::Array(parts)) = item.get("content") else { continue };
        for part in parts {
            if part.get("type").and_then(Value::as_str) == Some("tool_calls") {
                if let Some(Value::Array(calls)) = part.get("tool_calls") {
                    count += calls.len();
                }
            }
        }
    }
    count
}

/// `logForgeTrace(scope, phase, request, payload)`
pub(crate) fn log_forge_trace(scope: &str, phase: &str, req: &Request, payload: Map<String, Value>) {
    if !*FORGE_TRACE_ENABLED {
        return;
    }
    let mut m = Map::new();
    m.insert("requestId".into(), json!(req.request_id));
    m.insert("method".into(), json!(req.method));
    m.insert("path".into(), json!(req.path));
    m.insert("url".into(), json!(req.url));
    m.insert("client".into(), opt_str_value(detect_forge_trace_client(req)));
    m.insert("userAgent".into(), opt_str_value(get_header_value(&req.headers, "user-agent")));
    m.insert("xClient".into(), opt_str_value(get_header_value(&req.headers, "x-client")));
    m.insert("internalClient".into(), opt_str_value(get_header_value(&req.headers, "x-anygpt-internal-client")));
    for (k, v) in payload {
        if !v.is_null() {
            m.insert(k, v);
        }
    }
    m.retain(|_, v| !v.is_null());
    crate::log_info!("[ForgeTrace][openai][{scope}][{phase}] {}", stringify(&Value::Object(m)));
}

fn opt_str_value(v: Option<String>) -> Value {
    v.map(Value::String).unwrap_or(Value::Null)
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// The JS-style error object the TS catch blocks read (`error.message`, `.code`,
/// `.statusCode`, `.modelId`, `.allSkippedByRateLimit`, ...).
pub(crate) fn error_meta(err: &anyhow::Error) -> Value {
    for cause in err.chain() {
        if let Some(e) = cause.downcast_ref::<ModelAccessError>() {
            let mut m = Map::new();
            m.insert("name".into(), json!("Error"));
            m.insert("message".into(), json!(e.message()));
            if let Value::Object(d) = &e.details {
                for (k, v) in d {
                    if k != "message" {
                        m.insert(k.clone(), v.clone());
                    }
                }
            }
            return Value::Object(m);
        }
        if cause.downcast_ref::<InvalidJsonBodyError>().is_some() {
            return json!({ "name": "Error", "message": cause.to_string(), "code": InvalidJsonBodyError::CODE, "statusCode": 400 });
        }
        if let Some(e) = cause.downcast_ref::<JsonSyntaxError>() {
            return json!({ "name": "SyntaxError", "message": e.0 });
        }
    }
    if let Some(code) = backpressure_error_code(err) {
        let mut v = anyhow_to_value(err);
        if let Value::Object(m) = &mut v {
            m.insert("code".into(), json!(code));
            m.insert("statusCode".into(), json!(503));
        }
        return v;
    }
    anyhow_to_value(err)
}

/// `error.message` of an error meta object.
pub(crate) fn meta_message(meta: &Value) -> String {
    meta.get("message").map(js_string).unwrap_or_default()
}

pub(crate) fn meta_str(meta: &Value, key: &str) -> Option<String> {
    meta.get(key).and_then(Value::as_str).map(str::to_string)
}

pub(crate) fn meta_is_syntax_error(meta: &Value) -> bool {
    meta.get("name").and_then(Value::as_str) == Some("SyntaxError")
}

/// `resolveRetryAfterSeconds(errorText, errorMeta)`
pub(crate) fn resolve_retry_after_seconds(error_text: &str, meta: &Value) -> Option<f64> {
    if let Some(s) = extract_retry_after_seconds(error_text).filter(|s| *s > 0) {
        return Some(s as f64);
    }
    if let Some(s) = meta.get("retryAfterSeconds").map(js_number).filter(|s| s.is_finite() && *s > 0.0) {
        return Some(s.ceil());
    }
    if let Some(ms) = meta.get("retryAfterMs").map(js_number).filter(|s| s.is_finite() && *s > 0.0) {
        return Some((ms / 1000.0).ceil());
    }
    None
}

/// `attachQueueOverloadMetadata(error, queue, extra)` — the queue snapshot attached to
/// the logged error object.
pub(crate) fn attach_queue_overload_metadata(meta: &mut Value, queue: &RequestQueue, extra: &[(&str, &str)]) {
    let Value::Object(target) = meta else { return };
    let snapshot: RequestQueueSnapshot = queue.snapshot();
    let label_ok = target.get("queueLabel").and_then(Value::as_str).map(|s| !s.trim().is_empty()).unwrap_or(false);
    if !label_ok {
        target.insert("queueLabel".into(), json!(snapshot.label));
    }
    let mut q = Map::new();
    q.insert("label".into(), json!(snapshot.label));
    q.insert("concurrency".into(), json!(snapshot.concurrency));
    q.insert("maxPending".into(), json!(snapshot.max_pending));
    q.insert("inFlight".into(), json!(snapshot.in_flight));
    q.insert("pending".into(), json!(snapshot.pending));
    q.insert("overloadCount".into(), json!(snapshot.overload_count));
    q.insert("lastOverloadedAt".into(), snapshot.last_overloaded_at.map(Value::String).unwrap_or(Value::Null));
    for (k, v) in extra {
        q.insert((*k).into(), json!(v));
    }
    target.insert("queue".into(), Value::Object(q));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_sampling() {
        assert!(should_strip_sampling_params_for_model("openai/gpt-5-mini"));
        assert!(should_strip_sampling_params_for_model(" O3 "));
        assert!(!should_strip_sampling_params_for_model("gpt-4o"));
        assert!(!should_strip_sampling_params_for_model(""));
    }

    #[test]
    fn tool_calls_for_stream() {
        let calls = vec![json!({"id": "c1", "type": "function", "function": {"name": "f", "arguments": {"a": 1}}}), json!(null)];
        let out = normalize_tool_calls_for_stream(Some(&calls)).unwrap();
        assert_eq!(out[0]["index"], 0);
        assert_eq!(out[0]["function"]["arguments"], "{\"a\":1}");
        assert_eq!(out[1], json!({"type": "function", "index": 1}));
        assert!(normalize_tool_calls_for_stream(Some(&[])).is_none());
    }

    #[test]
    fn unwrap_plain_text() {
        assert_eq!(unwrap_responses_plain_text("<task> <prompt>hi</prompt> </task>"), "hi");
        assert_eq!(unwrap_responses_plain_text("<task>hi</prompt>"), "<task>hi</prompt>");
        assert_eq!(unwrap_responses_plain_text("  plain "), "plain");
    }

    #[test]
    fn greeting() {
        let msg = IMessage { content: json!([{"role": "user", "content": "Hello!"}]), ..Default::default() };
        assert_eq!(detect_simple_greeting_response(&msg), Some("Hi! What would you like help with?"));
        // A bare input string normalizes to an input_text item, which carries no `content`.
        let msg = IMessage { content: json!([{"type": "input_text", "text": "Hello!"}]), ..Default::default() };
        assert_eq!(detect_simple_greeting_response(&msg), None);
        let msg = IMessage { content: json!([{"role": "user", "content": "hello world"}]), ..Default::default() };
        assert_eq!(detect_simple_greeting_response(&msg), None);
        let msg = IMessage { content: json!("hey"), ..Default::default() };
        assert_eq!(detect_simple_greeting_response(&msg), None);
    }

    #[test]
    fn responses_extract() {
        let mut body = json!({"model": " gpt-5 ", "input": "hi", "temperature": 0.2, "reasoning_effort": "low", "stream": true});
        let r = extract_responses_request_body(&mut body).unwrap();
        assert_eq!(r.model_id, "gpt-5");
        assert!(r.stream);
        assert_eq!(r.message.temperature, None);
        assert_eq!(r.message.reasoning, Some(json!("low")));
        assert_eq!(r.message.content, json!([{"type": "input_text", "text": "hi"}]));
        let mut body = json!({"model": "x"});
        assert_eq!(extract_responses_request_body(&mut body).err().unwrap().to_string(), "input is required for the responses API.");
        let mut body = json!({"model": "x", "input": 3});
        assert_eq!(extract_responses_request_body(&mut body).err().unwrap().to_string(), "input must be a string, array, or object.");
    }
}
