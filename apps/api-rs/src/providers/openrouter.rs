//! Port of `apps/api/providers/openrouter.ts`.
//!
//! `OpenRouterAI` posts OpenAI-style chat completions to OpenRouter (or any
//! OpenAI-compatible endpoint given as `endpoint_url`), with the `HTTP-Referer` /
//! `X-Title` attribution headers (`options` or `OPENROUTER_REFERRER` / `OPENROUTER_TITLE`).
//! It normalizes messages (Responses-API input conversion, text-part flattening, flat
//! tool definitions, `tool_choice` by name, `tool_choice` relaxed to `auto` for thinking
//! models), inlines remote `image_url`s as data URLs through the SSRF-guarded image
//! fetcher, and maps responses (text, image/audio media parts, reasoning, usage,
//! tool calls, finish reason). Errors become `OpenRouter API call failed: ...` with the
//! TS metadata fields (`status`, `statusCode`, `code`, `reason`, `failureOrigin`,
//! `retryable`, `providerSwitchWorthless`, `requestRetryWorthless`,
//! `providerIncompatible`, `__providerUniqueLogged`) as a [`DetailedError`].
//!
//! Timeouts: `OPENROUTER_TIMEOUT_MS` (default `UPSTREAM_TIMEOUT_MS`, default 30s; `0`
//! disables) bounds the time to response headers and every gap between body chunks
//! (axios' socket timeout); a slow but steady stream is never cut off.
//!
//! `send_message_stream` sends the request before returning, so HTTP errors come back as
//! `Err` (wrapped like the TS catch); body errors are yielded as the last item.
//!
//! Fixes:
//! - Streaming split every network chunk on `\n` without carrying partial lines over, so
//!   an SSE event cut across two TCP reads was dropped (lost tokens / tool-call deltas),
//!   and multi-byte UTF-8 characters split across reads were corrupted. Lines are now
//!   buffered across chunks (bounded by `PROVIDER_MAX_RESPONSE_BYTES`) and decoded whole.
//!   A trailing `\r` (CRLF framing) is stripped, so `data: [DONE]\r` ends the stream with
//!   the final chunk instead of being skipped.
//! - Streaming HTTP errors were reported as `Request failed with status code N`, because
//!   axios hands a stream (not the body) for `responseType: 'stream'`; the upstream error
//!   body is now read (capped at 64 KiB), so the real message reaches the client and the
//!   tool-use / billing classifiers.
//! - Remote images are fetched with `modules::image_fetch` (connect-time DNS rebinding
//!   protection, IPv6/NAT64/6to4/Teredo private ranges, capped redirects and size), and at
//!   most 8 at a time instead of one after another. The TS copy had its own weaker check.
//! - Response bodies are size-capped and read with an idle timeout.
//! - The caller's message is no longer mutated (the TS rewrote `message.messages`
//!   image parts in place).
//! - A non-string `error.message` in an error body no longer crashes with a `TypeError`
//!   (`message.toLowerCase`); it is stringified.

use std::collections::VecDeque;

use anyhow::Result;
use futures::StreamExt;
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{json, Map, Value};

use crate::modules::error_classification::{js_trim, DetailedError};
use crate::modules::error_logger::{spawn_log_unique_provider_error, ProviderErrorLogContext};
use crate::modules::http::http_client;
use crate::modules::image_fetch::{fetch_image_as_data_url, ImageFetchConfig};
use crate::modules::token_estimation::{js_json_stringify, js_len, js_slice_prefix, read_env_bool, read_env_csv, read_env_number};
use crate::providers::gemini::upstream::{
    next_chunk, read_body_limited, read_error_text, send_with_header_timeout, BodyError, LineSplitter, SendError, MAX_RESPONSE_BYTES,
};
use crate::providers::gemini::{gp, num, set, trimmed_str};
use crate::providers::interfaces::{
    AiProvider, IMessage, ProviderChunkStream, ProviderResponse, ProviderStreamChunk, ProviderStreamPassthrough, ProviderUsage,
    StreamPassthroughMode,
};
use crate::support::js::{js_number, js_string, now_ms, truthy};

/// Default OpenRouter chat completions endpoint.
pub const OPENROUTER_DEFAULT_ENDPOINT: &str = "https://openrouter.ai/api/v1/chat/completions";
const DEFAULT_IMAGE_USER_AGENT: &str =
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36";
const IMAGE_INLINE_CONCURRENCY: usize = 8;

/// `OpenRouterOptions`
#[derive(Debug, Clone, Default)]
pub struct OpenRouterOptions {
    pub referer: Option<String>,
    pub title: Option<String>,
}

// ---------------------------------------------------------------------------
// Regexes
// ---------------------------------------------------------------------------

macro_rules! re {
    ($name:ident, $pat:expr) => {
        static $name: Lazy<Regex> = Lazy::new(|| Regex::new($pat).unwrap());
    };
}

re!(RE_PROVIDER_AVAILABILITY, r#"(?i)no endpoints found that support (tool use|the tool|the provided ['"]tool_choice['"] value)|no allowed providers are available for the selected model|no providers? available|provider routing"#);
re!(RE_TOOL_GOVERNANCE, r"(?i)beta access|invalid argument|not supported|unsupported");
re!(RE_CRED_OR_QUOTA_A, r"(?i)unauthorized|invalid api key|invalid_api_key|incorrect api key|authentication failed|forbidden|insufficient credits|quota exceeded|billing|payment required");
re!(RE_CRED_OR_QUOTA_B, r"(?i)quota exceeded|insufficient credits|insufficient balance|payment required|billing|credits required|key_no_quota|no credits");
re!(RE_AUTH_INVALID, r"(?i)unauthorized|invalid api key|invalid_api_key|incorrect api key|authentication");
re!(RE_BILLING_EXHAUSTED, r"(?i)quota exceeded|insufficient credits|payment required|billing|credits required|key_no_quota");
re!(RE_NO_QUOTA, r"(?i)quota exceeded|insufficient credits|payment required|billing|credits? exhausted|no credits|balance");
re!(RE_INVALID_KEY, r"(?i)unauthorized|invalid api key|invalid_api_key|incorrect api key");
re!(RE_QUOTA_SHORT, r"(?i)quota exceeded|insufficient credits|payment required|billing");
re!(RE_TOOL_USE_UNSUPPORTED, r"(?i)no endpoints found that support tool use");
re!(RE_GOVERNANCE_BLOCKED, r"(?i)quota exceeded|insufficient credits|payment required|billing|credits? required|no allowed providers are available");

// ---------------------------------------------------------------------------
// JS helpers
// ---------------------------------------------------------------------------

/// `x && typeof x === 'object'` (arrays included).
fn is_obj(v: &Value) -> bool {
    v.is_object() || v.is_array()
}

/// `a ?? b ?? ...` (first present, non-null value).
fn nullish<'a>(candidates: &[Option<&'a Value>]) -> Option<&'a Value> {
    candidates.iter().flatten().find(|v| !v.is_null()).copied()
}

/// `a || b || ...` (first truthy value).
fn or_chain<'a>(candidates: &[Option<&'a Value>]) -> Option<&'a Value> {
    candidates.iter().flatten().find(|v| truthy(Some(v))).copied()
}

fn non_empty_str(v: Option<&Value>) -> Option<&str> {
    v.and_then(Value::as_str).filter(|s| !s.is_empty())
}

/// `isOpenRouterToolUseUnsupportedError(error)` over the axios-shaped error value.
fn is_open_router_tool_use_unsupported_error(error: &Value) -> bool {
    let status = gp(error, &["response", "status"]).and_then(Value::as_f64);
    let message = or_chain(&[
        gp(error, &["response", "data", "error", "message"]),
        gp(error, &["response", "data", "message"]),
        error.get("message"),
    ])
    .map(js_string)
    .unwrap_or_default();
    let lower = message.to_lowercase();
    let is_tool_request = ["tool use", "tool_choice", "client-side tools", "function calling", "tools for multi-agent models", "[probe:tool_calling]"]
        .iter()
        .any(|n| lower.contains(n));
    let is_availability = RE_PROVIDER_AVAILABILITY.is_match(&message);
    let is_tool_governance = is_tool_request && RE_TOOL_GOVERNANCE.is_match(&lower);
    let s = |codes: &[f64]| status.map(|x| codes.contains(&x)).unwrap_or(false);
    (s(&[400.0, 404.0, 422.0]) && is_tool_request) || (s(&[400.0, 422.0]) && is_tool_governance) || (s(&[400.0, 404.0]) && is_availability)
}

/// `extractErrorMessage(error, fallback)`
fn extract_error_message(error: &Value, fallback: &str) -> String {
    let status = gp(error, &["response", "status"]).filter(|s| truthy(Some(s)));
    let data = gp(error, &["response", "data"]).filter(|d| truthy(Some(d)));
    let mut message = String::new();
    if let Some(data) = data {
        match data {
            Value::String(s) => message = s.clone(),
            _ => match data.get("error") {
                Some(Value::String(s)) => message = s.clone(),
                Some(e) if truthy(Some(e)) && is_obj(e) => {
                    message = match or_chain(&[e.get("message"), e.get("error")]) {
                        Some(v) => js_string(v),
                        None => js_json_stringify(e),
                    }
                }
                _ => {
                    if let Some(Value::String(s)) = data.get("message") {
                        message = s.clone();
                    }
                }
            },
        }
    }
    if message.is_empty() {
        message = or_chain(&[error.get("message")]).map(js_string).unwrap_or_else(|| fallback.to_string());
    }
    if let Some(data) = data.filter(|d| is_obj(d)) {
        if message.to_lowercase().contains("provider returned error") {
            if let Some(metadata) = gp(data, &["error", "metadata"]).filter(|m| truthy(Some(m)) && is_obj(m)) {
                let provider = or_chain(&[metadata.get("provider"), metadata.get("provider_name"), metadata.get("provider_id")]);
                let raw = or_chain(&[metadata.get("raw"), metadata.get("response"), metadata.get("body"), metadata.get("provider_response")]);
                let raw_text = match raw {
                    Some(Value::String(s)) => s.clone(),
                    Some(v) => js_json_stringify(v),
                    None => String::new(),
                };
                let trimmed = if js_len(&raw_text) > 500 { format!("{}...", js_slice_prefix(&raw_text, 500)) } else { raw_text };
                let mut parts = Vec::new();
                if let Some(p) = provider {
                    parts.push(format!("provider={}", js_string(p)));
                }
                if !trimmed.is_empty() {
                    parts.push(format!("detail={trimmed}"));
                }
                if !parts.is_empty() {
                    message = format!("{message} ({})", parts.join(", "));
                }
            }
        }
    }
    if let Some(s) = status {
        message = format!("{message} (status {})", js_string(s));
    }
    message
}

fn normalize_mime_type(raw: Option<&Value>, kind: &str, fallback_subtype: &str) -> String {
    let value = trimmed_str(raw);
    if value.is_empty() {
        return format!("{kind}/{fallback_subtype}");
    }
    if value.contains('/') {
        return value;
    }
    format!("{kind}/{value}")
}

/// `extractImageFromPart(part)`
fn extract_image_from_part(part: &Value) -> Option<String> {
    if !is_obj(part) {
        return None;
    }
    let direct = nullish(&[gp(part, &["image_url", "url"]), part.get("image_url"), part.get("url"), gp(part, &["image", "url"])]);
    if let Some(s) = non_empty_str(direct) {
        return Some(s.to_string());
    }
    let image_obj = nullish(&[part.get("image"), part.get("output_image")]);
    let io = |k: &str| image_obj.and_then(|o| o.get(k));
    let b64 = or_chain(&[part.get("b64_json"), part.get("image_base64"), io("b64_json"), io("data"), io("base64")]);
    if let Some(b64) = non_empty_str(b64) {
        let mime_raw = or_chain(&[part.get("mime_type"), part.get("mimeType"), part.get("format"), io("mime_type"), io("mimeType"), io("format")]);
        return Some(format!("data:{};base64,{b64}", normalize_mime_type(mime_raw, "image", "png")));
    }
    let fallback = nullish(&[image_obj.and_then(|o| gp(o, &["image_url", "url"])), io("url")]);
    non_empty_str(fallback).map(str::to_string)
}

/// `extractAudioFromPart(part)`
fn extract_audio_from_part(part: &Value) -> Option<String> {
    if !is_obj(part) {
        return None;
    }
    let audio_obj = nullish(&[part.get("audio"), part.get("output_audio"), part.get("audio_output")]);
    let ao = |k: &str| audio_obj.and_then(|o| o.get(k));
    let data = or_chain(&[ao("data"), ao("b64_json"), ao("base64"), part.get("audio_data"), part.get("audio_base64")]);
    if let Some(data) = non_empty_str(data) {
        let mime_raw = or_chain(&[ao("mime_type"), ao("mimeType"), ao("format"), part.get("mime_type"), part.get("mimeType"), part.get("format")]);
        return Some(format!("data:{};base64,{data}", normalize_mime_type(mime_raw, "audio", "wav")));
    }
    let direct = nullish(&[ao("url"), audio_obj.and_then(|o| gp(o, &["audio_url", "url"])), part.get("audio_url")]);
    non_empty_str(direct).map(str::to_string)
}

/// `extractMediaFromMessage(message)`
fn extract_media_from_message(message: Option<&Value>) -> Option<String> {
    let message = message.filter(|m| is_obj(m))?;
    let audio_src = nullish(&[message.get("audio")]).unwrap_or(message);
    if let Some(a) = extract_audio_from_part(audio_src) {
        return Some(a);
    }
    match message.get("content") {
        Some(Value::Array(parts)) => {
            for part in parts {
                if let Some(i) = extract_image_from_part(part) {
                    return Some(i);
                }
                if let Some(a) = extract_audio_from_part(part) {
                    return Some(a);
                }
            }
        }
        Some(c @ Value::Object(_)) => {
            if let Some(i) = extract_image_from_part(c) {
                return Some(i);
            }
            if let Some(a) = extract_audio_from_part(c) {
                return Some(a);
            }
        }
        _ => {}
    }
    None
}

/// `normalizeContent(val)`
fn normalize_content(val: Option<&Value>) -> String {
    let Some(val) = val else { return String::new() };
    match val {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        Value::Array(parts) => {
            for part in parts {
                match part.get("type").and_then(Value::as_str) {
                    Some("image_url") => {
                        if let Some(u) = gp(part, &["image_url", "url"]).filter(|u| truthy(Some(u))) {
                            return js_string(u);
                        }
                    }
                    Some("text") | Some("input_text") => {
                        if let Some(Value::String(t)) = part.get("text") {
                            return t.clone();
                        }
                    }
                    Some("output_text") => {
                        if let Some(Value::String(t)) = part.get("output_text") {
                            return t.clone();
                        }
                    }
                    _ => {}
                }
            }
            js_json_stringify(val)
        }
        Value::Object(o) => {
            for k in ["text", "transcript", "output_text"] {
                if let Some(Value::String(s)) = o.get(k) {
                    return s.clone();
                }
            }
            js_json_stringify(val)
        }
        other => js_string(other),
    }
}

/// `extractReasoning(val)`
fn extract_reasoning(val: Option<&Value>) -> Option<String> {
    let non_empty = |s: &str| {
        let t = js_trim(s);
        if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        }
    };
    match val? {
        Value::String(s) => non_empty(s),
        Value::Array(items) => {
            let joined: String = items.iter().filter_map(|e| extract_reasoning(Some(e))).collect();
            if joined.is_empty() {
                None
            } else {
                Some(joined)
            }
        }
        Value::Object(o) => {
            for k in ["text", "reasoning", "reasoning_content"] {
                if let Some(Value::String(s)) = o.get(k) {
                    return non_empty(s);
                }
            }
            None
        }
        _ => None,
    }
}

/// `normalizeMessageContent(content)`
fn normalize_message_content(content: &Value) -> Value {
    let Value::Array(parts) = content else { return content.clone() };
    let mut texts = Vec::new();
    for part in parts {
        let t = part.get("type").and_then(Value::as_str);
        let text = part.get("text").and_then(Value::as_str);
        match (t, text) {
            (Some("output_text"), Some(s)) | (Some("text"), Some(s)) | (Some("input_text"), Some(s)) => texts.push(s.to_string()),
            (Some("output_text"), None) => match part.get("output_text").and_then(Value::as_str) {
                Some(s) => texts.push(s.to_string()),
                None => return content.clone(),
            },
            _ => return content.clone(),
        }
    }
    if texts.is_empty() {
        content.clone()
    } else {
        Value::String(texts.join("\n"))
    }
}

/// `normalizeResponsesToolCalls(toolCalls)`
fn normalize_responses_tool_calls(tool_calls: Option<&Value>) -> Option<Vec<Value>> {
    let Some(Value::Array(calls)) = tool_calls else { return None };
    let now = now_ms();
    let normalized: Vec<Value> = calls
        .iter()
        .enumerate()
        .filter_map(|(index, tc)| {
            if !is_obj(tc) {
                return None;
            }
            if tc.get("type").and_then(Value::as_str) == Some("function") && tc.get("function").map(|f| truthy(Some(f)) && is_obj(f)).unwrap_or(false) {
                return Some(tc.clone());
            }
            let name = {
                let f = trimmed_str(gp(tc, &["function", "name"]));
                if f.is_empty() {
                    trimmed_str(tc.get("name"))
                } else {
                    f
                }
            };
            if name.is_empty() {
                return None;
            }
            let id = ["call_id", "tool_call_id", "id"]
                .iter()
                .map(|k| trimmed_str(tc.get(*k)))
                .find(|s| !s.is_empty())
                .unwrap_or_else(|| format!("call_{now}_{index}"));
            let empty = json!({});
            let args_source = nullish(&[gp(tc, &["function", "arguments"]), tc.get("arguments"), gp(tc, &["tool", "arguments"]), gp(tc, &["tool_call", "arguments"])])
                .unwrap_or(&empty);
            let args = match args_source {
                Value::String(s) => s.clone(),
                other => js_json_stringify(other),
            };
            Some(json!({ "id": id, "type": "function", "function": { "name": name, "arguments": args } }))
        })
        .collect();
    if normalized.is_empty() {
        None
    } else {
        Some(normalized)
    }
}

/// `extractResponsesToolCallsFromContent(content)`
fn extract_responses_tool_calls_from_content(content: Option<&Value>) -> Option<Vec<Value>> {
    let Some(Value::Array(parts)) = content else { return None };
    let mut aggregated = Vec::new();
    for part in parts {
        if !is_obj(part) {
            continue;
        }
        if part.get("type").and_then(Value::as_str) == Some("tool_calls") {
            if let Some(Value::Array(tcs)) = part.get("tool_calls") {
                aggregated.extend(tcs.iter().cloned());
                continue;
            }
        }
        if let Some(nested @ Value::Array(_)) = part.get("content") {
            if let Some(n) = extract_responses_tool_calls_from_content(Some(nested)) {
                aggregated.extend(n);
            }
        }
    }
    normalize_responses_tool_calls(Some(&Value::Array(aggregated)))
}

/// `normalizeResponsesChatContent(content)`
fn normalize_responses_chat_content(content: Option<&Value>) -> Value {
    if let Some(Value::Array(parts)) = content {
        let mut out: Vec<Value> = Vec::new();
        for part in parts {
            if let Value::String(s) = part {
                out.push(json!({ "type": "text", "text": s }));
                continue;
            }
            if !is_obj(part) {
                continue;
            }
            if let Some(nested @ Value::Array(_)) = part.get("content") {
                match normalize_responses_chat_content(Some(nested)) {
                    Value::Array(n) => out.extend(n),
                    Value::String(s) if !js_trim(&s).is_empty() => out.push(json!({ "type": "text", "text": s })),
                    _ => {}
                }
                continue;
            }
            let ty = or_chain(&[part.get("type")]).map(js_string).unwrap_or_default().to_lowercase();
            match ty.as_str() {
                "text" | "input_text" => {
                    if let Some(Value::String(t)) = part.get("text") {
                        out.push(json!({ "type": "text", "text": t }));
                    }
                }
                "output_text" => {
                    let text = part.get("text").and_then(Value::as_str).or_else(|| part.get("output_text").and_then(Value::as_str)).unwrap_or("");
                    if !text.is_empty() {
                        out.push(json!({ "type": "text", "text": text }));
                    }
                }
                "image_url" => {
                    let image_url = match part.get("image_url") {
                        Some(Value::String(s)) => Some(json!({ "url": s })),
                        other => other.cloned(),
                    };
                    if let Some(iu) = image_url.filter(|iu| truthy(iu.get("url"))) {
                        out.push(json!({ "type": "image_url", "image_url": iu }));
                    }
                }
                "input_image" => {
                    let image_url = match part.get("image_url") {
                        Some(Value::String(s)) => Some(json!({ "url": s })),
                        Some(raw) if truthy(raw.get("url")) => Some(raw.clone()),
                        _ => None,
                    };
                    if let Some(iu) = image_url.filter(|iu| truthy(iu.get("url"))) {
                        out.push(json!({ "type": "image_url", "image_url": iu }));
                    }
                }
                _ => {}
            }
        }
        if !out.is_empty() {
            return Value::Array(out);
        }
    }
    if let Some(c) = content.filter(|c| is_obj(c)) {
        if let Some(inner @ Value::Array(_)) = c.get("content") {
            return normalize_responses_chat_content(Some(inner));
        }
    }
    Value::String(normalize_content(content))
}

/// `convertResponsesInputToChatMessages(rawInput)`
fn convert_responses_input_to_chat_messages(raw_input: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let mut buffered: Vec<Value> = Vec::new();
    fn flush(out: &mut Vec<Value>, buffered: &mut Vec<Value>) {
        if buffered.is_empty() {
            return;
        }
        out.push(json!({ "role": "user", "content": std::mem::take(buffered) }));
    }
    fn buffer(buffered: &mut Vec<Value>, normalized: Value) {
        match normalized {
            Value::Array(parts) => buffered.extend(parts),
            Value::String(s) if !js_trim(&s).is_empty() => buffered.push(json!({ "type": "text", "text": s })),
            _ => {}
        }
    }
    for entry in raw_input {
        if !is_obj(entry) {
            buffer(&mut buffered, normalize_responses_chat_content(Some(entry)));
            continue;
        }
        let entry_role = entry.get("role").and_then(Value::as_str).map(|r| js_trim(r).to_lowercase()).unwrap_or_default();
        let entry_type = or_chain(&[entry.get("type")]).map(js_string).unwrap_or_default().to_lowercase();
        let name = trimmed_str(entry.get("name"));

        if !entry_role.is_empty() {
            flush(&mut out, &mut buffered);
            if entry_role == "tool" || entry_role == "function" {
                let id = ["tool_call_id", "call_id"].iter().map(|k| trimmed_str(entry.get(*k))).find(|s| !s.is_empty());
                let src = if entry.get("output").is_some() { entry.get("output") } else { entry.get("content") };
                let mut m = Map::new();
                m.insert("role".into(), json!("tool"));
                m.insert("content".into(), normalize_responses_chat_content(src));
                if let Some(id) = id {
                    m.insert("tool_call_id".into(), json!(id));
                }
                if !name.is_empty() {
                    m.insert("name".into(), json!(name));
                }
                out.push(Value::Object(m));
                continue;
            }
            let tool_calls = normalize_responses_tool_calls(entry.get("tool_calls")).or_else(|| extract_responses_tool_calls_from_content(entry.get("content")));
            let mut m = Map::new();
            m.insert("role".into(), json!(entry_role));
            m.insert("content".into(), normalize_responses_chat_content(entry.get("content")));
            if let Some(tc) = tool_calls {
                m.insert("tool_calls".into(), Value::Array(tc));
            }
            if !name.is_empty() {
                m.insert("name".into(), json!(name));
            }
            out.push(Value::Object(m));
            continue;
        }

        match entry_type.as_str() {
            "message" => {
                flush(&mut out, &mut buffered);
                let tool_calls = extract_responses_tool_calls_from_content(entry.get("content"));
                let mut m = Map::new();
                // `entry.role` is empty or blank here, so the TS always picked 'assistant'.
                m.insert("role".into(), json!("assistant"));
                m.insert("content".into(), normalize_responses_chat_content(entry.get("content")));
                if let Some(tc) = tool_calls {
                    m.insert("tool_calls".into(), Value::Array(tc));
                }
                out.push(Value::Object(m));
            }
            "function_call" => {
                flush(&mut out, &mut buffered);
                if let Some(tc) = normalize_responses_tool_calls(Some(&Value::Array(vec![entry.clone()]))) {
                    out.push(json!({ "role": "assistant", "content": "", "tool_calls": tc }));
                }
            }
            "function_call_output" => {
                flush(&mut out, &mut buffered);
                let id = ["call_id", "tool_call_id"].iter().map(|k| trimmed_str(entry.get(*k))).find(|s| !s.is_empty());
                let mut m = Map::new();
                m.insert("role".into(), json!("tool"));
                m.insert("content".into(), normalize_responses_chat_content(entry.get("output")));
                if let Some(id) = id {
                    m.insert("tool_call_id".into(), json!(id));
                }
                out.push(Value::Object(m));
            }
            "reasoning" => {}
            _ => buffer(&mut buffered, normalize_responses_chat_content(Some(entry))),
        }
    }
    flush(&mut out, &mut buffered);
    out
}

/// `normalizeChatTools(tools)`
fn normalize_chat_tools(tools: &[Value]) -> Vec<Value> {
    tools
        .iter()
        .map(|tool| {
            if !is_obj(tool) {
                return tool.clone();
            }
            if tool.get("function").map(|f| truthy(Some(f)) && is_obj(f)).unwrap_or(false) {
                return tool.clone();
            }
            let Some(name) = tool.get("name").filter(|n| truthy(Some(n))) else { return tool.clone() };
            let mut func = Map::new();
            func.insert("name".into(), name.clone());
            if let Some(d) = tool.get("description").filter(|d| truthy(Some(d))) {
                func.insert("description".into(), d.clone());
            }
            if let Some(p) = tool.get("parameters").filter(|p| truthy(Some(p))) {
                func.insert("parameters".into(), p.clone());
            }
            if let Some(s) = tool.get("strict") {
                func.insert("strict".into(), s.clone());
            }
            json!({ "type": nullish(&[tool.get("type")]).cloned().unwrap_or(json!("function")), "function": func })
        })
        .collect()
}

/// `normalizeChatToolChoice(toolChoice)`
fn normalize_chat_tool_choice(tc: &Value) -> Value {
    if !tc.is_object() {
        return tc.clone();
    }
    if tc.get("function").map(|f| truthy(Some(f)) && is_obj(f)).unwrap_or(false) {
        return tc.clone();
    }
    if let Some(name) = tc.get("name").filter(|n| truthy(Some(n))) {
        return json!({ "type": nullish(&[tc.get("type")]).cloned().unwrap_or(json!("function")), "function": { "name": name } });
    }
    tc.clone()
}

/// `shouldRelaxToolChoiceForThinkingMode(message)`
fn should_relax_tool_choice_for_thinking_mode(message: &IMessage) -> bool {
    message.model.id.to_lowercase().contains("thinking") || truthy(message.reasoning.as_ref())
}

/// `getSourceMessages(message)`
fn get_source_messages(message: &IMessage) -> Vec<Value> {
    if let Some(ms) = message.messages.as_ref().filter(|m| !m.is_empty()) {
        return ms.iter().map(|m| serde_json::to_value(m).unwrap_or(Value::Null)).collect();
    }
    if message.use_responses_api == Some(true) {
        if let Value::Array(items) = &message.content {
            let converted = convert_responses_input_to_chat_messages(items);
            if !converted.is_empty() {
                return converted;
            }
        }
    }
    let role = message.role.clone().filter(|r| !r.is_empty()).unwrap_or_else(|| "user".into());
    vec![json!({ "role": role, "content": message.content })]
}

/// `buildRequestData(message, stream, sourceMessages)`
fn build_request_data(message: &IMessage, stream: bool, source_messages: &[Value]) -> Value {
    let messages: Vec<Value> = source_messages
        .iter()
        .map(|entry| {
            let role = trimmed_str(entry.get("role"));
            let mut m = Map::new();
            m.insert("role".into(), json!(if role.is_empty() { "user".to_string() } else { role }));
            if let Some(c) = entry.get("content") {
                m.insert("content".into(), normalize_message_content(c));
            }
            if let Some(Value::Array(tc)) = entry.get("tool_calls") {
                if !tc.is_empty() {
                    m.insert("tool_calls".into(), Value::Array(tc.clone()));
                }
            }
            let id = trimmed_str(entry.get("tool_call_id"));
            if !id.is_empty() {
                m.insert("tool_call_id".into(), json!(id));
            }
            let name = trimmed_str(entry.get("name"));
            if !name.is_empty() {
                m.insert("name".into(), json!(name));
            }
            Value::Object(m)
        })
        .collect();
    let mut data = Map::new();
    data.insert("model".into(), json!(message.model.id));
    data.insert("messages".into(), Value::Array(messages));
    data.insert("stream".into(), json!(stream));
    if let Some(m) = &message.modalities {
        data.insert("modalities".into(), json!(m));
    }
    if let Some(a) = message.audio.as_ref().filter(|a| truthy(Some(a))) {
        data.insert("audio".into(), a.clone());
    }
    if let Some(tools) = &message.tools {
        data.insert("tools".into(), Value::Array(normalize_chat_tools(tools)));
    }
    if let Some(tc) = &message.tool_choice {
        let normalized = normalize_chat_tool_choice(tc);
        let relax = should_relax_tool_choice_for_thinking_mode(message)
            && truthy(Some(&normalized))
            && (normalized.as_str() == Some("required") || is_obj(&normalized));
        data.insert("tool_choice".into(), if relax { json!("auto") } else { normalized });
    }
    if let Some(r) = message.reasoning.as_ref().filter(|r| truthy(Some(r))) {
        data.insert("reasoning".into(), r.clone());
    }
    Value::Object(data)
}

/// Image fetch settings read per call, like the TS (`IMAGE_FETCH_*`).
fn image_fetch_config() -> ImageFetchConfig {
    let protocols = read_env_csv("IMAGE_FETCH_ALLOWED_PROTOCOLS")
        .unwrap_or_else(|| vec!["http".into(), "https".into()])
        .into_iter()
        .map(|p| p.to_lowercase())
        .collect();
    ImageFetchConfig {
        allowed_hosts: read_env_csv("IMAGE_FETCH_ALLOWED_HOSTS"),
        allowed_protocols: protocols,
        allow_private: read_env_bool("IMAGE_FETCH_ALLOW_PRIVATE", false),
        forward_auth: false,
        user_agent: Some(std::env::var("IMAGE_FETCH_USER_AGENT").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| DEFAULT_IMAGE_USER_AGENT.into())),
        referer: std::env::var("IMAGE_FETCH_REFERER").ok().filter(|s| !s.is_empty()),
        timeout_ms: read_env_number("IMAGE_FETCH_TIMEOUT_MS", 15_000.0) as u64,
        max_redirects: read_env_number("IMAGE_FETCH_MAX_REDIRECTS", 3.0).min(64.0) as u32,
        max_bytes: read_env_number("IMAGE_FETCH_MAX_BYTES", 8.0 * 1024.0 * 1024.0) as u64,
        log_sensitive_payloads: false,
    }
}

/// `inlineImageUrls(sourceMessages, referer)` — in place on our own copy.
async fn inline_image_urls(source_messages: &mut [Value], referer: Option<&str>) {
    let mut jobs: Vec<(usize, usize, String)> = Vec::new();
    for (mi, msg) in source_messages.iter().enumerate() {
        let Some(Value::Array(parts)) = msg.get("content") else { continue };
        for (pi, part) in parts.iter().enumerate() {
            if !is_obj(part) || part.get("type").and_then(Value::as_str) != Some("image_url") {
                continue;
            }
            let url = match part.get("image_url") {
                Some(Value::String(s)) => Some(s.as_str()),
                Some(o) => o.get("url").and_then(Value::as_str),
                None => None,
            };
            if let Some(u) = url.filter(|u| u.starts_with("http")) {
                jobs.push((mi, pi, u.to_string()));
            }
        }
    }
    if jobs.is_empty() {
        return;
    }
    let config = image_fetch_config();
    let config = &config;
    let results: Vec<(usize, usize, Option<String>)> = futures::stream::iter(jobs.into_iter().map(|(mi, pi, url)| async move {
        let r = fetch_image_as_data_url(&url, None, referer.filter(|r| !r.is_empty()), config).await;
        (mi, pi, r.map(|f| f.data_url))
    }))
    .buffer_unordered(IMAGE_INLINE_CONCURRENCY)
    .collect()
    .await;
    for (mi, pi, data_url) in results {
        let Some(data_url) = data_url else { continue };
        if let Some(part) = source_messages.get_mut(mi).and_then(|m| m.get_mut("content")).and_then(|c| c.get_mut(pi)) {
            let next = match part.get("image_url") {
                Some(Value::Object(o)) => {
                    let mut o = o.clone();
                    o.insert("url".into(), json!(data_url));
                    Value::Object(o)
                }
                _ => json!({ "url": data_url }),
            };
            if let Some(obj) = part.as_object_mut() {
                obj.insert("image_url".into(), next);
            }
        }
    }
}

/// A failed upstream exchange in the axios error shape the TS inspected
/// (`{ message, status, response: { status, data } }`).
fn axios_like_error(message: String, status: Option<u16>, data: Option<Value>) -> Value {
    let mut m = Map::new();
    m.insert("message".into(), json!(message));
    if let Some(s) = status {
        m.insert("status".into(), json!(s));
        let mut r = Map::new();
        r.insert("status".into(), json!(s));
        r.insert("data".into(), data.unwrap_or(Value::String(String::new())));
        m.insert("response".into(), Value::Object(r));
    }
    Value::Object(m)
}

/// axios' `data` for a response body: parsed JSON, else the raw text.
fn axios_data(text: &str) -> Value {
    serde_json::from_str::<Value>(text).unwrap_or_else(|_| Value::String(text.to_string()))
}

fn send_error_value(e: SendError) -> Value {
    match e {
        SendError::Timeout(ms) => axios_like_error(format!("timeout of {ms}ms exceeded"), None, None),
        SendError::Transport(m) => axios_like_error(m, None, None),
    }
}

fn body_error_message(e: BodyError, timeout: u64) -> String {
    match e {
        BodyError::Idle(_) => format!("timeout of {timeout}ms exceeded"),
        other => other.to_string(),
    }
}

/// `OpenRouterAI` provider client.
#[derive(Clone)]
pub struct OpenRouterAI {
    api_key: String,
    endpoint_url: String,
    referer: Option<String>,
    title: Option<String>,
    timeout_override_ms: Option<u64>,
}

impl std::fmt::Debug for OpenRouterAI {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenRouterAI").field("endpoint_url", &self.endpoint_url).finish_non_exhaustive()
    }
}

impl OpenRouterAI {
    /// `new OpenRouterAI(apiKey, endpointUrl?, options?)`
    pub fn new(api_key: &str, endpoint_url: Option<&str>, options: OpenRouterOptions) -> Result<Self> {
        if api_key.is_empty() {
            anyhow::bail!("OpenRouter API key is required");
        }
        let pick = |opt: Option<String>, env_name: &str| opt.filter(|s| !s.is_empty()).or_else(|| std::env::var(env_name).ok().filter(|s| !s.is_empty()));
        Ok(Self {
            api_key: api_key.to_string(),
            endpoint_url: endpoint_url.filter(|u| !u.is_empty()).unwrap_or(OPENROUTER_DEFAULT_ENDPOINT).to_string(),
            referer: pick(options.referer, "OPENROUTER_REFERRER"),
            title: pick(options.title, "OPENROUTER_TITLE"),
            timeout_override_ms: None,
        })
    }

    /// Override `OPENROUTER_TIMEOUT_MS` for this client (`0` disables).
    pub fn with_request_timeout_ms(mut self, ms: u64) -> Self {
        self.timeout_override_ms = Some(ms);
        self
    }

    /// `getRequestTimeoutMs()`
    fn request_timeout_ms(&self) -> u64 {
        if let Some(ms) = self.timeout_override_ms {
            return ms;
        }
        let upstream = read_env_number("UPSTREAM_TIMEOUT_MS", 30_000.0);
        read_env_number("OPENROUTER_TIMEOUT_MS", upstream) as u64
    }

    fn post(&self, data: &Value) -> reqwest::RequestBuilder {
        let mut req = http_client()
            .post(&self.endpoint_url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header(reqwest::header::AUTHORIZATION, format!("Bearer {}", self.api_key));
        if let Some(r) = &self.referer {
            req = req.header("HTTP-Referer", r);
        }
        if let Some(t) = &self.title {
            req = req.header("X-Title", t);
        }
        req.body(js_json_stringify(data))
    }

    async fn prepare(&self, message: &IMessage, stream: bool) -> Value {
        let mut source = get_source_messages(message);
        inline_image_urls(&mut source, message.image_fetch_referer.as_deref()).await;
        build_request_data(message, stream, &source)
    }

    /// Send; non-2xx becomes the axios-shaped error value (body read, capped).
    async fn exchange(&self, data: &Value, timeout: u64) -> std::result::Result<reqwest::Response, Value> {
        let resp = send_with_header_timeout(self.post(data), timeout).await.map_err(send_error_value)?;
        let status = resp.status();
        if status.is_success() {
            return Ok(resp);
        }
        let text = read_error_text(resp, timeout).await;
        Err(axios_like_error(format!("Request failed with status code {}", status.as_u16()), Some(status.as_u16()), Some(axios_data(&text))))
    }

    fn log(&self, operation: &str, model_id: &str, latency: f64, error: &Value) {
        spawn_log_unique_provider_error(ProviderErrorLogContext {
            provider: "openrouter".into(),
            operation: operation.into(),
            model_id: Some(model_id.to_string()),
            endpoint: Some(self.endpoint_url.clone()),
            latency_ms: Some(latency),
            error: error.clone(),
            extra: None,
        });
    }

    /// The `sendMessage` catch block.
    fn wrap_call_error(&self, model_id: &str, error: &Value, start: i64) -> anyhow::Error {
        let latency = (now_ms() - start) as f64;
        self.log("sendMessage", model_id, latency, error);
        let msg = extract_error_message(error, "Unknown OpenRouter error");
        let mut w = DetailedError::new(format!("OpenRouter API call failed: {msg} (latency {latency}ms)"));
        let status = or_chain(&[gp(error, &["response", "status"]), error.get("status")]).map(js_number).unwrap_or(0.0);
        let lower = msg.to_lowercase();
        let tool_unsupported = is_open_router_tool_use_unsupported_error(error);
        let flags = |w: &mut DetailedError| {
            set(w, "retryable", false);
            set(w, "providerSwitchWorthless", true);
            set(w, "requestRetryWorthless", true);
        };
        let cred_or_quota = (!tool_unsupported && ([401.0, 402.0, 403.0].contains(&status) || RE_CRED_OR_QUOTA_A.is_match(&msg)))
            || RE_CRED_OR_QUOTA_B.is_match(&msg);
        if cred_or_quota {
            set(&mut w, "status", 402);
            flags(&mut w);
        }
        if tool_unsupported {
            set(&mut w, "status", 404);
            flags(&mut w);
        }
        if status == 401.0 || RE_AUTH_INVALID.is_match(&msg) {
            set(&mut w, "status", 401);
            flags(&mut w);
            set(&mut w, "reason", "openrouter_auth_invalid");
        } else if status == 402.0 || RE_BILLING_EXHAUSTED.is_match(&msg) {
            set(&mut w, "status", 402);
            flags(&mut w);
            set(&mut w, "reason", "openrouter_billing_exhausted");
        } else if status == 402.0 || RE_NO_QUOTA.is_match(&msg) {
            set(&mut w, "status", 402);
            flags(&mut w);
            set(&mut w, "statusCode", 402);
            set(&mut w, "code", "key_no_quota");
            set(&mut w, "failureOrigin", "provider_quota");
        } else if status == 401.0 || RE_INVALID_KEY.is_match(&msg) {
            set(&mut w, "status", 401);
            set(&mut w, "statusCode", 401);
        }
        if status == 402.0 || RE_BILLING_EXHAUSTED.is_match(&lower) {
            set(&mut w, "status", 402);
            set(&mut w, "statusCode", 402);
            set(&mut w, "code", "key_no_quota");
            set(&mut w, "failureOrigin", "provider_quota");
            flags(&mut w);
        }
        if status == 401.0 || RE_INVALID_KEY.is_match(&msg) {
            set(&mut w, "status", 401);
            set(&mut w, "statusCode", 401);
            set(&mut w, "code", "invalid_api_key");
            set(&mut w, "failureOrigin", "provider_auth");
            flags(&mut w);
        }
        if status == 402.0 || RE_QUOTA_SHORT.is_match(&lower) {
            set(&mut w, "status", 402);
            set(&mut w, "statusCode", 402);
            set(&mut w, "code", "key_no_quota");
            set(&mut w, "failureOrigin", "provider_quota");
            flags(&mut w);
        }
        if RE_TOOL_USE_UNSUPPORTED.is_match(&msg) {
            set(&mut w, "status", 404);
            set(&mut w, "code", "OPENROUTER_TOOL_USE_UNSUPPORTED");
            set(&mut w, "retryable", false);
            set(&mut w, "providerIncompatible", true);
            flags(&mut w);
        }
        if status == 402.0 || RE_GOVERNANCE_BLOCKED.is_match(&msg) {
            set(&mut w, "status", if status != 0.0 && !status.is_nan() { num(status) } else { json!(402) });
            set(&mut w, "code", "OPENROUTER_PROVIDER_GOVERNANCE_BLOCKED");
            set(&mut w, "retryable", false);
            set(&mut w, "failureOrigin", "provider_governance");
            flags(&mut w);
        }
        set(&mut w, "__providerUniqueLogged", true);
        anyhow::Error::new(w)
    }

    /// The `sendMessageStream` catch block.
    fn wrap_stream_error(&self, model_id: &str, error: &Value, start: i64) -> anyhow::Error {
        let latency = (now_ms() - start) as f64;
        self.log("sendMessageStream", model_id, latency, error);
        let msg = extract_error_message(error, "Unknown OpenRouter stream error");
        let mut w = DetailedError::new(format!("OpenRouter API stream call failed: {msg} (latency {latency}ms)"));
        set(&mut w, "__providerUniqueLogged", true);
        if is_open_router_tool_use_unsupported_error(error) {
            set(&mut w, "retryable", false);
            set(&mut w, "failureOrigin", "upstream_provider");
            set(&mut w, "providerSwitchWorthless", true);
            set(&mut w, "requestRetryWorthless", true);
        }
        anyhow::Error::new(w)
    }

    async fn send_message_inner(&self, message: &IMessage, start: i64) -> std::result::Result<ProviderResponse, Value> {
        let data = self.prepare(message, false).await;
        let timeout = self.request_timeout_ms();
        let resp = self.exchange(&data, timeout).await?;
        let bytes = read_body_limited(resp, *MAX_RESPONSE_BYTES, timeout).await.map_err(|e| axios_like_error(body_error_message(e, timeout), None, None))?;
        let latency = (now_ms() - start) as f64;
        let body = axios_data(&String::from_utf8_lossy(&bytes));
        let choice = gp(&body, &["choices"]).and_then(Value::as_array).and_then(|a| a.first());
        let payload = choice.and_then(|c| c.get("message"));
        let media = extract_media_from_message(payload);
        let text = media.unwrap_or_else(|| normalize_content(payload.and_then(|p| p.get("content"))));
        let reasoning = extract_reasoning(nullish(&[
            payload.and_then(|p| p.get("reasoning")),
            payload.and_then(|p| p.get("reasoning_content")),
            payload.and_then(|p| p.get("reasoning_details")),
        ]));
        let usage_n = |k: &str| gp(&body, &["usage", k]).and_then(Value::as_f64);
        Ok(ProviderResponse {
            response: text,
            latency,
            reasoning,
            usage: Some(ProviderUsage { prompt_tokens: usage_n("prompt_tokens"), completion_tokens: usage_n("completion_tokens"), total_tokens: usage_n("total_tokens") }),
            tool_calls: payload.and_then(|p| p.get("tool_calls")).and_then(Value::as_array).cloned(),
            finish_reason: choice.and_then(|c| c.get("finish_reason")).and_then(Value::as_str).map(str::to_string),
            ..Default::default()
        })
    }
}

struct OrStream {
    client: OpenRouterAI,
    model_id: String,
    resp: reqwest::Response,
    splitter: LineSplitter,
    full: String,
    pending: VecDeque<ProviderStreamChunk>,
    done: bool,
    start: i64,
    timeout: u64,
}

impl OrStream {
    /// One SSE line; returns false once `[DONE]` was seen.
    fn process_line(&mut self, line: &str) -> bool {
        let line = line.strip_suffix('\r').unwrap_or(line);
        let Some(payload) = line.strip_prefix("data: ") else { return true };
        if payload == "[DONE]" {
            self.pending.push_back(ProviderStreamChunk {
                chunk: String::new(),
                latency: (now_ms() - self.start) as f64,
                response: self.full.clone(),
                anystream: Value::Null,
                ..Default::default()
            });
            return false;
        }
        let Ok(parsed) = serde_json::from_str::<Value>(payload) else { return true };
        let choice = gp(&parsed, &["choices"]).and_then(Value::as_array).and_then(|a| a.first());
        let delta = choice.and_then(|c| c.get("delta"));
        let message = choice.and_then(|c| c.get("message"));
        let d = |k: &str| delta.and_then(|x| x.get(k));
        let m = |k: &str| message.and_then(|x| x.get(k));
        let media = extract_media_from_message(delta).or_else(|| extract_media_from_message(message));
        let reasoning = extract_reasoning(nullish(&[d("reasoning"), d("reasoning_content"), d("reasoning_details"), m("reasoning"), m("reasoning_content"), m("reasoning_details")]));
        let chunk = media.unwrap_or_else(|| {
            normalize_content(nullish(&[d("content"), d("text"), d("transcript"), delta.and_then(|x| gp(x, &["audio", "transcript"]))]))
        });
        self.full.push_str(&chunk);
        let tool_calls = d("tool_calls").and_then(Value::as_array).cloned();
        let finish_reason = choice.and_then(|c| c.get("finish_reason")).and_then(Value::as_str).map(str::to_string);
        self.pending.push_back(ProviderStreamChunk {
            chunk,
            latency: (now_ms() - self.start) as f64,
            response: self.full.clone(),
            reasoning,
            tool_calls,
            finish_reason,
            anystream: parsed,
            response_id: None,
        });
        true
    }

    fn fail(&mut self, message: String) -> anyhow::Error {
        self.done = true;
        self.client.wrap_stream_error(&self.model_id, &axios_like_error(message, None, None), self.start)
    }

    async fn next_item(&mut self) -> Option<Result<ProviderStreamChunk>> {
        loop {
            if let Some(item) = self.pending.pop_front() {
                return Some(Ok(item));
            }
            if self.done {
                return None;
            }
            match next_chunk(&mut self.resp, self.timeout).await {
                Err(e) => {
                    let msg = body_error_message(e, self.timeout);
                    return Some(Err(self.fail(msg)));
                }
                Ok(None) => self.done = true,
                Ok(Some(bytes)) => match self.splitter.feed(&bytes) {
                    Err(e) => return Some(Err(self.fail(e.to_string()))),
                    Ok(lines) => {
                        for line in lines {
                            if !self.process_line(&line) {
                                self.done = true;
                                break;
                            }
                        }
                    }
                },
            }
        }
    }
}

#[async_trait::async_trait]
impl AiProvider for OpenRouterAI {
    /// `sendMessage(message)`
    async fn send_message(&self, message: &IMessage) -> Result<ProviderResponse> {
        let start = now_ms();
        match self.send_message_inner(message, start).await {
            Ok(r) => Ok(r),
            Err(error) => Err(self.wrap_call_error(&message.model.id, &error, start)),
        }
    }

    fn supports_streaming(&self) -> bool {
        true
    }

    /// `sendMessageStream(message)`
    async fn send_message_stream(&self, message: &IMessage) -> Result<ProviderChunkStream> {
        let start = now_ms();
        let data = self.prepare(message, true).await;
        let timeout = self.request_timeout_ms();
        let resp = match self.exchange(&data, timeout).await {
            Ok(r) => r,
            Err(e) => return Err(self.wrap_stream_error(&message.model.id, &e, start)),
        };
        let state = OrStream {
            client: self.clone(),
            model_id: message.model.id.clone(),
            resp,
            splitter: LineSplitter::new(*MAX_RESPONSE_BYTES),
            full: String::new(),
            pending: VecDeque::new(),
            done: false,
            start,
            timeout,
        };
        Ok(futures::stream::unfold(state, |mut st| async move { st.next_item().await.map(|i| (i, st)) }).boxed())
    }

    fn supports_passthrough(&self) -> bool {
        true
    }

    /// `createPassthroughStream(message)`: the raw upstream SSE response. A non-2xx
    /// answer fails with `Request failed with status code N` and `status` /
    /// `response.{status,data}` fields (the TS let the axios error propagate). The
    /// caller owns idle timeouts while relaying the body.
    async fn create_passthrough_stream(&self, message: &IMessage) -> Result<Option<ProviderStreamPassthrough>> {
        let data = self.prepare(message, true).await;
        let timeout = self.request_timeout_ms();
        match self.exchange(&data, timeout).await {
            Ok(upstream) => Ok(Some(ProviderStreamPassthrough { upstream, mode: StreamPassthroughMode::OpenAiChatSse })),
            Err(e) => {
                let mut d = DetailedError::new(e.get("message").map(js_string).unwrap_or_default());
                if let Value::Object(fields) = e {
                    for (k, v) in fields {
                        if k != "message" {
                            d.fields.insert(k, v);
                        }
                    }
                }
                Err(anyhow::Error::new(d))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(v: Value) -> IMessage {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn error_message_extraction() {
        let e = axios_like_error(
            "Request failed with status code 429".into(),
            Some(429),
            Some(json!({"error": {"message": "Provider returned error", "code": 429, "metadata": {"raw": "x".repeat(600), "provider_name": "Foo"}}})),
        );
        let m = extract_error_message(&e, "fb");
        assert!(m.starts_with("Provider returned error (provider=Foo, detail=xxxx"));
        assert!(m.ends_with("...) (status 429)"));
        let e = axios_like_error("Request failed with status code 500".into(), Some(500), Some(json!("oops")));
        assert_eq!(extract_error_message(&e, "fb"), "oops (status 500)");
        let e = axios_like_error("boom".into(), None, None);
        assert_eq!(extract_error_message(&e, "fb"), "boom");
        let e = axios_like_error("x".into(), Some(400), Some(json!({"error": {"message": {"nested": 1}}})));
        assert_eq!(extract_error_message(&e, "fb"), "[object Object] (status 400)");
    }

    #[test]
    fn tool_use_unsupported_detection() {
        let e = axios_like_error("x".into(), Some(404), Some(json!({"error": {"message": "No endpoints found that support tool use."}})));
        assert!(is_open_router_tool_use_unsupported_error(&e));
        let e = axios_like_error("x".into(), Some(500), Some(json!({"error": {"message": "No endpoints found that support tool use."}})));
        assert!(!is_open_router_tool_use_unsupported_error(&e));
    }

    #[test]
    fn request_data_normalization() {
        let m = msg(json!({
            "model": {"id": "deepseek/deepseek-r1-thinking"},
            "content": "",
            "messages": [
                {"role": " user ", "content": [{"type": "text", "text": "a"}, {"type": "input_text", "text": "b"}]},
                {"role": "", "content": [{"type": "image_url", "image_url": {"url": "data:x"}}]},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}], "name": " bob "},
                {"role": "tool", "content": "r", "tool_call_id": " 1 "}
            ],
            "tools": [{"name": "f", "description": "d", "parameters": {"type": "object"}, "strict": null}, {"type": "function", "function": {"name": "g"}}, "weird"],
            "tool_choice": {"name": "f"}
        }));
        let data = build_request_data(&m, false, &get_source_messages(&m));
        assert_eq!(
            data,
            json!({
                "model": "deepseek/deepseek-r1-thinking",
                "messages": [
                    {"role": "user", "content": "a\nb"},
                    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:x"}}]},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}], "name": "bob"},
                    {"role": "tool", "content": "r", "tool_call_id": "1"}
                ],
                "stream": false,
                "tools": [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}, "strict": null}}, {"type": "function", "function": {"name": "g"}}, "weird"],
                "tool_choice": "auto"
            })
        );
    }

    #[test]
    fn responses_input_conversion() {
        let input = vec![
            json!("hello"),
            json!({"type": "input_text", "text": "loose"}),
            json!({"role": "system", "content": [{"type": "input_text", "text": "sys"}]}),
            json!({"type": "message", "content": [{"type": "output_text", "text": "out"}, {"type": "tool_calls", "tool_calls": [{"call_id": "c1", "name": "f", "arguments": {"a": 1}}]}]}),
            json!({"type": "function_call", "call_id": "c2", "name": "g", "arguments": "{}"}),
            json!({"type": "function_call_output", "call_id": "c2", "output": "res"}),
            json!({"type": "reasoning", "summary": []}),
            json!({"role": "tool", "call_id": "c3", "output": null}),
            json!({"type": "input_image", "image_url": "data:image/png;base64,AA"}),
        ];
        let out = convert_responses_input_to_chat_messages(&input);
        assert_eq!(
            out,
            vec![
                json!({"role": "user", "content": [{"type": "text", "text": "hello"}, {"type": "text", "text": "loose"}]}),
                json!({"role": "system", "content": [{"type": "text", "text": "sys"}]}),
                json!({"role": "assistant", "content": [{"type": "text", "text": "out"}], "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"a\":1}"}}]}),
                json!({"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "g", "arguments": "{}"}}]}),
                json!({"role": "tool", "content": "res", "tool_call_id": "c2"}),
                json!({"role": "tool", "content": "", "tool_call_id": "c3"}),
                json!({"role": "user", "content": [{"type": "text", "text": "{\"type\":\"input_image\",\"image_url\":\"data:image/png;base64,AA\"}"}]}),
            ]
        );
    }

    #[test]
    fn media_and_reasoning_extraction() {
        assert_eq!(
            extract_media_from_message(Some(&json!({"content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}))).as_deref(),
            Some("data:image/png;base64,AA")
        );
        assert_eq!(extract_media_from_message(Some(&json!({"content": [{"b64_json": "QQ", "mime_type": "jpeg"}]}))).as_deref(), Some("data:image/jpeg;base64,QQ"));
        assert_eq!(extract_media_from_message(Some(&json!({"audio": {"audio": {"data": "UklG", "format": "mp3"}}}))).as_deref(), Some("data:audio/mp3;base64,UklG"));
        assert_eq!(extract_media_from_message(Some(&json!({"content": "text"}))), None);
        assert_eq!(extract_reasoning(Some(&json!([{"text": " a "}, "b", {"reasoning": ""}]))).as_deref(), Some("ab"));
        assert_eq!(extract_reasoning(Some(&json!({"text": "  ", "reasoning": "x"}))), None);
        assert_eq!(normalize_content(Some(&json!([{"type": "x"}]))), "[{\"type\":\"x\"}]");
        assert_eq!(normalize_content(Some(&json!(5))), "5");
    }

    #[test]
    fn constructor() {
        assert_eq!(OpenRouterAI::new("", None, Default::default()).unwrap_err().to_string(), "OpenRouter API key is required");
        let c = OpenRouterAI::new("sk-or-secret", None, OpenRouterOptions { referer: Some("https://r".into()), title: Some("T".into()) }).unwrap();
        assert_eq!(c.endpoint_url, OPENROUTER_DEFAULT_ENDPOINT);
        assert_eq!(c.referer.as_deref(), Some("https://r"));
        assert!(!format!("{c:?}").contains("sk-or-secret"));
    }
}
