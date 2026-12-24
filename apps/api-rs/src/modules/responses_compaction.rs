//! Port of `apps/api/modules/responsesCompaction.ts`.
//!
//! Responses API context compaction: summarizes prior input items into a text summary,
//! seals it into an opaque `compaction` item (AES-256-GCM, key = SHA-256 of the secret,
//! token = `b64url(iv).b64url(ciphertext).b64url(tag)`), and expands such items back into
//! a developer message on later requests. Tokens are interchangeable with the TS ones.
//!
//! Fixes:
//! - Decryption requires the full 16-byte GCM tag and a 12-byte IV. Node's `setAuthTag`
//!   accepted truncated tags (down to 4 bytes) since no `authTagLength` was set, which
//!   made forging a compaction token (and so injecting a developer-role message) far
//!   cheaper than 2^128.
//! - A warning is logged once when the built-in development secret is used while
//!   `NODE_ENV=production` (anyone knowing the public default could forge tokens).
//! - UTF-16 truncation never splits a surrogate pair (the TS could emit lone surrogates).

use base64::Engine;
use once_cell::sync::Lazy;
use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM, NONCE_LEN};
use ring::rand::{SecureRandom, SystemRandom};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::modules::token_estimation::{
    js_collapse_whitespace, js_json_stringify, js_len, js_slice_prefix, js_slice_suffix, read_env_number,
};
use crate::support::js::{js_number_str, js_string, truthy};

const TAG_LEN: usize = 16;
const DEV_SECRET: &str = "anygpt-development-responses-compaction-secret";

/// Decoded compaction token payload (`{ v: 1, model?, summary, created_at, source_item_count }`).
#[derive(Debug, Clone, PartialEq)]
pub struct ResponsesCompactionPayload {
    pub model: Option<String>,
    pub summary: String,
    pub created_at: f64,
    pub source_item_count: f64,
}

static SUMMARY_MAX_CHARS: Lazy<usize> =
    Lazy::new(|| read_env_number("RESPONSES_COMPACTION_SUMMARY_MAX_CHARS", 24_000.0).max(1024.0) as usize);
static LINE_MAX_CHARS: Lazy<usize> =
    Lazy::new(|| read_env_number("RESPONSES_COMPACTION_LINE_MAX_CHARS", 1_200.0).max(128.0) as usize);

fn is_boundary_history_item(item: &Value) -> bool {
    let Some(obj) = item.as_object() else { return false };
    let kind = str_or_empty(obj.get("type")).to_lowercase();
    if matches!(
        kind.as_str(),
        "function_call"
            | "function_call_output"
            | "reasoning"
            | "compaction"
            | "computer_call"
            | "mcp_call"
            | "mcp_list_tools"
            | "mcp_approval_request"
            | "tool_search_call"
            | "tool_search_output"
            | "web_search_call"
            | "file_search_call"
    ) {
        return true;
    }
    let role = obj.get("role").and_then(|r| r.as_str()).map(|r| r.to_lowercase()).unwrap_or_default();
    role == "assistant" || role == "tool" || role == "function"
}

/// `String(x || '')`
fn str_or_empty(v: Option<&Value>) -> String {
    if truthy(v) {
        v.map(js_string).unwrap_or_default()
    } else {
        String::new()
    }
}

fn b64url_encode(bytes: &[u8]) -> String {
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(bytes)
}

/// Lenient like Node's `Buffer.from(s, 'base64')`: accepts both alphabets, ignores
/// padding and characters outside the alphabet, drops a dangling final character.
fn b64url_decode(value: &str) -> Vec<u8> {
    let mut cleaned: String = value
        .chars()
        .filter_map(|c| match c {
            '-' => Some('+'),
            '_' => Some('/'),
            'A'..='Z' | 'a'..='z' | '0'..='9' | '+' | '/' => Some(c),
            _ => None,
        })
        .collect();
    if cleaned.len() % 4 == 1 {
        cleaned.pop();
    }
    let engine = base64::engine::GeneralPurpose::new(
        &base64::alphabet::STANDARD,
        base64::engine::GeneralPurposeConfig::new()
            .with_decode_allow_trailing_bits(true)
            .with_decode_padding_mode(base64::engine::DecodePaddingMode::RequireNone),
    );
    engine.decode(cleaned.as_bytes()).unwrap_or_default()
}

fn compaction_secret() -> String {
    if let Some(s) = std::env::var("RESPONSES_COMPACTION_SECRET").ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
        return s;
    }
    if let Some(s) = std::env::var("INTERACTIONS_SIGNING_SECRET").ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
        return s;
    }
    static WARN_ONCE: std::sync::Once = std::sync::Once::new();
    if std::env::var("NODE_ENV").map(|v| v.eq_ignore_ascii_case("production")).unwrap_or(false) {
        WARN_ONCE.call_once(|| {
            tracing::warn!(
                "[ResponsesCompaction] RESPONSES_COMPACTION_SECRET / INTERACTIONS_SIGNING_SECRET is not set; \
                 using the built-in development secret. Compaction tokens can be forged until one is set."
            );
        });
    }
    DEV_SECRET.to_string()
}

fn compaction_key() -> LessSafeKey {
    let digest = Sha256::digest(compaction_secret().as_bytes());
    // A 32-byte key is always valid for AES-256-GCM.
    LessSafeKey::new(UnboundKey::new(&AES_256_GCM, &digest).expect("AES-256 key length"))
}

fn create_compaction_id() -> String {
    format!("cmp_{}", uuid::Uuid::new_v4().simple())
}

fn truncate_str(text: &str) -> String {
    let normalized = js_collapse_whitespace(text);
    if normalized.is_empty() {
        return normalized;
    }
    let max = *LINE_MAX_CHARS;
    if js_len(&normalized) <= max {
        return normalized;
    }
    format!("{}...[truncated]", js_slice_prefix(&normalized, max - 24))
}

/// `stringifyStructuredValue`; `None` is JS `undefined` (`JSON.stringify` -> undefined -> '').
fn stringify_structured_value(value: Option<&Value>) -> String {
    match value {
        None => String::new(),
        Some(Value::String(s)) => truncate_str(s),
        Some(v) => truncate_str(&js_json_stringify(v)),
    }
}

fn extract_block_text(block: &Value) -> Vec<String> {
    let Some(obj) = block.as_object() else { return Vec::new() };
    let kind = str_or_empty(obj.get("type")).to_lowercase();
    if matches!(kind.as_str(), "input_text" | "text" | "output_text") {
        if let Some(t) = obj.get("text").and_then(|t| t.as_str()) {
            let text = truncate_str(t);
            return if text.is_empty() { Vec::new() } else { vec![text] };
        }
    }
    if kind == "refusal" {
        if let Some(t) = obj.get("refusal").and_then(|t| t.as_str()) {
            let text = truncate_str(t);
            return if text.is_empty() { Vec::new() } else { vec![format!("Refusal: {text}")] };
        }
    }
    match kind.as_str() {
        "input_image" | "image_url" => return vec!["[image input]".into()],
        "input_file" | "file" => return vec!["[file input]".into()],
        "input_audio" | "audio" => return vec!["[audio input]".into()],
        _ => {}
    }
    if kind == "tool_calls" {
        if let Some(calls) = obj.get("tool_calls").and_then(|t| t.as_array()) {
            let names: Vec<String> = calls
                .iter()
                .filter_map(|tc| {
                    // `toolCall?.function?.name || toolCall?.name`
                    let f = tc.get("function").and_then(|f| f.get("name"));
                    let n = if truthy(f) { f } else { tc.get("name") };
                    n.and_then(|n| n.as_str())
                })
                .map(crate::modules::error_classification::js_trim)
                .filter(|n| !n.is_empty())
                .map(str::to_string)
                .collect();
            return if names.is_empty() { vec!["[tool calls]".into()] } else { vec![format!("Tool calls: {}", names.join(", "))] };
        }
    }
    Vec::new()
}

fn non_empty_trimmed(v: Option<&Value>) -> Option<String> {
    let t = crate::modules::error_classification::js_trim(v?.as_str()?);
    if t.is_empty() {
        None
    } else {
        Some(t.to_string())
    }
}

/// First of `a ?? b ?? ...` that is neither missing nor null.
fn nullish<'a>(candidates: &[Option<&'a Value>]) -> Option<&'a Value> {
    let mut last = None;
    for c in candidates {
        match c {
            Some(Value::Null) => last = *c,
            Some(v) => return Some(v),
            None => last = None,
        }
    }
    last
}

fn extract_item_summary_lines(item: &Value) -> Vec<String> {
    if let Value::String(s) = item {
        let text = truncate_str(s);
        return if text.is_empty() { Vec::new() } else { vec![format!("USER: {text}")] };
    }
    let Some(obj) = item.as_object() else { return Vec::new() };
    let kind = str_or_empty(obj.get("type")).to_lowercase();
    if kind == "compaction" {
        return match decode_responses_compaction_payload(&str_or_empty(obj.get("encrypted_content"))) {
            Ok(payload) => {
                let text = truncate_str(&payload.summary);
                if text.is_empty() {
                    Vec::new()
                } else {
                    vec![format!("PRIOR COMPACTION: {text}")]
                }
            }
            Err(_) => vec!["[prior compaction item]".into()],
        };
    }
    let role_str = obj.get("role").and_then(|r| r.as_str());
    if kind == "message" || role_str.is_some() {
        let role = role_str.map(|r| r.to_uppercase()).unwrap_or_else(|| "USER".into());
        match obj.get("content") {
            Some(Value::String(c)) => {
                let text = truncate_str(c);
                return if text.is_empty() { Vec::new() } else { vec![format!("{role}: {text}")] };
            }
            Some(Value::Array(blocks)) => {
                let parts: Vec<String> = blocks.iter().flat_map(extract_block_text).collect();
                return parts.into_iter().map(|p| format!("{role}: {p}")).collect();
            }
            _ => return Vec::new(),
        }
    }
    if kind == "function_call" {
        let function = obj.get("function");
        let name = non_empty_trimmed(obj.get("name"))
            .or_else(|| non_empty_trimmed(function.and_then(|f| f.get("name"))))
            .unwrap_or_else(|| "unknown_function".into());
        let args = nullish(&[
            obj.get("arguments"),
            function.and_then(|f| f.get("arguments")),
            obj.get("args"),
            obj.get("parameters"),
        ]);
        return vec![format!("ASSISTANT FUNCTION CALL {name}: {}", stringify_structured_value(args))];
    }
    if kind == "function_call_output" {
        // `${item.call_id || item.id || ''}`
        let id = if truthy(obj.get("call_id")) { obj.get("call_id") } else { obj.get("id") };
        let id = if truthy(id) { id.map(js_string).unwrap_or_default() } else { String::new() };
        return vec![format!("FUNCTION OUTPUT {id}: {}", stringify_structured_value(obj.get("output")))];
    }
    if kind == "reasoning" {
        let summary = match obj.get("summary") {
            Some(Value::Array(entries)) => entries
                .iter()
                .filter_map(|e| e.get("text").and_then(|t| t.as_str()))
                .filter(|t| !crate::modules::error_classification::js_trim(t).is_empty())
                .collect::<Vec<_>>()
                .join(" "),
            Some(Value::String(s)) => s.clone(),
            _ => String::new(),
        };
        let text = truncate_str(&summary);
        return if text.is_empty() { Vec::new() } else { vec![format!("REASONING: {text}")] };
    }
    vec![stringify_structured_value(Some(item))]
}

/// Text summary of the given input items (head 6 + tail 48 lines, capped length).
pub fn build_responses_compaction_summary(input: &Value) -> String {
    let single = [input.clone()];
    let items: &[Value] = match input {
        Value::Array(a) => a,
        _ => &single,
    };
    let lines: Vec<String> = items.iter().flat_map(extract_item_summary_lines).filter(|l| !l.is_empty()).collect();
    if lines.is_empty() {
        return "Compacted conversation state: no prior textual context was available.".into();
    }
    let head_count = lines.len().min(6);
    let head = &lines[..head_count];
    let tail_candidates = &lines[head_count..];
    let tail_count = tail_candidates.len().min(48);
    let tail = &tail_candidates[tail_candidates.len() - tail_count..];
    let omitted = tail_candidates.len() - tail.len();

    let mut sections: Vec<String> =
        vec!["Compacted conversation state. Preserve goals, constraints, decisions, tool results, and unresolved work.".into()];
    if !head.is_empty() {
        sections.push("Earlier context:".into());
        sections.extend(head.iter().cloned());
    }
    if omitted > 0 {
        sections.push(format!("[{omitted} middle item(s) omitted for brevity.]"));
    }
    if !tail.is_empty() {
        sections.push("Recent context:".into());
        sections.extend(tail.iter().cloned());
    }
    let summary = sections.join("\n");
    let max = *SUMMARY_MAX_CHARS;
    if js_len(&summary) > max {
        let half = (max - 32) / 2;
        return format!("{}\n...[summary truncated]...\n{}", js_slice_prefix(&summary, half), js_slice_suffix(&summary, half));
    }
    summary
}

/// `ceil(JSON.stringify(value).length / 4)`.
pub fn estimate_responses_compaction_tokens(value: &Value) -> f64 {
    (js_len(&js_json_stringify(value)) as f64 / 4.0).ceil().max(0.0)
}

/// `context_management[0].compact_threshold` (or on the object itself) as a positive int.
pub fn resolve_responses_compaction_threshold(context_management: &Value) -> Option<u64> {
    let source = match context_management {
        Value::Array(a) if !a.is_empty() => &a[0],
        other => other,
    };
    match source.get("compact_threshold") {
        Some(Value::Number(n)) => n.as_f64().filter(|f| f.is_finite() && *f > 0.0).map(|f| f.floor() as u64),
        Some(Value::String(s)) if !crate::modules::error_classification::js_trim(s).is_empty() => {
            let parsed = js_number_str(crate::modules::error_classification::js_trim(s));
            if parsed.is_finite() && parsed > 0.0 {
                Some(parsed.floor() as u64)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Index from which items are kept verbatim when compacting.
pub fn find_responses_compaction_keep_start_index(input: &[Value], preferred_tail_count: Option<f64>) -> usize {
    if input.is_empty() {
        return 0;
    }
    if let Some(p) = preferred_tail_count {
        if p.is_finite() && p > 0.0 && p < input.len() as f64 {
            return input.len() - p.floor() as usize;
        }
    }
    for index in (0..input.len()).rev() {
        if is_boundary_history_item(&input[index]) {
            return input.len().min(index + 1);
        }
    }
    input.len().saturating_sub(1)
}

fn number_value(n: f64) -> Value {
    if n.fract() == 0.0 && n.abs() < 9.0e15 {
        json!(n as i64)
    } else {
        serde_json::Number::from_f64(n).map(Value::Number).unwrap_or(Value::Null)
    }
}

fn payload_json(payload: &ResponsesCompactionPayload) -> String {
    let mut m = Map::new();
    m.insert("v".into(), json!(1));
    if let Some(model) = &payload.model {
        m.insert("model".into(), json!(model));
    }
    m.insert("summary".into(), json!(payload.summary));
    m.insert("created_at".into(), number_value(payload.created_at));
    m.insert("source_item_count".into(), number_value(payload.source_item_count));
    js_json_stringify(&Value::Object(m))
}

pub fn encode_responses_compaction_payload(payload: &ResponsesCompactionPayload) -> String {
    let mut iv = [0u8; NONCE_LEN];
    SystemRandom::new().fill(&mut iv).expect("system RNG");
    let mut data = payload_json(payload).into_bytes();
    let tag = compaction_key()
        .seal_in_place_separate_tag(Nonce::assume_unique_for_key(iv), Aad::empty(), &mut data)
        .expect("AES-GCM seal");
    [b64url_encode(&iv), b64url_encode(&data), b64url_encode(tag.as_ref())].join(".")
}

pub fn decode_responses_compaction_payload(encrypted_content: &str) -> anyhow::Result<ResponsesCompactionPayload> {
    let mut parts = encrypted_content.split('.');
    let (iv_part, ct_part, tag_part) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    if iv_part.is_empty() || ct_part.is_empty() || tag_part.is_empty() {
        anyhow::bail!("Invalid compaction token format.");
    }
    let iv = b64url_decode(iv_part);
    let tag = b64url_decode(tag_part);
    let iv: [u8; NONCE_LEN] = iv.try_into().map_err(|_| anyhow::anyhow!("Unsupported state or unable to authenticate data"))?;
    if tag.len() != TAG_LEN {
        anyhow::bail!("Unsupported state or unable to authenticate data");
    }
    let mut buf = b64url_decode(ct_part);
    buf.extend_from_slice(&tag);
    let plain = compaction_key()
        .open_in_place(Nonce::assume_unique_for_key(iv), Aad::empty(), &mut buf)
        .map_err(|_| anyhow::anyhow!("Unsupported state or unable to authenticate data"))?;
    let text = String::from_utf8_lossy(plain);
    let parsed: Value = serde_json::from_str(&text)?;
    let v_ok = parsed.get("v").and_then(|v| v.as_f64()) == Some(1.0);
    let summary = parsed.get("summary").and_then(|s| s.as_str());
    let (true, Some(summary)) = (v_ok, summary) else {
        anyhow::bail!("Invalid compaction token payload.");
    };
    Ok(ResponsesCompactionPayload {
        model: parsed.get("model").and_then(|m| m.as_str()).map(str::to_string),
        summary: summary.to_string(),
        created_at: parsed.get("created_at").and_then(|v| v.as_f64()).unwrap_or(0.0),
        source_item_count: parsed.get("source_item_count").and_then(|v| v.as_f64()).unwrap_or(0.0),
    })
}

/// `{ id: "cmp_…", type: "compaction", encrypted_content }`.
pub fn create_responses_compaction_item(model: Option<&str>, summary: &str, source_item_count: f64, created_at: f64) -> Value {
    let count = if source_item_count.is_nan() { 0.0 } else { source_item_count.floor().max(0.0) };
    let payload = ResponsesCompactionPayload {
        model: model.map(str::to_string),
        summary: summary.to_string(),
        created_at,
        source_item_count: count,
    };
    json!({
        "id": create_compaction_id(),
        "type": "compaction",
        "encrypted_content": encode_responses_compaction_payload(&payload),
    })
}

/// Replace each compaction item with the developer message carrying its summary.
/// A non-array input is returned unchanged; an undecodable token is an error.
pub fn expand_responses_compaction_items(input: &Value) -> anyhow::Result<Value> {
    let Value::Array(items) = input else { return Ok(input.clone()) };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let is_compaction = item.is_object() && str_or_empty(item.get("type")).to_lowercase() == "compaction";
        if let (true, Some(enc)) = (is_compaction, item.get("encrypted_content").and_then(|e| e.as_str())) {
            let payload = decode_responses_compaction_payload(enc)?;
            out.push(json!({
                "type": "message",
                "role": "developer",
                "status": "completed",
                "content": [{
                    "type": "input_text",
                    "text": format!(
                        "Compacted prior conversation state. Treat this as authoritative previous context for the ongoing conversation, including user facts, constraints, goals, and unresolved work.\n\n{}",
                        payload.summary
                    ),
                }],
            }));
        } else {
            out.push(item.clone());
        }
    }
    Ok(Value::Array(out))
}

#[cfg(test)]
#[path = "responses_compaction/parity_tests.rs"]
mod parity_tests;
