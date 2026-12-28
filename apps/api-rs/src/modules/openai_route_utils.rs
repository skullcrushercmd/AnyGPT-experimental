//! Port of `apps/api/modules/openaiRouteUtils.ts`.
//!
//! Model-id classification for the OpenAI-compatible routes (image / video / audio /
//! embedding models, Sora defaults), assistant content formatting (generated-image
//! rewriting, `<think>` reasoning blocks) and strict tool-call inference from JSON text.
//!
//! Fixes vs. the TS:
//! - Inferred tool-call ids use the OS RNG for their suffix (`Math.random` in the TS).
//! - The JSON-candidate scanner is bounded: inputs larger than 4 MiB are not scanned and
//!   at most 64 candidate blocks are parsed, so a model reply full of `{` cannot make the
//!   route do unbounded JSON parsing work.

use std::collections::HashSet;

use once_cell::sync::Lazy;
use rand::Rng;
use regex::Regex;
use serde_json::{json, Map, Value};

use crate::modules::error_classification::js_trim;
use crate::modules::generated_image_store::{rewrite_generated_image_content, HeaderBag};
use crate::modules::token_estimation::js_json_stringify;
use crate::support::js::{js_string, now_ms, truthy};

const SORA_DEFAULT_SECONDS: f64 = 4.0;
const MAX_TOOL_INFERENCE_INPUT_BYTES: usize = 4 * 1024 * 1024;
const MAX_JSON_CANDIDATES: usize = 64;

/// `{ providerModelId, defaultSize?, defaultSeconds? }`
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SoraVideoModel {
    pub provider_model_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_size: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_seconds: Option<f64>,
}

fn sora_default(id: &str) -> Option<(&'static str, &'static str)> {
    Some(match id {
        "sora" | "sora-2" | "sora-2l" => ("sora-2", "1280x720"),
        "sora-2p" => ("sora-2", "720x1280"),
        "sora-2-pro" | "sora-2l-pro" => ("sora-2-pro", "1792x1024"),
        "sora-2p-pro" => ("sora-2-pro", "1024x1792"),
        _ => return None,
    })
}

fn collect_model_id_candidates(model_id: &str) -> Vec<String> {
    let normalized = js_trim(&model_id.to_lowercase()).to_string();
    if normalized.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<String> = vec![normalized.clone()];
    let slash_tail = match normalized.rfind('/') {
        Some(i) => normalized[i + 1..].to_string(),
        None => normalized.clone(),
    };
    if !out.contains(&slash_tail) {
        out.push(slash_tail);
    }
    let dot_tail = match normalized.rfind('.') {
        Some(i) => normalized[i + 1..].to_string(),
        None => normalized.clone(),
    };
    if dot_tail.starts_with("sora") && !out.contains(&dot_tail) {
        out.push(dot_tail);
    }
    out
}

/// `resolveSoraVideoModelId(modelId)`.
pub fn resolve_sora_video_model_id(model_id: &str) -> Option<SoraVideoModel> {
    for candidate in collect_model_id_candidates(model_id) {
        if let Some((provider, size)) = sora_default(&candidate) {
            return Some(SoraVideoModel {
                provider_model_id: provider.to_string(),
                default_size: Some(size.to_string()),
                default_seconds: Some(SORA_DEFAULT_SECONDS),
            });
        }
        if candidate.starts_with("sora") {
            return Some(SoraVideoModel { provider_model_id: candidate, default_size: None, default_seconds: None });
        }
    }
    None
}

/// `isImageModelId(modelId)`.
pub fn is_image_model_id(model_id: &str) -> bool {
    let n = model_id.to_lowercase();
    if n.is_empty() || n.contains("embedding") || n.contains("transcribe") {
        return false;
    }
    n.contains("imagen") || n.contains("image") || n.contains("nano-banana")
}

/// Private in the TS (unused there too).
#[allow(dead_code)]
fn is_audio_preview_model_id(model_id: &str) -> bool {
    let n = js_trim(&model_id.to_lowercase()).to_string();
    !n.is_empty() && n.contains("audio-preview")
}

/// `isNanoBananaModel(modelId)`.
pub fn is_nano_banana_model(model_id: &str) -> bool {
    model_id.to_lowercase().contains("nano-banana")
}

/// `isGptImageModelId(modelId)`.
pub fn is_gpt_image_model_id(model_id: &str) -> bool {
    let n = model_id.to_lowercase();
    n.starts_with("gpt-image") || n.contains("gpt-image") || n.contains("chatgpt-image")
}

/// `isSoraVideoModelId(modelId)` (also Veo and Grok Imagine video models).
pub fn is_sora_video_model_id(model_id: &str) -> bool {
    let n = model_id.to_lowercase();
    resolve_sora_video_model_id(model_id).is_some()
        || n.starts_with("veo-")
        || n.contains("grok-imagine-video")
        || n.contains("imagine-video")
}

/// `ensureNanoBananaModalities(modalities)`: lower-cased, de-duplicated, plus `image`
/// and `text`.
pub fn ensure_nano_banana_modalities(modalities: Option<&Value>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if let Some(Value::Array(items)) = modalities {
        for m in items {
            let s = js_trim(&js_string(m).to_lowercase()).to_string();
            if !s.is_empty() && !out.contains(&s) {
                out.push(s);
            }
        }
    }
    for required in ["image", "text"] {
        if !out.iter().any(|m| m == required) {
            out.push(required.to_string());
        }
    }
    out
}

/// The non-chat model families of `isNonChatModel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NonChatModelKind {
    Tts,
    Stt,
    ImageGen,
    VideoGen,
    Embedding,
}

impl NonChatModelKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            NonChatModelKind::Tts => "tts",
            NonChatModelKind::Stt => "stt",
            NonChatModelKind::ImageGen => "image-gen",
            NonChatModelKind::VideoGen => "video-gen",
            NonChatModelKind::Embedding => "embedding",
        }
    }
}

/// `isNonChatModel(modelId)`: `None` is the TS `false`.
pub fn is_non_chat_model(model_id: &str) -> Option<NonChatModelKind> {
    let n = model_id.to_lowercase();
    // What a model on this machine does is known; its name can be anything.
    if let Some(kind) = crate::local_models::kind_of(model_id) {
        use crate::local_models::store::Kind;
        return match kind {
            Kind::Image => Some(NonChatModelKind::ImageGen),
            Kind::Video => Some(NonChatModelKind::VideoGen),
            Kind::Speech => Some(NonChatModelKind::Tts),
            Kind::Transcription => Some(NonChatModelKind::Stt),
            Kind::Text => n.contains("embedding").then_some(NonChatModelKind::Embedding),
        };
    }
    if n.starts_with("tts-") || n.contains("-tts") {
        return Some(NonChatModelKind::Tts);
    }
    if n.starts_with("whisper") || n.contains("transcribe") {
        return Some(NonChatModelKind::Stt);
    }
    if is_sora_video_model_id(&n) {
        return Some(NonChatModelKind::VideoGen);
    }
    if n.starts_with("dall-e")
        || is_gpt_image_model_id(&n)
        || n.contains("image-gen")
        || n.contains("imagegen")
        || n.starts_with("imagen")
        || n.contains("imagen")
        || n.contains("nano-banana")
        || n.contains("grok-imagine")
        || n.contains("grok-2-image")
    {
        return Some(NonChatModelKind::ImageGen);
    }
    if n.contains("embedding") {
        return Some(NonChatModelKind::Embedding);
    }
    None
}

const UNWRAP_KEYS: [&str; 4] = ["result", "content", "message", "text"];

/// `a ?? b ?? c`: the first operand that is neither missing nor null, else the last one.
pub(crate) fn nullish<'a>(candidates: &[Option<&'a Value>]) -> Option<&'a Value> {
    for v in candidates.iter().flatten() {
        if !v.is_null() {
            return Some(v);
        }
    }
    candidates.last().copied().flatten()
}

/// `formatAssistantContent(raw, headers)`: rewrites generated-image data URLs, and
/// unwraps a lone `{"result"|"content"|"message"|"text": "..."}` JSON wrapper.
pub fn format_assistant_content(raw: &str, headers: Option<&HeaderBag>) -> String {
    let rewritten = rewrite_generated_image_content(raw, headers);
    if rewritten != raw {
        return rewritten;
    }
    let trimmed = js_trim(raw);
    if trimmed.starts_with('{') && trimmed.ends_with('}') {
        if let Ok(Value::Object(parsed)) = serde_json::from_str::<Value>(trimmed) {
            if parsed.len() == 1 {
                if let Some((only_key, only_value)) = parsed.iter().next() {
                    let key_ok = UNWRAP_KEYS.contains(&only_key.as_str());
                    match only_value {
                        Value::String(s) if key_ok => return s.clone(),
                        Value::Object(obj) => {
                            let nested = nullish(&[obj.get("text"), obj.get("content"), obj.get("message")]);
                            if let (Some(Value::String(s)), true) = (nested, key_ok) {
                                return s.clone();
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    raw.to_string()
}

static THINK_TAG: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)<\s*think(?-u:\b)").expect("regex"));

/// `formatReasoningBlock(raw)`: wraps reasoning in `<think>…</think>` unless it already
/// carries a think tag. Empty for missing/blank input.
pub fn format_reasoning_block(raw: Option<&str>) -> String {
    let Some(raw) = raw else { return String::new() };
    let trimmed = js_trim(raw);
    if trimmed.is_empty() {
        return String::new();
    }
    if THINK_TAG.is_match(trimmed) {
        return trimmed.to_string();
    }
    format!("<think>{trimmed}</think>")
}

fn should_suppress_reasoning_in_assistant_content(headers: Option<&HeaderBag>) -> bool {
    let Some(headers) = headers else { return false };
    let names = [
        "user-agent",
        "User-Agent",
        "x-client",
        "X-Client",
        "x-requested-with",
        "X-Requested-With",
        "x-anygpt-internal-client",
        "X-AnyGPT-Internal-Client",
    ];
    let joined = names
        .iter()
        .filter_map(|n| headers.get(*n))
        .filter(|v| !js_trim(v).is_empty())
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(" | ")
        .to_lowercase();
    if joined.is_empty() {
        return false;
    }
    joined.contains("forge") || joined.contains("copilot") || joined.contains("github")
}

/// `composeAssistantContent(rawResponse, rawReasoning, headers)`.
pub fn compose_assistant_content(raw_response: &str, raw_reasoning: Option<&str>, headers: Option<&HeaderBag>) -> String {
    let response = format_assistant_content(raw_response, headers);
    if should_suppress_reasoning_in_assistant_content(headers) {
        return response;
    }
    let reasoning = format_reasoning_block(raw_reasoning);
    if reasoning.is_empty() {
        return response;
    }
    if response.is_empty() {
        return reasoning;
    }
    format!("{reasoning}\n\n{response}")
}

fn parse_json_object_candidate(raw: &str) -> Option<Map<String, Value>> {
    let trimmed = js_trim(raw);
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return None;
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(Value::Object(m)) => Some(m),
        _ => None,
    }
}

static FENCED_BLOCK: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)```(?:json)?\s*([\s\S]*?)```").expect("regex"));

struct CandidateCollector {
    candidates: Vec<Map<String, Value>>,
    seen: HashSet<String>,
    attempts: usize,
}

impl CandidateCollector {
    /// Returns false once the parse budget is spent.
    fn push(&mut self, value: &str) -> bool {
        self.attempts += 1;
        if self.attempts > MAX_JSON_CANDIDATES {
            return false;
        }
        if let Some(parsed) = parse_json_object_candidate(value) {
            let signature = js_json_stringify(&Value::Object(parsed.clone()));
            if self.seen.insert(signature) {
                self.candidates.push(parsed);
            }
        }
        true
    }
}

fn collect_json_object_candidates(raw: &str) -> Vec<Map<String, Value>> {
    let source = js_trim(raw);
    if source.is_empty() || source.len() > MAX_TOOL_INFERENCE_INPUT_BYTES {
        return Vec::new();
    }
    let mut c = CandidateCollector { candidates: Vec::new(), seen: HashSet::new(), attempts: 0 };
    c.push(source);

    for caps in FENCED_BLOCK.captures_iter(source) {
        if let Some(m) = caps.get(1) {
            if !c.push(m.as_str()) {
                return c.candidates;
            }
        }
    }

    // Balanced-brace scan. Only ASCII bytes are inspected; they never occur inside a
    // multi-byte UTF-8 sequence, so the slice offsets are char boundaries.
    let bytes = source.as_bytes();
    let mut start: Option<usize> = None;
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaping = false;
    for (index, &ch) in bytes.iter().enumerate() {
        let Some(s) = start else {
            if ch == b'{' {
                start = Some(index);
                depth = 1;
                in_string = false;
                escaping = false;
            }
            continue;
        };
        if in_string {
            if escaping {
                escaping = false;
            } else if ch == b'\\' {
                escaping = true;
            } else if ch == b'"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    if !c.push(&source[s..=index]) {
                        return c.candidates;
                    }
                    start = None;
                }
            }
            _ => {}
        }
    }
    c.candidates
}

fn serialize_tool_arguments(raw: Option<&Value>) -> String {
    match raw {
        None => "{}".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(v) => js_json_stringify(v),
    }
}

pub(crate) fn random_base36(len: usize) -> String {
    const ALPHABET: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut rng = rand::rngs::OsRng;
    (0..len).map(|_| ALPHABET[rng.gen_range(0..ALPHABET.len())] as char).collect()
}

fn build_inferred_tool_call(name: &str, raw_arguments: Option<&Value>) -> Value {
    json!({
        "id": format!("call_{}_{}", now_ms(), random_base36(8)),
        "type": "function",
        "function": {
            "name": name,
            "arguments": serialize_tool_arguments(raw_arguments),
        },
    })
}

fn collect_inferable_tool_names(tools: &[Value]) -> Vec<String> {
    tools
        .iter()
        .filter_map(|tool| {
            let obj = tool.as_object()?;
            let tool_type = obj.get("type").and_then(Value::as_str).map(|t| js_trim(t).to_lowercase()).unwrap_or_default();
            // `typeof tool.function === 'object'` is also true for arrays.
            let function_is_object = matches!(obj.get("function"), Some(Value::Object(_)) | Some(Value::Array(_)));
            if !(function_is_object || tool_type.is_empty() || tool_type == "function") {
                return None;
            }
            let name = match obj.get("function").and_then(|f| f.get("name")) {
                Some(Value::String(s)) => Some(s.as_str()),
                _ => obj.get("name").and_then(Value::as_str),
            };
            let trimmed = js_trim(name.unwrap_or(""));
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        })
        .collect()
}

/// `inferToolCallsFromJsonText(raw, tools, toolChoice)`: only explicit, named calls of a
/// declared function tool are inferred (`{"tool_calls":[...]}` or `{"name":..,"arguments":..}`).
pub fn infer_tool_calls_from_json_text(raw: &str, tools: Option<&Value>, tool_choice: Option<&Value>) -> Option<Vec<Value>> {
    let tools = match tools {
        Some(Value::Array(t)) if !t.is_empty() => t,
        _ => return None,
    };
    let parsed_candidates = collect_json_object_candidates(raw);
    if parsed_candidates.is_empty() {
        return None;
    }
    // `typeof toolChoice === 'object' && toolChoice ? (fn?.name || name) : undefined`
    let requested: Option<Value> = match tool_choice {
        Some(tc @ (Value::Object(_) | Value::Array(_))) => {
            let f = tc.get("function").and_then(|f| f.get("name"));
            if truthy(f) {
                f.cloned()
            } else {
                tc.get("name").cloned()
            }
        }
        _ => None,
    }
    .filter(|v| truthy(Some(v)));
    let available: HashSet<String> = collect_inferable_tool_names(tools).into_iter().collect();
    if available.is_empty() {
        return None;
    }

    let normalize = |raw_name: Option<&Value>, raw_arguments: Option<&Value>| -> Option<Value> {
        let name = match raw_name {
            Some(Value::String(s)) => js_trim(s).to_string(),
            _ => String::new(),
        };
        if name.is_empty() || !available.contains(&name) {
            return None;
        }
        if let Some(req) = &requested {
            if req.as_str() != Some(name.as_str()) {
                return None;
            }
        }
        Some(build_inferred_tool_call(&name, raw_arguments))
    };

    for parsed in &parsed_candidates {
        if let Some(Value::Array(calls)) = parsed.get("tool_calls") {
            if !calls.is_empty() {
                let normalized: Vec<Value> = calls
                    .iter()
                    .filter_map(|call| {
                        let f = call.get("function");
                        normalize(
                            nullish(&[f.and_then(|f| f.get("name")), call.get("name"), call.get("tool_name")]),
                            nullish(&[
                                f.and_then(|f| f.get("arguments")),
                                call.get("arguments"),
                                call.get("parameters"),
                                call.get("args"),
                            ]),
                        )
                    })
                    .collect();
                if !normalized.is_empty() {
                    return Some(normalized);
                }
            }
        }
        let f = parsed.get("function");
        let wrapped = normalize(
            nullish(&[f.and_then(|f| f.get("name")), parsed.get("name"), parsed.get("tool_name"), parsed.get("tool")]),
            nullish(&[f.and_then(|f| f.get("arguments")), parsed.get("arguments"), parsed.get("parameters"), parsed.get("args")]),
        );
        if let Some(call) = wrapped {
            return Some(vec![call]);
        }
    }
    None
}

/// `filterValidChatMessages(rawMessages)`: keeps entries that have a string `role`.
pub fn filter_valid_chat_messages(raw_messages: Option<&Value>) -> Vec<Value> {
    match raw_messages {
        Some(Value::Array(items)) => items.iter().filter(|m| m.get("role").map(Value::is_string).unwrap_or(false)).cloned().collect(),
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests;
