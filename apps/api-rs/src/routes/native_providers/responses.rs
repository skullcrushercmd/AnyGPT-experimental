//! Responses / chat payload handling for `routes/nativeProviders.ts`: input and chat
//! normalization (non-strict mode), owner scopes and provider pins, history entry
//! checks and persistence, id rewriting, tool-call / reasoning collection, SSE event
//! serialization, tool schema sanitizing and usage extraction.

use indexmap::IndexMap;
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::{json, Map, Value};

use super::family::{canonicalize_native_family, NativeFamily};
use crate::modules::db;
use crate::modules::openai_request_support::{extract_usage_tokens, get_header_value, UsageTokens};
use crate::modules::openai_route_utils::filter_valid_chat_messages;
use crate::modules::redaction::hash_token_with_secret;
use crate::modules::responses_history::{
    build_responses_history_storage_plan, build_stored_responses_history_output, save_responses_history_entry, ResponsesHistoryStoragePlan,
    StoredOutputOptions, StoredResponsesHistoryEntry,
};
use crate::modules::user_data::extract_message_from_request_body;
use crate::support::compat::Request;
use crate::support::env;
use crate::support::js::{js_string, now_ms, truthy};

// ---------------------------------------------------------------------------
// Small JS helpers
// ---------------------------------------------------------------------------

/// `typeof v === 'string' && v.trim() ? v.trim() : undefined`
pub(crate) fn trimmed_str(v: Option<&Value>) -> Option<String> {
    match v {
        Some(Value::String(s)) => {
            let t = crate::modules::error_classification::js_trim(s);
            (!t.is_empty()).then(|| t.to_string())
        }
        _ => None,
    }
}

/// `String(v || '')`
pub(crate) fn js_str_or_empty(v: Option<&Value>) -> String {
    match v {
        Some(v) if truthy(Some(v)) => js_string(v),
        _ => String::new(),
    }
}

/// `typeof v` for JSON values.
fn js_typeof(v: &Value) -> &'static str {
    match v {
        Value::Null | Value::Array(_) | Value::Object(_) => "object",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
    }
}

/// First `n` chars (`slice(0, n)` for the id-like strings it is used on).
pub(crate) fn slice_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

// ---------------------------------------------------------------------------
// Trace helpers (ANYGPT_FORGE_TRACE)
// ---------------------------------------------------------------------------

pub fn summarize_trace_output_items(output: Option<&Value>) -> Vec<String> {
    let Some(Value::Array(items)) = output else { return Vec::new() };
    items
        .iter()
        .take(12)
        .map(|item| match item.get("type") {
            Some(Value::String(t)) if item.is_object() => t.clone(),
            _ => js_typeof(item).to_string(),
        })
        .collect()
}

pub fn count_trace_tool_calls(output: Option<&Value>) -> usize {
    let Some(Value::Array(items)) = output else { return 0 };
    let mut count = 0;
    for item in items {
        if !item.is_object() {
            continue;
        }
        if item.get("type").and_then(Value::as_str) == Some("function_call") {
            count += 1;
            continue;
        }
        let Some(Value::Array(content)) = item.get("content") else { continue };
        for part in content {
            if part.get("type").and_then(Value::as_str) == Some("tool_calls") {
                if let Some(Value::Array(calls)) = part.get("tool_calls") {
                    count += calls.len();
                }
            }
        }
    }
    count
}

pub fn count_trace_reasoning_items(output: Option<&Value>) -> usize {
    let Some(Value::Array(items)) = output else { return 0 };
    items.iter().filter(|i| i.get("type").and_then(Value::as_str) == Some("reasoning")).count()
}

/// `readTraceHeader(request, name)`
pub fn read_trace_header(request: &Request, name: &str) -> Option<String> {
    get_header_value(&request.headers, name).map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

/// `detectTraceClient(request)`: `forge` / `copilot` / `github`, else the first
/// client-identifying header.
pub fn detect_trace_client(request: &Request) -> Option<String> {
    let candidates: Vec<String> = ["user-agent", "x-client", "x-requested-with", "x-anygpt-internal-client"]
        .iter()
        .filter_map(|h| read_trace_header(request, h))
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

// ---------------------------------------------------------------------------
// Responses input normalization (non-strict mode)
// ---------------------------------------------------------------------------

/// `normalizeNativeResponsesAssistantContentPart(part)`
pub fn normalize_native_responses_assistant_content_part(part: &Value) -> Value {
    let Value::Object(obj) = part else { return part.clone() };
    let part_type = js_str_or_empty(obj.get("type")).to_lowercase();
    let text = obj.get("text").and_then(Value::as_str);
    if (part_type == "input_text" || part_type == "text") && text.is_some() {
        return json!({"type": "output_text", "text": text});
    }
    if part_type == "output_text" && text.is_some() {
        return part.clone();
    }
    if part_type == "output_text" {
        if let Some(Value::String(ot)) = obj.get("output_text") {
            return json!({"type": "output_text", "text": ot});
        }
    }
    part.clone()
}

/// `hasStatefulNativeResponsesInputEntry(entry)`
pub fn has_stateful_native_responses_input_entry(entry: &Value) -> bool {
    let Value::Object(obj) = entry else { return false };
    let t = js_str_or_empty(obj.get("type")).to_lowercase();
    if t == "function_call" || t == "function_call_output" || t == "reasoning" {
        return true;
    }
    let role = obj.get("role").and_then(Value::as_str).map(|r| r.trim().to_lowercase()).unwrap_or_default();
    if role == "assistant" || role == "tool" || role == "function" {
        return true;
    }
    if obj.get("tool_calls").and_then(Value::as_array).is_some_and(|a| !a.is_empty()) {
        return true;
    }
    if trimmed_str(obj.get("tool_call_id")).is_some() {
        return true;
    }
    obj.get("content").and_then(Value::as_array).is_some_and(|content| {
        content.iter().any(|part| {
            if !part.is_object() {
                return false;
            }
            let pt = js_str_or_empty(part.get("type")).to_lowercase();
            if pt == "function_call" || pt == "function_call_output" {
                return true;
            }
            part.get("tool_calls").and_then(Value::as_array).is_some_and(|a| !a.is_empty())
        })
    })
}

/// Result of [`normalize_native_responses_input_for_upstream`].
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedResponsesInput {
    pub input: Vec<Value>,
    pub collapsed: bool,
    pub raw_count: usize,
    pub normalized_count: usize,
}

/// `normalizeNativeResponsesInputForUpstream({ input, modelId, previousResponseId,
/// tools, toolChoice })`
pub fn normalize_native_responses_input_for_upstream(
    input: &[Value],
    model_id: Option<&str>,
    previous_response_id: Option<&str>,
    tools: Option<&Value>,
    tool_choice: Option<&Value>,
) -> NormalizedResponsesInput {
    let normalized_model_id = model_id.unwrap_or("").trim().to_lowercase();
    let is_codex_model = normalized_model_id.contains("codex");
    let responses_single_turn_enabled = env::raw("RESPONSES_SINGLE_TURN_ONLY").as_deref() != Some("0");
    let codex_single_turn_enabled = env::raw("CODEX_SINGLE_TURN_ONLY").as_deref() == Some("1");
    let is_single_turn_model = is_codex_model || normalized_model_id.contains("gpt-5") || normalized_model_id.contains("gpt-4.1");
    let raw_input = input.to_vec();
    let mut normalized: Vec<Value> = raw_input
        .iter()
        .map(|entry| {
            let Value::Object(obj) = entry else { return entry.clone() };
            if !obj.contains_key("role") {
                return entry.clone();
            }
            let role = match obj.get("role") {
                Some(Value::String(r)) if r == "tool" => json!("assistant"),
                Some(other) => other.clone(),
                None => Value::Null,
            };
            let is_assistant = role.as_str() == Some("assistant");
            let mut cleaned = Map::new();
            cleaned.insert("role".into(), role);
            match obj.get("content") {
                // Only assistant turns carry output parts; user/system/developer input
                // parts stay `input_text`.
                Some(Value::Array(parts)) if is_assistant => {
                    cleaned.insert("content".into(), Value::Array(parts.iter().map(normalize_native_responses_assistant_content_part).collect()));
                }
                Some(other) => {
                    cleaned.insert("content".into(), other.clone());
                }
                None => {}
            }
            if let Some(name) = trimmed_str(obj.get("name")) {
                cleaned.insert("name".into(), json!(name));
            }
            if let Some(Value::Array(calls)) = obj.get("tool_calls") {
                if !calls.is_empty() {
                    cleaned.insert("tool_calls".into(), Value::Array(calls.clone()));
                }
            }
            if let Some(id) = trimmed_str(obj.get("tool_call_id")) {
                cleaned.insert("tool_call_id".into(), json!(id));
            }
            Value::Object(cleaned)
        })
        .collect();

    let has_tool_definitions = tools.and_then(Value::as_array).is_some_and(|t| !t.is_empty());
    let has_tool_choice = tool_choice.is_some();
    let has_stateful_input = previous_response_id.is_some_and(|p| !p.is_empty()) || normalized.iter().any(has_stateful_native_responses_input_entry);
    let can_collapse = !has_tool_definitions && !has_tool_choice && !has_stateful_input;
    let is_role = |e: &Value, roles: &[&str]| e.get("role").and_then(Value::as_str).is_some_and(|r| roles.contains(&r));
    let user_entries: Vec<Value> = normalized.iter().filter(|e| is_role(e, &["user"])).cloned().collect();
    let should_collapse =
        can_collapse && ((is_codex_model && codex_single_turn_enabled) || (responses_single_turn_enabled && is_single_turn_model && user_entries.len() > 1));
    if should_collapse {
        if let Some(last_user) = user_entries.last() {
            let mut next: Vec<Value> = normalized.iter().filter(|e| is_role(e, &["system", "developer"])).cloned().collect();
            next.push(last_user.clone());
            normalized = next;
        }
    }
    let normalized_count = normalized.len();
    NormalizedResponsesInput { input: normalized, collapsed: should_collapse, raw_count: raw_input.len(), normalized_count }
}

/// `normalizeNativeResponsesInput(rawInput)`
pub fn normalize_native_responses_input(raw: &Value) -> anyhow::Result<Vec<Value>> {
    match raw {
        Value::Array(a) => Ok(a.clone()),
        Value::String(s) => Ok(vec![json!({"type": "input_text", "text": s})]),
        Value::Object(_) => Ok(vec![raw.clone()]),
        _ => anyhow::bail!("input must be a string, array, or object."),
    }
}

/// `hasNativeResponsesCompactionItems(input)`
pub fn has_native_responses_compaction_items(input: &[Value]) -> bool {
    input.iter().any(|item| item.is_object() && js_str_or_empty(item.get("type")).to_lowercase() == "compaction")
}

/// `shouldStripNativeResponsesReasoningItems(client, family)`
pub fn should_strip_native_responses_reasoning_items(client: Option<&str>, family: NativeFamily) -> bool {
    if family != NativeFamily::Openai {
        return false;
    }
    matches!(client.unwrap_or("").trim().to_lowercase().as_str(), "forge" | "copilot" | "github")
}

/// `stripNativeResponsesReasoningItems(input)` -> (kept items, stripped count)
pub fn strip_native_responses_reasoning_items(input: &[Value]) -> (Vec<Value>, usize) {
    let mut stripped = 0;
    let kept = input
        .iter()
        .filter(|item| {
            let is_reasoning = item.is_object() && js_str_or_empty(item.get("type")).to_lowercase() == "reasoning";
            if is_reasoning {
                stripped += 1;
            }
            !is_reasoning
        })
        .cloned()
        .collect();
    (kept, stripped)
}

// ---------------------------------------------------------------------------
// Chat normalization (non-strict mode)
// ---------------------------------------------------------------------------

static DEFAULT_NATIVE_OPENAI_CHAT_MAX_MESSAGES: Lazy<usize> = Lazy::new(|| max_messages_env("NATIVE_OPENAI_CHAT_MAX_MESSAGES", 48));
static DEFAULT_NATIVE_FORGE_CHAT_MAX_MESSAGES: Lazy<usize> = Lazy::new(|| max_messages_env("NATIVE_FORGE_CHAT_MAX_MESSAGES", 32));

fn max_messages_env(name: &str, default: usize) -> usize {
    let raw = env::number(name, default as f64);
    if !raw.is_finite() {
        return default;
    }
    if raw <= 0.0 {
        return 0;
    }
    raw.floor().max(1.0) as usize
}

/// `arr.slice(-n)` (with `slice(-0)` being the whole array).
fn js_slice_last(items: &[Value], n: usize) -> Vec<Value> {
    if n == 0 {
        return items.to_vec();
    }
    items[items.len().saturating_sub(n)..].to_vec()
}

/// Result of [`normalize_native_openai_chat_payload`].
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedChatPayload {
    pub payload: Value,
    pub raw_message_count: usize,
    pub normalized_message_count: usize,
    pub collapsed: bool,
    pub truncated: bool,
    pub model_id: String,
    pub max_messages_applied: usize,
}

/// `normalizeNativeOpenAiChatPayload(parsedBody)` (`client_hint` is the TS
/// `__native_client_hint`).
pub fn normalize_native_openai_chat_payload(parsed_body: &Value, client_hint: Option<&str>) -> anyhow::Result<NormalizedChatPayload> {
    let extracted = extract_message_from_request_body(parsed_body)?;
    let messages_value = serde_json::to_value(&extracted.messages)?;
    let mut messages = filter_valid_chat_messages(Some(&messages_value));
    let raw_message_count = parsed_body.get("messages").and_then(Value::as_array).map(|a| a.len()).unwrap_or(0);
    let model_lower = extracted.model.trim().to_lowercase();
    let is_agentic = model_lower.contains("codex") || model_lower.contains("gpt-5") || model_lower.contains("gpt-4.1");
    let client = client_hint.unwrap_or("").trim().to_lowercase();
    let max_messages =
        if client == "forge" || client == "copilot" { *DEFAULT_NATIVE_FORGE_CHAT_MAX_MESSAGES } else { *DEFAULT_NATIVE_OPENAI_CHAT_MAX_MESSAGES };
    let mut truncated = false;
    if is_agentic && max_messages > 0 && messages.len() > max_messages {
        let is_system = |m: &Value| matches!(m.get("role").and_then(Value::as_str), Some("system") | Some("developer"));
        let system: Vec<Value> = messages.iter().filter(|m| m.is_object() && is_system(m)).cloned().collect();
        let non_system: Vec<Value> = messages.iter().filter(|m| m.is_object() && !is_system(m)).cloned().collect();
        let reserved = if non_system.is_empty() { 0 } else { (max_messages - system.len().min(max_messages - 1)).max(1) };
        let kept_system = max_messages.saturating_sub(reserved);
        let mut next = js_slice_last(&system, kept_system);
        next.extend(js_slice_last(&non_system, reserved));
        messages = next;
        truncated = messages.len() < raw_message_count;
    }
    let mut payload = parsed_body.as_object().cloned().unwrap_or_default();
    payload.insert("model".into(), json!(extracted.model));
    payload.insert("messages".into(), Value::Array(messages.clone()));
    payload.shift_remove("__native_client_hint");
    if let Some(max_tokens) = extracted.max_tokens {
        payload.insert("max_tokens".into(), js_num_value(max_tokens));
    }
    let reasoning_missing = !payload.contains_key("reasoning");
    if reasoning_missing {
        if let Some(effort) = payload.get("reasoning_effort").cloned() {
            payload.insert("reasoning".into(), effort);
        }
    }
    let normalized_message_count = messages.len();
    Ok(NormalizedChatPayload {
        payload: Value::Object(payload),
        raw_message_count,
        normalized_message_count,
        collapsed: normalized_message_count < raw_message_count,
        truncated,
        model_id: extracted.model,
        max_messages_applied: max_messages,
    })
}

// ---------------------------------------------------------------------------
// Owner scope and provider pins
// ---------------------------------------------------------------------------

static NATIVE_RESPONSES_HASH_SECRET: Lazy<String> = Lazy::new(|| {
    env::raw("NATIVE_RESPONSES_HASH_SECRET")
        .filter(|s| !s.is_empty())
        .or_else(|| env::raw("API_KEY_HASH_SECRET").filter(|s| !s.is_empty()))
        .unwrap_or_else(|| "anygpt-native-responses".into())
        .trim()
        .to_string()
});

static PIN_TTL_SECONDS: Lazy<u64> = Lazy::new(|| {
    let raw = env::number("NATIVE_RESPONSES_PROVIDER_PIN_TTL_SECONDS", 12.0 * 60.0 * 60.0);
    if raw.is_finite() && raw > 0.0 {
        raw.floor().max(60.0) as u64
    } else {
        12 * 60 * 60
    }
});

static PIN_MEMORY_MAX_ENTRIES: Lazy<usize> = Lazy::new(|| {
    let raw = env::number("NATIVE_RESPONSES_PROVIDER_PIN_MEMORY_MAX_ENTRIES", 512.0);
    if raw.is_finite() && raw > 0.0 {
        raw.floor().max(16.0) as usize
    } else {
        512
    }
});

pub const NATIVE_RESPONSES_PROVIDER_PIN_REDIS_PREFIX: &str = "api:native_responses_provider_pin:";

static PIN_MEMORY: Lazy<Mutex<IndexMap<String, (String, i64)>>> = Lazy::new(|| Mutex::new(IndexMap::new()));

/// `deriveNativeResponsesScopedHash(context, value, length)` (PBKDF2; computed on the
/// blocking pool).
pub async fn derive_native_responses_scoped_hash(context: &str, value: &str, length: usize) -> String {
    let normalized_value = value.trim().to_string();
    if normalized_value.is_empty() {
        return String::new();
    }
    let ctx = if context.trim().is_empty() { "native-responses".to_string() } else { context.trim().to_string() };
    let secret = format!("{}:{ctx}", *NATIVE_RESPONSES_HASH_SECRET);
    let digest = match tokio::task::spawn_blocking(move || hash_token_with_secret(&normalized_value, &secret)).await {
        Ok(d) => d,
        Err(_) => return String::new(),
    };
    digest.chars().take(length.max(8)).collect()
}

/// `buildNativeResponsesOwnerScope(request)`: `user:<id>`, else `key:<hash>`.
pub async fn build_native_responses_owner_scope(request: &Request) -> Option<String> {
    if let Some(user_id) = request.user_id().map(|u| u.trim().to_string()).filter(|u| !u.is_empty()) {
        return Some(format!("user:{user_id}"));
    }
    let api_key = request.api_key().map(|k| k.trim().to_string()).filter(|k| !k.is_empty())?;
    let derived = derive_native_responses_scoped_hash("owner-scope", &api_key, 24).await;
    if derived.is_empty() {
        Some(format!("key:{}", slice_chars(&api_key, 8)))
    } else {
        Some(format!("key:{derived}"))
    }
}

fn prune_expired_pins(map: &mut IndexMap<String, (String, i64)>, now: i64) {
    map.retain(|_, (_, exp)| *exp > now);
}

fn cache_pin(storage_key: &str, provider_id: &str) {
    let key = storage_key.trim();
    let pid = provider_id.trim();
    if key.is_empty() || pid.is_empty() {
        return;
    }
    let mut map = PIN_MEMORY.lock();
    map.shift_remove(key);
    map.insert(key.to_string(), (pid.to_string(), now_ms() + (*PIN_TTL_SECONDS as i64) * 1000));
    while map.len() > *PIN_MEMORY_MAX_ENTRIES {
        if map.shift_remove_index(0).is_none() {
            break;
        }
    }
}

/// `buildNativeResponsesProviderPinStorageKey({ ownerScope, family, threadKey })`
pub async fn build_native_responses_provider_pin_storage_key(owner_scope: Option<&str>, family: NativeFamily, thread_key: &str) -> String {
    let thread = thread_key.trim();
    if thread.is_empty() {
        return String::new();
    }
    let owner = owner_scope.map(str::trim).filter(|s| !s.is_empty()).unwrap_or("anon");
    let material = format!("{owner}|{}|{thread}", family.as_str());
    let digest = derive_native_responses_scoped_hash("provider-pin-storage", &material, 64).await;
    if !digest.is_empty() {
        return format!("{NATIVE_RESPONSES_PROVIDER_PIN_REDIS_PREFIX}{digest}");
    }
    use base64::Engine;
    let fallback = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(material.as_bytes());
    format!("{NATIVE_RESPONSES_PROVIDER_PIN_REDIS_PREFIX}{}", slice_chars(&fallback, 96))
}

/// `extractNativeResponsesProviderPinThreadKey(payload, request)`
pub fn extract_native_responses_provider_pin_thread_key(payload: &Map<String, Value>, request: &Request) -> String {
    let from_payload = |k: &str| payload.get(k).and_then(Value::as_str).map(str::to_string);
    let candidates = [
        from_payload("prompt_cache_key"),
        from_payload("session_id"),
        from_payload("conversation_id"),
        read_trace_header(request, "x-client-request-id"),
        read_trace_header(request, "session_id"),
        read_trace_header(request, "x-session-id"),
    ];
    for c in candidates.into_iter().flatten() {
        let t = c.trim();
        if !t.is_empty() {
            return slice_chars(t, 256);
        }
    }
    String::new()
}

/// `loadNativeResponsesProviderPin(...)`
pub async fn load_native_responses_provider_pin(owner_scope: Option<&str>, family: NativeFamily, thread_key: &str) -> String {
    let storage_key = build_native_responses_provider_pin_storage_key(owner_scope, family, thread_key).await;
    if storage_key.is_empty() {
        return String::new();
    }
    {
        let now = now_ms();
        let mut map = PIN_MEMORY.lock();
        prune_expired_pins(&mut map, now);
        if let Some((pid, exp)) = map.get(&storage_key).cloned() {
            if exp > now {
                return pid;
            }
            map.shift_remove(&storage_key);
        }
    }
    let Some(redis) = db::redis() else { return String::new() };
    match redis.get(&storage_key).await {
        Ok(raw) => {
            let pid = raw.map(|r| r.trim().to_string()).unwrap_or_default();
            if pid.is_empty() {
                return String::new();
            }
            cache_pin(&storage_key, &pid);
            pid
        }
        Err(e) => {
            tracing::warn!("[NativeResponses] Failed to load provider pin: {e}");
            String::new()
        }
    }
}

/// `saveNativeResponsesProviderPin(...)`
pub async fn save_native_responses_provider_pin(owner_scope: Option<&str>, family: NativeFamily, thread_key: &str, provider_id: &str) {
    let storage_key = build_native_responses_provider_pin_storage_key(owner_scope, family, thread_key).await;
    let pid = provider_id.trim();
    if storage_key.is_empty() || pid.is_empty() {
        return;
    }
    cache_pin(&storage_key, pid);
    let Some(redis) = db::redis() else { return };
    let ttl = PIN_TTL_SECONDS.to_string();
    if let Err(e) = redis.set(&storage_key, pid, &["EX", &ttl]).await {
        tracing::warn!("[NativeResponses] Failed to persist provider pin: {e}");
    }
}

// ---------------------------------------------------------------------------
// History entries
// ---------------------------------------------------------------------------

/// `isNativeResponsesHistoryEntryUsable(entry, ownerScope)` (also the replay check).
pub fn is_native_responses_history_entry_usable(entry: &StoredResponsesHistoryEntry, owner_scope: Option<&str>) -> bool {
    let entry_owner = entry.owner_scope.as_deref().map(str::trim).unwrap_or("");
    if let Some(owner) = owner_scope.filter(|o| !o.is_empty()) {
        if !entry_owner.is_empty() && entry_owner != owner {
            return false;
        }
    }
    if let Some(f) = canonicalize_native_family(entry.provider_family.as_deref().unwrap_or("")) {
        if !f.is_openai_compatible() {
            return false;
        }
    }
    true
}

/// `canUseNativeResponsesUpstreamContinuation(entry, { ownerScope, routedFamily, providerId })`
pub fn can_use_native_responses_upstream_continuation(entry: &StoredResponsesHistoryEntry, owner_scope: Option<&str>, routed_family: NativeFamily, provider_id: &str) -> bool {
    if !is_native_responses_history_entry_usable(entry, owner_scope) {
        return false;
    }
    if canonicalize_native_family(entry.provider_family.as_deref().unwrap_or("")) != Some(routed_family) {
        return false;
    }
    let entry_provider = entry.provider_id.as_deref().map(str::trim).unwrap_or("");
    if entry_provider.is_empty() || entry_provider != provider_id {
        return false;
    }
    entry.upstream_response_id.as_deref().is_some_and(|u| !u.trim().is_empty())
}

/// `rewriteNativeResponsesResponseObject(payload, proxyResponseId)`
pub fn rewrite_native_responses_response_object(payload: &Value, proxy_response_id: &str) -> Value {
    let Value::Object(obj) = payload else { return payload.clone() };
    let mut rewritten = obj.clone();
    rewritten.insert("id".into(), json!(proxy_response_id));
    if trimmed_str(rewritten.get("response_id")).is_some() {
        rewritten.insert("response_id".into(), json!(proxy_response_id));
    }
    Value::Object(rewritten)
}

/// `rewriteNativeResponsesEventPayload(eventPayload, proxyResponseId)`
pub fn rewrite_native_responses_event_payload(payload: &Value, proxy_response_id: &str) -> Value {
    let Value::Object(obj) = payload else { return payload.clone() };
    let mut rewritten = obj.clone();
    if trimmed_str(rewritten.get("response_id")).is_some() {
        rewritten.insert("response_id".into(), json!(proxy_response_id));
    }
    if let Some(resp) = rewritten.get("response") {
        if resp.is_object() || resp.is_array() {
            let next = rewrite_native_responses_response_object(resp, proxy_response_id);
            rewritten.insert("response".into(), next);
        }
    }
    Value::Object(rewritten)
}

/// `serializeSseEvent(eventName, data)`
pub fn serialize_sse_event(event_name: Option<&str>, data: &str) -> String {
    let mut out = String::with_capacity(data.len() + 32);
    if let Some(e) = event_name.filter(|e| !e.trim().is_empty()) {
        out.push_str("event: ");
        out.push_str(e);
        out.push('\n');
    }
    for line in data.split('\n') {
        out.push_str("data: ");
        out.push_str(line);
        out.push('\n');
    }
    out.push('\n');
    out
}

// ---------------------------------------------------------------------------
// Tool calls
// ---------------------------------------------------------------------------

/// `getNativeResponsesToolCallKey(rawCall)`
pub fn get_native_responses_tool_call_key(raw: &Value) -> Option<String> {
    if !raw.is_object() {
        return None;
    }
    if let Some(call_id) = trimmed_str(raw.get("call_id")).or_else(|| trimmed_str(raw.get("tool_call_id"))) {
        return Some(format!("call:{call_id}"));
    }
    if let Some(id) = trimmed_str(raw.get("id")) {
        return Some(format!("id:{id}"));
    }
    let name = trimmed_str(raw.get("name")).or_else(|| match raw.get("function") {
        Some(Value::Object(f)) => trimmed_str(f.get("name")),
        _ => None,
    });
    name.map(|n| format!("name:{n}"))
}

/// `normalizeNativeResponsesToolCall(rawCall)`
pub fn normalize_native_responses_tool_call(raw: &Value) -> Option<Value> {
    if !raw.is_object() {
        return None;
    }
    let function_payload = match raw.get("function") {
        Some(f @ Value::Object(_)) | Some(f @ Value::Array(_)) => f,
        _ => raw,
    };
    let name = trimmed_str(function_payload.get("name")).or_else(|| trimmed_str(raw.get("name")))?;
    let mut normalized = Map::new();
    normalized.insert("name".into(), json!(name));
    let arguments = function_payload.get("arguments").or_else(|| raw.get("arguments")).cloned().unwrap_or_else(|| json!("{}"));
    normalized.insert("arguments".into(), arguments);
    normalized.insert("status".into(), json!(trimmed_str(raw.get("status")).unwrap_or_else(|| "completed".into())));
    if let Some(id) = trimmed_str(raw.get("id")) {
        normalized.insert("id".into(), json!(id));
    }
    if let Some(call_id) = trimmed_str(raw.get("call_id")).or_else(|| trimmed_str(raw.get("tool_call_id"))) {
        normalized.insert("call_id".into(), json!(call_id));
    }
    Some(Value::Object(normalized))
}

/// `upsertNativeResponsesToolCall(toolCalls, rawCall)`
pub fn upsert_native_responses_tool_call(tool_calls: &mut Vec<Value>, raw: &Value) {
    let Some(normalized) = normalize_native_responses_tool_call(raw) else { return };
    let key = get_native_responses_tool_call_key(&normalized);
    let index = key.as_ref().and_then(|k| tool_calls.iter().position(|e| get_native_responses_tool_call_key(e).as_ref() == Some(k)));
    match index {
        Some(i) => {
            let mut merged = tool_calls[i].as_object().cloned().unwrap_or_default();
            if let Value::Object(n) = normalized {
                for (k, v) in n {
                    merged.insert(k, v);
                }
            }
            tool_calls[i] = Value::Object(merged);
        }
        None => tool_calls.push(normalized),
    }
}

/// `collectNativeResponsesToolCallsFromItem(toolCalls, item)`
pub fn collect_native_responses_tool_calls_from_item(tool_calls: &mut Vec<Value>, item: &Value) {
    if !item.is_object() {
        return;
    }
    if item.get("type").and_then(Value::as_str) == Some("function_call") {
        upsert_native_responses_tool_call(tool_calls, item);
        return;
    }
    let Some(Value::Array(content)) = item.get("content") else { return };
    for part in content {
        if part.get("type").and_then(Value::as_str) == Some("tool_calls") {
            if let Some(Value::Array(calls)) = part.get("tool_calls") {
                for call in calls {
                    upsert_native_responses_tool_call(tool_calls, call);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Reasoning
// ---------------------------------------------------------------------------

/// `collectNativeResponsesReasoningText(value)`
pub fn collect_native_responses_reasoning_text(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => items
            .iter()
            .map(|e| {
                for k in ["text", "content", "output_text"] {
                    if let Some(Value::String(s)) = e.get(k) {
                        return s.clone();
                    }
                }
                String::new()
            })
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// `extractNativeResponsesReasoningDetails(responsePayload)`
pub fn extract_native_responses_reasoning_details(payload: &Value) -> StoredOutputOptions {
    let output: &[Value] = payload.get("output").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]);
    let reasoning_items: Vec<&Value> = output.iter().filter(|i| i.get("type").and_then(Value::as_str) == Some("reasoning")).collect();
    if let Some(primary) = reasoning_items.last() {
        let merged_summary: Vec<Value> = reasoning_items.iter().flat_map(|i| i.get("summary").and_then(Value::as_array).cloned().unwrap_or_default()).collect();
        let merged_content: Vec<Value> = reasoning_items.iter().flat_map(|i| i.get("content").and_then(Value::as_array).cloned().unwrap_or_default()).collect();
        let summary_value = Value::Array(merged_summary.clone());
        let content_value = Value::Array(merged_content.clone());
        let text = {
            let s = collect_native_responses_reasoning_text(Some(&summary_value));
            if s.is_empty() {
                collect_native_responses_reasoning_text(Some(&content_value))
            } else {
                s
            }
        };
        return StoredOutputOptions {
            reasoning_text: (!text.is_empty()).then_some(text),
            reasoning_id: trimmed_str(primary.get("id")),
            reasoning_status: trimmed_str(primary.get("status")),
            reasoning_summary: (!merged_summary.is_empty()).then_some(merged_summary),
            reasoning_encrypted_content: primary.get("encrypted_content").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string),
            reasoning_content: (!merged_content.is_empty()).then_some(merged_content),
        };
    }
    let first_array = |a: &str, b: &str| payload.get(a).and_then(Value::as_array).or_else(|| payload.get(b).and_then(Value::as_array)).cloned();
    let fallback_summary = first_array("reasoningSummary", "reasoning_summary");
    let fallback_content = first_array("reasoningContent", "reasoning_content");
    let fallback_encrypted = payload
        .get("reasoningEncryptedContent")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| payload.get("reasoning_encrypted_content").and_then(Value::as_str).filter(|s| !s.is_empty()))
        .map(str::to_string);
    let summary_text = collect_native_responses_reasoning_text(fallback_summary.as_ref().map(|v| Value::Array(v.clone())).as_ref());
    let content_text = collect_native_responses_reasoning_text(fallback_content.as_ref().map(|v| Value::Array(v.clone())).as_ref());
    let candidates: Vec<Option<String>> = vec![
        payload.get("reasoningText").and_then(Value::as_str).map(str::to_string),
        payload.get("reasoning_text").and_then(Value::as_str).map(str::to_string),
        payload.get("reasoning").and_then(Value::as_str).map(str::to_string),
        Some(summary_text),
        Some(content_text),
        payload.get("reasoningContent").and_then(Value::as_str).map(str::to_string),
        payload.get("reasoning_content").and_then(Value::as_str).map(str::to_string),
    ];
    let text = candidates.into_iter().flatten().find(|s| !s.trim().is_empty()).map(|s| s.trim().to_string());
    StoredOutputOptions {
        reasoning_text: text,
        reasoning_summary: fallback_summary.filter(|s| !s.is_empty()),
        reasoning_content: fallback_content.filter(|c| !c.is_empty()),
        reasoning_encrypted_content: fallback_encrypted,
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Persistence
// ---------------------------------------------------------------------------

/// `NativeResponsesHistoryContext`
#[derive(Debug, Clone)]
pub struct NativeResponsesHistoryContext {
    pub proxy_response_id: String,
    pub owner_scope: Option<String>,
    pub input_delta: Vec<Value>,
    pub merged_input: Vec<Value>,
    pub previous_entry: Option<StoredResponsesHistoryEntry>,
    /// `fresh` | `replay` | `native-upstream`
    pub continuation_mode: &'static str,
    pub storage_plan_override: Option<ResponsesHistoryStoragePlan>,
}

/// `persistNativeResponsesHistoryEntry({ context, responsePayload, modelId, request,
/// routedFamily, providerId, upstreamResponseId })`
pub async fn persist_native_responses_history_entry(
    context: &NativeResponsesHistoryContext,
    response_payload: &Value,
    model_id: Option<&str>,
    request: &Request,
    routed_family: NativeFamily,
    provider_id: &str,
    upstream_response_id: Option<&str>,
) {
    let proxy_id = context.proxy_response_id.trim();
    let response_id = if proxy_id.is_empty() { trimmed_str(response_payload.get("id")).unwrap_or_default() } else { proxy_id.to_string() };
    if response_id.is_empty() {
        return;
    }
    let upstream_id = upstream_response_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| trimmed_str(response_payload.get("id")).filter(|id| *id != response_id));
    let model = trimmed_str(response_payload.get("model"))
        .or_else(|| model_id.map(str::trim).filter(|m| !m.is_empty()).map(str::to_string))
        .unwrap_or_else(|| "unknown".into());
    let created = match response_payload.get("created") {
        Some(Value::Number(n)) if n.as_f64().is_some_and(f64::is_finite) => n.as_f64().unwrap_or(0.0).floor(),
        _ => (now_ms() as f64 / 1000.0).floor(),
    };
    let output_text = response_payload.get("output_text").and_then(Value::as_str).unwrap_or("").to_string();
    let tool_calls: Option<Vec<Value>> = response_payload.get("tool_calls").and_then(Value::as_array).cloned();
    let reasoning = extract_native_responses_reasoning_details(response_payload);
    let output = match response_payload.get("output") {
        Some(Value::Array(o)) => o.clone(),
        _ => build_stored_responses_history_output(&output_text, tool_calls.as_deref(), reasoning),
    };
    let plan = match &context.storage_plan_override {
        Some(p) => p.clone(),
        None => build_responses_history_storage_plan(context.previous_entry.as_ref(), &context.input_delta, &context.merged_input),
    };
    let mut entry = StoredResponsesHistoryEntry {
        id: response_id.clone(),
        model: model.clone(),
        output,
        output_text,
        created,
        owner_scope: context.owner_scope.clone(),
        provider_family: Some(routed_family.as_str().into()),
        provider_id: Some(provider_id.to_string()),
        upstream_response_id: upstream_id.clone(),
        ..Default::default()
    };
    plan.apply_to(&mut entry);
    // `saveResponsesHistoryEntry` logs and swallows its own storage failures in the
    // port, so the TS catch-and-log around it has nothing left to catch.
    let _ = (request, &model);
    save_responses_history_entry(&entry).await;
}

// ---------------------------------------------------------------------------
// Tool schemas
// ---------------------------------------------------------------------------

/// `sanitizeNativeToolSchema(schema)`: array schemas without `items` /
/// `prefixItems` get `items: { type: 'string' }`.
pub fn sanitize_native_tool_schema(schema: &Value) -> Value {
    match schema {
        Value::Array(items) => Value::Array(items.iter().map(sanitize_native_tool_schema).collect()),
        Value::Object(obj) => {
            let mut normalized = Map::new();
            for (k, v) in obj {
                normalized.insert(k.clone(), sanitize_native_tool_schema(v));
            }
            let type_list: Vec<String> = match normalized.get("type") {
                Some(Value::Array(t)) => t.iter().filter_map(Value::as_str).map(str::to_lowercase).collect(),
                Some(Value::String(s)) => vec![s.to_lowercase()],
                _ => Vec::new(),
            };
            if type_list.iter().any(|t| t == "array") && !normalized.contains_key("items") && !normalized.contains_key("prefixItems") {
                normalized.insert("items".into(), json!({"type": "string"}));
            }
            Value::Object(normalized)
        }
        other => other.clone(),
    }
}

/// `sanitizeOpenAIResponseToolSchemas(payload)`
pub fn sanitize_openai_response_tool_schemas(payload: &Value) -> Value {
    let Value::Object(obj) = payload else { return payload.clone() };
    let Some(Value::Array(tools)) = obj.get("tools") else { return payload.clone() };
    if tools.is_empty() {
        return payload.clone();
    }
    let sanitized: Vec<Value> = tools
        .iter()
        .map(|tool| {
            let Value::Object(t) = tool else { return tool.clone() };
            let mut nt = t.clone();
            if let Some(params @ Value::Object(_)) = t.get("parameters") {
                nt.insert("parameters".into(), sanitize_native_tool_schema(params));
            }
            if let Some(Value::Object(f)) = t.get("function") {
                let mut nf = f.clone();
                if let Some(params @ Value::Object(_)) = f.get("parameters") {
                    nf.insert("parameters".into(), sanitize_native_tool_schema(params));
                }
                nt.insert("function".into(), Value::Object(nf));
            }
            Value::Object(nt)
        })
        .collect();
    let mut out = obj.clone();
    out.insert("tools".into(), Value::Array(sanitized));
    Value::Object(out)
}

// ---------------------------------------------------------------------------
// Usage
// ---------------------------------------------------------------------------

/// `extractNativeUsage(family, payload)`
pub fn extract_native_usage(family: NativeFamily, payload: &Value) -> UsageTokens {
    if family == NativeFamily::Gemini {
        let meta = payload.get("usageMetadata");
        let num = |k: &str| match meta.and_then(|m| m.get(k)) {
            Some(Value::Number(n)) => n.as_f64(),
            _ => None,
        };
        return UsageTokens { prompt_tokens: num("promptTokenCount"), completion_tokens: num("candidatesTokenCount"), total_tokens: num("totalTokenCount") };
    }
    let usage = payload.get("usage").filter(|u| truthy(Some(u)));
    let message_usage = payload.get("message").and_then(|m| m.get("usage")).filter(|u| truthy(Some(u)));
    extract_usage_tokens(usage.or(message_usage).unwrap_or(payload))
}

/// A JS number as JSON (whole numbers as integers, like `JSON.stringify`).
pub(crate) fn js_num_value(n: f64) -> Value {
    if n.is_finite() && n.fract() == 0.0 && n.abs() < 9.0e15 {
        json!(n as i64)
    } else {
        serde_json::Number::from_f64(n).map(Value::Number).unwrap_or(Value::Null)
    }
}
