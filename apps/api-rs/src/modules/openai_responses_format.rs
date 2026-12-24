//! Port of `apps/api/modules/openaiResponsesFormat.ts`.
//!
//! Builders for OpenAI Responses API objects: output items (message, reasoning,
//! function_call), usage, the response object and the streaming event envelopes.
//!
//! Option bags (`options = {}` in the TS) are `Default`-able structs; loose shapes
//! (`any`, `Record<string, any>`) are `serde_json::Value`.

use serde_json::{json, Map, Value};

use crate::modules::token_estimation::js_json_stringify;

fn create_random_id(prefix: &str) -> String {
    format!("{prefix}_{}", uuid::Uuid::new_v4().simple())
}

/// Non-empty trimmed string (`typeof v === 'string' && v.trim() ? v.trim() : undefined`).
fn trimmed(v: Option<&Value>) -> Option<String> {
    let s = crate::modules::error_classification::js_trim(v?.as_str()?);
    if s.is_empty() {
        None
    } else {
        Some(s.to_string())
    }
}

/// Drop the first `n` UTF-16 units (`str.slice(n)`) for the ASCII prefixes used here.
fn slice_from(s: &str, n: usize) -> String {
    s.chars().skip(n).collect()
}

fn serialize_tool_arguments(raw: Option<&Value>) -> String {
    match raw {
        None => "{}".into(),
        Some(Value::String(s)) => s.clone(),
        Some(v) => js_json_stringify(v),
    }
}

fn normalize_function_call_item_id(raw_id: Option<&Value>, call_id: Option<&str>) -> String {
    let value = trimmed(raw_id).unwrap_or_default();
    if value.starts_with("fc_") {
        return value;
    }
    if value.starts_with("call_") {
        return format!("fc_{}", slice_from(&value, 5));
    }
    let normalized_call_id = call_id.map(crate::modules::error_classification::js_trim).unwrap_or("");
    if normalized_call_id.starts_with("call_") {
        return format!("fc_{}", slice_from(normalized_call_id, 5));
    }
    if !value.is_empty() {
        return format!("fc_{value}");
    }
    create_random_id("fc")
}

fn build_responses_function_call_item(raw_call: &Value, status: &str) -> Option<Value> {
    let raw = raw_call.as_object()?;
    // `rawCall.function && typeof rawCall.function === 'object' ? rawCall.function : rawCall`
    let function_payload = match raw.get("function") {
        Some(f @ (Value::Object(_) | Value::Array(_))) => f,
        _ => raw_call,
    };
    let name = trimmed(function_payload.get("name")).or_else(|| trimmed(raw.get("name")))?;
    let call_id = trimmed(raw.get("call_id")).or_else(|| trimmed(raw.get("tool_call_id")));
    let id = normalize_function_call_item_id(raw.get("id"), call_id.as_deref());
    // `functionPayload?.arguments ?? rawCall?.arguments`
    let args = match function_payload.get("arguments") {
        Some(v) if !v.is_null() => Some(v),
        _ => raw.get("arguments"),
    };
    let call_id = call_id.unwrap_or_else(|| format!("call_{}", slice_from(&id, 3)));
    Some(json!({
        "id": id,
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": serialize_tool_arguments(args),
        "status": status,
    }))
}

pub fn create_responses_item_id(prefix: &str) -> String {
    create_random_id(if prefix.is_empty() { "msg" } else { prefix })
}

#[derive(Debug, Clone, Default)]
pub struct MessageItemOptions {
    pub id: Option<String>,
    pub status: Option<String>,
    pub extra_content_parts: Option<Vec<Value>>,
}

fn non_empty(v: &Option<String>) -> Option<&str> {
    v.as_deref().filter(|s| !s.is_empty())
}

pub fn create_responses_message_item(text: &str, options: MessageItemOptions) -> Value {
    let mut content = vec![json!({ "type": "output_text", "text": text })];
    if let Some(extra) = options.extra_content_parts {
        content.extend(extra);
    }
    json!({
        "id": non_empty(&options.id).map(str::to_string).unwrap_or_else(|| create_random_id("msg")),
        "type": "message",
        "role": "assistant",
        "status": non_empty(&options.status).unwrap_or("completed"),
        "content": content,
    })
}

#[derive(Debug, Clone, Default)]
pub struct ReasoningItemOptions {
    pub id: Option<String>,
    pub status: Option<String>,
    pub summary: Option<Vec<Value>>,
    pub encrypted_content: Option<String>,
    pub content: Option<Vec<Value>>,
}

pub fn create_responses_reasoning_item(text: &str, options: ReasoningItemOptions) -> Value {
    let summary = match options.summary {
        Some(s) => s,
        None if !text.is_empty() => vec![json!({ "type": "summary_text", "text": text })],
        None => Vec::new(),
    };
    let mut m = Map::new();
    m.insert(
        "id".into(),
        Value::String(non_empty(&options.id).map(str::to_string).unwrap_or_else(|| create_random_id("rs"))),
    );
    m.insert("type".into(), json!("reasoning"));
    m.insert("status".into(), json!(non_empty(&options.status).unwrap_or("completed")));
    m.insert("summary".into(), Value::Array(summary));
    if let Some(enc) = options.encrypted_content.filter(|s| !s.is_empty()) {
        m.insert("encrypted_content".into(), Value::String(enc));
    }
    if let Some(content) = options.content {
        m.insert("content".into(), Value::Array(content));
    }
    Value::Object(m)
}

#[derive(Debug, Clone, Default)]
pub struct OutputItemsOptions {
    pub message_id: Option<String>,
    pub message_status: Option<String>,
    pub function_call_status: Option<String>,
    pub reasoning_text: Option<String>,
    pub reasoning_id: Option<String>,
    pub reasoning_status: Option<String>,
    pub reasoning_summary: Option<Vec<Value>>,
    pub reasoning_encrypted_content: Option<String>,
    pub reasoning_content: Option<Vec<Value>>,
}

pub fn build_responses_output_items(output_text: &str, tool_calls: Option<&[Value]>, options: &OutputItemsOptions) -> Vec<Value> {
    let mut items = Vec::new();
    let reasoning_text = options.reasoning_text.clone().unwrap_or_default();
    let has_reasoning_payload = !reasoning_text.is_empty()
        || options.reasoning_summary.as_ref().is_some_and(|s| !s.is_empty())
        || options.reasoning_encrypted_content.as_ref().is_some_and(|s| !s.is_empty())
        || options.reasoning_content.as_ref().is_some_and(|s| !s.is_empty());
    let fc_status = non_empty(&options.function_call_status).unwrap_or("completed");
    let normalized_tool_calls: Vec<Value> = tool_calls
        .unwrap_or(&[])
        .iter()
        .filter_map(|call| build_responses_function_call_item(call, fc_status))
        .collect();
    let extra = if normalized_tool_calls.is_empty() {
        Vec::new()
    } else {
        vec![json!({ "type": "tool_calls", "tool_calls": normalized_tool_calls.clone() })]
    };
    if has_reasoning_payload {
        items.push(create_responses_reasoning_item(
            &reasoning_text,
            ReasoningItemOptions {
                id: options.reasoning_id.clone(),
                status: Some(non_empty(&options.reasoning_status).unwrap_or("completed").to_string()),
                summary: options.reasoning_summary.clone(),
                encrypted_content: options.reasoning_encrypted_content.clone(),
                content: options.reasoning_content.clone(),
            },
        ));
    }
    items.push(create_responses_message_item(
        output_text,
        MessageItemOptions {
            id: options.message_id.clone(),
            status: Some(non_empty(&options.message_status).unwrap_or("completed").to_string()),
            extra_content_parts: Some(extra),
        },
    ));
    items.extend(normalized_tool_calls);
    items
}

/// Responses-style usage from `{input_tokens|prompt_tokens, output_tokens|completion_tokens,
/// total_tokens}`; only numeric fields count (`typeof x === 'number'`).
pub fn build_responses_usage(usage: Option<&Value>) -> Value {
    let num = |k: &str| usage.and_then(|u| u.get(k)).filter(|v| v.is_number()).cloned();
    let input = num("input_tokens").or_else(|| num("prompt_tokens"));
    let output = num("output_tokens").or_else(|| num("completion_tokens"));
    let total = num("total_tokens").or_else(|| {
        if input.is_none() && output.is_none() {
            return None;
        }
        // `(inputTokens || 0) + (outputTokens || 0)`
        let f = |v: &Option<Value>| v.as_ref().and_then(|x| x.as_f64()).filter(|x| !x.is_nan()).unwrap_or(0.0);
        Some(number_value(f(&input) + f(&output)))
    });
    let mut m = Map::new();
    if let Some(i) = input {
        m.insert("input_tokens".into(), i);
        m.insert("input_tokens_details".into(), json!({ "cached_tokens": 0 }));
    }
    if let Some(o) = output {
        m.insert("output_tokens".into(), o);
        m.insert("output_tokens_details".into(), json!({ "reasoning_tokens": 0 }));
    }
    if let Some(t) = total {
        m.insert("total_tokens".into(), t);
    }
    Value::Object(m)
}

/// JSON number for an f64, integral values as integers (like JS).
fn number_value(n: f64) -> Value {
    if n.fract() == 0.0 && n.abs() < 9.0e15 {
        json!(n as i64)
    } else {
        json!(n)
    }
}

#[derive(Debug, Clone, Default)]
pub struct ResponseObjectParams {
    pub id: String,
    pub created: i64,
    pub model: String,
    pub output_text: String,
    pub tool_calls: Option<Vec<Value>>,
    pub status: Option<String>,
    pub output: OutputItemsOptions,
    pub usage: Option<Value>,
}

pub fn build_responses_response_object(params: &ResponseObjectParams) -> Value {
    let usage = build_responses_usage(params.usage.as_ref());
    let output = build_responses_output_items(&params.output_text, params.tool_calls.as_deref(), &params.output);
    let mut m = Map::new();
    m.insert("id".into(), json!(params.id));
    m.insert("object".into(), json!("response"));
    m.insert("created".into(), json!(params.created));
    m.insert("created_at".into(), json!(params.created));
    m.insert("model".into(), json!(params.model));
    m.insert("status".into(), json!(non_empty(&params.status).unwrap_or("completed")));
    m.insert("output".into(), Value::Array(output));
    m.insert("output_text".into(), json!(params.output_text));
    if usage.as_object().is_some_and(|u| !u.is_empty()) {
        m.insert("usage".into(), usage);
    }
    Value::Object(m)
}

fn create_event(kind: &str, payload: Vec<(&str, Value)>) -> Value {
    let mut m = Map::new();
    m.insert("event_id".into(), Value::String(create_random_id("evt")));
    m.insert("type".into(), Value::String(kind.to_string()));
    for (k, v) in payload {
        m.insert(k.to_string(), v);
    }
    Value::Object(m)
}

pub fn build_responses_created_event(response_body: Value) -> Value {
    create_event("response.created", vec![("response", response_body)])
}

pub fn build_responses_completed_event(response_body: Value) -> Value {
    create_event("response.completed", vec![("response", response_body)])
}

pub fn build_responses_output_item_added_event(response_id: &str, output_index: Option<i64>, item: Value) -> Value {
    create_event(
        "response.output_item.added",
        vec![("response_id", json!(response_id)), ("output_index", json!(output_index.unwrap_or(0))), ("item", item)],
    )
}

pub fn build_responses_output_item_done_event(response_id: &str, output_index: Option<i64>, item: Value) -> Value {
    create_event(
        "response.output_item.done",
        vec![("response_id", json!(response_id)), ("output_index", json!(output_index.unwrap_or(0))), ("item", item)],
    )
}

fn content_event(
    kind: &str,
    response_id: &str,
    item_id: &str,
    output_index: Option<i64>,
    content_index: Option<i64>,
    last: (&str, Value),
) -> Value {
    create_event(
        kind,
        vec![
            ("response_id", json!(response_id)),
            ("item_id", json!(item_id)),
            ("output_index", json!(output_index.unwrap_or(0))),
            ("content_index", json!(content_index.unwrap_or(0))),
            last,
        ],
    )
}

pub fn build_responses_content_part_added_event(
    response_id: &str,
    item_id: &str,
    output_index: Option<i64>,
    content_index: Option<i64>,
    part: Value,
) -> Value {
    content_event("response.content_part.added", response_id, item_id, output_index, content_index, ("part", part))
}

pub fn build_responses_content_part_done_event(
    response_id: &str,
    item_id: &str,
    output_index: Option<i64>,
    content_index: Option<i64>,
    part: Value,
) -> Value {
    content_event("response.content_part.done", response_id, item_id, output_index, content_index, ("part", part))
}

pub fn build_responses_output_text_delta_event(
    response_id: &str,
    item_id: &str,
    output_index: Option<i64>,
    content_index: Option<i64>,
    delta: &str,
) -> Value {
    content_event("response.output_text.delta", response_id, item_id, output_index, content_index, ("delta", json!(delta)))
}

pub fn build_responses_output_text_done_event(
    response_id: &str,
    item_id: &str,
    output_index: Option<i64>,
    content_index: Option<i64>,
    text: &str,
) -> Value {
    content_event("response.output_text.done", response_id, item_id, output_index, content_index, ("text", json!(text)))
}

pub fn build_responses_function_call_arguments_done_event(
    response_id: &str,
    item_id: &str,
    output_index: Option<i64>,
    call_id: Option<&str>,
    name: Option<&str>,
    arguments_text: Option<&str>,
) -> Value {
    let mut payload = vec![
        ("response_id", json!(response_id)),
        ("item_id", json!(item_id)),
        ("output_index", json!(output_index.unwrap_or(0))),
    ];
    if let Some(c) = call_id {
        payload.push(("call_id", json!(c)));
    }
    if let Some(n) = name {
        payload.push(("name", json!(n)));
    }
    payload.push(("arguments", json!(arguments_text.unwrap_or("{}"))));
    create_event("response.function_call_arguments.done", payload)
}

#[cfg(test)]
#[path = "openai_responses_format/parity_tests.rs"]
mod parity_tests;
