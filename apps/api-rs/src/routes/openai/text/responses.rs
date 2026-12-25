//! Port of `apps/api/routes/openai.ts` lines 3691–5641: `POST /responses/compact` and
//! `POST /responses` (OpenAI Responses API over the message handler).
//!
//! Responses streams are always normalized through AnyGPT (proxy-owned response ids,
//! local history replay via `previous_response_id`), with inline compaction, reasoning
//! summary events, buffered tool-call inference from JSON text, the simple-greeting
//! shortcut, image/video fallbacks for non-chat models and fire-and-forget history /
//! usage persistence after the stream ends.
//!
//! Fixes:
//! - Continuing a thread with `previous_response_id` sent only the new input items to
//!   the provider (`message.content = mergedHistory.inputDelta`) while also dropping
//!   `previous_response_id`, so the model never saw the earlier turns. The provider now
//!   gets the merged history (`mergedHistory.input`); storage still keeps the delta.
//! - Streamed `response.output_text.delta` and `response.reasoning_summary_text.delta`
//!   events used `output_index: 0` even when a reasoning or compaction item came first,
//!   so SDK stream accumulators appended text to the wrong output item. They now use
//!   the index the item was announced with.
//! - Once reasoning has been streamed, the placeholder reasoning the provider client
//!   attaches to the upstream `response.completed` (or a repeat of the whole reasoning
//!   so far) is not appended; the TS added it to the real summary (doubling it when the
//!   texts matched) in the `.done` events and the completed reasoning item.
//! - The unreachable second `requestBody.interaction` branch (the field is cleared just
//!   before it) is not ported.

use futures::StreamExt;
use serde_json::{json, Map, Value};

use crate::modules::content_extraction::{
    extract_image_url_from_responses_input, extract_instruction_text_from_request_body, extract_instruction_text_from_responses_input,
    extract_text_from_responses_input, merge_instruction_text_with_prompt,
};
use crate::modules::error_logger::log_error;
use crate::modules::openai_fallbacks::{
    handle_image_gen_fallback_from_chat_or_responses, handle_video_gen_fallback_from_chat_or_responses, HandleImageGenFallbackFromChatOrResponsesParams,
    HandleVideoGenFallbackFromChatOrResponsesParams,
};
use crate::modules::openai_provider_selection::enforce_model_capabilities;
use crate::modules::openai_request_support::{create_sse_data_parser, extract_usage_tokens, get_header_value, normalize_image_fetch_referer, start_sse_heartbeat};
use crate::modules::openai_responses_format::{
    build_responses_completed_event, build_responses_content_part_added_event, build_responses_content_part_done_event, build_responses_created_event,
    build_responses_function_call_arguments_done_event, build_responses_output_item_added_event, build_responses_output_item_done_event,
    build_responses_output_text_delta_event, build_responses_output_text_done_event, build_responses_response_object, build_responses_usage,
    create_responses_item_id, create_responses_message_item, create_responses_reasoning_item, MessageItemOptions, OutputItemsOptions, ReasoningItemOptions,
    ResponseObjectParams,
};
use crate::modules::openai_route_support::get_service_tier_for_user_tier;
use crate::modules::openai_route_utils::{ensure_nano_banana_modalities, infer_tool_calls_from_json_text, is_image_model_id, is_nano_banana_model, is_non_chat_model, NonChatModelKind};
use crate::modules::request_intake::{read_json_request_body, RequestBodyOptions};
use crate::modules::responses_compaction::{
    build_responses_compaction_summary, create_responses_compaction_item, estimate_responses_compaction_tokens, expand_responses_compaction_items,
    find_responses_compaction_keep_start_index, resolve_responses_compaction_threshold,
};
use crate::modules::responses_history::{
    build_responses_history_storage_plan, build_stored_responses_history_output, load_responses_history_entry, merge_responses_history_input,
    save_responses_history_entry, ResponsesHistoryStoragePlan, StoredOutputOptions, StoredResponsesHistoryEntry,
};
use crate::modules::token_estimation::{estimate_tokens_from_content, estimate_tokens_from_text, js_len, Direction};
use crate::modules::user_data::{update_user_token_usage, TokenUsageOptions};
use crate::providers::handler::{handle_messages, handle_streaming_messages, StreamEvent};
use crate::providers::interfaces::IMessage;
use crate::routes::openai::support::{
    build_handler_request_options, count_forge_trace_tool_calls, detect_simple_greeting_response, error_json, extract_responses_request_body, log_forge_trace,
    normalize_responses_input_value, num, random_base36, send_json, summarize_forge_trace_output, typed_error_json, SseWriter, RESPONSES_COMPACT_INTAKE_LABEL,
    RESPONSES_INTAKE_LABEL, UPSTREAM_TIMEOUT_MS,
};
use crate::routes::openai::media::video_cache::setter as set_video_request_cache_fn;
use crate::support::compat::{self, Request, Response, Router};
use crate::support::js::{now_iso, now_ms, truthy};

use super::chat::is_reasoning_replay;
use super::errors::{send_completion_error, CompletionRoute};

pub(super) fn register(router: &mut Router) {
    router.post("/responses/compact", vec![compat::handler(|req, res| async move { handle_compact(req, res).await })]);
    router.post("/responses", vec![compat::handler(|req, res| async move { handle_responses(req, res).await })]);
}

fn intake_options(label: &str, route: &str) -> RequestBodyOptions {
    let mut options = RequestBodyOptions::new(label);
    let mut extra = Map::new();
    extra.insert("route".into(), json!(route));
    options.extra = Some(extra);
    options
}

fn auth_ok(req: &Request, res: &Response, route: &str) -> Option<String> {
    let auth = req.auth();
    if auth.api_key.is_none() || auth.tier_limits.is_none() {
        log_error(&json!({ "message": format!("Authentication or configuration failed in {route} after middleware") }), Some(req));
        if !res.completed() {
            res.status(401).json(error_json("Authentication or configuration failed"));
        }
        return None;
    }
    auth.api_key
}

fn usage_json(input: f64, output: f64, total: f64) -> Value {
    json!({ "input_tokens": num(input), "output_tokens": num(output), "total_tokens": num(total) })
}

// ---------------------------------------------------------------------------
// POST /responses/compact
// ---------------------------------------------------------------------------

async fn handle_compact(req: Request, res: Response) -> anyhow::Result<()> {
    if auth_ok(&req, &res, "/v1/responses/compact").is_none() {
        return Ok(());
    }
    if let Err(error) = run_compact(&req, &res).await {
        crate::modules::error_logger::log_anyhow_error(&error, Some(&req));
        let message = error.to_string();
        let message = if message.trim().is_empty() { "Internal Server Error".to_string() } else { message };
        if !res.completed() {
            res.status(500).json(json!({
                "error": { "message": message, "type": "server_error", "code": "internal_error" },
                "timestamp": now_iso()
            }));
        }
    }
    Ok(())
}

async fn run_compact(req: &Request, res: &Response) -> anyhow::Result<()> {
    let body = read_json_request_body(req, intake_options(RESPONSES_COMPACT_INTAKE_LABEL, "/v1/responses/compact")).await?;
    let model_id = match body.get("model") {
        Some(Value::String(s)) if !s.trim().is_empty() => s.trim().to_string(),
        _ => {
            res.status(400).json(typed_error_json("model parameter is required.", "invalid_request_error", Some("model"), Some("invalid_model")));
            return Ok(());
        }
    };
    let previous_response_id = body.get("previous_response_id").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    let mut source_input: Vec<Value> = Vec::new();
    if let Some(input) = body.get("input") {
        match normalize_responses_input_value(input) {
            Ok(v) => source_input = v,
            Err(e) => {
                res.status(400).json(typed_error_json(&e.to_string(), "invalid_request_error", Some("input"), Some("invalid_input")));
                return Ok(());
            }
        }
    }
    if let Some(prev_id) = previous_response_id {
        let Some(previous) = load_responses_history_entry(&prev_id).await else {
            res.status(400).json(typed_error_json(
                &format!("Previous response with id '{prev_id}' not found."),
                "invalid_request_error",
                Some("previous_response_id"),
                Some("previous_response_not_found"),
            ));
            return Ok(());
        };
        source_input = merge_responses_history_input(&previous, &source_input).await?.input;
    }
    if source_input.is_empty() {
        res.status(400).json(typed_error_json(
            "input or previous_response_id is required for responses compaction.",
            "invalid_request_error",
            Some("input"),
            Some("invalid_input"),
        ));
        return Ok(());
    }
    let source_value = Value::Array(source_input.clone());
    let summary = build_responses_compaction_summary(&source_value);
    let created_at = now_ms().div_euclid(1000);
    let response_id = format!("resp_{}_{}", now_ms(), random_base36(6));
    let output_items = vec![create_responses_compaction_item(Some(&model_id), &summary, source_input.len() as f64, created_at as f64)];
    let input_tokens = estimate_responses_compaction_tokens(&source_value);
    let output_tokens = estimate_responses_compaction_tokens(&Value::Array(output_items.clone()));
    save_responses_history_entry(&StoredResponsesHistoryEntry {
        id: response_id.clone(),
        model: model_id.clone(),
        input: Some(output_items.clone()),
        created: created_at as f64,
        replay_depth: Some(1.0),
        compacted: Some(true),
        ..Default::default()
    })
    .await;
    send_json(
        res,
        &json!({
            "id": response_id,
            "object": "response.compaction",
            "created_at": created_at,
            "model": model_id,
            "output": output_items,
            "usage": build_responses_usage(Some(&usage_json(input_tokens, output_tokens, input_tokens + output_tokens)))
        }),
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// POST /responses
// ---------------------------------------------------------------------------

async fn handle_responses(req: Request, res: Response) -> anyhow::Result<()> {
    let Some(api_key) = auth_ok(&req, &res, "/v1/responses") else { return Ok(()) };
    if let Err(error) = run_responses(&req, &res, api_key).await {
        send_completion_error(&req, &res, error, CompletionRoute::Responses).await;
    }
    Ok(())
}

fn endpoint_for(kind: NonChatModelKind) -> &'static str {
    match kind {
        NonChatModelKind::Tts => "/v1/audio/speech",
        NonChatModelKind::Stt => "/v1/audio/transcriptions",
        NonChatModelKind::ImageGen => "/v1/images/generations",
        NonChatModelKind::VideoGen => "/v1/videos",
        NonChatModelKind::Embedding => "/v1/embeddings",
    }
}

/// Everything the streaming / non-streaming paths need after request preparation.
struct Prepared {
    message: IMessage,
    model_id: String,
    user_api_key: String,
    response_id: String,
    created: i64,
    response_message_id: String,
    inline_compaction_item: Option<Value>,
    storage_plan: ResponsesHistoryStoragePlan,
}

/// The `requestBody.interaction` mapping onto the Responses fields.
fn apply_interaction_mapping(body: &mut Map<String, Value>) {
    if !body.contains_key("reasoning") {
        if let Some(effort) = body.get("reasoning_effort").cloned() {
            body.insert("reasoning".into(), effort);
        }
    }
    if !truthy(body.get("interaction")) {
        return;
    }
    let ib = body.get("interaction").cloned().unwrap_or(Value::Null);
    let input = match ib.get("input") {
        Some(v) if !v.is_null() => Some(v.clone()),
        _ => body.get("input").cloned(),
    };
    match input {
        Some(v) => {
            body.insert("input".into(), v);
        }
        None => {
            body.remove("input");
        }
    }
    if let Some(Value::String(m)) = ib.get("model") {
        body.insert("model".into(), json!(m));
    }
    if !body.contains_key("tools") {
        if let Some(t @ Value::Array(_)) = ib.get("tools") {
            body.insert("tools".into(), t.clone());
        }
    }
    if !body.contains_key("reasoning") {
        if let Some(r) = ib.get("reasoning") {
            body.insert("reasoning".into(), r.clone());
        }
    }
    body.remove("interaction");
}

fn trace_kind(v: Option<&Value>) -> Option<Value> {
    match v {
        Some(Value::String(s)) => Some(json!(s)),
        Some(v) if v.is_object() || v.is_array() => Some(json!("object")),
        _ => None,
    }
}

async fn run_responses(req: &Request, res: &Response, user_api_key: String) -> anyhow::Result<()> {
    let mut request_body = read_json_request_body(req, intake_options(RESPONSES_INTAKE_LABEL, "/v1/responses")).await?;
    if let Value::Object(body) = &mut request_body {
        apply_interaction_mapping(body);
    }

    let extracted = extract_responses_request_body(&mut request_body)?;
    let mut message = extracted.message;
    let model_id = extracted.model_id;
    let stream = extracted.stream;

    let content_items: Vec<Value> = match &message.content {
        Value::Array(a) => a.clone(),
        other => vec![other.clone()],
    };
    let mut history_input_delta = content_items.clone();
    let mut history_expanded_input_delta = content_items.clone();
    let mut history_merged_input = content_items;
    let local_previous_response_id = message.previous_response_id.clone().map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    let mut previous_entry: Option<StoredResponsesHistoryEntry> = None;
    if let Some(prev_id) = &local_previous_response_id {
        let Some(entry) = load_responses_history_entry(prev_id).await else {
            if !res.completed() {
                res.status(400).json(typed_error_json(
                    &format!("Previous response with id '{prev_id}' not found."),
                    "invalid_request_error",
                    Some("previous_response_id"),
                    Some("previous_response_not_found"),
                ));
            }
            return Ok(());
        };
        match merge_responses_history_input(&entry, &history_input_delta).await {
            Ok(merged) => {
                history_input_delta = merged.input_delta;
                history_merged_input = merged.input.clone();
                // Fix: replay the whole stored thread to the provider (see module docs).
                message.content = Value::Array(merged.input);
            }
            Err(e) => {
                if !res.completed() {
                    let msg = e.to_string();
                    let msg = if msg.is_empty() { "Stored responses history could not be reconstructed.".to_string() } else { msg };
                    res.status(400).json(typed_error_json(&msg, "invalid_request_error", Some("previous_response_id"), Some("previous_response_not_found")));
                }
                return Ok(());
            }
        }
        previous_entry = Some(entry);
        message.previous_response_id = None;
    }
    if message.content.is_array() {
        let expanded = expand_responses_compaction_items(&message.content)
            .and_then(|content| expand_responses_compaction_items(&Value::Array(history_expanded_input_delta.clone())).map(|d| (content, d)));
        match expanded {
            Ok((content, delta)) => {
                message.content = content;
                history_expanded_input_delta = delta.as_array().cloned().unwrap_or_default();
            }
            Err(e) => {
                if !res.completed() {
                    let msg = e.to_string();
                    let msg = if msg.is_empty() { "Compaction input could not be decoded.".to_string() } else { msg };
                    res.status(400).json(typed_error_json(&msg, "invalid_request_error", Some("input"), Some("invalid_compaction_item")));
                }
                return Ok(());
            }
        }
    }

    let mut inline_compaction_item: Option<Value> = None;
    let mut inline_plan: Option<ResponsesHistoryStoragePlan> = None;
    let context_management = request_body
        .get("context_management")
        .filter(|v| !v.is_null())
        .or_else(|| request_body.get("extra_body").and_then(|e| e.get("context_management")))
        .cloned()
        .unwrap_or(Value::Null);
    if let Some(threshold) = resolve_responses_compaction_threshold(&context_management) {
        if let Some(full_input) = message.content.as_array().filter(|a| a.len() > 1).cloned() {
            let keep_tail = if local_previous_response_id.is_some()
                && !history_expanded_input_delta.is_empty()
                && full_input.len() > history_expanded_input_delta.len()
            {
                Some(history_expanded_input_delta.len() as f64)
            } else {
                None
            };
            let keep_start = find_responses_compaction_keep_start_index(&full_input, keep_tail).min(full_input.len());
            let head = full_input[..keep_start].to_vec();
            let tail = full_input[keep_start..].to_vec();
            let estimated = estimate_responses_compaction_tokens(&Value::Array(full_input.clone()));
            if estimated > threshold as f64 && !head.is_empty() && !tail.is_empty() {
                let item = create_responses_compaction_item(
                    Some(&model_id),
                    &build_responses_compaction_summary(&Value::Array(head.clone())),
                    head.len() as f64,
                    now_ms().div_euclid(1000) as f64,
                );
                let mut compacted = vec![item.clone()];
                compacted.extend(tail);
                message.content = expand_responses_compaction_items(&Value::Array(compacted.clone()))?;
                history_merged_input = compacted.clone();
                inline_plan = Some(ResponsesHistoryStoragePlan { input: Some(compacted), replay_depth: 1.0, compacted: true, ..Default::default() });
                inline_compaction_item = Some(item);
            }
        }
    }

    message.service_tier = Some(get_service_tier_for_user_tier(req.auth().user_tier.as_deref()).to_string());
    if let Some(referer) = normalize_image_fetch_referer(
        get_header_value(&req.headers, "x-image-fetch-referer").or_else(|| get_header_value(&req.headers, "x-image-referer")).as_deref(),
    ) {
        message.image_fetch_referer = Some(referer);
    }
    if is_nano_banana_model(&model_id) {
        let current = message.modalities.as_ref().map(|m| json!(m));
        message.modalities = Some(ensure_nano_banana_modalities(current.as_ref()));
    }

    if let Some(kind) = is_non_chat_model(&model_id) {
        let input = request_body.get("input").cloned().unwrap_or(Value::Null);
        let instruction_text: String = [extract_instruction_text_from_request_body(&request_body), extract_instruction_text_from_responses_input(&input)]
            .into_iter()
            .filter(|t| !t.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
        let prompt = || {
            let base = match request_body.get("prompt") {
                Some(Value::String(p)) => p.clone(),
                _ => extract_text_from_responses_input(&input),
            };
            merge_instruction_text_with_prompt(&base, &instruction_text)
        };
        let timeout = (*UPSTREAM_TIMEOUT_MS).max(0.0) as u64;
        if kind == NonChatModelKind::ImageGen && !is_nano_banana_model(&model_id) {
            handle_image_gen_fallback_from_chat_or_responses(HandleImageGenFallbackFromChatOrResponsesParams {
                model_id: model_id.clone(),
                prompt: prompt(),
                image_url: extract_image_url_from_responses_input(&input),
                request_body: request_body.clone(),
                request: req.clone(),
                response: res.clone(),
                source: crate::modules::openai_fallbacks::FallbackSource::Responses,
                upstream_timeout_ms: timeout,
            })
            .await;
            return Ok(());
        }
        if kind == NonChatModelKind::VideoGen {
            handle_video_gen_fallback_from_chat_or_responses(HandleVideoGenFallbackFromChatOrResponsesParams {
                model_id: model_id.clone(),
                prompt: prompt(),
                image_url: extract_image_url_from_responses_input(&input),
                request_body: request_body.clone(),
                request: req.clone(),
                response: res.clone(),
                source: crate::modules::openai_fallbacks::FallbackSource::Responses,
                upstream_timeout_ms: timeout,
                set_video_request_cache: set_video_request_cache_fn(),
            })
            .await;
            return Ok(());
        }
        if !(kind == NonChatModelKind::ImageGen && is_nano_banana_model(&model_id)) {
            if !res.completed() {
                res.status(400).json(typed_error_json(
                    &format!("'{model_id}' is not a responses model and cannot be used with /v1/responses. Use {} instead.", endpoint_for(kind)),
                    "invalid_request_error",
                    Some("model"),
                    Some("model_not_supported"),
                ));
            }
            return Ok(());
        }
    }

    let effective_stream = stream && !is_image_model_id(&model_id);
    if (message.tools.is_some() || truthy(message.tool_choice.as_ref())) && !enforce_model_capabilities(&model_id, &["tool_calling".to_string()], res).await {
        return Ok(());
    }

    let response_id = format!("resp_{}_{}", now_ms(), random_base36(6));
    let created = now_ms().div_euclid(1000);
    let response_message_id = create_responses_item_id("msg");
    {
        let mut p = Map::new();
        p.insert("modelId".into(), json!(model_id));
        p.insert("stream".into(), json!(stream));
        p.insert("effectiveStream".into(), json!(effective_stream));
        if let Some(id) = &local_previous_response_id {
            p.insert("previousResponseId".into(), json!(id));
        }
        p.insert("inputDeltaItems".into(), json!(history_input_delta.len()));
        p.insert("mergedInputItems".into(), json!(history_merged_input.len()));
        if let Value::Array(a) = &message.content {
            p.insert("messageContentItems".into(), json!(a.len()));
        }
        if let Some(t) = &message.tools {
            p.insert("toolsCount".into(), json!(t.len()));
        }
        if let Some(v) = trace_kind(message.tool_choice.as_ref()) {
            p.insert("toolChoice".into(), v);
        }
        if let Some(v) = trace_kind(request_body.get("reasoning")) {
            p.insert("reasoning".into(), v);
        }
        if let Some(a) = get_header_value(&req.headers, "accept") {
            p.insert("accept".into(), json!(a));
        }
        log_forge_trace("responses", "request.start", req, p);
    }

    if let Some(greeting) = detect_simple_greeting_response(&message) {
        return send_greeting(res, &message, &model_id, &response_id, created, &response_message_id, greeting, effective_stream).await;
    }

    let storage_plan = match inline_plan {
        Some(p) => p,
        None => build_responses_history_storage_plan(previous_entry.as_ref(), &history_input_delta, &history_merged_input),
    };
    let prepared = Prepared { message, model_id, user_api_key, response_id, created, response_message_id, inline_compaction_item, storage_plan };
    if effective_stream {
        res.set_header("Content-Type", "text/event-stream");
        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");
        let hb = start_sse_heartbeat(res, Default::default());
        let out = SseWriter::new(res, Some(hb));
        let r = stream_responses(req, res, &out, &prepared).await;
        out.stop_heartbeat();
        return r;
    }
    respond_non_streaming(req, res, prepared).await
}

#[allow(clippy::too_many_arguments)]
async fn send_greeting(
    res: &Response,
    message: &IMessage,
    model_id: &str,
    response_id: &str,
    created: i64,
    response_message_id: &str,
    greeting: &str,
    effective_stream: bool,
) -> anyhow::Result<()> {
    let reasoning = "Planning the response before generating the final answer.";
    let reasoning_id = {
        let id = create_responses_item_id("resp");
        match id.strip_prefix("resp_") {
            Some(rest) => format!("rs_{rest}"),
            None => id,
        }
    };
    let input_tokens = estimate_tokens_from_content(&message.content);
    let output_tokens = estimate_tokens_from_text(greeting, Direction::Output);
    let payload = build_responses_response_object(&ResponseObjectParams {
        id: response_id.to_string(),
        created,
        model: model_id.to_string(),
        output_text: greeting.to_string(),
        tool_calls: None,
        status: Some("completed".into()),
        output: OutputItemsOptions {
            message_id: Some(response_message_id.to_string()),
            message_status: Some("completed".into()),
            reasoning_text: Some(reasoning.into()),
            reasoning_id: Some(reasoning_id),
            ..Default::default()
        },
        usage: Some(usage_json(input_tokens, output_tokens, input_tokens + output_tokens)),
    });
    if !effective_stream {
        send_json(res, &payload);
        return Ok(());
    }
    let reasoning_item = payload["output"][0].clone();
    let message_item = payload["output"][1].clone();
    let rid = reasoning_item.get("id").cloned().unwrap_or(Value::Null);
    res.set_header("Content-Type", "text/event-stream");
    res.set_header("Cache-Control", "no-cache");
    res.set_header("Connection", "keep-alive");
    let out = SseWriter::new(res, None);
    let created_body = json!({
        "id": response_id, "object": "response", "created": created, "model": model_id,
        "created_at": created, "status": "in_progress", "output": [], "output_text": ""
    });
    out.responses_event(build_responses_created_event(created_body)).await;
    out.responses_event(json!({
        "type": "response.output_item.added", "response_id": response_id, "output_index": 0,
        "item": { "id": rid, "type": "reasoning", "status": "in_progress", "summary": [] }
    }))
    .await;
    let summary_event = |ty: &str, last: (&str, Value)| {
        let mut m = Map::new();
        m.insert("type".into(), json!(ty));
        m.insert("response_id".into(), json!(response_id));
        m.insert("item_id".into(), rid.clone());
        m.insert("output_index".into(), json!(0));
        m.insert("summary_index".into(), json!(0));
        m.insert(last.0.into(), last.1);
        Value::Object(m)
    };
    out.responses_event(summary_event("response.reasoning_summary_part.added", ("part", json!({ "type": "summary_text", "text": "" })))).await;
    out.responses_event(summary_event("response.reasoning_summary_text.delta", ("delta", json!(reasoning)))).await;
    out.responses_event(summary_event("response.reasoning_summary_text.done", ("text", json!(reasoning)))).await;
    out.responses_event(summary_event("response.reasoning_summary_part.done", ("part", json!({ "type": "summary_text", "text": reasoning })))).await;
    out.responses_event(build_responses_output_item_done_event(response_id, Some(0), reasoning_item)).await;
    out.responses_event(build_responses_output_item_added_event(
        response_id,
        Some(1),
        create_responses_message_item("", MessageItemOptions { id: Some(response_message_id.into()), status: Some("in_progress".into()), ..Default::default() }),
    ))
    .await;
    out.responses_event(build_responses_content_part_added_event(response_id, response_message_id, Some(1), Some(0), json!({ "type": "output_text", "text": "" })))
        .await;
    out.responses_event(build_responses_output_text_delta_event(response_id, response_message_id, Some(1), Some(0), greeting)).await;
    out.responses_event(build_responses_output_text_done_event(response_id, response_message_id, Some(1), Some(0), greeting)).await;
    out.responses_event(build_responses_content_part_done_event(
        response_id,
        response_message_id,
        Some(1),
        Some(0),
        json!({ "type": "output_text", "text": greeting }),
    ))
    .await;
    out.responses_event(build_responses_output_item_done_event(response_id, Some(1), message_item)).await;
    out.responses_event(build_responses_completed_event(payload)).await;
    out.write_str("data: [DONE]\n\n").await;
    if !res.completed() {
        res.end(None);
    }
    Ok(())
}

/// Stream state and the `ensure*` helpers of the TS closure.
struct RespStream<'a> {
    p: &'a Prepared,
    out: &'a SseWriter,
    created_sent: bool,
    text_item_started: bool,
    text_item_index: i64,
    compaction_emitted: bool,
    reasoning_item_started: bool,
    reasoning_item_id: String,
}

impl RespStream<'_> {
    fn assistant_output_index(&self) -> i64 {
        (self.p.inline_compaction_item.is_some() as i64) + (self.reasoning_item_started as i64)
    }
    fn reasoning_output_index(&self) -> i64 {
        self.p.inline_compaction_item.is_some() as i64
    }

    async fn ensure_created(&mut self) {
        if self.created_sent {
            return;
        }
        let body = json!({
            "id": self.p.response_id, "object": "response", "created": self.p.created, "model": self.p.model_id,
            "status": "in_progress", "output": [], "output_text": ""
        });
        self.out.responses_event(build_responses_created_event(body)).await;
        self.created_sent = true;
    }

    async fn ensure_compaction_emitted(&mut self) {
        let Some(item) = self.p.inline_compaction_item.clone() else { return };
        if self.compaction_emitted {
            return;
        }
        self.ensure_created().await;
        self.out.responses_event(build_responses_output_item_added_event(&self.p.response_id, Some(0), item.clone())).await;
        self.out.responses_event(build_responses_output_item_done_event(&self.p.response_id, Some(0), item)).await;
        self.compaction_emitted = true;
    }

    async fn ensure_text_item_started(&mut self) {
        self.ensure_created().await;
        self.ensure_compaction_emitted().await;
        if self.text_item_started {
            return;
        }
        let idx = self.assistant_output_index();
        let msg_id = self.p.response_message_id.clone();
        let item = create_responses_message_item("", MessageItemOptions { id: Some(msg_id.clone()), status: Some("in_progress".into()), ..Default::default() });
        self.out.responses_event(build_responses_output_item_added_event(&self.p.response_id, Some(idx), item)).await;
        self.out
            .responses_event(build_responses_content_part_added_event(&self.p.response_id, &msg_id, Some(idx), Some(0), json!({ "type": "output_text", "text": "" })))
            .await;
        self.text_item_started = true;
        self.text_item_index = idx;
    }

    async fn ensure_reasoning_item_started(&mut self) {
        self.ensure_created().await;
        self.ensure_compaction_emitted().await;
        if self.reasoning_item_started {
            return;
        }
        let idx = self.reasoning_output_index();
        let item = create_responses_reasoning_item("", ReasoningItemOptions { id: Some(self.reasoning_item_id.clone()), status: Some("in_progress".into()), ..Default::default() });
        self.out.responses_event(build_responses_output_item_added_event(&self.p.response_id, Some(idx), item)).await;
        self.out
            .responses_event(json!({
                "type": "response.reasoning_summary_part.added", "response_id": self.p.response_id, "item_id": self.reasoning_item_id,
                "output_index": idx, "summary_index": 0, "part": { "type": "summary_text", "text": "" }
            }))
            .await;
        self.reasoning_item_started = true;
    }

    async fn reasoning_delta(&mut self, delta: &str) {
        self.ensure_reasoning_item_started().await;
        self.out
            .responses_event(json!({
                "type": "response.reasoning_summary_text.delta", "response_id": self.p.response_id, "item_id": self.reasoning_item_id,
                "output_index": self.reasoning_output_index(), "summary_index": 0, "delta": delta
            }))
            .await;
    }

    async fn text_delta(&mut self, delta: &str) {
        self.ensure_text_item_started().await;
        let msg_id = self.p.response_message_id.clone();
        self.out.responses_event(build_responses_output_text_delta_event(&self.p.response_id, &msg_id, Some(self.text_item_index), Some(0), delta)).await;
    }
}

#[derive(Default)]
struct RespAccum {
    total_token_usage: f64,
    full_text: String,
    tool_calls_from_stream: Option<Vec<Value>>,
    finish_reason_from_stream: Option<String>,
    prompt_tokens_from_usage: Option<f64>,
    completion_tokens_from_usage: Option<f64>,
    prompt_tokens_final: Option<f64>,
    completion_tokens_final: Option<f64>,
    streamed_reasoning_text: String,
    buffering_structured_json: bool,
}

impl RespAccum {
    fn has_tool_calls(&self) -> bool {
        self.tool_calls_from_stream.as_ref().map(|c| !c.is_empty()).unwrap_or(false)
    }

    fn apply_final(&mut self, f: crate::providers::handler::StreamFinal) {
        self.total_token_usage = f.token_usage;
        if f.prompt_tokens.is_some() {
            self.prompt_tokens_final = f.prompt_tokens;
        }
        if f.completion_tokens.is_some() {
            self.completion_tokens_final = f.completion_tokens;
        }
        if let Some(calls) = f.tool_calls.filter(|c| !c.is_empty()) {
            self.tool_calls_from_stream = Some(calls);
        }
        if let Some(r) = f.finish_reason.filter(|r| !r.is_empty()) {
            self.finish_reason_from_stream = Some(r);
        }
    }
}

fn tools_value(message: &IMessage) -> Option<Value> {
    message.tools.as_ref().map(|t| json!(t))
}

/// Append streamed text, inferring tool calls from JSON text when tools were given.
/// Returns true when the text should be streamed as a delta.
fn accept_text(acc: &mut RespAccum, message: &IMessage, can_infer: bool, delta: &str) -> bool {
    acc.full_text.push_str(delta);
    if acc.tool_calls_from_stream.is_none() && can_infer {
        let inferred = infer_tool_calls_from_json_text(&acc.full_text, tools_value(message).as_ref(), message.tool_choice.as_ref());
        if let Some(calls) = inferred.filter(|c| !c.is_empty()) {
            acc.tool_calls_from_stream = Some(calls);
            acc.finish_reason_from_stream = Some("tool_calls".into());
            acc.buffering_structured_json = true;
            return false;
        }
        let trimmed = acc.full_text.trim_start();
        if acc.buffering_structured_json || trimmed.starts_with('{') || trimmed.starts_with('[') {
            acc.buffering_structured_json = true;
            return false;
        }
    }
    true
}

/// `persistResponsesStreamSideEffects(...)`: history entry + token usage, detached.
#[allow(clippy::too_many_arguments)]
fn persist_stream_side_effects(
    req: &Request,
    p: &Prepared,
    output_text: String,
    total_tokens: f64,
    prompt_tokens: Option<f64>,
    completion_tokens: Option<f64>,
    tool_calls: Option<Vec<Value>>,
    reasoning_text: Option<String>,
    reasoning_id: Option<String>,
) {
    let req = req.clone();
    let mut entry = StoredResponsesHistoryEntry {
        id: p.response_id.clone(),
        model: p.model_id.clone(),
        output: build_stored_responses_history_output(
            &output_text,
            tool_calls.as_deref(),
            StoredOutputOptions {
                reasoning_status: reasoning_text.as_ref().map(|_| "completed".to_string()),
                reasoning_text,
                reasoning_id,
                ..Default::default()
            },
        ),
        output_text,
        created: p.created as f64,
        ..Default::default()
    };
    p.storage_plan.apply_to(&mut entry);
    let model_id = p.model_id.clone();
    let response_id = p.response_id.clone();
    let api_key = p.user_api_key.clone();
    tokio::spawn(async move {
        save_responses_history_entry(&entry).await;
        let usage = update_user_token_usage(
            total_tokens,
            &api_key,
            TokenUsageOptions { model_id: Some(model_id.clone()), prompt_tokens, completion_tokens, ..Default::default() },
        )
        .await;
        if let Err(e) = usage {
            log_error(
                &json!({
                    "message": "Failed to update token usage after responses stream completion",
                    "errorMessage": e.to_string(),
                    "errorStack": format!("{e:?}"),
                    "context": { "modelId": model_id, "responseId": response_id, "requestId": req.request_id, "totalTokens": num(total_tokens) }
                }),
                Some(&req),
            );
        }
    });
}

/// Forward an `openai-responses-sse` passthrough body; returns whether any byte was
/// forwarded and the pipe error, if any. Updates the accounting sidecar in `acc`.
async fn pipe_responses_passthrough(res: &Response, upstream: reqwest::Response, acc: &mut RespAccum) -> (bool, Option<anyhow::Error>) {
    let mut forwarded_any = false;
    let mut text = std::mem::take(&mut acc.full_text);
    let mut prompt_u = acc.prompt_tokens_from_usage;
    let mut completion_u = acc.completion_tokens_from_usage;
    let mut total_u: Option<f64> = None;
    let mut pipe_error: Option<anyhow::Error> = None;
    {
        let mut parser = create_sse_data_parser(|line: String, event: Option<String>| {
            if line.is_empty() || line == "[DONE]" {
                return;
            }
            let Ok(parsed) = serde_json::from_str::<Value>(&line) else { return };
            let candidates = [
                parsed.get("output_text_delta"),
                parsed.get("delta"),
                parsed.pointer("/response/output_text_delta"),
                parsed.pointer("/response/delta"),
                parsed.pointer("/output/0/content/0/delta"),
                parsed.pointer("/output/0/content/0/text"),
            ];
            if let Some(Value::String(d)) = candidates.into_iter().flatten().find(|v| truthy(Some(v))) {
                text.push_str(d);
            }
            if event.as_deref() == Some("response.completed") {
                let ot = parsed.get("output_text").filter(|v| truthy(Some(v))).or_else(|| parsed.pointer("/response/output_text"));
                if let Some(Value::String(o)) = ot {
                    if js_len(o) > js_len(&text) {
                        text = o.clone();
                    }
                }
            }
            let usage_value = parsed.get("usage").filter(|v| truthy(Some(v))).or_else(|| parsed.pointer("/response/usage")).cloned().unwrap_or(Value::Null);
            let usage = extract_usage_tokens(&usage_value);
            if usage.prompt_tokens.is_some() {
                prompt_u = usage.prompt_tokens;
            }
            if usage.completion_tokens.is_some() {
                completion_u = usage.completion_tokens;
            }
            if usage.total_tokens.is_some() {
                total_u = usage.total_tokens;
            }
        });
        let mut body = upstream.bytes_stream();
        while let Some(chunk) = body.next().await {
            match chunk {
                Ok(bytes) => {
                    if !bytes.is_empty() {
                        forwarded_any = true;
                    }
                    res.write(bytes.clone()).await;
                    parser.feed_bytes(&bytes);
                }
                Err(e) => {
                    pipe_error = Some(e.into());
                    break;
                }
            }
        }
    }
    acc.full_text = text;
    acc.prompt_tokens_from_usage = prompt_u;
    acc.completion_tokens_from_usage = completion_u;
    if let Some(t) = total_u {
        acc.total_token_usage = t;
    }
    (forwarded_any, pipe_error)
}

async fn stream_responses(req: &Request, res: &Response, out: &SseWriter, p: &Prepared) -> anyhow::Result<()> {
    let message = &p.message;
    let model_id = &p.model_id;
    // Responses streams are always normalized (proxy-owned ids, local history replay).
    let mut stream = handle_streaming_messages(vec![message.clone()], model_id, &p.user_api_key, build_handler_request_options(req, true));
    let mut st = RespStream {
        p,
        out,
        created_sent: false,
        text_item_started: false,
        text_item_index: 0,
        compaction_emitted: false,
        reasoning_item_started: false,
        reasoning_item_id: create_responses_item_id("rs"),
    };
    let mut acc = RespAccum::default();
    let can_infer = message.tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false);
    let mut passthrough_handled = false;
    let mut fallback_to_normalized = false;

    while let Some(item) = stream.next().await {
        match item? {
            StreamEvent::Passthrough { provider_id, passthrough, .. } => {
                if passthrough.mode.as_str() != "openai-responses-sse" {
                    tracing::info!("[StreamPassthrough] Fallback used for /responses due to mode mismatch ({}).", passthrough.mode.as_str());
                    drop(passthrough);
                    fallback_to_normalized = true;
                    break;
                }
                passthrough_handled = true;
                out.stop_heartbeat();
                tracing::info!("[StreamPassthrough] Forwarding raw upstream SSE for /responses via {provider_id}.");
                let (forwarded_any, pipe_error) = pipe_responses_passthrough(res, passthrough.upstream, &mut acc).await;
                if let Some(e) = pipe_error {
                    if forwarded_any {
                        return Err(e);
                    }
                    tracing::warn!("[StreamPassthrough] Fallback used for /responses due to passthrough pipe error before first byte: {e}");
                    fallback_to_normalized = true;
                    passthrough_handled = false;
                }
                break;
            }
            StreamEvent::Chunk(chunk) => {
                if let Some(r) = chunk.reasoning.as_deref().filter(|r| !r.is_empty() && !is_reasoning_replay(&acc.streamed_reasoning_text, r)) {
                    acc.streamed_reasoning_text.push_str(r);
                    st.reasoning_delta(r).await;
                }
                if let Some(calls) = chunk.tool_calls.clone().filter(|c| !c.is_empty()) {
                    acc.tool_calls_from_stream = Some(calls);
                }
                if let Some(f) = chunk.finish_reason.clone().filter(|f| !f.is_empty()) {
                    acc.finish_reason_from_stream = Some(f);
                }
                if !chunk.chunk.is_empty() && accept_text(&mut acc, message, can_infer, &chunk.chunk) {
                    st.text_delta(&chunk.chunk).await;
                }
            }
            StreamEvent::Final(f) => {
                st.ensure_created().await;
                acc.apply_final(f);
            }
        }
    }
    drop(stream);

    if fallback_to_normalized {
        st.ensure_created().await;
        let mut fallback = handle_streaming_messages(vec![message.clone()], model_id, &p.user_api_key, build_handler_request_options(req, true));
        while let Some(item) = fallback.next().await {
            match item? {
                StreamEvent::Chunk(chunk) => {
                    if let Some(r) = chunk.reasoning.as_deref().filter(|r| !r.is_empty() && !is_reasoning_replay(&acc.streamed_reasoning_text, r)) {
                        acc.streamed_reasoning_text.push_str(r);
                        st.reasoning_delta(r).await;
                    }
                    if chunk.chunk.is_empty() {
                        continue;
                    }
                    if let Some(calls) = chunk.tool_calls.clone().filter(|c| !c.is_empty()) {
                        acc.tool_calls_from_stream = Some(calls);
                    }
                    if let Some(f) = chunk.finish_reason.clone().filter(|f| !f.is_empty()) {
                        acc.finish_reason_from_stream = Some(f);
                    }
                    if accept_text(&mut acc, message, can_infer, &chunk.chunk) {
                        st.text_delta(&chunk.chunk).await;
                    }
                }
                StreamEvent::Final(f) => acc.apply_final(f),
                StreamEvent::Passthrough { .. } => {}
            }
        }
    }

    if !acc.has_tool_calls() && !acc.full_text.is_empty() && can_infer {
        if let Some(calls) = infer_tool_calls_from_json_text(&acc.full_text, tools_value(message).as_ref(), message.tool_choice.as_ref()).filter(|c| !c.is_empty()) {
            acc.tool_calls_from_stream = Some(calls);
            acc.finish_reason_from_stream = Some("tool_calls".into());
            acc.buffering_structured_json = true;
        }
    }
    if acc.buffering_structured_json && !acc.has_tool_calls() && !acc.full_text.is_empty() {
        let text = acc.full_text.clone();
        st.text_delta(&text).await;
    }

    let reasoning_opt = if acc.streamed_reasoning_text.is_empty() { None } else { Some(acc.streamed_reasoning_text.clone()) };
    let reasoning_id_opt = reasoning_opt.as_ref().map(|_| st.reasoning_item_id.clone());

    if passthrough_handled {
        let prompt = acc.prompt_tokens_from_usage.unwrap_or_else(|| estimate_tokens_from_content(&message.content));
        let completion = acc.completion_tokens_from_usage.unwrap_or_else(|| estimate_tokens_from_text(&acc.full_text, Direction::Output));
        if acc.total_token_usage <= 0.0 {
            acc.total_token_usage = prompt + completion;
        }
        persist_stream_side_effects(req, p, acc.full_text.clone(), acc.total_token_usage, Some(prompt), Some(completion), acc.tool_calls_from_stream.clone(), reasoning_opt, reasoning_id_opt);
        let mut t = Map::new();
        t.insert("modelId".into(), json!(model_id));
        t.insert("responseId".into(), json!(p.response_id));
        t.insert("passthrough".into(), json!(true));
        t.insert("outputTextChars".into(), json!(js_len(&acc.full_text)));
        t.insert("toolCallCount".into(), json!(acc.tool_calls_from_stream.as_ref().map(|c| c.len()).unwrap_or(0)));
        t.insert("reasoningChars".into(), json!(js_len(&acc.streamed_reasoning_text)));
        t.insert("totalTokens".into(), num(acc.total_token_usage));
        log_forge_trace("responses", "stream.final", req, t);
        if !res.completed() {
            res.end(None);
        }
        return Ok(());
    }

    let final_input = acc.prompt_tokens_final.or(acc.prompt_tokens_from_usage).unwrap_or_else(|| estimate_tokens_from_content(&message.content));
    let final_output = acc.completion_tokens_final.or(acc.completion_tokens_from_usage).unwrap_or_else(|| estimate_tokens_from_text(&acc.full_text, Direction::Output));
    if !acc.has_tool_calls() && acc.full_text.trim().is_empty() {
        anyhow::bail!("Empty responses output from provider.");
    }
    if acc.total_token_usage <= 0.0 {
        acc.total_token_usage = final_input + final_output;
    }
    let mut final_payload = build_responses_response_object(&ResponseObjectParams {
        id: p.response_id.clone(),
        created: p.created,
        model: model_id.clone(),
        output_text: if acc.has_tool_calls() { String::new() } else { acc.full_text.clone() },
        tool_calls: acc.tool_calls_from_stream.clone(),
        status: Some("completed".into()),
        output: OutputItemsOptions {
            message_id: Some(p.response_message_id.clone()),
            message_status: Some("completed".into()),
            function_call_status: Some("completed".into()),
            reasoning_text: Some(acc.streamed_reasoning_text.clone()),
            reasoning_id: reasoning_id_opt.clone(),
            reasoning_status: reasoning_opt.as_ref().map(|_| "completed".to_string()),
            ..Default::default()
        },
        usage: Some(usage_json(final_input, final_output, acc.total_token_usage)),
    });
    if let (Some(item), Some(Value::Array(output))) = (&p.inline_compaction_item, final_payload.get_mut("output")) {
        output.insert(0, item.clone());
    }
    let final_items: Vec<Value> = final_payload.get("output").and_then(Value::as_array).cloned().unwrap_or_default();

    if st.reasoning_item_started && !acc.streamed_reasoning_text.is_empty() {
        let idx = st.reasoning_output_index();
        let text = acc.streamed_reasoning_text.clone();
        out.responses_event(json!({
            "type": "response.reasoning_summary_text.done", "response_id": p.response_id, "item_id": st.reasoning_item_id,
            "output_index": idx, "summary_index": 0, "text": text
        }))
        .await;
        out.responses_event(json!({
            "type": "response.reasoning_summary_part.done", "response_id": p.response_id, "item_id": st.reasoning_item_id,
            "output_index": idx, "summary_index": 0, "part": { "type": "summary_text", "text": text }
        }))
        .await;
        let item = create_responses_reasoning_item(&text, ReasoningItemOptions { id: Some(st.reasoning_item_id.clone()), status: Some("completed".into()), ..Default::default() });
        out.responses_event(build_responses_output_item_done_event(&p.response_id, Some(idx), item)).await;
    }
    let assistant_position = final_items
        .iter()
        .position(|i| i.get("type").and_then(Value::as_str) == Some("message") && i.get("role").and_then(Value::as_str) == Some("assistant"));
    if let Some(assistant_index) = assistant_position {
        let item = final_items[assistant_index].clone();
        let item_id = item.get("id").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).unwrap_or_else(|| p.response_message_id.clone());
        let part = item
            .get("content")
            .and_then(Value::as_array)
            .and_then(|c| c.first().cloned())
            .unwrap_or_else(|| json!({ "type": "output_text", "text": acc.full_text }));
        st.ensure_text_item_started().await;
        let idx = assistant_index as i64;
        out.responses_event(build_responses_output_text_done_event(&p.response_id, &item_id, Some(idx), Some(0), &acc.full_text)).await;
        out.responses_event(build_responses_content_part_done_event(&p.response_id, &item_id, Some(idx), Some(0), part)).await;
        out.responses_event(build_responses_output_item_done_event(&p.response_id, Some(idx), item)).await;
    }
    for (index, item) in final_items.iter().enumerate() {
        if item.get("type").and_then(Value::as_str) != Some("function_call") {
            continue;
        }
        st.ensure_created().await;
        st.ensure_compaction_emitted().await;
        let mut in_progress = item.clone();
        if let Value::Object(m) = &mut in_progress {
            m.insert("status".into(), json!("in_progress"));
        }
        let idx = index as i64;
        out.responses_event(build_responses_output_item_added_event(&p.response_id, Some(idx), in_progress)).await;
        let item_id = item.get("id").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| create_responses_item_id("fc"));
        out.responses_event(build_responses_function_call_arguments_done_event(
            &p.response_id,
            &item_id,
            Some(idx),
            item.get("call_id").and_then(Value::as_str),
            item.get("name").and_then(Value::as_str),
            item.get("arguments").and_then(Value::as_str),
        ))
        .await;
        out.responses_event(build_responses_output_item_done_event(&p.response_id, Some(idx), item.clone())).await;
    }

    let output_text_chars = final_payload.get("output_text").and_then(Value::as_str).map(js_len).unwrap_or(0);
    let output_value = final_payload.get("output").cloned().unwrap_or(Value::Null);
    let status = final_payload.get("status").cloned();
    out.responses_event(build_responses_completed_event(final_payload)).await;
    out.write_str("data: [DONE]\n\n").await;
    if !res.completed() {
        res.end(None);
    }
    let mut t = Map::new();
    t.insert("modelId".into(), json!(model_id));
    t.insert("responseId".into(), json!(p.response_id));
    t.insert("passthrough".into(), json!(false));
    t.insert("outputTextChars".into(), json!(output_text_chars));
    t.insert("outputTypes".into(), json!(summarize_forge_trace_output(&output_value)));
    t.insert("toolCallCount".into(), json!(count_forge_trace_tool_calls(&output_value)));
    t.insert("reasoningChars".into(), json!(js_len(&acc.streamed_reasoning_text)));
    if let Some(s @ Value::String(_)) = status {
        t.insert("status".into(), s);
    }
    t.insert("totalTokens".into(), num(acc.total_token_usage));
    log_forge_trace("responses", "stream.final", req, t);
    persist_stream_side_effects(req, p, acc.full_text.clone(), acc.total_token_usage, Some(final_input), Some(final_output), acc.tool_calls_from_stream.clone(), reasoning_opt, reasoning_id_opt);
    Ok(())
}

async fn respond_non_streaming(req: &Request, res: &Response, p: Prepared) -> anyhow::Result<()> {
    let result = handle_messages(std::slice::from_ref(&p.message), &p.model_id, &p.user_api_key, build_handler_request_options(req, false)).await?;
    let effective = match result.tool_calls.clone().filter(|c| !c.is_empty()) {
        Some(c) => Some(c),
        None => infer_tool_calls_from_json_text(&result.response, tools_value(&p.message).as_ref(), p.message.tool_choice.as_ref()),
    };
    let has_calls = effective.as_ref().map(|c| !c.is_empty()).unwrap_or(false);
    let output_text = if has_calls { String::new() } else { result.response.clone() };
    let reasoning_text: Option<String> = match result.reasoning.as_deref() {
        Some(r) if !r.trim().is_empty() => Some(r.to_string()),
        _ if has_calls => Some("Selecting the best tool and preparing its arguments.".into()),
        _ if !output_text.trim().is_empty() => Some("Planning the response before generating the final answer.".into()),
        _ => None,
    };
    let reasoning_id = reasoning_text.as_ref().map(|_| create_responses_item_id("rs"));
    if !has_calls && output_text.trim().is_empty() {
        anyhow::bail!("Empty responses output from provider.");
    }
    update_user_token_usage(
        result.token_usage,
        &p.user_api_key,
        TokenUsageOptions {
            model_id: Some(p.model_id.clone()),
            prompt_tokens: Some(result.prompt_tokens),
            completion_tokens: Some(result.completion_tokens),
            ..Default::default()
        },
    )
    .await?;
    let mut body = build_responses_response_object(&ResponseObjectParams {
        id: p.response_id.clone(),
        created: p.created,
        model: p.model_id.clone(),
        output_text: output_text.clone(),
        tool_calls: effective.clone(),
        status: Some("completed".into()),
        output: OutputItemsOptions {
            reasoning_text: reasoning_text.clone(),
            reasoning_id: reasoning_id.clone(),
            reasoning_status: reasoning_text.as_ref().map(|_| "completed".to_string()),
            ..Default::default()
        },
        usage: Some(usage_json(result.prompt_tokens, result.completion_tokens, result.token_usage)),
    });
    if let (Some(text), Some(Value::Array(output))) = (&reasoning_text, body.get_mut("output")) {
        if !output.iter().any(|i| i.get("type").and_then(Value::as_str) == Some("reasoning")) {
            output.insert(0, json!({ "id": reasoning_id, "type": "reasoning", "status": "completed", "summary": [{ "type": "summary_text", "text": text }] }));
        }
    }
    if let (Some(item), Some(Value::Array(output))) = (&p.inline_compaction_item, body.get_mut("output")) {
        output.insert(0, item.clone());
    }
    let mut entry = StoredResponsesHistoryEntry {
        id: p.response_id.clone(),
        model: p.model_id.clone(),
        output: build_stored_responses_history_output(
            &output_text,
            effective.as_deref(),
            StoredOutputOptions {
                reasoning_status: reasoning_text.as_ref().map(|_| "completed".to_string()),
                reasoning_text: reasoning_text.clone(),
                reasoning_id: reasoning_id.clone(),
                ..Default::default()
            },
        ),
        output_text: output_text.clone(),
        created: p.created as f64,
        ..Default::default()
    };
    p.storage_plan.apply_to(&mut entry);
    save_responses_history_entry(&entry).await;
    let output_value = body.get("output").cloned().unwrap_or(Value::Null);
    let mut t = Map::new();
    t.insert("modelId".into(), json!(p.model_id));
    t.insert("responseId".into(), json!(p.response_id));
    t.insert("outputTextChars".into(), json!(body.get("output_text").and_then(Value::as_str).map(js_len).unwrap_or(0)));
    t.insert("outputTypes".into(), json!(summarize_forge_trace_output(&output_value)));
    t.insert("toolCallCount".into(), json!(count_forge_trace_tool_calls(&output_value)));
    if let Some(s @ Value::String(_)) = body.get("status") {
        t.insert("status".into(), s.clone());
    }
    t.insert("totalTokens".into(), num(result.token_usage));
    log_forge_trace("responses", "nonstream.final", req, t);
    send_json(res, &body);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interaction_mapping() {
        let mut body = json!({"model": "a", "input": "x", "reasoning_effort": "low", "interaction": {"input": "y", "model": "b", "tools": [1]}});
        apply_interaction_mapping(body.as_object_mut().unwrap());
        assert_eq!(body, json!({"model": "b", "input": "y", "reasoning_effort": "low", "reasoning": "low", "tools": [1]}));
    }

    #[test]
    fn accept_text_buffers_json() {
        let msg = IMessage { tools: Some(vec![json!({"type": "function", "function": {"name": "get_weather"}})]), ..Default::default() };
        let mut acc = RespAccum::default();
        assert!(!accept_text(&mut acc, &msg, true, " {\"loc"));
        assert!(acc.buffering_structured_json);
        let mut acc = RespAccum::default();
        assert!(accept_text(&mut acc, &msg, true, "Hello"));
        let mut acc = RespAccum::default();
        assert!(accept_text(&mut acc, &msg, false, "{"));
    }
}
