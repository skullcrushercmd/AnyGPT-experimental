//! Port of `apps/api/routes/openai.ts` lines 2206–3689: `POST /chat/completions`.
//!
//! JSON / streaming chat completions through the message handler: the raw upstream SSE
//! passthrough fast path (with a normalized fallback when the mode mismatches or the
//! pipe fails before the first byte), buffered tool-call inference from JSON text,
//! reasoning folding into content, `stream_options.include_usage`, the interactions
//! mapping, image/video fallbacks for non-chat models and the error mapping.
//!
//! Fixes:
//! - Requests with `response_format` `json_object` / `json_schema` no longer get the
//!   provider's reasoning folded into `content` as a `<think>` block, which made the
//!   JSON-mode content unparseable (the TS `testOpenAISdk.ts` JSON-mode check failed
//!   against the TS server for this reason).
//! - Once reasoning has been streamed, the placeholder reasoning the provider client
//!   attaches to `response.completed` ("Planning the response ..." / "Selecting the
//!   best tool ...") or a repeat of the whole reasoning so far is dropped; the TS
//!   appended it, so streamed content ended with a second `<think>` block.
//! - `finish_reason: "completed"` (the Responses-API status some providers report) is
//!   returned as `"stop"`, a valid chat-completions finish reason.

use base64::Engine;
use futures::StreamExt;
use serde_json::{json, Map, Value};

use crate::modules::content_extraction::{
    extract_image_url_from_messages, extract_instruction_text_from_messages, extract_instruction_text_from_request_body, extract_text_from_messages,
    merge_instruction_text_with_prompt,
};
use crate::modules::error_logger::log_error;
use crate::modules::image_fetch::inline_image_urls;
use crate::modules::interactions::{
    create_interaction_token_async, get_interactions_signing_secret, normalize_deep_research_model, InteractionRequest, InteractionTokenClient,
};
use crate::modules::media_parsing::{detect_mime_type_from_base64, lenient_base64_decode};
use crate::modules::openai_fallbacks::{
    handle_image_gen_fallback_from_chat_or_responses, handle_video_gen_fallback_from_chat_or_responses, HandleImageGenFallbackFromChatOrResponsesParams,
    HandleVideoGenFallbackFromChatOrResponsesParams,
};
use crate::modules::openai_request_support::{create_sse_data_parser, extract_usage_tokens, get_header_value, normalize_image_fetch_referer, start_sse_heartbeat};
use crate::modules::openai_route_utils::{
    compose_assistant_content, ensure_nano_banana_modalities, filter_valid_chat_messages, infer_tool_calls_from_json_text, is_image_model_id,
    is_nano_banana_model, is_non_chat_model, NonChatModelKind,
};
use crate::modules::token_estimation::{estimate_tokens_from_content, estimate_tokens_from_text, Direction};
use crate::modules::user_data::{extract_message_from_request_body, update_user_token_usage, TokenUsageOptions};
use crate::providers::handler::{handle_messages, handle_streaming_messages, StreamEvent};
use crate::providers::interfaces::{IMessage, MessageModel};
use crate::routes::openai::support::{
    as_num, build_handler_request_options, error_json, log_forge_trace, normalize_tool_calls_for_stream, num, opt_any, opt_array, opt_instructions, opt_obj, opt_string_array, parse_chat_completions_request_body,
    random_base36, send_json, should_strip_sampling_params_for_model, stringify, typed_error_json, SseWriter, INTERACTIONS_TOKEN_TTL_SECONDS, UPSTREAM_TIMEOUT_MS,
};
use crate::routes::openai::media::video_cache::setter as set_video_request_cache_fn;
use super::errors::{send_completion_error, CompletionRoute};
use crate::support::compat::{self, Request, Response, Router};
use crate::support::js::{now_ms, truthy};

pub(super) fn register(router: &mut Router) {
    router.post("/chat/completions", vec![compat::handler(|req, res| async move { handle_chat_completions(req, res).await })]);
}

// ---------------------------------------------------------------------------
// Message conversion
// ---------------------------------------------------------------------------

const IMESSAGE_TYPED_KEYS: &[&str] = &[
    "role", "content", "tool_calls", "tool_call_id", "name", "model", "messages", "useResponsesApi", "system", "response_format", "max_tokens",
    "max_output_tokens", "temperature", "top_p", "metadata", "tools", "tool_choice", "modalities", "audio", "reasoning", "instructions",
    "previous_response_id", "stream_options", "image_fetch_referer", "service_tier",
];

/// `{ ...msg, model: { id: '' } }` as an `IMessage`; fields with unexpected types are
/// dropped instead of failing the request.
pub(crate) fn chat_message_to_imessage(msg: &Value) -> IMessage {
    let mut m = msg.as_object().cloned().unwrap_or_default();
    m.insert("model".into(), json!({ "id": "" }));
    if let Ok(parsed) = serde_json::from_value::<IMessage>(Value::Object(m.clone())) {
        return parsed;
    }
    let mut out = IMessage {
        role: m.get("role").and_then(Value::as_str).map(str::to_string),
        content: m.get("content").cloned().unwrap_or(Value::Null),
        tool_calls: opt_array(m.get("tool_calls")),
        tool_call_id: m.get("tool_call_id").and_then(Value::as_str).map(str::to_string),
        name: m.get("name").and_then(Value::as_str).map(str::to_string),
        model: MessageModel { id: String::new() },
        ..Default::default()
    };
    for (k, v) in m {
        if !IMESSAGE_TYPED_KEYS.contains(&k.as_str()) {
            out.extra.insert(k, v);
        }
    }
    out
}

/// Normalize `data:` image URLs in place: standard base64 and a sniffed mime type.
fn sanitize_data_image_urls(messages: &mut [Value]) {
    for msg in messages.iter_mut() {
        let Some(Value::Array(parts)) = msg.get_mut("content") else { continue };
        for part in parts.iter_mut() {
            if part.get("type").and_then(Value::as_str) != Some("image_url") {
                continue;
            }
            let Some(url) = part.get("image_url").and_then(|i| i.get("url")).and_then(Value::as_str).map(str::to_string) else { continue };
            if !url.starts_with("data:") {
                continue;
            }
            let Some(comma) = url.find(',') else { continue };
            let prefix = &url[..comma];
            let raw_b64 = &url[comma + 1..];
            let clean = base64::engine::general_purpose::STANDARD.encode(lenient_base64_decode(raw_b64));
            let detected = detect_mime_type_from_base64(&clean);
            let declared = prefix.split(':').nth(1).and_then(|s| s.split(';').next()).filter(|s| !s.is_empty()).unwrap_or("image/jpeg");
            let new_url = format!("data:{};base64,{}", detected.unwrap_or(declared), clean);
            if let Some(obj) = part.get_mut("image_url").and_then(Value::as_object_mut) {
                obj.insert("url".into(), json!(new_url));
            }
        }
    }
}

/// `JSON.stringify(x)` for the interaction `input` (string kept, objects/null serialized).
pub(crate) fn interaction_input_text(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(v @ (Value::Object(_) | Value::Array(_) | Value::Null)) => stringify(v),
        _ => String::new(),
    }
}

fn chat_chunk(id: &str, created: i64, model: &str, delta: Value, finish_reason: Value) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{ "index": 0, "delta": delta, "finish_reason": finish_reason }]
    })
}

/// `response_format` asks for machine-readable output (`json_object` / `json_schema`).
fn wants_structured_output(request_body: &Value) -> bool {
    matches!(request_body.pointer("/response_format/type").and_then(Value::as_str), Some("json_object") | Some("json_schema"))
}

/// The client-facing `finish_reason`: Responses-API providers report the response
/// status (`completed`), which is not a chat-completions finish reason.
fn chat_finish_reason(raw: Option<&str>) -> Option<String> {
    match raw.filter(|f| !f.is_empty()) {
        Some("completed") => Some("stop".into()),
        Some(f) => Some(f.to_string()),
        None => None,
    }
}

/// The placeholder reasoning the provider clients attach to a Responses stream's
/// `response.completed` event (they synthesize it whether or not real reasoning was
/// streamed before).
const PROVIDER_PLACEHOLDER_REASONING: &[&str] =
    &["Planning the response before generating the final answer.", "Selecting the best tool and preparing its arguments."];

/// A reasoning chunk that only repeats what was already streamed: the whole text so
/// far again, or the provider's end-of-stream placeholder after real reasoning.
pub(crate) fn is_reasoning_replay(seen: &str, chunk: &str) -> bool {
    !seen.is_empty() && (seen == chunk || PROVIDER_PLACEHOLDER_REASONING.contains(&chunk))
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

// ---------------------------------------------------------------------------
// Route
// ---------------------------------------------------------------------------

pub(crate) async fn handle_chat_completions(req: Request, res: Response) -> anyhow::Result<()> {
    let auth = req.auth();
    if auth.api_key.is_none() || auth.tier_limits.is_none() {
        log_error(&json!({ "message": "Authentication or configuration failed in /v1/chat/completions after middleware" }), Some(&req));
        if !res.completed() {
            res.status(401).json(error_json("Authentication or configuration failed"));
        }
        return Ok(());
    }
    if let Err(error) = run(&req, &res, auth.api_key.clone().unwrap_or_default()).await {
        send_completion_error(&req, &res, error, CompletionRoute::Chat).await;
    }
    Ok(())
}

async fn run(req: &Request, res: &Response, user_api_key: String) -> anyhow::Result<()> {
    let Some(mut request_body) = parse_chat_completions_request_body(req, res).await? else { return Ok(()) };
    if !request_body.is_object() {
        // A JSON scalar body: treat like the TS `requestBody?.x` reads on a primitive.
        request_body = Value::Object(Map::new());
    }

    let model_hint = request_body.get("model").and_then(Value::as_str).unwrap_or("").to_string();
    let has_messages = request_body.get("messages").and_then(Value::as_array).map(|a| !a.is_empty()).unwrap_or(false);
    if !has_messages && is_non_chat_model(&model_hint) == Some(NonChatModelKind::ImageGen) {
        if let Some(prompt) = request_body.get("prompt").and_then(Value::as_str).map(str::to_string) {
            request_body["messages"] = json!([{ "role": "user", "content": prompt }]);
        }
    }

    let normalized_max_tokens = match request_body.get("max_tokens") {
        Some(Value::Number(n)) => n.as_f64(),
        Some(Value::String(s)) => Some(crate::support::js::js_number_str(s)),
        _ => None,
    };
    if let Some(mt) = normalized_max_tokens {
        let limit = crate::support::env::number("MAX_MAX_TOKENS", 0.0);
        let limit = if limit.is_finite() { limit.max(0.0) } else { 0.0 };
        if !mt.is_finite() || mt <= 0.0 {
            res.status(400).json(error_json("Invalid max_tokens value."));
            return Ok(());
        }
        if limit > 0.0 && mt > limit {
            res.status(400).json(error_json(format!("max_tokens exceeds limit ({}).", crate::support::js::js_number_to_string(limit))));
            return Ok(());
        }
    }

    let extracted = extract_message_from_request_body(&request_body)?;
    let model_id = extracted.model.clone();
    let raw = serde_json::to_value(&extracted.messages)?;
    let mut raw_messages = filter_valid_chat_messages(Some(&raw));
    {
        let mut p = Map::new();
        p.insert("modelId".into(), json!(model_id));
        p.insert("stream".into(), json!(request_body.get("stream") == Some(&Value::Bool(true))));
        p.insert("messageCount".into(), json!(raw_messages.len()));
        if let Some(Value::Array(t)) = request_body.get("tools") {
            p.insert("toolsCount".into(), json!(t.len()));
        }
        match request_body.get("tool_choice") {
            Some(Value::String(s)) => {
                p.insert("toolChoice".into(), json!(s));
            }
            Some(v) if v.is_object() || v.is_array() => {
                p.insert("toolChoice".into(), json!("object"));
            }
            _ => {}
        }
        if let Some(a) = get_header_value(&req.headers, "accept") {
            p.insert("accept".into(), json!(a));
        }
        log_forge_trace("chat", "request.start", req, p);
    }
    if raw_messages.is_empty() {
        if !res.completed() {
            res.status(400).json(typed_error_json(
                "Bad Request: messages must include at least one message with a role.",
                "invalid_request_error",
                Some("messages"),
                Some("invalid_messages"),
            ));
        }
        return Ok(());
    }

    let image_fetch_referer = normalize_image_fetch_referer(
        get_header_value(&req.headers, "x-image-fetch-referer").or_else(|| get_header_value(&req.headers, "x-image-referer")).as_deref(),
    );
    inline_image_urls(&mut raw_messages, req.header("authorization"), image_fetch_referer.as_deref(), &crate::routes::openai::support::image_fetch_config())
        .await;
    sanitize_data_image_urls(&mut raw_messages);

    let stream = truthy(request_body.get("stream"));
    let strip = should_strip_sampling_params_for_model(&model_id);
    if request_body.get("reasoning").is_none() {
        if let Some(e) = request_body.get("reasoning_effort").cloned() {
            request_body["reasoning"] = e;
        }
    }

    if truthy(request_body.get("interaction")) {
        let ib = request_body["interaction"].clone();
        let input = interaction_input_text(ib.get("input"));
        let model_raw = ib
            .get("model")
            .and_then(Value::as_str)
            .or_else(|| request_body.get("model").and_then(Value::as_str))
            .unwrap_or("")
            .to_string();
        if model_raw.is_empty() || input.is_empty() {
            if !res.completed() {
                res.status(400).json(error_json("Bad Request: model and input are required for interactions mapping"));
            }
            return Ok(());
        }
        let normalized = normalize_deep_research_model(&model_raw, ib.get("agent").and_then(Value::as_str));
        let interaction_request = InteractionRequest {
            model: normalized.model,
            input,
            tools: opt_array(ib.get("tools")),
            response_format: ib.get("response_format").filter(|v| v.is_object() || v.is_array()).cloned(),
            generation_config: ib.get("generation_config").filter(|v| v.is_object() || v.is_array()).cloned(),
            agent: normalized.agent,
            reasoning: opt_any(ib.get("reasoning")).or_else(|| opt_any(ib.get("reasoning_effort"))).or_else(|| opt_any(request_body.get("reasoning"))),
        };
        let secret = get_interactions_signing_secret()?;
        let interaction_id = create_interaction_token_async(
            interaction_request,
            user_api_key.clone(),
            InteractionTokenClient::OpenaiChat,
            INTERACTIONS_TOKEN_TTL_SECONDS,
            secret,
            Some(model_raw.clone()),
        )
        .await?;
        let body = json!({
            "id": format!("chatcmpl_{}_{}", now_ms(), random_base36(6)),
            "object": "chat.completion",
            "created": now_ms().div_euclid(1000),
            "model": model_raw,
            "choices": [{ "index": 0, "message": { "role": "assistant", "content": "" }, "finish_reason": "in_progress" }],
            "interaction": { "id": interaction_id }
        });
        send_json(res, &body);
        return Ok(());
    }

    if let Some(kind) = is_non_chat_model(&model_id) {
        let raw_value = Value::Array(raw_messages.clone());
        let instruction_text: String = [extract_instruction_text_from_request_body(&request_body), extract_instruction_text_from_messages(&raw_value)]
            .into_iter()
            .filter(|t| !t.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
        let base_prompt = || match request_body.get("prompt") {
            Some(Value::String(p)) => p.clone(),
            _ => extract_text_from_messages(&raw_value),
        };
        if kind == NonChatModelKind::ImageGen && !is_nano_banana_model(&model_id) {
            let prompt = merge_instruction_text_with_prompt(&base_prompt(), &instruction_text);
            handle_image_gen_fallback_from_chat_or_responses(HandleImageGenFallbackFromChatOrResponsesParams {
                model_id: model_id.clone(),
                prompt,
                image_url: extract_image_url_from_messages(&raw_value),
                request_body: request_body.clone(),
                request: req.clone(),
                response: res.clone(),
                source: crate::modules::openai_fallbacks::FallbackSource::Chat,
                upstream_timeout_ms: (*UPSTREAM_TIMEOUT_MS).max(0.0) as u64,
            })
            .await;
            return Ok(());
        }
        if kind == NonChatModelKind::VideoGen {
            let prompt = merge_instruction_text_with_prompt(&base_prompt(), &instruction_text);
            handle_video_gen_fallback_from_chat_or_responses(HandleVideoGenFallbackFromChatOrResponsesParams {
                model_id: model_id.clone(),
                prompt,
                image_url: extract_image_url_from_messages(&raw_value),
                request_body: request_body.clone(),
                request: req.clone(),
                response: res.clone(),
                source: crate::modules::openai_fallbacks::FallbackSource::Chat,
                upstream_timeout_ms: (*UPSTREAM_TIMEOUT_MS).max(0.0) as u64,
                set_video_request_cache: set_video_request_cache_fn(),
            })
            .await;
            return Ok(());
        }
        if !(kind == NonChatModelKind::ImageGen && is_nano_banana_model(&model_id)) {
            if !res.completed() {
                res.status(400).json(typed_error_json(
                    &format!("'{model_id}' is not a chat model and cannot be used with /v1/chat/completions. Use {} instead.", endpoint_for(kind)),
                    "invalid_request_error",
                    Some("model"),
                    Some("model_not_supported"),
                ));
            }
            return Ok(());
        }
    }

    let effective_stream = stream && !is_image_model_id(&model_id);
    let include_usage_in_stream = truthy(request_body.get("stream_options").and_then(|s| s.get("include_usage")));
    let tools = opt_array(request_body.get("tools"));
    let has_tools = tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false);
    let mut modalities = opt_string_array(request_body.get("modalities"));
    if is_nano_banana_model(&model_id) {
        let current = modalities.as_ref().map(|m| json!(m));
        modalities = Some(ensure_nano_banana_modalities(current.as_ref()));
    }
    let tools_value = request_body.get("tools").cloned();
    let tool_choice_value = request_body.get("tool_choice").cloned();
    let suppress_reasoning = wants_structured_output(&request_body);

    let formatted: Vec<IMessage> = raw_messages
        .iter()
        .map(|m| {
            let mut msg = chat_message_to_imessage(m);
            msg.model = MessageModel { id: model_id.clone() };
            msg.system = opt_any(request_body.get("system"));
            msg.response_format = opt_any(request_body.get("response_format"));
            msg.max_tokens = as_num(request_body.get("max_tokens"));
            msg.max_output_tokens = as_num(request_body.get("max_output_tokens"));
            msg.temperature = if strip { None } else { as_num(request_body.get("temperature")) };
            msg.top_p = if strip { None } else { as_num(request_body.get("top_p")) };
            msg.metadata = opt_obj(request_body.get("metadata"));
            msg.modalities = modalities.clone();
            msg.audio = opt_any(request_body.get("audio"));
            msg.tools = tools.clone();
            msg.tool_choice = opt_any(request_body.get("tool_choice"));
            msg.reasoning = opt_any(request_body.get("reasoning"));
            msg.instructions = opt_instructions(request_body.get("instructions"));
            msg.stream_options = opt_obj(request_body.get("stream_options"));
            msg.image_fetch_referer = image_fetch_referer.clone();
            msg
        })
        .collect();

    if effective_stream {
        res.set_header("Content-Type", "text/event-stream");
        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");
        let hb = start_sse_heartbeat(res, Default::default());
        let out = SseWriter::new(res, Some(hb));
        let ctx = StreamCtx {
            req,
            res,
            out: &out,
            model_id: &model_id,
            user_api_key: &user_api_key,
            formatted: &formatted,
            include_usage: include_usage_in_stream,
            suppress_reasoning,
            tools: tools_value.as_ref(),
            tool_choice: tool_choice_value.as_ref(),
        };
        let r = if has_tools {
            stream_with_tools(&ctx).await
        } else {
            let disable_passthrough = has_tools || request_body.get("tool_choice").is_some() || request_body.get("reasoning").is_some();
            stream_normalized(&ctx, disable_passthrough).await
        };
        out.stop_heartbeat();
        return r;
    }

    let result = handle_messages(&formatted, &model_id, &user_api_key, build_handler_request_options(req, false)).await?;
    let (effective_tool_calls, assistant_content) = resolve_tool_calls_and_content(
        &result.response,
        result.tool_calls.as_deref(),
        result.reasoning.as_deref().filter(|_| !suppress_reasoning),
        req,
        tools_value.as_ref(),
        tool_choice_value.as_ref(),
    )?;
    update_user_token_usage(
        result.token_usage,
        &user_api_key,
        TokenUsageOptions {
            model_id: Some(model_id.clone()),
            prompt_tokens: Some(result.prompt_tokens),
            completion_tokens: Some(result.completion_tokens),
            ..Default::default()
        },
    )
    .await?;
    let mut message = Map::new();
    message.insert("role".into(), json!("assistant"));
    message.insert("content".into(), assistant_content.map(Value::String).unwrap_or(Value::Null));
    let has_calls = effective_tool_calls.as_ref().map(|c| !c.is_empty()).unwrap_or(false);
    if has_calls {
        message.insert("tool_calls".into(), json!(effective_tool_calls));
    }
    let finish = if has_calls { "tool_calls".to_string() } else { chat_finish_reason(result.finish_reason.as_deref()).unwrap_or_else(|| "stop".into()) };
    let body = json!({
        "id": format!("chatcmpl-{}-{}", now_ms(), random_base36(11)),
        "object": "chat.completion",
        "created": now_ms().div_euclid(1000),
        "model": model_id,
        "choices": [{ "index": 0, "message": Value::Object(message), "logprobs": null, "finish_reason": finish }],
        "usage": {
            "prompt_tokens": num(result.prompt_tokens),
            "completion_tokens": num(result.completion_tokens),
            "total_tokens": num(result.token_usage)
        }
    });
    send_json(res, &body);
    Ok(())
}

/// Tool calls (provider or inferred from JSON text) and the assistant content; errors
/// with `Empty chat completion output from provider.` when both are empty.
fn resolve_tool_calls_and_content(
    response: &str,
    tool_calls: Option<&[Value]>,
    reasoning: Option<&str>,
    req: &Request,
    tools: Option<&Value>,
    tool_choice: Option<&Value>,
) -> anyhow::Result<(Option<Vec<Value>>, Option<String>)> {
    let provider_calls = tool_calls.filter(|c| !c.is_empty()).map(|c| c.to_vec());
    let effective = match provider_calls {
        Some(c) => Some(c),
        None => infer_tool_calls_from_json_text(response, tools, tool_choice),
    };
    let has_calls = effective.as_ref().map(|c| !c.is_empty()).unwrap_or(false);
    let content = if has_calls { None } else { Some(compose_assistant_content(response, reasoning, Some(&req.headers))) };
    if !has_calls && content.as_deref().map(|c| c.trim().is_empty()).unwrap_or(true) {
        anyhow::bail!("Empty chat completion output from provider.");
    }
    Ok((effective, content))
}

struct StreamCtx<'a> {
    req: &'a Request,
    res: &'a Response,
    out: &'a SseWriter,
    model_id: &'a str,
    user_api_key: &'a str,
    formatted: &'a [IMessage],
    include_usage: bool,
    /// Fix: reasoning is not folded into `content` for JSON-mode requests.
    suppress_reasoning: bool,
    tools: Option<&'a Value>,
    tool_choice: Option<&'a Value>,
}

/// Streaming request with tools: one non-streamed call replayed as role / tool-or-content
/// / final chunks.
async fn stream_with_tools(ctx: &StreamCtx<'_>) -> anyhow::Result<()> {
    let started = now_ms();
    let request_id = format!("chatcmpl-{}", now_ms());
    let created = started.div_euclid(1000);
    let result = handle_messages(ctx.formatted, ctx.model_id, ctx.user_api_key, build_handler_request_options(ctx.req, false)).await?;
    let (effective, content) = resolve_tool_calls_and_content(
        &result.response,
        result.tool_calls.as_deref(),
        result.reasoning.as_deref().filter(|_| !ctx.suppress_reasoning),
        ctx.req,
        ctx.tools,
        ctx.tool_choice,
    )?;
    let streaming_calls = normalize_tool_calls_for_stream(effective.as_deref());
    update_user_token_usage(
        result.token_usage,
        ctx.user_api_key,
        TokenUsageOptions {
            model_id: Some(ctx.model_id.to_string()),
            prompt_tokens: Some(result.prompt_tokens),
            completion_tokens: Some(result.completion_tokens),
            ..Default::default()
        },
    )
    .await?;
    let out = ctx.out;
    out.data(&chat_chunk(&request_id, created, ctx.model_id, json!({ "role": "assistant" }), Value::Null)).await;
    if let Some(calls) = streaming_calls.filter(|c| !c.is_empty()) {
        out.data(&chat_chunk(&request_id, created, ctx.model_id, json!({ "tool_calls": calls }), Value::Null)).await;
    } else if let Some(c) = content.filter(|c| !c.is_empty()) {
        out.data(&chat_chunk(&request_id, created, ctx.model_id, json!({ "content": c }), Value::Null)).await;
    }
    let has_calls = effective.as_ref().map(|c| !c.is_empty()).unwrap_or(false);
    let finish = if has_calls { "tool_calls".to_string() } else { chat_finish_reason(result.finish_reason.as_deref()).unwrap_or_else(|| "stop".into()) };
    let mut final_chunk = chat_chunk(&request_id, created, ctx.model_id, json!({}), json!(finish));
    if ctx.include_usage {
        final_chunk["usage"] = json!({
            "prompt_tokens": num(result.prompt_tokens),
            "completion_tokens": num(result.completion_tokens),
            "total_tokens": num(result.token_usage)
        });
    }
    out.data(&final_chunk).await;
    out.write_str("data: [DONE]\n\n").await;
    ctx.res.end(None);
    Ok(())
}

/// Accumulated state of the normalized stream loop.
#[derive(Default)]
struct ChatStreamState {
    total_token_usage: f64,
    prompt_tokens_from_usage: Option<f64>,
    completion_tokens_from_usage: Option<f64>,
    prompt_tokens_final: Option<f64>,
    completion_tokens_final: Option<f64>,
    stream_output_text: String,
    tool_calls_from_stream: Option<Vec<Value>>,
    finish_reason_from_stream: Option<String>,
    sent_assistant_role_chunk: bool,
    buffering_structured_json: bool,
    pending_reasoning_text: String,
    /// All reasoning text received so far (for [`is_reasoning_replay`]).
    reasoning_seen: String,
}

impl ChatStreamState {
    fn has_tool_calls(&self) -> bool {
        self.tool_calls_from_stream.as_ref().map(|c| !c.is_empty()).unwrap_or(false)
    }
}

struct ChunkCtx<'a> {
    request_id: &'a str,
    created: i64,
    can_infer: bool,
}

async fn write_role_chunk_once(ctx: &StreamCtx<'_>, cc: &ChunkCtx<'_>, st: &mut ChatStreamState) {
    if !st.sent_assistant_role_chunk {
        ctx.out.data(&chat_chunk(cc.request_id, cc.created, ctx.model_id, json!({ "role": "assistant" }), Value::Null)).await;
        st.sent_assistant_role_chunk = true;
    }
}

/// One `{ type: 'chunk' }` of the normalized stream (shared by the primary and the
/// fallback loops).
async fn handle_stream_chunk(
    ctx: &StreamCtx<'_>,
    cc: &ChunkCtx<'_>,
    st: &mut ChatStreamState,
    chunk: crate::providers::handler::StreamChunk,
) {
    if let Some(r) = chunk.reasoning.as_deref().filter(|r| !r.is_empty() && !ctx.suppress_reasoning) {
        if !is_reasoning_replay(&st.reasoning_seen, r) {
            st.reasoning_seen.push_str(r);
            st.pending_reasoning_text.push_str(r);
        }
    }
    let has_tool_chunk = chunk.tool_calls.as_ref().map(|c| !c.is_empty()).unwrap_or(false);
    let mut content = if has_tool_chunk { String::new() } else { chunk.chunk.clone() };
    if !content.is_empty() && !st.pending_reasoning_text.is_empty() {
        content = compose_assistant_content(&content, Some(&st.pending_reasoning_text), Some(&ctx.req.headers));
        st.pending_reasoning_text.clear();
    }
    if has_tool_chunk {
        st.tool_calls_from_stream = chunk.tool_calls.clone();
    }
    if let Some(f) = chat_finish_reason(chunk.finish_reason.as_deref()) {
        st.finish_reason_from_stream = Some(f);
    }
    if !content.is_empty() {
        st.stream_output_text.push_str(&content);
    }
    if st.tool_calls_from_stream.is_none() && cc.can_infer {
        let trimmed = st.stream_output_text.trim_start();
        if st.buffering_structured_json || trimmed.starts_with('{') || trimmed.starts_with('[') {
            st.buffering_structured_json = true;
        }
    }
    write_role_chunk_once(ctx, cc, st).await;
    if st.buffering_structured_json && st.tool_calls_from_stream.is_none() {
        return;
    }
    let streamed_calls = if has_tool_chunk { normalize_tool_calls_for_stream(chunk.tool_calls.as_deref()) } else { None };
    if content.is_empty() && !has_tool_chunk {
        return;
    }
    let mut delta = Map::new();
    if !content.is_empty() {
        delta.insert("content".into(), json!(content));
    }
    if let Some(calls) = streamed_calls.filter(|c| !c.is_empty()) {
        delta.insert("tool_calls".into(), Value::Array(calls));
    }
    let finish = chat_finish_reason(chunk.finish_reason.as_deref()).map(Value::String).unwrap_or(Value::Null);
    ctx.out.data(&chat_chunk(cc.request_id, cc.created, ctx.model_id, Value::Object(delta), finish)).await;
}

fn handle_stream_final(st: &mut ChatStreamState, f: crate::providers::handler::StreamFinal, primary: bool) {
    if primary || f.token_usage != 0.0 {
        st.total_token_usage = f.token_usage;
    }
    if let Some(p) = f.prompt_tokens {
        st.prompt_tokens_final = Some(p);
    }
    if let Some(c) = f.completion_tokens {
        st.completion_tokens_final = Some(c);
    }
    if !f.response.is_empty() {
        st.stream_output_text = f.response;
    }
    if let Some(calls) = f.tool_calls.filter(|c| !c.is_empty()) {
        st.tool_calls_from_stream = Some(calls);
    }
    if let Some(r) = chat_finish_reason(f.finish_reason.as_deref()) {
        st.finish_reason_from_stream = Some(r);
    }
}

fn estimate_prompt_tokens(formatted: &[IMessage]) -> f64 {
    formatted.iter().map(|m| estimate_tokens_from_content(&m.content)).sum()
}

async fn stream_normalized(ctx: &StreamCtx<'_>, disable_passthrough: bool) -> anyhow::Result<()> {
    let mut stream = handle_streaming_messages(ctx.formatted.to_vec(), ctx.model_id, ctx.user_api_key, build_handler_request_options(ctx.req, disable_passthrough));
    let started = now_ms();
    let request_id = format!("chatcmpl-{}", now_ms());
    let cc = ChunkCtx { request_id: &request_id, created: started.div_euclid(1000), can_infer: ctx.tools.and_then(Value::as_array).map(|a| !a.is_empty()).unwrap_or(false) };
    let mut st = ChatStreamState::default();
    let mut passthrough_handled = false;
    let mut fallback_to_normalized = false;

    while let Some(item) = stream.next().await {
        match item? {
            StreamEvent::Passthrough { provider_id, passthrough, .. } => {
                if passthrough.mode.as_str() != "openai-chat-sse" {
                    tracing::info!("[StreamPassthrough] Fallback used for /chat/completions due to mode mismatch ({}).", passthrough.mode.as_str());
                    drop(passthrough);
                    fallback_to_normalized = true;
                    break;
                }
                passthrough_handled = true;
                ctx.out.stop_heartbeat();
                tracing::info!("[StreamPassthrough] Forwarding raw upstream SSE for /chat/completions via {provider_id}.");
                let mut forwarded_any = false;
                let mut usage_text = String::new();
                let mut prompt_u: Option<f64> = None;
                let mut completion_u: Option<f64> = None;
                let mut total_u: Option<f64> = None;
                {
                    let mut parser = create_sse_data_parser(|line: String, _event: Option<String>| {
                        if line.is_empty() || line == "[DONE]" {
                            return;
                        }
                        let Ok(parsed) = serde_json::from_str::<Value>(&line) else { return };
                        if let Some(Value::String(d)) = parsed.pointer("/choices/0/delta/content") {
                            usage_text.push_str(d);
                        }
                        let usage = extract_usage_tokens(parsed.get("usage").unwrap_or(&Value::Null));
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
                    let mut body = passthrough.upstream.bytes_stream();
                    let mut pipe_error: Option<anyhow::Error> = None;
                    while let Some(chunk) = body.next().await {
                        match chunk {
                            Ok(bytes) => {
                                if !bytes.is_empty() {
                                    forwarded_any = true;
                                }
                                ctx.res.write(bytes.clone()).await;
                                parser.feed_bytes(&bytes);
                            }
                            Err(e) => {
                                pipe_error = Some(e.into());
                                break;
                            }
                        }
                    }
                    if let Some(e) = pipe_error {
                        if !forwarded_any {
                            tracing::warn!("[StreamPassthrough] Fallback used for /chat/completions due to passthrough pipe error before first byte: {e}");
                            fallback_to_normalized = true;
                            passthrough_handled = false;
                        } else {
                            return Err(e);
                        }
                    }
                }
                st.stream_output_text.push_str(&usage_text);
                if prompt_u.is_some() {
                    st.prompt_tokens_from_usage = prompt_u;
                }
                if completion_u.is_some() {
                    st.completion_tokens_from_usage = completion_u;
                }
                if let Some(t) = total_u {
                    st.total_token_usage = t;
                }
                break;
            }
            StreamEvent::Chunk(chunk) => handle_stream_chunk(ctx, &cc, &mut st, chunk).await,
            StreamEvent::Final(f) => handle_stream_final(&mut st, f, true),
        }
    }
    drop(stream);

    if fallback_to_normalized {
        let mut fallback = handle_streaming_messages(ctx.formatted.to_vec(), ctx.model_id, ctx.user_api_key, build_handler_request_options(ctx.req, true));
        while let Some(item) = fallback.next().await {
            match item? {
                StreamEvent::Chunk(chunk) => handle_stream_chunk(ctx, &cc, &mut st, chunk).await,
                StreamEvent::Final(f) => handle_stream_final(&mut st, f, false),
                StreamEvent::Passthrough { .. } => {}
            }
        }
    }

    if !st.pending_reasoning_text.is_empty() && !st.has_tool_calls() {
        write_role_chunk_once(ctx, &cc, &mut st).await;
        let buffered = compose_assistant_content("", Some(&st.pending_reasoning_text), Some(&ctx.req.headers));
        st.stream_output_text.push_str(&buffered);
        ctx.out.data(&chat_chunk(&request_id, cc.created, ctx.model_id, json!({ "content": buffered }), Value::Null)).await;
        st.pending_reasoning_text.clear();
    }
    if !st.has_tool_calls() && !st.stream_output_text.is_empty() {
        st.stream_output_text = compose_assistant_content(&st.stream_output_text, None, Some(&ctx.req.headers));
    }

    if passthrough_handled {
        if st.total_token_usage <= 0.0 {
            let prompt = st.prompt_tokens_from_usage.unwrap_or_else(|| estimate_prompt_tokens(ctx.formatted));
            let completion = st.completion_tokens_from_usage.unwrap_or_else(|| estimate_tokens_from_text(&st.stream_output_text, Direction::Output));
            st.total_token_usage = prompt + completion;
        }
        update_user_token_usage(st.total_token_usage, ctx.user_api_key, TokenUsageOptions { model_id: Some(ctx.model_id.to_string()), ..Default::default() }).await?;
        if !ctx.res.completed() {
            ctx.res.end(None);
        }
        return Ok(());
    }

    let final_prompt = st.prompt_tokens_final.or(st.prompt_tokens_from_usage).unwrap_or_else(|| estimate_prompt_tokens(ctx.formatted));
    let final_completion =
        st.completion_tokens_final.or(st.completion_tokens_from_usage).unwrap_or_else(|| estimate_tokens_from_text(&st.stream_output_text, Direction::Output));
    if st.total_token_usage <= 0.0 {
        st.total_token_usage = final_prompt + final_completion;
    }
    update_user_token_usage(
        st.total_token_usage,
        ctx.user_api_key,
        TokenUsageOptions {
            model_id: Some(ctx.model_id.to_string()),
            prompt_tokens: Some(final_prompt),
            completion_tokens: Some(final_completion),
            ..Default::default()
        },
    )
    .await?;

    if !st.has_tool_calls() && !st.stream_output_text.is_empty() {
        let inferred = infer_tool_calls_from_json_text(&st.stream_output_text, ctx.tools, ctx.tool_choice);
        if let Some(calls) = inferred.filter(|c| !c.is_empty()) {
            let normalized = normalize_tool_calls_for_stream(Some(&calls));
            st.tool_calls_from_stream = Some(calls);
            st.finish_reason_from_stream = Some("tool_calls".into());
            ctx.out.data(&chat_chunk(&request_id, cc.created, ctx.model_id, json!({ "tool_calls": normalized }), Value::Null)).await;
        } else if st.buffering_structured_json {
            ctx.out.data(&chat_chunk(&request_id, cc.created, ctx.model_id, json!({ "content": st.stream_output_text }), Value::Null)).await;
        }
    }

    let finish = st.finish_reason_from_stream.clone().unwrap_or_else(|| if st.has_tool_calls() { "tool_calls".into() } else { "stop".into() });
    let mut final_chunk = chat_chunk(&request_id, cc.created, ctx.model_id, json!({}), json!(finish));
    if ctx.include_usage {
        final_chunk["usage"] = json!({
            "prompt_tokens": num(final_prompt),
            "completion_tokens": num(final_completion),
            "total_tokens": num(st.total_token_usage)
        });
    }
    ctx.out.data(&final_chunk).await;
    ctx.out.write_str("data: [DONE]\n\n").await;
    ctx.res.end(None);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_url_sanitized() {
        let mut msgs = vec![json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo AAAA"}}]})];
        sanitize_data_image_urls(&mut msgs);
        let url = msgs[0]["content"][0]["image_url"]["url"].as_str().unwrap();
        assert!(url.starts_with("data:image/png;base64,iVBORw0KGgo"));
        assert!(!url.contains(' '));
    }

    #[test]
    fn message_conversion_lenient() {
        let m = chat_message_to_imessage(&json!({"role": "user", "content": "hi", "temperature": "hot", "custom": 1}));
        assert_eq!(m.role.as_deref(), Some("user"));
        assert_eq!(m.content, json!("hi"));
        assert_eq!(m.extra.get("custom"), Some(&json!(1)));
        assert_eq!(m.temperature, None);
    }

    #[test]
    fn structured_output_and_finish_reason() {
        assert!(wants_structured_output(&json!({"response_format": {"type": "json_object"}})));
        assert!(wants_structured_output(&json!({"response_format": {"type": "json_schema", "json_schema": {}}})));
        assert!(!wants_structured_output(&json!({"response_format": {"type": "text"}})));
        assert!(!wants_structured_output(&json!({})));
        assert_eq!(chat_finish_reason(Some("completed")).as_deref(), Some("stop"));
        assert_eq!(chat_finish_reason(Some("length")).as_deref(), Some("length"));
        assert_eq!(chat_finish_reason(Some("")), None);
        assert_eq!(chat_finish_reason(None), None);
    }

    #[test]
    fn reasoning_replay() {
        assert!(!is_reasoning_replay("", "abc"));
        assert!(is_reasoning_replay("abc", "abc"));
        assert!(!is_reasoning_replay("ab", "abc"));
        assert!(is_reasoning_replay("real", "Planning the response before generating the final answer."));
        assert!(!is_reasoning_replay("", "Planning the response before generating the final answer."));
    }

    #[test]
    fn interaction_input() {
        assert_eq!(interaction_input_text(Some(&json!("x"))), "x");
        assert_eq!(interaction_input_text(Some(&json!({"a": 1}))), "{\"a\":1}");
        assert_eq!(interaction_input_text(None), "");
    }
}
