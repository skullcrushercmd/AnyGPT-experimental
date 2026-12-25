//! Port of `apps/api/routes/gemini.ts`.
//!
//! Gemini-compatible routes, mounted at `/v2` (so `/v2/models/:modelId/generateContent`,
//! `/v2/interactions`, `/v2/interactions/:interactionId`). Auth reads `x-goog-api-key`.
//!
//! - `POST /models/:modelId/generateContent`: `contents[].parts` (text, inline image /
//!   audio data, image `fileData`) become handler messages (`model` role ->
//!   `assistant`); `generationConfig` (response modalities, MIME type, voice,
//!   temperature, topP, maxOutputTokens) and `systemInstruction` ride on the last
//!   message. A `data:<mime>;base64,<data>` answer comes back as `inlineData`.
//! - `POST /interactions`: stateless Interactions (deep research). The request is sealed
//!   into a signed, key-bound `interaction_id` (15 min TTL); `GET
//!   /interactions/:interactionId` verifies it and runs the interaction.
//!
//! Fixes:
//! - A handler failure after every provider failed ("Failed to process request: ...") is
//!   always the 503 answer; the TS relayed a provider-side `Unauthorized` text from the
//!   last error as the client's own 401.
//! - Security: an upstream Interactions API failure is answered with a generic message;
//!   the TS relayed the upstream error body (`Gemini Interactions API failed: [...]
//!   <body>`) to the client whenever it happened to contain `Invalid` / `Unauthorized`.
//! - `audio` is attached to the last message only when `generationConfig` gives a
//!   response MIME type or a voice. The TS always attached `{ format, voice }` (both
//!   undefined), and since the handler treats any `audio` object as a request for audio
//!   output, every plain-text generateContent call required the `audio_output`
//!   capability and failed with 500 on text models.
//! - The interaction token KDF (scrypt) runs on the blocking pool.
//! - `/interactions` works at all: the TS `scryptSync(key, secret, 32, { N: 2^15, r: 8 })`
//!   needs 32 MiB, over Node's / Bun's default `maxmem`, so every create and poll threw
//!   `memory limit exceeded` and answered 500. `modules::interactions` computes the same
//!   scrypt hash without that cap (tokens keep the TS byte format).

use std::sync::Arc;

use serde_json::{json, Map, Value};

use crate::modules::error_logger::{log_anyhow_error, log_error};
use crate::modules::interactions::{
    create_interaction_token_async, execute_gemini_interaction, get_interactions_signing_secret, normalize_deep_research_model,
    verify_interaction_token_async, InteractionRequest, InteractionTokenClient,
};
use crate::modules::middleware_factory::{normalize_api_key, run_auth_middleware, run_rate_limit_middleware, AuthHandlers, RateLimitHandlers, ResponsePayload};
use crate::modules::plan_access::{build_model_access_error, is_model_allowed_for_tier};
use crate::modules::redaction::redact_token;
use crate::modules::request_queue::json_num;
use crate::modules::user_data::{js_trim, update_user_token_usage, TokenUsageOptions};
use crate::providers::handler::{handle_messages, HandleOptions};
use crate::providers::interfaces::{IMessage, MessageModel};
use crate::support::compat::{handler, BodyError, Handler, HandlerResult, Request, Response, Router};
use crate::support::js::{js_number_to_string, now_iso};

const INTERACTIONS_TOKEN_TTL_SECONDS: i64 = 15 * 60;
const UPSTREAM_INTERACTION_FAILURE_PREFIX: &str = "Gemini Interactions API failed";

fn auth_handlers() -> AuthHandlers {
    AuthHandlers {
        extract_api_key: Arc::new(|req: &Request| normalize_api_key(req.header("x-goog-api-key"))),
        on_missing_api_key: Arc::new(|req| {
            Box::pin(async move {
                let timestamp = now_iso();
                let message = "API key missing. Please pass an API key in 'x-goog-api-key' header.";
                log_error(&json!({"message": message, "code": 401, "status": "UNAUTHENTICATED"}), Some(&req));
                ResponsePayload::new(401, json!({"error": {"code": 401, "message": message, "status": "UNAUTHENTICATED"}, "timestamp": timestamp}))
            })
        }),
        on_invalid_api_key: Arc::new(|req, details| {
            Box::pin(async move {
                let timestamp = now_iso();
                let status_text = if details.status_code == 429 { "RESOURCE_EXHAUSTED" } else { "UNAUTHENTICATED" };
                let reason = details.error.clone().filter(|e| !e.is_empty()).unwrap_or_else(|| "Please pass a valid API key.".into());
                let log_msg = format!("API key not valid. {reason}");
                log_error(
                    &json!({
                        "message": log_msg,
                        "details": details.error,
                        "apiKey": redact_token(Some(&details.api_key)),
                        "code": details.status_code,
                        "status": status_text,
                    }),
                    Some(&req),
                );
                ResponsePayload::new(
                    details.status_code,
                    json!({"error": {"code": details.status_code, "message": log_msg, "status": status_text}, "timestamp": timestamp}),
                )
            })
        }),
        on_internal_error: Arc::new(|req, error| {
            Box::pin(async move {
                let timestamp = now_iso();
                log_anyhow_error(&error, Some(&req));
                tracing::error!("Gemini Route - Error during auth/usage check: {error:#}");
                ResponsePayload::new(
                    500,
                    json!({"error": "Internal Server Error", "reference": "Error during authentication processing.", "timestamp": timestamp}),
                )
            })
        }),
    }
}

fn rate_limit_handlers() -> RateLimitHandlers {
    RateLimitHandlers {
        on_missing_context: Arc::new(|req| {
            Box::pin(async move {
                let timestamp = now_iso();
                let err_msg = "Internal Error: API Key or Tier Limits missing after auth (Gemini rateLimitMiddleware).";
                log_error(&json!({"message": err_msg, "requestPath": req.path}), Some(&req));
                tracing::error!("{err_msg}");
                ResponsePayload::new(500, json!({"error": "Internal Server Error", "reference": "Configuration error for rate limiting.", "timestamp": timestamp}))
            })
        }),
        on_denied: Arc::new(|req, details| {
            Box::pin(async move {
                let timestamp = now_iso();
                let err = json!({
                    "message": format!(
                        "Rate limit exceeded: Max {} {}. Please try again later.",
                        js_number_to_string(details.limit),
                        details.window.as_str().to_uppercase()
                    ),
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                });
                log_error(&err, Some(&req));
                ResponsePayload::new(429, json!({"error": err, "timestamp": timestamp}))
            })
        }),
    }
}

fn auth_and_usage_middleware() -> Handler {
    let handlers = auth_handlers();
    handler(move |req, res| {
        let handlers = handlers.clone();
        async move {
            run_auth_middleware(&req, &res, &handlers).await;
            Ok(())
        }
    })
}

fn rate_limit_middleware() -> Handler {
    let handlers = rate_limit_handlers();
    handler(move |req, res| {
        let handlers = handlers.clone();
        async move {
            run_rate_limit_middleware(&req, &res, &handlers).await;
            Ok(())
        }
    })
}

// ---------------------------------------------------------------------------
// Part mapping
// ---------------------------------------------------------------------------

fn str_field<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

/// `mapGeminiInputPart(part)`
fn map_gemini_input_part(part: &Value) -> Option<Value> {
    if !part.is_object() {
        return None;
    }
    if let Some(text) = str_field(part, "text") {
        return Some(json!({"type": "text", "text": text}));
    }
    if let Some(inline) = part.get("inlineData").filter(|v| v.is_object()) {
        let data = str_field(inline, "data").unwrap_or("");
        let mime = str_field(inline, "mimeType").unwrap_or("");
        if data.is_empty() || mime.is_empty() {
            return None;
        }
        let lower = mime.to_lowercase();
        if lower.starts_with("audio/") {
            return Some(json!({"type": "input_audio", "input_audio": {"data": data, "format": mime}}));
        }
        if lower.starts_with("image/") {
            return Some(json!({"type": "image_url", "image_url": {"url": format!("data:{mime};base64,{data}")}}));
        }
    }
    if let Some(file) = part.get("fileData").filter(|v| v.is_object()) {
        let uri = str_field(file, "fileUri").unwrap_or("");
        let mime = str_field(file, "mimeType").unwrap_or("image/jpeg");
        if !uri.is_empty() && mime.to_lowercase().starts_with("image/") {
            return Some(json!({"type": "image_url", "image_url": {"url": uri}}));
        }
    }
    None
}

fn is_js_line_terminator(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}')
}

/// `mapGeminiOutputParts(providerResponse)`: `/^data:([^;]+);base64,(.+)$/` -> inlineData.
fn map_gemini_output_parts(provider_response: &str) -> Value {
    if provider_response.is_empty() {
        return json!([{"text": ""}]);
    }
    let parsed = provider_response.strip_prefix("data:").and_then(|rest| {
        let semi = rest.find(';')?;
        let mime = &rest[..semi];
        let data = rest[semi..].strip_prefix(";base64,")?;
        (!mime.is_empty() && !data.is_empty() && !data.contains(is_js_line_terminator)).then_some((mime, data))
    });
    match parsed {
        Some((mime, data)) => json!([{"inlineData": {"mimeType": mime, "data": data}}]),
        None => json!([{"text": provider_response}]),
    }
}

/// `contents[]` -> `{ role, content }` (entries without usable parts are dropped).
fn map_contents(contents: &[Value]) -> Vec<(String, Value)> {
    contents
        .iter()
        .filter_map(|entry| {
            let parts = entry.get("parts")?.as_array()?;
            let mapped: Vec<Value> = parts.iter().filter_map(map_gemini_input_part).collect();
            if mapped.is_empty() {
                return None;
            }
            let content = if mapped.len() == 1 && mapped[0].get("type").and_then(Value::as_str) == Some("text") {
                mapped[0].get("text").cloned().unwrap_or(Value::Null)
            } else {
                Value::Array(mapped)
            };
            let role = str_field(entry, "role").unwrap_or("user");
            let role = if role == "model" { "assistant" } else { role };
            Some((role.to_string(), content))
        })
        .collect()
}

/// The generation options the TS spreads over the last message.
fn apply_generation_config(msg: &mut IMessage, body: &Value) {
    let config = body.get("generationConfig").filter(|v| v.is_object());
    let get = |k: &str| config.and_then(|c| c.get(k));
    msg.modalities = get("responseModalities").and_then(Value::as_array).map(|a| a.iter().filter_map(|m| m.as_str().map(str::to_string)).collect());
    let mut audio = Map::new();
    if let Some(mime) = get("responseMimeType").and_then(Value::as_str) {
        audio.insert("format".into(), json!(mime));
    }
    let voice = config
        .and_then(|c| c.pointer("/speechConfig/voiceConfig/prebuiltVoiceConfig/voiceName"))
        .and_then(Value::as_str);
    if let Some(v) = voice {
        audio.insert("voice".into(), json!(v));
    }
    // The TS always attached `audio: { format, voice }` (even with both undefined), and
    // a truthy `audio` makes the handler require `audio_output` from the model.
    msg.audio = (!audio.is_empty()).then_some(Value::Object(audio));
    msg.temperature = get("temperature").and_then(Value::as_f64);
    msg.top_p = get("topP").and_then(Value::as_f64);
    msg.max_output_tokens = get("maxOutputTokens").and_then(Value::as_f64);
    let system_text: Vec<&str> = body
        .pointer("/systemInstruction/parts")
        .and_then(Value::as_array)
        .map(|parts| parts.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).filter(|t| !t.is_empty()).collect())
        .unwrap_or_default();
    let system = system_text.join("\n");
    msg.system = (!system.is_empty()).then(|| Value::String(system));
}

fn gemini_error(res: &Response, req: &Request, status: u16, message: &str, status_text: &str, timestamp: &str) {
    let err = json!({"message": message, "code": status, "status": status_text});
    log_error(&err, Some(req));
    if !res.completed() {
        res.status(status).json(json!({"error": err, "timestamp": timestamp}));
    }
}

fn send_generate_failure(res: &Response, message: &str, syntax: bool, model_id: &str) {
    tracing::error!("Gemini Route - generateContent error: {message}");
    let timestamp = now_iso();
    let final_handler_error = message.contains("Failed to process request");
    let (status, status_text, client_message): (u16, &str, String) = if syntax {
        (400, "INVALID_ARGUMENT", "Invalid JSON payload.".into())
    } else if !final_handler_error && (message.contains("Unauthorized") || message.contains("API key not valid")) {
        (401, "UNAUTHENTICATED", message.to_string())
    } else if !final_handler_error && message.contains("limit reached") {
        (429, "RESOURCE_EXHAUSTED", message.to_string())
    } else if message.contains("No currently active provider supports model") || message.contains("No provider (active or disabled) supports model") {
        (404, "NOT_FOUND", format!("Model {model_id} not found or is not supported."))
    } else if final_handler_error {
        (503, "UNAVAILABLE", "The service is currently unavailable. Please try again later.".into())
    } else if message.contains("Invalid request body: Could not extract valid user parts") {
        (400, "INVALID_ARGUMENT", message.to_string())
    } else {
        (500, "INTERNAL", String::new())
    };
    if res.completed() {
        return;
    }
    if status == 500 {
        res.status(500).json(json!({
            "error": "Internal Server Error",
            "reference": "An unexpected error occurred processing the Gemini request.",
            "timestamp": timestamp,
        }));
    } else {
        res.status(status).json(json!({"error": {"code": status, "message": client_message, "status": status_text}, "timestamp": timestamp}));
    }
}

async fn generate_content_route(req: Request, res: Response) -> HandlerResult {
    let route_timestamp = now_iso();
    let model_id = req.param("modelId").unwrap_or("").to_string();
    let (Some(user_api_key), Some(tier_limits), false) = (req.api_key(), req.tier_limits(), model_id.is_empty()) else {
        gemini_error(&res, &req, 400, "Bad Request: Missing API key, tier limits, or model ID after middleware.", "INVALID_ARGUMENT", &route_timestamp);
        return Ok(());
    };
    if !is_model_allowed_for_tier(&model_id, Some(&tier_limits)) {
        let err = build_model_access_error(&model_id, Some(&tier_limits));
        let status = err.get("statusCode").and_then(Value::as_u64).unwrap_or(403) as u16;
        if !res.completed() {
            res.status(status).json(json!({"error": err, "timestamp": route_timestamp}));
        }
        return Ok(());
    }

    let body = match req.json().await {
        Ok(v) => v,
        Err(e) => {
            let syntax = matches!(e, BodyError::Json(_));
            log_error(&json!({"name": if syntax { "SyntaxError" } else { "Error" }, "message": e.to_string()}), Some(&req));
            send_generate_failure(&res, &e.to_string(), syntax, &model_id);
            return Ok(());
        }
    };
    let contents = match body.get("contents") {
        Some(Value::Array(c)) if !c.is_empty() => c.clone(),
        _ => {
            gemini_error(&res, &req, 400, "Invalid request body: Missing or invalid 'contents' array.", "INVALID_ARGUMENT", &now_iso());
            return Ok(());
        }
    };
    let mapped = map_contents(&contents);
    if mapped.is_empty() {
        gemini_error(&res, &req, 400, "Invalid request body: Unsupported or empty 'contents'.", "INVALID_ARGUMENT", &now_iso());
        return Ok(());
    }
    let last = mapped.len() - 1;
    let formatted: Vec<IMessage> = mapped
        .into_iter()
        .enumerate()
        .map(|(idx, (role, content))| {
            let mut msg = IMessage { role: Some(role), content, model: MessageModel { id: model_id.clone() }, ..Default::default() };
            if idx == last {
                apply_generation_config(&mut msg, &body);
            }
            msg
        })
        .collect();

    let outcome: anyhow::Result<Value> = async {
        let result = handle_messages(&formatted, &model_id, &user_api_key, HandleOptions::with_request_id(req.request_id.clone())).await?;
        let total_tokens = if result.token_usage.is_finite() { result.token_usage } else { 0.0 };
        update_user_token_usage(total_tokens, &user_api_key, TokenUsageOptions::default()).await?;
        let mut usage = Map::new();
        usage.insert("totalTokenCount".into(), json_num(total_tokens));
        if result.prompt_tokens.is_finite() {
            usage.insert("promptTokenCount".into(), json_num(result.prompt_tokens));
        }
        if result.completion_tokens.is_finite() {
            usage.insert("candidatesTokenCount".into(), json_num(result.completion_tokens));
        }
        Ok(json!({
            "candidates": [{
                "content": {"parts": map_gemini_output_parts(&result.response), "role": "model"},
                "finishReason": "STOP",
                "index": 0,
                "safetyRatings": [
                    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "probability": "NEGLIGIBLE"},
                    {"category": "HARM_CATEGORY_HATE_SPEECH", "probability": "NEGLIGIBLE"},
                    {"category": "HARM_CATEGORY_HARASSMENT", "probability": "NEGLIGIBLE"},
                    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "probability": "NEGLIGIBLE"}
                ]
            }],
            "usageMetadata": usage,
        }))
    }
    .await;
    match outcome {
        Ok(body) => res.json(body),
        Err(e) => {
            log_anyhow_error(&e, Some(&req));
            send_generate_failure(&res, &e.to_string(), false, &model_id);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Interactions
// ---------------------------------------------------------------------------

async fn create_interaction_route(req: Request, res: Response) -> HandlerResult {
    let timestamp = now_iso();
    let (Some(api_key), Some(_)) = (req.api_key(), req.tier_limits()) else {
        gemini_error(&res, &req, 400, "Bad Request: Missing API key or tier limits after middleware.", "INVALID_ARGUMENT", &timestamp);
        return Ok(());
    };
    let outcome: anyhow::Result<Option<Value>> = async {
        let mut body = req.json().await.map_err(|e| anyhow::anyhow!(e.to_string()))?;
        if let Value::Object(m) = &mut body {
            let reasoning_missing = !m.contains_key("reasoning");
            if reasoning_missing {
                if let Some(effort) = m.get("reasoning_effort").cloned() {
                    m.insert("reasoning".into(), effort);
                }
            }
        }
        if !body.is_object() && !body.is_array() {
            gemini_error(&res, &req, 400, "Invalid request body.", "INVALID_ARGUMENT", &timestamp);
            return Ok(None);
        }
        let model = body.get("model").and_then(Value::as_str).map(|m| js_trim(m).to_string()).unwrap_or_default();
        let input = body.get("input").and_then(Value::as_str).unwrap_or("").to_string();
        if model.is_empty() || input.is_empty() {
            gemini_error(&res, &req, 400, "model and input are required.", "INVALID_ARGUMENT", &timestamp);
            return Ok(None);
        }
        let agent = body.get("agent").and_then(Value::as_str);
        let normalized = normalize_deep_research_model(&model, agent);
        let object_field = |k: &str| body.get(k).filter(|v| v.is_object() || v.is_array()).cloned();
        let interaction_request = InteractionRequest {
            model: normalized.model,
            input,
            tools: body.get("tools").and_then(Value::as_array).cloned(),
            response_format: object_field("response_format"),
            generation_config: object_field("generation_config"),
            agent: normalized.agent,
            reasoning: body.get("reasoning").cloned(),
        };
        let secret = get_interactions_signing_secret()?;
        let interaction_id =
            create_interaction_token_async(interaction_request, api_key, InteractionTokenClient::Gemini, INTERACTIONS_TOKEN_TTL_SECONDS, secret, Some(model))
                .await?;
        Ok(Some(json!({"id": interaction_id, "status": "processing"})))
    }
    .await;
    match outcome {
        Ok(Some(body)) => res.json(body),
        Ok(None) => {}
        Err(e) => {
            log_anyhow_error(&e, Some(&req));
            if !res.completed() {
                res.status(500).json(json!({"error": "Internal Server Error", "reference": "Failed to create interaction.", "timestamp": now_iso()}));
            }
        }
    }
    Ok(())
}

async fn get_interaction_route(req: Request, res: Response) -> HandlerResult {
    let timestamp = now_iso();
    let interaction_id = req.param("interactionId").unwrap_or("").to_string();
    let (Some(api_key), Some(_), false) = (req.api_key(), req.tier_limits(), interaction_id.is_empty()) else {
        gemini_error(&res, &req, 400, "Bad Request: Missing API key or interaction id.", "INVALID_ARGUMENT", &timestamp);
        return Ok(());
    };
    let outcome: anyhow::Result<Value> = async {
        let secret = get_interactions_signing_secret()?;
        let payload = verify_interaction_token_async(interaction_id.clone(), api_key.clone(), secret).await?;
        let result = execute_gemini_interaction(&payload.request, None).await?;
        let usage = result.get("usage").filter(|u| u.is_object());
        let total = usage
            .and_then(|u| u.get("total_tokens"))
            .and_then(Value::as_f64)
            .or_else(|| result.pointer("/usageMetadata/totalTokenCount").and_then(Value::as_f64))
            .unwrap_or(0.0);
        if total > 0.0 {
            update_user_token_usage(total, &api_key, TokenUsageOptions::default()).await?;
        }
        let mut out = Map::new();
        out.insert("id".into(), json!(interaction_id));
        out.insert("status".into(), json!("completed"));
        out.insert("outputs".into(), result.get("outputs").filter(|o| o.is_array()).cloned().unwrap_or_else(|| json!([])));
        if let Some(u) = result.get("usage") {
            out.insert("usage".into(), u.clone());
        }
        Ok(Value::Object(out))
    }
    .await;
    match outcome {
        Ok(body) => res.json(body),
        Err(e) => {
            log_anyhow_error(&e, Some(&req));
            let message = e.to_string();
            let syntax = e.downcast_ref::<serde_json::Error>().is_some();
            let upstream = message.starts_with(UPSTREAM_INTERACTION_FAILURE_PREFIX);
            let (status, status_text) = if syntax || message.contains("Invalid") {
                (400, "INVALID_ARGUMENT")
            } else if message.contains("expired") {
                (410, "FAILED_PRECONDITION")
            } else if message.contains("Unauthorized") || message.contains("API key not valid") {
                (401, "UNAUTHENTICATED")
            } else {
                (500, "INTERNAL")
            };
            let client_message = if status == 500 {
                "Internal server error.".to_string()
            } else if upstream {
                "Gemini Interactions API request failed.".to_string()
            } else {
                message
            };
            if !res.completed() {
                res.status(status).json(json!({"error": {"code": status, "message": client_message, "status": status_text}, "timestamp": now_iso()}));
            }
        }
    }
    Ok(())
}

/// The Gemini-compatible router (`geminiRouter`), mounted at `/v2`.
pub fn gemini_router() -> Router {
    let mut r = Router::new();
    r.post("/models/:modelId/generateContent", vec![auth_and_usage_middleware(), rate_limit_middleware(), handler(generate_content_route)]);
    r.post("/interactions", vec![auth_and_usage_middleware(), rate_limit_middleware(), handler(create_interaction_route)]);
    r.get("/interactions/:interactionId", vec![auth_and_usage_middleware(), rate_limit_middleware(), handler(get_interaction_route)]);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_parts_map_like_the_ts() {
        assert_eq!(map_gemini_input_part(&json!({"text": "hi"})), Some(json!({"type": "text", "text": "hi"})));
        assert_eq!(
            map_gemini_input_part(&json!({"inlineData": {"data": "AAA", "mimeType": "image/png"}})),
            Some(json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}))
        );
        assert_eq!(
            map_gemini_input_part(&json!({"inlineData": {"data": "AAA", "mimeType": "Audio/wav"}})),
            Some(json!({"type": "input_audio", "input_audio": {"data": "AAA", "format": "Audio/wav"}}))
        );
        assert_eq!(map_gemini_input_part(&json!({"inlineData": {"data": "", "mimeType": "image/png"}})), None);
        assert_eq!(map_gemini_input_part(&json!({"fileData": {"fileUri": "gs://x"}})), Some(json!({"type": "image_url", "image_url": {"url": "gs://x"}})));
        assert_eq!(map_gemini_input_part(&json!({"fileData": {"fileUri": "gs://x", "mimeType": "video/mp4"}})), None);
        assert_eq!(map_gemini_input_part(&json!("x")), None);
    }

    #[test]
    fn output_parts_detect_data_urls() {
        assert_eq!(map_gemini_output_parts(""), json!([{"text": ""}]));
        assert_eq!(map_gemini_output_parts("hello"), json!([{"text": "hello"}]));
        assert_eq!(map_gemini_output_parts("data:image/png;base64,QUJD"), json!([{"inlineData": {"mimeType": "image/png", "data": "QUJD"}}]));
        assert_eq!(map_gemini_output_parts("data:image/png;base64,QU\nJD"), json!([{"text": "data:image/png;base64,QU\nJD"}]));
        assert_eq!(map_gemini_output_parts("data:;base64,QUJD"), json!([{"text": "data:;base64,QUJD"}]));
    }

    #[test]
    fn contents_collapse_single_text_and_rename_model_role() {
        let mapped = map_contents(&[
            json!({"role": "user", "parts": [{"text": "a"}]}),
            json!({"role": "model", "parts": [{"text": "b"}, {"text": "c"}]}),
            json!({"parts": [{"unknown": 1}]}),
            json!(null),
        ]);
        assert_eq!(mapped.len(), 2);
        assert_eq!(mapped[0], ("user".to_string(), json!("a")));
        assert_eq!(mapped[1].0, "assistant");
        assert_eq!(mapped[1].1, json!([{"type": "text", "text": "b"}, {"type": "text", "text": "c"}]));
    }

    #[test]
    fn generation_config_rides_on_the_message() {
        let body = json!({
            "generationConfig": {"responseModalities": ["AUDIO"], "responseMimeType": "audio/wav", "temperature": 0.2, "topP": 0.9, "maxOutputTokens": 64,
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}}},
            "systemInstruction": {"parts": [{"text": "be brief"}, {"text": ""}, {"text": "ok"}]},
        });
        let mut plain = IMessage::default();
        apply_generation_config(&mut plain, &json!({"generationConfig": {"temperature": 0.5}}));
        assert_eq!((plain.audio, plain.temperature), (None, Some(0.5)));
        let mut m = IMessage::default();
        apply_generation_config(&mut m, &body);
        assert_eq!(m.modalities, Some(vec!["AUDIO".to_string()]));
        assert_eq!(m.audio, Some(json!({"format": "audio/wav", "voice": "Kore"})));
        assert_eq!((m.temperature, m.top_p, m.max_output_tokens), (Some(0.2), Some(0.9), Some(64.0)));
        assert_eq!(m.system, Some(json!("be brief\nok")));
    }
}
