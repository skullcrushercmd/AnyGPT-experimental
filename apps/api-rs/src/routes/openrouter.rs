//! Port of `apps/api/routes/openrouter.ts`.
//!
//! OpenRouter-compatible chat completions. The router defines `POST
//! /v6/chat/completions` and the server mounts it at `/v6`, so the served path is
//! `/v6/v6/chat/completions` (as in the TS). Bearer auth, per-key completion limits,
//! tier model access on the requested id; the handler gets the base model id (the part
//! after the last `/`, so `openai/gpt-4o` -> `gpt-4o`) plus the request's generation
//! options; the answer echoes the requested id and adds `_latency_ms`, `_provider_id`
//! and `_base_model_used`. `reasoning_effort` is accepted for `reasoning`.
//! `X-Image-Fetch-Referer` / `X-Image-Referer` (http/https only) is passed on for image
//! fetches.
//!
//! Fixes:
//! - A body that `extractMessageFromRequestBody` rejects (`Request parse failed: ...`) is
//!   a 400 (`code: 'invalid_request'`); the TS answered 500.
//! - A handler failure after every provider failed ("Failed to process request: ...") is
//!   never relayed as the client's own 401 / 429 (the TS forwarded the provider's
//!   `Unauthorized` / rate-limit text); the 402 credits check and the 503 answer keep
//!   their TS order.

use std::sync::Arc;

use serde_json::{json, Map, Value};

use crate::modules::middleware_factory::{extract_bearer_token, run_auth_middleware, run_rate_limit_middleware, AuthHandlers, RateLimitHandlers, ResponsePayload};
use crate::modules::plan_access::{build_model_access_error, is_model_allowed_for_tier};
use crate::modules::request_queue::json_num;
use crate::modules::user_data::{extract_message_from_request_body, update_user_token_usage, TokenUsageOptions};
use crate::providers::handler::{handle_messages, HandleOptions};
use crate::providers::interfaces::{IMessage, MessageModel};
use crate::routes::anthropic::estimate_tokens;
use crate::support::compat::{handler, BodyError, Handler, HandlerResult, Request, Response, Router};
use crate::support::js::{js_number_to_string, now_ms};

fn auth_handlers() -> AuthHandlers {
    AuthHandlers {
        extract_api_key: Arc::new(|req: &Request| extract_bearer_token(req.header("authorization"))),
        on_missing_api_key: Arc::new(|_req| {
            Box::pin(async { ResponsePayload::new(401, json!({"error": {"message": "Invalid Authentication header", "code": "invalid_auth_header"}})) })
        }),
        on_invalid_api_key: Arc::new(|_req, details| {
            Box::pin(async move {
                let code = if details.status_code == 429 { "rate_limit_exceeded" } else { "invalid_api_key" };
                let error = details.error.clone().filter(|e| !e.is_empty()).unwrap_or_else(|| "Invalid API Key".into());
                ResponsePayload::new(details.status_code, json!({"error": {"message": format!("Unauthorized: {error}"), "code": code}}))
            })
        }),
        on_internal_error: Arc::new(|_req, error| {
            Box::pin(async move {
                tracing::error!("OpenRouter Route - Error during auth/usage check: {error:#}");
                ResponsePayload::new(500, json!({"error": {"message": "Internal server error during validation.", "code": "internal_server_error"}}))
            })
        }),
    }
}

fn rate_limit_handlers() -> RateLimitHandlers {
    RateLimitHandlers {
        on_missing_context: Arc::new(|_req| {
            Box::pin(async {
                tracing::error!("OpenRouter Route - Internal Error: API Key or Tier Limits missing.");
                ResponsePayload::new(500, json!({"error": {"message": "Internal server error affecting rate limits.", "code": "internal_server_error"}}))
            })
        }),
        on_denied: Arc::new(|_req, details| {
            Box::pin(async move {
                let message = format!("Rate limit exceeded. Limit: {} {}.", js_number_to_string(details.limit), details.window.as_str().to_uppercase());
                ResponsePayload::new(429, json!({"error": {"message": message, "code": "rate_limit_exceeded"}}))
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

/// `normalizeImageFetchReferer(raw)`: an http(s) URL, normalized, or None.
fn normalize_image_fetch_referer(raw: Option<&str>) -> Option<String> {
    let value = raw.filter(|v| !v.is_empty())?;
    let parsed = url::Url::parse(value).ok()?;
    matches!(parsed.scheme(), "http" | "https").then(|| parsed.to_string())
}

fn send_error(res: &Response, status: u16, message: impl Into<String>, code: &str) {
    if !res.completed() {
        res.status(status).json(json!({"error": {"message": message.into(), "code": code}}));
    }
}

fn send_failure(res: &Response, message: &str, syntax: bool, model: Option<&str>) {
    tracing::error!("OpenRouter Route - /v6/chat/completions error: {message}");
    let lower = message.to_lowercase();
    let final_handler_error = message.contains("Failed to process request");
    if syntax {
        send_error(res, 400, "Invalid JSON payload.", "invalid_json");
    } else if message.starts_with("Request parse failed:") {
        send_error(res, 400, message, "invalid_request");
    } else if !final_handler_error && (message.contains("Unauthorized") || message.contains("Invalid API Key")) {
        send_error(res, 401, message, "invalid_api_key");
    } else if !final_handler_error && (message.contains("limit reached") || message.contains("Rate limit exceeded")) {
        send_error(res, 429, message, "rate_limit_exceeded");
    } else if lower.contains("requires more credits") || lower.contains("insufficient credits") || lower.contains("can only afford") || message.contains("status 402") {
        send_error(
            res,
            402,
            "Payment Required: insufficient credits for the requested max_tokens. Reduce max_tokens or add credits to the provider key.",
            "payment_required",
        );
    } else if message.contains("No currently active provider supports model") || message.contains("No provider (active or disabled) supports model") {
        let model = model.filter(|m| !m.is_empty()).unwrap_or("unknown");
        send_error(res, 404, format!("Unknown model: '{model}'. Please use one of the available models."), "model_not_found");
    } else if final_handler_error {
        send_error(res, 503, "Service temporarily unavailable. Please try again later.", "service_unavailable");
    } else {
        send_error(res, 500, "Internal server error.", "internal_server_error");
    }
}

fn number(v: Option<&Value>) -> Option<f64> {
    v.and_then(Value::as_f64)
}

/// `sharedMessageOptions` (+ `image_fetch_referer`) applied to every message.
fn shared_message_options(body: &Value, image_fetch_referer: Option<String>) -> IMessage {
    let get = |k: &str| body.get(k).filter(|v| !v.is_null()).cloned();
    IMessage {
        system: get("system"),
        response_format: get("response_format"),
        max_tokens: number(body.get("max_tokens")),
        max_output_tokens: number(body.get("max_output_tokens")),
        temperature: number(body.get("temperature")),
        top_p: number(body.get("top_p")),
        metadata: body.get("metadata").and_then(Value::as_object).cloned(),
        modalities: body.get("modalities").and_then(Value::as_array).map(|a| a.iter().filter_map(|m| m.as_str().map(str::to_string)).collect()),
        audio: get("audio"),
        tools: body.get("tools").and_then(Value::as_array).cloned(),
        tool_choice: get("tool_choice"),
        reasoning: get("reasoning"),
        instructions: body.get("instructions").and_then(Value::as_str).map(str::to_string),
        image_fetch_referer,
        ..Default::default()
    }
}

async fn chat_completions_route(req: Request, res: Response) -> HandlerResult {
    let (Some(user_api_key), Some(tier_limits)) = (req.api_key(), req.tier_limits()) else {
        send_error(&res, 500, "Internal Server Error: Auth data missing.", "internal_server_error");
        return Ok(());
    };
    let mut request_body = match req.json().await {
        Ok(v) => v,
        Err(BodyError::Json(m)) => {
            send_failure(&res, &m, true, None);
            return Ok(());
        }
        Err(e) => {
            send_failure(&res, &e.to_string(), false, None);
            return Ok(());
        }
    };
    if let Value::Object(m) = &mut request_body {
        if !m.contains_key("reasoning") {
            if let Some(effort) = m.get("reasoning_effort").cloned() {
                m.insert("reasoning".into(), effort);
            }
        }
    }
    let extracted = match extract_message_from_request_body(&request_body) {
        Ok(x) => x,
        Err(e) => {
            send_failure(&res, &e.to_string(), false, None);
            return Ok(());
        }
    };
    let original_model_id = extracted.model.clone();
    if original_model_id.is_empty() {
        send_error(&res, 400, "Missing 'model' field in request body.", "missing_field");
        return Ok(());
    }
    let base_model_id = original_model_id.rsplit('/').next().unwrap_or("").to_string();
    if crate::modules::user_data::js_trim(&base_model_id).is_empty() {
        send_error(&res, 400, "Invalid 'model' value in request body.", "invalid_model");
        return Ok(());
    }
    if !is_model_allowed_for_tier(&original_model_id, Some(&tier_limits)) {
        let err = build_model_access_error(&original_model_id, Some(&tier_limits));
        let status = err.get("statusCode").and_then(Value::as_u64).unwrap_or(403) as u16;
        if !res.completed() {
            res.status(status).json(json!({"error": err}));
        }
        return Ok(());
    }

    let referer = normalize_image_fetch_referer(req.header("x-image-fetch-referer").filter(|v| !v.is_empty()).or_else(|| req.header("x-image-referer")));
    let shared = shared_message_options(&request_body, referer);
    let formatted: Vec<IMessage> = extracted
        .messages
        .iter()
        .map(|m| IMessage { role: Some(m.role.clone()), content: m.content.clone(), model: MessageModel { id: base_model_id.clone() }, ..shared.clone() })
        .collect();

    let request_id = if req.request_id.is_empty() { uuid::Uuid::new_v4().to_string() } else { req.request_id.clone() };
    let outcome: anyhow::Result<Value> = async {
        let result = handle_messages(&formatted, &base_model_id, &user_api_key, HandleOptions::with_request_id(request_id)).await?;
        let total_tokens = if result.token_usage.is_finite() { result.token_usage } else { 0.0 };
        let prompt_tokens =
            if result.prompt_tokens.is_finite() { result.prompt_tokens } else { formatted.iter().map(|m| estimate_tokens(&m.content)).sum() };
        let completion_tokens = if result.completion_tokens.is_finite() { result.completion_tokens } else { (total_tokens - prompt_tokens).max(0.0) };
        update_user_token_usage(total_tokens, &user_api_key, TokenUsageOptions::default()).await?;

        let tool_calls = result.tool_calls.clone().filter(|t| !t.is_empty());
        let mut message = Map::new();
        message.insert("role".into(), json!("assistant"));
        message.insert("content".into(), json!(result.response));
        if let Some(t) = &tool_calls {
            message.insert("tool_calls".into(), json!(t));
        }
        let finish_reason = result
            .finish_reason
            .clone()
            .filter(|f| !f.is_empty())
            .unwrap_or_else(|| if tool_calls.is_some() { "tool_calls".into() } else { "stop".into() });
        Ok(json!({
            "id": format!("or-{}", uuid::Uuid::new_v4()),
            "object": "chat.completion",
            "created": now_ms() / 1000,
            "model": original_model_id,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": json_num(prompt_tokens),
                "completion_tokens": json_num(completion_tokens),
                "total_tokens": json_num(total_tokens),
            },
            "_latency_ms": json_num(result.latency),
            "_provider_id": result.provider_id,
            "_base_model_used": base_model_id,
        }))
    }
    .await;
    match outcome {
        Ok(body) => res.json(body),
        Err(e) => send_failure(&res, &e.to_string(), false, Some(&original_model_id)),
    }
    Ok(())
}

/// The OpenRouter-compatible router (`openrouterRouter`): `POST /v6/chat/completions`,
/// mounted at `/v6`.
pub fn openrouter_router() -> Router {
    let mut r = Router::new();
    r.post("/v6/chat/completions", vec![auth_and_usage_middleware(), rate_limit_middleware(), handler(chat_completions_route)]);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_fetch_referer_accepts_only_http_urls() {
        assert_eq!(normalize_image_fetch_referer(Some("https://example.com")), Some("https://example.com/".into()));
        assert_eq!(normalize_image_fetch_referer(Some("ftp://example.com/x")), None);
        assert_eq!(normalize_image_fetch_referer(Some("not a url")), None);
        assert_eq!(normalize_image_fetch_referer(None), None);
    }

    #[test]
    fn shared_options_take_typed_fields() {
        let body = json!({"temperature": 0.5, "max_tokens": "10", "modalities": ["text", 1], "instructions": 3, "system": "s"});
        let m = shared_message_options(&body, None);
        assert_eq!(m.temperature, Some(0.5));
        assert_eq!(m.max_tokens, None);
        assert_eq!(m.modalities, Some(vec!["text".to_string()]));
        assert_eq!(m.instructions, None);
        assert_eq!(m.system, Some(json!("s")));
    }
}
