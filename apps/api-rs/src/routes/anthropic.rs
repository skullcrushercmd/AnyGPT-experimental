//! Port of `apps/api/routes/anthropic.ts`.
//!
//! Anthropic-compatible Messages endpoint. The router defines `POST /v3/messages` and
//! the server mounts it at `/v3`, so the served path is `/v3/v3/messages` (as in the
//! TS). Auth reads `x-api-key`; per-key completion limits; tier model access; the
//! request goes through the central message handler and the answer is shaped like an
//! Anthropic `message`.
//!
//! Fixes:
//! - A handler failure after every provider failed ("Failed to process request: ...
//!   Last error: ...") is always the 503 overload answer. The TS tested for
//!   `Unauthorized` / `Rate limit exceeded` first, so a provider-side 401/429 in the last
//!   error was relayed to the client verbatim (provider error text) as if the client's
//!   own key were bad or rate limited.
//! - A `messages[0]` that is not an object is a 400 (`First message must have role
//!   'user'.`) instead of a TypeError 500.

use std::sync::Arc;

use serde_json::{json, Value};

use crate::modules::error_logger::{log_anyhow_error, log_error};
use crate::modules::middleware_factory::{normalize_api_key, run_auth_middleware, run_rate_limit_middleware, AuthHandlers, RateLimitHandlers, ResponsePayload};
use crate::modules::openai_route_utils::random_base36;
use crate::modules::plan_access::{build_model_access_error, is_model_allowed_for_tier};
use crate::modules::redaction::redact_token;
use crate::modules::request_queue::json_num;
use crate::modules::token_estimation::js_json_stringify;
use crate::modules::user_data::{js_len, update_user_token_usage, TokenUsageOptions};
use crate::providers::handler::{handle_messages, HandleOptions};
use crate::providers::interfaces::{IMessage, MessageModel};
use crate::support::compat::{handler, BodyError, Handler, HandlerResult, Request, Response, Router};
use crate::support::js::{js_number_to_string, now_iso, now_ms};

fn auth_handlers() -> AuthHandlers {
    AuthHandlers {
        extract_api_key: Arc::new(|req: &Request| normalize_api_key(req.header("x-api-key"))),
        on_missing_api_key: Arc::new(|req| {
            Box::pin(async move {
                let timestamp = now_iso();
                let message = "Missing API key (x-api-key header required).";
                log_error(&json!({"message": message}), Some(&req));
                ResponsePayload::new(401, json!({"type": "error", "error": {"type": "authentication_error", "message": message}, "timestamp": timestamp}))
            })
        }),
        on_invalid_api_key: Arc::new(|req, details| {
            Box::pin(async move {
                let timestamp = now_iso();
                let (error_type, client_message) =
                    if details.status_code == 429 { ("rate_limit_error", "Rate limit reached") } else { ("authentication_error", "Invalid API Key") };
                let log_msg = format!("{client_message}. {}", details.error.clone().unwrap_or_default()).trim().to_string();
                log_error(&json!({"message": log_msg, "details": details.error, "apiKey": redact_token(Some(&details.api_key))}), Some(&req));
                ResponsePayload::new(
                    details.status_code,
                    json!({"type": "error", "error": {"type": error_type, "message": log_msg}, "timestamp": timestamp}),
                )
            })
        }),
        on_internal_error: Arc::new(|req, error| {
            Box::pin(async move {
                let timestamp = now_iso();
                log_anyhow_error(&error, Some(&req));
                tracing::error!("Anthropic Route - Error during auth/usage check: {error:#}");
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
                let err_msg = "Internal Error: API Key or Tier Limits missing after auth (Anthropic rateLimitMiddleware).";
                log_error(&json!({"message": err_msg, "requestPath": req.path}), Some(&req));
                tracing::error!("{err_msg}");
                ResponsePayload::new(500, json!({"error": "Internal Server Error", "reference": "Configuration error for rate limiting.", "timestamp": timestamp}))
            })
        }),
        on_denied: Arc::new(|req, details| {
            Box::pin(async move {
                let timestamp = now_iso();
                let err = json!({
                    "message": format!("Rate limit exceeded: Max {} {}.", js_number_to_string(details.limit), details.window.as_str().to_uppercase()),
                    "type": "rate_limit_error",
                });
                log_error(&err, Some(&req));
                ResponsePayload::new(429, json!({"type": "error", "error": err, "timestamp": timestamp}))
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

/// `Math.ceil(content.length / 4)` for strings, else of `JSON.stringify(content ?? '')`.
pub(crate) fn estimate_tokens(content: &Value) -> f64 {
    let len = match content {
        Value::String(s) => js_len(s),
        Value::Null => 2,
        other => js_len(&js_json_stringify(other)),
    };
    (len as f64 / 4.0).ceil()
}

fn invalid_request(res: &Response, req: &Request, message: &str, timestamp: &str) {
    let err = json!({"message": message, "type": "invalid_request_error"});
    log_error(&err, Some(req));
    if !res.completed() {
        res.status(400).json(json!({"type": "error", "error": err, "timestamp": timestamp}));
    }
}

/// What went wrong in the route body (`catch (error)` in the TS).
enum Failure {
    /// `error instanceof SyntaxError` (the body is not JSON).
    Syntax(String),
    Error(anyhow::Error),
}

fn send_failure(req: &Request, res: &Response, failure: Failure, model: Option<&str>) {
    let message = match &failure {
        Failure::Syntax(m) => {
            log_error(&json!({"name": "SyntaxError", "message": m}), Some(req));
            m.clone()
        }
        Failure::Error(e) => {
            log_anyhow_error(e, Some(req));
            e.to_string()
        }
    };
    tracing::error!("Anthropic Route - /v3/messages error: {message}");
    let timestamp = now_iso();
    let final_handler_error = message.contains("Failed to process request");
    let (status, error_type, client_message): (u16, &str, String) = if matches!(failure, Failure::Syntax(_)) {
        (400, "invalid_request_error", "Invalid JSON payload.".into())
    } else if !final_handler_error && (message.contains("Unauthorized") || message.contains("Invalid API Key")) {
        (401, "authentication_error", message.clone())
    } else if !final_handler_error && (message.contains("limit reached") || message.contains("Rate limit exceeded")) {
        (429, "rate_limit_error", message.clone())
    } else if message.contains("No currently active provider supports model") || message.contains("No provider (active or disabled) supports model") {
        (404, "not_found_error", format!("The requested model '{}' does not exist or you do not have access to it.", model.unwrap_or("unknown")))
    } else if final_handler_error {
        (503, "api_error", "The service is temporarily overloaded. Please try again later.".into())
    } else {
        (500, "api_error", String::new())
    };
    if res.completed() {
        return;
    }
    if status == 500 {
        res.status(500).json(json!({
            "error": "Internal Server Error",
            "reference": "An unexpected error occurred processing the Anthropic request.",
            "timestamp": timestamp,
        }));
    } else {
        res.status(status).json(json!({"type": "error", "error": {"type": error_type, "message": client_message}, "timestamp": timestamp}));
    }
}

async fn messages_route(req: Request, res: Response) -> HandlerResult {
    let timestamp = now_iso();
    let (Some(user_api_key), Some(tier_limits)) = (req.api_key(), req.tier_limits()) else {
        let message = "Internal Server Error: Auth data missing after middleware.";
        log_error(&json!({"message": message, "type": "api_error"}), Some(&req));
        if !res.completed() {
            res.status(500).json(json!({"error": "Internal Server Error", "reference": message, "timestamp": timestamp}));
        }
        return Ok(());
    };

    let body = match req.json().await {
        Ok(v) => v,
        Err(BodyError::Json(m)) => {
            send_failure(&req, &res, Failure::Syntax(m), None);
            return Ok(());
        }
        Err(e) => {
            send_failure(&req, &res, Failure::Error(anyhow::anyhow!(e.to_string())), None);
            return Ok(());
        }
    };
    let model_id = match body.get("model") {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        _ => {
            invalid_request(&res, &req, "Missing or invalid model parameter.", &timestamp);
            return Ok(());
        }
    };
    let messages = match body.get("messages") {
        Some(Value::Array(m)) if !m.is_empty() => m.clone(),
        _ => {
            invalid_request(&res, &req, "Missing or invalid messages array.", &timestamp);
            return Ok(());
        }
    };
    if messages[0].get("role").and_then(Value::as_str) != Some("user") {
        invalid_request(&res, &req, "First message must have role 'user'.", &timestamp);
        return Ok(());
    }
    if !is_model_allowed_for_tier(&model_id, Some(&tier_limits)) {
        let err = build_model_access_error(&model_id, Some(&tier_limits));
        let status = err.get("statusCode").and_then(Value::as_u64).unwrap_or(403) as u16;
        if !res.completed() {
            res.status(status).json(json!({"type": "error", "error": err, "timestamp": timestamp}));
        }
        return Ok(());
    }

    let formatted: Vec<IMessage> = messages
        .iter()
        .map(|msg| IMessage {
            role: msg.get("role").and_then(Value::as_str).map(str::to_string),
            content: msg.get("content").cloned().unwrap_or(Value::Null),
            model: MessageModel { id: model_id.clone() },
            ..Default::default()
        })
        .collect();

    let outcome: anyhow::Result<Value> = async {
        let result = handle_messages(&formatted, &model_id, &user_api_key, HandleOptions::with_request_id(req.request_id.clone())).await?;
        let total_tokens = if result.token_usage.is_finite() { result.token_usage } else { 0.0 };
        let input_tokens =
            if result.prompt_tokens.is_finite() { result.prompt_tokens } else { formatted.iter().map(|m| estimate_tokens(&m.content)).sum() };
        let output_tokens = if result.completion_tokens.is_finite() { result.completion_tokens } else { (total_tokens - input_tokens).max(0.0) };
        update_user_token_usage(total_tokens, &user_api_key, TokenUsageOptions::default()).await?;
        Ok(json!({
            "id": format!("msg_{}{}", now_ms(), random_base36(8)),
            "type": "message",
            "role": "assistant",
            "model": model_id,
            "content": [{"type": "text", "text": result.response}],
            "stop_reason": "end_turn",
            "stop_sequence": null,
            "usage": {"input_tokens": json_num(input_tokens), "output_tokens": json_num(output_tokens)},
        }))
    }
    .await;
    match outcome {
        Ok(body) => res.json(body),
        Err(e) => send_failure(&req, &res, Failure::Error(e), Some(&model_id)),
    }
    Ok(())
}

/// The Anthropic-compatible router (`anthropicRouter`): `POST /v3/messages`, mounted at
/// `/v3`.
pub fn anthropic_router() -> Router {
    let mut r = Router::new();
    r.post("/v3/messages", vec![auth_and_usage_middleware(), rate_limit_middleware(), handler(messages_route)]);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_estimates_follow_the_ts_formula() {
        assert_eq!(estimate_tokens(&json!("abcde")), 2.0);
        assert_eq!(estimate_tokens(&Value::Null), 1.0);
        assert_eq!(estimate_tokens(&json!([{"type": "text", "text": "hi"}])), 8.0);
    }
}
