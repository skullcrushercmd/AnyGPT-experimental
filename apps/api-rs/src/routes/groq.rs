//! Port of `apps/api/routes/groq.ts`.
//!
//! Groq-compatible chat completions. The router defines `POST /v4/chat/completions`
//! and the server mounts it at `/v4`, so the served path is `/v4/v4/chat/completions`
//! (as in the TS). Bearer auth, per-key completion limits, tier model access, the
//! central message handler, and an OpenAI/Groq-shaped answer (`x_groq`, timings).
//!
//! Fixes:
//! - A body that `extractMessageFromRequestBody` rejects (`Request parse failed: ...`,
//!   e.g. no `messages` array or no `model`) is a 400 `invalid_request_error`
//!   (`code: 'invalid_request'`); the TS fell through to the 500 handler.
//! - A handler failure after every provider failed ("Failed to process request: ...") is
//!   always the 503 answer; the TS relayed a provider-side `Unauthorized` / rate-limit
//!   text from the last error as the client's own 401 / 429.

use std::sync::Arc;

use rand::Rng;
use serde_json::{json, Value};

use crate::modules::error_logger::{log_anyhow_error, log_error};
use crate::modules::middleware_factory::{extract_bearer_token, run_auth_middleware, run_rate_limit_middleware, AuthHandlers, RateLimitHandlers, ResponsePayload};
use crate::modules::plan_access::{build_model_access_error, is_model_allowed_for_tier};
use crate::modules::redaction::redact_token;
use crate::modules::request_queue::json_num;
use crate::modules::user_data::{extract_message_from_request_body, js_len, update_user_token_usage, TokenUsageOptions};
use crate::providers::handler::{handle_messages, HandleOptions};
use crate::providers::interfaces::{IMessage, MessageModel};
use crate::routes::anthropic::estimate_tokens;
use crate::support::compat::{handler, BodyError, Handler, HandlerResult, Request, Response, Router};
use crate::support::js::{js_number_to_string, now_iso, now_ms};

const MISSING_KEY_MESSAGE: &str = "Incorrect API key provided. You can find your API key at https://console.groq.com/keys.";

fn auth_handlers() -> AuthHandlers {
    AuthHandlers {
        extract_api_key: Arc::new(|req: &Request| extract_bearer_token(req.header("authorization"))),
        on_missing_api_key: Arc::new(|req| {
            Box::pin(async move {
                let timestamp = now_iso();
                log_error(&json!({"message": MISSING_KEY_MESSAGE, "type": "invalid_request_error", "code": "invalid_api_key"}), Some(&req));
                ResponsePayload::new(
                    401,
                    json!({"error": {"message": MISSING_KEY_MESSAGE, "type": "invalid_request_error", "param": null, "code": "invalid_api_key"}, "timestamp": timestamp}),
                )
            })
        }),
        on_invalid_api_key: Arc::new(|req, details| {
            Box::pin(async move {
                let timestamp = now_iso();
                let code = if details.status_code == 429 { "rate_limit_exceeded" } else { "invalid_api_key" };
                let client_message = details.error.clone().filter(|e| !e.is_empty()).unwrap_or_else(|| "Invalid API Key".into());
                log_error(
                    &json!({
                        "message": client_message,
                        "details": details.error,
                        "type": "invalid_request_error",
                        "code": code,
                        "apiKey": redact_token(Some(&details.api_key)),
                    }),
                    Some(&req),
                );
                ResponsePayload::new(
                    details.status_code,
                    json!({"error": {"message": client_message, "type": "invalid_request_error", "param": null, "code": code}, "timestamp": timestamp}),
                )
            })
        }),
        on_internal_error: Arc::new(|req, error| {
            Box::pin(async move {
                let timestamp = now_iso();
                log_anyhow_error(&error, Some(&req));
                tracing::error!("Groq Route - Error during auth/usage check: {error:#}");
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
                let err_msg = "Internal Error: API Key or Tier Limits missing after auth (Groq rateLimitMiddleware).";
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
                        "Rate limit exceeded for model. Limit: {} {}.",
                        js_number_to_string(details.limit),
                        details.window.as_str().to_uppercase()
                    ),
                    "type": "invalid_request_error",
                    "code": "rate_limit_exceeded",
                    "param": null,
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

/// `Math.random().toString(16).slice(2)` (13 hex digits).
fn random_hex() -> String {
    let mut rng = rand::rngs::OsRng;
    (0..13).map(|_| char::from_digit(rng.gen_range(0..16), 16).unwrap_or('0')).collect()
}

enum Failure {
    Syntax(String),
    Error(anyhow::Error),
}

fn send_failure(req: &Request, res: &Response, failure: Failure, model: &str) {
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
    tracing::error!("Groq Route - Chat Completions Error: {message}");
    let timestamp = now_iso();
    let final_handler_error = message.contains("Failed to process request");
    let (status, error_type, code, client_message): (u16, &str, &str, String) = if matches!(failure, Failure::Syntax(_)) {
        (400, "invalid_request_error", "invalid_json", "Invalid JSON payload.".into())
    } else if message.starts_with("Request parse failed:") {
        (400, "invalid_request_error", "invalid_request", message.clone())
    } else if !final_handler_error && (message.contains("Unauthorized") || message.contains("Invalid API Key")) {
        (401, "invalid_request_error", "invalid_api_key", message.clone())
    } else if !final_handler_error && (message.contains("limit reached") || message.contains("Rate limit exceeded")) {
        (429, "invalid_request_error", "rate_limit_exceeded", message.clone())
    } else if message.contains("No currently active provider supports model") || message.contains("No provider (active or disabled) supports model") {
        let model = if model.is_empty() { "unknown" } else { model };
        (404, "invalid_request_error", "model_not_found", format!("The model `{model}` does not exist or you do not have access to it."))
    } else if final_handler_error {
        (503, "api_error", "service_unavailable", "Service temporarily unavailable. Please try again later.".into())
    } else {
        (500, "api_error", "internal_server_error", String::new())
    };
    if res.completed() {
        return;
    }
    if status == 500 {
        res.status(500).json(json!({
            "error": "Internal Server Error",
            "reference": "An unexpected error occurred processing the Groq request.",
            "timestamp": timestamp,
        }));
    } else {
        res.status(status).json(json!({
            "error": {"message": client_message, "type": error_type, "param": null, "code": code},
            "timestamp": timestamp,
        }));
    }
}

async fn chat_completions_route(req: Request, res: Response) -> HandlerResult {
    let route_timestamp = now_iso();
    let (Some(user_api_key), Some(tier_limits)) = (req.api_key(), req.tier_limits()) else {
        let message = "Internal Server Error: Auth data missing after middleware.";
        log_error(&json!({"message": message, "type": "api_error", "code": "internal_server_error"}), Some(&req));
        if !res.completed() {
            res.status(500).json(json!({"error": "Internal Server Error", "reference": message, "timestamp": route_timestamp}));
        }
        return Ok(());
    };

    let request_body = match req.json().await {
        Ok(v) => v,
        Err(BodyError::Json(m)) => {
            send_failure(&req, &res, Failure::Syntax(m), "");
            return Ok(());
        }
        Err(e) => {
            send_failure(&req, &res, Failure::Error(anyhow::anyhow!(e.to_string())), "");
            return Ok(());
        }
    };
    let body_model = request_body.get("model").and_then(Value::as_str).unwrap_or("").to_string();
    let extracted = match extract_message_from_request_body(&request_body) {
        Ok(x) => x,
        Err(e) => {
            send_failure(&req, &res, Failure::Error(e), &body_model);
            return Ok(());
        }
    };
    if extracted.model.is_empty() {
        let err = json!({"message": "Missing 'model' field in request body.", "type": "invalid_request_error", "code": "missing_field"});
        log_error(&err, Some(&req));
        if !res.completed() {
            res.status(400).json(json!({"error": err, "timestamp": now_iso()}));
        }
        return Ok(());
    }
    let model_id = extracted.model.clone();
    if !is_model_allowed_for_tier(&model_id, Some(&tier_limits)) {
        let err = build_model_access_error(&model_id, Some(&tier_limits));
        let status = err.get("statusCode").and_then(Value::as_u64).unwrap_or(403) as u16;
        if !res.completed() {
            res.status(status).json(json!({"error": err, "timestamp": now_iso()}));
        }
        return Ok(());
    }

    let formatted: Vec<IMessage> = extracted
        .messages
        .iter()
        .map(|m| IMessage { role: Some(m.role.clone()), content: m.content.clone(), model: MessageModel { id: model_id.clone() }, ..Default::default() })
        .collect();

    let outcome: anyhow::Result<Value> = async {
        let result = handle_messages(&formatted, &model_id, &user_api_key, HandleOptions::with_request_id(req.request_id.clone())).await?;
        let total_tokens = if result.token_usage.is_finite() { result.token_usage } else { 0.0 };
        let prompt_tokens =
            if result.prompt_tokens.is_finite() { result.prompt_tokens } else { formatted.iter().map(|m| estimate_tokens(&m.content)).sum() };
        let completion_tokens =
            if result.completion_tokens.is_finite() { result.completion_tokens } else { (js_len(&result.response) as f64 / 4.0).ceil() };
        update_user_token_usage(total_tokens, &user_api_key, TokenUsageOptions::default()).await?;
        let seconds = result.latency / 1000.0;
        Ok(json!({
            "id": format!("chatcmpl-{}{}", now_ms(), random_hex()),
            "object": "chat.completion",
            "created": now_ms() / 1000,
            "model": model_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": result.response}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": json_num(prompt_tokens),
                "completion_tokens": json_num(completion_tokens),
                "total_tokens": json_num(total_tokens),
                "prompt_time": 0,
                "completion_time": json_num(seconds),
                "total_time": json_num(seconds),
            },
            "system_fingerprint": null,
            "x_groq": {"id": format!("req_{}{}", now_ms(), random_hex())},
        }))
    }
    .await;
    match outcome {
        Ok(body) => res.json(body),
        Err(e) => send_failure(&req, &res, Failure::Error(e), &model_id),
    }
    Ok(())
}

/// The Groq-compatible router (`groqRouter`): `POST /v4/chat/completions`, mounted at
/// `/v4`.
pub fn groq_router() -> Router {
    let mut r = Router::new();
    r.post("/v4/chat/completions", vec![auth_and_usage_middleware(), rate_limit_middleware(), handler(chat_completions_route)]);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_hex_is_13_hex_digits() {
        let h = random_hex();
        assert_eq!(h.len(), 13);
        assert!(h.chars().all(|c| c.is_ascii_hexdigit()));
    }
}
