//! Port of `apps/api/routes/ollama.ts`.
//!
//! Ollama-compatible chat. The router defines `POST /v5/api/chat` and the server mounts
//! it at `/v5`, so the served path is `/v5/v5/api/chat` (as in the TS). Bearer auth,
//! per-key completion limits, tier model access, the central message handler, and an
//! Ollama `/api/chat`-shaped (non-streaming) answer with plain `{ error }` bodies.
//!
//! Fixes:
//! - A handler failure after every provider failed ("Failed to process request: ...") is
//!   always the 503 answer; the TS relayed a provider-side `Unauthorized` / rate-limit
//!   text from the last error as the client's own 401 / 429.

use std::sync::Arc;

use serde_json::{json, Value};

use crate::modules::middleware_factory::{extract_bearer_token, run_auth_middleware, run_rate_limit_middleware, AuthHandlers, RateLimitHandlers, ResponsePayload};
use crate::modules::plan_access::{build_model_access_error, is_model_allowed_for_tier};
use crate::modules::request_queue::json_num;
use crate::modules::user_data::{update_user_token_usage, TokenUsageOptions};
use crate::providers::handler::{handle_messages, HandleOptions};
use crate::providers::interfaces::{IMessage, MessageModel};
use crate::routes::anthropic::estimate_tokens;
use crate::support::compat::{handler, BodyError, Handler, HandlerResult, Request, Response, Router};
use crate::support::js::{js_number_to_string, now_iso};

fn auth_handlers() -> AuthHandlers {
    AuthHandlers {
        extract_api_key: Arc::new(|req: &Request| extract_bearer_token(req.header("authorization"))),
        on_missing_api_key: Arc::new(|_req| Box::pin(async { ResponsePayload::new(401, json!({"error": "Unauthorized: Missing or invalid Bearer token."})) })),
        on_invalid_api_key: Arc::new(|_req, details| {
            Box::pin(async move {
                let error = details.error.clone().filter(|e| !e.is_empty()).unwrap_or_else(|| "Invalid API Key".into());
                ResponsePayload::new(details.status_code, json!({"error": format!("Unauthorized: {error}")}))
            })
        }),
        on_internal_error: Arc::new(|_req, error| {
            Box::pin(async move {
                tracing::error!("Ollama Route - Error during auth/usage check: {error:#}");
                ResponsePayload::new(500, json!({"error": "Internal server error during validation."}))
            })
        }),
    }
}

fn rate_limit_handlers() -> RateLimitHandlers {
    RateLimitHandlers {
        on_missing_context: Arc::new(|_req| {
            Box::pin(async {
                tracing::error!("Ollama Route - Internal Error: API Key or Tier Limits missing.");
                ResponsePayload::new(500, json!({"error": "Internal server error affecting rate limits."}))
            })
        }),
        on_denied: Arc::new(|_req, details| {
            Box::pin(async move {
                let window_label = match details.window.as_str() {
                    "rps" => "requests per second",
                    "rpm" => "requests per minute",
                    _ => "requests per day",
                };
                ResponsePayload::new(
                    429,
                    json!({"error": format!("Rate limit exceeded: You are limited to {} {window_label}.", js_number_to_string(details.limit))}),
                )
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

fn send_error(res: &Response, status: u16, message: impl Into<String>) {
    if !res.completed() {
        res.status(status).json(json!({"error": message.into()}));
    }
}

fn send_failure(res: &Response, message: &str, syntax: bool, model: Option<&str>) {
    tracing::error!("Ollama Route - /api/chat error: {message}");
    let final_handler_error = message.contains("Failed to process request");
    if syntax {
        send_error(res, 400, "Invalid JSON payload.");
    } else if !final_handler_error && (message.contains("Unauthorized") || message.contains("Invalid API Key")) {
        send_error(res, 401, message);
    } else if !final_handler_error && (message.contains("limit reached") || message.contains("Rate limit exceeded")) {
        send_error(res, 429, message);
    } else if message.contains("No currently active provider supports model") || message.contains("No provider (active or disabled) supports model") {
        send_error(res, 404, format!("Model '{}' not found.", model.unwrap_or("unknown")));
    } else if final_handler_error {
        send_error(res, 503, "Service temporarily unavailable. Please try again later.");
    } else {
        send_error(res, 500, "Internal server error.");
    }
}

async fn chat_route(req: Request, res: Response) -> HandlerResult {
    let (Some(user_api_key), Some(tier_limits)) = (req.api_key(), req.tier_limits()) else {
        send_error(&res, 500, "Internal Server Error: Auth data missing.");
        return Ok(());
    };
    let body = match req.json().await {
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
    let model_id = match body.get("model") {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        _ => {
            send_error(&res, 400, "Missing or invalid 'model' field.");
            return Ok(());
        }
    };
    let messages = match body.get("messages") {
        Some(Value::Array(m)) if !m.is_empty() => m.clone(),
        _ => {
            send_error(&res, 400, "Missing or invalid 'messages' array.");
            return Ok(());
        }
    };
    if !is_model_allowed_for_tier(&model_id, Some(&tier_limits)) {
        let err = build_model_access_error(&model_id, Some(&tier_limits));
        let status = err.get("statusCode").and_then(Value::as_u64).unwrap_or(403) as u16;
        if !res.completed() {
            res.status(status).json(json!({"error": err}));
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
        let prompt_tokens =
            if result.prompt_tokens.is_finite() { result.prompt_tokens } else { formatted.iter().map(|m| estimate_tokens(&m.content)).sum() };
        let completion_tokens = if result.completion_tokens.is_finite() { result.completion_tokens } else { (total_tokens - prompt_tokens).max(0.0) };
        update_user_token_usage(total_tokens, &user_api_key, TokenUsageOptions::default()).await?;
        let nanos = result.latency * 1_000_000.0;
        Ok(json!({
            "model": model_id,
            "created_at": now_iso(),
            "message": {"role": "assistant", "content": result.response},
            "done": true,
            "total_duration": json_num(nanos),
            "load_duration": 0,
            "prompt_eval_count": json_num(prompt_tokens),
            "prompt_eval_duration": 0,
            "eval_count": json_num(completion_tokens),
            "eval_duration": json_num(nanos),
        }))
    }
    .await;
    match outcome {
        Ok(body) => res.json(body),
        Err(e) => send_failure(&res, &e.to_string(), false, Some(&model_id)),
    }
    Ok(())
}

/// The Ollama-compatible router (`ollamaRouter`): `POST /v5/api/chat`, mounted at `/v5`.
pub fn ollama_router() -> Router {
    let mut r = Router::new();
    r.post("/v5/api/chat", vec![auth_and_usage_middleware(), rate_limit_middleware(), handler(chat_route)]);
    r
}
