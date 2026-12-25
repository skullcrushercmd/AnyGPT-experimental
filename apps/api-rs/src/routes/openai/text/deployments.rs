//! Port of `apps/api/routes/openai.ts` lines 5823–6056:
//! `POST /deployments/:deploymentId/chat/completions` (Azure OpenAI-style alias).
//!
//! Fixes:
//! - `Request parse failed: ...` validation errors answer 400 instead of 500.
//! - The route-level auth middleware is not run a second time (the router-level one
//!   already ran).

use serde_json::{json, Map, Value};

use crate::modules::error_logger::log_error;
use crate::modules::openai_route_support::create_rate_limit_middleware;
use crate::modules::openai_route_utils::filter_valid_chat_messages;
use crate::modules::request_intake::{get_backpressure_retry_after_seconds, read_json_request_body, RequestBodyOptions};
use crate::modules::user_data::{extract_message_from_request_body, update_user_token_usage, TokenUsageOptions};
use crate::providers::handler::handle_messages;
use crate::routes::openai::support::{
    build_handler_request_options, error_json, error_meta, meta_is_syntax_error, meta_message, meta_str, num, random_base36, send_json, typed_error_json,
    AZURE_CHAT_COMPLETIONS_INTAKE_LABEL,
};
use crate::routes::openai::text::chat::chat_message_to_imessage;
use crate::support::compat::{self, Request, Response, Router};
use crate::support::js::{now_iso, now_ms};

pub(super) fn register(router: &mut Router) {
    // The router-level authAndUsageMiddleware already runs first.
    router.post(
        "/deployments/:deploymentId/chat/completions",
        vec![create_rate_limit_middleware(), compat::handler(|req, res| async move { handle(req, res).await })],
    );
}

async fn handle(req: Request, res: Response) -> anyhow::Result<()> {
    let auth = req.auth();
    let deployment_id = req.param("deploymentId").unwrap_or("").to_string();
    if auth.api_key.is_none() || auth.tier_limits.is_none() || deployment_id.is_empty() {
        log_error(&json!({ "message": "Authentication or configuration failed (Azure route) after middleware" }), Some(&req));
        if !res.completed() {
            res.status(401).json(error_json("Authentication or configuration failed (Azure route)."));
        }
        return Ok(());
    }
    if req.query_str("api-version").filter(|v| !v.is_empty()).is_none() {
        log_error(&json!({ "message": "Bad Request: Missing or invalid api-version query parameter (Azure route)" }), Some(&req));
        if !res.completed() {
            res.status(400).json(error_json("Bad Request: Missing or invalid 'api-version' query parameter."));
        }
        return Ok(());
    }
    let user_api_key = auth.api_key.clone().unwrap_or_default();

    let result: anyhow::Result<()> = async {
        let mut options = RequestBodyOptions::new(AZURE_CHAT_COMPLETIONS_INTAKE_LABEL);
        let mut extra = Map::new();
        extra.insert("route".into(), json!("/v1/deployments/:deploymentId/chat/completions"));
        options.extra = Some(extra);
        let request_body = read_json_request_body(&req, options).await?;
        let extracted = extract_message_from_request_body(&request_body)?;
        let raw = serde_json::to_value(&extracted.messages)?;
        let raw_messages = filter_valid_chat_messages(Some(&raw));
        if raw_messages.is_empty() {
            res.status(400).json(typed_error_json(
                "Bad Request: messages must include at least one message with a role.",
                "invalid_request_error",
                Some("messages"),
                Some("invalid_messages"),
            ));
            return Ok(());
        }
        let formatted: Vec<_> = raw_messages
            .iter()
            .map(|m| {
                let mut msg = chat_message_to_imessage(m);
                msg.model.id = deployment_id.clone();
                msg
            })
            .collect();
        let result = handle_messages(&formatted, &deployment_id, &user_api_key, build_handler_request_options(&req, false)).await?;
        update_user_token_usage(result.token_usage, &user_api_key, TokenUsageOptions::default()).await?;
        let body = json!({
            "id": format!("chatcmpl-{}-{}", now_ms(), random_base36(11)),
            "object": "chat.completion",
            "created": now_ms().div_euclid(1000),
            "model": deployment_id,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": result.response },
                "logprobs": null,
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": num(result.prompt_tokens),
                "completion_tokens": num(result.completion_tokens),
                "total_tokens": num(result.token_usage)
            }
        });
        send_json(&res, &body);
        Ok(())
    }
    .await;

    if let Err(error) = result {
        let meta = error_meta(&error);
        log_error(&meta, Some(&req));
        let message = meta_message(&meta);
        tracing::error!("Azure Chat completions error: {message} {error:?}");
        let timestamp = now_iso();
        let mut status: u16 = 500;
        let mut client_message = "Internal Server Error".to_string();
        let client_reference = "An unexpected error occurred while processing your Azure chat request.";
        let explicit = meta.get("statusCode").and_then(Value::as_f64).filter(|s| *s != 0.0);
        let backpressure = get_backpressure_retry_after_seconds(&error);
        let code = meta_str(&meta, "code");
        if code.as_deref() == Some("MEMORY_PRESSURE") {
            status = 503;
            client_message = "Service temporarily unavailable: server is under memory pressure. Retry in a few seconds.".into();
        } else if matches!(code.as_deref(), Some("QUEUE_OVERLOADED") | Some("QUEUE_WAIT_TIMEOUT")) {
            status = 503;
            client_message = "Service temporarily unavailable: request queue is busy. Retry in a few seconds.".into();
        } else if let Some(s) = explicit.filter(|s| *s >= 400.0 && *s < 600.0) {
            status = s as u16;
            if !message.is_empty() {
                client_message = message.clone();
            }
        } else if message.starts_with("Invalid request") || message.starts_with("Failed to parse") || message.starts_with("Request parse failed") {
            status = 400;
            client_message = format!("Bad Request: {message}");
        } else if meta_is_syntax_error(&meta) {
            status = 400;
            client_message = "Invalid JSON".into();
        } else if message.contains("Unauthorized") || message.contains("limit reached") {
            status = if message.contains("limit reached") { 429 } else { 401 };
            client_message = message.clone();
        } else if message.contains("No suitable providers") || message.contains("supports model") || message.contains("No provider") {
            status = 404;
            client_message = format!("Deployment not found or model unsupported: {deployment_id}");
        } else if message.contains("Provider") && message.contains("failed") {
            status = 502;
            client_message = message.clone();
        } else if message.contains("Failed to process request") {
            status = 503;
            client_message = "Service temporarily unavailable after multiple provider attempts.".into();
        }
        if !res.completed() {
            let backpressure = if status == 503 { backpressure } else { None };
            if let Some(s) = backpressure {
                res.set_header("Retry-After", &s.to_string());
            }
            if status == 500 {
                res.status(status).json(json!({ "error": client_message, "reference": client_reference, "timestamp": timestamp }));
            } else {
                let mut payload = Map::new();
                payload.insert("error".into(), json!(client_message));
                payload.insert("timestamp".into(), json!(timestamp));
                if let Some(s) = backpressure {
                    payload.insert("retry_after_seconds".into(), json!(s));
                }
                res.status(status).json(Value::Object(payload));
            }
        }
    }
    Ok(())
}
