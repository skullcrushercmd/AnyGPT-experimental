//! The catch blocks of `POST /chat/completions` and `POST /responses` in
//! `apps/api/routes/openai.ts` (they differ in a few branches, selected by
//! [`CompletionRoute`]).
//!
//! Fixes:
//! - `Request parse failed: ...` (message validation in `extractMessageFromRequestBody`)
//!   maps to 400 `Bad Request: ...` instead of 500.

use serde_json::{json, Map, Value};

use crate::modules::error_classification::is_rate_limit_or_quota_error;
use crate::modules::error_logger::log_error;
use crate::modules::openai_route_support::{format_rate_limit_message, is_gemini_free_tier_zero_quota};
use crate::modules::request_intake::get_backpressure_retry_after_seconds;
use crate::modules::request_queue::request_queue;
use crate::routes::openai::support::{
    attach_queue_overload_metadata, error_meta, meta_is_syntax_error, meta_message, meta_str, num, resolve_retry_after_seconds,
    write_streaming_error_and_close, StreamingErrorOptions,
};
use crate::support::compat::{Request, Response};
use crate::support::js::{js_string, now_iso, truthy};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompletionRoute {
    Chat,
    Responses,
}

/// Status and client message for an error (the TS if/else chain).
pub(crate) fn map_completion_error(meta: &Value, route: CompletionRoute) -> (u16, String) {
    let error_text = meta_message(meta);
    let lower = error_text.to_lowercase();
    let code = meta_str(meta, "code");
    let retry_after = resolve_retry_after_seconds(&error_text, meta);
    let rate_limit_message = format_rate_limit_message(retry_after);
    let explicit = meta.get("statusCode").and_then(Value::as_f64);
    let chat = route == CompletionRoute::Chat;

    if code.as_deref() == Some("MEMORY_PRESSURE") {
        return (503, "Service temporarily unavailable: server is under memory pressure. Retry in a few seconds.".into());
    }
    if matches!(code.as_deref(), Some("QUEUE_OVERLOADED") | Some("QUEUE_WAIT_TIMEOUT")) {
        return (503, "Service temporarily unavailable: request queue is busy. Retry in a few seconds.".into());
    }
    if let Some(s) = explicit.filter(|s| *s >= 400.0 && *s < 600.0) {
        let m = if error_text.is_empty() { "Internal Server Error".to_string() } else { error_text.clone() };
        return (s as u16, m);
    }
    if is_gemini_free_tier_zero_quota(&error_text) {
        let m = match meta.get("modelId").filter(|m| truthy(Some(m))) {
            Some(m) => format!("Model {} is not available for Gemini free-tier keys. Use a different model or a paid Gemini key.", js_string(m)),
            None => "This model is not available for Gemini free-tier keys. Use a different model or a paid Gemini key.".into(),
        };
        return (403, m);
    }
    if truthy(meta.get("allSkippedByRateLimit")) {
        return (429, rate_limit_message);
    }
    if code.as_deref() == Some("INPUT_TOKENS_EXCEEDED") && truthy(meta.get("hasImageInput")) {
        return (400, "Bad Request: image input too large for the model limit. Reduce image size or use a smaller image URL.".into());
    }
    // Fix: request validation failures (`Request parse failed: ...`) are client errors;
    // the TS fell through to 500.
    if error_text.starts_with("Invalid request")
        || error_text.starts_with("Failed to parse")
        || error_text.starts_with("Request parse failed")
        || (!chat && error_text.contains("input is required"))
    {
        return (400, format!("Bad Request: {error_text}"));
    }
    if meta_is_syntax_error(meta) {
        return (400, "Invalid JSON".into());
    }
    if is_rate_limit_or_quota_error(&json!(error_text)) {
        return (429, rate_limit_message);
    }
    if error_text.contains("Unauthorized") || error_text.contains("limit reached") {
        let limit = error_text.contains("limit reached");
        return (if limit { 429 } else { 401 }, if limit { rate_limit_message } else { error_text });
    }
    if lower.contains("requires more credits") || lower.contains("insufficient credits") || lower.contains("can only afford") || error_text.contains("status 402") {
        return (402, "Payment Required: insufficient credits for the requested max_tokens. Reduce max_tokens or add credits to the provider key.".into());
    }
    if code.as_deref() == Some("model_not_allowed") || lower.contains("not available on your current plan") {
        let m = if error_text.is_empty() { "Forbidden: the requested model is not available on your current plan.".to_string() } else { error_text };
        return (403, m);
    }
    if chat && (lower.contains("model not found") || lower.contains("model_not_found")) {
        return (404, "Not Found: model does not exist or you do not have access to it.".into());
    }
    if lower.contains("image exceeds") {
        return (400, "Bad Request: image exceeds the provider size limit. Please resize or compress the image before sending.".into());
    }
    if lower.contains("input token count exceeds") || lower.contains("maximum number of tokens allowed") {
        return (400, "Bad Request: input token count exceeds the model limit. Reduce the prompt size or truncate history.".into());
    }
    if error_text.contains("fetching image from URL") || error_text.contains("image_url") || lower.contains("cannot fetch content from the provided url") {
        return (
            400,
            "Bad Request: image_url could not be fetched by the provider. Use a public, non-expiring URL or pass the image as base64 data.".into(),
        );
    }
    if chat {
        if error_text.contains("No suitable providers") {
            return (503, error_text);
        }
        if error_text.contains("Provider") && error_text.contains("failed") {
            return (502, error_text);
        }
    } else if error_text.contains("No suitable providers") || error_text.contains("supports model") || error_text.contains("No provider") {
        return (404, error_text);
    }
    (500, "Internal Server Error".into())
}

/// Log the error and answer it: an SSE `error` event when the stream already started,
/// else JSON with `Retry-After` for 429/503.
pub(crate) async fn send_completion_error(req: &Request, res: &Response, error: anyhow::Error, route: CompletionRoute) {
    let mut meta = error_meta(&error);
    let (route_path, lane, label, reference) = match route {
        CompletionRoute::Chat => (
            "/v1/chat/completions",
            "chat-completions",
            "Chat completions error",
            "An unexpected error occurred while processing your chat request.",
        ),
        CompletionRoute::Responses => {
            ("/v1/responses", "responses", "Responses API error", "An unexpected error occurred while processing your responses request.")
        }
    };
    attach_queue_overload_metadata(&mut meta, request_queue(), &[("route", route_path), ("lane", lane)]);
    log_error(&meta, Some(req));
    let error_text = meta_message(&meta);
    tracing::error!("{label}: {error_text} {error:?}");
    let timestamp = now_iso();
    let retry_after = resolve_retry_after_seconds(&error_text, &meta);
    let backpressure = get_backpressure_retry_after_seconds(&error);
    let (status, client_message) = map_completion_error(&meta, route);
    let code = meta_str(&meta, "code");

    if res.started() && !res.completed() && res.get_header("Content-Type").as_deref() == Some("text/event-stream") {
        write_streaming_error_and_close(
            res,
            StreamingErrorOptions {
                message: client_message,
                status_code: Some(status),
                code,
                reference: if status == 500 { Some(reference.into()) } else { None },
                timestamp: Some(timestamp),
            },
        )
        .await;
        return;
    }
    if res.completed() {
        return;
    }
    let retry_after = retry_after.filter(|_| status == 429);
    let backpressure = backpressure.filter(|_| status == 503);
    if let Some(s) = retry_after {
        res.set_header("Retry-After", &crate::support::js::js_number_to_string(s));
    }
    if let Some(s) = backpressure {
        res.set_header("Retry-After", &s.to_string());
    }
    if status == 500 {
        res.status(status).json(json!({ "error": client_message, "reference": reference, "timestamp": timestamp }));
    } else {
        let mut payload = Map::new();
        payload.insert("error".into(), json!(client_message));
        payload.insert("timestamp".into(), json!(timestamp));
        if let Some(s) = retry_after {
            payload.insert("retry_after_seconds".into(), num(s));
        }
        if let Some(s) = backpressure {
            payload.insert("retry_after_seconds".into(), json!(s));
        }
        res.status(status).json(Value::Object(payload));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(msg: &str) -> Value {
        json!({ "name": "Error", "message": msg })
    }

    #[test]
    fn mapping() {
        assert_eq!(map_completion_error(&json!({"message": "x", "code": "QUEUE_OVERLOADED", "statusCode": 503}), CompletionRoute::Chat).0, 503);
        assert_eq!(map_completion_error(&json!({"message": "nope", "statusCode": 404}), CompletionRoute::Chat), (404, "nope".into()));
        assert_eq!(map_completion_error(&m("input is required for the responses API."), CompletionRoute::Responses).0, 400);
        assert_eq!(map_completion_error(&m("input is required for the responses API."), CompletionRoute::Chat).0, 500);
        assert_eq!(map_completion_error(&m("No suitable providers"), CompletionRoute::Chat).0, 503);
        assert_eq!(map_completion_error(&m("No suitable providers"), CompletionRoute::Responses).0, 404);
        assert_eq!(map_completion_error(&m("Provider x failed"), CompletionRoute::Chat).0, 502);
        assert_eq!(map_completion_error(&json!({"name": "SyntaxError", "message": "bad"}), CompletionRoute::Chat), (400, "Invalid JSON".into()));
        assert_eq!(map_completion_error(&m("Model not found"), CompletionRoute::Chat).0, 404);
        assert_eq!(map_completion_error(&m("Model not found"), CompletionRoute::Responses).0, 500);
        assert_eq!(map_completion_error(&json!({"message": "x", "allSkippedByRateLimit": true}), CompletionRoute::Chat).0, 429);
    }
}
