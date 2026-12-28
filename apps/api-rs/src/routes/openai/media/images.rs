//! `POST /images/generations` and `POST /images/edits` of `routes/openai.ts`.

use bytes::Bytes;
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{json, Value};

use super::local;
use super::shared::{content_type, log_route_error, multipart_boundary, reject_if_model_not_allowed, send_error, upstream_timeout_ms};
use crate::local_models::is_local_model;
use crate::modules::media_parsing::parse_multipart_body;
use crate::modules::openai_fallbacks::{
    record_usage, request_image_edit, request_image_generation, resolve_requested_image_count, upstream, RequestImageEditParams,
    RequestImageGenerationParams,
};
use crate::modules::openai_provider_selection::enforce_model_capabilities;
use crate::modules::openai_route_utils::{is_non_chat_model, NonChatModelKind};
use crate::modules::token_estimation::js_len;
use crate::modules::user_data::{SpecialPricingMetric, TokenUsageOptions};
use crate::support::compat::{self, Request, Response, Router};

pub(crate) fn register_generations(router: &mut Router) {
    router.post("/images/generations", vec![compat::handler(|req, res| async move { generations(req, res).await })]);
}

pub(crate) fn register_edits(router: &mut Router) {
    router.post("/images/edits", vec![compat::handler(|req, res| async move { edits(req, res).await })]);
}

static PROVIDER_UNAVAILABLE_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)failed to process request|authorization failed|api key expired|project has been denied access|permission_denied|invalid api key").unwrap()
});

fn in_http_error_range(n: f64) -> bool {
    n.is_finite() && (400.0..600.0).contains(&n)
}

/// The status of a failed `/images/generations` request (TS route error handler).
fn generation_error_status(err: &anyhow::Error) -> u16 {
    let message = err.to_string();
    if let Some(s) = upstream::error_number_field(err, "statusCode").filter(|s| in_http_error_range(*s)) {
        return s.trunc() as u16;
    }
    if let Some(s) = upstream::error_number_field(err, "status").filter(|s| in_http_error_range(*s)) {
        return s.trunc() as u16;
    }
    if PROVIDER_UNAVAILABLE_RE.is_match(&message) || message.contains("No available provider for image generation") {
        return 503;
    }
    500
}

fn image_count(response_json: &Value, request_body: &Value) -> f64 {
    match response_json.get("data").and_then(Value::as_array) {
        Some(a) if !a.is_empty() => a.len() as f64,
        _ => resolve_requested_image_count(request_body),
    }
}

async fn bill_images(req: &Request, model: &str, prompt: &str, count: f64) {
    let tokens = (js_len(prompt) as f64 / 4.0).ceil() + 500.0;
    record_usage(
        req,
        tokens,
        TokenUsageOptions {
            model_id: Some(model.to_string()),
            pricing_metric: Some(SpecialPricingMetric::PerImage),
            pricing_quantity: Some(count),
            ..Default::default()
        },
    )
    .await;
}

async fn generations(req: Request, res: Response) -> anyhow::Result<()> {
    if let Err(e) = generations_inner(&req, &res).await {
        log_route_error(&e, &req);
        tracing::error!("Image generation route error: {e}");
        let status = generation_error_status(&e);
        let message = if status == 500 {
            "Internal Server Error".to_string()
        } else {
            let m = e.to_string();
            if m.is_empty() { "Image generation failed".to_string() } else { m }
        };
        send_error(&res, status, &message);
    }
    Ok(())
}

async fn generations_inner(req: &Request, res: &Response) -> anyhow::Result<()> {
    let body = req.json().await?;
    let model = body.get("model").and_then(Value::as_str).unwrap_or("").to_string();
    let prompt = body.get("prompt").and_then(Value::as_str).unwrap_or("").to_string();
    if model.is_empty() {
        send_error(res, 400, "Bad Request: model is required");
        return Ok(());
    }
    if is_non_chat_model(&model) != Some(NonChatModelKind::ImageGen) {
        send_error(
            res,
            400,
            &format!("Bad Request: '{model}' is not an image generation model. Use /v1/chat/completions or /v1/responses for text models."),
        );
        return Ok(());
    }
    if reject_if_model_not_allowed(req, res, &model) {
        return Ok(());
    }
    if prompt.is_empty() {
        send_error(res, 400, "Bad Request: prompt is required");
        return Ok(());
    }
    if !enforce_model_capabilities(&model, &["image_output".to_string()], res).await {
        return Ok(());
    }
    if is_local_model(&model) {
        if let Some(answer) = local::forward(res, "/images/generations", "application/json", Bytes::from(serde_json::to_vec(&body)?)).await {
            bill_images(req, &model, &prompt, image_count(&answer.json(), &body)).await;
        }
        return Ok(());
    }
    let result = request_image_generation(RequestImageGenerationParams {
        model_id: model.clone(),
        prompt: prompt.clone(),
        request_body: body.clone(),
        upstream_timeout_ms: upstream_timeout_ms(),
        user_api_key: req.api_key().filter(|k| !k.is_empty()),
        request_id: Some(req.request_id.clone()),
    })
    .await?;
    res.json(&result.response_json);
    bill_images(req, &model, &prompt, image_count(&result.response_json, &body)).await;
    Ok(())
}

async fn edits(req: Request, res: Response) -> anyhow::Result<()> {
    if let Err(e) = edits_inner(&req, &res).await {
        log_route_error(&e, &req);
        tracing::error!("Image edits route error: {e}");
        send_error(&res, 500, "Internal Server Error");
    }
    Ok(())
}

async fn edits_inner(req: &Request, res: &Response) -> anyhow::Result<()> {
    let ct = content_type(req);
    let (model, prompt, upstream_body, upstream_content_type, parsed_body): (String, String, Bytes, String, Value);
    if ct.contains("application/json") {
        let parsed = req.json().await?;
        model = parsed.get("model").and_then(Value::as_str).unwrap_or("").to_string();
        prompt = parsed.get("prompt").and_then(Value::as_str).unwrap_or("").to_string();
        upstream_body = Bytes::from(serde_json::to_vec(&parsed)?);
        upstream_content_type = "application/json".into();
        parsed_body = parsed;
    } else if ct.contains("multipart/form-data") {
        let raw = req.buffer().await?;
        let Some(boundary) = multipart_boundary(&ct) else {
            send_error(res, 400, "Bad Request: boundary missing");
            return Ok(());
        };
        let parsed = parse_multipart_body(&raw, &boundary);
        model = parsed.fields.get("model").cloned().unwrap_or_default();
        prompt = parsed.fields.get("prompt").cloned().unwrap_or_default();
        if !parsed.files.iter().any(|f| f.field_name == "image" || f.field_name == "image[]") {
            send_error(res, 400, "Bad Request: image file is required");
            return Ok(());
        }
        parsed_body = Value::Object(parsed.fields.iter().map(|(k, v)| (k.clone(), json!(v))).collect());
        upstream_body = raw;
        upstream_content_type = ct.clone();
    } else {
        send_error(res, 400, "Bad Request: application/json or multipart/form-data required");
        return Ok(());
    }

    if model.is_empty() {
        send_error(res, 400, "Bad Request: model is required");
        return Ok(());
    }
    if is_non_chat_model(&model) != Some(NonChatModelKind::ImageGen) {
        send_error(
            res,
            400,
            &format!("Bad Request: '{model}' is not an image generation model. Use /v1/chat/completions or /v1/responses for text models."),
        );
        return Ok(());
    }
    // Fix: the TS skipped the plan check here (every other media route applies it), so a
    // plan restricted to other models could still use any image-edit model.
    if reject_if_model_not_allowed(req, res, &model) {
        return Ok(());
    }
    if prompt.is_empty() {
        send_error(res, 400, "Bad Request: prompt is required");
        return Ok(());
    }
    if !enforce_model_capabilities(&model, &["image_input".to_string(), "image_output".to_string()], res).await {
        return Ok(());
    }
    if is_local_model(&model) {
        if let Some(answer) = local::forward(res, "/images/edits", &upstream_content_type, upstream_body).await {
            bill_images(req, &model, &prompt, image_count(&answer.json(), &parsed_body)).await;
        }
        return Ok(());
    }
    let res_json = request_image_edit(RequestImageEditParams {
        model_id: model.clone(),
        content_type: upstream_content_type,
        body: upstream_body,
        upstream_timeout_ms: upstream_timeout_ms(),
    })
    .await?;
    res.json(&res_json);
    bill_images(req, &model, &prompt, image_count(&res_json, &parsed_body)).await;
    Ok(())
}
