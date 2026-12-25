//! Port of `apps/api/routes/openai.ts` lines 5642–5821: `POST /interactions` (mint a
//! signed interaction token) and `GET /interactions/:interactionId` (run the Gemini
//! deep-research interaction it describes).
//!
//! Fixes:
//! - The poll route checks the token's model against the caller's plan. Tokens minted
//!   through the `interaction` field of `/chat/completions` or `/responses` skipped
//!   the plan check that `POST /interactions` applies, so a restricted key could run
//!   any deep-research model.
//! - Token minting/verification (scrypt) runs on the blocking pool instead of the
//!   request task.

use serde_json::{json, Value};

use crate::modules::error_logger::{log_anyhow_error, log_error};
use crate::modules::interactions::{
    create_interaction_token_async, execute_gemini_interaction, get_interactions_signing_secret, normalize_deep_research_model, verify_interaction_token_async,
    InteractionRequest, InteractionTokenClient,
};
use crate::modules::plan_access::is_model_allowed_for_tier;
use crate::modules::user_data::{update_user_token_usage, TokenUsageOptions};
use crate::routes::openai::support::{error_json, opt_any, opt_array, send_json, send_open_ai_plan_model_denied, INTERACTIONS_TOKEN_TTL_SECONDS};
use crate::support::compat::{self, Request, Response, Router};
use crate::support::js::now_iso;

use super::chat::interaction_input_text;

pub(super) fn register(router: &mut Router) {
    router.post("/interactions", vec![compat::handler(|req, res| async move { create(req, res).await })]);
    router.get("/interactions/:interactionId", vec![compat::handler(|req, res| async move { poll(req, res).await })]);
}

fn auth_failed(req: &Request, res: &Response, what: &str) {
    log_error(&json!({ "message": format!("Authentication or configuration failed in /v1/interactions{what} after middleware") }), Some(req));
    if !res.completed() {
        res.status(401).json(error_json("Authentication or configuration failed"));
    }
}

async fn create(req: Request, res: Response) -> anyhow::Result<()> {
    let auth = req.auth();
    let (Some(api_key), Some(tier_limits)) = (auth.api_key.clone(), auth.tier_limits.clone()) else {
        auth_failed(&req, &res, "");
        return Ok(());
    };
    let result: anyhow::Result<()> = async {
        let mut body = req.json().await.map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let model = body.get("model").and_then(Value::as_str).map(|s| s.trim().to_string()).unwrap_or_default();
        let input = interaction_input_text(body.get("input"));
        if model.is_empty() || input.is_empty() {
            if !res.completed() {
                res.status(400).json(error_json("Bad Request: model and input are required"));
            }
            return Ok(());
        }
        let normalized = normalize_deep_research_model(&model, body.get("agent").and_then(Value::as_str));
        if !is_model_allowed_for_tier(&normalized.model, Some(&tier_limits)) {
            if !res.completed() {
                send_open_ai_plan_model_denied(&res, &normalized.model, Some(&tier_limits));
            }
            return Ok(());
        }
        if body.get("reasoning").is_none() {
            if let Some(effort) = body.get("reasoning_effort").cloned() {
                body["reasoning"] = effort;
            }
        }
        let request = InteractionRequest {
            model: normalized.model,
            input,
            tools: opt_array(body.get("tools")),
            response_format: body.get("response_format").filter(|v| v.is_object() || v.is_array()).cloned(),
            generation_config: body.get("generation_config").filter(|v| v.is_object() || v.is_array()).cloned(),
            agent: normalized.agent,
            reasoning: opt_any(body.get("reasoning")),
        };
        let secret = get_interactions_signing_secret()?;
        let id = create_interaction_token_async(request, api_key.clone(), InteractionTokenClient::OpenaiResponses, INTERACTIONS_TOKEN_TTL_SECONDS, secret, Some(model))
            .await?;
        send_json(&res, &json!({ "id": id, "status": "processing" }));
        Ok(())
    }
    .await;
    if let Err(error) = result {
        log_anyhow_error(&error, Some(&req));
        if !res.completed() {
            res.status(500).json(json!({ "error": "Internal Server Error", "reference": "Failed to create interaction.", "timestamp": now_iso() }));
        }
    }
    Ok(())
}

async fn poll(req: Request, res: Response) -> anyhow::Result<()> {
    let auth = req.auth();
    let interaction_id = req.param("interactionId").unwrap_or("").to_string();
    let (Some(api_key), Some(tier_limits)) = (auth.api_key.clone(), auth.tier_limits.clone()) else {
        auth_failed(&req, &res, " poll");
        return Ok(());
    };
    if interaction_id.is_empty() {
        auth_failed(&req, &res, " poll");
        return Ok(());
    }
    let result: anyhow::Result<()> = async {
        let secret = get_interactions_signing_secret()?;
        let payload = verify_interaction_token_async(interaction_id.clone(), api_key.clone(), secret).await?;
        if !is_model_allowed_for_tier(&payload.request.model, Some(&tier_limits)) {
            send_open_ai_plan_model_denied(&res, &payload.request.model, Some(&tier_limits));
            return Ok(());
        }
        let result = execute_gemini_interaction(&payload.request, None).await?;
        let outputs = result.get("outputs").and_then(Value::as_array).cloned().unwrap_or_default();
        let output_text = outputs.first().and_then(|o| o.get("text")).and_then(Value::as_str).unwrap_or("").to_string();
        let usage = result.get("usage").filter(|u| crate::support::js::truthy(Some(u))).cloned().unwrap_or_else(|| json!({}));
        let total = match usage.get("total_tokens") {
            Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
            _ => result.pointer("/usageMetadata/totalTokenCount").and_then(Value::as_f64).unwrap_or(0.0),
        };
        if total > 0.0 {
            update_user_token_usage(total, &api_key, TokenUsageOptions::default()).await?;
        }
        send_json(&res, &json!({ "id": interaction_id, "status": "completed", "outputs": outputs, "output_text": output_text, "usage": usage }));
        Ok(())
    }
    .await;
    if let Err(error) = result {
        log_anyhow_error(&error, Some(&req));
        let message = error.to_string();
        let mut status = 500;
        if message.contains("expired") {
            status = 410;
        }
        if message.contains("Invalid") {
            status = 400;
        }
        if !res.completed() {
            res.status(status).json(error_json("Internal Server Error"));
        }
    }
    Ok(())
}
