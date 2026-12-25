//! Port of `apps/api/routes/openai.ts` lines 1921–2194: `POST /generate_key`,
//! `GET /generated-images/:imageId`, `GET /keys/me`, `GET /keys/me/live`.

use bytes::Bytes;
use serde_json::{json, Map, Value};

use crate::modules::data_manager::{data_manager, DataType};
use crate::modules::error_logger::{log_anyhow_error, log_error};
use crate::modules::generated_image_store::{get_cached_generated_image, get_generated_image_cache_control_header};
use crate::modules::key_usage::{build_key_details_payload, load_keys_live_snapshot, KeyUsageSource};
use crate::modules::openai_route_support::auth_key_only_middleware_handler;
use crate::modules::tier_manager::{get_fallback_user_tier_id, load_tiers};
use crate::modules::user_data::{generate_user_api_key, UserData};
use crate::routes::openai::support::{error_json, send_json};
use crate::support::compat::{self, BodyError, Handler, Request, Response, Router};
use crate::support::js::{js_string, now_iso};

pub(super) fn register(router: &mut Router, rate_limit: Handler) {
    router.post("/generate_key", vec![rate_limit, compat::handler(|req, res| async move { generate_key(req, res).await })]);
    router.get("/generated-images/:imageId", vec![compat::handler(|req, res| async move { generated_image(req, res).await })]);
    router.get(
        "/keys/me",
        vec![auth_key_only_middleware_handler(), compat::handler(|req, res| async move { key_details(req, res, false).await })],
    );
    router.get(
        "/keys/me/live",
        vec![auth_key_only_middleware_handler(), compat::handler(|req, res| async move { key_details(req, res, true).await })],
    );
}

fn reply(res: &Response, status: u16, body: Value) {
    if !res.completed() {
        res.status(status).json(body);
    }
}

async fn generate_key(req: Request, res: Response) -> anyhow::Result<()> {
    let auth = req.auth();
    if auth.api_key.is_none() || auth.user_role.is_none() {
        log_error(&json!({ "message": "Authentication failed in /generate_key route after middleware" }), Some(&req));
        reply(&res, 401, error_json("Authentication failed"));
        return Ok(());
    }
    if auth.user_role.as_deref() != Some("admin") {
        log_error(&json!({ "message": "Forbidden: Non-admin attempt to generate key", "userId": auth.user_id }), Some(&req));
        reply(&res, 403, error_json("Forbidden"));
        return Ok(());
    }

    let body = match req.json().await {
        Ok(b) => b,
        Err(e) => {
            log_error(&json!({ "name": "SyntaxError", "message": e.to_string() }), Some(&req));
            tracing::error!("Generate key error: {e}");
            let (status, msg, reference) = match e {
                BodyError::Json(_) => (400, "Invalid JSON", None),
                _ => (500, "Internal Server Error", Some("Failed to generate key.")),
            };
            let mut payload = Map::new();
            payload.insert("error".into(), json!(msg));
            payload.insert("timestamp".into(), json!(now_iso()));
            if let Some(r) = reference {
                payload.insert("reference".into(), json!(r));
            }
            reply(&res, status, Value::Object(payload));
            return Ok(());
        }
    };
    let user_id = body.get("userId").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
    let Some(user_id) = user_id else {
        log_error(&json!({ "message": "Bad Request: userId required for key generation" }), Some(&req));
        reply(&res, 400, error_json("Bad Request: userId required"));
        return Ok(());
    };
    // `role = 'user'` default only applies when the field is undefined.
    let role_str = match body.get("role") {
        None => "user".to_string(),
        Some(v) => js_string(v),
    };
    if role_str != "admin" && role_str != "user" {
        reply(&res, 400, error_json("Bad Request: role must be \"admin\" or \"user\""));
        return Ok(());
    }
    let tiers = load_tiers(false).await;
    let tier_str = body.get("tier").and_then(Value::as_str).map(|s| s.trim().to_string()).unwrap_or_default();
    if !tier_str.is_empty() && !crate::support::js::truthy(tiers.get(&tier_str)) {
        reply(&res, 400, error_json(format!("Bad Request: tier '{tier_str}' not found")));
        return Ok(());
    }

    match generate_user_api_key(&user_id, Some(&role_str), if tier_str.is_empty() { None } else { Some(&tier_str) }).await {
        Ok(new_key) => {
            let final_tier = if tier_str.is_empty() { get_fallback_user_tier_id(Some(&tiers)) } else { Some(tier_str) };
            let mut out = Map::new();
            out.insert("apiKey".into(), json!(new_key));
            out.insert("role".into(), json!(role_str));
            if let Some(t) = final_tier {
                out.insert("tier".into(), json!(t));
            }
            send_json(&res, &Value::Object(out));
        }
        Err(error) => {
            log_anyhow_error(&error, Some(&req));
            tracing::error!("Generate key error: {error:#}");
            let message = error.to_string();
            let mut status = 500;
            let mut msg = "Internal Server Error".to_string();
            let mut reference = Some("Failed to generate key.");
            if message.contains("already has") {
                status = 409;
                msg = message;
                reference = None;
            }
            let mut payload = Map::new();
            payload.insert("error".into(), json!(msg));
            payload.insert("timestamp".into(), json!(now_iso()));
            if let Some(r) = reference {
                payload.insert("reference".into(), json!(r));
            }
            reply(&res, status, Value::Object(payload));
        }
    }
    Ok(())
}

async fn generated_image(req: Request, res: Response) -> anyhow::Result<()> {
    let image_id = req.param("imageId").unwrap_or("").to_string();
    let Some(asset) = get_cached_generated_image(&image_id) else {
        res.status(404).json(error_json("Generated image not found"));
        return Ok(());
    };
    res.set_header("Content-Type", &asset.mime_type);
    res.set_header("Cache-Control", &get_generated_image_cache_control_header());
    res.end(Some(Bytes::from(asset.data.to_vec())));
    Ok(())
}

async fn key_details(req: Request, res: Response, live: bool) -> anyhow::Result<()> {
    let Some(api_key) = req.api_key() else {
        reply(&res, 401, error_json("Unauthorized: Missing API key"));
        return Ok(());
    };
    let (keys, source) = if live {
        load_keys_live_snapshot().await
    } else {
        ((*data_manager().load(DataType::Keys).await).clone(), KeyUsageSource::Cache)
    };
    let Some(user_data) = keys.get(&api_key).and_then(UserData::from_value) else {
        reply(&res, 401, error_json("Unauthorized: Invalid API key"));
        return Ok(());
    };
    let tier_limits = match req.tier_limits() {
        Some(t) => Some(t),
        None => {
            let tiers = load_tiers(false).await;
            user_data.tier().and_then(|t| tiers.get(&t).cloned())
        }
    };
    send_json(&res, &build_key_details_payload(&api_key, &user_data, tier_limits.as_ref(), source));
    Ok(())
}
