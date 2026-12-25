//! Helpers shared by the media routes (ports of small helpers from the top of
//! `apps/api/routes/openai.ts`).

use once_cell::sync::Lazy;
use serde_json::{json, Value};

use crate::modules::error_logger::log_anyhow_error;
use crate::modules::plan_access::{build_model_access_error, is_model_allowed_for_tier};
use crate::modules::token_estimation::read_env_number;
use crate::support::compat::{Request, Response};
use crate::support::js::now_iso;

/// `UPSTREAM_TIMEOUT_MS` of `routes/openai.ts` (default 120 s; `0` disables).
pub(crate) static UPSTREAM_TIMEOUT_MS: Lazy<u64> = Lazy::new(|| read_env_number("UPSTREAM_TIMEOUT_MS", 120_000.0) as u64);

pub(crate) fn upstream_timeout_ms() -> u64 {
    *UPSTREAM_TIMEOUT_MS
}

/// `{ error, timestamp }` with `status`, unless the response already completed.
pub(crate) fn send_error(res: &Response, status: u16, message: &str) {
    if !res.completed() {
        res.status(status).json(json!({ "error": message, "timestamp": now_iso() }));
    }
}

/// `sendOpenAiPlanModelDenied(response, modelId, tierLimits)`.
pub(crate) fn send_open_ai_plan_model_denied(res: &Response, model_id: &str, tier_limits: Option<&Value>) {
    let details = build_model_access_error(model_id, tier_limits);
    let status = details.get("statusCode").and_then(Value::as_u64).unwrap_or(403) as u16;
    res.status(status).json(json!({
        "error": {
            "message": details["message"],
            "type": details["type"],
            "code": details["code"],
            "plan_model_access_mode": details["plan_model_access_mode"],
            "allowed_models": details["allowed_models"],
            "blocked_models": details["blocked_models"],
        },
        "timestamp": now_iso(),
    }));
}

/// `if (request.tierLimits && !isModelAllowedForTier(model, request.tierLimits))`:
/// answers the plan error and returns true when the model is not on the caller's plan.
pub(crate) fn reject_if_model_not_allowed(req: &Request, res: &Response, model_id: &str) -> bool {
    let Some(tier) = req.tier_limits() else { return false };
    if tier.is_null() || is_model_allowed_for_tier(model_id, Some(&tier)) {
        return false;
    }
    if !res.completed() {
        send_open_ai_plan_model_denied(res, model_id, Some(&tier));
    }
    true
}

/// `await logError(error, request)` for a thrown error.
pub(crate) fn log_route_error(err: &anyhow::Error, req: &Request) {
    log_anyhow_error(err, Some(req));
}

/// The request's `content-type` header (`''` when absent).
pub(crate) fn content_type(req: &Request) -> String {
    req.header("content-type").unwrap_or("").to_string()
}

/// `contentType.split('boundary=')[1]?.trim()` (non-empty).
pub(crate) fn multipart_boundary(content_type: &str) -> Option<String> {
    let after = content_type.split("boundary=").nth(1)?;
    let b = crate::modules::error_classification::js_trim(after);
    (!b.is_empty()).then(|| b.to_string())
}
