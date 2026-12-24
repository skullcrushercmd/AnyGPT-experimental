//! Port of `apps/api/modules/openaiRouteSupport.ts`.
//!
//! Middlewares and small helpers shared by the OpenAI-compatible routes: the full
//! auth + usage middleware, a key-only auth middleware, the completion rate-limit
//! middleware, and rate-limit / service-tier helpers.
//!
//! Each middleware is an async fn returning whether the request may continue, plus a
//! `*_handler()` constructor giving the `compat::Handler` to put in a route's stack
//! (the stack stops once the middleware has answered).
//!
//! Fixes:
//! - `authKeyOnlyMiddleware` rejects disabled keys (401 "Unauthorized: API key
//!   disabled."). The TS accepted a key flagged `disabled: true` because it skipped
//!   `validateApiKeyAndUsage`.
//! - `createRateLimitMiddleware` takes no timestamp store: the TS store argument was
//!   never used (completion limits live in `completion_rate_limit`).

use std::sync::Arc;

use futures::FutureExt;
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{json, Value};

use crate::modules::data_manager::{data_manager, DataType};
use crate::modules::error_logger::{log_anyhow_error, log_error};
use crate::modules::middleware_factory::{
    extract_bearer_token, normalize_api_key, run_auth_middleware, run_rate_limit_middleware, AuthHandlers, RateLimitHandlers, ResponsePayload,
};
use crate::modules::redaction::{redact_authorization_header, redact_token};
use crate::modules::tier_manager::load_tiers;
use crate::modules::user_data::{normalize_tier_rate_limits, UserData};
use crate::support::compat::{self, Handler, Request, Response};
use crate::support::js::{js_number_to_string, now_iso};

static LIMIT_ZERO: Lazy<Regex> = Lazy::new(|| Regex::new(r"limit:\s*0").expect("regex"));

/// `isGeminiFreeTierZeroQuota(errorText)`: a Gemini free-tier error reporting a quota
/// limit of 0.
pub fn is_gemini_free_tier_zero_quota(error_text: &str) -> bool {
    let lower = error_text.to_lowercase();
    lower.contains("free_tier") && LIMIT_ZERO.is_match(&lower)
}

/// `formatRateLimitMessage(retryAfterSeconds)`
pub fn format_rate_limit_message(retry_after_seconds: Option<f64>) -> String {
    match retry_after_seconds {
        Some(s) if s > 0.0 => format!("Rate limit or quota exceeded. Please retry after {}s.", js_number_to_string(s)),
        _ => "Rate limit or quota exceeded. Please retry later.".to_string(),
    }
}

/// `getServiceTierForUserTier(userTier)`: `standard` for the free tier, else `priority`.
pub fn get_service_tier_for_user_tier(user_tier: Option<&str>) -> &'static str {
    if user_tier.unwrap_or("").to_lowercase() == "free" {
        "standard"
    } else {
        "priority"
    }
}

fn error_body(error: &str) -> Value {
    json!({ "error": error, "timestamp": now_iso() })
}

fn internal_error_body() -> Value {
    json!({ "error": "Internal Server Error", "reference": "Error during authentication processing.", "timestamp": now_iso() })
}

/// API key from `Authorization: Bearer`, else `api-key`, else `x-api-key`.
fn extract_api_key_from_headers(req: &Request) -> Option<String> {
    if let Some(bearer) = extract_bearer_token(req.header("authorization")) {
        return Some(bearer);
    }
    // `req.headers['api-key'] ?? req.headers['x-api-key']`
    let header = req.header("api-key").or_else(|| req.header("x-api-key"));
    header.filter(|h| !h.is_empty()).map(str::to_string)
}

static AUTH_AND_USAGE_HANDLERS: Lazy<AuthHandlers> = Lazy::new(|| AuthHandlers {
    extract_api_key: Arc::new(extract_api_key_from_headers),
    on_missing_api_key: Arc::new(|req: Request| {
        async move {
            log_error(&json!({ "message": "Unauthorized: Missing API key" }), Some(&req));
            ResponsePayload::new(401, error_body("Unauthorized: Missing or invalid API key header."))
        }
        .boxed()
    }),
    on_invalid_api_key: Arc::new(|req: Request, details| {
        async move {
            let error_message = format!("Unauthorized: {}", details.error.as_deref().filter(|e| !e.is_empty()).unwrap_or("Invalid key/config."));
            log_error(
                &json!({ "message": error_message, "statusCode": details.status_code, "apiKey": redact_token(Some(&details.api_key)) }),
                Some(&req),
            );
            ResponsePayload::new(details.status_code, error_body(&error_message))
        }
        .boxed()
    }),
    on_internal_error: Arc::new(|req: Request, error: anyhow::Error| {
        async move {
            log_anyhow_error(&error, Some(&req));
            tracing::error!("Error during auth/usage check: {error:#}");
            ResponsePayload::new(500, internal_error_body())
        }
        .boxed()
    }),
});

/// `authAndUsageMiddleware(request, response, next)`: full key validation (disabled
/// keys, tier, token cap). `/generated-images/` paths pass without a key.
pub async fn auth_and_usage_middleware(req: &Request, res: &Response) -> bool {
    if req.path.contains("/generated-images/") {
        return true;
    }
    crate::log_debug!("[AuthMiddleware] Request received at {} with method {}", req.path, req.method);
    crate::log_debug!(
        "[AuthMiddleware] Authorization header: {}",
        redact_authorization_header(req.header("authorization")).unwrap_or_else(|| "None".into())
    );
    crate::log_debug!("[AuthMiddleware] x-api-key header: {}", redact_token(req.header("x-api-key")).unwrap_or_else(|| "None".into()));
    run_auth_middleware(req, res, &AUTH_AND_USAGE_HANDLERS).await
}

/// [`auth_and_usage_middleware`] as a route-stack handler.
pub fn auth_and_usage_middleware_handler() -> Handler {
    compat::handler(|req, res| async move {
        auth_and_usage_middleware(&req, &res).await;
        Ok(())
    })
}

/// `authKeyOnlyMiddleware(request, response, next)`: accepts any known key on a known
/// tier without the usage checks.
pub async fn auth_key_only_middleware(req: &Request, res: &Response) -> bool {
    let mut api_key = extract_bearer_token(req.header("authorization"));
    if api_key.is_none() {
        api_key = req.header("api-key").or_else(|| req.header("x-api-key")).map(str::to_string);
    }
    let Some(api_key) = normalize_api_key(api_key.as_deref()) else {
        res.status(401).json(error_body("Unauthorized: Missing or invalid API key header."));
        return false;
    };

    let (keys, tiers) = tokio::join!(data_manager().load(DataType::Keys), load_tiers(false));
    let Some(user) = keys.as_object().and_then(|k| k.get(&api_key)).and_then(UserData::from_value) else {
        res.status(401).json(error_body("Unauthorized: Invalid API key."));
        return false;
    };
    if user.disabled() {
        res.status(401).json(error_body("Unauthorized: API key disabled."));
        return false;
    }
    let Some(Value::Object(tier_definition)) = tiers.get(&user.tier_key()) else {
        res.status(401).json(error_body("Unauthorized: Invalid API key configuration."));
        return false;
    };
    let tier_limits = Value::Object(normalize_tier_rate_limits(tier_definition));
    req.update_auth(|a| {
        a.api_key = Some(api_key);
        a.user_id = user.user_id();
        a.user_role = user.role();
        a.user_token_usage = user.token_usage();
        a.user_tier = user.tier();
        a.tier_limits = Some(tier_limits);
    });
    true
}

/// [`auth_key_only_middleware`] as a route-stack handler.
pub fn auth_key_only_middleware_handler() -> Handler {
    compat::handler(|req, res| async move {
        auth_key_only_middleware(&req, &res).await;
        Ok(())
    })
}

static RATE_LIMIT_HANDLERS: Lazy<RateLimitHandlers> = Lazy::new(|| RateLimitHandlers {
    on_missing_context: Arc::new(|req: Request| {
        async move {
            let err_msg = "Internal Error: API Key or Tier Limits missing after auth (rateLimitMiddleware).";
            log_error(&json!({ "message": err_msg, "requestPath": req.path }), Some(&req));
            tracing::error!("{err_msg}");
            ResponsePayload::new(
                500,
                json!({ "error": "Internal Server Error", "reference": "Configuration error for rate limiting.", "timestamp": now_iso() }),
            )
        }
        .boxed()
    }),
    on_denied: Arc::new(|req: Request, details| {
        async move {
            let message = format!("Rate limit exceeded: Max {} {}.", js_number_to_string(details.limit), details.window.as_str().to_uppercase());
            log_error(&json!({ "message": message, "apiKey": redact_token(req.api_key().as_deref()) }), Some(&req));
            ResponsePayload::new(429, error_body(&message))
        }
        .boxed()
    }),
});

/// The `rateLimitMiddleware` built by `createRateLimitMiddleware`: per-key completion
/// limits; answers 429 with `Retry-After` when exceeded.
pub async fn rate_limit_middleware(req: &Request, res: &Response) -> bool {
    run_rate_limit_middleware(req, res, &RATE_LIMIT_HANDLERS).await
}

/// `createRateLimitMiddleware(requestTimestamps)` as a route-stack handler.
pub fn create_rate_limit_middleware() -> Handler {
    compat::handler(|req, res| async move {
        rate_limit_middleware(&req, &res).await;
        Ok(())
    })
}

#[cfg(test)]
mod tests;
