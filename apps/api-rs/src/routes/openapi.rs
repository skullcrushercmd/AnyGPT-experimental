//! Port of `apps/api/routes/openapi.ts`.
//!
//! `GET /openapi.json` serves the bundled OpenAPI spec (the TS imported `openapi.json`
//! statically), behind a per-IP limiter (`PUBLIC_OPENAPI_RPS/RPM/RPD`, defaults
//! 5 / 60 / 2000). The server mounts this router at `/` and `/api`.
//!
//! The spec is parsed and serialized once (with `JSON.stringify` number formatting, so
//! the bytes match what `response.json(openapiSpec)` sent) instead of on every request.
//!
//! Fixes: none needed.

use std::sync::Arc;

use bytes::Bytes;
use once_cell::sync::Lazy;
use serde_json::{json, Value};

use crate::modules::middleware_factory::{read_tier_rate_limits_from_env, run_ip_rate_limit_middleware, IpRateLimitHandlers, ResponsePayload};
use crate::modules::rate_limit::{RequestTimestampStore, TierRateLimits};
use crate::modules::token_estimation::js_json_stringify;
use crate::support::compat::{handler, Router};
use crate::support::js::{js_number_to_string, now_iso};

const OPENAPI_JSON: &str = include_str!("../../../api/openapi.json");

static OPENAPI_BODY: Lazy<Bytes> = Lazy::new(|| match serde_json::from_str::<Value>(OPENAPI_JSON) {
    Ok(v) => Bytes::from(js_json_stringify(&v)),
    Err(e) => {
        tracing::error!("[openapi] bundled openapi.json is invalid: {e}");
        Bytes::from_static(b"{}")
    }
});

static OPENAPI_REQUEST_STORE: Lazy<RequestTimestampStore> = Lazy::new(RequestTimestampStore::new);
static OPENAPI_RATE_LIMITS: Lazy<TierRateLimits> =
    Lazy::new(|| read_tier_rate_limits_from_env("PUBLIC_OPENAPI", TierRateLimits { rps: 5.0, rpm: 60.0, rpd: 2000.0 }));

fn openapi_rate_limit_handlers() -> IpRateLimitHandlers {
    IpRateLimitHandlers {
        on_denied: Arc::new(|_req, details| {
            Box::pin(async move {
                ResponsePayload::new(
                    429,
                    json!({
                        "error": "Rate limit exceeded",
                        "message": format!(
                            "OpenAPI spec limit exceeded ({} {}).",
                            js_number_to_string(details.limit),
                            details.window.as_str().to_uppercase()
                        ),
                        "retry_after_seconds": details.retry_after_seconds,
                        "timestamp": now_iso(),
                    }),
                )
            })
        }),
    }
}

/// The bundled spec as served (compact JSON).
pub fn openapi_spec_bytes() -> Bytes {
    OPENAPI_BODY.clone()
}

/// `openapiRouter`: `GET /openapi.json`.
pub fn openapi_router() -> Router {
    let mut router = Router::new();
    let handlers = openapi_rate_limit_handlers();
    let rate_limit = handler(move |req, res| {
        let handlers = handlers.clone();
        async move {
            run_ip_rate_limit_middleware(&req, &res, &OPENAPI_REQUEST_STORE, &OPENAPI_RATE_LIMITS, &handlers).await;
            Ok(())
        }
    });
    let serve = handler(|_req, res| async move {
        res.set_header("Cache-Control", "public, max-age=60");
        res.set_header("Content-Type", "application/json");
        res.end(Some(openapi_spec_bytes()));
        Ok(())
    });
    router.get("/openapi.json", vec![rate_limit, serve]);
    router
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_spec_parses_and_round_trips() {
        let original: Value = serde_json::from_str(OPENAPI_JSON).unwrap();
        let served: Value = serde_json::from_slice(&openapi_spec_bytes()).unwrap();
        assert_eq!(original, served);
        assert!(served.get("openapi").is_some() || served.get("swagger").is_some());
    }
}
