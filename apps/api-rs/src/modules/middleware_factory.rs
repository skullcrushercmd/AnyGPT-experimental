//! Port of `apps/api/modules/middlewareFactory.ts`.
//!
//! Building blocks for the route middlewares: API-key extraction / normalization, the
//! auth middleware (validates the key and attaches the auth context), the per-key
//! completion rate limiter and the per-IP limiter. Routes supply the response bodies
//! through handler closures, as in the TS.
//!
//! Control flow: in the compat server a middleware is just a handler in the stack and
//! the stack stops once the response has completed. The `run_*` functions therefore
//! answer a JSON error (when the response is still open) and return `false` to deny,
//! or return `true` to let the request continue (the TS `next()`). The TS `callNext`
//! flag is not needed: its runner, like compat, continued to the next handler whenever
//! the response was still open, so `callNext: false` never changed the outcome.
//! `sharedDecisionProvider` (declared but never called) and the unused timestamp-store
//! parameter of `runRateLimitMiddleware` are dropped.
//!
//! Completion rate limiting — the burst race and its fix:
//! the TS limiter reads the key's completion counters, evaluates them, and the counter
//! is only incremented after the request succeeded (`updateUserTokenUsage`). Every
//! request of a burst that arrives before the first one finishes reads the same count,
//! so a tier with `rps: 5` let any number of concurrent requests through. Here each
//! admitted request also takes a provisional slot, atomically with the check (one
//! lock covers evaluate + reserve), and the check counts `counters + live slots`. A
//! slot is tied to the request (a weak reference to it) and disappears when the
//! request is finished and dropped, whether it succeeded or failed; by then a success
//! has been added to the real counters. Failed requests therefore still don't count
//! (the TS semantics), but a burst can no longer overshoot. A slot only counts in the
//! windows that cover its admission time (1 s for rps, 60 s for rpm, 24 h for rpd), so
//! a long-running request does not turn the per-second limit into a concurrency cap.
//! Slots are per process; across instances the shared Redis counters behave as before.
//!
//! Fixes:
//! - The burst overshoot above.
//! - `extractClientIp` only honours `X-Forwarded-For` / `X-Real-IP` /
//!   `CF-Connecting-IP` when the peer is a trusted proxy (`TRUST_PROXY_HEADERS`, or a
//!   loopback/private peer by default — the compat server's rule). The TS trusted them
//!   from anyone, so a client could dodge the per-IP limiter by sending a fresh
//!   `X-Forwarded-For` on every request.
//! - An exhausted billing-period token budget answers 429 (see
//!   `ApiKeyValidation::limit_reached`); the TS substring test never matched its own
//!   "Token limit (N) reached" message and answered 401.
//! - `extractBearerToken` / `normalizeApiKey` use JS `trim()` whitespace and UTF-16
//!   lengths, so the length limits mean what they meant in the TS.

use std::collections::HashMap;
use std::sync::{Arc, Weak};

use futures::future::BoxFuture;
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::Value;

use crate::modules::completion_rate_limit::{evaluate_completion_rate_limit, read_completion_rate_limit_counters};
use crate::modules::rate_limit::{enforce_in_memory_rate_limit, RateLimitWindow, RequestTimestampStore, TierRateLimits};
use crate::modules::rate_limit_redis::SharedRateCounts;
use crate::modules::user_data::{is_js_whitespace, js_len, js_trim, validate_api_key_and_usage};
use crate::support::compat::{trust_proxy_headers, Request, RequestInner, Response};
use crate::support::env;
use crate::support::js::{js_number_str, now_ms};

static API_KEY_MIN_LENGTH: Lazy<usize> = Lazy::new(|| {
    if let Some(raw) = env::raw("API_KEY_MIN_LENGTH").filter(|r| !r.trim().is_empty()) {
        let parsed = js_number_str(&raw);
        if parsed.is_finite() && parsed >= 0.0 {
            return parsed.floor() as usize;
        }
    }
    1
});

static API_KEY_MAX_LENGTH: Lazy<usize> = Lazy::new(|| {
    let raw = env::raw("API_KEY_MAX_LENGTH").map(|s| js_number_str(&s)).unwrap_or(f64::NAN);
    if raw.is_finite() && raw >= 0.0 {
        raw.floor() as usize
    } else {
        512
    }
});

fn normalize_api_key_with(value: Option<&str>, min: usize, max: usize) -> Option<String> {
    let token = js_trim(value.filter(|v| !v.is_empty())?);
    if token.is_empty() {
        return None;
    }
    let len = js_len(token);
    if min > 0 && len < min {
        return None;
    }
    if max > 0 && len > max {
        return None;
    }
    Some(token.to_string())
}

/// `normalizeApiKey(value)`: trimmed key within `API_KEY_MIN_LENGTH` (default 1) and
/// `API_KEY_MAX_LENGTH` (default 512) UTF-16 units, else None.
pub fn normalize_api_key(value: Option<&str>) -> Option<String> {
    normalize_api_key_with(value, *API_KEY_MIN_LENGTH, *API_KEY_MAX_LENGTH)
}

/// `extractBearerToken(value)`: the token after a case-insensitive `Bearer ` prefix, or
/// the trimmed value itself.
pub fn extract_bearer_token(value: Option<&str>) -> Option<String> {
    let trimmed = js_trim(value?);
    if trimmed.is_empty() {
        return None;
    }
    // /^Bearer\s+/i
    if trimmed.len() > 6 && trimmed.is_char_boundary(6) && trimmed[..6].eq_ignore_ascii_case("bearer") {
        let rest = &trimmed[6..];
        if rest.chars().next().is_some_and(is_js_whitespace) {
            return Some(js_trim(rest.trim_start_matches(is_js_whitespace)).to_string());
        }
    }
    Some(trimmed.to_string())
}

/// A JSON response chosen by a route's handler (`{ status, body }`).
#[derive(Debug, Clone, PartialEq)]
pub struct ResponsePayload {
    pub status: u16,
    pub body: Value,
}

impl ResponsePayload {
    pub fn new(status: u16, body: Value) -> Self {
        ResponsePayload { status, body }
    }
}

pub type PayloadFuture = BoxFuture<'static, ResponsePayload>;

/// Details passed to `on_invalid_api_key`.
#[derive(Debug, Clone, PartialEq)]
pub struct InvalidApiKeyDetails {
    pub api_key: String,
    pub status_code: u16,
    pub error: Option<String>,
}

/// `AuthHandlers`
#[derive(Clone)]
pub struct AuthHandlers {
    pub extract_api_key: Arc<dyn Fn(&Request) -> Option<String> + Send + Sync>,
    pub on_missing_api_key: Arc<dyn Fn(Request) -> PayloadFuture + Send + Sync>,
    pub on_invalid_api_key: Arc<dyn Fn(Request, InvalidApiKeyDetails) -> PayloadFuture + Send + Sync>,
    pub on_internal_error: Arc<dyn Fn(Request, anyhow::Error) -> PayloadFuture + Send + Sync>,
}

/// Details passed to a rate limiter's `on_denied`.
#[derive(Debug, Clone, PartialEq)]
pub struct RateLimitDeniedDetails {
    pub window: RateLimitWindow,
    pub limit: f64,
    pub retry_after_seconds: i64,
}

/// `RateLimitHandlers`
#[derive(Clone)]
pub struct RateLimitHandlers {
    pub on_missing_context: Arc<dyn Fn(Request) -> PayloadFuture + Send + Sync>,
    pub on_denied: Arc<dyn Fn(Request, RateLimitDeniedDetails) -> PayloadFuture + Send + Sync>,
}

/// Details passed to the IP limiter's `on_denied`.
#[derive(Debug, Clone, PartialEq)]
pub struct IpRateLimitDeniedDetails {
    pub window: RateLimitWindow,
    pub limit: f64,
    pub retry_after_seconds: i64,
    pub ip: String,
}

/// `IpRateLimitHandlers`
#[derive(Clone)]
pub struct IpRateLimitHandlers {
    pub on_denied: Arc<dyn Fn(Request, IpRateLimitDeniedDetails) -> PayloadFuture + Send + Sync>,
}

/// `sendJsonIfOpen(response, payload)`
pub fn send_json_if_open(res: &Response, payload: ResponsePayload) {
    if !res.completed() {
        res.status(payload.status).json(payload.body);
    }
}

fn read_non_negative_limit_from_env(name: &str, fallback: f64) -> f64 {
    let raw = env::raw(name).map(|s| js_number_str(&s)).unwrap_or(f64::NAN);
    if raw.is_finite() && raw >= 0.0 {
        raw.floor()
    } else {
        fallback
    }
}

/// `readTierRateLimitsFromEnv(prefix, defaults)`: `<prefix>_RPS` / `_RPM` / `_RPD`.
pub fn read_tier_rate_limits_from_env(prefix: &str, defaults: TierRateLimits) -> TierRateLimits {
    TierRateLimits {
        rps: read_non_negative_limit_from_env(&format!("{prefix}_RPS"), defaults.rps),
        rpm: read_non_negative_limit_from_env(&format!("{prefix}_RPM"), defaults.rpm),
        rpd: read_non_negative_limit_from_env(&format!("{prefix}_RPD"), defaults.rpd),
    }
}

/// `extractClientIp(request)`: first `X-Forwarded-For` hop, `X-Real-IP` or
/// `CF-Connecting-IP` when the peer is a trusted proxy; otherwise the peer address.
pub fn extract_client_ip(req: &Request) -> String {
    extract_client_ip_with(req, trust_proxy_headers(req.peer_addr.as_ref()))
}

fn extract_client_ip_with(req: &Request, trusted_proxy: bool) -> String {
    if trusted_proxy {
        if let Some(forwarded) = req.header("x-forwarded-for").filter(|f| !js_trim(f).is_empty()) {
            return js_trim(forwarded.split(',').next().unwrap_or("")).to_string();
        }
        for name in ["x-real-ip", "cf-connecting-ip"] {
            if let Some(v) = req.header(name).map(js_trim).filter(|v| !v.is_empty()) {
                return v.to_string();
            }
        }
    }
    req.ip.clone().filter(|ip| !ip.is_empty()).unwrap_or_else(|| "unknown".to_string())
}

/// `runAuthMiddleware(request, response, next, handlers)`. On success the auth context
/// (`apiKey`, `userId`, `userRole`, `userTokenUsage`, `userTier`, `tierLimits`) is set and
/// true is returned; otherwise the handler's payload is sent and false is returned.
pub async fn run_auth_middleware(req: &Request, res: &Response, handlers: &AuthHandlers) -> bool {
    let raw_api_key = (handlers.extract_api_key)(req);
    let Some(api_key) = normalize_api_key(raw_api_key.as_deref()) else {
        let payload = match raw_api_key.filter(|r| !r.is_empty()) {
            Some(raw) => {
                (handlers.on_invalid_api_key)(
                    req.clone(),
                    InvalidApiKeyDetails { api_key: raw, status_code: 401, error: Some("Invalid API key format.".into()) },
                )
                .await
            }
            None => (handlers.on_missing_api_key)(req.clone()).await,
        };
        send_json_if_open(res, payload);
        return false;
    };

    let validation = match validate_api_key_and_usage(&api_key).await {
        Ok(v) => v,
        Err(error) => {
            let payload = (handlers.on_internal_error)(req.clone(), error).await;
            send_json_if_open(res, payload);
            return false;
        }
    };
    let (true, Some(user), Some(tier_limits)) = (validation.valid, validation.user_data.as_ref(), validation.tier_limits.as_ref()) else {
        let status_code = if validation.limit_reached || validation.error.as_deref().is_some_and(|e| e.contains("limit reached")) { 429 } else { 401 };
        let payload = (handlers.on_invalid_api_key)(req.clone(), InvalidApiKeyDetails { api_key, status_code, error: validation.error.clone() }).await;
        send_json_if_open(res, payload);
        return false;
    };

    let (user_id, role, token_usage, tier) = (user.user_id(), user.role(), user.token_usage(), user.tier());
    let tier_limits = Value::Object(tier_limits.clone());
    req.update_auth(|a| {
        a.api_key = Some(api_key);
        a.user_id = user_id;
        a.user_role = role;
        a.user_token_usage = token_usage;
        a.user_tier = tier;
        a.tier_limits = Some(tier_limits);
    });
    true
}

/// `isValidTierLimits(limits)`: rps / rpm / rpd are finite numbers >= 0.
pub fn tier_rate_limits_from_value(limits: Option<&Value>) -> Option<TierRateLimits> {
    let limits = limits?;
    let read = |k: &str| limits.get(k).and_then(Value::as_f64).filter(|v| v.is_finite() && *v >= 0.0);
    Some(TierRateLimits { rps: read("rps")?, rpm: read("rpm")?, rpd: read("rpd")? })
}

// ---------------------------------------------------------------------------
// Provisional completion slots (see the module docs)
// ---------------------------------------------------------------------------

const WINDOW_RPS_MS: i64 = 1_000;
const WINDOW_RPM_MS: i64 = 60_000;
const WINDOW_RPD_MS: i64 = 86_400_000;
const RESERVATION_SWEEP_INTERVAL_MS: i64 = 60_000;

struct Reservation {
    admitted_at: i64,
    owner: Weak<RequestInner>,
}

#[derive(Default)]
struct ReservationBook {
    by_key: HashMap<String, Vec<Reservation>>,
    last_sweep_at: i64,
}

static RESERVATIONS: Lazy<Mutex<ReservationBook>> = Lazy::new(|| Mutex::new(ReservationBook::default()));

fn prune(entries: &mut Vec<Reservation>, now: i64) {
    entries.retain(|r| r.owner.strong_count() > 0 && now - r.admitted_at < WINDOW_RPD_MS);
}

fn pending_counts(entries: &[Reservation], now: i64) -> SharedRateCounts {
    let mut counts = SharedRateCounts::default();
    for r in entries {
        let age = now - r.admitted_at;
        if age < WINDOW_RPS_MS {
            counts.rps += 1.0;
        }
        if age < WINDOW_RPM_MS {
            counts.rpm += 1.0;
        }
        counts.rpd += 1.0;
    }
    counts
}

fn sweep_reservations(book: &mut ReservationBook, now: i64) {
    if now - book.last_sweep_at < RESERVATION_SWEEP_INTERVAL_MS && now >= book.last_sweep_at {
        return;
    }
    book.by_key.retain(|_, entries| {
        prune(entries, now);
        !entries.is_empty()
    });
    book.last_sweep_at = now;
}

/// Provisional completion slots currently held for a key (live admitted requests).
pub fn pending_completion_reservations(api_key: &str) -> SharedRateCounts {
    let now = now_ms();
    let mut book = RESERVATIONS.lock();
    match book.by_key.get_mut(api_key) {
        Some(entries) => {
            prune(entries, now);
            pending_counts(entries, now)
        }
        None => SharedRateCounts::default(),
    }
}

/// Evaluate `counts + live slots` and, when allowed, take a slot for `req` — atomically.
fn evaluate_and_reserve(api_key: &str, counts: &SharedRateCounts, limits: &TierRateLimits, req: &Request, now: i64) -> crate::modules::rate_limit::RateLimitDecision {
    let mut book = RESERVATIONS.lock();
    sweep_reservations(&mut book, now);
    let entries = book.by_key.entry(api_key.to_string()).or_default();
    prune(entries, now);
    let pending = pending_counts(entries, now);
    let effective = SharedRateCounts { rps: counts.rps + pending.rps, rpm: counts.rpm + pending.rpm, rpd: counts.rpd + pending.rpd };
    let decision = evaluate_completion_rate_limit(&effective, limits, Some(now));
    if decision.allowed {
        entries.push(Reservation { admitted_at: now, owner: Arc::downgrade(&req.0) });
    } else if entries.is_empty() {
        book.by_key.remove(api_key);
    }
    decision
}

/// `runRateLimitMiddleware(request, response, next, _store, handlers)`: per-key
/// completion limits from the auth context. Returns true when the request may proceed.
pub async fn run_rate_limit_middleware(req: &Request, res: &Response, handlers: &RateLimitHandlers) -> bool {
    let api_key = normalize_api_key(req.api_key().as_deref());
    let tier_limits = tier_rate_limits_from_value(req.tier_limits().as_ref());
    let (Some(api_key), Some(tier_limits)) = (api_key, tier_limits) else {
        let payload = (handlers.on_missing_context)(req.clone()).await;
        send_json_if_open(res, payload);
        return false;
    };

    let completion_counts = read_completion_rate_limit_counters(&api_key).await;
    let decision = evaluate_and_reserve(&api_key, &completion_counts, &tier_limits, req, now_ms());
    if let (false, Some(window)) = (decision.allowed, decision.window) {
        let retry_after_seconds = decision.retry_after_seconds.unwrap_or(1);
        res.set_header("Retry-After", &retry_after_seconds.to_string());
        let limit = decision.limit.unwrap_or(match window {
            RateLimitWindow::Rps => tier_limits.rps,
            RateLimitWindow::Rpm => tier_limits.rpm,
            RateLimitWindow::Rpd => tier_limits.rpd,
        });
        let payload = (handlers.on_denied)(req.clone(), RateLimitDeniedDetails { window, limit, retry_after_seconds }).await;
        send_json_if_open(res, payload);
        return false;
    }
    true
}

/// `runIpRateLimitMiddleware(request, response, next, store, limits, handlers)`: atomic
/// check-and-count per client IP. Returns true when the request may proceed.
pub async fn run_ip_rate_limit_middleware(req: &Request, res: &Response, store: &RequestTimestampStore, limits: &TierRateLimits, handlers: &IpRateLimitHandlers) -> bool {
    let ip = extract_client_ip(req);
    let decision = enforce_in_memory_rate_limit(store, &ip, limits, None);
    if let (false, Some(window)) = (decision.allowed, decision.window) {
        let retry_after_seconds = decision.retry_after_seconds.unwrap_or(1);
        res.set_header("Retry-After", &retry_after_seconds.to_string());
        let limit = decision.limit.unwrap_or(match window {
            RateLimitWindow::Rps => limits.rps,
            RateLimitWindow::Rpm => limits.rpm,
            RateLimitWindow::Rpd => limits.rpd,
        });
        let payload = (handlers.on_denied)(req.clone(), IpRateLimitDeniedDetails { window, limit, retry_after_seconds, ip }).await;
        send_json_if_open(res, payload);
        return false;
    }
    true
}

#[cfg(test)]
mod tests;
