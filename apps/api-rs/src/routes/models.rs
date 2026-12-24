//! Port of `apps/api/routes/models.ts`.
//!
//! Model discovery: `GET /v1/models` (plus the OpenAI-compatible aliases
//! `/v1/chat/completions/models` and `/v1/chat/completion/models`), the live SSE feed
//! `GET /v1/models/live` (and its aliases), CORS preflights for all of them, and the
//! admin-only `GET /debug/ip` when `ENABLE_DEBUG_IP_ROUTE=1`. The server mounts the
//! router at `/api`, `/` and `/native/openai`; under `/native/<family>` the listing is
//! narrowed to models that an active provider of that native family serves and
//! truncated to `NATIVE_ROUTE_MODELS_LIMIT` (default 24) unless `?limit=` says otherwise.
//!
//! Without an API key the full catalog (with live provider counts) is returned; with a
//! valid key the catalog is filtered for the key's tier and a set of `X-AnyGPT-*`
//! headers describes what was filtered (`?include_plan=1` adds the public plan).
//!
//! `apply_route_cors_headers`, `apply_response_headers` and `build_models_payload` are
//! shared with the native passthrough routes.
//!
//! Fixes:
//! - A key whose billing-period token budget is used up answers 429 (as the auth
//!   middleware does after its batch-2 fix). The TS tested the message for
//!   `"limit reached"`, which never matched its own `"Token limit (N) reached ..."`
//!   message, so it answered 401.
//! - The live SSE loop stops as soon as the client disconnects (the TS polled until the
//!   next write noticed, rebuilding the payload — including an API-key validation —
//!   every `MODELS_LIVE_POLL_MS` for clients that were already gone).
//! - The "has the catalog changed" signature is kept as a 64-bit hash plus length of the
//!   serialized catalog instead of the whole serialized string.
//! - Success bodies are serialized with `JSON.stringify` number formatting, so a
//!   catalog value such as `1.0` is sent as `1` like the TS did.

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::{json, Map, Value};

use crate::modules::data_manager::{data_manager, DataType};
use crate::modules::error_logger::{log_anyhow_error, log_error};
use crate::modules::middleware_factory::{
    extract_bearer_token, read_tier_rate_limits_from_env, run_auth_middleware, run_ip_rate_limit_middleware, AuthHandlers, IpRateLimitHandlers,
    ResponsePayload,
};
use crate::modules::model_updater::apply_live_provider_counts_to_models_data;
use crate::modules::plan_access::{build_public_plan_payload, filter_models_for_tier};
use crate::modules::rate_limit::{enforce_in_memory_rate_limit, RateLimitWindow, RequestTimestampStore, TierRateLimits};
use crate::modules::token_estimation::js_json_stringify;
use crate::modules::user_data::validate_api_key_and_usage;
use crate::support::compat::{handler, QueryValue, Request, Response, Router};
use crate::support::env;
use crate::support::js::{iso_from_ms, js_number, js_number_str, js_number_to_string, now_iso, now_ms};

static PUBLIC_MODELS_REQUEST_STORE: Lazy<RequestTimestampStore> = Lazy::new(RequestTimestampStore::new);
static ADMIN_MODELS_REQUEST_STORE: Lazy<RequestTimestampStore> = Lazy::new(RequestTimestampStore::new);
static PUBLIC_MODELS_RATE_LIMITS: Lazy<TierRateLimits> =
    Lazy::new(|| read_tier_rate_limits_from_env("PUBLIC_MODELS", TierRateLimits { rps: 10.0, rpm: 120.0, rpd: 5000.0 }));
static ADMIN_ROUTE_RATE_LIMITS: Lazy<TierRateLimits> =
    Lazy::new(|| read_tier_rate_limits_from_env("ADMIN_ROUTE_RATE_LIMIT", TierRateLimits { rps: 10.0, rpm: 300.0, rpd: 5000.0 }));
static DEBUG_IP_ROUTE_ENABLED: Lazy<bool> = Lazy::new(|| env::raw("ENABLE_DEBUG_IP_ROUTE").as_deref() == Some("1"));
static MODELS_LIVE_POLL_MS: Lazy<f64> = Lazy::new(|| env::number("MODELS_LIVE_POLL_MS", 2000.0).max(500.0));
static MODELS_LIVE_HEARTBEAT_MS: Lazy<f64> = Lazy::new(|| env::number("MODELS_LIVE_HEARTBEAT_MS", 15000.0).max(1000.0));
static NATIVE_ROUTE_MODELS_DEFAULT_LIMIT: Lazy<u64> = Lazy::new(|| {
    let raw = env::number("NATIVE_ROUTE_MODELS_LIMIT", 24.0);
    if !raw.is_finite() {
        return 24;
    }
    if raw <= 0.0 {
        return 0;
    }
    raw.floor().max(1.0) as u64
});

pub const DEFAULT_ROUTE_CORS_ALLOW_METHODS: &[&str] = &["GET", "HEAD", "OPTIONS"];
pub const DEFAULT_ROUTE_CORS_ALLOW_HEADERS: &[&str] =
    &["Authorization", "Content-Type", "X-API-Key", "X-Goog-Api-Key", "API-Key", "Anthropic-Version", "Anthropic-Beta"];
pub const DEFAULT_ROUTE_CORS_EXPOSE_HEADERS: &[&str] = &["Cache-Control", "Content-Disposition", "Content-Type", "Retry-After"];
const MODELS_ROUTE_CORS_ALLOW_METHODS: &[&str] = &["GET", "HEAD", "OPTIONS"];
const MODELS_ROUTE_CORS_EXPOSE_HEADERS: &[&str] = &[
    "X-AnyGPT-Availability-Constrained",
    "X-AnyGPT-Availability-Constrained-Only",
    "X-AnyGPT-Availability-Unconstrained-Models",
    "X-AnyGPT-Models-Catalog-State",
    "X-AnyGPT-Models-Filtered",
    "X-AnyGPT-Models-Limit",
    "X-AnyGPT-Models-Truncated",
    "X-AnyGPT-Models-Total-Before-Truncation",
    "X-AnyGPT-Models-Updated-At",
    "X-AnyGPT-Plan",
    "X-AnyGPT-Plan-Included",
    "X-AnyGPT-Provider-Counts-Live",
    "X-AnyGPT-Provider-Counts-Updated-At",
    "X-AnyGPT-Providers-Filtered",
    "X-AnyGPT-Total-Constrained-Models",
    "X-AnyGPT-Total-Models",
    "X-AnyGPT-Total-Providers",
    "X-AnyGPT-Routed-Family",
    "X-AnyGPT-Visible-Constrained-Models",
    "X-AnyGPT-Visible-Models",
    "X-AnyGPT-Visible-Providers",
];

/// `NativeModelsRouteFamily`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NativeModelsRouteFamily {
    Openai,
    Anthropic,
    Gemini,
    Openrouter,
    Deepseek,
    Xai,
}

impl NativeModelsRouteFamily {
    pub fn as_str(&self) -> &'static str {
        match self {
            NativeModelsRouteFamily::Openai => "openai",
            NativeModelsRouteFamily::Anthropic => "anthropic",
            NativeModelsRouteFamily::Gemini => "gemini",
            NativeModelsRouteFamily::Openrouter => "openrouter",
            NativeModelsRouteFamily::Deepseek => "deepseek",
            NativeModelsRouteFamily::Xai => "xai",
        }
    }
}

// ---------------------------------------------------------------------------
// CORS
// ---------------------------------------------------------------------------

fn normalize_cors_header_values(value: Option<&str>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut normalized = Vec::new();
    for entry in value.unwrap_or("").split(',') {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !seen.insert(trimmed.to_lowercase()) {
            continue;
        }
        normalized.push(trimmed.to_string());
    }
    normalized
}

/// `applyRouteCorsHeaders(request, response, { allowMethods, exposeHeaders })`: echoes
/// the request origin (or `*`) and the requested headers (or the default allow list).
pub fn apply_route_cors_headers(req: &Request, res: &Response, allow_methods: &[&str], expose_headers: &[&str]) {
    let origin = req.header("origin").map(str::trim).filter(|o| !o.is_empty()).unwrap_or("*");
    let requested_headers = req.header("access-control-request-headers");
    let allow_methods = if allow_methods.is_empty() { DEFAULT_ROUTE_CORS_ALLOW_METHODS } else { allow_methods };
    let allow_headers = normalize_cors_header_values(requested_headers);
    let mut expose: Vec<&str> = DEFAULT_ROUTE_CORS_EXPOSE_HEADERS.to_vec();
    expose.extend_from_slice(expose_headers);
    let expose_headers = normalize_cors_header_values(Some(&expose.join(",")));

    res.set_header("Access-Control-Allow-Origin", origin);
    res.set_header("Vary", "Origin, Access-Control-Request-Headers, Access-Control-Request-Method");
    res.set_header("Access-Control-Allow-Methods", &allow_methods.join(", "));
    let allow = if allow_headers.is_empty() {
        DEFAULT_ROUTE_CORS_ALLOW_HEADERS.join(", ")
    } else {
        allow_headers.join(", ")
    };
    res.set_header("Access-Control-Allow-Headers", &allow);
    if !expose_headers.is_empty() {
        res.set_header("Access-Control-Expose-Headers", &expose_headers.join(", "));
    }
    res.set_header("Access-Control-Max-Age", "86400");
}

/// `applyResponseHeaders(response, headers)`
pub fn apply_response_headers(res: &Response, headers: &[(String, String)]) {
    for (name, value) in headers {
        res.set_header(name, value);
    }
}

/// `response.json(body)` for a success body, with `JSON.stringify` number formatting.
pub(crate) fn send_js_json(res: &Response, body: &Value) {
    if res.completed() {
        return;
    }
    res.set_header("Content-Type", "application/json");
    res.end(Some(Bytes::from(js_json_stringify(body))));
}

// ---------------------------------------------------------------------------
// String collation (`String.prototype.localeCompare` with the root ICU collation)
// ---------------------------------------------------------------------------

/// Primary weight group of an ASCII char under the root collation: whitespace,
/// punctuation, symbols, digits, letters (ordered within a group as ICU does for the
/// common ASCII punctuation).
fn collation_primary(c: char) -> (u8, u32) {
    const PUNCT: &str = "_-,;:!?.'\"()[]{}@*/\\&#%`^+<=>|~$";
    if c.is_whitespace() {
        return (0, c as u32);
    }
    if let Some(i) = PUNCT.find(c) {
        return (1, i as u32);
    }
    if c.is_ascii_digit() {
        return (3, c as u32);
    }
    if c.is_alphabetic() {
        return (4, c.to_lowercase().next().unwrap_or(c) as u32);
    }
    if c.is_ascii() {
        return (2, c as u32);
    }
    (5, c as u32)
}

/// `left.localeCompare(right)` approximation: primary (case-insensitive) order first,
/// then lower case before upper case, then code points.
pub(crate) fn locale_compare(left: &str, right: &str) -> std::cmp::Ordering {
    let lk: Vec<(u8, u32)> = left.chars().map(collation_primary).collect();
    let rk: Vec<(u8, u32)> = right.chars().map(collation_primary).collect();
    lk.cmp(&rk)
        .then_with(|| {
            let lt: Vec<bool> = left.chars().map(char::is_uppercase).collect();
            let rt: Vec<bool> = right.chars().map(char::is_uppercase).collect();
            lt.cmp(&rt)
        })
        .then_with(|| left.cmp(right))
}

// ---------------------------------------------------------------------------
// Live counts signature
// ---------------------------------------------------------------------------

struct LiveSignature {
    signature: Option<(u64, usize)>,
    updated_at: String,
}

static LIVE_SIGNATURE: Lazy<Mutex<LiveSignature>> =
    Lazy::new(|| Mutex::new(LiveSignature { signature: None, updated_at: iso_from_ms(0) }));

fn get_stable_live_counts_updated_at(models_data: &Value) -> String {
    let serialized = serde_json::to_string(models_data).unwrap_or_default();
    let mut h = DefaultHasher::new();
    serialized.hash(&mut h);
    let next = (h.finish(), serialized.len());
    let mut st = LIVE_SIGNATURE.lock();
    if st.signature != Some(next) {
        st.signature = Some(next);
        st.updated_at = now_iso();
    }
    st.updated_at.clone()
}

// ---------------------------------------------------------------------------
// Native route family filtering / truncation
// ---------------------------------------------------------------------------

fn canonicalize_native_models_route_family(raw: &str) -> Option<NativeModelsRouteFamily> {
    match raw.trim().to_lowercase().as_str() {
        "openai" => Some(NativeModelsRouteFamily::Openai),
        "anthropic" | "claude" => Some(NativeModelsRouteFamily::Anthropic),
        "gemini" | "google" => Some(NativeModelsRouteFamily::Gemini),
        "openrouter" => Some(NativeModelsRouteFamily::Openrouter),
        "deepseek" => Some(NativeModelsRouteFamily::Deepseek),
        "xai" | "x-ai" => Some(NativeModelsRouteFamily::Xai),
        _ => None,
    }
}

/// `/^\/native\/([^/]+)/i` on the request path.
fn infer_native_models_route_family(path: &str) -> Option<NativeModelsRouteFamily> {
    if !path.get(..8).is_some_and(|p| p.eq_ignore_ascii_case("/native/")) {
        return None;
    }
    let rest = &path[8..];
    let segment = rest.split('/').next().unwrap_or("");
    if segment.is_empty() {
        return None;
    }
    canonicalize_native_models_route_family(segment)
}

fn str_field<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

fn resolve_declared_native_models_route_family(provider: &Value) -> Option<NativeModelsRouteFamily> {
    for key in ["nativeFamily", "nativeProtocol", "native_family", "native_protocol"] {
        let Some(candidate) = str_field(provider, key) else { continue };
        if candidate.trim().is_empty() {
            continue;
        }
        if let Some(f) = canonicalize_native_models_route_family(candidate) {
            return Some(f);
        }
    }
    None
}

/// `String(x)` for the `${provider.id} ${provider.provider_url}` haystack.
fn js_template_str(v: Option<&Value>) -> String {
    match v {
        None => "undefined".into(),
        Some(v) => crate::support::js::js_string(v),
    }
}

fn resolve_provider_native_models_route_family(provider: &Value) -> NativeModelsRouteFamily {
    if let Some(declared) = resolve_declared_native_models_route_family(provider) {
        return declared;
    }
    let haystack = format!("{} {}", js_template_str(provider.get("id")), js_template_str(provider.get("provider_url"))).to_lowercase();
    if haystack.contains("openrouter") {
        return NativeModelsRouteFamily::Openrouter;
    }
    if haystack.contains("deepseek") {
        return NativeModelsRouteFamily::Deepseek;
    }
    if haystack.contains("xai") || haystack.contains("x.ai") || haystack.contains("grok") {
        return NativeModelsRouteFamily::Xai;
    }
    if haystack.contains("anthropic") || haystack.contains("claude") {
        return NativeModelsRouteFamily::Anthropic;
    }
    if haystack.contains("gemini") || haystack.contains("google") || haystack.contains("generativelanguage") || haystack.contains("googleapis") {
        return NativeModelsRouteFamily::Gemini;
    }
    NativeModelsRouteFamily::Openai
}

fn build_native_route_model_variants(model_id: &str) -> Vec<String> {
    let normalized = model_id.trim().to_lowercase();
    if normalized.is_empty() {
        return Vec::new();
    }
    let mut variants = vec![normalized.clone()];
    if let Some(idx) = normalized.rfind('/') {
        let tail = normalized[idx + 1..].to_string();
        if !variants.contains(&tail) {
            variants.push(tail);
        }
    }
    variants
}

fn provider_supports_native_route_model(provider: &Value, model_id: &str) -> bool {
    let wanted: HashSet<String> = build_native_route_model_variants(model_id).into_iter().collect();
    if wanted.is_empty() {
        return false;
    }
    let Some(models) = provider.get("models").and_then(Value::as_object) else { return false };
    models.keys().any(|k| build_native_route_model_variants(k).iter().any(|v| wanted.contains(v)))
}

fn non_empty_string_field(v: &Value, key: &str) -> bool {
    str_field(v, key).is_some_and(|s| !s.trim().is_empty())
}

/// Active providers: not disabled, with an API key and a provider URL.
pub(crate) fn is_active_provider(provider: &Value) -> bool {
    !crate::support::js::truthy(provider.get("disabled")) && non_empty_string_field(provider, "apiKey") && non_empty_string_field(provider, "provider_url")
}

fn filter_models_for_native_route_family(models_data: &Value, providers_data: &Value, family: NativeModelsRouteFamily) -> (Value, usize) {
    let active: Vec<&Value> = providers_data
        .as_array()
        .map(|list| {
            list.iter().filter(|p| is_active_provider(p)).filter(|p| resolve_provider_native_models_route_family(p) == family).collect()
        })
        .unwrap_or_default();
    let source = models_data.get("data").and_then(Value::as_array);
    let filtered: Vec<Value> = source
        .map(|data| {
            data.iter()
                .filter_map(|model| {
                    let id = model.get("id").map(|v| match v {
                        Value::Null => String::new(),
                        Value::String(s) => s.clone(),
                        other => crate::support::js::js_string(other),
                    });
                    let id = id.unwrap_or_default();
                    let count = active.iter().filter(|p| provider_supports_native_route_model(p, &id)).count();
                    if count == 0 {
                        return None;
                    }
                    let mut m = model.as_object().cloned().unwrap_or_default();
                    m.insert("providers".into(), json!(count));
                    Some(Value::Object(m))
                })
                .collect()
        })
        .unwrap_or_default();
    let before = source.map(|d| d.len()).unwrap_or(0);
    let filtered_out = before.saturating_sub(filtered.len());
    let mut out = models_data.as_object().cloned().unwrap_or_default();
    out.insert("data".into(), Value::Array(filtered));
    (Value::Object(out), filtered_out)
}

const NATIVE_ROUTE_MODEL_PRIORITY: &[&str] = &[
    "gpt-5.4",
    "gpt-5-mini",
    "gpt-4.1-mini",
    "gpt-4o-mini",
    "gpt-4.1",
    "gpt-4o",
    "gpt-3.5-turbo",
    "gpt-5-codex",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "anthropic/claude-sonnet-4.5",
    "claude-sonnet-4.5",
    "claude-3.7-sonnet",
    "deepseek-chat",
    "deepseek-reasoner",
    "grok-4",
    "grok-3",
];

static NATIVE_ROUTE_MODEL_PRIORITY_MAP: Lazy<HashMap<&'static str, usize>> =
    Lazy::new(|| NATIVE_ROUTE_MODEL_PRIORITY.iter().enumerate().map(|(i, id)| (*id, i)).collect());

fn normalize_model_capabilities(model: &Value) -> Vec<String> {
    model
        .get("capabilities")
        .and_then(Value::as_array)
        .map(|caps| caps.iter().map(|c| crate::support::js::js_string(c).to_lowercase()).collect())
        .unwrap_or_default()
}

fn get_native_route_model_priority(model_id: &str) -> f64 {
    for variant in build_native_route_model_variants(model_id) {
        if let Some(p) = NATIVE_ROUTE_MODEL_PRIORITY_MAP.get(variant.as_str()) {
            return *p as f64;
        }
    }
    f64::INFINITY
}

fn js_or_zero(v: Option<&Value>) -> f64 {
    let n = v.map(js_number).unwrap_or(f64::NAN);
    if n.is_nan() {
        0.0
    } else {
        n
    }
}

fn model_id_string(model: &Value) -> String {
    match model.get("id") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => crate::support::js::js_string(other),
    }
}

fn cmp_f64(a: f64, b: f64) -> std::cmp::Ordering {
    a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal)
}

fn compare_native_route_models(left: &Value, right: &Value) -> std::cmp::Ordering {
    let left_id = model_id_string(left);
    let right_id = model_id_string(right);
    let lp = get_native_route_model_priority(&left_id);
    let rp = get_native_route_model_priority(&right_id);
    if lp != rp {
        return cmp_f64(lp, rp);
    }
    let lc = normalize_model_capabilities(left);
    let rc = normalize_model_capabilities(right);
    let has = |caps: &[String], c: &str| caps.iter().any(|x| x == c);
    let (lt, rt) = (has(&lc, "text"), has(&rc, "text"));
    if lt != rt {
        return rt.cmp(&lt);
    }
    let (ltc, rtc) = (has(&lc, "tool_calling"), has(&rc, "tool_calling"));
    if ltc != rtc {
        return rtc.cmp(&ltc);
    }
    let (lpr, rpr) = (js_or_zero(left.get("providers")), js_or_zero(right.get("providers")));
    if lpr != rpr {
        return cmp_f64(rpr, lpr);
    }
    let (lth, rth) = (js_or_zero(left.get("throughput")), js_or_zero(right.get("throughput")));
    if lth != rth {
        return cmp_f64(rth, lth);
    }
    locale_compare(&left_id, &right_id)
}

fn resolve_native_route_models_limit(req: &Request) -> Option<u64> {
    for key in ["limit", "max_models", "maxModels"] {
        let Some(candidate) = req.query.get(key) else { continue };
        let parsed = match candidate {
            QueryValue::One(s) if s.is_empty() => continue,
            QueryValue::One(s) => js_number_str(s),
            // Number(['a', 'b']) is NaN.
            QueryValue::Many(_) => f64::NAN,
        };
        if !parsed.is_finite() {
            continue;
        }
        if parsed <= 0.0 {
            return None;
        }
        return Some(parsed.floor().max(1.0) as u64);
    }
    let d = *NATIVE_ROUTE_MODELS_DEFAULT_LIMIT;
    (d > 0).then_some(d)
}

struct Truncation {
    models: Value,
    applied_limit: Option<u64>,
    total_before_truncation: usize,
    truncated: bool,
}

fn data_len(models: &Value) -> usize {
    models.get("data").and_then(Value::as_array).map(|d| d.len()).unwrap_or(0)
}

fn truncate_native_route_models(models_data: Value, req: &Request) -> Truncation {
    let total = data_len(&models_data);
    let applied_limit = resolve_native_route_models_limit(req);
    match applied_limit {
        Some(limit) if (total as u64) > limit => {
            let mut data: Vec<Value> = models_data.get("data").and_then(Value::as_array).cloned().unwrap_or_default();
            data.sort_by(compare_native_route_models);
            data.truncate(limit as usize);
            let mut out = models_data.as_object().cloned().unwrap_or_default();
            out.insert("data".into(), Value::Array(data));
            Truncation { models: Value::Object(out), applied_limit, total_before_truncation: total, truncated: true }
        }
        _ => Truncation { models: models_data, applied_limit, total_before_truncation: total, truncated: false },
    }
}

const DEAD_AUDIO_NAMESPACE_ALIASES: &[&str] = &["openai/gpt-audio", "openai/gpt-audio-mini", "openai/gpt-4o-audio-preview"];

fn filter_dead_audio_namespace_aliases(models_data: Value) -> (Value, usize) {
    let Some(data) = models_data.get("data").and_then(Value::as_array) else {
        return (models_data, 0);
    };
    let ids: HashSet<String> = data.iter().filter_map(|m| m.get("id")).filter(|v| crate::support::js::truthy(Some(v))).map(crate::support::js::js_string).collect();
    let filtered: Vec<Value> = data
        .iter()
        .filter(|model| {
            let id = model.get("id").and_then(Value::as_str).unwrap_or("");
            if !DEAD_AUDIO_NAMESPACE_ALIASES.contains(&id) {
                return true;
            }
            let canonical = id.strip_prefix("openai/").unwrap_or(id);
            let has_canonical = ids.contains(canonical);
            // `Number(model.providers || 0)`
            let live = match model.get("providers") {
                Some(v) if crate::support::js::truthy(Some(v)) => js_number(v),
                _ => 0.0,
            };
            // `!(hasCanonical && liveProviders <= 0)`; NaN <= 0 is false.
            !(has_canonical && live <= 0.0)
        })
        .cloned()
        .collect();
    if filtered.len() == data.len() {
        return (models_data, 0);
    }
    let removed = data.len() - filtered.len();
    let mut out = models_data.as_object().cloned().unwrap_or_default();
    out.insert("data".into(), Value::Array(filtered));
    (Value::Object(out), removed)
}

fn query_string_param<'a>(req: &'a Request, key: &str) -> Option<&'a str> {
    match req.query.get(key) {
        Some(QueryValue::One(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn non_empty(s: Option<&str>) -> Option<String> {
    s.filter(|s| !s.is_empty()).map(str::to_string)
}

/// `extractRequestApiKey(request)`: Bearer, `x-api-key`, `api-key`, then the
/// `api_key` / `apiKey` / `x_api_key` query parameters.
fn extract_request_api_key(req: &Request) -> Option<String> {
    let query_key = query_string_param(req, "api_key").or_else(|| query_string_param(req, "apiKey")).or_else(|| query_string_param(req, "x_api_key"));
    extract_bearer_token(req.header("authorization"))
        .or_else(|| non_empty(req.header("x-api-key")))
        .or_else(|| non_empty(req.header("api-key")))
        .or_else(|| non_empty(query_key))
}

/// Result of [`build_models_payload`] (`PreparedModelsPayload`).
#[derive(Debug, Clone)]
pub enum PreparedModelsPayload {
    Ok { body: Value, headers: Vec<(String, String)>, serialized: String },
    Err { status_code: u16, body: Value, headers: Vec<(String, String)> },
}

impl PreparedModelsPayload {
    pub fn headers(&self) -> &[(String, String)] {
        match self {
            PreparedModelsPayload::Ok { headers, .. } | PreparedModelsPayload::Err { headers, .. } => headers,
        }
    }
}

fn provider_sum(models: &Value) -> f64 {
    models
        .get("data")
        .and_then(Value::as_array)
        .map(|d| d.iter().map(|m| m.get("providers").and_then(Value::as_f64).unwrap_or(0.0)).sum())
        .unwrap_or(0.0)
}

fn constrained_count(models: &Value) -> usize {
    models
        .get("data")
        .and_then(Value::as_array)
        .map(|d| {
            d.iter()
                .filter(|m| {
                    let availability = m.get("availability");
                    let blocked = availability.and_then(|a| a.get("capability_blocked")).and_then(Value::as_array).map(|a| a.len()).unwrap_or(0);
                    let skips = match availability.and_then(|a| a.get("capability_skips")) {
                        Some(Value::Object(o)) => o.len(),
                        Some(Value::Array(a)) => a.len(),
                        _ => 0,
                    };
                    blocked > 0 || skips > 0
                })
                .count()
        })
        .unwrap_or(0)
}

fn with_live_fields(models: &Value, updated_at: &str) -> Map<String, Value> {
    let mut body = models.as_object().cloned().unwrap_or_default();
    body.insert("provider_counts_live".into(), json!(true));
    body.insert("provider_counts_updated_at".into(), json!(updated_at));
    body
}

/// `buildModelsPayload(request)`: the catalog and response headers for this request
/// (public, or tier-filtered for a valid key). Errors when the models file can't load.
pub async fn build_models_payload(req: &Request) -> anyhow::Result<PreparedModelsPayload> {
    let (models_snapshot, providers_data) = tokio::join!(data_manager().load(DataType::Models), data_manager().load(DataType::Providers));
    if !models_snapshot.get("data").is_some_and(Value::is_array) {
        anyhow::bail!("Failed to load models data.");
    }
    let empty = json!([]);
    let providers: &Value = if providers_data.is_array() { &providers_data } else { &empty };
    let models_data = apply_live_provider_counts_to_models_data(&models_snapshot, providers, now_ms());
    let native_route_family = infer_native_models_route_family(&req.path);
    let (route_raw, native_filtered_out) = match native_route_family {
        Some(f) => {
            let (m, n) = filter_models_for_native_route_family(&models_data, providers, f);
            (m, Some(n))
        }
        None => (models_data.clone(), None),
    };
    let (route_family_models, dead_alias_removed) = filter_dead_audio_namespace_aliases(route_raw);
    let route_models_filtered = native_filtered_out.is_some_and(|n| n > 0) || dead_alias_removed > 0;
    let live_counts_updated_at = get_stable_live_counts_updated_at(&models_data);
    let api_key = extract_request_api_key(req);
    let include_plan = query_string_param(req, "include_plan") == Some("1") || query_string_param(req, "includePlan") == Some("1");

    let Some(api_key) = api_key else {
        let truncation = native_route_family.map(|_| truncate_native_route_models(route_family_models.clone(), req));
        let (scoped, truncated, limit, total_before) = match truncation {
            Some(t) => (t.models, t.truncated, t.applied_limit, t.total_before_truncation),
            None => {
                let n = data_len(&route_family_models);
                (route_family_models, false, None, n)
            }
        };
        let body = Value::Object(with_live_fields(&scoped, &live_counts_updated_at));
        let mut headers: Vec<(String, String)> = vec![
            ("Cache-Control".into(), "private, no-store".into()),
            ("X-AnyGPT-Provider-Counts-Live".into(), "1".into()),
            ("X-AnyGPT-Provider-Counts-Updated-At".into(), live_counts_updated_at.clone()),
            ("X-AnyGPT-Models-Filtered".into(), if route_models_filtered { "1" } else { "0" }.into()),
            ("X-AnyGPT-Models-Truncated".into(), if truncated { "1" } else { "0" }.into()),
        ];
        if let Some(f) = native_route_family {
            headers.push(("X-AnyGPT-Routed-Family".into(), f.as_str().into()));
        }
        if let Some(l) = limit {
            headers.push(("X-AnyGPT-Models-Limit".into(), l.to_string()));
        }
        if truncated {
            headers.push(("X-AnyGPT-Models-Total-Before-Truncation".into(), total_before.to_string()));
        }
        let serialized = js_json_stringify(&body);
        return Ok(PreparedModelsPayload::Ok { body, headers, serialized });
    };

    let validation = validate_api_key_and_usage(&api_key).await?;
    let (true, Some(user), Some(tier)) = (validation.valid, validation.user_data.as_ref(), validation.tier_limits.as_ref()) else {
        let limit_reached = validation.limit_reached || validation.error.as_deref().is_some_and(|e| e.contains("limit reached"));
        let status_code = if limit_reached { 429 } else { 401 };
        return Ok(PreparedModelsPayload::Err {
            status_code,
            body: json!({
                "error": if status_code == 429 { "Rate limit exceeded" } else { "Unauthorized" },
                "message": validation.error.clone().unwrap_or_else(|| "Invalid API key.".into()),
                "timestamp": now_iso(),
            }),
            headers: Vec::new(),
        });
    };

    let tier_id = match user.get("tier") {
        Some(Value::String(s)) => s.clone(),
        Some(v) => crate::support::js::js_string(v),
        None => "undefined".into(),
    };
    let tier_value = Value::Object(tier.clone());
    let filtered_untruncated = filter_models_for_tier(&route_family_models, Some(&tier_value));
    let truncation = native_route_family.map(|_| truncate_native_route_models(filtered_untruncated.clone(), req));
    let (filtered, truncated, limit, total_before) = match truncation {
        Some(t) => (t.models, t.truncated, t.applied_limit, t.total_before_truncation),
        None => {
            let n = data_len(&filtered_untruncated);
            (filtered_untruncated.clone(), false, None, n)
        }
    };
    let visible_model_count = data_len(&filtered);
    let total_model_count = if filtered_untruncated.get("data").is_some_and(Value::is_array) { data_len(&filtered_untruncated) } else { visible_model_count };
    let catalog_updated_at = filtered.get("updated_at").and_then(Value::as_str).unwrap_or("").to_string();
    let visible_provider_count = provider_sum(&filtered);
    let total_provider_count = provider_sum(&filtered_untruncated);
    let constrained_visible = constrained_count(&filtered);
    let constrained_total = constrained_count(&filtered_untruncated);
    let flag = |b: bool| if b { "1".to_string() } else { "0".to_string() };

    let mut headers: Vec<(String, String)> = vec![
        ("Cache-Control".into(), "private, no-store".into()),
        ("X-AnyGPT-Provider-Counts-Live".into(), "1".into()),
        ("X-AnyGPT-Provider-Counts-Updated-At".into(), live_counts_updated_at.clone()),
        ("X-AnyGPT-Plan".into(), tier_id.clone()),
        ("X-AnyGPT-Visible-Models".into(), visible_model_count.to_string()),
        ("X-AnyGPT-Total-Models".into(), total_model_count.to_string()),
        ("X-AnyGPT-Visible-Providers".into(), js_number_to_string(visible_provider_count)),
        ("X-AnyGPT-Total-Providers".into(), js_number_to_string(total_provider_count)),
        ("X-AnyGPT-Visible-Constrained-Models".into(), constrained_visible.to_string()),
        ("X-AnyGPT-Total-Constrained-Models".into(), constrained_total.to_string()),
        ("X-AnyGPT-Models-Filtered".into(), flag(!(visible_model_count == total_model_count && !route_models_filtered))),
        ("X-AnyGPT-Models-Truncated".into(), flag(truncated)),
        ("X-AnyGPT-Providers-Filtered".into(), flag(visible_provider_count != total_provider_count)),
        ("X-AnyGPT-Availability-Constrained".into(), flag(constrained_visible > 0)),
        ("X-AnyGPT-Availability-Constrained-Only".into(), flag(visible_model_count > 0 && visible_model_count == constrained_visible)),
        ("X-AnyGPT-Availability-Unconstrained-Models".into(), visible_model_count.saturating_sub(constrained_visible).to_string()),
        ("X-AnyGPT-Plan-Included".into(), flag(include_plan)),
    ];
    if let Some(f) = native_route_family {
        headers.push(("X-AnyGPT-Routed-Family".into(), f.as_str().into()));
    }
    if let Some(l) = limit {
        headers.push(("X-AnyGPT-Models-Limit".into(), l.to_string()));
    }
    if truncated {
        headers.push(("X-AnyGPT-Models-Total-Before-Truncation".into(), total_before.to_string()));
    }
    if !catalog_updated_at.is_empty() {
        headers.push(("X-AnyGPT-Models-Updated-At".into(), catalog_updated_at.clone()));
    }
    let catalog_state = if catalog_updated_at.is_empty() {
        "missing-updated-at"
    } else if visible_model_count == 0 {
        "empty"
    } else if constrained_visible > 0 {
        "availability-constrained"
    } else if route_models_filtered || visible_model_count < total_model_count || visible_provider_count < total_provider_count {
        "filtered"
    } else {
        "fresh"
    };
    headers.push(("X-AnyGPT-Models-Catalog-State".into(), catalog_state.into()));

    let mut body = with_live_fields(&filtered, &live_counts_updated_at);
    if include_plan {
        body.insert("plan".into(), build_public_plan_payload(&tier_id, Some(&tier_value), Some(visible_model_count as f64)));
    }
    let body = Value::Object(body);
    let serialized = js_json_stringify(&body);
    Ok(PreparedModelsPayload::Ok { body, headers, serialized })
}

// ---------------------------------------------------------------------------
// Middleware
// ---------------------------------------------------------------------------

fn public_models_rate_limit_handlers() -> IpRateLimitHandlers {
    IpRateLimitHandlers {
        on_denied: Arc::new(|_req, details| {
            Box::pin(async move {
                ResponsePayload::new(
                    429,
                    json!({
                        "error": "Rate limit exceeded",
                        "message": format!(
                            "Public models route limit exceeded ({} {}).",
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

fn models_cors_middleware() -> crate::support::compat::Handler {
    handler(|req, res| async move {
        apply_route_cors_headers(&req, &res, MODELS_ROUTE_CORS_ALLOW_METHODS, MODELS_ROUTE_CORS_EXPOSE_HEADERS);
        Ok(())
    })
}

fn send_models_preflight() -> crate::support::compat::Handler {
    handler(|req, res| async move {
        apply_route_cors_headers(&req, &res, MODELS_ROUTE_CORS_ALLOW_METHODS, MODELS_ROUTE_CORS_EXPOSE_HEADERS);
        res.status(204).end_empty();
        Ok(())
    })
}

fn public_models_rate_limit_middleware() -> crate::support::compat::Handler {
    let handlers = public_models_rate_limit_handlers();
    handler(move |req, res| {
        let handlers = handlers.clone();
        async move {
            run_ip_rate_limit_middleware(&req, &res, &PUBLIC_MODELS_REQUEST_STORE, &PUBLIC_MODELS_RATE_LIMITS, &handlers).await;
            Ok(())
        }
    })
}

fn admin_auth_handlers() -> AuthHandlers {
    AuthHandlers {
        extract_api_key: Arc::new(|req: &Request| {
            extract_bearer_token(req.header("authorization")).or_else(|| req.header("x-api-key").map(str::to_string)).or_else(|| req.header("api-key").map(str::to_string))
        }),
        on_missing_api_key: Arc::new(|req| {
            Box::pin(async move {
                log_error(&json!({"message": "Unauthorized: Missing admin API key for models admin route", "requestPath": req.path}), Some(&req));
                ResponsePayload::new(401, json!({"error": "Unauthorized", "message": "Admin API key required.", "timestamp": now_iso()}))
            })
        }),
        on_invalid_api_key: Arc::new(|req, details| {
            Box::pin(async move {
                let err = details.error.clone().filter(|e| !e.is_empty());
                log_error(
                    &json!({
                        "message": format!("Unauthorized: {} for models admin route", err.clone().unwrap_or_else(|| "Invalid API key".into())),
                        "requestPath": req.path,
                    }),
                    Some(&req),
                );
                ResponsePayload::new(
                    details.status_code,
                    json!({"error": "Unauthorized", "message": err.unwrap_or_else(|| "Invalid API key.".into()), "timestamp": now_iso()}),
                )
            })
        }),
        on_internal_error: Arc::new(|req, error| {
            Box::pin(async move {
                log_anyhow_error(&error, Some(&req));
                ResponsePayload::new(
                    500,
                    json!({"error": "Internal Server Error", "reference": "Authentication failed for models admin route.", "timestamp": now_iso()}),
                )
            })
        }),
    }
}

/// `adminRouteSecurityMiddleware`: admin key + per-key admin route limits.
fn admin_route_security_middleware() -> crate::support::compat::Handler {
    let auth = admin_auth_handlers();
    handler(move |req, res| {
        let auth = auth.clone();
        async move {
            if !run_auth_middleware(&req, &res, &auth).await {
                return Ok(());
            }
            let api_key = req.api_key();
            let role = req.user_role();
            if api_key.is_none() || role.as_deref() != Some("admin") {
                if api_key.is_some() {
                    log_error(
                        &json!({"message": "Forbidden: Admin access required for models admin route", "requestPath": req.path, "userRole": role}),
                        Some(&req),
                    );
                }
                if !res.completed() {
                    res.status(403).json(json!({"error": "Forbidden", "message": "Admin access required.", "timestamp": now_iso()}));
                }
                return Ok(());
            }
            let rate_key = api_key.or_else(|| req.user_id()).unwrap_or_else(|| "admin-route".into());
            let limits = *ADMIN_ROUTE_RATE_LIMITS;
            let decision = enforce_in_memory_rate_limit(&ADMIN_MODELS_REQUEST_STORE, &rate_key, &limits, None);
            if let (false, Some(window)) = (decision.allowed, decision.window) {
                let retry_after_seconds = decision.retry_after_seconds.unwrap_or(1);
                res.set_header("Retry-After", &retry_after_seconds.to_string());
                let limit = decision.limit.unwrap_or(match window {
                    RateLimitWindow::Rps => limits.rps,
                    RateLimitWindow::Rpm => limits.rpm,
                    RateLimitWindow::Rpd => limits.rpd,
                });
                let w = window.as_str().to_uppercase();
                log_error(
                    &json!({
                        "message": format!("Rate limit exceeded for protected models route ({w})."),
                        "requestPath": req.path,
                        "rateLimitWindow": window.as_str(),
                        "rateLimitLimit": limit,
                        "retryAfterSeconds": retry_after_seconds,
                    }),
                    Some(&req),
                );
                if !res.completed() {
                    res.status(429).json(json!({
                        "error": "Rate limit exceeded",
                        "message": format!("Admin route limit exceeded ({} {w}).", js_number_to_string(limit)),
                        "retry_after_seconds": retry_after_seconds,
                        "timestamp": now_iso(),
                    }));
                }
            }
            Ok(())
        }
    })
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

fn send_failure(req: &Request, res: &Response, error: &anyhow::Error, log: &str, reference: &str) {
    log_anyhow_error(error, Some(req));
    tracing::error!("{log}: {error:#}");
    if !res.completed() {
        res.status(500).json(json!({"error": "Internal Server Error", "reference": reference, "timestamp": now_iso()}));
    } else {
        tracing::warn!("[GET /models] Response already completed, could not send 500 JSON error.");
    }
}

/// `sendModelsResponse(request, response)`
pub async fn send_models_response(req: &Request, res: &Response) {
    match build_models_payload(req).await {
        Ok(payload) => {
            apply_response_headers(res, payload.headers());
            match payload {
                PreparedModelsPayload::Ok { serialized, .. } => {
                    if !res.completed() {
                        res.set_header("Content-Type", "application/json");
                        res.end(Some(Bytes::from(serialized)));
                    }
                }
                PreparedModelsPayload::Err { status_code, body, .. } => {
                    res.status(status_code).json(body);
                }
            }
        }
        Err(e) => send_failure(req, res, &e, "Error serving models.json", "Failed to load models data."),
    }
}

fn sse_event(event: &str, data: &str) -> Bytes {
    Bytes::from(format!("event: {event}\ndata: {data}\n\n"))
}

async fn sleep_or_closed(res: &Response, ms: u64) -> bool {
    tokio::select! {
        _ = tokio::time::sleep(Duration::from_millis(ms)) => true,
        _ = res.closed() => false,
    }
}

/// `sendModelsLiveSseResponse(request, response)`: `event: models` with the catalog,
/// again whenever it changes (polled every `MODELS_LIVE_POLL_MS`), and a heartbeat
/// comment every `MODELS_LIVE_HEARTBEAT_MS` without changes.
pub async fn send_models_live_sse_response(req: &Request, res: &Response) {
    let initial = match build_models_payload(req).await {
        Ok(p) => p,
        Err(e) => return send_failure(req, res, &e, "Error serving live models SSE", "Failed to stream live models data."),
    };
    apply_response_headers(res, initial.headers());
    let mut last_serialized = match initial {
        PreparedModelsPayload::Err { status_code, body, .. } => {
            res.status(status_code).json(body);
            return;
        }
        PreparedModelsPayload::Ok { serialized, .. } => serialized,
    };
    res.status(200);
    res.set_header("Content-Type", "text/event-stream; charset=utf-8");
    res.set_header("Cache-Control", "no-store, no-transform");
    res.set_header("Connection", "keep-alive");
    res.set_header("X-Accel-Buffering", "no");
    let mut last_heartbeat_at = now_ms();
    if !res.write(sse_event("models", &last_serialized)).await {
        return;
    }
    let poll_ms = *MODELS_LIVE_POLL_MS as u64;
    let heartbeat_ms = *MODELS_LIVE_HEARTBEAT_MS;
    while !res.completed() && !res.is_client_closed() {
        if !sleep_or_closed(res, poll_ms).await || res.completed() {
            break;
        }
        let next = match build_models_payload(req).await {
            Ok(p) => p,
            Err(e) => {
                log_anyhow_error(&e, Some(req));
                if !res.completed() {
                    let body = json!({
                        "error": "Internal Server Error",
                        "reference": "Failed to stream live models data.",
                        "timestamp": now_iso(),
                    });
                    res.write(sse_event("error", &js_json_stringify(&body))).await;
                    res.end_empty();
                }
                return;
            }
        };
        match next {
            PreparedModelsPayload::Err { body, .. } => {
                res.write(sse_event("error", &js_json_stringify(&body))).await;
                res.end_empty();
                return;
            }
            PreparedModelsPayload::Ok { serialized, .. } => {
                if serialized != last_serialized {
                    last_heartbeat_at = now_ms();
                    if !res.write(sse_event("models", &serialized)).await {
                        return;
                    }
                    last_serialized = serialized;
                    continue;
                }
                if (now_ms() - last_heartbeat_at) as f64 >= heartbeat_ms {
                    last_heartbeat_at = now_ms();
                    if !res.write(Bytes::from(format!(": heartbeat {}\n\n", iso_from_ms(last_heartbeat_at)))).await {
                        return;
                    }
                }
            }
        }
    }
}

/// `modelsRouter`
pub fn models_router() -> Router {
    let mut router = Router::new();
    if *DEBUG_IP_ROUTE_ENABLED {
        router.get(
            "/debug/ip",
            vec![
                admin_route_security_middleware(),
                handler(|req, res| async move {
                    res.set_header("Cache-Control", "no-store");
                    let mut body = Map::new();
                    if let Some(ip) = &req.ip {
                        body.insert("ip".into(), json!(ip));
                    }
                    for (key, header) in [("xForwardedFor", "x-forwarded-for"), ("xRealIp", "x-real-ip"), ("cfConnectingIp", "cf-connecting-ip"), ("forwarded", "forwarded")] {
                        if let Some(v) = req.header(header) {
                            body.insert(key.into(), json!(v));
                        }
                    }
                    body.insert("timestamp".into(), json!(now_iso()));
                    res.json(Value::Object(body));
                    Ok(())
                }),
            ],
        );
    }

    for path in [
        "/v1/models",
        "/v1/models/live",
        "/v1/chat/completions/models",
        "/v1/chat/completion/models",
        "/v1/chat/completions/models/live",
        "/v1/chat/completion/models/live",
    ] {
        router.options(path, vec![send_models_preflight()]);
    }

    let list = || {
        handler(|req, res| async move {
            send_models_response(&req, &res).await;
            Ok(())
        })
    };
    let live = || {
        handler(|req, res| async move {
            send_models_live_sse_response(&req, &res).await;
            Ok(())
        })
    };
    router.get("/v1/models", vec![models_cors_middleware(), public_models_rate_limit_middleware(), list()]);
    router.get("/v1/models/live", vec![models_cors_middleware(), public_models_rate_limit_middleware(), live()]);
    router.get("/v1/chat/completions/models", vec![models_cors_middleware(), public_models_rate_limit_middleware(), list()]);
    router.get("/v1/chat/completion/models", vec![models_cors_middleware(), public_models_rate_limit_middleware(), list()]);
    router.get("/v1/chat/completions/models/live", vec![models_cors_middleware(), public_models_rate_limit_middleware(), live()]);
    router.get("/v1/chat/completion/models/live", vec![models_cors_middleware(), public_models_rate_limit_middleware(), live()]);
    router
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_family_inference() {
        assert_eq!(infer_native_models_route_family("/native/openai/v1/models"), Some(NativeModelsRouteFamily::Openai));
        assert_eq!(infer_native_models_route_family("/NATIVE/Claude/v1/models"), Some(NativeModelsRouteFamily::Anthropic));
        assert_eq!(infer_native_models_route_family("/native/x-ai"), Some(NativeModelsRouteFamily::Xai));
        assert_eq!(infer_native_models_route_family("/native/unknown/v1"), None);
        assert_eq!(infer_native_models_route_family("/v1/models"), None);
        assert_eq!(infer_native_models_route_family("/native/"), None);
    }

    #[test]
    fn provider_family_resolution() {
        assert_eq!(resolve_provider_native_models_route_family(&json!({"id": "x", "provider_url": "https://api.anthropic.com"})), NativeModelsRouteFamily::Anthropic);
        assert_eq!(resolve_provider_native_models_route_family(&json!({"id": "grok", "provider_url": "https://x"})), NativeModelsRouteFamily::Xai);
        assert_eq!(resolve_provider_native_models_route_family(&json!({"id": "a", "provider_url": "https://b", "native_family": "google"})), NativeModelsRouteFamily::Gemini);
        assert_eq!(resolve_provider_native_models_route_family(&json!({"id": "mock", "provider_url": "http://localhost"})), NativeModelsRouteFamily::Openai);
    }

    #[test]
    fn model_variants_and_support() {
        assert_eq!(build_native_route_model_variants(" OpenAI/GPT-4o "), vec!["openai/gpt-4o", "gpt-4o"]);
        let p = json!({"models": {"openai/gpt-4o": {}}});
        assert!(provider_supports_native_route_model(&p, "gpt-4o"));
        assert!(provider_supports_native_route_model(&p, "x/gpt-4o"));
        assert!(!provider_supports_native_route_model(&p, "gpt-4"));
    }

    #[test]
    fn cors_header_normalization() {
        assert_eq!(normalize_cors_header_values(Some("a, B ,b,, c")), vec!["a", "B", "c"]);
        assert!(normalize_cors_header_values(None).is_empty());
    }

    #[test]
    fn native_model_ordering() {
        let mut models = [
            json!({"id": "zeta", "capabilities": ["text"]}),
            json!({"id": "gpt-4o"}),
            json!({"id": "alpha", "capabilities": ["text", "tool_calling"], "providers": 1}),
            json!({"id": "beta", "capabilities": ["text", "tool_calling"], "providers": 3}),
            json!({"id": "openai/gpt-5.4"}),
        ];
        models.sort_by(compare_native_route_models);
        let ids: Vec<&str> = models.iter().map(|m| m["id"].as_str().unwrap()).collect();
        assert_eq!(ids, vec!["openai/gpt-5.4", "gpt-4o", "beta", "alpha", "zeta"]);
    }

    #[test]
    fn dead_audio_aliases_are_dropped_only_with_canonical_and_no_providers() {
        let data = json!({"data": [
            {"id": "gpt-audio", "providers": 2},
            {"id": "openai/gpt-audio", "providers": 0},
            {"id": "openai/gpt-audio-mini", "providers": 0},
            {"id": "openai/gpt-4o-audio-preview", "providers": 1},
            {"id": "gpt-4o-audio-preview"}
        ]});
        let (out, removed) = filter_dead_audio_namespace_aliases(data);
        assert_eq!(removed, 1);
        let ids: Vec<&str> = out["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
        assert_eq!(ids, vec!["gpt-audio", "openai/gpt-audio-mini", "openai/gpt-4o-audio-preview", "gpt-4o-audio-preview"]);
    }

    #[test]
    fn locale_compare_basics() {
        use std::cmp::Ordering::*;
        assert_eq!(locale_compare("a", "B"), Less);
        assert_eq!(locale_compare("a", "A"), Less);
        assert_eq!(locale_compare("a_b", "a-b"), Less);
        assert_eq!(locale_compare("a-1", "a1"), Less);
        assert_eq!(locale_compare("abc", "abc"), Equal);
        assert_eq!(locale_compare("gpt-4", "gpt-4o"), Less);
    }
}
