//! Port of `apps/api/modules/errorClassification.ts`.
//!
//! Shared error classification utilities: string classifiers over provider error
//! messages/objects (rate limit, quota, credentials, model access, tool support, ...),
//! plus retry-after / rate-limit extraction from error text.
//!
//! Every classifier takes the error as a `serde_json::Value` (the TS took `any`):
//! a JSON string is treated like a JS string error, a JSON object like an error object
//! (`message`, `code`, `status`, `statusCode`, `response.status`, `errorDetails.*`, ...).
//! Use [`anyhow_to_value`] / [`DetailedError`] to classify Rust errors.
//!
//! The TS file repeats many `message.includes(...)` terms dozens of times; the needle
//! lists below are the de-duplicated union of each OR-chain (identical results, since
//! `a || a` is `a`). Dead expression statements in the TS (after a stray `;` inside
//! `isProviderAuthConfigurationError`) had no effect and are not reproduced.
//!
//! Fixes:
//! - The retry/rate-limit regexes run on the linear-time `regex` engine, so very long
//!   provider messages can no longer trigger super-linear backtracking (ReDoS).
//! - JS `\d`/`\b` are ASCII; the Rust patterns use `[0-9]` and ASCII word boundaries so
//!   non-ASCII digits/letters behave exactly as in the TS.

use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{Map, Value};

use crate::modules::url_guards::contains_open_ai_api_key_help_link;
use crate::support::js::{js_number, js_string, truthy};

// ---------------------------------------------------------------------------
// Rust error <-> JSON error bridge
// ---------------------------------------------------------------------------

/// An error carrying extra JS-style fields (`status`, `code`, `errorDetails`, ...).
/// Return it (inside `anyhow::Error`) from code that the TS threw `Object.assign(new
/// Error(msg), {...})` from; classifiers and the error logger read the fields.
#[derive(Debug, Clone)]
pub struct DetailedError {
    pub message: String,
    pub fields: Map<String, Value>,
}

impl DetailedError {
    pub fn new(message: impl Into<String>) -> Self {
        Self { message: message.into(), fields: Map::new() }
    }
    pub fn with(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.fields.insert(key.to_string(), value.into());
        self
    }
    /// JSON view: `{ name: "Error", message, ...fields }`.
    pub fn to_value(&self) -> Value {
        let mut m = Map::new();
        m.insert("name".into(), Value::String("Error".into()));
        m.insert("message".into(), Value::String(self.message.clone()));
        for (k, v) in &self.fields {
            if k != "message" {
                m.insert(k.clone(), v.clone());
            }
        }
        Value::Object(m)
    }
}

impl std::fmt::Display for DetailedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for DetailedError {}

/// JSON view of an `anyhow::Error`, as the classifiers expect it: a [`DetailedError`]
/// keeps its fields; any other error becomes `{ name: "Error", message }` (the top-level
/// message, like JS `error.message`), with `cause` set to the next error in the chain.
pub fn anyhow_to_value(err: &anyhow::Error) -> Value {
    if let Some(d) = err.downcast_ref::<DetailedError>() {
        return d.to_value();
    }
    let mut m = Map::new();
    m.insert("name".into(), Value::String("Error".into()));
    m.insert("message".into(), Value::String(err.to_string()));
    if let Some(cause) = err.chain().nth(1) {
        let mut c = Map::new();
        c.insert("message".into(), Value::String(cause.to_string()));
        m.insert("cause".into(), Value::Object(c));
    }
    Value::Object(m)
}

// ---------------------------------------------------------------------------
// JS-semantics helpers
// ---------------------------------------------------------------------------

/// `error?.a?.b?.c` (only objects are traversed; `"str"?.x` is undefined).
fn get<'a>(v: &'a Value, path: &[&str]) -> Option<&'a Value> {
    let mut cur = v;
    for seg in path {
        cur = cur.as_object()?.get(*seg)?;
    }
    Some(cur)
}

/// First truthy value of `a || b || ...` (an empty path is the error itself).
fn first_truthy<'a>(v: &'a Value, paths: &[&[&str]]) -> Option<&'a Value> {
    paths.iter().filter_map(|p| get(v, p)).find(|x| truthy(Some(x)))
}

/// `String(a || b || '')`
fn str_of(v: &Value, paths: &[&[&str]]) -> String {
    first_truthy(v, paths).map(js_string).unwrap_or_default()
}

/// `Number(a || b || 0)`
fn num_of(v: &Value, paths: &[&[&str]]) -> f64 {
    first_truthy(v, paths).map(js_number).unwrap_or(0.0)
}

/// `String(error?.message || error || '').toLowerCase()`
fn message_lower(error: &Value) -> String {
    str_of(error, &[&["message"], &[]]).to_lowercase()
}

fn any_in(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

fn flag(v: &Value, path: &[&str]) -> bool {
    truthy(get(v, path))
}

// ---------------------------------------------------------------------------
// Rate-limit / Quota
// ---------------------------------------------------------------------------

const PROVIDER_CREDENTIAL_NAMES: &[&str] = &["openrouter", "openai"];

pub fn is_rate_limit_or_quota_error(error: &Value) -> bool {
    let message = message_lower(error);
    let code = str_of(error, &[&["code"], &["errorDetails", "code"]]).to_lowercase();
    let status = num_of(error, &[&["status"], &["statusCode"], &["response", "status"], &["errorDetails", "statusCode"]]);
    let provider_context = [
        &["providerId"][..],
        &["provider"],
        &["providerName"],
        &["errorDetails", "providerId"],
        &["errorDetails", "provider"],
        &["errorDetails", "providerName"],
        &["modelId"],
        &["errorDetails", "modelId"],
    ]
    .iter()
    .map(|p| str_of(error, &[p]).to_lowercase())
    .collect::<Vec<_>>()
    .join(" ");
    // (The TS early-return on "nothing to inspect" never fires: the joined provider
    // context always contains separators. Without signals every check below is false.)

    let msg_any = |needles: &[&str]| any_in(&message, needles);
    let status_is = |s: &[f64]| s.contains(&status);

    let memory_pressure_like = code == "memory_pressure" || msg_any(RL_MEMORY_PRESSURE);
    let provider_retry_churn_like = msg_any(RL_PROVIDER_RETRY_CHURN);
    let provider_credential_drift_like = PROVIDER_CREDENTIAL_NAMES.iter().any(|name| {
        let tagged = message.contains(name) || provider_context.contains(name);
        tagged && (msg_any(RL_PROVIDER_CREDENTIAL_DRIFT) || status_is(&[401.0, 402.0]))
    });
    let upstream_auth_or_governance_drift_like = provider_credential_drift_like
        || msg_any(RL_UPSTREAM_AUTH_GOVERNANCE)
        || code == "key_invalid"
        || code == "econnrefused"
        || status_is(&[401.0, 403.0])
        || (PROVIDER_CREDENTIAL_NAMES.iter().any(|n| message.contains(n))
            && (status_is(&[401.0, 402.0]) || msg_any(RL_PROVIDER_CREDENTIAL_DRIFT) || message.contains("quota")));
    // Computed but unused in the TS decision (kept for parity of intent).
    let _gemini_capability_mismatch_like = msg_any(RL_GEMINI_CAPABILITY_MISMATCH)
        || (status == 400.0 && code == "invalid_argument" && msg_any(&["function calling", "mime type", "generatecontent"]));
    let upstream_quota_governance_drift_like = msg_any(RL_UPSTREAM_QUOTA_GOVERNANCE)
        || ["key_no_quota", "insufficient_quota", "payment_required", "quota_exceeded"].contains(&code.as_str())
        || status_is(&[402.0, 429.0])
        || (message.contains("consumer") && message.contains("has been suspended"))
        || (message.contains("payment") && message.contains("required"))
        || (status == 402.0 && msg_any(&["payment", "quota", "credit", "billing", "insufficient"]))
        || (status == 402.0 && code == "err_bad_request")
        || (message.contains("402") && msg_any(&["openrouter", "payment", "quota", "credit", "billing"]));
    let upstream_provider_availability_drift_like = msg_any(RL_PROVIDER_AVAILABILITY)
        || (message.contains("no allowed providers are available") && status == 404.0)
        || (message.contains("selected model") && message.contains("status 404"))
        || (message.contains("allowed providers") && message.contains("selected model"))
        || (message.contains("allowed providers") && message.contains("requested model"))
        || (message.contains("allowed providers") && message.contains("status 404"))
        || (message.contains("openrouter") && message.contains("allowed providers") && status == 404.0);
    let upstream_switch_churn_like = msg_any(RL_SWITCH_CHURN)
        || (message.contains("timeout") && message.contains("switching provider"))
        || (message.contains("rate limit") && message.contains("switching provider"))
        || (message.contains("timed out") && message.contains("provider"));
    if memory_pressure_like
        || provider_retry_churn_like
        || upstream_auth_or_governance_drift_like
        || upstream_quota_governance_drift_like
        || upstream_provider_availability_drift_like
        || upstream_switch_churn_like
    {
        return false;
    }
    msg_any(RL_POSITIVE)
        || ["insufficient_quota", "insufficient_credits", "payment_required"].contains(&code.as_str())
        || status == 402.0
        || (status == 503.0 && message.contains("overload"))
}

// ---------------------------------------------------------------------------
// Retry-After
// ---------------------------------------------------------------------------

static RETRY_DELAY_JSON: Lazy<Regex> =
    Lazy::new(|| Regex::new(r#"(?i)retryDelay"\s*:\s*"([0-9]+(?:\.[0-9]+)?)s""#).expect("regex"));
static RETRY_IN: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)retry in ([0-9]+(?:\.[0-9]+)?)s").expect("regex"));
static RETRY_AFTER: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)retry after ([0-9]+(?:\.[0-9]+)?)s").expect("regex"));

/// Parses a retry-after duration from an error message. Milliseconds, or None.
pub fn extract_retry_after_ms(message: &str) -> Option<u64> {
    if message.is_empty() {
        return None;
    }
    let mut best: Option<f64> = None;
    for re in [&*RETRY_DELAY_JSON, &*RETRY_IN, &*RETRY_AFTER] {
        for caps in re.captures_iter(message) {
            if let Some(parsed) = caps.get(1).and_then(|m| m.as_str().parse::<f64>().ok()) {
                if parsed.is_finite() && parsed > 0.0 {
                    let ms = (parsed * 1000.0).ceil();
                    best = Some(best.map_or(ms, |b: f64| b.max(ms)));
                }
            }
        }
    }
    best.map(|ms| ms as u64)
}

/// Same as [`extract_retry_after_ms`] but whole seconds (for an HTTP Retry-After header).
pub fn extract_retry_after_seconds(message: &str) -> Option<u64> {
    let ms = extract_retry_after_ms(message)?;
    Some(1.max(ms.div_ceil(1000)))
}

// ---------------------------------------------------------------------------
// Rate limit RPS / window
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum RateUnit {
    Rps,
    Rpm,
    Rpd,
}

fn to_rps(value: f64, unit: RateUnit) -> f64 {
    match unit {
        RateUnit::Rps => value,
        RateUnit::Rpm => value / 60.0,
        RateUnit::Rpd => value / 86400.0,
    }
}

/// `Number.parseFloat(v)` restricted to finite positives.
fn parse_positive(value: Option<&str>) -> Option<f64> {
    let parsed = value?.parse::<f64>().ok()?;
    if !parsed.is_finite() || parsed <= 0.0 {
        return None;
    }
    Some(parsed)
}

fn window_unit_to_seconds(unit: &str) -> Option<f64> {
    match unit.to_lowercase().as_str() {
        "s" | "sec" | "secs" | "second" | "seconds" => Some(1.0),
        "m" | "min" | "mins" | "minute" | "minutes" => Some(60.0),
        "h" | "hr" | "hrs" | "hour" | "hours" => Some(3600.0),
        "d" | "day" | "days" => Some(86400.0),
        _ => None,
    }
}

static RATE_DIRECT: Lazy<[(Regex, RateUnit, f64); 3]> = Lazy::new(|| {
    [
        (
            Regex::new(r"(?i)([0-9]+(?:\.[0-9]+)?)\s*(?:rps|reqs?/s|requests?/s|requests?\s*per\s*second)(?-u:\b)").expect("regex"),
            RateUnit::Rps,
            1000.0,
        ),
        (
            Regex::new(r"(?i)([0-9]+(?:\.[0-9]+)?)\s*(?:rpm|reqs?/m|requests?/m|requests?\s*per\s*minute)(?-u:\b)").expect("regex"),
            RateUnit::Rpm,
            60_000.0,
        ),
        (
            Regex::new(r"(?i)([0-9]+(?:\.[0-9]+)?)\s*(?:rpd|requests?\s*per\s*day)(?-u:\b)").expect("regex"),
            RateUnit::Rpd,
            86_400_000.0,
        ),
    ]
});

static RATE_WINDOW: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?i)([0-9]+(?:\.[0-9]+)?)\s*requests?\s*(?:in|per)\s*([0-9]+(?:\.[0-9]+)?)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h|days?|d)(?-u:\b)",
    )
    .expect("regex")
});

/// Explicit rate limit (requests per second) from an error message, or None.
pub fn extract_rate_limit_rps(message: &str) -> Option<f64> {
    if message.is_empty() {
        return None;
    }
    let sanitized = message.replace(',', "");
    for (re, unit, _) in RATE_DIRECT.iter() {
        let m = re.captures(&sanitized);
        if let Some(n) = parse_positive(m.as_ref().and_then(|c| c.get(1)).map(|x| x.as_str())) {
            return Some(to_rps(n, *unit));
        }
    }
    if let Some(c) = RATE_WINDOW.captures(&sanitized) {
        let count = parse_positive(c.get(1).map(|x| x.as_str()));
        let span = parse_positive(c.get(2).map(|x| x.as_str()));
        let secs = c.get(3).and_then(|x| window_unit_to_seconds(x.as_str()));
        if let (Some(count), Some(span), Some(secs)) = (count, span, secs) {
            let total = span * secs;
            if total > 0.0 {
                return Some(count / total);
            }
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct RateLimitWindow {
    pub requests: f64,
    #[serde(rename = "windowMs")]
    pub window_ms: f64,
}

/// `{ requests, windowMs }` parsed from an error message, or None.
pub fn extract_rate_limit_window(message: &str) -> Option<RateLimitWindow> {
    if message.is_empty() {
        return None;
    }
    let sanitized = message.replace(',', "");
    for (re, _, window_ms) in RATE_DIRECT.iter() {
        let m = re.captures(&sanitized);
        if let Some(requests) = parse_positive(m.as_ref().and_then(|c| c.get(1)).map(|x| x.as_str())) {
            return Some(RateLimitWindow { requests, window_ms: *window_ms });
        }
    }
    if let Some(c) = RATE_WINDOW.captures(&sanitized) {
        let requests = parse_positive(c.get(1).map(|x| x.as_str()));
        let span = parse_positive(c.get(2).map(|x| x.as_str()));
        let secs = c.get(3).and_then(|x| window_unit_to_seconds(x.as_str()));
        if let (Some(requests), Some(span), Some(secs)) = (requests, span, secs) {
            let window_ms = (span * secs * 1000.0).ceil();
            if window_ms > 0.0 {
                return Some(RateLimitWindow { requests, window_ms });
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Insufficient credits
// ---------------------------------------------------------------------------

pub fn is_insufficient_credits_error(error: &Value) -> bool {
    let message = message_lower(error);
    !message.is_empty() && any_in(&message, INSUFFICIENT_CREDITS)
}

// ---------------------------------------------------------------------------
// Invalid credentials
// ---------------------------------------------------------------------------

fn collect_wrapped_provider_summary(error: &Value) -> String {
    str_of(
        error,
        &[
            &["lastProviderErrorSummary"],
            &["lastProviderError"],
            &["errorDetails", "lastProviderErrorSummary"],
            &["errorDetails", "lastProviderError"],
            &["errorDetails", "providerErrorSummary"],
            &["errorDetails", "providerError"],
            &["errorDetails", "cause"],
            &["response", "data", "error", "message"],
            &["response", "data", "message"],
            &["error", "message"],
            &["cause", "message"],
            &["cause"],
            &["stack"],
        ],
    )
    .to_lowercase()
}

const AUTH_ERROR_TYPES: &[&str] =
    &["invalid_api_key", "authentication_error", "authenticationerror", "authenticationfailed", "invalid_request_error"];
const AUTH_PROVIDER_STATUSES: &[&str] = &["permission_denied", "unauthenticated", "unauthorized", "forbidden"];

pub fn is_invalid_provider_credential_error(error: &Value) -> bool {
    let message = message_lower(error);
    let status = num_of(error, &[&["status"], &["statusCode"], &["response", "status"]]);
    let code = str_of(error, &[&["code"], &["error", "code"], &["response", "data", "error", "code"]]).to_lowercase();
    let error_type = str_of(error, &[&["type"], &["error", "type"], &["response", "data", "error", "type"]]).to_lowercase();
    let provider_status = str_of(error, &[&["error", "status"], &["response", "data", "error", "status"]]).to_lowercase();
    let wrapped = collect_wrapped_provider_summary(error);
    let last_provider_error = str_of(
        error,
        &[
            &["lastProviderError"],
            &["errorDetails", "lastProviderError"],
            &["errorDetails", "lastProviderErrorSummary"],
            &["lastError"],
        ],
    )
    .to_lowercase();
    let combined_empty = message.is_empty() && wrapped.is_empty() && last_provider_error.is_empty();
    // `status === 0` in the TS: NaN is not 0, so a NaN status keeps going.
    if combined_empty && status == 0.0 && code.is_empty() && error_type.is_empty() && provider_status.is_empty() {
        return false;
    }

    let wrapped_failure_context = flag(error, &["lastProviderId"])
        || flag(error, &["errorDetails", "lastProviderId"])
        || flag(error, &["errorDetails", "lastProviderErrorSummary"])
        || flag(error, &["errorDetails", "lastProviderError"])
        || flag(error, &["lastProviderErrorSummary"])
        || flag(error, &["lastProviderError"])
        || any_in(&message, WRAPPED_FAILURE_CONTEXT_TERMS);

    status == 401.0
        || status == 403.0
        || AUTH_CODES.contains(&code.as_str())
        || AUTH_ERROR_TYPES.contains(&error_type.as_str())
        || AUTH_PROVIDER_STATUSES.contains(&provider_status.as_str())
        || any_in(&message, AUTH_TERMS)
        || any_in(&wrapped, AUTH_TERMS)
        || (message.contains("api key provided") && (message.contains("incorrect") || message.contains("invalid")))
        || (wrapped_failure_context && any_in(&format!("{message} | {wrapped}"), WRAPPED_AUTH_HINT_TERMS))
        || contains_open_ai_api_key_help_link(Some(&message))
}

pub fn is_model_access_error(error: &Value) -> bool {
    let message = message_lower(error);
    if is_provider_capability_mismatch_error(error) {
        return false;
    }
    any_in(&message, MODEL_ACCESS_TERMS)
        || (message.contains("the model") && message.contains("does not exist"))
        || any_in(&message, MODEL_ACCESS_TERMS_2)
        || (message.contains("permission denied") && message.contains("model"))
}

// ---------------------------------------------------------------------------
// Tool unsupported / capability mismatch
// ---------------------------------------------------------------------------

pub(crate) fn is_provider_capability_mismatch_error(error: &Value) -> bool {
    let message = message_lower(error);
    !message.is_empty() && any_in(&message, CAPABILITY_MISMATCH)
}

const PAC_CODES: &[&str] = &[
    "invalid_api_key",
    "invalid key",
    "invalid_key",
    "key_invalid",
    "unauthorized",
    "forbidden",
    "permission_denied",
    "auth_error",
    "invalid_auth",
    "invalid_authentication",
    "invalid_credential",
    "invalid_credentials",
    "payment_required",
    "insufficient_quota",
    "billing_hard_limit_reached",
    "key_no_quota",
];
const PAC_ERROR_TYPES: &[&str] = &["invalid_api_key", "invalid_request_error", "authentication_error"];

pub fn is_provider_auth_configuration_error(error: &Value) -> bool {
    let message = message_lower(error);
    let status = num_of(error, &[&["status"], &["statusCode"], &["response", "status"]]);
    let code = str_of(error, &[&["code"], &["error", "code"]]).to_lowercase();
    let error_type = str_of(error, &[&["type"], &["error", "type"]]).to_lowercase();
    let wrapped = str_of(
        error,
        &[
            &["lastProviderErrorSummary"],
            &["lastProviderError"],
            &["errorDetails", "lastProviderErrorSummary"],
            &["errorDetails", "lastProviderError"],
            &["cause", "message"],
        ],
    )
    .to_lowercase();
    let aggregated_wrapper = any_in(&message, PAC_AGGREGATED_MESSAGE)
        || any_in(&wrapped, PAC_AGGREGATED_WRAPPED)
        || flag(error, &["lastProviderId"])
        || flag(error, &["lastProviderError"])
        || flag(error, &["lastProviderErrorSummary"])
        || flag(error, &["errorDetails", "lastProviderId"])
        || flag(error, &["errorDetails", "lastProviderError"])
        || flag(error, &["errorDetails", "lastProviderErrorSummary"]);
    let wrapped_signal = any_in(&wrapped, PAC_WRAPPED_SIGNAL);
    if message.is_empty() && status == 0.0 && code.is_empty() && error_type.is_empty() && wrapped.is_empty() {
        return false;
    }
    status == 401.0
        || status == 402.0
        || status == 403.0
        || (aggregated_wrapper && wrapped_signal)
        || PAC_CODES.contains(&code.as_str())
        || PAC_ERROR_TYPES.contains(&error_type.as_str())
        || any_in(&message, PAC_RETURN_MESSAGE)
        || contains_open_ai_api_key_help_link(Some(&message))
}

pub fn is_transient_provider_gateway_error(error: &Value) -> bool {
    let status = num_of(error, &[&["response", "status"], &["status"], &["statusCode"]]);
    let message = message_lower(error);
    if [502.0, 503.0, 504.0, 520.0].contains(&status) {
        return true;
    }
    if message.is_empty() {
        return false;
    }
    let html_gateway_body = message.contains("<html")
        && (message.contains("502 bad gateway") || message.contains("503 service unavailable") || message.contains("504 gateway timeout"));
    html_gateway_body || any_in(&message, GATEWAY_MESSAGE)
}

pub fn is_invalid_api_key_error(error: &Value) -> bool {
    let status = num_of(error, &[&["response", "status"], &["status"]]);
    let message = message_lower(error);
    if message.is_empty() {
        return false;
    }
    // The TS `status === 400 && (...)` branch repeats the same terms as the unconditional
    // ones that follow it, so it adds nothing.
    status == 401.0 || any_in(&message, INVALID_API_KEY_MESSAGE) || contains_open_ai_api_key_help_link(Some(&message))
}

pub fn is_memory_pressure_error(error: &Value) -> bool {
    let message = message_lower(error);
    let code = str_of(error, &[&["code"], &["errorDetails", "code"]]).to_uppercase();
    let status = num_of(error, &[&["status"], &["statusCode"], &["errorDetails", "statusCode"]]);
    if code == "MEMORY_PRESSURE" {
        return true;
    }
    if message.is_empty() {
        return false;
    }
    if message.contains("memory pressure") || message.contains("swap_used_mb=") || message.contains("rss_mb=") {
        return true;
    }
    status == 503.0
        && message.contains("service temporarily unavailable")
        && (message.contains("request-queue") || message.contains("chat-completions:intake"))
        && (message.contains("swap") || message.contains("rss") || message.contains("content_length="))
}

pub fn is_provider_auth_or_configuration_error(error: &Value) -> bool {
    let message = message_lower(error);
    let code = str_of(error, &[&["code"], &["errorDetails", "code"]]).to_lowercase();
    let status = num_of(error, &[&["status"], &["statusCode"], &["errorDetails", "statusCode"]]);
    // `!status` is true for 0 and NaN.
    if message.is_empty() && code.is_empty() && (status == 0.0 || status.is_nan()) {
        return false;
    }
    ["invalid_api_key", "api_key_invalid", "key_no_quota", "insufficient_quota"].contains(&code.as_str())
        || status == 401.0
        || status == 402.0
        || any_in(&message, PAOC_MESSAGE)
        || contains_open_ai_api_key_help_link(Some(&message))
}

pub fn is_tool_unsupported_error(error: &Value) -> bool {
    let message = message_lower(error);
    let status = num_of(error, &[&["status"], &["statusCode"], &["response", "status"]]);
    if message.is_empty() {
        return false;
    }
    if is_provider_capability_mismatch_error(error) {
        return true;
    }
    let has = |s: &str| message.contains(s);

    if status == 404.0
        && has("no endpoints found")
        && (has("tool use") || has("tool_choice") || has("the tool") || has("support the provided") || has("supports the provided"))
    {
        return true;
    }
    if any_in(&message, TOOL_PATTERNS) {
        return true;
    }
    if has("tools") && has("not supported") {
        return true;
    }
    if has("tool use") && has("no endpoints found") {
        return true;
    }
    if has("output modality") && has("audio") {
        return true;
    }
    if any_in(&message, TU_IMG_A) && any_in(&message, TU_IMG_B) {
        return true;
    }
    if any_in(&message, TU_CAP_A) && any_in(&message, TU_CAP_B) {
        return true;
    }
    if any_in(&message, TU_URL_A) && (has("provided url") || has("content from")) {
        return true;
    }
    let gemini_capability_mismatch = (has("gemini") || has("generatecontent") || has("sendmessage")) && any_in(&message, TU_GEMINI_A);
    let open_router_provider_unavailable = has("no allowed providers are available for the selected model");
    let remote_media_input_validation_failure = any_in(&message, TU_REMOTE_MEDIA);
    let gemini_regional_or_capability_block = any_in(&message, TU_GEMINI_REGIONAL);
    let wrapped = str_of(
        error,
        &[
            &["lastProviderErrorSummary"],
            &["lastProviderError"],
            &["errorDetails", "lastProviderErrorSummary"],
            &["errorDetails", "lastProviderError"],
            &["cause", "message"],
        ],
    )
    .to_lowercase();
    let failure_origin_upstream = str_of(error, &[&["errorDetails", "failureOrigin"]]).to_lowercase() == "upstream_provider";
    let aggregated_provider_timeout_wrapper = (has("failed to process request after ") || has("failed to process request:"))
        && (any_in(&message, TU_AGG_B_MESSAGE) || any_in(&wrapped, TU_AGG_B_WRAPPED) || failure_origin_upstream)
        && (any_in(&message, TU_AGG_C_MESSAGE) || any_in(&wrapped, TU_AGG_C_WRAPPED));
    let provider_retry_churn = aggregated_provider_timeout_wrapper
        || any_in(&message, TU_CHURN_MESSAGE)
        || any_in(&wrapped, TU_CHURN_WRAPPED)
        || flag(error, &["errorDetails", "lastProviderId"])
        || num_of(error, &[&["errorDetails", "skippedByProviderRateLimit"]]) > 0.0;
    let upstream_auth_or_governance_drift = provider_retry_churn
        || any_in(&message, TU_DRIFT_MESSAGE)
        || status == 401.0
        || status == 402.0
        || status == 403.0;
    let pair = |a: &str, b: &str| has(a) && has(b);
    let upstream_quota_or_availability = any_in(&message, TU_QUOTA_MESSAGE)
        || pair("quota", "openrouter")
        || pair("quota", "openai")
        || pair("unauthorized", "openrouter")
        || pair("unauthorized", "openai")
        || pair("invalid_api_key", "openrouter")
        || pair("invalid_api_key", "openai")
        || pair("invalid api key", "openrouter")
        || pair("invalid api key", "openai")
        || pair("key_invalid", "openrouter")
        || pair("key_invalid", "openai")
        || [402.0, 429.0, 500.0, 503.0].contains(&status)
        || has("status 402")
        || has("status 429")
        || has("status 500")
        || has("status 503");
    has("no endpoints found that support the provided")
        || has("provider routing")
        || has("tool_choice value")
        || has("tool choice must be auto")
        || has("tool use is not supported")
        || has("tool calling is not supported")
        || gemini_regional_or_capability_block
        || remote_media_input_validation_failure
        || open_router_provider_unavailable
        || gemini_capability_mismatch
        || provider_retry_churn
        || has("returned an empty streaming response")
        || upstream_auth_or_governance_drift
        || upstream_quota_or_availability
        || (status == 404.0 && !open_router_provider_unavailable)
}

pub fn is_provider_request_shape_error(error: &Value) -> bool {
    let candidates: [&[&str]; 8] = [
        &["message"],
        &["clientMessage"],
        &["error", "message"],
        &["response", "data", "error", "message"],
        &["response", "data", "message"],
        &["errorDetails", "upstream"],
        &["cause", "message"],
        &["cause"],
    ];
    let message = candidates
        .iter()
        .filter_map(|p| get(error, p))
        .filter_map(|v| v.as_str())
        .filter(|s| !js_trim(s).is_empty())
        .collect::<Vec<_>>()
        .join("\n")
        .to_lowercase();
    let code = str_of(error, &[&["code"], &["error", "code"], &["response", "data", "error", "code"]]).to_lowercase();
    if message.is_empty() && code.is_empty() {
        return false;
    }
    any_in(&message, SHAPE_PATTERNS) || code == "invalid_function_parameters"
}

/// JS `String.prototype.trim` whitespace (includes U+FEFF, which Rust's `trim` keeps).
pub(crate) fn js_trim(s: &str) -> &str {
    s.trim_matches(is_js_whitespace)
}

/// JS `\s` / `trim()` whitespace: Unicode White_Space minus U+0085, plus U+FEFF.
pub(crate) fn is_js_whitespace(c: char) -> bool {
    (c.is_whitespace() && c != '\u{85}') || c == '\u{feff}'
}

// ---------------------------------------------------------------------------
// Needle lists (de-duplicated from the TS OR-chains)
// ---------------------------------------------------------------------------

const RL_MEMORY_PRESSURE: &[&str] = &[
    "memory pressure",
    "rejected under memory pressure",
    "swap_used_mb=",
    "rss_mb=",
    "active_runtime_mb=",
    "external_mb=",
    "heap_used_mb=",
];

const RL_PROVIDER_RETRY_CHURN: &[&str] = &[
    "rate limit/timeout: switching provider",
    "timeout: switching provider",
    "switching provider",
    "no access: switching provider",
    "unauthorized: switching provider",
    "quota exceeded: switching provider",
];

const RL_PROVIDER_CREDENTIAL_DRIFT: &[&str] = &[
    "unauthorized",
    "key_invalid",
    "invalid api key",
    "invalid_api_key",
    "incorrect api key",
    "quota exceeded",
    "key_no_quota",
];

const RL_UPSTREAM_AUTH_GOVERNANCE: &[&str] = &[
    "unauthorized",
    "key_invalid",
    "invalid api key",
    "invalid_api_key",
    "incorrect api key",
    "authentication failed",
    "authentication_error",
    "api key not valid",
    "api has not been used in project",
    "service disabled",
    "generative language api has not been used",
    "enable it by visiting",
    "project is not permitted",
    "forbidden",
    "permission denied",
    "access denied",
    "expired api key",
    "api key expired",
    "quota exceeded",
    "key_no_quota",
    "insufficient_quota",
    "billing hard limit",
    "credit balance is too low",
    "status 401",
    "status 402",
    "billing not active",
    "account not active",
    "project has exceeded quota",
    "disabled api key",
    "invalid credentials",
    "invalid token",
    "invalid access token",
    "invalid authorization",
    "authorization failed",
    "authorization error",
    "account suspended",
    "econnrefused",
];

const RL_UPSTREAM_QUOTA_GOVERNANCE: &[&str] = &[
    "key_no_quota",
    "quota exceeded",
    "quota exhausted",
    "quota remaining",
    "quota limit reached",
    "quota has been exceeded",
    "quota exceeded for this month",
    "quota exceeded for metric",
    "quota exceeded for this project",
    "quota exceeded for this model",
    "resource has been exhausted",
    "resource has been exhausted (e.g. check quota)",
    "resource exhausted",
    "resource_exhausted",
    "you exceeded your current quota",
    "exceeded your current quota",
    "check your plan and billing details",
    "billing details",
    "insufficient credits",
    "credit balance is too low",
    "credit balance",
    "free tier requests",
    "free tier input token count",
    "free tier",
    "payment required",
    "payment required for this request",
    "payment required for this operation",
    "payment required to access this model",
    "payment required to use this model",
    "payment required to use this provider",
    "payment required to use this endpoint",
    "insufficient_quota",
    "insufficient quota",
    "quota exceeded for your current plan",
    "quota exceeded for this key",
    "quota exceeded for requests",
    "quota exceeded for tokens",
    "quota exceeded for requests per minute",
    "quota exceeded for requests per day",
    "quota exceeded for input token count",
    "quota exceeded for output token count",
    "out of credits",
    "credits are exhausted",
    "billing hard limit has been reached",
    "exceeded the prepaid balance",
    "payment method required",
    "payment method is required",
    "402 payment required",
    "quota exceeded for your project",
    "quota exceeded for your account",
    "quota exceeded for organization",
    "quota exceeded for this organization",
    "you exceeded your quota",
    "current quota",
    "please check your plan and billing details",
    "please check your plan or billing details",
    "please check your billing details",
    "please check your plan",
    "upgrade your plan",
    "add payment details",
    "add a payment method",
    "account balance is too low",
    "quotaid",
    "generativelanguage.googleapis.com/generate_content",
    "requests per minute per project per model",
    "requests per day per project per model",
    "project has been suspended",
    "api key expired",
    "please renew the api key",
    "status code 402",
    "out of quota",
    "no quota remaining",
    "credits have been exhausted",
    "credits exhausted",
    "billing_not_active",
    "account_not_active",
    "monthly budget has been exceeded",
    "reached your usage limit",
    "usage limit reached",
    "unsupported parameter",
    "unsupported value for parameter",
    "parameter is not supported with this model",
    "not supported with this model",
    "does not support parameter",
    "does not support this parameter",
    "model does not support parameter",
    "unsupported setting for this model",
    "temperature is not supported with this model",
    "top_p is not supported with this model",
    "reasoning_effort is not supported with this model",
    "unsupported value for",
    "unsupported parameter: 'temperature'",
    "unsupported parameter: \"temperature\"",
    "temperature is not supported for this model",
    "unsupported value for temperature",
    "unsupported tool_choice",
    "tool_choice is not supported",
    "function calling not enabled",
    "payment required to use this account",
    "payment required to continue",
    "account balance",
    "request failed with status code 402",
    "insufficient balance",
    "credit balance too low",
    "payment",
    "recharge your account",
    "add credits to continue",
    "billing quota",
    "requires a paid account",
    "requires billing",
    "billing_hard_limit",
    "insufficient credit",
    "balance is too low",
    "hard limit reached",
    "out of credit",
    "add credits",
    "add credit",
    "purchase credits",
    "credits remaining",
    "billing limit",
    "billing disabled",
    "payment method",
    "add funds",
    "quota exhaustion",
    "payment exhausted",
    "payment failed",
    "payment overdue",
    "payment declined",
    "status 402",
    "provider_no_quota",
    "unsupported (rate limit/timeout)",
    "provider switch worthless",
    "request retry worthless",
    "retry worthless",
    "rate limit",
    "rate limited",
    "too many requests",
    "provider payment required",
    "payment required to access this resource",
    "free tier request",
    "retrydelay",
    "retry delay",
    "generaterequestsperminuteperprojectpermodel-freetier",
    "generaterequestsperdayperprojectpermodel-freetier",
    "generatecontentinputtokenspermodelperminute-freetier",
    "payment or quota",
    "quota payment required",
    "credits are required",
    "credit balance required",
    "billing has been disabled",
    "insufficient funds",
    "low balance",
    "balance too low",
    "out of balance",
    "402 payment",
    "no credits left",
    "not enough credits",
    "requires credits",
    "requires payment",
    "top up your balance",
    "billing issue",
    "payment unavailable",
    "credit balance is insufficient",
    "billing quota exceeded",
    "billing limit reached",
    "payment required due to quota",
    "insufficient credits remaining",
    "account balance too low",
    "monthly spend limit reached",
    "spend limit reached",
    "payment required due to insufficient balance",
    "insufficient credits to process request",
    "billing hard limit reached",
    "payment required by provider",
    "provider requires payment",
    "monthly quota exceeded",
    "spending limit reached",
    "subscription required",
    "account not funded",
    "no allowed providers are available for the selected model",
    "payment required or credits exhausted",
    "credits exhausted for this request",
    "provider has insufficient credits",
    "provider credits exhausted",
    "quota or payment",
    "quota unavailable",
    "recharge your balance",
    "payment source",
    "account has insufficient credits",
    "payment source required",
    "payment source is required",
    "payment required due to insufficient credits",
    "billing required",
    "billing error",
    "billing unavailable",
    "billing account",
    "credits left",
    "no credits",
    "status code: 402",
    "billing inactive",
    "insufficient balance remaining",
    "recharge required",
    "top up required",
    "top-up required",
    "top-up your balance",
    "payment status",
    "provider has no available credits",
    "provider quota exhausted",
    "provider quota exceeded",
    "provider balance exhausted",
    "credit limit reached",
    "provider routing/probing blocked",
    "payment for this request",
    "payment is required to process this request",
    "402 quota",
    "payment/quota",
    "quota/payment",
    "http 402",
    "payment has not been configured",
    "payment is required",
    "quota exceeded for this day",
    "quota exceeded for this minute",
    "quotametric",
    "retryinfo",
    "payment required to use your openrouter account",
    "payment required to use your account",
    "payment required to use tool calling",
    "payment required for tool calling",
    "no active subscription",
    "credits exhausted for provider",
    "not enough balance",
    "payment or billing issue",
    "credit balance depleted",
    "provider has no quota remaining",
    "payment credits",
];

const RL_GEMINI_CAPABILITY_MISMATCH: &[&str] = &[
    "unsupported input mime type for this model",
    "audio/s16le",
    "function calling is not enabled for this model",
    "does not support generatecontent",
    "generatecontent unsupported",
    "model does not support generatecontent",
    "unsupported input mime type",
];

const RL_PROVIDER_AVAILABILITY: &[&str] = &[
    "no allowed providers are available for the selected model",
    "no allowed providers are available for this model",
    "no allowed providers are available for the requested model",
    "no allowed providers available for the selected model",
    "no allowed providers available for this model",
    "openrouter api call failed: no allowed providers are available",
];

const RL_SWITCH_CHURN: &[&str] = &[
    "rate limit/timeout: switching provider",
    "unsupported (rate limit/timeout)",
    "provider retry worthless",
    "request retry worthless",
    "provider switch worthless",
    "switching provider due to rate limit",
    "switching provider due to timeout",
    "timed out switching provider",
    "switching provider",
    "switch provider",
    "retrying with another provider",
    "retrying another provider",
    "resource has been exhausted",
    "resource_exhausted",
    "check quota",
];

const RL_POSITIVE: &[&str] = &[
    "rate limit",
    "rate_limit",
    "resource_exhausted",
    "payment required",
    "billing",
    "credits",
    "too many requests",
    "status 429",
    " 429 ",
    "status 402",
    " 402 ",
    "no endpoints found that support",
    "provider routing",
    "tool_choice value",
    "tool choice must be auto",
    "requires beta access",
    "provider payment required",
    "payment method required",
    "insufficient credits",
    "insufficient credit",
    "credit balance is too low",
    "requires more credits",
    "credits are required",
    "credits required",
    "can only afford",
    "billing disabled",
    "billing has been disabled",
    "billing not active",
    "account not active",
    "provider account is disabled",
    "organization must be verified",
    "account deactivated",
    "unsupported input mime type for this model",
    "unsupported input mime type",
    "cannot fetch content from the provided url",
    "failed to fetch content from the provided url",
    "could not fetch content from the provided url",
    "unable to fetch content from the provided url",
    "cannot fetch image from the provided url",
    "failed to fetch image from the provided url",
    "audio/s16le",
    "function calling is not enabled for this model",
    "does not support generatecontent",
    "does not support 'generatecontent'",
    "resource has been exhausted",
    "currently experiencing high demand",
    "spikes in demand are usually temporary",
    "status\": \"unavailable\"",
    "status': 'unavailable'",
    "\"status\": \"unavailable\"",
    "'status': 'unavailable'",
];

const INSUFFICIENT_CREDITS: &[&str] = &[
    "requires more credits",
    "insufficient credits",
    "insufficient credit",
    "can only afford",
    "payment required",
    "provider payment required",
    "credits are required",
    "credits required",
    "credit balance is too low",
    "billing hard limit",
    "billing disabled",
    "billing has been disabled",
    "billing details",
    "check your plan and billing details",
    "payment method required",
    "payment method",
    "payment overdue",
    "payment declined",
    "payment is required",
    "quota exceeded",
    "quota exhausted",
    "resource has been exhausted",
    "resource exhausted",
    "resource_exhausted",
    "you exceeded your current quota",
    "insufficient balance",
    "credits exhausted",
    "credit balance exhausted",
    "payment failed",
    "status 402",
    "status code 402",
    "402 payment required",
    "request failed with status code 402",
    "insufficient_quota",
    "quota has been exceeded",
    "exceeded your current quota",
    "credit balance",
    "payment required for this request",
    "payment is required to use this model",
    "payment is required to use this provider",
    "payment required to use this model",
    "payment required to use this provider",
    "credit balance too low",
    "credits are exhausted",
    "out of credits",
    "quota exceeded for this request",
    "quota exceeded for this model",
    "quota exceeded for this project",
    "key_no_quota",
];

const AUTH_TERMS: &[&str] = &[
    "incorrect api key provided",
    "invalid api key",
    "invalid_api_key",
    "invalid api-key",
    "invalid authentication",
    "invalid authentication credentials",
    "authentication failed",
    "authentication error",
    "authentication_error",
    "unauthorized",
    "unauthorised",
    "unauthenticated",
    "not authorized",
    "not authorised",
    "permission denied",
    "forbidden",
    "api key not found",
    "api key not valid",
    "api key is invalid",
    "the api key is invalid",
    "key_invalid",
    "key invalid",
    "invalid key",
    "invalid credentials",
    "invalid token",
    "invalid bearer token",
    "bad api key",
    "incorrect api key",
    "missing api key",
    "missing authentication",
    "missing credentials",
    "access denied",
    "access forbidden",
    "authorization failed",
    "authorization error",
    "the provided api key is invalid",
    "api key provided is invalid",
    "api key has expired",
    "expired api key",
    "invalid credential",
    "invalid access token",
    "access token is invalid",
    "invalid bearer [redacted]",
    "malformed authorization header",
    "authorization header",
    "you didn't provide an api key",
    "you did not provide an api key",
    "no api key provided",
    "invalid or missing api key",
    "api key provided",
    "you can find your api key at",
];

const AUTH_CODES: &[&str] = &[
    "invalid_api_key",
    "invalid key",
    "invalid_key",
    "key_invalid",
    "invalidapikey",
    "invalidtoken",
    "invalid_token",
    "unauthorized",
    "forbidden",
    "permission_denied",
    "auth_error",
    "auth_failed",
    "invalid_auth",
    "invalid_authentication",
    "invalid_credential",
    "invalid_credentials",
    "authenticationerror",
    "authentication_error",
    "authentication_failed",
    "unauthenticated",
    "invalid_request_error",
    "incorrect_api_key",
    "api_key_invalid",
    "api_key_not_found",
    "api_key_not_valid",
    "bad_api_key",
    "bad_api_token",
    "invalid_api_token",
    "invalid_auth_token",
    "invalid_bearer_token",
    "invalid_signature",
    "signature_invalid",
    "access_denied",
    "accessdenied",
    "organization_deactivated",
    "account_deactivated",
];

const WRAPPED_FAILURE_CONTEXT_TERMS: &[&str] = &[
    "failed to process request after",
    "failed to process request:",
    "provider attempt(s)",
    "provider attempts",
    "all failed",
    "last provider:",
    "last provider error",
    "last provider error summary",
    "lastprovidererror",
    "lastprovidererrorsummary",
    "last error:",
    "cause:",
    "api call failed:",
    "gemini api call failed:",
    "openai api call failed:",
    "request failed with status code 401",
    "status code 401",
];

const WRAPPED_AUTH_HINT_TERMS: &[&str] = &[
    "api key",
    "access token",
    "bearer token",
    "unauthorized",
    "authentication",
    "invalid_request_error",
];

const MODEL_ACCESS_TERMS: &[&str] = &[
    "does not have access to model",
    "you are not allowed to sample from this model",
    "not allowed to sample from this model",
    "not allowed to sample",
    "model_not_found",
    "no gemini model available",
    "no eligible image models found",
    "not found for api version",
    "no longer available to new users",
    "update your code to use a newer model",
    "model not found",
];

const MODEL_ACCESS_TERMS_2: &[&str] = &[
    "not supported for this model",
    "model is not accessible",
    "you do not have access",
];

const CAPABILITY_MISMATCH: &[&str] = &[
    "unsupported input mime type for this model",
    "unsupported input mime type",
    "audio/s16le",
    "function calling is not enabled for this model",
    "function calling is not enabled",
    "tool calling is not supported",
    "tool use is not supported",
    "tools are not supported",
    "does not support 'generatecontent'",
    "does not support \"generatecontent\"",
    "does not support generatecontent",
    "does not support sendmessage",
    "image generation unavailable in country",
    "image generation unavailable in region",
    "image generation unavailable in provider region",
    "provider_cap_blocked",
    "provider_model_removed",
    "capability blocked",
    "unsupported capability",
    "unsupported modality",
    "unsupported output modality",
    "cannot fetch content from the provided url",
    "failed to fetch content from the provided url",
    "unable to fetch content from the provided url",
    "cannot retrieve content from the provided url",
    "failed to retrieve content from the provided url",
    "unable to retrieve content from the provided url",
];

const PAC_AGGREGATED_MESSAGE: &[&str] = &[
    "failed to process request after",
    "failed to process request:",
    "provider attempt(s)",
    "provider attempts",
    "all failed",
    "last provider:",
    "cause:",
    "last error:",
    "last provider error summary",
    "lastprovidererrorsummary",
    "last provider error",
    "lastprovidererror",
    "all skipped by rate limit",
    "temporarily unavailable",
    "try again shortly",
    "rate-limited/cooling down",
    "rate limit scheduled",
];

const PAC_AGGREGATED_WRAPPED: &[&str] = &[
    "you exceeded your current quota",
    "exceeded your current quota",
    "insufficient_quota",
    "quota exceeded",
    "quota exhausted",
    "resource has been exhausted",
    "resource exhausted",
    "resource_exhausted",
    "billing details",
    "payment required",
    "invalid api key",
    "invalid_api_key",
    "unauthorized",
    "authentication failed",
];

const PAC_WRAPPED_SIGNAL: &[&str] = &[
    "invalid_api_key",
    "incorrect api key provided",
    "api key not found",
    "api key not valid",
    "api key expired",
    "unauthorized",
    "authentication error",
    "authentication failed",
    "invalid credentials",
    "invalid credential",
    "permission denied",
    "forbidden",
    "payment required",
    "insufficient_quota",
    "billing_hard_limit_reached",
    "key_no_quota",
    "quota exceeded",
    "resource has been exhausted",
    "resource exhausted",
    "resource_exhausted",
    "check your plan and billing details",
    "billing details",
];

const PAC_RETURN_MESSAGE: &[&str] = &[
    "api key not found",
    "api key not valid",
    "api key expired",
    "please renew the api key",
    "incorrect api key provided",
    "invalid api key",
    "invalid_api_key",
    "payment required",
    "billing details",
    "check your plan and billing details",
    "insufficient credits",
    "credit balance is too low",
    "quota exceeded",
    "key_no_quota",
    "payment required to use your account",
    "payment required to continue",
    "requires a paid account",
    "requires billing",
    "billing hard limit",
    "billing_hard_limit",
    "credit balance",
    "quota exhausted",
    "resource exhausted",
    "resource_exhausted",
    "authorization header is missing",
    "authorization header missing",
    "invalid authorization header",
    "authentication credentials were not provided",
    "billing has not been enabled",
    "billing account",
    "provider payment required",
    "payment method required",
    "payment overdue",
    "payment declined",
    "insufficient balance",
    "insufficient credits remaining",
    "account balance is too low",
    "balance is too low",
    "request failed with status code 401",
    "request failed with status code 402",
    "status code 401",
    "status code 402",
    "err_bad_request",
    "authorization header",
    "bearer token",
    "api key provided is invalid",
    "the api key you provided is invalid",
    "key_invalid",
    "resource has been exhausted",
    "insufficient_quota",
    "exceeded your current quota",
    "you exceeded your current quota",
    "invalid_request_error",
    "timeout of ",
    "request timed out",
    "upstream request timeout",
    "provider timeout",
    "quota has been exceeded",
    "quota exceeded for this project",
    "quota exceeded for this request",
    "quota exceeded for this model",
    "quota exceeded for metric",
    "quota limit reached",
    "retryinfo",
    "retry delay",
    "resource has been exhausted (e.g. check quota)",
    "quotaid",
    "quotametric",
    "provider_no_quota",
];

const GATEWAY_MESSAGE: &[&str] = &[
    "bad gateway",
    "gateway timeout",
    "service unavailable",
    "upstream connect error",
    "upstream request timeout",
    "cloudflare",
    "memory pressure",
    "request-queue rejected under memory pressure",
    "empty streaming response",
    "returned an empty streaming response",
];

const INVALID_API_KEY_MESSAGE: &[&str] = &[
    "invalid api key",
    "incorrect api key provided",
    "invalid_api_key",
    "api key not found",
    "api_key_invalid",
    "api key expired",
    "api key not valid",
];

const PAOC_MESSAGE: &[&str] = &[
    "invalid api key",
    "incorrect api key provided",
    "api key not valid",
    "invalid_api_key",
    "api_key_invalid",
    "key_no_quota",
    "insufficient_quota",
    "quota exceeded",
    "quota exhausted",
    "you exceeded your current quota",
    "check your plan and billing details",
    "billing details",
    "billing account",
    "insufficient credits",
    "credit balance is too low",
    "payment required",
    "payment method required",
    "payment method",
    "billing disabled",
    "billing has been disabled",
    "unauthorized",
    "authentication failed",
];

const TOOL_PATTERNS: &[&str] = &[
    "unsupported parameter: 'tools'",
    "unsupported parameter: \"tools\"",
    "unsupported parameter: 'tool_choice'",
    "unsupported parameter: \"tool_choice\"",
    "unknown parameter: 'tools'",
    "unknown parameter: \"tools\"",
    "unknown parameter: 'tool_choice'",
    "unknown parameter: \"tool_choice\"",
    "tool calls are not supported",
    "tool call is not supported",
    "tool calling is not supported",
    "tool_calls is not supported",
    "tool_choice is not supported",
    "tool choice must be auto",
    "the provided tool_choice value",
    "tools are not supported",
    "tools is not supported",
    "tools not supported",
    "does not support tools",
    "does not support tool",
    "function calling is not supported",
    "function_call is not supported",
    "no endpoints found that support tool use",
    "no endpoints found that support the tool",
    "no endpoints found that support the provided 'tool_choice' value",
    "no endpoints found that support the provided tool_choice value",
    "client side tool is not supported for multi-agent models",
    "client-side tools for multi-agent models require beta access",
    "requires beta access",
    "requires that either input content or output modality contain audio",
    "this model requires that either input content or output modality contain audio",
    "requires audio input",
    "requires audio output",
    "audio-only",
    "audio only",
    "image generation unavailable in country",
    "image generation unavailable in region",
    "image generation unavailable in provider region",
    "provider_cap_blocked",
    "provider_model_removed",
    "capability blocked",
    "capability is blocked",
    "unsupported capability",
    "unsupported modality",
    "unsupported output modality",
    "no endpoints found that support the provided tool choice value",
    "no endpoints found that support the requested capability",
    "no endpoints found that support this capability",
    "provider routing",
    "unavailable in your country",
    "unavailable in your region",
    "not available in your country",
    "not available in your region",
    "cannot fetch content from the provided url",
    "failed to fetch content from the provided url",
    "unable to fetch content from the provided url",
    "cannot retrieve content from the provided url",
    "failed to retrieve content from the provided url",
    "unable to retrieve content from the provided url",
];

const TU_IMG_A: &[&str] = &[
    "image generation unavailable",
    "image generation unavailable in country",
    "image generation unavailable in region",
    "image generation unavailable in provider region",
    "unavailable in provider region",
    "unavailable in country",
    "unavailable in region",
    "removed in provider region",
    "removed in region",
    "model removed",
    "provider_model_removed",
    "provider_cap_blocked",
    "cap blocked",
    "capability blocked",
    "capability unavailable",
    "capability not available",
    "not available in provider region",
    "not available in country",
    "not available in region",
];

const TU_IMG_B: &[&str] = &[
    "image",
    "image_output",
    "capability",
    "provider",
    "region",
    "country",
    "model removed",
    "provider_model_removed",
    "provider_cap_blocked",
];

const TU_CAP_A: &[&str] = &[
    "provider_model_removed",
    "provider_cap_blocked",
    "model removed",
    "capability blocked",
    "cap blocked",
    "capability unavailable",
    "capability not available",
    "image generation unavailable",
    "not available in provider region",
    "not available in region",
    "not available in country",
    "unavailable in provider region",
    "unavailable in region",
    "unavailable in country",
];

const TU_CAP_B: &[&str] = &[
    "provider",
    "capability",
    "model",
    "region",
    "country",
    "image_output",
    "image generation",
];

const TU_URL_A: &[&str] = &[
    "cannot fetch content from the provided url",
    "failed to fetch content from the provided url",
    "unable to fetch content from the provided url",
    "cannot retrieve content from the provided url",
    "failed to retrieve content from the provided url",
    "unable to retrieve content from the provided url",
];

const TU_GEMINI_A: &[&str] = &[
    "unsupported input mime type",
    "audio/s16le",
    "function calling is not enabled",
    "tool calling is not supported",
    "tool use is not supported",
    "tools are not supported",
    "does not support generatecontent",
    "does not support sendmessage",
];

const TU_REMOTE_MEDIA: &[&str] = &[
    "cannot fetch content from the provided url",
    "failed to fetch content from the provided url",
    "unable to fetch content from the provided url",
    "does not represent a valid image",
    "invalid image",
    "invalid_value",
];

const TU_GEMINI_REGIONAL: &[&str] = &[
    "image generation unavailable in country",
    "image generation unavailable in provider region",
    "provider region",
    "unavailable in country",
    "unsupported input mime type",
    "unsupported input mime type for this model",
    "audio/s16le",
    "function calling is not enabled",
    "function calling is not enabled for this model",
    "does not support generatecontent",
    "generatecontent unsupported",
    "model does not support generatecontent",
    "does not support sendmessage",
];

const TU_AGG_B_MESSAGE: &[&str] = &[
    "provider attempt(s)",
    "provider attempts",
    "all failed",
    "last provider:",
    "cause:",
    "last error:",
    "last provider error",
    "last provider error summary",
    "lastprovidererrorsummary",
    "lastprovidererror",
    "timeout of <duration> exceeded",
    "timed out",
    "timeout exceeded",
    "request timed out",
    "operation timed out",
    "api call failed: timeout",
];

const TU_AGG_B_WRAPPED: &[&str] = &[
    "timeout of <duration> exceeded",
    "timed out",
    "timeout exceeded",
    "request timed out",
    "operation timed out",
    "api call failed: timeout",
];

const TU_AGG_C_MESSAGE: &[&str] = &[
    "cause: api call failed: timeout",
    "cause: api call failed: timed out",
    "cause: timeout of ",
    "cause: request timed out",
    "cause: timed out",
    "last error: api call failed: timeout",
    "last error: api call failed: timed out",
];

const TU_AGG_C_WRAPPED: &[&str] = &[
    "api call failed: timeout",
    "api call failed: timed out",
    "timeout of ",
    "timed out",
    "timeout exceeded",
];

const TU_CHURN_MESSAGE: &[&str] = &[
    "rate limit/timeout: switching provider",
    "timeout: switching provider",
    "switching provider",
    "failed to process request after ",
    "provider attempt(s)",
    "provider attempts",
    "last provider:",
    "cause: api call failed: timeout",
    "cause: api call failed: timed out",
    "cause: timeout of <duration> exceeded",
    "cause: request timed out",
    "last provider error summary",
    "failed to process request after",
    "last provider error:",
    "lastprovidererrorsummary",
    "api call failed: timeout",
    "api call failed: timed out",
    "timeout of <duration> exceeded",
    "timeout exceeded",
    "unsupported parameter",
    "is not supported with this model",
    "not supported with this model",
    "unsupported value for",
    "does not support this parameter",
    "request timed out",
    "upstream request timed out",
    "timeout of ",
    "etimedout",
    "econnreset",
    "socket hang up",
    "timed out",
    "timedout",
    "econnaborted",
    "request timeout",
    "upstream request timeout",
    "upstream timed out",
    "upstream timeout",
    "timed out after",
    "timeout of",
    "operation timed out",
    "connection timed out",
    "read timed out",
    "request failed with status code 401",
    "request failed with status code 402",
    "status code 401",
    "status code 402",
    "invalid_api_key",
    "invalid api key",
    "incorrect api key provided",
    "unauthorized",
    "payment required",
    "quota exceeded",
    "insufficient credits",
    "credit balance is too low",
    "upstream timed out after",
    "api call failed: timeout of",
    "provider request timed out",
    "provider timeout",
    "axioserror: timeout",
    "deadline exceeded",
];

const TU_CHURN_WRAPPED: &[&str] = &[
    "api call failed: timeout",
    "api call failed: timed out",
    "timeout of <duration> exceeded",
    "request timed out",
    "rate limit/timeout: switching provider",
    "switching provider",
];

const TU_DRIFT_MESSAGE: &[&str] = &[
    "generative language api has not been used in project",
    "api has not been used in project",
    "is disabled",
    "forbidden project",
    "invalid_api_key",
    "api_key_invalid",
    "incorrect api key provided",
    "unauthorized",
    "payment required",
    "status code 402",
    "request failed with status code 402",
    "quota exceeded",
    "quota exhausted",
    "key_no_quota",
    "invalid api key",
    "expired api key",
    "resource has been exhausted",
    "resource exhausted",
    "resource_exhausted",
    "you exceeded your current quota",
    "check your plan and billing details",
    "quota exceeded for metric",
    "provider payment required",
    "payment method required",
    "insufficient credits",
    "insufficient balance",
    "credit balance is too low",
    "payment overdue",
    "payment declined",
    "payment required for this request",
    "payment required to access this model",
    "insufficient credit",
    "credits exhausted",
    "credit balance exhausted",
    "quota payment required",
    "status 402",
    "credits are required",
    "credit balance required",
    "no credits remaining",
    "402 payment required",
    "authentication failed",
    "incorrect api key",
    "key_invalid",
    "unauthorised",
    "authentication_error",
    "insufficient_quota",
    "provider_disabled",
    "access terminated",
    "account not active",
    "project is not permitted",
    "status 401",
    "status 403",
];

const TU_QUOTA_MESSAGE: &[&str] = &[
    "resource has been exhausted",
    "quota exhausted",
    "quota exceeded",
    "insufficient credits",
    "insufficient credit",
    "billing hard limit",
    "exceeded your current quota",
    "key_no_quota",
    "payment required",
    "provider payment required",
    "quota exceeded for this provider",
    "provider quota exceeded",
    "quota exceeded for this organization",
    "credit balance is too low",
    "billing not active",
    "account not active",
    "project has exceeded quota",
];

const SHAPE_PATTERNS: &[&str] = &[
    "unknown parameter: 'input[1].status'",
    "unknown parameter: \"input[1].status\"",
    "invalid 'max_output_tokens': integer below minimum value",
    "invalid schema for function",
    "invalid_function_parameters",
    "no tool call found for function call output",
    "function tools with reasoning_effort are not supported",
    "invalid value: 'input_text'. supported values are",
    "param\": \"input[0]\"",
    "param\": \"reasoning_effort\"",
];

#[cfg(test)]
#[path = "error_classification/parity_tests.rs"]
mod parity_tests;
