//! Port of `apps/api/modules/keyChecker.ts`.
//!
//! Checks provider API keys against the providers' own endpoints (validity, quota, tier,
//! rate limits, models, orgs, balance) and classifies the result into a health state.
//! Every request uses the shared pooled client from `modules::http` with a 10 s timeout
//! and never fails on an HTTP status (axios `validateStatus: () => true`); non-JSON bodies
//! are kept as strings like axios does.
//!
//! Fixes:
//! - Gemini keys were sent as a `?key=` query parameter, unescaped: a key containing `&`
//!   or `#` changed the request, and the key ended up in URLs that error messages and
//!   proxies log. The key now goes in the `x-goog-api-key` header (same API semantics).
//! - Transport error messages never include the request URL (`reqwest::Error::without_url`).
//! - Response bodies are read with a 16 MiB cap so a misbehaving endpoint cannot exhaust
//!   memory.
//! - Malformed payloads that made the TS throw a `TypeError` inside the try block (e.g. a
//!   non-array `data`, `null` list entries, non-string model names) are handled: bad
//!   entries are skipped instead of aborting the whole check.
//! - Transport errors are mapped to axios-like messages (`timeout of 10000ms exceeded`,
//!   `Network Error: ...`) so `isTransientKeyCheckError` / `classifyKeyHealth` keep
//!   classifying them as transient.

use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::modules::http::http_client;
use crate::support::js::{js_string, truthy};

const KEY_CHECK_TIMEOUT_MS: u64 = 10_000;
const MAX_KEY_CHECK_BODY_BYTES: usize = 16 * 1024 * 1024;

/// `KeyStatus`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct KeyStatus {
    pub is_valid: bool,
    pub provider: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub has_quota: Option<bool>,
    /// Number (or string) balance; NaN serialises as `null` like JSON.stringify(NaN).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub balance: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rpm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tpm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orgs: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_org: Option<String>,
    /// Anthropic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_pozzed: Option<bool>,
    /// Gemini.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub billing_enabled: Option<bool>,
    /// OpenRouter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_free_tier: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl KeyStatus {
    fn new(provider: &str, has_quota: Option<bool>) -> Self {
        KeyStatus {
            provider: provider.to_string(),
            has_quota,
            ..Default::default()
        }
    }
}

/// `KeyHealthState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KeyHealthState {
    #[serde(rename = "healthy")]
    Healthy,
    #[serde(rename = "no-quota")]
    NoQuota,
    #[serde(rename = "invalid")]
    Invalid,
    #[serde(rename = "indeterminate")]
    Indeterminate,
}

impl KeyHealthState {
    pub fn as_str(&self) -> &'static str {
        match self {
            KeyHealthState::Healthy => "healthy",
            KeyHealthState::NoQuota => "no-quota",
            KeyHealthState::Invalid => "invalid",
            KeyHealthState::Indeterminate => "indeterminate",
        }
    }
}

/// `KeyHealthStatus` (`KeyStatus & { health }`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeyHealthStatus {
    #[serde(flatten)]
    pub status: KeyStatus,
    pub health: KeyHealthState,
}

#[derive(Debug, Default, Clone, PartialEq)]
struct ApiErrorInfo {
    message: Option<String>,
    code: Option<String>,
    r#type: Option<String>,
    status: Option<String>,
}

const INVALID_KEY_ERROR_PATTERNS: &[&str] = &[
    "api_key_invalid",
    "not_authorized_invalid_key_type",
    "api_key_http_referrer_blocked",
    "api key not found",
    "api key not valid",
    "api key expired",
    "please renew the api key",
    "invalid api key",
    "invalid authentication",
    "incorrect api key",
    "does not allow user keys",
    "permissioned key",
    "requests from referer",
    "http referrer blocked",
    "unauthorized",
    "authentication failed",
    "access token is invalid",
    "invalid x-api-key",
    "invalid key",
    "has been suspended",
    "generative language api has not been used in project",
    "it is disabled. enable it by visiting",
    "permission denied",
];

const TRANSIENT_KEY_ERROR_PATTERNS: &[&str] = &[
    "timeout",
    "timed out",
    "socket hang up",
    "network error",
    "temporarily unavailable",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "internal server error",
    "upstream error",
    "upstream connect error",
    "connection reset",
    "connection aborted",
    "econnreset",
    "econnrefused",
    "etimedout",
    "enotfound",
    "eai_again",
    "server overloaded",
    "overloaded",
    "try again later",
    "status 500",
    "status 502",
    "status 503",
    "status 504",
];

const OAI_TIERS: &[(&str, f64, f64)] = &[
    ("Tier 1", 500_000.0, 500.0),
    ("Tier 2", 1_000_000.0, 5_000.0),
    ("Tier 3", 2_000_000.0, 5_000.0),
    ("Tier 4", 4_000_000.0, 10_000.0),
    ("Tier 5", 40_000_000.0, 15_000.0),
];

const OAI_RESPONSES_MODEL_PREFERENCE: &[&str] = &[
    "gpt-4o-mini",
    "gpt-4o",
    "gpt-4.1-mini",
    "gpt-4.1",
    "gpt-5.2",
    "gpt-5",
    "o3-mini",
    "o3",
    "o1",
    "gpt-4.1-nano",
    "gpt-3.5-turbo",
];

/// JS `parseInt(String(s), 10)`: optional whitespace and sign, then leading digits.
fn js_parse_int(s: &str) -> f64 {
    let t = s.trim_start();
    let (sign, rest) = match t.as_bytes().first() {
        Some(b'-') => (-1.0, &t[1..]),
        Some(b'+') => (1.0, &t[1..]),
        _ => (1.0, t),
    };
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return f64::NAN;
    }
    sign * digits.parse::<f64>().unwrap_or(f64::NAN)
}

/// JS `parseFloat(String(s))`.
fn js_parse_float(s: &str) -> f64 {
    let t = s.trim_start();
    for lit in ["Infinity", "+Infinity"] {
        if t.starts_with(lit) {
            return f64::INFINITY;
        }
    }
    if t.starts_with("-Infinity") {
        return f64::NEG_INFINITY;
    }
    let bytes = t.as_bytes();
    let mut end = 0;
    if end < bytes.len() && (bytes[end] == b'+' || bytes[end] == b'-') {
        end += 1;
    }
    let mut saw_digit = false;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
        saw_digit = true;
    }
    if end < bytes.len() && bytes[end] == b'.' {
        end += 1;
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
            saw_digit = true;
        }
    }
    if !saw_digit {
        return f64::NAN;
    }
    if end < bytes.len() && (bytes[end] == b'e' || bytes[end] == b'E') {
        let mut exp_end = end + 1;
        if exp_end < bytes.len() && (bytes[exp_end] == b'+' || bytes[exp_end] == b'-') {
            exp_end += 1;
        }
        let digits_start = exp_end;
        while exp_end < bytes.len() && bytes[exp_end].is_ascii_digit() {
            exp_end += 1;
        }
        if exp_end > digits_start {
            end = exp_end;
        }
    }
    t[..end].parse::<f64>().unwrap_or(f64::NAN)
}

/// `String(value)` for an optional JSON value (`undefined` -> "undefined").
fn js_string_opt(v: Option<&Value>) -> String {
    v.map(js_string).unwrap_or_else(|| "undefined".to_string())
}

fn header_str<'a>(headers: &'a reqwest::header::HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
}

fn parse_rate_limit_headers(headers: &reqwest::header::HeaderMap) -> (Option<f64>, Option<f64>) {
    let rpm = js_parse_int(header_str(headers, "x-ratelimit-limit-requests").unwrap_or("0"));
    let tpm = js_parse_int(
        header_str(headers, "x-ratelimit-limit-tokens")
            .or_else(|| header_str(headers, "x-ratelimit-limit-tokens-per-minute"))
            .unwrap_or("0"),
    );
    (
        if rpm > 0.0 { Some(rpm) } else { None },
        if tpm > 0.0 { Some(tpm) } else { None },
    )
}

fn pick_openai_probe_model(models: Option<&Vec<String>>) -> Option<String> {
    let models = models.filter(|m| !m.is_empty())?;
    for candidate in OAI_RESPONSES_MODEL_PREFERENCE {
        let suffix = format!("/{candidate}");
        if let Some(found) = models
            .iter()
            .find(|m| m.as_str() == *candidate || m.ends_with(&suffix))
        {
            return Some(found.clone());
        }
    }
    models.first().filter(|m| !m.is_empty()).cloned()
}

fn extract_error_info(payload: &Value) -> ApiErrorInfo {
    let err = match payload.get("error") {
        Some(e) if truthy(Some(e)) => e,
        _ => payload,
    };
    if !(err.is_object() || err.is_array()) {
        return ApiErrorInfo::default();
    }
    let s = |k: &str| err.get(k).and_then(Value::as_str).map(str::to_string);
    ApiErrorInfo {
        message: s("message"),
        code: s("code"),
        r#type: s("type"),
        status: s("status"),
    }
}

fn is_invalid_key_error_message(message: &str) -> bool {
    let normalized = message.to_lowercase();
    if normalized.is_empty() {
        return false;
    }
    INVALID_KEY_ERROR_PATTERNS
        .iter()
        .any(|p| normalized.contains(p))
}

/// `isTransientKeyCheckError(error)` for an error message.
pub fn is_transient_key_check_error(message: &str) -> bool {
    let message = message.to_lowercase();
    if message.is_empty() {
        return false;
    }
    TRANSIENT_KEY_ERROR_PATTERNS
        .iter()
        .any(|p| message.contains(p))
}

fn is_quota_exhausted(info: &ApiErrorInfo) -> bool {
    let lower = |v: &Option<String>| v.as_deref().unwrap_or("").to_lowercase();
    let message = lower(&info.message);
    let code = lower(&info.code);
    let ty = lower(&info.r#type);
    let status = lower(&info.status);

    if message.contains("rate limit") || message.contains("rate_limit") {
        return false;
    }
    if code == "rate_limit_exceeded" || ty == "rate_limit_exceeded" {
        return false;
    }
    for marker in [
        "insufficient_quota",
        "billing_hard_limit_reached",
        "quota_exceeded",
    ] {
        if code == marker || ty == marker {
            return true;
        }
    }
    if status == "resource_exhausted" {
        return true;
    }
    [
        "exceeded your current quota",
        "quota exceeded",
        "insufficient quota",
        "credit balance is too low",
        "balance is too low",
        "billing hard limit",
        "resource exhausted",
        "insufficient credits",
    ]
    .iter()
    .any(|m| message.contains(m))
}

/// `classifyKeyHealth(status)`.
pub fn classify_key_health(status: &KeyStatus) -> KeyHealthState {
    let message = status.error.as_deref().unwrap_or("").trim().to_string();
    let normalized = message.to_lowercase();

    if status.is_valid && status.has_quota != Some(false) {
        return KeyHealthState::Healthy;
    }
    if status.is_valid && status.has_quota == Some(false) {
        return KeyHealthState::NoQuota;
    }
    if normalized.is_empty() {
        return KeyHealthState::Indeterminate;
    }
    if normalized.contains("unsupported provider for check") {
        return KeyHealthState::Indeterminate;
    }
    if is_transient_key_check_error(&normalized) {
        return KeyHealthState::Indeterminate;
    }
    if is_quota_exhausted(&ApiErrorInfo {
        message: Some(normalized.clone()),
        ..Default::default()
    }) {
        return KeyHealthState::NoQuota;
    }
    if is_invalid_key_error_message(&normalized) {
        return KeyHealthState::Invalid;
    }
    KeyHealthState::Indeterminate
}

// ---------------------------------------------------------------------------------------
// HTTP plumbing (axios equivalents)
// ---------------------------------------------------------------------------------------

struct HttpResult {
    status: u16,
    status_text: String,
    headers: reqwest::header::HeaderMap,
    data: Value,
}

fn transport_error_message(err: reqwest::Error) -> String {
    let err = err.without_url();
    if err.is_timeout() {
        return format!("timeout of {KEY_CHECK_TIMEOUT_MS}ms exceeded");
    }
    let mut chain = err.to_string();
    let mut source = std::error::Error::source(&err);
    while let Some(s) = source {
        chain.push_str(": ");
        chain.push_str(&s.to_string());
        source = s.source();
    }
    format!("Network Error: {chain}")
}

async fn send(builder: reqwest::RequestBuilder) -> Result<HttpResult, String> {
    let mut res = builder
        .timeout(Duration::from_millis(KEY_CHECK_TIMEOUT_MS))
        .send()
        .await
        .map_err(transport_error_message)?;
    let status = res.status();
    let headers = res.headers().clone();
    let mut body: Vec<u8> = Vec::new();
    while let Some(chunk) = res.chunk().await.map_err(transport_error_message)? {
        if body.len() + chunk.len() > MAX_KEY_CHECK_BODY_BYTES {
            return Err(format!(
                "Response body exceeded {MAX_KEY_CHECK_BODY_BYTES} bytes"
            ));
        }
        body.extend_from_slice(&chunk);
    }
    let text = String::from_utf8_lossy(&body).into_owned();
    // axios: JSON when it parses, else the raw string ('' for an empty body).
    let data = if text.trim().is_empty() {
        Value::String(text)
    } else {
        serde_json::from_str(&text).unwrap_or(Value::String(text))
    };
    Ok(HttpResult {
        status: status.as_u16(),
        status_text: status.canonical_reason().unwrap_or("").to_string(),
        headers,
        data,
    })
}

fn bearer(builder: reqwest::RequestBuilder, api_key: &str) -> reqwest::RequestBuilder {
    builder.header("Authorization", format!("Bearer {api_key}"))
}

/// `data?.error?.message` as a string when truthy.
fn error_message_of(data: &Value) -> Option<String> {
    data.get("error")
        .and_then(|e| e.get("message"))
        .filter(|m| truthy(Some(m)))
        .map(js_string)
}

fn unauthorized(mut status: KeyStatus) -> KeyStatus {
    status.error = Some("Unauthorized".into());
    status
}

// ---------------------------------------------------------------------------------------
// Provider checks
// ---------------------------------------------------------------------------------------

/// `checkOpenAI(apiKey)`: models list, a 16-token Responses probe (quota / tier via rate
/// limit headers) and the orgs of `/v1/me`.
pub async fn check_openai(api_key: &str) -> KeyStatus {
    let mut status = KeyStatus::new("openai", Some(true));
    if let Err(e) = check_openai_inner(api_key, &mut status).await {
        status.error = Some(e);
    }
    status
}

async fn check_openai_inner(api_key: &str, status: &mut KeyStatus) -> Result<(), String> {
    let client = http_client();
    // 1. Models
    let models_res = send(bearer(
        client.get("https://api.openai.com/v1/models"),
        api_key,
    ))
    .await?;
    if models_res.status == 401 {
        *status = unauthorized(status.clone());
        return Ok(());
    }
    if models_res.status == 200 && truthy(models_res.data.get("data")) {
        status.is_valid = true;
        match models_res.data.get("data") {
            Some(Value::Array(items)) => {
                status.models = Some(
                    items
                        .iter()
                        .filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_string))
                        .collect(),
                );
            }
            _ => return Err("Invalid models list in OpenAI response".into()),
        }
    } else if models_res.status == 403 {
        // 403 on models may still be usable for chat (project-scoped key).
        status.is_valid = true;
        status.error = Some("Forbidden from listing models".into());
    }

    // 2. Quota / tier via a minimal Responses call.
    let probe_model = pick_openai_probe_model(status.models.as_ref())
        .unwrap_or_else(|| "gpt-4o-mini".to_string());
    let responses_res = send(
        bearer(client.post("https://api.openai.com/v1/responses"), api_key).json(&json!({
            "model": probe_model,
            "input": [{ "role": "user", "content": [{ "type": "input_text", "text": "ping" }] }],
            "max_output_tokens": 16,
        })),
    )
    .await?;
    if responses_res.status == 401 {
        let mut out = status.clone();
        out.is_valid = false;
        *status = unauthorized(out);
        return Ok(());
    }
    let responses_err = extract_error_info(&responses_res.data);
    let (rpm, tpm) = parse_rate_limit_headers(&responses_res.headers);
    if let Some(rpm) = rpm {
        status.rpm = Some(rpm);
    }
    if let Some(tpm) = tpm {
        status.tpm = Some(tpm);
        if let Some((tier, _, _)) = OAI_TIERS.iter().find(|(_, t, _)| *t == tpm) {
            status.tier = Some(tier.to_string());
        }
        if status.tier.is_none() {
            status.tier = Some("Tier Unknown".into());
        }
    }
    if responses_res.status >= 400 {
        let combined = [
            &responses_err.message,
            &responses_err.code,
            &responses_err.r#type,
            &responses_err.status,
        ]
        .iter()
        .filter_map(|v| v.as_deref())
        .filter(|v| !v.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
        if is_invalid_key_error_message(&combined) {
            status.is_valid = false;
            status.error = Some(
                responses_err
                    .message
                    .clone()
                    .filter(|m| !m.is_empty())
                    .or_else(|| responses_err.code.clone().filter(|c| !c.is_empty()))
                    .unwrap_or_else(|| "Unauthorized".into()),
            );
            return Ok(());
        }
        if is_quota_exhausted(&responses_err) {
            status.has_quota = Some(false);
        }
        status.is_valid = true;
    }

    // 3. Orgs
    let me_res = send(bearer(client.get("https://api.openai.com/v1/me"), api_key)).await?;
    if me_res.status == 200 {
        if let Some(Value::Array(list)) = me_res.data.get("orgs").and_then(|o| o.get("data")) {
            status.orgs = Some(
                list.iter()
                    .filter_map(|o| o.get("name").and_then(Value::as_str).map(str::to_string))
                    .collect(),
            );
            if let Some(default_org) = list.iter().find(|o| truthy(o.get("is_default"))) {
                status.default_org = default_org
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::to_string);
            }
        }
    }
    Ok(())
}

/// `checkAnthropic(apiKey)`: a 1-token Messages call; tier from the request rate limit.
pub async fn check_anthropic(api_key: &str) -> KeyStatus {
    let mut status = KeyStatus::new("anthropic", Some(true));
    let res = send(
        http_client()
            .post("https://api.anthropic.com/v1/messages")
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json")
            .json(&json!({
                "model": "claude-3-haiku-20240307",
                "messages": [{ "role": "user", "content": "hi" }],
                "max_tokens": 1,
            })),
    )
    .await;
    let res = match res {
        Ok(r) => r,
        Err(e) => {
            status.error = Some(e);
            return status;
        }
    };
    if res.status == 200 {
        status.is_valid = true;
    } else if res.status == 400 || res.status == 429 {
        let msg = error_message_of(&res.data).unwrap_or_default();
        if msg.contains("credit balance is too low") {
            status.has_quota = Some(false);
        }
        if res.status == 429 {
            status.has_quota = Some(true); // rate limited but the key is valid
        }
        status.is_valid = true;
    } else if res.status == 401 {
        return unauthorized(status);
    }

    if is_quota_exhausted(&extract_error_info(&res.data)) {
        status.has_quota = Some(false);
        status.is_valid = true;
    }

    if let Some(limit) = header_str(&res.headers, "anthropic-ratelimit-requests-limit") {
        let rpm = js_parse_int(limit);
        status.rpm = Some(rpm);
        status.tier = Some(
            if rpm == 5.0 {
                "Free Tier"
            } else if rpm == 50.0 {
                "Tier 1"
            } else if rpm == 1000.0 {
                "Tier 2"
            } else if rpm == 2000.0 {
                "Tier 3"
            } else if rpm == 4000.0 {
                "Tier 4"
            } else {
                "Scale Tier"
            }
            .to_string(),
        );
    }
    status
}

/// `checkGemini(apiKey)`: models list, then an Imagen probe to infer billing.
pub async fn check_gemini(api_key: &str) -> KeyStatus {
    let mut status = KeyStatus::new("gemini", Some(true));
    if let Err(e) = check_gemini_inner(api_key, &mut status).await {
        status.error = Some(e);
    }
    status
}

async fn check_gemini_inner(api_key: &str, status: &mut KeyStatus) -> Result<(), String> {
    let client = http_client();
    let models_res = send(
        client
            .get("https://generativelanguage.googleapis.com/v1beta/models")
            .header("x-goog-api-key", api_key),
    )
    .await?;
    if models_res.status == 200 && truthy(models_res.data.get("models")) {
        status.is_valid = true;
        // A key that can list models has quota for at least generateContent.
        status.has_quota = Some(true);
        if let Some(Value::Array(models)) = models_res.data.get("models") {
            status.models = Some(
                models
                    .iter()
                    .filter_map(|m| m.get("name").and_then(Value::as_str))
                    .map(|n| n.replacen("models/", "", 1))
                    .collect(),
            );
        }

        // Billing via an Imagen call (paid-tier only). Kept isolated from text-model quota:
        // a billed-only Imagen check can 429 or reject free-tier keys while text works.
        let bill_res = send(
            client
                .post("https://generativelanguage.googleapis.com/v1beta/models/imagen-4.0-generate-001:predict")
                .header("x-goog-api-key", api_key)
                .json(&json!({ "instances": [{ "prompt": "" }] })),
        )
        .await?;
        if bill_res.status == 400 {
            let msg = error_message_of(&bill_res.data).unwrap_or_default();
            if !msg.contains("only accessible to billed users") {
                status.billing_enabled = Some(true);
            } else {
                status.billing_enabled = Some(false);
                status.tier = Some("Free Tier".into());
            }
        } else if bill_res.status == 429 {
            status.billing_enabled = Some(false);
        } else if bill_res.status == 200 {
            status.billing_enabled = Some(true);
        }
    } else if models_res.status == 429 {
        status.is_valid = true;
        status.has_quota = Some(false);
        status.error = Some(
            error_message_of(&models_res.data).unwrap_or_else(|| "Gemini quota exceeded".into()),
        );
    } else if is_quota_exhausted(&extract_error_info(&models_res.data)) {
        status.is_valid = true;
        status.has_quota = Some(false);
        status.error = Some(
            error_message_of(&models_res.data).unwrap_or_else(|| "Gemini quota exceeded".into()),
        );
    } else {
        status.error = Some(error_message_of(&models_res.data).unwrap_or(models_res.status_text));
    }
    Ok(())
}

fn number_field(d: &Value, key: &str) -> Option<f64> {
    match d.get(key) {
        Some(Value::Number(n)) => n.as_f64(),
        _ => None,
    }
}

/// `checkOpenRouter(apiKey)`: `/auth/key` limit, usage, balance and rate limit.
pub async fn check_open_router(api_key: &str) -> KeyStatus {
    let mut status = KeyStatus::new("openrouter", Some(true));
    let res = match send(bearer(
        http_client().get("https://openrouter.ai/api/v1/auth/key"),
        api_key,
    ))
    .await
    {
        Ok(r) => r,
        Err(e) => {
            status.error = Some(e);
            return status;
        }
    };
    if res.status == 200 && truthy(res.data.get("data")) {
        status.is_valid = true;
        let d = res.data.get("data").cloned().unwrap_or(Value::Null);
        let limit = number_field(&d, "limit");
        let usage = number_field(&d, "usage");
        let computed = match (limit, usage) {
            (Some(l), Some(u)) => Some(l - u),
            _ => None,
        };
        status.balance = computed;
        status.is_free_tier = d.get("is_free_tier").and_then(Value::as_bool);
        if let (Some(l), Some(u)) = (limit, usage) {
            status.has_quota = Some(u < l);
        }
        let direct = number_field(&d, "balance").or_else(|| number_field(&d, "credits"));
        if let Some(b) = direct {
            status.balance = Some(b);
            if b <= 0.0 {
                status.has_quota = Some(false);
            }
        }
        if let Some(c) = computed {
            if c <= 0.0 {
                status.has_quota = Some(false);
            }
        }
        if let Some(rate_limit) = d.get("rate_limit").filter(|r| truthy(Some(r))) {
            status.rpm = Some(js_parse_int(&js_string_opt(rate_limit.get("requests"))));
        }
    } else if res.status == 401 || res.status == 403 {
        status.error = Some("Unauthorized".into());
    }
    status
}

/// `checkDeepseek(apiKey)`: `/user/balance` (CNY converted at 0.14).
pub async fn check_deepseek(api_key: &str) -> KeyStatus {
    let mut status = KeyStatus::new("deepseek", Some(true));
    let res = match send(bearer(
        http_client().get("https://api.deepseek.com/user/balance"),
        api_key,
    ))
    .await
    {
        Ok(r) => r,
        Err(e) => {
            status.error = Some(e);
            return status;
        }
    };
    if res.status == 200 {
        status.is_valid = true;
        let d = &res.data;
        if truthy(d.get("is_available")) {
            let total = match d.get("balance_infos") {
                Some(Value::Array(infos)) => infos.iter().fold(0.0, |acc, b| {
                    let mut amount = js_parse_float(&js_string_opt(b.get("total_balance")));
                    if b.get("currency").and_then(Value::as_str) == Some("CNY") {
                        amount *= 0.14;
                    }
                    acc + amount
                }),
                _ => 0.0,
            };
            // `reduce(...) || 0`: NaN and 0 both become 0.
            let total = if total.is_nan() { 0.0 } else { total };
            status.balance = Some(total);
            if total <= 0.0 {
                status.has_quota = Some(false);
            }
        } else {
            status.has_quota = Some(false);
        }
    } else if res.status == 401 || res.status == 403 {
        status.error = Some("Unauthorized".into());
    } else if res.status == 402 || res.status == 429 {
        status.is_valid = true;
        status.has_quota = Some(false);
    }
    status
}

/// `checkXAI(apiKey)`: `/v1/api-key` disabled / blocked flags.
pub async fn check_xai(api_key: &str) -> KeyStatus {
    let mut status = KeyStatus::new("xai", None);
    let res = match send(bearer(
        http_client().get("https://api.x.ai/v1/api-key"),
        api_key,
    ))
    .await
    {
        Ok(r) => r,
        Err(e) => {
            status.error = Some(e);
            return status;
        }
    };
    if res.status == 200 {
        let d = &res.data;
        if d.is_null() {
            status.error = Some("Invalid api-key response from xAI".into());
        } else if !truthy(d.get("api_key_disabled")) && !truthy(d.get("team_blocked")) {
            status.is_valid = true;
        }
    } else if res.status == 401 || res.status == 403 {
        status.error = Some("Unauthorized".into());
    }
    status
}

/// `checkKey(provider, apiKey)`: dispatch by provider id (case-insensitive).
pub async fn check_key(provider: &str, api_key: &str) -> KeyStatus {
    match provider.to_lowercase().as_str() {
        "openai" => check_openai(api_key).await,
        "anthropic" => check_anthropic(api_key).await,
        "gemini" | "google" => check_gemini(api_key).await,
        "openrouter" => check_open_router(api_key).await,
        "deepseek" => check_deepseek(api_key).await,
        "xai" => check_xai(api_key).await,
        _ => KeyStatus {
            is_valid: false,
            provider: provider.to_string(),
            error: Some("Unsupported provider for check".into()),
            ..Default::default()
        },
    }
}

/// `checkKeyHealth(provider, apiKey)`.
pub async fn check_key_health(provider: &str, api_key: &str) -> KeyHealthStatus {
    let status = check_key(provider, api_key).await;
    let health = classify_key_health(&status);
    KeyHealthStatus { status, health }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st(is_valid: bool, has_quota: Option<bool>, error: Option<&str>) -> KeyStatus {
        KeyStatus {
            is_valid,
            provider: "x".into(),
            has_quota,
            error: error.map(str::to_string),
            ..Default::default()
        }
    }

    // Expected states verified against the TS classifyKeyHealth under bun.
    #[test]
    fn health_classification() {
        use KeyHealthState::*;
        assert_eq!(classify_key_health(&st(true, None, None)), Healthy);
        assert_eq!(
            classify_key_health(&st(true, Some(true), Some("x"))),
            Healthy
        );
        assert_eq!(classify_key_health(&st(true, Some(false), None)), NoQuota);
        assert_eq!(classify_key_health(&st(false, None, None)), Indeterminate);
        assert_eq!(
            classify_key_health(&st(false, None, Some("Unsupported provider for check"))),
            Indeterminate
        );
        assert_eq!(
            classify_key_health(&st(false, None, Some("timeout of 10000ms exceeded"))),
            Indeterminate
        );
        assert_eq!(
            classify_key_health(&st(false, None, Some("You exceeded your current quota"))),
            NoQuota
        );
        assert_eq!(
            classify_key_health(&st(false, None, Some("Rate limit: quota exceeded"))),
            Indeterminate
        );
        assert_eq!(
            classify_key_health(&st(false, None, Some("Unauthorized"))),
            Invalid
        );
        assert_eq!(
            classify_key_health(&st(
                false,
                None,
                Some("API key not valid. Please pass a valid API key.")
            )),
            Invalid
        );
        assert_eq!(
            classify_key_health(&st(false, None, Some("Internal Server Error: invalid key"))),
            Indeterminate
        );
        assert_eq!(
            classify_key_health(&st(false, None, Some("something odd"))),
            Indeterminate
        );
        assert!(is_transient_key_check_error(
            "Network Error: connection refused"
        ));
        assert!(!is_transient_key_check_error(""));
    }

    #[test]
    fn quota_and_errors() {
        let info =
            |m: Option<&str>, c: Option<&str>, t: Option<&str>, s: Option<&str>| ApiErrorInfo {
                message: m.map(Into::into),
                code: c.map(Into::into),
                r#type: t.map(Into::into),
                status: s.map(Into::into),
            };
        assert!(is_quota_exhausted(&info(
            None,
            Some("insufficient_quota"),
            None,
            None
        )));
        assert!(!is_quota_exhausted(&info(
            None,
            Some("rate_limit_exceeded"),
            Some("insufficient_quota"),
            None
        )));
        assert!(is_quota_exhausted(&info(
            None,
            None,
            None,
            Some("RESOURCE_EXHAUSTED")
        )));
        assert!(is_quota_exhausted(&info(
            Some("Your credit balance is too low"),
            None,
            None,
            None
        )));
        assert!(!is_quota_exhausted(&info(
            Some("rate_limit hit; quota exceeded"),
            None,
            None,
            None
        )));
        assert_eq!(
            extract_error_info(
                &json!({"error":{"message":"m","code":429,"type":"t","status":"S"}})
            ),
            info(Some("m"), None, Some("t"), Some("S"))
        );
        assert_eq!(
            extract_error_info(&json!({"message":"top"})),
            info(Some("top"), None, None, None)
        );
        assert_eq!(extract_error_info(&json!("str")), ApiErrorInfo::default());
        assert_eq!(
            extract_error_info(&json!({"error":"plain"})),
            ApiErrorInfo::default()
        );
    }

    #[test]
    fn parsing_helpers() {
        assert_eq!(js_parse_int(" 500abc"), 500.0);
        assert_eq!(js_parse_int("-5"), -5.0);
        assert!(js_parse_int("abc").is_nan());
        assert_eq!(js_parse_int("1.9"), 1.0);
        assert_eq!(js_parse_float("12.5CNY"), 12.5);
        assert_eq!(js_parse_float("1e3"), 1000.0);
        assert_eq!(js_parse_float("1e"), 1.0);
        assert_eq!(js_parse_float(".5"), 0.5);
        assert!(js_parse_float("undefined").is_nan());
        let models = vec![
            "text-embedding-3".to_string(),
            "openai/gpt-4o".to_string(),
            "gpt-4.1".to_string(),
        ];
        assert_eq!(
            pick_openai_probe_model(Some(&models)).as_deref(),
            Some("openai/gpt-4o")
        );
        assert_eq!(
            pick_openai_probe_model(Some(&vec!["zzz".to_string()])).as_deref(),
            Some("zzz")
        );
        assert_eq!(pick_openai_probe_model(Some(&vec![])), None);
        let mut h = reqwest::header::HeaderMap::new();
        h.insert("x-ratelimit-limit-requests", "5000".parse().unwrap());
        h.insert(
            "x-ratelimit-limit-tokens-per-minute",
            "2000000".parse().unwrap(),
        );
        assert_eq!(
            parse_rate_limit_headers(&h),
            (Some(5000.0), Some(2_000_000.0))
        );
    }

    #[test]
    fn serialization_shape() {
        let s = KeyHealthStatus {
            status: KeyStatus {
                is_valid: true,
                provider: "openai".into(),
                has_quota: Some(true),
                rpm: Some(f64::NAN),
                ..Default::default()
            },
            health: KeyHealthState::Healthy,
        };
        assert_eq!(
            serde_json::to_string(&s).unwrap(),
            r#"{"isValid":true,"provider":"openai","hasQuota":true,"rpm":null,"health":"healthy"}"#
        );
    }

    #[tokio::test]
    async fn unsupported_provider() {
        let s = check_key_health("mistral", "k").await;
        assert_eq!(
            s.status.error.as_deref(),
            Some("Unsupported provider for check")
        );
        assert_eq!(s.health, KeyHealthState::Indeterminate);
        assert_eq!(s.status.has_quota, None);
    }

    async fn serve_once(status_line: &str, extra_headers: &str, body: &str) -> String {
        let response = format!("HTTP/1.1 {status_line}\r\n{extra_headers}content-length: {}\r\nconnection: close\r\n\r\n{body}", body.len());
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            sock.write_all(response.as_bytes()).await.unwrap();
            let _ = sock.shutdown().await;
        });
        format!("http://{addr}/")
    }

    #[tokio::test]
    async fn send_parses_like_axios() {
        let url = serve_once(
            "429 Too Many Requests",
            "content-type: application/json\r\nanthropic-ratelimit-requests-limit: 50\r\n",
            r#"{"error":{"message":"slow down"}}"#,
        )
        .await;
        let res = send(reqwest::Client::new().get(&url)).await.unwrap();
        assert_eq!(res.status, 429);
        assert_eq!(res.status_text, "Too Many Requests");
        assert_eq!(error_message_of(&res.data).as_deref(), Some("slow down"));
        assert_eq!(
            header_str(&res.headers, "anthropic-ratelimit-requests-limit"),
            Some("50")
        );

        let url = serve_once("502 Bad Gateway", "", "not ok!").await;
        let res = send(reqwest::Client::new().get(&url)).await.unwrap();
        assert_eq!(res.data, json!("not ok!"));

        let err = send(reqwest::Client::new().get("http://127.0.0.1:1/"))
            .await
            .err()
            .unwrap();
        assert!(is_transient_key_check_error(&err), "{err}");
    }
}
