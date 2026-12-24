//! Port of `apps/api/modules/keyUsage.ts`.
//!
//! Per-key usage snapshot (billing-period tokens / requests / cost, today's request
//! count against the soft target and hard cap, progress ratios, warnings) and the key
//! details payload served to key holders, plus a live read of the keys data straight
//! from Redis (bypassing the data manager cache).
//!
//! Fixes:
//! - A tier's `soft_rpd` / `billing_period_request_target` of `null` means "no target"
//!   (the TS coerced `null` to a target of 0, so every key on such a tier showed a
//!   permanent "over target" warning), and a daily hard cap (`rpd`) of 0 / null is
//!   reported as no cap (`null`), as the limiter enforces it, instead of "hard cap 0,
//!   0 remaining".
//! - `loadKeysLiveSnapshot` only accepts a JSON object from Redis; anything else falls
//!   back to the data manager like a parse failure did.

use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::modules::data_manager::{data_manager, DataType};
use crate::modules::db;
use crate::modules::plan_access::build_public_plan_payload;
use crate::modules::rate_limit_redis::{ser_js_num, ser_js_num_opt};
use crate::modules::redaction::{hash_token, redact_token};
use crate::modules::user_data::{get_utc_day_bucket, normalize_hard_cap, normalize_optional_counter, normalize_usage_counter, normalize_usd_amount, num, UserData};
use crate::support::js::{date_parse, js_number, js_number_to_string, js_round, now_ms};

const KEYS_REDIS_HASH_KEY: &str = "api:data";
const KEYS_REDIS_FIELD: &str = "k";
const KEYS_REDIS_LEGACY_KEY: &str = "api:keys_data";

/// `KeyUsageSource`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum KeyUsageSource {
    #[serde(rename = "cache")]
    Cache,
    #[serde(rename = "redis")]
    Redis,
    #[serde(rename = "filesystem-fallback")]
    FilesystemFallback,
}

impl KeyUsageSource {
    pub fn as_str(&self) -> &'static str {
        match self {
            KeyUsageSource::Cache => "cache",
            KeyUsageSource::Redis => "redis",
            KeyUsageSource::FilesystemFallback => "filesystem-fallback",
        }
    }
}

/// `round(x * 1e6) / 1e6`
fn round6(x: f64) -> f64 {
    js_round(x * 1_000_000.0) / 1_000_000.0
}

/// `computeProgress(current, total)`
fn compute_progress(current: f64, total: Option<f64>) -> Option<f64> {
    match total {
        Some(t) if t > 0.0 => Some(round6(current / t)),
        _ => None,
    }
}

/// `computeAgeSeconds(timestamp)`
fn compute_age_seconds(timestamp: Option<&str>, now: i64) -> Option<f64> {
    let parsed = date_parse(timestamp?)?;
    Some((((now - parsed) as f64) / 1000.0).floor().max(0.0))
}

/// `normalizeDayBucket(value)`
fn normalize_day_bucket(value: Option<&Value>) -> Option<String> {
    let Some(Value::String(s)) = value else { return None };
    let t = crate::modules::user_data::js_trim(s);
    crate::modules::user_data::is_valid_utc_day_bucket(t).then(|| t.to_string())
}

/// `deriveKeyUsageSnapshot(...)` result (camelCase like the TS object).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct KeyUsageSnapshot {
    #[serde(serialize_with = "ser_js_num_opt")]
    pub max_tokens: Option<f64>,
    #[serde(serialize_with = "ser_js_num_opt")]
    pub remaining_tokens: Option<f64>,
    #[serde(serialize_with = "ser_js_num")]
    pub total_token_usage: f64,
    #[serde(serialize_with = "ser_js_num")]
    pub paid_token_usage: f64,
    #[serde(serialize_with = "ser_js_num")]
    pub billing_period_token_usage: f64,
    #[serde(serialize_with = "ser_js_num")]
    pub outstanding_token_usage: f64,
    #[serde(serialize_with = "ser_js_num")]
    pub total_request_count: f64,
    #[serde(serialize_with = "ser_js_num")]
    pub paid_request_count: f64,
    #[serde(serialize_with = "ser_js_num")]
    pub billing_period_request_count: f64,
    #[serde(serialize_with = "ser_js_num")]
    pub outstanding_request_count: f64,
    #[serde(serialize_with = "ser_js_num")]
    pub total_estimated_cost: f64,
    #[serde(serialize_with = "ser_js_num")]
    pub paid_estimated_cost: f64,
    #[serde(serialize_with = "ser_js_num")]
    pub billing_period_estimated_cost: f64,
    #[serde(serialize_with = "ser_js_num")]
    pub outstanding_estimated_cost: f64,
    pub current_day_request_date: String,
    #[serde(serialize_with = "ser_js_num")]
    pub current_day_request_count: f64,
    #[serde(serialize_with = "ser_js_num_opt")]
    pub daily_request_target: Option<f64>,
    #[serde(serialize_with = "ser_js_num_opt")]
    pub daily_request_target_remaining: Option<f64>,
    #[serde(serialize_with = "ser_js_num_opt")]
    pub daily_request_hard_cap: Option<f64>,
    #[serde(serialize_with = "ser_js_num_opt")]
    pub daily_request_hard_cap_remaining: Option<f64>,
    pub daily_request_warning_active: bool,
    #[serde(serialize_with = "ser_js_num")]
    pub daily_request_warning_exceeded_by: f64,
    #[serde(serialize_with = "ser_js_num_opt")]
    pub daily_request_target_progress: Option<f64>,
    #[serde(serialize_with = "ser_js_num_opt")]
    pub daily_request_hard_cap_progress: Option<f64>,
    #[serde(serialize_with = "ser_js_num_opt")]
    pub billing_period_request_target: Option<f64>,
    #[serde(serialize_with = "ser_js_num_opt")]
    pub billing_period_request_target_remaining: Option<f64>,
    #[serde(serialize_with = "ser_js_num_opt")]
    pub billing_period_request_target_progress: Option<f64>,
    #[serde(serialize_with = "ser_js_num_opt")]
    pub max_tokens_progress: Option<f64>,
    pub warnings: Vec<Value>,
    pub warning_ticker: Option<String>,
    pub billing_period_started_at: Option<String>,
    pub last_billing_settlement_at: Option<String>,
    #[serde(serialize_with = "ser_js_num_opt")]
    pub billing_period_age_seconds: Option<f64>,
    #[serde(serialize_with = "ser_js_num_opt")]
    pub billing_period_age_days: Option<f64>,
}

impl KeyUsageSnapshot {
    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// `deriveKeyUsageSnapshot(userData, tierLimits)`
pub fn derive_key_usage_snapshot(user_data: &UserData, tier_limits: Option<&Value>) -> KeyUsageSnapshot {
    derive_key_usage_snapshot_at(user_data, tier_limits, now_ms())
}

/// [`derive_key_usage_snapshot`] at a given time (ms).
pub fn derive_key_usage_snapshot_at(user_data: &UserData, tier_limits: Option<&Value>, now: i64) -> KeyUsageSnapshot {
    let tier_field = |k: &str| tier_limits.and_then(|t| t.get(k));
    // `tierLimits?.max_tokens ?? null`
    let max_tokens = match tier_field("max_tokens") {
        None | Some(Value::Null) => None,
        Some(v) => Some(js_number(v)),
    };
    let total_token_usage = normalize_usage_counter(user_data.get("tokenUsage"));
    let total_request_count = normalize_usage_counter(user_data.get("requestCount"));
    let paid_token_usage = total_token_usage.min(normalize_usage_counter(user_data.get("paidTokenUsage")));
    let paid_request_count = total_request_count.min(normalize_usage_counter(user_data.get("paidRequestCount")));
    let billing_period_token_usage = (total_token_usage - paid_token_usage).max(0.0);
    let billing_period_request_count = (total_request_count - paid_request_count).max(0.0);
    let total_estimated_cost = normalize_usd_amount(user_data.get("estimatedCost"));
    let paid_estimated_cost = total_estimated_cost.min(normalize_usd_amount(user_data.get("paidEstimatedCost")));
    let billing_period_estimated_cost = round6((total_estimated_cost - paid_estimated_cost).max(0.0));
    let remaining_tokens = max_tokens.map(|m| (m - billing_period_token_usage).max(0.0));
    let current_day_bucket = get_utc_day_bucket(now);
    let stored_day_bucket = normalize_day_bucket(user_data.get("dailyRequestDate"));
    let current_day_request_count =
        if stored_day_bucket.as_deref() == Some(current_day_bucket.as_str()) { normalize_usage_counter(user_data.get("dailyRequestCount")) } else { 0.0 };
    let daily_request_target = normalize_optional_counter(tier_field("soft_rpd"));
    let daily_request_hard_cap = normalize_hard_cap(tier_field("rpd"));
    let billing_period_request_target = normalize_optional_counter(tier_field("billing_period_request_target"));
    let daily_request_target_remaining = daily_request_target.map(|t| (t - current_day_request_count).max(0.0));
    let daily_request_hard_cap_remaining = daily_request_hard_cap.map(|t| (t - current_day_request_count).max(0.0));
    let billing_period_request_target_remaining = billing_period_request_target.map(|t| (t - billing_period_request_count).max(0.0));
    let daily_request_warning_active = daily_request_target.is_some_and(|t| current_day_request_count > t);
    let daily_request_warning_exceeded_by = match (daily_request_warning_active, daily_request_target) {
        (true, Some(t)) => current_day_request_count - t,
        _ => 0.0,
    };
    let mut warnings = Vec::new();
    if let (true, Some(target)) = (daily_request_warning_active, daily_request_target) {
        let hard_cap_text = daily_request_hard_cap.map(|h| format!(", hard cap {}", js_number_to_string(h))).unwrap_or_default();
        let message = format!(
            "Daily billed requests are over target for today ({}/{}{hard_cap_text}).",
            js_number_to_string(current_day_request_count),
            js_number_to_string(target)
        );
        let mut w = Map::new();
        w.insert("code".into(), json!("daily_request_target_exceeded"));
        w.insert("level".into(), json!("warning"));
        w.insert("date".into(), json!(current_day_bucket));
        w.insert("metric".into(), json!("rpd"));
        w.insert("current".into(), num(current_day_request_count));
        w.insert("threshold".into(), num(target));
        w.insert("hardCap".into(), daily_request_hard_cap.map(num).unwrap_or(Value::Null));
        w.insert("message".into(), json!(message));
        warnings.push(Value::Object(w));
    }
    let warning_ticker = warnings.first().and_then(|w| w.get("message")).and_then(Value::as_str).map(str::to_string);
    let string_field = |k: &str| user_data.get(k).and_then(Value::as_str).map(str::to_string);
    let billing_period_started_at = string_field("billingPeriodStartedAt");
    let last_billing_settlement_at = string_field("lastBillingSettlementAt");
    let billing_period_age_seconds = compute_age_seconds(billing_period_started_at.as_deref(), now);
    let billing_period_age_days = billing_period_age_seconds.map(|s| round6(s / 86400.0));

    KeyUsageSnapshot {
        max_tokens,
        remaining_tokens,
        total_token_usage,
        paid_token_usage,
        billing_period_token_usage,
        outstanding_token_usage: billing_period_token_usage,
        total_request_count,
        paid_request_count,
        billing_period_request_count,
        outstanding_request_count: billing_period_request_count,
        total_estimated_cost,
        paid_estimated_cost,
        billing_period_estimated_cost,
        outstanding_estimated_cost: billing_period_estimated_cost,
        current_day_request_date: current_day_bucket,
        current_day_request_count,
        daily_request_target,
        daily_request_target_remaining,
        daily_request_hard_cap,
        daily_request_hard_cap_remaining,
        daily_request_warning_active,
        daily_request_warning_exceeded_by,
        daily_request_target_progress: compute_progress(current_day_request_count, daily_request_target),
        daily_request_hard_cap_progress: compute_progress(current_day_request_count, daily_request_hard_cap),
        billing_period_request_target,
        billing_period_request_target_remaining,
        billing_period_request_target_progress: compute_progress(billing_period_request_count, billing_period_request_target),
        max_tokens_progress: compute_progress(billing_period_token_usage, max_tokens),
        warnings,
        warning_ticker,
        billing_period_started_at,
        last_billing_settlement_at,
        billing_period_age_seconds,
        billing_period_age_days,
    }
}

fn opt_num(v: Option<f64>) -> Value {
    v.map(num).unwrap_or(Value::Null)
}

/// `buildKeyDetailsPayload(apiKey, userData, tierLimits, source)`
pub fn build_key_details_payload(api_key: &str, user_data: &UserData, tier_limits: Option<&Value>, source: KeyUsageSource) -> Value {
    build_key_details_payload_at(api_key, user_data, tier_limits, source, now_ms())
}

/// [`build_key_details_payload`] at a given time (ms).
pub fn build_key_details_payload_at(api_key: &str, user_data: &UserData, tier_limits: Option<&Value>, source: KeyUsageSource, now: i64) -> Value {
    let s = derive_key_usage_snapshot_at(user_data, tier_limits, now);
    let tier_id = user_data.tier_key();
    let plan = build_public_plan_payload(&tier_id, tier_limits, None);

    // `undefined` fields are dropped by JSON.stringify.
    let mut user = Map::new();
    if let Some(v) = user_data.get("userId") {
        user.insert("id".into(), v.clone());
    }
    if let Some(v) = user_data.get("role") {
        user.insert("role".into(), v.clone());
    }
    let mut tier = Map::new();
    if let Some(v) = user_data.get("tier") {
        tier.insert("id".into(), v.clone());
    }
    tier.insert("name".into(), plan.get("name").cloned().unwrap_or(Value::Null));
    tier.insert("limits".into(), plan.get("limits").cloned().unwrap_or(Value::Null));

    let mut usage = Map::new();
    let entries: [(&str, Value); 31] = [
        ("token_usage", num(s.total_token_usage)),
        ("total_token_usage", num(s.total_token_usage)),
        ("paid_token_usage", num(s.paid_token_usage)),
        ("billing_period_token_usage", num(s.billing_period_token_usage)),
        ("outstanding_token_usage", num(s.outstanding_token_usage)),
        ("request_count", num(s.total_request_count)),
        ("total_request_count", num(s.total_request_count)),
        ("paid_request_count", num(s.paid_request_count)),
        ("billing_period_request_count", num(s.billing_period_request_count)),
        ("outstanding_request_count", num(s.outstanding_request_count)),
        ("current_day_request_date", json!(s.current_day_request_date)),
        ("current_day_request_count", num(s.current_day_request_count)),
        ("daily_request_target", opt_num(s.daily_request_target)),
        ("daily_request_target_remaining", opt_num(s.daily_request_target_remaining)),
        ("daily_request_hard_cap", opt_num(s.daily_request_hard_cap)),
        ("daily_request_hard_cap_remaining", opt_num(s.daily_request_hard_cap_remaining)),
        ("daily_request_warning_active", json!(s.daily_request_warning_active)),
        ("daily_request_warning_exceeded_by", num(s.daily_request_warning_exceeded_by)),
        ("daily_request_target_progress", opt_num(s.daily_request_target_progress)),
        ("daily_request_hard_cap_progress", opt_num(s.daily_request_hard_cap_progress)),
        ("billing_period_request_target", opt_num(s.billing_period_request_target)),
        ("billing_period_request_target_remaining", opt_num(s.billing_period_request_target_remaining)),
        ("billing_period_request_target_progress", opt_num(s.billing_period_request_target_progress)),
        ("estimated_cost", num(s.total_estimated_cost)),
        ("total_estimated_cost", num(s.total_estimated_cost)),
        ("paid_estimated_cost", num(s.paid_estimated_cost)),
        ("billing_period_estimated_cost", num(s.billing_period_estimated_cost)),
        ("outstanding_estimated_cost", num(s.outstanding_estimated_cost)),
        ("remaining_tokens", opt_num(s.remaining_tokens)),
        ("max_tokens", opt_num(s.max_tokens)),
        ("max_tokens_progress", opt_num(s.max_tokens_progress)),
    ];
    for (k, v) in entries {
        usage.insert(k.into(), v);
    }

    let mut billing = Map::new();
    billing.insert("model".into(), json!("payg"));
    billing.insert("billing_period_started_at".into(), json!(s.billing_period_started_at));
    billing.insert("last_billing_settlement_at".into(), json!(s.last_billing_settlement_at));
    billing.insert("billing_period_age_seconds".into(), opt_num(s.billing_period_age_seconds));
    billing.insert("billing_period_age_days".into(), opt_num(s.billing_period_age_days));

    let mut out = Map::new();
    out.insert("api_key_preview".into(), json!(redact_token(Some(api_key))));
    out.insert("api_key_hash".into(), json!(hash_token(api_key)));
    out.insert("user".into(), Value::Object(user));
    out.insert("tier".into(), Value::Object(tier));
    out.insert("plan".into(), plan);
    out.insert("usage".into(), Value::Object(usage));
    out.insert("billing".into(), Value::Object(billing));
    out.insert("warnings".into(), Value::Array(s.warnings));
    out.insert("warning_ticker".into(), json!(s.warning_ticker));
    out.insert("source".into(), json!(source.as_str()));
    out.insert("timestamp".into(), json!(crate::support::js::iso_from_ms(now)));
    Value::Object(out)
}

/// `loadKeysLiveSnapshot()`: the keys data straight from Redis when it is ready
/// (hash field first, then the legacy key), else from the data manager.
pub async fn load_keys_live_snapshot() -> (Value, KeyUsageSource) {
    if let Some(client) = db::redis().filter(|r| r.is_ready()) {
        let raw = match client.hget(KEYS_REDIS_HASH_KEY, KEYS_REDIS_FIELD).await {
            Ok(Some(s)) if !s.is_empty() => Ok(Some(s)),
            Ok(_) => client.get(KEYS_REDIS_LEGACY_KEY).await,
            Err(e) => Err(e),
        };
        match raw {
            Ok(Some(raw)) if !raw.is_empty() => match serde_json::from_str::<Value>(&raw) {
                Ok(v @ Value::Object(_)) => return (v, KeyUsageSource::Redis),
                Ok(_) => tracing::warn!("[KeysLive] Failed reading live keys from Redis. Falling back to DataManager. Live keys data is not an object."),
                Err(e) => tracing::warn!("[KeysLive] Failed reading live keys from Redis. Falling back to DataManager. {e}"),
            },
            Ok(_) => {}
            Err(e) => tracing::warn!("[KeysLive] Failed reading live keys from Redis. Falling back to DataManager. {e:#}"),
        }
    }
    let keys = data_manager().load(DataType::Keys).await;
    ((*keys).clone(), KeyUsageSource::FilesystemFallback)
}

#[cfg(test)]
mod tests;
