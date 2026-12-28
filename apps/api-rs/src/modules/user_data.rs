//! Port of `apps/api/modules/userData.ts`.
//!
//! API-key records (`keys.json` / Redis `api:data` field `k`): key generation,
//! validation against the key's tier (disabled keys, token cap per billing period),
//! request-body normalization for chat completions, and usage accounting (tokens,
//! requests, daily request counters, estimated cost from per-model pricing, billing
//! period settlement / reset).
//!
//! User records stay JSON objects ([`UserData`] wraps the map) so unknown fields
//! round-trip like the TS objects did. Functions that touch storage have a `*_with`
//! variant taking an explicit [`DataManager`] (tests use a temp-dir manager); the plain
//! versions use the process-wide one.
//!
//! Fixes:
//! - API keys come from the OS CSPRNG (`OsRng`), 32 bytes hex like the TS; a (never
//!   expected) collision with an existing key is regenerated instead of silently
//!   overwriting that key's record.
//! - Key generation is one atomic `update_with_lock` read-modify-write. The TS loaded,
//!   checked and saved separately: two concurrent generations for one user could both
//!   pass the duplicate check, and usage updates landing in between were overwritten.
//! - Key records are never compared byte-by-byte: lookups go through the keyed-hash
//!   (`RandomState`) map, so there is no secret-dependent comparison to time.
//! - The key's PBKDF2 log id (`hashToken`) is only computed when a log line needs it
//!   and runs on the blocking pool (it is deliberately slow, ~20k iterations); the TS
//!   computed it on the event loop for every validation.
//! - `validateApiKeyAndUsage` normalizes a copy of the record. The TS mutated the
//!   cached keys object in place (a read path writing into shared state).
//! - Usage counters that are strings or negative no longer corrupt accounting: the TS
//!   did `(tokenUsage || 0) + n`, which string-concatenated `"5" + 10 = "510"` and
//!   dropped cost for string costs. Non-finite token counts (`Infinity`) are rejected
//!   (the TS accepted them and persisted `null`).
//! - A tier's `soft_rpd: null` means "no daily target" (the TS turned `null` into a
//!   target of 0 and warned on the first request of every day), and an `rpd` of 0 or
//!   null is "no hard cap" in the warning text, matching how the limiter treats 0.
//! - The pricing cache refresh is single-flight, and an empty result (no priced
//!   models yet) is retried at most every 5s instead of on every request (which
//!   recomputed dynamic pricing for every model on every usage update).
//! - An exhausted token budget is flagged (`ApiKeyValidation::limit_reached`) so the
//!   auth middleware answers 429. The TS middleware looked for the substring
//!   "limit reached" in "Token limit (N) reached ...", which never matched, so clients
//!   got 401 (as if the key were invalid) instead of 429.
//! - Malformed records (non-object entries, models without ids) are skipped instead of
//!   throwing TypeErrors.
//! - `resetUserUsageAccounting` with an unparseable timestamp returns an error
//!   ("Invalid time value", as JS threw) instead of panicking.
//! - Throughput: every usage update cloned, normalized, preservation-merged and
//!   re-serialized the whole keys JSON (and rewrote the preservation mirror) under the
//!   update lock, one request at a time. Updates now go through the data manager's
//!   group commit (`DataManager::update_coalesced`): updates queued while one commit
//!   runs are applied together in arrival order in the next commit, so counters stay
//!   exact and each call still returns only after its change is in the cache (the
//!   limit checks see it). `USAGE_UPDATE_COALESCING=0` restores one commit per call.

mod js_text;

pub(crate) use js_text::{is_js_whitespace, js_len, js_len_exceeds, js_parse_int, js_trim};

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use once_cell::sync::Lazy;
use parking_lot::RwLock;
use rand::rngs::OsRng;
use rand::RngCore;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::modules::completion_rate_limit::{increment_completion_rate_limit_counters, log_completion_rate_limit_increment_failure};
use crate::modules::data_manager::{data_manager, DataManager, DataType, SyncUpdater};
use crate::modules::logger::{should_log, LogLevel};
use crate::modules::model_updater::calculate_dynamic_pricing;
use crate::modules::redaction::hash_token;
use crate::modules::tier_manager::{get_default_admin_tier_id, get_fallback_user_tier_id, load_tiers};
use crate::modules::token_estimation::BASE64_DATA_URL_GLOBAL;
use crate::providers::interfaces::ChatMessage;
use crate::support::env;
use crate::support::js::{date_parse, iso_from_ms, js_number, js_number_str, js_number_to_string, js_round, js_string, now_iso, now_ms, truthy};

pub use crate::modules::tier_manager::{TierData, TiersFile};

// ---------------------------------------------------------------------------
// Constants (env read once, like the TS module constants)
// ---------------------------------------------------------------------------

const PRICING_REFRESH_MS: i64 = 5 * 60 * 1000;
/// Retry interval while the pricing cache is still empty (Rust addition).
const PRICING_EMPTY_RETRY_MS: i64 = 5_000;

static CODEX_SINGLE_TURN_ONLY: Lazy<bool> = Lazy::new(|| env::raw("CODEX_SINGLE_TURN_ONLY").as_deref() == Some("1"));
static RESPONSES_SINGLE_TURN_ONLY: Lazy<bool> = Lazy::new(|| env::raw("RESPONSES_SINGLE_TURN_ONLY").as_deref() != Some("0"));

/// `Number(process.env.X)` finite and >= 0 -> floor, else the default.
fn read_limit_env(name: &str, default: usize) -> usize {
    let raw = env::raw(name).map(|s| js_number_str(&s)).unwrap_or(f64::NAN);
    if raw.is_finite() && raw >= 0.0 {
        raw.floor().min(usize::MAX as f64) as usize
    } else {
        default
    }
}

static MESSAGE_LIMITS: Lazy<MessageLimits> = Lazy::new(|| MessageLimits {
    max_message_count: read_limit_env("MAX_MESSAGE_COUNT", 200),
    max_message_parts: read_limit_env("MAX_MESSAGE_PARTS", 2000),
    max_message_content_chars: read_limit_env("MAX_MESSAGE_CONTENT_CHARS", 1_000_000),
    max_model_id_length: read_limit_env("MAX_MODEL_ID_LENGTH", 200),
    max_role_length: read_limit_env("MAX_ROLE_LENGTH", 32),
    max_image_url_length: read_limit_env("MAX_IMAGE_URL_LENGTH", 4096),
    max_image_base64_chars: read_limit_env("MAX_IMAGE_BASE64_CHARS", 8_000_000),
    max_audio_base64_chars: read_limit_env("MAX_AUDIO_BASE64_CHARS", 12_000_000),
    codex_single_turn_only: *CODEX_SINGLE_TURN_ONLY,
    responses_single_turn_only: *RESPONSES_SINGLE_TURN_ONLY,
});

/// The request-size limits `extractMessageFromRequestBody` enforces (0 disables one).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MessageLimits {
    pub max_message_count: usize,
    pub max_message_parts: usize,
    pub max_message_content_chars: usize,
    pub max_model_id_length: usize,
    pub max_role_length: usize,
    pub max_image_url_length: usize,
    pub max_image_base64_chars: usize,
    pub max_audio_base64_chars: usize,
    pub codex_single_turn_only: bool,
    pub responses_single_turn_only: bool,
}

impl MessageLimits {
    /// Limits from the environment (`MAX_MESSAGE_COUNT`, ...), read once per process.
    pub fn from_env() -> Self {
        *MESSAGE_LIMITS
    }

    /// The TS defaults (no env overrides).
    pub fn defaults() -> Self {
        MessageLimits {
            max_message_count: 200,
            max_message_parts: 2000,
            max_message_content_chars: 1_000_000,
            max_model_id_length: 200,
            max_role_length: 32,
            max_image_url_length: 4096,
            max_image_base64_chars: 8_000_000,
            max_audio_base64_chars: 12_000_000,
            codex_single_turn_only: false,
            responses_single_turn_only: true,
        }
    }
}

pub(crate) fn num(x: f64) -> Value {
    crate::modules::request_queue::json_num(x)
}

// ---------------------------------------------------------------------------
// Pricing cache
// ---------------------------------------------------------------------------

/// `SpecialPricingMetric`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecialPricingMetric {
    PerImage,
    PerRequest,
    PerSecond,
    PerMinute,
    PerMillionCharacters,
    ImageInput,
    AudioInput,
    AudioOutput,
}

impl SpecialPricingMetric {
    /// `SPECIAL_PRICING_FIELDS`
    pub const ALL: [SpecialPricingMetric; 8] = [
        SpecialPricingMetric::PerImage,
        SpecialPricingMetric::PerRequest,
        SpecialPricingMetric::PerSecond,
        SpecialPricingMetric::PerMinute,
        SpecialPricingMetric::PerMillionCharacters,
        SpecialPricingMetric::ImageInput,
        SpecialPricingMetric::AudioInput,
        SpecialPricingMetric::AudioOutput,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            SpecialPricingMetric::PerImage => "per_image",
            SpecialPricingMetric::PerRequest => "per_request",
            SpecialPricingMetric::PerSecond => "per_second",
            SpecialPricingMetric::PerMinute => "per_minute",
            SpecialPricingMetric::PerMillionCharacters => "per_million_characters",
            SpecialPricingMetric::ImageInput => "image_input",
            SpecialPricingMetric::AudioInput => "audio_input",
            SpecialPricingMetric::AudioOutput => "audio_output",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.as_str() == s)
    }
}

/// `ModelPricing`: $/M tokens plus the special unit rates that are > 0.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelPricing {
    pub input: f64,
    pub output: f64,
    pub special: HashMap<SpecialPricingMetric, f64>,
}

impl ModelPricing {
    fn rate(&self, metric: SpecialPricingMetric) -> Option<f64> {
        self.special.get(&metric).copied()
    }
}

/// Snapshot of the per-model pricing cache (`_pricingCache`, `_avgBlendedRate`).
#[derive(Debug, Clone, Default)]
pub struct PricingState {
    pub cache: HashMap<String, ModelPricing>,
    pub avg_blended_rate: f64,
    pub last_updated: i64,
    last_attempt: i64,
}

impl PricingState {
    pub fn new(cache: HashMap<String, ModelPricing>, avg_blended_rate: f64) -> Self {
        PricingState { cache, avg_blended_rate, last_updated: 0, last_attempt: 0 }
    }
}

static PRICING: Lazy<RwLock<Arc<PricingState>>> = Lazy::new(|| RwLock::new(Arc::new(PricingState::default())));
static PRICING_REFRESH_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn pricing_is_fresh(state: &PricingState, now: i64) -> bool {
    if !state.cache.is_empty() {
        return now - state.last_updated < PRICING_REFRESH_MS;
    }
    state.last_attempt > 0 && now - state.last_attempt < PRICING_EMPTY_RETRY_MS
}

/// `typeof v === 'number' ? v : 0`
fn number_or_zero(v: Option<&Value>) -> f64 {
    match v {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        _ => 0.0,
    }
}

/// JS `Math.max(...)` (NaN-propagating).
fn js_max(values: &[f64]) -> f64 {
    let mut out = f64::NEG_INFINITY;
    for &v in values {
        if v.is_nan() {
            return f64::NAN;
        }
        if v > out {
            out = v;
        }
    }
    out
}

/// The pricing table `refreshPricingCache` builds from a models file, given the dynamic
/// pricing resolver (`calculateDynamicPricing`). Returns (table, average blended rate).
pub fn build_pricing_cache(models_file: &Value, dynamic_pricing: impl Fn(&str, f64) -> Option<Value>) -> (HashMap<String, ModelPricing>, f64) {
    let mut next = HashMap::new();
    let mut blended_rates: Vec<f64> = Vec::new();
    let data = models_file.get("data").and_then(Value::as_array);
    for m in data.into_iter().flatten() {
        let Some(id) = m.get("id").and_then(Value::as_str) else { continue };
        // `Number(m.providers || 0)`
        let count_of = |k: &str| match m.get(k) {
            Some(v) if truthy(Some(v)) => js_number(v),
            _ => 0.0,
        };
        let provider_count = js_max(&[count_of("providers"), count_of("active_providers"), count_of("known_providers")]);
        // The price list is about hosted models, also when a local one has the same name.
        let local = m.get("owned_by").and_then(Value::as_str) == Some(crate::local_models::PROVIDER_ID);
        let known = if local { None } else { dynamic_pricing(id, provider_count) };
        let pricing = known.or_else(|| m.get("pricing").filter(|p| truthy(Some(p))).cloned());
        let Some(p) = pricing else { continue };
        let inp = number_or_zero(p.get("input"));
        let out = number_or_zero(p.get("output"));
        let mut special = HashMap::new();
        for metric in SpecialPricingMetric::ALL {
            let value = number_or_zero(p.get(metric.as_str()));
            if value > 0.0 {
                special.insert(metric, value);
            }
        }
        if inp > 0.0 || out > 0.0 || !special.is_empty() {
            next.insert(id.to_string(), ModelPricing { input: inp, output: out, special });
        }
        if inp > 0.0 || out > 0.0 {
            blended_rates.push((inp + out) / 2.0);
        }
    }
    let avg = if blended_rates.is_empty() { 0.0 } else { blended_rates.iter().sum::<f64>() / blended_rates.len() as f64 };
    (next, avg)
}

/// `refreshPricingCache()` — rebuilds the pricing cache from models.json every 5 min.
async fn refresh_pricing_cache(dm: &DataManager) -> Arc<PricingState> {
    let current = PRICING.read().clone();
    if pricing_is_fresh(&current, now_ms()) {
        return current;
    }
    let _guard = PRICING_REFRESH_LOCK.lock().await;
    let current = PRICING.read().clone();
    let now = now_ms();
    if pricing_is_fresh(&current, now) {
        return current;
    }
    let models_file = dm.load(DataType::Models).await;
    let (cache, avg) = build_pricing_cache(&models_file, calculate_dynamic_pricing);
    let mut next = (*current).clone();
    next.last_attempt = now;
    if !cache.is_empty() {
        next.cache = cache;
        next.avg_blended_rate = avg;
        next.last_updated = now;
    }
    let next = Arc::new(next);
    *PRICING.write() = next.clone();
    next
}

/// `calculateRequestCost(...)` over a pricing snapshot (USD).
pub fn calculate_request_cost(
    pricing: &PricingState,
    total_tokens: f64,
    model_id: Option<&str>,
    prompt_tokens: Option<f64>,
    completion_tokens: Option<f64>,
    pricing_metric: Option<SpecialPricingMetric>,
    pricing_quantity: Option<f64>,
    pricing_unit_rate_override: Option<f64>,
) -> f64 {
    let quantity_for = |metric: SpecialPricingMetric| match pricing_quantity {
        Some(q) if q.is_finite() && q > 0.0 => q,
        _ if metric == SpecialPricingMetric::PerRequest => 1.0,
        _ => 0.0,
    };
    if let (Some(metric), Some(rate)) = (pricing_metric, pricing_unit_rate_override) {
        if rate.is_finite() && rate > 0.0 {
            let quantity = quantity_for(metric);
            if quantity > 0.0 {
                return rate * quantity;
            }
        }
    }

    if let Some(p) = model_id.and_then(|id| pricing.cache.get(id)) {
        if let Some(metric) = pricing_metric {
            let quantity = quantity_for(metric);
            if let Some(unit_rate) = p.rate(metric) {
                if unit_rate > 0.0 && quantity > 0.0 {
                    return unit_rate * quantity;
                }
            }
            // Some video models are billed once per request even when the route passes a
            // duration-based quantity: fall back to per_request instead of billing $0.
            if metric == SpecialPricingMetric::PerImage {
                if let Some(per_request) = p.rate(SpecialPricingMetric::PerRequest).filter(|r| *r > 0.0) {
                    return per_request;
                }
            }
        }
        let p_tokens = prompt_tokens.unwrap_or(total_tokens);
        let c_tokens = completion_tokens.unwrap_or(0.0);
        // pricing.input / pricing.output are $/M tokens
        return (p_tokens * p.input + c_tokens * p.output) / 1_000_000.0;
    }
    // A model on this machine costs nothing per token.
    if model_id.is_some_and(crate::local_models::is_local_model) {
        return 0.0;
    }
    // Fallback: blended average rate
    if pricing.avg_blended_rate > 0.0 {
        return (total_tokens * pricing.avg_blended_rate) / 1_000_000.0;
    }
    0.0
}

// ---------------------------------------------------------------------------
// Counters and billing
// ---------------------------------------------------------------------------

/// `Number(value)` where `undefined` is NaN.
fn number_of(value: Option<&Value>) -> f64 {
    match value {
        None => f64::NAN,
        Some(v) => js_number(v),
    }
}

/// `normalizeUsageCounter(value)`: finite, >= 0, floored; else 0.
pub fn normalize_usage_counter(value: Option<&Value>) -> f64 {
    let parsed = number_of(value);
    if !parsed.is_finite() || parsed < 0.0 {
        return 0.0;
    }
    parsed.floor()
}

/// `normalizeUsdAmount(value)`: finite, >= 0, rounded to 6 decimals; else 0.
pub fn normalize_usd_amount(value: Option<&Value>) -> f64 {
    normalize_usd_number(number_of(value))
}

fn normalize_usd_number(parsed: f64) -> f64 {
    if !parsed.is_finite() || parsed < 0.0 {
        return 0.0;
    }
    js_round(parsed * 1_000_000.0) / 1_000_000.0
}

/// `normalizeOptionalCounter(value)`: finite, >= 0, floored; else None. `null` is None
/// (the TS coerced `null` to 0; see the module fixes).
pub fn normalize_optional_counter(value: Option<&Value>) -> Option<f64> {
    if matches!(value, Some(Value::Null)) {
        return None;
    }
    let parsed = number_of(value);
    if !parsed.is_finite() || parsed < 0.0 {
        return None;
    }
    Some(parsed.floor())
}

/// A hard cap as the limiter applies it: an `rpd` of 0 / null means no cap.
pub(crate) fn normalize_hard_cap(value: Option<&Value>) -> Option<f64> {
    normalize_optional_counter(value).filter(|v| *v > 0.0)
}

/// `normalizeRateLimitValue(value)`: finite and > 0, floored; else 0 (= unlimited).
pub fn normalize_rate_limit_value(value: Option<&Value>) -> f64 {
    let parsed = number_of(value);
    if !parsed.is_finite() || parsed <= 0.0 {
        return 0.0;
    }
    parsed.floor()
}

/// `normalizeTierRateLimits(limits)`: copy with `rps`/`rpm`/`rpd` normalized to numbers.
pub fn normalize_tier_rate_limits(limits: &Map<String, Value>) -> Map<String, Value> {
    let mut out = limits.clone();
    for key in ["rps", "rpm", "rpd"] {
        let v = normalize_rate_limit_value(limits.get(key));
        out.insert(key.into(), num(v));
    }
    out
}

/// `getUtcDayBucket(date)`: `YYYY-MM-DD` (UTC).
pub fn get_utc_day_bucket(ms: i64) -> String {
    iso_from_ms(ms).chars().take(10).collect()
}

static DAY_BUCKET: Lazy<Regex> = Lazy::new(|| Regex::new(r"^([0-9]{4})-([0-9]{2})-([0-9]{2})$").expect("regex"));

/// `/^\d{4}-\d{2}-\d{2}$/` plus `Date.parse(v + 'T00:00:00.000Z')` being finite. JS
/// date parsing accepts month 01-12 and day 01-31 for any month (it rolls over).
pub fn is_valid_utc_day_bucket(value: &str) -> bool {
    let Some(c) = DAY_BUCKET.captures(value) else { return false };
    let month: u32 = c[2].parse().unwrap_or(0);
    let day: u32 = c[3].parse().unwrap_or(0);
    (1..=12).contains(&month) && (1..=31).contains(&day)
}

fn valid_day_bucket_of(v: Option<&Value>) -> Option<&str> {
    match v {
        Some(Value::String(s)) if is_valid_utc_day_bucket(s) => Some(s.as_str()),
        _ => None,
    }
}

/// `getBillingPeriodTokenUsage(userData)`: tokens used since the last settlement.
pub fn get_billing_period_token_usage(user: &Map<String, Value>) -> f64 {
    let total = normalize_usage_counter(user.get("tokenUsage"));
    let paid = total.min(normalize_usage_counter(user.get("paidTokenUsage")));
    (total - paid).max(0.0)
}

// ---------------------------------------------------------------------------
// UserData
// ---------------------------------------------------------------------------

/// One API key's record (`UserData`). A JSON object so unknown fields round-trip;
/// accessors give the typed view the TS interface described.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct UserData(pub Map<String, Value>);

impl UserData {
    pub fn from_value(v: &Value) -> Option<UserData> {
        v.as_object().map(|m| UserData(m.clone()))
    }
    pub fn into_value(self) -> Value {
        Value::Object(self.0)
    }
    pub fn as_map(&self) -> &Map<String, Value> {
        &self.0
    }
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.0.get(key)
    }
    fn string_field(&self, key: &str) -> Option<String> {
        match self.0.get(key) {
            None | Some(Value::Null) => None,
            Some(v) => Some(js_string(v)),
        }
    }
    pub fn user_id(&self) -> Option<String> {
        self.string_field("userId")
    }
    /// `'admin' | 'user'`
    pub fn role(&self) -> Option<String> {
        self.string_field("role")
    }
    pub fn tier(&self) -> Option<String> {
        self.string_field("tier")
    }
    /// The tier id as a property key (`tiers[userData.tier]`).
    pub fn tier_key(&self) -> String {
        match self.0.get("tier") {
            None => "undefined".into(),
            Some(v) => js_string(v),
        }
    }
    /// `tokenUsage` when it is a number.
    pub fn token_usage(&self) -> Option<f64> {
        self.0.get("tokenUsage").and_then(Value::as_f64)
    }
    pub fn request_count(&self) -> f64 {
        number_or_zero(self.0.get("requestCount"))
    }
    pub fn disabled(&self) -> bool {
        self.0.get("disabled") == Some(&Value::Bool(true))
    }
}

/// `KeysFile`: api key -> record.
pub type KeysFile = Map<String, Value>;

/// `buildFreshUsageAccounting(startedAt = now)`: zeroed counters for a new period.
pub fn build_fresh_usage_accounting(started_at: Option<&str>) -> Map<String, Value> {
    let started_at = started_at.map(str::to_string).unwrap_or_else(now_iso);
    let mut m = Map::new();
    m.insert("tokenUsage".into(), num(0.0));
    m.insert("requestCount".into(), num(0.0));
    m.insert("dailyRequestCount".into(), num(0.0));
    m.insert("dailyRequestDate".into(), Value::from(get_utc_day_bucket(now_ms())));
    m.insert("estimatedCost".into(), num(0.0));
    m.insert("paidTokenUsage".into(), num(0.0));
    m.insert("paidRequestCount".into(), num(0.0));
    m.insert("paidEstimatedCost".into(), num(0.0));
    m.insert("billingPeriodStartedAt".into(), Value::from(started_at));
    m
}

/// `settleUserBillingPeriod(userData, settledAt = now)`: marks everything used so far
/// as paid and starts a new billing period.
pub fn settle_user_billing_period(user_data: &UserData, settled_at: Option<&str>) -> UserData {
    let settled_at = settled_at.map(str::to_string).unwrap_or_else(now_iso);
    let token_usage = normalize_usage_counter(user_data.get("tokenUsage"));
    let request_count = normalize_usage_counter(user_data.get("requestCount"));
    let estimated_cost = normalize_usd_amount(user_data.get("estimatedCost"));
    let mut m = user_data.0.clone();
    m.insert("tokenUsage".into(), num(token_usage));
    m.insert("requestCount".into(), num(request_count));
    m.insert("estimatedCost".into(), num(estimated_cost));
    m.insert("paidTokenUsage".into(), num(token_usage));
    m.insert("paidRequestCount".into(), num(request_count));
    m.insert("paidEstimatedCost".into(), num(estimated_cost));
    m.insert("billingPeriodStartedAt".into(), Value::from(settled_at.clone()));
    m.insert("lastBillingSettlementAt".into(), Value::from(settled_at));
    UserData(m)
}

/// `resetUserUsageAccounting(userData, resetAt = now)`: zeroes every counter. Errors
/// with "Invalid time value" when `reset_at` is not a date (JS threw a RangeError).
pub fn reset_user_usage_accounting(user_data: &UserData, reset_at: Option<&str>) -> anyhow::Result<UserData> {
    let reset_at = reset_at.map(str::to_string).unwrap_or_else(now_iso);
    let Some(reset_ms) = date_parse(&reset_at) else {
        anyhow::bail!("Invalid time value");
    };
    let mut m = user_data.0.clone();
    for key in ["tokenUsage", "requestCount", "dailyRequestCount"] {
        m.insert(key.into(), num(0.0));
    }
    m.insert("dailyRequestDate".into(), Value::from(get_utc_day_bucket(reset_ms)));
    for key in ["estimatedCost", "paidTokenUsage", "paidRequestCount", "paidEstimatedCost"] {
        m.insert(key.into(), num(0.0));
    }
    m.insert("billingPeriodStartedAt".into(), Value::from(reset_at.clone()));
    m.insert("lastBillingSettlementAt".into(), Value::from(reset_at));
    Ok(UserData(m))
}

// ---------------------------------------------------------------------------
// Key generation
// ---------------------------------------------------------------------------

/// 32 bytes from the OS CSPRNG, hex encoded (`crypto.randomBytes(32).toString('hex')`).
pub fn generate_api_key_value() -> anyhow::Result<String> {
    let mut bytes = [0u8; 32];
    OsRng.try_fill_bytes(&mut bytes).map_err(|e| anyhow::anyhow!("Failed to generate API key: {e}"))?;
    Ok(hex::encode(bytes))
}

fn user_id_taken(keys: &Map<String, Value>, user_id: &str) -> bool {
    keys.values().any(|data| data.get("userId").and_then(Value::as_str) == Some(user_id))
}

/// Atomically insert a fresh record under a new random key. Returns (key, tier).
async fn insert_new_key<R>(dm: &DataManager, user_id: &str, role: &str, duplicate_message: &str, resolve_tier: R) -> anyhow::Result<(String, String)>
where
    R: Fn() -> anyhow::Result<String> + Send + Sync,
{
    let chosen: parking_lot::Mutex<Option<(String, String)>> = parking_lot::Mutex::new(None);
    let mut api_key = generate_api_key_value()?;
    let resolve_tier = &resolve_tier;
    let chosen_ref = &chosen;
    dm.update_with_lock(
        DataType::Keys,
        move |mut current| {
            let result = (|| -> anyhow::Result<Value> {
                let keys = current.as_object_mut().ok_or_else(|| anyhow::anyhow!("keys data is not an object"))?;
                if user_id_taken(keys, user_id) {
                    anyhow::bail!("{duplicate_message}");
                }
                let tier = resolve_tier()?;
                while keys.contains_key(&api_key) {
                    api_key = generate_api_key_value()?;
                }
                let mut record = Map::new();
                record.insert("userId".into(), Value::from(user_id));
                record.insert("role".into(), Value::from(role));
                record.insert("tier".into(), Value::from(tier.clone()));
                for (k, v) in build_fresh_usage_accounting(None) {
                    record.insert(k, v);
                }
                keys.insert(api_key.clone(), Value::Object(record));
                *chosen_ref.lock() = Some((api_key.clone(), tier));
                Ok(current)
            })();
            async move { result }
        },
        3,
    )
    .await?;
    let chosen = chosen.lock().clone();
    chosen.ok_or_else(|| anyhow::anyhow!("API key generation did not complete."))
}

/// `generateUserApiKey(userId, role = 'user', tier?)` — new key for a user without one.
pub async fn generate_user_api_key(user_id: &str, role: Option<&str>, tier: Option<&str>) -> anyhow::Result<String> {
    generate_user_api_key_with(data_manager(), user_id, role, tier).await
}

pub async fn generate_user_api_key_with(dm: &DataManager, user_id: &str, role: Option<&str>, tier: Option<&str>) -> anyhow::Result<String> {
    if user_id.is_empty() {
        anyhow::bail!("User ID required.");
    }
    let role = role.unwrap_or("user");
    let tiers = load_tiers(false).await;
    let requested_tier = tier.map(|t| js_trim(t).to_string()).unwrap_or_default();
    let duplicate = format!("User ID '{user_id}' already has an API key.");
    let (api_key, final_tier) = insert_new_key(dm, user_id, role, &duplicate, || {
        if !requested_tier.is_empty() && !truthy(tiers.get(&requested_tier)) {
            anyhow::bail!("Unknown tier '{requested_tier}'.");
        }
        let final_tier = if requested_tier.is_empty() { get_fallback_user_tier_id(Some(&tiers)).unwrap_or_default() } else { requested_tier.clone() };
        if final_tier.is_empty() || !truthy(tiers.get(&final_tier)) {
            anyhow::bail!("Configuration error: No tiers defined.");
        }
        Ok(final_tier)
    })
    .await?;
    tracing::info!("Generated key for {user_id} with role: {role} and tier: {final_tier}.");
    Ok(api_key)
}

/// `generateAdminApiKey(userId)` — new admin key on the default admin tier.
pub async fn generate_admin_api_key(user_id: &str) -> anyhow::Result<String> {
    generate_admin_api_key_with(data_manager(), user_id).await
}

pub async fn generate_admin_api_key_with(dm: &DataManager, user_id: &str) -> anyhow::Result<String> {
    if user_id.is_empty() {
        anyhow::bail!("User ID required.");
    }
    let tiers = load_tiers(false).await;
    let duplicate = format!("User ID '{user_id}' already has API key.");
    let (api_key, _) = insert_new_key(dm, user_id, "admin", &duplicate, || {
        get_default_admin_tier_id(Some(&tiers)).ok_or_else(|| anyhow::anyhow!("Config error: No admin tier found."))
    })
    .await?;
    tracing::info!("Generated admin key for {user_id}.");
    Ok(api_key)
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

/// First 12 hex chars of the key's PBKDF2 id, computed on the blocking pool.
pub(crate) async fn key_hash_prefix(api_key: &str) -> String {
    let owned = api_key.to_string();
    match tokio::task::spawn_blocking(move || hash_token(&owned)).await {
        Ok(h) => h.chars().take(12).collect(),
        Err(_) => "unavailable".into(),
    }
}

/// Result of `validateApiKeyAndUsage`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ApiKeyValidation {
    pub valid: bool,
    pub user_data: Option<UserData>,
    pub tier_limits: Option<TierData>,
    pub error: Option<String>,
    /// The billing period's token cap is used up (the auth middleware answers 429).
    pub limit_reached: bool,
}

/// Replace a counter that is not a non-negative number with 0.
fn normalize_counter_in_place(m: &mut Map<String, Value>, key: &str) {
    let ok = matches!(m.get(key), Some(Value::Number(n)) if n.as_f64().is_some_and(|f| f >= 0.0));
    if !ok {
        m.insert(key.into(), num(0.0));
    }
}

/// The record normalization `validateApiKeyAndUsage` applies before checking limits.
pub fn normalize_user_record(user: &mut Map<String, Value>, now: i64) {
    normalize_counter_in_place(user, "tokenUsage");
    normalize_counter_in_place(user, "requestCount");
    normalize_counter_in_place(user, "dailyRequestCount");
    if let Some(date) = user.get("dailyRequestDate") {
        if !matches!(date, Value::String(s) if is_valid_utc_day_bucket(s)) {
            user.insert("dailyRequestDate".into(), Value::from(get_utc_day_bucket(now)));
            user.insert("dailyRequestCount".into(), num(0.0));
        }
    }
    normalize_counter_in_place(user, "paidTokenUsage");
    normalize_counter_in_place(user, "paidRequestCount");
    normalize_counter_in_place(user, "paidEstimatedCost");
}

/// The checks of `validateApiKeyAndUsage` for a found record (`key_id` is the hash
/// prefix used in messages).
pub fn evaluate_user_against_tiers(user: &mut UserData, tiers: &TiersFile, key_id: &str, now: i64) -> ApiKeyValidation {
    if user.disabled() {
        return ApiKeyValidation { valid: false, user_data: Some(user.clone()), error: Some("API key disabled.".into()), ..Default::default() };
    }
    normalize_user_record(&mut user.0, now);
    let tier_key = user.tier_key();
    let Some(Value::Object(tier_definition)) = tiers.get(&tier_key) else {
        return ApiKeyValidation {
            valid: false,
            user_data: Some(user.clone()),
            error: Some(format!("Invalid tier ('{tier_key}') for API key hash {key_id}")),
            ..Default::default()
        };
    };
    let tier_limits = normalize_tier_rate_limits(tier_definition);
    let billing_period_token_usage = get_billing_period_token_usage(&user.0);
    if let Some(max_tokens) = tier_limits.get("max_tokens").filter(|v| !v.is_null()) {
        if billing_period_token_usage >= js_number(max_tokens) {
            let error = format!("Token limit ({}) reached for current billing period for API key hash {key_id}", js_string(max_tokens));
            return ApiKeyValidation { valid: false, user_data: Some(user.clone()), tier_limits: Some(tier_limits), error: Some(error), limit_reached: true };
        }
    }
    ApiKeyValidation { valid: true, user_data: Some(user.clone()), tier_limits: Some(tier_limits), error: None, limit_reached: false }
}

/// `validateApiKeyAndUsage(apiKey)`
pub async fn validate_api_key_and_usage(api_key: &str) -> anyhow::Result<ApiKeyValidation> {
    validate_api_key_and_usage_with(data_manager(), api_key).await
}

pub async fn validate_api_key_and_usage_with(dm: &DataManager, api_key: &str) -> anyhow::Result<ApiKeyValidation> {
    let debug = should_log(LogLevel::Debug);
    let mut key_id: Option<String> = None;
    if debug {
        let id = key_hash_prefix(api_key).await;
        crate::log_debug!("[validateApiKeyAndUsage] Validating API key hash: {id}");
        key_id = Some(id);
    }
    let (current_keys, tiers) = tokio::join!(dm.load(DataType::Keys), load_tiers(false));
    let keys = current_keys.as_object();
    crate::log_debug!("[validateApiKeyAndUsage] Loaded keys count: {}", keys.map_or(0, |k| k.len()));
    let entry = keys.and_then(|k| k.get(api_key)).and_then(UserData::from_value);
    crate::log_debug!(
        "[validateApiKeyAndUsage] User data for API key hash: {} => {}",
        key_id.as_deref().unwrap_or(""),
        if entry.is_some() { "found" } else { "missing" }
    );
    let Some(mut user) = entry else {
        let key_id = match key_id {
            Some(id) => id,
            None => key_hash_prefix(api_key).await,
        };
        crate::log_warn!("[validateApiKeyAndUsage] API key not found (hash: {key_id})");
        return Ok(ApiKeyValidation { valid: false, error: Some("API key not found.".into()), ..Default::default() });
    };
    let key_id = match key_id {
        Some(id) => id,
        None => key_hash_prefix(api_key).await,
    };
    let result = evaluate_user_against_tiers(&mut user, &tiers, &key_id, now_ms());
    match (&result.error, result.valid) {
        (Some(err), false) if err == "API key disabled." => crate::log_warn!("[validateApiKeyAndUsage] API key disabled (hash: {key_id})"),
        (Some(err), false) => crate::log_warn!("[validateApiKeyAndUsage] {err}"),
        _ => {
            crate::log_debug!("[validateApiKeyAndUsage] Tier limits resolved for API key hash: {key_id}");
            crate::log_debug!("[validateApiKeyAndUsage] Validation successful for API key hash: {key_id}");
        }
    }
    Ok(result)
}

/// `getTierLimits(apiKey)`: the key's normalized tier limits, or None.
pub async fn get_tier_limits(api_key: &str) -> Option<TierData> {
    get_tier_limits_with(data_manager(), api_key).await
}

pub async fn get_tier_limits_with(dm: &DataManager, api_key: &str) -> Option<TierData> {
    let (keys, tiers) = tokio::join!(dm.load(DataType::Keys), load_tiers(false));
    let user = keys.as_object()?.get(api_key).and_then(UserData::from_value)?;
    match tiers.get(&user.tier_key()) {
        Some(Value::Object(t)) => Some(normalize_tier_rate_limits(t)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Request body normalization
// ---------------------------------------------------------------------------

/// `extractMessageFromRequestBody` result.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ExtractedRequest {
    pub messages: Vec<ChatMessage>,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none", serialize_with = "crate::modules::rate_limit_redis::ser_js_num_opt")]
    pub max_tokens: Option<f64>,
}

fn ensure_length(value: &str, max: usize, label: &str) -> Result<(), String> {
    if max > 0 && js_len_exceeds(value, max) {
        return Err(format!("{label} exceeds maximum length ({max})."));
    }
    Ok(())
}

static DATA_URL_PREFIX: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)^data:").expect("regex"));
static DATA_URL_EXACT: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)^data:([^;\s]+);base64,([A-Za-z0-9+/=_-]+)$").expect("regex"));

fn is_data_url(value: &str) -> bool {
    DATA_URL_PREFIX.is_match(js_trim(value))
}

fn text_part(part_type: &str, text: &str) -> Value {
    let mut m = Map::new();
    m.insert("type".into(), Value::from(part_type));
    m.insert("text".into(), Value::from(text));
    Value::Object(m)
}

/// `normalizeStringContentWithInlineMedia(content, textPartType)`: splits inline base64
/// image/audio data URLs out of a text into typed parts. Returns the string unchanged
/// when there are none.
fn normalize_string_content_with_inline_media(content: &str, text_part_type: &str, limits: &MessageLimits) -> Result<Value, String> {
    if !content.contains("data:") {
        return Ok(Value::from(content));
    }
    let mut parts: Vec<Value> = Vec::new();
    let mut recognized_media_parts = 0usize;
    let mut text_length = 0usize;
    let mut last_index = 0usize;
    for caps in BASE64_DATA_URL_GLOBAL.captures_iter(content) {
        let Some(full) = caps.get(0) else { continue };
        let mime_type = caps.get(1).map_or("", |m| m.as_str()).to_lowercase();
        let payload = caps.get(2).map_or("", |m| m.as_str());
        let is_image = mime_type.starts_with("image/");
        let is_audio = mime_type.starts_with("audio/");
        if !is_image && !is_audio {
            continue;
        }
        let preceding = &content[last_index..full.start()];
        if !preceding.is_empty() {
            text_length += js_len(preceding);
            parts.push(text_part(text_part_type, preceding));
        }
        if is_image {
            ensure_length(payload, limits.max_image_base64_chars, "image_url data")?;
            let mut image_url = Map::new();
            image_url.insert("url".into(), Value::from(full.as_str()));
            let mut m = Map::new();
            m.insert("type".into(), Value::from("image_url"));
            m.insert("image_url".into(), Value::Object(image_url));
            parts.push(Value::Object(m));
        } else {
            ensure_length(payload, limits.max_audio_base64_chars, "input_audio.data")?;
            let mut audio = Map::new();
            audio.insert("data".into(), Value::from(payload));
            audio.insert("format".into(), Value::from(mime_type.clone()));
            let mut m = Map::new();
            m.insert("type".into(), Value::from("input_audio"));
            m.insert("input_audio".into(), Value::Object(audio));
            parts.push(Value::Object(m));
        }
        recognized_media_parts += 1;
        last_index = full.end();
    }
    if recognized_media_parts == 0 {
        return Ok(Value::from(content));
    }
    let trailing = &content[last_index..];
    if !trailing.is_empty() {
        text_length += js_len(trailing);
        parts.push(text_part(text_part_type, trailing));
    }
    if limits.max_message_content_chars > 0 && text_length > limits.max_message_content_chars {
        return Err(format!("message content exceeds maximum length ({}).", limits.max_message_content_chars));
    }
    let compact: Vec<Value> = parts
        .into_iter()
        .filter(|part| match (part.get("type").and_then(Value::as_str), part.get("text")) {
            (Some("text") | Some("input_text"), Some(Value::String(s))) => !s.is_empty(),
            _ => true,
        })
        .collect();
    if compact.is_empty() {
        return Ok(Value::from(""));
    }
    if compact.len() == 1 {
        if let Some(Value::String(text)) = compact[0].get("text") {
            return Ok(Value::from(text.clone()));
        }
    }
    Ok(Value::Array(compact))
}

/// `normalizeStructuredContentParts(content)`
fn normalize_structured_content_parts(content: &[Value], limits: &MessageLimits) -> Result<Vec<Value>, String> {
    let mut normalized = Vec::with_capacity(content.len());
    for part in content {
        let Value::Object(obj) = part else {
            normalized.push(part.clone());
            continue;
        };
        let part_type = match obj.get("type") {
            Some(v) if truthy(Some(v)) => js_string(v).to_lowercase(),
            _ => String::new(),
        };
        if part_type == "text" || part_type == "input_text" {
            if let Some(Value::String(text)) = obj.get("text") {
                let text_type = if part_type == "input_text" { "input_text" } else { "text" };
                match normalize_string_content_with_inline_media(text, text_type, limits)? {
                    Value::Array(items) => normalized.extend(items),
                    next => {
                        let mut copy = obj.clone();
                        copy.insert("text".into(), next);
                        normalized.push(Value::Object(copy));
                    }
                }
                continue;
            }
        }
        normalized.push(part.clone());
    }
    Ok(normalized)
}

fn is_responses_single_turn_model(normalized_model_id: &str) -> bool {
    normalized_model_id.contains("codex") || normalized_model_id.contains("gpt-5") || normalized_model_id.contains("gpt-4.1")
}

/// `collapseMessagesToLatestUserTurn(messages, maxMessages)`: system/developer messages
/// (the newest `maxMessages - 1`) followed by the last user message.
fn collapse_messages_to_latest_user_turn(messages: Vec<ChatMessage>, max_messages: usize) -> Vec<ChatMessage> {
    let Some(last_user) = messages.iter().rev().find(|m| m.role == "user").cloned() else {
        return messages;
    };
    if max_messages == 1 {
        return vec![last_user];
    }
    let system: Vec<&ChatMessage> = messages.iter().filter(|m| m.role == "system" || m.role == "developer").collect();
    let allowed = if max_messages > 0 { max_messages - 1 } else { system.len() };
    let kept = &system[system.len().saturating_sub(allowed)..];
    let mut out: Vec<ChatMessage> = kept.iter().map(|m| (*m).clone()).collect();
    out.push(last_user);
    out
}

fn validate_content_parts(parts: &[Value], limits: &MessageLimits) -> Result<(), String> {
    if limits.max_message_parts > 0 && parts.len() > limits.max_message_parts {
        return Err(format!("Too many message parts. Limit is {}.", limits.max_message_parts));
    }
    for part in parts {
        let Some(part_type) = part.as_object().and_then(|o| o.get("type")).and_then(Value::as_str) else {
            return Err("Invalid content part: missing type.".into());
        };
        if part_type == "text" {
            let Some(text) = part.get("text").and_then(Value::as_str) else {
                return Err("Text parts require a text field.".into());
            };
            ensure_length(text, limits.max_message_content_chars, "text content")?;
        }
        if part_type == "image_url" {
            let url = part.get("image_url").filter(|v| truthy(Some(v))).and_then(|iu| iu.get("url")).and_then(Value::as_str);
            let Some(url) = url else {
                return Err("image_url parts require image_url.url.".into());
            };
            if !is_data_url(url) {
                ensure_length(url, limits.max_image_url_length, "image_url.url")?;
            } else {
                let caps = DATA_URL_EXACT.captures(url);
                let mime_type = caps.as_ref().and_then(|c| c.get(1)).map_or(String::new(), |m| m.as_str().to_lowercase());
                let payload = caps.as_ref().and_then(|c| c.get(2)).map_or("", |m| m.as_str());
                if mime_type.starts_with("image/") {
                    ensure_length(payload, limits.max_image_base64_chars, "image_url data")?;
                }
            }
        }
        if part_type == "input_audio" {
            let audio = part.get("input_audio").filter(|v| truthy(Some(v)));
            let data = audio.and_then(|a| a.get("data")).and_then(Value::as_str);
            let format_ok = audio.and_then(|a| a.get("format")).is_some_and(Value::is_string);
            let (Some(data), true) = (data, format_ok) else {
                return Err("input_audio parts require base64 data and format.".into());
            };
            ensure_length(data, limits.max_audio_base64_chars, "input_audio.data")?;
        }
    }
    Ok(())
}

fn normalize_message(m: &Value, limits: &MessageLimits) -> Result<ChatMessage, String> {
    let Some(role) = m.as_object().and_then(|o| o.get("role")).and_then(Value::as_str) else {
        return Err("Each message must include a role.".into());
    };
    ensure_length(role, limits.max_role_length, "role")?;
    let tool_calls = m.get("tool_calls").and_then(Value::as_array).cloned();
    let trimmed_field = |k: &str| m.get(k).and_then(Value::as_str).map(js_trim).filter(|s| !s.is_empty()).map(str::to_string);
    let tool_call_id = trimmed_field("tool_call_id");
    let name = trimmed_field("name");
    let content: Option<Value> = match m.get("content") {
        Some(Value::String(s)) => Some(normalize_string_content_with_inline_media(s, "text", limits)?),
        Some(Value::Array(parts)) => Some(Value::Array(normalize_structured_content_parts(parts, limits)?)),
        other => other.cloned(),
    };
    let has_tool_calls = tool_calls.as_ref().is_some_and(|t| !t.is_empty());
    let allow_empty_assistant_tool_content = matches!(content, None | Some(Value::Null)) && role == "assistant" && has_tool_calls;
    let normalized_content = match content {
        Some(c @ (Value::String(_) | Value::Array(_))) => c,
        _ if allow_empty_assistant_tool_content => Value::from(""),
        _ => return Err("Message content must be a string or an array of content parts.".into()),
    };
    match &normalized_content {
        Value::String(s) => ensure_length(s, limits.max_message_content_chars, "message content")?,
        Value::Array(parts) => validate_content_parts(parts, limits)?,
        _ => {}
    }
    Ok(ChatMessage {
        role: role.to_string(),
        content: normalized_content,
        tool_calls: if has_tool_calls { tool_calls } else { None },
        tool_call_id,
        name,
        extra: Map::new(),
    })
}

static EMPTY_MAP: Lazy<Map<String, Value>> = Lazy::new(Map::new);

fn extract_inner(body: &Value, limits: &MessageLimits) -> Result<ExtractedRequest, String> {
    // `!requestBody || typeof requestBody !== 'object'` (arrays pass as objects)
    let obj = match body {
        Value::Object(m) => m,
        Value::Array(_) => &*EMPTY_MAP,
        _ => return Err("Invalid body.".into()),
    };
    let Some(raw_messages) = obj.get("messages").and_then(Value::as_array) else {
        return Err("Invalid messages format.".into());
    };
    let model = match obj.get("model") {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        _ => return Err("model parameter is required.".into()),
    };
    ensure_length(&model, limits.max_model_id_length, "model")?;

    let normalized_messages = raw_messages.iter().map(|m| normalize_message(m, limits)).collect::<Result<Vec<_>, _>>()?;

    let mut max_tokens = None;
    if let Some(v) = obj.get("max_tokens").filter(|v| !v.is_null()) {
        let parsed = js_parse_int(&js_string(v));
        if parsed.is_nan() || parsed <= 0.0 {
            return Err("Invalid max_tokens.".into());
        }
        max_tokens = Some(parsed);
    }

    // Drop trailing assistant turns; trailing system/developer instructions are kept
    // so provider adapters can map them to native instruction fields.
    let mut trimmed = normalized_messages;
    while trimmed.last().is_some_and(|m| m.role == "assistant") {
        trimmed.pop();
    }
    if trimmed.is_empty() {
        return Err("At least one user message is required.".into());
    }

    let normalized_model_id = model.to_lowercase();
    let is_codex_model = normalized_model_id.contains("codex");
    let user_message_count = trimmed.iter().filter(|m| m.role == "user").count();
    let has_tooling_request = obj.get("tools").and_then(Value::as_array).is_some_and(|t| !t.is_empty()) || obj.contains_key("tool_choice");
    let has_structured_history = trimmed.iter().any(|m| {
        m.role == "assistant" || m.role == "tool" || m.tool_calls.as_ref().is_some_and(|t| !t.is_empty()) || m.tool_call_id.is_some() || m.name.is_some()
    });
    let can_safely_collapse = !has_tooling_request && !has_structured_history;
    let should_collapse = can_safely_collapse
        && ((is_codex_model && limits.codex_single_turn_only)
            || (limits.responses_single_turn_only && is_responses_single_turn_model(&normalized_model_id) && user_message_count > 1));
    if should_collapse {
        trimmed = collapse_messages_to_latest_user_turn(trimmed, limits.max_message_count);
    }
    if limits.max_message_count > 0 && trimmed.len() > limits.max_message_count {
        trimmed = collapse_messages_to_latest_user_turn(trimmed, limits.max_message_count);
    }
    if limits.max_message_count > 0 && trimmed.len() > limits.max_message_count {
        return Err(format!("Too many messages. Limit is {}.", limits.max_message_count));
    }

    if limits.codex_single_turn_only && is_codex_model {
        let Some(last_user) = trimmed.iter().rev().find(|m| m.role == "user") else {
            return Err("At least one user message is required.".into());
        };
        if let Value::String(s) = &last_user.content {
            if js_len(js_trim(s)) < 2 {
                return Err("User message too short for codex; provide a longer prompt.".into());
            }
        }
    }

    Ok(ExtractedRequest { messages: trimmed, model, max_tokens })
}

/// `extractMessageFromRequestBody(requestBody)`: validates and normalizes a chat
/// completions body. Errors read `Request parse failed: <reason>`.
pub fn extract_message_from_request_body(request_body: &Value) -> anyhow::Result<ExtractedRequest> {
    extract_message_from_request_body_with_limits(request_body, &MessageLimits::from_env())
}

/// [`extract_message_from_request_body`] with explicit limits.
pub fn extract_message_from_request_body_with_limits(request_body: &Value, limits: &MessageLimits) -> anyhow::Result<ExtractedRequest> {
    match extract_inner(request_body, limits) {
        Ok(r) => Ok(r),
        Err(msg) => {
            tracing::error!("Error parsing request: {msg}");
            anyhow::bail!("Request parse failed: {msg}")
        }
    }
}

// ---------------------------------------------------------------------------
// Usage accounting
// ---------------------------------------------------------------------------

/// Options of `updateUserTokenUsage`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TokenUsageOptions {
    /// Defaults to true.
    pub increment_request: Option<bool>,
    pub model_id: Option<String>,
    pub prompt_tokens: Option<f64>,
    pub completion_tokens: Option<f64>,
    pub pricing_metric: Option<SpecialPricingMetric>,
    pub pricing_quantity: Option<f64>,
    pub pricing_unit_rate_override: Option<f64>,
}

/// A stored amount used as a number: finite and >= 0 (numeric strings accepted), else 0.
fn stored_amount(v: Option<&Value>) -> f64 {
    let n = match v {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        Some(Value::String(s)) => js_number_str(s),
        _ => 0.0,
    };
    if n.is_finite() && n >= 0.0 {
        n
    } else {
        0.0
    }
}

/// The record changes of one `updateUserTokenUsage` call (the `updateWithLock`
/// updater). Returns false when the key has no record.
pub fn apply_token_usage(keys: &mut Value, api_key: &str, number_of_tokens: f64, increment_request: bool, request_cost: f64, tiers: &TiersFile, now: i64) -> bool {
    let Some(user) = keys.as_object_mut().and_then(|k| k.get_mut(api_key)).and_then(Value::as_object_mut) else {
        return false;
    };
    let token_usage = stored_amount(user.get("tokenUsage")) + number_of_tokens;
    user.insert("tokenUsage".into(), num(token_usage));
    let request_count = stored_amount(user.get("requestCount")) + if increment_request { 1.0 } else { 0.0 };
    user.insert("requestCount".into(), num(request_count));

    let today_bucket = get_utc_day_bucket(now);
    if valid_day_bucket_of(user.get("dailyRequestDate")) != Some(today_bucket.as_str()) {
        user.insert("dailyRequestDate".into(), Value::from(today_bucket.clone()));
        user.insert("dailyRequestCount".into(), num(0.0));
    }
    let previous_daily = normalize_usage_counter(user.get("dailyRequestCount"));
    if increment_request {
        let daily = previous_daily + 1.0;
        user.insert("dailyRequestCount".into(), num(daily));
        let tier_key = match user.get("tier") {
            None => "undefined".to_string(),
            Some(v) => js_string(v),
        };
        let current_tier = tiers.get(&tier_key);
        if let Some(soft_rpd) = normalize_optional_counter(current_tier.and_then(|t| t.get("soft_rpd"))) {
            if previous_daily <= soft_rpd && daily > soft_rpd {
                let hard = normalize_hard_cap(current_tier.and_then(|t| t.get("rpd")));
                let user_id = user.get("userId").map(js_string).unwrap_or_else(|| "undefined".into());
                let key_id: String = hash_token(api_key).chars().take(12).collect();
                crate::log_warn!(
                    "[UsageWarning] API key {key_id} ({user_id}) exceeded its soft daily request target ({}) on {today_bucket}. Current billed requests today: {}{}.",
                    js_number_to_string(soft_rpd),
                    js_number_to_string(daily),
                    hard.map(|h| format!(" / hard cap {}", js_number_to_string(h))).unwrap_or_default()
                );
            }
        }
    } else {
        user.insert("dailyRequestCount".into(), num(previous_daily));
    }
    let paid_tokens = normalize_usage_counter(user.get("paidTokenUsage"));
    let paid_requests = normalize_usage_counter(user.get("paidRequestCount"));
    let paid_cost = normalize_usd_amount(user.get("paidEstimatedCost"));
    user.insert("paidTokenUsage".into(), num(paid_tokens));
    user.insert("paidRequestCount".into(), num(paid_requests));
    user.insert("paidEstimatedCost".into(), num(paid_cost));
    if request_cost > 0.0 {
        // 6 decimal places so sub-cent per-request costs are not rounded away.
        let next = normalize_usd_number(stored_amount(user.get("estimatedCost")) + request_cost);
        user.insert("estimatedCost".into(), num(next));
    } else if !user.contains_key("estimatedCost") {
        user.insert("estimatedCost".into(), num(0.0));
    }
    if !truthy(user.get("billingPeriodStartedAt")) {
        user.insert("billingPeriodStartedAt".into(), Value::from(iso_from_ms(now)));
    }
    true
}

static USAGE_UPDATE_COALESCING: Lazy<AtomicBool> =
    Lazy::new(|| AtomicBool::new(!matches!(crate::support::env::raw("USAGE_UPDATE_COALESCING").as_deref().map(str::trim), Some("0") | Some("false"))));

/// Whether usage updates go through the data manager's group commit
/// (`USAGE_UPDATE_COALESCING`, default on; `0`/`false` turns it off).
pub fn usage_update_coalescing_enabled() -> bool {
    USAGE_UPDATE_COALESCING.load(Ordering::Relaxed)
}

/// Override `USAGE_UPDATE_COALESCING` at runtime (benchmarks / tests).
pub fn set_usage_update_coalescing(enabled: bool) {
    USAGE_UPDATE_COALESCING.store(enabled, Ordering::Relaxed);
}

/// Wait until queued coalesced usage updates are committed (call on shutdown).
pub async fn flush_coalesced_token_usage() {
    data_manager().flush_coalesced_updates().await;
}

/// `updateUserTokenUsage(numberOfTokens, apiKey, options)`: adds tokens / a request /
/// estimated cost to the key's record and, for counted requests, bumps the completion
/// rate-limit counters.
pub async fn update_user_token_usage(number_of_tokens: f64, api_key: &str, options: TokenUsageOptions) -> anyhow::Result<()> {
    update_user_token_usage_with(data_manager(), number_of_tokens, api_key, options).await
}

pub async fn update_user_token_usage_with(dm: &DataManager, number_of_tokens: f64, api_key: &str, options: TokenUsageOptions) -> anyhow::Result<()> {
    if !number_of_tokens.is_finite() || number_of_tokens < 0.0 {
        let key_id = key_hash_prefix(api_key).await;
        crate::log_warn!("Invalid token count ({}) for key {key_id}.", js_number_to_string(number_of_tokens));
        return Ok(());
    }
    let increment_request = options.increment_request != Some(false);

    let pricing = refresh_pricing_cache(dm).await;
    let request_cost = calculate_request_cost(
        &pricing,
        number_of_tokens,
        options.model_id.as_deref(),
        options.prompt_tokens,
        options.completion_tokens,
        options.pricing_metric,
        options.pricing_quantity,
        options.pricing_unit_rate_override,
    );

    let tiers = load_tiers(false).await;
    let key_found = Arc::new(AtomicBool::new(false));
    if usage_update_coalescing_enabled() {
        // Group commit: concurrent usage updates share one keys read-modify-write.
        let (tiers, found, key) = (Arc::new(tiers), key_found.clone(), api_key.to_string());
        let op: SyncUpdater = Arc::new(move |current: &mut Value| {
            let ok = apply_token_usage(current, &key, number_of_tokens, increment_request, request_cost, &tiers, now_ms());
            found.store(ok, Ordering::SeqCst);
        });
        dm.update_coalesced(DataType::Keys, op, 3).await?;
    } else {
        let (tiers_ref, found_ref) = (&tiers, &key_found);
        dm.update_with_lock(
            DataType::Keys,
            move |mut current| {
                let found = apply_token_usage(&mut current, api_key, number_of_tokens, increment_request, request_cost, tiers_ref, now_ms());
                found_ref.store(found, Ordering::SeqCst);
                async move { Ok(current) }
            },
            3,
        )
        .await?;
    }

    if !key_found.load(Ordering::SeqCst) {
        let key_id = key_hash_prefix(api_key).await;
        crate::log_warn!("Update token usage failed: key {key_id} not found.");
        return Ok(());
    }
    if !increment_request {
        return Ok(());
    }
    if let Err(error) = increment_completion_rate_limit_counters(api_key).await {
        log_completion_rate_limit_increment_failure(api_key, &error);
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod parity;
#[cfg(test)]
mod tests;
