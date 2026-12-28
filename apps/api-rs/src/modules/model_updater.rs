//! Port of `apps/api/modules/modelUpdater.ts`.
//!
//! Keeps `models.json` in sync with `providers.json`: per-model provider counts (usable /
//! active / known / cooling-down / temporarily-unavailable), availability-constrained
//! models that are retained with zero active providers, remembered capabilities
//! (`logs/model-capabilities.json`, `logs/probe-tested.json`), dynamic pricing derived from
//! `pricing.json` + `dev/routermodels.json` and the provider count, remembered pricing
//! (`logs/model-pricing.json`), owner guessing and measured throughput.
//!
//! Paths: the TS resolved `pricing.json`, `dev/routermodels.json` and `logs/` relative to
//! its own source directory (`apps/api`). The Rust server runs from `apps/api`, so they
//! resolve against the process cwd (or `ANYGPT_API_DIR` when set); `ANYGPT_LOG_DIR`
//! overrides the log directory exactly like the TS.
//!
//! Fixes vs. the TS:
//! - Throughput: the token-speed samples were collected only for *disabled* providers
//!   with an availability constraint (a refactor moved the block into the wrong branch),
//!   so `throughput` was effectively never measured. Samples now come from enabled
//!   providers whose model entry is counted, as the original code did.
//! - Races on models.json: the sync was an unlocked load → compute → save, so concurrent
//!   syncs (provider handler, admin routes, admin key sync) and other writers could lose
//!   updates. Syncs are now serialized in-process, and the models update is computed
//!   inside `DataManager::update_with_lock` (Redis WATCH/MULTI or the per-type file
//!   lock) against the latest models data; nothing is written when nothing changed.
//! - The capability/pricing cache files are written atomically (temp file + rename), so
//!   readers (probe scripts, other instances) never see a torn file, and they are capped
//!   at `MODEL_UPDATER_CACHE_MAX_ENTRIES` (default 50 000) entries — models no longer in
//!   models.json are evicted first — instead of growing without bound.
//! - `pricing.json` falls back to the copy bundled at build time when the runtime file
//!   is missing or invalid (the TS silently priced every model at null/zero).
//! - Non-numeric `PROVIDER_COOLDOWN_MS` / `SHARED_PROVIDER_RETRY_AFTER_SAFETY_MS` fall
//!   back to their defaults (the TS propagated `NaN`, disabling cooldowns).
//! - A `null`/non-object provider entry no longer aborts the whole sync with a
//!   `TypeError`; it is skipped.
//! - The admin key sync runs the sync through [`refresh_provider_counts_in_models_file_with`]
//!   with `force: true` instead of temporarily rewriting `process.env.DISABLE_MODEL_SYNC`
//!   (a process-global race in the TS, and unsound `set_var` in a threaded Rust process).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use once_cell::sync::Lazy;
use parking_lot::{Mutex, RwLock};
use regex::Regex;
use serde_json::{Map, Value};

use crate::modules::data_manager::{data_manager, DataManager, DataType};
use crate::modules::error_classification::{extract_retry_after_ms, js_trim};
use crate::modules::openai_route_utils::{is_non_chat_model, NonChatModelKind};
use crate::modules::request_queue::js_to_fixed;
use crate::modules::token_estimation::js_json_stringify;
use crate::modules::video_pricing::build_video_pricing_metadata;
use crate::support::js::{js_number, js_number_str, js_string, now_ms, truthy};

const COMP_BASE_RATE: f64 = 0.0233; // Competitor ULTRA effective rate per M tokens
const UNDERCUT_FACTOR: f64 = 0.80; // 20% cheaper than competitor
const MODEL_OBJECT_TYPE: &str = "model";
const TOKEN_PRICE_DECIMALS: i32 = 6;
const SPECIAL_PRICE_DECIMALS: i32 = 8;
const CAPABILITY_ORDER: [&str; 6] = ["text", "image_input", "image_output", "audio_input", "audio_output", "tool_calling"];
const BUNDLED_PRICING_JSON: &str = include_str!("../../../api/pricing.json");
const KEY_ORDER: [&str; 12] = [
    "id",
    "object",
    "created",
    "owned_by",
    "providers",
    "active_providers",
    "known_providers",
    "cooling_down_providers",
    "temporarily_unavailable_providers",
    "throughput",
    "capabilities",
    "pricing",
];

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

fn env_ms(name: &str, default: f64) -> f64 {
    let n = crate::support::env::number(name, default);
    if n.is_finite() {
        n
    } else {
        default
    }
}

static PROVIDER_COOLDOWN_MS: Lazy<f64> = Lazy::new(|| env_ms("PROVIDER_COOLDOWN_MS", 60_000.0).max(0.0));
static PROVIDER_AUTH_FAILURE_FAST_SKIP_MS: Lazy<f64> = Lazy::new(|| {
    let parsed = crate::support::env::raw("PROVIDER_AUTH_FAILURE_FAST_SKIP_MS").map(|r| js_number_str(&r)).unwrap_or(f64::NAN);
    if parsed.is_finite() && parsed > 0.0 {
        parsed.floor()
    } else {
        600_000.0
    }
});
static SHARED_PROVIDER_RETRY_AFTER_SAFETY_MS: Lazy<f64> = Lazy::new(|| {
    let raw = crate::support::env::number("SHARED_PROVIDER_RETRY_AFTER_SAFETY_MS", 350.0);
    if raw.is_finite() && raw >= 0.0 {
        raw.floor()
    } else {
        350.0
    }
});
static CACHE_MAX_ENTRIES: Lazy<usize> = Lazy::new(|| {
    let n = crate::support::env::number("MODEL_UPDATER_CACHE_MAX_ENTRIES", 50_000.0);
    if n.is_finite() && n >= 1.0 {
        n as usize
    } else {
        50_000
    }
});

/// Where the model updater reads and writes its files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelUpdaterPaths {
    /// `apps/api` (`pricing.json`, `dev/routermodels.json`).
    pub workspace_dir: PathBuf,
    /// `ANYGPT_LOG_DIR` or `<workspace>/logs` (capability / probe / pricing caches).
    pub log_dir: PathBuf,
}

impl ModelUpdaterPaths {
    /// Paths from the environment (`ANYGPT_API_DIR` or cwd; `ANYGPT_LOG_DIR`).
    pub fn from_env() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let workspace_dir = match crate::support::env::str_opt("ANYGPT_API_DIR") {
            Some(dir) => cwd.join(dir),
            None => cwd.clone(),
        };
        let log_dir = match crate::support::env::str_opt("ANYGPT_LOG_DIR") {
            Some(dir) => cwd.join(dir),
            None => workspace_dir.join("logs"),
        };
        ModelUpdaterPaths { workspace_dir, log_dir }
    }

    pub fn new(workspace_dir: impl Into<PathBuf>, log_dir: impl Into<PathBuf>) -> Self {
        ModelUpdaterPaths { workspace_dir: workspace_dir.into(), log_dir: log_dir.into() }
    }

    pub fn capabilities_cache_path(&self) -> PathBuf {
        self.log_dir.join("model-capabilities.json")
    }
    pub fn probe_tested_path(&self) -> PathBuf {
        self.log_dir.join("probe-tested.json")
    }
    pub fn pricing_cache_path(&self) -> PathBuf {
        self.log_dir.join("model-pricing.json")
    }
    pub fn router_models_pricing_path(&self) -> PathBuf {
        self.workspace_dir.join("dev").join("routermodels.json")
    }
    pub fn base_pricing_path(&self) -> PathBuf {
        self.workspace_dir.join("pricing.json")
    }
}

/// Base pricing loaded from `pricing.json` merged over `dev/routermodels.json`
/// (`loadBasePricing` / `loadSupplementalRouterPricing` with their module caches).
pub struct PricingSource {
    paths: ModelUpdaterPaths,
    base: RwLock<Option<Arc<Map<String, Value>>>>,
    supplemental: RwLock<Option<Arc<Map<String, Value>>>>,
}

impl PricingSource {
    pub fn new(paths: ModelUpdaterPaths) -> Self {
        PricingSource { paths, base: RwLock::new(None), supplemental: RwLock::new(None) }
    }

    pub fn paths(&self) -> &ModelUpdaterPaths {
        &self.paths
    }

    fn load_supplemental_router_pricing(&self) -> Arc<Map<String, Value>> {
        if let Some(cached) = self.supplemental.read().clone() {
            return cached;
        }
        let mut next = Map::new();
        let path = self.paths.router_models_pricing_path();
        if let Ok(raw) = std::fs::read_to_string(&path) {
            if let Ok(parsed) = serde_json::from_str::<Value>(&raw) {
                for row in parsed.get("data").and_then(Value::as_array).into_iter().flatten() {
                    let slug = match row.get("slug") {
                        Some(Value::String(s)) if !s.is_empty() => s.clone(),
                        _ => continue,
                    };
                    let endpoint_pricing = row.get("endpoint").and_then(|e| e.get("pricing"));
                    let entry = if truthy(endpoint_pricing) { endpoint_pricing } else { row.get("pricing") };
                    if let Some(pricing) = normalize_router_pricing(entry) {
                        next.insert(slug, pricing);
                    }
                }
            }
        }
        let next = Arc::new(next);
        *self.supplemental.write() = Some(next.clone());
        next
    }

    /// `loadBasePricing()`.
    pub fn load_base_pricing(&self) -> Arc<Map<String, Value>> {
        if let Some(cached) = self.base.read().clone() {
            return cached;
        }
        let runtime = std::fs::read_to_string(self.paths.base_pricing_path())
            .ok()
            .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
            .filter(Value::is_object);
        let parsed = match runtime {
            Some(v) => v,
            None => {
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| {
                    tracing::warn!(
                        "[ModelUpdater] {} is missing or invalid; using the pricing.json bundled at build time.",
                        self.paths.base_pricing_path().display()
                    )
                });
                match serde_json::from_str::<Value>(BUNDLED_PRICING_JSON) {
                    Ok(v) => v,
                    Err(_) => return self.load_supplemental_router_pricing(),
                }
            }
        };
        let mut merged = (*self.load_supplemental_router_pricing()).clone();
        if let Some(Value::Object(models)) = parsed.get("models") {
            for (k, v) in models {
                merged.insert(k.clone(), v.clone());
            }
        }
        let merged = Arc::new(merged);
        *self.base.write() = Some(merged.clone());
        merged
    }

    /// Drop the cached pricing so the next call re-reads the files.
    pub fn reload(&self) {
        *self.base.write() = None;
        *self.supplemental.write() = None;
    }
}

static DEFAULT_PATHS: Lazy<ModelUpdaterPaths> = Lazy::new(ModelUpdaterPaths::from_env);
static DEFAULT_PRICING: Lazy<PricingSource> = Lazy::new(|| PricingSource::new(DEFAULT_PATHS.clone()));
/// Serializes syncs in this process (cache files + models.json read-modify-write).
static REFRESH_LOCK: Lazy<tokio::sync::Mutex<()>> = Lazy::new(|| tokio::sync::Mutex::new(()));

// ---------------------------------------------------------------------------
// JS helpers
// ---------------------------------------------------------------------------

/// JSON number the way JS prints it (integral values as integers).
pub(crate) fn json_num(x: f64) -> Value {
    if x.is_finite() && x.fract() == 0.0 && x.abs() < 9.007_199_254_740_992e15 {
        Value::from(x as i64)
    } else {
        serde_json::Number::from_f64(x).map(Value::Number).unwrap_or(Value::Null)
    }
}

/// `Math.round` (ties toward +∞, exact for all f64).
fn math_round(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let f = x.floor();
    if x - f >= 0.5 {
        f + 1.0
    } else {
        f
    }
}

fn round_to(value: f64, decimals: i32) -> f64 {
    let factor = 10f64.powi(decimals);
    math_round(value * factor) / factor
}

/// `String(x || '')`
fn str_or_empty(v: Option<&Value>) -> String {
    if truthy(v) {
        js_string(v.unwrap_or(&Value::Null))
    } else {
        String::new()
    }
}

/// `Number.parseFloat(s)`: longest numeric prefix after leading whitespace.
fn parse_float(s: &str) -> f64 {
    let t = s.trim_start_matches(crate::modules::error_classification::is_js_whitespace);
    static NUM: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"^[+-]?(?:Infinity|[0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?|\.[0-9]+(?:[eE][+-]?[0-9]+)?)").expect("regex"));
    match NUM.find(t) {
        Some(m) => {
            let txt = m.as_str();
            if txt.ends_with("Infinity") {
                if txt.starts_with('-') {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }
            } else {
                txt.parse::<f64>().unwrap_or(f64::NAN)
            }
        }
        None => f64::NAN,
    }
}

/// `Number.parseFloat(x.toFixed(d))`
fn fixed(x: f64, digits: usize) -> f64 {
    parse_float(&js_to_fixed(x, digits))
}

/// `Object.entries(v)` for objects and arrays.
fn entries(v: &Value) -> Vec<(String, &Value)> {
    match v {
        Value::Object(m) => m.iter().map(|(k, v)| (k.clone(), v)).collect(),
        Value::Array(a) => a.iter().enumerate().map(|(i, v)| (i.to_string(), v)).collect(),
        _ => Vec::new(),
    }
}

/// Property key of a model entry (`model.id`, coerced like a JS property key).
fn model_key(model: &Value) -> String {
    match model.get("id") {
        Some(Value::String(s)) => s.clone(),
        None => "undefined".to_string(),
        Some(v) => js_string(v),
    }
}

fn get_path<'a>(v: Option<&'a Value>, keys: &[&str]) -> Option<&'a Value> {
    let mut cur = v?;
    for k in keys {
        cur = cur.get(*k)?;
    }
    Some(cur)
}

fn is_true(v: Option<&Value>) -> bool {
    matches!(v, Some(Value::Bool(true)))
}

fn nonempty_array(v: Option<&Value>) -> bool {
    matches!(v, Some(Value::Array(a)) if !a.is_empty())
}

// ---------------------------------------------------------------------------
// Capabilities
// ---------------------------------------------------------------------------

/// `extractTokenSpeed(modelData)`: `avg_token_speed`, else `token_generation_speed`
/// unless it is the provider default sentinel 50.
fn extract_token_speed(model_data: Option<&Value>) -> Option<f64> {
    let num = |k: &str| model_data.and_then(|m| m.get(k)).and_then(Value::as_f64);
    if let Some(avg) = num("avg_token_speed").filter(|v| *v > 0.0) {
        return Some(avg);
    }
    num("token_generation_speed").filter(|v| *v > 0.0 && *v != 50.0)
}

fn normalize_capabilities<I: IntoIterator<Item = String>>(caps: I) -> Vec<String> {
    let mut unique: IndexSet<String> = IndexSet::new();
    for cap in caps {
        if !cap.is_empty() {
            unique.insert(cap);
        }
    }
    let mut ordered = Vec::new();
    for cap in CAPABILITY_ORDER {
        if unique.shift_remove(cap) {
            ordered.push(cap.to_string());
        }
    }
    ordered.extend(unique);
    ordered
}

fn infer_capabilities_from_stored_results(entry: Option<&Value>) -> Vec<String> {
    let Some(entry) = entry else { return Vec::new() };
    CAPABILITY_ORDER
        .iter()
        .filter(|cap| matches!(entry.get(**cap), Some(Value::String(s)) if s.to_lowercase().starts_with("ok")))
        .map(|c| c.to_string())
        .collect()
}

fn string_caps(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string).collect(),
        _ => Vec::new(),
    }
}

type CapabilitiesCache = IndexMap<String, Vec<String>>;
type PricingCache = IndexMap<String, Value>;

fn get_remembered_capabilities(
    model_id: &str,
    current: Option<&Value>,
    capabilities_cache: &CapabilitiesCache,
    probe_data: &Value,
) -> Vec<String> {
    let mut all = string_caps(current);
    if let Some(cached) = capabilities_cache.get(model_id) {
        all.extend(cached.iter().filter(|c| !c.is_empty()).cloned());
    }
    all.extend(infer_capabilities_from_stored_results(probe_data.get(model_id)));
    normalize_capabilities(all)
}

fn load_capabilities_cache(paths: &ModelUpdaterPaths) -> CapabilitiesCache {
    let mut out = CapabilitiesCache::new();
    let Ok(raw) = std::fs::read_to_string(paths.capabilities_cache_path()) else { return out };
    let Ok(Value::Object(parsed)) = serde_json::from_str::<Value>(&raw) else { return out };
    for (model_id, caps) in parsed {
        if caps.is_array() {
            let filtered = string_caps(Some(&caps));
            if !filtered.is_empty() {
                out.insert(model_id, filtered);
            }
        }
    }
    out
}

/// `{ data, capability_skips }` of probe-tested.json (both objects).
struct ProbeTested {
    data: Value,
    capability_skips: Value,
}

fn load_probe_tested(paths: &ModelUpdaterPaths) -> ProbeTested {
    let empty = || ProbeTested { data: Value::Object(Map::new()), capability_skips: Value::Object(Map::new()) };
    let Ok(raw) = std::fs::read_to_string(paths.probe_tested_path()) else { return empty() };
    let parsed: Value = match serde_json::from_str(&raw) {
        Ok(v @ (Value::Object(_) | Value::Array(_))) => v,
        _ => return empty(),
    };
    let obj = |k: &str| match parsed.get(k) {
        Some(v @ (Value::Object(_) | Value::Array(_))) => v.clone(),
        _ => Value::Object(Map::new()),
    };
    ProbeTested { data: obj("data"), capability_skips: obj("capability_skips") }
}

fn is_probe_entry_empty(entry: Option<&Value>) -> bool {
    match entry {
        None => true,
        Some(v) if !truthy(Some(v)) => true,
        Some(v) => entries(v).is_empty(),
    }
}

fn is_pricing_record(v: Option<&Value>) -> bool {
    matches!(v, Some(Value::Object(_)))
}

fn load_pricing_cache(paths: &ModelUpdaterPaths) -> PricingCache {
    let mut out = PricingCache::new();
    let Ok(raw) = std::fs::read_to_string(paths.pricing_cache_path()) else { return out };
    let Ok(Value::Object(parsed)) = serde_json::from_str::<Value>(&raw) else { return out };
    for (model_id, pricing) in parsed {
        if pricing.is_object() {
            out.insert(model_id, pricing);
        }
    }
    out
}

/// Atomic JSON write (temp file in the same directory + rename).
fn write_json_atomic(path: &Path, value: &Value) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let text = serde_json::to_string_pretty(value).map_err(std::io::Error::other)?;
    let tmp = path.with_extension(format!("json.tmp-{}-{}", std::process::id(), crate::modules::openai_route_utils::random_base36(8)));
    let result = (|| {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        std::fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// Caps a cache map, evicting entries for models not in `live` first, then the oldest.
fn cap_cache<V>(cache: &mut IndexMap<String, V>, live: &HashSet<String>, max: usize) {
    if cache.len() <= max {
        return;
    }
    let mut excess = cache.len() - max;
    cache.retain(|k, _| {
        if excess > 0 && !live.contains(k) {
            excess -= 1;
            false
        } else {
            true
        }
    });
    while cache.len() > max {
        cache.shift_remove_index(0);
    }
}

fn save_capabilities_cache(paths: &ModelUpdaterPaths, cache: &CapabilitiesCache) {
    let value = Value::Object(cache.iter().map(|(k, v)| (k.clone(), Value::from(v.clone()))).collect());
    // Ignore cache write failures; should not block model sync.
    let _ = write_json_atomic(&paths.capabilities_cache_path(), &value);
}

fn save_pricing_cache(paths: &ModelUpdaterPaths, cache: &PricingCache) {
    let value = Value::Object(cache.iter().map(|(k, v)| (k.clone(), v.clone())).collect());
    // Pricing cache write failures should not block model sync.
    let _ = write_json_atomic(&paths.pricing_cache_path(), &value);
}

fn are_capabilities_equal(a: Option<&[String]>, b: Option<&[String]>) -> bool {
    matches!((a, b), (Some(a), Some(b)) if a == b)
}

// ---------------------------------------------------------------------------
// Availability constraints
// ---------------------------------------------------------------------------

include!("model_updater/image_output_aliases.rs");

fn capability_alias(normalized: &str) -> Option<&'static str> {
    static IMAGE_OUTPUT: Lazy<HashSet<&'static str>> = Lazy::new(|| IMAGE_OUTPUT_ALIASES.iter().copied().collect());
    if IMAGE_OUTPUT.contains(normalized) {
        return Some("image_output");
    }
    match normalized {
        "vision" | "image_input_vision" => Some("image_input"),
        "audio" | "speech_to_text" | "speech_input" | "transcription" => Some("audio_input"),
        "text_to_speech" | "speech" | "speech_output" => Some("audio_output"),
        "tools" | "function_calling" | "tool_use" => Some("tool_calling"),
        _ => None,
    }
}

static SPACE_OR_DASH: Lazy<Regex> = Lazy::new(|| Regex::new(r"[\s-]+").expect("regex"));

fn normalize_capability_constraint_key(key: Option<&Value>) -> String {
    let lowered = js_trim(&str_or_empty(key)).to_lowercase();
    let normalized = SPACE_OR_DASH.replace_all(&lowered, "_").into_owned();
    if normalized.is_empty() {
        return normalized;
    }
    capability_alias(&normalized).map(str::to_string).unwrap_or(normalized)
}

#[derive(Debug, Default, Clone, PartialEq)]
struct AvailabilityConstraintMetadata {
    blocked: Vec<String>,
    skips: IndexMap<String, String>,
    reason_texts: Vec<String>,
    /// Any reason text matches `isAvailabilityConstraintReason` (evaluated once).
    reason_constraint: bool,
}

impl AvailabilityConstraintMetadata {
    fn has_skip_or_block(&self, cap: &str) -> bool {
        self.skips.get(cap).map(|s| !js_trim(s).is_empty()).unwrap_or(false) || self.blocked.iter().any(|b| b == cap)
    }
}

fn collect_availability_constraint_metadata(model_data: Option<&Value>) -> AvailabilityConstraintMetadata {
    let md = match model_data {
        Some(v @ (Value::Object(_) | Value::Array(_))) => v,
        _ => return AvailabilityConstraintMetadata::default(),
    };
    let availability = md.get("availability");
    let mut blocked: IndexSet<String> = IndexSet::new();
    for source in [
        md.get("capability_blocked"),
        md.get("blocked"),
        get_path(availability, &["capability_blocked"]),
        get_path(availability, &["blocked"]),
    ] {
        if let Some(Value::Array(items)) = source {
            for item in items {
                let key = normalize_capability_constraint_key(Some(item));
                if !key.is_empty() {
                    blocked.insert(key);
                }
            }
        }
    }
    let mut skips: IndexMap<String, String> = IndexMap::new();
    for source in [
        get_path(availability, &["capability_skips"]),
        get_path(availability, &["skips"]),
        md.get("capability_skips"),
        md.get("skips"),
    ] {
        let Some(source) = source.filter(|s| truthy(Some(s)) && (s.is_object() || s.is_array())) else { continue };
        for (key, value) in entries(source) {
            let normalized_key = normalize_capability_constraint_key(Some(&Value::String(key)));
            let normalized_value = js_trim(&str_or_empty(Some(value))).to_string();
            if normalized_key.is_empty() || normalized_value.is_empty() || skips.contains_key(&normalized_key) {
                continue;
            }
            skips.insert(normalized_key, normalized_value);
        }
    }
    let reason_texts = [
        md.get("reason"),
        md.get("unavailable_reason"),
        md.get("removal_reason"),
        get_path(availability, &["reason"]),
        get_path(availability, &["unavailable_reason"]),
        get_path(availability, &["removal_reason"]),
    ]
    .into_iter()
    .map(|v| js_trim(&str_or_empty(v)).to_string())
    .filter(|s| !s.is_empty())
    .collect::<Vec<String>>();
    let reason_constraint = reason_texts.iter().any(|r| is_availability_constraint_reason(r));
    AvailabilityConstraintMetadata { blocked: blocked.into_iter().collect(), skips, reason_texts, reason_constraint }
}

static AVAILABILITY_REASON: Lazy<Regex> = Lazy::new(|| {
    regex::RegexBuilder::new(include_str!("model_updater/availability_reason_regex.txt"))
        .size_limit(64 * 1024 * 1024)
        .dfa_size_limit(64 * 1024 * 1024)
        .build()
        .expect("availability regex")
});

/// `isAvailabilityConstraintReason(value)` on `String(value || '')`.
fn is_availability_constraint_reason(value: &str) -> bool {
    let normalized = js_trim(value).to_lowercase();
    !normalized.is_empty() && AVAILABILITY_REASON.is_match(&normalized)
}

fn should_count_provider_model(model_id: &str, model_data: Option<&Value>) -> bool {
    let availability = collect_availability_constraint_metadata(model_data);
    should_count_provider_model_with(model_id, model_data, &availability)
}

fn should_count_provider_model_with(model_id: &str, model_data: Option<&Value>, availability: &AvailabilityConstraintMetadata) -> bool {
    let Some(md) = model_data.filter(|m| m.is_object() || m.is_array()) else { return false };
    if is_true(md.get("disabled")) || is_true(md.get("removed")) || is_true(md.get("unavailable")) {
        return false;
    }
    let non_chat = is_non_chat_model(model_id);
    let has_reason_constraint = availability.reason_constraint;
    match non_chat {
        Some(NonChatModelKind::ImageGen) | Some(NonChatModelKind::VideoGen)
            if availability.has_skip_or_block("image_output") || has_reason_constraint =>
        {
            false
        }
        Some(NonChatModelKind::Tts) if availability.has_skip_or_block("audio_output") => false,
        Some(NonChatModelKind::Stt) if availability.has_skip_or_block("audio_input") => false,
        _ => true,
    }
}

fn has_availability_constraint(model_id: &str, model_data: Option<&Value>) -> bool {
    let availability = collect_availability_constraint_metadata(model_data);
    has_availability_constraint_with(model_id, model_data, &availability)
}

fn has_availability_constraint_with(model_id: &str, model_data: Option<&Value>, availability: &AvailabilityConstraintMetadata) -> bool {
    let Some(md) = model_data.filter(|m| m.is_object() || m.is_array()) else { return false };
    let explicit_reason = availability.reason_constraint;
    let provider_event_reason = availability.reason_texts.iter().any(|r| {
        let n = js_trim(r).to_lowercase();
        n.contains("provider_cap_blocked") || n.contains("provider_model_removed")
    });
    let capability_scoped = !availability.blocked.is_empty() || !availability.skips.is_empty();

    if (explicit_reason || provider_event_reason) && capability_scoped {
        return true;
    }
    if is_true(md.get("removed")) || is_true(md.get("unavailable")) || is_true(md.get("disabled")) {
        return explicit_reason || provider_event_reason || capability_scoped;
    }
    let non_chat = is_non_chat_model(model_id);
    let image = availability.has_skip_or_block("image_output");
    let audio_out = availability.has_skip_or_block("audio_output");
    let audio_in = availability.has_skip_or_block("audio_input");
    if explicit_reason && (image || audio_out || audio_in) {
        return true;
    }
    match non_chat {
        Some(NonChatModelKind::ImageGen) | Some(NonChatModelKind::VideoGen) => image || explicit_reason,
        Some(NonChatModelKind::Tts) => audio_out,
        Some(NonChatModelKind::Stt) => audio_in,
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Provider availability (persisted error state)
// ---------------------------------------------------------------------------

fn is_shared_rate_limit_provider(provider_id: &str) -> bool {
    let n = provider_id.to_lowercase();
    if n.is_empty() {
        return true;
    }
    !(n.contains("ollama") || n.contains("mock") || n.contains("local"))
}

struct ProviderErrorSnapshot {
    message: String,
    code: String,
    status: Option<f64>,
    last_error_at: f64,
}

fn first_truthy<'a>(p: &'a Value, keys: &[&str]) -> Option<&'a Value> {
    keys.iter().filter_map(|k| p.get(*k)).find(|v| truthy(Some(v)))
}

fn get_provider_error_snapshot(provider: &Value) -> ProviderErrorSnapshot {
    let message = str_or_empty(first_truthy(provider, &["lastError", "last_error", "disabled_reason", "disabledReason"]));
    let code = str_or_empty(first_truthy(provider, &["lastErrorCode", "last_error_code"]));
    let status_raw = first_truthy(provider, &["lastStatus", "last_status"]).map(js_number).unwrap_or(0.0);
    let at_raw = first_truthy(provider, &["lastErrorAt", "last_error_at"]).map(js_number).unwrap_or(0.0);
    ProviderErrorSnapshot {
        message,
        code,
        status: (status_raw.is_finite() && status_raw > 0.0).then(|| status_raw.floor()),
        last_error_at: if at_raw.is_finite() && at_raw > 0.0 { at_raw.floor() } else { 0.0 },
    }
}

fn any(h: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| h.contains(n))
}

fn is_persisted_rate_limit_signal(message: &str, code: &str, status: Option<f64>) -> bool {
    let combined = format!("{message} {code}").to_lowercase();
    status == Some(429.0)
        || status == Some(402.0)
        || any(
            &combined,
            &[
                "too many requests",
                "quota exceeded",
                "quota exhausted",
                "quota limit reached",
                "you exceeded your current quota",
                "resource has been exhausted",
                "resource_exhausted",
                "resource exhausted",
                "insufficient_quota",
                "free tier",
                "retrydelay",
                "retry delay",
                "retryinfo",
                "payment required",
                "generativelanguage.googleapis.com/generate_content",
            ],
        )
}

fn is_persisted_auth_failure_signal(message: &str, code: &str, status: Option<f64>) -> bool {
    let combined = format!("{message} {code}").to_lowercase();
    status == Some(401.0)
        || status == Some(403.0)
        || any(
            &combined,
            &[
                "api key not found",
                "api key not valid",
                "api key expired",
                "please renew the api key",
                "invalid api key",
                "incorrect api key provided",
                "invalid_api_key",
                "service_disabled",
                "accessnotconfigured",
                "permission denied",
                "forbidden",
                "authentication failed",
                "authentication error",
                "generative language api has not been used in project",
                "generative language api is disabled",
                "gemini_api_disabled",
                "gemini_project_auth_failure",
            ],
        )
}

fn is_persisted_temporary_skip_signal(message: &str, code: &str, status: Option<f64>) -> bool {
    if is_persisted_rate_limit_signal(message, code, status) {
        return false;
    }
    if is_persisted_auth_failure_signal(message, code, status) {
        return true;
    }
    let combined = format!("{message} {code}").to_lowercase();
    any(
        &combined,
        &[
            "invalid_response_structure",
            "invalid response structure",
            "empty streaming response",
            "returned an empty streaming response",
            "request timed out after",
            "aborterror",
            "timed out",
        ],
    )
}

/// A provider's persisted error state, classified once per provider (the TS
/// re-derived it for every model of the provider).
struct ProviderErrorState {
    last_error_at: f64,
    rate_limited: bool,
    temporary_skip: bool,
    retry_after_ms: Option<f64>,
    shared: bool,
}

impl ProviderErrorState {
    fn new(provider: &Value) -> Self {
        let snap = get_provider_error_snapshot(provider);
        let rate_limited = snap.last_error_at > 0.0 && is_persisted_rate_limit_signal(&snap.message, &snap.code, snap.status);
        ProviderErrorState {
            last_error_at: snap.last_error_at,
            rate_limited,
            temporary_skip: snap.last_error_at > 0.0 && is_persisted_temporary_skip_signal(&snap.message, &snap.code, snap.status),
            retry_after_ms: if rate_limited { extract_retry_after_ms(&snap.message).filter(|v| *v > 0).map(|v| v as f64) } else { None },
            shared: is_shared_rate_limit_provider(&str_or_empty(provider.get("id"))),
        }
    }
}

fn get_persisted_provider_cooldown_remaining_ms(state: &ProviderErrorState, model_data: Option<&Value>, now: f64) -> Option<f64> {
    if state.last_error_at <= 0.0 || !state.rate_limited {
        return None;
    }
    let cooldown_setting = *PROVIDER_COOLDOWN_MS;
    let mut cooldown: Option<f64> = state.retry_after_ms.map(|v| v.ceil().max(1.0));
    if cooldown.is_none() {
        let window = js_number(get_path(model_data, &["rate_limit_window_ms"]).unwrap_or(&Value::from(0)));
        if window.is_finite() && window > 0.0 {
            cooldown = Some(cooldown_setting.min(window.ceil()).max(1_000.0));
        }
    }
    if cooldown.is_none() {
        let rps = js_number(get_path(model_data, &["rate_limit_rps"]).unwrap_or(&Value::from(0)));
        if rps.is_finite() && rps > 0.0 {
            cooldown = Some(cooldown_setting.min((1_000.0 / rps).ceil().max(1_000.0)));
        }
    }
    if cooldown.is_none() && cooldown_setting > 0.0 {
        cooldown = Some(cooldown_setting);
    }
    let mut cooldown = cooldown.filter(|c| *c > 0.0)?;
    if state.shared {
        cooldown += *SHARED_PROVIDER_RETRY_AFTER_SAFETY_MS;
    }
    let remaining = state.last_error_at + cooldown - now;
    (remaining > 0.0).then_some(remaining)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProviderAvailability {
    Usable,
    CoolingDown,
    TemporarilyUnavailable,
}

fn classify_active_provider_availability(state: &ProviderErrorState, model_data: Option<&Value>, now: f64) -> ProviderAvailability {
    if state.last_error_at <= 0.0 {
        return ProviderAvailability::Usable;
    }
    if get_persisted_provider_cooldown_remaining_ms(state, model_data, now).is_some() {
        return ProviderAvailability::CoolingDown;
    }
    if now - state.last_error_at > *PROVIDER_AUTH_FAILURE_FAST_SKIP_MS {
        return ProviderAvailability::Usable;
    }
    if state.temporary_skip {
        return ProviderAvailability::TemporarilyUnavailable;
    }
    ProviderAvailability::Usable
}

/// `LiveProviderCountSummary`
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct LiveProviderCountSummary {
    pub providers: i64,
    pub active_providers: i64,
    pub known_providers: i64,
    pub cooling_down_providers: i64,
    pub temporarily_unavailable_providers: i64,
}

fn provider_models(provider: &Value) -> Option<&Map<String, Value>> {
    provider.get("models").and_then(Value::as_object)
}

fn collect_live_provider_count_summaries(
    providers: &Value,
    model_ids: Option<&HashSet<String>>,
    now: f64,
) -> HashMap<String, LiveProviderCountSummary> {
    let mut summaries: HashMap<String, LiveProviderCountSummary> = HashMap::new();
    for provider in providers.as_array().into_iter().flatten() {
        let Some(models) = provider_models(provider) else { continue };
        let error_state = ProviderErrorState::new(provider);
        for (model_id, model_data) in models {
            if model_ids.is_some_and(|ids| !ids.contains(model_id)) {
                continue;
            }
            if !should_count_provider_model(model_id, Some(model_data)) {
                continue;
            }
            let s = summaries.entry(model_id.clone()).or_default();
            s.known_providers += 1;
            if truthy(provider.get("disabled")) || is_true(model_data.get("disabled")) {
                continue;
            }
            s.active_providers += 1;
            match classify_active_provider_availability(&error_state, Some(model_data), now) {
                ProviderAvailability::Usable => s.providers += 1,
                ProviderAvailability::CoolingDown => s.cooling_down_providers += 1,
                ProviderAvailability::TemporarilyUnavailable => s.temporarily_unavailable_providers += 1,
            }
        }
    }
    if let Some(ids) = model_ids {
        for id in ids {
            summaries.entry(id.clone()).or_default();
        }
    }
    summaries
}

/// `applyLiveProviderCountsToModelsData(modelsData, providersData, now)`: a copy of the
/// models file with live provider counts (and dynamic pricing) for the `/v1/models`
/// listing. Does not write anything.
pub fn apply_live_provider_counts_to_models_data(models_data: &Value, providers_data: &Value, now: i64) -> Value {
    apply_live_provider_counts_with(&DEFAULT_PRICING, models_data, providers_data, now)
}

pub fn apply_live_provider_counts_with(pricing: &PricingSource, models_data: &Value, providers_data: &Value, now: i64) -> Value {
    let data: &[Value] = models_data.get("data").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]);
    let model_ids: HashSet<String> =
        data.iter().filter_map(|m| m.get("id").and_then(Value::as_str)).filter(|s| !s.is_empty()).map(str::to_string).collect();
    let summaries = collect_live_provider_count_summaries(providers_data, Some(&model_ids), now as f64);
    let mapped: Vec<Value> = data
        .iter()
        .map(|model| {
            let key = model_key(model);
            let summary = summaries.get(&key).copied().unwrap_or_default();
            let count_for_pricing = summary.providers.max(summary.active_providers).max(summary.known_providers);
            let dynamic = calculate_dynamic_pricing_with(pricing, &key, count_for_pricing as f64);
            let mut out = model.as_object().cloned().unwrap_or_default();
            out.insert("providers".into(), Value::from(summary.providers));
            out.insert("active_providers".into(), Value::from(summary.active_providers));
            out.insert("known_providers".into(), Value::from(summary.known_providers));
            out.insert("cooling_down_providers".into(), Value::from(summary.cooling_down_providers));
            out.insert("temporarily_unavailable_providers".into(), Value::from(summary.temporarily_unavailable_providers));
            if let Some(p) = dynamic {
                out.insert("pricing".into(), p);
            }
            Value::Object(out)
        })
        .collect();
    let mut result = models_data.as_object().cloned().unwrap_or_default();
    result.insert("data".into(), Value::Array(mapped));
    Value::Object(result)
}

// ---------------------------------------------------------------------------
// Pricing
// ---------------------------------------------------------------------------

/// `normalizeRouterPricing(entry)`: OpenRouter per-token prices -> per-million with a
/// 0.95 markup.
fn normalize_router_pricing(entry: Option<&Value>) -> Option<Value> {
    let entry = entry.filter(|e| e.is_object() || e.is_array())?;
    let field = |k: &str| -> f64 {
        match entry.get(k) {
            None | Some(Value::Null) => parse_float("0"),
            Some(v) => parse_float(&js_string(v)),
        }
    };
    let (prompt, completion, image, request) = (field("prompt"), field("completion"), field("image"), field("request"));
    const MARKUP: f64 = 0.95;
    if !(prompt > 0.0 || completion > 0.0 || image > 0.0 || request > 0.0) {
        return None;
    }
    let mut out = Map::new();
    out.insert("input".into(), json_num(if prompt.is_finite() && prompt > 0.0 { fixed(prompt * 1e6 * MARKUP, 6) } else { 0.0 }));
    out.insert(
        "output".into(),
        json_num(if completion.is_finite() && completion > 0.0 { fixed(completion * 1e6 * MARKUP, 6) } else { 0.0 }),
    );
    if image.is_finite() && image > 0.0 {
        out.insert("per_image".into(), json_num(fixed(image * MARKUP, 8)));
    }
    if request.is_finite() && request > 0.0 {
        out.insert("per_request".into(), json_num(fixed(request * MARKUP, 8)));
    }
    Some(Value::Object(out))
}

fn is_free_model_id(model_id: &str) -> bool {
    model_id.ends_with(":free") || model_id == "openrouter/free"
}

fn last_segment(s: &str) -> &str {
    s.rsplit('/').next().unwrap_or(s)
}

static DATE_SUFFIX: Lazy<Regex> = Lazy::new(|| Regex::new(r"-[0-9]{4}-[0-9]{2}-[0-9]{2}$").expect("regex"));
static GPT5: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"^gpt-5(?:\.[0-9]+)?(?:-(pro|mini|nano|chat(?:-latest)?|chat|codex(?:-mini|-max)?|codex))?$").expect("regex")
});
static MINI_TRANSCRIBE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)^gpt-4o-mini-transcribe(?:-[0-9]{4}-[0-9]{2}-[0-9]{2})?$").expect("regex"));
static TRANSCRIBE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)^gpt-4o-transcribe(?:-[0-9]{4}-[0-9]{2}-[0-9]{2})?$").expect("regex"));
static MINI_TTS: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)^gpt-4o-mini-tts(?:-[0-9]{4}-[0-9]{2}-[0-9]{2})?$").expect("regex"));
static GPT_AUDIO: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)^gpt-audio(?:-mini)?(?:-[0-9]{4}-[0-9]{2}-[0-9]{2})?$").expect("regex"));
static GPT_AUDIO_PREFIX: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)^(gpt-audio(?:-mini)?)").expect("regex"));

/// `buildPricingCandidates(modelId)`: ids to look the base price up under, most specific
/// first.
pub(crate) fn build_pricing_candidates(model_id: &str) -> Vec<String> {
    let mut candidates: IndexSet<String> = IndexSet::new();
    let mut add = |v: &str| {
        if !v.is_empty() {
            candidates.insert(v.to_string());
        }
    };
    let tail = |s: &str| if s.contains('/') { last_segment(s).to_string() } else { s.to_string() };
    add(model_id);
    let stripped = tail(model_id);
    add(&stripped);
    if let Some(without) = model_id.strip_suffix(":free") {
        add(without);
        add(&tail(without));
    }
    if let Some(without) = model_id.strip_suffix(":exacto") {
        add(without);
        add(&tail(without));
    }
    if model_id.contains("-thinking") {
        for variant in [model_id.replacen("-thinking", "", 1), model_id.replacen("-thinking-", "-", 1), model_id.replacen("-thinking", "-instruct", 1)] {
            add(&variant);
            add(&tail(&variant));
        }
    }
    let bare = stripped.as_str();
    let namespace = if model_id.contains('/') { format!("{}/", model_id.split('/').next().unwrap_or("")) } else { String::new() };
    let without_date = DATE_SUFFIX.replace(bare, "").into_owned();
    add(&without_date);
    if !namespace.is_empty() {
        add(&format!("{namespace}{without_date}"));
    }
    if let Some(caps) = GPT5.captures(&without_date) {
        let variant = caps.get(1).map(|m| m.as_str());
        let canonical = match variant {
            Some(v) => format!("gpt-5-{v}"),
            None => "gpt-5".to_string(),
        };
        add(&canonical);
        if !namespace.is_empty() {
            add(&format!("{namespace}{canonical}"));
        }
        if matches!(variant, None | Some("chat") | Some("chat-latest")) {
            add("gpt-5");
            if !namespace.is_empty() {
                add(&format!("{namespace}gpt-5"));
            }
        }
    }
    if without_date == "omni-moderation-latest" {
        add("omni-moderation-2024-09-26");
    }
    if MINI_TRANSCRIBE.is_match(&without_date) {
        add("gpt-4o-mini-transcribe");
    }
    if TRANSCRIBE.is_match(&without_date) {
        add("gpt-4o-transcribe");
    }
    if MINI_TTS.is_match(&without_date) {
        add("gpt-4o-mini-tts");
    }
    if GPT_AUDIO.is_match(&without_date) {
        if let Some(m) = GPT_AUDIO_PREFIX.captures(&without_date).and_then(|c| c.get(1)) {
            add(&m.as_str().to_lowercase());
        }
    }
    candidates.into_iter().collect()
}

fn build_zero_pricing() -> Value {
    let mut m = Map::new();
    m.insert("input".into(), Value::from(0));
    m.insert("output".into(), Value::from(0));
    m.insert("unit".into(), Value::from("per_million_tokens"));
    Value::Object(m)
}

fn resolve_base_pricing<'a>(model_id: &str, base: &'a Map<String, Value>) -> Option<&'a Value> {
    build_pricing_candidates(model_id).iter().find_map(|c| base.get(c).filter(|v| truthy(Some(v))))
}

fn estimate_multiplier(input: f64, output: f64) -> f64 {
    let blended = (input + output) / 2.0;
    if blended <= 0.0 {
        1.0
    } else if blended < 0.5 {
        1.2
    } else if blended < 1.0 {
        1.5
    } else if blended < 3.0 {
        2.5
    } else if blended < 8.0 {
        6.0
    } else if blended < 20.0 {
        12.0
    } else if blended < 50.0 {
        25.0
    } else {
        30.0
    }
}

/// `calculateDynamicPricing(modelId, providerCount)`: the public price of a model, derived
/// from its base price and how many providers serve it. `None` when unpriced.
///
/// `provider_count` is a JS number (callers may pass fractions or `NaN`, which the
/// discount tiers treat exactly like the TS).
pub fn calculate_dynamic_pricing(model_id: &str, provider_count: f64) -> Option<Value> {
    calculate_dynamic_pricing_with(&DEFAULT_PRICING, model_id, provider_count)
}

pub fn calculate_dynamic_pricing_with(source: &PricingSource, model_id: &str, provider_count: f64) -> Option<Value> {
    let base = source.load_base_pricing();
    let is_free = is_free_model_id(model_id);
    let Some(price) = resolve_base_pricing(model_id, &base) else {
        if is_free || model_id.starts_with("openrouter/") {
            return Some(build_zero_pricing());
        }
        return None;
    };
    if is_free {
        return Some(build_zero_pricing());
    }
    let num_or_zero = |k: &str| -> f64 {
        let v = price.get(k);
        if truthy(v) {
            js_number(v.unwrap_or(&Value::Null))
        } else {
            0.0
        }
    };
    let inp = num_or_zero("input");
    let out = num_or_zero("output");

    // Provider availability factor: more providers = bigger discount.
    let avail_discount = if provider_count <= 1.0 {
        0.0
    } else if provider_count < 5.0 {
        0.05
    } else if provider_count < 10.0 {
        0.10
    } else if provider_count < 20.0 {
        0.15
    } else {
        0.20
    };
    let mult = estimate_multiplier(inp, out);
    let comp_effective = COMP_BASE_RATE * mult;
    let target_blended = comp_effective * (UNDERCUT_FACTOR - avail_discount);

    let mut shown = Map::new();
    if inp > 0.0 && out > 0.0 {
        let ratio = inp / (inp + out);
        shown.insert("input".into(), json_num(round_to(target_blended * 2.0 * ratio, TOKEN_PRICE_DECIMALS)));
        shown.insert("output".into(), json_num(round_to(target_blended * 2.0 * (1.0 - ratio), TOKEN_PRICE_DECIMALS)));
    } else if inp > 0.0 {
        shown.insert("input".into(), json_num(round_to(target_blended, TOKEN_PRICE_DECIMALS)));
        shown.insert("output".into(), Value::from(0));
    } else if out > 0.0 {
        shown.insert("input".into(), Value::from(0));
        shown.insert("output".into(), json_num(round_to(target_blended, TOKEN_PRICE_DECIMALS)));
    }

    // Special pricing (audio, image) scales with availability; floor at 5%.
    let special_discount = (0.10 - avail_discount * 0.5).max(0.05);
    let special = |k: &str| -> Option<f64> {
        let v = price.get(k);
        truthy(v).then(|| js_number(v.unwrap_or(&Value::Null)))
    };
    if let Some(v) = special("audio_input") {
        shown.insert("audio_input".into(), json_num(round_to(v * special_discount, TOKEN_PRICE_DECIMALS)));
    }
    if let Some(v) = special("audio_output") {
        shown.insert("audio_output".into(), json_num(round_to(v * special_discount, TOKEN_PRICE_DECIMALS)));
    }
    for k in ["per_image", "per_request", "per_second", "per_minute", "per_million_characters", "image_input"] {
        if let Some(v) = special(k) {
            shown.insert(k.into(), json_num(round_to(v * 0.20, SPECIAL_PRICE_DECIMALS)));
        }
    }

    if !shown.contains_key("input") && !shown.contains_key("output") {
        let has_specials =
            ["per_image", "per_request", "per_second", "per_minute", "per_million_characters", "image_input"].iter().any(|k| truthy(price.get(*k)));
        if has_specials {
            shown.insert("input".into(), Value::from(0));
            shown.insert("output".into(), Value::from(0));
        } else if inp > 0.0 {
            shown.insert("input".into(), json_num(round_to(target_blended, TOKEN_PRICE_DECIMALS)));
            shown.insert("output".into(), Value::from(0));
        } else if out > 0.0 {
            shown.insert("input".into(), Value::from(0));
            shown.insert("output".into(), json_num(round_to(target_blended, TOKEN_PRICE_DECIMALS)));
        }
    }
    shown.entry("input").or_insert(Value::from(0));
    shown.entry("output").or_insert(Value::from(0));
    shown.insert("unit".into(), Value::from("per_million_tokens"));
    if let Some(Value::Object(video)) = build_video_pricing_metadata(model_id) {
        for (k, v) in video {
            shown.insert(k, v);
        }
    }
    Some(Value::Object(shown))
}

// ---------------------------------------------------------------------------
// Owner guessing
// ---------------------------------------------------------------------------

fn owner_for_prefix(prefix: &str) -> Option<&'static str> {
    Some(match prefix {
        "openai" => "openai",
        "anthropic" => "anthropic",
        "google" | "gemini" | "gemma" => "google",
        "meta-llama" | "meta" => "meta",
        "mistralai" | "mistral" => "mistral.ai",
        "qwen" => "alibaba",
        "deepseek" => "deepseek",
        "x-ai" | "xai" => "xai",
        "cohere" => "cohere",
        "ai21" => "ai21",
        "openrouter" => "openrouter",
        "bytedance" | "bytedance-seed" => "bytedance",
        "baidu" => "baidu",
        "z-ai" => "z.ai",
        "together" => "together",
        "groq" => "groq",
        "azure" | "microsoft" => "microsoft",
        "amazon" | "bedrock" => "amazon",
        "nvidia" => "nvidia",
        "nousresearch" => "nous",
        "perplexity" => "perplexity",
        "minimax" => "minimax",
        "inflection" => "inflection",
        "liquid" => "liquid",
        "stepfun" => "stepfun",
        "tencent" => "tencent",
        "xiaomi" => "xiaomi",
        "writer" => "writer",
        "moonshotai" => "moonshot",
        "aion-labs" => "aion-labs",
        "allenai" => "allenai",
        "arcee-ai" => "arcee",
        "inception" => "inception",
        "prime-intellect" => "prime-intellect",
        "upstage" => "upstage",
        "opengvlab" => "opengvlab",
        "morph" => "morph",
        "essentialai" => "essentialai",
        "ibm-granite" => "ibm",
        "kwaipilot" => "kwaipilot",
        "meituan" => "meituan",
        "relace" => "relace",
        "nex-agi" => "nex-agi",
        "deepcogito" => "deepcogito",
        "switchpoint" => "switchpoint",
        _ => return None,
    })
}

static O_DIGIT: Lazy<Regex> = Lazy::new(|| Regex::new(r"^o[0-9][-_]").expect("regex"));

/// `guessOwnedBy(modelId)`: the model's vendor from its id.
pub(crate) fn guess_owned_by(model_id: &str) -> String {
    let lower = model_id.to_lowercase();
    let prefix = if lower.contains('/') { lower.split('/').next().unwrap_or("") } else { "" };
    if let Some(owner) = owner_for_prefix(prefix) {
        return owner.to_string();
    }
    // Unknown `prefix/` format: use the prefix itself.
    if prefix.chars().count() > 1 {
        return prefix.to_string();
    }
    let l = lower.as_str();
    let sw = |p: &str| l.starts_with(p);
    let has = |p: &str| l.contains(p);
    let owner = if sw("gpt-")
        || sw("gpt4")
        || sw("chatgpt")
        || sw("o1")
        || sw("o3")
        || sw("o4")
        || sw("ft:gpt")
        || sw("ft:davinci")
        || sw("ft:babbage")
        || sw("ft:ada")
        || sw("ft:curie")
        || sw("davinci")
        || sw("babbage")
        || sw("curie")
        || sw("ada")
        || sw("tts-")
        || l == "whisper-1"
        || sw("text-embedding")
        || sw("dall-e")
        || sw("gpt-image")
        || has("omni-moderation")
    {
        "openai"
    } else if sw("grok") {
        "xai"
    } else if sw("deepseek") {
        "deepseek"
    } else if has("gemini") || has("gemma") || sw("imagen") || has("nano-banana") || sw("veo-") || has("learnlm") || l == "aqa" {
        "google"
    } else if has("claude") {
        "anthropic"
    } else if has("llama") {
        "meta"
    } else if has("mistral") || has("ministral") || has("mixtral") || sw("codestral") || sw("pixtral") {
        "mistral.ai"
    } else if has("qwen") {
        "alibaba"
    } else if has("command") {
        "cohere"
    } else if has("sonar") || sw("pplx-") {
        "perplexity"
    } else if has("nemotron") {
        "nvidia"
    } else if sw("jamba") || sw("j2-") {
        "ai21"
    } else if has("hermes") || sw("nous-") {
        "nous"
    } else if O_DIGIT.is_match(l) || sw("sora-") || l == "sora" || sw("computer-use-preview") || sw("deep-research") {
        "openai"
    } else {
        "unknown"
    };
    owner.to_string()
}

// ---------------------------------------------------------------------------
// models.json synchronization
// ---------------------------------------------------------------------------

/// Options of `refreshProviderCountsInModelsFile`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefreshOptions {
    /// Ask the admin key sync to probe models without capabilities (default true).
    pub notify_probes: bool,
    /// Run even when `DISABLE_MODEL_SYNC` is set (the admin key sync's override).
    pub force: bool,
}

impl Default for RefreshOptions {
    fn default() -> Self {
        RefreshOptions { notify_probes: true, force: false }
    }
}

/// What a sync did (for callers and tests).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RefreshOutcome {
    pub skipped: bool,
    pub changes_made: bool,
    pub total_models: usize,
    pub models_needing_probe: Vec<String>,
}

#[derive(Default)]
struct ProviderScan {
    active: HashMap<String, i64>,
    usable: HashMap<String, i64>,
    known: HashMap<String, i64>,
    cooling: HashMap<String, i64>,
    temporarily_unavailable: HashMap<String, i64>,
    catalog: HashMap<String, i64>,
    available: IndexSet<String>,
    constrained: IndexSet<String>,
    constrained_catalog: IndexSet<String>,
    tps_samples: IndexMap<String, Vec<f64>>,
}

fn bump(map: &mut HashMap<String, i64>, key: &str) {
    *map.entry(key.to_string()).or_insert(0) += 1;
}

/// Provider-level constraint entries (`capability_blocked`, `model_removed`,
/// `probe_skip`) that read as availability constraints, as the synthetic model data the
/// TS built for each of them. Computed once per provider.
fn provider_constraint_candidates(provider: &Value) -> Vec<Value> {
    let lists = ["capability_blocked", "model_removed", "probe_skip"];
    lists
        .iter()
        .filter_map(|k| provider.get(*k))
        .filter_map(Value::as_array)
        .flatten()
        .filter_map(|entry| {
            let normalized_entry = match entry {
                Value::String(s) => js_trim(s).to_string(),
                Value::Object(_) | Value::Array(_) => js_json_stringify(entry),
                other => js_trim(&str_or_empty(Some(other))).to_string(),
            };
            if normalized_entry.is_empty() {
                return None;
            }
            let structured_match = (entry.is_object() || entry.is_array())
                && ["reason", "message", "detail", "capability", "modelId"]
                    .iter()
                    .map(|k| js_trim(&str_or_empty(entry.get(*k))).to_string())
                    .any(|s| !s.is_empty() && is_availability_constraint_reason(&s));
            if !(is_availability_constraint_reason(&normalized_entry) || structured_match) {
                return None;
            }
            Some(serde_json::json!({
                "availability": { "capability_blocked": [entry], "reason": normalized_entry },
                "reason": normalized_entry,
            }))
        })
        .collect()
}

fn provider_has_availability_constraint(candidates: &[Value], model_id: &str) -> bool {
    candidates.iter().any(|synthetic| has_availability_constraint(model_id, Some(synthetic)))
}

fn scan_providers(providers: &[Value], now: f64) -> ProviderScan {
    let mut scan = ProviderScan::default();
    for provider in providers {
        let Some(models) = provider_models(provider) else { continue };
        let provider_disabled = truthy(provider.get("disabled"));
        let error_state = ProviderErrorState::new(provider);
        let constraint_candidates = provider_constraint_candidates(provider);
        for (model_id, model_data) in models {
            let md = Some(model_data);
            let model_present = truthy(md);
            let availability_meta = collect_availability_constraint_metadata(md);
            let has_constraint = has_availability_constraint_with(model_id, md, &availability_meta);
            let is_constraint_catalog_present = model_present
                && has_constraint
                && (!provider_disabled
                    || is_true(model_data.get("removed"))
                    || is_true(model_data.get("unavailable"))
                    || is_true(model_data.get("disabled")));
            let provider_constraint = provider_has_availability_constraint(&constraint_candidates, model_id);
            let availability = model_data.get("availability");
            let non_empty_obj = |v: Option<&Value>| matches!(v, Some(Value::Object(m)) if !m.is_empty()) || nonempty_array(v);
            let has_availability_metadata = model_present
                && (truthy(availability)
                    || provider_constraint
                    || nonempty_array(model_data.get("capability_blocked"))
                    || nonempty_array(get_path(availability, &["capability_blocked"]))
                    || nonempty_array(model_data.get("blocked"))
                    || nonempty_array(get_path(availability, &["blocked"]))
                    || non_empty_obj(model_data.get("skips"))
                    || non_empty_obj(get_path(availability, &["skips"])));
            let is_active_catalog_present = model_present
                && !provider_disabled
                && !truthy(model_data.get("disabled"))
                && (!truthy(model_data.get("unavailable")) || has_constraint || has_availability_metadata)
                && (!truthy(model_data.get("removed")) || has_constraint || has_availability_metadata);
            if has_constraint {
                scan.constrained.insert(model_id.clone());
                if is_constraint_catalog_present || provider_constraint {
                    scan.constrained_catalog.insert(model_id.clone());
                }
            } else if is_active_catalog_present {
                scan.available.insert(model_id.clone());
            }
            if is_active_catalog_present || is_constraint_catalog_present {
                bump(&mut scan.catalog, model_id);
            }
            if !should_count_provider_model_with(model_id, md, &availability_meta) {
                continue;
            }
            bump(&mut scan.known, model_id);
            if !provider_disabled {
                bump(&mut scan.active, model_id);
                match classify_active_provider_availability(&error_state, md, now) {
                    ProviderAvailability::Usable => bump(&mut scan.usable, model_id),
                    ProviderAvailability::CoolingDown => bump(&mut scan.cooling, model_id),
                    ProviderAvailability::TemporarilyUnavailable => bump(&mut scan.temporarily_unavailable, model_id),
                }
                if !truthy(model_data.get("disabled"))
                    && !truthy(model_data.get("unavailable"))
                    && !truthy(model_data.get("removed"))
                    && !has_constraint
                {
                    scan.available.insert(model_id.clone());
                }
                // Collect TPS data for throughput calculation (filter outliers).
                if let Some(tps) = extract_token_speed(md).filter(|t| *t > 0.1 && *t < 5000.0) {
                    scan.tps_samples.entry(model_id.clone()).or_default().push(tps);
                }
            } else if has_constraint {
                scan.constrained.insert(model_id.clone());
            }
        }
    }
    scan
}

fn median_throughput(samples: &IndexMap<String, Vec<f64>>) -> HashMap<String, i64> {
    let mut out = HashMap::new();
    for (model_id, samples) in samples {
        if samples.is_empty() {
            continue;
        }
        let mut s = samples.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = s.len();
        let median = if n % 2 == 0 { (s[n / 2 - 1] + s[n / 2]) / 2.0 } else { s[n / 2] };
        out.insert(model_id.clone(), math_round(median) as i64);
    }
    out
}

fn get_i64(map: &HashMap<String, i64>, k: &str) -> i64 {
    map.get(k).copied().unwrap_or(0)
}

/// `model[k] !== n` for an integer count.
fn differs(model: &Map<String, Value>, key: &str, n: i64) -> bool {
    match model.get(key) {
        Some(Value::Number(v)) => v.as_f64() != Some(n as f64),
        _ => true,
    }
}

fn display(v: Option<&Value>) -> String {
    match v {
        None => "undefined".into(),
        Some(v) => js_string(v),
    }
}

/// Result of one models computation (pure; no I/O).
struct SyncComputation {
    models: Vec<Value>,
    changes_made: bool,
    new_models_without_caps: Vec<String>,
    capabilities_cache: CapabilitiesCache,
    pricing_cache: PricingCache,
    logs: Vec<String>,
}

fn compute_sync(
    pricing: &PricingSource,
    models_data: &[Value],
    scan: &ProviderScan,
    throughput: &HashMap<String, i64>,
    capabilities_cache: &CapabilitiesCache,
    pricing_cache: &PricingCache,
    probe_data: &Value,
    now_ms_value: i64,
) -> SyncComputation {
    let mut caps_cache = capabilities_cache.clone();
    let mut pricing_cache = pricing_cache.clone();
    let mut logs: Vec<String> = Vec::new();
    let mut changes_made = false;
    let mut updated: Vec<Map<String, Value>> = Vec::new();

    for model in models_data {
        let mut model = model.as_object().cloned().unwrap_or_default();
        let id = model_key(&Value::Object(model.clone()));
        let usable = get_i64(&scan.usable, &id);
        let active = get_i64(&scan.active, &id);
        let known = get_i64(&scan.known, &id);
        let cooling = get_i64(&scan.cooling, &id);
        let temp = get_i64(&scan.temporarily_unavailable, &id);
        let retain_constrained = active == 0 && scan.constrained.contains(&id);
        let remembered = get_remembered_capabilities(&id, model.get("capabilities"), &caps_cache, probe_data);
        if is_pricing_record(model.get("pricing")) {
            pricing_cache.insert(id.clone(), model["pricing"].clone());
        }
        if !remembered.is_empty() {
            let current = string_caps(model.get("capabilities"));
            if current != remembered {
                model.insert("capabilities".into(), Value::from(remembered.clone()));
                changes_made = true;
            }
            if !are_capabilities_equal(caps_cache.get(&id).map(Vec::as_slice), Some(&remembered)) {
                caps_cache.insert(id.clone(), remembered.clone());
            }
        }

        if active > 0 || retain_constrained {
            if differs(&model, "providers", usable) {
                let old = display(model.get("providers"));
                model.insert("providers".into(), Value::from(usable));
                changes_made = true;
                if retain_constrained {
                    logs.push(format!("Retained {id} with 0 active providers due to availability constraints ({old} -> {usable})"));
                } else {
                    logs.push(format!("Updated provider count for {id}: {old} -> {usable}"));
                }
            }
            for (key, n) in [
                ("active_providers", active),
                ("known_providers", known),
                ("cooling_down_providers", cooling),
                ("temporarily_unavailable_providers", temp),
            ] {
                if differs(&model, key, n) {
                    model.insert(key.into(), Value::from(n));
                    changes_made = true;
                }
            }
            let owned_by = model.get("owned_by");
            if !truthy(owned_by) || owned_by.and_then(Value::as_str) == Some("unknown") {
                let guessed = guess_owned_by(&id);
                if owned_by.and_then(Value::as_str) != Some(guessed.as_str()) {
                    logs.push(format!("Updated owner for {id}: {guessed}"));
                    model.insert("owned_by".into(), Value::from(guessed));
                    changes_made = true;
                }
            }
            if active > 0 {
                let dynamic = calculate_dynamic_pricing_with(pricing, &id, active.max(known) as f64);
                let next = dynamic.or_else(|| pricing_cache.get(&id).filter(|p| p.is_object()).cloned()).unwrap_or_else(build_zero_pricing);
                let current = model.get("pricing").filter(|p| truthy(Some(p))).cloned().unwrap_or(Value::Null);
                if js_json_stringify(&current) != js_json_stringify(&next) {
                    model.insert("pricing".into(), next);
                    changes_made = true;
                }
                if let Some(p) = model.get("pricing") {
                    pricing_cache.insert(id.clone(), p.clone());
                }
                if let Some(real) = throughput.get(&id).copied().filter(|t| *t > 0) {
                    if differs(&model, "throughput", real) {
                        model.insert("throughput".into(), Value::from(real));
                        changes_made = true;
                    }
                }
            } else if retain_constrained {
                logs.push(format!("Retaining {id} with 0 active providers because only availability-constrained providers remain."));
            }
            updated.push(model);
        } else {
            let reason = if known > 0 {
                format!("{known} provider(s) still advertise it, but none are currently active")
            } else {
                "no providers advertise it anymore".to_string()
            };
            logs.push(format!("Removing model {id}: {reason}"));
            changes_made = true;
        }
    }

    let existing: HashSet<String> = models_data.iter().map(model_key).collect();
    let mut new_without_caps: Vec<String> = Vec::new();
    for model_id in &scan.available {
        if existing.contains(model_id) {
            continue;
        }
        let usable = get_i64(&scan.usable, model_id);
        let active = get_i64(&scan.active, model_id);
        let known = get_i64(&scan.known, model_id);
        if active <= 0 {
            continue;
        }
        let mut m = Map::new();
        m.insert("id".into(), Value::from(model_id.clone()));
        m.insert("object".into(), Value::from(MODEL_OBJECT_TYPE));
        m.insert("created".into(), Value::from(now_ms_value));
        m.insert("owned_by".into(), Value::from(guess_owned_by(model_id)));
        m.insert("providers".into(), Value::from(usable));
        m.insert("active_providers".into(), Value::from(active));
        m.insert("known_providers".into(), Value::from(known));
        m.insert("cooling_down_providers".into(), Value::from(get_i64(&scan.cooling, model_id)));
        m.insert("temporarily_unavailable_providers".into(), Value::from(get_i64(&scan.temporarily_unavailable, model_id)));
        m.insert("throughput".into(), Value::from(throughput.get(model_id).copied().filter(|t| *t != 0).unwrap_or(50)));
        let remembered = get_remembered_capabilities(model_id, None, &caps_cache, probe_data);
        if !remembered.is_empty() {
            m.insert("capabilities".into(), Value::from(remembered.clone()));
            if !are_capabilities_equal(caps_cache.get(model_id).map(Vec::as_slice), Some(&remembered)) {
                caps_cache.insert(model_id.clone(), remembered.clone());
            }
        }
        let dynamic = calculate_dynamic_pricing_with(pricing, model_id, active.max(known) as f64);
        let p = dynamic.or_else(|| pricing_cache.get(model_id).filter(|p| p.is_object()).cloned()).unwrap_or_else(build_zero_pricing);
        pricing_cache.insert(model_id.clone(), p.clone());
        m.insert("pricing".into(), p);
        if remembered.is_empty() {
            new_without_caps.push(model_id.clone());
        }
        logs.push(format!(
            "Added new model {model_id} with {usable} usable / {active} active / {known} known provider(s), owned by: {}",
            m["owned_by"].as_str().unwrap_or("")
        ));
        updated.push(m);
        changes_made = true;
    }

    for model_id in &scan.constrained {
        if existing.contains(model_id) || updated.iter().any(|m| model_key(&Value::Object(m.clone())) == *model_id) {
            continue;
        }
        let mut m = Map::new();
        m.insert("id".into(), Value::from(model_id.clone()));
        m.insert("object".into(), Value::from(MODEL_OBJECT_TYPE));
        m.insert("created".into(), Value::from(now_ms_value));
        m.insert("owned_by".into(), Value::from(guess_owned_by(model_id)));
        m.insert("providers".into(), Value::from(0));
        m.insert("active_providers".into(), Value::from(0));
        m.insert("known_providers".into(), Value::from(get_i64(&scan.known, model_id)));
        m.insert("cooling_down_providers".into(), Value::from(get_i64(&scan.cooling, model_id)));
        m.insert("temporarily_unavailable_providers".into(), Value::from(get_i64(&scan.temporarily_unavailable, model_id)));
        m.insert("throughput".into(), Value::from(50));
        let remembered = get_remembered_capabilities(model_id, None, &caps_cache, probe_data);
        if !remembered.is_empty() {
            m.insert("capabilities".into(), Value::from(remembered.clone()));
            if !are_capabilities_equal(caps_cache.get(model_id).map(Vec::as_slice), Some(&remembered)) {
                caps_cache.insert(model_id.clone(), remembered.clone());
            }
        }
        let p = pricing_cache.get(model_id).filter(|p| p.is_object()).cloned().unwrap_or_else(build_zero_pricing);
        pricing_cache.insert(model_id.clone(), p.clone());
        m.insert("pricing".into(), p);
        logs.push(format!("Retained constrained model {model_id} with 0 active providers due to availability constraints."));
        updated.push(m);
        changes_made = true;
    }

    // Normalize key order for consistent JSON output.
    let models = updated
        .into_iter()
        .map(|m| {
            let mut ordered = Map::new();
            for k in KEY_ORDER {
                if let Some(v) = m.get(k) {
                    ordered.insert(k.to_string(), v.clone());
                }
            }
            for (k, v) in m {
                if !ordered.contains_key(&k) {
                    ordered.insert(k, v);
                }
            }
            Value::Object(ordered)
        })
        .collect();

    SyncComputation { models, changes_made, new_models_without_caps: new_without_caps, capabilities_cache: caps_cache, pricing_cache, logs }
}

fn disable_sync_flag() -> bool {
    let v = std::env::var("DISABLE_MODEL_SYNC").unwrap_or_default().trim().to_lowercase();
    ["1", "true", "yes", "on"].contains(&v.as_str())
}

/// `refreshProviderCountsInModelsFile({ notifyProbes })`: synchronizes models.json with
/// providers.json (see the module docs). Never fails; errors are logged.
pub async fn refresh_provider_counts_in_models_file(options: RefreshOptions) {
    let _ = refresh_provider_counts_in_models_file_with(data_manager(), &DEFAULT_PRICING, options).await;
}

/// [`refresh_provider_counts_in_models_file`] against an explicit data manager and
/// pricing source / paths.
pub async fn refresh_provider_counts_in_models_file_with(
    dm: &DataManager,
    pricing: &PricingSource,
    options: RefreshOptions,
) -> RefreshOutcome {
    if !options.force && disable_sync_flag() {
        tracing::info!("Model sync is disabled (set DISABLE_MODEL_SYNC=false or unset it to enable). Skipping models.json update.");
        return RefreshOutcome { skipped: true, ..Default::default() };
    }
    let _guard = REFRESH_LOCK.lock().await;
    tracing::info!("Attempting to synchronize models.json with active providers...");
    match refresh_inner(dm, pricing, options).await {
        Ok(outcome) => outcome,
        Err(err) => {
            tracing::error!("Error synchronizing models.json with providers: {err:#}");
            RefreshOutcome::default()
        }
    }
}

#[derive(Debug)]
struct NoChanges;
impl std::fmt::Display for NoChanges {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("no model changes")
    }
}
impl std::error::Error for NoChanges {}

async fn refresh_inner(dm: &DataManager, pricing: &PricingSource, options: RefreshOptions) -> anyhow::Result<RefreshOutcome> {
    let paths = pricing.paths().clone();
    let providers = dm.load_stored(DataType::Providers).await;
    let Some(providers_list) = providers.as_array() else {
        tracing::error!("Failed to load providers.json for model synchronization.");
        return Ok(RefreshOutcome::default());
    };
    let initial_models = dm.load_stored(DataType::Models).await;
    if !initial_models.get("data").map(Value::is_array).unwrap_or(false) {
        tracing::error!("Failed to load models.json or it has invalid structure for synchronization.");
        return Ok(RefreshOutcome::default());
    }

    let capabilities_cache = Arc::new(load_capabilities_cache(&paths));
    let pricing_cache = Arc::new(load_pricing_cache(&paths));
    let probe = Arc::new(load_probe_tested(&paths));
    let runtime_now = now_ms();
    let scan = Arc::new(scan_providers(providers_list, runtime_now as f64));
    let throughput = Arc::new(median_throughput(&scan.tps_samples));

    let result_slot: Arc<Mutex<Option<SyncComputation>>> = Arc::new(Mutex::new(None));
    let compute = {
        let (scan, throughput, caps, pcache, probe, slot) =
            (scan.clone(), throughput.clone(), capabilities_cache.clone(), pricing_cache.clone(), probe.clone(), result_slot.clone());
        let initial = initial_models.clone();
        move |current: &Value| -> anyhow::Result<Option<Value>> {
            // A primary store that has no models yet (e.g. Redis before the filesystem
            // backfill) must not make the sync rebuild models.json from scratch: fall
            // back to what `load` returned.
            let current_empty = current.get("data").and_then(Value::as_array).map(|d| d.is_empty()).unwrap_or(true);
            let initial_has_data = initial.get("data").and_then(Value::as_array).map(|d| !d.is_empty()).unwrap_or(false);
            let current: &Value = if current_empty && initial_has_data { &initial } else { current };
            let data: &[Value] = current.get("data").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]);
            let computation = compute_sync(pricing, data, &scan, &throughput, &caps, &pcache, &probe.data, now_ms());
            let next = computation.changes_made.then(|| {
                let mut file = current.as_object().cloned().unwrap_or_default();
                file.insert("data".into(), Value::Array(computation.models.clone()));
                Value::Object(file)
            });
            *slot.lock() = Some(computation);
            Ok(next)
        }
    };

    // Compute against the latest models data and commit atomically (Redis WATCH/MULTI
    // or the data manager's per-type lock). Abort the write when nothing changed.
    let update = dm
        .update_with_lock(
            DataType::Models,
            |current: Value| {
                let r = compute(&current).and_then(|next| next.ok_or_else(|| anyhow::Error::new(NoChanges)));
                async move { r }
            },
            3,
        )
        .await;
    let committed = match update {
        Ok(_) => true,
        Err(err) if err.downcast_ref::<NoChanges>().is_some() => false,
        Err(err) => return Err(err),
    };
    let Some(computation) = result_slot.lock().take() else {
        return Ok(RefreshOutcome::default());
    };
    for line in &computation.logs {
        tracing::info!("{line}");
    }
    let total_models = computation.models.len();
    if committed {
        tracing::info!("Successfully synchronized models.json. Total models: {total_models}");
    } else {
        tracing::info!("Models in models.json are already synchronized with active providers. No changes made.");
    }

    // Collect ALL models without capabilities (both new and existing).
    let mut all_without_caps = computation.new_models_without_caps.clone();
    for model in &computation.models {
        let id = model_key(model);
        if !computation.new_models_without_caps.contains(&id) && !nonempty_array(model.get("capabilities")) {
            all_without_caps.push(id);
        }
    }
    // Models that still have no capabilities and no probe history.
    let mut without_probe: Vec<String> = Vec::new();
    for model in &computation.models {
        if nonempty_array(model.get("capabilities")) {
            continue;
        }
        let id = model_key(model);
        if is_probe_entry_empty(probe.data.get(&id)) && is_probe_entry_empty(probe.capability_skips.get(&id)) {
            without_probe.push(id);
        }
    }

    let live: HashSet<String> = computation.models.iter().map(model_key).collect();
    let mut caps_cache = computation.capabilities_cache;
    let mut pricing_cache = computation.pricing_cache;
    cap_cache(&mut caps_cache, &live, *CACHE_MAX_ENTRIES);
    cap_cache(&mut pricing_cache, &live, *CACHE_MAX_ENTRIES);
    if !caps_cache.is_empty() {
        save_capabilities_cache(&paths, &caps_cache);
    }
    if !pricing_cache.is_empty() {
        save_pricing_cache(&paths, &pricing_cache);
    }

    let mut needing_probe: IndexSet<String> = IndexSet::new();
    needing_probe.extend(all_without_caps.iter().cloned());
    needing_probe.extend(without_probe.iter().cloned());
    let needing_probe: Vec<String> = needing_probe.into_iter().collect();
    let disable_notify = !options.notify_probes || std::env::var("DISABLE_MODEL_PROBE_NOTIFY").unwrap_or_default().to_lowercase() == "true";
    if !needing_probe.is_empty() && !disable_notify {
        if !all_without_caps.is_empty() {
            tracing::info!(
                "Models without capabilities: {} ({} new, {} existing).",
                all_without_caps.len(),
                computation.new_models_without_caps.len(),
                all_without_caps.len() - computation.new_models_without_caps.len()
            );
        }
        if !without_probe.is_empty() {
            tracing::info!("Models without probe history: {}.", without_probe.len());
        }
        crate::modules::admin_key_sync::notify_new_models_discovered(&needing_probe);
    }

    Ok(RefreshOutcome { skipped: false, changes_made: committed, total_models, models_needing_probe: needing_probe })
}

#[cfg(test)]
mod tests;
