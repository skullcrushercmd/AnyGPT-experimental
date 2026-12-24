//! Port of `apps/api/modules/tierManager.ts`.
//!
//! Tier definitions (rate limits, token caps, provider score bands, plan metadata).
//! Sources: Redis hash `api:data` field `t` (legacy key `api:tiers_data`), the runtime
//! file at `API_TIERS_FILE` (default `tiers.json` in the cwd) and the bundled
//! `tiers.json` as the last-resort default. `DATA_SOURCE_PREFERENCE=filesystem` flips
//! which source wins. Reloads are throttled by `TIERS_RELOAD_CHECK_MS`.
//!
//! Tier objects stay JSON maps (`TierData = Map<String, Value>`) so unknown fields
//! round-trip like the TS spread did.
//!
//! Fixes:
//! - `saveTiers` calls are serialised: concurrent saves could leave the in-memory cache
//!   holding one version while the file/Redis held another.
//! - The temp file name for the atomic write includes a process-wide counter, so two
//!   saves in the same millisecond can no longer write to the same temp path.
//! - Redis writes (HSET new field + DEL legacy key) go out as one MULTI/EXEC.

use std::cmp::Ordering;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::{Map, Value};

use crate::modules::db;
use crate::support::env;
use crate::support::js::{js_number, now_ms};

/// One tier (`TierData`), a JSON object.
pub type TierData = Map<String, Value>;
/// `TiersFile`: tier id -> tier object.
pub type TiersFile = Map<String, Value>;

const DEFAULT_TIERS_JSON: &str = include_str!("../../../api/tiers.json");
const TIERS_REDIS_HASH_KEY: &str = "api:data";
const TIERS_REDIS_FIELD: &str = "t";
const TIERS_REDIS_LEGACY_KEY: &str = "api:tiers_data";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SourcePreference {
    Redis,
    Filesystem,
}

static TIERS_FILE_PATH: Lazy<PathBuf> = Lazy::new(|| {
    let raw = env::raw("API_TIERS_FILE").filter(|s| !s.is_empty()).unwrap_or_else(|| "tiers.json".to_string());
    std::path::absolute(&raw).unwrap_or_else(|_| PathBuf::from(raw))
});

static TIERS_RELOAD_CHECK_MS: Lazy<i64> = Lazy::new(|| {
    let default = if env::is_test() { "0" } else { "1000" };
    let raw = env::raw("TIERS_RELOAD_CHECK_MS").unwrap_or_else(|| default.to_string());
    let n = crate::support::js::js_number_str(&raw);
    let n = if n.is_nan() || n == 0.0 { 0.0 } else { n };
    n.max(0.0).min(i64::MAX as f64) as i64
});

static SOURCE_PREFERENCE: Lazy<SourcePreference> = Lazy::new(|| {
    if env::raw("DATA_SOURCE_PREFERENCE").as_deref() == Some("filesystem") {
        SourcePreference::Filesystem
    } else {
        SourcePreference::Redis
    }
});

struct TierState {
    cached: TiersFile,
    last_reload_check_at: i64,
    last_known_file_signature: String,
    last_logged_load_failure_signature: String,
}

static STATE: Lazy<Mutex<TierState>> = Lazy::new(|| {
    let mut st = TierState {
        cached: TiersFile::new(),
        last_reload_check_at: 0,
        last_known_file_signature: String::new(),
        last_logged_load_failure_signature: String::new(),
    };
    st.cached = load_initial_tiers_sync(&mut st);
    Mutex::new(st)
});

static SAVE_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// localeCompare (ICU root collation, ASCII)
// ---------------------------------------------------------------------------

/// Order of printable ASCII under `String.prototype.localeCompare` (ICU root),
/// letters case-folded at the primary level. Generated with bun.
const ASCII_COLLATION: &str = " _-,;:!?.'\"()[]{}@*/\\&#%`^+<=>|~$0123456789abcdefghijklmnopqrstuvwxyz";

fn primary_weight(c: char) -> u32 {
    if c.is_ascii() {
        let lc = c.to_ascii_lowercase();
        if let Some(pos) = ASCII_COLLATION.find(lc) {
            return pos as u32 + 1;
        }
        // control characters are ignorable-ish; sort them first
        return 0;
    }
    // Non-ASCII: after ASCII, by lowercase code point (approximation of ICU).
    let lower = c.to_lowercase().next().unwrap_or(c);
    1000 + lower as u32
}

/// `a.localeCompare(b)` for the identifiers used here (tier ids, instance ids, states):
/// ICU root order — punctuation < digits < letters, case-insensitive first, then
/// lowercase before uppercase.
pub fn locale_compare(a: &str, b: &str) -> Ordering {
    let pa = a.chars().map(primary_weight);
    let pb = b.chars().map(primary_weight);
    match pa.cmp(pb) {
        Ordering::Equal => {}
        o => return o,
    }
    let ta = a.chars().map(|c| c.is_uppercase() as u8);
    let tb = b.chars().map(|c| c.is_uppercase() as u8);
    match ta.cmp(tb) {
        Ordering::Equal => a.cmp(b),
        o => o,
    }
}

// ---------------------------------------------------------------------------
// Validation / normalization
// ---------------------------------------------------------------------------

fn int_value(n: f64) -> Value {
    if n.abs() < 9.007_199_254_740_992e15 {
        Value::from(n as i64)
    } else {
        serde_json::Number::from_f64(n).map(Value::Number).unwrap_or(Value::Null)
    }
}

fn read_optional_trimmed_string(value: &Value) -> anyhow::Result<Value> {
    match value {
        Value::Null => Ok(Value::Null),
        Value::String(s) => Ok(Value::String(s.trim().to_string())),
        _ => anyhow::bail!("expected a string or null"),
    }
}

fn read_nullable_non_negative_integer(value: &Value, field: &str) -> anyhow::Result<Value> {
    if value.is_null() {
        return Ok(Value::Null);
    }
    let parsed = js_number(value);
    if !parsed.is_finite() || parsed < 0.0 {
        anyhow::bail!("{field} must be a non-negative integer or null.");
    }
    Ok(int_value(parsed.floor()))
}

fn read_required_nullable_non_negative_integer(source: &Map<String, Value>, field: &str) -> anyhow::Result<Value> {
    match source.get(field) {
        None => anyhow::bail!("{field} is required."),
        Some(v) => read_nullable_non_negative_integer(v, field),
    }
}

fn normalize_string_array(value: &Value, field: &str) -> anyhow::Result<Value> {
    match value {
        Value::Null => Ok(Value::Null),
        Value::Array(items) => {
            let mut seen = std::collections::HashSet::new();
            let mut out = Vec::new();
            for entry in items {
                let Value::String(s) = entry else {
                    anyhow::bail!("{field} must contain only strings.");
                };
                let t = s.trim();
                if t.is_empty() || !seen.insert(t.to_string()) {
                    continue;
                }
                out.push(Value::String(t.to_string()));
            }
            Ok(Value::Array(out))
        }
        _ => anyhow::bail!("{field} must be an array of strings or null."),
    }
}

fn normalize_support(value: &Value) -> anyhow::Result<Value> {
    match value {
        Value::Null => Ok(Value::Null),
        Value::Object(source) => {
            let mut support = Map::new();
            for key in ["channel", "contact", "response_target", "notes", "url"] {
                if let Some(v) = source.get(key) {
                    support.insert(key.to_string(), read_optional_trimmed_string(v)?);
                }
            }
            Ok(Value::Object(support))
        }
        _ => anyhow::bail!("support must be an object or null."),
    }
}

fn normalize_public_metadata(value: &Value) -> anyhow::Result<Value> {
    match value {
        Value::Null => Ok(Value::Null),
        Value::Object(source) => {
            let mut out = Map::new();
            for (key, entry) in source {
                let k = key.trim();
                if k.is_empty() {
                    continue;
                }
                match entry {
                    Value::Null | Value::String(_) | Value::Number(_) | Value::Bool(_) => {
                        out.insert(k.to_string(), entry.clone());
                    }
                    _ => anyhow::bail!("public_metadata.{k} must be a string, number, boolean, or null."),
                }
            }
            Ok(Value::Object(out))
        }
        _ => anyhow::bail!("public_metadata must be an object or null."),
    }
}

fn num_field(tier: &TierData, field: &str) -> Option<f64> {
    match tier.get(field) {
        Some(Value::Number(n)) => n.as_f64(),
        _ => None,
    }
}

fn assert_tier_relationships(tier_id: &str, tier: &TierData) -> anyhow::Result<()> {
    if let (Some(soft), Some(rpd)) = (num_field(tier, "soft_rpd"), num_field(tier, "rpd")) {
        if soft > rpd {
            anyhow::bail!("Tier '{tier_id}' has soft_rpd greater than rpd.");
        }
    }
    if let (Some(min), Some(max)) = (num_field(tier, "min_provider_score"), num_field(tier, "max_provider_score")) {
        if min > max {
            anyhow::bail!("Tier '{tier_id}' has min_provider_score greater than max_provider_score.");
        }
    }
    Ok(())
}

/// `normalizeTierData(value, tierId = 'tier')`
pub fn normalize_tier_data(value: &Value, tier_id: Option<&str>) -> anyhow::Result<TierData> {
    let tier_id = tier_id.unwrap_or("tier");
    let Value::Object(source) = value else {
        anyhow::bail!("Tier '{tier_id}' must be an object.");
    };
    let mut normalized = source.clone();
    for field in ["rps", "rpm", "rpd", "max_tokens", "min_provider_score", "max_provider_score"] {
        let v = read_required_nullable_non_negative_integer(source, field)?;
        normalized.insert(field.to_string(), v);
    }
    if let Some(v) = source.get("display_name") {
        normalized.insert("display_name".into(), read_optional_trimmed_string(v)?);
    }
    if let Some(v) = source.get("description") {
        normalized.insert("description".into(), read_optional_trimmed_string(v)?);
    }
    if let Some(v) = source.get("features") {
        normalized.insert("features".into(), normalize_string_array(v, "features")?);
    }
    if let Some(v) = source.get("support") {
        normalized.insert("support".into(), normalize_support(v)?);
    }
    if let Some(v) = source.get("allowed_models") {
        normalized.insert("allowed_models".into(), normalize_string_array(v, "allowed_models")?);
    }
    if let Some(v) = source.get("blocked_models") {
        normalized.insert("blocked_models".into(), normalize_string_array(v, "blocked_models")?);
    }
    if let Some(v) = source.get("public_metadata") {
        normalized.insert("public_metadata".into(), normalize_public_metadata(v)?);
    }
    if let Some(v) = source.get("soft_rpd") {
        normalized.insert("soft_rpd".into(), read_nullable_non_negative_integer(v, "soft_rpd")?);
    }
    if let Some(v) = source.get("billing_period_request_target") {
        normalized.insert("billing_period_request_target".into(), read_nullable_non_negative_integer(v, "billing_period_request_target")?);
    }
    assert_tier_relationships(tier_id, &normalized)?;
    Ok(normalized)
}

/// `normalizeTiersFile(value)` — validates every tier and sorts ids (localeCompare).
pub fn normalize_tiers_file(value: &Value) -> anyhow::Result<TiersFile> {
    let Value::Object(source) = value else {
        anyhow::bail!("tiers.json must contain an object keyed by tier id.");
    };
    let mut entries: Vec<(String, TierData)> = Vec::with_capacity(source.len());
    for (raw_id, tier) in source {
        let id = raw_id.trim();
        if id.is_empty() {
            anyhow::bail!("tiers.json contains an empty tier id.");
        }
        entries.push((id.to_string(), normalize_tier_data(tier, Some(id))?));
    }
    entries.sort_by(|a, b| locale_compare(&a.0, &b.0));
    let mut out = TiersFile::new();
    for (id, tier) in entries {
        out.insert(id, Value::Object(tier));
    }
    Ok(out)
}

fn default_tiers() -> TiersFile {
    let parsed: Value = serde_json::from_str(DEFAULT_TIERS_JSON).unwrap_or(Value::Object(Map::new()));
    normalize_tiers_file(&parsed).unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Persistence
// ---------------------------------------------------------------------------

fn build_file_signature(meta: Option<&std::fs::Metadata>) -> String {
    let Some(meta) = meta else { return "missing".into() };
    let mtime_ms = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0);
    format!("{}:{}", mtime_ms, meta.len())
}

fn load_initial_tiers_sync(st: &mut TierState) -> TiersFile {
    let path = &*TIERS_FILE_PATH;
    let result = std::fs::read_to_string(path)
        .map_err(anyhow::Error::from)
        .and_then(|raw| serde_json::from_str::<Value>(&raw).map_err(anyhow::Error::from))
        .and_then(|parsed| normalize_tiers_file(&parsed));
    match result {
        Ok(tiers) => {
            st.last_known_file_signature = std::fs::metadata(path).map(|m| build_file_signature(Some(&m))).unwrap_or_default();
            tiers
        }
        Err(err) => {
            tracing::warn!("[TierManager] Falling back to bundled tiers data for {}. {err:#}", path.display());
            default_tiers()
        }
    }
}

async fn write_file_atomic(path: &Path, contents: &str) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        tokio::fs::create_dir_all(dir).await?;
    }
    let tmp = PathBuf::from(format!(
        "{}.tmp-{}-{}-{}",
        path.display(),
        std::process::id(),
        now_ms(),
        TMP_COUNTER.fetch_add(1, AtomicOrdering::Relaxed)
    ));
    tokio::fs::write(&tmp, contents).await?;
    match tokio::fs::rename(&tmp, path).await {
        Ok(()) => Ok(()),
        Err(e) if e.raw_os_error() == Some(libc::EXDEV) => {
            tokio::fs::copy(&tmp, path).await?;
            tokio::fs::remove_file(&tmp).await?;
            Ok(())
        }
        Err(e) => {
            let _ = tokio::fs::remove_file(&tmp).await;
            Err(e)
        }
    }
}

async fn file_signature_async(path: &Path) -> String {
    match tokio::fs::metadata(path).await {
        Ok(m) => build_file_signature(Some(&m)),
        Err(_) => String::new(),
    }
}

async fn read_tiers_from_filesystem() -> Option<TiersFile> {
    read_tiers_from_path(&TIERS_FILE_PATH).await
}

async fn read_tiers_from_path(path: &Path) -> Option<TiersFile> {
    let raw = match tokio::fs::read_to_string(path).await {
        Ok(raw) => Ok(raw),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => Err(anyhow::Error::from(e)),
    };
    let result = raw
        .and_then(|raw| serde_json::from_str::<Value>(&raw).map_err(anyhow::Error::from))
        .and_then(|parsed| normalize_tiers_file(&parsed));
    match result {
        Ok(tiers) => {
            let sig = file_signature_async(path).await;
            let mut st = STATE.lock();
            st.last_known_file_signature = sig;
            st.last_logged_load_failure_signature.clear();
            Some(tiers)
        }
        Err(err) => {
            let sig = match tokio::fs::metadata(path).await {
                Ok(m) => build_file_signature(Some(&m)),
                Err(_) => "unknown".to_string(),
            };
            let mut st = STATE.lock();
            if sig != st.last_logged_load_failure_signature {
                tracing::warn!("[TierManager] Failed to load {}; continuing with cached tiers. {err:#}", path.display());
                st.last_logged_load_failure_signature = sig;
            }
            None
        }
    }
}

async fn read_tiers_from_redis() -> Option<TiersFile> {
    let client = db::redis_ready()?;
    let result: anyhow::Result<Option<TiersFile>> = async {
        let mut raw = client.hget(TIERS_REDIS_HASH_KEY, TIERS_REDIS_FIELD).await?.filter(|s| !s.is_empty());
        if raw.is_none() {
            raw = client.get(TIERS_REDIS_LEGACY_KEY).await?.filter(|s| !s.is_empty());
        }
        let Some(raw) = raw else { return Ok(None) };
        let parsed: Value = serde_json::from_str(&raw)?;
        Ok(Some(normalize_tiers_file(&parsed)?))
    }
    .await;
    match result {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!("[TierManager] Failed reading tiers from Redis; falling back to filesystem cache. {err:#}");
            None
        }
    }
}

fn pretty_json(tiers: &TiersFile) -> String {
    format!("{}\n", serde_json::to_string_pretty(tiers).unwrap_or_else(|_| "{}".into()))
}

async fn save_tiers_to_filesystem(tiers: &TiersFile) -> bool {
    save_tiers_to_path(&TIERS_FILE_PATH, tiers).await
}

async fn save_tiers_to_path(path: &Path, tiers: &TiersFile) -> bool {
    match write_file_atomic(path, &pretty_json(tiers)).await {
        Ok(()) => {
            let sig = file_signature_async(path).await;
            let mut st = STATE.lock();
            st.last_known_file_signature = sig;
            st.last_logged_load_failure_signature.clear();
            true
        }
        Err(err) => {
            tracing::error!("[TierManager] Failed saving {}. {err}", path.display());
            false
        }
    }
}

async fn save_tiers_to_redis(tiers: &TiersFile) -> bool {
    let Some(client) = db::redis_ready() else { return false };
    let raw = serde_json::to_string(tiers).unwrap_or_else(|_| "{}".into());
    match client.multi().hset(TIERS_REDIS_HASH_KEY, TIERS_REDIS_FIELD, &raw).del(&[TIERS_REDIS_LEGACY_KEY]).exec().await {
        Ok(()) => true,
        Err(err) => {
            tracing::error!("[TierManager] Failed saving tiers to Redis. {err:#}");
            false
        }
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// `getTiersFilePath()`
pub fn get_tiers_file_path() -> String {
    TIERS_FILE_PATH.display().to_string()
}

/// `getCachedTiers()` — a copy of the last loaded tiers (no I/O).
pub fn get_cached_tiers() -> TiersFile {
    STATE.lock().cached.clone()
}

/// `loadTiers({ force })` — reloads from the preferred source at most once per
/// `TIERS_RELOAD_CHECK_MS` (unless `force`), keeping the last good copy on failure.
pub async fn load_tiers(force: bool) -> TiersFile {
    let now = now_ms();
    {
        let mut st = STATE.lock();
        if !force && *TIERS_RELOAD_CHECK_MS > 0 && now - st.last_reload_check_at < *TIERS_RELOAD_CHECK_MS {
            return st.cached.clone();
        }
        st.last_reload_check_at = now;
    }

    let mut loaded: Option<TiersFile>;
    let mut loaded_source: Option<&str> = None;
    match *SOURCE_PREFERENCE {
        SourcePreference::Redis => {
            loaded = read_tiers_from_redis().await;
            if loaded.is_some() {
                loaded_source = Some("redis");
            } else {
                loaded = read_tiers_from_filesystem().await;
                if let Some(tiers) = &loaded {
                    loaded_source = Some("filesystem");
                    if db::redis_ready().is_some() {
                        let copy = tiers.clone();
                        spawn_detached(async move {
                            save_tiers_to_redis(&copy).await;
                        });
                    }
                }
            }
        }
        SourcePreference::Filesystem => {
            loaded = read_tiers_from_filesystem().await;
            if loaded.is_some() {
                loaded_source = Some("filesystem");
            } else {
                loaded = read_tiers_from_redis().await;
                if let Some(tiers) = &loaded {
                    loaded_source = Some("redis");
                    let copy = tiers.clone();
                    spawn_detached(async move {
                        save_tiers_to_filesystem(&copy).await;
                    });
                }
            }
        }
    }

    let mut st = STATE.lock();
    if let Some(tiers) = loaded {
        st.cached = tiers;
        return st.cached.clone();
    }
    if force {
        tracing::warn!(
            "[TierManager] Unable to reload tiers from {}; using last known good cached tiers.",
            loaded_source.unwrap_or("configured sources")
        );
    }
    st.cached.clone()
}

fn spawn_detached<F: std::future::Future<Output = ()> + Send + 'static>(fut: F) {
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(fut);
    }
}

/// `saveTiers(nextTiers)` — validates, writes Redis + file, updates the cache.
/// Errors with "Failed to persist tiers to both Redis and filesystem." when both fail.
pub async fn save_tiers(next_tiers: &TiersFile) -> anyhow::Result<TiersFile> {
    let normalized = normalize_tiers_file(&Value::Object(next_tiers.clone()))?;
    let _guard = SAVE_LOCK.lock().await;
    let (redis_saved, file_saved) = tokio::join!(save_tiers_to_redis(&normalized), save_tiers_to_filesystem(&normalized));
    if !redis_saved && !file_saved {
        anyhow::bail!("Failed to persist tiers to both Redis and filesystem.");
    }
    let mut st = STATE.lock();
    st.cached = normalized;
    st.last_reload_check_at = now_ms();
    st.last_logged_load_failure_signature.clear();
    Ok(st.cached.clone())
}

/// `syncTiersBetweenRedisAndFilesystem()` — merges both sources (preferred source wins
/// per tier id, bundled defaults fill in when the other source is empty) and saves.
pub async fn sync_tiers_between_redis_and_filesystem() -> anyhow::Result<TiersFile> {
    let (filesystem_tiers, redis_tiers) = tokio::join!(read_tiers_from_filesystem(), read_tiers_from_redis());
    let fallback_default = default_tiers();
    let (base, overlay) = match *SOURCE_PREFERENCE {
        SourcePreference::Redis => (filesystem_tiers.unwrap_or(fallback_default), redis_tiers.unwrap_or_default()),
        SourcePreference::Filesystem => (redis_tiers.unwrap_or(fallback_default), filesystem_tiers.unwrap_or_default()),
    };
    let mut merged = base;
    for (k, v) in overlay {
        merged.insert(k, v);
    }
    save_tiers(&merged).await
}

/// `mergeTierPatch(currentTier, patchValue, tierId)` — shallow merge; `support` is
/// merged one level deep when the patch gives an object.
pub fn merge_tier_patch(current_tier: &TierData, patch_value: &Value, tier_id: &str) -> anyhow::Result<TierData> {
    let Value::Object(patch) = patch_value else {
        anyhow::bail!("Tier patch for '{tier_id}' must be an object.");
    };
    let merged_support = match patch.get("support") {
        Some(Value::Object(patch_support)) => {
            let mut base = match current_tier.get("support") {
                Some(Value::Object(m)) => m.clone(),
                _ => Map::new(),
            };
            for (k, v) in patch_support {
                base.insert(k.clone(), v.clone());
            }
            Some(Value::Object(base))
        }
        Some(other) => Some(other.clone()),
        None => None,
    };
    let mut merged = current_tier.clone();
    for (k, v) in patch {
        merged.insert(k.clone(), v.clone());
    }
    if let Some(s) = merged_support {
        merged.insert("support".into(), s);
    }
    normalize_tier_data(&Value::Object(merged), Some(tier_id))
}

/// `getTier(tierId)`
pub async fn get_tier(tier_id: &str) -> Option<TierData> {
    let tiers = load_tiers(false).await;
    match tiers.get(tier_id) {
        Some(Value::Object(t)) => Some(t.clone()),
        _ => None,
    }
}

/// `getFallbackUserTierId(tiers = cachedTiers)`
pub fn get_fallback_user_tier_id(tiers: Option<&TiersFile>) -> Option<String> {
    let owned;
    let tiers = match tiers {
        Some(t) => t,
        None => {
            owned = get_cached_tiers();
            &owned
        }
    };
    if crate::support::js::truthy(tiers.get("free")) {
        return Some("free".into());
    }
    tiers.keys().next().cloned()
}

/// `getDefaultAdminTierId(tiers = cachedTiers)`
pub fn get_default_admin_tier_id(tiers: Option<&TiersFile>) -> Option<String> {
    let owned;
    let tiers = match tiers {
        Some(t) => t,
        None => {
            owned = get_cached_tiers();
            &owned
        }
    };
    if crate::support::js::truthy(tiers.get("enterprise")) {
        return Some("enterprise".into());
    }
    get_fallback_user_tier_id(Some(tiers))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn locale_compare_matches_icu() {
        // Expected order from bun: ['a','a_1','a-1','a1','A1','b','B','free','Free','free_plus','tier_2','tier-2','tier10','tier2','tier9']
        let mut v = vec!["a_1", "a1", "a-1", "A1", "a", "B", "b", "free", "free_plus", "Free", "tier-2", "tier_2", "tier2", "tier10", "tier9"];
        v.sort_by(|a, b| locale_compare(a, b));
        assert_eq!(v, vec!["a", "a_1", "a-1", "a1", "A1", "b", "B", "free", "Free", "free_plus", "tier_2", "tier-2", "tier10", "tier2", "tier9"]);
    }

    #[test]
    fn bundled_default_parses() {
        let t = default_tiers();
        assert!(t.contains_key("free"));
        assert!(t.contains_key("enterprise"));
        assert_eq!(get_default_admin_tier_id(Some(&t)).as_deref(), Some("enterprise"));
        assert_eq!(get_fallback_user_tier_id(Some(&t)).as_deref(), Some("free"));
        let empty = TiersFile::new();
        assert_eq!(get_fallback_user_tier_id(Some(&empty)), None);
    }

    #[test]
    fn normalize_tier_matches_ts() {
        let input = json!({
            "x": 1,
            "rps": "5.7", "rpm": 10, "rpd": null, "max_tokens": true, "min_provider_score": 0, "max_provider_score": [7],
            "display_name": "  Pro  ",
            "features": [" a ", "a", "", "b"],
            "support": {"url": " u ", "channel": "c", "extra": 1},
            "public_metadata": {" k ": 1, "": 2, "b": null},
            "soft_rpd": 3.9
        });
        let out = normalize_tier_data(&input, Some("t")).unwrap();
        assert_eq!(
            serde_json::to_string(&out).unwrap(),
            r#"{"x":1,"rps":5,"rpm":10,"rpd":null,"max_tokens":1,"min_provider_score":0,"max_provider_score":7,"display_name":"Pro","features":["a","b"],"support":{"channel":"c","url":"u"},"public_metadata":{"k":1,"b":null},"soft_rpd":3}"#
        );
    }

    #[test]
    fn normalize_errors_match_ts() {
        let base = json!({"rps": 1, "rpm": 1, "rpd": 1, "max_tokens": null, "min_provider_score": null, "max_provider_score": null});
        let err = |v: Value| normalize_tier_data(&v, Some("t")).unwrap_err().to_string();
        let mut m = base.clone();
        m.as_object_mut().unwrap().remove("rpm");
        assert_eq!(err(m), "rpm is required.");
        let mut m = base.clone();
        m["rps"] = json!(-1);
        assert_eq!(err(m), "rps must be a non-negative integer or null.");
        let mut m = base.clone();
        m["rps"] = json!("abc");
        assert_eq!(err(m), "rps must be a non-negative integer or null.");
        let mut m = base.clone();
        m["features"] = json!("x");
        assert_eq!(err(m), "features must be an array of strings or null.");
        let mut m = base.clone();
        m["features"] = json!([1]);
        assert_eq!(err(m), "features must contain only strings.");
        let mut m = base.clone();
        m["support"] = json!([]);
        assert_eq!(err(m), "support must be an object or null.");
        let mut m = base.clone();
        m["display_name"] = json!(5);
        assert_eq!(err(m), "expected a string or null");
        let mut m = base.clone();
        m["public_metadata"] = json!({"a": {}});
        assert_eq!(err(m), "public_metadata.a must be a string, number, boolean, or null.");
        let mut m = base.clone();
        m["soft_rpd"] = json!(2);
        assert_eq!(err(m), "Tier 't' has soft_rpd greater than rpd.");
        let mut m = base.clone();
        m["min_provider_score"] = json!(5);
        m["max_provider_score"] = json!(4);
        assert_eq!(err(m), "Tier 't' has min_provider_score greater than max_provider_score.");
        assert_eq!(normalize_tier_data(&json!([]), None).unwrap_err().to_string(), "Tier 'tier' must be an object.");
        assert_eq!(normalize_tiers_file(&json!([])).unwrap_err().to_string(), "tiers.json must contain an object keyed by tier id.");
        assert_eq!(normalize_tiers_file(&json!({" ": base})).unwrap_err().to_string(), "tiers.json contains an empty tier id.");
    }

    #[test]
    fn tiers_file_sorted_and_trimmed() {
        let t = json!({"rps":1,"rpm":1,"rpd":1,"max_tokens":null,"min_provider_score":null,"max_provider_score":null});
        let out = normalize_tiers_file(&json!({"pro": t, " free ": t, "Enterprise": t, "a_b": t, "a1": t})).unwrap();
        assert_eq!(out.keys().cloned().collect::<Vec<_>>(), vec!["a_b", "a1", "Enterprise", "free", "pro"]);
    }

    #[tokio::test]
    async fn filesystem_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("tiers.json");
        assert!(read_tiers_from_path(&path).await.is_none());
        let tiers = default_tiers();
        assert!(save_tiers_to_path(&path, &tiers).await);
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(raw.ends_with("}\n"));
        assert!(raw.contains("\n  \"enterprise\": {\n    \"rps\": 10000,"));
        assert_eq!(read_tiers_from_path(&path).await.unwrap(), tiers);
        // no temp files left behind
        assert_eq!(std::fs::read_dir(path.parent().unwrap()).unwrap().count(), 1);
        // invalid content -> None (cached tiers kept by the caller)
        std::fs::write(&path, "{\"bad\": {}}").unwrap();
        assert!(read_tiers_from_path(&path).await.is_none());
        std::fs::write(&path, "not json").unwrap();
        assert!(read_tiers_from_path(&path).await.is_none());
    }

    #[tokio::test]
    async fn load_and_save_without_redis() {
        if db::redis().is_some() {
            return;
        }
        // Without Redis and without a tiers file in the cwd the bundled defaults are used.
        let tiers = load_tiers(true).await;
        assert!(tiers.contains_key("free"));
        assert!(get_tier("free").await.is_some());
        assert!(get_tier("does-not-exist").await.is_none());
        assert!(!get_tiers_file_path().is_empty());
    }

    #[test]
    fn merge_patch() {
        let current = normalize_tier_data(
            &json!({"rps":1,"rpm":1,"rpd":10,"max_tokens":null,"min_provider_score":null,"max_provider_score":null,"support":{"channel":"a","url":"b"}}),
            None,
        )
        .unwrap();
        let merged = merge_tier_patch(&current, &json!({"rps": 3, "support": {"url": " c "}}), "t").unwrap();
        assert_eq!(merged["rps"], json!(3));
        assert_eq!(merged["support"], json!({"channel":"a","url":"c"}));
        let merged = merge_tier_patch(&current, &json!({"support": null}), "t").unwrap();
        assert_eq!(merged["support"], Value::Null);
        assert_eq!(merge_tier_patch(&current, &json!(1), "t").unwrap_err().to_string(), "Tier patch for 't' must be an object.");
        assert!(merge_tier_patch(&current, &json!({"support": 5}), "t").is_err());
    }
}
