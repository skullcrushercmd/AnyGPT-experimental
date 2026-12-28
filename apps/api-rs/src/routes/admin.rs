//! Port of `apps/api/routes/admin.ts`.
//!
//! The admin router, mounted at `/api/admin` and `/admin` behind the server's
//! `generalAuthMiddleware` (which only attaches the auth context of a valid key):
//!
//! - `GET|PUT /tiers`, `GET|PUT|PATCH|DELETE /tiers/:tierId` — tier CRUD (with key
//!   usage summaries, replacement-tier migration on delete);
//! - `POST /providers` — add / update a provider (models fetched from its `/models`);
//! - `POST /users/generate-key` — new API key for a user;
//! - `POST /keys` — the **open** provider-key ingest endpoint (no admin role needed):
//!   per-IP limits (`ADMIN_KEYS_RATE_LIMIT_RPS|RPM|RPD`, default 5 / 60 / 1000), body cap
//!   (`ADMIN_KEYS_MAX_BODY_BYTES`, default 4096, min 256), JSON only, strict schema,
//!   optional provider allowlist (`ADMIN_KEYS_ALLOWED_PROVIDERS`). Accepted keys are
//!   appended to `<ANYGPT_LOG_DIR or ./logs>/admin-keys.jsonl` (rotated past
//!   `ADMIN_KEYS_LOG_MAX_BYTES`, legacy `admin-keys.json` migrated) and the admin key
//!   sync is notified. Keys are never written to the error log or the console;
//! - `GET /keys` — the logged keys (last `ADMIN_KEYS_LOG_MAX_ENTRIES`);
//! - `GET /api-keys`, `POST /api-keys/{revoke,reset-usage,settle-billing,mark-paid,
//!   update,rotate}` — API key management;
//! - `GET /metrics/{summary,fleet,queues,providers,models}`;
//! - `POST /models/refresh-provider-counts`.
//!
//! Every route but `POST /keys` runs `adminOnlyMiddleware`: 403 unless the auth context
//! says `userRole === 'admin'`, then per-key admin route limits
//! (`ADMIN_ROUTE_RATE_LIMIT_RPS|RPM|RPD`, default 10 / 300 / 5000) with `Retry-After`.
//!
//! Fixes:
//! - Security: the client IP used by the open `/keys` limiter (and the admin route
//!   limiter's fallback key) comes from `middleware_factory::extract_client_ip`, which
//!   honours `X-Forwarded-For` / `X-Real-IP` only from a trusted proxy peer. The TS
//!   trusted `X-Forwarded-For` from anyone, so a client could rotate the header to get
//!   a fresh rate-limit bucket on every request of the unauthenticated endpoint (and
//!   write any `sourceIp` into the key log).
//! - Security: `/keys` also checks the size of the raw body it read against the cap
//!   (the TS only checked `Content-Length` and the re-serialized JSON, so a chunked
//!   body without `Content-Length` was parsed whatever its size).
//! - Security: `admin-keys.jsonl` (raw provider keys) is created with mode 0600 on Unix,
//!   and appends / rotation / migration are serialized by a lock (concurrent TS appends
//!   could interleave with a rotation).
//! - The PBKDF2 key identifier (`apiKeyHash`, 100 000 iterations) runs on the blocking
//!   pool and is cached (bounded, keyed by SHA-256 of the key, never the raw key); the
//!   TS ran it synchronously per key on the event loop, so listing many keys stalled
//!   the whole server.
//! - `/api-keys/*` answer 400 `Invalid JSON payload.` for a body that is not JSON (the
//!   TS let the parse error fall into the 500 handler).
//! - `/api-keys/rotate` reports the key it actually created (the TS searched the new
//!   key list for any new key of the same user, which could pick a key created
//!   concurrently); with the selected key gone it still answers 409.
//! - Security: revoking or rotating a key really retires it. The data manager's key
//!   preservation (on unless `KEYS_ALLOW_DESTRUCTIVE_SYNC=1`) restores every key that
//!   disappears from the keys file, so the TS `delete` was undone on save: a "revoked"
//!   key (or the old key of a rotation) stayed valid. With preservation on, the record
//!   is now kept as a tombstone (`disabled: true`, `revokedAt`), which authentication
//!   refuses and which the selectors, listings, tier usage and metrics treat as gone;
//!   with destructive sync allowed the record is deleted as before.
//! - Key records that are not objects are skipped by the listings and summaries (the
//!   TS threw a TypeError and answered 500).
//!
//! `uptimeSeconds` counts from router construction (process startup), standing in for
//! `process.uptime()`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

use crate::modules::admin_key_sync::notify_admin_key_received;
use crate::modules::data_manager::{data_manager, DataType};
use crate::modules::error_logger::{log_anyhow_error, log_error};
use crate::modules::fleet_coordinator::get_fleet_instances;
use crate::modules::key_usage::derive_key_usage_snapshot;
use crate::modules::middleware_factory::{extract_client_ip, read_tier_rate_limits_from_env};
use crate::modules::model_updater::refresh_provider_counts_in_models_file;
use crate::modules::plan_access::build_public_plan_payload;
use crate::modules::rate_limit::{enforce_in_memory_rate_limit, RateLimitWindow, RequestTimestampStore, TierRateLimits};
use crate::modules::redaction::redact_token;
use crate::modules::request_queue::json_num;
use crate::modules::tier_manager::{
    get_fallback_user_tier_id, get_tiers_file_path, load_tiers, merge_tier_patch, normalize_tier_data, normalize_tiers_file, save_tiers, TiersFile,
};
use crate::modules::user_data::{
    generate_api_key_value, generate_user_api_key, is_js_whitespace, js_parse_int, js_trim, reset_user_usage_accounting, settle_user_billing_period, UserData,
};
use crate::modules::validators::{
    format_ajv_errors, validate_admin_api_key_rotate_payload, validate_admin_api_key_selector, validate_admin_api_key_update_payload,
    validate_admin_generate_key_payload, validate_admin_key_ingest_payload, validate_admin_provider_payload, ValidationError,
};
use crate::providers::handler::get_provider_stats_queue_snapshots;
use crate::server::add_provider::{add_or_update_provider, AddProviderPayload};
use crate::support::compat::{handler, Handler, HandlerResult, Request, Response, Router};
use crate::support::env;
use crate::support::js::{js_number_str, js_number_to_string, js_round, js_string, now_iso, truthy};

// ---------------------------------------------------------------------------
// Configuration (read once, like the TS module constants)
// ---------------------------------------------------------------------------

static PROCESS_START: Lazy<Instant> = Lazy::new(Instant::now);

static LOG_DIRECTORY: Lazy<PathBuf> = Lazy::new(|| {
    let configured = env::raw("ANYGPT_LOG_DIR").map(|s| s.trim().to_string()).unwrap_or_default();
    let raw = if configured.is_empty() { PathBuf::from("logs") } else { PathBuf::from(configured) };
    if raw.is_absolute() {
        raw
    } else {
        std::env::current_dir().map(|d| d.join(&raw)).unwrap_or(raw)
    }
});

fn admin_keys_log_path() -> PathBuf {
    LOG_DIRECTORY.join("admin-keys.jsonl")
}

fn legacy_admin_keys_log_path() -> PathBuf {
    LOG_DIRECTORY.join("admin-keys.json")
}

/// `parseInt(process.env[name] || fallback, 10)` when finite.
fn env_parse_int(name: &str, fallback: &str) -> Option<f64> {
    let raw = env::raw(name).filter(|s| !s.is_empty()).unwrap_or_else(|| fallback.to_string());
    let v = js_parse_int(&raw);
    v.is_finite().then_some(v)
}

static ADMIN_KEYS_LOG_MAX_ENTRIES: Lazy<usize> =
    Lazy::new(|| env_parse_int("ADMIN_KEYS_LOG_MAX_ENTRIES", "1000").map(|v| v.max(1.0) as usize).unwrap_or(1000));
static ADMIN_KEYS_LOG_MAX_BYTES: Lazy<u64> =
    Lazy::new(|| env_parse_int("ADMIN_KEYS_LOG_MAX_BYTES", "5242880").map(|v| v.max(1024.0) as u64).unwrap_or(5_242_880));

static ADMIN_KEYS_RATE_LIMITS: Lazy<TierRateLimits> = Lazy::new(|| TierRateLimits {
    rps: env_parse_int("ADMIN_KEYS_RATE_LIMIT_RPS", "5").map(|v| v.max(0.0)).unwrap_or(5.0),
    rpm: env_parse_int("ADMIN_KEYS_RATE_LIMIT_RPM", "60").map(|v| v.max(0.0)).unwrap_or(60.0),
    rpd: env_parse_int("ADMIN_KEYS_RATE_LIMIT_RPD", "1000").map(|v| v.max(0.0)).unwrap_or(1000.0),
});

static ADMIN_KEYS_MAX_BODY_BYTES: Lazy<usize> =
    Lazy::new(|| env_parse_int("ADMIN_KEYS_MAX_BODY_BYTES", "4096").map(|v| v.max(256.0) as usize).unwrap_or(4096));

static ADMIN_KEYS_ALLOWED_PROVIDERS: Lazy<Option<HashSet<String>>> = Lazy::new(|| {
    let raw = env::raw("ADMIN_KEYS_ALLOWED_PROVIDERS").filter(|s| !s.is_empty())?;
    let set: HashSet<String> = raw.split(',').map(|p| js_trim(p).to_lowercase()).filter(|p| !p.is_empty()).collect();
    (!set.is_empty()).then_some(set)
});

static ADMIN_KEY_INGEST_STORE: Lazy<RequestTimestampStore> = Lazy::new(RequestTimestampStore::new);
static ADMIN_PROTECTED_ROUTE_STORE: Lazy<RequestTimestampStore> = Lazy::new(RequestTimestampStore::new);
static ADMIN_PROTECTED_ROUTE_RATE_LIMITS: Lazy<TierRateLimits> =
    Lazy::new(|| read_tier_rate_limits_from_env("ADMIN_ROUTE_RATE_LIMIT", TierRateLimits { rps: 10.0, rpm: 300.0, rpd: 5000.0 }));

static ADMIN_METRICS_MAX_ERROR_LINES: Lazy<u64> =
    Lazy::new(|| env_parse_int("ADMIN_METRICS_MAX_ERROR_LINES", "200000").map(|v| v.max(1.0) as u64).unwrap_or(200_000));

/// Serializes appends / rotation / migration of `admin-keys.jsonl`.
static ADMIN_KEYS_LOG_LOCK: Lazy<tokio::sync::Mutex<()>> = Lazy::new(|| tokio::sync::Mutex::new(()));

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn bad_request(res: &Response, message: &str) {
    if !res.completed() {
        res.status(400).json(json!({"error": "Bad Request", "message": message, "timestamp": now_iso()}));
    }
}

fn not_found(res: &Response, message: &str) {
    if !res.completed() {
        res.status(404).json(json!({"error": "Not Found", "message": message, "timestamp": now_iso()}));
    }
}

fn internal_error(res: &Response, reference: &str) {
    if !res.completed() {
        res.status(500).json(json!({"error": "Internal Server Error", "reference": reference, "timestamp": now_iso()}));
    }
}

fn validation_failed(res: &Response, message: &str, errors: &[ValidationError]) {
    if !res.completed() {
        res.status(400).json(json!({
            "error": "Bad Request",
            "message": message,
            "details": format_ajv_errors(Some(errors)),
            "timestamp": now_iso(),
        }));
    }
}

/// `error?.message || fallback`
fn message_or(e: &anyhow::Error, fallback: &str) -> String {
    let m = e.to_string();
    if m.is_empty() {
        fallback.to_string()
    } else {
        m
    }
}

/// Copy `src[key]` into `out` when present (JSON.stringify drops `undefined`).
fn copy_field(out: &mut Map<String, Value>, name: &str, src: &Map<String, Value>, key: &str) {
    if let Some(v) = src.get(key) {
        out.insert(name.to_string(), v.clone());
    }
}

/// `String(value)` as an object key (`"undefined"` when absent).
fn js_key(v: Option<&Value>) -> String {
    match v {
        None => "undefined".into(),
        Some(v) => js_string(v),
    }
}

fn user_str<'a>(user: &'a Value, key: &str) -> Option<&'a str> {
    user.get(key).and_then(Value::as_str)
}

/// A key record retired by revoke / rotate (see the module docs).
fn is_revoked(user: &Value) -> bool {
    user.get("revokedAt").is_some_and(Value::is_string) && user.get("disabled") == Some(&Value::Bool(true))
}

/// Live (object, not revoked) key records.
fn live_records(keys: &Value) -> Vec<(&String, &Value)> {
    keys.as_object().map(|m| m.iter().filter(|(_, u)| u.is_object() && !is_revoked(u)).collect()).unwrap_or_default()
}

fn object_values(v: &Value) -> Vec<&Value> {
    live_records(v).into_iter().map(|(_, u)| u).collect()
}

/// Retire `api_key` in `keys`: delete it when destructive key sync is allowed, else
/// keep a disabled tombstone (the data manager would restore a deleted key).
fn retire_key(keys: &mut Map<String, Value>, api_key: &str, revoked_at: &str) {
    if data_manager().config().allow_destructive_key_sync {
        keys.shift_remove(api_key);
        return;
    }
    if let Some(Value::Object(record)) = keys.get_mut(api_key) {
        record.insert("disabled".into(), Value::Bool(true));
        record.insert("revokedAt".into(), Value::from(revoked_at));
    } else {
        keys.shift_remove(api_key);
    }
}

/// `normalizeTierId(tiers, tier)`: trimmed id of an existing tier.
fn normalize_tier_id(tiers: &TiersFile, tier: Option<&str>) -> Option<String> {
    let normalized = js_trim(tier?);
    if normalized.is_empty() {
        return None;
    }
    truthy(tiers.get(normalized)).then(|| normalized.to_string())
}

// ---------------------------------------------------------------------------
// Key summaries
// ---------------------------------------------------------------------------

const API_KEY_ID_SALT: &[u8] = b"admin-api-key-summary";
const API_KEY_ID_ITERATIONS: u32 = 100_000;
const API_KEY_ID_CACHE_MAX: usize = 10_000;

static API_KEY_ID_CACHE: Lazy<Mutex<HashMap<[u8; 32], String>>> = Lazy::new(|| Mutex::new(HashMap::new()));

fn cache_key(api_key: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"admin-api-key-summary-cache:");
    h.update(api_key.as_bytes());
    h.finalize().into()
}

/// `deriveApiKeyIdentifier(apiKey)`: the first 12 hex chars of
/// PBKDF2-SHA256(apiKey, 'admin-api-key-summary', 100000 iterations, 32 bytes).
pub fn derive_api_key_identifier(api_key: &str) -> String {
    let ck = cache_key(api_key);
    if let Some(hit) = API_KEY_ID_CACHE.lock().get(&ck) {
        return hit.clone();
    }
    let mut out = [0u8; 32];
    pbkdf2::pbkdf2_hmac::<Sha256>(api_key.as_bytes(), API_KEY_ID_SALT, API_KEY_ID_ITERATIONS, &mut out);
    let id = hex::encode(out)[..12].to_string();
    let mut cache = API_KEY_ID_CACHE.lock();
    if cache.len() >= API_KEY_ID_CACHE_MAX {
        cache.clear();
    }
    cache.insert(ck, id.clone());
    id
}

/// Identifiers for many keys, computed on the blocking pool.
async fn derive_api_key_identifiers(api_keys: Vec<String>) -> Vec<String> {
    let copy = api_keys.clone();
    match tokio::task::spawn_blocking(move || copy.iter().map(|k| derive_api_key_identifier(k)).collect::<Vec<_>>()).await {
        Ok(ids) => ids,
        Err(_) => api_keys.iter().map(|k| derive_api_key_identifier(k)).collect(),
    }
}

/// `summarizeApiKey(apiKey, user, tiers)` with a precomputed identifier.
fn summarize_api_key_with_id(api_key: &str, api_key_hash: &str, user: &Value, tiers: &TiersFile) -> Value {
    let user_map = user.as_object().cloned().unwrap_or_default();
    let tier_id = user_str(user, "tier").unwrap_or("").to_string();
    let tier = tiers.get(&tier_id);
    let usage = derive_key_usage_snapshot(&UserData(user_map.clone()), tier).to_value();
    let u = |k: &str| usage.get(k).cloned().unwrap_or(Value::Null);

    let mut out = Map::new();
    out.insert("apiKeyMasked".into(), redact_token(Some(api_key)).map(Value::from).unwrap_or(Value::Null));
    out.insert("apiKeyHash".into(), Value::from(api_key_hash));
    copy_field(&mut out, "userId", &user_map, "userId");
    copy_field(&mut out, "role", &user_map, "role");
    copy_field(&mut out, "tier", &user_map, "tier");
    out.insert("plan".into(), build_public_plan_payload(&tier_id, tier, None));
    for (name, key) in [
        ("tokenUsage", "totalTokenUsage"),
        ("totalTokenUsage", "totalTokenUsage"),
        ("paidTokenUsage", "paidTokenUsage"),
        ("billingPeriodTokenUsage", "billingPeriodTokenUsage"),
        ("outstandingTokenUsage", "outstandingTokenUsage"),
        ("requestCount", "totalRequestCount"),
        ("totalRequestCount", "totalRequestCount"),
        ("paidRequestCount", "paidRequestCount"),
        ("billingPeriodRequestCount", "billingPeriodRequestCount"),
        ("outstandingRequestCount", "outstandingRequestCount"),
        ("currentDayRequestDate", "currentDayRequestDate"),
        ("currentDayRequestCount", "currentDayRequestCount"),
        ("dailyRequestTarget", "dailyRequestTarget"),
        ("dailyRequestTargetRemaining", "dailyRequestTargetRemaining"),
        ("dailyRequestHardCap", "dailyRequestHardCap"),
        ("dailyRequestHardCapRemaining", "dailyRequestHardCapRemaining"),
        ("dailyRequestWarningActive", "dailyRequestWarningActive"),
        ("dailyRequestWarningExceededBy", "dailyRequestWarningExceededBy"),
        ("billingPeriodRequestTarget", "billingPeriodRequestTarget"),
        ("billingPeriodRequestTargetRemaining", "billingPeriodRequestTargetRemaining"),
        ("estimatedCost", "totalEstimatedCost"),
        ("totalEstimatedCost", "totalEstimatedCost"),
        ("paidEstimatedCost", "paidEstimatedCost"),
        ("billingPeriodEstimatedCost", "billingPeriodEstimatedCost"),
        ("outstandingEstimatedCost", "outstandingEstimatedCost"),
        ("billingPeriodStartedAt", "billingPeriodStartedAt"),
        ("lastBillingSettlementAt", "lastBillingSettlementAt"),
        ("warnings", "warnings"),
        ("warningTicker", "warningTicker"),
    ] {
        out.insert(name.into(), u(key));
    }
    Value::Object(out)
}

/// `summarizeApiKey(apiKey, user, tiers)` — the admin view of one key record.
pub async fn summarize_api_key(api_key: &str, user: &Value, tiers: &TiersFile) -> Value {
    let id = derive_api_key_identifiers(vec![api_key.to_string()]).await.pop().unwrap_or_default();
    summarize_api_key_with_id(api_key, &id, user, tiers)
}

/// `resolveApiKeySelector(keys, { apiKey, userId })`
fn resolve_api_key_selector(keys: &Map<String, Value>, selector: &Value) -> Option<(String, Value)> {
    if let Some(api_key) = selector.get("apiKey").and_then(Value::as_str).filter(|k| !k.is_empty()) {
        if let Some(user) = keys.get(api_key).filter(|u| u.is_object() && !is_revoked(u)) {
            return Some((api_key.to_string(), user.clone()));
        }
    }
    if let Some(user_id) = selector.get("userId").and_then(Value::as_str).filter(|k| !k.is_empty()) {
        for (api_key, user) in keys {
            if user.is_object() && !is_revoked(user) && user_str(user, "userId") == Some(user_id) {
                return Some((api_key.clone(), user.clone()));
            }
        }
    }
    None
}

/// `buildTierUsageSummary(keys, tierId)`
fn build_tier_usage_summary(keys: &Value, tier_id: &str) -> Value {
    let (mut assigned, mut admins, mut users) = (0u64, 0u64, 0u64);
    let mut sample: Vec<String> = Vec::new();
    for user in object_values(keys) {
        if !user.is_object() || user_str(user, "tier") != Some(tier_id) {
            continue;
        }
        assigned += 1;
        match user_str(user, "role") {
            Some("admin") => admins += 1,
            Some("user") => users += 1,
            _ => {}
        }
        if sample.len() < 10 {
            if let Some(uid) = user_str(user, "userId").filter(|u| !js_trim(u).is_empty()) {
                sample.push(uid.to_string());
            }
        }
    }
    json!({"assignedKeys": assigned, "adminKeys": admins, "userKeys": users, "sampleUserIds": sample})
}

/// `buildTierResponse(tierId, tier, keys)`
fn build_tier_response(tier_id: &str, tier: &Value, keys: &Value) -> Value {
    json!({"id": tier_id, "tier": tier, "usage": build_tier_usage_summary(keys, tier_id)})
}

fn tier_entries(tiers: &TiersFile, keys: &Value) -> Vec<Value> {
    tiers.iter().map(|(id, tier)| build_tier_response(id, tier, keys)).collect()
}

/// `unwrapTierPayload(body)` / `unwrapTiersPayload(body)`
fn unwrap_payload(body: Value, field: &str) -> Value {
    match body {
        Value::Object(mut m) if m.contains_key(field) => m.remove(field).unwrap_or(Value::Null),
        other => other,
    }
}

// ---------------------------------------------------------------------------
// admin-keys.jsonl
// ---------------------------------------------------------------------------

fn is_not_found(e: &std::io::Error) -> bool {
    e.kind() == std::io::ErrorKind::NotFound
}

async fn rotate_admin_keys_log_if_needed() {
    let path = admin_keys_log_path();
    let result: std::io::Result<()> = async {
        let meta = tokio::fs::metadata(&path).await?;
        if meta.len() <= *ADMIN_KEYS_LOG_MAX_BYTES {
            return Ok(());
        }
        let rotated = PathBuf::from(format!("{}.1", path.display()));
        match tokio::fs::remove_file(&rotated).await {
            Ok(()) => {}
            Err(e) if is_not_found(&e) => {}
            Err(e) => return Err(e),
        }
        tokio::fs::rename(&path, &rotated).await
    }
    .await;
    if let Err(e) = result {
        if !is_not_found(&e) {
            tracing::warn!("[admin/keys] Failed rotating log file: {e}");
        }
    }
}

async fn write_private_file(path: &std::path::Path, contents: &[u8], append: bool) -> std::io::Result<()> {
    let mut opts = tokio::fs::OpenOptions::new();
    opts.create(true);
    if append {
        opts.append(true);
    } else {
        opts.write(true).truncate(true);
    }
    #[cfg(unix)]
    opts.mode(0o600);
    let mut f = opts.open(path).await?;
    f.write_all(contents).await?;
    f.flush().await
}

async fn migrate_legacy_admin_keys_log_if_needed() {
    let path = admin_keys_log_path();
    match tokio::fs::metadata(&path).await {
        Ok(_) => return,
        Err(e) if !is_not_found(&e) => return,
        Err(_) => {}
    }
    let result: anyhow::Result<()> = async {
        let raw = tokio::fs::read_to_string(legacy_admin_keys_log_path()).await?;
        let parsed: Value = serde_json::from_str(&raw)?;
        let Value::Array(entries) = parsed else { return Ok(()) };
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let joined = entries.iter().map(Value::to_string).collect::<Vec<_>>().join("\n");
        let contents = if joined.is_empty() { String::new() } else { format!("{joined}\n") };
        write_private_file(&path, contents.as_bytes(), false).await?;
        Ok(())
    }
    .await;
    if let Err(e) = result {
        if !e.downcast_ref::<std::io::Error>().is_some_and(is_not_found) {
            tracing::warn!("[admin/keys] Failed migrating legacy log file: {e}");
        }
    }
}

async fn append_admin_key_log(entry: &Value) -> anyhow::Result<()> {
    let _guard = ADMIN_KEYS_LOG_LOCK.lock().await;
    let path = admin_keys_log_path();
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    migrate_legacy_admin_keys_log_if_needed().await;
    rotate_admin_keys_log_if_needed().await;
    write_private_file(&path, format!("{entry}\n").as_bytes(), true).await?;
    Ok(())
}

async fn read_admin_key_log() -> anyhow::Result<(Vec<Value>, u64)> {
    {
        let _guard = ADMIN_KEYS_LOG_LOCK.lock().await;
        migrate_legacy_admin_keys_log_if_needed().await;
    }
    let file = match tokio::fs::File::open(admin_keys_log_path()).await {
        Ok(f) => f,
        Err(e) if is_not_found(&e) => return Ok((Vec::new(), 0)),
        Err(e) => return Err(e.into()),
    };
    let max = *ADMIN_KEYS_LOG_MAX_ENTRIES;
    let mut entries: VecDeque<Value> = VecDeque::new();
    let mut total = 0u64;
    let mut lines = BufReader::new(file).lines();
    while let Some(line) = lines.next_line().await? {
        let trimmed = js_trim(&line);
        if trimmed.is_empty() {
            continue;
        }
        total += 1;
        if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
            if entries.len() >= max {
                entries.pop_front();
            }
            entries.push_back(parsed);
        }
    }
    Ok((entries.into_iter().collect(), total))
}

// ---------------------------------------------------------------------------
// adminOnlyMiddleware
// ---------------------------------------------------------------------------

/// `adminOnlyMiddleware`: 403 unless the auth context's role is `admin`; then the
/// per-key admin route rate limits (429 + `Retry-After`).
pub fn admin_only_middleware() -> Handler {
    handler(|req: Request, res: Response| async move {
        let auth = req.auth();
        if auth.user_role.as_deref() != Some("admin") {
            log_error(
                &json!({
                    "message": "Forbidden: Admin access required.",
                    "attemptedPath": req.url,
                    "userRole": auth.user_role,
                    "apiKey": redact_token(auth.api_key.as_deref()),
                }),
                Some(&req),
            );
            if !res.completed() {
                res.status(403).json(json!({"error": "Forbidden", "message": "Admin access required.", "timestamp": now_iso()}));
            }
            return Ok(());
        }

        let rate_key = auth
            .api_key
            .clone()
            .filter(|k| !k.is_empty())
            .or_else(|| auth.user_id.clone().filter(|k| !k.is_empty()))
            .unwrap_or_else(|| extract_client_ip(&req));
        let limits = *ADMIN_PROTECTED_ROUTE_RATE_LIMITS;
        let decision = enforce_in_memory_rate_limit(&ADMIN_PROTECTED_ROUTE_STORE, &rate_key, &limits, None);
        if let (false, Some(window)) = (decision.allowed, decision.window) {
            let retry_after_seconds = decision.retry_after_seconds.unwrap_or(1);
            res.set_header("Retry-After", &retry_after_seconds.to_string());
            let limit = decision.limit.unwrap_or(match window {
                RateLimitWindow::Rps => limits.rps,
                RateLimitWindow::Rpm => limits.rpm,
                RateLimitWindow::Rpd => limits.rpd,
            });
            let window_upper = window.as_str().to_uppercase();
            log_error(
                &json!({
                    "message": format!("Rate limit exceeded for protected admin route ({window_upper})."),
                    "attemptedPath": req.url,
                    "userId": auth.user_id,
                    "userRole": auth.user_role,
                    "rateLimitWindow": window.as_str(),
                    "rateLimitLimit": json_num(limit),
                    "retryAfterSeconds": retry_after_seconds,
                }),
                Some(&req),
            );
            if !res.completed() {
                res.status(429).json(json!({
                    "error": "Rate limit exceeded",
                    "message": format!("Admin route limit exceeded ({} {window_upper}).", js_number_to_string(limit)),
                    "retry_after_seconds": retry_after_seconds,
                    "timestamp": now_iso(),
                }));
            }
        }
        Ok(())
    })
}

/// Read the JSON body, answering 400 `Invalid JSON payload.` (and logging `log_message`)
/// when it does not parse.
async fn read_json_or_400(req: &Request, res: &Response, log_message: &str) -> Option<Value> {
    match req.json().await {
        Ok(v) => Some(v),
        Err(e) => {
            log_error(&json!({"message": log_message, "parseError": e.to_string()}), Some(req));
            bad_request(res, "Invalid JSON payload.");
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Tiers
// ---------------------------------------------------------------------------

async fn get_tiers(_req: Request, res: Response) -> HandlerResult {
    let (tiers, keys) = tokio::join!(load_tiers(false), data_manager().load(DataType::Keys));
    let entries = tier_entries(&tiers, &keys);
    let count = entries.len();
    res.json(json!({"filePath": get_tiers_file_path(), "entries": entries, "count": count, "timestamp": now_iso()}));
    Ok(())
}

async fn put_tiers(req: Request, res: Response) -> HandlerResult {
    let Some(payload) = read_json_or_400(&req, &res, "Bad Request: Invalid JSON payload for tiers replace").await else {
        return Ok(());
    };
    let result: anyhow::Result<()> = async {
        let normalized = normalize_tiers_file(&unwrap_payload(payload, "tiers"))?;
        if normalized.is_empty() {
            bad_request(&res, "At least one tier is required.");
            return Ok(());
        }
        let keys = data_manager().load(DataType::Keys).await;
        let mut missing: Vec<String> = Vec::new();
        for user in object_values(&keys) {
            if let Some(tier_id) = user_str(user, "tier").filter(|t| !t.is_empty()) {
                if !truthy(normalized.get(tier_id)) && !missing.iter().any(|m| m == tier_id) {
                    missing.push(tier_id.to_string());
                }
            }
        }
        if !missing.is_empty() {
            res.status(409).json(json!({
                "error": "Conflict",
                "message": "Cannot replace tiers because one or more existing API keys would reference missing tiers.",
                "missingAssignedTierIds": missing,
                "timestamp": now_iso(),
            }));
            return Ok(());
        }
        let saved = save_tiers(&normalized).await?;
        let entries = tier_entries(&saved, &keys);
        let count = entries.len();
        res.json(json!({
            "message": "Tiers replaced successfully.",
            "filePath": get_tiers_file_path(),
            "entries": entries,
            "count": count,
            "timestamp": now_iso(),
        }));
        Ok(())
    }
    .await;
    if let Err(e) = result {
        log_anyhow_error(&e, Some(&req));
        bad_request(&res, &message_or(&e, "Failed to replace tiers."));
    }
    Ok(())
}

fn tier_id_param(req: &Request) -> String {
    js_trim(req.param("tierId").unwrap_or("")).to_string()
}

async fn get_tier(req: Request, res: Response) -> HandlerResult {
    let tier_id = tier_id_param(&req);
    if tier_id.is_empty() {
        bad_request(&res, "tierId is required.");
        return Ok(());
    }
    let (tiers, keys) = tokio::join!(load_tiers(false), data_manager().load(DataType::Keys));
    let Some(tier) = tiers.get(&tier_id).filter(|t| truthy(Some(t))) else {
        not_found(&res, &format!("Tier '{tier_id}' not found."));
        return Ok(());
    };
    res.json(json!({"filePath": get_tiers_file_path(), "entry": build_tier_response(&tier_id, tier, &keys), "timestamp": now_iso()}));
    Ok(())
}

async fn put_tier(req: Request, res: Response) -> HandlerResult {
    let tier_id = tier_id_param(&req);
    if tier_id.is_empty() {
        bad_request(&res, "tierId is required.");
        return Ok(());
    }
    let Some(payload) = read_json_or_400(&req, &res, "Bad Request: Invalid JSON payload for tier upsert").await else {
        return Ok(());
    };
    let result: anyhow::Result<()> = async {
        let (tiers, keys) = tokio::join!(load_tiers(false), data_manager().load(DataType::Keys));
        let existed = truthy(tiers.get(&tier_id));
        let next_tier = normalize_tier_data(&unwrap_payload(payload, "tier"), Some(&tier_id))?;
        let mut next = tiers.clone();
        next.insert(tier_id.clone(), Value::Object(next_tier));
        let saved = save_tiers(&next).await?;
        let entry = build_tier_response(&tier_id, saved.get(&tier_id).unwrap_or(&Value::Null), &keys);
        res.status(if existed { 200 } else { 201 }).json(json!({
            "message": if existed { "Tier updated successfully." } else { "Tier created successfully." },
            "filePath": get_tiers_file_path(),
            "entry": entry,
            "timestamp": now_iso(),
        }));
        Ok(())
    }
    .await;
    if let Err(e) = result {
        log_anyhow_error(&e, Some(&req));
        bad_request(&res, &message_or(&e, "Failed to save tier."));
    }
    Ok(())
}

async fn patch_tier(req: Request, res: Response) -> HandlerResult {
    let tier_id = tier_id_param(&req);
    if tier_id.is_empty() {
        bad_request(&res, "tierId is required.");
        return Ok(());
    }
    let Some(payload) = read_json_or_400(&req, &res, "Bad Request: Invalid JSON payload for tier patch").await else {
        return Ok(());
    };
    let result: anyhow::Result<()> = async {
        let (tiers, keys) = tokio::join!(load_tiers(false), data_manager().load(DataType::Keys));
        let Some(Value::Object(current)) = tiers.get(&tier_id) else {
            not_found(&res, &format!("Tier '{tier_id}' not found."));
            return Ok(());
        };
        let patched = merge_tier_patch(current, &unwrap_payload(payload, "tier"), &tier_id)?;
        let mut next = tiers.clone();
        next.insert(tier_id.clone(), Value::Object(patched));
        let saved = save_tiers(&next).await?;
        let entry = build_tier_response(&tier_id, saved.get(&tier_id).unwrap_or(&Value::Null), &keys);
        res.json(json!({"message": "Tier patched successfully.", "filePath": get_tiers_file_path(), "entry": entry, "timestamp": now_iso()}));
        Ok(())
    }
    .await;
    if let Err(e) = result {
        log_anyhow_error(&e, Some(&req));
        bad_request(&res, &message_or(&e, "Failed to patch tier."));
    }
    Ok(())
}

async fn delete_tier(req: Request, res: Response) -> HandlerResult {
    let tier_id = tier_id_param(&req);
    if tier_id.is_empty() {
        bad_request(&res, "tierId is required.");
        return Ok(());
    }
    let result: anyhow::Result<()> = async {
        let tiers = load_tiers(false).await;
        if !truthy(tiers.get(&tier_id)) {
            not_found(&res, &format!("Tier '{tier_id}' not found."));
            return Ok(());
        }
        if tiers.len() <= 1 {
            bad_request(&res, "Cannot delete the last remaining tier.");
            return Ok(());
        }
        let keys = data_manager().load(DataType::Keys).await;
        let replacement_raw = req.query_str("replacementTier").or_else(|| req.query_str("replacement_tier")).unwrap_or("").to_string();
        let replacement = if replacement_raw.is_empty() { None } else { normalize_tier_id(&tiers, Some(&replacement_raw)) };
        if !replacement_raw.is_empty() && replacement.as_deref().is_none_or(|r| r == tier_id) {
            bad_request(&res, "replacementTier must reference a different existing tier.");
            return Ok(());
        }
        let usage = build_tier_usage_summary(&keys, &tier_id);
        let assigned = usage["assignedKeys"].as_u64().unwrap_or(0);
        if assigned > 0 && replacement.is_none() {
            res.status(409).json(json!({
                "error": "Conflict",
                "message": format!("Tier '{tier_id}' is still assigned to {assigned} API key(s). Provide replacementTier to migrate them before deletion."),
                "usage": usage,
                "timestamp": now_iso(),
            }));
            return Ok(());
        }

        let reassigned = Arc::new(Mutex::new(0u64));
        if let Some(replacement_id) = replacement.clone() {
            let (tier_id_ref, reassigned_ref) = (&tier_id, reassigned.clone());
            data_manager()
                .update_with_lock(
                    DataType::Keys,
                    move |mut current| {
                        let mut count = 0u64;
                        if let Some(m) = current.as_object_mut() {
                            for user in m.values_mut() {
                                if user.get("tier").and_then(Value::as_str) == Some(tier_id_ref.as_str()) {
                                    if let Some(u) = user.as_object_mut() {
                                        u.insert("tier".into(), Value::from(replacement_id.clone()));
                                        count += 1;
                                    }
                                }
                            }
                        }
                        // A retried attempt replaces the previous attempt's count.
                        *reassigned_ref.lock() = count;
                        async move { Ok(current) }
                    },
                    3,
                )
                .await?;
        }

        let mut next = tiers.clone();
        next.shift_remove(&tier_id);
        let saved = save_tiers(&next).await?;
        let reassigned = *reassigned.lock();
        res.json(json!({
            "message": "Tier deleted successfully.",
            "filePath": get_tiers_file_path(),
            "deletedTierId": tier_id,
            "replacementTierId": replacement,
            "reassignedKeys": reassigned,
            "remainingTierCount": saved.len(),
            "timestamp": now_iso(),
        }));
        Ok(())
    }
    .await;
    if let Err(e) = result {
        log_anyhow_error(&e, Some(&req));
        internal_error(&res, "Failed to delete tier.");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Providers / users
// ---------------------------------------------------------------------------

const PROVIDER_ID_GUIDANCE: [&str; 5] = [
    "Remember to use a descriptive 'providerId' that helps the system choose the correct handler:",
    "  - For OpenAI compatible: Use an ID like 'openai-yourdescriptivename'.",
    "  - For Gemini/Google: Use an ID like 'gemini-pro-api' or 'google-main'.",
    "  - For Anthropic: Use an ID like 'anthropic-claude-3'.",
    "  - Other IDs will default to an OpenAI-compatible handler if not specifically matched.",
];

async fn post_providers(req: Request, res: Response) -> HandlerResult {
    let Some(payload) = read_json_or_400(&req, &res, "Bad Request: Invalid JSON payload for add/update provider").await else {
        return Ok(());
    };
    if let Err(errors) = validate_admin_provider_payload(&payload) {
        log_error(&json!({"message": "Bad Request: Provider payload validation failed", "validationErrors": format_ajv_errors(Some(&errors))}), Some(&req));
        validation_failed(&res, "Invalid provider payload.", &errors);
        return Ok(());
    }
    let parsed = AddProviderPayload {
        provider_base_url: payload.get("providerBaseUrl").and_then(Value::as_str).unwrap_or("").to_string(),
        api_key: payload.get("apiKey").and_then(Value::as_str).map(str::to_string),
        provider_id: payload.get("providerId").and_then(Value::as_str).unwrap_or("").to_string(),
    };
    match add_or_update_provider(&parsed).await {
        Ok(result) => {
            let id = js_key(result.get("id"));
            let fetch_error = result.get("_modelFetchError").filter(|v| truthy(Some(v))).map(js_string);
            res.json(json!({
                "message": format!("Provider {id} processed successfully."),
                "provider": result,
                "modelFetchStatus": match fetch_error {
                    Some(e) => format!("Warning: {e}"),
                    None => "Models fetched successfully (or no models applicable).".to_string(),
                },
                "guidance": PROVIDER_ID_GUIDANCE,
                "timestamp": now_iso(),
            }));
        }
        Err(e) => {
            log_anyhow_error(&e, Some(&req));
            tracing::error!("Admin add provider error: {e:#}");
            internal_error(&res, &message_or(&e, "Failed to add or update provider."));
        }
    }
    Ok(())
}

async fn post_generate_key(req: Request, res: Response) -> HandlerResult {
    let Some(payload) = read_json_or_400(&req, &res, "Bad Request: Invalid JSON payload for generate-key").await else {
        return Ok(());
    };
    if let Err(errors) = validate_admin_generate_key_payload(&payload) {
        log_error(&json!({"message": "Bad Request: generate-key payload validation failed", "validationErrors": format_ajv_errors(Some(&errors))}), Some(&req));
        validation_failed(&res, "Invalid generate-key payload.", &errors);
        return Ok(());
    }
    let user_id = payload.get("userId").and_then(Value::as_str).unwrap_or("").to_string();
    let role = payload.get("role").and_then(Value::as_str).map(str::to_string);
    let tiers = load_tiers(false).await;
    let requested_tier = payload.get("tier").and_then(Value::as_str).map(|t| js_trim(t).to_string()).unwrap_or_default();
    if !requested_tier.is_empty() && normalize_tier_id(&tiers, Some(&requested_tier)).is_none() {
        bad_request(&res, &format!("Unknown tier '{requested_tier}'."));
        return Ok(());
    }
    let tier_arg = (!requested_tier.is_empty()).then_some(requested_tier.as_str());
    match generate_user_api_key(&user_id, role.as_deref(), tier_arg).await {
        Ok(api_key) => {
            let tier = if requested_tier.is_empty() {
                get_fallback_user_tier_id(Some(&tiers)).map(Value::from).unwrap_or(Value::Null)
            } else {
                Value::from(requested_tier)
            };
            res.json(json!({
                "message": format!("API key generated successfully for user {user_id}."),
                "userId": user_id,
                "apiKey": api_key,
                "tier": tier,
                "timestamp": now_iso(),
            }));
        }
        Err(e) => {
            log_anyhow_error(&e, Some(&req));
            tracing::error!("Admin generate key error: {e}");
            let msg = e.to_string();
            let duplicate = msg.contains("already has an API key");
            let unknown_tier = msg.contains("Unknown tier");
            let status = if duplicate {
                409
            } else if unknown_tier {
                400
            } else {
                500
            };
            if !res.completed() {
                res.status(status).json(json!({
                    "error": if status == 409 { "Conflict" } else { "Internal Server Error" },
                    "reference": if duplicate || unknown_tier { msg.as_str() } else { "Failed to generate API key." },
                    "timestamp": now_iso(),
                }));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Open key ingest
// ---------------------------------------------------------------------------

fn payload_too_large(res: &Response) {
    res.status(413).json(json!({
        "error": "Payload too large",
        "message": format!("Request body exceeds {} bytes.", *ADMIN_KEYS_MAX_BODY_BYTES),
        "timestamp": now_iso(),
    }));
}

fn log_invalid_ingest_json(req: &Request, parse_error: String) {
    log_error(&json!({"message": "Invalid JSON payload received at /admin/keys", "parseError": parse_error}), Some(req));
}

async fn post_keys(req: Request, res: Response) -> HandlerResult {
    let result: anyhow::Result<()> = async {
        let ip = extract_client_ip(&req);
        let decision = enforce_in_memory_rate_limit(&ADMIN_KEY_INGEST_STORE, &ip, &ADMIN_KEYS_RATE_LIMITS, None);
        if !decision.allowed {
            let retry_after_seconds = decision.retry_after_seconds.unwrap_or(1);
            res.set_header("Retry-After", &retry_after_seconds.to_string());
            res.status(429).json(json!({"error": "Rate limit exceeded", "retry_after_seconds": retry_after_seconds, "timestamp": now_iso()}));
            return Ok(());
        }

        let max_body = *ADMIN_KEYS_MAX_BODY_BYTES;
        if let Some(cl) = req.header("content-length").filter(|v| !v.is_empty()) {
            let n = js_number_str(cl);
            if n.is_finite() && n > max_body as f64 {
                payload_too_large(&res);
                return Ok(());
            }
        }

        if let Some(ct) = req.header("content-type").filter(|v| !v.is_empty()) {
            if !ct.to_lowercase().contains("application/json") {
                res.status(415).json(json!({
                    "error": "Unsupported Media Type",
                    "message": "Content-Type must be application/json.",
                    "timestamp": now_iso(),
                }));
                return Ok(());
            }
        }

        let raw = match req.buffer().await {
            Ok(b) => b,
            Err(e) => {
                log_invalid_ingest_json(&req, e.to_string());
                bad_request(&res, "Invalid JSON payload.");
                return Ok(());
            }
        };
        if raw.len() > max_body {
            payload_too_large(&res);
            return Ok(());
        }
        let body: Value = match serde_json::from_slice(&raw) {
            Ok(v) => v,
            Err(e) => {
                log_invalid_ingest_json(&req, e.to_string());
                bad_request(&res, "Invalid JSON payload.");
                return Ok(());
            }
        };

        let estimated_size = serde_json::to_string(&body).map(|s| s.len()).unwrap_or(usize::MAX);
        if estimated_size > max_body {
            payload_too_large(&res);
            return Ok(());
        }

        let obj = body.as_object();
        let key = obj.and_then(|m| m.get("key")).and_then(Value::as_str).map(|k| js_trim(k).to_string()).unwrap_or_default();
        let provider = obj.and_then(|m| m.get("provider")).and_then(Value::as_str).map(|p| js_trim(p).to_lowercase()).unwrap_or_default();
        let tier = obj.and_then(|m| m.get("tier")).cloned().unwrap_or(Value::Null);
        let normalized = json!({"key": key, "provider": provider, "tier": tier});

        if let Err(errors) = validate_admin_key_ingest_payload(&normalized) {
            log_error(
                &json!({"message": "Bad Request: Admin key ingest payload validation failed", "validationErrors": format_ajv_errors(Some(&errors))}),
                Some(&req),
            );
            validation_failed(&res, "Invalid key payload.", &errors);
            return Ok(());
        }

        if key.chars().any(is_js_whitespace) {
            bad_request(&res, "Key must not contain whitespace.");
            return Ok(());
        }

        if let Some(allowed) = ADMIN_KEYS_ALLOWED_PROVIDERS.as_ref() {
            if !allowed.contains(&provider) {
                res.status(403).json(json!({"error": "Forbidden", "message": "Provider is not allowed.", "timestamp": now_iso()}));
                return Ok(());
            }
        }

        let received_at = now_iso();
        let log_entry = json!({
            "key": key,
            "provider": provider,
            "tier": normalized["tier"],
            "raw": normalized,
            "userId": req.user_id(),
            "receivedAt": received_at,
            "sourceIp": ip,
        });
        append_admin_key_log(&log_entry).await?;
        notify_admin_key_received();

        res.status(201).json(json!({"message": "Key logged successfully.", "timestamp": received_at}));
        Ok(())
    }
    .await;
    if let Err(e) = result {
        log_anyhow_error(&e, Some(&req));
        tracing::error!("Admin log key error: {e}");
        internal_error(&res, "Failed to log provided key.");
    }
    Ok(())
}

async fn get_keys(req: Request, res: Response) -> HandlerResult {
    match read_admin_key_log().await {
        Ok((entries, total)) => {
            let count = entries.len();
            res.json(json!({"entries": entries, "count": count, "total": total, "timestamp": now_iso()}));
        }
        Err(e) => {
            log_anyhow_error(&e, Some(&req));
            tracing::error!("Admin get keys error: {e}");
            internal_error(&res, "Failed to read logged keys.");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// API key management
// ---------------------------------------------------------------------------

async fn get_api_keys(req: Request, res: Response) -> HandlerResult {
    let (keys, tiers) = tokio::join!(data_manager().load(DataType::Keys), load_tiers(false));
    let filters: Vec<(&str, Option<String>)> =
        ["role", "tier", "userId"].into_iter().map(|f| (f, req.query_str(f).filter(|v| !v.is_empty()).map(str::to_string))).collect();
    let selected: Vec<(String, Value)> = live_records(&keys)
        .into_iter()
        .filter(|(_, u)| filters.iter().all(|(field, f)| f.as_deref().is_none_or(|f| user_str(u, field) == Some(f))))
        .map(|(k, u)| (k.clone(), u.clone()))
        .collect();
    let ids = derive_api_key_identifiers(selected.iter().map(|(k, _)| k.clone()).collect()).await;
    let entries: Vec<Value> = selected.iter().zip(ids.iter()).map(|((k, u), id)| summarize_api_key_with_id(k, id, u, &tiers)).collect();
    let count = entries.len();
    res.json(json!({"entries": entries, "count": count, "timestamp": now_iso()}));
    Ok(())
}

type PayloadValidator = fn(&Value) -> Result<(), Vec<ValidationError>>;

/// Parse and validate a selector-style body; answers the 400 itself.
async fn read_validated_payload(req: &Request, res: &Response, validator: PayloadValidator, invalid_message: &str) -> Option<Value> {
    let payload = read_json_or_400(req, res, "Bad Request: Invalid JSON payload for api-keys route").await?;
    if let Err(errors) = validator(&payload) {
        validation_failed(res, invalid_message, &errors);
        return None;
    }
    Some(payload)
}

async fn find_key(payload: &Value) -> Option<(String, Value)> {
    let keys = data_manager().load(DataType::Keys).await;
    resolve_api_key_selector(keys.as_object()?, payload)
}

/// Replace the record of `api_key` (when it still exists) under the keys lock.
async fn replace_key_record(api_key: &str, record: &Value) -> anyhow::Result<()> {
    data_manager()
        .update_with_lock(
            DataType::Keys,
            move |mut current| {
                if let Some(m) = current.as_object_mut() {
                    if m.get(api_key).is_some_and(|u| !is_revoked(u)) {
                        m.insert(api_key.to_string(), record.clone());
                    }
                }
                async move { Ok(current) }
            },
            3,
        )
        .await
        .map(|_| ())
}

async fn post_revoke(req: Request, res: Response) -> HandlerResult {
    let result: anyhow::Result<()> = async {
        let Some(payload) = read_validated_payload(&req, &res, validate_admin_api_key_selector, "Invalid selector payload.").await else {
            return Ok(());
        };
        let Some((api_key, user)) = find_key(&payload).await else {
            not_found(&res, "API key not found.");
            return Ok(());
        };
        let (key_ref, revoked_at) = (&api_key, now_iso());
        let revoked_ref = &revoked_at;
        data_manager()
            .update_with_lock(
                DataType::Keys,
                move |mut current| {
                    if let Some(m) = current.as_object_mut() {
                        retire_key(m, key_ref, revoked_ref);
                    }
                    async move { Ok(current) }
                },
                3,
            )
            .await?;
        let tiers = load_tiers(false).await;
        let entry = summarize_api_key(&api_key, &user, &tiers).await;
        res.json(json!({"message": "API key revoked.", "entry": entry, "timestamp": now_iso()}));
        Ok(())
    }
    .await;
    if let Err(e) = result {
        log_anyhow_error(&e, Some(&req));
        tracing::error!("Admin revoke api-key error: {e}");
        internal_error(&res, "Failed to revoke API key.");
    }
    Ok(())
}

async fn post_reset_usage(req: Request, res: Response) -> HandlerResult {
    let result: anyhow::Result<()> = async {
        let Some(payload) = read_validated_payload(&req, &res, validate_admin_api_key_selector, "Invalid selector payload.").await else {
            return Ok(());
        };
        let Some((api_key, user)) = find_key(&payload).await else {
            not_found(&res, "API key not found.");
            return Ok(());
        };
        let updated = reset_user_usage_accounting(&UserData(user.as_object().cloned().unwrap_or_default()), Some(&now_iso()))?.into_value();
        replace_key_record(&api_key, &updated).await?;
        let tiers = load_tiers(false).await;
        let entry = summarize_api_key(&api_key, &updated, &tiers).await;
        res.json(json!({"message": "Usage counters reset.", "entry": entry, "timestamp": now_iso()}));
        Ok(())
    }
    .await;
    if let Err(e) = result {
        log_anyhow_error(&e, Some(&req));
        tracing::error!("Admin reset usage error: {e}");
        internal_error(&res, "Failed to reset usage.");
    }
    Ok(())
}

/// `handleSettleBillingRequest` (`/api-keys/settle-billing` and `/api-keys/mark-paid`).
async fn post_settle_billing(req: Request, res: Response) -> HandlerResult {
    let result: anyhow::Result<()> = async {
        let Some(payload) = read_validated_payload(&req, &res, validate_admin_api_key_selector, "Invalid selector payload.").await else {
            return Ok(());
        };
        let Some((api_key, user)) = find_key(&payload).await else {
            not_found(&res, "API key not found.");
            return Ok(());
        };
        let live_tiers = load_tiers(false).await;
        let settled_at = now_iso();
        let user_data = UserData(user.as_object().cloned().unwrap_or_default());
        let before = derive_key_usage_snapshot(&user_data, live_tiers.get(user_str(&user, "tier").unwrap_or("")));
        let updated = settle_user_billing_period(&user_data, Some(&settled_at)).into_value();
        replace_key_record(&api_key, &updated).await?;
        let entry = summarize_api_key(&api_key, &updated, &live_tiers).await;
        res.json(json!({
            "message": "Billing period settled.",
            "settledAt": settled_at,
            "settled": {
                "tokenUsage": json_num(before.billing_period_token_usage),
                "requestCount": json_num(before.billing_period_request_count),
                "estimatedCost": json_num(before.billing_period_estimated_cost),
            },
            "entry": entry,
            "timestamp": settled_at,
        }));
        Ok(())
    }
    .await;
    if let Err(e) = result {
        log_anyhow_error(&e, Some(&req));
        tracing::error!("Admin settle billing error: {e}");
        internal_error(&res, "Failed to settle billing period.");
    }
    Ok(())
}

/// `{ ...user }` with the payload's (truthy) role / tier.
fn apply_role_tier(user: &Value, payload: &Value) -> Value {
    let mut updated = user.as_object().cloned().unwrap_or_default();
    for field in ["role", "tier"] {
        if let Some(v) = payload.get(field).filter(|v| truthy(Some(v))) {
            updated.insert(field.into(), v.clone());
        }
    }
    Value::Object(updated)
}

/// `payload.tier && !normalizeTierId(tiers, payload.tier)`
fn unknown_tier_in_payload(tiers: &TiersFile, payload: &Value) -> Option<String> {
    let tier = payload.get("tier").and_then(Value::as_str).filter(|t| !t.is_empty())?;
    normalize_tier_id(tiers, Some(tier)).is_none().then(|| tier.to_string())
}

async fn post_update(req: Request, res: Response) -> HandlerResult {
    let result: anyhow::Result<()> = async {
        let Some(payload) = read_validated_payload(&req, &res, validate_admin_api_key_update_payload, "Invalid update payload.").await else {
            return Ok(());
        };
        let tiers = load_tiers(false).await;
        if let Some(tier) = unknown_tier_in_payload(&tiers, &payload) {
            bad_request(&res, &format!("Unknown tier '{tier}'."));
            return Ok(());
        }
        let Some((api_key, user)) = find_key(&payload).await else {
            not_found(&res, "API key not found.");
            return Ok(());
        };
        let updated = apply_role_tier(&user, &payload);
        replace_key_record(&api_key, &updated).await?;
        let entry = summarize_api_key(&api_key, &updated, &tiers).await;
        res.json(json!({"message": "API key updated.", "entry": entry, "timestamp": now_iso()}));
        Ok(())
    }
    .await;
    if let Err(e) = result {
        log_anyhow_error(&e, Some(&req));
        tracing::error!("Admin update api-key error: {e}");
        internal_error(&res, "Failed to update API key.");
    }
    Ok(())
}

async fn post_rotate(req: Request, res: Response) -> HandlerResult {
    let result: anyhow::Result<()> = async {
        let Some(payload) = read_validated_payload(&req, &res, validate_admin_api_key_rotate_payload, "Invalid rotate payload.").await else {
            return Ok(());
        };
        let tiers = load_tiers(false).await;
        if let Some(tier) = unknown_tier_in_payload(&tiers, &payload) {
            bad_request(&res, &format!("Unknown tier '{tier}'."));
            return Ok(());
        }
        let Some((api_key, user)) = find_key(&payload).await else {
            not_found(&res, "API key not found.");
            return Ok(());
        };
        let mut updated = apply_role_tier(&user, &payload);
        if let Some(m) = updated.as_object_mut() {
            for field in ["tokenUsage", "requestCount"] {
                if !m.get(field).is_some_and(Value::is_number) {
                    m.insert(field.into(), json!(0));
                }
            }
        }

        let created: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let revoked_at = now_iso();
        let (old_key, record, created_ref, revoked_ref) = (&api_key, &updated, created.clone(), &revoked_at);
        data_manager()
            .update_with_lock(
                DataType::Keys,
                move |mut current| {
                    let outcome = (|| -> anyhow::Result<()> {
                        *created_ref.lock() = None;
                        let Some(m) = current.as_object_mut() else { return Ok(()) };
                        if !m.get(old_key.as_str()).is_some_and(|u| !is_revoked(u)) {
                            return Ok(());
                        }
                        let mut new_key = generate_api_key_value()?;
                        while m.contains_key(&new_key) {
                            new_key = generate_api_key_value()?;
                        }
                        retire_key(m, old_key, revoked_ref);
                        m.insert(new_key.clone(), record.clone());
                        *created_ref.lock() = Some(new_key);
                        Ok(())
                    })();
                    async move { outcome.map(|_| current) }
                },
                3,
            )
            .await?;

        let new_key = created.lock().clone();
        let Some(new_key) = new_key else {
            res.status(409).json(json!({"error": "Conflict", "message": "Failed to rotate API key.", "timestamp": now_iso()}));
            return Ok(());
        };
        let entry = summarize_api_key(&new_key, &updated, &tiers).await;
        res.json(json!({
            "message": "API key rotated.",
            "entry": entry,
            "oldKeyMasked": redact_token(Some(&api_key)),
            "newKey": new_key,
            "timestamp": now_iso(),
        }));
        Ok(())
    }
    .await;
    if let Err(e) = result {
        log_anyhow_error(&e, Some(&req));
        tracing::error!("Admin rotate api-key error: {e}");
        internal_error(&res, "Failed to rotate API key.");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

/// `getErrorLogStats()`
async fn get_error_log_stats() -> anyhow::Result<Value> {
    let paths = [LOG_DIRECTORY.join("api-errors.jsonl"), LOG_DIRECTORY.join("api-error.jsonl")];
    let mut existing = Vec::new();
    let mut file_bytes = 0u64;
    for p in &paths {
        match tokio::fs::metadata(p).await {
            Ok(m) => {
                file_bytes += m.len();
                existing.push(p.clone());
            }
            Err(e) if is_not_found(&e) => {}
            Err(e) => return Err(e.into()),
        }
    }
    if existing.is_empty() {
        return Ok(json!({"totalLines": 0, "lastTimestamp": null, "fileBytes": 0, "truncated": false}));
    }
    let max_lines = *ADMIN_METRICS_MAX_ERROR_LINES;
    let mut total = 0u64;
    let mut last_timestamp = Value::Null;
    let mut truncated = false;
    'files: for p in existing {
        let file = tokio::fs::File::open(&p).await?;
        let mut lines = BufReader::new(file).lines();
        while let Some(line) = lines.next_line().await? {
            let trimmed = js_trim(&line);
            if trimmed.is_empty() {
                continue;
            }
            total += 1;
            if total > max_lines {
                truncated = true;
                break 'files;
            }
            if let Ok(entry) = serde_json::from_str::<Value>(trimmed) {
                if let Some(ts) = entry.get("timestamp").filter(|v| truthy(Some(v))) {
                    last_timestamp = ts.clone();
                }
            }
        }
    }
    Ok(json!({"totalLines": total, "lastTimestamp": last_timestamp, "fileBytes": file_bytes, "truncated": truncated}))
}

fn as_number(v: Option<&Value>) -> f64 {
    v.and_then(Value::as_f64).filter(|n| n.is_finite()).unwrap_or(0.0)
}

/// `buildQueueMetricsPayload()`
fn build_queue_metrics_payload() -> Value {
    let mut entries: Vec<Value> = Vec::new();
    for entry in crate::routes::openai::get_open_ai_admission_queue_snapshots() {
        let mut m = Map::new();
        m.insert("category".into(), json!("api"));
        if let Value::Object(e) = entry {
            m.extend(e);
        }
        entries.push(Value::Object(m));
    }
    for (index, snap) in get_provider_stats_queue_snapshots().into_iter().enumerate() {
        let mut m = Map::new();
        m.insert("category".into(), json!("provider-stats"));
        m.insert("worker".into(), json!(index + 1));
        if let Ok(Value::Object(e)) = serde_json::to_value(&snap) {
            m.extend(e);
        }
        entries.push(Value::Object(m));
    }
    let load = |e: &Value| as_number(e.get("pending")) + as_number(e.get("inFlight"));
    let mut busiest: Option<&Value> = None;
    for e in &entries {
        busiest = match busiest {
            Some(cur) if load(e) <= load(cur) => Some(cur),
            _ => Some(e),
        };
    }
    let sum = |k: &str| entries.iter().map(|e| as_number(e.get(k))).sum::<f64>();
    let busiest_queue = busiest
        .map(|b| {
            let empty = Map::new();
            let src = b.as_object().unwrap_or(&empty);
            let mut m = Map::new();
            copy_field(&mut m, "label", src, "label");
            copy_field(&mut m, "category", src, "category");
            m.insert("pending".into(), json_num(as_number(b.get("pending"))));
            m.insert("inFlight".into(), json_num(as_number(b.get("inFlight"))));
            m.insert("overloadCount".into(), json_num(as_number(b.get("overloadCount"))));
            Value::Object(m)
        })
        .unwrap_or(Value::Null);
    let overloaded = entries.iter().filter(|e| as_number(e.get("overloadCount")) > 0.0).count();
    let summary = json!({
        "totalQueues": entries.len(),
        "totalPending": json_num(sum("pending")),
        "totalInFlight": json_num(sum("inFlight")),
        "totalOverloadCount": json_num(sum("overloadCount")),
        "overloadedQueues": overloaded,
        "busiestQueue": busiest_queue,
    });
    let count = entries.len();
    json!({"entries": entries, "count": count, "summary": summary, "timestamp": now_iso()})
}

/// `Math.round(n * 1e6) / 1e6`
fn round6(n: f64) -> Value {
    json_num(js_round(n * 1_000_000.0) / 1_000_000.0)
}

async fn get_metrics_summary(req: Request, res: Response) -> HandlerResult {
    let dm = data_manager();
    let (providers, models, keys, error_stats, tiers, fleet) = tokio::join!(
        dm.load(DataType::Providers),
        dm.load(DataType::Models),
        dm.load(DataType::Keys),
        get_error_log_stats(),
        load_tiers(false),
        get_fleet_instances(),
    );
    let error_stats = match error_stats {
        Ok(s) => s,
        Err(e) => {
            log_anyhow_error(&e, Some(&req));
            tracing::error!("Admin metrics summary error: {e}");
            internal_error(&res, "Failed to load metrics summary.");
            return Ok(());
        }
    };
    let queue_metrics = build_queue_metrics_payload();

    let provider_list = providers.as_array().map(Vec::as_slice).unwrap_or(&[]);
    let provider_total = provider_list.len();
    let provider_disabled = provider_list.iter().filter(|p| truthy(p.get("disabled"))).count();

    let model_list = models.get("data").and_then(Value::as_array);
    let model_total = model_list.map(Vec::len).unwrap_or(0);
    let mut providers_per_model = Map::new();
    for model in model_list.into_iter().flatten() {
        let count = model.get("providers").and_then(Value::as_f64).unwrap_or(0.0);
        let k = js_number_to_string(count);
        let next = providers_per_model.get(&k).and_then(Value::as_u64).unwrap_or(0) + 1;
        providers_per_model.insert(k, json!(next));
    }

    let mut by_role = Map::new();
    let mut by_tier = Map::new();
    let mut totals = [0.0f64; 9];
    let key_count = keys.as_object().map(|m| m.values().filter(|u| !is_revoked(u)).count()).unwrap_or(0);
    for user in object_values(&keys).into_iter().filter(|u| u.is_object()) {
        for (bucket, field) in [(&mut by_role, "role"), (&mut by_tier, "tier")] {
            let k = js_key(user.get(field));
            let next = bucket.get(&k).and_then(Value::as_u64).unwrap_or(0) + 1;
            bucket.insert(k, json!(next));
        }
        let user_data = UserData(user.as_object().cloned().unwrap_or_default());
        let u = derive_key_usage_snapshot(&user_data, user_str(user, "tier").and_then(|t| tiers.get(t)));
        let values = [
            u.total_token_usage,
            u.paid_token_usage,
            u.billing_period_token_usage,
            u.total_request_count,
            u.paid_request_count,
            u.billing_period_request_count,
            u.total_estimated_cost,
            u.paid_estimated_cost,
            u.billing_period_estimated_cost,
        ];
        for (t, v) in totals.iter_mut().zip(values) {
            *t += v;
        }
    }

    let count_state = |s: &str| fleet.iter().filter(|e| e.state == s).count();
    res.json(json!({
        "timestamp": now_iso(),
        "uptimeSeconds": PROCESS_START.elapsed().as_secs(),
        "providers": {"total": provider_total, "enabled": provider_total - provider_disabled, "disabled": provider_disabled},
        "models": {"total": model_total, "providersPerModel": providers_per_model},
        "keys": {
            "total": key_count,
            "byRole": by_role,
            "byTier": by_tier,
            "usage": {
                "total_token_usage": json_num(totals[0]),
                "paid_token_usage": json_num(totals[1]),
                "billing_period_token_usage": json_num(totals[2]),
                "total_request_count": json_num(totals[3]),
                "paid_request_count": json_num(totals[4]),
                "billing_period_request_count": json_num(totals[5]),
                "total_estimated_cost": round6(totals[6]),
                "paid_estimated_cost": round6(totals[7]),
                "billing_period_estimated_cost": round6(totals[8]),
            },
        },
        "queues": queue_metrics.get("summary").cloned().unwrap_or(Value::Null),
        "fleet": {
            "total": fleet.len(),
            "ready": count_state("ready"),
            "draining": count_state("draining"),
            "starting": count_state("starting"),
        },
        "errorLog": error_stats,
    }));
    Ok(())
}

async fn get_metrics_fleet(_req: Request, res: Response) -> HandlerResult {
    let values: Vec<Value> = get_fleet_instances().await.iter().map(|e| serde_json::to_value(e).unwrap_or(Value::Null)).collect();
    let count = values.len();
    res.json(json!({"entries": values, "count": count, "timestamp": now_iso()}));
    Ok(())
}

async fn get_metrics_queues(_req: Request, res: Response) -> HandlerResult {
    res.json(build_queue_metrics_payload());
    Ok(())
}

async fn get_metrics_providers(_req: Request, res: Response) -> HandlerResult {
    let providers = data_manager().load(DataType::Providers).await;
    let entries: Vec<Value> = providers
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[])
        .iter()
        .map(|p| {
            let empty = Map::new();
            let src = p.as_object().unwrap_or(&empty);
            let mut m = Map::new();
            copy_field(&mut m, "id", src, "id");
            copy_field(&mut m, "disabled", src, "disabled");
            let model_count = match src.get("models") {
                Some(Value::Object(models)) => models.len(),
                Some(Value::Array(models)) => models.len(),
                Some(Value::String(s)) => s.encode_utf16().count(),
                _ => 0,
            };
            m.insert("modelCount".into(), json!(model_count));
            for k in ["errors", "avg_response_time", "avg_provider_latency", "provider_score"] {
                copy_field(&mut m, k, src, k);
            }
            Value::Object(m)
        })
        .collect();
    let count = entries.len();
    res.json(json!({"entries": entries, "count": count, "timestamp": now_iso()}));
    Ok(())
}

async fn get_metrics_models(_req: Request, res: Response) -> HandlerResult {
    let models = data_manager().load(DataType::Models).await;
    let entries: Vec<Value> = models
        .get("data")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
        .iter()
        .map(|model| {
            let empty = Map::new();
            let src = model.as_object().unwrap_or(&empty);
            let mut m = Map::new();
            copy_field(&mut m, "id", src, "id");
            copy_field(&mut m, "providers", src, "providers");
            m.insert("throughput".into(), src.get("throughput").filter(|v| !v.is_null()).cloned().unwrap_or(Value::Null));
            m.insert("capabilities".into(), src.get("capabilities").filter(|v| !v.is_null()).cloned().unwrap_or_else(|| json!([])));
            Value::Object(m)
        })
        .collect();
    let count = entries.len();
    res.json(json!({"entries": entries, "count": count, "timestamp": now_iso()}));
    Ok(())
}

async fn post_refresh_provider_counts(_req: Request, res: Response) -> HandlerResult {
    refresh_provider_counts_in_models_file(Default::default()).await;
    res.status(200).json(json!({"message": "Successfully refreshed provider counts in models.json.", "timestamp": now_iso()}));
    Ok(())
}

// ---------------------------------------------------------------------------
// Local models (`crate::local_models`)
// ---------------------------------------------------------------------------

async fn send_local(res: &Response, method: reqwest::Method, path: &str, body: Option<&Value>) -> HandlerResult {
    let (status, answer) = crate::local_models::runtime::call(method, path, body).await;
    res.status(status).json(answer);
    Ok(())
}

/// The GPU, the models and where each of them is, and the last switches.
async fn get_local_models(_req: Request, res: Response) -> HandlerResult {
    send_local(&res, reqwest::Method::GET, "/status", None).await
}

/// `{"model": "..."}`: gets a model onto the GPU before the first request.
async fn post_local_load(req: Request, res: Response) -> HandlerResult {
    let body = req.json().await.unwrap_or(Value::Null);
    send_local(&res, reqwest::Method::POST, "/load", Some(&body)).await
}

/// `{"model": "..."}`: clears a model out of the GPU and system memory once it is idle.
async fn post_local_unload(req: Request, res: Response) -> HandlerResult {
    let body = req.json().await.unwrap_or(Value::Null);
    send_local(&res, reqwest::Method::POST, "/unload", Some(&body)).await
}

/// Looks for new models now.
async fn post_local_rescan(_req: Request, res: Response) -> HandlerResult {
    send_local(&res, reqwest::Method::POST, "/rescan", None).await
}

/// `?q=words&kind=image`: models that can be pulled.
async fn get_local_search(req: Request, res: Response) -> HandlerResult {
    let query = form_urlencoded::Serializer::new(String::new())
        .append_pair("q", req.query_str("q").unwrap_or(""))
        .append_pair("kind", req.query_str("kind").unwrap_or(""))
        .finish();
    send_local(&res, reqwest::Method::GET, &format!("/search?{query}"), None).await
}

/// `{"model": "...", "name": "...", "plan": true}`: downloads a model in the background.
/// With `plan` it only says what it would download.
async fn post_local_pull(req: Request, res: Response) -> HandlerResult {
    let body = req.json().await.unwrap_or(Value::Null);
    send_local(&res, reqwest::Method::POST, "/pull", Some(&body)).await
}

/// How far the downloads are.
async fn get_local_pulls(_req: Request, res: Response) -> HandlerResult {
    send_local(&res, reqwest::Method::GET, "/pulls", None).await
}

/// `{"pull": 1}`: stops a download. What it has is kept for the next try.
async fn post_local_pull_cancel(req: Request, res: Response) -> HandlerResult {
    let body = req.json().await.unwrap_or(Value::Null);
    send_local(&res, reqwest::Method::POST, "/pulls/cancel", Some(&body)).await
}

/// `{"model": "..."}`: deletes a model that was pulled.
async fn post_local_remove(req: Request, res: Response) -> HandlerResult {
    let body = req.json().await.unwrap_or(Value::Null);
    send_local(&res, reqwest::Method::POST, "/remove", Some(&body)).await
}

// ---------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------

/// The admin router (`adminRouter`), mounted at `/api/admin` and `/admin` after the
/// server's general auth middleware.
pub fn admin_router() -> Router {
    Lazy::force(&PROCESS_START);
    let admin = admin_only_middleware;
    let mut r = Router::new();
    r.get("/tiers", vec![admin(), handler(get_tiers)]);
    r.put("/tiers", vec![admin(), handler(put_tiers)]);
    r.get("/tiers/:tierId", vec![admin(), handler(get_tier)]);
    r.put("/tiers/:tierId", vec![admin(), handler(put_tier)]);
    r.patch("/tiers/:tierId", vec![admin(), handler(patch_tier)]);
    r.delete("/tiers/:tierId", vec![admin(), handler(delete_tier)]);
    r.post("/providers", vec![admin(), handler(post_providers)]);
    r.post("/users/generate-key", vec![admin(), handler(post_generate_key)]);
    r.post("/keys", vec![handler(post_keys)]);
    r.get("/keys", vec![admin(), handler(get_keys)]);
    r.get("/api-keys", vec![admin(), handler(get_api_keys)]);
    r.post("/api-keys/revoke", vec![admin(), handler(post_revoke)]);
    r.post("/api-keys/reset-usage", vec![admin(), handler(post_reset_usage)]);
    r.post("/api-keys/settle-billing", vec![admin(), handler(post_settle_billing)]);
    r.post("/api-keys/mark-paid", vec![admin(), handler(post_settle_billing)]);
    r.post("/api-keys/update", vec![admin(), handler(post_update)]);
    r.post("/api-keys/rotate", vec![admin(), handler(post_rotate)]);
    r.get("/metrics/summary", vec![admin(), handler(get_metrics_summary)]);
    r.get("/metrics/fleet", vec![admin(), handler(get_metrics_fleet)]);
    r.get("/metrics/queues", vec![admin(), handler(get_metrics_queues)]);
    r.get("/metrics/providers", vec![admin(), handler(get_metrics_providers)]);
    r.get("/metrics/models", vec![admin(), handler(get_metrics_models)]);
    r.post("/models/refresh-provider-counts", vec![admin(), handler(post_refresh_provider_counts)]);
    r.get("/local-models", vec![admin(), handler(get_local_models)]);
    r.post("/local-models/load", vec![admin(), handler(post_local_load)]);
    r.post("/local-models/unload", vec![admin(), handler(post_local_unload)]);
    r.post("/local-models/rescan", vec![admin(), handler(post_local_rescan)]);
    r.get("/local-models/search", vec![admin(), handler(get_local_search)]);
    r.post("/local-models/pull", vec![admin(), handler(post_local_pull)]);
    r.get("/local-models/pulls", vec![admin(), handler(get_local_pulls)]);
    r.post("/local-models/pulls/cancel", vec![admin(), handler(post_local_pull_cancel)]);
    r.post("/local-models/remove", vec![admin(), handler(post_local_remove)]);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_key_identifier_is_pbkdf2_prefix_and_cached() {
        let id = derive_api_key_identifier("sk-test");
        let mut out = [0u8; 32];
        pbkdf2::pbkdf2_hmac::<Sha256>(b"sk-test", b"admin-api-key-summary", 100_000, &mut out);
        assert_eq!(id, hex::encode(out)[..12]);
        assert_eq!(derive_api_key_identifier("sk-test"), id);
    }

    #[test]
    fn selector_resolution_prefers_api_key_then_user_id() {
        let keys = json!({"k1": {"userId": "a"}, "k2": {"userId": "b"}, "k3": null});
        let m = keys.as_object().unwrap();
        assert_eq!(resolve_api_key_selector(m, &json!({"apiKey": "k2"})).unwrap().0, "k2");
        assert_eq!(resolve_api_key_selector(m, &json!({"apiKey": "nope", "userId": "a"})).unwrap().0, "k1");
        assert!(resolve_api_key_selector(m, &json!({"apiKey": "k3"})).is_none());
        assert!(resolve_api_key_selector(m, &json!({"userId": "c"})).is_none());
    }

    #[test]
    fn tier_usage_summary_counts_roles_and_samples() {
        let keys = json!({
            "k1": {"userId": "a", "role": "admin", "tier": "free"},
            "k2": {"userId": " ", "role": "user", "tier": "free"},
            "k3": {"userId": "c", "role": "user", "tier": "pro"},
            "k4": null,
        });
        assert_eq!(build_tier_usage_summary(&keys, "free"), json!({"assignedKeys": 2, "adminKeys": 1, "userKeys": 1, "sampleUserIds": ["a"]}));
    }

    #[test]
    fn unwrap_payload_only_unwraps_objects_with_the_field() {
        assert_eq!(unwrap_payload(json!({"tier": {"rps": 1}}), "tier"), json!({"rps": 1}));
        assert_eq!(unwrap_payload(json!({"rps": 1}), "tier"), json!({"rps": 1}));
        assert_eq!(unwrap_payload(json!([1]), "tier"), json!([1]));
    }

    #[test]
    fn role_tier_patch_and_unknown_tier() {
        let mut tiers = TiersFile::new();
        tiers.insert("free".into(), json!({"rps": 1}));
        assert_eq!(unknown_tier_in_payload(&tiers, &json!({"tier": "pro"})), Some("pro".into()));
        assert_eq!(unknown_tier_in_payload(&tiers, &json!({"tier": " free "})), None);
        assert_eq!(unknown_tier_in_payload(&tiers, &json!({"role": "user"})), None);
        let out = apply_role_tier(&json!({"role": "user", "tier": "free", "x": 1}), &json!({"role": "admin", "tier": ""}));
        assert_eq!(out, json!({"role": "admin", "tier": "free", "x": 1}));
    }

    #[test]
    fn js_key_matches_string_conversion() {
        assert_eq!(js_key(None), "undefined");
        assert_eq!(js_key(Some(&json!(2))), "2");
        assert_eq!(js_key(Some(&json!("x"))), "x");
    }
}
