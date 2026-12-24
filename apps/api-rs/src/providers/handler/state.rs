//! In-process scheduling state of the handler (API-key cooldowns, distributed
//! cooldown mirrors, per provider/model rate-limit windows, auth fast-skips, the Gemini
//! model negative cache) and the Redis-backed parts (`provider:cooldown:*`,
//! `provider:scheduler:*`, `provider:model-negative:*`).
//!
//! Each map sits behind its own `parking_lot::Mutex`; no lock is held across an
//! `.await` (Redis calls happen after the lock is released).

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;
use rand::Rng;
use serde_json::{json, Value};

use super::config::HandlerConfig;
use crate::modules::db::Redis;
use crate::modules::redaction::hash_token;
use crate::support::js::{js_number, js_number_opt, now_ms};

pub(crate) const PROVIDER_COOLDOWN_REDIS_PREFIX: &str = "provider:cooldown:";
pub(crate) const PROVIDER_DISTRIBUTED_BUCKET_REDIS_PREFIX: &str = "provider:scheduler:bucket:";
pub(crate) const PROVIDER_DISTRIBUTED_COOLDOWN_REDIS_PREFIX: &str = "provider:scheduler:cooldown:";
pub(crate) const PROVIDER_DISTRIBUTED_LEASE_REDIS_PREFIX: &str = "provider:scheduler:lease:";
pub(crate) const MODEL_NEGATIVE_CACHE_REDIS_PREFIX: &str = "provider:model-negative:";
pub(crate) const COOLDOWN_EVICTION_INTERVAL_MS: u64 = 5 * 60 * 1000;

pub(crate) const DISTRIBUTED_PROVIDER_BUCKET_LUA: &str = r#"
local bucket_key = KEYS[1]
local now_ms = tonumber(ARGV[1])
local capacity = tonumber(ARGV[2])
local refill_ms = tonumber(ARGV[3])
local ttl_ms = tonumber(ARGV[4])

local tokens = tonumber(redis.call('HGET', bucket_key, 'tokens'))
local ts = tonumber(redis.call('HGET', bucket_key, 'ts'))

if not tokens then tokens = capacity end
if not ts then ts = now_ms end

if refill_ms and refill_ms > 0 then
  local elapsed = math.max(0, now_ms - ts)
  if elapsed > 0 then
    local refill = elapsed / refill_ms
    tokens = math.min(capacity, tokens + refill)
    ts = now_ms
  end
end

if tokens >= 1 then
  tokens = tokens - 1
  redis.call('HSET', bucket_key, 'tokens', tostring(tokens), 'ts', tostring(ts))
  redis.call('PEXPIRE', bucket_key, ttl_ms)
  return {1, 0}
end

local wait_ms = ttl_ms
if refill_ms and refill_ms > 0 then
  wait_ms = math.ceil((1 - tokens) * refill_ms)
end

redis.call('HSET', bucket_key, 'tokens', tostring(tokens), 'ts', tostring(ts))
redis.call('PEXPIRE', bucket_key, ttl_ms)
return {0, wait_ms}
"#;

/// `ModelNegativeCacheEntry` (family is always `gemini`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ModelNegativeCacheEntry {
    pub model_id: String,
    /// `rate_limit` | `model_not_found`
    pub reason: &'static str,
    /// 429 | 404
    pub status_code: u16,
    /// `GEMINI_MODEL_RATE_LIMITED` | `model_not_found`
    pub code: &'static str,
    pub message: String,
    pub retry_after_ms: Option<f64>,
    pub expires_at: i64,
}

impl ModelNegativeCacheEntry {
    fn to_json(&self) -> Value {
        let mut v = json!({
            "family": "gemini",
            "modelId": self.model_id,
            "reason": self.reason,
            "statusCode": self.status_code,
            "code": self.code,
            "message": self.message,
        });
        if let Some(r) = self.retry_after_ms {
            v["retryAfterMs"] = crate::modules::request_queue::json_num(r);
        }
        v["expiresAt"] = json!(self.expires_at);
        v
    }
}

/// Rate descriptor of the distributed token bucket.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RateDescriptor {
    pub capacity: f64,
    pub refill_ms: f64,
    pub ttl_ms: f64,
}

/// Wait computed from the local rate-limit window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RateLimitWait {
    pub wait_ms: f64,
    pub early_wake_ms: Option<f64>,
}

/// Result of `acquireDistributedProviderPermit`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Permit {
    pub allowed: bool,
    pub wait_ms: f64,
}

pub(crate) struct HandlerState {
    cfg: Arc<HandlerConfig>,
    redis: Option<Arc<Redis>>,
    /// `providerCooldowns`: `hash(apiKey)::model` -> until (also read by provider id in
    /// the failure-signal check, as the TS did).
    pub(crate) provider_cooldowns: Mutex<HashMap<String, i64>>,
    pub(crate) provider_distributed_cooldowns: Mutex<HashMap<String, i64>>,
    pub(crate) provider_rate_limit_starts: Mutex<HashMap<String, i64>>,
    pub(crate) provider_rate_limit_windows: Mutex<HashMap<String, Vec<i64>>>,
    pub(crate) provider_fast_skips: Mutex<HashMap<String, i64>>,
    pub(crate) model_negative_caches: Mutex<HashMap<String, ModelNegativeCacheEntry>>,
}

/// Drop expired entries (by the value) and then the oldest beyond `max`.
fn trim_by_value(map: &mut HashMap<String, i64>, max: usize) -> usize {
    if map.len() <= max {
        return 0;
    }
    let excess = map.len() - max;
    let mut entries: Vec<(i64, String)> = map.iter().map(|(k, v)| (*v, k.clone())).collect();
    entries.sort_by_key(|(v, _)| *v);
    for (_, k) in entries.into_iter().take(excess) {
        map.remove(&k);
    }
    excess
}

impl HandlerState {
    pub(crate) fn new(cfg: Arc<HandlerConfig>, redis: Option<Arc<Redis>>) -> HandlerState {
        HandlerState {
            cfg,
            redis,
            provider_cooldowns: Mutex::new(HashMap::new()),
            provider_distributed_cooldowns: Mutex::new(HashMap::new()),
            provider_rate_limit_starts: Mutex::new(HashMap::new()),
            provider_rate_limit_windows: Mutex::new(HashMap::new()),
            provider_fast_skips: Mutex::new(HashMap::new()),
            model_negative_caches: Mutex::new(HashMap::new()),
        }
    }

    /// `redis && redis.status === 'ready'`
    fn redis(&self) -> Option<&Arc<Redis>> {
        self.redis.as_ref().filter(|r| r.is_ready())
    }

    // ------------------------------------------------------------------
    // Eviction
    // ------------------------------------------------------------------

    /// One pass of the periodic eviction (`_cooldownEvictionTimer`).
    pub(crate) fn evict_expired(&self) -> usize {
        let now = now_ms();
        let ttl = self.cfg.provider_rate_limit_tracking_ttl_ms;
        let max = self.cfg.provider_cache_max_entries;
        let mut evicted = 0usize;
        for map in [&self.provider_cooldowns, &self.provider_distributed_cooldowns, &self.provider_fast_skips] {
            let mut m = map.lock();
            let before = m.len();
            m.retain(|_, until| *until > now);
            evicted += before - m.len();
            evicted += trim_by_value(&mut m, max);
        }
        {
            let mut m = self.provider_rate_limit_starts.lock();
            let before = m.len();
            m.retain(|_, started| ((now - *started) as f64) < ttl);
            evicted += before - m.len();
            evicted += trim_by_value(&mut m, max);
        }
        let windows_len;
        {
            let mut m = self.provider_rate_limit_windows.lock();
            let before = m.len();
            m.retain(|_, ts| {
                ts.retain(|t| ((now - *t) as f64) < ttl);
                !ts.is_empty()
            });
            evicted += before - m.len();
            if m.len() > max {
                let mut entries: Vec<(i64, String)> = m.iter().map(|(k, v)| (v.last().copied().unwrap_or(0), k.clone())).collect();
                entries.sort_by_key(|(v, _)| *v);
                let excess = m.len() - max;
                for (_, k) in entries.into_iter().take(excess) {
                    m.remove(&k);
                }
                evicted += excess;
            }
            windows_len = m.len();
        }
        let negative_len;
        {
            let mut m = self.model_negative_caches.lock();
            let before = m.len();
            m.retain(|_, e| e.expires_at > now);
            evicted += before - m.len();
            if m.len() > max {
                let mut entries: Vec<(i64, String)> = m.iter().map(|(k, v)| (v.expires_at, k.clone())).collect();
                entries.sort_by_key(|(v, _)| *v);
                let excess = m.len() - max;
                for (_, k) in entries.into_iter().take(excess) {
                    m.remove(&k);
                }
                evicted += excess;
            }
            negative_len = m.len();
        }
        if evicted > 0 {
            tracing::info!(
                "[CooldownEviction] Swept {evicted} expired cooldown/rate-limit entries. Remaining cooldowns={}, rateWindows={windows_len}, modelNegativeCaches={negative_len}",
                self.provider_cooldowns.lock().len()
            );
        }
        evicted
    }

    // ------------------------------------------------------------------
    // Keys
    // ------------------------------------------------------------------

    fn cooldown_redis_key(key: &str) -> String {
        format!("{PROVIDER_COOLDOWN_REDIS_PREFIX}{}", hash_token(key))
    }

    fn negative_identity(model_id: &str) -> String {
        format!("gemini::{}", model_id.to_lowercase())
    }

    fn negative_redis_key(model_id: &str) -> String {
        format!("{MODEL_NEGATIVE_CACHE_REDIS_PREFIX}{}", hash_token(&Self::negative_identity(model_id)))
    }

    /// Key of the in-process cooldown map. The TS used the PBKDF2 `hashToken` here; the
    /// local map only needs a stable non-reversible id, so a SHA-256 prefix avoids a
    /// PBKDF2 run per candidate on a cold cache. Redis keys still use `hashToken`.
    fn cooldown_key(api_key: &str, model_id: &str) -> String {
        use sha2::Digest;
        format!("{}::{}", hex::encode(&sha2::Sha256::digest(api_key.as_bytes())[..16]), model_id.to_lowercase())
    }

    pub(crate) fn rate_limit_key(provider_id: &str, model_id: &str) -> String {
        format!("{provider_id}::{}", model_id.to_lowercase())
    }

    fn distributed_identity(provider_id: &str, model_id: &str) -> String {
        format!("{}::{}", provider_id.to_lowercase(), model_id.to_lowercase())
    }

    pub(crate) fn distributed_bucket_key(provider_id: &str, model_id: &str) -> String {
        format!("{PROVIDER_DISTRIBUTED_BUCKET_REDIS_PREFIX}{}", hash_token(&Self::distributed_identity(provider_id, model_id)))
    }

    fn distributed_cooldown_key(provider_id: &str, model_id: &str) -> String {
        format!("{PROVIDER_DISTRIBUTED_COOLDOWN_REDIS_PREFIX}{}", hash_token(&Self::distributed_identity(provider_id, model_id)))
    }

    fn distributed_lease_key(provider_id: &str, model_id: &str) -> String {
        format!("{PROVIDER_DISTRIBUTED_LEASE_REDIS_PREFIX}{}", hash_token(&Self::distributed_identity(provider_id, model_id)))
    }

    // ------------------------------------------------------------------
    // Gemini model negative cache
    // ------------------------------------------------------------------

    pub(crate) async fn get_model_negative_cache_entry(&self, model_id: &str) -> Option<ModelNegativeCacheEntry> {
        let identity = Self::negative_identity(model_id);
        let now = now_ms();
        {
            let mut m = self.model_negative_caches.lock();
            if let Some(cached) = m.get(&identity) {
                if cached.expires_at > now {
                    let mut e = cached.clone();
                    e.model_id = e.model_id.to_lowercase();
                    return Some(e);
                }
                m.remove(&identity);
            }
        }
        let redis = self.redis()?;
        let raw = redis.get(&Self::negative_redis_key(model_id)).await.ok()??;
        let parsed: Value = serde_json::from_str(&raw).ok()?;
        let expires_at = {
            let v = parsed.get("expiresAt");
            let n = if crate::support::js::truthy(v) { js_number_opt(v) } else { 0.0 };
            if !n.is_finite() || n <= now as f64 {
                return None;
            }
            n as i64
        };
        let is_not_found = parsed.get("reason").and_then(Value::as_str) == Some("model_not_found");
        let message = parsed.get("message").filter(|v| crate::support::js::truthy(Some(v))).map(crate::support::js::js_string).unwrap_or_default();
        let message = if message.trim().is_empty() { "Gemini model temporarily unavailable.".to_string() } else { message.trim().to_string() };
        let retry_after_ms = parsed.get("retryAfterMs").and_then(Value::as_f64).filter(|r| r.is_finite() && *r > 0.0).map(|r| r.ceil().max(1.0));
        let model = parsed.get("modelId").filter(|v| crate::support::js::truthy(Some(v))).map(crate::support::js::js_string).unwrap_or_else(|| model_id.to_string());
        let entry = ModelNegativeCacheEntry {
            model_id: model.to_lowercase(),
            reason: if is_not_found { "model_not_found" } else { "rate_limit" },
            status_code: if parsed.get("statusCode").map(js_number) == Some(404.0) && parsed.get("statusCode").is_some_and(Value::is_number) { 404 } else { 429 },
            code: if parsed.get("code").and_then(Value::as_str) == Some("model_not_found") { "model_not_found" } else { "GEMINI_MODEL_RATE_LIMITED" },
            message,
            retry_after_ms,
            expires_at,
        };
        self.model_negative_caches.lock().insert(identity, entry.clone());
        Some(entry)
    }

    pub(crate) async fn set_model_negative_cache_entry(&self, mut entry: ModelNegativeCacheEntry, ttl_ms: f64) {
        if !ttl_ms.is_finite() || ttl_ms <= 0.0 {
            return;
        }
        let ttl = ttl_ms.ceil().max(1.0) as i64;
        entry.model_id = entry.model_id.to_lowercase();
        entry.expires_at = now_ms() + ttl;
        let identity = Self::negative_identity(&entry.model_id);
        self.model_negative_caches.lock().insert(identity, entry.clone());
        let Some(redis) = self.redis() else { return };
        let payload = entry.to_json().to_string();
        let _ = redis.set(&Self::negative_redis_key(&entry.model_id), &payload, &["PX", &ttl.to_string()]).await;
    }

    pub(crate) async fn clear_model_negative_cache_entry(&self, model_id: &str) {
        self.model_negative_caches.lock().remove(&Self::negative_identity(model_id));
        let Some(redis) = self.redis() else { return };
        let key = Self::negative_redis_key(model_id);
        let _ = redis.del(&[key.as_str()]).await;
    }

    // ------------------------------------------------------------------
    // Fast skips
    // ------------------------------------------------------------------

    pub(crate) fn get_provider_fast_skip_remaining_ms(&self, provider_id: &str) -> Option<f64> {
        let mut m = self.provider_fast_skips.lock();
        let expires_at = *m.get(provider_id)?;
        if expires_at == 0 {
            return None;
        }
        let remaining = expires_at - now_ms();
        if remaining <= 0 {
            m.remove(provider_id);
            return None;
        }
        Some(remaining as f64)
    }

    pub(crate) fn mark_provider_fast_skip(&self, provider_id: &str, reason: Option<&str>, ttl_ms: Option<f64>) {
        let ttl = ttl_ms.unwrap_or(self.cfg.provider_auth_failure_fast_skip_ms);
        if provider_id.is_empty() || !ttl.is_finite() || ttl <= 0.0 {
            return;
        }
        let next = now_ms() + ttl.ceil().max(1.0) as i64;
        {
            let mut m = self.provider_fast_skips.lock();
            if m.get(provider_id).copied().unwrap_or(0) >= next {
                return;
            }
            m.insert(provider_id.to_string(), next);
        }
        let suffix = match reason.filter(|r| !r.is_empty()) {
            Some(r) => {
                let clean = crate::modules::error_logger::sanitize_provider_error_text(r);
                format!(" ({})", crate::modules::token_estimation::js_slice_prefix(&clean, 200))
            }
            None => String::new(),
        };
        tracing::warn!("[ProviderFastSkip] Temporarily skipping {provider_id} for {}s{suffix}", crate::support::js::js_round(ttl / 1000.0));
    }

    pub(crate) fn clear_provider_fast_skip(&self, provider_id: &str) {
        if provider_id.is_empty() {
            return;
        }
        self.provider_fast_skips.lock().remove(provider_id);
    }

    // ------------------------------------------------------------------
    // Local rate-limit window
    // ------------------------------------------------------------------

    pub(crate) fn is_shared_rate_limit_provider(provider_id: &str) -> bool {
        let normalized = provider_id.to_lowercase();
        if normalized.is_empty() {
            return true;
        }
        !(normalized.contains("ollama") || normalized.contains("mock") || normalized.contains("local"))
    }

    pub(crate) fn get_effective_window_budget(&self, provider_id: &str, rate_limit_requests: f64) -> f64 {
        let raw_budget = rate_limit_requests.floor().max(1.0);
        if !Self::is_shared_rate_limit_provider(provider_id) {
            return raw_budget;
        }
        let scaled = (raw_budget * self.cfg.shared_provider_window_safety_ratio).floor().max(1.0);
        let reserved = (raw_budget - self.cfg.shared_provider_window_request_reserve.min((raw_budget - 1.0).max(0.0))).max(1.0);
        scaled.min(reserved).max(1.0)
    }

    pub(crate) fn resolve_distributed_provider_rate_descriptor(&self, provider_id: &str, model_stats: Option<&Value>) -> Option<RateDescriptor> {
        let get = |k: &str| js_number_opt(model_stats.and_then(|m| m.get(k)));
        let rps = get("rate_limit_rps");
        let requests = get("rate_limit_requests");
        let window_ms = get("rate_limit_window_ms");
        let has_rps = rps.is_finite() && rps > 0.0;
        let has_window = requests.is_finite() && requests > 0.0 && window_ms.is_finite() && window_ms > 0.0;
        if !has_rps && !has_window {
            return None;
        }
        if has_window {
            let capacity = self.get_effective_window_budget(provider_id, requests);
            let refill_ms = (window_ms / capacity.max(1.0)).ceil().max(1.0);
            let ttl_ms = (window_ms * 2.0).ceil().max(60_000.0);
            return Some(RateDescriptor { capacity, refill_ms, ttl_ms });
        }
        let safe_rps = rps.max(0.001);
        let shared_capacity = if Self::is_shared_rate_limit_provider(provider_id) {
            (safe_rps * self.cfg.shared_provider_window_safety_ratio).floor().max(1.0)
        } else {
            safe_rps.floor().max(1.0)
        };
        let capacity = shared_capacity.max(1.0);
        let refill_ms = (1000.0 / safe_rps).ceil().max(1.0);
        let ttl_ms = (capacity * refill_ms * 8.0).max(60_000.0);
        Some(RateDescriptor { capacity, refill_ms, ttl_ms })
    }

    fn prune_window_locked(windows: &mut HashMap<String, Vec<i64>>, key: &str, window_ms: f64, now: i64) -> Vec<i64> {
        if !window_ms.is_finite() || window_ms <= 0.0 {
            return Vec::new();
        }
        let Some(entries) = windows.get_mut(key) else { return Vec::new() };
        if entries.is_empty() {
            return Vec::new();
        }
        entries.retain(|t| ((now - *t) as f64) < window_ms);
        let active = entries.clone();
        if active.is_empty() {
            windows.remove(key);
        }
        active
    }

    pub(crate) fn get_provider_rate_limit_wait_ms(
        &self,
        provider_id: &str,
        model_id: &str,
        rate_limit_rps: Option<f64>,
        rate_limit_requests: Option<f64>,
        rate_limit_window_ms: Option<f64>,
    ) -> RateLimitWait {
        let pos = |v: Option<f64>| v.filter(|x| x.is_finite() && *x > 0.0);
        let rps = pos(rate_limit_rps);
        let window = match (pos(rate_limit_requests), pos(rate_limit_window_ms)) {
            (Some(r), Some(w)) => Some((r, w)),
            _ => None,
        };
        if rps.is_none() && window.is_none() {
            return RateLimitWait { wait_ms: 0.0, early_wake_ms: None };
        }
        let key = Self::rate_limit_key(provider_id, model_id);
        let now = now_ms();
        let mut raw_wait = 0f64;
        if let Some(rps) = rps {
            let interval = (1000.0 / rps.max(0.001)).floor().max(1.0);
            if let Some(last) = self.provider_rate_limit_starts.lock().get(&key).copied().filter(|l| *l != 0) {
                raw_wait = raw_wait.max(last as f64 + interval - now as f64);
            }
        }
        if let Some((requests, window_ms)) = window {
            let allowed = self.get_effective_window_budget(provider_id, requests);
            let window_ms = window_ms.ceil().max(1.0);
            let active = Self::prune_window_locked(&mut self.provider_rate_limit_windows.lock(), &key, window_ms, now);
            if active.len() as f64 >= allowed {
                let release_index = (active.len() as f64 - allowed).max(0.0) as usize;
                raw_wait = raw_wait.max(active[release_index] as f64 + window_ms - now as f64);
            }
        }
        if raw_wait <= 0.0 {
            return RateLimitWait { wait_ms: 0.0, early_wake_ms: None };
        }
        let capped = raw_wait.min(self.cfg.rate_limit_wait_max_ms);
        let configured_early = if Self::is_shared_rate_limit_provider(provider_id) { 0.0 } else { self.cfg.provider_rate_limit_wake_early_ms.max(0.0) };
        let early = (capped - 1.0).max(0.0).min(configured_early);
        RateLimitWait { wait_ms: capped, early_wake_ms: Some(early) }
    }

    pub(crate) fn mark_provider_rate_limit_start(&self, provider_id: &str, model_id: &str) {
        let key = Self::rate_limit_key(provider_id, model_id);
        let now = now_ms();
        self.provider_rate_limit_starts.lock().insert(key.clone(), now);
        let mut windows = self.provider_rate_limit_windows.lock();
        let ts = windows.entry(key).or_default();
        ts.push(now);
        if ts.len() > 2048 {
            let excess = ts.len() - 2048;
            ts.drain(0..excess);
        }
    }

    pub(crate) fn estimate_rate_limit_requests_from_burst(&self, provider_id: &str, model_id: &str, cooldown_ms: f64) -> Option<f64> {
        if !cooldown_ms.is_finite() || cooldown_ms <= 0.0 {
            return None;
        }
        let key = Self::rate_limit_key(provider_id, model_id);
        let recent: Vec<i64> = {
            let windows = self.provider_rate_limit_windows.lock();
            let ts = windows.get(&key)?;
            if ts.len() <= 1 {
                return None;
            }
            let horizon = (cooldown_ms * 6.0).ceil().max(60_000.0);
            let cutoff = now_ms() as f64 - horizon;
            ts.iter().copied().filter(|t| *t as f64 >= cutoff).collect()
        };
        if recent.len() <= 1 {
            return None;
        }
        let burst_gap = if Self::is_shared_rate_limit_provider(provider_id) {
            self.cfg.shared_provider_burst_gap_ms.min((cooldown_ms * 0.1).ceil().max(1000.0))
        } else {
            10_000f64.min((cooldown_ms * 0.25).ceil().max(1000.0))
        };
        let mut burst = 1u64;
        for i in (1..recent.len()).rev() {
            if (recent[i] - recent[i - 1]) as f64 > burst_gap {
                break;
            }
            burst += 1;
        }
        Some((burst as f64 - 1.0).max(1.0))
    }

    pub(crate) fn normalize_retry_after_cooldown_ms(&self, provider_id: &str, retry_after_ms: Option<f64>) -> Option<f64> {
        let r = retry_after_ms.filter(|r| r.is_finite() && *r > 0.0)?;
        let base = r.ceil().max(1.0);
        if !Self::is_shared_rate_limit_provider(provider_id) {
            return Some(base);
        }
        Some(base + self.cfg.shared_provider_retry_after_safety_ms)
    }

    pub(crate) fn resolve_provider_cooldown_ms(&self, provider_id: &str, model_stats: Option<&Value>, retry_after_ms: Option<f64>) -> Option<f64> {
        if let Some(explicit) = self.normalize_retry_after_cooldown_ms(provider_id, retry_after_ms).filter(|e| *e > 0.0) {
            return Some(explicit);
        }
        let num_or0 = |k: &str| match model_stats.and_then(|m| m.get(k)) {
            None | Some(Value::Null) => 0.0,
            Some(v) => js_number(v),
        };
        let window_ms = num_or0("rate_limit_window_ms");
        if window_ms.is_finite() && window_ms > 0.0 {
            let bounded = self.cfg.provider_cooldown_ms.min(window_ms.ceil()).max(1_000.0);
            return Some(if Self::is_shared_rate_limit_provider(provider_id) { bounded + self.cfg.shared_provider_retry_after_safety_ms } else { bounded });
        }
        let rps = num_or0("rate_limit_rps");
        if rps.is_finite() && rps > 0.0 {
            let per_request = (1_000.0 / rps).ceil().max(1_000.0);
            return Some(self.cfg.provider_cooldown_ms.min(per_request));
        }
        None
    }

    // ------------------------------------------------------------------
    // API-key cooldowns
    // ------------------------------------------------------------------

    pub(crate) async fn get_api_key_cooldown_ms_for_model(&self, api_key: &str, model_id: &str) -> Option<f64> {
        if api_key.is_empty() || self.cfg.provider_cooldown_ms <= 0.0 {
            return None;
        }
        let key = Self::cooldown_key(api_key, model_id);
        let now = now_ms();
        {
            let mut m = self.provider_cooldowns.lock();
            if let Some(until) = m.get(&key).copied().filter(|u| *u != 0) {
                let remaining = until - now;
                if remaining > 0 {
                    return Some(remaining as f64);
                }
                m.remove(&key);
            }
        }
        let redis = self.redis()?;
        let ttl = redis.pttl(&Self::cooldown_redis_key(&format!("{api_key}::{model_id}"))).await.ok()?;
        if ttl > 0 {
            self.provider_cooldowns.lock().insert(key, now + ttl);
            return Some(ttl as f64);
        }
        None
    }

    pub(crate) async fn is_api_key_cooling_down_for_model(&self, api_key: &str, model_id: &str) -> bool {
        self.get_api_key_cooldown_ms_for_model(api_key, model_id).await.is_some()
    }

    pub(crate) async fn set_api_key_cooldown_for_model(&self, api_key: &str, model_id: &str, override_ms: Option<f64>) {
        let cooldown = match override_ms.filter(|o| o.is_finite() && *o > 0.0) {
            Some(o) => o.ceil().max(1.0),
            None => self.cfg.provider_cooldown_ms,
        };
        if api_key.is_empty() || cooldown <= 0.0 {
            return;
        }
        let key = Self::cooldown_key(api_key, model_id);
        self.provider_cooldowns.lock().insert(key, now_ms() + cooldown as i64);
        let Some(redis) = self.redis() else { return };
        let _ = redis.set(&Self::cooldown_redis_key(&format!("{api_key}::{model_id}")), "1", &["PX", &(cooldown as i64).to_string()]).await;
    }

    /// Whether `providerCooldowns` holds a live entry under the provider id.
    pub(crate) fn provider_cooldown_until(&self, provider_id: &str) -> i64 {
        self.provider_cooldowns.lock().get(provider_id).copied().unwrap_or(0)
    }

    pub(crate) fn provider_fast_skip_until(&self, provider_id: &str) -> i64 {
        self.provider_fast_skips.lock().get(provider_id).copied().unwrap_or(0)
    }

    // ------------------------------------------------------------------
    // Distributed scheduler
    // ------------------------------------------------------------------

    pub(crate) async fn get_distributed_provider_cooldown_ms(&self, provider_id: &str, model_id: &str) -> Option<f64> {
        if !self.cfg.provider_distributed_scheduler_enabled || !Self::is_shared_rate_limit_provider(provider_id) {
            return None;
        }
        let key = Self::distributed_identity(provider_id, model_id);
        let now = now_ms();
        {
            let mut m = self.provider_distributed_cooldowns.lock();
            if let Some(until) = m.get(&key).copied().filter(|u| *u != 0) {
                let remaining = until - now;
                if remaining > 0 {
                    return Some(remaining as f64);
                }
                m.remove(&key);
            }
        }
        let redis = self.redis()?;
        let ttl = redis.pttl(&Self::distributed_cooldown_key(provider_id, model_id)).await.ok()?;
        if ttl > 0 {
            self.provider_distributed_cooldowns.lock().insert(key, now + ttl);
            return Some(ttl as f64);
        }
        None
    }

    pub(crate) async fn set_distributed_provider_cooldown(&self, provider_id: &str, model_id: &str, override_ms: Option<f64>) {
        if !self.cfg.provider_distributed_scheduler_enabled || !Self::is_shared_rate_limit_provider(provider_id) {
            return;
        }
        let cooldown = match override_ms.filter(|o| o.is_finite() && *o > 0.0) {
            Some(o) => o.ceil().max(1.0),
            None => self.cfg.provider_cooldown_ms,
        };
        if cooldown <= 0.0 {
            return;
        }
        let key = Self::distributed_identity(provider_id, model_id);
        self.provider_distributed_cooldowns.lock().insert(key, now_ms() + cooldown as i64);
        let Some(redis) = self.redis() else { return };
        let _ = redis.set(&Self::distributed_cooldown_key(provider_id, model_id), "1", &["PX", &(cooldown as i64).to_string()]).await;
    }

    pub(crate) async fn acquire_distributed_provider_permit(&self, provider_id: &str, model_id: &str, model_stats: Option<&Value>) -> Permit {
        let allow = Permit { allowed: true, wait_ms: 0.0 };
        if !self.cfg.provider_distributed_scheduler_enabled || !Self::is_shared_rate_limit_provider(provider_id) {
            return allow;
        }
        let Some(redis) = self.redis() else { return allow };
        let Some(descriptor) = self.resolve_distributed_provider_rate_descriptor(provider_id, model_stats) else {
            let lease_ms = self.cfg.provider_distributed_lease_ms.max(100.0) as i64;
            let lease_key = Self::distributed_lease_key(provider_id, model_id);
            let suffix: String = {
                let mut rng = rand::thread_rng();
                (0..6).map(|_| std::char::from_digit(rng.gen_range(0..36), 36).unwrap_or('0')).collect()
            };
            let token = format!("{}:{}:{suffix}", std::process::id(), now_ms());
            return match redis.set(&lease_key, &token, &["PX", &lease_ms.to_string(), "NX"]).await {
                Ok(Some(ok)) if ok == "OK" => allow,
                Ok(_) => match redis.pttl(&lease_key).await {
                    Ok(ttl) => Permit { allowed: false, wait_ms: if ttl > 0 { ttl as f64 } else { lease_ms as f64 } },
                    Err(_) => allow,
                },
                Err(_) => allow,
            };
        };
        let args = vec![
            now_ms().to_string(),
            crate::support::js::js_number_to_string(descriptor.capacity),
            crate::support::js::js_number_to_string(descriptor.refill_ms),
            crate::support::js::js_number_to_string(descriptor.ttl_ms),
        ];
        match redis.eval(DISTRIBUTED_PROVIDER_BUCKET_LUA, &[Self::distributed_bucket_key(provider_id, model_id)], &args).await {
            Ok(result) => {
                let parts = match crate::modules::db::redis_value_to_json(&result) {
                    Value::Array(a) => a,
                    _ => Vec::new(),
                };
                let first = parts.first().map(js_number).unwrap_or(1.0);
                let wait = parts.get(1).map(js_number).unwrap_or(0.0);
                Permit { allowed: first == 1.0, wait_ms: if wait.is_nan() { 0.0 } else { wait.max(0.0) } }
            }
            Err(_) => allow,
        }
    }
}

/// `isZeroQuotaError(error)`
pub(crate) fn is_zero_quota_error(message_lower: &str) -> bool {
    if message_lower.is_empty() || !message_lower.contains("limit: 0") {
        return false;
    }
    message_lower.contains("free_tier") || message_lower.contains("free tier") || message_lower.contains("quota exceeded")
}

/// `smoothPositiveInteger(previousValue, nextValue)`
pub(crate) fn smooth_positive_integer(previous: Option<f64>, next: f64) -> f64 {
    let next = crate::support::js::js_round(next).max(1.0);
    match previous.filter(|p| p.is_finite() && *p > 0.0) {
        None => next,
        Some(p) => crate::support::js::js_round((p + next) / 2.0).max(1.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> HandlerState {
        HandlerState::new(Arc::new(HandlerConfig::from_env()), None)
    }

    #[test]
    fn shared_provider_detection() {
        assert!(HandlerState::is_shared_rate_limit_provider("openai-1"));
        assert!(HandlerState::is_shared_rate_limit_provider(""));
        assert!(!HandlerState::is_shared_rate_limit_provider("ollama-x"));
        assert!(!HandlerState::is_shared_rate_limit_provider("Local-1"));
        assert!(!HandlerState::is_shared_rate_limit_provider("openai-mock"));
    }

    #[test]
    fn window_budget_and_descriptor() {
        let s = state();
        assert_eq!(s.get_effective_window_budget("openai", 10.0), 8.0);
        assert_eq!(s.get_effective_window_budget("mock", 10.0), 10.0);
        assert_eq!(s.get_effective_window_budget("openai", 1.0), 1.0);
        let d = s.resolve_distributed_provider_rate_descriptor("openai", Some(&json!({"rate_limit_requests": 10, "rate_limit_window_ms": 60000}))).unwrap();
        assert_eq!(d, RateDescriptor { capacity: 8.0, refill_ms: 7500.0, ttl_ms: 120000.0 });
        let d = s.resolve_distributed_provider_rate_descriptor("openai", Some(&json!({"rate_limit_rps": 2}))).unwrap();
        assert_eq!(d, RateDescriptor { capacity: 1.0, refill_ms: 500.0, ttl_ms: 60000.0 });
        assert!(s.resolve_distributed_provider_rate_descriptor("openai", Some(&json!({}))).is_none());
    }

    #[test]
    fn rate_limit_window_wait() {
        let s = state();
        for _ in 0..3 {
            s.mark_provider_rate_limit_start("local-a", "m");
        }
        let w = s.get_provider_rate_limit_wait_ms("local-a", "m", None, Some(3.0), Some(60_000.0));
        assert!(w.wait_ms > 59_000.0 && w.wait_ms <= 60_000.0);
        assert_eq!(w.early_wake_ms, Some(2000.0));
        let w = s.get_provider_rate_limit_wait_ms("local-a", "m", None, Some(4.0), Some(60_000.0));
        assert_eq!(w.wait_ms, 0.0);
        let w = s.get_provider_rate_limit_wait_ms("local-a", "m", Some(1.0), None, None);
        assert!(w.wait_ms > 900.0);
        assert_eq!(s.estimate_rate_limit_requests_from_burst("local-a", "m", 10_000.0), Some(2.0));
    }

    #[test]
    fn cooldown_resolution() {
        let s = state();
        assert_eq!(s.resolve_provider_cooldown_ms("openai", None, Some(1000.0)), Some(1350.0));
        assert_eq!(s.resolve_provider_cooldown_ms("mock", None, Some(1000.4)), Some(1001.0));
        assert_eq!(s.resolve_provider_cooldown_ms("openai", Some(&json!({"rate_limit_window_ms": 500})), None), Some(1350.0));
        assert_eq!(s.resolve_provider_cooldown_ms("openai", Some(&json!({"rate_limit_rps": 0.5})), None), Some(2000.0));
        assert_eq!(s.resolve_provider_cooldown_ms("openai", Some(&json!({})), None), None);
        assert_eq!(smooth_positive_integer(None, 4.4), 4.0);
        assert_eq!(smooth_positive_integer(Some(10.0), 5.0), 8.0);
        assert!(is_zero_quota_error("quota exceeded ... limit: 0"));
        assert!(!is_zero_quota_error("limit: 0"));
    }

    #[tokio::test]
    async fn fast_skip_and_cooldowns() {
        let s = state();
        s.mark_provider_fast_skip("p1", Some("key sk-abcdefghijklmnop"), None);
        assert!(s.get_provider_fast_skip_remaining_ms("p1").unwrap() > 0.0);
        s.clear_provider_fast_skip("p1");
        assert!(s.get_provider_fast_skip_remaining_ms("p1").is_none());
        s.set_api_key_cooldown_for_model("k", "M", Some(5_000.0)).await;
        assert!(s.is_api_key_cooling_down_for_model("k", "m").await);
        let r = s.get_api_key_cooldown_ms_for_model("k", "m").await.unwrap();
        assert!(r > 4_000.0 && r <= 5_000.0);
        s.set_distributed_provider_cooldown("p", "m", Some(3000.0)).await;
        assert!(s.get_distributed_provider_cooldown_ms("p", "m").await.is_some());
        assert!(s.get_distributed_provider_cooldown_ms("mock-p", "m").await.is_none());
        let p = s.acquire_distributed_provider_permit("p", "m", None).await;
        assert!(p.allowed);
    }

    #[tokio::test]
    async fn negative_cache_local() {
        let s = state();
        s.set_model_negative_cache_entry(
            ModelNegativeCacheEntry {
                model_id: "Gemini-X".into(),
                reason: "model_not_found",
                status_code: 404,
                code: "model_not_found",
                message: "gone".into(),
                retry_after_ms: None,
                expires_at: 0,
            },
            10_000.0,
        )
        .await;
        let e = s.get_model_negative_cache_entry("gemini-x").await.unwrap();
        assert_eq!(e.model_id, "gemini-x");
        s.clear_model_negative_cache_entry("gemini-x").await;
        assert!(s.get_model_negative_cache_entry("gemini-x").await.is_none());
        assert_eq!(s.evict_expired(), 0);
    }
}
