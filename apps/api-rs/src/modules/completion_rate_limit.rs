//! Port of `apps/api/modules/completionRateLimit.ts`.
//!
//! Counts successful completions per API key: in Redis (shared by the fleet) when it is
//! available, otherwise in a process-local sliding-window store.
//!
//! Fixes:
//! - The TS awaited the module-level `redisReadyPromise`, which settles once (ready or
//!   20s timeout) and is instant afterwards. `db::redis_ready_promise()` starts a fresh
//!   20s wait on every call, so a straight port would stall every request for 20s while
//!   Redis is down. The wait now happens once per process (`STARTUP_REDIS_WAIT`) and
//!   later calls fall straight through to the local counters, as in the TS.

use once_cell::sync::Lazy;

use crate::modules::db;
use crate::modules::rate_limit::{evaluate_rate_limit_counts, increment_in_memory_rate_counts, read_in_memory_rate_counts, RateLimitDecision, RequestTimestampStore, TierRateLimits};
use crate::modules::rate_limit_redis::{increment_shared_rate_limit_counters, read_shared_rate_limit_counters, SharedRateCounts, SharedRateLimitIncrementOptions};
use crate::modules::redaction::hash_token;

pub const COMPLETION_RATE_LIMIT_KEY_PREFIX: &str = "api:completion-ratelimit:";

static LOCAL_COMPLETION_RATE_STORE: Lazy<RequestTimestampStore> = Lazy::new(RequestTimestampStore::new);
static STARTUP_REDIS_WAIT: tokio::sync::OnceCell<()> = tokio::sync::OnceCell::const_new();

/// `if (redis && redis.status !== 'ready' && redisReadyPromise) await redisReadyPromise` —
/// the underlying wait only ever happens once.
async fn await_redis_ready_once() {
    let Some(client) = db::redis() else { return };
    if client.is_ready() {
        return;
    }
    STARTUP_REDIS_WAIT
        .get_or_init(|| async {
            // Fall back to local completion counters if Redis is unavailable.
            let _ = db::redis_ready_promise().await;
        })
        .await;
}

/// The process-local store used when Redis is unavailable.
pub fn local_completion_rate_store() -> &'static RequestTimestampStore {
    &LOCAL_COMPLETION_RATE_STORE
}

/// `readCompletionRateLimitCounters(apiKey)`
pub async fn read_completion_rate_limit_counters(api_key: &str) -> SharedRateCounts {
    await_redis_ready_once().await;
    let client = db::redis();
    if let Some(shared) = read_shared_rate_limit_counters(client.as_deref(), COMPLETION_RATE_LIMIT_KEY_PREFIX, api_key).await {
        return shared;
    }
    read_in_memory_rate_counts(&LOCAL_COMPLETION_RATE_STORE, api_key, None).counts
}

/// `incrementCompletionRateLimitCounters(apiKey)`
pub async fn increment_completion_rate_limit_counters(api_key: &str) -> anyhow::Result<SharedRateCounts> {
    await_redis_ready_once().await;
    let client = db::redis();
    if let Some(shared) = increment_shared_rate_limit_counters(
        client.as_deref(),
        COMPLETION_RATE_LIMIT_KEY_PREFIX,
        api_key,
        Some(SharedRateLimitIncrementOptions { rps: true, rpm: true, rpd: true }),
    )
    .await
    {
        return Ok(shared);
    }
    Ok(increment_in_memory_rate_counts(&LOCAL_COMPLETION_RATE_STORE, api_key, None).counts)
}

/// `evaluateCompletionRateLimit(counts, limits, nowMs = Date.now())`
pub fn evaluate_completion_rate_limit(counts: &SharedRateCounts, limits: &TierRateLimits, now_ms: Option<i64>) -> RateLimitDecision {
    evaluate_rate_limit_counts(counts, limits, now_ms, None)
}

/// `logCompletionRateLimitIncrementFailure(apiKey, error)`
pub fn log_completion_rate_limit_increment_failure(api_key: &str, error: &dyn std::fmt::Display) {
    let key_id: String = hash_token(api_key).chars().take(12).collect();
    crate::log_warn!("[RateLimit] Failed to persist successful completion counters for key {key_id}: {error}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn local_fallback_counts() {
        // REDIS_URL is not set under test, so db::redis() is None and counters are local.
        if db::redis().is_some() {
            return;
        }
        let key = "completion-test-key";
        assert_eq!(read_completion_rate_limit_counters(key).await, SharedRateCounts::default());
        let c = increment_completion_rate_limit_counters(key).await.unwrap();
        assert_eq!(c, SharedRateCounts { rps: 1.0, rpm: 1.0, rpd: 1.0 });
        increment_completion_rate_limit_counters(key).await.unwrap();
        let c = read_completion_rate_limit_counters(key).await;
        assert_eq!(c, SharedRateCounts { rps: 2.0, rpm: 2.0, rpd: 2.0 });
        let d = evaluate_completion_rate_limit(&c, &TierRateLimits { rps: 2.0, rpm: 0.0, rpd: 0.0 }, Some(1_700_000_000_500));
        assert!(!d.allowed);
        assert_eq!(d.retry_after_seconds, Some(1));
        log_completion_rate_limit_increment_failure(key, &"boom");
    }
}
