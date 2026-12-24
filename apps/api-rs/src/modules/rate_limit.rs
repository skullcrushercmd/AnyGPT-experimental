//! Port of `apps/api/modules/rateLimit.ts`.
//!
//! Sliding-window rate-limit math (rps / rpm / rpd) over per-key request timestamps,
//! plus the Retry-After calculation shared by the in-memory and Redis-backed paths.
//!
//! Fixes:
//! - The TS store was a plain object of timestamp arrays: a key was only pruned when
//!   that same key was seen again, so keys that stopped sending (e.g. one-off client
//!   IPs for the IP limiter) kept up to a day of timestamps forever. The Rust store
//!   sweeps keys whose newest timestamp left the day window (at most once a minute,
//!   amortised over calls), so memory is bounded by the active key set.
//! - Every check filtered the whole day of timestamps three times (O(n) per request;
//!   with an rpd of millions that is a CPU DoS). Timestamps are now kept sorted in a
//!   `VecDeque`; expiry pops from the front and window counts use binary search.
//! - Read-evaluate-increment in `enforce_in_memory_rate_limit` happens under one lock,
//!   so concurrent requests cannot both pass a limit that only one of them fits in
//!   (JS was single-threaded; a naive multi-threaded port would race here).

use std::collections::{HashMap, VecDeque};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::modules::rate_limit_redis::{ser_js_num, ser_js_num_opt, SharedRateCounts};
use crate::support::js::now_ms;

/// `TierRateLimits`
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct TierRateLimits {
    #[serde(serialize_with = "ser_js_num")]
    pub rps: f64,
    #[serde(serialize_with = "ser_js_num")]
    pub rpm: f64,
    #[serde(serialize_with = "ser_js_num")]
    pub rpd: f64,
}

/// `RateLimitWindow`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RateLimitWindow {
    Rps,
    Rpm,
    Rpd,
}

impl RateLimitWindow {
    pub fn as_str(&self) -> &'static str {
        match self {
            RateLimitWindow::Rps => "rps",
            RateLimitWindow::Rpm => "rpm",
            RateLimitWindow::Rpd => "rpd",
        }
    }
}

/// `RateLimitDecision` (optional fields are omitted from JSON like the TS object).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct RateLimitDecision {
    pub allowed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window: Option<RateLimitWindow>,
    #[serde(skip_serializing_if = "Option::is_none", serialize_with = "ser_js_num_opt")]
    pub limit: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry_after_seconds: Option<i64>,
}

impl RateLimitDecision {
    pub fn allowed() -> Self {
        RateLimitDecision { allowed: true, ..Default::default() }
    }
}

/// `Partial<Record<RateLimitWindow, number>>`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct OldestTimestamps {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rps: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rpm: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rpd: Option<i64>,
}

impl OldestTimestamps {
    pub fn get(&self, w: RateLimitWindow) -> Option<i64> {
        match w {
            RateLimitWindow::Rps => self.rps,
            RateLimitWindow::Rpm => self.rpm,
            RateLimitWindow::Rpd => self.rpd,
        }
    }
}

/// `InMemoryRateCounts`
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InMemoryRateCounts {
    pub counts: SharedRateCounts,
    pub oldest_timestamps: OldestTimestamps,
}

const SWEEP_INTERVAL_MS: i64 = 60_000;

#[derive(Default)]
struct StoreInner {
    keys: HashMap<String, VecDeque<i64>>,
    last_sweep_at: i64,
}

/// `RequestTimestampStore` — per-key request timestamps (ms), kept sorted. Thread-safe.
#[derive(Default)]
pub struct RequestTimestampStore {
    inner: Mutex<StoreInner>,
}

impl RequestTimestampStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of keys currently tracked.
    pub fn len(&self) -> usize {
        self.inner.lock().keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Timestamps stored for a key (oldest first). Mostly for tests/diagnostics.
    pub fn timestamps(&self, api_key: &str) -> Vec<i64> {
        self.inner.lock().keys.get(api_key).map(|d| d.iter().copied().collect()).unwrap_or_default()
    }

    /// Insert raw timestamps for a key (kept sorted).
    pub fn insert_timestamps(&self, api_key: &str, timestamps: &[i64]) {
        let mut g = self.inner.lock();
        let entry = g.keys.entry(api_key.to_string()).or_default();
        for &t in timestamps {
            insert_sorted(entry, t);
        }
    }

    /// Remove one key (`delete store[apiKey]`).
    pub fn remove(&self, api_key: &str) {
        self.inner.lock().keys.remove(api_key);
    }

    /// Drop every key whose newest timestamp is outside the day window.
    pub fn sweep(&self, now: i64) {
        let mut g = self.inner.lock();
        sweep_locked(&mut g, now);
    }
}

fn sweep_locked(g: &mut StoreInner, now: i64) {
    let one_day_ago = now - get_window_duration_ms(RateLimitWindow::Rpd);
    g.keys.retain(|_, ts| {
        while ts.front().is_some_and(|&t| t <= one_day_ago) {
            ts.pop_front();
        }
        !ts.is_empty()
    });
    g.last_sweep_at = now;
}

fn maybe_sweep(g: &mut StoreInner, now: i64) {
    if now - g.last_sweep_at >= SWEEP_INTERVAL_MS || now < g.last_sweep_at {
        sweep_locked(g, now);
    }
}

fn insert_sorted(d: &mut VecDeque<i64>, t: i64) {
    match d.back() {
        Some(&last) if last > t => {
            let idx = d.partition_point(|&x| x <= t);
            d.insert(idx, t);
        }
        _ => d.push_back(t),
    }
}

fn get_window_duration_ms(window: RateLimitWindow) -> i64 {
    match window {
        RateLimitWindow::Rps => 1000,
        RateLimitWindow::Rpm => 60_000,
        RateLimitWindow::Rpd => 86_400_000,
    }
}

fn ceil_seconds(ms: f64) -> i64 {
    (ms / 1000.0).ceil() as i64
}

/// `getRateLimitRetryAfterSeconds(window, now = Date.now(), oldestTimestamp?)`
pub fn get_rate_limit_retry_after_seconds(window: RateLimitWindow, now: Option<i64>, oldest_timestamp: Option<i64>) -> i64 {
    let now = now.unwrap_or_else(now_ms);
    if let Some(oldest) = oldest_timestamp {
        let remaining = (oldest + get_window_duration_ms(window) - now) as f64;
        return 1.max(ceil_seconds(remaining.max(0.0)));
    }
    let dur = get_window_duration_ms(window);
    let next = (now.div_euclid(dur) + 1) * dur;
    1.max(ceil_seconds((next - now) as f64))
}

/// `evaluateRateLimitCounts(counts, limits, now = Date.now(), oldestTimestamps = {})`
pub fn evaluate_rate_limit_counts(counts: &SharedRateCounts, limits: &TierRateLimits, now: Option<i64>, oldest: Option<&OldestTimestamps>) -> RateLimitDecision {
    let now = now.unwrap_or_else(now_ms);
    let empty = OldestTimestamps::default();
    let oldest = oldest.unwrap_or(&empty);
    for (window, count, limit) in [
        (RateLimitWindow::Rps, counts.rps, limits.rps),
        (RateLimitWindow::Rpm, counts.rpm, limits.rpm),
        (RateLimitWindow::Rpd, counts.rpd, limits.rpd),
    ] {
        if limit > 0.0 && count >= limit {
            return RateLimitDecision {
                allowed: false,
                window: Some(window),
                limit: Some(limit),
                retry_after_seconds: Some(get_rate_limit_retry_after_seconds(window, Some(now), oldest.get(window))),
            };
        }
    }
    RateLimitDecision::allowed()
}

/// `evaluateSharedRateLimit(sharedCounts, limits)`
pub fn evaluate_shared_rate_limit(shared_counts: &SharedRateCounts, limits: &TierRateLimits) -> RateLimitDecision {
    evaluate_rate_limit_counts(shared_counts, limits, None, None)
}

/// Prunes expired timestamps for `api_key` and computes counts. Caller holds the lock.
fn read_locked(g: &mut StoreInner, api_key: &str, now: i64) -> InMemoryRateCounts {
    maybe_sweep(g, now);
    let one_day_ago = now - get_window_duration_ms(RateLimitWindow::Rpd);
    let one_minute_ago = now - get_window_duration_ms(RateLimitWindow::Rpm);
    let one_second_ago = now - get_window_duration_ms(RateLimitWindow::Rps);

    let Some(ts) = g.keys.get_mut(api_key) else {
        return InMemoryRateCounts::default();
    };
    while ts.front().is_some_and(|&t| t <= one_day_ago) {
        ts.pop_front();
    }
    if ts.is_empty() {
        g.keys.remove(api_key);
        return InMemoryRateCounts::default();
    }
    let len = ts.len();
    let sec_start = ts.partition_point(|&t| t <= one_second_ago);
    let min_start = ts.partition_point(|&t| t <= one_minute_ago);
    let sec_count = len - sec_start;
    let min_count = len - min_start;
    InMemoryRateCounts {
        counts: SharedRateCounts { rps: sec_count as f64, rpm: min_count as f64, rpd: len as f64 },
        oldest_timestamps: OldestTimestamps {
            rps: if sec_count > 0 { ts.get(sec_start).copied() } else { None },
            rpm: if min_count > 0 { ts.get(min_start).copied() } else { None },
            rpd: ts.front().copied(),
        },
    }
}

/// `readInMemoryRateCounts(store, apiKey, now = Date.now())`
pub fn read_in_memory_rate_counts(store: &RequestTimestampStore, api_key: &str, now: Option<i64>) -> InMemoryRateCounts {
    let now = now.unwrap_or_else(now_ms);
    let mut g = store.inner.lock();
    read_locked(&mut g, api_key, now)
}

fn increment_locked(g: &mut StoreInner, api_key: &str, now: i64) -> InMemoryRateCounts {
    let before = read_locked(g, api_key, now);
    let entry = g.keys.entry(api_key.to_string()).or_default();
    insert_sorted(entry, now);
    let after = read_locked(g, api_key, now);
    InMemoryRateCounts {
        counts: SharedRateCounts { rps: before.counts.rps + 1.0, rpm: before.counts.rpm + 1.0, rpd: before.counts.rpd + 1.0 },
        oldest_timestamps: after.oldest_timestamps,
    }
}

/// `incrementInMemoryRateCounts(store, apiKey, now = Date.now())`
pub fn increment_in_memory_rate_counts(store: &RequestTimestampStore, api_key: &str, now: Option<i64>) -> InMemoryRateCounts {
    let now = now.unwrap_or_else(now_ms);
    let mut g = store.inner.lock();
    increment_locked(&mut g, api_key, now)
}

/// `enforceInMemoryRateLimit(store, apiKey, limits, now = Date.now())` — atomic check+count.
pub fn enforce_in_memory_rate_limit(store: &RequestTimestampStore, api_key: &str, limits: &TierRateLimits, now: Option<i64>) -> RateLimitDecision {
    let now = now.unwrap_or_else(now_ms);
    let mut g = store.inner.lock();
    let InMemoryRateCounts { counts, oldest_timestamps } = read_locked(&mut g, api_key, now);
    let decision = evaluate_rate_limit_counts(&counts, limits, Some(now), Some(&oldest_timestamps));
    if !decision.allowed {
        return decision;
    }
    increment_locked(&mut g, api_key, now);
    RateLimitDecision::allowed()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn limits(rps: f64, rpm: f64, rpd: f64) -> TierRateLimits {
        TierRateLimits { rps, rpm, rpd }
    }

    // Expected values below were produced by running modules/rateLimit.ts under bun.
    #[test]
    fn retry_after_matches_ts() {
        let now = 1_700_000_000_123;
        assert_eq!(get_rate_limit_retry_after_seconds(RateLimitWindow::Rps, Some(now), None), 1);
        assert_eq!(get_rate_limit_retry_after_seconds(RateLimitWindow::Rpm, Some(now), None), 40);
        assert_eq!(get_rate_limit_retry_after_seconds(RateLimitWindow::Rpd, Some(now), None), 6400);
        assert_eq!(get_rate_limit_retry_after_seconds(RateLimitWindow::Rpm, Some(now), Some(now - 30_500)), 30);
        assert_eq!(get_rate_limit_retry_after_seconds(RateLimitWindow::Rpd, Some(now), Some(now - 86_400_000)), 1);
        assert_eq!(get_rate_limit_retry_after_seconds(RateLimitWindow::Rps, Some(now), Some(now - 5000)), 1);
        assert_eq!(get_rate_limit_retry_after_seconds(RateLimitWindow::Rpd, Some(now), Some(now - 1)), 86400);
        assert_eq!(get_rate_limit_retry_after_seconds(RateLimitWindow::Rpm, Some(1_700_000_040_000), None), 60);
    }

    #[test]
    fn evaluate_counts_order_and_zero_limits() {
        let now = 1_700_000_000_123;
        let c = SharedRateCounts { rps: 5.0, rpm: 50.0, rpd: 500.0 };
        let d = evaluate_rate_limit_counts(&c, &limits(5.0, 10.0, 10.0), Some(now), None);
        assert_eq!(serde_json::to_string(&d).unwrap(), r#"{"allowed":false,"window":"rps","limit":5,"retryAfterSeconds":1}"#);
        let d = evaluate_rate_limit_counts(&c, &limits(0.0, 50.0, 10.0), Some(now), None);
        assert_eq!(serde_json::to_string(&d).unwrap(), r#"{"allowed":false,"window":"rpm","limit":50,"retryAfterSeconds":40}"#);
        let d = evaluate_rate_limit_counts(&c, &limits(0.0, 0.0, 500.0), Some(now), None);
        assert_eq!(serde_json::to_string(&d).unwrap(), r#"{"allowed":false,"window":"rpd","limit":500,"retryAfterSeconds":6400}"#);
        assert!(evaluate_rate_limit_counts(&c, &limits(0.0, 0.0, 0.0), Some(now), None).allowed);
        assert!(evaluate_rate_limit_counts(&c, &limits(6.0, 51.0, 501.0), Some(now), None).allowed);
        assert_eq!(serde_json::to_string(&RateLimitDecision::allowed()).unwrap(), r#"{"allowed":true}"#);
    }

    #[test]
    fn in_memory_windows() {
        let store = RequestTimestampStore::new();
        let now = 1_700_000_000_000;
        store.insert_timestamps("k", &[now - 90_000_000, now - 3_600_000, now - 30_000, now - 500, now - 10]);
        let r = read_in_memory_rate_counts(&store, "k", Some(now));
        assert_eq!(
            serde_json::to_string(&r).unwrap(),
            r#"{"counts":{"rps":2,"rpm":3,"rpd":4},"oldestTimestamps":{"rps":1699999999500,"rpm":1699999970000,"rpd":1699996400000}}"#
        );
        assert_eq!(store.timestamps("k").len(), 4);
        // exactly one second ago is outside the rps window (strict >)
        let store = RequestTimestampStore::new();
        store.insert_timestamps("k", &[now - 1000]);
        let r = read_in_memory_rate_counts(&store, "k", Some(now));
        assert_eq!(r.counts, SharedRateCounts { rps: 0.0, rpm: 1.0, rpd: 1.0 });
        assert_eq!(r.oldest_timestamps.rps, None);
        // a key with only expired entries is deleted
        let store = RequestTimestampStore::new();
        store.insert_timestamps("k", &[now - 86_400_000]);
        let r = read_in_memory_rate_counts(&store, "k", Some(now));
        assert_eq!(r.counts, SharedRateCounts::default());
        assert_eq!(store.len(), 0);
    }

    #[test]
    fn increment_and_enforce_match_ts() {
        let store = RequestTimestampStore::new();
        let now = 1_700_000_000_000;
        let r = increment_in_memory_rate_counts(&store, "k", Some(now));
        assert_eq!(
            serde_json::to_string(&r).unwrap(),
            r#"{"counts":{"rps":1,"rpm":1,"rpd":1},"oldestTimestamps":{"rps":1700000000000,"rpm":1700000000000,"rpd":1700000000000}}"#
        );
        let l = limits(2.0, 3.0, 4.0);
        let store = RequestTimestampStore::new();
        let out: Vec<String> = [0, 100, 200, 1500, 2500, 61_000, 62_500]
            .iter()
            .map(|d| serde_json::to_string(&enforce_in_memory_rate_limit(&store, "k", &l, Some(now + d))).unwrap())
            .collect();
        assert_eq!(
            format!("[{}]", out.join(",")),
            r#"[{"allowed":true},{"allowed":true},{"allowed":false,"window":"rps","limit":2,"retryAfterSeconds":1},{"allowed":true},{"allowed":false,"window":"rpm","limit":3,"retryAfterSeconds":58},{"allowed":true},{"allowed":false,"window":"rpd","limit":4,"retryAfterSeconds":86338}]"#
        );
        // rejected requests are not counted
        assert_eq!(store.timestamps("k").len(), 4);
    }

    #[test]
    fn idle_keys_are_swept() {
        let store = RequestTimestampStore::new();
        let now = 1_700_000_000_000;
        for i in 0..100 {
            increment_in_memory_rate_counts(&store, &format!("ip-{i}"), Some(now));
        }
        assert_eq!(store.len(), 100);
        increment_in_memory_rate_counts(&store, "fresh", Some(now + 86_400_001));
        assert_eq!(store.len(), 1);
    }

    #[test]
    fn out_of_order_timestamps_stay_sorted() {
        let store = RequestTimestampStore::new();
        let now = 1_700_000_000_000;
        increment_in_memory_rate_counts(&store, "k", Some(now));
        increment_in_memory_rate_counts(&store, "k", Some(now - 5));
        increment_in_memory_rate_counts(&store, "k", Some(now + 5));
        assert_eq!(store.timestamps("k"), vec![now - 5, now, now + 5]);
    }

    #[test]
    fn concurrent_enforce_never_exceeds_limit() {
        let store = Arc::new(RequestTimestampStore::new());
        let l = limits(0.0, 0.0, 1000.0);
        let now = 1_700_000_000_000;
        let allowed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let store = store.clone();
                let allowed = allowed.clone();
                std::thread::spawn(move || {
                    for i in 0..500 {
                        if enforce_in_memory_rate_limit(&store, "k", &l, Some(now + i)).allowed {
                            allowed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(allowed.load(std::sync::atomic::Ordering::Relaxed), 1000);
    }
}
