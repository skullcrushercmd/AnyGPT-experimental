//! The video request cache of `routes/openai.ts` (`videoRequestCache` map + Redis
//! mirror under `api:video-request-cache:<id>`): which provider key / base URL owns a
//! video job, the Gemini operation, and the async retry state.
//!
//! [`setter`] gives the callback that the chat / responses fallbacks
//! (`handleVideoGenFallbackFromChatOrResponses`) need, so every route shares one cache.
//!
//! Like the TS, the local map is bounded (`VIDEO_REQUEST_CACHE_MAX_ENTRIES`, oldest
//! inserted first) and swept every five minutes; entries read back from the cache
//! never carry `ttlMs`.

use std::sync::Arc;
use std::time::Duration;

use futures::FutureExt;
use indexmap::IndexMap;
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::Value;

use crate::modules::db;
use crate::modules::error_classification::js_trim;
use crate::modules::openai_fallbacks::VideoRequestCacheSetter;
use crate::modules::openai_provider_selection::ProviderKind;
use crate::modules::video_request_cache::{resolve_video_request_cache_ttl_ms, VideoRequestCacheProvider, VideoRetryProvider, VideoRetryState};
use crate::support::js::{js_number_str, now_ms};

const REDIS_KEY_PREFIX: &str = "api:video-request-cache:";
const EVICTION_INTERVAL: Duration = Duration::from_secs(5 * 60);

/// `VIDEO_REQUEST_CACHE_TTL_MS` (read once, like the TS module constant).
pub(crate) static VIDEO_REQUEST_CACHE_TTL_MS: Lazy<u64> = Lazy::new(|| {
    let configured = std::env::var("VIDEO_REQUEST_CACHE_TTL_MS").ok().map(Value::String);
    resolve_video_request_cache_ttl_ms(configured.as_ref())
});

static MAX_ENTRIES: Lazy<usize> = Lazy::new(|| {
    let raw = std::env::var("VIDEO_REQUEST_CACHE_MAX_ENTRIES").map(|v| js_number_str(&v)).unwrap_or(f64::NAN);
    if raw.is_finite() && raw > 0.0 {
        raw.floor() as usize
    } else {
        10_000
    }
});

struct Entry {
    provider: VideoRequestCacheProvider,
    expires_at: i64,
}

static LOCAL: Lazy<Mutex<IndexMap<String, Entry>>> = Lazy::new(|| Mutex::new(IndexMap::new()));
static SWEEPER: std::sync::Once = std::sync::Once::new();

fn ensure_sweeper() {
    SWEEPER.call_once(|| {
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async {
                let mut interval = tokio::time::interval(EVICTION_INTERVAL);
                interval.tick().await;
                loop {
                    interval.tick().await;
                    let now = now_ms();
                    let (evicted, remaining) = {
                        let mut map = LOCAL.lock();
                        let before = map.len();
                        map.retain(|_, e| e.expires_at >= now);
                        (before - map.len(), map.len())
                    };
                    if evicted > 0 {
                        tracing::info!("[VideoCacheEviction] Swept {evicted} expired entries. Remaining: {remaining}");
                    }
                }
            });
        }
    });
}

fn redis_key(request_id: &str) -> String {
    format!("{REDIS_KEY_PREFIX}{}", js_trim(request_id))
}

/// `setVideoRequestCacheLocal(requestId, provider, ttlMs = provider.ttlMs ?? default)`.
pub(crate) fn set_local(request_id: &str, provider: &VideoRequestCacheProvider, ttl_ms: Option<u64>) {
    if request_id.is_empty() {
        return;
    }
    ensure_sweeper();
    let ttl = ttl_ms.or(provider.ttl_ms).unwrap_or(*VIDEO_REQUEST_CACHE_TTL_MS).max(1);
    let expires_at = now_ms().saturating_add(i64::try_from(ttl).unwrap_or(i64::MAX));
    let mut map = LOCAL.lock();
    map.insert(request_id.to_string(), Entry { provider: provider.clone(), expires_at });
    let max = *MAX_ENTRIES;
    if map.len() > max {
        let excess = map.len() - max;
        map.drain(..excess);
    }
}

fn delete_local(request_id: &str) {
    if !request_id.is_empty() {
        LOCAL.lock().shift_remove(request_id);
    }
}

/// `getVideoRequestCacheLocal(requestId)`: the entry without `ttlMs`, or `None`.
pub(crate) fn get_local(request_id: &str) -> Option<VideoRequestCacheProvider> {
    let mut map = LOCAL.lock();
    let entry = map.get(request_id)?;
    if entry.expires_at < now_ms() {
        map.shift_remove(request_id);
        return None;
    }
    Some(VideoRequestCacheProvider { ttl_ms: None, ..entry.provider.clone() })
}

/// `setVideoRequestCache(requestId, provider)`: local map + Redis (`PX` = the entry's TTL).
pub async fn set_video_request_cache(request_id: &str, provider: &VideoRequestCacheProvider) {
    if request_id.is_empty() {
        return;
    }
    let id = js_trim(request_id).to_string();
    set_local(&id, provider, None);
    let Some(redis) = db::redis_ready() else { return };
    let stored = VideoRequestCacheProvider { ttl_ms: None, ..provider.clone() };
    let payload = match serde_json::to_string(&stored) {
        Ok(p) => p,
        Err(_) => return,
    };
    let ttl = provider.ttl_ms.unwrap_or(*VIDEO_REQUEST_CACHE_TTL_MS).max(1).to_string();
    if let Err(e) = redis.set(&redis_key(&id), &payload, &["PX", &ttl]).await {
        tracing::warn!("[VideoRequestCache] Failed to persist {id}: {e}");
    }
}

/// `deleteVideoRequestCache(requestId)`.
pub async fn delete_video_request_cache(request_id: &str) {
    if request_id.is_empty() {
        return;
    }
    let id = js_trim(request_id).to_string();
    delete_local(&id);
    let Some(redis) = db::redis_ready() else { return };
    if let Err(e) = redis.del(&[&redis_key(&id)]).await {
        tracing::warn!("[VideoRequestCache] Failed to delete {id}: {e}");
    }
}

fn trimmed_string(v: Option<&Value>) -> Option<String> {
    let s = js_trim(v?.as_str()?);
    (!s.is_empty()).then(|| s.to_string())
}

/// `normalizePositiveWholeNumber(value)`.
pub(crate) fn normalize_positive_whole_number(value: Option<&Value>) -> Option<u64> {
    let n = match value? {
        Value::Number(n) => n.as_f64()?,
        Value::String(s) if !js_trim(s).is_empty() => js_number_str(js_trim(s)),
        _ => return None,
    };
    (n.is_finite() && n > 0.0).then(|| n.floor().min(u64::MAX as f64) as u64)
}

/// `dedupeVideoRetryProviders(providers)`: drops entries without a key / base URL and
/// duplicates (by base URL + key), keeping the first.
pub(crate) fn dedupe_video_retry_providers(providers: impl IntoIterator<Item = VideoRetryProvider>) -> Vec<VideoRetryProvider> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for p in providers {
        if p.api_key.is_empty() || p.base_url.is_empty() {
            continue;
        }
        if seen.insert(format!("{}\u{0}{}", p.base_url, p.api_key)) {
            out.push(VideoRetryProvider { api_key: p.api_key, base_url: p.base_url });
        }
    }
    out
}

/// `normalizeVideoRetryState(value)` for an entry read from Redis.
pub(crate) fn normalize_video_retry_state(value: Option<&Value>) -> Option<VideoRetryState> {
    let record = value?.as_object()?;
    let model_id = trimmed_string(record.get("modelId"))?;
    let prompt = record.get("prompt").and_then(Value::as_str).unwrap_or("").to_string();
    if prompt.is_empty() {
        return None;
    }
    let image_url = match record.get("imageUrl") {
        Some(Value::Null) => Some(None),
        other => trimmed_string(other).map(Some),
    };
    let attempted = record.get("attemptedProviders").and_then(Value::as_array).map(|items| {
        dedupe_video_retry_providers(items.iter().filter_map(|item| {
            let api_key = item.get("apiKey")?.as_str()?;
            let base_url = item.get("baseUrl")?.as_str()?;
            Some(VideoRetryProvider { api_key: js_trim(api_key).to_string(), base_url: js_trim(base_url).to_string() })
        }))
    });
    Some(VideoRetryState {
        model_id,
        prompt,
        image_url,
        request_body: record.get("requestBody").cloned(),
        attempt_count: normalize_positive_whole_number(record.get("attemptCount")),
        max_attempts: normalize_positive_whole_number(record.get("maxAttempts")),
        attempted_providers: attempted.filter(|a| !a.is_empty()),
    })
}

fn hydrate(parsed: &Value) -> Option<VideoRequestCacheProvider> {
    let api_key = trimmed_string(parsed.get("apiKey"))?;
    let base_url = trimmed_string(parsed.get("baseUrl"))?;
    let kind = match trimmed_string(parsed.get("kind")).as_deref() {
        Some("openai") => Some(ProviderKind::Openai),
        Some("xai") => Some(ProviderKind::Xai),
        Some("gemini") => Some(ProviderKind::Gemini),
        _ => None,
    };
    Some(VideoRequestCacheProvider {
        api_key,
        base_url,
        kind,
        operation_name: trimmed_string(parsed.get("operationName")),
        model_id: trimmed_string(parsed.get("modelId")),
        content_uri: trimmed_string(parsed.get("contentUri")),
        ttl_ms: None,
        active_request_id: trimmed_string(parsed.get("activeRequestId")),
        retry_state: normalize_video_retry_state(parsed.get("retryState")),
    })
}

/// `getVideoRequestCache(requestId)`: local map first, then Redis (hydrating the map
/// with the key's remaining TTL).
pub async fn get_video_request_cache(request_id: &str) -> Option<VideoRequestCacheProvider> {
    if request_id.is_empty() {
        return None;
    }
    let id = js_trim(request_id).to_string();
    if let Some(local) = get_local(&id) {
        return Some(local);
    }
    let redis = db::redis_ready()?;
    let key = redis_key(&id);
    let raw = match redis.get(&key).await {
        Ok(Some(raw)) if !raw.is_empty() => raw,
        Ok(_) => return None,
        Err(e) => {
            tracing::warn!("[VideoRequestCache] Failed to load {id}: {e}");
            return None;
        }
    };
    let parsed: Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!("[VideoRequestCache] Failed to load {id}: {e}");
            return None;
        }
    };
    let hydrated = hydrate(&parsed)?;
    let ttl = match redis.pttl(&key).await {
        Ok(ms) if ms > 0 => ms as u64,
        _ => *VIDEO_REQUEST_CACHE_TTL_MS,
    };
    set_local(&id, &hydrated, Some(ttl));
    Some(hydrated)
}

/// The `setVideoRequestCache` callback for [`crate::modules::openai_fallbacks`].
pub fn setter() -> VideoRequestCacheSetter {
    Arc::new(|request_id: String, provider: VideoRequestCacheProvider| async move { set_video_request_cache(&request_id, &provider).await }.boxed())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn retry_state_normalization_matches_ts() {
        let state = normalize_video_retry_state(Some(&json!({
            "modelId": " sora-2 ", "prompt": "cat", "imageUrl": null, "requestBody": {"a": 1},
            "attemptCount": "2.7", "maxAttempts": 0,
            "attemptedProviders": [{"apiKey": " k ", "baseUrl": "u"}, {"apiKey": "k", "baseUrl": "u"}, {"apiKey": 1}, {"apiKey": "", "baseUrl": "x"}]
        })))
        .unwrap();
        assert_eq!(state.model_id, "sora-2");
        assert_eq!(state.image_url, Some(None));
        assert_eq!(state.attempt_count, Some(2));
        assert_eq!(state.max_attempts, None);
        assert_eq!(state.attempted_providers.as_ref().unwrap().len(), 1);
        assert!(normalize_video_retry_state(Some(&json!({"modelId": "m", "prompt": ""}))).is_none());
        assert!(normalize_video_retry_state(Some(&json!([1]))).is_none());
    }

    #[tokio::test]
    async fn local_cache_strips_ttl_and_expires() {
        let p = VideoRequestCacheProvider { api_key: "k".into(), base_url: "b".into(), ttl_ms: Some(5), ..Default::default() };
        set_local("vc-test-1", &p, None);
        let got = get_local("vc-test-1").unwrap();
        assert_eq!(got.ttl_ms, None);
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(get_local("vc-test-1").is_none());
    }
}
