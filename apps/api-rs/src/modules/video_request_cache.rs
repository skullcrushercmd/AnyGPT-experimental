//! Port of `apps/api/modules/videoRequestCache.ts`.
//!
//! TTL helpers for the video request cache entries (`VideoRequestCacheProvider`, defined
//! in [`crate::modules::gemini_video`] like in the TS and re-exported here). The cache
//! itself (local map + Redis) lives in the OpenAI routes.
//!
//! Fixes vs. the TS:
//! - A TTL is a whole number of milliseconds (`u64`); absurd values (e.g. `1e30`)
//!   saturate instead of producing a float TTL that Redis `PX` rejects.

use serde_json::Value;

use crate::support::js::{js_number_str, now_ms};

pub use crate::modules::gemini_video::{VideoRequestCacheProvider, VideoRetryProvider, VideoRetryState};

/// One hour: the shortest TTL an entry may get.
pub const MIN_VIDEO_REQUEST_CACHE_TTL_MS: u64 = 60 * 60 * 1000;
/// Two days: the TTL when nothing else is configured.
pub const DEFAULT_VIDEO_REQUEST_CACHE_TTL_MS: u64 = 2 * 24 * 60 * 60 * 1000;

/// `normalizePositiveInteger(value)`: a finite positive number (or numeric string),
/// floored; `None` otherwise.
pub(crate) fn normalize_positive_integer(value: Option<&Value>) -> Option<f64> {
    let n = match value? {
        Value::Number(n) => n.as_f64()?,
        Value::String(s) => {
            let t = crate::modules::error_classification::js_trim(s);
            if t.is_empty() {
                return None;
            }
            js_number_str(t)
        }
        _ => return None,
    };
    if n.is_finite() && n > 0.0 {
        Some(n.floor())
    } else {
        None
    }
}

/// f64 milliseconds -> u64 (saturating; inputs are already floored and positive).
pub(crate) fn to_ms(n: f64) -> u64 {
    if n >= u64::MAX as f64 {
        u64::MAX
    } else if n > 0.0 {
        n as u64
    } else {
        0
    }
}

/// `resolveVideoRequestCacheTtlMs(configuredTtlMs)`: the configured TTL (number or
/// numeric string), at least one hour; two days when unset or invalid.
pub fn resolve_video_request_cache_ttl_ms(configured_ttl_ms: Option<&Value>) -> u64 {
    let normalized = normalize_positive_integer(configured_ttl_ms).map(to_ms);
    MIN_VIDEO_REQUEST_CACHE_TTL_MS.max(normalized.unwrap_or(DEFAULT_VIDEO_REQUEST_CACHE_TTL_MS))
}

/// `buildVideoRequestCacheProvider(provider, payload, fallbackTtlMs)`: a copy of the
/// entry with empty optional fields dropped and `ttlMs` set to the entry's own TTL (or
/// the fallback, at least one hour), extended to the upstream `payload.expires_at`
/// (unix seconds) when that is later. `fallback_ttl_ms` defaults to
/// [`resolve_video_request_cache_ttl_ms`]`(None)`.
pub fn build_video_request_cache_provider(
    provider: &VideoRequestCacheProvider,
    payload: Option<&Value>,
    fallback_ttl_ms: Option<u64>,
) -> VideoRequestCacheProvider {
    build_video_request_cache_provider_at(provider, payload, fallback_ttl_ms, now_ms())
}

/// [`build_video_request_cache_provider`] with an explicit clock (tests).
pub fn build_video_request_cache_provider_at(
    provider: &VideoRequestCacheProvider,
    payload: Option<&Value>,
    fallback_ttl_ms: Option<u64>,
    now: i64,
) -> VideoRequestCacheProvider {
    let fallback = fallback_ttl_ms.unwrap_or_else(|| resolve_video_request_cache_ttl_ms(None));
    let base_ttl_ms = provider
        .ttl_ms
        .filter(|t| *t > 0)
        .unwrap_or_else(|| resolve_video_request_cache_ttl_ms(Some(&Value::from(fallback))));

    let non_empty = |s: &Option<String>| s.as_ref().filter(|v| !v.is_empty()).cloned();
    let normalized = VideoRequestCacheProvider {
        api_key: provider.api_key.clone(),
        base_url: provider.base_url.clone(),
        kind: provider.kind,
        operation_name: non_empty(&provider.operation_name),
        model_id: non_empty(&provider.model_id),
        content_uri: non_empty(&provider.content_uri),
        ttl_ms: Some(base_ttl_ms),
        active_request_id: non_empty(&provider.active_request_id),
        retry_state: provider.retry_state.clone(),
    };

    let Some(Value::Object(payload)) = payload else {
        return normalized;
    };
    let Some(expires_at_seconds) = normalize_positive_integer(payload.get("expires_at")) else {
        return normalized;
    };
    let time_until_expiry_ms = expires_at_seconds * 1000.0 - now as f64;
    if !time_until_expiry_ms.is_finite() || time_until_expiry_ms <= 0.0 {
        return normalized;
    }
    VideoRequestCacheProvider {
        ttl_ms: Some(base_ttl_ms.max(to_ms(time_until_expiry_ms.floor()))),
        ..normalized
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::openai_provider_selection::ProviderKind;
    use serde_json::json;

    fn provider() -> VideoRequestCacheProvider {
        VideoRequestCacheProvider {
            api_key: "k".into(),
            base_url: "https://api.openai.com".into(),
            ..Default::default()
        }
    }

    // Expected values from bun (apps/api/modules/videoRequestCache.ts).
    #[test]
    fn ttl_resolution_matches_ts() {
        assert_eq!(resolve_video_request_cache_ttl_ms(None), 172_800_000);
        assert_eq!(resolve_video_request_cache_ttl_ms(Some(&json!(5000))), 3_600_000);
        assert_eq!(resolve_video_request_cache_ttl_ms(Some(&json!("7200000.9"))), 7_200_000);
        assert_eq!(resolve_video_request_cache_ttl_ms(Some(&json!(" 9000000 "))), 9_000_000);
        assert_eq!(resolve_video_request_cache_ttl_ms(Some(&json!("abc"))), 172_800_000);
        assert_eq!(resolve_video_request_cache_ttl_ms(Some(&json!(-5))), 172_800_000);
        assert_eq!(resolve_video_request_cache_ttl_ms(Some(&json!(""))), 172_800_000);
        assert_eq!(resolve_video_request_cache_ttl_ms(Some(&json!(true))), 172_800_000);
        assert_eq!(resolve_video_request_cache_ttl_ms(Some(&json!("0x10"))), 3_600_000);
    }

    #[test]
    fn build_drops_empty_fields_and_sets_ttl() {
        let mut p = provider();
        p.kind = Some(ProviderKind::Openai);
        p.operation_name = Some(String::new());
        p.model_id = Some("sora-2".into());
        let out = build_video_request_cache_provider_at(&p, None, None, 0);
        assert_eq!(
            serde_json::to_value(&out).unwrap(),
            json!({"apiKey":"k","baseUrl":"https://api.openai.com","kind":"openai","modelId":"sora-2","ttlMs":172800000u64})
        );
        // Fallback below one hour is raised to one hour.
        let out = build_video_request_cache_provider_at(&provider(), None, Some(10), 0);
        assert_eq!(out.ttl_ms, Some(3_600_000));
        // Own TTL wins over the fallback.
        let mut p = provider();
        p.ttl_ms = Some(1234);
        assert_eq!(build_video_request_cache_provider_at(&p, None, Some(9_999_999), 0).ttl_ms, Some(1234));
        // ttl 0 counts as unset.
        p.ttl_ms = Some(0);
        assert_eq!(build_video_request_cache_provider_at(&p, None, None, 0).ttl_ms, Some(172_800_000));
    }

    #[test]
    fn build_extends_to_expires_at() {
        let now = 1_700_000_000_000i64;
        // Expires in 3 days -> TTL 3 days.
        let payload = json!({"expires_at": (now / 1000) + 3 * 86_400});
        let out = build_video_request_cache_provider_at(&provider(), Some(&payload), None, now);
        assert_eq!(out.ttl_ms, Some(259_200_000));
        // Expires sooner than base TTL -> base TTL kept.
        let payload = json!({"expires_at": (now / 1000) + 60});
        assert_eq!(build_video_request_cache_provider_at(&provider(), Some(&payload), None, now).ttl_ms, Some(172_800_000));
        // Already expired / invalid / non-object payloads are ignored.
        for payload in [json!({"expires_at": 5}), json!({"expires_at": "x"}), json!([1]), json!("s"), json!(null)] {
            assert_eq!(build_video_request_cache_provider_at(&provider(), Some(&payload), None, now).ttl_ms, Some(172_800_000));
        }
        // String expires_at with fraction is floored.
        let payload = json!({"expires_at": format!("{}.7", (now / 1000) + 3 * 86_400)});
        assert_eq!(build_video_request_cache_provider_at(&provider(), Some(&payload), None, now).ttl_ms, Some(259_200_000));
    }
}
