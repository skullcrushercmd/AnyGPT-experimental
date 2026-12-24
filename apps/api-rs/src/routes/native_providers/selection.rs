//! Provider selection, per-provider cooldowns and failover rules for
//! `routes/nativeProviders.ts`.

use std::collections::HashMap;

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::Value;

use super::family::{compare_provider_candidates, provider_id, provider_supports_model, resolve_provider_auto_routed_native_family, resolve_provider_native_family, NativeFamily};
use crate::modules::error_classification::js_trim;
use crate::routes::models::is_active_provider;
use crate::support::env;
use crate::support::js::{date_parse, js_number_str, now_ms};

static DEFAULT_NATIVE_PROVIDER_COOLDOWN_MS: Lazy<i64> = Lazy::new(|| {
    let raw = env::number("NATIVE_PROVIDER_COOLDOWN_MS", 60_000.0);
    if raw.is_finite() && raw > 0.0 {
        raw.ceil().max(1_000.0) as i64
    } else {
        60_000
    }
});

/// Most cooldown entries kept; expired ones are swept first, then the soonest to expire.
const MAX_COOLDOWN_ENTRIES: usize = 10_000;

static NATIVE_PROVIDER_COOLDOWNS: Lazy<Mutex<HashMap<String, i64>>> = Lazy::new(|| Mutex::new(HashMap::new()));

fn cooldown_key(provider_id: &str, model_id: Option<&str>) -> String {
    format!("{provider_id}::{}", model_id.filter(|m| !m.is_empty()).unwrap_or("*"))
}

/// `getNativeProviderCooldownRemainingMs(providerId, modelId)`
pub fn get_native_provider_cooldown_remaining_ms(provider_id: &str, model_id: Option<&str>) -> i64 {
    let now = now_ms();
    let mut map = NATIVE_PROVIDER_COOLDOWNS.lock();
    for key in [cooldown_key(provider_id, model_id), cooldown_key(provider_id, None)] {
        let Some(expires_at) = map.get(&key).copied() else { continue };
        if expires_at == 0 {
            continue;
        }
        let remaining = expires_at - now;
        if remaining > 0 {
            return remaining;
        }
        map.remove(&key);
    }
    0
}

/// `isNativeProviderCoolingDown(providerId, modelId)`
pub fn is_native_provider_cooling_down(provider_id: &str, model_id: Option<&str>) -> bool {
    get_native_provider_cooldown_remaining_ms(provider_id, model_id) > 0
}

/// `markNativeProviderCooldown(providerId, modelId, cooldownMs)`
pub fn mark_native_provider_cooldown(provider_id: &str, model_id: Option<&str>, cooldown_ms: Option<i64>) {
    let duration = match cooldown_ms {
        Some(ms) if ms > 0 => ms.max(1_000),
        _ => *DEFAULT_NATIVE_PROVIDER_COOLDOWN_MS,
    };
    let now = now_ms();
    let mut map = NATIVE_PROVIDER_COOLDOWNS.lock();
    if map.len() >= MAX_COOLDOWN_ENTRIES {
        map.retain(|_, exp| *exp > now);
        while map.len() >= MAX_COOLDOWN_ENTRIES {
            let Some(oldest) = map.iter().min_by_key(|(_, exp)| **exp).map(|(k, _)| k.clone()) else { break };
            map.remove(&oldest);
        }
    }
    map.insert(cooldown_key(provider_id, model_id), now + duration);
}

/// Test helper: forget all cooldowns.
pub fn clear_native_provider_cooldowns() {
    NATIVE_PROVIDER_COOLDOWNS.lock().clear();
}

/// `parseRetryAfterMs(value)`: seconds or an HTTP date, at least 1s.
pub fn parse_retry_after_ms(value: Option<&str>) -> Option<i64> {
    let trimmed = js_trim(value?);
    if trimmed.is_empty() {
        return None;
    }
    let seconds = js_number_str(trimmed);
    if seconds.is_finite() && seconds > 0.0 {
        return Some((seconds * 1000.0).ceil().max(1_000.0) as i64);
    }
    let retry_at = date_parse(trimmed)?;
    let delta = retry_at - now_ms();
    (delta > 0).then(|| delta.max(1_000))
}

fn is_quota_or_rate_limit_message(message: &str) -> bool {
    let n = message.to_lowercase();
    [
        "quota exceeded",
        "resource_exhausted",
        "rate limit",
        "too many requests",
        "retry in",
        "insufficient_quota",
        "billing_hard_limit_reached",
        "billing limit",
    ]
    .iter()
    .any(|needle| n.contains(needle))
}

/// `shouldTryNextNativeProvider(family, statusCode, errorText)`
pub fn should_try_next_native_provider(family: NativeFamily, status_code: u16, error_text: &str) -> bool {
    if [401, 402, 403, 408, 409, 425, 429].contains(&status_code) {
        return true;
    }
    if (500..=599).contains(&status_code) {
        return true;
    }
    if is_quota_or_rate_limit_message(error_text) {
        return true;
    }
    if family == NativeFamily::Gemini {
        let n = error_text.to_lowercase();
        if n.contains("resource_exhausted") || n.contains("service unavailable") {
            return true;
        }
    }
    false
}

/// `shouldRetryNativeTransportError(error)` on an error message.
pub fn should_retry_native_transport_error(message: &str) -> bool {
    let n = message.to_lowercase();
    ["timed out", "timeout", "abort", "econnreset", "connect", "socket", "fetch failed"].iter().any(|needle| n.contains(needle))
}

fn family_matches(provider: &Value, family: NativeFamily, auto_route: bool) -> bool {
    let resolved = if auto_route { resolve_provider_auto_routed_native_family(provider) } else { resolve_provider_native_family(provider) };
    resolved == family
}

/// `listNativeProviderCandidates(providers, family, modelId, { autoRoute })`: active
/// providers of the family that serve the model, best first.
pub fn list_native_provider_candidates<'a>(providers: &'a [Value], family: NativeFamily, model_id: Option<&str>, auto_route: bool) -> Vec<&'a Value> {
    let mut out: Vec<&Value> = providers
        .iter()
        .filter(|p| is_active_provider(p))
        .filter(|p| family_matches(p, family, auto_route))
        .filter(|p| provider_supports_model(p, model_id))
        .collect();
    out.sort_by(|l, r| compare_provider_candidates(l, r, model_id));
    out
}

/// `selectBestNativeProvider(providers, family, modelId, { autoRoute })`: the best
/// candidate that is not cooling down.
pub fn select_best_native_provider<'a>(providers: &'a [Value], family: NativeFamily, model_id: Option<&str>, auto_route: bool) -> Option<&'a Value> {
    let mut candidates: Vec<&Value> = providers
        .iter()
        .filter(|p| !is_native_provider_cooling_down(&provider_id(p), model_id))
        .filter(|p| is_active_provider(p))
        .filter(|p| family_matches(p, family, auto_route))
        .filter(|p| provider_supports_model(p, model_id))
        .collect();
    candidates.sort_by(|l, r| compare_provider_candidates(l, r, model_id));
    candidates.into_iter().next()
}

/// `findNativeProviderCandidateById(candidates, providerId)`
pub fn find_native_provider_candidate_by_id<'a>(candidates: &[&'a Value], provider_id_wanted: &str) -> Option<&'a Value> {
    let wanted = js_trim(provider_id_wanted);
    if wanted.is_empty() {
        return None;
    }
    candidates.iter().copied().find(|p| p.get("id").and_then(Value::as_str) == Some(wanted))
}
