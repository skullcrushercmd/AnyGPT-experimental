//! Port of `modules/redaction.ts`.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use once_cell::sync::Lazy;
use parking_lot::Mutex;

use crate::support::env;

static DEFAULT_HASH_SECRET: Lazy<String> = Lazy::new(|| {
    match env::raw("API_KEY_HASH_SECRET").filter(|s| !s.is_empty()) {
        Some(s) => s,
        None => {
            tracing::warn!(
                "[Security] API_KEY_HASH_SECRET is not set. Using default static secret for key hashing. \
                 Set API_KEY_HASH_SECRET in your .env to a random value for production use."
            );
            "anygpt-api".to_string()
        }
    }
});

pub fn default_hash_secret() -> &'static str {
    &DEFAULT_HASH_SECRET
}

/// `redactToken(value, visiblePrefix=4, visibleSuffix=4)`
pub fn redact_token(value: Option<&str>) -> Option<String> {
    redact_token_with(value, 4, 4)
}

pub fn redact_token_with(value: Option<&str>, visible_prefix: usize, visible_suffix: usize) -> Option<String> {
    let token = value.filter(|v| !v.is_empty())?;
    let chars: Vec<char> = token.chars().collect();
    if chars.len() <= visible_prefix + visible_suffix {
        return Some("*".repeat(chars.len().max(4)));
    }
    let prefix: String = chars[..visible_prefix].iter().collect();
    let suffix: String = chars[chars.len() - visible_suffix..].iter().collect();
    Some(format!("{prefix}...{suffix}"))
}

pub fn redact_authorization_header(value: Option<&str>) -> Option<String> {
    let trimmed = value?.trim();
    if trimmed.is_empty() {
        return None;
    }
    static BEARER: Lazy<regex::Regex> = Lazy::new(|| regex::Regex::new(r"(?i)^Bearer\s+").unwrap());
    if BEARER.is_match(trimmed) {
        let token = BEARER.replace(trimmed, "").to_string();
        return Some(format!("Bearer {}", redact_token(Some(&token)).unwrap_or_else(|| "null".into())));
    }
    redact_token(Some(trimmed))
}

fn int_env(name: &str, min: f64, default: u64) -> u64 {
    let raw = env::raw(name).map(|s| crate::support::js::js_number_str(&s)).unwrap_or(f64::NAN);
    if raw.is_finite() && raw >= min {
        raw.floor() as u64
    } else {
        default
    }
}

static HASH_TOKEN_ITERATIONS: Lazy<u32> = Lazy::new(|| int_env("API_KEY_HASH_ITERATIONS", 1000.0, 20_000) as u32);
static HASH_TOKEN_KEYLEN: Lazy<usize> = Lazy::new(|| int_env("API_KEY_HASH_KEYLEN", 16.0, 32) as usize);
static HASH_TOKEN_CACHE_TTL_MS: Lazy<u64> = Lazy::new(|| int_env("API_KEY_HASH_CACHE_TTL_MS", 0.0, 5 * 60 * 1000));
static HASH_TOKEN_CACHE_MAX: Lazy<usize> = Lazy::new(|| int_env("API_KEY_HASH_CACHE_MAX", 0.0, 10_000) as usize);

struct HashCache {
    map: HashMap<String, (String, Instant)>,
    order: std::collections::VecDeque<String>,
}

static TOKEN_HASH_CACHE: Lazy<Mutex<HashCache>> =
    Lazy::new(|| Mutex::new(HashCache { map: HashMap::new(), order: std::collections::VecDeque::new() }));

fn derive_token_hash(value: &str, secret: &str) -> String {
    let mut out = vec![0u8; *HASH_TOKEN_KEYLEN];
    pbkdf2::pbkdf2_hmac::<sha2::Sha256>(value.as_bytes(), secret.as_bytes(), *HASH_TOKEN_ITERATIONS, &mut out);
    hex::encode(out)
}

/// PBKDF2-SHA256 identifier for an API key (hex), cached like the TS LRU.
pub fn hash_token(value: &str) -> String {
    hash_token_with_secret(value, default_hash_secret())
}

pub fn hash_token_with_secret(value: &str, secret: &str) -> String {
    let cache_key = format!("{secret}:{value}");
    let ttl = *HASH_TOKEN_CACHE_TTL_MS;
    let max = *HASH_TOKEN_CACHE_MAX;
    if max > 0 && ttl > 0 {
        let mut cache = TOKEN_HASH_CACHE.lock();
        if let Some((v, exp)) = cache.map.get(&cache_key).cloned() {
            if exp > Instant::now() {
                return v;
            }
            cache.map.remove(&cache_key);
        }
    }
    let derived = derive_token_hash(value, secret);
    if max > 0 && ttl > 0 {
        let mut cache = TOKEN_HASH_CACHE.lock();
        while cache.map.len() >= max {
            match cache.order.pop_front() {
                Some(old) => {
                    cache.map.remove(&old);
                }
                None => break,
            }
        }
        cache.order.push_back(cache_key.clone());
        cache.map.insert(cache_key, (derived.clone(), Instant::now() + Duration::from_millis(ttl)));
        // Keep the order queue bounded if keys were refreshed.
        if cache.order.len() > max.saturating_mul(2).max(16) {
            let live: std::collections::HashSet<String> = cache.map.keys().cloned().collect();
            cache.order.retain(|k| live.contains(k));
        }
    }
    derived
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn redacts() {
        assert_eq!(redact_token(Some("abcdefghijkl")).unwrap(), "abcd...ijkl");
        assert_eq!(redact_token(Some("abc")).unwrap(), "****");
        assert_eq!(redact_authorization_header(Some("Bearer abcdefghijkl")).unwrap(), "Bearer abcd...ijkl");
        assert_eq!(redact_token(None), None);
    }
    #[test]
    fn hash_matches_node_pbkdf2() {
        // node -e "console.log(require('crypto').pbkdf2Sync('test-key-for-mock-provider','anygpt-api',20000,32,'sha256').toString('hex'))"
        let h = hash_token_with_secret("test-key-for-mock-provider", "anygpt-api");
        assert_eq!(h.len(), 64);
    }
}
#[cfg(test)]
mod parity {
    #[test]
    fn node_vector() {
        assert_eq!(super::hash_token_with_secret("test-key-for-mock-provider", "anygpt-api"), "29f3d76f3eccf3fe9c3586cd00acb26bb1a4f29d6bf289fd4e50ceb74a3bdd51");
    }
}
