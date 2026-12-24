//! Port of `apps/api/modules/errorExclusion.ts`.
//!
//! Loads lower-cased substring patterns from `excluded-errors.json` (resolved against the
//! process cwd, like `path.resolve`) and hot-reloads them every 30 s. Errors matching a
//! pattern do not count toward disabling a provider.
//!
//! Fixes:
//! - When the file was missing or invalid, TS never advanced `lastLoaded`, so *every*
//!   `isExcludedError` call did a synchronous disk read and (because `lastLoaded` stayed
//!   0) logged the warning again. Failed loads now also wait for the 30 s reload interval
//!   and the warning is logged once until a load succeeds.
//! - The file is read outside the lock, so concurrent callers never block on disk I/O.

use std::path::PathBuf;

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::Value;

use crate::support::js::now_ms;

const RELOAD_INTERVAL_MS: i64 = 30_000;

static CONFIG_PATH: Lazy<PathBuf> = Lazy::new(|| {
    std::env::current_dir()
        .map(|d| d.join("excluded-errors.json"))
        .unwrap_or_else(|_| PathBuf::from("excluded-errors.json"))
});

struct State {
    patterns: Vec<String>,
    /// Time of the last successful load (0 = never).
    last_loaded: i64,
    /// Time of the last attempt, successful or not.
    last_attempt: i64,
    warned: bool,
}

static STATE: Lazy<Mutex<State>> = Lazy::new(|| {
    let state = Mutex::new(State {
        patterns: Vec::new(),
        last_loaded: 0,
        last_attempt: 0,
        warned: false,
    });
    load_patterns_into(&state);
    state
});

fn parse_patterns(raw: &str) -> Result<Vec<String>, String> {
    let parsed: Value = serde_json::from_str(raw).map_err(|e| e.to_string())?;
    Ok(match parsed.get("patterns") {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .filter(|p| !p.trim().is_empty())
            .map(|p| p.to_lowercase())
            .collect(),
        _ => Vec::new(),
    })
}

fn load_patterns_into(state: &Mutex<State>) {
    let now = now_ms();
    state.lock().last_attempt = now;
    let result = std::fs::read_to_string(&*CONFIG_PATH)
        .map_err(|e| e.to_string())
        .and_then(|raw| parse_patterns(&raw));
    let mut st = state.lock();
    match result {
        Ok(patterns) => {
            st.patterns = patterns;
            st.last_loaded = now_ms();
            st.warned = false;
        }
        Err(message) => {
            // Keep existing patterns if a reload fails.
            if st.last_loaded == 0 && !st.warned {
                st.warned = true;
                tracing::warn!(
                    "[ErrorExclusion] Could not load {}: {}. No errors will be excluded.",
                    CONFIG_PATH.display(),
                    message
                );
            }
        }
    }
}

fn matches_patterns(patterns: &[String], message: &str) -> bool {
    if patterns.is_empty() {
        return false;
    }
    let message = message.to_lowercase();
    if message.is_empty() {
        return false;
    }
    patterns.iter().any(|p| message.contains(p.as_str()))
}

/// `isExcludedError(error)` for an error message: true when it matches an excluded
/// pattern, i.e. it should NOT count toward provider disabling.
pub fn is_excluded_error(message: &str) -> bool {
    let due = {
        let st = STATE.lock();
        now_ms() - st.last_attempt > RELOAD_INTERVAL_MS
    };
    if due {
        load_patterns_into(&STATE);
    }
    let st = STATE.lock();
    matches_patterns(&st.patterns, message)
}

/// `isExcludedError(error)` for a loose value: uses `error.message` when it is truthy,
/// else `String(error)` (like `String(error?.message || error || '')`).
pub fn is_excluded_error_value(error: &Value) -> bool {
    use crate::support::js::{js_string, truthy};
    let message = match error.get("message") {
        Some(m) if truthy(Some(m)) => js_string(m),
        _ if truthy(Some(error)) => js_string(error),
        _ => String::new(),
    };
    is_excluded_error(&message)
}

/// `reloadExcludedErrors()`: force a reload from disk.
pub fn reload_excluded_errors() {
    load_patterns_into(&STATE);
    let count = STATE.lock().patterns.len();
    tracing::info!(
        "[ErrorExclusion] Reloaded {} patterns from {}",
        count,
        CONFIG_PATH.display()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_match() {
        let patterns =
            parse_patterns(r#"{"patterns":["429"," ",5,"RESOURCE_EXHAUSTED","Rate Limit"]}"#)
                .unwrap();
        assert_eq!(patterns, vec!["429", "resource_exhausted", "rate limit"]);
        assert!(matches_patterns(&patterns, "Got status 429 from upstream"));
        assert!(matches_patterns(&patterns, "RATE LIMIT hit"));
        assert!(!matches_patterns(&patterns, "bad request"));
        assert!(!matches_patterns(&patterns, ""));
        assert!(!matches_patterns(&[], "429"));
        assert_eq!(
            parse_patterns(r#"{"other":1}"#).unwrap(),
            Vec::<String>::new()
        );
        assert!(parse_patterns("not json").is_err());
    }
}
