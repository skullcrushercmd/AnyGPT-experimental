//! Environment access with the same semantics as the TS code's `process.env` reads.

use crate::support::js::js_number_str;

/// Raw env var (`process.env.X`), None when unset.
pub fn raw(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// Non-empty trimmed env var.
pub fn str_opt(name: &str) -> Option<String> {
    raw(name).map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

pub fn str_or(name: &str, default: &str) -> String {
    str_opt(name).unwrap_or_else(|| default.to_string())
}

/// `Number(process.env.X ?? default)` — note `Number('')` is 0 like JS.
pub fn number(name: &str, default: f64) -> f64 {
    match raw(name) {
        None => default,
        Some(s) => js_number_str(&s),
    }
}

/// `Number(process.env.X)` when finite, else default (the common
/// `Number.isFinite(raw) ? raw : default` pattern).
pub fn finite_or(name: &str, default: f64) -> f64 {
    let n = number(name, default);
    if n.is_finite() {
        n
    } else {
        default
    }
}

/// `Math.max(min, Number(process.env.X ?? d) || d)`
pub fn number_or_default_min(name: &str, default: f64, min: f64) -> f64 {
    let n = number(name, default);
    let n = if n == 0.0 || n.is_nan() { default } else { n };
    n.max(min)
}

/// `process.env.X === '1' || process.env.X === 'true'`
pub fn flag(name: &str) -> bool {
    matches!(raw(name).as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref(), Some("1") | Some("true") | Some("yes") | Some("on"))
}

/// Boolean with default: '0'/'false'/'no'/'off' -> false, '1'/'true'/'yes'/'on' -> true.
pub fn bool_or(name: &str, default: bool) -> bool {
    match raw(name).as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("1") | Some("true") | Some("yes") | Some("on") => true,
        Some("0") | Some("false") | Some("no") | Some("off") => false,
        _ => default,
    }
}

pub fn is_test() -> bool {
    raw("NODE_ENV").as_deref() == Some("test")
}

pub fn node_env() -> String {
    raw("NODE_ENV").unwrap_or_default()
}

/// Comma separated list, trimmed, empties dropped.
pub fn list(name: &str) -> Vec<String> {
    raw(name)
        .map(|s| s.split(',').map(|p| p.trim().to_string()).filter(|p| !p.is_empty()).collect())
        .unwrap_or_default()
}
