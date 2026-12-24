//! Small JS-semantics helpers shared by the data manager submodules.

use std::cmp::Ordering;

use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{Map, Value};

/// A JSON number the way `JSON.stringify` would print a JS number: integral values
/// without a fractional part, NaN/Infinity as `null`.
pub(crate) fn num(n: f64) -> Value {
    if n.is_finite() && n.fract() == 0.0 && n.abs() < 9.007_199_254_740_992e15 {
        Value::from(n as i64)
    } else {
        serde_json::Number::from_f64(n).map(Value::Number).unwrap_or(Value::Null)
    }
}

/// `value === n` for a JSON value against a JS number.
pub(crate) fn num_eq(n: f64, v: Option<&Value>) -> bool {
    matches!(v, Some(Value::Number(x)) if x.as_f64() == Some(n))
}

/// `typeof v === 'number'` -> the number.
pub(crate) fn as_num(v: Option<&Value>) -> Option<f64> {
    match v {
        Some(Value::Number(n)) => n.as_f64(),
        _ => None,
    }
}

/// `obj?.[key]` where `obj` may be anything (non-objects yield undefined).
pub(crate) fn field<'a>(obj: Option<&'a Value>, key: &str) -> Option<&'a Value> {
    obj.and_then(|v| v.as_object()).and_then(|m| m.get(key))
}

/// `Object.entries(v)` for objects and arrays (other values give nothing).
pub(crate) fn entries(v: Option<&Value>) -> Vec<(String, &Value)> {
    match v {
        Some(Value::Object(m)) => m.iter().map(|(k, v)| (k.clone(), v)).collect(),
        Some(Value::Array(a)) => a.iter().enumerate().map(|(i, v)| (i.to_string(), v)).collect(),
        _ => Vec::new(),
    }
}

/// `{ ...v }`: objects copy, arrays spread to index keys, strings to one key per
/// UTF-16 unit (as JS does); everything else spreads to `{}`.
pub(crate) fn spread(v: Option<&Value>) -> Map<String, Value> {
    match v {
        Some(Value::Object(m)) => m.clone(),
        Some(Value::Array(a)) => a.iter().enumerate().map(|(i, v)| (i.to_string(), v.clone())).collect(),
        Some(Value::String(s)) => s
            .encode_utf16()
            .enumerate()
            .map(|(i, u)| (i.to_string(), Value::String(String::from_utf16_lossy(&[u]))))
            .collect(),
        _ => Map::new(),
    }
}

/// `str.slice(0, n)` in UTF-16 code units (never splits a surrogate pair).
pub(crate) fn slice_utf16(s: &str, n: usize) -> String {
    let mut units = 0usize;
    let mut end = 0usize;
    for (idx, ch) in s.char_indices() {
        let w = ch.len_utf16();
        if units + w > n {
            return s[..idx].to_string();
        }
        units += w;
        end = idx + ch.len_utf8();
    }
    s[..end].to_string()
}

static ISO_LIKE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"^([+-]\d{6}|\d{4})(?:-(\d{2})(?:-(\d{2}))?)?(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?$")
        .expect("valid regex")
});

/// `Number.isFinite(Date.parse(s))`, close to Bun/JavaScriptCore: strict RFC 3339 /
/// RFC 2822 via chrono, plus the lenient ISO forms JSC accepts (day 1..31 in any month).
pub(crate) fn js_date_parses(s: &str) -> bool {
    if crate::support::js::date_parse(s).is_some() {
        return true;
    }
    let t = s.trim();
    let Some(c) = ISO_LIKE.captures(t) else { return false };
    let in_range = |i: usize, lo: u32, hi: u32| -> bool {
        match c.get(i) {
            None => true,
            Some(m) => m.as_str().parse::<u32>().map(|v| v >= lo && v <= hi).unwrap_or(false),
        }
    };
    in_range(2, 1, 12) && in_range(3, 1, 31) && in_range(4, 0, 24) && in_range(5, 0, 59) && in_range(6, 0, 59)
}

static DAY_BUCKET: Lazy<Regex> = Lazy::new(|| Regex::new(r"^\d{4}-\d{2}-\d{2}$").expect("valid regex"));

/// `/^\d{4}-\d{2}-\d{2}$/.test(v)`
pub(crate) fn is_day_bucket_shape(v: &str) -> bool {
    DAY_BUCKET.is_match(v)
}

/// ICU-root-like ordering used by `String.prototype.localeCompare` for the ids we sort:
/// whitespace < punctuation < symbols < digits < letters, case-insensitive first, then
/// lowercase before uppercase.
pub(crate) fn locale_compare(a: &str, b: &str) -> Ordering {
    const PUNCT: &str = "_-,;:!?.'\"()[]{}@*/\\&#%`^+<=>|~$";
    fn primary(c: char) -> (u8, u32, u32) {
        if c.is_whitespace() {
            return (0, c as u32, 0);
        }
        if let Some(pos) = PUNCT.find(c) {
            return (1, pos as u32, 0);
        }
        if c.is_ascii_digit() {
            return (3, c as u32, 0);
        }
        if c.is_alphabetic() {
            let lower = c.to_lowercase().next().unwrap_or(c);
            return (4, lower as u32, 0);
        }
        (2, c as u32, 0)
    }
    let pa: Vec<_> = a.chars().map(primary).collect();
    let pb: Vec<_> = b.chars().map(primary).collect();
    match pa.cmp(&pb) {
        Ordering::Equal => {}
        other => return other,
    }
    // Tertiary: lowercase sorts before uppercase.
    let ta: Vec<bool> = a.chars().map(|c| c.is_uppercase()).collect();
    let tb: Vec<bool> = b.chars().map(|c| c.is_uppercase()).collect();
    ta.cmp(&tb).then_with(|| a.cmp(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locale_order_matches_bun() {
        // Bun: ["b","B","a","A","_x","-y","1","Z"].sort(localeCompare)
        let mut v = vec!["b", "B", "a", "A", "_x", "-y", "1", "Z"];
        v.sort_by(|a, b| locale_compare(a, b));
        assert_eq!(v, vec!["_x", "-y", "1", "a", "A", "b", "B", "Z"]);
    }

    #[test]
    fn date_parsing_matches_jsc() {
        assert!(js_date_parses("2024-02-31T00:00:00.000Z"));
        assert!(!js_date_parses("2024-02-32T00:00:00.000Z"));
        assert!(!js_date_parses("2024-02-00T00:00:00.000Z"));
        assert!(!js_date_parses("2024-00-10T00:00:00.000Z"));
        assert!(!js_date_parses("not a date"));
        assert!(!js_date_parses("2024-01-01T25:00:00Z"));
        assert!(!js_date_parses("1700000000000"));
        assert!(js_date_parses("2024"));
        assert!(js_date_parses("2025-06-15T12:00:00.000Z"));
    }

    #[test]
    fn numbers_and_slices() {
        assert_eq!(num(5.0).to_string(), "5");
        assert_eq!(num(0.5).to_string(), "0.5");
        assert_eq!(num(f64::NAN), Value::Null);
        assert_eq!(slice_utf16("abc", 2), "ab");
        assert_eq!(slice_utf16("a😀b", 2), "a");
        assert_eq!(slice_utf16("a😀b", 3), "a😀");
    }
}
