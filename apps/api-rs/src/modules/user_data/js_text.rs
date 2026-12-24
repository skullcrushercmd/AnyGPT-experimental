//! JS string semantics shared by the user-data / plan / middleware ports:
//! `String.prototype.trim` whitespace, UTF-16 `length`, `parseInt(x, 10)`.

/// JS `WhiteSpace` + `LineTerminator` (what `trim()` and `\s` strip).
pub(crate) fn is_js_whitespace(c: char) -> bool {
    matches!(
        c,
        '\u{0009}' | '\u{000A}' | '\u{000B}' | '\u{000C}' | '\u{000D}' | '\u{0020}' | '\u{00A0}' | '\u{1680}'
            | '\u{2000}'..='\u{200A}'
            | '\u{2028}' | '\u{2029}' | '\u{202F}' | '\u{205F}' | '\u{3000}' | '\u{FEFF}'
    )
}

/// `s.trim()`
pub(crate) fn js_trim(s: &str) -> &str {
    s.trim_matches(is_js_whitespace)
}

/// `s.length` (UTF-16 code units).
pub(crate) fn js_len(s: &str) -> usize {
    s.encode_utf16().count()
}

/// `s.length > max` without counting the whole string when it is clearly short
/// (a UTF-16 length never exceeds the UTF-8 byte length).
pub(crate) fn js_len_exceeds(s: &str, max: usize) -> bool {
    s.len() > max && js_len(s) > max
}

/// `parseInt(s, 10)`: optional leading whitespace and sign, then decimal digits.
pub(crate) fn js_parse_int(s: &str) -> f64 {
    let t = s.trim_start_matches(is_js_whitespace);
    let (neg, rest) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    let digits: &str = &rest[..rest.bytes().take_while(|b| b.is_ascii_digit()).count()];
    if digits.is_empty() {
        return f64::NAN;
    }
    let v = digits.parse::<f64>().unwrap_or(f64::NAN);
    if neg {
        -v
    } else {
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers() {
        assert_eq!(js_trim("\u{feff} a \n"), "a");
        assert_eq!(js_len("a😀"), 3);
        assert!(!js_len_exceeds("😀", 2));
        assert!(js_len_exceeds("😀😀", 3));
        assert_eq!(js_parse_int(" 12.9px"), 12.0);
        assert_eq!(js_parse_int("-3"), -3.0);
        assert_eq!(js_parse_int("1e+21"), 1.0);
        assert!(js_parse_int("true").is_nan());
        assert!(js_parse_int("").is_nan());
    }
}
