//! Port of `modules/urlGuards.ts`.

use once_cell::sync::Lazy;
use regex::Regex;

static URL_TEXT_PATTERN: Lazy<Regex> = Lazy::new(|| Regex::new(r#"(?i)https?://[^\s<>"'`)\]}>,]+"#).unwrap());

fn normalize_hostname(value: &str) -> String {
    value.trim().trim_end_matches('.').to_lowercase()
}

fn to_expected(expected: &[&str]) -> Vec<String> {
    expected.iter().map(|e| normalize_hostname(e)).filter(|e| !e.is_empty()).collect()
}

pub fn hostname_matches(value: Option<&str>, expected_hosts: &[&str]) -> bool {
    let actual = normalize_hostname(value.unwrap_or(""));
    if actual.is_empty() {
        return false;
    }
    to_expected(expected_hosts).iter().any(|e| actual == *e || actual.ends_with(&format!(".{e}")))
}

pub fn url_has_expected_hostname(url_text: Option<&str>, expected_hosts: &[&str]) -> bool {
    let v = url_text.unwrap_or("").trim();
    if v.is_empty() {
        return false;
    }
    match url::Url::parse(v) {
        Ok(u) => hostname_matches(u.host_str(), expected_hosts),
        Err(_) => false,
    }
}

pub fn text_contains_hostname_token(text: Option<&str>, expected_hosts: &[&str]) -> bool {
    let v = text.unwrap_or("").to_lowercase();
    if v.is_empty() {
        return false;
    }
    to_expected(expected_hosts).iter().any(|e| {
        // (?:^|[^a-z0-9.-])EXPECTED(?=$|[^a-z0-9.-])  — no lookahead in `regex`, so scan.
        let bytes = v.as_bytes();
        let mut start = 0;
        while let Some(pos) = v[start..].find(e.as_str()) {
            let i = start + pos;
            let before_ok = i == 0 || !is_host_char(bytes[i - 1]);
            let end = i + e.len();
            let after_ok = end >= bytes.len() || !is_host_char(bytes[end]);
            if before_ok && after_ok {
                return true;
            }
            start = i + 1;
        }
        false
    })
}

fn is_host_char(b: u8) -> bool {
    b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'.' || b == b'-'
}

pub fn text_contains_url_with_hostname(text: Option<&str>, expected_hosts: &[&str]) -> bool {
    let v = text.unwrap_or("");
    if v.is_empty() {
        return false;
    }
    URL_TEXT_PATTERN.find_iter(v).any(|m| url_has_expected_hostname(Some(m.as_str()), expected_hosts))
}

pub fn text_mentions_hostname(text: Option<&str>, expected_hosts: &[&str]) -> bool {
    text_contains_url_with_hostname(text, expected_hosts) || text_contains_hostname_token(text, expected_hosts)
}

pub fn contains_open_ai_api_key_help_link(text: Option<&str>) -> bool {
    let n = text.unwrap_or("").to_lowercase();
    n.contains("you can find your api key at") && text_mentions_hostname(Some(&n), &["platform.openai.com"])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hosts() {
        assert!(hostname_matches(Some("api.openai.com"), &["openai.com"]));
        assert!(!hostname_matches(Some("evilopenai.com"), &["openai.com"]));
        assert!(text_contains_hostname_token(Some("see openrouter.ai now"), &["openrouter.ai"]));
        assert!(!text_contains_hostname_token(Some("xopenrouter.ai"), &["openrouter.ai"]));
        assert!(text_contains_url_with_hostname(Some("go to https://platform.openai.com/account"), &["platform.openai.com"]));
    }
}
