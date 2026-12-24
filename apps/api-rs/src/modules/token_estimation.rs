//! Port of `apps/api/modules/tokenEstimation.ts`.
//!
//! Shared token-counting heuristics: ~4 UTF-16 code units per text token, base64 media
//! sized per KiB, fixed fallbacks for remote image URLs / audio without data.
//!
//! Lengths are counted in UTF-16 code units like JS `string.length`, and
//! `JSON.stringify` is reproduced by [`js_json_stringify`], so estimates match the TS
//! exactly (including for non-ASCII text and integral floats).
//!
//! Note: Rust cannot tell a missing `content` from `content: null` (both are
//! `Value::Null`); it is estimated like the TS estimates an explicit `null` (`"null"`,
//! 1 token). The TS gave 0 for a missing field.
//!
//! Fixes:
//! - The data-URL scan runs on the linear-time `regex` engine (no backtracking blow-up
//!   on multi-megabyte inline payloads) and counts the stripped text length without
//!   building the replaced string.

use once_cell::sync::Lazy;
use regex::Regex;
use serde::Serialize;
use serde_json::Value;

use crate::providers::interfaces::IMessage;
use crate::support::js::{js_number_str, js_string, truthy};

// --- Environment utilities ---

/// `Number(process.env[name])` when finite and >= 0, else `fallback` (unset -> fallback).
pub fn read_env_number(name: &str, fallback: f64) -> f64 {
    match std::env::var(name) {
        Err(_) => fallback,
        Ok(raw) => {
            let value = js_number_str(&raw);
            if value.is_finite() && value >= 0.0 {
                value
            } else {
                fallback
            }
        }
    }
}

pub fn read_env_bool(name: &str, fallback: bool) -> bool {
    match std::env::var(name) {
        Err(_) => fallback,
        Ok(raw) => match raw.trim().to_lowercase().as_str() {
            "1" | "true" | "yes" | "y" | "on" => true,
            "0" | "false" | "no" | "n" | "off" => false,
            _ => fallback,
        },
    }
}

/// Comma separated env list; None when unset/empty or no items remain.
pub fn read_env_csv(name: &str) -> Option<Vec<String>> {
    let raw = std::env::var(name).ok().filter(|s| !s.is_empty())?;
    let items: Vec<String> = raw.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    if items.is_empty() {
        None
    } else {
        Some(items)
    }
}

// --- Constants ---

/// `/data:([^;\s]+);base64,([A-Za-z0-9+/=_-]+)/gi`
pub static BASE64_DATA_URL_GLOBAL: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)data:([^;\s]+);base64,([A-Za-z0-9+/=_-]+)").expect("regex"));
static DATA_URL_EXACT: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)^data:([^;\s]+);base64,([A-Za-z0-9+/=_-]+)$").expect("regex"));

pub static IMAGE_INPUT_TOKENS_PER_KB: Lazy<f64> = Lazy::new(|| read_env_number("IMAGE_INPUT_TOKENS_PER_KB", 4.0));
pub static IMAGE_OUTPUT_TOKENS_PER_KB: Lazy<f64> = Lazy::new(|| read_env_number("IMAGE_OUTPUT_TOKENS_PER_KB", 8.0));
pub static AUDIO_INPUT_TOKENS_PER_KB: Lazy<f64> = Lazy::new(|| read_env_number("AUDIO_INPUT_TOKENS_PER_KB", 2.0));
pub static AUDIO_OUTPUT_TOKENS_PER_KB: Lazy<f64> = Lazy::new(|| read_env_number("AUDIO_OUTPUT_TOKENS_PER_KB", 4.0));
pub static IMAGE_URL_FALLBACK_TOKENS: Lazy<f64> = Lazy::new(|| read_env_number("IMAGE_URL_FALLBACK_TOKENS", 512.0));
pub static AUDIO_DATA_FALLBACK_TOKENS: Lazy<f64> = Lazy::new(|| read_env_number("AUDIO_DATA_FALLBACK_TOKENS", 256.0));
pub static IMAGE_MIN_TOKENS: Lazy<f64> = Lazy::new(|| read_env_number("IMAGE_MIN_TOKENS", 0.0));
pub static AUDIO_MIN_TOKENS: Lazy<f64> = Lazy::new(|| read_env_number("AUDIO_MIN_TOKENS", 0.0));

// --- Types ---

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct TokenBreakdown {
    pub total: f64,
    #[serde(rename = "textTokens")]
    pub text_tokens: f64,
    #[serde(rename = "imageTokens")]
    pub image_tokens: f64,
    #[serde(rename = "audioTokens")]
    pub audio_tokens: f64,
}

impl TokenBreakdown {
    fn add(&mut self, other: &TokenBreakdown) {
        self.text_tokens += other.text_tokens;
        self.image_tokens += other.image_tokens;
        self.audio_tokens += other.audio_tokens;
    }
    fn finish(mut self) -> Self {
        self.total = self.text_tokens + self.image_tokens + self.audio_tokens;
        self
    }
}

/// `'input' | 'output'`; the TS default for text estimates is `'output'`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Direction {
    Input,
    #[default]
    Output,
}

// --- JS helpers ---

/// JS `string.length` (UTF-16 code units).
pub fn js_len(s: &str) -> usize {
    // ASCII fast path; otherwise count supplementary-plane chars twice.
    if s.is_ascii() {
        return s.len();
    }
    s.chars().map(|c| c.len_utf16()).sum()
}

/// JS `s.slice(0, n)` in UTF-16 units (never splits a surrogate pair: a cut inside one
/// keeps the pair out, where JS would leave a lone surrogate).
pub fn js_slice_prefix(s: &str, n: usize) -> &str {
    let mut units = 0;
    for (i, c) in s.char_indices() {
        units += c.len_utf16();
        if units > n {
            return &s[..i];
        }
    }
    s
}

/// JS `s.slice(-n)` in UTF-16 units (same surrogate rule as [`js_slice_prefix`]).
pub fn js_slice_suffix(s: &str, n: usize) -> &str {
    if n == 0 {
        // `slice(-0)` is the whole string in JS.
        return s;
    }
    let mut units = 0;
    for (i, c) in s.char_indices().rev() {
        units += c.len_utf16();
        if units > n {
            return &s[i + c.len_utf8()..];
        }
    }
    s
}

/// `value.replace(/\s+/g, ' ').trim()` with JS whitespace semantics.
pub fn js_collapse_whitespace(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut in_ws = false;
    for c in value.chars() {
        if is_ws(c) {
            in_ws = true;
        } else {
            if in_ws && !out.is_empty() {
                out.push(' ');
            }
            in_ws = false;
            out.push(c);
        }
    }
    out
}

/// JS `Number.prototype.toString()` for finite and non-finite numbers.
pub fn js_number_display(n: f64) -> String {
    if n.is_nan() {
        return "NaN".into();
    }
    if n.is_infinite() {
        return if n > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    if n == 0.0 {
        return "0".into();
    }
    let neg = n < 0.0;
    // Shortest round-trip digits via `{:e}` ("d.ddde±x").
    let sci = format!("{:e}", n.abs());
    let (mant, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let e: i32 = exp.parse().unwrap_or(0);
    let k = digits.len() as i32;
    let pos = e + 1; // JS "n"
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if k <= pos && pos <= 21 {
        out.push_str(&digits);
        out.push_str(&"0".repeat((pos - k) as usize));
    } else if 0 < pos && pos <= 21 {
        out.push_str(&digits[..pos as usize]);
        out.push('.');
        out.push_str(&digits[pos as usize..]);
    } else if -6 < pos && pos <= 0 {
        out.push_str("0.");
        out.push_str(&"0".repeat((-pos) as usize));
        out.push_str(&digits);
    } else {
        out.push_str(&digits[..1]);
        if k > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if pos > 0 { '+' } else { '-' });
        out.push_str(&(pos - 1).abs().to_string());
    }
    out
}

/// `JSON.stringify(value)` with JS number formatting (`1.0` -> `1`, `1e21` -> `1e+21`).
pub fn js_json_stringify(value: &Value) -> String {
    let mut out = String::new();
    write_json(value, &mut out);
    out
}

fn write_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                out.push_str(&n.to_string());
            } else {
                let f = n.as_f64().unwrap_or(f64::NAN);
                if f.is_finite() {
                    out.push_str(&js_number_display(f));
                } else {
                    out.push_str("null");
                }
            }
        }
        Value::String(s) => out.push_str(&serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into())),
        Value::Array(a) => {
            out.push('[');
            for (i, v) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json(v, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            for (i, (k, v)) in m.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".into()));
                out.push(':');
                write_json(v, out);
            }
            out.push('}');
        }
    }
}

fn is_ws(c: char) -> bool {
    crate::modules::error_classification::is_js_whitespace(c)
}

// --- Functions ---

pub fn estimate_tokens_from_base64_payload(payload: &str, tokens_per_kb: f64, min_tokens: f64) -> f64 {
    if payload.is_empty() {
        return min_tokens;
    }
    let cleaned_len: usize = payload.chars().filter(|c| !is_ws(*c)).map(|c| c.len_utf16()).sum();
    if cleaned_len == 0 {
        return min_tokens;
    }
    let bytes = ((cleaned_len as f64 * 3.0) / 4.0).floor().max(0.0);
    let tokens = ((bytes / 1024.0) * tokens_per_kb).ceil();
    tokens.max(min_tokens)
}

fn media_tokens(mime_type: &str, payload: &str, direction: Direction) -> (f64, f64) {
    let mime = mime_type.to_lowercase();
    if mime.starts_with("image/") {
        let per_kb = if direction == Direction::Input { *IMAGE_INPUT_TOKENS_PER_KB } else { *IMAGE_OUTPUT_TOKENS_PER_KB };
        return (estimate_tokens_from_base64_payload(payload, per_kb, *IMAGE_MIN_TOKENS), 0.0);
    }
    if mime.starts_with("audio/") {
        let per_kb = if direction == Direction::Input { *AUDIO_INPUT_TOKENS_PER_KB } else { *AUDIO_OUTPUT_TOKENS_PER_KB };
        return (0.0, estimate_tokens_from_base64_payload(payload, per_kb, *AUDIO_MIN_TOKENS));
    }
    (0.0, 0.0)
}

pub fn estimate_tokens_from_data_url(data_url: &str, direction: Direction) -> f64 {
    match DATA_URL_EXACT.captures(data_url) {
        None => 0.0,
        Some(c) => {
            let (img, audio) = media_tokens(c.get(1).map_or("", |m| m.as_str()), c.get(2).map_or("", |m| m.as_str()), direction);
            img + audio
        }
    }
}

pub fn estimate_tokens_from_text_breakdown(text: &str, direction: Direction) -> TokenBreakdown {
    if text.is_empty() {
        return TokenBreakdown::default();
    }
    let mut image_tokens = 0.0;
    let mut audio_tokens = 0.0;
    let mut stripped_len = js_len(text);
    if text.contains("data:") {
        for c in BASE64_DATA_URL_GLOBAL.captures_iter(text) {
            let whole = c.get(0).map_or("", |m| m.as_str());
            let (img, audio) = media_tokens(c.get(1).map_or("", |m| m.as_str()), c.get(2).map_or("", |m| m.as_str()), direction);
            image_tokens += img;
            audio_tokens += audio;
            // `value.replace(BASE64_DATA_URL_GLOBAL, '[binary-data]')`
            stripped_len = stripped_len - js_len(whole) + "[binary-data]".len();
        }
    }
    let text_tokens = if stripped_len > 0 { (stripped_len as f64 / 4.0).ceil() } else { 0.0 };
    TokenBreakdown { total: 0.0, text_tokens, image_tokens, audio_tokens }.finish()
}

pub fn estimate_tokens_from_text(text: &str, direction: Direction) -> f64 {
    estimate_tokens_from_text_breakdown(text, direction).total
}

/// `String(x || '')` for a JSON value.
fn js_str_or_empty(v: Option<&Value>) -> String {
    if truthy(v) {
        v.map(js_string).unwrap_or_default()
    } else {
        String::new()
    }
}

fn first_truthy<'a>(candidates: &[Option<&'a Value>]) -> Option<&'a Value> {
    candidates.iter().flatten().copied().find(|v| truthy(Some(v)))
}

pub fn estimate_tokens_from_content_breakdown(content: &Value) -> TokenBreakdown {
    let parts = match content {
        Value::String(s) => return estimate_tokens_from_text_breakdown(s, Direction::Input),
        Value::Array(parts) => parts,
        other => return estimate_tokens_from_text_breakdown(&js_json_stringify(other), Direction::Input),
    };
    let mut acc = TokenBreakdown::default();
    for part in parts {
        let Some(obj) = part.as_object() else { continue };
        let kind = js_str_or_empty(obj.get("type")).to_lowercase();
        if kind == "text" || kind == "input_text" {
            let text = js_str_or_empty(obj.get("text"));
            acc.add(&estimate_tokens_from_text_breakdown(&text, Direction::Input));
            continue;
        }
        if kind == "image_url" || kind == "input_image" {
            let image_url = obj.get("image_url");
            let url = first_truthy(&[
                image_url.and_then(|v| v.get("url")),
                image_url,
                obj.get("url"),
                obj.get("image").and_then(|v| v.get("url")),
            ]);
            match url.and_then(|u| u.as_str()) {
                Some(u) if u.starts_with("data:") => {
                    if let Some(c) = DATA_URL_EXACT.captures(u) {
                        let mime = c.get(1).map_or("", |m| m.as_str()).to_lowercase();
                        let payload = c.get(2).map_or("", |m| m.as_str());
                        if mime.starts_with("image/") {
                            acc.image_tokens +=
                                estimate_tokens_from_base64_payload(payload, *IMAGE_INPUT_TOKENS_PER_KB, *IMAGE_MIN_TOKENS);
                        } else if mime.starts_with("audio/") {
                            acc.audio_tokens +=
                                estimate_tokens_from_base64_payload(payload, *AUDIO_INPUT_TOKENS_PER_KB, *AUDIO_MIN_TOKENS);
                        } else {
                            acc.text_tokens += estimate_tokens_from_data_url(u, Direction::Input);
                        }
                    }
                }
                Some(u) if !u.is_empty() => acc.image_tokens += *IMAGE_URL_FALLBACK_TOKENS,
                _ => {}
            }
            continue;
        }
        if kind == "input_audio" || kind == "audio" {
            let data = first_truthy(&[
                obj.get("input_audio").and_then(|v| v.get("data")),
                obj.get("audio").and_then(|v| v.get("data")),
                obj.get("data"),
            ]);
            match data.and_then(|d| d.as_str()) {
                Some(d) if !d.is_empty() => {
                    acc.audio_tokens += estimate_tokens_from_base64_payload(d, *AUDIO_INPUT_TOKENS_PER_KB, *AUDIO_MIN_TOKENS)
                }
                _ => acc.audio_tokens += *AUDIO_DATA_FALLBACK_TOKENS,
            }
            continue;
        }
        acc.add(&estimate_tokens_from_text_breakdown(&js_json_stringify(part), Direction::Input));
    }
    acc.finish()
}

pub fn estimate_tokens_from_content(content: &Value) -> f64 {
    estimate_tokens_from_content_breakdown(content).total
}

pub fn estimate_tokens_from_messages_breakdown(messages: &[IMessage]) -> TokenBreakdown {
    let mut acc = TokenBreakdown::default();
    for m in messages {
        acc.add(&estimate_tokens_from_content_breakdown(&m.content));
    }
    acc.finish()
}

/// Same as [`estimate_tokens_from_messages_breakdown`] for raw JSON messages
/// (`{ role, content }` objects); a missing `content` counts as nothing, like the TS.
pub fn estimate_tokens_from_message_values_breakdown(messages: &[Value]) -> TokenBreakdown {
    let mut acc = TokenBreakdown::default();
    for m in messages {
        if let Some(c) = m.get("content") {
            acc.add(&estimate_tokens_from_content_breakdown(c));
        }
    }
    acc.finish()
}

#[cfg(test)]
#[path = "token_estimation/parity_tests.rs"]
mod parity_tests;
