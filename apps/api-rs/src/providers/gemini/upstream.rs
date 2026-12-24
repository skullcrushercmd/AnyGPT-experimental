//! Upstream HTTP helpers shared by the Gemini, Imagen and OpenRouter clients.
//!
//! All requests go through [`crate::modules::http::http_client`]. Only the time to
//! response headers is bounded by the request timeout; bodies are read chunk by chunk
//! with an idle timeout between chunks and a hard size cap, so a slow or endless
//! upstream can neither hang a request forever nor grow memory without bound.

use std::time::Duration;

use bytes::{Bytes, BytesMut};
use once_cell::sync::Lazy;
use percent_encoding::{utf8_percent_encode, AsciiSet, NON_ALPHANUMERIC};

use crate::support::env;

/// Largest upstream body (JSON response or a single SSE line) read into memory.
/// `PROVIDER_MAX_RESPONSE_BYTES`, default 64 MiB (Gemini image output is base64 inline).
pub(crate) static MAX_RESPONSE_BYTES: Lazy<usize> = Lazy::new(|| {
    let v = env::number("PROVIDER_MAX_RESPONSE_BYTES", 64.0 * 1024.0 * 1024.0);
    if v.is_finite() && v >= 1024.0 {
        v as usize
    } else {
        64 * 1024 * 1024
    }
});

/// Error bodies are only used for messages; keep at most this much of them.
pub(crate) const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

/// `encodeURIComponent` (keeps `A-Z a-z 0-9 - _ . ! ~ * ' ( )`).
const URI_COMPONENT: &AsciiSet = &NON_ALPHANUMERIC
    .remove(b'-')
    .remove(b'_')
    .remove(b'.')
    .remove(b'!')
    .remove(b'~')
    .remove(b'*')
    .remove(b'\'')
    .remove(b'(')
    .remove(b')');

pub(crate) fn encode_uri_component(s: &str) -> String {
    utf8_percent_encode(s, URI_COMPONENT).to_string()
}

/// `response.statusText` (the canonical reason phrase).
pub(crate) fn status_text(status: reqwest::StatusCode) -> &'static str {
    status.canonical_reason().unwrap_or("")
}

/// Error text of a failed send, without the request URL.
pub(crate) fn describe_reqwest_error(e: reqwest::Error) -> String {
    let e = e.without_url();
    let mut msg = e.to_string();
    let mut src = std::error::Error::source(&e);
    while let Some(s) = src {
        let part = s.to_string();
        if !msg.contains(&part) {
            msg.push_str(": ");
            msg.push_str(&part);
        }
        src = s.source();
    }
    msg
}

/// Outcome of a failed upstream send.
#[derive(Debug)]
pub(crate) enum SendError {
    /// No response headers within the timeout.
    Timeout(u64),
    /// Connection / protocol failure.
    Transport(String),
}

/// Send and bound only the time to response headers (`0` = no bound).
pub(crate) async fn send_with_header_timeout(req: reqwest::RequestBuilder, timeout_ms: u64) -> Result<reqwest::Response, SendError> {
    if timeout_ms == 0 {
        return req.send().await.map_err(|e| SendError::Transport(describe_reqwest_error(e)));
    }
    match tokio::time::timeout(Duration::from_millis(timeout_ms), req.send()).await {
        Ok(Ok(r)) => Ok(r),
        Ok(Err(e)) => Err(SendError::Transport(describe_reqwest_error(e))),
        Err(_) => Err(SendError::Timeout(timeout_ms)),
    }
}

/// Body read failure.
#[derive(Debug)]
pub(crate) enum BodyError {
    TooLarge(usize),
    Idle(u64),
    Transport(String),
}

impl std::fmt::Display for BodyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BodyError::TooLarge(n) => write!(f, "Upstream response exceeded {n} bytes"),
            BodyError::Idle(ms) => write!(f, "Upstream response body idle timeout after {ms}ms"),
            BodyError::Transport(m) => f.write_str(m),
        }
    }
}

/// Next body chunk, failing when nothing arrives for `idle_ms` (`0` = wait forever).
pub(crate) async fn next_chunk(resp: &mut reqwest::Response, idle_ms: u64) -> Result<Option<Bytes>, BodyError> {
    let fut = resp.chunk();
    let r = if idle_ms > 0 {
        match tokio::time::timeout(Duration::from_millis(idle_ms), fut).await {
            Ok(r) => r,
            Err(_) => return Err(BodyError::Idle(idle_ms)),
        }
    } else {
        fut.await
    };
    r.map_err(|e| BodyError::Transport(describe_reqwest_error(e)))
}

/// Read the whole body, at most `max_bytes`, with an idle timeout between chunks.
pub(crate) async fn read_body_limited(mut resp: reqwest::Response, max_bytes: usize, idle_ms: u64) -> Result<Bytes, BodyError> {
    if let Some(len) = resp.content_length() {
        if len as usize > max_bytes {
            return Err(BodyError::TooLarge(max_bytes));
        }
    }
    let mut buf = BytesMut::new();
    while let Some(chunk) = next_chunk(&mut resp, idle_ms).await? {
        if buf.len() + chunk.len() > max_bytes {
            return Err(BodyError::TooLarge(max_bytes));
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf.freeze())
}

/// `await response.text().catch(() => '')`, capped at [`MAX_ERROR_BODY_BYTES`].
pub(crate) async fn read_error_text(mut resp: reqwest::Response, idle_ms: u64) -> String {
    let mut buf: Vec<u8> = Vec::new();
    let mut truncated = false;
    loop {
        match next_chunk(&mut resp, idle_ms).await {
            Ok(Some(chunk)) => {
                let room = MAX_ERROR_BODY_BYTES.saturating_sub(buf.len());
                if chunk.len() > room {
                    buf.extend_from_slice(&chunk[..room]);
                    truncated = true;
                    break;
                }
                buf.extend_from_slice(&chunk);
            }
            Ok(None) => break,
            Err(_) => {
                if buf.is_empty() {
                    return String::new();
                }
                break;
            }
        }
    }
    let mut text = String::from_utf8_lossy(&buf).into_owned();
    if truncated {
        // Drop a possibly cut multi-byte sequence marker at the end.
        while text.ends_with('\u{FFFD}') {
            text.pop();
        }
        text.push_str("...[truncated]");
    }
    text
}

/// Splits a byte stream into `\n`-terminated lines. Lines are decoded once complete,
/// so multi-byte UTF-8 sequences split across chunks decode correctly (like a streaming
/// `TextDecoder`). A partial line longer than `max_line` is an error.
pub(crate) struct LineSplitter {
    buf: Vec<u8>,
    max_line: usize,
}

impl LineSplitter {
    pub(crate) fn new(max_line: usize) -> Self {
        Self { buf: Vec::new(), max_line }
    }

    /// Feed bytes; returns the completed lines (without the `\n`).
    pub(crate) fn feed(&mut self, chunk: &[u8]) -> Result<Vec<String>, BodyError> {
        let mut out = Vec::new();
        let mut start = 0;
        for (i, b) in chunk.iter().enumerate() {
            if *b == b'\n' {
                self.buf.extend_from_slice(&chunk[start..i]);
                out.push(String::from_utf8_lossy(&self.buf).into_owned());
                self.buf.clear();
                start = i + 1;
            }
        }
        self.buf.extend_from_slice(&chunk[start..]);
        if self.buf.len() > self.max_line {
            return Err(BodyError::TooLarge(self.max_line));
        }
        Ok(out)
    }

    /// Whatever is left after the last newline.
    pub(crate) fn remainder(&self) -> String {
        String::from_utf8_lossy(&self.buf).into_owned()
    }
}

/// Replace every occurrence of `secret` in `text` (`text.split(key).join('[REDACTED]')`).
pub(crate) fn redact_secret(text: &str, secret: &str) -> String {
    if secret.is_empty() || text.is_empty() {
        return text.to_string();
    }
    text.replace(secret, "[REDACTED]")
}

/// Short, non-reversible cache key for an API key (keys never sit in cache keys/logs).
pub(crate) fn key_fingerprint(api_key: &str) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(api_key.as_bytes());
    hex::encode(&digest[..16])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_uri_component_matches_js() {
        assert_eq!(encode_uri_component("gemini-2.5-flash"), "gemini-2.5-flash");
        assert_eq!(encode_uri_component("a/b c?d&e=f"), "a%2Fb%20c%3Fd%26e%3Df");
        assert_eq!(encode_uri_component("!~*'()"), "!~*'()");
        assert_eq!(encode_uri_component("é"), "%C3%A9");
    }

    #[test]
    fn line_splitter_handles_split_utf8_and_caps() {
        let mut s = LineSplitter::new(16);
        let bytes = "héllo\nwo".as_bytes();
        // split inside the 'é'
        let a = s.feed(&bytes[..2]).unwrap();
        assert!(a.is_empty());
        let b = s.feed(&bytes[2..]).unwrap();
        assert_eq!(b, vec!["héllo".to_string()]);
        assert_eq!(s.remainder(), "wo");
        assert!(s.feed(&[b'x'; 32]).is_err());
    }

    #[test]
    fn redacts_and_fingerprints() {
        assert_eq!(redact_secret("a KEY b KEY", "KEY"), "a [REDACTED] b [REDACTED]");
        assert_eq!(redact_secret("abc", ""), "abc");
        assert_eq!(key_fingerprint("k").len(), 32);
        assert_ne!(key_fingerprint("AIzaSyAAAAAA1"), key_fingerprint("AIzaSyAAAAAA2"));
    }
}
