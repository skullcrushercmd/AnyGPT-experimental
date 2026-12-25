//! Upstream HTTP helpers shared by the OpenAI-compatible fallbacks and the media routes.
//!
//! `fetchWithTimeout` bounded the time to response headers; bodies were then read
//! without any limit. Here bodies are read with the same timeout as an idle timeout
//! between chunks and a hard size cap (`PROVIDER_MAX_RESPONSE_BYTES`, default 64 MiB),
//! and error bodies are capped at 64 KiB with the provider key redacted.

use bytes::Bytes;
use serde_json::Value;

use crate::modules::error_classification::DetailedError;
use crate::providers::gemini::upstream::{read_body_limited, redact_secret, send_with_header_timeout, SendError, MAX_RESPONSE_BYTES};

/// An error carrying the TS `statusCode` (and `providerId` when known).
pub(crate) fn status_error(message: impl Into<String>, status: u16, provider_id: Option<&str>) -> anyhow::Error {
    let mut e = DetailedError::new(message).with("statusCode", status);
    if let Some(id) = provider_id.filter(|s| !s.is_empty()) {
        e = e.with("providerId", id);
    }
    anyhow::Error::new(e)
}

/// `fetchWithTimeout(url, init, timeoutMs)`: send and bound the time to response
/// headers. Failures become plain errors (no status), like a rejected `fetch`.
pub(crate) async fn send(builder: reqwest::RequestBuilder, timeout_ms: u64) -> anyhow::Result<reqwest::Response> {
    match send_with_header_timeout(builder, timeout_ms).await {
        Ok(r) => Ok(r),
        Err(SendError::Timeout(ms)) => Err(anyhow::Error::new(DetailedError::new(format!("Request timed out after {ms}ms")))),
        Err(SendError::Transport(msg)) => Err(anyhow::Error::new(DetailedError::new(format!("fetch failed: {msg}")))),
    }
}

/// `await res.text().catch(() => '')` for an error body (capped, key redacted).
pub(crate) async fn error_text(res: reqwest::Response, timeout_ms: u64, secret: &str) -> String {
    let text = crate::providers::gemini::upstream::read_error_text(res, timeout_ms).await;
    redact_secret(&text, secret)
}

/// The whole body (capped at `PROVIDER_MAX_RESPONSE_BYTES`).
pub(crate) async fn body(res: reqwest::Response, timeout_ms: u64) -> anyhow::Result<Bytes> {
    read_body_limited(res, *MAX_RESPONSE_BYTES, timeout_ms).await.map_err(|e| anyhow::Error::new(DetailedError::new(e.to_string())))
}

/// `await res.text()` (capped).
pub(crate) async fn text(res: reqwest::Response, timeout_ms: u64) -> anyhow::Result<String> {
    let b = body(res, timeout_ms).await?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}

/// `await res.json()` (capped). A body that is not JSON fails like `res.json()`.
pub(crate) async fn json(res: reqwest::Response, timeout_ms: u64) -> anyhow::Result<Value> {
    let b = body(res, timeout_ms).await?;
    serde_json::from_slice(&b).map_err(|e| anyhow::Error::new(DetailedError::new(format!("JSON Parse error: {e}"))))
}

/// `Number(error?.statusCode || error?.status || 0)`.
pub(crate) fn error_status_number(err: &anyhow::Error) -> f64 {
    let Some(d) = err.downcast_ref::<DetailedError>() else { return 0.0 };
    for key in ["statusCode", "status"] {
        match d.fields.get(key) {
            Some(v) if crate::support::js::truthy(Some(v)) => return crate::support::js::js_number(v),
            _ => {}
        }
    }
    0.0
}

/// `typeof error?.<key> === 'number' ? error.<key> : undefined`.
pub(crate) fn error_number_field(err: &anyhow::Error, key: &str) -> Option<f64> {
    err.downcast_ref::<DetailedError>()?.fields.get(key)?.as_f64()
}

/// `typeof error?.statusCode === 'number' ? ... : typeof error?.status === 'number' ? ...`.
pub(crate) fn error_status_code(err: &anyhow::Error) -> Option<f64> {
    error_number_field(err, "statusCode").or_else(|| error_number_field(err, "status"))
}

/// A status usable for a response (`400..=599` stays, anything else -> `fallback`).
pub(crate) fn http_status(n: f64, fallback: u16) -> u16 {
    if n.is_finite() && (100.0..=599.0).contains(&n.trunc()) {
        n.trunc() as u16
    } else {
        fallback
    }
}

/// `${prefix}: ${errText || res.statusText}`.
pub(crate) fn error_message_with_status(prefix: &str, text: &str, status: reqwest::StatusCode) -> String {
    let detail = if text.is_empty() { status.canonical_reason().unwrap_or("") } else { text };
    format!("{prefix}: {detail}")
}
