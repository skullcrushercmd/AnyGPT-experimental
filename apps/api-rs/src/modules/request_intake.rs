//! Port of `apps/api/modules/requestIntake.ts`.
//!
//! Request body intake with memory-aware admission: large known-length bodies take a
//! permit from the `request-body-read` queue before buffering; small, unknown-length
//! and empty bodies skip it. Also maps queue/memory errors to backpressure hints and
//! emits optional `[MemoryProfile]` logs (`REQUEST_MEMORY_PROFILE_LOGS`).
//!
//! Fixes:
//! - `memoryProfileCooldowns` gained one entry per request id and was never pruned
//!   (unbounded growth when `REQUEST_MEMORY_PROFILE_LOG_COOLDOWN_MS` > 0). Expired
//!   entries are now dropped once the map passes 4096 keys.
//! - A missing `Content-Length` is "unknown length" (see `request_queue`), so chunked
//!   bodies are read instead of being treated as empty.
//! - JSON parse of a body that is not valid UTF-8 matches the TS (`toString('utf8')`
//!   replaces bad bytes) instead of failing earlier in the decoder.

use std::collections::HashMap;
use std::future::Future;

use bytes::Bytes;
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::{json, Map, Value};

use crate::modules::request_queue::{acquire_request_body_read_permit, backpressure_error_code, get_memory_pressure_snapshot, json_num, parse_content_length_header, round_fixed, QueuePermit};
use crate::support::compat::Request;
use crate::support::env;
use crate::support::js::now_ms;

const BYTES_PER_MEGABYTE: f64 = 1024.0 * 1024.0;
const COOLDOWN_MAP_SOFT_CAP: usize = 4096;

static REQUEST_BACKPRESSURE_RETRY_AFTER_SECONDS: Lazy<i64> = Lazy::new(|| {
    let raw = env::number("REQUEST_BACKPRESSURE_RETRY_AFTER_SECONDS", 5.0);
    if raw.is_finite() && raw > 0.0 {
        raw.floor() as i64
    } else {
        5
    }
});

static REQUEST_MEMORY_PROFILE_LOGS: Lazy<bool> = Lazy::new(|| {
    let raw = env::raw("REQUEST_MEMORY_PROFILE_LOGS").unwrap_or_default().trim().to_lowercase();
    matches!(raw.as_str(), "1" | "true" | "yes" | "on")
});

static REQUEST_MEMORY_PROFILE_LOG_COOLDOWN_MS: Lazy<i64> = Lazy::new(|| {
    let raw = env::number("REQUEST_MEMORY_PROFILE_LOG_COOLDOWN_MS", 0.0);
    if raw.is_finite() && raw >= 0.0 {
        raw.floor() as i64
    } else {
        0
    }
});

static MEMORY_PROFILE_COOLDOWNS: Lazy<Mutex<HashMap<String, i64>>> = Lazy::new(|| Mutex::new(HashMap::new()));

/// `RequestBodyOptions`
#[derive(Debug, Clone, Default)]
pub struct RequestBodyOptions {
    pub label: String,
    pub extra: Option<Map<String, Value>>,
    /// Defaults to true (`options.releaseBodyCache !== false`).
    pub release_body_cache: Option<bool>,
}

impl RequestBodyOptions {
    pub fn new(label: impl Into<String>) -> Self {
        Self { label: label.into(), ..Default::default() }
    }
}

/// Error thrown by `readJsonRequestBody` for an unparseable body (400 `INVALID_JSON_BODY`).
#[derive(Debug, Clone)]
pub struct InvalidJsonBodyError {
    pub cause: String,
}

impl InvalidJsonBodyError {
    pub const CODE: &'static str = "INVALID_JSON_BODY";
    pub fn code(&self) -> &'static str {
        Self::CODE
    }
    pub fn status_code(&self) -> u16 {
        400
    }
}

impl std::fmt::Display for InvalidJsonBodyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Invalid JSON request body.")
    }
}

impl std::error::Error for InvalidJsonBodyError {}

fn bytes_to_megabytes(bytes: Option<u64>) -> Value {
    match bytes {
        Some(b) => json_num(round_fixed(b as f64 / BYTES_PER_MEGABYTE, 1)),
        None => Value::Null,
    }
}

fn get_memory_profile_key(label: &str, extra: &Map<String, Value>) -> String {
    let request_id = extra.get("requestId").and_then(Value::as_str).unwrap_or("");
    let route = extra.get("route").and_then(Value::as_str).unwrap_or("");
    match (request_id.is_empty(), route.is_empty()) {
        (false, false) => format!("{label}:{route}:{request_id}"),
        (false, true) => format!("{label}:{request_id}"),
        (true, false) => format!("{label}:{route}"),
        (true, true) => label.to_string(),
    }
}

/// `getRequestContentLength(request)`
pub fn get_request_content_length(request: &Request) -> Option<u64> {
    parse_content_length_header(request.header("content-length"))
}

/// `getBackpressureReason(error)` -> `memory_pressure` | `queue_overloaded` | `queue_wait_timeout`.
pub fn get_backpressure_reason(error: &anyhow::Error) -> Option<&'static str> {
    match backpressure_error_code(error)? {
        "MEMORY_PRESSURE" => Some("memory_pressure"),
        "QUEUE_OVERLOADED" => Some("queue_overloaded"),
        "QUEUE_WAIT_TIMEOUT" => Some("queue_wait_timeout"),
        _ => None,
    }
}

/// `getBackpressureRetryAfterSeconds(error)`
pub fn get_backpressure_retry_after_seconds(error: &anyhow::Error) -> Option<i64> {
    get_backpressure_reason(error).map(|_| *REQUEST_BACKPRESSURE_RETRY_AFTER_SECONDS)
}

/// `getBackpressureHint(error, contentLengthBytes?)` as a JSON object (`BackpressureHint`).
pub fn get_backpressure_hint(error: &anyhow::Error, content_length_bytes: Option<u64>) -> Option<Value> {
    let reason = get_backpressure_reason(error)?;
    let mut m = Map::new();
    m.insert("reason".into(), json!(reason));
    m.insert("retryAfterSeconds".into(), json!(*REQUEST_BACKPRESSURE_RETRY_AFTER_SECONDS));
    m.insert("retryable".into(), json!(true));
    m.insert("contentLengthBytes".into(), content_length_bytes.map(Value::from).unwrap_or(Value::Null));
    m.insert("contentLengthKnown".into(), json!(content_length_bytes.is_some()));
    m.insert("emptyBody".into(), json!(content_length_bytes == Some(0)));
    if reason == "memory_pressure" {
        let s = get_memory_pressure_snapshot();
        m.insert("rssMb".into(), bytes_to_megabytes(Some(s.rss_bytes)));
        m.insert("heapUsedMb".into(), bytes_to_megabytes(Some(s.heap_used_bytes)));
        m.insert("externalMb".into(), bytes_to_megabytes(Some(s.external_bytes)));
        m.insert("availableSystemMb".into(), bytes_to_megabytes(Some(s.system_available_bytes)));
        m.insert("swapUsedMb".into(), bytes_to_megabytes(s.swap_used_bytes));
    }
    Some(Value::Object(m))
}

/// Whether `[MemoryProfile]` logging is on.
pub fn memory_profile_logs_enabled() -> bool {
    *REQUEST_MEMORY_PROFILE_LOGS
}

/// `logMemoryProfile(label, extra = {})`
pub fn log_memory_profile(label: &str, extra: &Map<String, Value>) {
    if !*REQUEST_MEMORY_PROFILE_LOGS {
        return;
    }
    let cooldown = *REQUEST_MEMORY_PROFILE_LOG_COOLDOWN_MS;
    if cooldown > 0 {
        let key = get_memory_profile_key(label, extra);
        let now = now_ms();
        let mut map = MEMORY_PROFILE_COOLDOWNS.lock();
        let last = map.get(&key).copied().unwrap_or(0);
        if now - last < cooldown {
            return;
        }
        if map.len() >= COOLDOWN_MAP_SOFT_CAP {
            map.retain(|_, t| now - *t < cooldown);
        }
        map.insert(key, now);
    }
    let s = get_memory_pressure_snapshot();
    let mut payload = Map::new();
    payload.insert("label".into(), json!(label));
    for (k, v) in extra {
        payload.insert(k.clone(), v.clone());
    }
    payload.insert("rssMb".into(), bytes_to_megabytes(Some(s.rss_bytes)));
    payload.insert("heapUsedMb".into(), bytes_to_megabytes(Some(s.heap_used_bytes)));
    payload.insert("heapTotalMb".into(), bytes_to_megabytes(Some(s.heap_total_bytes)));
    payload.insert("externalMb".into(), bytes_to_megabytes(Some(s.external_bytes)));
    payload.insert("arrayBuffersMb".into(), bytes_to_megabytes(Some(s.array_buffers_bytes)));
    payload.insert("availableSystemMb".into(), bytes_to_megabytes(Some(s.system_available_bytes)));
    payload.insert("swapUsedMb".into(), bytes_to_megabytes(s.swap_used_bytes));
    let payload = Value::Object(payload);
    tracing::info!("[MemoryProfile] {payload}");
}

/// How a body of this declared length is read (the TS strategy strings).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BodyReadPlan {
    pub request_body_size_bucket: &'static str,
    pub request_body_read_strategy: &'static str,
    pub request_size_hint: &'static str,
    pub request_body_read_permit_strategy: &'static str,
    pub should_acquire_body_read_permit: bool,
}

/// Strategy selection of `withBufferedRequestBody` for a content length.
pub fn plan_body_read(content_length_bytes: Option<u64>) -> BodyReadPlan {
    let bucket = match content_length_bytes {
        Some(0) => "empty",
        None => "unknown",
        Some(n) if n < 64 * 1024 => "small",
        Some(n) if n < 1024 * 1024 => "medium",
        Some(_) => "large",
    };
    let strategy = match content_length_bytes {
        Some(0) => "skip-empty-body",
        None => "buffer-unknown-length",
        Some(_) => "buffer-known-length",
    };
    let hint = match content_length_bytes {
        Some(0) => "empty_body",
        None => "unknown_length_body",
        Some(n) if n < 64 * 1024 => "small_known_body",
        Some(n) if n < 1024 * 1024 => "medium_known_body",
        Some(_) => "large_known_body",
    };
    let permit_strategy = match content_length_bytes {
        Some(0) => "skip-empty-body",
        None => "bypass-unknown-length-body",
        _ if hint == "small_known_body" => "bypass-small-known-body",
        _ => "queue-body-read",
    };
    BodyReadPlan {
        request_body_size_bucket: bucket,
        request_body_read_strategy: strategy,
        request_size_hint: hint,
        request_body_read_permit_strategy: permit_strategy,
        should_acquire_body_read_permit: permit_strategy == "queue-body-read",
    }
}

fn with_fields(base: &Map<String, Value>, fields: &[(&str, Value)]) -> Map<String, Value> {
    let mut m = base.clone();
    for (k, v) in fields {
        m.insert((*k).to_string(), v.clone());
    }
    m
}

/// `withBufferedRequestBody(request, options, reader)` — buffers the body (taking a
/// body-read permit for large bodies), runs `reader(rawBody, contentLength)`, then
/// releases the permit and (unless `release_body_cache == Some(false)`) the body cache.
pub async fn with_buffered_request_body<T, F, Fut>(request: &Request, options: RequestBodyOptions, reader: F) -> anyhow::Result<T>
where
    F: FnOnce(Bytes, Option<u64>) -> Fut,
    Fut: Future<Output = anyhow::Result<T>>,
{
    let content_length_bytes = get_request_content_length(request);
    let plan = plan_body_read(content_length_bytes);
    let profiling = *REQUEST_MEMORY_PROFILE_LOGS;
    let mut log_base = Map::new();
    if profiling {
        log_base.insert("route".into(), json!(request.path));
        log_base.insert("requestId".into(), json!(request.request_id));
        log_base.insert("contentLengthBytes".into(), content_length_bytes.map(Value::from).unwrap_or(Value::Null));
        log_base.insert("contentLengthKnown".into(), json!(content_length_bytes.is_some()));
        log_base.insert("requestBodySizeBucket".into(), json!(plan.request_body_size_bucket));
        log_base.insert("requestBodyReadStrategy".into(), json!(plan.request_body_read_strategy));
        log_base.insert("requestBodyReadPermitStrategy".into(), json!(plan.request_body_read_permit_strategy));
        log_base.insert("requestSizeHint".into(), json!(plan.request_size_hint));
        log_base.insert("requestBodyReadPermitQueued".into(), json!(plan.should_acquire_body_read_permit));
        if let Some(extra) = &options.extra {
            for (k, v) in extra {
                log_base.insert(k.clone(), v.clone());
            }
        }
    }
    let skipped_body_buffer_read = content_length_bytes == Some(0);
    let skipped_body_read_permit = !plan.should_acquire_body_read_permit;
    let label = options.label.as_str();
    if profiling {
        log_memory_profile(
            &format!("{label}:before-read"),
            &with_fields(&log_base, &[("skippedBodyReadPermit", json!(skipped_body_read_permit)), ("skippedBodyBufferRead", json!(skipped_body_buffer_read))]),
        );
    }

    let permit = if plan.should_acquire_body_read_permit {
        acquire_request_body_read_permit(label, content_length_bytes).await?
    } else {
        QueuePermit::noop()
    };

    let mut body_bytes: Option<usize> = None;
    let result: anyhow::Result<T> = async {
        let raw_body = if content_length_bytes == Some(0) { Bytes::new() } else { request.buffer().await? };
        body_bytes = Some(raw_body.len());
        if profiling {
            let empty_body = raw_body.is_empty();
            let mut fields = vec![("bodyBytes", json!(raw_body.len())), ("emptyBody", json!(empty_body))];
            if content_length_bytes == Some(0) {
                fields.push(("emptyBodySource", json!("declared_content_length")));
            } else if empty_body {
                fields.push(("emptyBodySource", json!("observed_after_read")));
            }
            fields.push(("skippedBodyReadPermit", json!(skipped_body_read_permit)));
            fields.push(("skippedBodyBufferRead", json!(skipped_body_buffer_read)));
            log_memory_profile(&format!("{label}:after-read"), &with_fields(&log_base, &fields));
        }
        let value = reader(raw_body, content_length_bytes).await?;
        if profiling {
            log_memory_profile(
                &format!("{label}:after-parse"),
                &with_fields(
                    &log_base,
                    &[
                        ("bodyBytes", json!(body_bytes)),
                        ("skippedBodyReadPermit", json!(skipped_body_read_permit)),
                        ("skippedBodyBufferRead", json!(skipped_body_buffer_read)),
                    ],
                ),
            );
        }
        Ok(value)
    }
    .await;

    if options.release_body_cache != Some(false) {
        request.release_body_cache().await;
    }
    drop(permit);
    if profiling {
        log_memory_profile(
            &format!("{label}:after-release"),
            &with_fields(
                &log_base,
                &[
                    ("bodyBytes", json!(body_bytes)),
                    ("parsed", json!(result.is_ok())),
                    ("skippedBodyReadPermit", json!(skipped_body_read_permit)),
                    ("skippedBodyBufferRead", json!(skipped_body_buffer_read)),
                ],
            ),
        );
    }
    result
}

/// Parse a raw body like `JSON.parse(rawBody.toString('utf8'))`.
pub fn parse_json_body(raw: &[u8]) -> anyhow::Result<Value> {
    let text = String::from_utf8_lossy(raw);
    serde_json::from_str::<Value>(&text).map_err(|e| anyhow::Error::new(InvalidJsonBodyError { cause: e.to_string() }))
}

/// `readJsonRequestBody(request, options)` — 400 `InvalidJsonBodyError` on bad JSON.
pub async fn read_json_request_body(request: &Request, options: RequestBodyOptions) -> anyhow::Result<Value> {
    with_buffered_request_body(request, options, |raw, _| async move { parse_json_body(&raw) }).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans() {
        let p = plan_body_read(Some(0));
        assert_eq!((p.request_body_size_bucket, p.request_body_read_permit_strategy, p.should_acquire_body_read_permit), ("empty", "skip-empty-body", false));
        let p = plan_body_read(None);
        assert_eq!((p.request_size_hint, p.request_body_read_permit_strategy), ("unknown_length_body", "bypass-unknown-length-body"));
        let p = plan_body_read(Some(1000));
        assert_eq!((p.request_body_size_bucket, p.request_body_read_permit_strategy), ("small", "bypass-small-known-body"));
        let p = plan_body_read(Some(100_000));
        assert_eq!((p.request_body_size_bucket, p.request_body_read_permit_strategy, p.should_acquire_body_read_permit), ("medium", "queue-body-read", true));
        let p = plan_body_read(Some(5_000_000));
        assert_eq!((p.request_size_hint, p.should_acquire_body_read_permit), ("large_known_body", true));
    }

    #[test]
    fn profile_keys() {
        let mut m = Map::new();
        assert_eq!(get_memory_profile_key("l", &m), "l");
        m.insert("route".into(), json!("/v1/x"));
        assert_eq!(get_memory_profile_key("l", &m), "l:/v1/x");
        m.insert("requestId".into(), json!("r1"));
        assert_eq!(get_memory_profile_key("l", &m), "l:/v1/x:r1");
    }

    #[test]
    fn backpressure_hints() {
        use crate::modules::request_queue::{QueueOverloadedError, QueueWaitTimeoutError};
        let e = anyhow::Error::new(QueueOverloadedError::default());
        assert_eq!(get_backpressure_reason(&e), Some("queue_overloaded"));
        assert_eq!(get_backpressure_retry_after_seconds(&e), Some(5));
        assert_eq!(
            get_backpressure_hint(&e, Some(0)).unwrap().to_string(),
            r#"{"reason":"queue_overloaded","retryAfterSeconds":5,"retryable":true,"contentLengthBytes":0,"contentLengthKnown":true,"emptyBody":true}"#
        );
        let e = anyhow::Error::new(QueueWaitTimeoutError::default()).context("wrapped");
        assert_eq!(get_backpressure_reason(&e), Some("queue_wait_timeout"));
        let e = anyhow::anyhow!("other");
        assert_eq!(get_backpressure_reason(&e), None);
        assert!(get_backpressure_hint(&e, None).is_none());
    }

    #[test]
    fn json_body_parse() {
        assert_eq!(parse_json_body(br#"{"a":1}"#).unwrap(), json!({"a":1}));
        let err = parse_json_body(b"").unwrap_err();
        assert_eq!(err.to_string(), "Invalid JSON request body.");
        let e = err.downcast_ref::<InvalidJsonBodyError>().unwrap();
        assert_eq!((e.code(), e.status_code()), ("INVALID_JSON_BODY", 400));
        // invalid UTF-8 inside a string is replaced, like Buffer#toString('utf8')
        assert_eq!(parse_json_body(b"{\"a\":\"\xff\"}").unwrap(), json!({"a":"\u{fffd}"}));
    }

    #[tokio::test]
    async fn buffered_body_roundtrip() {
        let body = Bytes::from_static(br#"{"model":"x"}"#);
        let req = Request::synthetic("POST", "/v1/chat/completions", vec![("content-length", "13")], body);
        let v = read_json_request_body(&req, RequestBodyOptions::new("chat-intake")).await.unwrap();
        assert_eq!(v, json!({"model":"x"}));
        // body cache released afterwards
        assert!(req.buffer().await.is_err());

        // chunked (no content-length) bodies are read, not treated as empty
        let req = Request::synthetic("POST", "/x", vec![], Bytes::from_static(b"[1]"));
        let v = read_json_request_body(&req, RequestBodyOptions { label: "x".into(), extra: None, release_body_cache: Some(false) }).await.unwrap();
        assert_eq!(v, json!([1]));
        assert!(req.buffer().await.is_ok());

        // declared empty body is not read
        let req = Request::synthetic("POST", "/x", vec![("content-length", "0")], Bytes::from_static(b"ignored"));
        let n = with_buffered_request_body(&req, RequestBodyOptions::new("x"), |raw, cl| async move { Ok((raw.len(), cl)) }).await.unwrap();
        assert_eq!(n, (0, Some(0)));

        // a large declared body takes and returns a body-read permit
        let big = vec![b' '; 200_000];
        let mut payload = big.clone();
        payload.extend_from_slice(b"{}");
        let len = payload.len().to_string();
        let req = Request::synthetic("POST", "/x", vec![("content-length", len.as_str())], Bytes::from(payload));
        let before = crate::modules::request_queue::request_body_read_queue().in_flight();
        let r = read_json_request_body(&req, RequestBodyOptions::new("big-intake")).await;
        if let Err(e) = &r {
            // only acceptable failure is real memory pressure on the test machine
            assert!(crate::modules::request_queue::is_memory_pressure_error(e), "{e}");
        } else {
            assert_eq!(r.unwrap(), json!({}));
        }
        assert_eq!(crate::modules::request_queue::request_body_read_queue().in_flight(), before);
    }
}
