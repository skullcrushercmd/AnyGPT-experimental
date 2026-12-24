//! Port of `apps/api/modules/openaiRequestSupport.ts`.
//!
//! Header lookup, image-fetch referer normalisation, usage-token extraction, an
//! incremental SSE `data:` parser and the SSE keep-alive heartbeat used by the OpenAI and
//! native-provider routes.
//!
//! Porting notes:
//! - `getHeaderValue` took any header bag (plain object, `Headers`, raw header arrays).
//!   [`get_header_value`] covers the compat request's lower-cased header map and
//!   [`get_header_value_json`] covers loose JSON header bags (arrays, numbers, booleans,
//!   `rawHeaders` / `raw_headers` pair lists and nested `raw` / `headers` maps).
//! - `createSseDataParser(onData)` returned a closure; here it returns an
//!   [`SseDataParser`] whose `feed` / `feed_bytes` methods play that role. Splitting on
//!   raw `\n` bytes keeps multi-byte UTF-8 characters intact across chunk boundaries.
//! - `startSseHeartbeat(response)` monkey-patched `response.write` to track the last write.
//!   Rust cannot patch a method, so the returned [`SseHeartbeat`] exposes `write` (use it
//!   instead of `response.write` while the heartbeat runs) and `note_write`. Dropping the
//!   handle or calling `stop()` ends it, like calling the TS stop function.
//!
//! Fixes:
//! - The SSE parser re-sliced its buffer once per line (quadratic for large chunks) and
//!   let the pending partial line / unterminated event grow without bound. Lines are now
//!   split in one pass and pending data is capped at 64 MiB (the event in progress is
//!   dropped with a warning when an upstream never terminates its lines/events).

use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use indexmap::IndexMap;
use parking_lot::Mutex;
use serde::Serialize;
use serde_json::Value;

use crate::support::compat::Response;
use crate::support::js::{js_number_to_string, now_ms};

// ---------------------------------------------------------------------------------------
// getHeaderValue
// ---------------------------------------------------------------------------------------

fn normalize_str(value: &str) -> Option<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// `getHeaderValue(headers, name)` for a header map such as the compat request's
/// (lower-cased names). Exact, lower-case and upper-case keys are tried first, then a
/// case-insensitive scan. Empty / whitespace values count as missing.
pub fn get_header_value(headers: &IndexMap<String, String>, name: &str) -> Option<String> {
    if name.is_empty() {
        return None;
    }
    let lower = name.to_lowercase();
    let direct = headers
        .get(name)
        .or_else(|| headers.get(&lower))
        .or_else(|| headers.get(&name.to_uppercase()));
    if let Some(v) = direct.and_then(|v| normalize_str(v)) {
        return Some(v);
    }
    headers
        .iter()
        .filter(|(k, _)| k.to_lowercase() == lower)
        .find_map(|(_, v)| normalize_str(v))
}

fn normalize_header_json(value: &Value) -> Option<String> {
    match value {
        Value::Array(items) => {
            let joined = items
                .iter()
                .filter_map(normalize_header_json)
                .collect::<Vec<_>>()
                .join(", ");
            if joined.is_empty() {
                None
            } else {
                Some(joined)
            }
        }
        Value::String(s) => normalize_str(s),
        Value::Number(n) => Some(js_number_to_string(n.as_f64().unwrap_or(f64::NAN))),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

/// `getHeaderValue(headers, name)` for a loose JSON header bag.
pub fn get_header_value_json(headers: &Value, name: &str) -> Option<String> {
    if name.is_empty() {
        return None;
    }
    let bag = headers.as_object()?;
    let lower = name.to_lowercase();
    fn nullish(v: Option<&Value>) -> Option<&Value> {
        v.filter(|x| !x.is_null())
    }
    let direct = nullish(bag.get(name))
        .or_else(|| nullish(bag.get(&lower)))
        .or_else(|| nullish(bag.get(&name.to_uppercase())));
    if let Some(v) = direct.and_then(normalize_header_json) {
        return Some(v);
    }
    let raw_headers = match (bag.get("rawHeaders"), bag.get("raw_headers")) {
        (Some(Value::Array(a)), _) => Some(a),
        (_, Some(Value::Array(a))) => Some(a),
        _ => None,
    };
    if let Some(raw) = raw_headers {
        let mut index = 0;
        while index + 1 < raw.len() {
            let key = crate::support::js::js_string(&raw[index]).to_lowercase();
            if key == lower {
                if let Some(v) = normalize_header_json(&raw[index + 1]) {
                    return Some(v);
                }
            }
            index += 2;
        }
    }
    let raw_map = match (bag.get("raw"), bag.get("headers")) {
        (Some(v @ (Value::Object(_) | Value::Array(_))), _) => Some(v),
        (_, Some(v @ (Value::Object(_) | Value::Array(_)))) => Some(v),
        _ => None,
    };
    if let Some(Value::Object(map)) = raw_map {
        for (key, value) in map {
            if key.to_lowercase() != lower {
                continue;
            }
            if let Some(v) = normalize_header_json(value) {
                return Some(v);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------------------
// normalizeImageFetchReferer / extractUsageTokens
// ---------------------------------------------------------------------------------------

/// `normalizeImageFetchReferer(raw)`: the origin of an http(s) URL, else None.
pub fn normalize_image_fetch_referer(raw: Option<&str>) -> Option<String> {
    let raw = raw.filter(|r| !r.is_empty())?;
    let parsed = url::Url::parse(raw).ok()?;
    match parsed.scheme() {
        "http" | "https" => Some(parsed.origin().ascii_serialization()),
        _ => None,
    }
}

/// Result of [`extract_usage_tokens`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UsageTokens {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<f64>,
}

/// `extractUsageTokens(usage)`: chat (`prompt_tokens`/`completion_tokens`) or Responses
/// (`input_tokens`/`output_tokens`) usage numbers.
pub fn extract_usage_tokens(usage: &Value) -> UsageTokens {
    let Some(obj) = usage.as_object() else {
        return UsageTokens::default();
    };
    let num = |k: &str| match obj.get(k) {
        Some(Value::Number(n)) => n.as_f64(),
        _ => None,
    };
    UsageTokens {
        prompt_tokens: num("prompt_tokens").or_else(|| num("input_tokens")),
        completion_tokens: num("completion_tokens").or_else(|| num("output_tokens")),
        total_tokens: num("total_tokens"),
    }
}

// ---------------------------------------------------------------------------------------
// createSseDataParser
// ---------------------------------------------------------------------------------------

/// Upper bound for a pending (unterminated) line plus the data lines of the event in
/// progress.
pub const MAX_SSE_PENDING_BYTES: usize = 64 * 1024 * 1024;

/// Incremental SSE parser: calls `on_data(data, event_name)` for each complete event
/// (multi-line `data:` joined with `\n`). Comments are skipped; events without data
/// lines are dropped.
pub struct SseDataParser<F: FnMut(String, Option<String>)> {
    buffer: Vec<u8>,
    current_event: String,
    current_data_lines: Vec<String>,
    current_data_bytes: usize,
    on_data: F,
}

/// `createSseDataParser(onData)`.
pub fn create_sse_data_parser<F: FnMut(String, Option<String>)>(on_data: F) -> SseDataParser<F> {
    SseDataParser {
        buffer: Vec::new(),
        current_event: String::new(),
        current_data_lines: Vec::new(),
        current_data_bytes: 0,
        on_data,
    }
}

impl<F: FnMut(String, Option<String>)> SseDataParser<F> {
    /// Feed a decoded text chunk.
    pub fn feed(&mut self, chunk: &str) {
        self.feed_bytes(chunk.as_bytes());
    }

    /// Feed raw bytes; incomplete UTF-8 sequences wait for the next chunk.
    pub fn feed_bytes(&mut self, chunk: &[u8]) {
        self.buffer.extend_from_slice(chunk);
        let mut start = 0;
        while let Some(rel) = self.buffer[start..].iter().position(|b| *b == b'\n') {
            let end = start + rel;
            let mut line_end = end;
            if line_end > start && self.buffer[line_end - 1] == b'\r' {
                line_end -= 1;
            }
            let line = String::from_utf8_lossy(&self.buffer[start..line_end]).into_owned();
            start = end + 1;
            self.process_line(line);
        }
        if start > 0 {
            self.buffer.drain(..start);
        }
        if self.buffer.len() + self.current_data_bytes > MAX_SSE_PENDING_BYTES {
            tracing::warn!(
                "[SSE] Dropping oversized pending SSE data ({} bytes buffered without a line/event terminator).",
                self.buffer.len() + self.current_data_bytes
            );
            self.buffer.clear();
            self.current_data_lines.clear();
            self.current_data_bytes = 0;
            self.current_event.clear();
        }
    }

    fn flush_event(&mut self) {
        if self.current_data_lines.is_empty() {
            self.current_event.clear();
            return;
        }
        let data = self.current_data_lines.join("\n");
        let event = if self.current_event.is_empty() {
            None
        } else {
            Some(std::mem::take(&mut self.current_event))
        };
        self.current_data_lines.clear();
        self.current_data_bytes = 0;
        self.current_event.clear();
        (self.on_data)(data, event);
    }

    fn process_line(&mut self, line: String) {
        if line.is_empty() {
            self.flush_event();
            return;
        }
        if line.starts_with(':') {
            return;
        }
        if let Some(rest) = line.strip_prefix("event:") {
            self.current_event = rest.trim().to_string();
            return;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            let data = rest.trim_start().to_string();
            self.current_data_bytes += data.len() + 1;
            self.current_data_lines.push(data);
        }
    }
}

// ---------------------------------------------------------------------------------------
// startSseHeartbeat
// ---------------------------------------------------------------------------------------

/// Options for [`start_sse_heartbeat`].
#[derive(Default)]
pub struct SseHeartbeatOptions {
    /// Default 15 000 ms, minimum 1 000 ms.
    pub interval_ms: Option<u64>,
    /// Comment text (default `keep-alive`), sent as `: <comment>\n\n`.
    pub comment: Option<String>,
    pub on_stop: Option<Box<dyn FnOnce(HeartbeatStopStats) + Send>>,
}

/// Stats passed to `on_stop`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HeartbeatStopStats {
    pub emitted: u64,
    pub last_write_at: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_heartbeat_at: Option<i64>,
}

/// `getHeartbeatStats()` result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HeartbeatStats {
    pub emitted: u64,
    pub last_write_at: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_heartbeat_at: Option<i64>,
    pub interval_ms: u64,
    pub stopped: bool,
}

struct HeartbeatInner {
    response: Response,
    interval_ms: u64,
    stopped: AtomicBool,
    emitted: AtomicU64,
    last_write_at: AtomicI64,
    /// 0 = never.
    last_heartbeat_at: AtomicI64,
    on_stop: Mutex<Option<Box<dyn FnOnce(HeartbeatStopStats) + Send>>>,
    task: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl HeartbeatInner {
    fn stop_stats(&self) -> HeartbeatStopStats {
        let hb = self.last_heartbeat_at.load(Ordering::Relaxed);
        HeartbeatStopStats {
            emitted: self.emitted.load(Ordering::Relaxed),
            last_write_at: self.last_write_at.load(Ordering::Relaxed),
            last_heartbeat_at: if hb > 0 { Some(hb) } else { None },
        }
    }

    /// Idempotent stop. `abort_task` is false when called from the heartbeat task itself.
    fn stop(&self, abort_task: bool) {
        if self.stopped.swap(true, Ordering::SeqCst) {
            return;
        }
        let task = self.task.lock().take();
        if abort_task {
            if let Some(task) = task {
                task.abort();
            }
        }
        let callback = self.on_stop.lock().take();
        if let Some(cb) = callback {
            let stats = self.stop_stats();
            // Ignore callback panics during stream shutdown, like the TS try/catch.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(stats)));
        }
    }

    fn no_longer_writable(&self) -> bool {
        self.response.completed() || self.response.is_client_closed()
    }
}

/// Handle returned by [`start_sse_heartbeat`]; stops the heartbeat when dropped.
pub struct SseHeartbeat {
    inner: Arc<HeartbeatInner>,
}

impl SseHeartbeat {
    /// Write through the response while recording the write time (the TS patched
    /// `response.write`). After `stop()` this is a plain `response.write`.
    pub async fn write(&self, chunk: impl Into<Bytes>) -> bool {
        if self.inner.stopped.load(Ordering::SeqCst) {
            return self.inner.response.write(chunk).await;
        }
        if self.inner.response.completed() {
            return false;
        }
        let ok = self.inner.response.write(chunk).await;
        if !ok {
            self.inner.stop(true);
            return false;
        }
        self.note_write();
        true
    }

    /// Record a write made directly on the response (postpones the next heartbeat).
    pub fn note_write(&self) {
        self.inner.last_write_at.store(now_ms(), Ordering::Relaxed);
    }

    /// Stop the heartbeat (idempotent).
    pub fn stop(&self) {
        self.inner.stop(true);
    }

    pub fn is_stopped(&self) -> bool {
        self.inner.stopped.load(Ordering::SeqCst)
    }

    /// `stop.getHeartbeatStats()`.
    pub fn get_heartbeat_stats(&self) -> HeartbeatStats {
        let s = self.inner.stop_stats();
        HeartbeatStats {
            emitted: s.emitted,
            last_write_at: s.last_write_at,
            last_heartbeat_at: s.last_heartbeat_at,
            interval_ms: self.inner.interval_ms,
            stopped: self.is_stopped(),
        }
    }
}

impl Drop for SseHeartbeat {
    fn drop(&mut self) {
        self.inner.stop(true);
    }
}

/// `startSseHeartbeat(response, options)`: writes `: keep-alive\n\n` whenever nothing
/// was written for `interval_ms`, until stopped, the response completes or the client
/// disconnects. Must be called inside a Tokio runtime.
pub fn start_sse_heartbeat(response: &Response, options: SseHeartbeatOptions) -> SseHeartbeat {
    let interval_ms = options.interval_ms.unwrap_or(15_000).max(1_000);
    let payload = Bytes::from(format!(
        ": {}\n\n",
        options.comment.as_deref().unwrap_or("keep-alive")
    ));
    let inner = Arc::new(HeartbeatInner {
        response: response.clone(),
        interval_ms,
        stopped: AtomicBool::new(false),
        emitted: AtomicU64::new(0),
        last_write_at: AtomicI64::new(now_ms()),
        last_heartbeat_at: AtomicI64::new(0),
        on_stop: Mutex::new(options.on_stop),
        task: Mutex::new(None),
    });
    let weak = Arc::downgrade(&inner);
    let task = tokio::spawn(async move {
        let period = Duration::from_millis(interval_ms);
        let mut ticker = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            ticker.tick().await;
            let Some(inner) = weak.upgrade() else { return };
            if inner.stopped.load(Ordering::SeqCst) {
                return;
            }
            if inner.no_longer_writable() {
                inner.stop(false);
                return;
            }
            let now = now_ms();
            if now - inner.last_write_at.load(Ordering::Relaxed) < interval_ms as i64 {
                continue;
            }
            if !inner.response.write(payload.clone()).await {
                if inner.no_longer_writable() {
                    inner.stop(false);
                    return;
                }
                continue;
            }
            inner.emitted.fetch_add(1, Ordering::Relaxed);
            inner.last_write_at.store(now, Ordering::Relaxed);
            inner.last_heartbeat_at.store(now, Ordering::Relaxed);
        }
    });
    *inner.task.lock() = Some(task);
    // The task may have finished already (it never does before its first tick, but keep
    // the handle consistent if stop() raced with spawning).
    if inner.stopped.load(Ordering::SeqCst) {
        if let Some(t) = inner.task.lock().take() {
            t.abort();
        }
    }
    SseHeartbeat { inner }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn header_lookup() {
        let mut h = IndexMap::new();
        h.insert("content-type".to_string(), " application/json ".to_string());
        h.insert("x-empty".to_string(), "  ".to_string());
        h.insert("X-Mixed".to_string(), "v".to_string());
        assert_eq!(
            get_header_value(&h, "Content-Type").as_deref(),
            Some("application/json")
        );
        assert_eq!(get_header_value(&h, "x-empty"), None);
        assert_eq!(get_header_value(&h, "x-mixed").as_deref(), Some("v"));
        assert_eq!(get_header_value(&h, ""), None);

        // Values verified against the TS getHeaderValue under bun.
        assert_eq!(
            get_header_value_json(&json!({"Accept":["a"," ",1,true]}), "accept"),
            None
        );
        assert_eq!(
            get_header_value_json(&json!({"accept":["a"," ",1,true]}), "Accept").as_deref(),
            Some("a, 1, true")
        );
        assert_eq!(
            get_header_value_json(&json!({"x":null,"rawHeaders":["X","", "x","val"]}), "x")
                .as_deref(),
            Some("val")
        );
        assert_eq!(
            get_header_value_json(
                &json!({"headers":{"Anthropic-Version":"2023"}}),
                "anthropic-version"
            )
            .as_deref(),
            Some("2023")
        );
        assert_eq!(
            get_header_value_json(&json!({"n":5}), "N").as_deref(),
            Some("5")
        );
        assert_eq!(get_header_value_json(&json!({"a":""}), "b"), None);
    }

    #[test]
    fn referer_and_usage() {
        assert_eq!(
            normalize_image_fetch_referer(Some("https://Example.com:443/a/b?c")).as_deref(),
            Some("https://example.com")
        );
        assert_eq!(
            normalize_image_fetch_referer(Some("http://x.io:8080/p")).as_deref(),
            Some("http://x.io:8080")
        );
        assert_eq!(normalize_image_fetch_referer(Some("ftp://x.io")), None);
        assert_eq!(normalize_image_fetch_referer(Some("not a url")), None);
        assert_eq!(normalize_image_fetch_referer(None), None);
        assert_eq!(
            extract_usage_tokens(&json!({"input_tokens":3,"output_tokens":4,"total_tokens":"7"})),
            UsageTokens {
                prompt_tokens: Some(3.0),
                completion_tokens: Some(4.0),
                total_tokens: None
            }
        );
        assert_eq!(
            extract_usage_tokens(
                &json!({"prompt_tokens":1,"input_tokens":3,"completion_tokens":2,"total_tokens":3})
            ),
            UsageTokens {
                prompt_tokens: Some(1.0),
                completion_tokens: Some(2.0),
                total_tokens: Some(3.0)
            }
        );
        assert_eq!(extract_usage_tokens(&json!(null)), UsageTokens::default());
    }

    #[test]
    fn sse_parser() {
        let mut events: Vec<(String, Option<String>)> = Vec::new();
        {
            let mut parser = create_sse_data_parser(|d, e| events.push((d, e)));
            parser.feed(": comment\nevent: message_start\ndata: {\"a\":1}\r\n\r\n");
            parser.feed("data: line1\ndata:line2\n");
            parser.feed("\nevent: ping\n\n");
            parser.feed("data: [DO");
            parser.feed("NE]\n\n");
            // Multi-byte character split across chunks.
            let bytes = "data: héllo\n\n".as_bytes();
            parser.feed_bytes(&bytes[..8]);
            parser.feed_bytes(&bytes[8..]);
            parser.feed("data: tail-without-terminator\n");
        }
        assert_eq!(
            events,
            vec![
                ("{\"a\":1}".to_string(), Some("message_start".to_string())),
                ("line1\nline2".to_string(), None),
                ("[DONE]".to_string(), None),
                ("héllo".to_string(), None),
            ]
        );
    }

    #[tokio::test]
    async fn heartbeat_writes_and_stops() {
        let (res, captured) = Response::detached();
        let stopped = Arc::new(AtomicBool::new(false));
        let flag = stopped.clone();
        let hb = start_sse_heartbeat(
            &res,
            SseHeartbeatOptions {
                interval_ms: Some(1_000),
                comment: None,
                on_stop: Some(Box::new(move |_| flag.store(true, Ordering::SeqCst))),
            },
        );
        assert!(hb.write(Bytes::from_static(b"data: x\n\n")).await);
        tokio::time::sleep(Duration::from_millis(2_300)).await;
        let stats = hb.get_heartbeat_stats();
        assert!(stats.emitted >= 1, "stats {stats:?}");
        assert_eq!(stats.interval_ms, 1_000);
        hb.stop();
        assert!(stopped.load(Ordering::SeqCst));
        assert!(hb.get_heartbeat_stats().stopped);
        res.end(None);
        let (_, _, body) = captured.collect().await;
        let text = String::from_utf8_lossy(&body);
        assert!(text.starts_with("data: x\n\n: keep-alive\n\n"), "{text}");
    }
}
