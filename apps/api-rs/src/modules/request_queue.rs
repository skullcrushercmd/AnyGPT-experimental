//! Port of `apps/api/modules/requestQueue.ts`.
//!
//! Admission control: FIFO request queues with a concurrency cap, a pending cap
//! (overload -> 503 `QUEUE_OVERLOADED`), an optional max wait (-> 503
//! `QUEUE_WAIT_TIMEOUT`) and a memory-pressure guard (-> 503 `MEMORY_PRESSURE`) that
//! reads `/proc/meminfo` and this process' memory. Three process-wide lanes exist:
//! `request-queue` (shared), `responses-queue` and `request-body-read`.
//! (The TS file has no distributed scheduler/leases; neither does this port.)
//!
//! Runtime memory mapping: Node's `process.memoryUsage()` has no Rust equivalent.
//! `rssBytes` is the resident set; `heapUsedBytes`/`heapTotalBytes` are the anonymous
//! resident memory (resident - shared pages from `/proc/self/statm`, i.e. the heap where
//! request bodies live); `externalBytes`/`arrayBuffersBytes` are 0 because Rust has no
//! separate off-heap buffer pool. The gates and thresholds are unchanged.
//!
//! Fixes:
//! - A permit is an RAII guard: releasing twice (possible with the TS closure) would
//!   decrement `running` for someone else's slot and over-admit.
//! - When a dequeued waiter was rejected by the memory guard, the TS `release()` did not
//!   wake the next waiter, so the remaining queue stalled (forever on the body-read lane,
//!   which has no max wait) even though slots were free. Dispatch now continues to the
//!   next waiter.
//! - A waiter whose caller went away (dropped future / client disconnect) is removed from
//!   the queue, and a permit handed to a waiter that is already gone is passed on instead
//!   of leaking the slot.
//! - `parseContentLengthHeader(undefined)` returned 0 (`Number('')`), so a request
//!   without `Content-Length` (chunked upload) was treated as an empty body and its
//!   body was never read. A missing/blank header is now "unknown length" (None).

use std::collections::VecDeque;
use std::future::Future;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use once_cell::sync::Lazy;
use parking_lot::{Mutex, MutexGuard};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use tokio::sync::oneshot;

use crate::modules::tier_manager::get_cached_tiers;
use crate::support::env;
use crate::support::js::{iso_from_ms, js_number, js_number_str, js_number_to_string, now_ms};

const BYTES_PER_MEGABYTE: f64 = 1024.0 * 1024.0;

// ---------------------------------------------------------------------------
// JS number helpers
// ---------------------------------------------------------------------------

/// `x.toFixed(digits)` with JS rounding (ties away from zero on the exact value).
pub(crate) fn js_to_fixed(x: f64, digits: usize) -> String {
    if !x.is_finite() || x.abs() >= 1e21 {
        return js_number_to_string(x);
    }
    let neg = x < 0.0;
    let s = format!("{:.*}", digits + 30, x.abs());
    let (int_part, frac_part) = s.split_once('.').unwrap_or((s.as_str(), ""));
    let keep = &frac_part[..digits.min(frac_part.len())];
    let round_up = frac_part.as_bytes().get(digits).is_some_and(|b| *b >= b'5');
    let mut digits_vec: Vec<u8> = int_part.bytes().chain(keep.bytes()).collect();
    if round_up {
        let mut i = digits_vec.len();
        loop {
            if i == 0 {
                digits_vec.insert(0, b'1');
                break;
            }
            i -= 1;
            if digits_vec[i] == b'9' {
                digits_vec[i] = b'0';
            } else {
                digits_vec[i] += 1;
                break;
            }
        }
    }
    let int_len = digits_vec.len() - keep.len();
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    out.push_str(std::str::from_utf8(&digits_vec[..int_len]).unwrap_or("0"));
    if digits > 0 {
        out.push('.');
        out.push_str(std::str::from_utf8(&digits_vec[int_len..]).unwrap_or(""));
    }
    out
}

/// `Number(x.toFixed(digits))`
pub(crate) fn round_fixed(x: f64, digits: usize) -> f64 {
    js_number_str(&js_to_fixed(x, digits))
}

/// A JSON number printed like JS (`1` not `1.0`); non-finite -> null.
pub(crate) fn json_num(x: f64) -> Value {
    if x.is_finite() && x.fract() == 0.0 && x.abs() < 9.007_199_254_740_992e15 {
        Value::from(x as i64)
    } else {
        serde_json::Number::from_f64(x).map(Value::Number).unwrap_or(Value::Null)
    }
}

fn bytes_to_megabytes(bytes: f64) -> f64 {
    bytes / BYTES_PER_MEGABYTE
}

// ---------------------------------------------------------------------------
// Memory readings
// ---------------------------------------------------------------------------

/// `MemoryPressureSnapshot`
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryPressureSnapshot {
    pub rss_bytes: u64,
    pub heap_used_bytes: u64,
    pub heap_total_bytes: u64,
    pub external_bytes: u64,
    pub array_buffers_bytes: u64,
    pub system_total_bytes: u64,
    pub system_free_bytes: u64,
    pub system_available_bytes: u64,
    pub swap_total_bytes: Option<u64>,
    pub swap_free_bytes: Option<u64>,
    pub swap_used_bytes: Option<u64>,
}

#[derive(Clone, Copy, Default, Debug)]
struct ProcMeminfo {
    mem_available_bytes: Option<u64>,
    swap_total_bytes: Option<u64>,
    swap_free_bytes: Option<u64>,
}

static PROC_MEMINFO_CACHE: Lazy<Mutex<(i64, Option<ProcMeminfo>)>> = Lazy::new(|| Mutex::new((0, None)));

fn parse_proc_meminfo(raw: &str) -> ProcMeminfo {
    let mut info = ProcMeminfo::default();
    for line in raw.lines() {
        // ^([A-Za-z_()]+):\s+(\d+)\s+kB$
        let Some((name, rest)) = line.split_once(':') else { continue };
        if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphabetic() || c == '_' || c == '(' || c == ')') {
            continue;
        }
        let rest = rest.trim_start();
        let Some(num) = rest.strip_suffix("kB").map(|r| r.trim_end()) else { continue };
        let Ok(kb) = num.parse::<u64>() else { continue };
        let bytes = kb.saturating_mul(1024);
        match name {
            "MemAvailable" => info.mem_available_bytes = Some(bytes),
            "SwapTotal" => info.swap_total_bytes = Some(bytes),
            "SwapFree" => info.swap_free_bytes = Some(bytes),
            _ => {}
        }
    }
    info
}

fn read_proc_meminfo() -> ProcMeminfo {
    let now = now_ms();
    {
        let c = PROC_MEMINFO_CACHE.lock();
        if let Some(info) = c.1 {
            if now - c.0 < 500 {
                return info;
            }
        }
    }
    let info = std::fs::read_to_string("/proc/meminfo").map(|raw| parse_proc_meminfo(&raw)).unwrap_or_default();
    *PROC_MEMINFO_CACHE.lock() = (now, Some(info));
    info
}

#[cfg(target_os = "linux")]
fn system_memory() -> (u64, u64) {
    // SAFETY: sysinfo only writes into the provided struct.
    unsafe {
        let mut info: libc::sysinfo = std::mem::zeroed();
        if libc::sysinfo(&mut info) == 0 {
            let unit = info.mem_unit.max(1) as u64;
            return ((info.totalram as u64).saturating_mul(unit), (info.freeram as u64).saturating_mul(unit));
        }
    }
    (0, 0)
}

#[cfg(not(target_os = "linux"))]
fn system_memory() -> (u64, u64) {
    (0, 0)
}

fn page_size() -> u64 {
    #[cfg(unix)]
    {
        // SAFETY: sysconf has no preconditions.
        let v = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if v > 0 {
            return v as u64;
        }
    }
    4096
}

/// (rss, anonymous resident) bytes for this process, cached for 100ms.
static PROCESS_MEMORY_CACHE: Lazy<Mutex<(i64, (u64, u64))>> = Lazy::new(|| Mutex::new((i64::MIN, (0, 0))));

fn process_memory() -> (u64, u64) {
    let now = now_ms();
    {
        let c = PROCESS_MEMORY_CACHE.lock();
        if now.saturating_sub(c.0) < 100 {
            return c.1;
        }
    }
    let v = std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|raw| {
            let mut it = raw.split_whitespace().map(|x| x.parse::<u64>().unwrap_or(0));
            let _size = it.next()?;
            let resident = it.next()?;
            let shared = it.next().unwrap_or(0);
            let ps = page_size();
            Some((resident * ps, resident.saturating_sub(shared) * ps))
        })
        .unwrap_or((0, 0));
    *PROCESS_MEMORY_CACHE.lock() = (now, v);
    v
}

fn system_total_bytes() -> u64 {
    system_memory().0
}

/// `getMemoryPressureSnapshot()`
pub fn get_memory_pressure_snapshot() -> MemoryPressureSnapshot {
    let (rss, anon) = process_memory();
    let proc = read_proc_meminfo();
    let (total, free) = system_memory();
    let swap_used = match (proc.swap_total_bytes, proc.swap_free_bytes) {
        (Some(t), Some(f)) => Some(t.saturating_sub(f)),
        _ => None,
    };
    MemoryPressureSnapshot {
        rss_bytes: rss,
        heap_used_bytes: anon,
        heap_total_bytes: anon,
        external_bytes: 0,
        array_buffers_bytes: 0,
        system_total_bytes: total,
        system_free_bytes: free,
        system_available_bytes: proc.mem_available_bytes.unwrap_or(free),
        swap_total_bytes: proc.swap_total_bytes,
        swap_free_bytes: proc.swap_free_bytes,
        swap_used_bytes: swap_used,
    }
}

// ---------------------------------------------------------------------------
// Memory pressure thresholds and gate
// ---------------------------------------------------------------------------

/// Thresholds (MB) used by the memory-pressure gate; defaults come from env + RAM size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryPressureThresholds {
    pub min_available_system_mb: f64,
    pub max_swap_used_mb: f64,
    pub max_rss_mb: f64,
    pub min_active_runtime_mb_for_rss_gate: f64,
    pub min_active_runtime_mb_for_swap_gate: f64,
    pub min_rss_mb_for_swap_gate: f64,
    pub max_external_mb: f64,
    pub max_array_buffers_mb: f64,
    pub small_body_bypass_bytes: f64,
}

fn positive_env_floor(name: &str, fallback: f64) -> f64 {
    let raw = env::number(name, fallback);
    if raw.is_finite() && raw > 0.0 {
        raw.floor()
    } else {
        fallback
    }
}

impl MemoryPressureThresholds {
    /// Defaults for a machine with `system_total_mb` of RAM, with env overrides.
    pub fn from_env(system_total_mb: f64) -> Self {
        let total = system_total_mb.max(1.0);
        let min_available_system_mb = positive_env_floor("REQUEST_MEMORY_MIN_AVAILABLE_SYSTEM_MB", 768f64.max(3072f64.min((total * 0.08).floor())));
        let max_swap_used_mb = positive_env_floor("REQUEST_MEMORY_MAX_SWAP_USED_MB", 4096f64.max(16384f64.min((total * 0.5).floor())));
        let max_rss_mb = positive_env_floor("REQUEST_MEMORY_MAX_RSS_MB", 1536f64.max(4096f64.min((total * 0.25).floor())));
        let min_active_runtime_mb_for_rss_gate =
            positive_env_floor("REQUEST_MEMORY_MIN_ACTIVE_RUNTIME_MB_FOR_RSS_GATE", 384f64.max(1024f64.min((max_rss_mb * 0.25).floor())));
        let min_active_runtime_mb_for_swap_gate = positive_env_floor(
            "REQUEST_MEMORY_MIN_ACTIVE_RUNTIME_MB_FOR_SWAP_GATE",
            min_active_runtime_mb_for_rss_gate.max((max_rss_mb * 0.5).floor()),
        );
        let min_rss_mb_for_swap_gate =
            positive_env_floor("REQUEST_MEMORY_MIN_RSS_MB_FOR_SWAP_GATE", min_active_runtime_mb_for_rss_gate.max((max_rss_mb * 0.9).floor()));
        let max_external_mb = positive_env_floor("REQUEST_MEMORY_MAX_EXTERNAL_MB", 256f64.max(1024f64.min((total * 0.08).floor())));
        let max_array_buffers_mb = positive_env_floor("REQUEST_MEMORY_MAX_ARRAY_BUFFERS_MB", 128f64.max(768f64.min((total * 0.05).floor())));
        let small_body_bypass_bytes = positive_env_floor("REQUEST_MEMORY_SMALL_BODY_BYPASS_BYTES", 256.0 * 1024.0);
        Self {
            min_available_system_mb,
            max_swap_used_mb,
            max_rss_mb,
            min_active_runtime_mb_for_rss_gate,
            min_active_runtime_mb_for_swap_gate,
            min_rss_mb_for_swap_gate,
            max_external_mb,
            max_array_buffers_mb,
            small_body_bypass_bytes,
        }
    }
}

static THRESHOLDS: Lazy<MemoryPressureThresholds> =
    Lazy::new(|| MemoryPressureThresholds::from_env((system_total_bytes() as f64 / BYTES_PER_MEGABYTE).floor().max(1.0)));
static MEMORY_PRESSURE_LOG_COOLDOWN_MS: Lazy<i64> = Lazy::new(|| positive_env_floor("REQUEST_MEMORY_PRESSURE_LOG_COOLDOWN_MS", 10_000.0) as i64);
static LAST_MEMORY_PRESSURE_LOG_AT: AtomicI64 = AtomicI64::new(0);

/// Active thresholds (env/RAM derived).
pub fn memory_pressure_thresholds() -> MemoryPressureThresholds {
    *THRESHOLDS
}

/// `buildMemoryPressureReasons(snapshot)` with explicit thresholds.
pub fn build_memory_pressure_reasons_with(snapshot: &MemoryPressureSnapshot, t: &MemoryPressureThresholds) -> Vec<String> {
    let mut reasons = Vec::new();
    // Only Linux says how much memory there is. Elsewhere it isn't known, which is not "none".
    let known = snapshot.system_total_bytes > 0 || snapshot.system_available_bytes > 0;
    let available_system_mb = bytes_to_megabytes(snapshot.system_available_bytes as f64);
    let swap_used_mb = snapshot.swap_used_bytes.map(|b| bytes_to_megabytes(b as f64));
    let rss_mb = bytes_to_megabytes(snapshot.rss_bytes as f64);
    let heap_used_mb = bytes_to_megabytes(snapshot.heap_used_bytes as f64);
    let external_mb = bytes_to_megabytes(snapshot.external_bytes as f64);
    let array_buffers_mb = bytes_to_megabytes(snapshot.array_buffers_bytes as f64);
    let active_runtime_mb = heap_used_mb + external_mb + array_buffers_mb;
    let rss_near_swap_gate = rss_mb >= t.min_rss_mb_for_swap_gate;
    let low_available = known && available_system_mb <= t.min_available_system_mb * 2.0;
    let runtime_swap_gate = rss_near_swap_gate && active_runtime_mb >= t.min_active_runtime_mb_for_swap_gate;
    let actionable_swap_pressure = swap_used_mb.is_some_and(|s| s >= t.max_swap_used_mb && (low_available || runtime_swap_gate));
    let elevated_swap_pressure = swap_used_mb.is_some_and(|s| s >= (t.max_swap_used_mb * 0.5).floor() && (low_available || runtime_swap_gate));

    if known && available_system_mb <= t.min_available_system_mb {
        reasons.push(format!("available_system_mb={}<={}", js_to_fixed(available_system_mb, 0), js_number_to_string(t.min_available_system_mb)));
    }
    if actionable_swap_pressure {
        reasons.push(format!("swap_used_mb={}>={}", js_to_fixed(swap_used_mb.unwrap_or(0.0), 0), js_number_to_string(t.max_swap_used_mb)));
    }
    let low_headroom = low_available || elevated_swap_pressure;
    let low_headroom_for_buffer_pressure = low_available || rss_mb >= t.max_rss_mb;
    if low_headroom && rss_mb >= t.max_rss_mb && active_runtime_mb >= t.min_active_runtime_mb_for_rss_gate {
        reasons.push(format!(
            "rss_mb={}>={} active_runtime_mb={}>={}",
            js_to_fixed(rss_mb, 0),
            js_number_to_string(t.max_rss_mb),
            js_to_fixed(active_runtime_mb, 0),
            js_number_to_string(t.min_active_runtime_mb_for_rss_gate)
        ));
    }
    if low_headroom_for_buffer_pressure && external_mb >= t.max_external_mb {
        reasons.push(format!("external_mb={}>={}", js_to_fixed(external_mb, 0), js_number_to_string(t.max_external_mb)));
    }
    if low_headroom_for_buffer_pressure && array_buffers_mb >= t.max_array_buffers_mb {
        reasons.push(format!("array_buffers_mb={}>={}", js_to_fixed(array_buffers_mb, 0), js_number_to_string(t.max_array_buffers_mb)));
    }
    reasons
}

fn build_memory_pressure_reasons(snapshot: &MemoryPressureSnapshot) -> Vec<String> {
    build_memory_pressure_reasons_with(snapshot, &THRESHOLDS)
}

fn log_memory_pressure(label: &str, reasons: &[String], snapshot: &MemoryPressureSnapshot, content_length_bytes: Option<u64>) {
    let now = now_ms();
    let last = LAST_MEMORY_PRESSURE_LOG_AT.load(Ordering::Relaxed);
    if now - last < *MEMORY_PRESSURE_LOG_COOLDOWN_MS {
        return;
    }
    if LAST_MEMORY_PRESSURE_LOG_AT.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let mut details = Map::new();
    details.insert("label".into(), json!(label));
    details.insert("reasons".into(), json!(reasons));
    if let Some(cl) = content_length_bytes {
        details.insert("contentLengthBytes".into(), json!(cl));
    }
    let mb1 = |b: u64| json_num(round_fixed(bytes_to_megabytes(b as f64), 1));
    details.insert("rssMb".into(), mb1(snapshot.rss_bytes));
    details.insert("heapUsedMb".into(), mb1(snapshot.heap_used_bytes));
    details.insert("externalMb".into(), mb1(snapshot.external_bytes));
    details.insert("arrayBuffersMb".into(), mb1(snapshot.array_buffers_bytes));
    details.insert("availableSystemMb".into(), mb1(snapshot.system_available_bytes));
    details.insert("swapUsedMb".into(), snapshot.swap_used_bytes.map(mb1).unwrap_or(Value::Null));
    let details = Value::Object(details);
    tracing::warn!("[MemoryPressure] {details}");
}

fn is_small_body_bypass_eligible(
    label: &str,
    reasons: &[String],
    snapshot: &MemoryPressureSnapshot,
    content_length_bytes: Option<u64>,
    t: &MemoryPressureThresholds,
) -> bool {
    let Some(cl) = content_length_bytes.filter(|c| *c > 0) else { return false };
    if cl as f64 > t.small_body_bypass_bytes {
        return false;
    }
    let normalized = label.to_lowercase();
    if !normalized.contains("intake") && normalized != "request-body-read" {
        return false;
    }
    let available_system_mb = bytes_to_megabytes(snapshot.system_available_bytes as f64);
    let swap_used_mb = snapshot.swap_used_bytes.map(|b| bytes_to_megabytes(b as f64));
    let severe = available_system_mb <= t.min_available_system_mb || swap_used_mb.is_some_and(|s| s >= t.max_swap_used_mb);
    if severe {
        return false;
    }
    reasons.iter().all(|r| r.starts_with("rss_mb=") || r.starts_with("external_mb=") || r.starts_with("array_buffers_mb="))
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// `RequestQueueSnapshot`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RequestQueueSnapshot {
    pub label: String,
    pub concurrency: usize,
    pub max_pending: usize,
    pub max_wait_ms: u64,
    pub in_flight: usize,
    pub pending: usize,
    pub overload_count: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_overloaded_at: Option<String>,
}

/// `QueueOverloadedError` (code `QUEUE_OVERLOADED`, status 503).
#[derive(Debug, Clone)]
pub struct QueueOverloadedError {
    pub message: String,
    pub snapshot: Option<RequestQueueSnapshot>,
}

/// `QueueWaitTimeoutError` (code `QUEUE_WAIT_TIMEOUT`, status 503).
#[derive(Debug, Clone)]
pub struct QueueWaitTimeoutError {
    pub message: String,
    pub snapshot: Option<RequestQueueSnapshot>,
}

/// `MemoryPressureError` (code `MEMORY_PRESSURE`, status 503).
#[derive(Debug, Clone)]
pub struct MemoryPressureError {
    pub message: String,
    pub label: String,
    pub reasons: Vec<String>,
    pub snapshot: MemoryPressureSnapshot,
    pub content_length_bytes: Option<u64>,
}

impl Default for QueueOverloadedError {
    fn default() -> Self {
        Self { message: "Service temporarily unavailable: request queue is busy. Retry in a few seconds.".into(), snapshot: None }
    }
}

impl Default for QueueWaitTimeoutError {
    fn default() -> Self {
        Self { message: "Service temporarily unavailable: request queue wait timed out. Retry in a few seconds.".into(), snapshot: None }
    }
}

impl QueueOverloadedError {
    pub const CODE: &'static str = "QUEUE_OVERLOADED";
    pub fn code(&self) -> &'static str {
        Self::CODE
    }
    pub fn status_code(&self) -> u16 {
        503
    }
}

impl QueueWaitTimeoutError {
    pub const CODE: &'static str = "QUEUE_WAIT_TIMEOUT";
    pub fn code(&self) -> &'static str {
        Self::CODE
    }
    pub fn status_code(&self) -> u16 {
        503
    }
}

impl MemoryPressureError {
    pub const CODE: &'static str = "MEMORY_PRESSURE";
    pub fn new(label: &str, reasons: Vec<String>, snapshot: MemoryPressureSnapshot, content_length_bytes: Option<u64>) -> Self {
        let cl = match content_length_bytes {
            Some(b) if b > 0 => format!(" content_length_mb={}", js_to_fixed(bytes_to_megabytes(b as f64), 1)),
            _ => String::new(),
        };
        let message = format!("Service temporarily unavailable: {label} rejected under memory pressure ({}).{cl}", reasons.join("; "));
        Self { message, label: label.to_string(), reasons, snapshot, content_length_bytes }
    }
    pub fn code(&self) -> &'static str {
        Self::CODE
    }
    pub fn status_code(&self) -> u16 {
        503
    }
}

macro_rules! impl_err {
    ($t:ty) => {
        impl std::fmt::Display for $t {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(&self.message)
            }
        }
        impl std::error::Error for $t {}
    };
}
impl_err!(QueueOverloadedError);
impl_err!(QueueWaitTimeoutError);
impl_err!(MemoryPressureError);

/// The `code` of a queue/memory backpressure error, if `error` is one.
pub fn backpressure_error_code(error: &anyhow::Error) -> Option<&'static str> {
    for cause in error.chain() {
        if cause.downcast_ref::<MemoryPressureError>().is_some() {
            return Some(MemoryPressureError::CODE);
        }
        if cause.downcast_ref::<QueueOverloadedError>().is_some() {
            return Some(QueueOverloadedError::CODE);
        }
        if cause.downcast_ref::<QueueWaitTimeoutError>().is_some() {
            return Some(QueueWaitTimeoutError::CODE);
        }
    }
    None
}

/// `isMemoryPressureError(error)`
pub fn is_memory_pressure_error(error: &anyhow::Error) -> bool {
    backpressure_error_code(error) == Some(MemoryPressureError::CODE)
}

/// `parseContentLengthHeader(value)` — None for missing/blank/invalid/negative values.
pub fn parse_content_length_header(value: Option<&str>) -> Option<u64> {
    let raw = value?;
    if raw.trim().is_empty() {
        return None;
    }
    let parsed = js_number_str(raw);
    if !parsed.is_finite() || parsed < 0.0 {
        return None;
    }
    Some(parsed.floor().min(u64::MAX as f64) as u64)
}

/// `parseContentLengthHeader` for a JSON header value (string or array of strings).
pub fn parse_content_length_header_value(value: Option<&Value>) -> Option<u64> {
    match value? {
        Value::String(s) => parse_content_length_header(Some(s)),
        Value::Array(a) => a.first().and_then(|v| match v {
            Value::String(s) => parse_content_length_header(Some(s)),
            other => {
                let n = js_number(other);
                (n.is_finite() && n >= 0.0).then(|| n.floor() as u64)
            }
        }),
        _ => None,
    }
}

/// `rejectOnMemoryPressure(label, contentLengthBytes?)`
#[allow(clippy::result_large_err)]
pub fn reject_on_memory_pressure(label: &str, content_length_bytes: Option<u64>) -> Result<(), MemoryPressureError> {
    let snapshot = get_memory_pressure_snapshot();
    check_memory_pressure_with(label, content_length_bytes, &snapshot, &THRESHOLDS)
}

/// The gate with an explicit snapshot/thresholds (testable).
#[allow(clippy::result_large_err)]
pub fn check_memory_pressure_with(
    label: &str,
    content_length_bytes: Option<u64>,
    snapshot: &MemoryPressureSnapshot,
    t: &MemoryPressureThresholds,
) -> Result<(), MemoryPressureError> {
    let reasons = build_memory_pressure_reasons_with(snapshot, t);
    if reasons.is_empty() {
        return Ok(());
    }
    if is_small_body_bypass_eligible(label, &reasons, snapshot, content_length_bytes, t) {
        return Ok(());
    }
    log_memory_pressure(label, &reasons, snapshot, content_length_bytes);
    Err(MemoryPressureError::new(label, reasons, *snapshot, content_length_bytes))
}

// ---------------------------------------------------------------------------
// RequestQueue
// ---------------------------------------------------------------------------

/// `RequestQueueOptions`
#[derive(Debug, Clone, Default)]
pub struct RequestQueueOptions {
    pub max_pending: Option<f64>,
    pub max_wait_ms: Option<f64>,
    pub label: Option<String>,
    pub memory_pressure_guard: bool,
}

/// `RequestQueueLane`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RequestQueueLane {
    #[default]
    Shared,
    Responses,
}

#[allow(clippy::result_large_err)]
type MemoryCheck = Arc<dyn Fn(&str) -> Result<(), MemoryPressureError> + Send + Sync>;

struct Waiter {
    id: u64,
    tx: oneshot::Sender<anyhow::Result<QueuePermit>>,
}

struct State {
    running: usize,
    queue: VecDeque<Waiter>,
    overload_count: u64,
    last_overloaded_at: i64,
    next_id: u64,
}

struct Inner {
    concurrency: usize,
    max_pending: usize,
    max_wait_ms: u64,
    label: String,
    memory_check: Option<MemoryCheck>,
    state: Mutex<State>,
}

/// A held queue slot; dropping it (or calling `release`) frees the slot exactly once.
pub struct QueuePermit {
    inner: Option<Arc<Inner>>,
}

impl QueuePermit {
    /// Release the slot now (same as dropping).
    pub fn release(self) {}

    /// A permit that holds no slot (`() => {}` in the TS).
    pub fn noop() -> Self {
        QueuePermit { inner: None }
    }
}

impl Drop for QueuePermit {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            Inner::release(&inner);
        }
    }
}

impl std::fmt::Debug for QueuePermit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueuePermit").field("label", &self.inner.as_ref().map(|i| i.label.clone())).finish()
    }
}

impl Inner {
    fn snapshot_locked(&self, st: &State) -> RequestQueueSnapshot {
        RequestQueueSnapshot {
            label: self.label.clone(),
            concurrency: self.concurrency,
            max_pending: self.max_pending,
            max_wait_ms: self.max_wait_ms,
            in_flight: st.running,
            pending: st.queue.len(),
            overload_count: st.overload_count,
            last_overloaded_at: (st.last_overloaded_at > 0).then(|| iso_from_ms(st.last_overloaded_at)),
        }
    }

    fn release(self: &Arc<Self>) {
        let mut st = self.state.lock();
        st.running = st.running.saturating_sub(1);
        self.dispatch(st);
    }

    /// Hand free slots to queued waiters, in order.
    fn dispatch<'a>(self: &'a Arc<Self>, mut st: MutexGuard<'a, State>) {
        loop {
            if st.running >= self.concurrency {
                return;
            }
            let Some(waiter) = st.queue.pop_front() else { return };
            st.running += 1;
            drop(st);
            let check = match &self.memory_check {
                Some(check) => check(&self.label),
                None => Ok(()),
            };
            let handed_off = match check {
                Err(e) => {
                    let _ = waiter.tx.send(Err(anyhow::Error::new(e)));
                    false
                }
                Ok(()) => match waiter.tx.send(Ok(QueuePermit { inner: Some(self.clone()) })) {
                    Ok(()) => true,
                    Err(returned) => {
                        // Waiter is gone: take the slot back without re-entering release().
                        if let Ok(mut permit) = returned {
                            permit.inner = None;
                        }
                        false
                    }
                },
            };
            st = self.state.lock();
            if !handed_off {
                st.running = st.running.saturating_sub(1);
            }
        }
    }

    fn remove_waiter(&self, id: u64) -> Option<RequestQueueSnapshot> {
        let mut st = self.state.lock();
        let pos = st.queue.iter().position(|w| w.id == id)?;
        st.queue.remove(pos);
        Some(self.snapshot_locked(&st))
    }
}

/// Removes the waiter from the queue if the acquiring future is dropped.
struct WaitGuard<'a> {
    inner: &'a Arc<Inner>,
    id: u64,
    armed: bool,
}

impl Drop for WaitGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.inner.remove_waiter(self.id);
        }
    }
}

/// `RequestQueue`
#[derive(Clone)]
pub struct RequestQueue {
    inner: Arc<Inner>,
}

impl RequestQueue {
    /// `new RequestQueue(concurrency, options)`
    #[allow(clippy::result_large_err)]
    pub fn new(concurrency: f64, options: RequestQueueOptions) -> Self {
        let memory_check: Option<MemoryCheck> = if options.memory_pressure_guard {
            Some(Arc::new(|label: &str| reject_on_memory_pressure(label, None)))
        } else {
            None
        };
        Self::with_memory_check(concurrency, options, memory_check)
    }

    /// Same as `new` with a custom memory gate (used by tests).
    pub fn with_memory_check(concurrency: f64, options: RequestQueueOptions, memory_check: Option<MemoryCheck>) -> Self {
        let c = if concurrency.is_nan() || concurrency == 0.0 { 1.0 } else { concurrency };
        let concurrency = c.floor().max(1.0).min(usize::MAX as f64) as usize;
        let label = options.label.as_deref().map(str::trim).filter(|s| !s.is_empty()).unwrap_or("request-queue").to_string();
        let suggested_max_pending = 16usize.max(concurrency.saturating_mul(8));
        let raw_max_pending = options.max_pending.unwrap_or(suggested_max_pending as f64);
        let max_pending = if raw_max_pending.is_finite() && raw_max_pending >= 0.0 { raw_max_pending.floor() as usize } else { suggested_max_pending };
        let raw_wait = options.max_wait_ms.unwrap_or(0.0);
        let max_wait_ms = if raw_wait.is_finite() && raw_wait > 0.0 { raw_wait.floor() as u64 } else { 0 };
        let memory_check = if options.memory_pressure_guard { memory_check } else { None };
        RequestQueue {
            inner: Arc::new(Inner {
                concurrency,
                max_pending,
                max_wait_ms,
                label,
                memory_check,
                state: Mutex::new(State { running: 0, queue: VecDeque::new(), overload_count: 0, last_overloaded_at: 0, next_id: 0 }),
            }),
        }
    }

    pub fn label(&self) -> &str {
        &self.inner.label
    }

    /// `queue.pending`
    pub fn pending(&self) -> usize {
        self.inner.state.lock().queue.len()
    }

    /// `queue.inFlight`
    pub fn in_flight(&self) -> usize {
        self.inner.state.lock().running
    }

    /// `snapshot()`
    pub fn snapshot(&self) -> RequestQueueSnapshot {
        let st = self.inner.state.lock();
        self.inner.snapshot_locked(&st)
    }

    /// `acquire()` — waits for a slot. Errors: `MemoryPressureError`,
    /// `QueueOverloadedError`, `QueueWaitTimeoutError` (downcast from anyhow).
    pub async fn acquire(&self) -> anyhow::Result<QueuePermit> {
        let inner = &self.inner;
        if let Some(check) = &inner.memory_check {
            check(&inner.label)?;
        }
        let (mut rx, id) = {
            let mut st = inner.state.lock();
            if st.running < inner.concurrency && st.queue.is_empty() {
                st.running += 1;
                return Ok(QueuePermit { inner: Some(inner.clone()) });
            }
            if st.queue.len() >= inner.max_pending {
                st.overload_count += 1;
                st.last_overloaded_at = now_ms();
                let s = inner.snapshot_locked(&st);
                return Err(anyhow::Error::new(QueueOverloadedError {
                    message: format!(
                        "Service temporarily unavailable: request queue {} is busy (concurrency={}, in_flight={}, pending={}, max_pending={}, overload_count={}). Retry in a few seconds.",
                        s.label, s.concurrency, s.in_flight, s.pending, s.max_pending, s.overload_count
                    ),
                    snapshot: Some(s),
                }));
            }
            let (tx, rx) = oneshot::channel();
            st.next_id += 1;
            let id = st.next_id;
            st.queue.push_back(Waiter { id, tx });
            // A slot may be free while others wait (transient); hand slots out in order.
            if st.running < inner.concurrency {
                inner.dispatch(st);
            }
            (rx, id)
        };
        let mut guard = WaitGuard { inner, id, armed: true };
        let received = if inner.max_wait_ms > 0 {
            match tokio::time::timeout(Duration::from_millis(inner.max_wait_ms), &mut rx).await {
                Ok(r) => r,
                Err(_) => {
                    if let Some(s) = inner.remove_waiter(id) {
                        guard.armed = false;
                        return Err(anyhow::Error::new(QueueWaitTimeoutError {
                            message: format!(
                                "Service temporarily unavailable: request queue {} waited too long (wait_ms={}, concurrency={}, in_flight={}, pending={}, max_pending={}, overload_count={}). Retry in a few seconds.",
                                s.label, s.max_wait_ms, s.concurrency, s.in_flight, s.pending, s.max_pending, s.overload_count
                            ),
                            snapshot: Some(s),
                        }));
                    }
                    // Already dequeued: the hand-off is in flight, take its result.
                    rx.await
                }
            }
        } else {
            rx.await
        };
        guard.armed = false;
        match received {
            Ok(result) => result,
            Err(_) => Err(anyhow::anyhow!("request queue {} closed", inner.label)),
        }
    }

    /// `run(fn)` — acquire, run, release (also on error/panic/cancel).
    pub async fn run<T, F, Fut>(&self, f: F) -> anyhow::Result<T>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = anyhow::Result<T>>,
    {
        let _permit = self.acquire().await?;
        f().await
    }
}

// ---------------------------------------------------------------------------
// Process-wide lanes
// ---------------------------------------------------------------------------

fn get_baseline_tier_rps() -> f64 {
    let values: Vec<f64> = get_cached_tiers()
        .values()
        .map(|tier| js_number(tier.get("rps").unwrap_or(&Value::Null)))
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if values.is_empty() {
        return 20.0;
    }
    values.into_iter().fold(f64::INFINITY, f64::min).floor()
}

static SYSTEM_MEMORY_BYTES: Lazy<f64> = Lazy::new(|| system_total_bytes() as f64);

/// Pure version of the REQUEST_QUEUE_CONCURRENCY computation.
pub fn compute_request_queue_concurrency(baseline_tier_rps: f64, rss: f64, external: f64, heap_used: f64, system_memory: f64, configured: Option<f64>) -> usize {
    let active_runtime = (rss - heap_used - external).max(0.0);
    let ratio = |x: f64| if system_memory > 0.0 { x / system_memory } else { 0.0 };
    let memory_ratio = ratio(rss);
    let external_ratio = ratio(external);
    let active_ratio = ratio(active_runtime);
    let severe = external_ratio >= 0.03 || memory_ratio >= 0.12 || active_ratio >= 0.03;
    let memory_aware_cap: f64 = if severe {
        1.0
    } else if external_ratio >= 0.025 || memory_ratio >= 0.1 {
        2.0
    } else if external_ratio >= 0.02 || memory_ratio >= 0.08 {
        3.0
    } else if external_ratio >= 0.015 || memory_ratio >= 0.06 {
        4.0
    } else if memory_ratio >= 0.04 {
        6.0
    } else {
        24.0
    };
    let minimum: f64 = if memory_ratio >= 0.08 || external_ratio >= 0.015 { 1.0 } else { 2.0 };
    let scaled_by_tier = minimum.max(24f64.min((baseline_tier_rps / 2.0).ceil()));
    let configured = configured.unwrap_or(scaled_by_tier);
    if !configured.is_finite() || configured <= 0.0 {
        return minimum.max(memory_aware_cap.min(scaled_by_tier)) as usize;
    }
    1f64.max(memory_aware_cap.min(configured.floor())) as usize
}

static REQUEST_QUEUE_CONCURRENCY: Lazy<usize> = Lazy::new(|| {
    let (rss, anon) = process_memory();
    let configured = env::raw("REQUEST_QUEUE_CONCURRENCY").map(|s| js_number_str(&s));
    compute_request_queue_concurrency(get_baseline_tier_rps(), rss as f64, 0.0, anon as f64, *SYSTEM_MEMORY_BYTES, configured)
});

fn env_non_negative_floor(name: &str, fallback: f64) -> f64 {
    let raw = env::number(name, fallback);
    if !raw.is_finite() || raw < 0.0 {
        fallback
    } else {
        raw.floor()
    }
}

fn env_positive_floor_or(name: &str, fallback: f64) -> f64 {
    let raw = env::number(name, fallback);
    if !raw.is_finite() || raw <= 0.0 {
        fallback
    } else {
        raw.floor()
    }
}

fn env_wait_ms(name: &str, fallback: f64) -> f64 {
    let raw = env::number(name, fallback);
    if !raw.is_finite() || raw <= 0.0 {
        0.0
    } else {
        raw.floor()
    }
}

static REQUEST_QUEUE_MAX_PENDING: Lazy<f64> = Lazy::new(|| {
    let suggested = 2048f64.min(256f64.max((*REQUEST_QUEUE_CONCURRENCY as f64) * 48.0).max(get_baseline_tier_rps() * 12.0));
    env_non_negative_floor("REQUEST_QUEUE_MAX_PENDING", suggested)
});
static REQUEST_QUEUE_MAX_WAIT_MS: Lazy<f64> = Lazy::new(|| env_wait_ms("REQUEST_QUEUE_MAX_WAIT_MS", 15_000.0));
static MEMORY_PRESSURE_IDLE_SMALL_BODY_BYPASS_BYTES: Lazy<f64> =
    Lazy::new(|| env_non_negative_floor("MEMORY_PRESSURE_IDLE_SMALL_BODY_BYPASS_BYTES", 16.0 * 1024.0));
static REQUEST_BODY_READ_QUEUE_CONCURRENCY: Lazy<f64> =
    Lazy::new(|| env_positive_floor_or("REQUEST_BODY_READ_QUEUE_CONCURRENCY", 4f64.max(8f64.min(*REQUEST_QUEUE_CONCURRENCY as f64))));
static REQUEST_BODY_READ_QUEUE_MAX_PENDING: Lazy<f64> =
    Lazy::new(|| env_non_negative_floor("REQUEST_BODY_READ_QUEUE_MAX_PENDING", 256f64.max(*REQUEST_BODY_READ_QUEUE_CONCURRENCY * 64.0)));
static RESPONSES_QUEUE_CONCURRENCY: Lazy<f64> =
    Lazy::new(|| env_positive_floor_or("RESPONSES_QUEUE_CONCURRENCY", 4f64.max(12f64.min(*REQUEST_QUEUE_CONCURRENCY as f64))));
static RESPONSES_QUEUE_MAX_PENDING: Lazy<f64> =
    Lazy::new(|| env_non_negative_floor("RESPONSES_QUEUE_MAX_PENDING", 256f64.max(*RESPONSES_QUEUE_CONCURRENCY * 96.0)));
static RESPONSES_QUEUE_MAX_WAIT_MS: Lazy<f64> = Lazy::new(|| env_wait_ms("RESPONSES_QUEUE_MAX_WAIT_MS", *REQUEST_QUEUE_MAX_WAIT_MS));

/// `MEMORY_PRESSURE_IDLE_SMALL_BODY_BYPASS_BYTES` (read by callers that bypass small bodies).
pub fn memory_pressure_idle_small_body_bypass_bytes() -> f64 {
    *MEMORY_PRESSURE_IDLE_SMALL_BODY_BYPASS_BYTES
}

/// `requestBodyReadQueue`
pub static REQUEST_BODY_READ_QUEUE: Lazy<RequestQueue> = Lazy::new(|| {
    RequestQueue::new(
        *REQUEST_BODY_READ_QUEUE_CONCURRENCY,
        RequestQueueOptions {
            label: Some("request-body-read".into()),
            max_pending: Some(*REQUEST_BODY_READ_QUEUE_MAX_PENDING),
            max_wait_ms: None,
            memory_pressure_guard: true,
        },
    )
});

/// `requestQueue`
pub static REQUEST_QUEUE: Lazy<RequestQueue> = Lazy::new(|| {
    RequestQueue::new(
        *REQUEST_QUEUE_CONCURRENCY as f64,
        RequestQueueOptions {
            label: Some("request-queue".into()),
            max_pending: Some(*REQUEST_QUEUE_MAX_PENDING),
            max_wait_ms: Some(*REQUEST_QUEUE_MAX_WAIT_MS),
            memory_pressure_guard: true,
        },
    )
});

/// `responsesQueue`
pub static RESPONSES_QUEUE: Lazy<RequestQueue> = Lazy::new(|| {
    RequestQueue::new(
        *RESPONSES_QUEUE_CONCURRENCY,
        RequestQueueOptions {
            label: Some("responses-queue".into()),
            max_pending: Some(*RESPONSES_QUEUE_MAX_PENDING),
            max_wait_ms: Some(*RESPONSES_QUEUE_MAX_WAIT_MS),
            memory_pressure_guard: true,
        },
    )
});

pub fn request_body_read_queue() -> &'static RequestQueue {
    &REQUEST_BODY_READ_QUEUE
}

pub fn request_queue() -> &'static RequestQueue {
    &REQUEST_QUEUE
}

pub fn responses_queue() -> &'static RequestQueue {
    &RESPONSES_QUEUE
}

/// `isQueueSaturated(queue, { pendingRatioThreshold = 0.8, inFlightRatioThreshold = 1 })`
pub fn is_queue_saturated(queue: &RequestQueue, pending_ratio_threshold: Option<f64>, in_flight_ratio_threshold: Option<f64>) -> bool {
    let s = queue.snapshot();
    let clamp01 = |x: f64| x.clamp(0.0, 1.0);
    let pending_threshold = clamp01(pending_ratio_threshold.unwrap_or(0.8));
    let in_flight_threshold = clamp01(in_flight_ratio_threshold.unwrap_or(1.0));
    let pending_ratio = if s.max_pending > 0 { s.pending as f64 / s.max_pending as f64 } else { 0.0 };
    let in_flight_ratio = if s.concurrency > 0 { s.in_flight as f64 / s.concurrency as f64 } else { 0.0 };
    s.pending >= s.max_pending || pending_ratio >= pending_threshold || in_flight_ratio >= in_flight_threshold
}

/// `acquireRequestBodyReadPermit(label, contentLengthBytes?)`
pub async fn acquire_request_body_read_permit(label: &str, content_length_bytes: Option<u64>) -> anyhow::Result<QueuePermit> {
    let memory_label = match content_length_bytes {
        Some(cl) => format!("{label} content_length={cl}"),
        None => label.to_string(),
    };
    reject_on_memory_pressure(&memory_label, content_length_bytes)?;
    let permit = REQUEST_BODY_READ_QUEUE.acquire().await?;
    // On error the permit is dropped, which releases the slot.
    reject_on_memory_pressure(&memory_label, content_length_bytes)?;
    Ok(permit)
}

/// `getLocalRequestQueueSnapshots()`
pub fn get_local_request_queue_snapshots() -> Vec<Value> {
    let with_lane = |lane: &str, q: &RequestQueue| {
        let mut m = Map::new();
        m.insert("lane".into(), json!(lane));
        if let Value::Object(s) = serde_json::to_value(q.snapshot()).unwrap_or(Value::Null) {
            m.extend(s);
        }
        Value::Object(m)
    };
    vec![with_lane("shared", &REQUEST_QUEUE), with_lane("responses", &RESPONSES_QUEUE), with_lane("request-body-read", &REQUEST_BODY_READ_QUEUE)]
}

/// `getRequestQueueForLane(lane = 'shared')`
pub fn get_request_queue_for_lane(lane: RequestQueueLane) -> &'static RequestQueue {
    match lane {
        RequestQueueLane::Responses => &RESPONSES_QUEUE,
        RequestQueueLane::Shared => &REQUEST_QUEUE,
    }
}

/// `getRequestQueueSnapshot(extra = {})` for the shared lane.
pub fn get_request_queue_snapshot(extra: Option<&Map<String, Value>>) -> Value {
    build_request_queue_snapshot(&REQUEST_QUEUE.snapshot(), extra)
}

/// The derived health view of a queue snapshot (pure part of `getRequestQueueSnapshot`).
pub fn build_request_queue_snapshot(snapshot: &RequestQueueSnapshot, extra: Option<&Map<String, Value>>) -> Value {
    let snapshot_value = serde_json::to_value(snapshot).unwrap_or(Value::Null);
    let concurrency = (snapshot.concurrency as f64).max(1.0);
    let max_pending = (snapshot.max_pending as f64).max(1.0);
    let in_flight = snapshot.in_flight as f64;
    let pending = snapshot.pending as f64;
    let available_concurrency = (concurrency - in_flight).max(0.0);
    let available_pending = (max_pending - pending).max(0.0);
    let utilization = round_fixed(in_flight / concurrency, 3);
    let pending_utilization = round_fixed(pending / max_pending, 3);
    let wait_ms = snapshot.max_wait_ms as f64;
    let wait_seconds = round_fixed(wait_ms / 1000.0, 3);
    let pressure_score = round_fixed(utilization.max(pending_utilization), 3);
    let idle = in_flight == 0.0 && pending == 0.0;
    let queue_state = if idle {
        "idle"
    } else if in_flight >= concurrency && pending > 0.0 {
        "overloaded"
    } else if pending > 0.0 {
        "backlogged"
    } else if in_flight >= concurrency {
        "saturated"
    } else {
        "active"
    };
    let saturated = in_flight >= concurrency;
    let near_saturation = utilization >= 0.9 || pending_utilization >= 0.9;
    let backlogged = pending > 0.0;
    let overloaded = saturated && pending > 0.0;
    let pressure_tier = if idle {
        "idle"
    } else if overloaded || pressure_score >= 1.0 {
        "critical"
    } else if near_saturation || pressure_score >= 0.9 {
        "high"
    } else if pressure_score >= 0.6 {
        "elevated"
    } else {
        "normal"
    };
    // The TS read these from the snapshot object; the queue snapshot never carries them,
    // so they are always inactive here. Kept for parity of the derived fields.
    let memory_pressure_reasons: Vec<String> = snapshot_value
        .get("memoryPressureReasons")
        .and_then(Value::as_array)
        .map(|a| a.iter().map(|r| crate::support::js::js_string(r).to_lowercase()).collect())
        .unwrap_or_default();
    let memory_pressure_active = crate::support::js::truthy(snapshot_value.get("memoryPressureActive")) || !memory_pressure_reasons.is_empty();
    let runtime_capacity_likely = idle
        || (in_flight <= 1.0 && pending == 0.0)
        || (memory_pressure_active && !overloaded && pending <= 64f64.max((max_pending * 0.05).floor()));
    let memory_pressure_likely = memory_pressure_active || (runtime_capacity_likely && pressure_tier != "critical");
    let bottleneck = if memory_pressure_likely {
        "memory-pressure"
    } else if runtime_capacity_likely {
        "runtime-capacity"
    } else {
        "queue-capacity"
    };
    let failure_origin = if memory_pressure_likely {
        "memory_pressure"
    } else if runtime_capacity_likely {
        "runtime_capacity"
    } else {
        "queue_capacity"
    };
    let health_summary = format!(
        "{queue_state}|tier={pressure_tier}|bottleneck={bottleneck}|origin={failure_origin}|u={}|p={}|w={}ms|in={}/{}|q={}/{}",
        js_to_fixed(utilization, 2),
        js_to_fixed(pending_utilization, 2),
        js_number_to_string(wait_ms),
        js_number_to_string(in_flight),
        js_number_to_string(concurrency),
        js_number_to_string(pending),
        js_number_to_string(max_pending)
    );
    let mut out = match snapshot_value {
        Value::Object(m) => m,
        _ => Map::new(),
    };
    out.insert("utilization".into(), json_num(utilization));
    out.insert("pendingUtilization".into(), json_num(pending_utilization));
    out.insert("pressureScore".into(), json_num(pressure_score));
    out.insert("pressureTier".into(), json!(pressure_tier));
    out.insert("availableConcurrency".into(), json_num(available_concurrency));
    out.insert("availablePending".into(), json_num(available_pending));
    out.insert("waitMs".into(), json_num(wait_ms));
    out.insert("waitSeconds".into(), json_num(wait_seconds));
    out.insert("idle".into(), json!(idle));
    out.insert("queueState".into(), json!(queue_state));
    out.insert("healthSummary".into(), json!(health_summary));
    out.insert("saturated".into(), json!(saturated));
    out.insert("nearSaturation".into(), json!(near_saturation));
    out.insert("backlogged".into(), json!(backlogged));
    out.insert("overloaded".into(), json!(overloaded));
    if let Some(extra) = extra {
        for (k, v) in extra {
            out.insert(k.clone(), v.clone());
        }
    }
    Value::Object(out)
}

#[cfg(test)]
mod tests;
