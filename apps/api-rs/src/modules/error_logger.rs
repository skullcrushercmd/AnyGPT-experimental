//! Port of `apps/api/modules/errorLogger.ts`.
//!
//! Structured error logging: every logged error becomes one JSON line in
//! `<ANYGPT_LOG_DIR or ./logs>/api-errors.jsonl`, is echoed to the console, and (with
//! `ERROR_LOG_TO_REDIS=true`) is pushed onto the Redis list `REDIS_ERROR_LOG_KEY`
//! (default `api:error_logs`) trimmed to `REDIS_ERROR_LOG_MAX_ENTRIES` (default 1000).
//! Provider failures can additionally be recorded once per fingerprint in
//! `provider-unique-errors.jsonl` (dedupe set in memory + Redis set
//! `REDIS_PROVIDER_UNIQUE_ERROR_KEY`), fingerprints being scrypt hashes compatible with
//! the TypeScript service.
//!
//! Secrets (OpenAI/Google API keys, `api_key=` / `authorization:` values) are redacted
//! from messages, stacks and details; detail objects are size-capped
//! (`ERROR_LOG_MAX_DETAIL_CHARS`, `ERROR_LOG_MAX_DETAIL_KEYS`); aggregate
//! "Failed to process request" errors are condensed to a one-line summary.
//!
//! Rust API: [`log_error`] (any JSON value, like the TS for plain objects / strings),
//! [`log_error_instance`] (a JSON object treated as a JS `Error` instance),
//! [`log_anyhow_error`]; all are synchronous and cheap: the entry is built, written to
//! the file and pushed to Redis by one background task fed through a bounded channel.
//! [`flush_error_logs`] waits until everything queued so far is written.
//!
//! Fixes:
//! - Hot-path cost: `logError` no longer awaits Redis + file I/O in the request; work
//!   (redaction regexes, PBKDF2 key hash, I/O) happens on a background task. The queue
//!   is bounded (`ERROR_LOG_QUEUE_CAPACITY`, default 4096); on overflow entries are
//!   dropped and counted instead of growing memory without bound.
//! - `api-errors.jsonl` is rotated to `api-errors.jsonl.1` once it exceeds
//!   `ERROR_LOG_MAX_FILE_BYTES` (default 64 MiB; 0 disables) — it grew forever.
//! - `REDIS_ERROR_LOG_MAX_ENTRIES` that is not a positive integer falls back to 1000
//!   (`parseInt` NaN gave `LTRIM key 0 NaN` errors, and 0 gave `LTRIM 0 -1`, i.e. no cap).
//! - Log injection: CR/LF in messages and stacks are escaped in console output, so an
//!   upstream error text cannot forge extra log lines.
//! - Google API keys are matched case-insensitively: the aggregate-failure summary
//!   lower-cases provider text before it is logged, so `AIza…` became `aiza…` and slipped
//!   through the case-sensitive TS pattern (keys leaked into `api-errors.jsonl`).
//! - More secrets are redacted: `?key=`/`&token=`-style URL parameters, bare
//!   `Bearer <token>` values, xAI (`xai-`) and Groq (`gsk_`) keys, and detail keys such as
//!   `password`, `cookie`, `set-cookie`, `x-goog-api-key`, `proxy-authorization`,
//!   `access_token`, `refresh_token`, `client_secret`, `api-key`.
//! - Detail sanitization stops at depth 32 (deeply nested provider payloads could
//!   exhaust the stack).
//! - A plain-object error whose `message`/`errorMessage`/`error` is not a string (e.g.
//!   `{ error: { code: 1 } }`) made the TS throw inside `logError` (`.replace` on an
//!   object); it is now JSON-stringified.
//! - scrypt fingerprinting (N=16384, 16 MiB per hash) runs on the blocking pool, at most
//!   two at a time, and is memoized per payload; the in-memory fingerprint set is
//!   capped (`PROVIDER_UNIQUE_ERROR_MEMORY_MAX`, default 100000). The startup compaction of
//!   `provider-unique-errors.jsonl` runs in the background instead of blocking startup.

#[path = "error_logger/scrypt.rs"]
pub mod scrypt;

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use regex::{Captures, Regex};
use serde_json::{json, Map, Value};
use tokio::sync::{mpsc, oneshot, OnceCell, Semaphore};

use crate::modules::db;
use crate::modules::error_classification::{is_insufficient_credits_error, is_model_access_error, js_trim};
use crate::modules::redaction::{hash_token, redact_token};
use crate::modules::token_estimation::{js_collapse_whitespace, js_json_stringify, js_len, js_slice_prefix};
use crate::support::compat::Request;
use crate::support::js::{js_number, js_string, now_iso, truthy};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

static LOG_DIRECTORY: Lazy<PathBuf> = Lazy::new(|| {
    let configured = std::env::var("ANYGPT_LOG_DIR").unwrap_or_default();
    let configured = configured.trim();
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let dir = if configured.is_empty() { cwd.join("logs") } else { cwd.join(configured) };
    crate::log_debug!("[ErrorLogger] Current working directory: {}", cwd.display());
    crate::log_debug!("[ErrorLogger] Log directory target: {}", dir.display());
    if !dir.exists() {
        crate::log_debug!("[ErrorLogger] Log directory does not exist. Attempting to create: {}", dir.display());
        match std::fs::create_dir_all(&dir) {
            Ok(()) => crate::log_debug!("[ErrorLogger] Successfully created log directory: {}", dir.display()),
            Err(e) => crate::log_error!("[ErrorLogger] CRITICAL: Failed to create log directory: {}. Error: {e}", dir.display()),
        }
    }
    dir
});
static ERROR_LOG_FILE_PATH: Lazy<PathBuf> = Lazy::new(|| LOG_DIRECTORY.join("api-errors.jsonl"));
static PROVIDER_UNIQUE_FILE_PATH: Lazy<PathBuf> = Lazy::new(|| LOG_DIRECTORY.join("provider-unique-errors.jsonl"));

static LOG_TO_REDIS: Lazy<bool> = Lazy::new(|| std::env::var("ERROR_LOG_TO_REDIS").as_deref() == Ok("true"));
static REDIS_LOG_KEY: Lazy<String> =
    Lazy::new(|| std::env::var("REDIS_ERROR_LOG_KEY").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| "api:error_logs".into()));
static REDIS_MAX_LOG_ENTRIES: Lazy<isize> = Lazy::new(|| {
    let raw = std::env::var("REDIS_ERROR_LOG_MAX_ENTRIES").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| "1000".into());
    parse_int_prefix(&raw).filter(|n| *n > 0).map(|n| n as isize).unwrap_or(1000)
});
static PROVIDER_UNIQUE_REDIS_KEY: Lazy<String> = Lazy::new(|| {
    std::env::var("REDIS_PROVIDER_UNIQUE_ERROR_KEY")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "api:provider_unique_error_fingerprints".into())
});
static FINGERPRINT_SECRET: Lazy<String> = Lazy::new(|| {
    std::env::var("PROVIDER_UNIQUE_ERROR_HASH_SECRET").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| PROVIDER_UNIQUE_REDIS_KEY.clone())
});

fn env_non_negative_int(name: &str, default: usize) -> usize {
    let raw = std::env::var(name).ok().map(|s| crate::support::js::js_number_str(&s)).unwrap_or(f64::NAN);
    if raw.is_finite() && raw >= 0.0 {
        raw.floor() as usize
    } else {
        default
    }
}

static MAX_DETAIL_STRING_LENGTH: Lazy<usize> = Lazy::new(|| env_non_negative_int("ERROR_LOG_MAX_DETAIL_CHARS", 4000));
static MAX_DETAIL_KEYS: Lazy<usize> = Lazy::new(|| env_non_negative_int("ERROR_LOG_MAX_DETAIL_KEYS", 60));
static MAX_FILE_BYTES: Lazy<u64> = Lazy::new(|| env_non_negative_int("ERROR_LOG_MAX_FILE_BYTES", 64 * 1024 * 1024) as u64);
static QUEUE_CAPACITY: Lazy<usize> = Lazy::new(|| env_non_negative_int("ERROR_LOG_QUEUE_CAPACITY", 4096).max(1));
static UNIQUE_MEMORY_MAX: Lazy<usize> = Lazy::new(|| env_non_negative_int("PROVIDER_UNIQUE_ERROR_MEMORY_MAX", 100_000).max(1));
const MAX_SANITIZE_DEPTH: usize = 32;

/// JS `parseInt(s, 10)`: optional sign + leading digits after whitespace.
fn parse_int_prefix(s: &str) -> Option<i64> {
    let t = s.trim_start();
    let (neg, rest) = match t.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    let n: i64 = digits.parse().ok()?;
    Some(if neg { -n } else { n })
}

// ---------------------------------------------------------------------------
// Redaction
// ---------------------------------------------------------------------------

fn re(p: &str) -> Regex {
    Regex::new(p).expect("static regex")
}

static SK_KEY: Lazy<Regex> = Lazy::new(|| re(r"(?-u:\b)sk(?:-proj)?-[A-Za-z0-9_*.-]{8,}(?-u:\b)"));
static SK_PROJ_16: Lazy<Regex> = Lazy::new(|| re(r"(?i)sk-proj-[A-Za-z0-9_*.-]{16,}"));
static SK_PROJ_12: Lazy<Regex> = Lazy::new(|| re(r"(?i)sk-proj-[*A-Za-z0-9._-]{12,}"));
static SK_PROJ_ANY: Lazy<Regex> = Lazy::new(|| re(r"(?i)sk-proj-[*A-Za-z0-9._-]+"));
static SK_PROJ_REST: Lazy<Regex> = Lazy::new(|| re(r#"(?i)sk-proj-[^\s,;)'"\]}]+"#));
static GOOGLE_KEY: Lazy<Regex> = Lazy::new(|| re(r"(?i)(?-u:\b)AIza[0-9A-Za-z\-_]{16,}(?-u:\b)"));
static LABELED_SECRET: Lazy<Regex> = Lazy::new(|| {
    re(r#"(?i)(?-u:\b)(?:api[_-]?key|authorization)(?-u:\b)\s*[:=]\s*(?:bearer\s+)?(?:"[^"]+"|'[^']+'|[^\s,;]+)"#)
});
static AUTH_BEARER: Lazy<Regex> = Lazy::new(|| re(r"(?i)(?-u:\b)authorization(?-u:\b)\s*[:=]\s*bearer\s+[A-Za-z0-9._\-]+"));
// Additions (see Fixes).
static URL_SECRET_PARAM: Lazy<Regex> =
    Lazy::new(|| re(r#"(?i)([?&](?:key|api_key|apikey|api-key|access_token|token|auth|sig|signature)=)[^&\s"'#<>\[\]]*[^&\s"'#<>.,;)\[\]]"#));
static BARE_BEARER: Lazy<Regex> = Lazy::new(|| re(r"(?i)(?-u:\b)bearer\s+[A-Za-z0-9._~+/-]{16,}=*"));
static OTHER_KEYS: Lazy<Regex> = Lazy::new(|| re(r"(?-u:\b)(?:xai-|gsk_)[A-Za-z0-9]{20,}"));

/// Redact API keys / credentials from free text (`sanitizeProviderErrorText`).
pub fn sanitize_provider_error_text(value: &str) -> String {
    if value.is_empty() {
        return String::new();
    }
    let k = "[redacted-api-key]";
    let mut s = SK_KEY.replace_all(value, k).into_owned();
    for r in [&*SK_PROJ_16, &*SK_PROJ_12, &*SK_PROJ_ANY, &*SK_PROJ_REST, &*GOOGLE_KEY] {
        s = r.replace_all(&s, k).into_owned();
    }
    s = LABELED_SECRET
        .replace_all(&s, |c: &Captures| {
            let m = &c[0];
            let separator = m.chars().find(|ch| *ch == ':' || *ch == '=').unwrap_or(':');
            let label = if m.to_lowercase().contains("authorization") { "authorization" } else { "api_key" };
            format!("{label}{separator} [redacted]")
        })
        .into_owned();
    s = AUTH_BEARER.replace_all(&s, "authorization: [redacted]").into_owned();
    s = URL_SECRET_PARAM.replace_all(&s, "${1}[redacted]").into_owned();
    s = BARE_BEARER.replace_all(&s, "Bearer [redacted]").into_owned();
    OTHER_KEYS.replace_all(&s, k).into_owned()
}

/// Recursively redact every string in a JSON value (`sanitizeProviderErrorValue`).
pub fn sanitize_provider_error_value(value: &Value) -> Value {
    match value {
        Value::String(s) => Value::String(sanitize_provider_error_text(s)),
        Value::Array(a) => Value::Array(a.iter().map(sanitize_provider_error_value).collect()),
        Value::Object(m) => Value::Object(m.iter().map(|(k, v)| (k.clone(), sanitize_provider_error_value(v))).collect()),
        other => other.clone(),
    }
}

const SENSITIVE_DETAIL_KEYS: &[&str] = &[
    // TS list
    "apikey",
    "api_key",
    "authorization",
    "x-api-key",
    "token",
    "secret",
    // additions
    "api-key",
    "x-goog-api-key",
    "proxy-authorization",
    "password",
    "cookie",
    "set-cookie",
    "access_token",
    "refresh_token",
    "client_secret",
];

fn sanitize_value(value: &Value, depth: usize) -> Value {
    match value {
        Value::String(s) => {
            let sanitized = sanitize_provider_error_text(s);
            let max = *MAX_DETAIL_STRING_LENGTH;
            if max > 0 && js_len(&sanitized) > max {
                Value::String(format!("{}…", js_slice_prefix(&sanitized, max)))
            } else {
                Value::String(sanitized)
            }
        }
        Value::Array(a) => {
            if depth >= MAX_SANITIZE_DEPTH {
                return Value::String("[depth limit]".into());
            }
            Value::Array(a.iter().take(20).map(|v| sanitize_value(v, depth + 1)).collect())
        }
        Value::Object(m) => {
            if depth >= MAX_SANITIZE_DEPTH {
                return Value::String("[depth limit]".into());
            }
            Value::Object(sanitize_details_at(m, depth + 1))
        }
        other => other.clone(),
    }
}

fn sanitize_details_at(details: &Map<String, Value>, depth: usize) -> Map<String, Value> {
    let limit = if *MAX_DETAIL_KEYS > 0 { *MAX_DETAIL_KEYS } else { usize::MAX };
    let mut out = Map::new();
    for (key, value) in details.iter().take(limit) {
        let lowered = key.to_lowercase();
        if SENSITIVE_DETAIL_KEYS.contains(&lowered.as_str()) {
            let redacted = match value {
                Value::String(s) => redact_token(Some(s)).map(Value::String).unwrap_or(Value::Null),
                _ => Value::String("[redacted]".into()),
            };
            out.insert(key.clone(), redacted);
        } else if value.is_null() {
            out.insert(key.clone(), Value::Null);
        } else if value.as_array().is_some_and(|a| a.is_empty()) {
            out.insert(key.clone(), Value::String("(empty)".into()));
        } else {
            out.insert(key.clone(), sanitize_value(value, depth));
        }
    }
    out
}

/// `sanitizeDetails`: redact sensitive keys and secrets, cap keys/array items/string size.
pub fn sanitize_details(details: &Map<String, Value>) -> Map<String, Value> {
    sanitize_details_at(details, 0)
}

// ---------------------------------------------------------------------------
// Fingerprinting
// ---------------------------------------------------------------------------

static FP_PLEASE_RETRY: Lazy<Regex> = Lazy::new(|| re(r"(?i)please retry in\s+[0-9]+(?:\.[0-9]+)?(?:ns|us|µs|μs|ms|s|seconds?)\.?"));
static FP_RETRY: Lazy<Regex> = Lazy::new(|| re(r"(?i)retry in\s+[0-9]+(?:\.[0-9]+)?(?:ns|us|µs|μs|ms|s|seconds?)\.?"));
static FP_RETRY_DELAY: Lazy<Regex> = Lazy::new(|| re(r#"(?i)"retryDelay"\s*:\s*"[^"]+""#));
static FP_REQUEST_ID: Lazy<Regex> = Lazy::new(|| re(r#"(?i)"request_id"\s*:\s*"[^"]+""#));
static FP_ID_FIELD: Lazy<Regex> = Lazy::new(|| re(r#"(?i)"id"\s*:\s*"(?:chatcmpl|resp|msg|req|request)-?[^"]+""#));
static FP_ID_TOKEN: Lazy<Regex> = Lazy::new(|| re(r"(?i)(?-u:\b)(?:chatcmpl|resp|msg|req|request)-[a-z0-9._:-]+(?-u:\b)"));
static FP_UUID: Lazy<Regex> =
    Lazy::new(|| re(r"(?i)(?-u:\b)[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}(?-u:\b)"));
static FP_USER: Lazy<Regex> = Lazy::new(|| re(r"(?i)(?-u:\b)user_[a-z0-9]+(?-u:\b)"));
static FP_LATENCY: Lazy<Regex> = Lazy::new(|| re(r"(?i)latency\s+[0-9]+(?:\.[0-9]+)?ms"));
static FP_DURATION: Lazy<Regex> = Lazy::new(|| re(r"(?i)(?-u:\b)[0-9]+(?:\.[0-9]+)?(?:ns|us|µs|μs|ms|s)(?-u:\b)"));
static FP_QUOTA_METRIC: Lazy<Regex> = Lazy::new(|| re(r"(?i)quota exceeded for metric:?\s*([^,]+)"));

fn normalize_fingerprint_string(value: &str) -> String {
    let mut s = FP_PLEASE_RETRY.replace_all(value, "please retry in <retry>").into_owned();
    s = FP_RETRY.replace_all(&s, "retry in <retry>").into_owned();
    s = FP_RETRY_DELAY.replace_all(&s, "\"retryDelay\":\"<retry>\"").into_owned();
    s = FP_REQUEST_ID.replace_all(&s, "\"request_id\":\"<id>\"").into_owned();
    s = FP_ID_FIELD.replace_all(&s, "\"id\":\"<id>\"").into_owned();
    s = FP_ID_TOKEN.replace_all(&s, "<id>").into_owned();
    s = FP_UUID.replace_all(&s, "<id>").into_owned();
    s = FP_USER.replace_all(&s, "user_<id>").into_owned();
    s = FP_LATENCY.replace_all(&s, "latency <duration>").into_owned();
    s = FP_DURATION.replace_all(&s, "<duration>").into_owned();
    js_collapse_whitespace(&s)
}

const FINGERPRINT_OMIT_KEYS: &[&str] = &["stack", "responseHeaders", "errorJson", "fingerprint", "timestamp"];

fn sorted_keys(m: &Map<String, Value>) -> Vec<&String> {
    let mut keys: Vec<&String> = m.keys().collect();
    // JS default sort compares UTF-16 code units.
    keys.sort_by(|a, b| a.encode_utf16().cmp(b.encode_utf16()));
    keys
}

fn normalize_fingerprint_value(value: &Value) -> Value {
    match value {
        Value::String(s) => Value::String(normalize_fingerprint_string(s)),
        Value::Array(a) => Value::Array(a.iter().map(normalize_fingerprint_value).collect()),
        Value::Object(m) => {
            let mut out = Map::new();
            for k in sorted_keys(m) {
                if FINGERPRINT_OMIT_KEYS.contains(&k.as_str()) {
                    continue;
                }
                if k == "retryDelay" {
                    out.insert(k.clone(), json!("<retry>"));
                    continue;
                }
                out.insert(k.clone(), normalize_fingerprint_value(&m[k]));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn normalize_provider_fingerprint_key(provider: &str) -> String {
    let lower = provider.trim().to_lowercase();
    if lower.is_empty() {
        return lower;
    }
    if lower.contains("openrouter") {
        return "openrouter".into();
    }
    if lower.contains("openai") {
        return "openai".into();
    }
    if lower.contains("gemini") || lower.contains("google") || lower.contains("imagen") || lower.contains("nano-banana") {
        return "gemini".into();
    }
    if lower.contains("anthropic") {
        return "anthropic".into();
    }
    if lower.contains("deepseek") {
        return "deepseek".into();
    }
    if lower.contains("xai") || lower.contains("x-ai") {
        return "xai".into();
    }
    match lower.find('-') {
        Some(i) if i > 0 => lower[..i].to_string(),
        _ => lower,
    }
}

fn stable_value(value: &Value) -> Value {
    match value {
        Value::Array(a) => Value::Array(a.iter().map(stable_value).collect()),
        Value::Object(m) => {
            let mut out = Map::new();
            for k in sorted_keys(m) {
                if FINGERPRINT_OMIT_KEYS.contains(&k.as_str()) {
                    continue;
                }
                out.insert(k.clone(), stable_value(&m[k]));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn classify_fingerprint_error_text(text: &str) -> String {
    let lower = normalize_fingerprint_string(text).to_lowercase();
    if lower.is_empty() {
        return lower;
    }
    if let Some(c) = FP_QUOTA_METRIC.captures(&lower) {
        let m = c.get(1).map_or("", |m| m.as_str());
        if !m.is_empty() {
            return format!("quota:{}", js_trim(m));
        }
    }
    let has = |s: &str| lower.contains(s);
    if has("you exceeded your current quota") || has("resource has been exhausted") || has("insufficient_quota") {
        return "quota:exceeded".into();
    }
    if has("no eligible image models found") {
        return "imagen:no_eligible_models".into();
    }
    if has("invalid response structure received from gemini api") {
        return "gemini:invalid_response_structure".into();
    }
    if has("unable to access non-serverless model") || has("dedicated endpoint for the model") || has("model_not_available") {
        return "model:not_available_non_serverless".into();
    }
    if has("no endpoints found that support tool use") {
        return "tool_use:no_supported_endpoints".into();
    }
    if has("no endpoints found matching your data policy") {
        return "data_policy:no_supported_endpoints".into();
    }
    if has("tool choice must be auto") || has("tool_choice must be auto") {
        return "tool_choice:must_be_auto".into();
    }
    if has("specifying functions for tool_choice is not yet supported")
        || has("tool_choice parameter does not support being set")
        || has("does not support tool_choice")
        || has("specifying functions for tool choice is not yet supported")
    {
        return "tool_choice:function_not_supported".into();
    }
    if has("temporarily rate-limited upstream") {
        return "rate_limit:upstream_temporary".into();
    }
    if has("you are not allowed to sample from this model") {
        return "model:no_access_sample".into();
    }
    if has("user not found") {
        return "auth:user_not_found".into();
    }
    if has("requires that either input content or output modality contain audio") {
        return "audio:modality_required".into();
    }
    if has("provider returned error") {
        return "provider:error".into();
    }
    lower
}

fn classify_fingerprint_error_text_kind(text: &str) -> String {
    let normalized = normalize_fingerprint_string(text).to_lowercase();
    if normalized.is_empty() {
        return String::new();
    }
    let classified = classify_fingerprint_error_text(text);
    if !classified.is_empty() && classified != normalized {
        classified
    } else {
        "other".into()
    }
}

/// Insert `key: source[src]` only when the source key exists (JS drops undefined).
fn copy_field(out: &mut Map<String, Value>, key: &str, source: Option<&Value>, src: &str) {
    if let Some(v) = source.and_then(|s| s.as_object()).and_then(|o| o.get(src)) {
        out.insert(key.to_string(), v.clone());
    }
}

fn kind_of(v: Option<&Value>) -> Option<Value> {
    v.and_then(|v| v.as_str()).map(|s| Value::String(classify_fingerprint_error_text_kind(s)))
}

fn build_fingerprint_error_summary(details: Option<&Value>) -> Option<Value> {
    let details_obj = details?;
    if !details_obj.is_object() && !details_obj.is_array() {
        return None;
    }
    let response_error = details_obj.get("responseData").and_then(|d| d.get("error"));
    let metadata = response_error.and_then(|e| e.get("metadata")).filter(|m| m.is_object() || m.is_array());

    let mut summary = Map::new();
    copy_field(&mut summary, "name", Some(details_obj), "name");
    copy_field(&mut summary, "code", Some(details_obj), "code");
    copy_field(&mut summary, "status", Some(details_obj), "status");
    copy_field(&mut summary, "statusCode", Some(details_obj), "statusCode");
    copy_field(&mut summary, "responseStatus", Some(details_obj), "responseStatus");
    copy_field(&mut summary, "responseStatusText", Some(details_obj), "responseStatusText");
    if let Some(k) = kind_of(details_obj.get("message")) {
        summary.insert("messageKind".into(), k);
    }
    if let Some(re) = response_error.filter(|e| e.is_object() || e.is_array()) {
        let mut r = Map::new();
        if let Some(k) = kind_of(re.get("message")) {
            r.insert("kind".into(), k);
        }
        copy_field(&mut r, "code", Some(re), "code");
        copy_field(&mut r, "type", Some(re), "type");
        copy_field(&mut r, "status", Some(re), "status");
        summary.insert("responseError".into(), Value::Object(r));
    }
    if let Some(md) = metadata {
        let mut r = Map::new();
        copy_field(&mut r, "provider", Some(md), "provider");
        copy_field(&mut r, "provider_name", Some(md), "provider_name");
        copy_field(&mut r, "provider_id", Some(md), "provider_id");
        copy_field(&mut r, "is_byok", Some(md), "is_byok");
        if let Some(k) = kind_of(md.get("raw")) {
            r.insert("rawKind".into(), k);
        }
        summary.insert("responseErrorMetadata".into(), Value::Object(r));
    }
    Some(normalize_fingerprint_value(&Value::Object(summary)))
}

/// Fields of a provider-unique entry that feed the fingerprint.
struct UniqueEntryCore<'a> {
    provider: &'a str,
    operation: &'a str,
    error_message: &'a str,
    error_details: Option<&'a Value>,
}

fn fingerprint_payload(entry: &UniqueEntryCore<'_>) -> String {
    let mut payload = Map::new();
    payload.insert("provider".into(), json!(normalize_provider_fingerprint_key(entry.provider)));
    payload.insert("operation".into(), json!(entry.operation));
    payload.insert("errorMessageKind".into(), json!(classify_fingerprint_error_text_kind(entry.error_message)));
    if let Some(summary) = build_fingerprint_error_summary(entry.error_details) {
        payload.insert("errorSummary".into(), summary);
    }
    js_json_stringify(&stable_value(&Value::Object(payload)))
}

static FINGERPRINT_MEMO: Lazy<Mutex<HashMap<String, String>>> = Lazy::new(|| Mutex::new(HashMap::new()));
const FINGERPRINT_MEMO_MAX: usize = 4096;
static SCRYPT_PERMITS: Lazy<Semaphore> = Lazy::new(|| Semaphore::new(2));

/// Blocking: scrypt(payload, secret) hex, memoized.
fn fingerprint_for_payload_blocking(payload: &str) -> String {
    if let Some(fp) = FINGERPRINT_MEMO.lock().get(payload) {
        return fp.clone();
    }
    let fp = hex::encode(scrypt::scrypt_node_default(payload.as_bytes(), FINGERPRINT_SECRET.as_bytes(), 32));
    let mut memo = FINGERPRINT_MEMO.lock();
    if memo.len() >= FINGERPRINT_MEMO_MAX {
        memo.clear();
    }
    memo.insert(payload.to_string(), fp.clone());
    fp
}

async fn fingerprint_for_payload(payload: String) -> String {
    if let Some(fp) = FINGERPRINT_MEMO.lock().get(&payload) {
        return fp.clone();
    }
    let _permit = SCRYPT_PERMITS.acquire().await.ok();
    let p = payload.clone();
    match tokio::task::spawn_blocking(move || fingerprint_for_payload_blocking(&p)).await {
        Ok(fp) => fp,
        Err(_) => fingerprint_for_payload_blocking(&payload),
    }
}

fn round_latency(v: f64) -> Value {
    let r = crate::support::js::js_round(v).max(0.0);
    json!(r as i64)
}

/// `canonicalizeProviderUniqueErrorEntry` (blocking: may compute scrypt).
fn canonicalize_unique_entry_blocking(entry: &Value) -> Option<Map<String, Value>> {
    let provider = js_trim(entry.get("provider")?.as_str()?).to_string();
    let operation = js_trim(entry.get("operation")?.as_str()?).to_string();
    let error_message = entry.get("errorMessage")?.as_str()?.to_string();
    if provider.is_empty() || operation.is_empty() || error_message.is_empty() {
        return None;
    }
    let mut normalized = Map::new();
    normalized.insert("provider".into(), json!(provider));
    normalized.insert("operation".into(), json!(operation));
    if let Some(m) = entry.get("modelId").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
        normalized.insert("modelId".into(), json!(m));
    }
    if let Some(e) = entry.get("endpoint").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
        normalized.insert("endpoint".into(), json!(e));
    }
    if let Some(l) = entry.get("latencyMs").and_then(|v| v.as_f64()).filter(|f| f.is_finite()) {
        normalized.insert("latencyMs".into(), round_latency(l));
    }
    normalized.insert("errorMessage".into(), json!(error_message));
    let details = entry.get("errorDetails").filter(|d| d.is_object() || d.is_array());
    if let Some(d) = details {
        normalized.insert("errorDetails".into(), d.clone());
    }
    let fp = fingerprint_for_payload_blocking(&fingerprint_payload(&UniqueEntryCore {
        provider: &provider,
        operation: &operation,
        error_message: &error_message,
        error_details: details,
    }));
    let timestamp = entry.get("timestamp").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(str::to_string).unwrap_or_else(now_iso);
    let mut out = Map::new();
    out.insert("timestamp".into(), json!(timestamp));
    out.insert("fingerprint".into(), json!(fp));
    out.extend(normalized);
    Some(out)
}

static UNIQUE_FINGERPRINTS: Lazy<Mutex<HashSet<String>>> = Lazy::new(|| Mutex::new(HashSet::new()));
static PRELOAD: OnceCell<()> = OnceCell::const_new();

fn remember_fingerprint(fp: &str) {
    let mut set = UNIQUE_FINGERPRINTS.lock();
    if set.len() >= *UNIQUE_MEMORY_MAX {
        set.clear();
    }
    set.insert(fp.to_string());
}

/// `loadExistingProviderUniqueErrorFingerprints` (blocking).
fn load_existing_unique_fingerprints_blocking(path: &Path) {
    let Ok(raw) = std::fs::read_to_string(path) else { return };
    let mut compacted: Vec<String> = Vec::new();
    let mut seen = HashSet::new();
    let mut changed = false;
    for line in raw.split('\n').map(|l| l.strip_suffix('\r').unwrap_or(l)).filter(|l| !l.is_empty()) {
        let Ok(parsed) = serde_json::from_str::<Value>(line) else {
            compacted.push(line.to_string());
            continue;
        };
        let Some(canonical) = canonicalize_unique_entry_blocking(&parsed) else {
            compacted.push(line.to_string());
            continue;
        };
        let fp = canonical.get("fingerprint").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if !seen.insert(fp.clone()) {
            changed = true;
            continue;
        }
        remember_fingerprint(&fp);
        let serialized = js_json_stringify(&Value::Object(canonical));
        if serialized != line {
            changed = true;
        }
        compacted.push(serialized);
    }
    if changed {
        let contents = if compacted.is_empty() { String::new() } else { format!("{}\n", compacted.join("\n")) };
        match std::fs::write(path, contents) {
            Ok(()) => crate::log_debug!("[ErrorLogger] Compacted duplicate provider unique errors in {}", path.display()),
            Err(e) => crate::log_error!(
                "[ErrorLogger] Failed to preload provider unique error fingerprints from {}. Error: {e}",
                path.display()
            ),
        }
    }
}

async fn ensure_unique_preload() {
    PRELOAD
        .get_or_init(|| async {
            let path = PROVIDER_UNIQUE_FILE_PATH.clone();
            if path.exists() {
                let _ = tokio::task::spawn_blocking(move || load_existing_unique_fingerprints_blocking(&path)).await;
            }
        })
        .await;
}

async fn reserve_provider_unique_fingerprint(fingerprint: &str) -> bool {
    if UNIQUE_FINGERPRINTS.lock().contains(fingerprint) {
        return false;
    }
    if let Some(redis) = db::redis_ready() {
        match redis.sadd(&PROVIDER_UNIQUE_REDIS_KEY, &[fingerprint]).await {
            Ok(added) if added != 1 => {
                remember_fingerprint(fingerprint);
                return false;
            }
            Ok(_) => {}
            Err(e) => crate::log_warn!("[ErrorLogger] Redis provider unique fingerprint reservation failed for {fingerprint}: {e}"),
        }
    }
    remember_fingerprint(fingerprint);
    true
}

/// `buildProviderErrorDetails(error, extra)`.
fn build_provider_error_details(error: &Value, extra: Option<&Map<String, Value>>) -> Map<String, Value> {
    let mut details = extra.cloned().unwrap_or_default();
    let get = |k: &str| error.as_object().and_then(|o| o.get(k));
    if truthy(get("name")) {
        details.insert("name".into(), get("name").cloned().unwrap_or(Value::Null));
    }
    if truthy(get("message")) {
        details.insert("message".into(), get("message").cloned().unwrap_or(Value::Null));
    }
    for k in ["code", "status", "statusCode"] {
        if let Some(v) = get(k) {
            details.insert(k.into(), v.clone());
        }
    }
    if truthy(get("stack")) {
        details.insert("stack".into(), get("stack").cloned().unwrap_or(Value::Null));
    }
    if let Some(resp) = get("response").filter(|r| truthy(Some(r))) {
        for (src, dst) in [("status", "responseStatus"), ("statusText", "responseStatusText"), ("data", "responseData"), ("headers", "responseHeaders")] {
            if let Some(v) = resp.get(src) {
                details.insert(dst.into(), v.clone());
            }
        }
    }
    if let Some(cfg) = get("config").filter(|c| truthy(Some(c))) {
        let mut rc = Map::new();
        for k in ["method", "baseURL", "url", "timeout"] {
            if let Some(v) = cfg.get(k) {
                rc.insert(k.into(), v.clone());
            }
        }
        details.insert("requestConfig".into(), Value::Object(rc));
    }
    // (`error.toJSON()` has no JSON-value equivalent.)
    sanitize_details(&details)
}

fn sanitize_provider_error_summary(message: &str) -> String {
    static URL: Lazy<Regex> = Lazy::new(|| re(r"(?i)https?://\S+"));
    let sanitized = sanitize_provider_error_text(message);
    let normalized = js_collapse_whitespace(&URL.replace_all(&sanitized, "[url]"));
    if js_len(&normalized) <= 160 {
        return normalized;
    }
    format!("{}...", js_slice_prefix(&normalized, 157))
}

/// Context for [`log_unique_provider_error`].
#[derive(Debug, Clone, Default)]
pub struct ProviderErrorLogContext {
    pub provider: String,
    pub operation: String,
    pub model_id: Option<String>,
    pub endpoint: Option<String>,
    pub latency_ms: Option<f64>,
    /// The provider error (JSON view, e.g. from `anyhow_to_value` or an HTTP error body).
    pub error: Value,
    pub extra: Option<Map<String, Value>>,
}

/// Build the provider-unique entry (without timestamp) and its fingerprint payload.
fn build_unique_entry(ctx: &ProviderErrorLogContext) -> Option<(Map<String, Value>, String)> {
    let provider = js_trim(&ctx.provider).to_string();
    let operation = js_trim(&ctx.operation).to_string();
    if provider.is_empty() || operation.is_empty() {
        return None;
    }
    let raw_message = {
        let m = ctx.error.get("message");
        if truthy(m) {
            m.map(js_string).unwrap_or_default()
        } else if truthy(Some(&ctx.error)) {
            js_string(&ctx.error)
        } else {
            "Unknown provider error".into()
        }
    };
    let mut summarized = sanitize_provider_error_summary(&raw_message);
    if summarized.is_empty() {
        summarized = "Unknown provider error".into();
    }
    let details = Value::Object(build_provider_error_details(&ctx.error, ctx.extra.as_ref()));
    let mut entry = Map::new();
    entry.insert("provider".into(), json!(provider));
    entry.insert("operation".into(), json!(operation));
    if let Some(m) = ctx.model_id.as_ref().filter(|s| !s.is_empty()) {
        entry.insert("modelId".into(), json!(m));
    }
    if let Some(e) = ctx.endpoint.as_ref().filter(|s| !s.is_empty()) {
        entry.insert("endpoint".into(), json!(e));
    }
    if let Some(l) = ctx.latency_ms.filter(|f| f.is_finite()) {
        entry.insert("latencyMs".into(), round_latency(l));
    }
    entry.insert("errorMessage".into(), json!(summarized));
    let payload = fingerprint_payload(&UniqueEntryCore {
        provider: &provider,
        operation: &operation,
        error_message: &summarized,
        error_details: Some(&details),
    });
    entry.insert("errorDetails".into(), details);
    Some((entry, payload))
}

/// Record a provider failure once per fingerprint in `provider-unique-errors.jsonl`.
/// Never fails; call it with `tokio::spawn` from hot paths (the TS used `void`).
pub async fn log_unique_provider_error(ctx: ProviderErrorLogContext) {
    ensure_unique_preload().await;
    let Some((entry, payload)) = build_unique_entry(&ctx) else { return };
    let fingerprint = fingerprint_for_payload(payload).await;
    if !reserve_provider_unique_fingerprint(&fingerprint).await {
        return;
    }
    let mut full = Map::new();
    full.insert("timestamp".into(), json!(now_iso()));
    full.insert("fingerprint".into(), json!(fingerprint));
    full.extend(entry);
    let line = js_json_stringify(&Value::Object(full));
    let path = PROVIDER_UNIQUE_FILE_PATH.clone();
    let result = tokio::task::spawn_blocking(move || append_json_line(&path, &line, 0)).await;
    match result {
        Ok(Ok(())) => crate::log_debug!(
            "[ErrorLogger] Logged unique provider error fingerprint {fingerprint} to {}",
            PROVIDER_UNIQUE_FILE_PATH.display()
        ),
        Ok(Err(e)) => crate::log_error!("[ErrorLogger] Failed to write unique provider error log. Error: {e}"),
        Err(e) => crate::log_error!("[ErrorLogger] Failed to write unique provider error log. Error: {e}"),
    }
}

/// Fire-and-forget [`log_unique_provider_error`] (no-op outside a Tokio runtime).
pub fn spawn_log_unique_provider_error(ctx: ProviderErrorLogContext) {
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(log_unique_provider_error(ctx));
    }
}

// ---------------------------------------------------------------------------
// Aggregate-failure normalization
// ---------------------------------------------------------------------------

fn rewrite_error_stack_message(stack: Option<&str>, message: &str) -> Option<String> {
    let stack = stack.filter(|s| !s.is_empty())?;
    let mut lines: Vec<String> = stack.split('\n').map(str::to_string).collect();
    if js_trim(&lines[0]).starts_with("at ") {
        lines.insert(0, format!("Error: {message}"));
        return Some(lines.join("\n"));
    }
    lines[0] = format!("Error: {message}");
    Some(lines.join("\n"))
}

fn is_provider_attempt_aggregate_error(message: &str) -> bool {
    message.starts_with("Failed to process request:") || message.starts_with("Failed to process streaming request:")
}

/// `a ?? b` over optional JSON values.
fn nullish<'a>(a: Option<&'a Value>, b: Option<&'a Value>) -> Option<&'a Value> {
    match a {
        Some(v) if !v.is_null() => Some(v),
        _ => b,
    }
}

fn get_last_attempted_provider_id(error: &Value, details: Option<&Map<String, Value>>) -> Option<String> {
    let d = |k: &str| details.and_then(|m| m.get(k));
    let direct = nullish(d("lastProviderId"), error.get("lastProviderId"));
    if let Some(s) = direct.and_then(|v| v.as_str()).map(js_trim).filter(|s| !s.is_empty()) {
        return Some(s.to_string());
    }
    let attempted = nullish(d("attemptedProviders"), error.get("attemptedProviders"))?.as_array()?;
    attempted.last()?.as_str().map(js_trim).filter(|s| !s.is_empty()).map(str::to_string)
}

fn summarize_last_provider_error_for_logging(error: &Value, details: Option<&Map<String, Value>>) -> Option<String> {
    let raw = nullish(details.and_then(|m| m.get("lastProviderError")), error.get("lastProviderError"))?.as_str()?;
    let normalized = js_trim(raw);
    if normalized.is_empty() {
        return None;
    }
    let classified = classify_fingerprint_error_text(normalized);
    if !classified.is_empty() && classified != normalized.to_lowercase() {
        return Some(classified);
    }
    Some(sanitize_provider_error_summary(normalized))
}

fn is_likely_user_side_request_failure(error: &Value, details: Option<&Map<String, Value>>) -> bool {
    let candidates = [details.and_then(|m| m.get("lastProviderError")), error.get("lastProviderError"), error.get("message"), Some(error)];
    candidates
        .iter()
        .flatten()
        .filter_map(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_lowercase())
        .any(|message| {
            let mv = Value::String(message.clone());
            if is_model_access_error(&mv) || is_insufficient_credits_error(&mv) {
                return true;
            }
            let has = |s: &str| message.contains(s);
            message.starts_with("invalid request")
                || message.starts_with("failed to parse")
                || has("bad request")
                || has("invalid json")
                || has("invalid argument")
                || has("invalid request body")
                || has("could not extract valid user parts")
                || has("input token count exceeds")
                || has("maximum number of tokens allowed")
                || has("image input too large")
                || has("image exceeds")
                || has("fetching image from url")
                || has("cannot fetch content from the provided url")
                || has("image_url")
                || has("not available for gemini free-tier keys")
                || (has("free_tier") && has("limit: 0"))
        })
}

fn summarize_aggregate_provider_failure(error: &Value, details: &Map<String, Value>) -> String {
    let message = {
        let m = error.get("message");
        if truthy(m) {
            m.map(js_string).unwrap_or_default()
        } else if truthy(Some(error)) {
            js_string(error)
        } else {
            String::new()
        }
    };
    let prefix = if message.starts_with("Failed to process streaming request:") {
        "Failed to process streaming request"
    } else {
        "Failed to process request"
    };
    let d = |k: &str| details.get(k);
    let model_id = nullish(d("modelId"), error.get("modelId"));
    let attempted = nullish(d("attemptedProviders"), error.get("attemptedProviders"));
    let candidate_providers = nullish(d("candidateProviders"), error.get("candidateProviders")).map(js_number).unwrap_or(f64::NAN);
    let all_skipped = nullish(d("allSkippedByRateLimit"), error.get("allSkippedByRateLimit"));
    let model_suffix = if truthy(model_id) { format!(" for model {}", model_id.map(js_string).unwrap_or_default()) } else { String::new() };
    let last_provider_id = get_last_attempted_provider_id(error, Some(details));
    let last_summary = match d("lastProviderErrorSummary").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
        Some(s) => Some(s.to_string()),
        None => summarize_last_provider_error_for_logging(error, Some(details)),
    };
    if let Some(list) = attempted.and_then(|a| a.as_array()).filter(|a| !a.is_empty()) {
        let provider_suffix = last_provider_id.map(|p| format!(" Last provider: {p}.")).unwrap_or_default();
        let cause_suffix = last_summary.filter(|s| !s.is_empty()).map(|s| format!(" Cause: {s}.")).unwrap_or_default();
        return format!("{prefix} after {} provider attempt(s){model_suffix}.{provider_suffix}{cause_suffix}", list.len());
    }
    if all_skipped == Some(&Value::Bool(true)) && candidate_providers.is_finite() && candidate_providers > 0.0 {
        return format!(
            "{prefix}: all {} provider(s){model_suffix} are temporarily unavailable.",
            crate::modules::token_estimation::js_number_display(candidate_providers)
        );
    }
    format!("{prefix}{model_suffix}.")
}

struct NormalizedErrorPayload {
    message: String,
    stack: Option<String>,
    details: Option<Map<String, Value>>,
}

fn normalize_error_payload_for_logging(error: &Value, payload: NormalizedErrorPayload) -> NormalizedErrorPayload {
    if !is_provider_attempt_aggregate_error(&payload.message) {
        return payload;
    }
    let has_repeated_detail = payload.message.contains("Last error:")
        || payload
            .details
            .as_ref()
            .and_then(|d| d.get("lastProviderError"))
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.is_empty());
    if !has_repeated_detail || is_likely_user_side_request_failure(error, payload.details.as_ref()) {
        return payload;
    }
    let mut next = payload.details.clone().unwrap_or_default();
    let last_provider_id = get_last_attempted_provider_id(error, Some(&next));
    let last_summary = summarize_last_provider_error_for_logging(error, Some(&next));
    next.shift_remove("lastProviderError");
    if let Some(id) = last_provider_id {
        if !next.contains_key("lastProviderId") {
            next.insert("lastProviderId".into(), json!(id));
        }
    }
    if let Some(s) = last_summary.filter(|s| !s.is_empty()) {
        next.insert("lastProviderErrorSummary".into(), json!(s));
    }
    if !next.contains_key("failureOrigin") {
        next.insert("failureOrigin".into(), json!("upstream_provider"));
    }
    let message = summarize_aggregate_provider_failure(error, &next);
    let stack = rewrite_error_stack_message(payload.stack.as_deref(), &message);
    NormalizedErrorPayload { message, stack, details: Some(next) }
}

// ---------------------------------------------------------------------------
// logError
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ErrorShape {
    /// `error instanceof Error`
    Instance,
    /// Any other JSON value (plain object, string, number, ...).
    Plain,
}

/// Request fields captured synchronously so the entry can be built later.
#[derive(Debug, Clone, Default)]
struct RequestSnapshot {
    request_id: Option<String>,
    method: Option<String>,
    url: Option<String>,
    origin_ip: Option<String>,
    api_key: Option<String>,
}

impl RequestSnapshot {
    fn from_request(req: &Request) -> Self {
        let non_empty = |s: &str| if s.is_empty() { None } else { Some(s.to_string()) };
        let ip = req
            .ip
            .clone()
            .filter(|s| !s.is_empty())
            .or_else(|| req.header("x-forwarded-for").and_then(non_empty))
            .or_else(|| req.header("x-real-ip").and_then(non_empty));
        Self {
            request_id: non_empty(&req.request_id),
            method: non_empty(&req.method),
            url: non_empty(&req.url).or_else(|| non_empty(&req.path)),
            origin_ip: ip,
            api_key: req.api_key().filter(|k| !k.is_empty()),
        }
    }
}

struct LogJob {
    timestamp: String,
    shape: ErrorShape,
    error: Value,
    request: Option<RequestSnapshot>,
}

/// Message text from a JSON value (`String` as-is, anything else JSON).
fn message_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => js_json_stringify(other),
    }
}

fn js_typeof(v: &Value) -> &'static str {
    match v {
        Value::Null | Value::Object(_) | Value::Array(_) => "object",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
    }
}

/// Build the `api-errors.jsonl` entry (the TS `logEntry`).
fn build_error_log_entry(job: &LogJob) -> Map<String, Value> {
    let mut entry = Map::new();
    entry.insert("timestamp".into(), json!(job.timestamp));
    if let Some(id) = job.request.as_ref().and_then(|r| r.request_id.clone()) {
        entry.insert("errorId".into(), json!(id));
    }
    entry.insert("errorMessage".into(), json!("Unknown error"));
    if let Some(r) = &job.request {
        let mut put = |k: &str, v: &Option<String>| {
            if let Some(v) = v {
                entry.insert(k.into(), json!(v));
            }
        };
        put("requestMethod", &r.method);
        put("requestUrl", &r.url);
        put("originIp", &r.origin_ip);
        if let Some(key) = &r.api_key {
            if let Some(redacted) = redact_token(Some(key)) {
                entry.insert("apiKey".into(), json!(redacted));
            }
            let hash = hash_token(key);
            entry.insert("apiKeyHash".into(), json!(hash.chars().take(12).collect::<String>()));
        }
    }

    let error = &job.error;
    let apply = |normalized: NormalizedErrorPayload, entry: &mut Map<String, Value>| {
        entry.insert("errorMessage".into(), json!(sanitize_provider_error_text(&normalized.message)));
        if let Some(stack) = normalized.stack.filter(|s| !s.is_empty()) {
            entry.insert("errorStack".into(), json!(sanitize_provider_error_text(&stack)));
        }
        if let Some(d) = normalized.details.filter(|d| !d.is_empty()) {
            entry.insert("errorDetails".into(), Value::Object(sanitize_details(&d)));
        }
    };
    match (job.shape, error) {
        (ErrorShape::Instance, Value::Object(obj)) => {
            let mut details = Map::new();
            for (k, v) in obj {
                if k == "message" || k == "stack" || (k == "name" && v.as_str() == Some("Error")) {
                    continue;
                }
                details.insert(k.clone(), v.clone());
            }
            let msg = obj.get("message").filter(|m| truthy(Some(m))).map(message_text).unwrap_or_else(|| "(empty error message)".into());
            let stack = obj.get("stack").and_then(|s| s.as_str()).map(str::to_string);
            let normalized = normalize_error_payload_for_logging(
                error,
                NormalizedErrorPayload { message: msg, stack, details: if details.is_empty() { None } else { Some(details) } },
            );
            apply(normalized, &mut entry);
        }
        (_, Value::Object(_)) | (_, Value::Array(_)) => {
            // `{ ...error }` minus message/stack (arrays spread to index keys).
            let mut other = Map::new();
            match error {
                Value::Object(obj) => {
                    for (k, v) in obj {
                        if k != "message" && k != "stack" {
                            other.insert(k.clone(), v.clone());
                        }
                    }
                }
                Value::Array(a) => {
                    for (i, v) in a.iter().enumerate() {
                        other.insert(i.to_string(), v.clone());
                    }
                }
                _ => {}
            }
            let pick = ["message", "errorMessage", "error"].iter().find_map(|k| error.get(*k).filter(|v| truthy(Some(v))));
            let msg = pick.map(message_text).unwrap_or_else(|| "(no message property)".into());
            let stack = error.get("stack").filter(|s| truthy(Some(s))).map(message_text);
            let normalized = normalize_error_payload_for_logging(
                error,
                NormalizedErrorPayload { message: msg, stack, details: if other.is_empty() { None } else { Some(other) } },
            );
            apply(normalized, &mut entry);
        }
        (_, Value::String(s)) => {
            let text = if s.is_empty() { "(empty string error)" } else { s.as_str() };
            entry.insert("errorMessage".into(), json!(sanitize_provider_error_text(text)));
        }
        (_, other) => {
            entry.insert("errorMessage".into(), json!(format!("Unexpected error type: {}", js_typeof(other))));
            let details = if other.is_null() { json!({ "rawValue": "null" }) } else { other.clone() };
            entry.insert("errorDetails".into(), details);
        }
    }
    entry
}

/// Escape CR/LF so one log call is one console line.
fn one_line(s: &str) -> String {
    s.replace('\r', "\\r").replace('\n', "\\n")
}

/// Append one JSON line, rotating the file to `<name>.1` once it exceeds `max_bytes`.
fn append_json_line(path: &Path, line: &str, max_bytes: u64) -> std::io::Result<()> {
    append_json_lines(path, std::slice::from_ref(&line.to_string()), max_bytes)
}

fn append_json_lines(path: &Path, lines: &[String], max_bytes: u64) -> std::io::Result<()> {
    if max_bytes > 0 {
        if let Ok(meta) = std::fs::metadata(path) {
            if meta.len() >= max_bytes {
                let mut rotated = path.as_os_str().to_owned();
                rotated.push(".1");
                let _ = std::fs::rename(path, PathBuf::from(rotated));
            }
        }
    }
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    let mut buf = String::with_capacity(lines.iter().map(|l| l.len() + 1).sum());
    for line in lines {
        buf.push_str(line);
        buf.push('\n');
    }
    f.write_all(buf.as_bytes())
}

/// Build, echo and persist a batch of jobs: entries are built on the blocking pool,
/// each is pushed to Redis (one LTRIM per batch), and all lines go to the file in one
/// append.
async fn process_jobs(jobs: Vec<LogJob>) {
    let built = tokio::task::spawn_blocking(move || {
        jobs.iter()
            .map(|job| {
                let entry = build_error_log_entry(job);
                let line = js_json_stringify(&Value::Object(entry.clone()));
                (job.timestamp.clone(), entry, line)
            })
            .collect::<Vec<_>>()
    })
    .await;
    let Ok(built) = built else { return };
    for (timestamp, entry, _) in &built {
        crate::log_debug!("[ErrorLogger] logError called at {timestamp}");
        crate::log_error!("[ErrorLogger] {}", one_line(entry.get("errorMessage").and_then(|v| v.as_str()).unwrap_or("")));
        if let Some(stack) = entry.get("errorStack").and_then(|v| v.as_str()) {
            crate::log_error!("[ErrorLogger] Stack: {}", one_line(stack));
        }
    }
    let mut logged_to_redis = false;
    if *LOG_TO_REDIS {
        if let Some(redis) = db::redis_ready() {
            crate::log_debug!("[ErrorLogger] Attempting to log to Redis key: {}", *REDIS_LOG_KEY);
            let res = async {
                for (_, _, line) in &built {
                    redis.lpush(&REDIS_LOG_KEY, line).await?;
                }
                redis.ltrim(&REDIS_LOG_KEY, 0, *REDIS_MAX_LOG_ENTRIES - 1).await
            }
            .await;
            match res {
                Ok(()) => logged_to_redis = true,
                Err(e) => crate::log_error!("[ErrorLogger] Failed to log error to Redis key {}. Error: {e}", *REDIS_LOG_KEY),
            }
        }
    }
    let lines: Vec<String> = built.into_iter().map(|(_, _, line)| line).collect();
    let path = ERROR_LOG_FILE_PATH.clone();
    let max = *MAX_FILE_BYTES;
    match tokio::task::spawn_blocking(move || append_json_lines(&path, &lines, max)).await {
        Ok(Ok(())) => crate::log_debug!("[ErrorLogger] Successfully wrote to JSON error log: {}", ERROR_LOG_FILE_PATH.display()),
        Ok(Err(e)) => crate::log_error!(
            "[ErrorLogger] CRITICAL: Failed to write to JSON error log file: {}. Error: {e}",
            ERROR_LOG_FILE_PATH.display()
        ),
        Err(e) => crate::log_error!("[ErrorLogger] CRITICAL: Failed to write to JSON error log file. Error: {e}"),
    }
    if *LOG_TO_REDIS && logged_to_redis {
        crate::log_debug!("[ErrorLogger] Error logged to both console and Redis");
    } else if *LOG_TO_REDIS {
        crate::log_debug!("[ErrorLogger] Error logged to console and file (Redis failed or not ready)");
    } else {
        crate::log_debug!("[ErrorLogger] Error logged to console and file (Redis disabled)");
    }
}

/// Same as [`process_jobs`] without a runtime (Redis skipped).
fn process_job_inline(job: LogJob) {
    let entry = build_error_log_entry(&job);
    let line = js_json_stringify(&Value::Object(entry.clone()));
    crate::log_error!("[ErrorLogger] {}", one_line(entry.get("errorMessage").and_then(|v| v.as_str()).unwrap_or("")));
    if let Some(stack) = entry.get("errorStack").and_then(|v| v.as_str()) {
        crate::log_error!("[ErrorLogger] Stack: {}", one_line(stack));
    }
    if let Err(e) = append_json_line(&ERROR_LOG_FILE_PATH, &line, *MAX_FILE_BYTES) {
        crate::log_error!("[ErrorLogger] CRITICAL: Failed to write to JSON error log file: {}. Error: {e}", ERROR_LOG_FILE_PATH.display());
    }
}

enum WorkerMsg {
    Job(LogJob),
    Flush(oneshot::Sender<()>),
}

static WORKER: Lazy<Mutex<Option<mpsc::Sender<WorkerMsg>>>> = Lazy::new(|| Mutex::new(None));
static DROPPED: AtomicU64 = AtomicU64::new(0);

fn worker_sender(handle: &tokio::runtime::Handle) -> mpsc::Sender<WorkerMsg> {
    let mut guard = WORKER.lock();
    if let Some(tx) = guard.as_ref().filter(|tx| !tx.is_closed()) {
        return tx.clone();
    }
    let (tx, mut rx) = mpsc::channel::<WorkerMsg>(*QUEUE_CAPACITY);
    Lazy::force(&LOG_DIRECTORY);
    handle.spawn(async move {
        let mut buf = Vec::with_capacity(256);
        while rx.recv_many(&mut buf, 256).await > 0 {
            let mut jobs = Vec::new();
            for msg in buf.drain(..) {
                match msg {
                    WorkerMsg::Job(job) => jobs.push(job),
                    WorkerMsg::Flush(done) => {
                        // Everything queued before the flush is written first.
                        if !jobs.is_empty() {
                            process_jobs(std::mem::take(&mut jobs)).await;
                        }
                        let _ = done.send(());
                    }
                }
            }
            if !jobs.is_empty() {
                process_jobs(jobs).await;
            }
        }
    });
    *guard = Some(tx.clone());
    tx
}

fn enqueue(job: LogJob) {
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        process_job_inline(job);
        return;
    };
    let tx = worker_sender(&handle);
    match tx.try_send(WorkerMsg::Job(job)) {
        Ok(()) => {}
        Err(mpsc::error::TrySendError::Full(_)) => {
            let n = DROPPED.fetch_add(1, Ordering::Relaxed) + 1;
            if n == 1 || n.is_multiple_of(1000) {
                tracing::warn!("[ErrorLogger] Error log queue full; dropped {n} entries so far.");
            }
        }
        Err(mpsc::error::TrySendError::Closed(WorkerMsg::Job(job))) => {
            // The runtime that owned the worker is gone; start a new one and retry once.
            *WORKER.lock() = None;
            let _ = worker_sender(&handle).try_send(WorkerMsg::Job(job));
        }
        Err(mpsc::error::TrySendError::Closed(_)) => {}
    }
}

fn snapshot(request: Option<&Request>) -> Option<RequestSnapshot> {
    request.map(RequestSnapshot::from_request)
}

/// Log an error given as a JSON value: an object is handled like a plain JS object
/// (`message` / `errorMessage` / `error` as the message, other fields as details), a
/// string as a message; anything else as "Unexpected error type". Non-blocking.
pub fn log_error(error: &Value, request: Option<&Request>) {
    enqueue(LogJob { timestamp: now_iso(), shape: ErrorShape::Plain, error: error.clone(), request: snapshot(request) });
}

/// Log a JSON object as a JS `Error` instance (`message`, optional `stack`, every other
/// field becomes a detail). Non-blocking.
pub fn log_error_instance(error: &Value, request: Option<&Request>) {
    enqueue(LogJob { timestamp: now_iso(), shape: ErrorShape::Instance, error: error.clone(), request: snapshot(request) });
}

/// Log a Rust error like a JS `Error` (fields of a `DetailedError` become details; the
/// cause chain becomes the stack). Non-blocking.
pub fn log_anyhow_error(err: &anyhow::Error, request: Option<&Request>) {
    let mut value = crate::modules::error_classification::anyhow_to_value(err);
    if let Some(obj) = value.as_object_mut() {
        let mut stack = format!("Error: {err}");
        for cause in err.chain().skip(1) {
            stack.push_str(&format!("\n    caused by: {cause}"));
        }
        obj.insert("stack".into(), json!(stack));
    }
    log_error_instance(&value, request);
}

/// Wait until every error queued before this call has been written.
pub async fn flush_error_logs() {
    let Ok(handle) = tokio::runtime::Handle::try_current() else { return };
    let (tx, rx) = oneshot::channel();
    if worker_sender(&handle).send(WorkerMsg::Flush(tx)).await.is_ok() {
        let _ = rx.await;
    }
}

/// Number of error entries dropped because the queue was full.
pub fn dropped_error_log_count() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

#[cfg(test)]
#[path = "error_logger/parity_tests.rs"]
mod parity_tests;
