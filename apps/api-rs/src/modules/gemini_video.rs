//! Port of `apps/api/modules/geminiVideo.ts`.
//!
//! Veo video generation through the Gemini API's long-running operations:
//! `POST {base}/models/{model}:predictLongRunning` starts a job, `GET {base}/{operation}`
//! polls it, and the finished operation names a file URI that is downloaded (with the
//! same `x-goog-api-key`) for `/v1/videos/{id}/content`. Requests use the shared pooled
//! client; the API key only ever travels in the `x-goog-api-key` header.
//!
//! Errors carry the TS `statusCode` (and `providerId` where the TS set it) as
//! [`DetailedError`] fields, so route error handlers can read them like in the TS.
//!
//! Fixes vs. the TS:
//! - SSRF: operation names and content URIs come from the upstream response (and from
//!   the cache). Operation names must be a plain resource path (no `..`, query,
//!   fragment, `%`, `@` or `\`), and content URIs / redirects are only followed to the
//!   provider's own origin or to `https` Google hosts (`*.googleapis.com`,
//!   `*.googleusercontent.com`); anything else is refused with a 502 before a request
//!   is made. URIs with user-info are refused.
//! - Redirects are followed manually (at most 5) and the API key is only sent to the
//!   provider's origin or `https://generativelanguage.googleapis.com`; undici (and
//!   reqwest) would have kept `x-goog-api-key` on a redirect to any host (e.g. the
//!   signed `*.googleusercontent.com` / `storage.googleapis.com` download URL).
//! - Upstream JSON bodies are read with a size cap (`PROVIDER_MAX_RESPONSE_BYTES`,
//!   default 64 MiB) and error bodies with a 64 KiB cap; bodies are also bounded by an
//!   idle timeout (the request timeout between chunks), the TS waited forever after the
//!   response headers.
//! - The API key is redacted from upstream error text copied into error messages.
//! - A non-numeric `GEMINI_VIDEO_CACHE_TTL_MS` produced a `NaN` TTL; it now falls back
//!   to the two-day default (and the TTL is a whole number of milliseconds).
//! - [`pipe_gemini_video_content_to_response`] streams the video to the client instead
//!   of buffering the whole file (the TS route did `arrayBuffer()` then `end()`); headers
//!   and bytes are the same (bodies of unknown length over 1 MiB go out chunked instead
//!   of with a computed `Content-Length`). The TS forwarded the upstream
//!   `Content-Length` even when fetch had transparently decompressed the body (wrong
//!   length); here the length always describes the bytes sent, and a `Content-Encoding`
//!   the client library did not decode is forwarded with the still-encoded bytes.
//! - [`VideoRequestCacheProvider`] / [`VideoRetryProvider`] `Debug` output redacts the
//!   API key.
//! - Cache entries deserialize leniently (fractional or string `ttlMs`/attempt counts,
//!   missing fields), so an entry written by the TS never becomes unreadable.
//!
//! Note: [`VideoRequestCacheProvider`] serializes its fields in the TS type's order;
//! TS spreads (`{...provider, contentUri}`) could put a key elsewhere. Same JSON object.

use std::time::Duration;

use bytes::{Bytes, BytesMut};
use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{json, Map, Value};
use url::Url;

use crate::modules::error_classification::{js_trim, DetailedError};
use crate::modules::http::http_client_no_redirect;
use crate::modules::media_parsing::detect_mime_type_from_base64;
use crate::modules::openai_provider_selection::{ProviderKind, VideoGenerationProviderSelection};
use crate::modules::url_guards::hostname_matches;
use crate::modules::video_pricing::resolve_video_default_duration_seconds;
use crate::modules::video_request_cache::{normalize_positive_integer, to_ms};
use crate::providers::gemini::upstream::{
    describe_reqwest_error, encode_uri_component, next_chunk, read_body_limited, read_error_text, redact_secret, status_text,
    MAX_RESPONSE_BYTES,
};
use crate::support::compat::Response;
use crate::support::js::{date_parse, iso_from_ms, now_ms, truthy};
use crate::support::env;

const DEFAULT_GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
const MIN_CACHE_TTL_MS: f64 = 60.0 * 60.0 * 1000.0;
const DEFAULT_CACHE_TTL_MS: f64 = 2.0 * 24.0 * 60.0 * 60.0 * 1000.0;
/// Hosts a content URI / redirect may point to besides the provider's own origin.
const GOOGLE_MEDIA_HOSTS: &[&str] = &["googleapis.com", "googleusercontent.com"];
/// Hosts (besides the provider's origin) that receive the API key.
const GOOGLE_API_KEY_HOSTS: &[&str] = &["generativelanguage.googleapis.com"];
const MAX_REDIRECTS: usize = 5;
/// Bodies up to this size are forwarded with one `end()`; larger ones are streamed.
const FORWARD_BUFFER_BYTES: usize = 1024 * 1024;

/// `GEMINI_VIDEO_CACHE_TTL_MS` (default two days, at least one hour).
pub static GEMINI_VIDEO_CACHE_TTL_MS: Lazy<u64> = Lazy::new(|| {
    let raw = env::number("GEMINI_VIDEO_CACHE_TTL_MS", DEFAULT_CACHE_TTL_MS);
    let v = if raw.is_nan() || raw == f64::INFINITY { DEFAULT_CACHE_TTL_MS } else { raw };
    to_ms(MIN_CACHE_TTL_MS.max(v).floor())
});

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

fn deserialize_kind<'de, D: Deserializer<'de>>(d: D) -> Result<Option<ProviderKind>, D::Error> {
    let v: Option<String> = Option::deserialize(d)?;
    Ok(match v.as_deref() {
        Some("openai") => Some(ProviderKind::Openai),
        Some("xai") => Some(ProviderKind::Xai),
        Some("gemini") => Some(ProviderKind::Gemini),
        _ => None,
    })
}

/// Whole positive milliseconds / counts from a cache entry: numbers (floored) or numeric
/// strings; anything else (including `NaN`-producing values) reads as unset. TS-written
/// entries may hold fractional TTLs (`GEMINI_VIDEO_CACHE_TTL_MS` was not floored).
fn deserialize_lenient_u64<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u64>, D::Error> {
    let v: Option<Value> = Option::deserialize(d)?;
    Ok(match v {
        Some(Value::Number(n)) => n.as_f64().filter(|f| f.is_finite() && *f >= 0.0).map(|f| to_ms(f.floor())),
        Some(ref s @ Value::String(_)) => normalize_positive_integer(Some(s)).map(to_ms),
        _ => None,
    })
}

/// Present-but-null stays `Some(None)` (the TS `imageUrl?: string | null`).
fn deserialize_double_option<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Option<Option<T>>, D::Error> {
    Option::<T>::deserialize(d).map(Some)
}

/// `VideoRequestCacheProvider`: what the routes remember about a video request (whose
/// key/base URL created it, the Gemini operation, retry state). Serializes like the TS
/// object (camelCase, unset fields omitted).
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VideoRequestCacheProvider {
    #[serde(default)]
    pub api_key: String,
    #[serde(default)]
    pub base_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "deserialize_kind")]
    pub kind: Option<ProviderKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_uri: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "deserialize_lenient_u64")]
    pub ttl_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_request_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_state: Option<VideoRetryState>,
}

impl std::fmt::Debug for VideoRequestCacheProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VideoRequestCacheProvider")
            .field("api_key", &"[REDACTED]")
            .field("base_url", &self.base_url)
            .field("kind", &self.kind)
            .field("operation_name", &self.operation_name)
            .field("model_id", &self.model_id)
            .field("content_uri", &self.content_uri)
            .field("ttl_ms", &self.ttl_ms)
            .field("active_request_id", &self.active_request_id)
            .field("retry_state", &self.retry_state)
            .finish()
    }
}

/// `VideoRetryProvider`: `{ apiKey, baseUrl }`.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VideoRetryProvider {
    #[serde(default)]
    pub api_key: String,
    #[serde(default)]
    pub base_url: String,
}

impl std::fmt::Debug for VideoRetryProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VideoRetryProvider").field("api_key", &"[REDACTED]").field("base_url", &self.base_url).finish()
    }
}

/// `VideoRetryState`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VideoRetryState {
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub prompt: String,
    /// Absent / `null` / a URL, like the TS `imageUrl?: string | null`.
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "deserialize_double_option")]
    pub image_url: Option<Option<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_body: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "deserialize_lenient_u64")]
    pub attempt_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "deserialize_lenient_u64")]
    pub max_attempts: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempted_providers: Option<Vec<VideoRetryProvider>>,
}

/// Parameters of [`request_gemini_video_generation`].
#[derive(Debug, Clone, Copy)]
pub struct GeminiVideoGenerationParams<'a> {
    pub provider: &'a VideoGenerationProviderSelection,
    pub model_id: &'a str,
    pub prompt: &'a str,
    pub image_url: Option<&'a str>,
    pub request_body: &'a Value,
    pub upstream_timeout_ms: u64,
}

/// Result of [`request_gemini_video_generation`].
#[derive(Debug, Clone)]
pub struct GeminiVideoGeneration {
    /// The OpenAI-style video object returned to the client.
    pub response_json: Value,
    pub request_id: String,
    /// What to store in the video request cache under `request_id`.
    pub provider: VideoRequestCacheProvider,
}

/// Result of [`download_gemini_video_content`].
#[derive(Debug)]
pub struct GeminiVideoContent {
    /// The successful (2xx) upstream response; its body has not been read.
    pub upstream_res: reqwest::Response,
    /// The operation fetched to find the URI (only when the cache had no URI).
    pub operation: Option<Value>,
    pub content_uri: String,
    pub mime_type: Option<String>,
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn status_error(message: impl Into<String>, status: u16, provider_id: Option<&str>) -> anyhow::Error {
    let mut e = DetailedError::new(message).with("statusCode", status);
    if let Some(id) = provider_id.filter(|s| !s.is_empty()) {
        e = e.with("providerId", id);
    }
    anyhow::Error::new(e)
}

/// `normalizeBaseUrl(baseUrl)`: trimmed, without trailing slashes, Gemini default.
pub fn normalize_base_url(base_url: Option<&str>) -> String {
    let trimmed = js_trim(base_url.unwrap_or(""));
    let stripped = trimmed.trim_end_matches('/');
    if stripped.is_empty() {
        DEFAULT_GEMINI_BASE_URL.to_string()
    } else {
        stripped.to_string()
    }
}

/// `normalizeOperationName(value)`: trimmed, leading slashes removed; `""` for non-strings.
pub fn normalize_operation_name(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(s)) => js_trim(s).trim_start_matches('/').to_string(),
        _ => String::new(),
    }
}

/// A plain resource path such as `models/veo-3.0-generate-001/operations/abc`.
fn is_safe_operation_name(name: &str) -> bool {
    !name.is_empty()
        && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '~' | ':' | '/'))
        && name.split('/').all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

fn parse_data_url(value: &str) -> Option<(String, String)> {
    // JS `/^data:([^;]+);base64,(.+)$/`: `.` excludes line terminators.
    static DATA_URL: Lazy<Regex> = Lazy::new(|| Regex::new(r"^data:([^;]+);base64,([^\n\r\x{2028}\x{2029}]+)$").unwrap());
    let c = DATA_URL.captures(value)?;
    Some((c[1].to_string(), c[2].to_string()))
}

/// `getAliasedFieldValue(source, aliases)`: the first alias present on an object.
fn aliased<'a>(source: Option<&'a Value>, aliases: &[&str]) -> Option<&'a Value> {
    let obj = source?.as_object()?;
    aliases.iter().find_map(|a| obj.get(*a))
}

/// `getAliasedTrimmedString(source, aliases)`.
fn aliased_trimmed(source: Option<&Value>, aliases: &[&str]) -> String {
    match aliased(source, aliases) {
        Some(Value::String(s)) => js_trim(s).to_string(),
        _ => String::new(),
    }
}

/// `normalizeMimeType(value, fallback)`.
fn normalize_mime_type(value: Option<&Value>, fallback: &str) -> String {
    match value {
        Some(Value::String(s)) if !js_trim(s).is_empty() => js_trim(s).to_string(),
        _ => fallback.to_string(),
    }
}

/// `value.x && typeof value.x === 'object'` (arrays count as objects in JS).
fn object_field<'a>(value: &'a Value, key: &str) -> Option<&'a Value> {
    value.get(key).filter(|v| v.is_object() || v.is_array())
}

/// A JSON number from an f64, integral values as integers.
fn num(n: f64) -> Value {
    if n.is_finite() && n.fract() == 0.0 && n.abs() < 9.0e15 {
        Value::from(n as i64)
    } else {
        serde_json::Number::from_f64(n).map(Value::Number).unwrap_or(Value::Null)
    }
}

// ---------------------------------------------------------------------------
// Request building
// ---------------------------------------------------------------------------

/// `normalizeAspectRatio(requestBody)`: `16:9` / `9:16` from `aspectRatio` or `size`.
pub fn normalize_aspect_ratio(request_body: &Value) -> Option<&'static str> {
    match aliased_trimmed(Some(request_body), &["aspectRatio", "aspect_ratio"]).as_str() {
        "16:9" => return Some("16:9"),
        "9:16" => return Some("9:16"),
        _ => {}
    }
    match aliased_trimmed(Some(request_body), &["size"]).to_lowercase().as_str() {
        "1280x720" | "1920x1080" | "3840x2160" => Some("16:9"),
        "720x1280" | "1080x1920" | "2160x3840" => Some("9:16"),
        _ => None,
    }
}

/// `normalizeResolution(requestBody)`: `720p` / `1080p` / `4k` from `resolution` or `size`.
pub fn normalize_resolution(request_body: &Value) -> Option<&'static str> {
    match aliased_trimmed(Some(request_body), &["resolution"]).to_lowercase().as_str() {
        "720p" => return Some("720p"),
        "1080p" => return Some("1080p"),
        "4k" => return Some("4k"),
        _ => {}
    }
    match aliased_trimmed(Some(request_body), &["size"]).to_lowercase().as_str() {
        "1280x720" | "720x1280" => Some("720p"),
        "1920x1080" | "1080x1920" => Some("1080p"),
        "3840x2160" | "2160x3840" => Some("4k"),
        _ => None,
    }
}

/// `buildGeminiImageSource(value)`: a Veo image (`{bytesBase64Encoded, mimeType}` or
/// `{uri[, mimeType]}`) from a data URL / URI string or an inline/base64/URI object.
pub fn build_gemini_image_source(value: &Value) -> Option<Value> {
    if !truthy(Some(value)) {
        return None;
    }
    if let Value::String(s) = value {
        let trimmed = js_trim(s);
        if trimmed.is_empty() {
            return None;
        }
        if let Some((mime_type, base64)) = parse_data_url(trimmed) {
            return Some(json!({ "bytesBase64Encoded": base64, "mimeType": mime_type }));
        }
        return Some(json!({ "uri": trimmed }));
    }
    if !value.is_object() {
        return None;
    }

    if let Some(inline) = object_field(value, "inlineData") {
        if let Some(Value::String(data)) = inline.get("data") {
            let data = js_trim(data);
            if !data.is_empty() {
                let mime = normalize_mime_type(inline.get("mimeType"), detect_mime_type_from_base64(data).unwrap_or("image/png"));
                return Some(json!({ "bytesBase64Encoded": data, "mimeType": mime }));
            }
        }
    }

    if let Some(Value::String(raw)) = aliased(Some(value), &["bytesBase64Encoded", "data", "base64", "b64_json"]) {
        let data = js_trim(raw);
        if !data.is_empty() {
            if let Some((mime_type, base64)) = parse_data_url(data) {
                return Some(json!({ "bytesBase64Encoded": base64, "mimeType": mime_type }));
            }
            let mime = normalize_mime_type(
                aliased(Some(value), &["mimeType", "mime_type", "mediaType", "media_type"]),
                detect_mime_type_from_base64(data).unwrap_or("image/png"),
            );
            return Some(json!({ "bytesBase64Encoded": data, "mimeType": mime }));
        }
    }

    let file_data = object_field(value, "fileData");
    let mut uri = aliased_trimmed(Some(value), &["uri", "url", "image_url", "imageUrl"]);
    if uri.is_empty() {
        uri = aliased_trimmed(file_data, &["fileUri", "uri", "url"]);
    }
    if !uri.is_empty() {
        let file_mime = normalize_mime_type(file_data.and_then(|f| f.get("mimeType")), "image/png");
        let mime = normalize_mime_type(aliased(Some(value), &["mimeType", "mime_type"]), &file_mime);
        return Some(json!({ "uri": uri, "mimeType": mime }));
    }
    None
}

/// `buildGeminiVideoSource(value)`: a Veo source video (`{inlineData}` or `{uri[, mimeType]}`).
pub fn build_gemini_video_source(value: &Value) -> Option<Value> {
    if !truthy(Some(value)) {
        return None;
    }
    if let Value::String(s) = value {
        let trimmed = js_trim(s);
        if trimmed.is_empty() {
            return None;
        }
        if let Some((mime_type, base64)) = parse_data_url(trimmed) {
            return Some(json!({ "inlineData": { "mimeType": mime_type, "data": base64 } }));
        }
        return Some(json!({ "uri": trimmed }));
    }
    if !value.is_object() {
        return None;
    }

    if let Some(inline) = object_field(value, "inlineData") {
        if let Some(Value::String(data)) = inline.get("data") {
            let data = js_trim(data);
            if !data.is_empty() {
                let mime = normalize_mime_type(inline.get("mimeType"), "video/mp4");
                return Some(json!({ "inlineData": { "mimeType": mime, "data": data } }));
            }
        }
    }

    if let Some(Value::String(raw)) = aliased(Some(value), &["data", "base64", "b64_json"]) {
        let data = js_trim(raw);
        if !data.is_empty() {
            if let Some((mime_type, base64)) = parse_data_url(data) {
                return Some(json!({ "inlineData": { "mimeType": mime_type, "data": base64 } }));
            }
            let mime = normalize_mime_type(aliased(Some(value), &["mimeType", "mime_type", "mediaType", "media_type"]), "video/mp4");
            return Some(json!({ "inlineData": { "mimeType": mime, "data": data } }));
        }
    }

    let file_data = object_field(value, "fileData");
    let mut uri = aliased_trimmed(Some(value), &["uri", "url", "video_url", "videoUrl"]);
    if uri.is_empty() {
        uri = aliased_trimmed(file_data, &["fileUri", "uri", "url"]);
    }
    if !uri.is_empty() {
        let file_mime = normalize_mime_type(file_data.and_then(|f| f.get("mimeType")), "video/mp4");
        let mime = normalize_mime_type(aliased(Some(value), &["mimeType", "mime_type"]), &file_mime);
        return Some(json!({ "uri": uri, "mimeType": mime }));
    }
    None
}

/// `buildGeminiReferenceImages(value)`: up to three `{ image, referenceType }` entries.
pub fn build_gemini_reference_images(value: &Value) -> Option<Vec<Value>> {
    let list = value.as_array()?;
    let mut references = Vec::new();
    for entry in list.iter().take(3) {
        let source = if entry.is_object() {
            match entry.get("image") {
                Some(img) if !img.is_null() => img,
                _ => entry,
            }
        } else {
            entry
        };
        let Some(image) = build_gemini_image_source(source) else { continue };
        let reference_type = if entry.is_object() || entry.is_array() {
            let t = aliased_trimmed(Some(entry), &["referenceType", "reference_type"]);
            if t.is_empty() {
                "asset".to_string()
            } else {
                t
            }
        } else {
            "asset".to_string()
        };
        references.push(json!({ "image": image, "referenceType": reference_type }));
    }
    if references.is_empty() {
        None
    } else {
        Some(references)
    }
}

/// `buildGeminiVideoParameters(modelId, requestBody)`. Fails with a 400 when more than
/// one video is requested.
pub fn build_gemini_video_parameters(model_id: &str, request_body: &Value) -> anyhow::Result<Map<String, Value>> {
    let rb = Some(request_body);
    let mut parameters = Map::new();
    if let Some(ar) = normalize_aspect_ratio(request_body) {
        parameters.insert("aspectRatio".into(), ar.into());
    }
    if let Some(res) = normalize_resolution(request_body) {
        parameters.insert("resolution".into(), res.into());
    }
    let duration = normalize_positive_integer(aliased(rb, &["durationSeconds", "duration_seconds", "seconds", "duration"]))
        .or_else(|| resolve_video_default_duration_seconds(model_id));
    if let Some(d) = duration {
        parameters.insert("durationSeconds".into(), num(d));
    }
    if let Some(count) =
        normalize_positive_integer(aliased(rb, &["numberOfVideos", "number_of_videos", "sampleCount", "sample_count", "n"]))
    {
        if count != 1.0 {
            return Err(status_error(
                "Bad Request: Gemini Veo currently supports only one generated video per /v1/videos request.",
                400,
                None,
            ));
        }
        parameters.insert("numberOfVideos".into(), 1.into());
    }
    let person_generation = aliased_trimmed(rb, &["personGeneration", "person_generation"]);
    if !person_generation.is_empty() {
        parameters.insert("personGeneration".into(), person_generation.into());
    }
    let negative_prompt = aliased_trimmed(rb, &["negativePrompt", "negative_prompt"]);
    if !negative_prompt.is_empty() {
        parameters.insert("negativePrompt".into(), negative_prompt.into());
    }
    if let Some(Value::Bool(b)) = aliased(rb, &["enhancePrompt", "enhance_prompt"]) {
        parameters.insert("enhancePrompt".into(), (*b).into());
    }
    if let Some(Value::Number(n)) = aliased(rb, &["seed"]) {
        if let Some(f) = n.as_f64().filter(|f| f.is_finite()) {
            parameters.insert("seed".into(), num(f.floor()));
        }
    }
    Ok(parameters)
}

/// `buildGeminiVideoOperationUrl(baseUrl, operationName)`.
fn build_gemini_video_operation_url(base_url: &str, operation_name: &str) -> String {
    format!("{}/{}", normalize_base_url(Some(base_url)), js_trim(operation_name).trim_start_matches('/'))
}

/// `buildGeminiVideoModelUrl(baseUrl, modelId)`.
pub fn build_gemini_video_model_url(base_url: &str, model_id: &str) -> String {
    let stripped = model_id.strip_prefix("models/").unwrap_or(model_id);
    format!("{}/models/{}:predictLongRunning", normalize_base_url(Some(base_url)), encode_uri_component(stripped))
}

/// `createGeminiVideoRequestId()`: `gvid_` + 32 hex chars.
fn create_gemini_video_request_id() -> String {
    format!("gvid_{}", uuid::Uuid::new_v4().simple())
}

/// Instance + parameters body of a `predictLongRunning` call.
fn build_generation_body(model_id: &str, prompt: &str, image_url: Option<&str>, request_body: &Value) -> anyhow::Result<Value> {
    let rb = Some(request_body);
    let mut instance = Map::new();
    instance.insert("prompt".into(), prompt.into());

    let image_url_value = image_url.map(|s| Value::String(s.to_string()));
    let first_frame_input = match aliased(rb, &["image", "image_url", "imageUrl", "input_reference"]) {
        Some(v) if !v.is_null() => Some(v),
        _ => image_url_value.as_ref(),
    };
    if let Some(input) = first_frame_input.filter(|v| !v.is_null() && v.as_str() != Some("")) {
        let Some(frame) = build_gemini_image_source(input) else {
            return Err(status_error(
                "Bad Request: Gemini Veo image inputs must be data URLs, inline base64 objects, or URI values.",
                400,
                None,
            ));
        };
        instance.insert("image".into(), frame);
    }

    if let Some(input) = aliased(rb, &["lastFrame", "last_frame"]).filter(|v| !v.is_null() && v.as_str() != Some("")) {
        let Some(frame) = build_gemini_image_source(input) else {
            return Err(status_error(
                "Bad Request: Gemini Veo lastFrame inputs must be data URLs, inline base64 objects, or URI values.",
                400,
                None,
            ));
        };
        instance.insert("lastFrame".into(), frame);
    }

    if let Some(input) = aliased(rb, &["referenceImages", "reference_images"]).filter(|v| !v.is_null()) {
        let Some(refs) = build_gemini_reference_images(input) else {
            return Err(status_error(
                "Bad Request: Gemini Veo referenceImages must contain image objects or URI/data URL strings.",
                400,
                None,
            ));
        };
        instance.insert("referenceImages".into(), Value::Array(refs));
    }

    if let Some(input) = aliased(rb, &["video", "video_url", "videoUrl"]).filter(|v| !v.is_null() && v.as_str() != Some("")) {
        let Some(video) = build_gemini_video_source(input) else {
            return Err(status_error(
                "Bad Request: Gemini Veo video inputs must be data URLs, inline base64 objects, or URI values.",
                400,
                None,
            ));
        };
        instance.insert("video".into(), video);
    }

    let mut body = Map::new();
    body.insert("instances".into(), Value::Array(vec![Value::Object(instance)]));
    let parameters = build_gemini_video_parameters(model_id, request_body)?;
    if !parameters.is_empty() {
        body.insert("parameters".into(), Value::Object(parameters));
    }
    Ok(Value::Object(body))
}

// ---------------------------------------------------------------------------
// Operation inspection
// ---------------------------------------------------------------------------

/// `normalizeGeminiOperationError(error)`: `{ message, code, status }` or `None`.
pub fn normalize_gemini_operation_error(error: Option<&Value>) -> Option<Value> {
    let e = error.filter(|e| e.is_object() || e.is_array())?;
    let message = match e.get("message") {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        _ => "Gemini video operation failed.".to_string(),
    };
    let code = match e.get("code") {
        Some(v @ (Value::Number(_) | Value::String(_))) => v.clone(),
        _ => Value::Null,
    };
    let status = match e.get("status") {
        Some(v @ Value::String(_)) => v.clone(),
        _ => Value::Null,
    };
    Some(json!({ "message": message, "code": code, "status": status }))
}

fn array_or_empty(v: Option<&Value>) -> &[Value] {
    v.and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])
}

fn generated_video_entries(operation: &Value) -> &[Value] {
    let response = operation.get("response");
    let pick = array_or_empty;
    let direct = pick(response.and_then(|r| r.get("generatedVideos")));
    if !direct.is_empty() {
        return direct;
    }
    let samples = pick(response.and_then(|r| r.get("generateVideoResponse")).and_then(|r| r.get("generatedSamples")));
    if !samples.is_empty() {
        return samples;
    }
    pick(response.and_then(|r| r.get("generate_video_response")).and_then(|r| r.get("generated_samples")))
}

fn entry_video(entry: &Value) -> Option<&Value> {
    match entry.get("video") {
        Some(v) if !v.is_null() => Some(v),
        _ => Some(entry),
    }
}

/// `extractGeminiGeneratedVideoUri(operation)`: the first generated video's URI.
pub fn extract_gemini_generated_video_uri(operation: &Value) -> Option<String> {
    generated_video_entries(operation).iter().find_map(|entry| {
        let uri = aliased_trimmed(entry_video(entry), &["downloadUri", "download_uri", "uri", "fileUri", "file_uri", "url"]);
        (!uri.is_empty()).then_some(uri)
    })
}

/// `extractGeminiGeneratedVideoMimeType(operation)`.
pub fn extract_gemini_generated_video_mime_type(operation: &Value) -> Option<String> {
    generated_video_entries(operation).iter().find_map(|entry| {
        let mime = aliased_trimmed(entry_video(entry), &["mimeType", "mime_type"]);
        (!mime.is_empty()).then_some(mime)
    })
}

/// `inferGeminiVideoStatus(operation)`: `queued` / `processing` / `completed` / `failed`.
pub fn infer_gemini_video_status(operation: &Value) -> &'static str {
    if operation.get("done") == Some(&Value::Bool(true)) {
        return if truthy(operation.get("error")) { "failed" } else { "completed" };
    }
    match aliased_trimmed(operation.get("metadata"), &["state", "status"]).to_lowercase().as_str() {
        "pending" | "queued" => "queued",
        _ => "processing",
    }
}

/// `buildGeminiVideoStatusResponse(...)` with an explicit clock.
fn build_status_response_at(request_id: &str, operation: &Value, provider: &VideoRequestCacheProvider, now: i64) -> Value {
    let created_at = {
        let c = aliased_trimmed(operation.get("metadata"), &["createTime", "create_time"]);
        if c.is_empty() {
            iso_from_ms(now)
        } else {
            c
        }
    };
    let created_ms = date_parse(&created_at).unwrap_or(now);
    let created_unix = created_ms.div_euclid(1000);
    let content_uri = extract_gemini_generated_video_uri(operation);
    let model = provider.model_id.as_deref().filter(|m| !m.is_empty()).map(Value::from).unwrap_or(Value::Null);
    json!({
        "id": request_id,
        "request_id": request_id,
        "object": "video",
        "created": created_unix,
        "created_at": created_at,
        "model": model,
        "status": infer_gemini_video_status(operation),
        "provider": "gemini",
        "content_url": content_uri.map(|_| format!("/v1/videos/{}/content", encode_uri_component(request_id))),
        "operation": {
            "name": normalize_operation_name(operation.get("name")),
            "done": truthy(operation.get("done")),
            "metadata": operation.get("metadata").cloned().unwrap_or(Value::Null),
        },
        "error": normalize_gemini_operation_error(operation.get("error")),
    })
}

/// `buildGeminiVideoStatusPayload(requestId, provider, operation)`: the OpenAI-style
/// video object for a Gemini operation.
pub fn build_gemini_video_status_payload(request_id: &str, provider: &VideoRequestCacheProvider, operation: &Value) -> Value {
    build_status_response_at(request_id, operation, provider, now_ms())
}

/// `buildGeminiVideoCacheUpdate(provider, operation)`: the cache entry with the newly
/// available content URI, or `None` when there is none or it is unchanged.
pub fn build_gemini_video_cache_update(provider: &VideoRequestCacheProvider, operation: &Value) -> Option<VideoRequestCacheProvider> {
    let content_uri = extract_gemini_generated_video_uri(operation)?;
    if provider.content_uri.as_deref() == Some(content_uri.as_str()) {
        return None;
    }
    Some(VideoRequestCacheProvider { content_uri: Some(content_uri), ..provider.clone() })
}

/// `isGeminiVideoRequestId(requestId)`: ids minted by this module start with `gvid_`.
pub fn is_gemini_video_request_id(request_id: &str) -> bool {
    js_trim(request_id).to_lowercase().starts_with("gvid_")
}

// ---------------------------------------------------------------------------
// Guarded upstream HTTP
// ---------------------------------------------------------------------------

fn same_origin(a: &Url, b: &Url) -> bool {
    a.scheme() == b.scheme() && a.host_str() == b.host_str() && a.port_or_known_default() == b.port_or_known_default()
}

/// May a request go to `url` for a provider whose API base is `base`?
fn is_allowed_upstream_url(url: &Url, base: &Url) -> bool {
    if !url.username().is_empty() || url.password().is_some() {
        return false;
    }
    if same_origin(url, base) {
        return true;
    }
    url.scheme() == "https" && hostname_matches(url.host_str(), GOOGLE_MEDIA_HOSTS)
}

fn sends_api_key(url: &Url, base: &Url) -> bool {
    same_origin(url, base) || (url.scheme() == "https" && hostname_matches(url.host_str(), GOOGLE_API_KEY_HOSTS))
}

fn parse_base(base_url: &str) -> anyhow::Result<Url> {
    Url::parse(&normalize_base_url(Some(base_url)))
        .map_err(|_| status_error("Invalid Gemini provider base URL.", 500, None))
}

/// Send a request, following redirects only to allowed hosts. Bounds the time to
/// response headers by `timeout_ms` (per hop; `0` = none), like `fetchWithTimeout`.
async fn guarded_send(
    method: reqwest::Method,
    url: Url,
    body: Option<Bytes>,
    base: &Url,
    api_key: &str,
    timeout_ms: u64,
) -> anyhow::Result<reqwest::Response> {
    let mut method = method;
    let mut body = body;
    let mut current = url;
    for _ in 0..=MAX_REDIRECTS {
        if !is_allowed_upstream_url(&current, base) {
            return Err(status_error("Gemini video upstream URL is not on an allowed host.", 502, None));
        }
        let mut req = http_client_no_redirect().request(method.clone(), current.clone());
        if sends_api_key(&current, base) {
            req = req.header("x-goog-api-key", api_key);
        }
        if let Some(b) = &body {
            req = req.header("Content-Type", "application/json").body(b.clone());
        }
        let fut = req.send();
        let res = if timeout_ms > 0 {
            match tokio::time::timeout(Duration::from_millis(timeout_ms), fut).await {
                Ok(r) => r,
                Err(_) => anyhow::bail!("Request timed out after {timeout_ms}ms"),
            }
        } else {
            fut.await
        };
        let res = res.map_err(|e| anyhow::anyhow!(describe_reqwest_error(e)))?;
        let status = res.status().as_u16();
        if matches!(status, 301 | 302 | 303 | 307 | 308) {
            if let Some(location) = res.headers().get(reqwest::header::LOCATION).and_then(|v| v.to_str().ok()) {
                let next = current
                    .join(location)
                    .map_err(|_| status_error("Gemini video upstream returned an invalid redirect.", 502, None))?;
                // fetch semantics: 303 (and 301/302 for POST) switch to a body-less GET.
                if status == 303 || ((status == 301 || status == 302) && method == reqwest::Method::POST) {
                    method = reqwest::Method::GET;
                    body = None;
                }
                current = next;
                continue;
            }
        }
        return Ok(res);
    }
    Err(status_error("Gemini video upstream redirected too many times.", 502, None))
}

/// `parseGeminiJsonResponse(response, errorPrefix, providerId)`.
async fn parse_gemini_json_response(
    res: reqwest::Response,
    error_prefix: &str,
    provider_id: Option<&str>,
    api_key: &str,
    idle_ms: u64,
) -> anyhow::Result<Value> {
    let status = res.status();
    let raw_text = if status.is_success() {
        match read_body_limited(res, *MAX_RESPONSE_BYTES, idle_ms).await {
            Ok(b) => String::from_utf8_lossy(&b).into_owned(),
            Err(_) => String::new(),
        }
    } else {
        read_error_text(res, idle_ms).await
    };
    let parsed: Option<Value> = if raw_text.trim().is_empty() { None } else { serde_json::from_str(&raw_text).ok() };

    if !status.is_success() {
        let message = match parsed.as_ref().and_then(|p| p.get("error")).and_then(|e| e.get("message")) {
            Some(Value::String(m)) => m.clone(),
            _ => {
                if !raw_text.is_empty() {
                    raw_text.clone()
                } else if !status_text(status).is_empty() {
                    status_text(status).to_string()
                } else {
                    error_prefix.to_string()
                }
            }
        };
        let message = redact_secret(&message, api_key);
        return Err(status_error(format!("{error_prefix}: {message}"), status.as_u16(), provider_id));
    }
    match parsed {
        Some(p) if truthy(Some(&p)) => Ok(p),
        _ => Err(status_error(format!("{error_prefix}: empty or non-JSON response body"), 502, provider_id)),
    }
}

// ---------------------------------------------------------------------------
// Public operations
// ---------------------------------------------------------------------------

/// `requestGeminiVideoGeneration(params)`: start a Veo job and return the client-facing
/// video object, a new `gvid_` request id and the cache entry to store under it.
pub async fn request_gemini_video_generation(params: GeminiVideoGenerationParams<'_>) -> anyhow::Result<GeminiVideoGeneration> {
    let GeminiVideoGenerationParams { provider, model_id, prompt, image_url, request_body, upstream_timeout_ms } = params;
    if provider.kind != ProviderKind::Gemini {
        return Err(status_error("Gemini video generation requires a Gemini provider.", 500, None));
    }
    let body = build_generation_body(model_id, prompt, image_url, request_body)?;
    let provider_id = Some(provider.provider_id.as_str());

    let base = parse_base(&provider.base_url)?;
    let url = Url::parse(&build_gemini_video_model_url(&provider.base_url, model_id))
        .map_err(|_| status_error("Invalid Gemini provider base URL.", 500, None))?;
    let payload = Bytes::from(serde_json::to_vec(&body)?);
    let res = guarded_send(reqwest::Method::POST, url, Some(payload), &base, &provider.api_key, upstream_timeout_ms).await?;
    let operation =
        parse_gemini_json_response(res, "Video generation upstream error", provider_id, &provider.api_key, upstream_timeout_ms).await?;

    let operation_name = normalize_operation_name(operation.get("name"));
    if operation_name.is_empty() {
        return Err(status_error("Video generation upstream response missing operation name.", 502, provider_id));
    }
    if !is_safe_operation_name(&operation_name) {
        return Err(status_error("Video generation upstream response returned an invalid operation name.", 502, provider_id));
    }

    let request_id = create_gemini_video_request_id();
    let cache_provider = VideoRequestCacheProvider {
        api_key: provider.api_key.clone(),
        base_url: normalize_base_url(Some(&provider.base_url)),
        kind: Some(ProviderKind::Gemini),
        operation_name: Some(operation_name),
        model_id: Some(model_id.to_string()),
        ttl_ms: Some(*GEMINI_VIDEO_CACHE_TTL_MS),
        ..Default::default()
    };
    Ok(GeminiVideoGeneration {
        response_json: build_status_response_at(&request_id, &operation, &cache_provider, now_ms()),
        request_id,
        provider: cache_provider,
    })
}

/// `getGeminiVideoOperation(provider, upstreamTimeoutMs)`: poll the cached operation.
pub async fn get_gemini_video_operation(provider: &VideoRequestCacheProvider, upstream_timeout_ms: u64) -> anyhow::Result<Value> {
    let operation_name = normalize_operation_name(provider.operation_name.as_ref().map(|s| Value::String(s.clone())).as_ref());
    if operation_name.is_empty() || !is_safe_operation_name(&operation_name) {
        return Err(status_error("No Gemini operation is associated with this video request.", 404, None));
    }
    let base = parse_base(&provider.base_url)?;
    let url = Url::parse(&build_gemini_video_operation_url(&provider.base_url, &operation_name))
        .map_err(|_| status_error("Invalid Gemini provider base URL.", 500, None))?;
    let res = guarded_send(reqwest::Method::GET, url, None, &base, &provider.api_key, upstream_timeout_ms).await?;
    parse_gemini_json_response(res, "Video status upstream error", None, &provider.api_key, upstream_timeout_ms).await
}

/// `downloadGeminiVideoContent({ provider, upstreamTimeoutMs })`: resolve the content
/// URI (polling the operation when the cache has none) and open the download. The
/// returned response is successful; its body is unread.
pub async fn download_gemini_video_content(provider: &VideoRequestCacheProvider, upstream_timeout_ms: u64) -> anyhow::Result<GeminiVideoContent> {
    let mut operation: Option<Value> = None;
    let mut content_uri = provider.content_uri.as_deref().map(js_trim).unwrap_or("").to_string();
    let mut mime_type: Option<String> = None;

    if content_uri.is_empty() {
        let op = get_gemini_video_operation(provider, upstream_timeout_ms).await?;
        if !truthy(op.get("done")) {
            return Err(status_error("Video content is not ready yet.", 409, None));
        }
        if truthy(op.get("error")) {
            let message = normalize_gemini_operation_error(op.get("error"))
                .and_then(|e| e.get("message").and_then(Value::as_str).map(str::to_string))
                .filter(|m| !m.is_empty())
                .unwrap_or_else(|| "Video generation failed.".to_string());
            return Err(status_error(message, 502, None));
        }
        content_uri = extract_gemini_generated_video_uri(&op).unwrap_or_default();
        mime_type = extract_gemini_generated_video_mime_type(&op);
        operation = Some(op);
    }

    if content_uri.is_empty() {
        return Err(status_error("Video content is unavailable for this Gemini operation.", 404, None));
    }

    let base = parse_base(&provider.base_url)?;
    let lowered = content_uri.to_ascii_lowercase();
    let absolute = lowered.starts_with("http://") || lowered.starts_with("https://");
    let url = if absolute {
        Url::parse(&content_uri)
    } else {
        Url::parse(&format!("{}/", normalize_base_url(Some(&provider.base_url)))).and_then(|b| b.join(content_uri.trim_start_matches('/')))
    }
    .map_err(|_| status_error("Video content URI is invalid.", 502, None))?;
    if !absolute {
        // `new URL(rel, base).toString()`; absolute URIs keep their text, like the TS.
        content_uri = url.to_string();
    }

    let upstream_res = guarded_send(reqwest::Method::GET, url, None, &base, &provider.api_key, upstream_timeout_ms).await?;
    if !upstream_res.status().is_success() {
        let status = upstream_res.status();
        let mut text = read_error_text(upstream_res, upstream_timeout_ms).await;
        if text.is_empty() {
            text = status_text(status).to_string();
        }
        let text = redact_secret(&text, &provider.api_key);
        return Err(status_error(format!("Video content upstream error: {text}"), status.as_u16(), None));
    }

    Ok(GeminiVideoContent { upstream_res, operation, content_uri, mime_type })
}

// ---------------------------------------------------------------------------
// Forwarding media to the client
// ---------------------------------------------------------------------------

/// A `Content-Encoding` the HTTP client did not decode (reqwest decodes gzip / br /
/// deflate and then drops both `Content-Encoding` and `Content-Length`), so the body is
/// still encoded.
fn undecoded_content_encoding(res: &reqwest::Response) -> Option<String> {
    let v = res.headers().get(reqwest::header::CONTENT_ENCODING)?.to_str().ok()?.trim();
    (!v.is_empty() && !v.eq_ignore_ascii_case("identity")).then(|| v.to_string())
}

/// The upstream `Content-Length` of the body as we receive it.
fn passthrough_content_length(res: &reqwest::Response) -> Option<u64> {
    res.headers().get(reqwest::header::CONTENT_LENGTH)?.to_str().ok()?.trim().parse().ok()
}

/// How a forwarded body ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForwardOutcome {
    /// Every byte reached the response, which is now complete.
    Complete,
    /// The client went away; the upstream read was stopped.
    ClientClosed,
    /// The upstream body failed after bytes were sent; the response was ended.
    UpstreamFailed,
}

/// Forward an upstream body to `response` without holding it all in memory. Bodies of
/// known length are streamed with that `Content-Length` (small ones are sent in one
/// `end()`); bodies of unknown length are buffered up to 1 MiB so small ones keep a
/// `Content-Length`, and streamed past that. Headers already set on `response` are
/// kept. Fails (nothing sent) when the upstream body breaks before streaming started.
pub async fn forward_media_body(mut upstream: reqwest::Response, response: &Response, idle_ms: u64) -> anyhow::Result<ForwardOutcome> {
    let declared = passthrough_content_length(&upstream);
    if let Some(encoding) = undecoded_content_encoding(&upstream) {
        // The bytes are forwarded as received, so the client must be told how to decode them.
        response.set_header("Content-Encoding", &encoding);
    }
    if declared.map(|len| len as usize <= FORWARD_BUFFER_BYTES).unwrap_or(false) {
        let body = read_body_limited(upstream, FORWARD_BUFFER_BYTES, idle_ms).await.map_err(|e| anyhow::anyhow!(e.to_string()))?;
        response.end(Some(body));
        return Ok(ForwardOutcome::Complete);
    }

    let mut streaming = false;
    let mut buf = BytesMut::new();
    if let Some(len) = declared {
        response.set_header("Content-Length", &len.to_string());
        streaming = true;
    }
    loop {
        let chunk = match next_chunk(&mut upstream, idle_ms).await {
            Ok(Some(c)) => c,
            Ok(None) => break,
            Err(e) => {
                if !streaming {
                    return Err(anyhow::anyhow!(e.to_string()));
                }
                tracing::warn!("[MediaForward] Upstream body failed mid-stream: {e}");
                response.end(None);
                return Ok(ForwardOutcome::UpstreamFailed);
            }
        };
        if !streaming {
            if buf.len() + chunk.len() <= FORWARD_BUFFER_BYTES {
                buf.extend_from_slice(&chunk);
                continue;
            }
            streaming = true;
            let head = std::mem::take(&mut buf).freeze();
            if !head.is_empty() && !response.write(head).await {
                return Ok(ForwardOutcome::ClientClosed);
            }
        }
        if !response.write(chunk).await {
            return Ok(ForwardOutcome::ClientClosed);
        }
    }
    if streaming {
        response.end(None);
    } else {
        response.end(Some(buf.freeze()));
    }
    Ok(ForwardOutcome::Complete)
}

/// The TS route's Gemini branch of `GET /v1/videos/:id/content`: sets `Content-Type`
/// (upstream, else the operation's MIME type, else `video/mp4`), `Content-Length` and
/// `Cache-Control` from the download and streams the video to the client.
pub async fn pipe_gemini_video_content_to_response(
    content: GeminiVideoContent,
    response: &Response,
    upstream_timeout_ms: u64,
) -> anyhow::Result<ForwardOutcome> {
    let res = content.upstream_res;
    let header = |name: reqwest::header::HeaderName| {
        res.headers().get(name).and_then(|v| v.to_str().ok()).filter(|s| !s.is_empty()).map(str::to_string)
    };
    let content_type = header(reqwest::header::CONTENT_TYPE)
        .or(content.mime_type)
        .unwrap_or_else(|| "video/mp4".to_string());
    response.set_header("Content-Type", &content_type);
    if let Some(cc) = header(reqwest::header::CACHE_CONTROL) {
        response.set_header("Cache-Control", &cc);
    }
    forward_media_body(res, response, upstream_timeout_ms).await
}

#[cfg(test)]
pub(crate) mod test_mock;
#[cfg(test)]
pub(crate) mod tests;
/// Fixture helpers shared with the `openai_audio` tests.
#[cfg(test)]
pub(crate) mod tests_support {
    pub(crate) use super::tests::{scenarios_of, unsubst};
}
