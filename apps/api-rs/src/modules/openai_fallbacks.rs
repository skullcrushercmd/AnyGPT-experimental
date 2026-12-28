//! Port of `apps/api/modules/openaiFallbacks.ts`.
//!
//! Image / video generation against OpenAI-compatible providers (OpenAI, xAI), Gemini
//! (through the message handler for images, Veo long-running operations for video),
//! with multi-key failover, plus the chat/responses fallbacks that answer a chat or
//! responses request for an image or video model with a generation.
//!
//! Each TS `params` object is a `<FnName>Params` struct; errors are `anyhow` errors
//! wrapping [`DetailedError`] with the TS fields (`statusCode`, `providerId`, ...).
//!
//! Fixes vs. the TS:
//! - Upstream bodies are read with a size cap (`PROVIDER_MAX_RESPONSE_BYTES`) and an
//!   idle timeout; error bodies are capped at 64 KiB and the provider key is redacted
//!   from upstream error text copied into error messages (the TS read every body
//!   unbounded and could echo a key back to the client).
//! - Multipart boundaries are built from a CSPRNG UUID instead of `Date.now()` +
//!   `Math.random()`, so user-controlled field values (prompt, size, ...) cannot
//!   guess the boundary and smuggle extra parts (e.g. a different `model`) upstream.
//!   The MIME type of a client data URL (`[^;]+` also matches CR / LF) is stripped of
//!   control characters and quotes before it goes into a part's `Content-Type`, so it
//!   cannot add part headers.
//! - Video fallback billing uses the duration the provider reports for the produced
//!   video (`seconds` on the OpenAI video object) when it is a positive number, and
//!   only falls back to the requested / model-default duration like the TS when the
//!   provider reports none.
//! - When the request has no API key (cannot happen behind the auth middleware) usage
//!   is not recorded instead of calling `updateUserTokenUsage(undefined)`; a failing
//!   usage update is logged instead of escaping after the response was sent.
//! - A streamed fallback stops writing when the client has gone away.

pub(crate) mod upstream;

use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use futures::future::BoxFuture;
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{json, Map, Value};

use crate::local_models::is_local_model;
use crate::modules::error_classification::{is_insufficient_credits_error, is_rate_limit_or_quota_error, js_trim, DetailedError};
use crate::modules::gemini_video::{request_gemini_video_generation, GeminiVideoGenerationParams};
use crate::modules::generated_image_store::format_generated_image_markdown;
use crate::modules::http::http_client;
use crate::modules::media_parsing::{detect_mime_type_from_base64, lenient_base64_decode};
use crate::modules::openai_provider_selection::{
    enforce_model_capabilities, inspect_video_gen_provider_availability, list_image_gen_providers, ImageGenerationProviderSelection,
    ProviderKind, VideoGenerationProviderAvailability, VideoGenerationProviderKind, VideoGenerationProviderSelection,
};
use crate::modules::openai_responses_format::{
    build_responses_completed_event, build_responses_content_part_added_event, build_responses_content_part_done_event,
    build_responses_created_event, build_responses_output_item_added_event, build_responses_output_item_done_event,
    build_responses_output_text_delta_event, build_responses_output_text_done_event, build_responses_response_object,
    create_responses_item_id, create_responses_message_item, MessageItemOptions, OutputItemsOptions, ResponseObjectParams,
};
use crate::modules::openai_route_utils::resolve_sora_video_model_id;
use crate::modules::token_estimation::js_len;
use crate::modules::user_data::{update_user_token_usage, SpecialPricingMetric, TokenUsageOptions};
use crate::modules::video_pricing::{resolve_video_default_duration_seconds, resolve_video_pricing_unit_rate_override};
use crate::modules::video_request_cache::{build_video_request_cache_provider, resolve_video_request_cache_ttl_ms};
use crate::providers::gemini::upstream::encode_uri_component;
use crate::providers::interfaces::{IMessage, MessageModel};
use crate::support::compat::{Request, Response};
use crate::support::js::{js_number_str, js_number_to_string, js_string, now_iso, now_ms, truthy};

pub use crate::modules::video_request_cache::{VideoRequestCacheProvider, VideoRetryProvider, VideoRetryState};

use upstream::status_error;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// `FallbackSource`: which route fell back to a generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackSource {
    Chat,
    Responses,
}

impl FallbackSource {
    pub fn as_str(&self) -> &'static str {
        match self {
            FallbackSource::Chat => "chat",
            FallbackSource::Responses => "responses",
        }
    }
}

/// `ImageGenerationResult`.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageGenerationResult {
    pub response_json: Value,
    pub image_ref: Option<String>,
}

/// `VideoGenerationResult`.
#[derive(Debug, Clone)]
pub struct VideoGenerationResult {
    pub response_json: Value,
    pub request_id: String,
    pub provider: VideoRequestCacheProvider,
}

/// The TS `setVideoRequestCache: (requestId, provider) => Promise<void>` callback.
pub type VideoRequestCacheSetter = Arc<dyn Fn(String, VideoRequestCacheProvider) -> BoxFuture<'static, ()> + Send + Sync>;

/// Parameters of [`request_image_generation`].
#[derive(Debug, Clone, Default)]
pub struct RequestImageGenerationParams {
    pub model_id: String,
    pub prompt: String,
    pub request_body: Value,
    pub upstream_timeout_ms: u64,
    pub user_api_key: Option<String>,
    pub request_id: Option<String>,
}

/// Parameters of [`request_image_edit`].
#[derive(Debug, Clone, Default)]
pub struct RequestImageEditParams {
    pub model_id: String,
    pub content_type: String,
    pub body: Bytes,
    pub upstream_timeout_ms: u64,
}

/// Parameters of [`request_image_edit_from_reference`].
#[derive(Debug, Clone, Default)]
pub struct RequestImageEditFromReferenceParams {
    pub model_id: String,
    pub prompt: String,
    pub image_url: String,
    pub request_body: Value,
    pub upstream_timeout_ms: u64,
}

/// Parameters of [`request_video_generation`].
#[derive(Debug, Clone, Default)]
pub struct RequestVideoGenerationParams {
    pub model_id: String,
    pub prompt: String,
    pub image_url: Option<String>,
    pub request_body: Value,
    pub upstream_timeout_ms: u64,
    pub exclude_providers: Option<Vec<VideoRetryProvider>>,
}

/// Parameters of [`request_video_generation_multipart`].
#[derive(Debug, Clone, Default)]
pub struct RequestVideoGenerationMultipartParams {
    pub model_id: String,
    pub content_type: String,
    pub body: Bytes,
    pub upstream_timeout_ms: u64,
}

/// Parameters of [`handle_image_gen_fallback_from_chat_or_responses`].
#[derive(Clone)]
pub struct HandleImageGenFallbackFromChatOrResponsesParams {
    pub model_id: String,
    pub prompt: String,
    pub image_url: Option<String>,
    pub request_body: Value,
    pub request: Request,
    pub response: Response,
    pub source: FallbackSource,
    pub upstream_timeout_ms: u64,
}

/// Parameters of [`handle_video_gen_fallback_from_chat_or_responses`].
#[derive(Clone)]
pub struct HandleVideoGenFallbackFromChatOrResponsesParams {
    pub model_id: String,
    pub prompt: String,
    pub image_url: Option<String>,
    pub request_body: Value,
    pub request: Request,
    pub response: Response,
    pub source: FallbackSource,
    pub upstream_timeout_ms: u64,
    pub set_video_request_cache: VideoRequestCacheSetter,
}

// ---------------------------------------------------------------------------
// Constants / env
// ---------------------------------------------------------------------------

static SORA_VIDEO_REMIX_MARKER_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)<!--\s*sora2video:([a-z0-9_-]+)\s*-->").unwrap());

const DEFAULT_VIDEO_ASYNC_RETRY_MAX_ATTEMPTS: f64 = 3.0;
const DEFAULT_VIDEO_RETRY_REQUEST_MAX_BYTES: f64 = 64.0 * 1024.0;

/// `Number(process.env.X ?? default)`.
fn env_number_raw(name: &str, default: f64) -> f64 {
    match std::env::var(name) {
        Ok(v) => js_number_str(&v),
        Err(_) => default,
    }
}

/// `resolveVideoRequestCacheTtlMs(process.env.VIDEO_REQUEST_CACHE_TTL_MS)`.
pub(crate) fn video_cache_ttl_ms() -> u64 {
    let configured = std::env::var("VIDEO_REQUEST_CACHE_TTL_MS").ok().map(Value::String);
    resolve_video_request_cache_ttl_ms(configured.as_ref())
}

fn resolve_video_async_retry_max_attempts() -> u64 {
    let parsed = env_number_raw("VIDEO_ASYNC_RETRY_MAX_ATTEMPTS", DEFAULT_VIDEO_ASYNC_RETRY_MAX_ATTEMPTS);
    if parsed.is_finite() && parsed > 0.0 {
        parsed.floor().max(1.0) as u64
    } else {
        DEFAULT_VIDEO_ASYNC_RETRY_MAX_ATTEMPTS as u64
    }
}

fn resolve_video_retry_request_max_bytes() -> usize {
    let parsed = env_number_raw("VIDEO_RETRY_REQUEST_MAX_BYTES", DEFAULT_VIDEO_RETRY_REQUEST_MAX_BYTES);
    if parsed.is_finite() && parsed > 0.0 {
        parsed.floor().max(1024.0).min(usize::MAX as f64) as usize
    } else {
        DEFAULT_VIDEO_RETRY_REQUEST_MAX_BYTES as usize
    }
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn bad_request(message: &str) -> anyhow::Error {
    anyhow::Error::new(DetailedError::new(message).with("statusCode", 400))
}

fn str_field<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

fn trimmed_nonempty(v: Option<&Value>) -> Option<String> {
    let s = js_trim(v?.as_str()?);
    (!s.is_empty()).then(|| s.to_string())
}

fn now_seconds() -> i64 {
    now_ms().div_euclid(1000)
}

/// `Math.random().toString(36).substring(2, 2 + len)` (lower-case base36).
pub(crate) fn random_base36(len: usize) -> String {
    use rand::Rng;
    const ALPHABET: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut rng = rand::thread_rng();
    (0..len).map(|_| ALPHABET[rng.gen_range(0..ALPHABET.len())] as char).collect()
}

fn random_boundary(prefix: &str) -> String {
    format!("----{prefix}{:x}{}", now_ms(), uuid::Uuid::new_v4().simple())
}

/// `String(Math.floor(n))`.
fn floor_string(n: f64) -> String {
    js_number_to_string(n.floor())
}

/// `parseDataUrl(value)`: `/^data:([^;]+);base64,(.+)$/` (the payload may not contain a
/// line terminator, like JS `.`). Returns `(mimeType, base64)`.
pub(crate) fn parse_data_url(value: &str) -> Option<(String, String)> {
    let rest = value.strip_prefix("data:")?;
    let semi = rest.find(';')?;
    if semi == 0 {
        return None;
    }
    let mime = &rest[..semi];
    let payload = rest[semi + 1..].strip_prefix("base64,")?;
    if payload.is_empty() || payload.chars().any(|c| matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}')) {
        return None;
    }
    Some((mime.to_string(), payload.to_string()))
}

/// Remove JS `\s` whitespace.
fn strip_whitespace(s: &str) -> String {
    s.chars().filter(|c| !(c.is_whitespace() || *c == '\u{feff}')).collect()
}

fn falsy(v: Option<&Value>) -> bool {
    !truthy(v)
}

// ---------------------------------------------------------------------------
// Video cache entries / retry state
// ---------------------------------------------------------------------------

fn build_openai_video_cache_provider(
    provider: &VideoGenerationProviderSelection,
    kind: ProviderKind,
    payload: Option<&Value>,
) -> VideoRequestCacheProvider {
    build_video_request_cache_provider(
        &VideoRequestCacheProvider {
            api_key: provider.api_key.clone(),
            base_url: provider.base_url.clone(),
            kind: Some(kind),
            ..Default::default()
        },
        payload,
        Some(video_cache_ttl_ms()),
    )
}

fn clone_video_retry_request_body(request_body: &Value) -> Option<Value> {
    if request_body.is_null() {
        return Some(json!({}));
    }
    let serialized = serde_json::to_string(request_body).ok()?;
    if serialized.len() > resolve_video_retry_request_max_bytes() {
        return None;
    }
    let mut cloned = request_body.clone();
    if let Some(obj) = cloned.as_object_mut() {
        obj.remove("stream");
    }
    Some(cloned)
}

fn build_stored_video_retry_state(
    model_id: &str,
    prompt: &str,
    image_url: Option<&str>,
    request_body: &Value,
    provider: VideoRetryProvider,
) -> Option<VideoRetryState> {
    let cloned_request_body = clone_video_retry_request_body(request_body)?;
    Some(VideoRetryState {
        model_id: model_id.to_string(),
        prompt: prompt.to_string(),
        image_url: image_url.filter(|s| !s.is_empty()).map(|s| Some(s.to_string())),
        request_body: Some(cloned_request_body),
        attempt_count: Some(1),
        max_attempts: Some(resolve_video_async_retry_max_attempts()),
        attempted_providers: Some(vec![provider]),
    })
}

// ---------------------------------------------------------------------------
// Response parsing / classification
// ---------------------------------------------------------------------------

/// `extractImageReferenceFromGenerationResponse(responseJson)`: the first image as a URL
/// or a `data:` URL.
pub fn extract_image_reference_from_generation_response(response_json: &Value) -> Option<String> {
    let first = response_json.get("data").and_then(Value::as_array).and_then(|a| a.first())?;
    if let Some(url) = str_field(first, "url") {
        if !js_trim(url).is_empty() {
            return Some(url.to_string());
        }
    }
    if let Some(b64) = str_field(first, "b64_json") {
        if !js_trim(b64).is_empty() {
            let mime = trimmed_nonempty(first.get("mime_type")).unwrap_or_else(|| "image/png".into());
            return Some(format!("data:{mime};base64,{b64}"));
        }
    }
    None
}

fn should_retry_image_generation_without_response_format(error_text: &str) -> bool {
    let n = error_text.to_lowercase();
    n.contains("unknown parameter: 'response_format'")
        || n.contains("\"param\": \"response_format\"")
        || n.contains("\"param\":\"response_format\"")
        || n.contains("unsupported parameter: response_format")
}

fn image_event_result(event: &Value) -> Value {
    let mut item = Map::new();
    item.insert("b64_json".into(), event["b64_json"].clone());
    item.insert("mime_type".into(), json!(str_field(event, "mime_type").unwrap_or("image/png")));
    let mut m = Map::new();
    m.insert("created".into(), json!(now_seconds()));
    m.insert("data".into(), json!([Value::Object(item)]));
    if let Some(u) = event.get("usage") {
        m.insert("usage".into(), u.clone());
    }
    Value::Object(m)
}

/// `parseImageEditSseResponse(raw)`: the last image of an image-edit event stream.
pub(crate) fn parse_image_edit_sse_response(raw: &str) -> Option<Value> {
    if js_trim(raw).is_empty() {
        return None;
    }
    let mut payloads: Vec<Value> = Vec::new();
    for line in raw.split('\n') {
        let line = line.strip_suffix('\r').unwrap_or(line);
        let trimmed = js_trim(line);
        let Some(rest) = trimmed.strip_prefix("data:") else { continue };
        let payload = js_trim(rest);
        if payload.is_empty() || payload == "[DONE]" {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(payload) {
            payloads.push(v);
        }
    }
    // The `image_edit.completed` branch and the generic `b64_json` branch of the TS
    // build the same object, so the last event with a string `b64_json` wins.
    payloads.iter().rev().filter(|e| e.is_object()).find(|e| e.get("b64_json").is_some_and(Value::is_string)).map(image_event_result)
}

fn should_try_next_image_generation_provider(err: &anyhow::Error) -> bool {
    let status = upstream::error_status_number(err);
    let message = err.to_string();
    let n = message.to_lowercase();
    if [402.0, 408.0, 409.0, 425.0, 429.0].contains(&status) || (500.0..=599.0).contains(&status) {
        return true;
    }
    let mv = Value::String(message);
    if is_rate_limit_or_quota_error(&mv) || is_insufficient_credits_error(&mv) {
        return true;
    }
    n.contains("billing_hard_limit_reached")
        || n.contains("billing hard limit")
        || n.contains("billing_limit_user_error")
        || n.contains("you exceeded your current quota")
        || n.contains("insufficient_quota")
}

fn should_try_next_video_generation_provider(err: &anyhow::Error) -> bool {
    let status = upstream::error_status_number(err);
    let message = err.to_string();
    let n = message.to_lowercase();
    if [401.0, 402.0, 403.0, 408.0, 409.0, 425.0, 429.0].contains(&status) {
        return true;
    }
    if n.contains("your project has been denied access") || n.contains("project has been denied access") || n.contains("please contact support") {
        return true;
    }
    if (500.0..=599.0).contains(&status) {
        return true;
    }
    let mv = Value::String(message);
    if is_rate_limit_or_quota_error(&mv) || is_insufficient_credits_error(&mv) {
        return true;
    }
    n.contains("billing_hard_limit_reached")
        || n.contains("billing hard limit")
        || n.contains("billing_limit_user_error")
        || n.contains("api key not found")
        || n.contains("api key not valid")
        || n.contains("api_key_invalid")
        || n.contains("invalid api key")
        || n.contains("incorrect api key")
        || n.contains("you exceeded your current quota")
        || n.contains("insufficient_quota")
}

#[derive(Default)]
struct UnavailableOptions {
    open_ai_compatible_only: bool,
    attempted_providers: Option<usize>,
    exhausted_retryable: bool,
}

fn build_unavailable_video_provider_error(
    model_id: &str,
    availability: Option<&VideoGenerationProviderAvailability>,
    options: UnavailableOptions,
) -> anyhow::Error {
    let count = |k: VideoGenerationProviderKind| availability.and_then(|a| a.kind_counts.get(&k).copied()).unwrap_or(0);
    let total = availability.map(|a| a.total_matches).unwrap_or(0);
    let gemini = count(VideoGenerationProviderKind::Gemini);
    let openai = count(VideoGenerationProviderKind::Openai);
    let xai = count(VideoGenerationProviderKind::Xai);
    let only_gemini = total > 0 && gemini == total;

    let (message, status) = if options.open_ai_compatible_only && only_gemini {
        (
            format!(
                "Video model '{model_id}' uses Gemini long-running video generation and does not support OpenAI-compatible multipart /v1/videos requests. Send application/json to /v1/videos instead."
            ),
            400,
        )
    } else {
        ("No available provider for video generation".to_string(), 503)
    };
    let kinds = availability.and_then(|a| serde_json::to_value(&a.kind_counts).ok()).unwrap_or_else(|| json!({}));
    let mut e = DetailedError::new(message)
        .with("statusCode", status)
        .with("modelId", model_id)
        .with("matchingVideoProviderCount", total)
        .with("availableVideoProviderKinds", kinds)
        .with("openAiVideoProviderCount", openai)
        .with("xaiVideoProviderCount", xai)
        .with("geminiVideoProviderCount", gemini);
    if let Some(n) = options.attempted_providers {
        e = e.with("attemptedVideoProviderCount", n);
    }
    if options.exhausted_retryable {
        e = e.with("exhaustedRetryableVideoProviders", true);
    }
    anyhow::Error::new(e)
}

fn get_aliased_field_value<'a>(source: &'a Value, aliases: &[&str]) -> Option<&'a Value> {
    let obj = source.as_object()?;
    aliases.iter().find_map(|a| obj.get(*a))
}

fn get_aliased_trimmed_string(source: &Value, aliases: &[&str]) -> String {
    match get_aliased_field_value(source, aliases) {
        Some(Value::String(s)) => js_trim(s).to_string(),
        _ => String::new(),
    }
}

fn resolve_video_size(request_body: &Value, default_size: Option<&str>) -> Option<String> {
    let size = get_aliased_trimmed_string(request_body, &["size"]);
    if !size.is_empty() {
        return Some(size);
    }
    let resolution = get_aliased_trimmed_string(request_body, &["resolution"]);
    if !resolution.is_empty() {
        return Some(resolution);
    }
    match get_aliased_trimmed_string(request_body, &["aspect_ratio", "aspectRatio"]).as_str() {
        "16:9" => return Some("1280x720".into()),
        "9:16" => return Some("720x1280".into()),
        _ => {}
    }
    default_size.map(js_trim).filter(|s| !s.is_empty()).map(str::to_string)
}

fn positive_finite(n: f64) -> Option<f64> {
    (n.is_finite() && n > 0.0).then_some(n)
}

fn resolve_video_seconds(request_body: &Value, default_seconds: Option<f64>) -> Option<String> {
    match get_aliased_field_value(request_body, &["seconds"]) {
        Some(Value::String(s)) if !js_trim(s).is_empty() => return Some(js_trim(s).to_string()),
        Some(Value::Number(n)) => {
            if let Some(n) = n.as_f64().and_then(positive_finite) {
                return Some(floor_string(n));
            }
        }
        _ => {}
    }
    match get_aliased_field_value(request_body, &["duration", "duration_seconds", "durationSeconds"]) {
        Some(Value::Number(n)) => {
            if let Some(n) = n.as_f64().and_then(positive_finite) {
                return Some(floor_string(n));
            }
        }
        Some(Value::String(s)) if !js_trim(s).is_empty() => {
            if let Some(n) = positive_finite(js_number_str(js_trim(s))) {
                return Some(floor_string(n));
            }
        }
        _ => {}
    }
    default_seconds.and_then(positive_finite).map(floor_string)
}

/// `parsePositiveNumericField(value)`.
pub(crate) fn parse_positive_numeric_field(value: Option<&Value>) -> Option<f64> {
    match value? {
        Value::Number(n) => n.as_f64().and_then(positive_finite),
        Value::String(s) if !js_trim(s).is_empty() => positive_finite(js_number_str(js_trim(s))),
        _ => None,
    }
}

/// `resolveRequestedImageCount(requestBody)`.
pub(crate) fn resolve_requested_image_count(request_body: &Value) -> f64 {
    parse_positive_numeric_field(request_body.get("n")).map(|n| n.ceil().max(1.0)).unwrap_or(1.0)
}

fn resolve_video_billing_quantity(request_body: &Value, model_id: Option<&str>) -> f64 {
    let default_seconds = model_id.and_then(resolve_video_default_duration_seconds).filter(|s| *s != 0.0 && !s.is_nan());
    let requested = resolve_video_seconds(request_body, default_seconds);
    parse_positive_numeric_field(requested.map(Value::String).as_ref()).unwrap_or(1.0)
}

/// The duration the provider reports for the produced video (`seconds` on the OpenAI
/// video object), when it is a positive number.
pub(crate) fn produced_video_seconds(response_json: &Value) -> Option<f64> {
    parse_positive_numeric_field(response_json.get("seconds"))
}

/// `resolveVideoBillingModelId(modelId)`.
pub(crate) fn resolve_video_billing_model_id(model_id: &str) -> String {
    resolve_sora_video_model_id(model_id).map(|m| m.provider_model_id).filter(|s| !s.is_empty()).unwrap_or_else(|| model_id.to_string())
}

// ---------------------------------------------------------------------------
// OpenAI video input references
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
struct MultipartReference {
    data: Vec<u8>,
    mime_type: String,
    filename: String,
}

#[derive(Debug, Clone, PartialEq)]
enum VideoReference {
    Json(Value),
    Multipart(MultipartReference),
}

fn infer_extension_from_mime_type(mime: &str) -> &'static str {
    match js_trim(&mime.to_lowercase()) {
        "image/jpeg" | "image/jpg" => "jpg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        _ => "png",
    }
}

fn build_multipart_video_reference_from_base64(base64: &str, mime_type: Option<&str>) -> anyhow::Result<MultipartReference> {
    let normalized = strip_whitespace(base64);
    let data = lenient_base64_decode(&normalized);
    if data.is_empty() {
        return Err(bad_request("Bad Request: input_reference image data is empty."));
    }
    let mime = match mime_type.map(js_trim).filter(|s| !s.is_empty()) {
        Some(m) => m.to_string(),
        None => detect_mime_type_from_base64(&normalized).unwrap_or("image/png").to_string(),
    };
    let filename = format!("input_reference.{}", infer_extension_from_mime_type(&mime));
    Ok(MultipartReference { data, mime_type: mime, filename })
}

fn build_multipart_video_reference_from_data_url(data_url: &str) -> anyhow::Result<MultipartReference> {
    let Some((mime, b64)) = parse_data_url(data_url) else {
        return Err(bad_request("Bad Request: invalid data URL for input_reference."));
    };
    build_multipart_video_reference_from_base64(&b64, Some(&mime))
}

fn resolve_openai_video_input_reference_url(value: &Value) -> String {
    if let Value::String(s) = value {
        return js_trim(s).to_string();
    }
    let Some(obj) = value.as_object() else { return String::new() };
    for key in ["image_url", "imageUrl", "url"] {
        match obj.get(key) {
            Some(Value::String(s)) if !js_trim(s).is_empty() => return js_trim(s).to_string(),
            Some(candidate @ Value::Object(_)) => {
                let nested = get_aliased_trimmed_string(candidate, &["url", "image_url", "imageUrl"]);
                if !nested.is_empty() {
                    return nested;
                }
            }
            _ => {}
        }
    }
    String::new()
}

fn resolve_openai_video_input_reference_base64(value: &Value) -> Option<(String, Option<String>)> {
    let obj = value.as_object()?;
    for key in ["data", "b64_json", "base64"] {
        if let Some(Value::String(s)) = obj.get(key) {
            if !js_trim(s).is_empty() {
                let mime = get_aliased_trimmed_string(value, &["media_type", "mediaType", "mime_type", "mimeType"]);
                return Some((js_trim(s).to_string(), (!mime.is_empty()).then_some(mime)));
            }
        }
    }
    None
}

fn url_reference(url: &str) -> anyhow::Result<VideoReference> {
    if url.starts_with("data:") {
        return Ok(VideoReference::Multipart(build_multipart_video_reference_from_data_url(url)?));
    }
    Ok(VideoReference::Json(json!({ "image_url": url })))
}

fn build_openai_video_input_reference(request_body: &Value, image_url: Option<&str>) -> anyhow::Result<Option<VideoReference>> {
    if let Some(value) = get_aliased_field_value(request_body, &["input_reference", "inputReference", "inputreference"]) {
        if let Value::String(s) = value {
            if !js_trim(s).is_empty() {
                return url_reference(js_trim(s)).map(Some);
            }
        }
        if !value.is_object() {
            return Err(bad_request(
                "Bad Request: input_reference must be a string or object with file_id, image_url, or base64 image data for OpenAI-compatible video requests.",
            ));
        }
        let file_id = get_aliased_trimmed_string(value, &["file_id", "fileId"]);
        if !file_id.is_empty() {
            return Ok(Some(VideoReference::Json(json!({ "file_id": file_id }))));
        }
        let input_image_url = resolve_openai_video_input_reference_url(value);
        if !input_image_url.is_empty() {
            return url_reference(&input_image_url).map(Some);
        }
        if let Some((data, mime)) = resolve_openai_video_input_reference_base64(value) {
            if data.starts_with("data:") {
                return Ok(Some(VideoReference::Multipart(build_multipart_video_reference_from_data_url(&data)?)));
            }
            return Ok(Some(VideoReference::Multipart(build_multipart_video_reference_from_base64(&data, mime.as_deref())?)));
        }
        return Err(bad_request(
            "Bad Request: input_reference must include file_id, image_url, or base64 image data for OpenAI-compatible video requests.",
        ));
    }

    let mut explicit = get_aliased_trimmed_string(request_body, &["image_url", "imageUrl"]);
    if explicit.is_empty() {
        explicit = image_url.map(js_trim).unwrap_or("").to_string();
    }
    if !explicit.is_empty() {
        return url_reference(&explicit).map(Some);
    }
    Ok(None)
}

/// A `multipart/form-data` body built like the TS `appendField` / `appendFile` helpers.
struct MultipartWriter {
    boundary: String,
    buf: BytesMut,
}

impl MultipartWriter {
    fn new(prefix: &str) -> Self {
        Self { boundary: random_boundary(prefix), buf: BytesMut::new() }
    }
    /// `appendField(name, value)`: `undefined` / `null` / `''` are skipped.
    fn field(&mut self, name: &str, value: Option<&str>) {
        let Some(v) = value.filter(|v| !v.is_empty()) else { return };
        self.buf.extend_from_slice(format!("--{}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{v}\r\n", self.boundary).as_bytes());
    }
    fn file(&mut self, name: &str, filename: &str, mime: &str, data: &[u8]) {
        // Fix: the MIME type comes from a client data URL (`data:<mime>;base64,..`), whose
        // `[^;]+` also matches CR / LF and quotes; strip them so a crafted data URL cannot
        // inject part headers into the upstream multipart body.
        let filename = sanitize_part_header_value(filename);
        let mime = sanitize_part_header_value(mime);
        self.buf.extend_from_slice(
            format!("--{}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\nContent-Type: {mime}\r\n\r\n", self.boundary)
                .as_bytes(),
        );
        self.buf.extend_from_slice(data);
        self.buf.extend_from_slice(b"\r\n");
    }
    fn finish(mut self) -> (String, Bytes) {
        self.buf.extend_from_slice(format!("--{}--\r\n", self.boundary).as_bytes());
        (format!("multipart/form-data; boundary={}", self.boundary), self.buf.freeze())
    }
}

/// Drop control characters and `"` from a multipart part header value.
fn sanitize_part_header_value(value: &str) -> String {
    value.chars().filter(|c| !c.is_control() && *c != '"').collect()
}

/// `String(value)` for a form field (`null` is skipped like `undefined`).
fn form_value(v: &Value) -> Option<String> {
    if v.is_null() {
        None
    } else {
        Some(js_string(v))
    }
}

fn build_multipart_video_generation_request(
    model_id: &str,
    prompt: &str,
    size: Option<&str>,
    seconds: Option<&str>,
    seed: Option<f64>,
    reference: &MultipartReference,
) -> (String, Bytes) {
    let mut w = MultipartWriter::new("AnyGPTVideoGen");
    w.field("model", Some(model_id));
    w.field("prompt", Some(prompt));
    w.field("size", size);
    w.field("seconds", seconds);
    if let Some(seed) = seed.filter(|s| s.is_finite()) {
        w.field("seed", Some(&js_number_to_string(seed)));
    }
    w.file("input_reference", &reference.filename, &reference.mime_type, &reference.data);
    w.finish()
}

fn extract_sora_remix_id_from_unknown(value: &Value) -> Option<String> {
    if falsy(Some(value)) {
        return None;
    }
    match value {
        Value::String(s) => SORA_VIDEO_REMIX_MARKER_RE.captures(s).map(|c| c[1].to_string()),
        Value::Array(items) => items.iter().find_map(extract_sora_remix_id_from_unknown),
        Value::Object(obj) => ["content", "text", "message", "output_text"].iter().find_map(|k| obj.get(*k).and_then(extract_sora_remix_id_from_unknown)),
        _ => None,
    }
}

fn resolve_sora_remix_id(request_body: &Value) -> Option<String> {
    if let Some(id) = trimmed_nonempty(request_body.get("remix_id")) {
        return Some(id);
    }
    let scan = |items: Option<&Value>| -> Option<String> {
        let items = items?.as_array()?;
        items.iter().rev().find_map(|item| {
            let role = item.get("role").and_then(Value::as_str).map(str::to_lowercase).unwrap_or_default();
            if role == "user" {
                return None;
            }
            extract_sora_remix_id_from_unknown(item)
        })
    };
    scan(request_body.get("messages"))
        .or_else(|| scan(request_body.get("input")))
        .or_else(|| request_body.get("input").and_then(extract_sora_remix_id_from_unknown))
}

/// `buildVideoGenerationStartedContent(requestId)`: the assistant text announcing a
/// started video job (with the remix marker).
pub fn build_video_generation_started_content(request_id: &str) -> String {
    let n = js_trim(request_id);
    if n.is_empty() {
        return "Video generation started.".into();
    }
    format!(
        "Video generation started. Request ID: {n}. Check /v1/videos/{n} for status and /v1/videos/{n}/content when it is complete.\n<!-- sora2video:{n} -->"
    )
}

// ---------------------------------------------------------------------------
// Image generation
// ---------------------------------------------------------------------------

async fn request_gemini_image_generation(
    model_id: &str,
    prompt: &str,
    request_body: &Value,
    user_api_key: &str,
    request_id: Option<&str>,
) -> anyhow::Result<ImageGenerationResult> {
    let modalities =
        if model_id.to_lowercase().contains("nano-banana") { vec!["image".to_string(), "text".to_string()] } else { vec!["image".to_string()] };
    let max_output_tokens = request_body.get("max_output_tokens").and_then(Value::as_f64).unwrap_or(128.0);
    let message = IMessage {
        role: Some("user".into()),
        model: MessageModel { id: model_id.to_string() },
        content: json!([{ "type": "text", "text": prompt }]),
        modalities: Some(modalities),
        max_output_tokens: Some(max_output_tokens),
        ..Default::default()
    };
    let options = crate::providers::handler::HandleOptions { request_id: request_id.map(str::to_string), ..Default::default() };
    let result = crate::providers::handler::handle_messages(&[message], model_id, user_api_key, options).await?;
    let data_url = result.response;
    let parsed = parse_data_url(&data_url);
    let mut item = Map::new();
    if !data_url.is_empty() {
        item.insert("url".into(), json!(data_url));
    }
    if let Some((_, b64)) = parsed.as_ref() {
        item.insert("b64_json".into(), json!(b64));
    }
    item.insert("mime_type".into(), json!(parsed.as_ref().map(|(m, _)| m.as_str()).unwrap_or("image/png")));
    Ok(ImageGenerationResult {
        response_json: json!({ "created": now_seconds(), "data": [Value::Object(item)] }),
        image_ref: (!data_url.is_empty()).then_some(data_url),
    })
}

fn post_bytes(url: &str, api_key: &str, content_type: &str, body: Bytes) -> reqwest::RequestBuilder {
    http_client().post(url).header("Content-Type", content_type).header("Authorization", format!("Bearer {api_key}")).body(body)
}

fn json_bytes(v: &Value) -> Bytes {
    Bytes::from(serde_json::to_vec(v).unwrap_or_default())
}

/// `${prefix}: ${errText || res.statusText}`.
pub(crate) fn upstream_error_message(prefix: &str, text: &str, status: reqwest::StatusCode) -> String {
    let detail = if text.is_empty() { status.canonical_reason().unwrap_or("") } else { text };
    format!("{prefix}: {detail}")
}

async fn request_openai_compatible_image_generation(
    provider: &ImageGenerationProviderSelection,
    model_id: &str,
    prompt: &str,
    request_body: &Value,
    timeout_ms: u64,
) -> anyhow::Result<ImageGenerationResult> {
    let url = format!("{}/v1/images/generations", provider.base_url);
    let mut payload = Map::new();
    payload.insert("model".into(), json!(model_id));
    payload.insert("prompt".into(), json!(prompt));
    payload.insert("n".into(), request_body.get("n").filter(|v| v.is_number()).cloned().unwrap_or(json!(1)));
    payload.insert("size".into(), request_body.get("size").filter(|v| v.is_string()).cloned().unwrap_or(json!("1024x1024")));
    for key in ["quality", "style"] {
        if let Some(v) = request_body.get(key).filter(|v| v.is_string()) {
            payload.insert(key.into(), v.clone());
        }
    }
    let requested_format = request_body.get("response_format").filter(|v| v.is_string()).cloned();
    if let Some(f) = &requested_format {
        payload.insert("response_format".into(), f.clone());
    }
    let payload = Value::Object(payload);

    let res = upstream::send(post_bytes(&url, &provider.api_key, "application/json", json_bytes(&payload)), timeout_ms).await?;
    if res.status().is_success() {
        let response_json = upstream::json(res, timeout_ms).await?;
        let image_ref = extract_image_reference_from_generation_response(&response_json);
        return Ok(ImageGenerationResult { response_json, image_ref });
    }
    let mut status = res.status();
    let mut err_text = upstream::error_text(res, timeout_ms, &provider.api_key).await;
    if requested_format.is_some() && should_retry_image_generation_without_response_format(&err_text) {
        let mut retry = payload.clone();
        if let Some(o) = retry.as_object_mut() {
            o.remove("response_format");
        }
        let res = upstream::send(post_bytes(&url, &provider.api_key, "application/json", json_bytes(&retry)), timeout_ms).await?;
        if res.status().is_success() {
            let response_json = upstream::json(res, timeout_ms).await?;
            let image_ref = extract_image_reference_from_generation_response(&response_json);
            return Ok(ImageGenerationResult { response_json, image_ref });
        }
        status = res.status();
        err_text = upstream::error_text(res, timeout_ms, &provider.api_key).await;
    }
    Err(status_error(upstream_error_message("Image generation upstream error", &err_text, status), status.as_u16(), Some(&provider.provider_id)))
}

async fn request_openai_compatible_image_edit(
    provider: &ImageGenerationProviderSelection,
    content_type: &str,
    body: Bytes,
    timeout_ms: u64,
) -> anyhow::Result<Value> {
    let url = format!("{}/v1/images/edits", provider.base_url);
    let res = upstream::send(post_bytes(&url, &provider.api_key, content_type, body), timeout_ms).await?;
    if !res.status().is_success() {
        let status = res.status();
        let text = upstream::error_text(res, timeout_ms, &provider.api_key).await;
        return Err(status_error(upstream_error_message("Image edits upstream error", &text, status), status.as_u16(), Some(&provider.provider_id)));
    }
    let response_content_type = res.headers().get(reqwest::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("").to_lowercase();
    if response_content_type.contains("text/event-stream") {
        let raw = upstream::text(res, timeout_ms).await?;
        if let Some(parsed) = parse_image_edit_sse_response(&raw) {
            return Ok(parsed);
        }
        return Err(status_error("Image edits upstream error: failed to parse image edit event stream", 502, Some(&provider.provider_id)));
    }
    upstream::json(res, timeout_ms).await
}

/// `requestImageGeneration(params)`: generate with the model's providers, trying the next
/// OpenAI-compatible key on capacity / billing failures; Gemini-only models go through
/// the message handler with the caller's key.
pub async fn request_image_generation(params: RequestImageGenerationParams) -> anyhow::Result<ImageGenerationResult> {
    let RequestImageGenerationParams { model_id, prompt, request_body, upstream_timeout_ms, user_api_key, request_id } = params;
    if is_local_model(&model_id) {
        let response_json = ask_local_model("/images/generations", &model_id, &prompt, None, &request_body).await?;
        let image_ref = extract_image_reference_from_generation_response(&response_json);
        return Ok(ImageGenerationResult { response_json, image_ref });
    }
    let providers = list_image_gen_providers(&model_id, &["image_output".to_string()]).await;
    if providers.is_empty() {
        anyhow::bail!("No available provider for image generation");
    }
    let direct: Vec<_> = providers.into_iter().filter(|p| p.kind != ProviderKind::Gemini).collect();
    if direct.is_empty() {
        let Some(key) = user_api_key.filter(|k| !k.is_empty()) else {
            return Err(status_error("No available provider for image generation", 503, None));
        };
        return request_gemini_image_generation(&model_id, &prompt, &request_body, &key, request_id.as_deref()).await;
    }
    let mut last_error: Option<anyhow::Error> = None;
    for (index, provider) in direct.iter().enumerate() {
        match request_openai_compatible_image_generation(provider, &model_id, &prompt, &request_body, upstream_timeout_ms).await {
            Ok(r) => return Ok(r),
            Err(e) => {
                if index < direct.len() - 1 && should_try_next_image_generation_provider(&e) {
                    tracing::warn!(
                        "[ImageGeneration] Provider {} failed for {model_id} with a retryable capacity error. Trying next provider...",
                        provider.provider_id
                    );
                    last_error = Some(e);
                    continue;
                }
                return Err(e);
            }
        }
    }
    Err(last_error.unwrap_or_else(|| anyhow::anyhow!("No available provider for image generation")))
}

/// A picture or a video from a model on this machine.
async fn ask_local_model(path: &str, model_id: &str, prompt: &str, picture: Option<(&str, &str)>, request_body: &Value) -> anyhow::Result<Value> {
    crate::local_models::ask::make(path, model_id, prompt, picture, request_body).await.map_err(|(status, message)| status_error(message, status, None))
}

/// `requestImageEdit(params)`: forward an image-edit body (JSON or multipart) to the
/// model's OpenAI providers with failover; event-stream answers are collapsed to JSON.
pub async fn request_image_edit(params: RequestImageEditParams) -> anyhow::Result<Value> {
    let RequestImageEditParams { model_id, content_type, body, upstream_timeout_ms } = params;
    let providers: Vec<_> = list_image_gen_providers(&model_id, &["image_input".to_string(), "image_output".to_string()])
        .await
        .into_iter()
        .filter(|p| p.kind == ProviderKind::Openai)
        .collect();
    if providers.is_empty() {
        anyhow::bail!("No available provider for image edits");
    }
    let mut last_error: Option<anyhow::Error> = None;
    for (index, provider) in providers.iter().enumerate() {
        match request_openai_compatible_image_edit(provider, &content_type, body.clone(), upstream_timeout_ms).await {
            Ok(v) => return Ok(v),
            Err(e) => {
                if index < providers.len() - 1 && should_try_next_image_generation_provider(&e) {
                    tracing::warn!("[ImageEdits] Provider {} failed for {model_id} with a retryable capacity error. Trying next provider...", provider.provider_id);
                    last_error = Some(e);
                    continue;
                }
                return Err(e);
            }
        }
    }
    Err(last_error.unwrap_or_else(|| anyhow::anyhow!("No available provider for image edits")))
}

fn normalize_image_edit_reference(value: Option<&Value>) -> Option<Value> {
    let value = value?;
    if falsy(Some(value)) {
        return None;
    }
    if let Value::String(s) = value {
        let t = js_trim(s);
        return (!t.is_empty()).then(|| json!({ "image_url": t }));
    }
    let obj = value.as_object()?;
    if let Some(id) = trimmed_nonempty(obj.get("file_id")) {
        return Some(json!({ "file_id": id }));
    }
    let image_url = match obj.get("image_url") {
        Some(Value::String(s)) => js_trim(s).to_string(),
        Some(other) => other.get("url").and_then(Value::as_str).map(|s| js_trim(s).to_string()).unwrap_or_default(),
        None => String::new(),
    };
    (!image_url.is_empty()).then(|| json!({ "image_url": image_url }))
}

const IMAGE_EDIT_OPTION_FIELDS: &[&str] = &["size", "quality", "background", "output_format", "output_compression", "moderation", "n", "user"];

fn pick_image_edit_option_fields(request_body: &Value) -> Map<String, Value> {
    let mut next = Map::new();
    for key in IMAGE_EDIT_OPTION_FIELDS {
        if let Some(v) = request_body.get(*key) {
            next.insert((*key).into(), v.clone());
        }
    }
    if let Some(v) = request_body.get("stream") {
        next.insert("stream".into(), v.clone());
    }
    next
}

fn image_file_extension(mime: &str) -> String {
    let sub = mime.split('/').nth(1).unwrap_or("");
    let sub = if sub.is_empty() { "png" } else { sub };
    let cleaned: String = sub.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    if cleaned.is_empty() {
        "png".into()
    } else {
        cleaned
    }
}

fn build_multipart_image_edit_request(model_id: &str, prompt: &str, image_url: &str, request_body: &Value) -> anyhow::Result<(String, Bytes)> {
    let Some((mime, b64)) = parse_data_url(image_url) else {
        return Err(bad_request("Bad Request: invalid image data URL for image edit."));
    };
    let image = lenient_base64_decode(&b64);
    if image.is_empty() {
        return Err(bad_request("Bad Request: image data URL is empty."));
    }
    let mut w = MultipartWriter::new("AnyGPTImageEdit");
    w.field("model", Some(model_id));
    w.field("prompt", Some(prompt));
    for (key, value) in pick_image_edit_option_fields(request_body) {
        w.field(&key, form_value(&value).as_deref());
    }
    w.file("image", &format!("input.{}", image_file_extension(&mime)), &mime, &image);
    if let Some(mask) = normalize_image_edit_reference(request_body.get("mask")) {
        if let Some(url) = mask.get("image_url").and_then(Value::as_str).filter(|u| u.starts_with("data:")) {
            if let Some((mask_mime, mask_b64)) = parse_data_url(url) {
                w.file("mask", &format!("mask.{}", image_file_extension(&mask_mime)), &mask_mime, &lenient_base64_decode(&mask_b64));
            }
        }
    }
    Ok(w.finish())
}

fn build_json_image_edit_request(model_id: &str, prompt: &str, image_url: &str, request_body: &Value) -> (String, Bytes) {
    let mut payload = Map::new();
    payload.insert("model".into(), json!(model_id));
    payload.insert("prompt".into(), json!(prompt));
    payload.insert("images".into(), json!([{ "image_url": image_url }]));
    for (k, v) in pick_image_edit_option_fields(request_body) {
        payload.insert(k, v);
    }
    if let Some(mask) = normalize_image_edit_reference(request_body.get("mask")) {
        payload.insert("mask".into(), mask);
    }
    ("application/json".into(), json_bytes(&Value::Object(payload)))
}

/// `requestImageEditFromReference(params)`: edit an image given by URL or data URL
/// (data URLs go upstream as multipart, other URLs as JSON `images`).
pub async fn request_image_edit_from_reference(params: RequestImageEditFromReferenceParams) -> anyhow::Result<ImageGenerationResult> {
    let RequestImageEditFromReferenceParams { model_id, prompt, image_url, mut request_body, upstream_timeout_ms } = params;
    if is_local_model(&model_id) {
        let response_json = ask_local_model("/images/edits", &model_id, &prompt, Some(("image", &image_url)), &request_body).await?;
        let image_ref = extract_image_reference_from_generation_response(&response_json);
        return Ok(ImageGenerationResult { response_json, image_ref });
    }
    if let Some(o) = request_body.as_object_mut() {
        o.remove("stream");
    }
    let (content_type, body) = if image_url.starts_with("data:") {
        build_multipart_image_edit_request(&model_id, &prompt, &image_url, &request_body)?
    } else {
        build_json_image_edit_request(&model_id, &prompt, &image_url, &request_body)
    };
    let response_json = request_image_edit(RequestImageEditParams { model_id, content_type, body, upstream_timeout_ms }).await?;
    let image_ref = extract_image_reference_from_generation_response(&response_json);
    Ok(ImageGenerationResult { response_json, image_ref })
}

// ---------------------------------------------------------------------------
// Video generation
// ---------------------------------------------------------------------------

async fn parse_upstream_json_response(
    res: reqwest::Response,
    timeout_ms: u64,
    empty_message: &str,
    invalid_message: &str,
    provider_id: &str,
) -> anyhow::Result<Value> {
    let raw = match upstream::body(res, timeout_ms).await {
        Ok(b) => String::from_utf8_lossy(&b).into_owned(),
        Err(_) => String::new(),
    };
    if js_trim(&raw).is_empty() {
        return Err(status_error(empty_message, 502, Some(provider_id)));
    }
    serde_json::from_str(&raw).map_err(|_| status_error(invalid_message, 502, Some(provider_id)))
}

/// `responseJson.request_id || responseJson.id`, stamped back onto both fields.
fn finish_video_response(mut response_json: Value, provider_id: &str) -> anyhow::Result<(Value, String)> {
    let missing = || status_error("Video generation upstream response missing request_id.", 502, Some(provider_id));
    let request_id = ["request_id", "id"].iter().filter_map(|k| response_json.get(*k)).find(|v| truthy(Some(v))).map(js_string).ok_or_else(missing)?;
    let Some(obj) = response_json.as_object_mut() else { return Err(missing()) };
    for key in ["request_id", "id"] {
        if falsy(obj.get(key)) {
            obj.insert(key.into(), json!(request_id));
        }
    }
    Ok((response_json, request_id))
}

async fn post_video_request(
    provider: &VideoGenerationProviderSelection,
    url: &str,
    content_type: &str,
    body: Bytes,
    timeout_ms: u64,
) -> anyhow::Result<reqwest::Response> {
    let res = upstream::send(post_bytes(url, &provider.api_key, content_type, body), timeout_ms).await?;
    if !res.status().is_success() {
        let status = res.status();
        let text = upstream::error_text(res, timeout_ms, &provider.api_key).await;
        return Err(status_error(upstream_error_message("Video generation upstream error", &text, status), status.as_u16(), Some(&provider.provider_id)));
    }
    Ok(res)
}

async fn finish_video_request(
    provider: &VideoGenerationProviderSelection,
    res: reqwest::Response,
    timeout_ms: u64,
    kind: ProviderKind,
    empty_message: &str,
    invalid_message: &str,
) -> anyhow::Result<VideoGenerationResult> {
    let json = parse_upstream_json_response(res, timeout_ms, empty_message, invalid_message, &provider.provider_id).await?;
    let (response_json, request_id) = finish_video_response(json, &provider.provider_id)?;
    let cache = build_openai_video_cache_provider(provider, kind, Some(&response_json));
    Ok(VideoGenerationResult { response_json, request_id, provider: cache })
}

const GEN_EMPTY: &str = "Video generation upstream returned an empty response body.";
const GEN_INVALID: &str = "Video generation upstream returned a non-JSON response body.";

async fn request_video_generation_with_provider(
    provider: &VideoGenerationProviderSelection,
    model_id: &str,
    prompt: &str,
    image_url: Option<&str>,
    request_body: &Value,
    timeout_ms: u64,
) -> anyhow::Result<VideoGenerationResult> {
    if provider.kind == ProviderKind::Gemini {
        let r = request_gemini_video_generation(GeminiVideoGenerationParams {
            provider,
            model_id,
            prompt,
            image_url,
            request_body,
            upstream_timeout_ms: timeout_ms,
        })
        .await?;
        return Ok(VideoGenerationResult { response_json: r.response_json, request_id: r.request_id, provider: r.provider });
    }

    if provider.kind == ProviderKind::Openai {
        let sora = resolve_sora_video_model_id(model_id);
        let upstream_model_id = sora.as_ref().map(|s| s.provider_model_id.clone()).filter(|s| !s.is_empty()).unwrap_or_else(|| model_id.to_string());

        if let Some(remix_id) = resolve_sora_remix_id(request_body) {
            let url = format!("{}/v1/videos/{}/remix", provider.base_url, encode_uri_component(&remix_id));
            let res = post_video_request(provider, &url, "application/json", json_bytes(&json!({ "prompt": prompt })), timeout_ms).await?;
            return finish_video_request(
                provider,
                res,
                timeout_ms,
                ProviderKind::Openai,
                "Video remix upstream returned an empty response body.",
                "Video remix upstream returned a non-JSON response body.",
            )
            .await;
        }

        let size = resolve_video_size(request_body, sora.as_ref().and_then(|s| s.default_size.as_deref()));
        let seconds = resolve_video_seconds(request_body, sora.as_ref().and_then(|s| s.default_seconds));
        let reference = build_openai_video_input_reference(request_body, image_url)?;
        let seed = request_body.get("seed").filter(|v| v.is_number());

        let url = format!("{}/v1/videos", provider.base_url);
        let (content_type, body) = match &reference {
            Some(VideoReference::Multipart(m)) => {
                build_multipart_video_generation_request(&upstream_model_id, prompt, size.as_deref(), seconds.as_deref(), seed.and_then(Value::as_f64), m)
            }
            _ => {
                let mut payload = Map::new();
                payload.insert("model".into(), json!(upstream_model_id));
                payload.insert("prompt".into(), json!(prompt));
                if let Some(VideoReference::Json(j)) = &reference {
                    payload.insert("input_reference".into(), j.clone());
                }
                if let Some(s) = &size {
                    payload.insert("size".into(), json!(s));
                }
                if let Some(s) = &seconds {
                    payload.insert("seconds".into(), json!(s));
                }
                if let Some(s) = seed {
                    payload.insert("seed".into(), s.clone());
                }
                ("application/json".to_string(), json_bytes(&Value::Object(payload)))
            }
        };
        let res = post_video_request(provider, &url, &content_type, body, timeout_ms).await?;
        return finish_video_request(provider, res, timeout_ms, ProviderKind::Openai, GEN_EMPTY, GEN_INVALID).await;
    }

    // xAI
    let mut payload = Map::new();
    payload.insert("model".into(), json!(model_id));
    payload.insert("prompt".into(), json!(prompt));
    for key in ["image_url", "video_url"] {
        if let Some(v) = request_body.get(key).filter(|v| v.is_string()) {
            payload.insert(key.into(), v.clone());
        }
    }
    if let Some(url) = image_url.filter(|u| !u.is_empty()) {
        if falsy(payload.get("image_url")) {
            payload.insert("image_url".into(), json!(url));
        }
    }
    if let Some(v) = request_body.get("duration").filter(|v| v.is_number()) {
        payload.insert("duration".into(), v.clone());
    }
    for key in ["aspect_ratio", "resolution"] {
        if let Some(v) = request_body.get(key).filter(|v| v.is_string()) {
            payload.insert(key.into(), v.clone());
        }
    }
    if let Some(v) = request_body.get("seed").filter(|v| v.is_number()) {
        payload.insert("seed".into(), v.clone());
    }
    let url = format!("{}/v1/videos/generations", provider.base_url);
    let res = post_video_request(provider, &url, "application/json", json_bytes(&Value::Object(payload)), timeout_ms).await?;
    finish_video_request(provider, res, timeout_ms, ProviderKind::Xai, GEN_EMPTY, GEN_INVALID).await
}

fn provider_signature(base_url: &str, api_key: &str) -> String {
    format!("{base_url}\u{0}{api_key}")
}

/// `requestVideoGeneration(params)`: start a video job on the model's providers (Sora,
/// xAI, Veo), skipping `exclude_providers`, trying the next key on retryable failures.
/// The returned cache entry carries the retry state used by the status route.
pub async fn request_video_generation(params: RequestVideoGenerationParams) -> anyhow::Result<VideoGenerationResult> {
    let RequestVideoGenerationParams { model_id, prompt, image_url, request_body, upstream_timeout_ms, exclude_providers } = params;
    if is_local_model(&model_id) {
        let picture = image_url.as_deref().filter(|u| !u.is_empty()).map(|u| ("input_reference", u));
        let response_json = ask_local_model("/videos", &model_id, &prompt, picture, &request_body).await?;
        let request_id = response_json["id"].as_str().unwrap_or("").to_string();
        let provider = VideoRequestCacheProvider { active_request_id: Some(request_id.clone()), ..Default::default() };
        return Ok(VideoGenerationResult { response_json, request_id, provider });
    }
    let availability = inspect_video_gen_provider_availability(&model_id).await;
    let excluded: std::collections::HashSet<String> =
        exclude_providers.unwrap_or_default().iter().map(|p| provider_signature(&p.base_url, &p.api_key)).collect();
    let providers: Vec<&VideoGenerationProviderSelection> =
        availability.providers.iter().filter(|p| !excluded.contains(&provider_signature(&p.base_url, &p.api_key))).collect();
    if providers.is_empty() {
        return Err(build_unavailable_video_provider_error(&model_id, Some(&availability), UnavailableOptions::default()));
    }
    let mut last_error: Option<anyhow::Error> = None;
    for (index, provider) in providers.iter().enumerate() {
        match request_video_generation_with_provider(provider, &model_id, &prompt, image_url.as_deref(), &request_body, upstream_timeout_ms).await {
            Ok(result) => {
                let retry_state = build_stored_video_retry_state(
                    &model_id,
                    &prompt,
                    image_url.as_deref(),
                    &request_body,
                    VideoRetryProvider { api_key: result.provider.api_key.clone(), base_url: result.provider.base_url.clone() },
                );
                let mut entry = result.provider.clone();
                entry.active_request_id = Some(result.request_id.clone());
                if retry_state.is_some() {
                    entry.retry_state = retry_state;
                }
                let provider = build_video_request_cache_provider(&entry, Some(&result.response_json), Some(video_cache_ttl_ms()));
                return Ok(VideoGenerationResult { provider, ..result });
            }
            Err(e) => {
                let has_more = index < providers.len() - 1;
                let retryable = should_try_next_video_generation_provider(&e);
                if has_more && retryable {
                    tracing::warn!(
                        "[VideoGeneration] Provider {} failed for {model_id} with a retryable capacity error. Trying next provider...",
                        provider.provider_id
                    );
                    last_error = Some(e);
                    continue;
                }
                if retryable {
                    return Err(build_unavailable_video_provider_error(
                        &model_id,
                        Some(&availability),
                        UnavailableOptions { attempted_providers: Some(index + 1), exhausted_retryable: true, ..Default::default() },
                    ));
                }
                return Err(e);
            }
        }
    }
    Err(last_error.unwrap_or_else(|| anyhow::anyhow!("No available provider for video generation")))
}

/// `requestVideoGenerationMultipart(params)`: forward a client multipart `/v1/videos`
/// body to the model's OpenAI (Sora) providers with failover.
pub async fn request_video_generation_multipart(params: RequestVideoGenerationMultipartParams) -> anyhow::Result<VideoGenerationResult> {
    let RequestVideoGenerationMultipartParams { model_id, content_type, body, upstream_timeout_ms } = params;
    let availability = inspect_video_gen_provider_availability(&model_id).await;
    let providers: Vec<&VideoGenerationProviderSelection> = availability.providers.iter().filter(|p| p.kind == ProviderKind::Openai).collect();
    if providers.is_empty() {
        return Err(build_unavailable_video_provider_error(
            &model_id,
            Some(&availability),
            UnavailableOptions { open_ai_compatible_only: true, ..Default::default() },
        ));
    }
    let mut last_error: Option<anyhow::Error> = None;
    for (index, provider) in providers.iter().enumerate() {
        let url = format!("{}/v1/videos", provider.base_url);
        let attempt = async {
            let res = post_video_request(provider, &url, &content_type, body.clone(), upstream_timeout_ms).await?;
            finish_video_request(provider, res, upstream_timeout_ms, ProviderKind::Openai, GEN_EMPTY, GEN_INVALID).await
        };
        match attempt.await {
            Ok(r) => return Ok(r),
            Err(e) => {
                let has_more = index < providers.len() - 1;
                let retryable = should_try_next_video_generation_provider(&e);
                if has_more && retryable {
                    tracing::warn!(
                        "[VideoGenerationMultipart] Provider {} failed for {model_id} with a retryable capacity error. Trying next provider...",
                        provider.provider_id
                    );
                    last_error = Some(e);
                    continue;
                }
                if retryable {
                    return Err(build_unavailable_video_provider_error(
                        &model_id,
                        Some(&availability),
                        UnavailableOptions { open_ai_compatible_only: true, attempted_providers: Some(index + 1), exhausted_retryable: true },
                    ));
                }
                return Err(e);
            }
        }
    }
    Err(last_error.unwrap_or_else(|| anyhow::anyhow!("No available provider for video generation")))
}

// ---------------------------------------------------------------------------
// Chat / responses fallbacks
// ---------------------------------------------------------------------------

async fn write_responses_event(response: &Response, payload: &Value) -> bool {
    let kind = payload.get("type").map(js_string).unwrap_or_default();
    let frame = format!("event: {kind}\ndata: {}\n\n", serde_json::to_string(payload).unwrap_or_default());
    response.write(Bytes::from(frame)).await
}

fn set_sse_headers(response: &Response) {
    response.set_header("Content-Type", "text/event-stream");
    response.set_header("Cache-Control", "no-cache");
    response.set_header("Connection", "keep-alive");
    response.start_stream();
}

async fn send_responses_text_result(response: &Response, model_id: &str, content_text: &str, usage: Value, stream: bool) {
    let response_id = create_responses_item_id("resp");
    let created = now_seconds();
    let message_id = create_responses_item_id("msg");
    let response_body = build_responses_response_object(&ResponseObjectParams {
        id: response_id.clone(),
        created,
        model: model_id.to_string(),
        output_text: content_text.to_string(),
        tool_calls: None,
        status: Some("completed".into()),
        output: OutputItemsOptions { message_id: Some(message_id.clone()), message_status: Some("completed".into()), ..Default::default() },
        usage: Some(usage),
    });

    if !stream {
        if !response.completed() {
            response.json(&response_body);
        }
        return;
    }

    set_sse_headers(response);
    let pending = create_responses_message_item("", MessageItemOptions { id: Some(message_id.clone()), status: Some("in_progress".into()), ..Default::default() });
    let final_item = response_body
        .get("output")
        .and_then(Value::as_array)
        .and_then(|items| {
            items.iter().find(|i| i.get("type").and_then(Value::as_str) == Some("message") && i.get("role").and_then(Value::as_str) == Some("assistant"))
        })
        .cloned();
    let final_part = final_item
        .as_ref()
        .and_then(|i| i.get("content").and_then(Value::as_array))
        .and_then(|c| c.first().cloned())
        .unwrap_or_else(|| json!({ "type": "output_text", "text": content_text }));
    let created_payload = json!({
        "id": response_id, "object": "response", "created": created, "model": model_id,
        "status": "in_progress", "output": [], "output_text": "",
    });
    let done_item = final_item.unwrap_or_else(|| {
        create_responses_message_item(content_text, MessageItemOptions { id: Some(message_id.clone()), status: Some("completed".into()), ..Default::default() })
    });
    let events = [
        build_responses_created_event(created_payload),
        build_responses_output_item_added_event(&response_id, Some(0), pending),
        build_responses_content_part_added_event(&response_id, &message_id, Some(0), Some(0), json!({ "type": "output_text", "text": "" })),
        build_responses_output_text_delta_event(&response_id, &message_id, Some(0), Some(0), content_text),
        build_responses_output_text_done_event(&response_id, &message_id, Some(0), Some(0), content_text),
        build_responses_content_part_done_event(&response_id, &message_id, Some(0), Some(0), final_part),
        build_responses_output_item_done_event(&response_id, Some(0), done_item),
        build_responses_completed_event(response_body),
    ];
    for event in &events {
        if !write_responses_event(response, event).await {
            return;
        }
    }
    response.write(Bytes::from_static(b"data: [DONE]\n\n")).await;
    response.end(None);
}

fn missing_prompt_body(kind: &str, source: FallbackSource) -> Value {
    json!({
        "error": {
            "message": format!("Bad Request: prompt is required for {kind} generation (fallback from /v1/{}).", source.as_str()),
            "type": "invalid_request_error",
            "param": "prompt",
            "code": "missing_prompt",
        },
        "timestamp": now_iso(),
    })
}

async fn write_chat_chunks(response: &Response, chunks: &[Value]) {
    set_sse_headers(response);
    for chunk in chunks {
        if !response.write(Bytes::from(format!("data: {}\n\n", serde_json::to_string(chunk).unwrap_or_default()))).await {
            return;
        }
    }
    response.write(Bytes::from_static(b"data: [DONE]\n\n")).await;
    response.end(None);
}

/// `await updateUserTokenUsage(tokens, request.apiKey!, options)`; failures are logged.
pub(crate) async fn record_usage(request: &Request, tokens: f64, options: TokenUsageOptions) {
    let Some(api_key) = request.api_key().filter(|k| !k.is_empty()) else {
        tracing::warn!("[Usage] Not recorded for {}: request has no API key.", request.path);
        return;
    };
    if let Err(e) = update_user_token_usage(tokens, &api_key, options).await {
        crate::modules::error_logger::log_anyhow_error(&e, Some(request));
        tracing::warn!("[Usage] Failed to record usage for {}: {e}", request.path);
    }
}

fn chat_completion_id() -> String {
    format!("chatcmpl_{}_{}", now_ms(), random_base36(6))
}

fn chat_chunk(id: &str, created: i64, model_id: &str, delta: Value, finish_reason: Value) -> Value {
    json!({
        "id": id, "object": "chat.completion.chunk", "created": created, "model": model_id,
        "choices": [{ "index": 0, "delta": delta, "finish_reason": finish_reason }],
    })
}

/// `handleImageGenFallbackFromChatOrResponses(params)`: answer a chat / responses
/// request for an image model with a generation (or an edit when an input image is
/// given), as a chat completion, chat SSE, a responses object or responses SSE, then
/// bill per produced image.
pub async fn handle_image_gen_fallback_from_chat_or_responses(params: HandleImageGenFallbackFromChatOrResponsesParams) {
    let HandleImageGenFallbackFromChatOrResponsesParams { model_id, prompt, image_url, request_body, request, response, source, upstream_timeout_ms } =
        params;
    if prompt.is_empty() {
        if !response.completed() {
            response.status(400).json(missing_prompt_body("image", source));
        }
        return;
    }
    let image_url = image_url.filter(|u| !u.is_empty());
    let caps: Vec<String> = if image_url.is_some() { vec!["image_input".into(), "image_output".into()] } else { vec!["image_output".into()] };
    if !enforce_model_capabilities(&model_id, &caps, &response).await {
        return;
    }

    let result = match &image_url {
        Some(url) => {
            request_image_edit_from_reference(RequestImageEditFromReferenceParams {
                model_id: model_id.clone(),
                prompt: prompt.clone(),
                image_url: url.clone(),
                request_body: request_body.clone(),
                upstream_timeout_ms,
            })
            .await
        }
        None => {
            request_image_generation(RequestImageGenerationParams {
                model_id: model_id.clone(),
                prompt: prompt.clone(),
                request_body: request_body.clone(),
                upstream_timeout_ms,
                user_api_key: request.api_key().filter(|k| !k.is_empty()),
                request_id: Some(request.request_id.clone()),
            })
            .await
        }
    };
    let result = match result {
        Ok(r) => r,
        Err(e) => {
            // Every branch of the TS status expression ends in 503 when no numeric
            // `statusCode` / `status` is set.
            let status = upstream::error_status_code(&e).map(|s| upstream::http_status(s, 503)).unwrap_or(503);
            if !response.completed() {
                let mut message = e.to_string();
                if message.is_empty() {
                    message = if image_url.is_some() { "No available provider for image edits" } else { "No available provider for image generation" }.into();
                }
                response.status(status).json(json!({ "error": message, "timestamp": now_iso() }));
            }
            return;
        }
    };
    let content = result
        .image_ref
        .as_deref()
        .map(|r| format_generated_image_markdown(Some(r), Some(&request.headers), None))
        .filter(|md| !md.is_empty())
        .unwrap_or_else(|| "Image generation completed.".to_string());

    let wants_stream = truthy(request_body.get("stream"));
    let prompt_tokens = (js_len(&prompt) as f64 / 4.0).ceil() as i64;
    match source {
        FallbackSource::Chat if wants_stream => {
            let created = now_seconds();
            let id = chat_completion_id();
            let first = chat_chunk(&id, created, &model_id, json!({ "role": "assistant", "content": content }), Value::Null);
            let last = chat_chunk(&id, created, &model_id, json!({}), json!("stop"));
            write_chat_chunks(&response, &[first, last]).await;
        }
        FallbackSource::Chat => {
            response.json(json!({
                "id": chat_completion_id(),
                "object": "chat.completion",
                "created": now_seconds(),
                "model": model_id,
                "choices": [{ "index": 0, "message": { "role": "assistant", "content": content }, "finish_reason": "stop" }],
                "usage": { "prompt_tokens": prompt_tokens, "completion_tokens": 1, "total_tokens": prompt_tokens + 1 },
            }));
        }
        FallbackSource::Responses => {
            let usage = json!({ "input_tokens": prompt_tokens, "output_tokens": 1, "total_tokens": prompt_tokens + 1 });
            send_responses_text_result(&response, &model_id, &content, usage, wants_stream).await;
        }
    }

    let produced = result.response_json.get("data").and_then(Value::as_array).map(Vec::len).filter(|n| *n > 0);
    let count = produced.map(|n| n as f64).unwrap_or_else(|| resolve_requested_image_count(&request_body));
    record_usage(
        &request,
        prompt_tokens as f64 + 500.0,
        TokenUsageOptions {
            model_id: Some(model_id),
            pricing_metric: Some(SpecialPricingMetric::PerImage),
            pricing_quantity: Some(count),
            ..Default::default()
        },
    )
    .await;
}

/// `handleVideoGenFallbackFromChatOrResponses(params)`: start a video job for a chat /
/// responses request to a video model, store the cache entry through
/// `set_video_request_cache`, answer with the "Video generation started" text and bill
/// per second of video.
pub async fn handle_video_gen_fallback_from_chat_or_responses(params: HandleVideoGenFallbackFromChatOrResponsesParams) {
    let HandleVideoGenFallbackFromChatOrResponsesParams {
        model_id,
        prompt,
        image_url,
        request_body,
        request,
        response,
        source,
        upstream_timeout_ms,
        set_video_request_cache,
    } = params;
    if prompt.is_empty() {
        if !response.completed() {
            response.status(400).json(missing_prompt_body("video", source));
        }
        return;
    }
    let result = match request_video_generation(RequestVideoGenerationParams {
        model_id: model_id.clone(),
        prompt: prompt.clone(),
        image_url,
        request_body: request_body.clone(),
        upstream_timeout_ms,
        exclude_providers: None,
    })
    .await
    {
        Ok(r) => r,
        Err(e) => {
            let status = upstream::error_number_field(&e, "statusCode").map(|s| upstream::http_status(s, 503)).unwrap_or(503);
            if !response.completed() {
                let mut message = e.to_string();
                if message.is_empty() {
                    message = "No available provider for video generation".into();
                }
                response.status(status).json(json!({ "error": message, "timestamp": now_iso() }));
            }
            return;
        }
    };
    set_video_request_cache(result.request_id.clone(), result.provider.clone()).await;
    // Record the caller as the job's owner so only they can poll / download it.
    crate::modules::video_ownership::record_owner_for_request(&request, &result.request_id).await;

    let content_text = build_video_generation_started_content(&result.request_id);
    let wants_stream = truthy(request_body.get("stream"));
    let prompt_tokens = (js_len(&prompt) as f64 / 4.0).ceil() as i64;
    match source {
        FallbackSource::Chat if wants_stream => {
            let created = now_seconds();
            let id = chat_completion_id();
            let first = chat_chunk(&id, created, &model_id, json!({ "content": content_text }), Value::Null);
            let last = chat_chunk(&id, created, &model_id, json!({}), json!("stop"));
            write_chat_chunks(&response, &[first, last]).await;
        }
        FallbackSource::Chat => {
            if !response.completed() {
                response.json(json!({
                    "id": format!("chatcmpl-{}-{}", now_ms(), random_base36(11)),
                    "object": "chat.completion",
                    "created": now_seconds(),
                    "model": model_id,
                    "choices": [{ "index": 0, "message": { "role": "assistant", "content": content_text }, "logprobs": null, "finish_reason": "stop" }],
                    "usage": { "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0 },
                }));
            }
        }
        FallbackSource::Responses => {
            let usage = json!({ "input_tokens": prompt_tokens, "output_tokens": 1, "total_tokens": prompt_tokens + 1 });
            send_responses_text_result(&response, &model_id, &content_text, usage, wants_stream).await;
        }
    }

    let billing_model_id = resolve_video_billing_model_id(&model_id);
    let video_seconds =
        produced_video_seconds(&result.response_json).unwrap_or_else(|| resolve_video_billing_quantity(&request_body, Some(&billing_model_id)));
    let override_rate = resolve_video_pricing_unit_rate_override(&billing_model_id, &request_body).filter(|r| *r != 0.0 && !r.is_nan());
    record_usage(
        &request,
        prompt_tokens as f64 + 500.0,
        TokenUsageOptions {
            model_id: Some(billing_model_id),
            pricing_metric: Some(SpecialPricingMetric::PerImage),
            pricing_quantity: Some(video_seconds),
            pricing_unit_rate_override: override_rate,
            ..Default::default()
        },
    )
    .await;
}

#[cfg(test)]
mod tests;
