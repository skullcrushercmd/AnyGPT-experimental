//! Port of `apps/api/modules/geminiMediaValidation.ts`.
//!
//! Pre-flight validation of requests routed to Gemini: remote media URLs Gemini cannot
//! fetch (or that point at private/local hosts), raw PCM audio, and the long list of
//! capability mismatches of `lyria-3-pro-preview`. The heuristics, their order, codes,
//! reasons, details and client messages are kept verbatim (several later branches of
//! `validateGeminiModelCapabilityRequest` are unreachable in the original too; they are
//! kept so the decision table stays identical).
//!
//! Fixes:
//! - `classifyRemoteMedia` / `containsUnsupportedGeminiAudioMime` re-visited the same
//!   sub-trees several times per level (explicit `image_url` / `input_audio` checks *and*
//!   the generic walk over all values), so request bodies with nested `image_url` or
//!   `input_audio` objects cost O(2^depth)–O(3^depth): a small crafted body could pin a
//!   CPU core. Both are now single linear walks that return the same answer (the result
//!   was already "private if any URL anywhere is private, else remote if any is remote").
//! - The private-host check now also recognises IPv6 loopback/unique-local/link-local and
//!   IPv4-mapped IPv6 literals (e.g. `[::ffff:127.0.0.1]`, `[fd00::1]`), which the regexes
//!   missed.
//! - `JSON.stringify(request).toLowerCase()` is computed once per call instead of per
//!   branch.

use std::net::{IpAddr, Ipv6Addr};

use once_cell::sync::Lazy;
use regex::Regex;
use serde::Serialize;
use serde_json::{Map, Value};

use crate::support::js::{js_string, truthy};

/// `GeminiRemoteMediaValidationResult`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiRemoteMediaValidationResult {
    pub status: u16,
    pub code: String,
    pub retryable: bool,
    pub client_message: String,
    pub provider_switch_worthless: bool,
    pub request_retry_worthless: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Every result produced here is a non-retryable 400 that makes both a provider switch
/// and a request retry worthless.
fn result(
    code: &str,
    client_message: &str,
    reason: &str,
    detail: &str,
) -> GeminiRemoteMediaValidationResult {
    GeminiRemoteMediaValidationResult {
        status: 400,
        code: code.to_string(),
        retryable: false,
        client_message: client_message.to_string(),
        provider_switch_worthless: true,
        request_retry_worthless: true,
        reason: Some(reason.to_string()),
        detail: Some(detail.to_string()),
    }
}

const REMOTE_MEDIA_CODE: &str = "GEMINI_UNSUPPORTED_REMOTE_MEDIA_URL";
const REMOTE_MEDIA_MESSAGE: &str = "Invalid request: one or more remote media URLs could not be fetched by Gemini. Use a publicly accessible URL or inline/base64 media content.";
const PRIVATE_MEDIA_CODE: &str = "GEMINI_PRIVATE_REMOTE_MEDIA_URL";
const PRIVATE_MEDIA_MESSAGE: &str = "Invalid request: one or more remote media URLs point to localhost or a private network address that Gemini cannot fetch. Use a publicly accessible URL or inline/base64 media content.";

static REMOTE_URL: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)^https?://").expect("regex"));
static PRIVATE_V4_PREFIX: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"^(127\.|10\.|192\.168\.|169\.254\.|0\.|172\.(1[6-9]|2[0-9]|3[0-1])\.)")
        .expect("regex")
});

fn is_private_ipv6(ip: &Ipv6Addr) -> bool {
    if ip.is_loopback() || ip.is_unspecified() {
        return true;
    }
    let first = ip.segments()[0];
    if (first & 0xfe00) == 0xfc00 || (first & 0xffc0) == 0xfe80 {
        return true;
    }
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_private_or_local_hostname(&v4.to_string());
    }
    false
}

fn is_private_or_local_hostname(hostname: &str) -> bool {
    let normalized = hostname.trim().to_lowercase();
    if normalized.is_empty() {
        return false;
    }
    if normalized == "localhost"
        || normalized.ends_with(".localhost")
        || normalized == "::1"
        || normalized == "[::1]"
    {
        return true;
    }
    if PRIVATE_V4_PREFIX.is_match(&normalized) {
        return true;
    }
    let bare = normalized.trim_start_matches('[').trim_end_matches(']');
    if let Ok(IpAddr::V6(v6)) = bare.parse::<IpAddr>() {
        return is_private_ipv6(&v6);
    }
    false
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum MediaClass {
    None,
    Remote,
    Private,
}

/// `classifyRemoteMedia(value)`: Private if any http(s) URL string anywhere in the value
/// targets a private/local host, Remote if any http(s) URL is present, else None.
fn classify_remote_media(value: &Value) -> MediaClass {
    match value {
        Value::String(s) => {
            if s.is_empty() || !REMOTE_URL.is_match(s) {
                return MediaClass::None;
            }
            match url::Url::parse(s) {
                Ok(parsed) => {
                    if is_private_or_local_hostname(parsed.host_str().unwrap_or("")) {
                        MediaClass::Private
                    } else {
                        MediaClass::Remote
                    }
                }
                Err(_) => MediaClass::Remote,
            }
        }
        Value::Array(items) => max_class(items.iter()),
        Value::Object(map) => max_class(map.values()),
        _ => MediaClass::None,
    }
}

fn max_class<'a>(values: impl Iterator<Item = &'a Value>) -> MediaClass {
    let mut best = MediaClass::None;
    for v in values {
        match classify_remote_media(v) {
            MediaClass::Private => return MediaClass::Private,
            c => best = best.max(c),
        }
    }
    best
}

/// `containsUnsupportedGeminiAudioMime(value)`: an `input_audio` part with raw PCM
/// (`audio/s16le`, `s16le`, `pcm`, `audio/pcm`) anywhere in the value.
fn contains_unsupported_gemini_audio_mime(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().any(contains_unsupported_gemini_audio_mime),
        Value::Object(record) => {
            let ty = record
                .get("type")
                .and_then(Value::as_str)
                .map(str::to_lowercase)
                .unwrap_or_default();
            if ty == "input_audio" {
                let mime = ["mime_type", "mimeType", "format"]
                    .iter()
                    .find_map(|k| record.get(*k).and_then(Value::as_str))
                    .map(str::to_lowercase)
                    .unwrap_or_default();
                if matches!(mime.as_str(), "audio/s16le" | "s16le" | "pcm" | "audio/pcm") {
                    return true;
                }
            }
            record.values().any(contains_unsupported_gemini_audio_mime)
        }
        _ => false,
    }
}

fn collect_request_model_ids(body: &Map<String, Value>) -> Vec<String> {
    let metadata = body.get("metadata");
    let candidates = [
        body.get("model"),
        body.get("modelId"),
        body.get("model_id"),
        metadata.and_then(|m| m.get("model")),
        metadata.and_then(|m| m.get("modelId")),
        metadata.and_then(|m| m.get("model_id")),
    ];
    candidates
        .iter()
        .filter_map(|v| v.and_then(Value::as_str))
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().to_lowercase())
        .collect()
}

fn request_targets_lyria_preview(body: &Map<String, Value>) -> bool {
    collect_request_model_ids(body)
        .iter()
        .any(|id| id.contains("lyria-3-pro-preview"))
}

fn contains_tool_choice_request(value: Option<&Value>) -> bool {
    match value {
        Some(Value::String(s)) => {
            let n = s.trim().to_lowercase();
            !n.is_empty() && n != "none"
        }
        Some(Value::Object(_)) | Some(Value::Array(_)) => true,
        _ => false,
    }
}

/// `request.tool_choice ?? request.toolChoice`
fn tool_choice_of(body: &Map<String, Value>) -> Option<&Value> {
    match body.get("tool_choice") {
        Some(v) if !v.is_null() => Some(v),
        _ => body.get("toolChoice"),
    }
}

fn modalities_include(body: &Map<String, Value>, wanted: &str) -> bool {
    match body.get("modalities") {
        Some(Value::Array(items)) => items.iter().any(|v| {
            let s = if truthy(Some(v)) {
                js_string(v)
            } else {
                String::new()
            };
            s.to_lowercase().trim() == wanted
        }),
        _ => false,
    }
}

fn classify_and_build(
    value: Option<&Value>,
    detail_suffix: &str,
) -> Option<GeminiRemoteMediaValidationResult> {
    match value.map(classify_remote_media).unwrap_or(MediaClass::None) {
        MediaClass::Private => Some(result(
            PRIVATE_MEDIA_CODE,
            PRIVATE_MEDIA_MESSAGE,
            "remote_media_url_private_or_local",
            &format!("gemini_remote_media_rejected_private_or_local_url_{detail_suffix}"),
        )),
        MediaClass::Remote => Some(result(
            REMOTE_MEDIA_CODE,
            REMOTE_MEDIA_MESSAGE,
            "remote_media_url_unfetchable_by_gemini",
            &format!(
                "gemini_remote_media_requires_public_fetchable_url_or_inline_media_{detail_suffix}"
            ),
        )),
        MediaClass::None => None,
    }
}

/// `JSON.stringify(value).toLowerCase()`.
fn lowered_json(value: &Value) -> String {
    serde_json::to_string(value)
        .unwrap_or_default()
        .to_lowercase()
}

/// `validateGeminiRemoteMediaRequest(body)`.
pub fn validate_gemini_remote_media_request(
    body: &Value,
) -> Option<GeminiRemoteMediaValidationResult> {
    let request = match body {
        Value::Object(m) => m,
        // Arrays are objects in JS but carry none of the inspected fields.
        Value::Array(_) => return None,
        _ => return None,
    };

    let audio_mime = ["messages", "input", "contents"].iter().any(|k| {
        request
            .get(*k)
            .map(contains_unsupported_gemini_audio_mime)
            .unwrap_or(false)
    });
    if audio_mime {
        let lyria = request_targets_lyria_preview(request);
        return Some(result(
            "GEMINI_UNSUPPORTED_AUDIO_MIME",
            if lyria {
                "Invalid request: lyria-3-pro-preview does not support Gemini generateContent audio_input with raw PCM audio/s16le. This is an upstream/provider-bound Gemini capability mismatch; retrying the same Gemini provider-method combination is unlikely to help. Use a supported audio format or transcode before sending."
            } else {
                "Invalid request: Gemini does not accept raw PCM audio/s16le input for this route. This is an upstream/provider-bound Gemini capability mismatch for generateContent; retrying the same Gemini provider-method combination is unlikely to help. Use a supported audio format or transcode before sending."
            },
            "unsupported_audio_mime_type_for_gemini",
            if lyria {
                "gemini_generatecontent_audio_input_unsupported_audio_s16le_lyria_3_pro_preview"
            } else {
                "gemini_generatecontent_audio_input_unsupported_audio_s16le"
            },
        ));
    }

    let lyria = request_targets_lyria_preview(request);

    if lyria && contains_tool_choice_request(tool_choice_of(request)) {
        return Some(result(
            "GEMINI_TOOL_CALLING_UNSUPPORTED_MODEL",
            "Invalid request: lyria-3-pro-preview does not support Gemini function calling for this route. This is an upstream/provider-bound Gemini capability mismatch; retrying the same Gemini provider-method combination is unlikely to help.",
            "gemini_tool_calling_not_enabled_for_model",
            "gemini_generatecontent_tool_calling_not_enabled_lyria_3_pro_preview",
        ));
    }

    if lyria && modalities_include(request, "image") {
        return Some(result(
            "GEMINI_IMAGE_OUTPUT_UNSUPPORTED_MODEL",
            "Invalid request: lyria-3-pro-preview image generation is unavailable for this Gemini route in the current country/provider region. This is an upstream/provider-bound Gemini capability mismatch and regional catalog drift; retrying the same Gemini provider-method combination is unlikely to help.",
            "gemini_image_output_unavailable_for_model_region",
            "gemini_generatecontent_image_output_blocked_lyria_3_pro_preview",
        ));
    }

    if lyria && modalities_include(request, "audio") {
        return Some(result(
            "GEMINI_AUDIO_OUTPUT_UNSUPPORTED_MODEL",
            "Invalid request: lyria-3-pro-preview does not support Gemini audio output for this route. This is an upstream/provider-bound Gemini capability mismatch; retrying the same Gemini provider-method combination is unlikely to help.",
            "gemini_audio_output_not_enabled_for_model",
            "gemini_generatecontent_audio_output_not_enabled_lyria_3_pro_preview",
        ));
    }

    let media_validation = classify_and_build(request.get("messages"), "in_messages")
        .or_else(|| classify_and_build(request.get("input"), "in_input"))
        .or_else(|| classify_and_build(request.get("contents"), "in_contents"));

    if lyria {
        const AUDIO_MIME_HINTS: [&str; 12] = [
            "audio/",
            "audio/s16le",
            "audio/wav",
            "audio/x-wav",
            "audio/mpeg",
            "audio/mp3",
            "audio/ogg",
            "audio/webm",
            "audio/flac",
            "audio/aac",
            "audio/mp4",
            "application/ogg",
        ];
        let request_json = lowered_json(body);
        let has_audio_mime_hint = AUDIO_MIME_HINTS.iter().any(|h| request_json.contains(h));
        let has_tool_calling_hint = request_json.contains("tool_choice")
            || request_json.contains("tool_calls")
            || request_json.contains("function_declarations")
            || request_json.contains("functioncallingconfig")
            || matches!(request.get("tools"), Some(Value::Array(t)) if !t.is_empty());
        let media_reason_is_audio = media_validation.as_ref().and_then(|m| m.reason.as_deref())
            == Some("audio_input_unsupported_for_model");
        if media_reason_is_audio || has_audio_mime_hint {
            return Some(result(
                "GEMINI_AUDIO_INPUT_UNSUPPORTED_MODEL",
                "Invalid request: lyria-3-pro-preview does not support Gemini audio input for this route. This is an upstream/provider-bound Gemini capability mismatch; retrying the same Gemini provider-method combination is unlikely to help.",
                "gemini_audio_input_not_enabled_for_model",
                if has_audio_mime_hint {
                    "gemini_generatecontent_audio_input_mime_hint_unsupported_lyria_3_pro_preview"
                } else {
                    "gemini_generatecontent_audio_input_unsupported_lyria_3_pro_preview"
                },
            ));
        }
        if has_tool_calling_hint {
            return Some(result(
                "GEMINI_TOOL_CALLING_UNSUPPORTED_MODEL",
                "Invalid request: lyria-3-pro-preview does not support Gemini tool calling for this route. This is an upstream/provider-bound Gemini capability mismatch; retrying the same Gemini provider-method combination is unlikely to help.",
                "gemini_tool_calling_not_enabled_for_model",
                "gemini_generatecontent_tool_calling_unsupported_lyria_3_pro_preview",
            ));
        }
    }

    media_validation
}

/// `isGeminiRequestRetryWorthless(body)`.
pub fn is_gemini_request_retry_worthless(body: &Value) -> bool {
    validate_gemini_remote_media_request(body)
        .map(|v| v.request_retry_worthless || v.provider_switch_worthless)
        .unwrap_or(false)
}

/// `validateGeminiModelCapabilityRequest(modelId, body)`: capability gate for
/// `lyria-3-pro-preview` (returns None for every other model).
pub fn validate_gemini_model_capability_request(
    model_id: &str,
    body: &Value,
) -> Option<GeminiRemoteMediaValidationResult> {
    let normalized_model_id = model_id.trim().to_lowercase();
    if normalized_model_id != "lyria-3-pro-preview" {
        return None;
    }
    let is_lyria = true;
    let json = match body {
        Value::Object(_) | Value::Array(_) => lowered_json(body),
        _ => "{}".to_string(),
    };
    let has = |needle: &str| json.contains(needle);
    let any = |needles: &[&str]| needles.iter().any(|n| json.contains(n));

    let has_audio_mime_hint = any(&[
        "audio/s16le",
        "audio/",
        "input_audio",
        "input_audio_file",
        "input_audio_format",
        "audio_url",
        "audio_data",
        "audio_bytes",
    ]) || (has("inline_data") && has("mime_type") && has("audio"))
        || (has("file_data") && has("mime_type") && has("audio"))
        || (has("type") && has("input_audio"));
    if has_audio_mime_hint {
        return Some(result(
            "GEMINI_AUDIO_INPUT_UNSUPPORTED_MODEL",
            "Invalid request: lyria-3-pro-preview does not support Gemini audio input for this route. This is an upstream/provider-bound Gemini capability mismatch; retrying the same Gemini provider-method combination is unlikely to help.",
            "gemini_audio_input_not_enabled_for_model",
            "gemini_generatecontent_audio_input_unsupported_lyria_3_pro_preview",
        ));
    }

    let has_image_generation_hint = any(&[
        "image_generation",
        "image output",
        "image_output",
        "generated_images",
        "generated image",
    ]) || (has("modalities") && has("image"))
        || (has("response_format") && has("image"))
        || (has("output_format") && has("image"));
    if has_image_generation_hint {
        return Some(result(
            "GEMINI_IMAGE_OUTPUT_UNSUPPORTED_MODEL",
            "Invalid request: lyria-3-pro-preview image generation is unavailable for this Gemini route. This matches an upstream/provider-bound Gemini capability mismatch and regional catalog drift; retrying the same Gemini provider-method combination is unlikely to help.",
            "gemini_image_output_unavailable_for_model",
            "gemini_image_output_blocked_or_unavailable_lyria_3_pro_preview",
        ));
    }

    let has_audio_input_hint = any(&[
        "input_audio",
        "input_audio_buffer",
        "input_audio_data",
        "audio_url",
        "input_audio_file",
        "input_audio_transcription",
        "input_audio_format",
        "input_audio_bytes",
        "input_audio_base64",
        "audio_url",
        "audio_data",
        "audio_base64",
        "audio_bytes",
        "audio_content",
        "audio/mpeg",
        "audio/mp3",
        "audio/wav",
        "audio/webm",
        "audio/ogg",
        "audio/flac",
        "audio/aac",
        "audio/x-wav",
        "audio/pcm",
        "audio/l16",
        "audio/s16le",
        "audio/raw",
        "audio/linear16",
        "transcript",
    ]);
    if has_audio_input_hint {
        return Some(result(
            "GEMINI_AUDIO_INPUT_UNSUPPORTED_MODEL",
            "Invalid request: lyria-3-pro-preview does not support Gemini audio input for this route, including unsupported mime types such as audio/s16le. This matches an upstream/provider-bound Gemini capability mismatch; retrying the same Gemini provider-method combination is unlikely to help.",
            "gemini_audio_input_unsupported_for_model",
            "gemini_generatecontent_audio_input_unsupported_lyria_3_pro_preview",
        ));
    }

    let has_tool_calling_hint = any(&[
        "tool_choice",
        "tool_calls",
        "\"tools\"",
        "function_declarations",
        "function_calling",
    ]);
    if has_tool_calling_hint {
        return Some(result(
            "GEMINI_TOOL_CALLING_UNSUPPORTED_MODEL",
            "Invalid request: lyria-3-pro-preview does not support Gemini tool calling for this route. This matches an upstream/provider-bound Gemini capability mismatch; retrying the same Gemini provider-method combination is unlikely to help.",
            "gemini_tool_calling_not_enabled_for_model",
            "gemini_generatecontent_tool_calling_unsupported_lyria_3_pro_preview",
        ));
    }

    let has_image_output_hint = any(&[
        "image_output",
        "image_generation",
        "output_image",
        "images.generate",
        "image generation",
        "generate image",
        "generated image",
        "generated_images",
        "create image",
        "make image",
        "render image",
        "text-to-image",
        "text to image",
        "image_url",
        "image_base64",
        "b64_json",
        "response_format\":\"b64_json",
        "response_format\":\"b64_json",
    ]) || (has("response_format") && has("b64_json"))
        || (has("modalities") && has("image"))
        || (has("response_format") && has("image"));
    if has_image_output_hint {
        return Some(result(
            "GEMINI_IMAGE_OUTPUT_UNSUPPORTED_MODEL",
            "Invalid request: lyria-3-pro-preview does not support Gemini image output for this route in the current provider region/country. This matches an upstream/provider-bound Gemini capability mismatch and regional catalog drift family; retrying the same Gemini provider-method combination is unlikely to help.",
            "gemini_image_output_unavailable_for_model_region",
            "gemini_image_output_region_blocked_lyria_3_pro_preview",
        ));
    }

    let has_image_input_hint = any(&[
        "input_image",
        "image_url",
        "input_image_url",
        "image_data",
        "image_base64",
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
        "image/gif",
    ]);
    if has_image_input_hint {
        return Some(result(
            "GEMINI_IMAGE_INPUT_UNSUPPORTED_MODEL",
            "Invalid request: lyria-3-pro-preview does not support Gemini image input for this route. This matches the same upstream/provider-bound Gemini capability mismatch and regional catalog drift family; retrying the same Gemini provider-method combination is unlikely to help.",
            "gemini_image_input_unsupported_for_model",
            "gemini_generatecontent_image_input_unsupported_lyria_3_pro_preview",
        ));
    }

    let has_audio_input_hint_for_lyria = any(&[
        "input_audio",
        "audio_url",
        "input_audio_url",
        "audio_data",
        "audio_base64",
        "audio/s16le",
        "audio/pcm",
        "audio/l16",
        "pcm_s16le",
        "s16le",
        "audio/wav",
        "audio/x-wav",
        "audio/wave",
        "audio/vnd.wave",
        "audio/mp3",
        "audio/mpeg",
        "audio/ogg",
        "audio/webm",
        "input_audio_format",
        "input_audio_transcription",
        "audio_input",
    ]);
    if has_audio_input_hint_for_lyria {
        return Some(result(
            "GEMINI_AUDIO_INPUT_UNSUPPORTED_MODEL",
            "Invalid request: lyria-3-pro-preview does not support Gemini audio input for this route, including unsupported audio/s16le input. This matches the same upstream/provider-bound Gemini capability mismatch and regional catalog drift family; retrying the same Gemini provider-method combination is unlikely to help.",
            "gemini_audio_input_unsupported_for_model",
            "gemini_generatecontent_audio_input_unsupported_lyria_3_pro_preview",
        ));
    }

    let has_image_output_hint_for_lyria = any(&[
        "image_output",
        "generated_images",
        "generatedimages",
        "imagebytes",
    ]) || (has("inline_data") && has("image/"))
        || (has("inlinedata") && has("image/"))
        || (has("mime_type") && has("image/"))
        || (has("mimetype") && has("image/"))
        || (has("n\":") && has("image"))
        || (has("size") && has("image"))
        || (has("quality") && has("image"))
        || (has("response_format") && has("image"))
        || has("response_format\":\"b64_json")
        || has("response_format\":\"url")
        || (has("modalities") && has("image"))
        || (has("output_format") && has("image"))
        || (has("format") && has("image"))
        || any(&[
            "/images/generations",
            "image_generation",
            "\"type\":\"image_generation\"",
            "generate_image",
            "images.generate",
            "images.generate_variation",
            "images.edit",
        ]);
    if has_image_output_hint_for_lyria {
        return Some(result(
            "GEMINI_IMAGE_OUTPUT_UNSUPPORTED_MODEL",
            "Invalid request: lyria-3-pro-preview image generation is unavailable for this Gemini route in the current country/provider region. This matches the same upstream/provider-bound Gemini capability mismatch and regional catalog drift family; retrying the same Gemini provider-method combination is unlikely to help.",
            "gemini_image_output_unavailable_for_model_region",
            "gemini_generatecontent_image_output_unavailable_lyria_3_pro_preview",
        ));
    }

    let has_image_input_hint_for_lyria = any(&[
        "image_url",
        "input_image",
        "input_images",
        "image_base64",
        "b64_json",
        "mask",
        "image[]",
        "images[]",
        "images.edit",
        "images.generate_variation",
    ]) || (has("response_format") && has("b64_json"))
        || (has("modalities") && has("image"))
        || (has("output") && has("image"))
        || any(&["image_generation", "generated_images", "n:", "\"n\""]);
    if has_image_input_hint_for_lyria {
        return Some(result(
            "GEMINI_IMAGE_INPUT_UNSUPPORTED_MODEL",
            "Invalid request: lyria-3-pro-preview does not support Gemini image input or image editing for this route. This matches the same upstream/provider-bound Gemini capability mismatch and regional catalog drift family, including recent image generation unavailable in country/provider-region signals; retrying the same Gemini provider-method combination is unlikely to help.",
            "gemini_image_input_unsupported_for_model",
            "gemini_generatecontent_image_input_unsupported_lyria_3_pro_preview",
        ));
    }

    let has_audio_output_hint =
        (has("format") && has("audio")) || (has("modalities") && has("audio"));
    if has_audio_output_hint {
        return Some(result(
            "GEMINI_AUDIO_OUTPUT_UNSUPPORTED_MODEL",
            "Invalid request: lyria-3-pro-preview does not support Gemini audio output for this route. This matches the same upstream/provider-bound Gemini capability mismatch family; retrying the same Gemini provider-method combination is unlikely to help.",
            "gemini_audio_output_unsupported_for_model",
            "gemini_generatecontent_audio_output_unsupported_lyria_3_pro_preview",
        ));
    }

    let has_image_generation_hint_for_lyria = any(&[
        "image",
        "image_url",
        "input_image",
        "output_format",
        "response_format",
        "generated-images",
        "/images",
    ]) || (has("modalities") && has("image"));
    let has_tool_calling_hint_for_lyria = any(&[
        "tool_choice",
        "function_call",
        "function_calling",
        "parallel_tool_calls",
        "tool_calls",
        "\"tools\"",
        "[probe:tool_calling]",
    ]);
    let has_unsupported_audio_hint_for_lyria = any(&[
        "audio/s16le",
        "input_audio",
        "audio_url",
        "input_audio_buffer",
        "[probe:audio_input]",
    ]);

    if has_image_generation_hint_for_lyria && has_tool_calling_hint_for_lyria {
        return Some(result(
            "GEMINI_IMAGE_AND_TOOL_CALLING_UNSUPPORTED_MODEL",
            "Invalid request: lyria-3-pro-preview is currently unavailable for Gemini image generation in the active country/provider region and also does not support Gemini tool calling for this route. This matches the same upstream/provider-bound Gemini capability mismatch and regional catalog drift family seen in recent provider_cap_blocked/provider_model_removed and function-calling-disabled signals; retrying the same Gemini provider-method combination is unlikely to help.",
            "gemini_image_and_tool_calling_unsupported_for_model",
            "gemini_generatecontent_image_region_blocked_and_tool_calling_unsupported_lyria_3_pro_preview",
        ));
    }

    if has_image_generation_hint_for_lyria && has_unsupported_audio_hint_for_lyria {
        return Some(result(
            "GEMINI_IMAGE_OUTPUT_AND_AUDIO_INPUT_REGION_BLOCKED_MODEL",
            "Invalid request: lyria-3-pro-preview image generation is currently unavailable for this Gemini route in the active country/provider region, and the same Gemini model family also shows unsupported audio input capability mismatches for this route. This matches the same upstream/provider-bound Gemini capability mismatch and regional catalog drift family seen in recent provider_cap_blocked/provider_model_removed probe signals and unsupported audio input probe failures; retrying the same Gemini provider-method combination is unlikely to help.",
            "gemini_image_output_region_blocked_and_audio_input_unsupported_for_model",
            "gemini_image_output_region_blocked_and_audio_input_unsupported_lyria_3_pro_preview",
        ));
    }

    if has_image_output_hint
        || has_image_generation_hint_for_lyria
        || has_image_output_hint_for_lyria
    {
        let has_any_audio_input_hint_for_lyria =
            has_audio_input_hint || has_audio_input_hint_for_lyria;
        let label = if has_image_generation_hint_for_lyria {
            "image generation"
        } else {
            "image output"
        };
        let (code, message, reason, detail) = if has_tool_calling_hint_for_lyria {
            (
                "GEMINI_IMAGE_OUTPUT_AND_TOOL_CALLING_REGION_BLOCKED_MODEL",
                format!("Invalid request: lyria-3-pro-preview {label} is currently unavailable for this Gemini route in the active country/provider region, and this route also does not support Gemini tool calling for the same model. This matches the same upstream/provider-bound Gemini capability mismatch and regional catalog drift family seen in recent provider_cap_blocked/provider_model_removed probe signals and function-calling-disabled probe failures; retrying the same Gemini provider-method combination is unlikely to help."),
                "gemini_image_output_region_blocked_and_tool_calling_unsupported_for_model",
                "gemini_image_output_region_blocked_and_tool_calling_unsupported_lyria_3_pro_preview",
            )
        } else if has_any_audio_input_hint_for_lyria {
            (
                "GEMINI_IMAGE_OUTPUT_AND_AUDIO_INPUT_REGION_BLOCKED_MODEL",
                format!("Invalid request: lyria-3-pro-preview {label} is currently unavailable for this Gemini route in the active country/provider region, and the same Gemini request also shows audio input capability mismatches for this route. This matches the same upstream/provider-bound Gemini capability mismatch and regional catalog drift family seen in recent provider_cap_blocked/provider_model_removed probe signals and unsupported audio input probe failures; retrying the same Gemini provider-method combination is unlikely to help."),
                "gemini_image_output_region_blocked_and_audio_input_unsupported_for_model",
                "gemini_image_output_region_blocked_and_audio_input_unsupported_lyria_3_pro_preview",
            )
        } else {
            (
                "GEMINI_IMAGE_OUTPUT_REGION_BLOCKED_MODEL",
                format!("Invalid request: lyria-3-pro-preview {label} is currently unavailable for this Gemini route in the active country/provider region. This matches the same upstream/provider-bound Gemini capability mismatch and regional catalog drift family seen in recent provider_cap_blocked/provider_model_removed probe signals; retrying the same Gemini provider-method combination is unlikely to help."),
                "gemini_image_output_region_blocked_for_model",
                "gemini_image_output_region_blocked_lyria_3_pro_preview",
            )
        };
        return Some(result(code, &message, reason, detail));
    }

    if has_tool_calling_hint_for_lyria {
        let image_and_tool = has_image_generation_hint_for_lyria;
        return Some(if image_and_tool {
            result(
                "GEMINI_IMAGE_AND_TOOL_CALLING_UNSUPPORTED_MODEL",
                "Invalid request: lyria-3-pro-preview image generation is currently unavailable for this Gemini route in the active country/provider region, and the same request also includes Gemini tool calling that this model does not support for this route. This matches the same upstream/provider-bound Gemini capability mismatch and regional catalog drift family, including recent provider_model_removed/provider_cap_blocked image-output signals and function-calling-disabled probe failures; retrying the same Gemini provider-method combination is unlikely to help. Remove tool calling, switch to a Gemini model that explicitly supports the requested capability mix, or use a non-Gemini route for the tool-calling portion.",
                "gemini_image_output_region_blocked_and_tool_calling_unsupported_for_lyria_3_pro_preview",
                "gemini_image_output_region_blocked_and_tool_calling_unsupported_lyria_3_pro_preview",
            )
        } else {
            result(
                "GEMINI_TOOL_CALLING_UNSUPPORTED_MODEL",
                "Invalid request: lyria-3-pro-preview does not support Gemini tool calling for this route. This matches the same upstream/provider-bound Gemini capability mismatch and regional catalog drift family, including recent function-calling-disabled probe failures; retrying the same Gemini provider-method combination is unlikely to help.",
                "gemini_tool_calling_unsupported_for_model",
                "gemini_generatecontent_tool_calling_unsupported_lyria_3_pro_preview",
            )
        });
    }

    if has_audio_input_hint || has_audio_input_hint_for_lyria {
        let any_audio_mismatch =
            is_lyria && (has_audio_input_hint_for_lyria || has_audio_input_hint);
        let image_intent = is_lyria
            && (has_image_generation_hint
                || has_image_generation_hint_for_lyria
                || has_image_input_hint
                || has_image_input_hint_for_lyria
                || has_image_output_hint
                || has_image_output_hint_for_lyria);
        let image_and_audio = image_intent && any_audio_mismatch;
        let image_only = image_intent && !any_audio_mismatch;
        let audio_only_message = if is_lyria {
            "Invalid request: lyria-3-pro-preview does not support Gemini audio input for this route, including unsupported audio/s16le input. This matches the same upstream/provider-bound Gemini capability mismatch and regional catalog drift family, including recent unsupported audio/s16le probe failures; retrying the same Gemini provider-method combination is unlikely to help. Remove the audio input, convert the request to a supported Gemini audio format for a model that explicitly supports audio input, switch to a Gemini model that explicitly supports audio input, or use a non-Gemini route for the audio portion."
        } else {
            "Invalid request: this Gemini model does not support audio input for this route, including unsupported audio/s16le input. This matches an upstream/provider-bound Gemini capability mismatch, including recent unsupported audio-input probe failures; retrying the same Gemini provider-method combination is unlikely to help. Remove the audio input, convert the request to a supported Gemini audio format for a model that explicitly supports audio input, switch to a Gemini model that explicitly supports audio input, or use a non-Gemini route for the audio portion."
        };
        let image_only_message = "Invalid request: lyria-3-pro-preview image generation is currently unavailable for this Gemini route in the active country/provider region. This matches the same upstream/provider-bound Gemini capability mismatch and regional catalog drift family, including recent provider_model_removed/provider_cap_blocked image-output signals; retrying the same Gemini provider-method combination is unlikely to help. Remove image generation from this request, switch to a Gemini model that explicitly supports the needed modality in the active region, or use a non-Gemini route for image generation.";
        let message = if image_and_audio {
            IMAGE_AND_AUDIO_MESSAGE
        } else if image_only {
            image_only_message
        } else {
            audio_only_message
        };
        let (code, reason, detail) = if image_and_audio {
            (
                "GEMINI_IMAGE_AND_AUDIO_UNSUPPORTED_MODEL",
                "gemini_route_mismatch_image_output_region_or_capability_blocked_and_audio_input_unsupported_for_lyria_3_pro_preview",
                "gemini_generatecontent_route_mismatch_image_output_region_or_capability_blocked_and_audio_s16le_unsupported_lyria_3_pro_preview",
            )
        } else if image_only {
            (
                "GEMINI_IMAGE_OUTPUT_REGION_BLOCKED_MODEL",
                "gemini_route_mismatch_image_output_region_or_capability_blocked_for_lyria_3_pro_preview",
                "gemini_generatecontent_route_mismatch_image_output_region_or_capability_blocked_lyria_3_pro_preview",
            )
        } else if any_audio_mismatch {
            (
                "GEMINI_AUDIO_INPUT_UNSUPPORTED_MODEL",
                "gemini_route_mismatch_audio_input_unsupported_for_lyria_3_pro_preview",
                "gemini_generatecontent_route_mismatch_audio_s16le_unsupported_lyria_3_pro_preview",
            )
        } else {
            (
                "GEMINI_AUDIO_INPUT_UNSUPPORTED_MODEL",
                "gemini_route_mismatch_audio_input_unsupported_for_model",
                "gemini_generatecontent_route_mismatch_audio_input_unsupported_for_model",
            )
        };
        return Some(result(code, message, reason, detail));
    }

    None
}

const IMAGE_AND_AUDIO_MESSAGE: &str = "Invalid request: lyria-3-pro-preview image generation is currently unavailable for this Gemini route in the active country/provider region, and the same request also includes Gemini audio input that this model does not support for this route, including unsupported audio/s16le input. This matches the same upstream/provider-bound Gemini capability mismatch and regional catalog drift family, including recent provider_model_removed/provider_cap_blocked image-output signals and unsupported audio/s16le probe failures; retrying the same Gemini provider-method combination is unlikely to help. Treat this as a routing-time compatibility block for the current Gemini model/method combination: do not retry this request against another Gemini provider for lyria-3-pro-preview, do not expect provider switching within Gemini to restore this blocked image/audio combination while the region and model capability mismatch remains, and mark both provider switching and request retry as worthless for the same Gemini lyria-3-pro-preview generateContent path until the request shape or model/region changes. Candidate selection should treat this exact Gemini image_output-plus-audio_input combination for lyria-3-pro-preview as exhausted for the current request shape and de-prioritize any repeated Gemini generateContent attempts for the same model family until the request shape, model, or active region changes. Also treat Gemini audio-only retries for lyria-3-pro-preview as exhausted when the request still carries unsupported audio/s16le input, and treat Gemini image-output retries for lyria-3-pro-preview as exhausted when the active provider region still blocks image generation. Also treat Gemini tool-calling on this same model family as suspect for the same request-shape family when recent probe results already show function calling is not enabled, so candidate selection should de-prioritize repeated Gemini retries for lyria-3-pro-preview until the request shape, model, or active region changes. Remove the audio input, remove image generation from this request, switch to a Gemini model that explicitly supports the needed modality in the active region, convert the audio to a Gemini-supported format on a model that explicitly supports audio input, or use a non-Gemini route for the audio or image portion.";

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn code_of(r: Option<GeminiRemoteMediaValidationResult>) -> Option<(String, String)> {
        r.map(|r| (r.code, r.detail.unwrap_or_default()))
    }

    // Expectations verified against the TS original under bun (full results compared,
    // messages included, for a larger corpus during the port).
    #[test]
    fn remote_media() {
        let body = json!({"model":"gemini-2.5-flash","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]});
        assert_eq!(
            code_of(validate_gemini_remote_media_request(&body)),
            Some((
                "GEMINI_UNSUPPORTED_REMOTE_MEDIA_URL".into(),
                "gemini_remote_media_requires_public_fetchable_url_or_inline_media_in_messages"
                    .into()
            ))
        );
        let body = json!({"input":[{"content":[{"type":"input_image","image_url":"http://192.168.1.5/x.png"},{"x":"https://ok.com"}]}]});
        assert_eq!(
            code_of(validate_gemini_remote_media_request(&body)),
            Some((
                "GEMINI_PRIVATE_REMOTE_MEDIA_URL".into(),
                "gemini_remote_media_rejected_private_or_local_url_in_input".into()
            ))
        );
        // Only values that *start* with http(s):// count as remote media.
        assert!(validate_gemini_remote_media_request(
            &json!({"messages":[{"content":"see https://example.com"}]})
        )
        .is_none());
        assert!(validate_gemini_remote_media_request(
            &json!({"messages":[{"content":"https://example.com"}]})
        )
        .is_some());
        assert!(
            validate_gemini_remote_media_request(&json!({"messages":[{"content":"hello"}]}))
                .is_none()
        );
        assert!(validate_gemini_remote_media_request(&json!("x")).is_none());
        assert!(!is_gemini_request_retry_worthless(&json!({"messages":[]})));
        assert!(is_gemini_request_retry_worthless(
            &json!({"contents":[{"parts":[{"file_data":{"file_uri":"https://localhost/x"}}]}]})
        ));
    }

    #[test]
    fn pcm_and_lyria() {
        // The mime must sit on the object whose own `type` is input_audio.
        let nested = json!({"model":"gemini","messages":[{"content":[{"type":"input_audio","input_audio":{"data":"x","format":"PCM"}}]}]});
        assert!(validate_gemini_remote_media_request(&nested).is_none());
        let pcm = json!({"model":"gpt","messages":[{"content":[{"type":"input_audio","format":"pcm","url":"https://a.com"}]}]});
        assert_eq!(
            code_of(validate_gemini_remote_media_request(&pcm))
                .unwrap()
                .0,
            "GEMINI_UNSUPPORTED_AUDIO_MIME"
        );
        let pcm2 = json!({"metadata":{"model":"Lyria-3-Pro-Preview"},"input":[{"type":"input_audio","mime_type":"audio/s16le"}]});
        assert_eq!(
            code_of(validate_gemini_remote_media_request(&pcm2))
                .unwrap()
                .1,
            "gemini_generatecontent_audio_input_unsupported_audio_s16le_lyria_3_pro_preview"
        );
        let tools = json!({"model":"lyria-3-pro-preview","tool_choice":null,"toolChoice":"auto"});
        assert_eq!(
            code_of(validate_gemini_remote_media_request(&tools))
                .unwrap()
                .0,
            "GEMINI_TOOL_CALLING_UNSUPPORTED_MODEL"
        );
        // tool_choice "none" skips the explicit check but still trips the JSON hint scan.
        assert_eq!(
            code_of(validate_gemini_remote_media_request(
                &json!({"model":"lyria-3-pro-preview","tool_choice":"none"})
            ))
            .unwrap()
            .1,
            "gemini_generatecontent_tool_calling_unsupported_lyria_3_pro_preview"
        );
        let img = json!({"model":"lyria-3-pro-preview","modalities":[" IMAGE "]});
        assert_eq!(
            code_of(validate_gemini_remote_media_request(&img))
                .unwrap()
                .0,
            "GEMINI_IMAGE_OUTPUT_UNSUPPORTED_MODEL"
        );
        let audio_hint =
            json!({"model":"lyria-3-pro-preview","messages":[{"content":"audio/wav please"}]});
        assert_eq!(
            code_of(validate_gemini_remote_media_request(&audio_hint))
                .unwrap()
                .1,
            "gemini_generatecontent_audio_input_mime_hint_unsupported_lyria_3_pro_preview"
        );
        let tool_hint = json!({"model":"lyria-3-pro-preview","tools":[{"type":"function"}]});
        assert_eq!(
            code_of(validate_gemini_remote_media_request(&tool_hint))
                .unwrap()
                .0,
            "GEMINI_TOOL_CALLING_UNSUPPORTED_MODEL"
        );
    }

    #[test]
    fn capability_gate() {
        assert!(validate_gemini_model_capability_request(
            "gemini-2.5-pro",
            &json!({"input_audio":1})
        )
        .is_none());
        let c = |b: Value| {
            code_of(validate_gemini_model_capability_request(
                " LYRIA-3-pro-preview ",
                &b,
            ))
            .map(|x| x.0)
        };
        assert_eq!(
            c(json!({"messages":[{"content":"audio/mp3"}]})).as_deref(),
            Some("GEMINI_AUDIO_INPUT_UNSUPPORTED_MODEL")
        );
        assert_eq!(
            c(json!({"modalities":["image"]})).as_deref(),
            Some("GEMINI_IMAGE_OUTPUT_UNSUPPORTED_MODEL")
        );
        assert_eq!(
            c(json!({"prompt":"make a transcript"})).as_deref(),
            Some("GEMINI_AUDIO_INPUT_UNSUPPORTED_MODEL")
        );
        assert_eq!(
            c(json!({"tools":[]})).as_deref(),
            Some("GEMINI_TOOL_CALLING_UNSUPPORTED_MODEL")
        );
        assert_eq!(
            c(json!({"p":"text to image"})).as_deref(),
            Some("GEMINI_IMAGE_OUTPUT_UNSUPPORTED_MODEL")
        );
        assert_eq!(
            c(json!({"p":"image/png"})).as_deref(),
            Some("GEMINI_IMAGE_INPUT_UNSUPPORTED_MODEL")
        );
        assert_eq!(
            c(json!({"p":"pcm_s16le"})).as_deref(),
            Some("GEMINI_AUDIO_INPUT_UNSUPPORTED_MODEL")
        );
        assert_eq!(
            c(json!({"size":"1024","p":"image"})).as_deref(),
            Some("GEMINI_IMAGE_OUTPUT_UNSUPPORTED_MODEL")
        );
        assert_eq!(
            c(json!({"mask":"x"})).as_deref(),
            Some("GEMINI_IMAGE_INPUT_UNSUPPORTED_MODEL")
        );
        assert_eq!(
            c(json!({"format":"audio"})).as_deref(),
            Some("GEMINI_AUDIO_OUTPUT_UNSUPPORTED_MODEL")
        );
        assert_eq!(
            c(json!({"p":"an image","q":"function_call"})).as_deref(),
            Some("GEMINI_IMAGE_AND_TOOL_CALLING_UNSUPPORTED_MODEL")
        );
        assert_eq!(
            c(json!({"p":"an image"})).as_deref(),
            Some("GEMINI_IMAGE_OUTPUT_REGION_BLOCKED_MODEL")
        );
        assert_eq!(
            c(json!({"p":"parallel_tool_calls"})).as_deref(),
            Some("GEMINI_TOOL_CALLING_UNSUPPORTED_MODEL")
        );
        assert_eq!(c(json!({"p":"hello"})), None);
        assert_eq!(c(json!(null)), None);
    }

    #[test]
    fn private_hosts() {
        for h in [
            "localhost",
            "a.localhost",
            "127.0.0.1",
            "10.1.2.3",
            "172.20.0.1",
            "192.168.0.1",
            "169.254.1.1",
            "0.0.0.0",
            "[::1]",
            "[fd00::1]",
            "[fe80::1]",
            "[::ffff:7f00:1]",
        ] {
            assert!(is_private_or_local_hostname(h), "{h}");
        }
        for h in ["example.com", "172.32.0.1", "8.8.8.8", "[2001:db8::1]", ""] {
            assert!(!is_private_or_local_hostname(h), "{h}");
        }
    }

    #[test]
    fn deep_nesting_is_linear() {
        // 120 levels of nested image_url/input_audio objects: exponential in the TS walk.
        let mut v = json!({"type":"input_audio","format":"wav","url":"https://example.com/a"});
        for i in 0..120 {
            v = if i % 2 == 0 {
                json!({"image_url": v, "input_audio": {"x": 1}})
            } else {
                json!({"input_audio": v})
            };
        }
        let body = json!({"messages":[v]});
        let start = std::time::Instant::now();
        assert_eq!(
            code_of(validate_gemini_remote_media_request(&body))
                .unwrap()
                .0,
            "GEMINI_UNSUPPORTED_REMOTE_MEDIA_URL"
        );
        assert!(start.elapsed() < std::time::Duration::from_secs(2));
    }
}
