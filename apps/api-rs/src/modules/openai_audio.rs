//! Port of `apps/api/modules/openaiAudio.ts`.
//!
//! Forwards OpenAI-style text-to-speech (`POST {base}/v1/audio/speech`, JSON) and
//! speech-to-text (`POST {base}/v1/audio/transcriptions`, multipart) requests to an
//! OpenAI provider key picked by [`pick_openai_provider_key`], writes the upstream
//! answer to the client through the compat [`Response`] and bills the user afterwards.
//! The provider key only travels in the `Authorization` header (reqwest drops it on a
//! redirect to another host).
//!
//! The multi-provider failover, voice/model listings, Gemini TTS routing and provider
//! failure signals of `/v1/audio/*` live in the OpenAI routes (`routes/openai.ts`), which
//! only use [`AUDIO_CONTENT_TYPES`] from this module.
//!
//! Fixes vs. the TS:
//! - Non-streamed TTS audio is streamed to the client as it arrives instead of being
//!   buffered whole (`arrayBuffer()` then `end()`); bytes and headers are the same
//!   (an upstream `Content-Length` is forwarded; bodies of unknown length over 1 MiB go
//!   out chunked).
//! - Only the time to response headers was bounded (fetch timeout); bodies now also have
//!   an idle timeout (the upstream timeout between chunks), and the transcription body
//!   is capped at `PROVIDER_MAX_RESPONSE_BYTES` (default 64 MiB). Upstream error bodies
//!   copied into responses are capped at 64 KiB and have the provider key redacted.
//! - `AUDIO_CONTENT_TYPES[format]` was a plain object lookup, so formats such as
//!   `constructor` or `toString` produced a function as the `Content-Type`; only the six
//!   real formats match now ([`audio_content_type`]).
//! - When the client disconnects during streamed TTS the upstream read stops (the TS
//!   kept reading into a closed response); the request is still billed, like the TS.
//! - A broken upstream body after the headers fails the call (like the TS throw), but the
//!   client response is ended instead of being left open.

use bytes::Bytes;
use serde_json::{json, Map, Value};

use crate::modules::gemini_video::{forward_media_body, ForwardOutcome};
use crate::modules::http::http_client;
use crate::modules::media_parsing::{normalize_input_audio, NormalizedAudio};
use crate::modules::openai_provider_selection::{enforce_model_capabilities, pick_openai_provider_key, ProviderKey};
use crate::modules::user_data::{update_user_token_usage, TokenUsageOptions};
use crate::providers::gemini::upstream::{
    next_chunk, read_body_limited, read_error_text, redact_secret, send_with_header_timeout, status_text, SendError,
    MAX_RESPONSE_BYTES,
};
use crate::support::compat::Response;
use crate::support::js::{js_number_to_string, now_iso};

/// `AUDIO_CONTENT_TYPES`: TTS `response_format` -> `Content-Type` (in TS key order).
pub const AUDIO_CONTENT_TYPES: [(&str, &str); 6] = [
    ("mp3", "audio/mpeg"),
    ("opus", "audio/opus"),
    ("aac", "audio/aac"),
    ("flac", "audio/flac"),
    ("wav", "audio/wav"),
    ("pcm", "audio/pcm"),
];

/// `AUDIO_CONTENT_TYPES[format]` (exact, case-sensitive key match like the TS lookup).
pub fn audio_content_type(format: &str) -> Option<&'static str> {
    AUDIO_CONTENT_TYPES.iter().find(|(k, _)| *k == format).map(|(_, v)| *v)
}

/// Options of [`forward_tts_to_openai`] (the TS options object).
#[derive(Clone, Copy)]
pub struct TtsForwardOptions<'a> {
    pub model_id: &'a str,
    pub input: &'a str,
    pub voice: Option<&'a str>,
    pub response_format: Option<&'a str>,
    pub speed: Option<f64>,
    pub stream: Option<bool>,
    pub user_api_key: &'a str,
    pub response: &'a Response,
    pub upstream_timeout_ms: u64,
}

/// `{ data, format }` of an STT request.
#[derive(Debug, Clone, Copy)]
pub struct SttAudio<'a> {
    pub data: &'a str,
    pub format: &'a str,
}

/// Options of [`forward_stt_to_openai`] (the TS options object).
#[derive(Clone, Copy)]
pub struct SttForwardOptions<'a> {
    pub model_id: &'a str,
    pub audio: SttAudio<'a>,
    pub language: Option<&'a str>,
    pub prompt: Option<&'a str>,
    pub temperature: Option<f64>,
    pub response_format: Option<&'a str>,
    pub user_api_key: &'a str,
    pub response: &'a Response,
    pub upstream_timeout_ms: u64,
}

fn error_json(response: &Response, status: u16, message: &str) {
    if !response.completed() {
        response.status(status).json(json!({ "error": message, "timestamp": now_iso() }));
    }
}

fn send_error_to_anyhow(e: SendError) -> anyhow::Error {
    match e {
        SendError::Timeout(ms) => anyhow::anyhow!("Request timed out after {ms}ms"),
        SendError::Transport(m) => anyhow::anyhow!(m),
    }
}

/// A JSON number as `JSON.stringify` writes it (integral values without `.0`,
/// non-finite values as `null`).
fn js_json_number(n: f64) -> Value {
    if !n.is_finite() {
        return Value::Null;
    }
    if n.fract() == 0.0 && n.abs() < 9.0e15 {
        return Value::from(n as i64);
    }
    serde_json::Number::from_f64(n).map(Value::Number).unwrap_or(Value::Null)
}

/// The JSON body sent to `/v1/audio/speech` (`speed` omitted when unset).
pub fn build_tts_request_body(
    model_id: &str,
    input: &str,
    voice: Option<&str>,
    response_format: Option<&str>,
    speed: Option<f64>,
    stream: Option<bool>,
) -> Value {
    let mut body = Map::new();
    body.insert("model".into(), model_id.into());
    body.insert("input".into(), input.into());
    body.insert("voice".into(), voice.filter(|v| !v.is_empty()).unwrap_or("alloy").into());
    body.insert("response_format".into(), response_format.filter(|v| !v.is_empty()).unwrap_or("mp3").into());
    if let Some(s) = speed {
        body.insert("speed".into(), js_json_number(s));
    }
    body.insert("stream".into(), stream.unwrap_or(false).into());
    Value::Object(body)
}

/// `Math.ceil(input.length / 4)` (JS string length in UTF-16 code units).
pub fn tts_billed_tokens(input: &str) -> f64 {
    (input.encode_utf16().count() as f64 / 4.0).ceil()
}

/// `forwardTtsToOpenAI(options)`: validate, pick a provider key, forward the speech
/// request and bill `ceil(input.length / 4)` tokens once the audio was sent.
pub async fn forward_tts_to_openai(options: TtsForwardOptions<'_>) -> anyhow::Result<()> {
    let response = options.response;
    if options.input.is_empty() {
        error_json(response, 400, "Bad Request: input is required for TTS");
        return Ok(());
    }
    let caps = ["audio_output".to_string()];
    if !enforce_model_capabilities(options.model_id, &caps, response).await {
        return Ok(());
    }
    let Some(provider) = pick_openai_provider_key(options.model_id, &caps).await else {
        error_json(response, 503, "No available provider for TTS");
        return Ok(());
    };
    if forward_tts_with_provider(&provider, &options).await? {
        update_user_token_usage(tts_billed_tokens(options.input), options.user_api_key, TokenUsageOptions::default()).await?;
    }
    Ok(())
}

/// The forwarding half of [`forward_tts_to_openai`] for an already picked provider key.
/// Returns `true` when the audio was sent (the caller bills), `false` when an upstream
/// error was relayed to the client.
pub async fn forward_tts_with_provider(provider: &ProviderKey, options: &TtsForwardOptions<'_>) -> anyhow::Result<bool> {
    let response = options.response;
    let body = build_tts_request_body(options.model_id, options.input, options.voice, options.response_format, options.speed, options.stream);
    let req = http_client()
        .post(format!("{}/v1/audio/speech", provider.base_url))
        .header("Content-Type", "application/json")
        .header("Authorization", format!("Bearer {}", provider.api_key))
        .body(serde_json::to_vec(&body)?);
    let upstream = send_with_header_timeout(req, options.upstream_timeout_ms).await.map_err(send_error_to_anyhow)?;

    let status = upstream.status();
    if !status.is_success() {
        let mut text = read_error_text(upstream, options.upstream_timeout_ms).await;
        if text.is_empty() {
            text = status_text(status).to_string();
        }
        let text = redact_secret(&text, &provider.api_key);
        error_json(response, status.as_u16(), &format!("TTS upstream error: {text}"));
        return Ok(false);
    }

    let upstream_content_type = upstream
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let format = options.response_format.filter(|f| !f.is_empty()).unwrap_or("mp3").to_lowercase();
    let content_type = upstream_content_type.unwrap_or_else(|| audio_content_type(&format).unwrap_or("audio/mpeg").to_string());
    response.set_header("Content-Type", &content_type);

    let outcome = if options.stream.unwrap_or(false) {
        stream_chunks(upstream, response, options.upstream_timeout_ms).await?
    } else {
        forward_media_body(upstream, response, options.upstream_timeout_ms).await?
    };
    if outcome == ForwardOutcome::UpstreamFailed {
        anyhow::bail!("TTS upstream body failed after the response started");
    }
    Ok(true)
}

/// The TS streaming loop: every upstream chunk is written as it arrives, then `end()`.
async fn stream_chunks(mut upstream: reqwest::Response, response: &Response, idle_ms: u64) -> anyhow::Result<ForwardOutcome> {
    let mut started = false;
    loop {
        match next_chunk(&mut upstream, idle_ms).await {
            Ok(Some(chunk)) => {
                if chunk.is_empty() {
                    continue;
                }
                started = true;
                if !response.write(chunk).await {
                    return Ok(ForwardOutcome::ClientClosed);
                }
            }
            Ok(None) => break,
            Err(e) => {
                if !started {
                    return Err(anyhow::anyhow!(e.to_string()));
                }
                tracing::warn!("[OpenAIAudio] TTS upstream stream failed mid-body: {e}");
                response.end(None);
                return Ok(ForwardOutcome::UpstreamFailed);
            }
        }
    }
    response.end(None);
    Ok(ForwardOutcome::Complete)
}

/// `forwardSttToOpenAI(options)`: decode the audio, pick a provider key, forward a
/// multipart transcription request, relay the answer and bill 100 tokens.
pub async fn forward_stt_to_openai(options: SttForwardOptions<'_>) -> anyhow::Result<()> {
    let response = options.response;
    let Some(normalized) = normalize_input_audio(options.audio.data, options.audio.format) else {
        error_json(response, 400, "Bad Request: invalid input audio");
        return Ok(());
    };
    let caps = ["audio_input".to_string()];
    if !enforce_model_capabilities(options.model_id, &caps, response).await {
        return Ok(());
    }
    let Some(provider) = pick_openai_provider_key(options.model_id, &caps).await else {
        error_json(response, 503, "No available provider for STT");
        return Ok(());
    };
    if forward_stt_with_provider(&provider, &normalized, &options).await? {
        update_user_token_usage(100.0, options.user_api_key, TokenUsageOptions::default()).await?;
    }
    Ok(())
}

/// `new Blob([...], { type })`: the type is lowercased, or emptied when it holds a
/// character outside U+0020..U+007E.
fn blob_type(mime: &str) -> String {
    if mime.chars().all(|c| ('\u{20}'..='\u{7e}').contains(&c)) {
        mime.to_ascii_lowercase()
    } else {
        String::new()
    }
}

/// The multipart/form-data encoding of a string entry converts every line break
/// (`\r\n`, lone `\r`, lone `\n`) to `\r\n`, as fetch's `FormData` does.
fn form_text(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut chars = value.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                out.push_str("\r\n");
            }
            '\n' => out.push_str("\r\n"),
            c => out.push(c),
        }
    }
    out
}

/// The multipart form of a transcription request (fields in the TS order; the file
/// part is `audio.{extension}` with the audio's MIME type).
pub fn build_stt_form(model_id: &str, audio: &NormalizedAudio, options: &SttForwardOptions<'_>) -> reqwest::multipart::Form {
    let file_name = format!("audio.{}", audio.extension);
    let file_type = blob_type(&audio.mime_type);
    let mime = if file_type.is_empty() { "application/octet-stream" } else { file_type.as_str() };
    let file = reqwest::multipart::Part::stream_with_length(reqwest::Body::from(audio.buffer.clone()), audio.buffer.len() as u64)
        .file_name(file_name.clone())
        .mime_str(mime)
        .unwrap_or_else(|_| {
            // A type the `mime` crate cannot parse: send it untyped like an empty Blob type.
            reqwest::multipart::Part::stream_with_length(reqwest::Body::from(audio.buffer.clone()), audio.buffer.len() as u64)
                .file_name(file_name)
                .mime_str("application/octet-stream")
                .expect("static mime type")
        });
    let mut form = reqwest::multipart::Form::new().text("model", form_text(model_id)).part("file", file);
    if let Some(language) = options.language {
        form = form.text("language", form_text(language));
    }
    if let Some(prompt) = options.prompt {
        form = form.text("prompt", form_text(prompt));
    }
    if let Some(t) = options.temperature {
        form = form.text("temperature", js_number_to_string(t));
    }
    if let Some(rf) = options.response_format {
        form = form.text("response_format", form_text(rf));
    }
    form
}

/// The forwarding half of [`forward_stt_to_openai`] for an already picked provider key.
/// Returns `true` when the transcription was relayed (the caller bills), `false` when
/// an upstream error was relayed.
pub async fn forward_stt_with_provider(provider: &ProviderKey, audio: &NormalizedAudio, options: &SttForwardOptions<'_>) -> anyhow::Result<bool> {
    let response = options.response;
    let form = build_stt_form(options.model_id, audio, options);
    let req = http_client()
        .post(format!("{}/v1/audio/transcriptions", provider.base_url))
        .header("Authorization", format!("Bearer {}", provider.api_key))
        .multipart(form);
    let upstream = send_with_header_timeout(req, options.upstream_timeout_ms).await.map_err(send_error_to_anyhow)?;

    let content_type = upstream
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .unwrap_or("application/json")
        .to_string();
    response.set_header("Content-Type", &content_type);

    let status = upstream.status();
    if !status.is_success() {
        let mut text = read_error_text(upstream, options.upstream_timeout_ms).await;
        if text.is_empty() {
            text = status_text(status).to_string();
        }
        let text = redact_secret(&text, &provider.api_key);
        if !response.completed() {
            response.status(status.as_u16()).end(Some(Bytes::from(text)));
        }
        return Ok(false);
    }

    let body = read_body_limited(upstream, *MAX_RESPONSE_BYTES, options.upstream_timeout_ms)
        .await
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    // `await res.text()`: UTF-8 decode (lossy, BOM dropped), then re-encoded by `end()`.
    let text = String::from_utf8_lossy(&body);
    let text = text.strip_prefix('\u{FEFF}').unwrap_or(&text);
    response.end_str(text);
    Ok(true)
}

#[cfg(test)]
mod tests;
