//! `POST /audio/speech`, `POST /audio/transcriptions`, `GET /audio/voices`,
//! `GET /audio/models` of `routes/openai.ts`, with the Gemini native TTS path
//! (`synthesizeGeminiSpeech`) and the provider failure signals
//! (`updateAudioProviderSignal`).

use bytes::Bytes;
use serde_json::{json, Value};

use super::local;
use super::shared::{content_type, log_route_error, multipart_boundary, reject_if_model_not_allowed, send_error, upstream_timeout_ms};
use crate::local_models::is_local_model;
use crate::modules::data_manager::{data_manager, DataType};
use crate::modules::error_classification::js_trim;
use crate::modules::gemini_video::forward_media_body;
use crate::modules::http::http_client;
use crate::modules::media_parsing::{lenient_base64_decode, parse_multipart_body};
use crate::modules::openai_audio::audio_content_type;
use crate::modules::openai_fallbacks::{record_usage, upstream};
use crate::modules::openai_provider_selection::{enforce_model_capabilities, list_gemini_provider_keys, list_openai_provider_keys, ProviderKeySelection};
use crate::modules::openai_route_utils::{is_non_chat_model, NonChatModelKind};
use crate::modules::token_estimation::{js_len, js_slice_prefix};
use crate::modules::user_data::{SpecialPricingMetric, TokenUsageOptions};
use crate::providers::gemini::upstream::next_chunk;
use crate::providers::gemini::GeminiAI;
use crate::providers::interfaces::{AiProvider, ChatMessage, IMessage, MessageModel};
use crate::support::compat::{self, Request, Response, Router};
use crate::support::js::{js_number_str, now_ms};

pub(crate) fn register(router: &mut Router) {
    router.post("/audio/speech", vec![compat::handler(|req, res| async move { speech(req, res).await })]);
    router.post("/audio/transcriptions", vec![compat::handler(|req, res| async move { transcriptions(req, res).await })]);
}

pub(crate) fn register_listings(router: &mut Router) {
    router.get("/audio/voices", vec![compat::handler(|_req, res| async move {
        let voice = |id: &str, name: &str| json!({ "voice_id": id, "name": name, "category": "openai" });
        res.json(json!({ "voices": [
            voice("alloy", "Alloy"), voice("echo", "Echo"), voice("fable", "Fable"),
            voice("onyx", "Onyx"), voice("nova", "Nova"), voice("shimmer", "Shimmer"),
        ] }));
        Ok(())
    })]);
    router.get("/audio/models", vec![compat::handler(|_req, res| async move {
        let model = |id: &str, created: i64| json!({ "id": id, "object": "model", "created": created, "owned_by": "openai" });
        res.json(json!({ "object": "list", "data": [model("tts-1", 1699046015), model("tts-1-hd", 1699046015), model("whisper-1", 1677610602)] }));
        Ok(())
    })]);
}

// ---------------------------------------------------------------------------
// PCM / data URL helpers
// ---------------------------------------------------------------------------

/// `pcmToWavBuffer(pcm, sampleRate, channels = 1, bitsPerSample = 16)`: wraps headerless
/// 16-bit little-endian PCM in a minimal WAV container.
pub(crate) fn pcm_to_wav_buffer(pcm: &[u8], sample_rate: u32, channels: u16, bits_per_sample: u16) -> Vec<u8> {
    let block_align = ((channels as u32 * bits_per_sample as u32) >> 3) as u16;
    let byte_rate = sample_rate.wrapping_mul(block_align as u32);
    let data_len = pcm.len() as u32;
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&36u32.wrapping_add(data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm);
    out
}

/// `parseAudioDataUrl(value)`: `/^data:([^;,]+)[^,]*;base64,(.+)$/s` on the trimmed
/// value; the MIME type is lower-cased. Also returns the lower-cased MIME parameters
/// (`;codec=pcm;rate=16000`), which the TS dropped.
pub(crate) fn parse_audio_data_url_with_params(value: &str) -> Option<(String, String, Vec<u8>)> {
    let rest = js_trim(value).strip_prefix("data:")?;
    let mime_end = rest.find([';', ','])?;
    if mime_end == 0 {
        return None;
    }
    let mime = &rest[..mime_end];
    let comma = rest.find(',')?;
    if !rest[..comma].ends_with(";base64") || comma < mime_end + ";base64".len() {
        return None;
    }
    let payload = &rest[comma + 1..];
    if payload.is_empty() {
        return None;
    }
    let params = rest[mime_end..comma - ";base64".len()].to_lowercase();
    Some((mime.to_lowercase(), params, lenient_base64_decode(payload)))
}

/// `parseAudioDataUrl(value)`: `(mime, bytes)`.
pub(crate) fn parse_audio_data_url(value: &str) -> Option<(String, Vec<u8>)> {
    parse_audio_data_url_with_params(value).map(|(m, _, b)| (m, b))
}

/// The PCM sample rate: `rate=` from the MIME parameters, else 24 kHz.
fn pcm_sample_rate(mime: &str, params: &str) -> u32 {
    [mime, params]
        .iter()
        .find_map(|s| {
            let i = s.find("rate=")?;
            let digits: String = s[i + 5..].chars().take_while(char::is_ascii_digit).collect();
            digits.parse::<u32>().ok().filter(|r| *r > 0)
        })
        .unwrap_or(24_000)
}

/// `buildTtsUsageOptions(model, input)` plus the billed token count.
pub(crate) fn tts_usage(model: &str, input: &str) -> (f64, TokenUsageOptions) {
    let len = js_len(input) as f64;
    let tokens = (len / 4.0).ceil();
    let lower = model.to_lowercase();
    let per_character = lower.strip_prefix("tts-1").is_some_and(|rest| rest.is_empty() || rest.starts_with('-'));
    let options = if per_character {
        TokenUsageOptions {
            model_id: Some(model.to_string()),
            pricing_metric: Some(SpecialPricingMetric::PerMillionCharacters),
            pricing_quantity: Some(len / 1_000_000.0),
            ..Default::default()
        }
    } else {
        TokenUsageOptions { model_id: Some(model.to_string()), prompt_tokens: Some(tokens), completion_tokens: Some(0.0), ..Default::default() }
    };
    (tokens, options)
}

/// `buildSttUsageFromResponse(model, responseBody)`.
pub(crate) fn stt_usage(model: &str, response_body: &str) -> (f64, TokenUsageOptions) {
    let num = |v: Option<&Value>| match v {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(f64::NAN),
        Some(Value::String(s)) => js_number_str(s),
        Some(Value::Bool(b)) => f64::from(u8::from(*b)),
        Some(Value::Null) => 0.0,
        _ => f64::NAN,
    };
    if let Ok(parsed) = serde_json::from_str::<Value>(response_body) {
        let usage = parsed.get("usage");
        let field = |k: &str| usage.and_then(|u| u.get(k));
        let seconds = num(field("seconds"));
        if field("type").and_then(Value::as_str) == Some("duration") && seconds.is_finite() && seconds > 0.0 {
            return (
                (seconds * 25.0).ceil().max(1.0),
                TokenUsageOptions {
                    model_id: Some(model.to_string()),
                    pricing_metric: Some(SpecialPricingMetric::PerMinute),
                    pricing_quantity: Some(seconds / 60.0),
                    ..Default::default()
                },
            );
        }
        let total = num(field("total_tokens"));
        if total.is_finite() && total > 0.0 {
            let input = num(field("input_tokens"));
            let output = num(field("output_tokens"));
            return (
                total.ceil(),
                TokenUsageOptions {
                    model_id: Some(model.to_string()),
                    prompt_tokens: (input.is_finite() && input >= 0.0).then_some(input),
                    completion_tokens: (output.is_finite() && output >= 0.0).then_some(output),
                    ..Default::default()
                },
            );
        }
    }
    (100.0, TokenUsageOptions { model_id: Some(model.to_string()), ..Default::default() })
}

// ---------------------------------------------------------------------------
// Provider failure signals
// ---------------------------------------------------------------------------

fn should_record_audio_provider_failure(status: u16, error_text: &str) -> bool {
    let lower = error_text.to_lowercase();
    matches!(status, 401 | 403 | 408 | 409 | 425 | 429 | 500..=599)
        || [
            "billing_not_active",
            "account is not active",
            "billing details",
            "quota",
            "rate limit",
            "invalid api key",
            "incorrect api key",
            "model_not_found",
            "does not exist or you do not have access",
            "timeout",
            "timed out",
        ]
        .iter()
        .any(|f| lower.contains(f))
}

/// `summarizeAudioProviderFailure(operation, model, status, errorText)`.
pub(crate) fn summarize_audio_provider_failure(operation: &str, model: &str, status: u16, error_text: &str) -> (String, String) {
    let collapsed = error_text.split_whitespace().collect::<Vec<_>>().join(" ");
    let compact = js_slice_prefix(&collapsed, 3500).to_string();
    let lower = compact.to_lowercase();
    let code = if lower.contains("billing_not_active") || lower.contains("account is not active") || lower.contains("billing details") {
        "BILLING_NOT_ACTIVE".to_string()
    } else if status == 429 || lower.contains("rate limit") || lower.contains("quota") || lower.contains("insufficient_quota") {
        "RATE_LIMIT_OR_QUOTA".to_string()
    } else if status == 401 || status == 403 || lower.contains("invalid api key") || lower.contains("incorrect api key") {
        "AUTH_FAILURE".to_string()
    } else if lower.contains("timeout") || lower.contains("timed out") {
        "TIMEOUT".to_string()
    } else {
        format!("UPSTREAM_{}", if status == 0 { 502 } else { status })
    };
    let detail = if compact.is_empty() { "unknown upstream error" } else { compact.as_str() };
    (format!("[audio:{operation}] {model} failed with {status}: {detail}"), code)
}

const SIGNAL_FIELDS: [&str; 4] = ["lastError", "lastErrorCode", "lastStatus", "lastErrorAt"];

fn matches_provider(entry: &Value, candidate: &ProviderKeySelection) -> bool {
    if !candidate.provider_id.is_empty() {
        entry.get("id").and_then(Value::as_str) == Some(candidate.provider_id.as_str())
    } else {
        entry.get("apiKey").and_then(Value::as_str) == Some(candidate.api_key.as_str())
    }
}

/// `updateAudioProviderSignal(params)`: clears the provider's last-error fields after a
/// success, records a summarized failure (for failures worth recording) otherwise.
pub(crate) async fn update_audio_provider_signal(provider: &ProviderKeySelection, model: &str, operation: &str, outcome: Result<(), (u16, &str)>) {
    let dm = data_manager();
    let current = dm.load(DataType::Providers).await;
    let Some(entry) = current.as_array().and_then(|a| a.iter().find(|e| matches_provider(e, provider))) else { return };
    let patch: Option<(String, String, u16)> = match outcome {
        Ok(()) => {
            // Fix: the TS rewrote the whole providers file after every successful audio
            // request, even when there was nothing to clear.
            if !SIGNAL_FIELDS.iter().any(|f| entry.get(*f).is_some()) {
                return;
            }
            None
        }
        Err((status, text)) => {
            let status = if status == 0 { 502 } else { status };
            if !should_record_audio_provider_failure(status, text) {
                return;
            }
            let (message, code) = summarize_audio_provider_failure(operation, model, status, text);
            Some((message, code, status))
        }
    };
    let candidate = provider.clone();
    let result = dm
        .update_with_lock(
            DataType::Providers,
            move |mut providers| {
                let candidate = candidate.clone();
                let patch = patch.clone();
                async move {
                    if let Some(entry) = providers.as_array_mut().and_then(|a| a.iter_mut().find(|e| matches_provider(e, &candidate))) {
                        if let Some(obj) = entry.as_object_mut() {
                            match &patch {
                                None => {
                                    for f in SIGNAL_FIELDS {
                                        obj.remove(f);
                                    }
                                }
                                Some((message, code, status)) => {
                                    obj.insert("lastError".into(), json!(message));
                                    obj.insert("lastErrorCode".into(), json!(code));
                                    obj.insert("lastStatus".into(), json!(status));
                                    obj.insert("lastErrorAt".into(), json!(now_ms()));
                                }
                            }
                        }
                    }
                    Ok(providers)
                }
            },
            3,
        )
        .await;
    if let Err(e) = result {
        tracing::warn!("[Audio] Failed updating provider signal for {operation}/{model}: {e}");
    }
}

// ---------------------------------------------------------------------------
// Gemini TTS
// ---------------------------------------------------------------------------

enum GeminiSpeech {
    Ok { body: Vec<u8>, content_type: String },
    Err { status: u16, error: String },
}

/// `synthesizeGeminiSpeech(opts)`: native Gemini TTS (`generateContent` with an audio
/// modality) with failover across the model's Gemini keys; PCM output is wrapped in WAV
/// unless `pcm` was requested.
async fn synthesize_gemini_speech(model: &str, input: &str, voice: &str, response_format: &str) -> GeminiSpeech {
    let candidates = list_gemini_provider_keys(model).await;
    if candidates.is_empty() {
        return GeminiSpeech::Err { status: 503, error: "No available Gemini provider for TTS".into() };
    }
    let gemini_voice = if voice.chars().next().is_some_and(|c| c.is_ascii_uppercase()) { voice } else { "Kore" };
    let mut last_error = "unknown error".to_string();
    let mut last_status = 502u16;
    for provider in &candidates {
        let client = if provider.base_url.is_empty() { GeminiAI::new(&provider.api_key) } else { GeminiAI::with_base_url(&provider.api_key, &provider.base_url) };
        let attempt = async {
            let client = client?;
            let message = IMessage {
                model: MessageModel { id: model.to_string() },
                messages: Some(vec![ChatMessage { role: "user".into(), content: json!(input), ..Default::default() }]),
                modalities: Some(vec!["audio".into()]),
                audio: Some(json!({ "voice": gemini_voice })),
                ..Default::default()
            };
            client.send_message(&message).await
        };
        match attempt.await {
            Ok(result) => {
                let parsed = parse_audio_data_url_with_params(&result.response).filter(|(_, _, b)| !b.is_empty());
                let Some((mime, params, buffer)) = parsed else {
                    last_error = "Gemini returned no audio content".into();
                    update_audio_provider_signal(provider, model, "tts", Err((502, &last_error))).await;
                    continue;
                };
                update_audio_provider_signal(provider, model, "tts", Ok(())).await;
                let is_pcm = mime.contains("l16") || mime.contains("pcm") || mime.contains("octet-stream") || !mime.starts_with("audio/");
                if is_pcm {
                    if response_format.to_lowercase() == "pcm" {
                        return GeminiSpeech::Ok { body: buffer, content_type: "audio/pcm".into() };
                    }
                    // Fix: the TS looked for `rate=` in the bare MIME type (parameters
                    // already stripped), so every PCM stream was labelled 24 kHz.
                    let sample_rate = pcm_sample_rate(&mime, &params);
                    return GeminiSpeech::Ok { body: pcm_to_wav_buffer(&buffer, sample_rate, 1, 16), content_type: "audio/wav".into() };
                }
                return GeminiSpeech::Ok { body: buffer, content_type: mime };
            }
            Err(e) => {
                last_error = crate::providers::gemini::upstream::redact_secret(&e.to_string(), &provider.api_key);
                last_status = upstream::error_number_field(&e, "statusCode").map(|s| upstream::http_status(s, 502)).unwrap_or(502);
                update_audio_provider_signal(provider, model, "tts", Err((last_status, &last_error))).await;
            }
        }
    }
    GeminiSpeech::Err { status: last_status, error: last_error }
}

// ---------------------------------------------------------------------------
// Routes
// ---------------------------------------------------------------------------

async fn speech(req: Request, res: Response) -> anyhow::Result<()> {
    if let Err(e) = speech_inner(&req, &res).await {
        log_route_error(&e, &req);
        send_error(&res, 500, "Internal Server Error");
    }
    Ok(())
}

async fn speech_inner(req: &Request, res: &Response) -> anyhow::Result<()> {
    let body = match req.json().await {
        Ok(b) => b,
        Err(_) => {
            send_error(res, 400, "Bad Request: invalid or missing JSON body");
            return Ok(());
        }
    };
    let Some(model) = body.get("model").and_then(Value::as_str).filter(|m| !m.is_empty()).map(str::to_string) else {
        send_error(res, 400, "Bad Request: model is required");
        return Ok(());
    };
    if is_non_chat_model(&model) != Some(NonChatModelKind::Tts) {
        send_error(res, 400, &format!("Bad Request: '{model}' is not a TTS model. Use /v1/chat/completions or /v1/responses for text models."));
        return Ok(());
    }
    if reject_if_model_not_allowed(req, res, &model) {
        return Ok(());
    }
    let input = body.get("input").and_then(Value::as_str).unwrap_or("").to_string();
    let voice = body.get("voice").and_then(Value::as_str).unwrap_or("alloy").to_string();
    let response_format = body.get("response_format").and_then(Value::as_str).unwrap_or("mp3").to_string();
    let speed = body.get("speed").filter(|v| v.is_number()).cloned();
    let stream = crate::support::js::truthy(body.get("stream"));
    if input.is_empty() {
        send_error(res, 400, "Bad Request: input is required");
        return Ok(());
    }

    if is_local_model(&model) {
        if local::forward(res, "/audio/speech", "application/json", Bytes::from(serde_json::to_vec(&body)?)).await.is_some() {
            let (tokens, options) = tts_usage(&model, &input);
            record_usage(req, tokens, options).await;
        }
        return Ok(());
    }

    if model.to_lowercase().contains("gemini") {
        match synthesize_gemini_speech(&model, &input, &voice, &response_format).await {
            GeminiSpeech::Err { status, error } => send_error(res, status, &format!("TTS upstream error: {error}")),
            GeminiSpeech::Ok { body, content_type } => {
                res.set_header("Content-Type", &content_type);
                res.end(Some(Bytes::from(body)));
                let (tokens, options) = tts_usage(&model, &input);
                record_usage(req, tokens, options).await;
            }
        }
        return Ok(());
    }

    if !enforce_model_capabilities(&model, &["audio_output".to_string()], res).await {
        return Ok(());
    }
    let providers = list_openai_provider_keys(&model, &["audio_output".to_string()]).await;
    if providers.is_empty() {
        send_error(res, 503, "No available provider for TTS");
        return Ok(());
    }

    let timeout = upstream_timeout_ms();
    let mut payload = serde_json::Map::new();
    payload.insert("model".into(), json!(model));
    payload.insert("input".into(), json!(input));
    payload.insert("voice".into(), json!(voice));
    payload.insert("response_format".into(), json!(response_format));
    if let Some(s) = speed {
        payload.insert("speed".into(), s);
    }
    payload.insert("stream".into(), json!(stream));
    let payload = Bytes::from(serde_json::to_vec(&Value::Object(payload))?);

    let mut last_error = String::new();
    let mut last_status = 502u16;
    for provider in &providers {
        let builder = http_client()
            .post(format!("{}/v1/audio/speech", provider.base_url))
            .header("Content-Type", "application/json")
            .header("Authorization", format!("Bearer {}", provider.api_key))
            .body(payload.clone());
        let upstream_res = match upstream::send(builder, timeout).await {
            Ok(r) => r,
            Err(e) => {
                last_error = e.to_string();
                last_status = 502;
                update_audio_provider_signal(provider, &model, "tts", Err((last_status, &last_error))).await;
                continue;
            }
        };
        if !upstream_res.status().is_success() {
            last_status = upstream_res.status().as_u16();
            last_error = upstream::error_text(upstream_res, timeout, &provider.api_key).await;
            update_audio_provider_signal(provider, &model, "tts", Err((last_status, &last_error))).await;
            continue;
        }
        update_audio_provider_signal(provider, &model, "tts", Ok(())).await;

        let upstream_type = upstream_res.headers().get(reqwest::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).filter(|s| !s.is_empty()).map(str::to_string);
        let content_type = upstream_type.or_else(|| audio_content_type(&response_format).map(str::to_string)).unwrap_or_else(|| "audio/mpeg".into());
        res.set_header("Content-Type", &content_type);
        if stream {
            let mut upstream_res = upstream_res;
            loop {
                match next_chunk(&mut upstream_res, timeout).await {
                    Ok(Some(chunk)) => {
                        if !chunk.is_empty() && !res.write(chunk).await {
                            break;
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        tracing::warn!("[TTS] Upstream stream failed: {e}");
                        break;
                    }
                }
            }
            res.end(None);
        } else if let Err(e) = forward_media_body(upstream_res, res, timeout).await {
            return Err(e);
        }
        let (tokens, options) = tts_usage(&model, &input);
        record_usage(req, tokens, options).await;
        return Ok(());
    }

    let detail = if last_error.is_empty() { "all providers failed" } else { last_error.as_str() };
    send_error(res, last_status, &format!("TTS upstream error: {detail}"));
    Ok(())
}

async fn transcriptions(req: Request, res: Response) -> anyhow::Result<()> {
    if let Err(e) = transcriptions_inner(&req, &res).await {
        log_route_error(&e, &req);
        tracing::error!("STT route error: {e}");
        send_error(&res, 500, "Internal Server Error");
    }
    Ok(())
}

/// The model of a transcription request: the multipart `model` field (trimmed), else
/// the `model` query parameter.
pub(crate) fn resolve_stt_model(content_type: &str, raw_body: &[u8], query_model: Option<&str>) -> String {
    let mut model = query_model.unwrap_or("").to_string();
    if content_type.contains("multipart/form-data") {
        if let Some(boundary) = multipart_boundary(content_type) {
            let parsed = parse_multipart_body(raw_body, &boundary);
            if let Some(m) = parsed.fields.get("model").map(|m| js_trim(m)).filter(|m| !m.is_empty()) {
                model = m.to_string();
            }
        }
    }
    model
}

async fn transcriptions_inner(req: &Request, res: &Response) -> anyhow::Result<()> {
    let ct = content_type(req);
    let raw_body = req.buffer().await?;
    let model = resolve_stt_model(&ct, &raw_body, req.query_str("model"));
    if model.is_empty() {
        send_error(res, 400, "Bad Request: model is required (multipart form field \"model\" or query param)");
        return Ok(());
    }
    if is_non_chat_model(&model) != Some(NonChatModelKind::Stt) {
        send_error(res, 400, &format!("Bad Request: '{model}' is not a transcription model. Use /v1/chat/completions or /v1/responses for text models."));
        return Ok(());
    }
    if reject_if_model_not_allowed(req, res, &model) {
        return Ok(());
    }
    if !enforce_model_capabilities(&model, &["audio_input".to_string()], res).await {
        return Ok(());
    }
    if is_local_model(&model) {
        if !ct.to_lowercase().contains("multipart/form-data") {
            send_error(res, 400, "Bad Request: send the recording as a form field called file (multipart/form-data)");
        } else if let Some(answer) = local::forward(res, "/audio/transcriptions", &ct, raw_body).await {
            let (tokens, options) = stt_usage(&model, &String::from_utf8_lossy(&answer.body));
            record_usage(req, tokens, options).await;
        }
        return Ok(());
    }
    let providers = list_openai_provider_keys(&model, &["audio_input".to_string()]).await;
    if providers.is_empty() {
        send_error(res, 503, "No available provider for STT");
        return Ok(());
    }

    let timeout = upstream_timeout_ms();
    let mut last_error = String::new();
    let mut last_status = 502u16;
    for provider in &providers {
        let builder = http_client()
            .post(format!("{}/v1/audio/transcriptions", provider.base_url))
            .header("Content-Type", ct.as_str())
            .header("Authorization", format!("Bearer {}", provider.api_key))
            .body(raw_body.clone());
        let upstream_res = match upstream::send(builder, timeout).await {
            Ok(r) => r,
            Err(e) => {
                last_error = e.to_string();
                last_status = 502;
                update_audio_provider_signal(provider, &model, "stt", Err((last_status, &last_error))).await;
                continue;
            }
        };
        if !upstream_res.status().is_success() {
            last_status = upstream_res.status().as_u16();
            last_error = upstream::error_text(upstream_res, timeout, &provider.api_key).await;
            update_audio_provider_signal(provider, &model, "stt", Err((last_status, &last_error))).await;
            continue;
        }
        update_audio_provider_signal(provider, &model, "stt", Ok(())).await;
        let res_type = upstream_res
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .filter(|s| !s.is_empty())
            .unwrap_or("application/json")
            .to_string();
        res.set_header("Content-Type", &res_type);
        let text = upstream::text(upstream_res, timeout).await?;
        res.end_str(&text);
        let (tokens, options) = stt_usage(&model, &text);
        record_usage(req, tokens, options).await;
        return Ok(());
    }

    if !res.completed() {
        res.status(last_status).end_str(if last_error.is_empty() { "STT: all providers failed" } else { &last_error });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_header_matches_node_buffer_layout() {
        let wav = pcm_to_wav_buffer(&[1, 2, 3, 4], 24_000, 1, 16);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(wav[4..8].try_into().unwrap()), 40);
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 24_000);
        assert_eq!(u32::from_le_bytes(wav[28..32].try_into().unwrap()), 48_000);
        assert_eq!(u16::from_le_bytes(wav[32..34].try_into().unwrap()), 2);
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(&wav[44..], &[1, 2, 3, 4]);
    }

    #[test]
    fn audio_data_url_parsing() {
        let (mime, buf) = parse_audio_data_url(" data:audio/L16;codec=pcm;rate=16000;base64,AAEC ").unwrap();
        assert_eq!(mime, "audio/l16");
        assert_eq!(buf, vec![0, 1, 2]);
        assert!(parse_audio_data_url("data:audio/wav,AAEC").is_none());
        assert!(parse_audio_data_url("data:;base64,AAEC").is_none());
        assert!(parse_audio_data_url("data:audio/wav;base64,").is_none());
        assert_eq!(parse_audio_data_url("data:audio/wav;base64,AA\nEC").unwrap().0, "audio/wav");
        let (_, params, _) = parse_audio_data_url_with_params("data:audio/L16;codec=pcm;rate=16000;base64,AAEC").unwrap();
        assert_eq!(params, ";codec=pcm;rate=16000");
        assert_eq!(pcm_sample_rate("audio/l16", &params), 16_000);
        assert_eq!(pcm_sample_rate("audio/l16", ""), 24_000);
    }

    #[test]
    fn usage_builders_match_ts() {
        let (t, o) = tts_usage("tts-1-hd", "hello");
        assert_eq!(t, 2.0);
        assert_eq!(o.pricing_metric, Some(SpecialPricingMetric::PerMillionCharacters));
        let (_, o) = tts_usage("tts-10", "hello");
        assert_eq!(o.prompt_tokens, Some(2.0));
        let (t, o) = stt_usage("whisper-1", r#"{"usage":{"type":"duration","seconds":3}}"#);
        assert_eq!((t, o.pricing_quantity), (75.0, Some(0.05)));
        let (t, o) = stt_usage("gpt-4o-transcribe", r#"{"usage":{"total_tokens":10.2,"input_tokens":7,"output_tokens":"x"}}"#);
        assert_eq!((t, o.prompt_tokens, o.completion_tokens), (11.0, Some(7.0), None));
        assert_eq!(stt_usage("m", "nope").0, 100.0);
    }

    #[test]
    fn failure_summary_codes() {
        assert_eq!(summarize_audio_provider_failure("tts", "m", 429, "slow  down").1, "RATE_LIMIT_OR_QUOTA");
        let (msg, code) = summarize_audio_provider_failure("stt", "m", 418, " a\n b ");
        assert_eq!(msg, "[audio:stt] m failed with 418: a b");
        assert_eq!(code, "UPSTREAM_418");
        assert!(!should_record_audio_provider_failure(400, "bad input"));
        assert!(should_record_audio_provider_failure(400, "Quota exceeded"));
    }
}
