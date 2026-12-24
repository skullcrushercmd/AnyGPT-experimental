//! Port of `apps/api/providers/deepseek.ts`.
//!
//! DeepSeek provider (OpenAI-compatible chat completions): `sendMessage`,
//! `sendMessageStream` and `createPassthroughStream`. Shares the JSON helpers, error
//! model and HTTP plumbing of the OpenAI client (`providers::openai`).
//!
//! Fixes:
//! - The TS used axios without any timeout, so a stalled DeepSeek connection hung the
//!   request forever. Non-streaming calls now use `UPSTREAM_TIMEOUT_MS` (default 30s);
//!   streaming/passthrough calls bound the time to headers with it and streams fail after
//!   the same idle time between chunks (no total timeout, long streams are not cut).
//! - The TS split every network chunk on `\n` without carrying partial lines over, so an
//!   SSE line split across two TCP reads was silently dropped (lost tokens/tool-call
//!   deltas, or a lost `[DONE]`). Lines are now buffered across chunks (bounded at
//!   64 MiB), UTF-8 is decoded across chunk boundaries, and CRLF line endings work.
//! - Streaming HTTP errors reported only axios' generic "Request failed with status code
//!   N" (the body was an unread stream). The upstream `error.message` (64 KiB body cap)
//!   is now used when present, so classifiers see e.g. "Insufficient Balance".
//! - A response without message content (tool-call-only replies) produced the literal
//!   text "undefined"/"null" (`String(undefined)` / `JSON.stringify(null)`); it is now ""
//!   like the OpenAI client.
//! - Non-streaming bodies are read with the same size cap as the OpenAI client.
//! - The API key is redacted from error messages; error logs carry no request headers.
//! - The constructor cannot panic: an empty key yields a client whose calls fail with
//!   "DeepSeek API key is required" (`try_new` returns it directly).

use std::sync::Arc;
use std::time::Instant;

use serde_json::{json, Map, Value};
use tokio::sync::mpsc;

use crate::modules::error_classification::DetailedError;
use crate::modules::error_logger::{sanitize_provider_error_text, spawn_log_unique_provider_error, ProviderErrorLogContext};
use crate::modules::http;
use crate::modules::token_estimation::js_json_stringify;
use crate::providers::interfaces::{
    AiProvider, IMessage, ProviderChunkStream, ProviderResponse, ProviderStreamChunk, ProviderStreamPassthrough,
    ProviderUsage, StreamPassthroughMode,
};
use crate::providers::openai::{
    as_str, build_chat_messages, chunk_text, extract_reasoning_text, g, gi, http_status_error, next_chunk_idle,
    normalize_chat_tool_choice, normalize_chat_tools, nullish, post_json_with, read_stream_body_capped, redact_secret,
    send_headers_timeout, upstream_to_detailed, ChunkTx, SseLineConsumer, UpstreamError, STREAM_CHANNEL_CAPACITY,
};
use crate::support::js::{js_string, truthy};

pub const DEEPSEEK_DEFAULT_ENDPOINT: &str = "https://api.deepseek.com/chat/completions";
const MAX_ERROR_BODY_BYTES: usize = 65536;

struct Inner {
    api_key: String,
    endpoint_url: String,
    init_error: Option<String>,
}

/// DeepSeek client (`class DeepseekAI`). Cheap to clone.
#[derive(Clone)]
pub struct DeepseekAI {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for DeepseekAI {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeepseekAI")
            .field("endpoint_url", &sanitize_provider_error_text(&self.inner.endpoint_url))
            .field("has_api_key", &!self.inner.api_key.is_empty())
            .finish()
    }
}

impl DeepseekAI {
    /// `new DeepseekAI(apiKey, endpointUrl)`, returning the constructor's error.
    pub fn try_new(api_key: &str, endpoint_url: Option<&str>) -> anyhow::Result<Self> {
        let client = Self::new(api_key, endpoint_url);
        if let Some(e) = &client.inner.init_error {
            anyhow::bail!("{e}");
        }
        Ok(client)
    }

    /// `new DeepseekAI(apiKey, endpointUrl)`. An empty key yields a client whose calls
    /// fail with "DeepSeek API key is required".
    pub fn new(api_key: &str, endpoint_url: Option<&str>) -> Self {
        Self {
            inner: Arc::new(Inner {
                api_key: api_key.to_string(),
                endpoint_url: endpoint_url.filter(|u| !u.is_empty()).unwrap_or(DEEPSEEK_DEFAULT_ENDPOINT).to_string(),
                init_error: if api_key.is_empty() { Some("DeepSeek API key is required".into()) } else { None },
            }),
        }
    }

    pub fn endpoint_url(&self) -> &str {
        &self.inner.endpoint_url
    }

    /// The request body sent upstream (`{ model, messages, stream?, tools, tool_choice, reasoning }`).
    pub fn build_payload(&self, message: &IMessage, stream: bool) -> anyhow::Result<Value> {
        Ok(build_payload(&serde_json::to_value(message)?, stream))
    }
}

/// `normalize(val)` from `sendMessage`. Missing content is "" (see Fixes).
fn normalize_response_content(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.clone(),
        None | Some(Value::Null) => String::new(),
        Some(arr @ Value::Array(parts)) => {
            for part in parts {
                let p = Some(part);
                let ty = as_str(g(p, "type"));
                if ty == Some("image_url") {
                    if let Some(url) = g(g(p, "image_url"), "url").filter(|u| truthy(Some(u))) {
                        return js_string(url);
                    }
                }
                if ty == Some("text") {
                    if let Some(t) = as_str(g(p, "text")) {
                        return t.to_string();
                    }
                }
            }
            js_json_stringify(arr)
        }
        Some(v @ Value::Object(_)) => js_json_stringify(v),
        Some(v) => js_string(v),
    }
}

fn build_payload(m: &Value, stream: bool) -> Value {
    let msg = Some(m);
    let mut payload = Map::new();
    payload.insert("model".into(), g(g(msg, "model"), "id").cloned().unwrap_or(Value::Null));
    payload.insert("messages".into(), Value::Array(build_chat_messages(m, false)));
    if stream {
        payload.insert("stream".into(), json!(true));
    }
    // `normalizeChatTools(tools) ?? tools` / `normalizeChatToolChoice(tool_choice)`;
    // `undefined` values are dropped by JSON.stringify.
    if let Some(tools) = normalize_chat_tools(g(msg, "tools")).or_else(|| g(msg, "tools").cloned()) {
        payload.insert("tools".into(), tools);
    }
    if let Some(tc) = g(msg, "tool_choice") {
        payload.insert("tool_choice".into(), normalize_chat_tool_choice(tc));
    }
    if let Some(r) = g(msg, "reasoning") {
        payload.insert("reasoning".into(), r.clone());
    }
    Value::Object(payload)
}

fn num(usage: Option<&Value>, key: &str) -> Option<f64> {
    g(usage, key).and_then(Value::as_f64)
}

fn latency_ms(start: Instant) -> f64 {
    start.elapsed().as_millis() as f64
}

/// `error?.response?.data?.error?.message || error.message || fallback`
fn deepseek_error_message(error: &UpstreamError, fallback: &str) -> String {
    if let Some(m) = g(g(error.data.as_ref(), "error"), "message").filter(|v| truthy(Some(v))) {
        return js_string(m);
    }
    if !error.message.is_empty() {
        return error.message.clone();
    }
    fallback.to_string()
}

impl Inner {
    fn request(&self, body: &Value) -> reqwest::RequestBuilder {
        http::http_client()
            .post(&self.endpoint_url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header(reqwest::header::ACCEPT, "application/json, text/plain, */*")
            .header(reqwest::header::AUTHORIZATION, format!("Bearer {}", self.api_key))
            .body(js_json_stringify(body))
    }

    fn log_error(&self, operation: &str, model_id: &str, latency: f64, error: &UpstreamError) {
        spawn_log_unique_provider_error(ProviderErrorLogContext {
            provider: "deepseek".into(),
            operation: operation.into(),
            model_id: Some(model_id.to_string()),
            endpoint: Some(sanitize_provider_error_text(&redact_secret(&self.endpoint_url, &self.api_key))),
            latency_ms: Some(latency),
            error: error.to_value(&self.api_key),
            extra: None,
        });
    }

    /// `axios.post(url, payload, { responseType: 'stream' })` (non-2xx rejects).
    async fn open_stream(&self, body: &Value) -> Result<reqwest::Response, UpstreamError> {
        let timeout = http::get_upstream_timeout_ms();
        let url = self.endpoint_url.as_str();
        let resp = send_headers_timeout(self.request(body), timeout, url).await?;
        let status = resp.status();
        if status.is_success() {
            return Ok(resp);
        }
        let raw = read_stream_body_capped(resp, MAX_ERROR_BODY_BYTES).await;
        let data = if raw.is_empty() {
            Value::String(String::new())
        } else {
            serde_json::from_str(&raw).unwrap_or(Value::String(raw))
        };
        Err(http_status_error(status, Some(data), url, timeout))
    }

    async fn send_message(&self, message: &IMessage) -> anyhow::Result<ProviderResponse> {
        if let Some(e) = &self.init_error {
            anyhow::bail!("{e}");
        }
        let start = Instant::now();
        let m = serde_json::to_value(message)?;
        let payload = build_payload(&m, false);
        match post_json_with(self.request(&payload), &self.endpoint_url, None).await {
            Ok(data) => {
                let latency = latency_ms(start);
                let d = Some(&data);
                let choice = gi(g(d, "choices"), 0);
                let msg = g(choice, "message");
                let usage = g(d, "usage");
                Ok(ProviderResponse {
                    response: normalize_response_content(g(msg, "content")),
                    latency,
                    reasoning: extract_reasoning_text(nullish(&[
                        g(msg, "reasoning"),
                        g(msg, "reasoning_content"),
                        g(msg, "reasoning_details"),
                    ])),
                    usage: Some(ProviderUsage {
                        prompt_tokens: num(usage, "prompt_tokens"),
                        completion_tokens: num(usage, "completion_tokens"),
                        total_tokens: num(usage, "total_tokens"),
                    }),
                    tool_calls: g(msg, "tool_calls").and_then(Value::as_array).cloned(),
                    finish_reason: g(choice, "finish_reason").and_then(|v| match v {
                        Value::Null => None,
                        Value::String(s) => Some(s.clone()),
                        other => Some(js_string(other)),
                    }),
                    ..Default::default()
                })
            }
            Err(error) => {
                let latency = latency_ms(start);
                self.log_error("sendMessage", &message.model.id, latency, &error);
                let msg = redact_secret(&deepseek_error_message(&error, "Unknown DeepSeek error"), &self.api_key);
                Err(anyhow::Error::new(
                    DetailedError::new(format!("DeepSeek API call failed: {msg} (latency {latency}ms)"))
                        .with("__providerUniqueLogged", true),
                ))
            }
        }
    }

    async fn create_passthrough_stream(&self, message: &IMessage) -> anyhow::Result<Option<ProviderStreamPassthrough>> {
        if let Some(e) = &self.init_error {
            anyhow::bail!("{e}");
        }
        let m = serde_json::to_value(message)?;
        let payload = build_payload(&m, true);
        match self.open_stream(&payload).await {
            Ok(upstream) => Ok(Some(ProviderStreamPassthrough { upstream, mode: StreamPassthroughMode::OpenAiChatSse })),
            Err(e) => Err(anyhow::Error::new(upstream_to_detailed(&e, &self.api_key))),
        }
    }

    /// Returns `Ok(())` when done or when the consumer went away.
    async fn pump(&self, m: &Value, start: Instant, tx: &ChunkTx) -> Result<(), UpstreamError> {
        let payload = build_payload(m, true);
        let mut resp = self.open_stream(&payload).await?;
        let idle_ms = http::get_upstream_timeout_ms();
        let mut consumer = SseLineConsumer::new();
        let mut full = String::new();
        while let Some(chunk) = next_chunk_idle(&mut resp, idle_ms, &self.endpoint_url).await? {
            for line in consumer.feed_lines(&chunk) {
                let line = line.trim();
                let Some(payload_line) = line.strip_prefix("data: ") else { continue };
                if payload_line == "[DONE]" {
                    let out = ProviderStreamChunk { latency: latency_ms(start), response: full.clone(), ..Default::default() };
                    let _ = tx.send(Ok(out)).await;
                    return Ok(());
                }
                let Ok(parsed) = serde_json::from_str::<Value>(payload_line) else { continue };
                let p = Some(&parsed);
                let choice = gi(g(p, "choices"), 0);
                let delta = g(choice, "delta");
                let text = chunk_text(g(delta, "content"));
                let reasoning = extract_reasoning_text(nullish(&[
                    g(delta, "reasoning"),
                    g(delta, "reasoning_content"),
                    g(delta, "reasoning_details"),
                    g(g(choice, "message"), "reasoning"),
                    g(g(choice, "message"), "reasoning_content"),
                ]));
                full.push_str(&text);
                let out = ProviderStreamChunk {
                    chunk: text,
                    latency: latency_ms(start),
                    response: full.clone(),
                    reasoning,
                    tool_calls: g(delta, "tool_calls").and_then(Value::as_array).cloned(),
                    finish_reason: g(choice, "finish_reason").and_then(|v| match v {
                        Value::Null => None,
                        Value::String(s) => Some(s.clone()),
                        other => Some(js_string(other)),
                    }),
                    anystream: parsed.clone(),
                    ..Default::default()
                };
                if tx.send(Ok(out)).await.is_err() {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    async fn run_stream(self: Arc<Self>, m: Value, tx: ChunkTx) {
        let start = Instant::now();
        let Err(error) = self.pump(&m, start, &tx).await else { return };
        let latency = latency_ms(start);
        let model_id = as_str(g(g(Some(&m), "model"), "id")).unwrap_or("").to_string();
        self.log_error("sendMessageStream", &model_id, latency, &error);
        let msg = redact_secret(&deepseek_error_message(&error, "Unknown DeepSeek stream error"), &self.api_key);
        let err = DetailedError::new(format!("DeepSeek API stream call failed: {msg} (latency {latency}ms)"))
            .with("__providerUniqueLogged", true);
        let _ = tx.send(Err(anyhow::Error::new(err))).await;
    }
}

#[async_trait::async_trait]
impl AiProvider for DeepseekAI {
    async fn send_message(&self, message: &IMessage) -> anyhow::Result<ProviderResponse> {
        self.inner.send_message(message).await
    }

    fn supports_streaming(&self) -> bool {
        true
    }

    async fn send_message_stream(&self, message: &IMessage) -> anyhow::Result<ProviderChunkStream> {
        if let Some(e) = &self.inner.init_error {
            anyhow::bail!("{e}");
        }
        let m = serde_json::to_value(message)?;
        let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAPACITY);
        tokio::spawn(self.inner.clone().run_stream(m, tx));
        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }

    fn supports_passthrough(&self) -> bool {
        true
    }

    async fn create_passthrough_stream(&self, message: &IMessage) -> anyhow::Result<Option<ProviderStreamPassthrough>> {
        self.inner.create_passthrough_stream(message).await
    }
}

#[cfg(test)]
mod tests;
