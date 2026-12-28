//! `handleMessages` / `handleStreamingMessages`: request preparation, the attempt loop
//! with failover, cooldown waits, and the final error.

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use futures::stream::BoxStream;
use futures::StreamExt;
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;

use super::selection::{
    apply_model_reroute, detect_required_capabilities, is_gemini_family_provider, is_gemini_model_id, is_gemini_retired_model_message,
    is_gemini_candidate_provider, normalize_model_id, should_skip_gemini_provider_for_message, Candidate, RemoteMediaProbe, SelectionCtx,
};
use super::state::ModelNegativeCacheEntry;
use super::stats::error_message_text;
use super::MessageHandler;
use crate::modules::error_classification::{
    anyhow_to_value, extract_retry_after_ms, is_insufficient_credits_error, is_invalid_provider_credential_error, is_model_access_error,
    is_rate_limit_or_quota_error, is_transient_provider_gateway_error, DetailedError,
};
use crate::modules::error_logger::{sanitize_provider_error_text, spawn_log_unique_provider_error, ProviderErrorLogContext};
use crate::modules::plan_access::assert_model_allowed_for_tier;
use crate::modules::request_intake::log_memory_profile;
use crate::modules::request_queue::{get_request_queue_for_lane, json_num, QueuePermit, RequestQueueLane};
use crate::modules::token_estimation::{estimate_tokens_from_messages_breakdown, estimate_tokens_from_text, Direction, TokenBreakdown};
use crate::modules::user_data::validate_api_key_and_usage_with;
use crate::providers::gemini::GeminiAI;
use crate::providers::interfaces::{AiProvider, ChatMessage, IMessage, MessageModel, ProviderResponse, ProviderStreamPassthrough, ProviderUsage};
use crate::support::js::{js_number_to_string, js_round, now_ms, truthy};

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// `HandleMessagesOptions` / `HandleStreamingOptions`. `message_overrides` is the
/// `Partial<IMessage>` part, spread over the last message for every provider call.
#[derive(Debug, Clone, Default)]
pub struct HandleOptions {
    pub request_id: Option<String>,
    pub skip_queue: bool,
    pub queue_lane: RequestQueueLane,
    pub rate_limit_wait_budget_ms: Option<f64>,
    pub allow_stale_cooldown_probe: bool,
    /// Streaming only.
    pub disable_passthrough: bool,
    pub message_overrides: Map<String, Value>,
}

impl HandleOptions {
    /// The legacy `handleMessages(messages, modelId, apiKey, requestId)` form.
    pub fn with_request_id(request_id: impl Into<String>) -> HandleOptions {
        HandleOptions { request_id: Some(request_id.into()), ..Default::default() }
    }
}

/// The object `handleMessages` resolves with.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct HandlerResult {
    pub response: String,
    pub latency: f64,
    pub token_usage: f64,
    pub prompt_tokens: f64,
    pub completion_tokens: f64,
    pub provider_id: String,
    pub tool_calls: Option<Vec<Value>>,
    pub finish_reason: Option<String>,
    pub reasoning: Option<String>,
}

impl HandlerResult {
    /// The TS object (`undefined` fields omitted).
    pub fn to_value(&self) -> Value {
        let mut m = Map::new();
        m.insert("response".into(), json!(self.response));
        m.insert("latency".into(), json_num(self.latency));
        m.insert("tokenUsage".into(), json_num(self.token_usage));
        m.insert("promptTokens".into(), json_num(self.prompt_tokens));
        m.insert("completionTokens".into(), json_num(self.completion_tokens));
        m.insert("providerId".into(), json!(self.provider_id));
        if let Some(t) = &self.tool_calls {
            m.insert("tool_calls".into(), json!(t));
        }
        if let Some(f) = &self.finish_reason {
            m.insert("finish_reason".into(), json!(f));
        }
        if let Some(r) = &self.reasoning {
            m.insert("reasoning".into(), json!(r));
        }
        Value::Object(m)
    }
}

/// `{ type: 'chunk', ... }`
#[derive(Debug, Clone, PartialEq, Default)]
pub struct StreamChunk {
    pub chunk: String,
    pub latency: f64,
    pub tool_calls: Option<Vec<Value>>,
    pub finish_reason: Option<String>,
    pub reasoning: Option<String>,
}

/// `{ type: 'final', ... }`
#[derive(Debug, Clone, PartialEq, Default)]
pub struct StreamFinal {
    pub response: String,
    pub token_usage: f64,
    pub prompt_tokens: Option<f64>,
    pub completion_tokens: Option<f64>,
    pub provider_id: String,
    pub latency: f64,
    pub provider_latency: Option<f64>,
    pub observed_speed_tps: Option<f64>,
    pub tool_calls: Option<Vec<Value>>,
    pub finish_reason: Option<String>,
}

/// One value yielded by `handleStreamingMessages`.
pub enum StreamEvent {
    Chunk(StreamChunk),
    /// Raw upstream SSE to pipe through (`{ type: 'passthrough', ... }`); nothing else
    /// follows it.
    Passthrough { provider_id: String, passthrough: ProviderStreamPassthrough, prompt_tokens: f64, started_at: i64 },
    Final(StreamFinal),
}

impl std::fmt::Debug for StreamEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StreamEvent::Chunk(c) => f.debug_tuple("Chunk").field(c).finish(),
            StreamEvent::Passthrough { provider_id, passthrough, prompt_tokens, started_at } => f
                .debug_struct("Passthrough")
                .field("provider_id", provider_id)
                .field("mode", &passthrough.mode.as_str())
                .field("prompt_tokens", prompt_tokens)
                .field("started_at", started_at)
                .finish(),
            StreamEvent::Final(x) => f.debug_tuple("Final").field(x).finish(),
        }
    }
}

impl StreamEvent {
    /// JSON view of the TS object (the passthrough upstream body is not included).
    pub fn to_value(&self) -> Value {
        match self {
            StreamEvent::Chunk(c) => {
                let mut m = Map::new();
                m.insert("type".into(), json!("chunk"));
                m.insert("chunk".into(), json!(c.chunk));
                m.insert("latency".into(), json_num(c.latency));
                if let Some(t) = &c.tool_calls {
                    m.insert("tool_calls".into(), json!(t));
                }
                if let Some(x) = &c.finish_reason {
                    m.insert("finish_reason".into(), json!(x));
                }
                if let Some(x) = &c.reasoning {
                    m.insert("reasoning".into(), json!(x));
                }
                Value::Object(m)
            }
            StreamEvent::Passthrough { provider_id, passthrough, prompt_tokens, started_at } => json!({
                "type": "passthrough",
                "providerId": provider_id,
                "passthrough": { "mode": passthrough.mode.as_str() },
                "promptTokens": json_num(*prompt_tokens),
                "startedAt": started_at,
            }),
            StreamEvent::Final(x) => {
                let mut m = Map::new();
                m.insert("type".into(), json!("final"));
                m.insert("response".into(), json!(x.response));
                m.insert("tokenUsage".into(), json_num(x.token_usage));
                if let Some(p) = x.prompt_tokens {
                    m.insert("promptTokens".into(), json_num(p));
                }
                if let Some(c) = x.completion_tokens {
                    m.insert("completionTokens".into(), json_num(c));
                }
                m.insert("providerId".into(), json!(x.provider_id));
                m.insert("latency".into(), json_num(x.latency));
                if let Some(p) = x.provider_latency {
                    m.insert("providerLatency".into(), json_num(p));
                }
                if x.provider_latency.is_some() {
                    m.insert("observedSpeedTps".into(), x.observed_speed_tps.map(json_num).unwrap_or(Value::Null));
                }
                if let Some(t) = &x.tool_calls {
                    m.insert("tool_calls".into(), json!(t));
                }
                if let Some(f) = &x.finish_reason {
                    m.insert("finish_reason".into(), json!(f));
                }
                Value::Object(m)
            }
        }
    }
}

/// The async generator of `handleStreamingMessages`. Setup errors arrive as the
/// first item; an `Err` item ends the stream. Dropping it cancels the work.
pub type HandlerStream = BoxStream<'static, anyhow::Result<StreamEvent>>;

// ---------------------------------------------------------------------------
// Error helpers
// ---------------------------------------------------------------------------

fn detailed(message: impl Into<String>) -> DetailedError {
    DetailedError::new(message)
}

/// `isGeminiUnsupportedRemoteMediaUrlError(error)`
fn is_gemini_unsupported_remote_media_url_error(v: &Value) -> bool {
    let message = v.get("message").filter(|m| truthy(Some(m))).map(crate::support::js::js_string).unwrap_or_default().to_lowercase();
    let code = v.get("code").filter(|m| truthy(Some(m))).map(crate::support::js::js_string).unwrap_or_default().to_uppercase();
    code == "GEMINI_UNSUPPORTED_REMOTE_MEDIA_URL"
        || message.contains("gemini:invalid_argument:unsupported_remote_media_url")
        || message.contains("cannot fetch content from the provided url")
}

/// `isProviderSwitchWorthlessError(error)`
pub(crate) fn is_provider_switch_worthless_error(v: &Value) -> bool {
    v.get("providerSwitchWorthless") == Some(&Value::Bool(true))
        || v.get("requestRetryWorthless") == Some(&Value::Bool(true))
        || is_gemini_unsupported_remote_media_url_error(v)
}

/// `isNonRetryableRequestError(error)`
pub(crate) fn is_non_retryable_request_error(v: &Value) -> bool {
    is_provider_switch_worthless_error(v)
}

/// `toProbeSkipReason(error)` (unused by the TS handler itself; kept for callers).
pub(crate) fn to_probe_skip_reason(v: &Value) -> &'static str {
    if is_provider_switch_worthless_error(v) {
        return "unsupported";
    }
    let message = v.get("message").filter(|m| truthy(Some(m))).map(crate::support::js::js_string).unwrap_or_default().to_lowercase();
    if message.contains("rate limit") || v.get("status").and_then(Value::as_f64) == Some(429.0) {
        return "rate limit";
    }
    if message.contains("timeout") || message.contains("timed out") {
        return "timeout";
    }
    "unsupported"
}

/// `toNonRetryableRequestErrorMessage(error)`
fn to_non_retryable_request_error_message(v: &Value) -> String {
    let client = v.get("clientMessage").filter(|m| truthy(Some(m))).map(crate::support::js::js_string).unwrap_or_default();
    if !client.trim().is_empty() {
        return client.trim().to_string();
    }
    if is_gemini_unsupported_remote_media_url_error(v) {
        return "Invalid request: one or more remote media URLs could not be fetched by the selected provider. Use a publicly accessible URL or inline/base64 media content.".into();
    }
    match v.get("message") {
        Some(m) if truthy(Some(m)) => crate::support::js::js_string(m),
        _ => "Invalid request".into(),
    }
}

/// `buildNonRetryableRequestError(error)`
pub(crate) fn build_non_retryable_request_error(v: &Value) -> anyhow::Error {
    let message = to_non_retryable_request_error_message(v);
    let status_raw = [v.get("status"), v.get("statusCode")].into_iter().flatten().find(|x| !x.is_null()).map(crate::support::js::js_number).unwrap_or(400.0);
    let status = if status_raw.is_finite() && status_raw > 0.0 { status_raw } else { 400.0 };
    let code = v.get("code").filter(|c| truthy(Some(c))).cloned().unwrap_or_else(|| json!("INVALID_REQUEST"));
    anyhow::Error::new(
        detailed(message.clone())
            .with("status", json_num(status))
            .with("code", code)
            .with("retryable", false)
            .with("clientMessage", message)
            .with("providerSwitchWorthless", true)
            .with("requestRetryWorthless", true),
    )
}

fn deadline_error(deadline_ms: f64) -> anyhow::Error {
    anyhow::anyhow!("Request deadline exceeded ({}ms)", js_number_to_string(deadline_ms))
}

fn is_auth_failure(v: &Value) -> bool {
    let code = v.get("code").and_then(Value::as_str).unwrap_or("");
    is_invalid_provider_credential_error(v)
        || v.get("authFailure") == Some(&Value::Bool(true))
        || matches!(code, "GEMINI_CATALOG_AUTH_DISABLED" | "GEMINI_API_DISABLED" | "GEMINI_PROJECT_AUTH_FAILURE" | "GEMINI_INVALID_API_KEY")
}

/// `normalizeUsage(usage, fallbackInput, fallbackOutput)`
pub(crate) fn normalize_usage(usage: Option<&ProviderUsage>, fallback_input: f64, fallback_output: f64) -> (f64, f64) {
    let prompt = usage.and_then(|u| u.prompt_tokens);
    let completion = usage.and_then(|u| u.completion_tokens);
    let total = usage.and_then(|u| u.total_tokens).filter(|t| !t.is_nan());
    let mut input = prompt.unwrap_or(fallback_input);
    let mut output = completion.unwrap_or(fallback_output);
    if let Some(total) = total {
        match (prompt.is_some(), completion.is_some()) {
            (true, false) | (false, false) => output = (total - input).max(0.0),
            (false, true) => input = (total - output).max(0.0),
            _ => {}
        }
    }
    (js_round(input).max(0.0), js_round(output).max(0.0))
}

fn has_meaningful_result(r: &ProviderResponse) -> bool {
    !r.response.trim().is_empty() || r.tool_calls.as_ref().is_some_and(|t| !t.is_empty()) || r.reasoning.as_ref().is_some_and(|x| !x.trim().is_empty())
}

/// The small `modelStats` view the scheduler reads.
fn model_stats_view(c: &Candidate, model_id: &str) -> Option<Value> {
    let m = c.model(model_id)?;
    let mut v = Map::new();
    for k in ["rate_limit_rps", "rate_limit_requests", "rate_limit_window_ms"] {
        if let Some(x) = m.extra.get(k) {
            v.insert(k.into(), x.clone());
        }
    }
    Some(Value::Object(v))
}

fn stats_num(v: Option<&Value>, key: &str) -> Option<f64> {
    v.and_then(|m| m.get(key)).and_then(Value::as_f64)
}

/// Build `messageForProvider`: `{ ...lastMessage, ...overrides, model: { id } }` plus the
/// normalized history when there is more than one message or any role.
fn build_message_for_provider(messages: &[IMessage], overrides: &Map<String, Value>, model_id: &str) -> anyhow::Result<IMessage> {
    let last = messages.last().ok_or_else(|| anyhow::anyhow!("Invalid arguments"))?;
    let mut message = if overrides.is_empty() {
        last.clone()
    } else {
        let mut base = serde_json::to_value(last)?;
        let merged = {
            let mut m = base.clone();
            if let Some(obj) = m.as_object_mut() {
                for (k, v) in overrides {
                    obj.insert(k.clone(), v.clone());
                }
            }
            m
        };
        match serde_json::from_value::<IMessage>(merged) {
            Ok(m) => m,
            Err(_) => {
                for (k, v) in overrides {
                    let mut trial = base.clone();
                    if let Some(obj) = trial.as_object_mut() {
                        obj.insert(k.clone(), v.clone());
                    }
                    if serde_json::from_value::<IMessage>(trial.clone()).is_ok() {
                        base = trial;
                    } else {
                        tracing::warn!("[MessageOverrides] Ignoring override '{k}' with an incompatible value.");
                    }
                }
                serde_json::from_value(base)?
            }
        }
    };
    message.model = MessageModel { id: model_id.to_string() };
    let has_role = messages.iter().any(|m| m.role.as_deref().is_some_and(|r| !r.trim().is_empty()));
    if messages.len() > 1 || has_role {
        message.messages = Some(
            messages
                .iter()
                .map(|m| ChatMessage {
                    role: m.role.as_deref().filter(|r| !r.trim().is_empty()).unwrap_or("user").to_string(),
                    content: m.content.clone(),
                    tool_calls: m.tool_calls.clone().filter(|t| !t.is_empty()),
                    tool_call_id: m.tool_call_id.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string),
                    name: m.name.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string),
                    extra: Map::new(),
                })
                .collect(),
        );
    }
    Ok(message)
}

// ---------------------------------------------------------------------------
// Request preparation
// ---------------------------------------------------------------------------

pub(crate) struct Prepared<'a> {
    pub model_id: String,
    pub messages: Cow<'a, [IMessage]>,
    pub required: Vec<String>,
    pub ctx: SelectionCtx,
    pub candidates: Vec<Candidate>,
    pub breakdown: TokenBreakdown,
    pub input_estimate: f64,
    pub gemini_limit: f64,
    pub message_for_provider: IMessage,
}

impl MessageHandler {
    /// `resolveModelIdForRequest(modelId)`
    pub(crate) async fn resolve_model_id_for_request(&self, model_id: &str) -> anyhow::Result<String> {
        let raw = model_id.trim().to_string();
        if raw.is_empty() {
            return Ok(raw);
        }
        let caps = self.capabilities();
        if caps.is_empty() {
            return Ok(raw);
        }
        let mut candidates: Vec<String> = Vec::new();
        let mut add = |v: &str| {
            if !v.is_empty() && !candidates.iter().any(|c| c == v) {
                candidates.push(v.to_string());
            }
        };
        add(&raw);
        let lower = raw.to_lowercase();
        add(&lower);
        for s in [&raw, &lower] {
            if let Some(i) = s.rfind('/') {
                if i > 0 && i + 1 < s.len() {
                    add(&s[i + 1..]);
                }
            }
        }
        for c in &candidates {
            if caps.contains_key(c) {
                if *c != raw {
                    tracing::info!("[ModelNormalize] Resolved requested model '{raw}' -> '{c}'.");
                }
                return Ok(c.clone());
            }
        }
        let providers = self.providers_snapshot().await;
        for c in &candidates {
            if !providers.iter().any(|p| p.models.contains_key(c)) {
                continue;
            }
            if *c != raw {
                tracing::warn!("[ModelNormalize] Capability map miss for '{raw}', but live providers support '{c}'. Using provider-backed fallback.");
            } else {
                tracing::warn!("[ModelNormalize] Capability map miss for '{raw}', but live providers still advertise it. Using raw model id.");
            }
            return Ok(c.clone());
        }
        Err(anyhow::Error::new(
            detailed(format!("Model not found: {raw}. No provider (active or disabled) supports model {raw}.")).with("code", "model_not_found"),
        ))
    }

    /// `relaxUnsupportedToolCalling(modelId, messages)`
    fn relax_unsupported_tool_calling<'a>(&self, model_id: &str, messages: &'a [IMessage]) -> Cow<'a, [IMessage]> {
        let normalized = normalize_model_id(model_id);
        if !normalized.starts_with("gemini-") {
            return Cow::Borrowed(messages);
        }
        if self.capabilities().get(&normalized).is_some_and(|c| c.iter().any(|x| x == "tool_calling")) {
            return Cow::Borrowed(messages);
        }
        let needs = |m: &IMessage| m.tools.as_ref().is_some_and(|t| !t.is_empty()) || m.tool_choice.is_some();
        if !messages.iter().any(needs) {
            return Cow::Borrowed(messages);
        }
        tracing::warn!("[CapabilityRelax] {normalized} does not support tool_calling; dropping tools/tool_choice for this request.");
        Cow::Owned(
            messages
                .iter()
                .map(|m| {
                    if needs(m) {
                        let mut n = m.clone();
                        n.tools = None;
                        n.tool_choice = None;
                        n
                    } else {
                        m.clone()
                    }
                })
                .collect(),
        )
    }

    /// `validateModelCapabilities(modelId, messages)`
    fn validate_model_capabilities(&self, model_id: &str, required: &[String]) -> anyhow::Result<()> {
        let caps = self.capabilities();
        let Some(caps) = caps.get(model_id).filter(|c| !c.is_empty()) else { return Ok(()) };
        let missing: Vec<&str> = required.iter().filter(|r| !caps.contains(r)).map(String::as_str).collect();
        if !missing.is_empty() {
            anyhow::bail!("Model {model_id} missing required capabilities: {}", missing.join(", "));
        }
        Ok(())
    }

    /// `getGeminiInputTokenLimit(modelId)`
    fn get_gemini_input_token_limit(&self, model_id: &str) -> f64 {
        match GeminiAI::get_model_token_limits(model_id).and_then(|l| l.input_token_limit) {
            Some(l) if l.is_finite() && l > 0.0 => l,
            _ => self.cfg.gemini_input_token_limit,
        }
    }

    /// `buildInputTokenLimitError(estimate, breakdown, limit)`
    fn build_input_token_limit_error(estimate: f64, breakdown: &TokenBreakdown, limit: f64) -> anyhow::Error {
        let has_image = breakdown.image_tokens > 0.0;
        let has_audio = breakdown.audio_tokens > 0.0;
        let hint = if has_image {
            " Image input appears too large; reduce image size or use a smaller image."
        } else if has_audio {
            " Audio input appears too large; reduce audio size or duration."
        } else {
            ""
        };
        let message = format!(
            "Input token count exceeds the maximum number of tokens allowed {}. Estimated input tokens: {}.{hint}",
            js_number_to_string(limit),
            js_number_to_string(estimate)
        );
        anyhow::Error::new(
            detailed(message)
                .with("code", "INPUT_TOKENS_EXCEEDED")
                .with("inputTokenEstimate", json_num(estimate))
                .with("inputTokenLimit", json_num(limit))
                .with("imageTokenEstimate", json_num(breakdown.image_tokens))
                .with("audioTokenEstimate", json_num(breakdown.audio_tokens))
                .with("hasImageInput", has_image)
                .with("hasAudioInput", has_audio)
                .with("status", 400)
                .with("retryable", false)
                .with("requestRetryWorthless", true),
        )
    }

    /// `clearGeminiModelNegativeCache(modelId)`
    async fn clear_gemini_model_negative_cache(&self, model_id: &str) {
        if is_gemini_model_id(model_id) {
            self.state.clear_model_negative_cache_entry(model_id).await;
        }
    }

    /// `getGeminiModelNegativeCacheError(modelId)`
    async fn get_gemini_model_negative_cache_error(&self, model_id: &str) -> Option<anyhow::Error> {
        if !is_gemini_model_id(model_id) {
            return None;
        }
        let entry = self.state.get_model_negative_cache_entry(model_id).await?;
        if entry.reason == "rate_limit" {
            self.state.clear_model_negative_cache_entry(model_id).await;
            return None;
        }
        tracing::warn!("[GeminiModelNegativeCache] Short-circuiting {} with cached {} state.", entry.model_id, entry.reason);
        let mut e = detailed(entry.message.clone())
            .with("status", entry.status_code)
            .with("statusCode", entry.status_code)
            .with("code", entry.code)
            .with("modelId", entry.model_id.clone());
        if entry.status_code == 429 {
            let retry = entry.retry_after_ms.unwrap_or(self.cfg.gemini_model_negative_cache_rate_limit_floor_ms).ceil().max(1.0);
            e = e
                .with("retryAfterMs", json_num(retry))
                .with("retryAfterSeconds", json_num((retry / 1000.0).ceil().max(1.0)))
                .with("allSkippedByRateLimit", true);
        }
        Some(anyhow::Error::new(e))
    }

    /// `cacheGeminiModelNegativeOutcome(modelId, lastError, nextCooldownMs)`
    async fn cache_gemini_model_negative_outcome(&self, model_id: &str, last_error: Option<&Value>) {
        if !is_gemini_model_id(model_id) {
            return;
        }
        let normalized = normalize_model_id(model_id);
        if let Some(err) = last_error {
            if is_model_access_error(err) && is_gemini_retired_model_message(&error_message_text(err)) {
                self.state
                    .set_model_negative_cache_entry(
                        ModelNegativeCacheEntry {
                            model_id: normalized.clone(),
                            reason: "model_not_found",
                            status_code: 404,
                            code: "model_not_found",
                            message: format!("Gemini model {normalized} is no longer available to new users."),
                            retry_after_ms: None,
                            expires_at: 0,
                        },
                        self.cfg.gemini_model_negative_cache_not_found_ms,
                    )
                    .await;
            }
        }
    }

    /// Everything `handleMessages` / `handleStreamingMessages` do before the attempt loop.
    async fn prepare<'a>(&self, messages: &'a [IMessage], model_id: &str, api_key: &str, options: &HandleOptions, stream: bool) -> anyhow::Result<Prepared<'a>> {
        if messages.is_empty() || model_id.is_empty() || api_key.is_empty() {
            anyhow::bail!(if stream { "Invalid arguments for streaming" } else { "Invalid arguments" });
        }
        let model_id = apply_model_reroute(model_id);
        self.refresh_model_capabilities().await;
        let model_id = self.resolve_model_id_for_request(&model_id).await?;
        if let Some(err) = self.get_gemini_model_negative_cache_error(&model_id).await {
            return Err(err);
        }
        let messages = self.relax_unsupported_tool_calling(&model_id, messages);
        let required = detect_required_capabilities(&messages, &model_id);
        self.validate_model_capabilities(&model_id, &required)?;

        let validation = validate_api_key_and_usage_with(&self.dm, api_key).await?;
        let (user, tier) = match (validation.valid, validation.user_data, validation.tier_limits) {
            (true, Some(u), Some(t)) => (u, t),
            (_, _, _) => {
                let error = validation.error.clone();
                if stream {
                    anyhow::bail!("Unauthorized: {}", error.filter(|e| !e.is_empty()).unwrap_or_else(|| "Invalid key/config.".into()));
                }
                let text = error.unwrap_or_else(|| "undefined".into());
                if text.contains("limit reached") {
                    anyhow::bail!("Limit reached: {text}");
                }
                anyhow::bail!("Unauthorized: {text}");
            }
        };
        let user_tier = user.tier();
        assert_model_allowed_for_tier(&model_id, Some(&Value::Object(tier.clone()))).map_err(anyhow::Error::new)?;

        let all = self.providers_snapshot().await;
        let mut ctx = SelectionCtx { all, model_id: model_id.clone(), recovered: HashSet::new() };
        let candidates = match self.prepare_candidate_providers(&mut ctx, &tier, user_tier.as_deref()) {
            Ok(c) => c,
            Err(err) => {
                if is_gemini_model_id(&model_id) && err.to_string().to_lowercase().contains("no currently active provider supports model") {
                    self.cache_gemini_model_negative_outcome(&model_id, None).await;
                    if let Some(cached) = self.get_gemini_model_negative_cache_error(&model_id).await {
                        return Err(cached);
                    }
                }
                return Err(err);
            }
        };
        let candidates = self.filter_providers_by_capability_skips(candidates, &model_id, &required);
        let mut candidates = self.prefer_stable_tool_calling_providers(candidates, &model_id, &required);
        {
            let probe = RemoteMediaProbe::new(&messages);
            let has_remote = || probe.get();
            let filtered: Vec<Candidate> = candidates.iter().filter(|c| !should_skip_gemini_provider_for_message(&c.p, Some(&has_remote))).cloned().collect();
            if !filtered.is_empty() {
                candidates = filtered;
            }
        }
        if candidates.is_empty() {
            anyhow::bail!("No providers available for model {model_id} after capability filtering.");
        }

        let breakdown = estimate_tokens_from_messages_breakdown(&messages);
        let input_estimate = breakdown.total;
        let gemini_limit = self.get_gemini_input_token_limit(&model_id);
        if input_estimate > gemini_limit && candidates.iter().all(|c| is_gemini_family_provider(c.id())) {
            return Err(Self::build_input_token_limit_error(input_estimate, &breakdown, gemini_limit));
        }
        let message_for_provider = build_message_for_provider(&messages, &options.message_overrides, &model_id)?;
        Ok(Prepared { model_id, messages, required, ctx, candidates, breakdown, input_estimate, gemini_limit, message_for_provider })
    }
}

// ---------------------------------------------------------------------------
// The attempt loop state
// ---------------------------------------------------------------------------

struct LastError {
    message: String,
    value: Value,
}

enum Pre {
    Skip,
    Deadline,
    Proceed(Candidate),
}

enum Flow {
    Continue,
    Break,
    Throw(anyhow::Error),
}

struct Run<'a> {
    h: Arc<MessageHandler>,
    stream: bool,
    request_id: Option<String>,
    api_key_hash: String,
    allow_probe: bool,
    probe_used: bool,
    last_error: Option<LastError>,
    tried: Vec<String>,
    tried_set: HashSet<String>,
    blocked: HashSet<String>,
    respect: bool,
    reuse_order: bool,
    skipped_cooldown: u32,
    skipped_blocked: u32,
    skipped_rate_limit: u32,
    disabled_fallback_added: bool,
    start: i64,
    total_candidates: usize,
    budget: f64,
    effective_budget: f64,
    wait_spent: f64,
    next_cooldown: Option<f64>,
    next_early_wake: Option<f64>,
    attempted_since_cooldown: bool,
    gemini_rate_limit_failures: u32,
    p: Prepared<'a>,
}

/// Outcome of one successful non-streaming provider call.
struct SendOutcome {
    response: ProviderResponse,
    entry: Value,
    result: HandlerResult,
}

impl<'a> Run<'a> {
    fn new(h: Arc<MessageHandler>, p: Prepared<'a>, options: &HandleOptions, api_key: &str, stream: bool) -> Run<'a> {
        let cfg = h.cfg.clone();
        let budget = match options.rate_limit_wait_budget_ms {
            Some(b) if b.is_finite() => b.floor().max(0.0),
            _ => cfg.rate_limit_total_wait_budget_ms,
        };
        let respect = !cfg.rate_limit_skip_wait;
        // A dedupe marker only (keys are high-entropy): cheap SHA-256, not the PBKDF2 id.
        let api_key_hash = {
            use sha2::Digest;
            hex::encode(&sha2::Sha256::digest(api_key.as_bytes())[..6])
        };
        Run {
            stream,
            request_id: options.request_id.clone(),
            api_key_hash,
            allow_probe: options.allow_stale_cooldown_probe,
            probe_used: false,
            last_error: None,
            tried: Vec::new(),
            tried_set: HashSet::new(),
            blocked: HashSet::new(),
            respect,
            reuse_order: respect && cfg.rate_limit_wait_per_message,
            skipped_cooldown: 0,
            skipped_blocked: 0,
            skipped_rate_limit: 0,
            disabled_fallback_added: false,
            start: now_ms(),
            total_candidates: p.candidates.len(),
            budget,
            effective_budget: budget,
            wait_spent: 0.0,
            next_cooldown: None,
            next_early_wake: None,
            attempted_since_cooldown: false,
            gemini_rate_limit_failures: 0,
            p,
            h,
        }
    }

    fn model_id(&self) -> &str {
        &self.p.model_id
    }

    fn deadline_ms(&self) -> f64 {
        self.h.cfg.request_deadline_ms
    }

    fn try_probe(&mut self, provider_id: &str, reason: &str) -> bool {
        if !self.allow_probe || self.probe_used {
            return false;
        }
        self.probe_used = true;
        tracing::warn!(
            "[CooldownProbe] Ignoring {reason} once for internal {}request on {provider_id}/{}.",
            if self.stream { "streaming " } else { "" },
            self.p.model_id
        );
        true
    }

    /// `nextCooldownMs = min(nextCooldownMs, ms)` with the early-wake bookkeeping.
    fn note_cooldown(&mut self, ms: f64, early_wake: Option<f64>, replace_only_if_smaller: bool) {
        match self.next_cooldown {
            None => {
                self.next_cooldown = Some(ms);
                self.next_early_wake = early_wake;
            }
            Some(cur) if ms < cur => {
                self.next_cooldown = Some(ms);
                self.next_early_wake = early_wake;
            }
            Some(cur) if !replace_only_if_smaller && ms == cur => {
                self.next_early_wake = early_wake;
            }
            _ => {}
        }
    }

    /// The per-candidate checks before an attempt.
    async fn precheck(&mut self, idx: usize) -> Pre {
        let h = self.h.clone();
        let deadline = self.deadline_ms();
        let elapsed = (now_ms() - self.start) as f64;
        if deadline > 0.0 && elapsed >= deadline {
            tracing::warn!(
                "{}equest deadline ({}ms) exceeded after {}ms and {} provider(s) for model {}. Aborting.",
                if self.stream { "Streaming r" } else { "R" },
                js_number_to_string(deadline),
                elapsed,
                self.tried_set.len(),
                self.p.model_id
            );
            if self.last_error.is_none() {
                let e = deadline_error(deadline);
                self.last_error = Some(LastError { message: e.to_string(), value: anyhow_to_value(&e) });
            }
            return Pre::Deadline;
        }
        let cand = self.p.candidates[idx].clone();
        let pid = cand.p.id.clone();
        let key = cand.api_key().to_string();
        let model = self.p.model_id.clone();
        let stats = model_stats_view(&cand, &model);

        if let Some(remaining) = h.state.get_provider_fast_skip_remaining_ms(&pid) {
            if !self.try_probe(&pid, "provider fast-skip") {
                self.skipped_cooldown += 1;
                self.note_cooldown(remaining, None, true);
                return Pre::Skip;
            }
        }
        if !key.is_empty() {
            if let Some(remaining) = h.state.get_api_key_cooldown_ms_for_model(&key, &model).await {
                if !self.try_probe(&pid, "api-key cooldown") {
                    self.skipped_cooldown += 1;
                    if self.respect {
                        self.note_cooldown(remaining, None, false);
                    }
                    return Pre::Skip;
                }
            }
        }
        if let Some(d) = h.state.get_distributed_provider_cooldown_ms(&pid, &model).await.filter(|d| *d > 0.0) {
            if !self.try_probe(&pid, "distributed provider cooldown") {
                self.skipped_rate_limit += 1;
                self.note_cooldown(d, None, true);
                return Pre::Skip;
            }
        }
        if !key.is_empty() && self.blocked.contains(&key) {
            self.skipped_blocked += 1;
            return Pre::Skip;
        }
        if self.respect {
            let wait = h.state.get_provider_rate_limit_wait_ms(
                &pid,
                &model,
                stats_num(stats.as_ref(), "rate_limit_rps"),
                stats_num(stats.as_ref(), "rate_limit_requests"),
                stats_num(stats.as_ref(), "rate_limit_window_ms"),
            );
            if wait.wait_ms > 0.0 && !self.try_probe(&pid, "provider rate-limit window") {
                self.skipped_rate_limit += 1;
                self.note_cooldown(wait.wait_ms, wait.early_wake_ms, true);
                return Pre::Skip;
            }
            let permit = h.state.acquire_distributed_provider_permit(&pid, &model, stats.as_ref()).await;
            if !permit.allowed && !self.try_probe(&pid, "distributed provider permit wait") {
                self.skipped_rate_limit += 1;
                self.note_cooldown(permit.wait_ms, None, true);
                return Pre::Skip;
            }
        }
        if self.tried_set.contains(&pid) {
            return Pre::Skip;
        }
        self.tried_set.insert(pid.clone());
        self.tried.push(pid.clone());
        self.attempted_since_cooldown = true;
        if is_gemini_family_provider(&pid) && self.p.input_estimate > self.p.gemini_limit {
            let e = MessageHandler::build_input_token_limit_error(self.p.input_estimate, &self.p.breakdown, self.p.gemini_limit);
            self.last_error = Some(LastError { message: e.to_string(), value: anyhow_to_value(&e) });
            return Pre::Skip;
        }
        Pre::Proceed(cand)
    }

    /// One non-streaming provider call plus the latency/speed accounting.
    async fn send(&self, cand: &Candidate, client: &Arc<dyn AiProvider>) -> anyhow::Result<SendOutcome> {
        let cfg = &self.h.cfg;
        let model = self.model_id();
        let pid = cand.id();
        let stats = cand.model(model);
        let speed_estimate = match stats {
            Some(m) if m.avg_token_speed.is_some_and(|s| s > 0.0) => m.avg_token_speed.unwrap_or(cfg.default_generation_speed),
            Some(m) if m.token_generation_speed > 0.0 => m.token_generation_speed,
            _ => cfg.default_generation_speed,
        };
        self.h.state.mark_provider_rate_limit_start(pid, model);
        let attempt_start = now_ms();
        let call = client.send_message(&self.p.message_for_provider);
        let deadline = self.deadline_ms();
        let response = if deadline > 0.0 {
            let remaining = (deadline - (attempt_start - self.start) as f64).max(1_000.0);
            match tokio::time::timeout(Duration::from_millis(remaining as u64), call).await {
                Ok(r) => r?,
                Err(_) => return Err(deadline_error(deadline)),
            }
        } else {
            call.await?
        };
        let duration = (now_ms() - attempt_start) as f64;
        let estimated_output = estimate_tokens_from_text(&response.response, Direction::Output);
        let (input, output) = normalize_usage(response.usage.as_ref(), self.p.input_estimate, estimated_output);
        let tokens_generated = input + output;
        let generation_tokens = input * cfg.ttft_input_tokens_weight + output * cfg.ttft_output_tokens_weight;
        let avg_tps = if output > 0.0 { output / (duration / 1000.0).max(0.001) } else { 0.0 };
        let effective_tps = if speed_estimate > 0.0 { speed_estimate.min(avg_tps.max(1.0)) } else { avg_tps.max(1.0) };
        let estimated_generation_ms = if effective_tps > 0.0 { generation_tokens / effective_tps * 1000.0 } else { 0.0 };
        let mut ttft = (duration - estimated_generation_ms).max(0.0);
        let max_latency = (duration - cfg.non_stream_min_generation_window_ms).max(0.0);
        if ttft > max_latency {
            ttft = max_latency;
        }
        let mut provider_latency = js_round(ttft).min(duration).max(0.0);
        if provider_latency == 0.0 && duration > 0.0 && output > 0.0 {
            provider_latency = cfg.non_stream_min_ttft_ms.max(1.0).min(duration);
        }
        let mut observed: Option<f64> = None;
        let speed_window = (duration - provider_latency).max(1.0);
        if output > 0.0 && speed_window > 0.0 {
            let mut speed = output / (speed_window / 1000.0).max(0.001);
            if speed_window < cfg.non_stream_min_generation_window_ms && avg_tps > 0.0 {
                speed = avg_tps;
            }
            if speed.is_finite() && speed > 0.0 {
                observed = Some(speed);
            }
        }
        let entry = self.response_entry(duration, input, output, tokens_generated, Some(provider_latency), observed);
        let result = HandlerResult {
            response: response.response.clone(),
            latency: response.latency,
            token_usage: tokens_generated,
            prompt_tokens: input,
            completion_tokens: output,
            provider_id: pid.to_string(),
            tool_calls: response.tool_calls.clone(),
            finish_reason: response.finish_reason.clone(),
            reasoning: response.reasoning.clone(),
        };
        Ok(SendOutcome { response, entry, result })
    }

    fn response_entry(&self, response_time: f64, input: f64, output: f64, tokens: f64, provider_latency: Option<f64>, observed: Option<f64>) -> Value {
        let mut m = Map::new();
        m.insert("timestamp".into(), json!(now_ms()));
        m.insert("response_time".into(), json_num(response_time));
        m.insert("input_tokens".into(), json_num(input));
        m.insert("output_tokens".into(), json_num(output));
        m.insert("tokens_generated".into(), json_num(tokens));
        m.insert("provider_latency".into(), provider_latency.map(json_num).unwrap_or(Value::Null));
        m.insert("observed_speed_tps".into(), observed.map(json_num).unwrap_or(Value::Null));
        m.insert("apiKeyHash".into(), json!(self.api_key_hash));
        if let Some(r) = &self.request_id {
            m.insert("request_id".into(), json!(r));
        }
        Value::Object(m)
    }

    /// Success bookkeeping shared by every path.
    async fn on_success(&self, cand: &Candidate, entry: Value) {
        self.h.update_stats_in_background(cand.id(), self.model_id(), Some(entry), false, None);
        if is_gemini_family_provider(cand.id()) {
            self.h.clear_gemini_model_negative_cache(self.model_id()).await;
        }
        self.h.state.clear_provider_fast_skip(cand.id());
    }

    fn log_provider_error(&self, cand: &Candidate, err: &anyhow::Error) {
        let value = anyhow_to_value(err);
        // `__providerUniqueLogged`: the client already recorded this failure.
        let already_logged = value.get("__providerUniqueLogged") == Some(&Value::Bool(true));
        if !self.stream {
            tracing::error!("Error during sendMessage with {}/{}: {}", cand.id(), self.model_id(), sanitize_provider_error_text(&format!("{err:#}")));
        }
        if already_logged {
            return;
        }
        spawn_log_unique_provider_error(ProviderErrorLogContext {
            provider: cand.id().to_string(),
            operation: if self.stream { "sendMessageStream".into() } else { "sendMessage".into() },
            model_id: Some(self.model_id().to_string()),
            endpoint: Some(cand.p.provider_url.clone()).filter(|u| !u.is_empty()),
            latency_ms: None,
            error: value,
            extra: None,
        });
    }

    /// Everything after a failed attempt (stats, cooldowns, fast-skip, fallbacks).
    /// `propagate`: stop here and surface the error (output already reached the caller).
    async fn handle_failure(&mut self, idx: usize, cand: &Candidate, err: anyhow::Error, propagate: bool) -> Flow {
        let h = self.h.clone();
        let v = anyhow_to_value(&err);
        let message = error_message_text(&v);
        let clean = sanitize_provider_error_text(&message);
        let pid = cand.id().to_string();
        let key = cand.api_key().to_string();
        let model = self.p.model_id.clone();
        if crate::local_models::is_local_error(&v) {
            // The model on this machine said what is wrong. Its key and its provider are
            // fine, so nothing is blocked; another provider may still serve the model.
            tracing::warn!("Local model {model} failed: {clean}");
            if propagate || idx + 1 >= self.p.candidates.len() {
                return Flow::Throw(err);
            }
            self.last_error = Some(LastError { message, value: v });
            return Flow::Continue;
        }
        h.update_stats_in_background(&pid, &model, None, true, Some(v.clone()));
        if self.stream {
            tracing::warn!("Stream failed for provider {pid}. Error: {clean}. Trying next provider if available...");
        } else {
            tracing::warn!("Provider {pid} failed for model {model}. Error: {clean}. Trying next provider if available...");
        }
        self.last_error = Some(LastError { message: message.clone(), value: v.clone() });

        let auth_ms = h.cfg.provider_auth_failure_fast_skip_ms;
        if is_auth_failure(&v) {
            if !key.is_empty() {
                self.blocked.insert(key.clone());
                if self.respect {
                    h.state.set_api_key_cooldown_for_model(&key, &model, Some(auth_ms)).await;
                }
            }
            h.state.set_distributed_provider_cooldown(&pid, &model, Some(auth_ms)).await;
            h.state.mark_provider_fast_skip(&pid, Some(if message.is_empty() { "provider auth failure" } else { &message }), None);
        }
        let rate_limited = is_rate_limit_or_quota_error(&v);
        if rate_limited {
            let retry_after = extract_retry_after_ms(&message).map(|r| r as f64);
            let stats = model_stats_view(cand, &model);
            let cooldown = h.state.resolve_provider_cooldown_ms(&pid, stats.as_ref(), retry_after);
            if !key.is_empty() {
                self.blocked.insert(key.clone());
                if self.respect {
                    h.state.set_api_key_cooldown_for_model(&key, &model, cooldown).await;
                }
            }
            h.state.set_distributed_provider_cooldown(&pid, &model, cooldown).await;
            tracing::warn!("Rate limit/quota hit for {pid}; skipping this key for the remainder of the request.");
            if let Some(c) = cooldown.filter(|c| *c > 0.0) {
                if self.respect {
                    self.note_cooldown(c, None, false);
                }
            }
        }
        if is_non_retryable_request_error(&v) {
            return Flow::Throw(build_non_retryable_request_error(&v));
        }
        if propagate {
            return Flow::Throw(err);
        }
        if rate_limited && is_gemini_family_provider(&pid) {
            self.gemini_rate_limit_failures += 1;
            let max = h.cfg.gemini_max_rate_limit_failures_per_request;
            if max > 0 && self.gemini_rate_limit_failures >= max {
                tracing::warn!(
                    "[GeminiRateLimitBudget] Stopping {model} after {} Gemini rate-limit/quota failures in one {}request.",
                    self.gemini_rate_limit_failures,
                    if self.stream { "streaming " } else { "" }
                );
                return Flow::Break;
            }
        }
        if is_insufficient_credits_error(&v) {
            let added = h.append_credit_fallback_providers(&self.p.ctx, &mut self.p.candidates, cand, &self.p.required, &self.tried_set);
            if added > 0 {
                tracing::warn!("Insufficient credits on {pid}; added {added} fallback provider(s) for model {model}.");
            }
        } else if rate_limited || is_transient_provider_gateway_error(&v) {
            let signal = if rate_limited { "cooldown" } else { "transient" };
            let added = h.append_recent_failure_fallback_providers(&self.p.ctx, &mut self.p.candidates, cand, &self.p.required, &self.tried_set, Some(signal));
            if added > 0 {
                tracing::warn!("Transient provider failure on {pid}; added {added} fresh sibling fallback provider(s) for model {model}.");
            }
        }
        if !self.disabled_fallback_added && idx + 1 == self.p.candidates.len() {
            let added = h.append_disabled_fallback_providers(&self.p.ctx, &mut self.p.candidates, &self.p.required, &self.tried_set);
            if added > 0 {
                self.disabled_fallback_added = true;
                tracing::warn!(
                    "All active {}providers failed for model {model}. Trying {added} disabled provider(s) as last resort.",
                    if self.stream { "streaming " } else { "" }
                );
            }
        }
        Flow::Continue
    }

    /// `waitForCooldownOrDeadline(cooldownMs, start, deadline, true, earlyWakeMs)`
    async fn wait_for_cooldown_or_deadline(&self, cooldown_ms: f64, early_wake_ms: Option<f64>) -> bool {
        let cfg = &self.h.cfg;
        let has_explicit = cooldown_ms.is_finite() && cooldown_ms > 0.0;
        if !cfg.rate_limit_wait_per_message && !has_explicit {
            return false;
        }
        let base = if has_explicit { cooldown_ms.ceil() } else { cfg.provider_cooldown_ms };
        if base <= 0.0 {
            return false;
        }
        let early = if has_explicit { early_wake_ms.unwrap_or(0.0).floor().max(0.0) } else { 0.0 };
        let adjusted = (base - early).max(0.0).max(base.min(cfg.min_cooldown_wait_ms));
        let capped = adjusted.min(cfg.rate_limit_wait_max_ms);
        let deadline = self.deadline_ms();
        let remaining = if deadline > 0.0 { deadline - (now_ms() - self.start) as f64 } else { f64::INFINITY };
        if remaining <= 0.0 {
            return false;
        }
        if capped <= 0.0 {
            return true;
        }
        let wait = capped.min(remaining.max(0.0));
        if wait <= 0.0 {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(wait.ceil() as u64)).await;
        true
    }

    /// `maybeExtendGeminiRateLimitWaitBudget(...)`
    fn maybe_extend_gemini_rate_limit_wait_budget(&self, current: f64) -> f64 {
        let cfg = &self.h.cfg;
        let Some(next) = self.next_cooldown.filter(|n| n.is_finite() && *n > 0.0) else { return current };
        if cfg.gemini_rate_limit_total_wait_budget_ms <= current
            || self.p.candidates.is_empty()
            || !self.p.candidates.iter().all(|c| is_gemini_candidate_provider(&c.p))
        {
            return current;
        }
        let target = cfg.gemini_rate_limit_total_wait_budget_ms.min(current.max(next.ceil()));
        if target <= current {
            return current;
        }
        tracing::warn!(
            "[GeminiWaitBudget] Extending {}wait budget for {} from {}ms to {}ms to honor Gemini retry-after guidance.",
            if self.stream { "streaming " } else { "" },
            self.p.model_id,
            js_number_to_string(current),
            js_number_to_string(target)
        );
        target
    }

    fn memory_profile(&self, label: &str, cooldown: f64, extra: &[(&str, Value)]) {
        let mut m = Map::new();
        if let Some(r) = &self.request_id {
            m.insert("requestId".into(), json!(r));
        }
        m.insert("modelId".into(), json!(self.p.model_id));
        m.insert("stream".into(), json!(self.stream));
        m.insert("cooldownMs".into(), json_num(cooldown));
        for (k, v) in extra {
            m.insert((*k).into(), v.clone());
        }
        log_memory_profile(label, &m);
    }

    /// After a pass over the candidates: wait for the nearest cooldown and go again
    /// when every candidate was skipped for cooldowns and the wait budget allows.
    async fn retry_after_cooldown(&mut self) -> bool {
        let cfg = self.h.cfg.clone();
        let has_skips = self.skipped_cooldown > 0 || self.skipped_rate_limit > 0;
        self.effective_budget = self.maybe_extend_gemini_rate_limit_wait_budget(self.effective_budget);
        let remaining_budget = (self.effective_budget - self.wait_spent).max(0.0);
        let should_retry =
            has_skips && self.respect && cfg.rate_limit_wait_per_message && self.next_cooldown.is_some() && !self.attempted_since_cooldown && remaining_budget > 0.0;
        if !should_retry {
            return false;
        }
        let cooldown = self.next_cooldown.unwrap_or(remaining_budget).min(remaining_budget);
        let started = now_ms();
        let early = self.next_early_wake.map(json_num).unwrap_or(Value::Null);
        self.memory_profile(
            "provider-cooldown-wait:start",
            cooldown,
            &[
                ("waitBudgetRemainingMs", json_num(remaining_budget)),
                ("totalWaitBudgetMs", json_num(self.effective_budget)),
                ("earlyWakeMs", early.clone()),
                ("requestAgeMs", json!(started - self.start)),
            ],
        );
        let waited = self.wait_for_cooldown_or_deadline(cooldown, self.next_early_wake).await;
        let elapsed = (now_ms() - started) as f64;
        self.wait_spent += elapsed;
        self.memory_profile(
            "provider-cooldown-wait:end",
            cooldown,
            &[
                ("waitBudgetRemainingMs", json_num((self.effective_budget - self.wait_spent).max(0.0))),
                ("totalWaitBudgetMs", json_num(self.effective_budget)),
                ("earlyWakeMs", early),
                ("waited", json!(waited)),
                ("waitElapsedMs", json_num(elapsed)),
                ("requestAgeMs", json!(now_ms() - self.start)),
            ],
        );
        if !waited {
            return false;
        }
        if self.reuse_order {
            self.tried.clear();
            self.tried_set.clear();
        }
        self.blocked.clear();
        self.skipped_cooldown = 0;
        self.skipped_blocked = 0;
        self.skipped_rate_limit = 0;
        self.next_cooldown = None;
        self.next_early_wake = None;
        self.attempted_since_cooldown = false;
        true
    }

    /// The descriptive error thrown when no provider served the request.
    async fn final_error(&mut self) -> anyhow::Error {
        let model = self.p.model_id.clone();
        let attempted = self.tried.len();
        let all_skipped = attempted == 0 && (self.skipped_cooldown > 0 || self.skipped_blocked > 0 || self.skipped_rate_limit > 0);
        let last_message = self.last_error.as_ref().map(|e| sanitize_provider_error_text(&e.message));
        let detail = if all_skipped {
            let mut parts = Vec::new();
            if self.skipped_cooldown > 0 {
                parts.push(format!("{} rate-limited/cooling down", self.skipped_cooldown));
            }
            if self.skipped_blocked > 0 {
                parts.push(format!("{} blocked by key", self.skipped_blocked));
            }
            if self.skipped_rate_limit > 0 {
                parts.push(format!("{} rate-limit scheduled", self.skipped_rate_limit));
            }
            format!(
                "All {} provider(s) for model {model} are temporarily unavailable ({}). Try again shortly.",
                self.total_candidates,
                parts.join(", ")
            )
        } else if attempted > 0 && self.last_error.is_some() {
            format!("{attempted} provider(s) attempted for model {model}, all failed. Last error: {}", last_message.clone().unwrap_or_default())
        } else {
            last_message.clone().filter(|m| !m.is_empty()).unwrap_or_else(|| format!("No providers could serve model {model}."))
        };
        if is_gemini_model_id(&model) {
            let last_value = self.last_error.as_ref().map(|e| e.value.clone());
            let retired = last_value.as_ref().is_some_and(|v| is_model_access_error(v) && is_gemini_retired_model_message(&error_message_text(v)));
            if retired || (self.next_cooldown.is_some() && (all_skipped || last_value.as_ref().is_some_and(is_rate_limit_or_quota_error))) {
                self.h.cache_gemini_model_negative_outcome(&model, last_value.as_ref()).await;
            }
        }
        tracing::error!(
            "All {}attempts failed for model {model}. Attempted: {attempted}, Cooldown: {}, ProviderRateLimit: {}, Blocked: {}. Detail: {detail}",
            if self.stream { "streaming " } else { "" },
            self.skipped_cooldown,
            self.skipped_rate_limit,
            self.skipped_blocked
        );
        let mut e = detailed(format!("Failed to process {}request: {detail}", if self.stream { "streaming " } else { "" }))
            .with("modelId", model.clone())
            .with("attemptedProviders", json!(self.tried))
            .with("lastProviderId", self.tried.last().cloned().map(Value::String).unwrap_or(Value::Null))
            .with("lastProviderError", last_message.map(Value::String).unwrap_or(Value::Null))
            .with("candidateProviders", self.total_candidates)
            .with("skippedByCooldown", self.skipped_cooldown)
            .with("skippedByBlockedKey", self.skipped_blocked)
            .with("skippedByProviderRateLimit", self.skipped_rate_limit)
            .with("allSkippedByRateLimit", all_skipped)
            .with("rateLimitWaitBudgetMs", json_num(self.budget));
        if let Some(n) = self.next_cooldown.filter(|n| n.is_finite()) {
            e = e.with("retryAfterMs", json_num(n.ceil().max(1000.0))).with("retryAfterSeconds", json_num((n / 1000.0).ceil().max(1.0)));
        }
        anyhow::Error::new(e)
    }
}

// ---------------------------------------------------------------------------
// handleMessages
// ---------------------------------------------------------------------------

/// Whether a candidate is the models on this machine. They have a queue of their own, so
/// a request that waits for one gives its place in the gateway's queue to others.
fn is_local(cand: &Candidate) -> bool {
    crate::local_models::is_local_url(&cand.p.provider_url)
}

fn invalid_state_error(provider_id: &str, model_id: &str) -> anyhow::Error {
    anyhow::anyhow!("Provider {provider_id} for model {model_id} finished in invalid state or stats update failed after success.")
}

impl MessageHandler {
    /// `handleMessages(messages, modelId, apiKey, options)`
    pub async fn handle_messages(self: &Arc<Self>, messages: &[IMessage], model_id: &str, api_key: &str, options: HandleOptions) -> anyhow::Result<HandlerResult> {
        let prepared = self.prepare(messages, model_id, api_key, &options, false).await?;
        let mut run = Run::new(self.clone(), prepared, &options, api_key, false);
        let queue = get_request_queue_for_lane(options.queue_lane);
        loop {
            let mut permit: Option<QueuePermit> = if options.skip_queue { None } else { Some(queue.acquire().await?) };
            let mut idx = 0;
            while idx < run.p.candidates.len() {
                let i = idx;
                idx += 1;
                let cand = match run.precheck(i).await {
                    Pre::Deadline => break,
                    Pre::Skip => continue,
                    Pre::Proceed(c) => c,
                };
                if is_local(&cand) {
                    permit.take();
                }
                let err = match self.provider_client(&cand.p, run.model_id()) {
                    Err(e) => {
                        tracing::error!("Could not create the {} client for provider {}: {e}", run.model_id(), cand.id());
                        e
                    }
                    Ok((_, client)) => match run.send(&cand, &client).await {
                        Ok(out) if has_meaningful_result(&out.response) => {
                            run.on_success(&cand, out.entry).await;
                            return Ok(out.result);
                        }
                        Ok(_) => invalid_state_error(cand.id(), run.model_id()),
                        Err(e) => {
                            run.log_provider_error(&cand, &e);
                            e
                        }
                    },
                };
                match run.handle_failure(i, &cand, err, false).await {
                    Flow::Continue => {}
                    Flow::Break => break,
                    Flow::Throw(e) => return Err(e),
                }
            }
            drop(permit);
            if !run.retry_after_cooldown().await {
                break;
            }
        }
        Err(run.final_error().await)
    }

    /// `handleStreamingMessages(messages, modelId, apiKey, options)`: a stream of
    /// [`StreamEvent`]s. The work runs in a task that stops when the stream is dropped.
    pub fn handle_streaming_messages(self: &Arc<Self>, messages: Vec<IMessage>, model_id: &str, api_key: &str, options: HandleOptions) -> HandlerStream {
        let (tx, rx) = mpsc::channel::<anyhow::Result<StreamEvent>>(8);
        let me = self.clone();
        let model_id = model_id.to_string();
        let api_key = api_key.to_string();
        let task = tokio::spawn(async move {
            let err_tx = tx.clone();
            let work = me.run_stream(messages, model_id, api_key, options, tx);
            if let Err(e) = work.await {
                let _ = err_tx.send(Err(e)).await;
            }
        });
        Box::pin(AbortOnDropStream { rx: tokio_stream::wrappers::ReceiverStream::new(rx), task })
    }

    async fn run_stream(
        self: Arc<Self>,
        messages: Vec<IMessage>,
        model_id: String,
        api_key: String,
        options: HandleOptions,
        tx: mpsc::Sender<anyhow::Result<StreamEvent>>,
    ) -> anyhow::Result<()> {
        let prepared = self.prepare(&messages, &model_id, &api_key, &options, true).await?;
        let mut run = Run::new(self.clone(), prepared, &options, &api_key, true);
        let queue = get_request_queue_for_lane(options.queue_lane);
        loop {
            let mut permit: Option<QueuePermit> = if options.skip_queue {
                None
            } else {
                tokio::select! {
                    _ = tx.closed() => return Ok(()),
                    p = queue.acquire() => Some(p?),
                }
            };
            let mut idx = 0;
            while idx < run.p.candidates.len() {
                if tx.is_closed() {
                    return Ok(());
                }
                let i = idx;
                idx += 1;
                let cand = match run.precheck(i).await {
                    Pre::Deadline => break,
                    Pre::Skip => continue,
                    Pre::Proceed(c) => c,
                };
                let (err, visible) = match self.stream_attempt(&run, &cand, &options, &mut permit, &tx).await {
                    AttemptEnd::Done => return Ok(()),
                    AttemptEnd::Failed { err, visible } => (err, visible),
                };
                run.log_provider_error(&cand, &err);
                match run.handle_failure(i, &cand, err, visible).await {
                    Flow::Continue => {}
                    Flow::Break => break,
                    Flow::Throw(e) => return Err(e),
                }
            }
            drop(permit);
            if tx.is_closed() {
                return Ok(());
            }
            let retry = tokio::select! {
                _ = tx.closed() => return Ok(()),
                r = run.retry_after_cooldown() => r,
            };
            if !retry {
                break;
            }
        }
        Err(run.final_error().await)
    }

    /// One streaming attempt on `cand` (passthrough, normalized stream, or simulated).
    async fn stream_attempt(
        &self,
        run: &Run<'_>,
        cand: &Candidate,
        options: &HandleOptions,
        permit: &mut Option<QueuePermit>,
        tx: &mpsc::Sender<anyhow::Result<StreamEvent>>,
    ) -> AttemptEnd {
        let failed = |err: anyhow::Error, visible: bool| AttemptEnd::Failed { err, visible };
        let model = run.p.model_id.clone();
        let pid = cand.id().to_string();
        let client = match self.provider_client(&cand.p, &model) {
            Ok((_, c)) => c,
            Err(e) => return failed(e, false),
        };
        let streaming_compatible = truthy(cand.pfield("streamingCompatible"));
        let message = &run.p.message_for_provider;
        let local = is_local(cand);
        if local {
            permit.take();
        }

        if !options.disable_passthrough && streaming_compatible && client.supports_passthrough() {
            self.state.mark_provider_rate_limit_start(&pid, &model);
            match client.create_passthrough_stream(message).await {
                Ok(Some(passthrough)) => {
                    permit.take();
                    tracing::info!("[StreamPassthrough] Activated for provider {pid} ({}).", passthrough.mode.as_str());
                    let _ = tx
                        .send(Ok(StreamEvent::Passthrough { provider_id: pid, passthrough, prompt_tokens: run.p.input_estimate, started_at: now_ms() }))
                        .await;
                    return AttemptEnd::Done;
                }
                Ok(None) => {}
                // It wouldn't load any better the second time.
                Err(e) if local => return failed(e, false),
                Err(e) => tracing::warn!(
                    "[StreamPassthrough] Fallback to normalized streaming for provider {pid}: {}",
                    sanitize_provider_error_text(&e.to_string())
                ),
            }
        }

        if streaming_compatible && client.supports_streaming() {
            let stream_start = now_ms();
            self.state.mark_provider_rate_limit_start(&pid, &model);
            let mut stream = match client.send_message_stream(message).await {
                Ok(s) => s,
                Err(e) => return failed(e, false),
            };
            permit.take();
            let cfg = self.cfg.clone();
            let deadline = cfg.request_deadline_ms;
            // The wait for a local model includes loading it.
            let idle = if local { crate::local_models::request_timeout_ms() as f64 } else { cfg.provider_stream_idle_timeout_ms };
            let mut full = String::new();
            let mut first_chunk_latency: Option<f64> = None;
            let mut tool_calls: Option<Vec<Value>> = None;
            let mut finish_reason: Option<String> = None;
            let mut saw_reasoning = false;
            let mut visible = false;
            loop {
                let elapsed = (now_ms() - run.start) as f64;
                if deadline > 0.0 && elapsed >= deadline {
                    return failed(deadline_error(deadline), visible);
                }
                let remaining = if deadline > 0.0 { (deadline - elapsed).max(1_000.0) } else { idle };
                let timeout_ms = idle.min(remaining);
                let next = tokio::select! {
                    _ = tx.closed() => return AttemptEnd::Done,
                    r = tokio::time::timeout(Duration::from_millis(timeout_ms as u64), stream.next()) => r,
                };
                let chunk = match next {
                    Err(_) => {
                        let e = detailed(format!(
                            "Provider {pid} stream idle timeout after {}ms for model {model}.",
                            js_number_to_string(timeout_ms)
                        ))
                        .with("status", 504)
                        .with("statusCode", 504)
                        .with("code", "PROVIDER_STREAM_IDLE_TIMEOUT")
                        .with("retryable", true)
                        .with("failureOrigin", "upstream_provider");
                        return failed(anyhow::Error::new(e), visible);
                    }
                    Ok(None) => break,
                    Ok(Some(Err(e))) => return failed(e, visible),
                    Ok(Some(Ok(c))) => c,
                };
                full = chunk.response.clone();
                if first_chunk_latency.is_none() && !chunk.chunk.is_empty() {
                    first_chunk_latency = Some(chunk.latency);
                }
                let has_tools = chunk.tool_calls.as_ref().is_some_and(|t| !t.is_empty());
                if has_tools {
                    tool_calls = chunk.tool_calls.clone();
                }
                if let Some(f) = chunk.finish_reason.as_ref().filter(|f| !f.is_empty()) {
                    finish_reason = Some(f.clone());
                }
                let has_reasoning = chunk.reasoning.as_ref().is_some_and(|r| !r.trim().is_empty());
                if has_reasoning {
                    saw_reasoning = true;
                }
                let is_visible = !chunk.chunk.is_empty() || has_tools || has_reasoning;
                let event = StreamEvent::Chunk(StreamChunk {
                    chunk: chunk.chunk,
                    latency: chunk.latency,
                    tool_calls: chunk.tool_calls,
                    finish_reason: chunk.finish_reason,
                    reasoning: chunk.reasoning,
                });
                if tx.send(Ok(event)).await.is_err() {
                    return AttemptEnd::Done;
                }
                visible |= is_visible;
            }
            if full.trim().is_empty() && tool_calls.as_ref().is_none_or(|t| t.is_empty()) && !saw_reasoning {
                return failed(anyhow::anyhow!("Provider {pid} returned an empty streaming response for model {model}."), visible);
            }
            let total = (now_ms() - stream_start) as f64;
            let input = run.p.input_estimate;
            let output = estimate_tokens_from_text(&full, Direction::Output);
            let provider_latency = match first_chunk_latency.filter(|l| *l > 0.0) {
                Some(l) => js_round(l).min(total),
                None => js_round(total).max(0.0),
            };
            let mut observed = None;
            if output > 0.0 {
                let window = (total - provider_latency).max(1.0).max(cfg.stream_min_generation_window_ms);
                let speed = output / (window / 1000.0).max(0.001);
                if speed.is_finite() {
                    observed = Some(speed);
                }
            }
            let entry = run.response_entry(total, input, output, input + output, Some(provider_latency), observed);
            run.on_success(cand, entry).await;
            let _ = tx
                .send(Ok(StreamEvent::Final(StreamFinal {
                    response: full,
                    token_usage: input + output,
                    prompt_tokens: Some(input),
                    completion_tokens: Some(output),
                    provider_id: pid,
                    latency: total,
                    provider_latency: Some(provider_latency),
                    observed_speed_tps: observed,
                    tool_calls,
                    finish_reason,
                })))
                .await;
            return AttemptEnd::Done;
        }

        tracing::info!("Provider {pid} is not streaming compatible. Simulating stream.");
        permit.take();
        let out = match run.send(cand, &client).await {
            Ok(out) if has_meaningful_result(&out.response) => out,
            Ok(_) => return failed(invalid_state_error(&pid, &model), false),
            Err(e) => return failed(e, false),
        };
        run.on_success(cand, out.entry).await;
        let result = out.result;
        let chars: Vec<char> = result.response.chars().collect();
        for piece in chars.chunks(5) {
            let event = StreamEvent::Chunk(StreamChunk { chunk: piece.iter().collect(), latency: result.latency, ..Default::default() });
            if tx.send(Ok(event)).await.is_err() {
                return AttemptEnd::Done;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        let _ = tx
            .send(Ok(StreamEvent::Final(StreamFinal {
                response: result.response,
                token_usage: result.token_usage,
                prompt_tokens: Some(result.prompt_tokens),
                completion_tokens: Some(result.completion_tokens),
                provider_id: result.provider_id,
                latency: result.latency,
                provider_latency: None,
                observed_speed_tps: None,
                tool_calls: result.tool_calls,
                finish_reason: result.finish_reason,
            })))
            .await;
        AttemptEnd::Done
    }
}

/// The event receiver; dropping it aborts the producing task at once (releasing the
/// queue slot and the upstream connection even while it waits on the provider).
struct AbortOnDropStream {
    rx: tokio_stream::wrappers::ReceiverStream<anyhow::Result<StreamEvent>>,
    task: tokio::task::JoinHandle<()>,
}

impl futures::Stream for AbortOnDropStream {
    type Item = anyhow::Result<StreamEvent>;
    fn poll_next(mut self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<Option<Self::Item>> {
        std::pin::Pin::new(&mut self.rx).poll_next(cx)
    }
}

impl Drop for AbortOnDropStream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

enum AttemptEnd {
    Done,
    Failed { err: anyhow::Error, visible: bool },
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn usage_normalization() {
        let u = |p: Option<f64>, c: Option<f64>, t: Option<f64>| ProviderUsage { prompt_tokens: p, completion_tokens: c, total_tokens: t };
        assert_eq!(normalize_usage(None, 10.4, 3.6), (10.0, 4.0));
        assert_eq!(normalize_usage(Some(&u(Some(5.0), None, Some(20.0))), 1.0, 1.0), (5.0, 15.0));
        assert_eq!(normalize_usage(Some(&u(None, Some(7.0), Some(20.0))), 1.0, 1.0), (13.0, 7.0));
        assert_eq!(normalize_usage(Some(&u(None, None, Some(20.0))), 8.0, 1.0), (8.0, 12.0));
        assert_eq!(normalize_usage(Some(&u(Some(3.0), Some(4.0), Some(100.0))), 1.0, 1.0), (3.0, 4.0));
    }

    #[test]
    fn non_retryable_errors() {
        let v = json!({"message": "Cannot fetch content from the provided URL", "status": 400});
        assert!(is_non_retryable_request_error(&v));
        let e = build_non_retryable_request_error(&v);
        let d = e.downcast_ref::<DetailedError>().unwrap();
        assert!(d.message.starts_with("Invalid request: one or more remote media URLs"));
        assert_eq!(d.fields["code"], "INVALID_REQUEST");
        assert_eq!(d.fields["status"], 400);
        assert!(!is_non_retryable_request_error(&json!({"message": "boom"})));
        assert_eq!(to_probe_skip_reason(&json!({"message": "Rate limit hit"})), "rate limit");
        assert_eq!(to_probe_skip_reason(&json!({"message": "timed out"})), "timeout");
        assert_eq!(to_probe_skip_reason(&json!({"message": "x"})), "unsupported");
    }

    #[test]
    fn message_for_provider_shape() {
        let msgs: Vec<IMessage> = serde_json::from_value(json!([
            {"role": "system", "content": "s", "model": {"id": "x"}},
            {"role": "user", "content": "hi", "model": {"id": "x"}, "tool_call_id": "  t1 ", "name": " ", "temperature": 0.5}
        ]))
        .unwrap();
        let mut overrides = Map::new();
        overrides.insert("max_tokens".into(), json!(12));
        overrides.insert("temperature".into(), json!("bad"));
        let m = build_message_for_provider(&msgs, &overrides, "gpt-4o").unwrap();
        assert_eq!(m.model.id, "gpt-4o");
        assert_eq!(m.max_tokens, Some(12.0));
        assert_eq!(m.temperature, Some(0.5));
        let hist = m.messages.unwrap();
        assert_eq!(hist.len(), 2);
        assert_eq!(hist[1].tool_call_id.as_deref(), Some("t1"));
        assert_eq!(hist[1].name, None);
    }
}
