//! Port of `apps/api/providers/interfaces.ts`.
//!
//! Most of the TS code treats these shapes loosely (`any`), and the data files carry
//! extra fields over time. The structs keep unknown fields in `extra` so a load/save
//! round-trip never drops data. Code that wants the loose view can still go through
//! `serde_json::Value`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub const MODEL_CAPABILITIES: [&str; 6] = ["text", "image_input", "image_output", "audio_input", "audio_output", "tool_calling"];

/// Entry in models.json `data`.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct ModelDefinition {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub owned_by: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub providers: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_providers: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub known_providers: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cooling_down_providers: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temporarily_unavailable_providers: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub throughput: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<Vec<String>>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Runtime model state inside a provider.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct Model {
    pub id: String,
    #[serde(default)]
    pub token_generation_speed: f64,
    #[serde(default)]
    pub response_times: Vec<Value>,
    #[serde(default)]
    pub errors: f64,
    #[serde(default)]
    pub consecutive_errors: f64,
    #[serde(default)]
    pub avg_response_time: Option<f64>,
    #[serde(default)]
    pub avg_provider_latency: Option<f64>,
    #[serde(default)]
    pub avg_token_speed: Option<f64>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Provider entry in providers.json (`LoadedProviderData` / `Provider`).
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct Provider {
    pub id: String,
    #[serde(rename = "apiKey", default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub provider_url: String,
    #[serde(default)]
    pub models: indexmap::IndexMap<String, Model>,
    #[serde(default)]
    pub avg_response_time: Option<f64>,
    #[serde(default)]
    pub avg_provider_latency: Option<f64>,
    #[serde(default)]
    pub errors: f64,
    #[serde(default)]
    pub provider_score: Option<f64>,
    #[serde(default)]
    pub disabled: bool,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Usage numbers reported by a provider.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct ProviderUsage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<f64>,
}

/// Non-streaming provider result.
#[derive(Debug, Clone, Default)]
pub struct ProviderResponse {
    pub response: String,
    pub latency: f64,
    pub response_id: Option<String>,
    pub usage: Option<ProviderUsage>,
    pub tool_calls: Option<Vec<Value>>,
    pub finish_reason: Option<String>,
    pub reasoning: Option<String>,
    /// Extra provider-specific payload (images, audio, raw body...) when a provider needs it.
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamPassthroughMode {
    OpenAiChatSse,
    OpenAiResponsesSse,
}

impl StreamPassthroughMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            StreamPassthroughMode::OpenAiChatSse => "openai-chat-sse",
            StreamPassthroughMode::OpenAiResponsesSse => "openai-responses-sse",
        }
    }
}

/// Raw upstream stream handed back for SSE passthrough.
pub struct ProviderStreamPassthrough {
    pub upstream: reqwest::Response,
    pub mode: StreamPassthroughMode,
}

/// One streamed chunk from a provider.
#[derive(Debug, Clone, Default)]
pub struct ProviderStreamChunk {
    pub chunk: String,
    pub latency: f64,
    pub response: String,
    /// Original upstream event (the TS `anystream` field).
    pub anystream: Value,
    pub response_id: Option<String>,
    pub tool_calls: Option<Vec<Value>>,
    pub finish_reason: Option<String>,
    pub reasoning: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct MessageModel {
    pub id: String,
}

/// The normalized request passed to provider clients (`IMessage`).
/// Optional fields mirror the TS interface; anything else rides in `extra`.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct IMessage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default)]
    pub content: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub model: MessageModel,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub messages: Option<Vec<ChatMessage>>,
    #[serde(rename = "useResponsesApi", skip_serializing_if = "Option::is_none")]
    pub use_responses_api: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Map<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modalities: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<Map<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_fetch_referer: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn provider_roundtrip_keeps_unknown_fields() {
        let raw = serde_json::json!({
            "id": "openai-mock", "apiKey": "k", "provider_url": "http://x", "streamingCompatible": true,
            "models": {"m": {"id": "m", "token_generation_speed": 50, "response_times": [], "errors": 0,
                "consecutive_errors": 0, "avg_response_time": null, "avg_provider_latency": null, "avg_token_speed": null, "custom": 1}},
            "avg_response_time": null, "avg_provider_latency": null, "errors": 0, "provider_score": null,
            "disabled": false, "native_family": "openai"
        });
        let p: Provider = serde_json::from_value(raw).unwrap();
        assert_eq!(p.extra["native_family"], "openai");
        let back = serde_json::to_value(&p).unwrap();
        assert_eq!(back["models"]["m"]["custom"], 1);
        assert_eq!(back["streamingCompatible"], true);
    }
}

/// Stream of provider chunks.
pub type ProviderChunkStream = futures::stream::BoxStream<'static, anyhow::Result<ProviderStreamChunk>>;

/// `IAIProvider`: every provider client implements this. The handler picks a client
/// per provider entry (`OpenAI`, `OpenRouterAI`, `DeepseekAI`, `GeminiAI`, `ImagenAI`).
#[async_trait::async_trait]
pub trait AiProvider: Send + Sync {
    /// `sendMessage(message)`
    async fn send_message(&self, message: &IMessage) -> anyhow::Result<ProviderResponse>;

    /// Whether `send_message_stream` is implemented (`typeof provider.sendMessageStream === 'function'`).
    fn supports_streaming(&self) -> bool {
        false
    }

    /// `sendMessageStream(message)` — the TS async generator becomes a stream.
    async fn send_message_stream(&self, _message: &IMessage) -> anyhow::Result<ProviderChunkStream> {
        anyhow::bail!("Streaming is not supported by this provider")
    }

    /// Whether `create_passthrough_stream` is implemented.
    fn supports_passthrough(&self) -> bool {
        false
    }

    /// `createPassthroughStream(message)` — raw upstream SSE for passthrough, if eligible.
    async fn create_passthrough_stream(&self, _message: &IMessage) -> anyhow::Result<Option<ProviderStreamPassthrough>> {
        Ok(None)
    }
}
