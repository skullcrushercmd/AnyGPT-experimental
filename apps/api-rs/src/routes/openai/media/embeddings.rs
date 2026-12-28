//! `POST /embeddings` of `routes/openai.ts`: OpenAI-compatible embeddings, with Gemini
//! embedding models answered through `embedContent` / `batchEmbedContents` and
//! converted to the OpenAI shape. Runs in its own admission queue (`embeddings`).

use base64::Engine;
use bytes::Bytes;
use once_cell::sync::Lazy;
use serde_json::{json, Map, Value};

use super::shared::{log_route_error, reject_if_model_not_allowed, send_error, upstream_timeout_ms};
use crate::local_models;
use crate::modules::openai_fallbacks::{record_usage, upstream};
use crate::modules::openai_provider_selection::{pick_embedding_provider_key, ProviderKind};
use crate::modules::openai_route_support::auth_and_usage_middleware;
use crate::modules::request_queue::{MemoryPressureError, QueueOverloadedError, QueueWaitTimeoutError, RequestQueue, RequestQueueOptions};
use crate::modules::tier_manager::get_cached_tiers;
use crate::modules::token_estimation::{estimate_tokens_from_text, js_json_stringify, read_env_number, Direction};
use crate::modules::user_data::TokenUsageOptions;
use crate::providers::gemini::upstream::next_chunk;
use crate::support::compat::{self, Request, Response, Router};
use crate::support::js::{js_number, js_string, truthy};

pub(crate) fn register(router: &mut Router) {
    router.post("/embeddings", vec![compat::handler(|req, res| async move { embeddings(req, res).await })]);
}

fn baseline_tier_rps() -> f64 {
    let values: Vec<f64> = get_cached_tiers()
        .values()
        .map(|t| js_number(t.get("rps").unwrap_or(&Value::Null)))
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if values.is_empty() {
        20.0
    } else {
        values.into_iter().fold(f64::INFINITY, f64::min).floor()
    }
}

static EMBEDDINGS_QUEUE: Lazy<RequestQueue> = Lazy::new(|| {
    let rps = baseline_tier_rps();
    let concurrency = read_env_number("EMBEDDINGS_QUEUE_CONCURRENCY", (rps / 10.0).floor().clamp(1.0, 8.0)).max(1.0);
    let max_pending = read_env_number("EMBEDDINGS_QUEUE_MAX_PENDING", rps.clamp(8.0, 64.0)).max(0.0);
    RequestQueue::new(
        concurrency,
        RequestQueueOptions { max_pending: Some(max_pending), label: Some("embeddings-admission".into()), ..Default::default() },
    )
});

/// The `/v1/embeddings` admission queue (for `getOpenAiAdmissionQueueSnapshots`).
pub fn embeddings_queue() -> &'static RequestQueue {
    &EMBEDDINGS_QUEUE
}

/// `encodeEmbeddingBase64(values)`: little-endian float32s, base64.
pub(crate) fn encode_embedding_base64(values: &[f64]) -> String {
    let mut buf = Vec::with_capacity(values.len() * 4);
    for v in values {
        buf.extend_from_slice(&(*v as f32).to_le_bytes());
    }
    base64::engine::general_purpose::STANDARD.encode(buf)
}

fn json_number(n: f64) -> Value {
    if n.is_finite() && n.fract() == 0.0 && n.abs() < 9.0e15 {
        Value::from(n as i64)
    } else {
        serde_json::Number::from_f64(n).map(Value::Number).unwrap_or(Value::Null)
    }
}

/// `formatEmbeddingVector(values, encodingFormat)`.
fn format_embedding_vector(values: &[f64], encoding_format: Option<&Value>) -> Value {
    let normalized = match encoding_format {
        Some(Value::String(s)) => crate::modules::error_classification::js_trim(s).to_lowercase(),
        _ => "float".into(),
    };
    if normalized == "base64" {
        return json!(encode_embedding_base64(values));
    }
    Value::Array(values.iter().map(|v| json_number(*v)).collect())
}

/// `buildOpenAIEmbeddingResponse(model, vectors, tokensUsed, encodingFormat)`.
pub(crate) fn build_openai_embedding_response(model: &str, vectors: &[Vec<f64>], tokens_used: f64, encoding_format: Option<&Value>) -> Value {
    let data: Vec<Value> = vectors
        .iter()
        .enumerate()
        .map(|(index, values)| json!({ "object": "embedding", "embedding": format_embedding_vector(values, encoding_format), "index": index }))
        .collect();
    json!({
        "object": "list",
        "data": data,
        "model": model,
        "usage": { "prompt_tokens": json_number(tokens_used), "total_tokens": json_number(tokens_used) },
    })
}

fn to_gemini_embedding_model_path(model: &str) -> String {
    if model.starts_with("models/") {
        model.to_string()
    } else {
        format!("models/{model}")
    }
}

fn normalize_gemini_embedding_input(input: &Value) -> Option<Vec<String>> {
    match input {
        Value::String(s) => Some(vec![s.clone()]),
        Value::Array(items) => items.iter().map(|v| v.as_str().map(str::to_string)).collect(),
        _ => None,
    }
}

/// `Number(value)` for each entry of a Gemini `values` array.
fn gemini_vector(values: Option<&Value>) -> Option<Vec<f64>> {
    values.and_then(Value::as_array).map(|a| a.iter().map(js_number).collect())
}

fn queue_error_status(err: &anyhow::Error) -> Option<u16> {
    if err.downcast_ref::<QueueOverloadedError>().is_some()
        || err.downcast_ref::<QueueWaitTimeoutError>().is_some()
        || err.downcast_ref::<MemoryPressureError>().is_some()
    {
        return Some(503);
    }
    None
}

async fn embeddings(req: Request, res: Response) -> anyhow::Result<()> {
    if !auth_and_usage_middleware(&req, &res).await && req.api_key().is_none() {
        return Ok(());
    }
    // The usage update runs after the admission slot is released (the TS awaited it
    // inside the queue, so slow key writes held embedding slots and shed load).
    let result = EMBEDDINGS_QUEUE.run(|| embeddings_inner(&req, &res)).await;
    if let Ok(Some(tokens)) = &result {
        record_usage(&req, *tokens, TokenUsageOptions::default()).await;
    }
    if let Err(e) = result {
        log_route_error(&e, &req);
        tracing::error!("Embeddings route error: {e}");
        let status = queue_error_status(&e)
            .or_else(|| upstream::error_number_field(&e, "statusCode").filter(|s| s.is_finite() && (400.0..600.0).contains(s)).map(|s| s as u16))
            .unwrap_or(500);
        let message = if status == 500 {
            "Internal Server Error".to_string()
        } else {
            let m = e.to_string();
            if m.is_empty() { "Request failed".to_string() } else { m }
        };
        send_error(&res, status, &message);
    }
    Ok(())
}

/// Answers the request; `Some(tokens)` when the request is to be billed.
async fn embeddings_inner(req: &Request, res: &Response) -> anyhow::Result<Option<f64>> {
    let body = match req.json().await {
        Ok(b) => b,
        Err(_) => {
            send_error(res, 400, "Bad Request: invalid JSON");
            return Ok(None);
        }
    };
    let model = body.get("model").and_then(Value::as_str).unwrap_or("").to_string();
    let input = body.get("input").cloned().unwrap_or(Value::Null);
    if model.is_empty() {
        send_error(res, 400, "Bad Request: model is required");
        return Ok(None);
    }
    if !truthy(Some(&input)) {
        send_error(res, 400, "Bad Request: input is required");
        return Ok(None);
    }
    if reject_if_model_not_allowed(req, res, &model) {
        return Ok(None);
    }
    let tokens_used = match &input {
        Value::Array(items) => items.iter().map(|s| estimate_tokens_from_text(&js_string(s), Direction::Input)).sum(),
        other => estimate_tokens_from_text(&js_string(other), Direction::Input),
    };
    let encoding_format = body.get("encoding_format").cloned();

    let Some(provider) = pick_embedding_provider_key(&model).await else {
        send_error(res, 503, "No available provider for embeddings");
        return Ok(None);
    };
    let local = local_models::is_local_url(&provider.base_url);
    let timeout = if local { local_models::request_timeout_ms() } else { upstream_timeout_ms() };

    if provider.kind == ProviderKind::Gemini {
        let Some(inputs) = normalize_gemini_embedding_input(&input).filter(|v| !v.is_empty()) else {
            send_error(res, 400, "Bad Request: Gemini embedding models require input as a string or array of strings.");
            return Ok(None);
        };
        let model_path = to_gemini_embedding_model_path(&model);
        let mut base = Map::new();
        if let Some(d) = body.get("dimensions").and_then(Value::as_f64).filter(|d| d.is_finite() && *d > 0.0) {
            base.insert("outputDimensionality".into(), json_number(d.floor()));
        }
        drop(body);
        let request_for = |text: &str| {
            let mut m = Map::new();
            m.insert("model".into(), json!(model_path));
            m.insert("content".into(), json!({ "parts": [{ "text": text }] }));
            m.extend(base.clone());
            Value::Object(m)
        };
        let (url, payload) = if inputs.len() == 1 {
            (format!("{}/{model_path}:embedContent", provider.base_url), request_for(&inputs[0]))
        } else {
            (
                format!("{}/{model_path}:batchEmbedContents", provider.base_url),
                json!({ "requests": inputs.iter().map(|t| request_for(t)).collect::<Vec<_>>() }),
            )
        };
        let builder = crate::modules::http::http_client()
            .post(url)
            .header("Content-Type", "application/json")
            .header("x-goog-api-key", provider.api_key.as_str())
            .body(serde_json::to_vec(&payload)?);
        let upstream_res = upstream::send(builder, timeout).await?;
        if !upstream_res.status().is_success() {
            let status = upstream_res.status();
            let text = upstream::error_text(upstream_res, timeout, &provider.api_key).await;
            send_error(res, status.as_u16(), &upstream::error_message_with_status("Embeddings upstream error", &text, status));
            return Ok(None);
        }
        let upstream_json = upstream::json(upstream_res, timeout).await.unwrap_or_else(|_| json!({}));
        let vectors: Vec<Vec<f64>> = match upstream_json.get("embeddings").and_then(Value::as_array) {
            Some(entries) => entries.iter().map(|e| gemini_vector(e.get("values")).unwrap_or_default()).collect(),
            None => gemini_vector(upstream_json.get("embedding").and_then(|e| e.get("values"))).map(|v| vec![v]).unwrap_or_default(),
        };
        if vectors.is_empty() {
            send_error(res, 502, "Embeddings upstream error: Gemini returned no embedding vectors.");
            return Ok(None);
        }
        let payload = build_openai_embedding_response(&model, &vectors, tokens_used, encoding_format.as_ref());
        res.set_header("Content-Type", "application/json");
        res.end(Some(Bytes::from(js_json_stringify(&payload))));
        // Fix: the TS never billed Gemini embeddings.
        return Ok(Some(tokens_used));
    }

    let mut payload = Map::new();
    payload.insert("model".into(), json!(model));
    payload.insert("input".into(), input);
    for key in ["encoding_format", "dimensions", "user"] {
        if let Some(v) = body.get(key) {
            payload.insert(key.into(), v.clone());
        }
    }
    drop(body);
    let client = if local { local_models::client() } else { crate::modules::http::http_client() };
    let builder = client
        .post(format!("{}/v1/embeddings", provider.base_url))
        .header("Content-Type", "application/json")
        .header("Authorization", format!("Bearer {}", provider.api_key))
        .body(serde_json::to_vec(&Value::Object(payload))?);
    let mut upstream_res = upstream::send(builder, timeout).await?;
    let status = upstream_res.status();
    if !status.is_success() {
        let text = upstream::error_text(upstream_res, timeout, &provider.api_key).await;
        send_error(res, status.as_u16(), &upstream::error_message_with_status("Embeddings upstream error", &text, status));
        return Ok(None);
    }
    res.status(status.as_u16());
    let ct = upstream_res.headers().get(reqwest::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).filter(|s| !s.is_empty()).unwrap_or("application/json").to_string();
    res.set_header("Content-Type", &ct);
    loop {
        match next_chunk(&mut upstream_res, timeout).await {
            Ok(Some(chunk)) => {
                if !chunk.is_empty() && !res.write(chunk).await {
                    break;
                }
            }
            Ok(None) => break,
            Err(e) => {
                if !res.started() {
                    return Err(anyhow::anyhow!(e.to_string()));
                }
                tracing::warn!("[Embeddings] Upstream body failed mid-stream: {e}");
                break;
            }
        }
    }
    res.end(None);
    Ok(Some(tokens_used))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_embedding_matches_node_float32() {
        // Buffer.alloc(8); writeFloatLE(1, 0); writeFloatLE(-0.5, 4) -> "AACAPwAAAL8="
        assert_eq!(encode_embedding_base64(&[1.0, -0.5]), "AACAPwAAAL8=");
    }

    #[test]
    fn embedding_response_shape() {
        let v = build_openai_embedding_response("m", &[vec![1.0, 0.25]], 3.0, None);
        assert_eq!(js_json_stringify(&v), r#"{"object":"list","data":[{"object":"embedding","embedding":[1,0.25],"index":0}],"model":"m","usage":{"prompt_tokens":3,"total_tokens":3}}"#);
        assert!(normalize_gemini_embedding_input(&json!(["a", 1])).is_none());
    }
}
