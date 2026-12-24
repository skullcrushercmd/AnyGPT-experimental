//! Port of `apps/api/providers/imagen.ts`.
//!
//! `ImagenAI` generates one image for a text prompt against the Gemini API and returns
//! it as a `data:` URL. It tries, per API base (`v1beta`, then `v1`) and using the
//! models the key's catalog lists: (1) `models/{id}:predict` on an Imagen model,
//! (2) `models/{id}:generateContent` on an image-capable Gemini model ("nano banana",
//! `*flash-image*`), (3) `models/{id}:generateImages`. Streaming replays the single
//! result in 8 KiB chunks.
//!
//! Fixes:
//! - The API key goes in the `x-goog-api-key` header instead of the `?key=` query.
//! - Upstream error text quoted in errors is scrubbed of the API key and capped (64 KiB
//!   read; the TS already cut generateContent/generateImages errors to 200 chars).
//! - Response bodies are size-capped (`PROVIDER_MAX_RESPONSE_BYTES`) and read with an
//!   idle timeout; request headers are bounded by `UPSTREAM_TIMEOUT_MS`.
//! - The model catalog follows `nextPageToken` (`pageSize=1000`, up to 10 pages); the TS
//!   read only the first page, so Imagen models past it were never found.
//! - The catalog cache key no longer holds the raw API key (SHA-256 fingerprint).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use anyhow::Result;
use futures::StreamExt;
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use regex::Regex;
use serde_json::{json, Value};

use crate::modules::http::{get_upstream_timeout_ms, http_client};
use crate::modules::token_estimation::{js_collapse_whitespace, js_json_stringify, js_len, js_slice_prefix};
use crate::providers::gemini::upstream::{
    encode_uri_component, key_fingerprint, read_body_limited, read_error_text, redact_secret, send_with_header_timeout, status_text,
    MAX_RESPONSE_BYTES,
};
use crate::providers::gemini::{body_error_to_anyhow, detailed_error, gp, send_error_to_anyhow};
use crate::providers::interfaces::{AiProvider, IMessage, ProviderChunkStream, ProviderResponse, ProviderStreamChunk};
use crate::support::js::{js_string, now_ms, truthy};

/// `GEMINI_BASE_URLS`
pub const IMAGEN_BASE_URLS: [&str; 2] = ["https://generativelanguage.googleapis.com/v1beta", "https://generativelanguage.googleapis.com/v1"];
/// Default model of `new ImagenAI(apiKey)`.
pub const IMAGEN_DEFAULT_MODEL: &str = "imagen-4.0-generate-001";
const MODEL_CATALOG_TTL_MS: i64 = 5 * 60 * 1000;
const LIST_MODELS_MAX_PAGES: usize = 10;
const STREAM_CHUNK_SIZE: usize = 8 * 1024;

#[derive(Debug, Clone)]
struct CatalogItem {
    id: String,
    supported_methods: HashSet<String>,
}

static MODEL_CATALOG_CACHE: Lazy<Mutex<HashMap<String, (i64, Arc<Vec<CatalogItem>>)>>> = Lazy::new(|| Mutex::new(HashMap::new()));

/// `/data:[^;\s]+;base64,[A-Za-z0-9+/=]+/g` (JS `\s`: Unicode spaces minus U+0085, plus U+FEFF)
static RE_DATA_URL: Lazy<Regex> = Lazy::new(|| Regex::new(r"data:[^;\s\x{FEFF}]+;base64,[A-Za-z0-9+/=]+").unwrap());

/// `sanitizePrompt(prompt, maxChars)`
fn sanitize_prompt(prompt: &str, max_chars: usize) -> String {
    if prompt.is_empty() {
        return String::new();
    }
    let without = RE_DATA_URL.replace_all(prompt, "[binary-data]");
    let compact = js_collapse_whitespace(&without);
    js_slice_prefix(&compact, max_chars).to_string()
}

/// `buildPrompt(content)`
fn build_prompt(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let texts: Vec<String> = parts
                .iter()
                .filter(|p| p.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|p| p.get("text").filter(|t| truthy(Some(t))).map(js_string))
                .collect();
            crate::modules::error_classification::js_trim(&texts.join(" ")).to_string()
        }
        _ => String::new(),
    }
}

fn pick(catalog: &[CatalogItem], pred: impl Fn(&str) -> bool, method: &str) -> Option<String> {
    catalog.iter().find(|m| pred(&m.id.to_lowercase()) && m.supported_methods.contains(method)).map(|m| m.id.clone())
}

/// `extractImageData(json)` -> (mimeType, data)
fn extract_image_data(json: &Value) -> Option<(String, String)> {
    let first = |k: &str| json.get(k).and_then(Value::as_array).and_then(|a| a.first());
    if let Some(img) = first("generatedImages").and_then(|g| g.get("image")) {
        if let Some(bytes) = img.get("imageBytes").filter(|b| truthy(Some(b))) {
            let mime = img.get("mimeType").filter(|m| truthy(Some(m))).map(js_string).unwrap_or_else(|| "image/png".into());
            return Some((mime, js_string(bytes)));
        }
    }
    if let Some(inline) = first("images").and_then(|i| i.get("inlineData")) {
        if let Some(data) = inline.get("data").filter(|d| truthy(Some(d))) {
            let mime = inline.get("mimeType").filter(|m| truthy(Some(m))).map(js_string).unwrap_or_else(|| "image/png".into());
            return Some((mime, js_string(data)));
        }
    }
    None
}

fn inline_image(data: &Value, mime: Option<&Value>) -> Value {
    let mime = mime.filter(|m| truthy(Some(m))).cloned().unwrap_or_else(|| json!("image/png"));
    json!({ "images": [{ "inlineData": { "data": data, "mimeType": mime } }] })
}

/// `ImagenAI` provider client.
#[derive(Clone)]
pub struct ImagenAI {
    api_key: String,
    model_id: String,
    base_urls: Vec<String>,
}

impl std::fmt::Debug for ImagenAI {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImagenAI").field("model_id", &self.model_id).field("base_urls", &self.base_urls).finish_non_exhaustive()
    }
}

impl ImagenAI {
    /// `new ImagenAI(apiKey, modelId = 'imagen-4.0-generate-001')` (a `google/` prefix is dropped).
    pub fn new(api_key: &str, model_id: Option<&str>) -> Result<Self> {
        Self::with_base_urls(api_key, model_id, IMAGEN_BASE_URLS.iter().map(|s| s.to_string()).collect())
    }

    /// Same as [`ImagenAI::new`] against other API bases (tests, proxies).
    pub fn with_base_urls(api_key: &str, model_id: Option<&str>, base_urls: Vec<String>) -> Result<Self> {
        if api_key.is_empty() {
            anyhow::bail!("Imagen API key is required");
        }
        let model = model_id.unwrap_or(IMAGEN_DEFAULT_MODEL);
        let model = model.strip_prefix("google/").unwrap_or(model).to_string();
        Ok(Self { api_key: api_key.to_string(), model_id: model, base_urls: base_urls.into_iter().map(|b| b.trim_end_matches('/').to_string()).collect() })
    }

    /// The model id requests are made for.
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    fn redact(&self, text: &str) -> String {
        redact_secret(text, &self.api_key)
    }

    /// `getModelCatalog(baseUrl)`; any HTTP failure caches an empty catalog.
    async fn get_model_catalog(&self, base_url: &str) -> Result<Arc<Vec<CatalogItem>>> {
        let now = now_ms();
        let cache_key = key_fingerprint(&format!("{}::{base_url}", self.api_key));
        if let Some((exp, models)) = MODEL_CATALOG_CACHE.lock().get(&cache_key) {
            if *exp > now {
                return Ok(models.clone());
            }
        }
        let timeout = get_upstream_timeout_ms();
        let mut deduped: Vec<CatalogItem> = Vec::new();
        let mut page_token: Option<String> = None;
        for page in 0..LIST_MODELS_MAX_PAGES {
            let mut url = format!("{base_url}/models?pageSize=1000");
            if let Some(t) = &page_token {
                url.push_str("&pageToken=");
                url.push_str(&encode_uri_component(t));
            }
            let req = http_client().get(&url).header("x-goog-api-key", &self.api_key);
            let resp = send_with_header_timeout(req, timeout).await.map_err(send_error_to_anyhow)?;
            if !resp.status().is_success() {
                if page == 0 {
                    let empty = Arc::new(Vec::new());
                    MODEL_CATALOG_CACHE.lock().insert(cache_key, (now + MODEL_CATALOG_TTL_MS, empty.clone()));
                    return Ok(empty);
                }
                break;
            }
            let payload = match read_body_limited(resp, *MAX_RESPONSE_BYTES, timeout).await {
                Ok(b) => serde_json::from_slice::<Value>(&b).unwrap_or_else(|_| json!({})),
                Err(_) => json!({}),
            };
            if let Some(Value::Array(raw)) = payload.get("models") {
                for model in raw {
                    let name = model.get("name").and_then(Value::as_str).unwrap_or("");
                    let id = name.strip_prefix("models/").unwrap_or(name);
                    if id.is_empty() {
                        continue;
                    }
                    let methods: HashSet<String> = model
                        .get("supportedGenerationMethods")
                        .and_then(Value::as_array)
                        .map(|ms| ms.iter().filter_map(Value::as_str).map(str::to_lowercase).collect())
                        .unwrap_or_default();
                    match deduped.iter_mut().find(|m| m.id == id) {
                        Some(existing) => existing.supported_methods.extend(methods),
                        None => deduped.push(CatalogItem { id: id.to_string(), supported_methods: methods }),
                    }
                }
            }
            page_token = payload.get("nextPageToken").and_then(Value::as_str).filter(|t| !t.is_empty()).map(str::to_string);
            if page_token.is_none() {
                break;
            }
        }
        let models = Arc::new(deduped);
        MODEL_CATALOG_CACHE.lock().insert(cache_key, (now + MODEL_CATALOG_TTL_MS, models.clone()));
        Ok(models)
    }

    fn pick_predict_model(&self, catalog: &[CatalogItem]) -> Option<String> {
        let requested = self.model_id.to_lowercase();
        pick(catalog, |id| id == requested, "predict").or_else(|| pick(catalog, |id| id.starts_with("imagen-"), "predict"))
    }

    fn pick_generate_images_model(&self, catalog: &[CatalogItem]) -> Option<String> {
        let requested = self.model_id.to_lowercase();
        pick(catalog, |id| id == requested, "generateimages").or_else(|| pick(catalog, |id| id.starts_with("imagen-"), "generateimages"))
    }

    fn pick_image_generate_content_model(&self, catalog: &[CatalogItem]) -> Option<String> {
        let requested = self.model_id.to_lowercase();
        let m = "generatecontent";
        pick(catalog, |id| id == requested, m)
            .or_else(|| pick(catalog, |id| id.starts_with(&requested), m))
            .or_else(|| pick(catalog, |id| id.contains("nano-banana"), m))
            .or_else(|| pick(catalog, |id| id.contains("flash-image"), m))
            .or_else(|| pick(catalog, |id| id.contains("image"), m))
    }

    async fn post(&self, url: &str, body: &Value) -> Result<reqwest::Response> {
        let req = http_client()
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header("x-goog-api-key", &self.api_key)
            .body(js_json_stringify(body));
        send_with_header_timeout(req, get_upstream_timeout_ms()).await.map_err(send_error_to_anyhow)
    }

    async fn json_or_empty(&self, resp: reqwest::Response) -> Value {
        match read_body_limited(resp, *MAX_RESPONSE_BYTES, get_upstream_timeout_ms()).await {
            Ok(b) => serde_json::from_slice(&b).unwrap_or_else(|_| json!({})),
            Err(_) => json!({}),
        }
    }

    async fn error_text(&self, resp: reqwest::Response) -> String {
        self.redact(&read_error_text(resp, get_upstream_timeout_ms()).await)
    }

    /// `callImagen(promptText)`
    async fn call_imagen(&self, prompt_text: &str) -> Result<Value> {
        let safe = sanitize_prompt(prompt_text, 2000);
        let mut attempted: Vec<String> = Vec::new();

        // Strategy 1: predict (real Imagen models).
        for base in &self.base_urls {
            let catalog = self.get_model_catalog(base).await?;
            let Some(model) = self.pick_predict_model(&catalog) else { continue };
            let url = format!("{base}/models/{}:predict", encode_uri_component(&model));
            let resp = self.post(&url, &json!({ "instances": [{ "prompt": safe }], "parameters": { "sampleCount": 1 } })).await?;
            let status = resp.status();
            if status.is_success() {
                let json = self.json_or_empty(resp).await;
                let first = json.get("predictions").and_then(Value::as_array).and_then(|a| a.first()).cloned().unwrap_or(Value::Null);
                let bytes = [first.get("bytesBase64Encoded"), gp(&first, &["image", "bytesBase64Encoded"])].into_iter().flatten().find(|v| truthy(Some(v)));
                if let Some(bytes) = bytes {
                    let mime = [first.get("mimeType"), gp(&first, &["image", "mimeType"])].into_iter().flatten().find(|v| truthy(Some(v)));
                    return Ok(inline_image(bytes, mime));
                }
            } else {
                let text = self.error_text(resp).await;
                if status.as_u16() == 401 || status.as_u16() == 403 {
                    let detail = if text.is_empty() { status_text(status).to_string() } else { text };
                    return Err(detailed_error(format!("Imagen API authorization failed ({}): {detail}", status.as_u16())));
                }
                if status.as_u16() == 429 {
                    break; // quota: skip the whole predict strategy for this key
                }
            }
        }

        // Strategy 2: generateContent on an image-capable Gemini model.
        for base in &self.base_urls {
            let catalog = self.get_model_catalog(base).await?;
            let Some(model) = self.pick_image_generate_content_model(&catalog) else { continue };
            let url = format!("{base}/models/{}:generateContent", encode_uri_component(&model));
            let payload = json!({ "contents": [{ "role": "user", "parts": [{ "text": format!("Generate an image of: {safe}") }] }] });
            let resp = self.post(&url, &payload).await?;
            let status = resp.status();
            if status.is_success() {
                let json = self.json_or_empty(resp).await;
                let parts = json.get("candidates").and_then(Value::as_array).and_then(|a| a.first()).and_then(|c| gp(c, &["content", "parts"]));
                let inline = parts.and_then(Value::as_array).and_then(|ps| ps.iter().find_map(|p| p.get("inlineData").filter(|i| truthy(i.get("data")))));
                if let Some(inline) = inline {
                    return Ok(inline_image(inline.get("data").unwrap_or(&Value::Null), inline.get("mimeType")));
                }
                break; // 200 but text only: this key cannot generate images
            }
            let text = self.error_text(resp).await;
            match status.as_u16() {
                429 => break,
                404 => continue,
                code => attempted.push(format!(
                    "{code} @ generateContent {model}{}",
                    if text.is_empty() { String::new() } else { format!(" -> {}", js_slice_prefix(&text, 200)) }
                )),
            }
        }

        // Strategy 3: generateImages as a last resort.
        for base in &self.base_urls {
            let catalog = self.get_model_catalog(base).await?;
            let Some(model) = self.pick_generate_images_model(&catalog) else { continue };
            let body = json!({ "model": format!("models/{model}"), "prompt": { "text": safe }, "config": { "numberOfImages": 1 } });
            let url = format!("{base}/models/{}:generateImages", encode_uri_component(&model));
            let resp = self.post(&url, &body).await?;
            let status = resp.status();
            if status.is_success() {
                let bytes = read_body_limited(resp, *MAX_RESPONSE_BYTES, get_upstream_timeout_ms()).await.map_err(body_error_to_anyhow)?;
                return serde_json::from_slice(&bytes).map_err(|e| detailed_error(format!("Invalid JSON response from Imagen: {e}")));
            }
            let text = self.error_text(resp).await;
            attempted.push(format!(
                "{} @ generateImages {model}{}",
                status.as_u16(),
                if text.is_empty() { String::new() } else { format!(" -> {}", js_slice_prefix(&text, 200)) }
            ));
        }

        if attempted.is_empty() {
            attempted.push("no eligible image models found (empty catalog or unsupported methods)".into());
        }
        Err(detailed_error(format!("Imagen API failed after all strategies: {}", attempted.join(" | "))))
    }
}

#[async_trait::async_trait]
impl AiProvider for ImagenAI {
    /// `sendMessage(message)`
    async fn send_message(&self, message: &IMessage) -> Result<ProviderResponse> {
        let start = now_ms();
        let prompt = sanitize_prompt(&build_prompt(&message.content), 8000);
        if prompt.is_empty() {
            return Err(detailed_error("Imagen requires a text prompt"));
        }
        let json = self.call_imagen(&prompt).await?;
        let latency = (now_ms() - start) as f64;
        let Some((mime, data)) = extract_image_data(&json).filter(|(_, d)| !d.is_empty()) else {
            let msg = gp(&json, &["error", "message"]).filter(|m| truthy(Some(m))).map(js_string).unwrap_or_else(|| "No image returned from Imagen".into());
            return Err(detailed_error(msg));
        };
        let mime = if mime.is_empty() { "image/png".to_string() } else { mime };
        Ok(ProviderResponse { response: format!("data:{mime};base64,{data}"), latency, ..Default::default() })
    }

    fn supports_streaming(&self) -> bool {
        true
    }

    /// `sendMessageStream(message)`: the single result in 8 KiB chunks.
    async fn send_message_stream(&self, message: &IMessage) -> Result<ProviderChunkStream> {
        let result = self.send_message(message).await?;
        let full = result.response;
        let latency = result.latency;
        let mut chunks = Vec::new();
        if js_len(&full) <= STREAM_CHUNK_SIZE {
            chunks.push(ProviderStreamChunk { chunk: full.clone(), latency, response: full, anystream: Value::Null, ..Default::default() });
        } else {
            let mut offset = 0;
            while offset < full.len() {
                let chunk = js_slice_prefix(&full[offset..], STREAM_CHUNK_SIZE);
                // A char wider than the chunk size cannot occur (max 2 UTF-16 units).
                let end = offset + chunk.len().max(1);
                chunks.push(ProviderStreamChunk {
                    chunk: chunk.to_string(),
                    latency,
                    response: full[..end].to_string(),
                    anystream: Value::Null,
                    ..Default::default()
                });
                offset = end;
            }
        }
        Ok(futures::stream::iter(chunks.into_iter().map(Ok)).boxed())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_building_and_sanitizing() {
        assert_eq!(build_prompt(&json!("a cat")), "a cat");
        assert_eq!(build_prompt(&json!([{"type": "text", "text": " a "}, {"type": "image_url"}, {"type": "text", "text": "b "}])), "a  b");
        assert_eq!(build_prompt(&json!({"x": 1})), "");
        assert_eq!(sanitize_prompt("see data:image/png;base64,AAAA==  now\n\tplease", 8000), "see [binary-data] now please");
        assert_eq!(sanitize_prompt("abcdef", 3), "abc");
    }

    #[test]
    fn image_data_extraction() {
        assert_eq!(extract_image_data(&json!({"generatedImages": [{"image": {"imageBytes": "QQ"}}]})), Some(("image/png".into(), "QQ".into())));
        assert_eq!(
            extract_image_data(&json!({"images": [{"inlineData": {"data": "QQ", "mimeType": "image/jpeg"}}]})),
            Some(("image/jpeg".into(), "QQ".into()))
        );
        assert_eq!(extract_image_data(&json!({})), None);
    }

    #[test]
    fn model_picking() {
        let cat = |items: &[(&str, &[&str])]| -> Vec<CatalogItem> {
            items.iter().map(|(id, ms)| CatalogItem { id: id.to_string(), supported_methods: ms.iter().map(|s| s.to_string()).collect() }).collect()
        };
        let c = ImagenAI::new("k", Some("google/imagen-4.0-generate-001")).unwrap();
        assert_eq!(c.model_id(), "imagen-4.0-generate-001");
        let catalog = cat(&[("imagen-3.0", &["predict"]), ("gemini-2.5-flash-image", &["generatecontent"]), ("gemini-pro", &["generatecontent"])]);
        assert_eq!(c.pick_predict_model(&catalog).as_deref(), Some("imagen-3.0"));
        assert_eq!(c.pick_image_generate_content_model(&catalog).as_deref(), Some("gemini-2.5-flash-image"));
        assert_eq!(c.pick_generate_images_model(&catalog), None);
        assert_eq!(ImagenAI::new("", None).unwrap_err().to_string(), "Imagen API key is required");
    }
}
