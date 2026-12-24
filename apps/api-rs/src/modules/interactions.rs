//! Port of `apps/api/modules/interactions.ts`.
//!
//! Stateless Gemini Interactions (deep research) support: the request is sealed into a
//! signed `interaction_id` token (`base64url(payload).base64url(HMAC-SHA256)`) bound to
//! the caller's API key through a scrypt hash, and executed when the client polls.
//! Tokens are byte-compatible with the TypeScript service (same payload layout, same
//! scrypt parameters N=2^15, r=8, p=1, keylen 32, salt = signing secret), so either
//! implementation can verify the other's tokens.
//!
//! Fixes vs. the TS:
//! - A signature of the wrong length was a `RangeError` from `timingSafeEqual` (HTTP 500
//!   in the routes); it is now `Invalid interaction_id signature.` (400), and the
//!   comparison stays constant-time.
//! - A payload that is not valid JSON (or has the wrong shape) is reported as
//!   `Invalid interaction_id token payload.` instead of a raw parser error.
//! - The scrypt API-key hash (32 MiB / ~100 ms of CPU per call) is cached in a bounded
//!   map keyed by SHA-256(secret, key) — raw keys are never retained — so polling does
//!   not redo the KDF on every request; `*_async` variants run the KDF on the blocking
//!   pool instead of stalling an async worker.
//! - The upstream error body included in `Gemini Interactions API failed: ...` is capped
//!   at 64 KiB.

use std::collections::HashMap;

use anyhow::{anyhow, bail, Context};
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use base64::Engine;
use hmac::{Hmac, Mac};
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use rand::Rng;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use crate::modules::data_manager::{data_manager, DataType};
use crate::modules::error_logger::scrypt::scrypt;
use crate::modules::http::{fetch_with_timeout, http_client};
use crate::support::js::{now_ms, truthy};

/// `InteractionRequest`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InteractionRequest {
    pub model: String,
    pub input: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation_config: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<Value>,
}

/// `InteractionTokenClient`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InteractionTokenClient {
    #[serde(rename = "gemini")]
    Gemini,
    #[serde(rename = "openai-chat")]
    OpenaiChat,
    #[serde(rename = "openai-responses")]
    OpenaiResponses,
}

/// `InteractionTokenPayload`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InteractionTokenPayload {
    pub v: u8,
    /// Unix seconds (a JS number; may be fractional in tokens minted by the TS).
    pub exp: f64,
    #[serde(rename = "apiKeyHash")]
    pub api_key_hash: String,
    pub request: InteractionRequest,
    pub client: InteractionTokenClient,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_model: Option<String>,
}

/// `{ model, agent? }` of `normalizeDeepResearchModel`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedDeepResearchModel {
    pub model: String,
    pub agent: Option<String>,
}

pub const GEMINI_API_BASE: &str = "https://generativelanguage.googleapis.com/v1beta";
const SCRYPT_N: usize = 1 << 15;
const SCRYPT_R: usize = 8;
const SCRYPT_P: usize = 1;
const API_KEY_HASH_CACHE_MAX: usize = 4096;
const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

type HmacSha256 = Hmac<Sha256>;

static API_KEY_HASH_CACHE: Lazy<Mutex<HashMap<[u8; 32], String>>> = Lazy::new(|| Mutex::new(HashMap::new()));

fn base64_url_encode(input: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(input)
}

/// `Buffer.from(s, 'base64')` after the url-safe translation: lenient like Node (skips
/// characters outside the alphabet, stops at padding, ignores a dangling character).
fn base64_url_decode(input: &str) -> Vec<u8> {
    let mut cleaned: String = input
        .chars()
        .map(|c| match c {
            '-' => '+',
            '_' => '/',
            other => other,
        })
        .take_while(|c| *c != '=')
        .filter(|c| c.is_ascii_alphanumeric() || *c == '+' || *c == '/')
        .collect();
    if cleaned.len() % 4 == 1 {
        cleaned.pop();
    }
    let engine = base64::engine::GeneralPurpose::new(
        &base64::alphabet::STANDARD,
        base64::engine::GeneralPurposeConfig::new()
            .with_decode_allow_trailing_bits(true)
            .with_decode_padding_mode(base64::engine::DecodePaddingMode::Indifferent),
    );
    engine.decode(cleaned).unwrap_or_default()
}

fn hmac_signature(secret: &str, payload_b64: &str) -> String {
    let mut mac = <HmacSha256 as Mac>::new_from_slice(secret.as_bytes()).expect("hmac accepts any key length");
    mac.update(payload_b64.as_bytes());
    let digest = mac.finalize().into_bytes();
    // TS: base64 then strip '=' and map to the url-safe alphabet.
    STANDARD.encode(digest).trim_end_matches('=').replace('+', "-").replace('/', "_")
}

fn hash_api_key_with_secret(api_key: &str, secret: &str) -> String {
    let mut h = Sha256::new();
    h.update((secret.len() as u64).to_le_bytes());
    h.update(secret.as_bytes());
    h.update(api_key.as_bytes());
    let cache_key: [u8; 32] = h.finalize().into();
    if let Some(hit) = API_KEY_HASH_CACHE.lock().get(&cache_key) {
        return hit.clone();
    }
    let derived = hex::encode(scrypt(api_key.as_bytes(), secret.as_bytes(), SCRYPT_N, SCRYPT_R, SCRYPT_P, 32));
    let mut cache = API_KEY_HASH_CACHE.lock();
    if cache.len() >= API_KEY_HASH_CACHE_MAX {
        cache.clear();
    }
    cache.insert(cache_key, derived.clone());
    derived
}

/// `hashApiKey(apiKey)`: scrypt(apiKey, INTERACTIONS_SIGNING_SECRET) as hex.
fn hash_api_key(api_key: &str) -> anyhow::Result<String> {
    let secret = get_interactions_signing_secret()?;
    Ok(hash_api_key_with_secret(api_key, &secret))
}

/// `getInteractionsSigningSecret()`.
pub fn get_interactions_signing_secret() -> anyhow::Result<String> {
    match std::env::var("INTERACTIONS_SIGNING_SECRET") {
        Ok(s) if !s.trim().is_empty() => Ok(s),
        _ => bail!("Missing INTERACTIONS_SIGNING_SECRET for interactions polling."),
    }
}

/// `normalizeDeepResearchModel(model, agent)`: `deep-research-<model>` -> `<model>` with
/// the `deep-research` agent (unless one was given).
pub fn normalize_deep_research_model(model: &str, agent: Option<&str>) -> NormalizedDeepResearchModel {
    const PREFIX: &str = "deep-research-";
    if model.len() >= PREFIX.len() && model.is_char_boundary(PREFIX.len()) && model[..PREFIX.len()].to_lowercase() == PREFIX {
        let agent = agent.filter(|a| !a.is_empty()).unwrap_or("deep-research");
        return NormalizedDeepResearchModel { model: model[PREFIX.len()..].to_string(), agent: Some(agent.to_string()) };
    }
    NormalizedDeepResearchModel { model: model.to_string(), agent: agent.map(str::to_string) }
}

/// `createInteractionToken(request, apiKey, client, ttlSeconds, secret, displayModel)`.
pub fn create_interaction_token(
    request: &InteractionRequest,
    api_key: &str,
    client: InteractionTokenClient,
    ttl_seconds: i64,
    secret: &str,
    display_model: Option<&str>,
) -> anyhow::Result<String> {
    // The TS hashes the API key with the env secret (getInteractionsSigningSecret), not
    // with `secret` (the routes pass the same value).
    let hash_secret = get_interactions_signing_secret()?;
    create_interaction_token_inner(request, api_key, client, ttl_seconds, secret, &hash_secret, display_model)
}

pub(crate) fn create_interaction_token_inner(
    request: &InteractionRequest,
    api_key: &str,
    client: InteractionTokenClient,
    ttl_seconds: i64,
    secret: &str,
    hash_secret: &str,
    display_model: Option<&str>,
) -> anyhow::Result<String> {
    let exp = now_ms().div_euclid(1000) + ttl_seconds;
    let api_key_hash = hash_api_key_with_secret(api_key, hash_secret);
    let payload = serde_json::json!({
        "v": 1,
        "exp": exp,
        "apiKeyHash": api_key_hash,
        "request": request,
        "client": client,
    });
    let mut payload = payload;
    if let (Some(dm), Value::Object(m)) = (display_model, &mut payload) {
        m.insert("display_model".into(), Value::String(dm.to_string()));
    }
    let payload_b64 = base64_url_encode(serde_json::to_string(&payload)?.as_bytes());
    let signature = hmac_signature(secret, &payload_b64);
    Ok(format!("{payload_b64}.{signature}"))
}

/// `verifyInteractionToken(token, apiKey, secret)`. Error messages match the TS (the
/// routes map "Invalid" -> 400 and "expired" -> 410).
pub fn verify_interaction_token(token: &str, api_key: &str, secret: &str) -> anyhow::Result<InteractionTokenPayload> {
    verify_interaction_token_inner(token, api_key, secret, None)
}

/// `hash_secret`: None = the env secret, read only once the signature checked out (as
/// in the TS).
pub(crate) fn verify_interaction_token_inner(
    token: &str,
    api_key: &str,
    secret: &str,
    hash_secret: Option<&str>,
) -> anyhow::Result<InteractionTokenPayload> {
    verify_interaction_token_at(token, api_key, secret, hash_secret, now_ms())
}

/// Verification against an explicit clock (tests use fixture tokens minted at a
/// fixed time).
pub(crate) fn verify_interaction_token_at(
    token: &str,
    api_key: &str,
    secret: &str,
    hash_secret: Option<&str>,
    now: i64,
) -> anyhow::Result<InteractionTokenPayload> {
    let parts: Vec<&str> = token.split('.').collect();
    if parts.len() != 2 {
        bail!("Invalid interaction_id token format.");
    }
    let (payload_b64, signature_b64) = (parts[0], parts[1]);
    let expected = hmac_signature(secret, payload_b64);
    let (a, b) = (signature_b64.as_bytes(), expected.as_bytes());
    if a.len() != b.len() || !bool::from(a.ct_eq(b)) {
        bail!("Invalid interaction_id signature.");
    }
    let payload_json = String::from_utf8_lossy(&base64_url_decode(payload_b64)).into_owned();
    let raw: Value = serde_json::from_str(&payload_json).map_err(|_| anyhow!("Invalid interaction_id token payload."))?;
    if raw.get("v").and_then(Value::as_f64) != Some(1.0) {
        bail!("Unsupported interaction_id token version.");
    }
    let exp = match raw.get("exp") {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(f64::NAN),
        _ => bail!("interaction_id token expired."),
    };
    if exp.is_nan() || exp * 1000.0 < now as f64 {
        bail!("interaction_id token expired.");
    }
    let mut normalized = raw.clone();
    if let Value::Object(m) = &mut normalized {
        m.insert("v".into(), Value::from(1));
        // `display_model: null` is not a string; treat it like undefined.
        if m.get("display_model").map(Value::is_null).unwrap_or(false) {
            m.remove("display_model");
        }
    }
    let payload: InteractionTokenPayload =
        serde_json::from_value(normalized).map_err(|_| anyhow!("Invalid interaction_id token payload."))?;
    let expected_hash = match hash_secret {
        Some(h) => hash_api_key_with_secret(api_key, h),
        None => hash_api_key(api_key)?,
    };
    if payload.api_key_hash != expected_hash {
        bail!("interaction_id token does not match API key.");
    }
    Ok(payload)
}

/// [`create_interaction_token`] with the KDF on the blocking pool.
pub async fn create_interaction_token_async(
    request: InteractionRequest,
    api_key: String,
    client: InteractionTokenClient,
    ttl_seconds: i64,
    secret: String,
    display_model: Option<String>,
) -> anyhow::Result<String> {
    tokio::task::spawn_blocking(move || {
        create_interaction_token(&request, &api_key, client, ttl_seconds, &secret, display_model.as_deref())
    })
    .await
    .context("interaction token task failed")?
}

/// [`verify_interaction_token`] with the KDF on the blocking pool.
pub async fn verify_interaction_token_async(token: String, api_key: String, secret: String) -> anyhow::Result<InteractionTokenPayload> {
    tokio::task::spawn_blocking(move || verify_interaction_token(&token, &api_key, &secret))
        .await
        .context("interaction token task failed")?
}

/// `extractOpenAIResponseFormat(responseFormat)`: the JSON schema of an OpenAI
/// `response_format`, or a bare schema object.
pub fn extract_openai_response_format(response_format: Option<&Value>) -> Option<Value> {
    let rf = match response_format {
        Some(v @ (Value::Object(_) | Value::Array(_))) => v,
        _ => return None,
    };
    let ty = rf.get("type");
    if ty.and_then(Value::as_str) == Some("json_schema") {
        let schema = rf.get("json_schema").and_then(|j| j.get("schema"));
        if truthy(schema) {
            return schema.cloned();
        }
    }
    if let Some(Value::String(t)) = ty {
        if t != "json_schema" {
            return None;
        }
    }
    if truthy(ty) && truthy(rf.get("properties")) {
        return Some(rf.clone());
    }
    None
}

fn is_gemini_candidate(p: &Value) -> bool {
    let id = p.get("id").and_then(Value::as_str).unwrap_or("");
    !truthy(p.get("disabled")) && (id.contains("gemini") || id == "google") && truthy(p.get("apiKey"))
}

/// `pickGeminiProviderKey()`: a random enabled Gemini/Google provider key.
pub async fn pick_gemini_provider_key() -> anyhow::Result<String> {
    let providers = data_manager().load(DataType::Providers).await;
    pick_gemini_provider_key_from(&providers)
}

pub(crate) fn pick_gemini_provider_key_from(providers: &Value) -> anyhow::Result<String> {
    let candidates: Vec<&Value> = providers.as_array().map(|a| a.iter().filter(|p| is_gemini_candidate(p)).collect()).unwrap_or_default();
    // (The TS fallback re-ran the same filter, so it can never find anything more.)
    if candidates.is_empty() {
        bail!("No configured Gemini provider API key available.");
    }
    let pick = candidates[rand::thread_rng().gen_range(0..candidates.len())];
    Ok(crate::support::js::js_string(pick.get("apiKey").unwrap_or(&Value::Null)))
}

pub(crate) fn build_interaction_body(request: &InteractionRequest) -> Value {
    let mut body = Map::new();
    body.insert("model".into(), Value::String(request.model.clone()));
    body.insert("input".into(), Value::String(request.input.clone()));
    if let Some(tools) = request.tools.as_ref().filter(|t| !t.is_empty()) {
        body.insert("tools".into(), Value::Array(tools.clone()));
    }
    for (key, value) in [("response_format", &request.response_format), ("generation_config", &request.generation_config)] {
        if let Some(v @ (Value::Object(_) | Value::Array(_))) = value {
            body.insert(key.into(), v.clone());
        }
    }
    Value::Object(body)
}

/// `executeGeminiInteraction(request, providerApiKey)`: POST `/interactions` upstream.
pub async fn execute_gemini_interaction(request: &InteractionRequest, provider_api_key: Option<&str>) -> anyhow::Result<Value> {
    execute_gemini_interaction_at(GEMINI_API_BASE, request, provider_api_key).await
}

pub(crate) async fn execute_gemini_interaction_at(base: &str, request: &InteractionRequest, provider_api_key: Option<&str>) -> anyhow::Result<Value> {
    let api_key = match provider_api_key.filter(|k| !k.is_empty()) {
        Some(k) => k.to_string(),
        None => pick_gemini_provider_key().await?,
    };
    let body = build_interaction_body(request);
    let builder = http_client()
        .post(format!("{base}/interactions"))
        .header("Content-Type", "application/json")
        .header("x-goog-api-key", api_key)
        .body(serde_json::to_vec(&body)?);
    let response = fetch_with_timeout(builder, None).await.map_err(|e| anyhow!(e.without_url()))?;
    let status = response.status();
    if !status.is_success() {
        let error_text = read_capped_text(response, MAX_ERROR_BODY_BYTES).await;
        bail!(
            "Gemini Interactions API failed: [{} {}] {}",
            status.as_u16(),
            status.canonical_reason().unwrap_or(""),
            error_text
        );
    }
    let bytes = response.bytes().await.map_err(|e| anyhow!(e.without_url()))?;
    Ok(serde_json::from_slice(&bytes)?)
}

async fn read_capped_text(mut response: reqwest::Response, cap: usize) -> String {
    let mut buf: Vec<u8> = Vec::new();
    while let Ok(Some(chunk)) = response.chunk().await {
        let room = cap.saturating_sub(buf.len());
        buf.extend_from_slice(&chunk[..chunk.len().min(room)]);
        if buf.len() >= cap {
            break;
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

#[cfg(test)]
mod tests;
