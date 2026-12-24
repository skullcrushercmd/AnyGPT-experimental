//! Port of `apps/api/server/addProvider.ts`.
//!
//! `addOrUpdateProvider`: fetches an OpenAI-compatible provider's `/models` list and
//! adds (or replaces) the provider entry in providers.json, pointing at
//! `<base>/chat/completions`. Used by the admin route and the `add_provider` CLI.
//!
//! Fixes:
//! - The provider list is updated with `update_with_lock` after the model fetch. The
//!   TS loaded the list, spent up to 10 s fetching models, then saved its stale copy,
//!   silently discarding every provider stats / error update written meanwhile.
//! - The models response body is capped (32 MiB) instead of being buffered whole, and
//!   an upstream error body is logged truncated and with credentials redacted.
//! - Only `http`/`https` base URLs are fetched; the `Authorization` header uses the
//!   trimmed key (an untrimmed key with a newline made the request itself fail).

use std::time::Duration;

use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::modules::data_manager::{data_manager, DataManager, DataType};
use crate::modules::error_logger::sanitize_provider_error_text;
use crate::modules::http::http_client;
use crate::modules::provider_upsert::{upsert_provider_value_by_id, UpsertAction};
use crate::modules::user_data::js_trim;

const DEFAULT_TOKEN_SPEED: f64 = 50.0;
const MODELS_FETCH_TIMEOUT_MS: u64 = 10_000;
const MAX_MODELS_RESPONSE_BYTES: usize = 32 * 1024 * 1024;
const MAX_LOGGED_ERROR_BODY_CHARS: usize = 4_000;

/// `AddProviderPayload`
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AddProviderPayload {
    #[serde(default)]
    pub provider_base_url: String,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub provider_id: String,
}

/// `providerBaseUrl.replace(/\/$/, '')`
fn strip_one_trailing_slash(s: &str) -> &str {
    s.strip_suffix('/').unwrap_or(s)
}

async fn read_capped_body(mut resp: reqwest::Response) -> anyhow::Result<Vec<u8>> {
    let mut body = Vec::new();
    while let Some(chunk) = resp.chunk().await? {
        if body.len() + chunk.len() > MAX_MODELS_RESPONSE_BYTES {
            anyhow::bail!("response body exceeds {MAX_MODELS_RESPONSE_BYTES} bytes");
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

/// Model ids from `{ data: [{ id }, ...] }`: trimmed, non-empty strings.
pub fn parse_model_ids(data: &Value) -> Option<Vec<String>> {
    let items = data.get("data")?.as_array()?;
    Some(
        items
            .iter()
            .filter_map(|m| m.get("id").and_then(Value::as_str))
            .map(js_trim)
            .filter(|id| !id.is_empty())
            .map(str::to_string)
            .collect(),
    )
}

/// Fetch `<base>/models`. Ok(ids) or Err(model fetch error message).
async fn fetch_model_ids(models_url: &str, api_key: Option<&str>, provider_id: &str) -> Result<Vec<String>, String> {
    let scheme_ok = url::Url::parse(models_url).map(|u| matches!(u.scheme(), "http" | "https")).unwrap_or(false);
    if !scheme_ok {
        let msg = format!("Error fetching models from {models_url}. Status: undefined. Message: Invalid URL");
        tracing::error!("{msg}");
        return Err(msg);
    }
    let mut req = http_client().get(models_url).header("Content-Type", "application/json").timeout(Duration::from_millis(MODELS_FETCH_TIMEOUT_MS));
    if let Some(key) = api_key {
        req = req.header("Authorization", format!("Bearer {key}"));
    }
    let resp = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            let message = if e.is_timeout() { format!("timeout of {MODELS_FETCH_TIMEOUT_MS}ms exceeded") } else { e.to_string() };
            let msg = format!("Error fetching models from {models_url}. Status: undefined. Message: {message}");
            tracing::error!("{msg}");
            return Err(msg);
        }
    };
    let status = resp.status();
    let body = read_capped_body(resp).await;
    if !status.is_success() {
        let msg = format!(
            "Error fetching models from {models_url}. Status: {}. Message: Request failed with status code {}",
            status.as_u16(),
            status.as_u16()
        );
        tracing::error!("{msg}");
        if let Ok(bytes) = &body {
            if !bytes.is_empty() {
                let text: String = String::from_utf8_lossy(bytes).chars().take(MAX_LOGGED_ERROR_BODY_CHARS).collect();
                let pretty = serde_json::from_str::<Value>(&text).ok().and_then(|v| serde_json::to_string_pretty(&v).ok()).unwrap_or(text);
                tracing::error!("Response data: {}", sanitize_provider_error_text(&pretty));
            }
        }
        return Err(msg);
    }
    let body = match body {
        Ok(b) => b,
        Err(e) => {
            let msg = format!("Error fetching models from {models_url}. Status: {}. Message: {e}", status.as_u16());
            tracing::error!("{msg}");
            return Err(msg);
        }
    };
    let parsed = serde_json::from_slice::<Value>(&body).ok();
    match parsed.as_ref().and_then(parse_model_ids) {
        Some(ids) => {
            tracing::info!("Successfully fetched {} models from {provider_id}.", ids.len());
            Ok(ids)
        }
        None => {
            let msg = "Could not parse models from response data. Expected { data: [{ id: 'model1' }, ...] }.".to_string();
            tracing::warn!("{msg} Provider: {provider_id}, URL: {models_url}");
            Err(msg)
        }
    }
}

/// The providers.json entry for a provider (TS `newProviderEntry`).
pub fn build_provider_entry(provider_id: &str, provider_base_url: &str, api_key: Option<&str>, model_ids: &[String]) -> Value {
    let mut models = Map::new();
    for id in model_ids {
        models.insert(
            id.clone(),
            json!({
                "id": id,
                "token_generation_speed": DEFAULT_TOKEN_SPEED as i64,
                "response_times": [],
                "errors": 0,
                "consecutive_errors": 0,
                "avg_response_time": null,
                "avg_provider_latency": null,
                "avg_token_speed": null,
            }),
        );
    }
    let provider_api_key = api_key.map(js_trim).filter(|k| !k.is_empty());
    json!({
        "id": provider_id,
        "apiKey": provider_api_key,
        "provider_url": format!("{}/chat/completions", strip_one_trailing_slash(provider_base_url)),
        "models": models,
        "disabled": false,
        "avg_response_time": null,
        "avg_provider_latency": null,
        "errors": 0,
        "provider_score": null,
    })
}

/// `addOrUpdateProvider(payload)`: returns the stored entry plus `_modelFetchError`
/// (null when the models were fetched).
pub async fn add_or_update_provider(payload: &AddProviderPayload) -> anyhow::Result<Value> {
    add_or_update_provider_with(data_manager(), payload).await
}

pub async fn add_or_update_provider_with(dm: &DataManager, payload: &AddProviderPayload) -> anyhow::Result<Value> {
    let AddProviderPayload { provider_base_url, api_key, provider_id } = payload;
    if js_trim(provider_base_url).is_empty() {
        anyhow::bail!("providerBaseUrl is required and cannot be empty.");
    }
    if js_trim(provider_id).is_empty() {
        anyhow::bail!("providerId is required and cannot be empty.");
    }
    let header_key = api_key.as_deref().map(js_trim).filter(|k| !k.is_empty());

    // 1. Fetch models from the provider
    let models_url = format!("{}/models", strip_one_trailing_slash(provider_base_url));
    tracing::info!("Attempting to fetch models from: {models_url}");
    let (model_ids, model_fetch_error) = match fetch_model_ids(&models_url, header_key, provider_id).await {
        Ok(ids) => (ids, None),
        Err(e) => (Vec::new(), Some(e)),
    };

    // 2. Build the entry, 3. upsert it into the current list atomically
    let entry = build_provider_entry(provider_id, provider_base_url, api_key.as_deref(), &model_ids);
    let action = parking_lot::Mutex::new(UpsertAction::Added);
    let entry_ref = &entry;
    let action_ref = &action;
    let saved = dm
        .update_with_lock(
            DataType::Providers,
            move |current| {
                let mut providers = match current {
                    Value::Array(items) => items,
                    _ => {
                        tracing::warn!("providers.json content was not an array. Initializing with an empty array.");
                        Vec::new()
                    }
                };
                *action_ref.lock() = upsert_provider_value_by_id(&mut providers, entry_ref.clone(), None);
                async move { Ok(Value::Array(providers)) }
            },
            3,
        )
        .await;
    let action = *action.lock();
    tracing::info!("{} provider entry with ID: {provider_id}", if action == UpsertAction::Updated { "Updated" } else { "Added" });
    if let Err(error) = saved {
        tracing::error!("Error saving updated provider list via dataManager: {error:#}");
        anyhow::bail!("Failed to save providers data.");
    }
    tracing::info!("Successfully saved updated provider list via dataManager.");

    let mut out = entry;
    if let Some(obj) = out.as_object_mut() {
        obj.insert("_modelFetchError".into(), model_fetch_error.map(Value::from).unwrap_or(Value::Null));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_shape_matches_ts() {
        let e = build_provider_entry("p1", "https://x.test/v1/", Some("  sk-1 "), &["m1".into()]);
        assert_eq!(
            serde_json::to_string(&e).unwrap(),
            r#"{"id":"p1","apiKey":"sk-1","provider_url":"https://x.test/v1/chat/completions","models":{"m1":{"id":"m1","token_generation_speed":50,"response_times":[],"errors":0,"consecutive_errors":0,"avg_response_time":null,"avg_provider_latency":null,"avg_token_speed":null}},"disabled":false,"avg_response_time":null,"avg_provider_latency":null,"errors":0,"provider_score":null}"#
        );
        let e = build_provider_entry("p1", "https://x.test", Some("   "), &[]);
        assert_eq!(e["apiKey"], Value::Null);
        assert_eq!(e["provider_url"], "https://x.test/chat/completions");
    }

    #[test]
    fn model_ids_parse() {
        let v = json!({"data": [{"id": " a "}, {"id": ""}, {"x": 1}, null, {"id": 5}, {"id": "b"}]});
        assert_eq!(parse_model_ids(&v), Some(vec!["a".to_string(), "b".to_string()]));
        assert_eq!(parse_model_ids(&json!({"models": []})), None);
    }

    #[tokio::test]
    async fn validation_and_offline_add() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = crate::modules::data_manager::DataManagerConfig::with_files(dir.path().join("providers.json"), dir.path().join("keys.json"), dir.path().join("models.json"));
        cfg.tmp_dir = dir.path().join(".tmp");
        let dm = DataManager::new(cfg, None);
        let missing = AddProviderPayload { provider_base_url: " ".into(), api_key: None, provider_id: "p".into() };
        assert_eq!(add_or_update_provider_with(&dm, &missing).await.unwrap_err().to_string(), "providerBaseUrl is required and cannot be empty.");
        let missing = AddProviderPayload { provider_base_url: "http://x".into(), api_key: None, provider_id: "".into() };
        assert_eq!(add_or_update_provider_with(&dm, &missing).await.unwrap_err().to_string(), "providerId is required and cannot be empty.");
        // Unsupported scheme: added without models, with the fetch error reported.
        let p = AddProviderPayload { provider_base_url: "ftp://example.invalid".into(), api_key: Some("k".into()), provider_id: "p1".into() };
        let out = add_or_update_provider_with(&dm, &p).await.unwrap();
        assert_eq!(out["id"], "p1");
        assert!(out["_modelFetchError"].as_str().unwrap().starts_with("Error fetching models from ftp://example.invalid/models."));
        let again = add_or_update_provider_with(&dm, &p).await.unwrap();
        assert_eq!(again["id"], "p1");
        let providers = dm.load(DataType::Providers).await;
        assert_eq!(providers.as_array().unwrap().len(), 1);
        assert!(providers[0].get("_modelFetchError").is_none());
    }
}
