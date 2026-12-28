//! Port of `apps/api/modules/openaiProviderSelection.ts`.
//!
//! Picks upstream provider keys for the OpenAI-compatible media/embedding/audio routes
//! out of `providers.json`: filters by model support, required capabilities and recent
//! error signals (invalid keys, OpenRouter billing failures, rate limits / timeouts,
//! Gemini catalog auth failures), then shuffles so load spreads across keys. Also caches
//! model capabilities from `models.json` for `enforceModelCapabilities`.
//!
//! Selection results are plain structs (camelCase when serialized, like the TS objects).
//! Every list function has a pure `*_from(providers, ..)` variant that takes the
//! providers array and an RNG, used by the async wrappers and by the tests.
//!
//! Fixes vs. the TS:
//! - A non-numeric `MODEL_CAPS_CACHE_MS` / `XAI_PROVIDER_KEY_CACHE_MS` made the expiry
//!   `NaN`, so the cache never expired; non-finite values now use the default.
//! - Providers whose `id` is missing or not a string no longer throw a `TypeError` in the
//!   middle of a selection (they are treated as id `""`).

use std::collections::HashMap;
use std::sync::Arc;

use indexmap::IndexMap;
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use rand::Rng;
use serde::Serialize;
use serde_json::{json, Value};

use crate::modules::data_manager::{data_manager, DataType};
use crate::modules::error_classification::js_trim;
use crate::modules::openai_route_utils::{is_gpt_image_model_id, is_sora_video_model_id, resolve_sora_video_model_id};
use crate::modules::url_guards::{contains_open_ai_api_key_help_link, url_has_expected_hostname};
use crate::support::compat::Response;
use crate::support::js::{js_number, js_string, now_iso, now_ms, truthy};

const OPENAI_DEFAULT_URL: &str = "https://api.openai.com";
const XAI_DEFAULT_URL: &str = "https://api.x.ai";
const GEMINI_DEFAULT_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

fn cache_ms(name: &str) -> i64 {
    let n = crate::support::env::number(name, 5000.0);
    let n = if n.is_finite() { n } else { 5000.0 };
    n.max(1000.0) as i64
}

static MODEL_CAPS_CACHE_MS: Lazy<i64> = Lazy::new(|| cache_ms("MODEL_CAPS_CACHE_MS"));
static XAI_PROVIDER_KEY_CACHE_MS: Lazy<i64> = Lazy::new(|| cache_ms("XAI_PROVIDER_KEY_CACHE_MS"));

struct ModelCapsCache {
    expires_at: i64,
    /// `local_models::generation()` at that time.
    local: u64,
    map: Arc<HashMap<String, Vec<String>>>,
}

static MODEL_CAPS_CACHE: Lazy<Mutex<Option<ModelCapsCache>>> = Lazy::new(|| Mutex::new(None));
static XAI_PROVIDER_KEY_CACHE: Lazy<Mutex<Option<(i64, Option<ProviderKey>)>>> = Lazy::new(|| Mutex::new(None));

/// `{ apiKey, baseUrl }`
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProviderKey {
    pub api_key: String,
    pub base_url: String,
}

/// `{ providerId, apiKey, baseUrl }`
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProviderKeySelection {
    pub provider_id: String,
    pub api_key: String,
    pub base_url: String,
}

/// `'openai' | 'xai' | 'gemini'`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ProviderKind {
    Openai,
    Xai,
    Gemini,
}

/// `EmbeddingProviderSelection` (`kind` is `openai` or `gemini`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddingProviderSelection {
    pub api_key: String,
    pub base_url: String,
    pub kind: ProviderKind,
}

/// `ImageGenerationProviderSelection` / `VideoGenerationProviderSelection`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GenerationProviderSelection {
    pub provider_id: String,
    pub api_key: String,
    pub base_url: String,
    pub kind: ProviderKind,
}

pub type ImageGenerationProviderSelection = GenerationProviderSelection;
pub type VideoGenerationProviderSelection = GenerationProviderSelection;

/// `VideoGenerationProviderKind`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum VideoGenerationProviderKind {
    Openai,
    Xai,
    Gemini,
    Other,
}

/// `VideoGenerationProviderAvailability`
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VideoGenerationProviderAvailability {
    pub providers: Vec<VideoGenerationProviderSelection>,
    pub total_matches: usize,
    /// Insertion-ordered like the TS `Partial<Record<kind, number>>`.
    pub kind_counts: IndexMap<VideoGenerationProviderKind, usize>,
}

// ---------------------------------------------------------------------------
// URL helpers
// ---------------------------------------------------------------------------

/// `extractOrigin(urlStr)`: the URL's origin, or `https://api.openai.com` when invalid.
pub fn extract_origin(url_str: &str) -> String {
    match url::Url::parse(url_str) {
        Ok(u) => u.origin().ascii_serialization(),
        Err(_) => OPENAI_DEFAULT_URL.to_string(),
    }
}

/// `extractApiBase(urlStr, fallback)`: origin + path (no trailing slash), using the
/// fallback's path when the URL has none.
pub fn extract_api_base(url_str: &str, fallback: &str) -> String {
    let (Ok(url), Ok(fallback_url)) = (url::Url::parse(url_str), url::Url::parse(fallback)) else {
        return fallback.to_string();
    };
    let mut pathname = url.path().to_string();
    if pathname.is_empty() {
        pathname = fallback_url.path().to_string();
    }
    if pathname.is_empty() || pathname == "/" {
        pathname = fallback_url.path().to_string();
    }
    if pathname.len() > 1 && pathname.ends_with('/') {
        pathname.pop();
    }
    format!("{}{}", url.origin().ascii_serialization(), pathname)
}

// ---------------------------------------------------------------------------
// Provider field access with JS semantics
// ---------------------------------------------------------------------------

fn pid(p: &Value) -> String {
    match p.get("id") {
        Some(Value::String(s)) => s.clone(),
        Some(v) if truthy(Some(v)) => js_string(v),
        _ => String::new(),
    }
}

/// `String(p.a || p.b || '')`
fn first_truthy_string(p: &Value, keys: &[&str]) -> String {
    keys.iter().filter_map(|k| p.get(*k)).find(|v| truthy(Some(v))).map(js_string).unwrap_or_default()
}

fn last_error(p: &Value) -> String {
    first_truthy_string(p, &["lastError", "last_error"]).to_lowercase()
}

fn last_status(p: &Value) -> f64 {
    let v = ["lastStatus", "last_status"].iter().filter_map(|k| p.get(*k)).find(|v| truthy(Some(v)));
    v.map(js_number).unwrap_or(0.0)
}

fn is_disabled(p: &Value) -> bool {
    truthy(p.get("disabled"))
}

fn api_key(p: &Value) -> String {
    p.get("apiKey").map(js_string).unwrap_or_default()
}

fn provider_url_or<'a>(p: &'a Value, default: &'a str) -> String {
    match p.get("provider_url") {
        Some(v) if truthy(Some(v)) => js_string(v),
        _ => default.to_string(),
    }
}

/// `p.models && modelId in p.models`
fn has_model(p: &Value, model_id: &str) -> bool {
    match p.get("models") {
        Some(Value::Object(m)) => m.contains_key(model_id),
        Some(Value::Array(a)) => model_id.parse::<usize>().map(|i| i < a.len()).unwrap_or(false),
        _ => false,
    }
}

fn model_entry<'a>(p: &'a Value, model_id: &str) -> Option<&'a Value> {
    p.get("models").and_then(|m| m.as_object()).and_then(|m| m.get(model_id))
}

fn is_gemini_like_provider_id(provider_id: &str) -> bool {
    let n = provider_id.to_lowercase();
    n.contains("gemini") || n.contains("google")
}

fn any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

fn has_recent_rate_limit_or_timeout_signal(p: &Value) -> bool {
    let e = last_error(p);
    let status = last_status(p);
    let code = first_truthy_string(p, &["lastErrorCode", "last_error_code"]).to_lowercase();
    let memory_pressure_like = code == "memory_pressure"
        || any(&e, &["memory pressure", "rejected under memory pressure", "swap_used_mb=", "rss_mb=", "active_runtime_mb=", "external_mb=", "heap_used_mb="]);
    let upstream_instability_like = [500.0, 502.0, 503.0, 504.0].contains(&status)
        || ["ecconnreset", "econnreset", "etimedout", "econnaborted"].contains(&code.as_str())
        || any(
            &e,
            &[
                "timeout",
                "timed out",
                "econnaborted",
                "server error",
                "server_error",
                "temporarily unavailable",
                "bad gateway",
                "gateway timeout",
                "service unavailable",
                "overloaded",
                "overload",
            ],
        );
    let capability_blocked_like = code == "provider_cap_blocked"
        || code == "provider_model_removed"
        || any(
            &e,
            &[
                "provider_cap_blocked",
                "provider_model_removed",
                "image generation unavailable in country",
                "image generation unavailable in provider region",
                "generation is unavailable in your country",
                "generation is unavailable in your region",
            ],
        );
    memory_pressure_like
        || upstream_instability_like
        || capability_blocked_like
        || code == "econnaborted"
        || [408.0, 409.0, 425.0, 429.0].contains(&status)
        || any(
            &e,
            &[
                "timeout",
                "timed out",
                "rate limit",
                "rate_limit",
                "too many requests",
                "resource_exhausted",
                "quota exceeded",
                "quota exhausted",
                "you exceeded your current quota",
                "exceeded your current quota",
                "insufficient_quota",
                "insufficient quota",
                "check your plan and billing",
                "plan and billing details",
                "billing details on our website",
                "account is not active",
                "billing_not_active",
                "billing not active",
                "billing_hard_limit_reached",
                "billing hard limit",
                "billing_limit_user_error",
            ],
        )
}

fn has_open_router_billing_failure_signal(p: &Value) -> bool {
    let provider_id = pid(p).to_lowercase();
    let provider_type = first_truthy_string(p, &["provider", "type"]).to_lowercase();
    let url = p.get("provider_url").and_then(Value::as_str);
    let is_open_router =
        provider_id.contains("openrouter") || provider_type.contains("openrouter") || url_has_expected_hostname(url, &["openrouter.ai"]);
    if !is_open_router {
        return false;
    }
    let disabled_reason = first_truthy_string(p, &["disabled_reason"]).to_lowercase();
    let combined = format!("{} {}", last_error(p), disabled_reason);
    any(&combined, &["payment required", "insufficient credits", "insufficient credit", "billing", "credits", "402"])
}

fn has_invalid_open_ai_key_signal(p: &Value) -> bool {
    let provider_id = pid(p).to_lowercase();
    let provider_type = first_truthy_string(p, &["provider", "type"]).to_lowercase();
    if !provider_id.contains("openai") && !provider_type.contains("openai") {
        return false;
    }
    let e = last_error(p);
    if e.is_empty() {
        return false;
    }
    any(&e, &["invalid api key", "incorrect api key provided", "invalid_api_key", "api key provided is invalid", "api key not found"])
        || contains_open_ai_api_key_help_link(Some(&e))
}

fn has_recent_gemini_catalog_auth_failure_signal(p: &Value) -> bool {
    if !is_gemini_like_provider_id(&pid(p)) {
        return false;
    }
    let e = last_error(p);
    let code = first_truthy_string(p, &["lastErrorCode", "last_error_code", "error_code"]).to_lowercase();
    let status = last_status(p);
    [
        "api_key_invalid",
        "gemini_invalid_api_key",
        "gemini_api_disabled",
        "gemini_catalog_auth_disabled",
        "gemini_project_auth_failure",
        "service_disabled",
        "consumer_suspended",
        "access_not_configured",
    ]
    .contains(&code.as_str())
        || (status == 400.0 && e.contains("api key"))
        || any(
            &e,
            &[
                "gemini listmodels failed",
                "api key not found",
                "api key not valid",
                "invalid api key",
                "api_key_invalid",
                "api key invalid",
                "gemini api has not been used",
                "generative language api has not been used in project",
                "generative language api is disabled",
                "lightning dunning decision is deny",
                "your project has been denied access",
                "project has been denied access",
                "accessnotconfigured",
                "permission_denied",
                "service_disabled",
                "gemini_project_auth_failure",
            ],
        )
        || (e.contains("requests to this api") && e.contains("are blocked"))
        || (e.contains("consumer") && e.contains("suspended"))
}

fn shuffle_array<T: Clone, R: Rng + ?Sized>(items: &[T], rng: &mut R) -> Vec<T> {
    let mut shuffled = items.to_vec();
    for index in (1..shuffled.len()).rev() {
        let swap_index = rng.gen_range(0..=index);
        shuffled.swap(index, swap_index);
    }
    shuffled
}

fn map_generation_provider_selection(p: &Value, gemini_includes_imagen: bool) -> GenerationProviderSelection {
    let id = pid(p);
    if is_gemini_like_provider_id(&id) || (gemini_includes_imagen && id.contains("imagen")) {
        return GenerationProviderSelection {
            provider_id: id,
            api_key: api_key(p),
            base_url: extract_api_base(&provider_url_or(p, GEMINI_DEFAULT_URL), GEMINI_DEFAULT_URL),
            kind: ProviderKind::Gemini,
        };
    }
    if id.contains("xai") {
        return GenerationProviderSelection {
            provider_id: id,
            api_key: api_key(p),
            base_url: extract_origin(&provider_url_or(p, XAI_DEFAULT_URL)),
            kind: ProviderKind::Xai,
        };
    }
    GenerationProviderSelection {
        provider_id: id,
        api_key: api_key(p),
        base_url: extract_origin(&provider_url_or(p, OPENAI_DEFAULT_URL)),
        kind: ProviderKind::Openai,
    }
}

fn map_image_generation_provider_selection(p: &Value) -> ImageGenerationProviderSelection {
    map_generation_provider_selection(p, true)
}

fn map_video_generation_provider_selection(p: &Value) -> VideoGenerationProviderSelection {
    map_generation_provider_selection(p, false)
}

fn should_ignore_capability_skip(model_id: &str, capability: &str) -> bool {
    capability == "image_input" && is_gpt_image_model_id(model_id)
}

fn provider_supports_required_caps(model_id: &str, model_data: Option<&Value>, required_caps: &[String]) -> bool {
    if required_caps.is_empty() {
        return true;
    }
    let skips = model_data.and_then(|m| m.get("capability_skips"));
    if !truthy(skips) {
        return true;
    }
    let skips = skips.unwrap_or(&Value::Null);
    !required_caps.iter().any(|cap| !should_ignore_capability_skip(model_id, cap) && truthy(skips.get(cap.as_str())))
}

fn augment_known_capabilities(model_id: &str, capabilities: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let add = |c: &str, out: &mut Vec<String>| {
        if !out.iter().any(|x| x == c) {
            out.push(c.to_string());
        }
    };
    for c in capabilities {
        add(c, &mut out);
    }
    if is_gpt_image_model_id(model_id) {
        add("image_input", &mut out);
        add("image_output", &mut out);
    }
    if is_sora_video_model_id(model_id) {
        add("image_input", &mut out);
    }
    out
}

/// `normalizeModelIdVariants(modelId)`: the id, the id without its `namespace/` prefix,
/// and the Sora upstream model id.
pub fn normalize_model_id_variants(model_id: &str) -> Vec<String> {
    let raw = js_trim(model_id);
    if raw.is_empty() {
        return Vec::new();
    }
    let mut variants = vec![raw.to_string()];
    if let Some(slash) = raw.find('/') {
        if slash > 0 && slash + 1 < raw.len() {
            let tail = raw[slash + 1..].to_string();
            if !variants.contains(&tail) {
                variants.push(tail);
            }
        }
    }
    if let Some(sora) = resolve_sora_video_model_id(raw) {
        if !sora.provider_model_id.is_empty() && !variants.contains(&sora.provider_model_id) {
            variants.push(sora.provider_model_id);
        }
    }
    variants
}

pub(crate) fn build_model_caps_map(models_file: &Value) -> HashMap<String, Vec<String>> {
    let mut map = HashMap::new();
    for model in models_file.get("data").and_then(Value::as_array).into_iter().flatten() {
        let id = match model.get("id") {
            Some(v) if truthy(Some(v)) => js_string(v),
            _ => continue,
        };
        let caps: Vec<String> = match model.get("capabilities") {
            Some(Value::Array(a)) => a.iter().map(js_string).collect(),
            _ => Vec::new(),
        };
        let augmented = augment_known_capabilities(&id, &caps);
        if !augmented.is_empty() {
            map.insert(id, augmented);
        }
    }
    map
}

/// `getModelCapabilities(modelId)`: capabilities from models.json (cached for
/// `MODEL_CAPS_CACHE_MS`), matched by id variant. `None` when unknown.
pub async fn get_model_capabilities(model_id: &str) -> Option<Vec<String>> {
    let now = now_ms();
    let local = crate::local_models::generation();
    let cached = {
        let guard = MODEL_CAPS_CACHE.lock();
        guard.as_ref().filter(|c| now <= c.expires_at && c.local == local).map(|c| c.map.clone())
    };
    let map = match cached {
        Some(m) => m,
        None => {
            let models_file = data_manager().load(DataType::Models).await;
            let map = Arc::new(build_model_caps_map(&models_file));
            *MODEL_CAPS_CACHE.lock() = Some(ModelCapsCache { expires_at: now + *MODEL_CAPS_CACHE_MS, local, map: map.clone() });
            map
        }
    };
    normalize_model_id_variants(model_id).iter().find_map(|v| map.get(v).cloned())
}

/// `enforceModelCapabilities(modelId, requiredCaps, response)`: sends a 400 and returns
/// false when the model is known to lack one of the required capabilities.
pub async fn enforce_model_capabilities(model_id: &str, required_caps: &[String], response: &Response) -> bool {
    if required_caps.is_empty() {
        return true;
    }
    let Some(caps) = get_model_capabilities(model_id).await else { return true };
    if caps.is_empty() {
        return true;
    }
    let missing: Vec<&str> = required_caps.iter().filter(|c| !caps.contains(c)).map(String::as_str).collect();
    if missing.is_empty() {
        return true;
    }
    if !response.completed() {
        response.status(400).json(json!({
            "error": format!("Model {model_id} missing required capabilities: {}", missing.join(", ")),
            "timestamp": now_iso(),
        }));
    }
    false
}

fn as_slice(providers: &Value) -> &[Value] {
    providers.as_array().map(Vec::as_slice).unwrap_or(&[])
}

fn openai_matches<'a>(providers: &'a [Value], model_id: &str, required_caps: &[String]) -> Vec<&'a Value> {
    let requires_tool_calling = required_caps.iter().any(|c| c == "tool_calling");
    providers
        .iter()
        .filter(|p| {
            !is_disabled(p)
                && pid(p).contains("openai")
                && !has_invalid_open_ai_key_signal(p)
                && !has_open_router_billing_failure_signal(p)
                && (!requires_tool_calling || !has_recent_rate_limit_or_timeout_signal(p))
                && truthy(p.get("apiKey"))
                && has_model(p, model_id)
        })
        .collect()
}

/// Pure core of [`pick_openai_provider_key`].
pub fn pick_openai_provider_key_from<R: Rng + ?Sized>(providers: &Value, model_id: &str, required_caps: &[String], rng: &mut R) -> Option<ProviderKey> {
    let providers = as_slice(providers);
    let matches = openai_matches(providers, model_id, required_caps);
    let candidates: Vec<&Value> = if required_caps.is_empty() {
        matches.clone()
    } else {
        matches.iter().copied().filter(|p| provider_supports_required_caps(model_id, model_entry(p, model_id), required_caps)).collect()
    };
    if candidates.is_empty() {
        if !matches.is_empty() {
            return None;
        }
        let fallback = providers.iter().find(|p| !is_disabled(p) && pid(p).contains("openai") && truthy(p.get("apiKey")))?;
        return Some(ProviderKey { api_key: api_key(fallback), base_url: extract_origin(&provider_url_or(fallback, OPENAI_DEFAULT_URL)) });
    }
    let pick = candidates[rng.gen_range(0..candidates.len())];
    Some(ProviderKey { api_key: api_key(pick), base_url: extract_origin(&provider_url_or(pick, OPENAI_DEFAULT_URL)) })
}

/// `pickOpenAIProviderKey(modelId, requiredCaps)`: a random healthy OpenAI provider key
/// serving the model; any enabled OpenAI key when no provider lists the model.
pub async fn pick_openai_provider_key(model_id: &str, required_caps: &[String]) -> Option<ProviderKey> {
    let providers = data_manager().load(DataType::Providers).await;
    pick_openai_provider_key_from(&providers, model_id, required_caps, &mut rand::thread_rng())
}

/// Pure core of [`list_openai_provider_keys`].
pub fn list_openai_provider_keys_from<R: Rng + ?Sized>(providers: &Value, model_id: &str, required_caps: &[String], rng: &mut R) -> Vec<ProviderKeySelection> {
    let matches = openai_matches(as_slice(providers), model_id, required_caps);
    let candidates: Vec<&Value> = if required_caps.is_empty() {
        matches.clone()
    } else {
        matches.iter().copied().filter(|p| provider_supports_required_caps(model_id, model_entry(p, model_id), required_caps)).collect()
    };
    let pool = if !candidates.is_empty() { candidates } else { matches };
    shuffle_array(&pool, rng)
        .into_iter()
        .map(|p| ProviderKeySelection { provider_id: pid(p), api_key: api_key(p), base_url: extract_origin(&provider_url_or(p, OPENAI_DEFAULT_URL)) })
        .collect()
}

/// `listOpenAIProviderKeys(modelId, requiredCaps)`: every matching OpenAI key, shuffled,
/// so callers can fail over across keys.
pub async fn list_openai_provider_keys(model_id: &str, required_caps: &[String]) -> Vec<ProviderKeySelection> {
    let providers = data_manager().load(DataType::Providers).await;
    list_openai_provider_keys_from(&providers, model_id, required_caps, &mut rand::thread_rng())
}

/// Pure core of [`list_gemini_provider_keys`].
pub fn list_gemini_provider_keys_from<R: Rng + ?Sized>(providers: &Value, model_id: &str, rng: &mut R) -> Vec<ProviderKeySelection> {
    let providers = as_slice(providers);
    let base = |p: &Value| !is_disabled(p) && is_gemini_like_provider_id(&pid(p)) && truthy(p.get("apiKey")) && has_model(p, model_id);
    let matches: Vec<&Value> = providers.iter().filter(|p| base(p) && !has_recent_gemini_catalog_auth_failure_signal(p)).collect();
    let pool: Vec<&Value> = if !matches.is_empty() { matches } else { providers.iter().filter(|p| base(p)).collect() };
    shuffle_array(&pool, rng)
        .into_iter()
        .map(|p| ProviderKeySelection {
            provider_id: pid(p),
            api_key: api_key(p),
            base_url: extract_api_base(&provider_url_or(p, GEMINI_DEFAULT_URL), GEMINI_DEFAULT_URL),
        })
        .collect()
}

/// `listGeminiProviderKeys(modelId)`: Gemini-family keys serving the model, shuffled.
pub async fn list_gemini_provider_keys(model_id: &str) -> Vec<ProviderKeySelection> {
    let providers = data_manager().load(DataType::Providers).await;
    list_gemini_provider_keys_from(&providers, model_id, &mut rand::thread_rng())
}

/// Pure core of [`pick_embedding_provider_key`].
pub fn pick_embedding_provider_key_from<R: Rng + ?Sized>(providers: &Value, model_id: &str, rng: &mut R) -> Option<EmbeddingProviderSelection> {
    let matches: Vec<&Value> =
        as_slice(providers).iter().filter(|p| !is_disabled(p) && truthy(p.get("apiKey")) && has_model(p, model_id)).collect();
    if matches.is_empty() {
        return None;
    }
    let openai: Vec<&Value> = matches.iter().copied().filter(|p| pid(p).contains("openai")).collect();
    let gemini: Vec<&Value> = matches.iter().copied().filter(|p| is_gemini_like_provider_id(&pid(p))).collect();
    let pick_from = if !openai.is_empty() {
        openai
    } else if !gemini.is_empty() {
        gemini
    } else {
        matches
    };
    let pick = pick_from[rng.gen_range(0..pick_from.len())];
    if is_gemini_like_provider_id(&pid(pick)) {
        return Some(EmbeddingProviderSelection {
            api_key: api_key(pick),
            base_url: extract_api_base(&provider_url_or(pick, GEMINI_DEFAULT_URL), GEMINI_DEFAULT_URL),
            kind: ProviderKind::Gemini,
        });
    }
    Some(EmbeddingProviderSelection {
        api_key: api_key(pick),
        base_url: extract_origin(&provider_url_or(pick, OPENAI_DEFAULT_URL)),
        kind: ProviderKind::Openai,
    })
}

/// `pickEmbeddingProviderKey(modelId)`: prefers OpenAI, then Gemini, then anything.
pub async fn pick_embedding_provider_key(model_id: &str) -> Option<EmbeddingProviderSelection> {
    let providers = data_manager().load(DataType::Providers).await;
    pick_embedding_provider_key_from(&providers, model_id, &mut rand::thread_rng())
}

/// `pickImageGenProviderKey(modelId, requiredCaps)`.
pub async fn pick_image_gen_provider_key(model_id: &str, required_caps: &[String]) -> Option<ImageGenerationProviderSelection> {
    list_image_gen_providers(model_id, required_caps).await.into_iter().next()
}

/// Pure core of [`list_image_gen_providers`].
pub fn list_image_gen_providers_from<R: Rng + ?Sized>(
    providers: &Value,
    model_id: &str,
    required_caps: &[String],
    rng: &mut R,
) -> Vec<ImageGenerationProviderSelection> {
    let variants = normalize_model_id_variants(model_id);
    let is_gemini_or_imagen = |p: &Value| {
        let id = pid(p);
        is_gemini_like_provider_id(&id) || id.contains("imagen")
    };
    let matches: Vec<&Value> = as_slice(providers)
        .iter()
        .filter(|p| {
            let id = pid(p);
            (id.contains("openai") || id.contains("xai") || is_gemini_like_provider_id(&id) || id.contains("imagen"))
                && truthy(p.get("apiKey"))
                && truthy(p.get("models"))
                && variants.iter().any(|v| has_model(p, v))
        })
        .collect();
    let capability_matches: Vec<&Value> = if required_caps.is_empty() {
        matches.clone()
    } else {
        matches
            .iter()
            .copied()
            .filter(|p| {
                let model_data = variants.iter().find_map(|v| model_entry(p, v));
                provider_supports_required_caps(model_id, model_data, required_caps)
            })
            .collect()
    };
    let supported: Vec<&Value> = capability_matches
        .iter()
        .copied()
        .filter(|p| {
            if is_gemini_or_imagen(p) {
                return !has_recent_gemini_catalog_auth_failure_signal(p);
            }
            !is_disabled(p) && !has_invalid_open_ai_key_signal(p) && !has_open_router_billing_failure_signal(p)
        })
        .collect();
    let stable: Vec<&Value> =
        supported.iter().copied().filter(|p| is_gemini_or_imagen(p) || !has_recent_rate_limit_or_timeout_signal(p)).collect();
    let pick_from = [stable, supported, capability_matches, matches].into_iter().find(|v| !v.is_empty()).unwrap_or_default();
    shuffle_array(&pick_from, rng).into_iter().map(map_image_generation_provider_selection).collect()
}

/// `listImageGenProviders(modelId, requiredCaps)`: image providers for the model, the
/// healthiest tier first available, shuffled.
pub async fn list_image_gen_providers(model_id: &str, required_caps: &[String]) -> Vec<ImageGenerationProviderSelection> {
    let providers = data_manager().load(DataType::Providers).await;
    list_image_gen_providers_from(&providers, model_id, required_caps, &mut rand::thread_rng())
}

/// `pickVideoGenProviderKey(modelId)`.
pub async fn pick_video_gen_provider_key(model_id: &str) -> Option<VideoGenerationProviderSelection> {
    list_video_gen_providers(model_id).await.into_iter().next()
}

fn classify_video_generation_provider_kind(p: &Value) -> VideoGenerationProviderKind {
    let id = pid(p);
    if id.contains("openai") {
        return VideoGenerationProviderKind::Openai;
    }
    if id.contains("xai") {
        return VideoGenerationProviderKind::Xai;
    }
    let field = |k: &str| match p.get(k) {
        Some(v) if !v.is_null() => js_string(v),
        _ => String::new(),
    };
    if is_gemini_like_provider_id(&id) || field("provider").contains("gemini") || field("type").contains("gemini") {
        return VideoGenerationProviderKind::Gemini;
    }
    VideoGenerationProviderKind::Other
}

fn keep<'a>(list: &[&'a Value], f: &dyn Fn(&Value) -> bool) -> Vec<&'a Value> {
    list.iter().copied().filter(|p| f(p)).collect()
}

/// Pure core of [`inspect_video_gen_provider_availability`].
pub fn inspect_video_gen_provider_availability_from<R: Rng + ?Sized>(
    providers: &Value,
    model_id: &str,
    rng: &mut R,
) -> VideoGenerationProviderAvailability {
    let variants = normalize_model_id_variants(model_id);
    let matches: Vec<&Value> = as_slice(providers)
        .iter()
        .filter(|p| !is_disabled(p) && truthy(p.get("apiKey")) && truthy(p.get("models")) && variants.iter().any(|v| has_model(p, v)))
        .collect();
    let mut kind_counts: IndexMap<VideoGenerationProviderKind, usize> = IndexMap::new();
    for p in &matches {
        *kind_counts.entry(classify_video_generation_provider_kind(p)).or_insert(0) += 1;
    }
    let total_matches = matches.len();
    let done = |list: Vec<&Value>, rng: &mut R, kind_counts: IndexMap<_, _>| VideoGenerationProviderAvailability {
        providers: shuffle_array(&list, rng).into_iter().map(map_video_generation_provider_selection).collect(),
        total_matches,
        kind_counts,
    };

    let inv = has_invalid_open_ai_key_signal;
    let orb = has_open_router_billing_failure_signal;
    let gem = has_recent_gemini_catalog_auth_failure_signal;
    let rl = has_recent_rate_limit_or_timeout_signal;
    let is_or = |p: &Value| pid(p).contains("openrouter");

    let supported: Vec<&Value> = matches
        .iter()
        .copied()
        .filter(|p| {
            let id = pid(p);
            (id.contains("xai") || id.contains("openai") || is_gemini_like_provider_id(&id)) && !inv(p) && !gem(p)
        })
        .collect();
    if supported.is_empty() {
        return VideoGenerationProviderAvailability { providers: Vec::new(), total_matches, kind_counts };
    }
    let auth_healthy = keep(&supported, &|p| !inv(p) && !orb(p) && !gem(p));
    let stable_auth_healthy = keep(&auth_healthy, &|p| !rl(p));
    let timeout_stable_supported = keep(&supported, &|p| !rl(p) && !inv(p) && !orb(p) && !gem(p));
    let preferred = if !stable_auth_healthy.is_empty() {
        stable_auth_healthy
    } else if !timeout_stable_supported.is_empty() {
        timeout_stable_supported
    } else {
        auth_healthy.clone()
    };
    let non_or = keep(&preferred, &|p| !is_or(p));
    let or_healthy = keep(&preferred, &|p| is_or(p));
    let degraded_or = keep(&supported, &|p| is_or(p) && !inv(p) && !gem(p) && orb(p));
    if !non_or.is_empty() {
        let mut all = non_or.clone();
        all.extend(or_healthy.iter().copied());
        all.extend(degraded_or.iter().copied());
        return done(all, rng, kind_counts);
    }
    let mut prioritized = non_or.clone();
    prioritized.extend(or_healthy.iter().copied());
    let or_healthy_matches = keep(&prioritized, &|p| !(is_or(p) && (rl(p) || inv(p) || orb(p))));
    let quota_and_auth_healthy = keep(&or_healthy_matches, &|p| !inv(p) && !orb(p));
    let healthy = keep(&quota_and_auth_healthy, &|p| !rl(p));
    if !healthy.is_empty() {
        return done(healthy, rng, kind_counts);
    }
    let non_exhausted = keep(&auth_healthy, &|p| !rl(p) && !inv(p) && !gem(p));
    let non_rate_limited = keep(&non_exhausted, &|p| !rl(p) && !inv(p) && !gem(p));
    let non_auth_broken = keep(&supported, &|p| !inv(p) && !gem(p));
    let clean = if !non_rate_limited.is_empty() { non_rate_limited } else { non_auth_broken };
    let pick_from = if !clean.is_empty() { clean } else { supported };
    done(pick_from, rng, kind_counts)
}

/// `inspectVideoGenProviderAvailability(modelId)`: video providers for the model plus
/// match counts per provider kind (for error messages).
pub async fn inspect_video_gen_provider_availability(model_id: &str) -> VideoGenerationProviderAvailability {
    let providers = data_manager().load(DataType::Providers).await;
    inspect_video_gen_provider_availability_from(&providers, model_id, &mut rand::thread_rng())
}

/// `listVideoGenProviders(modelId)`.
pub async fn list_video_gen_providers(model_id: &str) -> Vec<VideoGenerationProviderSelection> {
    inspect_video_gen_provider_availability(model_id).await.providers
}

/// Pure core of [`list_any_video_providers`].
pub fn list_any_video_providers_from<R: Rng + ?Sized>(providers: &Value, rng: &mut R) -> Vec<VideoGenerationProviderSelection> {
    let matches: Vec<&Value> = as_slice(providers)
        .iter()
        .filter(|p| {
            let id = pid(p);
            !is_disabled(p)
                && (id.contains("xai") || id.contains("openai"))
                && !has_invalid_open_ai_key_signal(p)
                && !has_open_router_billing_failure_signal(p)
                && truthy(p.get("apiKey"))
        })
        .collect();
    shuffle_array(&matches, rng).into_iter().map(map_video_generation_provider_selection).collect()
}

/// `listAnyVideoProviders()`: every healthy xAI/OpenAI key, shuffled.
pub async fn list_any_video_providers() -> Vec<VideoGenerationProviderSelection> {
    let providers = data_manager().load(DataType::Providers).await;
    list_any_video_providers_from(&providers, &mut rand::thread_rng())
}

pub(crate) fn pick_any_xai_provider_key_from(providers: &Value) -> Option<ProviderKey> {
    let pick = as_slice(providers).iter().find(|p| !is_disabled(p) && pid(p).contains("xai") && truthy(p.get("apiKey")))?;
    Some(ProviderKey { api_key: api_key(pick), base_url: extract_origin(&provider_url_or(pick, XAI_DEFAULT_URL)) })
}

/// `pickAnyXaiProviderKey()`: the first enabled xAI key (cached for
/// `XAI_PROVIDER_KEY_CACHE_MS`).
pub async fn pick_any_xai_provider_key() -> Option<ProviderKey> {
    let now = now_ms();
    if let Some((expires_at, value)) = XAI_PROVIDER_KEY_CACHE.lock().as_ref() {
        if now <= *expires_at {
            return value.clone();
        }
    }
    let providers = data_manager().load(DataType::Providers).await;
    let value = pick_any_xai_provider_key_from(&providers);
    *XAI_PROVIDER_KEY_CACHE.lock() = Some((now + *XAI_PROVIDER_KEY_CACHE_MS, value.clone()));
    value
}

#[cfg(test)]
mod tests;
