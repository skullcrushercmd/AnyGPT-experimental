//! Port of `apps/api/providers/handler.ts`.
//!
//! The request engine: picks provider candidates for a model (tier score bounds,
//! capabilities, disabled/cooled-down models, failure signals, fallback breadth),
//! runs the attempt loop with failover, cooldowns, local rate-limit windows and the
//! Redis distributed scheduler (token bucket Lua / lease), streams (normalized or raw
//! SSE passthrough), estimates and reconciles token usage, and feeds provider stats
//! through buffered, queued `updateWithLock` flushes that also auto-disable and
//! re-enable models and providers.
//!
//! Layout: `config` (env settings), `state` (cooldowns, rate windows, negative cache,
//! Redis scheduler), `selection` (candidate pool), `stats` (buffers, flush, auto
//! disable), `engine` (`handle_messages` / `handle_streaming_messages`).
//!
//! Public API (route ports call these):
//! - [`initialize_handler_data`] / [`initialize_handler_data_with`] — `initializeHandlerData()`.
//! - [`message_handler`] — the `messageHandler` export (None before init).
//! - [`handle_messages`] / [`handle_streaming_messages`] — the two methods via the
//!   global handler (error "Service temporarily unavailable." before init), and the
//!   same as methods on [`MessageHandler`].
//! - [`get_provider_stats_queue_snapshots`] — `getProviderStatsQueueSnapshots()`.
//! - Types: [`HandleOptions`], [`HandlerResult`], [`StreamEvent`], [`StreamChunk`],
//!   [`StreamFinal`], [`HandlerStream`], [`ProviderKind`].
//!
//! Concurrency: providers data is read through a parsed, shared snapshot
//! (`Arc<Vec<Arc<Provider>>>`) that is rebuilt only when the data manager hands out a
//! new value; candidates are views with override flags instead of clones. All shared
//! maps use short `parking_lot` critical sections that never span an `.await`.
//!
//! Fixes:
//! - Provider clients are built from the provider's current `apiKey`/`provider_url`
//!   (the TS cached the key and URL seen at startup, so rotated keys were ignored until
//!   restart). Clients are cached per provider/kind/url/key-hash so a client's learned
//!   state is reused.
//! - A provider client that cannot be constructed (e.g. missing API key) fails that
//!   attempt and the loop moves on; in the TS the constructor threw out of the whole
//!   request.
//! - `provider_urls[modelId]` applies to streaming as well (the TS ignored it there).
//! - A non-streaming result with no text, tool calls or reasoning is recorded as a
//!   failed attempt in the stats (the TS recorded it as a success, resetting the error
//!   streak of a provider that only returns empty bodies).
//! - Non-streaming attempts honour `REQUEST_DEADLINE_MS` (bounded by the time left)
//!   instead of only checking it between attempts.
//! - A cooldown wait sleeps at least `min(cooldown, 50ms)`; with early wake-up the TS
//!   could wake after 0-1ms over and over and spin through the candidate list (and
//!   Redis) until the cooldown really expired.
//! - Streaming: once visible output was sent to the caller, a mid-stream failure ends
//!   the stream with the error instead of failing over (the TS appended a second
//!   provider's full answer to the first one's partial output).
//! - The simulated stream for non-streaming providers makes one non-streaming attempt
//!   on the selected provider (stats, cooldowns and overrides included). The TS ran a
//!   whole nested `handleMessages` (new provider selection, message overrides dropped,
//!   stats charged to the wrong provider, and up to N x N attempts).
//! - Simulated chunks split on characters (the TS split UTF-16 units and could cut a
//!   surrogate pair).
//! - Response samples store a short hash of the caller's API key (`apiKeyHash`)
//!   instead of the raw key, which the TS persisted into providers data.
//! - Provider error text is redacted (`sanitize_provider_error_text`) before it is
//!   persisted as `lastError`, logged, or used in the final error message.
//! - Per-model response samples are capped at 1000 (newest kept) when stats are
//!   flushed; the TS let them grow without bound when Redis was the store.
//! - `PROVIDER_COOLDOWN_MS`, `PROVIDER_DISTRIBUTED_LEASE_MS`, `MODEL_CAPS_REFRESH_MS`
//!   that parse to NaN fall back to their defaults (NaN disabled every comparison).
//! - [`MessageHandler::flush_all_provider_stats`] lets shutdown write buffered stats.
//! - A stats flush drains the whole buffered backlog (bounded by
//!   `PROVIDER_STATS_BUFFER_MAX_PENDING`) and parses/writes each touched provider once;
//!   with 32 updates per flush and a full provider parse per update, sustained load
//!   overflowed the buffer and dropped stats (measured: ~40% dropped at 100 parallel).
//! - Dropping a [`HandlerStream`] aborts its task at once (queue slot and upstream
//!   connection released even while waiting on the provider); the TS generator kept
//!   running until its next `yield`.
//! - The in-process API-key cooldown map is keyed by a SHA-256 prefix instead of the
//!   PBKDF2 `hashToken` (one PBKDF2 run per candidate per request on a cold cache);
//!   Redis keys still use `hashToken`, so they match the TS fleet.
//! - The providers snapshot counts response samples instead of copying them and keeps
//!   the selection score computed from the windowed samples (same score as the TS).
//! - Failure handling is shared by both paths; an attempt that hits the Gemini
//!   rate-limit budget still records its stats and auth cooldowns.

mod config;
mod engine;
mod selection;
mod state;
mod stats;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use once_cell::sync::{Lazy, OnceCell};
use parking_lot::{Mutex, RwLock};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

pub use config::HandlerConfig;
pub use engine::{HandleOptions, HandlerResult, HandlerStream, StreamChunk, StreamEvent, StreamFinal};
pub use stats::get_provider_stats_queue_snapshots;

use crate::modules::compute::calculate_provider_score;
use crate::modules::data_manager::{data_manager, DataManager, DataType};
use crate::modules::db::{self, Redis};
use crate::providers::deepseek::DeepseekAI;
use crate::providers::gemini::GeminiAI;
use crate::providers::imagen::ImagenAI;
use crate::providers::interfaces::{AiProvider, IMessage, Provider};
use crate::providers::openai::OpenAI;
use crate::providers::openrouter::{OpenRouterAI, OpenRouterOptions};
use crate::support::js::{js_number, now_ms, truthy};

static DEFAULT_CONFIG: Lazy<Arc<HandlerConfig>> = Lazy::new(|| Arc::new(HandlerConfig::from_env()));

pub(crate) fn default_config() -> Arc<HandlerConfig> {
    DEFAULT_CONFIG.clone()
}

/// `PROVIDER_AUTH_FAILURE_FAST_SKIP_MS` for module-level helpers.
pub(crate) fn config_auth_fast_skip_ms() -> f64 {
    DEFAULT_CONFIG.provider_auth_failure_fast_skip_ms
}

/// The client class a provider id maps to (`ProviderConfig.class`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProviderKind {
    OpenAi,
    OpenRouter,
    Deepseek,
    Gemini,
    Imagen,
}

impl ProviderKind {
    /// The class `initializeHandlerData` / `ensureProviderConfig` picks for an id
    /// (`imagen` ids get the Gemini class; Imagen is chosen per model at call time).
    pub fn for_provider_id(provider_id: &str) -> ProviderKind {
        if provider_id.contains("openai") {
            ProviderKind::OpenAi
        } else if provider_id.contains("openrouter") {
            ProviderKind::OpenRouter
        } else if provider_id.contains("deepseek") {
            ProviderKind::Deepseek
        } else if provider_id.contains("imagen") || provider_id.contains("gemini") || provider_id == "google" {
            ProviderKind::Gemini
        } else {
            ProviderKind::OpenAi
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            ProviderKind::OpenAi => "OpenAI",
            ProviderKind::OpenRouter => "OpenRouterAI",
            ProviderKind::Deepseek => "DeepseekAI",
            ProviderKind::Gemini => "GeminiAI",
            ProviderKind::Imagen => "ImagenAI",
        }
    }
}

/// Parsed providers data shared by all requests until the data changes.
struct ProvidersSnapshot {
    source: Arc<Value>,
    parsed_at: i64,
    providers: Arc<Vec<Arc<Provider>>>,
}

const SNAPSHOT_MAX_AGE_MS: i64 = 60_000;
const CLIENT_CACHE_MAX: usize = 4096;

struct CapsState {
    map: Arc<HashMap<String, Vec<String>>>,
    last_updated: i64,
    /// `local_models::generation()` at that time.
    local: u64,
}

/// `class MessageHandler`
pub struct MessageHandler {
    pub(crate) cfg: Arc<HandlerConfig>,
    pub(crate) dm: DataManager,
    pub(crate) state: state::HandlerState,
    pub(crate) stats: stats::StatsBuffer,
    /// `initialModelThroughputMap`
    pub(crate) throughput: HashMap<String, f64>,
    caps: RwLock<CapsState>,
    caps_refresh: tokio::sync::Mutex<()>,
    /// `providerConfigs` (the class per provider id).
    kinds: Mutex<HashMap<String, ProviderKind>>,
    clients: Mutex<HashMap<String, Arc<dyn AiProvider>>>,
    snapshot: Mutex<Option<ProvidersSnapshot>>,
}

/// Options of [`MessageHandler::new`].
pub struct HandlerInit {
    pub cfg: Arc<HandlerConfig>,
    pub dm: DataManager,
    pub redis: Option<Arc<Redis>>,
    /// The models file (`{ object, data: [...] }`) at startup.
    pub models: Value,
    /// Provider ids known at startup (their classes are registered up front).
    pub provider_ids: Vec<String>,
}

fn models_maps(models_file: &Value) -> (HashMap<String, f64>, HashMap<String, Vec<String>>) {
    let mut throughput = HashMap::new();
    let mut caps = HashMap::new();
    if let Some(data) = models_file.get("data").and_then(Value::as_array) {
        for model in data {
            let Some(id) = model.get("id").and_then(Value::as_str) else { continue };
            if let Some(t) = model.get("throughput").filter(|v| !v.is_null()) {
                let n = js_number(t);
                if !n.is_nan() && !id.is_empty() {
                    throughput.insert(id.to_string(), n);
                }
            }
            caps.insert(id.to_string(), capability_list(model.get("capabilities")));
        }
    }
    (throughput, caps)
}

fn capability_list(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::Array(a)) => a.iter().filter_map(|c| c.as_str().map(str::to_string)).collect(),
        _ => Vec::new(),
    }
}

impl MessageHandler {
    /// `new MessageHandler(throughputMap, capabilitiesMap)` plus its dependencies.
    pub fn new(init: HandlerInit) -> Arc<MessageHandler> {
        let (throughput, caps) = models_maps(&init.models);
        let kinds = init.provider_ids.iter().map(|id| (id.clone(), ProviderKind::for_provider_id(id))).collect();
        let handler = Arc::new(MessageHandler {
            state: state::HandlerState::new(init.cfg.clone(), init.redis),
            stats: stats::StatsBuffer::new(),
            cfg: init.cfg,
            dm: init.dm,
            throughput,
            caps: RwLock::new(CapsState { map: Arc::new(caps), last_updated: 0, local: 0 }),
            caps_refresh: tokio::sync::Mutex::new(()),
            kinds: Mutex::new(kinds),
            clients: Mutex::new(HashMap::new()),
            snapshot: Mutex::new(None),
        });
        Self::spawn_eviction(&handler);
        handler
    }

    fn spawn_eviction(handler: &Arc<MessageHandler>) {
        let Ok(rt) = tokio::runtime::Handle::try_current() else { return };
        let weak = Arc::downgrade(handler);
        rt.spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_millis(state::COOLDOWN_EVICTION_INTERVAL_MS));
            interval.tick().await;
            loop {
                interval.tick().await;
                let Some(h) = weak.upgrade() else { return };
                h.state.evict_expired();
            }
        });
    }

    pub fn config(&self) -> &HandlerConfig {
        &self.cfg
    }

    /// Number of stats updates waiting in the buffers.
    pub fn pending_provider_stats_updates(&self) -> usize {
        self.stats.pending_count()
    }

    /// Stats updates dropped because a buffer was full, and failed flushes, since start.
    pub fn provider_stats_counters(&self) -> (u64, u64) {
        use std::sync::atomic::Ordering;
        (self.stats.dropped.load(Ordering::Relaxed), self.stats.flush_errors.load(Ordering::Relaxed))
    }

    /// Capabilities map snapshot (`modelCapabilitiesMap`).
    pub(crate) fn capabilities(&self) -> Arc<HashMap<String, Vec<String>>> {
        self.caps.read().map.clone()
    }

    /// `refreshModelCapabilities()`
    pub(crate) async fn refresh_model_capabilities(&self) {
        let local = crate::local_models::generation();
        let fresh = |s: &CapsState| !s.map.is_empty() && s.local == local && ((now_ms() - s.last_updated) as f64) < self.cfg.model_caps_refresh_ms;
        if fresh(&self.caps.read()) {
            return;
        }
        let _guard = self.caps_refresh.lock().await;
        if fresh(&self.caps.read()) {
            return;
        }
        let now = now_ms();
        let models = self.dm.load(DataType::Models).await;
        let mut next = HashMap::new();
        if let Some(data) = models.get("data").and_then(Value::as_array) {
            for model in data {
                if let Some(id) = model.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    next.insert(id.to_string(), capability_list(model.get("capabilities")));
                }
            }
        }
        *self.caps.write() = CapsState { map: Arc::new(next), last_updated: now, local };
    }

    /// The parsed providers data (rebuilt when the stored data changed).
    pub(crate) async fn providers_snapshot(&self) -> Arc<Vec<Arc<Provider>>> {
        let source = self.dm.load(DataType::Providers).await;
        let now = now_ms();
        let mut guard = self.snapshot.lock();
        if let Some(s) = guard.as_ref() {
            if Arc::ptr_eq(&s.source, &source) && now - s.parsed_at < SNAPSHOT_MAX_AGE_MS {
                return s.providers.clone();
            }
        }
        let cutoff = now as f64 - self.cfg.time_window_hours * 60.0 * 60.0 * 1000.0;
        let mut parsed: Vec<Provider> = Vec::new();
        if let Some(items) = source.as_array() {
            for item in items {
                match self.snapshot_provider(item, cutoff) {
                    Ok(Some(p)) => parsed.push(p),
                    Ok(None) => {}
                    Err(err) => tracing::warn!(
                        "[ProviderSnapshot] Ignoring malformed provider entry {}: {err}",
                        item.get("id").and_then(serde_json::Value::as_str).unwrap_or("<no id>")
                    ),
                }
            }
        }
        let providers: Arc<Vec<Arc<Provider>>> = Arc::new(parsed.into_iter().map(Arc::new).collect());
        *guard = Some(ProvidersSnapshot { source, parsed_at: now, providers: providers.clone() });
        providers
    }

    /// One provider of the snapshot: everything but the response samples is copied; the
    /// samples inside the time window (`applyTimeWindow`) are only counted, and the
    /// selection score computed from them is stored in `provider_score`.
    fn snapshot_provider(&self, item: &Value, cutoff: f64) -> Result<Option<Provider>, serde_json::Error> {
        let Some(obj) = item.as_object() else { return Ok(None) };
        let mut shallow = serde_json::Map::new();
        let mut counts: Vec<(String, usize)> = Vec::new();
        for (k, v) in obj {
            if let (true, Value::Object(models)) = (k == "models", v) {
                let mut out = serde_json::Map::new();
                for (mk, mv) in models {
                    let Value::Object(fields) = mv else {
                        out.insert(mk.clone(), mv.clone());
                        continue;
                    };
                    let mut m = serde_json::Map::new();
                    for (fk, fv) in fields {
                        if fk == "response_times" {
                            let n = fv
                                .as_array()
                                .map(|a| {
                                    a.iter()
                                        .filter(|r| r.get("timestamp").and_then(Value::as_f64).is_some_and(|t| !t.is_nan() && t >= cutoff))
                                        .count()
                                })
                                .unwrap_or(0);
                            counts.push((mk.clone(), n));
                            m.insert(fk.clone(), Value::Array(Vec::new()));
                        } else {
                            m.insert(fk.clone(), fv.clone());
                        }
                    }
                    out.insert(mk.clone(), Value::Object(m));
                }
                shallow.insert(k.clone(), Value::Object(out));
            } else {
                shallow.insert(k.clone(), v.clone());
            }
        }
        let mut p = Provider::deserialize(&Value::Object(shallow))?;
        if p.id.is_empty() {
            return Ok(None);
        }
        for (mk, n) in &counts {
            if let Some(m) = p.models.get_mut(mk) {
                m.response_times = vec![Value::Null; *n];
            }
        }
        let score = calculate_provider_score(&p, self.cfg.provider_selection_latency_weight, self.cfg.provider_selection_error_weight);
        if score.is_finite() {
            p.provider_score = Some(score);
        }
        for m in p.models.values_mut() {
            m.response_times = Vec::new();
        }
        Ok(Some(p))
    }

    /// `ensureProviderConfig(providerId, providerData)`: the class for a provider id.
    pub(crate) fn ensure_provider_kind(&self, provider_id: &str) -> ProviderKind {
        let mut kinds = self.kinds.lock();
        if let Some(k) = kinds.get(provider_id) {
            return *k;
        }
        let kind = ProviderKind::for_provider_id(provider_id);
        kinds.insert(provider_id.to_string(), kind);
        tracing::warn!("Provider config missing for {provider_id}; created on demand.");
        kind
    }

    /// Build (or reuse) the client for one attempt.
    pub(crate) fn provider_client(&self, provider: &Provider, model_id: &str) -> anyhow::Result<(ProviderKind, Arc<dyn AiProvider>)> {
        let mut kind = self.ensure_provider_kind(&provider.id);
        if selection::should_use_imagen_provider(&provider.id, model_id) {
            kind = ProviderKind::Imagen;
        }
        let key = provider.api_key.as_deref().unwrap_or("");
        let per_model_url = provider.extra.get("provider_urls").and_then(|u| u.get(model_id)).filter(|v| truthy(Some(v))).and_then(Value::as_str);
        let url = match kind {
            ProviderKind::OpenAi | ProviderKind::OpenRouter | ProviderKind::Deepseek => per_model_url.unwrap_or(provider.provider_url.as_str()),
            _ => "",
        };
        let key_hash = hex::encode(&Sha256::digest(key.as_bytes())[..12]);
        let model_part = if kind == ProviderKind::Imagen { model_id } else { "" };
        let cache_key = format!("{}|{}|{url}|{model_part}|{key_hash}", kind.as_str(), provider.id);
        if let Some(c) = self.clients.lock().get(&cache_key) {
            return Ok((kind, c.clone()));
        }
        let client: Arc<dyn AiProvider> = match kind {
            ProviderKind::OpenAi => Arc::new(OpenAI::try_new(key, Some(url))?),
            ProviderKind::OpenRouter => Arc::new(OpenRouterAI::new(key, Some(url), OpenRouterOptions { referer: None, title: None })?),
            ProviderKind::Deepseek => Arc::new(DeepseekAI::new(key, Some(url))),
            ProviderKind::Gemini => Arc::new(GeminiAI::new(key)?),
            ProviderKind::Imagen => Arc::new(ImagenAI::new(key, Some(model_id))?),
        };
        let mut clients = self.clients.lock();
        if clients.len() >= CLIENT_CACHE_MAX {
            clients.clear();
        }
        clients.insert(cache_key, client.clone());
        Ok((kind, client))
    }
}

// ---------------------------------------------------------------------------
// Global instance (`let messageHandler`, `initializeHandlerData`)
// ---------------------------------------------------------------------------

static MESSAGE_HANDLER: OnceCell<Arc<MessageHandler>> = OnceCell::new();
static INIT_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// The `messageHandler` export: None until [`initialize_handler_data`] finished.
pub fn message_handler() -> Option<Arc<MessageHandler>> {
    MESSAGE_HANDLER.get().cloned()
}

/// Options of [`initialize_handler_data_with`].
pub struct InitOptions {
    pub dm: DataManager,
    pub redis: Option<Arc<Redis>>,
    /// Directory holding `providers.schema.json` / `models.schema.json` (default: cwd).
    pub schema_dir: Option<PathBuf>,
    /// Run `refreshProviderCountsInModelsFile()` after init (default true).
    pub refresh_models_file: bool,
}

impl Default for InitOptions {
    fn default() -> Self {
        InitOptions { dm: data_manager().clone(), redis: db::redis(), schema_dir: None, refresh_models_file: true }
    }
}

/// Compiled `providers.schema.json` / `models.schema.json` (`validateProviders` /
/// `validateModels`). The TS compiled them at import and never called them; they are
/// exposed here for callers that want to validate data.
pub struct DataSchemas {
    providers: jsonschema::JSONSchema,
    models: jsonschema::JSONSchema,
}

impl DataSchemas {
    /// Load and compile both schemas from `dir` (the process cwd in the TS).
    pub fn load(dir: Option<&std::path::Path>) -> anyhow::Result<DataSchemas> {
        let base = match dir {
            Some(d) => d.to_path_buf(),
            None => std::env::current_dir()?,
        };
        let read = |name: &str| -> anyhow::Result<Value> {
            let path = base.join(name);
            let raw = std::fs::read_to_string(&path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
            serde_json::from_str(&raw).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))
        };
        let providers_schema = read("providers.schema.json")?;
        let models_schema = read("models.schema.json")?;
        let compile = |s: &Value| jsonschema::JSONSchema::compile(s).map_err(|e| anyhow::anyhow!("Failed to compile schema: {e}"));
        Ok(DataSchemas { providers: compile(&providers_schema)?, models: compile(&models_schema)? })
    }

    fn errors(schema: &jsonschema::JSONSchema, data: &Value) -> Vec<String> {
        match schema.validate(data) {
            Ok(()) => Vec::new(),
            Err(errors) => errors.map(|e| format!("{}: {e}", e.instance_path)).collect(),
        }
    }

    /// `validateProviders(data)`: the validation errors (empty when valid).
    pub fn validate_providers(&self, data: &Value) -> Vec<String> {
        Self::errors(&self.providers, data)
    }

    /// `validateModels(data)`: the validation errors (empty when valid).
    pub fn validate_models(&self, data: &Value) -> Vec<String> {
        Self::errors(&self.models, data)
    }
}

static SCHEMAS: OnceCell<DataSchemas> = OnceCell::new();

/// The schemas compiled during [`initialize_handler_data`].
pub fn data_schemas() -> Option<&'static DataSchemas> {
    SCHEMAS.get()
}

/// `initializeHandlerData()` with the process-wide data manager and Redis.
pub async fn initialize_handler_data() -> anyhow::Result<()> {
    initialize_handler_data_with(InitOptions::default()).await
}

/// `initializeHandlerData()` with explicit dependencies. Fails when the schemas
/// cannot be read or compiled (the TS threw at import).
pub async fn initialize_handler_data_with(options: InitOptions) -> anyhow::Result<()> {
    let _guard = INIT_LOCK.lock().await;
    if MESSAGE_HANDLER.get().is_some() {
        tracing::info!("Handler data already initialized. Skipping.");
        return Ok(());
    }
    tracing::info!("Initializing handler data (first run)...");
    if SCHEMAS.get().is_none() {
        match DataSchemas::load(options.schema_dir.as_deref()) {
            Ok(s) => {
                let _ = SCHEMAS.set(s);
            }
            Err(err) => {
                tracing::error!("Failed to load/parse schemas: {err:#}");
                return Err(err.context("Failed to load/parse schemas"));
            }
        }
    }
    let models = options.dm.load(DataType::Models).await;
    let providers = options.dm.load(DataType::Providers).await;
    tracing::info!("Initializing provider class configurations...");
    let mut provider_ids = Vec::new();
    for p in providers.as_array().map(Vec::as_slice).unwrap_or(&[]) {
        let Some(id) = p.get("id").and_then(Value::as_str) else { continue };
        if !truthy(p.get("apiKey")) {
            tracing::warn!(
                "API key missing for provider config: {id}. This provider may not function correctly if an API key is required and not defined in providers.json."
            );
        }
        provider_ids.push(id.to_string());
    }
    tracing::info!("Core handler components initialized.");
    let handler = MessageHandler::new(HandlerInit { cfg: default_config(), dm: options.dm.clone(), redis: options.redis, models: (*models).clone(), provider_ids });
    let _ = MESSAGE_HANDLER.set(handler);
    if options.refresh_models_file {
        crate::modules::model_updater::refresh_provider_counts_in_models_file(Default::default()).await;
    }
    tracing::info!("Handler data initialization complete.");
    Ok(())
}

/// `messageHandler.handleMessages(...)` through the global handler.
pub async fn handle_messages(messages: &[IMessage], model_id: &str, api_key: &str, options: HandleOptions) -> anyhow::Result<HandlerResult> {
    match message_handler() {
        Some(h) => h.handle_messages(messages, model_id, api_key, options).await,
        None => anyhow::bail!("Service temporarily unavailable."),
    }
}

/// `messageHandler.handleStreamingMessages(...)` through the global handler.
pub fn handle_streaming_messages(messages: Vec<IMessage>, model_id: &str, api_key: &str, options: HandleOptions) -> HandlerStream {
    match message_handler() {
        Some(h) => h.handle_streaming_messages(messages, model_id, api_key, options),
        None => Box::pin(futures::stream::once(async { Err(anyhow::anyhow!("Service temporarily unavailable.")) })),
    }
}
