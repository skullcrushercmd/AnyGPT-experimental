//! Provider stats: the per-worker update buffers, the debounced flush through the
//! provider-stats request queues and `dataManager.updateWithLock('providers')`, and
//! `updateStatsInProviderList` (error counting, rate-limit learning, model removal,
//! auto-disable and re-enable).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::config::HandlerConfig;
use super::selection::{is_gemini_family_provider, is_gemini_retired_model_message};
use super::state::{is_zero_quota_error, smooth_positive_integer};
use super::MessageHandler;
use crate::modules::compute::update_provider_data;
use crate::modules::data_manager::DataType;
use crate::modules::error_classification::{
    extract_rate_limit_rps, extract_rate_limit_window, extract_retry_after_ms, is_invalid_provider_credential_error, is_model_access_error,
    is_provider_request_shape_error, is_rate_limit_or_quota_error, is_tool_unsupported_error,
};
use crate::modules::error_exclusion::is_excluded_error_value;
use crate::modules::error_logger::sanitize_provider_error_text;
use crate::modules::request_queue::{json_num, QueueOverloadedError, QueueWaitTimeoutError, RequestQueue, RequestQueueOptions, RequestQueueSnapshot};
use crate::modules::token_estimation::{js_len, js_slice_prefix};
use crate::modules::worker_pool::compute_provider_metrics_in_worker;
use crate::providers::interfaces::{Model, Provider};
use crate::support::js::{js_number, js_string, now_ms, truthy};

/// `PendingProviderStatsUpdate`
#[derive(Debug, Clone)]
pub(crate) struct PendingUpdate {
    pub provider_id: String,
    pub model_id: String,
    pub response_entry: Option<Value>,
    pub is_error: bool,
    pub attempt_error: Option<Value>,
}

/// The process-wide provider-stats queues (`providerStatsQueues`).
static PROVIDER_STATS_QUEUES: Lazy<Vec<RequestQueue>> = Lazy::new(|| {
    let cfg = super::default_config();
    (0..cfg.provider_stats_queue_workers)
        .map(|i| {
            RequestQueue::new(
                cfg.provider_stats_queue_concurrency,
                RequestQueueOptions {
                    label: Some(format!("provider-stats-worker-{}", i + 1)),
                    max_pending: Some(cfg.provider_stats_queue_max_pending),
                    ..Default::default()
                },
            )
        })
        .collect()
});

pub(crate) fn stats_queue_count() -> usize {
    PROVIDER_STATS_QUEUES.len().max(1)
}

fn stats_queue_by_index(index: usize) -> &'static RequestQueue {
    PROVIDER_STATS_QUEUES.get(index).unwrap_or(&PROVIDER_STATS_QUEUES[0])
}

/// `getProviderStatsQueueSnapshots()`
pub fn get_provider_stats_queue_snapshots() -> Vec<RequestQueueSnapshot> {
    PROVIDER_STATS_QUEUES
        .iter()
        .enumerate()
        .map(|(i, q)| {
            let mut s = q.snapshot();
            if s.label.is_empty() {
                s.label = format!("provider-stats-worker-{}", i + 1);
            }
            s
        })
        .collect()
}

/// `getProviderStatsQueueIndex(providerId, modelId)` (the JS 32-bit string hash).
pub(crate) fn get_provider_stats_queue_index(provider_id: &str, model_id: &str, queues: usize) -> usize {
    if queues <= 1 {
        return 0;
    }
    let key = format!("{provider_id}:{model_id}");
    let mut hash: i32 = 0;
    for unit in key.encode_utf16() {
        hash = hash.wrapping_shl(5).wrapping_sub(hash).wrapping_add(unit as i32);
    }
    ((hash as i64).unsigned_abs() as usize) % queues
}

/// Buffers and flush bookkeeping (`pendingProviderStatsUpdates`, `providerStatsFlushTimers`,
/// `providerStatsFlushes`).
pub(crate) struct StatsBuffer {
    pending: Mutex<HashMap<usize, VecDeque<PendingUpdate>>>,
    pub(crate) dropped: std::sync::atomic::AtomicU64,
    pub(crate) flush_errors: std::sync::atomic::AtomicU64,
    scheduled: Mutex<HashSet<usize>>,
    flush_locks: Vec<tokio::sync::Mutex<()>>,
}

impl StatsBuffer {
    pub(crate) fn new() -> StatsBuffer {
        StatsBuffer {
            pending: Mutex::new(HashMap::new()),
            dropped: std::sync::atomic::AtomicU64::new(0),
            flush_errors: std::sync::atomic::AtomicU64::new(0),
            scheduled: Mutex::new(HashSet::new()),
            flush_locks: (0..stats_queue_count()).map(|_| tokio::sync::Mutex::new(())).collect(),
        }
    }

    pub(crate) fn pending_count(&self) -> usize {
        self.pending.lock().values().map(|q| q.len()).sum()
    }
}

/// `summarizeProviderStateErrorMessage(error)` (redacted before it is persisted).
fn summarize_provider_state_error_message(error: &Value) -> Option<String> {
    let raw = match error.get("message") {
        Some(Value::String(m)) if !m.trim().is_empty() => m.clone(),
        _ => match error {
            Value::String(s) if !s.trim().is_empty() => s.clone(),
            _ => return None,
        },
    };
    let raw = sanitize_provider_error_text(&raw);
    if js_len(&raw) <= 4000 {
        Some(raw)
    } else {
        Some(format!("{}...", js_slice_prefix(&raw, 3997)))
    }
}

/// `error?.code ?? error?.errorDetails?.code`, trimmed, max 200 chars.
fn get_provider_state_error_code(error: &Value) -> Option<String> {
    let raw = match error.get("code") {
        Some(v) if !v.is_null() => v,
        _ => error.get("errorDetails").and_then(|d| d.get("code")).filter(|v| !v.is_null())?,
    };
    let code = js_string(raw).trim().to_string();
    if code.is_empty() {
        None
    } else {
        Some(js_slice_prefix(&code, 200).to_string())
    }
}

/// `Number(status ?? statusCode ?? response.status ?? errorDetails.statusCode ?? 0)`
fn get_provider_state_error_status(error: &Value) -> Option<f64> {
    let pick = [
        error.get("status"),
        error.get("statusCode"),
        error.get("response").and_then(|r| r.get("status")),
        error.get("errorDetails").and_then(|d| d.get("statusCode")),
    ]
    .into_iter()
    .flatten()
    .find(|v| !v.is_null());
    let n = pick.map(js_number).unwrap_or(0.0);
    if n.is_finite() && n > 0.0 {
        Some(n.floor())
    } else {
        None
    }
}

/// `String(error?.message || error || '')`
pub(crate) fn error_message_text(error: &Value) -> String {
    match error.get("message") {
        Some(m) if truthy(Some(m)) => js_string(m),
        _ if truthy(Some(error)) => js_string(error),
        _ => String::new(),
    }
}

/// Re-serialize with JS number formatting (whole floats as integers).
pub(crate) fn normalize_numbers(v: &mut Value) {
    match v {
        Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                if !n.is_i64() && !n.is_u64() {
                    *v = json_num(f);
                }
            }
        }
        Value::Array(a) => a.iter_mut().for_each(normalize_numbers),
        Value::Object(m) => m.values_mut().for_each(normalize_numbers),
        _ => {}
    }
}

/// `updated` with the key order of `original` (new keys appended), recursively for
/// objects, so a typed round-trip does not reshuffle the stored JSON.
pub(crate) fn merge_ordered(original: &Value, updated: Value) -> Value {
    match (original, updated) {
        (Value::Object(o), Value::Object(mut u)) => {
            let mut out = Map::new();
            for (k, ov) in o {
                if let Some(uv) = u.remove(k) {
                    out.insert(k.clone(), merge_ordered(ov, uv));
                }
            }
            for (k, v) in u {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        (_, u) => u,
    }
}

fn provider_to_value(original: &Value, p: &Provider) -> Value {
    match serde_json::to_value(p) {
        Ok(mut v) => {
            normalize_numbers(&mut v);
            merge_ordered(original, v)
        }
        Err(_) => original.clone(),
    }
}

fn model_extra_num(m: &Model, key: &str) -> Option<f64> {
    m.extra.get(key).and_then(Value::as_f64)
}

fn set_extra_num(m: &mut Model, key: &str, v: f64) {
    m.extra.insert(key.into(), json_num(v));
}

impl MessageHandler {
    /// `updateStatsInBackground(...)`
    pub(crate) fn update_stats_in_background(self: &Arc<Self>, provider_id: &str, model_id: &str, response_entry: Option<Value>, is_error: bool, attempt_error: Option<Value>) {
        if provider_id == crate::local_models::PROVIDER_ID && crate::local_models::link().is_some() {
            // The models on this machine aren't stored with the other providers.
            return;
        }
        let queues = stats_queue_count();
        let index = get_provider_stats_queue_index(provider_id, model_id, queues);
        let (pending, dropped) = {
            let mut all = self.stats.pending.lock();
            let q = all.entry(index).or_default();
            let mut dropped = false;
            if q.len() >= self.cfg.provider_stats_buffer_max_pending {
                q.pop_front();
                dropped = true;
            }
            q.push_back(PendingUpdate {
                provider_id: provider_id.to_string(),
                model_id: model_id.to_string(),
                response_entry,
                is_error,
                attempt_error,
            });
            (q.len(), dropped)
        };
        if dropped {
            self.stats.dropped.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            tracing::warn!(
                "[ProviderStats] Dropped oldest buffered stats update on worker {}/{queues} for {provider_id}/{model_id} because the buffer reached {} pending update(s).",
                index + 1,
                self.cfg.provider_stats_buffer_max_pending
            );
        }
        self.schedule_provider_stats_flush(index, pending >= self.cfg.provider_stats_batch_size);
    }

    /// `scheduleProviderStatsFlush(index, immediate)`
    pub(crate) fn schedule_provider_stats_flush(self: &Arc<Self>, index: usize, immediate: bool) {
        if !self.stats.scheduled.lock().insert(index) {
            return;
        }
        let delay = if immediate { 0 } else { self.cfg.provider_stats_flush_ms };
        let me = self.clone();
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            self.stats.scheduled.lock().remove(&index);
            return;
        };
        handle.spawn(async move {
            if delay > 0 {
                tokio::time::sleep(Duration::from_millis(delay)).await;
            }
            me.stats.scheduled.lock().remove(&index);
            me.flush_provider_stats_updates(index).await;
        });
    }

    /// `flushProviderStatsUpdates(index)`: one batch per call; reschedules itself while
    /// updates remain. Flushes of one worker index never overlap.
    pub(crate) async fn flush_provider_stats_updates(self: &Arc<Self>, index: usize) {
        let Some(lock) = self.stats.flush_locks.get(index) else { return };
        let _guard = lock.lock().await;
        let batch: Vec<PendingUpdate> = {
            let mut all = self.stats.pending.lock();
            let Some(q) = all.get_mut(&index) else { return };
            // Drain the whole backlog (bounded by the buffer size): one flush costs about
            // the same for 1 or 256 updates, and a 32-update cap let bursts overflow the
            // buffer and drop stats.
            let n = q.len().min(self.cfg.provider_stats_batch_size.max(self.cfg.provider_stats_buffer_max_pending));
            let batch: Vec<PendingUpdate> = q.drain(..n).collect();
            if q.is_empty() {
                all.remove(&index);
            }
            batch
        };
        if batch.is_empty() {
            return;
        }
        let queues = stats_queue_count();
        let queue = stats_queue_by_index(index);
        let batch = Arc::new(batch);
        let me = self.clone();
        let run_batch = batch.clone();
        let result = queue
            .run(|| async move {
                me.dm
                    .update_with_lock(
                        DataType::Providers,
                        |current| {
                            let me = me.clone();
                            let batch = run_batch.clone();
                            async move { me.apply_stats_batch(current, &batch).await }
                        },
                        3,
                    )
                    .await
                    .map(|_| ())
            })
            .await;
        let mut reschedule_immediate = true;
        if let Err(err) = result {
            let overloaded = err.downcast_ref::<QueueOverloadedError>().is_some() || err.downcast_ref::<QueueWaitTimeoutError>().is_some();
            if overloaded {
                {
                    let mut all = self.stats.pending.lock();
                    let q = all.entry(index).or_default();
                    for u in batch.iter().rev() {
                        q.push_front(u.clone());
                    }
                }
                reschedule_immediate = false;
                tracing::warn!(
                    "[ProviderStats] Delaying {} buffered stats update(s) on worker {}/{queues}: provider stats queue overloaded (pending={}, inFlight={}).",
                    batch.len(),
                    index + 1,
                    queue.pending(),
                    queue.in_flight()
                );
            } else {
                self.stats.flush_errors.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                tracing::error!("[ProviderStats] Error flushing buffered stats updates on worker {}/{queues}. Error: {err:#}", index + 1);
            }
        }
        let remaining = self.stats.pending.lock().get(&index).map(|q| q.len()).unwrap_or(0);
        if remaining > 0 {
            self.schedule_provider_stats_flush(index, reschedule_immediate);
        }
    }

    /// Flush every buffered stats update now (for shutdown and tests).
    pub async fn flush_all_provider_stats(self: &Arc<Self>) {
        for _ in 0..1024 {
            let indices: Vec<usize> = self.stats.pending.lock().iter().filter(|(_, q)| !q.is_empty()).map(|(i, _)| *i).collect();
            for i in &indices {
                self.flush_provider_stats_updates(*i).await;
            }
            // Wait for flushes started elsewhere (timers) that already took their batch.
            for lock in &self.stats.flush_locks {
                drop(lock.lock().await);
            }
            if indices.is_empty() && self.stats.pending_count() == 0 {
                return;
            }
        }
    }

    /// The updater run inside `updateWithLock`: apply the batch, then recompute the
    /// metrics of each touched provider.
    async fn apply_stats_batch(self: &Arc<Self>, current: Value, batch: &[PendingUpdate]) -> anyhow::Result<Value> {
        let Value::Array(mut providers) = current else {
            anyhow::bail!("providers data is not an array");
        };
        // Updates grouped per provider (first-touch order, update order kept): each
        // provider entry is parsed and written back once per flush.
        let mut order: Vec<&str> = Vec::new();
        for u in batch {
            if !order.contains(&u.provider_id.as_str()) {
                order.push(&u.provider_id);
            }
        }
        for provider_id in order {
            let Some(idx) = providers.iter().position(|p| p.get("id").and_then(Value::as_str) == Some(provider_id)) else { continue };
            let mut pd = match Provider::deserialize(&providers[idx]) {
                Ok(p) => p,
                Err(err) => {
                    tracing::warn!("[ProviderStats] Skipping stats update for {provider_id}: provider entry is malformed ({err}).");
                    continue;
                }
            };
            for u in batch.iter().filter(|u| u.provider_id == provider_id) {
                self.update_stats_in_provider(&mut pd, &mut providers, idx, u);
            }
            let cap = self.cfg.max_response_samples_per_model;
            for m in pd.models.values_mut() {
                if m.response_times.len() > cap {
                    let excess = m.response_times.len() - cap;
                    m.response_times.drain(..excess);
                }
            }
            match compute_provider_metrics_in_worker(pd, self.cfg.alpha, 0.7, 0.3).await {
                Ok(pd) => {
                    let v = provider_to_value(&providers[idx], &pd);
                    providers[idx] = v;
                }
                Err(err) => tracing::warn!("[ProviderStats] Metrics recompute failed for {provider_id}: {err:#}"),
            }
        }
        Ok(Value::Array(providers))
    }

    /// `updateStatsInProviderList(providers, providerId, modelId, responseEntry, isError,
    /// attemptError, skipMetrics = true)` for one update.
    /// `pd` is the parsed entry at `providers[idx]`; the caller writes it back. Other
    /// entries are read (auto-disable guard) and edited (Gemini siblings) in place.
    pub(crate) fn update_stats_in_provider(&self, pd: &mut Provider, providers: &mut [Value], idx: usize, u: &PendingUpdate) {
        let cfg: &HandlerConfig = &self.cfg;
        let provider_id = u.provider_id.as_str();
        let model_id = u.model_id.as_str();
        if !pd.models.contains_key(model_id) {
            let speed = self.throughput.get(model_id).copied().unwrap_or(cfg.default_generation_speed);
            let mut extra = Map::new();
            extra.insert("rate_limit_rps".into(), Value::Null);
            extra.insert("rate_limit_requests".into(), Value::Null);
            extra.insert("rate_limit_window_ms".into(), Value::Null);
            extra.insert("disabled".into(), Value::Bool(false));
            pd.models.insert(
                model_id.to_string(),
                Model {
                    id: model_id.to_string(),
                    token_generation_speed: speed,
                    response_times: Vec::new(),
                    errors: 0.0,
                    consecutive_errors: 0.0,
                    avg_response_time: None,
                    avg_provider_latency: None,
                    avg_token_speed: Some(speed),
                    extra,
                },
            );
        }
        let error = u.attempt_error.clone().unwrap_or(Value::Null);
        let threshold = cfg.consecutive_error_threshold;
        {
            let Some(model) = pd.models.get_mut(model_id) else { return };
            if !model.extra.contains_key("disabled") {
                model.extra.insert("disabled".into(), Value::Bool(false));
            }
        }

        if u.is_error {
            let error_message = summarize_provider_state_error_message(&error);
            match &error_message {
                Some(m) => {
                    pd.extra.insert("lastError".into(), json!(m));
                }
                None => {
                    pd.extra.shift_remove("lastError");
                }
            }
            match get_provider_state_error_code(&error) {
                Some(c) => {
                    pd.extra.insert("lastErrorCode".into(), json!(c));
                }
                None => {
                    pd.extra.shift_remove("lastErrorCode");
                }
            }
            match get_provider_state_error_status(&error) {
                Some(s) => {
                    pd.extra.insert("lastStatus".into(), json_num(s));
                }
                None => {
                    pd.extra.shift_remove("lastStatus");
                }
            }
            pd.extra.insert("lastErrorAt".into(), json!(now_ms()));

            let rate_limited = is_rate_limit_or_quota_error(&error);
            if rate_limited {
                let message = error_message_text(&error);
                let rps = extract_rate_limit_rps(&message);
                let window = extract_rate_limit_window(&message);
                let retry_after = extract_retry_after_ms(&message).map(|r| r as f64);
                let estimated = match (window, retry_after) {
                    (None, Some(r)) if r > 0.0 => self.state.estimate_rate_limit_requests_from_burst(provider_id, model_id, r),
                    _ => None,
                };
                let Some(model) = pd.models.get_mut(model_id) else { return };
                if let Some(w) = window {
                    let r = smooth_positive_integer(model_extra_num(model, "rate_limit_requests"), w.requests);
                    set_extra_num(model, "rate_limit_requests", r);
                    let wm = smooth_positive_integer(model_extra_num(model, "rate_limit_window_ms"), w.window_ms);
                    set_extra_num(model, "rate_limit_window_ms", wm);
                } else if let (Some(r), Some(est)) = (retry_after, estimated) {
                    let req = smooth_positive_integer(model_extra_num(model, "rate_limit_requests"), est);
                    set_extra_num(model, "rate_limit_requests", req);
                    let wm = smooth_positive_integer(model_extra_num(model, "rate_limit_window_ms"), r);
                    set_extra_num(model, "rate_limit_window_ms", wm);
                }
                if let Some(rps) = rps {
                    set_extra_num(model, "rate_limit_rps", rps);
                } else if let Some(w) = window.filter(|w| w.window_ms > 0.0) {
                    set_extra_num(model, "rate_limit_rps", w.requests / (w.window_ms / 1000.0).max(0.001));
                } else if let Some(r) = retry_after.filter(|r| *r > 0.0) {
                    set_extra_num(model, "rate_limit_rps", 1.0 / (r / 1000.0));
                } else if !model.extra.contains_key("rate_limit_rps") {
                    model.extra.insert("rate_limit_rps".into(), Value::Null);
                }
            }

            if is_model_access_error(&error) {
                tracing::warn!(
                    "Removing model {model_id} from provider {provider_id} due to permanent access restriction (Error: {}).",
                    error_message.clone().filter(|m| !m.is_empty()).unwrap_or_else(|| "unknown".into())
                );
                pd.models.shift_remove(model_id);
                let remove_gemini_siblings = is_gemini_family_provider(provider_id) && is_gemini_retired_model_message(&error_message_text(&error));
                let source_url = pd.provider_url.clone();
                if remove_gemini_siblings {
                    let mut removed = 0usize;
                    for (i, sibling) in providers.iter_mut().enumerate() {
                        if i == idx {
                            continue;
                        }
                        let Some(obj) = sibling.as_object_mut() else { continue };
                        let sid = obj.get("id").and_then(Value::as_str).unwrap_or("").to_string();
                        if sid.is_empty() || sid == provider_id || !is_gemini_family_provider(&sid) {
                            continue;
                        }
                        let surl = obj.get("provider_url").map(|v| if truthy(Some(v)) { js_string(v) } else { String::new() }).unwrap_or_default();
                        if !source_url.is_empty() && surl != source_url {
                            continue;
                        }
                        if let Some(Value::Object(models)) = obj.get_mut("models") {
                            if models.shift_remove(model_id).is_some() {
                                removed += 1;
                            }
                        }
                    }
                    if removed > 0 {
                        tracing::warn!("Removing model {model_id} from {removed} sibling Gemini provider(s) after upstream retired-model response.");
                    }
                }
                return;
            }

            let reason_or = |fallback: &str| -> Value { json!(error_message.clone().filter(|m| !m.is_empty()).unwrap_or_else(|| fallback.to_string())) };
            if cfg.auto_disable_providers && is_zero_quota_error(&error_message_text(&error).to_lowercase()) {
                if !pd.disabled {
                    tracing::warn!("Disabling provider {provider_id} due to zero quota.");
                }
                pd.disabled = true;
                pd.extra.insert("disabled_reason".into(), reason_or("zero quota"));
                let Some(model) = pd.models.get_mut(model_id) else { return };
                model.extra.insert("disabled".into(), Value::Bool(true));
                model.consecutive_errors = threshold;
                model.extra.insert("disabled_at".into(), json!(now_ms()));
                let count = js_number_or0(model.extra.get("disable_count")) + 1.0;
                set_extra_num(model, "disable_count", count);
            } else if rate_limited {
                // Cooldowns and distributed throttling handle transient capacity failures.
            } else if is_excluded_error_value(&error) || is_tool_unsupported_error(&error) || is_provider_request_shape_error(&error) {
                // Not counted.
            } else if cfg.auto_disable_providers && is_invalid_provider_credential_error(&error) {
                if !pd.disabled {
                    tracing::warn!("Disabling provider {provider_id} due to invalid provider credentials.");
                }
                pd.disabled = true;
                pd.extra.insert("disabled_reason".into(), reason_or("invalid provider credentials"));
                let Some(model) = pd.models.get_mut(model_id) else { return };
                model.consecutive_errors = threshold;
                model.extra.insert("disabled_at".into(), json!(now_ms()));
                let count = js_number_or0(model.extra.get("disable_count")) + 1.0;
                set_extra_num(model, "disable_count", count);
            } else {
                let became_disabled_models;
                {
                    let Some(model) = pd.models.get_mut(model_id) else { return };
                    model.consecutive_errors += 1.0;
                    if model.consecutive_errors >= threshold {
                        if !truthy(model.extra.get("disabled")) {
                            tracing::warn!(
                                "Disabling model {model_id} in provider {provider_id} after {} consecutive errors.",
                                crate::support::js::js_number_to_string(model.consecutive_errors)
                            );
                            model.extra.insert("disabled_at".into(), json!(now_ms()));
                            let count = js_number_or0(model.extra.get("disable_count")) + 1.0;
                            set_extra_num(model, "disable_count", count);
                        }
                        model.extra.insert("disabled".into(), Value::Bool(true));
                        became_disabled_models = true;
                    } else {
                        became_disabled_models = false;
                    }
                }
                if became_disabled_models && cfg.auto_disable_providers {
                    let disabled_models = pd.models.values().filter(|m| truthy(m.extra.get("disabled"))).count() as f64;
                    if disabled_models >= cfg.disable_provider_after_models && !pd.disabled {
                        if self.should_prevent_provider_auto_disable(providers, provider_id, model_id) {
                            tracing::warn!(
                                "Skipping provider auto-disable for {provider_id} after {disabled_models} disabled models because it would leave fewer than {} active provider(s) for model {model_id}.",
                                cfg.provider_auto_disable_min_active
                            );
                        } else {
                            tracing::warn!("Disabling provider {provider_id} after {disabled_models} models were disabled due to consecutive errors.");
                            pd.disabled = true;
                            pd.extra.insert("disabled_reason".into(), reason_or("consecutive provider model failures"));
                        }
                    }
                }
            }
        } else {
            for key in ["lastError", "lastErrorCode", "lastStatus", "lastErrorAt", "disabled_reason"] {
                pd.extra.shift_remove(key);
            }
            {
                let Some(model) = pd.models.get_mut(model_id) else { return };
                model.consecutive_errors = 0.0;
                if truthy(model.extra.get("disabled")) {
                    tracing::info!("Re-enabling model {model_id} in provider {provider_id} after successful request.");
                    model.extra.insert("disabled".into(), Value::Bool(false));
                    model.extra.shift_remove("disabled_at");
                    model.extra.insert("disable_count".into(), json!(0));
                }
            }
            if pd.disabled {
                let remaining = pd.models.values().filter(|m| truthy(m.extra.get("disabled"))).count();
                if remaining == 0 {
                    tracing::info!("Re-enabling provider {provider_id} — all models are healthy after success on {model_id}.");
                } else {
                    tracing::info!("Re-enabling provider {provider_id} after success on {model_id}; {remaining} model(s) remain disabled.");
                }
                pd.disabled = false;
            }
        }

        update_provider_data(pd, model_id, u.response_entry.clone(), u.is_error);
    }
}

/// `Number(x || 0)`
fn js_number_or0(v: Option<&Value>) -> f64 {
    if truthy(v) {
        v.map(js_number).unwrap_or(0.0)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_index_matches_js_hash() {
        // JS: hash of "openai-1:gpt-4o" over 4 queues.
        let mut h: i32 = 0;
        for c in "a:b".encode_utf16() {
            h = h.wrapping_shl(5).wrapping_sub(h).wrapping_add(c as i32);
        }
        assert_eq!(h, 95_113); // JS: ((97*31)+58)*31+98
        assert_eq!(get_provider_stats_queue_index("a", "b", 4), 95_113 % 4);
        // Overflowing key, checked against node: hash -1587620939, abs % 7 == 2.
        assert_eq!(get_provider_stats_queue_index("openai-provider-very-long-name-123", "gpt-4o-mini-2024-07-18", 7), 2);
        assert_eq!(get_provider_stats_queue_index("a", "b", 1), 0);
    }

    #[test]
    fn error_field_helpers() {
        let e = json!({"message": "x sk-abcdefghijklmnopqrst y", "code": 429, "status": "503"});
        assert_eq!(summarize_provider_state_error_message(&e).unwrap(), "x [redacted-api-key] y");
        assert_eq!(get_provider_state_error_code(&e).unwrap(), "429");
        assert_eq!(get_provider_state_error_status(&e), Some(503.0));
        assert_eq!(get_provider_state_error_code(&json!({"errorDetails": {"code": "E"}})).unwrap(), "E");
        assert_eq!(get_provider_state_error_status(&json!({})), None);
        let long = "a".repeat(5000);
        assert_eq!(js_len(&summarize_provider_state_error_message(&json!(long)).unwrap()), 4000);
    }

    #[test]
    fn ordered_merge_and_numbers() {
        let original = json!({"b": 1, "a": {"y": 1, "x": 2}});
        let mut updated = json!({"a": {"x": 3.0, "y": 1, "z": 4}, "b": 2.5, "c": true});
        normalize_numbers(&mut updated);
        let merged = merge_ordered(&original, updated);
        assert_eq!(merged.to_string(), r#"{"b":2.5,"a":{"y":1,"x":3,"z":4},"c":true}"#);
    }
}
