//! Candidate provider selection: model id resolution, capability detection, the
//! candidate pool (`prepareCandidateProviders`), health/credit failure signals,
//! fallback breadth, and the Gemini skip heuristics.
//!
//! Candidates are views over the shared, parsed providers snapshot
//! (`Arc<Provider>`): where the TS cloned a provider as `{ ...p, disabled: false }`
//! (or re-enabled its model), a [`Candidate`] carries override flags instead, so a
//! request never copies provider data.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use once_cell::sync::Lazy;
use rand::Rng;
use regex::Regex;
use serde_json::{json, Value};

use super::MessageHandler;
use crate::modules::compute::calculate_provider_score;
use crate::modules::error_classification::{
    is_insufficient_credits_error, is_rate_limit_or_quota_error, is_transient_provider_gateway_error,
};
use crate::modules::tier_manager::TierData;
use crate::modules::url_guards::{contains_open_ai_api_key_help_link, text_mentions_hostname};
use crate::providers::interfaces::{IMessage, Model, Provider};
use crate::support::js::{js_number, js_string, now_ms, truthy};

/// A provider as seen by one request.
#[derive(Clone)]
pub(crate) struct Candidate {
    pub p: Arc<Provider>,
    /// `{ ...p, disabled: false }`
    pub force_provider_enabled: bool,
    /// `models[modelId].disabled = false` (re-enabled clone or auto-recovered model).
    pub force_model_enabled: bool,
}

impl Candidate {
    pub(crate) fn raw(p: &Arc<Provider>) -> Candidate {
        Candidate { p: p.clone(), force_provider_enabled: false, force_model_enabled: false }
    }
    pub(crate) fn id(&self) -> &str {
        &self.p.id
    }
    pub(crate) fn provider_disabled(&self) -> bool {
        !self.force_provider_enabled && self.p.disabled
    }
    pub(crate) fn model(&self, model_id: &str) -> Option<&Model> {
        self.p.models.get(model_id)
    }
    pub(crate) fn model_disabled(&self, model_id: &str) -> bool {
        !self.force_model_enabled && self.model(model_id).is_some_and(|m| truthy(m.extra.get("disabled")))
    }
    pub(crate) fn pfield(&self, key: &str) -> Option<&Value> {
        self.p.extra.get(key)
    }
    pub(crate) fn mfield<'a>(&'a self, model_id: &str, key: &str) -> Option<&'a Value> {
        self.model(model_id).and_then(|m| m.extra.get(key))
    }
    pub(crate) fn api_key(&self) -> &str {
        self.p.api_key.as_deref().unwrap_or("")
    }
}

/// `String(a || b || ... || '')`
fn first_truthy_string(values: &[Option<&Value>]) -> String {
    values.iter().find(|v| truthy(**v)).and_then(|v| v.map(js_string)).unwrap_or_default()
}

/// `Number(a || b || ... || 0)`
fn first_truthy_number(values: &[Option<&Value>]) -> f64 {
    values.iter().find(|v| truthy(**v)).and_then(|v| v.map(js_number)).unwrap_or(0.0)
}

/// JS `Math.max(...)` (NaN wins).
fn js_max(values: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for v in values {
        if v.is_nan() {
            return f64::NAN;
        }
        m = m.max(*v);
    }
    m
}

/// `[...].map(v => String(v || '').trim()).filter(Boolean).join(' ')`
fn join_messages(values: &[Option<&Value>]) -> String {
    values
        .iter()
        .map(|v| if truthy(*v) { v.map(js_string).unwrap_or_default().trim().to_string() } else { String::new() })
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// The failure fields of a provider + model, shared by both signal checks.
struct FailureView {
    code: String,
    status: f64,
    newest_failure_at: f64,
    disabled: bool,
}

fn failure_view(c: &Candidate, model_id: Option<&str>) -> FailureView {
    let m = |k: &str| model_id.and_then(|id| c.mfield(id, k));
    let code = first_truthy_string(&[c.pfield("lastErrorCode"), c.pfield("last_error_code"), m("lastErrorCode"), m("last_error_code")]);
    let status = first_truthy_number(&[c.pfield("lastStatus"), c.pfield("last_status"), m("lastStatus"), m("last_status")]);
    let newest_failure_at = js_max(&[
        0.0,
        first_truthy_number(&[c.pfield("lastErrorAt"), c.pfield("last_error_at")]),
        first_truthy_number(&[m("lastErrorAt"), m("last_error_at")]),
        first_truthy_number(&[m("disabled_at")]),
    ]);
    let disabled = c.provider_disabled() || model_id.is_some_and(|id| c.model_disabled(id));
    FailureView { code, status, newest_failure_at, disabled }
}

fn error_like(message: String, code: String, status: f64) -> Value {
    json!({ "message": message, "code": code, "status": crate::modules::request_queue::json_num(status) })
}

static MOCK_ID_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(^|[-_])(mock|test|sandbox|fake)([-_]|$)").expect("regex"));

/// The `MODEL_REROUTES` table.
const MODEL_REROUTES: &[(&str, &str)] = &[
    ("gemini-2.0-flash", "gemini-2.5-flash"),
    ("gemini-2.0-flash-001", "gemini-2.5-flash"),
    ("google/gemini-2.0-flash", "gemini-2.5-flash"),
    ("google/gemini-2.0-flash-001", "gemini-2.5-flash"),
];

/// `normalizeModelId(modelId)`: lowercased, `google/` prefix stripped.
pub(crate) fn normalize_model_id(model_id: &str) -> String {
    let lower = model_id.to_lowercase();
    lower.strip_prefix("google/").map(str::to_string).unwrap_or(lower)
}

/// `isGeminiFamilyProvider(providerId)`
pub(crate) fn is_gemini_family_provider(provider_id: &str) -> bool {
    provider_id.contains("gemini") || provider_id == "google" || provider_id.contains("imagen")
}

/// `isGeminiRetiredModelError(error)` on `String(error?.message || error || '')`.
pub(crate) fn is_gemini_retired_model_message(message: &str) -> bool {
    let m = message.to_lowercase();
    m.contains("no longer available to new users") || m.contains("update your code to use a newer model")
}

/// `isGeminiModelId(modelId)`
pub(crate) fn is_gemini_model_id(model_id: &str) -> bool {
    normalize_model_id(model_id).starts_with("gemini-")
}

/// `shouldUseImagenProvider(providerId, modelId)`
pub(crate) fn should_use_imagen_provider(provider_id: &str, model_id: &str) -> bool {
    is_gemini_family_provider(provider_id) && normalize_model_id(model_id).starts_with("imagen-")
}

/// `getProviderFamilyId(providerId)`: the part before the first `-`.
pub(crate) fn get_provider_family_id(provider_id: &str) -> String {
    let normalized = provider_id.to_lowercase();
    match normalized.find('-') {
        Some(i) if i > 0 => normalized[..i].to_string(),
        _ => normalized,
    }
}

/// `applyModelReroute(modelId)`
pub(crate) fn apply_model_reroute(model_id: &str) -> String {
    match MODEL_REROUTES.iter().find(|(from, _)| *from == model_id) {
        Some((_, to)) => {
            tracing::info!("[ModelReroute] Redirecting {model_id} → {to}");
            to.to_string()
        }
        None => model_id.to_string(),
    }
}

/// `providerSupportsLiveAutonomousTraffic(provider)`
pub(crate) fn provider_supports_live_autonomous_traffic(p: &Provider) -> bool {
    let normalized = p.id.trim().to_lowercase();
    if normalized.is_empty() {
        return false;
    }
    let explicit_live = p.extra.get("live") == Some(&Value::Bool(true));
    let explicit_autonomous = p.extra.get("autonomous") == Some(&Value::Bool(true)) || p.extra.get("autonomous_enabled") == Some(&Value::Bool(true));
    if explicit_live || explicit_autonomous {
        return true;
    }
    !MOCK_ID_RE.is_match(&normalized)
}

/// `filterLiveAutonomousProviders(providers)`
pub(crate) fn filter_live_autonomous_providers(providers: Vec<Candidate>) -> Vec<Candidate> {
    if providers.iter().any(|c| provider_supports_live_autonomous_traffic(&c.p)) {
        providers.into_iter().filter(|c| provider_supports_live_autonomous_traffic(&c.p)).collect()
    } else {
        providers
    }
}

/// `detectRequiredCapabilities(messages, modelId)`
pub(crate) fn detect_required_capabilities(messages: &[IMessage], model_id: &str) -> Vec<String> {
    let mut required: Vec<String> = Vec::new();
    let mut add = |cap: &str| {
        if !required.iter().any(|c| c == cap) {
            required.push(cap.to_string());
        }
    };
    for message in messages {
        if let Value::Array(parts) = &message.content {
            for part in parts {
                let Value::Object(part) = part else { continue };
                let ty = part.get("type").and_then(Value::as_str).unwrap_or("");
                if ty == "image_url" || ty == "input_image" {
                    add("image_input");
                }
                if ty == "input_audio" {
                    add("audio_input");
                }
                if ty == "text" {
                    if let Some(Value::String(text)) = part.get("text") {
                        if text.to_lowercase().contains("[image_output]") {
                            add("image_output");
                        }
                    }
                }
            }
        }
        let modalities: Vec<String> = message.modalities.as_ref().map(|m| m.iter().map(|s| s.to_lowercase()).collect()).unwrap_or_default();
        if modalities.iter().any(|m| m == "image") {
            add("image_output");
        }
        if modalities.iter().any(|m| m == "audio") {
            add("audio_output");
        }
        if truthy(message.audio.as_ref()) {
            add("audio_output");
        }
        if message.tools.as_ref().is_some_and(|t| !t.is_empty()) || message.tool_choice.is_some() {
            add("tool_calling");
        }
    }
    let lower = model_id.to_lowercase();
    if lower.contains("imagen") || lower.contains("image") || lower.contains("vision") {
        add("image_output");
    }
    required
}

/// `collectRemoteMediaUrls(value).length > 0`
fn contains_remote_media_url(value: &Value) -> bool {
    match value {
        Value::String(s) => {
            let lower: String = s.chars().take(8).collect::<String>().to_ascii_lowercase();
            lower.starts_with("http://") || lower.starts_with("https://")
        }
        Value::Array(a) => a.iter().any(contains_remote_media_url),
        Value::Object(m) => m.values().any(contains_remote_media_url),
        _ => false,
    }
}

/// `hasCooldownManagedProviderFailureSignal(provider)`
fn has_cooldown_managed_provider_failure_signal(p: &Provider) -> bool {
    let f = |k: &str| p.extra.get(k);
    let last_error = first_truthy_string(&[f("lastError"), f("last_error"), f("error")]);
    let disabled_reason = first_truthy_string(&[f("disabled_reason"), f("disabledReason")]);
    let code = [f("lastErrorCode"), f("last_error_code")].into_iter().find(|v| truthy(*v)).flatten().cloned().unwrap_or(Value::Null);
    let status = first_truthy_number(&[f("lastStatus"), f("last_status")]);
    is_rate_limit_or_quota_error(&json!({
        "message": format!("{last_error} {disabled_reason}").trim(),
        "code": code,
        "status": crate::modules::request_queue::json_num(status),
    }))
}

/// `shouldSkipGeminiProviderForMessage(provider, message)`. `messages` is the request
/// messages (JSON view) or None (the TS `null`); it is only read when needed.
pub(crate) fn should_skip_gemini_provider_for_message(p: &Provider, messages: Option<&dyn Fn() -> bool>) -> bool {
    let provider_id = p.id.to_lowercase();
    let provider_type = first_truthy_string(&[p.extra.get("provider"), p.extra.get("type")]).to_lowercase();
    let is_gemini = provider_id.contains("gemini") || provider_id == "google" || provider_type.contains("gemini") || provider_type.contains("google");
    if !is_gemini {
        return false;
    }
    if has_cooldown_managed_provider_failure_signal(p) {
        return false;
    }
    let f = |k: &str| p.extra.get(k);
    let last_error = first_truthy_string(&[f("lastError"), f("last_error"), f("error")]).to_lowercase();
    let last_error_code = first_truthy_string(&[f("lastErrorCode"), f("last_error_code")]).to_lowercase();
    let disabled_reason = first_truthy_string(&[f("disabled_reason"), f("disabledReason")]).to_lowercase();
    let last_status = first_truthy_number(&[f("lastStatus"), f("last_status")]);
    let last_error_at = first_truthy_number(&[f("lastErrorAt"), f("last_error_at")]);
    if last_error_at > 0.0 && now_ms() as f64 - last_error_at > crate::providers::handler::config_auth_fast_skip_ms() {
        return false;
    }
    let combined = format!("{last_error} {last_error_code} {disabled_reason}");
    let remote_media_terms = combined.contains("cannot fetch content from the provided url")
        || combined.contains("unsupported_remote_media_url")
        || combined.contains("gemini_unsupported_remote_media_url");
    if remote_media_terms && messages.is_some_and(|has_remote| has_remote()) {
        return true;
    }
    const AUTH_TERMS: &[&str] = &[
        "generative language api has not been used in project",
        "generative language api is disabled",
        "your project has been denied access",
        "project has been denied access",
        "service_disabled",
        "accessnotconfigured",
        "gemini_project_auth_failure",
        "api key not valid",
        "api key not found",
        "api key expired",
        "please renew the api key",
        "api_key_invalid",
        "invalid api key",
        "invalid_argument",
    ];
    if AUTH_TERMS.iter().any(|t| combined.contains(t))
        || text_mentions_hostname(Some(&combined), &["generativelanguage.googleapis.com"])
        || last_status == 401.0
        || last_status == 403.0
    {
        return true;
    }
    if combined.contains("empty streaming response") || combined.contains("returned an empty streaming response") {
        return true;
    }
    if combined.contains("invalid_response_structure") || combined.contains("invalid response structure") || combined.contains("gemini:invalid_response_structure") {
        return true;
    }
    if combined.contains("invalid api key")
        || combined.contains("incorrect api key provided")
        || combined.contains("invalid_api_key")
        || contains_open_ai_api_key_help_link(Some(&combined))
    {
        return true;
    }
    false
}

/// `isGeminiCandidateProvider(provider)`
pub(crate) fn is_gemini_candidate_provider(p: &Provider) -> bool {
    let id = p.id.to_lowercase();
    let ty = first_truthy_string(&[p.extra.get("provider"), p.extra.get("type")]).to_lowercase();
    id.contains("gemini") || id == "google" || ty.contains("gemini") || ty.contains("google")
}

/// Lazily evaluated "do the messages contain a remote media URL".
pub(crate) struct RemoteMediaProbe<'a> {
    messages: &'a [IMessage],
    cached: std::cell::OnceCell<bool>,
}

impl<'a> RemoteMediaProbe<'a> {
    pub(crate) fn new(messages: &'a [IMessage]) -> Self {
        RemoteMediaProbe { messages, cached: std::cell::OnceCell::new() }
    }
    pub(crate) fn get(&self) -> bool {
        *self.cached.get_or_init(|| self.messages.iter().any(|m| serde_json::to_value(m).map(|v| contains_remote_media_url(&v)).unwrap_or(false)))
    }
}

/// Request-scoped selection context: the providers snapshot and the models that the
/// auto-recovery pass re-enabled.
pub(crate) struct SelectionCtx {
    pub all: Arc<Vec<Arc<Provider>>>,
    pub model_id: String,
    pub recovered: HashSet<String>,
}

impl SelectionCtx {
    /// A raw view of a snapshot provider (auto-recovered models stay enabled, as the
    /// TS mutated the shared objects).
    pub(crate) fn view(&self, p: &Arc<Provider>) -> Candidate {
        Candidate { p: p.clone(), force_provider_enabled: false, force_model_enabled: self.recovered.contains(&p.id) }
    }
}

/// `{ ...p, disabled: false }` keeping the current model override.
fn reenable_provider(c: &Candidate) -> Candidate {
    Candidate { force_provider_enabled: true, ..c.clone() }
}

fn reenable_model(c: &Candidate) -> Candidate {
    Candidate { force_model_enabled: true, ..c.clone() }
}

fn cmp_desc(a: Option<f64>, b: Option<f64>) -> std::cmp::Ordering {
    let x = b.unwrap_or(f64::NEG_INFINITY) - a.unwrap_or(f64::NEG_INFINITY);
    x.partial_cmp(&0.0).unwrap_or(std::cmp::Ordering::Equal)
}

impl MessageHandler {
    /// `getEffectiveProviderScore(provider)`. Snapshot providers carry the score computed
    /// from their windowed samples in `provider_score` (their samples are not copied).
    pub(crate) fn get_effective_provider_score(&self, p: &Provider) -> Option<f64> {
        if let Some(s) = p.provider_score.filter(|s| s.is_finite()) {
            if p.models.values().all(|m| m.response_times.is_empty()) {
                return Some(s);
            }
        }
        let computed = calculate_provider_score(p, self.cfg.provider_selection_latency_weight, self.cfg.provider_selection_error_weight);
        if computed.is_finite() {
            Some(computed)
        } else {
            p.provider_score
        }
    }

    /// `hasRecentInsufficientCreditsFailureSignal(provider, modelId)`
    pub(crate) fn has_recent_insufficient_credits_failure_signal(&self, c: &Candidate, model_id: Option<&str>) -> bool {
        let m = |k: &str| model_id.and_then(|id| c.mfield(id, k));
        let message = join_messages(&[
            c.pfield("lastError"),
            c.pfield("last_error"),
            c.pfield("error"),
            c.pfield("disabled_reason"),
            c.pfield("disabledReason"),
            m("lastError"),
            m("last_error"),
            m("disabled_reason"),
        ]);
        let v = failure_view(c, model_id);
        // Nothing recorded: every classifier answers false (fast path, see tests).
        if message.is_empty() && v.code.is_empty() && v.status == 0.0 {
            return false;
        }
        if !is_insufficient_credits_error(&error_like(message, v.code, v.status)) {
            return false;
        }
        if v.newest_failure_at > 0.0 {
            return now_ms() as f64 - v.newest_failure_at <= self.cfg.provider_auth_failure_fast_skip_ms;
        }
        v.disabled
    }

    /// `getRecentRateLimitOrTimeoutSignalStrength(provider, modelId)`
    pub(crate) fn get_recent_rate_limit_or_timeout_signal_strength(&self, c: &Candidate, model_id: Option<&str>) -> Option<&'static str> {
        let now = now_ms();
        if self.state.provider_fast_skip_until(c.id()) > now {
            return Some("transient");
        }
        if self.state.provider_cooldown_until(c.id()) > now {
            return Some("cooldown");
        }
        let m = |k: &str| model_id.and_then(|id| c.mfield(id, k));
        let message = join_messages(&[
            c.pfield("lastError"),
            c.pfield("last_error"),
            c.pfield("error"),
            c.pfield("disabled_reason"),
            c.pfield("disabledReason"),
            m("lastError"),
            m("last_error"),
            m("disabled_reason"),
            m("disabledReason"),
        ]);
        let v = failure_view(c, model_id);
        if message.is_empty() && v.code.is_empty() && v.status == 0.0 {
            return None;
        }
        let err = error_like(message, v.code, v.status);
        if !(is_transient_provider_gateway_error(&err) || is_rate_limit_or_quota_error(&err)) {
            return None;
        }
        if v.newest_failure_at.is_nan() || v.newest_failure_at <= 0.0 {
            return if v.disabled { Some("transient") } else { None };
        }
        let age = now as f64 - v.newest_failure_at;
        if age <= self.cfg.provider_live_autonomous_cooldown_skip_ms {
            return Some("cooldown");
        }
        if age <= self.cfg.provider_live_autonomous_transient_skip_ms {
            return Some("transient");
        }
        None
    }

    pub(crate) fn has_recent_rate_limit_or_timeout_failure_signal(&self, c: &Candidate, model_id: Option<&str>) -> bool {
        self.get_recent_rate_limit_or_timeout_signal_strength(c, model_id).is_some()
    }

    /// `preferStableToolCallingProviders(providers, modelId, required)`
    pub(crate) fn prefer_stable_tool_calling_providers(&self, providers: Vec<Candidate>, model_id: &str, required: &[String]) -> Vec<Candidate> {
        let unstable = |c: &Candidate| {
            self.has_recent_rate_limit_or_timeout_failure_signal(c, Some(model_id)) || self.has_recent_insufficient_credits_failure_signal(c, Some(model_id))
        };
        let flags: Vec<bool> = providers.iter().map(unstable).collect();
        let should_prefer = required.iter().any(|c| c == "tool_calling") || flags.iter().any(|f| *f);
        if !should_prefer {
            return providers;
        }
        let stable: Vec<Candidate> = providers.iter().zip(&flags).filter(|(_, f)| !**f).map(|(c, _)| c.clone()).collect();
        if stable.is_empty() {
            return providers;
        }
        let target = self.cfg.provider_min_active_model_candidates.max(self.cfg.provider_quota_reenable_candidate_limit);
        if stable.len() >= providers.len() || stable.len() >= target {
            return stable;
        }
        let stable_ids: HashSet<&str> = stable.iter().map(|c| c.id()).collect();
        let fallback: Vec<Candidate> =
            providers.iter().filter(|c| !stable_ids.contains(c.id())).take(target.saturating_sub(stable.len())).cloned().collect();
        if !fallback.is_empty() {
            tracing::warn!(
                "[ProviderStability] Preserving fallback breadth for {model_id}: {} stable + {} fallback provider(s).",
                stable.len(),
                fallback.len()
            );
        }
        let mut out = stable;
        out.extend(fallback);
        out
    }

    /// `preserveProviderBreadth(preferred, fallbackPool, modelId, reason)`
    fn preserve_provider_breadth(&self, preferred: Vec<Candidate>, pool: &[Candidate], model_id: &str, reason: &str) -> Vec<Candidate> {
        let target = self.cfg.provider_min_active_model_candidates.max(self.cfg.provider_health_filter_breadth_target);
        if preferred.is_empty() || preferred.len() >= pool.len() || preferred.len() >= target {
            return preferred;
        }
        let ids: HashSet<&str> = preferred.iter().map(|c| c.id()).collect();
        let fallback: Vec<Candidate> = pool.iter().filter(|c| !ids.contains(c.id())).take(target.saturating_sub(preferred.len())).cloned().collect();
        if !fallback.is_empty() {
            tracing::warn!(
                "[ProviderBreadth] Preserving {model_id} breadth after {reason}: {} preferred + {} fallback provider(s).",
                preferred.len(),
                fallback.len()
            );
        }
        let mut out = preferred;
        out.extend(fallback);
        out
    }

    /// `shouldPreventProviderAutoDisable(providers, providerId, modelId)` over the raw
    /// providers list being updated.
    pub(crate) fn should_prevent_provider_auto_disable(&self, providers: &[Value], provider_id: &str, model_id: &str) -> bool {
        let min_active = self.cfg.provider_auto_disable_min_active;
        if min_active <= 0.0 {
            return false;
        }
        let mut remaining = 0f64;
        for p in providers {
            let Some(obj) = p.as_object() else { continue };
            if obj.get("id").and_then(Value::as_str) == Some(provider_id) || truthy(obj.get("disabled")) {
                continue;
            }
            let Some(model) = obj.get("models").and_then(|m| m.get(model_id)) else { continue };
            if !truthy(Some(model)) || truthy(model.get("disabled")) {
                continue;
            }
            remaining += 1.0;
            if remaining >= min_active {
                return false;
            }
        }
        true
    }

    /// `providerSkipsRequiredCaps(provider, modelId, required)`
    fn provider_skips_required_caps(&self, c: &Candidate, model_id: &str, required: &[String]) -> bool {
        if required.is_empty() {
            return false;
        }
        let Some(Value::Object(skips)) = c.mfield(model_id, "capability_skips") else { return false };
        required.iter().any(|cap| truthy(skips.get(cap)))
    }

    /// The shared loop of `appendRecentFailureFallbackProviders` /
    /// `appendQuotaRecoveryFallbackProviders`: fresh same-URL or same-family siblings.
    fn append_sibling_fallbacks(
        &self,
        ctx: &SelectionCtx,
        candidates: &mut Vec<Candidate>,
        selected: &Candidate,
        required: &[String],
        tried: &HashSet<String>,
        limit: Option<usize>,
    ) -> usize {
        let model_id = ctx.model_id.as_str();
        let target_url = selected.p.provider_url.as_str();
        let target_family = get_provider_family_id(selected.id());
        let mut added = 0usize;
        for p in ctx.all.iter() {
            if !p.models.contains_key(model_id) || p.id == selected.p.id || tried.contains(&p.id) || candidates.iter().any(|c| c.p.id == p.id) {
                continue;
            }
            let view = ctx.view(p);
            if !provider_supports_live_autonomous_traffic(p)
                || self.provider_skips_required_caps(&view, model_id, required)
                || self.has_recent_insufficient_credits_failure_signal(&view, Some(model_id))
                || self.get_recent_rate_limit_or_timeout_signal_strength(&view, Some(model_id)).is_some()
            {
                continue;
            }
            let same_url = !target_url.is_empty() && p.provider_url == target_url;
            let same_family = get_provider_family_id(&p.id) == target_family;
            if !same_url && !same_family {
                continue;
            }
            candidates.push(view);
            added += 1;
            if limit.is_some_and(|l| added >= l) {
                break;
            }
        }
        added
    }

    /// `appendRecentFailureFallbackProviders(...)`
    pub(crate) fn append_recent_failure_fallback_providers(
        &self,
        ctx: &SelectionCtx,
        candidates: &mut Vec<Candidate>,
        selected: &Candidate,
        required: &[String],
        tried: &HashSet<String>,
        failure_signal: Option<&str>,
    ) -> usize {
        if failure_signal.is_none() {
            return 0;
        }
        self.append_sibling_fallbacks(ctx, candidates, selected, required, tried, None)
    }

    /// `appendCreditFallbackProviders` (= `appendQuotaRecoveryFallbackProviders`).
    pub(crate) fn append_credit_fallback_providers(
        &self,
        ctx: &SelectionCtx,
        candidates: &mut Vec<Candidate>,
        selected: &Candidate,
        required: &[String],
        tried: &HashSet<String>,
    ) -> usize {
        self.append_sibling_fallbacks(ctx, candidates, selected, required, tried, Some(self.cfg.provider_quota_reenable_candidate_limit))
    }

    /// `appendDisabledFallbackProviders(...)`: every remaining provider with the model,
    /// re-enabled, unless it shows a recent credit or rate-limit/timeout failure.
    pub(crate) fn append_disabled_fallback_providers(&self, ctx: &SelectionCtx, candidates: &mut Vec<Candidate>, required: &[String], tried: &HashSet<String>) -> usize {
        let model_id = ctx.model_id.as_str();
        let mut added = 0usize;
        for p in ctx.all.iter() {
            if !p.models.contains_key(model_id) || tried.contains(&p.id) || candidates.iter().any(|c| c.p.id == p.id) {
                continue;
            }
            if !provider_supports_live_autonomous_traffic(p) {
                continue;
            }
            let view = ctx.view(p);
            if self.has_recent_insufficient_credits_failure_signal(&view, Some(model_id))
                || self.get_recent_rate_limit_or_timeout_signal_strength(&view, Some(model_id)).is_some()
            {
                continue;
            }
            if self.provider_skips_required_caps(&view, model_id, required) {
                continue;
            }
            candidates.push(Candidate { p: p.clone(), force_provider_enabled: true, force_model_enabled: true });
            added += 1;
        }
        added
    }

    /// `temporarilyReenableDisabledModelCandidates(active, candidates, modelId, min)`
    fn temporarily_reenable_disabled_model_candidates(&self, active: &[Candidate], candidates: Vec<Candidate>, model_id: &str, minimum: usize) -> Vec<Candidate> {
        if candidates.len() >= minimum {
            return candidates;
        }
        let seen: HashSet<&str> = candidates.iter().map(|c| c.id()).collect();
        let mut reenabled: Vec<&Candidate> = active.iter().filter(|c| !seen.contains(c.id()) && c.model_disabled(model_id)).collect();
        reenabled.sort_by(|l, r| {
            let ld = js_number_or0(l.mfield(model_id, "disabled_at"));
            let rd = js_number_or0(r.mfield(model_id, "disabled_at"));
            if ld != rd {
                return (ld - rd).partial_cmp(&0.0).unwrap_or(std::cmp::Ordering::Equal);
            }
            cmp_desc(self.get_effective_provider_score(&l.p), self.get_effective_provider_score(&r.p))
        });
        let take = minimum - candidates.len();
        let reenabled: Vec<Candidate> = reenabled.into_iter().take(take).map(reenable_model).collect();
        if !reenabled.is_empty() {
            tracing::warn!(
                "Temporarily re-enabling {} cooled-down model candidate(s) for {model_id} to preserve fallback breadth (target={minimum}).",
                reenabled.len()
            );
        }
        let mut out = candidates;
        out.extend(reenabled);
        out
    }

    /// `prepareCandidateProviders(allProviders, modelId, tierLimits, userTierName)`
    pub(crate) fn prepare_candidate_providers(&self, ctx: &mut SelectionCtx, tier_limits: &TierData, user_tier_name: Option<&str>) -> anyhow::Result<Vec<Candidate>> {
        let model_id = ctx.model_id.clone();
        let model_id = model_id.as_str();
        if ctx.all.is_empty() {
            anyhow::bail!("No provider data available.");
        }
        let all = ctx.all.clone();
        let mut active: Vec<Candidate> = all.iter().filter(|p| !p.disabled).map(Candidate::raw).collect();
        if active.is_empty() {
            let reenableable: Vec<Candidate> = all
                .iter()
                .filter(|p| p.disabled && p.models.contains_key(model_id) && !should_skip_gemini_provider_for_message(p, None))
                .map(|p| reenable_provider(&Candidate::raw(p)))
                .collect();
            if reenableable.is_empty() {
                anyhow::bail!("All potentially compatible providers are currently disabled due to errors.");
            }
            tracing::warn!("All providers disabled; temporarily re-enabling {} provider(s) for model {model_id}.", reenableable.len());
            active = reenableable;
        }
        active = filter_live_autonomous_providers(active);

        // Auto-recover disabled models whose backoff elapsed.
        let now = now_ms() as f64;
        for c in active.iter_mut() {
            let Some(model) = c.model(model_id) else { continue };
            if !c.model_disabled(model_id) || !truthy(model.extra.get("disabled_at")) {
                continue;
            }
            let disable_count = match model.extra.get("disable_count") {
                Some(v) if truthy(Some(v)) => js_number(v),
                _ => 1.0,
            };
            let backoff = (self.cfg.provider_auto_recover_ms * 2f64.powf(disable_count - 1.0)).min(self.cfg.provider_auto_recover_max_ms);
            let disabled_at = model.extra.get("disabled_at").map(js_number).unwrap_or(f64::NAN);
            if now - disabled_at >= backoff {
                tracing::info!(
                    "Auto-recovering model {model_id} in provider {} after {}s backoff (disable_count={}).",
                    c.id(),
                    crate::support::js::js_round(backoff / 1000.0),
                    crate::support::js::js_number_to_string(disable_count)
                );
                c.force_model_enabled = true;
                ctx.recovered.insert(c.p.id.clone());
            }
        }

        let mut compatible: Vec<Candidate> = active.iter().filter(|c| c.model(model_id).is_some() && !c.model_disabled(model_id)).cloned().collect();
        compatible = filter_live_autonomous_providers(compatible);
        let credit_healthy: Vec<Candidate> =
            compatible.iter().filter(|c| !self.has_recent_insufficient_credits_failure_signal(c, Some(model_id))).cloned().collect();
        if !credit_healthy.is_empty() {
            compatible = self.preserve_provider_breadth(credit_healthy, &compatible, model_id, "credit-health filtering");
        }
        let transient_healthy: Vec<Candidate> =
            compatible.iter().filter(|c| !self.has_recent_rate_limit_or_timeout_failure_signal(c, Some(model_id))).cloned().collect();
        if !transient_healthy.is_empty() {
            compatible = self.preserve_provider_breadth(transient_healthy, &compatible, model_id, "transient-health filtering");
        }
        if compatible.is_empty() {
            let active_model_disabled: Vec<Candidate> = active.iter().filter(|c| c.model_disabled(model_id)).map(reenable_model).collect();
            if !active_model_disabled.is_empty() {
                tracing::warn!(
                    "No currently active providers support model {model_id}; temporarily re-enabling {} cooled-down model candidate(s).",
                    active_model_disabled.len()
                );
                compatible = active_model_disabled;
            } else {
                let reenableable: Vec<Candidate> = all
                    .iter()
                    .filter(|p| p.disabled && p.models.contains_key(model_id) && !should_skip_gemini_provider_for_message(p, None))
                    .map(|p| reenable_provider(&ctx.view(p)))
                    .collect();
                if !reenableable.is_empty() {
                    tracing::warn!("Re-enabling {} disabled provider(s) for model {model_id}.", reenableable.len());
                    compatible = reenableable.into_iter().filter(|c| c.model(model_id).is_some() && !c.model_disabled(model_id)).collect();
                } else if !all.iter().any(|p| p.models.contains_key(model_id)) {
                    anyhow::bail!("No provider (active or disabled) supports model {model_id}");
                } else {
                    anyhow::bail!("No currently active provider supports model {model_id}. All supporting providers may be temporarily disabled.");
                }
            }
        }

        compatible = self.temporarily_reenable_disabled_model_candidates(&active, compatible, model_id, self.cfg.provider_min_active_model_candidates);
        compatible = filter_live_autonomous_providers(compatible);
        compatible = self.prefer_stable_tool_calling_providers(compatible, model_id, &[]);

        let mut score_cache: HashMap<String, Option<f64>> = HashMap::new();
        let mut score = |c: &Candidate| -> Option<f64> {
            if let Some(s) = score_cache.get(c.id()) {
                return *s;
            }
            let s = self.get_effective_provider_score(&c.p);
            score_cache.insert(c.id().to_string(), s);
            s
        };
        let scores: Vec<Option<f64>> = compatible.iter().map(&mut score).collect();
        let bound_ok = |s: Option<f64>, key: &str, is_min: bool| -> bool {
            match tier_limits.get(key) {
                Some(Value::Null) => true,
                None => false,
                Some(limit) => {
                    let limit = js_number(limit);
                    match s {
                        None => false,
                        Some(s) => {
                            if is_min {
                                s >= limit
                            } else {
                                s <= limit
                            }
                        }
                    }
                }
            }
        };
        let eligible: Vec<(Candidate, Option<f64>)> = compatible
            .iter()
            .zip(&scores)
            .filter(|(_, s)| bound_ok(**s, "min_provider_score", true) && bound_ok(**s, "max_provider_score", false))
            .map(|(c, s)| (c.clone(), *s))
            .collect();
        let degraded = self.cfg.provider_selection_degraded_score;
        let healthy: Vec<(Candidate, Option<f64>)> = eligible.iter().filter(|(_, s)| s.is_none_or(|s| s >= degraded)).cloned().collect();
        let mut primary = if healthy.is_empty() { eligible } else { healthy };

        let mut rng = rand::thread_rng();
        let random_choice: f64 = rng.gen();
        let mut candidates: Vec<Candidate> = Vec::new();
        if !primary.is_empty() {
            match user_tier_name {
                Some("enterprise") => primary.sort_by(|a, b| cmp_desc(a.1, b.1)),
                Some("pro") => {
                    primary.sort_by(|a, b| cmp_desc(a.1, b.1));
                    if random_choice >= 0.8 && primary.len() > 1 {
                        let idx = (rng.gen::<f64>() * (primary.len() - 1) as f64).floor() as usize + 1;
                        let last = primary.len() - 1;
                        primary.swap(0, idx.min(last));
                    }
                }
                _ => {
                    primary.sort_by(|a, b| {
                        let x = a.1.unwrap_or(f64::INFINITY) - b.1.unwrap_or(f64::INFINITY);
                        x.partial_cmp(&0.0).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    if random_choice >= 0.7 && primary.len() > 1 {
                        let idx = (rng.gen::<f64>() * (primary.len() - 1) as f64).floor() as usize + 1;
                        let last = primary.len() - 1;
                        primary.swap(0, idx.min(last));
                    }
                }
            }
            candidates = primary.into_iter().map(|(c, _)| c).collect();
        }
        let chosen: HashSet<String> = candidates.iter().map(|c| c.p.id.clone()).collect();
        let mut fallback: Vec<(Candidate, Option<f64>)> =
            compatible.iter().zip(&scores).filter(|(c, _)| !chosen.contains(c.id())).map(|(c, s)| (c.clone(), *s)).collect();
        fallback.sort_by(|a, b| cmp_desc(a.1, b.1));
        candidates.extend(fallback.into_iter().map(|(c, _)| c));
        if candidates.is_empty() {
            anyhow::bail!("Could not determine any candidate providers for model {model_id}.");
        }
        Ok(candidates)
    }

    /// `filterProvidersByCapabilitySkips(providers, modelId, required)`
    pub(crate) fn filter_providers_by_capability_skips(&self, providers: Vec<Candidate>, model_id: &str, required: &[String]) -> Vec<Candidate> {
        if required.is_empty() {
            return providers;
        }
        let lower_list = |v: Option<&Value>| -> Vec<String> {
            match v {
                Some(Value::Array(a)) => a
                    .iter()
                    .map(|c| if truthy(Some(c)) { js_string(c).trim().to_lowercase() } else { String::new() })
                    .filter(|s| !s.is_empty())
                    .collect(),
                _ => Vec::new(),
            }
        };
        providers
            .into_iter()
            .filter(|c| {
                if c.model_disabled(model_id) || truthy(c.mfield(model_id, "removed")) || truthy(c.mfield(model_id, "unavailable")) {
                    return false;
                }
                let skips = c.mfield(model_id, "capability_skips").and_then(Value::as_object);
                let blocked = lower_list(c.mfield(model_id, "capability_blocked"));
                let available = lower_list(c.mfield(model_id, "capabilities"));
                for cap in required {
                    if skips.is_some_and(|s| truthy(s.get(cap))) {
                        return false;
                    }
                    let lower = cap.to_lowercase();
                    if blocked.contains(&lower) {
                        return false;
                    }
                    if !available.is_empty() && !available.contains(&lower) {
                        return false;
                    }
                }
                true
            })
            .collect()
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
    fn small_helpers() {
        assert_eq!(normalize_model_id("Google/Gemini-2.5-Flash"), "gemini-2.5-flash");
        assert!(is_gemini_family_provider("google"));
        assert!(is_gemini_family_provider("x-imagen"));
        assert!(should_use_imagen_provider("gemini-1", "imagen-4.0-generate-001"));
        assert!(!should_use_imagen_provider("openai-1", "imagen-4.0"));
        assert_eq!(get_provider_family_id("OpenAI-key-2"), "openai");
        assert_eq!(get_provider_family_id("-x"), "-x");
        assert_eq!(apply_model_reroute("gemini-2.0-flash"), "gemini-2.5-flash");
        assert_eq!(apply_model_reroute("gpt-4o"), "gpt-4o");
        let mk = |id: &str| Provider { id: id.into(), ..Default::default() };
        assert!(provider_supports_live_autonomous_traffic(&mk("openai-1")));
        assert!(!provider_supports_live_autonomous_traffic(&mk("openai-mock")));
        assert!(!provider_supports_live_autonomous_traffic(&mk("test_x")));
        assert!(provider_supports_live_autonomous_traffic(&mk("mockingbird")));
        let mut live = mk("openai-mock");
        live.extra.insert("live".into(), json!(true));
        assert!(provider_supports_live_autonomous_traffic(&live));
    }

    #[test]
    fn empty_failure_fields_classify_as_nothing() {
        let e = error_like(String::new(), String::new(), 0.0);
        assert!(!is_insufficient_credits_error(&e));
        assert!(!is_rate_limit_or_quota_error(&e));
        assert!(!is_transient_provider_gateway_error(&e));
    }

    #[test]
    fn required_capabilities() {
        let msg: IMessage = serde_json::from_value(json!({
            "role": "user", "model": {"id": "m"},
            "content": [{"type": "image_url", "image_url": {"url": "data:"}}, {"type": "text", "text": "x [IMAGE_OUTPUT]"}],
            "modalities": ["Audio"], "tool_choice": "auto"
        }))
        .unwrap();
        let caps = detect_required_capabilities(&[msg], "gpt-4o");
        assert_eq!(caps, vec!["image_input", "image_output", "audio_output", "tool_calling"]);
        assert_eq!(detect_required_capabilities(&[], "gpt-vision"), vec!["image_output"]);
    }

    #[test]
    fn gemini_skip_heuristics() {
        let mut p = Provider { id: "gemini-1".into(), ..Default::default() };
        assert!(!should_skip_gemini_provider_for_message(&p, None));
        p.extra.insert("lastError".into(), json!("API key not valid. Please pass a valid API key."));
        assert!(should_skip_gemini_provider_for_message(&p, None));
        p.extra.insert("lastErrorAt".into(), json!(now_ms() - 11 * 60 * 1000));
        assert!(!should_skip_gemini_provider_for_message(&p, None));
        let mut q = Provider { id: "gemini-2".into(), ..Default::default() };
        q.extra.insert("lastError".into(), json!("bad media"));
        q.extra.insert("lastErrorCode".into(), json!("GEMINI_UNSUPPORTED_REMOTE_MEDIA_URL"));
        let yes = || true;
        let no = || false;
        assert!(should_skip_gemini_provider_for_message(&q, Some(&yes)));
        assert!(!should_skip_gemini_provider_for_message(&q, Some(&no)));
        let mut r = Provider { id: "gemini-3".into(), ..Default::default() };
        r.extra.insert("lastError".into(), json!("429 Too Many Requests: quota exceeded"));
        assert!(!should_skip_gemini_provider_for_message(&r, None));
        let openai = Provider { id: "openai".into(), ..Default::default() };
        assert!(!should_skip_gemini_provider_for_message(&openai, None));
        let msg: IMessage = serde_json::from_value(json!({"model": {"id": "m"}, "content": [{"type": "image_url", "image_url": {"url": "https://x.y/a.png"}}]})).unwrap();
        assert!(RemoteMediaProbe::new(std::slice::from_ref(&msg)).get());
    }
}
