//! Port of `apps/api/modules/planAccess.ts`.
//!
//! Plan (tier) model access: `allowed_models` / `blocked_models` glob patterns (`*`
//! wildcard, case-insensitive, matched against the id, its last path segment and the id
//! without a `models/` prefix), the 403 `model_not_allowed` error, model-list
//! filtering and the public plan payload.
//!
//! Tiers are taken as `Option<&Value>` (the TS took `TierData | any`); anything that
//! is not an object has no patterns and no metadata.
//!
//! Fixes:
//! - Patterns are matched with a small wildcard matcher instead of compiling a new
//!   RegExp per pattern per model on every call (`filterModelsForTier` compiled
//!   patterns x models regexes per request). Semantics are the same as the escaped
//!   regex `^...$` with `*` -> `.*` (which, like JS `.`, does not cross line
//!   terminators).

use serde::Serialize;
use serde_json::{Map, Value};

use crate::modules::user_data::{js_trim, num};
use crate::support::js::js_number;

fn normalize_string(value: Option<&Value>) -> Option<String> {
    match value {
        Some(Value::String(s)) => {
            let t = js_trim(s);
            if t.is_empty() {
                None
            } else {
                Some(t.to_string())
            }
        }
        _ => None,
    }
}

/// Unique non-empty trimmed strings, first occurrence order.
fn normalize_string_array(value: Option<&Value>) -> Vec<String> {
    let Some(Value::Array(items)) = value else { return Vec::new() };
    let mut out: Vec<String> = Vec::new();
    for entry in items {
        if let Some(s) = normalize_string(Some(entry)) {
            if !out.contains(&s) {
                out.push(s);
            }
        }
    }
    out
}

/// `normalizeDisplayLimit(value)`: finite and > 0, floored; else null.
fn normalize_display_limit(value: Option<&Value>) -> Value {
    let parsed = match value {
        None => f64::NAN,
        Some(v) => js_number(v),
    };
    if !parsed.is_finite() || parsed <= 0.0 {
        return Value::Null;
    }
    num(parsed.floor())
}

fn sanitize_support(value: Option<&Value>) -> Value {
    let Some(Value::Object(support)) = value else { return Value::Null };
    let mut sanitized = Map::new();
    for key in ["channel", "contact", "response_target", "notes", "url"] {
        if let Some(v) = normalize_string(support.get(key)) {
            sanitized.insert(key.into(), Value::from(v));
        }
    }
    if sanitized.is_empty() {
        Value::Null
    } else {
        Value::Object(sanitized)
    }
}

fn sanitize_public_metadata(value: Option<&Value>) -> Value {
    let Some(Value::Object(meta)) = value else { return Value::Null };
    let mut sanitized = Map::new();
    for (key, entry) in meta {
        let k = js_trim(key);
        if k.is_empty() {
            continue;
        }
        if matches!(entry, Value::Null | Value::String(_) | Value::Number(_) | Value::Bool(_)) {
            sanitized.insert(k.to_string(), entry.clone());
        }
    }
    if sanitized.is_empty() {
        Value::Null
    } else {
        Value::Object(sanitized)
    }
}

fn is_line_terminator(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}')
}

fn chars_eq_ignore_case(a: char, b: char) -> bool {
    a == b || a.to_lowercase().eq(b.to_lowercase())
}

/// `new RegExp('^' + escape(pattern).replace(/\\\*/g, '.*') + '$', 'i').test(candidate)`
fn wildcard_match(pattern: &str, candidate: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = candidate.chars().collect();
    // dp[j]: pattern prefix of length i matches text prefix of length j.
    let mut dp = vec![false; t.len() + 1];
    dp[0] = true;
    for &pc in &p {
        let mut next = vec![false; t.len() + 1];
        if pc == '*' {
            // `.*`: extend over any run of non-line-terminator chars.
            for j in 0..=t.len() {
                next[j] = dp[j] || (j > 0 && next[j - 1] && !is_line_terminator(t[j - 1]));
            }
        } else {
            for j in 1..=t.len() {
                next[j] = dp[j - 1] && chars_eq_ignore_case(pc, t[j - 1]);
            }
        }
        dp = next;
    }
    dp[t.len()]
}

fn collect_model_candidates(model_id: &str) -> Vec<String> {
    let trimmed = js_trim(model_id);
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut candidates: Vec<String> = Vec::new();
    let mut add = |c: String| {
        if !candidates.contains(&c) {
            candidates.push(c);
        }
    };
    let lowered = trimmed.to_lowercase();
    add(lowered.clone());
    if trimmed.contains('/') {
        if let Some(base) = trimmed.rsplit('/').next().filter(|b| !b.is_empty()) {
            add(base.to_lowercase());
        }
    }
    if let Some(rest) = lowered.strip_prefix("models/") {
        add(rest.to_string());
    }
    candidates
}

fn matches_any_pattern(model_id: &str, patterns: &[String]) -> bool {
    if patterns.is_empty() {
        return false;
    }
    let candidates = collect_model_candidates(model_id);
    patterns.iter().any(|pattern| candidates.iter().any(|c| wildcard_match(pattern, c)))
}

fn get_allowed_patterns(tier: Option<&Value>) -> Vec<String> {
    normalize_string_array(tier.and_then(|t| t.get("allowed_models")))
}

fn get_blocked_patterns(tier: Option<&Value>) -> Vec<String> {
    normalize_string_array(tier.and_then(|t| t.get("blocked_models")))
}

/// `PublicModelAccessMode`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PublicModelAccessMode {
    All,
    Allowlist,
    Blocklist,
    Mixed,
}

impl PublicModelAccessMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            PublicModelAccessMode::All => "all",
            PublicModelAccessMode::Allowlist => "allowlist",
            PublicModelAccessMode::Blocklist => "blocklist",
            PublicModelAccessMode::Mixed => "mixed",
        }
    }
}

/// `getPublicModelAccessMode(tier)`
pub fn get_public_model_access_mode(tier: Option<&Value>) -> PublicModelAccessMode {
    let allowed = !get_allowed_patterns(tier).is_empty();
    let blocked = !get_blocked_patterns(tier).is_empty();
    match (allowed, blocked) {
        (true, true) => PublicModelAccessMode::Mixed,
        (true, false) => PublicModelAccessMode::Allowlist,
        (false, true) => PublicModelAccessMode::Blocklist,
        (false, false) => PublicModelAccessMode::All,
    }
}

/// `isModelAllowedForTier(modelId, tier)`: blocked patterns win; with an allowlist the
/// model must match it.
pub fn is_model_allowed_for_tier(model_id: &str, tier: Option<&Value>) -> bool {
    let allowed = get_allowed_patterns(tier);
    let blocked = get_blocked_patterns(tier);
    if !blocked.is_empty() && matches_any_pattern(model_id, &blocked) {
        return false;
    }
    if !allowed.is_empty() {
        return matches_any_pattern(model_id, &allowed);
    }
    true
}

fn patterns_value(patterns: Vec<String>) -> Value {
    if patterns.is_empty() {
        Value::Null
    } else {
        Value::Array(patterns.into_iter().map(Value::from).collect())
    }
}

/// `buildModelAccessError(modelId, tier)` — the 403 error details object.
pub fn build_model_access_error(model_id: &str, tier: Option<&Value>) -> Value {
    let mut m = Map::new();
    m.insert("statusCode".into(), num(403.0));
    m.insert("code".into(), Value::from("model_not_allowed"));
    m.insert("type".into(), Value::from("invalid_request_error"));
    m.insert("message".into(), Value::from(format!("The model '{model_id}' is not available on your current plan.")));
    m.insert("plan_model_access_mode".into(), Value::from(get_public_model_access_mode(tier).as_str()));
    m.insert("allowed_models".into(), patterns_value(get_allowed_patterns(tier)));
    m.insert("blocked_models".into(), patterns_value(get_blocked_patterns(tier)));
    Value::Object(m)
}

/// The error `assertModelAllowedForTier` throws: `details` is the
/// [`build_model_access_error`] object plus `modelId`.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelAccessError {
    pub model_id: String,
    pub details: Value,
}

impl ModelAccessError {
    pub fn status_code(&self) -> u16 {
        403
    }
    pub fn code(&self) -> &'static str {
        "model_not_allowed"
    }
    pub fn message(&self) -> String {
        self.details.get("message").and_then(Value::as_str).unwrap_or_default().to_string()
    }
}

impl std::fmt::Display for ModelAccessError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message())
    }
}

impl std::error::Error for ModelAccessError {}

/// `assertModelAllowedForTier(modelId, tier)`
pub fn assert_model_allowed_for_tier(model_id: &str, tier: Option<&Value>) -> Result<(), ModelAccessError> {
    if is_model_allowed_for_tier(model_id, tier) {
        return Ok(());
    }
    let mut details = build_model_access_error(model_id, tier);
    if let Some(obj) = details.as_object_mut() {
        obj.insert("modelId".into(), Value::from(model_id));
    }
    Err(ModelAccessError { model_id: model_id.to_string(), details })
}

/// `filterModelsForTier(modelsData, tier)`: the models file with only the models the
/// tier may use (unchanged when the tier allows everything).
pub fn filter_models_for_tier(models_data: &Value, tier: Option<&Value>) -> Value {
    if get_public_model_access_mode(tier) == PublicModelAccessMode::All {
        return models_data.clone();
    }
    let data: Vec<Value> = models_data
        .get("data")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter(|model| model.get("id").and_then(Value::as_str).is_some_and(|id| is_model_allowed_for_tier(id, tier)))
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    let mut out = match models_data {
        Value::Object(m) => m.clone(),
        _ => Map::new(),
    };
    out.insert("data".into(), Value::Array(data));
    Value::Object(out)
}

/// `buildPublicPlanPayload(tierId, tier, { visibleModelCount })` — the plan as shown to
/// key holders.
pub fn build_public_plan_payload(tier_id: &str, tier: Option<&Value>, visible_model_count: Option<f64>) -> Value {
    let field = |k: &str| tier.and_then(|t| t.get(k));
    let features = normalize_string_array(field("features"));
    let visible = match visible_model_count {
        Some(n) if n.is_finite() => num(n.floor().max(0.0)),
        _ => Value::Null,
    };
    let mut limits = Map::new();
    limits.insert("requests_per_second".into(), normalize_display_limit(field("rps")));
    limits.insert("requests_per_minute".into(), normalize_display_limit(field("rpm")));
    limits.insert("requests_per_day".into(), normalize_display_limit(field("rpd")));
    limits.insert("daily_target_requests".into(), normalize_display_limit(field("soft_rpd")));
    limits.insert("billing_period_target_requests".into(), normalize_display_limit(field("billing_period_request_target")));
    limits.insert("max_tokens_per_billing_period".into(), normalize_display_limit(field("max_tokens")));

    let mut model_access = Map::new();
    model_access.insert("mode".into(), Value::from(get_public_model_access_mode(tier).as_str()));
    model_access.insert("allowed_models".into(), patterns_value(get_allowed_patterns(tier)));
    model_access.insert("blocked_models".into(), patterns_value(get_blocked_patterns(tier)));
    model_access.insert("visible_model_count".into(), visible);

    let mut out = Map::new();
    out.insert("id".into(), Value::from(tier_id));
    out.insert("name".into(), Value::from(normalize_string(field("display_name")).unwrap_or_else(|| tier_id.to_string())));
    out.insert("description".into(), normalize_string(field("description")).map(Value::from).unwrap_or(Value::Null));
    out.insert("features".into(), patterns_value(features));
    out.insert("limits".into(), Value::Object(limits));
    out.insert("model_access".into(), Value::Object(model_access));
    out.insert("support".into(), sanitize_support(field("support")));
    out.insert("metadata".into(), sanitize_public_metadata(field("public_metadata")));
    Value::Object(out)
}

#[cfg(test)]
mod tests;
