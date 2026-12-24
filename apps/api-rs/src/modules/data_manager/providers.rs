//! providers.json normalization and Redis/filesystem merging
//! (`normalizeProviderModelData`, `mergeResponseTimes`, `mergeProviderModelData`,
//! `normalizeProviderData`, `mergeProvidersData` in the TS).
//!
//! Unlike the TS, fields the normalizer doesn't know (`type`, `provider`,
//! `native_family`, `native_protocol`, `rate_limit_requests`, `rate_limit_window_ms`, ...)
//! are carried through, Redis value first, so the startup sync no longer drops them.

use std::collections::HashSet;

use serde_json::{Map, Value};

use super::util::{as_num, entries, field, locale_compare, num, slice_utf16};
use crate::support::js::{js_string, truthy};

const MODEL_KNOWN_FIELDS: &[&str] = &[
    "id",
    "token_generation_speed",
    "response_times",
    "errors",
    "consecutive_errors",
    "avg_response_time",
    "avg_provider_latency",
    "avg_token_speed",
    "rate_limit_rps",
    "capability_skips",
    "disabled",
    "disabled_at",
    "disable_count",
];

const PROVIDER_KNOWN_FIELDS: &[&str] = &[
    "id",
    "apiKey",
    "provider_url",
    "provider_urls",
    "streamingCompatible",
    "models",
    "disabled",
    "avg_response_time",
    "avg_provider_latency",
    "errors",
    "provider_score",
    "lastError",
    "last_error",
    "lastErrorCode",
    "last_error_code",
    "lastStatus",
    "last_status",
    "lastErrorAt",
    "last_error_at",
    "disabled_reason",
    "disabledReason",
];

fn extras(raw: Option<&Value>, known: &[&str]) -> Map<String, Value> {
    match raw {
        Some(Value::Object(m)) => m.iter().filter(|(k, _)| !known.contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect(),
        _ => Map::new(),
    }
}

/// Unknown fields from both sides; Redis wins unless its value is null.
fn merge_extras(fs: &Map<String, Value>, redis: &Map<String, Value>) -> Map<String, Value> {
    let mut out = fs.clone();
    for (k, v) in redis {
        if !v.is_null() || !out.contains_key(k) {
            out.insert(k.clone(), v.clone());
        }
    }
    out
}

#[derive(Clone, Debug)]
pub(crate) struct NormModel {
    id: String,
    token_generation_speed: f64,
    response_times: Vec<Value>,
    errors: f64,
    consecutive_errors: f64,
    avg_response_time: Option<f64>,
    avg_provider_latency: Option<f64>,
    avg_token_speed: Option<f64>,
    rate_limit_rps: Option<f64>,
    capability_skips: Option<Map<String, Value>>,
    disabled: bool,
    disabled_at: Option<f64>,
    disable_count: Option<f64>,
    extra: Map<String, Value>,
}

fn opt_num(v: Option<f64>) -> Value {
    v.map(num).unwrap_or(Value::Null)
}

impl NormModel {
    pub(crate) fn to_value(&self) -> Value {
        let mut m = Map::new();
        m.insert("id".into(), Value::String(self.id.clone()));
        m.insert("token_generation_speed".into(), num(self.token_generation_speed));
        m.insert("response_times".into(), Value::Array(self.response_times.clone()));
        m.insert("errors".into(), num(self.errors));
        m.insert("consecutive_errors".into(), num(self.consecutive_errors));
        m.insert("avg_response_time".into(), opt_num(self.avg_response_time));
        m.insert("avg_provider_latency".into(), opt_num(self.avg_provider_latency));
        m.insert("avg_token_speed".into(), opt_num(self.avg_token_speed));
        m.insert("rate_limit_rps".into(), opt_num(self.rate_limit_rps));
        if let Some(s) = &self.capability_skips {
            m.insert("capability_skips".into(), Value::Object(s.clone()));
        }
        m.insert("disabled".into(), Value::Bool(self.disabled));
        if let Some(v) = self.disabled_at {
            m.insert("disabled_at".into(), num(v));
        }
        if let Some(v) = self.disable_count {
            m.insert("disable_count".into(), num(v));
        }
        for (k, v) in &self.extra {
            m.insert(k.clone(), v.clone());
        }
        Value::Object(m)
    }
}

pub(crate) fn normalize_provider_model_data(raw: Option<&Value>, model_id: &str) -> NormModel {
    let response_times = match field(raw, "response_times") {
        Some(Value::Array(a)) => a.clone(),
        _ => Vec::new(),
    };
    let skips_raw = field(raw, "capability_skips");
    let capability_skips = if matches!(skips_raw, Some(Value::Object(_)) | Some(Value::Array(_))) {
        let m: Map<String, Value> = entries(skips_raw)
            .into_iter()
            .filter_map(|(k, v)| match v {
                Value::String(s) if !s.trim().is_empty() => Some((k, Value::String(s.clone()))),
                _ => None,
            })
            .collect();
        if m.is_empty() {
            None
        } else {
            Some(m)
        }
    } else {
        None
    };
    let disabled_at = as_num(field(raw, "disabled_at")).filter(|v| *v > 0.0);
    let disable_count = as_num(field(raw, "disable_count")).filter(|v| *v >= 0.0).map(f64::floor);
    let rate_limit_rps = as_num(field(raw, "rate_limit_rps")).filter(|v| v.is_finite()).map(|v| v.max(0.0));
    NormModel {
        id: match field(raw, "id") {
            Some(Value::String(s)) if !s.is_empty() => s.clone(),
            _ => model_id.to_string(),
        },
        token_generation_speed: as_num(field(raw, "token_generation_speed")).unwrap_or(50.0),
        response_times,
        errors: as_num(field(raw, "errors")).map(|v| v.max(0.0)).unwrap_or(0.0),
        consecutive_errors: as_num(field(raw, "consecutive_errors")).map(|v| v.max(0.0)).unwrap_or(0.0),
        avg_response_time: as_num(field(raw, "avg_response_time")),
        avg_provider_latency: as_num(field(raw, "avg_provider_latency")),
        avg_token_speed: as_num(field(raw, "avg_token_speed")),
        rate_limit_rps,
        capability_skips,
        disabled: truthy(field(raw, "disabled")),
        disabled_at,
        disable_count,
        extra: extras(raw, MODEL_KNOWN_FIELDS),
    }
}

/// `[a, b, ...].join('|')` element formatting (null/undefined -> '').
fn join_part(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(v) => js_string(v),
    }
}

/// Union of both response-time histories, de-duplicated, newest first, max 1000.
pub(crate) fn merge_response_times(a: &[Value], b: &[Value]) -> Vec<Value> {
    let mut seen = HashSet::new();
    let mut deduped: Vec<Value> = Vec::new();
    for entry in a.iter().chain(b.iter()) {
        if !matches!(entry.get("timestamp"), Some(Value::Number(_))) {
            continue;
        }
        let key = [
            join_part(entry.get("timestamp")),
            join_part(entry.get("response_time")),
            join_part(entry.get("input_tokens")),
            join_part(entry.get("output_tokens")),
            join_part(entry.get("apiKey")),
        ]
        .join("|");
        if seen.insert(key) {
            deduped.push(entry.clone());
        }
    }
    let ts = |v: &Value| as_num(v.get("timestamp")).unwrap_or(0.0);
    // Stable sort, descending timestamp (JS: `Number(y.timestamp || 0) - Number(x.timestamp || 0)`).
    deduped.sort_by(|x, y| ts(y).partial_cmp(&ts(x)).unwrap_or(std::cmp::Ordering::Equal));
    deduped.truncate(1000);
    deduped
}

/// `a || b` for numbers (0 and NaN are falsy).
fn or_num(a: f64, b: f64) -> f64 {
    if a != 0.0 && !a.is_nan() {
        a
    } else {
        b
    }
}

pub(crate) fn merge_provider_model_data(fs_model: Option<&Value>, redis_model: Option<&Value>, model_id: &str, prefer_redis: bool) -> NormModel {
    let nfs = normalize_provider_model_data(fs_model, model_id);
    let nredis = normalize_provider_model_data(redis_model, model_id);
    let mut skips = nfs.capability_skips.clone().unwrap_or_default();
    for (k, v) in nredis.capability_skips.clone().unwrap_or_default() {
        skips.insert(k, v);
    }
    let (preferred, fallback) = if prefer_redis { (&nredis, &nfs) } else { (&nfs, &nredis) };
    let disabled = preferred.disabled;
    let disabled_at = if disabled { preferred.disabled_at.or(fallback.disabled_at) } else { None };
    let disable_count = if disabled { preferred.disable_count.or(fallback.disable_count) } else { None };
    let id = [&nredis.id, &nfs.id].into_iter().find(|s| !s.is_empty()).cloned().unwrap_or_else(|| model_id.to_string());
    NormModel {
        id,
        token_generation_speed: 1f64.max(or_num(or_num(nredis.token_generation_speed, nfs.token_generation_speed), 50.0)),
        response_times: merge_response_times(&nfs.response_times, &nredis.response_times),
        errors: nfs.errors.max(nredis.errors),
        consecutive_errors: nfs.consecutive_errors.max(nredis.consecutive_errors),
        avg_response_time: nredis.avg_response_time.or(nfs.avg_response_time),
        avg_provider_latency: nredis.avg_provider_latency.or(nfs.avg_provider_latency),
        avg_token_speed: nredis.avg_token_speed.or(nfs.avg_token_speed),
        rate_limit_rps: nredis.rate_limit_rps.or(nfs.rate_limit_rps),
        capability_skips: if skips.is_empty() { None } else { Some(skips) },
        disabled,
        disabled_at,
        disable_count,
        extra: merge_extras(&nfs.extra, &nredis.extra),
    }
}

#[derive(Clone, Debug)]
pub(crate) struct NormProvider {
    id: String,
    api_key: Option<String>,
    provider_url: String,
    provider_urls: Option<Value>,
    streaming_compatible: Option<bool>,
    /// Normalized model values.
    models: Map<String, Value>,
    disabled: bool,
    avg_response_time: Option<f64>,
    avg_provider_latency: Option<f64>,
    errors: f64,
    provider_score: Option<f64>,
    last_error: Option<String>,
    last_error_code: Option<String>,
    last_status: Option<f64>,
    last_error_at: Option<f64>,
    disabled_reason: Option<String>,
    extra: Map<String, Value>,
}

impl NormProvider {
    pub(crate) fn to_value(&self) -> Value {
        let mut m = Map::new();
        m.insert("id".into(), Value::String(self.id.clone()));
        m.insert("apiKey".into(), self.api_key.clone().map(Value::String).unwrap_or(Value::Null));
        m.insert("provider_url".into(), Value::String(self.provider_url.clone()));
        if let Some(u) = &self.provider_urls {
            m.insert("provider_urls".into(), u.clone());
        }
        if let Some(s) = self.streaming_compatible {
            m.insert("streamingCompatible".into(), Value::Bool(s));
        }
        m.insert("models".into(), Value::Object(self.models.clone()));
        m.insert("disabled".into(), Value::Bool(self.disabled));
        m.insert("avg_response_time".into(), opt_num(self.avg_response_time));
        m.insert("avg_provider_latency".into(), opt_num(self.avg_provider_latency));
        m.insert("errors".into(), num(self.errors));
        m.insert("provider_score".into(), opt_num(self.provider_score));
        if let Some(v) = self.last_error.as_ref().filter(|s| !s.is_empty()) {
            m.insert("lastError".into(), Value::String(v.clone()));
        }
        if let Some(v) = self.last_error_code.as_ref().filter(|s| !s.is_empty()) {
            m.insert("lastErrorCode".into(), Value::String(v.clone()));
        }
        if let Some(v) = self.last_status {
            m.insert("lastStatus".into(), num(v));
        }
        if let Some(v) = self.last_error_at {
            m.insert("lastErrorAt".into(), num(v));
        }
        if let Some(v) = self.disabled_reason.as_ref().filter(|s| !s.is_empty()) {
            m.insert("disabled_reason".into(), Value::String(v.clone()));
        }
        for (k, v) in &self.extra {
            m.insert(k.clone(), v.clone());
        }
        Value::Object(m)
    }
}

fn str_field_alt(raw: Option<&Value>, a: &str, b: &str) -> Option<String> {
    match field(raw, a) {
        Some(Value::String(s)) => Some(s.clone()),
        _ => match field(raw, b) {
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        },
    }
}

fn num_field_alt(raw: Option<&Value>, a: &str, b: &str) -> Option<f64> {
    as_num(field(raw, a)).or_else(|| as_num(field(raw, b)))
}

pub(crate) fn normalize_provider_data(raw: Option<&Value>, provider_id: &str) -> NormProvider {
    let mut models = Map::new();
    for (model_id, model_data) in entries(field(raw, "models")) {
        let norm = normalize_provider_model_data(Some(model_data), &model_id);
        models.insert(model_id, norm.to_value());
    }
    let nonblank = |s: Option<String>, max: usize| s.filter(|v| !v.trim().is_empty()).map(|v| slice_utf16(&v, max));
    let last_error = nonblank(str_field_alt(raw, "lastError", "last_error"), 4000);
    let last_error_code = nonblank(str_field_alt(raw, "lastErrorCode", "last_error_code"), 200);
    let last_status = num_field_alt(raw, "lastStatus", "last_status").filter(|v| v.is_finite() && *v > 0.0).map(f64::floor);
    let last_error_at = num_field_alt(raw, "lastErrorAt", "last_error_at").filter(|v| v.is_finite() && *v > 0.0).map(f64::floor);
    let disabled_reason = nonblank(str_field_alt(raw, "disabled_reason", "disabledReason"), 4000);

    NormProvider {
        id: match field(raw, "id") {
            Some(Value::String(s)) if !s.is_empty() => s.clone(),
            _ => provider_id.to_string(),
        },
        api_key: match field(raw, "apiKey") {
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        },
        provider_url: match field(raw, "provider_url") {
            Some(Value::String(s)) => s.clone(),
            _ => String::new(),
        },
        provider_urls: match field(raw, "provider_urls") {
            Some(v @ (Value::Object(_) | Value::Array(_))) => Some(v.clone()),
            _ => None,
        },
        streaming_compatible: match field(raw, "streamingCompatible") {
            Some(Value::Bool(b)) => Some(*b),
            _ => None,
        },
        models,
        disabled: truthy(field(raw, "disabled")),
        avg_response_time: as_num(field(raw, "avg_response_time")),
        avg_provider_latency: as_num(field(raw, "avg_provider_latency")),
        errors: as_num(field(raw, "errors")).map(|v| v.max(0.0)).unwrap_or(0.0),
        provider_score: as_num(field(raw, "provider_score")),
        last_error,
        last_error_code,
        last_status,
        last_error_at,
        disabled_reason,
        extra: extras(raw, PROVIDER_KNOWN_FIELDS),
    }
}

fn first_nonempty(a: &Option<String>, b: &Option<String>) -> Option<String> {
    a.clone().filter(|s| !s.is_empty()).or_else(|| b.clone().filter(|s| !s.is_empty()))
}

/// Merge provider lists from Redis and the filesystem, sorted by id.
pub(crate) fn merge_providers_data(redis_providers: &Value, fs_providers: &Value, prefer_redis: bool) -> Vec<Value> {
    fn index(list: &Value) -> indexmap::IndexMap<String, NormProvider> {
        let mut map = indexmap::IndexMap::new();
        if let Value::Array(items) = list {
            for p in items {
                // `if (!provider?.id) continue;` — ids are strings in practice.
                let Some(id) = p.get("id").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else { continue };
                map.insert(id.to_string(), normalize_provider_data(Some(p), id));
            }
        }
        map
    }
    let fs_map = index(fs_providers);
    let redis_map = index(redis_providers);

    let mut ids: Vec<String> = fs_map.keys().cloned().collect();
    ids.extend(redis_map.keys().filter(|k| !fs_map.contains_key(*k)).cloned());

    let mut merged: Vec<(String, Value)> = Vec::with_capacity(ids.len());
    for provider_id in ids {
        let has_fs = fs_map.contains_key(&provider_id);
        let has_redis = redis_map.contains_key(&provider_id);
        let base_fs = fs_map.get(&provider_id).cloned().unwrap_or_else(|| normalize_provider_data(None, &provider_id));
        let base_redis = redis_map.get(&provider_id).cloned().unwrap_or_else(|| normalize_provider_data(None, &provider_id));

        let fs_lea = base_fs.last_error_at.unwrap_or(0.0);
        let redis_lea = base_redis.last_error_at.unwrap_or(0.0);
        let redis_is_latest = redis_lea >= fs_lea;
        let (latest, fallback) = if redis_is_latest { (&base_redis, &base_fs) } else { (&base_fs, &base_redis) };
        let merged_lea = {
            let m = fs_lea.max(redis_lea);
            if m != 0.0 && !m.is_nan() {
                Some(m)
            } else {
                None
            }
        };
        let redis_preferred_disabled = (prefer_redis && has_redis) || !has_fs;
        let (pref_dis, sec_dis) = if redis_preferred_disabled { (&base_redis, &base_fs) } else { (&base_fs, &base_redis) };
        let merged_disabled = pref_dis.disabled;
        let merged_disabled_reason = if merged_disabled { first_nonempty(&pref_dis.disabled_reason, &sec_dis.disabled_reason) } else { None };

        let (last_error, last_error_code, last_status) = if merged_lea.is_some() {
            (latest.last_error.clone(), latest.last_error_code.clone(), latest.last_status)
        } else {
            (
                first_nonempty(&latest.last_error, &fallback.last_error),
                first_nonempty(&latest.last_error_code, &fallback.last_error_code),
                latest.last_status.or(fallback.last_status),
            )
        };

        let mut model_ids: Vec<String> = base_fs.models.keys().cloned().collect();
        model_ids.extend(base_redis.models.keys().filter(|k| !base_fs.models.contains_key(*k)).cloned());
        let mut models = Map::new();
        for model_id in model_ids {
            let m = merge_provider_model_data(base_fs.models.get(&model_id), base_redis.models.get(&model_id), &model_id, prefer_redis);
            models.insert(model_id, m.to_value());
        }

        let out = NormProvider {
            id: provider_id.clone(),
            api_key: if has_fs { base_fs.api_key.clone() } else { base_redis.api_key.clone().filter(|s| !s.is_empty()) },
            provider_url: [&base_redis.provider_url, &base_fs.provider_url].into_iter().find(|s| !s.is_empty()).cloned().unwrap_or_default(),
            provider_urls: base_redis.provider_urls.clone().or_else(|| base_fs.provider_urls.clone()),
            streaming_compatible: base_redis.streaming_compatible.or(base_fs.streaming_compatible),
            models,
            disabled: merged_disabled,
            avg_response_time: base_redis.avg_response_time.or(base_fs.avg_response_time),
            avg_provider_latency: base_redis.avg_provider_latency.or(base_fs.avg_provider_latency),
            errors: base_fs.errors.max(base_redis.errors),
            provider_score: base_redis.provider_score.or(base_fs.provider_score),
            last_error,
            last_error_code,
            last_status,
            last_error_at: merged_lea,
            // Fix: the TS wrote `mergedErrorFields.disabled_reason` here, which dropped the
            // reason whenever the latest-error side had none.
            disabled_reason: merged_disabled_reason,
            extra: merge_extras(&base_fs.extra, &base_redis.extra),
        };
        merged.push((provider_id, out.to_value()));
    }

    merged.sort_by(|a, b| locale_compare(&a.0, &b.0));
    merged.into_iter().map(|(_, v)| v).collect()
}
