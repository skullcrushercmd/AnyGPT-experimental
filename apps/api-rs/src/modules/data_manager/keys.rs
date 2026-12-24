//! keys.json record logic: schema normalization and Redis/filesystem record merging
//! (`normalizeKeysSchema`, `mergeKeyRecords`, `mergeKeysData` in the TS).

use serde_json::{Map, Value};

use super::util::{field, is_day_bucket_shape, js_date_parses, num, num_eq, spread};
use crate::support::js::{js_number_opt, js_round, truthy};

fn to_number(v: Option<&Value>) -> Option<f64> {
    let n = js_number_opt(v);
    if n.is_finite() {
        Some(n)
    } else {
        None
    }
}

fn to_counter(v: Option<&Value>) -> Option<f64> {
    to_number(v).filter(|n| *n >= 0.0).map(f64::floor)
}

fn to_cost(v: Option<&Value>) -> Option<f64> {
    to_number(v).filter(|n| *n >= 0.0).map(|n| js_round(n * 1_000_000.0) / 1_000_000.0)
}

fn max_defined(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (x, y) => x.or(y),
    }
}

/// JS `Math.min(a, b)` (NaN-propagating).
fn js_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.min(b)
    }
}

fn non_blank_string(v: Option<&Value>) -> Option<&str> {
    match v {
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.as_str()),
        _ => None,
    }
}

fn valid_timestamp_str(v: Option<&Value>) -> Option<&str> {
    match v {
        Some(Value::String(s)) if js_date_parses(s) => Some(s.as_str()),
        _ => None,
    }
}

fn role_of(v: Option<&Value>) -> Option<&'static str> {
    match v {
        Some(Value::String(s)) if s == "admin" => Some("admin"),
        Some(Value::String(s)) if s == "user" => Some("user"),
        _ => None,
    }
}

fn daily_date(v: Option<&Value>) -> Option<&str> {
    match v {
        Some(Value::String(s)) if is_day_bucket_shape(s) => Some(s.as_str()),
        _ => None,
    }
}

/// Merge one API key record from the filesystem (`a`) and Redis (`b`). Redis wins for
/// plain fields, counters take the max, paid usage is clamped to the totals.
pub(crate) fn merge_key_records(a: Option<&Value>, b: Option<&Value>) -> Value {
    // `a && typeof a === 'object' ? a : {}` — strings don't spread here.
    let as_obj = |v: Option<&Value>| if matches!(v, Some(Value::Object(_)) | Some(Value::Array(_))) { spread(v) } else { Map::new() };
    let mut merged = as_obj(a);
    for (k, v) in as_obj(b) {
        merged.insert(k, v);
    }

    let user_id = non_blank_string(field(b, "userId"))
        .or_else(|| non_blank_string(field(a, "userId")))
        .unwrap_or("unknown_user")
        .to_string();
    let token_usage = 0f64
        .max(to_number(field(b, "tokenUsage")).unwrap_or(0.0))
        .max(to_number(field(a, "tokenUsage")).unwrap_or(0.0));
    let request_count = 0f64
        .max(to_number(field(b, "requestCount")).unwrap_or(0.0))
        .max(to_number(field(a, "requestCount")).unwrap_or(0.0));
    let role = role_of(field(b, "role")).or_else(|| role_of(field(a, "role"))).unwrap_or("user");
    let tier = non_blank_string(field(b, "tier"))
        .or_else(|| non_blank_string(field(a, "tier")))
        .unwrap_or("free")
        .to_string();

    merged.insert("userId".into(), Value::String(user_id));
    merged.insert("tokenUsage".into(), num(token_usage));
    merged.insert("requestCount".into(), num(request_count));
    merged.insert("role".into(), Value::String(role.into()));
    merged.insert("tier".into(), Value::String(tier));

    if let Some(cost) = max_defined(to_cost(field(a, "estimatedCost")), to_cost(field(b, "estimatedCost"))) {
        merged.insert("estimatedCost".into(), num(cost));
    }
    if let Some(paid) = max_defined(to_counter(field(a, "paidTokenUsage")), to_counter(field(b, "paidTokenUsage"))) {
        merged.insert("paidTokenUsage".into(), num(token_usage.min(paid)));
    }
    if let Some(paid) = max_defined(to_counter(field(a, "paidRequestCount")), to_counter(field(b, "paidRequestCount"))) {
        merged.insert("paidRequestCount".into(), num(request_count.min(paid)));
    }
    if let Some(paid) = max_defined(to_cost(field(a, "paidEstimatedCost")), to_cost(field(b, "paidEstimatedCost"))) {
        // `merged.estimatedCost ?? 0`, coerced by Math.min.
        let est = match merged.get("estimatedCost") {
            None | Some(Value::Null) => 0.0,
            Some(v) => crate::support::js::js_number(v),
        };
        merged.insert("paidEstimatedCost".into(), num(js_min(est, paid)));
    }

    let ts_b = valid_timestamp_str(field(b, "billingPeriodStartedAt"));
    let ts_a = valid_timestamp_str(field(a, "billingPeriodStartedAt"));
    if let Some(ts) = ts_b.or(ts_a).filter(|s| !s.is_empty()) {
        merged.insert("billingPeriodStartedAt".into(), Value::String(ts.to_string()));
    }
    let ts_b = valid_timestamp_str(field(b, "lastBillingSettlementAt"));
    let ts_a = valid_timestamp_str(field(a, "lastBillingSettlementAt"));
    if let Some(ts) = ts_b.or(ts_a).filter(|s| !s.is_empty()) {
        merged.insert("lastBillingSettlementAt".into(), Value::String(ts.to_string()));
    }

    let b_disabled = field(b, "disabled");
    let a_disabled = field(a, "disabled");
    if b_disabled.is_some() || a_disabled.is_some() {
        let d = if b_disabled.is_some() { truthy(b_disabled) } else { truthy(a_disabled) };
        merged.insert("disabled".into(), Value::Bool(d));
    }

    let redis_daily = daily_date(field(b, "dailyRequestDate"));
    let fs_daily = daily_date(field(a, "dailyRequestDate"));
    if redis_daily.is_some() || fs_daily.is_some() {
        let day = match (redis_daily, fs_daily) {
            (Some(r), Some(f)) => {
                if r >= f {
                    r
                } else {
                    f
                }
            }
            (r, f) => r.or(f).unwrap_or_default(),
        }
        .to_string();
        let redis_count = if redis_daily == Some(day.as_str()) { to_counter(field(b, "dailyRequestCount")) } else { None };
        let fs_count = if fs_daily == Some(day.as_str()) { to_counter(field(a, "dailyRequestCount")) } else { None };
        merged.insert("dailyRequestDate".into(), Value::String(day));
        merged.insert(
            "dailyRequestCount".into(),
            num(0f64.max(redis_count.unwrap_or(0.0)).max(fs_count.unwrap_or(0.0))),
        );
    }

    Value::Object(merged)
}

/// Merge two keys files (Redis-preferred first argument), then normalize.
pub(crate) fn merge_keys_data(redis_keys: &Value, fs_keys: &Value, now_iso: &str) -> Value {
    let empty = Map::new();
    let r = redis_keys.as_object().unwrap_or(&empty);
    let f = fs_keys.as_object().unwrap_or(&empty);
    let mut merged = Map::new();
    for api_key in r.keys().chain(f.keys().filter(|k| !r.contains_key(*k))) {
        merged.insert(api_key.clone(), merge_key_records(f.get(api_key), r.get(api_key)));
    }
    normalize_keys_schema(&Value::Object(merged), now_iso).0
}

pub(crate) fn count_keys(keys: &Value) -> usize {
    keys.as_object().map(|m| m.len()).unwrap_or(0)
}

/// Keys present in `reference` but not in `candidate`.
pub(crate) fn find_missing_keys(candidate: &Value, reference: &Value) -> Vec<String> {
    let Some(reference) = reference.as_object() else { return Vec::new() };
    let candidate = candidate.as_object();
    reference
        .keys()
        .filter(|k| !candidate.map(|c| c.contains_key(*k)).unwrap_or(false))
        .cloned()
        .collect()
}

/// `N key(s) (#hash8, ...)` for logs; never prints the raw keys.
pub(crate) fn describe_key_set(keys: &[String]) -> String {
    if keys.is_empty() {
        return String::new();
    }
    let preview: Vec<String> = keys
        .iter()
        .take(5)
        .map(|k| {
            let h = crate::modules::redaction::hash_token(k);
            format!("#{}", &h[..h.len().min(8)])
        })
        .collect();
    format!(
        "{} key{} ({}{})",
        keys.len(),
        if keys.len() == 1 { "" } else { "s" },
        preview.join(", "),
        if keys.len() > preview.len() { ", ..." } else { "" }
    )
}

fn normalize_counter(v: Option<&Value>) -> f64 {
    let n = js_number_opt(v);
    if n.is_finite() && n >= 0.0 {
        n.floor()
    } else {
        0.0
    }
}

fn normalize_cost(v: Option<&Value>) -> f64 {
    let n = js_number_opt(v);
    if !n.is_finite() || n < 0.0 {
        return 0.0;
    }
    js_round(n * 1_000_000.0) / 1_000_000.0
}

fn is_valid_timestamp(v: Option<&Value>) -> bool {
    matches!(v, Some(Value::String(s)) if !s.trim().is_empty() && js_date_parses(s))
}

fn is_valid_day_bucket(v: Option<&Value>) -> bool {
    matches!(v, Some(Value::String(s)) if is_day_bucket_shape(s) && js_date_parses(&format!("{s}T00:00:00.000Z")))
}

/// Normalize every record of a keys file. Returns the normalized file and whether
/// anything changed. `now_iso` is `new Date().toISOString()`.
pub(crate) fn normalize_keys_schema(keys: &Value, now_iso: &str) -> (Value, bool) {
    let mut changed = false;
    let mut normalized = Map::new();
    let now_day = &now_iso[..now_iso.len().min(10)];

    let Some(entries) = keys.as_object() else {
        return (Value::Object(normalized), false);
    };

    for (api_key, raw_user) in entries {
        let mut user = spread(Some(raw_user));

        let token_ok = matches!(user.get("tokenUsage"), Some(Value::Number(n)) if n.as_f64().map(|f| f >= 0.0).unwrap_or(false));
        if !token_ok {
            user.insert("tokenUsage".into(), num(0.0));
            changed = true;
        }
        let req_ok = matches!(user.get("requestCount"), Some(Value::Number(n)) if n.as_f64().map(|f| f >= 0.0).unwrap_or(false));
        if !req_ok {
            user.insert("requestCount".into(), num(0.0));
            changed = true;
        }

        if user.contains_key("dailyRequestCount") {
            let n = normalize_counter(user.get("dailyRequestCount"));
            if !num_eq(n, user.get("dailyRequestCount")) {
                user.insert("dailyRequestCount".into(), num(n));
                changed = true;
            }
        }

        if user.contains_key("dailyRequestDate") && !is_valid_day_bucket(user.get("dailyRequestDate")) {
            user.insert("dailyRequestDate".into(), Value::String(now_day.to_string()));
            user.insert("dailyRequestCount".into(), num(0.0));
            changed = true;
        }

        if user.contains_key("dailyRequestCount") && !user.contains_key("dailyRequestDate") {
            user.insert("dailyRequestDate".into(), Value::String(now_day.to_string()));
            changed = true;
        }

        if role_of(user.get("role")).is_none() {
            user.insert("role".into(), Value::String("user".into()));
            changed = true;
        }

        if !matches!(user.get("tier"), Some(Value::String(s)) if !s.is_empty()) {
            user.insert("tier".into(), Value::String("free".into()));
            changed = true;
        }

        if user.contains_key("estimatedCost") {
            let n = normalize_cost(user.get("estimatedCost"));
            if !num_eq(n, user.get("estimatedCost")) {
                user.insert("estimatedCost".into(), num(n));
                changed = true;
            }
        }

        if user.contains_key("disabled") {
            let d = truthy(user.get("disabled"));
            if user.get("disabled") != Some(&Value::Bool(d)) {
                user.insert("disabled".into(), Value::Bool(d));
                changed = true;
            }
        }

        let total_token_usage = normalize_counter(user.get("tokenUsage"));
        let total_request_count = normalize_counter(user.get("requestCount"));
        let total_estimated_cost = match user.get("estimatedCost") {
            Some(v @ Value::Number(_)) => normalize_cost(Some(v)),
            _ => 0.0,
        };
        let has_explicit_billing_state = ["paidTokenUsage", "paidRequestCount", "paidEstimatedCost", "billingPeriodStartedAt", "lastBillingSettlementAt"]
            .iter()
            .any(|k| user.contains_key(*k));

        if !has_explicit_billing_state {
            // Historical totals count as already settled so enabling pay-as-you-go
            // billing doesn't retroactively mark old usage as unpaid.
            user.insert("paidTokenUsage".into(), num(total_token_usage));
            user.insert("paidRequestCount".into(), num(total_request_count));
            user.insert("paidEstimatedCost".into(), num(total_estimated_cost));
            user.insert("billingPeriodStartedAt".into(), Value::String(now_iso.to_string()));
            user.insert("lastBillingSettlementAt".into(), Value::String(now_iso.to_string()));
            changed = true;
        } else {
            let paid_tokens = total_token_usage.min(normalize_counter(user.get("paidTokenUsage")));
            if !num_eq(paid_tokens, user.get("paidTokenUsage")) {
                user.insert("paidTokenUsage".into(), num(paid_tokens));
                changed = true;
            }
            let paid_requests = total_request_count.min(normalize_counter(user.get("paidRequestCount")));
            if !num_eq(paid_requests, user.get("paidRequestCount")) {
                user.insert("paidRequestCount".into(), num(paid_requests));
                changed = true;
            }
            let paid_cost = total_estimated_cost.min(normalize_cost(user.get("paidEstimatedCost")));
            if !num_eq(paid_cost, user.get("paidEstimatedCost")) {
                user.insert("paidEstimatedCost".into(), num(paid_cost));
                changed = true;
            }
            if !is_valid_timestamp(user.get("billingPeriodStartedAt")) {
                let v = if is_valid_timestamp(user.get("lastBillingSettlementAt")) {
                    user.get("lastBillingSettlementAt").cloned().unwrap_or(Value::Null)
                } else {
                    Value::String(now_iso.to_string())
                };
                user.insert("billingPeriodStartedAt".into(), v);
                changed = true;
            }
            if user.contains_key("lastBillingSettlementAt") && !is_valid_timestamp(user.get("lastBillingSettlementAt")) {
                let v = user.get("billingPeriodStartedAt").cloned().unwrap_or(Value::Null);
                user.insert("lastBillingSettlementAt".into(), v);
                changed = true;
            }
        }

        normalized.insert(api_key.clone(), Value::Object(user));
    }

    (Value::Object(normalized), changed)
}
