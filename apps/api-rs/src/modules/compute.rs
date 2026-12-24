//! Port of `apps/api/modules/compute.ts`.
//!
//! Provider/model metrics: records response samples, averages them, and scores
//! providers (latency vs error rate). `models.json` is embedded for the initial
//! throughput table.
//!
//! Response samples are JSON objects (`ResponseEntry`: timestamp, response_time,
//! provider_latency, observed_speed_tps, ...) inside `Model::response_times`.
//!
//! Fixes:
//! - `observed_speed_tps` of a sample that is present but not a positive finite number
//!   is nulled, as in the TS; a non-numeric `timestamp` is replaced with now. A sample
//!   that is not a JSON object is ignored instead of being stored (the TS would push it
//!   and later skip it in every average).

use std::collections::HashMap;

use once_cell::sync::Lazy;
use serde_json::{Map, Value};

use crate::providers::interfaces::{ModelDefinition, Provider};
use crate::support::js::{js_number, js_round, now_ms};

const MODELS_JSON: &str = include_str!("../../../api/models.json");

static INITIAL_MODEL_THROUGHPUT_MAP: Lazy<HashMap<String, f64>> = Lazy::new(|| {
    #[derive(serde::Deserialize)]
    struct ModelsFile {
        #[serde(default)]
        data: Vec<ModelDefinition>,
    }
    let mut map = HashMap::new();
    if let Ok(file) = serde_json::from_str::<ModelsFile>(MODELS_JSON) {
        for model in file.data {
            if model.id.is_empty() {
                continue;
            }
            if let Some(t) = model.throughput.as_ref() {
                let n = js_number(t);
                if crate::support::js::truthy(Some(t)) && n.is_finite() && n > 0.0 {
                    map.insert(model.id.clone(), n);
                }
            }
        }
    }
    map
});

/// Throughput listed for a model in the bundled `models.json` (the TS
/// `initialModelThroughputMap`).
pub fn initial_model_throughput(model_id: &str) -> Option<f64> {
    INITIAL_MODEL_THROUGHPUT_MAP.get(model_id).copied()
}

fn round2(x: f64) -> f64 {
    js_round(x * 100.0) / 100.0
}

fn finite_num(v: Option<&Value>) -> Option<f64> {
    match v {
        Some(Value::Number(n)) => n.as_f64().filter(|f| !f.is_nan()),
        _ => None,
    }
}

/// `updateProviderData(providerData, modelId, responseEntry, isError)`
pub fn update_provider_data(provider_data: &mut Provider, model_id: &str, response_entry: Option<Value>, is_error: bool) {
    let provider_id = provider_data.id.clone();
    let Some(model) = provider_data.models.get_mut(model_id) else {
        tracing::error!("CRITICAL: updateProviderData called for uninitialized model {model_id} in provider {provider_id}.");
        return;
    };
    if is_error {
        model.errors += 1.0;
        provider_data.errors += 1.0;
        tracing::info!("Error recorded for model {model_id} in provider {provider_id}. Total provider errors: {}", provider_data.errors);
        return;
    }
    let Some(entry) = response_entry else { return };
    let Value::Object(mut entry) = entry else { return };
    if finite_num(entry.get("timestamp")).is_none() {
        tracing::warn!("Invalid or missing timestamp for {model_id}. Setting to current time.");
        entry.insert("timestamp".into(), Value::from(now_ms()));
    }
    match entry.get("observed_speed_tps") {
        None | Some(Value::Null) => {}
        Some(v) => {
            if !finite_num(Some(v)).is_some_and(|f| f > 0.0) {
                tracing::warn!("Invalid observed_speed_tps for {model_id}. Setting to null.");
                entry.insert("observed_speed_tps".into(), Value::Null);
            }
        }
    }
    model.response_times.push(Value::Object(entry));
}

/// `computeEMA(previousEMA, newValue, alpha)` — rounded to 2 decimals.
pub fn compute_ema(previous_ema: Option<f64>, new_value: f64, alpha: f64) -> f64 {
    if new_value.is_nan() {
        return previous_ema.unwrap_or(0.0);
    }
    match previous_ema {
        None => round2(new_value),
        Some(p) if p.is_nan() => round2(new_value),
        Some(p) => round2(alpha * new_value + (1.0 - alpha) * p),
    }
}

/// `computeProviderStatsWithEMA(providerData)` — simple averages over the window of
/// samples (the "EMA" name is historical), per model and per provider.
pub fn compute_provider_stats_with_ema(provider_data: &mut Provider) {
    let mut total_response_time = 0.0;
    let mut total_provider_latency = 0.0;
    let mut valid_model_requests = 0u64;
    let mut valid_provider_responses = 0u64;

    for model in provider_data.models.values_mut() {
        model.avg_response_time = None;
        model.avg_provider_latency = None;
        model.avg_token_speed = None;

        let mut m_rt = 0.0;
        let mut m_lat = 0.0;
        let mut m_speed = 0.0;
        let mut m_valid = 0u64;
        let mut m_valid_lat = 0u64;
        let mut m_valid_speed = 0u64;
        for response in &model.response_times {
            let Value::Object(r) = response else { continue };
            let Some(rt) = finite_num(r.get("response_time")) else { continue };
            m_rt += rt;
            m_valid += 1;
            if let Some(lat) = finite_num(r.get("provider_latency")) {
                m_lat += lat;
                m_valid_lat += 1;
            }
            if let Some(speed) = finite_num(r.get("observed_speed_tps")) {
                if speed > 0.0 {
                    m_speed += speed;
                    m_valid_speed += 1;
                }
            }
        }
        if m_valid > 0 {
            model.avg_response_time = Some(round2(m_rt / m_valid as f64));
        }
        if m_valid_lat > 0 {
            model.avg_provider_latency = Some(round2(m_lat / m_valid_lat as f64));
        }
        if m_valid_speed > 0 {
            let avg = round2(m_speed / m_valid_speed as f64);
            model.avg_token_speed = Some(avg);
            model.token_generation_speed = avg;
        }
        total_response_time += m_rt;
        total_provider_latency += m_lat;
        valid_model_requests += m_valid;
        valid_provider_responses += m_valid_lat;

        if model.avg_token_speed.is_none_or(|s| s <= 0.0) {
            model.avg_token_speed = Some(model.token_generation_speed);
        }
    }

    provider_data.avg_response_time = None;
    provider_data.avg_provider_latency = None;
    if valid_model_requests > 0 {
        provider_data.avg_response_time = Some(round2(total_response_time / valid_model_requests as f64));
    }
    if valid_provider_responses > 0 {
        provider_data.avg_provider_latency = Some(round2(total_provider_latency / valid_provider_responses as f64));
    }
}

fn score_latency_metric(avg: Option<f64>, fast_ms: f64, slow_ms: f64, fallback: f64) -> f64 {
    let Some(avg) = avg.filter(|a| a.is_finite()) else { return fallback };
    if avg <= fast_ms {
        return 100.0;
    }
    if avg >= slow_ms {
        return 0.0;
    }
    (100.0 * (1.0 - ((avg - fast_ms) / (slow_ms - fast_ms)))).clamp(0.0, 100.0)
}

fn count_successful_provider_requests(provider_data: &Provider) -> usize {
    provider_data.models.values().map(|m| m.response_times.len()).sum()
}

/// `calculateProviderScore(providerData, latencyWeight, errorWeight)` -> 0..=100.
pub fn calculate_provider_score(provider_data: &Provider, latency_weight: f64, error_weight: f64) -> f64 {
    let total_requests = count_successful_provider_requests(provider_data) as f64;
    let total_errors = if provider_data.errors.is_nan() { 0.0 } else { provider_data.errors.max(0.0) };
    let provider_latency = provider_data.avg_provider_latency.filter(|v| v.is_finite());
    let response_time = provider_data.avg_response_time.filter(|v| v.is_finite());
    let provider_latency_score = score_latency_metric(provider_latency, 50.0, 5000.0, 50.0);
    let response_time_score = score_latency_metric(response_time, 750.0, 12_000.0, 50.0);

    let latency_score = match (provider_latency.is_some(), response_time.is_some()) {
        (true, true) => js_round(provider_latency_score * 0.2 + response_time_score * 0.8),
        (false, true) => response_time_score,
        (true, false) => provider_latency_score,
        (false, false) if total_errors > 0.0 => 0.0,
        _ => 50.0,
    };

    let error_score = if total_requests > 0.0 {
        let error_rate = (total_errors / total_requests).min(1.0);
        (100.0 * (1.0 - error_rate)).max(0.0)
    } else if total_errors > 0.0 {
        0.0
    } else {
        100.0
    };

    let weight_sum = latency_weight + error_weight;
    let (lw, ew) = if weight_sum > 0.0 { (latency_weight / weight_sum, error_weight / weight_sum) } else { (0.5, 0.5) };
    js_round(lw * latency_score + ew * error_score).clamp(0.0, 100.0)
}

/// `computeProviderScore(providerData, latencyWeight, errorWeight)` — stores `provider_score`.
pub fn compute_provider_score(provider_data: &mut Provider, latency_weight: f64, error_weight: f64) {
    provider_data.provider_score = Some(calculate_provider_score(provider_data, latency_weight, error_weight));
}

/// `applyTimeWindow(providersData, windowInHours)` — drops samples older than the window
/// (and samples without a numeric timestamp).
pub fn apply_time_window(providers_data: &mut [Provider], window_in_hours: f64) {
    apply_time_window_at(providers_data, window_in_hours, now_ms());
}

/// `apply_time_window` with an explicit clock.
pub fn apply_time_window_at(providers_data: &mut [Provider], window_in_hours: f64, now: i64) {
    let cutoff = now as f64 - window_in_hours * 60.0 * 60.0 * 1000.0;
    for provider in providers_data.iter_mut() {
        for model in provider.models.values_mut() {
            model.response_times.retain(|r| match r {
                Value::Object(m) => finite_num(m.get("timestamp")).is_some_and(|t| t >= cutoff),
                _ => false,
            });
        }
    }
}

/// Build a `ResponseEntry` JSON object (helper for callers).
pub fn response_entry(timestamp: i64, response_time: f64, input_tokens: f64, output_tokens: f64, tokens_generated: f64, provider_latency: Option<f64>, observed_speed_tps: Option<f64>) -> Value {
    let mut m = Map::new();
    m.insert("timestamp".into(), Value::from(timestamp));
    m.insert("response_time".into(), num(response_time));
    m.insert("input_tokens".into(), num(input_tokens));
    m.insert("output_tokens".into(), num(output_tokens));
    m.insert("tokens_generated".into(), num(tokens_generated));
    m.insert("provider_latency".into(), provider_latency.map(num).unwrap_or(Value::Null));
    m.insert("observed_speed_tps".into(), observed_speed_tps.map(num).unwrap_or(Value::Null));
    Value::Object(m)
}

fn num(x: f64) -> Value {
    crate::modules::request_queue::json_num(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::interfaces::Model;
    use serde_json::json;

    fn provider_with(samples: Vec<Value>, errors: f64) -> Provider {
        let mut p = Provider { id: "p1".into(), errors, ..Default::default() };
        p.models.insert("m1".into(), Model { id: "m1".into(), token_generation_speed: 42.0, response_times: samples, ..Default::default() });
        p
    }

    #[test]
    fn ema() {
        assert_eq!(compute_ema(None, 10.123, 0.3), 10.12);
        assert_eq!(compute_ema(Some(10.0), 20.0, 0.3), 13.0);
        assert_eq!(compute_ema(Some(5.0), f64::NAN, 0.3), 5.0);
        assert_eq!(compute_ema(None, f64::NAN, 0.3), 0.0);
        assert_eq!(compute_ema(Some(f64::NAN), 7.005, 0.3), 7.01);
    }

    #[test]
    fn stats_and_score_match_ts() {
        // Expected values computed by modules/compute.ts under bun (see report).
        let mut p = provider_with(
            vec![
                json!({"timestamp": 1, "response_time": 1000, "provider_latency": 200, "observed_speed_tps": 50}),
                json!({"timestamp": 2, "response_time": 3000, "provider_latency": null, "observed_speed_tps": null}),
                json!({"timestamp": 3, "response_time": "x"}),
                json!(null),
            ],
            1.0,
        );
        compute_provider_stats_with_ema(&mut p);
        let m = &p.models["m1"];
        assert_eq!(m.avg_response_time, Some(2000.0));
        assert_eq!(m.avg_provider_latency, Some(200.0));
        assert_eq!(m.avg_token_speed, Some(50.0));
        assert_eq!(m.token_generation_speed, 50.0);
        assert_eq!(p.avg_response_time, Some(2000.0));
        assert_eq!(p.avg_provider_latency, Some(200.0));
        assert_eq!(calculate_provider_score(&p, 0.7, 0.3), 86.0);
        compute_provider_score(&mut p, 0.7, 0.3);
        assert_eq!(p.provider_score, Some(86.0));

        let p = provider_with(vec![], 3.0);
        assert_eq!(calculate_provider_score(&p, 0.7, 0.3), 0.0);
        let p = provider_with(vec![], 0.0);
        assert_eq!(calculate_provider_score(&p, 0.7, 0.3), 65.0);
        let p = provider_with(vec![], 0.0);
        assert_eq!(calculate_provider_score(&p, 0.0, 0.0), 75.0);

        let mut p = provider_with(vec![json!({"timestamp": 1, "response_time": 20000})], 0.0);
        compute_provider_stats_with_ema(&mut p);
        assert_eq!(p.models["m1"].avg_token_speed, Some(42.0));
        assert_eq!(calculate_provider_score(&p, 0.7, 0.3), 30.0);
    }

    #[test]
    fn update_and_window() {
        let mut p = provider_with(vec![], 0.0);
        update_provider_data(&mut p, "m1", Some(json!({"timestamp": "bad", "response_time": 5, "observed_speed_tps": -1})), false);
        let e = &p.models["m1"].response_times[0];
        assert!(e["timestamp"].is_i64());
        assert_eq!(e["observed_speed_tps"], Value::Null);
        update_provider_data(&mut p, "m1", None, true);
        assert_eq!((p.errors, p.models["m1"].errors), (1.0, 1.0));
        update_provider_data(&mut p, "missing", None, true);
        assert_eq!(p.errors, 1.0);

        let now = 10 * 3_600_000;
        let mut ps = vec![provider_with(vec![json!({"timestamp": now - 3_600_000}), json!({"timestamp": now - 7_200_001}), json!({"x": 1})], 0.0)];
        apply_time_window_at(&mut ps, 2.0, now);
        assert_eq!(ps[0].models["m1"].response_times.len(), 1);
    }

    #[test]
    fn throughput_table_loads() {
        // models.json is embedded; the table must at least parse.
        assert_eq!(initial_model_throughput("gpt-3.5-turbo"), Some(50.0));
        assert!(INITIAL_MODEL_THROUGHPUT_MAP.len() > 100);
        assert_eq!(initial_model_throughput("no-such-model"), None);
    }
}
