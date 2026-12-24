//! Env-derived settings of `providers/handler.ts` (the TS read them at import time).
//!
//! Every value keeps the TS parsing rules (`Number(raw)`, `Number.isFinite`, floors,
//! clamps and defaults). The handler holds an `Arc<HandlerConfig>`, so tests can build
//! one with different values; production uses [`HandlerConfig::from_env`] once.

use crate::modules::token_estimation::read_env_number;
use crate::support::env;
use crate::support::js::js_number_str;

/// `raw !== undefined ? Number(raw) : NaN`
fn raw_num(name: &str) -> f64 {
    env::raw(name).map(|s| js_number_str(&s)).unwrap_or(f64::NAN)
}

/// `Number(process.env.X ?? default)`
fn num_or(name: &str, default: f64) -> f64 {
    env::number(name, default)
}

/// `Number.isFinite(parsed) && parsed > 0 ? parsed : default`
fn pos_or(name: &str, default: f64) -> f64 {
    let v = raw_num(name);
    if v.is_finite() && v > 0.0 {
        v
    } else {
        default
    }
}

/// `Number.isFinite(parsed) && parsed > 0 ? Math.floor(parsed) : default`
fn pos_floor_or(name: &str, default: f64) -> f64 {
    let v = raw_num(name);
    if v.is_finite() && v > 0.0 {
        v.floor()
    } else {
        default
    }
}

/// `Number.isFinite(parsed) && parsed > 0 ? Math.max(1, Math.floor(parsed)) : default`
fn pos_int_min1_or(name: &str, default: f64) -> f64 {
    let v = raw_num(name);
    if v.is_finite() && v > 0.0 {
        v.floor().max(1.0)
    } else {
        default
    }
}

/// `Number.isFinite(parsed) && parsed >= 0 ? Math.floor(parsed) : default`
fn non_neg_floor_or(name: &str, default: f64) -> f64 {
    let v = raw_num(name);
    if v.is_finite() && v >= 0.0 {
        v.floor()
    } else {
        default
    }
}

/// `Number.isFinite(parsed) && parsed >= 0 ? parsed : default`
fn non_neg_or(name: &str, default: f64) -> f64 {
    let v = raw_num(name);
    if v.is_finite() && v >= 0.0 {
        v
    } else {
        default
    }
}

/// `raw === undefined ? default : ['1','true','yes'].includes(raw.trim().toLowerCase())`
fn yes_flag(name: &str, default: bool) -> bool {
    match env::raw(name) {
        None => default,
        Some(raw) => matches!(raw.trim().to_lowercase().as_str(), "1" | "true" | "yes"),
    }
}

/// All handler settings.
#[derive(Debug, Clone)]
pub struct HandlerConfig {
    pub auto_disable_providers: bool,
    pub provider_auto_recover_ms: f64,
    pub provider_auto_recover_max_ms: f64,
    pub provider_auto_disable_min_active: f64,
    pub rate_limit_wait_per_message: bool,
    pub rate_limit_skip_wait: bool,
    pub provider_stats_queue_concurrency: f64,
    pub provider_stats_queue_workers: usize,
    pub provider_stats_queue_max_pending: f64,
    pub provider_stats_flush_ms: u64,
    pub provider_stats_batch_size: usize,
    pub provider_stats_buffer_max_pending: usize,
    pub rate_limit_wait_max_ms: f64,
    pub rate_limit_total_wait_budget_ms: f64,
    pub gemini_rate_limit_total_wait_budget_ms: f64,
    pub rate_limit_wake_early_ms: f64,
    pub provider_rate_limit_wake_early_ms: f64,
    pub shared_provider_window_safety_ratio: f64,
    pub shared_provider_window_request_reserve: f64,
    /// Parsed like the TS but, as there, not used by any code path.
    pub shared_provider_window_jitter_ms: f64,
    pub shared_provider_retry_after_safety_ms: f64,
    pub shared_provider_burst_gap_ms: f64,
    pub request_deadline_ms: f64,
    pub provider_stream_idle_timeout_ms: f64,
    /// Parsed like the TS but, as there, not used by any code path.
    pub fallback_attempt_timeout_ms: f64,
    pub ttft_input_tokens_weight: f64,
    pub ttft_output_tokens_weight: f64,
    pub non_stream_min_generation_window_ms: f64,
    pub non_stream_min_ttft_ms: f64,
    pub stream_min_generation_window_ms: f64,
    pub provider_cooldown_ms: f64,
    pub provider_min_active_model_candidates: usize,
    pub provider_selection_latency_weight: f64,
    pub provider_selection_error_weight: f64,
    pub provider_selection_degraded_score: f64,
    pub provider_distributed_scheduler_enabled: bool,
    pub provider_distributed_lease_ms: f64,
    pub provider_auth_failure_fast_skip_ms: f64,
    pub provider_live_autonomous_transient_skip_ms: f64,
    pub provider_live_autonomous_cooldown_skip_ms: f64,
    pub provider_quota_reenable_candidate_limit: usize,
    pub provider_health_filter_breadth_target: usize,
    pub gemini_max_rate_limit_failures_per_request: u32,
    pub gemini_model_negative_cache_rate_limit_floor_ms: f64,
    /// Parsed like the TS but, as there, not used by any code path.
    pub gemini_model_negative_cache_zero_quota_floor_ms: f64,
    pub gemini_model_negative_cache_not_found_ms: f64,
    pub provider_rate_limit_tracking_ttl_ms: f64,
    pub provider_cache_max_entries: usize,
    pub disable_provider_after_models: f64,
    pub model_caps_refresh_ms: f64,
    pub gemini_input_token_limit: f64,
    pub consecutive_error_threshold: f64,
    pub default_generation_speed: f64,
    pub time_window_hours: f64,
    pub alpha: f64,
    /// Minimum sleep of one cooldown wait (see the `Fixes` in the module docs).
    pub min_cooldown_wait_ms: f64,
    /// Samples kept per model after a stats flush (see the `Fixes`).
    pub max_response_samples_per_model: usize,
}

impl HandlerConfig {
    pub fn from_env() -> HandlerConfig {
        let provider_stats_queue_workers = pos_int_min1_or("PROVIDER_STATS_QUEUE_WORKERS", 1.0) as usize;
        let provider_stats_queue_max_pending = non_neg_floor_or("PROVIDER_STATS_QUEUE_MAX_PENDING", 32.0);
        let provider_stats_batch_size = pos_int_min1_or("PROVIDER_STATS_BATCH_SIZE", 32.0) as usize;
        let provider_stats_buffer_max_pending = {
            let suggested =
                128f64.max(provider_stats_batch_size as f64 * 8.0).max(provider_stats_queue_max_pending * (provider_stats_queue_workers.max(1) as f64));
            let v = raw_num("PROVIDER_STATS_BUFFER_MAX_PENDING");
            (if v.is_finite() && v >= provider_stats_batch_size as f64 { v.floor() } else { suggested }) as usize
        };
        let rate_limit_wait_max_ms = match env::raw("RATE_LIMIT_WAIT_MAX_MS") {
            None => 120_000.0,
            Some(raw) => {
                let v = js_number_str(&raw);
                if !v.is_finite() {
                    120_000.0
                } else if v <= 0.0 {
                    f64::INFINITY
                } else {
                    v.floor()
                }
            }
        };
        let rate_limit_wake_early_ms = non_neg_floor_or("RATE_LIMIT_WAKE_EARLY_MS", 2000.0);
        let provider_rate_limit_tracking_ttl_ms = {
            let fallback = if rate_limit_wait_max_ms.is_finite() { 600_000f64.max((rate_limit_wait_max_ms * 4.0).floor()) } else { 600_000.0 };
            let v = num_or("PROVIDER_RATE_LIMIT_TRACKING_TTL_MS", fallback);
            if v.is_finite() && v > 0.0 {
                v.floor()
            } else {
                fallback
            }
        };
        let provider_cooldown_ms = {
            // Math.max(0, NaN) is NaN in JS, which broke every cooldown comparison.
            let v = num_or("PROVIDER_COOLDOWN_MS", 60_000.0);
            if v.is_nan() {
                60_000.0
            } else {
                v.max(0.0)
            }
        };
        HandlerConfig {
            auto_disable_providers: env::raw("DISABLE_PROVIDER_AUTO_DISABLE").as_deref() != Some("true"),
            provider_auto_recover_ms: pos_or("PROVIDER_AUTO_RECOVER_MS", 10.0 * 60.0 * 1000.0),
            provider_auto_recover_max_ms: pos_or("PROVIDER_AUTO_RECOVER_MAX_MS", 60.0 * 60.0 * 1000.0),
            provider_auto_disable_min_active: non_neg_floor_or("PROVIDER_AUTO_DISABLE_MIN_ACTIVE", 1.0),
            rate_limit_wait_per_message: yes_flag("RATE_LIMIT_WAIT_PER_MESSAGE", true),
            rate_limit_skip_wait: yes_flag("RATE_LIMIT_SKIP_WAIT", false),
            provider_stats_queue_concurrency: pos_int_min1_or("PROVIDER_STATS_QUEUE_CONCURRENCY", 1.0),
            provider_stats_queue_workers,
            provider_stats_queue_max_pending,
            provider_stats_flush_ms: non_neg_floor_or("PROVIDER_STATS_FLUSH_MS", 150.0) as u64,
            provider_stats_batch_size,
            provider_stats_buffer_max_pending,
            rate_limit_wait_max_ms,
            rate_limit_total_wait_budget_ms: match env::raw("RATE_LIMIT_TOTAL_WAIT_BUDGET_MS") {
                None => 5_000.0,
                Some(_) => non_neg_floor_or("RATE_LIMIT_TOTAL_WAIT_BUDGET_MS", 5_000.0),
            },
            gemini_rate_limit_total_wait_budget_ms: match env::raw("GEMINI_RATE_LIMIT_TOTAL_WAIT_BUDGET_MS") {
                None => 45_000.0,
                Some(_) => non_neg_floor_or("GEMINI_RATE_LIMIT_TOTAL_WAIT_BUDGET_MS", 45_000.0),
            },
            rate_limit_wake_early_ms,
            provider_rate_limit_wake_early_ms: non_neg_floor_or("PROVIDER_RATE_LIMIT_WAKE_EARLY_MS", rate_limit_wake_early_ms),
            shared_provider_window_safety_ratio: {
                let v = num_or("SHARED_PROVIDER_WINDOW_SAFETY_RATIO", 0.85);
                if v.is_finite() {
                    v.clamp(0.5, 0.99)
                } else {
                    0.85
                }
            },
            shared_provider_window_request_reserve: {
                let v = num_or("SHARED_PROVIDER_WINDOW_REQUEST_RESERVE", 1.0);
                if !v.is_finite() || v < 0.0 {
                    1.0
                } else {
                    v.floor()
                }
            },
            shared_provider_window_jitter_ms: {
                let v = num_or("SHARED_PROVIDER_WINDOW_JITTER_MS", 1500.0);
                if !v.is_finite() || v < 0.0 {
                    1500.0
                } else {
                    v.floor()
                }
            },
            shared_provider_retry_after_safety_ms: {
                let v = num_or("SHARED_PROVIDER_RETRY_AFTER_SAFETY_MS", 350.0);
                if !v.is_finite() || v < 0.0 {
                    350.0
                } else {
                    v.floor()
                }
            },
            shared_provider_burst_gap_ms: {
                let v = num_or("SHARED_PROVIDER_BURST_GAP_MS", 5000.0);
                if !v.is_finite() || v < 250.0 {
                    5000.0
                } else {
                    v.floor()
                }
            },
            request_deadline_ms: pos_or("REQUEST_DEADLINE_MS", 0.0),
            provider_stream_idle_timeout_ms: {
                let v = raw_num("PROVIDER_STREAM_IDLE_TIMEOUT_MS");
                if v.is_finite() && v > 0.0 {
                    v.floor().max(1_000.0)
                } else {
                    90_000.0
                }
            },
            fallback_attempt_timeout_ms: pos_or("FALLBACK_ATTEMPT_TIMEOUT_MS", 15_000.0),
            ttft_input_tokens_weight: non_neg_or("TTFT_INPUT_TOKENS_WEIGHT", 1.0),
            ttft_output_tokens_weight: non_neg_or("TTFT_OUTPUT_TOKENS_WEIGHT", 1.0),
            non_stream_min_generation_window_ms: non_neg_or("NON_STREAM_MIN_GENERATION_WINDOW_MS", 250.0),
            non_stream_min_ttft_ms: non_neg_or("NON_STREAM_MIN_TTFT_MS", 25.0),
            stream_min_generation_window_ms: non_neg_or("STREAM_MIN_GENERATION_WINDOW_MS", 250.0),
            provider_cooldown_ms,
            provider_min_active_model_candidates: {
                let v = num_or("PROVIDER_MIN_ACTIVE_MODEL_CANDIDATES", 6.0);
                if !v.is_finite() || v <= 0.0 {
                    6
                } else {
                    v.floor().max(1.0) as usize
                }
            },
            provider_selection_latency_weight: 0.7,
            provider_selection_error_weight: 0.3,
            provider_selection_degraded_score: {
                let v = num_or("PROVIDER_SELECTION_DEGRADED_SCORE", 20.0);
                if !v.is_finite() {
                    20.0
                } else {
                    crate::support::js::js_round(v).clamp(0.0, 100.0)
                }
            },
            provider_distributed_scheduler_enabled: env::raw("PROVIDER_DISTRIBUTED_SCHEDULER").as_deref() != Some("0"),
            provider_distributed_lease_ms: {
                let v = num_or("PROVIDER_DISTRIBUTED_LEASE_MS", 1000.0);
                if v.is_nan() {
                    1000.0
                } else {
                    v.max(100.0)
                }
            },
            provider_auth_failure_fast_skip_ms: pos_floor_or("PROVIDER_AUTH_FAILURE_FAST_SKIP_MS", 10.0 * 60.0 * 1000.0),
            provider_live_autonomous_transient_skip_ms: pos_floor_or("PROVIDER_LIVE_AUTONOMOUS_TRANSIENT_SKIP_MS", 5.0 * 60.0 * 1000.0),
            provider_live_autonomous_cooldown_skip_ms: pos_floor_or("PROVIDER_LIVE_AUTONOMOUS_COOLDOWN_SKIP_MS", 2.0 * 60.0 * 1000.0),
            provider_quota_reenable_candidate_limit: pos_int_min1_or("PROVIDER_QUOTA_REENABLE_CANDIDATE_LIMIT", 100.0) as usize,
            provider_health_filter_breadth_target: pos_int_min1_or("PROVIDER_HEALTH_FILTER_BREADTH_TARGET", 16.0) as usize,
            gemini_max_rate_limit_failures_per_request: pos_int_min1_or("GEMINI_MAX_RATE_LIMIT_FAILURES_PER_REQUEST", 12.0) as u32,
            gemini_model_negative_cache_rate_limit_floor_ms: pos_floor_or("GEMINI_MODEL_NEGATIVE_CACHE_RATE_LIMIT_FLOOR_MS", 15_000.0),
            gemini_model_negative_cache_zero_quota_floor_ms: pos_floor_or("GEMINI_MODEL_NEGATIVE_CACHE_ZERO_QUOTA_FLOOR_MS", 60_000.0),
            gemini_model_negative_cache_not_found_ms: pos_floor_or("GEMINI_MODEL_NEGATIVE_CACHE_NOT_FOUND_MS", 60.0 * 60.0 * 1000.0),
            provider_rate_limit_tracking_ttl_ms,
            provider_cache_max_entries: pos_floor_or("PROVIDER_CACHE_MAX_ENTRIES", 50_000.0) as usize,
            disable_provider_after_models: {
                let v = raw_num("DISABLE_PROVIDER_AFTER_MODELS");
                if !v.is_finite() || v < 1.0 {
                    2.0
                } else {
                    v.floor()
                }
            },
            model_caps_refresh_ms: {
                let v = num_or("MODEL_CAPS_REFRESH_MS", 5000.0);
                if v.is_nan() {
                    5000.0
                } else {
                    v.max(1000.0)
                }
            },
            gemini_input_token_limit: read_env_number("GEMINI_INPUT_TOKEN_LIMIT", 1_048_576.0),
            consecutive_error_threshold: 5.0,
            default_generation_speed: 50.0,
            time_window_hours: 24.0,
            alpha: 0.3,
            min_cooldown_wait_ms: 50.0,
            max_response_samples_per_model: 1000,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_ts() {
        let c = HandlerConfig::from_env();
        assert_eq!(c.provider_stats_flush_ms, 150);
        assert_eq!(c.provider_stats_batch_size, 32);
        assert_eq!(c.provider_stats_buffer_max_pending, 256);
        assert_eq!(c.rate_limit_wait_max_ms, 120_000.0);
        assert_eq!(c.provider_rate_limit_tracking_ttl_ms, 600_000.0);
        assert_eq!(c.provider_cooldown_ms, 60_000.0);
        assert_eq!(c.provider_min_active_model_candidates, 6);
        assert_eq!(c.provider_selection_degraded_score, 20.0);
        assert_eq!(c.gemini_input_token_limit, 1_048_576.0);
        assert!(c.rate_limit_wait_per_message);
        assert!(!c.rate_limit_skip_wait);
    }
}
