//! Port of `apps/api/modules/workerPool.ts` and `modules/workers/providerMetricsWorker.ts`.
//!
//! The TS moved provider metric recomputation (`computeProviderStatsWithEMA` +
//! `computeProviderScore`) into a worker thread with a job timeout and an inline
//! fallback. Here small providers are computed inline (cheaper than a thread hop) and
//! large ones on tokio's blocking pool. If the job has not started within
//! `WORKER_JOB_TIMEOUT_MS` (blocking pool saturated), it is computed inline instead,
//! mirroring the TS timeout fallback. Results are identical in all paths.

use std::sync::Arc;
use std::time::Duration;

use once_cell::sync::Lazy;
use parking_lot::Mutex;

use crate::modules::compute::{compute_provider_score, compute_provider_stats_with_ema};
use crate::providers::interfaces::Provider;
use crate::support::env;

/// Providers with at most this many samples are computed inline.
const INLINE_SAMPLE_THRESHOLD: usize = 4096;

static WORKER_JOB_TIMEOUT_MS: Lazy<u64> = Lazy::new(|| {
    let raw = env::raw("WORKER_JOB_TIMEOUT_MS").filter(|s| !s.is_empty()).map(|s| crate::support::js::js_number_str(&s)).unwrap_or(5000.0);
    // Math.max(1000, NaN) is NaN in JS (setTimeout then fires immediately); use 1000.
    if raw.is_nan() {
        1000
    } else {
        raw.max(1000.0) as u64
    }
});

/// The worker body (`handleMetricsMessage`): stats then score.
pub fn compute_provider_metrics(provider_data: &mut Provider, _alpha: f64, latency_weight: f64, error_weight: f64) {
    compute_provider_stats_with_ema(provider_data);
    compute_provider_score(provider_data, latency_weight, error_weight);
}

/// `computeProviderMetricsInWorker(providerData, alpha, latencyWeight, errorWeight)`
pub async fn compute_provider_metrics_in_worker(mut provider_data: Provider, alpha: f64, latency_weight: f64, error_weight: f64) -> anyhow::Result<Provider> {
    let samples: usize = provider_data.models.values().map(|m| m.response_times.len()).sum();
    let handle = match tokio::runtime::Handle::try_current() {
        Ok(h) if samples > INLINE_SAMPLE_THRESHOLD => h,
        _ => {
            compute_provider_metrics(&mut provider_data, alpha, latency_weight, error_weight);
            return Ok(provider_data);
        }
    };

    let slot = Arc::new(Mutex::new(Some(provider_data)));
    let job_slot = slot.clone();
    let mut job = handle.spawn_blocking(move || {
        let taken = job_slot.lock().take();
        taken.map(|mut p| {
            compute_provider_metrics(&mut p, alpha, latency_weight, error_weight);
            p
        })
    });

    match tokio::time::timeout(Duration::from_millis(*WORKER_JOB_TIMEOUT_MS), &mut job).await {
        Ok(Ok(Some(p))) => Ok(p),
        Ok(Ok(None)) => anyhow::bail!("Worker exited"),
        Ok(Err(join_err)) => {
            tracing::warn!("[WorkerPool] Worker error, falling back to inline compute. {join_err}");
            anyhow::bail!("Worker exited")
        }
        Err(_) => {
            // Job not started yet: take the data back and compute inline.
            let pending = slot.lock().take();
            if let Some(mut p) = pending {
                tracing::warn!("[WorkerPool] Job timed out after {}ms, falling back inline.", *WORKER_JOB_TIMEOUT_MS);
                compute_provider_metrics(&mut p, alpha, latency_weight, error_weight);
                return Ok(p);
            }
            // Already running: wait for it.
            match job.await {
                Ok(Some(p)) => Ok(p),
                _ => anyhow::bail!("Worker exited"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::interfaces::Model;
    use serde_json::json;

    fn provider(samples: usize) -> Provider {
        let mut p = Provider { id: "p".into(), errors: 2.0, ..Default::default() };
        let rt = (0..samples).map(|i| json!({"timestamp": i, "response_time": 1000 + (i % 7) * 100, "provider_latency": 100, "observed_speed_tps": 30})).collect();
        p.models.insert("m".into(), Model { id: "m".into(), response_times: rt, ..Default::default() });
        p
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn inline_and_blocking_paths_agree() {
        for n in [10usize, 10_000] {
            let mut expected = provider(n);
            compute_provider_metrics(&mut expected, 0.3, 0.7, 0.3);
            let got = compute_provider_metrics_in_worker(provider(n), 0.3, 0.7, 0.3).await.unwrap();
            assert_eq!(got, expected);
            assert!(got.provider_score.is_some());
        }
    }
}
