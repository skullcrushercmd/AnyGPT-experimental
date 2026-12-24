//! Port of `modules/http.ts`.
//!
//! The TS code used the global `fetch` with an AbortController timeout. Here a single
//! pooled `reqwest::Client` is shared process-wide (keep-alive + HTTP/2 to upstreams),
//! which is a large part of the throughput gain over per-request fetch setup.

use std::time::Duration;

use once_cell::sync::Lazy;

use crate::support::env;

fn read_env_number(name: &str, fallback: f64) -> f64 {
    match env::raw(name) {
        None => fallback,
        Some(raw) => {
            let v = crate::support::js::js_number_str(&raw);
            if v.is_finite() && v >= 0.0 {
                v
            } else {
                fallback
            }
        }
    }
}

/// `getUpstreamTimeoutMs()` (default 30s; 0 disables).
pub fn get_upstream_timeout_ms() -> u64 {
    read_env_number("UPSTREAM_TIMEOUT_MS", 30_000.0) as u64
}

static CLIENT: Lazy<reqwest::Client> = Lazy::new(|| {
    reqwest::Client::builder()
        .pool_max_idle_per_host(read_env_number("UPSTREAM_POOL_MAX_IDLE_PER_HOST", 256.0) as usize)
        .pool_idle_timeout(Duration::from_secs(90))
        .tcp_nodelay(true)
        .tcp_keepalive(Duration::from_secs(30))
        .connect_timeout(Duration::from_secs(read_env_number("UPSTREAM_CONNECT_TIMEOUT_SECONDS", 15.0) as u64))
        .redirect(reqwest::redirect::Policy::limited(10))
        .build()
        .expect("http client")
});

/// Client that does not follow redirects (used by the SSRF-guarded image fetcher).
static NO_REDIRECT_CLIENT: Lazy<reqwest::Client> = Lazy::new(|| {
    reqwest::Client::builder()
        .pool_max_idle_per_host(32)
        .tcp_nodelay(true)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .expect("http client")
});

pub fn http_client() -> &'static reqwest::Client {
    &CLIENT
}

pub fn http_client_no_redirect() -> &'static reqwest::Client {
    &NO_REDIRECT_CLIENT
}

/// `fetchWithTimeout(url, options, timeoutMs)` — applies a whole-request timeout
/// (0 = none). For streaming responses pass `None` and handle idle timeouts yourself;
/// a total timeout would cut off long streams.
pub async fn fetch_with_timeout(req: reqwest::RequestBuilder, timeout_ms: Option<u64>) -> reqwest::Result<reqwest::Response> {
    let t = timeout_ms.unwrap_or_else(get_upstream_timeout_ms);
    let req = if t > 0 { req.timeout(Duration::from_millis(t)) } else { req };
    req.send().await
}

/// Send and only bound the time to response headers (good for streaming upstreams).
pub async fn fetch_headers_with_timeout(req: reqwest::RequestBuilder, timeout_ms: Option<u64>) -> anyhow::Result<reqwest::Response> {
    let t = timeout_ms.unwrap_or_else(get_upstream_timeout_ms);
    if t == 0 {
        return Ok(req.send().await?);
    }
    match tokio::time::timeout(Duration::from_millis(t), req.send()).await {
        Ok(r) => Ok(r?),
        Err(_) => Err(anyhow::anyhow!("Request timed out after {t}ms")),
    }
}
