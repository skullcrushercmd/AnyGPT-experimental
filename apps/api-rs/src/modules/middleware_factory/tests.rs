use super::*;
use crate::modules::completion_rate_limit::increment_completion_rate_limit_counters;
use crate::modules::user_data::parity::cases;
use bytes::Bytes;
use futures::FutureExt;
use serde_json::json;

#[test]
fn parity_bearer_and_api_key_normalization() {
    for (args, expected) in cases("extractBearerToken") {
        assert_eq!(json!(extract_bearer_token(args[0].as_str())), expected.unwrap(), "{args:?}");
    }
    for (args, expected) in cases("normalizeApiKey") {
        assert_eq!(json!(normalize_api_key_with(args[0].as_str(), 1, 512)), expected.unwrap(), "{args:?}");
    }
}

fn request_with_headers(headers: &Value) -> Request {
    let pairs: Vec<(String, String)> = headers.as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string())).collect();
    Request::synthetic("GET", "/v1/models", pairs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect(), Bytes::new())
}

#[test]
fn parity_client_ip() {
    for (args, expected) in cases("extractClientIp") {
        let req = request_with_headers(&args[0]);
        assert_eq!(json!(extract_client_ip_with(&req, true)), expected.unwrap(), "{args:?}");
        // From an untrusted peer the forwarding headers are ignored.
        assert_eq!(extract_client_ip_with(&req, false), "127.0.0.1");
    }
}

#[test]
fn parity_tier_rate_limits_from_env() {
    let (args, expected) = cases("readTierRateLimitsFromEnv").remove(0);
    std::env::set_var("PARITY_X_RPS", "7.9");
    std::env::set_var("PARITY_X_RPM", "-1");
    std::env::set_var("PARITY_X_RPD", "");
    let defaults: TierRateLimits = serde_json::from_value(args[1].clone()).unwrap();
    let got = read_tier_rate_limits_from_env(args[0].as_str().unwrap(), defaults);
    assert_eq!(serde_json::to_value(got).unwrap(), expected.unwrap());
}

fn rate_handlers() -> RateLimitHandlers {
    RateLimitHandlers {
        on_missing_context: Arc::new(|_req| async { ResponsePayload::new(500, json!({ "error": "missing" })) }.boxed()),
        on_denied: Arc::new(|_req, d| async move { ResponsePayload::new(429, json!({ "error": format!("{} {}", d.window.as_str(), d.limit) })) }.boxed()),
    }
}

fn authed_request(api_key: &str, limits: Value) -> Request {
    let req = Request::synthetic("POST", "/v1/chat/completions", vec![], Bytes::new());
    req.update_auth(|a| {
        a.api_key = Some(api_key.to_string());
        a.tier_limits = Some(limits);
    });
    req
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn completion_limit_burst_cannot_overshoot() {
    let key = "burst-test-key-1";
    let limits = json!({ "rps": 5, "rpm": 0, "rpd": 0 });
    let requests: Vec<Request> = (0..20).map(|_| authed_request(key, limits.clone())).collect();
    let handlers = Arc::new(rate_handlers());
    let mut tasks = Vec::new();
    for req in &requests {
        let req = req.clone();
        let handlers = handlers.clone();
        tasks.push(tokio::spawn(async move {
            let (res, captured) = Response::detached();
            let ok = run_rate_limit_middleware(&req, &res, &handlers).await;
            if !ok {
                let (status, headers, body) = captured.collect().await;
                assert_eq!(status, 429);
                assert!(headers.iter().any(|(k, v)| k == "Retry-After" && v.parse::<i64>().unwrap() >= 1));
                assert!(String::from_utf8_lossy(&body).contains("rps 5"));
            }
            ok
        }));
    }
    let mut allowed = 0;
    for t in tasks {
        if t.await.unwrap() {
            allowed += 1;
        }
    }
    // The TS read-evaluate-count-on-success let all 20 through.
    assert_eq!(allowed, 5);
    assert_eq!(pending_completion_reservations(key).rps, 5.0);
    drop(requests);
    // Finished (dropped) requests release their slots; nothing succeeded, so nothing counts.
    assert_eq!(pending_completion_reservations(key), SharedRateCounts::default());
    let req = authed_request(key, limits);
    let (res, _c) = Response::detached();
    assert!(run_rate_limit_middleware(&req, &res, &handlers).await);
}

#[tokio::test]
async fn successes_count_failures_do_not() {
    let key = "burst-test-key-2";
    let limits = json!({ "rps": 0, "rpm": 2, "rpd": 0 });
    let handlers = rate_handlers();
    let a = authed_request(key, limits.clone());
    let b = authed_request(key, limits.clone());
    for r in [&a, &b] {
        let (res, _c) = Response::detached();
        assert!(run_rate_limit_middleware(r, &res, &handlers).await);
    }
    // A succeeds: its usage is recorded, then the request finishes.
    increment_completion_rate_limit_counters(key).await.unwrap();
    drop(a);
    let c = authed_request(key, limits.clone());
    let (res, _c) = Response::detached();
    assert!(!run_rate_limit_middleware(&c, &res, &handlers).await, "1 success + 1 in flight = limit 2");
    // B fails: no usage recorded; its slot goes away with it.
    drop(b);
    let (res, _c) = Response::detached();
    assert!(run_rate_limit_middleware(&c, &res, &handlers).await);
}

#[tokio::test]
async fn rate_limit_requires_auth_context() {
    let handlers = rate_handlers();
    let req = Request::synthetic("POST", "/x", vec![], Bytes::new());
    let (res, captured) = Response::detached();
    assert!(!run_rate_limit_middleware(&req, &res, &handlers).await);
    assert_eq!(captured.collect().await.0, 500);
    let req = authed_request("k", json!({ "rps": -1, "rpm": 0, "rpd": 0 }));
    let (res, _c) = Response::detached();
    assert!(!run_rate_limit_middleware(&req, &res, &handlers).await);
    assert_eq!(tier_rate_limits_from_value(Some(&json!({ "rps": 1, "rpm": 2, "rpd": 3 }))), Some(TierRateLimits { rps: 1.0, rpm: 2.0, rpd: 3.0 }));
    assert_eq!(tier_rate_limits_from_value(Some(&json!({ "rps": "1", "rpm": 2, "rpd": 3 }))), None);
}

#[tokio::test]
async fn ip_limiter_counts_per_ip() {
    let store = RequestTimestampStore::new();
    let limits = TierRateLimits { rps: 2.0, rpm: 0.0, rpd: 0.0 };
    let handlers = IpRateLimitHandlers {
        on_denied: Arc::new(|_req, d| async move { ResponsePayload::new(429, json!({ "ip": d.ip, "window": d.window.as_str(), "retry": d.retry_after_seconds })) }.boxed()),
    };
    let mk = |ip: &str| Request::synthetic("GET", "/v1/models", vec![("x-forwarded-for", ip)], Bytes::new());
    for _ in 0..2 {
        let (res, _c) = Response::detached();
        assert!(run_ip_rate_limit_middleware(&mk("9.9.9.9"), &res, &store, &limits, &handlers).await);
    }
    let (res, captured) = Response::detached();
    assert!(!run_ip_rate_limit_middleware(&mk("9.9.9.9"), &res, &store, &limits, &handlers).await);
    let (status, headers, body) = captured.collect().await;
    assert_eq!(status, 429);
    assert!(headers.iter().any(|(k, _)| k == "Retry-After"));
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!((body["ip"].clone(), body["window"].clone()), (json!("9.9.9.9"), json!("rps")));
    let (res, _c) = Response::detached();
    assert!(run_ip_rate_limit_middleware(&mk("8.8.8.8"), &res, &store, &limits, &handlers).await);
}

#[tokio::test]
async fn auth_middleware_rejections() {
    let handlers = AuthHandlers {
        extract_api_key: Arc::new(|req: &Request| extract_bearer_token(req.header("authorization"))),
        on_missing_api_key: Arc::new(|_req| async { ResponsePayload::new(401, json!({ "error": "missing" })) }.boxed()),
        on_invalid_api_key: Arc::new(|_req, d| async move { ResponsePayload::new(d.status_code, json!({ "error": d.error, "key": d.api_key })) }.boxed()),
        on_internal_error: Arc::new(|_req, _e| async { ResponsePayload::new(500, json!({ "error": "internal" })) }.boxed()),
    };
    let run = |auth: Option<&'static str>| {
        let handlers = handlers.clone();
        async move {
            let headers = auth.map(|a| vec![("authorization", a)]).unwrap_or_default();
            let req = Request::synthetic("POST", "/v1/chat/completions", headers, Bytes::new());
            let (res, captured) = Response::detached();
            let ok = run_auth_middleware(&req, &res, &handlers).await;
            let (status, _, body) = captured.collect().await;
            (ok, status, serde_json::from_slice::<Value>(&body).unwrap(), req.api_key())
        }
    };
    let (ok, status, body, key) = run(None).await;
    assert_eq!((ok, status, body["error"].clone(), key), (false, 401, json!("missing"), None));
    let long = Box::leak(format!("Bearer {}", "k".repeat(600)).into_boxed_str());
    let (ok, status, body, _) = run(Some(long)).await;
    assert_eq!((ok, status, body["error"].clone()), (false, 401, json!("Invalid API key format.")));
    // Paths that read the keys store are covered by tests/user_auth_flow.rs (temp data dir).
}
