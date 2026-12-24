//! TS-vs-Rust parity: `parity_fixture.json` holds the inputs and the JSON lines that the
//! TypeScript `logError` / `logUniqueProviderError` wrote (run with bun, Redis disabled,
//! default secrets). Where a Rust security fix intentionally changes the output, the
//! expected value is patched below and the difference asserted explicitly.

use super::*;
use serde_json::{json, Value};

fn fixture() -> Value {
    serde_json::from_str(include_str!("parity_fixture.json")).unwrap()
}

fn instance_value(case: &Value) -> Value {
    let msg = case["msg"].as_str().unwrap();
    let stack = case["stack"].as_str().map(str::to_string).unwrap_or_else(|| format!("Error: {msg}\n    at handler (/app/routes/x.ts:10:5)"));
    let mut obj = Map::new();
    obj.insert("message".into(), json!(msg));
    obj.insert("stack".into(), json!(stack));
    for (k, v) in case["fields"].as_object().unwrap() {
        obj.insert(k.clone(), v.clone());
    }
    Value::Object(obj)
}

#[test]
fn log_entries_match_typescript() {
    let fx = fixture();
    let req = &fx["req"];
    let snapshot = RequestSnapshot {
        request_id: Some(req["requestId"].as_str().unwrap().into()),
        method: Some(req["method"].as_str().unwrap().into()),
        url: Some(req["url"].as_str().unwrap().into()),
        origin_ip: Some("10.0.0.1".into()), // ip '' -> x-forwarded-for
        api_key: Some(req["apiKey"].as_str().unwrap().into()),
    };
    let cases = fx["cases"].as_array().unwrap();
    let expected = fx["errors"].as_array().unwrap();
    assert_eq!(cases.len(), expected.len());
    for (i, (case, exp)) in cases.iter().zip(expected).enumerate() {
        let (shape, error) = if case["kind"] == "instance" {
            (ErrorShape::Instance, instance_value(case))
        } else {
            (ErrorShape::Plain, case["value"].clone())
        };
        let job = LogJob {
            timestamp: exp["timestamp"].as_str().unwrap().into(),
            shape,
            error,
            request: if case["req"] == json!(true) { Some(snapshot.clone()) } else { None },
        };
        let actual = Value::Object(build_error_log_entry(&job));
        let mut exp = exp.clone();
        if i == 3 {
            // Fix: the lower-cased Google key in the cause summary is redacted now.
            let leaked = "?key=aizasya1234567890abcdefghijk";
            for field in ["errorMessage", "errorStack"] {
                let s = exp[field].as_str().unwrap().to_string();
                assert!(s.contains(leaked), "TS leaked the key in {field}");
                exp[field] = json!(s.replace(leaked, "?key=[redacted-api-key]"));
            }
            let s = exp["errorDetails"]["lastProviderErrorSummary"].as_str().unwrap().to_string();
            exp["errorDetails"]["lastProviderErrorSummary"] = json!(s.replace(leaked, "?key=[redacted-api-key]"));
        }
        assert_eq!(actual, exp, "case {i}: {}", case);
    }
}

#[test]
fn unique_entries_and_fingerprints_match_typescript() {
    let fx = fixture();
    let inputs = fx["uniq"].as_array().unwrap();
    let expected = fx["unique"].as_array().unwrap();
    let mut exp_iter = expected.iter();
    for input in inputs {
        let ctx = ProviderErrorLogContext {
            provider: input["provider"].as_str().unwrap_or("").into(),
            operation: input["operation"].as_str().unwrap_or("").into(),
            model_id: input["modelId"].as_str().map(str::to_string),
            endpoint: input["endpoint"].as_str().map(str::to_string),
            latency_ms: input["latencyMs"].as_f64(),
            error: input["error"].clone(),
            extra: input["extra"].as_object().cloned(),
        };
        let Some((entry, payload)) = build_unique_entry(&ctx) else {
            assert_eq!(ctx.provider, "", "only the empty-provider case is skipped");
            continue;
        };
        let exp = exp_iter.next().unwrap();
        let mut exp_entry = exp.as_object().unwrap().clone();
        exp_entry.shift_remove("timestamp");
        let fp = exp_entry.shift_remove("fingerprint").unwrap();
        // Fix: `set-cookie` response headers are redacted now.
        if let Some(h) = exp_entry.get_mut("errorDetails").and_then(|d| d.get_mut("responseHeaders")) {
            if h.get("set-cookie").is_some() {
                h["set-cookie"] = json!("****");
            }
        }
        assert_eq!(Value::Object(entry), Value::Object(exp_entry), "entry for {}", input["provider"]);
        assert_eq!(json!(fingerprint_for_payload_blocking(&payload)), fp, "fingerprint for {}", input["provider"]);
    }
    assert!(exp_iter.next().is_none());
}

#[test]
fn canonicalize_reproduces_typescript_lines() {
    // The TS-written unique lines are already canonical: re-canonicalizing yields the same
    // JSON (this is what the startup compaction relies on to keep the file stable).
    for line in fixture()["unique"].as_array().unwrap() {
        let canonical = canonicalize_unique_entry_blocking(line).unwrap();
        assert_eq!(js_json_stringify(&Value::Object(canonical)), js_json_stringify(line));
    }
}

#[test]
fn extra_redactions() {
    let s = sanitize_provider_error_text(
        "GET https://x.example/v1?key=abc123&token=zzz. Bearer eyJhbGciOiJIUzI1NiJ9.payload xai-ABCDEFGHIJKLMNOPQRSTUVWX gsk_ABCDEFGHIJKLMNOPQRSTUVWX aizasyabcdefghijklmnop123",
    );
    assert_eq!(
        s,
        "GET https://x.example/v1?key=[redacted]&token=[redacted]. Bearer [redacted] [redacted-api-key] [redacted-api-key] [redacted-api-key]"
    );
    let d = sanitize_details(json!({"Cookie": "session=abc; theme=dark", "password": 5, "x-goog-api-key": "AIzaSy00000000000000000"}).as_object().unwrap());
    assert_eq!(Value::Object(d), json!({"Cookie": "sess...dark", "password": "[redacted]", "x-goog-api-key": "AIza...0000"}));
    assert_eq!(one_line("a\nb\r\nc"), "a\\nb\\r\\nc");
    // Redaction is idempotent (summaries are sanitized again when the entry is built).
    assert_eq!(sanitize_provider_error_text(&s), s);
}

#[test]
fn deep_nesting_is_capped() {
    let mut v = json!("leaf");
    for _ in 0..200 {
        v = json!({ "n": v });
    }
    let out = sanitize_details(v.as_object().unwrap());
    let text = js_json_stringify(&Value::Object(out));
    assert!(text.contains("[depth limit]"));
}

#[test]
fn non_string_message_does_not_throw() {
    let job = LogJob { timestamp: "t".into(), shape: ErrorShape::Plain, error: json!({"error": {"code": 1}}), request: None };
    let entry = build_error_log_entry(&job);
    assert_eq!(entry["errorMessage"], json!("{\"code\":1}"));
}

#[tokio::test]
async fn writes_through_background_worker() {
    // Point the (lazily initialized) log directory at a temp dir unless already set.
    if std::env::var("ANYGPT_LOG_DIR").is_err() {
        std::env::set_var("ANYGPT_LOG_DIR", std::env::temp_dir().join("anygpt-error-logger-test"));
    }
    log_error(&json!({"message": "worker test entry"}), None);
    log_anyhow_error(&anyhow::anyhow!("inner").context("outer"), None);
    flush_error_logs().await;
    let text = std::fs::read_to_string(&*ERROR_LOG_FILE_PATH).unwrap_or_default();
    assert!(text.contains("worker test entry"));
    assert!(text.contains("caused by: inner"));
}

/// Throughput check (release): `cargo test --release --lib -- --ignored --nocapture hot_path_throughput`
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn hot_path_throughput() {
    if std::env::var("ANYGPT_LOG_DIR").is_err() {
        std::env::set_var("ANYGPT_LOG_DIR", std::env::temp_dir().join("anygpt-error-logger-bench"));
    }
    let err = json!({
        "message": "Failed to process request: Last error: Request failed with status code 429 (sk-proj-ABCDEFGHIJKLMNOPQRSTUVWX)",
        "modelId": "gpt-4o", "attemptedProviders": ["openai-1", "openrouter-2"],
        "lastProviderError": "You exceeded your current quota, please check your plan and billing details."
    });
    let n = 4000;
    let t = std::time::Instant::now();
    for _ in 0..n {
        log_error_instance(&err, None);
    }
    let enqueue = t.elapsed();
    flush_error_logs().await;
    let total = t.elapsed();
    let c = std::time::Instant::now();
    let mut hits = 0;
    for _ in 0..n {
        hits += crate::modules::error_classification::is_rate_limit_or_quota_error(&err) as usize;
        hits += crate::modules::error_classification::is_tool_unsupported_error(&err) as usize;
        hits += crate::modules::error_classification::is_invalid_provider_credential_error(&err) as usize;
    }
    let classify = c.elapsed();
    println!(
        "log_error enqueue: {:.2} us/call; drained {n} entries in {:?} ({:.0}/s); dropped {}; 3 classifiers: {:.2} us/call ({hits})",
        enqueue.as_secs_f64() * 1e6 / n as f64,
        total,
        n as f64 / total.as_secs_f64(),
        dropped_error_log_count(),
        classify.as_secs_f64() * 1e6 / n as f64,
    );
}
