//! Parity tests against the TS module run under bun (`parity-scripts/pricing_fixture.ts`,
//! `refresh_scenario.py` + `refresh_run.ts`, `live_counts_fixture.ts`).

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use super::*;

fn api_dir() -> PathBuf {
    // `<crate>/../api` is the TS app (symlinked next to worker copies).
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("api")
}

fn pricing_source(log_dir: &Path) -> PricingSource {
    PricingSource::new(ModelUpdaterPaths::new(api_dir(), log_dir))
}

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/modules/model_updater/refresh_fixture")
}

fn read_json(p: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

#[test]
fn dynamic_pricing_matches_ts_for_every_known_model() {
    let fx: Value = serde_json::from_str(include_str!("pricing_fixture.json")).unwrap();
    let counts: Vec<i64> = fx["counts"].as_array().unwrap().iter().map(|c| c.as_i64().unwrap()).collect();
    let tmp = tempfile::tempdir().unwrap();
    let source = pricing_source(tmp.path());
    let mut checked = 0;
    for (id, expected) in fx["results"].as_object().unwrap() {
        for (i, count) in counts.iter().enumerate() {
            let got = calculate_dynamic_pricing_with(&source, id, *count as f64).unwrap_or(Value::Null);
            assert_eq!(js_json_stringify(&got), js_json_stringify(&expected[i]), "model {id} providers {count}");
            checked += 1;
        }
    }
    assert!(checked > 9000, "checked {checked}");
}

#[test]
fn live_provider_counts_match_ts() {
    let fx: Value = serde_json::from_str(include_str!("live_counts_fixture.json")).unwrap();
    let providers = read_json(&fixture_dir().join("input/providers.json"));
    let models = read_json(&fixture_dir().join("input/models.json"));
    let tmp = tempfile::tempdir().unwrap();
    let source = pricing_source(tmp.path());
    for (now, expected) in fx.as_object().unwrap() {
        let got = apply_live_provider_counts_with(&source, &models, &providers, now.parse().unwrap());
        assert_eq!(js_json_stringify(&got), js_json_stringify(expected), "now={now}");
    }
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn scenario() -> (tempfile::TempDir, DataManager, PricingSource) {
    let tmp = tempfile::tempdir().unwrap();
    copy_dir(&fixture_dir().join("input"), tmp.path());
    let dm = DataManager::new_with_paths(tmp.path().join("providers.json"), tmp.path().join("keys.json"), tmp.path().join("models.json"));
    let source = pricing_source(&tmp.path().join("logs"));
    (tmp, dm, source)
}

fn strip_created_of_new(models: &Value, original: &Value) -> Value {
    let original_ids: Vec<String> = original["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap().to_string()).collect();
    let mut models = models.clone();
    for m in models["data"].as_array_mut().unwrap() {
        if !original_ids.contains(&m["id"].as_str().unwrap().to_string()) {
            assert!(m["created"].as_i64().unwrap() > 1_700_000_000_000);
            m["created"] = json!("<now>");
        }
    }
    models
}

#[tokio::test]
async fn refresh_matches_ts_and_is_idempotent() {
    let (tmp, dm, source) = scenario();
    let opts = RefreshOptions { notify_probes: false, force: true };
    let outcome = refresh_provider_counts_in_models_file_with(&dm, &source, opts).await;
    assert!(outcome.changes_made);
    assert_eq!(outcome.total_models, 22);
    dm.flush_pending_writes().await;

    let original = read_json(&fixture_dir().join("input/models.json"));
    let expected = strip_created_of_new(&read_json(&fixture_dir().join("expected/models.json")), &original);
    let got = strip_created_of_new(&read_json(&tmp.path().join("models.json")), &original);
    // Same content and same key order as the file the TS wrote.
    assert_eq!(js_json_stringify(&got), js_json_stringify(&expected));
    assert_eq!(read_json(&tmp.path().join("logs/model-capabilities.json")), read_json(&fixture_dir().join("expected/model-capabilities.json")));
    assert_eq!(
        js_json_stringify(&read_json(&tmp.path().join("logs/model-pricing.json"))),
        js_json_stringify(&read_json(&fixture_dir().join("expected/model-pricing.json")))
    );
    // No temp files left behind by the atomic writes.
    let leftovers: Vec<_> = std::fs::read_dir(tmp.path().join("logs")).unwrap().filter_map(|e| e.ok()).filter(|e| e.file_name().to_string_lossy().contains(".tmp-")).collect();
    assert!(leftovers.is_empty());

    // Second run: nothing to change, file untouched.
    let before = std::fs::read_to_string(tmp.path().join("models.json")).unwrap();
    let again = refresh_provider_counts_in_models_file_with(&dm, &source, opts).await;
    assert!(!again.changes_made);
    assert_eq!(std::fs::read_to_string(tmp.path().join("models.json")).unwrap(), before);
    // Models without capabilities and without probe history are reported for probing.
    assert!(again.models_needing_probe.contains(&"new-model-x".to_string()));
    assert!(!again.models_needing_probe.contains(&"claude-new".to_string()));
}

#[tokio::test]
async fn concurrent_refreshes_do_not_corrupt_models_file() {
    let (tmp, dm, source) = scenario();
    let opts = RefreshOptions { notify_probes: false, force: true };
    let runs = (0..6).map(|_| refresh_provider_counts_in_models_file_with(&dm, &source, opts));
    let outcomes = futures::future::join_all(runs).await;
    assert_eq!(outcomes.iter().filter(|o| o.changes_made).count(), 1, "exactly one run changes the file");
    dm.flush_pending_writes().await;
    let got = read_json(&tmp.path().join("models.json"));
    assert_eq!(got["data"].as_array().unwrap().len(), 22);
}

#[tokio::test]
async fn bad_providers_are_skipped_and_throughput_is_measured() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(
        tmp.path().join("providers.json"),
        r#"[null, 5, {"id":"p","models":{"gpt-4o":{"avg_token_speed":80}}}, {"id":"q","models":{"gpt-4o":{"token_generation_speed":50}, "x":{"avg_token_speed":40}}}, {"id":"r","models":{"gpt-4o":{"token_generation_speed":120}}}]"#,
    )
    .unwrap();
    std::fs::write(tmp.path().join("models.json"), r#"{"object":"list","data":[{"id":"gpt-4o","throughput":50}]}"#).unwrap();
    let dm = DataManager::new_with_paths(tmp.path().join("providers.json"), tmp.path().join("keys.json"), tmp.path().join("models.json"));
    let source = pricing_source(&tmp.path().join("logs"));
    let outcome = refresh_provider_counts_in_models_file_with(&dm, &source, RefreshOptions { notify_probes: false, force: true }).await;
    assert!(outcome.changes_made);
    dm.flush_pending_writes().await;
    let models = read_json(&tmp.path().join("models.json"));
    let by_id = |id: &str| models["data"].as_array().unwrap().iter().find(|m| m["id"] == id).cloned().unwrap();
    // Throughput is measured from enabled providers (median of 80 and 120; the
    // sentinel 50 is ignored). The TS never collected these samples.
    assert_eq!(by_id("gpt-4o")["throughput"], 100);
    assert_eq!(by_id("x")["throughput"], 40);
    assert_eq!(by_id("gpt-4o")["providers"], 3);
}

#[test]
fn helpers() {
    assert_eq!(math_round(0.49999999999999994), 0.0);
    assert_eq!(math_round(2.5), 3.0);
    assert_eq!(math_round(-2.5), -2.0);
    assert_eq!(round_to(0.0000125, 6), 0.000013);
    assert_eq!(parse_float(" 1.5e-7abc"), 1.5e-7);
    assert!(parse_float("abc").is_nan());
    assert_eq!(parse_float("-1"), -1.0);
    assert_eq!(
        build_pricing_candidates("openai/gpt-5.1-chat-latest-2025-01-01"),
        vec![
            "openai/gpt-5.1-chat-latest-2025-01-01",
            "gpt-5.1-chat-latest-2025-01-01",
            "gpt-5.1-chat-latest",
            "openai/gpt-5.1-chat-latest",
            "gpt-5-chat-latest",
            "openai/gpt-5-chat-latest",
            "gpt-5",
            "openai/gpt-5"
        ]
    );
    for (id, owner) in [
        ("openai/gpt-4o", "openai"),
        ("weird/x", "weird"),
        ("o3-mini", "openai"),
        ("claude-3", "anthropic"),
        ("command-r", "cohere"),
        ("sora", "openai"),
        ("x", "unknown"),
        ("aqa", "google"),
        ("a/b", "unknown"),
    ] {
        assert_eq!(guess_owned_by(id), owner, "{id}");
    }
    assert!(is_availability_constraint_reason("Image generation unavailable in provider region"));
    assert!(is_availability_constraint_reason("blocked: no access"));
    assert!(!is_availability_constraint_reason("noaccess"));
    assert!(!is_availability_constraint_reason("all good"));
}

#[test]
fn caches_are_bounded() {
    let mut cache: IndexMap<String, Vec<String>> = (0..10).map(|i| (format!("m{i}"), vec![])).collect();
    let live: HashSet<String> = ["m0", "m1", "m2", "m9"].iter().map(|s| s.to_string()).collect();
    cap_cache(&mut cache, &live, 5);
    assert_eq!(cache.keys().cloned().collect::<Vec<_>>(), vec!["m0", "m1", "m2", "m8", "m9"]);
    cap_cache(&mut cache, &live, 2);
    assert_eq!(cache.len(), 2);
}

struct RedisServer(std::process::Child);
impl Drop for RedisServer {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

async fn start_redis() -> Option<(RedisServer, Arc<crate::modules::db::Redis>)> {
    use std::time::Duration;
    let port = std::net::TcpListener::bind("127.0.0.1:0").ok()?.local_addr().ok()?.port();
    let child = std::process::Command::new("/usr/bin/redis-server")
        .args(["--port", &port.to_string(), "--bind", "127.0.0.1", "--save", "", "--appendonly", "no"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let server = RedisServer(child);
    let client = crate::modules::db::Redis::new(&format!("redis://127.0.0.1:{port}/0")).ok()?;
    for _ in 0..50 {
        if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    client.spawn_connect();
    client.wait_ready(Duration::from_secs(5)).await.ok()?;
    Some((server, client))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn refresh_through_redis_matches_filesystem_result() {
    let Some((_server, redis)) = start_redis().await else {
        eprintln!("redis-server unavailable; skipping");
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    copy_dir(&fixture_dir().join("input"), tmp.path());
    let cfg = crate::modules::data_manager::DataManagerConfig::with_files(
        tmp.path().join("providers.json"),
        tmp.path().join("keys.json"),
        tmp.path().join("models.json"),
    );
    let dm = DataManager::new(cfg, Some(redis.clone()));
    let source = pricing_source(&tmp.path().join("logs"));
    let opts = RefreshOptions { notify_probes: false, force: true };
    // Redis starts empty: the sync must build on the file data, not on an empty list.
    let outcome = refresh_provider_counts_in_models_file_with(&dm, &source, opts).await;
    assert!(outcome.changes_made);
    assert_eq!(outcome.total_models, 22);
    let raw = redis.hget("api:data", "m").await.unwrap().expect("models in redis");
    let in_redis: Value = serde_json::from_str(&raw).unwrap();
    let original = read_json(&fixture_dir().join("input/models.json"));
    let expected = strip_created_of_new(&read_json(&fixture_dir().join("expected/models.json")), &original);
    assert_eq!(js_json_stringify(&strip_created_of_new(&in_redis, &original)), js_json_stringify(&expected));
    let again = refresh_provider_counts_in_models_file_with(&dm, &source, opts).await;
    assert!(!again.changes_made);
}

/// `cargo test --release --lib model_updater::tests::bench -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_pricing_and_live_counts() {
    let tmp = tempfile::tempdir().unwrap();
    let source = pricing_source(tmp.path());
    let fx: Value = serde_json::from_str(include_str!("pricing_fixture.json")).unwrap();
    let ids: Vec<&String> = fx["results"].as_object().unwrap().keys().collect();
    let t = std::time::Instant::now();
    let _ = is_availability_constraint_reason("warm up");
    println!("regex compile+first match: {:?}", t.elapsed());
    let t = std::time::Instant::now();
    let mut n = 0;
    for _ in 0..10 {
        for id in &ids {
            n += calculate_dynamic_pricing_with(&source, id, 3.0).is_some() as usize;
        }
    }
    println!("calculate_dynamic_pricing: {} calls in {:?}", ids.len() * 10, t.elapsed());
    // 300 providers x 200 models each, listing 2000 models.
    let providers: Vec<Value> = (0..300)
        .map(|p| {
            let models: serde_json::Map<String, Value> = (0..200)
                .map(|m| (format!("model-{}", (p * 7 + m) % 2000), json!({"reason": if m % 13 == 0 { "image generation unavailable in country" } else { "" }})))
                .collect();
            json!({"id": format!("openai-{p}"), "lastError": "429 Too Many Requests", "lastErrorAt": now_ms(), "models": models})
        })
        .collect();
    let models = json!({"object": "list", "data": (0..2000).map(|i| json!({"id": format!("model-{i}")})).collect::<Vec<_>>()});
    let providers = Value::Array(providers);
    let t = std::time::Instant::now();
    for _ in 0..5 {
        let _ = apply_live_provider_counts_with(&source, &models, &providers, now_ms());
    }
    println!("applyLiveProviderCounts (60k provider-models, 2k listed): {:?} per call ({n})", t.elapsed() / 5);
    let t = std::time::Instant::now();
    let scan = scan_providers(providers.as_array().unwrap(), now_ms() as f64);
    println!("refresh provider scan: {:?} ({} available)", t.elapsed(), scan.available.len());
}
