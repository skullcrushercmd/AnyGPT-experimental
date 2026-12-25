//! Tests for the data manager. The `oracle_*` tests compare against outputs produced by
//! the TypeScript implementation itself (`testdata/expected_*.json`, generated with Bun
//! by calling the private methods of `dataManager` on `testdata/cases.json` with the
//! clock pinned to `cases.now`).

use super::keys::{merge_key_records, merge_keys_data, normalize_keys_schema};
use super::providers::{merge_providers_data, merge_response_times, normalize_provider_data};
use super::*;

use std::sync::atomic::{AtomicBool, AtomicUsize};

const CASES: &str = include_str!("testdata/cases.json");
const EXPECTED_REDIS: &str = include_str!("testdata/expected_redis.json");
const EXPECTED_FS: &str = include_str!("testdata/expected_filesystem.json");

fn cases() -> Value {
    serde_json::from_str(CASES).expect("cases.json")
}

fn opt(v: &Value) -> Option<&Value> {
    if v.is_null() {
        None
    } else {
        Some(v)
    }
}

fn assert_same(label: &str, got: &Value, want: &Value) {
    // Compare serialized text so key order counts too.
    assert_eq!(compact(got), compact(want), "{label}");
}

#[test]
fn oracle_merge_key_records() {
    let c = cases();
    let want: Value = serde_json::from_str(EXPECTED_REDIS).unwrap();
    for (i, pair) in c["mergeKeyRecords"].as_array().unwrap().iter().enumerate() {
        let got = merge_key_records(opt(&pair[0]), opt(&pair[1]));
        assert_same(&format!("mergeKeyRecords[{i}]"), &got, &want["mergeKeyRecords"][i]);
    }
}

#[test]
fn oracle_merge_keys_data() {
    let c = cases();
    let now = c["now"].as_str().unwrap();
    let want: Value = serde_json::from_str(EXPECTED_REDIS).unwrap();
    for (i, pair) in c["mergeKeysData"].as_array().unwrap().iter().enumerate() {
        let got = merge_keys_data(&pair[0], &pair[1], now);
        assert_same(&format!("mergeKeysData[{i}]"), &got, &want["mergeKeysData"][i]);
    }
}

#[test]
fn oracle_normalize_keys_schema() {
    let c = cases();
    let now = c["now"].as_str().unwrap();
    let want: Value = serde_json::from_str(EXPECTED_REDIS).unwrap();
    for (i, input) in c["normalizeKeysSchema"].as_array().unwrap().iter().enumerate() {
        let (normalized, changed) = normalize_keys_schema(input, now);
        let expected = &want["normalizeKeysSchema"][i];
        assert_same(&format!("normalizeKeysSchema[{i}].normalized"), &normalized, &expected["normalized"]);
        assert_eq!(Value::Bool(changed), expected["changed"], "normalizeKeysSchema[{i}].changed");
    }
}

#[test]
fn oracle_normalize_provider_data() {
    let c = cases();
    let want: Value = serde_json::from_str(EXPECTED_REDIS).unwrap();
    for (i, pair) in c["normalizeProviderData"].as_array().unwrap().iter().enumerate() {
        let got = normalize_provider_data(opt(&pair[0]), pair[1].as_str().unwrap()).to_value();
        assert_same(&format!("normalizeProviderData[{i}]"), &got, &want["normalizeProviderData"][i]);
    }
}

#[test]
fn oracle_merge_response_times() {
    let c = cases();
    let want: Value = serde_json::from_str(EXPECTED_REDIS).unwrap();
    for (i, pair) in c["mergeResponseTimes"].as_array().unwrap().iter().enumerate() {
        let got = Value::Array(merge_response_times(pair[0].as_array().unwrap(), pair[1].as_array().unwrap()));
        assert_same(&format!("mergeResponseTimes[{i}]"), &got, &want["mergeResponseTimes"][i]);
    }
}

#[test]
fn oracle_merge_providers_data_both_preferences() {
    let c = cases();
    for (expected, prefer_redis) in [(EXPECTED_REDIS, true), (EXPECTED_FS, false)] {
        let want: Value = serde_json::from_str(expected).unwrap();
        for (i, pair) in c["mergeProvidersData"].as_array().unwrap().iter().enumerate() {
            let got = Value::Array(merge_providers_data(&pair[0], &pair[1], prefer_redis));
            assert_same(&format!("mergeProvidersData[{i}] prefer_redis={prefer_redis}"), &got, &want["mergeProvidersData"][i]);
        }
    }
}

#[test]
fn merge_providers_keeps_unknown_fields_redis_first() {
    let redis = json!([{ "id": "p", "type": "openai", "native_protocol": null,
        "models": { "m": { "rate_limit_requests": 100, "rate_limit_window_ms": null } } }]);
    let fs = json!([{ "id": "p", "type": "old", "native_protocol": "responses", "provider": "x",
        "models": { "m": { "rate_limit_requests": 5, "rate_limit_window_ms": 60000 } } }]);
    let merged = merge_providers_data(&redis, &fs, true);
    let p = &merged[0];
    assert_eq!(p["type"], "openai");
    assert_eq!(p["native_protocol"], "responses");
    assert_eq!(p["provider"], "x");
    assert_eq!(p["models"]["m"]["rate_limit_requests"], 100);
    assert_eq!(p["models"]["m"]["rate_limit_window_ms"], 60000);
}

#[test]
fn merge_providers_keeps_disabled_reason_from_preferred_source() {
    // Latest error is on the filesystem side (no reason), Redis is preferred and has one.
    let redis = json!([{ "id": "p", "disabled": true, "disabled_reason": "quota", "lastErrorAt": 10 }]);
    let fs = json!([{ "id": "p", "disabled": false, "lastErrorAt": 20, "lastError": "boom" }]);
    let merged = merge_providers_data(&redis, &fs, true);
    assert_eq!(merged[0]["disabled"], true);
    assert_eq!(merged[0]["disabled_reason"], "quota");
    assert_eq!(merged[0]["lastError"], "boom");
    assert_eq!(merged[0]["lastErrorAt"], 20);
}

#[test]
fn merge_providers_tolerates_non_array_input() {
    let merged = merge_providers_data(&json!({ "id": "x" }), &json!([{ "id": "y" }]), true);
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0]["id"], "y");
}

// ----------------------------------------------------------------- integration

fn test_config(dir: &Path) -> DataManagerConfig {
    let mut cfg = DataManagerConfig::with_files(dir.join("providers.json"), dir.join("keys.json"), dir.join("models.json"));
    cfg.tmp_dir = dir.join(".tmp");
    cfg.key_preservation_dir = dir.join("key-preservation");
    cfg.key_preservation_mirror = cfg.key_preservation_dir.join("keys.preserved.json");
    cfg.key_snapshot_dir = cfg.key_preservation_dir.join("snapshots");
    cfg.key_snapshot_interval_ms = 300_000;
    cfg.key_snapshot_max_files = 288;
    cfg.allow_destructive_key_sync = false;
    cfg.source_preference = SourcePreference::Redis;
    cfg.cache_ttl_ms = 0;
    cfg.keys_fs_sync_interval_ms = 50;
    cfg.providers_fs_sync_interval_ms = 50;
    cfg.redis_read_timeout_ms = 750;
    cfg.keys_redis_read_timeout_ms = 750;
    cfg.redis_failure_cooldown_ms = 3000;
    cfg
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn filesystem_load_save_update() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = test_config(dir.path());
    let dm = DataManager::new(cfg.clone(), None);
    assert!(dm.is_ready());

    // Defaults: empty providers are never written; models default is persisted.
    assert_eq!(*dm.load(DataType::Providers).await, json!([]));
    assert!(!cfg.providers_file.exists());
    assert_eq!(*dm.load(DataType::Models).await, json!({ "object": "list", "data": [] }));
    assert_eq!(read_json(&cfg.models_file), json!({ "object": "list", "data": [] }));

    // Providers: debounced write, visible to loads before the flush.
    let providers = json!([{ "id": "p1", "apiKey": "k", "provider_url": "https://p1", "models": {} }]);
    dm.save(DataType::Providers, providers.clone()).await.unwrap();
    assert_eq!(*dm.load(DataType::Providers).await, providers);
    dm.flush_pending_writes().await;
    assert_eq!(read_json(&cfg.providers_file), providers);
    // Refuses to overwrite with an empty list.
    dm.save(DataType::Providers, json!([])).await.unwrap();
    dm.flush_pending_writes().await;
    assert_eq!(read_json(&cfg.providers_file), providers);

    // Keys: normalized on save, mirrored to the preservation file.
    dm.save(DataType::Keys, json!({ "key-a": { "userId": "a", "tokenUsage": 5, "requestCount": 1 } })).await.unwrap();
    let keys = dm.load(DataType::Keys).await;
    assert_eq!(keys["key-a"]["role"], "user");
    assert_eq!(keys["key-a"]["tier"], "free");
    assert_eq!(keys["key-a"]["paidTokenUsage"], 5);
    dm.flush_pending_writes().await;
    assert_eq!(read_json(&cfg.keys_file)["key-a"]["userId"], "a");
    assert_eq!(read_json(&cfg.key_preservation_mirror)["key-a"]["userId"], "a");

    // Key preservation: dropping a key restores it (and forces a snapshot).
    dm.save(DataType::Keys, json!({ "key-b": { "userId": "b", "tokenUsage": 1, "requestCount": 1 } })).await.unwrap();
    dm.flush_pending_writes().await;
    let on_disk = read_json(&cfg.keys_file);
    assert!(on_disk.get("key-a").is_some() && on_disk.get("key-b").is_some());
    let snapshots: Vec<_> = std::fs::read_dir(&cfg.key_snapshot_dir).unwrap().collect();
    assert!(!snapshots.is_empty());

    // Concurrent filesystem-path updates don't lose writes.
    let mut handles = Vec::new();
    for _ in 0..40 {
        let dm = dm.clone();
        handles.push(tokio::spawn(async move {
            dm.update_with_lock(
                DataType::Keys,
                |mut keys| async move {
                    let n = keys["key-a"]["tokenUsage"].as_i64().unwrap_or(0);
                    keys["key-a"]["tokenUsage"] = json!(n + 1);
                    Ok(keys)
                },
                3,
            )
            .await
            .unwrap()
        }));
    }
    for h in handles {
        h.await.unwrap();
    }
    assert_eq!(dm.load(DataType::Keys).await["key-a"]["tokenUsage"], 45);
    dm.flush_pending_writes().await;
    assert_eq!(read_json(&cfg.keys_file)["key-a"]["tokenUsage"], 45);

    // The updater's error comes back after a single call.
    let calls = Arc::new(AtomicUsize::new(0));
    let c2 = calls.clone();
    let err = dm
        .update_with_lock(
            DataType::Keys,
            move |_| {
                c2.fetch_add(1, Ordering::SeqCst);
                async { anyhow::bail!("User not found") }
            },
            3,
        )
        .await
        .unwrap_err();
    assert_eq!(err.to_string(), "User not found");
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // read_file
    assert!(dm.read_file(dir.path().join("missing.json").to_str().unwrap()).is_err());
    assert!(dm.read_file(cfg.models_file.to_str().unwrap()).unwrap().contains("\"list\""));
    assert_eq!(dm.file_path(DataType::Keys), cfg.keys_file);
}

#[tokio::test]
async fn cache_returns_shared_value_until_ttl() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config(dir.path());
    cfg.cache_ttl_ms = 60_000;
    std::fs::write(&cfg.models_file, r#"{"object":"list","data":[{"id":"m1"}]}"#).unwrap();
    let dm = DataManager::new(cfg.clone(), None);
    let a = dm.load(DataType::Models).await;
    // A change on disk isn't seen while the cache is fresh...
    std::fs::write(&cfg.models_file, r#"{"object":"list","data":[]}"#).unwrap();
    let b = dm.load(DataType::Models).await;
    assert!(Arc::ptr_eq(&a, &b));
    // ...but our own saves are.
    dm.save(DataType::Models, json!({ "object": "list", "data": [{ "id": "m2" }] })).await.unwrap();
    assert_eq!(dm.load(DataType::Models).await["data"][0]["id"], "m2");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_loads_share_one_read() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = test_config(dir.path());
    std::fs::write(&cfg.models_file, r#"{"object":"list","data":[{"id":"m1"}]}"#).unwrap();
    let dm = DataManager::new(cfg, None);
    let results = futures::future::join_all((0..16).map(|_| dm.load(DataType::Models))).await;
    assert!(results.iter().all(|r| r["data"][0]["id"] == "m1"));
    assert!(results.windows(2).all(|w| Arc::ptr_eq(&w[0], &w[1])));
}

#[tokio::test]
async fn invalid_keys_file_is_backed_up() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = test_config(dir.path());
    std::fs::write(&cfg.keys_file, "{ not json").unwrap();
    let dm = DataManager::new(cfg.clone(), None);
    assert_eq!(*dm.load(DataType::Keys).await, json!({}));
    let backups: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with("keys.json.invalid-"))
        .collect();
    assert_eq!(backups.len(), 1, "exactly one backup of the same invalid file");
    assert_eq!(std::fs::read_to_string(backups[0].path()).unwrap(), "{ not json");
}

#[tokio::test]
async fn snapshots_are_pruned() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config(dir.path());
    cfg.key_snapshot_max_files = 2;
    cfg.keys_fs_sync_interval_ms = 0;
    std::fs::create_dir_all(&cfg.key_snapshot_dir).unwrap();
    for i in 0..5 {
        std::fs::write(cfg.key_snapshot_dir.join(format!("keys-2020010{i}T000000000Z.json")), "{}").unwrap();
    }
    std::fs::write(cfg.key_snapshot_dir.join("unrelated.txt"), "x").unwrap();
    let dm = DataManager::new(cfg.clone(), None);
    dm.save(DataType::Keys, json!({ "k": { "userId": "k" } })).await.unwrap();
    let mut names: Vec<String> = std::fs::read_dir(&cfg.key_snapshot_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names.len(), 3, "{names:?}");
    assert!(names.contains(&"unrelated.txt".to_string()));
    assert!(names.contains(&"keys-20200104T000000000Z.json".to_string()));
    assert!(!names.contains(&"keys-20200103T000000000Z.json".to_string()));
    // keys.json written directly when the debounce is 0.
    assert_eq!(read_json(&cfg.keys_file)["k"]["userId"], "k");
}

#[tokio::test]
async fn filesystem_preference_and_sync_without_redis() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config(dir.path());
    cfg.source_preference = SourcePreference::Filesystem;
    std::fs::write(&cfg.providers_file, r#"[{"id":"b","type":"openai"},{"id":"a","models":{"m":{"errors":2}}}]"#).unwrap();
    std::fs::write(&cfg.keys_file, r#"{"k":{"userId":"k","tokenUsage":3}}"#).unwrap();
    let dm = DataManager::new(cfg.clone(), None);
    dm.sync_providers_between_redis_and_filesystem().await;
    let on_disk = read_json(&cfg.providers_file);
    assert_eq!(on_disk[0]["id"], "a");
    assert_eq!(on_disk[1]["type"], "openai");
    assert_eq!(on_disk[0]["models"]["m"]["token_generation_speed"], 50);
    dm.sync_keys_between_redis_and_filesystem().await;
    let keys = read_json(&cfg.keys_file);
    assert_eq!(keys["k"]["paidTokenUsage"], 3);
    assert_eq!(dm.load(DataType::Keys).await["k"]["tokenUsage"], 3);

    // An empty providers sync writes nothing.
    std::fs::write(&cfg.providers_file, "[]").unwrap();
    dm.sync_providers_between_redis_and_filesystem().await;
    assert_eq!(std::fs::read_to_string(&cfg.providers_file).unwrap(), "[]");

    // Redis-only entry points are no-ops without Redis.
    dm.run_startup_redis_migration().await;
    dm.wait_for_redis_ready_and_backfill().await;
}

// ------------------------------------------------------------------- redis

struct RedisServer {
    child: std::process::Child,
    port: u16,
    _dir: tempfile::TempDir,
}

impl Drop for RedisServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn start_redis_on(port: u16) -> Option<RedisServer> {
    let dir = tempfile::tempdir().ok()?;
    let child = std::process::Command::new("/usr/bin/redis-server")
        .args(["--port", &port.to_string(), "--bind", "127.0.0.1", "--save", "", "--appendonly", "no", "--dir"])
        .arg(dir.path())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let mut server = RedisServer { child, port, _dir: dir };
    for _ in 0..100 {
        if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return Some(server);
        }
        if let Ok(Some(_)) = server.child.try_wait() {
            return None;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    None
}

async fn connect(port: u16) -> Arc<Redis> {
    let r = Redis::new(&format!("redis://127.0.0.1:{port}/0")).unwrap();
    r.spawn_connect();
    r
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn redis_primary_paths() {
    let Some(server) = start_redis_on(free_port()) else {
        eprintln!("redis-server unavailable; skipping");
        return;
    };
    let redis = connect(server.port).await;
    redis.wait_ready(Duration::from_secs(10)).await.unwrap();

    let dir = tempfile::tempdir().unwrap();
    let cfg = test_config(dir.path());

    // Legacy keys get migrated at startup.
    redis.set("api:providers_data", r#"[{"id":"legacy","models":{}}]"#, &[]).await.unwrap();
    let dm = DataManager::new(cfg.clone(), Some(redis.clone()));
    dm.run_startup_redis_migration().await;
    assert_eq!(redis.hget("api:data", "__legacy_migrated_v1").await.unwrap().as_deref(), Some("1"));
    assert!(redis.get("api:providers_data").await.unwrap().is_none());
    assert_eq!(dm.load(DataType::Providers).await[0]["id"], "legacy");

    // Legacy key found at load time moves into the hash.
    redis.set("api:models_data", r#"{"object":"list","data":[{"id":"gpt"}]}"#, &[]).await.unwrap();
    assert_eq!(dm.load(DataType::Models).await["data"][0]["id"], "gpt");
    assert!(redis.hget("api:data", "m").await.unwrap().is_some());
    assert!(redis.get("api:models_data").await.unwrap().is_none());
    // ...and was mirrored to models.json.
    assert_eq!(read_json(&cfg.models_file)["data"][0]["id"], "gpt");

    // save writes both stores.
    dm.save(DataType::Models, json!({ "object": "list", "data": [{ "id": "claude" }] })).await.unwrap();
    let stored: Value = serde_json::from_str(&redis.hget("api:data", "m").await.unwrap().unwrap()).unwrap();
    assert_eq!(stored["data"][0]["id"], "claude");
    assert_eq!(read_json(&cfg.models_file)["data"][0]["id"], "claude");

    // WATCH/MULTI updates from two independent managers (like two processes) don't
    // lose increments.
    dm.save(DataType::Keys, json!({ "k": { "userId": "k", "tokenUsage": 0, "requestCount": 0 } })).await.unwrap();
    let dm2 = DataManager::new(cfg.clone(), Some(redis.clone()));
    let mut handles = Vec::new();
    for i in 0..30 {
        let dm = if i % 2 == 0 { dm.clone() } else { dm2.clone() };
        handles.push(tokio::spawn(async move {
            dm.update_with_lock(
                DataType::Keys,
                |mut keys| async move {
                    let n = keys["k"]["tokenUsage"].as_i64().unwrap_or(0);
                    keys["k"]["tokenUsage"] = json!(n + 1);
                    Ok(keys)
                },
                50,
            )
            .await
            .unwrap()
        }));
    }
    for h in handles {
        h.await.unwrap();
    }
    let stored: Value = serde_json::from_str(&redis.hget("api:data", "k").await.unwrap().unwrap()).unwrap();
    assert_eq!(stored["k"]["tokenUsage"], 30);
    assert_eq!(dm.load(DataType::Keys).await["k"]["tokenUsage"], 30);
    // Two managers mirroring to one file: the last flush wins (Redis is the source of
    // truth). After dm2 is done, one more update through dm lands on disk.
    dm2.flush_pending_writes().await;
    let after = dm
        .update_with_lock(
            DataType::Keys,
            |mut keys| async move {
                keys["k"]["tokenUsage"] = json!(keys["k"]["tokenUsage"].as_i64().unwrap_or(0) + 1);
                Ok(keys)
            },
            3,
        )
        .await
        .unwrap();
    assert_eq!(after["k"]["tokenUsage"], 31);
    dm.flush_pending_writes().await;
    assert_eq!(read_json(&cfg.keys_file)["k"]["tokenUsage"], 31);

    // Updater errors propagate on the Redis path too, after one call.
    let calls = Arc::new(AtomicUsize::new(0));
    let c2 = calls.clone();
    let err = dm
        .update_with_lock(
            DataType::Providers,
            move |_| {
                c2.fetch_add(1, Ordering::SeqCst);
                async { anyhow::bail!("nope") }
            },
            3,
        )
        .await
        .unwrap_err();
    assert_eq!(err.to_string(), "nope");
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Sync merges Redis and filesystem keys; unknown provider fields survive.
    std::fs::write(&cfg.keys_file, r#"{"fs-only":{"userId":"f","tokenUsage":2}}"#).unwrap();
    dm.sync_keys_between_redis_and_filesystem().await;
    let merged = read_json(&cfg.keys_file);
    assert!(merged.get("fs-only").is_some() && merged.get("k").is_some());
    let in_redis: Value = serde_json::from_str(&redis.hget("api:data", "k").await.unwrap().unwrap()).unwrap();
    assert!(in_redis.get("fs-only").is_some());

    redis.hset("api:data", "p", r#"[{"id":"r","type":"anthropic","native_family":"claude"}]"#).await.unwrap();
    std::fs::write(&cfg.providers_file, r#"[{"id":"f","apiKey":"x"}]"#).unwrap();
    dm.sync_providers_between_redis_and_filesystem().await;
    let on_disk = read_json(&cfg.providers_file);
    assert_eq!(on_disk.as_array().unwrap().len(), 2);
    assert_eq!(on_disk[1]["type"], "anthropic");
    assert_eq!(on_disk[1]["native_family"], "claude");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn filesystem_fallback_backfills_when_redis_comes_up() {
    if !Path::new("/usr/bin/redis-server").exists() {
        eprintln!("redis-server unavailable; skipping");
        return;
    }
    let port = free_port();
    let redis = connect(port).await; // nothing listening yet
    let dir = tempfile::tempdir().unwrap();
    let cfg = test_config(dir.path());
    std::fs::write(&cfg.providers_file, r#"[{"id":"from-disk","models":{}}]"#).unwrap();
    let dm = DataManager::new(cfg.clone(), Some(redis.clone()));
    assert!(!dm.is_ready());
    assert_eq!(dm.load(DataType::Providers).await[0]["id"], "from-disk");

    let Some(_server) = start_redis_on(port) else {
        eprintln!("redis-server failed to start; skipping");
        return;
    };
    dm.wait_for_redis_ready_and_backfill().await;
    assert!(dm.is_ready());
    let mut stored = None;
    for _ in 0..50 {
        stored = redis.hget("api:data", "p").await.ok().flatten();
        if stored.is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let stored: Value = serde_json::from_str(&stored.expect("providers backfilled")).unwrap();
    assert_eq!(stored[0]["id"], "from-disk");
}

// ------------------------------------------------------- race regressions

/// Redis preferred but down: a load that fell back to the file must not write the
/// file back (a newer save landing between the read and the write-back was lost).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fallback_load_never_rewrites_the_file_it_read() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config(dir.path());
    cfg.providers_fs_sync_interval_ms = 0;
    cfg.keys_fs_sync_interval_ms = 0;
    let providers = r#"[{"id":"p1","models":{}}]"#;
    let models = r#"{"object":"list","data":[{"id":"m1"}]}"#;
    // Keys that need schema normalization (the TS wrote the normalized form back).
    let keys = r#"{"k1":{"userId":"u1","tokenUsage":5}}"#;
    std::fs::write(&cfg.providers_file, providers).unwrap();
    std::fs::write(&cfg.models_file, models).unwrap();
    std::fs::write(&cfg.keys_file, keys).unwrap();
    let dm = DataManager::new(cfg.clone(), None);
    assert_eq!(dm.load(DataType::Providers).await[0]["id"], "p1");
    assert_eq!(dm.load(DataType::Models).await["data"][0]["id"], "m1");
    assert_eq!(dm.load(DataType::Keys).await["k1"]["userId"], "u1");
    tokio::time::sleep(Duration::from_millis(300)).await;
    dm.flush_pending_writes().await;
    // Byte-identical: nothing was written back (a write-back would pretty-print).
    assert_eq!(std::fs::read_to_string(&cfg.providers_file).unwrap(), providers);
    assert_eq!(std::fs::read_to_string(&cfg.models_file).unwrap(), models);
    assert_eq!(std::fs::read_to_string(&cfg.keys_file).unwrap(), keys);
}

/// A load that started before a save must not put its older data into the cache
/// (or hand it to an update that joined it), or filesystem `update_with_lock` calls
/// lose increments.
async fn run_concurrent_increments(cache_ttl_ms: u64, prefer_filesystem: bool) {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config(dir.path());
    cfg.cache_ttl_ms = cache_ttl_ms;
    cfg.providers_fs_sync_interval_ms = 20;
    if prefer_filesystem {
        cfg.source_preference = SourcePreference::Filesystem;
    }
    std::fs::write(&cfg.providers_file, r#"[{"id":"p","count":0,"models":{}}]"#).unwrap();
    let dm = DataManager::new(cfg.clone(), None);
    let stop = Arc::new(AtomicBool::new(false));
    let mut readers = Vec::new();
    for _ in 0..6 {
        let dm = dm.clone();
        let stop = stop.clone();
        readers.push(tokio::spawn(async move {
            while !stop.load(Ordering::Relaxed) {
                let _ = dm.load(DataType::Providers).await;
                tokio::task::yield_now().await;
            }
        }));
    }
    const N: i64 = 300;
    let mut writers = Vec::new();
    for _ in 0..N {
        let dm = dm.clone();
        writers.push(tokio::spawn(async move {
            dm.update_with_lock(
                DataType::Providers,
                |mut v| async move {
                    let n = v[0]["count"].as_i64().unwrap_or(0);
                    v[0]["count"] = json!(n + 1);
                    Ok(v)
                },
                3,
            )
            .await
            .unwrap();
        }));
    }
    for w in writers {
        w.await.unwrap();
    }
    stop.store(true, Ordering::Relaxed);
    for r in readers {
        r.await.unwrap();
    }
    assert_eq!(dm.load(DataType::Providers).await[0]["count"], N, "ttl={cache_ttl_ms} fs={prefer_filesystem}");
    dm.flush_pending_writes().await;
    assert_eq!(read_json(&cfg.providers_file)[0]["count"], N, "ttl={cache_ttl_ms} fs={prefer_filesystem}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_loads_cannot_roll_back_filesystem_updates() {
    for (ttl, fs) in [(0, true), (5000, true), (0, false), (5000, false)] {
        run_concurrent_increments(ttl, fs).await;
    }
}

/// The write generation check itself: a load result older than the latest save is
/// replaced by the cached (newer) value.
#[tokio::test]
async fn stale_load_result_yields_to_newer_cache() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = test_config(dir.path());
    let dm = DataManager::new(cfg, None);
    let gen_before = dm.inner.write_generation(DataType::Models);
    dm.save(DataType::Models, json!({"object": "list", "data": [{"id": "new"}]})).await.unwrap();
    let got = dm.inner.set_cache_from_load(DataType::Models, Arc::new(json!({"object": "list", "data": [{"id": "old"}]})), gen_before);
    assert_eq!(got["data"][0]["id"], "new");
    let cached = dm.inner.cache.lock().get(&DataType::Models).map(|e| e.value.clone()).unwrap();
    assert_eq!(cached["data"][0]["id"], "new");
}

/// Group commit: concurrent `update_coalesced` calls are all applied exactly once,
/// each caller sees its own change in the cache when its call returns, and the file
/// ends up with the same totals.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn coalesced_updates_are_exact_and_visible_on_return() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config(dir.path());
    cfg.source_preference = SourcePreference::Filesystem;
    std::fs::write(&cfg.keys_file, r#"{"k1":{"userId":"u1","tokenUsage":0}}"#).unwrap();
    let dm = DataManager::new(cfg.clone(), None);
    const N: i64 = 400;
    let mut tasks = Vec::new();
    for i in 0..N {
        let dm = dm.clone();
        tasks.push(tokio::spawn(async move {
            let marker = format!("m{i}");
            let m2 = marker.clone();
            let op: SyncUpdater = Arc::new(move |v: &mut Value| {
                let n = v["k1"]["tokenUsage"].as_i64().unwrap_or(0);
                v["k1"]["tokenUsage"] = json!(n + 1);
                v["k1"][m2.as_str()] = json!(true);
            });
            dm.update_coalesced(DataType::Keys, op, 3).await.unwrap();
            // Read-your-write: the cache holds this caller's change on return.
            assert_eq!(dm.load(DataType::Keys).await["k1"][marker.as_str()], true);
        }));
    }
    for t in tasks {
        t.await.unwrap();
    }
    assert_eq!(dm.load(DataType::Keys).await["k1"]["tokenUsage"], N);
    dm.flush_coalesced_updates().await;
    dm.flush_pending_writes().await;
    assert_eq!(read_json(&cfg.keys_file)["k1"]["tokenUsage"], N);
}
