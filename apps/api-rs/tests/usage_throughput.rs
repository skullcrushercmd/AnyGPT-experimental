//! Throughput of `update_user_token_usage` in filesystem storage mode, with and without
//! the data manager's group commit (`USAGE_UPDATE_COALESCING`). Ignored by default:
//!
//! `cargo test --release --test usage_throughput -- --ignored --nocapture`
//!
//! Both runs must also leave exact totals (no lost or doubled increments).

use std::path::Path;
use std::time::Instant;

use serde_json::{json, Map, Value};

use anygpt_api::modules::data_manager::{DataManager, DataType};
use anygpt_api::modules::user_data::{set_usage_update_coalescing, update_user_token_usage_with, TokenUsageOptions};

const API_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../api");
const USERS: usize = 1000;
const HOT_KEYS: usize = 100;
const UPDATES: usize = 2000;
const CONCURRENCY: usize = 64;

fn seed(dir: &Path) {
    let mut keys = Map::new();
    for i in 0..USERS {
        keys.insert(
            format!("bench-key-{i:05}-abcdefghijklmnop"),
            json!({"userId": format!("user-{i}"), "role": "user", "tier": "enterprise", "tokenUsage": 0, "requestCount": 0}),
        );
    }
    std::fs::write(dir.join("keys.json"), serde_json::to_string_pretty(&Value::Object(keys)).unwrap()).unwrap();
    std::fs::write(dir.join("providers.json"), r#"[{"id":"p","models":{}}]"#).unwrap();
    std::fs::write(dir.join("models.json"), r#"{"object":"list","data":[]}"#).unwrap();
}

async fn run(dm: &DataManager, label: &str) -> f64 {
    let start = Instant::now();
    let mut tasks = Vec::new();
    for t in 0..CONCURRENCY {
        let dm = dm.clone();
        tasks.push(tokio::spawn(async move {
            let mut i = t;
            while i < UPDATES {
                let key = format!("bench-key-{:05}-abcdefghijklmnop", i % HOT_KEYS);
                update_user_token_usage_with(&dm, 10.0, &key, TokenUsageOptions::default()).await.unwrap();
                i += CONCURRENCY;
            }
        }));
    }
    for t in tasks {
        t.await.unwrap();
    }
    let secs = start.elapsed().as_secs_f64();
    let rate = UPDATES as f64 / secs;
    println!("{label}: {UPDATES} updates in {secs:.3}s = {rate:.0} updates/s");
    rate
}

fn totals(keys: &Value) -> (f64, f64) {
    keys.as_object()
        .unwrap()
        .values()
        .fold((0.0, 0.0), |(t, r), u| (t + u["tokenUsage"].as_f64().unwrap_or(0.0), r + u["requestCount"].as_f64().unwrap_or(0.0)))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn usage_update_throughput() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::copy(Path::new(API_DIR).join("tiers.json"), dir.path().join("tiers.json")).unwrap();
    std::env::set_var("API_TIERS_FILE", dir.path().join("tiers.json"));
    std::env::set_var("DATA_SOURCE_PREFERENCE", "filesystem");
    std::env::set_var("DATA_TMP_DIR", dir.path().join(".tmp"));
    std::env::set_var("ANYGPT_LOG_DIR", dir.path().join("logs"));
    std::env::set_var("LOG_LEVEL", "warn");

    let mut rates = Vec::new();
    for coalesce in [false, true] {
        let sub = dir.path().join(if coalesce { "coalesced" } else { "per-call" });
        std::fs::create_dir_all(&sub).unwrap();
        seed(&sub);
        let dm = DataManager::new_with_paths(sub.join("providers.json"), sub.join("keys.json"), sub.join("models.json"));
        set_usage_update_coalescing(coalesce);
        let rate = run(&dm, if coalesce { "coalesced (group commit)" } else { "per-call update_with_lock" }).await;
        rates.push(rate);
        dm.flush_pending_writes().await;
        let in_memory = dm.load(DataType::Keys).await;
        let on_disk: Value = serde_json::from_str(&std::fs::read_to_string(sub.join("keys.json")).unwrap()).unwrap();
        for keys in [&*in_memory, &on_disk] {
            let (tokens, requests) = totals(keys);
            assert_eq!(tokens, (UPDATES * 10) as f64, "coalesce={coalesce}");
            assert_eq!(requests, UPDATES as f64, "coalesce={coalesce}");
        }
    }
    println!("speedup: {:.1}x", rates[1] / rates[0]);
}
