use super::parity::{assert_json_same, cases};
use super::*;
use serde_json::json;

fn temp_dm() -> (tempfile::TempDir, DataManager) {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = crate::modules::data_manager::DataManagerConfig::with_files(dir.path().join("providers.json"), dir.path().join("keys.json"), dir.path().join("models.json"));
    cfg.tmp_dir = dir.path().join(".tmp");
    let dm = DataManager::new(cfg, None);
    (dir, dm)
}

// ---------------------------------------------------------------------------
// Parity with the TS (results recorded by parity_gen.ts)
// ---------------------------------------------------------------------------

#[test]
fn parity_normalize_rate_limit_value() {
    for (args, expected) in cases("normalizeRateLimitValue") {
        let got = num(normalize_rate_limit_value(Some(&args[0])));
        assert_json_same(&got, &expected.unwrap(), &format!("{args:?}"));
    }
    assert_eq!(normalize_rate_limit_value(None), 0.0);
}

#[test]
fn parity_normalize_tier_rate_limits() {
    for (args, expected) in cases("normalizeTierRateLimits") {
        let got = Value::Object(normalize_tier_rate_limits(args[0].as_object().unwrap()));
        assert_json_same(&got, &expected.unwrap(), &format!("{args:?}"));
    }
}

#[test]
fn parity_billing_settlement_and_reset() {
    for (args, expected) in cases("settleUserBillingPeriod") {
        let user = UserData::from_value(&args[0]).unwrap();
        let got = settle_user_billing_period(&user, args[1].as_str()).into_value();
        assert_json_same(&got, &expected.unwrap(), "settle");
    }
    for (args, expected) in cases("resetUserUsageAccounting") {
        let user = UserData::from_value(&args[0]).unwrap();
        let got = reset_user_usage_accounting(&user, args[1].as_str()).unwrap().into_value();
        assert_json_same(&got, &expected.unwrap(), "reset");
    }
    let user = UserData::default();
    assert_eq!(reset_user_usage_accounting(&user, Some("not a date")).unwrap_err().to_string(), "Invalid time value");
}

#[test]
fn parity_fresh_usage_accounting() {
    let (args, expected) = cases("buildFreshUsageAccounting").remove(0);
    let mut got = build_fresh_usage_accounting(args[0].as_str());
    // dailyRequestDate is "today" (the recorded case ran on a frozen clock).
    assert_eq!(got["dailyRequestDate"], json!(get_utc_day_bucket(now_ms())));
    got.insert("dailyRequestDate".into(), expected.as_ref().unwrap()["dailyRequestDate"].clone());
    assert_json_same(&Value::Object(got), &expected.unwrap(), "fresh");
}

#[test]
fn parity_extract_message_from_request_body() {
    let limits = MessageLimits::defaults();
    for (args, expected) in cases("extractMessageFromRequestBody") {
        let got = extract_message_from_request_body_with_limits(&args[0], &limits);
        match (got, expected) {
            (Ok(r), Ok(exp)) => assert_json_same(&serde_json::to_value(&r).unwrap(), &exp, &format!("{}", args[0])),
            (Err(e), Err(exp)) => assert_eq!(e.to_string(), exp, "{}", args[0]),
            (got, exp) => panic!("mismatch for {}: got {got:?}, expected {exp:?}", args[0]),
        }
    }
}

// ---------------------------------------------------------------------------
// Request body normalization details
// ---------------------------------------------------------------------------

#[test]
fn extract_limits_and_codex_single_turn() {
    let mut limits = MessageLimits::defaults();
    limits.max_image_base64_chars = 4;
    let body = json!({ "model": "m", "messages": [{ "role": "user", "content": "see data:image/png;base64,QUJDREVG" }] });
    let err = extract_message_from_request_body_with_limits(&body, &limits).unwrap_err().to_string();
    assert_eq!(err, "Request parse failed: image_url data exceeds maximum length (4).");

    let mut limits = MessageLimits::defaults();
    limits.max_message_content_chars = 3;
    let body = json!({ "model": "m", "messages": [{ "role": "user", "content": "😀😀" }] });
    // two astral chars are 4 UTF-16 units, as JS counts them
    assert_eq!(
        extract_message_from_request_body_with_limits(&body, &limits).unwrap_err().to_string(),
        "Request parse failed: message content exceeds maximum length (3)."
    );

    let mut limits = MessageLimits::defaults();
    limits.max_message_parts = 1;
    let body = json!({ "model": "m", "messages": [{ "role": "user", "content": [{"type":"text","text":"a"},{"type":"text","text":"b"}] }] });
    assert_eq!(
        extract_message_from_request_body_with_limits(&body, &limits).unwrap_err().to_string(),
        "Request parse failed: Too many message parts. Limit is 1."
    );

    let mut limits = MessageLimits::defaults();
    limits.codex_single_turn_only = true;
    let body = json!({ "model": "gpt-5-codex", "messages": [{ "role": "system", "content": "s" }, { "role": "user", "content": "first" }, { "role": "user", "content": " x " }] });
    assert_eq!(
        extract_message_from_request_body_with_limits(&body, &limits).unwrap_err().to_string(),
        "Request parse failed: User message too short for codex; provide a longer prompt."
    );
    let body = json!({ "model": "gpt-5-codex", "messages": [{ "role": "user", "content": "first" }, { "role": "user", "content": "second" }] });
    let r = extract_message_from_request_body_with_limits(&body, &limits).unwrap();
    assert_eq!(r.messages.len(), 1);
    assert_eq!(r.messages[0].content, json!("second"));

    // maxMessages == 1 keeps only the last user message
    let mut limits = MessageLimits::defaults();
    limits.max_message_count = 1;
    let body = json!({ "model": "m", "messages": [{ "role": "system", "content": "s" }, { "role": "user", "content": "u" }] });
    let r = extract_message_from_request_body_with_limits(&body, &limits).unwrap();
    assert_eq!(serde_json::to_value(&r.messages).unwrap(), json!([{ "role": "user", "content": "u" }]));
}

// ---------------------------------------------------------------------------
// Pricing / cost
// ---------------------------------------------------------------------------

fn pricing_state() -> PricingState {
    let models = json!({ "object": "list", "data": [
        { "id": "tok", "pricing": { "input": 2.0, "output": 8.0 } },
        { "id": "img", "pricing": { "input": 0, "output": 0, "per_image": 0.04, "per_request": 0.5 } },
        { "id": "vid", "pricing": { "input": 0, "output": 0, "per_request": 0.3 } },
        { "id": "free", "pricing": { "input": 0, "output": 0 } },
        { "noid": true },
        null,
        { "id": "dyn", "providers": "3", "pricing": { "input": 100, "output": 100 } }
    ]});
    let (cache, avg) = build_pricing_cache(&models, |id, count| {
        (id == "dyn").then(|| {
            assert_eq!(count, 3.0);
            json!({ "input": 1.0, "output": 3.0 })
        })
    });
    assert_eq!(cache.len(), 4);
    assert!(!cache.contains_key("free"));
    assert_eq!(cache["dyn"].input, 1.0);
    // blended rates: tok 5, dyn 2 -> 3.5
    assert_eq!(avg, 3.5);
    PricingState::new(cache, avg)
}

#[test]
fn request_cost_rules() {
    let p = pricing_state();
    // tokens: prompt/completion split, $/M
    assert!((calculate_request_cost(&p, 1000.0, Some("tok"), Some(400.0), Some(600.0), None, None, None) - 0.0056).abs() < 1e-12);
    // prompt defaults to total, completion to 0
    assert!((calculate_request_cost(&p, 1000.0, Some("tok"), None, None, None, None, None) - 0.002).abs() < 1e-12);
    // override wins when it has a quantity; per_request defaults the quantity to 1
    assert!((calculate_request_cost(&p, 0.0, Some("tok"), None, None, Some(SpecialPricingMetric::PerSecond), Some(8.0), Some(0.1)) - 0.8).abs() < 1e-12);
    assert_eq!(calculate_request_cost(&p, 0.0, None, None, None, Some(SpecialPricingMetric::PerRequest), None, Some(0.25)), 0.25);
    // special metric from the cache
    assert_eq!(calculate_request_cost(&p, 0.0, Some("img"), None, None, Some(SpecialPricingMetric::PerImage), Some(2.0), None), 0.08);
    // per_image without a per_image rate falls back to per_request
    assert_eq!(calculate_request_cost(&p, 0.0, Some("vid"), None, None, Some(SpecialPricingMetric::PerImage), Some(8.0), None), 0.3);
    // metric without quantity falls through to token pricing (0 here)
    assert_eq!(calculate_request_cost(&p, 50.0, Some("img"), None, None, Some(SpecialPricingMetric::PerSecond), None, None), 0.0);
    // unknown model: blended average
    assert!((calculate_request_cost(&p, 1_000_000.0, Some("nope"), None, None, None, None, None) - 3.5).abs() < 1e-12);
    assert_eq!(calculate_request_cost(&PricingState::default(), 1000.0, None, None, None, None, None, None), 0.0);
    assert_eq!(SpecialPricingMetric::parse("per_million_characters"), Some(SpecialPricingMetric::PerMillionCharacters));
    assert_eq!(SpecialPricingMetric::parse("tokens"), None);
}

// ---------------------------------------------------------------------------
// Records
// ---------------------------------------------------------------------------

#[test]
fn day_buckets() {
    assert!(is_valid_utc_day_bucket("2024-02-30"));
    assert!(is_valid_utc_day_bucket("2024-12-31"));
    assert!(!is_valid_utc_day_bucket("2024-13-01"));
    assert!(!is_valid_utc_day_bucket("2024-01-00"));
    assert!(!is_valid_utc_day_bucket("2024-1-01"));
    assert!(!is_valid_utc_day_bucket("２０２４-01-01"));
    assert_eq!(get_utc_day_bucket(1_773_578_096_789), "2026-03-15");
}

fn tiers() -> TiersFile {
    serde_json::from_value(json!({
        "free": { "rps": 2, "rpm": null, "rpd": 0, "max_tokens": 1000, "soft_rpd": 2 },
        "open": { "rps": 0, "rpm": 0, "rpd": 0, "max_tokens": null, "soft_rpd": null }
    }))
    .unwrap()
}

#[test]
fn evaluate_user_record() {
    let now = 1_773_578_096_789;
    let t = tiers();
    let mut u = UserData::from_value(&json!({ "userId": "a", "tier": "free", "tokenUsage": -5, "requestCount": "3", "dailyRequestDate": "bad", "dailyRequestCount": 9 })).unwrap();
    let r = evaluate_user_against_tiers(&mut u, &t, "kid", now);
    assert!(r.valid);
    let ud = r.user_data.unwrap();
    assert_eq!(ud.get("tokenUsage"), Some(&json!(0)));
    assert_eq!(ud.get("requestCount"), Some(&json!(0)));
    assert_eq!(ud.get("dailyRequestDate"), Some(&json!("2026-03-15")));
    assert_eq!(ud.get("dailyRequestCount"), Some(&json!(0)));
    assert_eq!(ud.get("paidEstimatedCost"), Some(&json!(0)));
    let tl = r.tier_limits.unwrap();
    assert_eq!((tl["rps"].clone(), tl["rpm"].clone(), tl["rpd"].clone()), (json!(2), json!(0), json!(0)));

    let mut u = UserData::from_value(&json!({ "tier": "free", "tokenUsage": 1500, "paidTokenUsage": 400 })).unwrap();
    let r = evaluate_user_against_tiers(&mut u, &t, "kid", now);
    assert_eq!(r.error.as_deref(), Some("Token limit (1000) reached for current billing period for API key hash kid"));
    assert!(r.tier_limits.is_some() && r.limit_reached);
    let mut u = UserData::from_value(&json!({ "tier": "free", "tokenUsage": 1500, "paidTokenUsage": 600 })).unwrap();
    assert!(evaluate_user_against_tiers(&mut u, &t, "kid", now).valid);

    let mut u = UserData::from_value(&json!({ "tier": "gone" })).unwrap();
    assert_eq!(evaluate_user_against_tiers(&mut u, &t, "kid", now).error.as_deref(), Some("Invalid tier ('gone') for API key hash kid"));
    let mut u = UserData::from_value(&json!({})).unwrap();
    assert_eq!(evaluate_user_against_tiers(&mut u, &t, "kid", now).error.as_deref(), Some("Invalid tier ('undefined') for API key hash kid"));
    let mut u = UserData::from_value(&json!({ "tier": "free", "disabled": true, "tokenUsage": "x" })).unwrap();
    let r = evaluate_user_against_tiers(&mut u, &t, "kid", now);
    assert_eq!(r.error.as_deref(), Some("API key disabled."));
    assert_eq!(r.user_data.unwrap().get("tokenUsage"), Some(&json!("x")));
}

#[test]
fn apply_usage_counters() {
    let now = 1_773_578_096_789;
    let t = tiers();
    let mut keys = json!({ "k": { "userId": "a", "tier": "free", "tokenUsage": "5", "requestCount": 2, "dailyRequestDate": "2026-03-14", "dailyRequestCount": 40, "estimatedCost": "0.5" } });
    assert!(apply_token_usage(&mut keys, "k", 10.5, true, 0.1234564, &t, now));
    let u = &keys["k"];
    assert_eq!(u["tokenUsage"], json!(15.5));
    assert_eq!(u["requestCount"], json!(3));
    assert_eq!(u["dailyRequestDate"], json!("2026-03-15"));
    assert_eq!(u["dailyRequestCount"], json!(1));
    assert_eq!(u["estimatedCost"], json!(0.623456));
    assert_eq!(u["paidTokenUsage"], json!(0));
    assert_eq!(u["billingPeriodStartedAt"], json!("2026-03-15T12:34:56.789Z"));
    // the soft target (2) is crossed on the third request; must not panic
    assert!(apply_token_usage(&mut keys, "k", 0.0, true, 0.0, &t, now));
    assert!(apply_token_usage(&mut keys, "k", 0.0, true, 0.0, &t, now));
    assert_eq!(keys["k"]["dailyRequestCount"], json!(3));
    // not counted as a request
    assert!(apply_token_usage(&mut keys, "k", 1.0, false, 0.0, &t, now));
    assert_eq!(keys["k"]["requestCount"], json!(5));
    assert_eq!(keys["k"]["dailyRequestCount"], json!(3));
    assert_eq!(keys["k"]["billingPeriodStartedAt"], json!("2026-03-15T12:34:56.789Z"));
    // missing / malformed records
    assert!(!apply_token_usage(&mut keys, "missing", 1.0, true, 0.0, &t, now));
    let mut bad = json!({ "k": "not-an-object" });
    assert!(!apply_token_usage(&mut bad, "k", 1.0, true, 0.0, &t, now));
    // estimatedCost is created when absent
    let mut keys = json!({ "k": { "tier": "open" } });
    assert!(apply_token_usage(&mut keys, "k", 1.0, true, 0.0, &t, now));
    assert_eq!(keys["k"]["estimatedCost"], json!(0));
}

#[test]
fn optional_counters_treat_null_as_absent() {
    assert_eq!(normalize_optional_counter(Some(&Value::Null)), None);
    assert_eq!(normalize_optional_counter(None), None);
    assert_eq!(normalize_optional_counter(Some(&json!("7.9"))), Some(7.0));
    assert_eq!(normalize_optional_counter(Some(&json!(0))), Some(0.0));
    assert_eq!(normalize_hard_cap(Some(&json!(0))), None);
    assert_eq!(normalize_usd_amount(Some(&json!(0.1234565))), 0.123457);
    assert_eq!(normalize_usage_counter(Some(&json!(-1))), 0.0);
}

// ---------------------------------------------------------------------------
// Filesystem-mode integration: key generation, validation, usage updates
// ---------------------------------------------------------------------------

#[test]
fn api_keys_are_random_hex() {
    let a = generate_api_key_value().unwrap();
    let b = generate_api_key_value().unwrap();
    assert_eq!(a.len(), 64);
    assert!(a.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
    assert_ne!(a, b);
}

#[tokio::test]
async fn generate_validate_and_track_usage() {
    let (_dir, dm) = temp_dm();
    let tiers = load_tiers(false).await;
    assert!(tiers.contains_key("free") && tiers.contains_key("enterprise"), "bundled tiers expected");

    assert_eq!(generate_user_api_key_with(&dm, "", None, None).await.unwrap_err().to_string(), "User ID required.");
    let key = generate_user_api_key_with(&dm, "alice", None, None).await.unwrap();
    assert_eq!(
        generate_user_api_key_with(&dm, "alice", None, None).await.unwrap_err().to_string(),
        "User ID 'alice' already has an API key."
    );
    assert_eq!(generate_user_api_key_with(&dm, "bob", None, Some(" nope ")).await.unwrap_err().to_string(), "Unknown tier 'nope'.");
    let bob = generate_user_api_key_with(&dm, "bob", Some("user"), Some(" pro ")).await.unwrap();
    let admin = generate_admin_api_key_with(&dm, "root").await.unwrap();
    assert_eq!(generate_admin_api_key_with(&dm, "root").await.unwrap_err().to_string(), "User ID 'root' already has API key.");

    let keys = dm.load(DataType::Keys).await;
    let rec = &keys[&key];
    assert_eq!(rec["userId"], "alice");
    assert_eq!(rec["role"], "user");
    assert_eq!(rec["tier"], "free");
    assert_eq!(rec["tokenUsage"], json!(0));
    assert_eq!(keys[&bob]["tier"], "pro");
    assert_eq!(keys[&admin]["role"], "admin");
    assert_eq!(keys[&admin]["tier"], "enterprise");

    // validation
    let v = validate_api_key_and_usage_with(&dm, &key).await.unwrap();
    assert!(v.valid, "{v:?}");
    assert_eq!(v.user_data.as_ref().unwrap().user_id().as_deref(), Some("alice"));
    let limits = v.tier_limits.unwrap();
    assert_eq!(limits["rps"], tiers["free"]["rps"]);
    let missing = validate_api_key_and_usage_with(&dm, "not-a-key").await.unwrap();
    assert_eq!((missing.valid, missing.error.as_deref()), (false, Some("API key not found.")));
    assert_eq!(get_tier_limits_with(&dm, &key).await.unwrap()["max_tokens"], tiers["free"]["max_tokens"]);
    assert!(get_tier_limits_with(&dm, "nope").await.is_none());

    // usage updates
    update_user_token_usage_with(&dm, 120.0, &key, TokenUsageOptions { prompt_tokens: Some(100.0), completion_tokens: Some(20.0), ..Default::default() })
        .await
        .unwrap();
    update_user_token_usage_with(&dm, 30.0, &key, TokenUsageOptions { increment_request: Some(false), ..Default::default() }).await.unwrap();
    update_user_token_usage_with(&dm, f64::INFINITY, &key, TokenUsageOptions::default()).await.unwrap();
    update_user_token_usage_with(&dm, 5.0, "unknown-key", TokenUsageOptions::default()).await.unwrap();
    let keys = dm.load(DataType::Keys).await;
    assert_eq!(keys[&key]["tokenUsage"], json!(150));
    assert_eq!(keys[&key]["requestCount"], json!(1));
    assert_eq!(keys[&key]["dailyRequestCount"], json!(1));
    assert!(keys.get("unknown-key").is_none());

    // token cap of the billing period -> limit reached
    let max_tokens = js_number(&tiers["free"]["max_tokens"]);
    update_user_token_usage_with(&dm, max_tokens, &key, TokenUsageOptions::default()).await.unwrap();
    let v = validate_api_key_and_usage_with(&dm, &key).await.unwrap();
    assert!(!v.valid);
    assert!(v.limit_reached, "{v:?}");
    assert!(v.error.as_deref().unwrap().starts_with("Token limit ("), "{v:?}");

    // disabled keys
    let bob_ref = &bob;
    dm.update_with_lock(
        DataType::Keys,
        move |mut cur| {
            cur[bob_ref]["disabled"] = json!(true);
            async move { Ok(cur) }
        },
        3,
    )
    .await
    .unwrap();
    let v = validate_api_key_and_usage_with(&dm, &bob).await.unwrap();
    assert_eq!(v.error.as_deref(), Some("API key disabled."));

    // the keys file is written (debounced writes flushed)
    dm.flush_pending_writes().await;
    let on_disk: Value = serde_json::from_str(&std::fs::read_to_string(dm.file_path(DataType::Keys)).unwrap()).unwrap();
    assert_eq!(on_disk[&key]["userId"], "alice");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_usage_updates_are_not_lost() {
    let (_dir, dm) = temp_dm();
    let key = generate_user_api_key_with(&dm, "carol", None, None).await.unwrap();
    let dm = Arc::new(dm);
    let mut tasks = Vec::new();
    for _ in 0..40 {
        let dm = dm.clone();
        let key = key.clone();
        tasks.push(tokio::spawn(async move {
            update_user_token_usage_with(&dm, 3.0, &key, TokenUsageOptions { increment_request: Some(false), ..Default::default() }).await.unwrap();
        }));
    }
    // a key generation racing with the updates must not drop any of them
    let gen = {
        let dm = dm.clone();
        tokio::spawn(async move { generate_user_api_key_with(&dm, "dave", None, None).await.unwrap() })
    };
    for t in tasks {
        t.await.unwrap();
    }
    let dave = gen.await.unwrap();
    let keys = dm.load(DataType::Keys).await;
    assert_eq!(keys[&key]["tokenUsage"], json!(120));
    assert_eq!(keys[&dave]["userId"], "dave");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_generation_for_one_user_yields_one_key() {
    let (_dir, dm) = temp_dm();
    let dm = Arc::new(dm);
    let mut tasks = Vec::new();
    for _ in 0..10 {
        let dm = dm.clone();
        tasks.push(tokio::spawn(async move { generate_user_api_key_with(&dm, "erin", None, None).await }));
    }
    let mut ok = 0;
    for t in tasks {
        match t.await.unwrap() {
            Ok(_) => ok += 1,
            Err(e) => assert_eq!(e.to_string(), "User ID 'erin' already has an API key."),
        }
    }
    assert_eq!(ok, 1);
    let keys = dm.load(DataType::Keys).await;
    assert_eq!(keys.as_object().unwrap().values().filter(|v| v["userId"] == "erin").count(), 1);
}
