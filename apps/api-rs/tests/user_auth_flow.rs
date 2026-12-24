//! End-to-end checks of the auth / usage / rate-limit middlewares over the process-wide
//! data manager, pointed at a temp data dir (filesystem mode, no Redis). Ports covered:
//! modules/userData.ts, keyUsage.ts, middlewareFactory.ts, openaiRouteSupport.ts,
//! server/addProvider.ts.

use bytes::Bytes;
use serde_json::{json, Value};

use anygpt_api::modules::data_manager::{data_manager, DataType};
use anygpt_api::modules::key_usage::{build_key_details_payload, load_keys_live_snapshot, KeyUsageSource};
use anygpt_api::modules::openai_route_support::{auth_and_usage_middleware, auth_key_only_middleware, rate_limit_middleware};
use anygpt_api::modules::tier_manager::load_tiers;
use anygpt_api::modules::user_data::{generate_admin_api_key, generate_user_api_key, update_user_token_usage, validate_api_key_and_usage, TokenUsageOptions};
use anygpt_api::server::add_provider::{add_or_update_provider, AddProviderPayload};
use anygpt_api::support::compat::{Request, Response};

async fn call(mw: &str, headers: Vec<(&str, &str)>) -> (bool, u16, Value, Request) {
    let req = Request::synthetic("POST", "/v1/chat/completions", headers, Bytes::new());
    let (res, captured) = Response::detached();
    let ok = match mw {
        "auth" => auth_and_usage_middleware(&req, &res).await,
        "key-only" => auth_key_only_middleware(&req, &res).await,
        _ => unreachable!(),
    };
    if ok {
        return (true, 0, Value::Null, req);
    }
    let (status, _, body) = captured.collect().await;
    (false, status, serde_json::from_slice(&body).unwrap_or(Value::Null), req)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn auth_usage_and_limits_over_a_temp_data_dir() {
    let dir = tempfile::tempdir().unwrap();
    for (var, name) in [("API_KEYS_FILE", "keys.json"), ("API_PROVIDERS_FILE", "providers.json"), ("API_MODELS_FILE", "models.json"), ("API_TIERS_FILE", "tiers.json")] {
        std::env::set_var(var, dir.path().join(name));
    }
    std::env::set_var("DATA_TMP_DIR", dir.path().join(".tmp"));
    std::env::set_var("ANYGPT_LOG_DIR", dir.path().join("logs"));
    std::env::remove_var("REDIS_URL");

    let tiers = load_tiers(false).await;
    let key = generate_user_api_key("flow-user", None, None).await.unwrap();
    let admin = generate_admin_api_key("flow-admin").await.unwrap();

    // Bearer, x-api-key and api-key headers all authenticate.
    for headers in [vec![("authorization", format!("Bearer {key}"))], vec![("x-api-key", key.clone())], vec![("api-key", format!("  {key} "))]] {
        let headers: Vec<(&str, &str)> = headers.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let (ok, status, body, req) = call("auth", headers).await;
        assert!(ok, "{status} {body}");
        let auth = req.auth();
        assert_eq!(auth.api_key.as_deref(), Some(key.as_str()));
        assert_eq!(auth.user_id.as_deref(), Some("flow-user"));
        assert_eq!(auth.user_role.as_deref(), Some("user"));
        assert_eq!(auth.user_tier.as_deref(), Some("free"));
        assert_eq!(auth.user_token_usage, Some(0.0));
        assert_eq!(auth.tier_limits.as_ref().unwrap()["rps"], tiers["free"]["rps"]);

        let (res, _c) = Response::detached();
        assert!(rate_limit_middleware(&req, &res).await);
    }

    let (ok, status, body, _) = call("auth", vec![]).await;
    assert_eq!((ok, status), (false, 401));
    assert!(body["error"].as_str().unwrap().starts_with("Unauthorized: Missing or invalid API key header."));
    assert!(body["timestamp"].is_string());
    let (res, captured) = Response::detached();
    let bare = Request::synthetic("POST", "/v1/chat/completions", vec![], Bytes::new());
    assert!(!rate_limit_middleware(&bare, &res).await);
    assert_eq!(captured.collect().await.0, 500);

    let (ok, status, body, _) = call("auth", vec![("authorization", "Bearer not-a-real-key")]).await;
    assert!(!ok);
    assert_eq!(status, 401);
    assert!(body["error"].as_str().unwrap().starts_with("Unauthorized: API key not found."));

    // key-only auth
    let admin_header = format!("Bearer {admin}");
    let (ok, ..) = call("key-only", vec![("authorization", admin_header.as_str())]).await;
    assert!(ok);
    let (ok, status, body, _) = call("key-only", vec![("x-api-key", "nope")]).await;
    assert_eq!((ok, status, body["error"].as_str().unwrap().starts_with("Unauthorized: Invalid API key.")), (false, 401, true));

    // usage + key details
    update_user_token_usage(42.0, &key, TokenUsageOptions::default()).await.unwrap();
    let v = validate_api_key_and_usage(&key).await.unwrap();
    assert_eq!(v.user_data.as_ref().unwrap().get("tokenUsage"), Some(&json!(42)));
    let (keys, source) = load_keys_live_snapshot().await;
    assert_eq!(source, KeyUsageSource::FilesystemFallback);
    let user = anygpt_api::modules::user_data::UserData::from_value(&keys[&key]).unwrap();
    let tier = Value::Object(v.tier_limits.clone().unwrap());
    let details = build_key_details_payload(&key, &user, Some(&tier), source);
    assert_eq!(details["usage"]["token_usage"], json!(42));
    assert_eq!(details["usage"]["current_day_request_count"], json!(1));
    assert_eq!(details["user"], json!({ "id": "flow-user", "role": "user" }));
    assert_eq!(details["source"], json!("filesystem-fallback"));
    assert!(details["api_key_preview"].as_str().unwrap().contains("..."));

    // An exhausted token budget answers 429.
    let max_tokens = tiers["free"]["max_tokens"].as_f64().unwrap();
    update_user_token_usage(max_tokens, &key, TokenUsageOptions { increment_request: Some(false), ..Default::default() }).await.unwrap();
    let key_header = format!("Bearer {key}");
    let (ok, status, body, _) = call("auth", vec![("authorization", key_header.as_str())]).await;
    assert_eq!((ok, status), (false, 429), "{body}");
    assert!(body["error"].as_str().unwrap().starts_with("Unauthorized: Token limit ("));

    // Disabled keys are refused by both auth middlewares.
    let admin_ref = &admin;
    data_manager()
        .update_with_lock(
            DataType::Keys,
            move |mut cur| {
                cur[admin_ref]["disabled"] = json!(true);
                async move { Ok(cur) }
            },
            3,
        )
        .await
        .unwrap();
    let (ok, status, body, _) = call("auth", vec![("authorization", admin_header.as_str())]).await;
    assert_eq!((ok, status), (false, 401));
    assert!(body["error"].as_str().unwrap().starts_with("Unauthorized: API key disabled."));
    let (ok, status, _, _) = call("key-only", vec![("authorization", admin_header.as_str())]).await;
    assert_eq!((ok, status), (false, 401));

    // Provider upsert through the global store (models fetch fails: unsupported scheme).
    let out = add_or_update_provider(&AddProviderPayload { provider_id: "flow-p".into(), provider_base_url: "ftp://x.invalid/v1".into(), api_key: None }).await.unwrap();
    assert_eq!(out["provider_url"], "ftp://x.invalid/v1/chat/completions");
    let providers = data_manager().load(DataType::Providers).await;
    assert!(providers.as_array().unwrap().iter().any(|p| p["id"] == "flow-p"));

    data_manager().flush_pending_writes().await;
    let on_disk: Value = serde_json::from_str(&std::fs::read_to_string(dir.path().join("keys.json")).unwrap()).unwrap();
    assert_eq!(on_disk[&key]["userId"], "flow-user");
}
