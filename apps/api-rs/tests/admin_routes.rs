//! End-to-end checks of `routes/admin.ts` (the Rust `admin_router`) over a real compat
//! server on 127.0.0.1, a temp data dir and an OpenAI-compatible mock upstream (for the
//! provider models fetch). The router is mounted at `/api/admin` and `/admin` behind a
//! `generalAuthMiddleware` equivalent, as in `server.ts`.
//!
//! With `LEGACY_TS_COMPARE=1` (and `bun` on the PATH) the TypeScript server runs on its
//! own copy of the same fixture and every shared step is sent to both; status,
//! `Retry-After` and the normalized JSON bodies must match. Steps marked `Diverges`
//! are intentional fixes (listed at the step).

mod legacy_harness;

use std::time::{Duration, Instant};

use serde_json::{json, Value};

use anygpt_api::routes::admin::admin_router;
use anygpt_api::support::compat::{listen, Server, ServerOptions};
use legacy_harness::*;

const ADMIN_KEY: &str = "admin0000000000000000000000000000000000000000000000000000000000a1";
const USER_KEY: &str = "user00000000000000000000000000000000000000000000000000000000000b2";
const SPARE_KEY: &str = "spare0000000000000000000000000000000000000000000000000000000000c3";
const ROTATE_KEY: &str = "rotate000000000000000000000000000000000000000000000000000000000d4";

#[derive(Clone, Copy, PartialEq)]
enum Ts {
    Compare,
    /// Sent to both (to keep state in step), compared by status only.
    Diverges,
}

struct Ctx {
    client: reqwest::Client,
    rust_port: u16,
    ts: Option<TsServer>,
}

impl Ctx {
    async fn step(&self, name: &str, c: Call, volatile: &[&str], mode: Ts) -> Reply {
        let rust = send(&self.client, self.rust_port, &c).await;
        if let Some(ts) = &self.ts {
            let t = send(&self.client, ts.port, &c).await;
            match mode {
                Ts::Compare => compare(name, &rust, &t, volatile),
                Ts::Diverges => eprintln!("[{name}] intentional difference: rust {} / ts {}", rust.status, t.status),
            }
        }
        rust
    }
}

fn fixture(mock_port: u16) -> (Value, Value, Value, Value) {
    let providers = json!([
        {"id": "openai-main", "apiKey": "prov-key-main", "provider_url": format!("http://127.0.0.1:{mock_port}/ok/v1/chat/completions"),
         "models": {"gpt-4o": {"id": "gpt-4o"}, "gpt-4o-mini": {"id": "gpt-4o-mini"}}, "errors": 2, "avg_response_time": 120.5,
         "avg_provider_latency": 80, "provider_score": 90, "disabled": false},
        {"id": "openai-off", "apiKey": "prov-key-off", "provider_url": format!("http://127.0.0.1:{mock_port}/ok/v1/chat/completions"),
         "models": {"gpt-4o": {"id": "gpt-4o"}}, "disabled": true}
    ]);
    let models = json!({"object": "list", "data": [
        {"id": "gpt-4o", "object": "model", "owned_by": "openai", "providers": 2, "capabilities": ["text", "image_input"], "throughput": 55},
        {"id": "gpt-4o-mini", "object": "model", "owned_by": "openai", "providers": 1},
    ]});
    let mut tiers = base_tiers();
    tiers["spare"] = tiers["free"].clone();
    let keys = json!({
        ADMIN_KEY: key_record("admin-user", "admin", "enterprise"),
        USER_KEY: key_record("plain-user", "user", "free"),
        SPARE_KEY: key_record("spare-user", "user", "spare"),
        ROTATE_KEY: key_record("rotate-user", "user", "free"),
    });
    (providers, models, tiers, keys)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn admin_routes_end_to_end() {
    let root = tempfile::tempdir().unwrap();
    let (rust_dir, ts_dir) = (root.path().join("rust"), root.path().join("ts"));
    let (mock_port, _mock) = start_mock().await;
    let (providers, models, tiers, keys) = fixture(mock_port);
    write_fixture(&rust_dir, &providers, &models, &tiers, &keys);
    write_fixture(&ts_dir, &providers, &models, &tiers, &keys);

    let limits_env: Vec<(&str, String)> = vec![
        ("ADMIN_ROUTE_RATE_LIMIT_RPS", "0".into()),
        ("ADMIN_ROUTE_RATE_LIMIT_RPM", "0".into()),
        ("ADMIN_ROUTE_RATE_LIMIT_RPD", "300".into()),
        ("ADMIN_KEYS_RATE_LIMIT_RPS", "0".into()),
        ("ADMIN_KEYS_RATE_LIMIT_RPM", "8".into()),
        ("ADMIN_KEYS_RATE_LIMIT_RPD", "0".into()),
        ("ADMIN_KEYS_MAX_BODY_BYTES", "512".into()),
        ("DISABLE_MODEL_SYNC", "1".into()),
        ("KEYS_FS_SYNC_INTERVAL_MS", "1".into()),
        ("PROVIDERS_FS_SYNC_INTERVAL_MS", "1".into()),
    ];
    set_rust_env(&rust_dir);
    for (k, v) in &limits_env {
        std::env::set_var(k, v);
    }

    let mut server = Server::new(ServerOptions::default());
    server.mount_with("/api/admin", vec![general_auth_middleware()], admin_router());
    server.mount_with("/admin", vec![general_auth_middleware()], admin_router());
    let rust_port = free_port();
    tokio::spawn(listen(server.compile(), rust_port, std::future::pending()));
    assert!(wait_for_port(rust_port, Duration::from_secs(10)).await);

    let ts = start_ts_server(&ts_dir, &limits_env).await;
    let ctx = Ctx { client: reqwest::Client::new(), rust_port, ts };

    let admin_h = format!("Bearer {ADMIN_KEY}");
    let admin: &[(&str, &str)] = &[("authorization", admin_h.as_str())];
    let user_h = format!("Bearer {USER_KEY}");
    let user: &[(&str, &str)] = &[("authorization", user_h.as_str())];
    let vol_ts: &[&str] = &["timestamp", "filePath"];

    // --- admin-only gate -----------------------------------------------------
    let r = ctx.step("tiers-no-key", call("GET", "/api/admin/tiers", &[], None), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 403);
    assert_eq!(r.json()["message"], "Admin access required.");
    let r = ctx.step("tiers-user-key", call("GET", "/api/admin/tiers", user, None), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 403);
    let r = ctx.step("tiers-bad-key", call("GET", "/admin/tiers", &[("x-api-key", "definitely-not-a-key")], None), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 403);
    for path in ["/admin/keys", "/admin/api-keys", "/admin/metrics/summary", "/admin/metrics/queues"] {
        let r = ctx.step(&format!("gate {path}"), call("GET", path, user, None), vol_ts, Ts::Compare).await;
        assert_eq!(r.status, 403, "{path}");
    }
    for path in ["/admin/providers", "/admin/users/generate-key", "/admin/api-keys/rotate", "/admin/models/refresh-provider-counts"] {
        let r = ctx.step(&format!("gate POST {path}"), call("POST", path, &[("api-key", USER_KEY)], Some(json!({}))), vol_ts, Ts::Compare).await;
        assert_eq!(r.status, 403, "{path}");
    }

    // --- tiers -----------------------------------------------------------------
    let r = ctx.step("tiers-list", call("GET", "/api/admin/tiers", admin, None), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 200);
    let body = r.json();
    assert_eq!(body["count"].as_u64().unwrap() as usize, body["entries"].as_array().unwrap().len());
    let free = body["entries"].as_array().unwrap().iter().find(|e| e["id"] == "free").unwrap().clone();
    assert_eq!(free["usage"], json!({"assignedKeys": 2, "adminKeys": 0, "userKeys": 2, "sampleUserIds": ["plain-user", "rotate-user"]}));

    let r = ctx.step("tier-get", call("GET", "/admin/tiers/enterprise", admin, None), vol_ts, Ts::Compare).await;
    assert_eq!((r.status, r.json()["entry"]["usage"]["adminKeys"].clone()), (200, json!(1)));
    let r = ctx.step("tier-get-missing", call("GET", "/admin/tiers/nope", admin, None), vol_ts, Ts::Compare).await;
    assert_eq!((r.status, r.json()["message"].clone()), (404, json!("Tier 'nope' not found.")));

    let mut custom = tiers["free"].clone();
    custom["rps"] = json!(7);
    custom["display_name"] = json!("Custom");
    let r = ctx.step("tier-create", call("PUT", "/admin/tiers/custom", admin, Some(json!({"tier": custom.clone()}))), vol_ts, Ts::Compare).await;
    assert_eq!((r.status, r.json()["message"].clone()), (201, json!("Tier created successfully.")));
    let r = ctx.step("tier-update", call("PUT", "/admin/tiers/custom", admin, Some(custom.clone())), vol_ts, Ts::Compare).await;
    assert_eq!((r.status, r.json()["message"].clone()), (200, json!("Tier updated successfully.")));
    let r = ctx.step("tier-put-invalid-json", raw_call("PUT", "/admin/tiers/custom", &[("authorization", &admin_h), ("content-type", "application/json")], "{nope"), vol_ts, Ts::Compare).await;
    assert_eq!((r.status, r.json()["message"].clone()), (400, json!("Invalid JSON payload.")));
    let r = ctx.step("tier-put-invalid", call("PUT", "/admin/tiers/custom", admin, Some(json!("not an object"))), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 400);
    let r = ctx.step("tier-patch", call("PATCH", "/admin/tiers/custom", admin, Some(json!({"tier": {"rps": 3}}))), vol_ts, Ts::Compare).await;
    assert_eq!((r.status, r.json()["entry"]["tier"]["rps"].clone()), (200, json!(3)));
    let r = ctx.step("tier-patch-missing", call("PATCH", "/admin/tiers/ghost", admin, Some(json!({"rps": 3}))), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 404);
    let r = ctx.step("tier-patch-bad", call("PATCH", "/admin/tiers/custom", admin, Some(json!([1, 2]))), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 400);

    let r = ctx.step("tiers-replace-invalid-json", raw_call("PUT", "/admin/tiers", &[("authorization", &admin_h)], "[["), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 400);
    let r = ctx.step("tiers-replace-empty", call("PUT", "/admin/tiers", admin, Some(json!({"tiers": {}}))), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 400);
    let r = ctx.step("tiers-replace-missing", call("PUT", "/admin/tiers", admin, Some(json!({"tiers": {"custom": custom.clone()}}))), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 409);
    let mut missing: Vec<Value> = r.json()["missingAssignedTierIds"].as_array().unwrap().clone();
    missing.sort_by_key(|v| v.as_str().unwrap().to_string());
    assert_eq!(missing, vec![json!("enterprise"), json!("free"), json!("spare")]);

    let r = ctx.step("tier-delete-assigned", call("DELETE", "/admin/tiers/spare", admin, None), vol_ts, Ts::Compare).await;
    assert_eq!((r.status, r.json()["usage"]["assignedKeys"].clone()), (409, json!(1)));
    let r = ctx.step("tier-delete-self-replacement", call("DELETE", "/admin/tiers/spare?replacementTier=spare", admin, None), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 400);
    let r = ctx.step("tier-delete-unknown-replacement", call("DELETE", "/admin/tiers/spare?replacement_tier=zzz", admin, None), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 400);
    let r = ctx.step("tier-delete-migrate", call("DELETE", "/admin/tiers/spare?replacementTier=custom", admin, None), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!((r.json()["reassignedKeys"].clone(), r.json()["replacementTierId"].clone()), (json!(1), json!("custom")));
    let r = ctx.step("tier-delete-missing", call("DELETE", "/admin/tiers/spare", admin, None), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 404);

    // --- providers / generate-key --------------------------------------------
    let r = ctx.step("provider-invalid", call("POST", "/admin/providers", admin, Some(json!({"providerId": "", "extra": 1}))), vol_ts, Ts::Compare).await;
    assert_eq!((r.status, r.json()["message"].clone()), (400, json!("Invalid provider payload.")));
    assert!(r.json()["details"].as_array().is_some_and(|d| !d.is_empty()));
    let r = ctx.step("provider-invalid-json", raw_call("POST", "/admin/providers", &[("authorization", &admin_h)], "{"), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 400);
    let base = format!("http://127.0.0.1:{mock_port}/v1");
    let r = ctx
        .step(
            "provider-add",
            call("POST", "/admin/providers", admin, Some(json!({"providerId": "openai-added", "providerBaseUrl": base, "apiKey": "sk-added-provider"}))),
            vol_ts,
            Ts::Compare,
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.text());
    let b = r.json();
    assert_eq!(b["message"], "Provider openai-added processed successfully.");
    assert_eq!(b["modelFetchStatus"], "Models fetched successfully (or no models applicable).");
    assert!(b["provider"]["models"].get("mock-model-a").is_some());
    assert_eq!(b["guidance"].as_array().unwrap().len(), 5);

    let vol_key: &[&str] = &["timestamp", "apiKey"];
    let r = ctx.step("generate-key", call("POST", "/admin/users/generate-key", admin, Some(json!({"userId": "fresh-user"}))), vol_key, Ts::Compare).await;
    assert_eq!((r.status, r.json()["tier"].clone()), (200, json!("free")));
    assert_eq!(r.json()["apiKey"].as_str().unwrap().len(), 64);
    let r = ctx.step("generate-key-dup", call("POST", "/admin/users/generate-key", admin, Some(json!({"userId": "fresh-user"}))), vol_key, Ts::Compare).await;
    assert_eq!((r.status, r.json()["reference"].clone()), (409, json!("User ID 'fresh-user' already has an API key.")));
    let r = ctx.step("generate-key-tier", call("POST", "/admin/users/generate-key", admin, Some(json!({"userId": "x2", "tier": "zzz"}))), vol_key, Ts::Compare).await;
    assert_eq!((r.status, r.json()["message"].clone()), (400, json!("Unknown tier 'zzz'.")));
    let r = ctx.step("generate-key-invalid", call("POST", "/admin/users/generate-key", admin, Some(json!({"userId": "x3", "role": "root"}))), vol_key, Ts::Compare).await;
    assert_eq!(r.status, 400);
    let r = ctx
        .step("generate-key-pro-admin", call("POST", "/admin/users/generate-key", admin, Some(json!({"userId": "x4", "tier": "pro", "role": "admin"}))), vol_key, Ts::Compare)
        .await;
    assert_eq!((r.status, r.json()["tier"].clone()), (200, json!("pro")));
    let x4_key = r.json()["apiKey"].as_str().unwrap().to_string();
    let r = send(&ctx.client, rust_port, &call("GET", "/admin/tiers/pro", &[("x-api-key", x4_key.as_str())], None)).await;
    assert_eq!(r.status, 200, "a generated admin key is an admin");

    // --- open key ingest ---------------------------------------------------------
    let r = ctx.step("ingest-content-type", raw_call("POST", "/admin/keys", &[("content-type", "text/plain")], "x"), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 415);
    let big = json!({"key": "k".repeat(600), "provider": "openai"});
    let r = ctx.step("ingest-too-large", call("POST", "/admin/keys", &[], Some(big)), vol_ts, Ts::Compare).await;
    assert_eq!((r.status, r.json()["message"].clone()), (413, json!("Request body exceeds 512 bytes.")));
    let r = ctx.step("ingest-invalid-json", raw_call("POST", "/admin/keys", &[("content-type", "application/json")], "{\"key\":"), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 400);
    let r = ctx.step("ingest-invalid-payload", call("POST", "/admin/keys", &[], Some(json!({"key": "short", "provider": "OpenAI!", "tier": 500}))), vol_ts, Ts::Compare).await;
    assert_eq!((r.status, r.json()["message"].clone()), (400, json!("Invalid key payload.")));
    assert!(r.json()["details"].as_array().unwrap().len() >= 2);
    assert!(!r.text().contains("short"), "validation errors must not echo the key");
    let r = ctx.step("ingest-whitespace", call("POST", "/admin/keys", &[], Some(json!({"key": "sk-abc def-123", "provider": "openai"}))), vol_ts, Ts::Compare).await;
    assert_eq!((r.status, r.json()["message"].clone()), (400, json!("Key must not contain whitespace.")));
    let r = ctx
        .step("ingest-ok", call("POST", "/admin/keys", user, Some(json!({"key": "  sk-ingested-key-0001  ", "provider": " OpenAI ", "tier": 2}))), vol_ts, Ts::Compare)
        .await;
    assert_eq!((r.status, r.json()["message"].clone()), (201, json!("Key logged successfully.")));
    let r = ctx.step("ingest-ok-2", call("POST", "/admin/keys", &[], Some(json!({"key": "sk-ingested-key-0002", "provider": "gemini"}))), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 201);
    // Rust only: a chunked body (no Content-Length) bigger than the cap is refused
    // before parsing (pretty-printed so its compact form would fit).
    let padded = format!("{{\"key\": \"sk-chunked-key-0003\", {}\"provider\": \"openai\"}}", " ".repeat(700));
    let resp = ctx
        .client
        .post(format!("http://127.0.0.1:{rust_port}/admin/keys"))
        .header("content-type", "application/json")
        .header("x-forwarded-for", "192.0.2.50")
        .body(reqwest::Body::wrap_stream(futures::stream::iter(vec![Ok::<_, std::io::Error>(padded.into_bytes())])))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 413);

    let vol_log: &[&str] = &["timestamp", "receivedAt"];
    let r = ctx.step("keys-log", call("GET", "/admin/keys", admin, None), vol_log, Ts::Compare).await;
    assert_eq!(r.status, 200);
    let b = r.json();
    assert_eq!((b["count"].clone(), b["total"].clone()), (json!(2), json!(2)));
    assert_eq!(b["entries"][0]["key"], "sk-ingested-key-0001");
    assert_eq!(b["entries"][0]["provider"], "openai");
    assert_eq!(b["entries"][0]["tier"], 2);
    assert_eq!(b["entries"][0]["userId"], "plain-user");
    assert_eq!(b["entries"][1]["userId"], Value::Null);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(rust_dir.join("logs").join("admin-keys.jsonl")).unwrap().permissions().mode();
        assert_eq!(mode & 0o077, 0, "admin-keys.jsonl must not be group/world readable");
    }
    // Provider keys never reach the error log.
    let err_log = std::fs::read_to_string(rust_dir.join("logs").join("api-errors.jsonl")).unwrap_or_default();
    assert!(!err_log.contains("sk-ingested-key") && !err_log.contains("sk-abc def"), "keys leaked into the error log");

    // Per-IP ingest limit (RPM 8): a fresh bucket via X-Forwarded-For from the
    // (trusted, loopback) peer.
    let mut last = None;
    for i in 0..9 {
        let r = ctx
            .step(
                &format!("ingest-burst-{i}"),
                call("POST", "/admin/keys", &[("x-forwarded-for", "198.51.100.7")], Some(json!({"key": "x", "provider": "openai"}))),
                vol_ts,
                Ts::Compare,
            )
            .await;
        last = Some(r);
    }
    let r = last.unwrap();
    assert_eq!(r.status, 429, "{}", r.text());
    assert!(r.header("retry-after").is_some());
    assert!(r.json()["error"].as_str().unwrap().starts_with("Rate limit exceeded"));

    // --- API key management ------------------------------------------------------
    let vol_list: &[&str] = &["timestamp", "currentDayRequestDate", "apiKeyMasked", "apiKeyHash"];
    let r = ctx.step("api-keys-list", call("GET", "/admin/api-keys", admin, None), vol_list, Ts::Compare).await;
    assert_eq!(r.status, 200);
    let entries = r.json()["entries"].as_array().unwrap().clone();
    assert_eq!(entries.len(), 6);
    let plain = entries.iter().find(|e| e["userId"] == "plain-user").unwrap();
    assert_eq!(plain["apiKeyHash"].as_str().unwrap().len(), 12);
    assert!(!plain["apiKeyMasked"].as_str().unwrap().contains(&USER_KEY[8..40]));
    assert_eq!(plain["tokenUsage"], 120);
    assert_eq!(plain["plan"]["id"], "free");
    assert!(!r.text().contains(USER_KEY), "full keys must not be listed");
    let r = ctx.step("api-keys-filter", call("GET", "/admin/api-keys?role=admin&tier=enterprise", admin, None), vol_list, Ts::Compare).await;
    assert_eq!(r.json()["count"], 1);
    let r = ctx.step("api-keys-filter-user", call("GET", "/admin/api-keys?userId=rotate-user", admin, None), vol_list, Ts::Compare).await;
    assert_eq!(r.json()["entries"][0]["userId"], "rotate-user");

    for route in ["revoke", "reset-usage", "settle-billing", "mark-paid", "update", "rotate"] {
        let path = format!("/admin/api-keys/{route}");
        let r = ctx.step(&format!("{route}-invalid"), call("POST", &path, admin, Some(json!({"bogus": true}))), vol_ts, Ts::Compare).await;
        assert_eq!(r.status, 400, "{route}");
        assert!(r.json()["details"].is_array(), "{route}");
        // Diverges: the TS let the JSON parse error fall into its 500 handler.
        let r = ctx.step(&format!("{route}-bad-json"), raw_call("POST", &path, &[("authorization", &admin_h)], "{"), vol_ts, Ts::Diverges).await;
        assert_eq!((r.status, r.json()["message"].clone()), (400, json!("Invalid JSON payload.")), "{route}");
    }
    let r = ctx.step("update-not-found", call("POST", "/admin/api-keys/update", admin, Some(json!({"userId": "ghost", "role": "admin"}))), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 404);
    let r = ctx.step("update-unknown-tier", call("POST", "/admin/api-keys/update", admin, Some(json!({"userId": "plain-user", "tier": "ghost"}))), vol_ts, Ts::Compare).await;
    assert_eq!((r.status, r.json()["message"].clone()), (400, json!("Unknown tier 'ghost'.")));
    let r = ctx.step("update", call("POST", "/admin/api-keys/update", admin, Some(json!({"userId": "plain-user", "tier": "pro"}))), vol_list, Ts::Compare).await;
    assert_eq!((r.status, r.json()["entry"]["tier"].clone()), (200, json!("pro")));
    let r = ctx.step("settle", call("POST", "/admin/api-keys/settle-billing", admin, Some(json!({"apiKey": USER_KEY}))), vol_list, Ts::Compare).await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json()["settled"]["tokenUsage"], 120);
    assert_eq!(r.json()["entry"]["outstandingTokenUsage"], 0);
    let r = ctx.step("mark-paid", call("POST", "/admin/api-keys/mark-paid", admin, Some(json!({"userId": "rotate-user"}))), vol_list, Ts::Compare).await;
    assert_eq!((r.status, r.json()["message"].clone()), (200, json!("Billing period settled.")));
    let r = ctx.step("reset", call("POST", "/admin/api-keys/reset-usage", admin, Some(json!({"userId": "plain-user"}))), vol_list, Ts::Compare).await;
    assert_eq!((r.status, r.json()["entry"]["tokenUsage"].clone()), (200, json!(0)));
    let r = ctx.step("reset-not-found", call("POST", "/admin/api-keys/reset-usage", admin, Some(json!({"apiKey": "not-a-real-key-123"}))), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 404);

    let vol_rot: &[&str] = &["timestamp", "currentDayRequestDate", "newKey", "apiKeyMasked", "apiKeyHash"];
    let r = ctx.step("rotate", call("POST", "/admin/api-keys/rotate", admin, Some(json!({"apiKey": ROTATE_KEY, "role": "user"}))), vol_rot, Ts::Compare).await;
    assert_eq!(r.status, 200, "{}", r.text());
    let new_key = r.json()["newKey"].as_str().unwrap().to_string();
    assert_eq!(new_key.len(), 64);
    assert_ne!(new_key, ROTATE_KEY);
    // Diverges: the TS `delete` was undone by the data manager's key preservation, so
    // the old key stayed valid and could be rotated again.
    let r = ctx.step("rotate-old-key-gone", call("POST", "/admin/api-keys/rotate", admin, Some(json!({"apiKey": ROTATE_KEY}))), vol_ts, Ts::Diverges).await;
    assert_eq!(r.status, 404);
    let resp = send(&ctx.client, rust_port, &call("POST", "/admin/api-keys/revoke", admin, Some(json!({"apiKey": new_key})))).await;
    assert_eq!((resp.status, resp.json()["entry"]["userId"].clone()), (200, json!("rotate-user")));
    if let Some(ts) = &ctx.ts {
        let _ = send(&ctx.client, ts.port, &call("POST", "/admin/api-keys/revoke", admin, Some(json!({"userId": "rotate-user"})))).await;
    }
    let r = ctx.step("revoke-by-user", call("POST", "/admin/api-keys/revoke", admin, Some(json!({"userId": "x4"}))), vol_list, Ts::Compare).await;
    assert_eq!((r.status, r.json()["message"].clone()), (200, json!("API key revoked.")));
    // Diverges (security fix): the revoked admin key no longer authenticates.
    let x4_h = format!("Bearer {x4_key}");
    let r = ctx.step("revoked-admin-key-refused", call("GET", "/admin/tiers", &[("authorization", x4_h.as_str())], None), vol_ts, Ts::Diverges).await;
    assert_eq!(r.status, 403);
    let r = ctx.step("revoke-again", call("POST", "/admin/api-keys/revoke", admin, Some(json!({"userId": "x4"}))), vol_ts, Ts::Diverges).await;
    assert_eq!(r.status, 404);
    let r = send(&ctx.client, rust_port, &call("GET", "/admin/api-keys", admin, None)).await;
    let users: Vec<Value> = r.json()["entries"].as_array().unwrap().iter().map(|e| e["userId"].clone()).collect();
    assert_eq!(users, vec![json!("admin-user"), json!("plain-user"), json!("spare-user"), json!("fresh-user")]);

    // --- metrics -------------------------------------------------------------------
    let r = ctx.step("metrics-providers", call("GET", "/admin/metrics/providers", admin, None), vol_ts, Ts::Compare).await;
    assert_eq!(r.status, 200);
    assert_eq!(
        r.json()["entries"][0],
        json!({"id": "openai-main", "disabled": false, "modelCount": 2, "errors": 2, "avg_response_time": 120.5, "avg_provider_latency": 80, "provider_score": 90})
    );
    let r = ctx.step("metrics-models", call("GET", "/admin/metrics/models", admin, None), vol_ts, Ts::Compare).await;
    assert_eq!(r.json()["entries"][1], json!({"id": "gpt-4o-mini", "providers": 1, "throughput": null, "capabilities": []}));
    let vol_summary: &[&str] = &["timestamp", "uptimeSeconds", "queues", "fleet", "errorLog"];
    // Diverges: the TS still counts the "revoked" keys its data manager restored.
    let r = ctx.step("metrics-summary", call("GET", "/admin/metrics/summary", admin, None), vol_summary, Ts::Diverges).await;
    assert_eq!(r.status, 200);
    let b = r.json();
    assert_eq!(b["providers"], json!({"total": 3, "enabled": 2, "disabled": 1}));
    assert_eq!(b["models"]["providersPerModel"], json!({"2": 1, "1": 1}));
    assert_eq!(b["keys"]["total"], 4);
    assert_eq!(b["fleet"]["total"], 1);
    assert!(b["errorLog"]["totalLines"].as_u64().unwrap() > 0);
    let r = ctx.step("metrics-queues", call("GET", "/admin/metrics/queues", admin, None), &["timestamp", "entries", "count", "summary"], Ts::Compare).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["summary"]["totalQueues"], r.json()["count"]);
    let r = ctx.step("metrics-fleet", call("GET", "/admin/metrics/fleet", admin, None), &["timestamp", "entries"], Ts::Compare).await;
    assert_eq!((r.status, r.json()["count"].clone()), (200, json!(1)));
    let r = ctx.step("refresh-counts", call("POST", "/admin/models/refresh-provider-counts", admin, None), vol_ts, Ts::Compare).await;
    assert_eq!((r.status, r.json()["message"].clone()), (200, json!("Successfully refreshed provider counts in models.json.")));

    // --- admin route limit (RPD 300) ----------------------------------------------
    for port in std::iter::once(rust_port).chain(ctx.ts.as_ref().map(|t| t.port)) {
        let started = Instant::now();
        let mut denied = None;
        for _ in 0..400 {
            let r = send(&ctx.client, port, &call("GET", "/admin/tiers/free", admin, None)).await;
            if r.status == 429 {
                denied = Some(r);
                break;
            }
        }
        let r = denied.expect("admin route limit never triggered");
        assert_eq!(r.json()["message"], "Admin route limit exceeded (300 RPD).");
        assert!(r.header("retry-after").and_then(|v| v.parse::<u64>().ok()).is_some_and(|s| s >= 1));
        eprintln!("admin burst on port {port}: {:?}", started.elapsed());
    }

    anygpt_api::modules::data_manager::data_manager().flush_pending_writes().await;
    let on_disk: Value = serde_json::from_str(&std::fs::read_to_string(rust_dir.join("keys.json")).unwrap()).unwrap();
    assert_eq!(on_disk[USER_KEY]["tier"], "pro");
    assert_eq!(on_disk[ROTATE_KEY]["disabled"], true);
    assert!(on_disk[ROTATE_KEY]["revokedAt"].is_string());
    assert_eq!(on_disk[&x4_key]["disabled"], true);
}
