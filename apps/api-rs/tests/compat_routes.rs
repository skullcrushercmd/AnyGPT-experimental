//! End-to-end checks of the protocol-compatibility routers — `routes/anthropic.ts`
//! (`/v3/v3/messages`), `routes/gemini.ts` (`/v2/models/:modelId/generateContent`,
//! `/v2/interactions`), `routes/groq.ts` (`/v4/v4/chat/completions`),
//! `routes/ollama.ts` (`/v5/v5/api/chat`) and `routes/openrouter.ts`
//! (`/v6/v6/chat/completions`) — over a real compat server on 127.0.0.1, a temp data
//! dir, the real message handler and an OpenAI-compatible axum mock upstream. Ends with
//! a concurrent throughput run.
//!
//! With `LEGACY_TS_COMPARE=1` (and `bun` on the PATH) the TypeScript server runs on its
//! own copy of the fixture and every shared step is sent to both servers; status,
//! `Retry-After` and the normalized JSON bodies must match. Steps marked `Diverges` are
//! intentional fixes (listed at the step).

mod legacy_harness;

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use anygpt_api::providers::handler::{initialize_handler_data_with, InitOptions};
use anygpt_api::routes::anthropic::anthropic_router;
use anygpt_api::routes::gemini::gemini_router;
use anygpt_api::routes::groq::groq_router;
use anygpt_api::routes::ollama::ollama_router;
use anygpt_api::routes::openrouter::openrouter_router;
use anygpt_api::support::compat::{listen, Server, ServerOptions};
use legacy_harness::*;

const MAIN_KEY: &str = "main000000000000000000000000000000000000000000000000000000000000a1";
const RESTRICTED_KEY: &str = "restricted0000000000000000000000000000000000000000000000000000b2";
const TIGHT_KEY: &str = "tight00000000000000000000000000000000000000000000000000000000c3";
const LOAD_KEY: &str = "load000000000000000000000000000000000000000000000000000000000000d4";
const OTHER_KEY: &str = "other00000000000000000000000000000000000000000000000000000000e5";

#[derive(Clone, Copy, PartialEq)]
enum Ts {
    Compare,
    /// Intentional difference: only the Rust reply is checked.
    Diverges,
}

struct Ctx {
    client: reqwest::Client,
    rust_port: u16,
    ts: Option<TsServer>,
}

const VOLATILE: &[&str] = &[
    "timestamp",
    "id",
    "created",
    "created_at",
    "total_duration",
    "eval_duration",
    "completion_time",
    "total_time",
    "_latency_ms",
    "x_groq",
];

impl Ctx {
    async fn step(&self, name: &str, c: Call, mode: Ts) -> (Reply, Option<Reply>) {
        let rust = send(&self.client, self.rust_port, &c).await;
        let mut ts_reply = None;
        if let Some(ts) = &self.ts {
            let t = send(&self.client, ts.port, &c).await;
            match mode {
                Ts::Compare => compare(name, &rust, &t, VOLATILE),
                Ts::Diverges => eprintln!("[{name}] intentional difference: rust {} {} / ts {} {}", rust.status, rust.text(), t.status, t.text()),
            }
            ts_reply = Some(t);
        }
        (rust, ts_reply)
    }
    async fn check(&self, name: &str, c: Call) -> Reply {
        self.step(name, c, Ts::Compare).await.0
    }
}

fn fixture(mock_port: u16) -> (Value, Value, Value, Value) {
    let model = |id: &str| json!({"id": id, "token_generation_speed": 50, "response_times": [], "errors": 0, "consecutive_errors": 0});
    let providers = json!([
        {"id": "openai-ok", "apiKey": "prov-key-ok", "provider_url": format!("http://127.0.0.1:{mock_port}/ok/v1/chat/completions"),
         "streamingCompatible": true, "models": {"gpt-4o": model("gpt-4o"), "gpt-4o-mini": model("gpt-4o-mini")},
         "avg_response_time": null, "avg_provider_latency": null, "errors": 0, "provider_score": null, "disabled": false},
        {"id": "openai-fail", "apiKey": "prov-key-fail", "provider_url": format!("http://127.0.0.1:{mock_port}/fail/v1/chat/completions"),
         "streamingCompatible": true, "models": {"fail-model": model("fail-model")},
         "avg_response_time": null, "avg_provider_latency": null, "errors": 0, "provider_score": null, "disabled": false},
    ]);
    let m = |id: &str| json!({"id": id, "object": "model", "owned_by": "openai", "providers": 1, "capabilities": ["text"]});
    let models = json!({"object": "list", "data": [m("gpt-4o"), m("gpt-4o-mini"), m("fail-model")]});
    let mut tiers = base_tiers();
    let mut restricted = tiers["free"].clone();
    restricted["allowed_models"] = json!(["gpt-4o"]);
    tiers["restricted"] = restricted;
    let mut tight = tiers["free"].clone();
    tight["rps"] = json!(0);
    tight["rpm"] = json!(1);
    tight["rpd"] = json!(0);
    tiers["tight"] = tight;
    let keys = json!({
        MAIN_KEY: key_record("main-user", "user", "pro"),
        RESTRICTED_KEY: key_record("restricted-user", "user", "restricted"),
        TIGHT_KEY: key_record("tight-user", "user", "tight"),
        LOAD_KEY: key_record("load-user", "user", "enterprise"),
        OTHER_KEY: key_record("other-user", "user", "pro"),
    });
    (providers, models, tiers, keys)
}

fn tamper(token: &str) -> String {
    let (payload, sig) = token.split_once('.').unwrap();
    let mut chars: Vec<char> = sig.chars().collect();
    chars[0] = if chars[0] == 'A' { 'B' } else { 'A' };
    format!("{payload}.{}", chars.into_iter().collect::<String>())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn compat_routes_end_to_end() {
    let root = tempfile::tempdir().unwrap();
    let (rust_dir, ts_dir) = (root.path().join("rust"), root.path().join("ts"));
    let (mock_port, mock) = start_mock().await;
    let (providers, models, tiers, keys) = fixture(mock_port);
    write_fixture(&rust_dir, &providers, &models, &tiers, &keys);
    write_fixture(&ts_dir, &providers, &models, &tiers, &keys);

    let extra_env: Vec<(&str, String)> = vec![
        ("INTERACTIONS_SIGNING_SECRET", "legacy-interactions-secret".into()),
        ("KEYS_FS_SYNC_INTERVAL_MS", "1".into()),
        ("PROVIDERS_FS_SYNC_INTERVAL_MS", "1".into()),
        ("DISABLE_MODEL_SYNC", "1".into()),
    ];
    set_rust_env(&rust_dir);
    for (k, v) in &extra_env {
        std::env::set_var(k, v);
    }
    initialize_handler_data_with(InitOptions { schema_dir: Some(API_DIR.into()), refresh_models_file: false, ..Default::default() }).await.unwrap();

    let mut server = Server::new(ServerOptions::default());
    server.mount("/v3", anthropic_router());
    server.mount("/v2", gemini_router());
    server.mount("/v4", groq_router());
    server.mount("/v5", ollama_router());
    server.mount("/v6", openrouter_router());
    let rust_port = free_port();
    tokio::spawn(listen(server.compile(), rust_port, std::future::pending()));
    assert!(wait_for_port(rust_port, Duration::from_secs(10)).await);

    let ts = start_ts_server(&ts_dir, &extra_env).await;
    let ctx = Ctx { client: reqwest::Client::new(), rust_port, ts };

    let chat = |model: &str| json!({"model": model, "messages": [{"role": "user", "content": "Say hello"}]});
    let bearer = format!("Bearer {MAIN_KEY}");
    let auth: &[(&str, &str)] = &[("authorization", bearer.as_str())];
    let restricted_bearer = format!("Bearer {RESTRICTED_KEY}");
    let restricted: &[(&str, &str)] = &[("authorization", restricted_bearer.as_str())];
    let x_api: &[(&str, &str)] = &[("x-api-key", MAIN_KEY)];
    let goog: &[(&str, &str)] = &[("x-goog-api-key", MAIN_KEY)];

    // --- Anthropic (/v3/v3/messages) ------------------------------------------------
    let p = "/v3/v3/messages";
    let r = ctx.check("anthropic-missing-key", call("POST", p, &[], Some(chat("gpt-4o")))).await;
    assert_eq!((r.status, r.json()["error"]["type"].clone()), (401, json!("authentication_error")));
    let r = ctx.check("anthropic-bad-key", call("POST", p, &[("x-api-key", "nope-not-a-key")], Some(chat("gpt-4o")))).await;
    assert_eq!(r.status, 401);
    assert!(r.json()["error"]["message"].as_str().unwrap().starts_with("Invalid API Key."));
    let r = ctx.check("anthropic-bearer-ignored", call("POST", p, auth, Some(chat("gpt-4o")))).await;
    assert_eq!(r.status, 401);
    let r = ctx.check("anthropic-invalid-json", raw_call("POST", p, &[("x-api-key", MAIN_KEY), ("content-type", "application/json")], "{nope")).await;
    assert_eq!((r.status, r.json()["error"]["message"].clone()), (400, json!("Invalid JSON payload.")));
    let r = ctx.check("anthropic-missing-model", call("POST", p, x_api, Some(json!({"messages": [{"role": "user", "content": "x"}]})))).await;
    assert_eq!((r.status, r.json()["error"]["message"].clone()), (400, json!("Missing or invalid model parameter.")));
    let r = ctx.check("anthropic-empty-messages", call("POST", p, x_api, Some(json!({"model": "gpt-4o", "messages": []})))).await;
    assert_eq!(r.status, 400);
    let r = ctx.check("anthropic-first-role", call("POST", p, x_api, Some(json!({"model": "gpt-4o", "messages": [{"role": "assistant", "content": "x"}]})))).await;
    assert_eq!((r.status, r.json()["error"]["message"].clone()), (400, json!("First message must have role 'user'.")));
    let r = ctx.check("anthropic-restricted", call("POST", p, &[("x-api-key", RESTRICTED_KEY)], Some(chat("gpt-4o-mini")))).await;
    assert_eq!((r.status, r.json()["error"]["code"].clone()), (403, json!("model_not_allowed")));
    let r = ctx.check("anthropic-ok", call("POST", p, x_api, Some(chat("gpt-4o")))).await;
    assert_eq!(r.status, 200, "{}", r.text());
    let b = r.json();
    assert!(b["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(b["content"], json!([{"type": "text", "text": "Hello"}]));
    assert_eq!(b["usage"], json!({"input_tokens": 3, "output_tokens": 2}));
    assert_eq!((b["stop_reason"].clone(), b["model"].clone()), (json!("end_turn"), json!("gpt-4o")));
    let r = ctx.check("anthropic-unknown-model", call("POST", p, x_api, Some(chat("no-such-model")))).await;
    assert_eq!((r.status, r.json()["error"]["type"].clone()), (404, json!("not_found_error")));
    // Diverges: the TS relayed the provider's "Unauthorized: ..." as the client's 401.
    let (r, _) = ctx.step("anthropic-provider-auth-failure", call("POST", p, x_api, Some(chat("fail-model"))), Ts::Diverges).await;
    assert_eq!(r.status, 503, "{}", r.text());
    assert!(!r.text().contains("upstream provider key revoked"), "provider error text leaked");

    // --- Groq (/v4/v4/chat/completions) ---------------------------------------------
    let p = "/v4/v4/chat/completions";
    let r = ctx.check("groq-missing-key", call("POST", p, &[], Some(chat("gpt-4o")))).await;
    assert_eq!((r.status, r.json()["error"]["code"].clone()), (401, json!("invalid_api_key")));
    let r = ctx.check("groq-bad-key", call("POST", p, &[("authorization", "Bearer nope-not-a-key")], Some(chat("gpt-4o")))).await;
    assert_eq!(r.status, 401);
    let r = ctx.check("groq-invalid-json", raw_call("POST", p, &[("authorization", &bearer), ("content-type", "application/json")], "[")).await;
    assert_eq!((r.status, r.json()["error"]["code"].clone()), (400, json!("invalid_json")));
    // Diverges: a body extractMessageFromRequestBody rejects was a 500 in the TS.
    let (r, _) = ctx.step("groq-no-messages", call("POST", p, auth, Some(json!({"model": "gpt-4o"}))), Ts::Diverges).await;
    assert_eq!((r.status, r.json()["error"]["code"].clone()), (400, json!("invalid_request")));
    let r = ctx.check("groq-restricted", call("POST", p, restricted, Some(chat("gpt-4o-mini")))).await;
    assert_eq!(r.status, 403);
    let r = ctx.check("groq-ok", call("POST", p, auth, Some(chat("gpt-4o")))).await;
    assert_eq!(r.status, 200, "{}", r.text());
    let b = r.json();
    assert_eq!(b["choices"][0]["message"], json!({"role": "assistant", "content": "Hello"}));
    assert_eq!((b["usage"]["prompt_tokens"].clone(), b["usage"]["total_tokens"].clone()), (json!(3), json!(5)));
    assert!(b["x_groq"]["id"].as_str().unwrap().starts_with("req_"));
    let r = ctx.check("groq-unknown-model", call("POST", p, auth, Some(chat("no-such-model")))).await;
    assert_eq!((r.status, r.json()["error"]["code"].clone()), (404, json!("model_not_found")));

    // --- Ollama (/v5/v5/api/chat) ---------------------------------------------------
    let p = "/v5/v5/api/chat";
    let r = ctx.check("ollama-missing-key", call("POST", p, &[], Some(chat("gpt-4o")))).await;
    assert_eq!((r.status, r.json()["error"].as_str().unwrap().starts_with("Unauthorized: Missing or invalid Bearer token.")), (401, true));
    let r = ctx.check("ollama-missing-model", call("POST", p, auth, Some(json!({"messages": [{"role": "user", "content": "x"}]})))).await;
    assert_eq!(r.status, 400);
    let r = ctx.check("ollama-empty-messages", call("POST", p, auth, Some(json!({"model": "gpt-4o", "messages": []})))).await;
    assert_eq!(r.status, 400);
    let r = ctx.check("ollama-invalid-json", raw_call("POST", p, &[("authorization", &bearer), ("content-type", "application/json")], "{")).await;
    assert_eq!(r.status, 400);
    let r = ctx.check("ollama-ok", call("POST", p, auth, Some(chat("gpt-4o")))).await;
    assert_eq!(r.status, 200, "{}", r.text());
    let b = r.json();
    assert_eq!((b["done"].clone(), b["message"]["content"].clone(), b["eval_count"].clone()), (json!(true), json!("Hello"), json!(2)));
    let r = ctx.check("ollama-unknown-model", call("POST", p, auth, Some(chat("no-such-model")))).await;
    assert_eq!(r.status, 404);
    let r = ctx.check("ollama-restricted", call("POST", p, restricted, Some(chat("gpt-4o-mini")))).await;
    assert_eq!(r.status, 403);

    // --- OpenRouter (/v6/v6/chat/completions) ---------------------------------------
    let p = "/v6/v6/chat/completions";
    let r = ctx.check("openrouter-missing-key", call("POST", p, &[], Some(chat("openai/gpt-4o")))).await;
    assert_eq!((r.status, r.json()["error"]["code"].clone()), (401, json!("invalid_auth_header")));
    let r = ctx.check("openrouter-bad-key", call("POST", p, &[("authorization", "Bearer nope-not-a-key")], Some(chat("openai/gpt-4o")))).await;
    assert_eq!(r.status, 401);
    let r = ctx.check("openrouter-invalid-model", call("POST", p, auth, Some(chat("openai/")))).await;
    assert_eq!((r.status, r.json()["error"]["code"].clone()), (400, json!("invalid_model")));
    let r = ctx.check("openrouter-restricted", call("POST", p, restricted, Some(chat("openai/gpt-4o-mini")))).await;
    assert_eq!(r.status, 403);
    mock.bodies.lock().clear();
    let body = json!({
        "model": "openai/gpt-4o",
        "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "Say hello"}],
        "temperature": 0.3,
        "max_tokens": 32,
        "reasoning_effort": "low",
    });
    let r = ctx.check("openrouter-ok", call("POST", p, &[("authorization", &bearer), ("x-image-fetch-referer", "https://example.com/page")], Some(body))).await;
    assert_eq!(r.status, 200, "{}", r.text());
    let b = r.json();
    assert_eq!((b["model"].clone(), b["_base_model_used"].clone(), b["_provider_id"].clone()), (json!("openai/gpt-4o"), json!("gpt-4o"), json!("openai-ok")));
    assert_eq!(b["choices"][0]["finish_reason"], "stop");
    assert!(b["id"].as_str().unwrap().starts_with("or-"));
    let upstream = mock.bodies.lock().iter().rev().find(|b| b["model"] == "gpt-4o").cloned().unwrap();
    assert_eq!(upstream["temperature"], 0.3);
    let r = ctx.check("openrouter-unknown-model", call("POST", p, auth, Some(chat("x/no-such-model")))).await;
    assert_eq!((r.status, r.json()["error"]["message"].clone()), (404, json!("Unknown model: 'x/no-such-model'. Please use one of the available models.")));
    let (r, _) = ctx.step("openrouter-no-messages", call("POST", p, auth, Some(json!({"model": "gpt-4o", "messages": "x"}))), Ts::Diverges).await;
    assert_eq!(r.status, 400);

    // --- Gemini (/v2) -------------------------------------------------------------------
    let p = "/v2/models/gpt-4o/generateContent";
    let contents = json!({"contents": [{"role": "user", "parts": [{"text": "Say hello"}]}], "generationConfig": {"temperature": 0.1}});
    let r = ctx.check("gemini-missing-key", call("POST", p, &[], Some(contents.clone()))).await;
    assert_eq!((r.status, r.json()["error"]["status"].clone()), (401, json!("UNAUTHENTICATED")));
    let r = ctx.check("gemini-bad-key", call("POST", p, &[("x-goog-api-key", "nope-not-a-key")], Some(contents.clone()))).await;
    assert_eq!(r.status, 401);
    let r = ctx.check("gemini-restricted", call("POST", "/v2/models/gpt-4o-mini/generateContent", &[("x-goog-api-key", RESTRICTED_KEY)], Some(contents.clone()))).await;
    assert_eq!(r.status, 403);
    let r = ctx.check("gemini-no-contents", call("POST", p, goog, Some(json!({"contents": []})))).await;
    assert_eq!((r.status, r.json()["error"]["status"].clone()), (400, json!("INVALID_ARGUMENT")));
    let r = ctx.check("gemini-unsupported-contents", call("POST", p, goog, Some(json!({"contents": [{"parts": [{"video": 1}]}]})))).await;
    assert_eq!(r.status, 400);
    let r = ctx.check("gemini-invalid-json", raw_call("POST", p, &[("x-goog-api-key", MAIN_KEY), ("content-type", "application/json")], "{")).await;
    assert_eq!(r.status, 400);
    // Diverges: the TS always attached an `audio` object, which made the handler require
    // `audio_output` from every model (a 500 on text models).
    let (r, _) = ctx.step("gemini-ok", call("POST", p, goog, Some(contents.clone())), Ts::Diverges).await;
    assert_eq!(r.status, 200, "{}", r.text());
    let b = r.json();
    assert_eq!(b["candidates"][0]["content"], json!({"parts": [{"text": "Hello"}], "role": "model"}));
    assert_eq!(b["usageMetadata"], json!({"totalTokenCount": 5, "promptTokenCount": 3, "candidatesTokenCount": 2}));
    let r = ctx.check("gemini-unknown-model", call("POST", "/v2/models/no-such-model/generateContent", goog, Some(contents.clone()))).await;
    assert_eq!((r.status, r.json()["error"]["status"].clone()), (404, json!("NOT_FOUND")));

    let r = ctx.check("interactions-missing-input", call("POST", "/v2/interactions", goog, Some(json!({"model": "deep-research-x"})))).await;
    assert_eq!((r.status, r.json()["error"]["message"].clone()), (400, json!("model and input are required.")));
    // Diverges: the TS `scryptSync(key, secret, 32, { N: 2^15, r: 8 })` needs 32 MiB,
    // which is over Node's / Bun's default `maxmem`, so the TS answered 500 ("Failed to
    // create interaction.") for every create and poll. The Rust scrypt has no such cap.
    let (r, ts_reply) = ctx
        .step("interactions-create", call("POST", "/v2/interactions", goog, Some(json!({"model": "deep-research-pro", "input": "research x"}))), Ts::Diverges)
        .await;
    assert_eq!((r.status, r.json()["status"].clone()), (200, json!("processing")));
    let rust_token = r.json()["id"].as_str().unwrap().to_string();
    let ts_token = ts_reply.filter(|t| t.status == 200).map(|t| t.json()["id"].as_str().unwrap_or_default().to_string());
    // Tokens are byte-compatible: each server verifies the other's (same secret).
    let poll = |token: &str, key: &str| call("GET", &format!("/v2/interactions/{token}"), &[("x-goog-api-key", key)], None).clone();
    let r = send(&ctx.client, rust_port, &poll(&tamper(&rust_token), MAIN_KEY)).await;
    assert_eq!((r.status, r.json()["error"]["message"].clone()), (400, json!("Invalid interaction_id signature.")));
    let r = send(&ctx.client, rust_port, &poll(&rust_token, OTHER_KEY)).await;
    assert_eq!(r.status, 500, "a token bound to another key is refused: {}", r.text());
    // No Gemini provider is configured: the poll fails before any upstream call.
    let r = send(&ctx.client, rust_port, &poll(&rust_token, MAIN_KEY)).await;
    assert_eq!((r.status, r.json()["error"]["message"].clone()), (500, json!("Internal server error.")));
    if let (Some(ts), Some(ts_token)) = (&ctx.ts, ts_token) {
        for (name, token, key) in [("tampered", tamper(&ts_token), MAIN_KEY), ("other-key", ts_token.clone(), OTHER_KEY), ("no-provider", ts_token.clone(), MAIN_KEY)] {
            let t = send(&ctx.client, ts.port, &poll(&token, key)).await;
            let rr = send(&ctx.client, rust_port, &poll(&token, key)).await;
            compare(&format!("interactions-poll-{name} (TS token)"), &rr, &t, VOLATILE);
        }
    }

    // --- per-key completion limit (tier "tight": 1 RPM) -----------------------------
    let tight_bearer = format!("Bearer {TIGHT_KEY}");
    let r = ctx.check("tight-1", call("POST", "/v4/v4/chat/completions", &[("authorization", tight_bearer.as_str())], Some(chat("gpt-4o")))).await;
    assert_eq!(r.status, 200);
    let r = ctx.check("tight-2", call("POST", "/v4/v4/chat/completions", &[("authorization", tight_bearer.as_str())], Some(chat("gpt-4o")))).await;
    assert_eq!((r.status, r.json()["error"]["code"].clone()), (429, json!("rate_limit_exceeded")));
    assert!(r.header("retry-after").is_some());
    for (name, path, headers) in [
        ("tight-anthropic", "/v3/v3/messages", vec![("x-api-key", TIGHT_KEY)]),
        ("tight-gemini", "/v2/models/gpt-4o/generateContent", vec![("x-goog-api-key", TIGHT_KEY)]),
        ("tight-ollama", "/v5/v5/api/chat", vec![("authorization", tight_bearer.as_str())]),
        ("tight-openrouter", "/v6/v6/chat/completions", vec![("authorization", tight_bearer.as_str())]),
    ] {
        let body = if path.starts_with("/v2") { contents.clone() } else { chat("gpt-4o") };
        let r = ctx.check(name, call("POST", path, &headers, Some(body))).await;
        assert_eq!(r.status, 429, "{name}: {}", r.text());
    }

    // --- throughput -------------------------------------------------------------------
    let calls_before = mock.chat_calls.load(Ordering::SeqCst);
    let load_bearer = format!("Bearer {LOAD_KEY}");
    let total = 400usize;
    let started = Instant::now();
    let mut tasks = Vec::new();
    for i in 0..total {
        let client = ctx.client.clone();
        let (path, headers, body): (&str, Vec<(String, String)>, Value) = match i % 5 {
            0 => ("/v3/v3/messages", vec![("x-api-key".into(), LOAD_KEY.into())], chat("gpt-4o")),
            1 => ("/v2/models/gpt-4o/generateContent", vec![("x-goog-api-key".into(), LOAD_KEY.into())], contents.clone()),
            2 => ("/v4/v4/chat/completions", vec![("authorization".into(), load_bearer.clone())], chat("gpt-4o")),
            3 => ("/v5/v5/api/chat", vec![("authorization".into(), load_bearer.clone())], chat("gpt-4o")),
            _ => ("/v6/v6/chat/completions", vec![("authorization".into(), load_bearer.clone())], chat("openai/gpt-4o")),
        };
        let c = Call { method: "POST", path: path.into(), headers: [headers, vec![("content-type".into(), "application/json".into())]].concat(), body: Some(body.to_string()) };
        tasks.push(tokio::spawn(async move { send(&client, rust_port, &c).await.status }));
    }
    let statuses: Vec<u16> = futures::future::join_all(tasks).await.into_iter().map(|r| r.unwrap()).collect();
    let elapsed = started.elapsed();
    let ok = statuses.iter().filter(|s| **s == 200).count();
    eprintln!("throughput: {total} requests ({ok} ok) in {elapsed:?} = {:.0} req/s", total as f64 / elapsed.as_secs_f64());
    assert_eq!(ok, total, "non-200 statuses: {:?}", statuses.iter().filter(|s| **s != 200).collect::<Vec<_>>());
    assert_eq!(mock.chat_calls.load(Ordering::SeqCst) - calls_before, total);

    // Usage was accounted for every completion.
    anygpt_api::modules::data_manager::data_manager().flush_pending_writes().await;
    let keys_now = anygpt_api::modules::data_manager::data_manager().load(anygpt_api::modules::data_manager::DataType::Keys).await;
    assert_eq!(keys_now[LOAD_KEY]["requestCount"].as_f64().unwrap(), 4.0 + total as f64);
    assert_eq!(keys_now[LOAD_KEY]["tokenUsage"].as_f64().unwrap(), 120.0 + 5.0 * total as f64);
}
