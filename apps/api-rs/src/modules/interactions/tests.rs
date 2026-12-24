//! Parity tests against tokens minted by the TS module under bun
//! (`parity-scripts/interactions_fixture.ts`, secret `test-secret-123`).

use super::*;
use serde_json::{json, Value};

const SECRET: &str = "test-secret-123";

fn fixture() -> Value {
    serde_json::from_str(include_str!("parity_fixture.json")).unwrap()
}

// The env secret is not touched (other modules' tests read it); the API-key hash
// secret is passed explicitly through the crate-private entry points.
fn verify(token: &str, key: &str, secret: &str) -> anyhow::Result<InteractionTokenPayload> {
    verify_interaction_token_inner(token, key, secret, Some(SECRET))
}

// Fixture tokens were minted on 2026-12-24 with a short TTL; verify them at a fixed time.
fn verify_fx(token: &str, key: &str, secret: &str) -> anyhow::Result<InteractionTokenPayload> {
    verify_interaction_token_at(token, key, secret, Some(SECRET), 1_798_110_000_000)
}

fn create(req: &InteractionRequest, key: &str, client: InteractionTokenClient, ttl: i64, dm: Option<&str>) -> String {
    create_interaction_token_inner(req, key, client, ttl, SECRET, SECRET, dm).unwrap()
}

#[test]
fn verifies_ts_tokens_and_rejects_bad_ones() {
    let fx = fixture();
    let token = fx["token"].as_str().unwrap();
    let payload = verify_fx(token, "sk-user-key", SECRET).unwrap();
    assert_eq!(payload.client, InteractionTokenClient::OpenaiChat);
    assert_eq!(payload.display_model.as_deref(), Some("deep-research-gemini-2.5-pro"));
    assert_eq!(payload.request.input, "research ü things");
    assert_eq!(payload.request.agent.as_deref(), Some("deep-research"));
    // Re-serialising the decoded payload reproduces the TS JSON byte for byte.
    let ts_payload: Value = serde_json::from_str(fx["payload"].as_str().unwrap()).unwrap();
    let ours = serde_json::to_string(&json!({
        "v": 1, "exp": ts_payload["exp"], "apiKeyHash": payload.api_key_hash,
        "request": payload.request, "client": payload.client, "display_model": payload.display_model,
    }))
    .unwrap();
    assert_eq!(ours, fx["payload"].as_str().unwrap());

    let minimal = fx["minimal"].as_str().unwrap();
    let errs = &fx["errs"];
    let msg = |r: anyhow::Result<InteractionTokenPayload>| r.unwrap_err().to_string();
    assert_eq!(msg(verify_fx(minimal, "other", SECRET)), errs["wrongKey"].as_str().unwrap());
    assert_eq!(msg(verify_fx("abc", "k2", SECRET)), errs["badFormat"].as_str().unwrap());
    // TS threw a RangeError here (500); ours is the 400-class message.
    let bad_sig = format!("{}.AAAA", minimal.split('.').next().unwrap());
    assert_eq!(msg(verify_fx(&bad_sig, "k2", SECRET)), "Invalid interaction_id signature.");
    let tampered = format!("{}x.{}", minimal.split('.').next().unwrap(), minimal.split('.').nth(1).unwrap());
    assert_eq!(msg(verify_fx(&tampered, "k2", SECRET)), "Invalid interaction_id signature.");
    assert_eq!(msg(verify_fx(minimal, "k2", "wrong-secret")), "Invalid interaction_id signature.");
    assert!(verify_fx(minimal, "k2", SECRET).is_ok());
}

#[test]
fn round_trips_and_expires() {
    let req = InteractionRequest {
        model: "gemini-2.5-pro".into(),
        input: "q".into(),
        tools: None,
        response_format: None,
        generation_config: Some(json!({"temperature": 0.2})),
        agent: None,
        reasoning: None,
    };
    let token = create(&req, "sk-a", InteractionTokenClient::Gemini, 60, None);
    let payload = verify(&token, "sk-a", SECRET).unwrap();
    assert_eq!(payload.request, req);
    assert_eq!(payload.display_model, None);
    let expired = create(&req, "sk-a", InteractionTokenClient::Gemini, -5, None);
    assert_eq!(verify(&expired, "sk-a", SECRET).unwrap_err().to_string(), fixture()["errs"]["expired"].as_str().unwrap());
    // Without the env secret the public API refuses, like the TS.
    if std::env::var("INTERACTIONS_SIGNING_SECRET").is_err() {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let err = rt.block_on(verify_interaction_token_async(token.clone(), "sk-a".into(), SECRET.into())).unwrap_err();
        assert_eq!(err.to_string(), "Missing INTERACTIONS_SIGNING_SECRET for interactions polling.");
    }
}

#[test]
fn pure_helpers_match_ts() {
    let fx = fixture();
    for case in fx["normalize"].as_array().unwrap() {
        let got = normalize_deep_research_model(case["model"].as_str().unwrap(), case["agent"].as_str());
        assert_eq!(got.model, case["v"]["model"].as_str().unwrap(), "{case}");
        assert_eq!(got.agent.as_deref(), case["v"]["agent"].as_str(), "{case}");
    }
    for case in fx["formats"].as_array().unwrap() {
        let f = if case["f"].is_null() { None } else { Some(&case["f"]) };
        assert_eq!(extract_openai_response_format(f).unwrap_or(Value::Null), case["v"], "{case}");
    }
    assert_eq!(base64_url_decode("eyJhIjoxfQ"), br#"{"a":1}"#.to_vec());
}

#[test]
fn gemini_key_pick_and_body() {
    let providers = json!([
        {"id": "gemini-1", "apiKey": "g1"},
        {"id": "google", "apiKey": "g2", "disabled": true},
        {"id": "openai", "apiKey": "o"},
        {"id": "gemini-2"}
    ]);
    assert_eq!(pick_gemini_provider_key_from(&providers).unwrap(), "g1");
    assert_eq!(
        pick_gemini_provider_key_from(&json!([])).unwrap_err().to_string(),
        "No configured Gemini provider API key available."
    );
    let req = InteractionRequest {
        model: "m".into(),
        input: "i".into(),
        tools: Some(vec![]),
        response_format: Some(json!("str")),
        generation_config: Some(json!({"x": 1})),
        agent: Some("deep-research".into()),
        reasoning: Some(json!({"effort": "low"})),
    };
    assert_eq!(build_interaction_body(&req), json!({"model": "m", "input": "i", "generation_config": {"x": 1}}));
}

#[tokio::test]
async fn execute_posts_to_upstream_and_reports_errors() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let mut seen = Vec::new();
        for status in ["200 OK", "429 Too Many Requests"] {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 65536];
            let mut total = 0;
            loop {
                let n = sock.read(&mut buf[total..]).await.unwrap();
                total += n;
                let text = String::from_utf8_lossy(&buf[..total]).to_string();
                if let Some(idx) = text.find("\r\n\r\n") {
                    let len: usize = text
                        .lines()
                        .find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse().unwrap()))
                        .unwrap_or(0);
                    if total >= idx + 4 + len {
                        seen.push(text);
                        break;
                    }
                }
                if n == 0 {
                    break;
                }
            }
            let body = if status.starts_with("200") { r#"{"outputs":[{"text":"done"}]}"# } else { "slow down" };
            let resp = format!("HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len());
            sock.write_all(resp.as_bytes()).await.unwrap();
        }
        seen
    });
    let base = format!("http://{addr}");
    let req = InteractionRequest {
        model: "m".into(),
        input: "i".into(),
        tools: None,
        response_format: None,
        generation_config: None,
        agent: None,
        reasoning: None,
    };
    let ok = execute_gemini_interaction_at(&base, &req, Some("key-1")).await.unwrap();
    assert_eq!(ok["outputs"][0]["text"], "done");
    let err = execute_gemini_interaction_at(&base, &req, Some("key-1")).await.unwrap_err().to_string();
    assert_eq!(err, "Gemini Interactions API failed: [429 Too Many Requests] slow down");
    let seen = server.await.unwrap();
    assert!(seen[0].starts_with("POST /interactions "));
    assert!(seen[0].to_ascii_lowercase().contains("x-goog-api-key: key-1"));
    assert!(seen[0].ends_with(r#"{"model":"m","input":"i"}"#));
}
