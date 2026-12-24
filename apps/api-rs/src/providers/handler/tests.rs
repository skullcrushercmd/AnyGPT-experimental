//! Integration tests of the handler: a temp data dir (providers/keys/models), and
//! OpenAI-compatible axum mocks on 127.0.0.1:0 that can succeed, fail (429/500/401),
//! stream SSE, or answer with an empty body.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::response::Response;
use bytes::Bytes;
use futures::StreamExt;
use parking_lot::Mutex;
use serde_json::{json, Value};

use super::*;
use crate::modules::data_manager::{DataManagerConfig, DataType};
use crate::modules::error_classification::DetailedError;
use crate::providers::interfaces::IMessage;

pub(crate) const USER_KEY_FREE: &str = "user-key-free-0001";
pub(crate) const USER_KEY_ENT: &str = "user-key-enterprise-0001";

#[derive(Clone, Debug)]
pub(crate) enum Behavior {
    Ok(&'static str),
    Status(u16, &'static str),
    Empty,
}

pub(crate) struct MockState {
    behavior: Mutex<Behavior>,
    hits: AtomicUsize,
    stream_hits: AtomicUsize,
    last_body: Mutex<Value>,
    last_auth: Mutex<String>,
}

pub(crate) struct Mock {
    pub url: String,
    state: Arc<MockState>,
    handle: tokio::task::JoinHandle<()>,
}

impl Drop for Mock {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

impl Mock {
    pub(crate) fn set(&self, b: Behavior) {
        *self.state.behavior.lock() = b;
    }
    pub(crate) fn hits(&self) -> usize {
        self.state.hits.load(Ordering::SeqCst)
    }
}

async fn mock_handler(State(state): State<Arc<MockState>>, req: Request) -> Response {
    state.hits.fetch_add(1, Ordering::SeqCst);
    *state.last_auth.lock() = req.headers().get("authorization").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    let body = axum::body::to_bytes(req.into_body(), 1 << 20).await.unwrap_or_default();
    let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    *state.last_body.lock() = body.clone();
    let stream = body.get("stream") == Some(&Value::Bool(true));
    let behavior = state.behavior.lock().clone();
    match behavior {
        Behavior::Status(code, message) => Response::builder()
            .status(code)
            .header("content-type", "application/json")
            .body(Body::from(json!({"error": {"message": message, "type": "error"}}).to_string()))
            .unwrap(),
        Behavior::Empty if !stream => json_reply(json!({
            "id": "x", "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}]
        })),
        Behavior::Empty => sse_reply(vec!["data: [DONE]\n\n".to_string()]),
        Behavior::Ok(text) if !stream => json_reply(json!({
            "id": "chatcmpl-1", "object": "chat.completion", "model": body.get("model").cloned().unwrap_or(Value::Null),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
        })),
        Behavior::Ok(text) => {
            state.stream_hits.fetch_add(1, Ordering::SeqCst);
            let mid = text.char_indices().nth(text.chars().count() / 2).map(|(i, _)| i).unwrap_or(0);
            let mut events = Vec::new();
            for piece in [&text[..mid], &text[mid..]] {
                events.push(format!(
                    "data: {}\n\n",
                    json!({"id": "c1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": null}]})
                ));
            }
            events.push(format!(
                "data: {}\n\n",
                json!({"id": "c1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            ));
            events.push("data: [DONE]\n\n".into());
            sse_reply(events)
        }
    }
}

fn json_reply(v: Value) -> Response {
    Response::builder().status(200).header("content-type", "application/json").body(Body::from(v.to_string())).unwrap()
}

fn sse_reply(events: Vec<String>) -> Response {
    let stream = futures::stream::iter(events.into_iter().map(|e| Ok::<_, std::convert::Infallible>(Bytes::from(e))));
    Response::builder().status(200).header("content-type", "text/event-stream").body(Body::from_stream(stream)).unwrap()
}

pub(crate) async fn mock(b: Behavior) -> Mock {
    let state = Arc::new(MockState {
        behavior: Mutex::new(b),
        hits: AtomicUsize::new(0),
        stream_hits: AtomicUsize::new(0),
        last_body: Mutex::new(Value::Null),
        last_auth: Mutex::new(String::new()),
    });
    let app = axum::Router::new().fallback(mock_handler).with_state(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Mock { url: format!("http://{addr}/v1"), state, handle }
}

pub(crate) fn provider(id: &str, url: &str, models: &[&str], streaming: bool) -> Value {
    let mut m = serde_json::Map::new();
    for model in models {
        m.insert(
            model.to_string(),
            json!({"id": model, "token_generation_speed": 50, "response_times": [], "errors": 0, "consecutive_errors": 0,
                   "avg_response_time": null, "avg_provider_latency": null, "avg_token_speed": null}),
        );
    }
    json!({"id": id, "apiKey": format!("sk-provider-secret-{id}-0000000000"), "provider_url": url, "models": m,
           "avg_response_time": null, "avg_provider_latency": null, "errors": 0, "provider_score": null,
           "disabled": false, "streamingCompatible": streaming})
}

pub(crate) struct Env {
    pub dir: tempfile::TempDir,
    pub dm: DataManager,
    pub h: Arc<MessageHandler>,
}

pub(crate) fn models_file(models: &[&str]) -> Value {
    json!({"object": "list", "data": models.iter().map(|m| json!({"id": m, "object": "model", "capabilities": ["text", "tool_calling"]})).collect::<Vec<_>>()})
}

fn write(dir: &Path, name: &str, v: &Value) -> std::path::PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, serde_json::to_string_pretty(v).unwrap()).unwrap();
    p
}

pub(crate) fn keys_file() -> Value {
    json!({
        USER_KEY_FREE: {"userId": "u-free", "tokenUsage": 0, "requestCount": 0, "role": "user", "tier": "free"},
        USER_KEY_ENT: {"userId": "u-ent", "tokenUsage": 0, "requestCount": 0, "role": "user", "tier": "enterprise"},
    })
}

pub(crate) async fn env_with(providers: Vec<Value>, models: &[&str], cfg: HandlerConfig) -> Env {
    // A data cache as in production: with a 0ms TTL, the data manager's shared
    // in-flight loads can hand a pre-save snapshot to the next update (reported).
    env_with_cache(providers, models, cfg, 5_000).await
}

pub(crate) async fn env_with_cache(providers: Vec<Value>, models: &[&str], cfg: HandlerConfig, cache_ttl_ms: u64) -> Env {
    let dir = tempfile::tempdir().unwrap();
    let pf = write(dir.path(), "providers.json", &Value::Array(providers));
    let kf = write(dir.path(), "keys.json", &keys_file());
    let mf = write(dir.path(), "models.json", &models_file(models));
    let mut dcfg = DataManagerConfig::with_files(pf, kf, mf);
    dcfg.tmp_dir = dir.path().join(".tmp");
    dcfg.providers_fs_sync_interval_ms = 0;
    dcfg.keys_fs_sync_interval_ms = 0;
    dcfg.cache_ttl_ms = cache_ttl_ms;
    // Filesystem as the primary store (no Redis here): a Redis-preferred manager writes
    // every filesystem-fallback load back to the file, racing newer saves (reported).
    dcfg.source_preference = crate::modules::data_manager::SourcePreference::Filesystem;
    let dm = DataManager::new(dcfg, None);
    let models_v = dm.load(DataType::Models).await;
    let h = MessageHandler::new(HandlerInit { cfg: Arc::new(cfg), dm: dm.clone(), redis: None, models: (*models_v).clone(), provider_ids: vec![] });
    Env { dir, dm, h }
}

pub(crate) fn test_cfg() -> HandlerConfig {
    let mut c = HandlerConfig::from_env();
    c.rate_limit_total_wait_budget_ms = 0.0;
    c.provider_stats_flush_ms = 10;
    c
}

pub(crate) fn user_msg(model: &str, text: &str) -> Vec<IMessage> {
    vec![serde_json::from_value(json!({"role": "user", "content": text, "model": {"id": model}})).unwrap()]
}

pub(crate) async fn providers_json(env: &Env) -> Vec<Value> {
    env.h.flush_all_provider_stats().await;
    env.dm.load(DataType::Providers).await.as_array().cloned().unwrap_or_default()
}

pub(crate) fn find<'a>(providers: &'a [Value], id: &str) -> &'a Value {
    providers.iter().find(|p| p["id"] == id).unwrap_or_else(|| panic!("provider {id} missing"))
}

pub(crate) fn opts() -> HandleOptions {
    HandleOptions { skip_queue: true, request_id: Some("req-1".into()), ..Default::default() }
}

#[tokio::test]
async fn non_stream_failover_usage_and_stats() {
    let a = mock(Behavior::Status(500, "upstream exploded")).await;
    let b = mock(Behavior::Ok("Hello from B")).await;
    let env = env_with(vec![provider("openai-a", &a.url, &["gpt-4o-mini"], true), provider("openai-b", &b.url, &["gpt-4o-mini"], true)], &["gpt-4o-mini"], test_cfg())
        .await;
    let r = env.h.handle_messages(&user_msg("gpt-4o-mini", "hi there"), "gpt-4o-mini", USER_KEY_ENT, opts()).await.unwrap();
    assert_eq!(r.response, "Hello from B");
    assert_eq!(r.provider_id, "openai-b");
    assert_eq!((r.prompt_tokens, r.completion_tokens, r.token_usage), (11.0, 7.0, 18.0));
    assert_eq!(a.hits(), 1, "first candidate tried once");
    assert_eq!(b.state.last_auth.lock().as_str(), "Bearer sk-provider-secret-openai-b-0000000000");
    assert_eq!(b.state.last_body.lock()["model"], "gpt-4o-mini");

    let providers = providers_json(&env).await;
    let pa = find(&providers, "openai-a");
    assert_eq!(pa["models"]["gpt-4o-mini"]["consecutive_errors"], 1);
    assert_eq!(pa["errors"], 1);
    assert!(pa["lastError"].as_str().unwrap().contains("upstream exploded"));
    assert!(pa["lastErrorAt"].is_number());
    let pb = find(&providers, "openai-b");
    let samples = pb["models"]["gpt-4o-mini"]["response_times"].as_array().unwrap();
    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0]["input_tokens"], 11);
    assert_eq!(samples[0]["request_id"], "req-1");
    assert!(samples[0].get("apiKey").is_none());
    assert_eq!(samples[0]["apiKeyHash"].as_str().unwrap().len(), 12);
    assert!(pb["provider_score"].is_number());
    assert!(pb.get("lastError").is_none());
    let raw = serde_json::to_string(&providers).unwrap();
    assert!(!raw.contains(USER_KEY_ENT), "user API key must not be persisted");
}

#[tokio::test]
async fn invalid_arguments_unknown_model_and_bad_key() {
    let a = mock(Behavior::Ok("x")).await;
    let env = env_with(vec![provider("openai-a", &a.url, &["gpt-4o-mini"], true)], &["gpt-4o-mini"], test_cfg()).await;
    let e = env.h.handle_messages(&[], "gpt-4o-mini", USER_KEY_ENT, opts()).await.unwrap_err();
    assert_eq!(e.to_string(), "Invalid arguments");
    let e = env.h.handle_messages(&user_msg("nope", "x"), "nope-model", USER_KEY_ENT, opts()).await.unwrap_err();
    let d = e.downcast_ref::<DetailedError>().unwrap();
    assert_eq!(d.fields["code"], "model_not_found");
    assert_eq!(e.to_string(), "Model not found: nope-model. No provider (active or disabled) supports model nope-model.");
    let e = env.h.handle_messages(&user_msg("gpt-4o-mini", "x"), "openai/GPT-4o-mini", "missing-key", opts()).await.unwrap_err();
    assert_eq!(e.to_string(), "Unauthorized: API key not found.");
    let mut s = env.h.handle_streaming_messages(user_msg("gpt-4o-mini", "x"), "gpt-4o-mini", "missing-key", opts());
    let first = s.next().await.unwrap().unwrap_err();
    assert_eq!(first.to_string(), "Unauthorized: API key not found.");
    assert!(s.next().await.is_none());
    assert_eq!(a.hits(), 0);
}

#[tokio::test]
async fn all_failures_build_descriptive_error() {
    let a = mock(Behavior::Status(500, "boom one")).await;
    let b = mock(Behavior::Status(500, "boom two")).await;
    let env = env_with(vec![provider("openai-a", &a.url, &["gpt-4o-mini"], true), provider("openai-b", &b.url, &["gpt-4o-mini"], true)], &["gpt-4o-mini"], test_cfg())
        .await;
    let e = env.h.handle_messages(&user_msg("gpt-4o-mini", "hi"), "gpt-4o-mini", USER_KEY_ENT, opts()).await.unwrap_err();
    let d = e.downcast_ref::<DetailedError>().unwrap();
    assert!(d.message.starts_with("Failed to process request: 2 provider(s) attempted for model gpt-4o-mini, all failed. Last error: "), "{}", d.message);
    assert_eq!(d.fields["attemptedProviders"], json!(["openai-a", "openai-b"]));
    assert_eq!(d.fields["lastProviderId"], "openai-b");
    assert_eq!(d.fields["candidateProviders"], 2);
    assert_eq!(d.fields["allSkippedByRateLimit"], false);
    assert_eq!((a.hits(), b.hits()), (1, 1));
}

#[tokio::test]
async fn auto_disable_after_repeated_failures_and_reenable() {
    let x = mock(Behavior::Status(500, "upstream exploded")).await;
    let env = env_with(vec![provider("openai-x", &x.url, &["m1", "m2"], true)], &["m1", "m2"], test_cfg()).await;
    for i in 0..5 {
        let e = env.h.handle_messages(&user_msg("m1", "hi"), "m1", USER_KEY_ENT, opts()).await.unwrap_err();
        assert!(e.to_string().contains("Failed to process request"), "attempt {i}: {e}");
        env.h.flush_all_provider_stats().await;
    }
    assert_eq!(x.hits(), 5);
    let providers = providers_json(&env).await;
    let px = find(&providers, "openai-x");
    assert_eq!(px["models"]["m1"]["consecutive_errors"], 5);
    assert_eq!(px["models"]["m1"]["disabled"], true);
    assert_eq!(px["models"]["m1"]["disable_count"], 1);
    assert!(px["models"]["m1"]["disabled_at"].is_number());
    assert_eq!(px["disabled"], false, "one disabled model does not disable the provider");

    // A disabled model is still tried (temporarily re-enabled) when nothing else serves it,
    // and a success re-enables it and clears the failure state.
    x.set(Behavior::Ok("x back"));
    let r = env.h.handle_messages(&user_msg("m1", "hi"), "m1", USER_KEY_ENT, opts()).await.unwrap();
    assert_eq!(r.response, "x back");
    let providers = providers_json(&env).await;
    let px = find(&providers, "openai-x");
    assert_eq!(px["models"]["m1"]["disabled"], false);
    assert_eq!(px["models"]["m1"]["consecutive_errors"], 0);
    assert_eq!(px["models"]["m1"]["disable_count"], 0);
    assert!(px["models"]["m1"].get("disabled_at").is_none());
    assert!(px.get("lastError").is_none());
}

#[tokio::test]
async fn provider_disabled_after_two_models_unless_last_one() {
    let env = env_with(
        vec![
            provider("openai-x", "http://127.0.0.1:9/v1", &["m1", "m2"], true),
            provider("openai-z", "http://127.0.0.1:9/v1", &["m2"], true),
            provider("openai-solo", "http://127.0.0.1:9/v1", &["s1", "s2"], true),
        ],
        &["m1", "m2", "s1", "s2"],
        test_cfg(),
    )
    .await;
    for (pid, model) in [("openai-x", "m1"), ("openai-x", "m2"), ("openai-solo", "s1"), ("openai-solo", "s2")] {
        for _ in 0..5 {
            env.h.update_stats_in_background(pid, model, None, true, Some(json!({"message": "upstream exploded"})));
        }
    }
    let providers = providers_json(&env).await;
    let px = find(&providers, "openai-x");
    assert_eq!(px["models"]["m1"]["disabled"], true);
    assert_eq!(px["models"]["m2"]["disabled"], true);
    assert_eq!(px["disabled"], true, "openai-z still covers m2");
    assert_eq!(px["disabled_reason"], "upstream exploded");
    let solo = find(&providers, "openai-solo");
    assert_eq!(solo["models"]["s2"]["disabled"], true);
    assert_eq!(solo["disabled"], false, "disabling would leave s2 without an active provider");
    // Zero-quota errors disable at once.
    env.h.update_stats_in_background("openai-z", "m2", None, true, Some(json!({"message": "Quota exceeded for metric x, limit: 0, free_tier"})));
    let providers = providers_json(&env).await;
    let pz = find(&providers, "openai-z");
    assert_eq!(pz["disabled"], true);
    assert_eq!(pz["models"]["m2"]["disabled"], true);
    assert_eq!(pz["models"]["m2"]["consecutive_errors"], 5);
    // A model-access error removes the model instead of counting.
    env.h.update_stats_in_background("openai-solo", "s1", None, true, Some(json!({"message": "The model `s1` does not exist or you do not have access to it.", "status": 404})));
    let providers = providers_json(&env).await;
    let solo = find(&providers, "openai-solo");
    assert!(solo["models"].get("s1").is_none(), "{solo}");
}

#[tokio::test]
async fn rate_limit_sets_cooldown_learns_rate_and_fails_over() {
    // Note: the shared classifier (errorClassification) only treats some texts as rate
    // limits (e.g. `rate_limit`, `resource_exhausted`); a bare "429 Too Many Requests"
    // is not one, in the TS as well.
    let a = mock(Behavior::Status(429, "rate_limit_exceeded: Please retry in 20s.")).await;
    let b = mock(Behavior::Ok("from b")).await;
    let env = env_with(vec![provider("openai-a", &a.url, &["gpt-4o-mini"], true), provider("openai-b", &b.url, &["gpt-4o-mini"], true)], &["gpt-4o-mini"], test_cfg())
        .await;
    let r = env.h.handle_messages(&user_msg("gpt-4o-mini", "hi"), "gpt-4o-mini", USER_KEY_ENT, opts()).await.unwrap();
    assert_eq!(r.provider_id, "openai-b");
    let r = env.h.handle_messages(&user_msg("gpt-4o-mini", "again"), "gpt-4o-mini", USER_KEY_ENT, opts()).await.unwrap();
    assert_eq!(r.provider_id, "openai-b");
    assert_eq!(a.hits(), 1, "the rate-limited key is cooling down");
    let providers = providers_json(&env).await;
    let pa = find(&providers, "openai-a");
    assert_eq!(pa["models"]["gpt-4o-mini"]["consecutive_errors"], 0, "429s do not count toward auto-disable");
    assert_eq!(pa["models"]["gpt-4o-mini"]["rate_limit_rps"], 0.05);
    assert_eq!(pa["models"]["gpt-4o-mini"]["disabled"], false);
    // Only cooled-down candidates left: the error says so and carries retry-after.
    b.set(Behavior::Status(429, "rate_limit_exceeded: Please retry in 30s."));
    let _ = env.h.handle_messages(&user_msg("gpt-4o-mini", "x"), "gpt-4o-mini", USER_KEY_ENT, opts()).await;
    let e = env.h.handle_messages(&user_msg("gpt-4o-mini", "x"), "gpt-4o-mini", USER_KEY_ENT, opts()).await.unwrap_err();
    let d = e.downcast_ref::<DetailedError>().unwrap();
    assert_eq!(d.fields["allSkippedByRateLimit"], true, "{}", d.message);
    assert!(d.message.contains("are temporarily unavailable (2 rate-limited/cooling down"), "{}", d.message);
    assert!(d.fields["retryAfterMs"].as_f64().unwrap() >= 1000.0);
}

#[tokio::test]
async fn cooldown_wait_retries_within_budget() {
    let a = mock(Behavior::Ok("after wait")).await;
    let mut cfg = test_cfg();
    cfg.rate_limit_total_wait_budget_ms = 5_000.0;
    let env = env_with(vec![provider("openai-a", &a.url, &["gpt-4o-mini"], true)], &["gpt-4o-mini"], cfg).await;
    env.h.state.set_api_key_cooldown_for_model("sk-provider-secret-openai-a-0000000000", "gpt-4o-mini", Some(300.0)).await;
    let started = std::time::Instant::now();
    let r = env.h.handle_messages(&user_msg("gpt-4o-mini", "hi"), "gpt-4o-mini", USER_KEY_ENT, opts()).await.unwrap();
    assert_eq!(r.response, "after wait");
    assert!(started.elapsed() >= std::time::Duration::from_millis(250), "{:?}", started.elapsed());
    assert_eq!(a.hits(), 1);
}

#[tokio::test]
async fn invalid_credentials_disable_provider_and_redact() {
    let a = mock(Behavior::Status(401, "Your API key is invalid (sk-proj-abcdefghijklmnopqrstuvwxyz123456)")).await;
    let b = mock(Behavior::Ok("ok b")).await;
    let env = env_with(vec![provider("openai-a", &a.url, &["gpt-4o-mini"], true), provider("openai-b", &b.url, &["gpt-4o-mini"], true)], &["gpt-4o-mini"], test_cfg())
        .await;
    let r = env.h.handle_messages(&user_msg("gpt-4o-mini", "hi"), "gpt-4o-mini", USER_KEY_ENT, opts()).await.unwrap();
    assert_eq!(r.provider_id, "openai-b");
    let providers = providers_json(&env).await;
    let pa = find(&providers, "openai-a");
    assert_eq!(pa["disabled"], true);
    let last = pa["lastError"].as_str().unwrap();
    assert!(!last.contains("abcdefghijklmnop"), "{last}");
    assert!(env.h.state.get_provider_fast_skip_remaining_ms("openai-a").is_some());
}

#[tokio::test]
async fn empty_result_counts_as_failure() {
    let a = mock(Behavior::Empty).await;
    let b = mock(Behavior::Ok("non-empty")).await;
    let env = env_with(vec![provider("openai-a", &a.url, &["gpt-4o-mini"], true), provider("openai-b", &b.url, &["gpt-4o-mini"], true)], &["gpt-4o-mini"], test_cfg())
        .await;
    let r = env.h.handle_messages(&user_msg("gpt-4o-mini", "hi"), "gpt-4o-mini", USER_KEY_ENT, opts()).await.unwrap();
    assert_eq!(r.provider_id, "openai-b");
    let providers = providers_json(&env).await;
    assert_eq!(find(&providers, "openai-a")["models"]["gpt-4o-mini"]["consecutive_errors"], 1);
}

pub(crate) async fn collect(mut s: HandlerStream) -> (Vec<StreamEvent>, Option<anyhow::Error>) {
    let mut events = Vec::new();
    while let Some(item) = s.next().await {
        match item {
            Ok(e) => events.push(e),
            Err(e) => return (events, Some(e)),
        }
    }
    (events, None)
}

#[tokio::test]
async fn stream_normalized_with_failover() {
    let a = mock(Behavior::Status(500, "stream setup failed")).await;
    let b = mock(Behavior::Ok("Hello stream")).await;
    let env = env_with(vec![provider("openai-a", &a.url, &["gpt-4o-mini"], true), provider("openai-b", &b.url, &["gpt-4o-mini"], true)], &["gpt-4o-mini"], test_cfg())
        .await;
    let o = HandleOptions { disable_passthrough: true, ..opts() };
    let (events, err) = collect(env.h.handle_streaming_messages(user_msg("gpt-4o-mini", "hi"), "gpt-4o-mini", USER_KEY_ENT, o)).await;
    assert!(err.is_none(), "{err:?}");
    let text: String = events.iter().filter_map(|e| if let StreamEvent::Chunk(c) = e { Some(c.chunk.clone()) } else { None }).collect();
    assert_eq!(text, "Hello stream");
    let StreamEvent::Final(f) = events.last().unwrap() else { panic!("no final") };
    assert_eq!(f.response, "Hello stream");
    assert_eq!(f.provider_id, "openai-b");
    assert_eq!(f.finish_reason.as_deref(), Some("stop"));
    assert!(f.prompt_tokens.unwrap() > 0.0 && f.completion_tokens.unwrap() > 0.0);
    assert_eq!(b.state.stream_hits.load(Ordering::SeqCst), 1);
    let providers = providers_json(&env).await;
    assert_eq!(find(&providers, "openai-a")["models"]["gpt-4o-mini"]["consecutive_errors"], 1);
    assert_eq!(find(&providers, "openai-b")["models"]["gpt-4o-mini"]["response_times"].as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn stream_passthrough() {
    let a = mock(Behavior::Ok("Raw passthrough")).await;
    let env = env_with(vec![provider("openai-a", &a.url, &["gpt-4o-mini"], true)], &["gpt-4o-mini"], test_cfg()).await;
    let (mut events, err) = collect(env.h.handle_streaming_messages(user_msg("gpt-4o-mini", "hi"), "gpt-4o-mini", USER_KEY_ENT, opts())).await;
    assert!(err.is_none());
    assert_eq!(events.len(), 1);
    let StreamEvent::Passthrough { provider_id, passthrough, prompt_tokens, .. } = events.remove(0) else { panic!("expected passthrough") };
    assert_eq!(provider_id, "openai-a");
    assert_eq!(passthrough.mode.as_str(), "openai-chat-sse");
    assert!(prompt_tokens > 0.0);
    let body = passthrough.upstream.text().await.unwrap();
    assert!(body.contains("Raw ") && body.contains("[DONE]"), "{body}");
}

#[tokio::test]
async fn stream_simulated_for_non_streaming_provider() {
    let a = mock(Behavior::Ok("Simulated héllo ✓ stream")).await;
    let env = env_with(vec![provider("openai-a", &a.url, &["gpt-4o-mini"], false)], &["gpt-4o-mini"], test_cfg()).await;
    let mut o = opts();
    o.message_overrides.insert("max_tokens".into(), json!(42));
    let (events, err) = collect(env.h.handle_streaming_messages(user_msg("gpt-4o-mini", "hi"), "gpt-4o-mini", USER_KEY_ENT, o)).await;
    assert!(err.is_none(), "{err:?}");
    let chunks: Vec<String> = events.iter().filter_map(|e| if let StreamEvent::Chunk(c) = e { Some(c.chunk.clone()) } else { None }).collect();
    assert!(chunks.iter().all(|c| c.chars().count() <= 5));
    assert_eq!(chunks.concat(), "Simulated héllo ✓ stream");
    let StreamEvent::Final(f) = events.last().unwrap() else { panic!() };
    assert_eq!((f.prompt_tokens, f.completion_tokens, f.token_usage), (Some(11.0), Some(7.0), 18.0));
    assert_eq!(a.state.stream_hits.load(Ordering::SeqCst), 0);
    let body = a.state.last_body.lock().clone();
    assert!(body.get("max_tokens").is_some() || body.get("max_completion_tokens").is_some(), "overrides reach the provider: {body}");
}

#[tokio::test]
async fn stream_error_after_visible_output_does_not_fail_over() {
    let app = axum::Router::new().fallback(|| async {
        let first = Bytes::from(format!("data: {}\n\n", json!({"choices": [{"index": 0, "delta": {"content": "partial"}}]})));
        let rest = async {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            Err::<Bytes, std::io::Error>(std::io::Error::other("cut"))
        };
        let stream = futures::stream::iter(vec![Ok::<_, std::io::Error>(first)]).chain(futures::stream::once(rest));
        Response::builder().status(200).header("content-type", "text/event-stream").body(Body::from_stream(stream)).unwrap()
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let b = mock(Behavior::Ok("full answer")).await;
    let env = env_with(vec![provider("openai-a", &url, &["gpt-4o-mini"], true), provider("openai-b", &b.url, &["gpt-4o-mini"], true)], &["gpt-4o-mini"], test_cfg())
        .await;
    let o = HandleOptions { disable_passthrough: true, ..opts() };
    let (events, err) = collect(env.h.handle_streaming_messages(user_msg("gpt-4o-mini", "hi"), "gpt-4o-mini", USER_KEY_ENT, o)).await;
    let text: String = events.iter().filter_map(|e| if let StreamEvent::Chunk(c) = e { Some(c.chunk.clone()) } else { None }).collect();
    assert_eq!(text, "partial");
    assert!(err.is_some(), "mid-stream failure surfaces as an error");
    assert_eq!(b.hits(), 0, "no second provider is appended to partial output");
    server.abort();
}

#[tokio::test]
async fn tier_score_gating() {
    let hi = mock(Behavior::Ok("from high")).await;
    let lo = mock(Behavior::Ok("from low")).await;
    let mut ph = provider("openai-high", &hi.url, &["gpt-4o-mini"], true);
    ph["avg_response_time"] = json!(500);
    ph["avg_provider_latency"] = json!(40);
    let mut pl = provider("openai-low", &lo.url, &["gpt-4o-mini"], true);
    pl["avg_response_time"] = json!(6000);
    pl["avg_provider_latency"] = json!(2500);
    let mut cfg = test_cfg();
    // Keep the seeded scores for the whole test (no flush recomputes them).
    cfg.provider_stats_flush_ms = 600_000;
    let env = env_with(vec![ph, pl], &["gpt-4o-mini"], cfg).await;
    let snapshot = env.h.providers_snapshot().await;
    let scores: Vec<f64> = snapshot.iter().map(|p| env.h.get_effective_provider_score(p).unwrap()).collect();
    assert_eq!(scores, vec![100.0, 67.0]);
    for _ in 0..10 {
        let r = env.h.handle_messages(&user_msg("gpt-4o-mini", "hi"), "gpt-4o-mini", USER_KEY_FREE, opts()).await.unwrap();
        assert_eq!(r.provider_id, "openai-low", "free tier (max score 70) gets the low-score provider first");
        let r = env.h.handle_messages(&user_msg("gpt-4o-mini", "hi"), "gpt-4o-mini", USER_KEY_ENT, opts()).await.unwrap();
        assert_eq!(r.provider_id, "openai-high", "enterprise tier (min score 85) gets the high-score provider");
    }
}

#[tokio::test]
async fn concurrent_requests_lose_no_stats() {
    let a = mock(Behavior::Ok("parallel")).await;
    let env = env_with(vec![provider("openai-a", &a.url, &["gpt-4o-mini"], true)], &["gpt-4o-mini"], test_cfg()).await;
    let mut tasks = Vec::new();
    for i in 0..40 {
        let h = env.h.clone();
        tasks.push(tokio::spawn(async move {
            h.handle_messages(&user_msg("gpt-4o-mini", &format!("hi {i}")), "gpt-4o-mini", USER_KEY_ENT, opts()).await
        }));
    }
    for t in tasks {
        t.await.unwrap().unwrap();
    }
    let providers = providers_json(&env).await;
    assert_eq!(find(&providers, "openai-a")["models"]["gpt-4o-mini"]["response_times"].as_array().unwrap().len(), 40);
    assert_eq!(env.h.pending_provider_stats_updates(), 0);
}

#[tokio::test]
async fn non_stream_deadline_bounds_a_hung_provider() {
    let app = axum::Router::new().fallback(|| async {
        tokio::time::sleep(std::time::Duration::from_secs(30)).await;
        "never"
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let mut cfg = test_cfg();
    cfg.request_deadline_ms = 1_200.0;
    let env = env_with(vec![provider("openai-slow", &url, &["gpt-4o-mini"], true)], &["gpt-4o-mini"], cfg).await;
    let started = std::time::Instant::now();
    let e = env.h.handle_messages(&user_msg("gpt-4o-mini", "hi"), "gpt-4o-mini", USER_KEY_ENT, opts()).await.unwrap_err();
    assert!(started.elapsed() < std::time::Duration::from_secs(5), "took {:?}", started.elapsed());
    assert!(e.to_string().contains("Request deadline exceeded (1200ms)"), "{e}");
    server.abort();
}

/// Starts a throwaway redis-server, when one is installed.
async fn redis_server() -> Option<(std::process::Child, Arc<crate::modules::db::Redis>)> {
    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").ok()?;
        l.local_addr().ok()?.port()
    };
    let child = std::process::Command::new("redis-server")
        .args(["--port", &port.to_string(), "--save", "", "--appendonly", "no"])
        .stdout(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let r = crate::modules::db::Redis::new(&format!("redis://127.0.0.1:{port}")).ok()?;
    r.spawn_connect();
    for _ in 0..50 {
        if r.wait_ready(std::time::Duration::from_millis(200)).await.is_ok() {
            return Some((child, r));
        }
    }
    None
}

#[tokio::test]
async fn distributed_scheduler_with_redis() {
    let Some((mut child, redis)) = redis_server().await else {
        eprintln!("redis-server not available; skipping");
        return;
    };
    let cfg = Arc::new(test_cfg());
    let s1 = state::HandlerState::new(cfg.clone(), Some(redis.clone()));
    let s2 = state::HandlerState::new(cfg.clone(), Some(redis.clone()));
    // Token bucket: 2 requests / 60s on a shared provider -> capacity 1.
    let stats = json!({"rate_limit_requests": 2, "rate_limit_window_ms": 60000});
    let p1 = s1.acquire_distributed_provider_permit("openai-a", "m", Some(&stats)).await;
    let p2 = s2.acquire_distributed_provider_permit("openai-a", "m", Some(&stats)).await;
    assert!(p1.allowed);
    assert!(!p2.allowed && p2.wait_ms > 50_000.0, "{p2:?}");
    // Lease (no rate data): one holder per lease window.
    let l1 = s1.acquire_distributed_provider_permit("openai-b", "m", None).await;
    let l2 = s2.acquire_distributed_provider_permit("openai-b", "m", None).await;
    assert!(l1.allowed);
    assert!(!l2.allowed && l2.wait_ms > 0.0 && l2.wait_ms <= 1000.0, "{l2:?}");
    // Cooldowns written by one process are seen by another.
    s1.set_api_key_cooldown_for_model("provider-key", "m", Some(30_000.0)).await;
    assert!(s2.get_api_key_cooldown_ms_for_model("provider-key", "m").await.unwrap() > 25_000.0);
    s1.set_distributed_provider_cooldown("openai-c", "m", Some(30_000.0)).await;
    assert!(s2.get_distributed_provider_cooldown_ms("openai-c", "m").await.unwrap() > 25_000.0);
    // Negative cache entries round-trip through Redis.
    s1.set_model_negative_cache_entry(
        state::ModelNegativeCacheEntry {
            model_id: "gemini-old".into(),
            reason: "model_not_found",
            status_code: 404,
            code: "model_not_found",
            message: "gone".into(),
            retry_after_ms: None,
            expires_at: 0,
        },
        60_000.0,
    )
    .await;
    let e = s2.get_model_negative_cache_entry("gemini-old").await.unwrap();
    assert_eq!((e.status_code, e.code, e.message.as_str()), (404, "model_not_found", "gone"));
    let _ = child.kill();
    let _ = child.wait();
}

#[test]
fn schemas_load_from_api_dir() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../api");
    if !dir.join("providers.schema.json").exists() {
        return;
    }
    let s = DataSchemas::load(Some(&dir)).unwrap();
    let ok = json!([provider("openai-a", "http://x", &["m"], true)]);
    assert!(s.validate_providers(&ok).is_empty(), "{:?}", s.validate_providers(&ok));
    assert!(!s.validate_providers(&json!([{"id": 1}])).is_empty());
    assert!(DataSchemas::load(Some(Path::new("/nonexistent"))).is_err());
}

#[test]
fn provider_kind_mapping() {
    assert_eq!(ProviderKind::for_provider_id("openai-1"), ProviderKind::OpenAi);
    assert_eq!(ProviderKind::for_provider_id("openrouter"), ProviderKind::OpenRouter);
    assert_eq!(ProviderKind::for_provider_id("deepseek-x"), ProviderKind::Deepseek);
    assert_eq!(ProviderKind::for_provider_id("imagen-1"), ProviderKind::Gemini);
    assert_eq!(ProviderKind::for_provider_id("gemini-pro"), ProviderKind::Gemini);
    assert_eq!(ProviderKind::for_provider_id("google"), ProviderKind::Gemini);
    assert_eq!(ProviderKind::for_provider_id("groq"), ProviderKind::OpenAi);
    assert_eq!(ProviderKind::for_provider_id("openai-imagen"), ProviderKind::OpenAi);
}

#[tokio::test]
async fn imagen_and_gemini_clients_are_selected() {
    let env = env_with(vec![], &[], test_cfg()).await;
    let mut p = Provider { id: "gemini-main".into(), api_key: Some("AIzaTestKey".into()), ..Default::default() };
    let (k, _) = env.h.provider_client(&p, "imagen-4.0-generate-001").unwrap();
    assert_eq!(k, ProviderKind::Imagen);
    let (k, _) = env.h.provider_client(&p, "gemini-2.5-flash").unwrap();
    assert_eq!(k, ProviderKind::Gemini);
    // openai-imagen ids are Gemini family by id, so imagen-* models go to ImagenAI.
    let q = Provider { id: "openai-imagen".into(), api_key: Some("k".into()), provider_url: "http://x/v1".into(), ..Default::default() };
    assert_eq!(env.h.provider_client(&q, "imagen-3.0").unwrap().0, ProviderKind::Imagen);
    assert_eq!(env.h.provider_client(&q, "gpt-4o").unwrap().0, ProviderKind::OpenAi);
    p.api_key = None;
    assert!(env.h.provider_client(&p, "gemini-2.5-flash").is_err(), "missing key fails the attempt, not the request");
}


/// Throughput: many concurrent requests through the full handler path (selection,
/// scheduler checks, provider call, stats buffering) against a fast local mock.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn throughput_concurrent_load() {
    let a = mock(Behavior::Ok("fast")).await;
    let b = mock(Behavior::Ok("fast")).await;
    // Production-like data cache (5s TTL; saves refresh it).
    let env = env_with_cache(
        vec![provider("openai-a", &a.url, &["gpt-4o-mini"], true), provider("openai-b", &b.url, &["gpt-4o-mini"], true)],
        &["gpt-4o-mini"],
        test_cfg(),
        5_000,
    )
    .await;
    let total = 1_000usize;
    let concurrency = 100usize;
    // Steady state: the first request warms the API-key hash caches (PBKDF2), which in
    // a debug build otherwise dominates a cold burst of 100 parallel requests.
    env.h.handle_messages(&user_msg("gpt-4o-mini", "warm"), "gpt-4o-mini", USER_KEY_ENT, opts()).await.unwrap();
    env.h.flush_all_provider_stats().await;
    let started = std::time::Instant::now();
    let results: Vec<anyhow::Result<HandlerResult>> = futures::stream::iter(0..total)
        .map(|i| {
            let h = env.h.clone();
            async move {
                let msgs = user_msg("gpt-4o-mini", &format!("load {i}"));
                h.handle_messages(&msgs, "gpt-4o-mini", USER_KEY_ENT, opts()).await
            }
        })
        .buffer_unordered(concurrency)
        .collect()
        .await;
    let elapsed = started.elapsed();
    let ok = results.iter().filter(|r| r.is_ok()).count();
    eprintln!("[throughput] {ok}/{total} ok in {elapsed:?} ({:.0} req/s, concurrency {concurrency})", total as f64 / elapsed.as_secs_f64());
    assert_eq!(ok, total, "{:?}", results.iter().find_map(|r| r.as_ref().err().map(|e| e.to_string())));
    let providers = providers_json(&env).await;
    eprintln!("[throughput] stats counters (dropped, flush errors): {:?}", env.h.provider_stats_counters());
    let samples: usize = ["openai-a", "openai-b"].iter().map(|id| find(&providers, id)["models"]["gpt-4o-mini"]["response_times"].as_array().unwrap().len()).sum();
    assert_eq!(env.h.provider_stats_counters(), (0, 0), "no stats dropped or failed");
    // Every success is recorded (each model keeps its newest 1000 samples).
    assert_eq!(samples, a.hits().min(1000) + b.hits().min(1000), "every success recorded");
    assert_eq!(a.hits() + b.hits(), total + 1);
}

/// Selection cost on a large providers file: the snapshot is built once per data
/// change and requests only read it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn large_providers_snapshot_and_selection_cost() {
    let a = mock(Behavior::Ok("ok")).await;
    let now = crate::support::js::now_ms();
    let mut providers = Vec::new();
    for i in 0..150 {
        let models: Vec<String> = (0..20).map(|m| format!("model-{m}")).collect();
        let refs: Vec<&str> = models.iter().map(String::as_str).collect();
        let mut p = provider(&format!("openai-{i}"), &a.url, &refs, true);
        for m in &models {
            let samples: Vec<Value> = (0..50)
                .map(|k| json!({"timestamp": now - k * 1000, "response_time": 100 + k, "input_tokens": 10, "output_tokens": 5, "tokens_generated": 15, "provider_latency": 20, "observed_speed_tps": 50}))
                .collect();
            p["models"][m]["response_times"] = Value::Array(samples);
        }
        providers.push(p);
    }
    let models: Vec<String> = (0..20).map(|m| format!("model-{m}")).collect();
    let refs: Vec<&str> = models.iter().map(String::as_str).collect();
    let env = env_with(providers, &refs, test_cfg()).await;
    let raw = env.dm.load(DataType::Providers).await;
    let t = std::time::Instant::now();
    let mut snap = Vec::new();
    if let Some(items) = raw.as_array() {
        for item in items {
            snap.extend(env.h.snapshot_provider(item, 0.0).unwrap());
        }
    }
    eprintln!("[snapshot] {} providers / 150k samples summarized in {:?}", snap.len(), t.elapsed());
    assert_eq!(snap.len(), 150);
    assert!(snap[0].models["model-0"].response_times.is_empty(), "samples are counted, not copied");
    let t = std::time::Instant::now();
    let ctx_all = Arc::new(snap.into_iter().map(Arc::new).collect::<Vec<_>>());
    let tier = crate::modules::tier_manager::get_cached_tiers().get("enterprise").and_then(Value::as_object).cloned().unwrap_or_default();
    for _ in 0..200 {
        let mut ctx = selection::SelectionCtx { all: ctx_all.clone(), model_id: "model-3".into(), recovered: Default::default() };
        let c = env.h.prepare_candidate_providers(&mut ctx, &tier, Some("enterprise")).unwrap();
        assert_eq!(c.len(), 150);
    }
    eprintln!("[selection] 200 candidate selections over 150 providers in {:?}", t.elapsed());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn latency_breakdown() {
    let a = mock(Behavior::Ok("fast")).await;
    let b = mock(Behavior::Ok("fast")).await;
    let two = std::env::var("TWO").is_ok();
    let mut ps = vec![provider("openai-a", &a.url, &["gpt-4o-mini"], true)];
    if two {
        ps.push(provider("openai-b", &b.url, &["gpt-4o-mini"], true));
    }
    let env = env_with_cache(ps, &["gpt-4o-mini"], test_cfg(), 5_000).await;
    let msgs = user_msg("gpt-4o-mini", "x");
    for _ in 0..5 {
        env.h.handle_messages(&msgs, "gpt-4o-mini", USER_KEY_ENT, opts()).await.unwrap();
    }
    let t = std::time::Instant::now();
    for _ in 0..50 {
        env.h.handle_messages(&msgs, "gpt-4o-mini", USER_KEY_ENT, opts()).await.unwrap();
    }
    eprintln!("[latency] handle_messages avg {:?}", t.elapsed() / 50);
    let t = std::time::Instant::now();
    for _ in 0..50 {
        let _ = crate::modules::user_data::validate_api_key_and_usage_with(&env.dm, USER_KEY_ENT).await.unwrap();
    }
    eprintln!("[latency] validate avg {:?}", t.elapsed() / 50);
    let t = std::time::Instant::now();
    for _ in 0..50 {
        let _ = env.h.providers_snapshot().await;
    }
    eprintln!("[latency] snapshot avg {:?}", t.elapsed() / 50);
    let client = crate::providers::openai::OpenAI::new("sk-provider-secret-openai-a-0000000000", Some(&a.url));
    let m: IMessage = serde_json::from_value(json!({"role": "user", "content": "x", "model": {"id": "gpt-4o-mini"}})).unwrap();
    let t = std::time::Instant::now();
    for _ in 0..50 {
        crate::providers::interfaces::AiProvider::send_message(&client, &m).await.unwrap();
    }
    eprintln!("[latency] raw client avg {:?}", t.elapsed() / 50);
    let t = std::time::Instant::now();
    let n: usize = futures::stream::iter(0..500).map(|_| { let c = client.clone(); let m = m.clone(); async move { crate::providers::interfaces::AiProvider::send_message(&c, &m).await.is_ok() as usize } }).buffer_unordered(100).collect::<Vec<_>>().await.into_iter().sum();
    eprintln!("[latency] raw client 500 @100 in {:?} ({n} ok)", t.elapsed());
    let t = std::time::Instant::now();
    let n: usize = futures::stream::iter(0..500).map(|_| { let dm = env.dm.clone(); async move { crate::modules::user_data::validate_api_key_and_usage_with(&dm, USER_KEY_ENT).await.is_ok() as usize } }).buffer_unordered(100).collect::<Vec<_>>().await.into_iter().sum();
    eprintln!("[latency] validate 500 @100 in {:?} ({n} ok)", t.elapsed());
    let t = std::time::Instant::now();
    let n: usize = futures::stream::iter(0..500).map(|_| { let h = env.h.clone(); let msgs = msgs.clone(); async move { h.handle_messages(&msgs, "gpt-4o-mini", USER_KEY_ENT, opts()).await.is_ok() as usize } }).buffer_unordered(100).collect::<Vec<_>>().await.into_iter().sum();
    eprintln!("[latency] handler 500 @100 in {:?} ({n} ok)", t.elapsed());
    for round in 0..4 {
        let t = std::time::Instant::now();
        let n: usize = futures::stream::iter(0..500).map(|_| { let h = env.h.clone(); let msgs = msgs.clone(); async move { h.handle_messages(&msgs, "gpt-4o-mini", USER_KEY_ENT, opts()).await.is_ok() as usize } }).buffer_unordered(100).collect::<Vec<_>>().await.into_iter().sum();
        eprintln!("[latency] round {round}: handler 500 @100 in {:?} ({n} ok)", t.elapsed());
    }
}

#[tokio::test]
async fn dropping_the_stream_cancels_the_upstream_call() {
    let started = Arc::new(AtomicUsize::new(0));
    let s2 = started.clone();
    let app = axum::Router::new().fallback(move || {
        let s2 = s2.clone();
        async move {
            s2.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
            "late"
        }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let env = env_with(vec![provider("openai-hang", &url, &["gpt-4o-mini"], false)], &["gpt-4o-mini"], test_cfg()).await;
    let mut s = env.h.handle_streaming_messages(user_msg("gpt-4o-mini", "hi"), "gpt-4o-mini", USER_KEY_ENT, opts());
    let pending = tokio::time::timeout(std::time::Duration::from_millis(500), s.next()).await;
    assert!(pending.is_err(), "nothing arrives from a hung provider");
    assert_eq!(started.load(Ordering::SeqCst), 1);
    drop(s);
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    // The aborted attempt recorded nothing (the consumer left).
    env.h.flush_all_provider_stats().await;
    assert_eq!(env.h.pending_provider_stats_updates(), 0);
    let providers = providers_json(&env).await;
    assert_eq!(find(&providers, "openai-hang")["models"]["gpt-4o-mini"]["consecutive_errors"], 0);
    server.abort();
}
