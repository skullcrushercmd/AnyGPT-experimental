//! End-to-end checks of the text routes of `routes/openai.ts` (keys, chat completions,
//! Responses, compaction, interactions, Azure deployments) over a real HTTP server, a
//! temp data dir and an axum mock upstream speaking the OpenAI chat-completions and
//! Responses protocols (JSON + SSE, tool calls, reasoning).
//!
//! `serve_for_external_checks` (ignored) starts the same routers on
//! `OPENAI_TEXT_SERVE_PORT` against the data files named by `API_*_FILE`, for running
//! the TypeScript checks in `apps/api/dev` (testApi.ts, testOpenAISdk.ts) against Rust.

use std::convert::Infallible;
use std::net::TcpListener as StdListener;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, Uri};
use axum::response::Response as AxumResponse;
use bytes::Bytes;
use futures::StreamExt;
use parking_lot::Mutex;
use serde_json::{json, Value};

use anygpt_api::modules::user_data::{generate_admin_api_key, generate_user_api_key};
use anygpt_api::providers::handler::{initialize_handler_data_with, InitOptions};
use anygpt_api::routes::models::models_router;
use anygpt_api::routes::native_providers::native_provider_router;
use anygpt_api::routes::openai::{get_open_ai_admission_queue_snapshots, openai_router};
use anygpt_api::support::compat::{listen, Server, ServerOptions};

const API_DIR: &str = "/home/claude/anygpt-experimental/apps/api";

// ---------------------------------------------------------------------------
// Mock upstream
// ---------------------------------------------------------------------------

#[derive(Default)]
struct MockState {
    requests: Mutex<Vec<(String, Value)>>,
}

fn sse(chunks: Vec<String>) -> AxumResponse {
    let stream = futures::stream::iter(chunks).then(|c| async move {
        tokio::time::sleep(Duration::from_millis(5)).await;
        Ok::<Bytes, Infallible>(Bytes::from(c))
    });
    AxumResponse::builder().status(200).header("content-type", "text/event-stream").body(Body::from_stream(stream)).unwrap()
}

fn json_resp(status: u16, body: Value) -> AxumResponse {
    AxumResponse::builder().status(status).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()
}

/// All text the request carries (messages / input), lower-cased.
fn request_text(body: &Value) -> String {
    let mut out = String::new();
    fn walk(v: &Value, out: &mut String) {
        match v {
            Value::String(s) => {
                out.push_str(s);
                out.push(' ');
            }
            Value::Array(a) => a.iter().for_each(|x| walk(x, out)),
            Value::Object(m) => m.iter().filter(|(k, _)| *k != "tools").for_each(|(_, x)| walk(x, out)),
            _ => {}
        }
    }
    for key in ["messages", "input", "instructions"] {
        if let Some(v) = body.get(key) {
            walk(v, &mut out);
        }
    }
    out.to_lowercase()
}

async fn mock_handler(State(st): State<Arc<MockState>>, uri: Uri, _headers: HeaderMap, body: Bytes) -> AxumResponse {
    let path = uri.path().to_string();
    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    st.requests.lock().push((path.clone(), parsed.clone()));
    let stream = parsed.get("stream") == Some(&Value::Bool(true));
    let text = request_text(&parsed);
    let has_tools = parsed.get("tools").and_then(Value::as_array).map(|t| !t.is_empty()).unwrap_or(false);
    let wants_tool = has_tools && text.contains("weather");
    let wants_json_tool = has_tools && text.contains("json-tool");
    let think = text.contains("think");
    if text.contains("fail-hard") {
        return json_resp(500, json!({"error": {"message": "upstream exploded"}}));
    }
    let answer = if text.contains("history-check") && text.contains("first-turn-marker") { "History seen." } else { "Hello from mock!" };

    if path.ends_with("/chat/completions") {
        if !stream {
            let mut message = json!({"role": "assistant", "content": answer});
            if wants_tool {
                message = json!({"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]});
            } else if wants_json_tool {
                message = json!({"role": "assistant", "content": "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Rome\"}}"});
            }
            if think {
                message["reasoning_content"] = json!("Thinking hard.");
            }
            return json_resp(
                200,
                json!({
                    "id": "chatcmpl-mock", "object": "chat.completion", "created": 1, "model": parsed["model"],
                    "choices": [{"index": 0, "message": message, "finish_reason": if wants_tool { "tool_calls" } else { "stop" }}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
                }),
            );
        }
        let chunk = |delta: Value, finish: Value| format!("data: {}\n\n", json!({"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": parsed["model"], "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}));
        let mut chunks = vec![chunk(json!({"role": "assistant", "content": ""}), Value::Null)];
        if think {
            chunks.push(chunk(json!({"reasoning_content": "Thinking hard."}), Value::Null));
        }
        if wants_tool {
            chunks.push(chunk(json!({"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": ""}}]}), Value::Null));
            chunks.push(chunk(json!({"tool_calls": [{"index": 0, "function": {"arguments": "{\"city\":\"Paris\"}"}}]}), Value::Null));
            chunks.push(chunk(json!({}), json!("tool_calls")));
        } else {
            for part in ["Hello", " from", " mock!"] {
                chunks.push(chunk(json!({"content": part}), Value::Null));
            }
            chunks.push(chunk(json!({}), json!("stop")));
        }
        chunks.push(format!("data: {}\n\n", json!({"id": "c1", "object": "chat.completion.chunk", "choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}})));
        chunks.push("data: [DONE]\n\n".into());
        return sse(chunks);
    }

    if path.ends_with("/responses") {
        let mut output = Vec::new();
        if think {
            output.push(json!({"id": "rs_up", "type": "reasoning", "summary": [{"type": "summary_text", "text": "Thinking hard."}]}));
        }
        if wants_tool {
            output.push(json!({"id": "fc_up", "type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}", "status": "completed"}));
        } else {
            output.push(json!({"id": "msg_up", "type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": answer}]}));
        }
        let usage = json!({"input_tokens": 13, "output_tokens": 5, "total_tokens": 18});
        let response = json!({"id": "resp_up", "object": "response", "status": "completed", "model": parsed["model"], "output": output, "usage": usage});
        if !stream {
            return json_resp(200, response);
        }
        let ev = |ty: &str, payload: Value| {
            let mut p = payload;
            p["type"] = json!(ty);
            format!("event: {ty}\ndata: {}\n\n", p)
        };
        let mut chunks = vec![ev("response.created", json!({"response": {"id": "resp_up", "status": "in_progress", "output": []}}))];
        if think {
            // Deltas, then the full summary again in `.done` (as OpenAI sends it).
            chunks.push(ev("response.reasoning_summary_text.delta", json!({"item_id": "rs_up", "output_index": 0, "summary_index": 0, "delta": "Thinking "})));
            chunks.push(ev("response.reasoning_summary_text.delta", json!({"item_id": "rs_up", "output_index": 0, "summary_index": 0, "delta": "hard."})));
            chunks.push(ev("response.reasoning_summary_text.done", json!({"item_id": "rs_up", "output_index": 0, "summary_index": 0, "text": "Thinking hard."})));
        }
        if wants_tool {
            chunks.push(ev("response.output_item.added", json!({"output_index": 0, "item": {"id": "fc_up", "type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": ""}})));
            chunks.push(ev("response.function_call_arguments.delta", json!({"item_id": "fc_up", "output_index": 0, "delta": "{\"city\":\"Paris\"}"})));
            chunks.push(ev("response.output_item.done", json!({"output_index": 0, "item": {"id": "fc_up", "type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}", "status": "completed"}})));
        } else {
            for part in ["Hello", " from", " mock!"] {
                chunks.push(ev("response.output_text.delta", json!({"item_id": "msg_up", "output_index": 0, "content_index": 0, "delta": part})));
            }
        }
        chunks.push(ev("response.completed", json!({"response": response})));
        return sse(chunks);
    }
    json_resp(404, json!({"error": {"message": format!("mock: no route {path}")}}))
}

// ---------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------

fn free_port() -> u16 {
    StdListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

async fn wait_for_port(port: u16, timeout: Duration) -> bool {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if tokio::net::TcpStream::connect(("127.0.0.1", port)).await.is_ok() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    false
}

fn write_fixture(dir: &Path, mock_port: u16) {
    let base = format!("http://127.0.0.1:{mock_port}");
    let models_map = |ids: &[&str]| -> serde_json::Map<String, Value> { ids.iter().map(|m| (m.to_string(), json!({"id": m}))).collect() };
    let providers = json!([
        {"id": "openai-mock", "apiKey": "prov-key-main", "provider_url": format!("{base}/v1/chat/completions"), "streamingCompatible": true,
         "models": models_map(&["gpt-4o", "gpt-5.4", "gpt-4o-mini", "tts-1"]), "provider_score": 50, "disabled": false}
    ]);
    let model = |id: &str, caps: &[&str]| json!({"id": id, "object": "model", "owned_by": "openai", "providers": 1, "capabilities": caps});
    let models = json!({"object": "list", "data": [
        model("gpt-4o", &["text", "tool_calling"]),
        model("gpt-5.4", &["text", "tool_calling"]),
        model("gpt-4o-mini", &["text"]),
        model("tts-1", &["audio_output"]),
    ]});
    let mut tiers: Value = serde_json::from_str(&std::fs::read_to_string(format!("{API_DIR}/tiers.json")).unwrap()).unwrap();
    let mut restricted = tiers["free"].clone();
    restricted["allowed_models"] = json!(["gpt-4o"]);
    tiers["restricted"] = restricted;
    std::fs::write(dir.join("providers.json"), serde_json::to_string_pretty(&providers).unwrap()).unwrap();
    std::fs::write(dir.join("models.json"), serde_json::to_string_pretty(&models).unwrap()).unwrap();
    std::fs::write(dir.join("tiers.json"), serde_json::to_string_pretty(&tiers).unwrap()).unwrap();
    std::fs::write(dir.join("keys.json"), "{}").unwrap();
}

fn base_env(dir: &Path) {
    for (var, name) in [("API_KEYS_FILE", "keys.json"), ("API_PROVIDERS_FILE", "providers.json"), ("API_MODELS_FILE", "models.json"), ("API_TIERS_FILE", "tiers.json")] {
        if std::env::var(var).is_err() {
            std::env::set_var(var, dir.join(name));
        }
    }
    std::env::set_var("DATA_SOURCE_PREFERENCE", "filesystem");
    std::env::set_var("DATA_TMP_DIR", dir.join(".tmp"));
    std::env::set_var("ANYGPT_LOG_DIR", dir.join("logs"));
    std::env::set_var("HOST", "127.0.0.1");
    std::env::set_var("ALLOW_MOCK_PROVIDERS", "1");
    if std::env::var("INTERACTIONS_SIGNING_SECRET").is_err() {
        std::env::set_var("INTERACTIONS_SIGNING_SECRET", "openai-text-test-interactions-secret");
    }
    std::env::remove_var("REDIS_URL");
}

fn build_server() -> Server {
    let mut server = Server::new(ServerOptions::default());
    server.mount("/api", models_router());
    server.mount("/", models_router());
    server.mount("/v1", openai_router());
    server.mount("/v1/v1", openai_router());
    server.mount("/native", native_provider_router());
    server
}

async fn init_handler() {
    initialize_handler_data_with(InitOptions { schema_dir: Some(API_DIR.into()), refresh_models_file: false, ..Default::default() }).await.unwrap();
}

// ---------------------------------------------------------------------------
// HTTP helpers
// ---------------------------------------------------------------------------

struct Reply {
    status: u16,
    headers: reqwest::header::HeaderMap,
    body: String,
}

impl Reply {
    /// The JSON body with the compat server's ` (error_id: ...)` suffixes and
    /// `error_id` fields removed.
    fn json(&self) -> Value {
        let mut v: Value = serde_json::from_str(&self.body).unwrap_or_else(|e| panic!("not json ({e}): {}", self.body));
        strip_error_ids(&mut v);
        v
    }
    /// `(event, data)` pairs of an SSE body.
    fn sse(&self) -> Vec<(Option<String>, String)> {
        let mut out = Vec::new();
        for block in self.body.split("\n\n") {
            let mut event = None;
            let mut data = None;
            for line in block.lines() {
                if let Some(e) = line.strip_prefix("event: ") {
                    event = Some(e.to_string());
                } else if let Some(d) = line.strip_prefix("data: ") {
                    data = Some(d.to_string());
                }
            }
            if let Some(d) = data {
                out.push((event, d));
            }
        }
        out
    }
}

fn strip_error_ids(v: &mut Value) {
    match v {
        Value::String(s) => {
            if let Some(i) = s.find(" (error_id: ") {
                s.truncate(i);
            }
        }
        Value::Array(a) => a.iter_mut().for_each(strip_error_ids),
        Value::Object(m) => {
            m.remove("error_id");
            if let Some(Value::Object(e)) = m.get_mut("error") {
                e.remove("id");
            }
            m.values_mut().for_each(strip_error_ids);
        }
        _ => {}
    }
}

async fn send(client: &reqwest::Client, method: &str, url: String, key: Option<&str>, body: Option<Value>) -> Reply {
    let mut rb = client.request(method.parse().unwrap(), url);
    if let Some(k) = key {
        rb = rb.header("authorization", format!("Bearer {k}"));
    }
    if let Some(b) = body {
        rb = rb.header("content-type", "application/json").body(b.to_string());
    }
    let r = rb.send().await.unwrap();
    let status = r.status().as_u16();
    let headers = r.headers().clone();
    let body = r.text().await.unwrap();
    Reply { status, headers, body }
}

// ---------------------------------------------------------------------------
// The test
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn openai_text_routes_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let dir_path = dir.path().to_path_buf();
    let mock_state = Arc::new(MockState::default());
    let mock_port = free_port();
    let app = axum::Router::new().fallback(mock_handler).with_state(mock_state.clone());
    let mock_listener = tokio::net::TcpListener::bind(("127.0.0.1", mock_port)).await.unwrap();
    tokio::spawn(async move { axum::serve(mock_listener, app).await.unwrap() });

    write_fixture(&dir_path, mock_port);
    for (var, name) in [("API_KEYS_FILE", "keys.json"), ("API_PROVIDERS_FILE", "providers.json"), ("API_MODELS_FILE", "models.json"), ("API_TIERS_FILE", "tiers.json")] {
        std::env::set_var(var, dir_path.join(name));
    }
    base_env(&dir_path);

    let key = generate_user_api_key("text-user", None, Some("enterprise")).await.unwrap();
    let restricted = generate_user_api_key("text-restricted", None, Some("restricted")).await.unwrap();
    let admin = generate_admin_api_key("text-admin").await.unwrap();
    anygpt_api::modules::data_manager::data_manager().flush_pending_writes().await;
    init_handler().await;

    let port = free_port();
    tokio::spawn(listen(build_server().compile(), port, std::future::pending()));
    assert!(wait_for_port(port, Duration::from_secs(10)).await);
    let base = format!("http://127.0.0.1:{port}");
    let client = reqwest::Client::new();
    let k = Some(key.as_str());

    // --- auth / keys -------------------------------------------------------------
    let r = send(&client, "POST", format!("{base}/v1/chat/completions"), None, Some(json!({"model": "gpt-4o", "messages": []}))).await;
    assert_eq!(r.status, 401, "{}", r.body);
    assert_eq!(r.json()["error"], "Unauthorized: Missing or invalid API key header.");

    let r = send(&client, "GET", format!("{base}/v1/keys/me"), k, None).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["source"], "cache");
    let r = send(&client, "GET", format!("{base}/v1/keys/me/live"), k, None).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let r = send(&client, "GET", format!("{base}/v1/keys/me"), Some("nope"), None).await;
    assert_eq!(r.status, 401);

    let r = send(&client, "POST", format!("{base}/v1/generate_key"), k, Some(json!({"userId": "x"}))).await;
    assert_eq!(r.status, 403, "{}", r.body);
    assert_eq!(r.json()["error"], "Forbidden");
    let r = send(&client, "POST", format!("{base}/v1/generate_key"), Some(&admin), Some(json!({"userId": "new-user", "role": "boss"}))).await;
    assert_eq!(r.status, 400);
    assert_eq!(r.json()["error"], "Bad Request: role must be \"admin\" or \"user\"");
    let r = send(&client, "POST", format!("{base}/v1/generate_key"), Some(&admin), Some(json!({"userId": "new-user", "tier": "nope"}))).await;
    assert_eq!(r.json()["error"], "Bad Request: tier 'nope' not found");
    let r = send(&client, "POST", format!("{base}/v1/generate_key"), Some(&admin), Some(json!({"userId": "new-user"}))).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    assert_eq!(v["role"], "user");
    assert_eq!(v["tier"], "free");
    assert!(v["apiKey"].as_str().unwrap().len() > 10);
    let r = send(&client, "POST", format!("{base}/v1/generate_key"), Some(&admin), Some(json!({"userId": "new-user"}))).await;
    assert_eq!(r.status, 409, "{}", r.body);
    let r = send(&client, "GET", format!("{base}/v1/generated-images/does-not-exist"), None, None).await;
    assert_eq!(r.status, 404);
    assert_eq!(r.json()["error"], "Generated image not found");

    // --- chat completions: JSON --------------------------------------------------
    let chat = |body: Value| send(&client, "POST", format!("{base}/v1/chat/completions"), k, Some(body));
    let r = chat(json!({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi there"}]})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["choices"][0]["message"], json!({"role": "assistant", "content": "Hello from mock!"}));
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert_eq!(v["choices"][0]["logprobs"], Value::Null);
    assert_eq!(v["usage"], json!({"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}));
    assert!(r.body.contains("\"total_tokens\":18}"), "integers must not print as floats: {}", r.body);
    assert!(v["id"].as_str().unwrap().starts_with("chatcmpl-"));

    // Reasoning is folded into content as a <think> block, except in JSON mode.
    let r = chat(json!({"model": "gpt-4o", "messages": [{"role": "user", "content": "think about it"}]})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let content = r.json()["choices"][0]["message"]["content"].as_str().unwrap().to_string();
    assert!(content.contains("Thinking hard.") && content.ends_with("Hello from mock!"), "{content}");
    let r = chat(json!({"model": "gpt-4o", "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": "think about it"}]})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["choices"][0]["message"]["content"], "Hello from mock!");

    // The /v1/v1 alias.
    let r = send(&client, "POST", format!("{base}/v1/v1/chat/completions"), k, Some(json!({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}))).await;
    assert_eq!(r.status, 200, "{}", r.body);

    // Validation.
    let r = chat(json!({"model": "gpt-4o", "messages": [{"content": "no role"}]})).await;
    assert_eq!(r.status, 400, "{}", r.body);
    let r = chat(json!({"model": "gpt-4o", "max_tokens": -1, "messages": [{"role": "user", "content": "x"}]})).await;
    assert_eq!(r.status, 400);
    assert_eq!(r.json()["error"], "Invalid max_tokens value.");
    let r = chat(json!({"model": "tts-1", "messages": [{"role": "user", "content": "x"}]})).await;
    assert_eq!(r.status, 400, "{}", r.body);
    assert_eq!(r.json()["error"]["code"], "model_not_supported");
    assert_eq!(r.json()["error"]["message"], "'tts-1' is not a chat model and cannot be used with /v1/chat/completions. Use /v1/audio/speech instead.");
    let r = send(&client, "POST", format!("{base}/v1/chat/completions"), k, None).await;
    assert!(r.status == 400 || r.status == 500, "{} {}", r.status, r.body);
    let r = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", format!("Bearer {key}"))
        .header("content-type", "application/json")
        .body("{\"model\":")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 400);
    let mut v = r.json::<Value>().await.unwrap();
    strip_error_ids(&mut v);
    assert_eq!(v["error"], "Invalid JSON");

    // Tool calls (provider) and inferred from JSON text.
    let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]);
    let r = chat(json!({"model": "gpt-4o", "tools": tools, "messages": [{"role": "user", "content": "weather in Paris?"}]})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(v["choices"][0]["message"]["content"], Value::Null);
    assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather");
    let r = chat(json!({"model": "gpt-4o", "tools": tools, "messages": [{"role": "user", "content": "json-tool please"}]})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["choices"][0]["finish_reason"], "tool_calls", "{}", r.body);

    // Upstream failure mapping.
    let r = chat(json!({"model": "gpt-4o", "messages": [{"role": "user", "content": "fail-hard"}]})).await;
    assert!(r.status >= 500, "{} {}", r.status, r.body);
    assert!(r.json().get("error").is_some());

    // Plan restrictions apply to completions.
    let r = send(&client, "POST", format!("{base}/v1/chat/completions"), Some(&restricted), Some(json!({"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "x"}]}))).await;
    assert_eq!(r.status, 403, "{}", r.body);

    // --- chat completions: SSE ---------------------------------------------------
    let r = chat(json!({"model": "gpt-4o", "stream": true, "stream_options": {"include_usage": true}, "messages": [{"role": "user", "content": "hi"}]})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.headers.get("content-type").unwrap(), "text/event-stream");
    assert!(r.body.ends_with("data: [DONE]\n\n"), "{}", r.body);
    let events = r.sse();
    let datas: Vec<&str> = events.iter().map(|(_, d)| d.as_str()).collect();
    assert_eq!(*datas.last().unwrap(), "[DONE]");
    let text: String = datas
        .iter()
        .filter(|d| **d != "[DONE]")
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .filter_map(|v| v["choices"][0]["delta"]["content"].as_str().map(str::to_string))
        .collect();
    assert_eq!(text, "Hello from mock!", "{}", r.body);
    let last: Value = serde_json::from_str(datas[datas.len() - 2]).unwrap();
    if last["choices"].as_array().map(|c| c.is_empty()).unwrap_or(false) {
        // Raw passthrough: the upstream usage chunk is forwarded as-is.
        assert_eq!(last["usage"]["total_tokens"], 18);
    } else {
        assert_eq!(last["choices"][0]["finish_reason"], "stop");
        assert_eq!(last["usage"]["total_tokens"], 18);
    }

    // Reasoning disables passthrough; reasoning is folded into content.
    let r = chat(json!({"model": "gpt-4o", "stream": true, "reasoning_effort": "low", "messages": [{"role": "user", "content": "think about it"}]})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let chunks: Vec<Value> = r.sse().into_iter().filter(|(_, d)| d != "[DONE]").map(|(_, d)| serde_json::from_str(&d).unwrap()).collect();
    assert_eq!(chunks[0]["choices"][0]["delta"], json!({"role": "assistant"}), "{}", r.body);
    assert!(chunks.iter().all(|c| c["object"] == "chat.completion.chunk" && c["id"] == chunks[0]["id"]));
    let content: String = chunks.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
    assert!(content.contains("Hello from mock!"), "{content}");
    assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "stop");
    assert!(chunks.last().unwrap().get("usage").is_none());

    // Streaming with tools: one handler call replayed as role / tool / final chunks.
    let r = chat(json!({"model": "gpt-4o", "stream": true, "tools": tools, "messages": [{"role": "user", "content": "weather?"}]})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let chunks: Vec<Value> = r.sse().into_iter().filter(|(_, d)| d != "[DONE]").map(|(_, d)| serde_json::from_str(&d).unwrap()).collect();
    assert_eq!(chunks.len(), 3, "{}", r.body);
    assert_eq!(chunks[1]["choices"][0]["delta"]["tool_calls"][0]["index"], 0);
    assert_eq!(chunks[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"], "{\"city\":\"Paris\"}");
    assert_eq!(chunks[2]["choices"][0]["finish_reason"], "tool_calls");

    // Interactions mapping through chat.
    let r = chat(json!({"model": "deep-research-pro-preview-12-2025", "messages": [{"role": "user", "content": "x"}], "interaction": {"input": "research cats"}})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["choices"][0]["finish_reason"], "in_progress");
    assert!(r.json()["interaction"]["id"].as_str().unwrap().contains('.'));

    // --- Responses: JSON -------------------------------------------------------------
    let responses = |body: Value| send(&client, "POST", format!("{base}/v1/responses"), k, Some(body));
    let r = responses(json!({"model": "gpt-5.4", "input": [{"role": "user", "content": "first-turn-marker: say hi"}]})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let first = r.json();
    assert_eq!(first["object"], "response");
    assert_eq!(first["status"], "completed");
    assert_eq!(first["output_text"], "Hello from mock!");
    assert_eq!(first["created"], first["created_at"]);
    let types: Vec<&str> = first["output"].as_array().unwrap().iter().map(|i| i["type"].as_str().unwrap()).collect();
    assert_eq!(types, vec!["reasoning", "message"]);
    assert_eq!(first["output"][0]["summary"][0]["text"], "Planning the response before generating the final answer.");
    assert_eq!(first["usage"]["input_tokens_details"], json!({"cached_tokens": 0}));
    assert_eq!(first["usage"]["total_tokens"], 18);
    let first_id = first["id"].as_str().unwrap().to_string();
    assert!(first_id.starts_with("resp_"));

    // previous_response_id replays the stored history to the provider.
    let before = mock_state.requests.lock().len();
    let r = responses(json!({"model": "gpt-5.4", "previous_response_id": first_id, "input": [{"role": "user", "content": "history-check"}]})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["output_text"], "History seen.", "provider did not get the earlier turns");
    let sent = mock_state.requests.lock()[before..].iter().map(|(_, b)| request_text(b)).collect::<Vec<_>>().join(" ");
    assert!(sent.contains("first-turn-marker"), "{sent}");
    let r = responses(json!({"model": "gpt-5.4", "previous_response_id": "resp_missing", "input": "x"})).await;
    assert_eq!(r.status, 400);
    assert_eq!(r.json()["error"]["code"], "previous_response_not_found");

    // Tool calls in Responses.
    let rtools = json!([{"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {}}}]);
    let r = responses(json!({"model": "gpt-5.4", "tools": rtools, "input": [{"role": "user", "content": "weather now"}]})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    assert_eq!(v["output_text"], "");
    let types: Vec<&str> = v["output"].as_array().unwrap().iter().map(|i| i["type"].as_str().unwrap()).collect();
    assert_eq!(types, vec!["reasoning", "message", "function_call"], "{}", r.body);
    assert_eq!(v["output"][0]["summary"][0]["text"], "Selecting the best tool and preparing its arguments.");

    // Validation and greeting shortcut.
    let r = responses(json!({"model": "gpt-5.4"})).await;
    assert_eq!(r.status, 400);
    assert_eq!(r.json()["error"], "Bad Request: input is required for the responses API.");
    let before = mock_state.requests.lock().len();
    let r = responses(json!({"model": "gpt-5.4", "input": [{"role": "user", "content": "Hello!"}]})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["output_text"], "Hi! What would you like help with?");
    assert_eq!(mock_state.requests.lock().len(), before, "greeting must not reach the provider");

    // --- Responses: SSE --------------------------------------------------------------
    let r = responses(json!({"model": "gpt-5.4", "stream": true, "input": [{"role": "user", "content": "think and answer"}]})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(r.body.ends_with("data: [DONE]\n\n"));
    let events: Vec<(String, Value)> = r
        .sse()
        .into_iter()
        .filter(|(_, d)| d != "[DONE]")
        .map(|(e, d)| {
            let v: Value = serde_json::from_str(&d).unwrap();
            assert_eq!(e.as_deref(), v["type"].as_str(), "event name matches type");
            (e.unwrap(), v)
        })
        .collect();
    let names: Vec<&str> = events.iter().map(|(e, _)| e.as_str()).collect();
    assert_eq!(names[0], "response.created");
    assert_eq!(*names.last().unwrap(), "response.completed");
    for (i, (_, v)) in events.iter().enumerate() {
        assert_eq!(v["sequence_number"], json!(i + 1), "sequence numbers are contiguous");
    }
    assert!(names.contains(&"response.reasoning_summary_text.delta"), "{names:?}");
    let reasoning_pos = names.iter().position(|n| *n == "response.reasoning_summary_text.done").unwrap();
    let text_done_pos = names.iter().position(|n| *n == "response.output_text.done").unwrap();
    assert!(reasoning_pos < text_done_pos);
    let deltas: String = events.iter().filter(|(e, _)| e == "response.output_text.delta").map(|(_, v)| v["delta"].as_str().unwrap().to_string()).collect();
    assert_eq!(deltas, "Hello from mock!");
    for (e, v) in &events {
        if e == "response.output_text.delta" {
            assert_eq!(v["output_index"], 1, "text deltas point at the message item after the reasoning item");
        }
    }
    let completed = &events.last().unwrap().1["response"];
    assert_eq!(completed["output_text"], "Hello from mock!");
    assert_eq!(completed["output"][0]["type"], "reasoning");
    // The upstream `.done` replay of the summary is not appended a second time.
    assert_eq!(completed["output"][0]["summary"][0]["text"], "Thinking hard.", "{}", r.body);
    let reasoning_deltas: String =
        events.iter().filter(|(e, _)| e == "response.reasoning_summary_text.delta").map(|(_, v)| v["delta"].as_str().unwrap().to_string()).collect();
    assert_eq!(reasoning_deltas, "Thinking hard.");

    let r = responses(json!({"model": "gpt-5.4", "stream": true, "tools": rtools, "input": [{"role": "user", "content": "weather stream"}]})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let names: Vec<String> = r.sse().into_iter().filter_map(|(e, _)| e).collect();
    assert!(names.contains(&"response.function_call_arguments.done".to_string()), "{names:?}");
    assert_eq!(names.last().unwrap(), "response.completed");

    // Greeting streamed.
    let r = responses(json!({"model": "gpt-5.4", "stream": true, "input": [{"role": "user", "content": "hey"}]})).await;
    let names: Vec<String> = r.sse().into_iter().filter_map(|(e, _)| e).collect();
    assert_eq!(
        names,
        vec![
            "response.created",
            "response.output_item.added",
            "response.reasoning_summary_part.added",
            "response.reasoning_summary_text.delta",
            "response.reasoning_summary_text.done",
            "response.reasoning_summary_part.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed"
        ]
    );

    // --- compaction --------------------------------------------------------------------
    let r = send(&client, "POST", format!("{base}/v1/responses/compact"), k, Some(json!({"model": "gpt-5.4", "previous_response_id": first_id}))).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    assert_eq!(v["object"], "response.compaction");
    assert_eq!(v["output"][0]["type"], "compaction");
    let compacted_id = v["id"].as_str().unwrap().to_string();
    let r = send(&client, "POST", format!("{base}/v1/responses/compact"), k, Some(json!({"model": "gpt-5.4"}))).await;
    assert_eq!(r.status, 400);
    assert_eq!(r.json()["error"]["code"], "invalid_input");
    let r = responses(json!({"model": "gpt-5.4", "previous_response_id": compacted_id, "input": [{"role": "user", "content": "continue please"}]})).await;
    assert_eq!(r.status, 200, "{}", r.body);

    // --- interactions --------------------------------------------------------------------
    let r = send(&client, "POST", format!("{base}/v1/interactions"), k, Some(json!({"model": "deep-research-pro-preview-12-2025", "input": "cats"}))).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["status"], "processing");
    let r = send(&client, "POST", format!("{base}/v1/interactions"), k, Some(json!({"model": "x"}))).await;
    assert_eq!(r.status, 400);
    let r = send(&client, "GET", format!("{base}/v1/interactions/garbage.token"), k, None).await;
    assert_eq!(r.status, 400, "{}", r.body);
    let r = send(&client, "POST", format!("{base}/v1/interactions"), Some(&restricted), Some(json!({"model": "deep-research-pro-preview-12-2025", "input": "cats"}))).await;
    assert_eq!(r.status, 403, "{}", r.body);
    assert_eq!(r.json()["error"]["code"], "model_not_allowed");

    // --- Azure deployments --------------------------------------------------------------------
    let r = send(&client, "POST", format!("{base}/v1/deployments/gpt-4o/chat/completions"), k, Some(json!({"messages": [{"role": "user", "content": "hi"}]}))).await;
    assert_eq!(r.status, 400);
    assert_eq!(r.json()["error"], "Bad Request: Missing or invalid 'api-version' query parameter.");
    let r = send(
        &client,
        "POST",
        format!("{base}/v1/deployments/gpt-4o/chat/completions?api-version=2024-02-01"),
        k,
        Some(json!({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})),
    )
    .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["model"], "gpt-4o");
    assert_eq!(r.json()["choices"][0]["message"]["content"], "Hello from mock!");

    // --- admission queues ----------------------------------------------------------------------
    let snaps = get_open_ai_admission_queue_snapshots();
    assert_eq!(snaps[0]["lane"], "shared-request-handler");
    assert_eq!(snaps[1]["label"], "embeddings-admission");

    // --- concurrency / throughput smoke ---------------------------------------------------------
    let started = Instant::now();
    let futs = (0..64).map(|i| {
        let client = client.clone();
        let url = format!("{base}/v1/chat/completions");
        let key = key.clone();
        async move {
            let body = if i % 2 == 0 {
                json!({"model": "gpt-4o", "messages": [{"role": "user", "content": format!("load {i}")}]})
            } else {
                json!({"model": "gpt-4o", "stream": true, "messages": [{"role": "user", "content": format!("load {i}")}]})
            };
            let r = client.post(url).header("authorization", format!("Bearer {key}")).json(&body).send().await.unwrap();
            let status = r.status().as_u16();
            let text = r.text().await.unwrap();
            (status, text)
        }
    });
    let results = futures::future::join_all(futs).await;
    let ok = results.iter().filter(|(s, t)| *s == 200 && t.contains("Hello")).count();
    let elapsed = started.elapsed();
    eprintln!("[throughput] 64 concurrent chat requests: {ok} ok in {elapsed:?}");
    assert!(ok >= 60, "only {ok}/64 succeeded: {:?}", results.iter().find(|(s, _)| *s != 200));
}

/// Serve the routers for the TypeScript checks (`OPENAI_TEXT_SERVE_PORT`, data files from
/// `API_*_FILE`). Run with `cargo test --test openai_text_routes -- --ignored`.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore]
async fn serve_for_external_checks() {
    let Ok(port) = std::env::var("OPENAI_TEXT_SERVE_PORT").map(|p| p.parse::<u16>().unwrap()) else { return };
    let dir = tempfile::tempdir().unwrap();
    base_env(dir.path());
    init_handler().await;
    eprintln!("[serve] listening on 127.0.0.1:{port}");
    listen(build_server().compile(), port, std::future::pending()).await.unwrap();
}
