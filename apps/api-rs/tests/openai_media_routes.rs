//! End-to-end checks of the media routes of `routes/openai.ts` (`/v1/audio/*`,
//! `/v1/images/*`, `/v1/videos/*`, `/v1/embeddings`) and of the chat / responses
//! fallbacks of `modules/openaiFallbacks.ts`, over a real HTTP server (compat server
//! on 127.0.0.1:0), a temp data dir and an axum mock upstream that speaks the OpenAI
//! images / audio / embeddings / videos (Sora) APIs and the Gemini APIs (Veo
//! long-running operations, embeddings, native TTS).
//!
//! With `MEDIA_TS_COMPARE=1` (and `bun` on the PATH) the TypeScript server from
//! `apps/api` is started against a copy of the same data and the same mock, every
//! shared scenario is sent to both servers, and status, the relevant headers, the
//! normalized bodies and the upstream request payloads must match (intentional
//! differences are listed at the scenario).

use std::net::TcpListener as StdListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, Method, Uri};
use axum::response::Response as AxumResponse;
use base64::Engine;
use bytes::Bytes;
use parking_lot::Mutex;
use serde_json::{json, Value};

use anygpt_api::modules::openai_fallbacks::{
    handle_image_gen_fallback_from_chat_or_responses, handle_video_gen_fallback_from_chat_or_responses, FallbackSource,
    HandleImageGenFallbackFromChatOrResponsesParams, HandleVideoGenFallbackFromChatOrResponsesParams,
};
use anygpt_api::modules::openai_route_support::{auth_and_usage_middleware_handler, create_rate_limit_middleware};
use anygpt_api::modules::user_data::generate_user_api_key;
use anygpt_api::routes::openai::media::{register_media_routes, video_cache};
use anygpt_api::support::compat::{self, listen, Router, Server, ServerOptions};

// ---------------------------------------------------------------------------
// Mock upstream
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Recorded {
    method: String,
    path: String,
    query: Option<String>,
    headers: HeaderMap,
    body: Bytes,
    server: String,
    key: String,
}

#[derive(Default)]
struct MockState {
    requests: Mutex<Vec<Recorded>>,
    port: AtomicUsize,
}

impl MockState {
    fn last(&self, server: &str, method: &str, path: &str) -> Option<Recorded> {
        self.requests.lock().iter().rev().find(|r| r.server == server && r.method == method && r.path == path).cloned()
    }
    fn count(&self, server: &str, path: &str) -> usize {
        self.requests.lock().iter().filter(|r| r.server == server && r.path == path).count()
    }
}

fn json_response(status: u16, body: Value) -> AxumResponse {
    AxumResponse::builder().status(status).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()
}

fn bytes_response(content_type: &str, extra: &[(&str, &str)], body: Vec<u8>) -> AxumResponse {
    let mut b = AxumResponse::builder().status(200).header("content-type", content_type);
    for (k, v) in extra {
        b = b.header(*k, *v);
    }
    b.body(Body::from(body)).unwrap()
}

fn audio_bytes() -> Vec<u8> {
    let mut v = b"ID3".to_vec();
    v.extend((0..40_000u32).map(|i| (i % 251) as u8));
    v
}

fn video_bytes() -> Vec<u8> {
    (0..1_500_000u32).map(|i| (i % 253) as u8).collect()
}

fn pcm_base64() -> String {
    base64::engine::general_purpose::STANDARD.encode([0u8, 1, 2, 3, 4, 5, 6, 7])
}

/// Multipart field value from a raw body (good enough for the mock).
fn multipart_field(body: &[u8], name: &str) -> Option<String> {
    let text = String::from_utf8_lossy(body);
    let marker = format!("name=\"{name}\"\r\n\r\n");
    let start = text.find(&marker)? + marker.len();
    let end = text[start..].find("\r\n")? + start;
    Some(text[start..end].to_string())
}

async fn mock_handler(State(st): State<Arc<MockState>>, method: Method, uri: Uri, headers: HeaderMap, body: Bytes) -> AxumResponse {
    let path = uri.path().to_string();
    let raw_key = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .map(|v| v.trim_start_matches("Bearer ").to_string())
        .or_else(|| headers.get("x-goog-api-key").and_then(|v| v.to_str().ok()).map(str::to_string))
        .unwrap_or_default();
    let (key, server) = match raw_key.strip_suffix("-ts") {
        Some(k) => (k.to_string(), "ts".to_string()),
        None => (raw_key.clone(), "rust".to_string()),
    };
    st.requests.lock().push(Recorded {
        method: method.to_string(),
        path: path.clone(),
        query: uri.query().map(str::to_string),
        headers: headers.clone(),
        body: body.clone(),
        server,
        key: key.clone(),
    });
    let ct = headers.get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let model = parsed.get("model").and_then(Value::as_str).map(str::to_string).or_else(|| multipart_field(&body, "model")).unwrap_or_default();
    let port = st.port.load(Ordering::SeqCst);
    let quota = key == "pk-openai-quota";
    let image_quota = key.starts_with("pk-openai-quota");

    match (method.as_str(), path.as_str()) {
        ("POST", "/v1/images/generations") => {
            if image_quota {
                return json_response(429, json!({"error": {"message": "You exceeded your current quota, please check your plan and billing details.", "type": "insufficient_quota"}}));
            }
            if model == "gpt-image-1" && parsed.get("response_format").is_some() {
                return json_response(400, json!({"error": {"message": "Unknown parameter: 'response_format'.", "type": "invalid_request_error", "param": "response_format"}}));
            }
            if model == "gpt-image-1" {
                return json_response(200, json!({"created": 1700000000, "data": [{"b64_json": "iVBORw0KGgo="}], "usage": {"total_tokens": 10}}));
            }
            return json_response(200, json!({"created": 1700000000, "data": [{"url": "https://img.example/a.png", "revised_prompt": parsed["prompt"]}]}));
        }
        ("POST", "/v1/images/edits") => {
            if ct.starts_with("multipart/form-data") {
                return json_response(200, json!({"created": 1700000001, "data": [{"b64_json": "QUJD"}, {"b64_json": "REVG"}]}));
            }
            if parsed.get("stream") == Some(&Value::Bool(true)) {
                let sse = "event: image_edit.partial_image\ndata: {\"type\":\"image_edit.partial_image\",\"b64_json\":\"AAA\"}\n\nevent: image_edit.completed\ndata: {\"type\":\"image_edit.completed\",\"b64_json\":\"QkJC\",\"usage\":{\"total_tokens\":5}}\n\n";
                return bytes_response("text/event-stream", &[], sse.as_bytes().to_vec());
            }
            return json_response(200, json!({"created": 1700000002, "data": [{"url": "https://img.example/edit.png"}]}));
        }
        ("POST", "/v1/audio/speech") => {
            if quota || model == "tts-1-hd" {
                return json_response(401, json!({"error": {"message": format!("Incorrect API key provided: {raw_key}."), "type": "invalid_request_error"}}));
            }
            return bytes_response("audio/mpeg", &[], audio_bytes());
        }
        ("POST", "/v1/audio/transcriptions") => {
            if quota {
                return json_response(429, json!({"error": {"message": "Rate limit reached"}}));
            }
            return json_response(200, json!({"text": "hello world", "usage": {"type": "duration", "seconds": 3}}));
        }
        ("POST", "/v1/embeddings") => {
            return json_response(200, json!({"object": "list", "data": [{"object": "embedding", "embedding": [0.1, -0.2, 0.30000001], "index": 0}], "model": model, "usage": {"prompt_tokens": 2, "total_tokens": 2}}));
        }
        ("POST", "/v1/videos") => {
            let seconds = parsed.get("seconds").and_then(Value::as_str).map(str::to_string).or_else(|| multipart_field(&body, "seconds")).unwrap_or_else(|| "4".into());
            let size = parsed.get("size").and_then(Value::as_str).map(str::to_string).or_else(|| multipart_field(&body, "size")).unwrap_or_else(|| "720x1280".into());
            let id = if model == "sora-2-pro" { "video_retry_1" } else { "video_123" };
            return json_response(200, json!({"id": id, "object": "video", "created_at": 1700000000, "status": "queued", "model": model, "progress": 0, "seconds": seconds, "size": size}));
        }
        ("GET", "/v1/videos") => {
            return json_response(200, json!({"object": "list", "data": [{"id": "video_123", "object": "video", "status": "completed"}, {"id": "video_456", "object": "video", "status": "queued"}], "has_more": false}));
        }
        ("GET", "/v1/videos/video_123") => {
            return json_response(200, json!({"id": "video_123", "object": "video", "status": "completed", "model": "sora-2", "progress": 100, "seconds": "8"}));
        }
        ("GET", "/v1/videos/video_retry_1") => {
            return json_response(200, json!({"id": "video_retry_1", "object": "video", "status": "failed", "model": "sora-2-pro", "error": {"code": "internal_error", "message": "Video generation failed due to an internal error."}}));
        }
        ("GET", "/v1/videos/video_123/content") => {
            return bytes_response("video/mp4", &[("cache-control", "private, max-age=3600")], video_bytes());
        }
        ("DELETE", "/v1/videos/video_123") => {
            return json_response(200, json!({"id": "video_123", "object": "video.deleted", "deleted": true}));
        }
        ("POST", "/v1/videos/video_123/remix") => {
            return json_response(200, json!({"id": "video_remix_1", "object": "video", "status": "queued", "model": "sora-2", "seconds": "4", "remixed_from_video_id": "video_123"}));
        }
        ("POST", "/v1/videos/edits") | ("POST", "/v1/videos/extensions") => {
            return json_response(200, json!({"id": "video_edit_1", "object": "video", "status": "queued", "model": "sora-2", "seconds": "8"}));
        }
        ("POST", "/v1/videos/characters") | ("GET", "/v1/videos/characters/char_1") => {
            return json_response(200, json!({"id": "char_1", "object": "video.character", "name": "Ada"}));
        }
        _ => {}
    }
    if path.starts_with("/v1/videos/") {
        return json_response(404, json!({"error": {"message": "Video not found", "type": "invalid_request_error"}}));
    }

    // Gemini
    if path == "/gem/v1beta/models/veo-3.0-generate-001:predictLongRunning" {
        return json_response(200, json!({"name": "models/veo-3.0-generate-001/operations/op123"}));
    }
    if path == "/gem/v1beta/models/veo-3.0-generate-001/operations/op123" {
        return json_response(
            200,
            json!({
                "name": "models/veo-3.0-generate-001/operations/op123",
                "done": true,
                "metadata": {"createTime": "2026-01-01T00:00:00Z"},
                "response": {"generateVideoResponse": {"generatedSamples": [{"video": {"uri": format!("http://127.0.0.1:{port}/gem/v1beta/files/vid1:download?alt=media"), "mimeType": "video/mp4"}}]}}
            }),
        );
    }
    if path == "/gem/v1beta/files/vid1:download" {
        return bytes_response("video/mp4", &[], video_bytes()[..5000].to_vec());
    }
    if path == "/gem/v1beta/models/text-embedding-004:embedContent" {
        return json_response(200, json!({"embedding": {"values": [0.5, 1, -0.25, 1e-7]}}));
    }
    if path == "/gem/v1beta/models/text-embedding-004:batchEmbedContents" {
        return json_response(200, json!({"embeddings": [{"values": [0.5, 1]}, {"values": [2, -3.5]}]}));
    }
    if path == "/gem/v1beta/models" {
        return json_response(200, json!({"models": [{"name": "models/gemini-2.5-flash-preview-tts", "supportedGenerationMethods": ["generateContent"]}]}));
    }
    if path.ends_with(":generateContent") && path.contains("tts") {
        return json_response(
            200,
            json!({"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "audio/L16;codec=pcm;rate=16000", "data": pcm_base64()}}], "role": "model"}, "finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 3, "totalTokenCount": 5}}),
        );
    }
    json_response(404, json!({"error": "not found", "path": path}))
}

fn free_port() -> u16 {
    StdListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

async fn wait_for_port(port: u16, timeout: Duration) -> bool {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if tokio::net::TcpStream::connect(("127.0.0.1", port)).await.is_ok() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    false
}

// ---------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------

fn write_fixture(dir: &Path, mock_port: u16, key_suffix: &str) {
    let base = format!("http://127.0.0.1:{mock_port}");
    let provider = |id: &str, url: String, models: &[&str]| {
        let models: serde_json::Map<String, Value> = models.iter().map(|m| (m.to_string(), json!({"id": m}))).collect();
        json!({"id": id, "apiKey": format!("pk-{id}{key_suffix}"), "provider_url": url, "models": models, "provider_score": 50, "disabled": false})
    };
    let providers = json!([
        provider(
            "openai-main",
            format!("{base}/v1/chat/completions"),
            &["tts-1", "whisper-1", "dall-e-3", "dall-e-2", "gpt-image-1", "text-embedding-3-small", "sora-2", "sora-2-pro"]
        ),
        provider("openai-quota", format!("{base}/v1/chat/completions"), &["tts-1", "tts-1-hd", "gpt-4o-transcribe"]),
        provider("openai-quota2", format!("{base}/v1/chat/completions"), &["dall-e-3", "sora-2-pro"]),
        provider("gemini-main", format!("{base}/gem/v1beta"), &["veo-3.0-generate-001", "text-embedding-004", "gemini-2.5-flash-preview-tts"]),
    ]);
    let model = |id: &str, caps: &[&str]| json!({"id": id, "object": "model", "owned_by": "test", "providers": 1, "capabilities": caps});
    let models = json!({
        "object": "list",
        "data": [
            model("tts-1", &["audio_output"]),
            model("tts-1-hd", &["audio_output"]),
            model("whisper-1", &["audio_input"]),
            model("gpt-4o-transcribe", &["audio_input"]),
            model("dall-e-3", &["image_output"]),
            model("dall-e-2", &["text"]),
            model("gpt-image-1", &["image_input", "image_output"]),
            model("text-embedding-3-small", &["text"]),
            model("text-embedding-004", &["text"]),
            model("sora-2", &["video_output"]),
            model("sora-2-pro", &["video_output"]),
            model("veo-3.0-generate-001", &["video_output"]),
            model("gemini-2.5-flash-preview-tts", &["audio_output"]),
        ]
    });
    let mut tiers: Value = serde_json::from_str(&std::fs::read_to_string("/home/claude/anygpt-experimental/apps/api/tiers.json").unwrap()).unwrap();
    let mut restricted = tiers["enterprise"].clone();
    restricted["allowed_models"] = json!(["gpt-4o"]);
    tiers["restricted"] = restricted;
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("providers.json"), serde_json::to_string_pretty(&providers).unwrap()).unwrap();
    std::fs::write(dir.join("models.json"), serde_json::to_string_pretty(&models).unwrap()).unwrap();
    std::fs::write(dir.join("tiers.json"), serde_json::to_string_pretty(&tiers).unwrap()).unwrap();
    if !dir.join("keys.json").exists() {
        std::fs::write(dir.join("keys.json"), "{}").unwrap();
    }
}

// ---------------------------------------------------------------------------
// HTTP helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Reply {
    status: u16,
    headers: reqwest::header::HeaderMap,
    body: Bytes,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or(Value::Null)
    }
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
    fn header(&self, name: &str) -> Option<String> {
        self.headers.get(name).and_then(|v| v.to_str().ok()).map(str::to_string)
    }
}

#[derive(Clone)]
enum Payload {
    None,
    Json(Value),
    Raw(&'static str, Vec<u8>),
}

#[derive(Clone)]
struct Call {
    method: &'static str,
    path: String,
    key: KeyKind,
    body: Payload,
    /// Upstream request (method, path) whose payload must match between servers.
    upstream: Option<(&'static str, &'static str)>,
}

#[derive(Clone, Copy)]
enum KeyKind {
    Main,
    Restricted,
}

fn call(method: &'static str, path: &str, body: Payload) -> Call {
    Call { method, path: path.into(), key: KeyKind::Main, body, upstream: None }
}

struct Keys {
    main: String,
    restricted: String,
}

async fn send(client: &reqwest::Client, port: u16, keys: &Keys, c: &Call) -> Reply {
    let url = format!("http://127.0.0.1:{port}{}", c.path);
    let key = match c.key {
        KeyKind::Main => &keys.main,
        KeyKind::Restricted => &keys.restricted,
    };
    let mut rb = client.request(reqwest::Method::from_bytes(c.method.as_bytes()).unwrap(), url).header("authorization", format!("Bearer {key}"));
    match &c.body {
        Payload::None => {}
        Payload::Json(b) => rb = rb.header("content-type", "application/json").body(b.to_string()),
        Payload::Raw(ct, b) => rb = rb.header("content-type", *ct).body(b.clone()),
    }
    let resp = rb.send().await.expect("request");
    let status = resp.status().as_u16();
    let headers = resp.headers().clone();
    let body = resp.bytes().await.unwrap_or_default();
    Reply { status, headers, body }
}

const BOUNDARY: &str = "----testboundary123";

fn multipart(fields: &[(&str, &str)], files: &[(&str, &str, &str, &[u8])]) -> Payload {
    let mut out = Vec::new();
    for (k, v) in fields {
        out.extend_from_slice(format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes());
    }
    for (name, filename, ct, data) in files {
        out.extend_from_slice(format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\nContent-Type: {ct}\r\n\r\n").as_bytes());
        out.extend_from_slice(data);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    Payload::Raw("multipart/form-data; boundary=----testboundary123", out)
}

/// Replace values that legitimately differ between runs / servers.
fn normalize_text(s: &str) -> String {
    let rules: &[(&str, &str)] = &[
        (r" ?\(error_id: [^)]*\)", ""),
        (r"\nerror_id: \S+$", ""),
        (r#""(timestamp)":"[^"]*""#, "\"$1\":\"T\""),
        (r#""created_at":"2026-12[^"]*""#, "\"created_at\":\"T\""),
        (r#","?"error_id":"[^"]*""#, ""),
        (r#","?"id":"req_[^"]*""#, ""),
        (r"gvid_[A-Za-z0-9_-]+", "gvid_X"),
        (r"chatcmpl[-_][A-Za-z0-9_-]+", "chatcmpl_X"),
        (r#""created":17[5-9]\d{7}"#, "\"created\":0"),
        (r"pk-openai-quota(-ts)?|\[REDACTED\]", "KEY"),
        (r"----AnyGPT[A-Za-z]+[0-9a-f]+", "BOUNDARY"),
    ];
    let mut out = s.to_string();
    for (re, rep) in rules {
        out = regex::Regex::new(re).unwrap().replace_all(&out, *rep).into_owned();
    }
    out
}

/// Scenarios where the Rust gateway's video ownership check answers before the provider.
const VIDEO_OWNERSHIP_DIFFS: &[&str] = &["vid-status-unknown", "vid-gemini-unknown", "vid-gemini-unknown-delete", "vid-reserved-content", "vid-character-missing"];

const COMPARED_HEADERS: &[&str] = &["content-type", "cache-control", "allow"];

fn compare(name: &str, rust: &Reply, ts: &Reply) {
    assert_eq!(rust.status, ts.status, "[{name}] status (rust body: {} / ts body: {})", rust.text(), ts.text());
    for h in COMPARED_HEADERS {
        assert_eq!(rust.header(h), ts.header(h), "[{name}] header {h}");
    }
    let (rb, tb) = (normalize_text(&rust.text()), normalize_text(&ts.text()));
    match (serde_json::from_str::<Value>(&rb), serde_json::from_str::<Value>(&tb)) {
        (Ok(a), Ok(b)) => {
            assert_eq!(a, b, "[{name}] json body");
            assert_eq!(rb, tb, "[{name}] json body bytes");
        }
        _ => assert!(rb == tb, "[{name}] body differs (rust {} bytes / ts {} bytes):\n{}\n---\n{}", rb.len(), tb.len(), &rb[..rb.len().min(400)], &tb[..tb.len().min(400)]),
    }
}

fn compare_upstream(name: &str, rust: &Recorded, ts: &Recorded) {
    let ct = |r: &Recorded| r.headers.get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    assert_eq!(normalize_text(&ct(rust)), normalize_text(&ct(ts)), "[{name}] upstream content-type");
    assert_eq!(rust.query, ts.query, "[{name}] upstream query");
    let (rb, tb) = (normalize_text(&String::from_utf8_lossy(&rust.body)), normalize_text(&String::from_utf8_lossy(&ts.body)));
    assert_eq!(rb, tb, "[{name}] upstream body");
}

fn start_ts_server(dir: &Path, port: u16) -> Option<std::process::Child> {
    if std::env::var("MEDIA_TS_COMPARE").ok().as_deref() != Some("1") {
        return None;
    }
    let api_dir = PathBuf::from("/home/claude/anygpt-experimental/apps/api");
    let log = std::fs::File::create(dir.join("ts-server.log")).ok()?;
    let child = std::process::Command::new("bun")
        .arg("run")
        .arg("server.bun.ts")
        .current_dir(&api_dir)
        .env("NODE_ENV", "test")
        .env("PORT", port.to_string())
        .env("DATA_SOURCE_PREFERENCE", "filesystem")
        .env("DATA_CACHE_TTL_MS", "600000")
        .env("API_PROVIDERS_FILE", dir.join("providers.json"))
        .env("API_KEYS_FILE", dir.join("keys.json"))
        .env("API_MODELS_FILE", dir.join("models.json"))
        .env("API_TIERS_FILE", dir.join("tiers.json"))
        .env("CLUSTER_WORKERS", "0")
        .env("PORT_RETRY_COUNT", "0")
        .env("REDIS_URL", "")
        .env("SKIP_ADMIN_KEY_SYNC", "1")
        .env("SKIP_INITIAL_ADMIN_KEY_CHECK", "1")
        .env("ERROR_LOG_TO_REDIS", "false")
        .env("API_KEY_HASH_SECRET", "media-routes-test-secret")
        .env("ANYGPT_LOG_DIR", dir.join("ts-logs"))
        .env("DATA_TMP_DIR", dir.join(".tmp"))
        .stdout(log.try_clone().ok()?)
        .stderr(log)
        .spawn()
        .ok()?;
    Some(child)
}

fn tiny_png() -> Vec<u8> {
    base64::engine::general_purpose::STANDARD.decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=").unwrap()
}

// ---------------------------------------------------------------------------
// The test
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn openai_media_routes_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let dir_path: PathBuf = if std::env::var("MEDIA_KEEP_DIR").is_ok() { dir.keep() } else { dir.path().to_path_buf() };
    let rust_dir = dir_path.join("rust");
    let ts_dir = dir_path.join("ts");

    let mock_state = Arc::new(MockState::default());
    let mock_port = free_port();
    mock_state.port.store(mock_port as usize, Ordering::SeqCst);
    let app = axum::Router::new().fallback(mock_handler).with_state(mock_state.clone());
    let mock_listener = tokio::net::TcpListener::bind(("127.0.0.1", mock_port)).await.unwrap();
    tokio::spawn(async move { axum::serve(mock_listener, app).await.unwrap() });

    write_fixture(&rust_dir, mock_port, "");
    for (var, name) in [("API_KEYS_FILE", "keys.json"), ("API_PROVIDERS_FILE", "providers.json"), ("API_MODELS_FILE", "models.json"), ("API_TIERS_FILE", "tiers.json")] {
        std::env::set_var(var, rust_dir.join(name));
    }
    std::env::set_var("DATA_SOURCE_PREFERENCE", "filesystem");
    std::env::set_var("DATA_CACHE_TTL_MS", "600000");
    std::env::set_var("DATA_TMP_DIR", rust_dir.join(".tmp"));
    std::env::set_var("ANYGPT_LOG_DIR", rust_dir.join("logs"));
    std::env::set_var("API_KEY_HASH_SECRET", "media-routes-test-secret");
    std::env::set_var("UPSTREAM_TIMEOUT_MS", "10000");
    std::env::set_var("LOG_LEVEL", std::env::var("LOG_LEVEL").unwrap_or_else(|_| "info".into()));
    std::env::remove_var("REDIS_URL");

    let main_key = generate_user_api_key("media-user", None, Some("enterprise")).await.unwrap();
    let restricted_key = generate_user_api_key("media-restricted", None, Some("restricted")).await.unwrap();
    // A second user on the same plan, for the video ownership checks.
    let other_key = generate_user_api_key("media-other", None, Some("enterprise")).await.unwrap();
    anygpt_api::modules::data_manager::data_manager().flush_pending_writes().await;
    // The TS server gets its own copy of the data (same users, provider keys tagged "-ts").
    write_fixture(&ts_dir, mock_port, "-ts");
    std::fs::copy(rust_dir.join("keys.json"), ts_dir.join("keys.json")).unwrap();
    let keys = Keys { main: main_key.clone(), restricted: restricted_key };

    // The `/v1` router: auth + usage everywhere, the completion rate limit on the media
    // prefixes (owned by the chat worker's `mod.rs` in the full server), the media
    // routes, plus Rust-only routes exercising the chat / responses fallbacks.
    let mut v1 = Router::new();
    v1.use_at("/", vec![auth_and_usage_middleware_handler()]);
    for prefix in ["/audio", "/images", "/videos", "/embeddings", "/test-fallback"] {
        v1.use_at(prefix, vec![create_rate_limit_middleware()]);
    }
    register_media_routes(&mut v1);
    v1.post(
        "/test-fallback/:kind/:source",
        vec![compat::handler(|req, res| async move {
            let body = req.json().await.unwrap_or(Value::Null);
            let source = if req.param("source") == Some("chat") { FallbackSource::Chat } else { FallbackSource::Responses };
            let model_id = body["model"].as_str().unwrap_or("").to_string();
            let prompt = body["prompt"].as_str().unwrap_or("").to_string();
            let image_url = body["image_url"].as_str().map(str::to_string);
            if req.param("kind") == Some("image") {
                handle_image_gen_fallback_from_chat_or_responses(HandleImageGenFallbackFromChatOrResponsesParams {
                    model_id,
                    prompt,
                    image_url,
                    request_body: body,
                    request: req.clone(),
                    response: res.clone(),
                    source,
                    upstream_timeout_ms: 10_000,
                })
                .await;
            } else {
                handle_video_gen_fallback_from_chat_or_responses(HandleVideoGenFallbackFromChatOrResponsesParams {
                    model_id,
                    prompt,
                    image_url,
                    request_body: body,
                    request: req.clone(),
                    response: res.clone(),
                    source,
                    upstream_timeout_ms: 10_000,
                    set_video_request_cache: video_cache::setter(),
                })
                .await;
            }
            Ok(())
        })],
    );
    let mut server = Server::new(ServerOptions::default());
    server.mount("/v1", v1);
    let rust_port = free_port();
    tokio::spawn(listen(server.compile(), rust_port, std::future::pending()));
    assert!(wait_for_port(rust_port, Duration::from_secs(10)).await);

    let ts_port = free_port();
    let mut ts_child = start_ts_server(&ts_dir, ts_port);
    let client = reqwest::Client::builder().redirect(reqwest::redirect::Policy::none()).build().unwrap();
    let ts_ready = match &ts_child {
        Some(_) => {
            assert!(wait_for_port(ts_port, Duration::from_secs(90)).await, "TS server did not start; see {}", ts_dir.join("ts-server.log").display());
            let start = Instant::now();
            loop {
                let r = client.get(format!("http://127.0.0.1:{ts_port}/v1/audio/voices")).header("authorization", format!("Bearer {main_key}")).send().await;
                if r.map(|r| r.status().as_u16() == 200).unwrap_or(false) || start.elapsed() > Duration::from_secs(60) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
            true
        }
        None => false,
    };

    let png = tiny_png();
    let png_data_url = format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(&png));
    let with_upstream = |mut c: Call, m: &'static str, p: &'static str| {
        c.upstream = Some((m, p));
        c
    };
    let restricted = |mut c: Call| {
        c.key = KeyKind::Restricted;
        c
    };
    let j = Payload::Json;

    let scenarios: Vec<(&str, Call)> = vec![
        ("voices", call("GET", "/v1/audio/voices", Payload::None)),
        ("audio-models", call("GET", "/v1/audio/models", Payload::None)),
        ("tts-bad-json", call("POST", "/v1/audio/speech", Payload::Raw("application/json", b"{nope".to_vec()))),
        ("tts-no-model", call("POST", "/v1/audio/speech", j(json!({"input": "hi"})))),
        ("tts-not-tts", call("POST", "/v1/audio/speech", j(json!({"model": "gpt-4o", "input": "hi"})))),
        ("tts-plan-denied", restricted(call("POST", "/v1/audio/speech", j(json!({"model": "tts-1", "input": "hi"}))))),
        ("tts-no-input", call("POST", "/v1/audio/speech", j(json!({"model": "tts-1"})))),
        ("tts-all-fail", call("POST", "/v1/audio/speech", j(json!({"model": "tts-1-hd", "input": "Hello"})))),
        ("tts-failover", with_upstream(call("POST", "/v1/audio/speech", j(json!({"model": "tts-1", "input": "Hello there", "voice": "nova", "speed": 1.25}))), "POST", "/v1/audio/speech")),
        ("tts-stream", call("POST", "/v1/audio/speech", j(json!({"model": "tts-1", "input": "Hello", "stream": true, "response_format": "opus"})))),
        ("stt-no-model", call("POST", "/v1/audio/transcriptions", multipart(&[("language", "en")], &[("file", "a.wav", "audio/wav", b"RIFF....")]))),
        (
            "stt-multipart",
            with_upstream(call("POST", "/v1/audio/transcriptions", multipart(&[("model", " whisper-1 ")], &[("file", "a.wav", "audio/wav", b"RIFF....")])), "POST", "/v1/audio/transcriptions"),
        ),
        ("stt-query-model", call("POST", "/v1/audio/transcriptions?model=whisper-1", Payload::Raw("audio/wav", b"RIFF....".to_vec()))),
        ("stt-not-stt", call("POST", "/v1/audio/transcriptions?model=tts-1", Payload::Raw("audio/wav", b"RIFF".to_vec()))),
        ("stt-all-fail", call("POST", "/v1/audio/transcriptions?model=gpt-4o-transcribe", Payload::Raw("audio/wav", b"RIFF".to_vec()))),
        ("img-no-model", call("POST", "/v1/images/generations", j(json!({"prompt": "cat"})))),
        ("img-not-image", call("POST", "/v1/images/generations", j(json!({"model": "gpt-4o", "prompt": "cat"})))),
        ("img-no-prompt", call("POST", "/v1/images/generations", j(json!({"model": "dall-e-3"})))),
        ("img-missing-cap", call("POST", "/v1/images/generations", j(json!({"model": "dall-e-2", "prompt": "cat"})))),
        ("img-plan-denied", restricted(call("POST", "/v1/images/generations", j(json!({"model": "dall-e-3", "prompt": "cat"}))))),
        (
            "img-failover",
            with_upstream(call("POST", "/v1/images/generations", j(json!({"model": "dall-e-3", "prompt": "a cat", "n": 1, "quality": "hd", "style": 5}))), "POST", "/v1/images/generations"),
        ),
        (
            "img-response-format-retry",
            with_upstream(call("POST", "/v1/images/generations", j(json!({"model": "gpt-image-1", "prompt": "a dog", "response_format": "b64_json", "size": "512x512"}))), "POST", "/v1/images/generations"),
        ),
        ("img-bad-json", call("POST", "/v1/images/generations", Payload::Raw("application/json", b"[".to_vec()))),
        ("edit-wrong-type", call("POST", "/v1/images/edits", Payload::Raw("text/plain", b"x".to_vec()))),
        ("edit-no-image", call("POST", "/v1/images/edits", multipart(&[("model", "gpt-image-1"), ("prompt", "x")], &[]))),
        (
            "edit-multipart",
            with_upstream(call("POST", "/v1/images/edits", multipart(&[("model", "gpt-image-1"), ("prompt", "add a hat")], &[("image", "a.png", "image/png", &png)])), "POST", "/v1/images/edits"),
        ),
        ("edit-json-sse", call("POST", "/v1/images/edits", j(json!({"model": "gpt-image-1", "prompt": "hat", "images": [{"image_url": "https://x/y.png"}], "stream": true})))),
        ("edit-json", call("POST", "/v1/images/edits", j(json!({"model": "gpt-image-1", "prompt": "hat", "images": [{"image_url": "https://x/y.png"}]})))),
        ("edit-not-image", call("POST", "/v1/images/edits", j(json!({"model": "whisper-1", "prompt": "hat"})))),
        ("emb-bad-json", call("POST", "/v1/embeddings", Payload::Raw("application/json", b"{".to_vec()))),
        ("emb-no-input", call("POST", "/v1/embeddings", j(json!({"model": "text-embedding-3-small"})))),
        ("emb-no-provider", call("POST", "/v1/embeddings", j(json!({"model": "nope-embedding", "input": "x"})))),
        (
            "emb-openai",
            with_upstream(call("POST", "/v1/embeddings", j(json!({"model": "text-embedding-3-small", "input": ["a b", "c"], "encoding_format": "float", "user": null}))), "POST", "/v1/embeddings"),
        ),
        (
            "emb-gemini-single",
            with_upstream(
                call("POST", "/v1/embeddings", j(json!({"model": "text-embedding-004", "input": "hello", "dimensions": 3.7}))),
                "POST",
                "/gem/v1beta/models/text-embedding-004:embedContent",
            ),
        ),
        ("emb-gemini-batch-base64", call("POST", "/v1/embeddings", j(json!({"model": "text-embedding-004", "input": ["a", "b"], "encoding_format": " Base64 "})))),
        ("emb-gemini-bad-input", call("POST", "/v1/embeddings", j(json!({"model": "text-embedding-004", "input": [1, 2]})))),
        ("vid-bad-json", call("POST", "/v1/videos", Payload::Raw("application/json", b"{".to_vec()))),
        ("vid-no-model", call("POST", "/v1/videos", j(json!({"prompt": "x"})))),
        ("vid-not-video", call("POST", "/v1/videos", j(json!({"model": "dall-e-3", "prompt": "x"})))),
        ("vid-no-prompt", call("POST", "/v1/videos/generations", j(json!({"model": "sora-2"})))),
        ("vid-plan-denied", restricted(call("POST", "/v1/videos", j(json!({"model": "sora-2", "prompt": "x"}))))),
        ("vid-create", with_upstream(call("POST", "/v1/videos", j(json!({"model": "sora-2", "prompt": "a red fox", "seconds": 8, "aspect_ratio": "16:9", "seed": 7}))), "POST", "/v1/videos")),
        (
            "vid-create-input-reference",
            with_upstream(call("POST", "/v1/videos", j(json!({"model": "sora-2", "input": "a blue fox", "input_reference": png_data_url, "size": "1280x720"}))), "POST", "/v1/videos"),
        ),
        (
            "vid-create-multipart",
            with_upstream(call("POST", "/v1/videos", multipart(&[("model", "sora-2"), ("prompt", "fox"), ("seconds", "12")], &[("input_reference", "a.png", "image/png", &png)])), "POST", "/v1/videos"),
        ),
        ("vid-multipart-no-boundary", call("POST", "/v1/videos", Payload::Raw("multipart/form-data", b"x".to_vec()))),
        ("vid-multipart-gemini-only", call("POST", "/v1/videos", multipart(&[("model", "veo-3.0-generate-001"), ("prompt", "fox")], &[]))),
        ("vid-no-provider", call("POST", "/v1/videos", j(json!({"model": "sora-unknown", "prompt": "x"})))),
        ("vid-list", with_upstream(call("GET", "/v1/videos?limit=2&order=desc", Payload::None), "GET", "/v1/videos")),
        ("vid-status", call("GET", "/v1/videos/video_123", Payload::None)),
        ("vid-content", call("GET", "/v1/videos/video_123/content?variant=video", Payload::None)),
        ("vid-status-unknown", call("GET", "/v1/videos/video_zzz", Payload::None)),
        ("vid-reserved-get", call("GET", "/v1/videos/edits", Payload::None)),
        ("vid-reserved-delete", call("DELETE", "/v1/videos/Generations", Payload::None)),
        ("vid-reserved-content", call("GET", "/v1/videos/characters/content", Payload::None)),
        ("vid-gemini-unknown", call("GET", "/v1/videos/gvid_unknown123", Payload::None)),
        ("vid-gemini-unknown-delete", call("DELETE", "/v1/videos/gvid_unknown123", Payload::None)),
        ("vid-remix", with_upstream(call("POST", "/v1/videos/video_123/remix", j(json!({"prompt": "make it night"}))), "POST", "/v1/videos/video_123/remix")),
        ("vid-remix-bad-json", call("POST", "/v1/videos/video_123/remix", Payload::Raw("application/json", b"x".to_vec()))),
        ("vid-edit", with_upstream(call("POST", "/v1/videos/edits", j(json!({"video": "video_123", "prompt": "add snow", "model": "sora-2"}))), "POST", "/v1/videos/edits")),
        ("vid-edit-not-video", call("POST", "/v1/videos/edits", j(json!({"video": "video_123", "model": "tts-1"})))),
        ("vid-edit-bad-body", call("POST", "/v1/videos/edits", Payload::Raw("text/plain", b"x".to_vec()))),
        ("vid-extension", call("POST", "/v1/videos/extensions", multipart(&[("video", "video_123"), ("prompt", "longer")], &[]))),
        ("vid-character-json", call("POST", "/v1/videos/characters", j(json!({"name": "Ada"})))),
        ("vid-character", call("POST", "/v1/videos/characters", multipart(&[("name", "Ada")], &[("image", "a.png", "image/png", &png)]))),
        ("vid-character-get", call("GET", "/v1/videos/characters/char_1", Payload::None)),
        ("vid-character-missing", call("GET", "/v1/videos/characters/char_404", Payload::None)),
        ("vid-retry-create", call("POST", "/v1/videos", j(json!({"model": "sora-2-pro", "prompt": "retry me", "seconds": "4"})))),
        ("vid-retry-status", call("GET", "/v1/videos/video_retry_1", Payload::None)),
        ("vid-delete", call("DELETE", "/v1/videos/video_123", Payload::None)),
        (
            "veo-create",
            with_upstream(
                call("POST", "/v1/videos", j(json!({"model": "veo-3.0-generate-001", "prompt": "a waterfall", "aspect_ratio": "16:9", "duration": 8}))),
                "POST",
                "/gem/v1beta/models/veo-3.0-generate-001:predictLongRunning",
            ),
        ),
    ];

    // Expected Rust statuses (asserted whether or not the TS server runs).
    let expected_status = |name: &str| -> u16 {
        match name {
            "tts-bad-json" | "tts-no-model" | "tts-not-tts" | "tts-no-input" | "stt-no-model" | "stt-not-stt" | "img-no-model" | "img-not-image"
            | "img-no-prompt" | "img-missing-cap" | "edit-wrong-type" | "edit-no-image" | "edit-not-image" | "emb-bad-json" | "emb-no-input"
            | "emb-gemini-bad-input" | "vid-bad-json" | "vid-no-model" | "vid-not-video" | "vid-no-prompt" | "vid-multipart-no-boundary"
            | "vid-multipart-gemini-only" | "vid-remix-bad-json" | "vid-edit-not-video" | "vid-edit-bad-body" | "vid-character-json" => 400,
            "tts-plan-denied" | "img-plan-denied" | "vid-plan-denied" => 403,
            "tts-all-fail" => 401,
            "img-bad-json" => 500,
            "emb-no-provider" | "vid-no-provider" | "stt-all-fail" => 503,
            "vid-status-unknown" | "vid-gemini-unknown" | "vid-gemini-unknown-delete" | "vid-character-missing" => 404,
            "vid-reserved-get" | "vid-reserved-delete" => 405,
            "vid-reserved-content" => 404,
            _ => 200,
        }
    };

    let mut compared = 0;
    let mut veo_ids: (String, String) = (String::new(), String::new());
    for (name, c) in &scenarios {
        let rust = send(&client, rust_port, &keys, c).await;
        assert_eq!(rust.status, expected_status(name), "[{name}] rust status: {}", rust.text());
        match *name {
            "tts-failover" => {
                assert_eq!(rust.header("content-type").as_deref(), Some("audio/mpeg"));
                assert_eq!(rust.body.to_vec(), audio_bytes());
                let rec = mock_state.last("rust", "POST", "/v1/audio/speech").unwrap();
                assert_eq!(rec.key, "pk-openai-main");
                assert_eq!(serde_json::from_slice::<Value>(&rec.body).unwrap(), json!({"model": "tts-1", "input": "Hello there", "voice": "nova", "response_format": "mp3", "speed": 1.25, "stream": false}));
            }
            "tts-stream" => assert_eq!(rust.body.to_vec(), audio_bytes()),
            "tts-all-fail" => {
                let text = rust.text();
                assert!(text.contains("TTS upstream error:") && text.contains("[REDACTED]") && !text.contains("pk-openai-quota"), "{text}");
            }
            "stt-multipart" => assert_eq!(rust.json()["text"], "hello world"),
            // The TTS auth failures marked openai-quota (lastErrorCode AUTH_FAILURE), so it
            // is no longer selected for audio.
            "stt-all-fail" => assert!(rust.json()["error"].as_str().unwrap().starts_with("No available provider for STT")),
            "img-failover" => assert_eq!(rust.json()["data"][0]["url"], "https://img.example/a.png"),
            "img-response-format-retry" => {
                assert_eq!(rust.json()["data"][0]["b64_json"], "iVBORw0KGgo=");
                assert!(serde_json::from_slice::<Value>(&mock_state.last("rust", "POST", "/v1/images/generations").unwrap().body).unwrap().get("response_format").is_none());
            }
            "edit-json-sse" => {
                assert_eq!(rust.json()["data"][0]["b64_json"], "QkJC");
                assert_eq!(rust.json()["usage"]["total_tokens"], 5);
            }
            "emb-gemini-single" => {
                assert_eq!(
                    rust.text(),
                    r#"{"object":"list","data":[{"object":"embedding","embedding":[0.5,1,-0.25,1e-7],"index":0}],"model":"text-embedding-004","usage":{"prompt_tokens":2,"total_tokens":2}}"#
                );
                let rec = mock_state.last("rust", "POST", "/gem/v1beta/models/text-embedding-004:embedContent").unwrap();
                assert!(rec.headers.get("authorization").is_none() && rec.query.is_none(), "Gemini key only in x-goog-api-key");
            }
            "vid-create" => {
                assert_eq!(rust.json()["id"], "video_123");
                let up: Value = serde_json::from_slice(&mock_state.last("rust", "POST", "/v1/videos").unwrap().body).unwrap();
                assert_eq!(up, json!({"model": "sora-2", "prompt": "a red fox", "size": "1280x720", "seconds": "8", "seed": 7}));
            }
            "vid-create-input-reference" => {
                let rec = mock_state.last("rust", "POST", "/v1/videos").unwrap();
                let ct = rec.headers.get("content-type").unwrap().to_str().unwrap().to_string();
                assert!(ct.starts_with("multipart/form-data; boundary=----AnyGPTVideoGen"), "{ct}");
                let text = String::from_utf8_lossy(&rec.body).to_string();
                assert!(text.contains("filename=\"input_reference.png\"\r\nContent-Type: image/png"), "{text}");
            }
            "vid-content" => {
                assert_eq!(rust.header("content-type").as_deref(), Some("video/mp4"));
                assert_eq!(rust.header("cache-control").as_deref(), Some("private, max-age=3600"));
                assert_eq!(rust.body.len(), video_bytes().len());
                assert_eq!(mock_state.last("rust", "GET", "/v1/videos/video_123/content").unwrap().query.as_deref(), Some("variant=video"));
            }
            "vid-reserved-get" => assert_eq!(rust.header("allow").as_deref(), Some("POST")),
            // Only the caller's own jobs are listed (video_456 was never started here).
            "vid-list" => assert_eq!(rust.json()["data"].as_array().map(|a| a.len()), Some(1), "{}", rust.text()),
            "vid-retry-status" => {
                let v = rust.json();
                assert_eq!(v["status"], "queued", "{v}");
                assert_eq!(v["original_request_id"], "video_retry_1");
                assert_eq!(v["retried_from_request_id"], "video_retry_1");
                assert_eq!(v["retry_count"], 1);
                let creates: Vec<String> = mock_state
                    .requests
                    .lock()
                    .iter()
                    .filter(|r| r.server == "rust" && r.method == "POST" && r.path == "/v1/videos" && String::from_utf8_lossy(&r.body).contains("retry me"))
                    .map(|r| r.key.clone())
                    .collect();
                assert_eq!(creates.len(), 2, "retried once on another key: {creates:?}");
                assert_ne!(creates[0], creates[1]);
            }
            "veo-create" => {
                let v = rust.json();
                let id = v["id"].as_str().unwrap().to_string();
                assert!(id.starts_with("gvid_"), "{v}");
                assert_eq!(v["provider"], "gemini");
                veo_ids.0 = id;
            }
            _ => {}
        }
        if ts_ready {
            let ts = send(&client, ts_port, &keys, c).await;
            if *name == "veo-create" {
                veo_ids.1 = ts.json()["id"].as_str().unwrap_or("").to_string();
            }
            if *name == "vid-list" {
                // Intended difference: the TS server lists every job on the provider key.
                assert_eq!(ts.json()["data"].as_array().map(|a| a.len()), Some(2));
            } else if VIDEO_OWNERSHIP_DIFFS.contains(name) {
                // Intended difference: an id with no owner is refused before any provider
                // call, so the body is the gateway's own 404 and not the provider's.
                assert_eq!(rust.status, ts.status, "[{name}] status");
            } else {
                compare(name, &rust, &ts);
            }
            if let Some((m, p)) = c.upstream {
                let r = mock_state.last("rust", m, p).unwrap_or_else(|| panic!("[{name}] no rust upstream request"));
                let t = mock_state.last("ts", m, p).unwrap_or_else(|| panic!("[{name}] no ts upstream request"));
                if *name == "vid-create-input-reference" {
                    // Boundaries differ by construction; the parts must match.
                    let strip = |r: &Recorded| {
                        let ct = r.headers.get("content-type").unwrap().to_str().unwrap().to_string();
                        let b = ct.split("boundary=").nth(1).unwrap().to_string();
                        String::from_utf8_lossy(&r.body).replace(&b, "B")
                    };
                    assert_eq!(strip(&r), strip(&t), "[{name}] upstream multipart parts");
                } else {
                    compare_upstream(name, &r, &t);
                }
            }
            compared += 1;
        }
    }

    // Veo status / content (ids are random per server).
    let rust_status = send(&client, rust_port, &keys, &call("GET", &format!("/v1/videos/{}", veo_ids.0), Payload::None)).await;
    assert_eq!(rust_status.status, 200, "{}", rust_status.text());
    assert_eq!(rust_status.json()["status"], "completed");
    assert_eq!(rust_status.json()["content_url"], format!("/v1/videos/{}/content", veo_ids.0));
    let rust_content = send(&client, rust_port, &keys, &call("GET", &format!("/v1/videos/{}/content", veo_ids.0), Payload::None)).await;
    assert_eq!(rust_content.status, 200);
    assert_eq!(rust_content.header("content-type").as_deref(), Some("video/mp4"));
    assert_eq!(rust_content.body.to_vec(), video_bytes()[..5000].to_vec());
    let rust_veo_delete = send(&client, rust_port, &keys, &call("DELETE", &format!("/v1/videos/{}", veo_ids.0), Payload::None)).await;
    assert_eq!(rust_veo_delete.status, 405);
    if ts_ready && !veo_ids.1.is_empty() {
        for (suffix, method) in [("", "GET"), ("/content", "GET"), ("", "DELETE")] {
            let r = send(&client, rust_port, &keys, &call(method, &format!("/v1/videos/{}{suffix}", veo_ids.0), Payload::None)).await;
            let t = send(&client, ts_port, &keys, &call(method, &format!("/v1/videos/{}{suffix}", veo_ids.1), Payload::None)).await;
            compare(&format!("veo {method} {suffix}"), &r, &t);
            compared += 1;
        }
    }

    // Rust-only: video jobs belong to the user who started them. Another user gets the
    // same 404 as for an unknown id on every read, delete, remix and edit, and the list
    // only shows the caller's own jobs.
    let as_other = |method: &str, path: &str, body: Option<Value>| {
        let mut rb = client
            .request(reqwest::Method::from_bytes(method.as_bytes()).unwrap(), format!("http://127.0.0.1:{rust_port}{path}"))
            .header("authorization", format!("Bearer {other_key}"));
        if let Some(b) = body {
            rb = rb.header("content-type", "application/json").body(b.to_string());
        }
        rb.send()
    };
    let upstream_before = mock_state.requests.lock().iter().filter(|r| r.server == "rust" && r.path.starts_with("/v1/videos/video_123")).count();
    for (method, path, body) in [
        ("GET", "/v1/videos/video_123".to_string(), None),
        ("GET", "/v1/videos/video_123/content".to_string(), None),
        ("DELETE", "/v1/videos/video_123".to_string(), None),
        ("POST", "/v1/videos/video_123/remix".to_string(), Some(json!({"prompt": "steal it"}))),
        ("POST", "/v1/videos/edits".to_string(), Some(json!({"video": "video_123", "prompt": "x", "model": "sora-2"}))),
        ("POST", "/v1/videos/extensions".to_string(), Some(json!({"video": "video_123", "prompt": "x", "model": "sora-2"}))),
        ("GET", "/v1/videos/video_remix_1".to_string(), None),
        ("GET", format!("/v1/videos/{}", veo_ids.0), None),
        ("GET", format!("/v1/videos/{}/content", veo_ids.0), None),
        ("GET", "/v1/videos/characters/char_1".to_string(), None),
    ] {
        let r = as_other(method, &path, body).await.unwrap();
        let status = r.status().as_u16();
        let text = r.text().await.unwrap();
        assert_eq!(status, 404, "[other user {method} {path}] {text}");
        assert!(text.contains("Video not found"), "[other user {method} {path}] {text}");
    }
    let upstream_after = mock_state.requests.lock().iter().filter(|r| r.server == "rust" && r.path.starts_with("/v1/videos/video_123")).count();
    assert_eq!(upstream_before, upstream_after, "refused requests never reach the provider");
    let other_list = as_other("GET", "/v1/videos", None).await.unwrap().json::<Value>().await.unwrap();
    assert_eq!(other_list["data"], json!([]), "{other_list}");
    let main_list = send(&client, rust_port, &keys, &call("GET", "/v1/videos", Payload::None)).await.json();
    let ids: Vec<&str> = main_list["data"].as_array().unwrap().iter().filter_map(|v| v["id"].as_str()).collect();
    assert_eq!(ids, ["video_123"], "unowned video_456 is hidden: {main_list}");
    // The owner still has access after another user's attempts.
    let owner_status = send(&client, rust_port, &keys, &call("GET", "/v1/videos/video_123", Payload::None)).await;
    assert_eq!(owner_status.status, 200, "{}", owner_status.text());

    // Rust-only: Gemini native TTS (the TS client always called the public Gemini API).
    let gem_tts = send(&client, rust_port, &keys, &call("POST", "/v1/audio/speech", j(json!({"model": "gemini-2.5-flash-preview-tts", "input": "hi", "voice": "alloy"})))).await;
    assert_eq!(gem_tts.status, 200, "{}", gem_tts.text());
    assert_eq!(gem_tts.header("content-type").as_deref(), Some("audio/wav"));
    assert_eq!(&gem_tts.body[..4], b"RIFF");
    assert_eq!(u32::from_le_bytes(gem_tts.body[24..28].try_into().unwrap()), 16_000);
    assert_eq!(&gem_tts.body[44..], &[0, 1, 2, 3, 4, 5, 6, 7]);
    let tts_req: Value = serde_json::from_slice(&mock_state.last("rust", "POST", "/gem/v1beta/models/gemini-2.5-flash-preview-tts:generateContent").unwrap().body).unwrap();
    assert!(tts_req.to_string().contains("Kore"), "lower-case voice mapped to Kore: {tts_req}");
    let gem_pcm = send(&client, rust_port, &keys, &call("POST", "/v1/audio/speech", j(json!({"model": "gemini-2.5-flash-preview-tts", "input": "hi", "voice": "Puck", "response_format": "pcm"})))).await;
    assert_eq!(gem_pcm.header("content-type").as_deref(), Some("audio/pcm"));
    assert_eq!(gem_pcm.body.to_vec(), vec![0, 1, 2, 3, 4, 5, 6, 7]);

    // Rust-only: chat / responses fallbacks.
    let fb = send(&client, rust_port, &keys, &call("POST", "/v1/test-fallback/image/chat", j(json!({"model": "dall-e-3", "prompt": "a cat"})))).await;
    assert_eq!(fb.status, 200, "{}", fb.text());
    assert_eq!(fb.json()["choices"][0]["message"]["content"], "![generated image](https://img.example/a.png)");
    assert_eq!(fb.json()["usage"], json!({"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}));
    let fb = send(&client, rust_port, &keys, &call("POST", "/v1/test-fallback/image/chat", j(json!({"model": "dall-e-3", "prompt": "a cat", "stream": true})))).await;
    let text = fb.text();
    assert_eq!(fb.header("content-type").as_deref(), Some("text/event-stream"));
    assert!(text.contains("\"delta\":{\"role\":\"assistant\",\"content\":\"![generated image](https://img.example/a.png)\"}") && text.ends_with("data: [DONE]\n\n"), "{text}");
    let fb = send(&client, rust_port, &keys, &call("POST", "/v1/test-fallback/image/responses", j(json!({"model": "dall-e-3", "prompt": "a cat", "stream": true})))).await;
    let text = fb.text();
    let events: Vec<&str> = text.lines().filter_map(|l| l.strip_prefix("event: ")).collect();
    assert_eq!(
        events,
        ["response.created", "response.output_item.added", "response.content_part.added", "response.output_text.delta", "response.output_text.done", "response.content_part.done", "response.output_item.done", "response.completed"]
    );
    let fb = send(&client, rust_port, &keys, &call("POST", "/v1/test-fallback/image/responses", j(json!({"model": "dall-e-3", "prompt": ""})))).await;
    assert_eq!(fb.status, 400);
    assert!(fb.json()["error"]["message"].as_str().unwrap().starts_with("Bad Request: prompt is required for image generation (fallback from /v1/responses)."), "{}", fb.text());
    let fb = send(&client, rust_port, &keys, &call("POST", "/v1/test-fallback/image/chat", j(json!({"model": "gpt-image-1", "prompt": "hat", "image_url": png_data_url})))).await;
    assert_eq!(fb.status, 200, "{}", fb.text());
    assert!(fb.json()["choices"][0]["message"]["content"].as_str().unwrap().starts_with("![generated image]("), "{}", fb.text());
    let edit_up = mock_state.last("rust", "POST", "/v1/images/edits").unwrap();
    assert!(String::from_utf8_lossy(&edit_up.body).contains("filename=\"input.png\""));
    let fb = send(&client, rust_port, &keys, &call("POST", "/v1/test-fallback/video/chat", j(json!({"model": "sora-2", "prompt": "fox"})))).await;
    assert_eq!(fb.status, 200, "{}", fb.text());
    assert_eq!(
        fb.json()["choices"][0]["message"]["content"],
        "Video generation started. Request ID: video_123. Check /v1/videos/video_123 for status and /v1/videos/video_123/content when it is complete.\n<!-- sora2video:video_123 -->"
    );
    assert!(video_cache::get_video_request_cache("video_123").await.is_some(), "fallback stored the cache entry");
    // A follow-up chat with the remix marker remixes the earlier video.
    let fb = send(
        &client,
        rust_port,
        &keys,
        &call(
            "POST",
            "/v1/test-fallback/video/responses",
            j(json!({"model": "sora-2", "prompt": "now at night", "input": [{"role": "assistant", "content": "<!-- sora2video:video_123 -->"}, {"role": "user", "content": "now at night"}]})),
        ),
    )
    .await;
    assert_eq!(fb.status, 200, "{}", fb.text());
    assert!(fb.json()["output_text"].as_str().unwrap().contains("video_remix_1"), "{}", fb.text());
    let fb = send(&client, rust_port, &keys, &call("POST", "/v1/test-fallback/video/chat", j(json!({"model": "sora-unknown", "prompt": "fox"})))).await;
    assert_eq!(fb.status, 503);
    assert!(fb.json()["error"].as_str().unwrap().starts_with("No available provider for video generation"), "{}", fb.text());

    // Throughput: concurrent image generations, TTS downloads, video downloads and
    // embeddings against the Rust server (all must succeed with intact bodies).
    let started = Instant::now();
    let total = 400usize;
    let mut handles = Vec::new();
    let sem = Arc::new(tokio::sync::Semaphore::new(64));
    for i in 0..total {
        let client = client.clone();
        let key = main_key.clone();
        let sem = sem.clone();
        handles.push(tokio::spawn(async move {
            let _permit = sem.acquire_owned().await.unwrap();
            let keys = Keys { main: key, restricted: String::new() };
            let c = match i % 4 {
                0 => call("POST", "/v1/images/generations", Payload::Json(json!({"model": "dall-e-3", "prompt": format!("cat {i}")}))),
                1 => call("POST", "/v1/audio/speech", Payload::Json(json!({"model": "tts-1", "input": "hello"}))),
                2 => call("GET", "/v1/videos/video_123/content", Payload::None),
                _ => call("POST", "/v1/embeddings", Payload::Json(json!({"model": "text-embedding-3-small", "input": "x"}))),
            };
            let t0 = Instant::now();
            let r = send(&client, rust_port, &keys, &c).await;
            let latency = t0.elapsed();
            if r.status == 503 && i < 40 {
                eprintln!("shed body: {}", r.text());
            }
            (i % 4, r.status, r.body.len(), latency)
        }));
    }
    let mut ok = 0usize;
    let mut shed = 0usize;
    let mut latencies: [Vec<Duration>; 4] = Default::default();
    for h in handles {
        let (kind, status, len, latency) = h.await.unwrap();
        latencies[kind].push(latency);
        match (kind, status) {
            (_, 200) => {
                ok += 1;
                match kind {
                    1 => assert_eq!(len, audio_bytes().len()),
                    2 => assert_eq!(len, video_bytes().len()),
                    _ => assert!(len > 0),
                }
            }
            // The embeddings admission queue may shed load (503) by design.
            (3, 503) => {
                shed += 1;
            }
            other => panic!("throughput request failed: {other:?}"),
        }
    }
    let elapsed = started.elapsed();
    eprintln!("throughput: {ok} ok / {shed} shed of {total} in {elapsed:?} ({:.0} req/s)", total as f64 / elapsed.as_secs_f64());
    for (kind, name) in ["images", "tts", "video-content", "embeddings"].iter().enumerate() {
        let mut l = latencies[kind].clone();
        l.sort();
        if !l.is_empty() {
            eprintln!("  {name}: p50 {:?} p95 {:?}", l[l.len() / 2], l[l.len() * 95 / 100]);
        }
    }
    assert!(ok >= total * 3 / 4);

    // Billing: usage was recorded for the key (embeddings on Gemini included).
    anygpt_api::modules::data_manager::data_manager().flush_pending_writes().await;
    let keys_file: Value = serde_json::from_str(&std::fs::read_to_string(rust_dir.join("keys.json")).unwrap()).unwrap();
    let usage = keys_file.to_string();
    assert!(usage.contains("tokenUsage"), "{usage}");
    assert!(mock_state.count("rust", "/gem/v1beta/models/text-embedding-004:batchEmbedContents") == 1);

    if let Some(child) = ts_child.as_mut() {
        let _ = child.kill();
        let _ = child.wait();
        eprintln!("compared {compared} scenarios with the TS server");
    }
}
