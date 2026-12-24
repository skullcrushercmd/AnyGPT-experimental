//! Unit tests for the OpenAI client: endpoint/model routing, parameter parsing, the SSE
//! line consumer, error flagging, redaction, timeouts and body caps.

use std::convert::Infallible;
use std::time::Duration;

use axum::body::Body;
use bytes::Bytes;
use futures::StreamExt;
use serde_json::json;

use super::*;
use crate::providers::interfaces::{AiProvider, IMessage};

const KEY: &str = "sk-unit-test-key-0001";

fn message(model: &str, content: &str) -> IMessage {
    serde_json::from_value(json!({ "model": { "id": model }, "content": content })).unwrap()
}

/// Serve one route returning a body stream built from `(delay_ms, piece)` pairs.
async fn serve_pieces(pieces: Vec<(u64, &'static str)>) -> String {
    let app = axum::Router::new().fallback(move || {
        let pieces = pieces.clone();
        async move {
            let stream = futures::stream::iter(pieces).then(|(delay, piece)| async move {
                tokio::time::sleep(Duration::from_millis(delay)).await;
                Ok::<Bytes, Infallible>(Bytes::from_static(piece.as_bytes()))
            });
            axum::response::Response::builder()
                .header("content-type", "text/event-stream")
                .body(Body::from_stream(stream))
                .unwrap()
        }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}/v1/chat/completions")
}

#[test]
fn constructor_errors_match_ts() {
    assert_eq!(
        OpenAI::try_new("", None).unwrap_err().to_string(),
        "Either an OpenAI API key or an endpoint URL must be provided"
    );
    assert_eq!(
        OpenAI::try_new("not-openai", None).unwrap_err().to_string(),
        "Endpoint URL must be provided if API key is not an OpenAI API key"
    );
    assert_eq!(OpenAI::new(KEY, None).endpoint_url(), OPENAI_CHAT_ENDPOINT);
    assert_eq!(OpenAI::new("", Some("http://h/v1")).endpoint_url(), "http://h/v1");
    // Debug output never shows the key.
    assert!(!format!("{:?}", OpenAI::new(KEY, None)).contains(KEY));
}

#[tokio::test]
async fn invalid_client_fails_calls_with_constructor_message() {
    let client = OpenAI::new("", None);
    let err = client.send_message(&message("gpt-4o", "hi")).await.unwrap_err();
    assert_eq!(err.to_string(), "Either an OpenAI API key or an endpoint URL must be provided");
}

#[test]
fn endpoint_resolution() {
    let default = OpenAI::new(KEY, None);
    assert_eq!(default.resolve_chat_endpoint(), OPENAI_CHAT_ENDPOINT);
    assert_eq!(default.resolve_responses_endpoint(), OPENAI_RESPONSES_ENDPOINT);
    assert_eq!(default.resolve_endpoint("gpt-5", false), OPENAI_RESPONSES_ENDPOINT);
    assert_eq!(default.resolve_endpoint("gpt-4o", false), OPENAI_CHAT_ENDPOINT);
    assert_eq!(default.resolve_endpoint("gpt-4o", true), OPENAI_RESPONSES_ENDPOINT);

    let v1 = OpenAI::new(KEY, Some("https://h.example/v1"));
    assert_eq!(v1.resolve_chat_endpoint(), "https://h.example/v1/chat/completions");
    assert_eq!(v1.resolve_responses_endpoint(), "https://h.example/v1/responses");

    let chat = OpenAI::new(KEY, Some("https://h.example/openai/v1/chat/completions?x=1"));
    assert_eq!(chat.resolve_chat_endpoint(), "https://h.example/openai/v1/chat/completions");
    assert_eq!(chat.resolve_responses_endpoint(), "https://h.example/openai/v1/responses?x=1");

    let resp = OpenAI::new(KEY, Some("https://h.example/v1/responses"));
    assert_eq!(resp.resolve_chat_endpoint(), "https://h.example/v1/chat/completions");

    let other = OpenAI::new(KEY, Some("https://h.example/v1/models/x"));
    assert_eq!(other.resolve_chat_endpoint(), "https://h.example/v1/chat/completions");
    assert_eq!(other.resolve_responses_endpoint(), "https://h.example/v1/responses");

    let bare = OpenAI::new(KEY, Some("https://h.example/generate"));
    assert_eq!(bare.resolve_chat_endpoint(), "https://h.example/generate");
    assert_eq!(bare.resolve_responses_endpoint(), "https://h.example/generate");
}

#[test]
fn responses_api_routing() {
    for (model, expected) in [
        ("gpt-5", true),
        ("openai/gpt-5-mini", true),
        ("gpt-4.1-nano", true),
        ("o3-mini", true),
        ("o1-pro", true),
        ("my_pro_model", true),
        ("codex-mini-latest", true),
        ("computer-use-preview", true),
        ("grok-4-multi-agent", true),
        ("omni-moderation", true),
        ("gpt-4o", false),
        ("o1-mini", false),
        ("proxy-model", false),
        ("deepseek-chat", false),
    ] {
        assert_eq!(should_use_responses_api(model, false), expected, "{model}");
    }
    assert!(should_use_responses_api("gpt-4o", true));
    assert_eq!(normalize_model_id("OpenAI/GPT-4o"), "gpt-4o");
    assert!(is_responses_only_model("o4-mini"));
    assert!(!is_responses_only_model("gpt-5"));
    assert!(!supports_sampling_params("gpt-5-mini"));
    assert!(supports_sampling_params("gpt-4o"));
    assert!(supports_reasoning_param("o1-mini"));
    assert!(!supports_reasoning_param("gpt-4o"));
}

#[test]
fn xai_helpers() {
    assert!(is_xai_base_url(Some("https://api.x.ai/v1")));
    assert!(is_xai_base_url(Some("api.x.ai")));
    assert!(!is_xai_base_url(Some("https://x.ai.example.com/v1")));
    assert!(!is_xai_base_url(None));
    assert!(is_xai_multi_agent_model(Some(" Grok-4-Multi-Agent ")));
    let err = assert_supported_xai_chat_completions_request(Some("https://api.x.ai/v1"), Some(" grok-multi-agent "), "sendMessage")
        .unwrap_err();
    assert_eq!(
        err.message,
        "xAI chat completions do not support multi-agent model grok-multi-agent for sendMessage; route this model to a compatible endpoint instead."
    );
    assert_eq!(err.fields["code"], "xai_multi_agent_chat_completions_unsupported");
    assert!(assert_supported_xai_chat_completions_request(Some("https://api.openai.com"), Some("multi-agent"), "x").is_ok());
}

#[test]
fn unsupported_param_parsing() {
    assert_eq!(normalize_unsupported_param_name(" 'Temperature' ").as_deref(), Some("temperature"));
    assert_eq!(normalize_unsupported_param_name("messages[0].content").as_deref(), Some("messages"));
    assert_eq!(normalize_unsupported_param_name("`text.format`").as_deref(), Some("text"));
    assert_eq!(normalize_unsupported_param_name("  "), None);
    assert_eq!(normalize_unsupported_param_name("'.x'"), None);

    let err = |msg: &str| UpstreamError { data: Some(json!({ "error": { "message": msg } })), ..Default::default() };
    assert_eq!(extract_unsupported_params(&err("Unrecognized request argument supplied: logprobs")), vec!["logprobs"]);
    assert_eq!(extract_unsupported_params(&err("Unknown parameter: 'text.verbosity'.")), vec!["text"]);
    assert_eq!(extract_unsupported_params(&err("Invalid request: 'seed' is not supported here")), vec!["seed"]);
    assert_eq!(
        extract_unsupported_params(&err("Unsupported parameters: top_p, presence_penalty. Remove them")),
        vec!["top_p", "presence_penalty"]
    );
    let with_param = UpstreamError {
        data: Some(json!({ "error": { "message": "Unsupported parameter: 'max_tokens'", "param": "max_tokens" } })),
        ..Default::default()
    };
    assert_eq!(extract_unsupported_params(&with_param), vec!["max_tokens"]);
    assert!(extract_unsupported_params(&err("something else")).is_empty());
}

#[test]
fn strip_unsupported_params_pairs() {
    let client = OpenAI::new(KEY, None);
    let payload = json!({
        "model": "m", "messages": [], "stream": true, "max_tokens": 5, "max_output_tokens": 5,
        "tools": [], "tool_choice": "auto", "audio": {}, "modalities": ["text"], "temperature": 1
    });
    let (cleaned, removed) =
        client.inner.strip_unsupported_params_from_payload(payload.clone(), "m", Some(&["max_tokens".into(), "tool_choice".into(), "audio".into()]));
    assert_eq!(cleaned, json!({ "model": "m", "messages": [], "stream": true, "temperature": 1 }));
    assert_eq!(removed, vec!["max_tokens", "tool_choice", "audio", "max_output_tokens", "tools", "modalities"]);
    // Protected keys are never stripped.
    let (cleaned, removed) = client.inner.strip_unsupported_params_from_payload(payload.clone(), "m", Some(&["model".into(), "messages".into()]));
    assert_eq!(cleaned, payload);
    assert!(removed.is_empty());
    // Learned params are remembered per normalized model id, with a bound.
    client.inner.record_unsupported_params("Vendor/M", &["temperature".into()]);
    let (cleaned, _) = client.inner.strip_unsupported_params_from_payload(json!({"model": "m", "temperature": 1}), "m", None);
    assert_eq!(cleaned, json!({"model": "m"}));
    let many: Vec<String> = (0..200).map(|i| format!("p{i}")).collect();
    client.inner.record_unsupported_params("m", &many);
    assert_eq!(client.inner.unsupported_params_by_model.lock()["m"].len(), MAX_TRACKED_PARAMS_PER_MODEL);
}

#[test]
fn responses_format_name_sanitizing() {
    assert_eq!(sanitize_responses_format_name(" My Schema! v2 "), "My_Schema_v2");
    assert_eq!(sanitize_responses_format_name("!!!"), "structured_response");
    assert_eq!(sanitize_responses_format_name(&"a".repeat(80)).len(), 64);
    assert_eq!(
        normalize_responses_text_format(Some(&json!({ "properties": { "a": {} } }))),
        Some(json!({ "type": "json_schema", "name": "structured_response", "schema": { "properties": { "a": {} } } }))
    );
    assert_eq!(normalize_responses_text_format(Some(&json!({ "type": "json_schema" }))), None);
    assert_eq!(normalize_responses_text_format(Some(&json!("json"))), None);
}

#[test]
fn sse_line_consumer_buffers_lines_and_utf8() {
    let mut c = SseLineConsumer::new();
    let text = "data: {\"t\":\"été\"}\r\ndata:[DONE]\n: comment\nevent: x\n";
    let bytes = text.as_bytes();
    // Split inside the multi-byte "é" and inside the "data:" prefix.
    let cut1 = text.find('é').unwrap() + 1;
    let cut2 = text.find("[DONE]").unwrap() - 3;
    let mut out = c.feed(&bytes[..cut1]);
    assert!(out.is_empty());
    out.extend(c.feed(&bytes[cut1..cut2]));
    out.extend(c.feed(&bytes[cut2..]));
    assert_eq!(out, vec!["{\"t\":\"été\"}".to_string(), "[DONE]".to_string()]);
    // A trailing partial line waits for its newline.
    assert!(c.feed(b"data: partial").is_empty());
    assert_eq!(c.feed(b"\n"), vec!["partial".to_string()]);
}

#[test]
fn extraction_helpers_follow_js_semantics() {
    // `??` stops at the first non-nullish value even when it is not a string.
    assert_eq!(extract_image_from_part(Some(&json!({ "image_url": { "detail": "x" }, "url": "u" }))), None);
    assert_eq!(extract_image_from_part(Some(&json!({ "image_url": null, "url": "u" }))).as_deref(), Some("u"));
    assert_eq!(
        extract_image_from_part(Some(&json!({ "image": { "data": "QQ==", "mime_type": "jpeg" } }))).as_deref(),
        Some("data:image/jpeg;base64,QQ==")
    );
    assert_eq!(
        extract_audio_from_part(Some(&json!({ "output_audio": { "base64": "AA" } }))).as_deref(),
        Some("data:audio/wav;base64,AA")
    );
    assert_eq!(normalize_content(None), "undefined");
    assert_eq!(normalize_content(Some(&json!(null))), "null");
    assert_eq!(normalize_content(Some(&json!(1.5))), "1.5");
    assert_eq!(normalize_content(Some(&json!([{ "type": "x" }]))), "[{\"type\":\"x\"}]");
    assert_eq!(extract_reasoning_text(Some(&json!([" a ", { "text": "b" }, 3]))).as_deref(), Some("ab"));
    assert_eq!(extract_reasoning_text(Some(&json!("   "))), None);
    // `||` chain in the stream chunk extractor coerces like `fullResponse += chunk`.
    assert_eq!(extract_chat_stream_chunk(&json!({ "choices": [{ "delta": { "content": 5 } }] })), "5");
    assert_eq!(
        build_responses_tool_call(&json!({ "type": "function_call", "name": "f", "arguments": null, "call_id": "c" })),
        // `null ?? undefined` is undefined, so the fallback "{}" applies (checked against the TS).
        Some(json!({ "id": "c", "type": "function", "function": { "name": "f", "arguments": "{}" } }))
    );
    let generated = build_responses_tool_call(&json!({ "name": "f" })).unwrap();
    let id = generated["id"].as_str().unwrap();
    assert!(id.starts_with("call_") && id.len() == 13, "{id}");
    assert_eq!(normalize_responses_function_item_id(Some(&json!(" call_x ")), None), "fc_x");
    assert_eq!(normalize_responses_function_item_id(None, Some("call_y")), "fc_y");
    assert_eq!(normalize_responses_function_item_id(Some(&json!("abc")), None), "fc_abc");
}

#[test]
fn chat_payload_audio_defaults_and_stream_options() {
    let client = OpenAI::new(KEY, None);
    let mut msg = message("gpt-4o-audio-preview", "hi");
    msg.stream_options = Some(serde_json::from_value(json!({ "include_usage": true })).unwrap());
    let payload = client.build_chat_payload(&msg, true).unwrap();
    assert_eq!(payload["modalities"], json!(["text", "audio"]));
    assert_eq!(payload["audio"], json!({ "voice": "alloy", "format": "pcm16" }));
    // Default endpoint keeps include_usage; custom endpoints drop it.
    assert_eq!(payload["stream_options"], json!({ "include_usage": true }));
    let custom = OpenAI::new(KEY, Some("http://h/v1"));
    assert!(custom.build_chat_payload(&msg, true).unwrap().get("stream_options").is_none());
    // Audio input disables the forced audio output.
    let mut with_audio: IMessage = serde_json::from_value(json!({
        "model": { "id": "gpt-4o-audio-preview" },
        "content": [{ "type": "input_audio", "input_audio": { "data": "AA", "format": "wav" } }]
    }))
    .unwrap();
    with_audio.modalities = None;
    let payload = client.build_chat_payload(&with_audio, false).unwrap();
    assert!(payload.get("modalities").is_none());
}

#[test]
fn responses_payload_collapses_and_maps_assistant_text() {
    let client = OpenAI::new(KEY, None);
    let msg: IMessage = serde_json::from_value(json!({
        "model": { "id": "gpt-5" },
        "content": "",
        "messages": [
            { "role": "developer", "content": "dev" },
            { "role": "user", "content": "one" },
            { "role": "user", "content": "two" }
        ],
        "reasoning": " medium ",
        "max_tokens": 7
    }))
    .unwrap();
    let payload = client.build_responses_payload(&msg, false).unwrap();
    assert_eq!(
        payload["input"],
        json!([
            { "role": "developer", "content": [{ "type": "input_text", "text": "dev" }] },
            { "role": "user", "content": [{ "type": "input_text", "text": "two" }] }
        ])
    );
    assert_eq!(payload["reasoning"], json!({ "effort": "medium" }));
    assert_eq!(payload["max_output_tokens"], json!(7.0));
    // An assistant turn makes the input stateful: no collapse, text becomes output_text.
    let msg: IMessage = serde_json::from_value(json!({
        "model": { "id": "gpt-5" },
        "content": "",
        "messages": [
            { "role": "user", "content": "one" },
            { "role": "assistant", "content": "ans" },
            { "role": "user", "content": "two" }
        ]
    }))
    .unwrap();
    let payload = client.build_responses_payload(&msg, true).unwrap();
    assert_eq!(payload["input"][1], json!({ "role": "assistant", "content": [{ "type": "output_text", "text": "ans" }] }));
    assert_eq!(payload["input"].as_array().unwrap().len(), 3);
    assert_eq!(payload["stream"], json!(true));
    assert_eq!(
        serde_json::from_str::<Value>(&js_json_stringify(&json!({ "n": 7.0 }))).unwrap(),
        json!({ "n": 7 }),
        "request bodies use JS number formatting"
    );
}

#[test]
fn computer_use_sets_truncation() {
    let client = OpenAI::new(KEY, None);
    let payload = client.build_responses_payload(&message("computer-use-preview", "click"), false).unwrap();
    assert_eq!(payload["truncation"], "auto");
}

#[test]
fn stream_error_flags() {
    let client = OpenAI::new(KEY, None);
    let timeout = UpstreamError::timeout(100, "http://h");
    let d = client.inner.wrap_stream_error(&timeout);
    assert_eq!(d.message, "API stream call failed: timeout of 100ms exceeded");
    assert_eq!(d.fields["retryable"], true);
    assert_eq!(d.fields["failureOrigin"], "upstream_provider");
    assert_eq!(d.fields["providerSwitchWorthless"], true);

    let refused = UpstreamError {
        message: "connect ECONNREFUSED 127.0.0.1:9".into(),
        code: Some("ECONNREFUSED".into()),
        is_http: true,
        ..Default::default()
    };
    let d = client.inner.wrap_stream_error(&refused);
    assert_eq!(d.message, "API stream call failed: connect ECONNREFUSED 127.0.0.1:9");
    assert!(d.fields.get("retryable").is_none());

    let gateway = UpstreamError::plain("Service Unavailable from cloudflare");
    let d = client.inner.wrap_stream_error(&gateway);
    assert_eq!(d.fields["retryable"], true);
    assert!(d.fields.get("providerSwitchWorthless").is_none());

    let auth = UpstreamError::plain("invalid_api_key: nope");
    let d = client.inner.wrap_stream_error(&auth);
    assert_eq!(d.fields["retryable"], false);
    assert_eq!(d.fields["failureOrigin"], "provider_auth");
    assert!(d.fields.get("status").is_none());
}

#[test]
fn errors_and_logs_never_contain_the_key() {
    let client = OpenAI::new(KEY, Some("http://h/v1?api_key=sk-query-secret-123456"));
    let err = UpstreamError {
        message: format!("Request failed: key {KEY}"),
        status: Some(401),
        data: Some(json!({ "error": { "message": format!("bad key {KEY}") } })),
        is_http: true,
        url: Some(client.endpoint_url().to_string()),
        ..Default::default()
    };
    let summary = err.log_summary(KEY);
    let value = err.to_value(KEY).to_string();
    let wrapped = client.inner.wrap_stream_error(&err).message;
    for text in [&summary, &value, &wrapped] {
        assert!(!text.contains(KEY), "{text}");
        assert!(!text.contains("sk-query-secret"), "{text}");
    }
    assert!(!client.inner.log_url(client.endpoint_url()).contains("sk-query-secret"));
}

#[tokio::test]
async fn idle_timeout_fires_between_chunks_but_long_streams_survive() {
    // Gaps of 80ms with a 300ms idle budget: a 1.2s stream completes (no total timeout).
    let pieces: Vec<(u64, &'static str)> = (0..15).map(|_| (80u64, "data: {}\n\n")).collect();
    let url = serve_pieces(pieces).await;
    let mut resp = http::http_client().get(&url).send().await.unwrap();
    let mut count = 0;
    while let Some(c) = next_chunk_idle(&mut resp, 300, &url).await.unwrap() {
        count += c.len();
    }
    assert_eq!(count, 15 * "data: {}\n\n".len());

    // A 1s stall with a 200ms idle budget fails like axios' timeout.
    let url = serve_pieces(vec![(0, "data: {}\n\n"), (1000, "data: late\n\n")]).await;
    let mut resp = http::http_client().get(&url).send().await.unwrap();
    assert!(next_chunk_idle(&mut resp, 200, &url).await.unwrap().is_some());
    let err = next_chunk_idle(&mut resp, 200, &url).await.unwrap_err();
    assert_eq!(err.message, "timeout of 200ms exceeded");
    assert_eq!(err.code.as_deref(), Some("ECONNABORTED"));
}

#[tokio::test]
async fn non_stream_timeout_and_body_cap() {
    let url = serve_pieces(vec![(800, "{}")]).await;
    let req = http::http_client().post(&url).body("{}");
    let err = post_json_with(req, &url, Some(150)).await.unwrap_err();
    assert_eq!(err.message, "timeout of 150ms exceeded");

    let url = serve_pieces(vec![(0, "0123456789"), (0, "0123456789")]).await;
    let resp = http::http_client().get(&url).send().await.unwrap();
    let err = read_body_limited(resp, 15, 1000, &url).await.unwrap_err();
    assert_eq!(err.message, "maxContentLength size of 15 exceeded");
}

#[tokio::test]
async fn connection_refused_is_reported_like_axios() {
    super::test_mock::isolate_logs();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let url = format!("http://127.0.0.1:{port}/v1/chat/completions?key=sk-secret-in-query-0000");
    let client = OpenAI::new(KEY, Some(&url));
    let err = client.send_message(&message("gpt-4o", "hi")).await.unwrap_err();
    assert_eq!(err.to_string(), format!("API call failed: connect ECONNREFUSED 127.0.0.1:{port}"));

    let mut stream = client.send_message_stream(&message("gpt-4o", "hi")).await.unwrap();
    let err = stream.next().await.unwrap().unwrap_err();
    assert_eq!(err.to_string(), format!("API stream call failed: connect ECONNREFUSED 127.0.0.1:{port}"));
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn dropping_the_stream_stops_the_upstream_read() {
    let pieces: Vec<(u64, &'static str)> =
        (0..200).map(|_| (20u64, "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n")).collect();
    let url = serve_pieces(pieces).await;
    let client = OpenAI::new(KEY, Some(&url));
    let mut stream = client.send_message_stream(&message("gpt-4o", "hi")).await.unwrap();
    let first = stream.next().await.unwrap().unwrap();
    assert_eq!(first.chunk, "x");
    drop(stream);
    // The producer task notices the closed channel and exits; nothing to assert beyond
    // not hanging or panicking.
    tokio::time::sleep(Duration::from_millis(100)).await;
}

/// Throughput smoke test against a local mock (run with `--ignored --nocapture`).
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore]
async fn throughput_smoke() {
    use std::sync::Arc;
    let app = axum::Router::new()
        .route(
            "/v1/chat/completions",
            axum::routing::post(|body: axum::body::Bytes| async move {
                let v: Value = serde_json::from_slice(&body).unwrap_or_default();
                if v["stream"] == true {
                    let events: Vec<Result<Bytes, Infallible>> = (0..20)
                        .map(|i| Ok(Bytes::from(format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"t{i} \"}}}}]}}\n\n"))))
                        .chain(std::iter::once(Ok(Bytes::from_static(b"data: [DONE]\n\n"))))
                        .collect();
                    return axum::response::Response::builder()
                        .header("content-type", "text/event-stream")
                        .body(Body::from_stream(futures::stream::iter(events)))
                        .unwrap();
                }
                axum::response::Response::builder()
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
                               "usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}})
                        .to_string(),
                    ))
                    .unwrap()
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let client = Arc::new(OpenAI::new(KEY, Some(&format!("http://{addr}/v1/chat/completions"))));
    let msg = Arc::new(message("gpt-4o-mini", "hello"));

    for (label, total, concurrency, streaming) in [("send_message", 20_000usize, 256usize, false), ("send_message_stream", 5_000, 256, true)] {
        let start = Instant::now();
        let sem = Arc::new(tokio::sync::Semaphore::new(concurrency));
        let mut handles = Vec::with_capacity(total);
        for _ in 0..total {
            let permit = sem.clone().acquire_owned().await.unwrap();
            let (client, msg) = (client.clone(), msg.clone());
            handles.push(tokio::spawn(async move {
                let _permit = permit;
                if streaming {
                    let chunks: Vec<_> = client.send_message_stream(&msg).await.unwrap().collect().await;
                    assert_eq!(chunks.len(), 21);
                    assert!(chunks.iter().all(|c| c.is_ok()));
                } else {
                    assert_eq!(client.send_message(&msg).await.unwrap().response, "ok");
                }
            }));
        }
        for h in handles {
            h.await.unwrap();
        }
        let secs = start.elapsed().as_secs_f64();
        println!("{label}: {total} requests, concurrency {concurrency}: {:.0} req/s ({secs:.2}s)", total as f64 / secs);
    }
}
