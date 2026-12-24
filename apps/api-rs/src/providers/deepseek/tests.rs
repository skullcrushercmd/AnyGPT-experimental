//! DeepSeek tests beyond the shared TS parity suite (`openai/parity_tests.rs` replays the
//! DeepSeek scenarios too): constructor, payload shape, and the line-buffering fix.

use std::convert::Infallible;
use std::time::Duration;

use axum::body::Body;
use bytes::Bytes;
use futures::StreamExt;
use serde_json::json;

use super::*;

async fn serve_pieces(pieces: Vec<&'static [u8]>) -> String {
    let app = axum::Router::new().fallback(move || {
        let pieces = pieces.clone();
        async move {
            let stream = futures::stream::iter(pieces).then(|piece| async move {
                tokio::time::sleep(Duration::from_millis(10)).await;
                Ok::<Bytes, Infallible>(Bytes::from_static(piece))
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
    format!("http://{addr}/chat/completions")
}

fn message(content: &str) -> IMessage {
    serde_json::from_value(json!({ "model": { "id": "deepseek-chat" }, "content": content })).unwrap()
}

#[test]
fn constructor() {
    assert_eq!(DeepseekAI::try_new("", None).unwrap_err().to_string(), "DeepSeek API key is required");
    assert_eq!(DeepseekAI::new("k", None).endpoint_url(), DEEPSEEK_DEFAULT_ENDPOINT);
    assert_eq!(DeepseekAI::new("k", Some("http://h/x")).endpoint_url(), "http://h/x");
    assert!(!format!("{:?}", DeepseekAI::new("secret-key-123", None)).contains("secret-key-123"));
}

#[test]
fn payload_shape() {
    let client = DeepseekAI::new("k", None);
    let msg: IMessage = serde_json::from_value(json!({
        "model": { "id": "deepseek-chat" },
        "content": [{ "type": "input_text", "text": "hi" }],
        "role": " ",
        "tools": [{ "type": "function", "name": "f" }],
        "temperature": 0.5
    }))
    .unwrap();
    let payload = client.build_payload(&msg, true).unwrap();
    // Content parts are passed through untouched (no input_text -> text mapping), the
    // untrimmed whitespace role falls back to "user", sampling params are not sent.
    assert_eq!(
        payload,
        json!({
            "model": "deepseek-chat",
            "messages": [{ "role": "user", "content": [{ "type": "input_text", "text": "hi" }] }],
            "stream": true,
            "tools": [{ "type": "function", "function": { "name": "f" } }]
        })
    );
}

#[tokio::test]
async fn stream_lines_split_across_reads_are_not_lost() {
    // The TS split each network read on "\n" independently and lost these deltas.
    let url = serve_pieces(vec![
        b"data: {\"choices\":[{\"delta\":{\"content\":\"Hel",
        b"lo\"}}]}\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\" w\xc3",
        b"\xa9\"}}]}\n\nda",
        b"ta: [DONE]\n\n",
    ])
    .await;
    let client = DeepseekAI::new("k", Some(&url));
    let chunks: Vec<_> = client.send_message_stream(&message("hi")).await.unwrap().collect().await;
    let chunks: Vec<_> = chunks.into_iter().map(|c| c.unwrap()).collect();
    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0].chunk, "Hello");
    assert_eq!(chunks[1].response, "Hello wé");
    assert_eq!(chunks[2].chunk, "");
    assert_eq!(chunks[2].response, "Hello wé");
}

#[tokio::test]
async fn http_errors_are_wrapped_with_latency() {
    crate::providers::openai::test_mock::isolate_logs();
    let app = axum::Router::new().fallback(|| async {
        (axum::http::StatusCode::UNAUTHORIZED, axum::Json(json!({ "error": { "message": "bad key secret-key-123" } })))
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let client = DeepseekAI::new("secret-key-123", Some(&format!("http://{addr}/chat/completions")));
    let err = client.send_message(&message("hi")).await.unwrap_err().to_string();
    assert!(err.starts_with("DeepSeek API call failed: bad key [redacted-api-key] (latency "), "{err}");
    let mut stream = client.send_message_stream(&message("hi")).await.unwrap();
    let err = stream.next().await.unwrap().unwrap_err().to_string();
    assert!(err.starts_with("DeepSeek API stream call failed: bad key [redacted-api-key] (latency "), "{err}");
    let Err(err) = client.create_passthrough_stream(&message("hi")).await else { panic!("expected an error") };
    assert_eq!(err.to_string(), "Request failed with status code 401");
}
