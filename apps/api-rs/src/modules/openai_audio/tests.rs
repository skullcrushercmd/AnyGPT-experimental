//! Tests for the audio forwarding port: TTS / STT against an axum mock compared with
//! `apps/api/modules/openaiAudio.ts` run under bun against the same scenarios (see
//! `gemini_video/parity_gen.ts`; provider selection and billing are stubbed there, here
//! the `*_with_provider` halves are driven with the same provider key), plus helpers.

use super::*;
use crate::modules::gemini_video::test_mock::MockServer;
use crate::modules::gemini_video::tests_support::{scenarios_of, unsubst};
use base64::Engine;
use serde_json::json;

fn opt_str(v: &Value) -> Option<&str> {
    v.as_str()
}

async fn run(kind: &str, sc: &Value, base: &str) -> Value {
    let a = &sc["args"];
    let provider = ProviderKey { api_key: "sk-test-key".into(), base_url: base.to_string() };
    let (res, captured) = Response::detached();
    let billed: Value = if kind == "tts" {
        let options = TtsForwardOptions {
            model_id: a["modelId"].as_str().unwrap(),
            input: a["input"].as_str().unwrap(),
            voice: opt_str(&a["voice"]),
            response_format: opt_str(&a["responseFormat"]),
            speed: a["speed"].as_f64(),
            stream: a["stream"].as_bool(),
            user_api_key: "user-key",
            response: &res,
            upstream_timeout_ms: 5000,
        };
        if options.input.is_empty() {
            forward_tts_to_openai(options).await.unwrap();
            json!([])
        } else if forward_tts_with_provider(&provider, &options).await.unwrap() {
            json!([[tts_billed_tokens(options.input), "user-key"]])
        } else {
            json!([])
        }
    } else {
        let options = SttForwardOptions {
            model_id: a["modelId"].as_str().unwrap(),
            audio: SttAudio { data: a["audio"]["data"].as_str().unwrap(), format: a["audio"]["format"].as_str().unwrap() },
            language: opt_str(&a["language"]),
            prompt: opt_str(&a["prompt"]),
            temperature: a["temperature"].as_f64(),
            response_format: opt_str(&a["responseFormat"]),
            user_api_key: "user-key",
            response: &res,
            upstream_timeout_ms: 5000,
        };
        match normalize_input_audio(options.audio.data, options.audio.format) {
            None => {
                forward_stt_to_openai(options).await.unwrap();
                json!([])
            }
            Some(audio) => {
                if forward_stt_with_provider(&provider, &audio, &options).await.unwrap() {
                    json!([[100, "user-key"]])
                } else {
                    json!([])
                }
            }
        }
    };
    let (status, headers, body) = captured.collect().await;
    let content_type = headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("content-type")).map(|(_, v)| v.clone());
    let mut parsed: Option<Value> = serde_json::from_slice(&body).ok();
    if let Some(Value::Object(m)) = parsed.as_mut() {
        if m.contains_key("timestamp") {
            m.insert("timestamp".into(), json!("T"));
        }
    }
    let body_b64 = if parsed.is_none() { Some(base64::engine::general_purpose::STANDARD.encode(&body)) } else { None };
    json!({ "status": status, "contentType": content_type, "json": parsed, "bodyBase64": body_b64, "billed": billed })
}

/// JS `Math.ceil` results are integers; compare billed token counts numerically.
fn normalize_billed(mut v: Value) -> Value {
    if let Some(list) = v["billed"].as_array_mut() {
        for entry in list {
            if let Some(n) = entry[0].as_f64() {
                entry[0] = json!(n as i64);
            }
        }
    }
    v
}

async fn parity(kind: &str) {
    let cases = scenarios_of(kind);
    assert!(!cases.is_empty());
    for (sc, expected) in cases {
        let name = sc["name"].as_str().unwrap();
        let mock = MockServer::start(sc["routes"].as_array().unwrap().clone()).await;
        let actual = normalize_billed(run(kind, &sc, &mock.base).await);
        assert_eq!(
            serde_json::to_string_pretty(&actual).unwrap(),
            serde_json::to_string_pretty(&normalize_billed(expected["result"].clone())).unwrap(),
            "{name}: result differs from the TS"
        );
        assert_eq!(
            serde_json::to_string_pretty(&unsubst(&json!(mock.captured()), &mock.base)).unwrap(),
            serde_json::to_string_pretty(&expected["captured"]).unwrap(),
            "{name}: upstream request differs from the TS"
        );
    }
}

#[tokio::test]
async fn tts_matches_ts() {
    parity("tts").await;
}

#[tokio::test]
async fn stt_matches_ts() {
    parity("stt").await;
}

#[test]
fn helpers() {
    assert_eq!(audio_content_type("opus"), Some("audio/opus"));
    assert_eq!(audio_content_type("MP3"), None);
    assert_eq!(audio_content_type("constructor"), None);
    assert_eq!(AUDIO_CONTENT_TYPES.len(), 6);

    assert_eq!(
        build_tts_request_body("tts-1", "hi", None, Some(""), None, None).to_string(),
        r#"{"model":"tts-1","input":"hi","voice":"alloy","response_format":"mp3","stream":false}"#
    );
    assert_eq!(
        build_tts_request_body("tts-1", "hi", Some("echo"), Some("flac"), Some(f64::NAN), Some(true)).to_string(),
        r#"{"model":"tts-1","input":"hi","voice":"echo","response_format":"flac","speed":null,"stream":true}"#
    );
    assert_eq!(build_tts_request_body("m", "i", None, None, Some(2.0), None)["speed"].to_string(), "2");

    // Expected values from bun: Math.ceil(s.length / 4).
    assert_eq!(tts_billed_tokens("a"), 1.0);
    assert_eq!(tts_billed_tokens("abcd"), 1.0);
    assert_eq!(tts_billed_tokens("abcde"), 2.0);
    assert_eq!(tts_billed_tokens("👋🏽👋🏽"), 2.0); // 8 UTF-16 units

    assert_eq!(form_text("a\nb\r\nc\rd\r"), "a\r\nb\r\nc\r\nd\r\n");
    assert_eq!(blob_type("Audio/MP3"), "audio/mp3");
    assert_eq!(blob_type("audio/é"), "");
}

#[tokio::test]
async fn upstream_error_text_is_redacted() {
    let mock = MockServer::start(vec![
        json!({"method": "POST", "path": "/v1/audio/speech", "status": 401, "text": "Incorrect API key provided: sk-test-key"}),
        json!({"method": "POST", "path": "/v1/audio/transcriptions", "status": 401, "text": "bad key sk-test-key"}),
    ])
    .await;
    let provider = ProviderKey { api_key: "sk-test-key".into(), base_url: mock.base.clone() };
    let (res, captured) = Response::detached();
    let options = TtsForwardOptions {
        model_id: "tts-1",
        input: "x",
        voice: None,
        response_format: None,
        speed: None,
        stream: None,
        user_api_key: "u",
        response: &res,
        upstream_timeout_ms: 5000,
    };
    assert!(!forward_tts_with_provider(&provider, &options).await.unwrap());
    let (status, _, body) = captured.collect().await;
    assert_eq!(status, 401);
    let body = String::from_utf8_lossy(&body);
    assert!(body.contains("[REDACTED]") && !body.contains("sk-test-key"), "{body}");

    let (res, captured) = Response::detached();
    let audio = normalize_input_audio("AAAA", "wav").unwrap();
    let options = SttForwardOptions {
        model_id: "whisper-1",
        audio: SttAudio { data: "AAAA", format: "wav" },
        language: None,
        prompt: None,
        temperature: None,
        response_format: None,
        user_api_key: "u",
        response: &res,
        upstream_timeout_ms: 5000,
    };
    assert!(!forward_stt_with_provider(&provider, &audio, &options).await.unwrap());
    let (_, _, body) = captured.collect().await;
    assert_eq!(&body[..], b"bad key [REDACTED]");
}

#[tokio::test]
async fn large_tts_audio_streams_and_client_disconnect_still_bills() {
    let chunk = "a".repeat(400 * 1024);
    let chunks: Vec<Value> = (0..8).map(|_| json!(chunk)).collect();
    let mock = MockServer::start(vec![json!({"method": "POST", "path": "/v1/audio/speech", "status": 200, "chunks": chunks, "chunkDelayMs": 1,
        "headers": {"content-type": "audio/mpeg"}})])
    .await;
    let provider = ProviderKey { api_key: "k".into(), base_url: mock.base.clone() };
    // Non-streamed request: the body is forwarded as it arrives, all bytes intact.
    let (res, captured) = Response::detached();
    let options = TtsForwardOptions {
        model_id: "tts-1",
        input: "long text",
        voice: None,
        response_format: None,
        speed: None,
        stream: Some(false),
        user_api_key: "u",
        response: &res,
        upstream_timeout_ms: 5000,
    };
    assert!(forward_tts_with_provider(&provider, &options).await.unwrap());
    let (_, headers, body) = captured.collect().await;
    assert_eq!(body.len(), 8 * 400 * 1024);
    assert!(headers.iter().any(|(k, v)| k == "Content-Type" && v == "audio/mpeg"));

    // Streamed request whose client is gone: stops early, still reports success (billed).
    let (res, captured) = Response::detached();
    drop(captured);
    let options = TtsForwardOptions { stream: Some(true), response: &res, ..options };
    assert!(forward_tts_with_provider(&provider, &options).await.unwrap());
}

#[tokio::test]
async fn upstream_failure_mid_stream_ends_the_response_and_fails() {
    // The mock advertises more bytes than it sends, so the body breaks after the start.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 8192];
        let _ = sock.read(&mut buf).await;
        let _ = sock
            .write_all(b"HTTP/1.1 200 OK\r\ncontent-type: audio/mpeg\r\ntransfer-encoding: chunked\r\n\r\n5\r\nhello\r\n")
            .await;
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        drop(sock);
    });
    let provider = ProviderKey { api_key: "k".into(), base_url: base };
    let (res, captured) = Response::detached();
    let options = TtsForwardOptions {
        model_id: "tts-1",
        input: "x",
        voice: None,
        response_format: None,
        speed: None,
        stream: Some(true),
        user_api_key: "u",
        response: &res,
        upstream_timeout_ms: 5000,
    };
    assert!(forward_tts_with_provider(&provider, &options).await.is_err());
    assert!(res.completed());
    let (_, _, body) = captured.collect().await;
    assert_eq!(&body[..], b"hello");
}
