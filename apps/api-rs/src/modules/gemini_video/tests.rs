//! Tests for the Gemini Veo port: pure helpers (expected values from bun running
//! `apps/api/modules/geminiVideo.ts`), the generate / poll / download paths against an
//! axum mock compared with the TS run under bun against the same scenarios
//! (`parity_fixture.json`, regenerate with `parity_gen.ts`), and the SSRF / streaming
//! fixes.

use super::test_mock::MockServer;
use super::*;
use crate::modules::error_classification::DetailedError;
use base64::Engine;
use serde_json::json;

const SCENARIOS: &str = include_str!("parity_scenarios.json");
const FIXTURE: &str = include_str!("parity_fixture.json");

pub(crate) fn scenarios_of(kind: &str) -> Vec<(Value, Value)> {
    let scenarios: Value = serde_json::from_str(SCENARIOS).unwrap();
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    let results = fixture["results"].as_array().unwrap();
    scenarios["scenarios"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["kind"] == kind)
        .map(|s| {
            let expected = results.iter().find(|r| r["name"] == s["name"]).unwrap_or_else(|| panic!("no fixture for {}", s["name"])).clone();
            (s.clone(), expected)
        })
        .collect()
}

pub(crate) fn subst(v: &Value, base: &str) -> Value {
    match v {
        Value::String(s) => Value::String(s.replace("{{BASE}}", base)),
        Value::Array(a) => Value::Array(a.iter().map(|x| subst(x, base)).collect()),
        Value::Object(m) => Value::Object(m.iter().map(|(k, x)| (k.clone(), subst(x, base))).collect()),
        other => other.clone(),
    }
}

pub(crate) fn unsubst(v: &Value, base: &str) -> Value {
    match v {
        Value::String(s) => Value::String(s.replace(base, "{{BASE}}")),
        Value::Array(a) => Value::Array(a.iter().map(|x| unsubst(x, base)).collect()),
        Value::Object(m) => Value::Object(m.iter().map(|(k, x)| (k.clone(), unsubst(x, base))).collect()),
        other => other.clone(),
    }
}

fn err_out(e: &anyhow::Error, base: &str) -> Value {
    let (message, status, provider) = match e.downcast_ref::<DetailedError>() {
        Some(d) => (
            d.message.clone(),
            d.fields.get("statusCode").cloned().unwrap_or(Value::Null),
            d.fields.get("providerId").cloned().unwrap_or(Value::Null),
        ),
        None => (e.to_string(), Value::Null, Value::Null),
    };
    json!({ "message": unsubst(&json!(message), base), "statusCode": status, "providerId": provider })
}

fn norm_ids(v: &Value) -> Value {
    static ID: Lazy<Regex> = Lazy::new(|| Regex::new(r"gvid_[0-9a-f]{32}").unwrap());
    serde_json::from_str(&ID.replace_all(&v.to_string(), "gvid_X")).unwrap()
}

/// Order-sensitive JSON comparison (key order is part of the output).
fn assert_json_eq(name: &str, what: &str, actual: &Value, expected: &Value) {
    assert_eq!(
        serde_json::to_string_pretty(actual).unwrap(),
        serde_json::to_string_pretty(expected).unwrap(),
        "{name}: {what} differs from the TS"
    );
}

fn generation_provider(args: &Value) -> VideoGenerationProviderSelection {
    let p = &args["provider"];
    VideoGenerationProviderSelection {
        provider_id: p["providerId"].as_str().unwrap().to_string(),
        api_key: p["apiKey"].as_str().unwrap().to_string(),
        base_url: p["baseUrl"].as_str().unwrap().to_string(),
        kind: match p["kind"].as_str() {
            Some("gemini") => ProviderKind::Gemini,
            Some("xai") => ProviderKind::Xai,
            _ => ProviderKind::Openai,
        },
    }
}

#[tokio::test]
async fn generate_matches_ts() {
    for (sc, expected) in scenarios_of("generate") {
        let name = sc["name"].as_str().unwrap();
        let mock = MockServer::start(sc["routes"].as_array().unwrap().clone()).await;
        let args = subst(&sc["args"], &mock.base);
        let provider = generation_provider(&args);
        let result = request_gemini_video_generation(GeminiVideoGenerationParams {
            provider: &provider,
            model_id: args["modelId"].as_str().unwrap(),
            prompt: args["prompt"].as_str().unwrap(),
            image_url: args["imageUrl"].as_str(),
            request_body: &args["requestBody"],
            upstream_timeout_ms: 5000,
        })
        .await;
        match result {
            Ok(r) => {
                let actual = norm_ids(&unsubst(
                    &json!({ "responseJson": r.response_json, "requestId": r.request_id, "provider": r.provider }),
                    &mock.base,
                ));
                assert_json_eq(name, "result", &actual, &expected["result"]);
            }
            Err(e) => assert_json_eq(name, "error", &err_out(&e, &mock.base), &expected["error"]),
        }
        assert_json_eq(name, "upstream requests", &unsubst(&json!(mock.captured()), &mock.base), &expected["captured"]);
    }
}

fn cache_provider(args: &Value) -> VideoRequestCacheProvider {
    serde_json::from_value(args["provider"].clone()).unwrap()
}

#[tokio::test]
async fn poll_matches_ts() {
    for (sc, expected) in scenarios_of("poll") {
        let name = sc["name"].as_str().unwrap();
        let mock = MockServer::start(sc["routes"].as_array().unwrap().clone()).await;
        let args = subst(&sc["args"], &mock.base);
        let provider = cache_provider(&args);
        let request_id = args["requestId"].as_str().unwrap();
        match get_gemini_video_operation(&provider, 5000).await {
            Ok(op) => {
                let mut actual = unsubst(
                    &json!({
                        "operation": op,
                        "payload": build_gemini_video_status_payload(request_id, &provider, &op),
                        "cacheUpdate": build_gemini_video_cache_update(&provider, &op),
                        "uri": extract_gemini_generated_video_uri(&op),
                    }),
                    &mock.base,
                );
                let mut expected_result = expected["result"].clone();
                // `{...provider, contentUri}` puts a new key last; the struct keeps field
                // order. Same entry, so the cache update is compared without key order.
                let update = actual["cacheUpdate"].take();
                assert_eq!(update, expected_result["cacheUpdate"].take(), "{name}: cacheUpdate differs from the TS");
                assert_json_eq(name, "result", &actual, &expected_result);
            }
            Err(e) => assert_json_eq(name, "error", &err_out(&e, &mock.base), &expected["error"]),
        }
        assert_json_eq(name, "upstream requests", &unsubst(&json!(mock.captured()), &mock.base), &expected["captured"]);
    }
}

#[tokio::test]
async fn download_matches_ts() {
    for (sc, expected) in scenarios_of("download") {
        let name = sc["name"].as_str().unwrap();
        let mock = MockServer::start(sc["routes"].as_array().unwrap().clone()).await;
        let args = subst(&sc["args"], &mock.base);
        let provider = cache_provider(&args);
        match download_gemini_video_content(&provider, 5000).await {
            Ok(content) => {
                let (content_uri, mime_type, has_operation) =
                    (content.content_uri.clone(), content.mime_type.clone(), content.operation.is_some());
                let (res, captured) = Response::detached();
                let outcome = pipe_gemini_video_content_to_response(content, &res, 5000).await.unwrap();
                assert_eq!(outcome, ForwardOutcome::Complete, "{name}");
                let (status, headers, body) = captured.collect().await;
                assert_eq!(status, 200, "{name}");
                let h = |k: &str| headers.iter().find(|(n, _)| n.eq_ignore_ascii_case(k)).map(|(_, v)| v.clone());
                let actual = unsubst(
                    &json!({
                        "contentUri": content_uri, "mimeType": mime_type, "hasOperation": has_operation,
                        "contentType": h("content-type"), "cacheControl": h("cache-control"),
                        "bodyBase64": base64::engine::general_purpose::STANDARD.encode(&body),
                    }),
                    &mock.base,
                );
                assert_json_eq(name, "result", &actual, &expected["result"]);
            }
            Err(e) => assert_json_eq(name, "error", &err_out(&e, &mock.base), &expected["error"]),
        }
        assert_json_eq(name, "upstream requests", &unsubst(&json!(mock.captured()), &mock.base), &expected["captured"]);
    }
}

// ---------------------------------------------------------------------------
// Pure helpers (expected values from bun)
// ---------------------------------------------------------------------------

#[test]
fn base_url_and_operation_name_normalization() {
    assert_eq!(normalize_base_url(None), "https://generativelanguage.googleapis.com/v1beta");
    assert_eq!(normalize_base_url(Some("  ")), "https://generativelanguage.googleapis.com/v1beta");
    assert_eq!(normalize_base_url(Some(" https://x.test/v1beta/// ")), "https://x.test/v1beta");
    assert_eq!(normalize_base_url(Some("///")), "https://generativelanguage.googleapis.com/v1beta");
    assert_eq!(normalize_operation_name(Some(&json!(" //models/a/operations/b "))), "models/a/operations/b");
    assert_eq!(normalize_operation_name(Some(&json!(5))), "");
    assert_eq!(normalize_operation_name(None), "");
    assert_eq!(build_gemini_video_model_url("https://x.test/v1beta/", "models/veo 3"), "https://x.test/v1beta/models/veo%203:predictLongRunning");
    assert_eq!(build_gemini_video_model_url("", "models/models/x"), "https://generativelanguage.googleapis.com/v1beta/models/models%2Fx:predictLongRunning");
    assert_eq!(build_gemini_video_operation_url("https://x.test/v1beta", " /models/a/operations/b"), "https://x.test/v1beta/models/a/operations/b");
}

#[test]
fn aspect_ratio_and_resolution() {
    assert_eq!(normalize_aspect_ratio(&json!({"aspectRatio": " 9:16 "})), Some("9:16"));
    assert_eq!(normalize_aspect_ratio(&json!({"aspect_ratio": "4:3", "size": "1920X1080"})), Some("16:9"));
    assert_eq!(normalize_aspect_ratio(&json!({"size": "2160x3840"})), Some("9:16"));
    assert_eq!(normalize_aspect_ratio(&json!({"size": "1024x1024"})), None);
    assert_eq!(normalize_aspect_ratio(&json!("x")), None);
    assert_eq!(normalize_resolution(&json!({"resolution": "4K"})), Some("4k"));
    assert_eq!(normalize_resolution(&json!({"resolution": "480p", "size": "720x1280"})), Some("720p"));
    assert_eq!(normalize_resolution(&json!({"size": "1080x1920"})), Some("1080p"));
    assert_eq!(normalize_resolution(&json!({})), None);
}

#[test]
fn image_and_video_sources() {
    assert_eq!(build_gemini_image_source(&json!("data:image/png;base64,AAA")), Some(json!({"bytesBase64Encoded": "AAA", "mimeType": "image/png"})));
    assert_eq!(build_gemini_image_source(&json!(" gs://b/i.png ")), Some(json!({"uri": "gs://b/i.png"})));
    assert_eq!(build_gemini_image_source(&json!("   ")), None);
    assert_eq!(build_gemini_image_source(&json!(0)), None);
    assert_eq!(build_gemini_image_source(&json!([1])), None);
    assert_eq!(build_gemini_image_source(&json!({"inlineData": {"data": "/9j/x"}})), Some(json!({"bytesBase64Encoded": "/9j/x", "mimeType": "image/jpeg"})));
    assert_eq!(
        build_gemini_image_source(&json!({"data": "zzz", "media_type": "image/heic"})),
        Some(json!({"bytesBase64Encoded": "zzz", "mimeType": "image/heic"}))
    );
    assert_eq!(build_gemini_image_source(&json!({"base64": "data:image/gif;base64,R0"})), Some(json!({"bytesBase64Encoded": "R0", "mimeType": "image/gif"})));
    assert_eq!(
        build_gemini_image_source(&json!({"fileData": {"fileUri": "gs://f", "mimeType": "image/webp"}})),
        Some(json!({"uri": "gs://f", "mimeType": "image/webp"}))
    );
    assert_eq!(build_gemini_image_source(&json!({"imageUrl": "https://a/b", "mime_type": " "})), Some(json!({"uri": "https://a/b", "mimeType": "image/png"})));
    assert_eq!(build_gemini_image_source(&json!({"foo": 1})), None);
    // A data URL with a line break in the payload is not a data URL (JS `.` excludes \n).
    assert_eq!(build_gemini_image_source(&json!("data:image/png;base64,AA\nBB")), Some(json!({"uri": "data:image/png;base64,AA\nBB"})));

    assert_eq!(build_gemini_video_source(&json!("data:video/mp4;base64,AAAA")), Some(json!({"inlineData": {"mimeType": "video/mp4", "data": "AAAA"}})));
    assert_eq!(build_gemini_video_source(&json!({"inlineData": {"data": " AA ", "mimeType": "video/webm"}})), Some(json!({"inlineData": {"mimeType": "video/webm", "data": "AA"}})));
    assert_eq!(build_gemini_video_source(&json!({"data": "BB"})), Some(json!({"inlineData": {"mimeType": "video/mp4", "data": "BB"}})));
    assert_eq!(build_gemini_video_source(&json!({"videoUrl": "gs://v"})), Some(json!({"uri": "gs://v", "mimeType": "video/mp4"})));
    // `bytesBase64Encoded` is an image-only alias.
    assert_eq!(build_gemini_video_source(&json!({"bytesBase64Encoded": "BB"})), None);
}

#[test]
fn reference_images_and_parameters() {
    let refs = build_gemini_reference_images(&json!([null, "gs://a", {"image": "gs://b", "referenceType": "style"}, "gs://c", "gs://d"])).unwrap();
    assert_eq!(refs, vec![json!({"image": {"uri": "gs://a"}, "referenceType": "asset"}), json!({"image": {"uri": "gs://b"}, "referenceType": "style"})]);
    assert_eq!(build_gemini_reference_images(&json!([1, 2])), None);
    assert_eq!(build_gemini_reference_images(&json!({"a": 1})), None);

    let p = build_gemini_video_parameters("veo-3.0-generate-001", &json!({"duration": 6.9, "number_of_videos": "1", "seed": -3.5, "enhancePrompt": "yes"})).unwrap();
    assert_eq!(Value::Object(p), json!({"durationSeconds": 6, "numberOfVideos": 1, "seed": -4}));
    let err = build_gemini_video_parameters("veo-3.0-generate-001", &json!({"sampleCount": 3})).unwrap_err();
    let d = err.downcast_ref::<DetailedError>().unwrap();
    assert_eq!(d.fields["statusCode"], json!(400));
    // Unknown model, no duration: no durationSeconds at all.
    let p = build_gemini_video_parameters("some-unknown-model", &json!({})).unwrap();
    assert_eq!(p.get("durationSeconds").cloned(), resolve_video_default_duration_seconds("some-unknown-model").map(num));
}

#[test]
fn operation_inspection() {
    assert_eq!(infer_gemini_video_status(&json!({"done": true})), "completed");
    assert_eq!(infer_gemini_video_status(&json!({"done": true, "error": {}})), "failed");
    assert_eq!(infer_gemini_video_status(&json!({"done": "true"})), "processing");
    assert_eq!(infer_gemini_video_status(&json!({"metadata": {"state": "PENDING"}})), "queued");
    assert_eq!(infer_gemini_video_status(&json!(null)), "processing");
    assert_eq!(normalize_gemini_operation_error(Some(&json!("x"))), None);
    assert_eq!(
        normalize_gemini_operation_error(Some(&json!({"code": true, "status": 5}))),
        Some(json!({"message": "Gemini video operation failed.", "code": null, "status": null}))
    );
    let op = json!({"response": {"generatedVideos": [], "generateVideoResponse": {"generatedSamples": [{"video": {"uri": " "}}, {"url": "u2", "mime_type": "video/mp4"}]}}});
    assert_eq!(extract_gemini_generated_video_uri(&op).as_deref(), Some("u2"));
    assert_eq!(extract_gemini_generated_video_mime_type(&op).as_deref(), Some("video/mp4"));
    assert_eq!(extract_gemini_generated_video_uri(&json!({"response": {"generatedVideos": "x"}})), None);

    let provider = VideoRequestCacheProvider { model_id: Some(String::new()), ..Default::default() };
    let payload = build_status_response_at("gvid_a/b", &json!({"name": 3, "done": 1}), &provider, 1_700_000_000_999);
    assert_eq!(
        payload,
        json!({"id": "gvid_a/b", "request_id": "gvid_a/b", "object": "video", "created": 1_700_000_000, "created_at": "2023-11-14T22:13:20.999Z",
               "model": null, "status": "processing", "provider": "gemini", "content_url": null,
               "operation": {"name": "", "done": true, "metadata": null}, "error": null})
    );
    let payload = build_status_response_at("gvid_a/b", &json!({"metadata": {"createTime": "nonsense"}, "response": {"generatedVideos": [{"uri": "u"}]}}), &provider, 5_500);
    assert_eq!(payload["created"], json!(5));
    assert_eq!(payload["created_at"], json!("nonsense"));
    assert_eq!(payload["content_url"], json!("/v1/videos/gvid_a%2Fb/content"));

    assert!(is_gemini_video_request_id("  GVID_abc"));
    assert!(!is_gemini_video_request_id("video_123"));
}

#[test]
fn cache_ttl_and_cache_update() {
    assert!(*GEMINI_VIDEO_CACHE_TTL_MS >= 3_600_000);
    let provider = VideoRequestCacheProvider { content_uri: Some("u1".into()), ttl_ms: Some(5), ..Default::default() };
    assert_eq!(build_gemini_video_cache_update(&provider, &json!({"response": {"generatedVideos": [{"uri": "u1"}]}})), None);
    let updated = build_gemini_video_cache_update(&provider, &json!({"response": {"generatedVideos": [{"uri": "u2"}]}})).unwrap();
    assert_eq!(updated.content_uri.as_deref(), Some("u2"));
    assert_eq!(updated.ttl_ms, Some(5));
}

#[test]
fn cache_entries_deserialize_leniently_and_debug_redacts() {
    let entry: VideoRequestCacheProvider = serde_json::from_value(json!({
        "apiKey": "secret-key", "baseUrl": "b", "kind": "weird", "ttlMs": 3600000.7, "expiresAt": 1,
        "retryState": {"modelId": "m", "prompt": "p", "imageUrl": null, "attemptCount": "2", "maxAttempts": 3.0,
                       "attemptedProviders": [{"apiKey": "k2", "baseUrl": "b2"}]}
    }))
    .unwrap();
    assert_eq!(entry.kind, None);
    assert_eq!(entry.ttl_ms, Some(3_600_000));
    let rs = entry.retry_state.as_ref().unwrap();
    assert_eq!((rs.attempt_count, rs.max_attempts, rs.image_url.clone()), (Some(2), Some(3), Some(None)));
    let dbg = format!("{entry:?}");
    assert!(!dbg.contains("secret-key") && !dbg.contains("k2"), "{dbg}");
    // Round trip keeps `imageUrl: null`.
    assert_eq!(serde_json::to_value(rs).unwrap()["imageUrl"], Value::Null);
    let minimal: VideoRequestCacheProvider = serde_json::from_value(json!({})).unwrap();
    assert_eq!(minimal, VideoRequestCacheProvider::default());
}

#[test]
fn operation_name_and_host_guards() {
    assert!(is_safe_operation_name("models/veo-3.0-generate-001/operations/abc_123"));
    for bad in ["", "models/../x", "a//b", "a?b", "a#b", "a%2e", "http://evil/x", "a\\b", "x/./y", "a@b"] {
        assert!(!is_safe_operation_name(bad), "{bad}");
    }
    let base = Url::parse("https://generativelanguage.googleapis.com/v1beta").unwrap();
    let ok = |u: &str| is_allowed_upstream_url(&Url::parse(u).unwrap(), &base);
    assert!(ok("https://generativelanguage.googleapis.com/v1beta/files/x:download"));
    assert!(ok("https://video-downloads.googleusercontent.com/abc"));
    assert!(ok("https://storage.googleapis.com/bucket/obj"));
    assert!(!ok("http://storage.googleapis.com/bucket/obj"));
    assert!(!ok("https://evil.example/googleapis.com"));
    assert!(!ok("https://googleapis.com.evil.example/x"));
    assert!(!ok("https://user:pw@generativelanguage.googleapis.com/x"));
    assert!(!ok("https://169.254.169.254/latest"));
    let key = |u: &str| sends_api_key(&Url::parse(u).unwrap(), &base);
    assert!(key("https://generativelanguage.googleapis.com/v1beta/files/x"));
    assert!(!key("https://video-downloads.googleusercontent.com/abc"));
    assert!(!key("https://storage.googleapis.com/bucket/obj"));
    // A custom (e.g. local proxy) base URL is its own allowed origin.
    let local = Url::parse("http://127.0.0.1:8080/v1beta").unwrap();
    assert!(is_allowed_upstream_url(&Url::parse("http://127.0.0.1:8080/files/x").unwrap(), &local));
    assert!(!is_allowed_upstream_url(&Url::parse("http://127.0.0.1:9999/files/x").unwrap(), &local));
}

// ---------------------------------------------------------------------------
// SSRF / redirect / body-size fixes against the mock
// ---------------------------------------------------------------------------

fn provider_for(base: &str) -> VideoRequestCacheProvider {
    VideoRequestCacheProvider {
        api_key: "AIza-secret".into(),
        base_url: format!("{base}/v1beta"),
        kind: Some(ProviderKind::Gemini),
        operation_name: Some("models/veo/operations/op1".into()),
        model_id: Some("veo-3.0-generate-001".into()),
        ttl_ms: Some(3_600_000),
        ..Default::default()
    }
}

fn status_of(e: &anyhow::Error) -> Option<u64> {
    e.downcast_ref::<DetailedError>().and_then(|d| d.fields.get("statusCode")).and_then(Value::as_u64)
}

#[tokio::test]
async fn content_uri_on_foreign_host_is_refused_without_a_request() {
    let mock = MockServer::start(vec![json!({"method": "GET", "path": "/v1beta/models/veo/operations/op1", "status": 200,
        "json": {"name": "x", "done": true, "response": {"generatedVideos": [{"uri": "http://169.254.169.254/latest/meta-data"}]}}})])
    .await;
    let err = download_gemini_video_content(&provider_for(&mock.base), 5000).await.unwrap_err();
    assert_eq!(status_of(&err), Some(502));
    assert_eq!(mock.captured().len(), 1, "only the operation poll may reach the network");
}

#[tokio::test]
async fn redirect_to_foreign_host_is_refused_and_key_stays_home() {
    let mock = MockServer::start(vec![
        json!({"method": "GET", "path": "/v1beta/files/f1", "status": 302, "text": "", "headers": {"location": "http://10.0.0.1/steal"}}),
        json!({"method": "GET", "path": "/v1beta/files/f2", "status": 307, "text": "", "headers": {"location": "https://evil.example/x"}}),
    ])
    .await;
    let mut p = provider_for(&mock.base);
    p.content_uri = Some(format!("{}/v1beta/files/f1", mock.base));
    assert_eq!(status_of(&download_gemini_video_content(&p, 5000).await.unwrap_err()), Some(502));
    p.content_uri = Some("files/f2".into());
    assert_eq!(status_of(&download_gemini_video_content(&p, 5000).await.unwrap_err()), Some(502));
    assert_eq!(mock.captured().len(), 2);
}

#[tokio::test]
async fn redirect_loops_stop() {
    let mock = MockServer::start(vec![json!({"method": "GET", "path": "/v1beta/files/loop", "status": 302, "text": "", "headers": {"location": "{{BASE}}/v1beta/files/loop"}})]).await;
    let mut p = provider_for(&mock.base);
    p.content_uri = Some("files/loop".into());
    let err = download_gemini_video_content(&p, 5000).await.unwrap_err();
    assert_eq!(status_of(&err), Some(502));
    assert_eq!(mock.captured().len(), MAX_REDIRECTS + 1);
}

#[tokio::test]
async fn unsafe_operation_names_are_rejected() {
    let mock = MockServer::start(vec![json!({"method": "POST", "path": "/v1beta/models/veo-3.0-generate-001:predictLongRunning", "status": 200,
        "json": {"name": "../../admin?x=1"}})])
    .await;
    let provider = VideoGenerationProviderSelection {
        provider_id: "g".into(),
        api_key: "k".into(),
        base_url: format!("{}/v1beta", mock.base),
        kind: ProviderKind::Gemini,
    };
    let err = request_gemini_video_generation(GeminiVideoGenerationParams {
        provider: &provider,
        model_id: "veo-3.0-generate-001",
        prompt: "p",
        image_url: None,
        request_body: &json!({}),
        upstream_timeout_ms: 5000,
    })
    .await
    .unwrap_err();
    assert_eq!(status_of(&err), Some(502));
    // A tampered cache entry cannot steer the poll either.
    let mut p = provider_for(&mock.base);
    p.operation_name = Some("../../../etc".into());
    assert_eq!(status_of(&get_gemini_video_operation(&p, 5000).await.unwrap_err()), Some(404));
    assert_eq!(mock.captured().len(), 1);
}

#[tokio::test]
async fn upstream_errors_redact_the_key_and_are_capped() {
    let long = format!("bad key AIza-secret {}", "x".repeat(200_000));
    let mock = MockServer::start(vec![json!({"method": "GET", "path": "/v1beta/models/veo/operations/op1", "status": 400, "text": long})]).await;
    let err = get_gemini_video_operation(&provider_for(&mock.base), 5000).await.unwrap_err();
    let msg = err.to_string();
    assert!(!msg.contains("AIza-secret"), "key leaked");
    assert!(msg.contains("[REDACTED]") && msg.ends_with("...[truncated]") && msg.len() < 70_000);
}

#[tokio::test]
async fn stalled_body_times_out() {
    let mock = MockServer::start(vec![json!({"method": "GET", "path": "/v1beta/models/veo/operations/op1", "status": 200,
        "chunks": ["{\"name\":"], "stallMs": 3000})])
    .await;
    let started = std::time::Instant::now();
    let err = get_gemini_video_operation(&provider_for(&mock.base), 300).await.unwrap_err();
    assert_eq!(status_of(&err), Some(502));
    assert!(started.elapsed() < Duration::from_millis(2500));
}

// ---------------------------------------------------------------------------
// Media forwarding
// ---------------------------------------------------------------------------

async fn forward_from(route: Value) -> (ForwardOutcome, u16, Vec<(String, String)>, Bytes, bool) {
    let mock = MockServer::start(vec![route]).await;
    let upstream = http_client_no_redirect().get(format!("{}/media", mock.base)).send().await.unwrap();
    let (res, captured) = Response::detached();
    let outcome = forward_media_body(upstream, &res, 5000).await.unwrap();
    let streamed = res.started();
    let (status, headers, body) = captured.collect().await;
    (outcome, status, headers, body, streamed)
}

fn header_of<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
}

#[tokio::test]
async fn large_known_length_media_is_streamed_with_its_length() {
    let big = vec![7u8; 3 * 1024 * 1024 + 17];
    let b64 = base64::engine::general_purpose::STANDARD.encode(&big);
    let (outcome, status, headers, body, _) =
        forward_from(json!({"method": "GET", "path": "/media", "status": 200, "base64": b64, "headers": {"content-type": "video/mp4"}})).await;
    assert_eq!((outcome, status), (ForwardOutcome::Complete, 200));
    assert_eq!(header_of(&headers, "content-length"), Some(big.len().to_string().as_str()));
    assert_eq!(body.len(), big.len());
    assert!(body.iter().all(|b| *b == 7));
}

#[tokio::test]
async fn unknown_length_media_small_is_buffered_large_is_streamed() {
    let (_, _, headers, body, _) = forward_from(json!({"method": "GET", "path": "/media", "status": 200, "chunks": ["ab", "cd"]})).await;
    assert_eq!(&body[..], b"abcd");
    assert_eq!(header_of(&headers, "content-length"), None);
    let chunk = "z".repeat(600 * 1024);
    let (outcome, _, headers, body, _) =
        forward_from(json!({"method": "GET", "path": "/media", "status": 200, "chunks": [chunk, chunk, chunk], "chunkDelayMs": 1})).await;
    assert_eq!(outcome, ForwardOutcome::Complete);
    assert_eq!(body.len(), 3 * 600 * 1024);
    assert_eq!(header_of(&headers, "content-length"), None);
}

#[tokio::test]
async fn gzip_media_is_decoded_and_sent_with_the_decoded_length() {
    // gzip of 50 000 × b'v' (python: gzip.compress(b'v' * 50000, mtime=0)).
    let b64 = "H4sIAAAAAAAC/+3BAQ0AAADCoNbPbw8HFAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAE8GYiClVFDDAAA=";
    let gz = base64::engine::general_purpose::STANDARD.decode(b64).unwrap();
    let mock = MockServer::start(vec![json!({"method": "GET", "path": "/media", "status": 200, "base64": b64,
        "headers": {"content-type": "video/mp4", "content-encoding": "gzip"}})])
    .await;
    let upstream = http_client_no_redirect().get(format!("{}/media", mock.base)).send().await.unwrap();
    let content = GeminiVideoContent { upstream_res: upstream, operation: None, content_uri: String::new(), mime_type: None };
    let (res, captured) = Response::detached();
    pipe_gemini_video_content_to_response(content, &res, 5000).await.unwrap();
    let (_, headers, body) = captured.collect().await;
    assert_eq!(body.len(), 50_000);
    assert_eq!(header_of(&headers, "content-encoding"), None);
    assert_ne!(header_of(&headers, "content-length"), Some(gz.len().to_string().as_str()));
}

#[tokio::test]
async fn client_disconnect_stops_the_forward() {
    let chunk = "q".repeat(512 * 1024);
    let chunks: Vec<Value> = (0..40).map(|_| json!(chunk)).collect();
    let mock = MockServer::start(vec![json!({"method": "GET", "path": "/media", "status": 200, "chunks": chunks, "chunkDelayMs": 1})]).await;
    let upstream = http_client_no_redirect().get(format!("{}/media", mock.base)).send().await.unwrap();
    let (res, captured) = Response::detached();
    drop(captured); // the client is gone
    let outcome = forward_media_body(upstream, &res, 5000).await.unwrap();
    assert_eq!(outcome, ForwardOutcome::ClientClosed);
}
