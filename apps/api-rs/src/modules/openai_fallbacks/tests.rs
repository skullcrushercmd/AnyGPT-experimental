use super::*;

#[test]
fn started_content_matches_ts() {
    assert_eq!(build_video_generation_started_content("  "), "Video generation started.");
    assert_eq!(
        build_video_generation_started_content(" video_1 "),
        "Video generation started. Request ID: video_1. Check /v1/videos/video_1 for status and /v1/videos/video_1/content when it is complete.\n<!-- sora2video:video_1 -->"
    );
}

#[test]
fn data_url_parsing_matches_js_regex() {
    assert_eq!(parse_data_url("data:image/png;base64,QUJD"), Some(("image/png".into(), "QUJD".into())));
    assert_eq!(parse_data_url("data:image/png;charset=x;base64,QUJD"), None);
    assert_eq!(parse_data_url("data:;base64,QUJD"), None);
    assert_eq!(parse_data_url("data:image/png;base64,"), None);
    assert_eq!(parse_data_url("data:image/png;base64,QU\nJD"), None);
    assert_eq!(parse_data_url("data:im\nage;base64,QUJD"), Some(("im\nage".into(), "QUJD".into())));
}

#[test]
fn image_reference_extraction() {
    assert_eq!(extract_image_reference_from_generation_response(&json!({"data": [{"url": "https://x/y.png"}]})), Some("https://x/y.png".into()));
    assert_eq!(
        extract_image_reference_from_generation_response(&json!({"data": [{"url": " ", "b64_json": "QUJD", "mime_type": " image/webp "}]})),
        Some("data:image/webp;base64,QUJD".into())
    );
    assert_eq!(extract_image_reference_from_generation_response(&json!({"data": []})), None);
}

#[test]
fn image_edit_sse_takes_last_image() {
    let raw = "event: x\r\ndata: {\"type\":\"image_edit.partial_image\",\"b64_json\":\"AAA\"}\r\n\r\ndata: {\"type\":\"image_edit.completed\",\"b64_json\":\"BBB\",\"usage\":{\"total_tokens\":3}}\n\ndata: [DONE]\n";
    let v = parse_image_edit_sse_response(raw).unwrap();
    assert_eq!(v["data"][0]["b64_json"], "BBB");
    assert_eq!(v["data"][0]["mime_type"], "image/png");
    assert_eq!(v["usage"]["total_tokens"], 3);
    assert!(parse_image_edit_sse_response("data: {\"type\":\"x\"}\n").is_none());
}

#[test]
fn video_seconds_and_size_resolution() {
    assert_eq!(resolve_video_seconds(&json!({"seconds": " 8 "}), None), Some("8".into()));
    assert_eq!(resolve_video_seconds(&json!({"seconds": 4.9}), None), Some("4".into()));
    assert_eq!(resolve_video_seconds(&json!({"durationSeconds": "6.5"}), None), Some("6".into()));
    assert_eq!(resolve_video_seconds(&json!({"seconds": -1}), Some(12.0)), Some("12".into()));
    assert_eq!(resolve_video_seconds(&json!({}), None), None);
    assert_eq!(resolve_video_size(&json!({"aspectRatio": "9:16"}), None), Some("720x1280".into()));
    assert_eq!(resolve_video_size(&json!({"resolution": "1080p", "size": " "}), None), Some("1080p".into()));
    assert_eq!(resolve_video_size(&json!({}), Some(" 1280x720 ")), Some("1280x720".into()));
}

#[test]
fn sora_remix_id_resolution() {
    let body = json!({"messages": [
        {"role": "assistant", "content": "Video generation started.\n<!-- sora2video:video_old -->"},
        {"role": "user", "content": "<!-- sora2video:video_user -->"},
        {"role": "assistant", "content": [{"type": "text", "text": "<!--sora2video:VIDEO_new-->"}]},
        {"role": "user", "content": "make it blue"}
    ]});
    assert_eq!(resolve_sora_remix_id(&body), Some("VIDEO_new".into()));
    assert_eq!(resolve_sora_remix_id(&json!({"remix_id": " r1 ", "messages": []})), Some("r1".into()));
    assert_eq!(resolve_sora_remix_id(&json!({"input": "<!-- sora2video:abc -->"})), Some("abc".into()));
    assert_eq!(resolve_sora_remix_id(&json!({"messages": [{"role": "user", "content": "<!-- sora2video:abc -->"}]})), None);
}

#[test]
fn openai_video_input_reference() {
    let r = build_openai_video_input_reference(&json!({"input_reference": {"fileId": " file-1 "}}), None).unwrap();
    assert_eq!(r, Some(VideoReference::Json(json!({"file_id": "file-1"}))));
    let r = build_openai_video_input_reference(&json!({"inputReference": {"image_url": {"url": "https://x/a.png"}}}), None).unwrap();
    assert_eq!(r, Some(VideoReference::Json(json!({"image_url": "https://x/a.png"}))));
    let r = build_openai_video_input_reference(&json!({}), Some("data:image/jpeg;base64,/9j/4AAQ")).unwrap();
    match r {
        Some(VideoReference::Multipart(m)) => {
            assert_eq!(m.mime_type, "image/jpeg");
            assert_eq!(m.filename, "input_reference.jpg");
        }
        other => panic!("{other:?}"),
    }
    let r = build_openai_video_input_reference(&json!({"input_reference": {"b64_json": "iVBORw0KGgo="}}), None).unwrap();
    match r {
        Some(VideoReference::Multipart(m)) => assert_eq!(m.mime_type, "image/png"),
        other => panic!("{other:?}"),
    }
    let e = build_openai_video_input_reference(&json!({"input_reference": 5}), None).unwrap_err();
    assert_eq!(upstream::error_status_number(&e), 400.0);
    let e = build_openai_video_input_reference(&json!({"input_reference": {}}), None).unwrap_err();
    assert!(e.to_string().contains("must include file_id"));
    assert_eq!(build_openai_video_input_reference(&json!({"input_reference": null}), None).unwrap_err().to_string().contains("must be a string"), true);
}

#[test]
fn retry_state_body_clone() {
    let s = build_stored_video_retry_state("m", "p", Some(""), &json!({"a": 1, "stream": true}), VideoRetryProvider { api_key: "k".into(), base_url: "b".into() }).unwrap();
    assert_eq!(s.request_body, Some(json!({"a": 1})));
    assert_eq!(s.image_url, None);
    assert_eq!(s.attempt_count, Some(1));
    let big = json!({"x": "y".repeat(70 * 1024)});
    assert!(build_stored_video_retry_state("m", "p", None, &big, VideoRetryProvider::default()).is_none());
}

#[test]
fn multipart_writer_skips_empty_fields() {
    let mut w = MultipartWriter::new("T");
    w.field("model", Some("m"));
    w.field("size", None);
    w.field("seconds", Some(""));
    let (ct, body) = w.finish();
    let boundary = ct.strip_prefix("multipart/form-data; boundary=").unwrap();
    let text = String::from_utf8(body.to_vec()).unwrap();
    assert_eq!(text, format!("--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nm\r\n--{boundary}--\r\n"));
    assert!(boundary.len() > 40);
}

#[test]
fn billing_helpers() {
    assert_eq!(resolve_requested_image_count(&json!({"n": "2.2"})), 3.0);
    assert_eq!(resolve_requested_image_count(&json!({"n": 0})), 1.0);
    assert_eq!(produced_video_seconds(&json!({"seconds": "8"})), Some(8.0));
    assert_eq!(produced_video_seconds(&json!({"seconds": 0})), None);
    assert_eq!(resolve_video_billing_quantity(&json!({"duration": "5"}), None), 5.0);
}

#[test]
fn multipart_part_headers_cannot_be_injected_from_a_data_url() {
    let (_, body) =
        build_multipart_image_edit_request("gpt-image-1", "hat", "data:image/png\r\nX-Injected: 1\r\n\r\nraw;base64,QUJD", &json!({})).unwrap();
    let text = String::from_utf8_lossy(&body);
    assert!(!text.contains("\r\nX-Injected"), "{text}");
    assert!(text.contains("Content-Type: image/pngX-Injected: 1raw\r\n\r\nABC"), "{text}");
}
