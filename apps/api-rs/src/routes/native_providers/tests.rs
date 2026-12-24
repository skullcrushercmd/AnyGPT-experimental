use super::family::*;
use super::responses::*;
use super::selection::*;
use super::upstream::*;
use super::*;
use indexmap::IndexMap;

#[test]
fn family_aliases_and_auto_selector() {
    assert_eq!(canonicalize_native_family(" Claude "), Some(NativeFamily::Anthropic));
    assert_eq!(canonicalize_native_family("google"), Some(NativeFamily::Gemini));
    assert_eq!(canonicalize_native_family("x-ai"), Some(NativeFamily::Xai));
    assert_eq!(canonicalize_native_family("auto"), None);
    assert!(is_auto_native_family_selector("AUTO"));
    assert!(is_auto_native_family_selector("mutual"));
    assert_eq!(normalize_auto_routed_native_family(Some(NativeFamily::Deepseek)), Some(NativeFamily::Openai));
    assert_eq!(normalize_auto_routed_native_family(Some(NativeFamily::Gemini)), Some(NativeFamily::Gemini));
}

#[test]
fn model_heuristics() {
    let f = infer_native_family_from_model_heuristics;
    assert_eq!(f("gpt-4o"), Some(NativeFamily::Openai));
    assert_eq!(f("gpt"), Some(NativeFamily::Openai));
    assert_eq!(f("gptx"), None);
    assert_eq!(f("o3-mini"), Some(NativeFamily::Openai));
    assert_eq!(f("o1"), Some(NativeFamily::Openai));
    assert_eq!(f("o0"), None);
    assert_eq!(f("whisper-1"), Some(NativeFamily::Openai));
    assert_eq!(f("anthropic/claude-3"), Some(NativeFamily::Anthropic));
    assert_eq!(f("claude-sonnet-4.5"), Some(NativeFamily::Anthropic));
    assert_eq!(f("models/gemini-2.5-pro"), Some(NativeFamily::Gemini));
    assert_eq!(f("nano-banana"), Some(NativeFamily::Gemini));
    assert_eq!(f("openrouter/auto"), Some(NativeFamily::Openrouter));
    assert_eq!(f("deepseek-chat"), Some(NativeFamily::Deepseek));
    assert_eq!(f("x-ai/grok-4"), Some(NativeFamily::Xai));
    assert_eq!(f("llama-3"), None);
    assert_eq!(f("  "), None);
}

#[test]
fn subpath_heuristics() {
    let f = infer_native_family_from_subpath_heuristics;
    assert_eq!(f("/v1/responses"), Some(NativeFamily::Openai));
    assert_eq!(f("/responses/resp_1"), Some(NativeFamily::Openai));
    assert_eq!(f("/v1/chat/completions"), Some(NativeFamily::Openai));
    assert_eq!(f("/v1/responsesx"), None);
    assert_eq!(f("/v1/models"), Some(NativeFamily::Openai));
    assert_eq!(f("/v1/messages"), Some(NativeFamily::Anthropic));
    assert_eq!(f("/messages/batches"), Some(NativeFamily::Anthropic));
    assert_eq!(f("/v1beta/models/gemini-2.5-pro:generateContent"), Some(NativeFamily::Gemini));
    assert_eq!(f("/upload/v1beta/files"), Some(NativeFamily::Gemini));
    assert_eq!(f("/models"), Some(NativeFamily::Gemini));
    assert_eq!(f("/v2/whatever"), None);
    assert!(contains_path_segment("/v1/RESPONSES/abc", "/responses"));
    assert!(!is_openai_responses_subpath("/v1/responsesx"));
    assert!(is_openai_chat_completions_subpath("/x/chat/completions"));
}

#[test]
fn routing_model_id_sources() {
    let body = json!({"model": "  gpt-4o "});
    assert_eq!(extract_routing_model_id(Some(&body), "/v1/x", None, None).as_deref(), Some("gpt-4o"));
    assert_eq!(
        extract_routing_model_id(None, "/v1beta/models/gemini-2.5-flash:streamGenerateContent", None, None).as_deref(),
        Some("gemini-2.5-flash")
    );
    assert_eq!(extract_routing_model_id(None, "/v1/MODELS/a%2Fb", None, None).as_deref(), Some("a/b"));
    assert_eq!(extract_routing_model_id(None, "/v1/models/a%zz", None, None).as_deref(), Some("a%zz"));
    assert_eq!(extract_routing_model_id(None, "/v1/models//x/models/y", None, None).as_deref(), Some("y"));
    assert_eq!(extract_routing_model_id(None, "/v1/models", None, None), None);

    let multipart: &[u8] = b"--XyZ\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nRIFF....\r\n--XyZ\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n--XyZ--\r\n";
    let ct = "multipart/form-data; boundary=XyZ";
    assert_eq!(extract_routing_model_id(None, "/v1/audio/transcriptions", Some(multipart), Some(ct)).as_deref(), Some("whisper-1"));
    assert_eq!(extract_multipart_boundary("multipart/form-data; boundary=\"q b\""), Some("q b".into()));
    assert_eq!(extract_multipart_boundary("multipart/form-data"), None);
}

#[test]
fn provider_base_and_upstream_urls() {
    let b = split_provider_base(NativeFamily::Openai, "https://api.openai.com/v1/chat/completions").unwrap();
    assert_eq!(b, ProviderBase { origin: "https://api.openai.com".into(), prefix_path: "".into(), version_path: "/v1".into() });
    let b = split_provider_base(NativeFamily::Openai, "https://openrouter.ai/api/v1").unwrap();
    assert_eq!(b.prefix_path, "/api");
    let b = split_provider_base(NativeFamily::Gemini, "https://generativelanguage.googleapis.com/").unwrap();
    assert_eq!(b.version_path, "/v1beta");
    let b = split_provider_base(NativeFamily::Gemini, "https://x.test/proxy/v1beta/models").unwrap();
    assert_eq!((b.prefix_path.as_str(), b.version_path.as_str()), ("/proxy", "/v1beta"));
    let b = split_provider_base(NativeFamily::Openai, "https://x.test/v12x/v2/").unwrap();
    assert_eq!((b.prefix_path.as_str(), b.version_path.as_str()), ("/v12x", "/v2"));
    assert!(split_provider_base(NativeFamily::Openai, "not a url").is_err());
    assert!(split_provider_base(NativeFamily::Openai, "file:///etc/passwd").is_err());

    let u = |f, p: &str, s: &str, q: &str| build_native_upstream_url(f, p, s, q).unwrap().to_string();
    assert_eq!(u(NativeFamily::Openai, "https://api.openai.com/v1/chat/completions", "/responses", ""), "https://api.openai.com/v1/responses");
    assert_eq!(u(NativeFamily::Openai, "https://openrouter.ai/api/v1", "/v1/chat/completions", "a=1"), "https://openrouter.ai/api/v1/chat/completions?a=1");
    assert_eq!(u(NativeFamily::Anthropic, "https://api.anthropic.com", "/v1/messages", ""), "https://api.anthropic.com/v1/messages");
    assert_eq!(
        u(NativeFamily::Gemini, "https://generativelanguage.googleapis.com/v1beta", "/models/gemini-2.5-pro:generateContent", "alt=sse"),
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent?alt=sse"
    );
    assert_eq!(u(NativeFamily::Gemini, "https://g.test/pfx/v1beta", "/upload/v1beta/files", ""), "https://g.test/pfx/upload/v1beta/files");
    assert_eq!(u(NativeFamily::Openai, "http://127.0.0.1:9/v1", "/", ""), "http://127.0.0.1:9/v1");
    // The host never changes, whatever the sub-path.
    for evil in ["//evil.test/x", "/\\evil.test/x", "/v1//evil.test", "/v1/../../x", "/v1/%2F%2Fevil.test", "/@evil.test", "/v1/@evil.test:80/"] {
        if let Ok(url) = build_native_upstream_url(NativeFamily::Openai, "https://api.openai.com/v1", evil, "") {
            assert_eq!(url.host_str(), Some("api.openai.com"), "{evil}");
        }
    }

    let mut url = url::Url::parse("https://g.test/v1beta/models/x?key=client&alt=sse&key=again").unwrap();
    set_query_param(&mut url, "key", "provider key");
    assert_eq!(url.query(), Some("key=provider+key&alt=sse"));
}

#[test]
fn upstream_headers_strip_client_credentials() {
    let mut h = IndexMap::new();
    for (k, v) in [
        ("authorization", "Bearer client-anygpt-key"),
        ("x-api-key", "client-anygpt-key"),
        ("x-goog-api-key", "client-anygpt-key"),
        ("api-key", "client-anygpt-key"),
        ("cookie", "session=1"),
        ("host", "gateway"),
        ("content-length", "5"),
        ("connection", "keep-alive, x-secret-hop"),
        ("x-secret-hop", "1"),
        ("keep-alive", "timeout=5"),
        ("transfer-encoding", "chunked"),
        ("accept-encoding", "zstd"),
        ("x-forwarded-for", "1.2.3.4"),
        ("cf-connecting-ip", "1.2.3.4"),
        ("content-type", "application/json"),
        ("openai-beta", "assistants=v2"),
        ("anthropic-beta", "tools-2024"),
    ] {
        h.insert(k.to_string(), v.to_string());
    }
    let openai = build_upstream_headers(&h, NativeFamily::Openai, " sk-provider ", true);
    assert_eq!(openai.get("authorization").unwrap(), "Bearer sk-provider");
    assert_eq!(openai.get("accept").unwrap(), "text/event-stream");
    for blocked in [
        "x-api-key",
        "x-goog-api-key",
        "api-key",
        "cookie",
        "host",
        "content-length",
        "connection",
        "x-secret-hop",
        "keep-alive",
        "transfer-encoding",
        "accept-encoding",
        "x-forwarded-for",
        "cf-connecting-ip",
    ] {
        assert!(openai.get(blocked).is_none(), "{blocked} forwarded");
    }
    assert_eq!(openai.get("openai-beta").unwrap(), "assistants=v2");
    assert_eq!(openai.get("content-type").unwrap(), "application/json");

    let anthropic = build_upstream_headers(&h, NativeFamily::Anthropic, "ak", false);
    assert_eq!(anthropic.get("x-api-key").unwrap(), "ak");
    assert_eq!(anthropic.get("anthropic-version").unwrap(), "2023-06-01");
    assert_eq!(anthropic.get("anthropic-beta").unwrap(), "tools-2024");
    assert!(anthropic.get("authorization").is_none());
    assert!(anthropic.get("accept").is_none());

    let gemini = build_upstream_headers(&h, NativeFamily::Gemini, "gk", false);
    for blocked in ["authorization", "x-api-key", "x-goog-api-key"] {
        assert!(gemini.get(blocked).is_none());
    }
}

#[test]
fn retry_after_and_failover_rules() {
    assert_eq!(parse_retry_after_ms(Some(" 2 ")), Some(2000));
    assert_eq!(parse_retry_after_ms(Some("0.1")), Some(1000));
    assert_eq!(parse_retry_after_ms(Some("0")), None);
    assert_eq!(parse_retry_after_ms(Some("")), None);
    assert_eq!(parse_retry_after_ms(None), None);
    assert_eq!(parse_retry_after_ms(Some("Wed, 21 Oct 2015 07:28:00 GMT")), None);
    assert!(should_try_next_native_provider(NativeFamily::Openai, 429, ""));
    assert!(should_try_next_native_provider(NativeFamily::Openai, 503, ""));
    assert!(should_try_next_native_provider(NativeFamily::Openai, 400, "You exceeded your current quota exceeded"));
    assert!(!should_try_next_native_provider(NativeFamily::Openai, 400, "bad request"));
    assert!(should_try_next_native_provider(NativeFamily::Gemini, 400, "Service Unavailable"));
    assert!(should_retry_native_transport_error("fetch failed: connection refused"));
    assert!(should_retry_native_transport_error("Request timed out after 5ms"));
    assert!(!should_retry_native_transport_error("Invalid URL"));
}

#[test]
fn cooldowns() {
    assert!(!is_native_provider_cooling_down("cool-p", Some("m")));
    mark_native_provider_cooldown("cool-p", Some("m"), Some(5));
    assert!(is_native_provider_cooling_down("cool-p", Some("m")));
    assert!(!is_native_provider_cooling_down("cool-p", Some("other")));
    mark_native_provider_cooldown("cool-q", None, None);
    assert!(is_native_provider_cooling_down("cool-q", Some("any")));
}

#[test]
fn provider_candidates_sorting() {
    let providers = vec![
        json!({"id": "b", "apiKey": "k", "provider_url": "https://api.openai.com/v1", "models": {"gpt-4o": {}}, "provider_score": 1, "avg_response_time": 50}),
        json!({"id": "a", "apiKey": "k", "provider_url": "https://api.openai.com/v1", "models": {"gpt-4o": {}}, "provider_score": 5}),
        json!({"id": "tail", "apiKey": "k", "provider_url": "https://api.openai.com/v1", "models": {"gpt-4o": {}}, "provider_score": 9}),
        json!({"id": "c", "apiKey": "", "provider_url": "https://api.openai.com/v1", "models": {"gpt-4o": {}}}),
        json!({"id": "d", "apiKey": "k", "provider_url": "https://api.anthropic.com", "models": {"gpt-4o": {}}}),
        json!({"id": "e", "apiKey": "k", "provider_url": "https://api.openai.com/v1", "models": {"gpt-4o": {}}, "disabled": true}),
    ];
    let list = list_native_provider_candidates(&providers, NativeFamily::Openai, Some("openai/gpt-4o"), false);
    let ids: Vec<String> = list.iter().map(|p| provider_id(p)).collect();
    assert_eq!(ids, vec!["tail", "a", "b"]);
    let list = list_native_provider_candidates(&providers, NativeFamily::Openai, Some("gpt-4o"), false);
    assert_eq!(list.len(), 3);
    assert_eq!(infer_native_family_from_model_and_providers("gpt-4o", &providers, true, None), Some(NativeFamily::Openai));
    assert_eq!(infer_native_family_from_model_and_providers("claude-x", &providers, false, None), Some(NativeFamily::Anthropic));
    assert_eq!(infer_native_family_from_model_and_providers("llama", &providers, true, Some(NativeFamily::Xai)), Some(NativeFamily::Openai));
}

#[test]
fn sse_serialization_and_rewrites() {
    assert_eq!(serialize_sse_event(Some("response.created"), "{\"a\":1}"), "event: response.created\ndata: {\"a\":1}\n\n");
    assert_eq!(serialize_sse_event(None, "a\nb"), "data: a\ndata: b\n\n");
    assert_eq!(serialize_sse_event(Some("  "), "x"), "data: x\n\n");
    let ev = json!({"type": "response.created", "response": {"id": "up_1", "response_id": "up_1", "output": []}, "response_id": "  "});
    let r = rewrite_native_responses_event_payload(&ev, "resp_proxy");
    assert_eq!(r["response"]["id"], "resp_proxy");
    assert_eq!(r["response"]["response_id"], "resp_proxy");
    assert_eq!(r["response_id"], "  ");
    let obj = rewrite_native_responses_response_object(&json!({"object": "response"}), "resp_p");
    assert_eq!(js_json_stringify(&obj), "{\"object\":\"response\",\"id\":\"resp_p\"}");
    assert_eq!(rewrite_native_responses_response_object(&json!([1]), "x"), json!([1]));
}

#[test]
fn sse_event_processing_collects_state() {
    let mut st = ResponsesStreamState::default();
    let f = NativeFamily::Openai;
    let out = process_sse_event(&mut st, f, Some("resp_p"), "{\"type\":\"response.created\",\"response\":{\"id\":\"up\",\"created\":12.7}}", Some("response.created"));
    assert_eq!(out.unwrap(), "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_p\",\"created\":12.7}}\n\n");
    assert_eq!(st.upstream_response_id.as_deref(), Some("up"));
    assert_eq!(st.created_at, Some(12.0));
    process_sse_event(&mut st, f, Some("resp_p"), "{\"type\":\"response.output_text.delta\",\"delta\":\"Hel\"}", Some("response.output_text.delta"));
    process_sse_event(&mut st, f, Some("resp_p"), "{\"delta\":\"lo\"}", Some("response.output_text.delta"));
    assert_eq!(st.output_text, "Hello");
    process_sse_event(
        &mut st,
        f,
        Some("resp_p"),
        "{\"item_id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"lookup\",\"arguments\":\"{}\"}",
        Some("response.function_call_arguments.done"),
    );
    process_sse_event(
        &mut st,
        f,
        Some("resp_p"),
        "{\"item\":{\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"lookup\",\"arguments\":\"{\\\"q\\\":1}\"}}",
        Some("response.output_item.done"),
    );
    assert_eq!(st.tool_calls.len(), 1);
    assert_eq!(st.tool_calls[0]["arguments"], "{\"q\":1}");
    assert_eq!(st.tool_calls[0]["id"], "fc_1");
    let done = process_sse_event(
        &mut st,
        f,
        Some("resp_p"),
        "{\"type\":\"response.completed\",\"response\":{\"id\":\"up\",\"output_text\":\"Hello!\",\"usage\":{\"input_tokens\":3,\"output_tokens\":4,\"total_tokens\":7}}}",
        Some("response.completed"),
    );
    assert!(done.unwrap().contains("\"id\":\"resp_p\""));
    assert_eq!(st.output_text, "Hello!");
    assert_eq!((st.prompt_tokens, st.completion_tokens, st.total_tokens), (Some(3.0), Some(4.0), Some(7.0)));
    assert_eq!(process_sse_event(&mut st, f, Some("resp_p"), "[DONE]", Some("done")).unwrap(), "data: [DONE]\n\n");
    assert_eq!(process_sse_event(&mut st, f, Some("resp_p"), "not json", Some("x")).unwrap(), "event: x\ndata: not json\n\n");
    // Pass-through mode only gathers usage.
    let mut st2 = ResponsesStreamState::default();
    assert!(process_sse_event(&mut st2, NativeFamily::Gemini, None, "{\"usageMetadata\":{\"promptTokenCount\":1,\"totalTokenCount\":9}}", None).is_none());
    assert_eq!(st2.total_tokens, Some(9.0));
}

#[test]
fn tool_call_normalization() {
    assert_eq!(get_native_responses_tool_call_key(&json!({"tool_call_id": " t1 "})).as_deref(), Some("call:t1"));
    assert_eq!(get_native_responses_tool_call_key(&json!({"function": {"name": "f"}})).as_deref(), Some("name:f"));
    assert_eq!(get_native_responses_tool_call_key(&json!("x")), None);
    let n = normalize_native_responses_tool_call(&json!({"id": "x", "function": {"name": " f ", "arguments": null}})).unwrap();
    assert_eq!(js_json_stringify(&n), "{\"name\":\"f\",\"arguments\":null,\"status\":\"completed\",\"id\":\"x\"}");
    assert!(normalize_native_responses_tool_call(&json!({"arguments": "{}"})).is_none());
    let mut calls = Vec::new();
    collect_native_responses_tool_calls_from_item(
        &mut calls,
        &json!({"type": "message", "content": [{"type": "tool_calls", "tool_calls": [{"id": "a", "name": "f"}, {"id": "a", "name": "f", "arguments": "{\"x\":1}"}]}]}),
    );
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["arguments"], "{\"x\":1}");
}

#[test]
fn responses_input_normalization() {
    let input = vec![
        json!({"role": "system", "content": "sys"}),
        json!({"role": "user", "content": [{"type": "input_text", "text": "one"}]}),
        json!({"role": "user", "content": [{"type": "input_text", "text": "two"}]}),
    ];
    let n = normalize_native_responses_input_for_upstream(&input, Some("gpt-5"), None, None, None);
    assert!(n.collapsed);
    assert_eq!(n.input.len(), 2);
    assert_eq!(n.input[1]["content"][0]["type"], "input_text");
    let n = normalize_native_responses_input_for_upstream(&input, Some("gpt-5"), None, Some(&json!([{"type": "function"}])), None);
    assert!(!n.collapsed);
    let tool_turn = vec![json!({"role": "tool", "content": [{"type": "input_text", "text": "r"}], "tool_call_id": " c "})];
    let n = normalize_native_responses_input_for_upstream(&tool_turn, Some("gpt-4o"), None, None, None);
    assert_eq!(js_json_stringify(&n.input[0]), "{\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"r\"}],\"tool_call_id\":\"c\"}");
    assert!(normalize_native_responses_input(&json!(5)).is_err());
    assert_eq!(normalize_native_responses_input(&json!("hi")).unwrap(), vec![json!({"type": "input_text", "text": "hi"})]);
    let (kept, n) = strip_native_responses_reasoning_items(&[json!({"type": "Reasoning"}), json!({"type": "message"})]);
    assert_eq!((kept.len(), n), (1, 1));
    assert!(has_native_responses_compaction_items(&[json!({"type": "COMPACTION"})]));
    assert!(should_strip_native_responses_reasoning_items(Some("Forge"), NativeFamily::Openai));
    assert!(!should_strip_native_responses_reasoning_items(Some("forge"), NativeFamily::Xai));
}

#[test]
fn tool_schema_sanitizing() {
    let payload = json!({"model": "m", "tools": [
        {"type": "function", "parameters": {"type": "object", "properties": {"tags": {"type": ["array", "null"]}, "pairs": {"type": "array", "prefixItems": []}}}},
        {"type": "function", "function": {"name": "f", "parameters": {"type": "ARRAY"}}},
        "odd"
    ]});
    let out = sanitize_openai_response_tool_schemas(&payload);
    assert_eq!(out["tools"][0]["parameters"]["properties"]["tags"]["items"], json!({"type": "string"}));
    assert!(out["tools"][0]["parameters"]["properties"]["pairs"].get("items").is_none());
    assert_eq!(out["tools"][1]["function"]["parameters"]["items"], json!({"type": "string"}));
    assert_eq!(out["tools"][2], "odd");
}

#[test]
fn reasoning_details() {
    let d = extract_native_responses_reasoning_details(&json!({"output": [
        {"type": "reasoning", "id": "r1", "summary": [{"text": "a"}]},
        {"type": "reasoning", "id": " r2 ", "status": "done", "summary": [{"text": "b"}], "encrypted_content": "enc"}
    ]}));
    assert_eq!(d.reasoning_text.as_deref(), Some("a\nb"));
    assert_eq!(d.reasoning_id.as_deref(), Some("r2"));
    assert_eq!(d.reasoning_encrypted_content.as_deref(), Some("enc"));
    let d = extract_native_responses_reasoning_details(&json!({"reasoning": "  why  "}));
    assert_eq!(d.reasoning_text.as_deref(), Some("why"));
}

#[test]
fn history_entry_checks() {
    use crate::modules::responses_history::StoredResponsesHistoryEntry;
    let entry = StoredResponsesHistoryEntry {
        id: "resp_1".into(),
        owner_scope: Some("user:a".into()),
        provider_family: Some("openai".into()),
        provider_id: Some("p1".into()),
        upstream_response_id: Some("up".into()),
        ..Default::default()
    };
    assert!(is_native_responses_history_entry_usable(&entry, Some("user:a")));
    assert!(!is_native_responses_history_entry_usable(&entry, Some("user:b")));
    assert!(can_use_native_responses_upstream_continuation(&entry, Some("user:a"), NativeFamily::Openai, "p1"));
    assert!(!can_use_native_responses_upstream_continuation(&entry, Some("user:a"), NativeFamily::Openai, "p2"));
    assert!(!can_use_native_responses_upstream_continuation(&entry, Some("user:a"), NativeFamily::Xai, "p1"));
    let anthropic = StoredResponsesHistoryEntry { provider_family: Some("anthropic".into()), ..entry.clone() };
    assert!(!is_native_responses_history_entry_usable(&anthropic, Some("user:a")));
}

#[test]
fn chat_payload_truncation_keeps_system_and_latest() {
    let mut messages = vec![json!({"role": "system", "content": "s"})];
    for i in 0..60 {
        messages.push(json!({"role": if i % 2 == 0 { "user" } else { "assistant" }, "content": format!("m{i}")}));
    }
    let body = json!({"model": "gpt-5", "messages": messages, "reasoning_effort": "low"});
    let out = normalize_native_openai_chat_payload(&body, Some("forge")).unwrap();
    assert_eq!(out.max_messages_applied, 32);
    let msgs = out.payload["messages"].as_array().unwrap();
    assert!(msgs.len() <= 32);
    assert_eq!(msgs[0]["role"], "system");
    assert_eq!(out.normalized_message_count, msgs.len());
    assert!(out.collapsed);
    assert_eq!(out.payload["reasoning"], "low");
    assert!(out.payload.get("__native_client_hint").is_none());
}

#[test]
fn subpath_extraction() {
    let req = Request::synthetic("GET", "/native/openai/v1/models?x=1?y=2", vec![], Bytes::new());
    let (sub, q) = extract_native_subpath(&req, "openai");
    assert_eq!(sub, "/v1/models");
    assert_eq!(q, "x=1?y=2");
    let req = Request::synthetic("GET", "/native/openai", vec![], Bytes::new());
    assert_eq!(extract_native_subpath(&req, "openai").0, "/");
    assert_eq!(extract_native_subpath(&req, "other").0, "/");
}

#[test]
fn upstream_error_bodies() {
    let b = build_native_upstream_error_body(NativeFamily::Gemini, 403, "t");
    assert_eq!(b["error"], "gemini native request was rejected by the upstream provider.");
    let b = build_native_upstream_error_body(NativeFamily::Openai, 302, "t");
    assert_eq!(b["error"], "openai native request failed at the upstream provider.");
}

#[test]
fn query_secret_stripping() {
    assert_eq!(strip_query_secret("a=1&b=%20x", "k"), "a=1&b=%20x");
    assert_eq!(strip_query_secret("key=sk-any&alt=sse", "sk-any"), "alt=sse");
    assert_eq!(strip_query_secret("api_key=sk-any", "sk-any"), "");
    assert_eq!(strip_query_secret("x=1", ""), "x=1");
}
