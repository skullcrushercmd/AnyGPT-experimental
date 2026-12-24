//! TS-vs-Rust parity: `parity_fixture.json` was produced by running
//! `openaiResponsesFormat.ts` with bun; random ids are normalized to `<prefix>_<rand>`.

use super::*;
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{json, Value};

static RAND_ID: Lazy<Regex> = Lazy::new(|| Regex::new(r"^(fc|msg|rs|evt|resp|call)_[0-9a-f]{32}$").unwrap());

fn norm(v: &Value) -> Value {
    match v {
        Value::String(s) => Value::String(RAND_ID.replace(s, "${1}_<rand>").into_owned()),
        Value::Array(a) => Value::Array(a.iter().map(norm).collect()),
        Value::Object(m) => Value::Object(m.iter().map(|(k, x)| (k.clone(), norm(x))).collect()),
        other => other.clone(),
    }
}

fn opt_vec(v: &Value) -> Option<Vec<Value>> {
    v.as_array().cloned()
}

fn opt_str(v: &Value) -> Option<String> {
    v.as_str().map(str::to_string)
}

#[test]
fn matches_typescript_outputs() {
    let fx: Value = serde_json::from_str(include_str!("parity_fixture.json")).unwrap();
    for case in fx["outputItems"].as_array().unwrap() {
        let tc = case["tc"].as_array().unwrap();
        let opts = OutputItemsOptions { message_id: Some("msg_1".into()), ..Default::default() };
        let r = Value::Array(build_responses_output_items("hello", Some(tc), &opts));
        assert_eq!(norm(&r), case["r"], "tool calls {}", case["tc"]);
    }
    for case in fx["reasoning"].as_array().unwrap() {
        let o = &case["opts"];
        let opts = OutputItemsOptions {
            message_status: Some("incomplete".into()),
            reasoning_text: opt_str(&case["text"]),
            reasoning_id: opt_str(&o["reasoningId"]),
            reasoning_status: opt_str(&o["reasoningStatus"]),
            reasoning_summary: opt_vec(&o["reasoningSummary"]),
            reasoning_encrypted_content: opt_str(&o["reasoningEncryptedContent"]),
            reasoning_content: opt_vec(&o["reasoningContent"]),
            ..Default::default()
        };
        let r = Value::Array(build_responses_output_items("out", None, &opts));
        assert_eq!(norm(&r), case["r"], "reasoning {o}");
    }
    for case in fx["usage"].as_array().unwrap() {
        let u = if case["u"].is_null() { None } else { Some(&case["u"]) };
        assert_eq!(build_responses_usage(u), case["r"], "usage {}", case["u"]);
    }
    let tc0 = fx["outputItems"][0]["tc"].as_array().unwrap().clone();
    let resp = build_responses_response_object(&ResponseObjectParams {
        id: "resp_1".into(),
        created: 1700000000,
        model: "gpt-x".into(),
        output_text: "hi".into(),
        tool_calls: Some(tc0),
        usage: Some(json!({"prompt_tokens": 1, "completion_tokens": 2})),
        ..Default::default()
    });
    assert_eq!(norm(&resp), fx["response"]);
    let resp2 = build_responses_response_object(&ResponseObjectParams {
        id: "resp_2".into(),
        created: 1,
        model: "m".into(),
        output_text: "".into(),
        status: Some("in_progress".into()),
        ..Default::default()
    });
    assert_eq!(norm(&resp2), fx["responseNoUsage"]);
    let events = Value::Array(vec![
        build_responses_created_event(json!({"a": 1})),
        build_responses_completed_event(json!({"b": 2})),
        build_responses_output_item_added_event("r", None, json!({"x": 1})),
        build_responses_output_item_done_event("r", Some(2), json!({"x": 1})),
        build_responses_content_part_added_event("r", "i", None, None, json!({"t": 1})),
        build_responses_content_part_done_event("r", "i", Some(1), Some(3), json!({"t": 1})),
        build_responses_output_text_delta_event("r", "i", None, None, "d"),
        build_responses_output_text_done_event("r", "i", None, None, "full"),
        build_responses_function_call_arguments_done_event("r", "i", None, None, None, None),
        build_responses_function_call_arguments_done_event("r", "i", Some(4), Some("c"), Some("n"), Some("{\"a\":1}")),
    ]);
    assert_eq!(norm(&events), fx["events"]);
    assert!(RAND_ID.is_match(&create_responses_item_id("resp")));
}
