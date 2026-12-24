//! Parity tests against fixtures produced by the TS module under bun
//! (`parity-scripts/route_utils_fixture.ts`).

use super::*;
use serde_json::{json, Value};

fn fixture() -> Value {
    serde_json::from_str(include_str!("parity_fixture.json")).unwrap()
}

fn headers(v: &Value) -> Option<HeaderBag> {
    v.as_object().map(|m| m.iter().map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string())).collect())
}

#[test]
fn model_id_classification_matches_ts() {
    let fx = fixture();
    for case in fx["ids"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let sora = resolve_sora_video_model_id(id).map(|s| serde_json::to_value(s).unwrap()).unwrap_or(Value::Null);
        // JS prints 4 for defaultSeconds; compare numerically.
        assert_eq!(js_json_stringify(&sora).replace("4.0", "4"), js_json_stringify(&case["sora"]), "sora {id}");
        assert_eq!(Value::Bool(is_image_model_id(id)), case["image"], "image {id}");
        assert_eq!(Value::Bool(is_nano_banana_model(id)), case["nano"], "nano {id}");
        assert_eq!(Value::Bool(is_gpt_image_model_id(id)), case["gptImage"], "gptImage {id}");
        assert_eq!(Value::Bool(is_sora_video_model_id(id)), case["soraVideo"], "soraVideo {id}");
        let non_chat = is_non_chat_model(id).map(|k| Value::from(k.as_str())).unwrap_or(Value::Bool(false));
        assert_eq!(non_chat, case["nonChat"], "nonChat {id}");
    }
}

#[test]
fn reasoning_and_content_formatting_match_ts() {
    let fx = fixture();
    for case in fx["reasoning"].as_array().unwrap() {
        assert_eq!(format_reasoning_block(case["r"].as_str()), case["v"].as_str().unwrap(), "{case}");
    }
    for case in fx["format"].as_array().unwrap() {
        assert_eq!(format_assistant_content(case["f"].as_str().unwrap(), None), case["v"].as_str().unwrap(), "{case}");
    }
    for case in fx["compose"].as_array().unwrap() {
        let h = headers(&case["h"]);
        let got = compose_assistant_content(case["resp"].as_str().unwrap(), case["reas"].as_str(), h.as_ref());
        assert_eq!(got, case["v"].as_str().unwrap(), "{case}");
    }
}

#[test]
fn tool_call_inference_matches_ts() {
    let fx = fixture();
    let tools = json!([{"type":"function","function":{"name":"get_weather","parameters":{}}},{"name":" search "},{"type":"code_interpreter"},{"type":"web_search","function":{"name":"websearch"}},null,5]);
    for case in fx["infer"].as_array().unwrap() {
        let t = case["t"].as_str().unwrap();
        let case_tools = case.get("tools").cloned().unwrap_or_else(|| tools.clone());
        let choice = if case["c"].is_null() { None } else { Some(&case["c"]) };
        let got = infer_tool_calls_from_json_text(t, Some(&case_tools), choice);
        let got = match got {
            None => Value::Null,
            Some(calls) => Value::Array(
                calls
                    .iter()
                    .map(|c| {
                        json!({"type": c["type"], "function": c["function"], "idPrefix": c["id"].as_str().unwrap().starts_with("call_")})
                    })
                    .collect(),
            ),
        };
        assert_eq!(got, case["v"], "text={t} choice={}", case["c"]);
    }
}

#[test]
fn filters_and_modalities_match_ts() {
    let fx = fixture();
    let a = filter_valid_chat_messages(Some(&json!([{"role":"user","content":"a"},null,{"role":5},{"content":"x"},{"role":"assistant"}])));
    assert_eq!(Value::Array(a), fx["filter"][0]);
    assert_eq!(Value::Array(filter_valid_chat_messages(Some(&json!("x")))), fx["filter"][1]);
    assert_eq!(json!(ensure_nano_banana_modalities(None)), fx["modalities"][0]);
    assert_eq!(json!(ensure_nano_banana_modalities(Some(&json!(["TEXT", " Image ", "audio", "audio", "", null, 3])))), fx["modalities"][1]);
}

#[test]
fn tool_call_ids_are_unique_and_scanner_is_bounded() {
    let tools = json!([{"type":"function","function":{"name":"f"}}]);
    let a = infer_tool_calls_from_json_text(r#"{"name":"f"}"#, Some(&tools), None).unwrap();
    let b = infer_tool_calls_from_json_text(r#"{"name":"f"}"#, Some(&tools), None).unwrap();
    assert_ne!(a[0]["id"], b[0]["id"]);
    assert_eq!(a[0]["function"]["arguments"], "{}");
    // Many brace blocks: bounded work, still finds an early call.
    let mut text = String::from(r#"{"name":"f","arguments":{"x":1}} "#);
    for _ in 0..10_000 {
        text.push_str("{} ");
    }
    let got = infer_tool_calls_from_json_text(&text, Some(&tools), None).unwrap();
    assert_eq!(got[0]["function"]["arguments"], r#"{"x":1}"#);
}
