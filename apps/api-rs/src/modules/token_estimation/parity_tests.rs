//! TS-vs-Rust parity: `parity_fixture.json` was produced by running `tokenEstimation.ts`
//! with bun over the same inputs.

use super::*;
use serde_json::{json, Value};

fn bd(v: &Value) -> TokenBreakdown {
    TokenBreakdown {
        total: v["total"].as_f64().unwrap(),
        text_tokens: v["textTokens"].as_f64().unwrap(),
        image_tokens: v["imageTokens"].as_f64().unwrap(),
        audio_tokens: v["audioTokens"].as_f64().unwrap(),
    }
}

#[test]
fn matches_typescript_outputs() {
    let fx: Value = serde_json::from_str(include_str!("parity_fixture.json")).unwrap();
    for case in fx["texts"].as_array().unwrap() {
        let t = case["t"].as_str().unwrap();
        assert_eq!(estimate_tokens_from_text_breakdown(t, Direction::Input), bd(&case["input"]), "input {t:.60}");
        assert_eq!(estimate_tokens_from_text_breakdown(t, Direction::Output), bd(&case["output"]), "output {t:.60}");
        assert_eq!(estimate_tokens_from_data_url(t, Direction::Input), case["dataUrl"].as_f64().unwrap(), "dataUrl {t:.60}");
    }
    let mut contents = Vec::new();
    for case in fx["contents"].as_array().unwrap() {
        assert_eq!(estimate_tokens_from_content_breakdown(&case["c"]), bd(&case["r"]), "content {:.80}", case["c"].to_string());
        contents.push(json!({"role": "user", "content": case["c"].clone()}));
    }
    assert_eq!(estimate_tokens_from_message_values_breakdown(&contents), bd(&fx["messages"]));
    for case in fx["b64"].as_array().unwrap() {
        let r = estimate_tokens_from_base64_payload(
            case["p"].as_str().unwrap(),
            case["k"].as_f64().unwrap(),
            case["mi"].as_f64().unwrap(),
        );
        assert_eq!(r, case["r"].as_f64().unwrap());
    }
}

#[test]
fn json_stringify_matches_js() {
    // Expected strings are `JSON.stringify` output from bun.
    let v = json!({"a": 1.5, "b": 2.0, "c": [1e21, 1e-7, 0.1, 123456789.125, -0.0, 1e300], "s": "é\n\u{1}\"", "n": null});
    assert_eq!(
        js_json_stringify(&v),
        r#"{"a":1.5,"b":2,"c":[1e+21,1e-7,0.1,123456789.125,0,1e+300],"s":"é\n\u0001\"","n":null}"#
    );
    assert_eq!(js_number_display(0.000001), "0.000001");
    assert_eq!(js_number_display(1.5e-10), "1.5e-10");
    assert_eq!(js_number_display(100.0), "100");
}
