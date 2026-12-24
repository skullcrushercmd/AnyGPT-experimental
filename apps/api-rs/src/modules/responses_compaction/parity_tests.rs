//! TS-vs-Rust parity: `parity_fixture.json` was produced by running
//! `responsesCompaction.ts` with bun (default secret), including tokens sealed by Node's
//! crypto that the Rust side must open.

use super::*;
use serde_json::{json, Value};

fn fixture() -> Value {
    serde_json::from_str(include_str!("parity_fixture.json")).unwrap()
}

#[test]
fn matches_typescript_outputs() {
    let fx = fixture();
    // Tokens sealed by the TS open here.
    let d = decode_responses_compaction_payload(fx["tok"].as_str().unwrap()).unwrap();
    assert_eq!(d.model.as_deref(), fx["decoded"]["model"].as_str());
    assert_eq!(d.summary, fx["decoded"]["summary"].as_str().unwrap());
    assert_eq!(d.created_at, 1700000000.0);
    assert_eq!(d.source_item_count, 7.0);
    let d2 = decode_responses_compaction_payload(fx["tokNoModel"].as_str().unwrap()).unwrap();
    assert_eq!(d2.model, None);
    assert_eq!(d2.created_at, 1.5);

    for case in fx["summaries"].as_array().unwrap() {
        assert_eq!(build_responses_compaction_summary(&case["input"]), case["r"].as_str().unwrap(), "summary of {:.120}", case["input"].to_string());
    }
    for case in fx["tokens"].as_array().unwrap() {
        assert_eq!(estimate_responses_compaction_tokens(&case["v"]), case["r"].as_f64().unwrap(), "tokens {}", case["v"]);
    }
    for case in fx["thresholds"].as_array().unwrap() {
        let r = resolve_responses_compaction_threshold(&case["v"]);
        assert_eq!(r.map(|x| json!(x)).unwrap_or(Value::Null), case["r"], "threshold {}", case["v"]);
    }
    for case in fx["keep"].as_array().unwrap() {
        let input = case["input"].as_array().unwrap();
        let r = find_responses_compaction_keep_start_index(input, case["p"].as_f64());
        assert_eq!(r as u64, case["r"].as_u64().unwrap(), "keep {}", case["input"]);
    }
    let input = json!([{ "type": "message", "role": "user", "content": "x" }, { "type": "COMPACTION", "encrypted_content": fx["tok"] }, { "type": "compaction" }]);
    assert_eq!(expand_responses_compaction_items(&input).unwrap(), fx["expanded"]);
    let err = expand_responses_compaction_items(&json!([{ "type": "compaction", "encrypted_content": "a.b" }])).unwrap_err();
    assert_eq!(err.to_string(), fx["badErr"].as_str().unwrap());
    assert_eq!(expand_responses_compaction_items(&json!("not array")).unwrap(), json!("not array"));
}

#[test]
fn rejects_truncated_tags_and_roundtrips() {
    let fx = fixture();
    let tok = fx["tok"].as_str().unwrap();
    let parts: Vec<&str> = tok.split('.').collect();
    let short = format!("{}.{}.{}", parts[0], parts[1], &parts[2][..6]);
    assert!(decode_responses_compaction_payload(&short).is_err());
    let mut tampered: Vec<u8> = parts[1].bytes().collect();
    tampered[0] = if tampered[0] == b'A' { b'B' } else { b'A' };
    let tampered = format!("{}.{}.{}", parts[0], String::from_utf8(tampered).unwrap(), parts[2]);
    assert!(decode_responses_compaction_payload(&tampered).is_err());

    let item = create_responses_compaction_item(Some("m"), "sum 😀", 3.9, 12.0);
    assert_eq!(item["type"], "compaction");
    assert!(item["id"].as_str().unwrap().starts_with("cmp_"));
    let p = decode_responses_compaction_payload(item["encrypted_content"].as_str().unwrap()).unwrap();
    assert_eq!(p, ResponsesCompactionPayload { model: Some("m".into()), summary: "sum 😀".into(), created_at: 12.0, source_item_count: 3.0 });
}

/// Prints a Rust-sealed token; `cargo test -- --ignored --nocapture print_token` and feed it
/// to the TS `decodeResponsesCompactionPayload` to check Rust -> TS compatibility.
#[test]
#[ignore]
fn print_token() {
    let p = ResponsesCompactionPayload { model: Some("gpt-5".into()), summary: "from rust 😀".into(), created_at: 1700000000.0, source_item_count: 2.0 };
    println!("RUST_TOKEN={}", encode_responses_compaction_payload(&p));
}
