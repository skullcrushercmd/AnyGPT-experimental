use super::*;
use crate::modules::user_data::parity::{assert_json_same, cases};
use serde_json::json;

fn tier_arg(v: &Value) -> Option<&Value> {
    // the recorded `undefined` tier is null; both read as "no tier"
    Some(v)
}

#[test]
fn parity_access_mode_and_allowed() {
    for (args, expected) in cases("getPublicModelAccessMode") {
        assert_eq!(json!(get_public_model_access_mode(tier_arg(&args[0])).as_str()), expected.unwrap(), "{args:?}");
    }
    for (args, expected) in cases("isModelAllowedForTier") {
        let got = is_model_allowed_for_tier(args[0].as_str().unwrap(), tier_arg(&args[1]));
        assert_eq!(json!(got), expected.unwrap(), "{args:?}");
    }
}

#[test]
fn parity_access_error_filter_and_plan() {
    for (args, expected) in cases("buildModelAccessError") {
        assert_json_same(&build_model_access_error(args[0].as_str().unwrap(), tier_arg(&args[1])), &expected.unwrap(), &format!("{args:?}"));
    }
    for (args, expected) in cases("filterModelsForTier") {
        assert_json_same(&filter_models_for_tier(&args[0], tier_arg(&args[1])), &expected.unwrap(), &format!("{args:?}"));
    }
    for (args, expected) in cases("buildPublicPlanPayload") {
        let got = build_public_plan_payload(args[0].as_str().unwrap(), tier_arg(&args[1]), args[2].as_f64());
        assert_json_same(&got, &expected.unwrap(), &format!("{args:?}"));
    }
    let (args, expected) = cases("assertModelAllowedForTier").remove(0);
    let err = assert_model_allowed_for_tier(args[0].as_str().unwrap(), tier_arg(&args[1])).unwrap_err();
    let expected = expected.unwrap();
    for (k, v) in expected.as_object().unwrap() {
        assert_eq!(err.details.get(k), Some(v), "{k}");
    }
    assert_eq!(err.to_string(), expected["message"].as_str().unwrap());
    assert_eq!((err.status_code(), err.code()), (403, "model_not_allowed"));
    assert!(assert_model_allowed_for_tier("gpt-4o", None).is_ok());
}

#[test]
fn wildcard_matching() {
    assert!(wildcard_match("gpt-4*", "gpt-4o-mini"));
    assert!(wildcard_match("*free*", "llama:free"));
    assert!(wildcard_match("GPT-?o", "gpt-?o"));
    assert!(!wildcard_match("GPT-?o", "gpt-4o"));
    assert!(wildcard_match("a.b", "a.b"));
    assert!(!wildcard_match("a.b", "axb"));
    assert!(!wildcard_match("gpt*", "gpt\nx"));
    assert!(wildcard_match("gpt\n*", "gpt\nx"));
    assert!(wildcard_match("*", ""));
    assert!(!wildcard_match("a", ""));
    assert!(wildcard_match("**a**", "xxa"));
}
