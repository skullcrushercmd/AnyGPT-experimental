use super::*;
use crate::modules::user_data::parity::cases;
use bytes::Bytes;

#[test]
fn parity_helpers() {
    for (args, expected) in cases("isGeminiFreeTierZeroQuota") {
        assert_eq!(json!(is_gemini_free_tier_zero_quota(args[0].as_str().unwrap())), expected.unwrap(), "{args:?}");
    }
    for (args, expected) in cases("formatRateLimitMessage") {
        assert_eq!(json!(format_rate_limit_message(args[0].as_f64())), expected.unwrap(), "{args:?}");
    }
    for (args, expected) in cases("getServiceTierForUserTier") {
        assert_eq!(json!(get_service_tier_for_user_tier(args[0].as_str())), expected.unwrap(), "{args:?}");
    }
}

#[test]
fn api_key_header_precedence() {
    let req = Request::synthetic("GET", "/", vec![("authorization", "Bearer a"), ("api-key", "b"), ("x-api-key", "c")], Bytes::new());
    assert_eq!(extract_api_key_from_headers(&req).as_deref(), Some("a"));
    let req = Request::synthetic("GET", "/", vec![("api-key", "b"), ("x-api-key", "c")], Bytes::new());
    assert_eq!(extract_api_key_from_headers(&req).as_deref(), Some("b"));
    let req = Request::synthetic("GET", "/", vec![("x-api-key", "c")], Bytes::new());
    assert_eq!(extract_api_key_from_headers(&req).as_deref(), Some("c"));
    // `api-key: ""` shadows x-api-key (`??`) and then reads as missing
    let req = Request::synthetic("GET", "/", vec![("api-key", ""), ("x-api-key", "c")], Bytes::new());
    assert_eq!(extract_api_key_from_headers(&req), None);
}

#[tokio::test]
async fn generated_images_bypass_auth() {
    let req = Request::synthetic("GET", "/v1/generated-images/x.png", vec![], Bytes::new());
    let (res, _c) = Response::detached();
    assert!(auth_and_usage_middleware(&req, &res).await);
    assert!(!res.completed());
    // Missing-key / missing-context answers (which write error logs) are covered by
    // tests/user_auth_flow.rs with a temp log dir.
}
