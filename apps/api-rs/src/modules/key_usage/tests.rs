use super::*;
use crate::modules::user_data::parity::{assert_json_same, cases, parity_now_ms};
use serde_json::json;

#[test]
fn parity_snapshot() {
    let now = parity_now_ms();
    for (args, expected) in cases("deriveKeyUsageSnapshot") {
        let user = UserData::from_value(&args[0]).unwrap();
        let got = derive_key_usage_snapshot_at(&user, Some(&args[1]), now).to_value();
        assert_json_same(&got, &expected.unwrap(), &format!("{args:?}"));
    }
}

#[test]
fn parity_key_details_payload() {
    let now = parity_now_ms();
    for (args, expected) in cases("buildKeyDetailsPayload") {
        let user = UserData::from_value(&args[1]).unwrap();
        let source = match args[3].as_str().unwrap() {
            "redis" => KeyUsageSource::Redis,
            "cache" => KeyUsageSource::Cache,
            _ => KeyUsageSource::FilesystemFallback,
        };
        let got = build_key_details_payload_at(args[0].as_str().unwrap(), &user, Some(&args[2]), source, now);
        assert_json_same(&got, &expected.unwrap(), &format!("{args:?}"));
    }
}

#[test]
fn null_targets_and_zero_hard_cap() {
    let now = parity_now_ms();
    let user = UserData::from_value(&json!({ "tier": "t", "dailyRequestDate": "2026-03-15", "dailyRequestCount": 4 })).unwrap();
    let s = derive_key_usage_snapshot_at(&user, Some(&json!({ "soft_rpd": null, "rpd": 0, "billing_period_request_target": null })), now);
    assert_eq!(s.daily_request_target, None);
    assert!(!s.daily_request_warning_active);
    assert!(s.warnings.is_empty());
    assert_eq!(s.daily_request_hard_cap, None);
    assert_eq!(s.daily_request_hard_cap_remaining, None);
    assert_eq!(s.billing_period_request_target, None);
    let s = derive_key_usage_snapshot_at(&user, Some(&json!({ "soft_rpd": 3, "rpd": 0 })), now);
    assert_eq!(s.warning_ticker.as_deref(), Some("Daily billed requests are over target for today (4/3)."));
}
