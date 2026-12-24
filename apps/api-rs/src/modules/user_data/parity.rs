//! Test helper: the TS results recorded by `parity_gen.ts` (bun) in `parity.json`.

use once_cell::sync::Lazy;
use serde_json::Value;

static PARITY: Lazy<Value> = Lazy::new(|| serde_json::from_str(include_str!("parity.json")).expect("parity.json"));

/// The frozen clock of the recorded cases (ms).
pub(crate) fn parity_now_ms() -> i64 {
    crate::support::js::date_parse(PARITY["now"].as_str().unwrap()).unwrap()
}

/// (args, Ok(result) | Err(error message)) for every recorded call of `fn_name`.
pub(crate) fn cases(fn_name: &str) -> Vec<(Vec<Value>, Result<Value, String>)> {
    let out: Vec<_> = PARITY["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["fn"] == fn_name)
        .map(|c| {
            let args = c["args"].as_array().cloned().unwrap_or_default();
            let res = match c.get("error") {
                Some(e) => Err(e.as_str().unwrap_or_default().to_string()),
                None => Ok(c["result"].clone()),
            };
            (args, res)
        })
        .collect();
    assert!(!out.is_empty(), "no parity cases for {fn_name}");
    out
}

/// Strict comparison: the same JSON text (key order and number formatting included).
pub(crate) fn assert_json_same(actual: &Value, expected: &Value, context: &str) {
    assert_eq!(serde_json::to_string(actual).unwrap(), serde_json::to_string(expected).unwrap(), "{context}");
}
