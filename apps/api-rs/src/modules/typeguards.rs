//! Port of `apps/api/modules/typeguards.ts`.
//!
//! Fixes:
//! - `isModel(null)` / a `null` entry inside `data.data` threw a TypeError in TS
//!   (`typeof null.id`); here non-objects are simply "not a model".

use serde_json::Value;

/// `isModel(data)`: has string `id`/`object`/`owned_by` and numeric
/// `created`/`providers`/`throughput`.
pub fn is_model(data: &Value) -> bool {
    let Some(m) = data.as_object() else {
        return false;
    };
    let is_str = |k: &str| matches!(m.get(k), Some(Value::String(_)));
    let is_num = |k: &str| matches!(m.get(k), Some(Value::Number(_)));
    is_str("id")
        && is_str("object")
        && is_num("created")
        && is_str("owned_by")
        && is_num("providers")
        && is_num("throughput")
}

/// `isModelsData(data)`: `{ object: 'list', data: Model[] }`.
pub fn is_models_data(data: &Value) -> bool {
    let Some(m) = data.as_object() else {
        return false;
    };
    if m.get("object").and_then(Value::as_str) != Some("list") {
        return false;
    }
    match m.get("data") {
        Some(Value::Array(items)) => items.iter().all(is_model),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn guards() {
        let m = json!({"id":"a","object":"model","created":1,"owned_by":"x","providers":2,"throughput":3.5});
        assert!(is_model(&m));
        assert!(!is_model(
            &json!({"id":"a","object":"model","created":"1","owned_by":"x","providers":2,"throughput":3})
        ));
        assert!(!is_model(&Value::Null));
        assert!(is_models_data(&json!({"object":"list","data":[m.clone()]})));
        assert!(is_models_data(&json!({"object":"list","data":[]})));
        assert!(!is_models_data(&json!({"object":"list","data":[m, null]})));
        assert!(!is_models_data(&json!({"object":"lists","data":[]})));
        assert!(!is_models_data(&json!(null)));
    }
}
