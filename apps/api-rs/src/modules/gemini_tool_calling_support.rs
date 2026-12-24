//! Port of `apps/api/src/lib/probes/geminiToolCallingSupport.ts`.
//!
//! Fixes: none.

use serde_json::Value;

/// `isGeminiFunctionCallingUnsupported(error)` for an error message.
pub fn is_gemini_function_calling_unsupported(message: &str) -> bool {
    let normalized = message.to_lowercase();
    normalized.contains("function calling is not enabled")
        || normalized.contains("function calling is not supported")
        || normalized.contains("tools are not supported")
}

/// Same check for a non-`Error` value: strings are used as-is, anything else is
/// `JSON.stringify`-ed like the TS fallback.
pub fn is_gemini_function_calling_unsupported_value(error: &Value) -> bool {
    match error {
        Value::String(s) => is_gemini_function_calling_unsupported(s),
        other => is_gemini_function_calling_unsupported(&other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn detects() {
        assert!(is_gemini_function_calling_unsupported(
            "Function calling is not enabled for models/x"
        ));
        assert!(is_gemini_function_calling_unsupported(
            "TOOLS ARE NOT SUPPORTED"
        ));
        assert!(!is_gemini_function_calling_unsupported("quota"));
        assert!(is_gemini_function_calling_unsupported_value(
            &json!({"error":{"message":"Function calling is not supported"}})
        ));
    }
}
