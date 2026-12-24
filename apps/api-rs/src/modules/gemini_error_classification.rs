//! Port of `apps/api/modules/geminiErrorClassification.ts`.
//!
//! Fixes: none (the `\d` of the TS regex is written `[0-9]` so Unicode digits do not
//! match, which is what the JS regex did).

use once_cell::sync::Lazy;
use regex::Regex;
use serde::Serialize;

static CODE_PATTERN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\[([0-9]{3})\s+[^\[\]]+\]").expect("regex"));

/// `GeminiErrorClassification`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GeminiErrorClassification {
    pub retryable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<u16>,
    pub reason: String,
}

/// `classifyGeminiError(error)`; pass the error message (`String(error.message ?? error)`).
pub fn classify_gemini_error(message: &str) -> GeminiErrorClassification {
    let normalized = message.to_lowercase();
    let code: Option<u16> = CODE_PATTERN
        .captures(message)
        .and_then(|c| c.get(1))
        .and_then(|m| m.as_str().parse().ok());

    if code == Some(400) && normalized.contains("cannot fetch content from the provided url") {
        return GeminiErrorClassification {
            retryable: false,
            code,
            reason: "invalid_remote_media_url".into(),
        };
    }
    if code == Some(429) || code == Some(503) || normalized.contains("service unavailable") {
        return GeminiErrorClassification {
            retryable: true,
            code,
            reason: "upstream_unavailable".into(),
        };
    }
    GeminiErrorClassification {
        retryable: matches!(code, Some(c) if c != 0 && c >= 500),
        code,
        reason: "unknown".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Expected values verified against the TS original with bun.
    #[test]
    fn classify() {
        let c = classify_gemini_error("[GoogleGenerativeAI Error]: Error fetching: [400 Bad Request] Cannot fetch content from the provided URL.");
        assert_eq!(
            c,
            GeminiErrorClassification {
                retryable: false,
                code: Some(400),
                reason: "invalid_remote_media_url".into()
            }
        );
        let c = classify_gemini_error("[429 Too Many Requests] quota");
        assert_eq!(
            c,
            GeminiErrorClassification {
                retryable: true,
                code: Some(429),
                reason: "upstream_unavailable".into()
            }
        );
        let c = classify_gemini_error("The Service Unavailable");
        assert_eq!(
            c,
            GeminiErrorClassification {
                retryable: true,
                code: None,
                reason: "upstream_unavailable".into()
            }
        );
        let c = classify_gemini_error("[500 Internal Server Error] boom");
        assert_eq!(
            c,
            GeminiErrorClassification {
                retryable: true,
                code: Some(500),
                reason: "unknown".into()
            }
        );
        let c = classify_gemini_error("[404 Not Found] x");
        assert_eq!(
            c,
            GeminiErrorClassification {
                retryable: false,
                code: Some(404),
                reason: "unknown".into()
            }
        );
        let c = classify_gemini_error("[5000 x]");
        assert_eq!(c.code, None);
    }
}
