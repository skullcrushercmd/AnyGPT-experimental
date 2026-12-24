//! Port of `apps/api/modules/providerIdentity.ts`.
//!
//! Resolves a provider id / provider record to a provider family (openai, openrouter,
//! gemini, ...) from name tokens and, failing that, the provider URL's hostname.
//!
//! The TS accepted either a provider id string or an object with `id`, `provider`,
//! `type`, `provider_url`/`url`; here that is [`ProviderIdentityInput`], built from a
//! `&str`, a JSON value or a [`Provider`].

use serde_json::Value;

use crate::modules::url_guards::url_has_expected_hostname;
use crate::providers::interfaces::Provider;
use crate::support::js::js_string;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProviderFamily {
    Openai,
    Openrouter,
    Deepseek,
    Gemini,
    Anthropic,
    Xai,
    Mock,
    Unknown,
}

impl ProviderFamily {
    pub fn as_str(&self) -> &'static str {
        match self {
            ProviderFamily::Openai => "openai",
            ProviderFamily::Openrouter => "openrouter",
            ProviderFamily::Deepseek => "deepseek",
            ProviderFamily::Gemini => "gemini",
            ProviderFamily::Anthropic => "anthropic",
            ProviderFamily::Xai => "xai",
            ProviderFamily::Mock => "mock",
            ProviderFamily::Unknown => "unknown",
        }
    }
}

impl std::fmt::Display for ProviderFamily {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Normalized identity fields (trimmed, lower-cased).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProviderIdentityInput {
    pub id: String,
    pub provider: String,
    pub type_: String,
    pub provider_url: String,
}

/// `String(value ?? '').trim().toLowerCase()`
fn normalize_value(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => String::new(),
        Some(v) => js_string(v).trim().to_lowercase(),
    }
}

impl From<&str> for ProviderIdentityInput {
    fn from(id: &str) -> Self {
        Self { id: id.trim().to_lowercase(), ..Default::default() }
    }
}

impl From<&String> for ProviderIdentityInput {
    fn from(id: &String) -> Self {
        Self::from(id.as_str())
    }
}

impl From<&Value> for ProviderIdentityInput {
    fn from(v: &Value) -> Self {
        if let Value::String(s) = v {
            return Self::from(s.as_str());
        }
        let field = |k: &str| v.as_object().and_then(|o| o.get(k));
        // `input?.provider_url ?? input?.url`
        let url = match field("provider_url") {
            None | Some(Value::Null) => field("url"),
            other => other,
        };
        Self {
            id: normalize_value(field("id")),
            provider: normalize_value(field("provider")),
            type_: normalize_value(field("type")),
            provider_url: normalize_value(url),
        }
    }
}

impl From<&Provider> for ProviderIdentityInput {
    fn from(p: &Provider) -> Self {
        Self {
            id: p.id.trim().to_lowercase(),
            provider: normalize_value(p.extra.get("provider")),
            type_: normalize_value(p.extra.get("type")),
            provider_url: p.provider_url.trim().to_lowercase(),
        }
    }
}

struct Detector {
    family: ProviderFamily,
    tokens: &'static [&'static str],
    hostnames: &'static [&'static str],
}

const PROVIDER_FAMILY_DETECTORS: &[Detector] = &[
    Detector { family: ProviderFamily::Mock, tokens: &["mock"], hostnames: &[] },
    Detector { family: ProviderFamily::Openrouter, tokens: &["openrouter"], hostnames: &["openrouter.ai"] },
    Detector { family: ProviderFamily::Deepseek, tokens: &["deepseek"], hostnames: &["api.deepseek.com"] },
    Detector { family: ProviderFamily::Xai, tokens: &["xai", "x-ai"], hostnames: &["api.x.ai", "x.ai"] },
    Detector { family: ProviderFamily::Anthropic, tokens: &["anthropic", "claude"], hostnames: &["api.anthropic.com"] },
    Detector {
        family: ProviderFamily::Gemini,
        tokens: &["gemini", "google", "imagen", "nano-banana"],
        hostnames: &["generativelanguage.googleapis.com"],
    },
    Detector { family: ProviderFamily::Openai, tokens: &["openai"], hostnames: &["api.openai.com", "openai.com"] },
];

pub fn resolve_provider_family<I: Into<ProviderIdentityInput>>(input: I) -> ProviderFamily {
    resolve_fields(&input.into())
}

fn resolve_fields(fields: &ProviderIdentityInput) -> ProviderFamily {
    let values: Vec<&str> =
        [fields.id.as_str(), fields.provider.as_str(), fields.type_.as_str()].into_iter().filter(|v| !v.is_empty()).collect();
    for detector in PROVIDER_FAMILY_DETECTORS {
        if detector.tokens.iter().any(|token| values.iter().any(|v| v.contains(token))) {
            return detector.family;
        }
        if !fields.provider_url.is_empty()
            && detector.hostnames.iter().any(|h| url_has_expected_hostname(Some(&fields.provider_url), &[h]))
        {
            return detector.family;
        }
    }
    ProviderFamily::Unknown
}

pub fn is_google_family_provider<I: Into<ProviderIdentityInput>>(input: I) -> bool {
    resolve_provider_family(input) == ProviderFamily::Gemini
}

pub fn is_open_ai_native_provider<I: Into<ProviderIdentityInput>>(input: I) -> bool {
    resolve_provider_family(input) == ProviderFamily::Openai
}

pub fn is_open_router_provider<I: Into<ProviderIdentityInput>>(input: I) -> bool {
    resolve_provider_family(input) == ProviderFamily::Openrouter
}

pub fn is_xai_provider<I: Into<ProviderIdentityInput>>(input: I) -> bool {
    resolve_provider_family(input) == ProviderFamily::Xai
}

/// Family name, or for unknown providers the id up to its first `-` (or the whole id).
pub fn normalize_provider_family_key<I: Into<ProviderIdentityInput>>(input: I) -> String {
    let fields = input.into();
    let family = resolve_fields(&fields);
    if family != ProviderFamily::Unknown {
        return family.as_str().to_string();
    }
    match fields.id.find('-') {
        Some(i) if i > 0 => fields.id[..i].to_string(),
        _ => fields.id,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Expected values produced by running providerIdentity.ts with bun on the same inputs.
    #[test]
    fn matches_typescript_outputs() {
        let cases: Vec<(Value, &str, &str)> = vec![
            (json!("openai-1"), "openai", "openai"),
            (json!("  OpenRouter-Main "), "openrouter", "openrouter"),
            (json!("gemini-pro-key"), "gemini", "gemini"),
            (json!("google-vertex"), "gemini", "gemini"),
            (json!("nano-banana-1"), "gemini", "gemini"),
            (json!("claude-proxy"), "anthropic", "anthropic"),
            (json!("x-ai-grok"), "xai", "xai"),
            (json!("mock-openai"), "mock", "mock"),
            (json!("together-1"), "unknown", "together"),
            (json!("-weird"), "unknown", "-weird"),
            (json!(""), "unknown", ""),
            (json!({"id": "custom-1", "provider_url": "https://api.openai.com/v1"}), "openai", "openai"),
            (json!({"id": "custom-2", "url": "https://openrouter.ai/api/v1"}), "openrouter", "openrouter"),
            (json!({"id": "custom-3", "provider_url": null, "url": "https://api.x.ai/v1"}), "xai", "xai"),
            (json!({"id": "custom-4", "provider_url": "", "url": "https://api.x.ai/v1"}), "unknown", "custom"),
            (json!({"id": "c5", "provider_url": "https://evil-openai.com.attacker.io"}), "unknown", "c5"),
            (json!({"id": "c6", "type": "DeepSeek"}), "deepseek", "deepseek"),
            (json!({"id": "c7", "provider": "anthropic"}), "anthropic", "anthropic"),
            (json!({"id": "c8", "provider_url": "https://generativelanguage.googleapis.com"}), "gemini", "gemini"),
            (json!({"id": 123}), "unknown", "123"),
        ];
        for (input, family, key) in cases {
            assert_eq!(resolve_provider_family(&input).as_str(), family, "family {input}");
            assert_eq!(normalize_provider_family_key(&input), key, "key {input}");
        }
        assert!(is_google_family_provider("imagen-3"));
        assert!(is_open_ai_native_provider("openai"));
        assert!(is_open_router_provider("openrouter"));
        assert!(is_xai_provider("xai"));
    }
}
