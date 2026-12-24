//! Port of `apps/api/modules/validators.ts`.
//!
//! The TS code compiled JSON schemas with Ajv (`allErrors: true`). This port evaluates the
//! same six schemas with a small purpose-built validator that reproduces Ajv's error
//! output (instance paths, messages and order: type, then `enum`/`anyOf`/`allOf`, then
//! number, string and object keywords), so `formatAjvErrors` yields identical strings.
//!
//! Usage mirrors `if (!validateX(payload)) formatAjvErrors(validateX.errors)`:
//! `if let Err(errors) = validate_x(&payload) { format_ajv_errors(Some(&errors)) }`.
//!
//! Fixes: none needed.

// `!(a > b)` comparisons are deliberate: they treat NaN like the JS original.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// `AdminProviderPayload`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AdminProviderPayload {
    pub provider_id: String,
    pub provider_base_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
}

/// `AdminGenerateKeyPayload`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AdminGenerateKeyPayload {
    pub user_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
}

/// `AdminKeyIngestPayload`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AdminKeyIngestPayload {
    pub key: String,
    pub provider: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<i64>,
}

/// `AdminApiKeySelector`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct AdminApiKeySelector {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
}

/// `AdminApiKeyUpdatePayload` / `AdminApiKeyRotatePayload`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct AdminApiKeyUpdatePayload {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
}

pub type AdminApiKeyRotatePayload = AdminApiKeyUpdatePayload;

/// One Ajv-style validation error.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ValidationError {
    pub instance_path: String,
    pub keyword: &'static str,
    pub message: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ty {
    Object,
    String,
    Integer,
    Null,
}

impl Ty {
    fn name(self) -> &'static str {
        match self {
            Ty::Object => "object",
            Ty::String => "string",
            Ty::Integer => "integer",
            Ty::Null => "null",
        }
    }

    fn matches(self, v: &Value) -> bool {
        match self {
            Ty::Object => v.is_object(),
            Ty::String => v.is_string(),
            Ty::Null => v.is_null(),
            Ty::Integer => v
                .as_f64()
                .map(|f| f.is_finite() && f.fract() == 0.0)
                .unwrap_or(false),
        }
    }
}

#[derive(Default)]
struct Schema {
    ty: Option<Ty>,
    enum_values: Option<&'static [&'static str]>,
    any_of: Vec<Schema>,
    all_of: Vec<Schema>,
    maximum: Option<f64>,
    minimum: Option<f64>,
    max_length: Option<usize>,
    min_length: Option<usize>,
    pattern: Option<(&'static str, Regex)>,
    required: &'static [&'static str],
    no_additional_properties: bool,
    properties: Vec<(&'static str, Schema)>,
}

fn string_schema(min_length: usize) -> Schema {
    Schema {
        ty: Some(Ty::String),
        min_length: Some(min_length),
        ..Default::default()
    }
}

fn role_schema() -> Schema {
    Schema {
        ty: Some(Ty::String),
        enum_values: Some(&["admin", "user"]),
        ..Default::default()
    }
}

fn required(props: &'static [&'static str]) -> Schema {
    Schema {
        required: props,
        ..Default::default()
    }
}

fn fmt_num(n: f64) -> String {
    crate::support::js::js_number_to_string(n)
}

impl Schema {
    fn validate(&self, data: &Value, path: &str, errors: &mut Vec<ValidationError>) {
        let push = |keyword: &'static str, message: String, errors: &mut Vec<ValidationError>| {
            errors.push(ValidationError {
                instance_path: path.to_string(),
                keyword,
                message,
            });
        };
        if let Some(ty) = self.ty {
            if !ty.matches(data) {
                push("type", format!("must be {}", ty.name()), errors);
            }
        }
        // Keywords that apply to every data type.
        if let Some(values) = self.enum_values {
            let ok = data.as_str().map(|s| values.contains(&s)).unwrap_or(false);
            if !ok {
                push(
                    "enum",
                    "must be equal to one of the allowed values".into(),
                    errors,
                );
            }
        }
        if !self.any_of.is_empty() {
            let before = errors.len();
            let mut valid = false;
            for sub in &self.any_of {
                let count = errors.len();
                sub.validate(data, path, errors);
                if errors.len() == count {
                    valid = true;
                    break;
                }
            }
            if valid {
                errors.truncate(before);
            } else {
                push("anyOf", "must match a schema in anyOf".into(), errors);
            }
        }
        for sub in &self.all_of {
            sub.validate(data, path, errors);
        }
        // Number keywords.
        if let Some(n) = data.as_f64().filter(|_| data.is_number()) {
            if let Some(max) = self.maximum {
                if !(n <= max) {
                    push("maximum", format!("must be <= {}", fmt_num(max)), errors);
                }
            }
            if let Some(min) = self.minimum {
                if !(n >= min) {
                    push("minimum", format!("must be >= {}", fmt_num(min)), errors);
                }
            }
        }
        // String keywords (lengths count code points like Ajv's ucs2length).
        if let Some(s) = data.as_str() {
            let len = s.chars().count();
            if let Some(max) = self.max_length {
                if len > max {
                    push(
                        "maxLength",
                        format!("must NOT have more than {max} characters"),
                        errors,
                    );
                }
            }
            if let Some(min) = self.min_length {
                if len < min {
                    push(
                        "minLength",
                        format!("must NOT have fewer than {min} characters"),
                        errors,
                    );
                }
            }
            if let Some((source, re)) = &self.pattern {
                if !re.is_match(s) {
                    push(
                        "pattern",
                        format!("must match pattern \"{source}\""),
                        errors,
                    );
                }
            }
        }
        // Object keywords.
        if let Some(obj) = data.as_object() {
            for prop in self.required {
                if !obj.contains_key(*prop) {
                    push(
                        "required",
                        format!("must have required property '{prop}'"),
                        errors,
                    );
                }
            }
            if self.no_additional_properties {
                for key in obj.keys() {
                    if !self.properties.iter().any(|(name, _)| name == key) {
                        push(
                            "additionalProperties",
                            "must NOT have additional properties".into(),
                            errors,
                        );
                    }
                }
            }
            for (name, sub) in &self.properties {
                if let Some(value) = obj.get(*name) {
                    sub.validate(value, &format!("{path}/{}", escape_pointer(name)), errors);
                }
            }
        }
    }
}

fn escape_pointer(segment: &str) -> String {
    segment.replace('~', "~0").replace('/', "~1")
}

/// A compiled schema (`ajv.compile(...)`).
pub struct Validator {
    schema: Schema,
}

impl Validator {
    /// Returns `Ok(())` when valid, else every error (Ajv `allErrors`).
    pub fn validate(&self, data: &Value) -> Result<(), Vec<ValidationError>> {
        let mut errors = Vec::new();
        self.schema.validate(data, "", &mut errors);
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    pub fn is_valid(&self, data: &Value) -> bool {
        self.validate(data).is_ok()
    }
}

pub static ADMIN_PROVIDER_PAYLOAD: Lazy<Validator> = Lazy::new(|| Validator {
    schema: Schema {
        ty: Some(Ty::Object),
        no_additional_properties: true,
        required: &["providerId", "providerBaseUrl"],
        properties: vec![
            ("providerId", string_schema(1)),
            ("providerBaseUrl", string_schema(1)),
            (
                "apiKey",
                Schema {
                    any_of: vec![
                        Schema {
                            ty: Some(Ty::String),
                            ..Default::default()
                        },
                        Schema {
                            ty: Some(Ty::Null),
                            ..Default::default()
                        },
                    ],
                    ..Default::default()
                },
            ),
        ],
        ..Default::default()
    },
});

pub static ADMIN_GENERATE_KEY_PAYLOAD: Lazy<Validator> = Lazy::new(|| Validator {
    schema: Schema {
        ty: Some(Ty::Object),
        no_additional_properties: true,
        required: &["userId"],
        properties: vec![
            ("userId", string_schema(1)),
            ("tier", string_schema(1)),
            ("role", role_schema()),
        ],
        ..Default::default()
    },
});

const PROVIDER_PATTERN: &str = "^[a-z0-9][a-z0-9_-]{1,31}$";

pub static ADMIN_KEY_INGEST_PAYLOAD: Lazy<Validator> = Lazy::new(|| Validator {
    schema: Schema {
        ty: Some(Ty::Object),
        no_additional_properties: true,
        required: &["key", "provider"],
        properties: vec![
            (
                "key",
                Schema {
                    ty: Some(Ty::String),
                    min_length: Some(8),
                    max_length: Some(512),
                    ..Default::default()
                },
            ),
            (
                "provider",
                Schema {
                    ty: Some(Ty::String),
                    min_length: Some(2),
                    max_length: Some(32),
                    pattern: Some((
                        PROVIDER_PATTERN,
                        Regex::new(PROVIDER_PATTERN).expect("regex"),
                    )),
                    ..Default::default()
                },
            ),
            (
                "tier",
                Schema {
                    any_of: vec![
                        Schema {
                            ty: Some(Ty::Integer),
                            minimum: Some(0.0),
                            maximum: Some(100.0),
                            ..Default::default()
                        },
                        Schema {
                            ty: Some(Ty::Null),
                            ..Default::default()
                        },
                    ],
                    ..Default::default()
                },
            ),
        ],
        ..Default::default()
    },
});

fn selector_properties(with_role_tier: bool) -> Vec<(&'static str, Schema)> {
    let mut props = vec![("userId", string_schema(1)), ("apiKey", string_schema(8))];
    if with_role_tier {
        props.push(("role", role_schema()));
        props.push(("tier", string_schema(1)));
    }
    props
}

fn user_or_key() -> Vec<Schema> {
    vec![required(&["userId"]), required(&["apiKey"])]
}

pub static ADMIN_API_KEY_SELECTOR: Lazy<Validator> = Lazy::new(|| Validator {
    schema: Schema {
        ty: Some(Ty::Object),
        no_additional_properties: true,
        properties: selector_properties(false),
        any_of: user_or_key(),
        ..Default::default()
    },
});

pub static ADMIN_API_KEY_UPDATE_PAYLOAD: Lazy<Validator> = Lazy::new(|| Validator {
    schema: Schema {
        ty: Some(Ty::Object),
        no_additional_properties: true,
        properties: selector_properties(true),
        all_of: vec![
            Schema {
                any_of: user_or_key(),
                ..Default::default()
            },
            Schema {
                any_of: vec![required(&["role"]), required(&["tier"])],
                ..Default::default()
            },
        ],
        ..Default::default()
    },
});

pub static ADMIN_API_KEY_ROTATE_PAYLOAD: Lazy<Validator> = Lazy::new(|| Validator {
    schema: Schema {
        ty: Some(Ty::Object),
        no_additional_properties: true,
        properties: selector_properties(true),
        any_of: user_or_key(),
        ..Default::default()
    },
});

/// `validateAdminProviderPayload(payload)`.
pub fn validate_admin_provider_payload(data: &Value) -> Result<(), Vec<ValidationError>> {
    ADMIN_PROVIDER_PAYLOAD.validate(data)
}

/// `validateAdminGenerateKeyPayload(payload)`.
pub fn validate_admin_generate_key_payload(data: &Value) -> Result<(), Vec<ValidationError>> {
    ADMIN_GENERATE_KEY_PAYLOAD.validate(data)
}

/// `validateAdminKeyIngestPayload(payload)`.
pub fn validate_admin_key_ingest_payload(data: &Value) -> Result<(), Vec<ValidationError>> {
    ADMIN_KEY_INGEST_PAYLOAD.validate(data)
}

/// `validateAdminApiKeySelector(payload)`.
pub fn validate_admin_api_key_selector(data: &Value) -> Result<(), Vec<ValidationError>> {
    ADMIN_API_KEY_SELECTOR.validate(data)
}

/// `validateAdminApiKeyUpdatePayload(payload)`.
pub fn validate_admin_api_key_update_payload(data: &Value) -> Result<(), Vec<ValidationError>> {
    ADMIN_API_KEY_UPDATE_PAYLOAD.validate(data)
}

/// `validateAdminApiKeyRotatePayload(payload)`.
pub fn validate_admin_api_key_rotate_payload(data: &Value) -> Result<(), Vec<ValidationError>> {
    ADMIN_API_KEY_ROTATE_PAYLOAD.validate(data)
}

/// `formatAjvErrors(errors)`: `"<instancePath or /> <message>"` per error.
pub fn format_ajv_errors(errors: Option<&[ValidationError]>) -> Vec<String> {
    let Some(errors) = errors else {
        return Vec::new();
    };
    errors
        .iter()
        .map(|e| {
            let path = if e.instance_path.is_empty() {
                "/"
            } else {
                e.instance_path.as_str()
            };
            let message = if e.message.is_empty() {
                "Invalid value"
            } else {
                e.message.as_str()
            };
            format!("{path} {message}").trim().to_string()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fmt(r: Result<(), Vec<ValidationError>>) -> (bool, Vec<String>) {
        match r {
            Ok(()) => (true, vec![]),
            Err(e) => (false, format_ajv_errors(Some(&e))),
        }
    }

    // Every expected list below was produced by the TS original (Ajv 8.20) under bun.
    #[test]
    fn provider_payload() {
        assert_eq!(
            fmt(validate_admin_provider_payload(
                &json!({"providerId":"a","providerBaseUrl":"b"})
            )),
            (true, vec![])
        );
        assert_eq!(
            fmt(validate_admin_provider_payload(&json!({}))).1,
            vec![
                "/ must have required property 'providerId'",
                "/ must have required property 'providerBaseUrl'"
            ]
        );
        assert_eq!(
            fmt(validate_admin_provider_payload(
                &json!({"providerId":"","providerBaseUrl":5,"apiKey":3,"extra":1,"z":2})
            ))
            .1,
            vec![
                "/ must NOT have additional properties",
                "/ must NOT have additional properties",
                "/providerId must NOT have fewer than 1 characters",
                "/providerBaseUrl must be string",
                "/apiKey must be string",
                "/apiKey must be null",
                "/apiKey must match a schema in anyOf"
            ]
        );
        for v in [json!([]), json!(null), json!("x")] {
            assert_eq!(
                fmt(validate_admin_provider_payload(&v)).1,
                vec!["/ must be object"]
            );
        }
        assert!(validate_admin_provider_payload(
            &json!({"providerId":"a","providerBaseUrl":"b","apiKey":null})
        )
        .is_ok());
    }

    #[test]
    fn generate_key() {
        assert!(validate_admin_generate_key_payload(&json!({"userId":"u"})).is_ok());
        assert_eq!(
            fmt(validate_admin_generate_key_payload(
                &json!({"userId":"u","role":"x","tier":""})
            ))
            .1,
            vec![
                "/tier must NOT have fewer than 1 characters",
                "/role must be equal to one of the allowed values"
            ]
        );
        assert_eq!(
            fmt(validate_admin_generate_key_payload(&json!({"role":5}))).1,
            vec![
                "/ must have required property 'userId'",
                "/role must be string",
                "/role must be equal to one of the allowed values"
            ]
        );
        assert_eq!(
            fmt(validate_admin_generate_key_payload(
                &json!({"userId":1,"tier":2,"role":null})
            ))
            .1,
            vec![
                "/userId must be string",
                "/tier must be string",
                "/role must be string",
                "/role must be equal to one of the allowed values"
            ]
        );
        assert_eq!(
            fmt(validate_admin_generate_key_payload(&json!({"x":1,"y":2}))).1,
            vec![
                "/ must have required property 'userId'",
                "/ must NOT have additional properties",
                "/ must NOT have additional properties"
            ]
        );
    }

    #[test]
    fn key_ingest() {
        assert!(
            validate_admin_key_ingest_payload(&json!({"key":"12345678","provider":"openai"}))
                .is_ok()
        );
        assert_eq!(
            fmt(validate_admin_key_ingest_payload(
                &json!({"key":"short","provider":"A","tier":101})
            ))
            .1,
            vec![
                "/key must NOT have fewer than 8 characters",
                "/provider must NOT have fewer than 2 characters",
                "/provider must match pattern \"^[a-z0-9][a-z0-9_-]{1,31}$\"",
                "/tier must be <= 100",
                "/tier must be null",
                "/tier must match a schema in anyOf"
            ]
        );
        assert_eq!(
            fmt(validate_admin_key_ingest_payload(
                &json!({"key":"12345678","provider":"ok","tier":1.5})
            ))
            .1,
            vec![
                "/tier must be integer",
                "/tier must be null",
                "/tier must match a schema in anyOf"
            ]
        );
        assert_eq!(
            fmt(validate_admin_key_ingest_payload(
                &json!({"key":"12345678","provider":"ok","tier":-1})
            ))
            .1,
            vec![
                "/tier must be >= 0",
                "/tier must be null",
                "/tier must match a schema in anyOf"
            ]
        );
        assert_eq!(
            fmt(validate_admin_key_ingest_payload(
                &json!({"key":"x".repeat(600),"provider":"o"})
            ))
            .1,
            vec![
                "/key must NOT have more than 512 characters",
                "/provider must NOT have fewer than 2 characters",
                "/provider must match pattern \"^[a-z0-9][a-z0-9_-]{1,31}$\""
            ]
        );
        assert_eq!(
            fmt(validate_admin_key_ingest_payload(
                &json!({"key":5,"provider":"abcdefghijklmnopqrstuvwxyz0123456789"})
            ))
            .1,
            vec![
                "/key must be string",
                "/provider must NOT have more than 32 characters",
                "/provider must match pattern \"^[a-z0-9][a-z0-9_-]{1,31}$\""
            ]
        );
        assert_eq!(
            fmt(validate_admin_key_ingest_payload(
                &json!({"key":"12345678","provider":"ok","tier":"3"})
            ))
            .1,
            vec![
                "/tier must be integer",
                "/tier must be null",
                "/tier must match a schema in anyOf"
            ]
        );
        assert!(validate_admin_key_ingest_payload(
            &json!({"tier":5.0,"key":"abcdefgh","provider":"ab"})
        )
        .is_ok());
        assert!(validate_admin_key_ingest_payload(
            &json!({"key":"😀😀😀😀😀😀😀😀","provider":"ab"})
        )
        .is_ok());
        assert!(
            validate_admin_key_ingest_payload(&json!({"key":"abcdefgh","provider":"a-"})).is_ok()
        );
    }

    #[test]
    fn selectors() {
        assert!(validate_admin_api_key_selector(&json!({"userId":"u"})).is_ok());
        assert_eq!(
            fmt(validate_admin_api_key_selector(&json!({}))).1,
            vec![
                "/ must have required property 'userId'",
                "/ must have required property 'apiKey'",
                "/ must match a schema in anyOf"
            ]
        );
        assert_eq!(
            fmt(validate_admin_api_key_selector(&json!({"apiKey":"short"}))).1,
            vec!["/apiKey must NOT have fewer than 8 characters"]
        );
        assert_eq!(
            fmt(validate_admin_api_key_selector(
                &json!({"userId":"","foo":1})
            ))
            .1,
            vec![
                "/ must NOT have additional properties",
                "/userId must NOT have fewer than 1 characters"
            ]
        );
        assert_eq!(
            fmt(validate_admin_api_key_selector(&json!(5))).1,
            vec!["/ must be object"]
        );
        assert_eq!(
            fmt(validate_admin_api_key_selector(&json!({"foo":1}))).1,
            vec![
                "/ must have required property 'userId'",
                "/ must have required property 'apiKey'",
                "/ must match a schema in anyOf",
                "/ must NOT have additional properties"
            ]
        );
        assert_eq!(
            fmt(validate_admin_api_key_selector(
                &json!({"foo":1,"userId":5})
            ))
            .1,
            vec![
                "/ must NOT have additional properties",
                "/userId must be string"
            ]
        );
    }

    #[test]
    fn update_and_rotate() {
        assert!(
            validate_admin_api_key_update_payload(&json!({"userId":"u","role":"admin"})).is_ok()
        );
        assert_eq!(
            fmt(validate_admin_api_key_update_payload(&json!({}))).1,
            vec![
                "/ must have required property 'userId'",
                "/ must have required property 'apiKey'",
                "/ must match a schema in anyOf",
                "/ must have required property 'role'",
                "/ must have required property 'tier'",
                "/ must match a schema in anyOf"
            ]
        );
        assert_eq!(
            fmt(validate_admin_api_key_update_payload(
                &json!({"apiKey":"12345678","tier":"","extra":1})
            ))
            .1,
            vec![
                "/ must NOT have additional properties",
                "/tier must NOT have fewer than 1 characters"
            ]
        );
        assert_eq!(
            fmt(validate_admin_api_key_update_payload(
                &json!({"foo":1,"userId":3})
            ))
            .1,
            vec![
                "/ must have required property 'role'",
                "/ must have required property 'tier'",
                "/ must match a schema in anyOf",
                "/ must NOT have additional properties",
                "/userId must be string"
            ]
        );
        assert_eq!(
            fmt(validate_admin_api_key_update_payload(
                &json!({"role":"x","bar":2})
            ))
            .1,
            vec![
                "/ must have required property 'userId'",
                "/ must have required property 'apiKey'",
                "/ must match a schema in anyOf",
                "/ must NOT have additional properties",
                "/role must be equal to one of the allowed values"
            ]
        );
        assert!(validate_admin_api_key_rotate_payload(&json!({"userId":"u"})).is_ok());
        assert_eq!(
            fmt(validate_admin_api_key_rotate_payload(
                &json!({"apiKey":"1234","role":"bad","x":1})
            ))
            .1,
            vec![
                "/ must NOT have additional properties",
                "/apiKey must NOT have fewer than 8 characters",
                "/role must be equal to one of the allowed values"
            ]
        );
        assert_eq!(format_ajv_errors(None), Vec::<String>::new());
    }
}
