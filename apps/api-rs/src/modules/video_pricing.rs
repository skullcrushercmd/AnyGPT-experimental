//! Port of `apps/api/modules/videoPricing.ts`.
//!
//! Per-second pricing for Sora and Veo video models (with the 80% special discount
//! applied), request-driven resolution / audio-variant detection and the pricing
//! metadata block published in the models list.
//!
//! Fixes: none needed. Whole numbers are emitted as JSON integers so the metadata
//! serialises exactly like the JS objects (`8`, not `8.0`).

// `!(a > b)` comparisons are deliberate: they treat NaN like the JS original.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use serde_json::{Map, Value};

use crate::support::js::{js_round, js_string, truthy};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VeoAudioVariant {
    WithAudio,
    WithoutAudio,
}

impl VeoAudioVariant {
    pub fn as_str(&self) -> &'static str {
        match self {
            VeoAudioVariant::WithAudio => "with_audio",
            VeoAudioVariant::WithoutAudio => "without_audio",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VeoVideoResolution {
    R720p,
    R1080p,
    R4k,
}

impl VeoVideoResolution {
    pub fn as_str(&self) -> &'static str {
        match self {
            VeoVideoResolution::R720p => "720p",
            VeoVideoResolution::R1080p => "1080p",
            VeoVideoResolution::R4k => "4k",
        }
    }
}

struct VariantSpec {
    default_per_second: f64,
    /// In insertion order: 720p, 1080p, 4k (when present).
    resolutions: &'static [(VeoVideoResolution, f64)],
}

struct VeoModelSpec {
    default_variant: VeoAudioVariant,
    with_audio: VariantSpec,
    without_audio: VariantSpec,
    default_duration_seconds: Option<f64>,
}

impl VeoModelSpec {
    fn variant(&self, v: VeoAudioVariant) -> &VariantSpec {
        match v {
            VeoAudioVariant::WithAudio => &self.with_audio,
            VeoAudioVariant::WithoutAudio => &self.without_audio,
        }
    }
}

struct SoraSpec {
    default_per_second: f64,
    default_duration_seconds: f64,
}

const VIDEO_SPECIAL_DISCOUNT_FACTOR: f64 = 0.20;
const SORA_DEFAULT_SECONDS: f64 = 4.0;
const VEO_DEFAULT_SECONDS: f64 = 8.0;

const SORA_2: SoraSpec = SoraSpec {
    default_per_second: 0.10,
    default_duration_seconds: SORA_DEFAULT_SECONDS,
};
const SORA_2_PRO: SoraSpec = SoraSpec {
    default_per_second: 0.20,
    default_duration_seconds: SORA_DEFAULT_SECONDS,
};

use VeoAudioVariant::{WithAudio, WithoutAudio};
use VeoVideoResolution::{R1080p, R4k, R720p};

const FAST_WITH_AUDIO: VariantSpec = VariantSpec {
    default_per_second: 0.10,
    resolutions: &[(R720p, 0.10), (R1080p, 0.12), (R4k, 0.30)],
};
const FAST_WITHOUT_AUDIO: VariantSpec = VariantSpec {
    default_per_second: 0.08,
    resolutions: &[(R720p, 0.08), (R1080p, 0.10), (R4k, 0.25)],
};

static VEO_MODEL_PRICING: &[(&str, VeoModelSpec)] = &[
    (
        "veo-2.0-generate-001",
        VeoModelSpec {
            default_variant: WithoutAudio,
            default_duration_seconds: Some(VEO_DEFAULT_SECONDS),
            with_audio: VariantSpec {
                default_per_second: 0.35,
                resolutions: &[(R720p, 0.35), (R1080p, 0.35)],
            },
            without_audio: VariantSpec {
                default_per_second: 0.35,
                resolutions: &[(R720p, 0.35), (R1080p, 0.35)],
            },
        },
    ),
    (
        "veo-3.0-generate-001",
        VeoModelSpec {
            default_variant: WithAudio,
            default_duration_seconds: Some(VEO_DEFAULT_SECONDS),
            with_audio: VariantSpec {
                default_per_second: 0.40,
                resolutions: &[(R720p, 0.40), (R1080p, 0.40)],
            },
            without_audio: VariantSpec {
                default_per_second: 0.20,
                resolutions: &[(R720p, 0.20), (R1080p, 0.20)],
            },
        },
    ),
    (
        "veo-3.0-fast-generate-001",
        VeoModelSpec {
            default_variant: WithAudio,
            default_duration_seconds: Some(VEO_DEFAULT_SECONDS),
            with_audio: FAST_WITH_AUDIO,
            without_audio: FAST_WITHOUT_AUDIO,
        },
    ),
    (
        "veo-3.1-generate-preview",
        VeoModelSpec {
            default_variant: WithAudio,
            default_duration_seconds: Some(VEO_DEFAULT_SECONDS),
            with_audio: VariantSpec {
                default_per_second: 0.40,
                resolutions: &[(R720p, 0.40), (R1080p, 0.40), (R4k, 0.60)],
            },
            without_audio: VariantSpec {
                default_per_second: 0.20,
                resolutions: &[(R720p, 0.20), (R1080p, 0.20), (R4k, 0.40)],
            },
        },
    ),
    (
        "veo-3.1-fast-generate-preview",
        VeoModelSpec {
            default_variant: WithAudio,
            default_duration_seconds: Some(VEO_DEFAULT_SECONDS),
            with_audio: FAST_WITH_AUDIO,
            without_audio: FAST_WITHOUT_AUDIO,
        },
    ),
    (
        "veo-3.1-lite-generate-preview",
        VeoModelSpec {
            default_variant: WithAudio,
            default_duration_seconds: Some(VEO_DEFAULT_SECONDS),
            with_audio: FAST_WITH_AUDIO,
            without_audio: FAST_WITHOUT_AUDIO,
        },
    ),
];

fn round_to(value: f64, decimals: i32) -> f64 {
    let factor = 10f64.powi(decimals);
    js_round(value * factor) / factor
}

/// JSON number the way JS would print it (integers without `.0`).
fn num(n: f64) -> Value {
    if n.is_finite() && n.fract() == 0.0 && n.abs() < 9.0e15 {
        Value::from(n as i64)
    } else {
        serde_json::Number::from_f64(n)
            .map(Value::Number)
            .unwrap_or(Value::Null)
    }
}

/// `getAliasedFieldValue(source, aliases)`: first own property that is present.
fn aliased<'a>(source: &'a Value, aliases: &[&str]) -> Option<&'a Value> {
    let obj = source.as_object()?;
    aliases.iter().find_map(|a| obj.get(*a))
}

/// `String(value || '')`.
fn js_string_or_empty(value: Option<&Value>) -> String {
    match value {
        Some(v) if truthy(Some(v)) => js_string(v),
        _ => String::new(),
    }
}

fn normalize_video_model_id(model_id: &str) -> String {
    let trimmed = model_id.trim().to_lowercase();
    match trimmed.rfind('/') {
        Some(idx) => trimmed[idx + 1..].to_string(),
        None => trimmed,
    }
}

fn resolve_veo_spec(model_id: &str) -> Option<&'static VeoModelSpec> {
    let normalized = normalize_video_model_id(model_id);
    VEO_MODEL_PRICING
        .iter()
        .find(|(id, _)| *id == normalized)
        .map(|(_, spec)| spec)
}

fn resolve_sora_spec(model_id: &str) -> Option<&'static SoraSpec> {
    match normalize_video_model_id(model_id).as_str() {
        "sora" | "sora-2" | "sora-2l" | "sora-2p" => Some(&SORA_2),
        "sora-2-pro" | "sora-2l-pro" | "sora-2p-pro" => Some(&SORA_2_PRO),
        _ => None,
    }
}

/// `resolveVideoDefaultDurationSeconds(modelId)`.
pub fn resolve_video_default_duration_seconds(model_id: &str) -> Option<f64> {
    if let Some(sora) = resolve_sora_spec(model_id) {
        return Some(sora.default_duration_seconds);
    }
    resolve_veo_spec(model_id)
        .and_then(|s| s.default_duration_seconds)
        .filter(|d| *d > 0.0)
}

fn is_always_on_audio_veo_model(model_id: &str) -> bool {
    matches!(
        normalize_video_model_id(model_id).as_str(),
        "veo-3.0-generate-001"
            | "veo-3.0-fast-generate-001"
            | "veo-3.1-generate-preview"
            | "veo-3.1-fast-generate-preview"
    )
}

fn normalize_resolution_value(value: Option<&Value>) -> Option<VeoVideoResolution> {
    match js_string_or_empty(value).trim().to_lowercase().as_str() {
        "720p" => Some(R720p),
        "1080p" => Some(R1080p),
        "4k" => Some(R4k),
        _ => None,
    }
}

fn normalize_resolution_from_size(value: Option<&Value>) -> Option<VeoVideoResolution> {
    match js_string_or_empty(value).trim().to_lowercase().as_str() {
        "1280x720" | "720x1280" => Some(R720p),
        "1920x1080" | "1080x1920" => Some(R1080p),
        "3840x2160" | "2160x3840" => Some(R4k),
        _ => None,
    }
}

/// `resolveVeoRequestedResolution(modelId, requestBody)`: `resolution`, else `size`.
pub fn resolve_veo_requested_resolution(
    model_id: &str,
    request_body: &Value,
) -> Option<VeoVideoResolution> {
    resolve_veo_spec(model_id)?;
    normalize_resolution_value(aliased(request_body, &["resolution"]))
        .or_else(|| normalize_resolution_from_size(aliased(request_body, &["size"])))
}

fn normalize_variant_token(value: Option<&Value>) -> Option<VeoAudioVariant> {
    if let Some(Value::Bool(b)) = value {
        return Some(if *b { WithAudio } else { WithoutAudio });
    }
    let lowered = js_string_or_empty(value).trim().to_lowercase();
    // `.replace(/[\s-]+/g, '_')`
    let mut normalized = String::with_capacity(lowered.len());
    let mut in_run = false;
    for ch in lowered.chars() {
        if ch.is_whitespace() || ch == '-' {
            if !in_run {
                normalized.push('_');
                in_run = true;
            }
        } else {
            normalized.push(ch);
            in_run = false;
        }
    }
    match normalized.as_str() {
        "" => None,
        "with_audio" | "audio" | "withaudio" | "audio_on" | "audio_enabled" | "enabled"
        | "true" => Some(WithAudio),
        "without_audio" | "no_audio" | "withoutaudio" | "mute" | "muted" | "silent"
        | "audio_off" | "audio_disabled" | "disabled" | "false" => Some(WithoutAudio),
        _ => None,
    }
}

fn bool_variant(
    value: Option<&Value>,
    true_variant: VeoAudioVariant,
    false_variant: VeoAudioVariant,
) -> Option<VeoAudioVariant> {
    match value {
        Some(Value::Bool(b)) => Some(if *b { true_variant } else { false_variant }),
        _ => None,
    }
}

/// `resolveVeoRequestedAudioVariant(modelId, requestBody)`.
pub fn resolve_veo_requested_audio_variant(
    model_id: &str,
    request_body: &Value,
) -> Option<VeoAudioVariant> {
    let spec = resolve_veo_spec(model_id)?;
    if is_always_on_audio_veo_model(model_id) {
        return Some(spec.default_variant);
    }
    for field in [
        "model_variant",
        "modelVariant",
        "variant",
        "video_variant",
        "videoVariant",
        "audio_variant",
        "audioVariant",
    ] {
        if let Some(v) = normalize_variant_token(aliased(request_body, &[field])) {
            return Some(v);
        }
    }
    let explicit_enabled = aliased(
        request_body,
        &[
            "generateAudio",
            "generate_audio",
            "with_audio",
            "withAudio",
            "includeAudio",
            "include_audio",
            "audioEnabled",
            "audio_enabled",
        ],
    );
    if let Some(v) = bool_variant(explicit_enabled, WithAudio, WithoutAudio) {
        return Some(v);
    }
    let explicit_no_audio = aliased(
        request_body,
        &["without_audio", "withoutAudio", "mute", "muted"],
    );
    if let Some(v) = bool_variant(explicit_no_audio, WithoutAudio, WithAudio) {
        return Some(v);
    }
    let audio_field = aliased(request_body, &["audio"]);
    if let Some(v) = bool_variant(audio_field, WithAudio, WithoutAudio) {
        return Some(v);
    }
    if let Some(audio) = audio_field.filter(|a| a.is_object() || a.is_array()) {
        let nested = aliased(audio, &["enabled", "generateAudio", "generate_audio"]);
        if let Some(v) = bool_variant(nested, WithAudio, WithoutAudio) {
            return Some(v);
        }
    }
    None
}

fn resolve_variant_per_second(
    spec: &VeoModelSpec,
    variant: VeoAudioVariant,
    resolution: Option<VeoVideoResolution>,
) -> f64 {
    let v = spec.variant(variant);
    if let Some(r) = resolution {
        if let Some((_, price)) = v.resolutions.iter().find(|(res, _)| *res == r) {
            return *price;
        }
    }
    v.default_per_second
}

/// `resolveVideoPricingUnitRateOverride(modelId, requestBody)`: discounted per-second
/// price for the request, or None for non-video models.
pub fn resolve_video_pricing_unit_rate_override(
    model_id: &str,
    request_body: &Value,
) -> Option<f64> {
    if let Some(sora) = resolve_sora_spec(model_id) {
        return Some(round_to(
            sora.default_per_second * VIDEO_SPECIAL_DISCOUNT_FACTOR,
            8,
        ));
    }
    let spec = resolve_veo_spec(model_id)?;
    let resolution = resolve_veo_requested_resolution(model_id, request_body);
    let variant =
        resolve_veo_requested_audio_variant(model_id, request_body).unwrap_or(spec.default_variant);
    let base = resolve_variant_per_second(spec, variant, resolution);
    if !(base > 0.0) {
        return None;
    }
    Some(round_to(base * VIDEO_SPECIAL_DISCOUNT_FACTOR, 8))
}

fn build_variant_pricing_descriptor(
    spec: &VeoModelSpec,
    variant: VeoAudioVariant,
) -> Map<String, Value> {
    let v = spec.variant(variant);
    let default_per_second = round_to(v.default_per_second * VIDEO_SPECIAL_DISCOUNT_FACTOR, 8);
    let mut resolutions = Map::new();
    for (res, price) in v.resolutions {
        if !(*price > 0.0) {
            continue;
        }
        let discounted = round_to(price * VIDEO_SPECIAL_DISCOUNT_FACTOR, 8);
        let mut entry = Map::new();
        entry.insert("per_image".into(), num(discounted));
        entry.insert("per_second".into(), num(discounted));
        entry.insert("billing_unit".into(), Value::from("second"));
        resolutions.insert(res.as_str().into(), Value::Object(entry));
    }
    let mut out = Map::new();
    out.insert("per_image".into(), num(default_per_second));
    out.insert("per_second".into(), num(default_per_second));
    out.insert("billing_unit".into(), Value::from("second"));
    if !resolutions.is_empty() {
        out.insert("resolutions".into(), Value::Object(resolutions));
    }
    out
}

/// `buildVideoPricingMetadata(modelId)`: pricing block for the models list.
pub fn build_video_pricing_metadata(model_id: &str) -> Option<Value> {
    if let Some(sora) = resolve_sora_spec(model_id) {
        let per_second = round_to(sora.default_per_second * VIDEO_SPECIAL_DISCOUNT_FACTOR, 8);
        let mut out = Map::new();
        out.insert("billing_unit".into(), Value::from("second"));
        out.insert("per_second".into(), num(per_second));
        out.insert("per_image".into(), num(per_second));
        out.insert(
            "default_duration_seconds".into(),
            num(sora.default_duration_seconds),
        );
        out.insert(
            "default_video_cost".into(),
            num(round_to(per_second * sora.default_duration_seconds, 8)),
        );
        return Some(Value::Object(out));
    }
    let spec = resolve_veo_spec(model_id)?;
    let default_pricing = build_variant_pricing_descriptor(spec, spec.default_variant);
    let per_second = default_pricing
        .get("per_second")
        .cloned()
        .unwrap_or(Value::Null);
    let mut out = Map::new();
    out.insert("billing_unit".into(), Value::from("second"));
    out.insert("per_second".into(), per_second.clone());
    out.insert("per_image".into(), per_second);
    if let Some(d) = spec.default_duration_seconds {
        out.insert("default_duration_seconds".into(), num(d));
    }
    out.insert(
        "default_variant".into(),
        Value::from(spec.default_variant.as_str()),
    );
    let mut variants = Map::new();
    variants.insert(
        "with_audio".into(),
        Value::Object(build_variant_pricing_descriptor(spec, WithAudio)),
    );
    variants.insert(
        "without_audio".into(),
        Value::Object(build_variant_pricing_descriptor(spec, WithoutAudio)),
    );
    out.insert("video_variants".into(), Value::Object(variants));
    Some(Value::Object(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // Expected outputs were produced by the TS original under bun (see report).
    #[test]
    fn durations_and_rates() {
        assert_eq!(
            resolve_video_default_duration_seconds("openai/Sora-2"),
            Some(4.0)
        );
        assert_eq!(
            resolve_video_default_duration_seconds("veo-3.1-generate-preview"),
            Some(8.0)
        );
        assert_eq!(resolve_video_default_duration_seconds("gpt-4o"), None);
        assert_eq!(
            resolve_video_pricing_unit_rate_override("sora-2p-pro", &json!({})),
            Some(0.04)
        );
        assert_eq!(
            resolve_video_pricing_unit_rate_override(
                "veo-3.0-fast-generate-001",
                &json!({"size":"3840x2160"})
            ),
            Some(0.06)
        );
        assert_eq!(
            resolve_video_pricing_unit_rate_override(
                "veo-3.0-fast-generate-001",
                &json!({"resolution":"1080P","generate_audio":false})
            ),
            Some(0.024)
        );
        assert_eq!(
            resolve_video_pricing_unit_rate_override(
                "google/veo-3.1-lite-generate-preview",
                &json!({"variant":"No Audio","resolution":"4k"})
            ),
            Some(0.05)
        );
        assert_eq!(
            resolve_video_pricing_unit_rate_override(
                "veo-3.1-lite-generate-preview",
                &json!({"audio":{"enabled":false}})
            ),
            Some(0.016)
        );
        assert_eq!(
            resolve_video_pricing_unit_rate_override(
                "veo-3.1-lite-generate-preview",
                &json!({"mute":true})
            ),
            Some(0.016)
        );
        assert_eq!(
            resolve_video_pricing_unit_rate_override(
                "veo-2.0-generate-001",
                &json!({"resolution":"4k"})
            ),
            Some(0.07)
        );
        assert_eq!(
            resolve_video_pricing_unit_rate_override("veo-x", &json!({})),
            None
        );
        assert_eq!(
            resolve_veo_requested_audio_variant(
                "veo-3.1-lite-generate-preview",
                &json!({"variant":"  audio-on "})
            ),
            Some(WithAudio)
        );
        assert_eq!(
            resolve_veo_requested_audio_variant(
                "veo-3.1-lite-generate-preview",
                &json!({"variant":"x","audio":true})
            ),
            Some(WithAudio)
        );
        assert_eq!(
            resolve_veo_requested_audio_variant("veo-3.1-lite-generate-preview", &json!({})),
            None
        );
        assert_eq!(
            resolve_veo_requested_audio_variant("veo-3.0-generate-001", &json!({"mute":true})),
            Some(WithAudio)
        );
        assert_eq!(
            resolve_veo_requested_resolution(
                "veo-3.0-generate-001",
                &json!({"resolution":1080,"size":"720x1280"})
            ),
            Some(R720p)
        );
    }

    #[test]
    fn metadata() {
        assert_eq!(
            build_video_pricing_metadata("sora-2").unwrap().to_string(),
            r#"{"billing_unit":"second","per_second":0.02,"per_image":0.02,"default_duration_seconds":4,"default_video_cost":0.08}"#
        );
        assert_eq!(
            build_video_pricing_metadata("veo-3.0-generate-001")
                .unwrap()
                .to_string(),
            r#"{"billing_unit":"second","per_second":0.08,"per_image":0.08,"default_duration_seconds":8,"default_variant":"with_audio","video_variants":{"with_audio":{"per_image":0.08,"per_second":0.08,"billing_unit":"second","resolutions":{"720p":{"per_image":0.08,"per_second":0.08,"billing_unit":"second"},"1080p":{"per_image":0.08,"per_second":0.08,"billing_unit":"second"}}},"without_audio":{"per_image":0.04,"per_second":0.04,"billing_unit":"second","resolutions":{"720p":{"per_image":0.04,"per_second":0.04,"billing_unit":"second"},"1080p":{"per_image":0.04,"per_second":0.04,"billing_unit":"second"}}}}}"#
        );
        assert!(build_video_pricing_metadata("dall-e-3").is_none());
    }
}
