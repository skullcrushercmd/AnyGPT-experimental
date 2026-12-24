//! Native family resolution for `routes/nativeProviders.ts`: the family names and
//! aliases, how a provider maps to a family, and the model-id / sub-path heuristics used
//! by `/native/auto/*`.

use serde_json::Value;

use crate::modules::error_classification::js_trim;
use crate::routes::models::locale_compare;

/// `NativeFamily`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NativeFamily {
    Openai,
    Anthropic,
    Gemini,
    Openrouter,
    Deepseek,
    Xai,
}

impl NativeFamily {
    pub fn as_str(&self) -> &'static str {
        match self {
            NativeFamily::Openai => "openai",
            NativeFamily::Anthropic => "anthropic",
            NativeFamily::Gemini => "gemini",
            NativeFamily::Openrouter => "openrouter",
            NativeFamily::Deepseek => "deepseek",
            NativeFamily::Xai => "xai",
        }
    }

    /// `OPENAI_COMPATIBLE_NATIVE_FAMILIES.has(family)` (also the families with
    /// Responses history support).
    pub fn is_openai_compatible(&self) -> bool {
        matches!(self, NativeFamily::Openai | NativeFamily::Openrouter | NativeFamily::Deepseek | NativeFamily::Xai)
    }
}

/// `canonicalizeNativeFamily(raw)`
pub fn canonicalize_native_family(raw: &str) -> Option<NativeFamily> {
    match js_trim(raw).to_lowercase().as_str() {
        "openai" => Some(NativeFamily::Openai),
        "anthropic" | "claude" => Some(NativeFamily::Anthropic),
        "gemini" | "google" => Some(NativeFamily::Gemini),
        "openrouter" => Some(NativeFamily::Openrouter),
        "deepseek" => Some(NativeFamily::Deepseek),
        "xai" | "x-ai" => Some(NativeFamily::Xai),
        _ => None,
    }
}

/// `isAutoNativeFamilySelector(raw)`: `auto` (or the legacy `mutual`).
pub fn is_auto_native_family_selector(raw: &str) -> bool {
    matches!(js_trim(raw).to_lowercase().as_str(), "auto" | "mutual")
}

/// `normalizeAutoRoutedNativeFamily(family)`: OpenAI-compatible families collapse to
/// `openai` under auto routing.
pub fn normalize_auto_routed_native_family(family: Option<NativeFamily>) -> Option<NativeFamily> {
    family.map(|f| if f.is_openai_compatible() { NativeFamily::Openai } else { f })
}

fn str_field<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

fn resolve_declared_native_family(provider: &Value) -> Option<NativeFamily> {
    for key in ["nativeFamily", "nativeProtocol", "native_family", "native_protocol"] {
        let Some(candidate) = str_field(provider, key) else { continue };
        if js_trim(candidate).is_empty() {
            continue;
        }
        if let Some(f) = canonicalize_native_family(candidate) {
            return Some(f);
        }
    }
    None
}

/// `String(x)` inside a template literal.
pub(crate) fn js_template(v: Option<&Value>) -> String {
    match v {
        None => "undefined".into(),
        Some(v) => crate::support::js::js_string(v),
    }
}

/// `resolveProviderNativeFamily(provider)`: the declared family, else a guess from the
/// provider id and URL (default `openai`).
pub fn resolve_provider_native_family(provider: &Value) -> NativeFamily {
    if let Some(f) = resolve_declared_native_family(provider) {
        return f;
    }
    let haystack = format!("{} {}", js_template(provider.get("id")), js_template(provider.get("provider_url"))).to_lowercase();
    if haystack.contains("openrouter") {
        return NativeFamily::Openrouter;
    }
    if haystack.contains("deepseek") {
        return NativeFamily::Deepseek;
    }
    if haystack.contains("xai") || haystack.contains("x.ai") || haystack.contains("grok") {
        return NativeFamily::Xai;
    }
    if haystack.contains("anthropic") || haystack.contains("claude") {
        return NativeFamily::Anthropic;
    }
    if haystack.contains("gemini") || haystack.contains("google") || haystack.contains("generativelanguage") || haystack.contains("googleapis") {
        return NativeFamily::Gemini;
    }
    NativeFamily::Openai
}

/// `resolveProviderAutoRoutedNativeFamily(provider)`
pub fn resolve_provider_auto_routed_native_family(provider: &Value) -> NativeFamily {
    normalize_auto_routed_native_family(Some(resolve_provider_native_family(provider))).unwrap_or(NativeFamily::Openai)
}

/// `/^<word>([\-._]|$)/`
fn starts_with_token(s: &str, word: &str) -> bool {
    match s.strip_prefix(word) {
        Some(rest) => rest.is_empty() || rest.starts_with(['-', '.', '_']),
        None => false,
    }
}

/// `/^o[1-9]([\-._]|$)/`
fn is_o_series(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 2 && b[0] == b'o' && (b'1'..=b'9').contains(&b[1]) && (b.len() == 2 || matches!(b[2], b'-' | b'.' | b'_'))
}

/// `inferNativeFamilyFromModelHeuristics(modelId)`
pub fn infer_native_family_from_model_heuristics(model_id: &str) -> Option<NativeFamily> {
    let normalized = js_trim(model_id).to_lowercase();
    if normalized.is_empty() {
        return None;
    }
    let no_namespace: &str = if normalized.contains('/') {
        let tail = normalized.rsplit('/').next().unwrap_or("");
        if tail.is_empty() {
            &normalized
        } else {
            tail
        }
    } else {
        &normalized
    };
    let tok = |w: &str| starts_with_token(no_namespace, w);
    if normalized.starts_with("openai/")
        || tok("gpt")
        || is_o_series(no_namespace)
        || tok("omni")
        || tok("text-embedding")
        || tok("whisper")
        || tok("tts")
        || tok("dall-e")
        || tok("gpt-image")
        || tok("sora")
    {
        return Some(NativeFamily::Openai);
    }
    if normalized.starts_with("anthropic/") || normalized.starts_with("claude/") || tok("claude") {
        return Some(NativeFamily::Anthropic);
    }
    if normalized.starts_with("gemini/")
        || normalized.starts_with("google/")
        || normalized.starts_with("imagen/")
        || tok("gemini")
        || tok("imagen")
        || tok("nano-banana")
    {
        return Some(NativeFamily::Gemini);
    }
    if normalized.starts_with("openrouter/") {
        return Some(NativeFamily::Openrouter);
    }
    if normalized.starts_with("deepseek/") || tok("deepseek") {
        return Some(NativeFamily::Deepseek);
    }
    if normalized.starts_with("xai/") || normalized.starts_with("x-ai/") || tok("grok") {
        return Some(NativeFamily::Xai);
    }
    None
}

/// `/^\/(?:v1\/)?<endpoint>(?:\/|$)/` on an already lower-cased path.
fn matches_endpoint(path: &str, endpoint: &str) -> bool {
    let Some(rest) = path.strip_prefix('/') else { return false };
    let check = |s: &str| match s.strip_prefix(endpoint) {
        Some(r) => r.is_empty() || r.starts_with('/'),
        None => false,
    };
    if let Some(after_v1) = rest.strip_prefix("v1/") {
        if check(after_v1) {
            return true;
        }
    }
    check(rest)
}

const OPENAI_SUBPATH_ENDPOINTS: &[&str] = &[
    "responses",
    "chat/completions",
    "completions",
    "embeddings",
    "audio",
    "images",
    "videos",
    "files",
    "uploads",
    "vector_stores",
    "assistants",
    "threads",
    "batches",
    "fine_tuning",
    "moderations",
    "realtime",
];

/// `inferNativeFamilyFromSubpathHeuristics(subpath)`
pub fn infer_native_family_from_subpath_heuristics(subpath: &str) -> Option<NativeFamily> {
    let normalized = js_trim(subpath).to_lowercase();
    if normalized.is_empty() {
        return None;
    }
    let v1_models = normalized.strip_prefix("/v1/models").is_some_and(|r| r.is_empty() || r.starts_with('/'));
    if OPENAI_SUBPATH_ENDPOINTS.iter().any(|e| matches_endpoint(&normalized, e)) || v1_models {
        return Some(NativeFamily::Openai);
    }
    if matches_endpoint(&normalized, "messages") {
        return Some(NativeFamily::Anthropic);
    }
    if normalized.starts_with("/upload/v1beta/files")
        || normalized.starts_with("/v1beta/models/")
        || normalized == "/v1beta/models"
        || normalized.starts_with("/models/")
        || normalized == "/models"
    {
        return Some(NativeFamily::Gemini);
    }
    None
}

/// `/<needle>(?:\/|$)/i` anywhere in `haystack`.
pub(crate) fn contains_path_segment(haystack: &str, needle: &str) -> bool {
    let lower = haystack.to_lowercase();
    let mut from = 0;
    while let Some(pos) = lower[from..].find(needle) {
        let end = from + pos + needle.len();
        let rest = &lower[end..];
        if rest.is_empty() || rest.starts_with('/') {
            return true;
        }
        from = from + pos + 1;
    }
    false
}

/// `isOpenAiResponsesSubpath(subpath)`
pub fn is_openai_responses_subpath(subpath: &str) -> bool {
    contains_path_segment(subpath, "/responses")
}

/// `isOpenAiChatCompletionsSubpath(subpath)`
pub fn is_openai_chat_completions_subpath(subpath: &str) -> bool {
    contains_path_segment(subpath, "/chat/completions")
}

/// `isNativeModelsListSubpath(family, subpath)`
pub fn is_native_models_list_subpath(family: NativeFamily, subpath: &str) -> bool {
    let normalized = js_trim(subpath).to_lowercase();
    if normalized.is_empty() {
        return false;
    }
    if family == NativeFamily::Gemini {
        return normalized == "/models" || normalized == "/v1beta/models";
    }
    normalized == "/models" || normalized == "/v1/models"
}

// ---------------------------------------------------------------------------
// Model id extraction
// ---------------------------------------------------------------------------

/// `extractMultipartBoundary(contentType)`: `/boundary=(?:"([^"]+)"|([^;]+))/i`.
pub fn extract_multipart_boundary(content_type: &str) -> Option<String> {
    let lower = content_type.to_ascii_lowercase();
    let mut from = 0;
    while let Some(pos) = lower[from..].find("boundary=") {
        let start = from + pos + "boundary=".len();
        let rest = &content_type[start..];
        let candidate = if let Some(quoted) = rest.strip_prefix('"') {
            match quoted.find('"') {
                Some(end) if end > 0 => Some(&quoted[..end]),
                // `"` without a closing quote: the unquoted alternative takes it.
                _ => {
                    let end = rest.find(';').unwrap_or(rest.len());
                    (end > 0).then(|| &rest[..end])
                }
            }
        } else {
            let end = rest.find(';').unwrap_or(rest.len());
            (end > 0).then(|| &rest[..end])
        };
        if let Some(c) = candidate {
            let trimmed = js_trim(c);
            return (!trimmed.is_empty()).then(|| trimmed.to_string());
        }
        from = start;
    }
    None
}

/// Split at the first `\r?\n\r?\n` (`part.split(/\r?\n\r?\n/, 2)`).
fn split_blank_line(part: &str) -> (Option<&str>, Option<&str>) {
    let b = part.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let mut j = i;
        if b[j] == b'\r' {
            j += 1;
        }
        if j < b.len() && b[j] == b'\n' {
            let mut k = j + 1;
            if k < b.len() && b[k] == b'\r' {
                k += 1;
            }
            if k < b.len() && b[k] == b'\n' {
                let head = &part[..i];
                let tail_start = k + 1;
                // The second piece ends at the next separator (limit 2 drops the rest).
                let tail = &part[tail_start..];
                let (next_head, _) = split_blank_line_first(tail);
                return (Some(head), Some(next_head));
            }
        }
        i += 1;
    }
    (Some(part), None)
}

fn split_blank_line_first(s: &str) -> (&str, bool) {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let mut j = i;
        if b[j] == b'\r' {
            j += 1;
        }
        if j < b.len() && b[j] == b'\n' {
            let mut k = j + 1;
            if k < b.len() && b[k] == b'\r' {
                k += 1;
            }
            if k < b.len() && b[k] == b'\n' {
                return (&s[..i], true);
            }
        }
        i += 1;
    }
    (s, false)
}

/// `extractMultipartFormField(rawBody, contentType, fieldName)` (latin1 text, like the TS).
pub fn extract_multipart_form_field(raw_body: &[u8], content_type: &str, field_name: &str) -> Option<String> {
    if raw_body.is_empty() || !content_type.to_lowercase().contains("multipart/form-data") {
        return None;
    }
    let boundary = extract_multipart_boundary(content_type)?;
    let raw_text: String = raw_body.iter().map(|b| *b as char).collect();
    let marker = format!("--{boundary}");
    let name_needle = format!("name=\"{}\"", field_name.to_lowercase());
    for part in raw_text.split(marker.as_str()) {
        let (raw_headers, raw_value) = split_blank_line(part);
        let (Some(raw_headers), Some(raw_value)) = (raw_headers, raw_value) else { continue };
        if raw_headers.is_empty() || raw_value.is_empty() {
            continue;
        }
        if !raw_headers.to_lowercase().contains(&name_needle) {
            continue;
        }
        let value = raw_value.strip_suffix("\r\n--").or_else(|| raw_value.strip_suffix("\n--")).unwrap_or(raw_value);
        let trimmed = js_trim(value);
        return (!trimmed.is_empty()).then(|| trimmed.to_string());
    }
    None
}

/// `decodeURIComponent(s)`, or `s` itself when it is malformed.
pub(crate) fn decode_uri_component_or_raw(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() || !bytes[i + 1].is_ascii_hexdigit() || !bytes[i + 2].is_ascii_hexdigit() {
                return s.to_string();
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    match percent_encoding::percent_decode_str(s).decode_utf8() {
        Ok(d) => d.into_owned(),
        Err(_) => s.to_string(),
    }
}

/// The id in `/models/<id>` (optionally followed by `:<method>`):
/// `/\/models\/([^/:?]+)(?::[A-Za-z][A-Za-z0-9]*)?/i`.
fn model_id_from_models_path(subpath: &str) -> Option<String> {
    let lower = subpath.to_ascii_lowercase();
    let mut from = 0;
    while let Some(pos) = lower[from..].find("/models/") {
        let start = from + pos + "/models/".len();
        let rest = &subpath[start..];
        let end = rest.find(['/', ':', '?']).unwrap_or(rest.len());
        if end > 0 {
            return Some(rest[..end].to_string());
        }
        from = from + pos + 1;
    }
    None
}

/// `extractRoutingModelId(parsedBody, subpath, rawBody, contentType)`: `body.model`, the
/// multipart `model` field, or the id in a `/models/{id}` path.
pub fn extract_routing_model_id(parsed_body: Option<&Value>, subpath: &str, raw_body: Option<&[u8]>, content_type: Option<&str>) -> Option<String> {
    if let Some(model) = parsed_body.and_then(|b| b.get("model")).and_then(Value::as_str) {
        let t = js_trim(model);
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    if let (Some(raw), Some(ct)) = (raw_body, content_type) {
        if !ct.is_empty() {
            if let Some(m) = extract_multipart_form_field(raw, ct, "model") {
                return Some(m);
            }
        }
    }
    model_id_from_models_path(subpath).map(|raw| decode_uri_component_or_raw(&raw))
}

// ---------------------------------------------------------------------------
// Provider/model matching
// ---------------------------------------------------------------------------

/// `getProviderModelMatchStrength(provider, modelId)`: 2 exact (or no model), 1 by the
/// id's last `/` segment, 0 none.
pub fn get_provider_model_match_strength(provider: &Value, model_id: Option<&str>) -> u8 {
    let Some(model_id) = model_id.filter(|m| !m.is_empty()) else { return 2 };
    let empty = serde_json::Map::new();
    let models = match provider.get("models") {
        Some(Value::Object(m)) => m,
        _ => &empty,
    };
    if models.contains_key(model_id) {
        return 2;
    }
    let tail = if model_id.contains('/') {
        let t = model_id.rsplit('/').next().unwrap_or("");
        if t.is_empty() {
            model_id
        } else {
            t
        }
    } else {
        model_id
    };
    if models.contains_key(tail) {
        return 1;
    }
    0
}

/// `providerSupportsModel(provider, modelId)`
pub fn provider_supports_model(provider: &Value, model_id: Option<&str>) -> bool {
    get_provider_model_match_strength(provider, model_id) > 0
}

fn finite_number_or(v: Option<&Value>, fallback: f64) -> f64 {
    match v {
        Some(Value::Number(n)) => n.as_f64().filter(|f| f.is_finite()).unwrap_or(fallback),
        _ => fallback,
    }
}

fn cmp_desc(a: f64, b: f64) -> std::cmp::Ordering {
    // `b - a` (NaN compares equal, as Array.prototype.sort treats it).
    b.partial_cmp(&a).unwrap_or(std::cmp::Ordering::Equal)
}

fn cmp_asc(a: f64, b: f64) -> std::cmp::Ordering {
    a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal)
}

/// Shared head of the provider sort: match strength, score (desc), latency (asc).
pub(crate) fn compare_provider_rank(left: &Value, right: &Value, model_id: Option<&str>) -> std::cmp::Ordering {
    let lm = get_provider_model_match_strength(left, model_id);
    let rm = get_provider_model_match_strength(right, model_id);
    if lm != rm {
        return rm.cmp(&lm);
    }
    let ls = finite_number_or(left.get("provider_score"), f64::NEG_INFINITY);
    let rs = finite_number_or(right.get("provider_score"), f64::NEG_INFINITY);
    if ls != rs {
        return cmp_desc(ls, rs);
    }
    let ll = finite_number_or(left.get("avg_response_time"), f64::INFINITY);
    let rl = finite_number_or(right.get("avg_response_time"), f64::INFINITY);
    if ll != rl {
        return cmp_asc(ll, rl);
    }
    std::cmp::Ordering::Equal
}

/// The candidate sort of `listNativeProviderCandidates` / `selectBestNativeProvider`
/// (ties broken by error count, ascending).
pub(crate) fn compare_provider_candidates(left: &Value, right: &Value, model_id: Option<&str>) -> std::cmp::Ordering {
    compare_provider_rank(left, right, model_id).then_with(|| {
        let le = finite_number_or(left.get("errors"), f64::INFINITY);
        let re = finite_number_or(right.get("errors"), f64::INFINITY);
        if le == re {
            std::cmp::Ordering::Equal
        } else {
            cmp_asc(le, re)
        }
    })
}

/// `provider.id` as a string.
pub(crate) fn provider_id(provider: &Value) -> String {
    match provider.get("id") {
        Some(Value::String(s)) => s.clone(),
        other => js_template(other),
    }
}

/// `inferNativeFamilyFromModelAndProviders(modelId, providers, { autoRoute, familyHint })`
pub fn infer_native_family_from_model_and_providers(model_id: &str, providers: &[Value], auto_route: bool, family_hint: Option<NativeFamily>) -> Option<NativeFamily> {
    let normalized_model_id = js_trim(model_id);
    if normalized_model_id.is_empty() {
        return None;
    }
    let hint = if auto_route { normalize_auto_routed_native_family(family_hint) } else { family_hint };
    let resolve = |p: &Value| if auto_route { resolve_provider_auto_routed_native_family(p) } else { resolve_provider_native_family(p) };
    let mut candidates: Vec<(&Value, NativeFamily)> = providers
        .iter()
        .filter(|p| crate::routes::models::is_active_provider(p))
        .filter(|p| provider_supports_model(p, Some(normalized_model_id)))
        .map(|p| (p, resolve(p)))
        .filter(|(_, f)| hint.is_none_or(|h| *f == h))
        .collect();
    candidates.sort_by(|(l, _), (r, _)| {
        compare_provider_rank(l, r, Some(normalized_model_id)).then_with(|| locale_compare(&provider_id(l), &provider_id(r)))
    });
    if let Some((_, f)) = candidates.first() {
        return Some(*f);
    }
    if hint.is_some() {
        return hint;
    }
    let inferred = infer_native_family_from_model_heuristics(normalized_model_id);
    if auto_route {
        normalize_auto_routed_native_family(inferred)
    } else {
        inferred
    }
}
