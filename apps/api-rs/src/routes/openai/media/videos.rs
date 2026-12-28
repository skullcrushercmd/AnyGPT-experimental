//! The `/videos` routes of `routes/openai.ts`: create (`/videos`, legacy
//! `/videos/generations`), list, edits, extensions, characters, remix, status (with the
//! async retry of failed jobs on another key), delete and content download, for Sora
//! (OpenAI), xAI and Gemini Veo jobs.

use bytes::Bytes;
use serde_json::{json, Value};

use super::local;
use super::shared::{content_type, log_route_error, multipart_boundary, reject_if_model_not_allowed, send_error, upstream_timeout_ms};
use super::video_cache::{
    dedupe_video_retry_providers, delete_video_request_cache, get_local, get_video_request_cache, normalize_positive_whole_number,
    set_video_request_cache, VIDEO_REQUEST_CACHE_TTL_MS,
};
use crate::local_models::{is_local_model, videos::is_local_video};
use crate::modules::video_ownership;
use crate::modules::error_classification::js_trim;
use crate::modules::error_logger::log_error;
use crate::modules::gemini_video::{
    build_gemini_video_cache_update, build_gemini_video_status_payload, download_gemini_video_content, forward_media_body,
    get_gemini_video_operation, is_gemini_video_request_id, pipe_gemini_video_content_to_response,
};
use crate::modules::http::http_client;
use crate::modules::media_parsing::{parse_multipart_body, MultipartBody};
use crate::modules::openai_fallbacks::{
    parse_positive_numeric_field, produced_video_seconds, record_usage, request_video_generation, request_video_generation_multipart,
    resolve_video_billing_model_id, upstream, RequestVideoGenerationMultipartParams, RequestVideoGenerationParams,
};
use crate::modules::openai_provider_selection::{list_any_video_providers, list_video_gen_providers, ProviderKind};
use crate::modules::openai_route_utils::{is_non_chat_model, NonChatModelKind};
use crate::modules::token_estimation::{js_len, read_env_number};
use crate::modules::user_data::{SpecialPricingMetric, TokenUsageOptions};
use crate::modules::video_pricing::{resolve_video_default_duration_seconds, resolve_video_pricing_unit_rate_override};
use crate::modules::video_request_cache::{build_video_request_cache_provider, VideoRequestCacheProvider, VideoRetryProvider};
use crate::providers::gemini::upstream::encode_uri_component;
use crate::support::compat::{self, QueryValue, Request, Response, Router};
use crate::support::js::{now_iso, truthy};

pub(crate) fn register(router: &mut Router) {
    let h = |f: fn(Request, Response) -> futures::future::BoxFuture<'static, anyhow::Result<()>>| vec![compat::handler(move |req, res| f(req, res))];
    use futures::FutureExt;
    router.get("/videos", h(|req, res| list(req, res).boxed()));
    router.post("/videos/generations", h(|req, res| generation(req, res).boxed()));
    router.post("/videos", h(|req, res| generation(req, res).boxed()));
    router.post("/videos/edits", h(|req, res| edit_or_extension(req, res, ForwardKind::Edit).boxed()));
    router.post("/videos/extensions", h(|req, res| edit_or_extension(req, res, ForwardKind::Extension).boxed()));
    router.post("/videos/characters", h(|req, res| character_create(req, res).boxed()));
    router.get("/videos/characters/:characterId", h(|req, res| character_lookup(req, res).boxed()));
    router.post("/videos/:videoId/remix", h(|req, res| remix(req, res).boxed()));
    router.get("/videos/:requestId", h(|req, res| status(req, res).boxed()));
    router.delete("/videos/:requestId", h(|req, res| delete(req, res).boxed()));
    router.get("/videos/:requestId/content", h(|req, res| content(req, res).boxed()));
}

/// `VIDEO_ASYNC_RETRY_MAX_ATTEMPTS` of the routes (`max(1, readEnvNumber(.., 3))`).
fn video_async_retry_max_attempts() -> f64 {
    read_env_number("VIDEO_ASYNC_RETRY_MAX_ATTEMPTS", 3.0).max(1.0)
}

fn ttl() -> u64 {
    *VIDEO_REQUEST_CACHE_TTL_MS
}

/// A provider key to try for a video resource (`{ apiKey, baseUrl, kind? }`).
#[derive(Clone, Debug, PartialEq)]
struct VideoProviderRef {
    api_key: String,
    base_url: String,
    kind: Option<ProviderKind>,
}

impl VideoProviderRef {
    fn from_cache(p: &VideoRequestCacheProvider) -> Self {
        Self { api_key: p.api_key.clone(), base_url: p.base_url.clone(), kind: p.kind }
    }
    fn cache_entry(&self) -> VideoRequestCacheProvider {
        VideoRequestCacheProvider { api_key: self.api_key.clone(), base_url: self.base_url.clone(), kind: self.kind, ..Default::default() }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const RESERVED_SEGMENTS: [&str; 4] = ["characters", "edits", "extensions", "generations"];

fn is_reserved_video_route_segment(segment: &str) -> bool {
    RESERVED_SEGMENTS.contains(&js_trim(segment).to_lowercase().as_str())
}

/// `sendReservedVideoRouteMethodHint(response, method, segment)`.
fn send_reserved_video_route_method_hint(res: &Response, method: &str, segment: &str) {
    let method = {
        let m = js_trim(method).to_uppercase();
        if m.is_empty() { "GET".to_string() } else { m }
    };
    let segment = js_trim(segment).to_lowercase();
    let guidance = match segment.as_str() {
        "generations" => "Use POST /v1/videos to create a video job. POST /v1/videos/generations is still accepted as a legacy alias. GET /v1/videos lists jobs, and GET /v1/videos/{video_id} retrieves a specific job once you have a real video id.",
        "edits" => "Use POST /v1/videos/edits to edit a video. GET /v1/videos lists jobs, and GET /v1/videos/{video_id} retrieves a specific job once you have a real video id.",
        "extensions" => "Use POST /v1/videos/extensions to extend a video. GET /v1/videos lists jobs, and GET /v1/videos/{video_id} retrieves a specific job once you have a real video id.",
        "characters" => "Use POST /v1/videos/characters to create a character, or GET /v1/videos/characters/{character_id} to retrieve one. GET /v1/videos/{video_id} is only for actual video ids.",
        _ => "Use POST /v1/videos to create a video job. GET /v1/videos lists jobs, and GET /v1/videos/{video_id} retrieves a specific job once you have a real video id.",
    };
    res.set_header("Allow", "POST");
    res.status(405).json(json!({
        "error": {
            "message": format!("Invalid {method} /v1/videos/{segment}. {guidance}"),
            "type": "invalid_request_error",
            "param": "path",
            "code": "method_not_allowed",
        },
        "timestamp": now_iso(),
    }));
}

/// `buildForwardedQueryString(request.query)` (`URLSearchParams` encoding).
fn build_forwarded_query_string(req: &Request) -> String {
    let mut ser = form_urlencoded::Serializer::new(String::new());
    for (k, v) in req.query.iter() {
        match v {
            QueryValue::One(s) => {
                ser.append_pair(k, s);
            }
            QueryValue::Many(items) => {
                for s in items {
                    ser.append_pair(k, s);
                }
            }
        }
    }
    let q = ser.finish();
    if q.is_empty() { String::new() } else { format!("?{q}") }
}

fn dedupe_video_providers(providers: Vec<VideoProviderRef>) -> Vec<VideoProviderRef> {
    let mut seen = std::collections::HashSet::new();
    providers.into_iter().filter(|p| seen.insert(format!("{}\u{0}{}", p.base_url, p.api_key))).collect()
}

fn is_uuid(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 36 && b.iter().enumerate().all(|(i, c)| if matches!(i, 8 | 13 | 18 | 23) { *c == b'-' } else { c.is_ascii_hexdigit() })
}

/// `inferVideoProviderKindFromRequestId(requestId)`.
fn infer_video_provider_kind_from_request_id(request_id: &str) -> Option<ProviderKind> {
    let n = js_trim(request_id);
    let lower = n.to_ascii_lowercase();
    let b = lower.as_bytes();
    if b.len() >= 7 && lower.starts_with("video") && matches!(b[5], b'_' | b'-') && b[6].is_ascii_alphanumeric() {
        return Some(ProviderKind::Openai);
    }
    if is_uuid(n) {
        return Some(ProviderKind::Xai);
    }
    None
}

fn is_gemini_video_cache_provider(p: Option<&VideoRequestCacheProvider>) -> bool {
    p.is_some_and(|p| p.kind == Some(ProviderKind::Gemini) && p.operation_name.as_deref().is_some_and(|o| !js_trim(o).is_empty()))
}

/// `resolveVideoLookupRequestId(requestId, provider)`.
fn resolve_video_lookup_request_id(request_id: &str, provider: Option<&VideoRequestCacheProvider>) -> String {
    provider
        .and_then(|p| p.active_request_id.as_deref())
        .map(js_trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(request_id)
        .to_string()
}

/// `getOpenAIVideoProvidersToTry({ resourceId, modelId })`.
async fn get_openai_video_providers_to_try(resource_id: Option<&str>, model_id: Option<&str>) -> Vec<VideoProviderRef> {
    let mut next = Vec::new();
    if let Some(id) = resource_id.filter(|s| !s.is_empty()) {
        let cached = get_video_request_cache(id).await;
        if is_gemini_video_cache_provider(cached.as_ref()) {
            return Vec::new();
        }
        if let Some(c) = cached {
            next.push(VideoProviderRef::from_cache(&c));
        }
    }
    if let Some(model) = model_id.filter(|s| !s.is_empty()) {
        let available = list_video_gen_providers(model).await;
        if !available.is_empty() && available.iter().all(|p| p.kind == ProviderKind::Gemini) {
            return Vec::new();
        }
        next.extend(available.iter().filter(|p| p.kind == ProviderKind::Openai).map(|p| VideoProviderRef {
            api_key: p.api_key.clone(),
            base_url: p.base_url.clone(),
            kind: None,
        }));
    }
    next.extend(list_any_video_providers().await.iter().filter(|p| p.kind == ProviderKind::Openai).map(|p| VideoProviderRef {
        api_key: p.api_key.clone(),
        base_url: p.base_url.clone(),
        kind: None,
    }));
    dedupe_video_providers(next)
}

/// `getVideoProvidersToTry(requestId)` (status / content lookups).
async fn get_video_providers_to_try(request_id: &str, cached: Option<&VideoRequestCacheProvider>) -> Vec<VideoProviderRef> {
    if let Some(c) = cached.filter(|c| is_gemini_video_cache_provider(Some(c))) {
        return vec![VideoProviderRef::from_cache(c)];
    }
    if is_gemini_video_request_id(request_id) {
        return Vec::new();
    }
    let inferred = infer_video_provider_kind_from_request_id(request_id);
    let fallback: Vec<VideoProviderRef> = list_any_video_providers()
        .await
        .into_iter()
        .filter(|p| inferred.is_none_or(|k| p.kind == k))
        .map(|p| VideoProviderRef { api_key: p.api_key, base_url: p.base_url, kind: Some(p.kind) })
        .collect();
    match cached {
        Some(c) => {
            let mut out = vec![VideoProviderRef::from_cache(c)];
            out.extend(fallback.into_iter().filter(|p| p.api_key != c.api_key || p.base_url != c.base_url));
            out
        }
        None => fallback,
    }
}

const RETRYABLE_WITH_404: &[u16] = &[401, 402, 403, 404, 405, 408, 409, 423, 425, 429, 500, 501, 502, 503, 504];
const RETRYABLE_WITHOUT_404: &[u16] = &[401, 402, 403, 405, 408, 409, 423, 425, 429, 500, 501, 502, 503, 504];
const LOOKUP_RETRYABLE: &[u16] = &[401, 403, 404, 405, 409, 423, 425, 429, 500, 501, 502, 503, 504];

/// `getVideoResourceRetryableStatusCodes(resourceId)`: a 404 moves on to the next key
/// only when the resource is known locally (it belongs to some key).
fn get_video_resource_retryable_status_codes(resource_id: Option<&str>) -> &'static [u16] {
    match resource_id.filter(|s| !s.is_empty()) {
        Some(id) if get_local(id).is_some() => RETRYABLE_WITH_404,
        _ => RETRYABLE_WITHOUT_404,
    }
}

#[derive(Clone, Copy)]
enum HttpMethod {
    Get,
    Post,
    Delete,
}

struct ForwardParams<'a> {
    providers_to_try: Vec<VideoProviderRef>,
    pathname: String,
    method: HttpMethod,
    body: Option<Bytes>,
    content_type: Option<&'a str>,
    query: String,
    label: &'a str,
    retryable_status_codes: &'static [u16],
}

/// `forwardVideoRequestToProviders(params)`: the first key whose upstream answers 2xx;
/// a non-retryable status stops the loop. Fails with the last upstream status / text.
async fn forward_video_request_to_providers(p: ForwardParams<'_>) -> anyhow::Result<(VideoProviderRef, reqwest::Response)> {
    let timeout = upstream_timeout_ms();
    if p.providers_to_try.is_empty() {
        return Err(upstream::status_error(format!("No available provider for {}", p.label.to_lowercase()), 503, None));
    }
    let mut last_status = 503u16;
    let mut last_error_text = format!("No available provider for {}", p.label.to_lowercase());
    for provider in &p.providers_to_try {
        let url = format!("{}/v1{}{}", provider.base_url, p.pathname, p.query);
        let mut builder = match p.method {
            HttpMethod::Get => http_client().get(&url),
            HttpMethod::Post => http_client().post(&url),
            HttpMethod::Delete => http_client().delete(&url),
        }
        .header("Authorization", format!("Bearer {}", provider.api_key));
        if let Some(ct) = p.content_type {
            builder = builder.header("Content-Type", ct);
        }
        if let Some(b) = &p.body {
            builder = builder.body(b.clone());
        }
        let res = upstream::send(builder, timeout).await?;
        if res.status().is_success() {
            return Ok((provider.clone(), res));
        }
        last_status = res.status().as_u16();
        // `await res.text().catch(() => res.statusText || lastErrorText)`
        last_error_text = upstream::error_text(res, timeout, &provider.api_key).await;
        if !p.retryable_status_codes.contains(&last_status) {
            break;
        }
    }
    Err(upstream::status_error(format!("{} upstream error: {last_error_text}", p.label), last_status, None))
}

/// `ParsedVideoForwardBody`.
struct ParsedVideoForwardBody {
    content_type: String,
    body: Bytes,
    json_body: Option<Value>,
    multipart: Option<MultipartBody>,
}

impl ParsedVideoForwardBody {
    /// `extractParsedVideoField(parsedBody, fieldName)`.
    fn field(&self, name: &str) -> String {
        if let Some(s) = self.json_body.as_ref().and_then(|j| j.get(name)).and_then(Value::as_str) {
            return s.to_string();
        }
        self.multipart.as_ref().and_then(|m| m.fields.get(name)).cloned().unwrap_or_default()
    }
    /// `parsedBody.jsonBody ?? parsedBody.multipart?.fields ?? {}`.
    fn billing_body(&self) -> Value {
        if let Some(j) = &self.json_body {
            return j.clone();
        }
        match &self.multipart {
            Some(m) => multipart_fields_value(m),
            None => json!({}),
        }
    }
}

fn multipart_fields_value(m: &MultipartBody) -> Value {
    Value::Object(m.fields.iter().map(|(k, v)| (k.clone(), json!(v))).collect())
}

fn bad_request(message: &str) -> anyhow::Error {
    upstream::status_error(message, 400, None)
}

/// `parseVideoForwardBody(request, { multipartOnly })`.
async fn parse_video_forward_body(req: &Request, multipart_only: bool) -> anyhow::Result<ParsedVideoForwardBody> {
    let ct = content_type(req);
    if ct.contains("multipart/form-data") {
        let raw = req.buffer().await?;
        let Some(boundary) = multipart_boundary(&ct) else { return Err(bad_request("Bad Request: boundary missing")) };
        let multipart = parse_multipart_body(&raw, &boundary);
        return Ok(ParsedVideoForwardBody { content_type: ct, body: raw, json_body: None, multipart: Some(multipart) });
    }
    if multipart_only {
        return Err(bad_request("Bad Request: multipart/form-data required"));
    }
    let json_body = req.json().await.map_err(|_| bad_request("Bad Request: application/json or multipart/form-data required"))?;
    Ok(ParsedVideoForwardBody {
        content_type: "application/json".into(),
        body: Bytes::from(serde_json::to_vec(&json_body)?),
        json_body: Some(json_body),
        multipart: None,
    })
}

/// `resolveVideoBillingQuantity(requestBody, modelId)` of the routes.
fn resolve_video_billing_quantity(request_body: &Value, model_id: Option<&str>) -> f64 {
    let explicit = ["seconds", "duration", "duration_seconds", "durationSeconds"].iter().find_map(|k| parse_positive_numeric_field(request_body.get(*k)));
    if let Some(e) = explicit {
        return e;
    }
    model_id
        .filter(|m| !m.is_empty())
        .and_then(resolve_video_default_duration_seconds)
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(1.0)
}

/// Bill a video job: per second of produced video (the upstream `seconds`, else the
/// requested / default duration) at the model's (special) per-second rate.
async fn bill_video(req: &Request, prompt: &str, billing_model_id: Option<String>, billing_body: &Value, response_json: &Value) {
    let tokens = (js_len(prompt) as f64 / 4.0).ceil() + 500.0;
    let model = billing_model_id.filter(|m| !m.is_empty());
    let seconds = produced_video_seconds(response_json).unwrap_or_else(|| resolve_video_billing_quantity(billing_body, model.as_deref()));
    let override_rate = resolve_video_pricing_unit_rate_override(model.as_deref().unwrap_or(""), billing_body).filter(|r| *r != 0.0 && !r.is_nan());
    record_usage(
        req,
        tokens,
        TokenUsageOptions {
            model_id: model,
            pricing_metric: Some(SpecialPricingMetric::PerImage),
            pricing_quantity: Some(seconds),
            pricing_unit_rate_override: override_rate,
            ..Default::default()
        },
    )
    .await;
}

/// The model a forwarded job is billed under: the request's model, else the model the
/// upstream video object names.
fn forwarded_billing_model(explicit: &str, response_json: &Value) -> Option<String> {
    let m = js_trim(explicit);
    if !m.is_empty() {
        return Some(resolve_video_billing_model_id(m));
    }
    response_json.get("model").and_then(Value::as_str).map(js_trim).filter(|s| !s.is_empty()).map(resolve_video_billing_model_id)
}

/// Route catch-all: `error.statusCode` (number) or 500, with the error message.
fn send_route_error(req: &Request, res: &Response, err: &anyhow::Error, label: &str, fallback_message: &str) {
    log_route_error(err, req);
    tracing::error!("{label} route error: {err}");
    let status = upstream::error_number_field(err, "statusCode").map(|s| upstream::http_status(s, 500)).unwrap_or(500);
    let m = err.to_string();
    send_error(res, status, if m.is_empty() { fallback_message } else { &m });
}

/// 404 for a job the caller may not see (same answer as an unknown id).
const VIDEO_NOT_FOUND: &str = "Video not found";

async fn deny_unless_owner(req: &Request, res: &Response, id: &str) -> bool {
    if video_ownership::can_access(req, id).await {
        return false;
    }
    send_error(res, 404, VIDEO_NOT_FOUND);
    true
}

async fn cache_resource(id: &str, provider: &VideoProviderRef, payload: &Value) {
    set_video_request_cache(id, &build_video_request_cache_provider(&provider.cache_entry(), Some(payload), Some(ttl()))).await;
}

async fn read_json(res: reqwest::Response) -> anyhow::Result<Value> {
    upstream::json(res, upstream_timeout_ms()).await
}

// ---------------------------------------------------------------------------
// Failed-job retry
// ---------------------------------------------------------------------------

/// `shouldRetryFailedVideoStatus(resJson)`.
fn should_retry_failed_video_status(res_json: &Value) -> bool {
    // `String(x || '').trim().toLowerCase()`: falsy values read as ''.
    let s = |v: Option<&Value>| v.filter(|v| truthy(Some(v))).map(crate::support::js::js_string).map(|x| js_trim(&x).to_lowercase()).unwrap_or_default();
    if s(res_json.get("status")) != "failed" {
        return false;
    }
    let error = res_json.get("error");
    let code = s(error.and_then(|e| e.get("code")));
    let kind = s(error.and_then(|e| e.get("type")));
    let message = {
        let m = error.and_then(|e| e.get("message")).filter(|v| truthy(Some(v))).or_else(|| res_json.get("message").filter(|v| truthy(Some(v))));
        s(m)
    };
    const NON_RETRYABLE_CODES: [&str; 5] = ["moderation_blocked", "content_policy_violation", "invalid_request_error", "invalid_type", "unknown_parameter"];
    if NON_RETRYABLE_CODES.contains(&code.as_str()) || NON_RETRYABLE_CODES.contains(&kind.as_str()) {
        return false;
    }
    const FRAGMENTS: [&str; 13] = [
        "moderation",
        "blocked by our moderation system",
        "content policy",
        "safety system",
        "invalid request",
        "unknown parameter",
        "invalid type",
        "must match the requested width and height",
        "file_id",
        "image_url",
        "input_reference",
        "not available on your current plan",
        "copyright",
    ];
    !FRAGMENTS.iter().any(|f| message.contains(f))
}

/// `attemptFailedVideoRetry(params)`: restart a failed job (that is worth retrying and
/// has attempts left) on a key that has not been tried, and point every id of the job
/// at the new one.
async fn attempt_failed_video_retry(
    req: &Request,
    requested_request_id: &str,
    failed_request_id: &str,
    failed_response: &Value,
    cached_provider: &VideoRequestCacheProvider,
) -> Option<Value> {
    let retry_state = cached_provider.retry_state.as_ref()?;
    if !should_retry_failed_video_status(failed_response) {
        return None;
    }
    let attempt_count = retry_state.attempt_count.filter(|n| *n > 0).unwrap_or(1).max(1);
    let max_attempts = retry_state.max_attempts.filter(|n| *n > 0).map(|n| n as f64).unwrap_or_else(video_async_retry_max_attempts).max(1.0);
    if attempt_count as f64 >= max_attempts {
        return None;
    }
    let mut excluded: Vec<VideoRetryProvider> = retry_state.attempted_providers.clone().unwrap_or_default();
    excluded.push(VideoRetryProvider { api_key: cached_provider.api_key.clone(), base_url: cached_provider.base_url.clone() });
    let excluded = dedupe_video_retry_providers(excluded);

    let result = request_video_generation(RequestVideoGenerationParams {
        model_id: retry_state.model_id.clone(),
        prompt: retry_state.prompt.clone(),
        image_url: retry_state.image_url.clone().flatten(),
        request_body: retry_state.request_body.clone().filter(|b| !b.is_null()).unwrap_or_else(|| json!({})),
        upstream_timeout_ms: upstream_timeout_ms(),
        exclude_providers: Some(excluded.clone()),
    })
    .await;
    let retry_result = match result {
        Ok(r) => r,
        Err(e) => {
            log_error(
                &json!({
                    "message": "Video generation retry failed",
                    "requestedRequestId": requested_request_id,
                    "failedRequestId": failed_request_id,
                    "errorMessage": e.to_string(),
                    "errorStack": format!("{e:?}"),
                }),
                Some(req),
            );
            return None;
        }
    };

    let mut next_retry_state = retry_state.clone();
    next_retry_state.attempt_count = Some(attempt_count + 1);
    next_retry_state.max_attempts = Some(max_attempts as u64);
    let mut attempted = excluded;
    attempted.push(VideoRetryProvider { api_key: retry_result.provider.api_key.clone(), base_url: retry_result.provider.base_url.clone() });
    next_retry_state.attempted_providers = Some(dedupe_video_retry_providers(attempted));
    let mut entry = retry_result.provider.clone();
    entry.active_request_id = Some(retry_result.request_id.clone());
    entry.retry_state = Some(next_retry_state.clone());
    let next_provider = build_video_request_cache_provider(&entry, Some(&retry_result.response_json), Some(ttl()));

    let mut targets: Vec<&str> = Vec::new();
    for id in [requested_request_id, failed_request_id, retry_result.request_id.as_str()] {
        if !js_trim(id).is_empty() && !targets.contains(&id) {
            targets.push(id);
        }
    }
    futures::future::join_all(targets.iter().map(|id| set_video_request_cache(id, &next_provider))).await;
    for id in &targets {
        video_ownership::inherit_owner(requested_request_id, id).await;
    }

    let mut out = retry_result.response_json.clone();
    if let Some(obj) = out.as_object_mut() {
        obj.insert("original_request_id".into(), json!(requested_request_id));
        obj.insert("retried_from_request_id".into(), json!(failed_request_id));
        let count = normalize_positive_whole_number(Some(&json!(attempt_count + 1))).unwrap_or(1).saturating_sub(1);
        obj.insert("retry_count".into(), json!(count));
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Routes
// ---------------------------------------------------------------------------

async fn list(req: Request, res: Response) -> anyhow::Result<()> {
    // On the first page: the videos that were made on this machine.
    let own = if req.query_str("after").is_none() { video_ownership::filter_list_for_request(&req, local::with_own(local::videos().await, Value::Null)).await } else { Value::Null };
    let own: Vec<Value> = own["data"].as_array().cloned().unwrap_or_default();
    let has_own = !own.is_empty();
    let result: anyhow::Result<()> = async {
        let (provider, upstream_res) = forward_video_request_to_providers(ForwardParams {
            providers_to_try: get_openai_video_providers_to_try(None, None).await,
            pathname: "/videos".into(),
            method: HttpMethod::Get,
            body: None,
            content_type: None,
            query: build_forwarded_query_string(&req),
            label: "Video list",
            retryable_status_codes: RETRYABLE_WITH_404,
        })
        .await?;
        let res_json = read_json(upstream_res).await?;
        if let Some(items) = res_json.get("data").and_then(Value::as_array) {
            futures::future::join_all(items.iter().filter_map(|item| {
                let id = item.get("id").and_then(Value::as_str)?;
                Some(cache_resource(id, &provider, item))
            }))
            .await;
        }
        // Fix: only the caller's own jobs are listed (the TS listed every job on the
        // provider key, other users' included).
        let res_json = video_ownership::filter_list_for_request(&req, res_json).await;
        res.json(local::with_own(own.clone(), res_json));
        Ok(())
    }
    .await;
    if let Err(e) = result {
        if has_own && !res.completed() {
            // No provider answered, or there is none.
            res.json(local::with_own(own, Value::Null));
            return Ok(());
        }
        send_route_error(&req, &res, &e, "Video list", "Video list failed");
    }
    Ok(())
}

async fn generation(req: Request, res: Response) -> anyhow::Result<()> {
    if let Err(e) = generation_inner(&req, &res).await {
        log_route_error(&e, &req);
        tracing::error!("Video generation route error: {e}");
        let message = e.to_string();
        let status = match upstream::error_number_field(&e, "statusCode").filter(|s| s.is_finite() && (400.0..600.0).contains(s)) {
            Some(s) => s as u16,
            None if message.contains("No available provider for video generation") => 503,
            None => 500,
        };
        let message = if status == 500 {
            "Internal Server Error".to_string()
        } else if message.is_empty() {
            "Video generation failed".to_string()
        } else {
            message
        };
        send_error(&res, status, &message);
    }
    Ok(())
}

async fn generation_inner(req: &Request, res: &Response) -> anyhow::Result<()> {
    let ct = content_type(req);
    let mut body = json!({});
    let model: String;
    let prompt: String;
    let billing_body: Value;
    let mut multipart_body: Option<Bytes> = None;
    if ct.contains("multipart/form-data") {
        let raw = req.buffer().await?;
        let Some(boundary) = multipart_boundary(&ct) else {
            send_error(res, 400, "Bad Request: boundary missing");
            return Ok(());
        };
        let parsed = parse_multipart_body(&raw, &boundary);
        model = parsed.fields.get("model").cloned().unwrap_or_default();
        prompt = parsed.fields.get("prompt").or_else(|| parsed.fields.get("input")).cloned().unwrap_or_default();
        billing_body = multipart_fields_value(&parsed);
        multipart_body = Some(raw);
    } else {
        body = match req.json().await {
            Ok(b) => b,
            Err(_) => {
                send_error(res, 400, "Bad Request: invalid JSON");
                return Ok(());
            }
        };
        model = body.get("model").and_then(Value::as_str).unwrap_or("").to_string();
        prompt = body
            .get("prompt")
            .and_then(Value::as_str)
            .or_else(|| body.get("input").and_then(Value::as_str))
            .unwrap_or("")
            .to_string();
        billing_body = body.clone();
    }
    if model.is_empty() {
        send_error(res, 400, "Bad Request: model is required");
        return Ok(());
    }
    if is_non_chat_model(&model) != Some(NonChatModelKind::VideoGen) {
        send_error(res, 400, &format!("Bad Request: '{model}' is not a video generation model. Use /v1/chat/completions or /v1/responses for text models."));
        return Ok(());
    }
    if reject_if_model_not_allowed(req, res, &model) {
        return Ok(());
    }
    if prompt.is_empty() {
        send_error(res, 400, "Bad Request: prompt is required");
        return Ok(());
    }

    if is_local_model(&model) {
        let (kind, sent) = match multipart_body {
            Some(raw) => (ct.as_str(), raw),
            None => ("application/json", Bytes::from(serde_json::to_vec(&body)?)),
        };
        if let Some(answer) = local::forward(res, "/videos", kind, sent).await {
            let made = answer.json();
            if let Some(id) = made["id"].as_str() {
                video_ownership::record_owner_for_request(req, id).await;
            }
            bill_video(req, &prompt, Some(model), &billing_body, &made).await;
        }
        return Ok(());
    }

    let result = match multipart_body {
        Some(raw) => {
            request_video_generation_multipart(RequestVideoGenerationMultipartParams {
                model_id: model.clone(),
                content_type: ct.clone(),
                body: raw,
                upstream_timeout_ms: upstream_timeout_ms(),
            })
            .await?
        }
        None => {
            request_video_generation(RequestVideoGenerationParams {
                model_id: model.clone(),
                prompt: prompt.clone(),
                image_url: None,
                request_body: body,
                upstream_timeout_ms: upstream_timeout_ms(),
                exclude_providers: None,
            })
            .await?
        }
    };
    if !result.request_id.is_empty() {
        set_video_request_cache(&result.request_id, &result.provider).await;
        video_ownership::record_owner_for_request(req, &result.request_id).await;
    }
    res.json(&result.response_json);
    bill_video(req, &prompt, Some(resolve_video_billing_model_id(&model)), &billing_body, &result.response_json).await;
    Ok(())
}

#[derive(Clone, Copy)]
enum ForwardKind {
    Edit,
    Extension,
}

async fn edit_or_extension(req: Request, res: Response, kind: ForwardKind) -> anyhow::Result<()> {
    let (pathname, label, route_label, fallback) = match kind {
        ForwardKind::Edit => ("/videos/edits", "Video edit", "Video edits", "Video edit failed"),
        ForwardKind::Extension => ("/videos/extensions", "Video extension", "Video extensions", "Video extension failed"),
    };
    let result: anyhow::Result<()> = async {
        let parsed = parse_video_forward_body(&req, false).await?;
        let model = parsed.field("model");
        if !model.is_empty() && is_non_chat_model(&model) != Some(NonChatModelKind::VideoGen) {
            send_error(&res, 400, &format!("Bad Request: '{model}' is not a video generation model."));
            return Ok(());
        }
        // Fix: the TS applied no plan check to edits / extensions.
        if !model.is_empty() && reject_if_model_not_allowed(&req, &res, &model) {
            return Ok(());
        }
        let source_video_id = parsed.field("video");
        if local::refuse_video(&res, &source_video_id, label) || local::refuse_video(&res, &model, label) {
            return Ok(());
        }
        let source = (!source_video_id.is_empty()).then_some(source_video_id.as_str());
        if let Some(src) = source {
            if deny_unless_owner(&req, &res, src).await {
                return Ok(());
            }
        }
        let (provider, upstream_res) = forward_video_request_to_providers(ForwardParams {
            providers_to_try: get_openai_video_providers_to_try(source, (!model.is_empty()).then_some(model.as_str())).await,
            pathname: pathname.into(),
            method: HttpMethod::Post,
            body: Some(parsed.body.clone()),
            content_type: Some(&parsed.content_type),
            query: String::new(),
            label,
            retryable_status_codes: get_video_resource_retryable_status_codes(source),
        })
        .await?;
        let res_json = read_json(upstream_res).await?;
        if let Some(id) = res_json.get("id").and_then(Value::as_str) {
            cache_resource(id, &provider, &res_json).await;
            video_ownership::record_owner_for_request(&req, id).await;
        }
        res.json(&res_json);
        let prompt = parsed.field("prompt");
        bill_video(&req, &prompt, forwarded_billing_model(&model, &res_json), &parsed.billing_body(), &res_json).await;
        Ok(())
    }
    .await;
    if let Err(e) = result {
        send_route_error(&req, &res, &e, route_label, fallback);
    }
    Ok(())
}

async fn character_create(req: Request, res: Response) -> anyhow::Result<()> {
    let result: anyhow::Result<()> = async {
        let parsed = parse_video_forward_body(&req, true).await?;
        let (provider, upstream_res) = forward_video_request_to_providers(ForwardParams {
            providers_to_try: get_openai_video_providers_to_try(None, None).await,
            pathname: "/videos/characters".into(),
            method: HttpMethod::Post,
            body: Some(parsed.body.clone()),
            content_type: Some(&parsed.content_type),
            query: String::new(),
            label: "Video character create",
            retryable_status_codes: RETRYABLE_WITH_404,
        })
        .await?;
        let res_json = read_json(upstream_res).await?;
        if let Some(id) = res_json.get("id").and_then(Value::as_str) {
            cache_resource(id, &provider, &res_json).await;
            video_ownership::record_owner_for_request(&req, id).await;
        }
        res.json(&res_json);
        Ok(())
    }
    .await;
    if let Err(e) = result {
        send_route_error(&req, &res, &e, "Video characters", "Video character creation failed");
    }
    Ok(())
}

async fn character_lookup(req: Request, res: Response) -> anyhow::Result<()> {
    let result: anyhow::Result<()> = async {
        let character_id = req.param("characterId").unwrap_or("").to_string();
        if character_id.is_empty() {
            send_error(&res, 400, "Bad Request: characterId is required");
            return Ok(());
        }
        if deny_unless_owner(&req, &res, &character_id).await {
            return Ok(());
        }
        let (provider, upstream_res) = forward_video_request_to_providers(ForwardParams {
            providers_to_try: get_openai_video_providers_to_try(Some(&character_id), None).await,
            pathname: format!("/videos/characters/{}", encode_uri_component(&character_id)),
            method: HttpMethod::Get,
            body: None,
            content_type: None,
            query: String::new(),
            label: "Video character lookup",
            retryable_status_codes: get_video_resource_retryable_status_codes(Some(&character_id)),
        })
        .await?;
        let res_json = read_json(upstream_res).await?;
        if let Some(id) = res_json.get("id").and_then(Value::as_str) {
            cache_resource(id, &provider, &res_json).await;
        }
        res.json(&res_json);
        Ok(())
    }
    .await;
    if let Err(e) = result {
        send_route_error(&req, &res, &e, "Video character lookup", "Video character lookup failed");
    }
    Ok(())
}

async fn remix(req: Request, res: Response) -> anyhow::Result<()> {
    let result: anyhow::Result<()> = async {
        let video_id = req.param("videoId").unwrap_or("").to_string();
        if video_id.is_empty() {
            send_error(&res, 400, "Bad Request: videoId is required");
            return Ok(());
        }
        if deny_unless_owner(&req, &res, &video_id).await || local::refuse_video(&res, &video_id, "Video remix") {
            return Ok(());
        }
        let body = match req.json().await {
            Ok(b) => b,
            Err(_) => {
                send_error(&res, 400, "Bad Request: application/json required");
                return Ok(());
            }
        };
        let explicit_model = body.get("model").and_then(Value::as_str).filter(|m| !js_trim(m).is_empty()).unwrap_or("").to_string();
        // Fix: a remix naming a model was not checked against the caller's plan.
        if !explicit_model.is_empty() && reject_if_model_not_allowed(&req, &res, &explicit_model) {
            return Ok(());
        }
        let (provider, upstream_res) = forward_video_request_to_providers(ForwardParams {
            providers_to_try: get_openai_video_providers_to_try(Some(&video_id), None).await,
            pathname: format!("/videos/{}/remix", encode_uri_component(&video_id)),
            method: HttpMethod::Post,
            body: Some(Bytes::from(serde_json::to_vec(&body)?)),
            content_type: Some("application/json"),
            query: String::new(),
            label: "Video remix",
            retryable_status_codes: get_video_resource_retryable_status_codes(Some(&video_id)),
        })
        .await?;
        let res_json = read_json(upstream_res).await?;
        if let Some(id) = res_json.get("id").and_then(Value::as_str) {
            cache_resource(id, &provider, &res_json).await;
            video_ownership::record_owner_for_request(&req, id).await;
        }
        res.json(&res_json);
        let prompt = body.get("prompt").and_then(Value::as_str).unwrap_or("").to_string();
        bill_video(&req, &prompt, forwarded_billing_model(&explicit_model, &res_json), &body, &res_json).await;
        Ok(())
    }
    .await;
    if let Err(e) = result {
        send_route_error(&req, &res, &e, "Video remix", "Video remix failed");
    }
    Ok(())
}

/// The shared head of the `/:requestId` routes: the id, or `None` after answering a
/// missing id / reserved segment.
fn request_id_param(req: &Request, res: &Response) -> Option<String> {
    let request_id = req.param("requestId").unwrap_or("").to_string();
    if request_id.is_empty() {
        send_error(res, 400, "Bad Request: requestId is required");
        return None;
    }
    if is_reserved_video_route_segment(&request_id) {
        if !res.completed() {
            send_reserved_video_route_method_hint(res, &req.method, &request_id);
        }
        return None;
    }
    Some(request_id)
}

async fn status(req: Request, res: Response) -> anyhow::Result<()> {
    if let Err(e) = status_inner(&req, &res).await {
        send_route_error(&req, &res, &e, "Video status", "Internal Server Error");
    }
    Ok(())
}

async fn status_inner(req: &Request, res: &Response) -> anyhow::Result<()> {
    let Some(request_id) = request_id_param(req, res) else { return Ok(()) };
    if deny_unless_owner(req, res, &request_id).await {
        return Ok(());
    }
    if is_local_video(&request_id) {
        local::video(res, reqwest::Method::GET, &request_id, false).await;
        return Ok(());
    }
    let timeout = upstream_timeout_ms();
    let cached = get_video_request_cache(&request_id).await;
    if let Some(cached) = cached.as_ref().filter(|c| is_gemini_video_cache_provider(Some(c))) {
        let operation = get_gemini_video_operation(cached, timeout).await?;
        let update = build_gemini_video_cache_update(cached, &operation);
        if let Some(u) = &update {
            set_video_request_cache(&request_id, u).await;
        }
        let effective = update.as_ref().unwrap_or(cached);
        res.json(build_gemini_video_status_payload(&request_id, effective, &operation));
        return Ok(());
    }
    if is_gemini_video_request_id(&request_id) {
        send_error(res, 404, "Unknown or expired Gemini video request id");
        return Ok(());
    }
    let resolved = resolve_video_lookup_request_id(&request_id, cached.as_ref());
    let providers = get_video_providers_to_try(&request_id, cached.as_ref()).await;
    if providers.is_empty() {
        send_error(res, 503, "No available provider for video status");
        return Ok(());
    }

    let mut last_status = 503u16;
    let mut last_error_text = "No available provider for video status".to_string();
    for provider in &providers {
        // Fix: the id is percent-encoded (the TS put it in the path raw, so `..` or `?`
        // in a client- or upstream-supplied id reached other upstream endpoints).
        let url = format!("{}/v1/videos/{}", provider.base_url, encode_uri_component(&resolved));
        let builder = http_client().get(&url).header("Authorization", format!("Bearer {}", provider.api_key));
        let upstream_res = upstream::send(builder, timeout).await?;
        if upstream_res.status().is_success() {
            let raw = upstream::text(upstream_res, timeout).await.unwrap_or_default();
            if js_trim(&raw).is_empty() {
                send_error(res, 502, "Video status upstream error: empty response body from provider");
                return Ok(());
            }
            let Ok(res_json) = serde_json::from_str::<Value>(&raw) else {
                send_error(res, 502, "Video status upstream error: non-JSON response body from provider");
                return Ok(());
            };
            let effective_id = res_json.get("id").and_then(Value::as_str).map(js_trim).filter(|s| !s.is_empty()).map(str::to_string).unwrap_or_else(|| resolved.clone());
            let mut base = cached.clone().unwrap_or_default();
            base.api_key = provider.api_key.clone();
            base.base_url = provider.base_url.clone();
            base.kind = provider.kind;
            base.active_request_id = Some(effective_id.clone());
            let next = build_video_request_cache_provider(&base, Some(&res_json), Some(ttl()));
            set_video_request_cache(&request_id, &next).await;
            if effective_id != request_id {
                set_video_request_cache(&effective_id, &next).await;
                video_ownership::inherit_owner(&request_id, &effective_id).await;
            }
            if let Some(retried) = attempt_failed_video_retry(req, &request_id, &effective_id, &res_json, &next).await {
                res.json(&retried);
                return Ok(());
            }
            res.json(&res_json);
            return Ok(());
        }
        last_status = upstream_res.status().as_u16();
        last_error_text = upstream::error_text(upstream_res, timeout, &provider.api_key).await;
        if !LOOKUP_RETRYABLE.contains(&last_status) {
            break;
        }
    }
    send_error(res, last_status, &format!("Video status upstream error: {last_error_text}"));
    Ok(())
}

async fn delete(req: Request, res: Response) -> anyhow::Result<()> {
    let result: anyhow::Result<()> = async {
        let Some(request_id) = request_id_param(&req, &res) else { return Ok(()) };
        if deny_unless_owner(&req, &res, &request_id).await {
            return Ok(());
        }
        if is_local_video(&request_id) {
            local::video(&res, reqwest::Method::DELETE, &request_id, false).await;
            return Ok(());
        }
        let cached = get_video_request_cache(&request_id).await;
        if is_gemini_video_cache_provider(cached.as_ref()) {
            send_error(&res, 405, "Gemini Veo operations do not support DELETE /v1/videos/{id} in this API.");
            return Ok(());
        }
        if is_gemini_video_request_id(&request_id) {
            send_error(&res, 404, "Unknown or expired Gemini video request id");
            return Ok(());
        }
        let resolved = resolve_video_lookup_request_id(&request_id, cached.as_ref());
        let (_, upstream_res) = forward_video_request_to_providers(ForwardParams {
            providers_to_try: get_openai_video_providers_to_try(Some(&request_id), None).await,
            pathname: format!("/videos/{}", encode_uri_component(&resolved)),
            method: HttpMethod::Delete,
            body: None,
            content_type: None,
            query: String::new(),
            label: "Video delete",
            retryable_status_codes: get_video_resource_retryable_status_codes(Some(&request_id)),
        })
        .await?;
        delete_video_request_cache(&request_id).await;
        if resolved != request_id {
            delete_video_request_cache(&resolved).await;
        }
        let res_json = read_json(upstream_res).await.unwrap_or_else(|_| json!({}));
        res.json(&res_json);
        Ok(())
    }
    .await;
    if let Err(e) = result {
        send_route_error(&req, &res, &e, "Video delete", "Video delete failed");
    }
    Ok(())
}

async fn content(req: Request, res: Response) -> anyhow::Result<()> {
    if let Err(e) = content_inner(&req, &res).await {
        send_route_error(&req, &res, &e, "Video content", "Internal Server Error");
    }
    Ok(())
}

async fn content_inner(req: &Request, res: &Response) -> anyhow::Result<()> {
    let Some(request_id) = request_id_param(req, res) else { return Ok(()) };
    if deny_unless_owner(req, res, &request_id).await {
        return Ok(());
    }
    if is_local_video(&request_id) {
        local::video(res, reqwest::Method::GET, &request_id, true).await;
        return Ok(());
    }
    let timeout = upstream_timeout_ms();
    let cached = get_video_request_cache(&request_id).await;
    if let Some(cached) = cached.as_ref().filter(|c| is_gemini_video_cache_provider(Some(c))) {
        let download = download_gemini_video_content(cached, timeout).await?;
        let update = download.operation.as_ref().and_then(|op| build_gemini_video_cache_update(cached, op)).or_else(|| {
            (Some(download.content_uri.as_str()) != cached.content_uri.as_deref()).then(|| VideoRequestCacheProvider {
                content_uri: Some(download.content_uri.clone()),
                ttl_ms: Some(cached.ttl_ms.filter(|t| *t > 0).unwrap_or_else(ttl)),
                ..cached.clone()
            })
        });
        if let Some(u) = &update {
            set_video_request_cache(&request_id, u).await;
        }
        pipe_gemini_video_content_to_response(download, res, timeout).await?;
        return Ok(());
    }
    if is_gemini_video_request_id(&request_id) {
        send_error(res, 404, "Unknown or expired Gemini video request id");
        return Ok(());
    }
    let resolved = resolve_video_lookup_request_id(&request_id, cached.as_ref());
    let providers = get_video_providers_to_try(&request_id, cached.as_ref()).await;
    if providers.is_empty() {
        send_error(res, 503, "No available provider for video content");
        return Ok(());
    }

    let mut last_status = 503u16;
    let mut last_error_text = "No available provider for video content".to_string();
    let query = build_forwarded_query_string(req);
    for provider in &providers {
        let url = format!("{}/v1/videos/{}/content{query}", provider.base_url, encode_uri_component(&resolved));
        let builder = http_client().get(&url).header("Authorization", format!("Bearer {}", provider.api_key));
        let upstream_res = upstream::send(builder, timeout).await?;
        if upstream_res.status().as_u16() == 200 {
            let mut base = cached.clone().unwrap_or_default();
            base.api_key = provider.api_key.clone();
            base.base_url = provider.base_url.clone();
            base.kind = provider.kind;
            base.active_request_id = Some(resolved.clone());
            let next = build_video_request_cache_provider(&base, None, Some(ttl()));
            set_video_request_cache(&request_id, &next).await;
            if resolved != request_id {
                set_video_request_cache(&resolved, &next).await;
                video_ownership::inherit_owner(&request_id, &resolved).await;
            }
            let header = |name: reqwest::header::HeaderName| {
                upstream_res.headers().get(name).and_then(|v| v.to_str().ok()).filter(|s| !s.is_empty()).map(str::to_string)
            };
            let content_type = header(reqwest::header::CONTENT_TYPE).unwrap_or_else(|| "video/mp4".into());
            let cache_control = header(reqwest::header::CACHE_CONTROL);
            res.set_header("Content-Type", &content_type);
            if let Some(cc) = cache_control {
                res.set_header("Cache-Control", &cc);
            }
            forward_media_body(upstream_res, res, timeout).await?;
            return Ok(());
        }
        last_status = upstream_res.status().as_u16();
        last_error_text = upstream::error_text(upstream_res, timeout, &provider.api_key).await;
        if !LOOKUP_RETRYABLE.contains(&last_status) {
            break;
        }
    }
    send_error(res, last_status, &format!("Video content upstream error: {last_error_text}"));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_id_kind_inference() {
        assert_eq!(infer_video_provider_kind_from_request_id("video_abc"), Some(ProviderKind::Openai));
        assert_eq!(infer_video_provider_kind_from_request_id("Video-1"), Some(ProviderKind::Openai));
        assert_eq!(infer_video_provider_kind_from_request_id("video_"), None);
        assert_eq!(infer_video_provider_kind_from_request_id("123e4567-e89b-12d3-a456-426614174000"), Some(ProviderKind::Xai));
        assert_eq!(infer_video_provider_kind_from_request_id("gvid_1"), None);
    }

    #[test]
    fn failed_status_retry_classification() {
        assert!(should_retry_failed_video_status(&json!({"status": "failed", "error": {"message": "Internal error"}})));
        assert!(!should_retry_failed_video_status(&json!({"status": "failed", "error": {"code": "moderation_blocked"}})));
        assert!(!should_retry_failed_video_status(&json!({"status": "failed", "error": {"message": "Blocked by our moderation system"}})));
        assert!(!should_retry_failed_video_status(&json!({"status": "completed"})));
        assert!(should_retry_failed_video_status(&json!({"status": " FAILED "})));
    }

    #[test]
    fn billing_quantity_routes_version() {
        assert_eq!(resolve_video_billing_quantity(&json!({"seconds": "8"}), None), 8.0);
        assert_eq!(resolve_video_billing_quantity(&json!({"duration_seconds": 5.5}), None), 5.5);
        assert_eq!(resolve_video_billing_quantity(&json!({}), None), 1.0);
    }
}
