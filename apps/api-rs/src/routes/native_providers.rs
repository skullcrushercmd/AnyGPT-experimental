//! Port of `apps/api/routes/nativeProviders.ts`.
//!
//! Native provider passthrough, mounted at `/native`:
//! - `/native/:family/*` for `openai`, `anthropic` (`claude`), `gemini` (`google`),
//!   `openrouter`, `deepseek`, `xai` (`x-ai`): the request is forwarded to an active
//!   provider of that family with the provider's own credential, and the upstream
//!   answer (JSON, SSE or raw bytes) is relayed back.
//! - `/native/auto/*` (legacy `/native/mutual/*`): the family is resolved from the model
//!   (`body.model`, the multipart `model` field or a `/models/{id}` path) and the
//!   configured providers, or from the protocol path (`/v1/responses`, `/v1/messages`,
//!   `/v1beta/models/...`); OpenAI-compatible families collapse to `openai`.
//!
//! Per request: CORS headers, API-key auth (`Authorization: Bearer`, `x-api-key`,
//! `x-goog-api-key`), per-key completion rate limits, tier model access, a queue slot
//! (`responses` lane for Responses, `shared` otherwise), provider selection (model
//! match, score, latency, errors; providers that failed recently cool down), and
//! failover to the next candidate on auth / quota / 5xx / transport failures. Upstream
//! error bodies are logged but never relayed; the client gets a safe message.
//!
//! Responses API (`/responses` on OpenAI-compatible families): the gateway keeps its
//! own history so `previous_response_id` works across providers — the upstream id is
//! replaced by a proxy id (`resp_...`) in JSON and SSE payloads, continuation is sent
//! upstream natively when the same provider holds the previous response, otherwise the
//! stored history is replayed. Inline compaction (`context_management`) and provider
//! pinning per thread for Forge / Copilot / GitHub clients are supported. With
//! `NATIVE_STRICT_PASSTHROUGH=0` chat / Responses inputs are also normalized.
//!
//! Fixes:
//! - Security: redirects from the upstream are not followed (the TS `fetch` followed
//!   them, re-sending `x-api-key` / Gemini's `?key=` to whatever host the upstream named
//!   and relaying responses from internal addresses). A redirect counts as an upstream
//!   failure.
//! - Security: besides the TS deny list, `cookie`, `api-key` (the client's own
//!   credentials), `accept-encoding`, `expect`, `proxy-connection`, headers nominated by
//!   `Connection`, and the proxy identity headers (`forwarded`, `x-forwarded-*`,
//!   `x-real-ip`, `cf-connecting-ip`, `true-client-ip`) are not forwarded upstream.
//! - Security: the upstream URL is resolved as a path on the provider's origin and must
//!   stay on it, so no client-controlled sub-path can change the upstream host.
//! - Security: a query parameter carrying the client's own AnyGPT key (e.g. `?key=`,
//!   `?api_key=`) is dropped before the query goes upstream (Gemini's `key` was already
//!   replaced; other families forwarded it to the provider).
//! - Security: transport error messages never contain the upstream URL (Gemini's
//!   carries the provider key).
//! - Upstream bodies are read with an idle timeout (`NATIVE_UPSTREAM_IDLE_TIMEOUT_MS`,
//!   else `PROVIDER_STREAM_IDLE_TIMEOUT_MS`, default 90 s); the TS waited forever on a
//!   stalled upstream body. The connect/headers timeout stays `UPSTREAM_TIMEOUT_MS`.
//! - Streaming stops reading the upstream as soon as the client disconnects (usage seen
//!   so far is still accounted and the history entry still saved).
//! - Once bytes have been streamed to the client, a mid-stream upstream failure ends the
//!   response instead of failing over (the TS would retry the next provider and append
//!   its output, headers and status to the half-sent response), and the crash handler
//!   no longer writes a JSON error into a started stream.
//! - Non-JSON, non-SSE bodies (audio, files) are streamed chunk by chunk instead of
//!   buffered whole.
//! - A trailing SSE event without the final blank line is still processed (the TS
//!   dropped it, losing the last rewritten event and its usage).
//! - A failed usage update after a successful upstream answer is logged instead of
//!   turning the relayed answer into a 502.
//! - Upstream error bodies are read for logging up to 1 MiB.
//! - The query string is forwarded whole (the TS split on every `?` and dropped
//!   everything after a second one).
//! - Non-strict Responses normalization only rewrites assistant content parts to
//!   `output_text`; the TS also rewrote user / system `input_text` parts, which the
//!   Responses API rejects.
//! - The provider cooldown map is bounded (10 000 entries); the TS map grew with every
//!   distinct provider/model pair, and model ids come from clients.
//! - The PBKDF2 hashes for owner scopes / provider pins run on the blocking pool.
//! - JSON passthrough answers carry one `Content-Type`; the TS compat's case-sensitive
//!   `getHeader` missed the copied `content-type` and added `Content-Type` too, so
//!   clients got `application/json, application/json`.

mod family;
mod responses;
mod selection;
mod upstream;

#[cfg(test)]
mod tests;

use std::sync::Arc;

use bytes::Bytes;
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::{json, Map, Value};

pub use family::{
    canonicalize_native_family, extract_routing_model_id, infer_native_family_from_model_and_providers, infer_native_family_from_model_heuristics,
    infer_native_family_from_subpath_heuristics, is_auto_native_family_selector, NativeFamily,
};
pub use responses::{serialize_sse_event, NativeResponsesHistoryContext};
pub use selection::{clear_native_provider_cooldowns, is_native_provider_cooling_down, mark_native_provider_cooldown, parse_retry_after_ms};
pub use upstream::{build_native_upstream_url, build_upstream_headers, split_provider_base, ProviderBase};

use family::{is_native_models_list_subpath, is_openai_chat_completions_subpath, is_openai_responses_subpath, normalize_auto_routed_native_family, provider_id};
use responses::*;
use selection::{find_native_provider_candidate_by_id, list_native_provider_candidates, select_best_native_provider, should_retry_native_transport_error, should_try_next_native_provider};
use upstream::{copy_upstream_headers, decode_text, is_explicit_json_content_type, native_upstream_client, set_query_param, strip_query_secret, NativeTransportError, UpstreamBody, MAX_UPSTREAM_ERROR_BODY_BYTES};

use crate::modules::data_manager::{data_manager, DataType};
use crate::modules::error_logger::{log_anyhow_error, log_error};
use crate::modules::http::get_upstream_timeout_ms;
use crate::modules::middleware_factory::{normalize_api_key, run_auth_middleware, run_rate_limit_middleware, AuthHandlers, RateLimitHandlers, ResponsePayload};
use crate::modules::openai_request_support::{create_sse_data_parser, get_header_value};
use crate::modules::openai_responses_format::create_responses_item_id;
use crate::modules::plan_access::{build_model_access_error, is_model_allowed_for_tier};
use crate::modules::redaction::redact_token;
use crate::modules::request_intake::{get_backpressure_retry_after_seconds, with_buffered_request_body, RequestBodyOptions};
use crate::modules::request_queue::{backpressure_error_code, get_request_queue_for_lane, RequestQueueLane};
use crate::modules::responses_compaction::{
    build_responses_compaction_summary, create_responses_compaction_item, estimate_responses_compaction_tokens, expand_responses_compaction_items,
    find_responses_compaction_keep_start_index, resolve_responses_compaction_threshold,
};
use crate::modules::responses_history::{load_responses_history_entry, merge_responses_history_input, ResponsesHistoryStoragePlan};
use crate::modules::token_estimation::js_json_stringify;
use crate::modules::user_data::{update_user_token_usage, TokenUsageOptions};
use crate::routes::models::{apply_response_headers, apply_route_cors_headers, build_models_payload, PreparedModelsPayload};
use crate::support::compat::{handler, Handler, Method, Request, Response, Router};
use crate::support::env;
use crate::support::js::{js_number_to_string, now_iso, now_ms};

const NATIVE_ROUTE_CORS_ALLOW_METHODS: &[&str] = &["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"];
const NATIVE_ROUTE_CORS_EXPOSE_HEADERS: &[&str] =
    &["Cache-Control", "Content-Disposition", "Content-Type", "Retry-After", "X-AnyGPT-Routed-Family", "X-AnyGPT-Native-Proxy-Mode"];

/// `NATIVE_STRICT_PASSTHROUGH` (default on; `0|false|no|off` disables).
static NATIVE_STRICT_PASSTHROUGH: Lazy<bool> = Lazy::new(|| {
    let raw = env::raw("NATIVE_STRICT_PASSTHROUGH").filter(|s| !s.is_empty()).unwrap_or_else(|| "true".into());
    !matches!(raw.trim().to_lowercase().as_str(), "0" | "false" | "no" | "off")
});

/// `ANYGPT_FORGE_TRACE`
static FORGE_TRACE_ENABLED: Lazy<bool> =
    Lazy::new(|| matches!(env::raw("ANYGPT_FORGE_TRACE").unwrap_or_default().trim().to_lowercase().as_str(), "1" | "true" | "yes" | "on"));

fn log_forge_trace(phase: &str, payload: impl FnOnce() -> Value) {
    if !*FORGE_TRACE_ENABLED {
        return;
    }
    crate::log_info!("[ForgeTrace][native][{phase}] {}", strip_nulls(payload()));
}

/// Drop `undefined`-like (null) fields from a trace payload, as `console.log` of an
/// object with `undefined` values would not show them meaningfully.
fn strip_nulls(v: Value) -> Value {
    match v {
        Value::Object(m) => Value::Object(m.into_iter().filter(|(_, v)| !v.is_null()).collect()),
        other => other,
    }
}

// ---------------------------------------------------------------------------
// Middleware
// ---------------------------------------------------------------------------

fn native_cors_middleware() -> Handler {
    handler(|req, res| async move {
        apply_route_cors_headers(&req, &res, NATIVE_ROUTE_CORS_ALLOW_METHODS, NATIVE_ROUTE_CORS_EXPOSE_HEADERS);
        Ok(())
    })
}

fn send_native_preflight_response() -> Handler {
    handler(|req, res| async move {
        apply_route_cors_headers(&req, &res, NATIVE_ROUTE_CORS_ALLOW_METHODS, NATIVE_ROUTE_CORS_EXPOSE_HEADERS);
        res.status(204).end_empty();
        Ok(())
    })
}

fn native_auth_handlers() -> AuthHandlers {
    AuthHandlers {
        extract_api_key: Arc::new(|req: &Request| {
            if let Some(auth) = req.header("authorization") {
                if let Some(token) = auth.strip_prefix("Bearer ") {
                    return normalize_api_key(Some(token));
                }
            }
            normalize_api_key(req.header("x-api-key").or_else(|| req.header("x-goog-api-key")))
        }),
        on_missing_api_key: Arc::new(|req| {
            Box::pin(async move {
                log_error(&json!({"message": "Missing API key."}), Some(&req));
                ResponsePayload::new(401, json!({"error": "Authentication or configuration failed", "timestamp": now_iso()}))
            })
        }),
        on_invalid_api_key: Arc::new(|req, details| {
            Box::pin(async move {
                let client_message =
                    if details.status_code == 429 { "Rate limit or quota exceeded. Please retry later." } else { "Unauthorized: Invalid API key." };
                let log_msg = format!("Invalid API key. {}", details.error.clone().unwrap_or_default()).trim().to_string();
                log_error(
                    &json!({
                        "message": log_msg,
                        "details": details.error,
                        "apiKey": redact_token(Some(&details.api_key)),
                    }),
                    Some(&req),
                );
                ResponsePayload::new(details.status_code, json!({"error": client_message, "timestamp": now_iso()}))
            })
        }),
        on_internal_error: Arc::new(|req, error| {
            Box::pin(async move {
                log_anyhow_error(&error, Some(&req));
                ResponsePayload::new(
                    500,
                    json!({"error": "Internal Server Error", "reference": "Error during authentication processing.", "timestamp": now_iso()}),
                )
            })
        }),
    }
}

fn auth_and_usage_middleware() -> Handler {
    let handlers = native_auth_handlers();
    handler(move |req, res| {
        let handlers = handlers.clone();
        async move {
            run_auth_middleware(&req, &res, &handlers).await;
            Ok(())
        }
    })
}

fn rate_limit_handlers() -> RateLimitHandlers {
    RateLimitHandlers {
        on_missing_context: Arc::new(|_req| {
            Box::pin(async move {
                ResponsePayload::new(
                    500,
                    json!({"error": "Internal Server Error", "reference": "Configuration error for rate limiting.", "timestamp": now_iso()}),
                )
            })
        }),
        on_denied: Arc::new(|_req, details| {
            Box::pin(async move {
                ResponsePayload::new(
                    429,
                    json!({
                        "error": format!(
                            "Rate limit exceeded: Max {} {}.",
                            js_number_to_string(details.limit),
                            details.window.as_str().to_uppercase()
                        ),
                        "timestamp": now_iso(),
                    }),
                )
            })
        }),
    }
}

fn rate_limit_middleware() -> Handler {
    let handlers = rate_limit_handlers();
    handler(move |req, res| {
        let handlers = handlers.clone();
        async move {
            run_rate_limit_middleware(&req, &res, &handlers).await;
            Ok(())
        }
    })
}

// ---------------------------------------------------------------------------
// Request helpers
// ---------------------------------------------------------------------------

/// `extractNativeSubpath(request, familySegment)` -> (subpath, queryString).
fn extract_native_subpath(request: &Request, family_segment: &str) -> (String, String) {
    let url = if request.url.is_empty() { request.path.as_str() } else { request.url.as_str() };
    let (path_only, query) = match url.split_once('?') {
        Some((p, q)) => (p, q),
        None => (url, ""),
    };
    let prefix = format!("/native/{family_segment}");
    let mut subpath = path_only.strip_prefix(prefix.as_str()).map(str::to_string).unwrap_or_else(|| "/".into());
    if subpath.is_empty() {
        subpath = "/".into();
    }
    (subpath, query.to_string())
}

/// `normalizeJsonBody(rawBody, contentType)`
fn normalize_json_body(raw: &[u8], content_type: &str) -> Option<Value> {
    if raw.is_empty() || !content_type.to_lowercase().contains("application/json") {
        return None;
    }
    serde_json::from_str(&String::from_utf8_lossy(raw)).ok()
}

fn json_error(res: &Response, status: u16, error: impl Into<Value>, timestamp: &str) {
    res.status(status).json(json!({"error": error.into(), "timestamp": timestamp}));
}

/// `parsedBody?.context_management ?? parsedBody?.extra_body?.context_management`
fn context_management_of(parsed: &Value) -> Value {
    match parsed.get("context_management") {
        Some(v) if !v.is_null() => v.clone(),
        _ => parsed.get("extra_body").and_then(|e| e.get("context_management")).cloned().unwrap_or(Value::Null),
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct InputNormalizationInfo {
    raw_count: usize,
    normalized_count: usize,
    collapsed: bool,
}

#[derive(Debug, Clone, Copy)]
struct ChatNormalizationInfo {
    raw_message_count: usize,
    normalized_message_count: usize,
    collapsed: bool,
    max_messages_applied: usize,
}

/// A failed attempt the loop may fail over from.
struct AttemptFailure {
    status_code: u16,
    retry_after: Option<String>,
    body: Value,
    failover: bool,
}

enum AttemptOutcome {
    Done,
    Failed(AttemptFailure),
}

/// Everything an upstream attempt needs.
struct AttemptCtx<'a> {
    req: &'a Request,
    res: &'a Response,
    family: NativeFamily,
    subpath: &'a str,
    query_string: &'a str,
    body: &'a Bytes,
    stream: bool,
    model_id: Option<&'a str>,
    is_responses_route: bool,
    history: Option<&'a NativeResponsesHistoryContext>,
    should_use_pin: bool,
    pin_key: &'a str,
    owner_scope: Option<&'a str>,
    user_api_key: &'a str,
    timestamp: &'a str,
}

/// `buildSafeUpstreamErrorMessage` for the native label.
fn build_native_upstream_error_body(family: NativeFamily, status_code: u16, timestamp: &str) -> Value {
    let label = format!("{} native request", family.as_str());
    let error = if status_code == 429 {
        "Rate limit or quota exceeded at the upstream provider. Please retry later.".to_string()
    } else if status_code == 401 || status_code == 403 {
        format!("{label} was rejected by the upstream provider.")
    } else if status_code == 404 {
        format!("{label} could not be completed because the upstream resource was not found.")
    } else if status_code >= 500 {
        format!("{label} failed at the upstream provider. Please retry later.")
    } else {
        format!("{label} failed at the upstream provider.")
    };
    json!({"error": error, "timestamp": timestamp})
}

async fn record_usage(user_api_key: &str, model_id: Option<&str>, prompt: Option<f64>, completion: Option<f64>, total: Option<f64>, req: &Request) {
    let Some(total) = total.filter(|t| *t > 0.0) else { return };
    let options = TokenUsageOptions {
        model_id: model_id.map(str::to_string),
        prompt_tokens: prompt,
        completion_tokens: completion,
        ..Default::default()
    };
    if let Err(e) = update_user_token_usage(total, user_api_key, options).await {
        log_anyhow_error(&e, Some(req));
    }
}

/// Mutable state gathered while relaying a rewritten Responses SSE stream.
#[derive(Default)]
struct ResponsesStreamState {
    prompt_tokens: Option<f64>,
    completion_tokens: Option<f64>,
    total_tokens: Option<f64>,
    upstream_response_id: Option<String>,
    created_at: Option<f64>,
    output: Option<Vec<Value>>,
    output_text: String,
    tool_calls: Vec<Value>,
}

/// One parsed SSE event: update usage / stream state; returns the bytes to write in
/// rewrite mode.
fn process_sse_event(st: &mut ResponsesStreamState, family: NativeFamily, proxy_id: Option<&str>, data: &str, event_name: Option<&str>) -> Option<String> {
    if data.is_empty() {
        return None;
    }
    let rewrite = proxy_id.is_some();
    if rewrite && data == "[DONE]" {
        return Some(serialize_sse_event(None, "[DONE]"));
    }
    let mut outbound = data.to_string();
    if let Ok(parsed) = serde_json::from_str::<Value>(data) {
        let normalized = match parsed.get("response") {
            Some(r @ (Value::Object(_) | Value::Array(_))) => r,
            _ => &parsed,
        };
        let usage = extract_native_usage(family, normalized);
        if usage.prompt_tokens.is_some() {
            st.prompt_tokens = usage.prompt_tokens;
        }
        if usage.completion_tokens.is_some() {
            st.completion_tokens = usage.completion_tokens;
        }
        if usage.total_tokens.is_some() {
            st.total_tokens = usage.total_tokens;
        }
        if let Some(proxy_id) = proxy_id {
            if st.upstream_response_id.is_none() {
                st.upstream_response_id = trimmed_str(normalized.get("id"));
            }
            if let Some(Value::Number(n)) = normalized.get("created") {
                if let Some(f) = n.as_f64().filter(|f| f.is_finite()) {
                    st.created_at = Some(f.floor());
                }
            }
            if let Some(Value::Array(output)) = normalized.get("output") {
                st.output = Some(output.clone());
                for item in output {
                    collect_native_responses_tool_calls_from_item(&mut st.tool_calls, item);
                }
            }
            if matches!(event_name, Some("response.output_item.added") | Some("response.output_item.done")) {
                if let Some(item) = parsed.get("item") {
                    collect_native_responses_tool_calls_from_item(&mut st.tool_calls, item);
                }
            }
            if event_name == Some("response.function_call_arguments.done") {
                let mut call = Map::new();
                for (to, from) in [("id", "item_id"), ("call_id", "call_id"), ("name", "name"), ("arguments", "arguments")] {
                    if let Some(v) = parsed.get(from) {
                        call.insert(to.into(), v.clone());
                    }
                }
                call.insert("status".into(), json!("completed"));
                upsert_native_responses_tool_call(&mut st.tool_calls, &Value::Object(call));
            }
            let response = parsed.get("response");
            let delta = [
                parsed.get("output_text_delta"),
                response.and_then(|r| r.get("output_text_delta")),
                parsed.get("delta"),
                response.and_then(|r| r.get("delta")),
            ]
            .into_iter()
            .flatten()
            .find_map(Value::as_str)
            .unwrap_or("");
            if !delta.is_empty() {
                st.output_text.push_str(delta);
            }
            if let Some(Value::String(t)) = normalized.get("output_text") {
                st.output_text = t.clone();
            }
            if event_name == Some("response.completed") {
                if let Some(Value::String(t)) = response.and_then(|r| r.get("output_text")) {
                    st.output_text = t.clone();
                }
            }
            outbound = js_json_stringify(&rewrite_native_responses_event_payload(&parsed, proxy_id));
        }
    }
    rewrite.then(|| serialize_sse_event(event_name, &outbound))
}

/// Feed `bytes` to the parser and process the events it completed.
fn drain_sse_events(
    parser_events: &Arc<Mutex<Vec<(String, Option<String>)>>>,
    st: &mut ResponsesStreamState,
    family: NativeFamily,
    proxy_id: Option<&str>,
) -> Vec<String> {
    let events = std::mem::take(&mut *parser_events.lock());
    events.into_iter().filter_map(|(data, ev)| process_sse_event(st, family, proxy_id, &data, ev.as_deref())).collect()
}

fn is_transport_error(err: &anyhow::Error) -> bool {
    err.downcast_ref::<NativeTransportError>().is_some() || should_retry_native_transport_error(&err.to_string())
}

/// One upstream attempt against `provider`.
async fn run_attempt(ctx: &AttemptCtx<'_>, provider: &Value) -> anyhow::Result<AttemptOutcome> {
    let req = ctx.req;
    let res = ctx.res;
    let family = ctx.family;
    let pid = provider_id(provider);
    let provider_url = provider.get("provider_url").and_then(Value::as_str).unwrap_or("").trim().to_string();
    let provider_key = provider.get("apiKey").and_then(Value::as_str).unwrap_or("").trim().to_string();

    let query = strip_query_secret(ctx.query_string, ctx.user_api_key);
    let mut upstream_url = build_native_upstream_url(family, &provider_url, ctx.subpath, &query)?;
    if family == NativeFamily::Gemini {
        set_query_param(&mut upstream_url, "key", &provider_key);
    }
    let headers = build_upstream_headers(&req.headers, family, &provider_key, ctx.stream);
    let method = reqwest::Method::from_bytes(req.method.as_bytes()).map_err(|_| anyhow::anyhow!("Unsupported method"))?;
    let has_body = !(req.method == "GET" || req.method == "HEAD");
    let mut builder = native_upstream_client().request(method, upstream_url).headers(headers);
    if has_body {
        builder = builder.body(ctx.body.clone());
    }
    let timeout_ms = get_upstream_timeout_ms();
    let upstream = if timeout_ms > 0 {
        match tokio::time::timeout(std::time::Duration::from_millis(timeout_ms), builder.send()).await {
            Ok(r) => r.map_err(NativeTransportError::from_reqwest)?,
            Err(_) => return Err(NativeTransportError { message: format!("Request timed out after {timeout_ms}ms") }.into()),
        }
    } else {
        builder.send().await.map_err(NativeTransportError::from_reqwest)?
    };

    let status = upstream.status().as_u16();
    if !upstream.status().is_success() {
        let retry_after_header = upstream.headers().get("retry-after").and_then(|v| v.to_str().ok()).map(str::to_string);
        let mut body = UpstreamBody::new(upstream);
        let error_text = decode_text(&body.read_all(Some(MAX_UPSTREAM_ERROR_BODY_BYTES)).await?);
        let retry_after_ms = parse_retry_after_ms(retry_after_header.as_deref());
        let failover = should_try_next_native_provider(family, status, &error_text);
        if failover {
            mark_native_provider_cooldown(&pid, ctx.model_id, retry_after_ms);
        }
        log_error(
            &json!({
                "message": if failover { "Native provider passthrough request failed; trying next provider." } else { "Native provider passthrough request failed." },
                "family": family.as_str(),
                "providerId": pid,
                "modelId": ctx.model_id,
                "statusCode": status,
                "retryAfterMs": retry_after_ms,
                "failover": failover,
                "upstream": error_text,
            }),
            Some(req),
        );
        log_forge_trace("provider.error", || {
            json!({
                "requestId": req.request_id,
                "routedFamily": family.as_str(),
                "modelId": ctx.model_id,
                "providerId": pid,
                "statusCode": status,
                "retryAfterMs": retry_after_ms,
                "failover": failover,
                "errorPreview": error_text.chars().take(240).collect::<String>(),
            })
        });
        return Ok(AttemptOutcome::Failed(AttemptFailure {
            status_code: status,
            retry_after: retry_after_header,
            body: build_native_upstream_error_body(family, status, ctx.timestamp),
            failover,
        }));
    }

    res.status(status);
    copy_upstream_headers(upstream.headers(), res);
    let upstream_content_type = upstream.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();

    if upstream_content_type.contains("text/event-stream") {
        relay_sse(ctx, &pid, UpstreamBody::new(upstream)).await;
        return Ok(AttemptOutcome::Done);
    }

    if req.method == "HEAD" || status == 204 || status == 205 || status == 304 {
        res.end_empty();
        return Ok(AttemptOutcome::Done);
    }

    let treat_as_json = ctx.is_responses_route || is_explicit_json_content_type(&upstream_content_type);
    let mut body = UpstreamBody::new(upstream);
    if !treat_as_json {
        let mut wrote_any = false;
        loop {
            let next = tokio::select! {
                c = body.next_chunk() => c,
                _ = res.closed() => break,
            };
            match next {
                Ok(None) => break,
                Ok(Some(chunk)) => {
                    if chunk.is_empty() {
                        continue;
                    }
                    wrote_any = true;
                    if !res.write(chunk).await {
                        break;
                    }
                }
                Err(e) if !wrote_any && !res.started() => return Err(e.into()),
                Err(e) => {
                    log_error(
                        &json!({"message": "Native provider passthrough body failed mid-response.", "family": family.as_str(), "providerId": pid, "errorMessage": e.message}),
                        Some(req),
                    );
                    break;
                }
            }
        }
        res.end_empty();
        return Ok(AttemptOutcome::Done);
    }

    let raw = body.read_all(None).await?;
    let raw_text = decode_text(&raw);
    let parsed: Option<Value> = if raw_text.is_empty() { None } else { serde_json::from_str(&raw_text).ok() };
    match parsed {
        Some(parsed @ (Value::Object(_) | Value::Array(_))) => {
            let usage = extract_native_usage(family, &parsed);
            record_usage(ctx.user_api_key, ctx.model_id, usage.prompt_tokens, usage.completion_tokens, usage.total_tokens, req).await;
            let mut response_text = raw_text;
            if let (true, Some(history)) = (ctx.is_responses_route, ctx.history) {
                let upstream_response_id = trimmed_str(parsed.get("id"));
                let for_client = rewrite_native_responses_response_object(&parsed, &history.proxy_response_id);
                response_text = js_json_stringify(&for_client);
                persist_native_responses_history_entry(history, &for_client, ctx.model_id, req, family, &pid, upstream_response_id.as_deref()).await;
                log_forge_trace("responses.nonstream.final", || {
                    json!({
                        "requestId": req.request_id,
                        "routedFamily": family.as_str(),
                        "modelId": ctx.model_id,
                        "providerId": pid,
                        "proxyResponseId": history.proxy_response_id,
                        "upstreamResponseId": upstream_response_id,
                        "outputTextChars": for_client.get("output_text").and_then(Value::as_str).map(|s| s.encode_utf16().count()).unwrap_or(0),
                        "outputTypes": summarize_trace_output_items(for_client.get("output")),
                        "reasoningItems": count_trace_reasoning_items(for_client.get("output")),
                        "toolCallCount": count_trace_tool_calls(for_client.get("output")),
                        "status": for_client.get("status").and_then(Value::as_str),
                    })
                });
            }
            if ctx.is_responses_route && ctx.should_use_pin && !ctx.pin_key.is_empty() {
                save_native_responses_provider_pin(ctx.owner_scope, family, ctx.pin_key, &pid).await;
            }
            if res.get_header("Content-Type").map(|v| v.trim().is_empty()).unwrap_or(true) {
                res.set_header("Content-Type", "application/json");
            }
            res.end(Some(Bytes::from(response_text)));
        }
        _ => res.end(Some(Bytes::from(raw_text))),
    }
    Ok(AttemptOutcome::Done)
}

/// Relay an upstream SSE stream (raw bytes, or re-serialized events with proxy ids for
/// Responses), then account usage, pin the provider and persist history.
async fn relay_sse(ctx: &AttemptCtx<'_>, pid: &str, mut body: UpstreamBody) {
    let req = ctx.req;
    let res = ctx.res;
    let family = ctx.family;
    let rewrite = ctx.is_responses_route && ctx.history.is_some();
    let proxy_id: Option<String> = if rewrite { ctx.history.map(|h| h.proxy_response_id.clone()) } else { None };
    let events: Arc<Mutex<Vec<(String, Option<String>)>>> = Arc::new(Mutex::new(Vec::new()));
    let sink = events.clone();
    let mut parser = create_sse_data_parser(move |data, ev| sink.lock().push((data, ev)));
    let mut st = ResponsesStreamState::default();
    let mut client_gone = false;
    res.start_stream();

    'read: loop {
        let next = tokio::select! {
            c = body.next_chunk() => c,
            _ = res.closed() => {
                client_gone = true;
                break 'read;
            }
        };
        match next {
            Ok(None) => break,
            Ok(Some(chunk)) => {
                if chunk.is_empty() {
                    continue;
                }
                if !rewrite && !res.write(chunk.clone()).await {
                    client_gone = true;
                    break;
                }
                parser.feed_bytes(&chunk);
                for out in drain_sse_events(&events, &mut st, family, proxy_id.as_deref()) {
                    if !res.write(Bytes::from(out)).await {
                        client_gone = true;
                        break 'read;
                    }
                }
            }
            Err(e) => {
                log_error(
                    &json!({"message": "Native provider stream failed mid-response.", "family": family.as_str(), "providerId": pid, "modelId": ctx.model_id, "errorMessage": e.message}),
                    Some(req),
                );
                break;
            }
        }
    }
    // A final event without its terminating blank line.
    parser.feed("\n\n");
    for out in drain_sse_events(&events, &mut st, family, proxy_id.as_deref()) {
        if client_gone || !res.write(Bytes::from(out)).await {
            client_gone = true;
        }
    }

    record_usage(ctx.user_api_key, ctx.model_id, st.prompt_tokens, st.completion_tokens, st.total_tokens, req).await;
    if ctx.is_responses_route && ctx.should_use_pin && !ctx.pin_key.is_empty() {
        save_native_responses_provider_pin(ctx.owner_scope, family, ctx.pin_key, pid).await;
    }
    if let (true, Some(history)) = (ctx.is_responses_route, ctx.history) {
        if st.upstream_response_id.is_some() || st.output.is_some() || !st.output_text.is_empty() || !st.tool_calls.is_empty() {
            let mut payload = Map::new();
            payload.insert("id".into(), json!(history.proxy_response_id));
            if let Some(m) = ctx.model_id.filter(|m| !m.is_empty()) {
                payload.insert("model".into(), json!(m));
            }
            if let Some(c) = st.created_at {
                payload.insert("created".into(), js_num_value(c));
            }
            payload.insert("output".into(), st.output.clone().map(Value::Array).unwrap_or(Value::Null));
            payload.insert("output_text".into(), json!(st.output_text));
            if !st.tool_calls.is_empty() {
                payload.insert("tool_calls".into(), Value::Array(st.tool_calls.clone()));
            }
            persist_native_responses_history_entry(history, &Value::Object(payload), ctx.model_id, req, family, pid, st.upstream_response_id.as_deref()).await;
            let output_value = st.output.clone().map(Value::Array);
            log_forge_trace("responses.stream.final", || {
                json!({
                    "requestId": req.request_id,
                    "routedFamily": family.as_str(),
                    "modelId": ctx.model_id,
                    "providerId": pid,
                    "proxyResponseId": history.proxy_response_id,
                    "upstreamResponseId": st.upstream_response_id,
                    "outputTextChars": st.output_text.encode_utf16().count(),
                    "outputTypes": summarize_trace_output_items(output_value.as_ref()),
                    "reasoningItems": count_trace_reasoning_items(output_value.as_ref()),
                    "toolCallCount": if st.tool_calls.is_empty() { count_trace_tool_calls(output_value.as_ref()) } else { st.tool_calls.len() },
                    "totalTokens": st.total_tokens,
                })
            });
        }
    }
    if !res.completed() {
        res.end_empty();
    }
}

// ---------------------------------------------------------------------------
// The handler
// ---------------------------------------------------------------------------

/// `handleNativeProviderRequest(request, response)`
pub async fn handle_native_provider_request(req: &Request, res: &Response) {
    let timestamp = now_iso();
    if let Err(error) = handle_inner(req, res, &timestamp).await {
        let message = format!("{error:#}");
        let stack: Vec<String> = error.chain().skip(1).map(|c| c.to_string()).collect();
        log_error(
            &json!({
                "message": "Native provider passthrough request crashed.",
                "errorMessage": error.to_string(),
                "errorStack": if stack.is_empty() { Value::Null } else { json!(stack.join("\n")) },
            }),
            Some(req),
        );
        if res.started() {
            // Bytes already went out: a JSON error can't be added; just end the stream.
            res.end_empty();
            return;
        }
        let lower = message.to_lowercase();
        let code = backpressure_error_code(&error);
        let status: u16 = if matches!(code, Some("MEMORY_PRESSURE") | Some("QUEUE_OVERLOADED") | Some("QUEUE_WAIT_TIMEOUT")) {
            503
        } else if lower.contains("timed out") || lower.contains("abort") {
            504
        } else {
            502
        };
        if let Some(secs) = get_backpressure_retry_after_seconds(&error).filter(|s| *s > 0) {
            res.set_header("Retry-After", &secs.to_string());
        }
        let text = match status {
            503 if code == Some("MEMORY_PRESSURE") => "Service temporarily unavailable: server is under memory pressure. Retry in a few seconds.",
            503 => "Service temporarily unavailable: request queue is busy. Retry in a few seconds.",
            504 => "Native provider request timed out.",
            _ => "Native provider request failed before the upstream response was received.",
        };
        json_error(res, status, text, &timestamp);
    }
}

async fn handle_inner(req: &Request, res: &Response, timestamp: &str) -> anyhow::Result<()> {
    let requested_family_segment = crate::modules::error_classification::js_trim(req.param("family").unwrap_or("")).to_string();
    let auto_family_routing = is_auto_native_family_selector(&requested_family_segment);
    let content_type = get_header_value(&req.headers, "content-type").unwrap_or_default();
    let intake_label = if requested_family_segment.is_empty() { "unknown".to_string() } else { requested_family_segment.clone() };
    let body_buffer: Bytes = if req.method == "GET" || req.method == "HEAD" {
        Bytes::new()
    } else {
        let mut extra = Map::new();
        extra.insert("route".into(), json!(req.path));
        extra.insert("requestId".into(), json!(req.request_id));
        extra.insert("family".into(), json!(intake_label));
        let options = RequestBodyOptions { label: format!("native:{intake_label}:body-read"), extra: Some(extra), release_body_cache: None };
        with_buffered_request_body(req, options, |raw, _| async move { Ok(raw) }).await?
    };
    let parsed_body = normalize_json_body(&body_buffer, &content_type);
    let (subpath, query_string) = extract_native_subpath(req, &requested_family_segment);
    let is_models_list_route = req.method == "GET" && (subpath == "/models" || subpath == "/v1/models");
    let mut outbound_body = body_buffer.clone();
    let mut history_context: Option<NativeResponsesHistoryContext> = None;
    let mut chat_normalization: Option<ChatNormalizationInfo> = None;
    let mut input_normalization: Option<InputNormalizationInfo> = None;
    let mut reasoning_stripped_count = 0usize;
    let mut pinned_provider_id = String::new();
    let mut pinned_provider_selected = false;
    let mut pinned_provider_source = "";
    let mut owner_scope: Option<String> = None;
    let mut pin_key = String::new();
    let mut should_use_pin = false;
    let mut providers: Option<Arc<Value>> = None;
    let mut selected_provider_id = String::new();

    let mut family = canonicalize_native_family(&requested_family_segment);
    let mut model_id: Option<String> = None;
    let subpath_family_hint = if auto_family_routing { infer_native_family_from_subpath_heuristics(&subpath) } else { None };
    let empty_providers: Vec<Value> = Vec::new();

    if auto_family_routing {
        if is_models_list_route {
            family = Some(NativeFamily::Openai);
            res.set_header("X-AnyGPT-Routed-Family", "openai");
        } else {
            let loaded = data_manager().load(DataType::Providers).await;
            providers = Some(loaded.clone());
            model_id = extract_routing_model_id(parsed_body.as_ref(), &subpath, Some(&body_buffer), Some(&content_type));
            if let Some(m) = &model_id {
                let list: &[Value] = loaded.as_array().map(Vec::as_slice).unwrap_or(&empty_providers);
                family = infer_native_family_from_model_and_providers(m, list, true, subpath_family_hint);
                if family.is_none() {
                    json_error(res, 404, format!("Auto native routing could not resolve a compatible native protocol for model '{m}'."), timestamp);
                    return Ok(());
                }
            } else if subpath_family_hint.is_some() {
                family = normalize_auto_routed_native_family(subpath_family_hint);
            } else {
                json_error(
                    res,
                    400,
                    "Auto native routing requires either a routable protocol path or a model id in request body.model, multipart form-data field 'model', or path '/models/{id}'.",
                    timestamp,
                );
                return Ok(());
            }
            let Some(f) = family else {
                json_error(res, 404, "Auto native routing could not determine a native protocol family.", timestamp);
                return Ok(());
            };
            res.set_header("X-AnyGPT-Routed-Family", f.as_str());
        }
    } else {
        if family.is_none() {
            json_error(res, 404, format!("Unsupported native provider family '{requested_family_segment}'."), timestamp);
            return Ok(());
        }
        model_id = extract_routing_model_id(parsed_body.as_ref(), &subpath, Some(&body_buffer), Some(&content_type));
    }

    let Some(routed_family) = family else {
        json_error(res, 404, "Auto native routing could not determine a native protocol family.", timestamp);
        return Ok(());
    };
    let trace_client = detect_trace_client(req);

    if req.method == "GET" && is_native_models_list_subpath(routed_family, &subpath) {
        let payload = build_models_payload(req).await?;
        apply_response_headers(res, payload.headers());
        match payload {
            PreparedModelsPayload::Err { status_code, body, .. } => res.status(status_code).json(body),
            PreparedModelsPayload::Ok { serialized, .. } => {
                res.set_header("Content-Type", "application/json");
                res.end(Some(Bytes::from(serialized)));
            }
        }
        return Ok(());
    }

    let is_native_responses_route = routed_family.is_openai_compatible() && is_openai_responses_subpath(&subpath);
    let is_native_openai_chat_route = routed_family.is_openai_compatible() && is_openai_chat_completions_subpath(&subpath);
    let is_strict_native_openai_chat_route = routed_family == NativeFamily::Openai && is_native_openai_chat_route;
    let strict = *NATIVE_STRICT_PASSTHROUGH;

    if is_strict_native_openai_chat_route {
        res.set_header("X-AnyGPT-Native-Proxy-Mode", "strict-passthrough");
        if !strict {
            json_error(
                res,
                409,
                "native/openai chat requires strict passthrough. Re-enable NATIVE_STRICT_PASSTHROUGH or use /v1/chat/completions for AnyGPT-managed normalization.",
                timestamp,
            );
            return Ok(());
        }
    }

    if is_native_openai_chat_route && !strict {
        if let Some(parsed @ Value::Object(_)) = &parsed_body {
            match normalize_native_openai_chat_payload(parsed, trace_client.as_deref()) {
                Ok(normalized) => {
                    chat_normalization = Some(ChatNormalizationInfo {
                        raw_message_count: normalized.raw_message_count,
                        normalized_message_count: normalized.normalized_message_count,
                        collapsed: normalized.collapsed || normalized.truncated,
                        max_messages_applied: normalized.max_messages_applied,
                    });
                    model_id = Some(normalized.model_id.clone());
                    outbound_body = Bytes::from(js_json_stringify(&normalized.payload));
                }
                Err(e) => {
                    let msg = e.to_string();
                    json_error(res, 400, if msg.is_empty() { "Bad Request: invalid chat completions payload.".to_string() } else { msg }, timestamp);
                    return Ok(());
                }
            }
        }
    }

    let auto_route = auto_family_routing;
    if is_native_responses_route {
        if let Some(Value::Object(parsed_obj)) = &parsed_body {
            let source = if strict { Value::Object(parsed_obj.clone()) } else { sanitize_openai_response_tool_schemas(&Value::Object(parsed_obj.clone())) };
            let mut outbound_payload: Map<String, Value> = source.as_object().cloned().unwrap_or_default();
            let mut mutated = false;
            let mut inline_plan: Option<ResponsesHistoryStoragePlan> = None;
            let mut stripped = 0usize;
            owner_scope = build_native_responses_owner_scope(req).await;
            should_use_pin = should_strip_native_responses_reasoning_items(trace_client.as_deref(), routed_family);
            pin_key = if should_use_pin { extract_native_responses_provider_pin_thread_key(&outbound_payload, req) } else { String::new() };
            let has_input = outbound_payload.contains_key("input");
            let mut input_delta: Vec<Value> = Vec::new();
            let mut expanded_input_delta: Vec<Value>;
            if has_input {
                let raw_input = outbound_payload.get("input").cloned().unwrap_or(Value::Null);
                match normalize_native_responses_input(&raw_input) {
                    Ok(delta) => {
                        input_delta = delta;
                        if !strict {
                            let prev = outbound_payload.get("previous_response_id").and_then(Value::as_str);
                            let normalized = normalize_native_responses_input_for_upstream(
                                &input_delta,
                                model_id.as_deref(),
                                prev,
                                outbound_payload.get("tools"),
                                outbound_payload.get("tool_choice"),
                            );
                            input_delta = normalized.input;
                            input_normalization = Some(InputNormalizationInfo {
                                raw_count: normalized.raw_count,
                                normalized_count: normalized.normalized_count,
                                collapsed: normalized.collapsed,
                            });
                            outbound_payload.insert("input".into(), Value::Array(input_delta.clone()));
                            mutated = true;
                        } else {
                            input_normalization =
                                Some(InputNormalizationInfo { raw_count: input_delta.len(), normalized_count: input_delta.len(), collapsed: false });
                        }
                    }
                    Err(e) => {
                        json_error(res, 400, e.to_string(), timestamp);
                        return Ok(());
                    }
                }
            }

            let mut merged_input = input_delta.clone();
            let mut outbound_input = input_delta.clone();
            let mut previous_entry = None;
            let mut continuation_mode: &'static str = "fresh";
            let previous_response_id = trimmed_str(outbound_payload.get("previous_response_id")).unwrap_or_default();

            if !previous_response_id.is_empty() {
                let loaded = load_responses_history_entry(&previous_response_id).await;
                let Some(entry) = loaded.filter(|e| is_native_responses_history_entry_usable(e, owner_scope.as_deref())) else {
                    json_error(res, 400, format!("Previous response with id '{previous_response_id}' not found."), timestamp);
                    return Ok(());
                };
                pinned_provider_id = entry.provider_id.as_deref().map(str::trim).unwrap_or("").to_string();
                if selected_provider_id.is_empty() {
                    let loaded = match &providers {
                        Some(p) => p.clone(),
                        None => data_manager().load(DataType::Providers).await,
                    };
                    providers = Some(loaded.clone());
                    let list: &[Value] = loaded.as_array().map(Vec::as_slice).unwrap_or(&empty_providers);
                    let candidates = list_native_provider_candidates(list, routed_family, model_id.as_deref(), auto_route);
                    if let Some(pinned) = find_native_provider_candidate_by_id(&candidates, &pinned_provider_id) {
                        selected_provider_id = provider_id(pinned);
                        pinned_provider_selected = true;
                        pinned_provider_source = "previous_response_id";
                    } else {
                        let available = candidates.iter().find(|p| !is_native_provider_cooling_down(&provider_id(p), model_id.as_deref())).copied();
                        let pre = available.or_else(|| select_best_native_provider(list, routed_family, model_id.as_deref(), auto_route));
                        selected_provider_id = pre.map(provider_id).unwrap_or_default();
                    }
                }
                if can_use_native_responses_upstream_continuation(&entry, owner_scope.as_deref(), routed_family, &selected_provider_id) {
                    continuation_mode = "native-upstream";
                    outbound_payload.insert("previous_response_id".into(), json!(entry.upstream_response_id.clone().unwrap_or_default()));
                    mutated = true;
                } else {
                    match merge_responses_history_input(&entry, &input_delta).await {
                        Ok(merged) => {
                            input_delta = merged.input_delta.clone();
                            merged_input = merged.input.clone();
                            outbound_input = merged.input;
                            outbound_payload.shift_remove("previous_response_id");
                            mutated = true;
                            continuation_mode = "replay";
                        }
                        Err(e) => {
                            let msg = e.to_string();
                            json_error(res, 400, if msg.is_empty() { "Stored responses history could not be reconstructed.".to_string() } else { msg }, timestamp);
                            return Ok(());
                        }
                    }
                }
                previous_entry = Some(entry);
            }

            if !pinned_provider_selected && should_use_pin && !pin_key.is_empty() {
                let sticky = load_native_responses_provider_pin(owner_scope.as_deref(), routed_family, &pin_key).await;
                if !sticky.is_empty() {
                    let loaded = match &providers {
                        Some(p) => p.clone(),
                        None => data_manager().load(DataType::Providers).await,
                    };
                    providers = Some(loaded.clone());
                    let list: &[Value] = loaded.as_array().map(Vec::as_slice).unwrap_or(&empty_providers);
                    let candidates = list_native_provider_candidates(list, routed_family, model_id.as_deref(), auto_route);
                    if let Some(p) = find_native_provider_candidate_by_id(&candidates, &sticky) {
                        selected_provider_id = provider_id(p);
                        pinned_provider_id = selected_provider_id.clone();
                        pinned_provider_selected = true;
                        pinned_provider_source = "thread_key";
                    }
                }
            }

            let expanded = expand_responses_compaction_items(&Value::Array(outbound_input.clone()))
                .and_then(|o| Ok((o, expand_responses_compaction_items(&Value::Array(input_delta.clone()))?)));
            match expanded {
                Ok((o, d)) => {
                    outbound_input = o.as_array().cloned().unwrap_or_default();
                    expanded_input_delta = d.as_array().cloned().unwrap_or_default();
                    if has_native_responses_compaction_items(&merged_input) || has_native_responses_compaction_items(&input_delta) {
                        mutated = true;
                    }
                }
                Err(e) => {
                    let msg = e.to_string();
                    json_error(res, 400, if msg.is_empty() { "Compaction input could not be decoded.".to_string() } else { msg }, timestamp);
                    return Ok(());
                }
            }
            if should_use_pin && !pinned_provider_selected {
                let (kept, count) = strip_native_responses_reasoning_items(&outbound_input);
                let (kept_delta, _) = strip_native_responses_reasoning_items(&expanded_input_delta);
                outbound_input = kept;
                expanded_input_delta = kept_delta;
                stripped = count;
                if stripped > 0 {
                    mutated = true;
                }
            }

            let threshold = resolve_responses_compaction_threshold(&context_management_of(&Value::Object(parsed_obj.clone())));
            if let Some(threshold) = threshold.filter(|t| *t > 0) {
                if outbound_input.len() > 1 {
                    let full = outbound_input.clone();
                    let keep_tail = (!previous_response_id.is_empty() && !expanded_input_delta.is_empty() && full.len() > expanded_input_delta.len())
                        .then_some(expanded_input_delta.len() as f64);
                    let keep_start = find_responses_compaction_keep_start_index(&full, keep_tail).min(full.len());
                    let head = full[..keep_start].to_vec();
                    let tail = full[keep_start..].to_vec();
                    let estimated = estimate_responses_compaction_tokens(&Value::Array(full.clone()));
                    if estimated > threshold as f64 && !head.is_empty() && !tail.is_empty() {
                        let item = create_responses_compaction_item(
                            model_id.as_deref().filter(|m| !m.is_empty()),
                            &build_responses_compaction_summary(&Value::Array(head.clone())),
                            head.len() as f64,
                            (now_ms() as f64 / 1000.0).floor(),
                        );
                        let mut compacted = vec![item];
                        compacted.extend(tail);
                        outbound_input = expand_responses_compaction_items(&Value::Array(compacted.clone()))?.as_array().cloned().unwrap_or_default();
                        merged_input = compacted.clone();
                        inline_plan = Some(ResponsesHistoryStoragePlan { input: Some(compacted), replay_depth: 1.0, compacted: true, ..Default::default() });
                        mutated = true;
                    }
                }
            }
            if let Some(info) = input_normalization.as_mut() {
                info.normalized_count = outbound_input.len();
                info.collapsed = info.collapsed || inline_plan.is_some() || outbound_input.len() < info.raw_count;
            }
            if stripped > 0 {
                reasoning_stripped_count = stripped;
                let raw_count = input_normalization.map(|i| i.raw_count).filter(|c| *c > 0).unwrap_or(input_delta.len());
                input_normalization = Some(InputNormalizationInfo { raw_count, normalized_count: outbound_input.len(), collapsed: true });
            }

            history_context = Some(NativeResponsesHistoryContext {
                proxy_response_id: create_responses_item_id("resp"),
                owner_scope: owner_scope.clone(),
                input_delta: input_delta.clone(),
                merged_input,
                previous_entry,
                continuation_mode,
                storage_plan_override: inline_plan,
            });
            if has_input {
                outbound_payload.insert("input".into(), Value::Array(outbound_input));
            }
            if mutated {
                outbound_body = Bytes::from(js_json_stringify(&Value::Object(outbound_payload)));
            }
        }
    }

    let stream = get_header_value(&req.headers, "accept").is_some_and(|a| a.contains("text/event-stream"))
        || parsed_body.as_ref().and_then(|b| b.get("stream")) == Some(&Value::Bool(true));

    log_forge_trace("request.start", || {
        let pb = parsed_body.as_ref();
        json!({
            "requestId": req.request_id,
            "method": req.method,
            "path": req.path,
            "url": req.url,
            "requestedFamily": requested_family_segment,
            "routedFamily": routed_family.as_str(),
            "client": trace_client,
            "userAgent": read_trace_header(req, "user-agent"),
            "xClient": read_trace_header(req, "x-client"),
            "internalClient": read_trace_header(req, "x-anygpt-internal-client"),
            "accept": read_trace_header(req, "accept"),
            "contentType": content_type,
            "modelId": model_id,
            "stream": stream,
            "isNativeModelsListRoute": false,
            "isNativeResponsesRoute": is_native_responses_route,
            "previousResponseId": pb.and_then(|b| trimmed_str(b.get("previous_response_id"))),
            "inputItems": match &history_context {
                Some(h) => Some(h.input_delta.len()),
                None => pb.and_then(|b| b.get("input")).and_then(Value::as_array).map(|a| a.len()),
            },
            "mergedInputItems": history_context.as_ref().map(|h| h.merged_input.len()),
            "responsesContinuationMode": history_context.as_ref().map(|h| h.continuation_mode),
            "responsesPinnedProviderId": (!pinned_provider_id.is_empty()).then_some(pinned_provider_id.clone()),
            "responsesPinnedProviderSelected": pinned_provider_selected.then_some(true),
            "responsesPinnedProviderSource": (!pinned_provider_source.is_empty()).then_some(pinned_provider_source),
            "toolsCount": pb.and_then(|b| b.get("tools")).and_then(Value::as_array).map(|a| a.len()),
            "chatMessagesRaw": chat_normalization.map(|c| c.raw_message_count),
            "chatMessagesNormalized": chat_normalization.map(|c| c.normalized_message_count),
            "chatMessagesCollapsed": chat_normalization.map(|c| c.collapsed),
            "chatMaxMessagesApplied": chat_normalization.map(|c| c.max_messages_applied),
            "responsesInputRaw": input_normalization.map(|i| i.raw_count),
            "responsesInputNormalized": input_normalization.map(|i| i.normalized_count),
            "responsesInputCollapsed": input_normalization.map(|i| i.collapsed),
            "responsesReasoningStripped": (reasoning_stripped_count > 0).then_some(reasoning_stripped_count),
        })
    });

    if let (Some(m), Some(tier)) = (model_id.as_deref().filter(|m| !m.is_empty()), req.tier_limits()) {
        if !is_model_allowed_for_tier(m, Some(&tier)) {
            let details = build_model_access_error(m, Some(&tier));
            let status = details.get("statusCode").and_then(Value::as_u64).unwrap_or(403) as u16;
            res.status(status).json(json!({"error": details, "timestamp": timestamp}));
            return Ok(());
        }
    }

    let providers_arc = match providers.take() {
        Some(p) => p,
        None => data_manager().load(DataType::Providers).await,
    };
    let provider_list: &[Value] = providers_arc.as_array().map(Vec::as_slice).unwrap_or(&empty_providers);
    let model_ref = model_id.as_deref().filter(|m| !m.is_empty());
    let candidates = list_native_provider_candidates(provider_list, routed_family, model_ref, auto_route);
    let pinned_responses_provider = if is_native_responses_route && !selected_provider_id.is_empty() {
        find_native_provider_candidate_by_id(&candidates, &selected_provider_id)
    } else {
        None
    };
    let available: Vec<&Value> = candidates.iter().copied().filter(|p| !is_native_provider_cooling_down(&provider_id(p), model_ref)).collect();
    let provider = pinned_responses_provider
        .or_else(|| available.first().copied())
        .or_else(|| select_best_native_provider(provider_list, routed_family, model_ref, auto_route));
    let Some(provider) = provider else {
        let model_suffix = model_ref.map(|m| format!(" for model '{m}'")).unwrap_or_default();
        let message = if auto_family_routing {
            let from_path = if subpath_family_hint.is_some() { format!(" from path '{subpath}'") } else { String::new() };
            format!(
                "Auto native routing resolved protocol '{}'{from_path}, but no active compatible provider is available{model_suffix}.",
                routed_family.as_str()
            )
        } else {
            format!("No active {}-compatible provider is available{model_suffix}.", routed_family.as_str())
        };
        json_error(res, 404, message, timestamp);
        return Ok(());
    };
    let attempt_providers: Vec<&Value> = if is_native_responses_route || available.is_empty() { vec![provider] } else { available.clone() };
    let selected = provider_id(provider);
    log_forge_trace("provider.select", || {
        json!({
            "requestId": req.request_id,
            "routedFamily": routed_family.as_str(),
            "modelId": model_ref,
            "candidateCount": attempt_providers.len(),
            "providerId": selected,
            "pinnedProviderId": (!pinned_provider_id.is_empty()).then_some(pinned_provider_id.clone()),
            "pinnedProviderSelected": pinned_responses_provider
                .is_some_and(|p| !pinned_provider_id.is_empty() && provider_id(p) == pinned_provider_id)
                .then_some(true),
            "pinnedProviderSource": (!pinned_provider_source.is_empty()).then_some(pinned_provider_source),
        })
    });

    let user_api_key = req.api_key().unwrap_or_default();
    let lane = if is_native_responses_route { RequestQueueLane::Responses } else { RequestQueueLane::Shared };
    let permit = get_request_queue_for_lane(lane).acquire().await?;
    let ctx = AttemptCtx {
        req,
        res,
        family: routed_family,
        subpath: &subpath,
        query_string: &query_string,
        body: &outbound_body,
        stream,
        model_id: model_ref,
        is_responses_route: is_native_responses_route,
        history: history_context.as_ref(),
        should_use_pin,
        pin_key: &pin_key,
        owner_scope: owner_scope.as_deref(),
        user_api_key: &user_api_key,
        timestamp,
    };

    let mut last_failure: Option<AttemptFailure> = None;
    for attempt_provider in attempt_providers {
        match run_attempt(&ctx, attempt_provider).await {
            Ok(AttemptOutcome::Done) => {
                drop(permit);
                return Ok(());
            }
            Ok(AttemptOutcome::Failed(failure)) => {
                if failure.failover {
                    last_failure = Some(failure);
                    continue;
                }
                if let Some(ra) = &failure.retry_after {
                    res.set_header("Retry-After", ra);
                }
                res.status(failure.status_code).json(failure.body);
                drop(permit);
                return Ok(());
            }
            Err(error) => {
                if res.started() {
                    log_anyhow_error(&error, Some(req));
                    res.end_empty();
                    drop(permit);
                    return Ok(());
                }
                if !is_transport_error(&error) {
                    drop(permit);
                    return Err(error);
                }
                let pid = provider_id(attempt_provider);
                mark_native_provider_cooldown(&pid, model_ref, None);
                log_error(
                    &json!({
                        "message": "Native provider passthrough transport failed; trying next provider.",
                        "family": routed_family.as_str(),
                        "providerId": pid,
                        "modelId": model_ref,
                        "errorMessage": error.to_string(),
                    }),
                    Some(req),
                );
                last_failure = Some(AttemptFailure {
                    status_code: 502,
                    retry_after: None,
                    body: json!({"error": "Native provider request failed before the upstream response was received.", "timestamp": timestamp}),
                    failover: true,
                });
            }
        }
    }
    drop(permit);

    if let Some(failure) = last_failure {
        res.status(failure.status_code);
        if let Some(ra) = &failure.retry_after {
            res.set_header("Retry-After", ra);
        }
        res.json(failure.body);
        return Ok(());
    }
    let model_suffix = model_ref.map(|m| format!(" for model '{m}'")).unwrap_or_default();
    json_error(res, 503, format!("All {}-compatible providers are temporarily unavailable{model_suffix}.", routed_family.as_str()), timestamp);
    Ok(())
}

/// `nativeProviderRouter`: mount at `/native`.
pub fn native_provider_router() -> Router {
    let mut router = Router::new();
    router.options("/:family", vec![send_native_preflight_response()]);
    router.options("/:family/*", vec![send_native_preflight_response()]);
    let native_handlers = || -> Vec<Handler> {
        vec![
            native_cors_middleware(),
            auth_and_usage_middleware(),
            rate_limit_middleware(),
            handler(|req, res| async move {
                handle_native_provider_request(&req, &res).await;
                Ok(())
            }),
        ]
    };
    for method in [Method::Get, Method::Post, Method::Put, Method::Patch, Method::Delete, Method::Head] {
        router.route(method, "/:family", native_handlers());
        router.route(method, "/:family/*", native_handlers());
    }
    router
}
