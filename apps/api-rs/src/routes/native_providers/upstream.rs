//! Upstream URL / header construction and body reading for `routes/nativeProviders.ts`.

use std::time::Duration;

use bytes::Bytes;
use futures::stream::BoxStream;
use futures::StreamExt;
use http::{HeaderMap, HeaderName, HeaderValue};
use indexmap::IndexMap;
use once_cell::sync::Lazy;

use super::family::NativeFamily;
use crate::modules::openai_request_support::get_header_value;
use crate::support::compat::Response;
use crate::support::env;
use crate::support::js::js_number_str;

/// `HOP_BY_HOP_RESPONSE_HEADERS`
pub const HOP_BY_HOP_HEADERS: &[&str] =
    &["connection", "content-length", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade"];

/// `SAFE_NATIVE_RESPONSE_HEADERS`: the only upstream response headers passed back.
pub const SAFE_NATIVE_RESPONSE_HEADERS: &[&str] = &["cache-control", "content-disposition", "content-type", "retry-after"];

/// Request headers never forwarded upstream. The TS list (hop-by-hop, `host`, the
/// client's credentials in `authorization` / `x-api-key` / `x-goog-api-key`,
/// `content-length`) plus:
/// - `cookie` and `api-key`, which can carry the client's own credentials;
/// - `accept-encoding`, so the upstream only uses encodings this client decodes
///   (an unknown encoding would reach the client without its `content-encoding`);
/// - `expect` / `proxy-connection`, and the proxy identity headers
///   (`forwarded`, `x-forwarded-*`, `x-real-ip`, `cf-connecting-ip`, `true-client-ip`),
///   which would leak the end user's IP to third-party providers.
const EXTRA_BLOCKED_REQUEST_HEADERS: &[&str] = &[
    "host",
    "authorization",
    "x-api-key",
    "x-goog-api-key",
    "api-key",
    "cookie",
    "accept-encoding",
    "expect",
    "proxy-connection",
    "forwarded",
    "x-real-ip",
    "cf-connecting-ip",
    "true-client-ip",
];

fn read_env_number(name: &str, fallback: f64) -> f64 {
    match env::raw(name) {
        None => fallback,
        Some(raw) => {
            let v = js_number_str(&raw);
            if v.is_finite() && v >= 0.0 {
                v
            } else {
                fallback
            }
        }
    }
}

/// Upstream client for the passthrough: the shared client's pool settings, but
/// redirects are not followed. A redirect would re-send the provider credential
/// (`x-api-key`, or Gemini's `?key=`) to whatever host the upstream named, and would let
/// an upstream bounce the gateway into internal addresses whose responses are then
/// relayed to the client. Redirect responses are treated as upstream failures.
static NATIVE_UPSTREAM_CLIENT: Lazy<reqwest::Client> = Lazy::new(|| {
    reqwest::Client::builder()
        .pool_max_idle_per_host(read_env_number("UPSTREAM_POOL_MAX_IDLE_PER_HOST", 256.0) as usize)
        .pool_idle_timeout(Duration::from_secs(90))
        .tcp_nodelay(true)
        .tcp_keepalive(Duration::from_secs(30))
        .connect_timeout(Duration::from_secs(read_env_number("UPSTREAM_CONNECT_TIMEOUT_SECONDS", 15.0) as u64))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap_or_else(|_| crate::modules::http::http_client_no_redirect().clone())
});

pub fn native_upstream_client() -> &'static reqwest::Client {
    &NATIVE_UPSTREAM_CLIENT
}

/// Idle timeout while reading an upstream body (`NATIVE_UPSTREAM_IDLE_TIMEOUT_MS`, else
/// `PROVIDER_STREAM_IDLE_TIMEOUT_MS`, default 90 s, minimum 1 s; `0` disables).
pub static NATIVE_UPSTREAM_IDLE_TIMEOUT_MS: Lazy<u64> = Lazy::new(|| {
    let raw = env::raw("NATIVE_UPSTREAM_IDLE_TIMEOUT_MS").or_else(|| env::raw("PROVIDER_STREAM_IDLE_TIMEOUT_MS"));
    let parsed = raw.map(|r| js_number_str(&r)).unwrap_or(f64::NAN);
    if parsed == 0.0 {
        return 0;
    }
    if parsed.is_finite() && parsed > 0.0 {
        parsed.floor().max(1_000.0) as u64
    } else {
        90_000
    }
});

/// Largest upstream error body read for logging (the rest is discarded).
pub const MAX_UPSTREAM_ERROR_BODY_BYTES: usize = 1024 * 1024;

/// A transport-level failure talking to the upstream (message mirrors what the TS
/// matched on: `fetch failed`, `timed out`, ...). The URL is never included, because
/// Gemini's carries the provider key.
#[derive(Debug, Clone, thiserror::Error)]
#[error("{message}")]
pub struct NativeTransportError {
    pub message: String,
}

impl NativeTransportError {
    pub fn from_reqwest(err: reqwest::Error) -> Self {
        let err = err.without_url();
        if err.is_timeout() {
            return NativeTransportError { message: "Request timed out".into() };
        }
        let mut chain = err.to_string();
        let mut source = std::error::Error::source(&err);
        while let Some(s) = source {
            chain.push_str(": ");
            chain.push_str(&s.to_string());
            source = s.source();
        }
        NativeTransportError { message: format!("fetch failed: {chain}") }
    }
}

/// Result of `splitProviderBase`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderBase {
    pub origin: String,
    pub prefix_path: String,
    pub version_path: String,
}

/// `/^(.*?)(\/v\d+(?:beta)?)(?:\/.*)?$/i` on a path: (prefix, version).
fn split_version_segment(path: &str) -> Option<(&str, &str)> {
    let b = path.as_bytes();
    for (i, _) in path.match_indices('/') {
        let mut j = i + 1;
        if j >= b.len() || !(b[j] == b'v' || b[j] == b'V') {
            continue;
        }
        j += 1;
        let digits_start = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j == digits_start {
            continue;
        }
        let ends_at = |k: usize| k == b.len() || b[k] == b'/';
        if path.get(j..j + 4).is_some_and(|s| s.eq_ignore_ascii_case("beta")) && ends_at(j + 4) {
            return Some((&path[..i], &path[i..j + 4]));
        }
        if ends_at(j) {
            return Some((&path[..i], &path[i..j]));
        }
    }
    None
}

/// `splitProviderBase(family, providerUrl)`
pub fn split_provider_base(family: NativeFamily, provider_url: &str) -> anyhow::Result<ProviderBase> {
    let parsed = url::Url::parse(provider_url).map_err(|_| anyhow::anyhow!("Invalid URL"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        anyhow::bail!("Invalid URL");
    }
    let trimmed = parsed.path().trim_end_matches('/');
    let (prefix, version) = match split_version_segment(trimmed) {
        Some((p, v)) => (if p.is_empty() || p == "/" { String::new() } else { p.to_string() }, Some(v.to_string())),
        None => (String::new(), None),
    };
    let version_path = version.unwrap_or_else(|| if family == NativeFamily::Gemini { "/v1beta".into() } else { "/v1".into() });
    Ok(ProviderBase { origin: parsed.origin().ascii_serialization(), prefix_path: prefix, version_path })
}

/// `joinUrlPath(...segments)`
fn join_url_path(segments: &[&str]) -> String {
    segments
        .iter()
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_start_matches('/').trim_end_matches('/'))
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("/")
}

/// `/^\/upload\/v\d+(?:beta)?(?:\/|$)/i`
fn is_gemini_upload_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    let Some(rest) = lower.strip_prefix("/upload/v") else { return false };
    let digits = rest.chars().take_while(|c| c.is_ascii_digit()).count();
    if digits == 0 {
        return false;
    }
    let rest = &rest[digits..];
    let rest = rest.strip_prefix("beta").filter(|r| r.is_empty() || r.starts_with('/')).unwrap_or(rest);
    rest.is_empty() || rest.starts_with('/')
}

/// `buildNativeUpstreamUrl(family, providerUrl, subpath, queryString)`. The result
/// always stays on the provider's origin (a crafted sub-path cannot change the host).
pub fn build_native_upstream_url(family: NativeFamily, provider_url: &str, subpath: &str, query_string: &str) -> anyhow::Result<url::Url> {
    let base = split_provider_base(family, provider_url)?;
    let normalized_subpath = if subpath.trim().is_empty() {
        "/".to_string()
    } else if subpath.starts_with('/') {
        subpath.to_string()
    } else {
        format!("/{subpath}")
    };
    let bypass_version = family == NativeFamily::Gemini && is_gemini_upload_path(&normalized_subpath);
    let starts_with_version = {
        let b = normalized_subpath.as_bytes();
        b.len() >= 3 && b[0] == b'/' && (b[1] == b'v' || b[1] == b'V') && b[2].is_ascii_digit()
    };
    let path = if bypass_version {
        if base.prefix_path.is_empty() {
            normalized_subpath.clone()
        } else {
            format!("/{}", join_url_path(&[&base.prefix_path, &normalized_subpath]))
        }
    } else if !starts_with_version {
        format!("/{}", join_url_path(&[&base.prefix_path, &base.version_path, &normalized_subpath]))
    } else if !base.prefix_path.is_empty() {
        format!("/{}", join_url_path(&[&base.prefix_path, &normalized_subpath]))
    } else {
        normalized_subpath.clone()
    };
    let origin = url::Url::parse(&base.origin).map_err(|_| anyhow::anyhow!("Invalid URL"))?;
    // `path` always starts with a single '/', but resolve it as a path only: anything
    // that would make the URL parser read an authority (`//host`, `/\host`) is rejected.
    if path.starts_with("//") || path.starts_with("/\\") {
        anyhow::bail!("Invalid upstream path");
    }
    let mut upstream = origin.join(&path).map_err(|_| anyhow::anyhow!("Invalid URL"))?;
    if upstream.origin() != origin.origin() {
        anyhow::bail!("Invalid upstream path");
    }
    if !query_string.is_empty() {
        let q = query_string.strip_prefix('?').unwrap_or(query_string);
        upstream.set_query(Some(q));
    }
    Ok(upstream)
}

/// The query string without any parameter whose value is `secret` (the client's own
/// AnyGPT key); unchanged (byte for byte) when there is none.
pub fn strip_query_secret(query: &str, secret: &str) -> String {
    let secret = secret.trim();
    if secret.is_empty() || query.is_empty() {
        return query.to_string();
    }
    let pairs: Vec<(String, String)> = form_urlencoded::parse(query.as_bytes()).into_owned().collect();
    if !pairs.iter().any(|(_, v)| v.trim() == secret) {
        return query.to_string();
    }
    form_urlencoded::Serializer::new(String::new()).extend_pairs(pairs.iter().filter(|(_, v)| v.trim() != secret)).finish()
}

/// `url.searchParams.set('key', value)`
pub fn set_query_param(url: &mut url::Url, name: &str, value: &str) {
    let pairs: Vec<(String, String)> = url.query_pairs().into_owned().collect();
    let mut out: Vec<(String, String)> = Vec::with_capacity(pairs.len() + 1);
    let mut set = false;
    for (k, v) in pairs {
        if k == name {
            if !set {
                out.push((k, value.to_string()));
                set = true;
            }
        } else {
            out.push((k, v));
        }
    }
    if !set {
        out.push((name.to_string(), value.to_string()));
    }
    url.query_pairs_mut().clear().extend_pairs(out);
}

fn is_blocked_request_header(name: &str, connection_tokens: &[String]) -> bool {
    HOP_BY_HOP_HEADERS.contains(&name)
        || EXTRA_BLOCKED_REQUEST_HEADERS.contains(&name)
        || name.starts_with("x-forwarded-")
        || connection_tokens.iter().any(|t| t == name)
}

/// `buildUpstreamHeaders(request, family, provider, stream)`: the client's headers
/// minus credentials / hop-by-hop headers, plus the provider credential.
pub fn build_upstream_headers(request_headers: &IndexMap<String, String>, family: NativeFamily, provider_key: &str, stream: bool) -> HeaderMap {
    let connection_tokens: Vec<String> = request_headers
        .get("connection")
        .map(|c| c.split(',').map(|t| t.trim().to_ascii_lowercase()).filter(|t| !t.is_empty()).collect())
        .unwrap_or_default();
    let mut headers = HeaderMap::new();
    for (name, value) in request_headers {
        let normalized = name.to_ascii_lowercase();
        if is_blocked_request_header(&normalized, &connection_tokens) {
            continue;
        }
        if let (Ok(n), Ok(v)) = (HeaderName::from_bytes(normalized.as_bytes()), HeaderValue::from_str(value)) {
            headers.insert(n, v);
        }
    }
    if stream && !headers.contains_key(http::header::ACCEPT) {
        headers.insert(http::header::ACCEPT, HeaderValue::from_static("text/event-stream"));
    }
    let key = provider_key.trim();
    let set = |headers: &mut HeaderMap, name: &'static str, value: &str| {
        if let Ok(v) = HeaderValue::from_str(value) {
            headers.insert(HeaderName::from_static(name), v);
        }
    };
    match family {
        NativeFamily::Anthropic => {
            set(&mut headers, "x-api-key", key);
            let version = get_header_value(request_headers, "anthropic-version")
                .or_else(|| env::raw("ANTHROPIC_VERSION").filter(|v| !v.is_empty()))
                .unwrap_or_else(|| "2023-06-01".into());
            set(&mut headers, "anthropic-version", &version);
            if let Some(beta) = get_header_value(request_headers, "anthropic-beta") {
                set(&mut headers, "anthropic-beta", &beta);
            }
        }
        NativeFamily::Openai | NativeFamily::Openrouter | NativeFamily::Deepseek | NativeFamily::Xai => {
            set(&mut headers, "authorization", &format!("Bearer {key}"));
        }
        NativeFamily::Gemini => {
            headers.remove(http::header::AUTHORIZATION);
            headers.remove("x-api-key");
            headers.remove("x-goog-api-key");
        }
    }
    headers
}

/// `copyUpstreamHeaders(upstreamHeaders, response)`: only the safe list.
pub fn copy_upstream_headers(upstream: &HeaderMap, res: &Response) {
    for name in SAFE_NATIVE_RESPONSE_HEADERS {
        let values: Vec<&str> = upstream.get_all(*name).iter().filter_map(|v| v.to_str().ok()).collect();
        if values.is_empty() {
            continue;
        }
        res.set_header(name, &values.join(", "));
    }
}

/// `isExplicitJsonContentType(contentType)`
pub fn is_explicit_json_content_type(content_type: &str) -> bool {
    let n = content_type.to_lowercase();
    n.contains("/json") || n.contains("+json")
}

/// An upstream body read chunk by chunk with an idle timeout.
pub struct UpstreamBody {
    stream: BoxStream<'static, reqwest::Result<Bytes>>,
    idle_ms: u64,
}

impl UpstreamBody {
    pub fn new(response: reqwest::Response) -> Self {
        UpstreamBody { stream: response.bytes_stream().boxed(), idle_ms: *NATIVE_UPSTREAM_IDLE_TIMEOUT_MS }
    }

    /// The next chunk, `None` at the end. Errors on transport failure or when no data
    /// arrived for the idle timeout.
    pub async fn next_chunk(&mut self) -> Result<Option<Bytes>, NativeTransportError> {
        let next = if self.idle_ms > 0 {
            match tokio::time::timeout(Duration::from_millis(self.idle_ms), self.stream.next()).await {
                Ok(n) => n,
                Err(_) => {
                    return Err(NativeTransportError { message: format!("Upstream response body timed out after {}ms without data", self.idle_ms) })
                }
            }
        } else {
            self.stream.next().await
        };
        match next {
            None => Ok(None),
            Some(Ok(b)) => Ok(Some(b)),
            Some(Err(e)) => Err(NativeTransportError::from_reqwest(e)),
        }
    }

    /// The whole body; with `max`, reading stops once `max` bytes are in.
    pub async fn read_all(&mut self, max: Option<usize>) -> Result<Vec<u8>, NativeTransportError> {
        let mut out = Vec::new();
        while let Some(chunk) = self.next_chunk().await? {
            match max {
                Some(m) => {
                    let take = m.saturating_sub(out.len()).min(chunk.len());
                    out.extend_from_slice(&chunk[..take]);
                    if out.len() >= m {
                        break;
                    }
                }
                None => out.extend_from_slice(&chunk),
            }
        }
        Ok(out)
    }
}

/// `response.text()`: UTF-8 (lossy) without a leading BOM.
pub fn decode_text(bytes: &[u8]) -> String {
    let bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    String::from_utf8_lossy(bytes).into_owned()
}
