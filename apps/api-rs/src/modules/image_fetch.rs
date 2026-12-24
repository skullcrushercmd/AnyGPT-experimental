//! Port of `apps/api/modules/imageFetch.ts`.
//!
//! Inlines `image_url` parts of chat messages as `data:` URLs by fetching them server
//! side, guarded against SSRF: only allowed protocols/hosts, no private, loopback,
//! link-local (cloud metadata), CGNAT, multicast or documentation addresses unless
//! `allow_private`, every redirect hop re-validated, size capped while streaming and the
//! whole fetch bounded by `timeout_ms`.
//!
//! Fixes / hardening over the TS:
//! - DNS rebinding: the TS validated the host with its own lookup, then `fetch()`
//!   resolved it again, so a host could answer public first and 127.0.0.1 / the
//!   metadata IP on the second lookup. Requests now go through a client whose DNS
//!   resolver applies the same private-address check to the addresses it actually
//!   connects to, on every hop. That client connects directly (no system proxy); set
//!   `IMAGE_FETCH_USE_PROXY=1` to go through `HTTP(S)_PROXY` instead, in which case the
//!   proxy resolves the name and only the pre-check applies (the TS behaviour).
//! - IPv6 checks are done on parsed addresses instead of string prefixes and also cover
//!   IPv4-mapped/compatible forms in any notation, NAT64 (64:ff9b::/96, 64:ff9b:1::/48),
//!   6to4 (2002::/16) and Teredo (2001::/32) with an embedded private IPv4, discard-only
//!   (100::/64), site-local (fec0::/10) and the unspecified address. IPv4 adds
//!   192.88.99.0/24 and 240.0.0.0/4 (already covered by `>= 224`).
//! - `localhost.` / `foo.local.` (trailing dot) are treated as local names.
//! - `Authorization` is forwarded only to the same origin (scheme, host and port) as the
//!   first URL, not to any URL on the same host name, so a redirect to `http://` or to
//!   another port on that host cannot receive the user's credentials.
//! - At most `IMAGE_FETCH_CONCURRENCY` (default 8) images are fetched at once per call;
//!   the TS started every fetch in a message list at the same time.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use futures::StreamExt;
use once_cell::sync::Lazy;
use serde_json::Value;
use url::{Host, Url};

use crate::modules::media_parsing::detect_mime_type_from_buffer;
use crate::support::env;

/// `ImageFetchConfig`
#[derive(Debug, Clone)]
pub struct ImageFetchConfig {
    pub allowed_hosts: Option<Vec<String>>,
    pub allowed_protocols: Vec<String>,
    pub allow_private: bool,
    pub forward_auth: bool,
    pub user_agent: Option<String>,
    pub referer: Option<String>,
    pub timeout_ms: u64,
    pub max_redirects: u32,
    pub max_bytes: u64,
    pub log_sensitive_payloads: bool,
}

impl Default for ImageFetchConfig {
    fn default() -> Self {
        Self {
            allowed_hosts: None,
            allowed_protocols: vec!["http".into(), "https".into()],
            allow_private: false,
            forward_auth: false,
            user_agent: None,
            referer: None,
            timeout_ms: 15_000,
            max_redirects: 3,
            max_bytes: 0,
            log_sensitive_payloads: false,
        }
    }
}

/// Result of a successful fetch.
#[derive(Debug, Clone, PartialEq)]
pub struct FetchedImage {
    pub data_url: String,
    pub content_type: String,
    pub bytes: usize,
}

static IMAGE_FETCH_CONCURRENCY: Lazy<usize> = Lazy::new(|| {
    let n = env::number("IMAGE_FETCH_CONCURRENCY", 8.0);
    if n.is_finite() && n >= 1.0 {
        n.floor().min(256.0) as usize
    } else {
        8
    }
});

// ---------------------------------------------------------------------------
// Address classification
// ---------------------------------------------------------------------------

/// `isPrivateIpv4`
pub fn is_private_ipv4(ip: Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
    a == 10
        || a == 127
        || (a == 169 && b == 254)
        || (a == 172 && (16..=31).contains(&b))
        || (a == 192 && b == 168)
        || a == 0
        || (a == 100 && (64..=127).contains(&b))
        || (a == 192 && b == 0 && c == 0)
        || (a == 192 && b == 0 && c == 2)
        || (a == 192 && b == 88 && c == 99)
        || (a == 198 && (b == 18 || b == 19))
        || (a == 198 && b == 51 && c == 100)
        || (a == 203 && b == 0 && c == 113)
        || a >= 224
}

/// `isPrivateIpv6` (parsed-address version, see module docs for the added ranges).
pub fn is_private_ipv6(ip: Ipv6Addr) -> bool {
    if ip.is_unspecified() || ip.is_loopback() {
        return true;
    }
    let s = ip.segments();
    let embedded = |hi: u16, lo: u16| Ipv4Addr::new((hi >> 8) as u8, hi as u8, (lo >> 8) as u8, lo as u8);
    // IPv4-mapped ::ffff:a.b.c.d and IPv4-compatible ::a.b.c.d
    if s[0..5] == [0, 0, 0, 0, 0] && (s[5] == 0xffff || s[5] == 0) {
        return is_private_ipv4(embedded(s[6], s[7]));
    }
    // IPv4-translated ::ffff:0:a.b.c.d
    if s[0..4] == [0, 0, 0, 0] && s[4] == 0xffff && s[5] == 0 {
        return is_private_ipv4(embedded(s[6], s[7]));
    }
    // NAT64 well-known prefix 64:ff9b::/96 and local-use 64:ff9b:1::/48
    if s[0] == 0x64 && s[1] == 0xff9b {
        if s[2..6] == [0, 0, 0, 0] {
            return is_private_ipv4(embedded(s[6], s[7]));
        }
        if s[2] == 1 {
            return true;
        }
    }
    // 6to4 2002:AABB:CCDD::/48 embeds an IPv4 address
    if s[0] == 0x2002 {
        return is_private_ipv4(embedded(s[1], s[2]));
    }
    // Teredo 2001:0::/32 (tunnels to arbitrary IPv4) and documentation 2001:db8::/32
    if s[0] == 0x2001 && (s[1] == 0 || s[1] == 0x0db8) {
        return true;
    }
    // discard-only 100::/64
    if s[0] == 0x0100 && s[1..4] == [0, 0, 0] {
        return true;
    }
    let first = s[0];
    (first & 0xffc0) == 0xfe80 // link-local fe80::/10
        || (first & 0xffc0) == 0xfec0 // site-local fec0::/10
        || (first & 0xfe00) == 0xfc00 // unique local fc00::/7
        || (first & 0xff00) == 0xff00 // multicast
}

/// `isPrivateIp`
pub fn is_private_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_private_ipv4(v4),
        IpAddr::V6(v6) => is_private_ipv6(v6),
    }
}

fn host_matches_allowlist(host: &str, allowed_hosts: Option<&[String]>) -> bool {
    let Some(allowed) = allowed_hosts.filter(|a| !a.is_empty()) else { return true };
    let needle = host.to_lowercase();
    allowed.iter().any(|entry| {
        let allowed = entry.to_lowercase();
        if allowed.is_empty() {
            return false;
        }
        if let Some(suffix) = allowed.strip_prefix('.') {
            return needle == suffix || needle.ends_with(&format!(".{suffix}"));
        }
        needle == allowed
    })
}

fn is_local_hostname(host: &str) -> bool {
    let n = host.to_lowercase();
    let n = n.trim_end_matches('.');
    n == "localhost" || n.ends_with(".localhost") || n.ends_with(".local")
}

fn summarize_url_for_log(raw: &str) -> String {
    match Url::parse(raw) {
        Ok(u) => {
            let host = match (u.host_str(), u.port()) {
                (Some(h), Some(p)) => format!("{h}:{p}"),
                (Some(h), None) => h.to_string(),
                _ => String::new(),
            };
            let path = if u.path().is_empty() { "/" } else { u.path() };
            format!("{}://{host}{path}", u.scheme())
        }
        Err(_) => raw.chars().take(120).collect(),
    }
}

async fn resolve_host_addresses(host: &str) -> Vec<IpAddr> {
    match tokio::net::lookup_host((host, 0u16)).await {
        Ok(addrs) => addrs.map(|a| a.ip()).collect(),
        Err(_) => Vec::new(),
    }
}

/// Outcome of `validateImageFetchUrl`: Ok(url) or Err(reason).
pub async fn validate_image_fetch_url(raw_url: &str, config: &ImageFetchConfig) -> Result<Url, &'static str> {
    let parsed = Url::parse(raw_url).map_err(|_| "invalid_url")?;
    let protocol = parsed.scheme().to_lowercase();
    if !config.allowed_protocols.contains(&protocol) {
        return Err("protocol_not_allowed");
    }
    let hostname = parsed.host_str().unwrap_or("");
    if hostname.is_empty() {
        return Err("missing_host");
    }
    if !host_matches_allowlist(hostname, config.allowed_hosts.as_deref()) {
        return Err("host_not_allowed");
    }
    if !config.allow_private {
        if is_local_hostname(hostname) {
            return Err("local_hostname");
        }
        match parsed.host() {
            Some(Host::Ipv4(ip)) => {
                if is_private_ipv4(ip) {
                    return Err("private_ip");
                }
            }
            Some(Host::Ipv6(ip)) => {
                if is_private_ipv6(ip) {
                    return Err("private_ip");
                }
            }
            Some(Host::Domain(d)) => {
                let addrs = resolve_host_addresses(d).await;
                if addrs.is_empty() {
                    return Err("dns_failed");
                }
                if addrs.iter().any(|a| is_private_ip(*a)) {
                    return Err("private_ip");
                }
            }
            None => return Err("missing_host"),
        }
    }
    Ok(parsed)
}

// ---------------------------------------------------------------------------
// Clients
// ---------------------------------------------------------------------------

/// DNS resolver that refuses names resolving to any non-public address, so the
/// connection is made only to addresses that passed the check.
#[derive(Debug, Default)]
pub struct PublicOnlyResolver;

impl reqwest::dns::Resolve for PublicOnlyResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let host = name.as_str().to_string();
        Box::pin(async move {
            if is_local_hostname(&host) {
                return Err(Box::<dyn std::error::Error + Send + Sync>::from(format!("blocked local hostname {host}")));
            }
            let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host.as_str(), 0u16)).await?.collect();
            if addrs.is_empty() {
                return Err(Box::<dyn std::error::Error + Send + Sync>::from(format!("no addresses for {host}")));
            }
            if addrs.iter().any(|a| is_private_ip(a.ip())) {
                return Err(Box::<dyn std::error::Error + Send + Sync>::from(format!("{host} resolves to a private address")));
            }
            let it: reqwest::dns::Addrs = Box::new(addrs.into_iter());
            Ok(it)
        })
    }
}

static GUARDED_CLIENT: Lazy<reqwest::Client> = Lazy::new(|| {
    let use_proxy = env::flag("IMAGE_FETCH_USE_PROXY");
    let mut b = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .pool_max_idle_per_host(16)
        .tcp_nodelay(true)
        .connect_timeout(Duration::from_secs(10));
    if !use_proxy {
        b = b.no_proxy().dns_resolver(Arc::new(PublicOnlyResolver));
    }
    b.build().unwrap_or_else(|_| reqwest::Client::new())
});

fn client_for(config: &ImageFetchConfig) -> &'static reqwest::Client {
    if config.allow_private {
        crate::modules::http::http_client_no_redirect()
    } else {
        &GUARDED_CLIENT
    }
}

// ---------------------------------------------------------------------------
// Fetch
// ---------------------------------------------------------------------------

enum FetchError {
    /// Aborted (timeout or size limit) — logged as a warning like the TS abort path.
    Aborted(String),
    Other(String),
}

async fn read_response_body_with_limit(mut res: reqwest::Response, max_bytes: u64) -> Result<Vec<u8>, FetchError> {
    if max_bytes > 0 {
        if let Some(cl) = res.headers().get(reqwest::header::CONTENT_LENGTH).and_then(|v| v.to_str().ok()) {
            let declared = crate::support::js::js_number_str(cl);
            if declared.is_finite() && declared > max_bytes as f64 {
                return Err(FetchError::Aborted("Image exceeds max size.".into()));
            }
        }
    }
    let mut buf: Vec<u8> = Vec::new();
    loop {
        match res.chunk().await {
            Ok(Some(chunk)) => {
                if chunk.is_empty() {
                    continue;
                }
                if max_bytes > 0 && (buf.len() + chunk.len()) as u64 > max_bytes {
                    return Err(FetchError::Aborted("Image exceeds max size.".into()));
                }
                buf.extend_from_slice(&chunk);
            }
            Ok(None) => break,
            Err(e) => return Err(FetchError::Other(e.to_string())),
        }
    }
    Ok(buf)
}

fn same_origin(a: &Url, b: &Url) -> bool {
    a.scheme() == b.scheme() && a.host_str().map(str::to_lowercase) == b.host_str().map(str::to_lowercase) && a.port_or_known_default() == b.port_or_known_default()
}

async fn fetch_hops(initial: Url, auth_header: Option<&str>, referer_override: Option<&str>, config: &ImageFetchConfig) -> Result<Option<FetchedImage>, FetchError> {
    let client = client_for(config);
    let mut current = initial.clone();
    for hop in 0..=config.max_redirects {
        if hop > 0 {
            match validate_image_fetch_url(current.as_str(), config).await {
                Ok(u) => current = u,
                Err(reason) => {
                    tracing::warn!("[ImageProxy] Redirect blocked ({reason}): {}", summarize_url_for_log(current.as_str()));
                    return Ok(None);
                }
            }
        }
        let current_host = current.host_str().unwrap_or("").to_lowercase();
        let mut req = client.get(current.clone());
        if let Some(ua) = config.user_agent.as_deref().filter(|s| !s.is_empty()) {
            req = req.header(reqwest::header::USER_AGENT, ua);
        }
        if let Some(r) = referer_override.filter(|s| !s.is_empty()).or(config.referer.as_deref().filter(|s| !s.is_empty())) {
            req = req.header(reqwest::header::REFERER, r);
        }
        if config.forward_auth && same_origin(&current, &initial) {
            if let Some(auth) = auth_header.filter(|s| !s.is_empty()) {
                req = req.header(reqwest::header::AUTHORIZATION, auth);
            }
        }
        if config.log_sensitive_payloads {
            tracing::info!("[ImageProxy] Fetching image from URL: {current}");
        } else {
            tracing::info!("[ImageProxy] Fetching image from host: {current_host}");
        }
        let res = req.send().await.map_err(|e| {
            let mut msg = e.to_string();
            let mut src = std::error::Error::source(&e);
            while let Some(s) = src {
                msg.push_str(": ");
                msg.push_str(&s.to_string());
                src = s.source();
            }
            FetchError::Other(msg)
        })?;
        let status = res.status();
        if status.is_redirection() {
            let Some(location) = res.headers().get(reqwest::header::LOCATION).and_then(|v| v.to_str().ok()).map(str::to_string) else {
                tracing::warn!("[ImageProxy] Redirect without location header from {}", summarize_url_for_log(current.as_str()));
                return Ok(None);
            };
            match current.join(&location) {
                Ok(next) => current = next,
                Err(e) => return Err(FetchError::Other(format!("Invalid redirect location: {e}"))),
            }
            continue;
        }
        if !status.is_success() {
            tracing::warn!("[ImageProxy] Failed to fetch image: {} {}", status.as_u16(), status.canonical_reason().unwrap_or(""));
            return Ok(None);
        }
        let header_ct = res.headers().get(reqwest::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).filter(|s| !s.is_empty()).map(str::to_string);
        let buffer = read_response_body_with_limit(res, config.max_bytes).await?;
        let content_type = header_ct.or_else(|| detect_mime_type_from_buffer(&buffer).map(str::to_string)).unwrap_or_else(|| "image/jpeg".to_string());
        let b64 = base64::engine::general_purpose::STANDARD.encode(&buffer);
        return Ok(Some(FetchedImage { data_url: format!("data:{content_type};base64,{b64}"), content_type, bytes: buffer.len() }));
    }
    tracing::warn!("[ImageProxy] Too many redirects for {}", summarize_url_for_log(initial.as_str()));
    Ok(None)
}

/// `fetchImageAsDataUrl(imageUrl, authHeader, refererOverride, config)` — None when the
/// URL is blocked, the fetch fails, times out or exceeds `max_bytes`.
pub async fn fetch_image_as_data_url(image_url: &str, auth_header: Option<&str>, referer_override: Option<&str>, config: &ImageFetchConfig) -> Option<FetchedImage> {
    let initial = match validate_image_fetch_url(image_url, config).await {
        Ok(u) => u,
        Err(reason) => {
            tracing::warn!("[ImageProxy] Skipping image fetch ({reason}): {}", summarize_url_for_log(image_url));
            return None;
        }
    };
    let fut = fetch_hops(initial, auth_header, referer_override, config);
    let outcome = if config.timeout_ms > 0 {
        match tokio::time::timeout(Duration::from_millis(config.timeout_ms), fut).await {
            Ok(r) => r,
            Err(_) => Err(FetchError::Aborted("Image fetch timed out.".into())),
        }
    } else {
        fut.await
    };
    match outcome {
        Ok(v) => v,
        Err(FetchError::Aborted(msg)) => {
            tracing::warn!("[ImageProxy] Aborted fetch for {}: {msg}", summarize_url_for_log(image_url));
            None
        }
        Err(FetchError::Other(msg)) => {
            tracing::error!("[ImageProxy] Error fetching image: {msg}");
            None
        }
    }
}

/// `inlineImageUrls(messages, authHeader, refererOverride, config)` — replaces every
/// `{type:'image_url', image_url:{url:'http...'}}` part that could be fetched with a
/// data URL, in place. Parts that fail are left unchanged.
pub async fn inline_image_urls(messages: &mut [Value], auth_header: Option<&str>, referer_override: Option<&str>, config: &ImageFetchConfig) {
    let mut jobs: Vec<(usize, usize, String)> = Vec::new();
    for (mi, msg) in messages.iter().enumerate() {
        let Some(Value::Array(parts)) = msg.get("content") else { continue };
        for (pi, part) in parts.iter().enumerate() {
            if part.get("type").and_then(Value::as_str) != Some("image_url") {
                continue;
            }
            if let Some(url) = part.get("image_url").and_then(|i| i.get("url")).and_then(Value::as_str) {
                if url.starts_with("http") {
                    jobs.push((mi, pi, url.to_string()));
                }
            }
        }
    }
    if jobs.is_empty() {
        return;
    }
    let results: Vec<(usize, usize, Option<FetchedImage>)> = futures::stream::iter(jobs.into_iter().map(|(mi, pi, url)| async move {
        let r = fetch_image_as_data_url(&url, auth_header, referer_override, config).await;
        (mi, pi, r)
    }))
    .buffer_unordered(*IMAGE_FETCH_CONCURRENCY)
    .collect()
    .await;
    for (mi, pi, result) in results {
        let Some(result) = result else { continue };
        if let Some(Value::Object(image_url)) = messages.get_mut(mi).and_then(|m| m.get_mut("content")).and_then(|c| c.get_mut(pi)).and_then(|p| p.get_mut("image_url")) {
            image_url.insert("url".into(), Value::String(result.data_url));
        }
    }
}

#[cfg(test)]
mod tests;
