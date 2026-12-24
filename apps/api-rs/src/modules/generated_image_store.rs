//! Port of `apps/api/modules/generatedImageStore.ts`.
//!
//! In-memory cache for generated images returned as `data:` URLs. Images are stored
//! under a random id and served from `/v1/generated-images/<id>` so clients receive a
//! short URL instead of a multi-megabyte base64 blob. Entries expire after
//! `GENERATED_IMAGE_TTL_MS` and the cache is bounded by `GENERATED_IMAGE_MAX_ITEMS` and
//! `GENERATED_IMAGE_MAX_TOTAL_BYTES`.
//!
//! Fixes:
//! - A single image larger than `GENERATED_IMAGE_MAX_TOTAL_BYTES` used to evict the whole
//!   cache and was then stored anyway, overshooting the byte budget. Such images are no
//!   longer cached (the caller keeps the original data URL, as for any cache miss).
//! - The public origin is built from client-controlled `Host` / `X-Forwarded-Host` /
//!   `X-Forwarded-Proto` headers. Values that are not a plain host[:port] (e.g. holding
//!   `/`, `@`, spaces or markdown characters) or a proto other than http/https are now
//!   ignored, falling back to the relative path, so a crafted header cannot inject
//!   arbitrary text into the returned markdown or URL.
//! - Eviction no longer sorts the whole cache on every insert (entries are kept in
//!   insertion order, which is creation order).

use bytes::Bytes;
use indexmap::IndexMap;
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use regex::{Captures, Regex};

use crate::support::env;
use crate::support::js::now_ms;

static GENERATED_IMAGE_TTL_MS: Lazy<f64> =
    Lazy::new(|| env::number("GENERATED_IMAGE_TTL_MS", 60.0 * 60.0 * 1000.0).max(60_000.0));
static GENERATED_IMAGE_MAX_ITEMS: Lazy<usize> =
    Lazy::new(|| env::number("GENERATED_IMAGE_MAX_ITEMS", 256.0).max(16.0) as usize);
static GENERATED_IMAGE_MAX_TOTAL_BYTES: Lazy<usize> = Lazy::new(|| {
    env::number("GENERATED_IMAGE_MAX_TOTAL_BYTES", 256.0 * 1024.0 * 1024.0)
        .max(8.0 * 1024.0 * 1024.0) as usize
});
const GENERATED_IMAGE_ROUTE_PREFIX: &str = "/v1/generated-images";

/// `^data:([^;]+);base64,(.+)$` with the `i` flag. JS `.` does not match line
/// terminators, hence the explicit class for the payload.
static DATA_URL_PATTERN: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?is)\Adata:([^;]+);base64,([^\n\r\u{2028}\u{2029}]+)\z").expect("regex")
});
static MARKDOWN_DATA_IMAGE_PATTERN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)!\[([^\]]*)\]\((data:image/[^)]+)\)").expect("regex"));
static LOCAL_HOST_PATTERN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)^(localhost|127\.0\.0\.1)(:[0-9]+)?$").expect("regex"));
static SAFE_HOST_PATTERN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^[A-Za-z0-9._\-\[\]:]+$").expect("regex"));

struct CachedGeneratedImage {
    mime_type: String,
    data: Bytes,
    expires_at: i64,
    size: usize,
}

#[derive(Default)]
struct Store {
    entries: IndexMap<String, CachedGeneratedImage>,
    bytes: usize,
}

impl Store {
    fn evict(&mut self, id: &str) {
        if let Some(existing) = self.entries.shift_remove(id) {
            self.bytes = self.bytes.saturating_sub(existing.size);
        }
    }

    fn prune_expired(&mut self, now: i64) {
        let expired: Vec<String> = self
            .entries
            .iter()
            .filter(|(_, a)| a.expires_at <= now)
            .map(|(id, _)| id.clone())
            .collect();
        for id in expired {
            self.evict(&id);
        }
    }

    fn prune_capacity(&mut self, next_size: usize, max_items: usize, max_bytes: usize) {
        self.prune_expired(now_ms());
        while (self.entries.len() >= max_items || self.bytes + next_size > max_bytes)
            && !self.entries.is_empty()
        {
            if let Some((oldest, _)) = self.entries.get_index(0).map(|(k, v)| (k.clone(), v.size)) {
                self.evict(&oldest);
            }
        }
    }
}

static STORE: Lazy<Mutex<Store>> = Lazy::new(|| Mutex::new(Store::default()));

/// Generated image bytes plus their mime type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedImage {
    pub mime_type: String,
    pub data: Bytes,
}

fn parse_data_url(data_url: &str) -> Option<(String, String)> {
    let caps = DATA_URL_PATTERN.captures(data_url)?;
    let mime_type = caps.get(1)?.as_str().trim().to_lowercase();
    if !mime_type.starts_with("image/") {
        return None;
    }
    let base64: String = caps
        .get(2)?
        .as_str()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    if base64.is_empty() {
        return None;
    }
    Some((mime_type, base64))
}

/// Lenient base64 decoding with Node's `Buffer.from(s, 'base64')` semantics: accepts the
/// URL-safe alphabet, ignores characters outside the alphabet, stops at padding and
/// drops a dangling final character.
pub(crate) fn decode_base64_lenient(input: &str) -> Vec<u8> {
    use base64::engine::general_purpose::GeneralPurpose;
    use base64::engine::{DecodePaddingMode, GeneralPurposeConfig};
    use base64::Engine;
    const ENGINE: GeneralPurpose = GeneralPurpose::new(
        &base64::alphabet::STANDARD,
        GeneralPurposeConfig::new()
            .with_decode_padding_mode(DecodePaddingMode::Indifferent)
            .with_decode_allow_trailing_bits(true),
    );
    let mut cleaned: Vec<u8> = Vec::with_capacity(input.len());
    for b in input.bytes() {
        match b {
            b'=' => break,
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'+' | b'/' => cleaned.push(b),
            b'-' => cleaned.push(b'+'),
            b'_' => cleaned.push(b'/'),
            _ => {}
        }
    }
    if cleaned.len() % 4 == 1 {
        cleaned.pop();
    }
    ENGINE.decode(&cleaned).unwrap_or_default()
}

/// Request headers as the TS `Record<string, string>` (lower-case names), e.g. the
/// compat `Request::headers` map.
pub type HeaderBag = IndexMap<String, String>;

fn first_csv(value: &str) -> String {
    value.split(',').next().unwrap_or("").trim().to_string()
}

fn header<'a>(headers: &'a HeaderBag, name: &str) -> Option<&'a str> {
    headers
        .get(name)
        .map(String::as_str)
        .filter(|v| !v.is_empty())
}

fn resolve_public_origin(headers: Option<&HeaderBag>) -> Option<String> {
    let headers = headers?;
    let host = first_csv(
        header(headers, "x-forwarded-host")
            .or_else(|| header(headers, "host"))
            .unwrap_or(""),
    );
    if host.is_empty() || !SAFE_HOST_PATTERN.is_match(&host) {
        return None;
    }
    let forwarded_proto =
        first_csv(header(headers, "x-forwarded-proto").unwrap_or("")).to_lowercase();
    let proto = if !forwarded_proto.is_empty() {
        if forwarded_proto != "http" && forwarded_proto != "https" {
            return None;
        }
        forwarded_proto
    } else if LOCAL_HOST_PATTERN.is_match(&host) {
        "http".to_string()
    } else {
        "https".to_string()
    };
    Some(format!("{proto}://{host}"))
}

/// `cacheGeneratedImageDataUrl(dataUrl)`: stores the image and returns its route path
/// (`/v1/generated-images/<id>`), or None when the value is not an image data URL.
pub fn cache_generated_image_data_url(data_url: &str) -> Option<String> {
    let (mime_type, base64) = parse_data_url(data_url)?;
    let data = decode_base64_lenient(&base64);
    if data.is_empty() {
        return None;
    }
    let max_items = *GENERATED_IMAGE_MAX_ITEMS;
    let max_bytes = *GENERATED_IMAGE_MAX_TOTAL_BYTES;
    if data.len() > max_bytes {
        return None;
    }
    let size = data.len();
    let id = uuid::Uuid::new_v4().to_string();
    let now = now_ms();
    let mut store = STORE.lock();
    store.prune_capacity(size, max_items, max_bytes);
    store.entries.insert(
        id.clone(),
        CachedGeneratedImage {
            mime_type,
            data: Bytes::from(data),
            expires_at: now + *GENERATED_IMAGE_TTL_MS as i64,
            size,
        },
    );
    store.bytes += size;
    Some(format!("{GENERATED_IMAGE_ROUTE_PREFIX}/{id}"))
}

/// `toPublicGeneratedImageReference(imageRef, headers)`: replaces an image data URL with
/// an (absolute when the origin is known) URL to the cached copy; other refs pass through.
pub fn to_public_generated_image_reference(
    image_ref: Option<&str>,
    headers: Option<&HeaderBag>,
) -> Option<String> {
    let trimmed = image_ref?.trim();
    if trimmed.is_empty() {
        return None;
    }
    if !trimmed.starts_with("data:image/") {
        return Some(trimmed.to_string());
    }
    let Some(cached_path) = cache_generated_image_data_url(trimmed) else {
        return Some(trimmed.to_string());
    };
    Some(match resolve_public_origin(headers) {
        Some(origin) => format!("{origin}{cached_path}"),
        None => cached_path,
    })
}

/// `formatGeneratedImageMarkdown(imageRef, headers, altText = 'generated image')`.
pub fn format_generated_image_markdown(
    image_ref: Option<&str>,
    headers: Option<&HeaderBag>,
    alt_text: Option<&str>,
) -> String {
    match to_public_generated_image_reference(image_ref, headers) {
        Some(public_ref) => format!("![{}]({public_ref})", alt_text.unwrap_or("generated image")),
        None => String::new(),
    }
}

/// `rewriteGeneratedImageContent(raw, headers)`: rewrites a bare image data URL, or every
/// `![alt](data:image/...)` markdown image, to cached URLs.
pub fn rewrite_generated_image_content(raw: &str, headers: Option<&HeaderBag>) -> String {
    if raw.is_empty() {
        return String::new();
    }
    if raw.starts_with("data:image/") {
        return format_generated_image_markdown(Some(raw), headers, None);
    }
    MARKDOWN_DATA_IMAGE_PATTERN
        .replace_all(raw, |caps: &Captures| {
            let alt = caps.get(1).map(|m| m.as_str()).unwrap_or("");
            let data_url = caps.get(2).map(|m| m.as_str()).unwrap_or("");
            let public_ref = to_public_generated_image_reference(Some(data_url), headers)
                .unwrap_or_else(|| data_url.to_string());
            let alt = if alt.is_empty() {
                "generated image"
            } else {
                alt
            };
            format!("![{alt}]({public_ref})")
        })
        .into_owned()
}

/// `getCachedGeneratedImage(imageId)`.
pub fn get_cached_generated_image(image_id: &str) -> Option<GeneratedImage> {
    let id = image_id.trim();
    let now = now_ms();
    let mut store = STORE.lock();
    store.prune_expired(now);
    let asset = store.entries.get(id)?;
    if asset.expires_at <= now_ms() {
        store.evict(id);
        return None;
    }
    Some(GeneratedImage {
        mime_type: asset.mime_type.clone(),
        data: asset.data.clone(),
    })
}

/// `getGeneratedImageCacheControlHeader()`.
pub fn get_generated_image_cache_control_header() -> String {
    format!(
        "public, max-age={}, immutable",
        ((*GENERATED_IMAGE_TTL_MS / 1000.0).floor()).max(60.0) as i64
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const PNG_1PX: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

    fn headers(pairs: &[(&str, &str)]) -> HeaderBag {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn base64_matches_node() {
        // Buffer.from(x, 'base64').toString('hex') under bun.
        assert_eq!(hex::encode(decode_base64_lenient("aGVsbG8")), "68656c6c6f");
        assert_eq!(
            hex::encode(decode_base64_lenient("aGVs bG8=")),
            "68656c6c6f"
        );
        assert_eq!(hex::encode(decode_base64_lenient("-_-_")), "fbffbf");
        assert_eq!(
            hex::encode(decode_base64_lenient("aGVsbG8=aGk=")),
            "68656c6c6f"
        );
        assert_eq!(hex::encode(decode_base64_lenient("aGVsbA")), "68656c6c");
        assert_eq!(hex::encode(decode_base64_lenient("aGVsbAB")), "68656c6c00");
        assert_eq!(hex::encode(decode_base64_lenient("a")), "");
        assert_eq!(hex::encode(decode_base64_lenient("aGVsb!G8")), "68656c6c6f");
    }

    #[test]
    fn origin() {
        assert_eq!(
            resolve_public_origin(Some(&headers(&[("host", "localhost:3000")]))).as_deref(),
            Some("http://localhost:3000")
        );
        assert_eq!(
            resolve_public_origin(Some(&headers(&[("host", "api.example.com")]))).as_deref(),
            Some("https://api.example.com")
        );
        assert_eq!(
            resolve_public_origin(Some(&headers(&[
                ("host", "a"),
                ("x-forwarded-host", "b.example, c"),
                ("x-forwarded-proto", "HTTP, https")
            ])))
            .as_deref(),
            Some("http://b.example")
        );
        assert_eq!(
            resolve_public_origin(Some(&headers(&[("host", "evil.com/x)")]))),
            None
        );
        assert_eq!(
            resolve_public_origin(Some(&headers(&[
                ("host", "a.com"),
                ("x-forwarded-proto", "javascript")
            ]))),
            None
        );
        assert_eq!(resolve_public_origin(None), None);
    }

    #[test]
    fn cache_and_rewrite() {
        let data_url = format!("data:image/png;base64,{PNG_1PX}");
        let path = cache_generated_image_data_url(&data_url).unwrap();
        assert!(path.starts_with("/v1/generated-images/"));
        let id = path.rsplit('/').next().unwrap();
        let img = get_cached_generated_image(&format!(" {id} ")).unwrap();
        assert_eq!(img.mime_type, "image/png");
        assert_eq!(img.data.len(), 70);
        assert!(cache_generated_image_data_url("data:text/plain;base64,aGk=").is_none());
        assert!(cache_generated_image_data_url("data:image/png;base64,a\nb").is_none());

        let h = headers(&[("host", "api.example.com")]);
        let md = format_generated_image_markdown(Some(&data_url), Some(&h), None);
        assert!(md.starts_with("![generated image](https://api.example.com/v1/generated-images/"));
        assert_eq!(format_generated_image_markdown(Some("  "), None, None), "");
        assert_eq!(
            to_public_generated_image_reference(Some(" https://x/y.png "), None).as_deref(),
            Some("https://x/y.png")
        );
        assert_eq!(
            to_public_generated_image_reference(Some("data:image/png;base64,"), None).as_deref(),
            Some("data:image/png;base64,")
        );

        let raw = format!("Here ![]({data_url}) and ![cat](data:image/png;base64,{PNG_1PX}) and ![x](https://a/b.png)");
        let out = rewrite_generated_image_content(&raw, None);
        assert!(out.starts_with("Here ![generated image](/v1/generated-images/"));
        assert!(out.contains(") and ![cat](/v1/generated-images/"));
        assert!(out.ends_with(" and ![x](https://a/b.png)"));
        assert_eq!(rewrite_generated_image_content("", None), "");
        assert!(rewrite_generated_image_content(&data_url, None)
            .starts_with("![generated image](/v1/generated-images/"));
        assert_eq!(
            get_generated_image_cache_control_header(),
            "public, max-age=3600, immutable"
        );
    }

    #[test]
    fn capacity_eviction() {
        let mut store = Store::default();
        let far = now_ms() + 1_000_000;
        for i in 0..4 {
            store.entries.insert(
                format!("id{i}"),
                CachedGeneratedImage {
                    mime_type: "image/png".into(),
                    data: Bytes::from(vec![0u8; 10]),
                    expires_at: far,
                    size: 10,
                },
            );
            store.bytes += 10;
        }
        store.entries.insert(
            "old".into(),
            CachedGeneratedImage {
                mime_type: "image/png".into(),
                data: Bytes::new(),
                expires_at: 0,
                size: 0,
            },
        );
        store.prune_capacity(15, 3, 1000);
        assert_eq!(
            store.entries.keys().cloned().collect::<Vec<_>>(),
            vec!["id2", "id3"]
        );
        store.prune_capacity(990, 100, 1000);
        assert_eq!(
            store.entries.keys().cloned().collect::<Vec<_>>(),
            vec!["id3"]
        );
        assert_eq!(store.bytes, 10);
    }
}
