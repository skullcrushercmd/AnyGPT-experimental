//! What requests for pictures, videos and speech have in common: reading them, and the
//! errors they get.

use axum::http::HeaderMap;
use base64::Engine as _;
use bytes::Bytes;
use serde_json::{Map, Value};

use super::scheduler::{Fail, Lease};
use crate::modules::media_parsing::{detect_mime_type_from_buffer, parse_multipart_body};

pub fn bad(message: impl Into<String>) -> Fail {
    Fail { status: 400, code: "invalid_request", message: message.into() }
}

/// A request, whichever way it was sent.
#[derive(Debug, Default)]
pub struct Form {
    pub fields: Map<String, Value>,
    /// Files by the name of their field.
    pub files: Vec<(String, Bytes)>,
}

impl Form {
    pub fn read(headers: &HeaderMap, body: &Bytes) -> Result<Form, Fail> {
        let kind = headers.get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("");
        if !kind.to_ascii_lowercase().starts_with("multipart/form-data") {
            return match serde_json::from_slice(body) {
                Ok(Value::Object(fields)) => Ok(Form { fields, files: Vec::new() }),
                _ => Err(bad("The request is not valid JSON.")),
            };
        }
        let boundary = kind.split("boundary=").nth(1).map(|b| b.split(';').next().unwrap_or(b).trim().trim_matches('"')).filter(|b| !b.is_empty());
        let parsed = parse_multipart_body(body, boundary.ok_or_else(|| bad("The form has no boundary."))?);
        Ok(Form {
            fields: parsed.fields.into_iter().map(|(k, v)| (k, Value::String(v))).collect(),
            files: parsed.files.into_iter().map(|f| (f.field_name, f.data)).collect(),
        })
    }

    pub fn text(&self, name: &str) -> Option<&str> {
        self.fields.get(name).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())
    }

    /// A number, which is text in a form. `least..=most` or an error.
    pub fn number(&self, names: &[&str], least: f64, most: f64) -> Result<Option<f64>, Fail> {
        for name in names {
            let n = match self.fields.get(*name) {
                None | Some(Value::Null) => continue,
                Some(Value::String(s)) if s.trim().is_empty() => continue,
                Some(Value::String(s)) => s.trim().parse::<f64>().ok(),
                Some(v) => v.as_f64(),
            };
            return match n.filter(|n| (least..=most).contains(n)) {
                Some(n) => Ok(Some(n)),
                None => Err(bad(format!("{name} must be a number from {least} to {most}."))),
            };
        }
        Ok(None)
    }

    pub fn is_true(&self, name: &str) -> bool {
        match self.fields.get(name) {
            Some(Value::Bool(b)) => *b,
            Some(Value::String(s)) => s.eq_ignore_ascii_case("true"),
            _ => false,
        }
    }

    /// The pictures under these names: files, base64, data URLs, or OpenAI's
    /// `{"image_url": ...}`.
    pub fn pictures(&self, names: &[&str]) -> Result<Vec<Bytes>, Fail> {
        let is = |field: &str| names.iter().any(|n| field == *n || field.strip_suffix("[]") == Some(n));
        let mut out: Vec<Bytes> = self.files.iter().filter(|(f, _)| is(f)).map(|(_, b)| b.clone()).collect();
        for (_, v) in self.fields.iter().filter(|(f, _)| is(f)) {
            let list = v.as_array().map_or_else(|| std::slice::from_ref(v), Vec::as_slice);
            for one in list.iter().filter(|v| !v.is_null()) {
                let given = one.get("image_url").unwrap_or(one);
                let text = given.get("url").unwrap_or(given).as_str().ok_or_else(|| bad("Send pictures as files or as data URLs."))?;
                out.push(decode(text)?);
            }
        }
        for picture in &out {
            if picture_size(picture).is_none() {
                return Err(bad("A picture must be a PNG, JPEG or WebP file."));
            }
        }
        Ok(out)
    }
}

/// Base64 or a data URL. Web addresses are not fetched.
fn decode(text: &str) -> Result<Bytes, Fail> {
    let text = text.trim();
    if text.starts_with("http://") || text.starts_with("https://") {
        return Err(bad("Local models don't open web addresses. Send the picture itself, as a file or a data URL."));
    }
    let data = match text.strip_prefix("data:") {
        Some(rest) => rest.split_once(";base64,").map(|(_, d)| d).ok_or_else(|| bad("The data URL must hold base64."))?,
        None => text,
    };
    base64::engine::general_purpose::STANDARD.decode(data).map(Bytes::from).map_err(|_| bad("A picture is not valid base64."))
}

pub fn base64(data: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(data)
}

pub fn from_base64(text: &str) -> Option<Bytes> {
    base64::engine::general_purpose::STANDARD.decode(text).ok().map(Bytes::from)
}

/// Width and height of a PNG, JPEG or WebP picture.
pub fn picture_size(b: &[u8]) -> Option<(u32, u32)> {
    let be16 = |i: usize| b.get(i..i + 2).map(|b| u32::from(u16::from_be_bytes([b[0], b[1]])));
    let be32 = |i: usize| b.get(i..i + 4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]));
    let le16 = |i: usize| b.get(i..i + 2).map(|b| u32::from(u16::from_le_bytes([b[0], b[1]])));
    let le24 = |i: usize| b.get(i..i + 3).map(|b| u32::from_le_bytes([b[0], b[1], b[2], 0]));
    let size = match detect_mime_type_from_buffer(b)? {
        "image/png" => (be32(16)?, be32(20)?),
        "image/jpeg" => {
            let mut i = 2;
            loop {
                while *b.get(i)? == 0xff && *b.get(i + 1)? == 0xff {
                    i += 1;
                }
                if *b.get(i)? != 0xff {
                    return None;
                }
                let marker = *b.get(i + 1)?;
                // The frame header; C4, C8 and CC are something else.
                if (0xc0..=0xcf).contains(&marker) && !matches!(marker, 0xc4 | 0xc8 | 0xcc) {
                    break (be16(i + 7)?, be16(i + 5)?);
                }
                i += 2 + if matches!(marker, 0x01 | 0xd0..=0xd8) { 0 } else { (be16(i + 2)?).max(2) as usize };
            }
        }
        "image/webp" => match b.get(12..16)? {
            b"VP8 " => (le16(26)? & 0x3fff, le16(28)? & 0x3fff),
            b"VP8L" => {
                let bits = u32::from_le_bytes(b.get(21..25)?.try_into().ok()?);
                ((bits & 0x3fff) + 1, ((bits >> 14) & 0x3fff) + 1)
            }
            b"VP8X" => (le24(24)? + 1, le24(27)? + 1),
            _ => return None,
        },
        _ => return None,
    };
    (size.0 > 0 && size.1 > 0).then_some(size)
}

/// The words of an error that a model server answered.
pub fn words(body: &[u8]) -> String {
    let parsed = serde_json::from_slice::<Value>(body).ok();
    let found = parsed.as_ref().and_then(|v| {
        let e = v.get("error").unwrap_or(v);
        e.as_str().or_else(|| e.get("message")?.as_str()).or_else(|| v.get("message")?.as_str())
    });
    let text = found.map_or_else(|| String::from_utf8_lossy(body).into_owned(), str::to_string);
    let text: String = text.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(500).collect();
    if text.is_empty() { "it gave no reason".into() } else { text.trim_end_matches('.').to_string() }
}

/// Why a model server didn't answer.
pub async fn lost(lease: &Lease, id: &str, e: reqwest::Error) -> Fail {
    let mut ended = lease.ended.clone();
    let how = tokio::time::timeout(std::time::Duration::from_secs(1), ended.wait_for(Option::is_some)).await.ok().and_then(|r| r.ok()?.clone());
    let how = how.unwrap_or_else(|| e.without_url().to_string());
    tracing::error!("[LocalModels] {id} didn't answer: {how}");
    Fail { status: 502, code: "local_model_failed", message: format!("{id} stopped while it answered: {how}.") }
}

/// What the client is told when the model server refused: its mistakes are the client's,
/// everything else is ours.
pub fn refused(id: &str, status: u16, body: &[u8]) -> Fail {
    let status = if (400..500).contains(&status) && !matches!(status, 401 | 403 | 404) { status } else { 502 };
    Fail { status, code: "local_model_refused", message: format!("{id} didn't do it: {}.", words(body)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub const PNG: &[u8] = &[0x89, b'P', b'N', b'G', 13, 10, 26, 10, 0, 0, 0, 13, b'I', b'H', b'D', b'R', 0, 0, 2, 0, 0, 0, 1, 0, 8, 2, 0, 0, 0];

    #[test]
    fn sizes_of_pictures() {
        assert_eq!(picture_size(PNG), Some((512, 256)));
        let jpeg = [0xff, 0xd8, 0xff, 0xe0, 0, 4, 1, 2, 0xff, 0xc4, 0, 3, 9, 0xff, 0xff, 0xc2, 0, 17, 8, 1, 0, 2, 0, 3, 0, 0];
        assert_eq!(picture_size(&jpeg), Some((512, 256)));
        let mut webp = b"RIFF\0\0\0\0WEBPVP8X\x0a\0\0\0\0\0\0\0".to_vec();
        webp.extend([0xff, 1, 0, 0xff, 0, 0]);
        assert_eq!(picture_size(&webp), Some((512, 256)));
        assert_eq!(picture_size(b"nothing at all"), None);
        assert_eq!(picture_size(&jpeg[..12]), None);
    }

    #[test]
    fn forms() {
        let json = HeaderMap::new();
        let url = format!("data:image/png;base64,{}", base64(PNG));
        let body = serde_json::json!({ "a": " x ", "n": "3", "m": 9, "image": url, "images": [{ "image_url": url }, { "image_url": { "url": url } }] });
        let form = Form::read(&json, &Bytes::from(body.to_string())).unwrap();
        assert_eq!(form.text("a"), Some("x"));
        assert_eq!(form.number(&["k", "n"], 1.0, 8.0).unwrap(), Some(3.0));
        assert!(form.number(&["m"], 1.0, 8.0).is_err());
        assert_eq!(form.pictures(&["image", "images"]).unwrap().len(), 3);
        assert!(Form::read(&json, &Bytes::from_static(b"[1]")).is_err());
        for bad in ["https://example.com/x.png", "data:image/png,abc", "AAAA"] {
            let form = Form::read(&json, &Bytes::from(serde_json::json!({ "image": bad }).to_string())).unwrap();
            assert!(form.pictures(&["image"]).is_err(), "{bad}");
        }
        let mut many = HeaderMap::new();
        many.insert("content-type", "multipart/form-data; boundary=xx".parse().unwrap());
        let mut body = b"--xx\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nhi\r\n--xx\r\nContent-Disposition: form-data; name=\"image[]\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\n".to_vec();
        body.extend(PNG);
        body.extend(b"\r\n--xx--\r\n");
        let form = Form::read(&many, &Bytes::from(body)).unwrap();
        assert_eq!((form.text("prompt"), form.pictures(&["image"]).unwrap()), (Some("hi"), vec![Bytes::from_static(PNG)]));
    }

    #[test]
    fn words_of_errors() {
        assert_eq!(words(br#"{"error":{"message":"no  such\nvoice."}}"#), "no such voice");
        assert_eq!(words(br#"{"error":"queue is full"}"#), "queue is full");
        assert_eq!(words(b""), "it gave no reason");
        assert_eq!((refused("m", 400, b"x").status, refused("m", 401, b"x").status, refused("m", 500, b"x").status), (400, 502, 502));
    }
}
