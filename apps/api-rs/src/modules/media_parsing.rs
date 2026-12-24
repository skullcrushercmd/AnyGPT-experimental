//! Port of `modules/mediaParsing.ts`.

use base64::Engine;
use bytes::Bytes;
use once_cell::sync::Lazy;
use regex::Regex;

pub struct NormalizedAudio {
    pub buffer: Bytes,
    pub mime_type: String,
    pub extension: String,
}

/// Node's `Buffer.from(s, 'base64')` is lenient (ignores invalid chars, accepts
/// missing padding and url-safe alphabet). Reproduce that.
pub fn lenient_base64_decode(input: &str) -> Vec<u8> {
    let cleaned: String = input
        .chars()
        .filter_map(|c| match c {
            '-' => Some('+'),
            '_' => Some('/'),
            c if c.is_ascii_alphanumeric() || c == '+' || c == '/' => Some(c),
            _ => None,
        })
        .collect();
    let trimmed_len = cleaned.len() - (cleaned.len() % 4 == 1) as usize;
    let cleaned = &cleaned[..trimmed_len];
    base64::engine::general_purpose::STANDARD_NO_PAD.decode(cleaned.trim_end_matches('=')).unwrap_or_default()
}

pub fn normalize_input_audio(data: &str, format: &str) -> Option<NormalizedAudio> {
    static DATA_URL: Lazy<Regex> = Lazy::new(|| Regex::new(r"^data:([^;]+);base64,(?s)(.+)$").unwrap());
    let mut data = data.to_string();
    let mut mime_type = format.to_string();
    if data.starts_with("data:") {
        if let Some(c) = DATA_URL.captures(&data.clone()) {
            mime_type = c[1].to_string();
            data = c[2].to_string();
        }
    }
    if mime_type.is_empty() {
        mime_type = "audio/wav".into();
    }
    if !mime_type.contains('/') {
        mime_type = format!("audio/{mime_type}");
    }
    let extension = mime_type.split('/').nth(1).filter(|s| !s.is_empty()).unwrap_or("wav").to_string();
    let buffer = lenient_base64_decode(&data);
    if buffer.is_empty() {
        return None;
    }
    Some(NormalizedAudio { buffer: Bytes::from(buffer), mime_type, extension })
}

pub fn detect_mime_type_from_buffer(b: &[u8]) -> Option<&'static str> {
    if b.len() < 2 {
        return None;
    }
    if b[0] == 0xFF && b[1] == 0xD8 {
        return Some("image/jpeg");
    }
    if b.len() >= 4 && b[0] == 0x89 && b[1] == 0x50 && b[2] == 0x4E && b[3] == 0x47 {
        return Some("image/png");
    }
    if b.len() >= 4 && b[0] == 0x47 && b[1] == 0x49 && b[2] == 0x46 && b[3] == 0x38 {
        return Some("image/gif");
    }
    if b.len() > 12 && b[0] == 0x52 && b[1] == 0x49 && b[2] == 0x46 && b[3] == 0x46 {
        return Some("image/webp");
    }
    None
}

pub fn detect_mime_type_from_base64(b64: &str) -> Option<&'static str> {
    if b64.starts_with("/9j/") {
        Some("image/jpeg")
    } else if b64.starts_with("iVBORw") {
        Some("image/png")
    } else if b64.starts_with("R0lGOD") {
        Some("image/gif")
    } else if b64.starts_with("UklGR") {
        Some("image/webp")
    } else {
        None
    }
}

pub fn is_likely_base64(b: &[u8]) -> bool {
    if b.is_empty() {
        return false;
    }
    b.iter().take(100).all(|&c| c.is_ascii_alphanumeric() || matches!(c, b'+' | b'/' | b'=' | b'\n' | b'\r' | b' '))
}

#[derive(Debug, Clone)]
pub struct MultipartFile {
    pub field_name: String,
    pub name: String,
    pub content_type: String,
    pub data: Bytes,
}

#[derive(Debug, Clone, Default)]
pub struct MultipartBody {
    pub fields: indexmap::IndexMap<String, String>,
    pub files: Vec<MultipartFile>,
}

fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || from > hay.len() {
        return None;
    }
    hay[from..].windows(needle.len()).position(|w| w == needle).map(|p| p + from)
}

pub fn parse_multipart_body(buffer: &[u8], boundary: &str) -> MultipartBody {
    static NAME: Lazy<Regex> = Lazy::new(|| Regex::new(r#"name="([^"]+)""#).unwrap());
    static FILENAME: Lazy<Regex> = Lazy::new(|| Regex::new(r#"filename="([^"]+)""#).unwrap());
    static CT: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)Content-Type: (.+)").unwrap());
    static TE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)Content-Transfer-Encoding: (.+)").unwrap());

    let mut result = MultipartBody::default();
    let delimiter = format!("--{boundary}").into_bytes();
    let mut idx = match find(buffer, &delimiter, 0) {
        Some(i) => i,
        None => return result,
    };
    loop {
        let start = idx + delimiter.len();
        if buffer.get(start) == Some(&45) && buffer.get(start + 1) == Some(&45) {
            break;
        }
        let next_idx = find(buffer, &delimiter, start);
        let end = next_idx.unwrap_or(buffer.len());
        let part = &buffer[start.min(end)..end];
        let header_start = if part.first() == Some(&13) && part.get(1) == Some(&10) {
            2
        } else if part.first() == Some(&10) {
            1
        } else {
            0
        };
        if let Some(header_end) = find(part, b"\r\n\r\n", header_start) {
            let headers = String::from_utf8_lossy(&part[header_start..header_end]).to_string();
            let mut body_end = part.len();
            if body_end >= 2 && part[body_end - 2] == 13 && part[body_end - 1] == 10 {
                body_end -= 2;
            } else if body_end >= 1 && part[body_end - 1] == 10 {
                body_end -= 1;
            }
            let body_start = (header_end + 4).min(body_end);
            let body = &part[body_start..body_end];
            let name = NAME.captures(&headers).map(|c| c[1].to_string());
            if let Some(filename) = FILENAME.captures(&headers).map(|c| c[1].to_string()) {
                let mut content_type = CT.captures(&headers).map(|c| c[1].trim().to_string()).unwrap_or_else(|| "application/octet-stream".into());
                let mut file_data = Bytes::copy_from_slice(body);
                if let Some(te) = TE.captures(&headers) {
                    if te[1].trim().eq_ignore_ascii_case("base64") {
                        let text: String = String::from_utf8_lossy(body).split_whitespace().collect();
                        file_data = Bytes::from(lenient_base64_decode(&text));
                    }
                }
                if content_type == "application/octet-stream" {
                    content_type = detect_mime_type_from_buffer(&file_data).unwrap_or("application/octet-stream").to_string();
                }
                result.files.push(MultipartFile { field_name: name.unwrap_or_default(), name: filename, content_type, data: file_data });
            } else if let Some(n) = name {
                result.fields.insert(n, String::from_utf8_lossy(body).to_string());
            }
        }
        match next_idx {
            Some(n) => idx = n,
            None => break,
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn multipart() {
        let body = b"--XX\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n--XX\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFFdata\r\n--XX--\r\n";
        let r = parse_multipart_body(body, "XX");
        assert_eq!(r.fields["model"], "whisper-1");
        assert_eq!(r.files[0].name, "a.wav");
        assert_eq!(&r.files[0].data[..], b"RIFFdata");
    }
    #[test]
    fn b64() {
        assert_eq!(lenient_base64_decode("aGVsbG8"), b"hello");
        assert_eq!(lenient_base64_decode("aGVs bG8="), b"hello");
    }
}
