//! Port of `apps/api/modules/contentExtraction.ts`.
//!
//! Pulls text / audio / image references out of OpenAI-style chat `messages`, Responses
//! API `input` items and request bodies. All inputs are loose JSON (`serde_json::Value`),
//! exactly like the `any` parameters of the TS original.
//!
//! Fixes: none needed (pure, total functions; no TS behaviour changed).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::support::js::{js_string, truthy};

/// `{ data, format }` of an `input_audio` content part.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputAudio {
    pub data: String,
    pub format: String,
}

fn join_unique_text_blocks<'a, I: IntoIterator<Item = Option<&'a str>>>(blocks: I) -> String {
    let mut normalized: Vec<&str> = Vec::new();
    for block in blocks {
        let text = block.map(str::trim).unwrap_or("");
        if text.is_empty() || normalized.contains(&text) {
            continue;
        }
        normalized.push(text);
    }
    normalized.join("\n\n")
}

/// JS `a ?? b` for an optional field: falls back when missing or `null`.
fn nullish_or<'a>(primary: Option<&'a Value>, fallback: &'a Value) -> &'a Value {
    match primary {
        Some(v) if !v.is_null() => v,
        _ => fallback,
    }
}

fn role_of(value: &Value) -> String {
    match value.get("role") {
        Some(Value::String(s)) => s.to_lowercase(),
        _ => String::new(),
    }
}

fn is_instruction_role(value: &Value) -> bool {
    let role = role_of(value);
    role == "system" || role == "developer"
}

/// `extractTextFromContent(content)`: string content as-is, or the `text`/`input_text`
/// parts of an array joined with `\n`; otherwise `''`.
pub fn extract_text_from_content(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let texts: Vec<&str> = parts
                .iter()
                .filter(|part| {
                    let ty = part.get("type").and_then(Value::as_str);
                    matches!(ty, Some("text") | Some("input_text"))
                })
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .filter(|t| !t.is_empty())
                .collect();
            texts.join("\n")
        }
        _ => String::new(),
    }
}

/// `extractInputAudioFromContent(content)`: first `input_audio` part with string
/// `data` and `format`.
pub fn extract_input_audio_from_content(content: &Value) -> Option<InputAudio> {
    let parts = content.as_array()?;
    parts.iter().find_map(|part| {
        if part.get("type").and_then(Value::as_str) != Some("input_audio") {
            return None;
        }
        let audio = part.get("input_audio")?;
        let data = audio.get("data")?.as_str()?;
        let format = audio.get("format")?.as_str()?;
        Some(InputAudio {
            data: data.to_string(),
            format: format.to_string(),
        })
    })
}

fn image_url_of_part(part: &Value) -> Option<&str> {
    match part.get("image_url") {
        Some(Value::String(s)) => Some(s.as_str()),
        Some(Value::Object(m)) => m.get("url").and_then(Value::as_str),
        _ => None,
    }
    .filter(|s| !s.is_empty())
}

/// `extractImageUrlFromContent(content)`: URL of the first `image_url` / `input_image`
/// part (string form or `{ url }` form).
pub fn extract_image_url_from_content(content: &Value) -> Option<String> {
    let parts = content.as_array()?;
    for part in parts {
        if !part.is_object() {
            continue;
        }
        let ty = match part.get("type") {
            Some(v) if truthy(Some(v)) => js_string(v).to_lowercase(),
            _ => String::new(),
        };
        if ty == "image_url" || ty == "input_image" {
            if let Some(url) = image_url_of_part(part) {
                return Some(url.to_string());
            }
        }
    }
    None
}

/// `extractInstructionTextFromMessages(rawMessages)`: unique system/developer texts.
pub fn extract_instruction_text_from_messages(raw_messages: &Value) -> String {
    let Some(messages) = raw_messages.as_array() else {
        return String::new();
    };
    let texts: Vec<String> = messages
        .iter()
        .filter(|m| is_instruction_role(m))
        .map(|m| extract_text_from_content(m.get("content").unwrap_or(&Value::Null)))
        .collect();
    join_unique_text_blocks(texts.iter().map(|s| Some(s.as_str())))
}

/// `extractInstructionTextFromResponsesInput(input)`.
pub fn extract_instruction_text_from_responses_input(input: &Value) -> String {
    let Some(items) = input.as_array() else {
        return String::new();
    };
    let texts: Vec<String> = items
        .iter()
        .filter(|item| is_instruction_role(item))
        .map(|item| extract_text_from_content(nullish_or(item.get("content"), item)))
        .collect();
    join_unique_text_blocks(texts.iter().map(|s| Some(s.as_str())))
}

/// `extractInstructionTextFromRequestBody(requestBody)`: `system` (string or string[])
/// plus `instructions`, de-duplicated.
pub fn extract_instruction_text_from_request_body(request_body: &Value) -> String {
    let mut blocks: Vec<Option<&str>> = match request_body.get("system") {
        Some(Value::Array(items)) => items.iter().filter_map(Value::as_str).map(Some).collect(),
        Some(Value::String(s)) => vec![Some(s.as_str())],
        _ => Vec::new(),
    };
    blocks.push(Some(
        request_body
            .get("instructions")
            .and_then(Value::as_str)
            .unwrap_or(""),
    ));
    join_unique_text_blocks(blocks)
}

/// `mergeInstructionTextWithPrompt(prompt, instructionText)`.
pub fn merge_instruction_text_with_prompt(prompt: &str, instruction_text: &str) -> String {
    let normalized_prompt = prompt.trim();
    let normalized_instruction = instruction_text.trim();
    if normalized_prompt.is_empty() {
        return String::new();
    }
    if normalized_instruction.is_empty() {
        return normalized_prompt.to_string();
    }
    format!("Instructions:\n{normalized_instruction}\n\nPrompt:\n{normalized_prompt}")
}

/// `extractTextFromMessages(rawMessages)`: text of the last `user` message.
pub fn extract_text_from_messages(raw_messages: &Value) -> String {
    let Some(messages) = raw_messages.as_array() else {
        return String::new();
    };
    match messages
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
    {
        Some(last) => extract_text_from_content(last.get("content").unwrap_or(&Value::Null)),
        None => String::new(),
    }
}

/// `extractInputAudioFromMessages(rawMessages)`: newest message carrying input audio.
pub fn extract_input_audio_from_messages(raw_messages: &Value) -> Option<InputAudio> {
    let messages = raw_messages.as_array()?;
    messages
        .iter()
        .rev()
        .find_map(|m| extract_input_audio_from_content(m.get("content").unwrap_or(&Value::Null)))
}

/// `extractImageUrlFromMessages(rawMessages)`: newest message carrying an image URL.
pub fn extract_image_url_from_messages(raw_messages: &Value) -> Option<String> {
    let messages = raw_messages.as_array()?;
    messages
        .iter()
        .rev()
        .find_map(|m| extract_image_url_from_content(m.get("content").unwrap_or(&Value::Null)))
}

/// `extractTextFromResponsesInput(input)`: string input, or the first item with text.
pub fn extract_text_from_responses_input(input: &Value) -> String {
    match input {
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            for item in items {
                let text = extract_text_from_content(nullish_or(item.get("content"), item));
                if !text.is_empty() {
                    return text;
                }
            }
            String::new()
        }
        _ => String::new(),
    }
}

/// `extractInputAudioFromResponsesInput(input)`.
pub fn extract_input_audio_from_responses_input(input: &Value) -> Option<InputAudio> {
    input
        .as_array()?
        .iter()
        .find_map(|item| extract_input_audio_from_content(nullish_or(item.get("content"), item)))
}

/// `extractImageUrlFromResponsesInput(input)`.
pub fn extract_image_url_from_responses_input(input: &Value) -> Option<String> {
    input
        .as_array()?
        .iter()
        .find_map(|item| extract_image_url_from_content(nullish_or(item.get("content"), item)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // Expected values produced by running the TS original with bun.
    #[test]
    fn text_from_content() {
        assert_eq!(extract_text_from_content(&json!("hi")), "hi");
        assert_eq!(
            extract_text_from_content(
                &json!([{"type":"text","text":"a"},{"type":"input_text","text":""},{"type":"input_text","text":"b"},{"type":"image_url"},null,5])
            ),
            "a\nb"
        );
        assert_eq!(extract_text_from_content(&json!({"text":"x"})), "");
    }

    #[test]
    fn audio_and_image() {
        let content = json!([{"type":"input_audio","input_audio":{"data":"AAA","format":5}},{"type":"input_audio","input_audio":{"data":"BBB","format":"wav"}}]);
        assert_eq!(
            extract_input_audio_from_content(&content),
            Some(InputAudio {
                data: "BBB".into(),
                format: "wav".into()
            })
        );
        let img = json!([{"type":"IMAGE_URL","image_url":{"url":""}},{"type":"input_image","image_url":"https://x/y.png"}]);
        assert_eq!(
            extract_image_url_from_content(&img).as_deref(),
            Some("https://x/y.png")
        );
        let msgs = json!([{"role":"user","content":[{"type":"image_url","image_url":{"url":"a"}}]},{"role":"user","content":[{"type":"image_url","image_url":"b"}]}]);
        assert_eq!(extract_image_url_from_messages(&msgs).as_deref(), Some("b"));
        assert_eq!(extract_input_audio_from_messages(&msgs), None);
    }

    #[test]
    fn instructions() {
        let msgs = json!([{"role":"System","content":" Be nice "},{"role":"developer","content":[{"type":"text","text":"Be nice"}]},{"role":"developer","content":"Short"},{"role":"user","content":"u1"},{"role":"user","content":"u2"}]);
        assert_eq!(
            extract_instruction_text_from_messages(&msgs),
            "Be nice\n\nShort"
        );
        assert_eq!(extract_text_from_messages(&msgs), "u2");
        let input = json!([{"role":"system","content":"sys"},"plain",{"role":"user","content":[{"type":"input_text","text":"q"}]}]);
        assert_eq!(extract_instruction_text_from_responses_input(&input), "sys");
        assert_eq!(extract_text_from_responses_input(&input), "sys");
        assert_eq!(
            extract_text_from_responses_input(&json!([null, {"content":null,"type":"x"}, "str"])),
            "str"
        );
        assert_eq!(
            extract_instruction_text_from_request_body(
                &json!({"system":["a"," a ",5,"b"],"instructions":"b"})
            ),
            "a\n\nb"
        );
        assert_eq!(
            extract_instruction_text_from_request_body(&json!({"system":"s"})),
            "s"
        );
        assert_eq!(
            merge_instruction_text_with_prompt(" p ", " i "),
            "Instructions:\ni\n\nPrompt:\np"
        );
        assert_eq!(merge_instruction_text_with_prompt("p", ""), "p");
        assert_eq!(merge_instruction_text_with_prompt("  ", "i"), "");
    }
}
