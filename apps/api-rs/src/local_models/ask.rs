//! For the gateway's routes: asks the models of this machine for pictures, videos and
//! speech, whichever process runs them.

use bytes::Bytes;
use reqwest::Method;
use serde_json::{json, Value};

/// The answer of a local model.
pub struct Answer {
    pub status: u16,
    pub content_type: String,
    pub body: Bytes,
}

impl Answer {
    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or(Value::Null)
    }
}

/// `path` without `/v1`; `body` with its content type. The error is a status and words
/// for the client.
pub async fn ask(method: Method, path: &str, body: Option<(&str, Bytes)>) -> Result<Answer, (u16, String)> {
    let Some(link) = super::link() else { return Err((503, "Local models aren't running.".into())) };
    let timeout = std::time::Duration::from_millis(link.request_timeout_ms);
    let mut request = super::client().request(method, format!("{}/v1{path}", link.base)).bearer_auth(&link.key).timeout(timeout);
    if let Some((content_type, body)) = body {
        request = request.header("Content-Type", content_type).body(body);
    }
    let lost = |e: reqwest::Error| (502, format!("The local models didn't answer: {}", e.without_url()));
    let answer = request.send().await.map_err(lost)?;
    let status = answer.status().as_u16();
    let content_type = answer.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("application/json").to_string();
    let body = answer.bytes().await.map_err(lost)?;
    if !(200..300).contains(&status) {
        let message = serde_json::from_slice::<Value>(&body).ok().and_then(|v| v["error"]["message"].as_str().map(str::to_string));
        return Err((status, message.unwrap_or_else(|| "The local model failed.".into())));
    }
    Ok(Answer { status, content_type, body })
}

/// Asks for a picture or a video with what the client sent, which may be a conversation:
/// AnyGPT answers those with a picture too when the model makes pictures.
pub async fn make(path: &str, model: &str, prompt: &str, picture: Option<(&str, &str)>, sent: &Value) -> Result<Value, (u16, String)> {
    let body = wish(model, prompt, picture, sent);
    let answer = ask(Method::POST, path, Some(("application/json", Bytes::from(body.to_string())))).await?;
    Ok(answer.json())
}

fn wish(model: &str, prompt: &str, picture: Option<(&str, &str)>, sent: &Value) -> Value {
    let mut body = sent.as_object().cloned().unwrap_or_default();
    if body.contains_key("messages") || body.contains_key("input") {
        // Here `stream` is about the text around the picture.
        for name in ["messages", "input", "stream", "stream_options", "response_format"] {
            body.shift_remove(name);
        }
    }
    body.insert("model".into(), json!(model));
    body.insert("prompt".into(), json!(prompt));
    if let Some((field, address)) = picture {
        body.insert(field.into(), json!(address));
    }
    Value::Object(body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_conversation_becomes_a_wish() {
        let chat = json!({ "model": "local/x", "messages": [{ "role": "user", "content": "a cat" }], "stream": true, "response_format": { "type": "text" }, "size": "512x512" });
        assert_eq!(wish("local/x", "a cat", Some(("image", "data:x")), &chat), json!({ "model": "local/x", "size": "512x512", "prompt": "a cat", "image": "data:x" }));
        let own = json!({ "model": "local/x", "prompt": "a cat", "response_format": "url", "stream": true });
        assert_eq!(wish("local/x", "a cat", None, &own), own);
    }
}
