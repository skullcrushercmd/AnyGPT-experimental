//! Pictures, videos and speech from models on this machine (`crate::local_models`).

use bytes::Bytes;
use reqwest::Method;
use serde_json::{json, Value};

use super::shared::send_error;
use crate::local_models::{self, videos::is_local_video};
use crate::support::compat::Response;

/// The answer of a local model.
pub(super) struct Answer {
    pub status: u16,
    pub content_type: String,
    pub body: Bytes,
}

impl Answer {
    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or(Value::Null)
    }
}

async fn ask(method: Method, path: &str, body: Option<(&str, Bytes)>) -> Result<Answer, (u16, String)> {
    let Some(link) = local_models::link() else { return Err((503, "Local models aren't running.".into())) };
    let timeout = std::time::Duration::from_millis(link.request_timeout_ms);
    let mut request = local_models::client().request(method, format!("{}/v1{path}", link.base)).bearer_auth(&link.key).timeout(timeout);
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

/// Sends a request on as it came, and the answer back. `None`: the client was told what
/// went wrong, and there is nothing to bill.
pub(super) async fn forward(res: &Response, path: &str, content_type: &str, body: Bytes) -> Option<Answer> {
    match ask(Method::POST, path, Some((content_type, body))).await {
        Ok(answer) => {
            send(res, &answer);
            Some(answer)
        }
        Err((status, message)) => {
            send_error(res, status, &message);
            None
        }
    }
}

fn send(res: &Response, answer: &Answer) {
    if !res.completed() {
        res.status(answer.status).set_header("Content-Type", &answer.content_type);
        res.end(Some(answer.body.clone()));
    }
}

/// `GET /videos/{id}`, `GET /videos/{id}/content` and `DELETE /videos/{id}`.
pub(super) async fn video(res: &Response, method: Method, id: &str, content: bool) {
    let path = format!("/videos/{id}{}", if content { "/content" } else { "" });
    match ask(method, &path, None).await {
        Ok(answer) => send(res, &answer),
        Err((status, message)) => send_error(res, status, &message),
    }
}

/// All videos of this machine, newest first.
pub(super) async fn videos() -> Vec<Value> {
    if local_models::link().is_none() {
        return Vec::new();
    }
    let list = ask(Method::GET, "/videos", None).await.map(|a| a.json()).unwrap_or(Value::Null);
    list["data"].as_array().cloned().unwrap_or_default()
}

/// What can't be done with a video that was made here: tells the client, and returns
/// whether it is one.
pub(super) fn refuse_video(res: &Response, id: &str, what: &str) -> bool {
    let ours = is_local_video(id) || local_models::is_local_model(id);
    if ours {
        send_error(res, 400, &format!("Bad Request: {what} isn't available for models on this machine. Start a new one with /v1/videos."));
    }
    ours
}

/// Puts the videos of this machine in front of a provider's list.
pub(super) fn with_own(own: Vec<Value>, mut list: Value) -> Value {
    if own.is_empty() {
        return list;
    }
    let data = list.get_mut("data").and_then(Value::as_array_mut).map(std::mem::take).unwrap_or_default();
    let mut out = if list.is_object() { list } else { json!({ "object": "list" }) };
    out["data"] = own.into_iter().chain(data).collect();
    out
}
