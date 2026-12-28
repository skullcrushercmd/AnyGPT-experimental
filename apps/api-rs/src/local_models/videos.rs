//! Videos take minutes, so they are made in the background: a request gets a number, and
//! asks with it how far the video is, like with OpenAI's `/v1/videos`. Finished videos
//! stay on the disk for a day.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use indexmap::IndexMap;
use parking_lot::Mutex;
use rand::RngCore;
use serde_json::{json, Value};

use super::pictures::{self, Video};
use super::scheduler::{Fail, Model, Scheduler};

/// Starts every number, so that the gateway knows whose video it is.
pub const PREFIX: &str = "video_local_";
const KEPT_SECONDS: i64 = 24 * 3600;
const MOST_WAITING: usize = 50;

pub fn is_local_video(id: &str) -> bool {
    id.strip_prefix(PREFIX).is_some_and(|n| n.len() == 32 && n.bytes().all(|b| b.is_ascii_hexdigit()))
}

struct Job {
    /// What the client is shown.
    shown: Value,
    work: Option<tokio::task::AbortHandle>,
}

/// All videos of this machine.
pub struct Videos {
    folder: PathBuf,
    jobs: Mutex<IndexMap<String, Job>>,
}

fn now() -> i64 {
    chrono::Utc::now().timestamp()
}

fn unknown(id: &str) -> Fail {
    Fail { status: 404, code: "video_not_found", message: format!("There is no video {id}. Videos are kept for a day.") }
}

fn is_over(shown: &Value) -> bool {
    matches!(shown["status"].as_str(), Some("completed" | "failed"))
}

impl Videos {
    pub fn new(state_dir: &Path) -> Videos {
        Videos { folder: state_dir.join("videos"), jobs: Mutex::default() }
    }

    fn file(&self, id: &str, end: &str) -> Option<PathBuf> {
        is_local_video(id).then(|| self.folder.join(format!("{id}.{end}")))
    }

    pub fn start(self: &Arc<Self>, http: reqwest::Client, scheduler: Arc<Scheduler>, model: Model, name: &str, wish: Video) -> Result<Value, Fail> {
        let mut number = [0u8; 16];
        rand::thread_rng().fill_bytes(&mut number);
        let id = format!("{PREFIX}{}", hex::encode(number));
        let shown = json!({
            "id": id,
            "object": "video",
            "model": name,
            "status": "queued",
            "progress": 0,
            "created_at": now(),
            "completed_at": null,
            "expires_at": null,
            "prompt": wish.prompt,
            "seconds": wish.seconds.to_string(),
            "size": format!("{}x{}", wish.size.0, wish.size.1),
            "error": null,
        });
        let mut jobs = self.jobs.lock();
        if jobs.values().filter(|j| !is_over(&j.shown)).count() >= MOST_WAITING {
            return Err(Fail { status: 429, code: "local_model_busy", message: "Too many videos are waiting. Try again later.".into() });
        }
        let (this, key) = (self.clone(), id.clone());
        let work = tokio::spawn(async move {
            let result = this.make(&http, &scheduler, &model, &key, &wish).await;
            this.finish(&key, result).await;
        });
        jobs.insert(id, Job { shown: shown.clone(), work: Some(work.abort_handle()) });
        Ok(shown)
    }

    fn change(&self, id: &str, change: impl FnOnce(&mut Value)) {
        if let Some(job) = self.jobs.lock().get_mut(id) {
            change(&mut job.shown);
        }
    }

    async fn make(&self, http: &reqwest::Client, scheduler: &Arc<Scheduler>, model: &Model, id: &str, wish: &Video) -> Result<(Bytes, String), Fail> {
        // A video may wait longer than a request.
        let lease = loop {
            match scheduler.acquire(&model.id).await {
                Err(fail) if fail.code == "local_model_busy" => tokio::time::sleep(Duration::from_secs(1)).await,
                other => break other?,
            }
        };
        self.change(id, |v| v["status"] = json!("in_progress"));
        let seen = |part: f64| self.change(id, |v| v["progress"] = json!((part * 100.0) as u32));
        pictures::film(http, model, lease, wish, &seen).await
    }

    async fn finish(&self, id: &str, result: Result<(Bytes, String), Fail>) {
        let stored = match result {
            Ok((video, kind)) => {
                let end = if kind == "video/mp4" { "mp4" } else { "webm" };
                let path = self.file(id, end).unwrap_or_default();
                let written = tokio::task::spawn_blocking(move || super::write_file(&path, &video)).await.map_err(|e| e.to_string()).and_then(|r| r.map_err(|e| e.to_string()));
                written.map_err(|e| Fail { status: 500, code: "local_model_failed", message: format!("The video was not saved: {e}.") })
            }
            Err(fail) => Err(fail),
        };
        self.change(id, |v| match &stored {
            Ok(()) => {
                v["status"] = json!("completed");
                v["progress"] = json!(100);
                v["completed_at"] = json!(now());
                v["expires_at"] = json!(now() + KEPT_SECONDS);
            }
            Err(fail) => {
                tracing::warn!("[LocalModels] {id}: {}", fail.message);
                v["status"] = json!("failed");
                v["error"] = json!({ "code": fail.code, "message": fail.message });
            }
        });
        let shown = self.jobs.lock().get(id).map(|j| j.shown.clone());
        if let (Some(shown), Some(path)) = (shown, self.file(id, "json")) {
            let _ = super::write_file(&path, shown.to_string().as_bytes());
        }
        self.tidy();
    }

    pub fn show(&self, id: &str) -> Result<Value, Fail> {
        if let Some(job) = self.jobs.lock().get(id) {
            return Ok(job.shown.clone());
        }
        // From before a restart.
        let stored = self.file(id, "json").and_then(|p| std::fs::read(p).ok()).and_then(|b| serde_json::from_slice(&b).ok());
        stored.ok_or_else(|| unknown(id))
    }

    /// All videos, newest first.
    pub fn all(&self) -> Vec<Value> {
        let mut out: IndexMap<String, Value> = self.jobs.lock().iter().map(|(id, j)| (id.clone(), j.shown.clone())).collect();
        for entry in std::fs::read_dir(&self.folder).into_iter().flatten().flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let Some(id) = name.strip_suffix(".json").filter(|id| is_local_video(id) && !out.contains_key(*id)) else { continue };
            if let Ok(shown) = self.show(id) {
                out.insert(id.to_string(), shown);
            }
        }
        let mut out: Vec<Value> = out.into_values().collect();
        out.sort_by_key(|v| std::cmp::Reverse(v["created_at"].as_i64()));
        out
    }

    /// Where the finished video is, and what it is.
    pub fn content(&self, id: &str) -> Result<(PathBuf, &'static str), Fail> {
        let shown = self.show(id)?;
        match shown["status"].as_str() {
            Some("completed") => {
                let found = [("webm", "video/webm"), ("mp4", "video/mp4")].into_iter().filter_map(|(end, kind)| Some((self.file(id, end)?, kind))).find(|(p, _)| p.is_file());
                found.ok_or_else(|| unknown(id))
            }
            Some("failed") => Err(Fail { status: 409, code: "video_failed", message: shown["error"]["message"].as_str().unwrap_or("The video failed.").to_string() }),
            _ => Err(Fail { status: 409, code: "video_not_ready", message: format!("The video isn't ready yet ({} %).", shown["progress"]) }),
        }
    }

    /// Forgets a video, and stops it when it is being made.
    pub fn delete(&self, id: &str) -> Result<Value, Fail> {
        let known = self.show(id)?;
        if let Some(work) = self.jobs.lock().shift_remove(id).and_then(|j| j.work).filter(|_| !is_over(&known)) {
            work.abort();
        }
        for end in ["webm", "mp4", "json"] {
            if let Some(path) = self.file(id, end) {
                let _ = std::fs::remove_file(path);
            }
        }
        Ok(json!({ "id": id, "object": "video.deleted", "deleted": true }))
    }

    /// Removes videos that are older than a day.
    pub fn tidy(&self) {
        let oldest = now() - KEPT_SECONDS;
        self.jobs.lock().retain(|_, j| !is_over(&j.shown) || j.shown["created_at"].as_i64().unwrap_or(0) + 3600 > oldest);
        for entry in std::fs::read_dir(&self.folder).into_iter().flatten().flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let ours = name.split_once('.').is_some_and(|(id, end)| is_local_video(id) && matches!(end, "webm" | "mp4" | "json"));
            let at = entry.metadata().ok().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(i64::MAX, |d| d.as_secs() as i64);
            if ours && at < oldest {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers() {
        assert!(is_local_video(&format!("{PREFIX}{}", "a1".repeat(16))));
        for other in ["video_abc", "video_local_../../etc", "video_local_", "video_local_zz"] {
            assert!(!is_local_video(other));
        }
    }

    #[tokio::test]
    async fn kept_on_the_disk() {
        let t = tempfile::tempdir().unwrap();
        let id = format!("{PREFIX}{}", "0f".repeat(16));
        let videos = Videos::new(t.path());
        videos.jobs.lock().insert(id.clone(), Job { shown: json!({ "id": id, "status": "queued", "progress": 0, "created_at": now() }), work: None });
        assert_eq!(videos.content(&id).unwrap_err().status, 409);
        videos.finish(&id, Ok((Bytes::from_static(b"webm"), "video/webm".into()))).await;
        // Another process, or this one after a restart.
        let videos = Videos::new(t.path());
        assert_eq!(videos.show(&id).unwrap()["status"], "completed");
        let (path, kind) = videos.content(&id).unwrap();
        assert_eq!((std::fs::read(path).unwrap(), kind), (b"webm".to_vec(), "video/webm"));
        videos.delete(&id).unwrap();
        assert_eq!(videos.show(&id).unwrap_err().status, 404);
        assert_eq!(std::fs::read_dir(t.path().join("videos")).unwrap().count(), 0);
    }
}
