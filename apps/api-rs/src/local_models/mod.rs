//! Models that were downloaded to this machine, served on its GPU.
//!
//! The gateway finds the models, or pulls them from Hugging Face, runs a program for each
//! (llama.cpp for text, stable-diffusion.cpp for pictures and videos, CrispASR for
//! speech), and switches between them as requests come in. To the rest of the gateway they are one more
//! provider, `local`, that only exists in memory: it is added to what the data manager
//! loads (`overlay`) and never saved, because the stored files can be shared with
//! gateways on machines that don't have these models.
//!
//! - `config`: the settings; `discover` and `gguf`: which models there are;
//! - `gpu` and `fit`: how much room there is and how much a model needs;
//! - `plan`: which models should be on the GPU; `scheduler`: makes it so, request by
//!   request; `engine`, `child` and `park`: the processes and the NVIDIA driver;
//! - `runtime`: the endpoint on 127.0.0.1 that the `local` provider points to; `media`,
//!   `pictures`, `videos` and `speech`: requests that aren't text; `ask`: the gateway's
//!   side of those;
//! - `pull`: gets models: `hub` asks Hugging Face and Ollama's library, `catalog` knows
//!   which files belong together, `download` gets them, `store` keeps records of them, and
//!   `programs` installs what runs them.

pub mod ask;
pub mod bench;
pub mod catalog;
pub mod child;
pub mod commands;
pub mod config;
pub mod discover;
pub mod download;
pub mod engine;
pub mod fit;
pub mod gguf;
pub mod gpu;
pub mod hub;
pub mod media;
pub mod park;
pub mod pictures;
pub mod plan;
pub mod programs;
pub mod pull;
pub mod pulls;
pub mod runtime;
pub mod scheduler;
pub mod speech;
pub mod store;
pub mod videos;

use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use once_cell::sync::Lazy;
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::modules::data_manager::DataType;
use crate::modules::error_classification::DetailedError;
use store::Kind;

/// The provider's id. It holds "local", which keeps it out of what gateways on several
/// machines coordinate with each other.
pub const PROVIDER_ID: &str = "local";

/// A model as the gateway lists it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Listed {
    pub id: String,
    pub created: u64,
    pub capabilities: Vec<String>,
    pub context: u64,
    #[serde(default)]
    pub kind: Kind,
}

/// Where the models are served, and which.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Link {
    /// `http://127.0.0.1:<port>`
    pub base: String,
    pub key: String,
    pub request_timeout_ms: u64,
    pub models: Vec<Listed>,
}

static LINK: RwLock<Option<Arc<Link>>> = RwLock::new(None);
static GENERATION: AtomicU64 = AtomicU64::new(0);

static CLIENT: Lazy<reqwest::Client> =
    Lazy::new(|| reqwest::Client::builder().no_proxy().tcp_nodelay(true).pool_max_idle_per_host(256).build().unwrap_or_default());

/// For requests to this machine: never through a proxy.
pub fn client() -> &'static reqwest::Client {
    &CLIENT
}

pub fn link() -> Option<Arc<Link>> {
    LINK.read().clone()
}

pub(crate) fn set_link(link: Link) {
    let mut current = LINK.write();
    if current.as_deref() != Some(&link) {
        *current = Some(Arc::new(link));
        GENERATION.fetch_add(1, Ordering::Release);
    }
}

/// Changes whenever the local models do, for caches of the model list.
pub fn generation() -> u64 {
    GENERATION.load(Ordering::Acquire)
}

/// Whether a provider's address is the local models' own.
pub fn is_local_url(url: &str) -> bool {
    LINK.read().as_ref().is_some_and(|l| url.strip_prefix(l.base.as_str()).is_some_and(|rest| rest.is_empty() || rest.starts_with('/')))
}

/// Whether a model is served on this machine.
pub fn is_local_model(id: &str) -> bool {
    LINK.read().as_ref().is_some_and(|l| l.models.iter().any(|m| m.id == id))
}

/// What a model of this machine does.
pub fn kind_of(id: &str) -> Option<Kind> {
    LINK.read().as_ref().and_then(|l| l.models.iter().find(|m| m.id == id).map(|m| m.kind))
}

/// How long a request may take in all: it can wait for other models and for loading.
pub fn request_timeout_ms() -> u64 {
    LINK.read().as_ref().map_or(1_800_000, |l| l.request_timeout_ms)
}

/// The error a client gets when a local model didn't answer, with the model server's own
/// words and status.
pub fn error(status: Option<u16>, code: Option<&str>, message: &str) -> DetailedError {
    let status = status.filter(|s| (400..600).contains(s)).unwrap_or(502);
    DetailedError::new(message)
        .with("status", status)
        .with("statusCode", status)
        .with("code", code.unwrap_or("local_model_error"))
        .with("localModel", true)
        .with("retryable", false)
        .with("__providerUniqueLogged", true)
}

pub fn is_local_error(error: &Value) -> bool {
    error.get("localModel") == Some(&Value::Bool(true))
}

// ---------------------------------------------------------------------------
// The provider and its models
// ---------------------------------------------------------------------------

/// Adds the local models to what is stored. `taken`: ids that are stored already.
fn with_models(base: &Value, link: &Link) -> Value {
    let mut out = base.clone();
    let Some(data) = out.get_mut("data").and_then(Value::as_array_mut) else { return out };
    let taken: std::collections::HashSet<String> = data.iter().filter_map(|m| m.get("id")?.as_str().map(str::to_string)).collect();
    for m in link.models.iter().filter(|m| !taken.contains(&m.id)) {
        data.push(json!({
            "id": m.id,
            "object": "model",
            "created": m.created,
            "owned_by": PROVIDER_ID,
            "providers": 1,
            "context_length": m.context,
            "capabilities": m.capabilities,
            "pricing": { "input": 0, "output": 0, "unit": "per_million_tokens" },
        }));
    }
    out
}

fn with_provider(base: &Value, link: &Link) -> Value {
    let mut out = base.clone();
    let Some(list) = out.as_array_mut() else { return out };
    list.retain(|p| p.get("id").and_then(Value::as_str) != Some(PROVIDER_ID));
    let models: Map<String, Value> =
        link.models.iter().map(|m| (m.id.clone(), json!({ "id": m.id, "token_generation_speed": 0, "response_times": [], "errors": 0 }))).collect();
    list.push(json!({
        "id": PROVIDER_ID,
        "apiKey": link.key,
        "provider_url": format!("{}/v1/chat/completions", link.base),
        "streamingCompatible": true,
        "disabled": false,
        "errors": 0,
        "provider_score": 100,
        "models": models,
    }));
    out
}

struct Overlaid {
    base: Arc<Value>,
    generation: u64,
    out: Arc<Value>,
}

static OVERLAID: Mutex<[Option<Overlaid>; 2]> = Mutex::new([None, None]);

/// What the data manager loaded, with the local models in it. The same input gives the
/// same `Arc`, so readers that compare pointers see no change where there is none.
pub fn overlay(dt: DataType, base: Arc<Value>) -> Arc<Value> {
    let slot = match dt {
        DataType::Providers => 0,
        DataType::Models => 1,
        DataType::Keys => return base,
    };
    let generation = generation();
    if generation == 0 {
        return base;
    }
    let Some(link) = link() else { return base };
    let mut cache = OVERLAID.lock();
    if let Some(o) = &cache[slot] {
        if o.generation == generation && Arc::ptr_eq(&o.base, &base) {
            return o.out.clone();
        }
    }
    let out = Arc::new(if slot == 0 { with_provider(&base, &link) } else { with_models(&base, &link) });
    cache[slot] = Some(Overlaid { base, generation, out: out.clone() });
    out
}

/// Writes a file in one step, readable for the owner only.
pub(crate) fn write_file(path: &Path, bytes: &[u8]) -> io::Result<()> {
    use std::io::Write;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let new = path.with_extension(format!("{}.new", std::process::id()));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let written = options.open(&new).and_then(|mut f| f.write_all(bytes)).and_then(|()| std::fs::rename(&new, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&new);
    }
    written
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a_link() -> Link {
        let m = |id: &str| Listed { id: id.into(), created: 1, capabilities: vec!["text".into()], context: 4096, kind: Kind::Text };
        Link { base: "http://127.0.0.1:4100".into(), key: "k".into(), request_timeout_ms: 5, models: vec![m("local/a"), m("gpt-x")] }
    }

    #[test]
    fn the_stored_lists_stay_as_they_are() {
        let models = json!({"object": "list", "data": [{"id": "gpt-x", "owned_by": "openai"}]});
        let out = with_models(&models, &a_link());
        let ids: Vec<&str> = out["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
        assert_eq!(ids, ["gpt-x", "local/a"]);
        assert_eq!(out["data"][0]["owned_by"], "openai");
        let providers = json!([{"id": "openai-1", "models": {}}]);
        let out = with_provider(&providers, &a_link());
        assert_eq!(out[1]["provider_url"], "http://127.0.0.1:4100/v1/chat/completions");
        assert!(out[1]["models"].get("local/a").is_some());
        // Broken input is left alone.
        assert_eq!(with_models(&json!({}), &a_link()), json!({}));
        assert_eq!(with_provider(&json!(null), &a_link()), json!(null));
    }

    #[test]
    fn errors_keep_their_status() {
        let e = error(Some(422), Some("local_model_too_large"), "no room").to_value();
        assert_eq!((e["statusCode"].as_u64(), e["message"].as_str()), (Some(422), Some("no room")));
        assert!(is_local_error(&e));
        assert_eq!(error(Some(200), None, "x").to_value()["status"], 502);
    }

    #[cfg(unix)]
    #[test]
    fn files_are_private() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a/b.json");
        write_file(&path, b"1").unwrap();
        write_file(&path, b"2").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"2");
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(std::fs::read_dir(path.parent().unwrap()).unwrap().count(), 1);
    }
}
