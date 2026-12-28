//! The endpoint on 127.0.0.1 that serves the local models with the OpenAI API, and the
//! one process per machine that owns the GPU.
//!
//! Every gateway process on the machine (`CLUSTER_MODE=process` starts several) opens the
//! same state folder. The one that gets its lock runs the models; the others send their
//! requests to it, and one of them takes over when it ends.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use parking_lot::{Mutex, RwLock};
use rand::RngCore;
use serde_json::{json, Value};
use subtle::ConstantTimeEq;
use tokio::sync::watch;

use super::config::{self, Config, ModelSettings, SettingsFile};
use super::discover::{self, Found};
use super::engine::{self, Engine};
use super::gguf::GgufInfo;
use super::scheduler::{Fail, Lease, Model, Options, Scheduler};
use super::{Link, Listed};

const LARGEST_BODY: usize = 512 * 1024 * 1024;

/// What the last look at the disk gave.
#[derive(Default, Clone, PartialEq)]
struct Catalog {
    models: Vec<Model>,
    listed: Vec<Listed>,
    /// Every name a model is called by, lower case.
    names: HashMap<String, String>,
    /// Files that can't be served, and why.
    unavailable: Vec<(String, String)>,
}

#[derive(Default)]
struct Inner {
    scheduler: Option<Arc<Scheduler>>,
    engine: Option<Arc<Engine>>,
    catalog: Catalog,
    settings: SettingsFile,
    /// What stands in the way, in words for the person who runs the gateway.
    problems: Vec<String>,
}

pub struct Local {
    config: Config,
    base: String,
    key: String,
    http: reqwest::Client,
    inner: RwLock<Inner>,
    headers: Arc<Mutex<discover::Cache>>,
    looking: tokio::sync::Mutex<()>,
}

/// The endpoint's owner in this process, when it is this one.
static OWN: RwLock<Option<Arc<Local>>> = RwLock::new(None);
static STARTED: AtomicBool = AtomicBool::new(false);

// ---------------------------------------------------------------------------
// The catalog
// ---------------------------------------------------------------------------

fn capabilities(found: &Found, settings: &ModelSettings) -> Vec<String> {
    if !settings.capabilities.is_empty() {
        return settings.capabilities.clone();
    }
    let info = &found.info;
    let mut out = vec!["text"];
    if info.vision {
        out.push("image_input");
    }
    if info.audio {
        out.push("audio_input");
    }
    if info.chat_template && !info.is_embedding() {
        out.push("tool_calling");
    }
    out.into_iter().map(String::from).collect()
}

fn catalog(found: Vec<Found>, settings: &SettingsFile, config: &Config) -> (Catalog, Vec<String>) {
    let mut out = Catalog::default();
    let mut problems = Vec::new();
    let mut all = found;
    let bare = |id: &str| id.to_lowercase().strip_prefix(&config.prefix).map_or_else(|| id.to_lowercase(), str::to_string);
    let mut own: HashMap<String, ModelSettings> = HashMap::new();
    for (name, s) in &settings.models {
        let id = format!("{}{}", config.prefix, bare(name));
        if !all.iter().any(|f| f.id == id) {
            if s.command.is_empty() {
                problems.push(format!("{} has settings for {name}, but there is no such model.", config.settings_file.display()));
                continue;
            }
            // A model that only its command knows.
            let bytes = s.memory_gb.map_or(0, |gb| (gb * (1u64 << 30) as f64) as u64);
            let path = PathBuf::from(s.command.first().cloned().unwrap_or_default());
            all.push(Found { id: id.clone(), path, files: Vec::new(), projector: None, bytes, modified_ms: 0, info: GgufInfo::default(), problem: None, record: None });
        }
        own.insert(id, s.clone());
    }
    let ids: std::collections::HashSet<String> = all.iter().map(|f| f.id.clone()).collect();
    for f in all {
        let s = own.remove(&f.id).unwrap_or_default();
        if s.hidden {
            continue;
        }
        if let (Some(problem), true) = (&f.problem, s.command.is_empty()) {
            out.unavailable.push((f.id.clone(), problem.clone()));
            continue;
        }
        let context = s.context.unwrap_or(config.context);
        let args = config.args.iter().chain(&s.args).cloned().collect();
        let mut listed = Listed {
            id: f.id.clone(),
            created: f.modified_ms / 1000,
            capabilities: capabilities(&f, &s),
            context: if f.info.context_length > 0 { context.min(f.info.context_length) } else { context },
        };
        out.names.insert(f.id.to_lowercase(), f.id.clone());
        out.listed.push(listed.clone());
        for alias in &s.aliases {
            let name = alias.trim().to_lowercase();
            if name.is_empty() || ids.contains(&name) || out.names.contains_key(&name) {
                problems.push(format!("The name {alias} for {} is taken or empty.", f.id));
                continue;
            }
            out.names.insert(name.clone(), f.id.clone());
            listed.id = name;
            out.listed.push(listed.clone());
        }
        out.models.push(Model { id: f.id.clone(), found: f, settings: s, args, context });
    }
    (out, problems)
}

// ---------------------------------------------------------------------------
// The endpoint
// ---------------------------------------------------------------------------

impl IntoResponse for Fail {
    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.status).unwrap_or(StatusCode::BAD_GATEWAY);
        (status, Json(json!({ "error": { "message": self.message, "type": "local_model_error", "code": self.code } }))).into_response()
    }
}

fn bad(status: u16, message: &str) -> Response {
    Fail { status, code: "invalid_request", message: message.into() }.into_response()
}

async fn check_key(State(local): State<Arc<Local>>, request: Request, next: Next) -> Response {
    let given = request.headers().get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer ")).unwrap_or("");
    if !bool::from(given.as_bytes().ct_eq(local.key.as_bytes())) {
        return bad(401, "Wrong key.");
    }
    next.run(request).await
}

/// How a model server ended, when it did so just now.
async fn last_words(lease: &Lease) -> Option<String> {
    let mut ended = lease.ended.clone();
    let how = tokio::time::timeout(Duration::from_secs(1), ended.wait_for(Option::is_some)).await.ok()?.ok()?.clone();
    how
}

async fn serve(State(local): State<Arc<Local>>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let Ok(body) = axum::body::to_bytes(body, LARGEST_BODY).await else { return bad(413, "The request is too large.") };
    let Ok(mut json) = serde_json::from_slice::<Value>(&body) else { return bad(400, "The request is not valid JSON.") };
    let Some(name) = json.get("model").and_then(Value::as_str) else { return bad(400, "The request names no model.") };
    let (scheduler, model) = match local.find(name) {
        Ok(found) => found,
        Err(fail) => return fail.into_response(),
    };
    let lease = match scheduler.acquire(&model.id).await {
        Ok(lease) => lease,
        Err(fail) => return fail.into_response(),
    };
    let body = match &model.settings.upstream_model {
        Some(name) => {
            json["model"] = json!(name);
            serde_json::to_vec(&json).unwrap_or_default().into()
        }
        None => body,
    };
    drop(json);
    let path = parts.uri.path_and_query().map_or("/", |p| p.as_str());
    let sent = local.http.request(parts.method, format!("{}{path}", lease.url)).header(header::CONTENT_TYPE, "application/json").bearer_auth(&lease.key).body(body).send().await;
    let answer = match sent {
        Ok(answer) => answer,
        Err(e) => {
            let how = last_words(&lease).await.unwrap_or_else(|| e.without_url().to_string());
            tracing::error!("[LocalModels] {} didn't answer: {how}", model.id);
            return Fail { status: 502, code: "local_model_failed", message: format!("{} stopped while it answered: {how}.", model.id) }.into_response();
        }
    };
    let mut response = Response::builder().status(answer.status());
    if let Some(kind) = answer.headers().get(header::CONTENT_TYPE) {
        response = response.header(header::CONTENT_TYPE, kind);
    }
    // The model stays where it is until the last byte is out, or the client is gone.
    let stream = answer.bytes_stream().map(move |chunk| {
        let _held = &lease;
        chunk
    });
    response.body(Body::from_stream(stream)).unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response())
}

async fn status(State(local): State<Arc<Local>>) -> Json<Value> {
    Json(local.status())
}

fn named(body: &Value) -> Result<&str, Fail> {
    body.get("model").and_then(Value::as_str).ok_or(Fail { status: 400, code: "invalid_request", message: "Name a model: {\"model\": \"...\"}.".into() })
}

async fn load(State(local): State<Arc<Local>>, Json(body): Json<Value>) -> Response {
    let go = async {
        let (scheduler, model) = local.find(named(&body)?)?;
        let begin = std::time::Instant::now();
        scheduler.acquire(&model.id).await?;
        Ok::<_, Fail>(json!({ "model": model.id, "ms": begin.elapsed().as_millis() as u64 }))
    };
    go.await.map_or_else(IntoResponse::into_response, |v| Json(v).into_response())
}

async fn unload(State(local): State<Arc<Local>>, Json(body): Json<Value>) -> Response {
    let go = || {
        let (scheduler, model) = local.find(named(&body)?)?;
        scheduler.unload(&model.id)?;
        Ok::<_, Fail>(json!({ "model": model.id }))
    };
    go().map_or_else(IntoResponse::into_response, |v| Json(v).into_response())
}

async fn rescan(State(local): State<Arc<Local>>) -> Json<Value> {
    local.look().await;
    Json(local.status())
}

fn router(local: Arc<Local>) -> Router {
    Router::new()
        .route("/v1/{*path}", any(serve))
        .route("/status", get(status))
        .route("/load", post(load))
        .route("/unload", post(unload))
        .route("/rescan", post(rescan))
        .layer(axum::extract::DefaultBodyLimit::disable())
        .layer(axum::middleware::from_fn_with_state(local.clone(), check_key))
        .with_state(local)
}

impl Local {
    fn find(&self, name: &str) -> Result<(Arc<Scheduler>, Model), Fail> {
        let inner = self.inner.read();
        let Some(scheduler) = &inner.scheduler else {
            let why = inner.problems.first().cloned().unwrap_or_else(|| "they are still being set up".into());
            return Err(Fail { status: 503, code: "local_models_off", message: format!("Local models can't run: {why}.") });
        };
        let id = inner.catalog.names.get(&name.to_lowercase()).ok_or_else(|| Fail::unknown(name))?;
        let model = inner.catalog.models.iter().find(|m| m.id == *id).cloned().ok_or_else(|| Fail::unknown(name))?;
        Ok((scheduler.clone(), model))
    }

    fn status(&self) -> Value {
        let inner = self.inner.read();
        let mut out = json!({
            "enabled": true,
            "running": inner.scheduler.is_some(),
            "problems": inner.problems,
            "unavailable": inner.catalog.unavailable.iter().map(|(id, why)| json!({ "id": id, "problem": why })).collect::<Vec<_>>(),
        });
        if let Some(engine) = &inner.engine {
            let m = engine.machine();
            out["engine"] = json!(m.server.display().to_string());
            out["driver"] = json!(m.driver);
            out["devices"] = m.devices.iter().map(|d| json!({ "name": d.name, "label": d.label, "bytes": d.total })).collect();
        }
        if let (Some(scheduler), Some(out)) = (&inner.scheduler, out.as_object_mut()) {
            if let Value::Object(more) = scheduler.status() {
                out.extend(more);
            }
        }
        out
    }

    /// Looks for the engine (until it is there) and for models, and tells the gateway.
    async fn look(self: &Arc<Self>) {
        let _one_at_a_time = self.looking.lock().await;
        let mut problems = Vec::new();
        if self.inner.read().scheduler.is_none() {
            match engine::detect(&self.config).await {
                Ok(machine) => {
                    for d in &machine.devices {
                        tracing::info!("[LocalModels] Using {}: {} ({}).", d.name, d.label, super::fit::gb(d.total));
                    }
                    let memory = machine.memory();
                    let engine = Arc::new(Engine::new(&self.config, machine));
                    let c = &self.config;
                    let options = Options {
                        max_loaded: c.max_loaded,
                        park: c.park,
                        park_idle_ms: c.park_idle_ms,
                        idle_ms: c.idle_ms,
                        cpu_offload: c.cpu_offload,
                        queue_timeout_ms: c.queue_timeout_ms,
                        gpu_memory: c.gpu_memory,
                        gpu_reserve: if engine.machine().on_cpu() { memory[0].0 / 10 } else { c.gpu_reserve },
                    };
                    let scheduler = Scheduler::new(engine.clone(), options, &memory);
                    let mut inner = self.inner.write();
                    inner.engine = Some(engine);
                    inner.scheduler = Some(scheduler);
                }
                Err(why) => problems.push(why),
            }
        }
        if let Some(engine) = &self.inner.read().engine {
            problems.extend(engine.machine().notes.iter().cloned());
        }
        let settings = match config::read_settings(&self.config.settings_file) {
            Ok(s) => s,
            Err(why) => {
                // Go on with what was read last.
                problems.push(why);
                self.inner.read().settings.clone()
            }
        };
        let (headers, config) = (self.headers.clone(), self.config.clone());
        let found = tokio::task::spawn_blocking(move || {
            let places = discover::places(&config, &|name| std::env::var(name).ok());
            discover::scan(&places, &config.downloads, &config.prefix, &mut headers.lock())
        })
        .await
        .unwrap_or_default();
        let (catalog, more) = catalog(found, &settings, &self.config);
        problems.extend(more);
        let mut inner = self.inner.write();
        if inner.problems != problems {
            problems.iter().filter(|p| !inner.problems.contains(p)).for_each(|p| tracing::warn!("[LocalModels] {p}"));
        }
        if inner.catalog != catalog {
            tracing::info!("[LocalModels] {} model(s) on this machine: {}", catalog.models.len(), catalog.models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>().join(", "));
            for (id, why) in &catalog.unavailable {
                tracing::warn!("[LocalModels] {id} can't be served: {why}.");
            }
        }
        inner.problems = problems;
        inner.settings = settings;
        inner.catalog = catalog;
        // Without an engine there is nothing to offer.
        let models = if inner.scheduler.is_some() { inner.catalog.listed.clone() } else { Vec::new() };
        if let Some(scheduler) = &inner.scheduler {
            scheduler.set_models(inner.catalog.models.clone());
        }
        drop(inner);
        let link = Link { base: self.base.clone(), key: self.key.clone(), request_timeout_ms: self.config.request_timeout_ms, models };
        if super::link().as_deref() != Some(&link) {
            let text = serde_json::to_vec(&link).unwrap_or_default();
            if let Err(e) = super::write_file(&link_file(&self.config), &text) {
                tracing::warn!("[LocalModels] {} was not written: {e}", link_file(&self.config).display());
            }
            super::set_link(link);
        }
    }
}

// ---------------------------------------------------------------------------
// One owner per machine
// ---------------------------------------------------------------------------

fn link_file(config: &Config) -> PathBuf {
    config.state_dir.join("runtime.json")
}

/// The lock on the state folder, or `None` while another process has it.
fn lock(dir: &Path) -> std::io::Result<Option<File>> {
    std::fs::create_dir_all(dir)?;
    let file = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(dir.join("lock"))?;
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: a valid descriptor.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            let e = std::io::Error::last_os_error();
            return if e.kind() == std::io::ErrorKind::WouldBlock { Ok(None) } else { Err(e) };
        }
    }
    Ok(Some(file))
}

async fn own(config: Config, ready: watch::Sender<bool>) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", config.port)).await?;
    let mut key = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut key);
    let local = Arc::new(Local {
        base: format!("http://127.0.0.1:{}", listener.local_addr()?.port()),
        key: hex::encode(key),
        http: reqwest::Client::builder().no_proxy().tcp_nodelay(true).connect_timeout(Duration::from_secs(5)).build().unwrap_or_default(),
        inner: RwLock::new(Inner::default()),
        headers: Arc::new(Mutex::new(discover::Cache::default())),
        looking: tokio::sync::Mutex::new(()),
        config,
    });
    *OWN.write() = Some(local.clone());
    let app = router(local.clone());
    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, app).await {
            tracing::error!("[LocalModels] The endpoint stopped: {e}");
        }
    });
    local.look().await;
    let _ = ready.send(true);
    for name in local.config.preload.clone() {
        match local.find(&name) {
            Ok((scheduler, model)) => {
                tokio::spawn(async move { scheduler.acquire(&model.id).await.map(drop) });
            }
            Err(fail) => tracing::warn!("[LocalModels] LOCAL_MODELS_PRELOAD: {}", fail.message),
        }
    }
    if local.config.scan_ms == 0 {
        std::future::pending::<()>().await;
    }
    loop {
        tokio::time::sleep(Duration::from_millis(local.config.scan_ms.max(1_000))).await;
        local.look().await;
    }
}

async fn run(config: Config, ready: watch::Sender<bool>) {
    let mut told = false;
    loop {
        match lock(&config.state_dir) {
            Ok(Some(_lock)) => {
                if let Err(e) = own(config, ready).await {
                    tracing::error!("[LocalModels] Local models are off: the endpoint on 127.0.0.1 didn't start: {e}");
                }
                return;
            }
            Ok(None) => {
                if !std::mem::replace(&mut told, true) {
                    tracing::info!("[LocalModels] Another process on this machine runs the models; requests go there.");
                }
                if let Some(link) = std::fs::read(link_file(&config)).ok().and_then(|b| serde_json::from_slice::<Link>(&b).ok()) {
                    super::set_link(link);
                    let _ = ready.send(true);
                }
            }
            Err(e) => {
                tracing::error!("[LocalModels] Local models are off: {} can't be used: {e}", config.state_dir.display());
                let _ = ready.send(true);
                return;
            }
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

/// Starts local models with these settings. Returns when the first look at the machine is
/// done, or after a few seconds: the rest goes on in the background.
pub async fn start_with(config: Config) {
    if STARTED.swap(true, Ordering::SeqCst) {
        return;
    }
    let (tx, mut rx) = watch::channel(false);
    tokio::spawn(run(config, tx));
    let _ = tokio::time::timeout(Duration::from_secs(15), rx.wait_for(|ready| *ready)).await;
}

/// Starts local models when the settings turn them on.
pub async fn start() {
    if let Some(config) = config::from_env() {
        start_with(config).await;
    }
}

/// Ends all models. Call it before the process ends.
pub async fn stop() {
    let scheduler = OWN.read().as_ref().and_then(|l| l.inner.read().scheduler.clone());
    if let Some(scheduler) = scheduler {
        scheduler.shutdown().await;
    }
}

/// A call to the endpoint's own pages, for the admin routes: (status, answer).
pub async fn call(method: reqwest::Method, path: &str, body: Option<&Value>) -> (u16, Value) {
    let Some(link) = super::link() else { return (200, json!({ "enabled": STARTED.load(Ordering::SeqCst), "running": false })) };
    let mut request = super::client().request(method, format!("{}{path}", link.base)).bearer_auth(&link.key).timeout(Duration::from_millis(link.request_timeout_ms));
    if let Some(body) = body {
        request = request.json(body);
    }
    match request.send().await {
        Ok(answer) => {
            let status = answer.status().as_u16();
            (status, answer.json().await.unwrap_or(Value::Null))
        }
        Err(e) => (502, json!({ "error": { "message": format!("The local models didn't answer: {}", e.without_url()) } })),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(id: &str) -> Found {
        let info = GgufInfo { architecture: "llama".into(), context_length: 8192, chat_template: true, ..GgufInfo::default() };
        Found { id: id.into(), path: "/m/x.gguf".into(), files: Vec::new(), projector: None, bytes: 1, modified_ms: 5_000, info, problem: None, record: None }
    }
    fn config() -> Config {
        config::read(&|n| (n == "LOCAL_MODELS").then(|| "1".to_string())).unwrap()
    }

    #[test]
    fn settings_of_single_models() {
        let settings: SettingsFile = serde_json::from_value(json!({ "models": {
            "A": { "context": 4096, "aliases": ["Fast", "local/b"], "args": ["--temp", "0"] },
            "local/b": { "hidden": true },
            "local/st": { "command": ["vllm", "serve"] },
            "own": { "command": ["serve"], "memory_gb": 2.0, "context": 1000 },
            "nobody": { "context": 1 }
        }}))
        .unwrap();
        let broken = Found { problem: Some("half of it is missing".into()), ..found("local/c") };
        let tensors = Found { problem: Some("safetensors".into()), ..found("local/st") };
        let (c, problems) = catalog(vec![found("local/a"), found("local/b"), broken, tensors], &settings, &config());
        let listed: Vec<(&str, u64)> = c.listed.iter().map(|l| (l.id.as_str(), l.context)).collect();
        assert_eq!(listed, [("local/a", 4096), ("fast", 4096), ("local/st", 8192), ("local/own", 1000)]);
        assert_eq!(c.models[0].args, ["--temp", "0"]);
        assert_eq!(c.names["fast"], "local/a");
        assert_eq!(c.unavailable, [("local/c".to_string(), "half of it is missing".to_string())]);
        assert_eq!(c.listed[0].capabilities, ["text", "tool_calling"]);
        assert_eq!(c.listed[0].created, 5);
        assert_eq!(problems.len(), 2, "{problems:?}");
    }

    #[test]
    fn one_owner() {
        let dir = tempfile::tempdir().unwrap();
        let first = lock(dir.path()).unwrap();
        assert!(first.is_some());
        #[cfg(unix)]
        assert!(lock(dir.path()).unwrap().is_none());
        drop(first);
        assert!(lock(dir.path()).unwrap().is_some());
    }
}
