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
use super::media::{self, Form};
use super::programs;
use super::pull::{self, Wish};
use super::pulls::{self, Pulls};
use super::scheduler::{Fail, Lease, Model, Options, Scheduler};
use super::store::{self, Kind};
use super::videos::Videos;
use super::{pictures, speech, Link, Listed};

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
    pulls: Pulls,
    videos: Arc<Videos>,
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
    if found.kind() != Kind::Text {
        let family = found.record.as_ref().and_then(|r| r.family.as_deref()).and_then(super::catalog::family);
        return found.kind().capabilities(family.is_some_and(|f| f.edits.is_some()));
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

/// What a model does. For one with a command of its own its capabilities say it.
fn kind(found: &Found, settings: &ModelSettings) -> Kind {
    let has = |c: &str| settings.capabilities.iter().any(|x| x == c);
    if settings.command.is_empty() {
        found.kind()
    } else if has("image_output") {
        Kind::Image
    } else if has("video_output") {
        Kind::Video
    } else if has("audio_output") {
        Kind::Speech
    } else if has("audio_input") && !has("text") {
        Kind::Transcription
    } else {
        Kind::Text
    }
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
        // The general arguments are llama-server's.
        let general = if f.kind() == Kind::Text { config.args.as_slice() } else { &[] };
        let args = general.iter().chain(&s.args).cloned().collect();
        let kind = kind(&f, &s);
        let mut listed = Listed {
            id: f.id.clone(),
            created: f.modified_ms / 1000,
            capabilities: capabilities(&f, &s),
            context: match (kind, f.info.context_length) {
                (Kind::Text, 0) => context,
                (Kind::Text, most) => context.min(most),
                _ => 0,
            },
            kind,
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

/// What a path is for.
fn kind_of_path(path: &str) -> Kind {
    match path {
        "/v1/images/generations" | "/v1/images/edits" => Kind::Image,
        "/v1/audio/speech" => Kind::Speech,
        "/v1/audio/transcriptions" => Kind::Transcription,
        "/v1/videos" => Kind::Video,
        _ => Kind::Text,
    }
}

fn wrong_path(id: &str, kind: Kind) -> Fail {
    let (does, path) = match kind {
        Kind::Text => ("is a text model", "/v1/chat/completions"),
        Kind::Image => ("makes pictures", "/v1/images/generations or /v1/images/edits"),
        Kind::Video => ("makes videos", "/v1/videos"),
        Kind::Speech => ("turns text into speech", "/v1/audio/speech"),
        Kind::Transcription => ("turns speech into text", "/v1/audio/transcriptions"),
    };
    media::bad(format!("{id} {does}. Use it with {path}."))
}

async fn serve(State(local): State<Arc<Local>>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let Ok(body) = axum::body::to_bytes(body, LARGEST_BODY).await else { return bad(413, "The request is too large.") };
    let is_form = parts.headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).is_some_and(|v| v.to_ascii_lowercase().starts_with("multipart/form-data"));
    let path = parts.uri.path().to_string();
    let wanted = kind_of_path(&path);
    // Requests for media are read here; a conversation goes on as it is.
    let (form, name, mut json) = if is_form || wanted != Kind::Text {
        let form = match Form::read(&parts.headers, &body) {
            Ok(form) => form,
            Err(fail) => return fail.into_response(),
        };
        let name = form.text("model").map(str::to_string);
        (Some(form), name, None)
    } else {
        let Ok(json) = serde_json::from_slice::<Value>(&body) else { return bad(400, "The request is not valid JSON.") };
        let name = json.get("model").and_then(Value::as_str).map(str::to_string);
        (None, name, Some(json))
    };
    let Some(name) = name else { return bad(400, "The request names no model.") };
    let (scheduler, model) = match local.find(&name) {
        Ok(found) => found,
        Err(fail) => return fail.into_response(),
    };
    let kind = kind(&model.found, &model.settings);
    if kind != wanted {
        return wrong_path(&name, kind).into_response();
    }
    if let (Some(form), false) = (&form, model.custom()) {
        let go = media(&local, scheduler, model, &name, form, path == "/v1/images/edits");
        return go.await.unwrap_or_else(IntoResponse::into_response);
    }
    if wanted == Kind::Video {
        return bad(400, "Videos need a model that was pulled. One with a command of its own can't make them here.");
    }
    let lease = match scheduler.acquire(&model.id).await {
        Ok(lease) => lease,
        Err(fail) => return fail.into_response(),
    };
    let mut content_type = header::HeaderValue::from_static("application/json");
    let body = match (&model.settings.upstream_model, &mut json) {
        (Some(name), Some(json)) => {
            json["model"] = json!(name);
            serde_json::to_vec(&json).unwrap_or_default().into()
        }
        (_, sent) => {
            if let (None, Some(own)) = (sent, parts.headers.get(header::CONTENT_TYPE)) {
                content_type = own.clone();
            }
            body
        }
    };
    drop(json);
    let path = parts.uri.path_and_query().map_or("/", |p| p.as_str());
    let sent = local.http.request(parts.method, format!("{}{path}", lease.url)).header(header::CONTENT_TYPE, content_type).bearer_auth(&lease.key).body(body).send().await;
    let answer = match sent {
        Ok(answer) => answer,
        Err(e) => return media::lost(&lease, &model.id, e).await.into_response(),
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

/// Pictures, videos and speech. Mistakes in a request are told before a model moves.
async fn media(local: &Arc<Local>, scheduler: Arc<Scheduler>, model: Model, name: &str, form: &Form, edit: bool) -> Result<Response, Fail> {
    let audio = |a: speech::Answer| ([(header::CONTENT_TYPE, a.content_type)], a.body).into_response();
    match model.found.kind() {
        Kind::Image => {
            let wish = pictures::read_pictures(&model, form, edit)?;
            let lease = scheduler.acquire(&model.id).await?;
            Ok(Json(pictures::make(&local.http, &model, lease, &wish).await?).into_response())
        }
        Kind::Video => {
            let wish = pictures::read_video(&model, form)?;
            Ok(Json(local.videos.start(local.http.clone(), scheduler, model, name, wish)?).into_response())
        }
        Kind::Speech => {
            speech::check_speak(&model, form)?;
            let lease = scheduler.acquire(&model.id).await?;
            speech::speak(&local.http, &model, &lease, form).await.map(audio)
        }
        Kind::Transcription => {
            speech::check_listen(form)?;
            let lease = scheduler.acquire(&model.id).await?;
            speech::listen(&local.http, &model, &lease, form).await.map(audio)
        }
        Kind::Text => Err(wrong_path(name, Kind::Text)),
    }
}

async fn video(State(local): State<Arc<Local>>, axum::extract::Path(id): axum::extract::Path<String>, method: axum::http::Method) -> Response {
    let answer = if method == axum::http::Method::DELETE { local.videos.delete(&id) } else { local.videos.show(&id) };
    answer.map_or_else(IntoResponse::into_response, |v| Json(v).into_response())
}

async fn video_list(State(local): State<Arc<Local>>) -> Json<Value> {
    Json(json!({ "object": "list", "data": local.videos.all() }))
}

async fn video_content(State(local): State<Arc<Local>>, axum::extract::Path(id): axum::extract::Path<String>) -> Response {
    match local.videos.content(&id) {
        Ok((path, kind)) => match tokio::fs::read(path).await {
            Ok(bytes) => ([(header::CONTENT_TYPE, kind)], bytes).into_response(),
            Err(e) => bad(500, &format!("The video can't be read: {e}.")),
        },
        Err(fail) => fail.into_response(),
    }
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

// ---------------------------------------------------------------------------
// Getting models
// ---------------------------------------------------------------------------

fn no(status: u16, message: impl Into<String>) -> Fail {
    Fail { status, code: "pull_failed", message: message.into() }
}

async fn search(axum::extract::Query(q): axum::extract::Query<HashMap<String, String>>) -> Response {
    let go = async {
        let kind = match q.get("kind").filter(|k| !k.is_empty()) {
            Some(k) => Some(Kind::parse(k).ok_or_else(|| no(400, "kind is text, image, video, speech or transcription."))?),
            None => None,
        };
        let hub = pulls::hub().map_err(|e| no(500, e))?;
        pull::search(&hub, q.get("q").map_or("", String::as_str), kind).await.map_err(|e| no(502, e))
    };
    go.await.map_or_else(IntoResponse::into_response, |hits| Json(json!({ "models": hits })).into_response())
}

/// `{"model": "...", "name": "...", "plan": true}`: with `plan` it only says what it
/// would download.
async fn start_pull(State(local): State<Arc<Local>>, Json(body): Json<Value>) -> Response {
    let go = async {
        let text = |k: &str| body.get(k).and_then(Value::as_str).map(str::to_string);
        let wish = Wish { what: named(&body)?.to_string(), name: text("name") };
        let machine = local.inner.read().engine.as_ref().map(|e| e.machine().clone());
        let machine = machine.ok_or_else(|| no(503, "Local models can't run on this machine yet, so there is nothing to pull them for. GET /api/admin/local-models says why."))?;
        let hub = pulls::hub().map_err(|e| no(500, e))?;
        let plan = pulls::plan(&hub, &local.config, &machine, &wish).await.map_err(|e| no(422, e))?;
        let shown = pulls::shown(&plan, &local.config, &machine);
        if body.get("plan") == Some(&json!(true)) {
            return Ok::<_, Fail>(json!({ "plan": shown }));
        }
        let this = local.clone();
        let pull = local.pulls.start(hub, plan, local.config.clone(), machine, async move { this.look().await });
        let mut out = pull.show();
        out["plan"] = shown;
        Ok(out)
    };
    go.await.map_or_else(IntoResponse::into_response, |v| Json(v).into_response())
}

async fn show_pulls(State(local): State<Arc<Local>>) -> Json<Value> {
    Json(json!({ "pulls": local.pulls.show() }))
}

async fn stop_pull(State(local): State<Arc<Local>>, Json(body): Json<Value>) -> Response {
    let number = body.get("pull").and_then(Value::as_u64).unwrap_or(0);
    if local.pulls.stop(number) {
        Json(json!({ "pull": number, "state": "stopped" })).into_response()
    } else {
        no(404, "No such download is under way.").into_response()
    }
}

/// Removes a model that was pulled, with its files.
async fn remove(State(local): State<Arc<Local>>, Json(body): Json<Value>) -> Response {
    let go = async {
        let name = named(&body)?;
        let id = local.inner.read().catalog.names.get(&name.to_lowercase()).cloned().unwrap_or_else(|| name.to_lowercase());
        let bare = id.strip_prefix(&local.config.prefix).unwrap_or(&id).to_string();
        let folder = local.config.downloads.clone();
        if !store::records(&folder).iter().any(|r| r.id == bare) {
            return Err(no(404, format!("{name} was not pulled by AnyGPT, so it doesn't remove it.")));
        }
        let scheduler = local.inner.read().scheduler.clone();
        if let Some(scheduler) = scheduler {
            // Running requests are answered first.
            let begin = std::time::Instant::now();
            while !scheduler.is_off(&id) {
                if begin.elapsed() > Duration::from_secs(45) {
                    return Err(no(409, format!("{id} is in use. Try again when its requests are answered.")));
                }
                let _ = scheduler.unload(&id);
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
        let freed = tokio::task::spawn_blocking(move || store::remove(&folder, &bare)).await.map_err(|e| no(500, e.to_string()))?.map_err(|e| no(500, e))?;
        local.look().await;
        Ok::<_, Fail>(json!({ "model": id, "freedBytes": freed }))
    };
    go.await.map_or_else(IntoResponse::into_response, |v| Json(v).into_response())
}

fn router(local: Arc<Local>) -> Router {
    Router::new()
        .route("/v1/videos", get(video_list).post(serve))
        .route("/v1/videos/{id}", get(video).delete(video))
        .route("/v1/videos/{id}/content", get(video_content))
        .route("/search", get(search))
        .route("/pull", post(start_pull))
        .route("/pulls", get(show_pulls))
        .route("/pulls/cancel", post(stop_pull))
        .route("/remove", post(remove))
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
            "downloads": self.config.downloads.display().to_string(),
            "pulls": self.pulls.show(),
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
            let mut found = discover::scan(&places, &config.downloads, &config.prefix, &mut headers.lock());
            for f in found.iter_mut().filter(|f| f.problem.is_none() && f.kind() != Kind::Text) {
                if programs::find(&config, f.kind().runner()).is_none() {
                    f.problem = Some(programs::missing(&config, f.kind().runner()));
                }
            }
            found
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
        pulls: Pulls::default(),
        videos: Arc::new(Videos::new(&config.state_dir)),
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
