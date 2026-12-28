//! Port of `apps/api/server.ts` (startup, routing, health, draining, shutdown).
//!
//! Startup order (as in the TS): load `.env` / `.env.test`; create `models.json` /
//! `keys.json` when missing; wait for Redis (unless `REDIS_STARTUP_WAIT=0` /
//! `SKIP_REDIS_STARTUP_WAIT=1`, then in the background) and run the Redis migration,
//! the key/provider/tier syncs and the backfill; register the health routes and the
//! instance-id / draining middleware; ensure an initial admin key (never printed);
//! initialize the provider handler; refresh the provider counts in models.json; check
//! the provider configuration; start the admin key sync scheduler; mount the routers;
//! attach the WebSockets; install the error and 404 handlers; listen (with port retry);
//! start the fleet coordinator and mark the instance ready.
//!
//! On SIGINT/SIGTERM the instance drains: it reports `draining` to the fleet, answers
//! everything but the health routes with 503 + `Retry-After`, waits up to
//! `SHUTDOWN_GRACE_MS` for in-flight requests, stops listening, removes its fleet
//! registration and exits 0.
//!
//! Fixes:
//! - Shutdown now flushes what the TS lost on `process.exit`: debounced keys/providers
//!   file writes, buffered provider stats, coalesced usage updates and queued error
//!   log entries.
//! - `PORT_RETRY_COUNT=0` disabled nothing outside production: `parseInt(..) || default`
//!   turned 0 back into the default (10). 0 is honored now.
//! - An invalid `models.json` was overwritten with the default without a copy; it is
//!   now backed up first (`<file>.invalid-<timestamp>.bak`), like keys.json.
//! - The keys file is recognized by its configured path (`API_KEYS_FILE`), not by the
//!   basename `keys.json`: a keys file with another name was treated like models.json
//!   and overwritten with `{}` when it failed to parse.
//! - A failure to register the WebSocket endpoints can't happen at runtime any more
//!   (registration is infallible), so the TS warning path is gone.
//! - `Type=notify` units get real `READY=1` / `STOPPING=1` / watchdog pings
//!   (`server::sd_notify`); the TS never notified systemd.
//! - The process cluster primary creates the JSON files before spawning workers, so
//!   workers no longer race each other creating them (see `launcher`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::{json, Map, Value};
use tokio::sync::watch;

use crate::modules::admin_key_sync::start_admin_key_sync_scheduler;
use crate::modules::data_manager::{data_manager, DataType};
use crate::modules::db;
use crate::modules::error_logger::{flush_error_logs, log_anyhow_error, log_error};
use crate::modules::fleet_coordinator::{
    get_local_instance_id, is_fleet_draining, set_fleet_lifecycle_state, start_fleet_coordinator, stop_fleet_coordinator,
    FleetLifecycleState,
};
use crate::modules::middleware_factory::{extract_bearer_token, normalize_api_key};
use crate::modules::model_updater::refresh_provider_counts_in_models_file;
use crate::modules::request_queue::get_local_request_queue_snapshots;
use crate::modules::tier_manager::sync_tiers_between_redis_and_filesystem;
use crate::modules::user_data::{flush_coalesced_token_usage, generate_user_api_key, validate_api_key_and_usage};
use crate::providers::handler::{get_provider_stats_queue_snapshots, initialize_handler_data, message_handler};
use crate::routes;
use crate::server::http_serve::{self, ServeOptions, ServeStats};
use crate::support::compat::{self, Request, Response, Server, ServerOptions};
use crate::support::env;
use crate::support::js::now_iso;
use crate::ws::{realtime::attach_realtime_web_socket, ws_server::attach_web_socket};

// ---------------------------------------------------------------------------
// Process-level state (module `let`s of server.ts)
// ---------------------------------------------------------------------------

static PROCESS_START: Lazy<Instant> = Lazy::new(Instant::now);
static SERVER_READY_FOR_TRAFFIC: AtomicBool = AtomicBool::new(false);
static SHUTDOWN_IN_PROGRESS: AtomicBool = AtomicBool::new(false);
static CURRENT_BOUND_PORT: Mutex<Option<u16>> = Mutex::new(None);
static SERVE_STATS: Lazy<Arc<ServeStats>> = Lazy::new(|| Arc::new(ServeStats::default()));
static SHUTDOWN_TX: Lazy<watch::Sender<bool>> = Lazy::new(|| watch::channel(false).0);

type ExitHook = Box<dyn FnOnce() + Send>;
static EXIT_HOOKS: Mutex<Vec<ExitHook>> = Mutex::new(Vec::new());

/// Run `hook` right before the server process exits (e.g. release the launch lock).
pub fn on_exit(hook: ExitHook) {
    EXIT_HOOKS.lock().push(hook);
}

/// Run (once) every registered exit hook.
pub fn run_exit_hooks() {
    let hooks: Vec<ExitHook> = std::mem::take(&mut *EXIT_HOOKS.lock());
    for h in hooks {
        h();
    }
}

/// Mark the process start (for `uptimeSeconds`); call first thing in `main`.
pub fn mark_process_start() {
    Lazy::force(&PROCESS_START);
}

/// `MAX_BODY_LENGTH`: `MAX_BODY_LENGTH` env when >= 1024, else 50 MiB.
pub fn max_body_length() -> usize {
    let raw = env::number("MAX_BODY_LENGTH", f64::NAN);
    if raw.is_finite() && raw >= 1024.0 {
        raw.floor().min(usize::MAX as f64) as usize
    } else {
        50 * 1024 * 1024
    }
}

/// `SHUTDOWN_GRACE_MS` (default 15000, values below 1000 fall back to the default).
pub fn shutdown_grace_ms() -> u64 {
    let raw = env::number("SHUTDOWN_GRACE_MS", 15_000.0);
    if !raw.is_finite() || raw < 1000.0 {
        15_000
    } else {
        raw.floor() as u64
    }
}

/// `BUN_IDLE_TIMEOUT_SECONDS` (default 120; 0 disables the idle timeout).
pub fn idle_timeout_secs() -> u64 {
    let raw = env::number("BUN_IDLE_TIMEOUT_SECONDS", f64::NAN);
    if raw.is_finite() {
        raw.floor().max(0.0) as u64
    } else {
        120
    }
}

// ---------------------------------------------------------------------------
// .env loading
// ---------------------------------------------------------------------------

/// The `.env` candidates, in order: next to the binary, its parent dir, the cwd.
/// (`server.ts`: next to the module, its parent, the cwd.) The file is `.env.test`
/// when `NODE_ENV=test`.
pub fn env_file_candidates() -> Vec<PathBuf> {
    let env_file = if std::env::var("NODE_ENV").ok().as_deref() == Some("test") { ".env.test" } else { ".env" };
    let runtime_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_else(|| PathBuf::from("."));
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    vec![runtime_dir.join(env_file), runtime_dir.join("..").join(env_file), cwd.join(env_file)]
}

/// `dotenv.config({ path: resolvedEnvPath })`: the first existing candidate (or the
/// first candidate). Variables already set in the environment win. Returns the path.
pub fn load_env_file() -> PathBuf {
    let candidates = env_file_candidates();
    let resolved = candidates.iter().find(|c| c.exists()).cloned().unwrap_or_else(|| candidates[0].clone());
    if resolved.exists() {
        if let Err(err) = dotenvy::from_path(&resolved) {
            eprintln!("[dotenv] Failed to load {}: {err}", resolved.display());
        }
    }
    resolved
}

// ---------------------------------------------------------------------------
// JSON file initialization
// ---------------------------------------------------------------------------

fn resolve_env_path(var: &str, default: &str) -> PathBuf {
    let raw = std::env::var(var).ok().filter(|s| !s.is_empty()).unwrap_or_else(|| default.to_string());
    let p = PathBuf::from(raw);
    if p.is_absolute() {
        p
    } else {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/")).join(p)
    }
}

/// `modelsJsonPath`
pub fn models_json_path() -> PathBuf {
    resolve_env_path("API_MODELS_FILE", "models.json")
}

/// `keysJsonPath`
pub fn keys_json_path() -> PathBuf {
    resolve_env_path("API_KEYS_FILE", "keys.json")
}

fn backup_timestamp() -> String {
    now_iso().replace([':', '.'], "-")
}

async fn backup_invalid_json(file_path: &Path, label: &str) -> Option<PathBuf> {
    if !file_path.exists() {
        return None;
    }
    let backup = PathBuf::from(format!("{}.invalid-{}.bak", file_path.display(), backup_timestamp()));
    match tokio::fs::copy(file_path, &backup).await {
        Ok(_) => {
            tracing::warn!("[Startup] Backed up invalid {label} to {}.", backup.display());
            Some(backup)
        }
        Err(err) => {
            tracing::error!("[Startup] Failed to back up invalid {label} ({}): {err}", file_path.display());
            None
        }
    }
}

/// `initializeJsonFile(filePath, defaultContent)`: create the file with the default
/// when it's missing; an unparseable keys file is backed up and left alone; any other
/// unparseable file is backed up and re-initialized.
pub async fn initialize_json_file(file_path: &Path, default_content: &Value, is_keys_file: bool) {
    let error: String = match tokio::fs::read_to_string(file_path).await {
        Ok(text) => match serde_json::from_str::<Value>(&text) {
            Ok(_) => return,
            Err(e) => e.to_string(),
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => e.to_string(),
    };
    let missing = error.is_empty();
    if !missing && is_keys_file {
        backup_invalid_json(file_path, "keys.json").await;
        tracing::error!("[Startup] Invalid JSON in {}. Skipping overwrite to avoid data loss. {error}", file_path.display());
        return;
    }
    if !missing {
        backup_invalid_json(file_path, &file_path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()).await;
        tracing::error!("Invalid JSON format in {}. Re-initializing... Error: {error}", file_path.display());
    }
    let result = async {
        if let Some(parent) = file_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let text = serde_json::to_string_pretty(default_content).unwrap_or_else(|_| "{}".into());
        tokio::fs::write(file_path, text).await
    }
    .await;
    match result {
        Ok(()) => tracing::info!("Created {} with default content.", file_path.display()),
        Err(err) => tracing::error!("Failed to create {}: {err}", file_path.display()),
    }
}

/// `initializeJsonFiles()`
pub async fn initialize_json_files() {
    initialize_json_file(&models_json_path(), &json!({ "object": "list", "data": [] }), false).await;
    initialize_json_file(&keys_json_path(), &json!({}), true).await;
}

// ---------------------------------------------------------------------------
// Startup checks
// ---------------------------------------------------------------------------

fn has_admin_key(keys: &Value) -> bool {
    keys.as_object().is_some_and(|m| m.values().any(|u| u.get("role").and_then(Value::as_str) == Some("admin")))
}

/// `ensureInitialAdminKey()`: generate an admin key when none exists. The key itself
/// is stored, never printed.
pub async fn ensure_initial_admin_key() {
    tracing::info!("Checking for initial admin API key...");
    let keys = data_manager().load(DataType::Keys).await;
    if has_admin_key(&keys) {
        tracing::info!("Admin API key already configured.\n");
        return;
    }
    let default_admin_user_id = "initial_admin_user";
    let admin_tier = "enterprise";
    tracing::warn!("\n\n[ACTION REQUIRED] No admin API key found. Generating an initial admin key...\n");
    if keys.get(default_admin_user_id).is_some() {
        tracing::warn!(
            "User '{default_admin_user_id}' already exists but without admin role. Please review keys.json or use admin tools to assign role."
        );
        tracing::info!("To create a new admin user with a new key, ensure user ID is unique or manage via API once an admin is set up.\n");
        return;
    }
    match generate_user_api_key(default_admin_user_id, Some("admin"), Some(admin_tier)).await {
        Ok(_key) => {
            let bar = "!".repeat(86);
            tracing::info!("{bar}");
            tracing::info!("!!! INITIAL ADMIN API KEY GENERATED - SAVE THIS SECURELY AND STORE IT SAFELY !!!");
            tracing::info!("{bar}");
            tracing::info!("  User ID: {default_admin_user_id}");
            tracing::info!("  API Key: <generated and stored securely; do NOT log or share this value>");
            tracing::info!("  Role: admin");
            tracing::info!("  Tier: {admin_tier}");
            tracing::info!("  Use this key with 'Authorization: Bearer <API_KEY>' header to access admin endpoints");
            tracing::info!("  (e.g., POST /api/admin/providers) to configure the API.");
            tracing::info!("{bar}\n\n");
        }
        Err(err) => {
            log_error(
                &json!({ "message": "Error ensuring initial admin key", "errorMessage": err.to_string(), "errorStack": format!("{err:?}") }),
                None,
            );
            tracing::warn!("Could not verify or generate initial admin key. Manual check of keys.json might be needed.");
        }
    }
}

fn guide_user_for_provider_setup() {
    for line in [
        "--------------------------------------------------------------------------------------",
        "To use this API, you need to configure your AI model providers:",
        "1. Ensure providers.json contains entries for each provider you want to use.",
        "2. Each provider entry MUST include its API key in the 'apiKey' field.",
        "3. You can add or update providers using the admin endpoint: POST /api/admin/providers",
        "   (Ensure you have an admin API key configured in keys.json - see above if one was just generated).",
        "4. When adding a provider, its 'providerId' helps the system choose the correct handler:",
        "   - For OpenAI compatible: Use an ID like 'openai-yourdescriptivename'.",
        "   - For Gemini/Google: Use an ID like 'gemini-pro-api' or 'google-main'.",
        "   - For Anthropic: Use an ID like 'anthropic-claude-3'.",
        "   - Other IDs will default to an OpenAI-compatible handler if not specifically matched.",
        "--------------------------------------------------------------------------------------\n",
    ] {
        tracing::info!("{line}");
    }
}

/// `checkProviderConfiguration()`
pub async fn check_provider_configuration() {
    let providers = data_manager().load(DataType::Providers).await;
    let list = providers.as_array().map(Vec::as_slice).unwrap_or(&[]);
    if list.is_empty() {
        tracing::warn!("\n[CONFIG ACTION REQUIRED] No providers found in providers.json.");
        guide_user_for_provider_setup();
        return;
    }
    let configured = list.iter().any(|p| p.get("apiKey").and_then(Value::as_str).is_some_and(|k| !k.trim().is_empty()));
    if !configured {
        tracing::warn!("\n[CONFIG ACTION REQUIRED] No providers in providers.json appear to have an API key configured.");
        guide_user_for_provider_setup();
    }
}

/// `isRouterEnabled(name, default)`: `ENABLE_<NAME>_ROUTES` = false/0 or true/1.
pub fn is_router_enabled(router_name: &str, default_value: bool) -> bool {
    match std::env::var(format!("ENABLE_{}_ROUTES", router_name.to_uppercase())).ok().as_deref() {
        Some("false") | Some("0") => false,
        Some("true") | Some("1") => true,
        _ => default_value,
    }
}

// ---------------------------------------------------------------------------
// Middleware
// ---------------------------------------------------------------------------

/// `generalAuthMiddleware`: resolve the caller's key (Bearer / `x-api-key` /
/// `api-key`) and attach the user context when valid. Never rejects.
pub fn general_auth_middleware() -> compat::Handler {
    compat::handler(|req: Request, _res: Response| async move {
        let api_key = if let Some(bearer) = extract_bearer_token(req.header("authorization")) {
            bearer
        } else if let Some(k) = req.header("x-api-key") {
            k.trim().to_string()
        } else if let Some(k) = req.header("api-key") {
            k.trim().to_string()
        } else {
            String::new()
        };
        let Some(api_key) = normalize_api_key(Some(&api_key)) else { return Ok(()) };
        match validate_api_key_and_usage(&api_key).await {
            Ok(v) => match (v.valid, v.user_data, v.tier_limits) {
                (true, Some(user), Some(limits)) => req.update_auth(|a| {
                    a.api_key = Some(api_key.clone());
                    a.user_id = user.user_id();
                    a.user_role = user.role();
                    a.user_token_usage = user.token_usage();
                    a.user_tier = user.tier();
                    a.tier_limits = Some(Value::Object(limits));
                }),
                _ => tracing::warn!("GeneralAuth: Invalid or unrecognized API key provided. URI: {}", req.path),
            },
            Err(err) => log_error(
                &json!({
                    "message": "Error during general API key validation",
                    "errorMessage": err.to_string(),
                    "errorStack": format!("{err:?}"),
                    "apiKeyProvided": true,
                }),
                Some(&req),
            ),
        }
        Ok(())
    })
}

/// `isHealthRoute(pathname)`
pub fn is_health_route(pathname: &str) -> bool {
    matches!(pathname, "/healthz" | "/readyz" | "/livez" | "/api/healthz" | "/api/readyz" | "/api/livez")
}

fn is_draining() -> bool {
    SHUTDOWN_IN_PROGRESS.load(Ordering::SeqCst) || is_fleet_draining()
}

/// `buildServerStatusPayload()`
pub fn build_server_status_payload() -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("instanceId".into(), json!(get_local_instance_id()));
    m.insert("port".into(), json!(*CURRENT_BOUND_PORT.lock()));
    m.insert("ready".into(), json!(SERVER_READY_FOR_TRAFFIC.load(Ordering::SeqCst) && !SHUTDOWN_IN_PROGRESS.load(Ordering::SeqCst)));
    m.insert("draining".into(), json!(is_draining()));
    m.insert("activeRequests".into(), json!(SERVE_STATS.active()));
    m.insert("uptimeSeconds".into(), json!(PROCESS_START.elapsed().as_secs()));
    m.insert("timestamp".into(), json!(now_iso()));
    m
}

/// `getFleetQueueSnapshots()`
fn get_fleet_queue_snapshots() -> Vec<Value> {
    let mut out = get_local_request_queue_snapshots();
    out.extend(routes::openai::get_open_ai_admission_queue_snapshots());
    for (i, s) in get_provider_stats_queue_snapshots().into_iter().enumerate() {
        let mut m = Map::new();
        m.insert("lane".into(), json!(format!("provider-stats-{}", i + 1)));
        if let Ok(Value::Object(snap)) = serde_json::to_value(&s) {
            m.extend(snap);
        }
        out.push(Value::Object(m));
    }
    out
}

fn health_handler(readiness: bool) -> compat::Handler {
    compat::handler(move |_req: Request, res: Response| async move {
        let status = build_server_status_payload();
        let ok = if readiness { status.get("ready") == Some(&Value::Bool(true)) } else { true };
        let mut body = Map::new();
        body.insert("ok".into(), json!(ok));
        body.extend(status);
        res.status(if ok { 200 } else { 503 }).json(Value::Object(body));
        Ok(())
    })
}

/// The instance-id / draining middleware (`app.use(...)` in server.ts).
fn instance_middleware() -> compat::Handler {
    compat::handler(|req: Request, res: Response| async move {
        res.set_header("X-AnyGPT-Instance-Id", &get_local_instance_id());
        if is_draining() && !is_health_route(&req.path) {
            res.set_header("Retry-After", &shutdown_grace_ms().div_ceil(1000).max(1).to_string());
            if !res.completed() {
                let mut body = Map::new();
                body.insert("error".into(), json!("Service Unavailable"));
                body.insert("message".into(), json!("This API instance is draining for restart. Retry shortly."));
                body.extend(build_server_status_payload());
                res.status(503).json(Value::Object(body));
            }
        }
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// App assembly
// ---------------------------------------------------------------------------

/// Health routes + middleware (registered before the data initialization in the TS).
fn register_core_routes(app: &mut Server) {
    for path in ["/healthz", "/livez", "/api/healthz", "/api/livez"] {
        app.get(path, vec![health_handler(false)]);
    }
    for path in ["/readyz", "/api/readyz"] {
        app.get(path, vec![health_handler(true)]);
    }
    app.use_all(instance_middleware());
}

/// Mount the routers in the TS order with the `ENABLE_*_ROUTES` flags.
fn register_routers(app: &mut Server) {
    tracing::info!("\nRegistering API routers:");
    app.mount("/", routes::openapi::openapi_router());
    app.mount("/api", routes::openapi::openapi_router());
    tracing::info!("  ✓ OpenAPI spec enabled: /openapi.json and /api/openapi.json");

    if is_router_enabled("MODELS", true) {
        app.mount("/api", routes::models::models_router());
        app.mount("/", routes::models::models_router());
        app.mount("/native/openai", routes::models::models_router());
        tracing::info!("  ✓ Models routes enabled: /api and /");
        tracing::info!("  ✓ Native models alias enabled: /native/openai/v1/models");
    } else {
        tracing::info!("  𐄂 Models routes disabled.");
    }

    if is_router_enabled("ADMIN", true) {
        app.use_at("/api/admin", vec![general_auth_middleware()]);
        app.mount("/api/admin", routes::admin::admin_router());
        app.use_at("/admin", vec![general_auth_middleware()]);
        app.mount("/admin", routes::admin::admin_router());
        tracing::info!("  ✓ Admin routes enabled: /api/admin and /admin (general auth applied)");
    } else {
        tracing::info!("  𐄂 Admin routes disabled.");
    }

    if is_router_enabled("OPENAI", true) {
        app.mount("/v1", routes::openai::openai_router());
        app.mount("/v1/v1", routes::openai::openai_router());
        tracing::info!("  ✓ OpenAI compatible routes enabled: /v1");
        tracing::info!("  ✓ OpenAI compatibility alias enabled: /v1/v1");
    } else {
        tracing::info!("  𐄂 OpenAI compatible routes disabled.");
    }

    if is_router_enabled("ANTHROPIC", true) {
        app.mount("/v3", routes::anthropic::anthropic_router());
        tracing::info!("  ✓ Anthropic compatible routes enabled: /v3");
    } else {
        tracing::info!("  𐄂 Anthropic compatible routes disabled.");
    }

    if is_router_enabled("GEMINI", true) {
        app.mount("/v2", routes::gemini::gemini_router());
        tracing::info!("  ✓ Gemini compatible routes enabled: /v2");
    } else {
        tracing::info!("  𐄂 Gemini compatible routes disabled.");
    }

    if is_router_enabled("NATIVE_PROVIDER", true) {
        app.mount("/native", routes::native_providers::native_provider_router());
        tracing::info!("  ✓ Native provider passthrough routes enabled: /native/:family/*");
    } else {
        tracing::info!("  𐄂 Native provider passthrough routes disabled.");
    }

    if is_router_enabled("GROQ", true) {
        app.mount("/v4", routes::groq::groq_router());
        tracing::info!("  ✓ Groq compatible routes enabled: /v4");
    } else {
        tracing::info!("  𐄂 Groq compatible routes disabled.");
    }

    if is_router_enabled("OLLAMA", true) {
        app.mount("/v5", routes::ollama::ollama_router());
        tracing::info!("  ✓ Ollama compatible routes enabled: /v5");
    } else {
        tracing::info!("  𐄂 Ollama compatible routes disabled.");
    }

    if is_router_enabled("OPENROUTER", true) {
        app.mount("/v6", routes::openrouter::openrouter_router());
        tracing::info!("  ✓ OpenRouter compatible routes enabled: /v6");
    } else {
        tracing::info!("  𐄂 OpenRouter compatible routes disabled.");
    }
    // The TS mounts the native router a second time, unconditionally.
    app.mount("/native", routes::native_providers::native_provider_router());
    tracing::info!("  ✓ Native passthrough router enabled: /native/:family/* and /native/auto/* (legacy alias: /native/mutual/*)");
    tracing::info!(
        "  ✓ Native family aliases now resolve via passthrough router (e.g. /native/openai/v1, /native/anthropic/v1, /native/gemini/v1beta)."
    );
    tracing::info!("");
}

fn register_websockets_and_handlers(app: &mut Server) {
    attach_web_socket(app);
    tracing::info!("  ✓ WebSocket endpoint enabled: /ws");
    attach_realtime_web_socket(app);
    tracing::info!("  ✓ Realtime API endpoint enabled: /v1/realtime");

    app.set_error_handler(Arc::new(|req: Request, res: Response, err: anyhow::Error| {
        Box::pin(async move {
            let timestamp = now_iso();
            log_anyhow_error(&err, Some(&req));
            if !res.completed() {
                res.status(500).json(json!({
                    "error": "Internal Server Error",
                    "message": "An unexpected error occurred. Please try again later.",
                    "reference": "Refer to server logs for details.",
                    "timestamp": timestamp,
                }));
            } else {
                tracing::warn!("[ErrorHandler] Response already completed, could not send 500 JSON error.");
            }
        })
    }));

    app.set_not_found_handler(Arc::new(|req: Request, res: Response| {
        Box::pin(async move {
            let timestamp = now_iso();
            let message = format!("Not Found: The requested resource '{}' was not found on this server.", req.path);
            log_error(
                &json!({ "message": message, "statusCode": 404, "requestPath": req.path, "requestMethod": req.method }),
                Some(&req),
            );
            if !res.completed() {
                res.status(404).json(json!({ "error": "Not Found", "message": message, "timestamp": timestamp }));
            }
        })
    }));
}

// ---------------------------------------------------------------------------
// Port handling
// ---------------------------------------------------------------------------

/// JS `parseInt(s, 10)`: optional sign and leading digits after whitespace.
pub fn js_parse_int(s: &str) -> Option<i64> {
    let t = s.trim_start();
    let (neg, rest) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    let n: i64 = digits.parse().unwrap_or(i64::MAX);
    Some(if neg { -n } else { n })
}

/// The configured port (`parseInt(PORT || '3000')`, invalid -> 3000 with a warning).
pub fn resolve_base_port() -> i64 {
    let raw = std::env::var("PORT").ok().filter(|s| !s.is_empty());
    match js_parse_int(raw.as_deref().unwrap_or("3000")) {
        Some(p) if p > 0 => p,
        _ => {
            let warning = format!("Invalid PORT environment variable: {}. Defaulting to 3000.", raw.as_deref().unwrap_or(""));
            tracing::warn!("{warning}");
            log_error(&json!({ "message": warning, "level": "warn" }), None);
            std::env::set_var("PORT", "3000");
            3000
        }
    }
}

/// Port retries: 0 with `BUN_REUSE_PORT=1`; else `PORT_RETRY_COUNT`, default 0 in
/// production/experimental and 10 elsewhere.
pub fn max_port_retries() -> i64 {
    if std::env::var("BUN_REUSE_PORT").ok().as_deref() == Some("1") {
        return 0;
    }
    let node_env = std::env::var("NODE_ENV").unwrap_or_default();
    let default = if node_env == "production" || node_env == "experimental" { 0 } else { 10 };
    match std::env::var("PORT_RETRY_COUNT").ok().as_deref().and_then(js_parse_int) {
        Some(n) => n.max(0),
        None => default,
    }
}

async fn bind_with_retries(base_port: i64, max_retries: i64) -> (u16, tokio::net::TcpListener) {
    let reuse = std::env::var("BUN_REUSE_PORT").ok().as_deref() == Some("1");
    let mut offset = 0;
    loop {
        let candidate = base_port + offset;
        let result = u16::try_from(candidate)
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("port {candidate} out of range")))
            .and_then(|p| http_serve::bind_listener(p, reuse).map(|l| (p, l)));
        match result {
            Ok(bound) => return bound,
            Err(err) => {
                if offset >= max_retries {
                    log_error(
                        &json!({
                            "message": "Fatal: Server failed to start listening after retries.",
                            "basePort": base_port,
                            "attempts": max_retries + 1,
                            "errorMessage": err.to_string(),
                        }),
                        None,
                    );
                    tracing::error!("Fatal: Server failed to start listening after retries. {err}");
                    exit_after_flush(1).await;
                }
                tracing::warn!("Port {candidate} unavailable. Retrying on {}...", candidate + 1);
                offset += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Shutdown
// ---------------------------------------------------------------------------

/// Flush everything buffered in memory (usage updates, provider stats, debounced
/// file writes, error logs).
pub async fn flush_buffered_state() {
    flush_coalesced_token_usage().await;
    if let Some(handler) = message_handler() {
        handler.flush_all_provider_stats().await;
    }
    data_manager().flush_pending_writes().await;
    flush_error_logs().await;
}

async fn exit_after_flush(code: i32) -> ! {
    let _ = tokio::time::timeout(Duration::from_secs(10), async {
        data_manager().flush_pending_writes().await;
        flush_error_logs().await;
    })
    .await;
    run_exit_hooks();
    std::process::exit(code)
}

/// `initiateShutdown(signal)`
pub async fn initiate_shutdown(signal: &str) {
    if SHUTDOWN_IN_PROGRESS.swap(true, Ordering::SeqCst) {
        return;
    }
    SERVER_READY_FOR_TRAFFIC.store(false, Ordering::SeqCst);
    set_fleet_lifecycle_state(FleetLifecycleState::Draining, Some(format!("signal:{signal}")));
    if !env_flag_is("BUN_WORKER_MODE", "1") {
        crate::server::sd_notify::notify(&format!("STOPPING=1\nSTATUS=draining ({signal})"));
    }
    tracing::info!("[Server] Received {signal}; draining (grace {} ms)...", shutdown_grace_ms());

    let deadline = Instant::now() + Duration::from_millis(shutdown_grace_ms());
    while SERVE_STATS.active() > 0 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    // `app.stop()`: stop accepting and close idle connections.
    let _ = SHUTDOWN_TX.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(20), crate::local_models::runtime::stop()).await;
    let _ = tokio::time::timeout(Duration::from_secs(5), flush_buffered_state()).await;
    stop_fleet_coordinator(true).await;
    if let Some(handler) = message_handler() {
        let (dropped, flush_errors) = handler.provider_stats_counters();
        if dropped > 0 || flush_errors > 0 {
            tracing::warn!("[Server] Provider stats: {dropped} updates dropped, {flush_errors} failed flushes since start.");
        }
    }
    let dropped_logs = crate::modules::error_logger::dropped_error_log_count();
    if dropped_logs > 0 {
        tracing::warn!("[Server] {dropped_logs} error log entries were dropped (queue full) since start.");
    }
    tracing::info!("[Server] Shutdown complete.");
    run_exit_hooks();
    std::process::exit(0);
}

fn register_signal_handlers() {
    static REGISTERED: AtomicBool = AtomicBool::new(false);
    if REGISTERED.swap(true, Ordering::SeqCst) {
        return;
    }
    tokio::spawn(async {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{signal, SignalKind};
            let (Ok(mut int), Ok(mut term)) = (signal(SignalKind::interrupt()), signal(SignalKind::terminate())) else {
                tracing::error!("[Server] Failed to install signal handlers.");
                return;
            };
            let name = tokio::select! {
                _ = int.recv() => "SIGINT",
                _ = term.recv() => "SIGTERM",
            };
            initiate_shutdown(name).await;
        }
        #[cfg(not(unix))]
        {
            if tokio::signal::ctrl_c().await.is_ok() {
                initiate_shutdown("SIGINT").await;
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Redis startup
// ---------------------------------------------------------------------------

async fn init_redis() -> anyhow::Result<()> {
    tracing::info!("[Server] Waiting for Redis connection to be ready...");
    if let Some(Err(err)) = db::redis_ready_promise().await {
        return Err(err);
    }
    tracing::info!("[Server] Redis connection is ready. Proceeding with server startup.");
    let dm = data_manager();
    dm.run_startup_redis_migration().await;
    dm.sync_keys_between_redis_and_filesystem().await;
    dm.sync_providers_between_redis_and_filesystem().await;
    sync_tiers_between_redis_and_filesystem().await?;
    dm.wait_for_redis_ready_and_backfill().await;
    Ok(())
}

async fn startup_redis() {
    if db::redis().is_none() {
        tracing::info!("[Server] Redis client is not configured (redisReadyPromise is null/not available). Proceeding without Redis.");
        return;
    }
    let skip = std::env::var("REDIS_STARTUP_WAIT").ok().as_deref() == Some("0")
        || std::env::var("SKIP_REDIS_STARTUP_WAIT").ok().as_deref() == Some("1");
    if skip {
        tracing::warn!("[Server] REDIS_STARTUP_WAIT=0 -> skipping Redis wait at startup.");
        tokio::spawn(async {
            if let Err(err) = init_redis().await {
                tracing::error!("[Server] Redis init failed (background): {err:#}.");
            }
        });
        return;
    }
    if let Err(err) = init_redis().await {
        tracing::error!("[Server] CRITICAL: Failed to connect to Redis during startup: {err:#}.");
        tracing::warn!("[Server] Proceeding with server startup, but Redis-dependent features might be impacted or fall back to filesystem.");
    }
}

// ---------------------------------------------------------------------------
// startServer / boot
// ---------------------------------------------------------------------------

fn env_flag_is(name: &str, value: &str) -> bool {
    std::env::var(name).ok().as_deref() == Some(value)
}

/// Requests that count as active for draining: everything but health routes, and
/// nothing once draining started (those get the 503 right away).
fn count_policy() -> http_serve::CountPolicy {
    Arc::new(|req: &http::Request<Body>| !is_draining() && !is_health_route(&compat::normalize_path(req.uri().path())))
}

/// `startServer()`
pub async fn start_server() {
    tracing::info!("Starting API server...");
    startup_redis().await;

    let mut app = Server::new(ServerOptions { max_body_length: max_body_length(), idle_timeout_secs: idle_timeout_secs() });
    register_signal_handlers();
    register_core_routes(&mut app);

    if !env_flag_is("SKIP_INITIAL_ADMIN_KEY_CHECK", "1") {
        ensure_initial_admin_key().await;
    }
    // Models on this machine's GPU, when `LOCAL_MODELS` turns them on.
    crate::local_models::runtime::start().await;
    tracing::info!("Initializing handler data...");
    if let Err(err) = initialize_handler_data().await {
        log_error(
            &json!({
                "message": "Fatal: Server startup failed during data initialization.",
                "errorMessage": err.to_string(),
                "errorStack": format!("{err:?}"),
            }),
            None,
        );
        tracing::error!("Fatal: Server startup failed during data initialization. {err:#}");
        exit_after_flush(1).await;
    }
    tracing::info!("Refreshing provider counts in models file...");
    refresh_provider_counts_in_models_file(Default::default()).await;
    tracing::info!("Data initialization and model provider counts refreshed.");
    check_provider_configuration().await;
    if !env_flag_is("SKIP_ADMIN_KEY_SYNC", "1") {
        start_admin_key_sync_scheduler();
    }

    register_routers(&mut app);
    register_websockets_and_handlers(&mut app);

    let base_port = resolve_base_port();
    let (bound_port, listener) = bind_with_retries(base_port, max_port_retries()).await;
    let compiled = Arc::new(app.compile());
    let idle = idle_timeout_secs();
    let options = ServeOptions { idle_timeout: (idle > 0).then(|| Duration::from_secs(idle)), count_policy: count_policy() };
    let stats = SERVE_STATS.clone();
    let shutdown_rx = SHUTDOWN_TX.subscribe();
    let server_task = tokio::spawn(http_serve::serve(listener, compiled, stats, options, shutdown_rx, Duration::from_secs(2)));

    *CURRENT_BOUND_PORT.lock() = Some(bound_port);
    start_fleet_coordinator(Some(Arc::new(move || {
        let env_or_null = |k: &str| std::env::var(k).ok().map(Value::String).unwrap_or(Value::Null);
        json!({
            "port": *CURRENT_BOUND_PORT.lock(),
            "activeRequests": SERVE_STATS.active(),
            "queueSnapshots": get_fleet_queue_snapshots(),
            "metadata": {
                "clusterWorker": env_flag_is("CLUSTER_WORKER", "1"),
                "clusterWorkerIndex": env_or_null("CLUSTER_WORKER_INDEX"),
                "clusterWorkerCount": env_or_null("CLUSTER_WORKER_COUNT"),
            },
        })
    })));
    SERVER_READY_FOR_TRAFFIC.store(true, Ordering::SeqCst);
    set_fleet_lifecycle_state(FleetLifecycleState::Ready, None);
    if !env_flag_is("BUN_WORKER_MODE", "1") {
        crate::server::sd_notify::ready(&format!("anygpt-api listening on port {bound_port}"));
    }

    tracing::info!("\n🚀 API Server successfully started.");
    tracing::info!("Listening on port: {bound_port}");
    tracing::info!("Access local API at: http://localhost:{bound_port}");
    tracing::info!("To enable/disable routers, use environment variables like:");
    tracing::info!("  ENABLE_OPENAI_ROUTES=true/false");
    tracing::info!("etc. Default is typically true if not set for most provider routes.");
    let keys = data_manager().load(DataType::Keys).await;
    if has_admin_key(&keys) {
        tracing::info!("\nAn admin API key is configured. Check earlier logs if a new one was just generated.");
    } else {
        tracing::warn!("\nNo admin key seems to be configured. Check startup logs carefully for an auto-generated key or errors.");
    }
    tracing::info!("Review console output above for important setup information and any generated credentials.");
    tracing::info!("\nPress CTRL+C to stop the server.");

    // Serve until shutdown; `initiate_shutdown` exits the process.
    let _ = server_task.await;
    std::future::pending::<()>().await;
}

/// `boot()` for one server process.
pub async fn boot() {
    initialize_json_files().await;
    start_server().await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_int_like_js() {
        assert_eq!(js_parse_int("3000"), Some(3000));
        assert_eq!(js_parse_int(" 3100abc"), Some(3100));
        assert_eq!(js_parse_int("-5"), Some(-5));
        assert_eq!(js_parse_int("abc"), None);
        assert_eq!(js_parse_int(""), None);
    }

    #[test]
    fn health_route_detection() {
        assert!(is_health_route("/healthz"));
        assert!(is_health_route("/api/readyz"));
        assert!(!is_health_route("/v1/models"));
    }

    #[tokio::test]
    async fn json_file_initialization() {
        let dir = tempfile::tempdir().unwrap();
        let models = dir.path().join("nested/models.json");
        initialize_json_file(&models, &json!({"object": "list", "data": []}), false).await;
        assert_eq!(std::fs::read_to_string(&models).unwrap(), "{\n  \"object\": \"list\",\n  \"data\": []\n}");

        let keys = dir.path().join("my-keys.json");
        std::fs::write(&keys, "{not json").unwrap();
        initialize_json_file(&keys, &json!({}), true).await;
        assert_eq!(std::fs::read_to_string(&keys).unwrap(), "{not json", "invalid keys file must not be overwritten");
        let backups: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with("my-keys.json.invalid-"))
            .collect();
        assert_eq!(backups.len(), 1);

        std::fs::write(&models, "garbage").unwrap();
        initialize_json_file(&models, &json!({"object": "list", "data": []}), false).await;
        assert!(std::fs::read_to_string(&models).unwrap().contains("\"list\""));
        let model_backups = std::fs::read_dir(dir.path().join("nested")).unwrap().filter_map(|e| e.ok()).filter(|e| e.file_name().to_string_lossy().contains(".invalid-")).count();
        assert_eq!(model_backups, 1);
    }

    #[test]
    fn router_flags() {
        std::env::set_var("ENABLE_TESTFLAG_ROUTES", "0");
        assert!(!is_router_enabled("testflag", true));
        std::env::set_var("ENABLE_TESTFLAG_ROUTES", "true");
        assert!(is_router_enabled("testflag", false));
        std::env::set_var("ENABLE_TESTFLAG_ROUTES", "maybe");
        assert!(is_router_enabled("testflag", true));
        std::env::remove_var("ENABLE_TESTFLAG_ROUTES");
    }
}
