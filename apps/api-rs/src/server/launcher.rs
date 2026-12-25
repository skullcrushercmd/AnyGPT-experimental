//! Port of `apps/api/server.launcher.bun.ts` + `server.bun.ts` and the `node:cluster`
//! part of `server.ts`.
//!
//! The TS ran one single-threaded JS event loop per process, so it scaled across cores
//! by running `CLUSTER_WORKERS` copies (Bun processes sharing the port through
//! `SO_REUSEPORT`, or ports `PORT + i * CLUSTER_PORT_STRIDE`). The Rust server is
//! multi-threaded, so the default ("thread" mode) is one process whose tokio runtime
//! gets `CLUSTER_WORKERS` worker threads (`auto`/`max` = all cores; unset/0/1 = the
//! tokio default, all cores). One process also keeps a single data-manager cache and
//! lock set, which the filesystem storage mode needs for exact counters.
//!
//! `CLUSTER_MODE=process` keeps the TS process model for deployments that rely on it
//! (separate restarts, memory isolation, port-per-worker): the binary becomes a
//! supervisor that holds the launch lock, spawns `CLUSTER_WORKERS` copies of itself
//! with the TS worker environment (`BUN_WORKER_MODE=1`, `BUN_WORKER_INDEX/COUNT`, and
//! also `CLUSTER_WORKER=1`, `CLUSTER_WORKER_INDEX/COUNT`; only worker 0 does the admin
//! key check / sync; shared port with `BUN_REUSE_PORT=1`, or a port stride),
//! staggers their start by `CLUSTER_RESTART_DELAY_MS * i`, respawns exited workers
//! after `BUN_WORKER_RESTART_DELAY_MS` (default 1000; `CLUSTER_RESPAWN=0` disables
//! respawning), recycles a worker whose swap grows past the limits
//! (`CLUSTER_SWAP_RECYCLE_*`), forwards SIGINT/SIGTERM and SIGKILLs stragglers after
//! `SHUTDOWN_TIMEOUT_MS`. Each worker process gets `max(1, cores / workers)` tokio
//! threads unless `ANYGPT_WORKER_THREADS` / `TOKIO_WORKER_THREADS` says otherwise.
//!
//! In both modes the launch lock (`server-launcher.<NODE_ENV>.<PORT>.lock.json` in
//! `ANYGPT_RUNTIME_DIR` / `ANYGPT_LAUNCH_LOCK_DIR` / `./.control-plane`) makes a
//! second launcher for the same port exit with status 75 (`RestartPreventExitStatus`),
//! and the launcher's startup snapshot / validation files are written as before.
//!
//! Fixes:
//! - The supervisor exits as soon as every worker is gone after a shutdown signal
//!   (the TS waited out the whole `SHUTDOWN_TIMEOUT_MS`).
//! - The process-mode primary creates models.json / keys.json before spawning
//!   workers (the TS workers raced each other creating them).
//! - Workers report `clusterWorker`/`clusterWorkerIndex`/`clusterWorkerCount` to the
//!   fleet registry (the TS launcher set only `BUN_WORKER_*`, so the fleet metadata
//!   always said `clusterWorker: false`).
//! - The launch lock is created with `O_EXCL` and released on every exit path of the
//!   supervisor, and a lock held by a dead pid is reclaimed (as in the TS).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use serde_json::json;

use crate::support::js::now_iso;

/// How the binary runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LaunchMode {
    /// One server process with this many tokio worker threads (None = tokio default).
    Threads(Option<usize>),
    /// Supervisor spawning this many worker processes.
    Processes(usize),
}

fn cpu_count() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// The launcher's `parseWorkerCount` (`CLUSTER_WORKERS` ?? `BUN_WORKERS`): auto/max ->
/// cores, a number -> max(1, floor(n)), anything else -> 1.
pub fn parse_worker_count(raw: Option<&str>) -> usize {
    let Some(raw) = raw else { return 1 };
    let normalized = raw.trim().to_lowercase();
    if normalized.is_empty() {
        return 1;
    }
    if normalized == "auto" || normalized == "max" {
        return cpu_count().max(1);
    }
    let parsed = crate::support::js::js_number_str(&normalized);
    if !parsed.is_finite() {
        return 1;
    }
    parsed.floor().max(1.0) as usize
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// `CLUSTER_WORKERS` ?? `BUN_WORKERS` as the launcher parsed it (default 1).
pub fn requested_workers() -> usize {
    parse_worker_count(env("CLUSTER_WORKERS").or_else(|| env("BUN_WORKERS")).as_deref())
}

fn explicit_threads() -> Option<usize> {
    for name in ["ANYGPT_WORKER_THREADS", "TOKIO_WORKER_THREADS"] {
        if let Some(n) = env(name).and_then(|v| v.trim().parse::<usize>().ok()).filter(|n| *n > 0) {
            return Some(n);
        }
    }
    None
}

/// Decide the launch mode from the environment.
pub fn launch_mode() -> LaunchMode {
    let is_worker = env("BUN_WORKER_MODE").as_deref() == Some("1");
    let workers = requested_workers();
    let process_mode = env("CLUSTER_MODE").map(|m| m.trim().eq_ignore_ascii_case("process")).unwrap_or(false);
    if !is_worker && process_mode && workers > 1 {
        return LaunchMode::Processes(workers);
    }
    if let Some(n) = explicit_threads() {
        return LaunchMode::Threads(Some(n));
    }
    if !is_worker && workers > 1 {
        return LaunchMode::Threads(Some(workers));
    }
    LaunchMode::Threads(None)
}

fn parse_bool_env(raw: Option<String>, fallback: bool) -> bool {
    match raw.map(|r| r.trim().to_lowercase()).as_deref() {
        Some("1" | "true" | "yes" | "on") => true,
        Some("0" | "false" | "no" | "off") => false,
        _ => fallback,
    }
}

/// `parseNonNegativeInteger(raw, fallback, min)`
fn parse_non_negative(raw: Option<String>, fallback: f64, min: f64) -> u64 {
    let parsed = raw.map(|r| crate::support::js::js_number_str(&r)).unwrap_or(fallback);
    let safe = if parsed.is_finite() { parsed } else { fallback };
    safe.floor().max(min) as u64
}

fn env_ms(name: &str, fallback: f64, min: f64) -> u64 {
    let parsed = env(name).map(|r| crate::support::js::js_number_str(&r)).unwrap_or(fallback);
    let safe = if parsed.is_finite() { parsed } else { fallback };
    safe.max(min) as u64
}

fn base_port() -> u16 {
    let n = env("PORT").map(|p| crate::support::js::js_number_str(&p)).unwrap_or(3000.0);
    if n.is_finite() && n >= 1.0 && n <= 65535.0 {
        n as u16
    } else {
        3000
    }
}

fn node_env_or_dev() -> String {
    env("NODE_ENV").map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).unwrap_or_else(|| "development".into())
}

// ---------------------------------------------------------------------------
// Launch lock
// ---------------------------------------------------------------------------

fn launch_lock_dir() -> PathBuf {
    let configured = env("ANYGPT_RUNTIME_DIR").or_else(|| env("ANYGPT_LAUNCH_LOCK_DIR")).map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    match configured {
        Some(d) => PathBuf::from(d),
        None => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")).join(".control-plane"),
    }
}

/// Path of the launch lock file for this environment and port.
pub fn launch_lock_file() -> PathBuf {
    launch_lock_dir().join(format!("server-launcher.{}.{}.lock.json", node_env_or_dev(), base_port()))
}

fn is_pid_alive(pid: i64) -> bool {
    if pid <= 0 || pid > i32::MAX as i64 {
        return false;
    }
    // SAFETY: kill with signal 0 only checks for existence/permission.
    let r = unsafe { libc::kill(pid as libc::pid_t, 0) };
    r == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

fn read_lock_pid(path: &Path) -> Option<i64> {
    let text = std::fs::read_to_string(path).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let pid = crate::support::js::js_number(v.get("pid")?);
    (pid.is_finite() && pid > 0.0).then_some(pid.floor() as i64)
}

/// Holds the launch lock; removes it on drop when it is still ours.
pub struct LaunchLock {
    path: PathBuf,
}

impl LaunchLock {
    pub fn release(&self) {
        if read_lock_pid(&self.path) == Some(std::process::id() as i64) {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

impl Drop for LaunchLock {
    fn drop(&mut self) {
        self.release();
    }
}

/// `acquireLaunchLock()`: Err(pid) when another live launcher owns the port.
pub fn acquire_launch_lock() -> Result<LaunchLock, i64> {
    let path = launch_lock_file();
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let record = serde_json::to_string_pretty(&json!({
        "pid": std::process::id(),
        "basePort": base_port(),
        "nodeEnv": env("NODE_ENV").map(|s| s.trim().to_string()).unwrap_or_default(),
        "scriptPath": std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_default(),
        "acquiredAt": now_iso(),
    }))
    .unwrap_or_default();
    for _ in 0..10 {
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut f) => {
                use std::io::Write;
                let _ = f.write_all(record.as_bytes());
                return Ok(LaunchLock { path });
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => match read_lock_pid(&path) {
                Some(pid) if is_pid_alive(pid) && pid != std::process::id() as i64 => return Err(pid),
                _ => {
                    let _ = std::fs::remove_file(&path);
                }
            },
            Err(e) => {
                // Can't create the lock (read-only dir...): run without it, like a
                // launcher that couldn't reach the runtime dir would fail loudly.
                eprintln!("[Launcher] Could not create launch lock {}: {e}", path.display());
                return Ok(LaunchLock { path: PathBuf::from("/nonexistent/anygpt-launch-lock") });
            }
        }
    }
    Ok(LaunchLock { path: PathBuf::from("/nonexistent/anygpt-launch-lock") })
}

// ---------------------------------------------------------------------------
// Observability (startup snapshot / validation summary / state)
// ---------------------------------------------------------------------------

fn read_mem_available_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_kb_line(text.lines().find(|l| l.starts_with("MemAvailable:"))?)
}

fn parse_kb_line(line: &str) -> Option<u64> {
    let rest = line.split_once(':')?.1.trim();
    let num = rest.strip_suffix("kB").or_else(|| rest.strip_suffix("KB")).unwrap_or(rest).trim();
    num.parse::<u64>().ok().map(|kb| kb * 1024)
}

fn read_process_status_bytes(pid: u32, key: &str) -> Option<u64> {
    let text = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    parse_kb_line(text.lines().find(|l| l.starts_with(&format!("{key}:")))?)
}

fn underscored(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join("_")
}

/// The launcher's startup logs and files (control-plane observability).
pub fn write_launcher_observability(worker_count: usize, mode: &str) {
    let thread = env("ANYGPT_CONTROL_PLANE_THREAD_ID").or_else(|| env("ANYGPT_EXPERIMENTAL_VALIDATION_THREAD")).unwrap_or_else(|| "unknown".into());
    let pending = env("ANYGPT_CONTROL_PLANE_PENDING_RUNS").or_else(|| env("ANYGPT_EXPERIMENTAL_PENDING_RUN_COUNT")).unwrap_or_else(|| "unknown".into());
    let requirement = env("ANYGPT_EXPERIMENTAL_VALIDATION_SUCCESS").unwrap_or_else(|| {
        "confirm_a_fresh_same_thread_langsmith_control_plane_run_trace_with_explicit_goal_context_and_a_passed_control_plane_smoke_typecheck_or_preserve_a_clear_no_run_defer_reason".into()
    });
    let observability = match pending.as_str() {
        "unknown" => format!("same_thread_langsmith_observability_unknown_for_{thread}_fresh_iteration_run_still_required"),
        "0" => format!("same_thread_langsmith_run_count_reported_zero_for_{thread}_fresh_iteration_run_still_required"),
        _ => format!("partial_same_thread_langsmith_observability_pending_or_missing_completed_run_for_{thread}"),
    };
    let defer = match pending.as_str() {
        "unknown" => "no_fresh_same_thread_langsmith_run_visible_yet_observability_unknown_preserve_no_run_defer_reason".to_string(),
        "0" => format!("no_fresh_same_thread_langsmith_run_reported_for_{thread}_preserve_no_run_defer_reason_until_new_run_and_smoke_pass"),
        p => format!("partial_same_thread_langsmith_observability_pending_{p}_for_{thread}_preserve_no_run_defer_reason_until_completion_and_smoke_typecheck_pass"),
    };
    let swap_enabled = swap_recycle_enabled(worker_count);
    let exe = std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_default();
    tracing::info!(
        "[Launcher] Boot config: workers={worker_count}, port={}, cluster={}, mode={mode}, swap_recycle={}, server_module={exe}",
        env("PORT").unwrap_or_else(|| "3000".into()),
        if worker_count > 1 { "enabled" } else { "disabled" },
        if swap_enabled && mode == "process" { "enabled" } else { "disabled" },
    );
    tracing::info!("[Launcher] Validation context: thread={thread}, pending_runs={pending}, observability={observability}, success_condition={requirement}");
    let target = env("ANYGPT_EXPERIMENTAL_STARTUP_VALIDATION_TARGET").unwrap_or_else(|| "http://127.0.0.1:3310/openapi.json".into());
    let mem_mb = read_mem_available_bytes().map(|b| (b / (1024 * 1024)).to_string()).unwrap_or_else(|| "unknown".into());
    let source = env("ANYGPT_EXPERIMENTAL_STARTUP_VALIDATION_SOURCE").unwrap_or_else(|| "launcher-default".into());
    tracing::info!("[Launcher] Startup capacity: mem_available_mb={mem_mb}, startup_validation_target={target}, startup_validation_source={source}");

    if let Some(snapshot_path) = env("ANYGPT_EXPERIMENTAL_STARTUP_SNAPSHOT_PATH").filter(|s| !s.trim().is_empty()) {
        tracing::info!("[Launcher] Startup snapshot path: {snapshot_path}");
        let lines = [
            format!("launcher_timestamp={}", now_iso()),
            format!("launcher_pid={}", std::process::id()),
            format!("launcher_thread={thread}"),
            "launcher_goal=continuously_monitor_fix_and_improve_anygpt_across_repo_with_bounded_api_platform_startup_health_improvement".into(),
            format!("launcher_pending_runs={pending}"),
            format!("launcher_observability={observability}"),
            format!("launcher_success_condition={requirement}"),
            format!("launcher_mem_available_mb={mem_mb}"),
            format!("launcher_startup_validation_target={target}"),
            format!("launcher_startup_validation_source={source}"),
            format!(
                "launcher_experimental_api_base_url={}",
                env("API_BASE_URL").or_else(|| env("EXPERIMENTAL_API_BASE_URL")).unwrap_or_else(|| "unknown".into())
            ),
            format!("launcher_openapi_url={target}"),
            "launcher_openapi_reachability=partial_readiness_evidence_only_not_completed_validation".into(),
            format!("launcher_cluster_mode={}", if worker_count > 1 { "cluster" } else { "single-worker" }),
            format!("launcher_worker_mode={mode}"),
            format!("launcher_pending_same_thread_langsmith_runs={pending}"),
            format!("launcher_operator_defer_reason={defer}"),
            "launcher_snapshot_append=ok".into(),
        ];
        let path = PathBuf::from(&snapshot_path);
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let appended = std::fs::OpenOptions::new().create(true).append(true).open(&path).and_then(|mut f| {
            use std::io::Write;
            f.write_all((lines.join("\n") + "\n").as_bytes())
        });
        if let Err(err) = appended {
            tracing::warn!("[Launcher] Failed to append startup snapshot at {snapshot_path}: {err}");
            let mut fallback: Vec<String> = lines[..lines.len() - 1].to_vec();
            fallback.push("launcher_snapshot_append=failed".into());
            fallback.push(format!("launcher_snapshot_append_error={}", underscored(&err.to_string())));
            let _ = std::fs::write(&path, fallback.join("\n") + "\n");
        }
    }

    if worker_count <= 1 {
        return;
    }
    let summary = [
        format!("thread={thread}"),
        "worker_mode=cluster".into(),
        format!("worker_count={worker_count}"),
        format!("pending_same_thread_runs={pending}"),
        "readiness=partial_until_fresh_same_thread_langsmith_run_and_smoke".into(),
        format!("validation_requirement={requirement}"),
        format!("operator_defer_reason={defer}"),
    ]
    .join(" ");
    tracing::info!("[Launcher] Startup validation summary: {summary}");
    let dirs: Vec<PathBuf> = [env("ANYGPT_RUNTIME_DIR").map(|s| s.trim().to_string()).filter(|s| !s.is_empty()), Some("/run/anygpt".into())]
        .into_iter()
        .flatten()
        .map(PathBuf::from)
        .chain(std::iter::once(std::env::current_dir().unwrap_or_default().join(".control-plane").join("experimental")))
        .collect();
    let write_atomic = |path: &Path, text: &str| -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = PathBuf::from(format!("{}.tmp", path.display()));
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, path)
    };
    let mut summary_ok = false;
    for dir in &dirs {
        let p = dir.join("experimental-startup-validation.summary");
        match write_atomic(&p, &format!("{summary}\n")) {
            Ok(()) => {
                tracing::info!("[Launcher] Wrote startup validation summary to {}", p.display());
                summary_ok = true;
                break;
            }
            Err(err) => tracing::warn!("[Launcher] Failed to persist startup validation summary in {}: {err}", dir.display()),
        }
    }
    if !summary_ok {
        tracing::warn!("[Launcher] Failed to persist startup validation summary in all candidate directories.");
    }
    let pending_state = match pending.as_str() {
        "0" => "none-observed",
        "unknown" => "unknown",
        _ => "pending-or-incomplete",
    };
    let validation_mode = match pending.as_str() {
        "0" => "missing-fresh-same-thread-run",
        "unknown" => "same-thread-visibility-unknown",
        _ => "same-thread-pending-or-incomplete",
    };
    let prompt_sync_enabled = parse_bool_env(env("ANYGPT_PROMPT_SYNC_ENABLED"), false);
    let prompt_sync_url = env("ANYGPT_PROMPT_SYNC_URL").map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).unwrap_or_else(|| "missing".into());
    let live_channel = parse_bool_env(env("ANYGPT_PROMPT_LIVE_CHANNEL_AVAILABLE"), false);
    let prompt_sync_state = if !prompt_sync_enabled {
        "disabled"
    } else if prompt_sync_url != "missing" {
        "synced"
    } else if live_channel {
        "enabled_missing_url"
    } else {
        "fallback_risk"
    };
    let defer_reason = match pending.as_str() {
        "0" => format!("fresh same-thread LangSmith run/trace still missing for {thread}; clustered worker startup is partial readiness evidence only until smoke/typecheck also passes."),
        "unknown" => format!("same-thread LangSmith visibility is unknown for {thread}; clustered worker startup is partial readiness evidence only, so preserve a no-run defer reason until a fresh completed same-thread run/trace and smoke/typecheck result exist."),
        p => format!("same-thread LangSmith run/trace is still pending or incomplete for {thread} (pending_runs={p}); clustered worker startup is partial readiness evidence only, not completed validation."),
    };
    let state = [
        format!("thread_id={thread}"),
        format!("checked_at={}", now_iso()),
        format!("validation_target={}", env("ANYGPT_EXPERIMENTAL_STARTUP_VALIDATION_TARGET").map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).unwrap_or_else(|| "unknown".into())),
        format!("pending_runs={pending}"),
        format!("pending_runs_state={pending_state}"),
        format!("validation_mode={validation_mode}"),
        format!("configured_worker_count={worker_count}"),
        format!("configured_restart_delay_ms={}", restart_delay_ms()),
        "operator_readiness=partial".into(),
        "operator_validation=deferred".into(),
        format!("prompt_sync_channel={}", underscored(&env("ANYGPT_PROMPT_SYNC_CHANNEL").map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).unwrap_or_else(|| "default".into()))),
        format!("prompt_sync_enabled={prompt_sync_enabled}"),
        format!("prompt_live_channel_available={live_channel}"),
        format!("prompt_sync_state={prompt_sync_state}"),
        format!("prompt_sync_url={}", underscored(&prompt_sync_url)),
        format!("operator_defer_reason={}", underscored(&defer_reason)),
    ]
    .join("\n");
    let mut state_ok = false;
    for dir in &dirs {
        let p = dir.join("experimental-startup-validation.state");
        match write_atomic(&p, &format!("{state}\n")) {
            Ok(()) => {
                tracing::info!("[Launcher] Wrote startup validation state to {}", p.display());
                state_ok = true;
            }
            Err(err) => tracing::warn!("[Launcher] Failed to persist startup validation state in {}: {err}", dir.display()),
        }
    }
    if !state_ok {
        tracing::warn!("[Launcher] Failed to persist startup validation state in all candidate directories.");
    }
    tracing::info!("[Launcher] Cluster validation defer context: {defer_reason}");
    let snapshot = json!({
        "thread": thread,
        "goal": "bounded api-platform startup-health improvement",
        "workerCount": worker_count,
        "workerMode": mode,
        "cpuCount": cpu_count(),
        "launcherPid": std::process::id(),
        "launcherSnapshotAt": now_iso(),
        "memAvailableMb": read_mem_available_bytes().map(|b| b / (1024 * 1024)),
        "experimentalServiceTarget": env("ANYGPT_EXPERIMENTAL_API_BASE_URL").unwrap_or_else(|| "unknown".into()),
        "startupValidationTarget": env("ANYGPT_EXPERIMENTAL_STARTUP_VALIDATION_TARGET").or_else(|| env("ANYGPT_EXPERIMENTAL_API_BASE_URL")).unwrap_or_else(|| "unknown".into()),
        "localValidationTarget": env("ANYGPT_EXPERIMENTAL_STARTUP_LOCAL_VALIDATION_TARGET").unwrap_or_else(|| "unknown".into()),
        "crossThreadValidationSatisfied": false,
        "sameThreadValidationObserved": false,
        "readinessClassification": "startup evidence only; completed validation still requires same-thread run and smoke/typecheck",
    });
    tracing::info!("[Launcher] Startup health snapshot {snapshot}");
}

// ---------------------------------------------------------------------------
// Process supervisor
// ---------------------------------------------------------------------------

fn restart_delay_ms() -> u64 {
    match env("BUN_WORKER_RESTART_DELAY_MS") {
        Some(_) => env_ms("BUN_WORKER_RESTART_DELAY_MS", 1000.0, 0.0),
        None if env("CLUSTER_RESTART_DELAY_MS").is_some() => env_ms("CLUSTER_RESTART_DELAY_MS", 1000.0, 0.0),
        None => 1000,
    }
}

fn server_grace_ms() -> u64 {
    env_ms("SHUTDOWN_GRACE_MS", 15_000.0, 1000.0)
}

fn shutdown_timeout_ms() -> u64 {
    let grace = server_grace_ms();
    env_ms("SHUTDOWN_TIMEOUT_MS", (grace + 5000) as f64, grace as f64)
}

fn swap_recycle_enabled(workers: usize) -> bool {
    parse_bool_env(env("CLUSTER_SWAP_RECYCLE_ENABLED"), workers > 1)
}

struct SwapConfig {
    check_interval_ms: u64,
    min_age_ms: u64,
    cooldown_ms: u64,
    term_grace_ms: u64,
    min_mem_available_bytes: u64,
    max_worker_swap_bytes: u64,
}

impl SwapConfig {
    fn from_env() -> Self {
        let grace = server_grace_ms().min(15_000) as f64;
        SwapConfig {
            check_interval_ms: parse_non_negative(env("CLUSTER_SWAP_RECYCLE_CHECK_INTERVAL_MS"), 60_000.0, 10_000.0),
            min_age_ms: parse_non_negative(env("CLUSTER_SWAP_RECYCLE_MIN_AGE_MS"), 15.0 * 60_000.0, 60_000.0),
            cooldown_ms: parse_non_negative(env("CLUSTER_SWAP_RECYCLE_COOLDOWN_MS"), 5.0 * 60_000.0, 30_000.0),
            term_grace_ms: parse_non_negative(env("CLUSTER_SWAP_RECYCLE_TERM_GRACE_MS"), grace, 1000.0),
            min_mem_available_bytes: parse_non_negative(env("CLUSTER_SWAP_RECYCLE_MIN_MEM_AVAILABLE_MB"), 8.0 * 1024.0, 512.0) * 1024 * 1024,
            max_worker_swap_bytes: parse_non_negative(env("CLUSTER_SWAP_RECYCLE_MAX_WORKER_SWAP_MB"), 4.0 * 1024.0, 256.0) * 1024 * 1024,
        }
    }
}

/// Environment of worker `index` (`buildWorkerEnv`).
pub fn build_worker_env(index: usize, total: usize, threads: usize) -> Vec<(String, String)> {
    let mut out = vec![
        ("CLUSTER_WORKERS".to_string(), "0".to_string()),
        ("BUN_WORKER_MODE".into(), "1".into()),
        ("BUN_WORKER_INDEX".into(), index.to_string()),
        ("BUN_WORKER_COUNT".into(), total.to_string()),
        ("CLUSTER_WORKER".into(), "1".into()),
        ("CLUSTER_WORKER_INDEX".into(), index.to_string()),
        ("CLUSTER_WORKER_COUNT".into(), total.to_string()),
    ];
    let inherit_or = |name: &str, default: &str| env(name).filter(|s| !s.is_empty()).unwrap_or_else(|| default.to_string());
    if index == 0 {
        out.push(("SKIP_INITIAL_ADMIN_KEY_CHECK".into(), inherit_or("SKIP_INITIAL_ADMIN_KEY_CHECK", "0")));
        out.push(("SKIP_ADMIN_KEY_SYNC".into(), inherit_or("SKIP_ADMIN_KEY_SYNC", "0")));
    } else {
        out.push(("SKIP_INITIAL_ADMIN_KEY_CHECK".into(), "1".into()));
        out.push(("SKIP_ADMIN_KEY_SYNC".into(), "1".into()));
    }
    let stride = env("CLUSTER_PORT_STRIDE").map(|s| crate::support::js::js_number_str(&s)).filter(|n| n.is_finite()).unwrap_or(0.0).max(0.0) as u64;
    let base = base_port() as u64;
    if stride > 0 {
        out.push(("PORT".into(), (base + index as u64 * stride).to_string()));
        out.push(("PORT_RETRY_COUNT".into(), inherit_or("PORT_RETRY_COUNT", "0")));
        out.push(("BUN_REUSE_PORT".into(), "0".into()));
    } else {
        out.push(("PORT".into(), base.to_string()));
        out.push(("PORT_RETRY_COUNT".into(), "0".into()));
        out.push(("BUN_REUSE_PORT".into(), "1".into()));
    }
    if explicit_threads().is_none() {
        out.push(("ANYGPT_WORKER_THREADS".into(), threads.to_string()));
    }
    out
}

struct WorkerInfo {
    pid: u32,
    spawned_at: Instant,
    recycling: bool,
}

struct Supervisor {
    total: usize,
    threads: usize,
    workers: Mutex<HashMap<usize, WorkerInfo>>,
    shutting_down: std::sync::atomic::AtomicBool,
    last_recycle: Mutex<Option<Instant>>,
    all_exited: tokio::sync::Notify,
}

fn send_signal(pid: u32, sig: libc::c_int) {
    // SAFETY: plain kill(2) on a child pid we spawned.
    unsafe {
        libc::kill(pid as libc::pid_t, sig);
    }
}

impl Supervisor {
    fn spawn_worker(self: &Arc<Self>, index: usize) {
        if self.shutting_down.load(std::sync::atomic::Ordering::SeqCst) {
            return;
        }
        let exe = match std::env::current_exe() {
            Ok(e) => e,
            Err(err) => {
                tracing::error!("[Launcher] Cannot resolve the server binary: {err}");
                return;
            }
        };
        let mut cmd = tokio::process::Command::new(exe);
        cmd.args(std::env::args_os().skip(1));
        for (k, v) in build_worker_env(index, self.total, self.threads) {
            cmd.env(k, v);
        }
        cmd.stdin(std::process::Stdio::null());
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                tracing::warn!("[Launcher] Worker #{} failed: {err}. Respawning...", index + 1);
                self.schedule_respawn(index);
                return;
            }
        };
        let pid = child.id().unwrap_or(0);
        self.workers.lock().insert(index, WorkerInfo { pid, spawned_at: Instant::now(), recycling: false });
        tracing::info!("[Launcher] Spawned worker #{} (pid {pid}).", index + 1);
        let this = self.clone();
        tokio::spawn(async move {
            let status = child.wait().await;
            let empty = {
                let mut w = this.workers.lock();
                if w.get(&index).map(|i| i.pid) == Some(pid) {
                    w.remove(&index);
                }
                w.is_empty()
            };
            if this.shutting_down.load(std::sync::atomic::Ordering::SeqCst) {
                if empty {
                    this.all_exited.notify_waiters();
                }
                return;
            }
            let code = status.ok().and_then(|s| s.code()).map(|c| c.to_string()).unwrap_or_else(|| "signal".into());
            if parse_bool_env(env("CLUSTER_RESPAWN"), true) {
                tracing::warn!("[Launcher] Worker #{} exited with code {code}. Respawning...", index + 1);
                this.schedule_respawn(index);
            } else {
                tracing::warn!("[Launcher] Worker #{} exited with code {code} (CLUSTER_RESPAWN=0, not respawning).", index + 1);
                if empty {
                    this.all_exited.notify_waiters();
                }
            }
        });
    }

    fn schedule_respawn(self: &Arc<Self>, index: usize) {
        let this = self.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(restart_delay_ms())).await;
            this.spawn_worker(index);
        });
    }

    fn maybe_recycle_swapped_worker(self: &Arc<Self>, cfg: &SwapConfig) {
        if self.shutting_down.load(std::sync::atomic::Ordering::SeqCst) {
            return;
        }
        let candidates: Vec<(usize, u32, u64, Duration)> = {
            let w = self.workers.lock();
            if w.len() <= 1 {
                return;
            }
            w.iter().filter(|(_, i)| !i.recycling).map(|(idx, i)| (*idx, i.pid, 0, i.spawned_at.elapsed())).collect()
        };
        if let Some(last) = *self.last_recycle.lock() {
            if last.elapsed() < Duration::from_millis(cfg.cooldown_ms) {
                return;
            }
        }
        let Some(mem_available) = read_mem_available_bytes() else { return };
        if mem_available < cfg.min_mem_available_bytes {
            return;
        }
        let best = candidates
            .into_iter()
            .map(|(idx, pid, _, age)| (idx, pid, read_process_status_bytes(pid, "VmSwap").unwrap_or(0), age))
            .filter(|(_, _, swap, age)| *swap >= cfg.max_worker_swap_bytes && age.as_millis() as u64 >= cfg.min_age_ms)
            .max_by_key(|(_, _, swap, _)| *swap);
        let Some((index, pid, swap, age)) = best else { return };
        if let Some(info) = self.workers.lock().get_mut(&index) {
            info.recycling = true;
        }
        *self.last_recycle.lock() = Some(Instant::now());
        tracing::warn!(
            "[Launcher] Recycling worker #{} (pid {pid}) to reclaim stale swap (swap={}MB with mem_available={}MB after {:.1}m).",
            index + 1,
            swap / (1024 * 1024),
            mem_available / (1024 * 1024),
            age.as_secs_f64() / 60.0
        );
        send_signal(pid, libc::SIGTERM);
        let this = self.clone();
        let grace = cfg.term_grace_ms;
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(grace)).await;
            if this.workers.lock().get(&index).map(|i| i.pid) == Some(pid) {
                tracing::warn!("[Launcher] Worker #{} (pid {pid}) did not exit after swap recycle request; sending SIGKILL.", index + 1);
                send_signal(pid, libc::SIGKILL);
            }
        });
    }

    async fn shutdown(self: &Arc<Self>, signal_name: &str, sig: libc::c_int) {
        if self.shutting_down.swap(true, std::sync::atomic::Ordering::SeqCst) {
            return;
        }
        crate::server::sd_notify::notify(&format!("STOPPING=1\nSTATUS=stopping ({signal_name})"));
        let pids: Vec<u32> = self.workers.lock().values().map(|w| w.pid).collect();
        tracing::info!("[Launcher] Received {signal_name}. Stopping {} worker(s)...", pids.len());
        for pid in &pids {
            send_signal(*pid, sig);
        }
        let deadline = tokio::time::Instant::now() + Duration::from_millis(shutdown_timeout_ms());
        loop {
            let notified = self.all_exited.notified();
            if self.workers.lock().is_empty() {
                break;
            }
            if tokio::time::timeout_at(deadline, notified).await.is_err() {
                for pid in self.workers.lock().values().map(|w| w.pid) {
                    send_signal(pid, libc::SIGKILL);
                }
                break;
            }
        }
    }
}

/// Run the process-mode supervisor (blocks until shutdown). Returns the exit code.
pub fn run_process_supervisor(workers: usize) -> i32 {
    let rt = match tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build() {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("[Launcher] Failed to start runtime: {err}");
            return 1;
        }
    };
    rt.block_on(async move {
        // Workers would race creating these.
        crate::server::bootstrap::initialize_json_files().await;
        write_launcher_observability(workers, "process");
        let threads = (cpu_count() / workers).max(1);
        let sup = Arc::new(Supervisor {
            total: workers,
            threads,
            workers: Mutex::new(HashMap::new()),
            shutting_down: std::sync::atomic::AtomicBool::new(false),
            last_recycle: Mutex::new(None),
            all_exited: tokio::sync::Notify::new(),
        });
        let stagger = env_ms("CLUSTER_RESTART_DELAY_MS", 0.0, 0.0);
        for i in 0..workers {
            if stagger > 0 && i > 0 {
                let s = sup.clone();
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(stagger * i as u64)).await;
                    s.spawn_worker(i);
                });
            } else {
                sup.spawn_worker(i);
            }
        }
        if swap_recycle_enabled(workers) {
            let cfg = SwapConfig::from_env();
            tracing::info!(
                "[Launcher] Swap recycle watchdog enabled (worker_swap_mb>={}, mem_available_mb>={}, min_age_ms={}).",
                cfg.max_worker_swap_bytes / (1024 * 1024),
                cfg.min_mem_available_bytes / (1024 * 1024),
                cfg.min_age_ms
            );
            let s = sup.clone();
            tokio::spawn(async move {
                let mut tick = tokio::time::interval(Duration::from_millis(cfg.check_interval_ms));
                tick.tick().await;
                loop {
                    tick.tick().await;
                    s.maybe_recycle_swapped_worker(&cfg);
                }
            });
        }
        crate::server::sd_notify::ready(&format!("anygpt-api supervisor running {workers} worker processes"));
        use tokio::signal::unix::{signal, SignalKind};
        let (Ok(mut int), Ok(mut term)) = (signal(SignalKind::interrupt()), signal(SignalKind::terminate())) else {
            tracing::error!("[Launcher] Failed to install signal handlers.");
            return 1;
        };
        let respawn = parse_bool_env(env("CLUSTER_RESPAWN"), true);
        let all_gone = async {
            loop {
                let n = sup.all_exited.notified();
                if !respawn && sup.workers.lock().is_empty() {
                    return;
                }
                n.await;
            }
        };
        tokio::select! {
            _ = int.recv() => sup.shutdown("SIGINT", libc::SIGINT).await,
            _ = term.recv() => sup.shutdown("SIGTERM", libc::SIGTERM).await,
            _ = all_gone => tracing::warn!("[Launcher] All workers exited and respawning is disabled; stopping."),
        }
        0
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_count_parsing() {
        assert_eq!(parse_worker_count(None), 1);
        assert_eq!(parse_worker_count(Some("")), 1);
        assert_eq!(parse_worker_count(Some("4")), 4);
        assert_eq!(parse_worker_count(Some("2.9")), 2);
        assert_eq!(parse_worker_count(Some("0")), 1);
        assert_eq!(parse_worker_count(Some("abc")), 1);
        assert!(parse_worker_count(Some("auto")) >= 1);
    }

    #[test]
    fn meminfo_line_parsing() {
        assert_eq!(parse_kb_line("MemAvailable:   1024 kB"), Some(1024 * 1024));
        assert_eq!(parse_kb_line("VmSwap:\t0 kB"), Some(0));
        assert_eq!(parse_kb_line("garbage"), None);
    }

    #[test]
    fn worker_env_shapes() {
        let env0 = build_worker_env(0, 3, 2);
        let get = |e: &[(String, String)], k: &str| e.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        assert_eq!(get(&env0, "BUN_WORKER_MODE").as_deref(), Some("1"));
        assert_eq!(get(&env0, "CLUSTER_WORKER_INDEX").as_deref(), Some("0"));
        let env2 = build_worker_env(2, 3, 2);
        assert_eq!(get(&env2, "SKIP_ADMIN_KEY_SYNC").as_deref(), Some("1"));
        assert_eq!(get(&env2, "SKIP_INITIAL_ADMIN_KEY_CHECK").as_deref(), Some("1"));
    }
}
