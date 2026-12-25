//! Port of `apps/api/modules/adminKeySync.ts`.
//!
//! Background scheduler that, after admin keys arrive (`logs/admin-keys.jsonl`), new
//! models are discovered, on an interval, and at startup:
//! 1. runs `dev/transferAdminKeys.ts` (imports admin-submitted keys as providers),
//! 2. runs `dev/testModelLiveProbes.ts` (capability probes),
//! 3. health-checks disabled provider keys and re-enables the healthy ones,
//! 4. re-synchronizes models.json (`model_updater`).
//!
//! Runs are debounced, rate limited (`ADMIN_KEY_SYNC_MIN_INTERVAL_MS`), never overlap in
//! this process (a request during a run is queued as one follow-up run), and are
//! serialized across instances with a Redis lock (`SET admin-key-sync:lock <token> PX NX`,
//! released by a compare-and-delete Lua script) or, without Redis, an `O_EXCL` lock file
//! (`<ANYGPT_RUNTIME_DIR or tmp>/anygpt-admin-key-sync.lock`).
//!
//! ## Child scripts
//! The dev scripts stay in TypeScript and run as child processes (no shell; argv only,
//! stdio inherited, cwd = process cwd, env = process env + the probe flags):
//! - `ADMIN_KEY_SYNC_RUNNER` = `bun` (default) | `tsgo` | `node` | `tsx`
//!   - `bun`: `<bun> run <script.ts>` (falls back to the compiled `.js` in the dist dir)
//!   - `tsgo` / `node`: `<node> <dist>/<script>.js` (`tsgo` requires the build output)
//!   - anything else: `<tsx> <script.ts>`
//!   - when the runner is not set explicitly and the `.ts` source is newer than its
//!     build output, the source is run with bun.
//! - `ADMIN_KEY_SYNC_BUN_BIN` (default `bun`), `ADMIN_KEY_SYNC_NODE_BIN` (default `node`),
//!   `ADMIN_KEY_SYNC_TSX_BIN` (default `<base>/node_modules/.bin/tsx`): the executables.
//!   (The TS used its own runtime binary, `process.execPath`.)
//! - `ADMIN_KEY_SYNC_BASE_DIR`: directory holding `dev/` (default: the nearest directory
//!   with a `package.json`, searching up from the cwd); `API_DIST_DIR` (relative to it,
//!   default `dist/production`): the build output.
//! - `ADMIN_KEY_SYNC_SCRIPT_TIMEOUT_MS` (default 3 600 000, 0 = none): a child that runs
//!   longer is killed and the run fails.
//!
//! Other env flags are the TS ones: `ADMIN_KEY_SYNC_ENABLED`, `_RUN_TRANSFER`,
//! `_RUN_PROBES`, `_DEBOUNCE_MS`, `_MIN_INTERVAL_MS`, `_INTERVAL_MS`, `_LOCK_TTL_MS`,
//! `_STARTUP_PROBE_COOLDOWN_MS`, `_PROBE_MAX_MODELS`, `_PROBE_ALL_CAPS`,
//! `_PROBE_KEYCHECK_ONLY`, `_ON_DEMAND`, `_CHECK_DISABLED`, `_DISABLED_CONCURRENCY`,
//! `ANYGPT_LOG_DIR`, `ANYGPT_RUNTIME_DIR`.
//!
//! Fixes vs. the TS:
//! - When Redis is up but another instance holds the Redis lock, the TS fell back to the
//!   per-host lock file and ran anyway (two hosts syncing at once). The file lock is now
//!   used only when Redis is unavailable or erroring.
//! - The lock is renewed (compare-and-`PEXPIRE` / lock-file timestamp refresh) every
//!   third of its TTL while a run is in progress, so a run longer than
//!   `ADMIN_KEY_SYNC_LOCK_TTL_MS` no longer lets a second instance start concurrently;
//!   child scripts get a timeout so a hung script cannot hold the lock forever, and they
//!   are killed if the run is dropped.
//! - Stale lock-file takeover could let two processes both win; inspect-and-take-over now runs under an OS file lock on a sidecar guard file.
//!   "take over" (the second deleting the first's fresh lock). Takeover now renames the
//!   stale file aside atomically, re-checks it, and creates the new lock with `O_EXCL`.
//! - Re-enabling disabled providers was a load → (seconds of key checks) → save of the
//!   whole providers list, overwriting concurrent provider updates. The changes are now
//!   applied with `DataManager::update_with_lock` to the latest data.
//! - The models sync after a run no longer rewrites `process.env.DISABLE_MODEL_SYNC`
//!   (a process-global race); it calls the sync with `force`.
//! - Non-numeric interval/TTL env values (`NaN` in the TS: a ~1 ms disabled-key interval,
//!   `PX NaN` lock errors, an endless disabled-key batch loop) fall back to defaults.
//! - A runner name with surrounding whitespace is trimmed; the scheduler cannot be
//!   started twice (duplicate intervals); the "new models" log lists at most 50 ids.
//! - A run that panics still releases the lock and clears the running flag.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail};
use async_trait::async_trait;
use futures::FutureExt;
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::{json, Value};

use crate::modules::data_manager::{data_manager, DataType};
use crate::modules::db::{self, Redis};
use crate::modules::error_classification::is_provider_request_shape_error;
use crate::modules::key_checker::{check_key_health, KeyHealthState, KeyHealthStatus};
use crate::modules::model_updater::{refresh_provider_counts_in_models_file, RefreshOptions};
use crate::modules::openai_route_utils::random_base36;
use crate::support::js::{date_parse, js_number_str, js_string, now_ms, truthy};

pub const LOCK_KEY: &str = "admin-key-sync:lock";
const RELEASE_LOCK_LUA: &str = r#"
    if redis.call("get", KEYS[1]) == ARGV[1] then
      return redis.call("del", KEYS[1])
    else
      return 0
    end
  "#;
const RENEW_LOCK_LUA: &str = r#"
    if redis.call("get", KEYS[1]) == ARGV[1] then
      return redis.call("pexpire", KEYS[1], ARGV[2])
    else
      return 0
    end
  "#;
const MAX_LOGGED_MODEL_IDS: usize = 50;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Every env-derived setting of the TS module (read once, like its module constants).
#[derive(Debug, Clone, PartialEq)]
pub struct AdminKeySyncConfig {
    pub base_dir: PathBuf,
    pub log_dir: PathBuf,
    pub runtime_dir: PathBuf,
    pub admin_keys_path: PathBuf,
    pub probe_tested_path: PathBuf,
    pub lock_file: PathBuf,
    pub dist_root: PathBuf,
    pub runner: String,
    pub runner_explicit: bool,
    pub bun_bin: String,
    pub node_bin: String,
    pub tsx_bin: String,
    pub sync_enabled: bool,
    pub run_transfer: bool,
    pub run_probes: bool,
    pub debounce_ms: u64,
    pub min_interval_ms: u64,
    pub interval_ms: u64,
    pub lock_ttl_ms: u64,
    pub startup_probe_cooldown_ms: u64,
    pub probe_max_models: Option<String>,
    pub probe_all_caps: Option<String>,
    pub probe_keycheck_only: bool,
    pub probe_on_demand: bool,
    pub check_disabled_keys: bool,
    pub disabled_key_check_concurrency: usize,
    /// 0 = no timeout.
    pub script_timeout_ms: u64,
}

fn env_raw(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// `Math.max(min, Number(process.env.X ?? d))` with non-numbers -> default.
fn env_ms(name: &str, default: f64, min: f64) -> u64 {
    let n = match env_raw(name) {
        None => default,
        Some(s) => js_number_str(&s),
    };
    let n = if n.is_finite() { n } else { default };
    n.max(min).min(u64::MAX as f64 / 2.0) as u64
}

fn find_project_root(start: &Path) -> PathBuf {
    let mut current = start.to_path_buf();
    for _ in 0..6 {
        if current.join("package.json").exists() {
            return current;
        }
        match current.parent() {
            Some(parent) if parent != current => current = parent.to_path_buf(),
            _ => break,
        }
    }
    start.to_path_buf()
}

fn non_empty(v: Option<String>) -> Option<String> {
    v.filter(|s| !s.is_empty())
}

impl AdminKeySyncConfig {
    pub fn from_env() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let base_dir = match env_raw("ADMIN_KEY_SYNC_BASE_DIR").map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
            Some(dir) => cwd.join(dir),
            None => find_project_root(&cwd),
        };
        let log_dir = match env_raw("ANYGPT_LOG_DIR").map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
            Some(dir) => cwd.join(dir),
            None => base_dir.join("logs"),
        };
        let runtime_dir = match env_raw("ANYGPT_RUNTIME_DIR").map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
            Some(dir) => cwd.join(dir),
            None => std::env::temp_dir(),
        };
        let runner_raw = env_raw("ADMIN_KEY_SYNC_RUNNER").map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty());
        let interval_ms = env_ms("ADMIN_KEY_SYNC_INTERVAL_MS", 30.0 * 60_000.0, 0.0);
        let dist_root = match env_raw("API_DIST_DIR").filter(|s| !s.is_empty()) {
            Some(d) => base_dir.join(d),
            None => base_dir.join("dist").join("production"),
        };
        let concurrency = match env_raw("ADMIN_KEY_SYNC_DISABLED_CONCURRENCY") {
            None => 4.0,
            Some(s) => js_number_str(&s),
        };
        AdminKeySyncConfig {
            admin_keys_path: log_dir.join("admin-keys.jsonl"),
            probe_tested_path: log_dir.join("probe-tested.json"),
            lock_file: runtime_dir.join("anygpt-admin-key-sync.lock"),
            tsx_bin: non_empty(env_raw("ADMIN_KEY_SYNC_TSX_BIN"))
                .unwrap_or_else(|| base_dir.join("node_modules").join(".bin").join("tsx").to_string_lossy().into_owned()),
            bun_bin: non_empty(env_raw("ADMIN_KEY_SYNC_BUN_BIN")).unwrap_or_else(|| "bun".into()),
            node_bin: non_empty(env_raw("ADMIN_KEY_SYNC_NODE_BIN")).unwrap_or_else(|| "node".into()),
            runner_explicit: runner_raw.is_some(),
            runner: runner_raw.unwrap_or_else(|| "bun".into()),
            dist_root,
            base_dir,
            log_dir,
            runtime_dir,
            sync_enabled: env_raw("ADMIN_KEY_SYNC_ENABLED").as_deref() != Some("0"),
            run_transfer: env_raw("ADMIN_KEY_SYNC_RUN_TRANSFER").as_deref() != Some("0"),
            run_probes: env_raw("ADMIN_KEY_SYNC_RUN_PROBES").as_deref() != Some("0"),
            debounce_ms: env_ms("ADMIN_KEY_SYNC_DEBOUNCE_MS", 5000.0, 0.0),
            min_interval_ms: env_ms("ADMIN_KEY_SYNC_MIN_INTERVAL_MS", 5.0 * 60_000.0, 0.0),
            interval_ms,
            lock_ttl_ms: env_ms("ADMIN_KEY_SYNC_LOCK_TTL_MS", 10.0 * 60_000.0, 10_000.0),
            startup_probe_cooldown_ms: env_ms("ADMIN_KEY_SYNC_STARTUP_PROBE_COOLDOWN_MS", 60.0 * 60_000.0, 0.0),
            probe_max_models: non_empty(env_raw("ADMIN_KEY_SYNC_PROBE_MAX_MODELS")),
            probe_all_caps: non_empty(env_raw("ADMIN_KEY_SYNC_PROBE_ALL_CAPS")),
            probe_keycheck_only: env_raw("ADMIN_KEY_SYNC_PROBE_KEYCHECK_ONLY").as_deref() == Some("1"),
            probe_on_demand: env_raw("ADMIN_KEY_SYNC_ON_DEMAND").as_deref() != Some("0"),
            check_disabled_keys: env_raw("ADMIN_KEY_SYNC_CHECK_DISABLED").as_deref() != Some("0"),
            disabled_key_check_concurrency: if concurrency.is_finite() { concurrency.max(1.0).floor() as usize } else { 4 },
            script_timeout_ms: env_ms("ADMIN_KEY_SYNC_SCRIPT_TIMEOUT_MS", 3_600_000.0, 0.0),
        }
    }

    /// Interval of the disabled-provider key check: `max(60s, min(interval, 10min))`.
    pub fn disabled_check_interval_ms(&self) -> u64 {
        self.interval_ms.clamp(60_000, 10 * 60_000)
    }
}

// ---------------------------------------------------------------------------
// Child scripts
// ---------------------------------------------------------------------------

/// The command a script runs with (`resolveScriptTarget`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptTarget {
    pub cmd: String,
    pub args: Vec<String>,
}

fn mtime_ms(p: &Path) -> Option<f64> {
    let modified = std::fs::metadata(p).ok()?.modified().ok()?;
    Some(modified.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs_f64() * 1000.0)
}

/// `resolveScriptTarget(script)`: which runner and file to use for a dev script.
pub fn resolve_script_target(cfg: &AdminKeySyncConfig, script: &str) -> anyhow::Result<ScriptTarget> {
    let ts_path = cfg.base_dir.join(script);
    let dist_rel = script.strip_suffix(".ts").map(|s| format!("{s}.js")).unwrap_or_else(|| script.to_string());
    let dist_path = cfg.dist_root.join(dist_rel);
    let source_exists = ts_path.exists();
    let dist_exists = dist_path.exists();
    let s = |p: &Path| p.to_string_lossy().into_owned();
    let bun = |p: &Path| ScriptTarget { cmd: cfg.bun_bin.clone(), args: vec!["run".into(), s(p)] };

    if !cfg.runner_explicit && source_exists && dist_exists {
        if let (Some(src), Some(dist)) = (mtime_ms(&ts_path), mtime_ms(&dist_path)) {
            if src > dist {
                return Ok(bun(&ts_path));
            }
        }
    }
    if cfg.runner == "bun" {
        if source_exists {
            return Ok(bun(&ts_path));
        }
        if dist_exists {
            return Ok(bun(&dist_path));
        }
        bail!("[AdminKeySync] Runner=bun could not find script source or build output for {script}.");
    }
    if (cfg.runner == "tsgo" || cfg.runner == "node") && dist_exists {
        return Ok(ScriptTarget { cmd: cfg.node_bin.clone(), args: vec![s(&dist_path)] });
    }
    if cfg.runner == "tsgo" {
        bail!("[AdminKeySync] Runner=tsgo requires compiled script at {}. Run build first.", dist_path.display());
    }
    Ok(ScriptTarget { cmd: cfg.tsx_bin.clone(), args: vec![s(&ts_path)] })
}

/// `runScript(label, script, env)`: spawn without a shell, wait, fail on non-zero exit.
pub async fn run_script(cfg: &AdminKeySyncConfig, label: &str, script: &str, env: &[(String, String)]) -> anyhow::Result<()> {
    let target = resolve_script_target(cfg, script)?;
    let mut cmd = tokio::process::Command::new(&target.cmd);
    cmd.args(&target.args)
        .current_dir(std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::inherit())
        .stderr(std::process::Stdio::inherit())
        .kill_on_drop(true);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().map_err(|e| anyhow!("{label} failed to start ({}): {e}", target.cmd))?;
    let status = if cfg.script_timeout_ms > 0 {
        match tokio::time::timeout(Duration::from_millis(cfg.script_timeout_ms), child.wait()).await {
            Ok(r) => r?,
            Err(_) => {
                let _ = child.kill().await;
                bail!("{label} timed out after {}ms", cfg.script_timeout_ms);
            }
        }
    } else {
        child.wait().await?
    };
    if status.success() {
        return Ok(());
    }
    match status.code() {
        Some(code) => bail!("{label} exited with code {code}"),
        None => bail!("{label} exited with code unknown"),
    }
}

/// `runProbeScript(reason)`'s extra environment.
pub fn probe_script_env(cfg: &AdminKeySyncConfig, reason: &str) -> Vec<(String, String)> {
    let mut env = Vec::new();
    if let Some(v) = &cfg.probe_max_models {
        env.push(("CAP_TEST_MAX_MODELS".to_string(), v.clone()));
    }
    if let Some(v) = &cfg.probe_all_caps {
        env.push(("CAP_TEST_ALL_CAPS".to_string(), v.clone()));
    }
    if cfg.probe_keycheck_only && reason != "new-models" {
        env.push(("CAP_TEST_KEYCHECK_ONLY".to_string(), "1".to_string()));
    }
    env
}

// ---------------------------------------------------------------------------
// Disabled provider key checks
// ---------------------------------------------------------------------------

fn provider_family(provider_id: &str) -> &'static str {
    let lower = provider_id.to_lowercase();
    if lower.contains("openai") {
        "openai"
    } else if lower.contains("gemini") || lower == "google" {
        "gemini"
    } else if lower.contains("anthropic") {
        "anthropic"
    } else if lower.contains("openrouter") {
        "openrouter"
    } else if lower.contains("deepseek") {
        "deepseek"
    } else if lower.contains("xai") || lower.contains("x-ai") {
        "xai"
    } else {
        ""
    }
}

fn provider_id(p: &Value) -> String {
    p.get("id").map(js_string).unwrap_or_default()
}

fn has_recoverable_disable_reason(provider: &Value) -> bool {
    let reason = ["disabled_reason", "disabledReason"]
        .iter()
        .filter_map(|k| provider.get(*k))
        .find(|v| truthy(Some(v)))
        .map(js_string)
        .unwrap_or_default();
    let reason = reason.trim();
    !reason.is_empty() && is_provider_request_shape_error(&json!({ "message": reason }))
}

fn should_reenable_disabled_provider(provider: &Value, status: &KeyHealthStatus) -> bool {
    if status.health == KeyHealthState::Healthy {
        return true;
    }
    if has_recoverable_disable_reason(provider) && status.status.is_valid {
        return true;
    }
    provider_family(&provider_id(provider)) == "gemini" && status.status.is_valid && status.health == KeyHealthState::NoQuota
}

/// Applies re-enables (by provider id) and clears stale request-shape disable reasons on
/// active providers. Returns whether anything changed and the log lines.
pub(crate) fn apply_disabled_key_results(providers: &mut Value, reenable_ids: &[String]) -> (bool, Vec<String>) {
    let mut changed = false;
    let mut logs = Vec::new();
    let Some(list) = providers.as_array_mut() else { return (false, logs) };
    for id in reenable_ids {
        let Some(p) = list.iter_mut().find(|p| provider_id(p) == *id) else { continue };
        if let Some(obj) = p.as_object_mut() {
            obj.insert("disabled".into(), Value::Bool(false));
            obj.remove("disabled_reason");
            obj.remove("disabledReason");
            if let Some(Value::Object(models)) = obj.get_mut("models") {
                for model in models.values_mut() {
                    if let Some(m) = model.as_object_mut() {
                        if truthy(m.get("disabled")) {
                            m.insert("disabled".into(), Value::Bool(false));
                            m.insert("consecutive_errors".into(), Value::from(0));
                            m.insert("disable_count".into(), Value::from(0));
                            m.remove("disabled_at");
                        }
                    }
                }
            }
            changed = true;
        }
    }
    for p in list.iter_mut() {
        if truthy(p.get("disabled")) || !has_recoverable_disable_reason(p) {
            continue;
        }
        if let Some(obj) = p.as_object_mut() {
            obj.remove("disabled_reason");
            obj.remove("disabledReason");
            changed = true;
            logs.push(format!("[AdminKeySync] Cleared stale disable reason on active provider {}.", provider_id(p)));
        }
    }
    (changed, logs)
}

#[derive(Debug)]
struct NothingToSave;
impl std::fmt::Display for NothingToSave {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("nothing to save")
    }
}
impl std::error::Error for NothingToSave {}

/// `checkDisabledProviderKeys()`: health-checks disabled provider keys and re-enables
/// the healthy ones. Returns whether providers.json changed.
pub async fn check_disabled_provider_keys(concurrency: usize) -> bool {
    match check_disabled_provider_keys_inner(concurrency.max(1)).await {
        Ok(changed) => changed,
        Err(err) => {
            tracing::warn!("[AdminKeySync] Disabled key check failed: {err:#}");
            false
        }
    }
}

async fn check_disabled_provider_keys_inner(concurrency: usize) -> anyhow::Result<bool> {
    let dm = data_manager();
    let snapshot = dm.load(DataType::Providers).await;
    let disabled: Vec<Value> = snapshot
        .as_array()
        .map(|a| a.iter().filter(|p| truthy(p.get("disabled")) && truthy(p.get("apiKey"))).cloned().collect())
        .unwrap_or_default();
    if disabled.is_empty() {
        return Ok(false);
    }
    tracing::info!("[AdminKeySync] Checking {} disabled provider key(s)...", disabled.len());
    let (mut re_enabled, mut still_disabled, mut indeterminate) = (0usize, 0usize, 0usize);
    let mut reenable_ids: Vec<String> = Vec::new();
    for batch in disabled.chunks(concurrency) {
        let results = futures::future::join_all(batch.iter().map(|provider| async move {
            let family = provider_family(&provider_id(provider));
            if family.is_empty() {
                return None;
            }
            let key = provider.get("apiKey").map(js_string).unwrap_or_default();
            Some(check_key_health(family, &key).await)
        }))
        .await;
        for (provider, status) in batch.iter().zip(results) {
            let Some(status) = status else { continue };
            let id = provider_id(provider);
            if should_reenable_disabled_provider(provider, &status) {
                let reason = if has_recoverable_disable_reason(provider) {
                    "stale request-shape disable reason cleared"
                } else if status.health == KeyHealthState::Healthy {
                    "key is valid with quota"
                } else {
                    "Gemini quota exhaustion is treated as temporary"
                };
                reenable_ids.push(id.clone());
                re_enabled += 1;
                tracing::info!("[AdminKeySync] Re-enabled provider {id} — {reason}.");
            } else if status.health == KeyHealthState::Indeterminate {
                indeterminate += 1;
                tracing::info!(
                    "[AdminKeySync] Provider {id} health check indeterminate ({}). Leaving disabled state unchanged.",
                    status.status.error.as_deref().filter(|e| !e.is_empty()).unwrap_or("unknown reason")
                );
            } else {
                still_disabled += 1;
                let reason = if status.health == KeyHealthState::Invalid { "invalid key" } else { "no quota" };
                tracing::info!("[AdminKeySync] Provider {id} stays disabled ({reason}).");
            }
        }
    }

    // Apply to the latest providers data (other writers may have changed it meanwhile).
    let log_slot: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let ids = Arc::new(reenable_ids);
    let result = dm
        .update_with_lock(
            DataType::Providers,
            |mut current: Value| {
                let (changed, logs) = apply_disabled_key_results(&mut current, &ids);
                *log_slot.lock() = logs;
                async move {
                    if changed {
                        Ok(current)
                    } else {
                        Err(anyhow::Error::new(NothingToSave))
                    }
                }
            },
            3,
        )
        .await;
    let changed = match result {
        Ok(_) => true,
        Err(err) if err.downcast_ref::<NothingToSave>().is_some() => false,
        Err(err) => return Err(err),
    };
    for line in log_slot.lock().iter() {
        tracing::info!("{line}");
    }
    tracing::info!(
        "[AdminKeySync] Disabled key check complete. Re-enabled: {re_enabled}, still disabled: {still_disabled}, indeterminate: {indeterminate}."
    );
    Ok(changed)
}

// ---------------------------------------------------------------------------
// Locking
// ---------------------------------------------------------------------------

/// A held sync lock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeldLock {
    Redis { token: String },
    File { token: String },
}

fn new_lock_token() -> String {
    format!("{}:{}:{}", std::process::id(), now_ms(), random_base36(6))
}

fn read_lock_file(path: &Path) -> Option<(String, f64)> {
    let raw = std::fs::read_to_string(path).ok()?;
    let parsed: Value = serde_json::from_str(&raw).ok()?;
    let token = parsed.get("token").map(js_string).unwrap_or_default();
    let ts = parsed.get("ts").map(crate::support::js::js_number).filter(|n| n.is_finite()).unwrap_or(0.0);
    Some((token, ts))
}

fn create_lock_file(path: &Path, token: &str) -> std::io::Result<()> {
    use std::io::Write;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(path)?;
    f.write_all(json!({ "token": token, "ts": now_ms() }).to_string().as_bytes())?;
    Ok(())
}

/// `acquireFileLock()` with an atomic stale takeover.
/// Exclusive OS lock on a sidecar file, held while a process inspects or changes the
/// lock file. This makes check-then-takeover atomic across processes (the earlier
/// rename-aside scheme could let two contenders win when a third put a fresh lock back).
fn with_lock_guard<T>(path: &Path, f: impl FnOnce() -> T) -> Option<T> {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let guard_path = path.with_extension("lock.guard");
    let guard = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&guard_path).ok()?;
    guard.lock().ok()?;
    let out = f();
    let _ = guard.unlock();
    Some(out)
}

pub fn acquire_file_lock(path: &Path, ttl_ms: u64) -> Option<HeldLock> {
    let token = new_lock_token();
    with_lock_guard(path, || {
        if create_lock_file(path, &token).is_ok() {
            return Some(HeldLock::File { token: token.clone() });
        }
        let stale = match read_lock_file(path) {
            Some((_, ts)) => ts > 0.0 && (now_ms() as f64 - ts) > ttl_ms as f64,
            // Unreadable or corrupt lock file: treat as stale.
            None => path.exists(),
        };
        if !stale {
            return None;
        }
        let _ = std::fs::remove_file(path);
        create_lock_file(path, &token).ok().map(|_| HeldLock::File { token: token.clone() })
    })
    .flatten()
}

/// `releaseFileLock()`: removes the lock file only if it still holds our token.
pub fn release_file_lock(path: &Path, token: &str) {
    let _ = with_lock_guard(path, || {
        if let Some((current, _)) = read_lock_file(path) {
            if current == token {
                let _ = std::fs::remove_file(path);
            }
        }
    });
}

fn renew_file_lock(path: &Path, token: &str) {
    let _ = with_lock_guard(path, || {
        if read_lock_file(path).map(|(t, _)| t == token).unwrap_or(false) {
            let tmp = path.with_extension(format!("lock.renew-{}", random_base36(8)));
            if std::fs::write(&tmp, json!({ "token": token, "ts": now_ms() }).to_string()).is_ok() && std::fs::rename(&tmp, path).is_err() {
                let _ = std::fs::remove_file(&tmp);
            }
        }
    });
}

enum RedisLockAttempt {
    Acquired(HeldLock),
    HeldElsewhere,
    Unavailable,
}

async fn acquire_redis_lock(redis: Option<Arc<Redis>>, ttl_ms: u64) -> RedisLockAttempt {
    let Some(redis) = redis.filter(|r| r.is_ready()) else { return RedisLockAttempt::Unavailable };
    let token = new_lock_token();
    match redis.set(LOCK_KEY, &token, &["PX", &ttl_ms.to_string(), "NX"]).await {
        Ok(Some(ok)) if ok == "OK" => RedisLockAttempt::Acquired(HeldLock::Redis { token }),
        Ok(_) => RedisLockAttempt::HeldElsewhere,
        Err(err) => {
            tracing::warn!("[AdminKeySync] Redis lock attempt failed, using the lock file: {err:#}");
            RedisLockAttempt::Unavailable
        }
    }
}

async fn release_redis_lock(redis: Option<Arc<Redis>>, token: &str) {
    let Some(redis) = redis else { return };
    if let Err(err) = redis.eval(RELEASE_LOCK_LUA, &[LOCK_KEY.to_string()], &[token.to_string()]).await {
        tracing::warn!("[AdminKeySync] Failed releasing redis lock: {err:#}");
    }
}

async fn renew_redis_lock(redis: Option<Arc<Redis>>, token: &str, ttl_ms: u64) {
    let Some(redis) = redis else { return };
    if let Err(err) = redis.eval(RENEW_LOCK_LUA, &[LOCK_KEY.to_string()], &[token.to_string(), ttl_ms.to_string()]).await {
        tracing::warn!("[AdminKeySync] Failed renewing redis lock: {err:#}");
    }
}

// ---------------------------------------------------------------------------
// Scheduler
// ---------------------------------------------------------------------------

/// The side effects of a sync run (real ones in production, mocks in tests).
#[async_trait]
pub trait SyncActions: Send + Sync {
    async fn run_script(&self, label: &str, script: &str, env: &[(String, String)]) -> anyhow::Result<()>;
    async fn check_disabled_provider_keys(&self) -> bool;
    async fn sync_models(&self, reason: &str);
    /// `size:mtime` of admin-keys.jsonl, "" when missing.
    fn admin_keys_signature(&self) -> String;
    /// Last probe run (ms), 0 when unknown.
    fn last_probe_timestamp(&self) -> f64;
}

struct RealActions {
    cfg: AdminKeySyncConfig,
}

#[async_trait]
impl SyncActions for RealActions {
    async fn run_script(&self, label: &str, script: &str, env: &[(String, String)]) -> anyhow::Result<()> {
        run_script(&self.cfg, label, script, env).await
    }

    async fn check_disabled_provider_keys(&self) -> bool {
        check_disabled_provider_keys(self.cfg.disabled_key_check_concurrency).await
    }

    async fn sync_models(&self, reason: &str) {
        refresh_provider_counts_in_models_file(RefreshOptions { notify_probes: reason != "new-models", force: true }).await;
        tracing::info!("[AdminKeySync] Synchronized models.json after {reason}.");
    }

    fn admin_keys_signature(&self) -> String {
        match std::fs::metadata(&self.cfg.admin_keys_path) {
            Ok(meta) => format!("{}:{}", meta.len(), mtime_ms(&self.cfg.admin_keys_path).unwrap_or(0.0)),
            Err(_) => String::new(),
        }
    }

    fn last_probe_timestamp(&self) -> f64 {
        let path = &self.cfg.probe_tested_path;
        if let Ok(raw) = std::fs::read_to_string(path) {
            if let Ok(parsed) = serde_json::from_str::<Value>(&raw) {
                if let Some(ts) = parsed.get("updated_at").and_then(Value::as_str).and_then(date_parse) {
                    return ts as f64;
                }
            }
        }
        mtime_ms(path).unwrap_or(0.0)
    }
}

#[derive(Default)]
struct SchedulerState {
    running: bool,
    pending: bool,
    scheduled: Option<tokio::task::JoinHandle<()>>,
    schedule_gen: u64,
    last_run_at: i64,
    last_admin_key_signature: String,
}

/// The admin key sync scheduler (one per process; tests build their own).
pub struct AdminKeySyncScheduler {
    cfg: AdminKeySyncConfig,
    actions: Arc<dyn SyncActions>,
    redis: Box<dyn Fn() -> Option<Arc<Redis>> + Send + Sync>,
    state: Mutex<SchedulerState>,
    started: AtomicBool,
}

impl AdminKeySyncScheduler {
    pub fn new(cfg: AdminKeySyncConfig, actions: Arc<dyn SyncActions>, redis: Box<dyn Fn() -> Option<Arc<Redis>> + Send + Sync>) -> Arc<Self> {
        Arc::new(AdminKeySyncScheduler { cfg, actions, redis, state: Mutex::new(SchedulerState::default()), started: AtomicBool::new(false) })
    }

    pub fn config(&self) -> &AdminKeySyncConfig {
        &self.cfg
    }

    /// `schedule(reason, force, delayOverride)`: (re)arms the debounce timer.
    pub fn schedule(self: &Arc<Self>, reason: &str, force: bool, delay_override: Option<u64>) {
        if !self.cfg.sync_enabled {
            return;
        }
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            tracing::warn!("[AdminKeySync] No async runtime; cannot schedule a {reason} run.");
            return;
        };
        let delay = delay_override.unwrap_or(self.cfg.debounce_ms);
        let mut st = self.state.lock();
        if let Some(prev) = st.scheduled.take() {
            prev.abort();
        }
        st.schedule_gen += 1;
        let generation = st.schedule_gen;
        let this = self.clone();
        let reason = reason.to_string();
        st.scheduled = Some(handle.spawn(async move {
            tokio::time::sleep(Duration::from_millis(delay)).await;
            {
                let mut st = this.state.lock();
                if st.schedule_gen != generation {
                    return;
                }
                st.scheduled = None;
            }
            // Detached so a later schedule() cannot abort a run in progress.
            tokio::spawn(async move {
                this.run_sync(&reason, force).await;
            });
        }));
    }

    async fn acquire_lock(&self) -> Option<HeldLock> {
        match acquire_redis_lock((self.redis)(), self.cfg.lock_ttl_ms).await {
            RedisLockAttempt::Acquired(lock) => Some(lock),
            RedisLockAttempt::HeldElsewhere => None,
            RedisLockAttempt::Unavailable => acquire_file_lock(&self.cfg.lock_file, self.cfg.lock_ttl_ms),
        }
    }

    async fn release_lock(&self, lock: &HeldLock) {
        match lock {
            HeldLock::Redis { token } => release_redis_lock((self.redis)(), token).await,
            HeldLock::File { token } => release_file_lock(&self.cfg.lock_file, token),
        }
    }

    fn spawn_lock_renewal(self: &Arc<Self>, lock: HeldLock) -> tokio::task::JoinHandle<()> {
        let this = self.clone();
        let every = Duration::from_millis((self.cfg.lock_ttl_ms / 3).max(1_000));
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(every).await;
                match &lock {
                    HeldLock::Redis { token } => renew_redis_lock((this.redis)(), token, this.cfg.lock_ttl_ms).await,
                    HeldLock::File { token } => renew_file_lock(&this.cfg.lock_file, token),
                }
            }
        })
    }

    /// `runSync(reason, force)`.
    pub async fn run_sync(self: &Arc<Self>, reason: &str, force: bool) {
        if !self.cfg.sync_enabled {
            return;
        }
        {
            let mut st = self.state.lock();
            if st.running {
                st.pending = true;
                return;
            }
            let now = now_ms();
            let since = now - st.last_run_at;
            if !force && since < self.cfg.min_interval_ms as i64 {
                drop(st);
                self.schedule(reason, force, Some((self.cfg.min_interval_ms as i64 - since).max(0) as u64));
                return;
            }
            st.running = true;
            st.pending = false;
        }

        let Some(lock) = self.acquire_lock().await else {
            self.state.lock().running = false;
            return;
        };
        let renewal = self.spawn_lock_renewal(lock.clone());
        let result = std::panic::AssertUnwindSafe(self.run_body(reason, force)).catch_unwind().await;
        match result {
            Ok(Ok(())) => {}
            Ok(Err(err)) => tracing::warn!("[AdminKeySync] Sync run failed ({reason}): {err:#}"),
            Err(_) => tracing::warn!("[AdminKeySync] Sync run failed ({reason}): panicked"),
        }
        renewal.abort();
        self.release_lock(&lock).await;
        let rerun = {
            let mut st = self.state.lock();
            st.running = false;
            std::mem::take(&mut st.pending)
        };
        if rerun {
            self.schedule("pending", true, None);
        }
    }

    async fn run_body(&self, reason: &str, force: bool) -> anyhow::Result<()> {
        let cfg = &self.cfg;
        if reason == "disabled-providers" {
            let changed = cfg.check_disabled_keys && self.actions.check_disabled_provider_keys().await;
            if changed {
                if cfg.run_probes {
                    tracing::info!("[AdminKeySync] Disabled provider state changed. Running immediate probe refresh.");
                    self.actions.run_script("testModelLiveProbes", "dev/testModelLiveProbes.ts", &probe_script_env(cfg, reason)).await?;
                }
                self.actions.sync_models(reason).await;
            }
            self.state.lock().last_run_at = now_ms();
            return Ok(());
        }
        let signature = self.actions.admin_keys_signature();
        {
            let mut st = self.state.lock();
            if !force && !signature.is_empty() && signature == st.last_admin_key_signature {
                st.last_run_at = now_ms();
                return Ok(());
            }
            st.last_admin_key_signature = signature;
        }
        if cfg.run_transfer && reason != "new-models" {
            self.actions.run_script("transferAdminKeys", "dev/transferAdminKeys.ts", &[]).await?;
        }
        let mut skip_probes = false;
        if reason == "startup" && cfg.startup_probe_cooldown_ms > 0 {
            let last_probe_at = self.actions.last_probe_timestamp();
            if last_probe_at > 0.0 && (now_ms() as f64 - last_probe_at) < cfg.startup_probe_cooldown_ms as f64 {
                skip_probes = true;
                tracing::info!("[AdminKeySync] Skipping startup probes (recent run detected).");
            }
        }
        if cfg.run_probes && !skip_probes {
            self.actions.run_script("testModelLiveProbes", "dev/testModelLiveProbes.ts", &probe_script_env(cfg, reason)).await?;
        }
        let changed = cfg.check_disabled_keys && self.actions.check_disabled_provider_keys().await;
        if (cfg.run_probes && !skip_probes) || changed {
            self.actions.sync_models(reason).await;
        }
        self.state.lock().last_run_at = now_ms();
        Ok(())
    }

    /// `notifyAdminKeyReceived()`.
    pub fn notify_admin_key_received(self: &Arc<Self>) {
        self.schedule("admin-key", true, None);
    }

    /// `notifyNewModelsDiscovered(modelIds)`.
    pub fn notify_new_models_discovered(self: &Arc<Self>, model_ids: &[String]) {
        let cfg = &self.cfg;
        if !cfg.sync_enabled || !cfg.run_probes || !cfg.probe_on_demand || model_ids.is_empty() {
            return;
        }
        let mut listed = model_ids.iter().take(MAX_LOGGED_MODEL_IDS).cloned().collect::<Vec<_>>().join(", ");
        if model_ids.len() > MAX_LOGGED_MODEL_IDS {
            listed.push_str(&format!(", ... (+{} more)", model_ids.len() - MAX_LOGGED_MODEL_IDS));
        }
        tracing::info!("[AdminKeySync] New models without capabilities detected: {listed}. Scheduling probe run.");
        self.schedule("new-models", true, None);
    }

    /// `startAdminKeySyncScheduler()`: intervals + the startup run. Idempotent.
    pub fn start(self: &Arc<Self>) {
        if !self.cfg.sync_enabled || self.started.swap(true, Ordering::SeqCst) {
            return;
        }
        if tokio::runtime::Handle::try_current().is_err() {
            tracing::warn!("[AdminKeySync] No async runtime; scheduler not started.");
            self.started.store(false, Ordering::SeqCst);
            return;
        }
        let spawn_interval = |period_ms: u64, reason: &'static str| {
            let this = self.clone();
            tokio::spawn(async move {
                let period = Duration::from_millis(period_ms);
                let mut ticker = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
                loop {
                    ticker.tick().await;
                    this.schedule(reason, true, None);
                }
            });
        };
        if self.cfg.check_disabled_keys {
            spawn_interval(self.cfg.disabled_check_interval_ms(), "disabled-providers");
        }
        if self.cfg.interval_ms > 0 {
            spawn_interval(self.cfg.interval_ms, "interval");
        }
        self.schedule("startup", false, None);
    }
}

static SCHEDULER: Lazy<Arc<AdminKeySyncScheduler>> = Lazy::new(|| {
    let cfg = AdminKeySyncConfig::from_env();
    AdminKeySyncScheduler::new(cfg.clone(), Arc::new(RealActions { cfg }), Box::new(db::redis))
});

/// `notifyAdminKeyReceived()`: schedule a forced sync (debounced).
pub fn notify_admin_key_received() {
    SCHEDULER.notify_admin_key_received();
}

/// `notifyNewModelsDiscovered(modelIds)`: schedule a probe run for models without
/// capabilities.
pub fn notify_new_models_discovered(model_ids: &[String]) {
    SCHEDULER.notify_new_models_discovered(model_ids);
}

/// `startAdminKeySyncScheduler()`.
pub fn start_admin_key_sync_scheduler() {
    SCHEDULER.start();
}

#[cfg(test)]
mod tests;
