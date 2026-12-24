use std::path::Path;
use std::sync::atomic::AtomicUsize;

use super::*;

fn test_config(dir: &Path) -> AdminKeySyncConfig {
    AdminKeySyncConfig {
        base_dir: dir.to_path_buf(),
        log_dir: dir.join("logs"),
        runtime_dir: dir.join("run"),
        admin_keys_path: dir.join("logs/admin-keys.jsonl"),
        probe_tested_path: dir.join("logs/probe-tested.json"),
        lock_file: dir.join("run/anygpt-admin-key-sync.lock"),
        dist_root: dir.join("dist/production"),
        runner: "bun".into(),
        runner_explicit: false,
        bun_bin: "bun".into(),
        node_bin: "node".into(),
        tsx_bin: dir.join("node_modules/.bin/tsx").to_string_lossy().into_owned(),
        sync_enabled: true,
        run_transfer: true,
        run_probes: true,
        debounce_ms: 5000,
        min_interval_ms: 300_000,
        interval_ms: 1_800_000,
        lock_ttl_ms: 600_000,
        startup_probe_cooldown_ms: 3_600_000,
        probe_max_models: Some("25".into()),
        probe_all_caps: None,
        probe_keycheck_only: true,
        probe_on_demand: true,
        check_disabled_keys: true,
        disabled_key_check_concurrency: 4,
        script_timeout_ms: 0,
    }
}

fn touch(p: &Path, content: &str) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, content).unwrap();
}

fn set_mtime(p: &Path, secs_ago: u64) {
    let t = std::time::SystemTime::now() - Duration::from_secs(secs_ago);
    std::fs::File::options().write(true).open(p).unwrap().set_modified(t).unwrap();
}

#[test]
fn script_target_resolution_follows_the_ts_rules() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config(dir.path());
    let script = "dev/transferAdminKeys.ts";
    let ts = dir.path().join(script);
    let dist = dir.path().join("dist/production/dev/transferAdminKeys.js");
    let s = |p: &Path| p.to_string_lossy().into_owned();

    // bun, nothing built or present -> error with the TS message.
    assert_eq!(
        resolve_script_target(&cfg, script).unwrap_err().to_string(),
        "[AdminKeySync] Runner=bun could not find script source or build output for dev/transferAdminKeys.ts."
    );
    touch(&dist, "");
    assert_eq!(resolve_script_target(&cfg, script).unwrap(), ScriptTarget { cmd: "bun".into(), args: vec!["run".into(), s(&dist)] });
    touch(&ts, "");
    set_mtime(&dist, 100);
    // Source newer than build output (runner not explicit) -> bun on the source.
    assert_eq!(resolve_script_target(&cfg, script).unwrap(), ScriptTarget { cmd: "bun".into(), args: vec!["run".into(), s(&ts)] });

    cfg.runner_explicit = true;
    cfg.runner = "node".into();
    assert_eq!(resolve_script_target(&cfg, script).unwrap(), ScriptTarget { cmd: "node".into(), args: vec![s(&dist)] });
    cfg.runner = "tsgo".into();
    assert_eq!(resolve_script_target(&cfg, script).unwrap(), ScriptTarget { cmd: "node".into(), args: vec![s(&dist)] });
    cfg.runner = "tsx".into();
    assert_eq!(resolve_script_target(&cfg, script).unwrap(), ScriptTarget { cmd: cfg.tsx_bin.clone(), args: vec![s(&ts)] });
    std::fs::remove_file(&dist).unwrap();
    cfg.runner = "tsgo".into();
    assert!(resolve_script_target(&cfg, script).unwrap_err().to_string().starts_with("[AdminKeySync] Runner=tsgo requires compiled script at "));
    cfg.runner = "node".into();
    assert_eq!(resolve_script_target(&cfg, script).unwrap().cmd, cfg.tsx_bin);
}

#[tokio::test]
async fn run_script_uses_argv_not_a_shell_and_reports_failures() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config(dir.path());
    cfg.runner = "custom".into();
    cfg.runner_explicit = true;
    cfg.tsx_bin = "/bin/sh".into();
    // A path full of shell metacharacters is passed as one argv entry.
    let weird = "dev/a;touch PWNED $(id).sh";
    touch(&dir.path().join(weird), "test \"$CAP_TEST_MAX_MODELS\" = 25 || exit 9\nexit 0\n");
    run_script(&cfg, "weird", weird, &[("CAP_TEST_MAX_MODELS".into(), "25".into())]).await.unwrap();
    assert!(!dir.path().join("PWNED").exists());
    assert_eq!(run_script(&cfg, "weird", weird, &[]).await.unwrap_err().to_string(), "weird exited with code 9");

    touch(&dir.path().join("dev/slow.ts"), "sleep 5\n");
    cfg.script_timeout_ms = 200;
    assert_eq!(run_script(&cfg, "slow", "dev/slow.ts", &[]).await.unwrap_err().to_string(), "slow timed out after 200ms");

    cfg.tsx_bin = dir.path().join("missing-binary").to_string_lossy().into_owned();
    assert!(run_script(&cfg, "x", "dev/slow.ts", &[]).await.unwrap_err().to_string().starts_with("x failed to start"));
}

#[test]
fn probe_env_and_intervals() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config(dir.path());
    assert_eq!(
        probe_script_env(&cfg, "interval"),
        vec![("CAP_TEST_MAX_MODELS".to_string(), "25".to_string()), ("CAP_TEST_KEYCHECK_ONLY".to_string(), "1".to_string())]
    );
    assert_eq!(probe_script_env(&cfg, "new-models"), vec![("CAP_TEST_MAX_MODELS".to_string(), "25".to_string())]);
    assert_eq!(cfg.disabled_check_interval_ms(), 600_000);
    cfg.interval_ms = 0;
    assert_eq!(cfg.disabled_check_interval_ms(), 60_000);
    cfg.interval_ms = 120_000;
    assert_eq!(cfg.disabled_check_interval_ms(), 120_000);
}

#[test]
fn file_lock_is_exclusive_and_takes_over_stale_locks_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run/lock");
    let a = acquire_file_lock(&path, 10_000).unwrap();
    assert!(acquire_file_lock(&path, 10_000).is_none());
    release_file_lock(&path, "someone-else");
    assert!(path.exists());
    let HeldLock::File { token } = a else { panic!() };
    release_file_lock(&path, &token);
    assert!(!path.exists());

    // Stale lock: exactly one of many concurrent contenders wins.
    touch(&path, &json!({"token": "old", "ts": now_ms() - 60_000}).to_string());
    let winners = Arc::new(AtomicUsize::new(0));
    let threads: Vec<_> = (0..16)
        .map(|_| {
            let (path, winners) = (path.clone(), winners.clone());
            std::thread::spawn(move || {
                if acquire_file_lock(&path, 10_000).is_some() {
                    winners.fetch_add(1, Ordering::SeqCst);
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    assert_eq!(winners.load(Ordering::SeqCst), 1);
    let (token, _) = read_lock_file(&path).unwrap();
    assert_ne!(token, "old");
    // Renewal refreshes the timestamp only for the owner.
    renew_file_lock(&path, "not-owner");
    assert_eq!(read_lock_file(&path).unwrap().0, token);
    renew_file_lock(&path, &token);
    assert_eq!(read_lock_file(&path).unwrap().0, token);
}

#[test]
fn disabled_key_helpers() {
    assert_eq!(provider_family("OpenAI-1"), "openai");
    assert_eq!(provider_family("google"), "gemini");
    assert_eq!(provider_family("google-vertex"), "");
    assert_eq!(provider_family("x-ai-2"), "xai");
    assert_eq!(provider_family("mistral"), "");

    let status = |health: KeyHealthState, valid: bool| KeyHealthStatus {
        status: crate::modules::key_checker::KeyStatus { is_valid: valid, provider: "p".into(), ..Default::default() },
        health,
    };
    let plain = json!({"id": "openai-1"});
    assert!(should_reenable_disabled_provider(&plain, &status(KeyHealthState::Healthy, true)));
    assert!(!should_reenable_disabled_provider(&plain, &status(KeyHealthState::NoQuota, true)));
    assert!(should_reenable_disabled_provider(&json!({"id": "gemini-1"}), &status(KeyHealthState::NoQuota, true)));
    assert!(!should_reenable_disabled_provider(&json!({"id": "gemini-1"}), &status(KeyHealthState::NoQuota, false)));

    let mut providers = json!([
        {"id": "a", "disabled": true, "disabled_reason": "x", "models": {"m": {"disabled": true, "consecutive_errors": 5, "disable_count": 2, "disabled_at": 1}, "n": {"disabled": false, "consecutive_errors": 1}}},
        {"id": "b", "disabled": true},
        {"id": "c", "disabled": false, "disabledReason": "Invalid schema for function 'x': additionalProperties is required"},
    ]);
    let reason_is_shape = has_recoverable_disable_reason(&providers[2]);
    let (changed, logs) = apply_disabled_key_results(&mut providers, &["a".to_string(), "missing".to_string()]);
    assert!(changed);
    assert_eq!(providers[0], json!({"id": "a", "disabled": false, "models": {"m": {"disabled": false, "consecutive_errors": 0, "disable_count": 0}, "n": {"disabled": false, "consecutive_errors": 1}}}));
    assert_eq!(providers[1]["disabled"], true);
    if reason_is_shape {
        assert!(providers[2].get("disabledReason").is_none());
        assert_eq!(logs, vec!["[AdminKeySync] Cleared stale disable reason on active provider c.".to_string()]);
    }
    let (changed, _) = apply_disabled_key_results(&mut json!([{"id": "z", "disabled": true}]), &[]);
    assert!(!changed);
}

// ---------------------------------------------------------------------------
// Scheduler behaviour with recorded actions
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Recorder {
    calls: Mutex<Vec<String>>,
    script_delay_ms: u64,
    disabled_changes: bool,
    signature: Mutex<String>,
    last_probe: Mutex<f64>,
    fail_transfer: bool,
}

#[async_trait]
impl SyncActions for Recorder {
    async fn run_script(&self, label: &str, _script: &str, env: &[(String, String)]) -> anyhow::Result<()> {
        let keys: Vec<&str> = env.iter().map(|(k, _)| k.as_str()).collect();
        self.calls.lock().push(format!("script:{label}:{}", keys.join(",")));
        if self.script_delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(self.script_delay_ms)).await;
        }
        if self.fail_transfer && label == "transferAdminKeys" {
            bail!("transferAdminKeys exited with code 1");
        }
        Ok(())
    }
    async fn check_disabled_provider_keys(&self) -> bool {
        self.calls.lock().push("check".into());
        self.disabled_changes
    }
    async fn sync_models(&self, reason: &str) {
        self.calls.lock().push(format!("sync:{reason}"));
    }
    fn admin_keys_signature(&self) -> String {
        self.signature.lock().clone()
    }
    fn last_probe_timestamp(&self) -> f64 {
        *self.last_probe.lock()
    }
}

fn scheduler(dir: &Path, rec: Arc<Recorder>, tweak: impl FnOnce(&mut AdminKeySyncConfig)) -> Arc<AdminKeySyncScheduler> {
    let mut cfg = test_config(dir);
    tweak(&mut cfg);
    AdminKeySyncScheduler::new(cfg, rec, Box::new(|| None))
}

async fn settle(ms: u64) {
    tokio::time::sleep(Duration::from_millis(ms)).await;
    for _ in 0..20 {
        tokio::task::yield_now().await;
    }
}

#[tokio::test(start_paused = true)]
async fn admin_key_notifications_are_debounced_into_one_full_run() {
    let dir = tempfile::tempdir().unwrap();
    let rec = Arc::new(Recorder::default());
    let s = scheduler(dir.path(), rec.clone(), |_| {});
    s.notify_admin_key_received();
    settle(1000).await;
    s.notify_admin_key_received();
    s.notify_admin_key_received();
    settle(4000).await;
    assert!(rec.calls.lock().is_empty(), "debounce not elapsed");
    settle(1500).await;
    assert_eq!(
        *rec.calls.lock(),
        vec!["script:transferAdminKeys:", "script:testModelLiveProbes:CAP_TEST_MAX_MODELS,CAP_TEST_KEYCHECK_ONLY", "check", "sync:admin-key"]
    );
    assert!(!s.config().lock_file.exists(), "lock released");
    assert!(!s.state.lock().running);
}

#[tokio::test(start_paused = true)]
async fn a_request_during_a_run_queues_one_follow_up_run() {
    let dir = tempfile::tempdir().unwrap();
    let rec = Arc::new(Recorder { script_delay_ms: 10_000, ..Default::default() });
    let s = scheduler(dir.path(), rec.clone(), |_| {});
    s.notify_admin_key_received();
    settle(6000).await; // run started, transfer script in progress
    assert!(s.state.lock().running);
    // While running: direct runs only mark pending.
    s.run_sync("admin-key", true).await;
    s.run_sync("admin-key", true).await;
    assert!(s.state.lock().pending);
    settle(60_000).await;
    let calls = rec.calls.lock().clone();
    assert_eq!(calls.iter().filter(|c| c.starts_with("script:transferAdminKeys")).count(), 2, "{calls:?}");
    assert_eq!(calls.last().unwrap(), "sync:pending");
}

#[tokio::test(start_paused = true)]
async fn unforced_runs_respect_min_interval_and_signature() {
    let dir = tempfile::tempdir().unwrap();
    let rec = Arc::new(Recorder::default());
    *rec.signature.lock() = "10:123".into();
    let s = scheduler(dir.path(), rec.clone(), |c| c.startup_probe_cooldown_ms = 0);
    s.run_sync("interval", true).await;
    let after_first = rec.calls.lock().len();
    assert_eq!(after_first, 4);
    // Not forced and within the min interval: rescheduled, nothing runs now.
    s.run_sync("startup", false).await;
    assert_eq!(rec.calls.lock().len(), after_first);
    assert!(s.state.lock().scheduled.is_some());
    // After the min interval the rescheduled run sees an unchanged signature: no work.
    settle(301_000).await;
    assert_eq!(rec.calls.lock().len(), after_first);
}

#[tokio::test(start_paused = true)]
async fn startup_skips_recent_probes_and_new_models_skip_transfer() {
    let dir = tempfile::tempdir().unwrap();
    let rec = Arc::new(Recorder::default());
    *rec.last_probe.lock() = (now_ms() - 60_000) as f64;
    let s = scheduler(dir.path(), rec.clone(), |_| {});
    s.run_sync("startup", true).await;
    assert_eq!(*rec.calls.lock(), vec!["script:transferAdminKeys:", "check"]);
    rec.calls.lock().clear();
    s.run_sync("new-models", true).await;
    assert_eq!(*rec.calls.lock(), vec!["script:testModelLiveProbes:CAP_TEST_MAX_MODELS", "check", "sync:new-models"]);
}

#[tokio::test(start_paused = true)]
async fn disabled_provider_runs_and_failures() {
    let dir = tempfile::tempdir().unwrap();
    let rec = Arc::new(Recorder { disabled_changes: true, fail_transfer: true, ..Default::default() });
    let s = scheduler(dir.path(), rec.clone(), |_| {});
    s.run_sync("disabled-providers", true).await;
    assert_eq!(
        *rec.calls.lock(),
        vec!["check", "script:testModelLiveProbes:CAP_TEST_MAX_MODELS,CAP_TEST_KEYCHECK_ONLY", "sync:disabled-providers"]
    );
    rec.calls.lock().clear();
    // A failing script aborts the run (no probes/sync) but releases the lock.
    s.run_sync("admin-key", true).await;
    assert_eq!(*rec.calls.lock(), vec!["script:transferAdminKeys:"]);
    assert!(!s.config().lock_file.exists());
    assert!(!s.state.lock().running);
}

#[tokio::test(start_paused = true)]
async fn a_lock_held_elsewhere_skips_the_run_and_disabled_sync_does_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let rec = Arc::new(Recorder::default());
    let s = scheduler(dir.path(), rec.clone(), |_| {});
    touch(&s.config().lock_file, &json!({"token": "other", "ts": now_ms()}).to_string());
    s.run_sync("admin-key", true).await;
    assert!(rec.calls.lock().is_empty());
    assert!(!s.state.lock().running);

    let off = scheduler(dir.path(), rec.clone(), |c| c.sync_enabled = false);
    off.notify_admin_key_received();
    off.notify_new_models_discovered(&["m".to_string()]);
    off.start();
    settle(10_000).await;
    assert!(rec.calls.lock().is_empty());
}

#[tokio::test(start_paused = true)]
async fn start_runs_startup_and_intervals_once() {
    let dir = tempfile::tempdir().unwrap();
    let rec = Arc::new(Recorder::default());
    let s = scheduler(dir.path(), rec.clone(), |c| {
        c.interval_ms = 0;
        c.startup_probe_cooldown_ms = 0;
        c.min_interval_ms = 0;
    });
    s.start();
    s.start(); // idempotent
    settle(5_500).await;
    assert_eq!(rec.calls.lock().iter().filter(|c| c.starts_with("sync:startup")).count(), 1);
    rec.calls.lock().clear();
    // The disabled-provider check fires every 60s (interval 0 -> floor of 60s), once.
    settle(66_000).await;
    assert_eq!(*rec.calls.lock(), vec!["check"]);
}

// ---------------------------------------------------------------------------
// Real Redis (skipped when redis-server is unavailable)
// ---------------------------------------------------------------------------

struct RedisServer(std::process::Child);
impl Drop for RedisServer {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

async fn start_redis() -> Option<(RedisServer, Arc<Redis>)> {
    let port = std::net::TcpListener::bind("127.0.0.1:0").ok()?.local_addr().ok()?.port();
    let child = std::process::Command::new("/usr/bin/redis-server")
        .args(["--port", &port.to_string(), "--bind", "127.0.0.1", "--save", "", "--appendonly", "no"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let server = RedisServer(child);
    let client = Redis::new(&format!("redis://127.0.0.1:{port}/0")).ok()?;
    for _ in 0..50 {
        if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    client.spawn_connect();
    client.wait_ready(Duration::from_secs(5)).await.ok()?;
    Some((server, client))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn redis_lock_is_shared_renewed_and_never_falls_back_to_the_file() {
    let Some((_server, redis)) = start_redis().await else {
        eprintln!("redis-server unavailable; skipping");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let slow = Arc::new(Recorder { script_delay_ms: 2_500, ..Default::default() });
    let fast = Arc::new(Recorder::default());
    let mk = |rec: Arc<Recorder>| {
        let r = redis.clone();
        let mut cfg = test_config(dir.path());
        cfg.lock_ttl_ms = 3_000; // renewed every 1s while the run lasts ~7.5s
        AdminKeySyncScheduler::new(cfg, rec, Box::new(move || Some(r.clone())))
    };
    let (a, b) = (mk(slow.clone()), mk(fast.clone()));
    let run_a = {
        let a = a.clone();
        tokio::spawn(async move { a.run_sync("admin-key", true).await })
    };
    tokio::time::sleep(Duration::from_millis(300)).await;
    let token = redis.get(LOCK_KEY).await.unwrap().expect("lock held in redis");
    // Another instance: the lock is held elsewhere, so it must not run (and must not
    // fall back to the lock file).
    b.run_sync("admin-key", true).await;
    assert!(fast.calls.lock().is_empty());
    assert!(!dir.path().join("run/anygpt-admin-key-sync.lock").exists());
    // Past the original TTL the lock is still ours thanks to renewal.
    tokio::time::sleep(Duration::from_millis(4_000)).await;
    assert_eq!(redis.get(LOCK_KEY).await.unwrap().as_deref(), Some(token.as_str()));
    run_a.await.unwrap();
    assert_eq!(redis.get(LOCK_KEY).await.unwrap(), None, "released");
    assert_eq!(slow.calls.lock().len(), 4);
    // Release only deletes our own token.
    redis.set(LOCK_KEY, "other", &["PX", "60000"]).await.unwrap();
    release_redis_lock(Some(redis.clone()), "mine").await;
    assert_eq!(redis.get(LOCK_KEY).await.unwrap().as_deref(), Some("other"));
}
