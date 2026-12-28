//! Port of `apps/api/modules/dataManager.ts`.
//!
//! Storage layer for `providers.json`, `keys.json` and `models.json`: Redis is the
//! primary store (hash `api:data`, fields `p`/`k`/`m`, legacy `api:*_data` keys migrated
//! on read and at startup), the JSON files are the fallback/mirror, and an in-memory
//! cache with a short TTL sits in front of both. Concurrent loads of the same data type
//! share one in-flight load. keys.json writes go through key preservation (a mirror file
//! plus periodic snapshots) so a bad write can't silently drop API keys.
//!
//! Fixes vs. the TS:
//! - `load` returns a shared `Arc<Value>`; callers clone before mutating. The TS handed
//!   out the cached object itself and callers mutated it in place.
//! - `save` updates the in-memory cache with what it persisted (the TS relied on callers
//!   having mutated the cached object; with immutable cache entries it must be explicit).
//!   The fire-and-forget write-back after a fallback load doesn't touch the cache, so it
//!   can't roll the cache back over a newer update.
//! - The filesystem path of `update_with_lock` is serialized per data type (it was an
//!   unlocked load/modify/save, so concurrent counter updates lost writes).
//! - `update_with_lock` returns the updater's own error at once. The TS swallowed it as
//!   Redis contention, re-ran the updater up to 8 times, then ran it once more on the
//!   non-atomic filesystem path.
//! - Debounced filesystem writes can be flushed (`flush_pending_writes`) so shutdown
//!   doesn't lose them. Reads of a managed file see a pending (not yet flushed) write,
//!   direct writes supersede a pending one, and a write arriving while the delayed write
//!   is in progress is rescheduled instead of being dropped (the TS deleted the pending
//!   entry after the write, losing it). The filesystem mirror of a Redis
//!   `update_with_lock` commit is staged synchronously, so mirrors can't land out of order.
//! - Atomic writes fsync the temp file before the rename.
//! - Data with the wrong top-level shape (providers not an array, keys/models not an
//!   object, `null`) is treated like unparseable data instead of being handed to callers.
//! - The startup providers sync no longer drops fields its normalizer doesn't know
//!   (`type`, `provider`, `native_family`, `native_protocol`, `rate_limit_requests`,
//!   `rate_limit_window_ms`, ...), keeps the merged `disabled_reason` (the TS read it from
//!   the wrong object), and never writes an empty providers list to the file or Redis.
//! - An invalid keys.json is backed up once per change instead of on every load, and no
//!   "Invalid JSON" error is logged when the file doesn't exist.
//! - The Redis-ready backfill keeps waiting past the first 20s instead of giving up.
//! - Opening the WATCH connection times out after 5s (counts as a failed attempt).
//! - A load that fell back to the filesystem (Redis preferred but down, or its read
//!   failed) wrote the data back to the same file (and keys with a migrated schema
//!   too), overwriting any save that landed after the read. Data read from the file is
//!   never written back to the file now; the write-back goes to Redis only, with
//!   `HSETNX` so it can't replace data Redis already has (the TS overwrote Redis with
//!   the file copy after a Redis read *timeout*, and mirrored file models over Redis).
//! - A load that started before a save could finish after it and put its older data
//!   into the cache (and hand it to an `update_with_lock` that joined the in-flight
//!   load), so filesystem updates were lost. Every cache-setting write bumps a
//!   per-type write generation; a load only caches its result when the generation is
//!   unchanged, and otherwise returns the newer cached value.
//! - `update_coalesced` (new): group commit for hot counters (token usage), so a
//!   burst of N updates costs one load/clone/serialize/write instead of N.

mod config;
mod fs_io;
mod keys;
mod providers;
mod util;

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::future::{BoxFuture, FutureExt, Shared};
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use rand::Rng;
use regex::Regex;
use serde_json::{json, Value};

pub use config::{DataManagerConfig, SourcePreference};

use crate::modules::db::{self, Redis};
use crate::support::js::{iso_from_ms, now_iso, now_ms};
use fs_io::FsIo;
use keys::{count_keys, describe_key_set, find_missing_keys, merge_keys_data, normalize_keys_schema};
use providers::merge_providers_data;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DataType {
    Providers,
    Keys,
    Models,
}

impl DataType {
    pub const ALL: [DataType; 3] = [DataType::Providers, DataType::Keys, DataType::Models];

    pub fn as_str(&self) -> &'static str {
        match self {
            DataType::Providers => "providers",
            DataType::Keys => "keys",
            DataType::Models => "models",
        }
    }

    fn redis_field(&self) -> &'static str {
        match self {
            DataType::Providers => "p",
            DataType::Keys => "k",
            DataType::Models => "m",
        }
    }

    fn legacy_key(&self) -> &'static str {
        match self {
            DataType::Providers => "api:providers_data",
            DataType::Keys => "api:keys_data",
            DataType::Models => "api:models_data",
        }
    }

    /// `defaultEmptyData[dataType]`
    pub fn default_value(&self) -> Value {
        match self {
            DataType::Providers => json!([]),
            DataType::Keys => json!({}),
            DataType::Models => json!({ "object": "list", "data": [] }),
        }
    }

    fn idx(&self) -> usize {
        match self {
            DataType::Providers => 0,
            DataType::Keys => 1,
            DataType::Models => 2,
        }
    }

    fn shape_ok(&self, v: &Value) -> bool {
        match self {
            DataType::Providers => v.is_array(),
            DataType::Keys | DataType::Models => v.is_object(),
        }
    }
}

impl std::fmt::Display for DataType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

const REDIS_HASH_KEY: &str = "api:data";
const REDIS_MIGRATION_MARKER_FIELD: &str = "__legacy_migrated_v1";

static SNAPSHOT_NAME: Lazy<Regex> = Lazy::new(|| Regex::new(r"^keys-\d{8}T\d{6}\d{3}Z\.json$").expect("valid regex"));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Redis,
    Filesystem,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RedisLoadStatus {
    NotAttempted,
    Success,
    Empty,
    Unavailable,
    Cooldown,
    Error,
}

impl RedisLoadStatus {
    fn as_str(&self) -> &'static str {
        match self {
            RedisLoadStatus::NotAttempted => "not_attempted",
            RedisLoadStatus::Success => "success",
            RedisLoadStatus::Empty => "empty",
            RedisLoadStatus::Unavailable => "unavailable",
            RedisLoadStatus::Cooldown => "cooldown",
            RedisLoadStatus::Error => "error",
        }
    }
}

struct CacheEntry {
    value: Arc<Value>,
    ts: i64,
}

struct PendingWrite {
    data: String,
    file_path: PathBuf,
    /// Bumped on every update so a finished write only clears the entry it wrote.
    seq: u64,
}

type SharedLoad = Shared<BoxFuture<'static, Arc<Value>>>;

/// A synchronous, re-runnable change applied by [`DataManager::update_coalesced`].
/// It may run more than once (Redis WATCH retries), always on fresh data.
pub type SyncUpdater = Arc<dyn Fn(&mut Value) + Send + Sync>;

type CoalesceWaiter = tokio::sync::oneshot::Sender<Result<(), String>>;

#[derive(Default)]
struct CoalesceQueue {
    pending: Vec<(SyncUpdater, CoalesceWaiter)>,
    running: bool,
    max_retries: usize,
}

/// `DATA_UPDATE_COALESCE_WINDOW_MS` (default 0): how long a batch leader waits for
/// more updates before committing. 0 = pure group commit (no added latency: updates
/// that arrive while a commit runs form the next batch).
static COALESCE_WINDOW_MS: Lazy<u64> = Lazy::new(|| crate::support::env::finite_or("DATA_UPDATE_COALESCE_WINDOW_MS", 0.0).clamp(0.0, 1000.0) as u64);

/// Resets a coalescing queue if its leader task dies (panic / runtime shutdown).
struct LeaderGuard {
    inner: Arc<Inner>,
    dt: DataType,
    done: bool,
}

impl Drop for LeaderGuard {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        let mut q = self.inner.coalesce[self.dt.idx()].lock();
        q.running = false;
        for (_, tx) in q.pending.drain(..) {
            let _ = tx.send(Err("coalesced update leader stopped".into()));
        }
    }
}

fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "object",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) | Value::Object(_) => "object",
    }
}

fn pretty(v: &Value) -> String {
    serde_json::to_string_pretty(v).unwrap_or_else(|_| "null".into())
}

fn compact(v: &Value) -> String {
    serde_json::to_string(v).unwrap_or_else(|_| "null".into())
}

/// Parse stored data and check its top-level shape.
fn parse_data(dt: DataType, text: &str) -> Result<Value, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    if dt.shape_ok(&v) {
        Ok(v)
    } else {
        Err(format!("unexpected {} data shape ({})", dt, if v.is_null() { "null" } else { type_name(&v) }))
    }
}

struct Inner {
    cfg: DataManagerConfig,
    redis: Option<Arc<Redis>>,
    fs: FsIo,
    cache: Mutex<HashMap<DataType, CacheEntry>>,
    /// Per-type write generation, bumped (under the `cache` lock) by every write that
    /// sets the cache; a load only caches its result if no write happened meanwhile.
    write_gens: [AtomicU64; 3],
    coalesce: [Mutex<CoalesceQueue>; 3],
    in_flight: Mutex<HashMap<DataType, (u64, SharedLoad)>>,
    load_gen: AtomicU64,
    cooldown_until: Mutex<HashMap<DataType, i64>>,
    pending_backfill: Mutex<HashSet<DataType>>,
    backfill_lock: tokio::sync::Mutex<()>,
    fs_fallback_logged: Mutex<HashSet<DataType>>,
    pending_fs_writes: Mutex<HashMap<DataType, PendingWrite>>,
    pending_seq: AtomicU64,
    fs_write_locks: [tokio::sync::Mutex<()>; 3],
    update_locks: [tokio::sync::Mutex<()>; 3],
    last_models_mirror_signature: Mutex<Option<String>>,
    last_key_snapshot_at: AtomicI64,
}

/// The data manager (`export const dataManager` in the TS). Cheap to clone.
#[derive(Clone)]
pub struct DataManager {
    inner: Arc<Inner>,
}

static DATA_MANAGER: Lazy<DataManager> = Lazy::new(|| DataManager::new(DataManagerConfig::from_env(), db::redis()));

/// The process-wide data manager.
pub fn data_manager() -> &'static DataManager {
    &DATA_MANAGER
}

/// `isDataManagerReady()`: true without Redis, or once Redis is ready.
pub fn is_data_manager_ready() -> bool {
    data_manager().is_ready()
}

impl DataManager {
    /// Build a manager over `cfg`, using `redis` as primary store when given.
    pub fn new(cfg: DataManagerConfig, redis: Option<Arc<Redis>>) -> DataManager {
        tracing::info!("[DataManager] Data source preference set to: {}", cfg.source_preference.as_str());
        let inner = Arc::new(Inner {
            fs: FsIo::new(cfg.tmp_dir.clone()),
            cfg,
            redis,
            cache: Mutex::new(HashMap::new()),
            write_gens: Default::default(),
            coalesce: Default::default(),
            in_flight: Mutex::new(HashMap::new()),
            load_gen: AtomicU64::new(0),
            cooldown_until: Mutex::new(HashMap::new()),
            pending_backfill: Mutex::new(HashSet::new()),
            backfill_lock: tokio::sync::Mutex::new(()),
            fs_fallback_logged: Mutex::new(HashSet::new()),
            pending_fs_writes: Mutex::new(HashMap::new()),
            pending_seq: AtomicU64::new(0),
            fs_write_locks: Default::default(),
            update_locks: Default::default(),
            last_models_mirror_signature: Mutex::new(None),
            last_key_snapshot_at: AtomicI64::new(0),
        });
        match &inner.redis {
            Some(r) => {
                tracing::info!("DataManager initialized with Redis client ({}).", r.status().as_str());
                inner.attach_redis_ready_handler();
            }
            None => tracing::info!("DataManager initialized without Redis client (using filesystem only)."),
        }
        DataManager { inner }
    }

    /// Filesystem-only manager over explicit file paths (other settings from env).
    pub fn new_with_paths(providers_file: impl Into<PathBuf>, keys_file: impl Into<PathBuf>, models_file: impl Into<PathBuf>) -> DataManager {
        let cfg = DataManagerConfig::with_files(providers_file.into(), keys_file.into(), models_file.into());
        DataManager::new(cfg, None)
    }

    pub fn config(&self) -> &DataManagerConfig {
        &self.inner.cfg
    }

    pub fn is_ready(&self) -> bool {
        self.inner.redis.as_ref().map(|r| r.is_ready()).unwrap_or(true)
    }

    pub fn file_path(&self, dt: DataType) -> PathBuf {
        self.inner.file_path(dt).to_path_buf()
    }

    /// Synchronous file read (`readFile`), erroring when the file is missing.
    pub fn read_file(&self, path: &str) -> anyhow::Result<String> {
        let result = if !Path::new(path).exists() {
            Err(anyhow::anyhow!("File not found: {path}"))
        } else {
            std::fs::read_to_string(path).map_err(anyhow::Error::from)
        };
        if let Err(err) = &result {
            tracing::error!("Error reading file {path}: {err}");
        }
        result
    }

    /// Load a data type (cache -> preferred source -> fallback -> default). Never fails.
    /// The models of this machine's GPU are part of the providers and the models.
    pub async fn load(&self, dt: DataType) -> Arc<Value> {
        crate::local_models::overlay(dt, self.inner.load(dt).await)
    }

    /// What is stored, without this machine's own models: for code that writes it back.
    pub async fn load_stored(&self, dt: DataType) -> Arc<Value> {
        self.inner.load(dt).await
    }

    /// Persist a data type to Redis and the filesystem (debounced for keys/providers).
    pub async fn save(&self, dt: DataType, data: Value) -> anyhow::Result<()> {
        self.inner.save_inner(dt, data, true).await.map(|_| ())
    }

    /// Read-modify-write. With Redis ready: WATCH/MULTI with retries and backoff; after
    /// persistent contention (or without Redis) a per-type-locked load/update/save.
    /// The updater must not call `update_with_lock` for the same type (it would wait
    /// on itself on the filesystem path).
    pub async fn update_with_lock<F, Fut>(&self, dt: DataType, mut updater: F, max_retries: usize) -> anyhow::Result<Value>
    where
        F: FnMut(Value) -> Fut + Send,
        Fut: Future<Output = anyhow::Result<Value>> + Send,
    {
        let inner = &self.inner;
        let effective_max_retries = if dt == DataType::Providers { max_retries.max(8) } else { max_retries };

        if let Some(redis) = inner.redis_ready() {
            for attempt in 0..effective_max_retries {
                match inner.redis_update_attempt(&redis, dt, &mut updater).await {
                    Ok(Some(updated)) => {
                        inner.set_cache(dt, Arc::new(updated.clone()));
                        // Mirror the Redis update to the filesystem (written by the
                        // debounce timer, or right away for models).
                        inner.mirror_redis_update(dt, &updated);
                        return Ok(updated);
                    }
                    Ok(None) => {}
                    Err(AttemptError::Updater(err)) => return Err(err),
                    Err(AttemptError::Redis(err)) => {
                        if attempt + 1 == effective_max_retries {
                            tracing::warn!("[DataManager] Redis updateWithLock attempt {} failed for {dt}: {err:#}", attempt + 1);
                        }
                    }
                }
                if attempt + 1 < effective_max_retries {
                    let (base, jitter) = if dt == DataType::Providers {
                        let base = (20u64 << attempt.min(16)).min(250);
                        (base, rand::thread_rng().gen_range(0..25u64))
                    } else {
                        ((10 * (attempt as u64 + 1)).min(50), 0)
                    };
                    tokio::time::sleep(Duration::from_millis(base + jitter)).await;
                }
            }
            tracing::warn!("[DataManager] Falling back to filesystem update for {dt} after Redis contention.");
        }

        let _guard = inner.update_locks[dt.idx()].lock().await;
        let current = inner.load(dt).await;
        let mut updated = updater((*current).clone()).await?;
        if dt == DataType::Keys {
            updated = normalize_keys_schema(&updated, &now_iso()).0;
        }
        inner.save_inner(dt, updated.clone(), true).await?;
        Ok(updated)
    }

    /// Group commit: apply `op` together with every other update of `dt` that is
    /// queued while a commit is running, in one `update_with_lock` (one load / clone /
    /// serialize / write for the whole batch instead of one per call). Ops run in
    /// arrival order on the same data, so counters stay exact; the call returns once
    /// its batch is committed (the cache holds the result), like `update_with_lock`.
    pub async fn update_coalesced(&self, dt: DataType, op: SyncUpdater, max_retries: usize) -> anyhow::Result<()> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        let start_leader = {
            let mut q = self.inner.coalesce[dt.idx()].lock();
            q.pending.push((op, tx));
            q.max_retries = q.max_retries.max(max_retries);
            !std::mem::replace(&mut q.running, true)
        };
        if start_leader {
            let this = self.clone();
            tokio::spawn(async move { this.run_coalesced(dt).await });
        }
        match rx.await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(msg)) => Err(anyhow::anyhow!(msg)),
            Err(_) => Err(anyhow::anyhow!("coalesced update was dropped")),
        }
    }

    async fn run_coalesced(&self, dt: DataType) {
        let mut guard = LeaderGuard { inner: self.inner.clone(), dt, done: false };
        loop {
            if *COALESCE_WINDOW_MS > 0 {
                tokio::time::sleep(Duration::from_millis(*COALESCE_WINDOW_MS)).await;
            }
            let (batch, retries) = {
                let mut q = self.inner.coalesce[dt.idx()].lock();
                if q.pending.is_empty() {
                    q.running = false;
                    guard.done = true;
                    return;
                }
                (std::mem::take(&mut q.pending), std::mem::take(&mut q.max_retries))
            };
            let ops: Vec<SyncUpdater> = batch.iter().map(|(op, _)| op.clone()).collect();
            let result = self
                .update_with_lock(
                    dt,
                    |mut v| {
                        let applied = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            for op in &ops {
                                op(&mut v);
                            }
                        }));
                        async move {
                            match applied {
                                Ok(()) => Ok(v),
                                Err(_) => Err(anyhow::anyhow!("coalesced {dt} updater panicked")),
                            }
                        }
                    },
                    retries.max(1),
                )
                .await
                .map(|_| ())
                .map_err(|e| format!("{e:#}"));
            for (_, tx) in batch {
                let _ = tx.send(result.clone());
            }
        }
    }

    /// Wait (up to 10 s) until no coalesced update is queued or committing.
    pub async fn flush_coalesced_updates(&self) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        for dt in DataType::ALL {
            loop {
                let busy = {
                    let q = self.inner.coalesce[dt.idx()].lock();
                    q.running || !q.pending.is_empty()
                };
                if !busy || tokio::time::Instant::now() >= deadline {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        }
    }

    /// Write every debounced filesystem write now (call on shutdown).
    pub async fn flush_pending_writes(&self) {
        for dt in DataType::ALL {
            self.inner.flush_pending(dt).await;
        }
    }

    /// One-time move of legacy `api:*_data` keys into the `api:data` hash.
    pub async fn run_startup_redis_migration(&self) {
        self.inner.run_startup_redis_migration().await
    }

    pub async fn sync_keys_between_redis_and_filesystem(&self) {
        self.inner.sync_keys_between_redis_and_filesystem().await
    }

    pub async fn sync_providers_between_redis_and_filesystem(&self) {
        self.inner.sync_providers_between_redis_and_filesystem().await
    }

    /// Wait (up to 20s) for Redis, then push data that was loaded from the filesystem
    /// while Redis was down.
    pub async fn wait_for_redis_ready_and_backfill(&self) {
        let Some(redis) = self.inner.redis.clone() else { return };
        match redis.wait_ready(Duration::from_secs(20)).await {
            Ok(()) => self.inner.backfill_pending_to_redis("explicit-wait").await,
            Err(err) => tracing::warn!("[DataManager] Redis not ready for backfill: {err}"),
        }
    }
}

enum AttemptError {
    Redis(anyhow::Error),
    Updater(anyhow::Error),
}

impl Inner {
    fn file_path(&self, dt: DataType) -> &Path {
        match dt {
            DataType::Providers => &self.cfg.providers_file,
            DataType::Keys => &self.cfg.keys_file,
            DataType::Models => &self.cfg.models_file,
        }
    }

    fn fs_sync_interval_ms(&self, dt: DataType) -> u64 {
        match dt {
            DataType::Keys => self.cfg.keys_fs_sync_interval_ms,
            DataType::Providers => self.cfg.providers_fs_sync_interval_ms,
            DataType::Models => 0,
        }
    }

    fn redis_ready(&self) -> Option<Arc<Redis>> {
        self.redis.as_ref().filter(|r| r.is_ready()).cloned()
    }

    /// Cache the result of a write (bumps the write generation).
    fn set_cache(&self, dt: DataType, value: Arc<Value>) {
        let mut cache = self.cache.lock();
        self.write_gens[dt.idx()].fetch_add(1, Ordering::SeqCst);
        cache.insert(dt, CacheEntry { value, ts: now_ms() });
    }

    pub(crate) fn write_generation(&self, dt: DataType) -> u64 {
        self.write_gens[dt.idx()].load(Ordering::SeqCst)
    }

    /// Cache the result of a read that started at write generation `gen`. When a
    /// write happened since, the read may predate it: the cached (written) value is
    /// returned instead and the cache is left alone.
    pub(crate) fn set_cache_from_load(&self, dt: DataType, value: Arc<Value>, gen: u64) -> Arc<Value> {
        let mut cache = self.cache.lock();
        if self.write_gens[dt.idx()].load(Ordering::SeqCst) != gen {
            if let Some(entry) = cache.get(&dt) {
                return entry.value.clone();
            }
            return value;
        }
        cache.insert(dt, CacheEntry { value: value.clone(), ts: now_ms() });
        value
    }

    /// `HSETNX` the data type into the Redis hash (write-back of data read from the
    /// filesystem: it must never replace data Redis already has).
    async fn backfill_redis_if_absent(&self, dt: DataType, data: &Value) {
        let Some(redis) = self.redis_ready() else { return };
        if dt == DataType::Providers && data.as_array().map(|a| a.is_empty()).unwrap_or(false) {
            tracing::warn!("[DataManager] Skipping Redis backfill for providers because data array is empty.");
            return;
        }
        let args = [REDIS_HASH_KEY.to_string(), dt.redis_field().to_string(), compact(data)];
        match redis.send_command("HSETNX", &args).await {
            Ok(redis::Value::Int(1)) => {
                let _ = redis.del(&[dt.legacy_key()]).await;
                tracing::info!("[DataManager] Redis backfill saved for: {dt}");
            }
            Ok(_) => tracing::info!("[DataManager] Redis already has {dt}; filesystem copy not written back."),
            Err(err) => tracing::error!("[DataManager] Redis backfill failed for {dt}: {err:#}"),
        }
    }

    fn fresh_cached(&self, dt: DataType) -> Option<Arc<Value>> {
        let cache = self.cache.lock();
        let entry = cache.get(&dt)?;
        if ((now_ms() - entry.ts) as f64) < self.cfg.cache_ttl_ms as f64 {
            Some(entry.value.clone())
        } else {
            None
        }
    }

    fn attach_redis_ready_handler(self: &Arc<Self>) {
        let Some(redis) = self.redis.clone() else { return };
        let Ok(handle) = tokio::runtime::Handle::try_current() else { return };
        let weak = Arc::downgrade(self);
        handle.spawn(async move {
            loop {
                if redis.wait_ready(Duration::from_secs(20)).await.is_ok() {
                    break;
                }
                if weak.strong_count() == 0 {
                    return;
                }
            }
            tracing::info!("DataManager: Redis client ready.");
            if let Some(this) = weak.upgrade() {
                this.backfill_pending_to_redis("ready-event").await;
            }
        });
    }

    // ----------------------------------------------------------------- filesystem

    /// Read a managed file, seeing a pending debounced write first.
    async fn read_managed_text(&self, dt: DataType) -> io::Result<String> {
        if let Some(p) = self.pending_fs_writes.lock().get(&dt) {
            return Ok(p.data.clone());
        }
        tokio::fs::read_to_string(self.file_path(dt)).await
    }

    async fn read_text_at(&self, path: &Path) -> io::Result<String> {
        for dt in DataType::ALL {
            if self.file_path(dt) == path {
                return self.read_managed_text(dt).await;
            }
        }
        tokio::fs::read_to_string(path).await
    }

    /// Write a managed file now, superseding any pending debounced write. The pending
    /// entry stays readable until the file is in place, and is only dropped if no newer
    /// save replaced it meanwhile.
    async fn write_managed(&self, dt: DataType, contents: &str) -> io::Result<()> {
        let _g = self.fs_write_locks[dt.idx()].lock().await;
        let seq_before = self.pending_fs_writes.lock().get(&dt).map(|p| p.seq);
        let result = self.fs.write_file_atomic(self.file_path(dt), contents).await;
        if result.is_ok() && seq_before.is_some() {
            let mut pending = self.pending_fs_writes.lock();
            if pending.get(&dt).map(|p| p.seq) == seq_before {
                pending.remove(&dt);
            }
        }
        result
    }

    /// Write the pending debounced data for `dt`, if any. Reads keep seeing the pending
    /// data until the rename is done; a save that arrived during the write gets a new
    /// timer instead of being dropped.
    async fn flush_pending(self: &Arc<Self>, dt: DataType) {
        let _g = self.fs_write_locks[dt.idx()].lock().await;
        let Some((seq, data, file_path)) =
            self.pending_fs_writes.lock().get(&dt).map(|p| (p.seq, p.data.clone(), p.file_path.clone()))
        else {
            return;
        };
        if let Err(err) = self.fs.write_file_atomic(&file_path, &data).await {
            tracing::error!("[DataManager] Failed writing {dt} to filesystem mirror (delayed): {err}");
        }
        let newer = {
            let mut pending = self.pending_fs_writes.lock();
            if pending.get(&dt).map(|p| p.seq) == Some(seq) {
                pending.remove(&dt);
                false
            } else {
                pending.contains_key(&dt)
            }
        };
        if newer {
            self.schedule_flush(dt);
        }
    }

    fn schedule_flush(self: &Arc<Self>, dt: DataType) {
        let interval = self.fs_sync_interval_ms(dt).max(1);
        let this = self.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(interval)).await;
            this.flush_pending(dt).await;
        });
    }

    /// `getCachedOrFilesystem`
    async fn get_cached_or_filesystem(&self, dt: DataType) -> Option<Value> {
        if let Some(e) = self.cache.lock().get(&dt) {
            return Some((*e.value).clone());
        }
        match self.read_managed_text(dt).await {
            Ok(text) => match parse_data(dt, &text) {
                Ok(v) => Some(v),
                Err(err) => {
                    tracing::error!("[DataManager] Failed reading {dt} from filesystem for Redis backfill: {err}");
                    None
                }
            },
            Err(err) if err.kind() == io::ErrorKind::NotFound => None,
            Err(err) => {
                tracing::error!("[DataManager] Failed reading {dt} from filesystem for Redis backfill: {err}");
                None
            }
        }
    }

    // ------------------------------------------------------------ key preservation

    async fn read_keys_json_file(&self, path: &Path, label: &str) -> Value {
        let err: String = match self.read_text_at(path).await {
            Ok(raw) => {
                let raw = if raw.is_empty() { "{}".to_string() } else { raw };
                match parse_data(DataType::Keys, &raw) {
                    Ok(v) => return normalize_keys_schema(&v, &now_iso()).0,
                    Err(e) => e,
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => return json!({}),
            Err(e) => e.to_string(),
        };
        self.fs.backup_invalid_keys_json(path, &err).await;
        tracing::error!(
            "[DataManager] Failed reading {label} keys from {}. Treating it as empty for preservation merge.",
            path.display()
        );
        json!({})
    }

    async fn read_preserved_keys(&self) -> Value {
        self.read_keys_json_file(&self.cfg.key_preservation_mirror, "preserved mirror").await
    }

    async fn prune_key_snapshots(&self) {
        let max = self.cfg.key_snapshot_max_files;
        if max == 0 {
            return;
        }
        let mut rd = match tokio::fs::read_dir(&self.cfg.key_snapshot_dir).await {
            Ok(rd) => rd,
            Err(err) => {
                if err.kind() != io::ErrorKind::NotFound {
                    tracing::warn!("[DataManager] Failed pruning key preservation snapshots: {err}");
                }
                return;
            }
        };
        let mut names = Vec::new();
        loop {
            match rd.next_entry().await {
                Ok(Some(entry)) => {
                    let is_file = entry.file_type().await.map(|t| t.is_file()).unwrap_or(false);
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if is_file && SNAPSHOT_NAME.is_match(&name) {
                        names.push(name);
                    }
                }
                Ok(None) => break,
                Err(err) => {
                    tracing::warn!("[DataManager] Failed pruning key preservation snapshots: {err}");
                    return;
                }
            }
        }
        names.sort();
        names.reverse();
        for name in names.into_iter().skip(max) {
            let _ = tokio::fs::remove_file(self.cfg.key_snapshot_dir.join(name)).await;
        }
    }

    async fn write_key_preservation_snapshot_if_needed(&self, keys: &Value, reason: &str, force: bool) {
        let interval = self.cfg.key_snapshot_interval_ms as i64;
        if interval <= 0 && !force {
            return;
        }
        let now = now_ms();
        if !force && now - self.last_key_snapshot_at.load(Ordering::Relaxed) < interval {
            return;
        }
        let result: io::Result<PathBuf> = async {
            tokio::fs::create_dir_all(&self.cfg.key_snapshot_dir).await?;
            let ts = iso_from_ms(now).replace(['-', ':', '.'], "");
            let path = self.cfg.key_snapshot_dir.join(format!("keys-{ts}.json"));
            self.fs.write_file_atomic(&path, &pretty(keys)).await?;
            Ok(path)
        }
        .await;
        match result {
            Ok(path) => {
                self.last_key_snapshot_at.store(now, Ordering::Relaxed);
                self.prune_key_snapshots().await;
                tracing::info!("[DataManager] Wrote key preservation snapshot ({reason}) to {}.", path.display());
            }
            Err(err) => tracing::error!("[DataManager] Failed writing key preservation snapshot: {err}"),
        }
    }

    /// Normalize, restore keys missing compared to keys.json / the preservation mirror
    /// (unless destructive sync is allowed), refresh the mirror and maybe snapshot.
    async fn prepare_keys_for_write(&self, keys: Value, reason: &str) -> Value {
        let now = now_iso();
        let mut merged = normalize_keys_schema(&keys, &now).0;
        let input_count = count_keys(&merged);

        if !self.cfg.allow_destructive_key_sync {
            let (filesystem_keys, preserved_keys) =
                tokio::join!(self.read_keys_json_file(&self.cfg.keys_file, "filesystem"), self.read_preserved_keys());
            let missing_fs = find_missing_keys(&merged, &filesystem_keys);
            let missing_preserved = find_missing_keys(&merged, &preserved_keys);
            if !missing_fs.is_empty() {
                tracing::warn!(
                    "[DataManager] Key preservation restored {} from filesystem during {reason}.",
                    describe_key_set(&missing_fs)
                );
                merged = merge_keys_data(&merged, &filesystem_keys, &now);
            }
            if !missing_preserved.is_empty() {
                tracing::warn!(
                    "[DataManager] Key preservation restored {} from preservation mirror during {reason}.",
                    describe_key_set(&missing_preserved)
                );
                merged = merge_keys_data(&merged, &preserved_keys, &now);
            }
        }

        let mirror: io::Result<()> = async {
            tokio::fs::create_dir_all(&self.cfg.key_preservation_dir).await?;
            if let Some(parent) = self.cfg.key_preservation_mirror.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            self.fs.write_file_atomic(&self.cfg.key_preservation_mirror, &pretty(&merged)).await
        }
        .await;
        if let Err(err) = mirror {
            tracing::error!("[DataManager] Failed writing key preservation mirror: {err}");
        }

        let force = input_count < count_keys(&merged);
        self.write_key_preservation_snapshot_if_needed(&merged, reason, force).await;
        merged
    }

    // ------------------------------------------------------------------- redis

    async fn save_to_redis_only(&self, dt: DataType, data: &Value) {
        let Some(redis) = self.redis_ready() else { return };
        if dt == DataType::Providers && data.as_array().map(|a| a.is_empty()).unwrap_or(false) {
            tracing::warn!("[DataManager] Skipping Redis backfill for providers because data array is empty.");
            return;
        }
        let result = async {
            redis.hset(REDIS_HASH_KEY, dt.redis_field(), &compact(data)).await?;
            redis.del(&[dt.legacy_key()]).await?;
            anyhow::Ok(())
        }
        .await;
        match result {
            Ok(()) => tracing::info!("[DataManager] Redis backfill saved for: {dt}"),
            Err(err) => tracing::error!("[DataManager] Redis backfill failed for {dt}: {err:#}"),
        }
    }

    async fn backfill_pending_to_redis(self: &Arc<Self>, reason: &str) {
        if self.redis_ready().is_none() {
            return;
        }
        let _g = self.backfill_lock.lock().await;
        let (targets, names): (Vec<DataType>, Vec<&str>) = {
            let pending = self.pending_backfill.lock();
            let names = pending.iter().filter(|t| matches!(t, DataType::Models | DataType::Providers)).map(|t| t.as_str()).collect();
            let targets = [DataType::Models, DataType::Providers].into_iter().filter(|t| pending.contains(t)).collect();
            (targets, names)
        };
        if targets.is_empty() {
            return;
        }
        tracing::info!("[DataManager] Redis ready; backfilling pending data ({}) [{reason}]...", names.join(", "));

        if targets.contains(&DataType::Models) {
            let gen = self.write_generation(DataType::Models);
            match self.get_cached_or_filesystem(DataType::Models).await {
                Some(models) => {
                    self.sync_models_mirror_if_needed(&models, Source::Filesystem).await;
                    self.set_cache_from_load(DataType::Models, Arc::new(models), gen);
                }
                None => tracing::warn!("[DataManager] No models data available for Redis backfill."),
            }
            self.pending_backfill.lock().remove(&DataType::Models);
        }
        if targets.contains(&DataType::Providers) {
            let gen = self.write_generation(DataType::Providers);
            match self.get_cached_or_filesystem(DataType::Providers).await {
                Some(providers) => {
                    self.save_to_redis_only(DataType::Providers, &providers).await;
                    self.set_cache_from_load(DataType::Providers, Arc::new(providers), gen);
                }
                None => tracing::warn!("[DataManager] No providers data available for Redis backfill."),
            }
            self.pending_backfill.lock().remove(&DataType::Providers);
        }
    }

    async fn sync_models_mirror_if_needed(&self, models: &Value, source: Source) {
        let signature = compact(models);
        if signature.is_empty() || self.last_models_mirror_signature.lock().as_deref() == Some(signature.as_str()) {
            return;
        }
        match source {
            Source::Redis => {
                if let Err(err) = self.write_managed(DataType::Models, &pretty(models)).await {
                    tracing::error!("[DataManager] Failed syncing models from Redis to filesystem: {err}");
                    return;
                }
            }
            Source::Filesystem => {
                let Some(redis) = self.redis_ready() else { return };
                let result = async {
                    redis.hset(REDIS_HASH_KEY, DataType::Models.redis_field(), &signature).await?;
                    redis.del(&[DataType::Models.legacy_key()]).await?;
                    anyhow::Ok(())
                }
                .await;
                if let Err(err) = result {
                    tracing::error!("[DataManager] Failed syncing models from filesystem to Redis: {err:#}");
                    return;
                }
            }
        }
        *self.last_models_mirror_signature.lock() = Some(signature);
    }

    /// Read a data type from Redis (hash field, then legacy key), parsed. None when
    /// missing; Err on Redis/parse failures.
    async fn read_redis_data(&self, redis: &Redis, dt: DataType) -> anyhow::Result<Option<Value>> {
        let raw = match redis.hget(REDIS_HASH_KEY, dt.redis_field()).await?.filter(|s| !s.is_empty()) {
            Some(raw) => Some(raw),
            None => redis.get(dt.legacy_key()).await?.filter(|s| !s.is_empty()),
        };
        match raw {
            Some(raw) => Ok(Some(parse_data(dt, &raw).map_err(anyhow::Error::msg)?)),
            None => Ok(None),
        }
    }

    async fn run_startup_redis_migration(&self) {
        let Some(redis) = self.redis_ready() else {
            tracing::info!("[DataManager] Skipping startup Redis migration: Redis client not ready.");
            return;
        };
        let result = async {
            if redis.hget(REDIS_HASH_KEY, REDIS_MIGRATION_MARKER_FIELD).await?.as_deref() == Some("1") {
                tracing::info!("[DataManager] Startup Redis migration already completed.");
                return anyhow::Ok(());
            }
            let mut migrated = 0;
            let mut cleaned = 0;
            for dt in DataType::ALL {
                let existing = redis.hget(REDIS_HASH_KEY, dt.redis_field()).await?.filter(|s| !s.is_empty());
                if existing.is_none() {
                    if let Some(legacy) = redis.get(dt.legacy_key()).await?.filter(|s| !s.is_empty()) {
                        redis.hset(REDIS_HASH_KEY, dt.redis_field(), &legacy).await?;
                        migrated += 1;
                    }
                }
                let deleted = redis.del(&[dt.legacy_key()]).await?;
                if deleted > 0 {
                    cleaned += deleted;
                }
            }
            redis.hset(REDIS_HASH_KEY, REDIS_MIGRATION_MARKER_FIELD, "1").await?;
            tracing::info!("[DataManager] Startup Redis migration complete. Migrated: {migrated}, legacy keys removed: {cleaned}.");
            Ok(())
        }
        .await;
        if let Err(err) = result {
            tracing::error!("[DataManager] Startup Redis migration failed: {err:#}");
        }
    }

    // -------------------------------------------------------------------- sync

    async fn sync_keys_between_redis_and_filesystem(&self) {
        let file_path = self.cfg.keys_file.clone();
        let now = now_iso();

        let mut fs_keys = json!({});
        let mut fs_invalid = false;
        match self.read_managed_text(DataType::Keys).await {
            Ok(raw) => {
                let raw = if raw.is_empty() { "{}".to_string() } else { raw };
                match parse_data(DataType::Keys, &raw) {
                    Ok(v) => fs_keys = v,
                    Err(err) => {
                        self.fs.backup_invalid_keys_json(&file_path, &err).await;
                        fs_invalid = true;
                    }
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => {
                self.fs.backup_invalid_keys_json(&file_path, &err).await;
                fs_invalid = true;
            }
        }

        let mut redis_keys = json!({});
        if let Some(redis) = self.redis_ready() {
            match self.read_redis_data(&redis, DataType::Keys).await {
                Ok(Some(v)) => redis_keys = v,
                Ok(None) => {}
                Err(err) => tracing::error!("[DataManager] Failed reading keys from Redis for sync: {err:#}"),
            }
        }

        let has_redis = count_keys(&redis_keys) > 0;
        let has_fs = count_keys(&fs_keys) > 0;
        let preserved = self.read_preserved_keys().await;
        let has_preserved = count_keys(&preserved) > 0;

        if !has_redis && !has_fs && !has_preserved {
            tracing::warn!("[DataManager] Keys sync skipped: filesystem, Redis, and preservation mirror are empty.");
            return;
        }
        if fs_invalid && !has_redis && !has_preserved {
            tracing::warn!("[DataManager] Keys sync skipped: filesystem keys are invalid and Redis/preservation mirror have no keys.");
            return;
        }

        let norm = |v: &Value| normalize_keys_schema(v, &now).0;
        let fs_usable = has_fs && !fs_invalid;
        let mut merged = if self.cfg.allow_destructive_key_sync {
            if self.cfg.prefer_redis() && has_redis {
                norm(&redis_keys)
            } else if !self.cfg.prefer_redis() && fs_usable {
                norm(&fs_keys)
            } else if has_redis {
                norm(&redis_keys)
            } else if fs_usable {
                norm(&fs_keys)
            } else {
                norm(&preserved)
            }
        } else if has_redis && fs_usable {
            merge_keys_data(&redis_keys, &fs_keys, &now)
        } else if has_redis {
            norm(&redis_keys)
        } else if fs_usable {
            norm(&fs_keys)
        } else {
            norm(&preserved)
        };

        if has_preserved && !self.cfg.allow_destructive_key_sync {
            merged = merge_keys_data(&merged, &preserved, &now);
        }

        let merged = self.prepare_keys_for_write(merged, "redis-filesystem-sync").await;

        if let Err(err) = self.write_managed(DataType::Keys, &pretty(&merged)).await {
            tracing::error!("[DataManager] Failed writing merged keys to filesystem: {err}");
        }
        if let Some(redis) = self.redis_ready() {
            let result = async {
                redis.hset(REDIS_HASH_KEY, DataType::Keys.redis_field(), &compact(&merged)).await?;
                redis.del(&[DataType::Keys.legacy_key()]).await?;
                anyhow::Ok(())
            }
            .await;
            if let Err(err) = result {
                tracing::error!("[DataManager] Failed writing merged keys to Redis: {err:#}");
            }
        }
        let total = count_keys(&merged);
        self.set_cache(DataType::Keys, Arc::new(merged));
        tracing::info!("[DataManager] Keys sync complete. Total keys: {total}");
    }

    async fn sync_providers_between_redis_and_filesystem(&self) {
        let mut fs_providers = json!([]);
        match self.read_managed_text(DataType::Providers).await {
            Ok(raw) => {
                let raw = if raw.is_empty() { "[]".to_string() } else { raw };
                match parse_data(DataType::Providers, &raw) {
                    Ok(v) => fs_providers = v,
                    Err(err) => tracing::error!("[DataManager] Failed reading providers from filesystem for sync: {err}"),
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => tracing::error!("[DataManager] Failed reading providers from filesystem for sync: {err}"),
        }

        let mut redis_providers = json!([]);
        if let Some(redis) = self.redis_ready() {
            match self.read_redis_data(&redis, DataType::Providers).await {
                Ok(Some(v)) => redis_providers = v,
                Ok(None) => {}
                Err(err) => tracing::error!("[DataManager] Failed reading providers from Redis for sync: {err:#}"),
            }
        }

        let merged = Value::Array(merge_providers_data(&redis_providers, &fs_providers, self.cfg.prefer_redis()));
        let total = merged.as_array().map(|a| a.len()).unwrap_or(0);
        if total == 0 {
            // Same guard as `save`: never replace providers with an empty list.
            tracing::warn!("[DataManager] Providers sync found no providers in Redis or on disk; nothing written.");
            return;
        }

        if let Err(err) = self.write_managed(DataType::Providers, &pretty(&merged)).await {
            tracing::error!("[DataManager] Failed writing merged providers to filesystem: {err}");
        }
        if let Some(redis) = self.redis_ready() {
            let result = async {
                redis.hset(REDIS_HASH_KEY, DataType::Providers.redis_field(), &compact(&merged)).await?;
                redis.del(&[DataType::Providers.legacy_key()]).await?;
                anyhow::Ok(())
            }
            .await;
            if let Err(err) = result {
                tracing::error!("[DataManager] Failed writing merged providers to Redis: {err:#}");
            }
        }
        self.set_cache(DataType::Providers, Arc::new(merged));
        tracing::info!("[DataManager] Providers sync complete. Total providers: {total}");
    }

    // -------------------------------------------------------------------- load

    async fn load(self: &Arc<Self>, dt: DataType) -> Arc<Value> {
        if let Some(v) = self.fresh_cached(dt) {
            return v;
        }
        let fut = {
            let mut map = self.in_flight.lock();
            if let Some((_, f)) = map.get(&dt) {
                f.clone()
            } else {
                let gen = self.load_gen.fetch_add(1, Ordering::Relaxed) + 1;
                let this = self.clone();
                // Run the load as its own task so it completes (and clears the in-flight
                // slot) even if every caller is cancelled.
                let handle = tokio::spawn(async move {
                    let v = this.do_load(dt).await;
                    let mut map = this.in_flight.lock();
                    if map.get(&dt).map(|(g, _)| *g == gen).unwrap_or(false) {
                        map.remove(&dt);
                    }
                    v
                });
                let shared: SharedLoad = async move {
                    match handle.await {
                        Ok(v) => v,
                        Err(err) => {
                            tracing::error!("[DataManager] Load task for {dt} failed: {err}");
                            Arc::new(dt.default_value())
                        }
                    }
                }
                .boxed()
                .shared();
                map.insert(dt, (gen, shared.clone()));
                shared
            }
        };
        fut.await
    }

    async fn load_from_redis(&self, dt: DataType, status: &mut RedisLoadStatus) -> Option<Value> {
        let Some(redis) = self.redis_ready() else {
            *status = RedisLoadStatus::Unavailable;
            if !self.fs_fallback_logged.lock().contains(&dt) {
                tracing::info!("DataManager: Redis not ready, cannot load {dt} from Redis.");
            }
            return None;
        };
        let cooldown = self.cooldown_until.lock().get(&dt).copied().unwrap_or(0);
        if cooldown > now_ms() {
            *status = RedisLoadStatus::Cooldown;
            return None;
        }

        let timeout = self.cfg.redis_read_timeout(dt == DataType::Keys);
        let result: anyhow::Result<Option<Value>> = async {
            let hash = tokio::time::timeout(timeout, redis.hget(REDIS_HASH_KEY, dt.redis_field()))
                .await
                .map_err(|_| anyhow::anyhow!("[DataManager] Redis HGET timed out for {dt}"))??;
            if let Some(raw) = hash.filter(|s| !s.is_empty()) {
                self.cooldown_until.lock().remove(&dt);
                *status = RedisLoadStatus::Success;
                tracing::info!("[DataManager] Data loaded successfully from Redis for: {dt}");
                return Ok(Some(parse_data(dt, &raw).map_err(anyhow::Error::msg)?));
            }
            let legacy = tokio::time::timeout(timeout, redis.get(dt.legacy_key()))
                .await
                .map_err(|_| anyhow::anyhow!("[DataManager] Redis legacy GET timed out for {dt}"))??;
            if let Some(raw) = legacy.filter(|s| !s.is_empty()) {
                self.cooldown_until.lock().remove(&dt);
                *status = RedisLoadStatus::Success;
                tracing::info!("[DataManager] Legacy Redis key found for {dt}; migrating to hash namespace.");
                redis.hset(REDIS_HASH_KEY, dt.redis_field(), &raw).await?;
                redis.del(&[dt.legacy_key()]).await?;
                return Ok(Some(parse_data(dt, &raw).map_err(anyhow::Error::msg)?));
            }
            *status = RedisLoadStatus::Empty;
            tracing::info!("[DataManager] No data found in Redis for: {dt}");
            Ok(None)
        }
        .await;

        match result {
            Ok(v) => v,
            Err(err) => {
                *status = RedisLoadStatus::Error;
                if self.cfg.redis_failure_cooldown_ms > 0 {
                    self.cooldown_until.lock().insert(dt, now_ms() + self.cfg.redis_failure_cooldown_ms as i64);
                }
                tracing::error!("[DataManager] Error loading/parsing from Redis for {dt}. Error: {err:#}");
                None
            }
        }
    }

    async fn load_from_filesystem(&self, dt: DataType) -> Option<Value> {
        {
            let mut logged = self.fs_fallback_logged.lock();
            if !logged.contains(&dt) && (self.redis_ready().is_none() || !self.cfg.prefer_redis()) {
                tracing::info!("DataManager: Loading {dt} from filesystem.");
                logged.insert(dt);
            }
        }
        let path = self.file_path(dt);
        let err: String = match self.read_managed_text(dt).await {
            Ok(text) => match parse_data(dt, &text) {
                Ok(v) => {
                    tracing::info!("[DataManager] Data loaded successfully from Filesystem for: {dt}");
                    return Some(v);
                }
                Err(e) => e,
            },
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                tracing::warn!("[DataManager] File not found: {}. Cannot load {dt} from filesystem.", path.display());
                return None;
            }
            Err(e) => e.to_string(),
        };
        if dt == DataType::Keys {
            self.fs.backup_invalid_keys_json(path, &err).await;
        } else {
            tracing::error!("[DataManager] Error loading/parsing file {}. Error: {err}", path.display());
        }
        None
    }

    async fn do_load(self: &Arc<Self>, dt: DataType) -> Arc<Value> {
        let gen = self.write_generation(dt);
        let mut status = RedisLoadStatus::NotAttempted;
        let mut loaded: Option<Value>;
        let mut source: Option<Source> = None;
        let mut from_fallback = false;

        if self.cfg.prefer_redis() {
            loaded = self.load_from_redis(dt, &mut status).await;
            if loaded.is_some() {
                source = Some(Source::Redis);
            } else {
                tracing::info!("[DataManager] Redis preferred, but failed/empty for {dt}. Trying filesystem.");
                loaded = self.load_from_filesystem(dt).await;
                if loaded.is_some() {
                    from_fallback = true;
                    source = Some(Source::Filesystem);
                }
            }
        } else {
            loaded = self.load_from_filesystem(dt).await;
            if loaded.is_some() {
                source = Some(Source::Filesystem);
            } else {
                tracing::info!("[DataManager] Filesystem preferred, but failed/empty for {dt}. Trying Redis.");
                loaded = self.load_from_redis(dt, &mut status).await;
                if loaded.is_some() {
                    from_fallback = true;
                    source = Some(Source::Redis);
                }
            }
        }

        if let Some(mut data) = loaded {
            // Redis is preferred but its copy couldn't be read (down, timed out,
            // cooling down): the file is a fallback and Redis may hold newer data.
            let redis_may_be_newer = self.cfg.prefer_redis() && status != RedisLoadStatus::Empty;
            if dt == DataType::Keys {
                let (normalized, changed) = normalize_keys_schema(&data, &now_iso());
                if changed {
                    data = normalized;
                    // Persist the migrated schema only when the data came from Redis
                    // (the file copy is refreshed by that save). Data read from the
                    // file is never written back to the file: a save that landed after
                    // the read would be overwritten. Loads re-apply the normalization
                    // and the next real save persists it.
                    if source == Some(Source::Redis) && self.write_generation(dt) == gen {
                        match self.save_inner(DataType::Keys, data.clone(), false).await {
                            Ok(Some(saved)) => data = saved,
                            Ok(None) => {}
                            Err(err) => tracing::error!("[DataManager] Failed persisting migrated keys schema: {err:#}"),
                        }
                    }
                }
            }

            if dt == DataType::Models {
                if let Some(src) = source {
                    if !(src == Source::Filesystem && redis_may_be_newer) {
                        self.sync_models_mirror_if_needed(&data, src).await;
                    }
                }
            }

            if from_fallback {
                let can_sync = dt != DataType::Keys || !self.cfg.prefer_redis() || status == RedisLoadStatus::Empty;
                if !can_sync {
                    tracing::warn!(
                        "[DataManager] Data for {dt} loaded from filesystem fallback after Redis {}; skipping Redis write-back to avoid overwriting newer live data.",
                        status.as_str()
                    );
                } else if source == Some(Source::Filesystem) {
                    // Write file data back to Redis only (never to the file it came
                    // from), and only into an empty Redis slot.
                    if self.cfg.prefer_redis() && self.redis_ready().is_none() {
                        self.pending_backfill.lock().insert(dt);
                    } else {
                        tracing::info!("[DataManager] Data for {dt} loaded from fallback. Attempting to save back to synchronize sources.");
                        let this = self.clone();
                        let copy = data.clone();
                        tokio::spawn(async move {
                            if this.write_generation(dt) == gen {
                                this.backfill_redis_if_absent(dt, &copy).await;
                            }
                        });
                    }
                } else {
                    tracing::info!("[DataManager] Data for {dt} loaded from fallback. Attempting to save back to synchronize sources.");
                    let this = self.clone();
                    let copy = data.clone();
                    tokio::spawn(async move {
                        if this.write_generation(dt) != gen {
                            return;
                        }
                        if let Err(err) = this.save_inner(dt, copy, false).await {
                            tracing::error!("[DataManager] Asynchronous save after fallback for {dt} failed: {err:#}");
                        }
                    });
                }
            }

            return self.set_cache_from_load(dt, Arc::new(data), gen);
        }

        tracing::warn!(
            "[DataManager] Data for {dt} not found in {} or fallback source. Using/creating default.",
            self.cfg.source_preference.as_str()
        );
        let default = dt.default_value();
        if self.write_generation(dt) == gen {
            if let Err(err) = self.save_inner(dt, default.clone(), false).await {
                tracing::error!("[DataManager] CRITICAL: Failed to save default value for {dt} during initial load. Error: {err:#}");
            }
        }
        self.set_cache_from_load(dt, Arc::new(default), gen)
    }

    // -------------------------------------------------------------------- save

    /// Filesystem mirror write (debounced for keys/providers). Returns the data as
    /// written (keys go through preservation first).
    async fn save_to_filesystem_only(self: &Arc<Self>, dt: DataType, data: Value, keys_already_preserved: bool) -> Value {
        if dt == DataType::Providers && data.as_array().map(|a| a.is_empty()).unwrap_or(false) {
            tracing::error!(
                "[DataManager] Refusing to save providers.json because data array is empty. Aborting save to prevent destruction."
            );
            return data;
        }
        let data = if dt == DataType::Keys && !keys_already_preserved {
            self.prepare_keys_for_write(data, "filesystem-only-save").await
        } else {
            data
        };
        if !(data.is_object() || data.is_array()) {
            tracing::error!(
                "[DataManager] Error stringifying data for {dt} (filesystem mirror). Aborting save. Error: Invalid data type for {dt}: {}",
                type_name(&data)
            );
            return data;
        }
        if self.fs_sync_interval_ms(dt) > 0 {
            self.stage_pending_write(dt, pretty(&data));
            return data;
        }
        if let Err(err) = self.write_managed(dt, &pretty(&data)).await {
            tracing::error!("[DataManager] Failed writing {dt} to filesystem mirror: {err}");
        }
        data
    }

    /// Record `contents` as the pending write for `dt` (synchronously, so the order of
    /// calls is the order of data) and make sure a flush is scheduled.
    fn stage_pending_write(self: &Arc<Self>, dt: DataType, contents: String) {
        let file_path = self.file_path(dt).to_path_buf();
        let seq = self.pending_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let mut pending = self.pending_fs_writes.lock();
        if let Some(p) = pending.get_mut(&dt) {
            // Keep the scheduled flush time so steady traffic can't postpone writes forever.
            p.data = contents;
            p.file_path = file_path;
            p.seq = seq;
            return;
        }
        pending.insert(dt, PendingWrite { data: contents, file_path, seq });
        drop(pending);
        self.schedule_flush(dt);
    }

    /// Filesystem mirror of a committed Redis update: staged synchronously so mirrors
    /// of consecutive updates can't land out of order.
    fn mirror_redis_update(self: &Arc<Self>, dt: DataType, data: &Value) {
        if dt == DataType::Providers && data.as_array().map(|a| a.is_empty()).unwrap_or(false) {
            tracing::error!(
                "[DataManager] Refusing to save providers.json because data array is empty. Aborting save to prevent destruction."
            );
            return;
        }
        if !(data.is_object() || data.is_array()) {
            tracing::error!(
                "[DataManager] Error stringifying data for {dt} (filesystem mirror). Aborting save. Error: Invalid data type for {dt}: {}",
                type_name(data)
            );
            return;
        }
        // Keys were already through preservation inside the transaction.
        self.stage_pending_write(dt, pretty(data));
    }

    /// `save`. Returns the persisted value (None when the save was refused).
    async fn save_inner(self: &Arc<Self>, dt: DataType, data: Value, update_cache: bool) -> anyhow::Result<Option<Value>> {
        if dt == DataType::Providers && data.as_array().map(|a| a.is_empty()).unwrap_or(false) {
            tracing::error!(
                "[DataManager] Refusing to save providers.json because data array is empty. Aborting save to prevent destruction."
            );
            return Ok(None);
        }
        let mut data = data;
        if dt == DataType::Keys {
            data = normalize_keys_schema(&data, &now_iso()).0;
            data = self.prepare_keys_for_write(data, "save").await;
        }

        if dt == DataType::Keys && self.cfg.prefer_redis() {
            self.save_to_redis_only(dt, &data).await;
            let data = self.save_to_filesystem_only(dt, data, true).await;
            if update_cache {
                self.set_cache(dt, Arc::new(data.clone()));
            }
            return Ok(Some(data));
        }

        if !(data.is_object() || data.is_array()) {
            tracing::error!(
                "[DataManager] Error stringifying data for {dt}. Aborting save. Error: Invalid data type for {dt}: {}",
                type_name(&data)
            );
            return Ok(None);
        }
        let redis_str = compact(&data);
        let file_str = pretty(&data);
        let prefer_redis = self.cfg.prefer_redis();

        let redis_fut = async {
            let Some(redis) = self.redis_ready() else {
                if !self.fs_fallback_logged.lock().contains(&dt) {
                    tracing::info!("DataManager: Redis not ready. Cannot save {dt} to Redis.");
                }
                if prefer_redis {
                    tracing::error!("[DataManager] CRITICAL: Cannot save to preferred source (Redis) for {dt} - Client not ready.");
                }
                return false;
            };
            let result = async {
                redis.hset(REDIS_HASH_KEY, dt.redis_field(), &redis_str).await?;
                redis.del(&[dt.legacy_key()]).await?;
                anyhow::Ok(())
            }
            .await;
            match result {
                Ok(()) => {
                    tracing::info!("[DataManager] Data saved successfully to Redis for: {dt}");
                    true
                }
                Err(err) => {
                    tracing::error!("[DataManager] Error saving to Redis hash for {dt}. Error: {err:#}");
                    if prefer_redis {
                        tracing::error!("[DataManager] CRITICAL: Failed to save to preferred source (Redis) for {dt}.");
                    }
                    false
                }
            }
        };
        let fs_fut = async {
            let result = if self.fs_sync_interval_ms(dt) > 0 {
                self.save_to_filesystem_only(dt, data.clone(), dt == DataType::Keys).await;
                Ok(())
            } else {
                self.write_managed(dt, &file_str).await
            };
            match result {
                Ok(()) => {
                    tracing::info!("[DataManager] Data saved successfully to Filesystem for: {dt}");
                    true
                }
                Err(err) => {
                    tracing::error!("[DataManager] Error saving to file {}. Error: {err}", self.file_path(dt).display());
                    if !prefer_redis {
                        tracing::error!("[DataManager] CRITICAL: Failed to save to preferred source (Filesystem) for {dt}.");
                    }
                    false
                }
            }
        };
        let (redis_ok, fs_ok) = tokio::join!(redis_fut, fs_fut);

        if !redis_ok && !fs_ok {
            tracing::error!("[DataManager] !!! Data Save FAILED for {dt} on BOTH Redis and Filesystem !!!");
        } else if !redis_ok && prefer_redis {
            tracing::warn!("[DataManager] WARNING: Saved {dt} to Filesystem, but FAILED to save to preferred source (Redis).");
        } else if !fs_ok && !prefer_redis {
            tracing::warn!("[DataManager] WARNING: Saved {dt} to Redis, but FAILED to save to preferred source (Filesystem).");
        }

        if update_cache && (redis_ok || fs_ok) {
            self.set_cache(dt, Arc::new(data.clone()));
        }
        Ok(Some(data))
    }

    // ---------------------------------------------------------- update_with_lock

    /// One WATCH/MULTI attempt. Ok(None) when EXEC aborted (watched key changed).
    async fn redis_update_attempt<F, Fut>(&self, redis: &Redis, dt: DataType, updater: &mut F) -> Result<Option<Value>, AttemptError>
    where
        F: FnMut(Value) -> Fut + Send,
        Fut: Future<Output = anyhow::Result<Value>> + Send,
    {
        let mut tx = match tokio::time::timeout(Duration::from_secs(5), redis.duplicate()).await {
            Ok(Ok(tx)) => tx,
            Ok(Err(err)) => return Err(AttemptError::Redis(err)),
            Err(_) => return Err(AttemptError::Redis(anyhow::anyhow!("Redis duplicate connection timed out"))),
        };
        let result: Result<Option<Value>, AttemptError> = async {
            tx.watch(&[REDIS_HASH_KEY]).await.map_err(AttemptError::Redis)?;
            let mut raw = tx.hget(REDIS_HASH_KEY, dt.redis_field()).await.map_err(AttemptError::Redis)?.filter(|s| !s.is_empty());
            if raw.is_none() {
                raw = tx.get(dt.legacy_key()).await.map_err(AttemptError::Redis)?.filter(|s| !s.is_empty());
            }
            let mut current = match raw {
                Some(raw) => parse_data(dt, &raw).map_err(|e| AttemptError::Redis(anyhow::anyhow!(e)))?,
                None => dt.default_value(),
            };
            if dt == DataType::Keys {
                current = normalize_keys_schema(&current, &now_iso()).0;
            }
            let mut updated = updater(current).await.map_err(AttemptError::Updater)?;
            if dt == DataType::Keys {
                updated = normalize_keys_schema(&updated, &now_iso()).0;
                updated = self.prepare_keys_for_write(updated, "redis-update-with-lock").await;
            }
            let payload = compact(&updated);
            let committed = tx
                .exec_hset_del(&[(REDIS_HASH_KEY, dt.redis_field(), payload.as_str())], &[dt.legacy_key()])
                .await
                .map_err(AttemptError::Redis)?;
            Ok(if committed { Some(updated) } else { None })
        }
        .await;
        if !matches!(result, Ok(Some(_))) {
            let _ = tx.unwatch().await;
        }
        result
    }
}

#[cfg(test)]
#[path = "data_manager/tests.rs"]
mod tests;
