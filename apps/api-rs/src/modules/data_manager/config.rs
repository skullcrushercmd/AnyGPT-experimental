//! Data manager configuration (the env-derived module constants of the TS).

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::support::env;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourcePreference {
    Redis,
    Filesystem,
}

impl SourcePreference {
    pub fn as_str(&self) -> &'static str {
        match self {
            SourcePreference::Redis => "redis",
            SourcePreference::Filesystem => "filesystem",
        }
    }
}

/// Every knob the TS read from `process.env` at import time. Paths are absolute.
#[derive(Clone, Debug)]
pub struct DataManagerConfig {
    pub providers_file: PathBuf,
    pub keys_file: PathBuf,
    pub models_file: PathBuf,
    /// `DATA_TMP_DIR` (default `.tmp`): where atomic-write temp files go.
    pub tmp_dir: PathBuf,
    pub key_preservation_dir: PathBuf,
    pub key_preservation_mirror: PathBuf,
    pub key_snapshot_dir: PathBuf,
    /// 0 disables periodic snapshots (forced ones still happen).
    pub key_snapshot_interval_ms: u64,
    pub key_snapshot_max_files: usize,
    pub allow_destructive_key_sync: bool,
    pub source_preference: SourcePreference,
    /// In-memory cache TTL; 0 disables cache hits.
    pub cache_ttl_ms: u64,
    /// Debounce for keys.json writes (0 = write immediately).
    pub keys_fs_sync_interval_ms: u64,
    /// Debounce for providers.json writes (0 = write immediately).
    pub providers_fs_sync_interval_ms: u64,
    pub redis_read_timeout_ms: u64,
    pub keys_redis_read_timeout_ms: u64,
    pub redis_failure_cooldown_ms: u64,
}

/// `path.resolve(p)`
pub(crate) fn resolve(p: &str) -> PathBuf {
    let path = Path::new(p);
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/")).join(path)
    };
    normalize_lexically(&abs)
}

fn normalize_lexically(p: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn managed_path(env_name: &str, default_name: &str) -> PathBuf {
    match env::raw(env_name) {
        Some(v) if !v.trim().is_empty() => resolve(v.trim()),
        _ => resolve(default_name),
    }
}

fn env_path_or(env_name: &str, default: PathBuf) -> PathBuf {
    match env::raw(env_name).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
        Some(v) => resolve(&v),
        None => default,
    }
}

/// `Math.max(min, Number(process.env.X ?? d) || d)` as an integer.
fn ms(name: &str, default: f64, min: f64) -> u64 {
    env::number_or_default_min(name, default, min).max(0.0) as u64
}

impl DataManagerConfig {
    pub fn from_env() -> Self {
        let providers_file = managed_path("API_PROVIDERS_FILE", "providers.json");
        let keys_file = managed_path("API_KEYS_FILE", "keys.json");
        let models_file = managed_path("API_MODELS_FILE", "models.json");
        Self::with_files(providers_file, keys_file, models_file)
    }

    /// Env-derived settings with explicit data file paths. Preservation paths derive
    /// from the keys file's directory unless their env vars are set.
    pub fn with_files(providers_file: PathBuf, keys_file: PathBuf, models_file: PathBuf) -> Self {
        let keys_dir = keys_file.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("/"));
        let key_preservation_dir = env_path_or("KEYS_PRESERVATION_DIR", keys_dir.join("key-preservation"));
        let key_preservation_mirror = env_path_or("KEYS_PRESERVATION_FILE", key_preservation_dir.join("keys.preserved.json"));
        let key_snapshot_dir = env_path_or("KEYS_SNAPSHOT_DIR", key_preservation_dir.join("snapshots"));
        let tmp_dir = resolve(env::raw("DATA_TMP_DIR").map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).as_deref().unwrap_or(".tmp"));

        let cache_default = if env::is_test() { 0.0 } else { 5000.0 };
        let cache_ttl = env::number("DATA_CACHE_TTL_MS", cache_default);
        // Math.max(0, NaN) is NaN in JS, which disables cache hits: same as 0.
        let cache_ttl_ms = if cache_ttl.is_nan() { 0 } else { cache_ttl.max(0.0).min(u64::MAX as f64) as u64 };

        let redis_read_timeout_ms = ms("REDIS_READ_TIMEOUT_MS", 750.0, 100.0);
        let keys_redis_read_timeout_ms = ms("KEYS_REDIS_READ_TIMEOUT_MS", redis_read_timeout_ms as f64, 100.0);

        DataManagerConfig {
            providers_file,
            keys_file,
            models_file,
            tmp_dir,
            key_preservation_dir,
            key_preservation_mirror,
            key_snapshot_dir,
            key_snapshot_interval_ms: ms("KEYS_SNAPSHOT_INTERVAL_MS", 300_000.0, 0.0),
            key_snapshot_max_files: ms("KEYS_SNAPSHOT_MAX_FILES", 288.0, 1.0).max(1) as usize,
            allow_destructive_key_sync: env::raw("KEYS_ALLOW_DESTRUCTIVE_SYNC").as_deref() == Some("1"),
            source_preference: if env::raw("DATA_SOURCE_PREFERENCE").as_deref() == Some("filesystem") {
                SourcePreference::Filesystem
            } else {
                SourcePreference::Redis
            },
            cache_ttl_ms,
            keys_fs_sync_interval_ms: ms("KEYS_FS_SYNC_INTERVAL_MS", 3000.0, 0.0),
            providers_fs_sync_interval_ms: ms("PROVIDERS_FS_SYNC_INTERVAL_MS", 30_000.0, 0.0),
            redis_read_timeout_ms,
            keys_redis_read_timeout_ms,
            redis_failure_cooldown_ms: ms("REDIS_FAILURE_COOLDOWN_MS", 3000.0, 0.0),
        }
    }

    pub(crate) fn prefer_redis(&self) -> bool {
        self.source_preference == SourcePreference::Redis
    }

    pub(crate) fn redis_read_timeout(&self, keys: bool) -> Duration {
        Duration::from_millis(if keys { self.keys_redis_read_timeout_ms } else { self.redis_read_timeout_ms })
    }
}
