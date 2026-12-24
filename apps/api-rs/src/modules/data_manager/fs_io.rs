//! Filesystem helpers: atomic writes through a temp dir, invalid keys.json backups.

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::SystemTime;

use rand::Rng;
use tokio::io::AsyncWriteExt;

use crate::support::js::{iso_from_ms, now_ms};

pub(crate) struct FsIo {
    tmp_dir: PathBuf,
    tmp_ensured: AtomicBool,
    tmp_unavailable: AtomicBool,
    counter: AtomicU64,
    /// (mtime, len) of the last backup taken per file, so a file that stays invalid
    /// isn't copied again on every load.
    last_backup: parking_lot::Mutex<HashMap<PathBuf, (Option<SystemTime>, u64)>>,
}

fn to_base36(mut n: u128) -> String {
    const DIGITS: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    if n == 0 {
        return "0".into();
    }
    let mut out = Vec::new();
    while n > 0 {
        out.push(DIGITS[(n % 36) as usize]);
        n /= 36;
    }
    out.reverse();
    String::from_utf8(out).unwrap_or_default()
}

impl FsIo {
    pub(crate) fn new(tmp_dir: PathBuf) -> Self {
        FsIo {
            tmp_dir,
            tmp_ensured: AtomicBool::new(false),
            tmp_unavailable: AtomicBool::new(false),
            counter: AtomicU64::new(0),
            last_backup: parking_lot::Mutex::new(HashMap::new()),
        }
    }

    fn atomic_tmp_path(&self, file_path: &Path, tmp_dir: Option<&Path>) -> PathBuf {
        let basename = file_path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "data".into());
        let hr = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let rand_part: String = {
            let mut rng = rand::thread_rng();
            (0..8).map(|_| to_base36(rng.gen_range(0..36u128))).collect()
        };
        let suffix = [
            std::process::id().to_string(),
            now_ms().to_string(),
            to_base36(hr),
            self.counter.fetch_add(1, Ordering::Relaxed).to_string(),
            rand_part,
        ]
        .join("-");
        match tmp_dir {
            Some(dir) => dir.join(format!("{basename}.tmp-{suffix}")),
            None => PathBuf::from(format!("{}.tmp-{suffix}", file_path.display())),
        }
    }

    async fn ensure_tmp_dir(&self) -> Option<PathBuf> {
        if self.tmp_unavailable.load(Ordering::Relaxed) {
            return None;
        }
        if self.tmp_ensured.load(Ordering::Relaxed) {
            return Some(self.tmp_dir.clone());
        }
        match tokio::fs::create_dir_all(&self.tmp_dir).await {
            Ok(()) => {
                self.tmp_ensured.store(true, Ordering::Relaxed);
                Some(self.tmp_dir.clone())
            }
            Err(err) => {
                if !self.tmp_unavailable.swap(true, Ordering::Relaxed) {
                    tracing::error!(
                        "[DataManager] Failed to ensure DATA_TMP_DIR ({}); falling back to in-place tmp files. {err}",
                        self.tmp_dir.display()
                    );
                }
                None
            }
        }
    }

    /// Write to a temp file, fsync it, then rename over the target (copy + unlink when
    /// the temp dir is on another device).
    pub(crate) async fn write_file_atomic(&self, file_path: &Path, contents: &str) -> io::Result<()> {
        let tmp_dir = self.ensure_tmp_dir().await;
        let tmp_path = self.atomic_tmp_path(file_path, tmp_dir.as_deref());
        let result: io::Result<()> = async {
            {
                let mut f = tokio::fs::File::create(&tmp_path).await?;
                f.write_all(contents.as_bytes()).await?;
                f.sync_all().await?;
            }
            match tokio::fs::rename(&tmp_path, file_path).await {
                Ok(()) => Ok(()),
                Err(err) if err.raw_os_error() == Some(libc::EXDEV) => {
                    tokio::fs::copy(&tmp_path, file_path).await?;
                    tokio::fs::remove_file(&tmp_path).await?;
                    Ok(())
                }
                Err(err) => Err(err),
            }
        }
        .await;
        if result.is_err() {
            let _ = tokio::fs::remove_file(&tmp_path).await;
        }
        result
    }

    /// Copy an unparseable keys file aside before anything can overwrite it.
    pub(crate) async fn backup_invalid_keys_json(&self, file_path: &Path, error: &(dyn std::fmt::Display + Sync)) {
        match tokio::fs::metadata(file_path).await {
            Ok(meta) => {
                let sig = (meta.modified().ok(), meta.len());
                let already = self.last_backup.lock().get(file_path) == Some(&sig);
                if !already {
                    let ts = iso_from_ms(now_ms()).replace([':', '.'], "-");
                    let backup = PathBuf::from(format!("{}.invalid-{ts}.bak", file_path.display()));
                    match tokio::fs::copy(file_path, &backup).await {
                        Ok(_) => {
                            self.last_backup.lock().insert(file_path.to_path_buf(), sig);
                            tracing::warn!("[DataManager] Backed up invalid keys.json to {}.", backup.display());
                        }
                        Err(e) => tracing::error!(
                            "[DataManager] Failed to back up invalid keys.json ({}): {e}",
                            file_path.display()
                        ),
                    }
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => return,
            Err(e) => tracing::error!("[DataManager] Failed to back up invalid keys.json ({}): {e}", file_path.display()),
        }
        tracing::error!(
            "[DataManager] Invalid JSON in {}. Skipping overwrite to avoid data loss. {error}",
            file_path.display()
        );
    }
}
