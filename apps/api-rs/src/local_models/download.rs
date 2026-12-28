//! Downloads one file: goes on where a stopped download ended, checks it against its
//! hash, and only then gives it its name.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use reqwest::header;
use sha2::{Digest, Sha256};

/// Tries without getting anything new before it gives up.
const TRIES: u32 = 6;
/// Leave this much of the disk free.
pub const SPARE: u64 = 2 << 30;

/// How far a pull is. Shared with whoever shows it.
#[derive(Debug, Default)]
pub struct Progress {
    pub total: AtomicU64,
    pub done: AtomicU64,
    stop: AtomicBool,
}

impl Progress {
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
    pub fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }
}

pub const STOPPED: &str = "it was stopped";

/// The name of a file while it isn't whole.
pub fn unfinished(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    path.with_file_name(name)
}

/// Free bytes on the disk that holds `path` (or would hold it).
pub fn disk_free(path: &Path) -> Option<u64> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let there = path.ancestors().find(|p| p.exists() || p.as_os_str().is_empty())?;
        let there = if there.as_os_str().is_empty() { Path::new(".") } else { there };
        let name = std::ffi::CString::new(there.as_os_str().as_bytes()).ok()?;
        // SAFETY: a valid path; statvfs only writes into the provided struct.
        let mut info: libc::statvfs = unsafe { std::mem::zeroed() };
        let good = unsafe { libc::statvfs(name.as_ptr(), &mut info) } == 0;
        good.then(|| (info.f_bavail as u64).saturating_mul(info.f_frsize as u64))
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

/// Only one process at a time writes a file.
fn alone(file: &File) -> std::io::Result<bool> {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: a valid descriptor.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            let e = std::io::Error::last_os_error();
            return if e.kind() == std::io::ErrorKind::WouldBlock { Ok(false) } else { Err(e) };
        }
    }
    let _ = file;
    Ok(true)
}

/// Whether an open file is still the one with this name.
fn is_there(file: &File, path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let id = |m: std::fs::Metadata| (m.dev(), m.ino());
        file.metadata().map(id).ok() == std::fs::metadata(path).map(id).ok()
    }
    #[cfg(not(unix))]
    {
        let _ = (file, path);
        true
    }
}

/// Opens a file that only one download at a time may have, and waits until it is free.
/// Returns whether it had to wait.
fn wait_for(path: &Path, progress: &Progress) -> Result<(File, bool), String> {
    let io = |e: std::io::Error| format!("{} can't be written: {e}", path.display());
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(io)?;
    }
    let mut waited = false;
    loop {
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path).map_err(io)?;
        if alone(&file).map_err(io)? && is_there(&file, path) {
            return Ok((file, waited));
        }
        if progress.stopped() {
            return Err(STOPPED.into());
        }
        waited = true;
        std::thread::sleep(Duration::from_millis(300));
    }
}

/// Waits until nobody else does what `path` stands for, and keeps others from it until
/// the result is dropped.
pub async fn turn(path: PathBuf, progress: &Arc<Progress>) -> Result<File, String> {
    let watch = progress.clone();
    tokio::task::spawn_blocking(move || wait_for(&path, &watch)).await.map_err(|e| e.to_string())?.map(|(file, _)| file)
}

/// The file being written, with the hash of what is in it.
struct Sink {
    file: File,
    hash: Sha256,
    at: u64,
}

impl Sink {
    /// `None`: another download got the whole file in the meantime.
    fn open(whole: &Path, bytes: u64, sha256: Option<&str>, progress: &Progress) -> Result<Option<Sink>, String> {
        let path = unfinished(whole);
        let (file, waited) = wait_for(&path, progress)?;
        if waited && is_whole(whole, bytes, sha256) {
            let _ = std::fs::remove_file(&path);
            progress.done.fetch_add(bytes, Ordering::Relaxed);
            return Ok(None);
        }
        let io = |e: std::io::Error| format!("{} can't be written: {e}", path.display());
        let mut sink = Sink { file, hash: Sha256::new(), at: 0 };
        let there = sink.file.metadata().map_err(io)?.len();
        if there > bytes {
            sink.restart().map_err(io)?;
        }
        // What is there counts, once its hash is known.
        let mut buffer = vec![0u8; 1 << 20];
        loop {
            if progress.stopped() {
                return Err(STOPPED.into());
            }
            match sink.file.read(&mut buffer).map_err(io)? {
                0 => return Ok(Some(sink)),
                n => {
                    sink.hash.update(&buffer[..n]);
                    sink.at += n as u64;
                    progress.done.fetch_add(n as u64, Ordering::Relaxed);
                }
            }
        }
    }

    fn restart(&mut self) -> std::io::Result<()> {
        self.file.set_len(0)?;
        self.file.seek(SeekFrom::Start(0))?;
        self.hash = Sha256::new();
        self.at = 0;
        Ok(())
    }

    fn write(&mut self, chunk: &[u8]) -> std::io::Result<()> {
        self.file.write_all(chunk)?;
        self.hash.update(chunk);
        self.at += chunk.len() as u64;
        Ok(())
    }
}

/// Why a try ended.
enum Failure {
    /// Trying again may help.
    Again(String),
    Final(String),
}

async fn blocking<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> Result<T, Failure> {
    tokio::task::spawn_blocking(work).await.map_err(|e| Failure::Final(e.to_string()))
}

/// One request that goes on at `sink.at`. The sink comes back unless the disk failed.
async fn go_on(request: reqwest::RequestBuilder, mut sink: Sink, bytes: u64, progress: &Progress) -> (Option<Sink>, Result<(), Failure>) {
    let failed = |e: reqwest::Error| Failure::Again(format!("the connection broke: {}", e.without_url()));
    let from = sink.at;
    let request = if from > 0 { request.header(header::RANGE, format!("bytes={from}-")) } else { request };
    let mut answer = match request.send().await {
        Ok(answer) => answer,
        Err(e) => return (Some(sink), Err(failed(e))),
    };
    let status = answer.status().as_u16();
    match status {
        206 => {}
        200 if from > 0 => {
            // It doesn't know how to go on.
            progress.done.fetch_sub(from, Ordering::Relaxed);
            if let Err(e) = sink.restart() {
                return (None, Err(Failure::Final(format!("the disk failed: {e}"))));
            }
        }
        200 => {}
        408 | 425 | 429 | 500..=599 => return (Some(sink), Err(Failure::Again(format!("the server answered {status}")))),
        401 | 403 => {
            let code = answer.headers().get("x-error-code").and_then(|v| v.to_str().ok()).unwrap_or("");
            let why = if code == "GatedRepo" { "gated" } else { "refused" };
            return (Some(sink), Err(Failure::Final(why.into())));
        }
        _ => return (Some(sink), Err(Failure::Final(format!("the server answered {status}")))),
    }
    // Reading goes on while the disk is busy, a few chunks ahead.
    let (tx, mut rx) = tokio::sync::mpsc::channel::<Bytes>(32);
    let writer = tokio::task::spawn_blocking(move || {
        while let Some(chunk) = rx.blocking_recv() {
            if let Err(e) = sink.write(&chunk) {
                return (None, Some(e));
            }
        }
        (Some(sink), None)
    });
    let mut at = if status == 206 { from } else { 0 };
    let mut end = Ok(());
    loop {
        if progress.stopped() {
            end = Err(Failure::Final(STOPPED.into()));
            break;
        }
        match answer.chunk().await {
            Ok(Some(chunk)) => {
                at += chunk.len() as u64;
                if at > bytes {
                    end = Err(Failure::Final("it is larger than announced".into()));
                    break;
                }
                let n = chunk.len() as u64;
                if tx.send(chunk).await.is_err() {
                    break;
                }
                progress.done.fetch_add(n, Ordering::Relaxed);
            }
            Ok(None) => break,
            Err(e) => {
                end = Err(failed(e));
                break;
            }
        }
    }
    drop(tx);
    match writer.await {
        Ok((sink, None)) => {
            let end = if end.is_ok() && at < bytes { Err(Failure::Again("the connection ended early".into())) } else { end };
            (sink, end)
        }
        Ok((_, Some(e))) => (None, Err(Failure::Final(format!("the disk failed: {e}")))),
        Err(e) => (None, Err(Failure::Final(e.to_string()))),
    }
}

/// Gets a file of `bytes` bytes to `path`. `request` makes the request for it.
/// The error `gated` means that its owner lets only some people have it.
pub async fn fetch(request: impl Fn() -> reqwest::RequestBuilder, path: &Path, bytes: u64, sha256: Option<&str>, progress: &Arc<Progress>) -> Result<(), String> {
    let part = unfinished(path);
    let (whole, hash, watch) = (path.to_path_buf(), sha256.map(str::to_string), progress.clone());
    let opened = blocking(move || Sink::open(&whole, bytes, hash.as_deref(), &watch)).await;
    let mut sink = match opened {
        Ok(sink) => match sink? {
            Some(sink) => sink,
            None => return Ok(()),
        },
        Err(Failure::Again(e) | Failure::Final(e)) => return Err(e),
    };
    let (mut tries, mut damaged) = (0, false);
    loop {
        while sink.at < bytes {
            let before = sink.at;
            let (back, result) = go_on(request(), sink, bytes, progress).await;
            sink = match (back, result) {
                (Some(sink), Ok(())) => sink,
                (Some(sink), Err(Failure::Again(why))) => {
                    tries = if sink.at > before { 1 } else { tries + 1 };
                    if tries >= TRIES {
                        return Err(why);
                    }
                    tokio::time::sleep(Duration::from_millis(500 << tries)).await;
                    sink
                }
                (_, Err(Failure::Again(why) | Failure::Final(why))) => return Err(why),
                (None, Ok(())) => return Err("the disk failed".into()),
            };
        }
        let got = hex::encode(std::mem::take(&mut sink.hash).finalize());
        if sha256.map_or(true, |expected| expected.eq_ignore_ascii_case(&got)) {
            break;
        }
        progress.done.fetch_sub(sink.at, Ordering::Relaxed);
        sink.restart().map_err(|e| format!("the disk failed: {e}"))?;
        // Once more from the start: the file may have changed since an earlier try.
        if std::mem::replace(&mut damaged, true) {
            return Err("it arrived damaged twice".into());
        }
    }
    let path = path.to_path_buf();
    let done = blocking(move || sink.file.sync_all().and_then(|()| std::fs::rename(&part, &path))).await;
    match done {
        Ok(result) => result.map_err(|e| format!("the disk failed: {e}")),
        Err(Failure::Again(e) | Failure::Final(e)) => Err(e),
    }
}

/// Whether the file at `path` is the one with this size and hash.
pub fn is_whole(path: &Path, bytes: u64, sha256: Option<&str>) -> bool {
    let Ok(mut file) = File::open(path) else { return false };
    if !file.metadata().is_ok_and(|m| m.is_file() && m.len() == bytes) {
        return false;
    }
    let Some(expected) = sha256 else { return true };
    let mut hash = Sha256::new();
    std::io::copy(&mut file, &mut hash).is_ok() && hex::encode(hash.finalize()).eq_ignore_ascii_case(expected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::State;
    use axum::http::{HeaderMap, StatusCode};
    use axum::response::{IntoResponse, Response};
    use futures_util::StreamExt;
    use std::sync::atomic::AtomicU32;

    /// A server that sends at most `most` bytes per answer and then breaks off.
    #[derive(Clone)]
    struct Flaky {
        data: Arc<Vec<u8>>,
        most: usize,
        ranges: bool,
        asked: Arc<AtomicU32>,
    }

    async fn serve(State(s): State<Flaky>, headers: HeaderMap) -> Response {
        s.asked.fetch_add(1, Ordering::SeqCst);
        let from = headers.get("range").and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("bytes=")?.strip_suffix('-')?.parse::<usize>().ok());
        let from = from.filter(|_| s.ranges);
        let rest = s.data[from.unwrap_or(0)..].to_vec();
        let whole = rest.len();
        let cut = rest[..whole.min(s.most)].to_vec();
        let broken = cut.len() < whole;
        let end = futures_util::stream::iter(broken.then_some(())).then(|()| async {
            tokio::time::sleep(Duration::from_millis(50)).await;
            Err(std::io::Error::other("gone"))
        });
        let chunks = futures_util::stream::iter([Ok(Bytes::from(cut))]).chain(end);
        let status = if from.is_some() { StatusCode::PARTIAL_CONTENT } else { StatusCode::OK };
        (status, axum::body::Body::from_stream(chunks)).into_response()
    }

    async fn start(size: usize, most: usize, ranges: bool) -> (String, Flaky) {
        let s = Flaky { data: Arc::new((0..size).map(|i| (i * 7 % 251) as u8).collect()), most, ranges, asked: Arc::default() };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/f", listener.local_addr().unwrap());
        let app = axum::Router::new().fallback(serve).with_state(s.clone());
        tokio::spawn(async move { axum::serve(listener, app).await });
        (url, s)
    }

    fn hash(data: &[u8]) -> String {
        hex::encode(Sha256::digest(data))
    }

    #[tokio::test]
    async fn it_goes_on_where_it_stopped() {
        let (url, s) = start(300_000, 100_000, true).await;
        let t = tempfile::tempdir().unwrap();
        let path = t.path().join("a/b/x.gguf");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        // An earlier try got some of it.
        std::fs::write(unfinished(&path), &s.data[..50_000]).unwrap();
        let (http, progress) = (reqwest::Client::new(), Arc::new(Progress::default()));
        fetch(|| http.get(&url), &path, 300_000, Some(&hash(&s.data)), &progress).await.unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), *s.data);
        assert!(!unfinished(&path).exists());
        assert_eq!(progress.done.load(Ordering::SeqCst), 300_000);
        assert_eq!(s.asked.load(Ordering::SeqCst), 3);
        assert!(is_whole(&path, 300_000, Some(&hash(&s.data))) && !is_whole(&path, 300_000, Some(&hash(b"x"))) && !is_whole(&path, 1, None));
    }

    #[tokio::test]
    async fn wrong_leftovers_are_replaced() {
        let (url, s) = start(20_000, usize::MAX, false).await;
        let t = tempfile::tempdir().unwrap();
        let path = t.path().join("x");
        std::fs::write(unfinished(&path), vec![9u8; 5_000]).unwrap();
        let (http, progress) = (reqwest::Client::new(), Arc::new(Progress::default()));
        // This server can't go on in the middle.
        fetch(|| http.get(&url), &path, 20_000, Some(&hash(&s.data)), &progress).await.unwrap();
        assert_eq!((std::fs::read(&path).unwrap() == *s.data, progress.done.load(Ordering::SeqCst)), (true, 20_000));
        // This one can, but what was there was something else.
        let (url, s) = start(20_000, usize::MAX, true).await;
        std::fs::write(unfinished(&path), vec![9u8; 5_000]).unwrap();
        let progress = Arc::new(Progress::default());
        fetch(|| http.get(&url), &path, 20_000, Some(&hash(&s.data)), &progress).await.unwrap();
        assert_eq!((std::fs::read(&path).unwrap() == *s.data, progress.done.load(Ordering::SeqCst)), (true, 20_000));
        let wrong = fetch(|| http.get(&url), &t.path().join("y"), 20_000, Some(&hash(b"other")), &progress).await;
        assert_eq!(wrong.unwrap_err(), "it arrived damaged twice");
        assert!(!t.path().join("y").exists());
    }

    #[tokio::test]
    async fn two_want_the_same_file() {
        let (url, s) = start(300_000, 100_000, true).await;
        let t = tempfile::tempdir().unwrap();
        let path = t.path().join("x");
        let (http, hash) = (reqwest::Client::new(), hash(&s.data));
        let (one, two) = (Arc::new(Progress::default()), Arc::new(Progress::default()));
        let get = |p| fetch(|| http.get(&url), &path, 300_000, Some(&hash), p);
        let (a, b) = tokio::join!(get(&one), get(&two));
        assert_eq!((a, b), (Ok(()), Ok(())));
        assert_eq!((one.done.load(Ordering::SeqCst), two.done.load(Ordering::SeqCst)), (300_000, 300_000));
        // One of them got it, the other waited.
        assert_eq!(s.asked.load(Ordering::SeqCst), 3);
        assert!(std::fs::read(&path).unwrap() == *s.data && !unfinished(&path).exists());
        // Who waits can stop.
        let lock = t.path().join("lock");
        let first = turn(lock.clone(), &one).await.unwrap();
        two.stop();
        assert_eq!(turn(lock.clone(), &two).await.unwrap_err(), STOPPED);
        drop(first);
        assert!(turn(lock, &one).await.is_ok());
    }

    #[tokio::test]
    async fn stopping_keeps_what_is_there() {
        let (url, _) = start(10_000, usize::MAX, true).await;
        let t = tempfile::tempdir().unwrap();
        let progress = Arc::new(Progress::default());
        progress.stop();
        let http = reqwest::Client::new();
        assert_eq!(fetch(|| http.get(&url), &t.path().join("x"), 10_000, None, &progress).await.unwrap_err(), STOPPED);
        assert!(disk_free(&t.path().join("not/there/yet")).unwrap() > 0);
    }
}
