//! A model server as a child process.
//!
//! Every child is started from a thread of its own that then waits for it: on Linux the
//! kernel ends the child when that thread is gone, so no model server outlives a gateway
//! that was killed. Its output stays in memory (the last lines), never in a log file.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::io::{self, BufRead, BufReader, Read};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;

use parking_lot::Mutex;
use tokio::sync::watch;

const KEPT_LINES: usize = 600;
const LONGEST_LINE: usize = 2_000;

/// What to start.
#[derive(Debug, Clone, Default)]
pub struct Launch {
    pub program: PathBuf,
    pub args: Vec<OsString>,
    /// Added to the few variables a model server gets from the gateway's environment.
    pub env: Vec<(String, String)>,
    /// Ask it to end before it is killed.
    pub gentle: bool,
}

#[derive(Clone)]
pub struct Child {
    pub pid: u32,
    pub gentle: bool,
    /// The process while it can be signalled. Emptied before it is reaped, so a signal
    /// never reaches another program that got the same number.
    alive: Arc<Mutex<Option<u32>>>,
    log: Arc<Mutex<VecDeque<String>>>,
    ended: watch::Receiver<Option<String>>,
}

/// The variables a model server may see: what it needs to find libraries, GPUs and its
/// own settings. Not the gateway's keys and passwords.
fn passes(name: &str) -> bool {
    const EXACT: &[&str] = &["PATH", "HOME", "USER", "LANG", "TMPDIR", "TEMP", "TMP", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "SYSTEMROOT", "VIRTUAL_ENV", "HF_HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE"];
    const START: &[&str] = &["LLAMA_ARG_", "GGML_", "CUDA_", "NVIDIA_", "HIP_", "HSA_", "ROCR_", "ROCM_", "VK_", "MESA_", "XDG_", "OMP_", "VLLM_", "LOCAL_MODELS_LIBCUDA", "LC_"];
    let name = name.to_ascii_uppercase();
    EXACT.contains(&name.as_str()) || START.iter().any(|p| name.starts_with(p))
}

fn how_it_ended(status: io::Result<std::process::ExitStatus>) -> String {
    match status {
        Ok(status) => {
            #[cfg(unix)]
            {
                use std::os::unix::process::ExitStatusExt;
                if let Some(signal) = status.signal() {
                    return match signal {
                        libc::SIGKILL => "it was killed (signal 9; the system does that when memory runs out)".to_string(),
                        libc::SIGILL => "it used an instruction this processor doesn't have (signal 4)".to_string(),
                        _ => format!("it crashed (signal {signal})"),
                    };
                }
            }
            match status.code() {
                Some(code) => format!("it stopped with exit code {code}"),
                None => "it stopped".to_string(),
            }
        }
        Err(e) => format!("it could not be waited for: {e}"),
    }
}

fn keep(log: &Mutex<VecDeque<String>>, line: String) {
    let mut log = log.lock();
    if log.len() >= KEPT_LINES {
        log.pop_front();
    }
    log.push_back(line);
}

fn read_lines(from: impl Read + Send + 'static, log: Arc<Mutex<VecDeque<String>>>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut reader = BufReader::new(from);
        let mut line = Vec::new();
        loop {
            line.clear();
            // A line without an end doesn't fill the memory.
            match reader.by_ref().take(64 * 1024).read_until(b'\n', &mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let text = String::from_utf8_lossy(&line);
                    let text: String = text.trim_end().chars().take(LONGEST_LINE).collect();
                    if !text.is_empty() {
                        keep(&log, text);
                    }
                }
            }
        }
    })
}

/// Waits until the process has ended, without taking away its number yet.
#[cfg(unix)]
fn wait_for_end(pid: u32) {
    loop {
        // SAFETY: waitid only writes into the provided struct.
        let r = unsafe {
            let mut info: libc::siginfo_t = std::mem::zeroed();
            libc::waitid(libc::P_PID, pid as libc::id_t, &mut info, libc::WEXITED | libc::WNOWAIT)
        };
        if r == 0 || io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
            return;
        }
    }
}

impl Child {
    /// Starts the program. Returns once it runs (or could not be started).
    pub async fn start(launch: Launch) -> io::Result<Child> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        std::thread::Builder::new().name("local-model".into()).spawn(move || run(launch, tx))?;
        rx.await.map_err(|_| io::Error::other("the thread that starts models ended"))?
    }

    pub fn log(&self) -> Vec<String> {
        self.log.lock().iter().cloned().collect()
    }

    pub fn watch(&self) -> watch::Receiver<Option<String>> {
        self.ended.clone()
    }

    /// How it ended, when it has.
    pub fn ended(&self) -> Option<String> {
        self.ended.borrow().clone()
    }

    pub async fn wait(&self) -> String {
        let mut ended = self.ended.clone();
        let how = ended.wait_for(Option::is_some).await.ok().and_then(|v| v.clone());
        how.unwrap_or_else(|| "it stopped".into())
    }

    #[cfg(unix)]
    fn signal(&self, signal: libc::c_int) {
        if let Some(pid) = *self.alive.lock() {
            // SAFETY: the process leads a group of its own (see `run`) and isn't reaped yet.
            unsafe {
                libc::kill(-(pid as libc::pid_t), signal);
            }
        }
    }

    /// Ends it at once, and what it started.
    pub fn kill(&self) {
        #[cfg(unix)]
        self.signal(libc::SIGKILL);
        #[cfg(not(unix))]
        if let Some(pid) = *self.alive.lock() {
            let _ = Command::new("taskkill").args(["/F", "/T", "/PID", &pid.to_string()]).stdout(Stdio::null()).stderr(Stdio::null()).status();
        }
    }

    /// Asks it to end.
    pub fn terminate(&self) {
        #[cfg(unix)]
        self.signal(libc::SIGTERM);
        #[cfg(not(unix))]
        self.kill();
    }
}

fn run(launch: Launch, started: tokio::sync::oneshot::Sender<io::Result<Child>>) {
    let mut command = Command::new(&launch.program);
    command.args(&launch.args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    command.env_clear();
    command.envs(std::env::vars_os().filter(|(k, _)| k.to_str().is_some_and(passes)));
    command.envs(launch.env.iter().map(|(k, v)| (k, v)));
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Ctrl+C in a terminal reaches the gateway only, which ends its models itself.
        command.process_group(0);
        #[cfg(target_os = "linux")]
        {
            let parent = std::process::id();
            // SAFETY: only async-signal-safe calls between fork and exec.
            unsafe {
                command.pre_exec(move || {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL as libc::c_ulong) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    if libc::getppid() as u32 != parent {
                        return Err(io::Error::from_raw_os_error(libc::ESRCH));
                    }
                    Ok(())
                });
            }
        }
    }
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(e) => {
            let _ = started.send(Err(e));
            return;
        }
    };
    let pid = child.id();
    let alive = Arc::new(Mutex::new(Some(pid)));
    let log = Arc::new(Mutex::new(VecDeque::new()));
    let (tx, ended) = watch::channel(None);
    let readers: Vec<_> = [
        child.stdout.take().map(|o| read_lines(o, log.clone())),
        child.stderr.take().map(|o| read_lines(o, log.clone())),
    ]
    .into_iter()
    .flatten()
    .collect();
    let handle = Child { pid, gentle: launch.gentle, alive: alive.clone(), log, ended };
    if started.send(Ok(handle.clone())).is_err() {
        // Nobody waits for it any more.
        handle.kill();
    }
    #[cfg(unix)]
    wait_for_end(pid);
    #[cfg(unix)]
    {
        // What it started ends with it.
        handle.kill();
        *alive.lock() = None;
    }
    let status = child.wait();
    *alive.lock() = None;
    // Its last words count when it failed: let the readers finish.
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(300);
    while readers.iter().any(|r| !r.is_finished()) && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let _ = tx.send(Some(how_it_ended(status)));
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn sh(script: &str) -> Launch {
        Launch { program: "/bin/sh".into(), args: vec!["-c".into(), script.into()], env: vec![("EXTRA".into(), "1".into())], gentle: false }
    }

    #[tokio::test]
    async fn output_and_exit() {
        let c = Child::start(sh("echo out; echo err >&2; echo \"extra=$EXTRA\"; exit 3")).await.unwrap();
        assert_eq!(c.wait().await, "it stopped with exit code 3");
        let log = c.log();
        assert!(log.contains(&"out".to_string()) && log.contains(&"err".to_string()) && log.contains(&"extra=1".to_string()), "{log:?}");
        // After the end nothing is signalled.
        c.kill();
        assert!(c.alive.lock().is_none());
    }

    #[tokio::test]
    async fn ending_it_ends_what_it_started() {
        let c = Child::start(sh("sleep 60 & echo $!; wait")).await.unwrap();
        let inner = loop {
            if let Some(line) = c.log().first() {
                break line.parse::<i32>().unwrap();
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        };
        c.kill();
        assert!(c.wait().await.contains("signal 9"));
        for _ in 0..200 {
            // SAFETY: signal 0 only asks whether the process is there.
            if unsafe { libc::kill(inner, 0) } != 0 {
                return;
            }
            // A container without an init keeps the entry of an ended process.
            if std::fs::read_to_string(format!("/proc/{inner}/stat")).is_ok_and(|s| s.contains(") Z ")) {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("the inner process is still there");
    }

    #[tokio::test]
    async fn a_missing_program() {
        assert!(Child::start(Launch { program: "/nowhere/llama-server".into(), ..Launch::default() }).await.is_err());
    }

    #[test]
    fn the_environment_holds_no_secrets() {
        for name in ["PATH", "CUDA_VISIBLE_DEVICES", "LLAMA_ARG_THREADS", "LC_ALL"] {
            assert!(passes(name), "{name}");
        }
        for name in ["REDIS_PASSWORD", "OPENAI_API_KEY", "HF_TOKEN", "LLAMA_API_KEY", "ADMIN_API_KEY", "AWS_SECRET_ACCESS_KEY"] {
            assert!(!passes(name), "{name}");
        }
    }
}
