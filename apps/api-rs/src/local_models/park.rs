//! Parks a model in system memory and brings it back, with the NVIDIA driver's
//! checkpoint calls (`cuCheckpointProcess*`, Linux, driver 570 or later): the driver
//! copies everything a program holds on the GPU to system memory and frees the GPU; the
//! program itself keeps running and doesn't notice. Coming back is one copy over PCIe,
//! with the context the model had already read still in place.
//!
//! The calls are made by a copy of this program (`--gpu-process`), never by the gateway
//! itself: whatever happens in the driver can't take the gateway down, and a call that
//! hangs can be ended.

use std::ffi::{c_int, c_uint, c_void};
use std::process::Stdio;
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

/// The first argument that turns this program into the helper.
pub const HELPER_FLAG: &str = "--gpu-process";
const LOCK_TIMEOUT_MS: c_uint = 10_000;

const DONE: u8 = 0;
/// The driver can't do it on this machine.
const UNSUPPORTED: u8 = 3;
/// It didn't work, and the model runs on as before.
const UNCHANGED: u8 = 4;
/// It didn't work, and the model can't be trusted any more.
const BROKEN: u8 = 5;

const CUDA_ERROR_NOT_SUPPORTED: c_int = 801;
/// `CUDA_ERROR_OPERATING_SYSTEM`: the driver couldn't reach the process.
const CUDA_ERROR_OPERATING_SYSTEM: c_int = 304;

/// What went wrong.
#[derive(Debug, Clone, PartialEq)]
pub struct ParkError {
    /// Parking will never work here: stop trying.
    pub unsupported: bool,
    /// The model has to be stopped.
    pub broken: bool,
    pub message: String,
}

impl std::fmt::Display for ParkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Move {
    Park,
    Wake,
}

impl Move {
    fn word(self) -> &'static str {
        match self {
            Move::Park => "park",
            Move::Wake => "wake",
        }
    }
}

// ---------------------------------------------------------------------------
// The helper
// ---------------------------------------------------------------------------

/// `CUcheckpointLockArgs` (64 bytes, the rest reserved).
#[repr(C)]
struct LockArgs {
    timeout_ms: c_uint,
    reserved: [u32; 15],
}

type Init = unsafe extern "C" fn(c_uint) -> c_int;
type OnProcess = unsafe extern "C" fn(c_int, *mut c_void) -> c_int;

struct Driver {
    init: Init,
    lock: OnProcess,
    checkpoint: OnProcess,
    restore: OnProcess,
    unlock: OnProcess,
}

impl Driver {
    #[cfg(target_os = "linux")]
    fn load() -> Result<Driver, String> {
        use std::ffi::CString;
        let own = std::env::var("LOCAL_MODELS_LIBCUDA").ok();
        let names = own.iter().map(String::as_str).chain(["libcuda.so.1", "/usr/lib/wsl/lib/libcuda.so.1", "libcuda.so"]);
        let mut lib = std::ptr::null_mut();
        for name in names {
            let Ok(name) = CString::new(name) else { continue };
            // SAFETY: a valid C string; loading the driver's library runs its own set-up only.
            lib = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW) };
            if !lib.is_null() {
                break;
            }
        }
        if lib.is_null() {
            return Err("the NVIDIA driver library (libcuda) isn't there".into());
        }
        let find = |name: &str| -> Result<*mut c_void, String> {
            let c = CString::new(name).map_err(|e| e.to_string())?;
            // SAFETY: `lib` is a handle from dlopen that is never closed.
            let p = unsafe { libc::dlsym(lib, c.as_ptr()) };
            if p.is_null() {
                Err(format!("the NVIDIA driver is too old for parking models ({name} is missing, driver 570 or later has it)"))
            } else {
                Ok(p)
            }
        };
        // SAFETY: the signatures are those of the CUDA driver API for these names.
        unsafe {
            Ok(Driver {
                init: std::mem::transmute::<*mut c_void, Init>(find("cuInit")?),
                lock: std::mem::transmute::<*mut c_void, OnProcess>(find("cuCheckpointProcessLock")?),
                checkpoint: std::mem::transmute::<*mut c_void, OnProcess>(find("cuCheckpointProcessCheckpoint")?),
                restore: std::mem::transmute::<*mut c_void, OnProcess>(find("cuCheckpointProcessRestore")?),
                unlock: std::mem::transmute::<*mut c_void, OnProcess>(find("cuCheckpointProcessUnlock")?),
            })
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn load() -> Result<Driver, String> {
        Err("parking models needs Linux and an NVIDIA GPU".into())
    }

    /// Has to succeed once before the first move.
    fn start(&self) -> c_int {
        // SAFETY: takes no pointers.
        unsafe { (self.init)(0) }
    }

    fn run(&self, what: Move, pid: c_int) -> (u8, String) {
        // SAFETY: called with a process id and arguments of the documented layout, or none.
        unsafe {
            match what {
                Move::Park => {
                    let mut args = LockArgs { timeout_ms: LOCK_TIMEOUT_MS, reserved: [0; 15] };
                    let r = (self.lock)(pid, std::ptr::addr_of_mut!(args).cast());
                    if r == CUDA_ERROR_NOT_SUPPORTED || r == CUDA_ERROR_OPERATING_SYSTEM {
                        return (UNSUPPORTED, format!("the driver can't pause a program here (error {r})"));
                    }
                    if r != 0 {
                        return (UNCHANGED, format!("the driver couldn't pause the model (error {r})"));
                    }
                    let r = (self.checkpoint)(pid, std::ptr::null_mut());
                    if r == 0 {
                        return (DONE, String::new());
                    }
                    let back = (self.unlock)(pid, std::ptr::null_mut());
                    let code = match (r, back) {
                        (CUDA_ERROR_NOT_SUPPORTED, 0) => UNSUPPORTED,
                        (_, 0) => UNCHANGED,
                        _ => BROKEN,
                    };
                    (code, format!("the driver couldn't copy the model to system memory (error {r})"))
                }
                Move::Wake => {
                    let r = (self.restore)(pid, std::ptr::null_mut());
                    if r != 0 {
                        return (BROKEN, format!("the driver couldn't copy the model back to the GPU (error {r})"));
                    }
                    match (self.unlock)(pid, std::ptr::null_mut()) {
                        0 => (DONE, String::new()),
                        r => (BROKEN, format!("the driver couldn't let the model run on (error {r})")),
                    }
                }
            }
        }
    }
}

/// When the program was started as the helper: takes one move per line (`park 123`) until
/// its input ends, and answers each with a code and what went wrong. `None` for a normal
/// start. It stays, because setting up the driver takes longer than some moves.
pub fn helper_main(mut args: impl Iterator<Item = String>) -> Option<u8> {
    if args.nth(1).as_deref() != Some(HELPER_FLAG) {
        return None;
    }
    let driver = Driver::load();
    let ready = driver.as_ref().ok().map(Driver::start);
    let input = std::io::stdin();
    let mut line = String::new();
    loop {
        line.clear();
        match input.read_line(&mut line) {
            Ok(0) | Err(_) => return Some(0),
            Ok(_) => {}
        }
        let (code, message) = match (parse(&line), &driver, ready) {
            (None, _, _) => (UNCHANGED, "expected `park` or `wake` and a process id".to_string()),
            (Some(_), Err(e), _) => (UNSUPPORTED, e.clone()),
            (Some((what, _)), _, Some(error)) if error != 0 => {
                (if what == Move::Park { UNSUPPORTED } else { BROKEN }, format!("the NVIDIA driver didn't start (error {error})"))
            }
            (Some((what, pid)), Ok(driver), _) => driver.run(what, pid),
        };
        println!("{code} {}", message.replace('\n', " "));
    }
}

fn parse(line: &str) -> Option<(Move, c_int)> {
    let (what, pid) = line.trim().split_once(' ')?;
    let what = [Move::Park, Move::Wake].into_iter().find(|m| m.word() == what)?;
    Some((what, pid.parse().ok().filter(|p| *p > 1)?))
}

// ---------------------------------------------------------------------------
// The gateway's side
// ---------------------------------------------------------------------------

fn outcome(what: Move, answer: &str) -> Result<(), ParkError> {
    let (code, message) = answer.trim().split_once(' ').unwrap_or((answer.trim(), ""));
    let code = code.parse::<u8>().unwrap_or(BROKEN);
    if code == DONE {
        return Ok(());
    }
    let message = if message.is_empty() { format!("the driver could not {} the model", what.word()) } else { message.to_string() };
    // A model that can't come back is lost, whatever the reason.
    Err(ParkError { unsupported: code == UNSUPPORTED, broken: what == Move::Wake || !matches!(code, UNSUPPORTED | UNCHANGED), message })
}

struct Process {
    input: ChildStdin,
    output: Lines<BufReader<ChildStdout>>,
    _child: Child,
}

/// The helper process, started when it is needed first. One move at a time.
#[derive(Default)]
pub struct Helper {
    process: Mutex<Option<Process>>,
}

impl Helper {
    fn spawn() -> std::io::Result<Process> {
        // `/proc/self/exe` still works when the program's file was replaced by an update.
        let program = if cfg!(target_os = "linux") { "/proc/self/exe".into() } else { std::env::current_exe()? };
        let mut command = Command::new(program);
        command.arg(HELPER_FLAG).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).kill_on_drop(true);
        #[cfg(unix)]
        command.process_group(0);
        let mut child = command.spawn()?;
        let (Some(input), Some(output)) = (child.stdin.take(), child.stdout.take()) else { return Err(std::io::Error::other("no pipes")) };
        Ok(Process { input, output: BufReader::new(output).lines(), _child: child })
    }

    /// Starts it ahead of the first move.
    pub async fn warm(&self) {
        let mut process = self.process.lock().await;
        if process.is_none() {
            *process = Self::spawn().ok();
        }
    }

    /// Copies the model of process `pid` to system memory, or back.
    pub async fn run(&self, what: Move, pid: u32, limit: Duration) -> Result<(), ParkError> {
        let mut place = self.process.lock().await;
        if place.is_none() {
            match Self::spawn() {
                Ok(p) => *place = Some(p),
                Err(e) => return Err(ParkError { unsupported: true, broken: what == Move::Wake, message: format!("the helper didn't start: {e}") }),
            }
        }
        // Taken out: when this is cancelled or fails, the next move gets a new helper.
        let Some(mut process) = place.take() else { return Err(ParkError { unsupported: false, broken: true, message: "no helper".into() }) };
        let ask = async {
            process.input.write_all(format!("{} {pid}\n", what.word()).as_bytes()).await?;
            process.input.flush().await?;
            process.output.next_line().await
        };
        match tokio::time::timeout(limit, ask).await {
            Ok(Ok(Some(answer))) => {
                *place = Some(process);
                outcome(what, &answer)
            }
            Ok(_) => Err(ParkError { unsupported: false, broken: true, message: "the helper ended".into() }),
            Err(_) => Err(ParkError { unsupported: false, broken: true, message: format!("the driver took more than {} s to {} the model", limit.as_secs(), what.word()) }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_normal_start_is_not_the_helper() {
        assert_eq!(helper_main(["anygpt-api".to_string()].into_iter()), None);
        assert_eq!(helper_main(["x".to_string(), "bench".into()].into_iter()), None);
    }

    #[test]
    fn moves() {
        assert_eq!(parse("park 123\n"), Some((Move::Park, 123)));
        assert_eq!(parse("wake 5"), Some((Move::Wake, 5)));
        for wrong in ["", "park", "park -5", "park 1", "park 0", "dance 5", "park 12x"] {
            assert_eq!(parse(wrong), None, "{wrong}");
        }
        assert_eq!(std::mem::size_of::<LockArgs>(), 64);
    }

    #[test]
    fn outcomes() {
        assert_eq!(outcome(Move::Park, "0 "), Ok(()));
        let e = outcome(Move::Park, "3 the driver is too old").unwrap_err();
        assert_eq!((e.unsupported, e.broken, e.message.as_str()), (true, false, "the driver is too old"));
        assert!(!outcome(Move::Park, "4 busy").unwrap_err().broken);
        assert!(outcome(Move::Wake, "4 busy").unwrap_err().broken);
        assert!(outcome(Move::Park, "5").unwrap_err().broken);
        assert!(outcome(Move::Park, "what?").unwrap_err().broken);
    }
}
