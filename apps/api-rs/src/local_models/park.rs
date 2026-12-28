//! Parks a model in system memory and brings it back, with the NVIDIA driver's
//! checkpoint calls (`cuCheckpointProcess*`, Linux, driver 570 or later): the driver
//! copies everything a program holds on the GPU to system memory and frees the GPU; the
//! program itself keeps running and doesn't notice. Coming back is one copy over PCIe,
//! with the context the model had already read still in place.
//!
//! The calls are made by a short-lived copy of this program (`--gpu-process park <pid>`),
//! never by the gateway itself: whatever happens in the driver can't take the gateway
//! down, and a call that hangs can be ended.

use std::ffi::{c_int, c_uint, c_void, CString};
use std::time::Duration;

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

    fn run(&self, what: Move, pid: c_int) -> (u8, String) {
        // SAFETY: called with a process id and arguments of the documented layout, or none.
        unsafe {
            let ready = (self.init)(0);
            if ready != 0 {
                let code = if what == Move::Park { UNSUPPORTED } else { BROKEN };
                return (code, format!("the NVIDIA driver didn't start (error {ready})"));
            }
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

/// When the program was started as the helper: do that one thing and return its exit
/// code. `None` for a normal start.
pub fn helper_main(args: impl Iterator<Item = String>) -> Option<u8> {
    let args: Vec<String> = args.skip(1).take(3).collect();
    if args.first().map(String::as_str) != Some(HELPER_FLAG) {
        return None;
    }
    let what = match args.get(1).map(String::as_str) {
        Some("park") => Move::Park,
        Some("wake") => Move::Wake,
        _ => {
            eprintln!("expected park or wake");
            return Some(UNCHANGED);
        }
    };
    let Some(pid) = args.get(2).and_then(|p| p.parse::<c_int>().ok()).filter(|p| *p > 1) else {
        eprintln!("expected a process id");
        return Some(UNCHANGED);
    };
    let (code, message) = match Driver::load() {
        Ok(driver) => driver.run(what, pid),
        Err(e) => (UNSUPPORTED, e),
    };
    if !message.is_empty() {
        eprintln!("{message}");
    }
    Some(code)
}

// ---------------------------------------------------------------------------
// The gateway's side
// ---------------------------------------------------------------------------

fn outcome(what: Move, code: Option<i32>, stderr: &str) -> Result<(), ParkError> {
    let said = stderr.lines().rev().map(str::trim).find(|l| !l.is_empty()).unwrap_or("").to_string();
    let message = if said.is_empty() { format!("could not {} the model (exit {code:?})", what.word()) } else { said };
    match code {
        Some(0) => Ok(()),
        Some(c) if c == i32::from(UNSUPPORTED) => Err(ParkError { unsupported: true, broken: what == Move::Wake, message }),
        Some(c) if c == i32::from(UNCHANGED) => Err(ParkError { unsupported: false, broken: what == Move::Wake, message }),
        _ => Err(ParkError { unsupported: false, broken: true, message }),
    }
}

/// Copies the model of process `pid` to system memory, or back.
pub async fn move_process(what: Move, pid: u32, limit: Duration) -> Result<(), ParkError> {
    // `/proc/self/exe` still works when the program's file was replaced by an update.
    let program = if cfg!(target_os = "linux") { "/proc/self/exe".into() } else { std::env::current_exe().unwrap_or_default() };
    let mut command = tokio::process::Command::new(&program);
    command.arg(HELPER_FLAG).arg(what.word()).arg(pid.to_string());
    command.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::piped()).kill_on_drop(true);
    match tokio::time::timeout(limit, command.output()).await {
        Ok(Ok(out)) => outcome(what, out.status.code(), &String::from_utf8_lossy(&out.stderr)),
        Ok(Err(e)) => Err(ParkError { unsupported: true, broken: what == Move::Wake, message: format!("the helper didn't start: {e}") }),
        Err(_) => Err(ParkError { unsupported: false, broken: true, message: format!("the driver took more than {} s to {} the model", limit.as_secs(), what.word()) }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_normal_start_is_not_the_helper() {
        assert_eq!(helper_main(["anygpt-api".to_string()].into_iter()), None);
        assert_eq!(helper_main(["x".to_string(), HELPER_FLAG.into(), "dance".into(), "5".into()].into_iter()), Some(UNCHANGED));
        assert_eq!(helper_main(["x".to_string(), HELPER_FLAG.into(), "park".into(), "-5".into()].into_iter()), Some(UNCHANGED));
    }

    #[test]
    fn outcomes() {
        assert_eq!(outcome(Move::Park, Some(0), ""), Ok(()));
        let e = outcome(Move::Park, Some(3), "noise\nthe driver is too old\n\n").unwrap_err();
        assert_eq!((e.unsupported, e.broken, e.message.as_str()), (true, false, "the driver is too old"));
        assert!(!outcome(Move::Park, Some(4), "").unwrap_err().broken);
        assert!(outcome(Move::Wake, Some(4), "").unwrap_err().broken);
        assert!(outcome(Move::Park, None, "").unwrap_err().broken);
        assert_eq!(std::mem::size_of::<LockArgs>(), 64);
    }
}
