//! Minimal systemd notification support (`sd_notify(3)`), so the Rust units can use
//! `Type=notify` and `WatchdogSec=` for real: `READY=1` once the server listens,
//! `STOPPING=1` when draining starts, `WATCHDOG=1` every `WATCHDOG_USEC / 2`, and
//! `STATUS=` lines. Does nothing when `NOTIFY_SOCKET` isn't set.

use std::time::Duration;

/// Send one notification datagram (e.g. `"READY=1"`). Errors are ignored.
pub fn notify(message: &str) {
    #[cfg(unix)]
    {
        let Some(path) = std::env::var_os("NOTIFY_SOCKET") else { return };
        let Ok(sock) = std::os::unix::net::UnixDatagram::unbound() else { return };
        let bytes = path.as_encoded_bytes();
        #[cfg(target_os = "linux")]
        if let Some(name) = bytes.strip_prefix(b"@") {
            use std::os::linux::net::SocketAddrExt;
            if let Ok(addr) = std::os::unix::net::SocketAddr::from_abstract_name(name) {
                let _ = sock.send_to_addr(message.as_bytes(), &addr);
            }
            return;
        }
        let _ = sock.send_to(message.as_bytes(), std::path::Path::new(&path));
    }
    #[cfg(not(unix))]
    let _ = message;
}

/// The watchdog interval systemd expects pings at (half of `WATCHDOG_USEC`), when the
/// watchdog applies to this process.
pub fn watchdog_interval() -> Option<Duration> {
    let usec: u64 = std::env::var("WATCHDOG_USEC").ok()?.trim().parse().ok()?;
    if let Some(pid) = std::env::var("WATCHDOG_PID").ok().and_then(|p| p.trim().parse::<u32>().ok()) {
        if pid != std::process::id() {
            return None;
        }
    }
    (usec > 0).then(|| Duration::from_micros(usec / 2).max(Duration::from_millis(100)))
}

/// Send `READY=1` (+ status) and start the watchdog pinger on the current runtime.
pub fn ready(status: &str) {
    notify(&format!("READY=1\nSTATUS={status}\nMAINPID={}", std::process::id()));
    if let (Some(every), Ok(handle)) = (watchdog_interval(), tokio::runtime::Handle::try_current()) {
        handle.spawn(async move {
            let mut tick = tokio::time::interval(every);
            loop {
                tick.tick().await;
                notify("WATCHDOG=1");
            }
        });
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    #[test]
    fn notifies_a_path_socket() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("notify.sock");
        let server = std::os::unix::net::UnixDatagram::bind(&path).unwrap();
        std::env::set_var("NOTIFY_SOCKET", &path);
        super::notify("READY=1");
        std::env::remove_var("NOTIFY_SOCKET");
        let mut buf = [0u8; 64];
        let n = server.recv(&mut buf).unwrap();
        assert_eq!(&buf[..n], b"READY=1");
    }
}
