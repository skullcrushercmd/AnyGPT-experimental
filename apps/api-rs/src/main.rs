//! `anygpt-api`: the API gateway server (port of `apps/api/server.launcher.bun.ts`,
//! `server.bun.ts` and `server.ts`).
//!
//! Loads `.env` (or `.env.test` under `NODE_ENV=test`) before anything reads the
//! environment, takes the launch lock (exit 75 when another launcher owns the port),
//! then either runs the server in this process on a multi-threaded runtime
//! (`CLUSTER_WORKERS` threads) or, with `CLUSTER_MODE=process`, supervises worker
//! processes. See `server::launcher` for the clustering decision.

use std::process::ExitCode;

use anygpt_api::local_models::park;
use anygpt_api::server::{bootstrap, launcher};

fn init_tracing() {
    use std::io::IsTerminal;
    let filter = tracing_subscriber::EnvFilter::try_from_env("RUST_LOG").unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .with_ansi(std::io::stdout().is_terminal())
        .with_writer(std::io::stdout)
        .try_init();
}

fn main() -> ExitCode {
    // Started to move a local model on or off the GPU, nothing else.
    if let Some(code) = park::helper_main(std::env::args()) {
        return ExitCode::from(code);
    }
    bootstrap::mark_process_start();
    let env_path = bootstrap::load_env_file();
    init_tracing();
    tracing::debug!("Environment file: {}", env_path.display());

    let is_worker = std::env::var("BUN_WORKER_MODE").ok().as_deref() == Some("1");
    let lock_enabled = std::env::var("ANYGPT_LAUNCH_LOCK").ok().as_deref() != Some("0");
    let lock = if !is_worker && lock_enabled {
        match launcher::acquire_launch_lock() {
            Ok(lock) => Some(lock),
            Err(pid) => {
                tracing::warn!(
                    "[Launcher] Another AnyGPT API launcher already owns port {} for {} (pid {pid}). Exiting duplicate launcher.",
                    std::env::var("PORT").unwrap_or_else(|_| "3000".into()),
                    std::env::var("NODE_ENV").unwrap_or_else(|_| "unknown".into()),
                );
                return ExitCode::from(75);
            }
        }
    } else {
        None
    };

    match launcher::launch_mode() {
        launcher::LaunchMode::Processes(workers) => {
            let code = launcher::run_process_supervisor(workers);
            drop(lock);
            ExitCode::from(code.clamp(0, 255) as u8)
        }
        launcher::LaunchMode::Threads(threads) => {
            let mut builder = tokio::runtime::Builder::new_multi_thread();
            builder.enable_all().thread_name("anygpt-api");
            if let Some(n) = threads {
                builder.worker_threads(n);
            }
            let rt = match builder.build() {
                Ok(rt) => rt,
                Err(err) => {
                    eprintln!("[Server] Fatal startup error: {err}");
                    return ExitCode::from(1);
                }
            };
            if !is_worker {
                let _guard = rt.enter();
                launcher::write_launcher_observability(launcher::requested_workers(), "thread");
            }
            // The server leaves through `std::process::exit` (no destructors), so the
            // lock is released by an exit hook.
            if let Some(lock) = lock {
                bootstrap::on_exit(Box::new(move || lock.release()));
            }
            rt.block_on(bootstrap::boot());
            bootstrap::run_exit_hooks();
            ExitCode::SUCCESS
        }
    }
}
