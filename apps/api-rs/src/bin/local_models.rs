//! `local_models`: shows and measures the models on this machine's GPU without the
//! gateway. See `anygpt_api::local_models::bench`.

use std::process::ExitCode;

use anygpt_api::local_models::{bench, park};

fn main() -> ExitCode {
    if let Some(code) = park::helper_main(std::env::args()) {
        return ExitCode::from(code);
    }
    let _ = dotenvy::from_path(".env");
    let filter = tracing_subscriber::EnvFilter::try_from_env("RUST_LOG").unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn"));
    let _ = tracing_subscriber::fmt().with_env_filter(filter).with_target(false).with_writer(std::io::stderr).try_init();
    let runtime = match tokio::runtime::Runtime::new() {
        Ok(runtime) => runtime,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let code = runtime.block_on(bench::main(std::env::args().skip(1).collect()));
    ExitCode::from(code.clamp(0, 255) as u8)
}
