//! Port of `modules/logger.ts`: level-filtered logging with `[LEVEL]` prefixes.
//! `LOG_LEVEL` = debug|info|warn|error|silent (default info in production, debug otherwise).

use once_cell::sync::Lazy;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum LogLevel {
    Debug = 10,
    Info = 20,
    Warn = 30,
    Error = 40,
    Silent = 50,
}

pub static CURRENT_LEVEL: Lazy<LogLevel> = Lazy::new(|| {
    let raw = std::env::var("LOG_LEVEL").unwrap_or_default().to_lowercase();
    match raw.trim() {
        "debug" => LogLevel::Debug,
        "info" => LogLevel::Info,
        "warn" => LogLevel::Warn,
        "error" => LogLevel::Error,
        "silent" => LogLevel::Silent,
        _ => {
            if std::env::var("NODE_ENV").unwrap_or_default().to_lowercase() == "production" {
                LogLevel::Info
            } else {
                LogLevel::Debug
            }
        }
    }
});

pub fn should_log(level: LogLevel) -> bool {
    level >= *CURRENT_LEVEL
}

#[macro_export]
macro_rules! log_debug { ($($t:tt)*) => { if $crate::modules::logger::should_log($crate::modules::logger::LogLevel::Debug) { eprintln!("[DEBUG] {}", format!($($t)*)); } } }
#[macro_export]
macro_rules! log_info { ($($t:tt)*) => { if $crate::modules::logger::should_log($crate::modules::logger::LogLevel::Info) { println!("[INFO] {}", format!($($t)*)); } } }
#[macro_export]
macro_rules! log_warn { ($($t:tt)*) => { if $crate::modules::logger::should_log($crate::modules::logger::LogLevel::Warn) { eprintln!("[WARN] {}", format!($($t)*)); } } }
#[macro_export]
macro_rules! log_error { ($($t:tt)*) => { if $crate::modules::logger::should_log($crate::modules::logger::LogLevel::Error) { eprintln!("[ERROR] {}", format!($($t)*)); } } }
