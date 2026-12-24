//! Port of `apps/api/server/generateApiKey.ts` — CLI that creates an admin API key.
//!
//! Usage: `generate_api_key generate <userId>`
//!
//! Prints only a masked key (all but the last 4 characters as `*`), like the TS; the
//! key itself is stored in keys.json / Redis.
//!
//! Fixes: exits with status 1 when generation fails (the TS exited 0), and flushes the
//! data manager's debounced keys.json write before exiting (otherwise the process could
//! end before the new key reached the file).

use std::process::ExitCode;

use anygpt_api::modules::data_manager::data_manager;
use anygpt_api::modules::db;
use anygpt_api::modules::user_data::generate_admin_api_key;

const USAGE: &str = "Usage: generate_api_key [options] [command]\n\nOptions:\n  -h, --help          display help for command\n\nCommands:\n  generate <userId>   Generate an admin key\n  help [command]      display help for command";

/// `apiKey.replace(/.(?=.{4})/g, '*')`
fn mask_key(key: &str) -> String {
    let chars: Vec<char> = key.chars().collect();
    let keep_from = chars.len().saturating_sub(4);
    chars.iter().enumerate().map(|(i, c)| if i < keep_from && !matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}') { '*' } else { *c }).collect()
}

#[tokio::main]
async fn main() -> ExitCode {
    let _ = dotenvy::dotenv();
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")))
        .with_writer(std::io::stderr)
        .try_init();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let user_id = match args.first().map(String::as_str) {
        Some("generate") => match args.get(1) {
            Some(id) => id.clone(),
            None => {
                eprintln!("error: missing required argument 'userId'");
                return ExitCode::from(1);
            }
        },
        None | Some("-h") | Some("--help") | Some("help") => {
            println!("{USAGE}");
            return if args.is_empty() { ExitCode::from(1) } else { ExitCode::SUCCESS };
        }
        Some(other) => {
            eprintln!("error: unknown command '{other}'");
            return ExitCode::from(1);
        }
    };

    // Like ioredis' offline queue in the TS: give a configured Redis the chance to
    // connect so the key is written there, not only to the file.
    if db::redis().is_some() {
        let _ = db::redis_ready_promise().await;
    }

    let result = generate_admin_api_key(&user_id).await;
    data_manager().flush_pending_writes().await;
    match result {
        Ok(api_key) => {
            println!("Generated API key for user: {user_id} Key (masked): {}", mask_key(&api_key));
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("Error generating API key: {error}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_all_but_last_four() {
        assert_eq!(mask_key("abcdef123456"), "********3456");
        assert_eq!(mask_key("abc"), "abc");
    }
}
