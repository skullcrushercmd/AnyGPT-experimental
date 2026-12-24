//! CLI around `apps/api/server/addProvider.ts` (`addOrUpdateProvider`): fetches an
//! OpenAI-compatible provider's `/models` and adds or updates it in providers.json.
//!
//! Usage: `add_provider <providerId> <providerBaseUrl> [apiKey]`
//!
//! The provider API key can also come from the `ADD_PROVIDER_API_KEY` environment
//! variable, which keeps it out of the process list and shell history. The stored
//! entry is printed as JSON with the key redacted. Exits 1 on failure.

use std::process::ExitCode;

use anygpt_api::modules::data_manager::data_manager;
use anygpt_api::modules::db;
use anygpt_api::modules::redaction::redact_token;
use anygpt_api::server::add_provider::{add_or_update_provider, AddProviderPayload};
use serde_json::Value;

const USAGE: &str = "Usage: add_provider <providerId> <providerBaseUrl> [apiKey]\n\nThe API key may instead be given in ADD_PROVIDER_API_KEY.";

#[tokio::main]
async fn main() -> ExitCode {
    let _ = dotenvy::dotenv();
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")))
        .with_writer(std::io::stderr)
        .try_init();

    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") || args.len() < 2 || args.len() > 3 {
        println!("{USAGE}");
        return if args.iter().any(|a| a == "-h" || a == "--help") { ExitCode::SUCCESS } else { ExitCode::from(1) };
    }
    let api_key = args.get(2).cloned().or_else(|| std::env::var("ADD_PROVIDER_API_KEY").ok()).filter(|k| !k.is_empty());
    let payload = AddProviderPayload { provider_id: args[0].clone(), provider_base_url: args[1].clone(), api_key };

    if db::redis().is_some() {
        let _ = db::redis_ready_promise().await;
    }
    let result = add_or_update_provider(&payload).await;
    data_manager().flush_pending_writes().await;
    match result {
        Ok(mut entry) => {
            if let Some(Value::String(key)) = entry.get("apiKey").cloned() {
                entry["apiKey"] = Value::from(redact_token(Some(&key)));
            }
            println!("{}", serde_json::to_string_pretty(&entry).unwrap_or_default());
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("Error adding provider: {error}");
            ExitCode::from(1)
        }
    }
}
