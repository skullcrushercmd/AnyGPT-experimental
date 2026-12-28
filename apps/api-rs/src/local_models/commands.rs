//! `local_models pull`, `search`, `list` and `remove`: the command line for getting
//! models. It works with or without a running gateway, and tells one when there is one.

use std::io::{IsTerminal, Write};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::config::Config;
use super::download::Progress;
use super::fit::gb;
use super::pull::{self, Wish};
use super::store::{self, Kind};
use super::{client, engine, pulls, Link};

/// The options that follow the words.
#[derive(Debug, Default)]
pub struct Options {
    pub name: Option<String>,
    pub kind: Option<Kind>,
    /// Only say what would be downloaded.
    pub plan: bool,
    pub json: bool,
}

/// Asks the gateway that runs on this machine, when there is one.
async fn gateway(config: &Config, page: &str, body: Value) -> Option<(u16, Value)> {
    let link: Link = serde_json::from_slice(&std::fs::read(config.state_dir.join("runtime.json")).ok()?).ok()?;
    let answer = client().post(format!("{}{page}", link.base)).bearer_auth(&link.key).json(&body).timeout(Duration::from_secs(60)).send().await.ok()?;
    Some((answer.status().as_u16(), answer.json().await.unwrap_or(Value::Null)))
}

fn show_plan(plan: &Value) {
    let text = |k: &str| plan[k].as_str().unwrap_or("").to_string();
    let bytes = |v: &Value| gb(v.as_u64().unwrap_or(0));
    println!("{}  ({})", text("id"), text("kind"));
    println!("  From:     {}{}", text("source"), plan["license"].as_str().map_or(String::new(), |l| format!(", license {l}")));
    for f in plan["files"].as_array().into_iter().flatten() {
        println!("  {:<9} {}  {}", if f["role"] == "model" || f["role"] == "diffusion-model" { "Model:" } else { "With:" }, bytes(&f["bytes"]), f["from"].as_str().unwrap_or(""));
    }
    if let Some(p) = plan.get("program") {
        println!("  Program:  {}  {}, installed once for all models of its kind", bytes(&p["bytes"]), p["name"].as_str().unwrap_or(""));
    }
    for note in plan["notes"].as_array().into_iter().flatten() {
        println!("  Note:     {}", note.as_str().unwrap_or(""));
    }
}

/// Shows how far a download is until it is dropped.
async fn watch(progress: Arc<Progress>) {
    let terminal = std::io::stderr().is_terminal();
    let every = Duration::from_millis(if terminal { 500 } else { 10_000 });
    let mut before = (Instant::now(), progress.done.load(Ordering::Relaxed));
    let mut speed = 0.0;
    loop {
        tokio::time::sleep(every).await;
        let (total, done) = (progress.total.load(Ordering::Relaxed), progress.done.load(Ordering::Relaxed));
        let now = Instant::now();
        let this = done.saturating_sub(before.1) as f64 / now.duration_since(before.0).as_secs_f64().max(0.001);
        speed = if speed == 0.0 { this } else { speed * 0.8 + this * 0.2 };
        before = (now, done);
        let left = if speed > 1e4 { (total.saturating_sub(done) as f64 / speed) as u64 } else { 0 };
        let left = if left == 0 { String::new() } else { format!(", {}:{:02} left", left / 60, left % 60) };
        let line = format!("  {} of {}, {:.0} MB/s{left}", gb(done.min(total)), gb(total), speed / 1e6);
        if terminal {
            eprint!("\r{line:<70}");
            let _ = std::io::stderr().flush();
        } else {
            eprintln!("{line}");
        }
    }
}

/// How to use a model, in one line that can be tried.
fn use_it(id: &str, kind: Kind) -> String {
    match kind {
        Kind::Text => format!("Use it as \"model\": \"{id}\" with /v1/chat/completions."),
        Kind::Image => format!("Use it as \"model\": \"{id}\" with /v1/images/generations and /v1/images/edits."),
        Kind::Video => format!("Use it as \"model\": \"{id}\" with /v1/videos."),
        Kind::Speech => format!("Use it as \"model\": \"{id}\" with /v1/audio/speech."),
        Kind::Transcription => format!("Use it as \"model\": \"{id}\" with /v1/audio/transcriptions."),
    }
}

pub async fn pull(config: Config, what: &str, options: Options) -> Result<(), String> {
    let machine = engine::detect(&config).await?;
    let hub = pulls::hub()?;
    let plan = pulls::plan(&hub, &config, &machine, &Wish { what: what.into(), name: options.name }).await?;
    let shown = pulls::shown(&plan, &config, &machine);
    if options.json {
        println!("{shown}");
    } else {
        show_plan(&shown);
    }
    if options.plan {
        return Ok(());
    }
    let progress = Arc::new(Progress::default());
    let bar = tokio::spawn(watch(progress.clone()));
    let result = pulls::run(&hub, &plan, &config, &machine, &progress).await;
    bar.abort();
    if std::io::stderr().is_terminal() {
        eprint!("\r{:<70}\r", "");
    }
    result?;
    let id = shown["id"].as_str().unwrap_or("").to_string();
    let there = gateway(&config, "/rescan", json!({})).await.is_some_and(|(status, _)| status == 200);
    let when = match (there, super::config::from_env().is_some()) {
        (true, _) => "AnyGPT serves it now.",
        (false, true) => "AnyGPT serves it from its next start on.",
        (false, false) => "Put LOCAL_MODELS=1 into apps/api/.env, and AnyGPT serves it from its next start on.",
    };
    println!("{id} is here ({}). {when}\n{}", gb(plan.record.bytes()), use_it(&id, plan.record.kind));
    Ok(())
}

pub async fn search(words: &str, options: Options) -> Result<(), String> {
    let hits = pull::search(&pulls::hub()?, words, options.kind).await?;
    if options.json {
        println!("{}", json!(hits));
        return Ok(());
    }
    if hits.is_empty() {
        println!("Nothing was found for {words}.");
    }
    let (known, others): (Vec<_>, Vec<_>) = hits.iter().partition(|h| h["known"] == true);
    let text = |h: &Value, k: &str| h[k].as_str().unwrap_or("").to_string();
    if !known.is_empty() {
        println!("Ready to pull by name:");
        known.iter().for_each(|h| println!("  {:<24} {:<14} {}", text(h, "id"), text(h, "kind"), text(h, "about")));
    }
    if !others.is_empty() {
        println!("On Hugging Face, most downloaded first:");
        for h in others {
            let why = if h["runs"] != true { "  doesn't run here yet" } else if h["gated"] == true { "  needs your token" } else { "" };
            println!("  {:<60} {:<14}{why}", text(h, "id"), text(h, "kind"));
        }
    }
    Ok(())
}

pub fn list(config: &Config, options: &Options) {
    let all = store::records(&config.downloads);
    if options.json {
        println!("{}", json!(all));
        return;
    }
    if all.is_empty() {
        println!("Nothing was pulled into {} yet.", config.downloads.display());
        return;
    }
    println!("Pulled into {}:", config.downloads.display());
    for r in &all {
        println!("  {}{:<40} {:<14} {:>9}  {}", config.prefix, r.id, r.kind.word(), gb(r.bytes()), r.source);
    }
}

pub async fn remove(config: &Config, name: &str) -> Result<(), String> {
    // The gateway ends the model first when it runs.
    if let Some((status, answer)) = gateway(config, "/remove", json!({ "model": name })).await {
        return match status {
            200 => {
                println!("{} is gone, {} are free again.", answer["model"].as_str().unwrap_or(name), gb(answer["freedBytes"].as_u64().unwrap_or(0)));
                Ok(())
            }
            _ => Err(answer["error"]["message"].as_str().unwrap_or("The gateway didn't say why.").to_string()),
        };
    }
    let id = name.to_lowercase();
    let id = id.strip_prefix(&config.prefix).unwrap_or(&id);
    let freed = store::remove(&config.downloads, id)?;
    println!("{}{id} is gone, {} are free again.", config.prefix, gb(freed));
    Ok(())
}

