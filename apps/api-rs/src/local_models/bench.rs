//! `local_models check` shows what the gateway would use on this machine, and
//! `local_models bench` measures how fast it switches between models. Both run without
//! the gateway, its Redis or its keys.

use std::time::{Duration, Instant};

use futures_util::StreamExt;
use serde_json::{json, Value};

use super::config::{self, Config};
use super::store::Kind;
use super::{client, commands, link, runtime, Link};

const USAGE: &str = "\
Local models of AnyGPT.

  local_models pull MODEL                get a model from Hugging Face or Ollama's library
      --plan                             only say what would be downloaded
      --name NAME                        the name it gets here
  local_models search WORDS              look for models
      --kind KIND                        text, image, video, speech or transcription
  local_models list                      what was pulled
  local_models remove NAME               delete a model that was pulled
  local_models check                     what is on this machine
  local_models bench [model model ...]   measure switching (default: the two smallest)
      --rounds N                         switches per model (default 5)
      --json FILE                        write the results there

Settings are the LOCAL_MODELS_* variables, also from .env in this folder.";

struct Answer {
    first_ms: u64,
    all_ms: u64,
    tokens: u64,
    per_second: f64,
    finished: bool,
}

/// One request, streamed.
async fn ask(link: &Link, model: &str, words: &str, max_tokens: u64) -> Result<Answer, String> {
    let body = json!({
        "model": model,
        "messages": [{ "role": "user", "content": words }],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    let begin = Instant::now();
    let answer = client().post(format!("{}/v1/chat/completions", link.base)).bearer_auth(&link.key).json(&body).send().await.map_err(|e| e.to_string())?;
    if !answer.status().is_success() {
        let v: Value = answer.json().await.unwrap_or(Value::Null);
        return Err(v["error"]["message"].as_str().unwrap_or("no reason given").to_string());
    }
    let mut out = Answer { first_ms: 0, all_ms: 0, tokens: 0, per_second: 0.0, finished: false };
    let mut stream = answer.bytes_stream();
    let mut rest = String::new();
    while let Some(chunk) = stream.next().await {
        rest.push_str(&String::from_utf8_lossy(&chunk.map_err(|e| e.to_string())?));
        while let Some(end) = rest.find('\n') {
            let line: String = rest.drain(..=end).collect();
            let Some(data) = line.trim().strip_prefix("data: ") else { continue };
            if data == "[DONE]" {
                out.finished = true;
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
            if out.first_ms == 0 && v["choices"][0]["delta"].is_object() {
                let delta = &v["choices"][0]["delta"];
                if ["content", "reasoning_content"].iter().any(|k| delta[*k].as_str().is_some_and(|t| !t.is_empty())) {
                    out.first_ms = begin.elapsed().as_millis() as u64;
                }
            }
            if let Some(n) = v["usage"]["completion_tokens"].as_u64() {
                out.tokens = n;
            }
            if let Some(n) = v["timings"]["predicted_per_second"].as_f64() {
                out.per_second = n;
            }
        }
    }
    out.all_ms = begin.elapsed().as_millis() as u64;
    if out.first_ms == 0 {
        out.first_ms = out.all_ms;
    }
    Ok(out)
}

/// The models that can hold a conversation.
fn chats(link: &Link) -> Vec<String> {
    link.models.iter().filter(|m| m.capabilities.iter().any(|c| c == "tool_calling")).map(|m| m.id.clone()).collect()
}

async fn status() -> Value {
    runtime::call(reqwest::Method::GET, "/status", None).await.1
}

fn show(status: &Value) {
    if let Some(engine) = status["engine"].as_str() {
        println!("llama-server: {engine}");
    }
    for d in status["devices"].as_array().into_iter().flatten() {
        println!("Device:       {} {} ({})", d["name"].as_str().unwrap_or(""), d["label"].as_str().unwrap_or(""), super::fit::gb(d["bytes"].as_u64().unwrap_or(0)));
    }
    if status["driver"].as_u64().unwrap_or(0) > 0 {
        println!("Driver:       {}", status["driver"]);
    }
    if status["running"] == json!(true) {
        let parks = status["parking"] == json!(true);
        println!("Switching:    {}", if parks { "models wait in system memory" } else { "models are stopped and started from their files" });
    }
    for p in status["problems"].as_array().into_iter().flatten() {
        println!("Problem:      {}", p.as_str().unwrap_or(""));
    }
}

async fn check(config: Config) -> i32 {
    runtime::start_with(config).await;
    let s = status().await;
    show(&s);
    let models = s["models"].as_array().cloned().unwrap_or_default();
    println!("\n{} model(s) that can be served:", models.len());
    let chats = link().map(|l| chats(&l)).unwrap_or_default();
    for m in &models {
        let id = m["id"].as_str().unwrap_or("");
        println!("  {id}  {}{}", super::fit::gb(m["bytes"].as_u64().unwrap_or(0)), if chats.iter().any(|c| c == id) { "  chat" } else { "" });
    }
    let not = s["unavailable"].as_array().cloned().unwrap_or_default();
    if !not.is_empty() {
        println!("\nNot served:");
        for m in &not {
            println!("  {}: {}", m["id"].as_str().unwrap_or(""), m["problem"].as_str().unwrap_or(""));
        }
    }
    runtime::stop().await;
    i32::from(models.is_empty())
}

#[derive(Default)]
struct Times(Vec<u64>);

impl Times {
    fn middle(&self) -> u64 {
        let mut v = self.0.clone();
        v.sort_unstable();
        v.get(v.len() / 2).copied().unwrap_or(0)
    }
    fn json(&self) -> Value {
        json!({ "medianMs": self.middle(), "ms": self.0 })
    }
}

impl std::fmt::Display for Times {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Some(least), Some(most)) = (self.0.iter().min(), self.0.iter().max()) else { return f.write_str("not measured") };
        write!(f, "{} ms ({} to {} ms, {} times)", self.middle(), least, most, self.0.len())
    }
}

/// The last switch to a model: where it came from, and how long the move alone took.
async fn last_switch(model: &str) -> (String, u64) {
    let s = status().await;
    let line = s["switches"].as_array().into_iter().flatten().find(|l| l["model"] == model).cloned().unwrap_or(Value::Null);
    (line["from"].as_str().unwrap_or("?").to_string(), line["movedMs"].as_u64().unwrap_or(0))
}

async fn bench(mut config: Config, names: Vec<String>, rounds: usize, file: Option<String>) -> Result<(), String> {
    // One at a time, or small models would stay on the GPU together and nothing switched.
    if config.max_loaded == 0 {
        config.max_loaded = 1;
    }
    let park_idle = config.park_idle_ms;
    runtime::start_with(config).await;
    let s = status().await;
    show(&s);
    let link = link().ok_or("local models didn't start")?;
    let mut models: Vec<(String, u64)> = s["models"].as_array().into_iter().flatten().filter_map(|m| Some((m["id"].as_str()?.to_string(), m["bytes"].as_u64()?))).collect();
    if names.is_empty() {
        let chats = chats(&link);
        models.retain(|(id, _)| chats.contains(id));
        models.sort_by_key(|(_, bytes)| *bytes);
        models.truncate(2);
    } else {
        let wanted: Vec<String> = names.iter().map(|n| n.to_lowercase()).collect();
        for w in &wanted {
            if !models.iter().any(|(id, _)| id == w) {
                return Err(format!("there is no local model {w}; `local_models check` lists them"));
            }
        }
        models.retain(|(id, _)| wanted.contains(id));
    }
    if models.len() < 2 {
        return Err("switching needs two chat models on this machine".into());
    }
    println!();
    let mut results = Vec::new();
    let mut first: Vec<(u64, u64)> = Vec::new();
    let hello = "Say hello.";
    for (id, bytes) in &models {
        let a = ask(&link, id, hello, 1).await.map_err(|e| format!("{id}: {e}"))?;
        let (_, moved) = last_switch(id).await;
        first.push((a.first_ms, moved));
        println!("{id} ({}): first answer after {} ms, {moved} ms of it loading", super::fit::gb(*bytes), a.first_ms);
    }
    let mut from_file: Vec<Times> = models.iter().map(|_| Times::default()).collect();
    let mut from_memory: Vec<Times> = models.iter().map(|_| Times::default()).collect();
    for _ in 0..rounds {
        for (i, (id, _)) in models.iter().enumerate() {
            let a = ask(&link, id, hello, 1).await.map_err(|e| format!("{id}: {e}"))?;
            let (from, _) = last_switch(id).await;
            if from == "memory" { &mut from_memory[i] } else { &mut from_file[i] }.0.push(a.first_ms);
        }
    }
    // After a pause the model that is on the GPU has already been cleared off it.
    let mut after_pause: Vec<Times> = models.iter().map(|_| Times::default()).collect();
    let parks = status().await["parking"] == json!(true) && park_idle > 0;
    if parks {
        // The first round shows it that models take turns.
        for round in 0..3 {
            for (i, (id, _)) in models.iter().enumerate() {
                tokio::time::sleep(Duration::from_millis(park_idle + 2_000)).await;
                let a = ask(&link, id, hello, 1).await?;
                if round > 0 {
                    after_pause[i].0.push(a.first_ms);
                }
            }
        }
    }
    let mut speed = Vec::new();
    for (id, _) in &models {
        speed.push(ask(&link, id, "Write a short story about a lighthouse.", 128).await?.per_second);
    }
    println!("\nFrom asking for another model to its first word:");
    for (i, (id, _)) in models.iter().enumerate() {
        println!("  {id}");
        if !from_memory[i].0.is_empty() {
            println!("    from system memory: {}", from_memory[i]);
        }
        if !from_file[i].0.is_empty() {
            println!("    from its file:      {}", from_file[i]);
        }
        if parks {
            println!("    after a pause:      {}", after_pause[i]);
        }
        println!("    writes {:.0} tokens a second", speed[i]);
        results.push(json!({
            "model": id, "bytes": models[i].1, "firstMs": first[i].0, "firstLoadMs": first[i].1,
            "fromMemory": from_memory[i].json(), "fromFile": from_file[i].json(), "afterPause": after_pause[i].json(), "tokensPerSecond": speed[i],
        }));
    }
    // A switch while the other model still answers.
    let (a, b) = (&models[0].0, &models[1].0);
    let long = ask(&link, a, "Count from 1 to 500, separated by commas.", 300);
    let other = async {
        tokio::time::sleep(Duration::from_millis(300)).await;
        ask(&link, b, hello, 1).await
    };
    let (long, other) = tokio::join!(long, other);
    let (long, other) = (long?, other?);
    let whole = long.finished && long.tokens > 1;
    println!("\nAsked for {b} while {a} was answering: that answer {} ({} tokens), {b} followed after {} ms.", if whole { "was finished first" } else { "WAS CUT OFF" }, long.tokens, other.first_ms);
    let out = json!({
        "devices": s["devices"], "driver": s["driver"], "parking": parks, "rounds": rounds, "models": results,
        "running": { "finished": whole, "tokens": long.tokens, "otherAfterMs": other.first_ms },
        "switches": status().await["switches"],
    });
    if let Some(file) = file {
        std::fs::write(&file, serde_json::to_vec_pretty(&out).unwrap_or_default()).map_err(|e| format!("{file}: {e}"))?;
        println!("\nResults are in {file}.");
    }
    if whole { Ok(()) } else { Err("a running answer was cut off".into()) }
}

/// The command line. Returns the exit code.
pub async fn main(args: Vec<String>) -> i32 {
    let mut names = Vec::new();
    let mut options = commands::Options::default();
    let mut rounds = 5usize;
    let mut file = None;
    let mut args = args.into_iter();
    let what = args.next().unwrap_or_default();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--rounds" => rounds = args.next().and_then(|n| n.parse().ok()).unwrap_or(rounds).clamp(1, 100),
            "--json" if what == "bench" => file = args.next(),
            "--json" => options.json = true,
            "--plan" => options.plan = true,
            "--name" => options.name = args.next(),
            "--kind" => match args.next().as_deref().and_then(Kind::parse) {
                Some(kind) => options.kind = Some(kind),
                None => {
                    eprintln!("--kind is text, image, video, speech or transcription.");
                    return 2;
                }
            },
            _ => names.push(a),
        }
    }
    // Asking for it here is reason enough to turn it on.
    let config = config::read(&|name| if name == "LOCAL_MODELS" { Some("1".into()) } else { std::env::var(name).ok() });
    let Some(config) = config else { return 2 };
    let done = |result: Result<(), String>| match result {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("{e}");
            1
        }
    };
    match what.as_str() {
        "check" => check(config).await,
        "pull" if names.len() == 1 => done(commands::pull(config, &names[0], options).await),
        "search" if !names.is_empty() || options.kind.is_some() => done(commands::search(&names.join(" "), options).await),
        "list" => {
            commands::list(&config, &options);
            0
        }
        "remove" if names.len() == 1 => done(commands::remove(&config, &names[0]).await),
        "bench" => {
            let result = bench(config, names, rounds, file).await;
            runtime::stop().await;
            match result {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("\nIt didn't work: {e}");
                    1
                }
            }
        }
        _ => {
            println!("{USAGE}");
            2
        }
    }
}
