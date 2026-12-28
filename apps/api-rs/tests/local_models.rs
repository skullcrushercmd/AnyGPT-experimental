//! The real `anygpt-api` binary with models on "its GPU". `llama-server`, `nvidia-smi` and
//! the NVIDIA driver library are stand-ins (a Python script and a small C library), so the
//! test runs without a GPU: the stand-in server says which model answered, and a parked
//! model is a stopped process that can't answer until it was brought back.
//!
//! Needs `python3` and `cc`; without them the test says so and passes.
#![cfg(target_os = "linux")]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

const USER_KEY: &str = "local-user-key-0123456789abcdef";
const ADMIN_KEY: &str = "local-admin-key-0123456789abcdef";
const FREE_KEY: &str = "local-free-key-0123456789abcdef";
const NO_LOCAL_KEY: &str = "local-none-key-0123456789abcdef";
const API_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../api");

const LLAMA_SERVER: &str = r#"#!/usr/bin/env python3
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
if "--list-devices" in args:
    print("Available devices:\n  CUDA0: NVIDIA GeForce RTX 4090 (24564 MiB, 24000 MiB free)")
    sys.exit(0)
opt = {args[i]: args[i + 1] for i in range(len(args) - 1)}
model = os.path.basename(opt["-m"]).rsplit("-Q", 1)[0]
key = os.environ["LLAMA_API_KEY"]
assert key not in " ".join(args)
assert not [k for k in os.environ if "SECRET" in k or "REDIS" in k]
with open(os.path.join(os.path.dirname(os.path.realpath(sys.argv[0])), "starts.log"), "a") as f:
    f.write("%s %d %s\n" % (model, os.getpid(), " ".join(args)))
if model.startswith("Broken"):
    print("llama_model_load: error loading model: unknown model architecture: 'zeta'", file=sys.stderr)
    sys.exit(1)
time.sleep(0.3)
print("load_tensors:        CUDA0 model buffer size =  4000.00 MiB", flush=True)
print("llama_kv_cache:      CUDA0 KV buffer size =   500.00 MiB", flush=True)

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def send(self, status, body):
        b = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        self.send(200 if self.path == "/health" else 404, {"status": "ok"})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers.get("Authorization") != "Bearer " + key:
            return self.send(401, {"error": {"message": "Invalid API Key", "code": 401}})
        if self.path == "/v1/embeddings":
            return self.send(200, {"object": "list", "model": body["model"], "data": [{"object": "embedding", "index": 0, "embedding": [0.5, 1.5]}], "usage": {"prompt_tokens": 2, "total_tokens": 2}})
        if self.path != "/v1/chat/completions":
            return self.send(404, {"error": {"message": "no such route " + self.path, "code": 404}})
        said = body["messages"][-1]["content"]
        if said == "crash":
            os._exit(9)
        if said == "too long":
            return self.send(400, {"error": {"code": 400, "message": "the request exceeds the available context size", "type": "exceed_context_size_error"}})
        text = "hello from " + model
        if not body.get("stream"):
            return self.send(200, {"id": "x", "object": "chat.completion", "created": 1, "model": body["model"], "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6}})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        words = ["w%d " % i for i in range(20)] if said == "slow" else text.split(" ")
        for w in words:
            c = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": body["model"], "choices": [{"index": 0, "delta": {"content": w if said == "slow" else w + " "}, "finish_reason": None}]}
            self.wfile.write(("data: %s\n\n" % json.dumps(c)).encode())
            self.wfile.flush()
            if said == "slow":
                time.sleep(0.1)
        end = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": body["model"], "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 3, "completion_tokens": len(words), "total_tokens": 3 + len(words)}}
        self.wfile.write(("data: %s\n\ndata: [DONE]\n\n" % json.dumps(end)).encode())
        self.close_connection = True

class S(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128
S(("127.0.0.1", int(opt["--port"])), H).serve_forever()
"#;

/// The driver calls: "copying to system memory" stops the process, coming back lets it go
/// on. The order of the calls is checked.
const LIBCUDA: &str = r#"
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
static void note(const char *what, int pid) {
    FILE *f = fopen(getenv("STAND_IN_DRIVER_LOG"), "a");
    if (f) { fprintf(f, "%s %d\n", what, pid); fclose(f); }
}
int cuInit(unsigned flags) { return 0; }
int cuCheckpointProcessLock(int pid, void *args) { note("lock", pid); return args && *(unsigned *)args ? 0 : 1; }
int cuCheckpointProcessCheckpoint(int pid, void *args) { note("checkpoint", pid); return kill(pid, SIGSTOP) ? 999 : 0; }
int cuCheckpointProcessRestore(int pid, void *args) { note("restore", pid); return kill(pid, SIGCONT) ? 999 : 0; }
int cuCheckpointProcessUnlock(int pid, void *args) { note("unlock", pid); return 0; }
"#;

/// A chat model whose weights are `bytes` of zeros (a file with a hole, so size is free).
fn model_file(path: &Path, bytes: u64) {
    let mut b: Vec<u8> = b"GGUF".to_vec();
    let text = |b: &mut Vec<u8>, s: &str| {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    };
    let embeds = path.to_string_lossy().contains("Embed");
    let arch = if embeds { "bert" } else { "llama" };
    b.extend(3u32.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    b.extend((4 + u64::from(embeds)).to_le_bytes());
    for (k, v) in [("general.architecture", arch), ("tokenizer.chat_template", "{{messages}}")] {
        text(&mut b, k);
        b.extend(8u32.to_le_bytes());
        text(&mut b, v);
    }
    for (k, v) in [("context_length", 8192u32), ("block_count", 1), ("pooling_type", 1)].into_iter().take(if embeds { 3 } else { 2 }) {
        text(&mut b, &format!("{arch}.{k}"));
        b.extend(4u32.to_le_bytes());
        b.extend(v.to_le_bytes());
    }
    text(&mut b, "w");
    b.extend(1u32.to_le_bytes());
    b.extend((bytes / 4).to_le_bytes());
    b.extend(0u32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    while b.len() % 32 != 0 {
        b.push(0);
    }
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, &b).unwrap();
    std::fs::OpenOptions::new().write(true).open(path).unwrap().set_len(b.len() as u64 + bytes).unwrap();
}

fn program(path: &Path, text: &str) {
    std::fs::write(path, text).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

struct Gateway {
    child: Child,
    port: u16,
    log: PathBuf,
}

impl Drop for Gateway {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A machine with a GPU, models and AnyGPT's files.
struct Lab {
    dir: tempfile::TempDir,
    http: reqwest::Client,
}

impl Lab {
    /// `None` when this machine lacks what the stand-ins need.
    fn new() -> Option<Lab> {
        let has = |p: &str| Command::new(p).arg("--version").stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success());
        if !has("python3") || !has("cc") {
            eprintln!("skipped: python3 and cc are needed");
            return None;
        }
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        std::fs::create_dir_all(d.join("bin")).unwrap();
        program(&d.join("bin/llama-server"), LLAMA_SERVER);
        program(&d.join("bin/nvidia-smi"), "#!/bin/sh\necho '24564, 24000, 590.44.01'\n");
        std::fs::write(d.join("cuda.c"), LIBCUDA).unwrap();
        let built = Command::new("cc").args(["-shared", "-fPIC", "-o"]).arg(d.join("libcuda.so")).arg(d.join("cuda.c")).status().unwrap();
        assert!(built.success());
        for name in ["Alpha-Q4_K_M", "Beta-Q4_K_M", "GPT-5-Codex-Q4_0", "Broken-Q4_0", "Embed-Q8_0"] {
            model_file(&d.join(format!("home/models/{name}.gguf")), 4096);
        }
        model_file(&d.join("home/models/Huge-Q4_0.gguf"), 900 << 30);
        std::fs::write(d.join("home/models/Half-Q4_0.gguf"), b"GGUF\x03\0\0\0").unwrap();
        let providers = json!([{ "id": "openai-other", "apiKey": "k", "provider_url": "http://127.0.0.1:9/v1", "models": { "cloud-model": { "id": "cloud-model" } }, "disabled": false }]);
        let models = json!({ "object": "list", "data": [{ "id": "cloud-model", "object": "model", "owned_by": "openai", "providers": 1, "capabilities": ["text"] }] });
        let key = |id: &str, role: &str, tier: &str| json!({ "userId": id, "role": role, "tier": tier, "tokenUsage": 0, "requestCount": 0 });
        let keys = json!({
            USER_KEY: key("user", "user", "enterprise"), ADMIN_KEY: key("admin", "admin", "enterprise"),
            FREE_KEY: key("free", "user", "free"), NO_LOCAL_KEY: key("none", "user", "no-local"),
        });
        let mut tiers: Value = serde_json::from_str(&std::fs::read_to_string(Path::new(API_DIR).join("tiers.json")).unwrap()).unwrap();
        tiers["no-local"] = tiers["enterprise"].clone();
        tiers["no-local"]["blocked_models"] = json!(["local/*"]);
        for (file, v) in [("providers.json", providers), ("models.json", models), ("keys.json", keys), ("tiers.json", tiers)] {
            std::fs::write(d.join(file), v.to_string()).unwrap();
        }
        for f in ["providers.schema.json", "models.schema.json"] {
            std::fs::copy(Path::new(API_DIR).join(f), d.join(f)).unwrap();
        }
        Some(Lab { dir, http: reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(60)).build().unwrap() })
    }

    fn path(&self, p: &str) -> PathBuf {
        self.dir.path().join(p)
    }

    async fn gateway(&self, extra: &[(&str, &str)]) -> Gateway {
        let d = self.dir.path();
        let port = free_port();
        let log = d.join(format!("server-{port}.log"));
        let out = std::fs::File::create(&log).unwrap();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_anygpt-api"));
        cmd.env_clear()
            .current_dir(d)
            .env("PATH", format!("{}:{}", d.join("bin").display(), std::env::var("PATH").unwrap_or_default()))
            .env("HOME", d.join("home"))
            .env("NODE_ENV", "test")
            .env("PORT", port.to_string())
            .env("HOST", "127.0.0.1")
            .env("DATA_TMP_DIR", d.join(".tmp"))
            .env("ANYGPT_LOG_DIR", d.join("logs"))
            .env("ANYGPT_RUNTIME_DIR", d.join("run"))
            .env("ANYGPT_LAUNCH_LOCK", "0")
            .env("DATA_SOURCE_PREFERENCE", "filesystem")
            .env("SKIP_ADMIN_KEY_SYNC", "1")
            .env("SHUTDOWN_GRACE_MS", "3000")
            .env("API_KEY_HASH_SECRET", "e2e-secret")
            .env("RUST_LOG", "info")
            .env("LOCAL_MODELS", "1")
            .env("LOCAL_MODELS_MAX_LOADED", "1")
            .env("LOCAL_MODELS_SCAN_SECONDS", "1")
            .env("LOCAL_MODELS_LIBCUDA", d.join("libcuda.so"))
            .env("STAND_IN_DRIVER_LOG", d.join("driver.log"));
        for (file, var) in [("providers.json", "API_PROVIDERS_FILE"), ("keys.json", "API_KEYS_FILE"), ("models.json", "API_MODELS_FILE"), ("tiers.json", "API_TIERS_FILE")] {
            cmd.env(var, d.join(file));
        }
        cmd.envs(extra.iter().copied());
        let child = cmd.stdout(Stdio::from(out.try_clone().unwrap())).stderr(Stdio::from(out)).spawn().unwrap();
        let mut g = Gateway { child, port, log };
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            assert!(g.child.try_wait().unwrap().is_none() && Instant::now() < deadline, "not ready:\n{}", g.log());
            if self.http.get(format!("http://127.0.0.1:{port}/readyz")).send().await.is_ok_and(|r| r.status() == 200) {
                return g;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    async fn post(&self, g: &Gateway, key: &str, path: &str, body: Value) -> (u16, Value) {
        let request = self.http.post(format!("http://127.0.0.1:{}{path}", g.port)).json(&body);
        let request = if path.starts_with("/v3/") { request.header("x-api-key", key) } else { request.bearer_auth(key) };
        let r = request.send().await.unwrap();
        let status = r.status().as_u16();
        let text = r.text().await.unwrap();
        (status, serde_json::from_str(&text).unwrap_or(Value::String(text)))
    }

    async fn chat(&self, g: &Gateway, model: &str, say: &str) -> (u16, Value) {
        self.post(g, USER_KEY, "/v1/chat/completions", json!({ "model": model, "messages": [{ "role": "user", "content": say }] })).await
    }

    /// The whole text of a streamed answer.
    async fn stream(&self, g: &Gateway, model: &str, say: &str) -> (u16, String) {
        let body = json!({ "model": model, "stream": true, "messages": [{ "role": "user", "content": say }] });
        let r = self.http.post(format!("http://127.0.0.1:{}/v1/chat/completions", g.port)).bearer_auth(USER_KEY).json(&body).send().await.unwrap();
        let status = r.status().as_u16();
        (status, r.text().await.unwrap())
    }

    async fn status(&self, g: &Gateway) -> Value {
        self.http.get(format!("http://127.0.0.1:{}/api/admin/local-models", g.port)).bearer_auth(ADMIN_KEY).send().await.unwrap().json().await.unwrap()
    }

    fn starts(&self) -> Vec<(String, i32, String)> {
        let text = std::fs::read_to_string(self.path("bin/starts.log")).unwrap_or_default();
        text.lines()
            .map(|l| {
                let mut w = l.splitn(3, ' ');
                (w.next().unwrap().to_string(), w.next().unwrap().parse().unwrap(), w.next().unwrap_or("").to_string())
            })
            .collect()
    }
}

impl Gateway {
    fn log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }
}

fn text_of(sse: &str) -> String {
    sse.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .filter_map(|v| v["choices"][0]["delta"]["content"].as_str().map(str::to_string))
        .collect()
}

fn runs(pid: i32) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|s| !s.contains(") Z "))
}

async fn until(what: &str, mut ok: impl AsyncFnMut() -> bool) {
    for _ in 0..200 {
        if ok().await {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("{what} didn't happen");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn local_models_end_to_end() {
    let Some(lab) = Lab::new() else { return };
    let g = lab.gateway(&[]).await;

    // They are in the model list, next to the stored ones.
    let list: Value = lab.http.get(format!("http://127.0.0.1:{}/v1/models", g.port)).bearer_auth(USER_KEY).send().await.unwrap().json().await.unwrap();
    let ids: Vec<&str> = list["data"].as_array().unwrap().iter().filter_map(|m| m["id"].as_str()).collect();
    for id in ["cloud-model", "local/alpha-q4_k_m", "local/beta-q4_k_m", "local/gpt-5-codex-q4_0", "local/huge-q4_0", "local/embed-q8_0"] {
        assert!(ids.contains(&id), "{id} is missing in {ids:?}\n{}", g.log());
    }
    assert!(!ids.contains(&"local/half-q4_0"));

    // A plain answer, a streamed one, a name that looks like a hosted model's, and another
    // spelling.
    let (status, v) = lab.chat(&g, "local/alpha-q4_k_m", "hi").await;
    assert_eq!((status, v["choices"][0]["message"]["content"].as_str()), (200, Some("hello from Alpha")), "{v}\n{}", g.log());
    let (status, sse) = lab.stream(&g, "local/beta-q4_k_m", "hi").await;
    assert_eq!((status, text_of(&sse).trim()), (200, "hello from Beta"), "{sse}\n{}", g.log());
    assert!(sse.trim_end().ends_with("data: [DONE]"), "{sse}");
    let (status, v) = lab.chat(&g, "local/gpt-5-codex-q4_0", "hi").await;
    assert_eq!((status, v["choices"][0]["message"]["content"].as_str()), (200, Some("hello from GPT-5-Codex")), "{v}\n{}", g.log());
    let (status, v) = lab.chat(&g, "local/Alpha-Q4_K_M", "hi").await;
    assert_eq!(status, 200, "{v}\n{}", g.log());

    // `alpha` was brought back from system memory, not started again.
    let starts = lab.starts();
    assert_eq!(starts.iter().map(|s| s.0.as_str()).collect::<Vec<_>>(), ["Alpha", "Beta", "GPT-5-Codex"]);
    assert!(starts[0].2.contains("-dev CUDA0 -ngl 999"), "{}", starts[0].2);
    let driver = std::fs::read_to_string(lab.path("driver.log")).unwrap();
    let alpha: Vec<&str> = driver.lines().filter_map(|l| l.strip_suffix(&format!(" {}", starts[0].1))).collect();
    assert_eq!(alpha, ["lock", "checkpoint", "restore", "unlock"]);

    // A switch waits for the answer that is being written.
    let begin = Instant::now();
    let (slow, quick) = tokio::join!(lab.stream(&g, "local/alpha-q4_k_m", "slow"), async {
        tokio::time::sleep(Duration::from_millis(400)).await;
        let answer = lab.chat(&g, "local/beta-q4_k_m", "hi").await;
        (answer, begin.elapsed())
    });
    assert_eq!(text_of(&slow.1).split_whitespace().count(), 20, "{}", slow.1);
    assert_eq!(quick.0 .0, 200);
    assert!(quick.1 >= Duration::from_millis(1_900), "it didn't wait: {:?}", quick.1);

    // Errors say what is wrong and leave the others alone.
    let (status, v) = lab.chat(&g, "local/huge-q4_0", "hi").await;
    assert_eq!(status, 422, "{v}\n{}", g.log());
    assert!(v.to_string().contains("doesn't fit on this machine"), "{v}");
    let (status, v) = lab.chat(&g, "local/broken-q4_0", "hi").await;
    assert_eq!(status, 502, "{v}\n{}", g.log());
    assert!(v.to_string().contains("doesn't know its architecture (zeta)"), "{v}");
    let (status, sse) = lab.stream(&g, "local/broken-q4_0", "hi").await;
    assert!(sse.contains("doesn't know its architecture (zeta)"), "{status} {sse}");
    assert_eq!(lab.starts().iter().filter(|s| s.0 == "Broken").count(), 1, "it was started again right away");
    let (status, v) = lab.chat(&g, "local/alpha-q4_k_m", "too long").await;
    assert_eq!(status, 400, "{v}");
    assert!(v.to_string().contains("exceeds the available context size"), "{v}");
    let (status, v) = lab.chat(&g, "local/alpha-q4_k_m", "crash").await;
    assert_eq!(status, 502, "{v}\n{}", g.log());
    assert!(v.to_string().contains("stopped while it answered"), "{v}");
    let (status, v) = lab.chat(&g, "local/alpha-q4_k_m", "hi").await;
    assert_eq!(status, 200, "{v}\n{}", g.log());

    // Keys and roles count as for every other model.
    assert_eq!(lab.post(&g, "nobody", "/v1/chat/completions", json!({ "model": "local/alpha-q4_k_m", "messages": [{ "role": "user", "content": "hi" }] })).await.0, 401);
    assert_eq!(lab.post(&g, USER_KEY, "/api/admin/local-models/unload", json!({ "model": "local/alpha-q4_k_m" })).await.0, 403);

    let hi = json!({ "model": "local/alpha-q4_k_m", "messages": [{ "role": "user", "content": "hi" }] });
    let (status, v) = lab.post(&g, FREE_KEY, "/v1/chat/completions", hi.clone()).await;
    assert_eq!(status, 200, "{v}\n{}", g.log());
    let (status, v) = lab.post(&g, NO_LOCAL_KEY, "/v1/chat/completions", hi.clone()).await;
    assert_eq!(status, 403, "{v}");

    // The other ways to ask for a chat.
    let (status, v) = lab.post(&g, USER_KEY, "/v1/responses", json!({ "model": "local/alpha-q4_k_m", "input": "hi" })).await;
    assert!(status == 200 && v["output"].to_string().contains("hello from Alpha"), "{status} {v}\n{}", g.log());
    let (status, v) = lab.post(&g, USER_KEY, "/v3/v3/messages", json!({ "model": "local/alpha-q4_k_m", "max_tokens": 50, "messages": [{ "role": "user", "content": "hi" }] })).await;
    assert!(status == 200 && v["content"].to_string().contains("hello from Alpha"), "{status} {v}\n{}", g.log());

    let (status, v) = lab.post(&g, USER_KEY, "/v5/v5/api/chat", json!({ "model": "local/alpha-q4_k_m", "stream": false, "messages": [{ "role": "user", "content": "hi" }] })).await;
    assert!(status == 200 && v.to_string().contains("hello from Alpha"), "{status} {v}\n{}", g.log());

    let (status, v) = lab.post(&g, USER_KEY, "/v1/embeddings", json!({ "model": "local/embed-q8_0", "input": "hi" })).await;
    assert_eq!((status, v["data"][0]["embedding"][1].as_f64()), (200, Some(1.5)), "{v}\n{}", g.log());

    // The admin's view.
    let s = lab.status(&g).await;
    assert_eq!(s["running"], true, "{s}");
    assert_eq!(s["parking"], true, "{s}");
    assert_eq!(s["devices"][0]["name"], "CUDA0");
    assert_eq!(s["unavailable"][0]["id"], "local/half-q4_0", "{s}");
    let (status, v) = lab.post(&g, ADMIN_KEY, "/api/admin/local-models/load", json!({ "model": "local/beta-q4_k_m" })).await;
    assert_eq!(status, 200, "{v}");
    lab.post(&g, ADMIN_KEY, "/api/admin/local-models/unload", json!({ "model": "local/beta-q4_k_m" })).await;
    until("unloading", async || lab.status(&g).await["models"].as_array().unwrap().iter().any(|m| m["id"] == "local/beta-q4_k_m" && m["state"] == "on disk")).await;

    // A new download shows up by itself and answers.
    model_file(&lab.path("home/models/new/Gamma-Q4_K_M.gguf"), 4096);
    until("finding the new model", async || lab.chat(&g, "local/gamma-q4_k_m", "hi").await.0 == 200).await;

    // Nothing of this is stored, and every model ends with the gateway.
    let pids: Vec<i32> = lab.starts().iter().map(|s| s.1).filter(|p| runs(*p)).collect();
    assert!(pids.len() >= 2, "{pids:?}");
    let mut g = g;
    // SAFETY: a signal to our own child.
    unsafe { libc::kill(g.child.id() as i32, libc::SIGTERM) };
    until("the end of the gateway", async || g.child.try_wait().unwrap().is_some()).await;
    until("the end of the models", async || !pids.iter().any(|p| runs(*p))).await;
    for f in ["providers.json", "models.json"] {
        let text = std::fs::read_to_string(lab.path(f)).unwrap();
        assert!(!text.contains("local/"), "{f}: {text}");
    }
    // The use of them is counted, at no cost.
    let keys: Value = serde_json::from_str(&std::fs::read_to_string(lab.path("keys.json")).unwrap()).unwrap();
    assert!(keys[FREE_KEY]["requestCount"].as_u64().unwrap() >= 1 && keys[FREE_KEY]["tokenUsage"].as_u64().unwrap() > 0, "{keys}");
    assert_eq!(keys[FREE_KEY]["estimatedCost"].as_f64().unwrap_or(0.0), 0.0, "{keys}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_gateways_share_one_gpu() {
    let Some(lab) = Lab::new() else { return };
    let mut first = lab.gateway(&[]).await;
    assert_eq!(lab.chat(&first, "local/alpha-q4_k_m", "hi").await.0, 200, "{}", first.log());
    let second = lab.gateway(&[]).await;
    let (status, v) = lab.chat(&second, "local/alpha-q4_k_m", "hi").await;
    assert_eq!(status, 200, "{v}\n{}", second.log());
    assert_eq!(lab.starts().len(), 1);
    // The first one is gone without a goodbye: its model goes with it, the second one
    // takes over.
    let pid = lab.starts()[0].1;
    first.child.kill().unwrap();
    first.child.wait().unwrap();
    until("the end of the model", async || !runs(pid)).await;
    until("the takeover", async || lab.chat(&second, "local/alpha-q4_k_m", "hi").await.0 == 200).await;
    assert_eq!(lab.starts().len(), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn without_the_engine_or_the_setting() {
    let Some(lab) = Lab::new() else { return };
    std::fs::rename(lab.path("bin/llama-server"), lab.path("llama-server")).unwrap();
    let g = lab.gateway(&[]).await;
    let s = lab.status(&g).await;
    assert_eq!(s["running"], false, "{s}");
    assert!(s["problems"][0].as_str().unwrap().contains("llama-server isn't installed"), "{s}");
    // It is found once it is there.
    std::fs::rename(lab.path("llama-server"), lab.path("bin/llama-server")).unwrap();
    until("finding llama-server", async || lab.chat(&g, "local/alpha-q4_k_m", "hi").await.0 == 200).await;
    drop(g);
    let off = lab.gateway(&[("LOCAL_MODELS", "0")]).await;
    let list: Value = lab.http.get(format!("http://127.0.0.1:{}/v1/models", off.port)).send().await.unwrap().json().await.unwrap();
    assert!(!list.to_string().contains("local/"));
    assert_eq!(lab.status(&off).await["enabled"], false);
}
