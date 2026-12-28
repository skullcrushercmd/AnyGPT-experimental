//! Runs a model server for each model: `llama-server` for text, `sd-server` for pictures
//! and videos, `crispasr` for speech. Finds the programs and the GPUs, starts one process
//! per model, and moves models between the GPU and system memory.

use std::collections::HashMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use parking_lot::Mutex;
use rand::RngCore;
use tokio::process::Command;
use tokio::time::Instant;

use super::child::{Child, Launch};
use super::config::Config;
use super::gpu::{self, Gpu};
use super::park::{Helper, Move, ParkError};
use super::programs::{self, Runner};
use super::scheduler::{Measured, Memory, Model, Ops, Running, Start, StartError};
use super::speech;
use super::store;

const PROGRAM: &str = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
/// How often a starting model is asked whether it is ready.
const ASK_EVERY: Duration = Duration::from_millis(15);
/// The first driver with the checkpoint calls.
const PARKING_DRIVER: u32 = 570;
/// Prompts that llama-server remembers in system memory, per model.
const PROMPT_CACHE_MIB: &str = "2048";

/// What this machine has.
#[derive(Debug, Clone, Default)]
pub struct Machine {
    pub server: PathBuf,
    pub devices: Vec<Gpu>,
    pub driver: u32,
    /// `nvidia-smi` lists the same cards in the same order.
    pub nvidia: bool,
    /// Things to tell the person who runs it.
    pub notes: Vec<String>,
}

impl Machine {
    pub fn on_cpu(&self) -> bool {
        self.devices.iter().all(Gpu::is_cpu)
    }
    pub fn memory(&self) -> Memory {
        self.devices.iter().map(|d| (d.total, d.free)).collect()
    }
}

/// The libraries of a build are next to the program. `None` where it finds them itself.
fn library_path(program: &Path) -> Option<OsString> {
    let own = program.parent().filter(|d| cfg!(target_os = "linux") && d.join("libllama.so").exists())?;
    let more = std::env::var_os("LD_LIBRARY_PATH").unwrap_or_default();
    std::env::join_paths(std::iter::once(own.to_path_buf()).chain(std::env::split_paths(&more).filter(|p| !p.as_os_str().is_empty()))).ok()
}

async fn output(program: &Path, args: &[&str], limit: Duration) -> Result<String, String> {
    let mut c = Command::new(program);
    if let Some(p) = library_path(program) {
        c.env("LD_LIBRARY_PATH", p);
    }
    c.args(args).env("CUDA_DEVICE_ORDER", "PCI_BUS_ID").stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
    match tokio::time::timeout(limit, c.output()).await {
        Err(_) => Err(format!("{} didn't answer within {} s", program.display(), limit.as_secs())),
        Ok(Err(e)) => Err(format!("{} didn't start: {e}", program.display())),
        Ok(Ok(out)) => {
            let text = format!("{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            if out.status.success() {
                Ok(text)
            } else {
                let last = text.lines().rev().map(str::trim).find(|l| !l.is_empty()).unwrap_or("no output").to_string();
                Err(format!("{} failed: {last}", program.display()))
            }
        }
    }
}

/// The `llama-server` to use: the one of the settings, the one `scripts/local-models.sh`
/// installed, or the one in the PATH.
pub fn find_server(config: &Config) -> Result<PathBuf, String> {
    if let Some(p) = &config.llama_server {
        let p = if p.is_dir() { p.join(PROGRAM) } else { p.clone() };
        return if p.is_file() { Ok(p) } else { Err(format!("LOCAL_MODELS_LLAMA_SERVER: {} is not a file", p.display())) };
    }
    let mut dirs = vec![config.state_dir.join("llama.cpp"), PathBuf::from(".control-plane/local-models/llama.cpp")];
    dirs.extend(std::env::var_os("PATH").iter().flat_map(std::env::split_paths));
    if let Some(home) = std::env::var_os("HOME") {
        dirs.push(Path::new(&home).join(".local/bin"));
    }
    dirs.extend(["/usr/local/bin", "/opt/homebrew/bin", "/opt/llama.cpp"].map(PathBuf::from));
    let found = dirs.iter().map(|d| d.join(PROGRAM)).find(|p| p.is_file());
    found.map(|p| std::path::absolute(&p).unwrap_or(p)).ok_or_else(|| "llama-server isn't installed; `apps/api-rs/scripts/local-models.sh install` gets it".to_string())
}

fn is_integrated(label: &str) -> bool {
    let l = label.to_lowercase();
    ["uhd graphics", "iris", "hd graphics", "radeon graphics", "radeon(tm) graphics", "vega 8", "intel(r) graphics"].iter().any(|w| l.contains(w))
}

/// Free and total system memory. In a container its own limit counts too.
pub fn system_memory() -> (u64, u64) {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let (total, free) = match (gpu::meminfo(&text, "MemTotal"), gpu::meminfo(&text, "MemAvailable")) {
            (Some(total), Some(free)) => (total, free),
            // A service can be kept from that file. This one knows no caches: less is free.
            _ => {
                // SAFETY: sysinfo only writes into the provided struct.
                let mut info: libc::sysinfo = unsafe { std::mem::zeroed() };
                let unit = if unsafe { libc::sysinfo(&mut info) } == 0 { u64::from(info.mem_unit.max(1)) } else { 0 };
                (info.totalram * unit, (info.freeram + info.bufferram) * unit)
            }
        };
        let number = |p: &str| std::fs::read_to_string(p).ok().and_then(|t| t.trim().parse::<u64>().ok());
        if let (Some(most), Some(used)) = (number("/sys/fs/cgroup/memory.max"), number("/sys/fs/cgroup/memory.current")) {
            // What is cached from files can be given back.
            let stat = std::fs::read_to_string("/sys/fs/cgroup/memory.stat").unwrap_or_default();
            let cached: u64 = stat.lines().filter_map(|l| l.strip_prefix("active_file ").or_else(|| l.strip_prefix("inactive_file "))).filter_map(|n| n.trim().parse::<u64>().ok()).sum();
            return (total.min(most), free.min(most.saturating_sub(used.saturating_sub(cached))));
        }
        (total, free)
    }
    #[cfg(not(target_os = "linux"))]
    {
        use once_cell::sync::Lazy;
        static TOTAL: Lazy<u64> = Lazy::new(|| {
            let out = std::process::Command::new("sysctl").args(["-n", "hw.memsize"]).output().ok();
            out.and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse().ok()).unwrap_or(0)
        });
        (*TOTAL, *TOTAL / 2)
    }
}

/// Finds the engine and the GPUs. Takes about a second.
pub async fn detect(config: &Config) -> Result<Machine, String> {
    let server = find_server(config)?;
    let mut machine = Machine { server, ..Machine::default() };
    let listed = output(&machine.server, &["--list-devices"], Duration::from_secs(30)).await?;
    let mut devices = gpu::parse_list_devices(&listed);
    if !config.devices.is_empty() {
        let missing: Vec<&String> = config.devices.iter().filter(|d| !devices.iter().any(|g| g.name.eq_ignore_ascii_case(d))).collect();
        if !missing.is_empty() {
            return Err(format!("LOCAL_MODELS_DEVICES names {missing:?}, but llama-server sees {:?}", devices.iter().map(|d| &d.name).collect::<Vec<_>>()));
        }
        devices.retain(|g| config.devices.iter().any(|d| g.name.eq_ignore_ascii_case(d)));
    } else if devices.iter().any(|d| !is_integrated(&d.label)) {
        devices.retain(|d| !is_integrated(&d.label));
    }
    let smi = nvidia_smi(Duration::from_secs(10)).await;
    if let Some(cards) = &smi {
        machine.driver = cards[0].driver;
        machine.nvidia = std::env::var_os("CUDA_VISIBLE_DEVICES").is_none() && devices.iter().all(|d| card_of(d).is_some_and(|i| i < cards.len()));
        if devices.is_empty() {
            machine.notes.push("There is an NVIDIA GPU, but this llama-server was built without CUDA and runs on the processor. `apps/api-rs/scripts/local-models.sh install` gets one that uses the GPU.".into());
        }
    }
    if devices.is_empty() {
        let (total, free) = system_memory();
        devices.push(Gpu { name: "CPU".into(), label: "the processor (no GPU found)".into(), total, free });
    }
    machine.devices = devices;
    Ok(machine)
}

const SMI: [&str; 2] = ["--query-gpu=memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"];

async fn nvidia_smi(limit: Duration) -> Option<Vec<gpu::Nvidia>> {
    // Under WSL it isn't always in the PATH.
    for program in ["nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi"] {
        if let Ok(out) = output(Path::new(program), &SMI, limit).await {
            return gpu::parse_nvidia_smi(&out);
        }
    }
    None
}

/// `CUDA1` -> 1.
fn card_of(d: &Gpu) -> Option<usize> {
    d.name.strip_prefix("CUDA")?.parse().ok()
}

// ---------------------------------------------------------------------------
// The engine
// ---------------------------------------------------------------------------

pub struct Engine {
    config: Config,
    machine: Machine,
    http: reqwest::Client,
    children: Mutex<HashMap<u64, Option<Child>>>,
    parking: AtomicBool,
    helper: Arc<Helper>,
    ram_reserve: u64,
    measured: Mutex<HashMap<String, Measured>>,
    measured_file: PathBuf,
}

impl Engine {
    pub fn new(config: &Config, machine: Machine) -> Engine {
        let measured_file = config.state_dir.join("measured.json");
        let measured = std::fs::read(&measured_file).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        let parking = cfg!(target_os = "linux") && config.park && machine.driver >= PARKING_DRIVER && machine.devices.iter().all(Gpu::is_cuda);
        let (total, _) = system_memory();
        Engine {
            http: reqwest::Client::builder().no_proxy().connect_timeout(Duration::from_secs(2)).build().unwrap_or_default(),
            children: Mutex::new(HashMap::new()),
            parking: AtomicBool::new(parking),
            helper: Arc::default(),
            ram_reserve: config.ram_reserve.unwrap_or_else(|| (total / 10).max(2 << 30)),
            measured: Mutex::new(measured),
            measured_file,
            config: config.clone(),
            machine,
        }
    }

    pub fn machine(&self) -> &Machine {
        &self.machine
    }

    fn child(&self, serial: u64) -> Option<Child> {
        self.children.lock().get(&serial).cloned().flatten()
    }

    fn key(model: &Model) -> String {
        format!("{}|{}|{}|{}", model.id, model.found.bytes, model.found.modified_ms, model.args.join(" "))
    }

    /// The bytes per device that the log speaks of.
    fn reported(&self, model: &Model, log: &[String]) -> Vec<u64> {
        let mut bytes = vec![0u64; self.machine.devices.len()];
        for (device, size) in log.iter().filter_map(|l| gpu::parse_buffer_line(l)) {
            // `CPU_Mapped`, `CPU_REPACK`: system memory under other names.
            if let Some(i) = self.machine.devices.iter().position(|d| d.name == device || (d.is_cpu() && device.starts_with("CPU"))) {
                bytes[i] += size;
            }
        }
        // The projector isn't in the log.
        let projector = model.found.projector.as_ref().and_then(|p| std::fs::metadata(p).ok()).map_or(0, |m| m.len());
        if let Some(first) = bytes.iter_mut().find(|b| **b > 0) {
            *first += projector;
        }
        bytes
    }

    async fn healthy(&self, url: &str, key: &str, runner: Runner) -> bool {
        // sd-server has no page of its own for this; it listens once the model is loaded.
        let page = if runner == Runner::Pictures { "/v1/models" } else { "/health" };
        let asked = self.http.get(format!("{url}{page}")).bearer_auth(key).timeout(Duration::from_secs(5)).send().await;
        asked.is_ok_and(|r| r.status().is_success())
    }

    /// The file with the key of a server that takes it no other way.
    fn key_file(&self, serial: u64) -> PathBuf {
        self.config.state_dir.join("tmp").join(format!("key-{}-{serial}", std::process::id()))
    }

    fn launch(&self, start: &Start, port: u16, key: &str) -> Result<Launch, String> {
        let model = &start.model;
        if model.custom() {
            return Ok(custom_launch(start, port, key));
        }
        let runner = model.found.kind().runner();
        if runner == Runner::Llama {
            return Ok(llama_launch(&self.machine.server, &self.machine.devices, start, port, key));
        }
        let program = programs::find(&self.config, runner).ok_or_else(|| programs::missing(&self.config, runner))?;
        let tmp = self.config.state_dir.join("tmp");
        let tmp = std::path::absolute(&tmp).unwrap_or(tmp);
        // They write nothing there, but both want a folder.
        let empty = tmp.join("empty");
        std::fs::create_dir_all(&empty).map_err(|e| format!("{} can't be written: {e}", empty.display()))?;
        let mut launch = if runner == Runner::Pictures {
            let file = self.key_file(start.serial);
            super::write_file(&file, format!("{key}\n").as_bytes()).map_err(|e| format!("{} can't be written: {e}", file.display()))?;
            let file = std::path::absolute(&file).unwrap_or(file);
            pictures_launch(&self.config.downloads, &self.machine.devices, start, port, &file, &empty)?
        } else {
            let words = programs::words_folder(&self.config);
            speech_launch(&self.config.downloads, &self.machine.devices, start, port, key, &std::path::absolute(&words).unwrap_or(words))?
        };
        // The libraries of one are good for the others: only the largest brings all of CUDA.
        let more = std::env::var_os("LD_LIBRARY_PATH").unwrap_or_default();
        let folders = programs::library_folders(&self.config, &program).into_iter().chain(std::env::split_paths(&more).filter(|p| !p.as_os_str().is_empty()));
        if let (true, Some(folders)) = (cfg!(target_os = "linux"), std::env::join_paths(folders).ok().and_then(|p| p.into_string().ok())) {
            launch.env.push(("LD_LIBRARY_PATH".into(), folders));
        }
        launch.env.push(("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into()));
        launch.program = program;
        Ok(launch)
    }

    async fn move_it(&self, what: Move, serial: u64) -> Result<(), ParkError> {
        let gone = || ParkError { unsupported: false, broken: true, message: "it isn't running any more".into() };
        let child = self.child(serial).ok_or_else(gone)?;
        if child.ended().is_some() {
            return Err(gone());
        }
        let result = self.helper.run(what, child.pid, Duration::from_secs(120)).await;
        if let Err(e) = &result {
            if e.unsupported && self.parking.swap(false, Ordering::Relaxed) {
                tracing::warn!("[LocalModels] Models can't be parked in system memory here ({e}). Switching starts them from their files.");
            }
        }
        // Did it survive?
        match (result, child.ended()) {
            (Ok(()), Some(how)) => Err(ParkError { unsupported: false, broken: true, message: how }),
            (r, _) => r,
        }
    }
}

fn free_port() -> std::io::Result<u16> {
    Ok(std::net::TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port())
}

fn random_key() -> String {
    let mut b = [0u8; 24];
    rand::thread_rng().fill_bytes(&mut b);
    hex::encode(b)
}

/// The arguments and variables for llama-server. Newer settings go into variables,
/// because a build that doesn't know one ignores the variable but refuses the argument.
fn llama_launch(server: &Path, devices: &[Gpu], start: &Start, port: u16, key: &str) -> Launch {
    let model = &start.model;
    let mut args: Vec<OsString> = Vec::new();
    let mut arg = |list: &[&str]| args.extend(list.iter().map(OsString::from));
    arg(&["-m"]);
    args.push(model.found.path.clone().into());
    let mut arg = |list: &[&str]| args.extend(list.iter().map(OsString::from));
    arg(&["--host", "127.0.0.1", "--port", &port.to_string(), "--alias", &model.id, "-c", &start.context.to_string()]);
    if devices.iter().all(Gpu::is_cpu) {
        arg(&["-ngl", "0"]);
    } else {
        let on: Vec<&str> = devices.iter().zip(&start.share).filter(|(_, b)| **b > 0).map(|(d, _)| d.name.as_str()).collect();
        if !on.is_empty() && on.len() < devices.len() || devices.len() == 1 {
            arg(&["-dev", &on.join(",")]);
        }
        if !start.partly {
            arg(&["-ngl", "999"]);
        }
    }
    if model.found.info.is_reranker() {
        arg(&["--reranking"]);
    } else if model.found.info.is_embedding() {
        arg(&["--embeddings"]);
    }
    if let Some(p) = &model.found.projector {
        args.push("--mmproj".into());
        args.push(p.clone().into());
    }
    args.extend(model.args.iter().map(OsString::from));
    let var = |k: &str, v: &str| (k.to_string(), v.to_string());
    let mut env = vec![
        var("LLAMA_API_KEY", key),
        var("LLAMA_ARG_FIT", if start.partly { "on" } else { "off" }),
        // How much memory goes where is logged from this level on.
        var("LLAMA_ARG_LOG_VERBOSITY", "4"),
        var("LLAMA_LOG_VERBOSITY", "4"),
        var("LLAMA_ARG_CACHE_RAM", PROMPT_CACHE_MIB),
        var("LLAMA_ARG_UI", "0"),
        var("CUDA_DEVICE_ORDER", "PCI_BUS_ID"),
    ];
    env.extend(library_path(server).and_then(|p| p.into_string().ok()).map(|p| ("LD_LIBRARY_PATH".to_string(), p)));
    Launch { program: server.to_path_buf(), args, env, gentle: false }
}

/// The device that a model has to itself.
fn device<'a>(devices: &'a [Gpu], start: &Start) -> Option<(&'a Gpu, u64)> {
    devices.iter().zip(&start.share).filter(|(d, _)| !d.is_cpu()).max_by_key(|(_, b)| **b).map(|(d, b)| (d, *b))
}

/// What the files of a picture model can be for: the arguments that name them.
const PICTURE_ROLES: &[&str] = &["model", "diffusion-model", "high-noise-diffusion-model", "llm", "llm_vision", "vae", "clip_l", "clip_g", "t5xxl", "embeddings-connectors", "audio-vae"];

fn known(start: &Start) -> Result<(&store::Record, Option<&'static super::catalog::Family>), String> {
    let record = start.model.found.record.as_deref().ok_or("it has no record")?;
    Ok((record, speech::family(&start.model)))
}

fn part_path(downloads: &Path, part: &store::Part) -> Result<PathBuf, String> {
    let path = store::inside(downloads, &part.file).ok_or("its record names a file outside its folder")?;
    Ok(std::path::absolute(&path).unwrap_or(path))
}

fn pictures_launch(downloads: &Path, devices: &[Gpu], start: &Start, port: u16, key_file: &Path, empty: &Path) -> Result<Launch, String> {
    let (record, family) = known(start)?;
    let family = family.ok_or("AnyGPT doesn't know this kind of model any more")?;
    let mut args: Vec<OsString> = ["--listen-ip", "127.0.0.1", "--listen-port", &port.to_string(), "--eager-load", "--no-media-view", "--completed-ttl-seconds", "120"].iter().map(OsString::from).collect();
    let mut arg = |name: &str, value: OsString| args.extend([OsString::from(name), value]);
    arg("--api-key-file", key_file.into());
    arg("--output-dir", empty.into());
    arg("--model-dir", empty.into());
    if let Some((d, share)) = device(devices, start).filter(|_| !cfg!(target_os = "macos")) {
        let name = d.name.to_lowercase();
        arg("--backend", name.clone().into());
        // What the driver takes for the program itself isn't counted there.
        let most = (share as f64 / (1u64 << 30) as f64 - 0.5).max(1.0);
        arg("--max-vram", format!("{name}={most:.2}").into());
    }
    for part in &record.parts {
        if !PICTURE_ROLES.contains(&part.role.as_str()) {
            return Err(format!("its record has a file for an unknown purpose ({})", part.role));
        }
        arg(&format!("--{}", part.role), part_path(downloads, part)?.into());
    }
    args.extend(family.options.iter().chain(&start.model.args).map(OsString::from));
    Ok(Launch { args, ..Launch::default() })
}

fn speech_launch(downloads: &Path, devices: &[Gpu], start: &Start, port: u16, key: &str, words: &Path) -> Result<Launch, String> {
    let (record, family) = known(start)?;
    let mut args: Vec<OsString> = ["--server", "--host", "127.0.0.1", "--port", &port.to_string(), "--punc-model", "none", "--no-warmup"].iter().map(OsString::from).collect();
    let mut arg = |name: &str, value: OsString| args.extend([OsString::from(name), value]);
    arg("--cache-dir", words.into());
    let model = record.part("model").ok_or("its record names no model file")?;
    arg("-m", part_path(downloads, model)?.into());
    if let Some(backend) = family.and_then(|f| f.backend.as_deref()) {
        arg("--backend", backend.into());
    }
    // Tells the language of a recording to models that must be told.
    if let Some(language) = record.part("language") {
        arg("--lid-model", part_path(downloads, language)?.into());
    }
    if let Some(codec) = record.part("codec") {
        arg("--codec-model", part_path(downloads, codec)?.into());
    }
    let voices: Vec<&store::Part> = record.parts.iter().filter(|p| p.role == "voice").collect();
    let usual = family.and_then(|f| Some(format!("{}{}.gguf", f.voice_files.as_deref()?, f.voice.as_deref()?)));
    if let Some(voice) = voices.iter().find(|p| usual.as_deref().is_some_and(|u| p.file.ends_with(u))).or(voices.first()) {
        let path = part_path(downloads, voice)?;
        if let Some(folder) = path.parent() {
            arg("--voice-dir", folder.into());
        }
        arg("--voice", path.into());
    }
    let mut args_without_gpu = false;
    match device(devices, start).filter(|_| !cfg!(target_os = "macos")) {
        Some((d, _)) => {
            let at = d.name.find(|c: char| c.is_ascii_digit()).unwrap_or(d.name.len());
            arg("--gpu-backend", d.name[..at].to_lowercase().into());
            arg("-dev", (if at < d.name.len() { &d.name[at..] } else { "0" }).into());
        }
        None => args_without_gpu = devices.iter().all(Gpu::is_cpu),
    }
    if args_without_gpu {
        args.push("-ng".into());
    }
    args.extend(start.model.args.iter().map(OsString::from));
    let var = |k: &str, v: &str| (k.to_string(), v.to_string());
    // All its files are here. What it might want to load by itself doesn't get through.
    let nowhere = "http://127.0.0.1:9";
    let env = vec![var("CRISPASR_API_KEYS", key), var("CRISPASR_CACHE_DIR", &words.to_string_lossy()), var("https_proxy", nowhere), var("http_proxy", nowhere), var("all_proxy", nowhere)];
    Ok(Launch { args, env, ..Launch::default() })
}

fn custom_launch(start: &Start, port: u16, key: &str) -> Launch {
    let fill = |word: &String| word.replace("{port}", &port.to_string()).replace("{key}", key);
    let mut words = start.model.settings.command.iter().map(fill);
    let program = PathBuf::from(words.next().unwrap_or_default());
    let env = vec![("LOCAL_MODEL_KEY".into(), key.into()), ("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into())];
    Launch { program, args: words.map(OsString::from).collect(), env, gentle: true }
}

/// Finds the reason in the last words of a model server that didn't start.
fn reason(log: &[String], how: &str) -> StartError {
    let find = |words: &[&str]| log.iter().rev().find(|l| { let l = l.to_lowercase(); words.iter().any(|w| l.contains(w)) });
    if let Some(line) = find(&["glibc_"]) {
        let version = line.split("GLIBC_").nth(1).map_or("newer", |v| v.split(['\'', ' ', ')']).next().unwrap_or("newer"));
        return StartError { out_of_memory: false, message: format!("its program needs a newer Linux (glibc {version}), such as Ubuntu 24.04") };
    }
    if find(&["out of memory", "outofdevicememory", "failed to allocate", "unable to allocate", "failed to fit params", "insufficient memory"]).is_some() {
        return StartError { out_of_memory: true, message: "the memory ran out while it was loaded".into() };
    }
    if let Some(line) = find(&["unknown model architecture"]) {
        let name = line.split('\'').nth(1).unwrap_or("?");
        return StartError { out_of_memory: false, message: format!("this llama-server doesn't know its architecture ({name}) yet; a newer llama.cpp may") };
    }
    if find(&["corrupted or incomplete", "invalid magic", "tensor data is truncated"]).is_some() {
        return StartError { out_of_memory: false, message: "its file is damaged or not completely downloaded".into() };
    }
    // The line that says most: without time stamps and function names.
    let line = find(&["error while loading shared libraries", "invalid argument", "error loading model", "failed to load", "[error", "error:", "exception"]).map(|l| {
        let l = l.trim();
        let at = ["error while", "error:", "error loading model:", "invalid argument"].iter().filter_map(|w| l.find(w)).min().unwrap_or(0);
        l[at..].chars().take(240).collect::<String>()
    });
    StartError { out_of_memory: false, message: line.map_or_else(|| how.to_string(), |l| format!("{} ({how})", l.trim_end_matches('.'))) }
}

/// Reads a file into the system's cache without waiting for it.
#[cfg(target_os = "linux")]
fn read_ahead(path: &Path) {
    use std::os::fd::AsRawFd;
    if let Ok(f) = std::fs::File::open(path) {
        // SAFETY: a valid descriptor; the call only gives a hint.
        unsafe {
            libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_WILLNEED);
        }
    }
}

#[async_trait]
impl Ops for Engine {
    async fn start(&self, start: &Start) -> Result<Running, StartError> {
        let error = |message: String| StartError { out_of_memory: false, message };
        self.children.lock().insert(start.serial, None);
        if self.can_park() {
            let helper = self.helper.clone();
            tokio::spawn(async move { helper.warm().await });
        }
        let model = &start.model;
        let runner = if model.custom() { Runner::Llama } else { model.found.kind().runner() };
        // Slow disks are given their time.
        let limit = Duration::from_secs(120 + model.found.bytes / (40 << 20));
        let deadline = Instant::now() + limit;
        for attempt in 0.. {
            let port = free_port().map_err(|e| error(format!("no free port: {e}")))?;
            let key = random_key();
            let launch = self.launch(start, port, &key).map_err(error)?;
            let program = launch.program.display().to_string();
            let child = Child::start(launch).await.map_err(|e| error(format!("{program} didn't start: {e}")))?;
            {
                let mut children = self.children.lock();
                match children.get_mut(&start.serial) {
                    Some(place) => *place = Some(child.clone()),
                    None => {
                        // Stopped before it was up.
                        child.kill();
                        return Err(error("it was stopped".into()));
                    }
                }
            }
            let url = format!("http://127.0.0.1:{port}");
            loop {
                if let Some(how) = child.ended() {
                    let log = child.log();
                    if attempt < 2 && log.iter().any(|l| l.contains("couldn't bind") || l.contains("address already in use")) {
                        break;
                    }
                    self.children.lock().remove(&start.serial);
                    let _ = std::fs::remove_file(self.key_file(start.serial));
                    return Err(reason(&log, &how));
                }
                if self.healthy(&url, &key, runner).await {
                    let log = child.log();
                    if runner != Runner::Llama {
                        // It has read the key. How much memory it takes changes with every request.
                        let _ = std::fs::remove_file(self.key_file(start.serial));
                        if self.machine.devices.iter().any(Gpu::is_cuda) && log.iter().any(|l| l.contains("[backends: cpu]")) {
                            tracing::warn!("[LocalModels] {} runs on the processor: its program found no CUDA libraries.", model.id);
                        }
                        return Ok(Running { url, key, bytes: Vec::new(), cache: 0, ended: child.watch() });
                    }
                    let cache = log.iter().filter(|l| l.contains(" KV buffer size")).filter_map(|l| gpu::parse_buffer_line(l)).map(|(_, bytes)| bytes).sum();
                    return Ok(Running { url, key, bytes: self.reported(model, &log), cache, ended: child.watch() });
                }
                if Instant::now() > deadline {
                    child.kill();
                    child.wait().await;
                    self.children.lock().remove(&start.serial);
                    let _ = std::fs::remove_file(self.key_file(start.serial));
                    return Err(error(format!("it wasn't ready after {} s", limit.as_secs())));
                }
                tokio::time::sleep(ASK_EVERY).await;
            }
        }
        Err(error("no free port".into()))
    }

    async fn stop(&self, serial: u64) {
        let Some(child) = self.children.lock().remove(&serial).flatten() else { return };
        // llama-server has nothing to save, and the driver frees the GPU when a program
        // ends, however it ends. Others may have helpers to end.
        if child.gentle {
            child.terminate();
            if tokio::time::timeout(Duration::from_secs(8), child.wait()).await.is_ok() {
                return;
            }
        }
        child.kill();
        if tokio::time::timeout(Duration::from_secs(20), child.wait()).await.is_err() {
            tracing::error!("[LocalModels] Process {} doesn't end.", child.pid);
        }
    }

    async fn park(&self, serial: u64) -> Result<(), ParkError> {
        self.move_it(Move::Park, serial).await
    }

    async fn wake(&self, serial: u64) -> Result<(), ParkError> {
        self.move_it(Move::Wake, serial).await
    }

    fn can_park(&self) -> bool {
        self.parking.load(Ordering::Relaxed)
    }

    async fn memory(&self) -> Option<Memory> {
        let devices = &self.machine.devices;
        if self.machine.on_cpu() {
            return Some(vec![system_memory()]);
        }
        if self.machine.nvidia {
            let cards = nvidia_smi(Duration::from_secs(3)).await?;
            return devices.iter().map(|d| cards.get(card_of(d)?).map(|c| (d.total, c.free.min(d.total)))).collect();
        }
        if cfg!(target_os = "macos") {
            return None;
        }
        let listed = gpu::parse_list_devices(&output(&self.machine.server, &["--list-devices"], Duration::from_secs(3)).await.ok()?);
        devices.iter().map(|d| listed.iter().find(|l| l.name == d.name).map(|l| (l.total, l.free))).collect()
    }

    fn ram_free(&self) -> i64 {
        system_memory().1 as i64 - self.ram_reserve as i64
    }

    fn prefetch(&self, model: &Arc<Model>) {
        #[cfg(target_os = "linux")]
        {
            // Not when it would push everything else out of memory.
            if model.found.bytes < system_memory().1 / 2 {
                let model = model.clone();
                std::thread::spawn(move || model.found.files.iter().for_each(|(p, _)| read_ahead(p)));
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = model;
    }

    fn measured(&self, model: &Model) -> Option<Measured> {
        self.measured.lock().get(&Self::key(model)).copied()
    }

    fn remember(&self, model: &Model, now: Measured) {
        let text = {
            let mut all = self.measured.lock();
            if all.insert(Self::key(model), now).as_ref() == Some(&now) {
                return;
            }
            serde_json::to_vec_pretty(&*all).unwrap_or_default()
        };
        if let Err(e) = super::write_file(&self.measured_file, &text) {
            tracing::warn!("[LocalModels] {} was not written: {e}", self.measured_file.display());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::discover::Found;
    use super::super::gguf::GgufInfo;
    use super::*;

    fn start(share: Vec<u64>, partly: bool) -> Start {
        let found = Found {
            id: "local/a".into(),
            path: "/m/A.gguf".into(),
            files: Vec::new(),
            projector: Some("/m/mmproj.gguf".into()),
            bytes: 1,
            modified_ms: 1,
            info: GgufInfo::default(),
            problem: None,
            record: None,
        };
        let model = Model { id: "local/a".into(), found, settings: Default::default(), args: vec!["--temp".into(), "0.5".into()], context: 4096 };
        Start { serial: 1, model: Arc::new(model), context: 4096, partly, share }
    }
    fn gpu(name: &str) -> Gpu {
        Gpu { name: name.into(), label: "GPU".into(), total: 100, free: 100 }
    }
    fn args(devices: &[Gpu], s: &Start) -> String {
        let l = llama_launch(Path::new("/x"), devices, s, 1234, "secret");
        assert!(!l.args.iter().any(|a| a.to_string_lossy().contains("secret")));
        l.args.iter().map(|a| a.to_string_lossy().into_owned()).collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn arguments() {
        let one = args(&[gpu("CUDA0")], &start(vec![50], false));
        assert_eq!(one, "-m /m/A.gguf --host 127.0.0.1 --port 1234 --alias local/a -c 4096 -dev CUDA0 -ngl 999 --mmproj /m/mmproj.gguf --temp 0.5");
        let second = args(&[gpu("CUDA0"), gpu("CUDA1")], &start(vec![0, 50], false));
        assert!(second.contains("-dev CUDA1 -ngl 999"), "{second}");
        let both = args(&[gpu("CUDA0"), gpu("CUDA1")], &start(vec![50, 50], true));
        assert!(!both.contains("-dev") && !both.contains("-ngl"), "{both}");
        let cpu = args(&[gpu("CPU")], &start(vec![50], false));
        assert!(cpu.contains("-ngl 0") && !cpu.contains("-dev"), "{cpu}");
    }

    fn pulled(kind: store::Kind, family: &str, parts: &[(&str, &str)], share: Vec<u64>) -> Start {
        let parts = parts.iter().map(|(role, file)| store::Part { role: role.to_string(), file: file.to_string(), bytes: 1, sha256: None, from: "x".into() }).collect();
        let mut s = start(share, false);
        let model = Arc::make_mut(&mut s.model);
        model.args.clear();
        model.found.record = Some(Arc::new(store::Record { id: "a".into(), kind, family: Some(family.into()), source: "s".into(), license: None, pulled: 1, parts }));
        s
    }
    fn words(l: &Launch) -> String {
        l.args.iter().map(|a| a.to_string_lossy().into_owned()).collect::<Vec<_>>().join(" ")
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn programs_for_pictures_and_speech() {
        let (d, e) = (Path::new("/d"), Path::new("/e"));
        let cards = [gpu("CUDA0"), gpu("CUDA1")];
        let s = pulled(store::Kind::Image, "qwen-image-edit", &[("diffusion-model", "a/b/q.gguf"), ("llm", "a/c/l.gguf"), ("vae", "a/d/v.safetensors")], vec![0, 20 << 30]);
        let l = words(&pictures_launch(d, &cards, &s, 7, Path::new("/k"), e).unwrap());
        assert!(l.contains("--listen-ip 127.0.0.1 --listen-port 7") && l.contains("--api-key-file /k"), "{l}");
        assert!(l.contains("--backend cuda1 --max-vram cuda1=19.50 --diffusion-model /d/a/b/q.gguf --llm /d/a/c/l.gguf --vae /d/a/d/v.safetensors"), "{l}");
        assert!(l.ends_with("--model-args qwen_image_zero_cond_t=true"), "{l}");
        assert!(!words(&pictures_launch(d, &[gpu("CPU")], &s, 7, Path::new("/k"), e).unwrap()).contains("--backend"));
        // A record can't bring arguments of its own.
        let s = pulled(store::Kind::Image, "sdxl", &[("model", "a/b/q.gguf"), ("output-dir", "a/x")], vec![1]);
        assert!(pictures_launch(d, &cards, &s, 7, Path::new("/k"), e).is_err());
        let s = pulled(store::Kind::Speech, "kokoro", &[("model", "a/k/k.gguf"), ("voice", "a/v/kokoro-voice-ff_siwis.gguf"), ("voice", "a/v/kokoro-voice-af_heart.gguf")], vec![1 << 30, 0]);
        let l = speech_launch(d, &cards, &s, 7, "secret", e).unwrap();
        assert!(words(&l).ends_with("-m /d/a/k/k.gguf --backend kokoro --voice-dir /d/a/v --voice /d/a/v/kokoro-voice-af_heart.gguf --gpu-backend cuda -dev 0"), "{}", words(&l));
        assert!(!words(&l).contains("secret") && l.env.contains(&("CRISPASR_API_KEYS".into(), "secret".into())));
        assert!(words(&speech_launch(d, &[gpu("CPU")], &s, 7, "secret", e).unwrap()).ends_with(" -ng"));
    }

    #[test]
    fn a_command_of_its_own() {
        let mut s = start(vec![50], false);
        let model = Arc::make_mut(&mut s.model);
        model.settings.command = ["vllm", "serve", "/m/x", "--port", "{port}", "--api-key={key}"].map(String::from).to_vec();
        let l = custom_launch(&s, 99, "k");
        assert_eq!(l.program, PathBuf::from("vllm"));
        assert_eq!(l.args, ["serve", "/m/x", "--port", "99", "--api-key=k"].map(OsString::from));
    }

    #[test]
    fn reasons() {
        let say = |lines: &[&str]| reason(&lines.iter().map(|l| l.to_string()).collect::<Vec<_>>(), "it stopped with exit code 1");
        assert!(say(&["ggml_backend_cuda_buffer_type_alloc_buffer: failed to allocate CUDA0 buffer of size 99", "failed to load model"]).out_of_memory);
        assert!(say(&["llama_model_load: error loading model: unknown model architecture: 'zeta9'"]).message.contains("(zeta9)"));
        assert!(say(&["error loading model: tensor 'x' data is not within the file bounds, model is corrupted or incomplete"]).message.contains("damaged"));
        assert_eq!(
            say(&["/x/llama-server: error while loading shared libraries: libcudart.so.12: cannot open shared object file: No such file or directory"]).message,
            "error while loading shared libraries: libcudart.so.12: cannot open shared object file: No such file or directory (it stopped with exit code 1)"
        );
        assert_eq!(say(&["error: invalid argument: --nope"]).message, "error: invalid argument: --nope (it stopped with exit code 1)");
        assert_eq!(say(&["hello"]).message, "it stopped with exit code 1");
        assert!(say(&["sd-server: /lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.38' not found (required by sd-server)"]).message.contains("glibc 2.38"));
    }

    #[test]
    fn integrated_graphics() {
        assert!(is_integrated("Intel(R) UHD Graphics 770") && is_integrated("AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)"));
        assert!(!is_integrated("NVIDIA GeForce RTX 4090") && !is_integrated("AMD Radeon RX 7900 XTX (RADV NAVI31)"));
    }

    #[test]
    fn system_memory_is_read() {
        let (total, free) = system_memory();
        assert!(total > 0 && free > 0 && free <= total);
    }
}
