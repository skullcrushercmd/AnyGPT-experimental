//! Settings of the local models: `LOCAL_MODELS_*` variables, and `local-models.json` for
//! settings of single models. The README has the table.

use std::path::{Path, PathBuf};

use indexmap::IndexMap;
use serde::Deserialize;

/// The settings of one model in `local-models.json`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelSettings {
    /// Context in tokens, in place of `LOCAL_MODELS_CONTEXT`.
    pub context: Option<u64>,
    /// More arguments for `llama-server`.
    pub args: Vec<String>,
    /// Other names for it in the model list.
    pub aliases: Vec<String>,
    /// Leaves it out of the model list.
    pub hidden: bool,
    /// Keeps it on the GPU when it is idle; it only makes way when nothing else will do.
    pub keep: bool,
    /// Another server for it, as program and arguments. `{port}` becomes the port to
    /// listen on (on 127.0.0.1); it answers the OpenAI API there and `/health` when ready.
    pub command: Vec<String>,
    /// The GPU memory `command` needs.
    pub memory_gb: Option<f64>,
    /// The name `command` knows the model by.
    pub upstream_model: Option<String>,
    pub capabilities: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SettingsFile {
    pub models: IndexMap<String, ModelSettings>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// Folders to look in, before the usual places.
    pub dirs: Vec<PathBuf>,
    pub usual_places: bool,
    pub prefix: String,
    pub llama_server: Option<PathBuf>,
    /// stable-diffusion.cpp's `sd-server`, for pictures and videos.
    pub sd_server: Option<PathBuf>,
    /// CrispASR's `crispasr`, for speech.
    pub crispasr: Option<PathBuf>,
    /// Where pulled models go.
    pub downloads: PathBuf,
    pub context: u64,
    pub args: Vec<String>,
    /// The devices to use (`CUDA0,CUDA1`); empty = all.
    pub devices: Vec<String>,
    /// Most memory to use on each device.
    pub gpu_memory: Option<u64>,
    /// Memory to leave free on each device.
    pub gpu_reserve: u64,
    pub max_loaded: usize,
    pub park: bool,
    /// System memory to leave free when models are parked.
    pub ram_reserve: Option<u64>,
    pub park_idle_ms: u64,
    pub idle_ms: u64,
    pub cpu_offload: bool,
    pub queue_timeout_ms: u64,
    pub request_timeout_ms: u64,
    pub scan_ms: u64,
    pub port: u16,
    pub state_dir: PathBuf,
    pub preload: Vec<String>,
    pub settings_file: PathBuf,
}

/// Splits like a shell does for plain words and quotes: `--a "b c"`.
pub fn words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut word = String::new();
    let mut started = false;
    let mut quote: Option<char> = None;
    for c in text.chars() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => word.push(c),
            None if c == '"' || c == '\'' => {
                quote = Some(c);
                started = true;
            }
            None if c.is_whitespace() => {
                if started {
                    out.push(std::mem::take(&mut word));
                    started = false;
                }
            }
            None => {
                word.push(c);
                started = true;
            }
        }
    }
    if started {
        out.push(word);
    }
    out
}

fn truthy(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
}

fn falsy(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off")
}

/// `~/x` -> `<home>/x`.
pub fn expand(path: &str, home: Option<&Path>) -> PathBuf {
    match (path.strip_prefix('~'), home) {
        (Some(""), Some(home)) => home.to_path_buf(),
        (Some(rest), Some(home)) if rest.starts_with(['/', '\\']) => home.join(&rest[1..]),
        _ => PathBuf::from(path),
    }
}

/// The settings, or `None` when local models aren't turned on.
pub fn read(get: &dyn Fn(&str) -> Option<String>) -> Option<Config> {
    let text = |name: &str| get(name).map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
    let dirs = text("LOCAL_MODELS_DIRS");
    match text("LOCAL_MODELS") {
        Some(v) if falsy(&v) => return None,
        Some(v) if truthy(&v) => {}
        _ if dirs.is_some() => {}
        _ => return None,
    }
    let home = text("HOME").or_else(|| text("USERPROFILE")).map(PathBuf::from);
    let home = home.as_deref();
    let number = |name: &str, default: f64| -> f64 {
        match text(name) {
            None => default,
            Some(v) => match v.parse::<f64>() {
                Ok(n) if n.is_finite() && n >= 0.0 => n,
                _ => {
                    tracing::warn!("[LocalModels] {name} is not a number, using {default}.");
                    default
                }
            },
        }
    };
    let flag = |name: &str, default: bool| text(name).map_or(default, |v| if default { !falsy(&v) } else { truthy(&v) });
    let list = |name: &str| -> Vec<String> { text(name).map(|v| v.split(',').map(|p| p.trim().to_string()).filter(|p| !p.is_empty()).collect()).unwrap_or_default() };
    let bytes = |gb: f64| (gb * (1u64 << 30) as f64) as u64;
    let state_dir = text("LOCAL_MODELS_STATE_DIR").map(|p| expand(&p, home)).unwrap_or_else(|| {
        text("ANYGPT_RUNTIME_DIR").map_or_else(|| PathBuf::from(".control-plane"), PathBuf::from).join("local-models")
    });
    let dirs: Vec<PathBuf> = dirs
        .map(|d| std::env::split_paths(&d).flat_map(|p| p.to_string_lossy().split(',').map(|s| s.trim().to_string()).collect::<Vec<_>>()).filter(|p| !p.is_empty()).map(|p| expand(&p, home)).collect())
        .unwrap_or_default();
    // Next to the models of the user, but not into a folder that another program manages.
    let managed = |d: &Path| d.join("manifests").is_dir() || d.ends_with("hub");
    let downloads = text("LOCAL_MODELS_DOWNLOAD_DIR").map(|p| expand(&p, home)).or_else(|| dirs.first().filter(|d| !managed(d)).cloned()).unwrap_or_else(|| state_dir.join("models"));
    // The prefix may be empty; a missing one is `local/`.
    let prefix = get("LOCAL_MODELS_PREFIX").map_or_else(|| "local/".to_string(), |p| p.trim().to_ascii_lowercase());
    Some(Config {
        dirs,
        usual_places: flag("LOCAL_MODELS_USUAL_PLACES", true),
        prefix,
        llama_server: text("LOCAL_MODELS_LLAMA_SERVER").map(|p| expand(&p, home)),
        sd_server: text("LOCAL_MODELS_SD_SERVER").map(|p| expand(&p, home)),
        crispasr: text("LOCAL_MODELS_CRISPASR").map(|p| expand(&p, home)),
        downloads,
        context: (number("LOCAL_MODELS_CONTEXT", 32_768.0) as u64).max(512),
        args: text("LOCAL_MODELS_ARGS").map(|v| words(&v)).unwrap_or_default(),
        devices: list("LOCAL_MODELS_DEVICES"),
        gpu_memory: Some(bytes(number("LOCAL_MODELS_GPU_MEMORY_GB", 0.0))).filter(|b| *b > 0),
        gpu_reserve: bytes(number("LOCAL_MODELS_GPU_RESERVE_GB", 0.5)),
        max_loaded: number("LOCAL_MODELS_MAX_LOADED", 0.0) as usize,
        park: flag("LOCAL_MODELS_PARK", true),
        ram_reserve: text("LOCAL_MODELS_RAM_RESERVE_GB").map(|_| bytes(number("LOCAL_MODELS_RAM_RESERVE_GB", 4.0))),
        park_idle_ms: number("LOCAL_MODELS_PARK_IDLE_MS", 5_000.0) as u64,
        idle_ms: (number("LOCAL_MODELS_IDLE_MINUTES", 30.0) * 60_000.0) as u64,
        cpu_offload: flag("LOCAL_MODELS_CPU_OFFLOAD", true),
        queue_timeout_ms: (number("LOCAL_MODELS_QUEUE_TIMEOUT_MS", 600_000.0) as u64).max(1_000),
        request_timeout_ms: (number("LOCAL_MODELS_REQUEST_TIMEOUT_MS", 1_800_000.0) as u64).max(1_000),
        scan_ms: (number("LOCAL_MODELS_SCAN_SECONDS", 30.0) * 1000.0) as u64,
        port: number("LOCAL_MODELS_PORT", 0.0) as u16,
        state_dir,
        preload: list("LOCAL_MODELS_PRELOAD"),
        settings_file: text("LOCAL_MODELS_FILE").map_or_else(|| PathBuf::from("local-models.json"), |p| expand(&p, home)),
    })
}

pub fn from_env() -> Option<Config> {
    read(&|name| std::env::var(name).ok())
}

/// `local-models.json`. A missing file is an empty one; a wrong one is an error to show.
pub fn read_settings(path: &Path) -> Result<SettingsFile, String> {
    match std::fs::read_to_string(path) {
        Ok(text) if text.trim().is_empty() => Ok(SettingsFile::default()),
        Ok(text) => serde_json::from_str(&text).map_err(|e| format!("{} was not read: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(SettingsFile::default()),
        Err(e) => Err(format!("{} was not read: {e}", path.display())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with(vars: &[(&str, &str)]) -> Option<Config> {
        let vars: Vec<(String, String)> = vars.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        read(&move |name| vars.iter().find(|(k, _)| k == name).map(|(_, v)| v.clone()))
    }

    #[test]
    fn off_unless_asked_for() {
        assert_eq!(with(&[]), None);
        assert_eq!(with(&[("LOCAL_MODELS", "0"), ("LOCAL_MODELS_DIRS", "/m")]), None);
        assert_eq!(with(&[("LOCAL_MODELS", "maybe")]), None);
        assert!(with(&[("LOCAL_MODELS", "1")]).is_some());
        assert_eq!(with(&[("LOCAL_MODELS_DIRS", "/m")]).unwrap().dirs, [PathBuf::from("/m")]);
    }

    #[test]
    fn values() {
        let c = with(&[
            ("LOCAL_MODELS", "true"),
            ("HOME", "/home/u"),
            ("LOCAL_MODELS_DIRS", "~/models, /data/llm"),
            ("LOCAL_MODELS_ARGS", "--temp 0.7 --chat-template-kwargs '{\"a\": 1}'"),
            ("LOCAL_MODELS_GPU_MEMORY_GB", "20"),
            ("LOCAL_MODELS_CONTEXT", "lots"),
            ("LOCAL_MODELS_PREFIX", ""),
            ("LOCAL_MODELS_PARK", "off"),
            ("LOCAL_MODELS_DEVICES", "CUDA0,CUDA1"),
            ("ANYGPT_RUNTIME_DIR", "/run/anygpt"),
        ])
        .unwrap();
        assert_eq!(c.dirs, [PathBuf::from("/home/u/models"), PathBuf::from("/data/llm")]);
        assert_eq!(c.args, ["--temp", "0.7", "--chat-template-kwargs", "{\"a\": 1}"]);
        assert_eq!((c.gpu_memory, c.context, c.prefix.as_str(), c.park), (Some(20 << 30), 32_768, "", false));
        assert_eq!(c.devices, ["CUDA0", "CUDA1"]);
        assert_eq!(c.state_dir, PathBuf::from("/run/anygpt/local-models"));
        // Pulled models go to the first folder of the user, unless there is a better one.
        assert_eq!(c.downloads, PathBuf::from("/home/u/models"));
        assert_eq!(with(&[("LOCAL_MODELS_DIRS", "/m"), ("LOCAL_MODELS_DOWNLOAD_DIR", "/big")]).unwrap().downloads, PathBuf::from("/big"));
        let d = with(&[("LOCAL_MODELS", "1")]).unwrap();
        assert_eq!((d.prefix.as_str(), d.gpu_memory, d.idle_ms, d.park, d.usual_places), ("local/", None, 1_800_000, true, true));
        assert_eq!(d.downloads, d.state_dir.join("models"));
    }

    #[test]
    fn the_settings_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("local-models.json");
        assert_eq!(read_settings(&path).unwrap(), SettingsFile::default());
        std::fs::write(&path, r#"{"models": {"a": {"context": 8192, "keep": true, "aliases": ["fast"]}, "b": {"command": ["serve", "{port}"], "memory_gb": 5.5}}}"#).unwrap();
        let s = read_settings(&path).unwrap();
        assert_eq!((s.models["a"].context, s.models["a"].keep, s.models["b"].memory_gb), (Some(8192), true, Some(5.5)));
        std::fs::write(&path, r#"{"models": {"a": {"contxt": 1}}}"#).unwrap();
        assert!(read_settings(&path).unwrap_err().contains("contxt"));
    }

    #[test]
    fn shell_words() {
        assert_eq!(words("  a  'b c' d\"e f\"  "), ["a", "b c", "de f"]);
        assert_eq!(words("--x ''"), ["--x", ""]);
        assert!(words("  ").is_empty());
    }
}
