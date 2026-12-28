//! Finds the models that are already on this machine: in the folders of the settings, and
//! where the usual programs keep their downloads (Hugging Face, llama.cpp, LM Studio,
//! Ollama, Jan, GPT4All). It only reads.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use super::config::Config;
use super::gguf::{self, GgufInfo};
use super::pull::PICTURE_ARCHITECTURES;
use super::store::{self, Kind, Record};

const MAX_DEPTH: usize = 7;
const MAX_FOLDERS: usize = 20_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    /// GGUF files in folders, in any arrangement.
    Folder,
    /// llama.cpp's own older cache: every file in one folder, `<owner>_<repo>_<file>`.
    LlamaCache,
    Ollama,
}

/// A model on disk.
#[derive(Debug, Clone, PartialEq)]
pub struct Found {
    /// The name in the model list.
    pub id: String,
    /// The file to load (the first one of a split model).
    pub path: PathBuf,
    /// All its files with their sizes.
    pub files: Vec<(PathBuf, u64)>,
    /// The part that reads pictures or sound, in a file of its own.
    pub projector: Option<PathBuf>,
    pub bytes: u64,
    pub modified_ms: u64,
    pub info: GgufInfo,
    /// Why it can't be served.
    pub problem: Option<String>,
    /// How it was pulled, if AnyGPT did that.
    pub record: Option<Arc<Record>>,
}

impl Found {
    pub fn kind(&self) -> Kind {
        self.record.as_ref().map_or(Kind::Text, |r| r.kind)
    }
}

type Stamp = (u64, u64);

/// What the headers said, so an unchanged file is read once.
#[derive(Default)]
pub struct Cache {
    headers: HashMap<PathBuf, (Stamp, Result<GgufInfo, String>)>,
}

impl Cache {
    fn header(&mut self, path: &Path, stamp: Stamp) -> Result<GgufInfo, String> {
        if let Some((at, info)) = self.headers.get(path) {
            if *at == stamp {
                return info.clone();
            }
        }
        let info = gguf::read(path).map_err(|e| e.to_string());
        self.headers.insert(path.to_path_buf(), (stamp, info.clone()));
        info
    }
}

/// Where to look, in order.
pub fn places(config: &Config, get: &dyn Fn(&str) -> Option<String>) -> Vec<(Place, PathBuf)> {
    let mut out: Vec<(Place, PathBuf)> = Vec::new();
    for dir in &config.dirs {
        // An Ollama folder named in the settings is read as one.
        let place = if dir.join("manifests").is_dir() && dir.join("blobs").is_dir() { Place::Ollama } else { Place::Folder };
        out.push((place, dir.clone()));
    }
    if config.usual_places {
        let var = |name: &str| get(name).map(|v| v.trim().to_string()).filter(|v| !v.is_empty()).map(PathBuf::from);
        let home = var("HOME").or_else(|| var("USERPROFILE"));
        let in_home = |rest: &str| home.as_ref().map(|h| h.join(rest));
        let cache = var("XDG_CACHE_HOME").or_else(|| in_home(".cache"));
        let hub = var("HF_HUB_CACHE").or_else(|| var("HF_HOME").map(|h| h.join("hub"))).or_else(|| cache.as_ref().map(|c| c.join("huggingface/hub")));
        let mut add = |place: Place, path: Option<PathBuf>| out.extend(path.map(|p| (place, p)));
        add(Place::Folder, Some(PathBuf::from("models")));
        add(Place::Folder, in_home("models"));
        add(Place::Folder, hub);
        add(Place::LlamaCache, var("LLAMA_CACHE"));
        add(Place::LlamaCache, cache.as_ref().map(|c| c.join("llama.cpp")));
        add(Place::LlamaCache, in_home("Library/Caches/llama.cpp"));
        add(Place::Folder, in_home(".lmstudio/models"));
        add(Place::Folder, cache.as_ref().map(|c| c.join("lm-studio/models")));
        add(Place::Ollama, var("OLLAMA_MODELS"));
        add(Place::Ollama, in_home(".ollama/models"));
        add(Place::Ollama, Some(PathBuf::from("/usr/share/ollama/.ollama/models")));
        add(Place::Folder, in_home(".local/share/Jan/data/llamacpp/models"));
        add(Place::Folder, in_home(".local/share/nomic.ai/GPT4All"));
        add(Place::Folder, in_home("Library/Application Support/Jan/data/llamacpp/models"));
        add(Place::Folder, in_home("Library/Application Support/nomic.ai/GPT4All"));
    }
    let mut seen = HashSet::new();
    out.retain(|(_, p)| p.canonicalize().is_ok_and(|c| c.is_dir() && seen.insert(c)));
    out
}

// ---------------------------------------------------------------------------
// Names
// ---------------------------------------------------------------------------

/// `name-00002-of-00003.gguf` -> (`name`, 2, 3).
fn split_part(stem: &str) -> Option<(&str, u32, u32)> {
    let (rest, of) = stem.rsplit_once("-of-")?;
    let (name, part) = rest.rsplit_once('-')?;
    let five = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    (five(of) && five(part)).then(|| (name, part.parse().unwrap_or(0), of.parse().unwrap_or(0)))
}

fn is_quant(word: &str) -> bool {
    let w = word.to_ascii_lowercase();
    let digits = |s: &str| s.starts_with(|c: char| c.is_ascii_digit());
    matches!(w.as_str(), "ud" | "i1" | "f16" | "f32" | "bf16" | "fp16" | "fp32" | "imat" | "qat")
        || w.strip_prefix("iq").is_some_and(digits)
        || w.strip_prefix('q').is_some_and(digits)
        || w.strip_prefix("tq").is_some_and(digits)
        || (w.starts_with("mxfp") && w.len() == 5)
}

/// The name without how it was compressed: `Qwen3-VL-8B-Instruct-UD-Q4_K_XL` ->
/// `qwen3-vl-8b-instruct`.
fn base_name(stem: &str) -> String {
    let mut words: Vec<&str> = stem.split(['-', '.']).collect();
    while words.len() > 1 && words.last().is_some_and(|w| w.is_empty() || is_quant(w)) {
        words.pop();
    }
    words.join("-").to_ascii_lowercase()
}

fn is_projector_name(name: &str) -> bool {
    name.to_ascii_lowercase().contains("mmproj")
}

/// Files that belong to a model but aren't one: draft heads and importance matrices.
fn is_helper_name(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    ["mtp-", "dflash-", "dspark-", "imatrix"].iter().any(|p| n.starts_with(p)) || n.contains(".imatrix")
}

/// A name as it stands in the model list: lower case, no spaces.
pub(super) fn clean_id(name: &str) -> String {
    let mut out = String::new();
    for c in name.to_lowercase().chars() {
        let c = if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ':' | '/' | '-') { c } else { '-' };
        if c != '-' || !out.ends_with('-') {
            out.push(c);
        }
    }
    out.trim_matches(['-', '/', '.']).to_string()
}

/// `models--owner--repo` (Hugging Face cache) or a plain folder name.
fn repo_name(path: &Path) -> Option<String> {
    for dir in path.ancestors() {
        let name = dir.file_name()?.to_string_lossy();
        if let Some(repo) = name.strip_prefix("models--") {
            return Some(repo.rsplit("--").next().unwrap_or(repo).to_string());
        }
        let revision = name.len() == 40 && name.bytes().all(|b| b.is_ascii_hexdigit());
        if !revision && !matches!(name.as_ref(), "snapshots" | "main" | "gguf" | "GGUF") {
            return Some(name.into_owned());
        }
    }
    None
}

pub(super) fn without_gguf(name: &str) -> &str {
    let n = name.len();
    if n > 5 && name.is_char_boundary(n - 5) && (name[n - 5..].eq_ignore_ascii_case("-gguf") || name[n - 5..].eq_ignore_ascii_case("_gguf")) {
        &name[..n - 5]
    } else {
        name
    }
}

// ---------------------------------------------------------------------------
// Looking
// ---------------------------------------------------------------------------

fn stamp(path: &Path) -> Option<Stamp> {
    let meta = std::fs::metadata(path).ok()?;
    let modified = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_millis() as u64);
    meta.is_file().then_some((meta.len(), modified))
}

struct Search<'a> {
    cache: &'a mut Cache,
    folders: usize,
    seen_dirs: HashSet<PathBuf>,
    seen_files: HashSet<PathBuf>,
    found: Vec<Found>,
}

/// All models in these places, after those that were pulled into `downloads`. The ids
/// are unique and carry the prefix.
pub fn scan(places: &[(Place, PathBuf)], downloads: &Path, prefix: &str, cache: &mut Cache) -> Vec<Found> {
    let mut search = Search { cache, folders: 0, seen_dirs: HashSet::new(), seen_files: HashSet::new(), found: Vec::new() };
    for record in store::records(downloads) {
        search.pulled(downloads, record);
    }
    for (place, path) in places {
        match place {
            Place::Folder => search.folder(path, 0, false),
            Place::LlamaCache => search.folder(path, 0, true),
            Place::Ollama => search.ollama(path),
        }
    }
    let mut out: Vec<Found> = Vec::new();
    let mut taken: HashMap<String, u64> = HashMap::new();
    for mut f in search.found {
        let name = if f.id.is_empty() { "model".to_string() } else { f.id.clone() };
        let mut id = format!("{prefix}{name}");
        let mut n = 2;
        while taken.get(&id).is_some_and(|bytes| *bytes != f.bytes) {
            id = format!("{prefix}{name}-{n}");
            n += 1;
        }
        // The same download in two places is one model.
        if taken.insert(id.clone(), f.bytes).is_some() {
            continue;
        }
        f.id = id;
        out.push(f);
    }
    out
}

impl Search<'_> {
    /// A model with a record. Its files are not looked at again: the text encoder of a
    /// picture model is a file like that of a chat model, but isn't one here.
    fn pulled(&mut self, downloads: &Path, record: Record) {
        let mut files = Vec::new();
        let (mut modified, mut lost) = (0, None);
        for part in &record.parts {
            let Some(path) = store::inside(downloads, &part.file) else { return };
            match stamp(&path) {
                Some((bytes, at)) if bytes == part.bytes => modified = modified.max(at),
                _ => lost = Some(part.file.clone()),
            }
            if let Ok(real) = path.canonicalize() {
                self.seen_files.insert(real);
            }
            files.push((path, part.bytes));
        }
        let of = |role: &str| record.parts.iter().zip(&files).filter(|(p, _)| p.role == role).map(|(_, f)| f.0.clone()).collect::<Vec<_>>();
        let path = files[0].0.clone();
        let mut found = Found {
            id: record.id.clone(),
            path: path.clone(),
            projector: None,
            bytes: record.parts.iter().filter(|p| p.role != "projector").map(|p| p.bytes).sum(),
            modified_ms: modified,
            info: GgufInfo::default(),
            problem: lost.map(|f| format!("its file {f} is gone or changed; pull it again")),
            files,
            record: None,
        };
        let projector = of("projector").into_iter().next();
        let is_text = record.kind == Kind::Text;
        found.record = Some(Arc::new(record));
        if is_text && found.problem.is_none() {
            match stamp(&path).map(|at| self.cache.header(&path, at)) {
                Some(Ok(info)) => found.info = info,
                Some(Err(e)) => found.problem = Some(e),
                None => found.problem = Some("its file is gone".into()),
            }
            self.add(found, projector);
        } else {
            self.found.push(found);
        }
    }

    fn folder(&mut self, dir: &Path, depth: usize, flat: bool) {
        self.folders += 1;
        if depth > MAX_DEPTH || self.folders > MAX_FOLDERS {
            return;
        }
        let Ok(real) = dir.canonicalize() else { return };
        if !self.seen_dirs.insert(real) {
            return;
        }
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        let mut names: Vec<(String, PathBuf)> = entries.flatten().map(|e| (e.file_name().to_string_lossy().into_owned(), e.path())).collect();
        names.sort();
        // A Hugging Face repository: only the version in use.
        if names.iter().any(|(n, _)| n == "snapshots") && names.iter().any(|(n, _)| n == "blobs") {
            let used = std::fs::read_to_string(dir.join("refs/main")).ok().map(|r| dir.join("snapshots").join(r.trim())).filter(|d| d.is_dir());
            self.folder(&used.unwrap_or_else(|| dir.join("snapshots")), depth + 1, false);
            return;
        }
        let mut ggufs: Vec<(String, PathBuf)> = Vec::new();
        let (mut folders, mut tensors, mut config) = (Vec::new(), 0u64, false);
        for (name, path) in names {
            if name.starts_with('.') {
                continue;
            }
            if path.is_dir() {
                folders.push(path);
            } else if name.to_ascii_lowercase().ends_with(".gguf") {
                ggufs.push((name[..name.len() - 5].to_string(), path));
            } else if name.ends_with(".safetensors") && !name.contains("adapter") {
                tensors += stamp(&path).map_or(0, |s| s.0);
            } else if name == "config.json" {
                config = true;
            }
        }
        if ggufs.is_empty() && tensors > 0 && config {
            self.safetensors(dir, tensors);
        }
        if flat {
            // One folder for all: what stands before the file name is the repository.
            let mut groups: BTreeMap<String, Vec<(String, PathBuf)>> = BTreeMap::new();
            for (stem, path) in ggufs {
                let at = stem.to_ascii_lowercase().find("-gguf_").map_or(0, |i| i + 6);
                groups.entry(stem[..at].to_string()).or_default().push((stem[at..].to_string(), path));
            }
            for (_, group) in groups {
                self.group(dir, group);
            }
        } else {
            self.group(dir, ggufs);
        }
        for f in folders {
            self.folder(&f, depth + 1, flat);
        }
    }

    /// The GGUF files of one folder.
    fn group(&mut self, dir: &Path, files: Vec<(String, PathBuf)>) {
        let mut models: Vec<(String, Vec<PathBuf>, Option<String>)> = Vec::new();
        let mut projectors: Vec<(String, PathBuf)> = Vec::new();
        let mut split: BTreeMap<(String, u32), BTreeMap<u32, PathBuf>> = BTreeMap::new();
        for (stem, path) in files {
            if is_helper_name(&stem) {
                continue;
            }
            if is_projector_name(&stem) {
                projectors.push((stem, path));
            } else if let Some((name, part, of)) = split_part(&stem) {
                split.entry((name.to_string(), of)).or_default().insert(part, path);
            } else {
                models.push((stem, vec![path], None));
            }
        }
        for ((name, of), parts) in split {
            let missing: Vec<String> = (1..=of).filter(|p| !parts.contains_key(p)).map(|p| p.to_string()).collect();
            let problem = (!missing.is_empty()).then(|| format!("part {} of {of} is missing", missing.join(", ")));
            models.push((name, parts.into_values().collect(), problem));
        }
        let mut ready: Vec<(String, Found)> = Vec::new();
        for (stem, paths, problem) in models {
            // `model.gguf` says nothing: take the name of the folder.
            let base = base_name(&stem);
            let named = if matches!(base.as_str(), "model" | "ggml-model" | "ggml") {
                let repo = repo_name(dir).unwrap_or_default();
                match stem.to_ascii_lowercase().strip_prefix(&base) {
                    Some(quant) => format!("{}{quant}", without_gguf(&repo)),
                    None => repo,
                }
            } else {
                stem.clone()
            };
            if let Some(found) = self.model(&named, paths, problem) {
                ready.push((base, found));
            }
        }
        let one_model = ready.windows(2).all(|w| w[0].0 == w[1].0);
        for (base, found) in ready {
            let projector = pick_projector(&base, &projectors, one_model);
            self.add(found, projector);
        }
    }

    fn model(&mut self, name: &str, paths: Vec<PathBuf>, problem: Option<String>) -> Option<Found> {
        let first = paths.first()?.clone();
        let real = first.canonicalize().ok()?;
        if !self.seen_files.insert(real.clone()) {
            return None;
        }
        let mut files = Vec::new();
        let (mut bytes, mut modified) = (0, 0);
        for p in paths {
            let (size, at) = stamp(&p)?;
            bytes += size;
            modified = modified.max(at);
            files.push((p, size));
        }
        let (info, trouble) = match self.cache.header(&real, stamp(&first)?) {
            Ok(info) => (info, None),
            Err(e) => (GgufInfo::default(), Some(e)),
        };
        let draws = PICTURE_ARCHITECTURES.contains(&info.architecture.as_str());
        if trouble.is_none() && info.is_companion() && !draws {
            return None;
        }
        let alone = draws.then(|| "it makes pictures or videos and needs more files beside it; pull it to get them all".to_string());
        Some(Found { id: clean_id(name), path: first, files, projector: None, bytes, modified_ms: modified, info, problem: problem.or(trouble).or(alone), record: None })
    }

    /// Adds a model with what its projector lets it take in.
    fn add(&mut self, mut found: Found, projector: Option<PathBuf>) {
        if let Some(path) = projector {
            match stamp(&path).map(|at| self.cache.header(&path, at)) {
                Some(Ok(p)) => {
                    found.info.audio = p.audio;
                    found.info.vision = p.vision || !p.audio;
                    found.projector = Some(path);
                }
                // Without it the model still reads text.
                _ => tracing::warn!("[LocalModels] {} is not readable, {} is served without it.", path.display(), found.id),
            }
        }
        self.found.push(found);
    }

    fn safetensors(&mut self, dir: &Path, bytes: u64) {
        let Some(name) = repo_name(dir) else { return };
        let modified = stamp(&dir.join("config.json")).map_or(0, |s| s.1);
        self.found.push(Found {
            id: clean_id(&name),
            path: dir.to_path_buf(),
            files: vec![(dir.to_path_buf(), bytes)],
            projector: None,
            bytes,
            modified_ms: modified,
            info: GgufInfo::default(),
            problem: Some("it is in the safetensors format; pull its GGUF version, or give it a `command` in local-models.json".into()),
            record: None,
        });
    }

    /// Ollama keeps files by their hash and says in a manifest which one is the model.
    fn ollama(&mut self, root: &Path) {
        let manifests = root.join("manifests");
        let mut stack = vec![(manifests.clone(), 0)];
        let mut files = Vec::new();
        while let Some((dir, depth)) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else { continue };
            for e in entries.flatten() {
                let path = e.path();
                if path.is_dir() {
                    if depth < 5 {
                        stack.push((path, depth + 1));
                    }
                } else {
                    files.push(path);
                }
            }
        }
        files.sort();
        for path in files {
            if stamp(&path).map_or(true, |s| s.0 > 1024 * 1024) {
                continue;
            }
            let Some(manifest) = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok()) else { continue };
            let layer = |kind: &str| -> Option<PathBuf> {
                let layers = manifest.get("layers")?.as_array()?;
                let digest = layers.iter().find(|l| l.get("mediaType").and_then(|m| m.as_str()) == Some(kind))?.get("digest")?.as_str()?;
                let hash = digest.strip_prefix("sha256:")?;
                (hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit())).then(|| root.join("blobs").join(format!("sha256-{hash}")))
            };
            let Some(model) = layer("application/vnd.ollama.image.model") else { continue };
            // manifests/<registry>/<namespace>/<name>/<tag>
            let parts: Vec<String> = path.strip_prefix(&manifests).map(|p| p.iter().map(|s| s.to_string_lossy().into_owned()).collect()).unwrap_or_default();
            let [.., name, tag] = parts.as_slice() else { continue };
            let id = if tag == "latest" { without_gguf(name).to_string() } else { format!("{}:{tag}", without_gguf(name)) };
            if !model.is_file() {
                continue;
            }
            if let Some(found) = self.model(&id, vec![model], None) {
                self.add(found, layer("application/vnd.ollama.image.projector").filter(|p| p.is_file()));
            }
        }
    }
}

/// The projector that belongs to a model, when that is clear.
fn pick_projector(base: &str, projectors: &[(String, PathBuf)], one_model: bool) -> Option<PathBuf> {
    // `mmproj-Qwen3-VL-8B-F16`, `Qwen3-VL-8B.mmproj-f16`, `mmproj-model-f16`, `mmproj-F16`
    let core = |stem: &str| -> String {
        let words = stem.split(['-', '.']).filter(|w| !is_quant(w)).flat_map(|w| w.split('_'));
        let words: Vec<&str> = words.filter(|w| !w.is_empty() && !w.eq_ignore_ascii_case("mmproj") && !w.eq_ignore_ascii_case("model") && !is_quant(w)).collect();
        words.join("-").to_ascii_lowercase()
    };
    let plain = base.replace('_', "-");
    let mut fitting: Vec<(&String, &PathBuf)> = projectors
        .iter()
        .filter(|(stem, _)| {
            let core = core(stem);
            if core.is_empty() { one_model } else { plain.contains(&core) || core.contains(&plain) }
        })
        .map(|(s, p)| (s, p))
        .collect();
    if fitting.is_empty() && one_model && projectors.len() == 1 {
        fitting = projectors.iter().map(|(s, p)| (s, p)).collect();
    }
    // F16 is what every engine reads; the others are the same thing in another precision.
    let rank = |stem: &str| {
        let s = stem.to_ascii_lowercase();
        if s.contains("bf16") { 1 } else if s.contains("f16") { 0 } else if s.contains("f32") { 3 } else { 2 }
    };
    fitting.into_iter().min_by_key(|(s, _)| (rank(s), s.len())).map(|(_, p)| p.clone())
}

#[cfg(test)]
mod tests {
    use super::super::gguf::testdata::{chat_model, gguf, V};
    use super::*;

    fn put(path: &Path, bytes: &[u8]) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }
    fn look(places: &[(Place, PathBuf)]) -> Vec<Found> {
        scan(places, Path::new("/nowhere"), "local/", &mut Cache::default())
    }
    fn ids(found: &[Found]) -> Vec<&str> {
        found.iter().map(|f| f.id.as_str()).collect()
    }

    #[test]
    fn names() {
        assert_eq!(split_part("Qwen3-235B-Q4_K_M-00002-of-00003"), Some(("Qwen3-235B-Q4_K_M", 2, 3)));
        assert_eq!(split_part("best-of-both"), None);
        assert_eq!(base_name("Qwen3-VL-8B-Instruct-UD-Q4_K_XL"), "qwen3-vl-8b-instruct");
        assert_eq!(base_name("gemma-3-4b-it.i1-IQ3_XS"), "gemma-3-4b-it");
        assert_eq!(base_name("Q4_0"), "q4_0");
        assert_eq!(clean_id("My Model (v2) Q4_K_M"), "my-model-v2-q4_k_m");
        assert_eq!(clean_id("llama3.2:3b"), "llama3.2:3b");
        assert_eq!(repo_name(Path::new("/c/hub/models--unsloth--Qwen3.5-9B-GGUF/snapshots/0123456789012345678901234567890123456789")).unwrap(), "Qwen3.5-9B-GGUF");
        assert_eq!(without_gguf("Qwen3.5-9B-GGUF"), "Qwen3.5-9B");
        assert_eq!(without_gguf("ü"), "ü");
    }

    #[test]
    fn folders() {
        let t = tempfile::tempdir().unwrap();
        let d = t.path();
        put(&d.join("Alpha-Q4_K_M.gguf"), &chat_model(16));
        put(&d.join("sub/deep/Beta-Q8_0-00001-of-00002.gguf"), &chat_model(16));
        put(&d.join("sub/deep/Beta-Q8_0-00002-of-00002.gguf"), &[0; 100]);
        put(&d.join("sub/deep/Gamma-00001-of-00003.gguf"), &chat_model(16));
        put(&d.join("some-repo-GGUF/ggml-model-q4_0.gguf"), &chat_model(16));
        put(&d.join("half.gguf"), &chat_model(16)[..60]);
        put(&d.join("mtp-Alpha.gguf"), &chat_model(16));
        put(&d.join(".hidden/x.gguf"), &chat_model(16));
        put(&d.join("notes.txt"), b"hello");
        let found = look(&[(Place::Folder, d.to_path_buf())]);
        assert_eq!(ids(&found), ["local/alpha-q4_k_m", "local/half", "local/some-repo-q4_0", "local/beta-q8_0", "local/gamma"]);
        assert_eq!(found[0].problem, None);
        assert!(found[1].problem.is_some());
        assert_eq!(found[3].files.len(), 2);
        assert_eq!(found[3].bytes, chat_model(16).len() as u64 + 100);
        assert_eq!(found[4].problem.as_deref(), Some("part 2, 3 of 3 is missing"));
    }

    #[test]
    fn a_hugging_face_cache() {
        let t = tempfile::tempdir().unwrap();
        let repo = t.path().join("models--org--Tiny-GGUF");
        let (old, new) = ("1".repeat(40), "2".repeat(40));
        put(&repo.join("blobs/aa"), &chat_model(16));
        put(&repo.join("refs/main"), new.as_bytes());
        put(&repo.join(format!("snapshots/{old}/Tiny-Q2_K.gguf")), &chat_model(8));
        std::fs::create_dir_all(repo.join(format!("snapshots/{new}"))).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("../../blobs/aa", repo.join(format!("snapshots/{new}/Tiny-Q4_K_M.gguf"))).unwrap();
        let st = t.path().join(format!("models--org--Big-Model/snapshots/{old}"));
        put(&st.join("model.safetensors"), &[0; 500]);
        put(&st.join("config.json"), b"{}");
        let found = look(&[(Place::Folder, t.path().to_path_buf())]);
        assert_eq!(ids(&found), ["local/big-model", "local/tiny-q4_k_m"]);
        assert!(found[0].problem.as_deref().unwrap().contains("safetensors"));
        assert_eq!(found[1].problem, None);
    }

    #[test]
    fn pulled_models() {
        let t = tempfile::tempdir().unwrap();
        let d = t.path();
        let clip = gguf(&[("general.architecture", V::Text("clip")), ("clip.has_vision_encoder", V::Bool(true))], None);
        put(&d.join("o/eye/Eye-Q4_0.gguf"), &chat_model(16));
        put(&d.join("o/eye/mmproj-F16.gguf"), &clip);
        put(&d.join("o/draw/Draw-Q8_0.gguf"), b"pictures");
        put(&d.join("o/enc/Encoder-Q4_0.gguf"), &chat_model(24));
        put(&d.join("own/Mine-Q4_0.gguf"), &chat_model(40));
        put(&d.join("own/Flux-Q4_0.gguf"), &gguf(&[("general.architecture", V::Text("flux"))], None));
        let part = |role: &str, file: &str| store::Part { role: role.into(), file: file.into(), bytes: std::fs::metadata(d.join(file)).unwrap().len(), sha256: None, from: "x".into() };
        let record = |id: &str, kind, parts| Record { id: id.into(), kind, family: None, source: "s".into(), license: None, pulled: 1, parts };
        store::save(d, &record("eye", Kind::Text, vec![part("model", "o/eye/Eye-Q4_0.gguf"), part("projector", "o/eye/mmproj-F16.gguf")])).unwrap();
        store::save(d, &record("draw", Kind::Image, vec![part("diffusion-model", "o/draw/Draw-Q8_0.gguf"), part("llm", "o/enc/Encoder-Q4_0.gguf")])).unwrap();
        let look = || scan(&[(Place::Folder, d.to_path_buf())], d, "local/", &mut Cache::default());
        let found = look();
        // The text encoder isn't offered as a model of its own.
        assert_eq!(ids(&found), ["local/draw", "local/eye", "local/flux-q4_0", "local/mine-q4_0"]);
        assert_eq!((found[0].kind(), found[0].files.len(), found[0].problem.clone()), (Kind::Image, 2, None));
        assert!(found[1].info.vision && found[1].info.chat_template && found[1].projector.is_some());
        assert!(found[2].problem.as_deref().unwrap().contains("makes pictures"));
        std::fs::remove_file(d.join("o/enc/Encoder-Q4_0.gguf")).unwrap();
        assert!(look()[0].problem.as_deref().unwrap().contains("o/enc/Encoder-Q4_0.gguf is gone"));
    }

    #[test]
    fn projectors() {
        let t = tempfile::tempdir().unwrap();
        let clip = gguf(&[("general.architecture", V::Text("clip")), ("general.type", V::Text("mmproj"))], None);
        let d = t.path().join("one");
        put(&d.join("Eye-4B-Q4_K_M.gguf"), &chat_model(16));
        put(&d.join("Eye-4B-Q8_0.gguf"), &chat_model(24));
        put(&d.join("mmproj-F32.gguf"), &clip);
        put(&d.join("mmproj-F16.gguf"), &clip);
        put(&d.join("mmproj-BF16.gguf"), &clip);
        let m = t.path().join("mixed");
        put(&m.join("Aye-Q4_0.gguf"), &chat_model(32));
        put(&m.join("Bee-7B-Q4_0.gguf"), &chat_model(40));
        put(&m.join("mmproj-Bee-7B-f16.gguf"), &clip);
        put(&m.join("mmproj-model-f16.gguf"), &clip);
        let found = look(&[(Place::Folder, t.path().to_path_buf())]);
        assert_eq!(ids(&found), ["local/aye-q4_0", "local/bee-7b-q4_0", "local/eye-4b-q4_k_m", "local/eye-4b-q8_0"]);
        let name = |f: &Found| f.projector.as_ref().map(|p| p.file_name().unwrap().to_string_lossy().into_owned());
        assert_eq!(name(&found[0]), None);
        assert_eq!(name(&found[1]).as_deref(), Some("mmproj-Bee-7B-f16.gguf"));
        assert_eq!(name(&found[2]).as_deref(), Some("mmproj-F16.gguf"));
        assert_eq!(name(&found[3]).as_deref(), Some("mmproj-F16.gguf"));
    }

    #[test]
    fn the_llama_cpp_cache() {
        let t = tempfile::tempdir().unwrap();
        let clip = gguf(&[("general.architecture", V::Text("clip"))], None);
        put(&t.path().join("org_Eye-4B-GGUF_Eye-4B-Q4_K_M.gguf"), &chat_model(16));
        put(&t.path().join("org_Eye-4B-GGUF_mmproj-model-f16.gguf"), &clip);
        put(&t.path().join("org_Other-GGUF_Other-Q4_K_M.gguf"), &chat_model(24));
        let found = look(&[(Place::LlamaCache, t.path().to_path_buf())]);
        assert_eq!(ids(&found), ["local/eye-4b-q4_k_m", "local/other-q4_k_m"]);
        assert!(found[0].projector.is_some() && found[1].projector.is_none());
    }

    #[test]
    fn ollama() {
        let t = tempfile::tempdir().unwrap();
        let d = t.path();
        let (a, b, gone) = ("a".repeat(64), "b".repeat(64), "c".repeat(64));
        put(&d.join(format!("blobs/sha256-{a}")), &chat_model(16));
        put(&d.join(format!("blobs/sha256-{b}")), &chat_model(24));
        let manifest = |h: &str| format!(r#"{{"layers":[{{"mediaType":"application/vnd.ollama.image.license","digest":"sha256:x"}},{{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:{h}"}}]}}"#);
        put(&d.join("manifests/registry.ollama.ai/library/llama3.2/latest"), manifest(&a).as_bytes());
        put(&d.join("manifests/registry.ollama.ai/library/llama3.2/3b"), manifest(&a).as_bytes());
        put(&d.join("manifests/hf.co/org/Tiny-GGUF/Q4_K_M"), manifest(&b).as_bytes());
        put(&d.join("manifests/registry.ollama.ai/library/lost/latest"), manifest(&gone).as_bytes());
        put(&d.join("manifests/registry.ollama.ai/library/bad/latest"), manifest("../../etc/passwd").as_bytes());
        let found = look(&[(Place::Ollama, d.to_path_buf())]);
        assert_eq!(ids(&found), ["local/tiny:q4_k_m", "local/llama3.2:3b"]);
    }

    #[test]
    fn twins() {
        let t = tempfile::tempdir().unwrap();
        put(&t.path().join("a/X-Q4_0.gguf"), &chat_model(16));
        put(&t.path().join("b/X-Q4_0.gguf"), &chat_model(16));
        put(&t.path().join("c/X-Q4_0.gguf"), &chat_model(48));
        let found = look(&[(Place::Folder, t.path().to_path_buf())]);
        assert_eq!(ids(&found), ["local/x-q4_0", "local/x-q4_0-2"]);
        // The same folder again adds nothing.
        let twice = look(&[(Place::Folder, t.path().join("a")), (Place::Folder, t.path().to_path_buf())]);
        assert_eq!(twice.len(), 2);
    }

    #[test]
    fn usual_places() {
        let t = tempfile::tempdir().unwrap();
        let home = t.path().to_string_lossy().into_owned();
        std::fs::create_dir_all(t.path().join(".cache/huggingface/hub")).unwrap();
        std::fs::create_dir_all(t.path().join("own/manifests")).unwrap();
        std::fs::create_dir_all(t.path().join("own/blobs")).unwrap();
        let get = |name: &str| match name {
            "HOME" => Some(home.clone()),
            "LOCAL_MODELS_DIRS" => Some("~/own".to_string()),
            _ => None,
        };
        let config = super::super::config::read(&get).unwrap();
        let p = places(&config, &get);
        assert_eq!(p[0], (Place::Ollama, t.path().join("own")));
        assert!(p.contains(&(Place::Folder, t.path().join(".cache/huggingface/hub"))));
        assert!(!p.iter().any(|(_, p)| p.ends_with(".lmstudio/models")));
    }
}
