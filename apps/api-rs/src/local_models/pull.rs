//! Gets a model from Hugging Face or Ollama's library: works out what is meant, picks
//! the version that suits this machine and the files that go with it, and downloads them.
//!
//! Only files that hold nothing but numbers are taken (GGUF, safetensors, and whisper.cpp's
//! own format). Models that bring code of their own are never downloaded or run.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use futures_util::StreamExt;
use reqwest::Url;
use serde_json::{json, Value};

use super::catalog::{self, Family};
use super::download::{self, Progress};
use super::fit::gb;
use super::hub::{self, Hub, RemoteFile, Repo};
use super::store::{self, Kind, Part, Record};

const GIB: u64 = 1 << 30;
/// What a text model needs beside its file, for a short context and to work in.
const ROOM_TO_WORK: u64 = GIB + GIB / 2;
/// Files that are downloaded at the same time.
const AT_ONCE: usize = 3;
/// Makers of GGUF versions to prefer, after the makers of the model themselves.
const KNOWN_MAKERS: &[&str] = &["ggml-org", "unsloth", "bartowski", "lmstudio-community"];
/// Architectures of the GGUF files of picture and video models.
pub const PICTURE_ARCHITECTURES: &[&str] = &["flux", "sd1", "sd2", "sdxl", "sd3", "sdxs", "qwen_image", "wan", "ltxv", "lumina2", "krea2", "chroma", "hunyuan", "hyvid", "aura", "hidream", "cosmos", "z_image", "pig"];

/// What a pull may count on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Room {
    /// The memory of the largest GPU, or what the processor may use.
    pub card: u64,
    pub ram: u64,
    pub on_cpu: bool,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Wish {
    /// `owner/repo`, `owner/repo:Q4_K_M`, `owner/repo/file.gguf`, a link, a name of the
    /// catalog, or a name of Ollama's library.
    pub what: String,
    /// The name it gets here.
    pub name: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
enum Target {
    Family { family: &'static Family, version: Option<String> },
    Repo { id: String, revision: Option<String>, file: Option<String>, version: Option<String> },
    Ollama { name: String, tag: String },
}

/// One file to download.
#[derive(Debug, Clone, PartialEq)]
pub struct Get {
    pub url: Url,
    pub part: Part,
}

/// What a pull will do.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub record: Record,
    pub gets: Vec<Get>,
    /// Which version, in the words of the file's name.
    pub version: String,
    /// Things to tell before the download.
    pub notes: Vec<String>,
}

// ---------------------------------------------------------------------------
// What is meant
// ---------------------------------------------------------------------------

fn parse(what: &str) -> Result<Target, String> {
    let what = what.trim();
    if what.is_empty() || what.len() > 400 || what.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("Name one model, like unsloth/Qwen3-8B-GGUF, z-image-turbo or whisper-large-v3-turbo.".into());
    }
    let bare = what.strip_prefix("https://").or_else(|| what.strip_prefix("http://")).unwrap_or(what);
    let bare = bare.strip_prefix("www.").unwrap_or(bare);
    let is_link = bare.len() != what.len();
    let after = |prefixes: &[&str]| prefixes.iter().find_map(|p| bare.strip_prefix(p));
    if let Some(name) = after(&["ollama.com/", "registry.ollama.ai/", "ollama:"]) {
        return ollama(name.strip_prefix("library/").unwrap_or(name));
    }
    let hugging = after(&["huggingface.co/", "hf.co/", "hf:"]);
    if is_link && hugging.is_none() {
        return Err("Only links to huggingface.co and ollama.com work here.".into());
    }
    let rest = hugging.unwrap_or(bare);
    let rest = rest.split(['?', '#']).next().unwrap_or(rest).trim_end_matches('/');
    if !rest.contains('/') {
        if hugging.is_some() {
            return Err("That link leads to no model. It needs the owner and the name, like huggingface.co/unsloth/Qwen3-8B-GGUF.".into());
        }
        let (name, version) = rest.split_once(':').map_or((rest, None), |(n, v)| (n, Some(v)));
        return match catalog::family(name) {
            Some(family) => Ok(Target::Family { family, version: version.map(str::to_string) }),
            None => ollama(rest),
        };
    }
    let mut parts = rest.splitn(3, '/');
    let (owner, name, tail) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next());
    let (name, version) = name.split_once(':').map_or((name, None), |(n, v)| (n, Some(v.to_string())));
    let id = format!("{owner}/{name}");
    if !hub::is_repo(&id) {
        return Err(format!("{id} is no name of a repository."));
    }
    // `resolve/main/file.gguf` as in links, or only the file.
    let (mut revision, mut file) = (None, tail.map(str::to_string));
    if let Some((word, more)) = tail.and_then(|t| t.split_once('/')) {
        if matches!(word, "blob" | "resolve" | "tree" | "raw") {
            let (r, f) = more.split_once('/').map_or((more, None), |(r, f)| (r, Some(f)));
            // A folder isn't a file.
            (revision, file) = (Some(r.to_string()), f.filter(|_| word != "tree").map(str::to_string));
        }
    }
    let file = file.map(|f| percent_decoded(&f));
    if file.as_deref().is_some_and(|f| store::inside(Path::new(""), f).is_none()) {
        return Err("That is no name of a file.".into());
    }
    Ok(Target::Repo { id, revision, file, version })
}

fn percent_decoded(text: &str) -> String {
    let query = format!("x={}", text.replace('+', "%2B"));
    let decoded = form_urlencoded::parse(query.as_bytes()).next().map(|(_, v)| v.into_owned());
    decoded.unwrap_or_else(|| text.to_string())
}

fn ollama(name: &str) -> Result<Target, String> {
    let (name, tag) = name.split_once(':').unwrap_or((name, "latest"));
    let good = |s: &str| !s.is_empty() && s.len() < 100 && !s.starts_with('.') && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
    if !good(tag) || name.split('/').count() > 2 || !name.split('/').all(good) {
        return Err(format!("{name} is no name of a model."));
    }
    let name = if name.contains('/') { name.to_string() } else { format!("library/{name}") };
    Ok(Target::Ollama { name, tag: tag.to_string() })
}

// ---------------------------------------------------------------------------
// Versions
// ---------------------------------------------------------------------------

/// Where the name of a version starts in the name of a file, and its bits per number:
/// `Qwen3-8B-UD-Q4_K_XL` -> (9, 4).
fn version_at(stem: &str) -> Option<(usize, u32)> {
    let lower = stem.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut found = None;
    for i in 0..bytes.len() {
        if i > 0 && !matches!(bytes[i - 1], b'-' | b'_' | b'.') {
            continue;
        }
        let rest = &lower[i..];
        let digit = |prefix: &str| {
            let b = rest.strip_prefix(prefix)?.as_bytes();
            let ends = b.get(1).map_or(true, |c| matches!(c, b'_' | b'-' | b'.'));
            b.first().filter(|c| (b'1'..=b'8').contains(c) && ends).map(|c| u32::from(c - b'0'))
        };
        let word = |w: &str| rest.strip_prefix(w).is_some_and(|r| r.is_empty() || r.starts_with(['_', '-', '.']));
        let bits = digit("q").or_else(|| digit("iq")).or_else(|| digit("tq")).or_else(|| {
            if word("f16") || word("fp16") || word("bf16") {
                Some(16)
            } else if word("f32") || word("fp32") {
                Some(32)
            } else if word("fp8") || word("int8") {
                Some(8)
            } else {
                None
            }
        });
        if let Some(bits) = bits {
            let start = if i >= 3 && &lower[i - 3..i] == "ud-" { i - 3 } else { i };
            found = Some((start, bits));
            // `Q8_0-locdit-f16`: the first one counts.
            break;
        }
    }
    found
}

/// One version of a model: a file, or all parts of a split one.
#[derive(Debug, Clone, PartialEq)]
struct Version {
    /// What stands before the version in the name, without folders.
    base: String,
    /// `Q4_K_M`; empty when the name says nothing.
    label: String,
    bits: u32,
    bytes: u64,
    files: Vec<RemoteFile>,
}

fn stem(name: &str) -> &str {
    let name = name.rsplit('/').next().unwrap_or(name);
    name.rsplit_once('.').map_or(name, |(s, _)| s)
}

/// `x-00001-of-00003` -> (`x`, 1, 3).
fn split_part(stem: &str) -> Option<(&str, u32, u32)> {
    let (rest, of) = stem.rsplit_once("-of-")?;
    let (name, part) = rest.rsplit_once('-')?;
    let number = |s: &str| (s.len() == 5).then(|| s.parse::<u32>().ok()).flatten();
    Some((name, number(part)?, number(of)?))
}

fn versions(files: &[&RemoteFile]) -> Vec<Version> {
    let mut whole: BTreeMap<(String, String), Vec<(u32, u32, RemoteFile)>> = BTreeMap::new();
    for f in files {
        let folder = f.name.rsplit_once('/').map_or("", |(d, _)| d).to_string();
        let (name, part, of) = split_part(stem(&f.name)).unwrap_or((stem(&f.name), 1, 1));
        whole.entry((folder, name.to_string())).or_default().push((part, of, (*f).clone()));
    }
    let mut out = Vec::new();
    for ((_, name), mut parts) in whole {
        parts.sort_by_key(|p| p.0);
        let of = parts[0].1;
        if parts.len() != of as usize || parts.iter().enumerate().any(|(i, p)| p.0 != i as u32 + 1 || p.1 != of) {
            continue;
        }
        let (at, bits) = version_at(&name).unwrap_or((name.len(), 16));
        out.push(Version {
            base: name[..at].trim_end_matches(['-', '_', '.']).to_string(),
            label: name[at..].to_string(),
            bits,
            bytes: parts.iter().map(|p| p.2.bytes).sum(),
            files: parts.into_iter().map(|p| p.2).collect(),
        });
    }
    out
}

/// The version to take: the best that leaves room for a second model of its size, so
/// that both stay up; else one that fits at all; else a small one, which the GPU and
/// the processor then share.
fn choose<'a>(versions: &'a [Version], wanted: Option<&str>, room: Room, kind: Kind) -> Result<&'a Version, String> {
    let names = || {
        let mut list: Vec<String> = versions.iter().map(|v| format!("{} ({})", if v.label.is_empty() { &v.base } else { &v.label }, gb(v.bytes))).collect();
        list.dedup();
        list.join(", ")
    };
    if let Some(wanted) = wanted {
        let same = |v: &&Version| {
            let bare = v.label.strip_prefix("UD-").or_else(|| v.label.strip_prefix("ud-")).unwrap_or(&v.label);
            v.label.eq_ignore_ascii_case(wanted) || bare.eq_ignore_ascii_case(wanted)
        };
        let starts = |v: &&Version| v.label.to_ascii_lowercase().starts_with(&wanted.to_ascii_lowercase());
        return versions.iter().find(same).or_else(|| versions.iter().filter(starts).max_by_key(|v| v.bytes)).ok_or_else(|| format!("There is no version {wanted}. There are: {}.", names()));
    }
    let makes_pictures = matches!(kind, Kind::Image | Kind::Video);
    let good: Vec<&Version> = versions.iter().filter(|v| (4..=8).contains(&v.bits) && !v.label.to_ascii_lowercase().contains("q8_k_xl")).collect();
    let good = if good.is_empty() { versions.iter().filter(|v| v.bits <= 16).collect() } else { good };
    let good: Vec<&Version> = if good.is_empty() { versions.iter().collect() } else { good };
    let is = |v: &Version, label: &str| v.label.to_ascii_lowercase().trim_start_matches("ud-").starts_with(label);
    // The usual one: small, and still close to the original.
    let usual = good.iter().find(|v| is(v, "q4_k_m")).or_else(|| good.iter().find(|v| is(v, "q4_k"))).copied();
    let smallest = good.iter().min_by_key(|v| v.bytes).copied();
    if room.on_cpu {
        // Every byte is read for every word: small is fast.
        return usual.or(smallest).ok_or_else(|| "It has no version that runs here.".to_string());
    }
    // The other parts of a picture model wait in system memory when there is no room.
    let share = if makes_pictures { 0.55 } else { 0.45 };
    let most = (room.card as f64 * share) as u64;
    if let Some(v) = good.iter().filter(|v| v.bytes <= most).max_by_key(|v| v.bytes) {
        return Ok(v);
    }
    let fits = |bytes: u64| bytes + bytes / 20 + if makes_pictures { 2 * GIB } else { ROOM_TO_WORK } <= room.card;
    if let Some(v) = usual.filter(|v| fits(v.bytes)).or_else(|| smallest.filter(|v| fits(v.bytes))) {
        return Ok(v);
    }
    if let Some(v) = usual.or(smallest).filter(|v| v.bytes + ROOM_TO_WORK <= room.card + room.ram / 10 * 7) {
        return Ok(v);
    }
    // Rather a rough version than none.
    let rough = versions.iter().filter(|v| v.bytes + ROOM_TO_WORK <= room.card + room.ram / 10 * 7).max_by_key(|v| v.bytes);
    rough.ok_or_else(|| format!("No version of it fits on this machine ({} on the GPU, {} of system memory). There are: {}.", gb(room.card), gb(room.ram), names()))
}

fn is_helper(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    let file = n.rsplit('/').next().unwrap_or(&n);
    n.contains("imatrix.gguf") || n.contains("diff-harness") || ["mtp-", "dflash-", "dspark-", "imatrix"].iter().any(|p| file.starts_with(p))
}

fn is_projector(name: &str) -> bool {
    name.to_ascii_lowercase().contains("mmproj")
}

/// F16 is what every program reads; the others are the same in another precision.
fn best_projector<'a>(files: &[&'a RemoteFile]) -> Option<&'a RemoteFile> {
    let rank = |f: &RemoteFile| {
        let n = f.name.to_ascii_lowercase();
        if n.contains("bf16") { 1 } else if n.contains("f16") { 0 } else if n.contains("f32") { 3 } else { 2 }
    };
    files.iter().min_by_key(|f| (rank(f), f.name.len())).copied()
}

// ---------------------------------------------------------------------------
// Plans
// ---------------------------------------------------------------------------

fn takeable(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    [".gguf", ".safetensors"].iter().any(|e| n.ends_with(e)) || n.ends_with(".bin") && (n.starts_with("ggml-") || n == "tokenizer.bin")
}

fn get(hub: &Hub, repo: &Repo, file: &RemoteFile, role: &str) -> Result<Get, String> {
    let path = format!("{}/{}", repo.id, file.name);
    if !takeable(file.name.rsplit('/').next().unwrap_or("")) || store::inside(Path::new(""), &path).is_none() || file.name.split('/').any(|p| p.starts_with('.')) {
        return Err(format!("{} isn't a file that AnyGPT takes.", file.name));
    }
    let from = format!("huggingface.co/{}/{}", repo.id, file.name);
    Ok(Get { url: hub.file_url(repo, &file.name), part: Part { role: role.into(), file: path, bytes: file.bytes, sha256: file.sha256.clone(), from } })
}

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

/// A name as it stands in the model list.
fn clean(name: &str) -> String {
    super::discover::clean_id(name)
}

fn without_gguf(name: &str) -> &str {
    super::discover::without_gguf(name)
}

/// Works out pulls. Remembers the repositories it has seen.
pub struct Planner<'a> {
    hub: &'a Hub,
    room: Room,
    seen: tokio::sync::Mutex<HashMap<String, Repo>>,
}

impl<'a> Planner<'a> {
    pub fn new(hub: &'a Hub, room: Room) -> Planner<'a> {
        Planner { hub, room, seen: tokio::sync::Mutex::default() }
    }

    async fn repo(&self, id: &str, revision: Option<&str>) -> Result<Repo, String> {
        let key = format!("{id}@{}", revision.unwrap_or(""));
        let mut seen = self.seen.lock().await;
        if let Some(r) = seen.get(&key) {
            return Ok(r.clone());
        }
        let found = self.hub.repo(id, revision).await?;
        let r = found.ok_or_else(|| {
            let private = if self.hub.has_token() { "your token (HF_TOKEN) doesn't open it" } else { "it is private and needs your token (HF_TOKEN)" };
            format!("There is no {id} on Hugging Face, or {private}.")
        })?;
        seen.insert(key, r.clone());
        Ok(r)
    }

    /// `taken`: the names of models that were pulled before, with their sources.
    pub async fn plan(&self, wish: &Wish, taken: &[Record]) -> Result<Plan, String> {
        let mut plan = match parse(&wish.what)? {
            Target::Family { family, version } => {
                let repo = self.repo(&family.repo, None).await?;
                self.family(family, &repo, None, version.as_deref()).await?
            }
            Target::Ollama { name, tag } => self.ollama(&name, &tag).await?,
            Target::Repo { id, revision, file, version } => self.repository(&id, revision.as_deref(), file.as_deref(), version.as_deref()).await?,
        };
        let id = match &wish.name {
            Some(name) => clean(name),
            None => plan.record.id.clone(),
        };
        if id.is_empty() {
            return Err("That name can't be used. Letters, digits, dots and dashes work.".into());
        }
        // Another version of a model that is here already stands beside it.
        let own = |r: &&Record| r.id == id && r.parts[0].file != plan.record.parts[0].file;
        plan.record.id = match (taken.iter().find(own), &wish.name) {
            (Some(_), Some(_)) => return Err(format!("There is another model called {id} already. Remove it first, or take another name.")),
            (Some(_), None) => clean(&format!("{id}-{}", if plan.version.is_empty() { "2" } else { &plan.version })),
            (None, _) => id,
        };
        Ok(plan)
    }

    async fn repository(&self, id: &str, revision: Option<&str>, file: Option<&str>, version: Option<&str>) -> Result<Plan, String> {
        let repo = self.repo(id, revision).await?;
        let architecture = repo.architecture.as_deref().unwrap_or("");
        let task = hub::kind_of(repo.task.as_deref());
        let makes_pictures = PICTURE_ARCHITECTURES.contains(&architecture);
        let speaks = matches!(task, Some(Kind::Speech | Kind::Transcription));
        // A text model that was made for a picture model is a text model.
        let is_text = !architecture.is_empty() && !makes_pictures && !speaks && !matches!(task, Some(Kind::Image | Kind::Video));
        let family = if is_text {
            None
        } else {
            let among = |f: &Family| match f.kind {
                Kind::Image | Kind::Video => makes_pictures || !speaks,
                _ => !makes_pictures,
            };
            catalog::recognize(&repo.id, &repo.bases, &repo.tags, &among).filter(|_| task != Some(Kind::Text))
        };
        if let Some(family) = family {
            return self.variant(family, &repo, file, version).await;
        }
        if speaks {
            return self.speech(&repo, task.unwrap_or_default(), file, version);
        }
        if makes_pictures || matches!(task, Some(Kind::Image | Kind::Video)) {
            return Err(format!("AnyGPT doesn't know yet which other files {} needs. The picture and video models it knows: {}.", repo.id, known(&[Kind::Image, Kind::Video])));
        }
        self.text(&repo, file, version).await
    }

    /// A repository that holds a model of a family that is known.
    async fn variant(&self, family: &'static Family, repo: &Repo, file: Option<&str>, version: Option<&str>) -> Result<Plan, String> {
        let own = repo.id.eq_ignore_ascii_case(&family.repo);
        let makes_pictures = matches!(family.kind, Kind::Image | Kind::Video);
        let whole = |f: &&RemoteFile| {
            let size = f.bytes as f64 / GIB as f64;
            f.name.ends_with(".safetensors") && !f.name.contains('/') && family.single_gb.is_some_and(|(least, most)| (least..=most).contains(&size))
        };
        let gguf = repo.files.iter().any(|f| f.name.to_ascii_lowercase().ends_with(".gguf") && !is_helper(&f.name) && !is_projector(&f.name));
        // CrispASR reads GGUF files that were made for it.
        let fits = if makes_pictures { gguf || repo.files.iter().any(|f| whole(&f)) } else { gguf && for_crispasr(repo) };
        if own || file.is_some() || fits {
            let mut plan = self.family(family, repo, file, version).await?;
            if !own && file.is_none() {
                plan.record.id = clean(without_gguf(repo.id.rsplit('/').next().unwrap_or(&repo.id)));
            }
            return Ok(plan);
        }
        if !family.is_original(&repo.id) && makes_pictures {
            return Err(format!("{} has no single file that AnyGPT can run. A GGUF version of it, or a .safetensors file with everything in it, would work.", repo.id));
        }
        let better = self.repo(&family.repo, None).await?;
        let mut plan = self.family(family, &better, None, version).await?;
        plan.notes.insert(0, format!("{} comes in a form that doesn't run here, so this takes the converted files of {}.", repo.id, better.id));
        Ok(plan)
    }

    fn check(&self, repo: &Repo) -> Result<(), String> {
        if repo.gated && !self.hub.has_token() {
            return Err(gated(&repo.id));
        }
        Ok(())
    }

    async fn family(&self, family: &'static Family, repo: &Repo, file: Option<&str>, version: Option<&str>) -> Result<Plan, String> {
        self.check(repo)?;
        let own = repo.id.eq_ignore_ascii_case(&family.repo);
        let fits = |f: &&RemoteFile| {
            let name = f.name.as_str();
            let whole = || {
                let size = f.bytes as f64 / GIB as f64;
                name.ends_with(".safetensors") && !name.contains('/') && family.single_gb.is_some_and(|(least, most)| (least..=most).contains(&size))
            };
            match file {
                Some(wanted) => name == wanted,
                None if own && !family.file.is_empty() => family.file.iter().any(|p| catalog::matches(p, name)),
                None => name.to_ascii_lowercase().ends_with(".gguf") && !is_helper(name) && !is_projector(name) || whole(),
            }
        };
        let files: Vec<&RemoteFile> = repo.files.iter().filter(fits).collect();
        if files.is_empty() {
            return Err(match file {
                Some(file) => format!("{} has no file {file}.", repo.id),
                None => format!("{} has no file that AnyGPT can run.", repo.id),
            });
        }
        let all = versions(&files);
        let chosen = choose(&all, version, self.room, family.kind)?;
        let role = family.role.as_deref().unwrap_or(if matches!(family.kind, Kind::Image | Kind::Video) { "diffusion-model" } else { "model" });
        // A single file with everything in it needs nothing else but a better VAE.
        let mut gets = Vec::new();
        for f in &chosen.files {
            gets.push(get(self.hub, repo, f, role)?);
        }
        let mut notes = Vec::new();
        for with in &family.with {
            let home = match &with.repo {
                Some(id) => self.repo(id, None).await?,
                None => repo.clone(),
            };
            self.check(&home)?;
            let pattern = with.file.replace("{version}", &chosen.label);
            let mut found: Vec<&RemoteFile> = home.files.iter().filter(|f| catalog::matches(&pattern, &f.name)).collect();
            if with.role != "voice" {
                found.truncate(1);
            }
            if found.is_empty() {
                return Err(format!("{} needs {pattern} of {}, and that file isn't there any more.", family.name, home.id));
            }
            for f in found {
                gets.push(get(self.hub, &home, f, &with.role)?);
            }
        }
        for f in repo.files.iter().filter(|f| f.name == "tokenizer.bin" && family.kind == Kind::Transcription) {
            gets.push(get(self.hub, repo, f, "tokenizer")?);
        }
        if matches!(family.kind, Kind::Image | Kind::Video) && !self.room.on_cpu {
            let total: u64 = gets.iter().map(|g| g.part.bytes).sum();
            if total + 3 * GIB > self.room.card {
                notes.push(format!("All its parts together are {}, more than the GPU holds, so parts of it wait in system memory while others work.", gb(total)));
            }
        }
        Ok(Plan {
            record: Record {
                id: family.name.clone(),
                kind: family.kind,
                family: Some(family.name.clone()),
                source: format!("huggingface.co/{}", repo.id),
                license: repo.license.clone(),
                pulled: now_ms(),
                parts: gets.iter().map(|g| g.part.clone()).collect(),
            },
            gets,
            version: chosen.label.clone(),
            notes,
        })
    }

    /// Speech models that aren't in the catalog but were made for the same program.
    fn speech(&self, repo: &Repo, kind: Kind, file: Option<&str>, version: Option<&str>) -> Result<Plan, String> {
        if kind == Kind::Speech || !for_crispasr(repo) {
            return Err(format!("AnyGPT can't run {} yet. The speech models it knows: {}.", repo.id, known(&[Kind::Speech, Kind::Transcription])));
        }
        self.check(repo)?;
        self.plain(repo, Kind::Transcription, file, version)
    }

    async fn text(&self, repo: &Repo, file: Option<&str>, version: Option<&str>) -> Result<Plan, String> {
        let gguf = repo.files.iter().any(|f| f.name.to_ascii_lowercase().ends_with(".gguf") && !is_helper(&f.name) && !is_projector(&f.name));
        if gguf {
            self.check(repo)?;
            return self.plain(repo, Kind::Text, file, version);
        }
        // The original: someone has a GGUF version of it.
        let owner = repo.id.split('/').next().unwrap_or("");
        let hits = self.hub.versions_of(&repo.id).await?;
        let rank = |id: &str| {
            let maker = id.split('/').next().unwrap_or("");
            if maker.eq_ignore_ascii_case(owner) { 0 } else { 1 + KNOWN_MAKERS.iter().position(|m| m.eq_ignore_ascii_case(maker)).unwrap_or(KNOWN_MAKERS.len()) }
        };
        let mut makers: Vec<&hub::Hit> = hits.iter().filter(|h| !h.gated || self.hub.has_token()).collect();
        // Among makers that aren't known the most used one stays first.
        makers.sort_by_key(|h| rank(&h.id));
        for hit in makers.into_iter().take(4) {
            let other = self.repo(&hit.id, None).await?;
            if let Ok(mut plan) = self.plain(&other, Kind::Text, None, version) {
                plan.notes.insert(0, format!("{} comes in a form that llama.cpp doesn't read, so this takes the GGUF version of {}.", repo.id, other.id.split('/').next().unwrap_or("")));
                return Ok(plan);
            }
        }
        Err(format!("Nobody has published a GGUF version of {} that AnyGPT could find, and llama.cpp needs one.", repo.id))
    }

    /// One GGUF model with nothing else beside it but a part that reads pictures or sound.
    fn plain(&self, repo: &Repo, kind: Kind, file: Option<&str>, version: Option<&str>) -> Result<Plan, String> {
        let is_gguf = |f: &&RemoteFile| f.name.to_ascii_lowercase().ends_with(".gguf") && !is_helper(&f.name);
        let (projectors, models): (Vec<&RemoteFile>, Vec<&RemoteFile>) = repo.files.iter().filter(is_gguf).partition(|f| is_projector(&f.name));
        let mut all = versions(&models);
        if let Some(wanted) = file {
            all.retain(|v| v.files.iter().any(|f| f.name == wanted));
            if all.is_empty() {
                return Err(format!("{} has no model in a file {wanted}.", repo.id));
            }
        }
        // Several models in one repository: the one that has the repository's name.
        let name = catalog::plain(without_gguf(repo.id.rsplit('/').next().unwrap_or("")));
        let mut bases: Vec<String> = all.iter().map(|v| v.base.to_lowercase()).collect();
        bases.sort();
        bases.dedup();
        if bases.len() > 1 {
            let same: Vec<&String> = bases.iter().filter(|b| catalog::plain(b) == name).collect();
            match same.as_slice() {
                [one] => all.retain(|v| v.base.to_lowercase() == **one),
                _ => {
                    let files: Vec<&str> = all.iter().take(12).map(|v| v.files[0].name.as_str()).collect();
                    return Err(format!("{} holds several models. Name the file: {}/{}. There are: {}.", repo.id, repo.id, files[0], files.join(", ")));
                }
            }
        }
        if all.is_empty() {
            return Err(format!("{} has no complete GGUF file.", repo.id));
        }
        let chosen = choose(&all, version, self.room, kind)?;
        let mut gets = Vec::new();
        for f in &chosen.files {
            gets.push(get(self.hub, repo, f, "model")?);
        }
        if let (Kind::Text, Some(p)) = (kind, best_projector(&projectors)) {
            gets.push(get(self.hub, repo, p, "projector")?);
        }
        for f in repo.files.iter().filter(|f| f.name == "tokenizer.bin" && kind == Kind::Transcription) {
            gets.push(get(self.hub, repo, f, "tokenizer")?);
        }
        let base = if chosen.base.is_empty() || matches!(chosen.base.to_ascii_lowercase().as_str(), "model" | "ggml-model" | "ggml") { without_gguf(repo.id.rsplit('/').next().unwrap_or("")) } else { chosen.base.as_str() };
        let mut notes = Vec::new();
        if !self.room.on_cpu && chosen.bytes + ROOM_TO_WORK > self.room.card {
            notes.push("It is larger than the GPU, so the processor does a part of the work and it answers more slowly.".to_string());
        }
        Ok(Plan {
            record: Record {
                id: clean(base),
                kind,
                family: None,
                source: format!("huggingface.co/{}", repo.id),
                license: repo.license.clone(),
                pulled: now_ms(),
                parts: gets.iter().map(|g| g.part.clone()).collect(),
            },
            gets,
            version: chosen.label.clone(),
            notes,
        })
    }

    async fn ollama(&self, name: &str, tag: &str) -> Result<Plan, String> {
        let short = name.strip_prefix("library/").unwrap_or(name);
        let known = self.hub.ollama_model(name, tag).await?;
        let Some(model) = known else {
            let word = catalog::plain(short);
            let near: Vec<&str> = catalog::all().iter().map(|f| f.name.as_str()).filter(|n| word.len() > 2 && catalog::plain(n).contains(&word)).collect();
            if !near.is_empty() {
                return Err(format!("Which one? There are: {}.", near.join(", ")));
            }
            return Err(format!("There is no model {short}{} in AnyGPT's own list or in Ollama's library. Search for it to find it on Hugging Face.", if tag == "latest" { String::new() } else { format!(":{tag}") }));
        };
        let part = |file: &RemoteFile, role: &str| Get {
            url: self.hub.blob_url(name, file),
            part: Part { role: role.into(), file: format!("ollama/{name}/{}", file.name), bytes: file.bytes, sha256: file.sha256.clone(), from: format!("ollama.com/{name}:{tag}") },
        };
        let mut gets = vec![part(&model.model, "model")];
        gets.extend(model.projector.as_ref().map(|p| part(p, "projector")));
        let id = short.rsplit('/').next().unwrap_or(short);
        let mut notes = Vec::new();
        if !self.room.on_cpu && model.model.bytes + ROOM_TO_WORK > self.room.card {
            notes.push("It is larger than the GPU, so the processor does a part of the work and it answers more slowly.".to_string());
        }
        Ok(Plan {
            record: Record {
                id: clean(&if tag == "latest" { id.to_string() } else { format!("{id}:{tag}") }),
                kind: Kind::Text,
                family: None,
                source: format!("ollama.com/{name}:{tag}"),
                license: None,
                pulled: now_ms(),
                parts: gets.iter().map(|g| g.part.clone()).collect(),
            },
            gets,
            version: String::new(),
            notes,
        })
    }
}

/// Whether the GGUF files of a repository were made for the speech program.
fn for_crispasr(repo: &Repo) -> bool {
    repo.id.starts_with("cstr/") || repo.tags.iter().any(|t| t == "crispasr")
}

fn known(kinds: &[Kind]) -> String {
    catalog::all().iter().filter(|f| kinds.contains(&f.kind)).map(|f| f.name.as_str()).collect::<Vec<_>>().join(", ")
}

fn gated(repo: &str) -> String {
    format!("The owner of {repo} asks who downloads it. Open https://huggingface.co/{repo}, sign in and accept the terms there, make a token under Settings > Access Tokens, and put it into apps/api/.env as HF_TOKEN=... Then pull again.")
}

// ---------------------------------------------------------------------------
// Doing it
// ---------------------------------------------------------------------------

impl Plan {
    pub fn bytes(&self) -> u64 {
        self.gets.iter().map(|g| g.part.bytes).sum()
    }
    /// Bytes that aren't on the disk yet.
    pub fn missing(&self, folder: &Path) -> u64 {
        let left = |g: &Get| {
            let Some(path) = store::inside(folder, &g.part.file) else { return 0 };
            let size = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len());
            if size(&path) == g.part.bytes { 0 } else { g.part.bytes.saturating_sub(size(&download::unfinished(&path))) }
        };
        self.gets.iter().map(left).sum()
    }
    pub fn to_json(&self, folder: &Path) -> Value {
        json!({
            "id": self.record.id,
            "kind": self.record.kind,
            "source": self.record.source,
            "license": self.record.license,
            "version": self.version,
            "bytes": self.bytes(),
            "download_bytes": self.missing(folder),
            "files": self.gets.iter().map(|g| json!({ "role": g.part.role, "from": g.part.from, "bytes": g.part.bytes })).collect::<Vec<_>>(),
            "notes": self.notes,
        })
    }
}

/// Downloads what is missing and writes the record.
pub async fn run(hub: &Hub, plan: &Plan, folder: &Path, progress: &Arc<Progress>) -> Result<(), String> {
    progress.total.fetch_add(plan.bytes(), Ordering::Relaxed);
    let missing = plan.missing(folder);
    if let Some(free) = download::disk_free(folder).filter(|_| missing > 0) {
        if missing + download::SPARE > free {
            return Err(format!("There isn't enough room on the disk: it needs {} and {} are free in {}. LOCAL_MODELS_DOWNLOAD_DIR chooses another folder.", gb(missing), gb(free), folder.display()));
        }
    }
    // Two parts can be the same file.
    let mut gets: Vec<&Get> = Vec::new();
    for g in &plan.gets {
        if gets.iter().any(|h| h.part.file == g.part.file) {
            progress.done.fetch_add(g.part.bytes, Ordering::Relaxed);
        } else {
            gets.push(g);
        }
    }
    let mut each = Vec::with_capacity(gets.len());
    for g in gets {
        each.push(one(hub, g, folder, progress));
    }
    let mut results = futures_util::stream::iter(each).buffer_unordered(AT_ONCE);
    let mut failed = None;
    while let Some(result) = results.next().await {
        if let (Err(e), None) = (result, &failed) {
            // The others end too; what they have stays for the next try.
            progress.stop();
            failed = Some(e);
        }
    }
    if let Some(e) = failed {
        return Err(e);
    }
    store::save(folder, &plan.record).map_err(|e| format!("The record of {} was not written: {e}", plan.record.id))
}

async fn one(hub: &Hub, g: &Get, folder: &Path, progress: &Arc<Progress>) -> Result<(), String> {
    let name = g.part.file.rsplit('/').next().unwrap_or(&g.part.file);
    let path: PathBuf = store::inside(folder, &g.part.file).ok_or_else(|| format!("{name} is no name of a file."))?;
    let (there, bytes, hash) = (path.clone(), g.part.bytes, g.part.sha256.clone());
    let whole = tokio::task::spawn_blocking(move || download::is_whole(&there, bytes, hash.as_deref())).await.unwrap_or(false);
    if whole {
        progress.done.fetch_add(bytes, Ordering::Relaxed);
        return Ok(());
    }
    let result = download::fetch(|| hub.get(g.url.clone()), &path, bytes, g.part.sha256.as_deref(), progress).await;
    result.map_err(|e| match e.as_str() {
        "gated" => gated(g.part.from.trim_start_matches("huggingface.co/").splitn(3, '/').take(2).collect::<Vec<_>>().join("/").as_str()),
        "refused" => format!("{} may not be downloaded with your token.", g.part.from),
        _ => format!("{name} was not downloaded: {e}."),
    })
}

// ---------------------------------------------------------------------------
// Searching
// ---------------------------------------------------------------------------

/// Looks for models by words. Each result says whether it can run here.
pub async fn search(hub: &Hub, words: &str, kind: Option<Kind>) -> Result<Vec<Value>, String> {
    let words = words.trim();
    if words.len() > 200 || words.chars().any(char::is_control) {
        return Err("That is too long to search for.".into());
    }
    let mut out = Vec::new();
    let wanted: Vec<String> = words.split_whitespace().map(catalog::plain).filter(|w| !w.is_empty()).collect();
    for f in catalog::all().iter().filter(|f| kind.map_or(true, |k| k == f.kind)) {
        let own = catalog::plain(&format!("{} {} {}", f.name, f.kind.word(), f.from.join(" ")));
        if wanted.iter().all(|w| own.contains(w.as_str())) && (!wanted.is_empty() || kind.is_some()) {
            out.push(json!({ "id": f.name, "kind": f.kind, "about": f.about, "runs": true, "known": true }));
        }
    }
    if words.is_empty() {
        return Ok(out);
    }
    for hit in hub.search(words, kind, 20).await? {
        let of = |k: Kind| matches!(k, Kind::Image | Kind::Video);
        let task = hub::kind_of(hit.task.as_deref());
        let bases: Vec<String> = hit.tags.iter().filter_map(|t| t.strip_prefix("base_model:")).map(|b| b.rsplit(':').next().unwrap_or(b).to_string()).collect();
        let family = catalog::recognize(&hit.id, &bases, &hit.tags, &|f| task.map_or(true, |t| t == f.kind || of(t) && of(f.kind))).filter(|_| task != Some(Kind::Text));
        let speaks = matches!(task, Some(Kind::Speech | Kind::Transcription));
        let own = hit.id.starts_with("cstr/") || hit.tags.iter().any(|t| t == "crispasr");
        let runs = match (family, task) {
            (Some(_), _) => true,
            (None, Some(Kind::Image | Kind::Video | Kind::Speech)) => false,
            (None, _) => !speaks || own,
        };
        let kind = family.map(|f| f.kind).or(task).unwrap_or_default();
        out.push(json!({ "id": hit.id, "kind": kind, "downloads": hit.downloads, "gated": hit.gated, "runs": runs, "known": false }));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::{Request, State};
    use axum::http::StatusCode;
    use axum::response::{IntoResponse, Response};
    use sha2::{Digest, Sha256};

    const CARD: Room = Room { card: 23 * GIB + GIB / 2, ram: 48 * GIB, on_cpu: false };

    fn file(name: &str, gib: f64) -> RemoteFile {
        RemoteFile { name: name.into(), bytes: (gib * GIB as f64) as u64, sha256: Some("a".repeat(64)) }
    }
    fn repo(id: &str, task: &str, architecture: &str, files: &[(&str, f64)]) -> Repo {
        let some = |s: &str| (!s.is_empty()).then(|| s.to_string());
        Repo { id: id.into(), revision: "r".into(), task: some(task), architecture: some(architecture), files: files.iter().map(|(n, s)| file(n, *s)).collect(), ..Repo::default() }
    }
    fn hub() -> Hub {
        Hub::new(&|_| None).unwrap()
    }
    async fn plan_in(room: Room, what: &str, repos: &[Repo], taken: &[Record]) -> Result<Plan, String> {
        let hub = hub();
        let planner = Planner::new(&hub, room);
        for r in repos {
            planner.seen.lock().await.insert(format!("{}@", r.id), r.clone());
        }
        planner.plan(&Wish { what: what.into(), name: None }, taken).await
    }
    fn files(plan: &Plan) -> Vec<(&str, &str)> {
        plan.gets.iter().map(|g| (g.part.role.as_str(), g.part.file.as_str())).collect()
    }

    #[test]
    fn what_is_meant() {
        let of = |id: &str, revision: Option<&str>, file: Option<&str>, version: Option<&str>| Target::Repo { id: id.into(), revision: revision.map(Into::into), file: file.map(Into::into), version: version.map(Into::into) };
        assert_eq!(parse("unsloth/Qwen3-8B-GGUF"), Ok(of("unsloth/Qwen3-8B-GGUF", None, None, None)));
        assert_eq!(parse("hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M"), Ok(of("unsloth/Qwen3-8B-GGUF", None, None, Some("Q4_K_M"))));
        assert_eq!(parse(" https://huggingface.co/a/b/ "), Ok(of("a/b", None, None, None)));
        assert_eq!(parse("https://huggingface.co/a/b/blob/main/sub/x%20y.gguf?download=true"), Ok(of("a/b", Some("main"), Some("sub/x y.gguf"), None)));
        assert_eq!(parse("https://huggingface.co/a/b/tree/main"), Ok(of("a/b", Some("main"), None, None)));
        assert_eq!(parse("https://huggingface.co/a/b/tree/main/sub"), Ok(of("a/b", Some("main"), None, None)));
        assert_eq!(parse("a/b/sub/x.gguf"), Ok(of("a/b", None, Some("sub/x.gguf"), None)));
        assert!(matches!(parse("Z-Image-Turbo:Q4_0"), Ok(Target::Family { family, version: Some(v) }) if family.name == "z-image-turbo" && v == "Q4_0"));
        assert_eq!(parse("llama3.2:3b"), Ok(Target::Ollama { name: "library/llama3.2".into(), tag: "3b".into() }));
        assert_eq!(parse("https://ollama.com/library/qwen3"), Ok(Target::Ollama { name: "library/qwen3".into(), tag: "latest".into() }));
        for bad in ["", "a b/c", "https://example.com/a/b", "../../x", "a/../b", "a/b/../../c", "https://huggingface.co/models", "x:..", "ollama:a/b/c", "http://127.0.0.1/a/b"] {
            assert!(parse(bad).is_err(), "{bad:?} {:?}", parse(bad));
        }
    }

    #[test]
    fn names_of_versions() {
        fn at(s: &str) -> Option<(&str, &str, u32)> {
            version_at(s).map(|(i, bits)| (&s[..i], &s[i..], bits))
        }
        assert_eq!(at("Qwen3-8B-UD-Q4_K_XL"), Some(("Qwen3-8B-", "UD-Q4_K_XL", 4)));
        assert_eq!(at("qwen2.5-vl-7b.Q8_0"), Some(("qwen2.5-vl-7b.", "Q8_0", 8)));
        assert_eq!(at("wan2.1_t2v_1.3B_fp16"), Some(("wan2.1_t2v_1.3B_", "fp16", 16)));
        assert_eq!(at("x-IQ3_XS"), Some(("x-", "IQ3_XS", 3)));
        assert_eq!(at("voxcpm2-q8_0-locdit-f16"), Some(("voxcpm2-", "q8_0-locdit-f16", 8)));
        assert_eq!(at("ggml-large-v3-turbo"), None);
        assert_eq!(at("Qwen3.5-9B"), None);
    }

    fn text_repo(sizes: &[(&str, f64)]) -> Repo {
        let names: Vec<(String, f64)> = sizes.iter().map(|(q, s)| (format!("Big-{q}.gguf"), *s)).collect();
        repo("o/Big-GGUF", "text-generation", "qwen3", &names.iter().map(|(n, s)| (n.as_str(), *s)).collect::<Vec<_>>())
    }

    #[tokio::test]
    async fn the_version_suits_the_machine() {
        let pick = |room: Room, sizes: Vec<(&'static str, f64)>| async move { plan_in(room, "o/Big-GGUF", &[text_repo(&sizes)], &[]).await.map(|p| p.version) };
        // An 8B on a 4090: nearly the original, and there is room for a second one.
        let small = vec![("Q2_K", 3.0), ("Q4_K_M", 4.7), ("Q5_K_M", 5.4), ("Q8_0", 8.1), ("UD-Q8_K_XL", 10.0), ("BF16", 15.3)];
        assert_eq!(pick(CARD, small.clone()).await.as_deref(), Ok("Q8_0"));
        assert_eq!(pick(Room { card: 8 * GIB, ..CARD }, small.clone()).await.as_deref(), Ok("Q4_K_M"));
        assert_eq!(pick(Room { card: 14 * GIB, on_cpu: true, ..CARD }, small).await.as_deref(), Ok("Q4_K_M"));
        // A 30B only fits as a small version, a 70B only with help of the processor.
        let large = |f: f64| vec![("Q2_K", 0.6 * f), ("Q4_K_M", f), ("Q6_K", 1.4 * f), ("Q8_0", 1.8 * f)];
        assert_eq!(pick(CARD, large(18.0)).await.as_deref(), Ok("Q4_K_M"));
        assert_eq!(pick(CARD, large(42.0)).await.as_deref(), Ok("Q4_K_M"));
        assert_eq!(pick(CARD, large(60.0)).await.as_deref(), Ok("Q2_K"));
        let none = pick(CARD, large(200.0)).await.unwrap_err();
        assert!(none.contains("No version of it fits") && none.contains("Q4_K_M (200.0 GB)"), "{none}");
    }

    #[tokio::test]
    async fn a_text_model_with_its_parts() {
        let r = repo(
            "unsloth/Eye-8B-GGUF",
            "image-text-to-text",
            "qwen3vl",
            &[("Eye-8B-Q4_K_M.gguf", 4.7), ("BF16/Eye-8B-BF16-00001-of-00002.gguf", 8.0), ("BF16/Eye-8B-BF16-00002-of-00002.gguf", 7.0), ("mmproj-F16.gguf", 1.1), ("mmproj-BF16.gguf", 1.1), ("imatrix.gguf", 0.1), ("config.json", 0.0)],
        );
        let p = plan_in(CARD, "unsloth/Eye-8B-GGUF", &[r.clone()], &[]).await.unwrap();
        assert_eq!(files(&p), [("model", "unsloth/Eye-8B-GGUF/Eye-8B-Q4_K_M.gguf"), ("projector", "unsloth/Eye-8B-GGUF/mmproj-F16.gguf")]);
        assert_eq!((p.record.id.as_str(), p.record.kind, p.record.family.as_deref()), ("eye-8b", Kind::Text, None));
        assert_eq!(p.gets[0].url.as_str(), "https://huggingface.co/unsloth/Eye-8B-GGUF/resolve/r/Eye-8B-Q4_K_M.gguf");
        let split = plan_in(CARD, "unsloth/Eye-8B-GGUF:bf16", &[r.clone()], std::slice::from_ref(&p.record)).await.unwrap();
        assert_eq!(split.gets.len(), 3);
        // It stands beside the one that is there; the same one again keeps its name.
        assert_eq!(split.record.id, "eye-8b-bf16");
        assert_eq!(plan_in(CARD, "unsloth/Eye-8B-GGUF", &[r.clone()], std::slice::from_ref(&p.record)).await.unwrap().record.id, "eye-8b");
        let wrong = plan_in(CARD, "unsloth/Eye-8B-GGUF:Q7", &[r], &[]).await.unwrap_err();
        assert!(wrong.contains("There are: Q4_K_M (4.7 GB), BF16"), "{wrong}");
        let two = repo("a/both", "", "llama", &[("One-Q4_0.gguf", 1.0), ("Two-Q4_0.gguf", 1.0)]);
        assert!(plan_in(CARD, "a/both", &[two.clone()], &[]).await.unwrap_err().contains("Name the file: a/both/One-Q4_0.gguf"));
        assert_eq!(files(&plan_in(CARD, "a/both/Two-Q4_0.gguf", &[two], &[]).await.unwrap()), [("model", "a/both/Two-Q4_0.gguf")]);
    }

    fn z_image() -> Vec<Repo> {
        vec![
            repo("leejet/Z-Image-Turbo-GGUF", "text-to-image", "", &[("z_image_turbo-Q4_0.gguf", 3.4), ("z_image_turbo-Q8_0.gguf", 6.1)]),
            repo("me/My-Z-Image-Turbo-GGUF", "text-to-image", "lumina2", &[("mine-Q8_0.gguf", 6.7)]),
            repo("Tongyi-MAI/Z-Image-Turbo", "text-to-image", "", &[("transformer/x-00001-of-00003.safetensors", 9.0)]),
            repo("unsloth/Qwen3-4B-Instruct-2507-GGUF", "", "qwen3", &[("Qwen3-4B-Instruct-2507-Q4_K_M.gguf", 2.3)]),
            repo("Comfy-Org/Z-Image-Turbo", "", "", &[("split_files/vae/ae.safetensors", 0.3)]),
        ]
    }

    #[tokio::test]
    async fn a_picture_model_gets_all_its_parts() {
        let p = plan_in(CARD, "z-image-turbo", &z_image(), &[]).await.unwrap();
        assert_eq!(
            files(&p),
            [
                ("diffusion-model", "leejet/Z-Image-Turbo-GGUF/z_image_turbo-Q8_0.gguf"),
                ("llm", "unsloth/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
                ("vae", "Comfy-Org/Z-Image-Turbo/split_files/vae/ae.safetensors")
            ]
        );
        assert_eq!((p.record.id.as_str(), p.record.kind, p.notes.len()), ("z-image-turbo", Kind::Image, 0));
        let mine = plan_in(CARD, "me/My-Z-Image-Turbo-GGUF", &z_image(), &[]).await.unwrap();
        assert_eq!((mine.record.id.as_str(), mine.record.family.as_deref(), mine.gets.len()), ("my-z-image-turbo", Some("z-image-turbo"), 3));
        let original = plan_in(CARD, "Tongyi-MAI/Z-Image-Turbo", &z_image(), &[]).await.unwrap();
        assert_eq!((original.gets[0].part.file.as_str(), original.notes.len()), (p.gets[0].part.file.as_str(), 1));
        let unknown = repo("x/Nova-GGUF", "text-to-image", "flux", &[("Nova-Q8_0.gguf", 5.0)]);
        assert!(plan_in(CARD, "x/Nova-GGUF", &[unknown], &[]).await.unwrap_err().contains("z-image-turbo"));
    }

    #[tokio::test]
    async fn single_files_and_pairs() {
        let vae = repo("madebyollin/sdxl-vae-fp16-fix", "", "", &[("sdxl_vae.safetensors", 0.3)]);
        let mut xl = repo("r/Jugger-XL", "text-to-image", "", &[("Jugger.safetensors", 6.6), ("unet/x.safetensors", 4.8)]);
        xl.bases = vec!["stabilityai/stable-diffusion-xl-base-1.0".into()];
        let p = plan_in(CARD, "r/Jugger-XL", &[vae, xl], &[]).await.unwrap();
        assert_eq!(files(&p), [("model", "r/Jugger-XL/Jugger.safetensors"), ("vae", "madebyollin/sdxl-vae-fp16-fix/sdxl_vae.safetensors")]);
        assert_eq!(p.record.id, "jugger-xl");
        let wan = [
            repo("QuantStack/Wan2.2-T2V-A14B-GGUF", "text-to-video", "wan", &[("HighNoise/W-HighNoise-Q4_0.gguf", 8.0), ("HighNoise/W-HighNoise-Q6_K.gguf", 11.2), ("LowNoise/W-LowNoise-Q4_0.gguf", 8.0), ("LowNoise/W-LowNoise-Q6_K.gguf", 11.2)]),
            repo("city96/umt5-xxl-encoder-gguf", "", "t5encoder", &[("umt5-xxl-encoder-Q5_K_M.gguf", 3.9)]),
            repo("Comfy-Org/Wan-2.1", "", "", &[("split_files/vae/wan_2.1_vae.safetensors", 0.2)]),
        ];
        let p = plan_in(CARD, "wan2.2-t2v-14b", &wan, &[]).await.unwrap();
        assert_eq!(files(&p)[..2], [("diffusion-model", "QuantStack/Wan2.2-T2V-A14B-GGUF/LowNoise/W-LowNoise-Q6_K.gguf"), ("high-noise-diffusion-model", "QuantStack/Wan2.2-T2V-A14B-GGUF/HighNoise/W-HighNoise-Q6_K.gguf")]);
        assert_eq!((p.record.kind, p.notes.len()), (Kind::Video, 1));
    }

    #[tokio::test]
    async fn speech_models() {
        let whisper = repo("ggerganov/whisper.cpp", "automatic-speech-recognition", "", &[("ggml-large-v3-turbo.bin", 1.5), ("ggml-large-v3-turbo-q8_0.bin", 0.8), ("ggml-large-v3-q5_0.bin", 1.0), ("ggml-base.bin", 0.1)]);
        let other = repo("handy/whisper-large-v3-turbo-gguf", "automatic-speech-recognition", "whisper", &[("whisper-large-v3-turbo-Q8_0.gguf", 0.8)]);
        for what in ["whisper-large-v3-turbo", "openai/whisper-large-v3-turbo", "handy/whisper-large-v3-turbo-gguf"] {
            let original = repo("openai/whisper-large-v3-turbo", "automatic-speech-recognition", "", &[("model.safetensors", 1.5)]);
            let p = plan_in(CARD, what, &[whisper.clone(), other.clone(), original], &[]).await.unwrap();
            assert_eq!((files(&p), p.record.kind), (vec![("model", "ggerganov/whisper.cpp/ggml-large-v3-turbo-q8_0.bin")], Kind::Transcription), "{what}");
        }
        let kokoro = [
            repo("cstr/kokoro-82m-GGUF", "text-to-speech", "kokoro", &[("kokoro-82m-f16.gguf", 0.2), ("kokoro-82m-q8_0.gguf", 0.1)]),
            repo("cstr/kokoro-voices-GGUF", "text-to-speech", "kokoro-voice", &[("kokoro-voice-af_heart.gguf", 0.01), ("kokoro-voice-xx.gguf", 0.01), ("kokoro-voice-ef_dora.gguf", 0.01)]),
        ];
        let p = plan_in(CARD, "kokoro", &kokoro, &[]).await.unwrap();
        let voice = |v: &str| format!("cstr/kokoro-voices-GGUF/kokoro-voice-{v}.gguf");
        assert_eq!(files(&p), [("model", "cstr/kokoro-82m-GGUF/kokoro-82m-q8_0.gguf"), ("voice", &voice("af_heart")), ("voice", &voice("ef_dora"))]);
        // A model that can't tell a language by itself gets one that can.
        let canary = [repo("cstr/canary-1b-v2-GGUF", "automatic-speech-recognition", "canary", &[("canary-1b-v2-q8_0.gguf", 1.0)]), repo("ggerganov/whisper.cpp", "automatic-speech-recognition", "", &[("ggml-tiny-q5_1.bin", 0.03)])];
        let p = plan_in(CARD, "canary", &canary, &[]).await.unwrap();
        assert_eq!(files(&p), [("model", "cstr/canary-1b-v2-GGUF/canary-1b-v2-q8_0.gguf"), ("language", "ggerganov/whisper.cpp/ggml-tiny-q5_1.bin")]);
        let tiny = repo("cstr/moonshine-tiny-GGUF", "automatic-speech-recognition", "moonshine", &[("moonshine-tiny-q8_0.gguf", 0.03), ("tokenizer.bin", 0.001)]);
        assert_eq!(plan_in(CARD, "cstr/moonshine-tiny-GGUF", &[tiny], &[]).await.unwrap().gets.len(), 2);
        let strange = repo("x/NewTTS-GGUF", "text-to-speech", "newtts", &[("NewTTS-Q8_0.gguf", 1.0)]);
        assert!(plan_in(CARD, "x/NewTTS-GGUF", &[strange], &[]).await.unwrap_err().contains("supertonic"));
    }

    #[tokio::test]
    async fn owners_who_ask_first() {
        let mut r = repo("o/Big-GGUF", "text-generation", "llama", &[("Big-Q4_K_M.gguf", 4.0)]);
        r.gated = true;
        let e = plan_in(CARD, "o/Big-GGUF", &[r], &[]).await.unwrap_err();
        assert!(e.contains("https://huggingface.co/o/Big-GGUF") && e.contains("HF_TOKEN"), "{e}");
        // Files that can run code are never taken.
        let h = hub();
        let r = repo("a/b", "", "", &[]);
        for bad in ["model.pt", "x.bin", "pytorch_model.bin", "run.py", "../../x.gguf", ".hidden/x.gguf", "x.gguf.exe"] {
            assert!(get(&h, &r, &file(bad, 1.0), "model").is_err(), "{bad}");
        }
        assert!(get(&h, &r, &file("sub/ggml-base.bin", 1.0), "model").is_ok());
    }

    /// Stands in for Hugging Face and Ollama's library.
    async fn stand_in(State(data): State<Arc<Vec<u8>>>, request: Request) -> Response {
        let hash = hex::encode(Sha256::digest(&*data));
        let sibling = |name: &str| json!({ "rfilename": name, "size": data.len(), "lfs": { "size": data.len(), "sha256": hash } });
        match request.uri().path() {
            "/api/models/org/Original" => axum::Json(json!({ "id": "org/Original", "sha": "s", "pipeline_tag": "text-generation", "siblings": [{ "rfilename": "model.safetensors", "size": 5 }] })).into_response(),
            "/api/models" => {
                assert!(request.uri().query().unwrap().contains("filter=base_model%3Aquantized%3Aorg%2FOriginal"));
                axum::Json(json!([{ "id": "somebody/O-GGUF", "downloads": 9 }, { "id": "unsloth/Original-GGUF", "downloads": 5 }])).into_response()
            }
            "/api/models/unsloth/Original-GGUF" => axum::Json(json!({ "id": "unsloth/Original-GGUF", "sha": "s", "gguf": { "architecture": "qwen3" }, "siblings": [sibling("Original-Q4_K_M.gguf")] })).into_response(),
            "/unsloth/Original-GGUF/resolve/s/Original-Q4_K_M.gguf" => (*data).clone().into_response(),
            "/v2/library/tiny/manifests/latest" => axum::Json(json!({ "layers": [{ "mediaType": "application/vnd.ollama.image.model", "digest": format!("sha256:{hash}"), "size": data.len() }] })).into_response(),
            p if p == format!("/v2/library/tiny/blobs/sha256:{hash}") => (*data).clone().into_response(),
            _ => StatusCode::NOT_FOUND.into_response(),
        }
    }

    #[tokio::test]
    async fn from_the_name_to_the_file() {
        let data = Arc::new(vec![7u8; 100_000]);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        let app = axum::Router::new().fallback(stand_in).with_state(data.clone());
        tokio::spawn(async move { axum::serve(listener, app).await });
        let hub = Hub::new(&|n| matches!(n, "HF_ENDPOINT" | "LOCAL_MODELS_OLLAMA_REGISTRY").then(|| address.clone())).unwrap();
        let t = tempfile::tempdir().unwrap();
        let planner = Planner::new(&hub, CARD);
        let wish = |what: &str| Wish { what: what.into(), name: None };

        let plan = planner.plan(&wish("org/Original"), &[]).await.unwrap();
        assert_eq!((plan.record.id.as_str(), plan.notes.len(), plan.missing(t.path())), ("original", 1, 100_000));
        let progress = Arc::new(Progress::default());
        run(&hub, &plan, t.path(), &progress).await.unwrap();
        assert_eq!(std::fs::read(t.path().join("unsloth/Original-GGUF/Original-Q4_K_M.gguf")).unwrap(), *data);
        assert_eq!((progress.total.load(Ordering::SeqCst), progress.done.load(Ordering::SeqCst), plan.missing(t.path())), (100_000, 100_000, 0));

        let plan = planner.plan(&wish("tiny"), &store::records(t.path())).await.unwrap();
        run(&hub, &plan, t.path(), &progress).await.unwrap();
        assert_eq!(store::records(t.path()).iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["original", "tiny"]);
        // Again: everything is there.
        run(&hub, &plan, t.path(), &progress).await.unwrap();

        assert!(planner.plan(&wish("nobody/nothing"), &[]).await.unwrap_err().contains("There is no nobody/nothing"));
        assert!(planner.plan(&wish("whisper"), &[]).await.unwrap_err().contains("whisper-large-v3-turbo"));
        assert!(planner.plan(&wish("nothing"), &[]).await.unwrap_err().contains("Search for it"));
    }
}
