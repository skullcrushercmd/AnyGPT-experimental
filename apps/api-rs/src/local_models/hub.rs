//! Asks Hugging Face and Ollama's library which models there are and which files they
//! consist of. Their answers are only data: names of files are checked before use.

use std::path::PathBuf;
use std::time::Duration;

use reqwest::Url;
use serde_json::Value;

use super::store::Kind;

const HUGGING_FACE: &str = "https://huggingface.co";
const OLLAMA: &str = "https://registry.ollama.ai";
const ASK: Duration = Duration::from_secs(30);
/// Their longest answers are the lists of files, a few MB.
const LONGEST_ANSWER: usize = 32 << 20;

#[derive(Debug, Clone, PartialEq)]
pub struct RemoteFile {
    /// With its folders.
    pub name: String,
    pub bytes: u64,
    pub sha256: Option<String>,
}

/// A repository on Hugging Face.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Repo {
    pub id: String,
    pub revision: String,
    pub gated: bool,
    pub license: Option<String>,
    /// Hugging Face's word for what it does, like `text-to-image`.
    pub task: Option<String>,
    pub tags: Vec<String>,
    /// What it was made from.
    pub bases: Vec<String>,
    /// `general.architecture` of its GGUF files.
    pub architecture: Option<String>,
    pub files: Vec<RemoteFile>,
}

/// One result of a search.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    pub id: String,
    pub downloads: u64,
    pub gated: bool,
    pub task: Option<String>,
    pub tags: Vec<String>,
}

/// A model of Ollama's library.
#[derive(Debug, Clone, PartialEq)]
pub struct OllamaModel {
    pub model: RemoteFile,
    pub projector: Option<RemoteFile>,
}

pub struct Hub {
    http: reqwest::Client,
    pub(super) base: Url,
    pub(super) ollama: Url,
    token: Option<String>,
}

/// `owner/name` as Hugging Face allows it.
pub fn is_repo(id: &str) -> bool {
    let good = |s: &str| !s.is_empty() && s.len() <= 96 && !s.starts_with(['.', '-']) && !s.contains("..") && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
    id.split_once('/').is_some_and(|(owner, name)| good(owner) && good(name))
}

/// The user's own token: `HF_TOKEN`, or what `hf auth login` stored.
fn token(get: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    let clean = |t: String| Some(t.trim().to_string()).filter(|t| !t.is_empty() && t.len() < 512 && t.bytes().all(|b| b.is_ascii_graphic()));
    for name in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Some(t) = get(name).and_then(clean) {
            return Some(t);
        }
    }
    let file = get("HF_TOKEN_PATH").map(PathBuf::from).or_else(|| get("HF_HOME").map(|h| PathBuf::from(h).join("token")));
    let file = file.or_else(|| get("XDG_CACHE_HOME").map(PathBuf::from).or_else(|| get("HOME").map(|h| PathBuf::from(h).join(".cache"))).map(|c| c.join("huggingface/token")));
    std::fs::read_to_string(file?).ok().and_then(clean)
}

fn text(v: Option<&Value>) -> Option<String> {
    v.and_then(Value::as_str).map(str::to_string).filter(|s| !s.is_empty())
}

fn texts(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect(),
        _ => Vec::new(),
    }
}

fn is_gated(v: Option<&Value>) -> bool {
    !matches!(v, None | Some(Value::Null | Value::Bool(false)))
}

fn sha256(v: Option<&Value>) -> Option<String> {
    let hash = v?.as_str()?;
    let hash = hash.strip_prefix("sha256:").unwrap_or(hash);
    (hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit())).then(|| hash.to_ascii_lowercase())
}

fn read_repo(v: &Value) -> Repo {
    let card = v.get("cardData");
    let mut bases = texts(card.and_then(|c| c.get("base_model")));
    let tags = texts(v.get("tags"));
    for base in tags.iter().filter_map(|t| t.strip_prefix("base_model:")) {
        let base = base.rsplit(':').next().unwrap_or(base);
        if !bases.iter().any(|b| b == base) {
            bases.push(base.to_string());
        }
    }
    let license = texts(card.and_then(|c| c.get("license"))).into_iter().next().map(|l| match (l.as_str(), text(card.and_then(|c| c.get("license_name")))) {
        ("other", Some(name)) => name,
        _ => l,
    });
    Repo {
        id: text(v.get("id")).unwrap_or_default(),
        revision: text(v.get("sha")).unwrap_or_else(|| "main".into()),
        gated: is_gated(v.get("gated")),
        license: license.or_else(|| tags.iter().find_map(|t| t.strip_prefix("license:").map(str::to_string))),
        task: text(v.get("pipeline_tag")),
        bases,
        tags,
        architecture: text(v.get("gguf").and_then(|g| g.get("architecture"))),
        files: v
            .get("siblings")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|f| {
                let lfs = f.get("lfs");
                let bytes = lfs.and_then(|l| l.get("size")).or_else(|| f.get("size")).and_then(Value::as_u64)?;
                Some(RemoteFile { name: text(f.get("rfilename"))?, bytes, sha256: sha256(lfs.and_then(|l| l.get("sha256"))) })
            })
            .collect(),
    }
}

fn read_hits(v: &Value) -> Vec<Hit> {
    let read = |m: &Value| {
        let id = text(m.get("id"))?;
        Some(Hit { downloads: m.get("downloads").and_then(Value::as_u64).unwrap_or(0), gated: is_gated(m.get("gated")), task: text(m.get("pipeline_tag")), tags: texts(m.get("tags")), id })
    };
    v.as_array().into_iter().flatten().filter_map(read).collect()
}

/// Hugging Face's words for a kind of model.
pub fn task_of(kind: Kind) -> &'static str {
    match kind {
        Kind::Text => "text-generation",
        Kind::Image => "text-to-image",
        Kind::Video => "text-to-video",
        Kind::Speech => "text-to-speech",
        Kind::Transcription => "automatic-speech-recognition",
    }
}

pub fn kind_of(task: Option<&str>) -> Option<Kind> {
    Some(match task? {
        "text-generation" | "image-text-to-text" | "any-to-any" | "audio-text-to-text" | "video-text-to-text" | "feature-extraction" | "sentence-similarity" | "text-ranking" => Kind::Text,
        "text-to-image" | "image-to-image" | "image-text-to-image" => Kind::Image,
        "text-to-video" | "image-to-video" | "image-text-to-video" => Kind::Video,
        "text-to-speech" => Kind::Speech,
        "automatic-speech-recognition" => Kind::Transcription,
        _ => return None,
    })
}

impl Hub {
    pub fn new(get: &dyn Fn(&str) -> Option<String>) -> Result<Hub, String> {
        let address = |name: &str, usual: &str| {
            let given = get(name).map(|v| v.trim().trim_end_matches('/').to_string()).filter(|v| !v.is_empty());
            let url = given.as_deref().unwrap_or(usual);
            Url::parse(url).ok().filter(|u| matches!(u.scheme(), "https" | "http") && u.host().is_some()).ok_or_else(|| format!("{name} is not a web address"))
        };
        let (base, ollama) = (address("HF_ENDPOINT", HUGGING_FACE)?, address("LOCAL_MODELS_OLLAMA_REGISTRY", OLLAMA)?);
        let only_https = base.scheme() == "https" && ollama.scheme() == "https";
        // reqwest sends the token to nobody else when it follows a link to another host.
        let http = reqwest::Client::builder()
            .user_agent("anygpt-local-models")
            .https_only(only_https)
            .connect_timeout(Duration::from_secs(20))
            .read_timeout(Duration::from_secs(60))
            .redirect(reqwest::redirect::Policy::limited(8))
            .no_gzip()
            .no_brotli()
            .no_deflate()
            .build()
            .map_err(|e| e.to_string())?;
        Ok(Hub { http, base, ollama, token: token(get) })
    }

    pub fn http(&self) -> &reqwest::Client {
        &self.http
    }
    pub fn has_token(&self) -> bool {
        self.token.is_some()
    }

    fn address(base: &Url, parts: &[&str]) -> Url {
        let mut url = base.clone();
        if let Ok(mut path) = url.path_segments_mut() {
            path.pop_if_empty().extend(parts.iter().flat_map(|p| p.split('/')));
        }
        url
    }

    /// Where a file is, and whether to show the token there.
    pub fn file_url(&self, repo: &Repo, file: &str) -> Url {
        Self::address(&self.base, &[&repo.id, "resolve", &repo.revision, file])
    }
    pub fn blob_url(&self, name: &str, file: &RemoteFile) -> Url {
        let digest = format!("sha256:{}", file.sha256.as_deref().unwrap_or_default());
        Self::address(&self.ollama, &["v2", name, "blobs", &digest])
    }

    /// A request, with the token where it belongs.
    pub fn get(&self, url: Url) -> reqwest::RequestBuilder {
        let ours = url.origin() == self.base.origin();
        let request = self.http.get(url);
        match &self.token {
            Some(token) if ours => request.bearer_auth(token),
            _ => request,
        }
    }

    async fn ask(&self, url: Url) -> Result<(u16, String, Value), String> {
        let host = url.host_str().unwrap_or("the server").to_string();
        let failed = |e: reqwest::Error| format!("{host} didn't answer: {}", e.without_url());
        let mut answer = self.get(url).timeout(ASK).send().await.map_err(failed)?;
        let status = answer.status().as_u16();
        let code = answer.headers().get("x-error-code").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
        let mut body = Vec::new();
        while let Some(chunk) = answer.chunk().await.map_err(failed)? {
            if body.len() + chunk.len() > LONGEST_ANSWER {
                return Err(format!("The answer of {host} is too long."));
            }
            body.extend_from_slice(&chunk);
        }
        if status == 429 {
            return Err(format!("{host} asks to wait: too many requests. Try again in a few minutes{}.", if self.has_token() { "" } else { ", or set HF_TOKEN for a higher limit" }));
        }
        Ok((status, code, serde_json::from_slice(&body).unwrap_or(Value::Null)))
    }

    /// `None`: there is no such repository, or it is private.
    pub async fn repo(&self, id: &str, revision: Option<&str>) -> Result<Option<Repo>, String> {
        let mut url = match revision {
            Some(revision) => Self::address(&self.base, &["api/models", id, "revision", revision]),
            None => Self::address(&self.base, &["api/models", id]),
        };
        url.query_pairs_mut().append_pair("blobs", "true");
        let (status, code, body) = self.ask(url).await?;
        match status {
            200 => Ok(Some(read_repo(&body)).filter(|r| is_repo(&r.id))),
            401 | 403 | 404 => match code.as_str() {
                "RevisionNotFound" => Err(format!("{id} has no version called {}.", revision.unwrap_or("main"))),
                _ => Ok(None),
            },
            _ => Err(format!("Hugging Face answered {status} for {id}.")),
        }
    }

    async fn list(&self, query: &[(&str, &str)]) -> Result<Vec<Hit>, String> {
        let mut url = Self::address(&self.base, &["api/models"]);
        url.query_pairs_mut().extend_pairs(query).extend_pairs([("sort", "downloads"), ("direction", "-1")]);
        match self.ask(url).await? {
            (200, _, body) => Ok(read_hits(&body)),
            (status, ..) => Err(format!("Hugging Face answered {status} to the search.")),
        }
    }

    pub async fn search(&self, words: &str, kind: Option<Kind>, limit: usize) -> Result<Vec<Hit>, String> {
        let limit = limit.to_string();
        let mut query = vec![("search", words), ("filter", "gguf"), ("limit", limit.as_str())];
        if let Some(kind) = kind {
            query.push(("pipeline_tag", task_of(kind)));
        }
        self.list(&query).await
    }

    /// GGUF versions of a model, the most used first.
    pub async fn versions_of(&self, repo: &str) -> Result<Vec<Hit>, String> {
        let base = format!("base_model:quantized:{repo}");
        self.list(&[("filter", "gguf"), ("filter", base.as_str()), ("limit", "30")]).await
    }

    /// `name` with its folder, like `library/llama3.2`.
    pub async fn ollama_model(&self, name: &str, tag: &str) -> Result<Option<OllamaModel>, String> {
        let (status, _, body) = self.ask(Self::address(&self.ollama, &["v2", name, "manifests", tag])).await?;
        match status {
            200 => {}
            400 | 401 | 403 | 404 => return Ok(None),
            _ => return Err(format!("Ollama's library answered {status} for {name}:{tag}.")),
        }
        let layer = |kind: &str| {
            let layers = body.get("layers")?.as_array()?;
            let l = layers.iter().find(|l| l.get("mediaType").and_then(Value::as_str) == Some(kind))?;
            let hash = sha256(l.get("digest"))?;
            Some(RemoteFile { name: format!("{}.gguf", &hash[..12]), bytes: l.get("size")?.as_u64()?, sha256: Some(hash) })
        };
        match layer("application/vnd.ollama.image.model") {
            Some(model) => Ok(Some(OllamaModel { model, projector: layer("application/vnd.ollama.image.projector") })),
            None => Err(format!("{name}:{tag} has no model file that llama.cpp reads.")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn repositories() {
        assert!(is_repo("unsloth/Qwen3-8B-GGUF") && is_repo("a/b_c.d"));
        for bad in ["qwen3", "a/b/c", "../x", "a/..", "a/ b", "/b", "a/", "a/b?c", ".a/b"] {
            assert!(!is_repo(bad), "{bad}");
        }
        let r = read_repo(&json!({
            "id": "unsloth/X-GGUF", "sha": "abc", "gated": "auto", "pipeline_tag": "text-generation",
            "tags": ["gguf", "base_model:org/X", "base_model:quantized:org/X", "license:mit"],
            "cardData": { "license": "other", "license_name": "x-license", "base_model": ["org/Y"] },
            "gguf": { "architecture": "qwen3" },
            "siblings": [
                { "rfilename": "X-Q4_K_M.gguf", "size": 7, "lfs": { "sha256": "A".repeat(64), "size": 7 } },
                { "rfilename": "README.md", "size": 3 }, { "rfilename": "gone" }]
        }));
        assert_eq!((r.gated, r.license.as_deref(), r.architecture.as_deref()), (true, Some("x-license"), Some("qwen3")));
        assert_eq!(r.bases, ["org/Y", "org/X"]);
        assert_eq!(r.files.len(), 2);
        assert_eq!((r.files[0].bytes, r.files[0].sha256.clone(), r.files[1].sha256.clone()), (7, Some("a".repeat(64)), None));
        assert!(!is_gated(Some(&json!(false))) && !is_gated(None) && is_gated(Some(&json!("manual"))));
    }

    #[test]
    fn addresses() {
        let hub = Hub::new(&|_| None).unwrap();
        let repo = Repo { id: "a/b".into(), revision: "r1".into(), ..Repo::default() };
        assert_eq!(hub.file_url(&repo, "sub/x y?.gguf").as_str(), "https://huggingface.co/a/b/resolve/r1/sub/x%20y%3F.gguf");
        assert!(Hub::new(&|n| (n == "HF_ENDPOINT").then(|| "file:///etc".to_string())).is_err());
    }

    #[test]
    fn the_token_stays_home() {
        let get = |n: &str| (n == "HF_TOKEN").then(|| " hf_x\n".to_string());
        let hub = Hub::new(&get).unwrap();
        let sent = |url: &str| hub.get(Url::parse(url).unwrap()).build().unwrap().headers().contains_key("authorization");
        assert!(sent("https://huggingface.co/a/b") && !sent("https://registry.ollama.ai/v2/x") && !sent("https://huggingface.co.evil.example/a"));
        let t = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(t.path().join(".cache/huggingface")).unwrap();
        std::fs::write(t.path().join(".cache/huggingface/token"), "hf_file\n").unwrap();
        let home = t.path().to_string_lossy().into_owned();
        assert_eq!(token(&|n| (n == "HOME").then(|| home.clone())).as_deref(), Some("hf_file"));
        assert_eq!(token(&|_| None), None);
    }
}
