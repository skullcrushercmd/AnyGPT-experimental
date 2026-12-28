//! What AnyGPT knows about models that aren't plain text models: which files belong
//! together, where they are, and the settings they were made for. The list itself is
//! `catalog.json`.

use once_cell::sync::Lazy;
use serde::Deserialize;

use super::store::Kind;

/// Settings of a picture or video model.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Defaults {
    pub width: u32,
    pub height: u32,
    pub steps: Option<u32>,
    pub cfg: Option<f64>,
    pub guidance: Option<f64>,
    pub shift: Option<f64>,
    pub method: Option<String>,
    pub sigmas: Vec<f64>,
    /// Of a video.
    pub frames: u32,
    pub fps: u32,
}

/// How a model uses a picture it is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Edits {
    /// It starts from the picture and changes it more or less.
    Start,
    /// It looks at the picture and follows the instruction.
    Reference,
}

/// A file that a model needs beside its own.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct With {
    pub role: String,
    /// The repository; none = the model's own.
    #[serde(default)]
    pub repo: Option<String>,
    /// The file, or a pattern with `*`. `{version}` is the version of the model's file.
    pub file: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Family {
    pub name: String,
    pub kind: Kind,
    pub about: String,
    /// How its name looks in the names of repositories, without signs (`flux1dev`).
    #[serde(default)]
    pub words: Vec<String>,
    /// The original repositories.
    #[serde(default)]
    pub from: Vec<String>,
    /// Tags of repositories with variants of it.
    #[serde(default)]
    pub tags: Vec<String>,
    /// How large a file is that holds a whole variant.
    #[serde(default)]
    pub single_gb: Option<(f64, f64)>,
    /// Where `pull <name>` gets it.
    pub repo: String,
    /// Patterns for the model's own files, where the repository has others too.
    #[serde(default)]
    pub file: Vec<String>,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub with: Vec<With>,
    /// More arguments for the program that runs it.
    #[serde(default)]
    pub options: Vec<String>,
    #[serde(default)]
    pub defaults: Defaults,
    /// Width and height are multiples of this.
    #[serde(default)]
    pub multiple: Option<u32>,
    /// What a speaking model is told when a request names no language. (OpenAI's requests
    /// have no field for it.) Without it the model may stay with that of the last request.
    #[serde(default)]
    pub language: Option<String>,
    /// It speaks from lists of how words are pronounced.
    #[serde(default)]
    pub dictionaries: bool,
    /// The number of frames is a multiple of the first plus the second.
    #[serde(default)]
    pub frames: Option<(u32, u32)>,
    #[serde(default)]
    pub edits: Option<Edits>,
    /// A video model that only starts from a picture.
    #[serde(default)]
    pub needs_picture: bool,
    /// What the speech program calls it.
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub voices: Vec<String>,
    /// Its voices are files whose names start with this.
    #[serde(default)]
    pub voice_files: Option<String>,
    /// The voice it uses when none is named.
    #[serde(default)]
    pub voice: Option<String>,
}

#[derive(Deserialize)]
struct File {
    families: Vec<Family>,
}

static CATALOG: Lazy<Vec<Family>> = Lazy::new(|| match serde_json::from_str::<File>(include_str!("catalog.json")) {
    Ok(file) => file.families,
    Err(e) => {
        tracing::error!("[LocalModels] The catalog is broken: {e}");
        Vec::new()
    }
});

pub fn all() -> &'static [Family] {
    &CATALOG
}

pub fn family(name: &str) -> Option<&'static Family> {
    CATALOG.iter().find(|f| f.name.eq_ignore_ascii_case(name))
}

/// Lower case, letters and digits only: `FLUX.1-dev` -> `flux1dev`.
pub fn plain(name: &str) -> String {
    name.chars().filter(char::is_ascii_alphanumeric).map(|c| c.to_ascii_lowercase()).collect()
}

impl Family {
    /// How many letters of `name` (see `plain`) say that it is this family.
    fn fits(&self, name: &str) -> usize {
        let own = plain(&self.name);
        self.words.iter().map(String::as_str).chain(std::iter::once(own.as_str())).filter(|w| name.contains(*w)).map(str::len).max().unwrap_or(0)
    }
    pub fn is_original(&self, repo: &str) -> bool {
        self.from.iter().any(|r| r.eq_ignore_ascii_case(repo))
    }
}

/// The family a repository belongs to. `bases`: what it says it was made from.
pub fn recognize(repo: &str, bases: &[String], tags: &[String], among: &dyn Fn(&Family) -> bool) -> Option<&'static Family> {
    let families = || CATALOG.iter().filter(|f| among(f));
    if let Some(f) = families().find(|f| f.is_original(repo) || f.repo.eq_ignore_ascii_case(repo) && f.file.is_empty()) {
        return Some(f);
    }
    let name = plain(repo.rsplit('/').next().unwrap_or(repo));
    let by_name = families().map(|f| (f.fits(&name), f)).filter(|(n, _)| *n > 0).max_by_key(|(n, _)| *n).map(|(_, f)| f);
    by_name.or_else(|| families().find(|f| bases.iter().any(|b| f.is_original(b)))).or_else(|| families().find(|f| f.tags.iter().any(|t| tags.contains(t))))
}

/// `a*b` against a name; `*` is any run of characters.
pub fn matches(pattern: &str, name: &str) -> bool {
    let mut parts = pattern.split('*');
    let first = parts.next().unwrap_or("");
    let Some(mut rest) = name.strip_prefix(first) else { return false };
    let Some(last) = pattern.contains('*').then(|| pattern.rsplit('*').next().unwrap_or("")) else { return rest.is_empty() };
    let middle: Vec<&str> = parts.collect();
    for part in &middle[..middle.len() - 1] {
        match rest.find(part) {
            Some(at) => rest = &rest[at + part.len()..],
            None => return false,
        }
    }
    rest.ends_with(last)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_catalog_is_whole() {
        assert!(all().len() > 30);
        let mut names = std::collections::HashSet::new();
        for f in all() {
            assert!(names.insert(&f.name), "{} is there twice", f.name);
            assert_eq!(f.name, f.name.to_lowercase());
            assert!(f.repo.split('/').count() == 2 && !f.about.is_empty(), "{}", f.name);
            assert!(f.words.iter().all(|w| *w == plain(w)), "{}", f.name);
            assert_eq!(recognize(&f.from[0], &[], &[], &|_| true).map(|g| &g.name), Some(&f.name));
            let made = matches!(f.kind, Kind::Image | Kind::Video);
            assert_eq!(made, f.defaults.width > 0 && f.defaults.steps.is_some(), "{}", f.name);
            assert_eq!(f.kind == Kind::Video, f.defaults.frames > 0 && f.defaults.fps > 0 && f.frames.is_some(), "{}", f.name);
            if let Some((step, more)) = f.frames {
                assert_eq!(f.defaults.frames % step, more, "{}", f.name);
            }
            let multiple = f.multiple.unwrap_or(16);
            assert_eq!((f.defaults.width % multiple, f.defaults.height % multiple), (0, 0), "{}", f.name);
            if let (Some(v), None) = (&f.voice, &f.voice_files) {
                assert!(f.voices.contains(v), "{}", f.name);
            }
        }
    }

    #[test]
    fn families_are_recognized() {
        let see = |repo: &str| recognize(repo, &[], &[], &|_| true).map(|f| f.name.as_str());
        assert_eq!(see("unsloth/Z-Image-Turbo-GGUF"), Some("z-image-turbo"));
        assert_eq!(see("unsloth/Z-Image-GGUF"), Some("z-image"));
        assert_eq!(see("unsloth/flux-3-image-klein-GGUF"), Some("flux3-klein"));
        assert_eq!(see("someone/FLUX.1-dev-tuned-gguf"), Some("flux1-dev"));
        assert_eq!(see("unsloth/Qwen-Image-2.1-Turbo-GGUF"), Some("qwen-image-2.1-turbo"));
        assert_eq!(see("unsloth/Qwen-Image-Edit-2511-GGUF"), Some("qwen-image-edit"));
        assert_eq!(see("QuantStack/Qwen-Image-GGUF"), Some("qwen-image"));
        assert_eq!(see("openai/whisper-large-v3"), Some("whisper-large-v3"));
        assert_eq!(see("cstr/qwen3-asr-0.6b-GGUF"), Some("qwen3-asr-0.6b"));
        assert_eq!(see("Qwen/Qwen3-8B"), None);
        let xl = |bases: &[&str], tags: &[&str]| {
            let list = |l: &[&str]| l.iter().map(|s| s.to_string()).collect::<Vec<_>>();
            recognize("RunDiffusion/Juggernaut-X", &list(bases), &list(tags), &|_| true).map(|f| f.name.as_str())
        };
        assert_eq!(xl(&["stabilityai/stable-diffusion-xl-base-1.0"], &[]), Some("sdxl"));
        assert_eq!(xl(&[], &["stable-diffusion", "stable-diffusion-xl"]), Some("sdxl"));
        assert_eq!(xl(&[], &["stable-diffusion"]), Some("sd1.5"));
        assert_eq!(xl(&[], &[]), None);
    }

    #[test]
    fn patterns() {
        assert!(matches("a.gguf", "a.gguf") && !matches("a.gguf", "a.gguf2"));
        assert!(matches("LowNoise/*.gguf", "LowNoise/Wan-Q4_0.gguf") && !matches("LowNoise/*.gguf", "HighNoise/Wan-Q4_0.gguf"));
        assert!(matches("HighNoise/*-Q8_0.gguf", "HighNoise/Wan2.2-HighNoise-Q8_0.gguf"));
        assert!(matches("a*b*c", "aXbYc") && !matches("a*b*c", "aXcYb") && matches("*", "x") && !matches("ab*b", "ab"));
    }
}
