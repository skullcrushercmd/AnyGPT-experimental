//! The models that AnyGPT pulled: where their files are, and one small record for each
//! that says what the files are for. A record holds facts only; how to run a model comes
//! from the catalog that is part of the program.

use std::collections::HashSet;
use std::io;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

/// The folder of the records, inside the folder of the downloads.
const RECORDS: &str = ".anygpt";

/// What a model does.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// Text to text, and pictures or sound to text.
    #[default]
    Text,
    /// Makes pictures.
    Image,
    /// Makes videos.
    Video,
    /// Text to speech.
    Speech,
    /// Speech to text.
    Transcription,
}

impl Kind {
    pub fn parse(word: &str) -> Option<Kind> {
        Some(match word.trim().to_ascii_lowercase().as_str() {
            "text" | "chat" | "llm" => Kind::Text,
            "image" | "images" | "picture" | "pictures" => Kind::Image,
            "video" | "videos" => Kind::Video,
            "speech" | "tts" | "voice" => Kind::Speech,
            "transcription" | "stt" | "asr" | "hearing" => Kind::Transcription,
            _ => return None,
        })
    }
    pub fn word(self) -> &'static str {
        match self {
            Kind::Text => "text",
            Kind::Image => "image",
            Kind::Video => "video",
            Kind::Speech => "speech",
            Kind::Transcription => "transcription",
        }
    }
    /// What the gateway calls it.
    pub fn capabilities(self, takes_pictures: bool) -> Vec<String> {
        let list: &[&str] = match (self, takes_pictures) {
            (Kind::Text, _) => &["text"],
            (Kind::Image, false) => &["image_output"],
            (Kind::Image, true) => &["image_output", "image_input"],
            (Kind::Video, false) => &["video_output"],
            (Kind::Video, true) => &["video_output", "image_input"],
            (Kind::Speech, _) => &["audio_output"],
            (Kind::Transcription, _) => &["audio_input"],
        };
        list.iter().map(|c| c.to_string()).collect()
    }
}

/// One file of a model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Part {
    /// `model` (several for a split one), `projector`, `vae`, `llm`, `codec`, `voice`, ...
    pub role: String,
    /// Relative to the folder of the downloads, with `/`.
    pub file: String,
    pub bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Where it came from, to show.
    pub from: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    /// The name in the model list, without the prefix.
    pub id: String,
    pub kind: Kind,
    /// Its entry in the catalog, for all but text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    /// `huggingface.co/owner/repo` or `ollama.com/library/name:tag`.
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// When it was pulled, in milliseconds.
    pub pulled: u64,
    pub parts: Vec<Part>,
}

impl Record {
    pub fn bytes(&self) -> u64 {
        self.parts.iter().map(|p| p.bytes).sum()
    }
    pub fn part(&self, role: &str) -> Option<&Part> {
        self.parts.iter().find(|p| p.role == role)
    }
}

/// A relative path that stays inside its folder.
pub fn inside(folder: &Path, file: &str) -> Option<PathBuf> {
    let path = Path::new(file);
    let plain = !file.is_empty() && !file.contains(['\\', '\0', ':']) && path.components().all(|c| matches!(c, Component::Normal(_)));
    plain.then(|| folder.join(path))
}

fn record_file(folder: &Path, id: &str) -> PathBuf {
    // `llama3.2:3b` and `a/b` are no file names everywhere.
    let name: String = id.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '~' }).collect();
    folder.join(RECORDS).join(format!("{name}.json"))
}

/// All records of a folder, by name. Broken ones are left out.
pub fn records(folder: &Path) -> Vec<Record> {
    let Ok(entries) = std::fs::read_dir(folder.join(RECORDS)) else { return Vec::new() };
    let mut out: Vec<Record> = Vec::new();
    for path in entries.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "json")) {
        let read = std::fs::read(&path).map_err(|e| e.to_string()).and_then(|b| serde_json::from_slice::<Record>(&b).map_err(|e| e.to_string()));
        match read {
            Ok(r) if !r.id.is_empty() && !r.parts.is_empty() && r.parts.iter().all(|p| inside(folder, &p.file).is_some()) => out.push(r),
            Ok(_) => tracing::warn!("[LocalModels] {} is not a record of a model.", path.display()),
            Err(e) => tracing::warn!("[LocalModels] {} was not read: {e}", path.display()),
        }
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}

pub fn save(folder: &Path, record: &Record) -> io::Result<()> {
    super::write_file(&record_file(folder, &record.id), &serde_json::to_vec_pretty(record)?)
}

/// Removes a model: its record, and its files unless another model uses them too.
/// Returns what was freed.
pub fn remove(folder: &Path, id: &str) -> Result<u64, String> {
    let all = records(folder);
    let Some(record) = all.iter().find(|r| r.id == id) else { return Err(format!("{id} was not pulled here, so there is nothing to remove.")) };
    let kept: HashSet<&str> = all.iter().filter(|r| r.id != id).flat_map(|r| &r.parts).map(|p| p.file.as_str()).collect();
    let file = record_file(folder, id);
    std::fs::remove_file(&file).map_err(|e| format!("{} was not removed: {e}", file.display()))?;
    let mut freed = 0;
    for part in record.parts.iter().filter(|p| !kept.contains(p.file.as_str())) {
        let Some(path) = inside(folder, &part.file) else { continue };
        match std::fs::remove_file(&path) {
            Ok(()) => freed += part.bytes,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("{} was not removed: {e}", path.display())),
        }
        // Folders that are empty now. `remove_dir` leaves others alone.
        let mut dir = path.parent();
        while let Some(d) = dir.filter(|d| *d != folder && d.starts_with(folder)) {
            if std::fs::remove_dir(d).is_err() {
                break;
            }
            dir = d.parent();
        }
    }
    Ok(freed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(file: &str) -> Part {
        Part { role: "model".into(), file: file.into(), bytes: 3, sha256: None, from: "x".into() }
    }
    fn record(id: &str, files: &[&str]) -> Record {
        Record { id: id.into(), kind: Kind::Image, family: Some("sdxl".into()), source: "huggingface.co/a/b".into(), license: None, pulled: 1, parts: files.iter().map(|f| part(f)).collect() }
    }

    #[test]
    fn paths_stay_inside() {
        let f = Path::new("/m");
        assert_eq!(inside(f, "a/b/c.gguf"), Some("/m/a/b/c.gguf".into()));
        for bad in ["", "../x", "a/../../x", "/etc/passwd", "a\\b", "c:x", "./x\0"] {
            assert_eq!(inside(f, bad), None, "{bad:?}");
        }
    }

    #[test]
    fn files_are_shared() {
        let t = tempfile::tempdir().unwrap();
        for f in ["a/one/m.gguf", "a/two/n.gguf", "v/vae.safetensors"] {
            std::fs::create_dir_all(t.path().join(f).parent().unwrap()).unwrap();
            std::fs::write(t.path().join(f), b"abc").unwrap();
        }
        save(t.path(), &record("one", &["a/one/m.gguf", "v/vae.safetensors"])).unwrap();
        save(t.path(), &record("two:3b", &["a/two/n.gguf", "v/vae.safetensors"])).unwrap();
        save(t.path(), &record("bad", &["../../x"])).unwrap();
        assert_eq!(records(t.path()).iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["one", "two:3b"]);
        assert!(remove(t.path(), "three").is_err());
        assert_eq!(remove(t.path(), "one"), Ok(3));
        assert!(!t.path().join("a/one").exists() && t.path().join("a/two").exists() && t.path().join("v/vae.safetensors").exists());
        assert_eq!(remove(t.path(), "two:3b"), Ok(6));
        assert!(!t.path().join("a").exists() && !t.path().join("v").exists());
    }
}
