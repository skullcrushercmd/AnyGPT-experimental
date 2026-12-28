//! Reads what the scheduler needs to know from the header of a GGUF file: what kind of
//! model it is, how long its context may be, and how much memory a context costs.
//!
//! The file is never trusted: every length is bounded, and a file that ends before its
//! last tensor (a download that was cut off) is reported as incomplete. No dependencies.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek};
use std::path::Path;

const MAX_STRING: u64 = 16 * 1024 * 1024;
const MAX_ENTRIES: u64 = 1 << 20;
const MAX_ARRAY: u64 = 1 << 26;
/// Longer arrays (the tokenizer's) are skipped, not kept.
const KEEP_ARRAY: u64 = 4096;

#[derive(Debug, Clone, PartialEq)]
enum Meta {
    Uint(u64),
    Float(f64),
    Bool(bool),
    Text(String),
    Uints(Vec<u64>),
    Other,
}

impl Meta {
    fn as_u64(&self) -> Option<u64> {
        match self {
            Meta::Uint(v) => Some(*v),
            _ => None,
        }
    }
}

/// The facts of one GGUF file.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GgufInfo {
    /// `general.architecture`, such as `llama` or `bert`.
    pub architecture: String,
    /// `general.type`: `model`, `mmproj`, `adapter`, ... (`model` when absent).
    pub kind: String,
    pub name: Option<String>,
    /// The context the model was trained for (0 = not stated).
    pub context_length: u64,
    pub layers: u64,
    /// Bytes one token of context costs with a 16-bit cache in every layer. An upper
    /// bound: sliding-window and recurrent layers need less.
    pub cache_bytes_per_token: u64,
    /// `<arch>.pooling_type`: only embedding and reranking models have one.
    pub pooling_type: Option<u64>,
    pub chat_template: bool,
    /// For projector files: what they let a model take in.
    pub vision: bool,
    pub audio: bool,
    /// The size the file must have at least to hold all its tensors.
    pub needs_bytes: u64,
}

impl GgufInfo {
    /// A model that turns text into vectors (or scores) and can't chat.
    pub fn is_embedding(&self) -> bool {
        match self.pooling_type {
            Some(p) => p != 0,
            None => self.architecture.contains("bert") && !self.chat_template,
        }
    }
    pub fn is_reranker(&self) -> bool {
        self.pooling_type == Some(4)
    }
    /// Files that belong to a model but aren't one: projectors, adapters, tokenizers.
    pub fn is_companion(&self) -> bool {
        self.kind != "model" || self.architecture == "clip" || self.layers == 0
    }
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

struct Reader<R> {
    r: R,
}

impl<R: Read + Seek> Reader<R> {
    fn bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut b = [0u8; N];
        self.r.read_exact(&mut b)?;
        Ok(b)
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn skip(&mut self, n: u64) -> io::Result<()> {
        let n = i64::try_from(n).map_err(|_| bad("length out of range"))?;
        self.r.seek_relative(n)
    }
    fn string(&mut self) -> io::Result<String> {
        let len = self.u64()?;
        if len > MAX_STRING {
            return Err(bad("a text in the header is too long"));
        }
        let mut b = vec![0u8; len as usize];
        self.r.read_exact(&mut b)?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }
    fn scalar(&mut self, ty: u32) -> io::Result<Meta> {
        let signed = |v: i64| Meta::Uint(u64::try_from(v).unwrap_or(0));
        Ok(match ty {
            0 => Meta::Uint(u64::from(self.bytes::<1>()?[0])),
            1 => signed(i64::from(self.bytes::<1>()?[0] as i8)),
            2 => Meta::Uint(u64::from(u16::from_le_bytes(self.bytes()?))),
            3 => signed(i64::from(i16::from_le_bytes(self.bytes()?))),
            4 => Meta::Uint(u64::from(self.u32()?)),
            5 => signed(i64::from(i32::from_le_bytes(self.bytes()?))),
            6 => Meta::Float(f64::from(f32::from_le_bytes(self.bytes()?))),
            7 => Meta::Bool(self.bytes::<1>()?[0] != 0),
            8 => Meta::Text(self.string()?),
            10 => Meta::Uint(self.u64()?),
            11 => signed(i64::from_le_bytes(self.bytes()?)),
            12 => Meta::Float(f64::from_le_bytes(self.bytes()?)),
            other => return Err(bad(format!("unknown value type {other} in the header"))),
        })
    }
    fn value(&mut self, ty: u32) -> io::Result<Meta> {
        if ty != 9 {
            return self.scalar(ty);
        }
        let item = self.u32()?;
        let len = self.u64()?;
        if len > MAX_ARRAY {
            return Err(bad("a list in the header is too long"));
        }
        let width = match item {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                for _ in 0..len {
                    let n = self.u64()?;
                    if n > MAX_STRING {
                        return Err(bad("a text in the header is too long"));
                    }
                    self.skip(n)?;
                }
                return Ok(Meta::Other);
            }
            other => return Err(bad(format!("unknown list type {other} in the header"))),
        };
        if len > KEEP_ARRAY || matches!(item, 6 | 7 | 12) {
            self.skip(len * width)?;
            return Ok(Meta::Other);
        }
        let mut out = Vec::with_capacity(len as usize);
        for _ in 0..len {
            out.push(self.scalar(item)?.as_u64().unwrap_or(0));
        }
        Ok(Meta::Uints(out))
    }
}

/// Bytes of a tensor with `n` elements, for the types whose layout is known.
fn tensor_bytes(ty: u32, n: u64) -> Option<u64> {
    // (elements per block, bytes per block), by ggml type number.
    let (block, bytes): (u64, u64) = match ty {
        0 | 26 => (1, 4),
        1 | 30 => (1, 2),
        2 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        20 => (32, 18),
        22 => (256, 82),
        23 => (256, 136),
        24 => (1, 1),
        25 => (1, 2),
        29 => (256, 56),
        _ => return None,
    };
    n.div_ceil(block).checked_mul(bytes)
}

fn read_info<R: Read + Seek>(r: R) -> io::Result<GgufInfo> {
    let mut r = Reader { r };
    if &r.bytes::<4>()? != b"GGUF" {
        return Err(bad("not a GGUF file"));
    }
    let version = r.u32()?;
    if !(2..=16).contains(&version) {
        return Err(bad(format!("GGUF version {version} isn't supported")));
    }
    let tensors = r.u64()?;
    let entries = r.u64()?;
    if tensors > MAX_ENTRIES || entries > MAX_ENTRIES {
        return Err(bad("the header is damaged"));
    }
    let mut meta: HashMap<String, Meta> = HashMap::new();
    for _ in 0..entries {
        let key = r.string()?;
        let ty = r.u32()?;
        let v = r.value(ty)?;
        meta.insert(key, v);
    }
    let mut data_end = 0u64;
    for _ in 0..tensors {
        let _name = r.string()?;
        let dims = r.u32()?;
        if dims > 8 {
            return Err(bad("the list of tensors is damaged"));
        }
        let mut n = 1u64;
        for _ in 0..dims {
            n = n.checked_mul(r.u64()?).ok_or_else(|| bad("the list of tensors is damaged"))?;
        }
        let ty = r.u32()?;
        let offset = r.u64()?;
        data_end = data_end.max(offset.saturating_add(tensor_bytes(ty, n).unwrap_or(1)));
    }
    let at = r.r.stream_position()?;
    let align = meta.get("general.alignment").and_then(Meta::as_u64).filter(|a| *a > 0 && *a <= 1 << 20).unwrap_or(32);
    let data_start = at.div_ceil(align) * align;

    let text = |k: &str| match meta.get(k) {
        Some(Meta::Text(s)) => Some(s.clone()),
        _ => None,
    };
    let flag = |k: &str| matches!(meta.get(k), Some(Meta::Bool(true)));
    let architecture = text("general.architecture").unwrap_or_default();
    let num = |k: &str| meta.get(&format!("{architecture}.{k}")).and_then(Meta::as_u64);
    // Some models state a number per layer.
    let per_layer = |k: &str, i: usize| match meta.get(&format!("{architecture}.{k}")) {
        Some(Meta::Uint(v)) => Some(*v),
        Some(Meta::Uints(v)) => v.get(i).copied(),
        _ => None,
    };
    let layers = num("block_count").unwrap_or(0).min(100_000);
    let embedding = num("embedding_length").unwrap_or(0);
    let mut cache = 0u64;
    for i in 0..layers as usize {
        let heads = per_layer("attention.head_count", i).unwrap_or(0);
        let kv_heads = per_layer("attention.head_count_kv", i).unwrap_or(heads);
        let default = if heads > 0 { embedding / heads } else { 0 };
        let k = num("attention.key_length").unwrap_or(default);
        let v = num("attention.value_length").unwrap_or(default);
        cache = cache.saturating_add(kv_heads.saturating_mul(k.saturating_add(v)).saturating_mul(2));
    }
    Ok(GgufInfo {
        kind: text("general.type").unwrap_or_else(|| "model".into()),
        name: text("general.name").filter(|s| !s.trim().is_empty()),
        context_length: num("context_length").unwrap_or(0),
        layers,
        cache_bytes_per_token: cache,
        pooling_type: num("pooling_type"),
        chat_template: meta.contains_key("tokenizer.chat_template"),
        vision: flag("clip.has_vision_encoder"),
        audio: flag("clip.has_audio_encoder"),
        needs_bytes: if tensors > 0 { data_start.saturating_add(data_end) } else { 0 },
        architecture,
    })
}

/// Read the header of the file at `path`.
pub fn read(path: &Path) -> io::Result<GgufInfo> {
    let info = read_info(BufReader::with_capacity(256 * 1024, File::open(path)?))?;
    let size = std::fs::metadata(path)?.len();
    if size < info.needs_bytes {
        return Err(bad(format!("the file is incomplete: it has {size} bytes and needs {}", info.needs_bytes)));
    }
    Ok(info)
}

#[cfg(test)]
pub mod testdata {
    //! Small GGUF files made in memory.
    pub enum V<'a> {
        U32(u32),
        Text(&'a str),
        Bool(bool),
        U32s(&'a [u32]),
        Texts(usize),
    }

    pub fn gguf(entries: &[(&str, V)], tensor: Option<u64>) -> Vec<u8> {
        let mut b: Vec<u8> = b"GGUF".to_vec();
        let text = |b: &mut Vec<u8>, s: &str| {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
        };
        b.extend(3u32.to_le_bytes());
        b.extend(u64::from(tensor.is_some()).to_le_bytes());
        b.extend((entries.len() as u64).to_le_bytes());
        for (k, v) in entries {
            text(&mut b, k);
            match v {
                V::U32(n) => {
                    b.extend(4u32.to_le_bytes());
                    b.extend(n.to_le_bytes());
                }
                V::Text(s) => {
                    b.extend(8u32.to_le_bytes());
                    text(&mut b, s);
                }
                V::Bool(x) => {
                    b.extend(7u32.to_le_bytes());
                    b.push(u8::from(*x));
                }
                V::U32s(list) => {
                    b.extend(9u32.to_le_bytes());
                    b.extend(4u32.to_le_bytes());
                    b.extend((list.len() as u64).to_le_bytes());
                    for n in *list {
                        b.extend(n.to_le_bytes());
                    }
                }
                V::Texts(n) => {
                    b.extend(9u32.to_le_bytes());
                    b.extend(8u32.to_le_bytes());
                    b.extend((*n as u64).to_le_bytes());
                    for i in 0..*n {
                        text(&mut b, &format!("token {i}"));
                    }
                }
            }
        }
        if let Some(elements) = tensor {
            text(&mut b, "w");
            b.extend(1u32.to_le_bytes());
            b.extend(elements.to_le_bytes());
            b.extend(0u32.to_le_bytes());
            b.extend(0u64.to_le_bytes());
            while b.len() % 32 != 0 {
                b.push(0);
            }
            b.extend(std::iter::repeat(0u8).take(elements as usize * 4));
        }
        b
    }

    /// A chat model of 2 layers whose weights take `floats` * 4 bytes.
    pub fn chat_model(floats: u64) -> Vec<u8> {
        gguf(
            &[
                ("general.architecture", V::Text("llama")),
                ("general.name", V::Text("Tiny")),
                ("tokenizer.ggml.tokens", V::Texts(5000)),
                ("llama.context_length", V::U32(8192)),
                ("llama.block_count", V::U32(2)),
                ("llama.embedding_length", V::U32(64)),
                ("llama.attention.head_count", V::U32(8)),
                ("llama.attention.head_count_kv", V::U32(4)),
                ("tokenizer.chat_template", V::Text("{{messages}}")),
            ],
            Some(floats),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::testdata::{chat_model, gguf, V};
    use super::*;

    fn parse(b: Vec<u8>) -> io::Result<GgufInfo> {
        read_info(io::Cursor::new(b))
    }

    #[test]
    fn a_chat_model() {
        let b = chat_model(16);
        let len = b.len() as u64;
        let i = parse(b).unwrap();
        assert_eq!((i.architecture.as_str(), i.kind.as_str(), i.name.as_deref()), ("llama", "model", Some("Tiny")));
        assert_eq!((i.context_length, i.layers), (8192, 2));
        // 2 layers x 4 heads x (8 + 8) x 2 bytes.
        assert_eq!(i.cache_bytes_per_token, 256);
        assert!(i.chat_template && !i.is_embedding() && !i.is_companion());
        assert_eq!(i.needs_bytes, len);
    }

    #[test]
    fn numbers_per_layer_and_stated_head_sizes() {
        let i = parse(gguf(
            &[
                ("general.architecture", V::Text("x")),
                ("x.block_count", V::U32(3)),
                ("x.embedding_length", V::U32(64)),
                ("x.attention.head_count", V::U32(8)),
                ("x.attention.head_count_kv", V::U32s(&[4, 0, 2])),
                ("x.attention.key_length", V::U32(16)),
                ("x.attention.value_length", V::U32(8)),
            ],
            None,
        ))
        .unwrap();
        assert_eq!(i.cache_bytes_per_token, (4 + 2) * 24 * 2);
    }

    #[test]
    fn embedding_models_and_companions() {
        let bert = parse(gguf(&[("general.architecture", V::Text("nomic-bert")), ("nomic-bert.block_count", V::U32(1)), ("nomic-bert.pooling_type", V::U32(1))], None)).unwrap();
        assert!(bert.is_embedding() && !bert.is_reranker() && !bert.is_companion());
        let rank = parse(gguf(&[("general.architecture", V::Text("bert")), ("bert.block_count", V::U32(1)), ("bert.pooling_type", V::U32(4))], None)).unwrap();
        assert!(rank.is_embedding() && rank.is_reranker());
        let clip = parse(gguf(&[("general.architecture", V::Text("clip")), ("general.type", V::Text("mmproj")), ("clip.has_vision_encoder", V::Bool(true))], None)).unwrap();
        assert!(clip.is_companion() && clip.vision && !clip.audio);
        let vocab = parse(gguf(&[("general.architecture", V::Text("llama"))], None)).unwrap();
        assert!(vocab.is_companion());
    }

    #[test]
    fn damaged_files_are_refused() {
        assert!(parse(b"nope".to_vec()).is_err());
        assert!(parse(Vec::new()).is_err());
        let whole = chat_model(16);
        assert!(parse(whole[..200].to_vec()).is_err());
        let mut long = b"GGUF".to_vec();
        long.extend(3u32.to_le_bytes());
        long.extend(0u64.to_le_bytes());
        long.extend(1u64.to_le_bytes());
        long.extend(u64::MAX.to_le_bytes());
        assert!(parse(long).unwrap_err().to_string().contains("too long"));
    }

    #[test]
    fn a_cut_off_download_is_reported() {
        let dir = std::env::temp_dir().join(format!("gguf-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let whole = chat_model(1000);
        let path = dir.join("a.gguf");
        std::fs::write(&path, &whole).unwrap();
        assert!(read(&path).is_ok());
        std::fs::write(&path, &whole[..whole.len() - 100]).unwrap();
        assert!(read(&path).unwrap_err().to_string().contains("incomplete"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
