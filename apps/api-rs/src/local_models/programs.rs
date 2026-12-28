//! The programs that run picture, video and speech models. They are installed with the
//! first model that needs them: one tested release each, checked against its hash.
//! (`llama-server` is installed by `scripts/local-models.sh`.)

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use super::catalog;
use super::config::Config;
use super::download::{self, Progress};
use super::engine::Machine;
use super::fit::gb;
use super::hub::Hub;
use super::store::{Kind, Record};

/// Which program runs a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Runner {
    Llama,
    /// stable-diffusion.cpp: pictures and videos.
    Pictures,
    /// CrispASR: speech to text and text to speech.
    Speech,
}

impl Kind {
    pub fn runner(self) -> Runner {
        match self {
            Kind::Text => Runner::Llama,
            Kind::Image | Kind::Video => Runner::Pictures,
            Kind::Speech | Kind::Transcription => Runner::Speech,
        }
    }
}

struct Asset {
    system: &'static str,
    arch: &'static str,
    /// `cuda`, `vulkan`, or `` for any machine.
    with: &'static str,
    file: &'static str,
    bytes: u64,
    sha256: &'static str,
}

struct Release {
    title: &'static str,
    program: &'static str,
    folder: &'static str,
    /// The setting that names another one.
    setting: &'static str,
    base: &'static str,
    version: &'static str,
    assets: &'static [Asset],
}

const PICTURES: Release = Release {
    title: "stable-diffusion.cpp",
    program: "sd-server",
    folder: "stable-diffusion.cpp",
    setting: "LOCAL_MODELS_SD_SERVER",
    base: "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1352-400a530",
    version: "master-1352-400a530",
    assets: &[
        Asset { system: "linux", arch: "x86_64", with: "cuda", file: "sd-master-400a530-bin-Linux-Ubuntu-24.04-x86_64-cuda12.zip", bytes: 1_110_108_999, sha256: "371de58a09cde25469771796e8d7fdd49d81d902bd8c722ec7bf110aa2abb4ef" },
        Asset { system: "linux", arch: "x86_64", with: "vulkan", file: "sd-master-400a530-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip", bytes: 40_653_433, sha256: "62a5d3f3913ec80cda499c2d2bd52e6d2e49eff6aa021dfbb2a5aa2bb8193d61" },
        Asset { system: "linux", arch: "x86_64", with: "", file: "sd-master-400a530-bin-Linux-Ubuntu-24.04-x86_64.zip", bytes: 35_499_266, sha256: "d4ea6a1a1e3d98ae55efb136ea62c1e86406547896766fc14dd75cc75e9393dd" },
        Asset { system: "macos", arch: "aarch64", with: "", file: "sd-master-400a530-bin-Darwin-macOS-26.7.3-arm64.zip", bytes: 49_982_121, sha256: "102e391f5a3cebfba1c31aa78d00bf3f26a6f5fcb013e5100797234af396a904" },
    ],
};

const SPEECH: Release = Release {
    title: "CrispASR",
    program: "crispasr",
    folder: "crispasr",
    setting: "LOCAL_MODELS_CRISPASR",
    base: "https://github.com/CrispStrobe/CrispASR/releases/download/v0.8.61",
    version: "v0.8.61",
    assets: &[
        Asset { system: "linux", arch: "x86_64", with: "cuda", file: "crispasr-linux-x86_64-cuda.tar.gz", bytes: 277_485_461, sha256: "52f59ba938dffcf8283b050ab70e3c8825115ea0836395adce8754d528bb050d" },
        Asset { system: "linux", arch: "x86_64", with: "vulkan", file: "crispasr-linux-x86_64-vulkan.tar.gz", bytes: 73_376_746, sha256: "479b57c950200bd191a06682e1b08a46b99c21768c23bc0984a88ca9a20b33c3" },
        Asset { system: "linux", arch: "x86_64", with: "", file: "crispasr-linux-x86_64.tar.gz", bytes: 46_010_891, sha256: "f1ada06d9b60820d5367df9b1b4f53aca3197000c2228821a9faa93cc8de474b" },
        Asset { system: "linux", arch: "aarch64", with: "", file: "crispasr-linux-arm64.tar.gz", bytes: 30_906_736, sha256: "fb5bf3d8f1e7f31d6975a41fb6d03a27859d27018e195eee296d90b182ffa00c" },
        Asset { system: "macos", arch: "aarch64", with: "", file: "crispasr-macos-arm64.tar.gz", bytes: 19_436_865, sha256: "d01952d298a0e9f865b0bb73fb83996acc9e54119445e6582405fdc6068f3e5e" },
        Asset { system: "macos", arch: "x86_64", with: "", file: "crispasr-macos-x86_64.tar.gz", bytes: 20_039_007, sha256: "d6b3e562658f5e87e3ca7925cce2685f22867e7545665e671523013403de6409" },
    ],
};

/// How words are pronounced, for models that speak from such lists. CrispASR would
/// download them by itself, unchecked, with the first sentence.
struct Words {
    file: &'static str,
    url: &'static str,
    bytes: u64,
    sha256: &'static str,
}

const WORDS: &[Words] = &[
    Words { file: "misaki-us_gold.json", url: "https://raw.githubusercontent.com/hexgrad/misaki/fba1236595f2d2bf21d414ba6e57d25256afada3/misaki/data/us_gold.json", bytes: 3_000_469, sha256: "dc414872a49a28ae6c141463d502fd945f3b2fde040484fdc47d00cc4612686f" },
    Words { file: "misaki-us_silver.json", url: "https://raw.githubusercontent.com/hexgrad/misaki/fba1236595f2d2bf21d414ba6e57d25256afada3/misaki/data/us_silver.json", bytes: 3_099_517, sha256: "de8f67be911bb6c659187b4a65fd966b6a30e56350e0f790d763210b053ac475" },
    Words { file: "cmudict.dict", url: "https://raw.githubusercontent.com/cmusphinx/cmudict/74790861f652b15e4ac49015a90074ad62a27690/cmudict.dict", bytes: 3_618_488, sha256: "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22" },
    Words { file: "espeak_es.tsv", url: "https://huggingface.co/datasets/cstr/g2p-dicts/resolve/30ffbfb3625adc10a69bd2dfa0686d28da441f04/espeak_es.tsv", bytes: 18_473_992, sha256: "8a0d1770b65b9d80aa549df1187f691daa728c7b1a94685623d8bc2f87717738" },
];

pub fn words_folder(config: &Config) -> PathBuf {
    config.state_dir.join("speech-words")
}

/// Names and sizes of the lists of words.
pub fn words() -> impl Iterator<Item = (&'static str, u64)> {
    WORDS.iter().map(|w| (w.file, w.bytes))
}

async fn get_words(hub: &Hub, config: &Config, progress: &Arc<Progress>) -> Result<(), String> {
    let folder = words_folder(config);
    let missing: Vec<(&Words, PathBuf)> = WORDS.iter().map(|w| (w, folder.join(w.file))).filter(|(w, p)| std::fs::metadata(p).map_or(true, |m| m.len() != w.bytes)).collect();
    progress.total.fetch_add(missing.iter().map(|(w, _)| w.bytes).sum(), Ordering::Relaxed);
    for (w, path) in missing {
        let url = w.url.replace("https://huggingface.co", hub.base.as_str().trim_end_matches('/'));
        let url = reqwest::Url::parse(&url).map_err(|e| e.to_string())?;
        download::fetch(|| hub.get(url.clone()), &path, w.bytes, Some(w.sha256), progress).await.map_err(|e| format!("The list of words {} was not downloaded: {e}.", w.file))?;
    }
    Ok(())
}

fn release(runner: Runner) -> Option<&'static Release> {
    match runner {
        Runner::Llama => None,
        Runner::Pictures => Some(&PICTURES),
        Runner::Speech => Some(&SPEECH),
    }
}

fn setting(config: &Config, runner: Runner) -> Option<&PathBuf> {
    match runner {
        Runner::Llama => config.llama_server.as_ref(),
        Runner::Pictures => config.sd_server.as_ref(),
        Runner::Speech => config.crispasr.as_ref(),
    }
}

/// The program that runs these models, when it is there.
pub fn find(config: &Config, runner: Runner) -> Option<PathBuf> {
    let r = release(runner)?;
    let name = if cfg!(windows) { format!("{}.exe", r.program) } else { r.program.to_string() };
    if let Some(p) = setting(config, runner) {
        let p = if p.is_dir() { p.join(name) } else { p.clone() };
        return p.is_file().then_some(p);
    }
    let own = config.state_dir.join(r.folder);
    let dirs = std::iter::once(own).chain(std::env::var_os("PATH").iter().flat_map(std::env::split_paths).collect::<Vec<_>>());
    let found = dirs.map(|d| d.join(&name)).find(|p| p.is_file())?;
    Some(std::path::absolute(&found).unwrap_or(found))
}

/// What to say about a model whose program isn't there.
pub fn missing(config: &Config, runner: Runner) -> String {
    let Some(r) = release(runner) else { return "llama-server isn't installed".into() };
    match setting(config, runner) {
        Some(p) => format!("{}: {} is not a file", r.setting, p.display()),
        None => format!("{} isn't installed; `apps/api-rs/scripts/local-models.sh pull` of this model gets it", r.title),
    }
}

/// Where a program finds its libraries. Those of one are good for the others: not each
/// download brings all of CUDA.
pub fn library_path(config: &Config, program: &Path) -> Option<String> {
    let own = program.parent().map(Path::to_path_buf);
    let ours = own.into_iter().chain(["llama.cpp", PICTURES.folder].iter().map(|f| config.state_dir.join(f))).filter(|d| d.is_dir()).map(|d| std::path::absolute(&d).unwrap_or(d));
    let more = std::env::var_os("LD_LIBRARY_PATH").unwrap_or_default();
    let mut all: Vec<PathBuf> = ours.collect();
    all.dedup();
    all.extend(std::env::split_paths(&more).filter(|p| !p.as_os_str().is_empty()));
    std::env::join_paths(all).ok()?.into_string().ok()
}

fn choose(r: &'static Release, machine: &Machine, system: &str, arch: &str) -> Option<&'static Asset> {
    let has = |prefix: &str| machine.devices.iter().any(|d| d.name.to_ascii_lowercase().starts_with(prefix));
    let kinds: &[&str] = if has("cuda") { &["cuda", "vulkan", ""] } else if has("vulkan") { &["vulkan", ""] } else { &[""] };
    kinds.iter().find_map(|k| r.assets.iter().find(|a| a.system == system && a.arch == arch && a.with == *k))
}

/// The size of the download that `install` would make, if any.
pub fn needs(config: &Config, machine: &Machine, runner: Runner) -> Option<(&'static str, u64)> {
    let r = release(runner)?;
    if find(config, runner).is_some() || setting(config, runner).is_some() {
        return None;
    }
    choose(r, machine, std::env::consts::OS, std::env::consts::ARCH).map(|a| (r.title, a.bytes))
}

/// Installs what a model needs to run besides its own files, unless it is there.
pub async fn install(hub: &Hub, config: &Config, machine: &Machine, record: &Record, progress: &Arc<Progress>) -> Result<(), String> {
    get_program(hub.http(), config, machine, record.kind.runner(), progress).await?;
    if record.family.as_deref().and_then(catalog::family).is_some_and(|f| f.dictionaries) {
        get_words(hub, config, progress).await?;
    }
    Ok(())
}

async fn get_program(http: &reqwest::Client, config: &Config, machine: &Machine, runner: Runner, progress: &Arc<Progress>) -> Result<(), String> {
    let Some(r) = release(runner) else { return Ok(()) };
    if find(config, runner).is_some() {
        return Ok(());
    }
    if setting(config, runner).is_some() {
        return Err(format!("{}.", missing(config, runner)));
    }
    // Two models that need it can be pulled at the same time.
    let _turn = download::turn(config.state_dir.join("tmp").join(format!("{}.lock", r.program)), progress).await?;
    if find(config, runner).is_some() {
        return Ok(());
    }
    let (os, arch) = (std::env::consts::OS, std::env::consts::ARCH);
    let asset = choose(r, machine, os, arch).ok_or_else(|| format!("There is no ready-made {} for {os} on {arch}. Build it yourself and name it in {}.", r.title, r.setting))?;
    if let Some(free) = download::disk_free(&config.state_dir) {
        // It is there twice for a moment.
        let need = asset.bytes * 3 + download::SPARE;
        if need > free {
            return Err(format!("There isn't enough room on the disk for {}: it needs {} and {} are free in {}.", r.title, gb(need), gb(free), config.state_dir.display()));
        }
    }
    tracing::info!("[LocalModels] Installing {} {} ({}).", r.title, r.version, gb(asset.bytes));
    progress.total.fetch_add(asset.bytes, Ordering::Relaxed);
    let archive = config.state_dir.join("download").join(asset.file);
    let url = format!("{}/{}", r.base, asset.file);
    download::fetch(|| http.get(&url), &archive, asset.bytes, Some(asset.sha256), progress).await.map_err(|e| format!("{} was not downloaded from GitHub: {e}.", r.title))?;
    let (new, place) = (config.state_dir.join(format!("{}.new", r.folder)), config.state_dir.join(r.folder));
    let (from, to, program) = (archive.clone(), new.clone(), r.program);
    let unpacked = tokio::task::spawn_blocking(move || unpack(&from, &to, program)).await.map_err(|e| e.to_string())?;
    let home = unpacked.map_err(|e| format!("{} could not be unpacked: {e}", asset.file))?;
    let mut check = tokio::process::Command::new(home.join(r.program));
    check.arg("--version").env("LD_LIBRARY_PATH", library_path(config, &home.join(r.program)).unwrap_or_default()).stdin(std::process::Stdio::null()).kill_on_drop(true);
    let answer = tokio::time::timeout(Duration::from_secs(60), check.output()).await;
    let problem = match answer {
        Ok(Ok(out)) if out.status.success() => None,
        Ok(Ok(out)) => Some(String::from_utf8_lossy(&out.stderr).lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("it ends at once").trim().chars().take(300).collect::<String>()),
        Ok(Err(e)) => Some(e.to_string()),
        Err(_) => Some("it doesn't answer".into()),
    };
    if let Some(why) = problem {
        let _ = std::fs::remove_dir_all(&new);
        let hint = if why.contains("GLIBC") { " It needs a newer Linux, such as Ubuntu 24.04 or Debian 13." } else { "" };
        return Err(format!("{} doesn't start here: {why}.{hint} One that you built yourself can be named in {}.", r.title, r.setting));
    }
    let moved = (|| {
        if place.exists() {
            std::fs::remove_dir_all(&place)?;
        }
        std::fs::rename(&home, &place)?;
        if new.exists() {
            std::fs::remove_dir_all(&new)?;
        }
        std::fs::write(place.join("version.txt"), format!("{}\n{}\n", r.version, asset.file))?;
        std::fs::remove_file(&archive)
    })();
    moved.map_err(|e: io::Error| format!("{} was not put in place: {e}", r.title))
}

/// Unpacks an archive into a new folder and returns the folder that holds the program.
fn unpack(archive: &Path, to: &Path, program: &str) -> io::Result<PathBuf> {
    if to.exists() {
        std::fs::remove_dir_all(to)?;
    }
    std::fs::create_dir_all(to)?;
    if archive.extension().is_some_and(|e| e == "zip") {
        unzip(File::open(archive)?, to)?;
    } else {
        let done = std::process::Command::new("tar").arg("-xzf").arg(archive).arg("-C").arg(to).stdin(std::process::Stdio::null()).output()?;
        if !done.status.success() {
            return Err(io::Error::other(String::from_utf8_lossy(&done.stderr).trim().to_string()));
        }
    }
    let mut folders = vec![to.to_path_buf()];
    while let Some(folder) = folders.pop() {
        if folder.join(program).is_file() {
            return Ok(folder);
        }
        folders.extend(std::fs::read_dir(&folder)?.flatten().map(|e| e.path()).filter(|p| p.is_dir()));
    }
    Err(io::Error::other(format!("there is no {program} in it")))
}

// ---------------------------------------------------------------------------
// Zip files, as far as releases use them
// ---------------------------------------------------------------------------

fn broken(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("the zip file is broken: {why}"))
}

fn unzip(mut zip: impl Read + Seek, to: &Path) -> io::Result<()> {
    const MOST: u64 = 16 << 30;
    let length = zip.seek(SeekFrom::End(0))?;
    // The end record is in the last 64 KB; it says where the list of files is.
    let tail = length.min(65_557);
    zip.seek(SeekFrom::End(-(tail as i64)))?;
    let mut end = Vec::new();
    zip.read_to_end(&mut end)?;
    let at = end.windows(4).rposition(|w| w == [0x50, 0x4b, 5, 6]).ok_or_else(|| broken("no end"))?;
    let u16_at = |b: &[u8], i: usize| b.get(i..i + 2).map(|b| u16::from_le_bytes([b[0], b[1]])).ok_or_else(|| broken("cut off"));
    let u32_at = |b: &[u8], i: usize| b.get(i..i + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).ok_or_else(|| broken("cut off"));
    let (count, size, start) = (u16_at(&end, at + 10)?, u32_at(&end, at + 12)?, u32_at(&end, at + 16)?);
    if start == u32::MAX || u64::from(start) + u64::from(size) > length {
        return Err(broken("the list of files is somewhere else"));
    }
    zip.seek(SeekFrom::Start(start.into()))?;
    let mut list = vec![0u8; size as usize];
    zip.read_exact(&mut list)?;
    let (mut i, mut written) = (0, 0u64);
    for _ in 0..count {
        if u32_at(&list, i)? != 0x0201_4b50 {
            return Err(broken("an entry is wrong"));
        }
        let (method, packed, bytes) = (u16_at(&list, i + 10)?, u32_at(&list, i + 20)?, u32_at(&list, i + 24)?);
        let (name_len, extra, comment) = (u16_at(&list, i + 28)? as usize, u16_at(&list, i + 30)? as usize, u16_at(&list, i + 32)? as usize);
        let (mode, offset) = (u32_at(&list, i + 38)? >> 16, u32_at(&list, i + 42)?);
        let name = list.get(i + 46..i + 46 + name_len).and_then(|n| std::str::from_utf8(n).ok()).ok_or_else(|| broken("a name is wrong"))?.to_string();
        i += 46 + name_len + extra + comment;
        if name.ends_with('/') {
            continue;
        }
        let path = super::store::inside(to, &name).ok_or_else(|| broken("a name leads out of the folder"))?;
        written += u64::from(bytes);
        if written > MOST {
            return Err(broken("it is too large"));
        }
        zip.seek(SeekFrom::Start(offset.into()))?;
        let mut header = [0u8; 30];
        zip.read_exact(&mut header)?;
        let skip = u16_at(&header, 26)? as i64 + u16_at(&header, 28)? as i64;
        zip.seek(SeekFrom::Current(skip))?;
        let data = (&mut zip).take(packed.into());
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        if mode & 0o170_000 == 0o120_000 {
            // A link between the libraries: only to a file beside it.
            let mut target = String::new();
            match method {
                0 => data.take(4096).read_to_string(&mut target)?,
                _ => flate2::read::DeflateDecoder::new(data).take(4096).read_to_string(&mut target)?,
            };
            if target.is_empty() || target.contains('/') || target == ".." {
                return Err(broken("a link leads out of the folder"));
            }
            #[cfg(unix)]
            std::os::unix::fs::symlink(&target, &path)?;
            continue;
        }
        let mut file = File::create(&path)?;
        let limit = u64::from(bytes) + 1;
        let got = match method {
            0 => io::copy(&mut data.take(limit), &mut file)?,
            8 => io::copy(&mut flate2::read::DeflateDecoder::new(io::BufReader::with_capacity(1 << 18, data)).take(limit), &mut file)?,
            _ => return Err(broken("it is packed in a way that isn't known")),
        };
        if got != u64::from(bytes) {
            return Err(broken("a file has another size than announced"));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let runs = mode & 0o111 != 0;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(if runs { 0o755 } else { 0o644 }))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::gpu::Gpu;
    use super::*;
    use std::io::{Cursor, Write};

    /// (name, mode, content, packed?)
    fn zip(files: &[(&str, u32, &[u8], bool)]) -> Vec<u8> {
        let (mut out, mut list) = (Vec::new(), Vec::new());
        for (name, mode, content, pack) in files {
            let data = if *pack {
                let mut e = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::fast());
                e.write_all(content).unwrap();
                e.finish().unwrap()
            } else {
                content.to_vec()
            };
            let offset = out.len() as u32;
            let method = if *pack { 8u16 } else { 0 };
            let common = |v: &mut Vec<u8>| {
                v.extend([20, 0, 0, 0]);
                v.extend(method.to_le_bytes());
                v.extend([0; 8]);
                v.extend((data.len() as u32).to_le_bytes());
                v.extend((content.len() as u32).to_le_bytes());
                v.extend((name.len() as u16).to_le_bytes());
                v.extend([0, 0]);
            };
            out.extend([0x50, 0x4b, 3, 4]);
            common(&mut out);
            out.extend(name.as_bytes());
            out.extend(&data);
            list.extend([0x50, 0x4b, 1, 2, 20, 3]);
            common(&mut list);
            list.extend([0; 6]);
            list.extend((mode << 16).to_le_bytes());
            list.extend(offset.to_le_bytes());
            list.extend(name.as_bytes());
        }
        let start = out.len() as u32;
        out.extend(&list);
        out.extend([0x50, 0x4b, 5, 6, 0, 0, 0, 0]);
        out.extend((files.len() as u16).to_le_bytes());
        out.extend((files.len() as u16).to_le_bytes());
        out.extend((list.len() as u32).to_le_bytes());
        out.extend(start.to_le_bytes());
        out.extend([0, 0]);
        out
    }

    #[test]
    fn zip_files() {
        let t = tempfile::tempdir().unwrap();
        let long = vec![5u8; 200_000];
        let good = zip(&[("bin/run", 0o100_755, &long, true), ("bin/readme.txt", 0o100_644, b"hello", false), ("bin/", 0o040_755, b"", false), ("bin/link", 0o120_777, b"run", false)]);
        unzip(Cursor::new(&good), t.path()).unwrap();
        assert_eq!(std::fs::read(t.path().join("bin/run")).unwrap(), long);
        assert_eq!(std::fs::read(t.path().join("bin/readme.txt")).unwrap(), b"hello");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(t.path().join("bin/run")).unwrap().permissions().mode() & 0o777, 0o755);
            assert_eq!(std::fs::read_link(t.path().join("bin/link")).unwrap(), Path::new("run"));
        }
        for bad in [zip(&[("../x", 0o100_644, b"x", false)]), zip(&[("/etc/x", 0o100_644, b"x", false)]), zip(&[("l", 0o120_777, b"../../etc", false)]), good[..good.len() - 30].to_vec(), b"PK".to_vec()] {
            assert!(unzip(Cursor::new(&bad), &t.path().join("bad")).is_err());
        }
        assert!(!t.path().join("x").exists());
    }

    #[test]
    fn an_archive_is_unpacked() {
        let t = tempfile::tempdir().unwrap();
        let archive = t.path().join("a.zip");
        std::fs::write(&archive, zip(&[("deep/er/sd-server", 0o100_755, b"x", true)])).unwrap();
        assert_eq!(unpack(&archive, &t.path().join("new"), "sd-server").unwrap(), t.path().join("new/deep/er"));
        assert!(unpack(&archive, &t.path().join("new"), "crispasr").is_err());
    }

    #[test]
    fn the_right_build() {
        let machine = |names: &[&str]| Machine { devices: names.iter().map(|n| Gpu { name: n.to_string(), label: String::new(), total: 1, free: 1 }).collect(), ..Machine::default() };
        let pick = |r: &'static Release, names: &[&str], system: &str, arch: &str| choose(r, &machine(names), system, arch).map(|a| a.file);
        assert!(pick(&PICTURES, &["CUDA0", "CUDA1"], "linux", "x86_64").unwrap().contains("cuda12"));
        assert!(pick(&SPEECH, &["CUDA0"], "linux", "x86_64").unwrap().ends_with("-cuda.tar.gz"));
        assert!(pick(&PICTURES, &["Vulkan0"], "linux", "x86_64").unwrap().contains("vulkan"));
        assert_eq!(pick(&SPEECH, &["CPU"], "linux", "x86_64"), Some("crispasr-linux-x86_64.tar.gz"));
        assert!(pick(&PICTURES, &["MTL0"], "macos", "aarch64").unwrap().contains("Darwin"));
        assert_eq!(pick(&PICTURES, &["CPU"], "linux", "aarch64"), None);
        assert!(WORDS.iter().all(|w| w.sha256.len() == 64 && w.url.starts_with("https://")));
        for r in [&PICTURES, &SPEECH] {
            assert!(r.assets.iter().all(|a| a.sha256.len() == 64 && a.bytes > 1 << 20));
        }
    }
}
