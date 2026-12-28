//! Pictures and videos, with stable-diffusion.cpp: turns requests in OpenAI's form into
//! its jobs, with the settings that the model was made for.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use serde_json::{json, Value};

use super::catalog::{Edits, Family};
use super::media::{self, bad, Form};
use super::scheduler::{Fail, Lease, Model};
use super::speech::family;

const ASK_FAST: Duration = Duration::from_millis(100);
const ASK_SLOW: Duration = Duration::from_millis(400);
/// Sides of a picture.
const SMALLEST: u32 = 128;
const LARGEST: u32 = 4096;
/// How many times larger than usual a picture may be.
const MOST_AREA: u64 = 5;
const MOST_FRAMES: u32 = 1_000;

fn the_family(model: &Model) -> Result<&'static Family, Fail> {
    family(model).ok_or_else(|| Fail { status: 500, code: "local_model_failed", message: format!("AnyGPT doesn't know how to run {} any more. Pull it again.", model.id) })
}

fn to_multiple(side: f64, multiple: u32) -> u32 {
    let m = f64::from(multiple);
    ((side / m).round().max(1.0) * m) as u32
}

/// The size to make: as asked, or the usual area in the form of `like`.
fn size(family: &Family, asked: Option<&str>, like: Option<(u32, u32)>) -> Result<(u32, u32), Fail> {
    let multiple = family.multiple.unwrap_or(16);
    let usual = u64::from(family.defaults.width) * u64::from(family.defaults.height);
    let asked = asked.filter(|s| !s.eq_ignore_ascii_case("auto"));
    let (w, h) = match (asked, like) {
        (Some(s), _) => {
            let sides = s.split_once(['x', 'X', '*']).and_then(|(w, h)| Some((w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?)));
            let good = sides.filter(|(w, h)| (SMALLEST..=LARGEST).contains(w) && (SMALLEST..=LARGEST).contains(h));
            let (w, h) = good.ok_or_else(|| bad(format!("size must be WIDTHxHEIGHT with sides from {SMALLEST} to {LARGEST}, like {}x{}.", family.defaults.width, family.defaults.height)))?;
            if u64::from(w) * u64::from(h) > usual * MOST_AREA {
                return Err(bad(format!("{s} is too large for this model. It was made for about {}x{}.", family.defaults.width, family.defaults.height)));
            }
            (f64::from(w), f64::from(h))
        }
        (None, Some((w, h))) => {
            // Extreme strips are brought closer to a form that models know.
            let form = (f64::from(w) / f64::from(h)).clamp(0.33, 3.0);
            let h = (usual as f64 / form).sqrt();
            (h * form, h)
        }
        (None, None) => (family.defaults.width.into(), family.defaults.height.into()),
    };
    Ok((to_multiple(w, multiple), to_multiple(h, multiple)))
}

/// Steps, guidance and the like: the model's own, unless the request says otherwise.
fn sampling(family: &Family, form: &Form) -> Result<Value, Fail> {
    let d = &family.defaults;
    let steps = form.number(&["steps", "num_inference_steps"], 1.0, 100.0)?.map(|n| n as u32);
    let asked = form.number(&["guidance_scale", "cfg_scale", "guidance"], 0.0, 30.0)?;
    let mut out = json!({ "guidance": {} });
    if let Some(n) = steps.or(d.steps) {
        out["sample_steps"] = json!(n);
    }
    // A schedule holds for one number of steps.
    if !d.sigmas.is_empty() && steps.map_or(true, |n| n as usize + 1 == d.sigmas.len()) {
        out["custom_sigmas"] = json!(d.sigmas);
    }
    if let Some(method) = &d.method {
        out["sample_method"] = json!(method);
    }
    if let Some(shift) = d.shift {
        out["flow_shift"] = json!(shift);
    }
    // Models with guidance built in take the number there.
    let (cfg, built_in) = if d.guidance.is_some() { (d.cfg, asked.or(d.guidance)) } else { (asked.or(d.cfg), None) };
    if let Some(cfg) = cfg {
        out["guidance"]["txt_cfg"] = json!(cfg);
    }
    if let Some(g) = built_in {
        out["guidance"]["distilled_guidance"] = json!(g);
    }
    Ok(out)
}

fn seed(form: &Form) -> Result<u64, Fail> {
    Ok(form.number(&["seed"], 0.0, f64::from(i32::MAX))?.map_or_else(|| u64::from(rand::random::<u32>() >> 1), |n| n as u64))
}

fn prompt(form: &Form) -> Result<String, Fail> {
    let text = form.text("prompt").ok_or_else(|| bad("prompt is missing."))?;
    if text.chars().count() > 32_000 {
        return Err(bad("prompt is too long: at most 32000 letters."));
    }
    Ok(text.to_string())
}

/// What a request for pictures comes to.
#[derive(Debug, PartialEq)]
pub struct Pictures {
    body: Value,
    format: &'static str,
    size: (u32, u32),
    as_url: bool,
}

pub fn read_pictures(model: &Model, form: &Form, edit: bool) -> Result<Pictures, Fail> {
    let family = the_family(model)?;
    if form.is_true("stream") {
        return Err(bad("Local models can't send pictures while they are made. Leave stream out."));
    }
    let format = match form.text("output_format").unwrap_or("png") {
        "png" => "png",
        "jpeg" | "jpg" => "jpeg",
        "webp" => "webp",
        other => return Err(bad(format!("output_format {other} isn't available. Use png, jpeg or webp."))),
    };
    let given = if edit { form.pictures(&["image", "images"])? } else { Vec::new() };
    let (w, h) = size(family, form.text("size"), given.first().and_then(|p| media::picture_size(p)))?;
    let mut body = json!({
        "prompt": prompt(form)?,
        "negative_prompt": form.text("negative_prompt").unwrap_or(""),
        "width": w,
        "height": h,
        "batch_count": form.number(&["n"], 1.0, 8.0)?.unwrap_or(1.0) as u32,
        "seed": seed(form)?,
        "sample_params": sampling(family, form)?,
        "output_format": format,
        "output_compression": form.number(&["output_compression"], 0.0, 100.0)?.map_or(100, |n| n as u32),
        "embed_image_metadata": false,
    });
    if edit {
        let Some(first) = given.first() else { return Err(bad("image is missing: the picture to change.")) };
        let mask = form.pictures(&["mask"])?.into_iter().next();
        match (family.edits, mask) {
            (None, _) => return Err(bad(format!("{} only makes new pictures. It can't change one.", model.id))),
            (Some(Edits::Reference), Some(_)) => return Err(bad(format!("{} follows instructions about the whole picture and takes no mask.", model.id))),
            (Some(Edits::Reference), None) => body["ref_images"] = given.iter().map(|p| json!(media::base64(p))).collect(),
            (Some(Edits::Start), mask) => {
                if given.len() > 1 {
                    return Err(bad(format!("{} can change one picture at a time.", model.id)));
                }
                body["init_image"] = json!(media::base64(first));
                // With a mask the marked part is made anew.
                let usual = if mask.is_some() { 1.0 } else { 0.75 };
                body["strength"] = json!(form.number(&["strength"], 0.0, 1.0)?.unwrap_or(usual));
                if let Some(mask) = mask {
                    body["mask_image"] = json!(media::base64(&mask_from(&mask).unwrap_or(mask)));
                }
            }
        }
    }
    Ok(Pictures { body, format, size: (w, h), as_url: form.text("response_format") == Some("url") })
}

pub async fn make(http: &reqwest::Client, model: &Model, lease: Lease, wish: &Pictures) -> Result<Value, Fail> {
    let result = run(http, model, Arc::new(lease), "img_gen", &wish.body, &|_| {}).await?;
    let made: Vec<&str> = result["images"].as_array().into_iter().flatten().filter_map(|i| i["b64_json"].as_str()).collect();
    if made.is_empty() {
        return Err(media::refused(&model.id, 502, b"it made no picture"));
    }
    let one = |b64: &str| if wish.as_url { json!({ "url": format!("data:image/{};base64,{b64}", wish.format) }) } else { json!({ "b64_json": b64, "mime_type": format!("image/{}", wish.format) }) };
    Ok(json!({
        "created": chrono::Utc::now().timestamp(),
        "data": made.into_iter().map(one).collect::<Vec<_>>(),
        "output_format": wish.format,
        "size": format!("{}x{}", wish.size.0, wish.size.1),
    }))
}

/// What a request for a video comes to.
#[derive(Debug, Clone, PartialEq)]
pub struct Video {
    body: Value,
    pub size: (u32, u32),
    pub seconds: f64,
    pub prompt: String,
}

pub fn read_video(model: &Model, form: &Form) -> Result<Video, Fail> {
    let family = the_family(model)?;
    let d = &family.defaults;
    let given = form.pictures(&["input_reference", "image", "image_url"])?;
    if given.len() > 1 {
        return Err(bad("A video starts from one picture at most."));
    }
    if family.needs_picture && given.is_empty() {
        return Err(bad(format!("{} starts from a picture. Send it as input_reference.", model.id)));
    }
    if family.edits.is_none() && !given.is_empty() {
        return Err(bad(format!("{} makes videos from words alone. Leave input_reference out.", model.id)));
    }
    let (w, h) = size(family, form.text("size").or_else(|| form.text("resolution")).filter(|s| s.contains(['x', 'X', '*'])), given.first().and_then(|p| media::picture_size(p)))?;
    let fps = d.fps.max(1);
    let frames = match (form.number(&["frames", "num_frames"], 1.0, MOST_FRAMES.into())?, form.number(&["seconds", "duration"], 0.1, 60.0)?) {
        (Some(n), _) => n,
        (None, Some(s)) => s * f64::from(fps),
        (None, None) => d.frames.into(),
    };
    let (step, offset) = family.frames.unwrap_or((1, 0));
    let frames = to_multiple((frames - f64::from(offset)).max(1.0), step) + offset;
    let prompt = prompt(form)?;
    let mut body = json!({
        "prompt": prompt,
        "negative_prompt": form.text("negative_prompt").unwrap_or(""),
        "width": w,
        "height": h,
        "seed": seed(form)?,
        "sample_params": sampling(family, form)?,
        "video_frames": frames,
        "fps": fps,
        "output_format": "webm",
    });
    if let Some(p) = given.first() {
        body["init_image"] = json!(media::base64(p));
    }
    let seconds = (f64::from(frames) / f64::from(fps) * 100.0).round() / 100.0;
    Ok(Video { body, size: (w, h), seconds, prompt })
}

pub async fn film(http: &reqwest::Client, model: &Model, lease: Lease, wish: &Video, seen: &(dyn Fn(f64) + Send + Sync)) -> Result<(Bytes, String), Fail> {
    let result = run(http, model, Arc::new(lease), "vid_gen", &wish.body, seen).await?;
    let video = result["b64_json"].as_str().and_then(media::from_base64).filter(|b| !b.is_empty());
    let video = video.ok_or_else(|| media::refused(&model.id, 502, b"it made no video"))?;
    Ok((video, result["mime_type"].as_str().filter(|m| m.starts_with("video/")).unwrap_or("video/webm").to_string()))
}

/// Ends a job that nobody waits for any more, and only then lets go of the model.
struct Job {
    http: reqwest::Client,
    lease: Arc<Lease>,
    id: String,
    over: bool,
}

impl Drop for Job {
    fn drop(&mut self) {
        if self.over {
            return;
        }
        let (http, lease, id) = (self.http.clone(), self.lease.clone(), self.id.clone());
        tokio::spawn(async move {
            let base = format!("{}/sdcpp/v1/jobs/{id}", lease.url);
            let _ = http.post(format!("{base}/cancel")).bearer_auth(&lease.key).timeout(Duration::from_secs(5)).send().await;
            // It ends with the step it is at.
            for _ in 0..240 {
                let Ok(answer) = http.get(&base).bearer_auth(&lease.key).timeout(Duration::from_secs(5)).send().await else { return };
                let state = answer.json::<Value>().await.unwrap_or_default();
                if !matches!(state["status"].as_str(), Some("queued" | "generating")) {
                    return;
                }
                tokio::time::sleep(ASK_SLOW).await;
            }
        });
    }
}

/// How much of a job is done, from 0 to 1. The steps in the middle are most of it.
fn done(state: &Value) -> f64 {
    let p = &state["progress"];
    let part = |a: &Value, b: &Value| a.as_f64().zip(b.as_f64()).filter(|(_, b)| *b > 0.0).map_or(0.0, |(a, b)| (a / b).clamp(0.0, 1.0));
    match p["stage"].as_str().unwrap_or("") {
        s if s.contains("sampl") || s.contains("denois") || s.contains("diffus") => 0.05 + 0.85 * part(&p["completed"], &p["total"]),
        s if s.contains("decod") || s.contains("vae") || s.contains("encod") && s.contains("video") => 0.92,
        _ => 0.02,
    }
}

async fn run(http: &reqwest::Client, model: &Model, lease: Arc<Lease>, what: &str, body: &Value, seen: &(dyn Fn(f64) + Send + Sync)) -> Result<Value, Fail> {
    let base = format!("{}/sdcpp/v1", lease.url);
    let ask = |request: reqwest::RequestBuilder| {
        let request = request.bearer_auth(&lease.key);
        let lease = &lease;
        async move {
            let answer = match request.send().await {
                Ok(answer) => answer,
                Err(e) => return Err(media::lost(lease, &model.id, e).await),
            };
            let status = answer.status().as_u16();
            match answer.bytes().await {
                Ok(b) if (200..300).contains(&status) => serde_json::from_slice::<Value>(&b).map_err(|_| media::refused(&model.id, 502, &b)),
                Ok(b) => Err(media::refused(&model.id, status, &b)),
                Err(e) => Err(media::lost(lease, &model.id, e).await),
            }
        }
    };
    let started = ask(http.post(format!("{base}/{what}")).json(body)).await?;
    let id = started["id"].as_str().filter(|id| id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))).unwrap_or("").to_string();
    if id.is_empty() {
        return Err(media::refused(&model.id, 502, b"it gave no number for the job"));
    }
    let mut job = Job { http: http.clone(), lease: lease.clone(), id: id.clone(), over: false };
    let begin = tokio::time::Instant::now();
    loop {
        tokio::time::sleep(if begin.elapsed() < Duration::from_secs(10) { ASK_FAST } else { ASK_SLOW }).await;
        let mut state = ask(http.get(format!("{base}/jobs/{id}"))).await?;
        match state["status"].as_str() {
            Some("completed") => {
                job.over = true;
                return Ok(state["result"].take());
            }
            Some("queued") => {}
            Some("generating") => seen(done(&state)),
            _ => {
                job.over = true;
                return Err(media::refused(&model.id, 502, state["error"].to_string().as_bytes()));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Masks
// ---------------------------------------------------------------------------

/// OpenAI marks what to change by making it transparent, stable-diffusion.cpp by making
/// it white. `None`: the picture has no transparency, so it is taken to be of the second
/// kind already.
fn mask_from(png: &[u8]) -> Option<Bytes> {
    use std::io::{Read, Write};
    let (w, h) = media::picture_size(png)?;
    if !png.starts_with(&[0x89, b'P', b'N', b'G']) || u64::from(w) * u64::from(h) > 1 << 26 {
        return None;
    }
    let (depth, color, interlaced) = (*png.get(24)?, *png.get(25)?, *png.get(28)?);
    let channels = match (depth, color, interlaced) {
        (8, 6, 0) => 4,
        (8, 4, 0) => 2,
        _ => return None,
    };
    let (mut packed, mut i) = (Vec::new(), 8);
    while let Some(head) = png.get(i..i + 8) {
        let n = u32::from_be_bytes(head[..4].try_into().ok()?) as usize;
        if &head[4..] == b"IDAT" {
            packed.extend_from_slice(png.get(i + 8..i + 8 + n)?);
        }
        i = i.checked_add(n)?.checked_add(12)?;
    }
    let (w, h) = (w as usize, h as usize);
    let row = w * channels;
    let mut raw = Vec::new();
    let all = ((row + 1) * h) as u64;
    flate2::read::ZlibDecoder::new(packed.as_slice()).take(all).read_to_end(&mut raw).ok()?;
    if raw.len() as u64 != all {
        return None;
    }
    let mut last = vec![0u8; row];
    let mut out = Vec::with_capacity((w + 1) * h);
    for line in raw.chunks_exact_mut(row + 1) {
        let (filter, line) = line.split_first_mut()?;
        for x in 0..row {
            let left = if x >= channels { line[x - channels] } else { 0 };
            let (up, corner) = (last[x], if x >= channels { last[x - channels] } else { 0 });
            let guess = match filter {
                0 => 0,
                1 => left,
                2 => up,
                3 => ((u16::from(left) + u16::from(up)) / 2) as u8,
                4 => {
                    let (a, b, c) = (i16::from(left), i16::from(up), i16::from(corner));
                    let p = a + b - c;
                    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
                    if pa <= pb && pa <= pc { left } else if pb <= pc { up } else { corner }
                }
                _ => return None,
            };
            line[x] = line[x].wrapping_add(guess);
        }
        out.push(0);
        out.extend(line.chunks_exact(channels).map(|p| 255 - p[channels - 1]));
        last.copy_from_slice(line);
    }
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    z.write_all(&out).ok()?;
    let mut head = Vec::from((w as u32).to_be_bytes());
    head.extend((h as u32).to_be_bytes());
    head.extend([8, 0, 0, 0, 0]);
    let mut made = png[..8].to_vec();
    for (name, data) in [(b"IHDR", head), (b"IDAT", z.finish().ok()?), (b"IEND", Vec::new())] {
        made.extend((data.len() as u32).to_be_bytes());
        let mut sum = flate2::Crc::new();
        sum.update(name);
        sum.update(&data);
        made.extend(name);
        made.extend(data);
        made.extend(sum.sum().to_be_bytes());
    }
    Some(made.into())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::catalog;
    use super::super::discover::Found;
    use super::super::store::{Part, Record};
    use super::*;

    fn model(family: &str) -> Model {
        let kind = catalog::family(family).unwrap().kind;
        let part = Part { role: "model".into(), file: "o/r/m.gguf".into(), bytes: 1, sha256: None, from: "x".into() };
        let record = Record { id: "m".into(), kind, family: Some(family.into()), source: "s".into(), license: None, pulled: 1, parts: vec![part] };
        let found = Found { id: "local/m".into(), path: "/m".into(), files: Vec::new(), projector: None, bytes: 1, modified_ms: 1, info: Default::default(), problem: None, record: Some(Arc::new(record)) };
        Model { id: "local/m".into(), found, settings: Default::default(), args: Vec::new(), context: 1 }
    }
    fn form(v: Value) -> Form {
        Form { fields: v.as_object().cloned().unwrap_or_default(), files: Vec::new() }
    }
    /// A PNG of one color type 6 row per entry, all rows without a filter.
    fn png(w: u32, h: u32, pixels: &[u8]) -> Vec<u8> {
        use std::io::Write;
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
        for row in pixels.chunks_exact(w as usize * 4) {
            z.write_all(&[0]).unwrap();
            z.write_all(row).unwrap();
        }
        let data = z.finish().unwrap();
        let mut out = vec![0x89, b'P', b'N', b'G', 13, 10, 26, 10, 0, 0, 0, 13];
        out.extend(b"IHDR");
        out.extend(w.to_be_bytes());
        out.extend(h.to_be_bytes());
        out.extend([8, 6, 0, 0, 0, 0, 0, 0, 0]);
        out.extend((data.len() as u32).to_be_bytes());
        out.extend(b"IDAT");
        out.extend(data);
        out.extend([0; 16]);
        out
    }

    #[test]
    fn the_size() {
        let f = catalog::family("z-image-turbo").unwrap();
        assert_eq!(size(f, None, None).unwrap(), (1024, 1024));
        assert_eq!(size(f, Some("auto"), None).unwrap(), (1024, 1024));
        assert_eq!(size(f, Some("1536x1000"), None).unwrap(), (1536, 1008));
        // A picture that is changed keeps its form.
        let (w, h) = size(f, None, Some((4000, 3000))).unwrap();
        assert!((f64::from(w) / f64::from(h) - 4.0 / 3.0).abs() < 0.03 && w % 16 == 0 && h % 16 == 0, "{w}x{h}");
        for wrong in ["big", "0x5", "64x64", "4096x4096", "1024"] {
            assert_eq!(size(f, Some(wrong), None).unwrap_err().status, 400, "{wrong}");
        }
    }

    #[test]
    fn every_family_can_be_asked() {
        for f in catalog::all() {
            let m = model(&f.name);
            match f.kind {
                super::super::store::Kind::Image => {
                    let p = read_pictures(&m, &form(json!({ "prompt": "a cat", "n": 2 })), false).unwrap();
                    assert_eq!((p.body["width"].as_u64(), p.body["batch_count"].as_u64()), (Some(f.defaults.width.into()), Some(2)), "{}", f.name);
                }
                super::super::store::Kind::Video => {
                    let mut wish = form(json!({ "prompt": "a cat", "seconds": "2" }));
                    if f.needs_picture {
                        assert!(read_video(&m, &wish).is_err());
                        wish.files.push(("input_reference".into(), png(16, 9, &[0; 16 * 9 * 4]).into()));
                    }
                    let v = read_video(&m, &wish).unwrap();
                    let (step, offset) = f.frames.unwrap();
                    let frames = v.body["video_frames"].as_u64().unwrap() as u32;
                    assert!(frames % step == offset % step && (v.seconds - 2.0).abs() < 0.3, "{} {frames} {}", f.name, v.seconds);
                }
                _ => {}
            }
        }
    }

    #[test]
    fn settings_of_the_model_and_the_request() {
        let of = |family: &str, v: Value| read_pictures(&model(family), &form(v), false).unwrap().body["sample_params"].clone();
        let s = of("flux1-dev", json!({ "prompt": "x", "guidance_scale": 5, "steps": 30 }));
        assert_eq!((s["guidance"]["txt_cfg"].as_f64(), s["guidance"]["distilled_guidance"].as_f64(), s["sample_steps"].as_u64()), (Some(1.0), Some(5.0), Some(30)));
        let s = of("sdxl", json!({ "prompt": "x", "guidance_scale": 5.5 }));
        assert_eq!((s["guidance"]["txt_cfg"].as_f64(), s["guidance"].get("distilled_guidance")), (Some(5.5), None));
        assert!(of("qwen-image-2.1-turbo", json!({ "prompt": "x" })).get("custom_sigmas").is_some());
        assert!(of("qwen-image-2.1-turbo", json!({ "prompt": "x", "steps": 4 })).get("custom_sigmas").is_none());
    }

    #[test]
    fn edits() {
        let picture = Bytes::from(png(8, 4, &[9; 8 * 4 * 4]));
        let wish = |family: &str, files: &[(&str, &Bytes)]| {
            let mut f = form(json!({ "prompt": "blue" }));
            f.files = files.iter().map(|(n, b)| (n.to_string(), (*b).clone())).collect();
            read_pictures(&model(family), &f, true)
        };
        let start = wish("sdxl", &[("image", &picture)]).unwrap();
        assert!(start.body["init_image"].is_string() && start.body["strength"] == 0.75 && start.size.0 > start.size.1);
        let reference = wish("flux2-klein-4b", &[("image[]", &picture), ("image[]", &picture)]).unwrap();
        assert_eq!(reference.body["ref_images"].as_array().map(Vec::len), Some(2));
        assert_eq!(wish("sdxl", &[("image", &picture), ("mask", &picture)]).unwrap().body["strength"], 1.0);
        assert!(wish("sdxl", &[]).is_err() && wish("sdxl", &[("image", &picture), ("image", &picture)]).is_err());
        assert!(wish("flux2-klein-4b", &[("image", &picture), ("mask", &picture)]).is_err());
    }

    #[test]
    fn transparent_becomes_white() {
        // The left half is see-through.
        let pixels: Vec<u8> = (0..4 * 2).flat_map(|i| [1, 2, 3, if i % 4 < 2 { 0 } else { 255 }]).collect();
        let mask = mask_from(&png(4, 2, &pixels)).unwrap();
        assert_eq!((media::picture_size(&mask), mask[25]), (Some((4, 2)), 0));
        let n = u32::from_be_bytes(mask[33..37].try_into().unwrap()) as usize;
        let mut raw = Vec::new();
        std::io::Read::read_to_end(&mut flate2::read::ZlibDecoder::new(&mask[41..41 + n]), &mut raw).unwrap();
        assert_eq!(raw, [0, 255, 255, 0, 0, 0, 255, 255, 0, 0]);
        assert!(mask_from(b"nothing").is_none());
        assert!(mask_from(&png(4, 2, &pixels)[..60]).is_none());
    }

    #[test]
    fn progress() {
        assert!(done(&json!({ "progress": { "stage": "sampling", "completed": 5, "total": 10 } })) > 0.4);
        assert!(done(&json!({ "progress": null })) < 0.1);
    }
}
