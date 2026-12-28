//! Speech to text and text to speech, with CrispASR.

use bytes::Bytes;
use reqwest::multipart;
use serde_json::{json, Value};

use super::catalog::{self, Family};
use super::media::{bad, lost, refused, Form};
use super::scheduler::{Fail, Lease, Model};

/// Voices of OpenAI's models. Clients that name one of these get the model's usual voice.
const OPENAI_VOICES: &[&str] = &["alloy", "ash", "ballad", "coral", "echo", "fable", "marin", "cedar", "nova", "onyx", "sage", "shimmer", "verse", "default"];
const LONGEST_INPUT: usize = 20_000;

/// An answer that isn't JSON made here.
pub struct Answer {
    pub content_type: String,
    pub body: Bytes,
}

pub fn family(model: &Model) -> Option<&'static Family> {
    model.found.record.as_ref().and_then(|r| r.family.as_deref()).and_then(catalog::family)
}

/// The voices of a model, as clients name them.
pub fn voices(model: &Model) -> Vec<String> {
    let Some(family) = family(model) else { return Vec::new() };
    let Some(prefix) = &family.voice_files else { return family.voices.clone() };
    let files = model.found.record.iter().flat_map(|r| &r.parts).filter(|p| p.role == "voice");
    let mut names: Vec<String> = files.filter_map(|p| p.file.rsplit('/').next()?.strip_prefix(prefix.as_str())?.strip_suffix(".gguf").map(str::to_string)).collect();
    names.sort();
    names
}

/// The voice to use, as the speech program names it. `None`: the model has only one.
fn voice(model: &Model, wanted: Option<&str>) -> Result<Option<String>, Fail> {
    let (family, all) = (family(model), voices(model));
    if all.is_empty() {
        return Ok(None);
    }
    let usual = || family.and_then(|f| f.voice.clone()).filter(|v| all.contains(v)).unwrap_or_else(|| all[0].clone());
    let name = match wanted {
        None => usual(),
        Some(w) => match all.iter().find(|v| v.eq_ignore_ascii_case(w)) {
            Some(v) => v.clone(),
            None if OPENAI_VOICES.contains(&w.to_ascii_lowercase().as_str()) => usual(),
            None => return Err(bad(format!("{} has no voice {w}. Its voices: {}.", model.id, all.join(", ")))),
        },
    };
    Ok(Some(match family.and_then(|f| f.voice_files.as_deref()) {
        Some(prefix) => format!("{prefix}{name}"),
        None => name,
    }))
}

/// Kokoro's voices say in their names what they speak.
fn language_of(voice: &str) -> Option<&'static str> {
    let name = voice.strip_prefix("kokoro-voice-")?;
    let mut letters = name.chars();
    let (first, second, third) = (letters.next()?, letters.next()?, letters.next()?);
    if third != '_' || !matches!(second, 'f' | 'm') {
        return None;
    }
    Some(match first {
        'e' => "es",
        'f' => "fr",
        'd' => "de",
        'i' => "it",
        'p' => "pt-br",
        'h' => "hi",
        'j' => "ja",
        'z' => "cmn",
        'b' => "en-gb",
        _ => return None,
    })
}

/// The request for the speech program.
fn speak_body(model: &Model, form: &Form) -> Result<(Value, &'static str), Fail> {
    let input = form.fields.get("input").and_then(Value::as_str).filter(|s| !s.trim().is_empty()).ok_or_else(|| bad("input is missing: the text to speak."))?;
    if input.chars().count() > LONGEST_INPUT {
        return Err(bad(format!("input is too long: at most {LONGEST_INPUT} letters.")));
    }
    let wanted = form.text("voice").or_else(|| form.fields.get("voice")?.get("id")?.as_str());
    let (format, content_type) = match form.text("response_format").unwrap_or("mp3") {
        "mp3" => ("mp3", "audio/mpeg"),
        "wav" => ("wav", "audio/wav"),
        "opus" => ("opus", "audio/ogg"),
        "aac" => ("aac", "audio/aac"),
        "pcm" => ("pcm", "audio/pcm"),
        other => return Err(bad(format!("response_format {other} isn't available here. Use mp3, wav, opus, aac or pcm."))),
    };
    if form.text("stream_format") == Some("sse") {
        return Err(bad("stream_format sse isn't available for local models. Leave it out to get the audio itself."));
    }
    let mut body = json!({ "input": input, "response_format": format });
    if let Some(speed) = form.number(&["speed"], 0.25, 4.0)? {
        body["speed"] = json!(speed);
    }
    if let Some(seed) = form.number(&["seed"], 0.0, f64::from(u32::MAX))? {
        body["seed"] = json!(seed as u64);
    }
    if let Some(instructions) = form.text("instructions") {
        body["instructions"] = json!(instructions);
    }
    let voice = voice(model, wanted)?;
    let language = form.text("language").or_else(|| voice.as_deref().and_then(language_of)).or_else(|| family(model)?.language.as_deref());
    if let Some(language) = language {
        body["language"] = json!(language);
    }
    if let Some(voice) = voice {
        body["voice"] = json!(voice);
    }
    Ok((body, content_type))
}

pub fn check_speak(model: &Model, form: &Form) -> Result<(), Fail> {
    speak_body(model, form).map(drop)
}

pub async fn speak(http: &reqwest::Client, model: &Model, lease: &Lease, form: &Form) -> Result<Answer, Fail> {
    let (body, content_type) = speak_body(model, form)?;
    let request = http.post(format!("{}/v1/audio/speech", lease.url)).json(&body);
    let mut answer = ask(request, model, lease).await?;
    if answer.body.is_empty() || answer.content_type.contains("json") {
        return Err(refused(&model.id, 502, &answer.body));
    }
    answer.content_type = content_type.into();
    Ok(answer)
}

async fn ask(request: reqwest::RequestBuilder, model: &Model, lease: &Lease) -> Result<Answer, Fail> {
    let answer = match request.bearer_auth(&lease.key).send().await {
        Ok(answer) => answer,
        Err(e) => return Err(lost(lease, &model.id, e).await),
    };
    let status = answer.status().as_u16();
    let content_type = answer.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("application/octet-stream").to_string();
    let body = match answer.bytes().await {
        Ok(body) => body,
        Err(e) => return Err(lost(lease, &model.id, e).await),
    };
    if !(200..300).contains(&status) {
        return Err(refused(&model.id, status, &body));
    }
    Ok(Answer { content_type, body })
}

/// The file and the settings that go to the speech program.
fn listen_fields(form: &Form) -> Result<(Bytes, Vec<(&'static str, String)>), Fail> {
    let file = form.files.iter().find(|(name, _)| name == "file").map(|(_, b)| b.clone()).filter(|b| !b.is_empty());
    let file = file.ok_or_else(|| bad("file is missing: the recording, as a form field."))?;
    let format = form.text("response_format").unwrap_or("json");
    if !matches!(format, "json" | "text" | "srt" | "verbose_json" | "vtt") {
        return Err(bad(format!("response_format {format} isn't available here. Use json, text, srt, verbose_json or vtt.")));
    }
    let mut fields = vec![("response_format", format.to_string())];
    for name in ["language", "prompt"] {
        if let Some(v) = form.text(name) {
            fields.push((name, v.to_string()));
        }
    }
    if let Some(t) = form.number(&["temperature"], 0.0, 1.0)? {
        fields.push(("temperature", t.to_string()));
    }
    for name in ["timestamp_granularities[]", "timestamp_granularities"] {
        if let Some(v) = form.text(name) {
            fields.push(("timestamp_granularities[]", v.to_string()));
            break;
        }
    }
    Ok((file, fields))
}

pub fn check_listen(form: &Form) -> Result<(), Fail> {
    listen_fields(form).map(drop)
}

pub async fn listen(http: &reqwest::Client, model: &Model, lease: &Lease, form: &Form) -> Result<Answer, Fail> {
    let (file, fields) = listen_fields(form)?;
    // The name says nothing; the program looks at the content.
    let mut parts = multipart::Form::new().part("file", multipart::Part::stream(file).file_name("audio")).text("model", "local");
    for (name, value) in fields {
        parts = parts.text(name, value);
    }
    ask(http.post(format!("{}/v1/audio/transcriptions", lease.url)).multipart(parts), model, lease).await
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::discover::Found;
    use super::super::store::{Kind, Part, Record};
    use super::*;

    fn model(family: &str, voices: &[&str]) -> Model {
        let part = |role: &str, file: String| Part { role: role.into(), file, bytes: 1, sha256: None, from: "x".into() };
        let mut parts = vec![part("model", "o/r/m.gguf".into())];
        parts.extend(voices.iter().map(|v| part("voice", format!("o/v/{v}.gguf"))));
        let record = Record { id: "m".into(), kind: Kind::Speech, family: Some(family.into()), source: "s".into(), license: None, pulled: 1, parts };
        let found = Found { id: "local/m".into(), path: "/m".into(), files: Vec::new(), projector: None, bytes: 1, modified_ms: 1, info: Default::default(), problem: None, record: Some(Arc::new(record)) };
        Model { id: "local/m".into(), found, settings: Default::default(), args: Vec::new(), context: 1 }
    }
    fn form(v: Value) -> Form {
        Form { fields: v.as_object().cloned().unwrap_or_default(), files: Vec::new() }
    }

    #[test]
    fn voices_have_names() {
        let kokoro = model("kokoro", &["kokoro-voice-ff_siwis", "kokoro-voice-af_heart"]);
        assert_eq!(voices(&kokoro), ["af_heart", "ff_siwis"]);
        let body = |m: &Model, v: Value| speak_body(m, &form(v)).map(|(b, _)| b);
        let b = body(&kokoro, json!({ "input": "Hi", "voice": "alloy" })).unwrap();
        assert_eq!((b["voice"].as_str(), b["response_format"].as_str(), b.get("language")), (Some("kokoro-voice-af_heart"), Some("mp3"), None));
        let b = body(&kokoro, json!({ "input": "Salut", "voice": { "id": "FF_siwis" }, "speed": "1.5" })).unwrap();
        assert_eq!((b["voice"].as_str(), b["language"].as_str(), b["speed"].as_f64()), (Some("kokoro-voice-ff_siwis"), Some("fr"), Some(1.5)));
        // A voice is a name, never a path.
        for v in ["nobody", "/etc/passwd", "../x"] {
            let e = body(&kokoro, json!({ "input": "Hi", "voice": v })).unwrap_err();
            assert!(e.status == 400 && e.message.contains("af_heart, ff_siwis"), "{e:?}");
        }
        let b = body(&model("supertonic", &[]), json!({ "input": "Hi", "voice": "m3" })).unwrap();
        assert_eq!((b["voice"].as_str(), b["language"].as_str()), (Some("M3"), Some("na")));
        assert_eq!(body(&model("supertonic", &[]), json!({ "input": "Salut", "language": "fr" })).unwrap()["language"], "fr");
        assert_eq!(body(&model("chatterbox", &[]), json!({ "input": "Hi", "voice": "anyone" })).unwrap().get("voice"), None);
    }

    #[test]
    fn mistakes_are_told_before_a_model_moves() {
        let m = model("supertonic", &[]);
        for wrong in [json!({}), json!({ "input": " " }), json!({ "input": "x", "response_format": "flac" }), json!({ "input": "x", "speed": 9 }), json!({ "input": "x", "stream_format": "sse" }), json!({ "input": "x".repeat(20_001) })] {
            assert_eq!(check_speak(&m, &form(wrong)).unwrap_err().status, 400);
        }
        assert!(check_listen(&form(json!({}))).is_err());
        let mut f = form(json!({ "response_format": "verbose_json", "language": "en", "timestamp_granularities[]": "word", "temperature": "0" }));
        f.files.push(("file".into(), Bytes::from_static(b"RIFF")));
        assert_eq!(listen_fields(&f).unwrap().1.len(), 4);
        f.fields.insert("response_format".into(), json!("diarized_json"));
        assert!(check_listen(&f).is_err());
    }
}
