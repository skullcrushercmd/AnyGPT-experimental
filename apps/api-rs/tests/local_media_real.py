#!/usr/bin/env python3
"""Pulls real models of every kind through the real gateway, and uses them.

    python3 apps/api-rs/tests/local_media_real.py <anygpt-api program> plans|text|pictures|speech|video ... [--out FOLDER]

Everything comes from Hugging Face and Ollama's library, the way an admin would get it:
`POST /api/admin/local-models/pull`. Needs Python only, and `llama-server`.
"""

import base64
import json
import os
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from local_models_real import ADMIN, USER, Gateway, picture  # noqa: E402

LINE = "The quick brown fox jumps over the lazy dog."


def plain(text):
    return "".join(c for c in text.lower() if c.isalnum() or c == " ").split()


class Lab:
    def __init__(self, g, out):
        self.g, self.out = g, out

    def admin(self, page, body=None):
        while True:
            status, v = self.g.call(f"/api/admin/local-models/{page}", body, ADMIN)
            if status != 429:
                return status, v
            # Admins may ask ten times a second.
            time.sleep(0.5)

    def raw(self, path, data=None, kind="application/json", method=None):
        request = urllib.request.Request(f"http://127.0.0.1:{self.g.port}{path}", data, {"Authorization": f"Bearer {USER}", "Content-Type": kind}, method=method)
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=1800) as r:
                return r.status, r.headers.get("Content-Type"), r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers.get("Content-Type"), e.read()

    def form(self, path, fields, files):
        edge = uuid.uuid4().hex
        parts = [f'--{edge}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items()]
        parts += [f'--{edge}\r\nContent-Disposition: form-data; name="{k}"; filename="{n}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode() + b + b"\r\n" for k, (n, b) in files.items()]
        return self.raw(path, b"".join(parts) + f"--{edge}--\r\n".encode(), f"multipart/form-data; boundary={edge}")

    def keep(self, name, data):
        if self.out:
            os.makedirs(self.out, exist_ok=True)
            with open(os.path.join(self.out, name), "wb") as f:
                f.write(data)

    def pull(self, what, name=None):
        begin = time.monotonic()
        status, v = self.admin("pull", {"model": what, **({"name": name} if name else {})})
        assert status == 200, (what, status, v)
        while True:
            this = next(p for p in self.admin("pulls")[1]["pulls"] if p["pull"] == v["pull"])
            assert this["state"] in ("downloading", "done"), this
            if this["state"] == "done":
                break
            time.sleep(0.5)
        listed = {m["id"]: m for m in self.g.call("/v1/models")[1]["data"]}
        assert v["model"] in listed, (v["model"], self.g.call("/api/admin/local-models", key=ADMIN))
        print(f"{what}: pulled as {v['model']}, {this['bytes'] / 1e9:.2f} GB in {time.monotonic() - begin:.0f} s, {', '.join(listed[v['model']]['capabilities'])}", flush=True)
        return v["model"]


def plans(lab):
    """Every name of the catalog leads to files that are really there."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "local_models", "catalog.json")) as f:
        names = [m["name"] for m in json.load(f)["families"]]
    others = ["unsloth/Qwen3-8B-GGUF", "unsloth/Qwen3-8B-GGUF:Q5_K_M", "Qwen/Qwen3-8B", "https://huggingface.co/unsloth/gemma-3-4b-it-GGUF", "ggml-org/SmolVLM-256M-Instruct-GGUF",
              "llama3.2:3b", "black-forest-labs/FLUX.1-schnell", "openai/whisper-small", "Tongyi-MAI/Z-Image-Turbo", "stabilityai/sdxl-turbo"]
    wrong = []
    for name in names + others:
        status, v = lab.admin("pull", {"model": name, "plan": True})
        if status != 200:
            wrong.append((name, v))
            print(f"{name}: {v}")
            continue
        p = v["plan"]
        print(f"{name}: {p['id']} ({p['kind']}, {p['version']}), {p['bytes'] / 1e9:.1f} GB, license {p['license']}\n    " + "\n    ".join(f"{f['role']}: {f['from']} {f['bytes'] / 1e9:.2f}" for f in p["files"]) + "".join(f"\n    note: {n}" for n in p["notes"]), flush=True)
    for words, kind in (("qwen3 8b", "text"), ("flux", "image"), ("whisper", "transcription"), ("kokoro", "speech"), ("wan", "video")):
        status, v = lab.admin(f"search?q={urllib.request.quote(words)}&kind={kind}")
        assert status == 200 and any(m["runs"] for m in v["models"]), (words, status, v)
        print(f"search {words!r} ({kind}):", ", ".join(m["id"] + ("" if m["runs"] else " (doesn't run)") for m in v["models"][:12]))
    status, v = lab.admin("pull", {"model": "black-forest-labs/FLUX.1-dev", "plan": True})
    print("A gated repository:", status, str(v)[:300])
    status, v = lab.admin("pull", {"model": "nobody-at-all-12345/nothing", "plan": True})
    assert status == 422 and "HF_TOKEN" in str(v), (status, v)
    assert not wrong, wrong


def text(lab):
    for what in ("unsloth/Qwen3-0.6B-GGUF:Q4_K_M", "smollm2:135m"):
        model = lab.pull(what)
        begin = time.monotonic()
        v = lab.g.ask(model, "What is the capital of France? Answer in one short sentence. /no_think", 60)
        said = str(v["choices"][0]["message"])
        assert "Paris" in said, (model, v)
        print(f"{model}: answers after {time.monotonic() - begin:.1f} s")


def is_png(b64, size):
    data = base64.b64decode(b64)
    assert data[:4] == b"\x89PNG" and struct.unpack(">II", data[16:24]) == size, data[:32]
    return data


def pictures(lab):
    model = lab.pull("sdxs-512")
    begin = time.monotonic()
    status, v = lab.g.call("/v1/images/generations", {"model": model, "prompt": "a photo of a red apple on a wooden table", "seed": 7})
    assert status == 200, (status, v)
    lab.keep("apple.png", is_png(v["data"][0]["b64_json"], (512, 512)))
    print(f"{model}: a picture after {time.monotonic() - begin:.1f} s, with loading")
    begin = time.monotonic()
    status, v = lab.g.call("/v1/images/generations", {"model": model, "prompt": "a lighthouse at sunset", "seed": 7, "size": "512x640", "response_format": "url"})
    assert status == 200 and v["data"][0]["url"].startswith("data:image/png;base64,"), (status, str(v)[:300])
    lab.keep("lighthouse.png", is_png(v["data"][0]["url"].split(",", 1)[1], (512, 640)))
    print(f"{model}: another one after {time.monotonic() - begin:.1f} s")
    red = base64.b64decode(picture().split(",", 1)[1])
    begin = time.monotonic()
    status, _, v = lab.form("/v1/images/edits", {"model": model, "prompt": "a red apple", "size": "512x512"}, {"image": ("red.png", red)})
    assert status == 200, (status, v[:500])
    lab.keep("edit.png", is_png(json.loads(v)["data"][0]["b64_json"], (512, 512)))
    print(f"{model}: changed a picture in {time.monotonic() - begin:.1f} s")
    status, v = lab.g.call("/v1/images/generations", {"model": model, "prompt": "x", "size": "10x10"})
    assert status == 400, (status, v)
    # A whole fine-tuned model in one file: the most common form on Hugging Face.
    status, v = lab.admin("pull", {"model": "stabilityai/sd-turbo", "plan": True})
    print("sd-turbo in its original repository:", status, str(v)[:400])


def speech(lab):
    speakers = [lab.pull(m) for m in ("supertonic", "kokoro", "qwen3-tts-0.6b")]
    listeners = [lab.pull(m) for m in ("whisper-base", "parakeet", "qwen3-asr-0.6b", "canary")]
    wrong = []

    def say(speaker, words, voice, form):
        begin = time.monotonic()
        status, kind, sound = lab.raw("/v1/audio/speech", json.dumps({"model": speaker, "input": words, "voice": voice, "response_format": form}).encode())
        assert status == 200 and len(sound) > 2000 and kind.startswith("audio/"), (speaker, status, sound[:300])
        lab.keep(f"{speaker.rsplit('/', 1)[-1]}-{voice}.{form}", sound)
        return sound, time.monotonic() - begin

    def check(speaker, words, voice, form, sound, spoken, listener, most_wrong):
        begin = time.monotonic()
        status, _, v = lab.form("/v1/audio/transcriptions", {"model": listener}, {"file": (f"x.{form}", sound)})
        heard = json.loads(v)["text"] if status == 200 else str(v[:300])
        lost = [w for w in plain(words) if w not in plain(heard)]
        print(f"{speaker} ({voice}, {form}, {spoken:.1f} s) -> {listener}: {heard.strip()!r} in {time.monotonic() - begin:.1f} s" + (f"; NOT HEARD: {lost}" if lost else ""), flush=True)
        if status != 200 or len(lost) > most_wrong:
            wrong.append((speaker, voice, form, listener, heard))

    for speaker in speakers:
        for form in ("mp3", "wav", "opus") if speaker == speakers[1] else ("mp3",):
            sound, spoken = say(speaker, LINE, "alloy", form)
            for listener in listeners:
                check(speaker, LINE, "alloy", form, sound, spoken, listener, 0)
    # Other languages: nobody says which one it is. (whisper-base is too small to judge.)
    french, spanish = "Bonjour, je voudrais acheter du pain et du fromage.", "Hola, quiero comprar pan y queso para la cena."
    for speaker, voice, words in ((speakers[0], "M1", french), (speakers[2], "vivian", french), (speakers[0], "F1", spanish), (speakers[0], "F2", LINE)):
        sound, spoken = say(speaker, words, voice, "mp3")
        for listener in listeners[1:]:
            check(speaker, words, voice, "mp3", sound, spoken, listener, 1)
    assert not wrong, wrong
    _, _, sound = lab.raw("/v1/audio/speech", json.dumps({"model": speakers[0], "input": LINE, "voice": "M1", "response_format": "wav"}).encode())
    for form in ("verbose_json", "srt", "vtt", "text"):
        status, kind, v = lab.form("/v1/audio/transcriptions", {"model": listeners[0], "response_format": form, "language": "en"}, {"file": ("x.wav", sound)})
        assert status == 200 and b"fox" in v, (form, status, v[:300])
        print(f"{form} ({kind}): {v[:160]!r}")
    status, v = lab.g.call("/v1/audio/speech", {"model": speakers[1], "input": LINE, "voice": "nobody"})
    assert status == 400 and "af_heart" in v, (status, v)
    status, _, v = lab.form("/v1/audio/transcriptions", {"model": listeners[0]}, {"file": ("x.wav", b"this is no sound at all")})
    assert 400 <= status < 600, status
    print("Noise is refused:", status, v[:200])


def video(lab):
    model = lab.pull("wan2.1-t2v-1.3b")
    begin = time.monotonic()
    status, v = lab.g.call("/v1/videos", {"model": model, "prompt": "waves on a beach", "size": "256x256", "frames": 5, "steps": 4})
    assert status == 200, (status, v)
    seen, page = [], f"/v1/videos/{v['id']}"
    while v["status"] not in ("completed", "failed"):
        time.sleep(2)
        status, v = lab.g.call(page)
        assert status == 200, (status, v)
        if v["progress"] not in seen:
            seen.append(v["progress"])
    assert v["status"] == "completed", v
    status, kind, data = lab.raw(page + "/content")
    assert status == 200 and kind == "video/webm" and data[:4] == b"\x1a\x45\xdf\xa3", (status, kind, data[:32])
    lab.keep("waves.webm", data)
    print(f"{model}: a video of {v['seconds']} s, {v['size']}, {len(data)} bytes after {time.monotonic() - begin:.0f} s; progress {seen}")
    status, _, _ = lab.raw(page, method="DELETE")
    assert status == 200 and lab.g.call(page)[0] == 404
    # One that is given up makes way at once.
    _, v = lab.g.call("/v1/videos", {"model": model, "prompt": "waves", "size": "256x256", "frames": 5, "steps": 50})
    time.sleep(20)
    lab.raw(f"/v1/videos/{v['id']}", method="DELETE")
    begin = time.monotonic()
    while any(m["requests"] for m in lab.g.call("/api/admin/local-models", key=ADMIN)[1]["models"]):
        assert time.monotonic() - begin < 120, "the video goes on"
        time.sleep(1)
    print(f"A video that was deleted while it was made ended after {time.monotonic() - begin:.0f} s.")


def main():
    program, kinds = os.path.abspath(sys.argv[1]), [a for a in sys.argv[2:] if a in ("plans", "text", "pictures", "speech", "video")]
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    with tempfile.TemporaryDirectory() as folder:
        g = Gateway(program, folder)
        try:
            lab = Lab(g, out)
            for kind in kinds:
                globals()[kind](lab)
            for model in [m["id"] for m in g.call("/v1/models")[1]["data"]]:
                status, v = lab.admin("remove", {"model": model})
                assert status == 200, (model, status, v)
                print(f"{model}: removed, {v['freedBytes'] / 1e9:.2f} GB freed")
            print("Switches:", json.dumps([[s["model"], s["movedMs"]] for s in g.call("/api/admin/local-models", key=ADMIN)[1]["switches"]]))
        except BaseException:
            print(g.output()[-8000:])
            raise
        finally:
            g.process.terminate()
            g.process.wait(60)


if __name__ == "__main__":
    main()
