#!/usr/bin/env python3
"""Real models through the real gateway.

    python3 apps/api-rs/tests/local_models_real.py <anygpt-api program> [results.json]

Starts the gateway over a temporary folder with the LOCAL_MODELS_* settings of the
environment, talks to every local model it lists (plain, streamed, embeddings, a
picture), and measures how long it takes from asking for another model to its first
word. Needs Python only.
"""

import base64
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib

API = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "api")
USER, ADMIN = "real-user-key-0123456789abcdef", "real-admin-key-0123456789abcdef"


def picture():
    """A red square, as a data address."""
    rows = b"".join(b"\0" + b"\xe0\x10\x10" * 64 for _ in range(64))
    part = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    png = b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(rows)) + part(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


class Gateway:
    def __init__(self, program, folder):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        for name in ("tiers.json", "providers.schema.json", "models.schema.json"):
            shutil.copy(os.path.join(API, name), folder)
        key = lambda role: {"userId": role, "role": role, "tier": "enterprise", "tokenUsage": 0, "requestCount": 0}
        for name, value in (("providers.json", []), ("models.json", {"object": "list", "data": []}), ("keys.json", {USER: key("user"), ADMIN: key("admin")})):
            with open(os.path.join(folder, name), "w") as f:
                json.dump(value, f)
        env = dict(os.environ, NODE_ENV="test", PORT=str(self.port), HOST="127.0.0.1", ANYGPT_RUNTIME_DIR=os.path.join(folder, "run"),
                   ANYGPT_LOG_DIR=os.path.join(folder, "logs"), DATA_TMP_DIR=os.path.join(folder, ".tmp"), DATA_SOURCE_PREFERENCE="filesystem",
                   SKIP_ADMIN_KEY_SYNC="1", API_KEY_HASH_SECRET="test", LOCAL_MODELS="1")
        for name, var in (("providers.json", "API_PROVIDERS_FILE"), ("models.json", "API_MODELS_FILE"), ("keys.json", "API_KEYS_FILE"), ("tiers.json", "API_TIERS_FILE")):
            env[var] = os.path.join(folder, name)
        self.log = open(os.path.join(folder, "server.log"), "w+")
        self.process = subprocess.Popen([program], cwd=folder, env=env, stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(600):
            try:
                if self.call("/readyz")[0] == 200:
                    return
            except OSError:
                pass
            if self.process.poll() is not None:
                break
            time.sleep(0.1)
        raise SystemExit("the gateway didn't start:\n" + self.output())

    def output(self):
        self.log.flush()
        with open(self.log.name) as f:
            return f.read()

    def open(self, path, body=None, key=USER):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=600)

    def call(self, path, body=None, key=USER):
        try:
            with self.open(path, body, key) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def ask(self, model, content, tokens):
        status, v = self.call("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": tokens, "temperature": 0})
        assert status == 200, (model, status, v)
        return v

    def stream(self, model, content, tokens):
        """The text, and the milliseconds to its first piece and to its end."""
        begin, first, text, done = time.monotonic(), None, "", False
        body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": tokens, "temperature": 0, "stream": True}
        with self.open("/v1/chat/completions", body) as r:
            for line in r:
                line = line.decode().strip()
                if line == "data: [DONE]":
                    done = True
                elif line.startswith("data: "):
                    for choice in json.loads(line[6:]).get("choices") or []:
                        delta = choice.get("delta") or {}
                        piece = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
                        if piece and first is None:
                            first = (time.monotonic() - begin) * 1000
                        text += piece
        assert done and text, (model, "the stream has no end or no text", text)
        return text, round(first), round((time.monotonic() - begin) * 1000)


def main():
    program, results = os.path.abspath(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None
    with tempfile.TemporaryDirectory() as folder:
        g = Gateway(program, folder)
        try:
            out = run(g)
        except BaseException:
            print(g.output()[-6000:])
            raise
        finally:
            children = subprocess.run(["pgrep", "-P", str(g.process.pid)], capture_output=True, text=True).stdout.split()
            g.process.send_signal(signal.SIGTERM)
            g.process.wait(60)
        for pid in children:
            alive = subprocess.run(["ps", "-o", "stat=", "-p", pid], capture_output=True, text=True).stdout.strip()
            assert not alive or alive.startswith("Z"), f"process {pid} outlived the gateway"
        print("All models ended with the gateway.")
    if results:
        with open(results, "w") as f:
            json.dump(out, f, indent=2)


def run(g):
    state = g.call("/api/admin/local-models", key=ADMIN)[1]
    print("Devices:", ", ".join(f"{d['name']} ({d['label']})" for d in state["devices"]), "| parking:", state["parking"])
    listed = {m["id"]: m for m in g.call("/v1/models")[1]["data"]}
    chats = [i for i, m in listed.items() if "tool_calling" in m["capabilities"]]
    print("Models:", ", ".join(listed))
    out = {"devices": state["devices"], "parking": state["parking"], "models": {}, "switch": {}}
    for model in listed:
        if model in chats:
            begin = time.monotonic()
            v = g.ask(model, "What is the capital of France? Answer in one short sentence. /no_think", 60)
            took = round((time.monotonic() - begin) * 1000)
            message = v["choices"][0]["message"]
            text = (message.get("content") or "") + (message.get("reasoning_content") or message.get("reasoning") or "")
            assert "Paris" in text, (model, text)
            text, first, whole = g.stream(model, "Count from 1 to 10.", 60)
            assert "1" in text, (model, text)
            out["models"][model] = {"firstAnswerMs": took, "streamFirstMs": first, "streamMs": whole}
            print(f"{model}: answers and streams ({took} ms with loading, then {first} ms to the first word)")
        if "image_input" in listed[model]["capabilities"]:
            v = g.ask(model, [{"type": "text", "text": "What color is this picture? One word."}, {"type": "image_url", "image_url": {"url": picture()}}], 20)
            text = v["choices"][0]["message"]["content"]
            assert "red" in text.lower(), (model, text)
            print(f"{model}: sees a picture ({text.strip()!r})")
        if "embed" in model:
            status, v = g.call("/v1/embeddings", {"model": model, "input": ["hello", "world"]})
            assert status == 200 and len(v["data"]) == 2 and len(v["data"][0]["embedding"]) > 100, (status, str(v)[:300])
            print(f"{model}: makes embeddings")
    pair = chats[:2]
    times = {m: [] for m in pair}
    for _ in range(6):
        for model in pair:
            times[model].append(g.stream(model, "Say hello.", 12)[1])
    for model, ms in times.items():
        out["switch"][model] = ms
        print(f"Switch to {model} through the gateway: {sorted(ms)[len(ms) // 2]} ms to the first word {ms}")
    # Somebody else's answer isn't cut off by a switch.
    long = {}
    thread = threading.Thread(target=lambda: long.update(zip(("text", "first", "ms"), g.stream(pair[0], "Count from 1 to 200, separated by commas.", 200))))
    begin = time.monotonic()
    thread.start()
    time.sleep(1)
    g.stream(pair[1], "Say hello.", 12)
    other = round((time.monotonic() - begin) * 1000)
    thread.join()
    assert long and long["ms"] < other, ("the running answer was cut off or passed", long, other)
    print(f"A running answer was finished first ({long['ms']} ms, {len(long['text'])} characters), the other model came after it.")
    out["log"] = g.call("/api/admin/local-models", key=ADMIN)[1]["switches"]
    return out


if __name__ == "__main__":
    main()
