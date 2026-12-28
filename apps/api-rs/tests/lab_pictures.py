import base64, json, os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from local_media_real import Lab, Gateway, ADMIN

program, model, size, wish, words = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5].split(",")
extra = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
with tempfile.TemporaryDirectory() as folder:
    g = Gateway(program, folder)
    try:
        lab = Lab(g, None)
        eyes = lab.pull("ggml-org/SmolVLM-500M-Instruct-GGUF")
        id = lab.pull(model)

        def look(url):
            status, _, v = lab.raw("/v1/chat/completions", json.dumps({"model": eyes, "max_tokens": 60, "temperature": 0, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "What is in this picture?"}]}]}).encode())
            assert status == 200, v[:500]
            return json.loads(v)["choices"][0]["message"]["content"].strip()

        begin = time.monotonic()
        status, _, v = lab.raw("/v1/images/generations", json.dumps({"model": id, "prompt": wish, "size": size, "seed": 7, **extra}).encode())
        print(f"RESULT {id}: {status} after {time.monotonic() - begin:.0f} s with loading {v[:300] if status != 200 else ''}", flush=True)
        assert status == 200
        picture = "data:image/png;base64," + json.loads(v)["data"][0]["b64_json"]
        seen = look(picture)
        print(f"RESULT {id}: asked for {wish!r}, seen: {seen!r}", flush=True)
        good = any(w in seen.lower() for w in words)
        if "image_input" in str([m for m in g.call("/v1/models")[1]["data"] if m["id"] == id]):
            begin = time.monotonic()
            status, _, v = lab.form("/v1/images/edits", {"model": id, "prompt": "make the apple green", "size": size}, {"image": ("a.png", base64.b64decode(picture.split(",", 1)[1]))})
            print(f"RESULT {id}: edit {status} after {time.monotonic() - begin:.0f} s {v[:300] if status != 200 else ''}", flush=True)
            if status == 200:
                print(f"RESULT {id}: after the edit: {look('data:image/png;base64,' + json.loads(v)['data'][0]['b64_json'])!r}", flush=True)
        assert good, seen
    except BaseException:
        print(g.output()[-6000:])
        raise
    finally:
        g.process.terminate()
        g.process.wait(60)
