# AnyGPT API gateway — Rust

A complete Rust port of [`apps/api`](../api) (the TypeScript/Bun gateway). Same routes,
request and response shapes, status codes, headers, SSE framing, env vars, Redis keys
and data files, so it is a drop-in replacement: point it at the same `.env`,
`providers.json`, `keys.json`, `models.json`, `tiers.json` and Redis/Dragonfly.

The LangGraph control plane (`apps/langgraph-control-plane`) and the dev scripts
(`apps/api/dev/*.ts`) stay in TypeScript and work against this server unchanged.

## Run

```bash
cd apps/api-rs
cargo build --release
cd ../api                       # working dir: schemas, tiers.json, .env live here
../api-rs/target/release/anygpt-api
```

CLIs: `target/release/generate_api_key generate <userId>` and
`target/release/add_provider <providerId> <baseUrl> [apiKey]`.

systemd units for the binary are in [`deploy/`](deploy) (`Type=notify` with a
watchdog). `CLUSTER_WORKERS=N` sets the number of worker threads in one process;
`CLUSTER_MODE=process` runs N processes behind `SO_REUSEPORT` like the Bun launcher.

## Local models

AnyGPT gets models from Hugging Face, runs them on this machine's GPU and serves them like
any other model: same routes, keys, plans and limits.

```bash
echo LOCAL_MODELS=1 >> apps/api/.env                       # once; then start AnyGPT as usual
apps/api-rs/scripts/local-models.sh pull z-image-turbo     # or any other model, see below
```

`pull` picks the version that suits your GPU, gets the other files the model needs, checks
them, and tells a running AnyGPT, which serves the model right away as `local/z-image-turbo`.
A stopped download goes on where it was. The program that runs a kind of model comes along
with the first one.

| Kind | Pull, for example | Use it with | Runs on |
|---|---|---|---|
| Text, reading pictures | `unsloth/Qwen3-8B-GGUF`, `Qwen/Qwen3-8B`, `llama3.2:3b` | `/v1/chat/completions` and the other chat routes, `/v1/embeddings` | [llama.cpp](https://github.com/ggml-org/llama.cpp) |
| Making and changing pictures | `z-image-turbo`, `flux2-klein-4b`, `qwen-image-edit`, `sdxl` | `/v1/images/generations`, `/v1/images/edits` | [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) |
| Making videos | `wan2.2-ti2v-5b`, `wan2.1-t2v-1.3b`, `ltx-2.3` | `/v1/videos` | stable-diffusion.cpp |
| Text to speech | `supertonic` (31 languages), `kokoro`, `qwen3-tts` | `/v1/audio/speech` | [CrispASR](https://github.com/CrispStrobe/CrispASR) |
| Speech to text | `whisper-large-v3-turbo`, `parakeet` | `/v1/audio/transcriptions` | CrispASR |

What you can name:

- **A short name** of the models that AnyGPT knows with all their parts.
  `local-models.sh search --kind image` lists them (also `video`, `speech`,
  `transcription`).
- **A repository or a link** on Hugging Face, with a version if you want a certain one:
  `unsloth/Qwen3-8B-GGUF:Q5_K_M`. For text, any GGUF repository works; the original
  repository leads to its GGUF version. For pictures and videos, variants of the known
  models work too, such as a GGUF version or an SDXL model in one `.safetensors` file.
- **A model of Ollama's library**, such as `llama3.2:3b`.

`local-models.sh search WORDS` looks on Hugging Face and says what runs here, `pull --plan`
shows what a pull would download, `list` and `remove` do what they say. Models whose owner
asks who downloads them need your token as `HF_TOKEN` in `apps/api/.env`.

Models you already have work as well. AnyGPT finds GGUF files of text models where Hugging
Face, llama.cpp, LM Studio, Ollama, Jan and GPT4All keep them, in `~/models`, and in the
folders of `LOCAL_MODELS_DIRS`, within 30 seconds. They are called `local/<file name>`.

**Switching.** Ask for another model and AnyGPT makes room for it:

- Models that fit together stay on the GPU together; nothing is moved for them.
- A request that is being answered is always finished first. New ones wait their turn.
- With an NVIDIA GPU on Linux (driver 570 or later), a model that makes way moves to
  system memory and comes back from there, with what it had already read. Elsewhere it is
  stopped and loaded again from its file, which the system usually still has in memory.
- All kinds of models share the GPU this way. A picture or video model that is larger than
  the GPU keeps a part of itself in system memory while the other parts work.
- When models have been taking turns, one that is idle for 5 seconds makes way ahead of
  time. A model you stay with is left where it is.

`scripts/local-models.sh test` measures this on your machine, with your models.

A text model that is too big for the GPU gets a smaller context first, then shares the work
with the processor. One that can't run at all, or doesn't load, answers with an error
that says why; everything else goes on.

| Variable | Default | Purpose |
|---|---|---|
| `LOCAL_MODELS` | off | `1` turns local models on (so does `LOCAL_MODELS_DIRS`) |
| `LOCAL_MODELS_DIRS` | | folders to look in, separated by `:` or `,` |
| `LOCAL_MODELS_DOWNLOAD_DIR` | first folder of `LOCAL_MODELS_DIRS`, else in the state folder | where pulled models go |
| `HF_TOKEN` | | your Hugging Face token, for models that need one |
| `LOCAL_MODELS_USUAL_PLACES` | `1` | `0` looks in those folders only |
| `LOCAL_MODELS_CONTEXT` | `32768` | context to aim for, in tokens |
| `LOCAL_MODELS_ARGS` | | more arguments for `llama-server`; `LLAMA_ARG_*` variables work too |
| `LOCAL_MODELS_LLAMA_SERVER` | found by itself | path of `llama-server` |
| `LOCAL_MODELS_SD_SERVER`, `LOCAL_MODELS_CRISPASR` | installed by `pull` | paths of stable-diffusion.cpp's `sd-server` and of `crispasr` |
| `LOCAL_MODELS_DEVICES` | all | GPUs to use, such as `CUDA0,CUDA1` |
| `LOCAL_MODELS_GPU_MEMORY_GB` | what is free | most memory to use on each GPU |
| `LOCAL_MODELS_GPU_RESERVE_GB` | `0.5` | memory to leave free on each GPU |
| `LOCAL_MODELS_MAX_LOADED` | `0` | most models on the GPU at once (0 = as many as fit) |
| `LOCAL_MODELS_PARK` | `1` | `0` never moves models to system memory |
| `LOCAL_MODELS_PARK_IDLE_MS` | `5000` | when an idle model makes way ahead of time (0 = never) |
| `LOCAL_MODELS_RAM_RESERVE_GB` | 10%, at least 2 | system memory to leave free |
| `LOCAL_MODELS_IDLE_MINUTES` | `30` | clears any idle model off the GPU (0 = never) |
| `LOCAL_MODELS_CPU_OFFLOAD` | `1` | `0` refuses models that don't fit on the GPU |
| `LOCAL_MODELS_QUEUE_TIMEOUT_MS` | 10 min | longest wait for a model |
| `LOCAL_MODELS_REQUEST_TIMEOUT_MS` | 30 min | longest request, waiting included |
| `LOCAL_MODELS_PRELOAD` | | models to load at the start |
| `LOCAL_MODELS_PREFIX` | `local/` | what the names start with |
| `LOCAL_MODELS_SCAN_SECONDS` | `30` | how often to look for new files (0 = only at the start) |
| `LOCAL_MODELS_PORT` | any | port of the internal endpoint on 127.0.0.1 |
| `LOCAL_MODELS_STATE_DIR` | `.control-plane/local-models` | lock, measurements, `llama.cpp` |
| `LOCAL_MODELS_FILE` | `local-models.json` | settings of single models |

`local-models.json`, next to `.env`, is optional:

```json
{
  "models": {
    "qwen3-8b-q4_k_m": { "context": 65536, "aliases": ["fast"], "keep": true },
    "gemma-3-27b-it-q4_k_m": { "args": ["--temp", "0.7"], "capabilities": ["text", "image_input"] },
    "old-model-q4_0": { "hidden": true },
    "my-vllm-model": {
      "command": ["vllm", "serve", "/models/My-Model", "--port", "{port}", "--host", "127.0.0.1"],
      "memory_gb": 20, "upstream_model": "/models/My-Model", "context": 32768
    }
  }
}
```

`keep` leaves a model on the GPU while it is idle. `command` runs another server for a
model, such as vLLM for safetensors files: anything with the OpenAI API and `/health`.

Admin routes: `GET /api/admin/local-models` (GPU, where each model is, the last
switches), `POST /api/admin/local-models/load` and `/unload` with `{"model": "..."}`,
`POST /api/admin/local-models/rescan`. To get models without a shell:
`GET .../search?q=words&kind=image`, `POST .../pull` with `{"model": "..."}` (add
`"plan": true` to only see what it would download), `GET .../pulls` for the progress,
`POST .../pulls/cancel` with `{"pull": 1}`, `POST .../remove` with `{"model": "..."}`.

Good to know:

- Only files that hold numbers are downloaded (GGUF, safetensors, whisper.cpp's format),
  never code that comes with a model, and each is checked against its hash. Only admins can
  pull and remove models.
- Pictures take `size`, `n`, `seed`, `steps`, `guidance_scale` and `negative_prompt`; edits
  also `mask` and `strength`, where the model can do it. Videos take `seconds`, `size` and
  `input_reference`, come as WebM, and are kept for a day.
- Voices have the names the model gives them. OpenAI's names (`alloy`, ...) get the usual
  one; an unknown name gets an error that lists them. Requests can also say `language`
  (`fr`), for speech as for transcription.
- Making music or sounds and copying a voice don't work here yet.
- The programs for pictures and videos need Ubuntu 24.04, Debian 13 or a newer system; the
  one for speech Ubuntu 22.04. Without a ready-made build, build them yourself and name them
  with the variables above.
- Windows: run AnyGPT in WSL2. Whether models can wait in system memory there depends on
  the driver; when it says no, they are loaded from their files instead.
- Several AnyGPT processes on one machine share the GPU: one runs the models, the others
  send their requests to it.
- Local models are only listed by the AnyGPT that has them. They aren't written to
  `models.json`, `providers.json` or Redis, and they cost nothing in the usage figures.
- As a systemd service, AnyGPT needs [`deploy/local-models.conf`](deploy/local-models.conf)
  to reach the GPU. In a container it needs the GPU (`--gpus all`) and `llama-server`.

## Tests

```bash
cargo test --all-targets                 # 460+ tests: unit, parity and end-to-end
bash scripts/run-ts-test-suite.sh        # the original apps/api TS suite against this binary
```

Parity fixtures were produced by running the TypeScript modules under Bun on the same
inputs (and the TypeScript provider classes and server against the same mock
upstreams). Several end-to-end tests can also start the TypeScript server and compare
side by side: `NATIVE_TS_COMPARE=1`, `MEDIA_TS_COMPARE=1`, `LEGACY_TS_COMPARE=1`.
All provider tests use local mocks; no real provider keys were used.

`scripts/run-ts-test-suite.sh` result: `test:run`, `test:sdk` (`/v1`) and
`test:sdk:native` (`/native/openai`) all pass — the same checks that pass against
`server.bun.ts`.

## Throughput

Same 4-core machine, same data and the same local mock upstream, OpenAI-compatible
`/v1/chat/completions`, 15 s per run, no errors in any run:

| | TypeScript (Bun) | Rust |
|---|---|---|
| Non-stream, 64 concurrent | 563 req/s, p50 113 ms | 2,851 req/s, p50 22 ms |
| Non-stream, 256 concurrent | 413 req/s, p50 618 ms | 2,852 req/s, p50 89 ms |
| Stream, 64 concurrent | 328 req/s, p50 191 ms | 2,644 req/s, p50 24 ms |
| Stream, 256 concurrent | 293 req/s, p50 857 ms | 2,528 req/s, p50 101 ms |
| Memory (RSS) after load | 166 MB | 61 MB |

Usage accounting stays exact under load (token-usage writes are group-committed,
`USAGE_UPDATE_COALESCING=1` by default).

## Parity checklist

Every TypeScript file in `apps/api` (except `dev/`) has a Rust counterpart:

| TypeScript | Rust |
|---|---|
| `server.ts`, `server.bun.ts`, `server.launcher.bun.ts` | `src/main.rs`, `src/server/{bootstrap,launcher,http_serve,sd_notify}.rs` |
| `lib/uws-compat.ts` | `src/support/compat.rs` |
| `routes/openai.ts` | `src/routes/openai/` (`text/` chat, responses, compact, interactions, deployments, keys; `media/` audio, images, videos, embeddings) |
| `routes/nativeProviders.ts` | `src/routes/native_providers/` |
| `routes/admin.ts`, `models.ts`, `openapi.ts` | `src/routes/{admin,models,openapi}.rs` |
| `routes/anthropic.ts`, `gemini.ts`, `groq.ts`, `ollama.ts`, `openrouter.ts` | `src/routes/{anthropic,gemini,groq,ollama,openrouter}.rs` |
| `providers/handler.ts` | `src/providers/handler/` |
| `providers/openai.ts`, `deepseek.ts`, `gemini.ts`, `openrouter.ts`, `imagen.ts`, `interfaces.ts` | `src/providers/*.rs` |
| `ws/wsServer.ts`, `ws/realtime.ts` | `src/ws/{ws_server,realtime}.rs` |
| `modules/*.ts` (all 50) | `src/modules/*.rs` (same names in snake_case) |
| `server/addProvider.ts`, `server/generateApiKey.ts` | `src/server/add_provider.rs`, `src/bin/{add_provider,generate_api_key}.rs` |
| `src/lib/probes/geminiToolCallingSupport.ts` | `src/modules/gemini_tool_calling_support.rs` |

Routes: health (`/healthz`, `/livez`, `/readyz` and `/api/*`), OpenAPI (`/openapi.json`,
`/api/openapi.json`), models (`/v1/models` + live SSE + aliases, `/native/openai/v1/models`),
admin (`/api/admin/*`, `/admin/*`), OpenAI-compatible `/v1` and `/v1/v1`, Gemini `/v2`,
Anthropic `/v3`, Groq `/v4`, Ollama `/v5`, OpenRouter `/v6`, native passthrough
`/native/:family/*` (`auto`, legacy `mutual`), WebSockets `/ws` and `/v1/realtime`.

## What changed on purpose

[`FIXES.md`](FIXES.md) lists every behaviour the port changes on purpose (about 300
entries, generated from each source file's `Fixes:` header). The most important:

- **Secrets:** Google keys leaked into `api-errors.jsonl` (the redactor missed them
  after lower-casing); raw user API keys were saved in `providers.json` samples;
  provider keys were logged with axios errors, sent in Gemini/Imagen URLs, and
  re-sent to redirect targets by the native passthrough; client cookies were forwarded
  upstream. All fixed.
- **Spoofable IPs:** `X-Forwarded-For` / `X-Real-IP` were trusted from anyone, so
  per-IP limits (including the open `/api/admin/keys` ingest) could be dodged. They are
  now trusted only from loopback/private peers (`TRUST_PROXY_HEADERS=1|0` overrides).
- **Other users' video jobs:** any key that knew a video id could read, download,
  delete or remix it, and `GET /v1/videos` listed every user's jobs. Each job now
  records who started it, and other users get a 404 as for an unknown id.
- **Forgeable tokens:** Responses compaction tokens accepted truncated AES-GCM tags.
- **Revoked keys stayed valid:** key preservation restored revoked/rotated keys on
  save; they are now kept as disabled tombstones.
- **Broken features in the TS:** interactions (`interaction_id`) always failed because
  scrypt exceeded Node/Bun's memory limit; Gemini `/v2 generateContent` failed on plain
  text; an exhausted token budget answered 401 instead of 429; `/ws` rate limits
  allowed one message fewer than the tier.
- **Lost data:** OpenRouter and DeepSeek streams dropped tokens split across TCP reads;
  filesystem-mode updates lost concurrent writes; stats updates were dropped under
  load; debounced writes were lost on shutdown; chunked request bodies were read as
  empty.
- **Limits:** bounded reads and idle timeouts on every upstream, size limits on
  WebSocket messages, bounded queues with backpressure, capped caches and logs (error
  log rotation), SSRF guards with DNS-rebinding protection for image and video fetches.

## New settings

Defaults match the old behaviour where there was one.

| Variable | Default | Purpose |
|---|---|---|
| `TRUST_PROXY_HEADERS` | auto (trusted from loopback/private peers) | `1` always trust forwarded-IP headers, `0` never |
| `CLUSTER_MODE` | threads | `process` = Bun-launcher-style worker processes |
| `USAGE_UPDATE_COALESCING` | `1` | group-commit token-usage writes |
| `PROVIDER_MAX_RESPONSE_BYTES` / `OPENAI_MAX_RESPONSE_BYTES` | 64 MiB / 256 MiB | upstream body caps |
| `NATIVE_UPSTREAM_IDLE_TIMEOUT_MS`, `GEMINI_STREAM_IDLE_TIMEOUT_MS` | 90 s, 30 s | idle timeout between upstream chunks |
| `WS_MAX_MESSAGE_BYTES`, `WS_MAX_CONCURRENT_MESSAGES`, `REALTIME_MAX_MESSAGE_BYTES` | 16 MiB, 16, 16 MiB | WebSocket limits |
| `ERROR_LOG_QUEUE_CAPACITY`, `ERROR_LOG_MAX_FILE_BYTES` | 4096, 64 MiB | error log queue and rotation |
| `RESPONSES_HISTORY_MEMORY_MAX_BYTES` | 64 MiB | in-memory Responses history cap |
| `IMAGE_FETCH_USE_PROXY` | `0` | route guarded image fetches through `HTTP(S)_PROXY` |
| `ADMIN_KEY_SYNC_BUN_BIN`, `_NODE_BIN`, `_TSX_BIN`, `_BASE_DIR`, `_SCRIPT_TIMEOUT_MS` | bun on PATH, nearest `package.json`, 1 h | how the key-sync scheduler runs the TS dev scripts |
| `VIDEO_OWNER_TTL_MS` | 30 days (never below `VIDEO_REQUEST_CACHE_TTL_MS`) | how long a video job's owner is kept |
| `VIDEO_OWNERSHIP_ALLOW_UNOWNED` | `0` | `1` lets non-admins reach video ids that have no owner record (migration from the TS server) |

## Known limits

- Video jobs started on the TS server have no owner record, so after switching only an
  admin key can reach them. Set `VIDEO_OWNERSHIP_ALLOW_UNOWNED=1` for a while if users
  still need to poll jobs they started before the switch.
- Without `API_KEY_HASH_SECRET` / `RATE_LIMIT_HASH_SECRET`, shared Redis rate counters
  are not shared across instances (as in the TS). Set them in production.
- `providers/openai.rs` still adds placeholder reasoning text on `response.completed`
  like the TS; the routes drop it when real reasoning was streamed.
