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
