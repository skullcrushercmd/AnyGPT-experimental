# Bug and security fixes in the Rust port

Generated from the `Fixes:` section at the top of each source file. Each entry is a behaviour of the TypeScript original that the Rust port changes on purpose.

## `modules/admin_key_sync.rs`
- When Redis is up but another instance holds the Redis lock, the TS fell back to the per-host lock file and ran anyway (two hosts syncing at once). The file lock is now used only when Redis is unavailable or erroring.
- The lock is renewed (compare-and-`PEXPIRE` / lock-file timestamp refresh) every third of its TTL while a run is in progress, so a run longer than `ADMIN_KEY_SYNC_LOCK_TTL_MS` no longer lets a second instance start concurrently; child scripts get a timeout so a hung script cannot hold the lock forever, and they are killed if the run is dropped.
- Stale lock-file takeover could let two processes both win; inspect-and-take-over now runs under an OS file lock on a sidecar guard file.
- Re-enabling disabled providers was a load → (seconds of key checks) → save of the whole providers list, overwriting concurrent provider updates. The changes are now applied with `DataManager::update_with_lock` to the latest data.
- The models sync after a run no longer rewrites `process.env.DISABLE_MODEL_SYNC` (a process-global race); it calls the sync with `force`.
- Non-numeric interval/TTL env values (`NaN` in the TS: a ~1 ms disabled-key interval, `PX NaN` lock errors, an endless disabled-key batch loop) fall back to defaults.
- A runner name with surrounding whitespace is trimmed; the scheduler cannot be started twice (duplicate intervals); the "new models" log lists at most 50 ids.
- A run that panics still releases the lock and clears the running flag.

## `modules/completion_rate_limit.rs`
- The TS awaited the module-level `redisReadyPromise`, which settles once (ready or 20s timeout) and is instant afterwards. `db::redis_ready_promise()` starts a fresh 20s wait on every call, so a straight port would stall every request for 20s while Redis is down. The wait now happens once per process (`STARTUP_REDIS_WAIT`) and later calls fall straight through to the local counters, as in the TS.

## `modules/compute.rs`
- `observed_speed_tps` of a sample that is present but not a positive finite number is nulled, as in the TS; a non-numeric `timestamp` is replaced with now. A sample that is not a JSON object is ignored instead of being stored (the TS would push it and later skip it in every average).

## `modules/data_manager.rs`
- `load` returns a shared `Arc<Value>`; callers clone before mutating. The TS handed out the cached object itself and callers mutated it in place.
- `save` updates the in-memory cache with what it persisted (the TS relied on callers having mutated the cached object; with immutable cache entries it must be explicit). The fire-and-forget write-back after a fallback load doesn't touch the cache, so it can't roll the cache back over a newer update.
- The filesystem path of `update_with_lock` is serialized per data type (it was an unlocked load/modify/save, so concurrent counter updates lost writes).
- `update_with_lock` returns the updater's own error at once. The TS swallowed it as Redis contention, re-ran the updater up to 8 times, then ran it once more on the non-atomic filesystem path.
- Debounced filesystem writes can be flushed (`flush_pending_writes`) so shutdown doesn't lose them. Reads of a managed file see a pending (not yet flushed) write, direct writes supersede a pending one, and a write arriving while the delayed write is in progress is rescheduled instead of being dropped (the TS deleted the pending entry after the write, losing it). The filesystem mirror of a Redis `update_with_lock` commit is staged synchronously, so mirrors can't land out of order.
- Atomic writes fsync the temp file before the rename.
- Data with the wrong top-level shape (providers not an array, keys/models not an object, `null`) is treated like unparseable data instead of being handed to callers.
- The startup providers sync no longer drops fields its normalizer doesn't know (`type`, `provider`, `native_family`, `native_protocol`, `rate_limit_requests`, `rate_limit_window_ms`, ...), keeps the merged `disabled_reason` (the TS read it from the wrong object), and never writes an empty providers list to the file or Redis.
- An invalid keys.json is backed up once per change instead of on every load, and no "Invalid JSON" error is logged when the file doesn't exist.
- The Redis-ready backfill keeps waiting past the first 20s instead of giving up.
- Opening the WATCH connection times out after 5s (counts as a failed attempt).
- A load that fell back to the filesystem (Redis preferred but down, or its read failed) wrote the data back to the same file (and keys with a migrated schema too), overwriting any save that landed after the read. Data read from the file is never written back to the file now; the write-back goes to Redis only, with `HSETNX` so it can't replace data Redis already has (the TS overwrote Redis with the file copy after a Redis read *timeout*, and mirrored file models over Redis).
- A load that started before a save could finish after it and put its older data into the cache (and hand it to an `update_with_lock` that joined the in-flight load), so filesystem updates were lost. Every cache-setting write bumps a per-type write generation; a load only caches its result when the generation is unchanged, and otherwise returns the newer cached value.
- `update_coalesced` (new): group commit for hot counters (token usage), so a burst of N updates costs one load/clone/serialize/write instead of N.

## `modules/error_classification.rs`
- The retry/rate-limit regexes run on the linear-time `regex` engine, so very long provider messages can no longer trigger super-linear backtracking (ReDoS).
- JS `\d`/`\b` are ASCII; the Rust patterns use `[0-9]` and ASCII word boundaries so non-ASCII digits/letters behave exactly as in the TS.

## `modules/error_exclusion.rs`
- When the file was missing or invalid, TS never advanced `lastLoaded`, so *every* `isExcludedError` call did a synchronous disk read and (because `lastLoaded` stayed 0) logged the warning again. Failed loads now also wait for the 30 s reload interval and the warning is logged once until a load succeeds.
- The file is read outside the lock, so concurrent callers never block on disk I/O.

## `modules/error_logger.rs`
- Hot-path cost: `logError` no longer awaits Redis + file I/O in the request; work (redaction regexes, PBKDF2 key hash, I/O) happens on a background task. The queue is bounded (`ERROR_LOG_QUEUE_CAPACITY`, default 4096); on overflow entries are dropped and counted instead of growing memory without bound.
- `api-errors.jsonl` is rotated to `api-errors.jsonl.1` once it exceeds `ERROR_LOG_MAX_FILE_BYTES` (default 64 MiB; 0 disables) — it grew forever.
- `REDIS_ERROR_LOG_MAX_ENTRIES` that is not a positive integer falls back to 1000 (`parseInt` NaN gave `LTRIM key 0 NaN` errors, and 0 gave `LTRIM 0 -1`, i.e. no cap).
- Log injection: CR/LF in messages and stacks are escaped in console output, so an upstream error text cannot forge extra log lines.
- Google API keys are matched case-insensitively: the aggregate-failure summary lower-cases provider text before it is logged, so `AIza…` became `aiza…` and slipped through the case-sensitive TS pattern (keys leaked into `api-errors.jsonl`).
- More secrets are redacted: `?key=`/`&token=`-style URL parameters, bare `Bearer <token>` values, xAI (`xai-`) and Groq (`gsk_`) keys, and detail keys such as `password`, `cookie`, `set-cookie`, `x-goog-api-key`, `proxy-authorization`, `access_token`, `refresh_token`, `client_secret`, `api-key`.
- Detail sanitization stops at depth 32 (deeply nested provider payloads could exhaust the stack).
- A plain-object error whose `message`/`errorMessage`/`error` is not a string (e.g. `{ error: { code: 1 } }`) made the TS throw inside `logError` (`.replace` on an object); it is now JSON-stringified.
- scrypt fingerprinting (N=16384, 16 MiB per hash) runs on the blocking pool, at most two at a time, and is memoized per payload; the in-memory fingerprint set is capped (`PROVIDER_UNIQUE_ERROR_MEMORY_MAX`, default 100000). The startup compaction of `provider-unique-errors.jsonl` runs in the background instead of blocking startup.

## `modules/fleet_coordinator.rs`
- Instance snapshots read back from Redis are parsed leniently (missing fields get defaults, unknown fields round-trip) and the `state` used for sorting is a string, so one malformed/foreign entry cannot make the whole listing fail.

## `modules/gemini_media_validation.rs`
- `classifyRemoteMedia` / `containsUnsupportedGeminiAudioMime` re-visited the same sub-trees several times per level (explicit `image_url` / `input_audio` checks *and* the generic walk over all values), so request bodies with nested `image_url` or `input_audio` objects cost O(2^depth)–O(3^depth): a small crafted body could pin a CPU core. Both are now single linear walks that return the same answer (the result was already "private if any URL anywhere is private, else remote if any is remote").
- The private-host check now also recognises IPv6 loopback/unique-local/link-local and IPv4-mapped IPv6 literals (e.g. `[::ffff:127.0.0.1]`, `[fd00::1]`), which the regexes missed.
- `JSON.stringify(request).toLowerCase()` is computed once per call instead of per branch.

## `modules/gemini_video.rs`
- SSRF: operation names and content URIs come from the upstream response (and from the cache). Operation names must be a plain resource path (no `..`, query, fragment, `%`, `@` or `\`), and content URIs / redirects are only followed to the provider's own origin or to `https` Google hosts (`*.googleapis.com`, `*.googleusercontent.com`); anything else is refused with a 502 before a request is made. URIs with user-info are refused.
- Redirects are followed manually (at most 5) and the API key is only sent to the provider's origin or `https://generativelanguage.googleapis.com`; undici (and reqwest) would have kept `x-goog-api-key` on a redirect to any host (e.g. the signed `*.googleusercontent.com` / `storage.googleapis.com` download URL).
- Upstream JSON bodies are read with a size cap (`PROVIDER_MAX_RESPONSE_BYTES`, default 64 MiB) and error bodies with a 64 KiB cap; bodies are also bounded by an idle timeout (the request timeout between chunks), the TS waited forever after the response headers.
- The API key is redacted from upstream error text copied into error messages.
- A non-numeric `GEMINI_VIDEO_CACHE_TTL_MS` produced a `NaN` TTL; it now falls back to the two-day default (and the TTL is a whole number of milliseconds).
- [`pipe_gemini_video_content_to_response`] streams the video to the client instead of buffering the whole file (the TS route did `arrayBuffer()` then `end()`); headers and bytes are the same (bodies of unknown length over 1 MiB go out chunked instead of with a computed `Content-Length`). The TS forwarded the upstream `Content-Length` even when fetch had transparently decompressed the body (wrong length); here the length always describes the bytes sent, and a `Content-Encoding` the client library did not decode is forwarded with the still-encoded bytes.
- [`VideoRequestCacheProvider`] / [`VideoRetryProvider`] `Debug` output redacts the API key.
- Cache entries deserialize leniently (fractional or string `ttlMs`/attempt counts, missing fields), so an entry written by the TS never becomes unreadable.

## `modules/generated_image_store.rs`
- A single image larger than `GENERATED_IMAGE_MAX_TOTAL_BYTES` used to evict the whole cache and was then stored anyway, overshooting the byte budget. Such images are no longer cached (the caller keeps the original data URL, as for any cache miss).
- The public origin is built from client-controlled `Host` / `X-Forwarded-Host` / `X-Forwarded-Proto` headers. Values that are not a plain host[:port] (e.g. holding `/`, `@`, spaces or markdown characters) or a proto other than http/https are now ignored, falling back to the relative path, so a crafted header cannot inject arbitrary text into the returned markdown or URL.
- Eviction no longer sorts the whole cache on every insert (entries are kept in insertion order, which is creation order).

## `modules/image_fetch.rs`
- DNS rebinding: the TS validated the host with its own lookup, then `fetch()` resolved it again, so a host could answer public first and 127.0.0.1 / the metadata IP on the second lookup. Requests now go through a client whose DNS resolver applies the same private-address check to the addresses it actually connects to, on every hop. That client connects directly (no system proxy); set `IMAGE_FETCH_USE_PROXY=1` to go through `HTTP(S)_PROXY` instead, in which case the proxy resolves the name and only the pre-check applies (the TS behaviour).
- IPv6 checks are done on parsed addresses instead of string prefixes and also cover IPv4-mapped/compatible forms in any notation, NAT64 (64:ff9b::/96, 64:ff9b:1::/48), 6to4 (2002::/16) and Teredo (2001::/32) with an embedded private IPv4, discard-only (100::/64), site-local (fec0::/10) and the unspecified address. IPv4 adds 192.88.99.0/24 and 240.0.0.0/4 (already covered by `>= 224`).
- `localhost.` / `foo.local.` (trailing dot) are treated as local names.
- `Authorization` is forwarded only to the same origin (scheme, host and port) as the first URL, not to any URL on the same host name, so a redirect to `http://` or to another port on that host cannot receive the user's credentials.
- At most `IMAGE_FETCH_CONCURRENCY` (default 8) images are fetched at once per call; the TS started every fetch in a message list at the same time.

## `modules/interactions.rs`
- A signature of the wrong length was a `RangeError` from `timingSafeEqual` (HTTP 500 in the routes); it is now `Invalid interaction_id signature.` (400), and the comparison stays constant-time.
- A payload that is not valid JSON (or has the wrong shape) is reported as `Invalid interaction_id token payload.` instead of a raw parser error.
- The scrypt API-key hash (32 MiB / ~100 ms of CPU per call) is cached in a bounded map keyed by SHA-256(secret, key) — raw keys are never retained — so polling does not redo the KDF on every request; `*_async` variants run the KDF on the blocking pool instead of stalling an async worker.
- The upstream error body included in `Gemini Interactions API failed: ...` is capped at 64 KiB.

## `modules/key_checker.rs`
- Gemini keys were sent as a `?key=` query parameter, unescaped: a key containing `&` or `#` changed the request, and the key ended up in URLs that error messages and proxies log. The key now goes in the `x-goog-api-key` header (same API semantics).
- Transport error messages never include the request URL (`reqwest::Error::without_url`).
- Response bodies are read with a 16 MiB cap so a misbehaving endpoint cannot exhaust memory.
- Malformed payloads that made the TS throw a `TypeError` inside the try block (e.g. a non-array `data`, `null` list entries, non-string model names) are handled: bad entries are skipped instead of aborting the whole check.
- Transport errors are mapped to axios-like messages (`timeout of 10000ms exceeded`, `Network Error: ...`) so `isTransientKeyCheckError` / `classifyKeyHealth` keep classifying them as transient.

## `modules/key_usage.rs`
- A tier's `soft_rpd` / `billing_period_request_target` of `null` means "no target" (the TS coerced `null` to a target of 0, so every key on such a tier showed a permanent "over target" warning), and a daily hard cap (`rpd`) of 0 / null is reported as no cap (`null`), as the limiter enforces it, instead of "hard cap 0, 0 remaining".
- `loadKeysLiveSnapshot` only accepts a JSON object from Redis; anything else falls back to the data manager like a parse failure did.

## `modules/middleware_factory.rs`
- The burst overshoot above.
- `extractClientIp` only honours `X-Forwarded-For` / `X-Real-IP` / `CF-Connecting-IP` when the peer is a trusted proxy (`TRUST_PROXY_HEADERS`, or a loopback/private peer by default — the compat server's rule). The TS trusted them from anyone, so a client could dodge the per-IP limiter by sending a fresh `X-Forwarded-For` on every request.
- An exhausted billing-period token budget answers 429 (see `ApiKeyValidation::limit_reached`); the TS substring test never matched its own "Token limit (N) reached" message and answered 401.
- `extractBearerToken` / `normalizeApiKey` use JS `trim()` whitespace and UTF-16 lengths, so the length limits mean what they meant in the TS.

## `modules/model_updater.rs`
- Throughput: the token-speed samples were collected only for *disabled* providers with an availability constraint (a refactor moved the block into the wrong branch), so `throughput` was effectively never measured. Samples now come from enabled providers whose model entry is counted, as the original code did.
- Races on models.json: the sync was an unlocked load → compute → save, so concurrent syncs (provider handler, admin routes, admin key sync) and other writers could lose updates. Syncs are now serialized in-process, and the models update is computed inside `DataManager::update_with_lock` (Redis WATCH/MULTI or the per-type file lock) against the latest models data; nothing is written when nothing changed.
- The capability/pricing cache files are written atomically (temp file + rename), so readers (probe scripts, other instances) never see a torn file, and they are capped at `MODEL_UPDATER_CACHE_MAX_ENTRIES` (default 50 000) entries — models no longer in models.json are evicted first — instead of growing without bound.
- `pricing.json` falls back to the copy bundled at build time when the runtime file is missing or invalid (the TS silently priced every model at null/zero).
- Non-numeric `PROVIDER_COOLDOWN_MS` / `SHARED_PROVIDER_RETRY_AFTER_SAFETY_MS` fall back to their defaults (the TS propagated `NaN`, disabling cooldowns).
- A `null`/non-object provider entry no longer aborts the whole sync with a `TypeError`; it is skipped.
- The admin key sync runs the sync through [`refresh_provider_counts_in_models_file_with`] with `force: true` instead of temporarily rewriting `process.env.DISABLE_MODEL_SYNC` (a process-global race in the TS, and unsound `set_var` in a threaded Rust process).

## `modules/openai_audio.rs`
- Non-streamed TTS audio is streamed to the client as it arrives instead of being buffered whole (`arrayBuffer()` then `end()`); bytes and headers are the same (an upstream `Content-Length` is forwarded; bodies of unknown length over 1 MiB go out chunked).
- Only the time to response headers was bounded (fetch timeout); bodies now also have an idle timeout (the upstream timeout between chunks), and the transcription body is capped at `PROVIDER_MAX_RESPONSE_BYTES` (default 64 MiB). Upstream error bodies copied into responses are capped at 64 KiB and have the provider key redacted.
- `AUDIO_CONTENT_TYPES[format]` was a plain object lookup, so formats such as `constructor` or `toString` produced a function as the `Content-Type`; only the six real formats match now ([`audio_content_type`]).
- When the client disconnects during streamed TTS the upstream read stops (the TS kept reading into a closed response); the request is still billed, like the TS.
- A broken upstream body after the headers fails the call (like the TS throw), but the client response is ended instead of being left open.

## `modules/openai_fallbacks.rs`
- Upstream bodies are read with a size cap (`PROVIDER_MAX_RESPONSE_BYTES`) and an idle timeout; error bodies are capped at 64 KiB and the provider key is redacted from upstream error text copied into error messages (the TS read every body unbounded and could echo a key back to the client).
- Multipart boundaries are built from a CSPRNG UUID instead of `Date.now()` + `Math.random()`, so user-controlled field values (prompt, size, ...) cannot guess the boundary and smuggle extra parts (e.g. a different `model`) upstream. The MIME type of a client data URL (`[^;]+` also matches CR / LF) is stripped of control characters and quotes before it goes into a part's `Content-Type`, so it cannot add part headers.
- Video fallback billing uses the duration the provider reports for the produced video (`seconds` on the OpenAI video object) when it is a positive number, and only falls back to the requested / model-default duration like the TS when the provider reports none.
- When the request has no API key (cannot happen behind the auth middleware) usage is not recorded instead of calling `updateUserTokenUsage(undefined)`; a failing usage update is logged instead of escaping after the response was sent.
- A streamed fallback stops writing when the client has gone away.

## `modules/openai_provider_selection.rs`
- A non-numeric `MODEL_CAPS_CACHE_MS` / `XAI_PROVIDER_KEY_CACHE_MS` made the expiry `NaN`, so the cache never expired; non-finite values now use the default.
- Providers whose `id` is missing or not a string no longer throw a `TypeError` in the middle of a selection (they are treated as id `""`).

## `modules/openai_request_support.rs`
- The SSE parser re-sliced its buffer once per line (quadratic for large chunks) and let the pending partial line / unterminated event grow without bound. Lines are now split in one pass and pending data is capped at 64 MiB (the event in progress is dropped with a warning when an upstream never terminates its lines/events).

## `modules/openai_route_support.rs`
- `authKeyOnlyMiddleware` rejects disabled keys (401 "Unauthorized: API key disabled."). The TS accepted a key flagged `disabled: true` because it skipped `validateApiKeyAndUsage`.
- `createRateLimitMiddleware` takes no timestamp store: the TS store argument was never used (completion limits live in `completion_rate_limit`).

## `modules/openai_route_utils.rs`
- Inferred tool-call ids use the OS RNG for their suffix (`Math.random` in the TS).
- The JSON-candidate scanner is bounded: inputs larger than 4 MiB are not scanned and at most 64 candidate blocks are parsed, so a model reply full of `{` cannot make the route do unbounded JSON parsing work.

## `modules/plan_access.rs`
- Patterns are matched with a small wildcard matcher instead of compiling a new RegExp per pattern per model on every call (`filterModelsForTier` compiled patterns x models regexes per request). Semantics are the same as the escaped regex `^...$` with `*` -> `.*` (which, like JS `.`, does not cross line terminators).

## `modules/rate_limit.rs`
- The TS store was a plain object of timestamp arrays: a key was only pruned when that same key was seen again, so keys that stopped sending (e.g. one-off client IPs for the IP limiter) kept up to a day of timestamps forever. The Rust store sweeps keys whose newest timestamp left the day window (at most once a minute, amortised over calls), so memory is bounded by the active key set.
- Every check filtered the whole day of timestamps three times (O(n) per request; with an rpd of millions that is a CPU DoS). Timestamps are now kept sorted in a `VecDeque`; expiry pops from the front and window counts use binary search.
- Read-evaluate-increment in `enforce_in_memory_rate_limit` happens under one lock, so concurrent requests cannot both pass a limit that only one of them fits in (JS was single-threaded; a naive multi-threaded port would race here).

## `modules/rate_limit_redis.rs`
- The PBKDF2 derivation (20k iterations by default) ran synchronously on the event loop on every cache miss. It now runs on the blocking pool so a burst of new keys cannot stall the async workers.
- Concurrent cache misses for the same key share one derivation (single-flight); before, N parallel requests with a new key ran N PBKDF2 derivations.
- The hash cache is a real LRU with TTL (O(log n) touch) instead of a delete/re-set on a `Map`, with the same size/TTL env knobs.

## `modules/request_intake.rs`
- `memoryProfileCooldowns` gained one entry per request id and was never pruned (unbounded growth when `REQUEST_MEMORY_PROFILE_LOG_COOLDOWN_MS` > 0). Expired entries are now dropped once the map passes 4096 keys.
- A missing `Content-Length` is "unknown length" (see `request_queue`), so chunked bodies are read instead of being treated as empty.
- JSON parse of a body that is not valid UTF-8 matches the TS (`toString('utf8')` replaces bad bytes) instead of failing earlier in the decoder.

## `modules/request_queue.rs`
- A permit is an RAII guard: releasing twice (possible with the TS closure) would decrement `running` for someone else's slot and over-admit.
- When a dequeued waiter was rejected by the memory guard, the TS `release()` did not wake the next waiter, so the remaining queue stalled (forever on the body-read lane, which has no max wait) even though slots were free. Dispatch now continues to the next waiter.
- A waiter whose caller went away (dropped future / client disconnect) is removed from the queue, and a permit handed to a waiter that is already gone is passed on instead of leaking the slot.
- `parseContentLengthHeader(undefined)` returned 0 (`Number('')`), so a request without `Content-Length` (chunked upload) was treated as an empty body and its body was never read. A missing/blank header is now "unknown length" (None).

## `modules/responses_compaction.rs`
- Decryption requires the full 16-byte GCM tag and a 12-byte IV. Node's `setAuthTag` accepted truncated tags (down to 4 bytes) since no `authTagLength` was set, which made forging a compaction token (and so injecting a developer-role message) far cheaper than 2^128.
- A warning is logged once when the built-in development secret is used while `NODE_ENV=production` (anyone knowing the public default could forge tokens).
- UTF-16 truncation never splits a surrogate pair (the TS could emit lone surrogates).

## `modules/responses_history.rs`
- The in-memory cache is also bounded by bytes (`RESPONSES_HISTORY_MEMORY_MAX_BYTES`, default 64 MiB), not only by entry count: 128 entries of multi-megabyte inputs could hold gigabytes. Entries larger than the budget are kept in Redis only.
- Overlap detection between the stored history and a replayed input is O(n+m) (KMP over per-item hashes, confirmed by full string comparison) instead of O(n*m) string comparisons, and each item is serialized once for both the overlap check and the storage-size accounting.
- Redis `EX` values are whole seconds (a fractional env value made every SET fail).
- Redis failures are logged by error kind only, never with stored content.

## `modules/tier_manager.rs`
- `saveTiers` calls are serialised: concurrent saves could leave the in-memory cache holding one version while the file/Redis held another.
- The temp file name for the atomic write includes a process-wide counter, so two saves in the same millisecond can no longer write to the same temp path.
- Redis writes (HSET new field + DEL legacy key) go out as one MULTI/EXEC.

## `modules/token_estimation.rs`
- The data-URL scan runs on the linear-time `regex` engine (no backtracking blow-up on multi-megabyte inline payloads) and counts the stripped text length without building the replaced string.

## `modules/typeguards.rs`
- `isModel(null)` / a `null` entry inside `data.data` threw a TypeError in TS (`typeof null.id`); here non-objects are simply "not a model".

## `modules/user_data.rs`
- API keys come from the OS CSPRNG (`OsRng`), 32 bytes hex like the TS; a (never expected) collision with an existing key is regenerated instead of silently overwriting that key's record.
- Key generation is one atomic `update_with_lock` read-modify-write. The TS loaded, checked and saved separately: two concurrent generations for one user could both pass the duplicate check, and usage updates landing in between were overwritten.
- Key records are never compared byte-by-byte: lookups go through the keyed-hash (`RandomState`) map, so there is no secret-dependent comparison to time.
- The key's PBKDF2 log id (`hashToken`) is only computed when a log line needs it and runs on the blocking pool (it is deliberately slow, ~20k iterations); the TS computed it on the event loop for every validation.
- `validateApiKeyAndUsage` normalizes a copy of the record. The TS mutated the cached keys object in place (a read path writing into shared state).
- Usage counters that are strings or negative no longer corrupt accounting: the TS did `(tokenUsage || 0) + n`, which string-concatenated `"5" + 10 = "510"` and dropped cost for string costs. Non-finite token counts (`Infinity`) are rejected (the TS accepted them and persisted `null`).
- A tier's `soft_rpd: null` means "no daily target" (the TS turned `null` into a target of 0 and warned on the first request of every day), and an `rpd` of 0 or null is "no hard cap" in the warning text, matching how the limiter treats 0.
- The pricing cache refresh is single-flight, and an empty result (no priced models yet) is retried at most every 5s instead of on every request (which recomputed dynamic pricing for every model on every usage update).
- An exhausted token budget is flagged (`ApiKeyValidation::limit_reached`) so the auth middleware answers 429. The TS middleware looked for the substring "limit reached" in "Token limit (N) reached ...", which never matched, so clients got 401 (as if the key were invalid) instead of 429.
- Malformed records (non-object entries, models without ids) are skipped instead of throwing TypeErrors.
- `resetUserUsageAccounting` with an unparseable timestamp returns an error ("Invalid time value", as JS threw) instead of panicking.
- Throughput: every usage update cloned, normalized, preservation-merged and re-serialized the whole keys JSON (and rewrote the preservation mirror) under the update lock, one request at a time. Updates now go through the data manager's group commit (`DataManager::update_coalesced`): updates queued while one commit runs are applied together in arrival order in the next commit, so counters stay exact and each call still returns only after its change is in the cache (the limit checks see it). `USAGE_UPDATE_COALESCING=0` restores one commit per call.

## `modules/video_ownership.rs`
- The TS kept no record of who started a video job. Any authenticated key that knew a video id could read its status, download its content, delete it or remix / extend it through the gateway's provider keys, and `GET /v1/videos` listed every job on the provider key, including other users' jobs. Every job id the gateway hands out is now recorded with the user id that created it, and the video routes only serve it to that user (or an admin). Other ids answer 404 exactly like an unknown id, so the response does not reveal that the job exists.

## `modules/video_request_cache.rs`
- A TTL is a whole number of milliseconds (`u64`); absurd values (e.g. `1e30`) saturate instead of producing a float TTL that Redis `PX` rejects.

## `providers/deepseek.rs`
- The TS used axios without any timeout, so a stalled DeepSeek connection hung the request forever. Non-streaming calls now use `UPSTREAM_TIMEOUT_MS` (default 30s); streaming/passthrough calls bound the time to headers with it and streams fail after the same idle time between chunks (no total timeout, long streams are not cut).
- The TS split every network chunk on `\n` without carrying partial lines over, so an SSE line split across two TCP reads was silently dropped (lost tokens/tool-call deltas, or a lost `[DONE]`). Lines are now buffered across chunks (bounded at 64 MiB), UTF-8 is decoded across chunk boundaries, and CRLF line endings work.
- Streaming HTTP errors reported only axios' generic "Request failed with status code N" (the body was an unread stream). The upstream `error.message` (64 KiB body cap) is now used when present, so classifiers see e.g. "Insufficient Balance".
- A response without message content (tool-call-only replies) produced the literal text "undefined"/"null" (`String(undefined)` / `JSON.stringify(null)`); it is now "" like the OpenAI client.
- Non-streaming bodies are read with the same size cap as the OpenAI client.
- The API key is redacted from error messages; error logs carry no request headers.
- The constructor cannot panic: an empty key yields a client whose calls fail with "DeepSeek API key is required" (`try_new` returns it directly).

## `providers/gemini.rs`
- The API key is sent in the `x-goog-api-key` header instead of the `?key=` query string, so it no longer appears in URLs (proxy/access logs, reqwest error text).
- The catalog auth-failure cache was keyed by the first 12 characters of the key (`AIzaSy` + 6 chars), so two keys sharing that prefix poisoned each other; it is now keyed by a SHA-256 fingerprint of the full key. A non-numeric `GEMINI_CATALOG_AUTH_FAILURE_CACHE_MS` made the TS cache entry never expire (`Math.max(30000, NaN)`); it now falls back to the default.
- `sendMessage` fetched every `fileData.fileUri` in `message.parts` / message contents with no SSRF guard and no size cap, and the fetched data never reached the request (type-less parts map to `{text:''}` in `toGeminiContent`). The fetch is removed: same request body, no server-side requests to user-supplied URLs.
- Response bodies are read with a size cap (`PROVIDER_MAX_RESPONSE_BYTES`, 64 MiB) and an idle timeout between chunks (`UPSTREAM_TIMEOUT_MS`); the TS `response.json()` had neither. The SSE line buffer has the same cap. Error bodies are capped at 64 KiB.
- ListModels only read the first page (50 models), so models beyond it never got token limits or method checks; the catalog now asks for `pageSize=1000` and follows `nextPageToken` (up to 10 pages). Concurrent cold-cache requests for one key share a single ListModels call.
- In streaming, the remote-media pre-check error was re-wrapped by the generator's own catch, giving `Gemini API stream call failed: Gemini API stream call failed: ...` and dropping `requestRetryWorthless`/`clientMessage`. It is now classified like a Gemini "cannot fetch content" rejection (single prefix, `requestRetryWorthless: true`).
- Malformed input no longer throws `TypeError`s: a `null`/non-object content part maps to `{text:''}`, an `image_url` part without a string URL to `{text:''}`, and a non-array, non-string `content` fails with a normal provider error.

## `providers/handler.rs`
- Provider clients are built from the provider's current `apiKey`/`provider_url` (the TS cached the key and URL seen at startup, so rotated keys were ignored until restart). Clients are cached per provider/kind/url/key-hash so a client's learned state is reused.
- A provider client that cannot be constructed (e.g. missing API key) fails that attempt and the loop moves on; in the TS the constructor threw out of the whole request.
- `provider_urls[modelId]` applies to streaming as well (the TS ignored it there).
- A non-streaming result with no text, tool calls or reasoning is recorded as a failed attempt in the stats (the TS recorded it as a success, resetting the error streak of a provider that only returns empty bodies).
- Non-streaming attempts honour `REQUEST_DEADLINE_MS` (bounded by the time left) instead of only checking it between attempts.
- A cooldown wait sleeps at least `min(cooldown, 50ms)`; with early wake-up the TS could wake after 0-1ms over and over and spin through the candidate list (and Redis) until the cooldown really expired.
- Streaming: once visible output was sent to the caller, a mid-stream failure ends the stream with the error instead of failing over (the TS appended a second provider's full answer to the first one's partial output).
- The simulated stream for non-streaming providers makes one non-streaming attempt on the selected provider (stats, cooldowns and overrides included). The TS ran a whole nested `handleMessages` (new provider selection, message overrides dropped, stats charged to the wrong provider, and up to N x N attempts).
- Simulated chunks split on characters (the TS split UTF-16 units and could cut a surrogate pair).
- Response samples store a short hash of the caller's API key (`apiKeyHash`) instead of the raw key, which the TS persisted into providers data.
- Provider error text is redacted (`sanitize_provider_error_text`) before it is persisted as `lastError`, logged, or used in the final error message.
- Per-model response samples are capped at 1000 (newest kept) when stats are flushed; the TS let them grow without bound when Redis was the store.
- `PROVIDER_COOLDOWN_MS`, `PROVIDER_DISTRIBUTED_LEASE_MS`, `MODEL_CAPS_REFRESH_MS` that parse to NaN fall back to their defaults (NaN disabled every comparison).
- [`MessageHandler::flush_all_provider_stats`] lets shutdown write buffered stats.
- A stats flush drains the whole buffered backlog (bounded by `PROVIDER_STATS_BUFFER_MAX_PENDING`) and parses/writes each touched provider once; with 32 updates per flush and a full provider parse per update, sustained load overflowed the buffer and dropped stats (measured: ~40% dropped at 100 parallel).
- Dropping a [`HandlerStream`] aborts its task at once (queue slot and upstream connection released even while waiting on the provider); the TS generator kept running until its next `yield`.
- The in-process API-key cooldown map is keyed by a SHA-256 prefix instead of the PBKDF2 `hashToken` (one PBKDF2 run per candidate per request on a cold cache); Redis keys still use `hashToken`, so they match the TS fleet.
- The providers snapshot counts response samples instead of copying them and keeps the selection score computed from the windowed samples (same score as the TS).
- Failure handling is shared by both paths; an attempt that hits the Gemini rate-limit budget still records its stats and auth cooldowns.

## `providers/imagen.rs`
- The API key goes in the `x-goog-api-key` header instead of the `?key=` query.
- Upstream error text quoted in errors is scrubbed of the API key and capped (64 KiB read; the TS already cut generateContent/generateImages errors to 200 chars).
- Response bodies are size-capped (`PROVIDER_MAX_RESPONSE_BYTES`) and read with an idle timeout; request headers are bounded by `UPSTREAM_TIMEOUT_MS`.
- The model catalog follows `nextPageToken` (`pageSize=1000`, up to 10 pages); the TS read only the first page, so Imagen models past it were never found.
- The catalog cache key no longer holds the raw API key (SHA-256 fingerprint).

## `providers/openai.rs`
- Upstream HTTP errors were logged with `console.error(msg, axiosError)`, which prints the request config including the `Authorization: Bearer <provider key>` header. Logs now carry only the sanitized message/status/body.
- The provider's own API key is redacted from every error message this client returns or logs (some OpenAI-compatible upstreams echo the full key in their error text, which then reached API clients and logs). Logged URLs are sanitized too.
- reqwest error texts drop the request URL so a key in an endpoint query string never lands in an error message.
- Non-streaming response bodies are read with a size cap (`OPENAI_MAX_RESPONSE_BYTES`, default 256 MiB) instead of unbounded buffering; error bodies of streaming requests stay capped at 64 KiB as in the TS.
- The SSE line buffer is capped (64 MiB without a newline is dropped with a warning).
- Streams decode UTF-8 across chunk boundaries (the TS decoded each network chunk on its own, corrupting multi-byte characters split between chunks).
- Streaming requests bound time-to-headers and the idle time between chunks (`OPENAI_TIMEOUT_MS` / `UPSTREAM_TIMEOUT_MS`, the budget axios applied as a socket timeout) instead of a total timeout, so long streams are not cut.
- `unsupportedParamsByModel` is bounded (1024 models x 64 params) so upstream error texts cannot grow it without limit.
- "Unexpected response structure" logs are truncated and sanitized (the TS dumped whole bodies, which can be many MB of base64).
- The constructor cannot panic: invalid arguments (no key and no endpoint, or a non-`sk-` key without an endpoint) produce a client whose calls fail with the same error message the TS constructor threw (`try_new` returns it directly).

## `providers/openrouter.rs`
- Streaming split every network chunk on `\n` without carrying partial lines over, so an SSE event cut across two TCP reads was dropped (lost tokens / tool-call deltas), and multi-byte UTF-8 characters split across reads were corrupted. Lines are now buffered across chunks (bounded by `PROVIDER_MAX_RESPONSE_BYTES`) and decoded whole. A trailing `\r` (CRLF framing) is stripped, so `data: [DONE]\r` ends the stream with the final chunk instead of being skipped.
- Streaming HTTP errors were reported as `Request failed with status code N`, because axios hands a stream (not the body) for `responseType: 'stream'`; the upstream error body is now read (capped at 64 KiB), so the real message reaches the client and the tool-use / billing classifiers.
- Remote images are fetched with `modules::image_fetch` (connect-time DNS rebinding protection, IPv6/NAT64/6to4/Teredo private ranges, capped redirects and size), and at most 8 at a time instead of one after another. The TS copy had its own weaker check.
- Response bodies are size-capped and read with an idle timeout.
- The caller's message is no longer mutated (the TS rewrote `message.messages` image parts in place).
- A non-string `error.message` in an error body no longer crashes with a `TypeError` (`message.toLowerCase`); it is stringified.

## `routes/admin.rs`
- Security: the client IP used by the open `/keys` limiter (and the admin route limiter's fallback key) comes from `middleware_factory::extract_client_ip`, which honours `X-Forwarded-For` / `X-Real-IP` only from a trusted proxy peer. The TS trusted `X-Forwarded-For` from anyone, so a client could rotate the header to get a fresh rate-limit bucket on every request of the unauthenticated endpoint (and write any `sourceIp` into the key log).
- Security: `/keys` also checks the size of the raw body it read against the cap (the TS only checked `Content-Length` and the re-serialized JSON, so a chunked body without `Content-Length` was parsed whatever its size).
- Security: `admin-keys.jsonl` (raw provider keys) is created with mode 0600 on Unix, and appends / rotation / migration are serialized by a lock (concurrent TS appends could interleave with a rotation).
- The PBKDF2 key identifier (`apiKeyHash`, 100 000 iterations) runs on the blocking pool and is cached (bounded, keyed by SHA-256 of the key, never the raw key); the TS ran it synchronously per key on the event loop, so listing many keys stalled the whole server.
- `/api-keys/*` answer 400 `Invalid JSON payload.` for a body that is not JSON (the TS let the parse error fall into the 500 handler).
- `/api-keys/rotate` reports the key it actually created (the TS searched the new key list for any new key of the same user, which could pick a key created concurrently); with the selected key gone it still answers 409.
- Security: revoking or rotating a key really retires it. The data manager's key preservation (on unless `KEYS_ALLOW_DESTRUCTIVE_SYNC=1`) restores every key that disappears from the keys file, so the TS `delete` was undone on save: a "revoked" key (or the old key of a rotation) stayed valid. With preservation on, the record is now kept as a tombstone (`disabled: true`, `revokedAt`), which authentication refuses and which the selectors, listings, tier usage and metrics treat as gone; with destructive sync allowed the record is deleted as before.
- Key records that are not objects are skipped by the listings and summaries (the TS threw a TypeError and answered 500).

## `routes/anthropic.rs`
- A handler failure after every provider failed ("Failed to process request: ... Last error: ...") is always the 503 overload answer. The TS tested for `Unauthorized` / `Rate limit exceeded` first, so a provider-side 401/429 in the last error was relayed to the client verbatim (provider error text) as if the client's own key were bad or rate limited.
- A `messages[0]` that is not an object is a 400 (`First message must have role 'user'.`) instead of a TypeError 500.

## `routes/gemini.rs`
- A handler failure after every provider failed ("Failed to process request: ...") is always the 503 answer; the TS relayed a provider-side `Unauthorized` text from the last error as the client's own 401.
- Security: an upstream Interactions API failure is answered with a generic message; the TS relayed the upstream error body (`Gemini Interactions API failed: [...] <body>`) to the client whenever it happened to contain `Invalid` / `Unauthorized`.
- `audio` is attached to the last message only when `generationConfig` gives a response MIME type or a voice. The TS always attached `{ format, voice }` (both undefined), and since the handler treats any `audio` object as a request for audio output, every plain-text generateContent call required the `audio_output` capability and failed with 500 on text models.
- The interaction token KDF (scrypt) runs on the blocking pool.
- `/interactions` works at all: the TS `scryptSync(key, secret, 32, { N: 2^15, r: 8 })` needs 32 MiB, over Node's / Bun's default `maxmem`, so every create and poll threw `memory limit exceeded` and answered 500. `modules::interactions` computes the same scrypt hash without that cap (tokens keep the TS byte format).

## `routes/groq.rs`
- A body that `extractMessageFromRequestBody` rejects (`Request parse failed: ...`, e.g. no `messages` array or no `model`) is a 400 `invalid_request_error` (`code: 'invalid_request'`); the TS fell through to the 500 handler.
- A handler failure after every provider failed ("Failed to process request: ...") is always the 503 answer; the TS relayed a provider-side `Unauthorized` / rate-limit text from the last error as the client's own 401 / 429.

## `routes/models.rs`
- A key whose billing-period token budget is used up answers 429 (as the auth middleware does after its batch-2 fix). The TS tested the message for `"limit reached"`, which never matched its own `"Token limit (N) reached ..."` message, so it answered 401.
- The live SSE loop stops as soon as the client disconnects (the TS polled until the next write noticed, rebuilding the payload — including an API-key validation — every `MODELS_LIVE_POLL_MS` for clients that were already gone).
- The "has the catalog changed" signature is kept as a 64-bit hash plus length of the serialized catalog instead of the whole serialized string.
- Success bodies are serialized with `JSON.stringify` number formatting, so a catalog value such as `1.0` is sent as `1` like the TS did.

## `routes/native_providers.rs`
- Security: redirects from the upstream are not followed (the TS `fetch` followed them, re-sending `x-api-key` / Gemini's `?key=` to whatever host the upstream named and relaying responses from internal addresses). A redirect counts as an upstream failure.
- Security: besides the TS deny list, `cookie`, `api-key` (the client's own credentials), `accept-encoding`, `expect`, `proxy-connection`, headers nominated by `Connection`, and the proxy identity headers (`forwarded`, `x-forwarded-*`, `x-real-ip`, `cf-connecting-ip`, `true-client-ip`) are not forwarded upstream.
- Security: the upstream URL is resolved as a path on the provider's origin and must stay on it, so no client-controlled sub-path can change the upstream host.
- Security: a query parameter carrying the client's own AnyGPT key (e.g. `?key=`, `?api_key=`) is dropped before the query goes upstream (Gemini's `key` was already replaced; other families forwarded it to the provider).
- Security: transport error messages never contain the upstream URL (Gemini's carries the provider key).
- Upstream bodies are read with an idle timeout (`NATIVE_UPSTREAM_IDLE_TIMEOUT_MS`, else `PROVIDER_STREAM_IDLE_TIMEOUT_MS`, default 90 s); the TS waited forever on a stalled upstream body. The connect/headers timeout stays `UPSTREAM_TIMEOUT_MS`.
- Streaming stops reading the upstream as soon as the client disconnects (usage seen so far is still accounted and the history entry still saved).
- Once bytes have been streamed to the client, a mid-stream upstream failure ends the response instead of failing over (the TS would retry the next provider and append its output, headers and status to the half-sent response), and the crash handler no longer writes a JSON error into a started stream.
- Non-JSON, non-SSE bodies (audio, files) are streamed chunk by chunk instead of buffered whole.
- A trailing SSE event without the final blank line is still processed (the TS dropped it, losing the last rewritten event and its usage).
- A failed usage update after a successful upstream answer is logged instead of turning the relayed answer into a 502.
- Upstream error bodies are read for logging up to 1 MiB.
- The query string is forwarded whole (the TS split on every `?` and dropped everything after a second one).
- Non-strict Responses normalization only rewrites assistant content parts to `output_text`; the TS also rewrote user / system `input_text` parts, which the Responses API rejects.
- The provider cooldown map is bounded (10 000 entries); the TS map grew with every distinct provider/model pair, and model ids come from clients.
- The PBKDF2 hashes for owner scopes / provider pins run on the blocking pool.
- JSON passthrough answers carry one `Content-Type`; the TS compat's case-sensitive `getHeader` missed the copied `content-type` and added `Content-Type` too, so clients got `application/json, application/json`.

## `routes/ollama.rs`
- A handler failure after every provider failed ("Failed to process request: ...") is always the 503 answer; the TS relayed a provider-side `Unauthorized` / rate-limit text from the last error as the client's own 401 / 429.

## `routes/openrouter.rs`
- A body that `extractMessageFromRequestBody` rejects (`Request parse failed: ...`) is a 400 (`code: 'invalid_request'`); the TS answered 500.
- A handler failure after every provider failed ("Failed to process request: ...") is never relayed as the client's own 401 / 429 (the TS forwarded the provider's `Unauthorized` / rate-limit text); the 402 credits check and the 503 answer keep their TS order.

## `routes/openai/media.rs`
- Video ids are percent-encoded in every upstream path (status and content put a client- or upstream-controlled id into the URL raw, so `..`, `?` or `#` in an id could reach other upstream endpoints with the gateway's provider key).
- Upstream bodies are bounded: JSON / text bodies are capped at `PROVIDER_MAX_RESPONSE_BYTES`, error bodies at 64 KiB, and every body read has an idle timeout; video content, TTS audio and OpenAI embeddings are streamed to the client instead of being buffered whole (`arrayBuffer()`).
- Provider keys are redacted from upstream error text forwarded to clients.
- Billing: Gemini embeddings are now billed (the TS returned before billing); video jobs are billed per second of the duration the provider reports for the produced video (falling back to the requested / model-default duration); edits / extensions / remixes are billed under the resolved billing model (the request's model, else the model on the upstream video object) instead of the raw alias, and no longer go unbilled when the request has no prompt.
- Plan checks: `/images/edits`, `/videos/edits`, `/videos/extensions` and remixes that name a model now enforce the caller's plan like the other media routes.
- `updateAudioProviderSignal` no longer rewrites the providers file after every successful audio request when there is nothing to clear, and updates under the data manager's lock instead of load / mutate / save (which could drop concurrent provider updates).
- Gemini TTS uses the provider entry's configured base URL (the TS always called the public Gemini endpoint, bypassing a configured proxy / regional endpoint).
- Streams stop reading upstream when the client disconnects.

## `routes/openai/mod.rs`
- The router-level `authAndUsageMiddleware` no longer runs in front of `GET /keys/me` and `GET /keys/me/live`. HyperExpress-compat applies router middleware to every route regardless of registration order, so in the TS those routes were still blocked once a key ran out of quota, contrary to their intent ("keep key-inspection routes available after quota/rate exhaustion"). They keep `authKeyOnlyMiddleware`.
- `POST /generate_key` no longer runs the auth middleware twice (router-level and route-level both applied in the TS).

## `routes/openai/support.rs`
- `parseChatCompletionsRequestBody` raw fallback: the TS re-encoded a base64 text body through `Buffer.from(text, 'base64')`, silently dropping invalid characters; the same lenient decode is kept, but the `[RawFallback]` logs no longer print body sizes at info level for every request (debug level instead).
- Errors are classified from typed Rust errors (queue/memory backpressure, invalid JSON, plan access) instead of duck-typed fields, so every route maps them the same.

## `routes/openai/text/chat.rs`
- Requests with `response_format` `json_object` / `json_schema` no longer get the provider's reasoning folded into `content` as a `<think>` block, which made the JSON-mode content unparseable (the TS `testOpenAISdk.ts` JSON-mode check failed against the TS server for this reason).
- Once reasoning has been streamed, the placeholder reasoning the provider client attaches to `response.completed` ("Planning the response ..." / "Selecting the best tool ...") or a repeat of the whole reasoning so far is dropped; the TS appended it, so streamed content ended with a second `<think>` block.
- `finish_reason: "completed"` (the Responses-API status some providers report) is returned as `"stop"`, a valid chat-completions finish reason.

## `routes/openai/text/deployments.rs`
- `Request parse failed: ...` validation errors answer 400 instead of 500.
- The route-level auth middleware is not run a second time (the router-level one already ran).

## `routes/openai/text/errors.rs`
- `Request parse failed: ...` (message validation in `extractMessageFromRequestBody`) maps to 400 `Bad Request: ...` instead of 500.

## `routes/openai/text/interactions.rs`
- The poll route checks the token's model against the caller's plan. Tokens minted through the `interaction` field of `/chat/completions` or `/responses` skipped the plan check that `POST /interactions` applies, so a restricted key could run any deep-research model.
- Token minting/verification (scrypt) runs on the blocking pool instead of the request task.

## `routes/openai/text/responses.rs`
- Continuing a thread with `previous_response_id` sent only the new input items to the provider (`message.content = mergedHistory.inputDelta`) while also dropping `previous_response_id`, so the model never saw the earlier turns. The provider now gets the merged history (`mergedHistory.input`); storage still keeps the delta.
- Streamed `response.output_text.delta` and `response.reasoning_summary_text.delta` events used `output_index: 0` even when a reasoning or compaction item came first, so SDK stream accumulators appended text to the wrong output item. They now use the index the item was announced with.
- Once reasoning has been streamed, the placeholder reasoning the provider client attaches to the upstream `response.completed` (or a repeat of the whole reasoning so far) is not appended; the TS added it to the real summary (doubling it when the texts matched) in the `.done` events and the completed reasoning item.
- The unreachable second `requestBody.interaction` branch (the field is cleared just before it) is not ported.

## `server/add_provider.rs`
- The provider list is updated with `update_with_lock` after the model fetch. The TS loaded the list, spent up to 10 s fetching models, then saved its stale copy, silently discarding every provider stats / error update written meanwhile.
- The models response body is capped (32 MiB) instead of being buffered whole, and an upstream error body is logged truncated and with credentials redacted.
- Only `http`/`https` base URLs are fetched; the `Authorization` header uses the trimmed key (an untrimmed key with a newline made the request itself fail).

## `server/bootstrap.rs`
- Shutdown now flushes what the TS lost on `process.exit`: debounced keys/providers file writes, buffered provider stats, coalesced usage updates and queued error log entries.
- `PORT_RETRY_COUNT=0` disabled nothing outside production: `parseInt(..) || default` turned 0 back into the default (10). 0 is honored now.
- An invalid `models.json` was overwritten with the default without a copy; it is now backed up first (`<file>.invalid-<timestamp>.bak`), like keys.json.
- The keys file is recognized by its configured path (`API_KEYS_FILE`), not by the basename `keys.json`: a keys file with another name was treated like models.json and overwritten with `{}` when it failed to parse.
- A failure to register the WebSocket endpoints can't happen at runtime any more (registration is infallible), so the TS warning path is gone.
- `Type=notify` units get real `READY=1` / `STOPPING=1` / watchdog pings (`server::sd_notify`); the TS never notified systemd.
- The process cluster primary creates the JSON files before spawning workers, so workers no longer race each other creating them (see `launcher`).

## `server/launcher.rs`
- The supervisor exits as soon as every worker is gone after a shutdown signal (the TS waited out the whole `SHUTDOWN_TIMEOUT_MS`).
- The process-mode primary creates models.json / keys.json before spawning workers (the TS workers raced each other creating them).
- Workers report `clusterWorker`/`clusterWorkerIndex`/`clusterWorkerCount` to the fleet registry (the TS launcher set only `BUN_WORKER_*`, so the fleet metadata always said `clusterWorker: false`).
- The launch lock is created with `O_EXCL` and released on every exit path of the supervisor, and a lock held by a dead pid is reclaimed (as in the TS).

## `support/compat.rs`
- `x-forwarded-for` / `x-real-ip` are only trusted when the TCP peer is a loopback or private address (i.e. a local reverse proxy), or when `TRUST_PROXY_HEADERS=1`. The original trusted them from anyone, which let clients spoof their IP and dodge per-IP rate limits. `TRUST_PROXY_HEADERS=0` disables trusting them entirely.
- Streaming writes apply backpressure (bounded channel) instead of buffering without limit, and a closed client connection is visible via `Response::is_client_closed()`.
- WebSocket upgrades echo the client's first requested subprotocol in `Sec-WebSocket-Protocol`, as `Bun.serve`'s `server.upgrade()` does (without it, browsers and tungstenite clients that request a subprotocol abort the handshake). Unlike Bun, a protocol that carries a credential (`openai-insecure-api-key.*`, or any containing `api-key`/`apikey`/`token`/`secret`) is never echoed; the next offered protocol is chosen instead.
- WebSocket routes can set their own inbound message size limit and queue depths (`Server::ws_with_options`); `Server::ws` keeps the defaults (50 MiB messages, 256-message queues each way).

## `ws/realtime.rs`
- Text frames the client sent before the upstream was open were buffered as `Buffer`s and so flushed upstream as *binary* frames (OpenAI rejects those); the buffer now keeps each frame's type.
- Upstream binary frames were forwarded to the client as (lossy UTF-8) text; they are now forwarded as binary.
- Close codes are propagated: an upstream close frame's code/reason reaches the client (instead of always 1000) and the client's code reaches the upstream (instead of an empty close frame). Codes that may not be sent on the wire (1005/1006/1015, out-of-range) become 1000 towards the client and 1001 (going away) towards the upstream. An upstream error or abnormal drop mid-session closes the client with 1011 instead of 1000.
- Unbounded buffering: Bun's `ws.send` and the `ws` client queue without limit when the other side reads slowly. The relay now awaits each send on bounded queues (64 frames per direction), so a slow reader pushes back through TCP onto the fast writer instead of growing memory.
- The pre-connection buffer was capped only by message count (100 x 16 MiB); it is now also capped by total bytes (32 MiB), and overflowing it after authentication (while the upstream is still connecting) closes the session with an error instead of silently dropping frames (which corrupted the session).
- Inbound frames are capped at `REALTIME_MAX_MESSAGE_BYTES` (default 16 MiB, Bun's default `maxPayloadLength`; the compat default is 50 MiB): bigger ones close the client with 1009. Upstream frames are capped the same way.
- The model id was concatenated into the upstream URL unencoded (`&`, `#`, `/`… could inject query parameters or change the target); it is now query-encoded, and a provider URL that already has a query string gets `&model=` instead of a second `?`.
- The usage-update failure log contained the client's full API key; it now logs a redacted form.
- An exception from key validation (e.g. storage failure) left the TS promise rejected and the client hanging; it now sends a `server_error` and closes.
- On a missing/invalid key the TS sent two error events (the specific one and a generic "Authentication failed."); only the specific one is sent.
- A provider record without an `id` threw inside the selection (client hung); it is now treated as an empty id.
- `Bearer` is matched case-insensitively and the key is trimmed; browser clients can authenticate with the `openai-insecure-api-key.<key>` subprotocol (they can't set headers).
- The client's own key, query string and subprotocols are never forwarded upstream (only the provider key is sent), and a credential-bearing subprotocol is never echoed back in the handshake (see `compat::select_ws_subprotocol`).

## `ws/ws_server.rs`
- Video jobs started over `/ws` are put in the video request cache, so they can be polled at `GET /v1/videos/:id` (the TS never cached them).
- Rate-limit bypass: the TS cached the shared Redis snapshot per connection for 150 ms and admitted every message in that window against the cached counts without incrementing them, so a burst (or many connections) could exceed the tier's `rps`. Every message now increments the shared counters.
- Off-by-one in the shared (Redis) limit: the counters are read after this message's increment, but were compared with `>=`, so a tier admitted only `limit - 1` messages per window (`rps: 1` rejected everything once Redis was up). They are compared with `>` now, matching the per-connection fallback.
- Streaming chat could select a provider in passthrough mode, whose raw SSE the WS loop ignored (the client got an empty completion); passthrough is disabled here.
- A non-string `model` threw inside the message handler (unhandled rejection, the client never got an answer); it is now a `bad_request`.
- `UPSTREAM_TIMEOUT_MS` that isn't a number gave a `NaN` timeout; it falls back to 120000 ms.
- Inbound messages are capped at `WS_MAX_MESSAGE_BYTES` (default 16 MiB, Bun's default `maxPayloadLength`, which the TS relied on); bigger ones close with 1009.
- Messages of one connection are still handled concurrently (as the TS event handlers were), but at most `WS_MAX_CONCURRENT_MESSAGES` (default 16) at a time; further messages wait, so one socket can't start unbounded upstream work.
- The rate check of a connection is serialized, so concurrent messages can't both pass a window that only had room for one.
- Broadcast delivery doesn't block on a slow client: each send is bounded by a timeout (2 s) and clients are served concurrently.
