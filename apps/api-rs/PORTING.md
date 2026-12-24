# Porting guide: apps/api (TypeScript) -> apps/api-rs (Rust)

The Rust crate is a module-for-module port of `apps/api`. Behaviour must match the
TypeScript original: same routes, request/response JSON shapes, status codes, headers,
SSE framing, env vars and defaults, Redis keys, file formats and log messages (text can
be shortened, meaning must stay). Nothing is dropped. Bugs and security problems may be
fixed; every fix is listed in the file's `//!` header under `Fixes:` and in your report.

## File mapping

`apps/api/modules/fooBar.ts` -> `src/modules/foo_bar.rs`
`apps/api/providers/x.ts` -> `src/providers/x.rs`
`apps/api/routes/x.ts` -> `src/routes/x.rs` (a very large file may become a folder
`src/routes/x/mod.rs` + submodules)
`apps/api/ws/x.ts` -> `src/ws/x.rs`
`apps/api/lib/uws-compat.ts` -> `src/support/compat.rs` (done)

Exported TS functions become `pub fn snake_case_name`. Keep the same parameters in the
same order where it makes sense. Module-private helpers stay private (or `pub(crate)` if
a sibling needs them). Start each file with `//! Port of \`apps/api/...\`.`.

## Already ported (use these, don't rewrite them)

- `crate::support::compat` — Request/Response/Router/Server, mirrors HyperExpress:
  `res.status(400).json(json!({...}))`, `res.set_header(k, v)`, `res.write(bytes).await`
  (returns false when the client left), `res.end(Some(bytes))`, `res.end_str("..")`,
  `res.completed()`, `res.is_client_closed()`, `req.header("x")`, `req.json().await`,
  `req.text().await`, `req.buffer().await`, `req.params`, `req.query_str("k")`, `req.ip`,
  `req.request_id`, `req.path`, auth context via `req.auth()` / `req.update_auth(|a| ..)`
  (`apiKey`, `userId`, `userRole`, `userTokenUsage`, `userTier`, `tierLimits`),
  free-form `req.set_local/local`. Handlers: `compat::handler(|req, res| async move { ..; Ok(()) })`.
  Middleware is just a handler in the stack; the stack stops once the response completes.
- `crate::support::js` — JS semantics: `js_number`, `js_number_str` (`Number(x)`),
  `truthy`, `js_string`, `finite`, `str_trim`, `now_ms`, `now_iso`, `iso_from_ms`,
  `date_parse`, `js_round`.
- `crate::support::env` — env reads: `raw`, `str_opt`, `number(name, default)` (JS
  `Number(process.env.X ?? d)`), `finite_or`, `flag`, `bool_or`, `list`, `is_test`.
- `crate::modules::db` — Redis: `db::redis()` / `db::redis_ready()` return
  `Option<Arc<Redis>>` with `get/set/del/hget/hset/hdel/hgetall/lpush/lrange/ltrim/sadd/
  smembers/pttl/pexpire/incr_by/publish/eval/multi/duplicate/subscribe/on_message`,
  `status()` / `is_ready()`. `db::redis_ready_promise().await`.
- `crate::modules::{redaction, logger, url_guards, http, media_parsing}` — done.
  `http::http_client()` is the shared pooled reqwest client; use it for all upstream
  calls. `http::fetch_with_timeout(builder, None)` applies `UPSTREAM_TIMEOUT_MS`.
- `crate::providers::interfaces` — typed shapes (Provider, Model, IMessage, ...), all with
  `extra` maps so unknown fields round-trip.

- Batch 1 (done, read their `pub` items before writing your own helpers):
  `data_manager` (`data_manager().load(DataType::Keys).await` -> `Arc<Value>`,
  `save`, `update_with_lock`), `tier_manager`, `rate_limit`, `rate_limit_redis`,
  `completion_rate_limit`, `request_queue`, `request_intake`, `fleet_coordinator`,
  `compute`, `worker_pool`, `image_fetch`, `error_classification` (classifiers take
  `&Value`; `DetailedError` + `anyhow_to_value` bridge Rust errors), `error_logger`
  (`log_error(&Value, Option<&Request>)`, `log_anyhow_error`), `provider_identity`,
  `token_estimation`, `openai_responses_format`, `responses_compaction`,
  `responses_history`, `content_extraction`, `validators`, `typeguards`,
  `error_exclusion`, `key_checker`, `generated_image_store`, `video_pricing`,
  `gemini_error_classification`, `gemini_media_validation`, `openai_request_support`
  (SSE parser + heartbeat), `provider_upsert`, `gemini_tool_calling_support`.
- Batch 2 (done): `user_data`, `plan_access`, `key_usage`, `middleware_factory`
  (`run_auth_middleware` etc. return bool = continue), `openai_route_support`
  (`auth_and_usage_middleware_handler()`, `create_rate_limit_middleware()` ->
  `compat::Handler`), `model_updater`, `admin_key_sync`, `openai_route_utils`,
  `openai_provider_selection`, `interactions`, `server::add_provider`, and provider
  clients `providers::{openai::OpenAI, deepseek::DeepseekAI, gemini::GeminiAI,
  openrouter::OpenRouterAI, imagen::ImagenAI}`. Provider errors are anyhow errors
  wrapping `error_classification::DetailedError` with the TS fields (`status`,
  `code`, `retryable`, `providerSwitchWorthless`, `requestRetryWorthless`, ...).
  Note: `ProviderUsage` is f64 — when writing client JSON, emit whole numbers as
  integers (see `providers::gemini::num`) so output matches the TS byte for byte.
- Batch 3 (done): `providers::handler` (`initialize_handler_data()`,
  `handle_messages(&[IMessage], model_id, api_key, HandleOptions) -> HandlerResult`,
  `handle_streaming_messages(Vec<IMessage>, ..) -> HandlerStream` of
  `StreamEvent::{Chunk, Passthrough, Final}`, `get_provider_stats_queue_snapshots()`,
  `message_handler()`; errors are `DetailedError` with the TS final-error fields;
  tier rejection is `plan_access::ModelAccessError`), `gemini_video`,
  `video_request_cache`, `openai_audio`, `routes::{native_providers::native_provider_router,
  models::models_router, openapi::openapi_router}` (plus shared helpers in
  `routes::models` like `apply_route_cors_headers`), `ws::realtime::attach_realtime_web_socket`.
- `providers::interfaces::AiProvider` — the async trait every provider client
  implements (`send_message`, `send_message_stream`, `create_passthrough_stream`).

## Conventions

- Loose TS objects (`any`, `Record<string, any>`) -> `serde_json::Value` / `Map`.
  serde_json is built with `preserve_order`, so key order matches JS insertion order.
  Use typed structs only where the TS had a real interface and it helps.
- Module-level `let`/`const` state -> `once_cell::sync::Lazy` statics with
  `parking_lot::Mutex`/`RwLock` (sync, short critical sections) or `tokio::sync::Mutex`
  (held across `.await`). Env-derived constants -> `Lazy<..>` reading env once (the TS
  read them at import time).
- Never hold a `parking_lot` lock across `.await`.
- `console.log/info` -> `tracing::info!`, `console.warn` -> `tracing::warn!`,
  `console.error` -> `tracing::error!`, `console.debug` -> `tracing::debug!`.
  `logger.x(...)` from `modules/logger.ts` -> `crate::log_info!` etc. (respects LOG_LEVEL).
- `setTimeout`/`setInterval` -> `tokio::spawn` + `tokio::time::sleep/interval`.
- Promises -> `async fn`. `Promise.all` -> `futures::future::join_all`.
- Errors -> `anyhow::Result`. Never panic on user input (no `unwrap()` on parsed input).
  `throw new Error(msg)` that callers catch and read `.message` from ->
  `anyhow::bail!(msg)` and keep the message text identical (callers match on it).
- Errors that carry extra fields (status codes, `code`, etc.) -> a small error struct
  implementing `std::error::Error` that callers can `downcast_ref`.
- JSON data files the TS imports statically (`tiers.json`, `models.json`,
  `openapi.json`, `pricing.json`) -> `include_str!("../../../api/<file>.json")` from
  `src/modules/*.rs` (path relative to the .rs file). Files the TS reads at runtime by
  path stay runtime reads relative to the process cwd (the server runs from `apps/api`).
- Regexes -> `once_cell::sync::Lazy<regex::Regex>`. The `regex` crate has no
  look-around/backreferences; rewrite those with code and keep the same matches.
- Keep public helpers small and testable; add `#[cfg(test)] mod tests` for non-trivial
  pure logic (parsers, normalizers, classifiers, pricing math).

## Working in parallel

You work in your own copy of the crate so other workers' half-finished files don't
break your build:

```
cp -r /home/claude/anygpt-experimental/apps/api-rs /home/claude/work/<you>
cd /home/claude/work/<you>
export CARGO_TARGET_DIR=/home/claude/work/<you>/target
cargo check   # must pass
cargo test --lib <your_module>   # your tests must pass
```

Because `include_str!` paths are relative to the file, symlink the TS app next to your
copy once: `ln -s /home/claude/anygpt-experimental/apps/api /home/claude/work/api`.

Only edit the files you were assigned (you may add submodules under them). If you need a
function from a module that is still a stub, port that function into the stub file
minimally and say so in your report, or add a narrow private helper in your own file.
When finished, your assigned files are copied back into the main tree.

Do not call any `mcp__hearthbot__*` tools. Do not push or commit.

## Report

End with: files written; the public API you exposed (names + one-line purpose); every
bug/security fix you made; any TS behaviour you could not port and why (should be
none); `cargo check` and test results.
