//! The media routes of `apps/api/routes/openai.ts` (lines 6206–8209): text-to-speech,
//! transcription, image generation / edits, the `/videos` family and embeddings, plus
//! the audio listings.
//!
//! Paths are relative to the `/v1` mount. The router-level middleware (auth +
//! usage for every route, the completion rate limit for `/audio`, `/images`, `/videos`,
//! `/embeddings`) is registered by the owner of the `/v1` router, like the TS
//! `openaiRouter.use(...)` calls.
//!
//! Fixes vs. the TS (see also `modules/openai_fallbacks.rs`):
//! - Video ids are percent-encoded in every upstream path (status and content put a
//!   client- or upstream-controlled id into the URL raw, so `..`, `?` or `#` in an id
//!   could reach other upstream endpoints with the gateway's provider key).
//! - Upstream bodies are bounded: JSON / text bodies are capped at
//!   `PROVIDER_MAX_RESPONSE_BYTES`, error bodies at 64 KiB, and every body read has an
//!   idle timeout; video content, TTS audio and OpenAI embeddings are streamed to the
//!   client instead of being buffered whole (`arrayBuffer()`).
//! - Provider keys are redacted from upstream error text forwarded to clients.
//! - Billing: Gemini embeddings are now billed (the TS returned before billing);
//!   video jobs are billed per second of the duration the provider reports for the
//!   produced video (falling back to the requested / model-default duration);
//!   edits / extensions / remixes are billed under the resolved billing model (the
//!   request's model, else the model on the upstream video object) instead of the raw
//!   alias, and no longer go unbilled when the request has no prompt.
//! - Plan checks: `/images/edits`, `/videos/edits`, `/videos/extensions` and remixes
//!   that name a model now enforce the caller's plan like the other media routes.
//! - `updateAudioProviderSignal` no longer rewrites the providers file after every
//!   successful audio request when there is nothing to clear, and updates under the
//!   data manager's lock instead of load / mutate / save (which could drop concurrent
//!   provider updates).
//! - Gemini TTS uses the provider entry's configured base URL (the TS always called
//!   the public Gemini endpoint, bypassing a configured proxy / regional endpoint).
//! - Streams stop reading upstream when the client disconnects.

mod audio;
mod embeddings;
mod images;
mod local;
mod shared;
pub mod video_cache;
mod videos;

pub use embeddings::embeddings_queue;

use crate::support::compat::Router;

/// Register `/audio/*`, `/images/*`, `/videos/*` and `/embeddings` on the `/v1` router
/// (same order as the TS registrations).
pub fn register_media_routes(router: &mut Router) {
    audio::register(router);
    images::register_generations(router);
    videos::register(router);
    embeddings::register(router);
    images::register_edits(router);
    audio::register_listings(router);
}
