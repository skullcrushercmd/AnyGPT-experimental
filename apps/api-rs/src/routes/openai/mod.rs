//! Port of `apps/api/routes/openai.ts` (the OpenAI-compatible `/v1` router).
//!
//! Layout: `support` (module-level helpers and state of lines 1–1013), `text` (key
//! routes, chat completions, Responses, interactions, Azure deployments) and `media`
//! (audio/images/videos/embeddings, ported separately). The video request cache, the
//! embeddings admission queue and the audio/video helpers of lines 1014–1917 and
//! 6058–6282 live in `media` (one shared cache and queue: the chat/Responses video
//! fallback stores into `media::video_cache`, the admission snapshot reads
//! `media::embeddings_queue()`).
//!
//! Fixes:
//! - The router-level `authAndUsageMiddleware` no longer runs in front of
//!   `GET /keys/me` and `GET /keys/me/live`. HyperExpress-compat applies router
//!   middleware to every route regardless of registration order, so in the TS those
//!   routes were still blocked once a key ran out of quota, contrary to their intent
//!   ("keep key-inspection routes available after quota/rate exhaustion"). They keep
//!   `authKeyOnlyMiddleware`.
//! - `POST /generate_key` no longer runs the auth middleware twice (router-level and
//!   route-level both applied in the TS).

pub mod media;
pub mod support;
pub mod text;

use serde_json::{json, Map, Value};

use crate::modules::openai_route_support::{auth_and_usage_middleware, create_rate_limit_middleware};
use crate::modules::request_queue::request_queue;
use crate::support::compat::{self, Router};

fn snapshot_with(prefix: Vec<(&str, Value)>, snapshot: Value) -> Value {
    let mut m = Map::new();
    for (k, v) in prefix {
        m.insert(k.to_string(), v);
    }
    if let Value::Object(s) = snapshot {
        m.extend(s);
    }
    Value::Object(m)
}

/// `getOpenAiAdmissionQueueSnapshots()`: the shared request-handler lane and the
/// embeddings admission queue.
pub fn get_open_ai_admission_queue_snapshots() -> Vec<Value> {
    vec![
        snapshot_with(
            vec![
                ("lane", json!("shared-request-handler")),
                ("routes", json!(["/v1/chat/completions", "/v1/responses"])),
                ("shared", json!(true)),
            ],
            serde_json::to_value(request_queue().snapshot()).unwrap_or(Value::Null),
        ),
        snapshot_with(
            vec![("lane", json!("embeddings")), ("route", json!("/v1/embeddings")), ("shared", json!(false))],
            serde_json::to_value(media::embeddings_queue().snapshot()).unwrap_or(Value::Null),
        ),
    ]
}

/// Paths that keep only their own key-only auth (see the module `Fixes`).
fn skips_router_auth(path: &str) -> bool {
    let p = path.trim_end_matches('/');
    p.ends_with("/keys/me") || p.ends_with("/keys/me/live")
}

/// The OpenAI-compatible router (mounted at `/v1` and `/v1/v1`).
pub fn openai_router() -> Router {
    // Import-time state of the TS module (the LOG_SENSITIVE_PAYLOADS warning).
    once_cell::sync::Lazy::force(&support::LOG_SENSITIVE_PAYLOADS);
    let mut router = Router::new();
    let rate_limit = create_rate_limit_middleware();

    text::register_key_routes(&mut router, rate_limit.clone());

    // openaiRouter.use('/', authAndUsageMiddleware)
    router.use_at(
        "/",
        vec![compat::handler(|req, res| async move {
            if !skips_router_auth(&req.path) {
                auth_and_usage_middleware(&req, &res).await;
            }
            Ok(())
        })],
    );
    for path in ["/chat/completions", "/responses", "/interactions", "/audio", "/images", "/videos", "/embeddings"] {
        router.use_at(path, vec![rate_limit.clone()]);
    }

    text::register_text_routes(&mut router);
    media::register_media_routes(&mut router);
    router
}
