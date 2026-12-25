//! Port of the text routes of `apps/api/routes/openai.ts` (lines 1921–6057): key
//! management, generated images, chat completions, Responses (+ compaction),
//! interactions and the Azure deployments alias.

mod chat;
mod deployments;
mod errors;
mod interactions;
mod keys;
mod responses;

use crate::support::compat::{Handler, Router};


/// `POST /generate_key`, `GET /generated-images/:imageId`, `GET /keys/me`, `GET /keys/me/live`.
pub(crate) fn register_key_routes(router: &mut Router, rate_limit: Handler) {
    keys::register(router, rate_limit);
}

/// Chat completions, Responses, interactions, deployments.
pub(crate) fn register_text_routes(router: &mut Router) {
    chat::register(router);
    responses::register(router);
    interactions::register(router);
    deployments::register(router);
}
