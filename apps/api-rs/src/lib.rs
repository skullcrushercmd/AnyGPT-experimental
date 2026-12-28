//! AnyGPT API gateway — Rust port of `apps/api`.
#![allow(clippy::too_many_arguments, clippy::type_complexity, clippy::large_enum_variant)]
#![allow(dead_code)]

pub mod support;
pub mod local_models;
pub mod modules;
pub mod providers;
pub mod server;
pub mod routes;
pub mod ws;
