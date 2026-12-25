//! Video job ownership (new in the Rust port; the TS had none).
//!
//! Fixes:
//! - The TS kept no record of who started a video job. Any authenticated key that
//!   knew a video id could read its status, download its content, delete it or remix /
//!   extend it through the gateway's provider keys, and `GET /v1/videos` listed every
//!   job on the provider key, including other users' jobs. Every job id the gateway
//!   hands out is now recorded with the user id that created it, and the video routes
//!   only serve it to that user (or an admin). Other ids answer 404 exactly like an
//!   unknown id, so the response does not reveal that the job exists.
//!
//! Storage: Redis `api:video-owner:<id>` (`SET NX` so an existing owner is never
//! replaced) with a local map fallback (bounded, swept). TTL `VIDEO_OWNER_TTL_MS`
//! (default 30 days, never shorter than the video request cache TTL).
//!
//! `VIDEO_OWNERSHIP_ALLOW_UNOWNED=1` lets non-admins reach ids with no owner record,
//! for a migration window after switching from the TS server (whose jobs have no
//! owner). It is off by default, so ids the gateway never handed out are refused.

use std::time::Duration;

use indexmap::IndexMap;
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::Value;

use crate::modules::db;
use crate::support::compat::Request;
use crate::support::env;
use crate::support::js::now_ms;

const REDIS_KEY_PREFIX: &str = "api:video-owner:";
const DEFAULT_TTL_MS: f64 = 30.0 * 24.0 * 60.0 * 60.0 * 1000.0;
const MAX_LOCAL_ENTRIES: usize = 200_000;
const REDIS_TIMEOUT: Duration = Duration::from_millis(750);

static TTL_MS: Lazy<u64> = Lazy::new(|| {
    let raw = env::finite_or("VIDEO_OWNER_TTL_MS", DEFAULT_TTL_MS);
    let raw = if raw > 0.0 { raw } else { DEFAULT_TTL_MS };
    let cache_ttl = *crate::routes::openai::media::video_cache::VIDEO_REQUEST_CACHE_TTL_MS as f64;
    raw.max(cache_ttl).floor() as u64
});

/// Whether ids without an owner record are served to any authenticated user.
pub fn allow_unowned() -> bool {
    env::flag("VIDEO_OWNERSHIP_ALLOW_UNOWNED")
}

struct Entry {
    owner: String,
    expires_at: i64,
}

static LOCAL: Lazy<Mutex<IndexMap<String, Entry>>> = Lazy::new(|| Mutex::new(IndexMap::new()));

fn key(id: &str) -> String {
    format!("{REDIS_KEY_PREFIX}{}", id.trim())
}

fn set_local_if_absent(id: &str, owner: &str) -> String {
    let now = now_ms();
    let mut map = LOCAL.lock();
    if let Some(e) = map.get(id) {
        if e.expires_at >= now {
            return e.owner.clone();
        }
    }
    map.shift_remove(id);
    let expires_at = now.saturating_add(i64::try_from(*TTL_MS).unwrap_or(i64::MAX));
    map.insert(id.to_string(), Entry { owner: owner.to_string(), expires_at });
    if map.len() > MAX_LOCAL_ENTRIES {
        map.retain(|_, e| e.expires_at >= now);
        if map.len() > MAX_LOCAL_ENTRIES {
            let excess = map.len() - MAX_LOCAL_ENTRIES;
            map.drain(..excess);
        }
    }
    owner.to_string()
}

fn get_local(id: &str) -> Option<String> {
    let mut map = LOCAL.lock();
    let e = map.get(id)?;
    if e.expires_at < now_ms() {
        map.shift_remove(id);
        return None;
    }
    Some(e.owner.clone())
}

/// The owner identity of a request: the authenticated user id.
pub fn request_owner(req: &Request) -> Option<String> {
    req.user_id().map(|u| u.trim().to_string()).filter(|u| !u.is_empty())
}

pub fn is_admin(req: &Request) -> bool {
    req.user_role().as_deref() == Some("admin")
}

/// Record `owner` for `id` unless an owner is already recorded (an existing owner is
/// never replaced). Returns the owner that is on record afterwards.
pub async fn record_owner(id: &str, owner: &str) -> Option<String> {
    let id = id.trim();
    let owner = owner.trim();
    if id.is_empty() || owner.is_empty() {
        return None;
    }
    if let Some(redis) = db::redis_ready() {
        let k = key(id);
        let ttl = TTL_MS.to_string();
        let set = tokio::time::timeout(REDIS_TIMEOUT, redis.set(&k, owner, &["PX", &ttl, "NX"])).await;
        match set {
            Ok(Ok(Some(_))) => {
                set_local_if_absent(id, owner);
                return Some(owner.to_string());
            }
            Ok(Ok(None)) => {
                // Already owned: keep the recorded owner.
                if let Ok(Ok(Some(existing))) = tokio::time::timeout(REDIS_TIMEOUT, redis.get(&k)).await {
                    return Some(set_local_if_absent(id, &existing));
                }
            }
            Ok(Err(e)) => tracing::warn!("[VideoOwnership] Failed to record owner for {id}: {e}"),
            Err(_) => tracing::warn!("[VideoOwnership] Recording owner for {id} timed out"),
        }
    }
    Some(set_local_if_absent(id, owner))
}

/// Record the request's user as the owner of `id` (no-op without an authenticated user).
pub async fn record_owner_for_request(req: &Request, id: &str) {
    if let Some(owner) = request_owner(req) {
        record_owner(id, &owner).await;
    }
}

/// The recorded owner of `id`.
pub async fn get_owner(id: &str) -> Option<String> {
    let id = id.trim();
    if id.is_empty() {
        return None;
    }
    if let Some(o) = get_local(id) {
        return Some(o);
    }
    let redis = db::redis_ready()?;
    match tokio::time::timeout(REDIS_TIMEOUT, redis.get(&key(id))).await {
        Ok(Ok(Some(owner))) => Some(set_local_if_absent(id, &owner)),
        _ => None,
    }
}

/// Give `to` the owner of `from` (for ids derived from an owned job: the provider's
/// effective id, a retried job, a remix or extension of it).
pub async fn inherit_owner(from: &str, to: &str) {
    if from.trim() == to.trim() {
        return;
    }
    if let Some(owner) = get_owner(from).await {
        record_owner(to, &owner).await;
    }
}

/// Whether `req` may act on job `id`.
pub async fn can_access(req: &Request, id: &str) -> bool {
    if is_admin(req) {
        return true;
    }
    let Some(caller) = request_owner(req) else { return false };
    match get_owner(id).await {
        Some(owner) => owner == caller,
        None => allow_unowned(),
    }
}

/// Keep only the jobs in a provider list response (`{ data: [...] }`) that `req` may see.
pub async fn filter_list_for_request(req: &Request, mut list: Value) -> Value {
    if is_admin(req) {
        return list;
    }
    let Some(items) = list.get_mut("data").and_then(Value::as_array_mut) else { return list };
    let taken = std::mem::take(items);
    let checks = futures::future::join_all(taken.iter().map(|item| async move {
        match item.get("id").and_then(Value::as_str) {
            Some(id) => can_access(req, id).await,
            None => false,
        }
    }))
    .await;
    *items = taken.into_iter().zip(checks).filter(|(_, ok)| *ok).map(|(i, _)| i).collect();
    if let Some(obj) = list.as_object_mut() {
        let data = obj.get("data").and_then(Value::as_array);
        let first = data.and_then(|d| d.first()).and_then(|i| i.get("id")).cloned();
        let last = data.and_then(|d| d.last()).and_then(|i| i.get("id")).cloned();
        if obj.contains_key("first_id") {
            obj.insert("first_id".into(), first.unwrap_or(Value::Null));
        }
        if obj.contains_key("last_id") {
            obj.insert("last_id".into(), last.unwrap_or(Value::Null));
        }
    }
    list
}

#[cfg(test)]
pub(crate) fn clear_local_for_tests() {
    LOCAL.lock().clear();
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use serde_json::json;

    fn req_as(user: Option<&str>, role: &str) -> Request {
        let r = Request::synthetic("GET", "/v1/videos/x", vec![], Bytes::new());
        r.update_auth(|a| {
            a.user_id = user.map(str::to_string);
            a.user_role = Some(role.to_string());
        });
        r
    }

    #[tokio::test]
    async fn owner_is_recorded_once_and_enforced() {
        let alice = req_as(Some("alice"), "user");
        let bob = req_as(Some("bob"), "user");
        let admin = req_as(Some("root"), "admin");
        record_owner_for_request(&alice, "vid_owned_1").await;
        // Bob cannot claim Alice's job.
        record_owner_for_request(&bob, "vid_owned_1").await;
        assert_eq!(get_owner("vid_owned_1").await.as_deref(), Some("alice"));
        assert!(can_access(&alice, "vid_owned_1").await);
        assert!(!can_access(&bob, "vid_owned_1").await);
        assert!(can_access(&admin, "vid_owned_1").await);
        // Unknown ids are refused for non-admins.
        assert!(!can_access(&alice, "vid_never_issued").await);
        assert!(can_access(&admin, "vid_never_issued").await);
        // Derived ids inherit the owner.
        inherit_owner("vid_owned_1", "vid_retry_1").await;
        assert!(can_access(&alice, "vid_retry_1").await);
        assert!(!can_access(&bob, "vid_retry_1").await);
        // Anonymous requests never get access.
        assert!(!can_access(&req_as(None, "user"), "vid_owned_1").await);
    }

    #[tokio::test]
    async fn list_is_filtered_to_the_caller() {
        let alice = req_as(Some("alice-l"), "user");
        record_owner("vid_l_a", "alice-l").await;
        record_owner("vid_l_b", "bob-l").await;
        let list = json!({"object": "list", "data": [{"id": "vid_l_a"}, {"id": "vid_l_b"}, {"id": "vid_l_c"}], "first_id": "vid_l_a", "last_id": "vid_l_c", "has_more": false});
        let out = filter_list_for_request(&alice, list.clone()).await;
        assert_eq!(out["data"], json!([{"id": "vid_l_a"}]));
        assert_eq!(out["first_id"], "vid_l_a");
        assert_eq!(out["last_id"], "vid_l_a");
        let admin = req_as(Some("root"), "admin");
        assert_eq!(filter_list_for_request(&admin, list.clone()).await, list);
    }
}
