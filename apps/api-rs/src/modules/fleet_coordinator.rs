//! Port of `apps/api/modules/fleetCoordinator.ts`.
//!
//! Each API instance writes a heartbeat (JSON snapshot with a TTL) into the Redis hash
//! `api:fleet:instances` every `FLEET_HEARTBEAT_MS`; `get_fleet_instances` lists the live
//! ones and prunes expired entries. `FLEET_COORDINATION_ENABLED=0` disables it.
//!
//! Fixes:
//! - Instance snapshots read back from Redis are parsed leniently (missing fields get
//!   defaults, unknown fields round-trip) and the `state` used for sorting is a string,
//!   so one malformed/foreign entry cannot make the whole listing fail.

use std::sync::Arc;

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::modules::db;
use crate::modules::tier_manager::locale_compare;
use crate::support::env;
use crate::support::js::{date_parse, iso_from_ms, js_number, now_iso, now_ms};

/// `FleetLifecycleState`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FleetLifecycleState {
    Starting,
    Ready,
    Draining,
    Stopped,
}

impl FleetLifecycleState {
    pub fn as_str(&self) -> &'static str {
        match self {
            FleetLifecycleState::Starting => "starting",
            FleetLifecycleState::Ready => "ready",
            FleetLifecycleState::Draining => "draining",
            FleetLifecycleState::Stopped => "stopped",
        }
    }
}

/// `FleetInstanceSnapshot`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub struct FleetInstanceSnapshot {
    pub instance_id: String,
    pub hostname: String,
    pub pid: u32,
    pub port: Option<u16>,
    pub node_env: Option<String>,
    pub state: String,
    pub started_at: String,
    pub updated_at: String,
    pub expires_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_requests: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queue_snapshots: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Map<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draining_reason: Option<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Status provider: returns a partial snapshot object (`port`, `activeRequests`,
/// `queueSnapshots`, `metadata`).
pub type FleetStatusProvider = Arc<dyn Fn() -> Value + Send + Sync>;

const FLEET_HEARTBEAT_HASH_KEY: &str = "api:fleet:instances";

static FLEET_HEARTBEAT_MS: Lazy<u64> = Lazy::new(|| env::number_or_default_min("FLEET_HEARTBEAT_MS", 3000.0, 1000.0) as u64);
static FLEET_HEARTBEAT_TTL_MS: Lazy<i64> = Lazy::new(|| {
    let hb = *FLEET_HEARTBEAT_MS as f64;
    let default = hb * 4.0;
    let n = env::number("FLEET_HEARTBEAT_TTL_MS", default);
    let n = if n == 0.0 || n.is_nan() { default } else { n };
    (hb * 2.0).max(n) as i64
});
static FLEET_ENABLED: Lazy<bool> = Lazy::new(|| env::raw("FLEET_COORDINATION_ENABLED").as_deref() != Some("0"));

fn os_hostname() -> String {
    #[cfg(unix)]
    {
        let mut buf = [0u8; 256];
        // SAFETY: buffer is valid for its length; gethostname NUL-terminates on success.
        let rc = unsafe { libc::gethostname(buf.as_mut_ptr() as *mut libc::c_char, buf.len()) };
        if rc == 0 {
            let end = buf.iter().position(|b| *b == 0).unwrap_or(buf.len());
            return String::from_utf8_lossy(&buf[..end]).into_owned();
        }
    }
    std::fs::read_to_string("/etc/hostname").map(|s| s.trim().to_string()).unwrap_or_else(|_| "localhost".into())
}

static HOSTNAME: Lazy<String> = Lazy::new(os_hostname);
static LOCAL_INSTANCE_ID: Lazy<String> = Lazy::new(|| {
    env::str_opt("API_INSTANCE_ID").unwrap_or_else(|| {
        let uuid = uuid::Uuid::new_v4().to_string();
        format!("{}:{}:{}", *HOSTNAME, std::process::id(), &uuid[..8])
    })
});
static LOCAL_STARTED_AT: Lazy<String> = Lazy::new(now_iso);

struct FleetState {
    current: FleetLifecycleState,
    draining_reason: Option<String>,
    heartbeat: Option<tokio::task::JoinHandle<()>>,
    provider: Option<FleetStatusProvider>,
}

static STATE: Lazy<Mutex<FleetState>> =
    Lazy::new(|| Mutex::new(FleetState { current: FleetLifecycleState::Starting, draining_reason: None, heartbeat: None, provider: None }));

fn build_local_snapshot() -> FleetInstanceSnapshot {
    Lazy::force(&LOCAL_STARTED_AT);
    let (current, draining_reason, provider) = {
        let st = STATE.lock();
        (st.current, st.draining_reason.clone(), st.provider.clone())
    };
    let provider_data = provider.map(|p| p()).unwrap_or(Value::Null);
    let pd = provider_data.as_object();
    let port_raw = pd.and_then(|m| m.get("port")).filter(|v| !v.is_null()).cloned().or_else(|| env::raw("PORT").map(Value::String));
    let parsed_port = port_raw.as_ref().map(js_number).unwrap_or(f64::NAN);
    let port = (parsed_port.is_finite() && parsed_port > 0.0 && parsed_port.floor() <= u16::MAX as f64).then(|| parsed_port.floor() as u16);
    let active_requests = match pd.and_then(|m| m.get("activeRequests")) {
        Some(Value::Number(n)) => n.as_f64().map(|f| f.floor().max(0.0) as u64),
        _ => None,
    };
    let queue_snapshots = match pd.and_then(|m| m.get("queueSnapshots")) {
        Some(Value::Array(a)) => Some(a.clone()),
        _ => None,
    };
    let metadata = match pd.and_then(|m| m.get("metadata")) {
        Some(Value::Object(m)) => Some(m.clone()),
        _ => None,
    };
    FleetInstanceSnapshot {
        instance_id: LOCAL_INSTANCE_ID.clone(),
        hostname: HOSTNAME.clone(),
        pid: std::process::id(),
        port,
        node_env: env::raw("NODE_ENV").filter(|s| !s.is_empty()),
        state: current.as_str().to_string(),
        started_at: LOCAL_STARTED_AT.clone(),
        updated_at: now_iso(),
        expires_at: iso_from_ms(now_ms() + *FLEET_HEARTBEAT_TTL_MS),
        active_requests,
        queue_snapshots,
        metadata,
        draining_reason: draining_reason.filter(|s| !s.is_empty()),
        extra: Map::new(),
    }
}

async fn write_heartbeat() {
    if !*FLEET_ENABLED {
        return;
    }
    let Some(client) = db::redis_ready() else { return };
    let payload = serde_json::to_string(&build_local_snapshot()).unwrap_or_default();
    if let Err(err) = client.hset(FLEET_HEARTBEAT_HASH_KEY, &LOCAL_INSTANCE_ID, &payload).await {
        tracing::warn!("[FleetCoordinator] Failed writing fleet heartbeat. {err:#}");
    }
}

async fn remove_heartbeat() {
    if !*FLEET_ENABLED {
        return;
    }
    let Some(client) = db::redis_ready() else { return };
    if let Err(err) = client.hdel(FLEET_HEARTBEAT_HASH_KEY, &[LOCAL_INSTANCE_ID.as_str()]).await {
        tracing::warn!("[FleetCoordinator] Failed removing fleet heartbeat. {err:#}");
    }
}

fn spawn_write_heartbeat() {
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(write_heartbeat());
    }
}

fn schedule_heartbeat(st: &mut FleetState) {
    if st.heartbeat.is_some() {
        return;
    }
    let Ok(handle) = tokio::runtime::Handle::try_current() else { return };
    let period = std::time::Duration::from_millis(*FLEET_HEARTBEAT_MS);
    st.heartbeat = Some(handle.spawn(async move {
        let mut interval = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            interval.tick().await;
            write_heartbeat().await;
        }
    }));
}

/// `getLocalInstanceId()`
pub fn get_local_instance_id() -> String {
    LOCAL_INSTANCE_ID.clone()
}

/// `isFleetDraining()`
pub fn is_fleet_draining() -> bool {
    STATE.lock().current == FleetLifecycleState::Draining
}

/// Current lifecycle state.
pub fn get_fleet_lifecycle_state() -> FleetLifecycleState {
    STATE.lock().current
}

/// `setFleetLifecycleState(state, { drainingReason })` — a `None` reason keeps the
/// previous reason while draining; leaving `draining` clears it.
pub fn set_fleet_lifecycle_state(state: FleetLifecycleState, draining_reason: Option<String>) {
    {
        let mut st = STATE.lock();
        st.current = state;
        st.draining_reason = if state == FleetLifecycleState::Draining { draining_reason.or_else(|| st.draining_reason.take()) } else { None };
    }
    spawn_write_heartbeat();
}

/// `startFleetCoordinator(provider?)`
pub fn start_fleet_coordinator(provider: Option<FleetStatusProvider>) {
    if !*FLEET_ENABLED {
        return;
    }
    {
        let mut st = STATE.lock();
        if let Some(p) = provider {
            st.provider = Some(p);
        }
        schedule_heartbeat(&mut st);
    }
    spawn_write_heartbeat();
}

/// `stopFleetCoordinator(removeRegistration = true)`
pub async fn stop_fleet_coordinator(remove_registration: bool) {
    {
        let mut st = STATE.lock();
        if let Some(h) = st.heartbeat.take() {
            h.abort();
        }
        st.current = FleetLifecycleState::Stopped;
    }
    if remove_registration {
        remove_heartbeat().await;
        return;
    }
    write_heartbeat().await;
}

/// Parse heartbeat entries: (live snapshots, stale ids) at time `now`.
pub fn partition_fleet_entries(entries: &indexmap::IndexMap<String, String>, now: i64) -> (Vec<FleetInstanceSnapshot>, Vec<String>) {
    let mut active = Vec::new();
    let mut stale = Vec::new();
    for (instance_id, raw) in entries {
        match serde_json::from_str::<FleetInstanceSnapshot>(raw) {
            Ok(parsed) => match date_parse(&parsed.expires_at) {
                Some(expires_at) if expires_at > now => active.push(parsed),
                _ => stale.push(instance_id.clone()),
            },
            Err(_) => stale.push(instance_id.clone()),
        }
    }
    (active, stale)
}

fn sort_instances(list: &mut [FleetInstanceSnapshot]) {
    list.sort_by(|l, r| {
        if l.state != r.state {
            return locale_compare(&l.state, &r.state);
        }
        locale_compare(&l.instance_id, &r.instance_id)
    });
}

/// `getFleetInstances()` — live instances (local one always included), sorted by state
/// then instance id.
pub async fn get_fleet_instances() -> Vec<FleetInstanceSnapshot> {
    if !*FLEET_ENABLED {
        return vec![build_local_snapshot()];
    }
    let Some(client) = db::redis_ready() else {
        return vec![build_local_snapshot()];
    };
    let entries = match client.hgetall(FLEET_HEARTBEAT_HASH_KEY).await {
        Ok(e) => e,
        Err(err) => {
            tracing::warn!("[FleetCoordinator] Failed reading fleet instances. {err:#}");
            return vec![build_local_snapshot()];
        }
    };
    let (mut active, stale) = partition_fleet_entries(&entries, now_ms());
    if !stale.is_empty() {
        let c = client.clone();
        tokio::spawn(async move {
            let ids: Vec<&str> = stale.iter().map(String::as_str).collect();
            let _ = c.hdel(FLEET_HEARTBEAT_HASH_KEY, &ids).await;
        });
    }
    if !active.iter().any(|e| e.instance_id == *LOCAL_INSTANCE_ID) {
        active.push(build_local_snapshot());
    }
    sort_instances(&mut active);
    active
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn local_snapshot_shape() {
        let s = build_local_snapshot();
        assert_eq!(s.instance_id, get_local_instance_id());
        assert_eq!(s.pid, std::process::id());
        let v = serde_json::to_value(&s).unwrap();
        for k in ["instanceId", "hostname", "pid", "port", "nodeEnv", "state", "startedAt", "updatedAt", "expiresAt"] {
            assert!(v.get(k).is_some(), "missing {k}");
        }
        assert!(date_parse(&s.expires_at).unwrap() > now_ms());
    }

    #[test]
    fn partition_and_sort() {
        let now = 1_700_000_000_000i64;
        let live = |id: &str, state: &str| json!({"instanceId": id, "state": state, "expiresAt": iso_from_ms(now + 5000), "custom": 1}).to_string();
        let mut entries = indexmap::IndexMap::new();
        entries.insert("b".to_string(), live("b", "ready"));
        entries.insert("a".to_string(), live("a", "ready"));
        entries.insert("d".to_string(), live("d", "draining"));
        entries.insert("old".to_string(), json!({"instanceId": "old", "state": "ready", "expiresAt": iso_from_ms(now - 1)}).to_string());
        entries.insert("bad".to_string(), "{not json".to_string());
        entries.insert("noexp".to_string(), json!({"instanceId": "noexp"}).to_string());
        let (mut active, stale) = partition_fleet_entries(&entries, now);
        assert_eq!(stale, vec!["old", "bad", "noexp"]);
        sort_instances(&mut active);
        let ids: Vec<_> = active.iter().map(|s| s.instance_id.as_str()).collect();
        assert_eq!(ids, vec!["d", "a", "b"]);
        // unknown fields round-trip
        assert_eq!(serde_json::to_value(&active[1]).unwrap()["custom"], json!(1));
    }

    #[tokio::test]
    async fn lifecycle_and_listing_without_redis() {
        set_fleet_lifecycle_state(FleetLifecycleState::Draining, Some("deploy".into()));
        assert!(is_fleet_draining());
        set_fleet_lifecycle_state(FleetLifecycleState::Draining, None);
        assert_eq!(build_local_snapshot().draining_reason.as_deref(), Some("deploy"));
        set_fleet_lifecycle_state(FleetLifecycleState::Ready, None);
        assert_eq!(build_local_snapshot().draining_reason, None);
        start_fleet_coordinator(Some(Arc::new(|| json!({"port": 8080, "activeRequests": 3.7, "queueSnapshots": [{"lane": "shared"}]}))));
        let list = get_fleet_instances().await;
        if db::redis().is_none() {
            assert_eq!(list.len(), 1);
            assert_eq!(list[0].port, Some(8080));
            assert_eq!(list[0].active_requests, Some(3));
            assert_eq!(list[0].state, "ready");
        }
        stop_fleet_coordinator(true).await;
        assert_eq!(get_fleet_lifecycle_state(), FleetLifecycleState::Stopped);
    }
}
