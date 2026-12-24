//! Port of `apps/api/modules/responsesHistory.ts`.
//!
//! Stores Responses API turns so a later request can continue from
//! `previous_response_id`. Entries live in Redis (`api:responses_history:<id>`, TTL
//! `RESPONSES_HISTORY_TTL_SECONDS`) plus a long-lived archive copy
//! (`api:responses_history_archive:<id>`), with a small in-process LRU in front (and as
//! the only store when Redis is not configured). Entries store either the input delta
//! since the previous turn (chained by `previous_response_id`) or, every
//! `RESPONSES_HISTORY_SNAPSHOT_INTERVAL` turns, a full input snapshot.
//!
//! Fixes:
//! - The in-memory cache is also bounded by bytes (`RESPONSES_HISTORY_MEMORY_MAX_BYTES`,
//!   default 64 MiB), not only by entry count: 128 entries of multi-megabyte inputs
//!   could hold gigabytes. Entries larger than the budget are kept in Redis only.
//! - Overlap detection between the stored history and a replayed input is O(n+m) (KMP
//!   over per-item hashes, confirmed by full string comparison) instead of O(n*m)
//!   string comparisons, and each item is serialized once for both the overlap check
//!   and the storage-size accounting.
//! - Redis `EX` values are whole seconds (a fractional env value made every SET fail).
//! - Redis failures are logged by error kind only, never with stored content.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use indexmap::IndexMap;
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::{json, Map, Value};

use crate::modules::db;
use crate::modules::openai_responses_format::{build_responses_output_items, OutputItemsOptions};
use crate::modules::token_estimation::{js_json_stringify, read_env_number};
use crate::support::js::{js_number, now_ms};

/// A stored history entry (`StoredResponsesHistoryEntry` in the TS).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StoredResponsesHistoryEntry {
    pub id: String,
    pub model: String,
    pub input_delta: Option<Vec<Value>>,
    /// Legacy full-snapshot field retained for backward compatibility (and compaction).
    pub input: Option<Vec<Value>>,
    pub output: Vec<Value>,
    pub output_text: String,
    pub created: f64,
    pub previous_response_id: Option<String>,
    pub replay_depth: Option<f64>,
    pub compacted: Option<bool>,
    pub owner_scope: Option<String>,
    pub provider_family: Option<String>,
    pub provider_id: Option<String>,
    pub upstream_response_id: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ResponsesHistoryMergeResult {
    pub input: Vec<Value>,
    pub input_delta: Vec<Value>,
    pub replay_depth: usize,
    pub item_count: usize,
    pub overlap_trimmed: usize,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ResponsesHistoryStoragePlan {
    pub input_delta: Option<Vec<Value>>,
    pub input: Option<Vec<Value>>,
    pub previous_response_id: Option<String>,
    pub replay_depth: f64,
    pub compacted: bool,
}

impl ResponsesHistoryStoragePlan {
    /// `{ ...entry, ...storagePlan }` — copy the plan's defined fields onto an entry.
    pub fn apply_to(&self, entry: &mut StoredResponsesHistoryEntry) {
        if self.input_delta.is_some() {
            entry.input_delta = self.input_delta.clone();
        }
        if self.input.is_some() {
            entry.input = self.input.clone();
        }
        if self.previous_response_id.is_some() {
            entry.previous_response_id = self.previous_response_id.clone();
        }
        entry.replay_depth = Some(self.replay_depth);
        entry.compacted = Some(self.compacted);
    }
}

fn number_value(n: f64) -> Value {
    if n.fract() == 0.0 && n.abs() < 9.0e15 {
        json!(n as i64)
    } else {
        serde_json::Number::from_f64(n).map(Value::Number).unwrap_or(Value::Null)
    }
}

impl StoredResponsesHistoryEntry {
    /// JSON form, keys in the TS order, undefined fields omitted.
    pub fn to_value(&self) -> Value {
        let mut m = Map::new();
        m.insert("id".into(), json!(self.id));
        m.insert("model".into(), json!(self.model));
        if let Some(d) = &self.input_delta {
            m.insert("input_delta".into(), Value::Array(d.clone()));
        }
        if let Some(i) = &self.input {
            m.insert("input".into(), Value::Array(i.clone()));
        }
        m.insert("output".into(), Value::Array(self.output.clone()));
        m.insert("output_text".into(), json!(self.output_text));
        m.insert("created".into(), number_value(self.created));
        let opt = |m: &mut Map<String, Value>, k: &str, v: &Option<String>| {
            if let Some(v) = v {
                m.insert(k.into(), json!(v));
            }
        };
        opt(&mut m, "previous_response_id", &self.previous_response_id);
        if let Some(d) = self.replay_depth {
            m.insert("replay_depth".into(), number_value(d));
        }
        if let Some(c) = self.compacted {
            m.insert("compacted".into(), json!(c));
        }
        opt(&mut m, "owner_scope", &self.owner_scope);
        opt(&mut m, "provider_family", &self.provider_family);
        opt(&mut m, "provider_id", &self.provider_id);
        opt(&mut m, "upstream_response_id", &self.upstream_response_id);
        Value::Object(m)
    }

    /// `normalizeStoredResponsesHistoryEntry(raw)` from loose JSON.
    pub fn from_value(raw: &Value) -> Self {
        let get = |k: &str| raw.get(k);
        let trimmed = |k: &str| {
            get(k)
                .and_then(|v| v.as_str())
                .map(|s| crate::modules::error_classification::js_trim(s).to_string())
                .filter(|s| !s.is_empty())
        };
        let replay_raw = get("replay_depth").map(js_number).unwrap_or(f64::NAN);
        let replay_depth = if replay_raw.is_finite() && replay_raw > 0.0 { replay_raw.floor() } else { 1.0 };
        Self {
            id: get("id").and_then(|v| v.as_str()).map(|s| crate::modules::error_classification::js_trim(s).to_string()).unwrap_or_default(),
            model: get("model").and_then(|v| v.as_str()).unwrap_or("").to_string(),
            input_delta: get("input_delta").and_then(|v| v.as_array()).cloned(),
            input: get("input").and_then(|v| v.as_array()).cloned(),
            output: get("output").and_then(|v| v.as_array()).cloned().unwrap_or_default(),
            output_text: get("output_text").and_then(|v| v.as_str()).unwrap_or("").to_string(),
            created: get("created").and_then(|v| v.as_f64()).unwrap_or_else(|| (now_ms() / 1000) as f64),
            previous_response_id: trimmed("previous_response_id"),
            replay_depth: Some(replay_depth),
            compacted: Some(get("compacted") == Some(&Value::Bool(true))),
            owner_scope: trimmed("owner_scope"),
            provider_family: trimmed("provider_family"),
            provider_id: trimmed("provider_id"),
            upstream_response_id: trimmed("upstream_response_id"),
        }
    }

    fn normalized(&self) -> Self {
        Self::from_value(&self.to_value())
    }
}

// --- Configuration ---

static TTL_SECONDS: Lazy<u64> = Lazy::new(|| read_env_number("RESPONSES_HISTORY_TTL_SECONDS", 3600.0).max(60.0) as u64);
const REDIS_PREFIX: &str = "api:responses_history:";
const ARCHIVE_REDIS_PREFIX: &str = "api:responses_history_archive:";
static MEMORY_MAX_ENTRIES: Lazy<usize> =
    Lazy::new(|| read_env_number("RESPONSES_HISTORY_MEMORY_MAX_ENTRIES", 128.0).max(0.0) as usize);
static MEMORY_MAX_BYTES: Lazy<usize> =
    Lazy::new(|| read_env_number("RESPONSES_HISTORY_MEMORY_MAX_BYTES", 64.0 * 1024.0 * 1024.0).max(0.0) as usize);
static MAX_CHAIN_DEPTH: Lazy<usize> = Lazy::new(|| read_env_number("RESPONSES_HISTORY_MAX_CHAIN_DEPTH", 64.0).max(1.0) as usize);
static MAX_ITEMS: Lazy<usize> = Lazy::new(|| read_env_number("RESPONSES_HISTORY_MAX_ITEMS", 4096.0).max(128.0) as usize);
static MAX_STORAGE_BYTES: Lazy<f64> =
    Lazy::new(|| read_env_number("RESPONSES_HISTORY_MAX_STORAGE_BYTES", 4.0 * 1024.0 * 1024.0).max(256.0 * 1024.0));
static SNAPSHOT_INTERVAL: Lazy<f64> = Lazy::new(|| read_env_number("RESPONSES_HISTORY_SNAPSHOT_INTERVAL", 12.0).max(2.0));
static ARCHIVE_TTL_SECONDS: Lazy<u64> = Lazy::new(|| {
    (read_env_number("RESPONSES_HISTORY_ARCHIVE_TTL_SECONDS", 30.0 * 24.0 * 60.0 * 60.0) as u64).max(*TTL_SECONDS)
});

struct CachedEntry {
    expires_at: i64,
    bytes: usize,
    entry: Arc<StoredResponsesHistoryEntry>,
}

struct MemoryCache {
    map: IndexMap<String, CachedEntry>,
    bytes: usize,
}

static MEMORY: Lazy<Mutex<MemoryCache>> = Lazy::new(|| Mutex::new(MemoryCache { map: IndexMap::new(), bytes: 0 }));

fn summarize_error(error: &anyhow::Error) -> String {
    if let Some(re) = error.downcast_ref::<redis::RedisError>() {
        return re.code().map(str::to_string).unwrap_or_else(|| format!("{:?}", re.kind()));
    }
    if error.downcast_ref::<serde_json::Error>().is_some() {
        return "SyntaxError".into();
    }
    "Error".into()
}

/// `cloneResponsesHistoryValue` (a JSON deep copy; `Value::clone` is exactly that).
pub fn clone_responses_history_value(value: &Value) -> Value {
    value.clone()
}

pub fn get_responses_history_redis_key(response_id: &str) -> String {
    format!("{REDIS_PREFIX}{response_id}")
}

fn archive_key(response_id: &str) -> String {
    format!("{ARCHIVE_REDIS_PREFIX}{response_id}")
}

fn cache_entry(entry: &StoredResponsesHistoryEntry, serialized_len: usize) {
    let max_entries = *MEMORY_MAX_ENTRIES;
    if max_entries == 0 {
        return;
    }
    let id = crate::modules::error_classification::js_trim(&entry.id);
    if id.is_empty() {
        return;
    }
    let budget = *MEMORY_MAX_BYTES;
    let mut cache = MEMORY.lock();
    if let Some(old) = cache.map.shift_remove(id) {
        cache.bytes -= old.bytes;
    }
    if serialized_len > budget {
        return;
    }
    cache.bytes += serialized_len;
    cache.map.insert(
        id.to_string(),
        CachedEntry { expires_at: now_ms() + (*TTL_SECONDS as i64) * 1000, bytes: serialized_len, entry: Arc::new(entry.clone()) },
    );
    while cache.map.len() > max_entries || cache.bytes > budget {
        match cache.map.shift_remove_index(0) {
            Some((_, old)) => cache.bytes -= old.bytes,
            None => break,
        }
    }
}

fn is_legacy_snapshot_entry(entry: &StoredResponsesHistoryEntry) -> bool {
    entry.input_delta.is_none() && entry.input.is_some()
}

fn get_replay_depth(entry: Option<&StoredResponsesHistoryEntry>) -> f64 {
    let Some(entry) = entry else { return 0.0 };
    match entry.replay_depth {
        Some(d) if d.is_finite() && d > 0.0 => d.floor(),
        _ => 1.0,
    }
}

async fn load_archive_entry(response_id: &str) -> Option<StoredResponsesHistoryEntry> {
    let id = crate::modules::error_classification::js_trim(response_id);
    if id.is_empty() {
        return None;
    }
    let redis = db::redis()?;
    let raw = redis.get(&archive_key(id)).await.ok()??;
    let parsed: Value = serde_json::from_str(&raw).ok()?;
    Some(StoredResponsesHistoryEntry::from_value(&parsed))
}

async fn redis_set_entry(key: &str, serialized: &str, ttl: u64, what: &str, id: &str) {
    let Some(redis) = db::redis() else { return };
    let ttl = ttl.to_string();
    if let Err(err) = redis.set(key, serialized, &["EX", &ttl]).await {
        tracing::warn!("[ResponsesHistory] Failed to {what} {id}: {}", summarize_error(&err));
    }
}

async fn save_archive_entry(stored: &StoredResponsesHistoryEntry, serialized: &str) {
    if stored.id.is_empty() || db::redis().is_none() {
        return;
    }
    redis_set_entry(&archive_key(&stored.id), serialized, *ARCHIVE_TTL_SECONDS, "persist archive", &stored.id).await;
}

async fn touch_entry(entry: &StoredResponsesHistoryEntry) -> StoredResponsesHistoryEntry {
    let stored = entry.normalized();
    let serialized = js_json_stringify(&stored.to_value());
    cache_entry(&stored, serialized.len());
    save_archive_entry(&stored, &serialized).await;
    if db::redis().is_some() {
        redis_set_entry(&get_responses_history_redis_key(&stored.id), &serialized, *TTL_SECONDS, "refresh", &stored.id).await;
    }
    stored
}

pub fn prune_expired_responses_history_memory() {
    let now = now_ms();
    let mut cache = MEMORY.lock();
    let mut freed = 0;
    cache.map.retain(|_, c| {
        let keep = c.expires_at > now;
        if !keep {
            freed += c.bytes;
        }
        keep
    });
    cache.bytes -= freed;
}

pub async fn load_responses_history_entry(response_id: &str) -> Option<StoredResponsesHistoryEntry> {
    let id = crate::modules::error_classification::js_trim(response_id).to_string();
    if id.is_empty() {
        return None;
    }
    prune_expired_responses_history_memory();
    let cached = {
        let cache = MEMORY.lock();
        cache.map.get(&id).map(|c| (c.expires_at, c.entry.clone()))
    };
    if let Some((expires_at, entry)) = cached {
        if expires_at > now_ms() {
            return Some(touch_entry(&entry).await);
        }
        let mut cache = MEMORY.lock();
        if let Some(old) = cache.map.shift_remove(&id) {
            cache.bytes -= old.bytes;
        }
    }
    if let Some(redis) = db::redis() {
        match redis.get(&get_responses_history_redis_key(&id)).await {
            Ok(Some(raw)) => match serde_json::from_str::<Value>(&raw) {
                Ok(parsed) => {
                    let entry = StoredResponsesHistoryEntry::from_value(&parsed);
                    return Some(touch_entry(&entry).await);
                }
                Err(err) => {
                    tracing::warn!("[ResponsesHistory] Failed to load {id} from Redis: {}", summarize_error(&err.into()))
                }
            },
            Ok(None) => {}
            Err(err) => tracing::warn!("[ResponsesHistory] Failed to load {id} from Redis: {}", summarize_error(&err)),
        }
    }
    let archived = load_archive_entry(&id).await?;
    Some(touch_entry(&archived).await)
}

pub async fn save_responses_history_entry(entry: &StoredResponsesHistoryEntry) {
    let id = crate::modules::error_classification::js_trim(&entry.id).to_string();
    if id.is_empty() {
        return;
    }
    let mut copy = entry.clone();
    copy.id = id.clone();
    let stored = copy.normalized();
    let serialized = js_json_stringify(&stored.to_value());
    cache_entry(&stored, serialized.len());
    save_archive_entry(&stored, &serialized).await;
    if db::redis().is_none() {
        return;
    }
    redis_set_entry(&get_responses_history_redis_key(&id), &serialized, *TTL_SECONDS, "persist", &id).await;
}

#[derive(Debug, Clone, Default)]
pub struct StoredOutputOptions {
    pub reasoning_text: Option<String>,
    pub reasoning_id: Option<String>,
    pub reasoning_status: Option<String>,
    pub reasoning_summary: Option<Vec<Value>>,
    pub reasoning_encrypted_content: Option<String>,
    pub reasoning_content: Option<Vec<Value>>,
}

pub fn build_stored_responses_history_output(output_text: &str, tool_calls: Option<&[Value]>, options: StoredOutputOptions) -> Vec<Value> {
    build_responses_output_items(
        output_text,
        tool_calls,
        &OutputItemsOptions {
            message_status: Some("completed".into()),
            function_call_status: Some("completed".into()),
            reasoning_text: options.reasoning_text,
            reasoning_id: options.reasoning_id,
            reasoning_status: options.reasoning_status,
            reasoning_summary: options.reasoning_summary,
            reasoning_encrypted_content: options.reasoning_encrypted_content,
            reasoning_content: options.reasoning_content,
            ..Default::default()
        },
    )
}

/// One item serialized once: JSON text + a hash for fast comparisons.
struct SerializedItem {
    json: String,
    hash: u64,
}

fn serialize_items(items: &[Value]) -> Vec<SerializedItem> {
    items
        .iter()
        .map(|v| {
            let json = js_json_stringify(v);
            let mut h = DefaultHasher::new();
            json.hash(&mut h);
            SerializedItem { json, hash: h.finish() }
        })
        .collect()
}

fn same(a: &SerializedItem, b: &SerializedItem) -> bool {
    a.hash == b.hash && a.json == b.json
}

/// `Buffer.byteLength(JSON.stringify(array))` from per-item serializations.
fn array_bytes(items: &[SerializedItem]) -> usize {
    2 + items.iter().map(|i| i.json.len()).sum::<usize>() + items.len().saturating_sub(1)
}

/// Largest k such that the last k history items equal the first k next items
/// (the TS "full replay" case is k = history length). KMP over the item sequence.
fn compute_overlap(history: &[SerializedItem], next: &[SerializedItem]) -> usize {
    if history.is_empty() || next.is_empty() {
        return 0;
    }
    // Prefix function of `next`, then run `history` through the automaton.
    let mut fail = vec![0usize; next.len()];
    let mut k = 0;
    for i in 1..next.len() {
        while k > 0 && !same(&next[i], &next[k]) {
            k = fail[k - 1];
        }
        if same(&next[i], &next[k]) {
            k += 1;
        }
        fail[i] = k;
    }
    let mut matched = 0;
    for item in history {
        while matched > 0 && (matched == next.len() || !same(item, &next[matched])) {
            matched = fail[matched - 1];
        }
        if matched < next.len() && same(item, &next[matched]) {
            matched += 1;
        }
    }
    matched
}

pub fn build_responses_history_storage_plan(
    previous_entry: Option<&StoredResponsesHistoryEntry>,
    input_delta: &[Value],
    full_input: &[Value],
) -> ResponsesHistoryStoragePlan {
    let next_replay_depth = get_replay_depth(previous_entry) + 1.0;
    if next_replay_depth >= *SNAPSHOT_INTERVAL {
        return ResponsesHistoryStoragePlan { input: Some(full_input.to_vec()), replay_depth: 1.0, compacted: true, ..Default::default() };
    }
    ResponsesHistoryStoragePlan {
        input_delta: Some(input_delta.to_vec()),
        previous_response_id: previous_entry
            .map(|e| crate::modules::error_classification::js_trim(&e.id).to_string())
            .filter(|s| !s.is_empty()),
        replay_depth: next_replay_depth.max(1.0),
        compacted: false,
        ..Default::default()
    }
}

fn item_limit_error() -> anyhow::Error {
    anyhow::anyhow!("Responses history exceeded item limit ({}). Start a new response thread.", *MAX_ITEMS)
}

fn storage_limit_error() -> anyhow::Error {
    anyhow::anyhow!(
        "Responses history exceeded storage limit ({} bytes). Start a new response thread.",
        crate::modules::token_estimation::js_number_display(*MAX_STORAGE_BYTES)
    )
}

/// Rebuild the full input for a request continuing from `previous_entry`, trimming any
/// prefix of `next_input` that replays the stored history.
pub async fn merge_responses_history_input(
    previous_entry: &StoredResponsesHistoryEntry,
    next_input: &[Value],
) -> anyhow::Result<ResponsesHistoryMergeResult> {
    let mut chain: Vec<StoredResponsesHistoryEntry> = Vec::new();
    let mut visited = std::collections::HashSet::new();
    let mut cursor = Some(previous_entry.normalized());
    while let Some(cur) = cursor.take() {
        let id = crate::modules::error_classification::js_trim(&cur.id).to_string();
        if id.is_empty() || visited.contains(&id) {
            anyhow::bail!("Responses history chain is invalid or cyclic.");
        }
        visited.insert(id);
        let stop = is_legacy_snapshot_entry(&cur) || cur.previous_response_id.is_none();
        let prev_id = cur.previous_response_id.clone();
        chain.push(cur);
        if chain.len() > *MAX_CHAIN_DEPTH {
            anyhow::bail!("Responses history chain exceeded limit ({}). Start a new response thread.", *MAX_CHAIN_DEPTH);
        }
        if stop {
            break;
        }
        let prev_id = prev_id.unwrap_or_default();
        match load_responses_history_entry(&prev_id).await {
            Some(e) => cursor = Some(e),
            None => anyhow::bail!("Stored previous_response_id '{prev_id}' could not be resolved."),
        }
    }

    let mut merged: Vec<Value> = Vec::new();
    let mut merged_serialized: Vec<SerializedItem> = Vec::new();
    let mut storage_bytes = 0f64;
    for entry in chain.iter().rev() {
        let historical_input: &[Value] =
            if is_legacy_snapshot_entry(entry) { entry.input.as_deref().unwrap_or(&[]) } else { entry.input_delta.as_deref().unwrap_or(&[]) };
        let input_ser = serialize_items(historical_input);
        let output_ser = serialize_items(&entry.output);
        storage_bytes += array_bytes(&input_ser) as f64;
        storage_bytes += array_bytes(&output_ser) as f64;
        merged.extend(historical_input.iter().cloned());
        merged.extend(entry.output.iter().cloned());
        merged_serialized.extend(input_ser);
        merged_serialized.extend(output_ser);
        if merged.len() > *MAX_ITEMS {
            return Err(item_limit_error());
        }
        if storage_bytes > *MAX_STORAGE_BYTES {
            return Err(storage_limit_error());
        }
    }

    let next_ser = serialize_items(next_input);
    let overlap_trimmed = compute_overlap(&merged_serialized, &next_ser);
    let input_delta: Vec<Value> = next_input[overlap_trimmed..].to_vec();
    storage_bytes += array_bytes(&next_ser[overlap_trimmed..]) as f64;
    merged.extend(input_delta.iter().cloned());
    if merged.len() > *MAX_ITEMS {
        return Err(item_limit_error());
    }
    if storage_bytes > *MAX_STORAGE_BYTES {
        return Err(storage_limit_error());
    }
    let item_count = merged.len();
    Ok(ResponsesHistoryMergeResult { input: merged, input_delta, replay_depth: chain.len() + 1, item_count, overlap_trimmed })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The O(n*m) TS algorithm, for cross-checking `compute_overlap`.
    fn naive_overlap(h: &[&str], n: &[&str]) -> usize {
        let hl = h.len();
        if hl > 0 && hl <= n.len() && h.iter().zip(n).all(|(a, b)| a == b) {
            return hl;
        }
        for size in (1..=hl.min(n.len())).rev() {
            if (0..size).all(|i| h[hl - size + i] == n[i]) {
                return size;
            }
        }
        0
    }

    #[test]
    fn overlap_matches_naive() {
        let seqs: Vec<Vec<&str>> = vec![
            vec![],
            vec!["a"],
            vec!["a", "b"],
            vec!["a", "a", "a"],
            vec!["a", "b", "a", "b"],
            vec!["b", "a", "b", "c"],
            vec!["a", "b", "a", "b", "a"],
            vec!["c", "a", "b"],
            vec!["a", "b", "c", "a", "b", "c", "d"],
        ];
        for h in &seqs {
            for n in &seqs {
                let hv: Vec<Value> = h.iter().map(|s| json!(s)).collect();
                let nv: Vec<Value> = n.iter().map(|s| json!(s)).collect();
                assert_eq!(compute_overlap(&serialize_items(&hv), &serialize_items(&nv)), naive_overlap(h, n), "{h:?} / {n:?}");
            }
        }
    }

    #[test]
    fn normalizes_like_typescript() {
        // `normalizeStoredResponsesHistoryEntry` output from bun for the same input.
        let raw = json!({"id": " r1 ", "model": 5, "input_delta": [{"a": 1}], "output": "x", "created": 12.5,
            "previous_response_id": "  ", "replay_depth": "3.7", "compacted": "yes", "owner_scope": " u1 ", "extra": 1});
        let e = StoredResponsesHistoryEntry::from_value(&raw);
        assert_eq!(
            js_json_stringify(&e.to_value()),
            r#"{"id":"r1","model":"","input_delta":[{"a":1}],"output":[],"output_text":"","created":12.5,"replay_depth":3,"compacted":false,"owner_scope":"u1"}"#
        );
    }

    #[test]
    fn storage_plan_and_merge_without_redis() {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async {
            let first = StoredResponsesHistoryEntry {
                id: "resp_t1".into(),
                model: "m".into(),
                input_delta: Some(vec![json!({"role": "user", "content": "hi"})]),
                output: vec![json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hello"}]})],
                output_text: "hello".into(),
                created: 1.0,
                replay_depth: Some(1.0),
                ..Default::default()
            };
            save_responses_history_entry(&first).await;
            let plan = build_responses_history_storage_plan(Some(&first), &[json!("d")], &[json!("f")]);
            assert_eq!(plan.previous_response_id.as_deref(), Some("resp_t1"));
            assert_eq!(plan.replay_depth, 2.0);
            let mut second = StoredResponsesHistoryEntry { id: "resp_t2".into(), model: "m".into(), created: 2.0, ..Default::default() };
            plan.apply_to(&mut second);
            second.output = vec![json!({"type": "message", "role": "assistant", "content": "ok"})];
            save_responses_history_entry(&second).await;

            // Client replays the whole history and adds one message.
            let replay = vec![
                json!({"role": "user", "content": "hi"}),
                json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hello"}]}),
                json!("d"),
                json!({"type": "message", "role": "assistant", "content": "ok"}),
                json!({"role": "user", "content": "next"}),
            ];
            let loaded = load_responses_history_entry("resp_t2").await.unwrap();
            let merged = merge_responses_history_input(&loaded, &replay).await.unwrap();
            assert_eq!(merged.overlap_trimmed, 4);
            assert_eq!(merged.input, replay);
            assert_eq!(merged.input_delta, vec![json!({"role": "user", "content": "next"})]);
            assert_eq!(merged.replay_depth, 3);

            let snap = build_responses_history_storage_plan(
                Some(&StoredResponsesHistoryEntry { replay_depth: Some(11.0), ..Default::default() }),
                &[],
                &[json!(1)],
            );
            assert!(snap.compacted && snap.input == Some(vec![json!(1)]) && snap.replay_depth == 1.0);

            let missing = StoredResponsesHistoryEntry { id: "x".into(), previous_response_id: Some("nope".into()), input_delta: Some(vec![]), ..Default::default() };
            let err = merge_responses_history_input(&missing, &[]).await.unwrap_err();
            assert_eq!(err.to_string(), "Stored previous_response_id 'nope' could not be resolved.");
            let cyclic = StoredResponsesHistoryEntry { id: "resp_t1".into(), previous_response_id: Some("resp_t1".into()), input_delta: Some(vec![]), ..Default::default() };
            save_responses_history_entry(&cyclic).await;
            let err = merge_responses_history_input(&cyclic, &[]).await.unwrap_err();
            assert_eq!(err.to_string(), "Responses history chain is invalid or cyclic.");
        });
    }
}
