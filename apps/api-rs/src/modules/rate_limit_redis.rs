//! Port of `apps/api/modules/rateLimitRedis.ts`.
//!
//! Fleet-wide rps/rpm/rpd counters kept in one Redis hash per API key, updated
//! atomically by a Lua script (fixed second/minute/day buckets). The API key is never
//! stored: the hash key is a PBKDF2 digest salted with `RATE_LIMIT_HASH_SECRET`.
//!
//! Fixes:
//! - The PBKDF2 derivation (20k iterations by default) ran synchronously on the event
//!   loop on every cache miss. It now runs on the blocking pool so a burst of new keys
//!   cannot stall the async workers.
//! - Concurrent cache misses for the same key share one derivation (single-flight);
//!   before, N parallel requests with a new key ran N PBKDF2 derivations.
//! - The hash cache is a real LRU with TTL (O(log n) touch) instead of a delete/re-set
//!   on a `Map`, with the same size/TTL env knobs.
//!
//! Note (unchanged behaviour): without `RATE_LIMIT_HASH_SECRET`/`API_KEY_HASH_SECRET`
//! each process uses a random secret, so counters are NOT shared across instances.
//! A warning is logged once, as in the TS.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize, Serializer};

use crate::modules::db::Redis;
use crate::support::env;
use crate::support::js::{js_number_str, now_ms};

/// Serialize an f64 the way `JSON.stringify` prints a JS number (integers without `.0`).
pub fn ser_js_num<S: Serializer>(v: &f64, s: S) -> Result<S::Ok, S::Error> {
    if v.is_finite() && v.fract() == 0.0 && v.abs() < 9.007_199_254_740_992e15 {
        s.serialize_i64(*v as i64)
    } else if v.is_finite() {
        s.serialize_f64(*v)
    } else {
        s.serialize_none()
    }
}

pub fn ser_js_num_opt<S: Serializer>(v: &Option<f64>, s: S) -> Result<S::Ok, S::Error> {
    match v {
        Some(v) => ser_js_num(v, s),
        None => s.serialize_none(),
    }
}

/// `SharedRateCounts`
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct SharedRateCounts {
    #[serde(serialize_with = "ser_js_num")]
    pub rps: f64,
    #[serde(serialize_with = "ser_js_num")]
    pub rpm: f64,
    #[serde(serialize_with = "ser_js_num")]
    pub rpd: f64,
}

/// `SharedRateLimitIncrementOptions`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedRateLimitIncrementOptions {
    pub rps: bool,
    pub rpm: bool,
    pub rpd: bool,
}

impl Default for SharedRateLimitIncrementOptions {
    /// The TS default argument: `{ rps: true, rpm: true, rpd: true }`.
    fn default() -> Self {
        Self { rps: true, rpm: true, rpd: true }
    }
}

pub const RATE_LIMIT_HASH_SCRIPT: &str = r#"
local key = KEYS[1]
local secBucket = ARGV[1]
local minBucket = ARGV[2]
local dayBucket = ARGV[3]
local ttl = tonumber(ARGV[4])
local incSecond = ARGV[5] == '1'
local incMinute = ARGV[6] == '1'
local incDay = ARGV[7] == '1'

local s_ts = redis.call('HGET', key, 's_ts')
local m_ts = redis.call('HGET', key, 'm_ts')
local d_ts = redis.call('HGET', key, 'd_ts')

local s_count = 0
local m_count = 0
local d_count = 0

if s_ts == secBucket then
  s_count = tonumber(redis.call('HGET', key, 's_count') or '0')
else
  s_count = 0
end

if m_ts == minBucket then
  m_count = tonumber(redis.call('HGET', key, 'm_count') or '0')
else
  m_count = 0
end

if d_ts == dayBucket then
  d_count = tonumber(redis.call('HGET', key, 'd_count') or '0')
else
  d_count = 0
end

if incSecond then
  if s_ts == secBucket then
    s_count = redis.call('HINCRBY', key, 's_count', 1)
  else
    redis.call('HSET', key, 's_ts', secBucket, 's_count', 1)
    s_count = 1
  end
end

if incMinute then
  if m_ts == minBucket then
    m_count = redis.call('HINCRBY', key, 'm_count', 1)
  else
    redis.call('HSET', key, 'm_ts', minBucket, 'm_count', 1)
    m_count = 1
  end
end

if incDay then
  if d_ts == dayBucket then
    d_count = redis.call('HINCRBY', key, 'd_count', 1)
  else
    redis.call('HSET', key, 'd_ts', dayBucket, 'd_count', 1)
    d_count = 1
  end
end

if incSecond or incMinute or incDay then
  redis.call('EXPIRE', key, ttl)
end
return {s_count, m_count, d_count}
"#;

fn secret_from_env() -> Option<String> {
    env::raw("RATE_LIMIT_HASH_SECRET").filter(|s| !s.is_empty()).or_else(|| env::raw("API_KEY_HASH_SECRET").filter(|s| !s.is_empty()))
}

static RATE_LIMIT_HASH_SECRET: Lazy<String> = Lazy::new(|| {
    secret_from_env().unwrap_or_else(|| {
        use rand::RngCore;
        let mut b = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut b);
        hex::encode(b)
    })
});

fn int_env(name: &str, min: f64, default: u64) -> u64 {
    let raw = env::raw(name).map(|s| js_number_str(&s)).unwrap_or(f64::NAN);
    if raw.is_finite() && raw >= min {
        raw.floor() as u64
    } else {
        default
    }
}

static RATE_LIMIT_HASH_ITERATIONS: Lazy<u32> = Lazy::new(|| int_env("RATE_LIMIT_HASH_ITERATIONS", 1000.0, 20_000).min(u32::MAX as u64) as u32);
static RATE_LIMIT_HASH_KEYLEN: Lazy<usize> = Lazy::new(|| int_env("RATE_LIMIT_HASH_KEYLEN", 16.0, 32).min(1024) as usize);
static RATE_LIMIT_HASH_CACHE_TTL_MS: Lazy<i64> = Lazy::new(|| int_env("RATE_LIMIT_HASH_CACHE_TTL_MS", 0.0, 5 * 60 * 1000) as i64);
static RATE_LIMIT_HASH_CACHE_MAX: Lazy<usize> = Lazy::new(|| int_env("RATE_LIMIT_HASH_CACHE_MAX", 0.0, 10_000) as usize);
static WARNED_DEFAULT_SECRET: AtomicBool = AtomicBool::new(false);
const HASH_CONTEXT: &str = "rate-limit:api-key:";

/// LRU with per-entry expiry.
struct HashCache {
    map: HashMap<String, (String, i64, u64)>,
    order: BTreeMap<u64, String>,
    tick: u64,
}

static API_KEY_HASH_CACHE: Lazy<Mutex<HashCache>> = Lazy::new(|| Mutex::new(HashCache { map: HashMap::new(), order: BTreeMap::new(), tick: 0 }));

fn cache_enabled() -> bool {
    *RATE_LIMIT_HASH_CACHE_MAX > 0 && *RATE_LIMIT_HASH_CACHE_TTL_MS > 0
}

fn get_cached_api_key_hash(api_key: &str) -> Option<String> {
    if !cache_enabled() {
        return None;
    }
    let mut c = API_KEY_HASH_CACHE.lock();
    let (value, expires_at, tick) = c.map.get(api_key).cloned()?;
    if expires_at <= now_ms() {
        c.map.remove(api_key);
        c.order.remove(&tick);
        return None;
    }
    c.tick += 1;
    let new_tick = c.tick;
    c.order.remove(&tick);
    c.order.insert(new_tick, api_key.to_string());
    if let Some(e) = c.map.get_mut(api_key) {
        e.2 = new_tick;
    }
    Some(value)
}

fn set_cached_api_key_hash(api_key: &str, value: &str) {
    if !cache_enabled() {
        return;
    }
    let mut c = API_KEY_HASH_CACHE.lock();
    if let Some((_, _, old_tick)) = c.map.remove(api_key) {
        c.order.remove(&old_tick);
    }
    while c.map.len() >= *RATE_LIMIT_HASH_CACHE_MAX {
        let Some((&t, _)) = c.order.iter().next() else { break };
        if let Some(k) = c.order.remove(&t) {
            c.map.remove(&k);
        }
    }
    c.tick += 1;
    let tick = c.tick;
    c.order.insert(tick, api_key.to_string());
    c.map.insert(api_key.to_string(), (value.to_string(), now_ms() + *RATE_LIMIT_HASH_CACHE_TTL_MS, tick));
}

/// HMAC-SHA256(secret, context) as salt, then PBKDF2-SHA256(apiKey, salt) as hex.
fn derive_api_key_hash_with(secret: &str, context: &str, api_key: &str, iterations: u32, keylen: usize) -> String {
    use hmac::{Hmac, Mac};
    let mut mac = <Hmac<sha2::Sha256> as Mac>::new_from_slice(secret.as_bytes()).expect("hmac accepts any key length");
    mac.update(context.as_bytes());
    let salt = mac.finalize().into_bytes();
    let mut out = vec![0u8; keylen];
    pbkdf2::pbkdf2_hmac::<sha2::Sha256>(api_key.as_bytes(), &salt, iterations, &mut out);
    hex::encode(out)
}

fn warn_default_secret_once() {
    if secret_from_env().is_none() && !WARNED_DEFAULT_SECRET.swap(true, Ordering::Relaxed) {
        crate::log_warn!("[RateLimit] RATE_LIMIT_HASH_SECRET is not set; using a randomly generated per-process hash secret.");
    }
}

/// `hashApiKey(apiKey)` (synchronous; use `hash_api_key_async` from async code).
pub fn hash_api_key(api_key: &str) -> String {
    warn_default_secret_once();
    if let Some(cached) = get_cached_api_key_hash(api_key) {
        return cached;
    }
    let derived = derive_api_key_hash_with(&RATE_LIMIT_HASH_SECRET, HASH_CONTEXT, api_key, *RATE_LIMIT_HASH_ITERATIONS, *RATE_LIMIT_HASH_KEYLEN);
    set_cached_api_key_hash(api_key, &derived);
    derived
}

/// Keys whose digest is being derived right now (single-flight per key).
static IN_FLIGHT: Lazy<Mutex<HashMap<String, Arc<tokio::sync::OnceCell<String>>>>> = Lazy::new(|| Mutex::new(HashMap::new()));

/// Same digest as `hash_api_key`; cache misses are derived once per key on the
/// blocking pool, concurrent callers for the same key share that derivation.
pub async fn hash_api_key_async(api_key: &str) -> String {
    warn_default_secret_once();
    if let Some(cached) = get_cached_api_key_hash(api_key) {
        return cached;
    }
    let cell = IN_FLIGHT.lock().entry(api_key.to_string()).or_insert_with(|| Arc::new(tokio::sync::OnceCell::new())).clone();
    let key = api_key.to_string();
    let derived = cell
        .get_or_init(|| async move {
            let k = key.clone();
            let derived = match tokio::task::spawn_blocking(move || {
                derive_api_key_hash_with(&RATE_LIMIT_HASH_SECRET, HASH_CONTEXT, &k, *RATE_LIMIT_HASH_ITERATIONS, *RATE_LIMIT_HASH_KEYLEN)
            })
            .await
            {
                Ok(v) => v,
                Err(_) => derive_api_key_hash_with(&RATE_LIMIT_HASH_SECRET, HASH_CONTEXT, &key, *RATE_LIMIT_HASH_ITERATIONS, *RATE_LIMIT_HASH_KEYLEN),
            };
            set_cached_api_key_hash(&key, &derived);
            derived
        })
        .await
        .clone();
    {
        let mut inflight = IN_FLIGHT.lock();
        if inflight.get(api_key).is_some_and(|c| Arc::ptr_eq(c, &cell)) {
            inflight.remove(api_key);
        }
    }
    derived
}

fn redis_int(v: &redis::Value) -> f64 {
    match v {
        redis::Value::Int(i) => *i as f64,
        redis::Value::BulkString(b) => js_number_str(&String::from_utf8_lossy(b)),
        redis::Value::SimpleString(s) => js_number_str(s),
        redis::Value::Double(d) => *d,
        redis::Value::Nil => 0.0,
        _ => f64::NAN,
    }
}

/// Bucket ids for `now_ms`: (second, minute, day) as decimal strings.
pub fn rate_limit_buckets(now_ms: i64) -> (String, String, String) {
    (
        now_ms.div_euclid(1000).to_string(),
        now_ms.div_euclid(60_000).to_string(),
        now_ms.div_euclid(86_400_000).to_string(),
    )
}

async fn read_or_increment_shared_rate_limit_counters(
    redis_client: Option<&Redis>,
    key_prefix: &str,
    api_key: &str,
    options: SharedRateLimitIncrementOptions,
) -> Option<SharedRateCounts> {
    let client = redis_client.filter(|r| r.is_ready())?;
    let (sec, min, day) = rate_limit_buckets(now_ms());
    let key = format!("{key_prefix}{}", hash_api_key_async(api_key).await);
    let flag = |b: bool| if b { "1".to_string() } else { "0".to_string() };
    let args = vec![sec, min, day, "90000".to_string(), flag(options.rps), flag(options.rpm), flag(options.rpd)];
    match client.eval(RATE_LIMIT_HASH_SCRIPT, &[key], &args).await {
        Ok(redis::Value::Array(items)) if items.len() >= 3 => Some(SharedRateCounts {
            rps: redis_int(&items[0]),
            rpm: redis_int(&items[1]),
            rpd: redis_int(&items[2]),
        }),
        _ => None,
    }
}

/// `incrementSharedRateLimitCounters(redisClient, keyPrefix, apiKey, options = all true)`.
/// Returns None when Redis is missing/not ready or the script failed.
pub async fn increment_shared_rate_limit_counters(
    redis_client: Option<&Redis>,
    key_prefix: &str,
    api_key: &str,
    options: Option<SharedRateLimitIncrementOptions>,
) -> Option<SharedRateCounts> {
    read_or_increment_shared_rate_limit_counters(redis_client, key_prefix, api_key, options.unwrap_or_default()).await
}

/// `readSharedRateLimitCounters(redisClient, keyPrefix, apiKey)`
pub async fn read_shared_rate_limit_counters(redis_client: Option<&Redis>, key_prefix: &str, api_key: &str) -> Option<SharedRateCounts> {
    read_or_increment_shared_rate_limit_counters(
        redis_client,
        key_prefix,
        api_key,
        SharedRateLimitIncrementOptions { rps: false, rpm: false, rpd: false },
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derivation_matches_node_crypto() {
        // node: crypto.pbkdf2Sync('sk-test', hmac('s3cret','rate-limit:api-key:'), 1000, 32, 'sha256')
        let d = derive_api_key_hash_with("s3cret", HASH_CONTEXT, "sk-test", 1000, 32);
        assert_eq!(d, "89c690db48ddac3aaeeb659f3cc52bfce4bbb100c1592be04f587682bffa97a1");
    }

    #[test]
    fn buckets() {
        let (s, m, d) = rate_limit_buckets(1_700_000_000_123);
        assert_eq!((s.as_str(), m.as_str(), d.as_str()), ("1700000000", "28333333", "19675"));
    }

    #[test]
    fn hash_cache_roundtrip() {
        let a = hash_api_key("cache-test-key");
        let b = hash_api_key("cache-test-key");
        assert_eq!(a, b);
        assert_eq!(a.len(), 64);
    }

    struct RedisServer(std::process::Child);
    impl Drop for RedisServer {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    async fn start_redis() -> Option<(RedisServer, std::sync::Arc<Redis>)> {
        let port = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").ok()?;
            l.local_addr().ok()?.port()
        };
        let child = std::process::Command::new("/usr/bin/redis-server")
            .args(["--port", &port.to_string(), "--bind", "127.0.0.1", "--save", "", "--appendonly", "no"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .ok()?;
        let server = RedisServer(child);
        let client = Redis::new(&format!("redis://127.0.0.1:{port}/0")).ok()?;
        for _ in 0..50 {
            if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        client.spawn_connect();
        client.wait_ready(std::time::Duration::from_secs(5)).await.ok()?;
        Some((server, client))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn lua_counters_against_real_redis() {
        let Some((_server, client)) = start_redis().await else {
            eprintln!("redis-server unavailable; skipping");
            return;
        };
        let prefix = "test:rl:";
        assert_eq!(read_shared_rate_limit_counters(Some(&client), prefix, "k1").await, Some(SharedRateCounts::default()));
        let c = increment_shared_rate_limit_counters(Some(&client), prefix, "k1", None).await.unwrap();
        assert_eq!(c.rpd, 1.0);
        assert!(c.rps >= 1.0 && c.rpm >= 1.0);
        // partial increments only touch the selected windows
        let c2 = increment_shared_rate_limit_counters(Some(&client), prefix, "k1", Some(SharedRateLimitIncrementOptions { rps: false, rpm: false, rpd: true }))
            .await
            .unwrap();
        assert_eq!(c2.rpd, 2.0);
        assert!(c2.rpm == c.rpm || c2.rpm == 0.0, "rpm must not be incremented");
        // the API key itself is never stored
        let key = format!("{prefix}{}", hash_api_key("k1"));
        let fields = client.hgetall(&key).await.unwrap();
        assert_eq!(fields.get("d_count").map(String::as_str), Some("2"));
        assert!(client.pttl(&key).await.unwrap() > 89_000_000);
        // concurrent increments are atomic: exactly N for the day window
        let n = 200;
        let futs = (0..n).map(|_| {
            let client = client.clone();
            async move { increment_shared_rate_limit_counters(Some(&client), prefix, "k2", None).await.unwrap() }
        });
        let results = futures::future::join_all(futs).await;
        let mut days: Vec<i64> = results.iter().map(|r| r.rpd as i64).collect();
        days.sort();
        assert_eq!(days, (1..=n).collect::<Vec<_>>());
        let read = read_shared_rate_limit_counters(Some(&client), prefix, "k2").await.unwrap();
        assert_eq!(read.rpd, n as f64);
        // throughput sample (digests warmed first; PBKDF2 is slow in debug builds)
        for i in 0..50 {
            hash_api_key_async(&format!("k3-{i}")).await;
        }
        let start = std::time::Instant::now();
        let futs = (0..2000).map(|i| {
            let client = client.clone();
            async move { increment_shared_rate_limit_counters(Some(&client), prefix, &format!("k3-{}", i % 50), None).await }
        });
        let ok = futures::future::join_all(futs).await.into_iter().filter(Option::is_some).count();
        assert_eq!(ok, 2000);
        eprintln!("shared rate-limit increments: 2000 in {:?}", start.elapsed());
        // no client / not ready -> None (callers fall back to local counters)
        assert_eq!(read_shared_rate_limit_counters(None, prefix, "k1").await, None);
    }

    #[test]
    fn js_number_serialization() {
        let c = SharedRateCounts { rps: 1.0, rpm: 2.5, rpd: 3.0 };
        assert_eq!(serde_json::to_string(&c).unwrap(), r#"{"rps":1,"rpm":2.5,"rpd":3}"#);
    }
}
