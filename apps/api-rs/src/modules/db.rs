//! Rust port of `apps/api/modules/db.ts`.
//!
//! Wraps the `redis` crate with the same surface the TS code used (`get`, `set`, `hget`,
//! `hset`, `eval`, `publish`, `subscribe`, `duplicate`, `multi`, ...), plus a
//! `status()` that reports `ready` while the connection works. The connection manager
//! reconnects with backoff on its own, like the TS client's reconnect timer.
//!
//! Fix vs. the original: `multi()` sends MULTI/EXEC as one atomic pipeline. The TS
//! version issued MULTI, each command and EXEC as separate awaited calls on a shared
//! client, so commands from concurrent requests could land inside another request's
//! transaction.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

use once_cell::sync::{Lazy, OnceCell};
use redis::aio::ConnectionManager;
use redis::{AsyncCommands, Value as RedisValue};
use tokio::sync::{broadcast, watch};

use crate::support::env;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RedisStatus {
    Wait,
    Connecting,
    Reconnecting,
    Ready,
    End,
}

impl RedisStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            RedisStatus::Wait => "wait",
            RedisStatus::Connecting => "connecting",
            RedisStatus::Reconnecting => "reconnecting",
            RedisStatus::Ready => "ready",
            RedisStatus::End => "end",
        }
    }
    fn from_u8(v: u8) -> Self {
        match v {
            0 => RedisStatus::Wait,
            1 => RedisStatus::Connecting,
            2 => RedisStatus::Reconnecting,
            3 => RedisStatus::Ready,
            _ => RedisStatus::End,
        }
    }
    fn to_u8(self) -> u8 {
        match self {
            RedisStatus::Wait => 0,
            RedisStatus::Connecting => 1,
            RedisStatus::Reconnecting => 2,
            RedisStatus::Ready => 3,
            RedisStatus::End => 4,
        }
    }
}

/// Pub/sub message delivered to `on_message` subscribers.
#[derive(Clone, Debug)]
pub struct PubSubMessage {
    pub channel: String,
    pub message: String,
}

pub struct Redis {
    client: redis::Client,
    connection_string: String,
    manager: OnceCell<ConnectionManager>,
    status: AtomicU8,
    ready_tx: watch::Sender<bool>,
    messages: broadcast::Sender<PubSubMessage>,
    subscriptions: parking_lot::Mutex<Vec<String>>,
    pubsub_started: parking_lot::Mutex<bool>,
}

pub type RedisError = anyhow::Error;

impl Redis {
    pub fn new(connection_string: &str) -> anyhow::Result<Arc<Redis>> {
        let client = redis::Client::open(connection_string)?;
        let (ready_tx, _) = watch::channel(false);
        let (messages, _) = broadcast::channel(1024);
        Ok(Arc::new(Redis {
            client,
            connection_string: connection_string.to_string(),
            manager: OnceCell::new(),
            status: AtomicU8::new(RedisStatus::Wait.to_u8()),
            ready_tx,
            messages,
            subscriptions: parking_lot::Mutex::new(Vec::new()),
            pubsub_started: parking_lot::Mutex::new(false),
        }))
    }

    pub fn status(&self) -> RedisStatus {
        RedisStatus::from_u8(self.status.load(Ordering::Relaxed))
    }

    pub fn is_ready(&self) -> bool {
        self.status() == RedisStatus::Ready
    }

    fn set_status(&self, s: RedisStatus) {
        let prev = self.status.swap(s.to_u8(), Ordering::Relaxed);
        if s == RedisStatus::Ready && prev != RedisStatus::Ready.to_u8() {
            let _ = self.ready_tx.send(true);
        }
    }

    /// Connect in the background, retrying with exponential backoff (max 30s).
    pub fn spawn_connect(self: &Arc<Self>) {
        let this = self.clone();
        tokio::spawn(async move {
            let mut attempts: u32 = 0;
            loop {
                if this.manager.get().is_some() {
                    return;
                }
                this.set_status(if attempts == 0 { RedisStatus::Connecting } else { RedisStatus::Reconnecting });
                let cfg = redis::aio::ConnectionManagerConfig::new()
                    .set_connection_timeout(Duration::from_secs(10))
                    .set_response_timeout(Duration::from_secs(30))
                    .set_max_delay(30_000);
                match ConnectionManager::new_with_config(this.client.clone(), cfg).await {
                    Ok(mgr) => {
                        let _ = this.manager.set(mgr);
                        this.set_status(RedisStatus::Ready);
                        tracing::info!("Redis client is ready.");
                        return;
                    }
                    Err(e) => {
                        let delay = (1000u64 * 2u64.saturating_pow(attempts)).min(30_000);
                        tracing::error!("Redis connection error: {e}. Reconnecting in {delay}ms...");
                        attempts += 1;
                        tokio::time::sleep(Duration::from_millis(delay)).await;
                    }
                }
            }
        });
    }

    /// Resolves when the client first becomes ready.
    pub async fn wait_ready(&self, timeout: Duration) -> anyhow::Result<()> {
        if self.is_ready() {
            return Ok(());
        }
        let mut rx = self.ready_tx.subscribe();
        let fut = async {
            loop {
                if *rx.borrow() {
                    return;
                }
                if rx.changed().await.is_err() {
                    return;
                }
            }
        };
        match tokio::time::timeout(timeout, fut).await {
            Ok(()) if self.is_ready() => Ok(()),
            _ => Err(anyhow::anyhow!(
                "Redis connection attempt timed out after {} seconds. Status: {}",
                timeout.as_secs(),
                self.status().as_str()
            )),
        }
    }

    fn conn(&self) -> anyhow::Result<ConnectionManager> {
        self.manager.get().cloned().ok_or_else(|| anyhow::anyhow!("Redis client is not connected."))
    }

    fn track<T>(&self, r: redis::RedisResult<T>) -> anyhow::Result<T> {
        match r {
            Ok(v) => {
                if self.status() != RedisStatus::Ready && self.manager.get().is_some() {
                    self.set_status(RedisStatus::Ready);
                }
                Ok(v)
            }
            Err(e) => {
                if e.is_connection_dropped() || e.is_io_error() || e.is_timeout() || e.is_connection_refusal() {
                    self.set_status(RedisStatus::Reconnecting);
                }
                Err(anyhow::anyhow!(e))
            }
        }
    }

    /// Raw command (`sendCommand`).
    pub async fn send_command(&self, command: &str, args: &[String]) -> anyhow::Result<RedisValue> {
        let mut c = self.conn()?;
        let mut cmd = redis::cmd(command);
        for a in args {
            cmd.arg(a);
        }
        let r = cmd.query_async::<RedisValue>(&mut c).await;
        self.track(r)
    }

    pub async fn get(&self, key: &str) -> anyhow::Result<Option<String>> {
        let mut c = self.conn()?;
        let r = c.get::<_, Option<String>>(key).await;
        self.track(r)
    }

    /// `SET key value [args...]` (e.g. `["PX", "1000", "NX"]`). Returns "OK" or None.
    pub async fn set(&self, key: &str, value: &str, args: &[&str]) -> anyhow::Result<Option<String>> {
        let mut c = self.conn()?;
        let mut cmd = redis::cmd("SET");
        cmd.arg(key).arg(value);
        for a in args {
            cmd.arg(*a);
        }
        let r = cmd.query_async::<Option<String>>(&mut c).await;
        self.track(r)
    }

    pub async fn del(&self, keys: &[&str]) -> anyhow::Result<i64> {
        let mut c = self.conn()?;
        let r = c.del::<_, i64>(keys).await;
        self.track(r)
    }

    pub async fn hget(&self, key: &str, field: &str) -> anyhow::Result<Option<String>> {
        let mut c = self.conn()?;
        let r = c.hget::<_, _, Option<String>>(key, field).await;
        self.track(r)
    }

    pub async fn hset(&self, key: &str, field: &str, value: &str) -> anyhow::Result<i64> {
        let mut c = self.conn()?;
        let r = c.hset::<_, _, _, i64>(key, field, value).await;
        self.track(r)
    }

    pub async fn hdel(&self, key: &str, fields: &[&str]) -> anyhow::Result<i64> {
        let mut c = self.conn()?;
        let r = c.hdel::<_, _, i64>(key, fields).await;
        self.track(r)
    }

    pub async fn hgetall(&self, key: &str) -> anyhow::Result<indexmap::IndexMap<String, String>> {
        let mut c = self.conn()?;
        let r = c.hgetall::<_, Vec<(String, String)>>(key).await;
        self.track(r).map(|v| v.into_iter().collect())
    }

    pub async fn lpush(&self, key: &str, value: &str) -> anyhow::Result<i64> {
        let mut c = self.conn()?;
        let r = c.lpush::<_, _, i64>(key, value).await;
        self.track(r)
    }

    pub async fn lrange(&self, key: &str, start: isize, stop: isize) -> anyhow::Result<Vec<String>> {
        let mut c = self.conn()?;
        let r = c.lrange::<_, Vec<String>>(key, start, stop).await;
        self.track(r)
    }

    pub async fn ltrim(&self, key: &str, start: isize, stop: isize) -> anyhow::Result<()> {
        let mut c = self.conn()?;
        let r = c.ltrim::<_, ()>(key, start, stop).await;
        self.track(r)
    }

    pub async fn sadd(&self, key: &str, members: &[&str]) -> anyhow::Result<i64> {
        let mut c = self.conn()?;
        let r = c.sadd::<_, _, i64>(key, members).await;
        self.track(r)
    }

    pub async fn smembers(&self, key: &str) -> anyhow::Result<Vec<String>> {
        let mut c = self.conn()?;
        let r = c.smembers::<_, Vec<String>>(key).await;
        self.track(r)
    }

    pub async fn srem(&self, key: &str, members: &[&str]) -> anyhow::Result<i64> {
        let mut c = self.conn()?;
        let r = c.srem::<_, _, i64>(key, members).await;
        self.track(r)
    }

    pub async fn pttl(&self, key: &str) -> anyhow::Result<i64> {
        let mut c = self.conn()?;
        let r = c.pttl::<_, i64>(key).await;
        self.track(r)
    }

    pub async fn pexpire(&self, key: &str, ms: i64) -> anyhow::Result<bool> {
        let mut c = self.conn()?;
        let r = c.pexpire::<_, bool>(key, ms).await;
        self.track(r)
    }

    pub async fn incr_by(&self, key: &str, by: i64) -> anyhow::Result<i64> {
        let mut c = self.conn()?;
        let r = c.incr::<_, _, i64>(key, by).await;
        self.track(r)
    }

    pub async fn keys(&self, pattern: &str) -> anyhow::Result<Vec<String>> {
        let mut c = self.conn()?;
        let r = c.keys::<_, Vec<String>>(pattern).await;
        self.track(r)
    }

    pub async fn publish(&self, channel: &str, message: &str) -> anyhow::Result<i64> {
        let mut c = self.conn()?;
        let r = c.publish::<_, _, i64>(channel, message).await;
        self.track(r)
    }

    /// `EVAL script numKeys ...args`
    pub async fn eval(&self, script: &str, keys: &[String], args: &[String]) -> anyhow::Result<RedisValue> {
        let mut c = self.conn()?;
        let mut cmd = redis::cmd("EVAL");
        cmd.arg(script).arg(keys.len());
        for k in keys {
            cmd.arg(k);
        }
        for a in args {
            cmd.arg(a);
        }
        let r = cmd.query_async::<RedisValue>(&mut c).await;
        self.track(r)
    }

    /// Atomic MULTI/EXEC of HSET/DEL commands.
    pub fn multi(&self) -> RedisMulti<'_> {
        RedisMulti { client: self, pipe: { let mut p = redis::pipe(); p.atomic(); p } }
    }

    /// A dedicated connection (used for WATCH-based optimistic transactions).
    pub async fn duplicate(&self) -> anyhow::Result<DedicatedConnection> {
        let conn = self.client.get_multiplexed_async_connection().await?;
        Ok(DedicatedConnection { conn })
    }

    /// Subscribe to a channel; messages are delivered through `on_message()`.
    pub async fn subscribe(self: &Arc<Self>, channel: &str) -> anyhow::Result<()> {
        {
            let mut subs = self.subscriptions.lock();
            if !subs.iter().any(|c| c == channel) {
                subs.push(channel.to_string());
            }
        }
        let mut started = self.pubsub_started.lock();
        if *started {
            return Ok(());
        }
        *started = true;
        drop(started);
        let this = self.clone();
        tokio::spawn(async move {
            let mut backoff = 1000u64;
            loop {
                match this.client.get_async_pubsub().await {
                    Ok(mut ps) => {
                        let channels = this.subscriptions.lock().clone();
                        let mut ok = true;
                        for ch in &channels {
                            if let Err(e) = ps.subscribe(ch).await {
                                tracing::error!("Redis subscribe error: {e}");
                                ok = false;
                            }
                        }
                        if ok {
                            backoff = 1000;
                            let mut stream = ps.on_message();
                            use futures::StreamExt;
                            while let Some(msg) = stream.next().await {
                                let channel = msg.get_channel_name().to_string();
                                let payload: String = msg.get_payload().unwrap_or_default();
                                let _ = this.messages.send(PubSubMessage { channel, message: payload });
                            }
                        }
                    }
                    Err(e) => tracing::error!("Redis pubsub connection error: {e}"),
                }
                tokio::time::sleep(Duration::from_millis(backoff)).await;
                backoff = (backoff * 2).min(30_000);
            }
        });
        Ok(())
    }

    pub fn on_message(&self) -> broadcast::Receiver<PubSubMessage> {
        self.messages.subscribe()
    }

    pub fn connection_string(&self) -> &str {
        &self.connection_string
    }
}

pub struct RedisMulti<'a> {
    client: &'a Redis,
    pipe: redis::Pipeline,
}

impl<'a> RedisMulti<'a> {
    pub fn hset(mut self, key: &str, field: &str, value: &str) -> Self {
        self.pipe.hset(key, field, value).ignore();
        self
    }
    pub fn del(mut self, keys: &[&str]) -> Self {
        self.pipe.del(keys).ignore();
        self
    }
    pub async fn exec(self) -> anyhow::Result<()> {
        let mut c = self.client.conn()?;
        let r = self.pipe.query_async::<()>(&mut c).await;
        self.client.track(r)
    }
}

/// Dedicated connection for WATCH/MULTI/EXEC optimistic transactions.
pub struct DedicatedConnection {
    conn: redis::aio::MultiplexedConnection,
}

impl DedicatedConnection {
    pub async fn watch(&mut self, keys: &[&str]) -> anyhow::Result<()> {
        redis::cmd("WATCH").arg(keys).query_async::<()>(&mut self.conn).await?;
        Ok(())
    }
    pub async fn unwatch(&mut self) -> anyhow::Result<()> {
        redis::cmd("UNWATCH").query_async::<()>(&mut self.conn).await?;
        Ok(())
    }
    pub async fn hget(&mut self, key: &str, field: &str) -> anyhow::Result<Option<String>> {
        Ok(self.conn.hget(key, field).await?)
    }
    pub async fn get(&mut self, key: &str) -> anyhow::Result<Option<String>> {
        Ok(self.conn.get(key).await?)
    }
    /// Execute an atomic HSET/DEL batch. Returns false when a watched key changed (EXEC nil).
    pub async fn exec_hset_del(&mut self, hsets: &[(&str, &str, &str)], dels: &[&str]) -> anyhow::Result<bool> {
        let mut pipe = redis::pipe();
        pipe.atomic();
        for (k, f, v) in hsets {
            pipe.hset(*k, *f, *v).ignore();
        }
        if !dels.is_empty() {
            pipe.del(dels).ignore();
        }
        let r: Option<()> = pipe.query_async(&mut self.conn).await?;
        Ok(r.is_some())
    }
}

// ---------------------------------------------------------------------------
// Global client (module-level `redis` export in TS)
// ---------------------------------------------------------------------------

fn build_redis_connection_string() -> anyhow::Result<String> {
    let url_from_env = env::raw("REDIS_URL").filter(|s| !s.trim().is_empty());
    let user = env::raw("REDIS_USERNAME").filter(|s| !s.is_empty());
    let pass = env::raw("REDIS_PASSWORD").filter(|s| !s.is_empty());
    let db = env::raw("REDIS_DB").filter(|s| !s.is_empty()).unwrap_or_else(|| "0".into());
    let use_tls = env::raw("REDIS_TLS").as_deref() == Some("true");
    let Some(url_from_env) = url_from_env else {
        anyhow::bail!("Essential Redis environment variables missing: REDIS_URL (containing host:port).");
    };
    let protocol = if use_tls { "rediss" } else { "redis" };

    if url_from_env.contains("://") {
        let mut url = url::Url::parse(&url_from_env)?;
        if let Some(u) = &user {
            let _ = url.set_username(u);
        }
        if let Some(p) = &pass {
            let _ = url.set_password(Some(p));
        }
        if url.path().is_empty() || url.path() == "/" {
            url.set_path(&format!("/{db}"));
        }
        let rest = url.as_str().split_once("://").map(|(_, r)| r.to_string()).unwrap_or_default();
        tracing::info!(
            "Connecting to: {protocol}://<username>:<password>@{}{}",
            url.host_str().unwrap_or(""),
            url.path()
        );
        return Ok(format!("{protocol}://{rest}"));
    }

    let (Some(user), Some(pass)) = (user.clone(), pass.clone()) else {
        let mut missing = vec![];
        if user.is_none() {
            missing.push("REDIS_USERNAME");
        }
        if pass.is_none() {
            missing.push("REDIS_PASSWORD");
        }
        anyhow::bail!("Essential Redis environment variables missing: {}.", missing.join(", "));
    };
    let parts: Vec<&str> = url_from_env.split(':').collect();
    if parts.len() != 2 || parts[0].is_empty() || parts[1].parse::<u16>().is_err() {
        anyhow::bail!("Invalid REDIS_URL format. Expected host:port, received: '{url_from_env}'");
    }
    let enc = |s: &str| percent_encoding::utf8_percent_encode(s, percent_encoding::NON_ALPHANUMERIC).to_string();
    tracing::info!("Connecting to: {protocol}://<username>:<password>@{}:{}/{db}", parts[0], parts[1]);
    Ok(format!("{protocol}://{}:{}@{}:{}/{db}", enc(&user), enc(&pass), parts[0], parts[1]))
}

static REDIS: Lazy<Option<Arc<Redis>>> = Lazy::new(|| match build_redis_connection_string().and_then(|s| Redis::new(&s)) {
    Ok(client) => {
        client.spawn_connect();
        Some(client)
    }
    Err(err) => {
        tracing::warn!("[db.ts] Redis disabled: {err}");
        None
    }
});

/// The shared client (`import redis from './db.js'`), None when Redis is not configured.
pub fn redis() -> Option<Arc<Redis>> {
    REDIS.clone()
}

/// A client only when it's ready (`redis && redis.status === 'ready'`).
pub fn redis_ready() -> Option<Arc<Redis>> {
    REDIS.as_ref().filter(|r| r.is_ready()).cloned()
}

/// `redisReadyPromise`: resolves once ready, errors after 20s. None when Redis is disabled.
pub async fn redis_ready_promise() -> Option<anyhow::Result<()>> {
    let r = REDIS.clone()?;
    Some(r.wait_ready(Duration::from_secs(20)).await)
}

/// Convert a redis Value into JSON-ish (for EVAL results).
pub fn redis_value_to_json(v: &RedisValue) -> serde_json::Value {
    use serde_json::Value as J;
    match v {
        RedisValue::Nil => J::Null,
        RedisValue::Int(i) => J::from(*i),
        RedisValue::BulkString(b) => J::String(String::from_utf8_lossy(b).into_owned()),
        RedisValue::SimpleString(s) => J::String(s.clone()),
        RedisValue::Okay => J::String("OK".into()),
        RedisValue::Array(a) | RedisValue::Set(a) => J::Array(a.iter().map(redis_value_to_json).collect()),
        RedisValue::Double(d) => serde_json::Number::from_f64(*d).map(J::Number).unwrap_or(J::Null),
        RedisValue::Boolean(b) => J::Bool(*b),
        RedisValue::Map(m) => J::Array(m.iter().flat_map(|(k, v)| [redis_value_to_json(k), redis_value_to_json(v)]).collect()),
        RedisValue::VerbatimString { text, .. } => J::String(text.clone()),
        _ => J::Null,
    }
}
