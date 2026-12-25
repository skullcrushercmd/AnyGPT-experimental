//! The HTTP listener behind `server.ts`'s `app.listen(port)` / `app.stop()` (Bun's
//! `Bun.serve` in the TS): binds the port (optionally with `SO_REUSEPORT`, as
//! `BUN_REUSE_PORT=1` did), serves HTTP/1.1 + HTTP/2 + WebSocket upgrades through
//! the compat router, counts in-flight requests for draining, closes connections that
//! stay idle longer than the idle timeout (Bun's `idleTimeout`, `BUN_IDLE_TIMEOUT_SECONDS`)
//! and shuts down gracefully.
//!
//! A request counts as active from the moment it arrives until its response body has
//! been sent completely (or the client went away), so a streamed response keeps the
//! instance from finishing its drain early. Health routes, WebSocket upgrades and
//! requests rejected while draining are not counted (as in the TS middleware).

use std::convert::Infallible;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::ConnectInfo;
use bytes::Bytes;
use hyper::body::{Frame, SizeHint};
use hyper_util::rt::{TokioExecutor, TokioIo};
use once_cell::sync::Lazy;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{watch, Notify};

use crate::support::compat::CompiledServer;

static CLOCK_START: Lazy<Instant> = Lazy::new(Instant::now);

fn clock_ms() -> u64 {
    CLOCK_START.elapsed().as_millis() as u64
}

/// Bind `host:port` (`HOST` env, default `0.0.0.0`) with `SO_REUSEADDR` and, when
/// `reuse_port`, `SO_REUSEPORT` so several processes can share the port.
pub fn bind_listener(port: u16, reuse_port: bool) -> std::io::Result<TcpListener> {
    let host = std::env::var("HOST").ok().map(|h| h.trim().to_string()).filter(|h| !h.is_empty());
    let addr: SocketAddr = match host {
        Some(h) => {
            let h = h.trim_start_matches('[').trim_end_matches(']').to_string();
            match h.parse::<std::net::IpAddr>() {
                Ok(ip) => SocketAddr::new(ip, port),
                Err(_) if h == "localhost" => SocketAddr::from(([127, 0, 0, 1], port)),
                Err(_) => SocketAddr::from(([0, 0, 0, 0], port)),
            }
        }
        None => SocketAddr::from(([0, 0, 0, 0], port)),
    };
    let socket = if addr.is_ipv4() { tokio::net::TcpSocket::new_v4()? } else { tokio::net::TcpSocket::new_v6()? };
    socket.set_reuseaddr(true)?;
    #[cfg(unix)]
    if reuse_port {
        socket.set_reuseport(true)?;
    }
    #[cfg(not(unix))]
    let _ = reuse_port;
    socket.set_nodelay(true)?;
    socket.bind(addr)?;
    socket.listen(4096)
}

/// Decides per request whether it counts as an active (drain-blocking) request.
pub type CountPolicy = Arc<dyn Fn(&http::Request<Body>) -> bool + Send + Sync>;

/// Shared counters of a running listener.
#[derive(Default)]
pub struct ServeStats {
    /// Requests counted by the policy and not finished yet (`activeHttpRequests`).
    pub active_requests: AtomicUsize,
    /// Open TCP connections.
    pub open_connections: AtomicUsize,
    connections_closed: Notify,
}

impl ServeStats {
    pub fn active(&self) -> usize {
        self.active_requests.load(Ordering::SeqCst)
    }
}

/// Decrements a counter when dropped.
struct CountGuard {
    counter: Arc<ServeStats>,
    conn: Arc<ConnState>,
    counted: bool,
}

impl Drop for CountGuard {
    fn drop(&mut self) {
        if self.counted {
            self.counter.active_requests.fetch_sub(1, Ordering::SeqCst);
        }
        self.conn.active.fetch_sub(1, Ordering::SeqCst);
        self.conn.touch();
    }
}

/// A response body that releases its request's counters once fully sent or dropped.
struct GuardedBody {
    inner: Body,
    guard: Option<CountGuard>,
}

impl hyper::body::Body for GuardedBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        let r = Pin::new(&mut self.inner).poll_frame(cx);
        if matches!(r, Poll::Ready(None) | Poll::Ready(Some(Err(_)))) {
            self.guard.take();
        }
        r
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

/// Per-connection activity bookkeeping for the idle timeout.
struct ConnState {
    last_activity_ms: AtomicU64,
    active: AtomicUsize,
}

impl ConnState {
    fn touch(&self) {
        self.last_activity_ms.store(clock_ms(), Ordering::Relaxed);
    }
}

/// TCP stream that records read/write activity.
struct TrackedIo {
    inner: TcpStream,
    state: Arc<ConnState>,
}

impl AsyncRead for TrackedIo {
    fn poll_read(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<std::io::Result<()>> {
        let before = buf.filled().len();
        let r = Pin::new(&mut self.inner).poll_read(cx, buf);
        if matches!(r, Poll::Ready(Ok(()))) && buf.filled().len() > before {
            self.state.touch();
        }
        r
    }
}

impl AsyncWrite for TrackedIo {
    fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &[u8]) -> Poll<std::io::Result<usize>> {
        let r = Pin::new(&mut self.inner).poll_write(cx, buf);
        if matches!(r, Poll::Ready(Ok(n)) if n > 0) {
            self.state.touch();
        }
        r
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
    fn poll_write_vectored(mut self: Pin<&mut Self>, cx: &mut Context<'_>, bufs: &[std::io::IoSlice<'_>]) -> Poll<std::io::Result<usize>> {
        let r = Pin::new(&mut self.inner).poll_write_vectored(cx, bufs);
        if matches!(r, Poll::Ready(Ok(n)) if n > 0) {
            self.state.touch();
        }
        r
    }
    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }
}

fn is_upgrade(req: &http::Request<Body>) -> bool {
    req.headers()
        .get(http::header::UPGRADE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("websocket"))
}

/// Options of [`serve`].
pub struct ServeOptions {
    /// Close connections idle (no bytes, no request in flight) this long; None = never.
    pub idle_timeout: Option<Duration>,
    /// Which requests count as active.
    pub count_policy: CountPolicy,
}

/// Serve `compiled` on `listener` until `shutdown` turns true; then stop accepting,
/// ask every connection to close after its in-flight requests, and return once all
/// connections are closed or `close_deadline` passed.
pub async fn serve(
    listener: TcpListener,
    compiled: Arc<CompiledServer>,
    stats: Arc<ServeStats>,
    options: ServeOptions,
    mut shutdown: watch::Receiver<bool>,
    close_deadline: Duration,
) {
    let builder = Arc::new(hyper_util::server::conn::auto::Builder::new(TokioExecutor::new()));
    let options = Arc::new(options);
    loop {
        let accepted = tokio::select! {
            r = listener.accept() => r,
            _ = shutdown.wait_for(|v| *v) => break,
        };
        let (stream, peer) = match accepted {
            Ok(a) => a,
            Err(err) => {
                // EMFILE and friends: back off briefly instead of spinning.
                tracing::warn!("[Server] accept failed: {err}");
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let conn_state = Arc::new(ConnState { last_activity_ms: AtomicU64::new(clock_ms()), active: AtomicUsize::new(0) });
        let io = TokioIo::new(TrackedIo { inner: stream, state: conn_state.clone() });
        let compiled = compiled.clone();
        let stats_c = stats.clone();
        let opts = options.clone();
        let builder = builder.clone();
        let mut conn_shutdown = shutdown.clone();
        stats.open_connections.fetch_add(1, Ordering::SeqCst);
        tokio::spawn(async move {
            let svc_state = conn_state.clone();
            let svc_stats = stats_c.clone();
            let svc_opts = opts.clone();
            let service = hyper::service::service_fn(move |req: http::Request<hyper::body::Incoming>| {
                let compiled = compiled.clone();
                let stats = svc_stats.clone();
                let conn = svc_state.clone();
                let opts = svc_opts.clone();
                async move {
                    let mut req = req.map(Body::new);
                    req.extensions_mut().insert(ConnectInfo(peer));
                    let counted = !is_upgrade(&req) && (opts.count_policy)(&req);
                    if counted {
                        stats.active_requests.fetch_add(1, Ordering::SeqCst);
                    }
                    conn.active.fetch_add(1, Ordering::SeqCst);
                    let guard = CountGuard { counter: stats, conn, counted };
                    let resp = compiled.handle(req).await;
                    let (parts, body) = resp.into_parts();
                    Ok::<_, Infallible>(http::Response::from_parts(parts, GuardedBody { inner: body, guard: Some(guard) }))
                }
            });
            let conn = builder.serve_connection_with_upgrades(io, service);
            tokio::pin!(conn);
            let idle = opts.idle_timeout;
            let tick = idle.map(|d| (d / 4).clamp(Duration::from_millis(100), Duration::from_secs(5))).unwrap_or(Duration::from_secs(3600));
            let mut ticker = tokio::time::interval(tick);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            let mut closing = false;
            loop {
                tokio::select! {
                    res = conn.as_mut() => {
                        if let Err(err) = res {
                            tracing::debug!("[Server] connection from {peer} ended with error: {err}");
                        }
                        break;
                    }
                    _ = conn_shutdown.wait_for(|v| *v), if !closing => {
                        closing = true;
                        conn.as_mut().graceful_shutdown();
                    }
                    _ = ticker.tick(), if idle.is_some() && !closing => {
                        let idle_for = clock_ms().saturating_sub(conn_state.last_activity_ms.load(Ordering::Relaxed));
                        if conn_state.active.load(Ordering::SeqCst) == 0 && idle.is_some_and(|d| idle_for >= d.as_millis() as u64) {
                            closing = true;
                            conn.as_mut().graceful_shutdown();
                        }
                    }
                }
            }
            if stats_c.open_connections.fetch_sub(1, Ordering::SeqCst) == 1 {
                stats_c.connections_closed.notify_waiters();
            }
        });
    }
    drop(listener);
    let deadline = tokio::time::Instant::now() + close_deadline;
    while stats.open_connections.load(Ordering::SeqCst) > 0 {
        let notified = stats.connections_closed.notified();
        if stats.open_connections.load(Ordering::SeqCst) == 0 {
            break;
        }
        if tokio::time::timeout_at(deadline, notified).await.is_err() {
            break;
        }
    }
}
