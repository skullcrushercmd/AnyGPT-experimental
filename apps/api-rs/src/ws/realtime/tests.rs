use super::*;

use std::net::SocketAddr;

use futures_util::{SinkExt, StreamExt};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::handshake::server::{Request as HsRequest, Response as HsResponse};
use tokio_tungstenite::tungstenite::Message;

use crate::modules::user_data::generate_user_api_key_with;
use crate::support::compat::{listen, Server, ServerOptions};

type Client = WebSocketStream<MaybeTlsStream<TcpStream>>;

static LOG_DIR: Lazy<tempfile::TempDir> = Lazy::new(|| {
    let dir = tempfile::tempdir().unwrap();
    std::env::set_var("ANYGPT_LOG_DIR", dir.path());
    dir
});

// ---------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------

#[test]
fn openai_host_detection() {
    assert!(is_openai_host(Some("https://api.openai.com/v1/chat/completions")));
    assert!(is_openai_host(Some("https://eu.api.OpenAI.com/v1")));
    assert!(is_openai_host(Some("wss://openai.com")));
    assert!(!is_openai_host(Some("https://openai.com.evil.example/v1")));
    assert!(!is_openai_host(Some("https://notopenai.com/v1")));
    assert!(!is_openai_host(Some("not a url")));
    assert!(!is_openai_host(None));
}

#[test]
fn realtime_urls() {
    assert_eq!(build_realtime_url(None, "gpt-4o-realtime-preview"), "wss://api.openai.com/v1/realtime?model=gpt-4o-realtime-preview");
    assert_eq!(build_realtime_url(Some("https://api.openai.com/v1/chat/completions"), "m"), "wss://api.openai.com/v1/realtime?model=m");
    assert_eq!(build_realtime_url(Some("https://proxy.example/v1/chat/completions"), "m"), "wss://proxy.example/v1/realtime?model=m");
    assert_eq!(build_realtime_url(Some("http://proxy.example/openai/v1/chat/completions"), "m"), "wss://proxy.example/openai/v1/realtime?model=m");
    assert_eq!(build_realtime_url(Some("ws://127.0.0.1:9/v1/realtime"), "m"), "ws://127.0.0.1:9/v1/realtime?model=m");
    // Invalid provider URL: default base.
    assert_eq!(build_realtime_url(Some("::bad::"), "m"), "wss://api.openai.com/v1/realtime?model=m");
    // Encoding / existing query (fixes).
    assert_eq!(build_realtime_url(None, "a&key=x#y"), "wss://api.openai.com/v1/realtime?model=a%26key%3Dx%23y");
    assert_eq!(build_realtime_url(Some("wss://proxy.example/realtime?api-version=1"), "m"), "wss://proxy.example/realtime?api-version=1&model=m");
}

#[test]
fn provider_selection() {
    let providers = json!([
        { "id": "openai-disabled", "apiKey": "k0", "disabled": true, "models": { "rt": {} } },
        { "id": "openai-nokey", "apiKey": "", "models": { "rt": {} } },
        { "id": "gemini", "apiKey": "k1", "provider_url": "https://generativelanguage.googleapis.com", "models": { "rt": {} } },
        { "apiKey": "k2", "provider_url": "https://api.openai.com/v1/chat/completions", "models": {} },
        { "id": "openai-main", "apiKey": "k3", "provider_url": "https://api.openai.com/v1/chat/completions", "models": { "rt": {} } }
    ]);
    for _ in 0..20 {
        let c = pick_realtime_provider_from(&providers, "rt").unwrap();
        assert_eq!(c.api_key, "k3");
        assert_eq!(c.url, "wss://api.openai.com/v1/realtime?model=rt");
        assert_eq!(c.model, "rt");
    }
    // Fallback: any OpenAI provider (id-less record included, by host).
    let mut seen = std::collections::HashSet::new();
    for _ in 0..200 {
        seen.insert(pick_realtime_provider_from(&providers, "other").unwrap().api_key);
    }
    assert_eq!(seen, ["k2".to_string(), "k3".to_string()].into_iter().collect());
    assert!(pick_realtime_provider_from(&json!([{ "id": "gemini", "apiKey": "x" }]), "rt").is_none());
    assert!(pick_realtime_provider_from(&json!({}), "rt").is_none());
}

fn headers(pairs: &[(&str, &str)]) -> IndexMap<String, String> {
    pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

fn query(pairs: &[(&str, &str)]) -> IndexMap<String, QueryValue> {
    pairs.iter().map(|(k, v)| (k.to_string(), QueryValue::One(v.to_string()))).collect()
}

#[test]
fn client_key_extraction() {
    let none = IndexMap::new();
    let q = IndexMap::new();
    assert_eq!(extract_client_api_key(&headers(&[("authorization", "Bearer abc")]), &q).as_deref(), Some("abc"));
    assert_eq!(extract_client_api_key(&headers(&[("authorization", "bearer  abc ")]), &q).as_deref(), Some("abc"));
    assert_eq!(extract_client_api_key(&headers(&[("authorization", "abc")]), &q).as_deref(), Some("abc"));
    assert_eq!(extract_client_api_key(&headers(&[("api-key", "k1")]), &q).as_deref(), Some("k1"));
    assert_eq!(extract_client_api_key(&headers(&[("authorization", "Bearer h"), ("api-key", "k1")]), &q).as_deref(), Some("h"));
    assert_eq!(extract_client_api_key(&none, &query(&[("api-key", "q1")])).as_deref(), Some("q1"));
    assert_eq!(extract_client_api_key(&none, &query(&[("apikey", "q2")])).as_deref(), Some("q2"));
    assert_eq!(extract_client_api_key(&headers(&[("authorization", "Bearer h")]), &query(&[("api-key", "q1")])).as_deref(), Some("h"));
    let proto = headers(&[("sec-websocket-protocol", "realtime, openai-insecure-api-key.sk-sub, openai-beta.realtime-v1")]);
    assert_eq!(extract_client_api_key(&proto, &q).as_deref(), Some("sk-sub"));
    assert_eq!(extract_client_api_key(&headers(&[("authorization", "Bearer ")]), &q), None);
    assert_eq!(extract_client_api_key(&headers(&[("authorization", "Bearertoken")]), &q).as_deref(), Some("Bearertoken"));
    assert_eq!(extract_client_api_key(&none, &q), None);
}

#[test]
fn usage_parsing() {
    let done = json!({ "type": "response.done", "response": { "usage": { "input_tokens": 12, "output_tokens": 30, "total_tokens": 42 } } });
    assert_eq!(realtime_usage_total(&done.to_string()), Some(42.0));
    assert_eq!(realtime_usage_total(&json!({ "type": "response.done", "response": { "usage": { "output_tokens": 5 } } }).to_string()), Some(5.0));
    assert_eq!(realtime_usage_total(&json!({ "type": "response.done", "response": { "usage": { "input_tokens": 0 } } }).to_string()), None);
    assert_eq!(realtime_usage_total(&json!({ "type": "response.done", "response": {} }).to_string()), None);
    assert_eq!(realtime_usage_total(&json!({ "type": "response.text.delta", "delta": "response.done" }).to_string()), None);
    assert_eq!(realtime_usage_total("response.done but not json"), None);
}

#[test]
fn close_code_mapping() {
    assert_eq!(client_close_for_upstream_close(Some((4001, "bye"))), (4001, "bye".to_string()));
    assert_eq!(client_close_for_upstream_close(Some((1011, ""))), (1011, String::new()));
    assert_eq!(client_close_for_upstream_close(Some((1005, ""))), (1000, String::new()));
    assert_eq!(client_close_for_upstream_close(None), (1000, String::new()));
    let long = "é".repeat(100);
    let (_, r) = client_close_for_upstream_close(Some((1000, &long)));
    assert!(r.len() <= 123 && r.chars().all(|c| c == 'é'));

    let f = upstream_close_for_client_close(Some((4002, "done".into()))).unwrap();
    assert_eq!((u16::from(f.code), f.reason.as_ref()), (4002, "done"));
    assert!(upstream_close_for_client_close(Some((1005, String::new()))).is_none());
    assert_eq!(u16::from(upstream_close_for_client_close(Some((1006, String::new()))).unwrap().code), 1001);
    assert_eq!(u16::from(upstream_close_for_client_close(None).unwrap().code), 1001);
}

#[test]
fn pending_buffer_caps() {
    let s = RealtimeSettings { max_buffered_messages: 3, max_buffered_bytes: 10, ..RealtimeSettings::default() };
    let mut b = PendingBuffer { items: Vec::new(), bytes: 0 };
    assert!(b.push(WsMessage::Text("abcd".into()), &s));
    assert!(b.push(WsMessage::Binary(bytes::Bytes::from_static(b"efgh")), &s));
    assert!(!b.push(WsMessage::Text("ijk".into()), &s)); // 11 bytes
    assert!(b.push(WsMessage::Text("ij".into()), &s));
    assert!(!b.push(WsMessage::Text("".into()), &s)); // 4th message
}

// ---------------------------------------------------------------------------
// End-to-end: gateway + mock upstream + tungstenite client
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum UpEvent {
    Handshake { uri: String, headers: Vec<(String, String)> },
    Msg(Message),
    Flooded(usize),
    Accepted,
    Ended,
}

#[derive(Clone, Copy, PartialEq)]
enum UpMode {
    /// Echo text as `echo:<text>`, binary as-is; a few scripted commands.
    Echo,
    /// Accept TCP but never answer the handshake.
    Hang,
}

async fn mock_upstream(mode: UpMode) -> (SocketAddr, mpsc::UnboundedReceiver<UpEvent>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else { return };
            let tx = tx.clone();
            tokio::spawn(async move {
                if mode == UpMode::Hang {
                    let _ = tx.send(UpEvent::Accepted);
                    tokio::time::sleep(Duration::from_secs(30)).await;
                    drop(stream);
                    return;
                }
                let tx2 = tx.clone();
                let cb = move |req: &HsRequest, resp: HsResponse| {
                    let headers = req.headers().iter().map(|(k, v)| (k.as_str().to_string(), v.to_str().unwrap_or("").to_string())).collect();
                    let _ = tx2.send(UpEvent::Handshake { uri: req.uri().to_string(), headers });
                    Ok(resp)
                };
                let Ok(mut ws) = tokio_tungstenite::accept_hdr_async(stream, cb).await else { return };
                while let Some(Ok(msg)) = ws.next().await {
                    let _ = tx.send(UpEvent::Msg(msg.clone()));
                    match msg {
                        Message::Text(t) if t.starts_with("close:") => {
                            let mut parts = t.splitn(3, ':').skip(1);
                            let code: u16 = parts.next().unwrap().parse().unwrap();
                            let reason = parts.next().unwrap_or("").to_string();
                            let _ = ws.send(Message::Close(Some(CloseFrame { code: CloseCode::from(code), reason: reason.into() }))).await;
                        }
                        Message::Text(t) if t == "drop" => return,
                        Message::Text(t) if t == "usage" => {
                            let ev = json!({ "type": "response.done", "response": { "usage": { "input_tokens": 7, "output_tokens": 11 } } });
                            let _ = ws.send(Message::Text(ev.to_string())).await;
                        }
                        Message::Text(t) if t == "send-binary" => {
                            let _ = ws.send(Message::Binary(vec![0, 159, 146, 150])).await;
                        }
                        Message::Text(t) if t.starts_with("flood:") => {
                            let n: usize = t[6..].parse().unwrap();
                            for i in 0..n {
                                if ws.send(Message::Text(format!("{i}:{}", "x".repeat(64 * 1024)))).await.is_err() {
                                    break;
                                }
                                let _ = tx.send(UpEvent::Flooded(i + 1));
                            }
                        }
                        Message::Text(t) => {
                            let _ = ws.send(Message::Text(format!("echo:{t}"))).await;
                        }
                        Message::Binary(b) => {
                            let _ = ws.send(Message::Binary(b)).await;
                        }
                        _ => {}
                    }
                }
                let _ = tx.send(UpEvent::Ended);
            });
        }
    });
    (addr, rx)
}

struct Gateway {
    port: u16,
    dm: DataManager,
    key: String,
    _dir: tempfile::TempDir,
}

async fn gateway(upstream: Option<SocketAddr>, settings: RealtimeSettings) -> Gateway {
    Lazy::force(&LOG_DIR);
    let dir = tempfile::tempdir().unwrap();
    let provider_url = match upstream {
        Some(a) => format!("ws://{a}/v1/realtime"),
        // A closed port: the upstream connect is refused.
        None => {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let a = l.local_addr().unwrap();
            drop(l);
            format!("ws://{a}/v1/realtime")
        }
    };
    let providers = json!([{ "id": "openai-test", "apiKey": "sk-provider-secret", "provider_url": provider_url, "models": { "gpt-rt": {} } }]);
    std::fs::write(dir.path().join("providers.json"), providers.to_string()).unwrap();
    std::fs::write(dir.path().join("keys.json"), "{}").unwrap();
    std::fs::write(dir.path().join("models.json"), r#"{"object":"list","data":[]}"#).unwrap();
    let dm = DataManager::new_with_paths(dir.path().join("providers.json"), dir.path().join("keys.json"), dir.path().join("models.json"));
    let key = generate_user_api_key_with(&dm, "rt-user", None, None).await.unwrap();

    let mut server = Server::new(ServerOptions::default());
    attach_realtime_web_socket_with(&mut server, Some(dm.clone()), settings);
    let compiled = server.compile();
    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    tokio::spawn(listen(compiled, port, futures::future::pending()));
    for _ in 0..100 {
        if TcpStream::connect(("127.0.0.1", port)).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    Gateway { port, dm, key, _dir: dir }
}

async fn connect(port: u16, path_and_query: &str, extra: &[(&str, &str)]) -> Client {
    let mut req = format!("ws://127.0.0.1:{port}{path_and_query}").into_client_request().unwrap();
    for (k, v) in extra {
        req.headers_mut().insert(tokio_tungstenite::tungstenite::http::HeaderName::from_bytes(k.as_bytes()).unwrap(), HeaderValue::from_str(v).unwrap());
    }
    tokio_tungstenite::connect_async(req).await.expect("client connect").0
}

async fn next_msg(c: &mut Client) -> Message {
    match tokio::time::timeout(Duration::from_secs(5), c.next()).await {
        Ok(Some(Ok(m))) => m,
        other => panic!("expected a message, got {other:?}"),
    }
}

async fn expect_error_then_close(c: &mut Client, kind: &str, message: &str, code: u16) {
    let m = next_msg(c).await;
    let v: Value = serde_json::from_str(m.to_text().unwrap()).unwrap();
    assert_eq!(v, json!({ "type": "error", "error": { "type": kind, "message": message } }));
    expect_close(c, code, None).await;
}

async fn expect_close(c: &mut Client, code: u16, reason: Option<&str>) {
    match next_msg(c).await {
        Message::Close(Some(f)) => {
            assert_eq!(u16::from(f.code), code, "close reason {:?}", f.reason);
            if let Some(r) = reason {
                assert_eq!(f.reason, r);
            }
        }
        other => panic!("expected close {code}, got {other:?}"),
    }
}

async fn next_up(rx: &mut mpsc::UnboundedReceiver<UpEvent>) -> UpEvent {
    tokio::time::timeout(Duration::from_secs(5), rx.recv()).await.expect("upstream event").expect("upstream channel")
}

fn bearer(key: &str) -> String {
    format!("Bearer {key}")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn auth_failures() {
    let (addr, _rx) = mock_upstream(UpMode::Echo).await;
    let gw = gateway(Some(addr), RealtimeSettings::default()).await;

    let mut c = connect(gw.port, "/v1/realtime?model=gpt-rt", &[]).await;
    expect_error_then_close(&mut c, "invalid_request_error", "Missing API key.", 1000).await;

    let mut c = connect(gw.port, "/v1/realtime?model=gpt-rt", &[("authorization", "Bearer nope")]).await;
    expect_error_then_close(&mut c, "invalid_request_error", "Invalid API key.", 1000).await;

    let mut c = connect(gw.port, "/v1/realtime?model=gpt-rt&api-key=wrong", &[]).await;
    expect_error_then_close(&mut c, "invalid_request_error", "Invalid API key.", 1000).await;

    let mut c = connect(gw.port, "/v1/realtime", &[("authorization", &bearer(&gw.key))]).await;
    expect_error_then_close(&mut c, "invalid_request_error", "Model parameter is required.", 1000).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn relays_both_ways_and_bills_usage() {
    let (addr, mut rx) = mock_upstream(UpMode::Echo).await;
    let gw = gateway(Some(addr), RealtimeSettings::default()).await;
    let mut c = connect(gw.port, "/v1/realtime?model=gpt-rt&api-key=ignored-if-header", &[("authorization", &bearer(&gw.key))]).await;

    // Sent immediately: buffered until upstream opens, then flushed in order and type.
    c.send(Message::Text("first".into())).await.unwrap();
    c.send(Message::Binary(vec![1, 2, 3])).await.unwrap();

    let UpEvent::Handshake { uri, headers } = next_up(&mut rx).await else { panic!("handshake first") };
    assert_eq!(uri, "/v1/realtime?model=gpt-rt");
    let get = |name: &str| headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.clone());
    assert_eq!(get("authorization").as_deref(), Some("Bearer sk-provider-secret"));
    assert_eq!(get("openai-beta").as_deref(), Some("realtime=v1"));
    // The client's key never reaches the provider.
    assert!(headers.iter().all(|(_, v)| !v.contains(&gw.key)));
    assert!(get("sec-websocket-protocol").is_none());

    match next_up(&mut rx).await {
        UpEvent::Msg(Message::Text(t)) => assert_eq!(t, "first"),
        e => panic!("{e:?}"),
    }
    match next_up(&mut rx).await {
        UpEvent::Msg(Message::Binary(b)) => assert_eq!(b, vec![1, 2, 3]),
        e => panic!("{e:?}"),
    }
    assert_eq!(next_msg(&mut c).await, Message::Text("echo:first".into()));
    assert_eq!(next_msg(&mut c).await, Message::Binary(vec![1, 2, 3]));

    // Live relay.
    c.send(Message::Text("hello".into())).await.unwrap();
    assert_eq!(next_msg(&mut c).await, Message::Text("echo:hello".into()));
    c.send(Message::Text("send-binary".into())).await.unwrap();
    assert_eq!(next_msg(&mut c).await, Message::Binary(vec![0, 159, 146, 150]));

    // Usage is billed to the client key.
    c.send(Message::Text("usage".into())).await.unwrap();
    let m = next_msg(&mut c).await;
    assert!(m.to_text().unwrap().contains("response.done"));
    let mut usage = 0.0;
    for _ in 0..100 {
        let keys = gw.dm.load(DataType::Keys).await;
        usage = keys[&gw.key]["tokenUsage"].as_f64().unwrap_or(0.0);
        if usage > 0.0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(usage, 18.0);
    let _ = c.close(None).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subprotocol_auth_and_no_key_echo() {
    let (addr, mut rx) = mock_upstream(UpMode::Echo).await;
    let gw = gateway(Some(addr), RealtimeSettings::default()).await;
    let protocols = format!("openai-insecure-api-key.{},realtime", gw.key);
    let mut req = format!("ws://127.0.0.1:{}/v1/realtime?model=gpt-rt", gw.port).into_client_request().unwrap();
    req.headers_mut().insert("sec-websocket-protocol", HeaderValue::from_str(&protocols).unwrap());
    let (mut c, resp) = tokio_tungstenite::connect_async(req).await.unwrap();
    assert_eq!(resp.headers().get("sec-websocket-protocol").unwrap(), "realtime");
    let UpEvent::Handshake { headers, .. } = next_up(&mut rx).await else { panic!() };
    assert!(headers.iter().all(|(_, v)| !v.contains(&gw.key)));
    c.send(Message::Text("x".into())).await.unwrap();
    assert_eq!(next_msg(&mut c).await, Message::Text("echo:x".into()));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn upstream_close_code_reaches_client() {
    let (addr, _rx) = mock_upstream(UpMode::Echo).await;
    let gw = gateway(Some(addr), RealtimeSettings::default()).await;
    let mut c = connect(gw.port, "/v1/realtime?model=gpt-rt", &[("api-key", &gw.key)]).await;
    c.send(Message::Text("close:4001:bye".into())).await.unwrap();
    expect_close(&mut c, 4001, Some("bye")).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn upstream_drop_closes_client_1011() {
    let (addr, _rx) = mock_upstream(UpMode::Echo).await;
    let gw = gateway(Some(addr), RealtimeSettings::default()).await;
    let mut c = connect(gw.port, "/v1/realtime?model=gpt-rt", &[("api-key", &gw.key)]).await;
    c.send(Message::Text("drop".into())).await.unwrap();
    // An abrupt TCP close is either a read error or a plain end of stream.
    loop {
        match next_msg(&mut c).await {
            Message::Close(Some(f)) => {
                assert_eq!(u16::from(f.code), 1011);
                break;
            }
            Message::Text(t) => assert!(t.contains("Upstream connection error."), "{t}"),
            m => panic!("{m:?}"),
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn client_close_code_reaches_upstream() {
    let (addr, mut rx) = mock_upstream(UpMode::Echo).await;
    let gw = gateway(Some(addr), RealtimeSettings::default()).await;
    let mut c = connect(gw.port, "/v1/realtime?model=gpt-rt", &[("authorization", &bearer(&gw.key))]).await;
    c.send(Message::Text("hi".into())).await.unwrap();
    assert_eq!(next_msg(&mut c).await, Message::Text("echo:hi".into()));
    c.close(Some(CloseFrame { code: CloseCode::from(4002), reason: "done".into() })).await.unwrap();
    loop {
        match next_up(&mut rx).await {
            UpEvent::Msg(Message::Close(Some(f))) => {
                assert_eq!(u16::from(f.code), 4002);
                assert_eq!(f.reason, "done");
                break;
            }
            UpEvent::Ended => panic!("upstream ended without close frame"),
            _ => {}
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn oversized_message_closes_1009() {
    let (addr, mut rx) = mock_upstream(UpMode::Echo).await;
    let settings = RealtimeSettings { max_message_size: 1024, ..RealtimeSettings::default() };
    let gw = gateway(Some(addr), settings).await;
    let mut c = connect(gw.port, "/v1/realtime?model=gpt-rt", &[("authorization", &bearer(&gw.key))]).await;
    c.send(Message::Text("ok".into())).await.unwrap();
    assert_eq!(next_msg(&mut c).await, Message::Text("echo:ok".into()));
    let _ = c.send(Message::Text("x".repeat(4096))).await;
    expect_close(&mut c, 1009, None).await;
    // The oversized frame never reached the provider; the upstream is closed with 1009.
    loop {
        match next_up(&mut rx).await {
            UpEvent::Msg(Message::Text(t)) => assert!(t.len() < 1024),
            UpEvent::Msg(Message::Close(f)) => {
                assert_eq!(f.map(|f| u16::from(f.code)), Some(1009));
                break;
            }
            UpEvent::Ended => panic!("upstream ended without close frame"),
            _ => {}
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn upstream_errors() {
    // Refused connection.
    let gw = gateway(None, RealtimeSettings::default()).await;
    let mut c = connect(gw.port, "/v1/realtime?model=gpt-rt", &[("authorization", &bearer(&gw.key))]).await;
    expect_error_then_close(&mut c, "server_error", "Upstream connection error.", 1000).await;

    // Handshake never completes.
    let (addr, _rx) = mock_upstream(UpMode::Hang).await;
    let settings = RealtimeSettings { upstream_connect_timeout: Duration::from_millis(300), ..RealtimeSettings::default() };
    let gw = gateway(Some(addr), settings).await;
    let mut c = connect(gw.port, "/v1/realtime?model=gpt-rt", &[("authorization", &bearer(&gw.key))]).await;
    expect_error_then_close(&mut c, "connection_error", "Upstream connection failed to establish in time.", 1000).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn no_provider() {
    let (addr, _rx) = mock_upstream(UpMode::Echo).await;
    let gw = gateway(Some(addr), RealtimeSettings::default()).await;
    gw.dm.save(DataType::Providers, json!([{ "id": "gemini", "apiKey": "x" }])).await.unwrap();
    let mut c = connect(gw.port, "/v1/realtime?model=gpt-rt", &[("authorization", &bearer(&gw.key))]).await;
    expect_error_then_close(&mut c, "server_error", "No available provider for Realtime API.", 1000).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pre_connect_buffer_overflow() {
    let (addr, mut rx) = mock_upstream(UpMode::Hang).await;
    let settings = RealtimeSettings { max_buffered_messages: 5, upstream_connect_timeout: Duration::from_secs(10), ..RealtimeSettings::default() };
    let gw = gateway(Some(addr), settings).await;
    let mut c = connect(gw.port, "/v1/realtime?model=gpt-rt", &[("authorization", &bearer(&gw.key))]).await;
    // Wait until auth is done and the upstream connect has started.
    assert!(matches!(next_up(&mut rx).await, UpEvent::Accepted));
    for i in 0..6 {
        c.send(Message::Text(format!("m{i}"))).await.unwrap();
    }
    expect_error_then_close(&mut c, "rate_limit_error", "Message buffer limit exceeded before upstream connection.", 1000).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn slow_client_backpressures_upstream() {
    const N: usize = 2000; // 2000 x 64 KiB = 125 MiB
    let (addr, mut rx) = mock_upstream(UpMode::Echo).await;
    let gw = gateway(Some(addr), RealtimeSettings { queue_depth: 4, ..RealtimeSettings::default() }).await;
    let mut c = connect(gw.port, "/v1/realtime?model=gpt-rt", &[("authorization", &bearer(&gw.key))]).await;
    c.send(Message::Text(format!("flood:{N}"))).await.unwrap();
    // The client reads nothing for a while: the upstream must stall (bounded queues +
    // TCP buffers) instead of the gateway buffering everything.
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let mut sent = 0;
    while let Ok(ev) = rx.try_recv() {
        if let UpEvent::Flooded(n) = ev {
            sent = n;
        }
    }
    assert!(sent > 0 && sent < N, "upstream sent {sent} of {N} frames while the client was not reading");
    let mut got = 0;
    while got < N {
        match next_msg(&mut c).await {
            Message::Text(t) => {
                assert!(t.starts_with(&format!("{got}:")));
                got += 1;
            }
            m => panic!("{m:?}"),
        }
    }
    // Session still healthy afterwards.
    c.send(Message::Text("after".into())).await.unwrap();
    assert_eq!(next_msg(&mut c).await, Message::Text("echo:after".into()));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wss_upstream_uses_rustls_without_panicking() {
    // A TCP server that drops the connection mid-TLS: the connect must fail cleanly
    // (this exercises building the rustls client config).
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        while let Ok((s, _)) = listener.accept().await {
            drop(s);
        }
    });
    let config = RealtimeConfig { url: format!("wss://{addr}/v1/realtime?model=m"), api_key: "k".into(), model: "m".into() };
    let r = connect_upstream(&config, &RealtimeSettings::default()).await;
    assert!(matches!(r, Err(SetupError { message: "Upstream connection error.", .. })));
    // An API key that can't be a header value is a setup error, not a panic.
    let config = RealtimeConfig { url: "wss://example.invalid/v1/realtime".into(), api_key: "bad\nkey".into(), model: "m".into() };
    let r = connect_upstream(&config, &RealtimeSettings::default()).await;
    assert!(matches!(r, Err(SetupError { message: "Failed to connect to provider.", .. })));
}
