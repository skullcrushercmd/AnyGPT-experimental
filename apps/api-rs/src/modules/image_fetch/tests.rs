use super::*;
use axum::body::Body;
use axum::http::{HeaderMap, Response, StatusCode};
use axum::routing::get;
use serde_json::json;

const PNG: &[u8] = &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0];

async fn serve() -> (SocketAddr, Arc<parking_lot::Mutex<Vec<Option<String>>>>) {
    let seen_auth: Arc<parking_lot::Mutex<Vec<Option<String>>>> = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let sa = seen_auth.clone();
    let app = axum::Router::new()
        .route("/img", get(|| async { Response::builder().header("content-type", "image/png").body(Body::from(PNG)).unwrap() }))
        .route("/noct", get(|| async { Response::builder().body(Body::from(PNG)).unwrap() }))
        .route(
            "/auth",
            get(move |h: HeaderMap| {
                let sa = sa.clone();
                async move {
                    sa.lock().push(h.get("authorization").and_then(|v| v.to_str().ok()).map(str::to_string));
                    Response::builder().header("content-type", "image/png").body(Body::from(PNG)).unwrap()
                }
            }),
        )
        .route("/redir", get(|| async { Response::builder().status(StatusCode::FOUND).header("location", "/img").body(Body::empty()).unwrap() }))
        .route("/redir-auth", get(|| async { Response::builder().status(StatusCode::FOUND).header("location", "/auth").body(Body::empty()).unwrap() }))
        .route(
            "/redir-localhost",
            get(|h: HeaderMap| async move {
                let host = h.get("host").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
                let port = host.rsplit(':').next().unwrap_or("80").to_string();
                Response::builder().status(StatusCode::FOUND).header("location", format!("http://localhost:{port}/img")).body(Body::empty()).unwrap()
            }),
        )
        .route("/loop", get(|| async { Response::builder().status(StatusCode::FOUND).header("location", "/loop").body(Body::empty()).unwrap() }))
        .route("/nolocation", get(|| async { Response::builder().status(StatusCode::FOUND).body(Body::empty()).unwrap() }))
        .route("/missing", get(|| async { StatusCode::NOT_FOUND }))
        .route("/big", get(|| async { Response::builder().header("content-type", "image/png").body(Body::from(vec![0u8; 50_000])).unwrap() }))
        .route(
            "/big-chunked",
            get(|| async {
                let chunks = futures::stream::iter((0..50).map(|_| Ok::<_, std::io::Error>(bytes::Bytes::from(vec![0u8; 1000]))));
                Response::builder().header("content-type", "image/png").body(Body::from_stream(chunks)).unwrap()
            }),
        )
        .route(
            "/slow",
            get(|| async {
                tokio::time::sleep(Duration::from_secs(3)).await;
                Response::builder().body(Body::from(PNG)).unwrap()
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (addr, seen_auth)
}

fn private_ok() -> ImageFetchConfig {
    ImageFetchConfig { allow_private: true, timeout_ms: 2000, max_redirects: 3, max_bytes: 10_000, ..Default::default() }
}

#[test]
fn ip_classification() {
    for ip in [
        "10.0.0.1", "127.0.0.1", "169.254.169.254", "172.16.0.1", "172.31.255.255", "192.168.1.1", "0.0.0.0", "100.64.0.1", "100.100.100.200", "192.0.0.192",
        "192.0.2.1", "198.18.0.1", "198.51.100.1", "203.0.113.1", "224.0.0.1", "255.255.255.255", "192.88.99.1",
    ] {
        assert!(is_private_ip(ip.parse().unwrap()), "{ip}");
    }
    for ip in ["8.8.8.8", "1.1.1.1", "172.32.0.1", "100.128.0.1", "93.184.216.34"] {
        assert!(!is_private_ip(ip.parse().unwrap()), "{ip}");
    }
    for ip in [
        "::", "::1", "fe80::1", "febf::1", "fc00::1", "fd00:ec2::254", "ff02::1", "2001:db8::1", "::ffff:127.0.0.1", "::ffff:7f00:1", "::ffff:169.254.169.254",
        "::127.0.0.1", "64:ff9b::a9fe:a9fe", "64:ff9b:1::1", "2002:7f00:1::1", "2001:0:4136:e378::1", "100::1", "fec0::1",
    ] {
        assert!(is_private_ip(ip.parse().unwrap()), "{ip}");
    }
    for ip in ["2606:4700:4700::1111", "2001:4860:4860::8888", "::ffff:8.8.8.8", "64:ff9b::808:808", "2002:808:808::1"] {
        assert!(!is_private_ip(ip.parse().unwrap()), "{ip}");
    }
}

#[test]
fn allowlist_and_local_names() {
    let allow = vec![".example.com".to_string(), "img.test".to_string()];
    assert!(host_matches_allowlist("example.com", Some(&allow)));
    assert!(host_matches_allowlist("a.b.example.com", Some(&allow)));
    assert!(!host_matches_allowlist("badexample.com", Some(&allow)));
    assert!(host_matches_allowlist("IMG.test", Some(&allow)));
    assert!(!host_matches_allowlist("sub.img.test", Some(&allow)));
    assert!(host_matches_allowlist("anything", None));
    assert!(host_matches_allowlist("anything", Some(&[])));
    assert!(is_local_hostname("localhost"));
    assert!(is_local_hostname("LOCALHOST."));
    assert!(is_local_hostname("printer.local"));
    assert!(is_local_hostname("a.localhost"));
    assert!(!is_local_hostname("localhost.com"));
}

#[tokio::test]
async fn validation_reasons() {
    let c = ImageFetchConfig::default();
    assert_eq!(validate_image_fetch_url("not a url", &c).await.unwrap_err(), "invalid_url");
    assert_eq!(validate_image_fetch_url("ftp://example.com/x.png", &c).await.unwrap_err(), "protocol_not_allowed");
    assert_eq!(validate_image_fetch_url("http://localhost/x", &c).await.unwrap_err(), "local_hostname");
    assert_eq!(validate_image_fetch_url("http://localhost./x", &c).await.unwrap_err(), "local_hostname");
    assert_eq!(validate_image_fetch_url("http://127.0.0.1/x", &c).await.unwrap_err(), "private_ip");
    assert_eq!(validate_image_fetch_url("http://0x7f000001/x", &c).await.unwrap_err(), "private_ip");
    assert_eq!(validate_image_fetch_url("http://2130706433/x", &c).await.unwrap_err(), "private_ip");
    assert_eq!(validate_image_fetch_url("http://169.254.169.254/latest/meta-data", &c).await.unwrap_err(), "private_ip");
    assert_eq!(validate_image_fetch_url("http://[::ffff:127.0.0.1]/x", &c).await.unwrap_err(), "private_ip");
    assert_eq!(validate_image_fetch_url("http://[fd00:ec2::254]/x", &c).await.unwrap_err(), "private_ip");
    assert_eq!(validate_image_fetch_url("http://nonexistent-host.invalid/x", &c).await.unwrap_err(), "dns_failed");
    let allow = ImageFetchConfig { allowed_hosts: Some(vec!["img.example".into()]), ..Default::default() };
    assert_eq!(validate_image_fetch_url("https://other.example/x", &allow).await.unwrap_err(), "host_not_allowed");
    let private = ImageFetchConfig { allow_private: true, ..Default::default() };
    assert!(validate_image_fetch_url("http://127.0.0.1:1/x", &private).await.is_ok());
}

#[tokio::test]
async fn resolver_refuses_private_names() {
    use reqwest::dns::Resolve;
    let r = PublicOnlyResolver;
    let name: reqwest::dns::Name = "localhost".parse().unwrap();
    assert!(r.resolve(name).await.is_err());
    // A name that resolves to loopback via the system resolver (if /etc/hosts maps it).
    if tokio::net::lookup_host(("ip6-localhost", 0)).await.is_ok() {
        let name: reqwest::dns::Name = "ip6-localhost".parse().unwrap();
        assert!(r.resolve(name).await.is_err());
    }
    // The guarded client never connects to a loopback address behind a name.
    let (addr, _) = serve().await;
    let err = GUARDED_CLIENT.get(format!("http://localhost:{}/img", addr.port())).send().await;
    assert!(err.is_err());
}

#[tokio::test]
async fn fetch_success_and_mime_detection() {
    let (addr, _) = serve().await;
    let c = private_ok();
    let r = fetch_image_as_data_url(&format!("http://{addr}/img"), None, None, &c).await.unwrap();
    assert_eq!(r.content_type, "image/png");
    assert_eq!(r.bytes, PNG.len());
    assert!(r.data_url.starts_with("data:image/png;base64,iVBORw0KGgo"));
    let r = fetch_image_as_data_url(&format!("http://{addr}/noct"), None, None, &c).await.unwrap();
    assert_eq!(r.content_type, "image/png");
    // private addresses refused when not allowed
    let strict = ImageFetchConfig { allow_private: false, ..c.clone() };
    assert!(fetch_image_as_data_url(&format!("http://{addr}/img"), None, None, &strict).await.is_none());
}

#[tokio::test]
async fn redirects_are_revalidated() {
    let (addr, _) = serve().await;
    let c = private_ok();
    assert!(fetch_image_as_data_url(&format!("http://{addr}/redir"), None, None, &c).await.is_some());
    // redirect target leaves the allowlist -> blocked on the hop
    let allow_only_ip = ImageFetchConfig { allowed_hosts: Some(vec!["127.0.0.1".into()]), ..c.clone() };
    assert!(fetch_image_as_data_url(&format!("http://{addr}/redir"), None, None, &allow_only_ip).await.is_some());
    // first hop allowed, redirect to a host outside the allowlist is refused
    assert!(fetch_image_as_data_url(&format!("http://{addr}/redir-localhost"), None, None, &c).await.is_some());
    assert!(fetch_image_as_data_url(&format!("http://{addr}/redir-localhost"), None, None, &allow_only_ip).await.is_none());
    assert!(fetch_image_as_data_url(&format!("http://{addr}/loop"), None, None, &c).await.is_none());
    assert!(fetch_image_as_data_url(&format!("http://{addr}/nolocation"), None, None, &c).await.is_none());
    let no_redirects = ImageFetchConfig { max_redirects: 0, ..c.clone() };
    assert!(fetch_image_as_data_url(&format!("http://{addr}/redir"), None, None, &no_redirects).await.is_none());
    assert!(fetch_image_as_data_url(&format!("http://{addr}/missing"), None, None, &c).await.is_none());
}

#[tokio::test]
async fn size_and_time_limits() {
    let (addr, _) = serve().await;
    let c = private_ok();
    assert!(fetch_image_as_data_url(&format!("http://{addr}/big"), None, None, &c).await.is_none());
    assert!(fetch_image_as_data_url(&format!("http://{addr}/big-chunked"), None, None, &c).await.is_none());
    let unlimited = ImageFetchConfig { max_bytes: 0, ..c.clone() };
    assert_eq!(fetch_image_as_data_url(&format!("http://{addr}/big-chunked"), None, None, &unlimited).await.unwrap().bytes, 50_000);
    let quick = ImageFetchConfig { timeout_ms: 200, ..c.clone() };
    let start = std::time::Instant::now();
    assert!(fetch_image_as_data_url(&format!("http://{addr}/slow"), None, None, &quick).await.is_none());
    assert!(start.elapsed() < Duration::from_secs(2));
}

#[tokio::test]
async fn auth_forwarding_same_origin_only() {
    let (addr, seen) = serve().await;
    let c = ImageFetchConfig { forward_auth: true, ..private_ok() };
    fetch_image_as_data_url(&format!("http://{addr}/auth"), Some("Bearer k"), None, &c).await.unwrap();
    fetch_image_as_data_url(&format!("http://{addr}/redir-auth"), Some("Bearer k"), None, &c).await.unwrap();
    let no_fwd = private_ok();
    fetch_image_as_data_url(&format!("http://{addr}/auth"), Some("Bearer k"), None, &no_fwd).await.unwrap();
    assert_eq!(*seen.lock(), vec![Some("Bearer k".to_string()), Some("Bearer k".to_string()), None]);
    let a = Url::parse("https://h.example/x").unwrap();
    assert!(!same_origin(&a, &Url::parse("http://h.example/x").unwrap()));
    assert!(!same_origin(&a, &Url::parse("https://h.example:8443/x").unwrap()));
    assert!(same_origin(&a, &Url::parse("https://H.example:443/y").unwrap()));
}

#[tokio::test]
async fn inline_messages() {
    let (addr, _) = serve().await;
    let c = private_ok();
    let mut messages = vec![
        json!({"role": "user", "content": [
            {"type": "text", "text": "hi"},
            {"type": "image_url", "image_url": {"url": format!("http://{addr}/img"), "detail": "low"}},
            {"type": "image_url", "image_url": {"url": format!("http://{addr}/missing")}},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        ]}),
        json!({"role": "user", "content": "plain"}),
    ];
    inline_image_urls(&mut messages, None, None, &c).await;
    let parts = messages[0]["content"].as_array().unwrap();
    assert!(parts[1]["image_url"]["url"].as_str().unwrap().starts_with("data:image/png;base64,"));
    assert_eq!(parts[1]["image_url"]["detail"], "low");
    assert_eq!(parts[2]["image_url"]["url"], format!("http://{addr}/missing"));
    assert_eq!(parts[3]["image_url"]["url"], "data:image/png;base64,AAAA");
    assert_eq!(messages[1]["content"], "plain");
}

#[test]
fn log_summary() {
    assert_eq!(summarize_url_for_log("https://u:p@h.example:8080/a/b?token=1#f"), "https://h.example:8080/a/b");
    assert_eq!(summarize_url_for_log("nope"), "nope");
}
