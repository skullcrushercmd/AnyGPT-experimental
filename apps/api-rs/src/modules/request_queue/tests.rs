use super::*;
use std::sync::atomic::{AtomicBool, AtomicUsize};

fn queue(concurrency: f64, max_pending: f64, max_wait_ms: f64) -> RequestQueue {
    RequestQueue::new(
        concurrency,
        RequestQueueOptions { max_pending: Some(max_pending), max_wait_ms: Some(max_wait_ms), label: Some("test-q".into()), memory_pressure_guard: false },
    )
}

#[test]
fn to_fixed_matches_js() {
    // Expected strings produced by bun for [v.toFixed(0), toFixed(1), toFixed(2), toFixed(3)].
    let vals = [0.0625, 1.005, -0.0001, 2.5, 0.5, 1234.5678, 0.1 + 0.2, 1.0 / 3.0, 2.0 / 3.0, 0.9995, 99.995, 1e-7];
    let expected = [
        ["0", "0.1", "0.06", "0.063"],
        ["1", "1.0", "1.00", "1.005"],
        ["-0", "-0.0", "-0.00", "-0.000"],
        ["3", "2.5", "2.50", "2.500"],
        ["1", "0.5", "0.50", "0.500"],
        ["1235", "1234.6", "1234.57", "1234.568"],
        ["0", "0.3", "0.30", "0.300"],
        ["0", "0.3", "0.33", "0.333"],
        ["1", "0.7", "0.67", "0.667"],
        ["1", "1.0", "1.00", "1.000"],
        ["100", "100.0", "100.00", "99.995"],
        ["0", "0.0", "0.00", "0.000"],
    ];
    for (v, exp) in vals.iter().zip(expected.iter()) {
        for d in 0..4 {
            assert_eq!(js_to_fixed(*v, d), exp[d], "{v}.toFixed({d})");
        }
    }
}

#[test]
fn content_length_parsing() {
    assert_eq!(parse_content_length_header(None), None);
    assert_eq!(parse_content_length_header(Some("")), None);
    assert_eq!(parse_content_length_header(Some("12.7")), Some(12));
    assert_eq!(parse_content_length_header(Some("-1")), None);
    assert_eq!(parse_content_length_header(Some("abc")), None);
    assert_eq!(parse_content_length_header(Some(" 42 ")), Some(42));
    assert_eq!(parse_content_length_header_value(Some(&json!(["5"]))), Some(5));
}

#[test]
fn snapshot_view_matches_ts() {
    let s = |in_flight, pending| RequestQueueSnapshot {
        label: "request-queue".into(),
        concurrency: 4,
        max_pending: 10,
        max_wait_ms: 15000,
        in_flight,
        pending,
        overload_count: 0,
        last_overloaded_at: None,
    };
    assert_eq!(
        build_request_queue_snapshot(&s(0, 0), None).to_string(),
        r#"{"label":"request-queue","concurrency":4,"maxPending":10,"maxWaitMs":15000,"inFlight":0,"pending":0,"overloadCount":0,"utilization":0,"pendingUtilization":0,"pressureScore":0,"pressureTier":"idle","availableConcurrency":4,"availablePending":10,"waitMs":15000,"waitSeconds":15,"idle":true,"queueState":"idle","healthSummary":"idle|tier=idle|bottleneck=memory-pressure|origin=memory_pressure|u=0.00|p=0.00|w=15000ms|in=0/4|q=0/10","saturated":false,"nearSaturation":false,"backlogged":false,"overloaded":false}"#
    );
    let mut extra = Map::new();
    extra.insert("x".into(), json!(1));
    assert_eq!(
        build_request_queue_snapshot(&s(3, 0), Some(&extra)).to_string(),
        r#"{"label":"request-queue","concurrency":4,"maxPending":10,"maxWaitMs":15000,"inFlight":3,"pending":0,"overloadCount":0,"utilization":0.75,"pendingUtilization":0,"pressureScore":0.75,"pressureTier":"elevated","availableConcurrency":1,"availablePending":10,"waitMs":15000,"waitSeconds":15,"idle":false,"queueState":"active","healthSummary":"active|tier=elevated|bottleneck=queue-capacity|origin=queue_capacity|u=0.75|p=0.00|w=15000ms|in=3/4|q=0/10","saturated":false,"nearSaturation":false,"backlogged":false,"overloaded":false,"x":1}"#
    );
    assert_eq!(
        build_request_queue_snapshot(&s(4, 2), None).to_string(),
        r#"{"label":"request-queue","concurrency":4,"maxPending":10,"maxWaitMs":15000,"inFlight":4,"pending":2,"overloadCount":0,"utilization":1,"pendingUtilization":0.2,"pressureScore":1,"pressureTier":"critical","availableConcurrency":0,"availablePending":8,"waitMs":15000,"waitSeconds":15,"idle":false,"queueState":"overloaded","healthSummary":"overloaded|tier=critical|bottleneck=queue-capacity|origin=queue_capacity|u=1.00|p=0.20|w=15000ms|in=4/4|q=2/10","saturated":true,"nearSaturation":true,"backlogged":true,"overloaded":true}"#
    );
    assert_eq!(
        build_request_queue_snapshot(&s(2, 0), None).to_string(),
        r#"{"label":"request-queue","concurrency":4,"maxPending":10,"maxWaitMs":15000,"inFlight":2,"pending":0,"overloadCount":0,"utilization":0.5,"pendingUtilization":0,"pressureScore":0.5,"pressureTier":"normal","availableConcurrency":2,"availablePending":10,"waitMs":15000,"waitSeconds":15,"idle":false,"queueState":"active","healthSummary":"active|tier=normal|bottleneck=queue-capacity|origin=queue_capacity|u=0.50|p=0.00|w=15000ms|in=2/4|q=0/10","saturated":false,"nearSaturation":false,"backlogged":false,"overloaded":false}"#
    );
}

#[test]
fn constructor_defaults() {
    let q = RequestQueue::new(0.0, RequestQueueOptions::default());
    let s = q.snapshot();
    assert_eq!((s.label.as_str(), s.concurrency, s.max_pending, s.max_wait_ms), ("request-queue", 1, 16, 0));
    let q = RequestQueue::new(3.7, RequestQueueOptions { max_pending: Some(f64::NAN), max_wait_ms: Some(-5.0), label: Some("  ".into()), ..Default::default() });
    let s = q.snapshot();
    assert_eq!((s.label.as_str(), s.concurrency, s.max_pending, s.max_wait_ms), ("request-queue", 3, 24, 0));
}

#[tokio::test]
async fn concurrency_and_fifo() {
    let q = queue(2.0, 10.0, 0.0);
    let p1 = q.acquire().await.unwrap();
    let _p2 = q.acquire().await.unwrap();
    assert_eq!(q.in_flight(), 2);
    let order = Arc::new(Mutex::new(Vec::new()));
    let mut handles = Vec::new();
    for i in 0..3 {
        let qc = q.clone();
        let order = order.clone();
        handles.push(tokio::spawn(async move {
            let p = qc.acquire().await.unwrap();
            order.lock().push(i);
            tokio::task::yield_now().await;
            drop(p);
        }));
        // make sure each waiter is enqueued before the next one
        while q.pending() < i + 1 {
            tokio::task::yield_now().await;
        }
    }
    assert_eq!(q.pending(), 3);
    assert!(is_queue_saturated(&q, None, None));
    drop(p1);
    for h in handles {
        h.await.unwrap();
    }
    assert_eq!(*order.lock(), vec![0, 1, 2]);
    assert_eq!(q.in_flight(), 1);
    assert_eq!(q.pending(), 0);
}

#[tokio::test]
async fn overload_error() {
    let q = queue(1.0, 1.0, 0.0);
    let _p = q.acquire().await.unwrap();
    let q2 = q.clone();
    let waiting = tokio::spawn(async move { q2.acquire().await.map(|_| ()) });
    while q.pending() < 1 {
        tokio::task::yield_now().await;
    }
    let err = q.acquire().await.unwrap_err();
    let e = err.downcast_ref::<QueueOverloadedError>().unwrap();
    assert_eq!(
        e.message,
        "Service temporarily unavailable: request queue test-q is busy (concurrency=1, in_flight=1, pending=1, max_pending=1, overload_count=1). Retry in a few seconds."
    );
    assert_eq!(e.code(), "QUEUE_OVERLOADED");
    assert_eq!(e.status_code(), 503);
    assert_eq!(backpressure_error_code(&err), Some("QUEUE_OVERLOADED"));
    let s = q.snapshot();
    assert_eq!(s.overload_count, 1);
    assert!(s.last_overloaded_at.is_some());
    waiting.abort();
}

#[tokio::test]
async fn zero_max_pending_rejects_any_wait() {
    let q = queue(1.0, 0.0, 0.0);
    let _p = q.acquire().await.unwrap();
    assert!(q.acquire().await.unwrap_err().downcast_ref::<QueueOverloadedError>().is_some());
}

#[tokio::test]
async fn wait_timeout() {
    let q = queue(1.0, 5.0, 100.0);
    let p = q.acquire().await.unwrap();
    let start = tokio::time::Instant::now();
    let err = q.acquire().await.unwrap_err();
    assert!(start.elapsed() >= Duration::from_millis(100));
    assert!(start.elapsed() < Duration::from_millis(2000));
    let e = err.downcast_ref::<QueueWaitTimeoutError>().unwrap();
    assert_eq!(
        e.message,
        "Service temporarily unavailable: request queue test-q waited too long (wait_ms=100, concurrency=1, in_flight=1, pending=0, max_pending=5, overload_count=0). Retry in a few seconds."
    );
    assert_eq!(backpressure_error_code(&err), Some("QUEUE_WAIT_TIMEOUT"));
    assert_eq!(q.pending(), 0);
    drop(p);
    assert_eq!(q.in_flight(), 0);
    // a waiter released before the deadline is admitted
    let p = q.acquire().await.unwrap();
    let q2 = q.clone();
    let h = tokio::spawn(async move { q2.acquire().await.map(|_| ()) });
    tokio::time::sleep(Duration::from_millis(50)).await;
    drop(p);
    assert!(h.await.unwrap().is_ok());
}

#[tokio::test]
async fn cancelled_waiter_is_removed() {
    let q = queue(1.0, 5.0, 0.0);
    let p = q.acquire().await.unwrap();
    let q2 = q.clone();
    let h = tokio::spawn(async move { q2.acquire().await.map(|_| ()) });
    while q.pending() < 1 {
        tokio::task::yield_now().await;
    }
    h.abort();
    let _ = h.await;
    assert_eq!(q.pending(), 0);
    drop(p);
    assert_eq!(q.in_flight(), 0);
    // the slot is usable again
    let _p = q.acquire().await.unwrap();
    assert_eq!(q.in_flight(), 1);
}

#[tokio::test]
async fn memory_rejection_on_dispatch_does_not_stall_queue() {
    let reject = Arc::new(AtomicBool::new(false));
    let rejected = Arc::new(AtomicUsize::new(0));
    let r = reject.clone();
    let rc = rejected.clone();
    let check: MemoryCheck = Arc::new(move |label: &str| {
        if r.load(Ordering::SeqCst) && rc.fetch_add(1, Ordering::SeqCst) == 0 {
            return Err(MemoryPressureError::new(label, vec!["available_system_mb=1<=768".into()], MemoryPressureSnapshot::default(), None));
        }
        Ok(())
    });
    let q = RequestQueue::with_memory_check(
        1.0,
        RequestQueueOptions { max_pending: Some(10.0), max_wait_ms: None, label: Some("mem".into()), memory_pressure_guard: true },
        Some(check),
    );
    let p = q.acquire().await.unwrap();
    let mut hs = Vec::new();
    for _ in 0..2 {
        let q2 = q.clone();
        hs.push(tokio::spawn(async move { q2.acquire().await.map(drop) }));
    }
    while q.pending() < 2 {
        tokio::task::yield_now().await;
    }
    reject.store(true, Ordering::SeqCst);
    drop(p);
    let r1 = hs.remove(0).await.unwrap();
    let r2 = hs.remove(0).await.unwrap();
    let err = r1.unwrap_err();
    assert!(is_memory_pressure_error(&err));
    assert_eq!(err.to_string(), "Service temporarily unavailable: mem rejected under memory pressure (available_system_mb=1<=768).");
    assert!(r2.is_ok(), "second waiter must be admitted, not stalled");
    assert_eq!(q.in_flight(), 0);
}

#[tokio::test]
async fn run_releases_on_error() {
    let q = queue(1.0, 1.0, 0.0);
    let r: anyhow::Result<()> = q.run(|| async { anyhow::bail!("boom") }).await;
    assert_eq!(r.unwrap_err().to_string(), "boom");
    assert_eq!(q.in_flight(), 0);
    let v = q.run(|| async { Ok(7) }).await.unwrap();
    assert_eq!(v, 7);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn throughput_respects_concurrency() {
    let q = queue(8.0, 100_000.0, 0.0);
    let active = Arc::new(AtomicUsize::new(0));
    let max_seen = Arc::new(AtomicUsize::new(0));
    let done = Arc::new(AtomicUsize::new(0));
    let start = std::time::Instant::now();
    let mut hs = Vec::new();
    for _ in 0..20_000 {
        let q = q.clone();
        let active = active.clone();
        let max_seen = max_seen.clone();
        let done = done.clone();
        hs.push(tokio::spawn(async move {
            let _p = q.acquire().await.unwrap();
            let a = active.fetch_add(1, Ordering::SeqCst) + 1;
            max_seen.fetch_max(a, Ordering::SeqCst);
            tokio::task::yield_now().await;
            active.fetch_sub(1, Ordering::SeqCst);
            done.fetch_add(1, Ordering::SeqCst);
        }));
    }
    for h in hs {
        h.await.unwrap();
    }
    let elapsed = start.elapsed();
    assert_eq!(done.load(Ordering::SeqCst), 20_000);
    assert!(max_seen.load(Ordering::SeqCst) <= 8);
    assert_eq!(q.in_flight(), 0);
    assert_eq!(q.pending(), 0);
    eprintln!("request_queue throughput: 20000 acquire/release in {elapsed:?} ({:.0}/s)", 20_000.0 / elapsed.as_secs_f64());
}

fn thresholds() -> MemoryPressureThresholds {
    // Defaults for a 16 GiB machine.
    MemoryPressureThresholds {
        min_available_system_mb: 1310.0,
        max_swap_used_mb: 8192.0,
        max_rss_mb: 4096.0,
        min_active_runtime_mb_for_rss_gate: 1024.0,
        min_active_runtime_mb_for_swap_gate: 2048.0,
        min_rss_mb_for_swap_gate: 3686.0,
        max_external_mb: 1024.0,
        max_array_buffers_mb: 768.0,
        small_body_bypass_bytes: 256.0 * 1024.0,
    }
}

const MB: u64 = 1024 * 1024;

#[test]
fn threshold_defaults_from_ram() {
    let t = MemoryPressureThresholds::from_env(16384.0);
    if std::env::var("REQUEST_MEMORY_MIN_AVAILABLE_SYSTEM_MB").is_err() {
        assert_eq!(t, thresholds());
    }
}

#[test]
fn memory_reasons() {
    let t = thresholds();
    let healthy = MemoryPressureSnapshot { rss_bytes: 200 * MB, heap_used_bytes: 150 * MB, system_available_bytes: 8000 * MB, swap_used_bytes: Some(0), ..Default::default() };
    assert!(build_memory_pressure_reasons_with(&healthy, &t).is_empty());
    // On a Mac neither the total nor the free memory is known.
    let unknown = MemoryPressureSnapshot::default();
    assert!(build_memory_pressure_reasons_with(&unknown, &t).is_empty());
    let none_left = MemoryPressureSnapshot { system_total_bytes: 16384 * MB, ..unknown };
    assert_eq!(build_memory_pressure_reasons_with(&none_left, &t), vec!["available_system_mb=0<=1310".to_string()]);
    let low = MemoryPressureSnapshot { system_available_bytes: 1000 * MB, ..healthy };
    assert_eq!(build_memory_pressure_reasons_with(&low, &t), vec!["available_system_mb=1000<=1310".to_string()]);
    let swap = MemoryPressureSnapshot { system_available_bytes: 2000 * MB, swap_used_bytes: Some(9000 * MB), ..healthy };
    assert_eq!(build_memory_pressure_reasons_with(&swap, &t), vec!["swap_used_mb=9000>=8192".to_string()]);
    // swap high but plenty of RAM and small process -> not actionable
    let swap_ok = MemoryPressureSnapshot { system_available_bytes: 8000 * MB, swap_used_bytes: Some(9000 * MB), ..healthy };
    assert!(build_memory_pressure_reasons_with(&swap_ok, &t).is_empty());
    let rss = MemoryPressureSnapshot { rss_bytes: 5000 * MB, heap_used_bytes: 3000 * MB, system_available_bytes: 2000 * MB, ..healthy };
    assert_eq!(build_memory_pressure_reasons_with(&rss, &t), vec!["rss_mb=5000>=4096 active_runtime_mb=3000>=1024".to_string()]);
    let ext = MemoryPressureSnapshot { rss_bytes: 5000 * MB, heap_used_bytes: 100 * MB, external_bytes: 1100 * MB, array_buffers_bytes: 800 * MB, system_available_bytes: 8000 * MB, ..healthy };
    assert_eq!(build_memory_pressure_reasons_with(&ext, &t), vec!["external_mb=1100>=1024".to_string(), "array_buffers_mb=800>=768".to_string()]);
}

#[test]
fn memory_gate_and_small_body_bypass() {
    let t = thresholds();
    let rss = MemoryPressureSnapshot { rss_bytes: 5000 * MB, heap_used_bytes: 3000 * MB, system_available_bytes: 2000 * MB, swap_used_bytes: Some(0), ..Default::default() };
    // small known body on an intake lane bypasses rss-only pressure
    assert!(check_memory_pressure_with("chat-intake", Some(1000), &rss, &t).is_ok());
    assert!(check_memory_pressure_with("request-body-read", Some(1000), &rss, &t).is_ok());
    let e = check_memory_pressure_with("request-queue", Some(1000), &rss, &t).unwrap_err();
    assert_eq!(
        e.message,
        "Service temporarily unavailable: request-queue rejected under memory pressure (rss_mb=5000>=4096 active_runtime_mb=3000>=1024). content_length_mb=0.0"
    );
    assert!(check_memory_pressure_with("chat-intake", Some(300 * 1024), &rss, &t).is_err());
    assert!(check_memory_pressure_with("chat-intake", None, &rss, &t).is_err());
    let severe = MemoryPressureSnapshot { system_available_bytes: 1000 * MB, ..rss };
    assert!(check_memory_pressure_with("chat-intake", Some(1000), &severe, &t).is_err());
    let e = check_memory_pressure_with("x", Some(3 * MB), &severe, &t).unwrap_err();
    assert!(e.message.ends_with(" content_length_mb=3.0"));
}

#[test]
fn meminfo_parser() {
    let raw = "MemTotal:       16384000 kB\nMemFree:  100 kB\nMemAvailable:    2048 kB\nSwapTotal: 10 kB\nSwapFree: 4 kB\nHugePages_Total:       0\nActive(anon): 5 kB\n";
    let p = parse_proc_meminfo(raw);
    assert_eq!(p.mem_available_bytes, Some(2048 * 1024));
    assert_eq!(p.swap_total_bytes, Some(10 * 1024));
    assert_eq!(p.swap_free_bytes, Some(4 * 1024));
    let snap = get_memory_pressure_snapshot();
    if cfg!(target_os = "linux") {
        assert!(snap.rss_bytes > 0);
        assert!(snap.system_total_bytes > 0);
    }
}

#[test]
fn concurrency_defaults() {
    let gb = 1024.0 * 1024.0 * 1024.0;
    // baseline tier rps 30 -> ceil(15) with a quiet process
    assert_eq!(compute_request_queue_concurrency(30.0, 0.05 * gb, 0.0, 0.04 * gb, 16.0 * gb, None), 15);
    assert_eq!(compute_request_queue_concurrency(1000.0, 0.05 * gb, 0.0, 0.04 * gb, 16.0 * gb, None), 24);
    // configured value capped by the memory-aware cap
    assert_eq!(compute_request_queue_concurrency(30.0, 0.05 * gb, 0.0, 0.04 * gb, 16.0 * gb, Some(100.0)), 24);
    assert_eq!(compute_request_queue_concurrency(30.0, 0.7 * gb, 0.0, 0.69 * gb, 16.0 * gb, Some(100.0)), 6);
    assert_eq!(compute_request_queue_concurrency(30.0, 2.0 * gb, 0.0, 1.99 * gb, 16.0 * gb, Some(100.0)), 1);
    // invalid configured -> max(min, min(cap, scaled))
    assert_eq!(compute_request_queue_concurrency(30.0, 0.05 * gb, 0.0, 0.04 * gb, 16.0 * gb, Some(f64::NAN)), 15);
    assert_eq!(compute_request_queue_concurrency(30.0, 0.05 * gb, 0.0, 0.04 * gb, 16.0 * gb, Some(-1.0)), 15);
}
