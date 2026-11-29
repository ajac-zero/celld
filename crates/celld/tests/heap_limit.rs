//! A synchronous allocation loop must stop at the V8 heap limit.
//!
//! The near-heap-limit callback raises the limit so V8 does not abort the
//! process, and JS-side ops observe the latched condemnation. A loop that
//! never yields reaches neither, so these tests run one in a Durable Object
//! cell and in a Worker Loader tenant, against a real `celld dev` node.
//!
//! The node is a child process that the test watches. If its resident memory
//! passes `HOST_GUARD_KIB`, or a request outlives `REQUEST_DEADLINE`, the test
//! kills the tree and fails, so a regression cannot exhaust the host.
#![cfg(target_os = "linux")]
// The harness drives a real child process against wall-clock deadlines.
#![allow(clippy::disallowed_methods)]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const HEAP_LIMIT_MB: u32 = 64;
/// V8 may grow to twice the limit before the callback unwinds the loop, plus
/// the node's own baseline; 1 GiB is far past that and still safe to reach.
const HOST_GUARD_KIB: u64 = 1024 * 1024;
const REQUEST_DEADLINE: Duration = Duration::from_secs(30);

const WRANGLER: &str = r#"{
  "name": "heap-limit",
  "main": "index.js",
  "compatibility_date": "2026-01-01",
  "worker_loaders": [{ "binding": "LOADER" }],
  "durable_objects": { "bindings": [{ "name": "CELL", "class_name": "Cell" }] },
  "migrations": [{ "tag": "v1", "new_sqlite_classes": ["Cell"] }]
}"#;

/// `alloc` retains about `?mb=N` MB in one synchronous loop; without `mb` the
/// loop never ends. Each chunk is about 2 MiB, ordinary JS objects by default
/// and a filled `Uint8Array` with `?typed=1`, whose bytes live outside the V8
/// heap. With `?discard=1` the chunks are dropped, so only garbage builds up.
const ALLOC: &str = r#"
function alloc(url) {
  const mb = url.searchParams.get("mb");
  const typed = url.searchParams.get("typed") !== null;
  const discard = url.searchParams.get("discard") !== null;
  const keep = [];
  for (let i = 0; mb === null || i < Number(mb) / 2; i++) {
    const chunk = typed
      ? new Uint8Array(1 << 21).fill(i)
      : Array.from({ length: 1 << 16 }, (_, j) => ({ j }));
    if (!discard) keep.push(chunk);
  }
  return new Response("allocated " + keep.length);
}
"#;

const ROUTER: &str = r#"
const TENANT = `${ALLOC_SOURCE} export default { fetch: (request) => alloc(new URL(request.url)) };`;
export class Cell {
  fetch(request) { return alloc(new URL(request.url)); }
}
export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/ping") return new Response("pong");
    if (url.pathname === "/echo") {
      return new Response("len " + (await request.arrayBuffer()).byteLength);
    }
    if (url.pathname.startsWith("/cell")) {
      return env.CELL.get(env.CELL.idFromName("a")).fetch(request);
    }
    return env.LOADER.get("tenant" + (url.searchParams.get("t") ?? ""), () => ({
      compatibilityDate: "2025-01-01",
      mainModule: "tenant.js",
      modules: { "tenant.js": TENANT },
    })).getEntrypoint().fetch(request);
  },
};
"#;

fn worker_source() -> String {
    format!(
        "const ALLOC_SOURCE = {};\n{ALLOC}\n{ROUTER}",
        serde_json::to_string(ALLOC).unwrap()
    )
}

/// Resident memory of `pid` and its descendants: `celld dev` supervises a node
/// child that holds the isolates.
fn tree_rss_kib(pid: u32) -> u64 {
    let mut processes = Vec::new();
    for entry in std::fs::read_dir("/proc").unwrap().flatten() {
        let Ok(stat) = std::fs::read_to_string(entry.path().join("stat")) else {
            continue;
        };
        // Fields after the parenthesized command: state, ppid, ..., rss.
        let Some((_, rest)) = stat.rsplit_once(')') else {
            continue;
        };
        let fields: Vec<&str> = rest.split_whitespace().collect();
        let (Ok(id), Ok(ppid), Some(Ok(rss_pages))) = (
            entry.file_name().to_string_lossy().parse::<u32>(),
            fields[1].parse::<u32>(),
            fields.get(21).map(|rss| rss.parse::<u64>()),
        ) else {
            continue;
        };
        processes.push((id, ppid, rss_pages * 4));
    }
    let mut pending = vec![pid];
    let mut total = 0;
    while let Some(next) = pending.pop() {
        for &(id, ppid, kib) in &processes {
            if id == next {
                total += kib;
            }
            if ppid == next {
                pending.push(id);
            }
        }
    }
    total
}

struct Node {
    child: Child,
    port: u16,
    peak_kib: u64,
}

impl Node {
    fn start(project: &Path) -> Node {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let child = Command::new(env!("CARGO_BIN_EXE_celld"))
            .args(["dev", "--no-watch", "--port", &port.to_string()])
            .arg(project)
            .env("CELLD_V8_HEAP_LIMIT_MB", HEAP_LIMIT_MB.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn celld dev");
        let mut node = Node {
            child,
            port,
            peak_kib: 0,
        };
        let deadline = Instant::now() + Duration::from_secs(90);
        while node.get("/ping", Duration::from_secs(2)).0 != Some(200) {
            assert!(Instant::now() < deadline, "celld dev did not become ready");
            std::thread::sleep(Duration::from_millis(200));
        }
        node
    }

    /// One request. The status is `None` when the connection fails. Resident
    /// memory is sampled while the request runs, and the test fails at the
    /// host guard or the deadline instead of letting the node grow.
    fn get(&mut self, path: &str, deadline: Duration) -> (Option<u16>, String) {
        let Ok(mut stream) = TcpStream::connect(("127.0.0.1", self.port)) else {
            return (None, String::new());
        };
        stream
            .write_all(format!("GET {path} HTTP/1.0\r\nhost: localhost\r\n\r\n").as_bytes())
            .unwrap();
        stream
            .set_read_timeout(Some(Duration::from_millis(100)))
            .unwrap();
        let end = Instant::now() + deadline;
        let mut response = Vec::new();
        let mut buffer = [0; 4096];
        loop {
            match stream.read(&mut buffer) {
                Ok(0) => break,
                Ok(n) => response.extend_from_slice(&buffer[..n]),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                Err(_) => break,
            }
            self.peak_kib = self.peak_kib.max(tree_rss_kib(self.child.id()));
            assert!(
                self.peak_kib < HOST_GUARD_KIB,
                "{path}: node reached {} MiB resident; the heap limit did not stop it",
                self.peak_kib / 1024
            );
            assert!(
                Instant::now() < end,
                "{path}: no answer within {deadline:?}"
            );
        }
        let text = String::from_utf8_lossy(&response).into_owned();
        let status = text
            .split_whitespace()
            .nth(1)
            .and_then(|status| status.parse().ok());
        (status, text)
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        let _ = Command::new("pkill")
            .args(["-KILL", "-P", &self.child.id().to_string()])
            .status();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// One request without sampling, for threads that run beside the sampler.
fn request(port: u16, path: &str, deadline: Duration) -> (Option<u16>, String) {
    request_with_body(port, path, &[], deadline)
}

fn request_with_body(
    port: u16,
    path: &str,
    body: &[u8],
    deadline: Duration,
) -> (Option<u16>, String) {
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) else {
        return (None, String::new());
    };
    stream
        .write_all(
            format!(
                "POST {path} HTTP/1.0\r\nhost: localhost\r\ncontent-length: {}\r\n\r\n",
                body.len()
            )
            .as_bytes(),
        )
        .unwrap();
    stream.write_all(body).unwrap();
    stream.set_read_timeout(Some(deadline)).unwrap();
    let mut response = Vec::new();
    let _ = stream.read_to_end(&mut response);
    let text = String::from_utf8_lossy(&response).into_owned();
    let status = text
        .split_whitespace()
        .nth(1)
        .and_then(|status| status.parse().ok());
    (status, text)
}

impl Node {
    /// Run `paths` at once, each on its own thread, while this thread watches
    /// resident memory against the host guard. Answers come back in order.
    fn together(&mut self, paths: &[String]) -> Vec<(Option<u16>, String)> {
        let port = self.port;
        let pid = self.child.id();
        std::thread::scope(|scope| {
            let handles: Vec<_> = paths
                .iter()
                .map(|path| scope.spawn(move || request(port, path, REQUEST_DEADLINE)))
                .collect();
            let end = Instant::now() + REQUEST_DEADLINE;
            while !handles.iter().all(|handle| handle.is_finished()) {
                self.peak_kib = self.peak_kib.max(tree_rss_kib(pid));
                assert!(
                    self.peak_kib < HOST_GUARD_KIB,
                    "node reached {} MiB resident running {paths:?}",
                    self.peak_kib / 1024
                );
                assert!(
                    Instant::now() < end,
                    "no answers within {REQUEST_DEADLINE:?}"
                );
                std::thread::sleep(Duration::from_millis(50));
            }
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        })
    }
}

fn project() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("wrangler.jsonc"), WRANGLER).unwrap();
    std::fs::write(dir.path().join("index.js"), worker_source()).unwrap();
    dir
}

/// The loop must fail, not succeed, and the node must keep serving.
fn assert_stopped_at_limit(path: &str) {
    let dir = project();
    let mut node = Node::start(dir.path());
    let (status, text) = node.get(path, REQUEST_DEADLINE);
    assert!(
        status.is_some_and(|status| status >= 500) && !text.contains("allocated"),
        "{path} finished the allocation instead of failing:\n{text}"
    );
    assert!(
        text.contains("Worker exceeded memory limit"),
        "{path} failed with another error:\n{text}"
    );
    // V8 stops at about twice the limit, then the isolate unwinds.
    assert!(
        node.peak_kib < 600 * 1024,
        "{path}: peak {} MiB resident for a {HEAP_LIMIT_MB} MB limit",
        node.peak_kib / 1024
    );
    assert_eq!(node.get("/ping", Duration::from_secs(10)).0, Some(200));
}

#[test]
fn bounded_loop_over_the_limit_fails_in_a_cell() {
    assert_stopped_at_limit("/cell?mb=600");
}

#[test]
fn bounded_loop_over_the_limit_fails_in_a_loaded_worker() {
    assert_stopped_at_limit("/loader?mb=600");
}

#[test]
fn unbounded_loop_fails_in_a_cell() {
    assert_stopped_at_limit("/cell");
}

#[test]
fn unbounded_loop_fails_in_a_loaded_worker() {
    assert_stopped_at_limit("/loader");
}

// Typed arrays keep their bytes outside the V8 heap, so the heap limit alone
// let 1000 MB of them through at about 836 MiB resident.
#[test]
fn bounded_typed_array_loop_over_the_limit_fails_in_a_cell() {
    assert_stopped_at_limit("/cell?typed=1&mb=1000");
}

#[test]
fn bounded_typed_array_loop_over_the_limit_fails_in_a_loaded_worker() {
    assert_stopped_at_limit("/loader?typed=1&mb=1000");
}

#[test]
fn unbounded_typed_array_loop_fails_in_a_cell() {
    assert_stopped_at_limit("/cell?typed=1");
}

#[test]
fn unbounded_typed_array_loop_fails_in_a_loaded_worker() {
    assert_stopped_at_limit("/loader?typed=1");
}

#[test]
fn typed_arrays_under_the_limit_still_succeed() {
    let dir = project();
    let mut node = Node::start(dir.path());
    // 8 MB retained, and 1000 MB allocated but dropped as it goes.
    for path in [
        "/cell?typed=1&mb=8",
        "/loader?typed=1&mb=8",
        "/cell?typed=1&mb=1000&discard=1",
        "/loader?typed=1&mb=1000&discard=1",
    ] {
        let (status, text) = node.get(path, REQUEST_DEADLINE);
        assert_eq!(status, Some(200), "{path}:\n{text}");
        assert!(text.contains("allocated"), "{path}:\n{text}");
    }
}

#[test]
fn loop_under_the_limit_still_succeeds() {
    let dir = project();
    let mut node = Node::start(dir.path());
    for path in ["/cell?mb=8", "/loader?mb=8"] {
        let (status, text) = node.get(path, REQUEST_DEADLINE);
        assert_eq!(status, Some(200), "{path}:\n{text}");
        assert!(text.contains("allocated"), "{path}:\n{text}");
    }
}

/// Several tenants and a cell run retained-buffer attacks at once, beside
/// healthy requests to a tenant of their own. Each attack fails with the memory
/// limit; the healthy ones never see it.
#[test]
fn concurrent_attacks_leave_healthy_requests_alone() {
    let dir = project();
    let mut node = Node::start(dir.path());
    let mut paths: Vec<String> = (0..3)
        .map(|i| format!("/loader?t=bad{i}&typed=1"))
        .collect();
    paths.push("/cell?typed=1".to_string());
    paths.push("/cell?typed=1&mb=1000".to_string());
    let attacks = paths.len();
    for _ in 0..6 {
        paths.push("/loader?t=good&typed=1&mb=8".to_string());
        paths.push("/loader?t=good2&typed=1&mb=1000&discard=1".to_string());
    }
    let answers = node.together(&paths);
    for (path, (status, text)) in paths.iter().zip(&answers).take(attacks) {
        assert!(
            status.is_some_and(|status| status >= 500)
                && text.contains("Worker exceeded memory limit"),
            "{path} was not stopped:\n{text}"
        );
    }
    for (path, (status, text)) in paths.iter().zip(&answers).skip(attacks) {
        assert_eq!(*status, Some(200), "healthy {path} failed:\n{text}");
    }
    assert_eq!(node.get("/ping", Duration::from_secs(10)).0, Some(200));
}

/// An isolate that was condemned serves again, and is stopped again by the next
/// attack, over and over.
#[test]
fn repeated_attacks_each_stop_and_recover() {
    let dir = project();
    let mut node = Node::start(dir.path());
    for round in 0..4 {
        for (attack, healthy) in [
            ("/cell?typed=1", "/cell?typed=1&mb=8"),
            ("/loader?t=x&typed=1", "/loader?t=x&typed=1&mb=8"),
        ] {
            let (status, text) = node.get(attack, REQUEST_DEADLINE);
            assert!(
                status.is_some_and(|status| status >= 500)
                    && text.contains("Worker exceeded memory limit"),
                "round {round}: {attack} was not stopped:\n{text}"
            );
            // Recovery happens between turns and may take a collection.
            let deadline = Instant::now() + Duration::from_secs(20);
            loop {
                let (status, text) = node.get(healthy, REQUEST_DEADLINE);
                if status == Some(200) {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "round {round}: {healthy} never recovered:\n{text}"
                );
                std::thread::sleep(Duration::from_millis(500));
            }
        }
    }
    assert_eq!(node.get("/ping", Duration::from_secs(10)).0, Some(200));
}

/// Request bodies reach JS as buffers too. The host copies one a few times on
/// its way to `arrayBuffer()`, so a body is counted several times over; a
/// 16 MB body must still get through a 64 MB heap limit.
#[test]
fn request_body_under_the_limit_still_arrives() {
    let dir = project();
    let node = Node::start(dir.path());
    let body = vec![7_u8; 16 << 20];
    let (status, text) = request_with_body(node.port, "/echo", &body, REQUEST_DEADLINE);
    assert_eq!(status, Some(200), "{text}");
    assert!(text.contains("len 16777216"), "{text}");
}
