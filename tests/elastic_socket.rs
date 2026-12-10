//! `elastic run --socket` on a 64 MiB synthetic model with a scripted watcher: a client reads the
//! state lines, pauses and resumes, and a slow client skips ahead to the latest line. Two runtimes
//! on one path never both bind.

use std::{
    fs,
    io::{BufRead, BufReader, ErrorKind, Read, Write},
    os::{
        fd::FromRawFd,
        unix::{
            fs::{FileTypeExt, PermissionsExt},
            net::UnixStream,
        },
    },
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU32, Ordering::Relaxed},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use elastic::gguf::{
    GgmlType,
    testutil::{GgufBuilder, TempFile},
};
use serde_json::Value;

fn model() -> TempFile {
    let mut model = GgufBuilder::new();
    for i in 0..16 {
        model = model.tensor(&format!("blk.{i}.w"), GgmlType::F32, &[1024, 1024]);
    }
    TempFile::with_bytes(&model.build()).unwrap()
}

/// A directory for one test's socket, script and events, short enough for `sun_path`.
struct Dir(PathBuf);

impl Dir {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "es{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// An `elastic run` process, killed when dropped.
struct Runtime(Child);

impl Runtime {
    fn spawn(model: &TempFile, dir: &Dir, socket: &Path, script: &str) -> Self {
        fs::write(dir.join("script"), script).unwrap();
        let child = Command::new(env!("CARGO_BIN_EXE_elastic"))
            .args(["run", "--model"])
            .arg(model.path())
            .args(["--budget", "64", "--floor", "8", "--grace", "0", "--events"])
            .arg(dir.join("events"))
            .arg("--script")
            .arg(dir.join("script"))
            .arg("--socket")
            .arg(socket)
            .arg("--games-file")
            .arg(dir.join("games.json"))
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        Self(child)
    }

    fn terminate(&mut self) {
        // SAFETY: signals the child this test spawned.
        unsafe { libc::kill(self.0.id().cast_signed(), libc::SIGTERM) };
        wait_for("the exit", || self.0.try_wait().unwrap().is_some());
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !done() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        thread::sleep(Duration::from_millis(20));
    }
}

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}

fn json_lines(path: &Path) -> Vec<Value> {
    fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// Connects once the runtime listens. `rcvbuf` sets `SO_RCVBUF` before the connect.
fn connect(socket: &Path, rcvbuf: Option<i32>) -> UnixStream {
    let mut addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    addr.sun_family = libc::AF_UNIX as _;
    for (to, from) in addr
        .sun_path
        .iter_mut()
        .zip(socket.as_os_str().as_encoded_bytes())
    {
        *to = *from as _;
    }
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        // SAFETY: plain socket calls on a descriptor this function owns until `from_raw_fd`.
        unsafe {
            let fd = libc::socket(libc::AF_UNIX, libc::SOCK_STREAM, 0);
            assert!(fd >= 0);
            if let Some(size) = rcvbuf {
                let set = libc::setsockopt(
                    fd,
                    libc::SOL_SOCKET,
                    libc::SO_RCVBUF,
                    (&raw const size).cast(),
                    size_of::<i32>() as _,
                );
                assert_eq!(set, 0);
            }
            let len = size_of::<libc::sockaddr_un>() as libc::socklen_t;
            if libc::connect(fd, (&raw const addr).cast(), len) == 0 {
                return UnixStream::from_raw_fd(fd);
            }
            libc::close(fd);
        }
        assert!(
            Instant::now() < deadline,
            "no runtime listening at {socket:?}"
        );
        thread::sleep(Duration::from_millis(20));
    }
}

struct Client {
    reader: BufReader<UnixStream>,
}

impl Client {
    fn new(stream: UnixStream) -> Self {
        stream
            .set_read_timeout(Some(Duration::from_secs(20)))
            .unwrap();
        Self {
            reader: BufReader::new(stream),
        }
    }

    /// The next line and when it arrived, or `None` at EOF.
    fn next(&mut self) -> Option<(Value, SystemTime)> {
        let mut text = String::new();
        match self.reader.read_line(&mut text) {
            Ok(0) => None,
            Ok(_) => Some((serde_json::from_str(&text).unwrap(), SystemTime::now())),
            Err(e) if e.kind() == ErrorKind::ConnectionReset => None,
            Err(e) => panic!("read: {e}"),
        }
    }

    /// Reads until a line satisfies `pred`.
    fn until(&mut self, pred: impl Fn(&Value) -> bool) -> (Value, SystemTime) {
        loop {
            let (line, at) = self.next().expect("the stream ended");
            assert_eq!(line["line"], "state");
            if pred(&line) {
                return (line, at);
            }
        }
    }

    fn send(&mut self, text: &str) {
        self.reader.get_mut().write_all(text.as_bytes()).unwrap();
    }
}

fn cause(line: &Value) -> &str {
    line["last_resize"]["cause"]["kind"].as_str().unwrap_or("")
}

fn secs(at: SystemTime) -> f64 {
    at.duration_since(UNIX_EPOCH).unwrap().as_secs_f64()
}

fn stamp(events: &Path, event: &str) -> f64 {
    json_lines(events)
        .iter()
        .find(|l| l["line"] == "app" && l["event"] == event)
        .unwrap_or_else(|| panic!("no {event} line"))["at"]
        .as_f64()
        .unwrap()
}

#[test]
fn launch_quit_pause_and_resume_reach_a_client_within_a_second() {
    let (model, dir) = (model(), Dir::new());
    let socket = dir.join("s.sock");
    let script =
        "{\"wait_ms\": 800, \"launch\": \"Chess\"}\n{\"wait_ms\": 3000, \"quit\": \"Chess\"}\n";
    let mut runtime = Runtime::spawn(&model, &dir, &socket, script);
    let mut client = Client::new(connect(&socket, None));

    let (first, _) = client.next().unwrap();
    assert_eq!(first["line"], "state");
    assert_eq!(first["paused"], false);

    let (launched, got) = client.until(|l| cause(l) == "game");
    assert_eq!(launched["games"], serde_json::json!(["Chess"]));
    let events = dir.join("events");
    assert!(secs(got) - stamp(&events, "launch") < 1.0, "launch lag");

    let before = unix_now();
    client.send("{\"pause\":true}\n");
    let (paused, got) = client.until(|l| l["paused"] == true);
    assert_eq!(cause(&paused), "paused");
    assert_eq!(paused["budget"], 64 << 20);
    assert!(secs(got) - before < 1.0, "pause lag");

    // Pausing twice changes nothing.
    client.send("{\"pause\":true}\n");
    let before = unix_now();
    client.send("{\"pause\":false}\n");
    let (resumed, got) = client.until(|l| l["paused"] == false);
    assert_eq!(cause(&resumed), "resumed");
    assert_eq!(resumed["budget"], 8 << 20);
    assert!(resumed["seq"].as_u64() > paused["seq"].as_u64());
    assert!(secs(got) - before < 1.0, "resume lag");

    let (grown, got) = client.until(|l| cause(l) == "games_quit");
    assert_eq!(grown["games"], serde_json::json!([]));
    assert!(secs(got) - stamp(&events, "quit") < 1.0, "quit lag");
    runtime.terminate();
}

#[test]
fn a_line_that_is_not_a_request_closes_the_connection() {
    let (model, dir) = (model(), Dir::new());
    let socket = dir.join("s.sock");
    let _runtime = Runtime::spawn(&model, &dir, &socket, "");
    for bad in [
        "nonsense\n",
        "{\"pause\":true,\"extra\":1}\n",
        "{\"pause\":\"yes\"}\n",
        "{\"game\":true}\n",
        "{\"game\":{\"bundle_id\":\"com.a\"}}\n",
        "{\"game\":{\"bundle_id\":\"not an id\",\"treat\":true}}\n",
        "{\"game\":{\"bundle_id\":\"com.a\",\"treat\":true,\"x\":1}}\n",
        "{\"pause\":true,\"game\":{\"bundle_id\":\"com.a\",\"treat\":true}}\n",
    ] {
        let mut client = Client::new(connect(&socket, None));
        client.next().unwrap();
        client.send(bad);
        while client.next().is_some() {}
    }
    // The runtime still serves the next client.
    Client::new(connect(&socket, None)).next().unwrap();
}

#[test]
fn a_client_that_reads_nothing_skips_to_the_latest_line() {
    let (model, dir) = (model(), Dir::new());
    let socket = dir.join("s.sock");
    // The first step waits for the client to connect. The rest flip pressure with no wait, so each
    // changes the state and publishes a line.
    let mut script = String::from("{\"wait_ms\": 1500, \"pressure\": \"warn\"}\n");
    for i in 0..3000 {
        let level = if i % 2 == 0 { "normal" } else { "warn" };
        script.push_str(&format!("{{\"wait_ms\": 0, \"pressure\": \"{level}\"}}\n"));
    }
    let mut runtime = Runtime::spawn(&model, &dir, &socket, &script);
    let mut client = Client::new(connect(&socket, Some(1024)));
    let events = dir.join("events");
    // The client reads nothing until the script has published all of its lines.
    wait_for("the script's lines", || {
        json_lines(&events)
            .iter()
            .filter(|l| l["line"] == "state")
            .count()
            > 3000
    });
    thread::sleep(Duration::from_millis(500));
    let published = json_lines(&events)
        .iter()
        .filter(|l| l["line"] == "state")
        .map(|l| l["seq"].as_u64().unwrap())
        .collect::<Vec<_>>();
    let latest = *published.last().unwrap();

    client
        .reader
        .get_ref()
        .set_read_timeout(Some(Duration::from_millis(700)))
        .unwrap();
    let mut received = Vec::new();
    loop {
        let mut text = String::new();
        match client.reader.read_line(&mut text) {
            Ok(0) => break,
            Ok(_) => received.push(
                serde_json::from_str::<Value>(&text).unwrap()["seq"]
                    .as_u64()
                    .unwrap(),
            ),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => break,
            Err(e) => panic!("{e}"),
        }
    }
    eprintln!(
        "received {} of {} published lines",
        received.len(),
        published.len()
    );
    assert!(
        received.len() < published.len(),
        "{} of {}",
        received.len(),
        published.len()
    );
    // A sampled field, such as `resident` when macOS takes model pages, can publish more lines
    // after the script ends, so the client must reach the latest line, not stop exactly on it.
    assert!(
        received.last().is_some_and(|&last| last >= latest),
        "{received:?} ends before {latest}"
    );
    assert!(received.windows(2).all(|w| w[0] < w[1]), "seq rises");
    runtime.terminate();
}

/// Runs `elastic run` on `socket` with the given events file, killed when dropped.
struct Spawned(Child);

impl Drop for Spawned {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn spawn_on(model: &TempFile, dir: &Dir, socket: &Path, events: &Path) -> Spawned {
    fs::write(dir.join("script"), "").unwrap();
    Spawned(
        Command::new(env!("CARGO_BIN_EXE_elastic"))
            .args(["run", "--model"])
            .arg(model.path())
            .args(["--budget", "64", "--floor", "8", "--script"])
            .arg(dir.join("script"))
            .arg("--events")
            .arg(events)
            .arg("--socket")
            .arg(socket)
            .arg("--games-file")
            .arg(dir.join("games.json"))
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    )
}

/// The stderr of a runtime that exits with an error, within a deadline.
fn failure_of(runtime: Spawned) -> String {
    let mut runtime = runtime;
    wait_for("the loser's exit", || {
        runtime.0.try_wait().unwrap().is_some()
    });
    assert_eq!(runtime.0.try_wait().unwrap().unwrap().code(), Some(1));
    let mut stderr = String::new();
    runtime
        .0
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut stderr)
        .unwrap();
    stderr
}

#[test]
fn two_runtimes_started_together_on_one_path_never_both_bind() {
    let (model, dir) = (model(), Dir::new());
    let socket = dir.join("s.sock");
    let (mut a, mut b) = (
        spawn_on(&model, &dir, &socket, &dir.join("a")),
        spawn_on(&model, &dir, &socket, &dir.join("b")),
    );
    // Exactly one exits, and it exits with an error.
    wait_for("one runtime to exit", || {
        a.0.try_wait().unwrap().is_some() || b.0.try_wait().unwrap().is_some()
    });
    let (winner, loser) = if a.0.try_wait().unwrap().is_some() {
        (&mut b, a)
    } else {
        (&mut a, b)
    };
    let stderr = failure_of(loser);
    assert!(stderr.contains("already"), "{stderr}");
    // The winner serves the path and keeps running.
    Client::new(connect(&socket, None)).next().unwrap();
    assert!(winner.0.try_wait().unwrap().is_none());
}

#[test]
fn a_rejected_runtime_leaves_the_owners_events_file_alone() {
    let (model, dir) = (model(), Dir::new());
    let socket = dir.join("s.sock");
    let events = dir.join("events");
    let _owner = spawn_on(&model, &dir, &socket, &events);
    Client::new(connect(&socket, None)).next().unwrap();
    let before = fs::read_to_string(&events).unwrap();
    assert!(!before.is_empty());
    let stderr = failure_of(spawn_on(&model, &dir, &socket, &events));
    assert!(stderr.contains("already"), "{stderr}");
    assert!(fs::read_to_string(&events).unwrap().starts_with(&before));
}

#[test]
fn a_stale_socket_is_replaced_and_sigterm_unlinks_it() {
    let (model, dir) = (model(), Dir::new());
    let socket = dir.join("s.sock");
    // A dead runtime's socket file.
    drop(std::os::unix::net::UnixListener::bind(&socket).unwrap());
    assert!(
        fs::symlink_metadata(&socket)
            .unwrap()
            .file_type()
            .is_socket()
    );
    let mut runtime = Runtime::spawn(&model, &dir, &socket, "");
    Client::new(connect(&socket, None)).next().unwrap();
    let mode =
        std::os::unix::fs::PermissionsExt::mode(&fs::metadata(&socket).unwrap().permissions());
    assert_eq!(mode & 0o777, 0o600);
    runtime.terminate();
    assert!(
        fs::symlink_metadata(&socket).is_err(),
        "SIGTERM unlinks the socket"
    );
}

#[test]
fn a_path_that_is_not_a_socket_is_an_error_and_left_alone() {
    let (model, dir) = (model(), Dir::new());
    let file = dir.join("file");
    fs::write(&file, "mine").unwrap();
    let link = dir.join("link");
    std::os::unix::fs::symlink(&file, &link).unwrap();
    for path in [&file, &link] {
        let mut runtime = Runtime::spawn(&model, &dir, path, "");
        wait_for("the exit", || runtime.0.try_wait().unwrap().is_some());
        let status = runtime.0.try_wait().unwrap().unwrap();
        assert_eq!(status.code(), Some(1));
        assert_eq!(fs::read_to_string(&file).unwrap(), "mine");
    }
    assert!(
        fs::symlink_metadata(&link)
            .unwrap()
            .file_type()
            .is_symlink()
    );
}

const NOTES: &str = "{\"wait_ms\": 300, \"launch\": \"Notes\", \"bundle_id\": \"com.apple.Notes\", \"game\": false}\n";

fn candidate_marked(line: &Value, id: &str) -> Option<bool> {
    line["candidates"]
        .as_array()?
        .iter()
        .find(|c| c["bundle_id"] == id)
        .map(|c| c["marked"].as_bool().unwrap())
}

fn saved_ids(dir: &Dir) -> Vec<String> {
    let file: Value =
        serde_json::from_str(&fs::read_to_string(dir.join("games.json")).unwrap()).unwrap();
    file["games"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| g["bundle_id"].as_str().unwrap().to_owned())
        .collect()
}

#[test]
fn marking_a_running_app_shrinks_now_and_survives_a_restart() {
    let (model, dir) = (model(), Dir::new());
    let socket = dir.join("s.sock");
    let mut runtime = Runtime::spawn(&model, &dir, &socket, NOTES);
    let mut client = Client::new(connect(&socket, None));

    let (listed, _) = client.until(|l| candidate_marked(l, "com.apple.Notes").is_some());
    assert_eq!(listed["games_file_error"], Value::Null, "no file: {listed}");
    assert_eq!(candidate_marked(&listed, "com.apple.Notes"), Some(false));
    assert_eq!(listed["games"], serde_json::json!([]));
    assert_eq!(listed["budget"], 64 << 20);

    let before = unix_now();
    client.send("{\"game\":{\"bundle_id\":\"com.apple.Notes\",\"treat\":true}}\n");
    let (shrunk, got) = client.until(|l| cause(l) == "game");
    assert_eq!(shrunk["last_resize"]["cause"]["name"], "Notes");
    assert_eq!(shrunk["budget"], 8 << 20);
    assert_eq!(shrunk["games"], serde_json::json!(["Notes"]));
    assert_eq!(candidate_marked(&shrunk, "com.apple.Notes"), Some(true));
    assert!(secs(got) - before < 1.0, "mark lag");
    // The file is written before the line that shows the mark.
    assert_eq!(saved_ids(&dir), ["com.apple.Notes"]);
    runtime.terminate();

    // A new runtime reads the file, so Notes shrinks it with no request.
    let mut runtime = Runtime::spawn(&model, &dir, &socket, NOTES);
    let mut client = Client::new(connect(&socket, None));
    let (shrunk, _) = client.until(|l| cause(l) == "game");
    assert_eq!(
        shrunk["games_file_error"],
        Value::Null,
        "valid file: {shrunk}"
    );
    assert_eq!(shrunk["last_resize"]["cause"]["name"], "Notes");

    client.send("{\"game\":{\"bundle_id\":\"com.apple.Notes\",\"treat\":false}}\n");
    let (grown, _) = client.until(|l| cause(l) == "games_quit");
    assert_eq!(grown["budget"], 64 << 20);
    assert_eq!(candidate_marked(&grown, "com.apple.Notes"), Some(false));
    assert!(saved_ids(&dir).is_empty());
    runtime.terminate();
}

#[test]
fn a_corrupt_games_file_is_set_aside_and_the_runtime_starts_empty() {
    let (model, dir) = (model(), Dir::new());
    let socket = dir.join("s.sock");
    fs::write(dir.join("games.json"), "{ not json").unwrap();
    let mut runtime = Runtime::spawn(&model, &dir, &socket, NOTES);
    let mut client = Client::new(connect(&socket, None));
    // The menu learns why the marks are gone from the first line it reads (#132).
    let (first, _) = client.next().unwrap();
    let bad = dir.join("games.json.bad").display().to_string();
    let error = first["games_file_error"].as_str().unwrap_or_default();
    assert!(error.contains(&bad), "{first}");
    // A state line is written only on a change, so the first line may already be the last one.
    let lists_notes = |l: &Value| candidate_marked(l, "com.apple.Notes").is_some();
    let listed = if lists_notes(&first) {
        first
    } else {
        client.until(lists_notes).0
    };
    assert_eq!(candidate_marked(&listed, "com.apple.Notes"), Some(false));
    assert_eq!(
        fs::read_to_string(dir.join("games.json.bad")).unwrap(),
        "{ not json"
    );
    client.send("{\"game\":{\"bundle_id\":\"com.apple.Notes\",\"treat\":true}}\n");
    let (marked, _) = client.until(|l| cause(l) == "game");
    assert_eq!(marked["games_file_error"], Value::Null, "{marked}");
    assert_eq!(saved_ids(&dir), ["com.apple.Notes"]);
    runtime.terminate();
}

#[test]
fn a_games_file_that_cannot_be_set_aside_stops_startup_and_stays_intact() {
    let (model, games, run) = (model(), Dir::new(), Dir::new());
    fs::write(games.join("games.json"), "{ not json").unwrap();
    // A directory that takes no new names, so the file cannot be moved aside. The script exists
    // first, so rewriting it needs no new name either. The socket and events live elsewhere, so
    // only the games file can stop startup.
    fs::write(games.join("script"), "").unwrap();
    let mode = |mode| fs::set_permissions(&games.0, PermissionsExt::from_mode(mode)).unwrap();
    mode(0o555);
    let runtime = spawn_on(&model, &games, &run.join("s.sock"), &run.join("events"));
    let stderr = failure_of(runtime);
    mode(0o755);
    let file = games.join("games.json");
    assert!(
        stderr.contains(&format!("cannot use {}", file.display())),
        "{stderr}"
    );
    assert_eq!(fs::read_to_string(file).unwrap(), "{ not json");
}
