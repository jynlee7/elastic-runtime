//! `elastic run` on a 64 MiB synthetic model, with the watcher replaced by a script: a game
//! launches and quits, and the events file records the shrink, the grow and the hold client's
//! counters. SIGTERM ends the process cleanly.

use std::{
    fs,
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

use elastic::gguf::{
    GgmlType,
    testutil::{GgufBuilder, TempFile},
};
use serde_json::Value;

const MIB: u64 = 1 << 20;
const LAUNCH_AT: f64 = 1_700_000_000.25;
const QUIT_AT: f64 = 1_700_000_001.5;

fn lines(path: &std::path::Path) -> Vec<Value> {
    fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !done() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        thread::sleep(Duration::from_millis(50));
    }
}

fn resize_cause(line: &Value) -> Option<&str> {
    line["last_resize"]["cause"]["kind"].as_str()
}

fn exited(child: &mut Child) -> Option<std::process::ExitStatus> {
    child.try_wait().unwrap()
}

/// Sixteen 4 MiB tensors. None starts on a page boundary.
fn model() -> TempFile {
    let mut model = GgufBuilder::new();
    for i in 0..16 {
        model = model.tensor(&format!("blk.{i}.w"), GgmlType::F32, &[1024, 1024]);
    }
    TempFile::with_bytes(&model.build()).unwrap()
}

/// Runs `elastic run` on `model` with `args`, which must make it exit at once, and returns its
/// exit code and stderr.
fn run_with(model: &TempFile, args: &[&str]) -> (Option<i32>, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_elastic"))
        .args(["run", "--model"])
        .arg(model.path())
        .args(args)
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while exited(&mut child).is_none() {
        if Instant::now() > deadline {
            let _ = child.kill();
            panic!("{args:?} did not exit");
        }
        thread::sleep(Duration::from_millis(20));
    }
    let out = child.wait_with_output().unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn a_floor_must_hold_the_pages_of_the_largest_tensor() {
    let model = model();
    // 4 MiB is the largest tensor's length, but unaligned it touches a page more.
    let (code, stderr) = run_with(&model, &["--budget", "64", "--floor", "4"]);
    assert_eq!(code, Some(1), "{stderr}");
    assert!(stderr.contains("--floor is below"), "{stderr}");
}

#[test]
fn a_grace_that_is_not_a_duration_is_a_usage_error() {
    let model = model();
    for flag in ["--grace", "--pressure-grace"] {
        for value in ["NaN", "inf", "-1"] {
            let arg = format!("{flag}={value}");
            let (code, stderr) = run_with(&model, &["--budget", "64", &arg]);
            assert_eq!(code, Some(2), "{arg}: {stderr}");
            assert!(!stderr.contains("panicked"), "{arg}: {stderr}");
        }
    }
}

#[test]
fn a_game_shrinks_the_runtime_and_its_quit_grows_it_back() {
    let model = model();
    let dir = TempFile::with_bytes(b"").unwrap();
    let script = dir.path().with_extension("script");
    let events = dir.path().with_extension("events");
    let socket = dir.path().with_extension("sock");
    fs::write(
        &script,
        format!(
            "{{\"wait_ms\": 800, \"launch\": \"Chess\", \"at\": {LAUNCH_AT}}}\n\
             {{\"wait_ms\": 1500, \"quit\": \"Chess\", \"at\": {QUIT_AT}}}\n"
        ),
    )
    .unwrap();

    let mut child = Command::new(env!("CARGO_BIN_EXE_elastic"))
        .args(["run", "--model"])
        .arg(model.path())
        .args([
            "--budget", "64", "--floor", "8", "--grace", "1", "--hold", "--events",
        ])
        .arg(&events)
        .arg("--script")
        .arg(&script)
        .arg("--socket")
        .arg(&socket)
        .arg("--games-file")
        .arg(dir.path().with_extension("games"))
        .spawn()
        .unwrap();

    wait_for("the grow", || {
        lines(&events)
            .iter()
            .any(|l| resize_cause(l) == Some("games_quit"))
    });
    // SAFETY: signals the child this test spawned.
    unsafe { libc::kill(child.id().cast_signed(), libc::SIGTERM) };
    wait_for("the exit", || exited(&mut child).is_some());
    assert!(
        exited(&mut child).unwrap().success(),
        "SIGTERM is a clean exit"
    );

    let lines = lines(&events);
    let kind = |l: &Value| l["line"].as_str().unwrap().to_string();

    let apps: Vec<&Value> = lines.iter().filter(|l| kind(l) == "app").collect();
    assert_eq!(apps.len(), 2, "{apps:?}");
    assert_eq!(apps[0]["event"], "launch");
    assert_eq!(apps[0]["name"], "Chess");
    assert_eq!(apps[0]["at"].as_f64(), Some(LAUNCH_AT));
    assert_eq!(apps[1]["event"], "quit");
    assert_eq!(apps[1]["at"].as_f64(), Some(QUIT_AT));

    let shrink = lines
        .iter()
        .position(|l| resize_cause(l) == Some("game"))
        .expect("a shrink record");
    let grow = lines
        .iter()
        .position(|l| resize_cause(l) == Some("games_quit"))
        .expect("a grow record");
    let launch = lines.iter().position(|l| kind(l) == "app").unwrap();
    assert!(launch < shrink && shrink < grow, "{launch} {shrink} {grow}");

    let shrunk = &lines[shrink];
    assert_eq!(shrunk["last_resize"]["cause"]["name"], "Chess");
    assert_eq!(shrunk["last_resize"]["from"], 64 * MIB);
    assert_eq!(shrunk["last_resize"]["to"], 8 * MIB);
    assert_eq!(shrunk["last_resize"]["met_deadline"], true);
    assert_eq!(shrunk["budget"], 8 * MIB);
    assert_eq!(shrunk["games"], serde_json::json!(["Chess"]));
    let charged = shrunk["charged"].as_u64().unwrap();
    let still_pinned = shrunk["last_resize"]["still_pinned"].as_u64().unwrap();
    assert!(charged <= 8 * MIB + still_pinned, "{shrunk}");

    let grown = &lines[grow];
    assert_eq!(grown["last_resize"]["from"], 8 * MIB);
    assert_eq!(grown["last_resize"]["to"], 64 * MIB);
    assert_eq!(grown["budget"], 64 * MIB);
    assert_eq!(grown["games"], serde_json::json!([]));

    let last = lines.last().unwrap();
    assert_eq!(kind(last), "hold", "{last}");
    assert_eq!(last["hash_mismatches"], 0);
    assert!(last["passes"].as_u64().unwrap() > 0);
    assert!(last["hits"].as_u64().unwrap() > 0);
    // The final state line comes just before it.
    assert_eq!(kind(&lines[lines.len() - 2]), "state");
    let _ = (fs::remove_file(&script), fs::remove_file(&events));
}
