//! End to end: `memory_pressure -S -l warn` raises the kernel level, and both `subscribe` and a
//! bare `elastic monitor` must report the rise and the fall back to normal.
//! Simulating pressure needs root (sysctl `kern.memorypressure_manual_trigger`), so this runs
//! only with `ELASTIC_PRESSURE_SIM=1`, under `sudo -E` in CI.

use std::{
    hint::black_box,
    io::{BufRead, BufReader},
    process::{Child, Command, Stdio},
    sync::{Mutex, mpsc},
    thread,
    time::{Duration, Instant},
};

use elastic::{
    pressure::{self, Subscription},
    stats::{self, PressureLevel},
};

/// The kernel skips small processes when it sends pressure notifications. On a macos-15 runner
/// an 8 MB process got no event from `memory_pressure -S` and a 16 MB one got every event.
const BALLAST: usize = 64 << 20;
const MIN_FOOTPRINT: u64 = 32 << 20;

const WARN_WITHIN: Duration = Duration::from_secs(2);
/// Issue #62 asks `elastic monitor` for its `warn` line within 1 s.
const MONITOR_WARN_WITHIN: Duration = Duration::from_secs(1);
/// `memory_pressure -S` holds the level for 1 s, and the kernel waits about 5 s after a level
/// falls before it notifies.
const NORMAL_WITHIN: Duration = Duration::from_secs(10);

/// XNU notifies only tasks with at least this footprint (`vm_pressure_task_footprint_min`).
const NOTIFY_FLOOR: u64 = 10 << 20;

/// The tests share one kernel pressure level, so they take turns.
static SIM: Mutex<()> = Mutex::new(());

fn skip() -> bool {
    let skip = std::env::var_os("ELASTIC_PRESSURE_SIM").is_none();
    if skip {
        eprintln!("skipped: set ELASTIC_PRESSURE_SIM=1 and run as root");
    }
    skip
}

/// Spawns rather than waits: the tool blocks through the hold and the kernel's delay on the way back.
fn simulate_warn() -> Child {
    Command::new("memory_pressure")
        .args(["-S", "-l", "warn"])
        .stdout(Stdio::null())
        .spawn()
        .unwrap()
}

/// Kills the child when dropped, so a failed assertion does not leave it running.
struct KillOnDrop(Child);

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn wait_for(sub: &Subscription, want: PressureLevel, within: Duration) -> Option<Duration> {
    let start = Instant::now();
    let deadline = start + within;
    while let Some(left) = deadline.checked_duration_since(Instant::now()) {
        if sub.recv_timeout(left).is_some_and(|e| e.level == want) {
            return Some(start.elapsed());
        }
    }
    None
}

#[test]
fn simulated_warn_is_reported_within_two_seconds() {
    if skip() {
        return;
    }
    let _turn = SIM.lock().unwrap_or_else(|e| e.into_inner());
    let ballast = vec![0xa5u8; BALLAST];
    let footprint = stats::self_footprint().unwrap().0;
    assert!(
        footprint >= MIN_FOOTPRINT,
        "footprint {footprint} B is too small for the kernel to notify this process"
    );

    let sub = pressure::subscribe().unwrap();
    let first = sub.recv_timeout(Duration::from_secs(1)).unwrap().level;
    assert_eq!(
        first,
        PressureLevel::Normal,
        "runner is already under pressure"
    );

    let mut sim = simulate_warn();
    let warn = wait_for(&sub, PressureLevel::Warn, WARN_WITHIN);
    let normal = wait_for(&sub, PressureLevel::Normal, NORMAL_WITHIN);
    let status = sim.wait().unwrap();
    eprintln!("dispatch events: warn after {warn:?}, then normal after {normal:?}");
    assert!(status.success(), "memory_pressure -S -l warn: {status}");
    assert!(warn.is_some(), "no warn event within {WARN_WITHIN:?}");
    assert!(normal.is_some(), "no normal event within {NORMAL_WITHIN:?}");
    black_box(ballast);
}

/// `elastic monitor` on its own sits under the kernel's notification floor, so the dispatch
/// source alone never fires for it.
#[test]
fn bare_monitor_prints_the_rise_and_the_fall() {
    if skip() {
        return;
    }
    let _turn = SIM.lock().unwrap_or_else(|e| e.into_inner());
    let mut monitor = KillOnDrop(
        Command::new(env!("CARGO_BIN_EXE_elastic"))
            .arg("monitor")
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let stdout = monitor.0.stdout.take().unwrap();
    let (tx, levels) = mpsc::channel();
    thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let line: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
            let level: PressureLevel = serde_json::from_value(line["level"].clone()).unwrap();
            if tx.send(level).is_err() {
                return;
            }
        }
    });
    let next = |within: Duration| levels.recv_timeout(within).ok();

    assert_eq!(
        next(Duration::from_secs(1)),
        Some(PressureLevel::Normal),
        "runner is already under pressure"
    );
    let footprint = stats::process_footprint(monitor.0.id() as i32).unwrap().0;
    assert!(
        footprint < NOTIFY_FLOOR,
        "monitor footprint {footprint} B reaches the notification floor, so dispatch events alone could pass"
    );

    let start = Instant::now();
    let mut sim = simulate_warn();
    let warn = next(MONITOR_WARN_WITHIN);
    let warn_after = start.elapsed();
    let normal = next(NORMAL_WITHIN);
    let normal_after = start.elapsed();
    let status = sim.wait().unwrap();
    drop(monitor);
    eprintln!(
        "monitor ({footprint} B): {warn:?} after {warn_after:?}, then {normal:?} after {normal_after:?}"
    );
    assert!(status.success(), "memory_pressure -S -l warn: {status}");
    assert_eq!(
        warn,
        Some(PressureLevel::Warn),
        "no warn line within {MONITOR_WARN_WITHIN:?}"
    );
    assert_eq!(
        normal,
        Some(PressureLevel::Normal),
        "no normal line within {NORMAL_WITHIN:?}"
    );
}
