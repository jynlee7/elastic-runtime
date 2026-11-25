//! End to end: `memory_pressure -S -l warn` raises the kernel level, and `subscribe` must report
//! the dispatch events for the rise and the fall back to normal.
//! Simulating pressure needs root (sysctl `kern.memorypressure_manual_trigger`), so this runs
//! only with `ELASTIC_PRESSURE_SIM=1`, under `sudo -E` in CI.

use std::{
    hint::black_box,
    process::{Command, Stdio},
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
/// `memory_pressure -S` holds the level for 1 s, and the kernel waits about 5 s after a level
/// falls before it notifies.
const NORMAL_WITHIN: Duration = Duration::from_secs(10);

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
    if std::env::var_os("ELASTIC_PRESSURE_SIM").is_none() {
        eprintln!("skipped: set ELASTIC_PRESSURE_SIM=1 and run as root");
        return;
    }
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

    // Spawn rather than wait: the tool blocks through the hold and the kernel's delay on the way back.
    let mut sim = Command::new("memory_pressure")
        .args(["-S", "-l", "warn"])
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let warn = wait_for(&sub, PressureLevel::Warn, WARN_WITHIN);
    let normal = wait_for(&sub, PressureLevel::Normal, NORMAL_WITHIN);
    let status = sim.wait().unwrap();
    eprintln!("dispatch events: warn after {warn:?}, then normal after {normal:?}");
    assert!(status.success(), "memory_pressure -S -l warn: {status}");
    assert!(warn.is_some(), "no warn event within {WARN_WITHIN:?}");
    assert!(normal.is_some(), "no normal event within {NORMAL_WITHIN:?}");
    black_box(ballast);
}
