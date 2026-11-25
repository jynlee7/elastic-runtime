//! End to end: `memory_pressure -S` forces a level and `subscribe` must report it.
//! Simulating pressure needs root (sysctl `kern.memorypressure_manual_trigger`), so this runs
//! only with `ELASTIC_PRESSURE_SIM=1`, under `sudo -E` in CI.

use std::{
    process::Command,
    time::{Duration, Instant},
};

use elastic::{
    pressure::{self, Subscription},
    stats::PressureLevel,
};

const WITHIN: Duration = Duration::from_secs(2);

fn simulate(level: &str) {
    let status = Command::new("memory_pressure")
        .args(["-S", "-l", level])
        .output()
        .unwrap()
        .status;
    assert!(status.success(), "memory_pressure -S -l {level}: {status}");
}

fn wait_for(sub: &Subscription, want: PressureLevel) -> bool {
    let deadline = Instant::now() + WITHIN;
    while let Some(left) = deadline.checked_duration_since(Instant::now()) {
        if sub.recv_timeout(left).is_some_and(|e| e.level == want) {
            return true;
        }
    }
    false
}

/// Puts the machine back to normal even when an assertion fails.
struct RestoreNormal;

impl Drop for RestoreNormal {
    fn drop(&mut self) {
        simulate("normal");
    }
}

#[test]
fn simulated_warn_is_reported_within_two_seconds() {
    if std::env::var_os("ELASTIC_PRESSURE_SIM").is_none() {
        eprintln!("skipped: set ELASTIC_PRESSURE_SIM=1 and run as root");
        return;
    }
    let sub = pressure::subscribe().unwrap();
    let _restore = RestoreNormal;
    // Start from normal so the warn below is a transition even if the machine already sits at warn.
    simulate("normal");
    assert!(
        wait_for(&sub, PressureLevel::Normal),
        "no normal event in 2 s"
    );
    simulate("warn");
    assert!(wait_for(&sub, PressureLevel::Warn), "no warn event in 2 s");
}
