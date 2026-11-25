//! End to end: launch a real game-category app and see the event.
//!
//! Needs a logged-in GUI session, so it only runs with `ELASTIC_E2E_LAUNCHES=1`. CI leaves it
//! off until someone confirms the arm64 runner's session delivers launch notifications.

use std::{
    process::Command,
    thread,
    time::{Duration, Instant},
};

use elastic::launches;

/// Launch/kill cycles. A pid-only scan missed launches whose first sighting was `xpcproxy`.
const CYCLES: usize = 3;

fn chess_running() -> bool {
    Command::new("pgrep")
        .args(["-x", "Chess"])
        .status()
        .unwrap()
        .success()
}

/// Kills Chess when dropped, so a failed assertion doesn't leave it running.
///
/// `pkill`, not `osascript -e 'quit app "Chess"'`: the AppleEvent blocks for its 120 s default
/// timeout when Chess is still launching and not yet answering.
struct KillChess;

impl Drop for KillChess {
    fn drop(&mut self) {
        let _ = Command::new("pkill").args(["-x", "Chess"]).status();
        let deadline = Instant::now() + Duration::from_secs(5);
        while chess_running() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(50));
        }
    }
}

#[test]
fn launching_chess_reports_a_game() {
    if std::env::var_os("ELASTIC_E2E_LAUNCHES").is_none() {
        eprintln!("skipped: set ELASTIC_E2E_LAUNCHES=1 to run");
        return;
    }
    assert!(!chess_running(), "Chess is already running; quit it first");

    let watcher = launches::watch().unwrap();
    for cycle in 1..=CYCLES {
        let kill = KillChess;
        let launched = Instant::now();
        assert!(
            Command::new("open")
                .args(["-g", "-a", "Chess"])
                .status()
                .unwrap()
                .success()
        );

        let deadline = launched + Duration::from_secs(3);
        let event = loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match watcher.recv_timeout(left) {
                Some(e) if e.bundle_id.as_deref() == Some("com.apple.Chess") => break e,
                Some(_) => {}
                None => panic!("launch {cycle} of {CYCLES}: no Chess launch event within 3 s"),
            }
        };
        assert!(event.is_game);
        assert_eq!(
            event.category.as_ref().map(|c| c.as_str()),
            Some("public.app-category.board-games")
        );
        assert_eq!(event.name, "Chess");
        assert!(event.path.ends_with("Chess.app"));

        drop(kill);
        assert!(
            !chess_running(),
            "launch {cycle}: Chess still running after pkill"
        );
    }
}
