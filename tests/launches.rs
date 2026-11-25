//! End to end: launch a real game-category app and see the event.
//!
//! Needs a logged-in GUI session, so it only runs with `ELASTIC_E2E_LAUNCHES=1`. CI leaves it
//! off until someone confirms the arm64 runner's session delivers launch notifications.

use std::{
    process::Command,
    time::{Duration, Instant},
};

use elastic::launches;

/// Quits Chess when dropped, so a failed assertion doesn't leave it running.
struct QuitChess;

impl Drop for QuitChess {
    fn drop(&mut self) {
        let _ = Command::new("osascript")
            .args(["-e", "quit app \"Chess\""])
            .status();
    }
}

#[test]
fn launching_chess_reports_a_game() {
    if std::env::var_os("ELASTIC_E2E_LAUNCHES").is_none() {
        eprintln!("skipped: set ELASTIC_E2E_LAUNCHES=1 to run");
        return;
    }
    let running = Command::new("pgrep")
        .args(["-x", "Chess"])
        .status()
        .unwrap();
    assert!(
        !running.success(),
        "Chess is already running; quit it first"
    );

    let watcher = launches::watch().unwrap();
    let _quit = QuitChess;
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
            None => panic!("no Chess launch event within 3 s"),
        }
    };
    assert!(event.is_game);
    assert_eq!(
        event.category.as_ref().map(|c| c.as_str()),
        Some("public.app-category.board-games")
    );
    assert_eq!(event.name, "Chess");
    assert!(event.path.ends_with("Chess.app"));
}
