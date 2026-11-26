//! End to end: launch and quit a real game-category app and see both events.
//!
//! Needs a logged-in GUI session, so it is `#[ignore]`d. Run it with
//! `cargo test --test launches -- --ignored`.

use std::{
    process::Command,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use elastic::launches::{self, AppEvent, AppsChanged, GameRules};

const CHESS_ID: &str = "com.apple.Chess";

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

/// Receive changes until one holds a Chess event matching `want`, or `timeout` passes.
fn chess_event(
    changes: &mpsc::Receiver<AppsChanged>,
    timeout: Duration,
    want: fn(&AppEvent) -> bool,
) -> Option<(AppEvent, AppsChanged)> {
    let deadline = Instant::now() + timeout;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        let change = changes.recv_timeout(left).ok()?;
        let event = change.events.iter().find(|e| {
            let (AppEvent::Launch { app, .. } | AppEvent::Quit { app, .. }) = e;
            app.bundle_id.as_deref() == Some(CHESS_ID) && want(e)
        });
        if let Some(event) = event.cloned() {
            return Some((event, change));
        }
    }
}

fn chess_in(change: &AppsChanged) -> bool {
    change
        .running
        .iter()
        .any(|app| app.bundle_id.as_deref() == Some(CHESS_ID))
}

#[test]
#[ignore = "needs a logged-in GUI session"]
fn chess_launch_and_quit_are_reported() {
    assert!(!chess_running(), "Chess is already running; quit it first");

    let (tx, changes) = mpsc::channel();
    let _watcher = launches::watch(GameRules::default(), move |change| {
        let _ = tx.send(change);
    })
    .unwrap();
    let baseline = changes.recv_timeout(Duration::from_secs(1)).unwrap();
    assert!(baseline.events.is_empty());
    assert!(!chess_in(&baseline));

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
        let (event, change) = chess_event(&changes, Duration::from_secs(3), |e| {
            matches!(e, AppEvent::Launch { .. })
        })
        .unwrap_or_else(|| panic!("launch {cycle}: no Chess launch event within 3 s"));
        let AppEvent::Launch { app, .. } = event else {
            unreachable!()
        };
        eprintln!(
            "cycle {cycle}: launch seen {:?} after open",
            launched.elapsed()
        );
        assert!(app.is_game);
        assert_eq!(
            app.category.as_ref().map(|c| c.as_str()),
            Some("public.app-category.board-games")
        );
        assert_eq!(app.name, "Chess");
        assert!(app.path.ends_with("Chess.app"));
        assert!(chess_in(&change), "Chess missing from running after launch");

        drop(kill);
        let exited = Instant::now();
        assert!(!chess_running(), "cycle {cycle}: Chess still running");
        let (_, change) = chess_event(&changes, Duration::from_millis(300), |e| {
            matches!(e, AppEvent::Quit { .. })
        })
        .unwrap_or_else(|| panic!("quit {cycle}: no Chess quit event within 300 ms of the exit"));
        eprintln!("cycle {cycle}: quit seen {:?} after exit", exited.elapsed());
        assert!(!chess_in(&change), "Chess still in running after quit");
    }
}
