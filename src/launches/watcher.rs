//! Poll the process list and report each pid that starts running the main executable of an app.

use std::{
    collections::HashMap,
    io,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender},
    },
    thread::{self, JoinHandle},
    time::{Duration, SystemTime},
};

use super::{BundleInfo, LaunchEvent, classify, enclosing_app, sys};

/// Time between process list scans. Apps take seconds to load, so this is the latency we pay.
const POLL_INTERVAL: Duration = Duration::from_millis(100);

/// A stream of [`LaunchEvent`]s. Dropping it stops the watcher thread.
pub struct Watcher {
    events: Receiver<LaunchEvent>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

/// Start watching for app launches. Apps already running are not reported.
///
/// The first scan completes before this returns, so an app launched afterwards is seen.
pub fn watch() -> io::Result<Watcher> {
    let mut seen = snapshot()?;
    let (tx, events) = mpsc::channel();
    let stop = Arc::new(AtomicBool::new(false));
    let thread = thread::Builder::new()
        .name("launch-watcher".into())
        .spawn({
            let stop = Arc::clone(&stop);
            move || {
                while !stop.load(Ordering::Relaxed) {
                    thread::sleep(POLL_INTERVAL);
                    if scan(&mut seen, &tx).is_err() {
                        return;
                    }
                }
            }
        })?;
    Ok(Watcher {
        events,
        stop,
        thread: Some(thread),
    })
}

impl Watcher {
    /// The next launch, or `None` if `timeout` passes first.
    pub fn recv_timeout(&self, timeout: Duration) -> Option<LaunchEvent> {
        self.events.recv_timeout(timeout).ok()
    }
}

/// Blocks until the next launch. Ends if the watcher thread died.
impl Iterator for Watcher {
    type Item = LaunchEvent;

    fn next(&mut self) -> Option<LaunchEvent> {
        self.events.recv().ok()
    }
}

impl Drop for Watcher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Each running pid's executable path. A pid whose path can't be read (it exited, or isn't
/// ours to inspect) is left out, so the next scan tries it again.
type Snapshot = HashMap<libc::pid_t, PathBuf>;

fn snapshot() -> io::Result<Snapshot> {
    Ok(sys::list_pids()?
        .into_iter()
        .filter_map(|pid| Some((pid, sys::pid_path(pid).ok()?)))
        .collect())
}

/// Report launches since `seen`, then replace it with the current snapshot. `Err` means the
/// receiver is gone or the process list can't be read.
fn scan(seen: &mut Snapshot, tx: &Sender<LaunchEvent>) -> Result<(), ()> {
    let now = snapshot().map_err(drop)?;
    for event in launches(seen, &now, SystemTime::now()) {
        tx.send(event).map_err(drop)?;
    }
    *seen = now;
    Ok(())
}

/// Apps in `now` whose pid is new or runs a different executable than in `before`.
///
/// Comparing paths, not just pids, matters because launchd starts an app as `xpcproxy` and
/// then execs the app's executable in the same pid about 40 ms later. A scan that lands in
/// that window sees the pid before it is the app.
fn launches(before: &Snapshot, now: &Snapshot, at: SystemTime) -> Vec<LaunchEvent> {
    now.iter()
        .filter(|&(pid, exe)| before.get(pid) != Some(exe))
        .filter_map(|(&pid, exe)| launch(pid, exe, at))
        .collect()
}

/// The event for `pid` running `exe`, if it is the main executable of a foreground app.
///
/// Helpers nested inside a bundle (`Game.app/Contents/Frameworks/Helper.app/...`) are skipped,
/// so one launch is one event.
fn launch(pid: libc::pid_t, exe: &Path, at: SystemTime) -> Option<LaunchEvent> {
    let path = enclosing_app(exe)?;
    if exe.parent() != Some(&path.join("Contents/MacOS")) {
        return None;
    }
    let bundle = BundleInfo::read(&path).ok()?;
    if bundle.background_only {
        return None;
    }
    let name = bundle
        .name
        .or_else(|| Some(path.file_stem()?.to_string_lossy().into_owned()))?;
    Some(LaunchEvent {
        at,
        pid,
        bundle_id: bundle.bundle_id,
        name,
        path,
        is_game: classify(bundle.category.as_ref()),
        category: bundle.category,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHESS: &str = "/System/Applications/Chess.app/Contents/MacOS/Chess";
    const CALCULATOR: &str = "/System/Applications/Calculator.app/Contents/MacOS/Calculator";

    fn snap(entries: &[(libc::pid_t, &str)]) -> Snapshot {
        entries
            .iter()
            .map(|&(pid, exe)| (pid, PathBuf::from(exe)))
            .collect()
    }

    /// `(pid, bundle id)` of each launch from `before` to `now`.
    fn reported(before: &Snapshot, now: &Snapshot) -> Vec<(libc::pid_t, String)> {
        launches(before, now, SystemTime::now())
            .into_iter()
            .map(|e| (e.pid, e.bundle_id.unwrap_or_default()))
            .collect()
    }

    #[test]
    fn xpcproxy_exec_into_app_reports_once() {
        let steps = [
            snap(&[]),
            snap(&[(7, "/usr/libexec/xpcproxy")]),
            snap(&[(7, CHESS)]),
            snap(&[(7, CHESS)]),
        ];
        let events: Vec<_> = steps
            .windows(2)
            .flat_map(|w| reported(&w[0], &w[1]))
            .collect();
        assert_eq!(events, [(7, "com.apple.Chess".to_owned())]);
    }

    #[test]
    fn app_running_at_baseline_is_not_reported() {
        let baseline = snap(&[(7, CHESS)]);
        assert_eq!(reported(&baseline, &baseline.clone()), []);
    }

    #[test]
    fn reused_pid_with_a_new_app_is_reported() {
        let events = reported(&snap(&[(7, CALCULATOR)]), &snap(&[(7, CHESS)]));
        assert_eq!(events, [(7, "com.apple.Chess".to_owned())]);
    }

    #[test]
    fn helper_inside_a_bundle_is_not_reported() {
        let helper = "/System/Applications/Chess.app/Contents/Resources/sjeng.ChessEngine";
        assert_eq!(reported(&snap(&[]), &snap(&[(8, helper)])), []);
    }
}
