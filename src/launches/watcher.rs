//! Poll the process list and report each new process that is the main executable of an app.

use std::{
    collections::HashSet,
    io,
    path::Path,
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
    let mut seen: HashSet<_> = sys::list_pids()?.into_iter().collect();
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

/// Report pids not in `seen`, then replace `seen` with the current list. `Err` means the
/// receiver is gone or the process list can't be read.
fn scan(seen: &mut HashSet<libc::pid_t>, tx: &Sender<LaunchEvent>) -> Result<(), ()> {
    let now = sys::list_pids().map_err(drop)?;
    let at = SystemTime::now();
    for &pid in now.iter().filter(|pid| !seen.contains(pid)) {
        if let Some(event) = sys::pid_path(pid)
            .ok()
            .and_then(|exe| launch(pid, &exe, at))
        {
            tx.send(event).map_err(drop)?;
        }
    }
    *seen = now.into_iter().collect();
    Ok(())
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
