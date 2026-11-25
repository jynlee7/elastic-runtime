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
    time::{Duration, Instant, SystemTime},
};

use super::{BundleInfo, LaunchEvent, classify, enclosing_app, sys};

/// Time between process list scans. Apps take seconds to load, so this is the latency we pay.
const POLL_INTERVAL: Duration = Duration::from_millis(100);

/// How long after a pid first appears we keep re-reading its path. launchd's `xpcproxy` execs
/// the app about 40 ms after spawn, so this is a wide margin. Older pids keep their recorded
/// path, which misses a pid reused for another app between two scans; pids climb to 99999
/// before wrapping, so that doesn't happen within one interval.
const EXEC_WINDOW: Duration = Duration::from_secs(2);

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
    let mut seen = Procs::new();
    // The baseline: what runs now is not a launch.
    update(&mut seen, sys::list_pids()?, Instant::now(), read_path);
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

/// What we know about a running pid.
struct Proc {
    exe: PathBuf,
    first_seen: Instant,
}

/// Running processes by pid. A pid whose path can't be read (it exited, or isn't ours to
/// inspect) is left out, so the next scan tries it again.
type Procs = HashMap<libc::pid_t, Proc>;

fn read_path(pid: libc::pid_t) -> Option<PathBuf> {
    sys::pid_path(pid).ok()
}

/// Report launches since the last scan and update `seen`. `Err` means the receiver is gone or
/// the process list can't be read.
fn scan(seen: &mut Procs, tx: &Sender<LaunchEvent>) -> Result<(), ()> {
    let pids = sys::list_pids().map_err(drop)?;
    let at = SystemTime::now();
    for (pid, exe) in update(seen, pids, Instant::now(), read_path) {
        if let Some(event) = launch(pid, &exe, at) {
            tx.send(event).map_err(drop)?;
        }
    }
    Ok(())
}

/// Update `seen` to the running `pids` at `now` and return each pid whose executable path is new
/// or changed. `read` is called only for pids first seen within [`EXEC_WINDOW`].
///
/// Comparing paths, not just pids, matters because launchd starts an app as `xpcproxy` and
/// then execs the app's executable in the same pid about 40 ms later. A scan that lands in
/// that window sees the pid before it is the app.
fn update(
    seen: &mut Procs,
    mut pids: Vec<libc::pid_t>,
    now: Instant,
    mut read: impl FnMut(libc::pid_t) -> Option<PathBuf>,
) -> Vec<(libc::pid_t, PathBuf)> {
    pids.sort_unstable();
    seen.retain(|pid, _| pids.binary_search(pid).is_ok());
    let mut changed = Vec::new();
    for pid in pids {
        let first_seen = match seen.get(&pid) {
            Some(proc) if now - proc.first_seen >= EXEC_WINDOW => continue,
            Some(proc) => proc.first_seen,
            None => now,
        };
        let Some(exe) = read(pid) else { continue };
        if seen.get(&pid).is_none_or(|proc| proc.exe != exe) {
            changed.push((pid, exe.clone()));
        }
        seen.insert(pid, Proc { exe, first_seen });
    }
    changed
}

/// The event for `pid` running `exe`, if it is the main executable of a foreground app.
///
/// Every other executable in the bundle is skipped, so one launch is one event: nested helper
/// apps (`Game.app/Contents/Frameworks/Helper.app/...`) and siblings of the main executable
/// in `Contents/MacOS`, such as a launcher's crash handler.
fn launch(pid: libc::pid_t, exe: &Path, at: SystemTime) -> Option<LaunchEvent> {
    let path = enclosing_app(exe)?;
    let bundle = BundleInfo::read(&path).ok()?;
    if exe != bundle.executable || bundle.background_only {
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

    const XPCPROXY: &str = "/usr/libexec/xpcproxy";
    const CHESS: &str = "/System/Applications/Chess.app/Contents/MacOS/Chess";
    const CALCULATOR: &str = "/System/Applications/Calculator.app/Contents/MacOS/Calculator";

    /// Scans over a fake process table, starting at `start` with nothing seen.
    struct Scans {
        seen: Procs,
        start: Instant,
        reads: usize,
    }

    impl Scans {
        fn new() -> Self {
            Self {
                seen: Procs::new(),
                start: Instant::now(),
                reads: 0,
            }
        }

        /// Scan at `ms` after start with `procs` running (`None`: path unreadable) and return
        /// `(pid, bundle id)` of each launch reported.
        fn at(
            &mut self,
            ms: u64,
            procs: &[(libc::pid_t, Option<&str>)],
        ) -> Vec<(libc::pid_t, String)> {
            let now = self.start + Duration::from_millis(ms);
            let pids = procs.iter().map(|&(pid, _)| pid).collect();
            let read = |pid| {
                self.reads += 1;
                let exe = procs.iter().find(|&&(p, _)| p == pid)?.1?;
                Some(PathBuf::from(exe))
            };
            update(&mut self.seen, pids, now, read)
                .into_iter()
                .filter_map(|(pid, exe)| launch(pid, &exe, SystemTime::now()))
                .map(|e| (e.pid, e.bundle_id.unwrap_or_default()))
                .collect()
        }
    }

    fn chess(pid: libc::pid_t) -> Vec<(libc::pid_t, String)> {
        vec![(pid, "com.apple.Chess".to_owned())]
    }

    #[test]
    fn xpcproxy_exec_into_app_reports_once() {
        let mut scans = Scans::new();
        assert_eq!(scans.at(0, &[]), []);
        assert_eq!(scans.at(100, &[(7, Some(XPCPROXY))]), []);
        assert_eq!(scans.at(200, &[(7, Some(CHESS))]), chess(7));
        assert_eq!(scans.at(300, &[(7, Some(CHESS))]), []);
        assert_eq!(scans.at(5000, &[(7, Some(CHESS))]), []);
    }

    #[test]
    fn app_running_at_baseline_is_not_reported() {
        let mut scans = Scans::new();
        scans.at(0, &[(7, Some(CHESS))]); // the baseline, which watch() discards
        assert_eq!(scans.at(100, &[(7, Some(CHESS))]), []);
        assert_eq!(scans.at(5000, &[(7, Some(CHESS))]), []);
    }

    #[test]
    fn helper_inside_a_bundle_is_not_reported() {
        let helper = "/System/Applications/Chess.app/Contents/Resources/sjeng.ChessEngine";
        let mut scans = Scans::new();
        assert_eq!(scans.at(0, &[(8, Some(helper))]), []);
    }

    #[test]
    fn sibling_of_the_main_executable_is_not_reported() {
        let photos = "/System/Applications/Photos.app/Contents/MacOS/Photos";
        let relauncher = "/System/Applications/Photos.app/Contents/MacOS/PhotosRelauncher";
        let mut scans = Scans::new();
        assert_eq!(scans.at(0, &[(8, Some(relauncher))]), []);
        let photos_launch = vec![(9, "com.apple.Photos".to_owned())];
        assert_eq!(
            scans.at(100, &[(8, Some(relauncher)), (9, Some(photos))]),
            photos_launch
        );
    }

    #[test]
    fn executable_named_unlike_the_bundle_is_matched_by_cf_bundle_executable() {
        let root = std::env::temp_dir().join(format!("elastic-runner-{}", std::process::id()));
        let bundle = root.join("Game.app");
        std::fs::create_dir_all(bundle.join("Contents/MacOS")).unwrap();
        let mut info = plist::Dictionary::new();
        info.insert("CFBundleIdentifier".into(), "test.game".into());
        info.insert("CFBundleExecutable".into(), "Runner".into());
        plist::Value::Dictionary(info)
            .to_file_xml(bundle.join("Contents/Info.plist"))
            .unwrap();
        let runner = bundle.join("Contents/MacOS/Runner");
        let named_like_bundle = bundle.join("Contents/MacOS/Game");
        let mut scans = Scans::new();
        let named = scans.at(0, &[(8, Some(named_like_bundle.to_str().unwrap()))]);
        let main = scans.at(100, &[(9, Some(runner.to_str().unwrap()))]);
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(named, []);
        assert_eq!(main, vec![(9, "test.game".to_owned())]);
    }

    #[test]
    fn unreadable_path_is_retried() {
        let mut scans = Scans::new();
        assert_eq!(scans.at(0, &[(7, None)]), []);
        assert_eq!(scans.at(5000, &[(7, Some(CHESS))]), chess(7));
    }

    #[test]
    fn path_is_not_reread_after_the_exec_window() {
        let mut scans = Scans::new();
        scans.at(0, &[(7, Some(CALCULATOR))]);
        scans.at(1900, &[(7, Some(CALCULATOR))]);
        assert_eq!(scans.reads, 2);
        assert_eq!(scans.at(2000, &[(7, Some(CHESS))]), []);
        assert_eq!(scans.reads, 2);
    }

    #[test]
    fn exited_pid_seen_again_is_new() {
        let mut scans = Scans::new();
        scans.at(0, &[(7, Some(CALCULATOR))]);
        scans.at(100, &[]);
        assert_eq!(scans.at(5000, &[(7, Some(CHESS))]), chess(7));
    }
}
