//! Poll the process list and report the foreground apps that start and stop running.

use std::{
    collections::HashMap,
    io,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use serde::{Serialize, Serializer};

use super::{AppCategory, BundleInfo, enclosing_app, sys};

/// Time between process list scans. Apps take seconds to load, so this is the latency we pay.
/// A quit is seen within one interval too: an exited pid leaves the list about 1 ms after exit.
const POLL_INTERVAL: Duration = Duration::from_millis(100);

/// How long after a pid first appears we keep re-reading its path. launchd's `xpcproxy` execs
/// the app about 40 ms after spawn, so this is a wide margin. Older pids keep their recorded
/// path, which misses a pid reused for another app between two scans; pids climb to 99999
/// before wrapping, so that doesn't happen within one interval.
const EXEC_WINDOW: Duration = Duration::from_secs(2);

/// A foreground app's identity, resolved once from its bundle when its pid execs it.
#[derive(Clone, Debug, Serialize)]
pub struct App {
    pub pid: i32,
    pub bundle_id: Option<String>,
    pub name: String,
    pub path: PathBuf,
    pub category: Option<AppCategory>,
    pub is_game: bool,
}

/// An app starting or stopping. `at` is when a scan saw it, as seconds since the Unix epoch in
/// JSON.
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "event", rename_all = "lowercase")]
pub enum AppEvent {
    Launch {
        #[serde(serialize_with = "unix_seconds")]
        at: SystemTime,
        #[serde(flatten)]
        app: App,
    },
    Quit {
        #[serde(serialize_with = "unix_seconds")]
        at: SystemTime,
        #[serde(flatten)]
        app: App,
    },
}

/// Sent whenever the set of running foreground apps changes, and once at start with the baseline.
#[derive(Clone, Debug)]
pub struct AppsChanged {
    pub at: SystemTime,
    /// Launches and quits since the last message. Empty in the baseline message.
    pub events: Vec<AppEvent>,
    /// Every foreground app running now, the baseline's apps included, by pid.
    pub running: Vec<App>,
}

/// Which apps count as games: the declared category, plus bundle ids the user names. Many Steam
/// and Windows-port games declare no category.
#[derive(Clone, Debug, Default)]
pub struct GameRules {
    pub extra: Vec<String>,
}

impl GameRules {
    fn is_game(&self, category: Option<&AppCategory>, bundle_id: Option<&str>) -> bool {
        category.is_some_and(AppCategory::is_game)
            || bundle_id.is_some_and(|id| self.extra.iter().any(|extra| extra == id))
    }
}

pub(crate) fn unix_seconds<S: Serializer>(at: &SystemTime, s: S) -> Result<S::Ok, S::Error> {
    let secs = at
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64();
    s.serialize_f64(secs)
}

/// Handle to the watcher thread. Dropping it stops the thread.
pub struct Watcher {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

/// Start watching. `on_change` runs on the watcher thread, first with the baseline (the apps
/// already running, no events), then on each launch or quit. The thread ends, dropping
/// `on_change`, if the process list can't be read.
///
/// The first scan completes before this returns, so an app launched afterwards is seen.
pub fn watch(
    rules: GameRules,
    mut on_change: impl FnMut(AppsChanged) + Send + 'static,
) -> io::Result<Watcher> {
    let mut seen = Procs::new();
    let at = SystemTime::now();
    update(
        &mut seen,
        sys::list_pids()?,
        Instant::now(),
        read_path,
        |pid, exe| app(pid, exe, &rules, || parent(pid)),
        sys::is_registered_app,
        at,
    );
    let baseline = AppsChanged {
        at,
        events: Vec::new(),
        running: running(&seen),
    };
    let stop = Arc::new(AtomicBool::new(false));
    let thread = thread::Builder::new()
        .name("launch-watcher".into())
        .spawn({
            let stop = Arc::clone(&stop);
            move || {
                on_change(baseline);
                while !stop.load(Ordering::Relaxed) {
                    thread::sleep(POLL_INTERVAL);
                    let Ok(pids) = sys::list_pids() else { return };
                    let at = SystemTime::now();
                    let events = update(
                        &mut seen,
                        pids,
                        Instant::now(),
                        read_path,
                        |pid, exe| app(pid, exe, &rules, || parent(pid)),
                        sys::is_registered_app,
                        at,
                    );
                    if !events.is_empty() {
                        on_change(AppsChanged {
                            at,
                            events,
                            running: running(&seen),
                        });
                    }
                }
            }
        })?;
    Ok(Watcher {
        stop,
        thread: Some(thread),
    })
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
    role: Role,
}

/// What a pid running `exe` is to the watcher.
enum Role {
    /// Not the main executable of a foreground app's bundle.
    Other,
    /// A bundle's main executable that LaunchServices has not registered as a regular app. Not
    /// reported. Rechecked on every scan for as long as it runs, since an app registers when it
    /// checks in, which took 3.9 s for a cold Blender exec'd directly; a command-line tool such as
    /// `python3` re-execing into `Python.app` never does.
    ///
    /// Also a binary a bundle's script ran whose parent runs from the same bundle, while neither
    /// is registered; see [`settle`].
    Unregistered(Candidate),
    /// A foreground app, reported when it launches and quits.
    App(App),
}

/// A process that may be its bundle's launch.
#[derive(Clone)]
struct Candidate {
    app: App,
    /// The parent pid, if the bundle's main executable is a `#!` script and the parent runs from
    /// the same bundle's `Contents/`.
    under: Option<libc::pid_t>,
}

/// Running processes by pid. A pid whose path can't be read (it exited, or isn't ours to
/// inspect) is left out, so the next scan tries it again.
type Procs = HashMap<libc::pid_t, Proc>;

fn read_path(pid: libc::pid_t) -> Option<PathBuf> {
    sys::pid_path(pid).ok()
}

/// The pid and executable of `pid`'s parent.
fn parent(pid: libc::pid_t) -> Option<(libc::pid_t, PathBuf)> {
    let ppid = sys::parent_pid(pid)?;
    Some((ppid, read_path(ppid)?))
}

fn running(seen: &Procs) -> Vec<App> {
    let mut apps: Vec<App> = seen
        .values()
        .filter_map(|proc| match &proc.role {
            Role::App(app) => Some(app.clone()),
            Role::Other | Role::Unregistered(_) => None,
        })
        .collect();
    apps.sort_unstable_by_key(|app| app.pid);
    apps
}

/// Update `seen` to the running `pids` at `now` and return the launches and quits, stamped `at`.
/// Quits of pids that left the list come first, then each pid in order: the quit of an app it
/// stopped being, then the launch of the app it became. `read` is called only for pids first
/// seen within [`EXEC_WINDOW`]; `resolve` for each new or changed path. A resolved candidate is
/// settled by [`settle`] on each scan until it is a launch or a helper, with no time limit.
/// Beyond new or changed paths, `registered` is called only for those held-back pids, so a scan
/// costs one or two lookups (about 2 µs each) per held-back pid still running.
///
/// Comparing paths, not just pids, matters because launchd starts an app as `xpcproxy` and
/// then execs the app's executable in the same pid about 40 ms later. A scan that lands in
/// that window sees the pid before it is the app.
fn update(
    seen: &mut Procs,
    mut pids: Vec<libc::pid_t>,
    now: Instant,
    mut read: impl FnMut(libc::pid_t) -> Option<PathBuf>,
    mut resolve: impl FnMut(libc::pid_t, &Path) -> Option<Candidate>,
    mut registered: impl FnMut(libc::pid_t) -> bool,
    at: SystemTime,
) -> Vec<AppEvent> {
    pids.sort_unstable();
    let mut gone: Vec<(libc::pid_t, App)> = Vec::new();
    seen.retain(|&pid, proc| {
        let alive = pids.binary_search(&pid).is_ok();
        if !alive && let Role::App(app) = std::mem::replace(&mut proc.role, Role::Other) {
            gone.push((pid, app));
        }
        alive
    });
    gone.sort_unstable_by_key(|&(pid, _)| pid);
    let mut events: Vec<AppEvent> = gone
        .into_iter()
        .map(|(_, app)| AppEvent::Quit { at, app })
        .collect();
    for pid in pids {
        let first_seen = match seen.get_mut(&pid) {
            Some(proc) if now - proc.first_seen >= EXEC_WINDOW => {
                events.extend(promote(proc, pid, &mut registered, at));
                continue;
            }
            Some(proc) => proc.first_seen,
            None => now,
        };
        let Some(exe) = read(pid) else { continue };
        if let Some(proc) = seen.get_mut(&pid)
            && proc.exe == exe
        {
            events.extend(promote(proc, pid, &mut registered, at));
            continue;
        }
        if let Some(Proc {
            role: Role::App(app),
            ..
        }) = seen.remove(&pid)
        {
            events.push(AppEvent::Quit { at, app });
        }
        let role = resolve(pid, &exe).map_or(Role::Other, |c| settle(c, pid, &mut registered));
        if let Role::App(app) = &role {
            events.push(AppEvent::Launch {
                at,
                app: app.clone(),
            });
        }
        seen.insert(
            pid,
            Proc {
                exe,
                first_seen,
                role,
            },
        );
    }
    events
}

/// The launch of the app `proc` holds back, if [`settle`] now makes it one.
fn promote(
    proc: &mut Proc,
    pid: libc::pid_t,
    mut registered: impl FnMut(libc::pid_t) -> bool,
    at: SystemTime,
) -> Option<AppEvent> {
    let Role::Unregistered(candidate) = &proc.role else {
        return None;
    };
    proc.role = settle(candidate.clone(), pid, &mut registered);
    let Role::App(app) = &proc.role else {
        return None;
    };
    Some(AppEvent::Launch {
        at,
        app: app.clone(),
    })
}

/// What `candidate` at `pid` is now. A helper if LaunchServices registered the parent it runs
/// under, since that parent is the bundle's app. Otherwise the launch once `pid` is registered:
/// a parent that never registers, such as a native launcher between the script and the game,
/// or one that exits, leaves the decision to `pid`.
fn settle(
    candidate: Candidate,
    pid: libc::pid_t,
    registered: &mut impl FnMut(libc::pid_t) -> bool,
) -> Role {
    if candidate.under.is_some_and(&mut *registered) {
        Role::Other
    } else if registered(pid) {
        Role::App(candidate.app)
    } else {
        Role::Unregistered(candidate)
    }
}

/// The app `pid` is running at `exe`, if `exe` is the main executable of a foreground app.
/// `parent` reads the pid and executable of `pid`'s parent, which matters only for a binary a
/// script ran; see [`Candidate::under`].
///
/// Every other executable in the bundle is skipped, so one launch is one event: nested helper
/// apps (`Game.app/Contents/Frameworks/Helper.app/...`) and siblings of the main executable
/// in `Contents/MacOS`, such as a launcher's crash handler.
fn app(
    pid: libc::pid_t,
    exe: &Path,
    rules: &GameRules,
    parent: impl FnOnce() -> Option<(libc::pid_t, PathBuf)>,
) -> Option<Candidate> {
    let path = enclosing_app(exe)?;
    let bundle = BundleInfo::read(&path).ok()?;
    if bundle.background_only {
        return None;
    }
    let under = match runs_main_executable(exe, &path, &bundle.executable)? {
        Runs::Main => None,
        Runs::FromScript => parent()
            .filter(|(_, exe)| in_contents(exe, &path))
            .map(|(ppid, _)| ppid),
    };
    let name = bundle
        .name
        .or_else(|| Some(path.file_stem()?.to_string_lossy().into_owned()))?;
    let app = App {
        pid,
        is_game: rules.is_game(bundle.category.as_ref(), bundle.bundle_id.as_deref()),
        bundle_id: bundle.bundle_id,
        name,
        path,
        category: bundle.category,
    };
    Some(Candidate { app, under })
}

/// How a process runs its bundle's main executable.
enum Runs {
    /// It is the main executable.
    Main,
    /// The main executable is a `#!` script, and this is a binary from the bundle that it ran.
    FromScript,
}

/// How a process at `exe` runs what launching the bundle at `bundle` runs, if it does.
///
/// The kernel reports the file it executed, which is not always `main` as spelled in
/// `Info.plist`. If `main` is a symlink, it reports the target. `CFBundleExecutable` may differ
/// in case from the file on case-insensitive APFS. Both are the same file, so compare inodes.
///
/// If `main` is a `#!` script, the process is the interpreter until the script execs the real
/// binary, which can be any file in the bundle. Accept any executable in `Contents/` outside a
/// nested `.app`. A helper the game spawns from the bundle, such as a `crash_handler` next to
/// it, is accepted too; [`settle`] tells the two apart by their parents. A script launcher that
/// starts two unrelated binaries reports two launches.
fn runs_main_executable(exe: &Path, bundle: &Path, main: &Path) -> Option<Runs> {
    use std::{fs, io::Read, os::unix::fs::MetadataExt};
    let inode = |p: &Path| fs::metadata(p).ok().map(|m| (m.dev(), m.ino()));
    let main_inode = inode(main);
    if main_inode.is_some() && inode(exe) == main_inode {
        return Some(Runs::Main);
    }
    let mut magic = [0u8; 2];
    fs::File::open(main)
        .and_then(|mut f| f.read_exact(&mut magic))
        .ok()?;
    (&magic == b"#!" && in_contents(exe, bundle)).then_some(Runs::FromScript)
}

/// Whether `exe` is in the `Contents/` of the bundle at `bundle`, outside a nested `.app`.
fn in_contents(exe: &Path, bundle: &Path) -> bool {
    let (Ok(exe), Ok(bundle)) = (std::fs::canonicalize(exe), std::fs::canonicalize(bundle)) else {
        return false;
    };
    exe.strip_prefix(bundle.join("Contents"))
        .is_ok_and(|inner| {
            !inner
                .ancestors()
                .any(|p| p.extension().is_some_and(|e| e == "app"))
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
        /// Pids LaunchServices has not registered. Every other pid is registered.
        unregistered: Vec<libc::pid_t>,
        /// `(pid, parent pid)` pairs. A pid not listed has no readable parent.
        parents: Vec<(libc::pid_t, libc::pid_t)>,
    }

    impl Scans {
        fn new() -> Self {
            Self {
                seen: Procs::new(),
                start: Instant::now(),
                reads: 0,
                unregistered: Vec::new(),
                parents: Vec::new(),
            }
        }

        /// Scan at `ms` after start with `procs` running (`None`: path unreadable) and return
        /// the events as `(kind, pid, bundle id)`.
        fn events(
            &mut self,
            ms: u64,
            procs: &[(libc::pid_t, Option<&str>)],
        ) -> Vec<(&'static str, libc::pid_t, String)> {
            let now = self.start + Duration::from_millis(ms);
            let pids = procs.iter().map(|&(pid, _)| pid).collect();
            let read = |pid| {
                self.reads += 1;
                let exe = procs.iter().find(|&&(p, _)| p == pid)?.1?;
                Some(PathBuf::from(exe))
            };
            let rules = GameRules::default();
            let parents = &self.parents;
            let resolve = |pid, exe: &Path| {
                let parent = || {
                    let &(_, ppid) = parents.iter().find(|&&(p, _)| p == pid)?;
                    let exe = procs.iter().find(|&&(p, _)| p == ppid)?.1?;
                    Some((ppid, PathBuf::from(exe)))
                };
                app(pid, exe, &rules, parent)
            };
            let unregistered = &self.unregistered;
            let registered = |pid| !unregistered.contains(&pid);
            let at = SystemTime::now();
            update(&mut self.seen, pids, now, read, resolve, registered, at)
                .into_iter()
                .map(|event| match event {
                    AppEvent::Launch { app, .. } => ("launch", app),
                    AppEvent::Quit { app, .. } => ("quit", app),
                })
                .map(|(kind, app)| (kind, app.pid, app.bundle_id.unwrap_or_default()))
                .collect()
        }

        /// Like [`Scans::events`], keeping only launches.
        fn at(
            &mut self,
            ms: u64,
            procs: &[(libc::pid_t, Option<&str>)],
        ) -> Vec<(libc::pid_t, String)> {
            let launches = self.events(ms, procs).into_iter();
            launches
                .filter(|e| e.0 == "launch")
                .map(|(_, pid, id)| (pid, id))
                .collect()
        }

        /// Pids and bundle ids of the apps running now.
        fn running(&self) -> Vec<(libc::pid_t, String)> {
            running(&self.seen)
                .into_iter()
                .map(|app| (app.pid, app.bundle_id.unwrap_or_default()))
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
        std::fs::write(&runner, "binary").unwrap();
        std::fs::write(&named_like_bundle, "binary").unwrap();
        let mut scans = Scans::new();
        let named = scans.at(0, &[(8, Some(named_like_bundle.to_str().unwrap()))]);
        let main = scans.at(100, &[(9, Some(runner.to_str().unwrap()))]);
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(named, []);
        assert_eq!(main, vec![(9, "test.game".to_owned())]);
    }

    /// `Game.app` in a fresh temp dir, its main executable named `main` in `Info.plist`.
    /// Remove `.parent()` when done.
    fn game_bundle(test: &str, main: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("elastic-{test}-{}", std::process::id()));
        let bundle = root.join("Game.app");
        std::fs::create_dir_all(bundle.join("Contents/MacOS")).unwrap();
        std::fs::create_dir_all(bundle.join("Contents/Resources")).unwrap();
        let mut info = plist::Dictionary::new();
        info.insert("CFBundleIdentifier".into(), "test.game".into());
        info.insert("CFBundleExecutable".into(), main.into());
        plist::Value::Dictionary(info)
            .to_file_xml(bundle.join("Contents/Info.plist"))
            .unwrap();
        bundle
    }

    fn launches(exe: &Path) -> Vec<(libc::pid_t, String)> {
        Scans::new().at(0, &[(9, Some(exe.to_str().unwrap()))])
    }

    #[test]
    fn symlinked_main_executable_matches_its_target() {
        let bundle = game_bundle("symlink", "Game");
        let real = bundle.join("Contents/Resources/real");
        std::fs::write(&real, "binary").unwrap();
        std::os::unix::fs::symlink("../Resources/real", bundle.join("Contents/MacOS/Game"))
            .unwrap();
        let found = launches(&real);
        std::fs::remove_dir_all(bundle.parent().unwrap()).unwrap();
        assert_eq!(found, vec![(9, "test.game".to_owned())]);
    }

    #[test]
    fn main_executable_differing_in_case_matches() {
        let bundle = game_bundle("case", "game");
        let on_disk = bundle.join("Contents/MacOS/Game");
        std::fs::write(&on_disk, "binary").unwrap();
        let case_insensitive = bundle.join("Contents/MacOS/game").exists();
        let found = launches(&on_disk);
        std::fs::remove_dir_all(bundle.parent().unwrap()).unwrap();
        if case_insensitive {
            assert_eq!(found, vec![(9, "test.game".to_owned())]);
        } else {
            assert_eq!(found, []);
        }
    }

    #[test]
    fn binary_execed_by_a_script_main_executable_matches() {
        let bundle = game_bundle("script", "Game");
        std::fs::write(bundle.join("Contents/MacOS/Game"), "#!/bin/sh\nexec ...\n").unwrap();
        let real = bundle.join("Contents/Resources/real");
        std::fs::write(&real, "binary").unwrap();
        let nested = bundle.join("Contents/Helpers/H.app/Contents/MacOS/H");
        std::fs::create_dir_all(nested.parent().unwrap()).unwrap();
        std::fs::write(&nested, "binary").unwrap();
        let found = launches(&bundle.join("Contents/MacOS/../Resources/real"));
        let helper = launches(&nested);
        std::fs::remove_dir_all(bundle.parent().unwrap()).unwrap();
        assert_eq!(found, vec![(9, "test.game".to_owned())]);
        assert_eq!(helper, []);
    }

    /// `Game.app` whose `#!` main executable runs `Contents/Resources/game`, which ships a
    /// `crash_handler` next to it. Returns the bundle, the game and the helper.
    fn script_bundle_with_helper(test: &str) -> (PathBuf, String, String) {
        let bundle = game_bundle(test, "Game");
        std::fs::write(bundle.join("Contents/MacOS/Game"), "#!/bin/sh\nexec ...\n").unwrap();
        let game = bundle.join("Contents/Resources/game");
        let helper = bundle.join("Contents/Resources/crash_handler");
        std::fs::write(&game, "binary").unwrap();
        std::fs::write(&helper, "binary").unwrap();
        let path = |p: PathBuf| p.to_str().unwrap().to_owned();
        (bundle, path(game), path(helper))
    }

    #[test]
    fn helper_spawned_by_a_script_launched_game_is_not_a_second_launch() {
        let (bundle, game, helper) = script_bundle_with_helper("script-helper");
        let (game, helper) = ((9, Some(game.as_str())), (10, Some(helper.as_str())));
        let mut scans = Scans::new();
        scans.parents = vec![(9, 1), (10, 9)];
        let events = [
            scans.events(0, &[(1, Some("/sbin/launchd")), game]),
            scans.events(100, &[(1, Some("/sbin/launchd")), game, helper]),
            scans.events(200, &[(1, Some("/sbin/launchd")), game]),
            scans.events(300, &[(1, Some("/sbin/launchd"))]),
        ];
        std::fs::remove_dir_all(bundle.parent().unwrap()).unwrap();
        let id = || "test.game".to_owned();
        assert_eq!(
            events,
            [
                vec![("launch", 9, id())],
                vec![],
                vec![],
                vec![("quit", 9, id())]
            ]
        );
    }

    #[test]
    fn helper_spawned_before_a_script_launched_game_registers_is_not_a_second_launch() {
        let (bundle, game, helper) = script_bundle_with_helper("script-helper-early");
        let (game, helper) = ((9, Some(game.as_str())), (10, Some(helper.as_str())));
        let mut scans = Scans::new();
        scans.parents = vec![(9, 1), (10, 9)];
        scans.unregistered = vec![9, 10];
        let early = [scans.events(0, &[]), scans.events(100, &[game, helper])];
        scans.unregistered.clear();
        let late = [scans.events(3000, &[game, helper]), scans.events(3100, &[])];
        std::fs::remove_dir_all(bundle.parent().unwrap()).unwrap();
        let id = || "test.game".to_owned();
        assert_eq!(early, [vec![], vec![]]);
        assert_eq!(late, [vec![("launch", 9, id())], vec![("quit", 9, id())]]);
    }

    #[test]
    fn binary_run_by_a_script_main_executable_without_exec_matches() {
        let (bundle, game, _) = script_bundle_with_helper("script-no-exec");
        let mut scans = Scans::new();
        scans.parents = vec![(8, 1), (9, 8)];
        let found = scans.at(0, &[(8, Some("/bin/sh")), (9, Some(game.as_str()))]);
        std::fs::remove_dir_all(bundle.parent().unwrap()).unwrap();
        assert_eq!(found, vec![(9, "test.game".to_owned())]);
    }

    /// A script runs `launcher` from the bundle, and `launcher` runs the game without `exec`.
    /// Returns the bundle and the `/bin/sh`, launcher and game processes as pids 8, 9 and 10.
    #[allow(clippy::type_complexity)]
    fn bundled_launcher(test: &str) -> (PathBuf, [(libc::pid_t, Option<String>); 3]) {
        let (bundle, game, _) = script_bundle_with_helper(test);
        let launcher = bundle.join("Contents/Resources/launcher");
        std::fs::write(&launcher, "binary").unwrap();
        let launcher = launcher.to_str().unwrap().to_owned();
        let procs = [
            (8, Some("/bin/sh".to_owned())),
            (9, Some(launcher)),
            (10, Some(game)),
        ];
        (bundle, procs)
    }

    #[test]
    fn game_run_by_an_unregistered_bundled_launcher_is_the_launch() {
        let (bundle, procs) = bundled_launcher("launcher-unregistered");
        let [sh, launcher, game] = procs.each_ref().map(|(p, e)| (*p, e.as_deref()));
        let mut scans = Scans::new();
        scans.parents = vec![(8, 1), (9, 8), (10, 9)];
        scans.unregistered = vec![8, 9];
        let events = [
            scans.events(0, &[]),
            scans.events(100, &[sh, launcher]),
            scans.events(200, &[sh, launcher, game]),
            scans.events(300, &[sh, game]),
            scans.events(400, &[]),
        ];
        std::fs::remove_dir_all(bundle.parent().unwrap()).unwrap();
        let id = || "test.game".to_owned();
        assert_eq!(
            events,
            [
                vec![],
                vec![],
                vec![("launch", 10, id())],
                vec![],
                vec![("quit", 10, id())]
            ]
        );
    }

    #[test]
    fn game_registering_after_its_bundled_launcher_exits_is_the_launch() {
        let (bundle, procs) = bundled_launcher("launcher-exits");
        let [sh, launcher, game] = procs.each_ref().map(|(p, e)| (*p, e.as_deref()));
        let mut scans = Scans::new();
        scans.parents = vec![(8, 1), (9, 8), (10, 9)];
        scans.unregistered = vec![8, 9, 10];
        let early = [
            scans.events(0, &[]),
            scans.events(100, &[sh, launcher, game]),
            scans.events(200, &[game]),
        ];
        scans.unregistered = vec![8, 9];
        let late = scans.events(5000, &[game]);
        std::fs::remove_dir_all(bundle.parent().unwrap()).unwrap();
        assert_eq!(early, [vec![], vec![], vec![]]);
        assert_eq!(late, [("launch", 10, "test.game".to_owned())]);
    }

    #[test]
    fn game_outliving_its_registered_bundled_launcher_quits_when_the_game_exits() {
        let (bundle, procs) = bundled_launcher("launcher-registered-exits");
        let [sh, launcher, game] = procs.each_ref().map(|(p, e)| (*p, e.as_deref()));
        let mut scans = Scans::new();
        scans.parents = vec![(8, 1), (9, 8), (10, 9)];
        scans.unregistered = vec![8];
        let events = [
            scans.events(0, &[]),
            scans.events(100, &[sh, launcher]),
            scans.events(200, &[sh, launcher, game]),
            scans.events(300, &[game]),
        ];
        let running = scans.running();
        let quit = scans.events(5000, &[]);
        std::fs::remove_dir_all(bundle.parent().unwrap()).unwrap();
        let id = || "test.game".to_owned();
        assert_eq!(events, [vec![], vec![("launch", 9, id())], vec![], vec![]]);
        assert_eq!(running, [(9, id())]);
        assert_eq!(quit, [("quit", 9, id())]);
    }

    #[test]
    fn unreadable_path_is_retried() {
        let mut scans = Scans::new();
        assert_eq!(scans.at(0, &[(7, None)]), []);
        assert_eq!(scans.at(5000, &[(7, Some(CHESS))]), chess(7));
    }

    #[test]
    fn unregistered_pid_is_reported_once_it_registers_within_the_exec_window() {
        let mut scans = Scans::new();
        scans.unregistered = vec![7];
        assert_eq!(scans.events(0, &[(7, Some(CHESS))]), []);
        assert_eq!(scans.running(), []);
        assert_eq!(scans.events(100, &[(7, Some(CHESS))]), []);
        scans.unregistered.clear();
        assert_eq!(scans.at(200, &[(7, Some(CHESS))]), chess(7));
        assert_eq!(scans.running(), chess(7));
        assert_eq!(scans.at(300, &[(7, Some(CHESS))]), []);
        let quit = scans.events(400, &[]);
        assert_eq!(quit, [("quit", 7, "com.apple.Chess".to_owned())]);
    }

    #[test]
    fn pid_never_registered_is_never_reported() {
        let mut scans = Scans::new();
        scans.unregistered = vec![7];
        assert_eq!(scans.events(0, &[(7, Some(CHESS))]), []);
        assert_eq!(scans.events(1900, &[(7, Some(CHESS))]), []);
        assert_eq!(scans.events(600_000, &[(7, Some(CHESS))]), []);
        assert_eq!(scans.running(), []);
        assert_eq!(scans.events(600_100, &[]), []);
    }

    #[test]
    fn pid_registered_long_after_the_exec_window_is_reported_without_rereading_its_path() {
        let mut scans = Scans::new();
        scans.unregistered = vec![7];
        scans.events(0, &[(7, Some(CHESS))]);
        assert_eq!(scans.events(2000, &[(7, Some(CHESS))]), []);
        let reads = scans.reads;
        scans.unregistered.clear();
        assert_eq!(scans.at(60_000, &[(7, Some(CHESS))]), chess(7));
        assert_eq!(scans.reads, reads);
        assert_eq!(scans.running(), chess(7));
        assert_eq!(scans.at(60_100, &[(7, Some(CHESS))]), []);
        let quit = scans.events(60_200, &[]);
        assert_eq!(quit, [("quit", 7, "com.apple.Chess".to_owned())]);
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

    #[test]
    fn quit_is_reported_once() {
        let mut scans = Scans::new();
        scans.events(0, &[]);
        scans.events(100, &[(7, Some(CHESS))]);
        assert_eq!(scans.running(), chess(7));
        assert_eq!(
            scans.events(200, &[]),
            [("quit", 7, "com.apple.Chess".to_owned())]
        );
        assert_eq!(scans.running(), []);
        assert_eq!(scans.events(300, &[]), []);
    }

    #[test]
    fn quit_of_a_non_app_pid_is_not_reported() {
        let mut scans = Scans::new();
        scans.events(0, &[(7, Some(XPCPROXY))]);
        assert_eq!(scans.events(100, &[]), []);
    }

    #[test]
    fn baseline_apps_are_running_but_not_launches_and_quit_when_they_exit() {
        let mut scans = Scans::new();
        scans.at(0, &[(7, Some(CHESS))]);
        assert_eq!(scans.running(), chess(7));
        assert_eq!(scans.events(100, &[(7, Some(CHESS))]), []);
        assert_eq!(
            scans.events(200, &[]),
            [("quit", 7, "com.apple.Chess".to_owned())]
        );
    }

    #[test]
    fn pid_reused_by_another_app_reports_a_quit_then_a_launch() {
        let calculator = "com.apple.calculator".to_owned();
        let mut scans = Scans::new();
        scans.events(0, &[(7, Some(CHESS))]);
        assert_eq!(
            scans.events(100, &[(7, Some(CALCULATOR))]),
            [
                ("quit", 7, "com.apple.Chess".to_owned()),
                ("launch", 7, calculator.clone())
            ]
        );
        assert_eq!(scans.running(), [(7, calculator)]);
    }

    #[test]
    fn pid_reused_after_a_scan_without_it_reports_a_quit_then_a_launch() {
        let mut scans = Scans::new();
        scans.events(0, &[(7, Some(CHESS))]);
        let events = scans.events(100, &[]);
        assert_eq!(events, [("quit", 7, "com.apple.Chess".to_owned())]);
        let events = scans.events(5000, &[(7, Some(CALCULATOR))]);
        assert_eq!(events, [("launch", 7, "com.apple.calculator".to_owned())]);
    }

    #[test]
    fn extra_bundle_ids_make_a_game() {
        let exe = Path::new(CALCULATOR);
        assert!(
            !app(1, exe, &GameRules::default(), || None)
                .unwrap()
                .app
                .is_game
        );
        let rules = GameRules {
            extra: vec!["com.apple.calculator".into()],
        };
        assert!(app(1, exe, &rules, || None).unwrap().app.is_game);
    }

    #[test]
    fn events_serialize_with_a_tag_and_flat_app_fields() {
        let app = app(7, Path::new(CHESS), &GameRules::default(), || None)
            .unwrap()
            .app;
        let event = AppEvent::Quit {
            at: UNIX_EPOCH + Duration::from_millis(1500),
            app,
        };
        let json: serde_json::Value = serde_json::to_value(&event).unwrap();
        assert_eq!(json["event"], "quit");
        assert_eq!(json["at"], 1.5);
        assert_eq!(json["pid"], 7);
        assert_eq!(json["is_game"], true);
    }
}
