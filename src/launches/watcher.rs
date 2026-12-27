//! Poll the process list and report the foreground apps that start and stop running.

use std::{
    collections::{HashMap, hash_map::Entry},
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

use super::{
    AppCategory, BundleInfo, enclosing_apps,
    sys::{self, Registration},
};

/// Time between process list scans. Apps take seconds to load, so this is the latency we pay.
/// A quit is seen within one interval too: an exited pid leaves the list about 1 ms after exit.
const POLL_INTERVAL: Duration = Duration::from_millis(100);

/// How long after a pid first appears we keep re-reading its path. launchd's `xpcproxy` execs
/// the app about 40 ms after spawn, so this is a wide margin. Older pids keep their recorded
/// path, which misses a pid reused for another app between two scans; pids climb to 99999
/// before wrapping, so that doesn't happen within one interval.
const EXEC_WINDOW: Duration = Duration::from_secs(2);

/// How long after a pid first appears we check it on every scan, while LaunchServices has not
/// registered it. An app exec'd directly registers when it checks in, which took 3.9 s for a cold
/// Blender, so one that registers within this window is reported at the next scan.
const REGISTER_WINDOW: Duration = Duration::from_secs(10);

/// How often we recheck a held-back pid otherwise, which bounds how late we report an app that
/// registers after [`REGISTER_WINDOW`], or turns regular after registering as not regular.
///
/// Checking every held-back pid on every scan cost about 0.25 s of the watcher's CPU and 0.15 s
/// of launchservicesd's per 30 s (4 not-regular pids, such as `storeuid` and
/// `UserNotificationCenter`, and 25 `python3` processes). Each check of a registered pid is a
/// round trip to launchservicesd, about 200 µs of the watcher's CPU.
const HELD_BACK_RECHECK: Duration = Duration::from_secs(1);

/// How long a pid must stay regular while it has not finished launching before we report it.
/// LaunchServices registers an app as regular before its code runs, and an app that turns itself
/// accessory at start stayed regular for 13 to 290 ms of that (14 launches through `open` and
/// direct exec). An app finishing its launch is reported at once, so this delays only one that
/// is slow to finish, or never does, such as a process that does not run `NSApplication`.
const LAUNCHING_SETTLE: Duration = Duration::from_millis(500);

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
    let mut seen = Seen::default();
    let at = SystemTime::now();
    update(
        &mut seen,
        sys::list_pids()?,
        Instant::now(),
        read_exe,
        |pid, exe| app(pid, exe, &rules),
        sys::registration,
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
                        read_exe,
                        |pid, exe| app(pid, exe, &rules),
                        sys::registration,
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

/// What a pid runs.
#[derive(Debug, PartialEq, Eq)]
enum Exe {
    /// A Mac executable, by the path the kernel reports.
    Mac(PathBuf),
    /// A Windows program run by Wine's loader, by the image path Wine wrote over `argv[0]`, such
    /// as `C:\Games\Game.exe`. Every Windows process under Wine has the loader as its executable.
    Windows(String),
}

/// What we know about a running pid.
struct Proc {
    exe: Exe,
    first_seen: Instant,
    role: Role,
}

/// What a pid running `exe` is to the watcher.
enum Role {
    /// Not the main executable of a foreground app's bundle.
    Other,
    /// A bundle's main executable that LaunchServices has not registered as a regular app. Not
    /// reported. Rechecked from `next_check` on, for as long as it runs: on every scan while it
    /// is unregistered and within [`REGISTER_WINDOW`], since an app exec'd directly registers
    /// when it checks in (a command-line tool such as `python3` re-execing into `Python.app`
    /// never does), and every [`HELD_BACK_RECHECK`] after that or once it is registered as not
    /// regular. A pid that is regular but still launching is checked on every scan, and
    /// `launching_since` is when that run of readings began.
    HeldBack {
        app: App,
        next_check: Instant,
        launching_since: Option<Instant>,
    },
    /// A registered process of a foreground app's bundle. The bundle's launch and quit are
    /// reported from these; see [`by_bundle`].
    App(App),
}

/// Running processes by pid. A pid whose path can't be read (it exited, or isn't ours to
/// inspect) is left out, so the next scan tries it again.
type Procs = HashMap<libc::pid_t, Proc>;

/// Running foreground apps by bundle path: the app reported at launch, and how many of the
/// bundle's pids are [`Role::App`] now.
type Apps = HashMap<PathBuf, (App, usize)>;

#[derive(Default)]
struct Seen {
    procs: Procs,
    apps: Apps,
}

fn read_exe(pid: libc::pid_t) -> Option<Exe> {
    exe(sys::pid_path(pid).ok()?, || sys::argv0(pid).ok())
}

/// What a process at `path` runs, given a way to read its `argv[0]`. `None` for a Wine loader
/// that has not yet written its Windows program over `argv[0]`, so the next scan reads it again:
/// the first Windows process of a prefix kept the loader's path there for over 0.5 s while Wine
/// started its services.
fn exe(path: PathBuf, argv0: impl FnOnce() -> Option<String>) -> Option<Exe> {
    let is_loader = |p: &Path| {
        p.file_name().is_some_and(|name| {
            ["wine", "wine64", "wine-preloader", "wine64-preloader"]
                .iter()
                .any(|loader| name == *loader)
        })
    };
    if !is_loader(&path) {
        return Some(Exe::Mac(path));
    }
    let image = argv0()?;
    (!is_loader(Path::new(&image))).then_some(Exe::Windows(image))
}

fn running(seen: &Seen) -> Vec<App> {
    let mut apps: Vec<App> = seen.apps.values().map(|(app, _)| app.clone()).collect();
    apps.sort_unstable_by_key(|app| app.pid);
    apps
}

/// Update `seen` to the running `pids` at `now` and return the launches and quits of bundles,
/// stamped `at`, as [`by_bundle`] folds them from the pids' changes. Quits of pids that left the
/// list come first, then each pid in order: the quit of an app it stopped being, then the launch
/// of the app it became. `read` is called only for pids first seen within [`EXEC_WINDOW`];
/// `resolve` for each new or changed Mac executable. A resolved app's pid counts once
/// `registration` says LaunchServices registered it as a regular app, as [`promote`] decides,
/// checked until it does, with no time limit: on each scan while it is unregistered and within
/// [`REGISTER_WINDOW`] of first being seen, or regular and launching, and every
/// [`HELD_BACK_RECHECK`] otherwise, and at once when a counted pid of its bundle quits.
/// Beyond new or changed paths, `registration` is called only for those held-back pids. A
/// Windows program counts at once, as [`windows_app`] resolves it: Wine registers no app with
/// LaunchServices to wait for.
///
/// Comparing paths, not just pids, matters because launchd starts an app as `xpcproxy` and
/// then execs the app's executable in the same pid about 40 ms later. A scan that lands in
/// that window sees the pid before it is the app.
fn update(
    Seen { procs: seen, apps }: &mut Seen,
    mut pids: Vec<libc::pid_t>,
    now: Instant,
    mut read: impl FnMut(libc::pid_t) -> Option<Exe>,
    mut resolve: impl FnMut(libc::pid_t, &Path) -> Option<App>,
    mut registration: impl FnMut(libc::pid_t) -> Registration,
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
                events.extend(promote(proc, pid, &mut registration, apps, now, at));
                continue;
            }
            Some(proc) => proc.first_seen,
            None => now,
        };
        let Some(exe) = read(pid) else { continue };
        if let Some(proc) = seen.get_mut(&pid)
            && proc.exe == exe
        {
            events.extend(promote(proc, pid, &mut registration, apps, now, at));
            continue;
        }
        if let Some(Proc {
            role: Role::App(app),
            ..
        }) = seen.remove(&pid)
        {
            events.push(AppEvent::Quit { at, app });
        }
        let role = match &exe {
            Exe::Mac(path) => match resolve(pid, path) {
                None => Role::Other,
                Some(app) => Role::HeldBack {
                    app,
                    next_check: now,
                    launching_since: None,
                },
            },
            Exe::Windows(image) => match windows_app(pid, image) {
                None => Role::Other,
                Some(app) => {
                    events.push(AppEvent::Launch {
                        at,
                        app: app.clone(),
                    });
                    Role::App(app)
                }
            },
        };
        let mut proc = Proc {
            exe,
            first_seen,
            role,
        };
        events.extend(promote(&mut proc, pid, &mut registration, apps, now, at));
        seen.insert(pid, proc);
    }
    // A held-back pid waiting for its next check may be the game a launcher handed off to, so
    // check it now when a counted pid of its bundle quits. Otherwise the bundle would quit and
    // launch again up to a [`HELD_BACK_RECHECK`] later while the game kept running.
    let quit: Vec<PathBuf> = events
        .iter()
        .filter_map(|event| match event {
            AppEvent::Quit { app, .. } => Some(app.path.clone()),
            AppEvent::Launch { .. } => None,
        })
        .collect();
    if !quit.is_empty() {
        let mut waiting: Vec<(libc::pid_t, &mut Proc)> = seen
            .iter_mut()
            .filter_map(|(&pid, proc)| match &proc.role {
                Role::HeldBack { app, .. } if quit.contains(&app.path) => Some((pid, proc)),
                _ => None,
            })
            .collect();
        waiting.sort_unstable_by_key(|&(pid, _)| pid);
        for (pid, proc) in waiting {
            if let Role::HeldBack { next_check, .. } = &mut proc.role {
                *next_check = now;
            }
            events.extend(promote(proc, pid, &mut registration, apps, now, at));
        }
    }
    by_bundle(apps, events, at)
}

/// Fold the launches and quits of pids into those of the bundles they run, updating `apps`. A
/// bundle launches when its first registered pid appears and quits when its last one exits, so
/// a launcher that exits while its game runs, or a crash handler the game spawns, is not a
/// launch or quit of its own. Which process started which does not matter. The app reported is
/// the first pid's, at launch and at quit. Quits come before launches.
fn by_bundle(apps: &mut Apps, events: Vec<AppEvent>, at: SystemTime) -> Vec<AppEvent> {
    // Each bundle a pid changed in, and whether it was running before this scan.
    let mut touched: Vec<(PathBuf, bool)> = Vec::new();
    for event in events {
        let (AppEvent::Launch { app, .. } | AppEvent::Quit { app, .. }) = &event;
        if !touched.iter().any(|(path, _)| *path == app.path) {
            touched.push((app.path.clone(), apps.contains_key(&app.path)));
        }
        match event {
            AppEvent::Launch { app, .. } => apps.entry(app.path.clone()).or_insert((app, 0)).1 += 1,
            AppEvent::Quit { app, .. } => {
                if let Entry::Occupied(mut running) = apps.entry(app.path) {
                    running.get_mut().1 -= 1;
                }
            }
        }
    }
    let (mut quits, mut launches) = (Vec::new(), Vec::new());
    for (path, was_running) in touched {
        let Entry::Occupied(running) = apps.entry(path) else {
            continue;
        };
        match (was_running, running.get().1) {
            (true, 0) => quits.push(AppEvent::Quit {
                at,
                app: running.remove().0,
            }),
            (false, 0) => {
                running.remove();
            }
            (false, _) => launches.push(AppEvent::Launch {
                at,
                app: running.get().0.clone(),
            }),
            (true, _) => {}
        }
    }
    quits.extend(launches);
    quits
}

/// The launch of the app `proc` holds back, if its check is due at `now` and LaunchServices has
/// now registered `pid` as a regular app that finished launching, or has read it as regular and
/// launching for [`LAUNCHING_SETTLE`].
///
/// A launching pid counts at once when its bundle is already running in `apps`. That reports no
/// launch, and it keeps the bundle running when a launcher exits while its game is still
/// launching. Checking the game only on the scan the launcher quits is not enough: LaunchServices
/// read such a game as unregistered for about 10 ms as its launcher exited.
fn promote(
    proc: &mut Proc,
    pid: libc::pid_t,
    registration: impl FnOnce(libc::pid_t) -> Registration,
    apps: &Apps,
    now: Instant,
    at: SystemTime,
) -> Option<AppEvent> {
    let Role::HeldBack {
        app,
        next_check,
        launching_since,
    } = &mut proc.role
    else {
        return None;
    };
    if now < *next_check {
        return None;
    }
    match registration(pid) {
        Registration::Regular => {}
        Registration::Launching => {
            let since = *launching_since.get_or_insert(now);
            if !apps.contains_key(&app.path) && now - since < LAUNCHING_SETTLE {
                return None;
            }
        }
        registration => {
            *launching_since = None;
            if registration == Registration::NotRegular || now - proc.first_seen >= REGISTER_WINDOW
            {
                *next_check = now + HELD_BACK_RECHECK;
            }
            return None;
        }
    }
    let app = app.clone();
    proc.role = Role::App(app.clone());
    Some(AppEvent::Launch { at, app })
}

/// The app `pid` is running at `exe`, if `exe` is the main executable of a foreground app.
///
/// The app is the innermost enclosing bundle that `exe` is the main executable of, so a game
/// nested inside a launcher's bundle is reported as itself. Every other executable is skipped:
/// background-only helper apps (`Game.app/Contents/Frameworks/Helper.app/...`) and siblings of
/// the main executable in `Contents/MacOS`, such as a launcher's crash handler.
fn app(pid: libc::pid_t, exe: &Path, rules: &GameRules) -> Option<App> {
    let (path, bundle) = enclosing_apps(exe).find_map(|path| {
        let bundle = BundleInfo::read(path).ok()?;
        let runs = !bundle.background_only && runs_main_executable(exe, path, &bundle.executable);
        runs.then(|| (path.to_path_buf(), bundle))
    })?;
    let name = bundle
        .name
        .or_else(|| Some(path.file_stem()?.to_string_lossy().into_owned()))?;
    Some(App {
        pid,
        is_game: rules.is_game(bundle.category.as_ref(), bundle.bundle_id.as_deref()),
        bundle_id: bundle.bundle_id,
        name,
        path,
        category: bundle.category,
    })
}

/// The app a Windows program at `image` under Wine is, named for its `.exe` and keyed by `image`,
/// so its processes are one launch. For a program another Windows program starts, Wine writes its
/// Windows path (`C:\Games\Game.exe`); for the program a shell command names, the path as typed,
/// which can be a Unix one. `None` for Wine's own programs: those under `C:\windows\` or, by
/// Unix path, under a prefix's `drive_c/windows/`, and `start.exe`, which runs a command such as
/// `wine cmd`. A Windows program on a Mac is almost always a game, and one that is not still
/// claims memory the runtime wants back, so every other one is a game.
fn windows_app(pid: libc::pid_t, image: &str) -> Option<App> {
    let file = image.rsplit(['/', '\\']).next()?;
    let (stem, ext) = file.rsplit_once('.')?;
    let lower = image.to_ascii_lowercase();
    let own = lower.starts_with(r"c:\windows\")
        || lower.contains("/drive_c/windows/")
        || stem.eq_ignore_ascii_case("start");
    if stem.is_empty() || !ext.eq_ignore_ascii_case("exe") || own {
        return None;
    }
    Some(App {
        pid,
        bundle_id: None,
        name: stem.to_owned(),
        path: PathBuf::from(image),
        category: None,
        is_game: true,
    })
}

/// Whether a process at `exe` is what launching the bundle at `bundle` runs.
///
/// The kernel reports the file it executed, which is not always `main` as spelled in
/// `Info.plist`. If `main` is a symlink, it reports the target. `CFBundleExecutable` may differ
/// in case from the file on case-insensitive APFS. Both are the same file, so compare inodes.
///
/// If `main` is a `#!` script, the process is the interpreter until the script execs the real
/// binary, which can be any file in the bundle. Accept any executable in `Contents/` outside a
/// nested `.app`. The game, a launcher in front of it, and a helper it spawns all match, and
/// [`by_bundle`] reports them as one launch.
fn runs_main_executable(exe: &Path, bundle: &Path, main: &Path) -> bool {
    use std::{fs, io::Read, os::unix::fs::MetadataExt};
    let inode = |p: &Path| fs::metadata(p).ok().map(|m| (m.dev(), m.ino()));
    let main_inode = inode(main);
    if main_inode.is_some() && inode(exe) == main_inode {
        return true;
    }
    let mut magic = [0u8; 2];
    let is_script = fs::File::open(main).and_then(|mut f| f.read_exact(&mut magic));
    if is_script.is_err() || &magic != b"#!" {
        return false;
    }
    let (Ok(exe), Ok(bundle)) = (fs::canonicalize(exe), fs::canonicalize(bundle)) else {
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
        seen: Seen,
        start: Instant,
        reads: usize,
        /// Calls to the registration lookup.
        lookups: usize,
        /// Pids LaunchServices has not registered.
        unregistered: Vec<libc::pid_t>,
        /// Pids registered with a non-regular activation policy.
        not_regular: Vec<libc::pid_t>,
        /// Pids registered as regular that have not finished launching. Every other pid is
        /// regular and finished launching.
        launching: Vec<libc::pid_t>,
        /// `argv[0]` by pid, for pids running a Wine loader.
        argv0: Vec<(libc::pid_t, &'static str)>,
    }

    impl Scans {
        fn new() -> Self {
            Self {
                seen: Seen::default(),
                start: Instant::now(),
                reads: 0,
                lookups: 0,
                unregistered: Vec::new(),
                not_regular: Vec::new(),
                launching: Vec::new(),
                argv0: Vec::new(),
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
            let argv0 = &self.argv0;
            let read = |pid| {
                self.reads += 1;
                let path = procs.iter().find(|&&(p, _)| p == pid)?.1?;
                let argv0 = || Some(argv0.iter().find(|&&(p, _)| p == pid)?.1.to_owned());
                exe(PathBuf::from(path), argv0)
            };
            let rules = GameRules::default();
            let resolve = |pid, exe: &Path| app(pid, exe, &rules);
            let (unregistered, not_regular) = (&self.unregistered, &self.not_regular);
            let launching = &self.launching;
            let lookups = &mut self.lookups;
            let registration = |pid| {
                *lookups += 1;
                if unregistered.contains(&pid) {
                    Registration::None
                } else if not_regular.contains(&pid) {
                    Registration::NotRegular
                } else if launching.contains(&pid) {
                    Registration::Launching
                } else {
                    Registration::Regular
                }
            };
            let at = SystemTime::now();
            update(&mut self.seen, pids, now, read, resolve, registration, at)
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

    /// League of Legends' layout: the game is its own app inside the launcher's bundle, and the
    /// launcher's main executable is another nested app.
    #[test]
    fn game_nested_inside_a_launcher_bundle_is_reported() {
        let root = std::env::temp_dir().join(format!("elastic-nested-{}", std::process::id()));
        let launcher = root.join("Launcher.app");
        let game = launcher.join("Contents/LoL/Game/Game.app");
        std::fs::create_dir_all(game.join("Contents/MacOS")).unwrap();
        let write_info = |bundle: &Path, entries: &[(&str, &str)]| {
            let info = entries
                .iter()
                .map(|&(k, v)| (k.to_owned(), plist::Value::from(v)));
            plist::Value::Dictionary(info.collect())
                .to_file_xml(bundle.join("Contents/Info.plist"))
                .unwrap();
        };
        write_info(
            &launcher,
            &[
                ("CFBundleIdentifier", "test.launcher"),
                ("CFBundleExecutable", "LoL/Client.app/Contents/MacOS/Client"),
            ],
        );
        write_info(
            &game,
            &[
                ("CFBundleIdentifier", "test.game"),
                ("CFBundleExecutable", "Game"),
                ("LSApplicationCategoryType", "public.app-category.games"),
                ("LSUIElement", "0"),
            ],
        );
        let exe = game.join("Contents/MacOS/Game");
        std::fs::write(&exe, "binary").unwrap();
        let found = launches(&exe);
        let resolved = app(9, &exe, &GameRules::default());
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(found, vec![(9, "test.game".to_owned())]);
        let resolved = resolved.expect("the nested game resolves");
        assert!(resolved.is_game);
        assert_eq!(resolved.path, game);
    }

    /// A helper app that is its bundle's main executable, so only `LSUIElement` keeps it from
    /// being reported as an app nested inside the game.
    #[test]
    fn background_only_helper_app_nested_inside_a_game_is_not_reported() {
        let bundle = game_bundle("bg-helper", "Game");
        let helper = bundle.join("Contents/Frameworks/Helper.app");
        std::fs::create_dir_all(helper.join("Contents/MacOS")).unwrap();
        let mut info = plist::Dictionary::new();
        info.insert("CFBundleIdentifier".into(), "test.game.helper".into());
        info.insert("CFBundleExecutable".into(), "Helper".into());
        info.insert("LSUIElement".into(), true.into());
        plist::Value::Dictionary(info)
            .to_file_xml(helper.join("Contents/Info.plist"))
            .unwrap();
        let exe = helper.join("Contents/MacOS/Helper");
        std::fs::write(&exe, "binary").unwrap();
        let found = launches(&exe);
        std::fs::remove_dir_all(bundle.parent().unwrap()).unwrap();
        assert_eq!(found, []);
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
    fn launcher_exiting_in_the_scan_its_game_registers_is_one_launch() {
        let (bundle, procs) = bundled_launcher("launcher-handoff");
        let [_, launcher, game] = procs.each_ref().map(|(p, e)| (*p, e.as_deref()));
        let mut scans = Scans::new();
        scans.unregistered = vec![10];
        let early = [scans.events(0, &[]), scans.events(100, &[launcher, game])];
        scans.unregistered.clear();
        let handoff = scans.events(200, &[game]);
        let quit = scans.events(300, &[]);
        std::fs::remove_dir_all(bundle.parent().unwrap()).unwrap();
        let id = || "test.game".to_owned();
        assert_eq!(early, [vec![], vec![("launch", 9, id())]]);
        assert_eq!(handoff, []);
        assert_eq!(quit, [("quit", 9, id())]);
    }

    #[test]
    fn launcher_exiting_while_its_game_waits_for_its_next_check_is_one_launch() {
        let (bundle, procs) = bundled_launcher("launcher-handoff-held-back");
        let [_, launcher, game] = procs.each_ref().map(|(p, e)| (*p, e.as_deref()));
        let mut scans = Scans::new();
        scans.not_regular = vec![10];
        let early = [
            scans.events(0, &[]),
            scans.events(100, &[launcher]),
            scans.events(200, &[launcher, game]),
        ];
        scans.not_regular.clear();
        let handoff = [scans.events(300, &[game]), scans.events(1300, &[game])];
        let quit = scans.events(1400, &[]);
        std::fs::remove_dir_all(bundle.parent().unwrap()).unwrap();
        let id = || "test.game".to_owned();
        assert_eq!(early, [vec![], vec![("launch", 9, id())], vec![]]);
        assert_eq!(handoff, [vec![], vec![]]);
        assert_eq!(quit, [("quit", 9, id())]);
    }

    #[test]
    fn app_turning_accessory_before_it_finishes_launching_is_never_reported() {
        let mut scans = Scans::new();
        scans.launching = vec![7];
        let early = [
            scans.events(0, &[]),
            scans.events(100, &[(7, Some(CHESS))]),
            scans.events(200, &[(7, Some(CHESS))]),
            scans.events(400, &[(7, Some(CHESS))]),
        ];
        scans.launching.clear();
        scans.not_regular = vec![7];
        let late = [
            scans.events(500, &[(7, Some(CHESS))]),
            scans.events(5000, &[(7, Some(CHESS))]),
            scans.events(5100, &[]),
        ];
        assert_eq!(early, [vec![], vec![], vec![], vec![]]);
        assert_eq!(late, [vec![], vec![], vec![]]);
        assert_eq!(scans.running(), []);
    }

    #[test]
    fn regular_app_is_reported_when_it_finishes_launching() {
        let mut scans = Scans::new();
        scans.launching = vec![7];
        scans.events(0, &[]);
        assert_eq!(scans.at(100, &[(7, Some(CHESS))]), []);
        scans.launching.clear();
        assert_eq!(scans.at(200, &[(7, Some(CHESS))]), chess(7));
    }

    #[test]
    fn regular_app_that_never_finishes_launching_is_reported_after_the_settle_time() {
        let mut scans = Scans::new();
        scans.launching = vec![7];
        scans.events(0, &[]);
        let launched = (100..=1000)
            .step_by(100)
            .find(|&ms| !scans.at(ms, &[(7, Some(CHESS))]).is_empty());
        assert_eq!(launched, Some(600));
        assert_eq!(scans.running(), chess(7));
    }

    #[test]
    fn regular_readings_interrupted_by_an_unregistered_one_restart_the_settle_time() {
        let mut scans = Scans::new();
        scans.launching = vec![7];
        scans.events(0, &[]);
        for ms in (100..=400).step_by(100) {
            assert_eq!(scans.at(ms, &[(7, Some(CHESS))]), []);
        }
        scans.launching.clear();
        scans.unregistered = vec![7];
        assert_eq!(scans.at(500, &[(7, Some(CHESS))]), []);
        scans.unregistered.clear();
        scans.launching = vec![7];
        for ms in (600..=1000).step_by(100) {
            assert_eq!(scans.at(ms, &[(7, Some(CHESS))]), []);
        }
        assert_eq!(scans.at(1100, &[(7, Some(CHESS))]), chess(7));
    }

    #[test]
    fn regular_readings_interrupted_by_an_accessory_one_restart_the_settle_time() {
        let mut scans = Scans::new();
        scans.launching = vec![7];
        scans.events(0, &[]);
        for ms in (100..=400).step_by(100) {
            assert_eq!(scans.at(ms, &[(7, Some(CHESS))]), []);
        }
        scans.launching.clear();
        scans.not_regular = vec![7];
        assert_eq!(scans.at(500, &[(7, Some(CHESS))]), []);
        scans.not_regular.clear();
        scans.launching = vec![7];
        for ms in (600..=1900).step_by(100) {
            assert_eq!(scans.at(ms, &[(7, Some(CHESS))]), []);
        }
        assert_eq!(scans.at(2000, &[(7, Some(CHESS))]), chess(7));
    }

    #[test]
    fn launcher_exiting_while_its_game_is_still_launching_is_one_launch() {
        let (bundle, procs) = bundled_launcher("launcher-handoff-launching");
        let [_, launcher, game] = procs.each_ref().map(|(p, e)| (*p, e.as_deref()));
        let mut scans = Scans::new();
        scans.unregistered = vec![10];
        let early = [scans.events(0, &[]), scans.events(100, &[launcher, game])];
        scans.unregistered.clear();
        scans.launching = vec![10];
        let handoff = [scans.events(200, &[game]), scans.events(1000, &[game])];
        let quit = scans.events(1100, &[]);
        std::fs::remove_dir_all(bundle.parent().unwrap()).unwrap();
        let id = || "test.game".to_owned();
        assert_eq!(early, [vec![], vec![("launch", 9, id())]]);
        assert_eq!(handoff, [vec![], vec![]]);
        assert_eq!(quit, [("quit", 9, id())]);
    }

    /// LaunchServices read a launching game as unregistered for about 10 ms right as its launcher
    /// exited, in a run through `open`.
    #[test]
    fn launching_game_read_as_unregistered_as_its_launcher_exits_is_one_launch() {
        let (bundle, procs) = bundled_launcher("launcher-handoff-unregistered");
        let [_, launcher, game] = procs.each_ref().map(|(p, e)| (*p, e.as_deref()));
        let mut scans = Scans::new();
        scans.launching = vec![10];
        scans.events(0, &[]);
        let early = [100, 200].map(|ms| scans.events(ms, &[launcher, game]));
        scans.unregistered = vec![10];
        let mut handoff = vec![scans.events(300, &[game])];
        scans.unregistered.clear();
        handoff.extend(
            (400..=1200)
                .step_by(100)
                .map(|ms| scans.events(ms, &[game])),
        );
        let quit = scans.events(1300, &[]);
        std::fs::remove_dir_all(bundle.parent().unwrap()).unwrap();
        let id = || "test.game".to_owned();
        assert_eq!(early, [vec![("launch", 9, id())], vec![]]);
        assert_eq!(handoff.concat(), []);
        assert_eq!(quit, [("quit", 9, id())]);
    }

    #[test]
    fn two_copies_of_one_bundle_are_one_launch_until_both_quit() {
        let mut scans = Scans::new();
        scans.events(0, &[]);
        assert_eq!(scans.at(100, &[(7, Some(CHESS))]), chess(7));
        assert_eq!(scans.at(200, &[(7, Some(CHESS)), (8, Some(CHESS))]), []);
        assert_eq!(scans.events(300, &[(8, Some(CHESS))]), []);
        assert_eq!(scans.running(), chess(7));
        let quit = scans.events(400, &[]);
        assert_eq!(quit, [("quit", 7, "com.apple.Chess".to_owned())]);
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
    fn unregistered_pid_is_checked_on_every_scan_then_once_a_second() {
        let mut scans = Scans::new();
        scans.unregistered = vec![7];
        for ms in (0..10_000).step_by(100) {
            assert_eq!(scans.events(ms, &[(7, Some(CHESS))]), []);
        }
        assert_eq!(scans.lookups, 100);
        for ms in (10_000..20_000).step_by(100) {
            assert_eq!(scans.events(ms, &[(7, Some(CHESS))]), []);
        }
        assert_eq!(scans.lookups, 110);
    }

    #[test]
    fn pid_registering_after_the_register_window_is_reported_within_a_second() {
        let mut scans = Scans::new();
        scans.unregistered = vec![7];
        for ms in (0..=30_000).step_by(100) {
            scans.events(ms, &[(7, Some(CHESS))]);
        }
        scans.unregistered.clear();
        let launched = (30_100..=31_000)
            .step_by(100)
            .find(|&ms| !scans.at(ms, &[(7, Some(CHESS))]).is_empty());
        assert!(
            launched.is_some_and(|ms| ms - 30_000 <= 1000),
            "{launched:?}"
        );
    }

    #[test]
    fn not_regular_pid_is_checked_once_a_second() {
        let mut scans = Scans::new();
        scans.not_regular = vec![7];
        for ms in (0..=10_000).step_by(100) {
            assert_eq!(scans.events(ms, &[(7, Some(CHESS))]), []);
        }
        assert_eq!(scans.lookups, 11);
        assert_eq!(scans.running(), []);
    }

    #[test]
    fn not_regular_pid_turning_regular_is_reported_within_a_second() {
        let mut scans = Scans::new();
        scans.not_regular = vec![7];
        for ms in (0..=5000).step_by(100) {
            scans.events(ms, &[(7, Some(CHESS))]);
        }
        scans.not_regular.clear();
        let launched = (5100..=6000)
            .step_by(100)
            .find(|&ms| !scans.at(ms, &[(7, Some(CHESS))]).is_empty());
        assert!(launched.is_some_and(|ms| ms - 5000 <= 1000), "{launched:?}");
        assert_eq!(scans.running(), chess(7));
    }

    #[test]
    fn pid_registering_as_not_regular_after_the_exec_window_is_checked_once_a_second() {
        let mut scans = Scans::new();
        scans.unregistered = vec![7];
        scans.events(0, &[(7, Some(CHESS))]);
        scans.events(3000, &[(7, Some(CHESS))]);
        scans.unregistered.clear();
        scans.not_regular = vec![7];
        let lookups = scans.lookups;
        for ms in (3100..=5000).step_by(100) {
            assert_eq!(scans.events(ms, &[(7, Some(CHESS))]), []);
        }
        assert_eq!(scans.lookups - lookups, 2);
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

    const WINE: &str = "/Wine/lib/wine/x86_64-unix/wine";

    #[test]
    fn each_windows_program_under_wine_is_one_game_launch_and_quit() {
        let mut scans = Scans::new();
        scans.at(0, &[]);
        let wine = [8, 9, 10, 11, 12].map(|pid| (pid, Some(WINE)));
        scans.argv0 = vec![
            (8, WINE),
            (9, r"C:\windows\system32\services.exe"),
            (10, "start.exe"),
            (11, r"C:\Games\Game.exe"),
            (12, r"C:\Games\Game.exe"),
        ];
        assert_eq!(scans.at(100, &wine), [(11, String::new())]);
        let apps = |scans: &Scans| -> Vec<(libc::pid_t, String, PathBuf, bool)> {
            let apps = running(&scans.seen).into_iter();
            apps.map(|app| (app.pid, app.name, app.path, app.is_game))
                .collect()
        };
        let game = (11, "Game".to_owned(), r"C:\Games\Game.exe".into(), true);
        assert_eq!(apps(&scans), std::slice::from_ref(&game));
        // Wine writes the program over the loader's `argv[0]` late, even past the exec window.
        scans.argv0[0].1 = "/Users/me/Games/TOOL.EXE";
        assert_eq!(scans.at(5000, &wine), [(8, String::new())]);
        let tool = (
            8,
            "TOOL".to_owned(),
            "/Users/me/Games/TOOL.EXE".into(),
            true,
        );
        assert_eq!(apps(&scans), [tool, game.clone()]);
        assert_eq!(scans.events(5100, &wine[1..]), [("quit", 8, String::new())]);
        assert_eq!(scans.events(5200, &wine[1..4]), []);
        assert_eq!(apps(&scans), [game]);
        assert_eq!(
            scans.events(5300, &wine[1..3]),
            [("quit", 11, String::new())]
        );
        assert_eq!(scans.lookups, 0);
    }

    #[test]
    fn a_wine_system_program_started_by_its_unix_path_is_no_launch() {
        let mut scans = Scans::new();
        scans.at(0, &[]);
        let wine = [8, 9].map(|pid| (pid, Some(WINE)));
        scans.argv0 = vec![
            (8, "/Users/me/.wine/drive_c/windows/system32/notepad.exe"),
            (9, "/Users/me/.wine/Drive_C/Windows/explorer.exe"),
        ];
        assert_eq!(scans.at(100, &wine), []);
        assert_eq!(scans.at(5000, &wine), []);
    }

    #[test]
    fn extra_bundle_ids_make_a_game() {
        let exe = Path::new(CALCULATOR);
        assert!(!app(1, exe, &GameRules::default()).unwrap().is_game);
        let rules = GameRules {
            extra: vec!["com.apple.calculator".into()],
        };
        assert!(app(1, exe, &rules).unwrap().is_game);
    }

    #[test]
    fn events_serialize_with_a_tag_and_flat_app_fields() {
        let app = app(7, Path::new(CHESS), &GameRules::default()).unwrap();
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
