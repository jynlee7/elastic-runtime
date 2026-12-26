//! Notice when an app launches or quits, so the runtime can shrink during a game's load instead of
//! after memory pressure hits.
//!
//! # Mechanism
//!
//! We poll `proc_listpids` every 100 ms, read the executable path of each pid first seen in the
//! last 2 s, and resolve each new or changed path to its enclosing `.app`.
//!
//! The alternative, `NSWorkspaceDidLaunchApplicationNotification`, was tried first. It works
//! from a bare CLI on macOS 26 and arrives about 150 ms after `open`, at ~0 CPU. But AppKit
//! delivers it only on the process's main thread, and only while that thread runs its run loop
//! (registering from a worker thread and spinning a worker run loop receives nothing). That
//! would make every consumer, including `cargo test`, hand its main thread to this module.
//! Polling measured 58 to 127 ms from `open` to event (release build, 5 launches) and has no
//! threading contract. It costs about 0.27% of one core once running (release build, ~620
//! processes, 0.08 s of CPU per 30 s in 3 runs, the same as reading only new pids). The first 2 s
//! cost 0.1 s more, re-reading every baseline pid. Reading every pid's path on every scan cost
//! about 5% (see `watcher::update`).
//!
//! A bundle's main executable is reported only once LaunchServices has registered its pid as a
//! regular app (`NSRunningApplication(processIdentifier:)`, a plain query with none of the
//! notification's threading contract). `python3` re-execs into `Python.app`'s main executable
//! and never registers, so a script is not an app launch. Registration can lag the exec by
//! seconds for an app exec'd directly (not through `open` or the Dock), so an unregistered pid
//! is rechecked until it registers or exits: on every scan for its first 10 s, then once a
//! second. A pid registered with a non-regular activation policy, such as `storeuid`, costs a
//! round trip to launchservicesd per check, so it is rechecked once a second from the start.
//!
//! LaunchServices registers an app as regular before the app's code runs, so an app that calls
//! `setActivationPolicy(.accessory)` at start reads as regular for 13 to 290 ms first. A regular
//! pid therefore counts once it has finished launching (`isFinishedLaunching`), or after it has
//! read as regular on every scan for 500 ms, for a process that never finishes.
//!
//! # What counts as a game
//!
//! The bundle's `LSApplicationCategoryType`. Many Steam and Windows-port games declare none,
//! so they are reported with `is_game: false` unless [`GameRules::extra`] names their bundle id.
//!
//! A Windows program under Wine (CrossOver, Whisky, Game Porting Toolkit) runs as Wine's loader
//! binary, which belongs to no app bundle. The watcher reads the program from the loader's
//! `argv[0]`, which Wine rewrites to the program's path, and reports each `.exe` as a game with
//! no bundle id, except Wine's own: `start.exe` and the programs under `C:\windows\`.
//!
//! # Quits
//!
//! The same scan sees an app's pid leave the list, so a quit is reported within one poll
//! interval of the exit, and every message carries the full set of running apps.
//!
//! Launches and quits are per bundle, not per pid. A bundle launches when its first registered
//! process appears and quits when its last one exits. A script-launched game can run a launcher,
//! the game and a crash handler from one bundle, in any parent order and with any of them
//! outliving the others, and still report one launch and one quit.

mod bundle;
pub(crate) mod sys;
mod watcher;

pub use bundle::{AppCategory, BundleInfo, enclosing_apps};
pub(crate) use watcher::unix_seconds;
pub use watcher::{App, AppEvent, AppsChanged, GameRules, Watcher, watch};
