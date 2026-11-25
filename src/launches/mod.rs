//! Notice when an app launches, so the runtime can shrink during a game's load instead of
//! after memory pressure hits.
//!
//! # Mechanism
//!
//! We poll `proc_listpids` every 100 ms, read each pid's executable path, and resolve each new or
//! changed path to its enclosing `.app`.
//!
//! The alternative, `NSWorkspaceDidLaunchApplicationNotification`, was tried first. It works
//! from a bare CLI on macOS 26 and arrives about 150 ms after `open`, at ~0 CPU. But AppKit
//! delivers it only on the process's main thread, and only while that thread runs its run loop
//! (registering from a worker thread and spinning a worker run loop receives nothing). That
//! would make every consumer, including `cargo test`, hand its main thread to this module.
//! Polling measured 58 to 127 ms from `open` to event (release build, 5 launches) and has no
//! threading contract. Reading every pid's path each scan costs about 4% of one core (release
//! build, ~665 processes, two 30 s runs); reading only new pids cost 0.3% but missed launches
//! caught mid-exec (see `watcher::launches`).
//!
//! # What counts as a game
//!
//! The bundle's `LSApplicationCategoryType`. Many Steam and Windows-port games declare none,
//! so they are reported with `is_game: false`. [`classify`] is the one place to add an
//! override, e.g. a user list of bundle ids or paths read from a config file.

mod bundle;
mod sys;
mod watcher;

use std::{
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Serialize, Serializer};

pub use bundle::{AppCategory, BundleInfo, enclosing_app};
pub use watcher::{Watcher, watch};

/// One application launch.
#[derive(Clone, Debug, Serialize)]
pub struct LaunchEvent {
    /// When we received the notification, as seconds since the Unix epoch in JSON.
    #[serde(serialize_with = "unix_seconds")]
    pub at: SystemTime,
    pub pid: i32,
    pub bundle_id: Option<String>,
    pub name: String,
    pub path: PathBuf,
    pub category: Option<AppCategory>,
    pub is_game: bool,
}

/// Decide whether a launch is a game. Today that is the declared category alone.
pub fn classify(category: Option<&AppCategory>) -> bool {
    category.is_some_and(AppCategory::is_game)
}

fn unix_seconds<S: Serializer>(at: &SystemTime, s: S) -> Result<S::Ok, S::Error> {
    let secs = at
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64();
    s.serialize_f64(secs)
}
