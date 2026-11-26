//! What the runtime writes: the state the stage 5 menu shows, and the `--events` file.

use std::{
    fs::File,
    io::{self, Write},
    path::Path,
    time::SystemTime,
};

use serde::Serialize;

use super::super::Cause;
use crate::{
    launches::{AppEvent, unix_seconds},
    stats::{Bytes, PressureLevel},
};

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RuntimeState {
    pub seq: u64,
    #[serde(serialize_with = "unix_seconds")]
    pub at: SystemTime,
    pub budget: Bytes,
    pub full: Bytes,
    pub floor: Bytes,
    pub charged: Bytes,
    pub pinned: Bytes,
    pub footprint: Bytes,
    pub pressure: PressureLevel,
    pub paused: bool,
    pub games: Vec<String>,
    pub last_resize: Option<ResizeRecord>,
    pub warming: bool,
}

impl RuntimeState {
    /// Whether anything but `seq` and `at` differs.
    pub fn differs(&self, other: &Self) -> bool {
        let same_stamp = Self {
            seq: other.seq,
            at: other.at,
            ..self.clone()
        };
        same_stamp != *other
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ResizeRecord {
    /// When the control thread called `set_budget`. The call returned at `at + took_ms`.
    #[serde(serialize_with = "unix_seconds")]
    pub at: SystemTime,
    pub from: Bytes,
    pub to: Bytes,
    pub cause: Cause,
    pub took_ms: u64,
    pub met_deadline: bool,
    pub still_pinned: Bytes,
}

/// The hold client's counters since start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct HoldStats {
    pub passes: u64,
    pub hits: u64,
    pub misses: u64,
    pub hash_mismatches: u64,
    /// Every other `get` error, `Pinned` included.
    pub get_errors: u64,
    /// `TooLarge` refusals of a tensor that fit the budget when the pass chose it, because a
    /// shrink landed before its `get`. Not in `get_errors`: a `TooLarge` at a steady budget is.
    pub too_large_after_shrink: u64,
    /// The size of every tensor whose `get` found it not resident.
    pub reread: Bytes,
}

#[derive(Serialize)]
#[serde(tag = "line", rename_all = "lowercase")]
pub enum EventLine<'a> {
    /// A changed [`RuntimeState`]. The stage 5 socket sends only these.
    State(&'a RuntimeState),
    /// One `AppEvent` of an `AppsChanged`, written when the control thread receives it. `at` is
    /// the watcher's scan time, not the time of the write.
    App(&'a AppEvent),
    /// The hold client's counters. Written once a second while they change, and once more when
    /// the runtime exits.
    Hold(HoldStats),
}

/// The `--events` file. The control thread is its only writer.
pub struct EventLog(Option<File>);

impl EventLog {
    pub fn create(path: Option<&Path>) -> io::Result<Self> {
        Ok(Self(path.map(File::create).transpose()?))
    }

    /// One `write` per line, so a reader never sees half of one.
    pub fn write(&mut self, line: &EventLine) -> io::Result<()> {
        let Some(file) = &mut self.0 else {
            return Ok(());
        };
        let mut text = serde_json::to_string(line).map_err(io::Error::other)?;
        text.push('\n');
        file.write_all(text.as_bytes())
    }
}
