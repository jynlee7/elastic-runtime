//! What the runtime writes: the state the stage 5 menu shows, and the `--events` file.

use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    os::unix::fs::MetadataExt,
    path::Path,
    time::SystemTime,
};

use serde::{Deserialize, Serialize};

use super::super::{Candidate, Cause};
use crate::{
    launches::{AppEvent, unix_seconds},
    stats::{Bytes, PressureLevel},
};

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RuntimeState {
    pub seq: u64,
    #[serde(serialize_with = "unix_seconds")]
    pub at: SystemTime,
    /// The loader's current budget for model bytes in RAM.
    pub budget: Bytes,
    /// The budget with no game running.
    pub full: Bytes,
    /// The budget while a game runs.
    pub floor: Bytes,
    /// Model bytes the loader charges against the budget, warming tensors included. The kernel can
    /// take clean pages the loader still charges, so this can exceed the bytes in RAM.
    pub charged: Bytes,
    /// Model bytes the runtime holds that are in RAM: the pages of resident tensors that `mincore`
    /// finds. The sampler thread measures it at least a second apart, and soon after each resize,
    /// so a line can carry a value one scan old. The menu shows it as the model's memory.
    pub resident: Bytes,
    /// The part of `charged` a shrink cannot evict yet: the pages of pinned and warming tensors.
    pub pinned: Bytes,
    /// The kernel's `ri_phys_footprint` for this process: its anonymous and dirty memory. It
    /// leaves out the mapped model, whose pages are clean and file-backed, so it is the runtime's
    /// overhead on top of `resident`, not its total.
    pub footprint: Bytes,
    pub pressure: PressureLevel,
    pub paused: bool,
    pub games: Vec<String>,
    /// The apps the menu can mark as games, each with whether it is marked.
    pub candidates: Vec<Candidate>,
    /// Why the marked apps are not safe in the games file: the last save failed, or the file was
    /// not valid at start and was set aside. `None` from a clean start or after a save that worked.
    pub games_file_error: Option<String>,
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
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HoldStats {
    pub passes: u64,
    pub hits: u64,
    pub misses: u64,
    pub hash_mismatches: u64,
    /// Every other `get` error, `Pinned` included, and every failed read of a tensor's bytes.
    pub get_errors: u64,
    /// `TooLarge` refusals of a tensor that fit the budget when the pass chose it, because a
    /// shrink landed before its `get`. Not in `get_errors`: a `TooLarge` at a steady budget is.
    pub too_large_after_shrink: u64,
    /// The size of every tensor whose `get` found it not resident.
    pub reread: Bytes,
    /// The first failure counted in `get_errors`, or `None` while there is none.
    #[serde(default)]
    pub first_error: Option<HoldError>,
}

/// A failure the hold client counted in `get_errors`: which tensor, and why.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HoldError {
    /// The tensor's name in the model file.
    pub tensor: String,
    pub step: HoldStep,
    /// The error as the loader or `pread` reported it, errno included.
    pub error: String,
}

/// Where a hold client's tensor failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HoldStep {
    /// `get` refused or failed.
    Get,
    /// `get` succeeded, but reading the bytes failed.
    Read,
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
    /// Creates or truncates `path`. Fails without changing anything when `path` is `model` under
    /// any name, a symlink or a hard link included, since truncating it would cut the mapped model.
    pub fn create(path: Option<&Path>, model: &Path) -> io::Result<Self> {
        let Some(path) = path else {
            return Ok(Self(None));
        };
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        let (events, model) = (file.metadata()?, fs::metadata(model)?);
        if (events.dev(), events.ino()) == (model.dev(), model.ino()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("--events {} is the model file", path.display()),
            ));
        }
        file.set_len(0)?;
        Ok(Self(Some(file)))
    }

    /// The line as JSON followed by a newline.
    pub fn encode(line: &EventLine) -> io::Result<String> {
        let mut text = serde_json::to_string(line).map_err(io::Error::other)?;
        text.push('\n');
        Ok(text)
    }

    pub fn write(&mut self, line: &EventLine) -> io::Result<()> {
        self.write_encoded(&Self::encode(line)?)
    }

    /// Writes a line from [`Self::encode`] in one `write`, so a reader never sees half of it.
    pub fn write_encoded(&mut self, text: &str) -> io::Result<()> {
        match &mut self.0 {
            Some(file) => file.write_all(text.as_bytes()),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, UNIX_EPOCH};

    use super::*;
    use crate::elastic::games::BundleId;
    const MIB: u64 = 1 << 20;

    const FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/menubar/Tests/fixtures/state.json"
    );

    fn id(text: &str) -> BundleId {
        text.to_owned().try_into().unwrap()
    }

    /// The line the menu-bar app's contract test decodes. It comes from the real serializer, so
    /// renaming or retyping a field here fails this test until the fixture is regenerated, and
    /// then fails `swift test` if the app still reads the old name.
    fn state_line() -> String {
        let at = |secs: f64| UNIX_EPOCH + Duration::from_secs_f64(secs);
        let state = RuntimeState {
            seq: 7,
            at: at(1_700_000_001.5),
            budget: Bytes(2048 * MIB),
            full: Bytes(6144 * MIB),
            floor: Bytes(2048 * MIB),
            charged: Bytes(1900 * MIB),
            resident: Bytes(1600 * MIB),
            pinned: Bytes(0),
            footprint: Bytes(20 * MIB),
            pressure: PressureLevel::Warn,
            paused: false,
            games: vec!["Chess".into(), "Steam".into()],
            candidates: vec![
                Candidate {
                    bundle_id: id("com.apple.TextEdit"),
                    name: "TextEdit".into(),
                    marked: false,
                },
                Candidate {
                    bundle_id: id("com.valvesoftware.steam"),
                    name: "Steam".into(),
                    marked: true,
                },
            ],
            games_file_error: None,
            last_resize: Some(ResizeRecord {
                at: at(1_700_000_001.0),
                from: Bytes(6144 * MIB),
                to: Bytes(2048 * MIB),
                cause: Cause::Game {
                    name: "Chess".into(),
                },
                took_ms: 300,
                met_deadline: true,
                still_pinned: Bytes(0),
            }),
            warming: false,
        };
        serde_json::to_string(&EventLine::State(&state)).unwrap() + "\n"
    }

    #[test]
    fn menubar_fixture_matches_the_serializer() {
        let line = state_line();
        if std::env::var_os("ELASTIC_UPDATE_FIXTURE").is_some() {
            fs::write(FIXTURE, &line).unwrap();
        }
        let committed = fs::read_to_string(FIXTURE).unwrap_or_default();
        assert_eq!(
            committed, line,
            "menubar/Tests/fixtures/state.json drifted from RuntimeState. \
             Regenerate with ELASTIC_UPDATE_FIXTURE=1 cargo test menubar_fixture, then run swift test in menubar/"
        );
    }
}
