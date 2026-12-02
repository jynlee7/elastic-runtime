//! The resize controller: a pure function from inputs and time to a budget target.
//!
//! It makes no syscalls, starts no threads and reads no clock. The caller passes `now` with every
//! input and sends [`Input::Tick`] when [`Step::wake_at`] arrives.

use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

use serde::Serialize;

use super::games::{BundleId, Marked, Treat};
use crate::{
    launches::{App, AppsChanged},
    stats::{Bytes, PressureLevel},
};

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// The budget with no game running.
    pub full: Bytes,
    /// The budget while a game runs. At least the largest tensor, so `get` never fails `TooLarge`.
    pub floor: Bytes,
    /// How long the reason for a shrink must stay gone before growing back.
    pub grace: Duration,
    /// The same for a shrink caused by pressure, which flaps more.
    pub pressure_grace: Duration,
    /// How long a resize may take. It sets `Target::deadline`.
    pub shrink_deadline: Duration,
}

pub enum Input {
    Apps(AppsChanged),
    Pressure(PressureLevel),
    /// A wakeup the controller asked for through [`Step::wake_at`].
    Tick,
    /// From the stage 5 menu. A paused controller targets `full` and ignores games and pressure.
    Pause(bool),
    /// From the stage 5 menu. Marks or unmarks an app as a game, and takes effect at once.
    Treat(Treat),
}

/// An app the menu can mark as a game: a running app that declares no game category, or a marked
/// app that is not running, so the user can unmark it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Candidate {
    pub bundle_id: BundleId,
    pub name: String,
    pub marked: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Cause {
    Game { name: String },
    Pressure,
    GamesQuit { name: String },
    PressureEased,
    Paused,
    Resumed,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Target {
    pub budget: Bytes,
    pub cause: Cause,
    pub deadline: Instant,
}

#[derive(Debug, Default, PartialEq)]
pub struct Step {
    /// A new budget, only when it differs from the last target.
    pub resize: Option<Target>,
    /// When to send `Tick` next. `None` means no timer is needed.
    pub wake_at: Option<Instant>,
}

/// Why the runtime is small. A game wins over pressure when both hold.
#[derive(Clone, Debug, PartialEq)]
enum Reason {
    Game(String),
    Pressure,
}

/// The one state the budget follows. The target budget is a function of it.
#[derive(Clone, Debug, PartialEq)]
enum Phase {
    Full,
    /// A game runs or pressure is critical.
    Held(Reason),
    /// The reason is gone. The budget stays at the floor until `until`.
    Easing {
        after: Reason,
        until: Instant,
    },
    Paused,
}

pub struct Controller {
    cfg: Config,
    /// Every running app with a bundle id or not, as of the last `Input::Apps`.
    running: Vec<App>,
    /// The apps the user marked. Persisting them is the caller's job.
    marked: Marked,
    /// The running apps that count as games: declared by their bundle, or marked.
    games: Vec<App>,
    pressure: PressureLevel,
    /// When the grace for the last critical pressure ends. A game outranks pressure, so the phase
    /// alone would forget this deadline. Set only while the budget is at the floor.
    pressure_until: Option<Instant>,
    phase: Phase,
}

impl Controller {
    /// Starts at `full`.
    pub fn new(cfg: Config) -> Self {
        Self::with_marked(cfg, Marked::new())
    }

    /// Starts at `full` with these apps already marked.
    pub fn with_marked(cfg: Config, marked: Marked) -> Self {
        Self {
            cfg,
            running: Vec::new(),
            marked,
            games: Vec::new(),
            pressure: PressureLevel::Normal,
            pressure_until: None,
            phase: Phase::Full,
        }
    }

    pub fn step(&mut self, now: Instant, input: Input) -> Step {
        let before = self.budget();
        let was = self.phase.clone();
        let mut resumed = false;
        match input {
            Input::Apps(changed) => {
                self.running = changed.running;
                self.update_games();
            }
            Input::Treat(Treat { bundle_id, treat }) => {
                if treat {
                    let name = self
                        .running
                        .iter()
                        .find(|app| app.bundle_id.as_deref() == Some(bundle_id.as_str()))
                        .map_or_else(|| bundle_id.to_string(), |app| app.name.clone());
                    self.marked.insert(bundle_id, name);
                } else {
                    self.marked.remove(&bundle_id);
                }
                self.update_games();
            }
            Input::Pressure(level) => {
                if self.pressure == PressureLevel::Critical && level != PressureLevel::Critical {
                    self.pressure_until = Some(now + self.cfg.pressure_grace);
                }
                self.pressure = level;
            }
            Input::Tick => {}
            Input::Pause(true) => self.phase = Phase::Paused,
            Input::Pause(false) => {
                resumed = self.phase == Phase::Paused;
                if resumed {
                    self.phase = Phase::Full;
                }
            }
        }
        self.phase = self.settle(now);
        if matches!(self.phase, Phase::Full | Phase::Paused) {
            self.pressure_until = None;
        }

        let after = self.budget();
        let resize = (after != before).then(|| Target {
            budget: after,
            cause: self.cause(&was, resumed),
            deadline: now + self.cfg.shrink_deadline,
        });
        let wake_at = match self.phase {
            Phase::Easing { until, .. } => Some(until),
            _ => None,
        };
        Step { resize, wake_at }
    }

    /// The running games, in the order of the latest `AppsChanged::running` snapshot.
    pub fn games(&self) -> &[App] {
        &self.games
    }

    /// The apps the user marked.
    pub fn marked(&self) -> &Marked {
        &self.marked
    }

    /// What the menu can mark, sorted by name. A running app that declares a game category is not
    /// listed, so the user cannot unmark it.
    pub fn candidates(&self) -> Vec<Candidate> {
        let id = |app: &App| app.bundle_id.clone()?.try_into().ok();
        let running: Vec<BundleId> = self.running.iter().filter_map(id).collect();
        let listed = self
            .running
            .iter()
            .filter(|app| !app.is_game)
            .filter_map(|app| Some((id(app)?, app.name.clone())))
            .chain(
                self.marked
                    .iter()
                    .filter(|(bundle_id, _)| !running.contains(bundle_id))
                    .map(|(bundle_id, name)| (bundle_id.clone(), name.clone())),
            );
        // One row per bundle id, the first name seen, so copies with different names do not
        // list twice.
        let mut by_id = BTreeMap::new();
        for (bundle_id, name) in listed {
            by_id.entry(bundle_id).or_insert(name);
        }
        let mut list: Vec<Candidate> = by_id
            .into_iter()
            .map(|(bundle_id, name)| Candidate {
                marked: self.marked.contains_key(&bundle_id),
                bundle_id,
                name,
            })
            .collect();
        list.sort_by(|a, b| (&a.name, &a.bundle_id).cmp(&(&b.name, &b.bundle_id)));
        list
    }

    pub fn paused(&self) -> bool {
        self.phase == Phase::Paused
    }

    pub fn pressure(&self) -> PressureLevel {
        self.pressure
    }

    fn update_games(&mut self) {
        self.games =
            self.running
                .iter()
                .filter(|app| {
                    app.is_game
                        || app.bundle_id.as_ref().is_some_and(|id| {
                            self.marked.keys().any(|marked| marked.as_str() == id)
                        })
                })
                .cloned()
                .collect();
    }

    fn budget(&self) -> Bytes {
        match self.phase {
            Phase::Full | Phase::Paused => self.cfg.full,
            Phase::Held(_) | Phase::Easing { .. } => self.cfg.floor,
        }
    }

    fn reason(&self) -> Option<Reason> {
        match self.games.first() {
            Some(game) => Some(Reason::Game(game.name.clone())),
            None => (self.pressure == PressureLevel::Critical).then_some(Reason::Pressure),
        }
    }

    fn grace(&self, reason: &Reason) -> Duration {
        match reason {
            Reason::Game(_) => self.cfg.grace,
            Reason::Pressure => self.cfg.pressure_grace,
        }
    }

    /// The phase the inputs call for. It is recomputed from the inputs, never from the last budget.
    fn settle(&self, now: Instant) -> Phase {
        if self.phase == Phase::Paused {
            return Phase::Paused;
        }
        let (after, until) = match (self.reason(), &self.phase) {
            (Some(reason), _) => return Phase::Held(reason),
            (None, Phase::Held(after)) => (after.clone(), now + self.grace(after)),
            (None, Phase::Easing { after, until }) => (after.clone(), *until),
            (None, _) => return Phase::Full,
        };
        // Pressure that ended under a game still owes its grace, so the later deadline wins.
        match self.pressure_until {
            Some(pressure_until) if pressure_until > until => {
                self.easing(Reason::Pressure, pressure_until, now)
            }
            _ => self.easing(after, until, now),
        }
    }

    fn easing(&self, after: Reason, until: Instant, now: Instant) -> Phase {
        if now < until {
            Phase::Easing { after, until }
        } else {
            Phase::Full
        }
    }

    fn cause(&self, was: &Phase, resumed: bool) -> Cause {
        match (&self.phase, was) {
            (Phase::Paused, _) => Cause::Paused,
            (Phase::Held(_), _) if resumed => Cause::Resumed,
            (Phase::Held(Reason::Game(name)), _) => Cause::Game { name: name.clone() },
            (Phase::Held(Reason::Pressure), _) => Cause::Pressure,
            (_, Phase::Held(after) | Phase::Easing { after, .. }) => match after {
                Reason::Game(name) => Cause::GamesQuit { name: name.clone() },
                Reason::Pressure => Cause::PressureEased,
            },
            // Full from Full or Paused never changes the budget, so no resize asks for a cause.
            _ => Cause::Resumed,
        }
    }
}

#[cfg(test)]
mod tests;
