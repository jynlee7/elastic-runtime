//! The runtime process: one control thread owns the [`Controller`] and is the only caller of
//! [`Loader::set_budget`], and every input reaches it through one channel.
//!
//! The watcher, the pressure listener and the stage 5 socket all send [`Msg`]. The socket also
//! reads each state line from a [`Publisher`]. A warmer thread
//! refills the budget after a grow, a sampler thread measures the model bytes in RAM, and with
//! `hold` a client thread keeps reading the model.

mod events;
mod hold;
#[cfg(test)]
mod tests;

use std::{
    io,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering::Relaxed},
        mpsc::{self, Receiver, RecvTimeoutError},
    },
    thread,
    time::{Duration, Instant, SystemTime},
};

pub use events::{EventLine, EventLog, HoldError, HoldStats, HoldStep, ResizeRecord, RuntimeState};
use hold::{HoldCounters, Sampler, Warmer};

use super::{
    Config, Controller, Input,
    games::{self, Marked, Treat},
    socket::Publisher,
};
use crate::{
    launches::AppsChanged,
    loader::{Budget, Loader},
    stats::{self, Bytes, PressureLevel},
};

/// The longest the control thread sleeps, so it sees `stop` promptly.
const POLL: Duration = Duration::from_millis(50);
/// How often the control thread rebuilds the state, for the fields only sampling sees.
const REFRESH: Duration = Duration::from_millis(250);
/// How often it writes the hold counters.
const HOLD_REFRESH: Duration = Duration::from_secs(1);

pub enum Msg {
    Apps(AppsChanged),
    Pressure(PressureLevel),
    Pause(bool),
    Treat(Treat),
}

pub struct Options {
    pub config: Config,
    /// Run the hold client.
    pub hold: bool,
    /// Start with the controller paused.
    pub paused: bool,
    /// Where the apps the user marked as games are kept. `None` keeps them in memory only.
    pub games_file: Option<PathBuf>,
    /// The apps marked when the runtime starts, read from `games_file`.
    pub marked: Marked,
    /// Why `games_file` was set aside when the runtime started, shown until a save works.
    pub games_file_error: Option<String>,
}

/// Runs until `stop` is set or `inputs` disconnects, stops the hold client, the warmer and the
/// sampler, then writes the final state and hold lines. Each state line goes to `log` and to
/// `publisher`. The loader must already be open with budget `options.config.full`. Fails within
/// one refresh if the model file's size or modification time changes, and then writes no final
/// lines.
pub fn run(
    loader: &Loader,
    options: &Options,
    inputs: &Receiver<Msg>,
    log: &mut EventLog,
    publisher: &Publisher,
    stop: &AtomicBool,
) -> io::Result<()> {
    let (warmer, counters) = (&Warmer::default(), &HoldCounters::default());
    let quit = &AtomicBool::new(false);
    let sampler = &Sampler::default();
    let (warm, requests) = mpsc::channel();
    let (sample, wakes) = mpsc::channel();
    thread::scope(|scope| {
        let warming = scope.spawn(move || warmer.run(loader, &requests));
        let sampling = scope.spawn(move || sampler.run(loader, &wakes));
        let hold = options
            .hold
            .then(|| scope.spawn(move || counters.run(loader, quit)));
        let mut control = Control {
            loader,
            options,
            log,
            publisher,
            warmer,
            counters,
            warm: Some(warm),
            sampler,
            sample: Some(sample),
            controller: Controller::with_marked(options.config, options.marked.clone()),
            seq: 0,
            games_file_error: options.games_file_error.clone(),
            last_resize: None,
            state: None,
            hold: HoldStats::default(),
        };
        let result = control.run(inputs, stop);
        quit.store(true, Relaxed);
        if let Some(hold) = hold {
            // The final counters are read only after the client's last increment.
            hold.join().expect("hold client panicked");
        }
        control.stop_warmer();
        control.sample = None;
        warming.join().expect("warmer panicked");
        sampling.join().expect("sampler panicked");
        result.and_then(|()| control.finish())
    })
}

struct Control<'a> {
    loader: &'a Loader,
    options: &'a Options,
    log: &'a mut EventLog,
    publisher: &'a Publisher,
    warmer: &'a Warmer,
    counters: &'a HoldCounters,
    /// `None` once the warmer is told to stop.
    warm: Option<mpsc::Sender<u64>>,
    sampler: &'a Sampler,
    /// Wakes the sampler. `None` once it is told to stop.
    sample: Option<mpsc::Sender<()>>,
    controller: Controller,
    seq: u64,
    /// Why the marked apps are not safe in the games file: the last save failed, or the file was
    /// set aside at start. Cleared by the next save that works.
    games_file_error: Option<String>,
    last_resize: Option<ResizeRecord>,
    /// The last state written.
    state: Option<RuntimeState>,
    hold: HoldStats,
}

impl Control<'_> {
    fn run(&mut self, inputs: &Receiver<Msg>, stop: &AtomicBool) -> io::Result<()> {
        self.request_warm();
        let mut wake = None;
        if self.options.paused {
            wake = self.step(Instant::now(), Input::Pause(true))?;
        }
        self.refresh()?;
        let (mut refreshed, mut hold_refreshed) = (Instant::now(), Instant::now());
        while !stop.load(Relaxed) {
            let now = Instant::now();
            let until_wake = wake.map_or(POLL, |at: Instant| at.saturating_duration_since(now));
            let until_refresh = REFRESH.saturating_sub(refreshed.elapsed());
            match inputs.recv_timeout(until_wake.min(POLL).min(until_refresh)) {
                Ok(msg) => wake = self.handle(msg)?,
                Err(RecvTimeoutError::Timeout) => {
                    if wake.is_some_and(|at| at <= Instant::now()) {
                        wake = self.step(Instant::now(), Input::Tick)?;
                    }
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
            if refreshed.elapsed() >= REFRESH {
                // A file cut or rewritten under the mapping can fault the next read, so stop.
                self.loader.check_file()?;
                self.write_state(false)?;
                refreshed = Instant::now();
            }
            if hold_refreshed.elapsed() >= HOLD_REFRESH {
                self.write_hold()?;
                hold_refreshed = Instant::now();
            }
        }
        Ok(())
    }

    /// Ends a warm pass at its next tensor and drops the sender, so the warmer returns.
    fn stop_warmer(&mut self) {
        self.warmer.generation.fetch_add(1, Relaxed);
        self.warm = None;
    }

    fn request_warm(&self) {
        if let Some(warm) = &self.warm {
            self.warmer.request(warm);
        }
    }

    /// Writes the final state even if unchanged, then the final hold line. Call it after the
    /// warmer and the hold client have stopped, so neither changes what it reports.
    fn finish(&mut self) -> io::Result<()> {
        self.write_state(true)?;
        if self.options.hold {
            self.log.write(&EventLine::Hold(self.counters.snapshot()))?;
        }
        Ok(())
    }

    fn handle(&mut self, msg: Msg) -> io::Result<Option<Instant>> {
        let input = match msg {
            Msg::Apps(changed) => {
                for event in &changed.events {
                    self.log.write(&EventLine::App(event))?;
                }
                Input::Apps(changed)
            }
            Msg::Pressure(level) => Input::Pressure(level),
            Msg::Pause(paused) => Input::Pause(paused),
            Msg::Treat(treat) => Input::Treat(treat),
        };
        self.step(Instant::now(), input)
    }

    /// Steps the controller and applies its resize. Returns when it wants a `Tick`.
    fn step(&mut self, now: Instant, input: Input) -> io::Result<Option<Instant>> {
        let treat = matches!(input, Input::Treat(_));
        let step = self.controller.step(now, input);
        if treat {
            self.save_marked();
        }
        if let Some(target) = step.resize {
            // Stops a warm pass at its next tensor, so it does not read into the new budget.
            self.warmer.generation.fetch_add(1, Relaxed);
            let from = Bytes(self.loader.usage().budget);
            let at = SystemTime::now();
            let resize = self
                .loader
                .set_budget(Budget(target.budget), target.deadline)
                .map_err(io::Error::other)?;
            self.last_resize = Some(ResizeRecord {
                at,
                from,
                to: target.budget,
                cause: target.cause,
                took_ms: u64::try_from(resize.took.as_millis()).unwrap_or(u64::MAX),
                met_deadline: resize.met_deadline,
                still_pinned: resize.still_pinned,
            });
            if target.budget > from {
                self.request_warm();
            }
            if let Some(sample) = &self.sample {
                // A shrink drops pages at once, so measure now, not after the sampler's rest.
                let _ = sample.send(());
            }
            self.refresh()?;
        } else {
            self.write_state(false)?;
        }
        Ok(step.wake_at)
    }

    /// Writes the marked apps before the state line that shows them, so a client that sees the
    /// mark can restart the runtime and still find it. A failed write is reported on stderr and
    /// in the state line, and the mark stays in memory.
    fn save_marked(&mut self) {
        let Some(path) = &self.options.games_file else {
            return;
        };
        self.games_file_error = games::save(path, self.controller.marked())
            .err()
            .map(|e| format!("cannot save {}: {e}", path.display()))
            .inspect(|why| eprintln!("elastic: {why}"));
    }

    /// Rebuilds the state and the hold counters, and writes each that changed.
    fn refresh(&mut self) -> io::Result<()> {
        self.write_state(false)?;
        self.write_hold()
    }

    fn write_hold(&mut self) -> io::Result<()> {
        let hold = self.counters.snapshot();
        if self.options.hold && hold != self.hold {
            self.log.write(&EventLine::Hold(hold.clone()))?;
            self.hold = hold;
        }
        Ok(())
    }

    /// Writes the state if it changed since the last one written, or always with `force`.
    fn write_state(&mut self, force: bool) -> io::Result<()> {
        let usage = self.loader.usage();
        let config = &self.options.config;
        let mut state = RuntimeState {
            seq: self.seq,
            at: SystemTime::now(),
            budget: Bytes(usage.budget),
            full: config.full,
            floor: config.floor,
            charged: Bytes(usage.charged),
            resident: self.sampler.resident(),
            pinned: Bytes(usage.pinned),
            footprint: stats::self_footprint().unwrap_or_default(),
            pressure: self.controller.pressure(),
            paused: self.controller.paused(),
            games: self
                .controller
                .games()
                .iter()
                .map(|app| app.name.clone())
                .collect(),
            candidates: self.controller.candidates(),
            games_file_error: self.games_file_error.clone(),
            last_resize: self.last_resize.clone(),
            warming: self.warmer.warming(),
        };
        if force || self.state.as_ref().is_none_or(|last| state.differs(last)) {
            self.seq += 1;
            state.seq = self.seq;
            // One serialization feeds the events file and every socket client.
            let text = EventLog::encode(&EventLine::State(&state))?;
            self.log.write_encoded(&text)?;
            self.publisher.publish(state.seq, text.into());
            self.state = Some(state);
        }
        Ok(())
    }
}
