//! Stage 3 unit 7: the PLAN predicate end to end. `elastic run` holds a synthetic model with a
//! hold client, Chess launches, and once Chess shows its first window a second process allocates
//! the target amount. A main run lets the controller shrink; a control run starts it `--paused`.
//! After the allocation Chess quits, and the main run must grow back.
//!
//! The bench learns what the runtime saw and did only from its `--events` file. Every time in
//! this module is wall-clock unix seconds, the clock of that file and of the kernel's process
//! start time. The bench's own limits and samples run on `Instant`, which stops while the Mac
//! sleeps, so a run whose two clocks disagree is void. Section 4 of
//! `docs/design/stage3-elastic.md` defines each mark and criterion.

use std::{
    collections::HashSet,
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    process::{self, Child, Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

use super::ChildSocket;
use super::pair::{
    AFTER_ALLOC, Allocator, Arm, BETWEEN_RUNS, Criterion, IDLE, MAX_IDLE_DRIFT, MAX_VOID_RUNS,
    Sample, Verdict, WARM_LIMIT, WARM_SHARE, mib, ms, sample, severity, swap_criteria, verdict,
};
use super::serve::RESIDENT_SLACK;
use super::synth;
use super::sys::{ExitWatch, has_window, load_average, process_start, signal};
use crate::elastic::runtime::HoldStats;
use crate::gguf;
use crate::launches::sys::{list_pids, pid_path};
use crate::loader::sys::{FileMap, page_size};
use crate::stats::{Bytes, PressureLevel, process_disk_read};

const MIB: u64 = 1 << 20;
/// `elastic run --grace`: how long after the quit the runtime waits to grow back.
const GRACE: Duration = Duration::from_secs(3);
/// A main run grows back within `grace` plus this after Chess exits.
const GROW_SLACK: Duration = Duration::from_millis(500);
/// The watcher must see the launch within this of Chess's process start.
const MAX_WATCHER_LATENCY: Duration = Duration::from_millis(250);
/// Warming must end within this of the grow.
const WARM_END_LIMIT: Duration = Duration::from_secs(120);
const CHESS_EXE: &str = "Chess.app/Contents/MacOS/Chess";
const PID_LIMIT: Duration = Duration::from_secs(10);
const WINDOW_LIMIT: Duration = Duration::from_secs(20);
/// Chess is killed if it still runs this long after the quit Apple Event.
const QUIT_LIMIT: Duration = Duration::from_secs(5);
const STOP_LIMIT: Duration = Duration::from_secs(10);
const POLL: Duration = Duration::from_millis(50);
/// A run voids when its wall-clock span and its monotonic span differ by more than this.
const MAX_CLOCK_GAP: Duration = Duration::from_secs(1);

#[derive(Clone, Debug)]
pub struct Config {
    /// `None` writes a synthetic 8B-like model of `synth_size` to `dir` and deletes it after.
    pub model: Option<PathBuf>,
    pub synth_size: Bytes,
    pub budget: Bytes,
    /// `None` leaves the floor to `elastic run`.
    pub floor: Option<Bytes>,
    pub alloc: Bytes,
    pub pairs: usize,
    /// This binary, which runs `elastic run` and `elastic bench alloc`.
    pub exe: PathBuf,
    pub dir: PathBuf,
}

/// A resize read from the events file.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Resize {
    /// When the control thread called `set_budget`.
    pub at: f64,
    pub from: Bytes,
    pub to: Bytes,
    pub took_ms: u64,
    pub met_deadline: bool,
    pub still_pinned: Bytes,
}

impl Resize {
    /// When `set_budget` returned.
    pub fn done(&self) -> f64 {
        self.at + self.took_ms as f64 / 1e3
    }
}

/// One run's marks. `t_*` are unix seconds.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Measured {
    pub chess_pid: i32,
    pub t_open: f64,
    /// Chess's process start time, from the kernel.
    pub t_start: f64,
    /// Chess's first on-screen layer-0 window.
    pub t_window: f64,
    pub t_alloc_start: f64,
    pub t_alloc_end: f64,
    /// 2 s after the allocator exited: the end of the swap window.
    pub t_end: f64,
    /// `NOTE_EXIT` after the quit Apple Event. `None` if Chess had to be killed.
    pub t_exit: Option<f64>,
    pub load_average: f64,
    /// Largest minus smallest swap reading in the idle window before `t_open`.
    pub idle_drift: Bytes,
    pub swap_at_open: Bytes,
    pub free_at_open: Bytes,
    pub pressure_at_open: PressureLevel,
    pub peak_pressure: PressureLevel,
    /// `mincore` of the whole file at `t_window`, just before the allocation.
    pub resident_at_alloc: Bytes,
    pub free_at_alloc: Bytes,
    pub alloc_fill_ms: f64,
    pub alloc_footprint: Bytes,
    /// What `elastic run` read from storage from the allocation's start to `t_end`: the hold
    /// client's reads of pages the allocation took.
    pub runtime_disk_read: Bytes,
    pub swap_growth: Bytes,
    /// From the events file.
    pub t_seen_launch: Option<f64>,
    pub t_seen_quit: Option<f64>,
    pub shrink: Option<Resize>,
    pub grow: Option<Resize>,
    /// The first state line with `warming` false after the line that records the grow.
    pub t_warm: Option<f64>,
    pub warm_gib_per_s: Option<f64>,
}

impl Measured {
    /// The watcher's launch time minus Chess's process start.
    pub fn watcher_latency(&self) -> Option<f64> {
        self.t_seen_launch.map(|t| t - self.t_start)
    }

    /// `t_window - t_shrunk`. Positive means the shrink ended before the first window.
    pub fn shrink_margin(&self) -> Option<f64> {
        self.shrink.map(|s| self.t_window - s.done())
    }

    pub fn quit_latency(&self) -> Option<f64> {
        Some(self.t_seen_quit? - self.t_exit?)
    }

    /// `t_grow - t_exit`.
    pub fn grow_back(&self) -> Option<f64> {
        Some(self.grow?.done() - self.t_exit?)
    }

    /// `t_warm - t_grow`.
    pub fn warm_time(&self) -> Option<f64> {
        Some(self.t_warm? - self.grow?.done())
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Run {
    pub arm: Arm,
    /// 2 for the repeat of a void run.
    pub attempt: u8,
    pub warm_ms: f64,
    /// `mincore` when the warm ended, or when it gave up.
    pub resident_at_warm: Bytes,
    /// The floor `elastic run` chose, from its first state line.
    pub floor: Option<Bytes>,
    pub void: Option<String>,
    pub measured: Option<Measured>,
    /// The `hold` line `elastic run` wrote as it exited.
    pub hold: Option<HoldStats>,
    /// Lines the events file must hold and does not, and marks the bench could not take.
    pub missing: Vec<&'static str>,
    pub samples: Vec<Sample>,
}

impl Run {
    fn counted(&self) -> Option<&Measured> {
        if self.void.is_some() {
            None
        } else {
            self.measured.as_ref()
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub model: PathBuf,
    pub synthetic: bool,
    pub file_len: Bytes,
    pub tensors: usize,
    pub budget: Bytes,
    pub floor: Option<Bytes>,
    pub alloc: Bytes,
    pub grace_s: f64,
    pub runs: Vec<Run>,
    pub criteria: Vec<Criterion>,
    pub verdict: Verdict,
}

/// Deletes the synthetic model when the session ends, however it ends.
struct Synthetic(PathBuf);

impl Drop for Synthetic {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Runs `config.pairs` control and main runs, alternated and starting with a control. A void run
/// is repeated once. The session stops early once more than [`MAX_VOID_RUNS`] runs are void,
/// since it has then failed whatever the rest would measure.
///
/// # Safety
///
/// The model (`config.model`, or the synthetic one written in `config.dir`) must not be truncated
/// or rewritten until `run` returns, `on_run` included. The bench reads it through a shared
/// mapping, as [`crate::loader::Loader::open`] does.
pub unsafe fn run(config: &Config, mut on_run: impl FnMut(&Run)) -> io::Result<Report> {
    let (model, _synthetic) = match &config.model {
        Some(path) => (path.clone(), None),
        None => {
            let path = config
                .dir
                .join(format!("elastic-resize-{}.gguf", process::id()));
            synth::run(&path, config.synth_size)?;
            let guard = Synthetic(path.clone());
            (path, Some(guard))
        }
    };
    let file = File::open(&model)?;
    let index = gguf::parse(&file).map_err(io::Error::other)?;
    let file_len = index.file_len();
    let len = usize::try_from(file_len.0).map_err(io::Error::other)?;
    // SAFETY: this function's caller keeps the model file unchanged.
    let map = unsafe { FileMap::map(&file, len) }?;
    quit_running_chess()?;

    let mut runs: Vec<Run> = Vec::new();
    'session: for _ in 0..config.pairs {
        for arm in [Arm::Control, Arm::Shrink] {
            for attempt in 1..=2 {
                if !runs.is_empty() {
                    thread::sleep(BETWEEN_RUNS);
                }
                let run = run_one(config, &model, &map, arm, attempt, runs.len())?;
                on_run(&run);
                let void = run.void.is_some();
                runs.push(run);
                if runs.iter().filter(|r| r.void.is_some()).count() > MAX_VOID_RUNS {
                    break 'session;
                }
                if !void {
                    break;
                }
            }
        }
    }
    let (criteria, verdict) = judge(&runs, GRACE);
    Ok(Report {
        model,
        synthetic: config.model.is_none(),
        file_len,
        tensors: index.len(),
        budget: config.budget,
        floor: runs.iter().find_map(|r| r.floor),
        alloc: config.alloc,
        grace_s: GRACE.as_secs_f64(),
        runs,
        criteria,
        verdict,
    })
}

fn run_one(
    config: &Config,
    model: &Path,
    map: &FileMap,
    arm: Arm,
    attempt: u8,
    n: usize,
) -> io::Result<Run> {
    let tag = format!("elastic-resize-{}-{n}", process::id());
    let events = config.dir.join(format!("{tag}.events"));
    let socket = ChildSocket::new(&config.dir, &tag)?;
    let mut runtime = Runtime::spawn(config, model, arm, &events, socket.path())?;
    let start = Instant::now();
    let start_unix = unix(SystemTime::now());

    let (warm_ms, resident_at_warm, warmed) = wait_for_warm(&events, map, config.budget, start)?;
    let stop_sampler = AtomicBool::new(false);
    let (marks, samples) = if warmed {
        thread::scope(|s| {
            let sampler = s.spawn(|| sample(start, &stop_sampler));
            let marks = measure(config, arm, map, &runtime, &events, &stop_sampler);
            stop_sampler.store(true, Ordering::Relaxed);
            let samples = sampler.join().expect("sampler panicked");
            (Some(marks), samples)
        })
    } else {
        (None, Ok(Vec::new()))
    };
    let t_stop = unix(SystemTime::now());
    let clock_gap = clock_gap(t_stop - start_unix, start.elapsed().as_secs_f64());
    let exited_cleanly = runtime.stop()?;
    let log = Events::read(&events)?;
    let _ = fs::remove_file(&events);
    let (marks, samples) = (marks.transpose()?, samples?);

    let mut void = (!warmed).then(|| {
        format!(
            "mincore read {} of {} MiB after {:.0} s",
            resident_at_warm.0 / MIB,
            config.budget.0 / MIB,
            warm_ms / 1e3
        )
    });
    let measured = match marks {
        // The marks span the sleep, so none of them measured the run.
        Some(Ok(_)) if clock_gap.is_some() => {
            void = clock_gap;
            None
        }
        Some(Ok(mut m)) => {
            finish(&mut m, &samples, start_unix, t_stop, &log);
            if m.idle_drift > MAX_IDLE_DRIFT {
                void = Some(format!("idle drift {} MiB", m.idle_drift.0 / MIB));
            }
            Some(m)
        }
        Some(Err(reason)) => {
            void = Some(reason);
            None
        }
        None => None,
    };
    let hold = log.final_hold.filter(|_| exited_cleanly);
    let missing = missing_lines(arm, measured.as_ref(), hold.is_some());
    Ok(Run {
        arm,
        attempt,
        warm_ms,
        resident_at_warm,
        floor: log.states.first().map(|s| s.floor),
        void,
        measured,
        hold,
        missing,
        samples,
    })
}

fn missing_lines(arm: Arm, m: Option<&Measured>, final_hold: bool) -> Vec<&'static str> {
    let mut missing = Vec::new();
    if !final_hold {
        missing.push("final hold line");
    }
    let Some(m) = m else {
        return missing;
    };
    let checks = [
        (m.t_seen_launch.is_none(), "launch app line"),
        (m.t_seen_quit.is_none(), "quit app line"),
        (m.t_exit.is_none(), "Chess quit within 5 s"),
        (arm == Arm::Shrink && m.shrink.is_none(), "shrink resize"),
        (arm == Arm::Shrink && m.grow.is_none(), "grow resize"),
    ];
    missing.extend(
        checks
            .into_iter()
            .filter(|&(gone, _)| gone)
            .map(|(_, what)| what),
    );
    missing
}

/// Waits until a state line shows the warmer done with `charged` at 90% of the budget and the
/// bench's `mincore` of the file agrees. Returns the time taken, the last `mincore`, and whether
/// it got there within the limit.
fn wait_for_warm(
    events: &Path,
    map: &FileMap,
    budget: Bytes,
    start: Instant,
) -> io::Result<(f64, Bytes, bool)> {
    let share = |b: Bytes| b.0 as f64 >= WARM_SHARE * budget.0 as f64;
    while start.elapsed() < WARM_LIMIT {
        let warm = Events::read(events)?
            .states
            .last()
            .is_some_and(|s| !s.warming && share(s.charged));
        if warm {
            let resident = resident_bytes(map)?;
            if share(resident) {
                return Ok((ms(start.elapsed()), resident, true));
            }
        }
        thread::sleep(Duration::from_millis(250));
    }
    Ok((ms(start.elapsed()), resident_bytes(map)?, false))
}

/// The idle window, the launch, the allocation at the first window, and the quit. Stops the
/// sampler at the end of the swap window. `Err(reason)` voids the run: Chess did not start or
/// show a window. Fields from the samples and the events file are left for [`finish`].
fn measure(
    config: &Config,
    arm: Arm,
    map: &FileMap,
    runtime: &Runtime,
    events: &Path,
    stop_sampler: &AtomicBool,
) -> io::Result<Result<Measured, String>> {
    thread::sleep(IDLE);
    let load_average = load_average()?;
    let before: HashSet<i32> = list_pids()?.into_iter().collect();
    let t_open = unix(SystemTime::now());
    let status = Command::new("open").args(["-a", "Chess"]).status()?;
    if !status.success() {
        return Ok(Err(format!("open -a Chess exited with {status}")));
    }
    let Some(pid) = find_new_chess(&before)? else {
        return Ok(Err("no Chess pid within 10 s".into()));
    };
    let chess = Chess::arm(pid)?;
    let t_start = unix(process_start(pid)?);
    let Some(t_window) = poll(WINDOW_LIMIT, Duration::from_millis(5), || has_window(pid)) else {
        return Ok(Err("no Chess window within 20 s".into()));
    };
    let t_window = unix(t_window);

    let resident_at_alloc = resident_bytes(map)?;
    let free_at_alloc = Sample::read(Instant::now())?.free;
    let disk_before = process_disk_read(runtime.pid())?;
    let t_alloc_start = unix(SystemTime::now());
    let (alloc_fill_ms, alloc_footprint) = Allocator::spawn(&config.exe, config.alloc)?.wait()?;
    let t_alloc_end = unix(SystemTime::now());
    thread::sleep(AFTER_ALLOC);
    let t_end = unix(SystemTime::now());
    stop_sampler.store(true, Ordering::Relaxed);
    let disk_after = process_disk_read(runtime.pid())?;

    let t_exit = match chess.quit()? {
        Quit::Exited(at) => Some(unix(at)),
        Quit::Killed(_) => None,
    };
    // The quit line, the grow and the end of the re-warm come after the swap window.
    let wait_for = |limit: Duration, done: &dyn Fn(&Events) -> bool| -> io::Result<()> {
        let deadline = Instant::now() + limit;
        while Instant::now() < deadline && !done(&Events::read(events)?) {
            thread::sleep(POLL);
        }
        Ok(())
    };
    wait_for(Duration::from_secs(2), &|e| e.app("quit", pid).is_some())?;
    if arm == Arm::Shrink {
        wait_for(GRACE + Duration::from_secs(5), &|e| {
            e.grow(t_open).is_some()
        })?;
        wait_for(WARM_END_LIMIT, &|e| {
            e.warm_end(t_open, f64::INFINITY).is_some()
        })?;
    }
    Ok(Ok(Measured {
        chess_pid: pid,
        t_open,
        t_start,
        t_window,
        t_alloc_start,
        t_alloc_end,
        t_end,
        t_exit,
        load_average,
        resident_at_alloc,
        free_at_alloc,
        alloc_fill_ms,
        alloc_footprint,
        runtime_disk_read: Bytes(disk_after.0.saturating_sub(disk_before.0)),
        ..Measured::default()
    }))
}

/// Fills in the numbers that come from the samples and from the events file.
/// `t_stop` is when the bench sent SIGTERM.
fn finish(m: &mut Measured, samples: &[Sample], start_unix: f64, t_stop: f64, log: &Events) {
    let at = |t: f64| (t - start_unix) * 1e3;
    let (open_ms, end_ms) = (at(m.t_open), at(m.t_end));
    let idle_ms = open_ms - ms(IDLE);
    let idle = samples
        .iter()
        .filter(|s| (idle_ms..=open_ms).contains(&s.ms))
        .map(|s| s.swap_used.0);
    let (lo, hi) = idle.fold((u64::MAX, 0), |(lo, hi), v| (lo.min(v), hi.max(v)));
    m.idle_drift = Bytes(hi.saturating_sub(lo));
    // The reading at `t_open` is the last one before it.
    if let Some(open) = samples.iter().rev().find(|s| s.ms <= open_ms) {
        m.swap_at_open = open.swap_used;
        m.free_at_open = open.free;
        m.pressure_at_open = open.pressure;
    }
    let window: Vec<&Sample> = samples
        .iter()
        .filter(|s| (open_ms..=end_ms).contains(&s.ms))
        .collect();
    let peak = window.iter().map(|s| s.swap_used.0).max().unwrap_or(0);
    m.swap_growth = Bytes(peak.saturating_sub(m.swap_at_open.0));
    m.peak_pressure = window
        .iter()
        .map(|s| s.pressure)
        .max_by_key(|&p| severity(p))
        .unwrap_or(m.pressure_at_open);

    m.t_seen_launch = log.app("launch", m.chess_pid);
    m.t_seen_quit = log.app("quit", m.chess_pid);
    m.shrink = log.shrink(m.t_open);
    m.grow = log.grow(m.t_open);
    if let (Some(grow), Some((t_warm, charged))) = (m.grow, log.warm_end(m.t_open, t_stop)) {
        m.t_warm = Some(t_warm);
        let read = charged.0.saturating_sub(grow.from.0) as f64 / (1u64 << 30) as f64;
        m.warm_gib_per_s = Some(read / (t_warm - grow.done()));
    }
}

fn resident_bytes(map: &FileMap) -> io::Result<Bytes> {
    Ok(Bytes((map.resident_pages()? * page_size()) as u64))
}

/// Why a run that spanned `wall` seconds of wall clock and `monotonic` seconds of [`Instant`] is
/// void, or `None` when the two agree. `Instant` stops while the Mac sleeps and the wall clock
/// does not, so after a sleep the marks hold the sleep and the bench's limits never expired.
fn clock_gap(wall: f64, monotonic: f64) -> Option<String> {
    let gap = wall - monotonic;
    (gap.abs() > MAX_CLOCK_GAP.as_secs_f64()).then(|| {
        format!(
            "the wall clock moved {gap:.0} s against the monotonic clock: the system slept or \
             its clock was set"
        )
    })
}

pub(super) fn unix(t: SystemTime) -> f64 {
    t.duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

/// Calls `done` every `every` until it holds or `limit` passes, and at least once. Returns when it
/// first held.
pub(super) fn poll(
    limit: Duration,
    every: Duration,
    mut done: impl FnMut() -> bool,
) -> Option<SystemTime> {
    let deadline = Instant::now() + limit;
    loop {
        if done() {
            return Some(SystemTime::now());
        }
        if Instant::now() >= deadline {
            return None;
        }
        thread::sleep(every);
    }
}

fn is_chess(pid: i32) -> bool {
    pid_path(pid).is_ok_and(|p| p.ends_with(CHESS_EXE))
}

/// The pid of a Chess process that is not in `before`.
pub(super) fn find_new_chess(before: &HashSet<i32>) -> io::Result<Option<i32>> {
    let deadline = Instant::now() + PID_LIMIT;
    while Instant::now() < deadline {
        let found = list_pids()?
            .into_iter()
            .find(|pid| !before.contains(pid) && is_chess(*pid));
        if found.is_some() {
            return Ok(found);
        }
        thread::sleep(Duration::from_millis(2));
    }
    Ok(None)
}

/// Quits every running Chess, so each run launches a fresh one.
pub(super) fn quit_running_chess() -> io::Result<()> {
    for pid in list_pids()?.into_iter().filter(|&pid| is_chess(pid)) {
        Chess::arm(pid)?.quit()?;
    }
    Ok(())
}

/// A running Chess. Dropping it kills Chess if it still runs, so no exit path leaves it open.
pub(super) struct Chess {
    pid: i32,
    exit: ExitWatch,
    gone: bool,
}

impl Chess {
    pub(super) fn arm(pid: i32) -> io::Result<Self> {
        Ok(Self {
            pid,
            exit: ExitWatch::arm(pid)?,
            gone: false,
        })
    }

    /// Quits Chess with an Apple Event. If the request fails, or Chess still runs 5 s after it
    /// started, `osascript` and Chess are killed. One deadline covers both, so a hung Apple Event
    /// cannot stall for its own 120 s timeout.
    pub(super) fn quit(self) -> io::Result<Quit> {
        let mut request = Command::new("osascript");
        request.args(["-e", "tell application \"Chess\" to quit"]);
        self.quit_with(request)
    }

    fn quit_with(mut self, request: Command) -> io::Result<Quit> {
        let deadline = Instant::now() + QUIT_LIMIT;
        let (pid, exit) = (self.pid, &self.exit);
        let quit = thread::scope(|s| {
            // Blocked on the exit before the request goes out, so the stamp is when Chess exited,
            // not when `osascript` returned.
            let exited = s.spawn(|| exit.wait(QUIT_LIMIT + STOP_LIMIT));
            let sent = send(request, deadline);
            let on_request = matches!(sent, Ok(true))
                && poll(
                    deadline.saturating_duration_since(Instant::now()),
                    POLL,
                    || exited.is_finished(),
                )
                .is_some();
            if !on_request {
                let _ = signal(pid, libc::SIGKILL);
            }
            let at = exited
                .join()
                .map_err(|_| io::Error::other("the exit watch panicked"))??;
            sent?;
            Ok(match at {
                Some(at) if on_request => Quit::Exited(at),
                at => Quit::Killed(at),
            })
        });
        self.gone = matches!(quit, Ok(Quit::Exited(_) | Quit::Killed(Some(_))));
        quit
    }
}

/// How [`Chess::quit`] ended.
#[derive(Debug)]
pub(super) enum Quit {
    /// Chess exited on the request, at this time.
    Exited(SystemTime),
    /// The request failed, or Chess still ran 5 s after it, so Chess was killed. The time is its
    /// exit, or `None` if it still ran 15 s after the request.
    Killed(Option<SystemTime>),
}

/// Runs the quit request until `deadline`. Returns whether it succeeded; one still running at the
/// deadline is killed and counts as failed.
fn send(mut request: Command, deadline: Instant) -> io::Result<bool> {
    let mut request = request.stdout(Stdio::null()).spawn()?;
    loop {
        if let Some(status) = request.try_wait()? {
            return Ok(status.success());
        }
        if Instant::now() >= deadline {
            let _ = request.kill();
            let _ = request.wait();
            return Ok(false);
        }
        thread::sleep(POLL);
    }
}

impl Drop for Chess {
    fn drop(&mut self) {
        if !self.gone && signal(self.pid, libc::SIGKILL).is_ok() {
            let _ = self.exit.wait(STOP_LIMIT);
        }
    }
}

/// The `elastic run` child. Dropping it stops the child.
struct Runtime(Child);

impl Runtime {
    fn spawn(
        config: &Config,
        model: &Path,
        arm: Arm,
        events: &Path,
        socket: &Path,
    ) -> io::Result<Self> {
        let mut command = Command::new(&config.exe);
        command
            .arg("run")
            .arg("--model")
            .arg(model)
            .args(["--budget", &(config.budget.0 / MIB).to_string()])
            .args(["--grace", &GRACE.as_secs_f64().to_string()])
            .arg("--hold")
            .arg("--events")
            .arg(events)
            .arg("--socket")
            .arg(socket)
            .stdout(Stdio::null());
        if let Some(floor) = config.floor {
            command.args(["--floor", &(floor.0 / MIB).to_string()]);
        }
        if arm == Arm::Control {
            command.arg("--paused");
        }
        Ok(Self(command.spawn()?))
    }

    fn pid(&self) -> i32 {
        self.0.id().cast_signed()
    }

    /// Sends SIGTERM and waits, killing the child after 10 s. Returns whether it exited 0 on the
    /// SIGTERM, which is when it writes its final `hold` line.
    fn stop(&mut self) -> io::Result<bool> {
        if let Some(status) = self.0.try_wait()? {
            return Ok(status.success());
        }
        signal(self.pid(), libc::SIGTERM)?;
        let deadline = Instant::now() + STOP_LIMIT;
        while Instant::now() < deadline {
            if let Some(status) = self.0.try_wait()? {
                return Ok(status.success());
            }
            thread::sleep(POLL);
        }
        self.0.kill()?;
        self.0.wait()?;
        Ok(false)
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

/// The events file, parsed. Only the fields the bench reads.
#[derive(Debug, Default)]
struct Events {
    states: Vec<StateLine>,
    apps: Vec<AppLine>,
    /// The last line, when it is a `hold` line: what `elastic run` writes as it exits.
    final_hold: Option<HoldStats>,
}

#[derive(Deserialize)]
#[serde(tag = "line", rename_all = "lowercase")]
enum Line {
    State(StateLine),
    App(AppLine),
    Hold(HoldStats),
}

#[derive(Debug, Deserialize)]
struct StateLine {
    at: f64,
    floor: Bytes,
    charged: Bytes,
    warming: bool,
    last_resize: Option<ResizeLine>,
}

#[derive(Debug, Deserialize)]
struct ResizeLine {
    cause: CauseLine,
    #[serde(flatten)]
    resize: Resize,
}

#[derive(Debug, Deserialize)]
struct CauseLine {
    kind: String,
}

#[derive(Debug, Deserialize)]
struct AppLine {
    event: String,
    at: f64,
    pid: i32,
}

impl Events {
    /// Reads the file as it is now. A last line without its newline is still being written and
    /// is skipped. A missing file reads as empty.
    fn read(path: &Path) -> io::Result<Self> {
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(e),
        };
        Self::parse(&text)
    }

    fn parse(text: &str) -> io::Result<Self> {
        let complete = text.rfind('\n').map_or("", |end| &text[..end]);
        let mut events = Self::default();
        for line in complete.lines().filter(|l| !l.trim().is_empty()) {
            let line: Line = serde_json::from_str(line).map_err(io::Error::other)?;
            events.final_hold = None;
            match line {
                Line::State(state) => events.states.push(state),
                Line::App(app) => events.apps.push(app),
                Line::Hold(hold) => events.final_hold = Some(hold),
            }
        }
        Ok(events)
    }

    /// The watcher's time for `event` ("launch" or "quit") of `pid`.
    fn app(&self, event: &str, pid: i32) -> Option<f64> {
        self.apps
            .iter()
            .find(|a| a.event == event && a.pid == pid)
            .map(|a| a.at)
    }

    /// The index of the first state line that records a resize of `kind` made at or after
    /// `after`, and that resize.
    fn resize(&self, kind: &str, after: f64) -> Option<(usize, Resize)> {
        self.states.iter().enumerate().find_map(|(i, s)| {
            let r = s.last_resize.as_ref()?;
            (r.cause.kind == kind && r.resize.at >= after).then_some((i, r.resize))
        })
    }

    fn shrink(&self, after: f64) -> Option<Resize> {
        self.resize("game", after).map(|(_, r)| r)
    }

    fn grow(&self, after: f64) -> Option<Resize> {
        let shrink = self.shrink(after)?;
        self.resize("games_quit", shrink.at).map(|(_, r)| r)
    }

    /// When warming ended after the grow, and `charged` then: the first state line after the
    /// one that records the grow with `warming` false, written before `before`. `elastic run`
    /// writes a final state line with `warming` false as it exits on SIGTERM, so lines from
    /// `before`, the time of the SIGTERM, on do not count.
    fn warm_end(&self, after: f64, before: f64) -> Option<(f64, Bytes)> {
        let shrink = self.shrink(after)?;
        let (i, _) = self.resize("games_quit", shrink.at)?;
        self.states[i + 1..]
            .iter()
            .take_while(|s| s.at < before)
            .find(|s| !s.warming)
            .map(|s| (s.at, s.charged))
    }
}

const NOT_BEFORE_WINDOW: &str = "main runs whose shrink ended after the first window or missed \
                                 its deadline";
const LATE_WATCHER: &str = "main runs whose watcher saw the launch over 250 ms after Chess started";
const LATE_GROW: &str = "main runs whose grow started under grace after the exit or ended over \
                         grace + 0.5 s after it, or warming past 120 s";
const BROKEN: &str = "runs whose final hold line shows a hash mismatch or a get error";
const INCOMPLETE: &str = "runs missing a required events line or mark";
const OVER_FLOOR: &str = "shrinks with mincore at the window over floor + still pinned + 2 MiB";

/// The criteria of section 4 of the stage 3 design, and the verdict.
pub fn judge(runs: &[Run], grace: Duration) -> (Vec<Criterion>, Verdict) {
    let mains: Vec<(&Run, &Measured)> = runs
        .iter()
        .filter(|r| r.arm == Arm::Shrink)
        .filter_map(|r| r.counted().map(|m| (r, m)))
        .collect();
    let count =
        |bad: &dyn Fn(&Run, &Measured) -> bool| mains.iter().filter(|&&(r, m)| bad(r, m)).count();
    let not_before_window = count(&|_, m| {
        !m.shrink
            .is_some_and(|s| s.met_deadline && s.done() < m.t_window)
    });
    let late_watcher = count(&|_, m| {
        !m.watcher_latency()
            .is_some_and(|l| l <= MAX_WATCHER_LATENCY.as_secs_f64())
    });
    let late_grow = count(&|_, m| {
        let back = (grace + GROW_SLACK).as_secs_f64();
        let after_grace = m
            .grow
            .zip(m.t_exit)
            .is_some_and(|(g, exit)| g.at - exit >= grace.as_secs_f64());
        !(after_grace
            && m.grow_back().is_some_and(|g| g <= back)
            && m.warm_time()
                .is_some_and(|w| w <= WARM_END_LIMIT.as_secs_f64()))
    });
    let over_floor = count(&|r, m| match (m.shrink, r.floor) {
        (Some(s), Some(floor)) => {
            m.resident_at_alloc.0
                > floor
                    .0
                    .saturating_add(s.still_pinned.0)
                    .saturating_add(RESIDENT_SLACK.0)
        }
        _ => false,
    });
    // Every run that launched Chess, void or not, must leave a complete events file.
    let launched = || runs.iter().filter(|r| r.measured.is_some());
    // Hold errors count in every run that wrote a hold line, void or not.
    let broken = runs
        .iter()
        .filter(|r| {
            r.hold.as_ref().is_some_and(|h| {
                h.hash_mismatches > 0 || h.get_errors > 0 || h.too_large_after_shrink > 0
            })
        })
        .count();
    let incomplete = launched().filter(|r| !r.missing.is_empty()).count();

    let mut criteria = swap_criteria(
        runs.iter()
            .map(|r| (r.arm, r.counted().map(|m| m.swap_growth))),
    );
    let zero = |name: &'static str, n: usize| Criterion {
        name,
        value: n.to_string(),
        limit: "0".into(),
        pass: n == 0,
    };
    criteria.extend([
        zero(NOT_BEFORE_WINDOW, not_before_window),
        zero(LATE_WATCHER, late_watcher),
        zero(LATE_GROW, late_grow),
        zero(BROKEN, broken),
        zero(INCOMPLETE, incomplete),
        zero(OVER_FLOOR, over_floor),
    ]);
    let verdict = verdict(&criteria);
    (criteria, verdict)
}

impl Report {
    pub fn to_markdown(&self) -> String {
        let mut out = format!(
            "**Verdict: {:?}.** {} {:.0} MiB, {} tensors, budget {} MiB, floor {}, allocation \
             {} MiB, grace {:.0} s.\n\n",
            self.verdict,
            if self.synthetic {
                "Synthetic model"
            } else {
                "Model"
            },
            mib(self.file_len),
            self.tensors,
            self.budget.0 / MIB,
            self.floor
                .map_or("unknown".into(), |f| format!("{:.0} MiB", mib(f))),
            self.alloc.0 / MIB,
            self.grace_s,
        );
        out.push_str("| criterion | value | limit | result |\n|---|---|---|---|\n");
        for c in &self.criteria {
            out.push_str(&format!(
                "| {} | {} | {} | {} |\n",
                c.name,
                c.value,
                c.limit,
                if c.pass { "pass" } else { "**fail**" }
            ));
        }
        out.push_str(
            "\n| # | arm | warm s | idle drift MiB | swap at open MiB | free at open MiB \
             | pressure open → peak | load | watcher ms (from start / open) | shrink ms \
             | shrunk before window by ms | mincore at alloc MiB | free at alloc MiB | fill ms \
             | swap growth MiB | runtime read in alloc MiB | quit latency ms | grow-back s \
             | re-warm s (GiB/s) | hold hits / misses / reread MiB | too large after shrink \
             | errors | missing | void |\n\
             |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n",
        );
        let opt = |v: Option<f64>, scale: f64, digits: usize| {
            v.map_or("–".into(), |v| format!("{:.*}", digits, v * scale))
        };
        for (i, r) in self.runs.iter().enumerate() {
            let arm = match (r.arm, r.attempt) {
                (Arm::Control, 1) => "control",
                (Arm::Control, _) => "control (repeat)",
                (Arm::Shrink, 1) => "main",
                (Arm::Shrink, _) => "main (repeat)",
            };
            let (hold, too_large, errors) =
                r.hold
                    .as_ref()
                    .map_or(("–".into(), "–".into(), "–".into()), |h| {
                        (
                            format!("{} / {} / {:.0}", h.hits, h.misses, mib(h.reread)),
                            h.too_large_after_shrink.to_string(),
                            (h.hash_mismatches + h.get_errors).to_string(),
                        )
                    });
            let tail = format!(
                "{hold} | {too_large} | {errors} | {} | {} |",
                r.missing.join(", "),
                r.void.as_deref().unwrap_or("")
            );
            let head = format!("| {} | {arm} | {:.1} |", i + 1, r.warm_ms / 1e3);
            match &r.measured {
                Some(m) => out.push_str(&format!(
                    "{head} {:.0} | {:.0} | {:.0} | {:?} → {:?} | {:.1} | {} / {} | {} | {} | {:.0} | {:.0} | {:.0} | **{:.0}** | {:.0} | {} | {} | {} ({}) | {tail}\n",
                    mib(m.idle_drift),
                    mib(m.swap_at_open),
                    mib(m.free_at_open),
                    m.pressure_at_open,
                    m.peak_pressure,
                    m.load_average,
                    opt(m.watcher_latency(), 1e3, 0),
                    opt(m.t_seen_launch.map(|t| t - m.t_open), 1e3, 0),
                    m.shrink.map_or("–".into(), |s| s.took_ms.to_string()),
                    opt(m.shrink_margin(), 1e3, 0),
                    mib(m.resident_at_alloc),
                    mib(m.free_at_alloc),
                    m.alloc_fill_ms,
                    mib(m.swap_growth),
                    mib(m.runtime_disk_read),
                    opt(m.quit_latency(), 1e3, 0),
                    opt(m.grow_back(), 1.0, 2),
                    opt(m.warm_time(), 1.0, 1),
                    opt(m.warm_gib_per_s, 1.0, 2),
                )),
                None => out.push_str(&format!("{head}{} {tail}\n", " – |".repeat(16))),
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        elastic::{
            Cause,
            runtime::{EventLine, ResizeRecord, RuntimeState},
        },
        launches::{App, AppEvent},
    };

    /// The request kills the process, then takes a second to return, as `osascript` can when Chess
    /// exits before the Apple Event's reply. The exit is stamped when it happens, not on return.
    #[test]
    fn a_quit_stamps_the_exit_before_the_request_returns() {
        let mut child = Command::new("sleep").arg("30").spawn().unwrap();
        let pid = child.id().cast_signed();
        let mut request = Command::new("sh");
        request.args(["-c", &format!("kill {pid}; sleep 1")]);
        let start = SystemTime::now();
        let quit = Chess::arm(pid).unwrap().quit_with(request).unwrap();
        child.wait().unwrap();
        let Quit::Exited(at) = quit else {
            panic!("{quit:?}")
        };
        let after = at.duration_since(start).unwrap();
        assert!(
            after < Duration::from_millis(500),
            "stamped {after:?} after the request"
        );
    }

    /// A failed request kills the process at once, and its exit still has a time.
    #[test]
    fn a_failed_quit_kills_and_stamps_the_exit() {
        let mut child = Command::new("sleep").arg("30").spawn().unwrap();
        let pid = child.id().cast_signed();
        let start = Instant::now();
        let quit = Chess::arm(pid)
            .unwrap()
            .quit_with(Command::new("false"))
            .unwrap();
        child.wait().unwrap();
        assert!(matches!(quit, Quit::Killed(Some(_))), "{quit:?}");
        assert!(start.elapsed() < QUIT_LIMIT, "{:?}", start.elapsed());
    }

    /// A quit request can succeed just as its deadline passes, leaving no time to wait. Chess
    /// that already exited by then still counts as exited.
    #[test]
    fn a_poll_with_no_time_left_sees_what_already_happened() {
        assert!(poll(Duration::ZERO, POLL, || true).is_some());
    }

    const FLOOR: Bytes = Bytes(256 * MIB);
    const FULL: Bytes = Bytes(5120 * MIB);

    fn time(t: f64) -> SystemTime {
        UNIX_EPOCH + Duration::from_secs_f64(t)
    }

    fn state(at: f64, charged: u64, warming: bool, resize: Option<ResizeRecord>) -> String {
        let state = RuntimeState {
            seq: 0,
            at: time(at),
            budget: FULL,
            full: FULL,
            floor: FLOOR,
            charged: Bytes(charged * MIB),
            resident: Bytes(charged * MIB),
            pinned: Bytes(0),
            footprint: Bytes(0),
            pressure: PressureLevel::Normal,
            paused: false,
            games: Vec::new(),
            candidates: Vec::new(),
            games_file_error: None,
            last_resize: resize,
            warming,
        };
        serde_json::to_string(&EventLine::State(&state)).unwrap()
    }

    fn resize(at: f64, to: Bytes, cause: Cause) -> ResizeRecord {
        ResizeRecord {
            at: time(at),
            from: if to == FLOOR { FULL } else { FLOOR },
            to,
            cause,
            took_ms: 300,
            met_deadline: true,
            still_pinned: Bytes(0),
        }
    }

    fn app(launch: bool, at: f64) -> String {
        let app = App {
            pid: 42,
            bundle_id: None,
            name: "Chess".into(),
            path: "/System/Applications/Chess.app".into(),
            category: None,
            is_game: true,
        };
        let event = if launch {
            AppEvent::Launch { at: time(at), app }
        } else {
            AppEvent::Quit { at: time(at), app }
        };
        serde_json::to_string(&EventLine::App(&event)).unwrap()
    }

    fn hold(get_errors: u64) -> String {
        serde_json::to_string(&EventLine::Hold(HoldStats {
            hits: 10,
            get_errors,
            ..HoldStats::default()
        }))
        .unwrap()
    }

    /// What `elastic run` writes for a launch at 100.1, a quit at 110.1 and a grow 3 s later.
    fn main_log() -> String {
        let game = || Cause::Game {
            name: "Chess".into(),
        };
        let quit = || Cause::GamesQuit {
            name: "Chess".into(),
        };
        [
            state(90.0, 5000, false, None),
            hold(0),
            app(true, 100.1),
            state(100.5, 256, false, Some(resize(100.15, FLOOR, game()))),
            app(false, 110.1),
            state(113.2, 256, false, Some(resize(113.15, FULL, quit()))),
            state(114.0, 2000, true, Some(resize(113.15, FULL, quit()))),
            state(124.0, 5000, false, Some(resize(113.15, FULL, quit()))),
            state(125.0, 5000, false, Some(resize(113.15, FULL, quit()))),
            hold(0),
            String::new(),
        ]
        .join("\n")
    }

    #[test]
    fn reads_the_marks_from_what_elastic_run_writes() {
        let log = Events::parse(&main_log()).unwrap();
        assert_eq!(log.app("launch", 42), Some(100.1));
        assert_eq!(log.app("quit", 42), Some(110.1));
        let shrink = log.shrink(100.0).unwrap();
        assert_eq!((shrink.to, shrink.done()), (FLOOR, 100.45));
        assert_eq!(log.grow(100.0).unwrap().to, FULL);
        // Not the grow's own state line.
        assert_eq!(
            log.warm_end(100.0, f64::INFINITY),
            Some((124.0, Bytes(5000 * MIB)))
        );
        // The state line written on SIGTERM is not the end of a warm.
        assert_eq!(log.warm_end(100.0, 124.0), None);
        assert_eq!(log.states[0].floor, FLOOR);
        assert!(log.final_hold.is_some());
        // A warm that ends within one refresh never shows `warming` true.
        let fast = main_log().replacen("\"warming\":true", "\"warming\":false", 1);
        assert_eq!(
            Events::parse(&fast)
                .unwrap()
                .warm_end(100.0, f64::INFINITY)
                .map(|(t, _)| t),
            Some(114.0)
        );
        assert!(
            log.shrink(101.0).is_none(),
            "a resize before the open is not this run's"
        );
    }

    #[test]
    fn a_hold_line_counts_as_final_only_when_it_is_last() {
        let mut text = main_log();
        text.push_str(&state(126.0, 5000, false, None));
        text.push('\n');
        assert!(Events::parse(&text).unwrap().final_hold.is_none());
        // A line still being written is skipped, not an error.
        let partial = format!("{}{{\"line\":\"sta", main_log());
        assert!(Events::parse(&partial).unwrap().final_hold.is_some());
    }

    fn measured(growth: u64, main: bool) -> Measured {
        let log = Events::parse(&main_log()).unwrap();
        let mut m = Measured {
            chess_pid: 42,
            t_open: 100.0,
            t_start: 100.05,
            t_window: 101.3,
            t_exit: Some(110.05),
            resident_at_alloc: FLOOR,
            swap_growth: Bytes(growth * MIB),
            ..Measured::default()
        };
        if main {
            m.t_seen_launch = log.app("launch", 42);
            m.t_seen_quit = log.app("quit", 42);
            m.shrink = log.shrink(100.0);
            m.grow = log.grow(100.0);
            m.t_warm = log.warm_end(100.0, f64::INFINITY).map(|(t, _)| t);
        } else {
            m.t_seen_launch = Some(100.1);
            m.t_seen_quit = Some(110.1);
        }
        m
    }

    fn run(arm: Arm, growth: u64) -> Run {
        let m = measured(growth, arm == Arm::Shrink);
        Run {
            arm,
            attempt: 1,
            warm_ms: 0.0,
            resident_at_warm: Bytes(0),
            floor: Some(FLOOR),
            void: None,
            missing: missing_lines(arm, Some(&m), true),
            measured: Some(m),
            hold: Some(HoldStats::default()),
            samples: Vec::new(),
        }
    }

    fn session(control: [u64; 5], main: [u64; 5]) -> Vec<Run> {
        control
            .into_iter()
            .zip(main)
            .flat_map(|(c, s)| [run(Arm::Control, c), run(Arm::Shrink, s)])
            .collect()
    }

    fn verdict_of(runs: &[Run]) -> Verdict {
        judge(runs, GRACE).1
    }

    #[test]
    fn passes_when_mains_stay_flat_and_controls_swap() {
        let runs = session([300, 700, 1100, 400, 1000], [0, 0, 231, 0, 10]);
        assert_eq!(verdict_of(&runs), Verdict::Pass);
    }

    #[test]
    fn a_shrink_that_ends_after_the_first_window_fails() {
        let mut runs = session([300, 700, 1100, 400, 1000], [0; 5]);
        runs[3].measured.as_mut().unwrap().t_window = 100.4;
        assert_eq!(verdict_of(&runs), Verdict::Fail);
    }

    /// #168: a main run printed "shrunk before window by 991750 ms". The lid was shut, and the
    /// Mac slept about 16 minutes at a time between the shrink and the first window. The
    /// wall-clock marks counted the sleep and the bench's `Instant` limits did not.
    #[test]
    fn a_run_the_system_slept_through_is_void() {
        let void = clock_gap(68.0 + 976.0, 68.0).expect("a 976 s sleep voids the run");
        assert!(void.contains("976 s"), "{void}");
        assert!(
            clock_gap(60.0, 68.0).is_some(),
            "a clock set back voids it too"
        );
        assert_eq!(
            clock_gap(68.02, 68.0),
            None,
            "drift under a second does not"
        );
    }

    #[test]
    fn a_late_watcher_or_a_late_grow_fails() {
        let mut runs = session([300, 700, 1100, 400, 1000], [0; 5]);
        runs[1].measured.as_mut().unwrap().t_start = 99.8;
        assert_eq!(verdict_of(&runs), Verdict::Fail);
        let mut runs = session([300, 700, 1100, 400, 1000], [0; 5]);
        runs[1].measured.as_mut().unwrap().t_exit = Some(109.5);
        assert_eq!(verdict_of(&runs), Verdict::Fail);
    }

    /// The grow starts at 113.15 and ends at 113.45. An exit at 113.35 is a grow-back of
    /// 0.1 s, and one at 110.3 starts the grow 2.85 s after the exit, inside the 3 s grace.
    #[test]
    fn a_grow_inside_the_grace_fails() {
        for t_exit in [113.35, 110.3] {
            let mut runs = session([300, 700, 1100, 400, 1000], [0; 5]);
            runs[1].measured.as_mut().unwrap().t_exit = Some(t_exit);
            assert_eq!(verdict_of(&runs), Verdict::Fail, "exit at {t_exit}");
        }
    }

    #[test]
    fn a_get_error_or_a_missing_line_fails_even_in_a_control() {
        let mut runs = session([300, 700, 1100, 400, 1000], [0; 5]);
        runs[0].hold.as_mut().unwrap().get_errors = 1;
        assert_eq!(verdict_of(&runs), Verdict::Fail);
        let mut runs = session([300, 700, 1100, 400, 1000], [0; 5]);
        runs[0].hold = None;
        runs[0].missing = missing_lines(Arm::Control, runs[0].measured.as_ref(), false);
        assert_eq!(verdict_of(&runs), Verdict::Fail);
    }

    #[test]
    fn a_too_large_after_shrink_fails_like_a_get_error() {
        let mut runs = session([300, 700, 1100, 400, 1000], [0; 5]);
        runs[1].hold.as_mut().unwrap().too_large_after_shrink = 1;
        assert_eq!(verdict_of(&runs), Verdict::Fail);
    }

    #[test]
    fn a_void_run_with_a_hash_mismatch_fails_the_session() {
        let mut runs = session([300, 700, 1100, 400, 1000], [0; 5]);
        let mut void = run(Arm::Control, 0);
        (void.void, void.measured, void.missing) = (Some("timeout".into()), None, Vec::new());
        void.hold.as_mut().unwrap().hash_mismatches = 1;
        runs.push(void);
        assert_eq!(verdict_of(&runs), Verdict::Fail);
    }

    #[test]
    fn a_synthetic_path_that_already_exists_is_left_alone() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("elastic-resize-{}.gguf", process::id()));
        fs::write(&path, b"mine").unwrap();
        let config = Config {
            model: None,
            synth_size: Bytes(MIB),
            budget: Bytes(MIB),
            floor: None,
            alloc: Bytes(MIB),
            pairs: 1,
            exe: PathBuf::new(),
            dir,
        };
        // SAFETY: the run fails before it maps anything, since the synthetic path already exists.
        assert!(unsafe { super::run(&config, |_| {}) }.is_err());
        assert_eq!(fs::read(&path).unwrap(), b"mine");
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_main_run_needs_both_resizes() {
        let mut m = measured(0, true);
        m.grow = None;
        assert_eq!(
            missing_lines(Arm::Shrink, Some(&m), true),
            vec!["grow resize"]
        );
        assert!(missing_lines(Arm::Control, Some(&measured(0, false)), true).is_empty());
    }

    #[test]
    fn weak_controls_void_the_session() {
        let runs = session([0, 100, 300, 0, 50], [0; 5]);
        assert_eq!(verdict_of(&runs), Verdict::Void);
    }

    #[test]
    fn runs_void_at_the_warm_fail_the_session_past_two() {
        let mut runs = session([300, 700, 1100, 400, 1000], [0; 5]);
        let mut void = run(Arm::Control, 0);
        (void.void, void.measured, void.hold, void.missing) =
            (Some("mincore".into()), None, None, Vec::new());
        runs.push(void.clone());
        assert_eq!(verdict_of(&runs), Verdict::Pass);
        runs.extend([void.clone(), void]);
        assert_eq!(verdict_of(&runs), Verdict::Fail);
    }
}
