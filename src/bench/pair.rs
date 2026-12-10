//! Stage 3 unit 2: does a shrink with the real [`Loader`] let a second process allocate without
//! swap growing?
//!
//! This process is the runtime. It opens the loader on a model file with a large budget and runs a
//! hold client that keeps calling `get` on the tensors that fit the budget, so the hit path reads
//! back any page the kernel takes. Once `mincore` shows the budget resident, a sampler reads
//! `vm.swapusage`, free pages, the compressor and the pressure level every 20 ms. After an idle
//! window, a shrink run calls [`Loader::set_budget`] with the floor, and a control run does not.
//! Both then start a child process that maps anonymous memory, fills it with incompressible data
//! and holds it. Swap growth is the largest swap reading from the shrink point to 2 s after the
//! child exits, minus the reading at the shrink point.
//!
//! A session alternates control and shrink runs, starting with a control, as section 4 of the
//! stage 3 design requires.

use std::{
    fs::File,
    io::{self, BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::Mutex,
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    thread,
    time::{Duration, Instant},
};

use serde::Serialize;

use super::release::{Stat, word};
use super::serve::{RESIDENT_SLACK, hash, load_err};
use super::sys::load_average;
use crate::gguf::{self, TensorId};
use crate::loader::{
    Budget, Loader, TensorRef,
    ledger::PAGE_SIZE,
    policy::Lru,
    sys::Anon,
    trace::{TraceKind, TraceSink},
};
use crate::stats::{Bytes, PressureLevel, SystemMemory, process_disk_read, self_footprint};

const MIB: u64 = 1 << 20;
const SAMPLE_EVERY: Duration = Duration::from_millis(20);
pub(crate) const WARM_LIMIT: Duration = Duration::from_secs(60);
/// The share of the budget `mincore` must read before the idle window starts.
pub(crate) const WARM_SHARE: f64 = 0.9;
pub(crate) const IDLE: Duration = Duration::from_secs(5);
const ALLOC_HOLD: Duration = Duration::from_secs(4);
pub(crate) const AFTER_ALLOC: Duration = Duration::from_secs(2);
const SHRINK_DEADLINE: Duration = Duration::from_secs(2);
pub(crate) const BETWEEN_RUNS: Duration = Duration::from_secs(5);
/// The smallest floor, as `elastic run --floor` defaults it.
const MIN_FLOOR: Bytes = Bytes(256 * MIB);

/// A run is void when swap moved more than this in the idle window.
pub const MAX_IDLE_DRIFT: Bytes = Bytes(128 * MIB);
/// A session with more void runs than this fails.
pub const MAX_VOID_RUNS: usize = 2;
/// Valid runs a session needs in each arm (section 4 of the design) before it can pass.
pub const REQUIRED_RUNS: usize = 5;
pub const MAX_MAIN_MEDIAN: Bytes = Bytes(64 * MIB);
pub const MAX_MAIN_RUN: Bytes = Bytes(256 * MIB);
/// Below this the controls could not have failed, so the session is void.
pub const MIN_CONTROL_MEDIAN: Bytes = Bytes(256 * MIB);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Arm {
    /// The runtime keeps its budget while the allocation runs.
    Control,
    /// The runtime shrinks to the floor just before the allocation.
    Shrink,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub model: PathBuf,
    pub budget: Bytes,
    /// `None` picks the larger of the largest tensor and 256 MiB.
    pub floor: Option<Bytes>,
    pub alloc: Bytes,
    pub pairs: usize,
    /// This binary, which runs the allocator as `elastic bench alloc`.
    pub exe: PathBuf,
}

/// One reading of system memory. `ms` counts from the loader's open.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Sample {
    pub ms: f64,
    pub swap_used: Bytes,
    pub free: Bytes,
    pub compressor: Bytes,
    pub pressure: PressureLevel,
}

impl Sample {
    pub(crate) fn read(start: Instant) -> io::Result<Self> {
        let m = SystemMemory::read()?;
        Ok(Self {
            ms: ms(start.elapsed()),
            swap_used: m.swap.used,
            free: m.free.to_bytes(m.page_size),
            compressor: m.compressor.to_bytes(m.page_size),
            pressure: m.pressure,
        })
    }
}

/// What the hold client did over the whole run. Hits and misses come from the loader's trace.
#[derive(Clone, Debug, Default, Serialize)]
pub struct HoldStats {
    pub passes: u64,
    pub hits: u64,
    pub misses: u64,
    /// Hits that found pages the kernel had taken and read them back.
    pub stolen: u64,
    pub hash_mismatches: u64,
    pub get_errors: u64,
    pub first_error: Option<String>,
}

/// What the loader's shrink returned.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Shrink {
    pub took_ms: f64,
    pub met_deadline: bool,
    pub charged_after: Bytes,
    pub still_pinned: Bytes,
}

/// The measured part of a run. Times are `ms` on the samples' clock.
#[derive(Clone, Debug, Serialize)]
pub struct Measured {
    pub idle_start_ms: f64,
    /// The shrink point: just before `set_budget` in a shrink run, at the same step in a control.
    pub t0_ms: f64,
    pub alloc_start_ms: f64,
    pub alloc_end_ms: f64,
    pub end_ms: f64,
    pub load_average: f64,
    /// Largest minus smallest swap reading in the idle window.
    pub idle_drift: Bytes,
    pub swap_at_t0: Bytes,
    pub free_at_t0: Bytes,
    pub pressure_at_t0: PressureLevel,
    pub shrink: Option<Shrink>,
    /// `mincore` of the whole file just before the allocation starts.
    pub resident_at_alloc: Bytes,
    pub free_at_alloc: Bytes,
    pub alloc_fill_ms: f64,
    /// The allocator's own footprint once it filled its memory.
    pub alloc_footprint: Bytes,
    /// Successful `get`s the hold client completed while the allocation ran.
    pub gets_in_alloc: u64,
    pub swap_growth: Bytes,
    pub peak_pressure: PressureLevel,
    /// Bytes this process read from storage from `t0` to the end, which is the hold client's reads
    /// of pages the kernel took and, after a shrink, its reads of the floor's tensors.
    pub holder_disk_read: Bytes,
}

#[derive(Clone, Debug, Serialize)]
pub struct Run {
    pub arm: Arm,
    /// 2 for the repeat of a void run.
    pub attempt: u8,
    pub warm_ms: f64,
    /// `mincore` when the warm ended, or when it gave up.
    pub resident_at_warm: Bytes,
    pub void: Option<String>,
    pub measured: Option<Measured>,
    pub hold: HoldStats,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Verdict {
    Pass,
    Fail,
    /// Fewer than [`REQUIRED_RUNS`] valid runs in an arm, so nothing can be concluded.
    Incomplete,
    /// The controls did not grow swap enough for the check to fail.
    Void,
}

#[derive(Clone, Debug, Serialize)]
pub struct Criterion {
    pub name: &'static str,
    pub value: String,
    pub limit: String,
    pub pass: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub model: PathBuf,
    pub file_len: Bytes,
    pub tensors: usize,
    pub budget: Bytes,
    pub floor: Bytes,
    pub alloc: Bytes,
    pub runs: Vec<Run>,
    pub criteria: Vec<Criterion>,
    pub verdict: Verdict,
}

/// Runs `config.pairs` control and shrink runs, alternated. A void run is repeated once.
///
/// # Safety
///
/// `config.model` must not be truncated or rewritten until `run` returns, `on_run` included. The
/// bench reads it through a shared mapping, as [`Loader::open`] does.
pub unsafe fn run(config: &Config, mut on_run: impl FnMut(&Run)) -> io::Result<Report> {
    let index = gguf::parse(&File::open(&config.model)?).map_err(io::Error::other)?;
    let mut hot: Vec<(TensorId, u64, u64)> = index
        .iter()
        .map(|(id, t)| {
            let pages = (t.offset + t.len.0).div_ceil(PAGE_SIZE) - t.offset / PAGE_SIZE;
            (id, t.offset, pages * PAGE_SIZE)
        })
        .collect();
    hot.sort_by_key(|&(_, offset, _)| offset);
    let hot: Vec<(TensorId, u64)> = hot.into_iter().map(|(id, _, len)| (id, len)).collect();
    let largest = hot.iter().map(|&(_, len)| len).max().unwrap_or(0);
    let floor = config.floor.unwrap_or(Bytes(largest.max(MIN_FLOOR.0)));
    let file_len = index.file_len();
    validate(&hot, floor, config.budget, file_len)?;

    let mut runs = Vec::new();
    for _ in 0..config.pairs {
        for arm in [Arm::Control, Arm::Shrink] {
            for attempt in 1..=2 {
                if !runs.is_empty() {
                    thread::sleep(BETWEEN_RUNS);
                }
                // SAFETY: this function's caller keeps the model file unchanged.
                let run = unsafe { run_one(config, floor, &hot, arm, attempt) }?;
                on_run(&run);
                let void = run.void.is_some();
                runs.push(run);
                if !void {
                    break;
                }
            }
        }
    }
    let (criteria, verdict) = judge(&runs, floor);
    Ok(Report {
        model: config.model.clone(),
        file_len,
        tensors: hot.len(),
        budget: config.budget,
        floor,
        alloc: config.alloc,
        runs,
        criteria,
        verdict,
    })
}

/// Rejects sizes that cannot make a run: the floor must serve at least the first tensor, or the
/// hold client has nothing to read after the shrink.
fn validate(
    hot: &[(TensorId, u64)],
    floor: Bytes,
    budget: Bytes,
    file_len: Bytes,
) -> io::Result<()> {
    let invalid = |msg: String| Err(io::Error::new(io::ErrorKind::InvalidInput, msg));
    if budget.0 >= file_len.0 || floor >= budget {
        return invalid(format!(
            "need floor < budget < file length; got {} < {} < {} MiB",
            floor.0 / MIB,
            budget.0 / MIB,
            file_len.0 / MIB
        ));
    }
    if fitting(hot, floor.0).is_empty() {
        return invalid(format!(
            "floor {} MiB is smaller than the first tensor ({} MiB), so the hold client would \
             have nothing to read after the shrink",
            floor.0 / MIB,
            hot.first().map_or(0, |&(_, len)| len.div_ceil(MIB))
        ));
    }
    Ok(())
}

#[derive(Default)]
struct HoldCounters {
    passes: AtomicU64,
    gets: AtomicU64,
    mismatches: AtomicU64,
    errors: AtomicU64,
    first_error: Mutex<Option<String>>,
}

/// # Safety
///
/// As for [`run`].
unsafe fn run_one(
    config: &Config,
    floor: Bytes,
    hot: &[(TensorId, u64)],
    arm: Arm,
    attempt: u8,
) -> io::Result<Run> {
    // SAFETY: the caller keeps the model file unchanged while the loader lives.
    let loader =
        unsafe { Loader::open(&config.model, Budget(config.budget), Box::new(Lru::new())) }
            .map_err(load_err)?;
    loader.record(TraceSink::new());
    let start = Instant::now();
    let counters = HoldCounters::default();
    let stop_hold = AtomicBool::new(false);
    let stop_sampler = AtomicBool::new(false);

    let (warm, measured, samples) = thread::scope(|s| {
        let holder = s.spawn(|| hold(&loader, hot, &stop_hold, &counters));
        let warm = wait_for_warm(&loader, config.budget, start);
        let (measured, samples) = match warm {
            Ok((_, _, true)) => {
                let sampler = s.spawn(|| sample(start, &stop_sampler));
                let measured = measure(config, floor, arm, &loader, start, &counters);
                stop_sampler.store(true, Ordering::Relaxed);
                let samples = sampler.join().expect("sampler panicked");
                (Some(measured), samples)
            }
            _ => (None, Ok(Vec::new())),
        };
        stop_hold.store(true, Ordering::Relaxed);
        holder.join().expect("hold client panicked");
        (warm, measured, samples)
    });
    let (warm_ms, resident_at_warm, warmed) = warm?;
    let samples = samples?;
    let mut measured = measured.transpose()?;
    if let Some(m) = &mut measured {
        finish(m, &samples);
    }

    let mut hold = HoldStats {
        passes: counters.passes.load(Ordering::Relaxed),
        hash_mismatches: counters.mismatches.load(Ordering::Relaxed),
        get_errors: counters.errors.load(Ordering::Relaxed),
        first_error: counters.first_error.into_inner().unwrap_or_default(),
        ..HoldStats::default()
    };
    for event in loader
        .take_trace()
        .map(|t| t.events().to_vec())
        .unwrap_or_default()
    {
        match event.kind {
            TraceKind::Hit => hold.hits += 1,
            TraceKind::Miss => hold.misses += 1,
            TraceKind::Stolen => hold.stolen += 1,
            TraceKind::Prefetch | TraceKind::Evict => {}
        }
    }

    let void = if !warmed {
        Some(format!(
            "mincore read {} of {} MiB after {:.0} s",
            resident_at_warm.0 / MIB,
            config.budget.0 / MIB,
            warm_ms / 1e3
        ))
    } else {
        measured.as_ref().and_then(|m| {
            if m.idle_drift > MAX_IDLE_DRIFT {
                Some(format!("idle drift {} MiB", m.idle_drift.0 / MIB))
            } else if m.gets_in_alloc == 0 {
                Some("the hold client completed no gets during the allocation".into())
            } else {
                None
            }
        })
    };
    Ok(Run {
        arm,
        attempt,
        warm_ms,
        resident_at_warm,
        void,
        measured,
        hold,
        samples,
    })
}

/// Waits until `mincore` reads at least 90% of the budget. Returns the time taken, the last
/// reading, and whether it got there within the limit.
fn wait_for_warm(loader: &Loader, budget: Bytes, start: Instant) -> io::Result<(f64, Bytes, bool)> {
    loop {
        let resident = loader.resident_bytes()?;
        if resident.0 as f64 >= WARM_SHARE * budget.0 as f64 {
            return Ok((ms(start.elapsed()), resident, true));
        }
        if start.elapsed() > WARM_LIMIT {
            return Ok((ms(start.elapsed()), resident, false));
        }
        thread::sleep(Duration::from_millis(250));
    }
}

/// The idle window, the shrink or its absence, the allocation and the 2 s after it. Swap growth
/// and drift are filled in by [`finish`] once the samples are in.
fn measure(
    config: &Config,
    floor: Bytes,
    arm: Arm,
    loader: &Loader,
    start: Instant,
    counters: &HoldCounters,
) -> io::Result<Measured> {
    let idle_start_ms = ms(start.elapsed());
    thread::sleep(IDLE);

    let at_t0 = Sample::read(start)?;
    let disk_before = process_disk_read(std::process::id().cast_signed())?;
    let load = load_average()?;
    let shrink = match arm {
        Arm::Control => None,
        Arm::Shrink => {
            let r = loader
                .set_budget(Budget(floor), Instant::now() + SHRINK_DEADLINE)
                .map_err(load_err)?;
            Some(Shrink {
                took_ms: ms(r.took),
                met_deadline: r.met_deadline,
                charged_after: r.charged_after,
                still_pinned: r.still_pinned,
            })
        }
    };
    let resident_at_alloc = loader.resident_bytes()?;
    let free_at_alloc = Sample::read(start)?.free;

    let alloc_start_ms = ms(start.elapsed());
    let gets_before = counters.gets.load(Ordering::Relaxed);
    let (alloc_fill_ms, alloc_footprint) = Allocator::spawn(&config.exe, config.alloc)?.wait()?;
    let alloc_end_ms = ms(start.elapsed());
    let gets_in_alloc = counters.gets.load(Ordering::Relaxed) - gets_before;
    thread::sleep(AFTER_ALLOC);
    let end_ms = ms(start.elapsed());
    let disk_after = process_disk_read(std::process::id().cast_signed())?;

    Ok(Measured {
        idle_start_ms,
        t0_ms: at_t0.ms,
        alloc_start_ms,
        alloc_end_ms,
        end_ms,
        load_average: load,
        idle_drift: Bytes(0),
        swap_at_t0: at_t0.swap_used,
        free_at_t0: at_t0.free,
        pressure_at_t0: at_t0.pressure,
        shrink,
        resident_at_alloc,
        free_at_alloc,
        alloc_fill_ms,
        alloc_footprint,
        gets_in_alloc,
        swap_growth: Bytes(0),
        peak_pressure: at_t0.pressure,
        holder_disk_read: Bytes(disk_after.0.saturating_sub(disk_before.0)),
    })
}

/// Fills in the numbers that come from the samples.
fn finish(m: &mut Measured, samples: &[Sample]) {
    let idle = samples
        .iter()
        .filter(|s| (m.idle_start_ms..=m.t0_ms).contains(&s.ms))
        .map(|s| s.swap_used.0);
    let (lo, hi) = idle.fold((u64::MAX, 0), |(lo, hi), v| (lo.min(v), hi.max(v)));
    m.idle_drift = Bytes(hi.saturating_sub(lo));
    let window: Vec<&Sample> = samples
        .iter()
        .filter(|s| (m.t0_ms..=m.end_ms).contains(&s.ms))
        .collect();
    let peak = window.iter().map(|s| s.swap_used.0).max().unwrap_or(0);
    m.swap_growth = Bytes(peak.saturating_sub(m.swap_at_t0.0));
    m.peak_pressure = window
        .iter()
        .map(|s| s.pressure)
        .max_by_key(|&p| severity(p))
        .unwrap_or(m.pressure_at_t0);
}

pub(crate) fn severity(p: PressureLevel) -> u8 {
    match p {
        PressureLevel::Normal => 0,
        PressureLevel::Warn => 1,
        PressureLevel::Critical => 2,
    }
}

/// The tensors, in file order, whose page-rounded lengths add up to at most `budget`.
fn fitting(hot: &[(TensorId, u64)], budget: u64) -> &[(TensorId, u64)] {
    let mut used = 0;
    let n = hot
        .iter()
        .take_while(|&&(_, len)| {
            used += len;
            used <= budget
        })
        .count();
    &hot[..n]
}

/// The hold client: passes over the tensors that fit the current budget, calling `get` on each
/// and checking its hash against the first read. A pass ends early when the budget changes.
fn hold(loader: &Loader, hot: &[(TensorId, u64)], stop: &AtomicBool, counters: &HoldCounters) {
    let mut hashes: Vec<Option<u64>> = vec![None; loader.index().len()];
    let ids: Vec<TensorRef> = loader.tensors().map(|(id, _)| id).collect();
    while !stop.load(Ordering::Relaxed) {
        let budget = loader.usage().budget;
        for &(id, _) in fitting(hot, budget) {
            if stop.load(Ordering::Relaxed) || loader.usage().budget != budget {
                break;
            }
            match loader.get(ids[id.index()]) {
                Ok(guard) => {
                    counters.gets.fetch_add(1, Ordering::Relaxed);
                    let h = hash(&guard);
                    match hashes[id.0 as usize] {
                        None => hashes[id.0 as usize] = Some(h),
                        Some(first) if first != h => {
                            counters.mismatches.fetch_add(1, Ordering::Relaxed);
                        }
                        Some(_) => {}
                    }
                }
                Err(e) => {
                    counters.errors.fetch_add(1, Ordering::Relaxed);
                    let mut first = counters
                        .first_error
                        .lock()
                        .unwrap_or_else(|p| p.into_inner());
                    first.get_or_insert_with(|| e.to_string());
                }
            }
        }
        counters.passes.fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) fn sample(start: Instant, stop: &AtomicBool) -> io::Result<Vec<Sample>> {
    let mut samples = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        samples.push(Sample::read(start)?);
        thread::sleep(SAMPLE_EVERY);
    }
    Ok(samples)
}

/// A running `elastic bench alloc` child.
pub(crate) struct Allocator(Child);

impl Allocator {
    pub(crate) fn spawn(exe: &Path, size: Bytes) -> io::Result<Self> {
        let child = Command::new(exe)
            .args([
                "bench",
                "alloc",
                "--mib",
                &(size.0 / MIB).to_string(),
                "--hold-ms",
                &ALLOC_HOLD.as_millis().to_string(),
            ])
            .stdout(Stdio::piped())
            .spawn()?;
        Ok(Self(child))
    }

    /// Waits for the child to exit. Returns its fill time and footprint.
    pub(crate) fn wait(mut self) -> io::Result<(f64, Bytes)> {
        let mut line = String::new();
        let stdout = self.0.stdout.take().expect("stdout is piped");
        BufReader::new(stdout).read_line(&mut line)?;
        let status = self.0.wait()?;
        let parsed = match line.split_whitespace().collect::<Vec<_>>()[..] {
            ["filled", fill, "footprint", bytes] => fill.parse().ok().zip(bytes.parse().ok()),
            _ => None,
        };
        match parsed {
            Some((fill, bytes)) if status.success() => Ok((fill, Bytes(bytes))),
            _ => Err(io::Error::other(format!(
                "allocator exited with {status} after printing {line:?}"
            ))),
        }
    }
}

impl Drop for Allocator {
    /// Kills a child that `wait` did not reap, so no allocation outlives the bench.
    fn drop(&mut self) {
        if let Ok(None) = self.0.try_wait() {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

/// The allocator's body: maps `size` bytes of anonymous memory, fills every word with
/// incompressible data, prints `filled <ms> footprint <bytes>`, holds the memory for `hold`, and
/// exits.
pub fn alloc(size: Bytes, hold: Duration) -> io::Result<()> {
    let start = Instant::now();
    let mut region = Anon::map(usize::try_from(size.0).map_err(io::Error::other)?)?;
    let seed = u64::from(std::process::id()) ^ start.elapsed().as_nanos() as u64;
    for (i, w) in region.words_mut().iter_mut().enumerate() {
        *w = word(seed, i as u64);
    }
    let fill_ms = ms(start.elapsed());
    let footprint = self_footprint()?;
    let mut stdout = io::stdout();
    writeln!(stdout, "filled {fill_ms:.1} footprint {}", footprint.0)?;
    stdout.flush()?;
    thread::sleep(hold);
    region.unmap()
}

pub(crate) fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

pub(crate) fn mib(b: Bytes) -> f64 {
    b.0 as f64 / MIB as f64
}

const CONTROL_GROWTH: &str = "median swap growth, control runs";
const VALID_SHRINKS: &str = "valid shrink runs";
const VALID_CONTROLS: &str = "valid control runs";

/// The swap criteria of section 4 of the stage 3 design, shared by `bench pair` and `bench
/// resize`. Each run gives its arm and its swap growth, or `None` when it was void.
pub fn swap_criteria(runs: impl IntoIterator<Item = (Arm, Option<Bytes>)>) -> Vec<Criterion> {
    let runs: Vec<(Arm, Option<Bytes>)> = runs.into_iter().collect();
    let growth = |arm: Arm| {
        Stat::of(
            runs.iter()
                .filter(|&&(a, _)| a == arm)
                .filter_map(|&(_, g)| g)
                .map(mib),
        )
    };
    let shown = |s: Option<Stat>| {
        s.map_or("no runs".into(), |s| {
            format!("{:.0} MiB ({:.0}–{:.0})", s.median, s.min, s.max)
        })
    };
    let valid = |arm: Arm| {
        runs.iter()
            .filter(|&&(a, g)| a == arm && g.is_some())
            .count()
    };
    let main = growth(Arm::Shrink);
    let control = growth(Arm::Control);
    let voids = runs.iter().filter(|(_, g)| g.is_none()).count();
    let (valid_shrinks, valid_controls) = (valid(Arm::Shrink), valid(Arm::Control));
    vec![
        Criterion {
            name: "median swap growth, shrink runs",
            value: shown(main),
            limit: format!("≤ {} MiB", MAX_MAIN_MEDIAN.0 / MIB),
            pass: main.is_some_and(|s| s.median <= mib(MAX_MAIN_MEDIAN)),
        },
        Criterion {
            name: "largest swap growth, shrink runs",
            value: main.map_or("no runs".into(), |s| format!("{:.0} MiB", s.max)),
            limit: format!("≤ {} MiB", MAX_MAIN_RUN.0 / MIB),
            pass: main.is_some_and(|s| s.max <= mib(MAX_MAIN_RUN)),
        },
        Criterion {
            name: CONTROL_GROWTH,
            value: shown(control),
            limit: format!(
                "≥ {} MiB, or the session is void",
                MIN_CONTROL_MEDIAN.0 / MIB
            ),
            pass: control.is_some_and(|s| s.median >= mib(MIN_CONTROL_MEDIAN)),
        },
        Criterion {
            name: VALID_SHRINKS,
            value: valid_shrinks.to_string(),
            limit: format!("≥ {REQUIRED_RUNS}"),
            pass: valid_shrinks >= REQUIRED_RUNS,
        },
        Criterion {
            name: VALID_CONTROLS,
            value: valid_controls.to_string(),
            limit: format!("≥ {REQUIRED_RUNS}"),
            pass: valid_controls >= REQUIRED_RUNS,
        },
        Criterion {
            name: "void runs",
            value: voids.to_string(),
            limit: format!("≤ {MAX_VOID_RUNS}"),
            pass: voids <= MAX_VOID_RUNS,
        },
    ]
}

/// The verdict from [`swap_criteria`] plus a bench's own criteria. Too few valid runs or weak
/// controls end the session short of a verdict only when every other criterion passes.
pub fn verdict(criteria: &[Criterion]) -> Verdict {
    let passed = |name: &str| criteria.iter().any(|c| c.name == name && c.pass);
    let others_pass = criteria
        .iter()
        .all(|c| c.pass || [CONTROL_GROWTH, VALID_SHRINKS, VALID_CONTROLS].contains(&c.name));
    let complete = passed(VALID_SHRINKS) && passed(VALID_CONTROLS);
    match (others_pass, complete, passed(CONTROL_GROWTH)) {
        (false, _, _) => Verdict::Fail,
        (true, false, _) => Verdict::Incomplete,
        (true, true, false) => Verdict::Void,
        (true, true, true) => Verdict::Pass,
    }
}

/// The criteria of section 4 of the stage 3 design that this bench can check, and the verdict.
pub fn judge(runs: &[Run], floor: Bytes) -> (Vec<Criterion>, Verdict) {
    let shrinks: Vec<(&Measured, Shrink)> = runs
        .iter()
        .filter_map(Run::counted)
        .filter_map(|m| m.shrink.map(|s| (m, s)))
        .collect();
    let over_floor = shrinks
        .iter()
        .filter(|(m, s)| {
            m.resident_at_alloc.0
                > floor
                    .0
                    .saturating_add(s.still_pinned.0)
                    .saturating_add(RESIDENT_SLACK.0)
        })
        .count();
    let late = shrinks.iter().filter(|(_, s)| !s.met_deadline).count();
    let broken = runs
        .iter()
        .filter(|r| r.hold.hash_mismatches > 0 || r.hold.get_errors > 0)
        .count();

    let mut criteria = swap_criteria(
        runs.iter()
            .map(|r| (r.arm, r.counted().map(|m| m.swap_growth))),
    );
    criteria.extend([
        Criterion {
            name: "runs with a hash mismatch or a get error",
            value: broken.to_string(),
            limit: "0".into(),
            pass: broken == 0,
        },
        Criterion {
            name: "shrinks past the deadline",
            value: late.to_string(),
            limit: "0".into(),
            pass: late == 0,
        },
        Criterion {
            name: "shrinks with mincore over floor + still pinned + 2 MiB",
            value: over_floor.to_string(),
            limit: "0".into(),
            pass: over_floor == 0,
        },
    ]);
    let verdict = verdict(&criteria);
    (criteria, verdict)
}

impl Report {
    pub fn to_markdown(&self) -> String {
        let mut out = format!(
            "**Verdict: {:?}.** File {:.0} MiB, {} tensors, budget {} MiB, floor {:.0} MiB, \
             allocation {} MiB.\n\n",
            self.verdict,
            mib(self.file_len),
            self.tensors,
            self.budget.0 / MIB,
            mib(self.floor),
            self.alloc.0 / MIB,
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
            "\n| # | arm | warm s | resident at warm MiB | idle drift MiB | swap at t0 MiB | free at t0 MiB \
             | pressure t0 → peak | load | shrink ms | mincore at alloc MiB | free at alloc MiB \
             | fill ms | swap growth MiB | holder disk read MiB | hits / misses / stolen | errors | void |\n\
             |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n",
        );
        for (i, r) in self.runs.iter().enumerate() {
            let arm = format!(
                "{:?}{}",
                r.arm,
                if r.attempt > 1 { " (repeat)" } else { "" }
            );
            let errors = r.hold.hash_mismatches + r.hold.get_errors;
            let hold = format!("{} / {} / {}", r.hold.hits, r.hold.misses, r.hold.stolen);
            let void = r.void.as_deref().unwrap_or("");
            let head = format!(
                "| {} | {arm} | {:.1} | {:.0} |",
                i + 1,
                r.warm_ms / 1e3,
                mib(r.resident_at_warm)
            );
            match &r.measured {
                Some(m) => out.push_str(&format!(
                    "{head} {:.0} | {:.0} | {:.0} | {:?} → {:?} | {:.1} | {} | {:.0} | {:.0} | {:.0} | **{:.0}** | {:.0} | {hold} | {errors} | {void} |\n",
                    mib(m.idle_drift),
                    mib(m.swap_at_t0),
                    mib(m.free_at_t0),
                    m.pressure_at_t0,
                    m.peak_pressure,
                    m.load_average,
                    m.shrink.map_or("–".into(), |s| format!("{:.0}", s.took_ms)),
                    mib(m.resident_at_alloc),
                    mib(m.free_at_alloc),
                    m.alloc_fill_ms,
                    mib(m.swap_growth),
                    mib(m.holder_disk_read),
                )),
                None => out.push_str(&format!(
                    "{head} – | – | – | – | – | – | – | – | – | – | – | {hold} | {errors} | {void} |\n"
                )),
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(arm: Arm, growth_mib: u64) -> Run {
        Run {
            arm,
            attempt: 1,
            warm_ms: 0.0,
            resident_at_warm: Bytes(0),
            void: None,
            measured: Some(Measured {
                idle_start_ms: 0.0,
                t0_ms: 0.0,
                alloc_start_ms: 0.0,
                alloc_end_ms: 0.0,
                end_ms: 0.0,
                load_average: 0.0,
                idle_drift: Bytes(0),
                swap_at_t0: Bytes(0),
                free_at_t0: Bytes(0),
                pressure_at_t0: PressureLevel::Normal,
                shrink: (arm == Arm::Shrink).then_some(Shrink {
                    took_ms: 300.0,
                    met_deadline: true,
                    charged_after: Bytes(256 * MIB),
                    still_pinned: Bytes(0),
                }),
                resident_at_alloc: Bytes(256 * MIB),
                free_at_alloc: Bytes(0),
                alloc_fill_ms: 0.0,
                alloc_footprint: Bytes(0),
                gets_in_alloc: 100,
                swap_growth: Bytes(growth_mib * MIB),
                peak_pressure: PressureLevel::Normal,
                holder_disk_read: Bytes(0),
            }),
            hold: HoldStats::default(),
            samples: Vec::new(),
        }
    }

    fn session(control: [u64; 5], shrink: [u64; 5]) -> Vec<Run> {
        control
            .into_iter()
            .zip(shrink)
            .flat_map(|(c, s)| [run(Arm::Control, c), run(Arm::Shrink, s)])
            .collect()
    }

    const FLOOR: Bytes = Bytes(256 * MIB);

    #[test]
    fn passes_when_shrinks_stay_flat_and_controls_swap() {
        let runs = session([300, 700, 1100, 400, 1000], [0, 0, 231, 0, 10]);
        assert_eq!(judge(&runs, FLOOR).1, Verdict::Pass);
    }

    #[test]
    fn fails_on_the_shrink_median_or_one_large_shrink_run() {
        let median = session([300, 700, 1100, 400, 1000], [100, 0, 80, 70, 10]);
        assert_eq!(judge(&median, FLOOR).1, Verdict::Fail);
        let one = session([300, 700, 1100, 400, 1000], [0, 0, 300, 0, 0]);
        assert_eq!(judge(&one, FLOOR).1, Verdict::Fail);
    }

    #[test]
    fn is_void_when_controls_do_not_swap() {
        let runs = session([0, 100, 300, 0, 50], [0, 0, 0, 0, 0]);
        assert_eq!(judge(&runs, FLOOR).1, Verdict::Void);
    }

    #[test]
    fn void_runs_do_not_count_and_too_many_fail() {
        let mut runs = session([300, 700, 1100, 400, 1000], [0, 0, 0, 0, 0]);
        let mut bad = run(Arm::Shrink, 4000);
        bad.void = Some("idle drift".into());
        runs.push(bad.clone());
        assert_eq!(judge(&runs, FLOOR).1, Verdict::Pass);
        runs.extend([bad.clone(), bad]);
        assert_eq!(judge(&runs, FLOOR).1, Verdict::Fail);
    }

    #[test]
    fn a_shrink_that_leaves_pages_over_the_floor_fails() {
        let mut runs = session([300, 700, 1100, 400, 1000], [0, 0, 0, 0, 0]);
        runs[1].measured.as_mut().unwrap().resident_at_alloc = Bytes(FLOOR.0 + 3 * MIB);
        assert_eq!(judge(&runs, FLOOR).1, Verdict::Fail);
    }

    #[test]
    fn too_few_valid_runs_are_incomplete_never_pass() {
        let mut void = run(Arm::Shrink, 0);
        void.void = Some("idle drift".into());
        // Both attempts of one shrink run void: 4 valid shrinks and 5 valid controls.
        let mut runs = session([300, 700, 1100, 400, 1000], [0, 0, 0, 0, 0]);
        runs.remove(9);
        runs.extend([void.clone(), void.clone()]);
        assert_eq!(judge(&runs, FLOOR).1, Verdict::Incomplete);
        // One pair is too few whatever it measured.
        let one = vec![run(Arm::Control, 900), run(Arm::Shrink, 0)];
        assert_eq!(judge(&one, FLOOR).1, Verdict::Incomplete);
        // A real failure still fails.
        let mut bad = vec![run(Arm::Control, 900), run(Arm::Shrink, 900)];
        bad.push(void);
        assert_eq!(judge(&bad, FLOOR).1, Verdict::Fail);
    }

    #[test]
    fn a_floor_below_the_first_tensor_is_rejected() {
        let hot: Vec<(TensorId, u64)> = (0..4).map(|i| (TensorId(i), 100 * MIB)).collect();
        let file = Bytes(400 * MIB);
        let budget = Bytes(300 * MIB);
        assert!(validate(&hot, Bytes(100 * MIB), budget, file).is_ok());
        let err = validate(&hot, Bytes(99 * MIB), budget, file).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(validate(&hot, Bytes(300 * MIB), budget, file).is_err());
    }

    #[test]
    fn fitting_takes_the_prefix_within_the_budget() {
        let hot: Vec<(TensorId, u64)> = (0..4).map(|i| (TensorId(i), 100)).collect();
        assert_eq!(fitting(&hot, 250).len(), 2);
        assert_eq!(fitting(&hot, 400).len(), 4);
        assert_eq!(fitting(&hot, 99).len(), 0);
    }
}
