//! Issue #21 items 3 and 4 on a real model file: the loader's hit path, and `get` racing
//! `set_budget`.
//!
//! Each client loops over a hot set: the tensors, in file order, that fit the budget it read at
//! the start of the pass, taken first-fit so a tensor larger than what is left is skipped. Every
//! `get`'s bytes are hashed through the mapping and checked against an `F_NOCACHE` reference read.
//!
//! [`run_hot`] runs one client with no resizes. Pass 1 is cold. Pass 2 hits with nothing stolen,
//! which times the hit probe. Before each later pass, the bench invalidates one page in every
//! `steal_every` of the tensors' pages through its own mapping, as the kernel would, so the hit
//! path must find and read back stolen pages however quiet the machine is.
//!
//! [`run_resize`] runs two clients while a third thread moves the budget between `budget` and
//! `floor` every `every`. After each `set_budget` returns, it reads `mincore` three ways: once
//! while the clients run, once with the clients suspended wherever they were ([`freeze`]), and
//! once through a gate that waits for both clients to drop their guards. The concurrent reading
//! is reported, not judged: a whole-file scan with clients running counts pages both before they
//! are evicted and after others arrive. The frozen reading is held to the budget at an arbitrary
//! point of a `get`, and the quiescent one between `get`s. The first two alternate in order from
//! one shrink to the next. During each shrink, a fourth thread also freezes the clients and the
//! resizer at a random point while `set_budget` runs.

use std::{
    fs::File,
    io,
    path::PathBuf,
    sync::{
        Mutex, PoisonError, RwLock,
        atomic::{AtomicBool, AtomicU32, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use serde::Serialize;

use super::freeze::{Frozen, freeze, this_thread};
use super::{Evict, Order, RESIDENT_SLACK, Warm, hash, load_err, mib, reference};
use crate::bench::release::{Stat, nanos};
use crate::bench::sys::Faults;
use crate::gguf::{TensorId, TensorInfo};
use crate::loader::{
    self, Budget, LoadError, Loader, Paths, TensorRef,
    ledger::PAGE_SIZE,
    policy::Lru,
    sys::FileMap,
    tensor_pages,
    trace::{TraceKind, TraceSink},
};
use crate::stats::{Bytes, PressureLevel, SystemMemory};

/// The design's bar for a pass that should only hit.
pub const MIN_HIT_RATE: f64 = 0.99;
/// Clients in a resize run.
pub const CLIENTS: usize = 2;
/// The in-flight sampler freezes at a uniform random point within the previous shrink's duration
/// after a shrink starts, and within this long for the first. A shrink to the floor of the real
/// model takes a median 40 ms.
const FIRST_IN_FLIGHT_WINDOW: Duration = Duration::from_millis(40);

/// A xorshift generator for the sampler's delays. The delays need no quality beyond spreading
/// over the window, and a seed from the clock keeps runs from repeating one schedule.
struct XorShift(u64);

impl XorShift {
    fn seeded() -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1, |d| d.as_nanos() as u64);
        Self(nanos | 1)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n.max(1)
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub model: PathBuf,
    pub budget: Bytes,
    pub evict: Evict,
    pub warm: Warm,
    pub order: Order,
}

/// The indices into `tensors` (in file order) that fit `budget`, first-fit.
pub fn hot_set(tensors: &[(TensorId, TensorInfo)], budget: u64) -> Vec<usize> {
    loader::hot_set(tensors.iter().enumerate().map(|(i, (_, t))| (i, t)), budget)
}

/// `get` errors by kind. A racing resize may cause `Pinned`, and `TooLarge` at a shrunk budget.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Errors {
    pub pinned: u64,
    pub too_large: u64,
    /// Of `too_large`, those refused at a budget below the run's full budget: a shrink landed
    /// between the client's budget check and its `get`.
    pub too_large_after_shrink: u64,
    /// I/O and format errors, as text.
    pub other: Vec<String>,
}

impl Errors {
    fn count(&mut self, e: LoadError, full: Bytes) {
        match e {
            LoadError::Pinned { .. } => self.pinned += 1,
            LoadError::TooLarge { budget, .. } => {
                self.too_large += 1;
                if budget.0 < full.0 {
                    self.too_large_after_shrink += 1;
                }
            }
            other => self.other.push(other.to_string()),
        }
    }

    fn add(&mut self, o: &Self) {
        self.pinned += o.pinned;
        self.too_large += o.too_large;
        self.too_large_after_shrink += o.too_large_after_shrink;
        self.other.extend(o.other.iter().cloned());
    }

    /// Every error a racing resize does not explain: `TooLarge` at the full budget, and I/O and
    /// format errors.
    pub fn unexplained(&self) -> u64 {
        self.too_large - self.too_large_after_shrink + self.other.len() as u64
    }
}

struct Model {
    tensors: Vec<(TensorId, TensorInfo)>,
    expected: Vec<u64>,
    file: Bytes,
}

/// # Safety
///
/// As for [`run_hot`], until `prepare` returns.
unsafe fn prepare(config: &Config) -> io::Result<Model> {
    if config.evict == Evict::None {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the hot pattern runs with --evict invalidate or dontneed",
        ));
    }
    let index = crate::gguf::parse(&File::open(&config.model)?).map_err(io::Error::other)?;
    let tensors: Vec<(TensorId, TensorInfo)> =
        index.iter().map(|(id, t)| (id, t.clone())).collect();
    // SAFETY: the caller keeps the model file unchanged.
    let (_, expected) = unsafe { reference(&config.model, &tensors) }?;
    Ok(Model {
        tensors,
        expected,
        file: index.file_len(),
    })
}

/// # Safety
///
/// As for [`run_hot`], while the loader lives.
unsafe fn open(config: &Config, budget: Bytes) -> io::Result<Loader> {
    let paths = Paths {
        evict: match config.evict {
            Evict::Dontneed => loader::Evict::DontNeed,
            Evict::Invalidate | Evict::None => loader::Evict::Invalidate,
        },
        warm: match config.warm {
            Warm::Pread => loader::Warm::Pread,
            Warm::Fault => loader::Warm::Fault,
        },
        order: match config.order {
            Order::EvictFirst => loader::Order::EvictFirst,
            Order::ReadFirst => loader::Order::ReadFirst,
        },
    };
    // SAFETY: the caller keeps the model file unchanged while the loader lives.
    unsafe { Loader::open_with(&config.model, Budget(budget), Box::new(Lru::new()), paths) }
        .map_err(load_err)
}

fn count_events(trace: &TraceSink) -> (u64, u64) {
    let count = |k| trace.events().iter().filter(|e| e.kind == k).count() as u64;
    (count(TraceKind::Hit), count(TraceKind::Miss))
}

fn hits_and_misses(loader: &Loader) -> (u64, u64) {
    count_events(&loader.take_trace().unwrap_or_default())
}

/// Counts the events recorded so far and starts a fresh sink, so a long run keeps totals and
/// not events.
fn drain_hits_and_misses(loader: &Loader) -> (u64, u64) {
    count_events(&loader.record(TraceSink::new()).unwrap_or_default())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Check {
    Hashes,
    /// `get` errors other than `Pinned` and `TooLarge` at a shrunk budget.
    Errors,
    /// Resizes that completed. A schedule that never resized proved nothing.
    Resizes,
    /// Gets the clients completed.
    Reads,
    /// Hits over gets in the passes after the first.
    HitRate,
    /// The largest quiescent `mincore` minus `budget + still_pinned + 2 MiB`.
    Resident,
    /// The largest frozen `mincore` after `set_budget` returned, minus the same bound.
    Frozen,
    /// The largest frozen `mincore` while a shrink ran, minus [`Step::in_flight_bound`].
    InFlight,
    /// Frozen scans that landed while a shrink ran. None means the in-flight bound went untested.
    InFlightSamples,
}

impl Check {
    pub fn name(self) -> &'static str {
        match self {
            Self::Hashes => "hash mismatches",
            Self::Errors => "get errors other than Pinned or TooLarge after a shrink",
            Self::Resizes => "completed resize steps",
            Self::Reads => "successful client gets",
            Self::HitRate => "hit rate after the cold pass",
            Self::Resident => "quiescent mincore over budget + still_pinned + 2 MiB, max MiB",
            Self::Frozen => "frozen mincore over budget + still_pinned + 2 MiB, max MiB",
            Self::InFlight => {
                "frozen mincore during a shrink over charged + pending before it + 2 MiB, max MiB"
            }
            Self::InFlightSamples => "frozen scans during a shrink",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Criterion {
    pub check: Check,
    pub value: f64,
    pub limit: f64,
    pub pass: bool,
}

fn at_most(check: Check, value: f64, limit: f64) -> Criterion {
    Criterion {
        check,
        value,
        limit,
        pass: value <= limit,
    }
}

fn at_least(check: Check, value: f64, limit: f64) -> Criterion {
    Criterion {
        check,
        value,
        limit,
        pass: value >= limit,
    }
}

/// Whether the run showed what its mode exists to show. The loader as built must pass every
/// criterion. The `MADV_DONTNEED` control must fail the quiescent `mincore` bound, and the
/// read-first control the frozen one, or that bound proves nothing. The fault-warm control has no
/// gated bound: its evidence is the major faults it reports.
pub fn holds(evict: Evict, warm: Warm, order: Order, criteria: &[Criterion]) -> bool {
    let ran = criteria
        .iter()
        .filter(|c| matches!(c.check, Check::Resizes | Check::Reads))
        .all(|c| c.pass);
    let fails = |check| criteria.iter().any(|c| c.check == check && !c.pass);
    match (evict, warm, order) {
        (Evict::Dontneed, _, _) => ran && fails(Check::Resident),
        (_, _, Order::ReadFirst) => ran && fails(Check::Frozen),
        (_, Warm::Fault, _) => ran,
        _ => criteria.iter().all(|c| c.pass),
    }
}

/// One pass of the single client.
#[derive(Clone, Debug, Serialize)]
pub struct HotPass {
    pub gets: u64,
    pub hits: u64,
    pub misses: u64,
    /// Bytes the bench invalidated just before the pass.
    pub stolen: Bytes,
    /// Of those, what `mincore` still found in RAM after the invalidation.
    pub stolen_in_ram: Bytes,
    /// Bytes the loader read back with `pread` during the pass.
    pub reread: Bytes,
    pub get_ns: u64,
    pub touch_ns: u64,
    pub pages_touched: u64,
    /// Major faults inside the hashes.
    pub major_faults: u64,
    pub mismatches: u64,
    pub errors: Errors,
    /// `mincore` of the whole file after the pass.
    pub resident: Bytes,
    /// Read after the pass.
    pub system: SystemMemory,
}

/// The cost of a hit with nothing to read back: the `mincore` probe plus the admission.
#[derive(Clone, Debug, Serialize)]
pub struct Probe {
    pub gets: u64,
    pub pages: u64,
    pub ns: u64,
    pub us_per_page: f64,
    /// The hash of the same bytes, for scale: one in-RAM pass over them.
    pub touch_us_per_page: f64,
    pub largest: String,
    pub largest_pages: u64,
    /// The largest tensor's clean hits, in µs.
    pub largest_us: Option<Stat>,
}

#[derive(Clone, Debug, Serialize)]
pub struct HotReport {
    pub model: PathBuf,
    pub file: Bytes,
    pub tensors: usize,
    pub hot_tensors: usize,
    pub hot_bytes: Bytes,
    pub budget: Bytes,
    pub evict: Evict,
    pub warm: Warm,
    pub steal_every: u64,
    pub passes: Vec<HotPass>,
    pub probe: Option<Probe>,
    pub criteria: Vec<Criterion>,
    pub holds: bool,
}

/// Invalidates one page in every `every` that lies in some of `tensors`' spans, through a mapping of
/// the bench's own. Returns the bytes invalidated and the bytes of them `mincore` still finds.
fn steal(
    map: &FileMap,
    tensors: &[(TensorId, TensorInfo)],
    every: u64,
    file: u64,
) -> io::Result<(Bytes, Bytes)> {
    let mut spans: Vec<(u64, u64)> = tensors
        .iter()
        .map(|(_, t)| {
            (
                t.offset / PAGE_SIZE,
                (t.offset + t.len.0).div_ceil(PAGE_SIZE),
            )
        })
        .collect();
    spans.sort_unstable();
    let mut taken = Vec::new();
    let mut s = 0;
    let mut page = 0;
    let pages = file.div_ceil(PAGE_SIZE);
    while page < pages {
        while s < spans.len() && spans[s].1 <= page {
            s += 1;
        }
        if s == spans.len() {
            break;
        }
        if spans[s].0 <= page {
            let start = (page * PAGE_SIZE) as usize;
            let range = start..((page + 1) * PAGE_SIZE).min(file) as usize;
            map.invalidate(range.clone())?;
            taken.push(range);
        }
        page += every;
    }
    let mut stolen = 0;
    let mut in_ram = 0;
    for range in taken {
        stolen += range.len() as u64;
        if map.incore(range.clone())?[0] {
            in_ram += range.len() as u64;
        }
    }
    Ok((Bytes(stolen), Bytes(in_ram)))
}

/// Item 3: one client, `passes` passes, stealing pages before every pass after the second.
///
/// # Safety
///
/// `config.model` must not be truncated or rewritten until the bench returns, `on_pass`
/// included. The bench reads it through shared mappings, as [`Loader::open`] does.
pub unsafe fn run_hot(
    config: &Config,
    passes: usize,
    steal_every: u64,
    mut on_pass: impl FnMut(usize, &HotPass),
) -> io::Result<HotReport> {
    if passes < 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the hot pattern needs at least 2 passes: one cold, one to hit",
        ));
    }
    // SAFETY: this function's caller keeps the model file unchanged, here and below.
    let model = unsafe { prepare(config) }?;
    // SAFETY: as above.
    let loader = unsafe { open(config, config.budget) }?;
    // SAFETY: as above.
    let thief = unsafe { FileMap::map(&File::open(&config.model)?, model.file.0 as usize) }?;
    let set = hot_set(&model.tensors, loader.usage().budget);
    let ids: Vec<TensorRef> = loader.tensors().map(|(id, _)| id).collect();
    // Only hot pages are reread, so only they are stolen and counted.
    let hot: Vec<_> = set.iter().map(|&i| model.tensors[i].clone()).collect();
    let largest = *set
        .iter()
        .max_by_key(|&&i| model.tensors[i].1.len)
        .ok_or_else(|| io::Error::other("no tensor fits the budget"))?;

    let mut out = Vec::with_capacity(passes);
    // (tensor, pages, get ns, touch ns) for hits that read nothing back.
    let mut clean = Vec::new();
    for n in 0..passes {
        let mut pass = HotPass {
            gets: 0,
            hits: 0,
            misses: 0,
            stolen: Bytes(0),
            stolen_in_ram: Bytes(0),
            reread: Bytes(0),
            get_ns: 0,
            touch_ns: 0,
            pages_touched: 0,
            major_faults: 0,
            mismatches: 0,
            errors: Errors::default(),
            resident: Bytes(0),
            system: SystemMemory::read()?,
        };
        if n >= 2 && steal_every > 0 {
            (pass.stolen, pass.stolen_in_ram) = steal(&thief, &hot, steal_every, model.file.0)?;
        }
        let reread_before = loader.reread();
        let mut gets = Vec::with_capacity(set.len());
        loader.record(TraceSink::new());
        for &i in &set {
            let t = &model.tensors[i].1;
            let reread = loader.reread();
            let start = Instant::now();
            let guard = match loader.get(ids[i]) {
                Ok(g) => g,
                Err(e) => {
                    pass.errors.count(e, config.budget);
                    continue;
                }
            };
            let got = Instant::now();
            let faults = Faults::now();
            let digest = hash(&guard);
            pass.major_faults += Faults::now().since(faults).major;
            let touch = nanos(got.elapsed());
            drop(guard);
            let get = nanos(got - start);
            pass.get_ns += get;
            pass.touch_ns += touch;
            pass.pages_touched += tensor_pages(t);
            pass.gets += 1;
            if digest != model.expected[i] {
                pass.mismatches += 1;
            }
            if loader.reread() == reread {
                gets.push((i, tensor_pages(t), get, touch));
            }
        }
        (pass.hits, pass.misses) = hits_and_misses(&loader);
        if n > 0 && pass.misses == 0 {
            clean.extend(gets);
        }
        pass.reread = Bytes(loader.reread().0 - reread_before.0);
        pass.resident = loader.resident_bytes()?;
        pass.system = SystemMemory::read()?;
        on_pass(n, &pass);
        out.push(pass);
    }

    // Under fault warming nothing is read back, so a hit that faulted would pass as clean.
    let probe = (config.warm == Warm::Pread && !clean.is_empty()).then(|| {
        let pages: u64 = clean.iter().map(|c| c.1).sum();
        let ns: u64 = clean.iter().map(|c| c.2).sum();
        let touch: u64 = clean.iter().map(|c| c.3).sum();
        Probe {
            gets: clean.len() as u64,
            pages,
            ns,
            us_per_page: ns as f64 / 1e3 / pages as f64,
            touch_us_per_page: touch as f64 / 1e3 / pages as f64,
            largest: model.tensors[largest].1.name.clone(),
            largest_pages: tensor_pages(&model.tensors[largest].1),
            largest_us: Stat::of(
                clean
                    .iter()
                    .filter(|c| c.0 == largest)
                    .map(|c| c.2 as f64 / 1e3),
            ),
        }
    });

    let later = &out[1..];
    let mut errors = Errors::default();
    for p in &out {
        errors.add(&p.errors);
    }
    let gets: u64 = later.iter().map(|p| p.gets).sum();
    let hits: u64 = later.iter().map(|p| p.hits).sum();
    let criteria = vec![
        at_most(
            Check::Hashes,
            out.iter().map(|p| p.mismatches).sum::<u64>() as f64,
            0.0,
        ),
        at_most(Check::Errors, errors.unexplained() as f64, 0.0),
        at_least(
            Check::HitRate,
            hits as f64 / gets.max(1) as f64,
            MIN_HIT_RATE,
        ),
    ];
    Ok(HotReport {
        model: config.model.clone(),
        file: model.file,
        tensors: model.tensors.len(),
        hot_tensors: set.len(),
        hot_bytes: Bytes(set.iter().map(|&i| model.tensors[i].1.len.0).sum()),
        budget: config.budget,
        evict: config.evict,
        warm: config.warm,
        steal_every,
        passes: out,
        probe,
        holds: holds(config.evict, config.warm, config.order, &criteria),
        criteria,
    })
}

/// Item 4's schedule.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Cycle {
    pub every: Duration,
    pub floor: Bytes,
    pub length: Duration,
}

/// One `set_budget` and the readings after it.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Step {
    /// Since the clients started.
    pub at_ms: f64,
    pub to: Bytes,
    pub took_ms: f64,
    pub met_deadline: bool,
    pub charged_after: Bytes,
    pub still_pinned: Bytes,
    /// `mincore` after `set_budget` returned, with the clients running.
    pub concurrent: Bytes,
    /// `mincore` after `set_budget` returned, with the clients suspended.
    pub frozen: Frozen,
    /// Whether the frozen scan ran before the concurrent one. The order alternates by shrink.
    pub frozen_first: bool,
    /// A frozen scan of the clients and the resizer while this shrink's `set_budget` ran, if the
    /// sampler's random delay fell inside the call.
    pub in_flight: Option<Frozen>,
    /// What [`Step::in_flight`] is held to: the bytes charged when the shrink began, the bytes
    /// other threads were still invalidating then, and 2 MiB.
    pub in_flight_bound: Bytes,
    /// How long the gate waited for both clients to drop their guards.
    pub gate_wait_ms: f64,
    /// Read with both clients stopped between gets.
    pub quiescent: Bytes,
    pub quiescent_charged: Bytes,
    pub quiescent_pinned: Bytes,
    pub pressure: PressureLevel,
    pub swap_used: Bytes,
}

impl Step {
    /// `budget + still_pinned + 2 MiB`, the bound after `set_budget` returns.
    pub fn bound(&self) -> Bytes {
        Bytes(
            self.to
                .0
                .saturating_add(self.still_pinned.0)
                .saturating_add(RESIDENT_SLACK.0),
        )
    }

    /// How far the quiescent `mincore` read over [`Step::bound`].
    pub fn excess(&self) -> i64 {
        excess(self.quiescent, self.bound())
    }

    /// How far the frozen `mincore` read over [`Step::bound`].
    pub fn frozen_excess(&self) -> i64 {
        excess(self.frozen.resident, self.bound())
    }

    /// How far the concurrent `mincore` read over [`Step::bound`]. Reported, not judged.
    pub fn concurrent_excess(&self) -> i64 {
        excess(self.concurrent, self.bound())
    }

    /// How far the in-flight frozen `mincore` read over [`Step::in_flight_bound`].
    pub fn in_flight_excess(&self) -> Option<i64> {
        self.in_flight
            .map(|f| excess(f.resident, self.in_flight_bound))
    }
}

/// `reading - bound`, negative when under, clamped to the i64 range. Bounds reach `u64::MAX`.
fn excess(reading: Bytes, bound: Bytes) -> i64 {
    match reading.0.checked_sub(bound.0) {
        Some(over) => i64::try_from(over).unwrap_or(i64::MAX),
        None => i64::try_from(bound.0 - reading.0).map_or(i64::MIN, |under| -under),
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Client {
    pub passes: u64,
    pub gets: u64,
    pub mismatches: u64,
    pub errors: Errors,
}

#[derive(Clone, Debug, Serialize)]
pub struct ResizeReport {
    pub model: PathBuf,
    pub file: Bytes,
    pub tensors: usize,
    pub budget: Bytes,
    pub cycle: Cycle,
    pub evict: Evict,
    pub warm: Warm,
    pub order: Order,
    pub clients: Vec<Client>,
    pub hits: u64,
    pub misses: u64,
    pub reread: Bytes,
    pub steps: Vec<Step>,
    pub before: SystemMemory,
    pub after: SystemMemory,
    pub criteria: Vec<Criterion>,
    pub holds: bool,
}

fn client(
    loader: &Loader,
    model: &Model,
    full: Bytes,
    gate: &RwLock<()>,
    stop: &AtomicBool,
    ports: &Mutex<Vec<libc::mach_port_t>>,
) -> Client {
    ports
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(this_thread());
    let mut c = Client::default();
    let ids: Vec<TensorRef> = loader.tensors().map(|(id, _)| id).collect();
    while !stop.load(Ordering::Relaxed) {
        for i in hot_set(&model.tensors, loader.usage().budget) {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            let t = &model.tensors[i].1;
            let _open = gate.read().unwrap_or_else(PoisonError::into_inner);
            // The budget may have shrunk since the pass began. A tensor larger than it is
            // `TooLarge` by design, so skip it rather than ask.
            if tensor_pages(t) * PAGE_SIZE > loader.usage().budget {
                continue;
            }
            match loader.get(ids[i]) {
                Ok(guard) => {
                    c.gets += 1;
                    if hash(&guard) != model.expected[i] {
                        c.mismatches += 1;
                    }
                }
                Err(e) => c.errors.count(e, full),
            }
        }
        c.passes += 1;
    }
    c
}

/// Item 4: two clients while the budget cycles between `config.budget` and `cycle.floor`.
///
/// # Safety
///
/// As for [`run_hot`], with `on_step` in place of `on_pass`.
pub unsafe fn run_resize(
    config: &Config,
    cycle: Cycle,
    mut on_step: impl FnMut(&Step),
) -> io::Result<ResizeReport> {
    if cycle.floor.0 >= config.budget.0 || cycle.every.is_zero() || cycle.every > cycle.length {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the floor must be below the budget, and the period above 0 and within the run's length",
        ));
    }
    let before = SystemMemory::read()?;
    // SAFETY: this function's caller keeps the model file unchanged, here and below.
    let model = unsafe { prepare(config) }?;
    // SAFETY: as above.
    let loader = unsafe { open(config, config.budget) }?;
    loader.record(TraceSink::new());
    let gate = RwLock::new(());
    let stop = AtomicBool::new(false);
    let steps = Mutex::new(Vec::new());
    let ports = Mutex::new(Vec::new());
    // The step whose `set_budget` is running, or 0. Read by the sampler with the resizer
    // suspended, so it is exact.
    let in_flight = AtomicU32::new(0);
    // Held by whichever thread is freezing, so the sampler never suspends the resizer mid-freeze.
    let freezing = Mutex::new(());
    let (mut hits, mut misses) = (0u64, 0u64);

    let clients = thread::scope(|s| -> io::Result<Vec<Client>> {
        let clients: Vec<_> = (0..CLIENTS)
            .map(|_| s.spawn(|| client(&loader, &model, config.budget, &gate, &stop, &ports)))
            .collect();
        while ports.lock().unwrap_or_else(PoisonError::into_inner).len() < CLIENTS {
            thread::yield_now();
        }
        let clients_ports: Vec<libc::mach_port_t> =
            ports.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let mut all_ports = clients_ports.clone();
        all_ports.push(this_thread());

        let (ask, asked) = mpsc::channel::<(u32, Instant)>();
        let (answer, answered) = mpsc::channel::<io::Result<Option<Frozen>>>();
        let (loader, in_flight, freezing) = (&loader, &in_flight, &freezing);
        s.spawn(move || {
            let mut flags = loader.scan_buffer();
            for (k, at) in asked {
                if let Some(wait) = at.checked_duration_since(Instant::now()) {
                    thread::sleep(wait);
                }
                let _held = freezing.lock().unwrap_or_else(PoisonError::into_inner);
                let sample = freeze(loader, &all_ports, &mut flags, || {
                    in_flight.load(Ordering::SeqCst) == k
                })
                .map(|(frozen, during)| during.then_some(frozen));
                if answer.send(sample).is_err() {
                    return;
                }
            }
        });

        let mut resizer = || -> io::Result<()> {
            let mut flags = loader.scan_buffer();
            let mut rng = XorShift::seeded();
            let start = Instant::now();
            let mut k = 1u32;
            let mut from = config.budget;
            let mut window = FIRST_IN_FLIGHT_WINDOW;
            while start.elapsed() + cycle.every <= cycle.length {
                let due = start + cycle.every * k;
                if let Some(wait) = due.checked_duration_since(Instant::now()) {
                    thread::sleep(wait);
                }
                let to = if k % 2 == 1 {
                    cycle.floor
                } else {
                    config.budget
                };
                let shrink = to.0 < from.0;
                let at_ms = start.elapsed().as_secs_f64() * 1e3;
                in_flight.store(k, Ordering::SeqCst);
                if shrink {
                    let delay = Duration::from_micros(rng.below(window.as_micros() as u64));
                    // The sampler only fails to receive if it has exited, and then `recv` below fails.
                    let _ = ask.send((k, Instant::now() + delay));
                }
                let r = loader
                    .set_budget(Budget(to), Instant::now() + cycle.every)
                    .map_err(load_err)?;
                in_flight.store(0, Ordering::SeqCst);
                if shrink {
                    window = r.took;
                }
                let frozen_first = (k / 2).is_multiple_of(2);
                let mut concurrent = Bytes(0);
                if !frozen_first {
                    concurrent = loader.resident_bytes()?;
                }
                let frozen = {
                    let _held = freezing.lock().unwrap_or_else(PoisonError::into_inner);
                    freeze(loader, &clients_ports, &mut flags, || ())?.0
                };
                if frozen_first {
                    concurrent = loader.resident_bytes()?;
                }
                let in_flight_sample = if shrink {
                    answered
                        .recv()
                        .map_err(|_| io::Error::other("the in-flight sampler exited"))??
                } else {
                    None
                };
                let waiting = Instant::now();
                let (gate_wait_ms, usage, quiescent) = {
                    let _closed = gate.write().unwrap_or_else(PoisonError::into_inner);
                    let gate_wait_ms = waiting.elapsed().as_secs_f64() * 1e3;
                    (gate_wait_ms, loader.usage(), loader.resident_bytes()?)
                };
                let system = SystemMemory::read()?;
                let step = Step {
                    at_ms,
                    to: Bytes(usage.budget),
                    took_ms: r.took.as_secs_f64() * 1e3,
                    met_deadline: r.met_deadline,
                    charged_after: r.charged_after,
                    still_pinned: r.still_pinned,
                    concurrent,
                    frozen,
                    frozen_first,
                    in_flight: in_flight_sample,
                    in_flight_bound: Bytes(
                        r.charged_before.0 + r.pending_before.0 + RESIDENT_SLACK.0,
                    ),
                    gate_wait_ms,
                    quiescent,
                    quiescent_charged: Bytes(usage.charged),
                    quiescent_pinned: Bytes(usage.pinned),
                    pressure: system.pressure,
                    swap_used: system.swap.used,
                };
                on_step(&step);
                steps
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(step);
                let (h, m) = drain_hits_and_misses(loader);
                hits += h;
                misses += m;
                from = to;
                k += 1;
            }
            Ok(())
        };
        let resized = resizer();
        drop(ask);
        stop.store(true, Ordering::Relaxed);
        let clients = clients
            .into_iter()
            .map(|c| c.join().expect("a client panicked"))
            .collect();
        resized.map(|()| clients)
    })?;

    let steps = steps.into_inner().unwrap_or_else(PoisonError::into_inner);
    let (h, m) = hits_and_misses(&loader);
    let (hits, misses) = (hits + h, misses + m);
    let mut errors = Errors::default();
    for c in &clients {
        errors.add(&c.errors);
    }
    let max_mib = |excess: &mut dyn Iterator<Item = i64>| {
        excess.max().unwrap_or_default() as f64 / (1 << 20) as f64
    };
    let in_flight: Vec<i64> = steps.iter().filter_map(Step::in_flight_excess).collect();
    let criteria = vec![
        at_least(Check::Resizes, steps.len() as f64, 1.0),
        at_least(
            Check::Reads,
            clients.iter().map(|c| c.gets).sum::<u64>() as f64,
            1.0,
        ),
        at_most(
            Check::Hashes,
            clients.iter().map(|c| c.mismatches).sum::<u64>() as f64,
            0.0,
        ),
        at_most(Check::Errors, errors.unexplained() as f64, 0.0),
        at_most(
            Check::Resident,
            max_mib(&mut steps.iter().map(Step::excess)),
            0.0,
        ),
        at_most(
            Check::Frozen,
            max_mib(&mut steps.iter().map(Step::frozen_excess)),
            0.0,
        ),
        at_most(
            Check::InFlight,
            max_mib(&mut in_flight.iter().copied()),
            0.0,
        ),
        at_least(Check::InFlightSamples, in_flight.len() as f64, 1.0),
    ];
    Ok(ResizeReport {
        model: config.model.clone(),
        file: model.file,
        tensors: model.tensors.len(),
        budget: config.budget,
        cycle,
        evict: config.evict,
        warm: config.warm,
        order: config.order,
        clients,
        hits,
        misses,
        reread: loader.reread(),
        steps,
        before,
        after: SystemMemory::read()?,
        holds: holds(config.evict, config.warm, config.order, &criteria),
        criteria,
    })
}

fn criteria_table(criteria: &[Criterion]) -> String {
    let mut out = "| criterion | value | limit | result |\n|---|---|---|---|\n".to_owned();
    for c in criteria {
        out += &format!(
            "| {} | {:.3} | {:.3} | {} |\n",
            c.check.name(),
            c.value,
            c.limit,
            if c.pass { "pass" } else { "FAIL" }
        );
    }
    out
}

fn verdict(evict: Evict, warm: Warm, order: Order, holds: bool) -> &'static str {
    let design = (evict, warm, order) == (Evict::Invalidate, Warm::Pread, Order::EvictFirst);
    match (design, holds) {
        (true, true) => "PASS: every criterion holds.",
        (true, false) => "FAIL: a criterion does not hold.",
        (false, true) => "Control holds: see the criteria and the reported numbers.",
        (false, false) => {
            "Control BROKEN: the bound it targets held anyway, so that bound proves nothing. The run is void."
        }
    }
}

impl HotReport {
    pub fn to_markdown(&self) -> String {
        let mut out = format!(
            "{} of {} tensors in the hot set ({:.0} of {:.0} MiB), budget {:.0} MiB, evict {:?}, warm {:?}, steal one page in {}.\n\n",
            self.hot_tensors,
            self.tensors,
            mib(self.hot_bytes),
            mib(self.file),
            mib(self.budget),
            self.evict,
            self.warm,
            self.steal_every,
        );
        out += &criteria_table(&self.criteria);
        out += "\n| pass | gets | hits | misses | stolen MiB | still in RAM MiB | reread MiB | major faults | pages touched | get ms | touch ms | mincore MiB | pressure | swap MiB |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n";
        for (n, p) in self.passes.iter().enumerate() {
            out += &format!(
                "| {} | {} | {} | {} | {:.2} | {:.2} | {:.2} | {} | {} | {:.0} | {:.0} | {:.1} | {:?} | {} |\n",
                n + 1,
                p.gets,
                p.hits,
                p.misses,
                mib(p.stolen),
                mib(p.stolen_in_ram),
                mib(p.reread),
                p.major_faults,
                p.pages_touched,
                p.get_ns as f64 / 1e6,
                p.touch_ns as f64 / 1e6,
                mib(p.resident),
                p.system.pressure,
                p.system.swap.used.0 >> 20,
            );
        }
        if let Some(p) = &self.probe {
            out += &format!(
                "\nHit with nothing to read back: {:.3} µs per page over {} gets ({} pages); the hash of the same bytes {:.3} µs per page. {} ({} pages): {} µs per hit.\n",
                p.us_per_page,
                p.gets,
                p.pages,
                p.touch_us_per_page,
                p.largest,
                p.largest_pages,
                p.largest_us.map_or_else(
                    || "–".to_owned(),
                    |s| format!("{:.0} ({:.0}–{:.0})", s.median, s.min, s.max)
                ),
            );
        }
        out += &format!(
            "\n{}\n",
            verdict(self.evict, self.warm, Order::EvictFirst, self.holds)
        );
        out
    }
}

impl ResizeReport {
    pub fn to_markdown(&self) -> String {
        let mut out = format!(
            "{} clients over {:.0} MiB, budget {:.0} ↔ {:.0} MiB every {} ms for {} s, evict {:?}, warm {:?}, order {:?}.\n\n",
            self.clients.len(),
            mib(self.file),
            mib(self.budget),
            mib(self.cycle.floor),
            self.cycle.every.as_millis(),
            self.cycle.length.as_secs(),
            self.evict,
            self.warm,
            self.order,
        );
        out += &criteria_table(&self.criteria);
        out += "\n| client | passes | gets | mismatches | Pinned | TooLarge (after a shrink) | other errors |\n|---|---|---|---|---|---|---|\n";
        for (n, c) in self.clients.iter().enumerate() {
            out += &format!(
                "| {} | {} | {} | {} | {} | {} ({}) | {} |\n",
                n + 1,
                c.passes,
                c.gets,
                c.mismatches,
                c.errors.pinned,
                c.errors.too_large,
                c.errors.too_large_after_shrink,
                c.errors.other.len()
            );
        }
        let stat = |f: &dyn Fn(&Step) -> f64, to: Bytes| {
            Stat::of(self.steps.iter().filter(|s| s.to == to).map(f)).map_or_else(
                || "–".to_owned(),
                |s| format!("{:.1} ({:.1}–{:.1})", s.median, s.min, s.max),
            )
        };
        out += "\n| to MiB | resizes | met deadline | took ms | still pinned MiB | concurrent mincore MiB | gate wait ms | quiescent mincore MiB | quiescent charged MiB |\n|---|---|---|---|---|---|---|---|---|\n";
        for to in [self.cycle.floor, self.budget] {
            let of = || self.steps.iter().filter(move |s| s.to == to);
            out += &format!(
                "| {:.0} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                mib(to),
                of().count(),
                of().filter(|s| s.met_deadline).count(),
                stat(&|s| s.took_ms, to),
                stat(&|s| mib(s.still_pinned), to),
                stat(&|s| mib(s.concurrent), to),
                stat(&|s| s.gate_wait_ms, to),
                stat(&|s| mib(s.quiescent), to),
                stat(&|s| mib(s.quiescent_charged), to),
            );
        }
        out += "\nShrinks over `budget + still_pinned + 2 MiB` (or, in flight, `charged_before + pending_before + 2 MiB`), by reading:\n\n| reading | over | of | max excess MiB |\n|---|---|---|---|\n";
        let shrinks: Vec<&Step> = self
            .steps
            .iter()
            .filter(|s| s.to == self.cycle.floor)
            .collect();
        let over = |name: &str, excess: Vec<i64>| {
            format!(
                "| {name} | {} | {} | {:.1} |\n",
                excess.iter().filter(|&&e| e > 0).count(),
                excess.len(),
                excess.iter().copied().max().unwrap_or_default() as f64 / (1 << 20) as f64
            )
        };
        let by = |f: fn(&Step) -> i64, first: Option<bool>| {
            shrinks
                .iter()
                .filter(|s| first.is_none_or(|w| s.frozen_first == w))
                .map(|s| f(s))
                .collect::<Vec<_>>()
        };
        out += &over(
            "concurrent, scanned first",
            by(Step::concurrent_excess, Some(false)),
        );
        out += &over(
            "concurrent, scanned after the freeze",
            by(Step::concurrent_excess, Some(true)),
        );
        out += &over("frozen, after return", by(Step::frozen_excess, None));
        out += &over(
            "frozen, in flight",
            shrinks
                .iter()
                .filter_map(|s| s.in_flight_excess())
                .collect(),
        );
        out += &over("quiescent", by(Step::excess, None));
        let held = Stat::of(self.steps.iter().map(|s| s.frozen.held_ms));
        out += &format!(
            "\nA freeze held the clients {} ms; {} of {} freezes needed more than one pair of scans.\n",
            held.map_or_else(
                || "–".to_owned(),
                |s| format!("{:.1} ({:.1}–{:.1})", s.median, s.min, s.max)
            ),
            self.steps
                .iter()
                .flat_map(|s| std::iter::once(s.frozen).chain(s.in_flight))
                .filter(|f| f.scans > 2)
                .count(),
            self.steps.len() + self.steps.iter().filter(|s| s.in_flight.is_some()).count(),
        );
        let swap = Stat::of(self.steps.iter().map(|s| mib(s.swap_used)));
        let level = |l| self.steps.iter().filter(|s| s.pressure == l).count();
        out += &format!(
            "\n{} hits, {} misses, {:.0} MiB read back. Pressure at the steps: {} normal, {} warn, {} critical. Swap {}→{} MiB (steps {}).\n\n{}\n",
            self.hits,
            self.misses,
            mib(self.reread),
            level(PressureLevel::Normal),
            level(PressureLevel::Warn),
            level(PressureLevel::Critical),
            self.before.swap.used.0 >> 20,
            self.after.swap.used.0 >> 20,
            swap.map_or_else(|| "–".to_owned(), |s| format!("{:.0}–{:.0}", s.min, s.max)),
            verdict(self.evict, self.warm, self.order, self.holds),
        );
        out
    }
}

#[cfg(test)]
mod tests;
