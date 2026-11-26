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
//! `floor` every `every`. After each `set_budget` returns, it reads `mincore` once while the
//! clients run, then takes a gate that waits for both clients to drop their guards and reads it
//! again. Only that quiescent reading is held to the budget: a concurrent whole-file scan counts
//! pages both before they are evicted and after others arrive.

use std::{
    fs::File,
    io,
    path::PathBuf,
    sync::{
        Mutex, PoisonError, RwLock,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use serde::Serialize;

use super::{Evict, RESIDENT_SLACK, Warm, hash, load_err, mib, pages_of, reference};
use crate::bench::release::{Stat, nanos};
use crate::bench::sys::Faults;
use crate::gguf::{TensorId, TensorInfo};
use crate::loader::{
    self, Budget, LoadError, Loader, Paths,
    ledger::PAGE_SIZE,
    policy::Lru,
    sys::FileMap,
    trace::{TraceKind, TraceSink},
};
use crate::stats::{Bytes, PressureLevel, SystemMemory};

/// The design's bar for a pass that should only hit.
pub const MIN_HIT_RATE: f64 = 0.99;
/// Clients in a resize run.
pub const CLIENTS: usize = 2;

#[derive(Clone, Debug)]
pub struct Config {
    pub model: PathBuf,
    pub budget: Bytes,
    pub evict: Evict,
    pub warm: Warm,
}

/// The tensors of `tensors` (in file order) that fit `budget`, first-fit.
pub fn hot_set(tensors: &[(TensorId, TensorInfo)], budget: u64) -> Vec<usize> {
    let mut left = budget;
    let mut set = Vec::new();
    for (i, (_, t)) in tensors.iter().enumerate() {
        let need = pages_of(t) * PAGE_SIZE;
        if need <= left {
            left -= need;
            set.push(i);
        }
    }
    set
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

fn prepare(config: &Config) -> io::Result<Model> {
    if config.evict == Evict::None {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the hot pattern runs with --evict invalidate or dontneed",
        ));
    }
    let index = crate::gguf::parse(&File::open(&config.model)?).map_err(io::Error::other)?;
    let tensors: Vec<(TensorId, TensorInfo)> =
        index.iter().map(|(id, t)| (id, t.clone())).collect();
    let (_, expected) = reference(&config.model, &tensors)?;
    Ok(Model {
        tensors,
        expected,
        file: index.file_len(),
    })
}

fn open(config: &Config, budget: Bytes) -> io::Result<Loader> {
    let paths = Paths {
        evict: match config.evict {
            Evict::Dontneed => loader::Evict::DontNeed,
            Evict::Invalidate | Evict::None => loader::Evict::Invalidate,
        },
        warm: match config.warm {
            Warm::Pread => loader::Warm::Pread,
            Warm::Fault => loader::Warm::Fault,
        },
    };
    Loader::open_with(&config.model, Budget(budget), Box::new(Lru::new()), paths).map_err(load_err)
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
/// criterion. The `MADV_DONTNEED` control must fail the `mincore` bound, or the bound proves
/// nothing. The fault-warm control has no gated bound: its evidence is the major faults it reports.
pub fn holds(evict: Evict, warm: Warm, criteria: &[Criterion]) -> bool {
    let ran = criteria
        .iter()
        .filter(|c| matches!(c.check, Check::Resizes | Check::Reads))
        .all(|c| c.pass);
    match (evict, warm) {
        (Evict::Dontneed, _) => {
            ran && criteria
                .iter()
                .any(|c| c.check == Check::Resident && !c.pass)
        }
        (_, Warm::Fault) => ran,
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
pub fn run_hot(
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
    let model = prepare(config)?;
    let loader = open(config, config.budget)?;
    let thief = FileMap::map(&File::open(&config.model)?, model.file.0 as usize)?;
    let set = hot_set(&model.tensors, loader.usage().budget);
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
            let (id, t) = &model.tensors[i];
            let reread = loader.reread();
            let start = Instant::now();
            let guard = match loader.get(*id) {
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
            pass.pages_touched += pages_of(t);
            pass.gets += 1;
            if digest != model.expected[i] {
                pass.mismatches += 1;
            }
            if loader.reread() == reread {
                gets.push((i, pages_of(t), get, touch));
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
            largest_pages: pages_of(&model.tensors[largest].1),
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
        holds: holds(config.evict, config.warm, &criteria),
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
    /// `mincore` right after `set_budget` returned, with the clients running.
    pub concurrent: Bytes,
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
    /// How far the quiescent `mincore` read over `budget + still_pinned + 2 MiB`.
    pub fn excess(&self) -> i64 {
        self.quiescent.0 as i64 - (self.to.0 + self.still_pinned.0 + RESIDENT_SLACK.0) as i64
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
) -> Client {
    let mut c = Client::default();
    while !stop.load(Ordering::Relaxed) {
        for i in hot_set(&model.tensors, loader.usage().budget) {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            let (id, t) = &model.tensors[i];
            let _open = gate.read().unwrap_or_else(PoisonError::into_inner);
            // The budget may have shrunk since the pass began. A tensor larger than it is
            // `TooLarge` by design, so skip it rather than ask.
            if pages_of(t) * PAGE_SIZE > loader.usage().budget {
                continue;
            }
            match loader.get(*id) {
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
pub fn run_resize(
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
    let model = prepare(config)?;
    let loader = open(config, config.budget)?;
    loader.record(TraceSink::new());
    let gate = RwLock::new(());
    let stop = AtomicBool::new(false);
    let steps = Mutex::new(Vec::new());
    let (mut hits, mut misses) = (0u64, 0u64);

    let clients = thread::scope(|s| -> io::Result<Vec<Client>> {
        let clients: Vec<_> = (0..CLIENTS)
            .map(|_| s.spawn(|| client(&loader, &model, config.budget, &gate, &stop)))
            .collect();
        let mut resizer = || -> io::Result<()> {
            let start = Instant::now();
            let mut k = 1u32;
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
                let at_ms = start.elapsed().as_secs_f64() * 1e3;
                let r = loader
                    .set_budget(Budget(to), Instant::now() + cycle.every)
                    .map_err(load_err)?;
                let concurrent = loader.resident_bytes()?;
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
                let (h, m) = drain_hits_and_misses(&loader);
                hits += h;
                misses += m;
                k += 1;
            }
            Ok(())
        };
        let resized = resizer();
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
    let excess = steps.iter().map(Step::excess).max().unwrap_or_default();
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
        at_most(Check::Resident, excess as f64 / (1 << 20) as f64, 0.0),
    ];
    Ok(ResizeReport {
        model: config.model.clone(),
        file: model.file,
        tensors: model.tensors.len(),
        budget: config.budget,
        cycle,
        evict: config.evict,
        warm: config.warm,
        clients,
        hits,
        misses,
        reread: loader.reread(),
        steps,
        before,
        after: SystemMemory::read()?,
        holds: holds(config.evict, config.warm, &criteria),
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

fn verdict(evict: Evict, warm: Warm, holds: bool) -> &'static str {
    match ((evict, warm) == (Evict::Invalidate, Warm::Pread), holds) {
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
        out += &format!("\n{}\n", verdict(self.evict, self.warm, self.holds));
        out
    }
}

impl ResizeReport {
    pub fn to_markdown(&self) -> String {
        let mut out = format!(
            "{} clients over {:.0} MiB, budget {:.0} ↔ {:.0} MiB every {} ms for {} s, evict {:?}, warm {:?}.\n\n",
            self.clients.len(),
            mib(self.file),
            mib(self.budget),
            mib(self.cycle.floor),
            self.cycle.every.as_millis(),
            self.cycle.length.as_secs(),
            self.evict,
            self.warm,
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
            verdict(self.evict, self.warm, self.holds),
        );
        out
    }
}

#[cfg(test)]
mod tests;
