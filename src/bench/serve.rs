//! The Stage 2 predicate on a real model file: the loader serves every tensor of a file larger
//! than its budget, with the right bytes, while `mincore` keeps the file's bytes in RAM under that
//! budget.
//!
//! A reference pass reads the file with `F_NOCACHE` and hashes each tensor. The loader then opens
//! the file, which invalidates all of it, and runs passes that `get` every tensor in file order,
//! hash the guard's bytes through the mapping, and drop the guard. Every `stride` gets, between
//! one get and the next, it samples the whole mapping with `mincore`, the ledger's charge, the
//! process footprint, system free pages and major faults. Sampling between gets, on the same
//! thread, is what keeps the scan honest: a whole-file `mincore` takes tens of milliseconds, and a
//! scan concurrent with gets counts pages both before they are evicted and after others arrive.
//! Sampling time is outside the timed windows.

use std::{
    fs::File,
    io,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    time::Instant,
};

use serde::Serialize;

use super::release::{Stat, gib_per_s, nanos};
use super::sys::{self, Faults};
use crate::gguf::{TensorId, TensorInfo};
use crate::loader::{
    self, Budget, LoadError, Loader, Paths,
    policy::Lru,
    sys::{FileMap, page_size},
    tensor_pages,
    trace::{TraceKind, TraceSink},
};
use crate::stats::{Bytes, SystemMemory, self_footprint};

pub mod freeze;
pub mod hot;

const MIB: u64 = 1 << 20;
/// The reference pass reads in chunks of this size, a multiple of the hash's block.
const CHUNK: usize = 8 << 20;

/// The file must be at least this many times the budget.
pub const MIN_FILE_RATIO: f64 = 3.0;
/// How far `mincore` may read over the budget: the file's last page, rounded up, and pages shared
/// with a neighbouring tensor.
pub const RESIDENT_SLACK: Bytes = Bytes(2 * MIB);
pub const MAX_FOOTPRINT_GROWTH: Bytes = Bytes(64 * MIB);
/// Bytes read from SSD per second, timed from the `get` through the hash of its bytes.
pub const MIN_GIB_PER_S: f64 = 1.2;
/// Major faults during guard reads, as a share of the pages those reads touched.
pub const MAX_MAJOR_FAULT_SHARE: f64 = 0.01;

/// How the run treats eviction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Evict {
    /// The loader as built: `msync(MS_INVALIDATE)` on page runs no resident tensor uses.
    Invalidate,
    /// Control: the loader's budget is the file size, so it never evicts. The criteria still use
    /// the stated budget, and the run is void unless RAM then peaks above 3x that budget.
    None,
    /// Control: evict with `madvise(MADV_DONTNEED)`, which leaves the pages in RAM. The `mincore`
    /// bound must fail, or it would hold however the loader evicted.
    Dontneed,
}

/// How the run warms a tensor before its guard is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Warm {
    /// The loader as built: buffered `pread`s into the page cache.
    Pread,
    /// Control: no read, so the guard's reads fault the pages in. The throughput and major-fault
    /// bounds must both fail, or they would hold without the `pread` path.
    Fault,
}

/// When a cold admission evicts its victims, in the resize run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Order {
    /// The loader as built: the victims leave RAM before the tensor's read starts.
    EvictFirst,
    /// Control: read the tensor, then evict the victims. RAM exceeds the budget by the victims
    /// while the read runs and is back under it before the `get` returns, so the frozen bound
    /// must fail and the quiescent one may hold.
    ReadFirst,
}

/// Whether the run did what its modes exist to show. The loader as built must pass every
/// criterion. Each control must break the bound it targets, or that bound proves nothing.
pub fn holds(evict: Evict, warm: Warm, measured: &Measured, criteria: &[Criterion]) -> bool {
    let fails = |check: Check| criteria.iter().any(|c| c.check == check && !c.pass);
    if (evict, warm) == (Evict::Invalidate, Warm::Pread) {
        return criteria.iter().all(|c| c.pass);
    }
    let evict_holds = match evict {
        Evict::Invalidate => true,
        Evict::None => measured.max_resident.0 as f64 > MIN_FILE_RATIO * measured.budget.0 as f64,
        Evict::Dontneed => fails(Check::Resident),
    };
    let warm_holds = match warm {
        Warm::Pread => true,
        Warm::Fault => fails(Check::Throughput) && fails(Check::MajorFaults),
    };
    evict_holds && warm_holds
}

#[derive(Clone, Debug)]
pub struct Config {
    pub model: PathBuf,
    pub budget: Bytes,
    pub passes: usize,
    pub evict: Evict,
    pub warm: Warm,
    /// Sample every this many gets.
    pub stride: usize,
}

/// One reading between two gets. `get` counts gets in the pass, so 0 is before the first.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Sample {
    pub pass: usize,
    pub get: usize,
    /// The file's bytes in RAM, by `mincore` over the whole mapping.
    pub resident: Bytes,
    pub resident_ns: u64,
    pub charged: Bytes,
    pub footprint: Bytes,
    pub free: Bytes,
    /// Major faults of the whole process since the loader opened.
    pub major_faults: u64,
}

/// What one pass over every tensor did.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Pass {
    /// Gets that found the tensor cold and read it from SSD.
    pub misses: usize,
    pub ssd_bytes: Bytes,
    /// Inside `get`: evicting victims and reading the tensor.
    pub get_ns: u64,
    /// Hashing the guard's bytes through the mapping.
    pub touch_ns: u64,
    pub pages_touched: u64,
    /// Major faults inside the hashes.
    pub major_faults: u64,
    /// Tensors whose hash differed from the reference pass.
    pub mismatches: Vec<String>,
}

impl Pass {
    pub fn gib_per_s(&self) -> f64 {
        gib_per_s(self.ssd_bytes, self.get_ns + self.touch_ns)
    }
}

/// The numbers the criteria judge, over all passes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Measured {
    pub file: Bytes,
    pub budget: Bytes,
    pub mismatches: usize,
    pub max_resident: Bytes,
    pub max_charged: Bytes,
    pub footprint_growth: Bytes,
    pub ssd_bytes: Bytes,
    /// Get plus hash, summed over every get.
    pub read_ns: u64,
    pub major_faults: u64,
    pub pages_touched: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Check {
    FileRatio,
    Hashes,
    Resident,
    Charged,
    Footprint,
    Throughput,
    MajorFaults,
}

impl Check {
    pub fn name(self) -> &'static str {
        match self {
            Self::FileRatio => "file / budget",
            Self::Hashes => "hash mismatches",
            Self::Resident => "max mincore MiB",
            Self::Charged => "max charged MiB",
            Self::Footprint => "footprint growth MiB",
            Self::Throughput => "GiB/s from SSD through the touch",
            Self::MajorFaults => "major faults / pages touched",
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

fn mib(b: Bytes) -> f64 {
    b.0 as f64 / MIB as f64
}

/// Judges a run against the Stage 2 predicate. Every criterion must pass.
pub fn criteria(m: &Measured) -> Vec<Criterion> {
    let at_least = |check, value: f64, limit: f64| Criterion {
        check,
        value,
        limit,
        pass: value >= limit,
    };
    let at_most = |check, value: f64, limit: f64| Criterion {
        check,
        value,
        limit,
        pass: value <= limit,
    };
    vec![
        at_least(
            Check::FileRatio,
            m.file.0 as f64 / m.budget.0.max(1) as f64,
            MIN_FILE_RATIO,
        ),
        at_most(Check::Hashes, m.mismatches as f64, 0.0),
        at_most(
            Check::Resident,
            mib(m.max_resident),
            mib(Bytes(m.budget.0.saturating_add(RESIDENT_SLACK.0))),
        ),
        at_most(Check::Charged, mib(m.max_charged), mib(m.budget)),
        at_most(
            Check::Footprint,
            mib(m.footprint_growth),
            mib(MAX_FOOTPRINT_GROWTH),
        ),
        at_least(
            Check::Throughput,
            gib_per_s(m.ssd_bytes, m.read_ns),
            MIN_GIB_PER_S,
        ),
        at_most(
            Check::MajorFaults,
            m.major_faults as f64 / m.pages_touched.max(1) as f64,
            MAX_MAJOR_FAULT_SHARE,
        ),
    ]
}

/// The `F_NOCACHE` read that every pass's hashes are checked against.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Reference {
    /// The file's bytes in RAM before the read, after invalidating them.
    pub resident_before: Bytes,
    pub ns: u64,
    pub gib_per_s: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub model: PathBuf,
    pub tensors: usize,
    pub evict: Evict,
    pub warm: Warm,
    pub budget: Bytes,
    /// What the loader was opened with: the budget, or the file size for `--evict none`.
    pub loader_budget: Bytes,
    pub stride: usize,
    pub reference: Reference,
    /// The hash on bytes already in RAM, to show it is not what limits the throughput.
    pub hash_gib_per_s: f64,
    /// `mincore` of the whole file just after `Loader::open`.
    pub resident_after_open: Bytes,
    pub footprint_before: Bytes,
    /// Microseconds per whole-file `mincore` sample.
    pub resident_us: Option<Stat>,
    pub before: SystemMemory,
    pub after: SystemMemory,
    pub passes: Vec<Pass>,
    pub samples: Vec<Sample>,
    pub measured: Measured,
    pub criteria: Vec<Criterion>,
    /// Whether the run showed what its mode exists to show (see [`Evict::holds`]).
    pub holds: bool,
}

/// A 4-lane multiply-xor hash over 32-byte blocks. It finds wrong bytes, not adversaries, and runs
/// far faster than the SSD, so a timed hash measures the touch.
struct Hasher {
    lanes: [u64; 4],
    len: u64,
}

const BLOCK: usize = 32;

impl Hasher {
    fn new() -> Self {
        Self {
            lanes: [
                0x243f_6a88_85a3_08d3,
                0x1319_8a2e_0370_7344,
                0xa409_3822_299f_31d0,
                0x082e_fa98_ec4e_6c89,
            ],
            len: 0,
        }
    }

    /// Every call but the last must pass a whole number of 32-byte blocks.
    fn update(&mut self, bytes: &[u8]) {
        debug_assert!(self.len.is_multiple_of(BLOCK as u64), "update after a tail");
        let (blocks, tail) = bytes.as_chunks::<BLOCK>();
        for block in blocks {
            self.mix(block);
        }
        if !tail.is_empty() {
            let mut last = [0u8; BLOCK];
            last[..tail.len()].copy_from_slice(tail);
            self.mix(&last);
        }
        self.len += bytes.len() as u64;
    }

    #[inline(always)]
    fn mix(&mut self, block: &[u8; BLOCK]) {
        let (words, _) = block.as_chunks::<8>();
        for (lane, word) in self.lanes.iter_mut().zip(words) {
            *lane = (*lane ^ u64::from_le_bytes(*word))
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .rotate_left(29);
        }
    }

    fn finish(&self) -> u64 {
        self.lanes.iter().fold(self.len, |h, &l| {
            (h ^ l).wrapping_mul(0xff51_afd7_ed55_8ccd)
        })
    }
}

pub(crate) fn hash(bytes: &[u8]) -> u64 {
    let mut h = Hasher::new();
    h.update(bytes);
    h.finish()
}

/// Invalidates the file's cached pages, then reads every tensor with `F_NOCACHE` and hashes it.
///
/// # Safety
///
/// As for [`run`].
unsafe fn reference(
    path: &Path,
    tensors: &[(TensorId, TensorInfo)],
) -> io::Result<(Reference, Vec<u64>)> {
    let file = File::open(path)?;
    let len = usize::try_from(file.metadata()?.len()).map_err(io::Error::other)?;
    // SAFETY: the caller keeps the file unchanged while the map lives.
    let map = unsafe { FileMap::map(&file, len) }?;
    map.invalidate(0..len)?;
    let resident_before = Bytes((map.resident_pages()? * page_size()) as u64);
    map.unmap()?;
    sys::set_nocache(&file)?;

    let mut buf = vec![0u8; CHUNK];
    let mut bytes = 0;
    let start = Instant::now();
    let mut hashes = Vec::with_capacity(tensors.len());
    for (_, t) in tensors {
        let mut h = Hasher::new();
        let end = t.offset + t.len.0;
        let mut at = t.offset;
        while at < end {
            let n = CHUNK.min((end - at) as usize);
            file.read_exact_at(&mut buf[..n], at)?;
            h.update(&buf[..n]);
            at += n as u64;
        }
        bytes += t.len.0;
        hashes.push(h.finish());
    }
    let ns = nanos(start.elapsed());
    Ok((
        Reference {
            resident_before,
            ns,
            gib_per_s: gib_per_s(Bytes(bytes), ns),
        },
        hashes,
    ))
}

/// The hash over 64 MiB already in RAM, best of 5.
fn hash_speed() -> f64 {
    let buf: Vec<u8> = (0..64 * MIB).map(|i| i as u8).collect();
    (0..5)
        .map(|_| {
            let start = Instant::now();
            std::hint::black_box(hash(std::hint::black_box(&buf)));
            gib_per_s(Bytes(buf.len() as u64), nanos(start.elapsed()))
        })
        .fold(0.0, f64::max)
}

pub(crate) fn load_err(e: LoadError) -> io::Error {
    match e {
        LoadError::Io(e) => e,
        other => io::Error::other(other.to_string()),
    }
}

struct Sampler<'l> {
    loader: &'l Loader,
    faults_at_open: u64,
    samples: Vec<Sample>,
}

impl Sampler<'_> {
    fn take(&mut self, pass: usize, get: usize) -> io::Result<()> {
        let start = Instant::now();
        let resident = self.loader.resident_bytes()?;
        let resident_ns = nanos(start.elapsed());
        let system = SystemMemory::read()?;
        self.samples.push(Sample {
            pass,
            get,
            resident,
            resident_ns,
            charged: Bytes(self.loader.usage().charged),
            footprint: self_footprint()?,
            free: system.free.to_bytes(system.page_size),
            major_faults: Faults::now().major.saturating_sub(self.faults_at_open),
        });
        Ok(())
    }
}

/// Runs the reference pass and `config.passes` passes, calling `on_pass` after each.
///
/// # Safety
///
/// `config.model` must not be truncated or rewritten until `run` returns, `on_pass` included. The
/// bench reads it through shared mappings, as [`Loader::open`] does.
pub unsafe fn run(config: &Config, mut on_pass: impl FnMut(usize, &Pass)) -> io::Result<Report> {
    if config.stride == 0 || config.passes == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "stride and passes must be at least 1",
        ));
    }
    let before = SystemMemory::read()?;
    let hash_gib_per_s = hash_speed();
    let index = crate::gguf::parse(&File::open(&config.model)?).map_err(io::Error::other)?;
    let tensors: Vec<(TensorId, TensorInfo)> =
        index.iter().map(|(id, t)| (id, t.clone())).collect();
    let file = index.file_len();
    // SAFETY: this function's caller keeps the model file unchanged.
    let (reference, expected) = unsafe { reference(&config.model, &tensors) }?;

    let loader_budget = match config.evict {
        Evict::Invalidate | Evict::Dontneed => config.budget,
        Evict::None => Bytes(file.0.next_multiple_of(page_size() as u64)),
    };
    let paths = Paths {
        evict: match config.evict {
            Evict::Dontneed => loader::Evict::DontNeed,
            Evict::Invalidate | Evict::None => loader::Evict::Invalidate,
        },
        warm: match config.warm {
            Warm::Pread => loader::Warm::Pread,
            Warm::Fault => loader::Warm::Fault,
        },
        ..Paths::default()
    };
    let footprint_before = self_footprint()?;
    // SAFETY: this function's caller keeps the model file unchanged.
    let loader = unsafe {
        Loader::open_with(
            &config.model,
            Budget(loader_budget),
            Box::new(Lru::new()),
            paths,
        )
    }
    .map_err(load_err)?;
    let resident_after_open = loader.resident_bytes()?;
    let mut sampler = Sampler {
        loader: &loader,
        faults_at_open: Faults::now().major,
        samples: Vec::new(),
    };

    let mut passes = Vec::with_capacity(config.passes);
    for n in 0..config.passes {
        sampler.take(n, 0)?;
        loader.record(TraceSink::new());
        let mut pass = Pass::default();
        for (i, (id, t)) in loader.tensors().enumerate() {
            let start = Instant::now();
            let guard = loader.get(id).map_err(load_err)?;
            let got = Instant::now();
            let faults = Faults::now();
            let digest = hash(&guard);
            let major = Faults::now().since(faults).major;
            pass.touch_ns += nanos(got.elapsed());
            pass.get_ns += nanos(got - start);
            drop(guard);
            pass.major_faults += major;
            pass.pages_touched += tensor_pages(t);
            if digest != expected[i] {
                pass.mismatches.push(t.name.clone());
            }
            if (i + 1) % config.stride == 0 || i + 1 == tensors.len() {
                sampler.take(n, i + 1)?;
            }
        }
        let trace = loader.take_trace().unwrap_or_default();
        for e in trace.events().iter().filter(|e| e.kind == TraceKind::Miss) {
            pass.misses += 1;
            pass.ssd_bytes.0 += index.get(e.tensor).len.0;
        }
        on_pass(n, &pass);
        passes.push(pass);
    }

    let samples = sampler.samples;
    let max_of = |f: fn(&Sample) -> Bytes| samples.iter().map(f).max().unwrap_or_default();
    let measured = Measured {
        file,
        budget: config.budget,
        mismatches: passes.iter().map(|p| p.mismatches.len()).sum(),
        max_resident: max_of(|s| s.resident),
        max_charged: max_of(|s| s.charged),
        footprint_growth: Bytes(max_of(|s| s.footprint).0.saturating_sub(footprint_before.0)),
        ssd_bytes: Bytes(passes.iter().map(|p| p.ssd_bytes.0).sum()),
        read_ns: passes.iter().map(|p| p.get_ns + p.touch_ns).sum(),
        major_faults: passes.iter().map(|p| p.major_faults).sum(),
        pages_touched: passes.iter().map(|p| p.pages_touched).sum(),
    };
    let criteria = criteria(&measured);
    Ok(Report {
        model: config.model.clone(),
        tensors: tensors.len(),
        evict: config.evict,
        warm: config.warm,
        budget: config.budget,
        loader_budget,
        stride: config.stride,
        reference,
        hash_gib_per_s,
        resident_after_open,
        footprint_before,
        resident_us: Stat::of(samples.iter().map(|s| s.resident_ns as f64 / 1e3)),
        before,
        after: SystemMemory::read()?,
        passes,
        samples,
        holds: holds(config.evict, config.warm, &measured, &criteria),
        measured,
        criteria,
    })
}

impl Report {
    pub fn to_markdown(&self) -> String {
        let mut out = format!(
            "{} tensors, {:.0} MiB file, budget {:.0} MiB (loader opened with {:.0} MiB), evict {:?}, warm {:?}, sampled every {} gets.\n\n",
            self.tensors,
            mib(self.measured.file),
            mib(self.budget),
            mib(self.loader_budget),
            self.evict,
            self.warm,
            self.stride,
        );
        out += "| criterion | value | limit | result |\n|---|---|---|---|\n";
        for c in &self.criteria {
            out += &format!(
                "| {} | {:.3} | {:.3} | {} |\n",
                c.check.name(),
                c.value,
                c.limit,
                if c.pass { "pass" } else { "FAIL" }
            );
        }
        out += "\n| pass | misses | SSD MiB | get ms | touch ms | GiB/s | major faults | pages touched | max mincore MiB | max charged MiB | min free MiB |\n|---|---|---|---|---|---|---|---|---|---|---|\n";
        for (n, p) in self.passes.iter().enumerate() {
            let samples = || self.samples.iter().filter(move |s| s.pass == n);
            out += &format!(
                "| {} | {} | {:.0} | {:.0} | {:.0} | {:.2} | {} | {} | {:.1} | {:.1} | {:.0} |\n",
                n + 1,
                p.misses,
                mib(p.ssd_bytes),
                p.get_ns as f64 / 1e6,
                p.touch_ns as f64 / 1e6,
                p.gib_per_s(),
                p.major_faults,
                p.pages_touched,
                mib(samples().map(|s| s.resident).max().unwrap_or_default()),
                mib(samples().map(|s| s.charged).max().unwrap_or_default()),
                mib(samples().map(|s| s.free).min().unwrap_or_default()),
            );
        }
        out += &format!(
            "\nReference `F_NOCACHE` read: {:.2} GiB/s from {:.1} MiB resident. Hash in RAM: {:.1} GiB/s. After open: {:.1} MiB resident. Whole-file mincore µs: {}. Pressure {:?}→{:?}, swap {}→{} MiB.\n\n{}\n",
            self.reference.gib_per_s,
            mib(self.reference.resident_before),
            self.hash_gib_per_s,
            mib(self.resident_after_open),
            self.resident_us.map_or_else(
                || "–".to_owned(),
                |s| format!("{:.0} ({:.0}–{:.0})", s.median, s.min, s.max)
            ),
            self.before.pressure,
            self.after.pressure,
            self.before.swap.used.0 >> 20,
            self.after.swap.used.0 >> 20,
            match (
                (self.evict, self.warm) == (Evict::Invalidate, Warm::Pread),
                self.holds
            ) {
                (true, true) => "PASS: every criterion holds.",
                (true, false) => "FAIL: a criterion does not hold.",
                (false, true) => "Control holds: the bound it targets failed, as it must.",
                (false, false) =>
                    "Control BROKEN: the bound it targets held anyway, so that bound proves nothing. The run is void.",
            }
        );
        out
    }
}

#[cfg(test)]
mod tests;
