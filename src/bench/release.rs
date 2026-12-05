//! How fast this process can give memory back, by which mechanism, and what refaulting costs.
//!
//! Each trial fills a region, releases it one way, watches the process footprint and the
//! system page counts at fixed settle points, then touches every page again and counts how
//! many still held their old contents.

use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant},
};

use serde::Serialize;

use super::sys;
pub use super::sys::Faults;
use crate::loader::sys::{
    Anon, FileMap, MADV_DONTNEED, MADV_FREE, MADV_FREE_REUSABLE, MADV_FREE_REUSE, Mapping,
    VM_PURGABLE_EMPTY, VM_PURGABLE_NONVOLATILE, VM_PURGABLE_VOLATILE,
};
use crate::stats::{Bytes, PressureLevel, SystemMemory, self_footprint};

/// When the system page counts are read again after the release call returns.
pub const SETTLE: [Duration; 2] = [Duration::from_millis(100), Duration::from_millis(500)];

const WORD: usize = size_of::<u64>();
/// I/O size for writing and reading the weights-like file.
pub(super) const CHUNK: usize = 8 << 20;
pub(super) const MIB: f64 = (1u64 << 20) as f64;

/// One way of giving a region back to the system.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Mechanism {
    /// Anonymous memory, not released: the noise floor for the system page counts.
    Control,
    /// Anonymous memory, `munmap`.
    Munmap,
    /// Anonymous memory, `madvise(MADV_DONTNEED)`.
    Dontneed,
    /// Anonymous memory, `madvise(MADV_FREE)`.
    Free,
    /// Anonymous memory, `madvise(MADV_FREE_REUSABLE)`, then `MADV_FREE_REUSE` before reuse.
    FreeReusable,
    /// Mach purgeable memory made volatile, then nonvolatile before reuse.
    Purgeable,
    /// Read-only file mapping, `munmap`, then mapped again before reuse.
    FileMunmap,
    /// Read-only file mapping, `madvise(MADV_DONTNEED)`.
    FileDontneed,
}

impl Mechanism {
    pub const ALL: [Self; 8] = [
        Self::Control,
        Self::Munmap,
        Self::Dontneed,
        Self::Free,
        Self::FreeReusable,
        Self::Purgeable,
        Self::FileMunmap,
        Self::FileDontneed,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Control => "control",
            Self::Munmap => "munmap",
            Self::Dontneed => "dontneed",
            Self::Free => "free",
            Self::FreeReusable => "free-reusable",
            Self::Purgeable => "purgeable",
            Self::FileMunmap => "file-munmap",
            Self::FileDontneed => "file-dontneed",
        }
    }

    pub fn is_file(self) -> bool {
        matches!(self, Self::FileMunmap | Self::FileDontneed)
    }
}

/// The value of the `index`th u64 in a region filled with `seed`: splitmix64, so the data is
/// incompressible, never zero, and checkable at any offset without keeping a copy.
pub fn word(seed: u64, index: u64) -> u64 {
    let mut z = seed.wrapping_add(index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)) | 1
}

/// The process footprint and system memory at one instant.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Snapshot {
    pub footprint: Bytes,
    pub system: SystemMemory,
}

impl Snapshot {
    pub fn take() -> io::Result<Self> {
        Ok(Self {
            footprint: self_footprint()?,
            system: SystemMemory::read()?,
        })
    }

    /// Free, speculative, inactive and purgeable pages: the ones the system takes first when
    /// it needs memory.
    pub fn reclaimable_pages(&self) -> u64 {
        let s = &self.system;
        s.free.0 + s.speculative.0 + s.inactive.0 + s.purgeable.0
    }
}

/// Everything one trial measured. Durations are in nanoseconds.
#[derive(Clone, Debug, Serialize)]
pub struct Trial {
    pub mechanism: Mechanism,
    pub repeat: usize,
    pub size: Bytes,
    pub pages: u64,
    /// Filling the region (anonymous: write every word) or the first read of a cold file
    /// (one word per page).
    pub first_touch_ns: u64,
    pub first_touch_faults: Faults,
    pub release_ns: u64,
    /// The call that makes the region usable again (map again, `MADV_FREE_REUSE`, nonvolatile).
    pub reuse_ns: Option<u64>,
    /// Touching one word per page after reuse: anonymous pages are read, checked and written,
    /// file pages are read and checked.
    pub refault_ns: u64,
    pub refault_faults: Faults,
    /// The same pass run again straight after the refault: the cost of the touch loop itself.
    pub retouch_ns: u64,
    /// Pages whose first word still held the value written before the release.
    pub survived_pages: u64,
    /// Purgeable only: the region was `VM_PURGABLE_EMPTY` when made nonvolatile again.
    pub purged: Option<bool>,
    /// File only: reading the whole file with `read` and `F_NOCACHE`, before it is mapped.
    pub uncached_read_ns: Option<u64>,
    /// File only: pages `mincore` reported resident just before the first touch.
    pub resident_before_first_touch: Option<u64>,
    /// Pages `mincore` reported resident just before the refault. For anonymous memory, pages
    /// the compressor or swap took are not resident.
    pub resident_before_refault: u64,
    /// Before the region exists (file: after the file is written and mapped, before touching).
    pub baseline: Snapshot,
    /// After the first touch, just before the release call.
    pub filled: Snapshot,
    /// Just after the release call returns.
    pub released: Snapshot,
    /// At each [`SETTLE`] point after the release call returns.
    pub settled: [Snapshot; 2],
    pub refaulted: Snapshot,
}

impl Trial {
    fn page_mib(&self, pages: i128) -> f64 {
        (pages * i128::from(self.filled.system.page_size.0)) as f64 / MIB
    }

    /// Footprint the release took off the process, in MiB.
    pub fn footprint_drop_mib(&self) -> f64 {
        bytes_delta_mib(self.filled.footprint, self.released.footprint)
    }

    /// Footprint the first touch added, in MiB.
    pub fn footprint_growth_mib(&self) -> f64 {
        bytes_delta_mib(self.filled.footprint, self.baseline.footprint)
    }

    /// Change in free pages from just before the release to `at`, in MiB.
    pub fn free_delta_mib(&self, at: &Snapshot) -> f64 {
        self.page_mib(i128::from(at.system.free.0) - i128::from(self.filled.system.free.0))
    }

    pub fn reclaimable_delta_mib(&self, at: &Snapshot) -> f64 {
        self.page_mib(
            i128::from(at.reclaimable_pages()) - i128::from(self.filled.reclaimable_pages()),
        )
    }

    pub fn compressor_delta_mib(&self, at: &Snapshot) -> f64 {
        self.page_mib(
            i128::from(at.system.compressor.0) - i128::from(self.filled.system.compressor.0),
        )
    }

    pub fn purgeable_delta_mib(&self, at: &Snapshot) -> f64 {
        self.page_mib(
            i128::from(at.system.purgeable.0) - i128::from(self.filled.system.purgeable.0),
        )
    }

    /// Milliseconds per GiB to make the region usable again and touch every page.
    pub fn get_back_ms_per_gib(&self) -> f64 {
        let ns = self.reuse_ns.unwrap_or(0) + self.refault_ns;
        ns as f64 / 1e6 / (self.size.0 as f64 / (1u64 << 30) as f64)
    }
}

fn bytes_delta_mib(a: Bytes, b: Bytes) -> f64 {
    (i128::from(a.0) - i128::from(b.0)) as f64 / MIB
}

pub(super) fn gib_per_s(size: Bytes, ns: u64) -> f64 {
    (size.0 as f64 / (1u64 << 30) as f64) / (ns.max(1) as f64 / 1e9)
}

pub(super) fn nanos(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

pub(super) fn timed<T>(f: impl FnOnce() -> T) -> (u64, T) {
    let start = Instant::now();
    let out = f();
    (nanos(start.elapsed()), out)
}

/// A timed pass over the pages, with the page faults it took.
pub(super) fn pass<T>(f: impl FnOnce() -> T) -> (u64, Faults, T) {
    let before = Faults::now();
    let (ns, out) = timed(f);
    (ns, Faults::now().since(before), out)
}

/// Median, minimum and maximum of a set of runs.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Stat {
    pub median: f64,
    pub min: f64,
    pub max: f64,
}

impl Stat {
    pub fn of(values: impl IntoIterator<Item = f64>) -> Option<Self> {
        let mut v: Vec<f64> = values.into_iter().collect();
        if v.is_empty() {
            return None;
        }
        v.sort_by(f64::total_cmp);
        let mid = v.len() / 2;
        let median = if v.len().is_multiple_of(2) {
            (v[mid - 1] + v[mid]) / 2.0
        } else {
            v[mid]
        };
        Some(Self {
            median,
            min: v[0],
            max: v[v.len() - 1],
        })
    }
}

/// Per-mechanism statistics over its trials. Times are in microseconds or milliseconds as
/// named, sizes in MiB, page deltas measured from just before the release call.
#[derive(Clone, Debug, Serialize)]
pub struct Summary {
    pub mechanism: Mechanism,
    pub trials: usize,
    pub release_us: Stat,
    pub footprint_growth_mib: Stat,
    pub footprint_drop_mib: Stat,
    /// Free pages just after the release, then at each [`SETTLE`] point.
    pub free_mib: [Stat; 3],
    pub reclaimable_mib_settled: Stat,
    pub compressor_mib_settled: Stat,
    pub purgeable_mib_settled: Stat,
    pub reuse_us: Option<Stat>,
    pub refault_ms: Stat,
    pub retouch_ms: Stat,
    /// Faults per page during the refault, minor and major.
    pub refault_minor_faults_per_page: Stat,
    pub refault_major_faults_per_page: Stat,
    pub get_back_ms_per_gib: Stat,
    pub survived_fraction: Stat,
    pub purged_trials: Option<usize>,
    /// File only: the first read of the file, which `resident_before_first_touch` says came
    /// from SSD or from the cache.
    pub first_touch_gib_per_s: Option<Stat>,
    pub uncached_read_gib_per_s: Option<Stat>,
    /// File only: faults that waited on I/O during the first read, per page.
    pub first_touch_major_faults_per_page: Option<Stat>,
    pub resident_fraction_before_first_touch: Option<Stat>,
    pub resident_fraction_before_refault: Stat,
}

impl Summary {
    fn of(mechanism: Mechanism, trials: &[&Trial]) -> Option<Self> {
        let stat = |f: &dyn Fn(&Trial) -> f64| Stat::of(trials.iter().map(|t| f(t)));
        let opt = |f: &dyn Fn(&Trial) -> Option<f64>| {
            let v: Option<Vec<f64>> = trials.iter().map(|t| f(t)).collect();
            v.and_then(Stat::of)
        };
        let fraction = |n: u64, t: &Trial| n as f64 / t.pages as f64;
        let last = |t: &Trial| t.settled[SETTLE.len() - 1];
        Some(Self {
            mechanism,
            trials: trials.len(),
            release_us: stat(&|t| t.release_ns as f64 / 1e3)?,
            footprint_growth_mib: stat(&Trial::footprint_growth_mib)?,
            footprint_drop_mib: stat(&Trial::footprint_drop_mib)?,
            free_mib: [
                stat(&|t| t.free_delta_mib(&t.released))?,
                stat(&|t| t.free_delta_mib(&t.settled[0]))?,
                stat(&|t| t.free_delta_mib(&t.settled[1]))?,
            ],
            reclaimable_mib_settled: stat(&|t| t.reclaimable_delta_mib(&last(t)))?,
            compressor_mib_settled: stat(&|t| t.compressor_delta_mib(&last(t)))?,
            purgeable_mib_settled: stat(&|t| t.purgeable_delta_mib(&last(t)))?,
            reuse_us: opt(&|t| t.reuse_ns.map(|ns| ns as f64 / 1e3)),
            refault_ms: stat(&|t| t.refault_ns as f64 / 1e6)?,
            retouch_ms: stat(&|t| t.retouch_ns as f64 / 1e6)?,
            refault_minor_faults_per_page: stat(&|t| fraction(t.refault_faults.minor, t))?,
            refault_major_faults_per_page: stat(&|t| fraction(t.refault_faults.major, t))?,
            get_back_ms_per_gib: stat(&Trial::get_back_ms_per_gib)?,
            survived_fraction: stat(&|t| fraction(t.survived_pages, t))?,
            purged_trials: trials
                .iter()
                .map(|t| t.purged)
                .collect::<Option<Vec<bool>>>()
                .map(|p| p.iter().filter(|&&b| b).count()),
            first_touch_gib_per_s: mechanism
                .is_file()
                .then(|| stat(&|t| gib_per_s(t.size, t.first_touch_ns)))
                .flatten(),
            uncached_read_gib_per_s: opt(&|t| t.uncached_read_ns.map(|ns| gib_per_s(t.size, ns))),
            first_touch_major_faults_per_page: mechanism
                .is_file()
                .then(|| stat(&|t| fraction(t.first_touch_faults.major, t)))
                .flatten(),
            resident_fraction_before_first_touch: opt(&|t| {
                t.resident_before_first_touch.map(|n| fraction(n, t))
            }),
            resident_fraction_before_refault: stat(&|t| fraction(t.resident_before_refault, t))?,
        })
    }
}

pub struct Config {
    pub size: Bytes,
    pub repeats: usize,
    pub mechanisms: Vec<Mechanism>,
    /// Where the weights-like files are written; they are removed after each trial.
    pub dir: PathBuf,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub size: Bytes,
    pub page_size: Bytes,
    pub repeats: usize,
    /// Set when the run stopped before all trials because pressure reached critical.
    pub stopped_early: Option<String>,
    pub summaries: Vec<Summary>,
    pub trials: Vec<Trial>,
}

/// Runs `repeats` rounds; each round runs every mechanism once, in order, so drift in the
/// system's state spreads across mechanisms instead of landing on one. `on_trial` sees each
/// trial as it finishes.
///
/// Refuses to start at critical pressure, and stops early if a round would start there.
pub fn run(config: &Config, mut on_trial: impl FnMut(&Trial)) -> io::Result<Report> {
    let start = SystemMemory::read()?;
    if start.pressure == PressureLevel::Critical {
        return Err(io::Error::other(
            "memory pressure is critical; refusing to allocate more",
        ));
    }
    let page_size = start.page_size;
    let len = usize::try_from(config.size.0).map_err(io::Error::other)?;
    if len == 0 || !len.is_multiple_of(page_size.0 as usize) {
        return Err(io::Error::other(format!(
            "size must be a positive multiple of the {} byte page size",
            page_size.0
        )));
    }

    let mut trials = Vec::new();
    let mut stopped_early = None;
    'rounds: for repeat in 0..config.repeats {
        for &mechanism in &config.mechanisms {
            if SystemMemory::read()?.pressure == PressureLevel::Critical {
                stopped_early = Some(format!(
                    "pressure reached critical before {} round {repeat}",
                    mechanism.name()
                ));
                break 'rounds;
            }
            let seed = word(u64::from(std::process::id()), trials.len() as u64);
            let trial = if mechanism.is_file() {
                file_trial(mechanism, repeat, len, page_size, seed, &config.dir)?
            } else {
                anon_trial(mechanism, repeat, len, page_size, seed)?
            };
            on_trial(&trial);
            trials.push(trial);
        }
    }

    let summaries = config
        .mechanisms
        .iter()
        .filter_map(|&m| {
            let of_m: Vec<&Trial> = trials.iter().filter(|t| t.mechanism == m).collect();
            Summary::of(m, &of_m)
        })
        .collect();
    Ok(Report {
        size: config.size,
        page_size,
        repeats: config.repeats,
        stopped_early,
        summaries,
        trials,
    })
}

/// Runs the release `call` and times it, then takes a snapshot just after it returns and at
/// each [`SETTLE`] point after it returns.
///
/// Returns what `call` kept, the call's duration in ns, the snapshot just after it, and the
/// settled snapshots.
pub(super) fn release<T, S>(
    call: impl FnOnce() -> io::Result<T>,
    mut snapshot: impl FnMut() -> io::Result<S>,
) -> io::Result<(T, u64, S, [S; 2])> {
    let start = Instant::now();
    let kept = call()?;
    let returned = Instant::now();
    let released = snapshot()?;
    let mut at = |delay: Duration| {
        thread::sleep(delay.saturating_sub(returned.elapsed()));
        snapshot()
    };
    let settled = [at(SETTLE[0])?, at(SETTLE[1])?];
    Ok((kept, nanos(returned - start), released, settled))
}

fn words_per_page(page_size: Bytes) -> usize {
    page_size.0 as usize / WORD
}

/// Reads the first word of every page and counts those that match `seed`'s data.
pub(super) fn check_pages(map: &Mapping, page_size: Bytes, seed: u64) -> u64 {
    let step = words_per_page(page_size);
    (0..map.len() / WORD)
        .step_by(step)
        .filter(|&i| map.read_word(i) == word(seed, i as u64))
        .count() as u64
}

/// [`check_pages`], then writes the expected value back so every page is dirty again.
fn check_and_dirty_pages(region: &mut Anon, page_size: Bytes, seed: u64) -> u64 {
    let step = words_per_page(page_size);
    let mut survived = 0;
    for i in (0..region.len() / WORD).step_by(step) {
        let expected = word(seed, i as u64);
        if region.read_word(i) == expected {
            survived += 1;
        }
        region.write_word(i, expected);
    }
    survived
}

fn anon_trial(
    mechanism: Mechanism,
    repeat: usize,
    len: usize,
    page_size: Bytes,
    seed: u64,
) -> io::Result<Trial> {
    let baseline = Snapshot::take()?;
    let mut region = if mechanism == Mechanism::Purgeable {
        Anon::purgeable(len)?
    } else {
        Anon::map(len)?
    };
    let (first_touch_ns, first_touch_faults, ()) = pass(|| {
        for (i, w) in region.words_mut().iter_mut().enumerate() {
            *w = word(seed, i as u64);
        }
    });
    let filled = Snapshot::take()?;

    let (kept, release_ns, released, settled) = release(
        || match mechanism {
            Mechanism::Control => Ok(Some(region)),
            Mechanism::Munmap => region.unmap().map(|()| None),
            Mechanism::Dontneed => region.advise(MADV_DONTNEED).map(|()| Some(region)),
            Mechanism::Free => region.advise(MADV_FREE).map(|()| Some(region)),
            Mechanism::FreeReusable => region.advise(MADV_FREE_REUSABLE).map(|()| Some(region)),
            Mechanism::Purgeable => region
                .set_purgeable_state(VM_PURGABLE_VOLATILE)
                .map(|_| Some(region)),
            Mechanism::FileMunmap | Mechanism::FileDontneed => unreachable!("file mechanism"),
        },
        Snapshot::take,
    )?;

    let mut purged = None;
    let (reuse_ns, mut region) = match (mechanism, kept) {
        (Mechanism::Munmap, None) => {
            let (ns, region) = timed(|| Anon::map(len));
            (Some(ns), region?)
        }
        (Mechanism::FreeReusable, Some(region)) => {
            let (ns, r) = timed(|| region.advise(MADV_FREE_REUSE));
            r?;
            (Some(ns), region)
        }
        (Mechanism::Purgeable, Some(region)) => {
            let (ns, old) = timed(|| region.set_purgeable_state(VM_PURGABLE_NONVOLATILE));
            purged = Some(old? == VM_PURGABLE_EMPTY);
            (Some(ns), region)
        }
        (_, Some(region)) => (None, region),
        (_, None) => unreachable!("only munmap drops the region"),
    };
    let resident_before_refault = region.resident_pages()? as u64;
    let (refault_ns, refault_faults, survived_pages) =
        pass(|| check_and_dirty_pages(&mut region, page_size, seed));
    let (retouch_ns, _) = timed(|| check_and_dirty_pages(&mut region, page_size, seed));
    let refaulted = Snapshot::take()?;
    drop(region);

    Ok(Trial {
        mechanism,
        repeat,
        size: Bytes(len as u64),
        pages: (len / page_size.0 as usize) as u64,
        first_touch_ns,
        first_touch_faults,
        release_ns,
        reuse_ns,
        refault_ns,
        refault_faults,
        retouch_ns,
        survived_pages,
        purged,
        uncached_read_ns: None,
        resident_before_first_touch: None,
        resident_before_refault,
        baseline,
        filled,
        released,
        settled,
        refaulted,
    })
}

/// Writes `len` bytes of `seed`'s data with the buffer cache turned off, so the file's pages
/// start out on SSD only.
pub(super) fn write_weights(file: &mut File, len: usize, seed: u64) -> io::Result<()> {
    sys::set_nocache(file)?;
    let mut chunk = Vec::with_capacity(CHUNK);
    for start in (0..len).step_by(CHUNK) {
        chunk.clear();
        let words = (start / WORD..(start + CHUNK).min(len) / WORD).map(|i| word(seed, i as u64));
        chunk.extend(words.flat_map(u64::to_ne_bytes));
        file.write_all(&chunk)?;
    }
    file.sync_all()
}

/// Reads the whole file with the buffer cache turned off, `CHUNK` bytes per `read`, and counts
/// the pages whose first word matches `seed`'s data.
fn read_uncached(path: &Path, len: usize, page_size: Bytes, seed: u64) -> io::Result<u64> {
    let mut file = File::open(path)?;
    sys::set_nocache(&file)?;
    let mut chunk = vec![0u8; CHUNK];
    let mut correct = 0;
    for start in (0..len).step_by(CHUNK) {
        let n = CHUNK.min(len - start);
        file.read_exact(&mut chunk[..n])?;
        for offset in (0..n).step_by(page_size.0 as usize) {
            let w = u64::from_ne_bytes(chunk[offset..offset + WORD].try_into().unwrap());
            correct += u64::from(w == word(seed, ((start + offset) / WORD) as u64));
        }
    }
    Ok(correct)
}

fn file_trial(
    mechanism: Mechanism,
    repeat: usize,
    len: usize,
    page_size: Bytes,
    seed: u64,
    dir: &Path,
) -> io::Result<Trial> {
    let path = dir.join(format!(
        "elastic-bench-{}-{seed:016x}.bin",
        std::process::id()
    ));
    let weights = TempFile::create(path, |file| write_weights(file, len, seed))?;
    let trial = file_trial_on(mechanism, repeat, len, page_size, seed, weights.path())?;
    weights.remove()?;
    Ok(trial)
}

/// A file the bench wrote. A successful trial removes it with [`TempFile::remove`], which
/// reports a failed removal; on any error path, dropping it removes the file best-effort so a
/// failed write or trial leaves nothing on disk behind the original error.
pub(super) struct TempFile(Option<PathBuf>);

impl TempFile {
    /// Creates `path` and fills it with `write`, removing it again if `write` fails.
    pub(super) fn create(
        path: PathBuf,
        write: impl FnOnce(&mut File) -> io::Result<()>,
    ) -> io::Result<Self> {
        let mut file = File::create(&path)?;
        let temp = Self(Some(path));
        write(&mut file)?;
        Ok(temp)
    }

    pub(super) fn path(&self) -> &Path {
        self.0.as_deref().expect("not yet removed")
    }

    /// Removes the file, returning the error if it can't be removed.
    pub(super) fn remove(mut self) -> io::Result<()> {
        fs::remove_file(self.0.take().expect("not yet removed"))
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = fs::remove_file(path);
        }
    }
}

fn file_trial_on(
    mechanism: Mechanism,
    repeat: usize,
    len: usize,
    page_size: Bytes,
    seed: u64,
    path: &Path,
) -> io::Result<Trial> {
    let ps = page_size.0 as usize;
    let pages = (len / ps) as u64;
    let (uncached_read_ns, correct) = timed(|| read_uncached(path, len, page_size, seed));
    if correct? != pages {
        return Err(io::Error::other("uncached read returned wrong data"));
    }
    let file = File::open(path)?;
    // SAFETY: `path` is the trial's own temp file, which nothing writes after it is built.
    let map = unsafe { FileMap::map(&file, len) }?;
    let resident_before_first_touch = map.resident_pages()? as u64;
    let baseline = Snapshot::take()?;
    let (first_touch_ns, first_touch_faults, correct) = pass(|| check_pages(&map, page_size, seed));
    if correct != pages {
        return Err(io::Error::other(format!(
            "file read back {correct} of {pages} pages correctly"
        )));
    }
    let filled = Snapshot::take()?;

    let (kept, release_ns, released, settled) = release(
        || match mechanism {
            Mechanism::FileMunmap => map.unmap().map(|()| None),
            Mechanism::FileDontneed => map.advise(MADV_DONTNEED).map(|()| Some(map)),
            _ => unreachable!("anonymous mechanism"),
        },
        Snapshot::take,
    )?;

    let (reuse_ns, map) = match kept {
        Some(map) => (None, map),
        None => {
            // SAFETY: as above.
            let (ns, map) = timed(|| unsafe { FileMap::map(&file, len) });
            (Some(ns), map?)
        }
    };
    let resident_before_refault = map.resident_pages()? as u64;
    let (refault_ns, refault_faults, survived_pages) = pass(|| check_pages(&map, page_size, seed));
    let (retouch_ns, _) = timed(|| check_pages(&map, page_size, seed));
    let refaulted = Snapshot::take()?;

    Ok(Trial {
        mechanism,
        repeat,
        size: Bytes(len as u64),
        pages,
        first_touch_ns,
        first_touch_faults,
        release_ns,
        reuse_ns,
        refault_ns,
        refault_faults,
        retouch_ns,
        survived_pages,
        purged: None,
        uncached_read_ns: Some(uncached_read_ns),
        resident_before_first_touch: Some(resident_before_first_touch),
        resident_before_refault,
        baseline,
        filled,
        released,
        settled,
        refaulted,
    })
}

impl Stat {
    /// `median (min–max)` with `decimals` places.
    pub(super) fn cell(&self, decimals: usize) -> String {
        format!(
            "{:.d$} ({:.d$}–{:.d$})",
            self.median,
            self.min,
            self.max,
            d = decimals
        )
    }
}

pub(super) fn opt_cell(stat: Option<Stat>, decimals: usize) -> String {
    stat.map_or_else(|| "–".to_owned(), |s| s.cell(decimals))
}

impl Report {
    /// Two Markdown tables (release, then refault) plus a line on the starting state.
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let pressures: Vec<&str> = self
            .trials
            .iter()
            .flat_map(|t| [t.baseline.system.pressure, t.refaulted.system.pressure])
            .map(|p| match p {
                PressureLevel::Normal => "normal",
                PressureLevel::Warn => "warn",
                PressureLevel::Critical => "critical",
            })
            .collect();
        let swap = Stat::of(
            self.trials
                .iter()
                .flat_map(|t| [t.baseline.system.swap.used, t.refaulted.system.swap.used])
                .map(|b| b.0 as f64 / MIB),
        );
        out.push_str(&format!(
            "Region {} MiB, page {} KiB, {} repeats. Pressure seen: {}. Swap used: {} MiB.\n",
            self.size.0 >> 20,
            self.page_size.0 >> 10,
            self.repeats,
            dedup(pressures).join(", "),
            opt_cell(swap, 0),
        ));
        if let Some(why) = &self.stopped_early {
            out.push_str(&format!("Stopped early: {why}.\n"));
        }
        let ms: Vec<String> = SETTLE.iter().map(|d| d.as_millis().to_string()).collect();
        let last = &ms[ms.len() - 1];
        out.push_str(&format!(
            "\nRelease. Cells are median (min–max). Page deltas are from just before the release call.\n\n\
             | mechanism | release call µs | footprint grew MiB | footprint dropped MiB | Δ free MiB at 0 ms | Δ free at {} ms | Δ free at {last} ms | Δ free+spec+inactive+purgeable at {last} ms | Δ compressor at {last} ms | Δ purgeable at {last} ms |\n\
             |---|---|---|---|---|---|---|---|---|---|\n",
            ms[0]
        ));
        for s in &self.summaries {
            out.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                s.mechanism.name(),
                s.release_us.cell(1),
                s.footprint_growth_mib.cell(0),
                s.footprint_drop_mib.cell(0),
                s.free_mib[0].cell(0),
                s.free_mib[1].cell(0),
                s.free_mib[2].cell(0),
                s.reclaimable_mib_settled.cell(0),
                s.compressor_mib_settled.cell(0),
                s.purgeable_mib_settled.cell(0),
            ));
        }
        out.push_str(
            "\nGetting it back. The refault touches one word per page; ms/GiB counts the reuse call too.\n\n\
             | mechanism | reuse call µs | refault ms | retouch ms | reuse + refault ms/GiB | faults/page minor, major | pages survived | purged trials | resident before refault | file read() F_NOCACHE GiB/s | file first mmap read GiB/s | major faults/page in it | resident before it |\n\
             |---|---|---|---|---|---|---|---|---|---|---|---|---|\n",
        );
        for s in &self.summaries {
            out.push_str(&format!(
                "| {} | {} | {} | {} | {} | {}, {} | {} | {} | {} | {} | {} | {} | {} |\n",
                s.mechanism.name(),
                opt_cell(s.reuse_us, 1),
                s.refault_ms.cell(1),
                s.retouch_ms.cell(1),
                s.get_back_ms_per_gib.cell(0),
                s.refault_minor_faults_per_page.cell(2),
                s.refault_major_faults_per_page.cell(2),
                s.survived_fraction.cell(2),
                s.purged_trials
                    .map_or_else(|| "–".to_owned(), |n| format!("{n}/{}", s.trials)),
                s.resident_fraction_before_refault.cell(2),
                opt_cell(s.uncached_read_gib_per_s, 2),
                opt_cell(s.first_touch_gib_per_s, 2),
                opt_cell(s.first_touch_major_faults_per_page, 2),
                opt_cell(s.resident_fraction_before_first_touch, 2),
            ));
        }
        out
    }
}

pub(super) fn dedup(mut v: Vec<&str>) -> Vec<&str> {
    let mut seen = Vec::new();
    v.retain(|x| {
        let new = !seen.contains(x);
        if new {
            seen.push(*x);
        }
        new
    });
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stat_takes_median_min_max() {
        let s = Stat::of([3.0, 1.0, 2.0]).unwrap();
        assert_eq!((s.median, s.min, s.max), (2.0, 1.0, 3.0));
        let s = Stat::of([4.0, 1.0, 3.0, 2.0]).unwrap();
        assert_eq!((s.median, s.min, s.max), (2.5, 1.0, 4.0));
        assert_eq!(Stat::of([]), None);
    }

    #[test]
    fn words_are_nonzero_and_differ_by_seed_and_index() {
        for i in 0..10_000 {
            assert_ne!(word(7, i), 0);
            assert_ne!(word(7, i), word(7, i + 1));
            assert_ne!(word(7, i), word(8, i));
        }
    }

    fn snapshot(footprint: u64, free: u64, compressor: u64) -> Snapshot {
        let mut system = SystemMemory::read().unwrap();
        system.page_size = Bytes(16 << 10);
        system.free.0 = free;
        system.compressor.0 = compressor;
        Snapshot {
            footprint: Bytes(footprint),
            system,
        }
    }

    fn trial(mechanism: Mechanism, filled: Snapshot, released: Snapshot) -> Trial {
        Trial {
            mechanism,
            repeat: 0,
            size: Bytes(64 << 20),
            pages: 4096,
            first_touch_ns: 1,
            first_touch_faults: Faults::default(),
            release_ns: 2_000,
            reuse_ns: None,
            refault_ns: 500_000_000,
            refault_faults: Faults::default(),
            retouch_ns: 0,
            survived_pages: 1024,
            purged: None,
            uncached_read_ns: None,
            resident_before_first_touch: None,
            resident_before_refault: 0,
            baseline: snapshot(0, 0, 0),
            filled,
            released,
            settled: [released; 2],
            refaulted: released,
        }
    }

    #[test]
    fn settle_snapshots_wait_from_when_the_release_returns() {
        let call = Duration::from_millis(150);
        let (returned, ns, _, settled) = release(
            || {
                thread::sleep(call);
                Ok(Instant::now())
            },
            || Ok(Instant::now()),
        )
        .unwrap();
        assert!(ns >= nanos(call));
        for (taken, delay) in settled.into_iter().zip(SETTLE) {
            assert!(
                taken - returned >= delay,
                "{:?} < {delay:?}",
                taken - returned
            );
        }
    }

    #[test]
    fn weights_file_is_removed_when_writing_it_fails() {
        let path =
            std::env::temp_dir().join(format!("elastic-test-weights-{}.bin", std::process::id()));
        let failed = TempFile::create(path.clone(), |file| {
            file.write_all(&[1; 4096])?;
            Err(io::Error::other("disk full"))
        });
        assert!(failed.is_err());
        assert!(!path.exists());

        let written = TempFile::create(path.clone(), |file| file.write_all(&[1; 4096])).unwrap();
        assert_eq!(fs::metadata(&path).unwrap().len(), 4096);
        drop(written);
        assert!(!path.exists());
    }

    #[test]
    fn removing_the_weights_file_reports_failure() {
        let path =
            std::env::temp_dir().join(format!("elastic-test-remove-{}.bin", std::process::id()));
        let written = TempFile::create(path.clone(), |file| file.write_all(&[1; 16])).unwrap();
        fs::remove_file(&path).unwrap();
        assert!(written.remove().is_err());
    }

    #[test]
    fn deltas_convert_pages_and_bytes_to_signed_mib() {
        let t = trial(
            Mechanism::Munmap,
            snapshot(100 << 20, 1000, 500),
            snapshot(36 << 20, 1000 + 4096, 500 - 64),
        );
        assert_eq!(t.footprint_growth_mib(), 100.0);
        assert_eq!(t.footprint_drop_mib(), 64.0);
        assert_eq!(t.free_delta_mib(&t.released), 64.0);
        assert_eq!(t.compressor_delta_mib(&t.released), -1.0);
        assert_eq!(t.get_back_ms_per_gib(), 8000.0);
    }

    #[test]
    fn summary_skips_fields_a_mechanism_does_not_have() {
        let t = trial(Mechanism::Free, snapshot(64 << 20, 0, 0), snapshot(0, 0, 0));
        let s = Summary::of(Mechanism::Free, &[&t, &t]).unwrap();
        assert_eq!(s.trials, 2);
        assert_eq!(s.survived_fraction.median, 0.25);
        assert!(s.reuse_us.is_none() && s.purged_trials.is_none());
        assert!(s.first_touch_gib_per_s.is_none());
        assert!(Summary::of(Mechanism::Free, &[]).is_none());
    }

    #[test]
    fn markdown_has_a_row_per_mechanism_in_both_tables() {
        let t = trial(Mechanism::Free, snapshot(0, 0, 0), snapshot(0, 0, 0));
        let report = Report {
            size: t.size,
            page_size: Bytes(16 << 10),
            repeats: 1,
            stopped_early: None,
            summaries: vec![Summary::of(Mechanism::Free, &[&t]).unwrap()],
            trials: vec![t],
        };
        let md = report.to_markdown();
        assert_eq!(md.matches("\n| free |").count(), 2, "{md}");
    }
}
