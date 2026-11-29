//! How fast a cold file's pages can be brought into memory, and which call gives them back.
//!
//! Each trial writes a fresh file with `F_NOCACHE` and is rejected unless `mincore` reads it
//! 0% resident. It then warms the file one way and touches every page through a read-only
//! shared mapping, timing both, and evicts the mapping one way. Residency and system free pages
//! are read just after the eviction call returns and at each [`SETTLE`] point after it. An
//! optional hog process holds anonymous memory and keeps writing it for the whole run.

use std::{
    fs::File,
    io::{self, BufRead, BufReader, Write},
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
};

use serde::Serialize;

use super::release::{
    self, CHUNK, MIB, SETTLE, Stat, TempFile, check_pages, dedup, gib_per_s, opt_cell, pass, timed,
    word, write_weights,
};
use super::sys::{self, Faults};
use crate::loader::sys::{Anon, FileMap, MADV_DONTNEED};
use crate::stats::{Bytes, PressureLevel, SystemMemory, process_footprint};

/// An eviction counts as freeing the region at once when free pages rose by at least this
/// share of it just after the call returned.
pub const FREED_SHARE: f64 = 0.9;
/// The design needs `MS_INVALIDATE` to free the region at once in at least 4 of 5 trials.
pub const FREED_TRIALS: (usize, usize) = (4, 5);
/// The design needs `pread`, then touch, to warm at least this fast (median GiB/s).
pub const PREAD_MIN_GIB_PER_S: f64 = 1.2;

/// One way of bringing a cold file into memory. Every way ends by touching each page through
/// the mapping, inside the timed region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Warm {
    /// Page faults through the mapping, nothing else.
    Fault,
    /// Buffered 8 MiB `pread` calls over the whole file into one buffer.
    Pread,
    /// One `F_RDADVISE` per 8 MiB, which returns before the read is done.
    Rdadvise,
}

impl Warm {
    pub const ALL: [Self; 3] = [Self::Fault, Self::Pread, Self::Rdadvise];

    pub fn name(self) -> &'static str {
        match self {
            Self::Fault => "fault",
            Self::Pread => "pread",
            Self::Rdadvise => "rdadvise",
        }
    }
}

/// One way of evicting the warm mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Evict {
    /// No call: the noise floor for residency and free pages.
    None,
    /// `madvise(MADV_DONTNEED)`.
    Dontneed,
    /// `munmap`.
    Munmap,
    /// `msync(MS_INVALIDATE)`.
    MsInvalidate,
}

impl Evict {
    pub const ALL: [Self; 4] = [Self::None, Self::Dontneed, Self::Munmap, Self::MsInvalidate];

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Dontneed => "dontneed",
            Self::Munmap => "munmap",
            Self::MsInvalidate => "ms-invalidate",
        }
    }
}

/// System memory and the file's resident pages at one instant.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Point {
    pub system: SystemMemory,
    /// Pages of the file `mincore` reports resident, read through a fresh mapping.
    pub resident: u64,
}

/// Everything one trial measured. Durations are in nanoseconds.
#[derive(Clone, Debug, Serialize)]
pub struct Trial {
    pub warm: Warm,
    pub evict: Evict,
    pub repeat: usize,
    pub size: Bytes,
    pub pages: u64,
    /// The hog's footprint at the start of the trial, when a hog runs.
    pub hog_footprint: Option<Bytes>,
    /// The calls before the touch: the `pread`s or the `F_RDADVISE`s. 0 for faults.
    pub warm_ns: u64,
    /// Pages resident after the warm calls, just before the touch. Pages a warm call brought
    /// in and the system took back before the touch are missing here.
    pub resident_before_touch: u64,
    /// Reading and checking one word per page through the mapping.
    pub touch_ns: u64,
    /// One continuous window from the first warm call to the end of the touch, including the
    /// residency check between them. Asynchronous readahead (`F_RDADVISE`) keeps working during
    /// that check, so `warm_ns + touch_ns` alone would give it free time.
    pub warm_to_touch_ns: u64,
    pub touch_faults: Faults,
    pub resident_after_touch: u64,
    /// The `mincore` call that read `resident_after_touch`, over the whole mapping.
    pub mincore_ns: u64,
    /// Just before the eviction call.
    pub before_evict: SystemMemory,
    pub evict_ns: u64,
    /// Just after the eviction call returns, then at each [`SETTLE`] point after it returns.
    pub after: [Point; 3],
}

impl Trial {
    /// File size over the continuous warm-to-touch window.
    pub fn warm_gib_per_s(&self) -> f64 {
        gib_per_s(self.size, self.warm_to_touch_ns)
    }

    /// Change in free pages from just before the eviction call to `after[at]`, in MiB.
    pub fn freed_mib(&self, at: usize) -> f64 {
        let pages = i128::from(self.after[at].system.free.0) - i128::from(self.before_evict.free.0);
        (pages * i128::from(self.before_evict.page_size.0)) as f64 / MIB
    }

    /// Free pages rose by at least [`FREED_SHARE`] of the file just after the call returned.
    pub fn freed_at_once(&self) -> bool {
        self.freed_mib(0) >= FREED_SHARE * self.size.0 as f64 / MIB
    }

    fn fraction(&self, pages: u64) -> f64 {
        pages as f64 / self.pages as f64
    }
}

/// A trial dropped because its file was not cold before warming.
#[derive(Clone, Debug, Serialize)]
pub struct Rejection {
    pub warm: Warm,
    pub evict: Evict,
    pub repeat: usize,
    pub resident: u64,
    pub pages: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct WarmSummary {
    pub warm: Warm,
    pub trials: usize,
    pub warm_call_ms: Stat,
    pub touch_ms: Stat,
    /// Warm calls plus touch.
    pub gib_per_s: Stat,
    pub resident_before_touch: Stat,
    pub touch_major_faults_per_page: Stat,
    pub resident_after_touch: Stat,
    pub mincore_us: Stat,
}

#[derive(Clone, Debug, Serialize)]
pub struct EvictSummary {
    pub evict: Evict,
    pub warm: Warm,
    pub trials: usize,
    pub call_ms: Stat,
    /// Resident share of the file just after the call, then at each [`SETTLE`] point.
    pub resident: [Stat; 3],
    /// Change in free pages from just before the call, at the same points.
    pub freed_mib: [Stat; 3],
    /// Trials where free pages rose by at least [`FREED_SHARE`] of the file at 0 ms.
    pub freed_at_once: usize,
}

/// The two facts the Stage 2 loader rests on.
#[derive(Clone, Debug, Serialize)]
pub struct DesignCheck {
    /// `pread`-warmed `MS_INVALIDATE` trials, and how many freed the file at once.
    pub invalidate_trials: usize,
    pub invalidate_freed_at_once: usize,
    pub invalidate_pass: bool,
    pub pread_gib_per_s: Option<Stat>,
    pub pread_pass: bool,
}

impl DesignCheck {
    fn of(trials: &[Trial]) -> Self {
        let invalidate: Vec<&Trial> = trials
            .iter()
            .filter(|t| t.warm == Warm::Pread && t.evict == Evict::MsInvalidate)
            .collect();
        let freed = invalidate.iter().filter(|t| t.freed_at_once()).count();
        let (need, of) = FREED_TRIALS;
        let pread_gib_per_s = Stat::of(
            trials
                .iter()
                .filter(|t| t.warm == Warm::Pread)
                .map(Trial::warm_gib_per_s),
        );
        Self {
            invalidate_trials: invalidate.len(),
            invalidate_freed_at_once: freed,
            invalidate_pass: !invalidate.is_empty() && freed * of >= invalidate.len() * need,
            pread_gib_per_s,
            pread_pass: pread_gib_per_s.is_some_and(|s| s.median >= PREAD_MIN_GIB_PER_S),
        }
    }
}

/// A co-running process that holds anonymous memory. `exe` must be the elastic binary, which
/// runs [`hog`] as `elastic bench hog --mib N`.
pub struct HogSpec {
    pub exe: PathBuf,
    pub size: Bytes,
}

pub struct Config {
    pub size: Bytes,
    pub repeats: usize,
    pub warms: Vec<Warm>,
    pub evicts: Vec<Evict>,
    /// Where the files are written; each is removed after its trial.
    pub dir: PathBuf,
    pub hog: Option<HogSpec>,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub size: Bytes,
    pub page_size: Bytes,
    pub repeats: usize,
    pub hog: Option<Bytes>,
    /// Set when the run stopped before all trials because pressure reached critical.
    pub stopped_early: Option<String>,
    pub check: DesignCheck,
    pub warm_summaries: Vec<WarmSummary>,
    pub evict_summaries: Vec<EvictSummary>,
    pub rejected: Vec<Rejection>,
    pub trials: Vec<Trial>,
}

/// Runs `repeats` rounds; each round runs every warm path with every eviction once, in order,
/// so drift in the system's state spreads across them. `on_trial` sees each trial or
/// rejection as it happens.
///
/// Refuses to start at critical pressure or if the hog pushes pressure there, and stops early
/// if a trial would start at critical.
pub fn run(
    config: &Config,
    mut on_trial: impl FnMut(Result<&Trial, &Rejection>),
) -> io::Result<Report> {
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
    let hog = config.hog.as_ref().map(Hog::start).transpose()?;
    if hog.is_some() && SystemMemory::read()?.pressure == PressureLevel::Critical {
        return Err(io::Error::other(
            "the hog pushed memory pressure to critical; use a smaller hog",
        ));
    }

    let mut trials = Vec::new();
    let mut rejected = Vec::new();
    let mut stopped_early = None;
    'rounds: for repeat in 0..config.repeats {
        for &warm in &config.warms {
            for &evict in &config.evicts {
                if SystemMemory::read()?.pressure == PressureLevel::Critical {
                    stopped_early = Some(format!(
                        "pressure reached critical before {}/{} round {repeat}",
                        warm.name(),
                        evict.name()
                    ));
                    break 'rounds;
                }
                let seed = word(
                    u64::from(std::process::id()),
                    (trials.len() + rejected.len()) as u64,
                );
                let hog_pid = hog.as_ref().map(|h| h.child.id());
                let spec = TrialSpec {
                    warm,
                    evict,
                    repeat,
                    len,
                    page_size,
                    seed,
                };
                match spec.run(&config.dir, hog_pid)? {
                    Ok(t) => {
                        on_trial(Ok(&t));
                        trials.push(t);
                    }
                    Err(r) => {
                        on_trial(Err(&r));
                        rejected.push(r);
                    }
                }
            }
        }
    }
    drop(hog);

    let warm_summaries = config
        .warms
        .iter()
        .filter_map(|&w| warm_summary(w, trials.iter().filter(|t| t.warm == w).collect()))
        .collect();
    let evict_summaries = config
        .evicts
        .iter()
        .flat_map(|&e| config.warms.iter().map(move |&w| (e, w)))
        .filter_map(|(e, w)| {
            let of: Vec<&Trial> = trials
                .iter()
                .filter(|t| t.evict == e && t.warm == w)
                .collect();
            evict_summary(e, w, of)
        })
        .collect();
    Ok(Report {
        size: config.size,
        page_size,
        repeats: config.repeats,
        hog: config.hog.as_ref().map(|h| h.size),
        stopped_early,
        check: DesignCheck::of(&trials),
        warm_summaries,
        evict_summaries,
        rejected,
        trials,
    })
}

fn warm_summary(warm: Warm, trials: Vec<&Trial>) -> Option<WarmSummary> {
    let stat = |f: &dyn Fn(&Trial) -> f64| Stat::of(trials.iter().map(|t| f(t)));
    Some(WarmSummary {
        warm,
        trials: trials.len(),
        warm_call_ms: stat(&|t| t.warm_ns as f64 / 1e6)?,
        touch_ms: stat(&|t| t.touch_ns as f64 / 1e6)?,
        gib_per_s: stat(&Trial::warm_gib_per_s)?,
        resident_before_touch: stat(&|t| t.fraction(t.resident_before_touch))?,
        touch_major_faults_per_page: stat(&|t| t.fraction(t.touch_faults.major))?,
        resident_after_touch: stat(&|t| t.fraction(t.resident_after_touch))?,
        mincore_us: stat(&|t| t.mincore_ns as f64 / 1e3)?,
    })
}

fn evict_summary(evict: Evict, warm: Warm, trials: Vec<&Trial>) -> Option<EvictSummary> {
    let stat = |f: &dyn Fn(&Trial) -> f64| Stat::of(trials.iter().map(|t| f(t)));
    let resident = |at: usize| stat(&|t| t.fraction(t.after[at].resident));
    let freed = |at: usize| stat(&|t| t.freed_mib(at));
    Some(EvictSummary {
        evict,
        warm,
        trials: trials.len(),
        call_ms: stat(&|t| t.evict_ns as f64 / 1e6)?,
        resident: [resident(0)?, resident(1)?, resident(2)?],
        freed_mib: [freed(0)?, freed(1)?, freed(2)?],
        freed_at_once: trials.iter().filter(|t| t.freed_at_once()).count(),
    })
}

struct TrialSpec {
    warm: Warm,
    evict: Evict,
    repeat: usize,
    len: usize,
    page_size: Bytes,
    seed: u64,
}

impl TrialSpec {
    fn run(&self, dir: &Path, hog: Option<u32>) -> io::Result<Result<Trial, Rejection>> {
        let path = dir.join(format!(
            "elastic-bench-warm-{}-{:016x}.bin",
            std::process::id(),
            self.seed
        ));
        let weights = TempFile::create(path, |file| write_weights(file, self.len, self.seed))?;
        let file = File::open(weights.path())?;
        let outcome = self.on(&file, hog);
        weights.remove()?;
        outcome
    }

    fn on(&self, file: &File, hog: Option<u32>) -> io::Result<Result<Trial, Rejection>> {
        let (len, ps) = (self.len, self.page_size.0 as usize);
        let pages = (len / ps) as u64;
        let cold = resident(file, len)?;
        if cold > 0 {
            return Ok(Err(Rejection {
                warm: self.warm,
                evict: self.evict,
                repeat: self.repeat,
                resident: cold,
                pages,
            }));
        }
        let hog_footprint = hog
            .map(|pid| process_footprint(pid.cast_signed()))
            .transpose()?;
        // SAFETY: the file is the bench's own temp file, which nothing writes after it is built.
        let map = unsafe { FileMap::map(file, len) }?;
        let mut buf = vec![0u8; CHUNK];
        let window = std::time::Instant::now();
        let (warm_ns, warmed) = timed(|| match self.warm {
            Warm::Fault => Ok(()),
            Warm::Pread => pread_all(file, len, &mut buf),
            Warm::Rdadvise => advise_all(file, len),
        });
        warmed?;
        let resident_before_touch = map.resident_pages()? as u64;
        let (touch_ns, touch_faults, correct) =
            pass(|| check_pages(&map, self.page_size, self.seed));
        let warm_to_touch_ns = u64::try_from(window.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if correct != pages {
            return Err(io::Error::other(format!(
                "file read back {correct} of {pages} pages correctly"
            )));
        }
        let (mincore_ns, resident_after_touch) = timed(|| map.resident_pages());
        let resident_after_touch = resident_after_touch? as u64;
        let before_evict = SystemMemory::read()?;
        let (kept, evict_ns, now, settled) = release::release(
            || match self.evict {
                Evict::None => Ok(Some(map)),
                Evict::Dontneed => map.advise(MADV_DONTNEED).map(|()| Some(map)),
                Evict::Munmap => map.unmap().map(|()| None),
                Evict::MsInvalidate => map.invalidate(0..map.len()).map(|()| Some(map)),
            },
            || {
                Ok(Point {
                    system: SystemMemory::read()?,
                    resident: resident(file, len)?,
                })
            },
        )?;
        if let Some(map) = kept {
            map.unmap()?;
        }
        let [at_100, at_500] = settled;
        Ok(Ok(Trial {
            warm: self.warm,
            evict: self.evict,
            repeat: self.repeat,
            size: Bytes(len as u64),
            pages,
            hog_footprint,
            warm_ns,
            resident_before_touch,
            touch_ns,
            warm_to_touch_ns,
            touch_faults,
            resident_after_touch,
            mincore_ns,
            before_evict,
            evict_ns,
            after: [now, at_100, at_500],
        }))
    }
}

/// Pages of the file's first `len` bytes that `mincore` reports resident, through a fresh
/// mapping so it works after the trial's own mapping is gone.
fn resident(file: &File, len: usize) -> io::Result<u64> {
    // SAFETY: the only callers pass the bench's own temp file, which nothing writes after it is
    // built.
    let map = unsafe { FileMap::map(file, len) }?;
    let pages = map.resident_pages()? as u64;
    map.unmap()?;
    Ok(pages)
}

fn pread_all(file: &File, len: usize, buf: &mut [u8]) -> io::Result<()> {
    for start in (0..len).step_by(CHUNK) {
        let n = CHUNK.min(len - start);
        file.read_exact_at(&mut buf[..n], start as u64)?;
    }
    Ok(())
}

fn advise_all(file: &File, len: usize) -> io::Result<()> {
    for start in (0..len).step_by(CHUNK) {
        sys::read_advise(file, start as u64, CHUNK.min(len - start))?;
    }
    Ok(())
}

/// A running hog process, killed on drop.
struct Hog {
    child: Child,
}

impl Hog {
    /// Starts the hog and waits until it has written all its memory.
    fn start(spec: &HogSpec) -> io::Result<Self> {
        let child = Command::new(&spec.exe)
            .args(["bench", "hog", "--mib", &(spec.size.0 >> 20).to_string()])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut hog = Self { child };
        let mut line = String::new();
        let stdout = hog.child.stdout.take().expect("stdout is piped");
        BufReader::new(stdout).read_line(&mut line)?;
        if line.trim() != "ready" {
            return Err(io::Error::other(format!(
                "hog exited before it was ready: {line:?}"
            )));
        }
        Ok(hog)
    }
}

impl Drop for Hog {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The hog process's body. Fills `size` bytes of anonymous memory with incompressible data,
/// prints `ready`, then rewrites one word per page in a loop until stdin closes, so its pages
/// stay recently used and dirty.
pub fn hog(size: Bytes) -> io::Result<()> {
    let page_words = SystemMemory::read()?.page_size.0 as usize / size_of::<u64>();
    let mut region = Anon::map(usize::try_from(size.0).map_err(io::Error::other)?)?;
    let seed = u64::from(std::process::id());
    for (i, w) in region.words_mut().iter_mut().enumerate() {
        *w = word(seed, i as u64);
    }
    let mut stdout = io::stdout();
    writeln!(stdout, "ready")?;
    stdout.flush()?;

    let stop = Arc::new(AtomicBool::new(false));
    let stopper = Arc::clone(&stop);
    thread::spawn(move || {
        let _ = io::copy(&mut io::stdin(), &mut io::sink());
        stopper.store(true, Ordering::Relaxed);
    });
    let words = region.len() / size_of::<u64>();
    for round in 1.. {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        for i in (0..words).step_by(page_words) {
            region.write_word(i, word(seed ^ round, i as u64));
        }
    }
    region.unmap()
}

fn pressure_name(p: PressureLevel) -> &'static str {
    match p {
        PressureLevel::Normal => "normal",
        PressureLevel::Warn => "warn",
        PressureLevel::Critical => "critical",
    }
}

fn verdict(pass: bool) -> &'static str {
    if pass { "PASS" } else { "FAIL" }
}

impl Report {
    /// The design check, then two Markdown tables (warm paths, then evictions).
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let pressures: Vec<&str> = self
            .trials
            .iter()
            .flat_map(|t| [t.before_evict.pressure, t.after[2].system.pressure])
            .map(pressure_name)
            .collect();
        let swap = Stat::of(
            self.trials
                .iter()
                .flat_map(|t| [t.before_evict.swap.used, t.after[2].system.swap.used])
                .map(|b| b.0 as f64 / MIB),
        );
        let free = Stat::of(
            self.trials
                .iter()
                .map(|t| (t.before_evict.free.0 * self.page_size.0) as f64 / MIB),
        );
        out.push_str(&format!(
            "File {} MiB, page {} KiB, {} repeats, {} trials, {} rejected as not cold. \
             Pressure seen: {}. Swap used: {} MiB. Free before eviction: {} MiB.\n",
            self.size.0 >> 20,
            self.page_size.0 >> 10,
            self.repeats,
            self.trials.len(),
            self.rejected.len(),
            dedup(pressures).join(", "),
            opt_cell(swap, 0),
            opt_cell(free, 0),
        ));
        match self.hog {
            Some(size) => {
                let footprint = Stat::of(
                    self.trials
                        .iter()
                        .filter_map(|t| t.hog_footprint)
                        .map(|b| b.0 as f64 / MIB),
                );
                out.push_str(&format!(
                    "Hog: {} MiB, footprint {} MiB at trial starts.\n",
                    size.0 >> 20,
                    opt_cell(footprint, 0)
                ));
            }
            None => out.push_str("Hog: none.\n"),
        }
        if let Some(why) = &self.stopped_early {
            out.push_str(&format!("Stopped early: {why}.\n"));
        }
        let c = &self.check;
        out.push_str(&format!(
            "\nDesign check:\n\n\
             - {}: `pread`-warmed `MS_INVALIDATE` freed at least {:.0}% of the file at 0 ms in {} of {} trials (need {} of {}).\n\
             - {}: `pread`, then touch, warmed at {} GiB/s median (min–max) (need at least {PREAD_MIN_GIB_PER_S}).\n",
            verdict(c.invalidate_pass),
            FREED_SHARE * 100.0,
            c.invalidate_freed_at_once,
            c.invalidate_trials,
            FREED_TRIALS.0,
            FREED_TRIALS.1,
            verdict(c.pread_pass),
            opt_cell(c.pread_gib_per_s, 2),
        ));
        out.push_str(
            "\nWarm paths. Cells are median (min–max). GiB/s covers the warm calls and the touch.\n\n\
             | warm | trials | warm calls ms | touch ms | GiB/s | resident before touch | major faults/page in touch | resident after touch | mincore of the file µs |\n\
             |---|---|---|---|---|---|---|---|---|\n",
        );
        for s in &self.warm_summaries {
            out.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                s.warm.name(),
                s.trials,
                s.warm_call_ms.cell(0),
                s.touch_ms.cell(0),
                s.gib_per_s.cell(2),
                s.resident_before_touch.cell(2),
                s.touch_major_faults_per_page.cell(2),
                s.resident_after_touch.cell(2),
                s.mincore_us.cell(0),
            ));
        }
        let ms: Vec<String> = SETTLE.iter().map(|d| d.as_millis().to_string()).collect();
        out.push_str(&format!(
            "\nEvictions of the warm mapping. Δ free is from just before the call, in MiB. \
             Freed at once: Δ free at 0 ms of at least {:.0}% of the file.\n\n\
             | evict | warm | call ms | resident at 0 ms | at {a} ms | at {b} ms | Δ free at 0 ms | at {a} ms | at {b} ms | freed at once |\n\
             |---|---|---|---|---|---|---|---|---|---|\n",
            FREED_SHARE * 100.0,
            a = ms[0],
            b = ms[1],
        ));
        for s in &self.evict_summaries {
            out.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {}/{} |\n",
                s.evict.name(),
                s.warm.name(),
                s.call_ms.cell(1),
                s.resident[0].cell(2),
                s.resident[1].cell(2),
                s.resident[2].cell(2),
                s.freed_mib[0].cell(0),
                s.freed_mib[1].cell(0),
                s.freed_mib[2].cell(0),
                s.freed_at_once,
                s.trials,
            ));
        }
        for r in &self.rejected {
            out.push_str(&format!(
                "\nRejected: {}/{} round {}, {} of {} pages resident before warming.",
                r.warm.name(),
                r.evict.name(),
                r.repeat,
                r.resident,
                r.pages
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trial(warm: Warm, evict: Evict, freed_pages: u64, touch_ns: u64) -> Trial {
        let mut before = SystemMemory::read().unwrap();
        before.page_size = Bytes(16 << 10);
        before.free.0 = 1000;
        let mut after = before;
        after.free.0 += freed_pages;
        let point = Point {
            system: after,
            resident: 0,
        };
        Trial {
            warm,
            evict,
            repeat: 0,
            size: Bytes(1 << 30),
            pages: 65536,
            hog_footprint: None,
            warm_ns: 0,
            resident_before_touch: 0,
            touch_ns,
            warm_to_touch_ns: touch_ns,
            touch_faults: Faults::default(),
            resident_after_touch: 65536,
            mincore_ns: 0,
            before_evict: before,
            evict_ns: 0,
            after: [point; 3],
        }
    }

    #[test]
    fn freed_at_once_needs_ninety_percent_of_the_file_at_zero_ms() {
        let t = trial(Warm::Pread, Evict::MsInvalidate, 58_982, 1);
        assert_eq!(t.freed_mib(0), 58_982.0 / 64.0);
        assert!(!t.freed_at_once());
        assert!(trial(Warm::Pread, Evict::MsInvalidate, 58_983, 1).freed_at_once());
    }

    #[test]
    fn design_check_needs_four_of_five_invalidations_and_the_pread_rate() {
        let second = 1_000_000_000;
        let freed = trial(Warm::Pread, Evict::MsInvalidate, 65536, second);
        let kept = trial(Warm::Pread, Evict::MsInvalidate, 0, second);
        let fault = trial(Warm::Fault, Evict::MsInvalidate, 0, 10 * second);
        let mut trials = vec![
            freed.clone(),
            freed.clone(),
            freed.clone(),
            freed,
            kept.clone(),
        ];
        trials.push(fault);
        let check = DesignCheck::of(&trials);
        assert_eq!(
            (check.invalidate_trials, check.invalidate_freed_at_once),
            (5, 4)
        );
        assert!(check.invalidate_pass);
        assert_eq!(check.pread_gib_per_s.unwrap().median, 1.0);
        assert!(!check.pread_pass, "1 GiB/s is under the bar");

        trials[0] = kept;
        assert!(!DesignCheck::of(&trials).invalidate_pass);
        assert!(!DesignCheck::of(&[]).invalidate_pass);
    }
}
