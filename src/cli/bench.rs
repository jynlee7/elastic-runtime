use std::{
    error::Error,
    fs::{self, File, OpenOptions},
    io,
    path::PathBuf,
    time::Duration,
};

use elastic::{
    bench::{
        menu, pair, prefetch,
        preflight, resize,
        release::{self, Config, Mechanism},
        serve::{self, hot},
        synth,
        warm::{self, Evict, HogSpec, Warm},
    },
    loader::policy::ReuseInterval,
    stats::{Bytes, PressureLevel, SystemMemory},
};
use serde::Serialize;

/// Measure how the runtime's resources behave on this machine.
#[derive(clap::Args)]
pub struct Args {
    #[command(subcommand)]
    bench: Bench,
}

#[derive(clap::Subcommand)]
enum Bench {
    /// How fast each way of giving memory back frees it, and what getting it back costs.
    Release(ReleaseArgs),
    /// How fast a cold file's pages can be warmed, and which call takes them back out of RAM.
    Warm(WarmArgs),
    /// The Stage 2 predicate: serve every tensor of a model file through a budget, several
    /// times, and check the bytes and the file's pages in RAM.
    Serve(ServeArgs),
    /// The Stage 4 check: does the reuse-interval predictor beat LRU on the held-out traces?
    /// Prints one row per trace and budget, and fails when the bar fails.
    Prefetch(PrefetchArgs),
    /// Write a synthetic 8B-shaped GGUF of a chosen size to disk without holding it in memory.
    Synth(SynthArgs),
    /// Stage 3 unit 2: whether shrinking the loader lets a second process allocate without swap
    /// growing, against control runs that do not shrink.
    Pair(PairArgs),
    /// The stage 3 predicate end to end: `elastic run` shrinks for Chess before its first window
    /// so a second process can allocate without swap growing, and grows back after the quit.
    /// Alternates main runs with `--paused` controls.
    Resize(ResizeArgs),
    /// The stage 5 predicate end to end: the menu-bar app shows each launch, pause, resume and
    /// quit within 1 s. Needs the app built by `menubar/make-app.sh` and a real Chess. With
    /// `--client-delay` it is a control that must fail.
    Menu(MenuArgs),
    /// Helper for `bench warm --hog`: holds and keeps writing anonymous memory until stdin
    /// closes.
    #[command(hide = true)]
    Hog {
        #[arg(long, value_name = "MiB", value_parser = super::mib)]
        mib: Bytes,
    },
    /// Helper for `bench pair`: fills anonymous memory with incompressible data, holds it, exits.
    #[command(hide = true)]
    Alloc {
        #[arg(long, value_name = "MiB", value_parser = super::mib)]
        mib: Bytes,
        #[arg(long, value_name = "ms")]
        hold_ms: u64,
    },
}

#[derive(clap::Args)]
struct ReleaseArgs {
    /// Region size per trial.
    #[arg(long, value_name = "MiB", default_value = "512", value_parser = super::mib)]
    size: Bytes,
    /// Trials per mechanism.
    #[arg(long, default_value_t = 5)]
    repeats: usize,
    /// Mechanisms to run (default: all).
    #[arg(long, value_enum, value_delimiter = ',')]
    mechanism: Vec<Mechanism>,
    /// Also write the full report, every trial included, as JSON to this file.
    #[arg(long, value_name = "PATH")]
    json: Option<PathBuf>,
}

#[derive(clap::Args)]
struct WarmArgs {
    /// File size per trial.
    #[arg(long, value_name = "MiB", default_value = "1024", value_parser = super::mib)]
    size: Bytes,
    /// Rounds; each runs every warm path with every eviction once.
    #[arg(long, default_value_t = 5)]
    repeats: usize,
    /// Warm paths to run (default: all).
    #[arg(long, value_enum, value_delimiter = ',')]
    warm: Vec<Warm>,
    /// Evictions to run (default: all).
    #[arg(long, value_enum, value_delimiter = ',')]
    evict: Vec<Evict>,
    /// Run a second process that holds and keeps writing this much anonymous memory.
    #[arg(long, value_name = "MiB", value_parser = super::mib)]
    hog: Option<Bytes>,
    /// Also write the full report, every trial included, as JSON to this file.
    #[arg(long, value_name = "PATH")]
    json: Option<PathBuf>,
}

#[derive(clap::Args)]
struct ServeArgs {
    /// The GGUF model file.
    #[arg(long, value_name = "GGUF")]
    model: PathBuf,
    /// How many bytes of the file may be in RAM at once.
    #[arg(long, value_name = "MiB", value_parser = super::mib)]
    budget: Bytes,
    /// Passes over every tensor, in file order.
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u64).range(1..))]
    passes: u64,
    /// `none` and `dontneed` are controls: the loader never evicts, or evicts with
    /// `MADV_DONTNEED`, and the run must overflow the budget.
    #[arg(long, value_enum, default_value_t = serve::Evict::Invalidate)]
    evict: serve::Evict,
    /// `fault` is a control: no `pread`, so guard reads fault the pages in and must be slow.
    #[arg(long, value_enum, default_value_t = serve::Warm::Pread)]
    warm: serve::Warm,
    /// With `--resize-every`: `read-first` is a control that reads a cold tensor before evicting
    /// its victims, so RAM exceeds the budget while the read runs, and the frozen bound must fail.
    #[arg(long, value_enum, default_value_t = serve::Order::EvictFirst)]
    order: serve::Order,
    /// Sample `mincore` and the other readings every this many gets.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..))]
    stride: u64,
    /// `sweep` gets every tensor in file order, so a budget below the file misses on every
    /// get. `hot` loops over the tensors that fit the budget, so passes after the first hit.
    #[arg(long, value_enum, default_value_t = Pattern::Sweep)]
    pattern: Pattern,
    /// With `--pattern hot`: invalidate one page in this many before each pass after the
    /// second, so hits must read stolen pages back. 0 steals nothing.
    #[arg(long, value_name = "PAGES", default_value_t = 4)]
    steal_every: u64,
    /// With `--pattern hot`: run two clients for `--seconds` while the budget moves between
    /// `--budget` and `--floor` every this many milliseconds.
    #[arg(long, value_name = "MS", value_parser = clap::value_parser!(u64).range(1..))]
    resize_every: Option<u64>,
    /// The low budget of `--resize-every`.
    #[arg(long, value_name = "MiB", default_value = "128", value_parser = super::mib)]
    floor: Bytes,
    /// How long `--resize-every` runs.
    #[arg(long, default_value_t = 60)]
    seconds: u64,
    /// Also write the full report, every sample included, as JSON to this file.
    #[arg(long, value_name = "PATH")]
    json: Option<PathBuf>,
}

#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum Pattern {
    Sweep,
    Hot,
}

#[derive(clap::Args)]
struct PrefetchArgs {
    /// Instead of the check, print this GGUF file's tensor table (name, offset, length) as TSV.
    #[arg(long, value_name = "GGUF", conflicts_with = "json")]
    dump_index: Option<PathBuf>,
    /// Also write every row as JSON to this file.
    #[arg(long, value_name = "PATH")]
    json: Option<PathBuf>,
}

#[derive(clap::Args)]
struct SynthArgs {
    /// Where to write the file. It must not exist.
    #[arg(long, value_name = "PATH")]
    out: PathBuf,
    /// Approximate file size.
    #[arg(long, value_name = "MiB", default_value = "6144", value_parser = super::mib)]
    size: Bytes,
}

#[derive(clap::Args)]
struct PairArgs {
    /// The GGUF model file, larger than the budget. `elastic bench synth` writes one.
    #[arg(long, value_name = "GGUF")]
    model: PathBuf,
    /// The runtime's budget before the shrink.
    #[arg(long, value_name = "MiB", default_value = "5120", value_parser = super::mib)]
    budget: Bytes,
    /// The budget after the shrink (default: the larger of the largest tensor and 256 MiB).
    #[arg(long, value_name = "MiB", value_parser = super::mib)]
    floor: Option<Bytes>,
    /// How much the second process allocates.
    #[arg(long, value_name = "MiB", default_value = "4096", value_parser = super::mib)]
    alloc: Bytes,
    /// Control and shrink pairs, alternated.
    #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u64).range(1..))]
    pairs: u64,
    /// Run even when the memory preflight refuses. A session the machine cannot hold ends void.
    #[arg(long)]
    skip_memory_check: bool,
    /// Also write the full report, every sample included, as JSON to this file.
    #[arg(long, value_name = "PATH")]
    json: Option<PathBuf>,
}

#[derive(clap::Args)]
struct ResizeArgs {
    /// A GGUF model file larger than the budget. Default: write a synthetic one to $TMPDIR and
    /// delete it at the end.
    #[arg(long, value_name = "GGUF")]
    model: Option<PathBuf>,
    /// The synthetic model's size, when no --model is given.
    #[arg(long, value_name = "MiB", default_value = "6144", value_parser = super::mib)]
    size: Bytes,
    /// The runtime's budget with no game running.
    #[arg(long, value_name = "MiB", default_value = "5120", value_parser = super::mib)]
    budget: Bytes,
    /// The budget while a game runs (default: `elastic run`'s).
    #[arg(long, value_name = "MiB", value_parser = super::mib)]
    floor: Option<Bytes>,
    /// How much the second process allocates at Chess's first window.
    #[arg(long, value_name = "MiB", default_value = "4096", value_parser = super::mib)]
    alloc: Bytes,
    /// Control and main pairs, alternated.
    #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u64).range(1..))]
    pairs: u64,
    /// Run even when the memory preflight refuses. A session the machine cannot hold ends void.
    #[arg(long)]
    skip_memory_check: bool,
    /// Also write the full report, every sample included, as JSON to this file.
    #[arg(long, value_name = "PATH")]
    json: Option<PathBuf>,
}

pub fn run(args: Args) -> Result<(), Box<dyn Error>> {
    match args.bench {
        Bench::Release(args) => run_release(args),
        Bench::Warm(args) => run_warm(args),
        Bench::Serve(args) => run_serve(args),
        Bench::Prefetch(args) => run_prefetch(args),
        Bench::Synth(args) => run_synth(args),
        Bench::Pair(args) => run_pair(args),
        Bench::Resize(args) => run_resize(args),
        Bench::Menu(args) => run_menu(args),
        Bench::Hog { mib } => Ok(warm::hog(mib)?),
        Bench::Alloc { mib, hold_ms } => Ok(pair::alloc(
            mib,
            std::time::Duration::from_millis(hold_ms),
        )?),
    }
}

fn run_release(args: ReleaseArgs) -> Result<(), Box<dyn Error>> {
    let json = JsonOut::open(args.json)?;
    warn_if_pressured()?;
    let config = Config {
        size: args.size,
        repeats: args.repeats,
        mechanisms: or_all(args.mechanism, &Mechanism::ALL),
        dir: std::env::temp_dir(),
    };
    let report = release::run(&config, |t| {
        eprintln!(
            "{} #{}: release {:.1} µs, refault {:.1} ms, pressure {:?}→{:?}, swap {}→{} MiB",
            t.mechanism.name(),
            t.repeat,
            t.release_ns as f64 / 1e3,
            t.refault_ns as f64 / 1e6,
            t.baseline.system.pressure,
            t.refaulted.system.pressure,
            t.baseline.system.swap.used.0 >> 20,
            t.refaulted.system.swap.used.0 >> 20,
        );
    })?;
    let shown = super::println(report.to_markdown());
    json.save(&report)?;
    shown
}

/// Refuses a session the machine cannot hold, before any file or process exists.
fn preflight_memory(budget: Bytes, alloc: Bytes, skip: bool) -> Result<(), Box<dyn Error>> {
    Ok(preflight::check(&preflight::Session { budget, alloc }, skip)?)
}

fn warn_if_pressured() -> Result<(), Box<dyn Error>> {
    if SystemMemory::read()?.pressure == PressureLevel::Warn {
        eprintln!("warning: memory pressure is already at warn; numbers include its effects");
    }
    Ok(())
}

fn or_all<T: Clone>(chosen: Vec<T>, all: &[T]) -> Vec<T> {
    if chosen.is_empty() {
        all.to_vec()
    } else {
        chosen
    }
}

fn run_warm(args: WarmArgs) -> Result<(), Box<dyn Error>> {
    let json = JsonOut::open(args.json)?;
    warn_if_pressured()?;
    let config = warm::Config {
        size: args.size,
        repeats: args.repeats,
        warms: or_all(args.warm, &Warm::ALL),
        evicts: or_all(args.evict, &Evict::ALL),
        dir: std::env::temp_dir(),
        hog: args
            .hog
            .map(|size| -> io::Result<_> {
                Ok(HogSpec {
                    exe: std::env::current_exe()?,
                    size,
                })
            })
            .transpose()?,
    };
    let report = warm::run(&config, |outcome| match outcome {
        Ok(t) => eprintln!(
            "{}/{} #{}: {:.2} GiB/s, resident before touch {:.2}, evict {:.1} ms, Δ free {:+.0}/{:+.0}/{:+.0} MiB, resident {:.2}/{:.2}/{:.2}, pressure {:?}, swap {} MiB",
            t.warm.name(),
            t.evict.name(),
            t.repeat,
            t.warm_gib_per_s(),
            t.resident_before_touch as f64 / t.pages as f64,
            t.evict_ns as f64 / 1e6,
            t.freed_mib(0),
            t.freed_mib(1),
            t.freed_mib(2),
            t.after[0].resident as f64 / t.pages as f64,
            t.after[1].resident as f64 / t.pages as f64,
            t.after[2].resident as f64 / t.pages as f64,
            t.after[2].system.pressure,
            t.after[2].system.swap.used.0 >> 20,
        ),
        Err(r) => eprintln!(
            "{}/{} #{}: rejected, {} of {} pages resident before warming",
            r.warm.name(),
            r.evict.name(),
            r.repeat,
            r.resident,
            r.pages
        ),
    })?;
    let shown = super::println(report.to_markdown());
    json.save(&report)?;
    shown
}

fn run_serve(mut args: ServeArgs) -> Result<(), Box<dyn Error>> {
    let json = JsonOut::open(args.json.take())?;
    warn_if_pressured()?;
    if args.order == serve::Order::ReadFirst && args.resize_every.is_none() {
        return Err("--order read-first needs --resize-every".into());
    }
    if args.pattern == Pattern::Hot {
        return run_serve_hot(args, json);
    }
    if args.resize_every.is_some() {
        return Err("--resize-every needs --pattern hot".into());
    }
    let config = serve::Config {
        model: args.model,
        budget: args.budget,
        passes: args.passes as usize,
        evict: args.evict,
        warm: args.warm,
        stride: args.stride as usize,
    };
    let on_pass = |n: usize, p: &serve::Pass| {
        eprintln!(
            "pass {}: {} misses, {:.2} GiB/s, {} major faults, {} mismatches",
            n + 1,
            p.misses,
            p.gib_per_s(),
            p.major_faults,
            p.mismatches.len()
        );
    };
    // SAFETY: model files are immutable inputs; the README tells users to replace one by rename,
    // never in place, while it is loaded.
    let report = unsafe { serve::run(&config, on_pass) }?;
    let shown = super::println(report.to_markdown());
    json.save(&report)?;
    bar(shown, report.holds, "the run did not show what its mode requires; see the table")
}

/// End a bench that has shown its report and judged its bar. A failed bar outranks a reader that
/// went away before the report was written, so the exit code still reports the failure.
fn bar(
    shown: Result<(), Box<dyn Error>>,
    pass: bool,
    failure: impl Into<Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    if pass { shown } else { Err(failure.into()) }
}

/// The `--json` path, checked before a bench runs so a bad path fails at once and names itself.
/// The check opens it to append, which creates a missing file and changes no existing one.
/// Nothing is written through that handle: [`JsonOut::save`] writes the report with the same
/// `fs::write` the benches always used. The handle stays open until then, so a FIFO's reader
/// does not see EOF before the report.
struct JsonOut(Option<(PathBuf, File)>);

impl JsonOut {
    fn open(path: Option<PathBuf>) -> Result<Self, String> {
        let Some(path) = path else {
            return Ok(Self(None));
        };
        let file = OpenOptions::new()
            .append(true)
            .create(true)
            .open(&path)
            .map_err(|e| format!("open {}: {e}", path.display()))?;
        Ok(Self(Some((path, file))))
    }

    /// Write `report` as JSON to the path, serialized only when there is one.
    /// Call it after the table is printed, so a late write error cannot hide the results.
    /// A pipe whose reader left, as in `--json /dev/stdout | head -1`, wanted no more output, the
    /// same as stdout's reader in [`super::print`].
    fn save(self, report: &impl Serialize) -> Result<(), String> {
        let Some((path, _held)) = self.0 else {
            return Ok(());
        };
        let json = serde_json::to_string_pretty(report).map_err(|e| e.to_string())?;
        match fs::write(&path, json) {
            Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(()),
            other => other.map_err(|e| format!("write {}: {e}", path.display())),
        }
    }
}

fn run_serve_hot(args: ServeArgs, json: JsonOut) -> Result<(), Box<dyn Error>> {
    let config = hot::Config {
        model: args.model,
        budget: args.budget,
        evict: args.evict,
        warm: args.warm,
        order: args.order,
    };
    let (shown, holds) = match args.resize_every {
        None => {
            let on_pass = |n: usize, p: &hot::HotPass| {
                eprintln!(
                    "pass {}: {} hits, {} misses, stole {} KiB, read back {} KiB, {} major faults, {} mismatches",
                    n + 1,
                    p.hits,
                    p.misses,
                    p.stolen.0 >> 10,
                    p.reread.0 >> 10,
                    p.major_faults,
                    p.mismatches
                );
            };
            let passes = args.passes as usize;
            // SAFETY: as in `run_serve`.
            let report = unsafe { hot::run_hot(&config, passes, args.steal_every, on_pass) }?;
            let shown = super::println(report.to_markdown());
            json.save(&report)?;
            (shown, report.holds)
        }
        Some(ms) => {
            let cycle = hot::Cycle {
                every: Duration::from_millis(ms),
                floor: args.floor,
                length: Duration::from_secs(args.seconds),
            };
            let on_step = |s: &hot::Step| {
                eprintln!(
                    "{:.0} ms: to {} MiB in {:.0} ms, still pinned {} MiB, mincore {} concurrent, {} frozen, {} in flight, {} quiescent",
                    s.at_ms,
                    s.to.0 >> 20,
                    s.took_ms,
                    s.still_pinned.0 >> 20,
                    s.concurrent.0 >> 20,
                    s.frozen.resident.0 >> 20,
                    s.in_flight.map_or_else(|| "–".to_owned(), |f| (f.resident.0 >> 20).to_string()),
                    s.quiescent.0 >> 20,
                );
            };
            // SAFETY: as in `run_serve`.
            let report = unsafe { hot::run_resize(&config, cycle, on_step) }?;
            let shown = super::println(report.to_markdown());
            json.save(&report)?;
            (shown, report.holds)
        }
    };
    bar(shown, holds, "the run did not show what its mode requires; see the table")
}
fn run_prefetch(args: PrefetchArgs) -> Result<(), Box<dyn Error>> {
    if let Some(path) = args.dump_index {
        super::print(prefetch::dump_index(&path)?)?;
        return Ok(());
    }
    let json = JsonOut::open(args.json)?;
    let rows = prefetch::run(prefetch::HELD_OUT, || Box::new(ReuseInterval::new()));
    let shown = super::print(prefetch::to_markdown(&rows));
    json.save(&rows)?;
    let failed = prefetch::check(&rows).len();
    bar(shown, failed == 0, format!("{failed} rows fail the bar; see the fails column"))
}

fn run_synth(args: SynthArgs) -> Result<(), Box<dyn Error>> {
    let report = synth::run(&args.out, args.size)?;
    super::println(serde_json::to_string_pretty(&report)?)?;
    Ok(())
}

fn run_pair(args: PairArgs) -> Result<(), Box<dyn Error>> {
    let json = JsonOut::open(args.json)?;
    preflight_memory(args.budget, args.alloc, args.skip_memory_check)?;
    warn_if_pressured()?;
    let config = pair::Config {
        model: args.model,
        budget: args.budget,
        floor: args.floor,
        alloc: args.alloc,
        pairs: args.pairs as usize,
        exe: std::env::current_exe()?,
    };
    let mib = |b: Bytes| b.0 >> 20;
    let on_run = |r: &pair::Run| match (&r.measured, &r.void) {
        (Some(m), void) => eprintln!(
            "{:?}: swap growth {} MiB, idle drift {} MiB, free at alloc {} MiB, shrink {}, fill {:.0} ms, \
             holder read {} MiB, errors {}{}",
            r.arm,
            mib(m.swap_growth),
            mib(m.idle_drift),
            mib(m.free_at_alloc),
            m.shrink
                .map_or("none".into(), |s| format!("{:.0} ms", s.took_ms)),
            m.alloc_fill_ms,
            mib(m.holder_disk_read),
            r.hold.hash_mismatches + r.hold.get_errors,
            void.as_deref().map_or(String::new(), |v| format!(", void: {v}")),
        ),
        (None, void) => eprintln!("{:?}: void: {}", r.arm, void.as_deref().unwrap_or("")),
    };
    // SAFETY: as in `run_serve`.
    let report = unsafe { pair::run(&config, on_run) }?;
    let shown = super::println(report.to_markdown());
    json.save(&report)?;
    let verdict = report.verdict;
    bar(shown, verdict == pair::Verdict::Pass, format!("verdict {verdict:?}; see the table"))
}

fn run_resize(args: ResizeArgs) -> Result<(), Box<dyn Error>> {
    let json = JsonOut::open(args.json)?;
    preflight_memory(args.budget, args.alloc, args.skip_memory_check)?;
    warn_if_pressured()?;
    let config = resize::Config {
        model: args.model,
        synth_size: args.size,
        budget: args.budget,
        floor: args.floor,
        alloc: args.alloc,
        pairs: args.pairs as usize,
        exe: std::env::current_exe()?,
        dir: std::env::temp_dir(),
    };
    let mib = |b: Bytes| b.0 >> 20;
    let ms = |s: Option<f64>| s.map_or("–".into(), |s| format!("{:.0} ms", s * 1e3));
    let on_run = |r: &resize::Run| {
        let void = r.void.as_deref().map_or(String::new(), |v| format!(", void: {v}"));
        let hold = r.hold.as_ref().map_or("no final hold line".into(), |h| {
            let first = h.first_error.as_ref().map_or(String::new(), |e| {
                format!(" (first: {} {:?}: {})", e.tensor, e.step, e.error)
            });
            format!(
                "hold {} hits / {} misses / {} MiB reread / {} errors{first}",
                h.hits,
                h.misses,
                mib(h.reread),
                h.hash_mismatches + h.get_errors
            )
        });
        match &r.measured {
            Some(m) => eprintln!(
                "{:?}: swap growth {} MiB, idle drift {} MiB, watcher {}, shrunk before window by {}, \
                 grow-back {}, {hold}, missing [{}]{void}",
                r.arm,
                mib(m.swap_growth),
                mib(m.idle_drift),
                ms(m.watcher_latency()),
                ms(m.shrink_margin()),
                ms(m.grow_back()),
                r.missing.join(", "),
            ),
            None => eprintln!("{:?}: {hold}{void}", r.arm),
        }
    };
    // SAFETY: as in `run_serve`. A synthetic model is the bench's own file, which nothing else
    // writes.
    let report = unsafe { resize::run(&config, on_run) }?;
    let shown = super::println(report.to_markdown());
    json.save(&report)?;
    let verdict = report.verdict;
    bar(shown, verdict == pair::Verdict::Pass, format!("verdict {verdict:?}; see the table"))
}

#[derive(clap::Args)]
struct MenuArgs {
    /// The app bundle, from `menubar/make-app.sh`.
    #[arg(long, value_name = "PATH", default_value = "menubar/build/ElasticMenu.app")]
    app: PathBuf,
    /// Runs of launch, pause, resume and quit.
    #[arg(long, default_value_t = menu::RUNS as u64, value_parser = clap::value_parser!(u64).range(1..))]
    runs: u64,
    /// The runtime's budget. The model is a small synthetic one that fits it.
    #[arg(long, value_name = "MiB", default_value = "64", value_parser = super::mib)]
    size: Bytes,
    /// Control: the app reads through a relay that holds each line this long. The bench must fail.
    #[arg(long, value_name = "ms", default_value_t = 0)]
    client_delay: u64,
    /// Also write the full report as JSON to this file.
    #[arg(long, value_name = "PATH")]
    json: Option<PathBuf>,
}

fn run_menu(args: MenuArgs) -> Result<(), Box<dyn Error>> {
    let json = JsonOut::open(args.json)?;
    let config = menu::Config {
        app: args.app,
        runs: args.runs as usize,
        size: args.size,
        delay: Duration::from_millis(args.client_delay),
        exe: std::env::current_exe()?,
        dir: std::env::temp_dir(),
    };
    let report = menu::run(&config, |r| match &r.void {
        Some(v) => eprintln!("void: {v}"),
        None => eprintln!(
            "{}",
            r.marks
                .iter()
                .map(|m| format!("{:?} {}", m.action, m.lag.map_or("never".into(), |l| format!("{:.0} ms", l * 1e3))))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    })?;
    let shown = super::println(report.to_markdown());
    json.save(&report)?;
    bar(shown, report.pass, "an action was shown later than 1 s, or never; see the table")
}
