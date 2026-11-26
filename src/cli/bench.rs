use std::{
    error::Error,
    fs,
    io::{self, Write},
    path::PathBuf,
};

use elastic::{
    bench::{
        prefetch,
        release::{self, Config, Mechanism},
        serve, synth,
        warm::{self, Evict, HogSpec, Warm},
    },
    stats::{Bytes, PressureLevel, SystemMemory},
};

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
    /// The Stage 4 prefetch evaluation. For now it only writes a model's tensor table.
    Prefetch(PrefetchArgs),
    /// Write a synthetic 8B-shaped GGUF of a chosen size to disk without holding it in memory.
    Synth(SynthArgs),
    /// Helper for `bench warm --hog`: holds and keeps writing anonymous memory until stdin
    /// closes.
    #[command(hide = true)]
    Hog {
        #[arg(long, value_name = "MiB")]
        mib: u64,
    },
}

#[derive(clap::Args)]
struct ReleaseArgs {
    /// Region size per trial.
    #[arg(long, value_name = "MiB", default_value_t = 512)]
    size: u64,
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
    #[arg(long, value_name = "MiB", default_value_t = 1024)]
    size: u64,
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
    #[arg(long, value_name = "MiB")]
    hog: Option<u64>,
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
    #[arg(long, value_name = "MiB")]
    budget: u64,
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
    /// Sample `mincore` and the other readings every this many gets.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..))]
    stride: u64,
    /// Also write the full report, every sample included, as JSON to this file.
    #[arg(long, value_name = "PATH")]
    json: Option<PathBuf>,
}

#[derive(clap::Args)]
struct PrefetchArgs {
    /// Print this GGUF file's tensor table (name, offset, length) as TSV.
    #[arg(long, value_name = "GGUF")]
    dump_index: PathBuf,
}

#[derive(clap::Args)]
struct SynthArgs {
    /// Where to write the file. It must not exist.
    #[arg(long, value_name = "PATH")]
    out: PathBuf,
    /// Approximate file size.
    #[arg(long, value_name = "MiB", default_value_t = 6144)]
    size: u64,
}

pub fn run(args: Args) -> Result<(), Box<dyn Error>> {
    match args.bench {
        Bench::Release(args) => run_release(args),
        Bench::Warm(args) => run_warm(args),
        Bench::Serve(args) => run_serve(args),
        Bench::Prefetch(args) => {
            write!(io::stdout(), "{}", prefetch::dump_index(&args.dump_index)?)?;
            Ok(())
        }
        Bench::Synth(args) => run_synth(args),
        Bench::Hog { mib } => Ok(warm::hog(Bytes(mib << 20))?),
    }
}

fn run_release(args: ReleaseArgs) -> Result<(), Box<dyn Error>> {
    warn_if_pressured()?;
    let config = Config {
        size: Bytes(args.size << 20),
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
    if let Some(path) = args.json {
        fs::write(path, serde_json::to_string_pretty(&report)?)?;
    }
    writeln!(io::stdout(), "{}", report.to_markdown())?;
    Ok(())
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
    warn_if_pressured()?;
    let config = warm::Config {
        size: Bytes(args.size << 20),
        repeats: args.repeats,
        warms: or_all(args.warm, &Warm::ALL),
        evicts: or_all(args.evict, &Evict::ALL),
        dir: std::env::temp_dir(),
        hog: args
            .hog
            .map(|mib| -> io::Result<_> {
                Ok(HogSpec {
                    exe: std::env::current_exe()?,
                    size: Bytes(mib << 20),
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
    if let Some(path) = args.json {
        fs::write(path, serde_json::to_string_pretty(&report)?)?;
    }
    writeln!(io::stdout(), "{}", report.to_markdown())?;
    Ok(())
}

fn run_serve(args: ServeArgs) -> Result<(), Box<dyn Error>> {
    warn_if_pressured()?;
    let config = serve::Config {
        model: args.model,
        budget: Bytes(args.budget << 20),
        passes: args.passes as usize,
        evict: args.evict,
        warm: args.warm,
        stride: args.stride as usize,
    };
    let report = serve::run(&config, |n, p| {
        eprintln!(
            "pass {}: {} misses, {:.2} GiB/s, {} major faults, {} mismatches",
            n + 1,
            p.misses,
            p.gib_per_s(),
            p.major_faults,
            p.mismatches.len()
        );
    })?;
    if let Some(path) = args.json {
        fs::write(path, serde_json::to_string_pretty(&report)?)?;
    }
    writeln!(io::stdout(), "{}", report.to_markdown())?;
    if report.holds {
        Ok(())
    } else {
        Err("the run did not show what its mode requires; see the table".into())
    }
}

fn run_synth(args: SynthArgs) -> Result<(), Box<dyn Error>> {
    let report = synth::run(&args.out, Bytes(args.size << 20))?;
    writeln!(io::stdout(), "{}", serde_json::to_string_pretty(&report)?)?;
    Ok(())
}
