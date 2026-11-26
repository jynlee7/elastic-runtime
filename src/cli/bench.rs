use std::{
    error::Error,
    fs,
    io::{self, Write},
    path::PathBuf,
};

use elastic::{
    bench::{
        release::{self, Config, Mechanism},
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

pub fn run(args: Args) -> Result<(), Box<dyn Error>> {
    match args.bench {
        Bench::Release(args) => run_release(args),
        Bench::Warm(args) => run_warm(args),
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
