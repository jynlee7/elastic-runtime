use std::{
    error::Error,
    fs,
    io::{self, Write},
    path::PathBuf,
};

use elastic::{
    bench::release::{self, Config, Mechanism},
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

pub fn run(args: Args) -> Result<(), Box<dyn Error>> {
    let Bench::Release(args) = args.bench;
    let pressure = SystemMemory::read()?.pressure;
    if pressure == PressureLevel::Warn {
        eprintln!("warning: memory pressure is already at warn; numbers include its effects");
    }
    let config = Config {
        size: Bytes(args.size << 20),
        repeats: args.repeats,
        mechanisms: if args.mechanism.is_empty() {
            Mechanism::ALL.to_vec()
        } else {
            args.mechanism
        },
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
