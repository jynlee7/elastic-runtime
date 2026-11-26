use std::{error::Error, path::PathBuf, sync::mpsc, time::Duration};

use elastic::{
    elastic::{
        Config,
        runtime::{self, EventLog, Msg, Options},
        script, signal,
    },
    launches::{self, GameRules},
    loader::{Budget, Loader, ledger::PAGE_SIZE, policy::Lru},
    pressure,
    stats::Bytes,
};

const MIB: u64 = 1 << 20;
/// The floor when `--floor` is not given, if the largest tensor is smaller.
const MIN_FLOOR: Bytes = Bytes(256 * MIB);
const SHRINK_DEADLINE: Duration = Duration::from_secs(1);

/// Run the elastic runtime: hold a model in a budget that shrinks while a game runs.
#[derive(clap::Args)]
pub struct Args {
    /// The GGUF model file.
    #[arg(long)]
    model: PathBuf,
    /// The budget with no game running.
    #[arg(long, value_name = "MiB")]
    budget: u64,
    /// The budget while a game runs. Default: the larger of the largest tensor and 256 MiB.
    #[arg(long, value_name = "MiB")]
    floor: Option<u64>,
    /// Seconds with no game running before the budget grows back.
    #[arg(long, value_name = "s", default_value_t = 10.0)]
    grace: f64,
    /// The same after critical memory pressure.
    #[arg(long, value_name = "s", default_value_t = 60.0)]
    pressure_grace: f64,
    /// A bundle id to treat as a game, besides the apps in the game category.
    #[arg(long, value_name = "bundle-id")]
    game: Vec<String>,
    /// Start with the controller paused, so it never resizes.
    #[arg(long)]
    paused: bool,
    /// Keep reading the model and check its bytes.
    #[arg(long)]
    hold: bool,
    /// Write state, app and hold lines to this file.
    #[arg(long, value_name = "path")]
    events: Option<PathBuf>,
    /// Take app and pressure changes from this script, not from the system. For tests.
    #[arg(long, hide = true)]
    script: Option<PathBuf>,
}

pub fn run(args: Args) -> Result<(), Box<dyn Error>> {
    let full = Bytes(args.budget * MIB);
    let loader = Loader::open(&args.model, Budget(full), Box::new(Lru::new()))?;
    let floor = match args.floor {
        Some(mib) => Bytes(mib * MIB),
        None => {
            let largest = loader.index().iter().map(|(_, t)| t.len.0).max();
            let page_aligned = largest.unwrap_or(0).next_multiple_of(PAGE_SIZE);
            Bytes(page_aligned).max(MIN_FLOOR)
        }
    };
    let largest = loader.index().iter().map(|(_, t)| t.len).max();
    if largest.is_some_and(|len| floor < len) {
        return Err(format!("--floor is below the largest tensor, {largest:?}").into());
    }
    if floor > full {
        return Err("--floor exceeds --budget".into());
    }
    let options = Options {
        config: Config {
            full,
            floor,
            grace: Duration::from_secs_f64(args.grace),
            pressure_grace: Duration::from_secs_f64(args.pressure_grace),
            shrink_deadline: SHRINK_DEADLINE,
        },
        hold: args.hold,
        paused: args.paused,
    };
    let mut log = EventLog::create(args.events.as_deref())?;
    let stop = signal::terminated()?;

    let (tx, inputs) = mpsc::channel();
    // Kept alive until the runtime returns, so a finished script does not end it.
    let _inputs = tx.clone();
    let _sources = match &args.script {
        Some(path) => {
            script::play(path, tx)?;
            None
        }
        None => {
            let apps = tx.clone();
            let watcher = launches::watch(
                GameRules { extra: args.game },
                move |change| {
                    let _ = apps.send(Msg::Apps(change));
                },
            )?;
            let listener = pressure::subscribe_with(move |event| {
                let _ = tx.send(Msg::Pressure(event.level));
            })?;
            Some((watcher, listener))
        }
    };
    runtime::run(&loader, &options, &inputs, &mut log, stop)?;
    Ok(())
}
