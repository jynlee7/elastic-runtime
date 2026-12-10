use std::{error::Error, path::PathBuf, sync::{Arc, mpsc}, time::Duration};

use elastic::{
    elastic::{
        Config,
        runtime::{self, EventLog, Msg, Options},
        script, signal,
        games,
        socket::{self, Publisher, Server},
    },
    launches::{self, GameRules},
    loader::{ledger::PAGE_SIZE, tensor_pages},
    pressure,
    stats::Bytes,
};

/// The floor when `--floor` is not given, if the largest tensor's pages take less.
const MIN_FLOOR: Bytes = Bytes(256 * 1024 * 1024);
const SHRINK_DEADLINE: Duration = Duration::from_secs(1);

/// Run the elastic runtime: hold a model in a budget that shrinks while a game runs.
#[derive(clap::Args)]
pub struct Args {
    /// The GGUF model file.
    #[arg(long)]
    model: PathBuf,
    /// The budget with no game running.
    #[arg(long, value_name = "MiB", value_parser = super::mib)]
    budget: Bytes,
    /// The budget while a game runs. At least the pages of the largest tensor. Default: the larger
    /// of those and 256 MiB.
    #[arg(long, value_name = "MiB", value_parser = super::mib)]
    floor: Option<Bytes>,
    /// Seconds with no game running before the budget grows back.
    #[arg(long, value_name = "s", default_value = "10", value_parser = seconds)]
    grace: Duration,
    /// The same after critical memory pressure.
    #[arg(long, value_name = "s", default_value = "60", value_parser = seconds)]
    pressure_grace: Duration,
    /// A bundle id to treat as a game, besides the apps in the game category.
    #[arg(long, value_name = "bundle-id")]
    game: Vec<String>,
    /// Keep the apps marked as games from the menu in this file. Default:
    /// `~/Library/Application Support/elastic/games.json`.
    #[arg(long, value_name = "path")]
    games_file: Option<PathBuf>,
    /// Start with the controller paused, so it never resizes.
    #[arg(long)]
    paused: bool,
    /// Keep reading the model and check its bytes.
    #[arg(long)]
    hold: bool,
    /// Write state, app and hold lines to this file.
    #[arg(long, value_name = "path")]
    events: Option<PathBuf>,
    /// Serve state to clients on this Unix socket. Default: `elastic-<uid>.sock` in the user's
    /// Darwin temp dir.
    #[arg(long, value_name = "path")]
    socket: Option<PathBuf>,
    /// Take app and pressure changes from this script, not from the system. For tests.
    #[arg(long, hide = true)]
    script: Option<PathBuf>,
}

/// The marked apps in `path`, and why the file was set aside if it was. An invalid file is moved
/// aside, so the next save does not overwrite it. A file that can be neither read nor moved is an
/// error, so a save never replaces what the runtime could not preserve.
fn load_marked(path: &std::path::Path) -> std::io::Result<(games::Marked, Option<String>)> {
    match games::load(path) {
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
            let bad = games::set_aside(path)?;
            let why = format!("{} is not valid ({e}); moved to {}", path.display(), bad.display());
            eprintln!("elastic: {why}");
            Ok((games::Marked::new(), Some(why)))
        }
        result => result.map(|marked| (marked, None)),
    }
}

/// A duration in seconds, finite and not negative.
fn seconds(text: &str) -> Result<Duration, String> {
    let secs: f64 = text.parse().map_err(|e| format!("{e}"))?;
    Duration::try_from_secs_f64(secs).map_err(|_| format!("{text} is not a duration in seconds"))
}

pub fn run(args: Args) -> Result<(), Box<dyn Error>> {
    let full = args.budget;
    let loader = super::open_model(&args.model, full)?;
    // The ledger charges the pages a tensor touches, so an unaligned tensor can need a page more
    // than its length.
    let largest = loader.index().iter().map(|(_, t)| tensor_pages(t)).max();
    let largest = Bytes(largest.unwrap_or(0) * PAGE_SIZE);
    let floor = args.floor.unwrap_or(largest.max(MIN_FLOOR));
    if floor < largest {
        return Err(format!("--floor is below the pages of the largest tensor, {largest:?}").into());
    }
    if floor > full {
        return Err("--floor exceeds --budget".into());
    }
    let games_file = match args.games_file {
        Some(path) => path,
        None => games::default_path()?,
    };
    let (marked, games_file_error) = load_marked(&games_file)
        .map_err(|e| format!("cannot use {}: {e}", games_file.display()))?;
    let options = Options {
        config: Config {
            full,
            floor,
            grace: args.grace,
            pressure_grace: args.pressure_grace,
            shrink_deadline: SHRINK_DEADLINE,
        },
        hold: args.hold,
        paused: args.paused,
        games_file: Some(games_file),
        marked,
        games_file_error,
    };

    let (tx, inputs) = mpsc::channel();
    let publisher = Arc::new(Publisher::default());
    let socket = match args.socket {
        Some(path) => path,
        None => socket::default_path()?,
    };
    // Dropped when the runtime returns, which unlinks the socket.
    let _server = Server::start(&socket, &publisher, &tx)?;
    // Opened after the server starts, so a launch the lock rejects leaves the owner's log alone.
    let mut log = EventLog::create(args.events.as_deref(), &args.model)?;
    let stop = signal::terminated()?;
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
    runtime::run(&loader, &options, &inputs, &mut log, &publisher, stop)?;
    Ok(())
}
