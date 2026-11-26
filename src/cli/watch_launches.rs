use std::{
    error::Error,
    io::{self, ErrorKind, Write},
    sync::mpsc,
};

use elastic::launches::{self, GameRules};

/// Print one JSON line per app launch or quit until interrupted.
#[derive(clap::Args)]
pub struct Args {}

pub fn run(_: Args) -> Result<(), Box<dyn Error>> {
    let (tx, changes) = mpsc::channel();
    let _watcher = launches::watch(GameRules::default(), move |change| {
        let _ = tx.send(change);
    })?;
    for change in changes {
        for event in change.events {
            match writeln!(io::stdout(), "{}", serde_json::to_string(&event)?) {
                // The reader went away (`| head`); stop quietly.
                Err(e) if e.kind() == ErrorKind::BrokenPipe => return Ok(()),
                other => other?,
            }
        }
    }
    Err("launch watcher stopped unexpectedly".into())
}
