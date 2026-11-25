use std::{
    error::Error,
    io::{self, ErrorKind, Write},
};

use elastic::launches;

/// Print one JSON line per app launch until interrupted.
#[derive(clap::Args)]
pub struct Args {}

pub fn run(_: Args) -> Result<(), Box<dyn Error>> {
    for event in launches::watch()? {
        match writeln!(io::stdout(), "{}", serde_json::to_string(&event)?) {
            // The reader went away (`| head`); stop quietly.
            Err(e) if e.kind() == ErrorKind::BrokenPipe => return Ok(()),
            other => other?,
        }
    }
    Err("launch watcher stopped unexpectedly".into())
}
