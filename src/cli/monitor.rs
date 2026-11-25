use std::{
    error::Error,
    io::{self, ErrorKind, Write},
    time::UNIX_EPOCH,
};

use elastic::{
    pressure,
    stats::{PressureLevel, SystemMemory},
};
use serde::Serialize;

/// Print one JSON line per memory-pressure event, starting with the current level.
/// The kernel does not notify processes this small, so only the first line prints; see `subscribe`.
#[derive(clap::Args)]
pub struct Args {}

#[derive(Serialize)]
struct Line {
    at_unix_ms: u128,
    level: PressureLevel,
    system: SystemMemory,
}

pub fn run(Args {}: Args) -> Result<(), Box<dyn Error>> {
    for event in pressure::subscribe()? {
        let line = Line {
            at_unix_ms: event.at.duration_since(UNIX_EPOCH)?.as_millis(),
            level: event.level,
            system: SystemMemory::read()?,
        };
        match writeln!(io::stdout(), "{}", serde_json::to_string(&line)?) {
            // The reader went away (`| head`); stop quietly.
            Err(e) if e.kind() == ErrorKind::BrokenPipe => return Ok(()),
            other => other?,
        }
    }
    Ok(())
}
