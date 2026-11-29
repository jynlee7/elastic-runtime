use std::{
    error::Error,
    io::{self, ErrorKind, Write},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use elastic::{
    pressure,
    stats::{PressureLevel, SystemMemory},
};
use serde::Serialize;

/// Print one JSON line per memory-pressure level change, starting with the current level.
#[derive(clap::Args)]
pub struct Args {}

/// XNU notifies only tasks with at least 10 MB of footprint (`vm_pressure_task_footprint_min`),
/// and this process uses about 2 MB, so the level is also polled at this interval. It matches
/// the kernel's own 250 ms spacing between notifications.
const POLL: Duration = Duration::from_millis(250);

#[derive(Serialize)]
struct Line {
    at_unix_ms: u128,
    level: PressureLevel,
    system: SystemMemory,
}

pub fn run(Args {}: Args) -> Result<(), Box<dyn Error>> {
    let sub = pressure::subscribe()?;
    let mut last = None;
    loop {
        let event = sub.recv_timeout(POLL);
        let system = SystemMemory::read()?;
        let level = event.map_or(system.pressure, |e| e.level);
        if last == Some(level) {
            continue;
        }
        last = Some(level);
        let at = event.map_or_else(SystemTime::now, |e| e.at);
        let line = Line {
            at_unix_ms: at.duration_since(UNIX_EPOCH)?.as_millis(),
            level,
            system,
        };
        match writeln!(io::stdout(), "{}", serde_json::to_string(&line)?) {
            // The reader went away (`| head`); stop quietly.
            Err(e) if e.kind() == ErrorKind::BrokenPipe => return Ok(()),
            other => other?,
        }
    }
}
