use std::{
    error::Error,
    io::{self, ErrorKind, Write},
    thread,
    time::Duration,
};

use elastic::stats::{Bytes, SystemMemory, process_footprint, self_footprint};
use serde::Serialize;

/// Print system memory and this process's footprint as JSON.
#[derive(clap::Args)]
pub struct Args {
    /// Print one JSON line every this many milliseconds instead of once.
    #[arg(long, value_name = "MS")]
    watch: Option<u64>,
    /// Report this process instead of ourselves.
    #[arg(long)]
    pid: Option<i32>,
}

#[derive(Serialize)]
struct Report {
    system: SystemMemory,
    footprint: Bytes,
}

pub fn run(args: Args) -> Result<(), Box<dyn Error>> {
    loop {
        let footprint = match args.pid {
            Some(pid) => process_footprint(pid).map_err(|err| pid_error(pid, &err))?,
            None => self_footprint()?,
        };
        let report = Report {
            system: SystemMemory::read()?,
            footprint,
        };
        match writeln!(io::stdout(), "{}", serde_json::to_string(&report)?) {
            // The reader went away (`| head`); stop quietly.
            Err(e) if e.kind() == ErrorKind::BrokenPipe => return Ok(()),
            other => other?,
        }
        let Some(ms) = args.watch else {
            return Ok(());
        };
        thread::sleep(Duration::from_millis(ms));
    }
}

fn pid_error(pid: i32, err: &io::Error) -> String {
    let hint = match err.kind() {
        ErrorKind::PermissionDenied => "; it is owned by another user, run with sudo",
        _ => "",
    };
    format!("footprint of pid {pid}: {err}{hint}")
}
