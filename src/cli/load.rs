use std::{
    error::Error,
    io::{self, ErrorKind, Write},
    path::PathBuf,
    time::Instant,
};

use elastic::{
    loader::{Budget, Loader, policy::Lru},
    stats::Bytes,
};
use serde::Serialize;

/// Stream every tensor of a GGUF file once through a memory budget and print usage as JSON.
#[derive(clap::Args)]
pub struct Args {
    /// The GGUF model file.
    path: PathBuf,
    /// How many bytes of the file may be in RAM at once.
    #[arg(long, value_name = "MiB")]
    budget: u64,
}

#[derive(Serialize)]
struct Report {
    file: Bytes,
    tensors: usize,
    bytes_read: Bytes,
    seconds: f64,
    gib_per_s: f64,
    /// The ledger after the last tensor's guard dropped.
    budget: u64,
    charged: u64,
    pinned: u64,
    /// The largest ledger charge seen after any `get`.
    max_charged: u64,
    /// What `mincore` reports for the whole file at the end.
    resident: Bytes,
}

pub fn run(args: Args) -> Result<(), Box<dyn Error>> {
    let budget = Bytes(args.budget << 20);
    let loader = Loader::open(&args.path, Budget(budget), Box::new(Lru::new()))?;
    let start = Instant::now();
    let (mut bytes_read, mut max_charged) = (0, 0);
    for (id, info) in loader.index().iter() {
        let guard = loader.get(id)?;
        // Touch every page through the mapping, as a consumer would.
        std::hint::black_box(guard.iter().step_by(4096).fold(0u8, |a, &b| a ^ b));
        bytes_read += info.len.0;
        max_charged = max_charged.max(loader.usage().charged);
    }
    let seconds = start.elapsed().as_secs_f64();
    let usage = loader.usage();
    let report = Report {
        file: loader.index().file_len(),
        tensors: loader.index().len(),
        bytes_read: Bytes(bytes_read),
        seconds,
        gib_per_s: bytes_read as f64 / (1u64 << 30) as f64 / seconds,
        budget: usage.budget,
        charged: usage.charged,
        pinned: usage.pinned,
        max_charged,
        resident: loader.resident_bytes()?,
    };
    match writeln!(io::stdout(), "{}", serde_json::to_string(&report)?) {
        // The reader went away (`| head`); stop quietly.
        Err(e) if e.kind() == ErrorKind::BrokenPipe => Ok(()),
        other => Ok(other?),
    }
}
