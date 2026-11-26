//! Writes a synthetic 8B-shaped GGUF of a chosen size to disk, for benches that need a model
//! larger than any real one on the machine. The file is written by
//! [`GgufBuilder::write_streaming`](crate::gguf::testutil::GgufBuilder::write_streaming), so
//! the run reports how far this process's footprint grew while writing.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};
use std::{io, thread};

use serde::Serialize;

use crate::gguf::testutil::{GgufBuilder, model_8b_like};
use crate::stats::{Bytes, self_footprint};

const SAMPLE_EVERY: Duration = Duration::from_millis(5);

#[derive(Debug, Serialize)]
pub struct Report {
    pub file_len: Bytes,
    pub tensors: usize,
    /// The largest footprint seen while writing, minus the footprint before.
    pub footprint_growth: Bytes,
    pub elapsed_ms: u64,
}

/// Writes an 8B-like model of about `size` bytes to `path`, which must not exist. A `size` below the smallest 8B-like model is an `InvalidInput` error
/// that names the minimum.
pub fn run(path: &Path, size: Bytes) -> io::Result<Report> {
    let builder =
        model_8b_like(size.0).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    write_measured(&builder, path)
}

/// Streams `builder` to `path` while sampling this process's footprint.
pub fn write_measured(builder: &GgufBuilder, path: &Path) -> io::Result<Report> {
    let before = self_footprint().map_err(io::Error::other)?;
    let peak = AtomicU64::new(before.0);
    let done = AtomicBool::new(false);
    let started = Instant::now();
    let written = thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Acquire) {
                if let Ok(now) = self_footprint() {
                    peak.fetch_max(now.0, Ordering::Relaxed);
                }
                thread::sleep(SAMPLE_EVERY);
            }
        });
        let written = builder.write_streaming(path);
        done.store(true, Ordering::Release);
        written
    });
    written?;
    Ok(Report {
        file_len: Bytes(std::fs::metadata(path)?.len()),
        tensors: builder.expected_table().len(),
        footprint_growth: Bytes(peak.load(Ordering::Relaxed).saturating_sub(before.0)),
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}
