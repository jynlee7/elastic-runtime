//! The threads that use the loader beside the control thread: the warmer, the sampler, and the
//! hold client.

use std::{
    collections::HashMap,
    fmt::Display,
    hash::{DefaultHasher, Hasher},
    sync::{
        OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
        mpsc::{Receiver, RecvTimeoutError, Sender},
    },
    thread,
    time::{Duration, Instant},
};

use super::events::{HoldError, HoldStats, HoldStep};
use crate::{
    loader::{LoadError, Loader, TensorRef, hot_set},
    stats::Bytes,
};

/// How long the hold client rests between passes, so it does not spin on a hot set.
const PASS_PAUSE: Duration = Duration::from_millis(2);

/// The hold client's read buffer: it reads each tensor this much at a time.
const READ_CHUNK: usize = 1 << 20;

/// How long the hold client waits after a `Pinned` refusal.
const PINNED_BACKOFF: Duration = Duration::from_millis(10);

/// The least the sampler rests between scans.
const SAMPLE_GAP: Duration = Duration::from_secs(1);

/// The sampler rests this many times as long as its last scan took, so it uses about 1% of one
/// core whatever the model's size. A scan of 1 GiB held took 18–25 ms on an M-series Mac.
const SAMPLE_REST: u32 = 100;

/// The model bytes in RAM that the runtime holds, measured on the sampler's own thread. A scan
/// costs about 20 ms per GiB held, too much for the control thread's 250 ms refresh.
#[derive(Default)]
pub struct Sampler {
    resident: AtomicU64,
}

impl Sampler {
    /// The bytes of resident tensors that `mincore` found in RAM at the last scan.
    pub fn resident(&self) -> Bytes {
        Bytes(self.resident.load(Relaxed))
    }

    /// Scans with [`Loader::audit`], which also tells the ledger which charged pages the kernel
    /// took, so the next `get` reads them back. Scans again after resting, or as soon as `wake`
    /// receives. Returns when the sender is dropped.
    pub fn run(&self, loader: &Loader, wake: &Receiver<()>) {
        loop {
            let start = Instant::now();
            // A failed scan keeps the last value. If the model file changed, the control
            // thread's `check_file` stops the runtime.
            if let Ok(audit) = loader.audit() {
                self.resident.store(audit.incore.0, Relaxed);
            }
            let rest = (start.elapsed() * SAMPLE_REST).max(SAMPLE_GAP);
            match wake.recv_timeout(rest) {
                Ok(()) | Err(RecvTimeoutError::Timeout) => while wake.try_recv().is_ok() {},
                Err(RecvTimeoutError::Disconnected) => return,
            }
        }
    }
}

/// The warmer's shared state. The control thread bumps `generation` before each resize, which
/// stops a warm pass at its next tensor.
#[derive(Default)]
pub struct Warmer {
    pub generation: AtomicU64,
    /// Warm jobs the control thread has sent and the warmer has not finished.
    pending: AtomicU64,
}

impl Warmer {
    /// Whether a warm job is queued or running.
    pub fn warming(&self) -> bool {
        self.pending.load(Relaxed) > 0
    }

    /// Sends a warm job for the current generation. The job counts as warming from here, before
    /// the warmer thread picks it up, so a state published after this call says so.
    pub fn request(&self, warm: &Sender<u64>) {
        self.pending.fetch_add(1, Relaxed);
        if warm.send(self.generation.load(Relaxed)).is_err() {
            self.pending.fetch_sub(1, Relaxed);
        }
    }

    /// Prefetches the [`hot_set`] of the budget for each generation received, until the ledger is
    /// full or the generation changes. Returns when the sender is dropped. The set fits the budget
    /// whole, so no prefetch evicts a tensor of it. Warming past it would evict one the hold client
    /// is about to `get`, and fail that `get` while the warm holds its room (#156).
    pub fn run(&self, loader: &Loader, requests: &Receiver<u64>) {
        while let Ok(generation) = requests.recv() {
            for id in hot_set(loader.tensors(), loader.usage().budget) {
                let usage = loader.usage();
                if self.generation.load(Relaxed) != generation || usage.charged >= usage.budget {
                    break;
                }
                // A failed read leaves the tensor cold. The hold client's `get` reports it.
                let _ = loader.prefetch(id);
            }
            self.pending.fetch_sub(1, Relaxed);
        }
    }
}

/// The hold client's counters, incremented by its thread and read by the control thread.
#[derive(Default)]
pub struct HoldCounters {
    passes: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    hash_mismatches: AtomicU64,
    get_errors: AtomicU64,
    too_large_after_shrink: AtomicU64,
    reread: AtomicU64,
    first_error: OnceLock<HoldError>,
}

impl HoldCounters {
    pub fn snapshot(&self) -> HoldStats {
        HoldStats {
            passes: self.passes.load(Relaxed),
            hits: self.hits.load(Relaxed),
            misses: self.misses.load(Relaxed),
            hash_mismatches: self.hash_mismatches.load(Relaxed),
            get_errors: self.get_errors.load(Relaxed),
            too_large_after_shrink: self.too_large_after_shrink.load(Relaxed),
            reread: Bytes(self.reread.load(Relaxed)),
            first_error: self.first_error.get().cloned(),
        }
    }

    /// Counts a failure in `get_errors`, and keeps it if it is the first.
    fn fail(&self, loader: &Loader, id: TensorRef, step: HoldStep, error: impl Display) {
        self.get_errors.fetch_add(1, Relaxed);
        self.first_error.get_or_init(|| HoldError {
            tensor: loader.index().get(id.id()).name.clone(),
            step,
            error: error.to_string(),
        });
    }

    /// Each pass reads the [`hot_set`] of the budget as it is now, and checks each tensor's bytes
    /// against the hash taken when it first read them. The hot set follows the budget, so it fits
    /// the floor after a shrink and does not fight the game for memory. It reads the bytes with
    /// `pread`, so a file cut under it counts in `get_errors` and does not fault.
    pub fn run(&self, loader: &Loader, quit: &AtomicBool) {
        let mut reference: HashMap<TensorRef, u64> = HashMap::new();
        let mut buf = vec![0u8; READ_CHUNK];
        while !quit.load(Relaxed) {
            let budget = loader.usage().budget;
            for id in hot_set(loader.tensors(), budget) {
                if quit.load(Relaxed) {
                    break;
                }
                let hit = loader.is_resident(id);
                let guard = match loader.get(id) {
                    Ok(guard) => guard,
                    // A shrink landed between the budget read and the get.
                    Err(LoadError::TooLarge { .. }) if loader.usage().budget < budget => {
                        self.too_large_after_shrink.fetch_add(1, Relaxed);
                        continue;
                    }
                    Err(error) => {
                        let pinned = matches!(error, LoadError::Pinned { .. });
                        self.fail(loader, id, HoldStep::Get, error);
                        if pinned {
                            // Another reader pins the room this needs, and retrying at once spins.
                            thread::sleep(PINNED_BACKOFF);
                        }
                        continue;
                    }
                };
                if hit {
                    self.hits.fetch_add(1, Relaxed);
                } else {
                    self.misses.fetch_add(1, Relaxed);
                    self.reread
                        .fetch_add(loader.index().get(id.id()).len.0, Relaxed);
                }
                let mut hasher = DefaultHasher::new();
                // A read through the mapping would raise SIGBUS if the file were cut.
                if let Err(error) = guard.read_chunks(&mut buf, |chunk| hasher.write(chunk)) {
                    self.fail(loader, id, HoldStep::Read, error);
                    continue;
                }
                let hash = hasher.finish();
                if *reference.entry(id).or_insert(hash) != hash {
                    self.hash_mismatches.fetch_add(1, Relaxed);
                }
            }
            self.passes.fetch_add(1, Relaxed);
            thread::sleep(PASS_PAUSE);
        }
    }
}
