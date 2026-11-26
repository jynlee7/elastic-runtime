//! The two threads that use the loader beside the control thread: the warmer and the hold client.

use std::{
    collections::HashMap,
    hash::{DefaultHasher, Hash, Hasher},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
        mpsc::{Receiver, Sender},
    },
    thread,
    time::Duration,
};

use super::events::HoldStats;
use crate::{
    gguf::TensorId,
    loader::{LoadError, Loader, hot_set},
    stats::Bytes,
};

/// How long the hold client rests between passes, so it does not spin on a hot set.
const PASS_PAUSE: Duration = Duration::from_millis(2);

/// How long the hold client waits after a `Pinned` refusal.
const PINNED_BACKOFF: Duration = Duration::from_millis(10);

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

    /// Prefetches tensors in file order for each generation received, until the ledger is full or
    /// the generation changes. Returns when the sender is dropped.
    pub fn run(&self, loader: &Loader, requests: &Receiver<u64>) {
        while let Ok(generation) = requests.recv() {
            for (id, _) in loader.index().iter() {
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
        }
    }

    /// Each pass reads the [`hot_set`] of the budget as it is now, and checks each tensor's bytes
    /// against the hash taken when it first read them. The hot set follows the budget, so it fits
    /// the floor after a shrink and does not fight the game for memory.
    pub fn run(&self, loader: &Loader, quit: &AtomicBool) {
        let mut reference: HashMap<TensorId, u64> = HashMap::new();
        while !quit.load(Relaxed) {
            let budget = loader.usage().budget;
            for id in hot_set(loader.index().iter(), budget) {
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
                        self.get_errors.fetch_add(1, Relaxed);
                        if matches!(error, LoadError::Pinned { .. }) {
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
                    self.reread.fetch_add(loader.index().get(id).len.0, Relaxed);
                }
                let mut hasher = DefaultHasher::new();
                guard.hash(&mut hasher);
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
