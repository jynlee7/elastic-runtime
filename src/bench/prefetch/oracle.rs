//! Reference policies that bound what a predictor can claim: Belady needs the future, MRU needs
//! nothing and is the scan-resistant baseline. Neither is a loader default.

use std::time::Duration;

use crate::gguf::TensorId;
use crate::loader::ledger::ResidencyView;
use crate::loader::policy::ResidencyPolicy;

/// Evicts the evictable tensor whose next use is furthest away. It reads each access's position
/// from `at`, which `simulate` sets to the access index, so it must replay the exact sequence it
/// was built from. With tensors of unequal size this is a reference, not an optimum.
pub struct Belady {
    /// For access `i`, the index of the next access to the same tensor, or `usize::MAX`.
    next_after: Vec<usize>,
    /// By tensor index: the position of its next access after the latest one replayed.
    next: Vec<usize>,
}

impl Belady {
    /// `accesses` is the full sequence that will be replayed. To train on a prefix, pass only
    /// that prefix, never the whole trace.
    pub fn new(accesses: &[TensorId], tensor_count: usize) -> Self {
        let mut next_after = vec![usize::MAX; accesses.len()];
        let mut next = vec![usize::MAX; tensor_count];
        for (i, id) in accesses.iter().enumerate().rev() {
            next_after[i] = next[id.0 as usize];
            next[id.0 as usize] = i;
        }
        Self { next_after, next }
    }
}

impl ResidencyPolicy for Belady {
    fn on_access(&mut self, id: TensorId, _hit: bool, at: Duration) {
        self.next[id.0 as usize] = self.next_after[at.as_nanos() as usize];
    }

    fn on_evict(&mut self, _id: TensorId) {}

    fn choose_victim(&mut self, view: &ResidencyView<'_>) -> Option<TensorId> {
        view.evictable()
            .max_by_key(|&id| (self.next[id.0 as usize], id))
    }
}

/// Most recently used. On a cyclic sweep larger than the budget it keeps a prefix resident,
/// where LRU evicts every tensor just before its next use.
#[derive(Default)]
pub struct Mru {
    clock: u64,
    /// Last-use stamp by tensor index. 0 means never used.
    stamps: Vec<u64>,
}

impl ResidencyPolicy for Mru {
    fn on_access(&mut self, id: TensorId, _hit: bool, _at: Duration) {
        self.clock += 1;
        let i = id.0 as usize;
        if self.stamps.len() <= i {
            self.stamps.resize(i + 1, 0);
        }
        self.stamps[i] = self.clock;
    }

    fn on_evict(&mut self, _id: TensorId) {}

    fn choose_victim(&mut self, view: &ResidencyView<'_>) -> Option<TensorId> {
        view.evictable()
            .max_by_key(|&id| (self.stamps.get(id.0 as usize).copied().unwrap_or(0), id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::ledger::{PAGE_SIZE, TensorSpec};
    use crate::loader::policy::{Lru, simulate};

    fn ids(seq: &[u32]) -> Vec<TensorId> {
        seq.iter().copied().map(TensorId).collect()
    }

    /// The textbook optimal-replacement string, three one-page frames: 9 faults, 11 hits.
    /// LRU faults 12 times on it.
    #[test]
    fn belady_matches_the_textbook_fault_count() {
        let specs = TensorSpec::packed((0..8).map(|_| (1, None)));
        let accesses = ids(&[7, 0, 1, 2, 0, 3, 0, 4, 2, 3, 0, 3, 2, 1, 2, 0, 1, 7, 0, 1]);
        let budget = 3 * PAGE_SIZE;
        let belady = simulate(
            Box::new(Belady::new(&accesses, specs.len())),
            &specs,
            &accesses,
            budget,
            0,
        );
        assert_eq!((belady.misses, belady.hits), (9, 11), "{belady:?}");
        let lru = simulate(
            Box::new(Lru::without_prefetch()),
            &specs,
            &accesses,
            budget,
            0,
        );
        assert_eq!(lru.misses, 12, "{lru:?}");
    }

    #[test]
    fn mru_hits_on_a_cyclic_sweep_where_lru_never_does() {
        let specs = TensorSpec::packed((0..24).map(|i| (4, Some(i / 3))));
        let accesses: Vec<TensorId> = (0..24).map(TensorId).collect::<Vec<_>>().repeat(6);
        let budget = 40 * PAGE_SIZE;
        let lru = simulate(
            Box::new(Lru::without_prefetch()),
            &specs,
            &accesses,
            budget,
            0,
        );
        let mru = simulate(Box::new(Mru::default()), &specs, &accesses, budget, 0);
        assert_eq!(lru.hits, 0);
        assert!(mru.hits > 0, "{mru:?}");
    }
}
