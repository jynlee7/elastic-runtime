//! Eviction and prefetch policy, the default `Lru`, and a deterministic replay.

use std::ops::Range;
use std::time::Duration;

use crate::gguf::TensorId;

use super::ledger::{Access, Intent, PAGE_SIZE, Residency, ResidencyView, TensorSpec, TensorState};
use super::trace::{TraceKind, TraceSink};

pub trait ResidencyPolicy: Send {
    fn on_access(&mut self, id: TensorId, hit: bool, at: Duration);
    fn on_evict(&mut self, id: TensorId);
    /// The next tensor to evict among `view.evictable()`, or `None`. The ledger ignores any other
    /// answer and evicts the lowest-id evictable tensor instead.
    fn choose_victim(&mut self, view: &ResidencyView<'_>) -> Option<TensorId>;
    /// Tensors worth warming after an access to `id`. Default: none.
    fn prefetch_after(&mut self, _id: TensorId, _view: &ResidencyView<'_>) -> Vec<TensorId> {
        Vec::new()
    }
}

/// Least recently used. With `block_prefetch`, an access also asks for the rest of the tensor's
/// `blk.N` group, so I/O goes per block while residency stays per tensor.
#[derive(Debug)]
pub struct Lru {
    clock: u64,
    /// Last-use stamp by tensor index. 0 means never used.
    stamps: Vec<u64>,
    block_prefetch: bool,
}

impl Default for Lru {
    fn default() -> Self {
        Self {
            clock: 0,
            stamps: Vec::new(),
            block_prefetch: true,
        }
    }
}

impl Lru {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn without_prefetch() -> Self {
        Self {
            block_prefetch: false,
            ..Self::default()
        }
    }

    fn touch(&mut self, id: TensorId) {
        self.clock += 1;
        let i = id.0 as usize;
        if self.stamps.len() <= i {
            self.stamps.resize(i + 1, 0);
        }
        self.stamps[i] = self.clock;
    }

    fn stamp(&self, id: TensorId) -> u64 {
        self.stamps.get(id.0 as usize).copied().unwrap_or(0)
    }
}

impl ResidencyPolicy for Lru {
    fn on_access(&mut self, id: TensorId, _hit: bool, _at: Duration) {
        self.touch(id);
    }

    fn on_evict(&mut self, id: TensorId) {
        if let Some(s) = self.stamps.get_mut(id.0 as usize) {
            *s = 0;
        }
    }

    fn choose_victim(&mut self, view: &ResidencyView<'_>) -> Option<TensorId> {
        view.evictable().min_by_key(|&id| (self.stamp(id), id))
    }

    /// The cold rest of the group, in id order, cut off where the whole group would stop fitting
    /// in the budget. Siblings already resident or warming count against that room first, so
    /// prefetching a cold sibling never evicts a hot one that fits. Each is stamped as just used,
    /// so warming one sibling does not evict another.
    fn prefetch_after(&mut self, id: TensorId, view: &ResidencyView<'_>) -> Vec<TensorId> {
        if !self.block_prefetch {
            return Vec::new();
        }
        // Room is counted in distinct pages: neighbours share boundary pages, so summing
        // per-tensor page counts would charge a shared page twice and block a prefetch that fits.
        let mut covered = vec![view.span(id)];
        for &t in view.group_members(id) {
            if t != id && view.state(t) != TensorState::Cold {
                add_pages(&mut covered, view.span(t));
            }
        }
        let budget = view.budget_pages();
        let mut siblings = Vec::new();
        for &t in view.group_members(id) {
            if t == id || view.state(t) != TensorState::Cold {
                continue;
            }
            let mut with_t = covered.clone();
            if distinct_pages(add_pages(&mut with_t, view.span(t))) > budget {
                break;
            }
            covered = with_t;
            siblings.push(t);
        }
        for &t in &siblings {
            self.touch(t);
        }
        siblings
    }
}

/// Adds `span` to a set of disjoint page ranges, merging overlaps, and returns the set.
fn add_pages(ranges: &mut Vec<Range<u64>>, span: Range<u64>) -> &[Range<u64>] {
    ranges.push(span);
    ranges.sort_by_key(|r| r.start);
    let mut merged: Vec<Range<u64>> = Vec::with_capacity(ranges.len());
    for r in ranges.drain(..) {
        match merged.last_mut() {
            Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
            _ => merged.push(r),
        }
    }
    *ranges = merged;
    ranges
}

fn distinct_pages(ranges: &[Range<u64>]) -> u64 {
    ranges.iter().map(|r| r.end - r.start).sum()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct HitStats {
    pub hits: u64,
    /// Accesses that read from disk, plus `rejected`.
    pub misses: u64,
    /// Accesses that could not be admitted at all (a tensor over the budget).
    pub rejected: u64,
    pub prefetches: u64,
    pub evictions: u64,
    /// Bytes warmed for demand misses and prefetches.
    pub bytes_read: u64,
    /// The part of `bytes_read` warmed by prefetches.
    pub prefetch_bytes: u64,
}

impl HitStats {
    pub fn accesses(&self) -> u64 {
        self.hits + self.misses
    }

    pub fn hit_rate(&self) -> f64 {
        if self.accesses() == 0 {
            0.0
        } else {
            self.hits as f64 / self.accesses() as f64
        }
    }
}

/// Replays `accesses` through the ledger on one thread. Each access pins the tensor, warms the
/// policy's prefetch candidates while it is pinned, then unpins. No clock: `at` is the access
/// index in nanoseconds. The first `warmup` accesses are replayed but not scored. Same inputs,
/// same result.
pub fn simulate(
    policy: Box<dyn ResidencyPolicy>,
    tensors: &[TensorSpec],
    accesses: &[TensorId],
    budget: u64,
    warmup: usize,
) -> HitStats {
    let mut ledger = Residency::new(tensors, budget, policy);
    ledger.record(TraceSink::new());
    let mut stats = HitStats::default();
    for (i, &id) in accesses.iter().enumerate() {
        let at = Duration::from_nanos(i as u64);
        match ledger.admit(id, Intent::Pin, at) {
            Ok(Access::Hit { .. }) => {}
            Ok(Access::Warm(adm)) => {
                if i >= warmup {
                    stats.bytes_read += adm.warm.len * PAGE_SIZE;
                }
                ledger.warmed(id, at);
            }
            Ok(Access::Wait | Access::Skip) => {
                unreachable!("one thread, and a pin is never skipped")
            }
            Err(_) => {
                if i >= warmup {
                    stats.rejected += 1;
                }
                continue;
            }
        }
        for t in ledger.prefetch_candidates(id) {
            if let Ok(Access::Warm(adm)) = ledger.admit(t, Intent::Prefetch, at) {
                if i >= warmup {
                    let bytes = adm.warm.len * PAGE_SIZE;
                    stats.bytes_read += bytes;
                    stats.prefetch_bytes += bytes;
                }
                ledger.warmed(t, at);
            }
        }
        ledger.unpin(id, at);
    }
    for e in ledger
        .take_trace()
        .into_iter()
        .flat_map(|t| t.events().to_vec())
        .filter(|e| e.at_ns >= warmup as u64)
    {
        match e.kind {
            TraceKind::Hit => stats.hits += 1,
            TraceKind::Miss => stats.misses += 1,
            TraceKind::Prefetch => stats.prefetches += 1,
            TraceKind::Evict => stats.evictions += 1,
            TraceKind::Stolen => {}
        }
    }
    stats.misses += stats.rejected;
    stats
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 8 blocks of 3 tensors, 4 pages each: 96 pages, swept in order.
    fn sweep(passes: usize) -> (Vec<TensorSpec>, Vec<TensorId>) {
        let specs = TensorSpec::packed((0..24).map(|i| (4, Some(i / 3))));
        let pass: Vec<TensorId> = (0..24).map(TensorId).collect();
        (specs, pass.repeat(passes))
    }

    const BUDGET: u64 = 40 * PAGE_SIZE;

    #[test]
    fn lru_on_a_cyclic_sweep_larger_than_the_budget_never_hits() {
        let (specs, accesses) = sweep(6);
        let stats = simulate(
            Box::new(Lru::without_prefetch()),
            &specs,
            &accesses,
            BUDGET,
            0,
        );
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.misses, 24 * 6);
    }

    #[test]
    fn block_prefetch_turns_most_of_the_sweep_into_hits() {
        let (specs, accesses) = sweep(6);
        let plain = simulate(
            Box::new(Lru::without_prefetch()),
            &specs,
            &accesses,
            BUDGET,
            0,
        );
        let block = simulate(Box::new(Lru::new()), &specs, &accesses, BUDGET, 0);
        // Each block costs one miss and two prefetched hits.
        assert_eq!(block.hits, 2 * 8 * 6);
        assert_eq!(block.misses, 8 * 6);
        assert!(
            block.hit_rate() > 0.6 && plain.hit_rate() == 0.0,
            "{block:?} vs {plain:?}"
        );
    }

    #[test]
    fn prefetch_does_not_evict_hot_siblings_that_fit() {
        // Greptile on #13: four one-page tensors in one block, a three-page budget, and
        // accesses alternating 0, 1. Both hot tensors fit, so after the first miss every
        // access should hit and nothing should be evicted.
        let specs = TensorSpec::packed((0..4).map(|_| (1, Some(0))));
        let accesses: Vec<TensorId> = [0, 1].repeat(10).into_iter().map(TensorId).collect();
        let stats = simulate(Box::new(Lru::new()), &specs, &accesses, 3 * PAGE_SIZE, 0);
        assert_eq!(
            (stats.misses, stats.hits, stats.evictions),
            (1, 19, 0),
            "{stats:?}"
        );
    }

    #[test]
    fn shared_boundary_pages_are_counted_once_when_prefetching() {
        // Greptile on #13: three tensors in one group whose byte ranges share page 0. All three
        // fit in two pages, so after the first miss the whole block should stay resident.
        let p = PAGE_SIZE;
        let specs = vec![
            TensorSpec::from_byte_range(0..32, Some(0)),
            TensorSpec::from_byte_range(32..p, Some(0)),
            TensorSpec::from_byte_range(p..2 * p, Some(0)),
        ];
        let accesses: Vec<TensorId> = [0, 1, 2].repeat(5).into_iter().map(TensorId).collect();
        let stats = simulate(Box::new(Lru::new()), &specs, &accesses, 2 * p, 0);
        assert_eq!((stats.misses, stats.evictions), (1, 0), "{stats:?}");
    }

    #[test]
    fn a_sweep_that_fits_hits_after_the_first_pass() {
        let (specs, accesses) = sweep(4);
        let stats = simulate(
            Box::new(Lru::without_prefetch()),
            &specs,
            &accesses,
            96 * PAGE_SIZE,
            0,
        );
        assert_eq!((stats.misses, stats.hits, stats.evictions), (24, 72, 0));
    }

    #[test]
    fn a_sweep_that_fits_scores_only_hits_after_one_warmup_sweep() {
        let (specs, accesses) = sweep(4);
        let stats = simulate(
            Box::new(Lru::without_prefetch()),
            &specs,
            &accesses,
            96 * PAGE_SIZE,
            24,
        );
        assert_eq!((stats.hits, stats.misses, stats.bytes_read), (72, 0, 0));
    }

    #[test]
    fn bytes_read_counts_every_warmed_page_and_splits_out_prefetches() {
        let (specs, accesses) = sweep(6);
        let plain = simulate(
            Box::new(Lru::without_prefetch()),
            &specs,
            &accesses,
            BUDGET,
            0,
        );
        // Every access misses and reads its tensor's 4 pages.
        assert_eq!(plain.bytes_read, 24 * 6 * 4 * PAGE_SIZE);
        assert_eq!(plain.prefetch_bytes, 0);

        let block = simulate(Box::new(Lru::new()), &specs, &accesses, BUDGET, 0);
        // Each block's miss warms 4 pages and its two prefetches warm 8.
        assert_eq!(block.bytes_read, 8 * 6 * 12 * PAGE_SIZE);
        assert_eq!(block.prefetch_bytes, 8 * 6 * 8 * PAGE_SIZE);
    }

    #[test]
    fn warmup_accesses_are_replayed_but_not_scored() {
        let (specs, accesses) = sweep(6);
        let scored = simulate(
            Box::new(Lru::without_prefetch()),
            &specs,
            &accesses,
            BUDGET,
            48,
        );
        assert_eq!(scored.misses, 24 * 4);
        assert_eq!(scored.bytes_read, 24 * 4 * 4 * PAGE_SIZE);
    }

    #[test]
    fn simulate_is_deterministic() {
        let (specs, accesses) = sweep(5);
        let run = || simulate(Box::new(Lru::new()), &specs, &accesses, BUDGET, 0);
        assert_eq!(run(), run());
    }

    #[test]
    fn lru_evicts_the_least_recently_used() {
        let specs = TensorSpec::packed([(1, None), (1, None), (1, None)]);
        let accesses = [0, 1, 0, 2, 1].map(TensorId);
        // Room for two. Access 2 evicts tensor 1 (older than 0), so the final access to 1 misses.
        let stats = simulate(
            Box::new(Lru::without_prefetch()),
            &specs,
            &accesses,
            2 * PAGE_SIZE,
            0,
        );
        assert_eq!((stats.hits, stats.misses, stats.evictions), (1, 4, 2));
    }

    #[test]
    fn an_oversized_tensor_counts_as_a_rejected_miss() {
        let specs = TensorSpec::packed([(1, None), (9, None)]);
        let accesses = [0, 1, 0].map(TensorId);
        let stats = simulate(Box::new(Lru::new()), &specs, &accesses, 2 * PAGE_SIZE, 0);
        assert_eq!((stats.hits, stats.misses, stats.rejected), (1, 2, 1));
    }
}
