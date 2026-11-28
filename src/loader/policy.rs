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

/// Predicts each tensor's next use from its last reuse interval and evicts the one expected
/// furthest away. On a cyclic sweep every interval is one sweep, so it evicts the most recently
/// used tensor, as MRU does. A tensor overdue by more than `DEAD_AFTER` intervals is treated as
/// dead and goes first, so the policy gives up a model that is no longer in use.
///
/// Time is the policy's own count of demand accesses, never `at`: in the loader `at` is wall
/// time, which includes reads and pauses, and would make the predicted order depend on I/O speed.
#[derive(Debug, Default)]
pub struct ReuseInterval {
    /// Demand accesses seen so far.
    now: u64,
    /// By tensor index. `None` until the first access.
    seen: Vec<Option<Seen>>,
}

#[derive(Debug)]
struct Seen {
    /// Value of `now` at the tensor's last access.
    last: u64,
    /// Accesses between the tensor's last two accesses. `None` after one access.
    interval: Option<u64>,
}

/// How far a tensor's next access is predicted to be, in accesses.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum NextUse {
    Expected(u64),
    /// Never reused, or overdue by more than `DEAD_AFTER` intervals.
    Unknown,
}

/// A tensor this many intervals overdue is treated as dead until it is accessed again. Fixed
/// before the first probe run, and not tuned since.
const DEAD_AFTER: u64 = 2;

impl ReuseInterval {
    pub fn new() -> Self {
        Self::default()
    }

    fn seen(&self, id: TensorId) -> Option<&Seen> {
        self.seen.get(id.0 as usize)?.as_ref()
    }

    fn next_use(&self, id: TensorId) -> NextUse {
        let Some(&Seen {
            last,
            interval: Some(interval),
        }) = self.seen(id)
        else {
            return NextUse::Unknown;
        };
        if self.now - last > DEAD_AFTER * interval {
            NextUse::Unknown
        } else {
            NextUse::Expected((last + interval).max(self.now))
        }
    }
}

impl ResidencyPolicy for ReuseInterval {
    fn on_access(&mut self, id: TensorId, _hit: bool, _at: Duration) {
        self.now += 1;
        let i = id.0 as usize;
        if self.seen.len() <= i {
            self.seen.resize_with(i + 1, || None);
        }
        let interval = self.seen[i].as_ref().map(|s| self.now - s.last);
        self.seen[i] = Some(Seen {
            last: self.now,
            interval,
        });
    }

    fn on_evict(&mut self, _id: TensorId) {}

    /// The largest `(next use, last use, id)`: ties go to the most recently used tensor.
    fn choose_victim(&mut self, view: &ResidencyView<'_>) -> Option<TensorId> {
        view.evictable().max_by_key(|&id| {
            let last = self.seen(id).map_or(0, |s| s.last);
            (self.next_use(id), last, id)
        })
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
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::bench::prefetch::fixtures;
    use crate::bench::prefetch::oracle::{Belady, Mru};
    use crate::bench::prefetch::workload::{Workload, generate};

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

    /// Replays `accesses` pinning one tensor at a time, with `at(i)` as access `i`'s timestamp,
    /// and returns every victim the policy picked.
    fn victims_with(at: impl Fn(usize) -> Duration) -> Vec<Option<TensorId>> {
        struct Recorder(ReuseInterval, Arc<Mutex<Vec<Option<TensorId>>>>);
        impl ResidencyPolicy for Recorder {
            fn on_access(&mut self, id: TensorId, hit: bool, at: Duration) {
                self.0.on_access(id, hit, at);
            }
            fn on_evict(&mut self, id: TensorId) {
                self.0.on_evict(id);
            }
            fn choose_victim(&mut self, view: &ResidencyView<'_>) -> Option<TensorId> {
                let victim = self.0.choose_victim(view);
                self.1.lock().unwrap().push(victim);
                victim
            }
        }
        let (specs, mut accesses) = sweep(3);
        // A second set, so tensors go dead part-way through.
        accesses.extend((0..8).cycle().take(40).map(|i| TensorId(i * 3)));
        let log = Arc::default();
        let mut ledger = Residency::new(
            &specs,
            BUDGET,
            Box::new(Recorder(ReuseInterval::new(), Arc::clone(&log))),
        );
        for (i, &id) in accesses.iter().enumerate() {
            let at = at(i);
            if let Ok(Access::Warm(_)) = ledger.admit(id, Intent::Pin, at) {
                ledger.warmed(id, at);
            }
            ledger.unpin(id, at);
        }
        log.lock().unwrap().clone()
    }

    #[test]
    fn reuse_interval_is_within_two_points_of_belady_on_a_cyclic_sweep() {
        let (specs, accesses) = sweep(20);
        let run = |policy: Box<dyn ResidencyPolicy>| {
            simulate(policy, &specs, &accesses, BUDGET, 48).hit_rate()
        };
        let reuse = run(Box::new(ReuseInterval::new()));
        let belady = run(Box::new(Belady::new(&accesses, specs.len())));
        let lru = run(Box::new(Lru::without_prefetch()));
        assert!(reuse > 0.3 && lru == 0.0, "{reuse} vs lru {lru}");
        assert!(belady - reuse <= 0.02, "{reuse} vs belady {belady}");
    }

    #[test]
    fn reuse_interval_hits_after_the_working_set_changes_where_mru_never_does() {
        let (_, a) = sweep(8);
        // Set B is disjoint from set A: the same tensors shifted past it.
        let specs = TensorSpec::packed((0..48).map(|i| (4, Some(i / 3))));
        let b: Vec<TensorId> = a.iter().map(|id| TensorId(id.0 + 24)).collect();
        let accesses: Vec<TensorId> = a.iter().chain(&b).copied().collect();
        let run = |policy: Box<dyn ResidencyPolicy>| {
            simulate(policy, &specs, &accesses, BUDGET, a.len()).hits
        };
        assert_eq!(run(Box::<Mru>::default()), 0);
        assert!(run(Box::new(ReuseInterval::new())) > 0);
    }

    #[test]
    fn reuse_interval_picks_the_same_victims_whatever_the_timestamps() {
        let by_index = victims_with(|i| Duration::from_nanos(i as u64));
        let irregular = victims_with(|i| Duration::from_millis(((i * i * 7919) % 10_007) as u64));
        assert!(by_index.len() > 20, "{} victims", by_index.len());
        assert_eq!(by_index, irregular);
    }

    /// Hit rates of the predictor with eviction only, on `qmd` seed 11 at 25%, 50% and 75% of the
    /// working set, scored after the first quarter. The design's probe printed 0.258, 0.683 and
    /// 0.971 on the block order inferred before the recorded one (#37).
    #[test]
    fn reuse_interval_keeps_its_qmd_hit_rates() {
        let trace = generate(&fixtures(), Workload::Qmd, 11);
        let warmup = trace.sweep_starts[trace
            .sweep_starts
            .partition_point(|&s| s < trace.accesses.len() / 4)];
        for (pct, want) in [(25, 0.260), (50, 0.685), (75, 0.971)] {
            let stats = simulate(
                Box::new(ReuseInterval::new()),
                &trace.specs,
                &trace.accesses,
                trace.working_set * pct / 100,
                warmup,
            );
            assert!(
                (stats.hit_rate() - want).abs() < 0.0015,
                "{pct}%: {} vs {want}",
                stats.hit_rate()
            );
        }
    }
}
