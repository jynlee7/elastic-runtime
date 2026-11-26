use std::collections::BTreeSet;

use super::*;
use crate::loader::policy::Lru;
use crate::loader::trace::TraceSink;

const P: u64 = PAGE_SIZE;
const T0: Duration = Duration::ZERO;

fn id(i: u32) -> TensorId {
    TensorId(i)
}

fn run(start: u64, len: u64) -> PageRun {
    PageRun { start, len }
}

fn ledger(specs: &[TensorSpec], budget_pages: u64) -> Residency {
    Residency::new(specs, budget_pages * P, Box::new(Lru::without_prefetch()))
}

/// Admit with a pin and finish the read.
fn get(r: &mut Residency, t: u32) -> Admission {
    let Ok(Access::Warm(adm)) = r.admit(id(t), Intent::Pin, T0) else {
        panic!("{t} was not cold")
    };
    assert!(r.warmed(id(t), T0).is_empty());
    adm
}

fn prefetch(r: &mut Residency, t: u32) -> Option<Admission> {
    match r.admit(id(t), Intent::Prefetch, T0).unwrap() {
        Access::Warm(adm) => {
            r.warmed(id(t), T0);
            Some(adm)
        }
        Access::Skip => None,
        other => panic!("unexpected {other:?}"),
    }
}

fn charged(r: &Residency) -> u64 {
    r.usage().charged / P
}

#[test]
fn adjacent_tensors_share_a_boundary_page_charged_once() {
    // A covers pages 0..2, B covers 1..3 (they meet inside page 1).
    let specs = [
        TensorSpec::from_byte_range(0..20_000, None),
        TensorSpec::from_byte_range(20_000..40_000, None),
    ];
    assert_eq!(
        (specs[0].pages.clone(), specs[1].pages.clone()),
        (0..2, 1..3)
    );
    let mut r = ledger(&specs, 10);

    get(&mut r, 0);
    get(&mut r, 1);
    assert_eq!(charged(&r), 3, "page 1 is charged once");

    // Evicting A must not invalidate the page B still needs.
    r.unpin(id(0), T0);
    r.unpin(id(1), T0);
    assert_eq!(r.set_budget(2 * P, T0).invalidate, [run(0, 1)]);
    // Now B goes: its whole span is freed, including the shared page.
    assert_eq!(r.set_budget(0, T0).invalidate, [run(1, 2)]);
}

#[test]
fn a_page_is_invalidated_only_when_its_last_tensor_leaves() {
    let specs = [
        TensorSpec::from_byte_range(0..20_000, None),
        TensorSpec::from_byte_range(20_000..40_000, None),
    ];
    let mut r = ledger(&specs, 10);
    prefetch(&mut r, 0);
    prefetch(&mut r, 1);
    let resize = r.set_budget(0, T0);
    assert_eq!(
        resize.invalidate,
        [run(0, 3)],
        "one merged run, page 1 once"
    );
    assert_eq!(resize.charged_after, 0);
}

#[test]
fn more_than_255_tensors_can_share_one_page() {
    // 512 tensors of 32 bytes: the most that fit in a 16 KiB page.
    let specs: Vec<_> = (0..512u64)
        .map(|i| TensorSpec::from_byte_range(i * 32..i * 32 + 32, None))
        .collect();
    assert!(specs.iter().all(|s| s.pages == (0..1)));
    let mut r = ledger(&specs, 1);
    for t in 0..512 {
        get(&mut r, t);
    }
    assert_eq!(charged(&r), 1);
    assert_eq!(r.set_budget(0, T0).still_pinned, P);
    for t in 0..511 {
        assert!(
            r.unpin(id(t), T0).is_empty(),
            "tensor {t} shares the page with 511 others"
        );
    }
    assert_eq!(r.unpin(id(511), T0), [run(0, 1)]);
    assert_eq!(charged(&r), 0);
}

#[test]
fn a_second_get_of_a_warming_tensor_waits_instead_of_reading_again() {
    let specs = TensorSpec::packed([(4, None)]);
    let mut r = ledger(&specs, 10);
    let Ok(Access::Warm(adm)) = r.admit(id(0), Intent::Pin, T0) else {
        panic!()
    };
    assert_eq!(adm.warm, run(0, 4));
    assert_eq!(r.state(id(0)), TensorState::Warming { pin: true });

    assert_eq!(r.admit(id(0), Intent::Pin, T0), Ok(Access::Wait));
    assert_eq!(r.admit(id(0), Intent::Prefetch, T0), Ok(Access::Skip));
    assert_eq!(charged(&r), 4, "the waiter charged nothing");

    r.warmed(id(0), T0);
    assert_eq!(
        r.admit(id(0), Intent::Pin, T0),
        Ok(Access::Hit { rewarm: vec![] })
    );
    assert_eq!(r.state(id(0)), TensorState::Resident { pins: 2 });
}

#[test]
fn a_tensor_larger_than_the_budget_is_too_large() {
    let specs = TensorSpec::packed([(10, None)]);
    let mut r = ledger(&specs, 5);
    assert_eq!(
        r.admit(id(0), Intent::Pin, T0),
        Err(AdmitError::TooLarge {
            tensor: id(0),
            len: 10 * P,
            budget: 5 * P
        })
    );
    assert_eq!(r.state(id(0)), TensorState::Cold);
    assert_eq!(r.admit(id(0), Intent::Prefetch, T0), Ok(Access::Skip));
}

#[test]
fn pins_block_admission_without_changing_anything() {
    let specs = TensorSpec::packed([(6, None), (6, None), (2, None)]);
    let mut r = ledger(&specs, 10);
    get(&mut r, 0);
    get(&mut r, 2); // unpinned later, to show it is not evicted on the failed admit
    r.unpin(id(2), T0);
    assert_eq!(
        r.admit(id(1), Intent::Pin, T0),
        Err(AdmitError::Pinned {
            need: 6 * P,
            pinned: 6 * P,
            budget: 10 * P
        })
    );
    assert_eq!(r.state(id(1)), TensorState::Cold);
    assert_eq!(
        r.state(id(2)),
        TensorState::Resident { pins: 0 },
        "no partial eviction on failure"
    );
    assert_eq!(charged(&r), 8);
}

#[test]
fn a_pinned_tensor_is_never_the_victim() {
    let specs = TensorSpec::packed([(4, None), (4, None), (4, None)]);
    let mut r = ledger(&specs, 8);
    get(&mut r, 0); // oldest, and pinned
    get(&mut r, 1);
    r.unpin(id(1), T0);
    let adm = get(&mut r, 2);
    assert_eq!(
        adm.evict,
        [run(4, 4)],
        "tensor 1 went, not the older pinned tensor 0"
    );
    assert_eq!(r.state(id(0)), TensorState::Resident { pins: 1 });
}

struct Stubborn;
impl ResidencyPolicy for Stubborn {
    fn on_access(&mut self, _: TensorId, _: bool, _: Duration) {}
    fn on_evict(&mut self, _: TensorId) {}
    fn choose_victim(&mut self, _: &ResidencyView<'_>) -> Option<TensorId> {
        Some(id(0)) // always names the pinned tensor
    }
}

#[test]
fn a_policy_that_names_a_pinned_victim_is_overridden() {
    let specs = TensorSpec::packed([(4, None), (4, None), (4, None)]);
    let mut r = Residency::new(&specs, 8 * P, Box::new(Stubborn));
    get(&mut r, 0);
    get(&mut r, 1);
    r.unpin(id(1), T0);
    let adm = get(&mut r, 2);
    assert_eq!(adm.evict, [run(4, 4)]);
    assert_eq!(r.state(id(0)), TensorState::Resident { pins: 1 });
}

#[test]
fn shrinking_below_pinned_bytes_overshoots_by_pinned_only_then_evicts_on_unpin() {
    let specs = TensorSpec::packed([(4, None), (4, None)]);
    let mut r = ledger(&specs, 10);
    get(&mut r, 0); // pinned
    get(&mut r, 1);
    r.unpin(id(1), T0);

    let resize = r.set_budget(2 * P, T0);
    assert_eq!(
        resize.invalidate,
        [run(4, 4)],
        "the unpinned tensor goes at once"
    );
    assert_eq!(resize.charged_after, 4 * P);
    assert_eq!(resize.still_pinned, 2 * P);
    assert_eq!(
        r.usage(),
        Usage {
            budget: 2 * P,
            charged: 4 * P,
            pinned: 4 * P
        }
    );

    // New cold gets are refused rather than overshooting further.
    assert!(matches!(
        r.admit(id(1), Intent::Pin, T0),
        Err(AdmitError::TooLarge { .. })
    ));

    assert_eq!(r.unpin(id(0), T0), [run(0, 4)]);
    assert_eq!(r.state(id(0)), TensorState::Cold);
    assert_eq!(r.usage().charged, 0);
}

#[test]
fn a_shrink_during_a_read_leaves_the_warming_tensor_charged_until_it_finishes() {
    let specs = TensorSpec::packed([(4, None), (4, None)]);
    let mut r = ledger(&specs, 10);

    // A prefetch in flight: not pinned, so it is evicted the moment it is warmed.
    let Ok(Access::Warm(_)) = r.admit(id(0), Intent::Prefetch, T0) else {
        panic!()
    };
    // A get in flight: stays, pinned.
    let Ok(Access::Warm(_)) = r.admit(id(1), Intent::Pin, T0) else {
        panic!()
    };

    let resize = r.set_budget(P, T0);
    assert!(
        resize.invalidate.is_empty(),
        "nothing is invalidated mid-read"
    );
    assert_eq!((resize.charged_after, resize.still_pinned), (8 * P, 7 * P));
    assert_eq!(r.usage().pinned, 8 * P, "warming counts as held");

    assert_eq!(
        r.warmed(id(0), T0),
        [run(0, 4)],
        "evicted as soon as the read lands"
    );
    assert_eq!(r.state(id(0)), TensorState::Cold);
    assert!(r.warmed(id(1), T0).is_empty(), "the get keeps its pin");
    assert_eq!(r.state(id(1)), TensorState::Resident { pins: 1 });
    assert_eq!(r.unpin(id(1), T0), [run(4, 4)]);
    assert_eq!(charged(&r), 0);
}

#[test]
fn a_failed_read_uncharges_and_keeps_pages_other_tensors_hold() {
    let specs = [
        TensorSpec::from_byte_range(0..20_000, None),
        TensorSpec::from_byte_range(20_000..40_000, None),
    ];
    let mut r = ledger(&specs, 10);
    get(&mut r, 0);
    let Ok(Access::Warm(_)) = r.admit(id(1), Intent::Pin, T0) else {
        panic!()
    };
    assert_eq!(charged(&r), 3);
    assert_eq!(r.warm_failed(id(1), T0), [run(2, 1)], "page 1 is still A's");
    assert_eq!(r.state(id(1)), TensorState::Cold);
    assert_eq!(
        r.usage(),
        Usage {
            budget: 10 * P,
            charged: 2 * P,
            pinned: 2 * P
        }
    );
}

#[test]
fn growing_the_budget_changes_nothing_else() {
    let specs = TensorSpec::packed([(4, None)]);
    let mut r = ledger(&specs, 4);
    get(&mut r, 0);
    let resize = r.set_budget(100 * P, T0);
    assert_eq!(
        resize,
        Resize {
            invalidate: vec![],
            charged_after: 4 * P,
            still_pinned: 0
        }
    );
}

#[test]
fn prefetch_skips_what_is_oversized_or_already_resident() {
    let specs = TensorSpec::packed([(4, None), (4, None), (9, None)]);
    let mut r = ledger(&specs, 8);
    get(&mut r, 0);
    assert!(prefetch(&mut r, 1).is_some());
    r.unpin(id(0), T0);
    assert!(prefetch(&mut r, 2).is_none(), "bigger than the budget");
    assert!(prefetch(&mut r, 0).is_none());
}

#[test]
fn stolen_pages_are_returned_once_on_the_next_hit() {
    let specs = TensorSpec::packed([(8, None)]);
    let mut r = ledger(&specs, 8);
    get(&mut r, 0);
    r.unpin(id(0), T0);
    r.stolen(id(0), run(2, 2), T0);
    r.stolen(id(0), run(4, 1), T0);
    r.stolen(id(0), run(7, 5), T0); // clamped to the span
    assert_eq!(charged(&r), 8, "still charged");
    assert_eq!(
        r.admit(id(0), Intent::Pin, T0),
        Ok(Access::Hit {
            rewarm: vec![run(2, 3), run(7, 1)]
        })
    );
    assert_eq!(
        r.admit(id(0), Intent::Pin, T0),
        Ok(Access::Hit { rewarm: vec![] })
    );
}

#[test]
fn stolen_runs_records_the_same_gaps_as_one_call_per_run() {
    // Unsorted, overlapping and out-of-span runs, recorded in one batch, merge to the same
    // rewarm as the one-at-a-time calls above.
    let specs = TensorSpec::packed([(8, None)]);
    let mut r = ledger(&specs, 8);
    get(&mut r, 0);
    r.unpin(id(0), T0);
    r.stolen_runs(id(0), [run(7, 5), run(4, 1), run(2, 2), run(3, 1)], T0);
    assert_eq!(
        r.admit(id(0), Intent::Pin, T0),
        Ok(Access::Hit {
            rewarm: vec![run(2, 3), run(7, 1)]
        })
    );
}

#[test]
fn a_stolen_run_wholly_outside_the_span_is_ignored() {
    let specs = TensorSpec::packed([(8, None)]);
    let mut r = ledger(&specs, 8);
    get(&mut r, 0);
    r.unpin(id(0), T0);
    r.stolen_runs(id(0), [run(9, 1), run(20, 3)], T0);
    r.stolen(id(0), run(9, 1), T0);
    assert_eq!(
        r.admit(id(0), Intent::Pin, T0),
        Ok(Access::Hit { rewarm: vec![] })
    );
}

#[test]
fn stolen_is_ignored_for_tensors_that_are_not_resident() {
    let specs = TensorSpec::packed([(4, None)]);
    let mut r = ledger(&specs, 8);
    r.stolen(id(0), run(0, 4), T0);
    get(&mut r, 0);
    assert_eq!(
        r.admit(id(0), Intent::Pin, T0),
        Ok(Access::Hit { rewarm: vec![] })
    );
}

#[test]
fn eviction_forgets_stolen_pages() {
    let specs = TensorSpec::packed([(4, None)]);
    let mut r = ledger(&specs, 8);
    get(&mut r, 0);
    r.unpin(id(0), T0);
    r.stolen(id(0), run(0, 1), T0);
    r.set_budget(0, T0);
    r.set_budget(8 * P, T0);
    get(&mut r, 0);
    assert_eq!(
        r.admit(id(0), Intent::Pin, T0),
        Ok(Access::Hit { rewarm: vec![] })
    );
}

#[test]
fn trace_records_what_the_ledger_did() {
    use crate::loader::trace::TraceKind::*;
    let specs = TensorSpec::packed([(4, None), (4, None)]);
    let mut r = ledger(&specs, 4);
    r.record(TraceSink::new());
    get(&mut r, 0);
    r.unpin(id(0), T0);
    r.admit(id(0), Intent::Pin, T0).unwrap();
    r.unpin(id(0), T0);
    r.stolen(id(0), run(0, 1), T0);
    get(&mut r, 1);
    let kinds: Vec<_> = r
        .take_trace()
        .unwrap()
        .events()
        .iter()
        .map(|e| (e.tensor.0, e.kind))
        .collect();
    assert_eq!(
        kinds,
        [(0, Miss), (0, Hit), (0, Stolen), (1, Miss), (0, Evict)]
    );
}

#[test]
fn the_view_offers_the_rest_of_a_group_and_only_unpinned_resident_victims() {
    let specs = TensorSpec::packed([(1, Some(7)), (1, None), (1, Some(7)), (1, Some(8))]);
    let mut r = ledger(&specs, 10);
    get(&mut r, 0);
    get(&mut r, 2);
    r.unpin(id(2), T0);
    let view = r.view();
    assert_eq!(view.group_members(id(0)), [id(0), id(2)]);
    assert!(view.group_members(id(1)).is_empty());
    assert_eq!(view.evictable().collect::<Vec<_>>(), [id(2)]);
}

// Property test: seeded random operations, invariants re-derived from scratch after every step.

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Per-page ref counts, recomputed from tensor states alone.
fn page_refs(r: &Residency, total: usize) -> Vec<u32> {
    let mut refs = vec![0; total];
    for i in 0..r.view().len() as u32 {
        if r.state(id(i)) != TensorState::Cold {
            for p in r.view().span(id(i)) {
                refs[p as usize] += 1;
            }
        }
    }
    refs
}

fn is_held(state: TensorState) -> bool {
    matches!(
        state,
        TensorState::Warming { .. } | TensorState::Resident { pins: 1.. }
    )
}

fn held_pages(r: &Residency, total: usize) -> u64 {
    let mut held = vec![false; total];
    for i in 0..r.view().len() as u32 {
        if is_held(r.state(id(i))) {
            for p in r.view().span(id(i)) {
                held[p as usize] = true;
            }
        }
    }
    held.into_iter().filter(|&h| h).count() as u64
}

fn pages_of(runs: &[PageRun]) -> BTreeSet<u64> {
    runs.iter().flat_map(|r| r.start..r.end()).collect()
}

#[derive(Default)]
struct Coverage {
    shared_pages_evicted_partially: u64,
    overshoots: u64,
    too_large: u64,
    pinned_errors: u64,
    waits: u64,
    prefetch_skips: u64,
    prefetch_warms: u64,
    evictions: u64,
    warm_failures: u64,
}

struct Harness {
    r: Residency,
    total: usize,
    rng: Rng,
    guards: Vec<TensorId>,
    inflight: Vec<TensorId>,
    max_budget: u64,
    cov: Coverage,
}

/// Which tensor an operation was allowed to take from `Warming` to `Cold`.
enum Op {
    Other,
    WarmFailed(TensorId),
    /// The last pin dropped, so the tensor may be evicted at once.
    Unpinned(TensorId),
    /// A read finished without a pin, so the tensor may be evicted at once.
    WarmedUnpinned(TensorId),
}

impl Harness {
    fn new(seed: u64) -> Self {
        let mut rng = Rng(seed);
        let mut off = 0u64;
        let specs: Vec<_> = (0..40u32)
            .map(|i| {
                let len = match rng.below(4) {
                    0 => 32 * (1 + rng.below(64)),
                    1 => 32 * (1 + rng.below(1024)),
                    2 => 32 * (1 + rng.below(3000)),
                    _ => 32 * (1 + rng.below(9000)),
                };
                let spec = TensorSpec::from_byte_range(off..off + len, (i < 36).then_some(i / 4));
                off += len;
                spec
            })
            .collect();
        let total = specs.last().unwrap().pages.end as usize;
        let max_budget = total as u64 * P * 6 / 5;
        let budget = max_budget / 2;
        let policy = Box::new(Lru::new());
        Self {
            r: Residency::new(&specs, budget, policy),
            total,
            rng,
            guards: Vec::new(),
            inflight: Vec::new(),
            max_budget,
            cov: Coverage::default(),
        }
    }

    fn step(&mut self, n: u64) {
        let at = Duration::from_nanos(n);
        let before_refs = page_refs(&self.r, self.total);
        let before: Vec<_> = (0..self.r.view().len() as u32)
            .map(|i| self.r.state(id(i)))
            .collect();
        let t = id(self.rng.below(self.r.view().len() as u64) as u32);
        let mut op = Op::Other;

        let invalidated: Vec<PageRun> = match self.rng.below(100) {
            0..35 => self.get(t, at),
            35..60 if !self.guards.is_empty() => {
                let g = self
                    .guards
                    .swap_remove(self.rng.below(self.guards.len() as u64) as usize);
                op = Op::Unpinned(g);
                self.r.unpin(g, at)
            }
            35..60 => Vec::new(),
            60..72 => self.prefetch(t, at),
            72..88 if !self.inflight.is_empty() => {
                let t = self
                    .inflight
                    .swap_remove(self.rng.below(self.inflight.len() as u64) as usize);
                let TensorState::Warming { pin } = self.r.state(t) else {
                    panic!("in flight but not warming")
                };
                if self.rng.below(10) == 0 {
                    op = Op::WarmFailed(t);
                    self.cov.warm_failures += 1;
                    self.r.warm_failed(t, at)
                } else {
                    if pin {
                        self.guards.push(t);
                    } else {
                        op = Op::WarmedUnpinned(t);
                    }
                    self.r.warmed(t, at)
                }
            }
            88..96 => {
                let new = match self.rng.below(4) {
                    0 => self.rng.below(self.max_budget / 8 + 1),
                    1 => self.max_budget,
                    _ => self.rng.below(self.max_budget + 1),
                };
                let resize = self.r.set_budget(new, at);
                assert_eq!(self.r.usage().budget, new / P * P);
                assert_eq!(resize.charged_after, self.r.usage().charged);
                assert_eq!(
                    resize.still_pinned,
                    self.r.usage().charged.saturating_sub(new / P * P)
                );
                if resize.still_pinned > 0 {
                    self.cov.overshoots += 1;
                }
                resize.invalidate
            }
            _ => {
                let span = self.r.view().span(t);
                let start = span.start + self.rng.below(span.end - span.start + 1);
                self.r.stolen(t, run(start, 1 + self.rng.below(3)), at);
                Vec::new()
            }
        };

        self.check(&before_refs, &before, &invalidated, op);
    }

    fn get(&mut self, t: TensorId, at: Duration) -> Vec<PageRun> {
        match self.r.admit(t, Intent::Pin, at) {
            Ok(Access::Hit { rewarm }) => {
                let span = self.r.view().span(t);
                assert!(
                    rewarm
                        .iter()
                        .all(|w| span.start <= w.start && w.end() <= span.end)
                );
                self.guards.push(t);
                Vec::new()
            }
            Ok(Access::Wait) => {
                assert!(self.inflight.contains(&t));
                self.cov.waits += 1;
                Vec::new()
            }
            Ok(Access::Warm(adm)) => {
                assert_eq!(adm.warm, self.r.view().span(t).into());
                self.inflight.push(t);
                adm.evict
            }
            Ok(Access::Skip) => panic!("a pin is never skipped"),
            Err(AdmitError::TooLarge { len, budget, .. }) => {
                assert!(len > budget);
                self.cov.too_large += 1;
                Vec::new()
            }
            Err(AdmitError::Pinned {
                need,
                pinned,
                budget,
            }) => {
                assert!(need + pinned > budget);
                self.cov.pinned_errors += 1;
                Vec::new()
            }
        }
    }

    fn prefetch(&mut self, t: TensorId, at: Duration) -> Vec<PageRun> {
        match self.r.admit(t, Intent::Prefetch, at).unwrap() {
            Access::Warm(adm) => {
                self.cov.prefetch_warms += 1;
                self.inflight.push(t);
                adm.evict
            }
            Access::Skip => {
                self.cov.prefetch_skips += 1;
                Vec::new()
            }
            other => panic!("prefetch gave {other:?}"),
        }
    }

    fn check(
        &mut self,
        before_refs: &[u32],
        before: &[TensorState],
        invalidated: &[PageRun],
        op: Op,
    ) {
        let after_refs = page_refs(&self.r, self.total);
        let usage = self.r.usage();

        // Runs are sorted, disjoint and not touching.
        assert!(
            invalidated
                .windows(2)
                .all(|w| w[0].end() < w[1].start && w[0].len > 0)
        );

        // The ledger's count matches a from-scratch count: a shared page is charged once.
        let charged = after_refs.iter().filter(|&&c| c > 0).count() as u64;
        assert_eq!(usage.charged, charged * P);

        // charged <= budget, except by held (pinned or warming) pages, and then nothing is evictable.
        let held = held_pages(&self.r, self.total);
        assert_eq!(usage.pinned, held * P);
        if usage.charged > usage.budget {
            assert_eq!(
                self.r.view().evictable().next(),
                None,
                "over budget with something evictable"
            );
            assert_eq!(charged, held, "over budget by more than held pages");
        }

        // Invalidated pages are exactly the pages whose count fell to 0.
        let freed: BTreeSet<u64> = (0..self.total as u64)
            .filter(|&p| before_refs[p as usize] > 0 && after_refs[p as usize] == 0)
            .collect();
        assert_eq!(pages_of(invalidated), freed);
        let shared_kept = (0..self.total)
            .filter(|&p| before_refs[p] > 1 && after_refs[p] > 0 && after_refs[p] < before_refs[p])
            .count();
        self.cov.shared_pages_evicted_partially += shared_kept as u64;

        // No pinned or warming tensor is ever dropped, except its own failed read, or its own
        // unpinned read finishing over budget.
        for (i, &was) in before.iter().enumerate() {
            let now = self.r.state(id(i as u32));
            match (was, now) {
                (TensorState::Resident { pins: pins @ 1.. }, TensorState::Cold) => {
                    assert!(
                        pins == 1 && matches!(op, Op::Unpinned(t) if t == id(i as u32)),
                        "pinned tensor {i} evicted"
                    );
                }
                (TensorState::Warming { .. }, TensorState::Cold) => {
                    assert!(
                        matches!(op, Op::WarmFailed(t) | Op::WarmedUnpinned(t) if t == id(i as u32)),
                        "warming tensor {i} evicted"
                    );
                }
                (TensorState::Resident { pins: 0 }, TensorState::Cold) => self.cov.evictions += 1,
                _ => {}
            }
        }

        // The ledger's pins are the harness's guards.
        let mut pins = 0;
        for i in 0..self.r.view().len() as u32 {
            if let TensorState::Resident { pins: p } = self.r.state(id(i)) {
                assert_eq!(
                    p as usize,
                    self.guards.iter().filter(|&&g| g == id(i)).count()
                );
                pins += p as usize;
            }
        }
        assert_eq!(pins, self.guards.len());
    }
}

#[test]
fn random_operations_keep_every_invariant() {
    let mut total = Coverage::default();
    for seed in 1..=8u64 {
        let mut h = Harness::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for n in 0..5_000 {
            h.step(n);
        }
        let c = &h.cov;
        total.shared_pages_evicted_partially += c.shared_pages_evicted_partially;
        total.overshoots += c.overshoots;
        total.too_large += c.too_large;
        total.pinned_errors += c.pinned_errors;
        total.waits += c.waits;
        total.prefetch_skips += c.prefetch_skips;
        total.prefetch_warms += c.prefetch_warms;
        total.evictions += c.evictions;
        total.warm_failures += c.warm_failures;
    }
    // The run must have actually exercised the cases the invariants guard.
    assert!(
        total.shared_pages_evicted_partially > 0,
        "no shared page was ever kept by a survivor"
    );
    assert!(
        total.overshoots > 0,
        "no shrink ever left pinned or warming bytes over budget"
    );
    assert!(total.too_large > 0 && total.pinned_errors > 0 && total.waits > 0);
    assert!(total.prefetch_skips > 0 && total.prefetch_warms > 0);
    assert!(total.evictions > 100 && total.warm_failures > 0);
}
