//! The residency ledger: which tensors are `Cold`, `Warming` or `Resident { pins }`, and which
//! 16 KiB pages of the file they charge against the budget.
//!
//! The ledger is a pure state machine. Each operation changes the ledger and returns what the I/O
//! layer must do about it: page runs to `msync(MS_INVALIDATE)`, or a page run to `pread`. It makes
//! no syscalls and reads no clock; callers pass `at` for the policy and the trace.
//!
//! Invariants, after every operation:
//! - A page is charged once however many tensors cover it (`page_refs`), and a page is returned
//!   for invalidation only when its count reaches 0.
//! - A `Warming` or pinned tensor is never evicted. Its pages are "held".
//! - `charged <= budget`, except after a shrink: then the excess is held pages only, and no
//!   evictable tensor remains. Each held tensor is evicted as soon as it is warmed or unpinned.

use std::collections::BTreeMap;
use std::fmt;
use std::ops::Range;
use std::time::Duration;

use crate::gguf::TensorId;

use super::policy::ResidencyPolicy;
use super::trace::{TraceEvent, TraceKind, TraceSink};

pub const PAGE_SIZE: u64 = 16 * 1024;

/// A run of whole 16 KiB pages, counted from the start of the file.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PageRun {
    pub start: u64,
    pub len: u64,
}

impl PageRun {
    pub fn end(&self) -> u64 {
        self.start + self.len
    }

    /// The byte range of the run. The I/O layer clamps the end to the file length.
    pub fn byte_range(&self) -> Range<u64> {
        self.start * PAGE_SIZE..self.end() * PAGE_SIZE
    }
}

impl From<Range<u64>> for PageRun {
    fn from(r: Range<u64>) -> Self {
        Self {
            start: r.start,
            len: r.end - r.start,
        }
    }
}

/// What the ledger needs to know about a tensor. PR 4 builds these from `ModelIndex`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TensorSpec {
    /// Pages the tensor touches. Neighbours may share a boundary page.
    pub pages: Range<u64>,
    /// The `blk.N` number, for block prefetch. `None` for tensors outside any block.
    pub group: Option<u32>,
}

impl TensorSpec {
    pub fn from_byte_range(bytes: Range<u64>, group: Option<u32>) -> Self {
        let start = bytes.start / PAGE_SIZE;
        let end = if bytes.is_empty() {
            start
        } else {
            bytes.end.div_ceil(PAGE_SIZE)
        };
        Self {
            pages: start..end,
            group,
        }
    }

    /// Back-to-back tensors that share no pages, from `(pages, group)` pairs.
    pub fn packed(items: impl IntoIterator<Item = (u64, Option<u32>)>) -> Vec<Self> {
        let mut next = 0;
        items
            .into_iter()
            .map(|(len, group)| {
                let pages = next..next + len;
                next += len;
                Self { pages, group }
            })
            .collect()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TensorState {
    Cold,
    /// Charged, read in flight outside the lock. `pin` is whether the reader wants a pin on
    /// completion (a `get`) or not (a prefetch).
    Warming {
        pin: bool,
    },
    Resident {
        pins: u32,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Intent {
    /// A `get`: the tensor ends up pinned. Fails if it cannot fit.
    Pin,
    /// A prefetch: no pin. Skipped if it cannot fit. May evict, at the policy's choice.
    Prefetch,
}

#[derive(PartialEq, Eq, Debug)]
pub enum AdmitError {
    /// The tensor alone is bigger than the budget.
    TooLarge {
        tensor: TensorId,
        len: u64,
        budget: u64,
    },
    /// Pinned and warming tensors leave no room for it. Nothing was changed.
    Pinned { need: u64, pinned: u64, budget: u64 },
}

impl fmt::Display for AdmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge {
                tensor,
                len,
                budget,
            } => {
                write!(
                    f,
                    "tensor {} is {len} bytes, over the {budget} byte budget",
                    tensor.0
                )
            }
            Self::Pinned {
                need,
                pinned,
                budget,
            } => {
                write!(
                    f,
                    "need {need} bytes but {pinned} are pinned in a {budget} byte budget"
                )
            }
        }
    }
}

impl std::error::Error for AdmitError {}

/// The I/O a cold admission requires, in order: invalidate `evict`, then `pread` `warm`, then
/// call [`Residency::warmed`] (or [`Residency::warm_failed`]).
#[derive(PartialEq, Eq, Debug)]
pub struct Admission {
    pub evict: Vec<PageRun>,
    pub warm: PageRun,
}

#[derive(PartialEq, Eq, Debug)]
pub enum Access {
    /// Resident. For `Pin`, a pin was taken. `rewarm` lists pages the audit found stolen; the
    /// caller must `pread` them back.
    Hit { rewarm: Vec<PageRun> },
    /// Another reader is warming it. Wait for `warmed`, then call `admit` again.
    Wait,
    /// Charged and `Warming`. The caller owns the read.
    Warm(Admission),
    /// A prefetch that did nothing: already resident or warming, or it does not fit.
    Skip,
}

/// The outcome of a budget change. `invalidate` is for the I/O layer. `still_pinned` is how far
/// `charged` still exceeds the new budget, which is held (pinned or warming) bytes only. Each
/// such tensor is evicted when it unpins or finishes warming.
#[derive(PartialEq, Eq, Debug)]
pub struct Resize {
    pub invalidate: Vec<PageRun>,
    pub charged_after: u64,
    pub still_pinned: u64,
}

/// Byte figures. The budget is rounded down to whole pages. `pinned` counts pinned and warming
/// tensors alike, since neither can be evicted.
#[derive(PartialEq, Eq, Debug)]
pub struct Usage {
    pub budget: u64,
    pub charged: u64,
    pub pinned: u64,
}

struct Slot {
    span: Range<u64>,
    group: Option<u32>,
    state: TensorState,
    /// Charged pages the audit found missing from core, merged. Cleared on eviction.
    stolen: Vec<PageRun>,
}

struct Core {
    budget_pages: u64,
    /// Per page: resident or warming tensors covering it. `u16` because at 32-byte alignment up
    /// to 512 tensors fit in one page.
    page_refs: Vec<u16>,
    /// Per page: warming or pinned tensors covering it.
    hold_refs: Vec<u16>,
    charged_pages: u64,
    held_pages: u64,
    slots: Vec<Slot>,
    groups: BTreeMap<u32, Vec<TensorId>>,
}

fn add(count: &mut u16) {
    *count = count
        .checked_add(1)
        .expect("more than 65535 tensors on one page");
}

fn push_page(runs: &mut Vec<PageRun>, page: u64) {
    match runs.last_mut() {
        Some(last) if last.end() == page => last.len += 1,
        _ => runs.push(PageRun {
            start: page,
            len: 1,
        }),
    }
}

/// Sort and merge overlapping or touching runs.
fn normalize(mut runs: Vec<PageRun>) -> Vec<PageRun> {
    runs.retain(|r| r.len > 0);
    runs.sort_by_key(|r| r.start);
    let mut out: Vec<PageRun> = Vec::with_capacity(runs.len());
    for r in runs {
        match out.last_mut() {
            Some(last) if r.start <= last.end() => last.len = last.len.max(r.end() - last.start),
            _ => out.push(r),
        }
    }
    out
}

impl Core {
    fn slot(&self, id: TensorId) -> &Slot {
        &self.slots[id.index()]
    }

    fn charge(&mut self, id: TensorId) {
        for p in self.slots[id.index()].span.clone() {
            let refs = &mut self.page_refs[p as usize];
            if *refs == 0 {
                self.charged_pages += 1;
            }
            add(refs);
        }
    }

    /// Drops the tensor's refs and returns the pages whose count reached 0.
    fn uncharge(&mut self, id: TensorId) -> Vec<PageRun> {
        let mut freed = Vec::new();
        for p in self.slots[id.index()].span.clone() {
            let refs = &mut self.page_refs[p as usize];
            *refs -= 1;
            if *refs == 0 {
                self.charged_pages -= 1;
                push_page(&mut freed, p);
            }
        }
        freed
    }

    fn hold(&mut self, id: TensorId) {
        for p in self.slots[id.index()].span.clone() {
            let refs = &mut self.hold_refs[p as usize];
            if *refs == 0 {
                self.held_pages += 1;
            }
            add(refs);
        }
    }

    fn release(&mut self, id: TensorId) {
        for p in self.slots[id.index()].span.clone() {
            let refs = &mut self.hold_refs[p as usize];
            *refs -= 1;
            if *refs == 0 {
                self.held_pages -= 1;
            }
        }
    }

    fn is_evictable(&self, id: TensorId) -> bool {
        self.slot(id).state == TensorState::Resident { pins: 0 }
    }

    fn evictable(&self) -> impl Iterator<Item = TensorId> + '_ {
        (0..self.slots.len() as u32)
            .map(TensorId)
            .filter(|&id| self.is_evictable(id))
    }

    /// Pages the tensor would newly charge if every evictable tensor were evicted first.
    fn cost(&self, id: TensorId) -> u64 {
        let span = self.slot(id).span.clone();
        span.filter(|&p| self.hold_refs[p as usize] == 0).count() as u64
    }

    fn check_fits(&self, id: TensorId) -> Result<(), AdmitError> {
        let len = self.slot(id).span.end - self.slot(id).span.start;
        if len > self.budget_pages {
            return Err(AdmitError::TooLarge {
                tensor: id,
                len: len * PAGE_SIZE,
                budget: self.budget_pages * PAGE_SIZE,
            });
        }
        let cost = self.cost(id);
        if self.held_pages + cost > self.budget_pages {
            return Err(AdmitError::Pinned {
                need: cost * PAGE_SIZE,
                pinned: self.held_pages * PAGE_SIZE,
                budget: self.budget_pages * PAGE_SIZE,
            });
        }
        Ok(())
    }
}

/// Read-only view of the ledger for a [`ResidencyPolicy`].
pub struct ResidencyView<'a> {
    core: &'a Core,
}

impl<'a> ResidencyView<'a> {
    pub fn len(&self) -> usize {
        self.core.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.core.slots.is_empty()
    }

    pub fn state(&self, id: TensorId) -> TensorState {
        self.core.slot(id).state
    }

    pub fn span(&self, id: TensorId) -> Range<u64> {
        self.core.slot(id).span.clone()
    }

    pub fn pages(&self, id: TensorId) -> u64 {
        let span = &self.core.slot(id).span;
        span.end - span.start
    }

    pub fn group_of(&self, id: TensorId) -> Option<u32> {
        self.core.slot(id).group
    }

    /// Every tensor in `id`'s group, `id` included, in id order. Empty if it has no group.
    pub fn group_members(&self, id: TensorId) -> &'a [TensorId] {
        self.core
            .slot(id)
            .group
            .and_then(|g| self.core.groups.get(&g))
            .map_or(&[], Vec::as_slice)
    }

    pub fn budget_pages(&self) -> u64 {
        self.core.budget_pages
    }

    pub fn charged_pages(&self) -> u64 {
        self.core.charged_pages
    }

    /// Resident, unpinned tensors, in id order. Only these may be chosen as victims.
    pub fn evictable(&self) -> impl Iterator<Item = TensorId> + 'a {
        self.core.evictable()
    }
}

pub struct Residency {
    core: Core,
    policy: Box<dyn ResidencyPolicy>,
    trace: Option<TraceSink>,
}

impl Residency {
    pub fn new(specs: &[TensorSpec], budget: u64, policy: Box<dyn ResidencyPolicy>) -> Self {
        let total = specs.iter().map(|s| s.pages.end).max().unwrap_or(0) as usize;
        let mut groups: BTreeMap<u32, Vec<TensorId>> = BTreeMap::new();
        let slots = specs
            .iter()
            .enumerate()
            .map(|(i, s)| {
                assert!(
                    s.pages.start <= s.pages.end,
                    "tensor {i} has a reversed page span"
                );
                if let Some(g) = s.group {
                    groups.entry(g).or_default().push(TensorId(i as u32));
                }
                Slot {
                    span: s.pages.clone(),
                    group: s.group,
                    state: TensorState::Cold,
                    stolen: Vec::new(),
                }
            })
            .collect();
        Self {
            core: Core {
                budget_pages: budget / PAGE_SIZE,
                page_refs: vec![0; total],
                hold_refs: vec![0; total],
                charged_pages: 0,
                held_pages: 0,
                slots,
                groups,
            },
            policy,
            trace: None,
        }
    }

    pub fn record(&mut self, sink: TraceSink) -> Option<TraceSink> {
        self.trace.replace(sink)
    }

    pub fn take_trace(&mut self) -> Option<TraceSink> {
        self.trace.take()
    }

    pub fn view(&self) -> ResidencyView<'_> {
        ResidencyView { core: &self.core }
    }

    pub fn state(&self, id: TensorId) -> TensorState {
        self.core.slot(id).state
    }

    pub fn usage(&self) -> Usage {
        Usage {
            budget: self.core.budget_pages * PAGE_SIZE,
            charged: self.core.charged_pages * PAGE_SIZE,
            pinned: self.core.held_pages * PAGE_SIZE,
        }
    }

    /// Tensors the policy wants warmed after an access to `id`. Pass each to
    /// `admit(.., Intent::Prefetch, ..)`.
    pub fn prefetch_candidates(&mut self, id: TensorId) -> Vec<TensorId> {
        let view = ResidencyView { core: &self.core };
        self.policy.prefetch_after(id, &view)
    }

    pub fn admit(
        &mut self,
        id: TensorId,
        intent: Intent,
        at: Duration,
    ) -> Result<Access, AdmitError> {
        match (self.core.slot(id).state, intent) {
            (TensorState::Resident { pins }, Intent::Pin) => {
                self.core.slots[id.index()].state = TensorState::Resident { pins: pins + 1 };
                if pins == 0 {
                    self.core.hold(id);
                }
                self.policy.on_access(id, true, at);
                self.trace(at, id, TraceKind::Hit);
                let rewarm = std::mem::take(&mut self.core.slots[id.index()].stolen);
                Ok(Access::Hit { rewarm })
            }
            (TensorState::Warming { .. }, Intent::Pin) => Ok(Access::Wait),
            (TensorState::Resident { .. } | TensorState::Warming { .. }, Intent::Prefetch) => {
                Ok(Access::Skip)
            }
            (TensorState::Cold, _) => match (self.core.check_fits(id), intent) {
                (Err(_), Intent::Prefetch) => Ok(Access::Skip),
                (Err(e), Intent::Pin) => Err(e),
                (Ok(()), _) => Ok(self.admit_cold(id, intent, at)),
            },
        }
    }

    fn admit_cold(&mut self, id: TensorId, intent: Intent, at: Duration) -> Access {
        match intent {
            Intent::Pin => {
                self.policy.on_access(id, false, at);
                self.trace(at, id, TraceKind::Miss);
            }
            Intent::Prefetch => self.trace(at, id, TraceKind::Prefetch),
        }
        // Charge the new tensor before evicting, so a page it shares with a victim stays charged
        // and is not invalidated only to be read again.
        self.core.charge(id);
        self.core.hold(id);
        self.core.slots[id.index()].state = TensorState::Warming {
            pin: intent == Intent::Pin,
        };
        let evict = self.enforce(at);
        let span = self.core.slot(id).span.clone();
        Access::Warm(Admission {
            evict,
            warm: span.into(),
        })
    }

    /// The read finished. Returns runs to invalidate if a shrink during the read left `charged`
    /// over budget.
    pub fn warmed(&mut self, id: TensorId, at: Duration) -> Vec<PageRun> {
        let TensorState::Warming { pin } = self.core.slot(id).state else {
            panic!("warmed({}) on a tensor that is not warming", id.0);
        };
        self.core.slots[id.index()].state = TensorState::Resident {
            pins: u32::from(pin),
        };
        if !pin {
            self.core.release(id);
        }
        self.enforce(at)
    }

    /// The read failed. Uncharges the tensor and returns its pages to invalidate.
    pub fn warm_failed(&mut self, id: TensorId, at: Duration) -> Vec<PageRun> {
        assert!(
            matches!(self.core.slot(id).state, TensorState::Warming { .. }),
            "warm_failed({}) on a tensor that is not warming",
            id.0
        );
        self.core.release(id);
        self.core.slots[id.index()].state = TensorState::Cold;
        let mut freed = self.core.uncharge(id);
        freed.extend(self.enforce(at));
        normalize(freed)
    }

    /// Drops one pin. Returns runs to invalidate if the tensor is now evictable and the ledger is
    /// over budget.
    pub fn unpin(&mut self, id: TensorId, at: Duration) -> Vec<PageRun> {
        let TensorState::Resident { pins: pins @ 1.. } = self.core.slot(id).state else {
            panic!("unpin({}) on a tensor that is not pinned", id.0);
        };
        self.core.slots[id.index()].state = TensorState::Resident { pins: pins - 1 };
        if pins == 1 {
            self.core.release(id);
        }
        self.enforce(at)
    }

    /// Sets the budget, rounded down to whole pages. Growing only raises the number.
    pub fn set_budget(&mut self, budget: u64, at: Duration) -> Resize {
        self.core.budget_pages = budget / PAGE_SIZE;
        let invalidate = self.enforce(at);
        Resize {
            invalidate,
            charged_after: self.core.charged_pages * PAGE_SIZE,
            still_pinned: self
                .core
                .charged_pages
                .saturating_sub(self.core.budget_pages)
                * PAGE_SIZE,
        }
    }

    /// `run` is missing from core although the tensor is charged: an audit found it, or a rewarm
    /// failed to read it back. The ledger keeps charging it. The next pinning `admit` returns the
    /// gap as `rewarm`.
    pub fn stolen(&mut self, id: TensorId, run: PageRun, at: Duration) {
        self.stolen_runs(id, [run], at);
    }

    /// Records several stolen runs of one tensor at once: each is clipped to the tensor's span,
    /// and the tensor's list is merged once, not once per run, so many small gaps cost one sort
    /// under the caller's lock.
    pub fn stolen_runs(
        &mut self,
        id: TensorId,
        runs: impl IntoIterator<Item = PageRun>,
        at: Duration,
    ) {
        let slot = &mut self.core.slots[id.index()];
        if !matches!(slot.state, TensorState::Resident { .. }) {
            return;
        }
        let span = slot.span.clone();
        let before = slot.stolen.len();
        slot.stolen.extend(runs.into_iter().filter_map(|run| {
            let start = run.start.max(span.start);
            let end = run.end().min(span.end);
            (start < end).then(|| PageRun {
                start,
                len: end - start,
            })
        }));
        if slot.stolen.len() == before {
            return;
        }
        slot.stolen = normalize(std::mem::take(&mut slot.stolen));
        self.trace(at, id, TraceKind::Stolen);
    }

    /// Evicts policy-chosen victims until `charged <= budget` or only held tensors remain.
    fn enforce(&mut self, at: Duration) -> Vec<PageRun> {
        let mut runs = Vec::new();
        while self.core.charged_pages > self.core.budget_pages {
            let Some(victim) = self.pick_victim() else {
                break;
            };
            runs.extend(self.evict(victim, at));
        }
        normalize(runs)
    }

    /// The policy's choice, or the lowest-id evictable tensor if the policy declines or names one
    /// that is pinned, warming or cold. A bad policy cannot break the ledger.
    fn pick_victim(&mut self) -> Option<TensorId> {
        let view = ResidencyView { core: &self.core };
        match self.policy.choose_victim(&view) {
            Some(v) if self.core.is_evictable(v) => Some(v),
            _ => self.core.evictable().next(),
        }
    }

    fn evict(&mut self, id: TensorId, at: Duration) -> Vec<PageRun> {
        debug_assert!(self.core.is_evictable(id));
        let slot = &mut self.core.slots[id.index()];
        slot.state = TensorState::Cold;
        slot.stolen.clear();
        self.policy.on_evict(id);
        self.trace(at, id, TraceKind::Evict);
        self.core.uncharge(id)
    }

    fn trace(&mut self, at: Duration, tensor: TensorId, kind: TraceKind) {
        if let Some(sink) = &mut self.trace {
            sink.record(TraceEvent {
                at_ns: at.as_nanos() as u64,
                tensor,
                kind,
            });
        }
    }
}

#[cfg(test)]
mod tests;
