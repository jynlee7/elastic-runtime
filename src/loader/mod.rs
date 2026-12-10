//! Stage 2 streaming loader: serves the tensors of a GGUF file larger than the memory budget while
//! the file's bytes in RAM stay under that budget, as the kernel's `mincore` reports them.
//!
//! The file is mapped once, read-only. A cold tensor is warmed into the buffer cache with buffered
//! `pread`s and read through the mapping. A tensor is evicted with `msync(MS_INVALIDATE)`, which
//! drops its clean pages at once. The [`ledger`] decides which tensors to warm and which page runs
//! to invalidate; this module does the I/O it asks for.
//!
//! # Locking
//!
//! One mutex guards the ledger. `pread` and `msync` never run under it.
//!
//! The ledger hands out runs to invalidate at the moment it uncharges them. Between that and the
//! `msync` finishing, those pages are still in RAM but no longer charged. The loader counts such
//! invalidations in flight (`State::invalidating`) and does not start a cold admission while any is
//! pending. That one rule gives two guarantees:
//!
//! - No `admit` can race onto pages being invalidated. A page in a run being invalidated has no
//!   tensor on it, and only a cold admission can put one there. Resident and warming tensors are
//!   charged, so their pages are never in such a run, and a hit takes no new pages.
//! - In-core bytes never exceed what the ledger charged when the first pending invalidation was
//!   handed out. Nothing charges more until they finish, and each pending page left the charge
//!   as it entered the pending set. The budget therefore holds at every instant, not only once
//!   the `msync` calls return. A shrink is the one exception: it lowers the budget first, and RAM
//!   follows once every invalidation in flight has finished, its own and other threads'.
//!   [`Loader::set_budget`] waits for that, so [`Resize::met_deadline`] is true only when the
//!   pages it evicted, and the pages a concurrent `get` evicted, are out of RAM.
//!
//! A hit can have work too. Before it pins a resident tensor, [`Loader::get`] probes the tensor's
//! pages with `mincore`, holding no lock, and tells the ledger which charged pages the kernel took
//! ([`Loader::audit`] does the same for every resident tensor). The admission that follows hands
//! those pages to this `get`, which reads them back with `pread` outside the lock, while the tensor
//! is `Resident`. A `get` of the tensor waits until that read ends (`State::rewarming`), so no
//! guard is returned over pages the probe found missing. If the read fails, the pages go back to
//! the ledger and the next `get` reads them again. The ledger does not track the read: it is a read
//! in flight, like an invalidation, and no accounting decision depends on it.
//!
//! The probe costs about 0.25 µs per page, so a tensor of more than 128 pages is sampled first:
//! 32 random pages, one `mincore` each, and the whole tensor only if one of them is out of RAM. A
//! hit then costs about 35 µs whatever the tensor's size, not 4 ms for the 15,580-page output
//! matrix. A dense steal, such as the 60–73% of pages the kernel took under a game, goes unseen
//! with odds below 1e-12. A sparse one can go unseen, and its pages fault in when the guard is read. For pages
//! that scattered, a `pread` of each would read them back no faster than the faults do.
//!
//! What this buys over invalidating under the lock: hits, unpins, [`Loader::usage`] and the
//! snapshot half of [`Loader::audit`] never wait behind an `msync` (69–110 ms per GiB measured, so
//! about 0.3–0.4 s for a 4 GiB shrink). A cold `get` still waits, which the budget requires.
//!
//! Prefetch has no warmer thread yet. [`Loader::prefetch`] warms on the calling thread, and
//! [`Loader::get`] does not ask the policy for block siblings. Stage 4 adds both with the learned
//! policy.

pub mod ledger;
pub mod policy;
pub(crate) mod sys;
pub mod trace;

#[cfg(test)]
mod tests;

use std::collections::HashSet;
use std::fmt;
use std::fs::File;
use std::io;
use std::ops::{Deref, Range};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use crate::gguf::{self, GgufError, ModelIndex, TensorId, TensorInfo};
use crate::stats::Bytes;

use ledger::{
    Access, AdmitError, Intent, PAGE_SIZE, PageRun, Residency, TensorSpec, TensorState, Usage,
};
use policy::ResidencyPolicy;
use sys::FileMap;
use trace::TraceSink;

/// The largest single `pread`, and the size of a read's bounce buffer.
const CHUNK: usize = 8 << 20;

/// Pages a hit probes one at a time before it probes a larger tensor whole. The kernel's steal of
/// a share `f` of the tensor's pages goes unseen with probability `(1 - f)^32`: 1e-4 at a quarter,
/// 3% at a tenth.
const SAMPLES: u64 = 32;

/// A hit probes a tensor of at most this many pages whole, with no sample first. A page probed
/// alone costs about as much as 4 probed together.
const FULL_PROBE_PAGES: u64 = 4 * SAMPLES;

/// The pages `t` touches, which is what the ledger charges for it alone. A tensor that does not
/// start on a page boundary can touch one page more than its length needs.
pub fn tensor_pages(t: &TensorInfo) -> u64 {
    let pages = TensorSpec::from_byte_range(t.offset..t.offset + t.len.0, None).pages;
    pages.end - pages.start
}

/// The tensors that fit `budget` bytes, taken first-fit in the order given, each charged
/// [`tensor_pages`]. Neighbours may share a page, so the set's distinct pages are at most that sum
/// and the whole set can be resident at once.
pub fn hot_set<'a, K>(
    tensors: impl IntoIterator<Item = (K, &'a TensorInfo)>,
    budget: u64,
) -> Vec<K> {
    let mut left = budget / PAGE_SIZE;
    let mut set = Vec::new();
    for (key, t) in tensors {
        let need = tensor_pages(t);
        if need <= left {
            left -= need;
            set.push(key);
        }
    }
    set
}

/// A tensor of one loader's model. Only [`Loader::tensors`] hands these out, and each carries a tag
/// no other loader in the process shares, so a loader refuses an id from another loader's model.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TensorRef {
    loader: u64,
    id: TensorId,
}

impl TensorRef {
    /// The tensor's index in its own model, as the index, the ledger and the trace number it.
    pub fn id(self) -> TensorId {
        self.id
    }
}

static NEXT_LOADER: AtomicU64 = AtomicU64::new(0);

/// How many bytes of the file the loader may hold in RAM, rounded down to whole pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget(pub Bytes);

/// How the loader takes a tensor's pages out of RAM. Only [`Loader::open_with`] picks one, for the
/// bench controls.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Evict {
    /// `msync(MS_INVALIDATE)`: the pages leave RAM at once.
    #[default]
    Invalidate,
    /// `madvise(MADV_DONTNEED)`: the pages stay in RAM. A control, which must break the budget.
    DontNeed,
}

/// How the loader brings a tensor's pages into RAM, for a cold `get` and for a rewarm. Only
/// [`Loader::open_with`] picks one, for the bench controls.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Warm {
    /// Buffered `pread`s into the buffer cache.
    #[default]
    Pread,
    /// No read: the guard's reads fault the pages in. A control, which must be slow.
    Fault,
}

/// When a cold admission evicts its victims. Only [`Loader::open_with`] picks one, for the bench
/// controls.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Order {
    /// The victims leave RAM before the tensor's read starts.
    #[default]
    EvictFirst,
    /// The tensor is read first, so its pages and the victims' share RAM until the eviction
    /// ends. A control, which must break the budget transiently and nowhere else.
    ReadFirst,
}

/// The eviction and warm paths of a [`Loader`]. The default is the design's.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Paths {
    pub evict: Evict,
    pub warm: Warm,
    pub order: Order,
}

#[derive(Debug)]
pub enum LoadError {
    /// One tensor is bigger than the whole budget.
    TooLarge {
        tensor: TensorId,
        len: Bytes,
        budget: Bytes,
    },
    /// Pinned and warming tensors leave no room for it. Nothing changed.
    Pinned {
        need: Bytes,
        pinned: Bytes,
        budget: Bytes,
    },
    /// The id came from another loader.
    UnknownTensor(TensorRef),
    Io(io::Error),
    Format(GgufError),
}

impl From<AdmitError> for LoadError {
    fn from(e: AdmitError) -> Self {
        match e {
            AdmitError::TooLarge {
                tensor,
                len,
                budget,
            } => Self::TooLarge {
                tensor,
                len: Bytes(len),
                budget: Bytes(budget),
            },
            AdmitError::Pinned {
                need,
                pinned,
                budget,
            } => Self::Pinned {
                need: Bytes(need),
                pinned: Bytes(pinned),
                budget: Bytes(budget),
            },
        }
    }
}

impl From<io::Error> for LoadError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<GgufError> for LoadError {
    fn from(e: GgufError) -> Self {
        Self::Format(e)
    }
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge {
                tensor,
                len,
                budget,
            } => write!(
                f,
                "tensor {} is {} bytes, over the {} byte budget",
                tensor.0, len.0, budget.0
            ),
            Self::Pinned {
                need,
                pinned,
                budget,
            } => write!(
                f,
                "need {} bytes but {} are pinned in a {} byte budget",
                need.0, pinned.0, budget.0
            ),
            Self::UnknownTensor(tensor) => {
                write!(f, "tensor {} belongs to another loader", tensor.id.0)
            }
            Self::Io(e) => write!(f, "io error: {e}"),
            Self::Format(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for LoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Format(e) => Some(e),
            Self::TooLarge { .. } | Self::Pinned { .. } | Self::UnknownTensor(_) => None,
        }
    }
}

/// The outcome of [`Loader::set_budget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resize {
    /// Bytes charged when the call took the lock, before it lowered the budget.
    pub charged_before: Bytes,
    /// Bytes other threads had uncharged by then but not yet invalidated. Until this call's
    /// invalidations finish, RAM stays under `charged_before + pending_before` (see the module
    /// docs).
    pub pending_before: Bytes,
    /// Bytes charged once the shrink's invalidations finished.
    pub charged_after: Bytes,
    /// How far `charged_after` still exceeds the new budget: pinned and warming bytes, each
    /// evicted when its guard drops or its read finishes.
    pub still_pinned: Bytes,
    /// Whether every invalidation in flight finished by the deadline, this call's and other
    /// threads'. Only then are the evicted pages out of RAM.
    pub met_deadline: bool,
    /// From the call to the last invalidation returning.
    pub took: Duration,
}

/// What [`Loader::audit`] found by probing the resident tensors' pages with `mincore`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Audit {
    /// Bytes the ledger charges, warming tensors included.
    pub charged: Bytes,
    /// Pages of resident tensors that are in RAM.
    pub incore: Bytes,
    /// Pages of resident tensors the kernel took. The ledger keeps charging them, and the next
    /// `get` of the tensor reads them back with `pread`.
    pub stolen: Bytes,
}

struct State {
    ledger: Residency,
    /// Invalidations handed out by the ledger and not yet finished by the I/O layer.
    invalidating: usize,
    /// The bytes of their runs: uncharged, and possibly still in RAM.
    invalidating_bytes: u64,
    /// Tensors whose stolen pages a `get` is reading back. Each is `Resident` and pinned by that
    /// `get`, so an eviction cannot start, and other pinning admissions of it wait.
    rewarming: HashSet<TensorId>,
}

/// The model file's size and modification time, which change when it is truncated or rewritten
/// in place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileStamp {
    len: u64,
    modified: SystemTime,
}

impl FileStamp {
    fn of(file: &File) -> io::Result<Self> {
        let meta = file.metadata()?;
        Ok(Self {
            len: meta.len(),
            modified: meta.modified()?,
        })
    }
}

pub struct Loader {
    /// The tag of every [`TensorRef`] this loader hands out.
    tag: u64,
    file: File,
    /// The path `open` was given, for error messages.
    path: PathBuf,
    /// The file as `open` found it.
    opened_as: FileStamp,
    /// Read-only, shared, and never remapped.
    map: FileMap,
    index: ModelIndex,
    paths: Paths,
    state: Mutex<State>,
    /// Signalled when a warming tensor becomes resident or fails, when an invalidation ends, and
    /// when a rewarm ends. Waiters re-run their admission, so a spurious wakeup is harmless.
    changed: Condvar,
    opened: Instant,
    /// Bytes that rewarms read back with `pread`, since open.
    reread: AtomicU64,
    /// Pages hit probes have sampled since open. It picks the next sample's page.
    sampled: AtomicU64,
}

impl Loader {
    /// Parses and maps `path` and invalidates every page of it, so the first `get` of each tensor
    /// starts cold without `purge` or root.
    ///
    /// # Safety
    ///
    /// The file must not be truncated or rewritten while the loader is open. A guard reads the
    /// file through a shared mapping, so a read past a truncation raises SIGBUS, and a rewrite
    /// changes the bytes under a live `&[u8]`. To replace a model, write a new file and rename it
    /// over the old path; the open file stays intact. [`Loader::audit`] reports a change to the
    /// file's size or modification time, but it cannot stop a read that races the change.
    pub unsafe fn open(
        path: &Path,
        budget: Budget,
        policy: Box<dyn ResidencyPolicy>,
    ) -> Result<Self, LoadError> {
        // SAFETY: `open_with` has the same contract, which the caller upholds.
        unsafe { Self::open_with(path, budget, policy, Paths::default()) }
    }

    /// [`Loader::open`] with the eviction and warm paths chosen, so the serve bench can run the
    /// controls that must fail. The invalidation of the whole file at open runs in every mode, so
    /// every control starts cold, and a hit still probes its pages. In [`Warm::Fault`] a rewarm
    /// reads nothing either.
    ///
    /// # Safety
    ///
    /// As for [`Loader::open`].
    #[doc(hidden)]
    pub unsafe fn open_with(
        path: &Path,
        budget: Budget,
        policy: Box<dyn ResidencyPolicy>,
        paths: Paths,
    ) -> Result<Self, LoadError> {
        if sys::page_size() as u64 != PAGE_SIZE {
            return Err(io::Error::other(format!(
                "kernel page size is {} bytes; the ledger counts {PAGE_SIZE}-byte pages",
                sys::page_size()
            ))
            .into());
        }
        let file = File::open(path)?;
        let opened_as = FileStamp::of(&file)?;
        let index = gguf::parse(&file)?;
        // Read-ahead would cache about 4 MiB past each read, pages the ledger does not charge.
        sys::set_readahead(&file, false)?;
        let len = usize::try_from(index.file_len().0).map_err(io::Error::other)?;
        // SAFETY: the caller keeps the file unchanged while the loader, and so the map, lives.
        let map = unsafe { FileMap::map(&file, len) }?;
        map.invalidate(0..len)?;
        let specs: Vec<TensorSpec> = index
            .iter()
            .map(|(_, t)| TensorSpec::from_byte_range(t.offset..t.offset + t.len.0, t.block()))
            .collect();
        let ledger = Residency::new(&specs, budget.0.0, policy);
        Ok(Self {
            tag: NEXT_LOADER.fetch_add(1, Ordering::Relaxed),
            file,
            path: path.to_owned(),
            opened_as,
            map,
            index,
            paths,
            state: Mutex::new(State {
                ledger,
                invalidating: 0,
                invalidating_bytes: 0,
                rewarming: HashSet::new(),
            }),
            changed: Condvar::new(),
            opened: Instant::now(),
            reread: AtomicU64::new(0),
            sampled: AtomicU64::new(0),
        })
    }

    pub fn index(&self) -> &ModelIndex {
        &self.index
    }

    /// The model's tensors in file order, with the ids `get`, `prefetch` and `is_resident` take.
    pub fn tensors(&self) -> impl ExactSizeIterator<Item = (TensorRef, &TensorInfo)> {
        let loader = self.tag;
        self.index
            .iter()
            .map(move |(id, t)| (TensorRef { loader, id }, t))
    }

    /// Blocks until the tensor is in RAM, then returns its bytes, pinned until the guard drops.
    /// Evicts unpinned tensors to make room.
    ///
    /// Fails with `UnknownTensor` if `id` came from another loader, with `TooLarge` if the
    /// tensor alone exceeds the budget, and with `Pinned` if pinned and warming tensors leave no
    /// room. A cold `get` also waits for any invalidation in flight, and a `get` of a tensor waits
    /// for another `get` that is reading its stolen pages back. A `get` of a resident tensor checks
    /// its pages with `mincore` and reads back with `pread` any missing pages it finds. It probes a
    /// tensor of up to 128 pages whole, at about 0.25 µs per 16 KiB page. It samples 32 pages of a
    /// larger one and probes the whole tensor only if a sample is missing, so pages it misses can
    /// fault from disk when the caller reads the guard.
    pub fn get(&self, id: TensorRef) -> Result<TensorGuard<'_>, LoadError> {
        match self.admit(id, Intent::Pin)? {
            Admitted::Hit { rewarm } => {
                let guard = self.guard(id.id);
                if let Some(rewarm) = rewarm {
                    rewarm.run()?;
                }
                Ok(guard)
            }
            Admitted::Warm(reading) => {
                Ok(reading.finish()?.expect("a pinning read returns its guard"))
            }
            Admitted::Skip => unreachable!("a pin is never skipped"),
        }
    }

    /// Warms the tensor without pinning it, on the calling thread. Does nothing if it is resident,
    /// warming, or does not fit, or while an invalidation is in flight. Fails with `UnknownTensor`
    /// if `id` came from another loader.
    pub fn prefetch(&self, id: TensorRef) -> Result<(), LoadError> {
        if let Admitted::Warm(reading) = self.admit(id, Intent::Prefetch)? {
            reading.finish()?;
        }
        Ok(())
    }

    /// Sets the budget. Shrinking evicts unpinned tensors by policy and invalidates their pages
    /// before returning. Pinned and warming tensors stay and are evicted as they unpin or finish.
    ///
    /// Returns once no invalidation is in flight, so evictions begun by `get`s on other threads
    /// are finished too, or at the deadline with `met_deadline` false. Invalidations that keep
    /// starting can hold it until the deadline.
    pub fn set_budget(&self, budget: Budget, deadline: Instant) -> Result<Resize, LoadError> {
        let started = Instant::now();
        let (resize, invalidation) = {
            let mut st = self.lock();
            let before = (st.ledger.usage().charged, st.invalidating_bytes);
            let mut resize = st.ledger.set_budget(budget.0.0, self.now());
            let runs = std::mem::take(&mut resize.invalidate);
            ((before, resize), self.begin_invalidation(&mut st, runs))
        };
        let ((charged_before, pending_before), resize) = resize;
        if let Some(invalidation) = invalidation {
            invalidation.run()?;
        }
        let met_deadline = self.wait_for_invalidations(deadline);
        Ok(Resize {
            charged_before: Bytes(charged_before),
            pending_before: Bytes(pending_before),
            charged_after: Bytes(resize.charged_after),
            still_pinned: Bytes(resize.still_pinned),
            met_deadline,
            took: started.elapsed(),
        })
    }

    /// Whether the tensor is resident, so a `get` of it needs no read. False for an id from
    /// another loader. No syscalls.
    pub fn is_resident(&self, id: TensorRef) -> bool {
        id.loader == self.tag
            && matches!(
                self.lock().ledger.state(id.id),
                TensorState::Resident { .. }
            )
    }

    /// The ledger's numbers. No syscalls.
    pub fn usage(&self) -> Usage {
        self.lock().ledger.usage()
    }

    /// Probes each resident tensor's pages with `mincore` and tells the ledger which charged pages
    /// the kernel took, so the next `get` of that tensor reads them back. The cost is the resident
    /// bytes, about 30–40 ms per GiB. Never call it per `get`.
    ///
    /// Fails first as [`Loader::check_file`] does.
    pub fn audit(&self) -> io::Result<Audit> {
        self.check_file()?;
        let (charged, resident) = {
            let st = self.lock();
            let view = st.ledger.view();
            let resident: Vec<(TensorId, Range<u64>)> = (0..view.len() as u32)
                .map(TensorId)
                .filter(|&id| matches!(view.state(id), TensorState::Resident { .. }))
                .map(|id| (id, view.span(id)))
                .filter(|(_, span)| !span.is_empty())
                .collect();
            (st.ledger.usage().charged, resident)
        };

        // Probe the union of the spans, so a page two tensors share is probed once.
        let mut spans: Vec<Range<u64>> = resident.iter().map(|(_, s)| s.clone()).collect();
        spans.sort_by_key(|s| s.start);
        let mut union: Vec<Range<u64>> = Vec::new();
        for s in spans {
            match union.last_mut() {
                Some(last) if s.start <= last.end => last.end = last.end.max(s.end),
                _ => union.push(s),
            }
        }
        let mut probes = Vec::with_capacity(union.len());
        let (mut incore, mut missing) = (0u64, 0u64);
        for run in union {
            let flags = self.map.incore(self.byte_range(run.clone().into()))?;
            let present = flags.iter().filter(|&&f| f).count() as u64;
            incore += present;
            missing += flags.len() as u64 - present;
            probes.push((run, flags));
        }

        let mut stolen = Vec::new();
        for (id, span) in &resident {
            let (run, flags) = probes
                .iter()
                .find(|(run, _)| run.start <= span.start && span.end <= run.end)
                .expect("every span lies in the union");
            let gaps = missing_runs(flags, run.start, span.clone());
            stolen.extend(gaps.into_iter().map(|gap| (*id, gap)));
        }
        if !stolen.is_empty() {
            let mut st = self.lock();
            let at = self.now();
            // `stolen` is in tensor order, so each tensor's runs are adjacent: one merge each.
            for group in stolen.chunk_by(|a, b| a.0 == b.0) {
                st.ledger
                    .stolen_runs(group[0].0, group.iter().map(|&(_, run)| run), at);
            }
        }
        Ok(Audit {
            charged: Bytes(charged),
            incore: Bytes(incore * PAGE_SIZE),
            stolen: Bytes(missing * PAGE_SIZE),
        })
    }

    /// Fails if the file's size or modification time differs from what `open` saw: the file was
    /// truncated or rewritten, which breaks [`Loader::open`]'s contract. It is one `fstat`, about
    /// 0.3 µs, so a caller can run it on every tick.
    pub fn check_file(&self) -> io::Result<()> {
        let now = FileStamp::of(&self.file)?;
        if now == self.opened_as {
            return Ok(());
        }
        Err(io::Error::other(format!(
            "model file {} changed since open: was {} bytes modified {:?}, now {} bytes modified {:?}",
            self.path.display(),
            self.opened_as.len,
            self.opened_as.modified,
            now.len,
            now.modified
        )))
    }

    /// Bytes of the file in RAM, by `mincore` over the whole mapping: 30–40 ms per GiB of file.
    /// This is the measure the budget is stated in. It is for tests and the bench, never for the
    /// hot path.
    pub fn resident_bytes(&self) -> io::Result<Bytes> {
        Ok(Bytes(
            (self.map.resident_pages()? * sys::page_size()) as u64,
        ))
    }

    /// Drops the file's pages in `range` from RAM without telling the ledger, as memory pressure
    /// or another process can. The start must be page aligned.
    #[cfg(test)]
    pub(crate) fn steal(&self, range: Range<usize>) -> io::Result<()> {
        self.map.invalidate(range)
    }

    /// [`Loader::resident_bytes`] into a buffer from [`Loader::scan_buffer`], allocating nothing
    /// and taking no lock, so a bench can call it while the threads that use the loader are
    /// suspended.
    #[doc(hidden)]
    pub fn resident_bytes_into(&self, flags: &mut [libc::c_char]) -> io::Result<Bytes> {
        Ok(Bytes(
            (self.map.resident_pages_into(flags)? * sys::page_size()) as u64,
        ))
    }

    /// A buffer of one flag per page of the file, for [`Loader::resident_bytes_into`].
    #[doc(hidden)]
    pub fn scan_buffer(&self) -> Vec<libc::c_char> {
        vec![0; self.map.len().div_ceil(sys::page_size())]
    }

    /// Bytes of stolen pages that `get`s read back with `pread` since open. No syscalls.
    pub fn reread(&self) -> Bytes {
        Bytes(self.reread.load(Ordering::Relaxed))
    }

    /// Starts recording the ledger's events into `sink`, replacing any earlier sink, which it
    /// returns. No event falls between the two sinks.
    pub fn record(&self, sink: TraceSink) -> Option<TraceSink> {
        self.lock().ledger.record(sink)
    }

    /// Stops recording and returns the sink, so the caller can flush it or read its events.
    pub fn take_trace(&self) -> Option<TraceSink> {
        self.lock().ledger.take_trace()
    }

    /// A panic under the lock can only come from a ledger misuse check, before it changes
    /// anything. Recovering keeps a guard's `Drop` from panicking while another panic unwinds.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait<'a>(&self, st: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        self.changed
            .wait(st)
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Blocks until no invalidation is in flight or `deadline` passes. Returns whether none was
    /// in flight by the deadline.
    fn wait_for_invalidations(&self, deadline: Instant) -> bool {
        let mut st = self.lock();
        while st.invalidating > 0 {
            let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                return false;
            };
            st = self
                .changed
                .wait_timeout(st, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        Instant::now() <= deadline
    }

    /// The ledger's clock. Read under the lock, so trace times rise in lock order.
    fn now(&self) -> Duration {
        self.opened.elapsed()
    }

    fn guard(&self, id: TensorId) -> TensorGuard<'_> {
        let info = self.index.get(id);
        let start = info.offset as usize;
        TensorGuard {
            loader: self,
            id,
            bytes: self.map.bytes(start..start + info.len.0 as usize),
        }
    }

    /// The bytes of a page run, cut off at the end of the file.
    fn byte_range(&self, run: PageRun) -> Range<usize> {
        let bytes = run.byte_range();
        bytes.start as usize..(bytes.end as usize).min(self.map.len())
    }

    /// The runs of `span` (in pages) that `mincore` reports out of RAM.
    fn missing_pages(&self, span: Range<u64>) -> io::Result<Vec<PageRun>> {
        let flags = self.map.incore(self.byte_range(span.clone().into()))?;
        Ok(missing_runs(&flags, span.start, span))
    }

    /// The runs of a resident tensor's `span` that the kernel took, as a hit sees them. A span of
    /// more than [`FULL_PROBE_PAGES`] is probed whole only if one of [`SAMPLES`] random pages is out
    /// of RAM, so a sparse steal can go unseen and its pages fault in when the guard is read.
    fn stolen_pages(&self, span: Range<u64>) -> io::Result<Vec<PageRun>> {
        let pages = span.end - span.start;
        if pages <= FULL_PROBE_PAGES {
            return self.missing_pages(span);
        }
        let first = self.sampled.fetch_add(SAMPLES, Ordering::Relaxed);
        for n in first..first + SAMPLES {
            let page = span.start + mix(n) % pages;
            if !self.map.incore(self.byte_range((page..page + 1).into()))?[0] {
                return self.missing_pages(span);
            }
        }
        Ok(Vec::new())
    }

    /// Runs the ledger's admission until it answers for this thread.
    fn admit(&self, tensor: TensorRef, intent: Intent) -> Result<Admitted<'_>, LoadError> {
        if tensor.loader != self.tag {
            return Err(LoadError::UnknownTensor(tensor));
        }
        let id = tensor.id;
        let mut st = self.lock();
        let mut probed = false;
        loop {
            // Nothing charges new pages while an invalidation is in flight (see the module docs).
            if st.invalidating > 0 && st.ledger.state(id) == TensorState::Cold {
                if intent == Intent::Prefetch {
                    return Ok(Admitted::Skip);
                }
                st = self.wait(st);
                continue;
            }
            if intent == Intent::Pin && st.rewarming.contains(&id) {
                st = self.wait(st);
                continue;
            }
            // The kernel may have taken pages of a resident tensor since it was warmed. Look with no
            // lock held and tell the ledger, so the admission below hands the gap back as `rewarm`.
            // If another thread evicts or refills the tensor meanwhile, the ledger ignores the gap
            // or one redundant `pread` of cached pages follows.
            if intent == Intent::Pin
                && !probed
                && matches!(st.ledger.state(id), TensorState::Resident { .. })
            {
                let span = st.ledger.view().span(id);
                drop(st);
                let missing = self.stolen_pages(span)?;
                st = self.lock();
                let at = self.now();
                st.ledger.stolen_runs(id, missing, at);
                probed = true;
                continue;
            }
            match st.ledger.admit(id, intent, self.now())? {
                Access::Wait => st = self.wait(st),
                Access::Hit { rewarm } => {
                    let rewarm = self.begin_rewarm(&mut st, id, rewarm);
                    return Ok(Admitted::Hit { rewarm });
                }
                Access::Skip => return Ok(Admitted::Skip),
                Access::Warm(admission) => {
                    let evict = self.begin_invalidation(&mut st, admission.evict);
                    return Ok(Admitted::Warm(Reading {
                        loader: self,
                        id,
                        pin: intent == Intent::Pin,
                        evict,
                        warm: admission.warm,
                        finished: false,
                    }));
                }
            }
        }
    }

    /// Records runs the ledger just uncharged as in flight. Call it under the same lock hold that
    /// obtained them, so no admission slips in between. Run the result with no lock held.
    fn begin_invalidation(&self, st: &mut State, runs: Vec<PageRun>) -> Option<Invalidation<'_>> {
        if runs.is_empty() {
            return None;
        }
        let bytes = runs.iter().map(|r| r.len * PAGE_SIZE).sum();
        st.invalidating += 1;
        st.invalidating_bytes += bytes;
        Some(Invalidation {
            loader: self,
            runs,
            bytes,
        })
    }

    /// Records that this thread now reads `runs` back. Call it under the same lock hold that took
    /// them from the ledger, so no other `get` of the tensor slips in between. Run the result with
    /// no lock held.
    fn begin_rewarm(&self, st: &mut State, id: TensorId, runs: Vec<PageRun>) -> Option<Rewarm<'_>> {
        if runs.is_empty() {
            return None;
        }
        st.rewarming.insert(id);
        Some(Rewarm {
            loader: self,
            id,
            runs,
            read: 0,
        })
    }

    /// Reads the pages of `run` into the buffer cache with buffered `pread`s of at most 8 MiB, into
    /// one bounce buffer. Returns the bytes read: none in [`Warm::Fault`].
    fn read_pages(&self, run: PageRun) -> io::Result<u64> {
        if self.paths.warm == Warm::Fault {
            return Ok(0);
        }
        let range = self.byte_range(run);
        let mut buf = vec![0u8; range.len().min(CHUNK)];
        let mut at = range.start;
        while at < range.end {
            let n = CHUNK.min(range.end - at);
            self.file.read_exact_at(&mut buf[..n], at as u64)?;
            at += n;
        }
        Ok(range.len() as u64)
    }
}

/// Spreads a counter over all 64 bits: the SplitMix64 finalizer.
fn mix(n: u64) -> u64 {
    let mut z = n.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The runs of `span` that `flags` marks out of RAM. `flags[i]` is the state of page `first + i`,
/// and `span` lies inside the pages `flags` covers.
fn missing_runs(flags: &[bool], first: u64, span: Range<u64>) -> Vec<PageRun> {
    let mut runs = Vec::new();
    let mut page = span.start;
    while page < span.end {
        if flags[(page - first) as usize] {
            page += 1;
            continue;
        }
        let start = page;
        while page < span.end && !flags[(page - first) as usize] {
            page += 1;
        }
        runs.push(PageRun::from(start..page));
    }
    runs
}

enum Admitted<'l> {
    Hit { rewarm: Option<Rewarm<'l>> },
    Warm(Reading<'l>),
    Skip,
}

/// Stolen pages of a pinned tensor that this thread must read back before it returns the guard.
/// Dropping it ends the rewarm and wakes the gets waiting on it. Runs not read by then, because a
/// `pread` failed or a panic unwound, go back to the ledger as stolen in the same lock hold that
/// ends the rewarm, so the next `get` reads them again instead of finding nothing to do.
struct Rewarm<'l> {
    loader: &'l Loader,
    id: TensorId,
    /// The runs to read back, in file order. `runs[read..]` are not read yet.
    runs: Vec<PageRun>,
    read: usize,
}

impl Rewarm<'_> {
    fn run(mut self) -> io::Result<()> {
        while let Some(&run) = self.runs.get(self.read) {
            let bytes = self.loader.read_pages(run)?;
            self.loader.reread.fetch_add(bytes, Ordering::Relaxed);
            self.read += 1;
        }
        Ok(())
    }
}

impl Drop for Rewarm<'_> {
    fn drop(&mut self) {
        {
            let mut st = self.loader.lock();
            let at = self.loader.now();
            st.ledger
                .stolen_runs(self.id, self.runs[self.read..].iter().copied(), at);
            st.rewarming.remove(&self.id);
        }
        self.loader.changed.notify_all();
    }
}

/// Page runs the ledger uncharged and this thread must still invalidate. Dropping it, finished or
/// not, ends the invalidation and wakes the cold admissions waiting on it.
struct Invalidation<'l> {
    loader: &'l Loader,
    runs: Vec<PageRun>,
    bytes: u64,
}

impl Invalidation<'_> {
    fn run(self) -> io::Result<()> {
        let loader = self.loader;
        for &run in &self.runs {
            let range = loader.byte_range(run);
            match loader.paths.evict {
                Evict::Invalidate => loader.map.invalidate(range)?,
                Evict::DontNeed => loader.map.advise_range(range, sys::MADV_DONTNEED)?,
            }
        }
        Ok(())
    }
}

impl Drop for Invalidation<'_> {
    fn drop(&mut self) {
        {
            let mut st = self.loader.lock();
            st.invalidating -= 1;
            st.invalidating_bytes -= self.bytes;
        }
        self.loader.changed.notify_all();
    }
}

/// A cold tensor this thread owns the read of. Dropping it unfinished, on an error or a panic,
/// returns the tensor to `Cold` and uncharges it, so waiters retry instead of blocking forever.
struct Reading<'l> {
    loader: &'l Loader,
    id: TensorId,
    pin: bool,
    /// The victims' pages, invalidated before this tensor's read starts.
    evict: Option<Invalidation<'l>>,
    warm: PageRun,
    finished: bool,
}

impl<'l> Reading<'l> {
    /// Invalidates the victims, reads the tensor, and marks it resident. A pinning read returns its
    /// guard.
    fn finish(mut self) -> Result<Option<TensorGuard<'l>>, LoadError> {
        let loader = self.loader;
        let evict = self.evict.take();
        // The control still evicts its victims when its read fails, so no uncharged page stays.
        let read_first = match loader.paths.order {
            Order::ReadFirst => loader.read_pages(self.warm).map(drop),
            Order::EvictFirst => Ok(()),
        };
        if let Some(evict) = evict {
            evict.run()?;
        }
        read_first?;
        if loader.paths.order == Order::EvictFirst {
            loader.read_pages(self.warm)?;
        }
        let late = {
            let mut st = loader.lock();
            let runs = st.ledger.warmed(self.id, loader.now());
            self.finished = true;
            loader.changed.notify_all();
            loader.begin_invalidation(&mut st, runs)
        };
        let guard = self.pin.then(|| loader.guard(self.id));
        // A shrink during the read may have left this tensor over budget. The guard exists first,
        // so an error here unpins it.
        if let Some(late) = late {
            late.run()?;
        }
        Ok(guard)
    }
}

impl Drop for Reading<'_> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        let loader = self.loader;
        let invalidation = {
            let mut st = loader.lock();
            let runs = st.ledger.warm_failed(self.id, loader.now());
            loader.changed.notify_all();
            loader.begin_invalidation(&mut st, runs)
        };
        if let Some(invalidation) = invalidation {
            let _ = invalidation.run();
        }
    }
}

/// A tensor's bytes in the mapping, pinned while the guard lives: the ledger will not evict it.
/// The pin protects the budget and the read speed, not memory safety. If a page were invalidated
/// anyway, a read would refault it from the file with the right bytes, only slowly.
pub struct TensorGuard<'l> {
    loader: &'l Loader,
    id: TensorId,
    bytes: &'l [u8],
}

impl TensorGuard<'_> {
    pub fn id(&self) -> TensorId {
        self.id
    }

    /// Reads the tensor's bytes with `pread`, not through the mapping, `buf.len()` bytes at a
    /// time, and passes each chunk to `each`. A file cut under the loader makes this fail where a
    /// read of the guard's bytes would raise SIGBUS. Panics if `buf` is empty.
    pub fn read_chunks(&self, buf: &mut [u8], mut each: impl FnMut(&[u8])) -> io::Result<()> {
        assert!(!buf.is_empty(), "read_chunks needs a buffer");
        let info = self.loader.index.get(self.id);
        let (mut at, end) = (info.offset, info.offset + info.len.0);
        while at < end {
            let n = buf.len().min((end - at) as usize);
            self.loader.file.read_exact_at(&mut buf[..n], at)?;
            each(&buf[..n]);
            at += n as u64;
        }
        Ok(())
    }
}

impl Deref for TensorGuard<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.bytes
    }
}

impl Drop for TensorGuard<'_> {
    /// Unpins. If a shrink left the ledger over budget, the tensor is evicted now. The invalidation
    /// is best effort: a failure leaves pages in RAM that `resident_bytes` will show.
    fn drop(&mut self) {
        let loader = self.loader;
        let invalidation = {
            let mut st = loader.lock();
            let runs = st.ledger.unpin(self.id, loader.now());
            loader.begin_invalidation(&mut st, runs)
        };
        if let Some(invalidation) = invalidation {
            let _ = invalidation.run();
        }
    }
}
