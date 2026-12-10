//! The loader on a synthetic 64 MiB GGUF with random tensor bytes. These tests never assert that
//! pages stay in RAM, since other processes may take them. The one invariant is that the file's
//! bytes in RAM stay under the budget plus a little slack.

use std::io::Cursor;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, RwLock, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use super::policy::Lru;
use super::trace::{TraceKind, TraceSink};
use super::*;
use crate::bench::release::Faults;
use crate::gguf::testutil::{GgufBuilder, TempFile};
use crate::gguf::{GgmlType, parse_reader};
use crate::stats::{PressureLevel, SystemMemory};

const MIB: u64 = 1 << 20;
const BUDGET: u64 = 16 * MIB;
/// How far RAM may pass the budget: page rounding at the end of the file, and pages a guard's
/// reads fault in beside a tensor.
const SLACK: u64 = 2 * MIB;

fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

struct Fixture {
    file: TempFile,
    index: ModelIndex,
    /// The whole file, to compare tensors against.
    bytes: Vec<u8>,
}

impl Fixture {
    /// One 8 MiB embedding, 14 blocks of two 2 MiB matrices and two 4 KiB norms that share pages
    /// with their neighbours, and an output norm: just over 64 MiB.
    fn new() -> Arc<Self> {
        Self::build(14, 0x9e37_79b9_7f4a_7c15)
    }

    /// The same layout with `blocks` blocks, its tensor bytes drawn from `seed`.
    fn build(blocks: u32, seed: u64) -> Arc<Self> {
        let mut builder =
            GgufBuilder::new().tensor("token_embd.weight", GgmlType::F32, &[1024, 2048]);
        for b in 0..blocks {
            builder = builder
                .tensor(&format!("blk.{b}.attn_norm.weight"), GgmlType::F32, &[1024])
                .tensor(
                    &format!("blk.{b}.attn_q.weight"),
                    GgmlType::F32,
                    &[1024, 512],
                )
                .tensor(&format!("blk.{b}.ffn_norm.weight"), GgmlType::F32, &[1024])
                .tensor(
                    &format!("blk.{b}.ffn_up.weight"),
                    GgmlType::F32,
                    &[1024, 512],
                );
        }
        let mut bytes = builder
            .tensor("output_norm.weight", GgmlType::F32, &[1024])
            .build();
        let index = parse_reader(Cursor::new(&bytes), bytes.len() as u64).unwrap();
        let mut rng = seed;
        for word in bytes[index.data_start() as usize..].chunks_mut(8) {
            let r = xorshift(&mut rng).to_le_bytes();
            word.copy_from_slice(&r[..word.len()]);
        }
        let file = TempFile::with_bytes(&bytes).unwrap();
        // Dirty pages are not clean, so `open`'s invalidation could not drop them.
        File::open(file.path()).unwrap().sync_all().unwrap();
        Arc::new(Self { file, index, bytes })
    }

    fn open(&self, budget: u64) -> Loader {
        // SAFETY: the fixture's file is this test's own. The tests that cut it never read through
        // the mapping afterwards.
        unsafe {
            Loader::open(
                self.file.path(),
                Budget(Bytes(budget)),
                Box::new(Lru::new()),
            )
        }
        .unwrap()
    }

    fn open_with(&self, budget: u64, paths: Paths) -> Loader {
        // SAFETY: the fixture's file is this test's own, and nothing writes it after it is built.
        unsafe {
            Loader::open_with(
                self.file.path(),
                Budget(Bytes(budget)),
                Box::new(Lru::new()),
                paths,
            )
        }
        .unwrap()
    }

    fn expected(&self, id: TensorRef) -> &[u8] {
        let t = self.index.get(id.id());
        &self.bytes[t.offset as usize..(t.offset + t.len.0) as usize]
    }
}

fn ids(loader: &Loader) -> Vec<TensorRef> {
    loader.tensors().map(|(id, _)| id).collect()
}

/// The tensors of at most 2 MiB, several of which fit at once in the budget.
fn small(loader: &Loader) -> Vec<TensorRef> {
    loader
        .tensors()
        .filter(|(_, t)| t.len.0 <= 2 * MIB)
        .map(|(id, _)| id)
        .collect()
}

fn matrices(loader: &Loader) -> Vec<TensorRef> {
    loader
        .tensors()
        .filter(|(_, t)| t.len.0 == 2 * MIB)
        .map(|(id, _)| id)
        .collect()
}

fn named(loader: &Loader, name: &str) -> TensorRef {
    loader.tensors().find(|(_, t)| t.name == name).unwrap().0
}

fn resident(loader: &Loader) -> u64 {
    loader.resident_bytes().unwrap().0
}

/// The process's fault counters are shared by every test thread. Tests that count faults take
/// this, so they do not count each other's.
static FAULT_COUNTING: Mutex<()> = Mutex::new(());

fn pressure_is_normal() -> bool {
    SystemMemory::read().is_ok_and(|memory| memory.pressure == PressureLevel::Normal)
}

/// Runs `work` and fails if it takes longer than `limit`, which is what a deadlock looks like.
fn within<T: Send + 'static>(limit: Duration, work: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(work());
    });
    rx.recv_timeout(limit)
        .unwrap_or_else(|_| panic!("no result in {limit:?}: deadlock"))
}

/// Threads take the gate shared around each unit of work. The sampler takes it exclusively, so it
/// measures between units. A `mincore` scan of the whole mapping takes milliseconds, during which
/// a stream of gets turns over MiBs of pages, so a scan that does not pause the workers counts
/// pages both before they are evicted and after others are warmed, and overcounts by construction.
type Gate = Arc<RwLock<()>>;

/// Measures `resident_bytes` between units of work until stopped, and returns the largest value.
fn sample_resident(
    loader: &Arc<Loader>,
    gate: &Gate,
    stop: &Arc<AtomicBool>,
) -> thread::JoinHandle<u64> {
    let (loader, gate, stop) = (Arc::clone(loader), Arc::clone(gate), Arc::clone(stop));
    thread::spawn(move || {
        let mut max = 0;
        while !stop.load(Ordering::Relaxed) {
            {
                let _paused = gate.write().unwrap();
                max = max.max(resident(&loader));
            }
            thread::sleep(Duration::from_millis(2));
        }
        max
    })
}

#[test]
fn the_fixture_is_64_mib_with_tensors_sharing_pages() {
    let fx = Fixture::new();
    let len = fx.index.file_len().0;
    assert!((64 * MIB..65 * MIB).contains(&len), "{len}");
    let norms = fx.index.iter().filter(|(_, t)| t.len.0 == 4096).count();
    assert_eq!(
        norms, 29,
        "a 4 KiB norm shares its 16 KiB page with a neighbour"
    );
}

#[test]
fn open_starts_cold_even_after_an_earlier_loader_warmed_the_file() {
    let fx = Fixture::new();
    {
        let first = fx.open(BUDGET);
        for id in ids(&first).into_iter().take(10) {
            drop(first.get(id).unwrap());
        }
        assert!(resident(&first) > 0);
    }
    assert!(resident(&fx.open(BUDGET)) <= MIB);
}

#[test]
fn every_get_returns_the_files_bytes_and_leaves_ram_under_budget() {
    let fx = Fixture::new();
    let loader = fx.open(BUDGET);
    let ids = ids(&loader);
    let mut order: Vec<TensorRef> = ids.iter().chain(ids.iter().rev()).copied().collect();
    let mut rng = 7;
    order.extend((0..60).map(|_| ids[xorshift(&mut rng) as usize % ids.len()]));
    let mut max = 0;
    for id in order {
        let guard = loader.get(id).unwrap();
        assert_eq!(&guard[..], fx.expected(id), "tensor {}", id.id().0);
        let ram = resident(&loader);
        max = max.max(ram);
        assert!(
            ram <= BUDGET + SLACK,
            "{ram} in RAM after get {}",
            id.id().0
        );
        let usage = loader.usage();
        assert!(usage.charged <= BUDGET && usage.pinned <= usage.charged);
    }
    eprintln!(
        "max resident {} KiB of a {} KiB budget",
        max >> 10,
        BUDGET >> 10
    );
    assert!(
        max > BUDGET / 2,
        "the sweep must fill the budget to mean anything"
    );
    assert_eq!(loader.usage().pinned, 0);
}

#[test]
fn a_shrink_to_4_mib_leaves_at_most_4_mib_in_ram_once_guards_drop() {
    let fx = Fixture::new();
    let loader = fx.open(BUDGET);
    // Fill the budget, keeping two matrices pinned.
    let mut held = Vec::new();
    for id in matrices(&loader).into_iter().take(7) {
        let guard = loader.get(id).unwrap();
        if held.len() < 2 {
            held.push((id, guard));
        }
    }
    assert!(resident(&loader) > 8 * MIB);

    let in_5s = Instant::now() + Duration::from_secs(5);
    let resize = loader.set_budget(Budget(Bytes(4 * MIB)), in_5s).unwrap();
    assert!(resize.met_deadline);
    assert_eq!(resize.charged_after.0, 4 * MIB + resize.still_pinned.0);
    assert!(resident(&loader) <= 4 * MIB + resize.still_pinned.0 + SLACK);
    for (id, g) in &held {
        assert_eq!(&g[..], fx.expected(*id), "pinned bytes survive a shrink");
    }

    held.clear();
    let usage = loader.usage();
    assert!(usage.charged <= 4 * MIB, "{usage:?}");
    let ram = resident(&loader);
    assert!(
        ram <= 4 * MIB + SLACK,
        "{ram} in RAM after the guards dropped"
    );

    // Growing again serves tensors over the larger budget.
    loader.set_budget(Budget(Bytes(BUDGET)), in_5s).unwrap();
    for id in small(&loader) {
        assert_eq!(&loader.get(id).unwrap()[..], fx.expected(id));
    }
    assert!(resident(&loader) <= BUDGET + SLACK);
}

#[test]
fn a_shrink_that_misses_its_deadline_says_so() {
    let fx = Fixture::new();
    let loader = fx.open(BUDGET);
    for id in small(&loader).into_iter().take(10) {
        drop(loader.get(id).unwrap());
    }
    let resize = loader
        .set_budget(Budget(Bytes(MIB)), Instant::now())
        .unwrap();
    assert!(!resize.met_deadline);
    assert!(resize.took > Duration::ZERO);
    assert!(loader.usage().charged <= MIB);
}

#[test]
fn a_tensor_over_the_budget_is_too_large() {
    let fx = Fixture::new();
    let loader = fx.open(4 * MIB);
    let embd = named(&loader, "token_embd.weight");
    match loader.get(embd) {
        Err(LoadError::TooLarge {
            tensor,
            len,
            budget,
        }) => {
            assert_eq!(tensor, embd.id());
            assert!(len.0 >= 8 * MIB);
            assert_eq!(budget.0, 4 * MIB);
        }
        other => panic!("{:?}", other.map(|g| g.len())),
    }
    assert_eq!(loader.usage().charged, 0, "a refusal charges nothing");
}

#[test]
fn an_id_from_another_loader_is_unknown_and_the_loader_keeps_serving() {
    let (fx, other) = (Fixture::new(), Fixture::build(2, 0x2545_f491_4f6c_dd1d));
    let (first, second) = (fx.open(BUDGET), other.open(BUDGET));
    let (theirs, ours) = (ids(&first), ids(&second));
    let (in_range, past) = (theirs[1], theirs[theirs.len() - 1]);
    assert!(in_range.id().index() < ours.len() && past.id().index() >= ours.len());
    for id in [in_range, past] {
        match second.get(id) {
            Err(LoadError::UnknownTensor(tensor)) => assert_eq!(tensor, id),
            other => panic!("{:?}", other.map(|g| g[..16].to_vec())),
        }
        assert!(matches!(
            second.prefetch(id),
            Err(LoadError::UnknownTensor(tensor)) if tensor == id
        ));
    }
    assert_eq!(second.usage().charged, 0, "a refusal charges nothing");
    let own = ours[1];
    assert_eq!(&second.get(own).unwrap()[..], other.expected(own));
    assert!(second.is_resident(own));
    assert!(
        !second.is_resident(in_range),
        "the other model's id at a resident position"
    );
    assert!(!second.is_resident(past));
}

#[test]
fn pinned_tensors_refuse_a_get_instead_of_overshooting() {
    let fx = Fixture::new();
    let loader = fx.open(6 * MIB + MIB / 2);
    let matrices = matrices(&loader);
    let held: Vec<_> = matrices[..3]
        .iter()
        .map(|&id| loader.get(id).unwrap())
        .collect();
    let before = loader.usage();
    match loader.get(matrices[3]) {
        Err(LoadError::Pinned {
            need,
            pinned,
            budget,
        }) => assert!(need.0 >= 2 * MIB && pinned.0 >= 6 * MIB && budget.0 <= 7 * MIB),
        other => panic!("{:?}", other.map(|g| g.len())),
    }
    assert_eq!(loader.usage(), before, "a refusal changes nothing");
    assert!(resident(&loader) <= 6 * MIB + MIB / 2 + SLACK);
    drop(held);
    assert_eq!(
        &loader.get(matrices[3]).unwrap()[..],
        fx.expected(matrices[3])
    );
}

#[test]
fn a_prefetch_warms_without_pinning_and_the_get_after_it_hits() {
    let fx = Fixture::new();
    let loader = fx.open(BUDGET);
    loader.record(TraceSink::new());
    let id = small(&loader)[2];
    loader.prefetch(id).unwrap();
    let usage = loader.usage();
    assert!(usage.charged > 0 && usage.pinned == 0, "{usage:?}");
    assert_eq!(&loader.get(id).unwrap()[..], fx.expected(id));
    let sink = loader.take_trace().unwrap();
    let kinds: Vec<_> = sink.events().iter().map(|e| e.kind).collect();
    assert_eq!(kinds, [TraceKind::Prefetch, TraceKind::Hit]);
}

#[test]
fn audit_finds_pages_the_kernel_took_and_the_next_get_reads_them_back() {
    let fx = Fixture::new();
    let loader = fx.open(BUDGET);
    let id = named(&loader, "blk.3.attn_q.weight");
    drop(loader.get(id).unwrap());
    let clean = loader.audit().unwrap();
    assert_eq!(clean.stolen.0, 0);
    assert!(clean.incore.0 >= 2 * MIB && clean.charged.0 >= 2 * MIB);

    // Another process, or memory pressure, takes the first MiB of the tensor.
    let first = (fx.index.get(id.id()).offset / PAGE_SIZE * PAGE_SIZE) as usize;
    loader.map.invalidate(first..first + MIB as usize).unwrap();
    let after = loader.audit().unwrap();
    assert!(after.stolen.0 >= MIB - PAGE_SIZE, "{after:?}");
    assert_eq!(
        after.charged, clean.charged,
        "the ledger keeps charging stolen pages"
    );

    let guard = loader.get(id).unwrap();
    assert_eq!(&guard[..], fx.expected(id));
    assert_eq!(
        loader.audit().unwrap().stolen.0,
        0,
        "the get read them back with pread"
    );
}

#[test]
fn a_hit_reads_back_pages_the_kernel_took_with_pread_without_an_audit() {
    let fx = Fixture::new();
    let loader = fx.open(BUDGET);
    let id = named(&loader, "blk.3.attn_q.weight");
    drop(loader.get(id).unwrap());
    // The kernel takes the first MiB of the tensor. No audit runs, so the get itself must notice.
    let first = (fx.index.get(id.id()).offset / PAGE_SIZE * PAGE_SIZE) as usize;
    loader.map.invalidate(first..first + MIB as usize).unwrap();

    let _alone = FAULT_COUNTING
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let calm = pressure_is_normal();
    let before = Faults::now();
    let guard = loader.get(id).unwrap();
    // Probe before reading any bytes: a read through the mapping would fault the pages in.
    let stolen = loader.audit().unwrap().stolen.0;
    assert_eq!(&guard[..], fx.expected(id));
    // The kernel can only take more under pressure, so this holds at any pressure.
    assert!(
        loader.reread().0 >= MIB - PAGE_SIZE,
        "{:?}",
        loader.reread()
    );
    let faults = Faults::now().since(before);

    // Under pressure the kernel may take pages again between the get and the audit, or during
    // the read, so both checks are asserted only when pressure stayed normal throughout.
    if calm && pressure_is_normal() {
        assert_eq!(faults.major, 0, "the guard's reads faulted from disk");
        assert_eq!(
            stolen, 0,
            "the get returned a guard over {stolen} bytes that are out of RAM"
        );
    } else {
        eprintln!(
            "pressure was not normal: {} major faults and {stolen} stolen bytes not asserted",
            faults.major
        );
    }
}

#[test]
fn a_hit_on_a_large_tensor_finds_a_dense_steal_and_reads_every_stolen_page_back() {
    // The embedding is 512 pages, so its hit samples pages before it probes the whole tensor. The
    // kernel takes every other page, starting at the second, so the first page stays in RAM: a
    // sample of 32 misses that steal with probability 2^-32, and a sampler that looks at fewer
    // pages, or only the first, misses it.
    let fx = Fixture::new();
    let loader = fx.open(BUDGET);
    let id = named(&loader, "token_embd.weight");
    drop(loader.get(id).unwrap());
    let t = fx.index.get(id.id());
    let first = t.offset / PAGE_SIZE * PAGE_SIZE;
    let mut taken = 0;
    for page in (first + PAGE_SIZE..t.offset + t.len.0).step_by(2 * PAGE_SIZE as usize) {
        loader
            .map
            .invalidate(page as usize..(page + PAGE_SIZE) as usize)
            .unwrap();
        taken += PAGE_SIZE;
    }

    let guard = loader.get(id).unwrap();
    assert_eq!(&guard[..], fx.expected(id));
    // The kernel can only take more under pressure, so this holds at any pressure.
    assert!(
        loader.reread().0 >= taken,
        "read back {:?} of {taken} stolen bytes",
        loader.reread()
    );
}

#[test]
fn a_get_waits_for_the_read_that_puts_back_pages_the_kernel_took() {
    // The audit found the first MiB of a resident tensor missing. Thread A's get took those pages
    // from the ledger to read them back and has not yet. Were thread B's get of the same tensor
    // admitted now, it would return a guard whose first MiB is not in RAM, and read it by page
    // faults. B must instead wait for A's read.
    let fx = Fixture::new();
    let loader = fx.open(BUDGET);
    let id = named(&loader, "blk.3.attn_q.weight");
    drop(loader.get(id).unwrap());
    let first = (fx.index.get(id.id()).offset / PAGE_SIZE * PAGE_SIZE) as usize;
    loader.map.invalidate(first..first + MIB as usize).unwrap();
    assert!(loader.audit().unwrap().stolen.0 >= MIB - PAGE_SIZE);

    let loader = &loader;
    let (tx, rx) = mpsc::channel();
    thread::scope(|scope| {
        let Admitted::Hit {
            rewarm: Some(rewarm),
        } = loader.admit(id, Intent::Pin).unwrap()
        else {
            panic!("the tensor is resident and the get takes its stolen pages");
        };
        let guard = loader.guard(id.id());
        scope.spawn(move || {
            let _guard = loader.get(id).unwrap();
            // Probe before reading any bytes: a read through the mapping would fault pages in.
            tx.send(loader.audit().unwrap().stolen.0).unwrap();
        });
        if let Ok(stolen) = rx.recv_timeout(Duration::from_millis(200)) {
            panic!(
                "a second get returned with {stolen} bytes of the tensor out of RAM, before the \
                 first get read them back"
            );
        }
        rewarm.run().unwrap();
        assert_eq!(rx.recv_timeout(Duration::from_secs(10)).unwrap(), 0);
        drop(guard);
    });
}

#[test]
fn a_failed_rewarm_hands_its_pages_back_so_a_later_get_retries_them() {
    let fx = Fixture::new();
    let loader = Arc::new(fx.open(BUDGET));
    let late = named(&loader, "blk.13.ffn_up.weight");
    drop(loader.get(late).unwrap());
    let first = (fx.index.get(late.id()).offset / PAGE_SIZE * PAGE_SIZE) as usize;
    loader.map.invalidate(first..first + MIB as usize).unwrap();
    assert!(loader.audit().unwrap().stolen.0 >= MIB - PAGE_SIZE);
    // Break the loader's contract on purpose, as `a_failed_read_uncharges_the_tensor_...` does:
    // cut the file under it, so the `pread` of the stolen pages fails.
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(fx.file.path())
        .unwrap();
    let cut = fx.index.file_len().0 / 2;
    file.set_len(cut).unwrap();

    // Each get must read the pages back again, so each fails again, and none waits on the one
    // before it.
    let outcomes = {
        let loader = Arc::clone(&loader);
        within(Duration::from_secs(10), move || {
            [(); 3].map(|()| loader.get(late).map(|guard| guard.len()))
        })
    };
    for (n, outcome) in outcomes.iter().enumerate() {
        assert!(
            matches!(outcome, Err(LoadError::Io(_))),
            "get {n} after the failed rewarm returned {outcome:?}: it did not retry the pages"
        );
    }

    // With the file whole again the next get reads them back and serves the right bytes.
    file.set_len(fx.index.file_len().0).unwrap();
    file.write_all_at(&fx.bytes[cut as usize..], cut).unwrap();
    assert_eq!(&loader.get(late).unwrap()[..], fx.expected(late));
}

#[test]
fn the_dontneed_eviction_path_leaves_evicted_pages_in_ram() {
    let fx = Fixture::new();
    let sweep = |evict| {
        let loader = fx.open_with(
            BUDGET,
            Paths {
                evict,
                ..Paths::default()
            },
        );
        let calm = pressure_is_normal();
        for id in ids(&loader) {
            drop(loader.get(id).unwrap());
        }
        assert!(loader.usage().charged <= BUDGET);
        (resident(&loader), calm && pressure_is_normal())
    };

    let (invalidated, _) = sweep(Evict::Invalidate);
    assert!(invalidated <= BUDGET + SLACK, "{invalidated} in RAM");
    // Other processes may take pages under pressure, so what stays in RAM is checked only while it
    // stays normal.
    let (kept, calm) = sweep(Evict::DontNeed);
    if calm {
        assert!(
            kept > 2 * BUDGET,
            "{kept} in RAM after a sweep of the {} byte file, of which the ledger charges {BUDGET}",
            fx.index.file_len().0
        );
    } else {
        eprintln!("pressure was not normal: {kept} bytes in RAM not asserted");
    }
}

/// Gets `id` through a loader with `warm`, then reads the guard's bytes. Returns the bytes of the
/// file in RAM before that read, the major faults the read took, and whether pressure stayed
/// normal throughout.
fn first_read(fx: &Fixture, name: &str, warm: Warm) -> (u64, u64, bool) {
    let loader = fx.open_with(
        BUDGET,
        Paths {
            warm,
            ..Paths::default()
        },
    );
    let id = named(&loader, name);
    let calm = pressure_is_normal();
    let guard = loader.get(id).unwrap();
    let in_ram = resident(&loader);
    let before = Faults::now();
    assert_eq!(&guard[..], fx.expected(id));
    let faults = Faults::now().since(before);
    (in_ram, faults.major, calm && pressure_is_normal())
}

#[test]
fn the_fault_warm_path_reads_nothing_so_the_guards_reads_fault_from_disk() {
    let fx = Fixture::new();
    let name = "blk.2.attn_q.weight";
    let len = fx.index.get(fx.index.by_name(name).unwrap()).len.0;
    let _alone = FAULT_COUNTING
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let (pread_in_ram, pread_faults, pread_calm) = first_read(&fx, name, Warm::Pread);
    let (fault_in_ram, fault_faults, fault_calm) = first_read(&fx, name, Warm::Fault);

    // Nothing but a read can bring the pages in, so this holds at any pressure.
    assert!(
        fault_in_ram <= SLACK,
        "{fault_in_ram} in RAM before any read"
    );
    if pread_calm && fault_calm {
        assert!(pread_in_ram >= len, "{pread_in_ram} in RAM after the get");
        assert_eq!(pread_faults, 0, "the pread path's reads faulted from disk");
        assert!(
            fault_faults > 0,
            "the fault path's reads never went to disk"
        );
    } else {
        eprintln!(
            "pressure was not normal: {pread_faults} and {fault_faults} major faults not asserted"
        );
    }
}

#[test]
fn the_trace_goes_to_a_file_as_fixed_records() {
    let fx = Fixture::new();
    let loader = fx.open(BUDGET);
    let file = TempFile::with_bytes(&[]).unwrap();
    loader.record(TraceSink::to_file(file.path()).unwrap());
    let ids = ids(&loader);
    for &id in &ids[..5] {
        drop(loader.get(id).unwrap());
    }
    drop(loader.get(ids[0]).unwrap());
    loader.take_trace().unwrap().flush().unwrap();
    let events = TraceSink::decode(&std::fs::read(file.path()).unwrap()).unwrap();
    let count = |k| events.iter().filter(|e| e.kind == k).count();
    assert_eq!((count(TraceKind::Miss), count(TraceKind::Hit)), (5, 1));
    assert!(events.windows(2).all(|w| w[0].at_ns <= w[1].at_ns));
}

#[test]
fn open_reports_a_missing_file_and_a_bad_header() {
    let fx = Fixture::new();
    // SAFETY: neither open succeeds, so nothing is mapped.
    let open =
        |path: &Path| unsafe { Loader::open(path, Budget(Bytes(BUDGET)), Box::new(Lru::new())) };
    let missing = fx.file.path().with_extension("missing");
    assert!(matches!(open(&missing), Err(LoadError::Io(_))));
    let junk = TempFile::with_bytes(&[7u8; 4096]).unwrap();
    assert!(matches!(open(junk.path()), Err(LoadError::Format(_))));
}

#[test]
fn audit_reports_a_truncated_file() {
    let fx = Fixture::new();
    let loader = fx.open(BUDGET);
    let id = small(&loader)[0];
    drop(loader.get(id).unwrap());
    assert!(loader.audit().is_ok());
    // Nothing reads through the mapping after this: a read past the new end would raise SIGBUS.
    std::fs::OpenOptions::new()
        .write(true)
        .open(fx.file.path())
        .unwrap()
        .set_len(0)
        .unwrap();
    let err = loader.audit().unwrap_err();
    assert!(err.to_string().contains("changed since open"), "{err}");
}

#[test]
fn a_guards_pread_returns_the_files_bytes_and_fails_once_the_file_is_cut() {
    let fx = Fixture::new();
    let loader = fx.open(BUDGET);
    let id = named(&loader, "blk.0.attn_q.weight");
    let guard = loader.get(id).unwrap();
    // A buffer that does not divide the tensor, so the last chunk is short.
    let mut buf = vec![0u8; 3 * PAGE_SIZE as usize + 1];
    let mut read = Vec::new();
    guard
        .read_chunks(&mut buf, |chunk| read.extend_from_slice(chunk))
        .unwrap();
    assert!(read == fx.expected(id), "the chunks differ from the file");
    // The cut lands while the guard is live, as it can under `run --hold`. A read of the guard's
    // bytes here would raise SIGBUS.
    std::fs::OpenOptions::new()
        .write(true)
        .open(fx.file.path())
        .unwrap()
        .set_len(0)
        .unwrap();
    let err = guard.read_chunks(&mut buf, |_| ()).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof, "{err}");
}

/// Starts `workers` threads that each make `gets` random gets among `ids`, comparing every byte.
/// A small budget or a shrink can leave pinned tensors no room, so a get may be refused with
/// `Pinned`; it must never return wrong bytes.
fn hammer(
    fx: &Arc<Fixture>,
    loader: &Arc<Loader>,
    gate: &Gate,
    ids: &[TensorRef],
    workers: u64,
    gets: usize,
) -> Vec<thread::JoinHandle<()>> {
    (0..workers)
        .map(|w| {
            let (fx, loader, gate) = (Arc::clone(fx), Arc::clone(loader), Arc::clone(gate));
            let ids = ids.to_vec();
            thread::spawn(move || {
                let mut rng = 0x1234_5678 + w * 7919;
                for _ in 0..gets {
                    let _turn = gate.read().unwrap();
                    let id = ids[xorshift(&mut rng) as usize % ids.len()];
                    match loader.get(id) {
                        Ok(guard) => assert_eq!(&guard[..], fx.expected(id)),
                        Err(LoadError::Pinned { .. }) => {}
                        Err(e) => panic!("{e}"),
                    }
                }
            })
        })
        .collect()
}

/// What must hold once a concurrent run is over, whatever the interleaving.
fn check_after(loader: &Loader, max: u64, largest_budget: u64) {
    let usage = loader.usage();
    assert!(max <= largest_budget + SLACK, "{max} in RAM between gets");
    assert_eq!(usage.pinned, 0);
    assert!(usage.charged <= usage.budget);
    // A resident tensor whose pages are gone means an invalidation raced its read. The kernel may
    // take a few pages under pressure, so allow for that.
    let audit = loader.audit().unwrap();
    assert!(audit.stolen.0 <= SLACK, "{audit:?}");
}

#[test]
fn concurrent_gets_keep_every_byte_right_and_ram_under_budget() {
    let fx = Fixture::new();
    let loader = Arc::new(fx.open(BUDGET));
    let (gate, stop) = (Gate::default(), Arc::new(AtomicBool::new(false)));
    let sampler = sample_resident(&loader, &gate, &stop);
    let workers = hammer(&fx, &loader, &gate, &small(&loader), 4, 150);
    within(Duration::from_secs(120), move || {
        for w in workers {
            w.join().unwrap();
        }
    });
    stop.store(true, Ordering::Relaxed);
    let max = sampler.join().unwrap();
    eprintln!("4 threads, max resident {} KiB", max >> 10);
    check_after(&loader, max, BUDGET);
}

#[test]
fn a_get_of_a_tensor_whose_eviction_is_in_flight_waits_for_it() {
    // Thread A admits Y, which evicts X, and has not yet run X's `msync`. Thread B then gets X.
    // Were B admitted now, it would read X back while A's `msync` was still to come, and A would
    // drop the pages B just read: X would be resident with no pages in RAM, which `audit` reports
    // as stolen. B must instead wait for A.
    let fx = Fixture::new();
    let loader = fx.open(6 * MIB + MIB / 2);
    let by_name = |b: u32| named(&loader, &format!("blk.{b}.attn_q.weight"));
    let (x, y) = (by_name(0), by_name(12));
    for b in [0, 5, 9] {
        drop(loader.get(by_name(b)).unwrap());
    }
    thread::scope(|scope| {
        let Admitted::Warm(reading) = loader.admit(y, Intent::Pin).unwrap() else {
            panic!("y is cold");
        };
        assert!(
            reading.evict.is_some(),
            "y evicts x, the least recently used"
        );
        let b = scope.spawn(|| loader.get(x).map(|g| g.len()));
        thread::sleep(Duration::from_millis(200));
        assert!(
            !b.is_finished(),
            "b was admitted while x's eviction was in flight"
        );
        drop(reading.finish().unwrap());
        assert_eq!(b.join().unwrap().unwrap(), fx.expected(x).len());
    });
    // Probe before reading any bytes: a read through the mapping would fault lost pages back in.
    assert_eq!(loader.audit().unwrap().stolen.0, 0);
    assert!(resident(&loader) <= 6 * MIB + MIB / 2 + SLACK);
    assert_eq!(&loader.get(x).unwrap()[..], fx.expected(x));
}

/// A loader with the 8 MiB embedding and three matrices in RAM, unpinned, in a 15 MiB budget. A
/// `get` of the returned fourth matrix evicts the embedding, the least recently used: 8 MiB leave
/// the charge and 2 MiB enter it.
fn loader_where_a_matrix_get_evicts_the_embedding(fx: &Fixture) -> (Loader, TensorRef) {
    let loader = fx.open(15 * MIB);
    let embd = named(&loader, "token_embd.weight");
    let matrices = matrices(&loader);
    for id in [embd, matrices[0], matrices[1], matrices[2]] {
        drop(loader.get(id).unwrap());
    }
    (loader, matrices[3])
}

#[test]
fn a_shrink_reports_only_once_an_eviction_in_flight_has_finished() {
    // Thread A admits a matrix, which uncharges the embedding, and has not yet run the embedding's
    // `msync`: its 8 MiB are in RAM and charged to no one. A shrink to what is charged now finds
    // nothing of its own to evict. It must still wait for A, or the caller takes memory that the
    // embedding holds.
    let fx = Fixture::new();
    let (loader, matrix) = loader_where_a_matrix_get_evicts_the_embedding(&fx);
    let loader = &loader;
    let (tx, rx) = mpsc::channel();
    thread::scope(|scope| {
        let Admitted::Warm(reading) = loader.admit(matrix, Intent::Pin).unwrap() else {
            panic!("the matrix is cold");
        };
        assert!(reading.evict.is_some(), "the matrix evicts the embedding");
        let budget = loader.usage().charged;
        let deadline = Instant::now() + Duration::from_secs(10);
        scope.spawn(move || {
            let resize = loader.set_budget(Budget(Bytes(budget)), deadline).unwrap();
            tx.send((resize, resident(loader))).unwrap();
        });
        if let Ok((resize, ram)) = rx.recv_timeout(Duration::from_millis(200)) {
            panic!(
                "set_budget returned {resize:?} with {ram} bytes in RAM against a budget of \
                 {budget}, while the embedding's eviction was in flight"
            );
        }
        drop(reading.finish().unwrap());
        let (resize, ram) = rx.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(resize.met_deadline, "{resize:?}");
        assert_eq!(resize.still_pinned.0, 0);
        assert!(
            ram <= budget,
            "{ram} bytes in RAM against a budget of {budget}"
        );
    });
}

#[test]
fn a_shrink_still_waiting_on_an_eviction_in_flight_at_its_deadline_says_so() {
    let fx = Fixture::new();
    let (loader, matrix) = loader_where_a_matrix_get_evicts_the_embedding(&fx);
    let Admitted::Warm(reading) = loader.admit(matrix, Intent::Pin).unwrap() else {
        panic!("the matrix is cold");
    };
    assert!(reading.evict.is_some(), "the matrix evicts the embedding");
    // This thread is the paused get, so nothing finishes the eviction before the deadline.
    let deadline = Instant::now() + Duration::from_millis(300);
    let budget = loader.usage().charged;
    let resize = loader.set_budget(Budget(Bytes(budget)), deadline).unwrap();
    assert!(!resize.met_deadline, "{resize:?}");
    assert!(resize.took >= Duration::from_millis(250), "{resize:?}");
    drop(reading.finish().unwrap());
}

#[test]
fn threads_that_get_the_same_cold_tensor_wait_and_it_is_read_once() {
    let fx = Fixture::new();
    let loader = Arc::new(fx.open(BUDGET));
    loader.record(TraceSink::new());
    let embd = named(&loader, "token_embd.weight");
    let barrier = Arc::new(Barrier::new(6));
    let threads: Vec<_> = (0..6)
        .map(|_| {
            let (fx, loader, barrier) =
                (Arc::clone(&fx), Arc::clone(&loader), Arc::clone(&barrier));
            thread::spawn(move || {
                barrier.wait();
                let guard = loader.get(embd).unwrap();
                assert_eq!(&guard[..], fx.expected(embd));
                // Keep the pin until the others have theirs, so none finds it evicted.
                thread::sleep(Duration::from_millis(50));
            })
        })
        .collect();
    within(Duration::from_secs(60), move || {
        for t in threads {
            t.join().unwrap();
        }
    });
    let sink = loader.take_trace().unwrap();
    let count = |k| sink.events().iter().filter(|e| e.kind == k).count();
    assert_eq!((count(TraceKind::Miss), count(TraceKind::Hit)), (1, 5));
    assert_eq!(loader.usage().pinned, 0);
}

#[test]
fn gets_racing_a_changing_budget_never_pass_the_largest_budget() {
    let fx = Fixture::new();
    let loader = Arc::new(fx.open(BUDGET));
    let (gate, stop) = (Gate::default(), Arc::new(AtomicBool::new(false)));
    let sampler = sample_resident(&loader, &gate, &stop);
    let workers = hammer(&fx, &loader, &gate, &small(&loader), 3, 120);
    let resizer = {
        let (loader, gate) = (Arc::clone(&loader), Arc::clone(&gate));
        thread::spawn(move || {
            for i in 0..30 {
                let _turn = gate.read().unwrap();
                let budget = if i % 2 == 0 { 6 * MIB } else { BUDGET };
                let deadline = Instant::now() + Duration::from_secs(5);
                loader.set_budget(Budget(Bytes(budget)), deadline).unwrap();
                drop(_turn);
                thread::sleep(Duration::from_millis(3));
            }
        })
    };
    within(Duration::from_secs(120), move || {
        for w in workers {
            w.join().unwrap();
        }
        resizer.join().unwrap();
    });
    stop.store(true, Ordering::Relaxed);
    let max = sampler.join().unwrap();
    eprintln!("racing a resizer, max resident {} KiB", max >> 10);
    check_after(&loader, max, BUDGET);
}

#[test]
fn a_failed_read_uncharges_the_tensor_so_nothing_waits_on_it_forever() {
    let fx = Fixture::new();
    let loader = fx.open(BUDGET);
    let early = named(&loader, "blk.0.attn_q.weight");
    let late = named(&loader, "blk.13.ffn_up.weight");
    drop(loader.get(early).unwrap());
    // Break the loader's contract on purpose: cut the file under it, so a `pread` of the cut part
    // fails. Nothing reads the cut part through the mapping.
    std::fs::OpenOptions::new()
        .write(true)
        .open(fx.file.path())
        .unwrap()
        .set_len(fx.index.file_len().0 / 2)
        .unwrap();
    let before = loader.usage();
    for _ in 0..2 {
        assert!(matches!(loader.get(late), Err(LoadError::Io(_))));
        assert_eq!(
            loader.usage(),
            before,
            "a failed read leaves the ledger as it was"
        );
    }
    assert_eq!(&loader.get(early).unwrap()[..], fx.expected(early));
}

#[test]
fn the_loader_can_be_shared_between_threads() {
    fn shareable<T: Send + Sync>() {}
    shareable::<Loader>();
}
