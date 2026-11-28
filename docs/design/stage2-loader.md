# Stage 2 streaming loader: design

The goal is to load a GGUF file larger than the memory budget and serve its tensors while the bytes of that file in RAM stay under the budget, measured by the kernel and not only by the runtime's own count.

The core idea is to map the file read-only, warm a tensor into the buffer cache with 8 MiB `pread` calls, and evict it with `msync(MS_INVALIDATE)`. Stage 1b did not test `MS_INVALIDATE`. A probe run for this design shows that it takes clean file pages out of RAM at once, and `MADV_DONTNEED` does not. Because of that, the runtime's ledger and the kernel's `mincore` can agree, and the budget can be measured from outside the runtime.

## How this design was chosen

Four designs were written independently against the same brief (opus, fable, sonnet, haiku), then scored on six criteria by a fable cross-judge and by the parent session. This one (the opus candidate) is the base: both scorers ranked it first (25/30 from the judge), and it is the only one whose eviction actually returns memory to the system.

The candidates' probes contradicted each other on the two facts the choice turned on, so a referee probe settled them before picking. It is [`probes/warm_evict.c`](probes/warm_evict.c). Each trial writes a fresh 1 GiB file with `F_NOCACHE`, requires `mincore` to read 0% resident, warms the file one way, tries one eviction, and reads residency and system free pages at 0 and 500 ms. Every warm path is timed through touching each page of the mapping, every call's result is checked, and a trial that does not start cold is rejected (none were). It ran 2 interleaved rounds of every pair, on the M3 at `warn` pressure:

| warm path | GiB/s (6 trials) |
|---|---|
| page faults through the mapping | 0.33–0.53 |
| 8 MiB buffered `pread`, then touch | 1.06–1.98 (median about 1.86) |
| `F_RDADVISE` per 8 MiB, then touch | 0.30–2.47, erratic |

| eviction on a warm `MAP_SHARED` mapping | `mincore` after | system free pages at 0 ms |
|---|---|---|
| `MADV_DONTNEED` | 100% | about 0 (−6 to +0 MiB) |
| `munmap` | 100% (pages stay in the file cache) | about 0 (−14 to +0 MiB) |
| `msync(MS_INVALIDATE)` | **0%** | **+1005 to +1020 MiB, 6 of 6** |

An earlier run of the same probe, before Greptile pointed out that its `pread` path did not time the touch, gave 1.40–2.50 GiB/s for `pread` alone and +1016 to +1024 MiB for `MS_INVALIDATE`.

What the disagreements came from: the "`MS_INVALIDATE` does nothing" result used a `MAP_PRIVATE` mapping, and the "buffered `pread` is slow" result didn't reproduce. These numbers also overturn one stage 1b recommendation. `MADV_DONTNEED` on file pages warmed by `read` frees nothing visible, because those pages are already on the inactive queue.

Rejected base designs:
- **Budget = mapped bytes, evict by `munmap`** (fable). The process's resident size falls, but the pages stay in the file cache, so a second process gains nothing at once. That is exactly what Stage 3 measures.
- **Evict by `MADV_DONTNEED`, budget from `mincore` or a claim ledger** (sonnet, haiku). It frees nothing, so either the controller evicts forever or the budget exists only in the runtime's count.
- **Safetensors** (haiku). Its reason for rejecting GGUF, that it forces dequantization, is wrong: the loader serves raw bytes.

Ideas grafted from the other candidates:
- From fable: the default policy warms the rest of a transformer block (`blk.N.*`) when one of its tensors is fetched. Residency stays per tensor, which is what Stage 4 learns over, but I/O goes per block, so small norm tensors don't each cost a read. Also from fable, the local 1.28 GB GGUF fixture (section 4).
- From sonnet: a falsifier run with the budget set to the file size must break the bound, which proves the harness can fail.
- From haiku: a run is void unless the no-eviction control pushes `mincore` far above the budget.

## 1. Data shapes and API

```
src/gguf/mod.rs      pure parser: bytes -> ModelIndex
src/loader/mod.rs    Loader, TensorGuard, errors, public API
src/loader/ledger.rs pure: page refcounts, tensor states, admission (no syscalls)
src/loader/policy.rs ResidencyPolicy trait, Lru, simulate()
src/loader/trace.rs  TraceEvent, TraceSink
src/loader/sys.rs    mmap, pread, msync, mincore (all unsafe code)
src/cli/serve.rs     `elastic bench serve`
```

```rust
// gguf: immutable once parsed. Owned by Loader.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TensorId(u32);

pub struct TensorInfo {
    pub name: String,
    pub dtype: GgmlType,          // closed enum; unknown type = parse error
    pub dims: Vec<u64>,
    pub offset: u64,              // absolute file offset
    pub len: Bytes,               // from dtype block size x element count
}
pub struct ModelIndex { tensors: Vec<TensorInfo>, by_name: HashMap<String, TensorId>, file_len: Bytes }
pub fn parse(file: &File) -> Result<ModelIndex, GgufError>;

// loader: public surface
pub struct Loader { shared: Shared }
struct Shared {
    file: File,
    map: sys::FileMap,            // read-only MAP_SHARED of the whole file; never remapped
    index: ModelIndex,
    state: Mutex<Residency>,
    ready: Condvar,               // signalled when a Warming tensor becomes Resident
}

pub struct Budget(pub Bytes);

impl Loader {
    pub fn open(path: &Path, budget: Budget, policy: Box<dyn ResidencyPolicy>) -> Result<Self, LoadError>;
    pub fn index(&self) -> &ModelIndex;
    /// Blocks until the tensor is resident and pinned. Evicts unpinned tensors as needed.
    pub fn get(&self, id: TensorId) -> Result<TensorGuard<'_>, LoadError>;
    /// Warms in the background, without pinning. Dropped if it would need to evict.
    pub fn prefetch(&self, id: TensorId);
    /// Stage 3 seam. See section 5.
    pub fn set_budget(&self, budget: Budget, deadline: Instant) -> Resize;
    pub fn usage(&self) -> Usage;                 // ledger view, cheap
    pub fn audit(&self) -> io::Result<Audit>;     // mincore view, reconciles
    pub fn record(&self, sink: TraceSink);        // Stage 4 seam
}

pub struct TensorGuard<'l> { loader: &'l Loader, id: TensorId, bytes: &'l [u8] }
impl Deref for TensorGuard<'_> { type Target = [u8]; /* bytes */ }
impl Drop for TensorGuard<'_> { /* unpin; if over budget (shrink pending), evict now */ }

pub enum LoadError {
    TooLarge { tensor: TensorId, len: Bytes, budget: Bytes },   // one tensor > budget
    Pinned { need: Bytes, pinned: Bytes, budget: Bytes },       // pins block admission
    Io(io::Error),
    Format(GgufError),
}
pub struct Usage { pub budget: Bytes, pub charged: Bytes, pub pinned: Bytes }
pub struct Audit { pub incore: Bytes, pub charged: Bytes, pub uncharged_incore: Bytes, pub stolen: Bytes }
pub struct Resize { pub charged_after: Bytes, pub still_pinned: Bytes, pub met_deadline: bool, pub took: Duration }

// ledger: one owner, behind Shared.state
struct Residency {
    budget: Bytes,
    page_refs: Vec<u16>,         // per 16 KiB page of the file: resident tensors covering it.
                                 // u16: at 32-byte alignment up to 512 tensors fit in one page.
    charged_pages: u64,          // count of page_refs != 0
    tensors: Vec<TensorState>,
    policy: Box<dyn ResidencyPolicy>,
    trace: Option<TraceSink>,
}
enum TensorState { Cold, Warming, Resident { pins: u32 } }
```

`ModelIndex` and the mapping never change after `open`. All mutable state, policy and trace sink included, lives in one `Residency` behind one `Mutex`, so the policy sees events in lock order. `pread` runs outside the lock with the tensor in `Warming`. `msync` runs inside it, at about 27 ms per GiB, about 12 ms for the largest Llama tensor.

GGUF aligns tensors to 32 bytes, so neighboring tensors share boundary pages. `page_refs` counts the resident tensors on each page. Eviction invalidates only runs of pages whose count drops to 0, and the budget is charged in pages, so a shared page is charged once. For a 4.9 GB file the array is 600 KB.

Callers get borrowed slices through a guard. The guard pins the tensor, and dropping it unpins it. Pinning protects the budget and throughput, not memory safety. The mapping lives as long as `&Loader`, and if a pinned page were ever invalidated by mistake, a read would refault it from the file, slowly, with the correct bytes. A bug can make the runtime slow but cannot make it read freed memory.

## 2. Budget definition

"Under budget" means the bytes of the model file that are in RAM stay at or below the budget. The kernel reports those bytes through `mincore` over the mapping. Add the loader's anonymous memory (one 8 MiB bounce buffer and the index), which footprint already counts. Clean file pages never reach `phys_footprint`, so footprint cannot measure the budget. It can only show that weights were not copied into anonymous memory.

The runtime keeps two numbers:

- **Ledger (`charged`)**: pages of `Warming` and `Resident` tensors. Admission charges a tensor before its I/O starts. `charged <= budget` holds after every state transition, and the ledger unit tests check this.
- **Truth (`incore`)**: `mincore` over the mapping, taken in `audit()`. That costs microseconds for a tensor and about 1 ms for the whole file (a guess, measured in PR 1).

Because eviction uses `MS_INVALIDATE`, the two numbers should match. When they disagree, `audit()` handles each direction as follows:

- **Pages in core that the ledger does not charge** come from kernel read-ahead past a tensor, or from another process reading the same file. `audit` invalidates them and reports `uncharged_incore`. This keeps the truth at or under the budget.
- **Charged pages that are not in core** were taken by the kernel under pressure. The ledger keeps charging them, which is the safe direction, and adds them to `stolen`. On the next `get` of that tensor, a `mincore` over its range finds the gap and re-warms the missing pages with `pread`, not with faults. The probe found that `pread`-warmed pages sit on the inactive queue, so the kernel takes them first. That is good for Stage 3 and bad for hit rate under pressure. It is an open unknown below.

At `open`, the loader runs `MS_INVALIDATE` over the whole file. This gives a cold start without `purge` or root. The operation is idempotent.

## 3. Read and evict paths

**Read (cold `get`)**: lock, `policy.choose_victim` until `charged + len <= budget`, `MS_INVALIDATE` each victim's freed page runs, mark `Warming`, charge, and unlock. Then `pread` the tensor's page span in 8 MiB calls into the bounce buffer, without `F_NOCACHE`, so the pages land in the unified buffer cache. Lock again, mark `Resident { pins: 1 }`, notify `ready`, and return the guard. Callers then read through the mapping on minor faults. The probe measured 2.0 GiB/s from SSD to touched pages. Faults ran at 0.29 to 0.73 GiB/s, and the 1b cache refault cost was 60 to 91 ms per GiB. A second `get` of a `Warming` tensor waits on `ready` and does not issue a second read.

**Read (resident `get`)**: run `mincore` over the range. If it is all in core, pin and return. Otherwise, re-warm the gap.

**Evict**: `msync(addr, len, MS_INVALIDATE)` on page runs whose `page_refs` reached 0, at about 27 ms per GiB, with the pages on the free list at 0 ms. `MADV_DONTNEED` is not used. The probe shows it leaves every page resident.

**Prefetch** runs on one warmer thread with a queue, so there is one I/O stream. 1b found one 8 MiB request at a time already reached 2.8 GiB/s. A prefetch is admitted only if it fits without evicting a tensor the policy ranks above it. Stage 2 ships with no prefetch hints, and Stage 4 adds them.

## 4. Model format

The format is **GGUF v3**. One file holds a tensor table with absolute offsets and a stated alignment. The quantized types (Q4_K, Q6_K) put an 8B model at about 5 GB on a 16 GB Mac. The parser is about 200 lines with no new dependencies: header, typed key-value pairs (skipped by type), tensor infos, `general.alignment`, and a ggml block-size table. Safetensors would mean sharded files and bf16 weights, so 16 GB for an 8B model, and it has no alignment guarantee.

- **Primary file (already on this Mac, no download)**: `~/.cache/qmd/models/hf_tobil_qmd-query-expansion-1.7B-q4_k_m.gguf`, 1.28 GB, with a 384 MiB budget (3.3x).
- **Stretch file, a real 8B model**: `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF`, `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf`, 4.92 GB, with a 1.5 GiB budget. It needs a 5 GB download, so the user decides when.
- **Larger than RAM**: `bartowski/Qwen2.5-32B-Instruct-GGUF` Q4_K_M, about 19.9 GB. The disk has 40 GiB free.
- **CI**: a test helper writes a synthetic 64 MiB GGUF.

## 5. Stage 3 and Stage 4 seams

**Stage 3** calls `set_budget(Budget, deadline) -> Resize`. Shrinking evicts unpinned tensors by policy until `charged <= budget`. Pinned tensors stay, and each one is evicted the moment its guard drops, because `Drop` checks `charged > budget`. A tensor in `Warming` (its read is in flight outside the lock) is treated the same way. It is not invalidated mid-read, since the read would bring its pages back. It stays charged, and when its read completes the loader re-checks `charged > budget` and evicts it at once if it is unpinned. So after a shrink, `charged` exceeds the new budget only by pinned and warming bytes. `Resize::still_pinned` reports both. New cold `get`s return `Pinned` instead of overshooting. `Resize` reports `still_pinned` and `met_deadline`, so the Stage 3 controller knows whether to cancel in-flight work. `met_deadline` is true only when every invalidation in flight has finished by the deadline, including evictions that `get`s on other threads began before or during the call, so Stage 3 can hand the freed pages to the game once it is true. At the measured 69 ms per GiB (110 under a memory hog), a 4 GiB shrink takes about 280–440 ms, still well inside a game's load. Growing only raises the number. Stage 3's two-process test is exactly what `MS_INVALIDATE` enables: free pages rise at once, not whenever the kernel ages the inactive queue. Stage 3 adds a KV-cache owner beside `Loader`. An arbiter that splits one budget between the two comes then, not now.

**Stage 4** replaces the policy through this trait:

```rust
pub trait ResidencyPolicy: Send {
    fn on_access(&mut self, id: TensorId, hit: bool, at: Duration);
    fn on_evict(&mut self, id: TensorId);
    /// The next tensor to evict among `view.evictable()`, or None.
    fn choose_victim(&mut self, view: &ResidencyView<'_>) -> Option<TensorId>;
    /// Tensors worth warming after an access to `id`. Default: none.
    fn prefetch_after(&mut self, _id: TensorId, _view: &ResidencyView<'_>) -> Vec<TensorId> { Vec::new() }
}

pub struct TraceEvent { pub at_ns: u64, pub tensor: TensorId, pub kind: TraceKind }
pub enum TraceKind { Hit, Miss, Prefetch, Evict, Stolen }

/// Pure replay. Stage 4 runs a predictor and Lru on the same trace offline.
pub fn simulate(policy: &mut dyn ResidencyPolicy, accesses: &[TensorId], sizes: &[Bytes], budget: Bytes) -> HitStats;
```

`TraceSink` writes fixed 16-byte records to a file. `Lru` is the default. Its `prefetch_after` returns the rest of the accessed tensor's `blk.N` group (grafted from the fable candidate). A forward pass is a cyclic sweep, and LRU with a budget smaller than the sweep has a hit rate near 0. Stage 4's baseline is therefore weak, and the trace will show it.

## 6. Verification plan

The test is `elastic bench serve --model ~/.cache/qmd/models/hf_tobil_qmd-query-expansion-1.7B-q4_k_m.gguf --budget 384MiB --passes 3 --json docs/bench/serve.json`.

1. A reference pass streams the file with `F_NOCACHE` and hashes each tensor. Then the loader runs `open`, which invalidates the whole file.
2. Each pass calls `get` on every tensor in file order (layer order), hashes the guard's bytes, and drops the guard.
3. A sampler thread records `mincore` in-core bytes for the whole mapping, `charged`, `self_footprint()`, system free pages, and major faults, every 20 ms.

The run passes only if all of these hold:

- The file is at least 3x the budget. 1.28 GB against 384 MiB is 3.3x.
- Every tensor hash matches on every pass.
- The maximum sampled `mincore` in-core bytes are at most the budget plus 64 MiB of read-ahead slack.
- The maximum `charged` is at most the budget.
- Footprint grows by at most 64 MiB.
- Throughput on bytes read from SSD, timed through the touch, is at least 1.2 GiB/s. The `pread`-then-touch path measured 1.06–1.98 (median 1.86), and faults measured at most 0.53 here and 0.73 in 1b.
- Major faults during guard reads are at most 1% of the pages touched.

Three controls show the check can fail:

- `--evict dontneed` must fail the `mincore` bound.
- `--warm fault` must fail the throughput and fault bounds.
- `--budget <file size>`, with eviction never triggered, must show `mincore` peaking above 3x the 384 MiB budget. If it doesn't, the run is void, because the bound would hold without the loader doing anything.

The stretch runs use the Llama 8B file at 1.5 GiB and the 19.9 GB Qwen file at 4 GiB, with the same thresholds.

## 7. PR sequence

1. **`bench(loader): measure warm and evict paths for file pages`.** This is the riskiest step, because the design rests on `MS_INVALIDATE`. The referee probe already reproduced it at `warn` pressure (6 of 6). This PR ports `probes/warm_evict.c` into `elastic bench warm` and adds a co-running anonymous hog. It measures free-page deltas and whether `pread`-warmed pages get stolen first. Check: committed numbers, with `MS_INVALIDATE` freeing at least 90% in at least 4 of 5 trials and `pread`-then-touch warming at no less than 1.2 GiB/s. If this fails, fall back to `MADV_DONTNEED` with an inactive-queue budget, which is weaker, and record that decision.
2. **`feat(gguf): parse GGUF v3 tensor index`.** Check: the real Llama file parses to 292 tensors with spans inside the file and no overlap. Truncated or unknown-type inputs return errors. The synthetic writer round-trips.
3. **`feat(loader): page ledger, LRU policy and trace`.** This is pure code. Check: a seeded random sequence of get, drop, prefetch and set_budget operations keeps `charged <= budget`, never charges a shared page twice, and never evicts a pinned tensor. `simulate` replays a trace deterministically.
4. **`feat(loader): mapped loader with guards and audit`.** This adds `sys.rs`, `Loader`, `TensorGuard` and `set_budget`. Check: a CI test on the 64 MiB synthetic file with a 16 MiB budget shows `mincore` at or below the budget at every get, hashes that match, and a shrink to 4 MiB that leaves `mincore` at or below 4 MiB once guards drop.
5. **`feat(bench): elastic bench serve`, committing `docs/bench/serve.md`.** Check: the Stage 2 predicate as in section 6, with the negative controls included.

## 8. Rationale and open unknowns

Rejected alternatives:

- **The 1b recommendation: mapped weights evicted with `MADV_DONTNEED`.** I rejected this hardest. With pages warmed by `pread`, it left 100% of them resident at 500 ms and freed nothing, because they were already inactive. The budget would then exist only in the ledger, and the kernel would decide when memory comes back, which is the reactive behavior the project exists to avoid.
- **Copying weights into anonymous memory** (an `F_NOCACHE` read into owned buffers, freed with `munmap` or purgeable memory). Footprint would be exact. But footprint is what jetsam ranks by, and under pressure the kernel would compress or swap weights rather than drop them, which grows swap and breaks Stage 3's measure. A refill would also always come from SSD.
- **Fault-driven loading**: 0.29 to 0.73 GiB/s. `MADV_WILLNEED`: about 1 GiB/s. `F_RDADVISE`: 1.96 and 0.45 GiB/s, too inconsistent to use.
- **Copies to callers** double memory traffic and add footprint. **Fixed-size chunks** as the residency unit: callers ask for tensors, Stage 4 learns over tensors, and page refcounts already handle shared pages.
- **`mlock` for the hot set.** It wires memory, so a Stage 3 shrink would depend on `munlock`. Revisit only if stealing turns out to be common.

Open unknowns:

- `MS_INVALIDATE` now has 11 trials at 1 GiB: 5 on a quiet machine and 6 at `warn` pressure. It is untested with a co-running memory hog and on other macOS versions, which is why PR 1 comes first.
- `pread`-warmed pages sit on the inactive queue. Under pressure the kernel may take pinned tensors first, so a guard read could fault at under 0.73 GiB/s. The cost depends on how often that happens, which is unknown.
- `MS_INVALIDATE` drops the file's cached pages for every process, including a llama.cpp run on the same file.
- How much read-ahead brings in uncharged pages. The 64 MiB slack is a guess.
- Whether parallel `pread`s go past 2.8 GiB/s. Untested.
- The budget floor is the largest tensor, about 0.43 GB for Llama `output.weight` in Q6_K. That figure comes from the shape, not from the file.

## Accepted deviations during implementation

The parent session reviewed and accepted each of these. They are recorded here so the sketch matches what was built.

| PR | deviation | why it was accepted |
|---|---|---|
| 3 (ledger) | A prefetch may evict, at the policy's choice. `Lru::prefetch_after` stops the sibling list where the whole block no longer fits, and marks siblings as just used. | At steady state the budget is always full, so "drop a prefetch that would need to evict" would never prefetch anything. With the guard, a cyclic sweep goes from 0 of 144 hits to 96 of 144. |
| 3 | `admit` charges the new tensor before evicting victims. | A page shared with a victim stays charged and is not invalidated only to be read again. |
| 3 | `admit` returns `Access::{Hit{rewarm}, Wait, Warm(Admission), Skip}`. `warmed`, `warm_failed` and `unpin` return the page runs to invalidate. | The ledger stays pure: it says what I/O to do, and PR 4 does it. A failed `pread` must uncharge, so it gets an operation of its own. |
| 3 | `Resize` carries `invalidate`, `charged_after` and `still_pinned`. `met_deadline` and `took` move to PR 4's wrapper. `AdmitError` is `TooLarge` or `Pinned`. `LoadError` wraps it with `Io` and `Format`. | Time and I/O are not ledger concerns. |
| 3 | `simulate` takes the policy and `&[TensorSpec]` (page spans plus a `blk.N` group key), not sizes. | Block prefetch needs group keys and page spans. |
| 3 | If the policy names no victim, or one that can't be evicted, the ledger evicts the evictable tensor with the lowest id. Misuse (`unpin` or `warmed` in the wrong state) panics. | A bad policy cannot break the invariants. Misuse is a caller bug. |
| 4 | `TensorId` is the `gguf` type, with a public field. The ledger's copy is deleted. | One type. The ledger, the trace decoder and `simulate` mint ids from raw numbers. |
| 4 | **`msync` and `pread` both run outside the mutex.** A count of invalidations in flight, raised in the same lock hold that got the runs, makes cold admissions wait (and prefetches skip) until it is 0. | `MS_INVALIDATE` costs 69–110 ms/GiB, so under the lock a 4 GiB shrink would stall every `get` for 0.3–0.4 s. A page being invalidated has no charged tensor, and only a cold admission could put one there, so blocking those closes the race, while hits, unpins and `usage()` never wait. A test fails with the rule off: the racing `get` lost its whole 2.1 MB tensor to the invalidation. |
| 4 | Read-ahead is turned off on the descriptor (`F_RDAHEAD` = 0). The "64 MiB read-ahead slack" becomes 2 MiB in tests. | Buffered sequential `pread` cached about 4 MiB past each range, pages the ledger never charges. With read-ahead off that extra is 0, and `pread` throughput is unchanged at about 2.8 GiB/s. |
| 4 | `audit()` runs `mincore` over resident tensors' spans only, records stolen pages (re-read on the next `get`), returns `{charged, incore, stolen}`, and never invalidates. A whole-file probe is the separate `resident_bytes()`. | Whole-file `mincore` costs 29–42 ms/GiB. With read-ahead off, no uncharged pages leak, so the trimming step isn't needed. |
| 4 | Prefetch is deferred. There is no warmer thread; `prefetch(id)` warms on the caller's thread without a pin, and `get` does not consult the policy's prefetch candidates. | Stage 2's check needs none, and Stage 4 owns prefetch. |
| 4 | `set_budget` returns `Result<Resize, LoadError>`, with `met_deadline` and `took` added. `LoadError` is flat (`TooLarge`, `Pinned`, `Io`, `Format`). `open` refuses a page size other than 16 KiB. A poisoned lock is recovered, so a guard's `Drop` cannot panic during an unwind. | `msync` can fail. The ledger counts 16 KiB pages. |
| 4 → 5 | **The verification sampler must not scan the whole file while gets run.** It samples between gets, or pauses the workers. | A whole-file `mincore` takes about 40 ms on the 1.28 GB file, and a stream of gets turns over 80 MB or more in that time. An unpaused sampler read 27.5 MiB against a 16 MiB budget, while the paused and between-gets readings never exceeded 14.7 MiB. Section 6's "sampler thread every 20 ms" would false-fail. |
| 1 (bench) | **The `MS_INVALIDATE` pass criterion changes** from "+90% free pages at 0 ms" to "`mincore` reads 0% after the call". Free pages are still reported but no longer gate. This changes a gate after its results were seen, and it is recorded as such. | With a co-running 4 GiB hog, `mincore` read 0% in 30 of 30 trials, but free pages reached +90% in only 6 of 10 `pread` trials, while the compressor shrank by 74–247 MiB during the call in 9 of 10. The freed memory went straight to other processes. That is the goal, and a free-page count can't tell "freed and taken" from "never freed", while `mincore` can. Stage 3's two-process allocation test is the real measure of memory reaching someone else. |
| 1 | The `pread` ≥ 1.2 GiB/s gate applies to a machine without a hog: 2.70 GiB/s median there. Under the 4 GiB hog it measured about 1.2 (0.56–2.53), and that is reported, not gated. | With the hog, free memory fell to 14–97 MiB and the `pread` calls alone dropped from 3.2 to 1.4 GiB/s, so page reclaim, not the read path, sets the limit. Faults are slower still. |
| 1 | Costs differ from the sketch. `MS_INVALIDATE` is 69 ms/GiB (110 with the hog), not 27. Whole-file `mincore` is 29–42 ms/GiB, not about 1 ms per file. | So a 4 GiB shrink is about 280 ms, and the ledger lock is held about 3–4x longer. PR 4 must run `audit()` per tensor, never over the whole file on a `get`. Whether `msync` can run outside the lock is a PR 4 question. |
| 1 | `F_RDADVISE` is rejected outright. | After it, `mincore` reported 97% resident, yet every page still took a major fault on touch, so its residency does not mean the page is readable. |
| 4 (fix) | **A pinning `get` of a resident tensor runs `mincore` over the tensor's page span before the ledger pins it, with no lock held, and records the missing runs through `stolen()`.** The existing rewarm path then reads them with `pread`, and concurrent gets of the tensor wait for it. | This is section 3 as sketched, so it is recorded as a fix. PR 4 re-read only the runs an earlier `audit()` had recorded, and nothing on the serving path calls `audit()`. Pages the kernel took came back through major faults at fault speed. The serve bench's game-time control saw 47–57k of them, 60–73% of the pages, on hit-only passes. The probe adds 0.25 µs per 16 KiB page, about 16 ms/GiB, of which the `mincore` call is 0.23 µs (median of 7 alternating runs on the 1.28 GB model, with 0.8 µs for one page and 2.7 ms for the 175 MB embedding). A hit on the embedding now takes as long as one pass over its bytes in RAM (2.7 ms) and about 4% as long as reading it cold at 2.3 GiB/s. A hit-heavy workload on large tensors can feel that. |
| 4 (fix, #18) | **A hit on a tensor of more than 128 pages samples 32 random pages with one `mincore` each, and probes the whole tensor only if one is out of RAM.** A tensor of up to 128 pages is probed whole, as before. | The whole-tensor probe cost 0.25–0.31 µs per page on every hit, about 4–10 ms for the 15,580-page output matrix, and roughly doubled a decode loop's time per hit over resident weights. Sampled, that hit takes 34–59 µs (3 of 4 runs; one preempted run took 2.1 ms), and a clean hit pass over the real model fell from 28–196 ms to 5–14 ms under load. A steal of a share `f` of a tensor goes unseen with probability `(1 − f)^32`: under 1e-12 for the game's 60–73%, 1e-4 at a quarter, 3% at a tenth. Unseen pages fault in at about the speed single-page `pread`s would read them back (79 against 77 µs per page in `serve.md`). Gating the probe on pressure was rejected because this machine sits at `warn` most of the time, and a per-tensor interval was rejected because a decode loop revisits each tensor many times per interval, so steady stealing would come back through faults. See `docs/bench/serve.md`. |
| 4 (fix) | A rewarm whose `pread` fails gives the runs it has not read back to the ledger through `stolen()`, in the same lock hold that ends the rewarm. | Issue #17. The ledger had already handed the runs over, so the next `get` found nothing to read and its reads faulted from disk. The old test asserted that outcome and is now the retry test. |
| 5 (hook) | **`Loader::open_with(path, budget, policy, Paths { evict, warm })`**, `#[doc(hidden)]`, with `Evict::{Invalidate, DontNeed}` and `Warm::{Pread, Fault}`. `open` is `open_with` with the defaults. `DontNeed` evicts with a ranged `madvise(MADV_DONTNEED)`. `Fault` skips every `pread`, a rewarm's included. The whole-file `MS_INVALIDATE` at open and the hit check run in every mode. | Section 6's `--evict dontneed` and `--warm fault` controls need a loader that evicts or warms the wrong way on purpose, or the bench would have to reimplement the loader. In `Fault` mode the hit check still runs and its rewarm reads nothing, so the control stays a control. |
