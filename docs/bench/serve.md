# Stage 2 predicate: `elastic bench serve`

Stage 2 is done when the loader "loads a model file larger than the memory budget and serves tensors under that budget". This bench checks that predicate against the real 1.28 GB GGUF, using the bounds in section 6 of the [design](../design/stage2-loader.md).

**Verdict: met. Stage 2 is ticked.** What it does not prove, such as freed memory reaching another process, the hit path on the real file, and concurrency on the real file, is listed in #21 for stage 3. On a quieter run (no game open, load average about 2, though pressure stayed at warn with 9.5 GB of swap in use), after the hit-check fix (#19), the loader passed every criterion in 3 of 3 runs, and all three controls failed the bound each targets, as the design requires.

| run | max `mincore` (≤ 386 MiB) | max charged (≤ 384) | GiB/s from SSD, timed through the touch (≥ 1.2) | major faults / pages | hashes | result |
|---|---|---|---|---|---|---|
| main 1 (`serve.json`) | 384.0 | 384.0 | 1.854 | 0 | all match | **PASS** |
| main 2 | 384.0 | 384.0 | 1.875 | 0 | all match | **PASS** |
| main 3 | 384.0 | 384.0 | 1.774 | 0 | all match | **PASS** |
| control: no eviction (`serve-evict-none.json`) | **1217.4** | – | 1.556 | 0 | all match | holds: above 3x the budget |
| control: `MADV_DONTNEED` (`serve-evict-dontneed.json`) | **1217.4** | 384.0 | 3.062 | 0 | all match | holds: the bound fails; `DONTNEED` freed nothing |
| control: fault warm (`serve-warm-fault.json`) | 384.1 | 384.0 | **0.615** | **99.6%** | all match | holds: throughput and faults both fail |

The file is 3.185x the budget, and footprint grew 5 MiB. The reference `F_NOCACHE` read ran at 2.1–2.4 GiB/s, so the loader reaches about 85% of a raw cache-bypassing read while staying under budget. `DONTNEED`'s high throughput is expected: its pages never left RAM, so passes 2 and 3 read nothing from SSD.

Stage 3's checks of the hit path and of resizing on this file, #21 items 3 and 4, are in [the last section](#stage-3-the-hit-path-and-resizes-on-the-real-file).

## Earlier runs: not met under load

The sections below record the first 16 runs, made during and just after a League of Legends match (load average 8–65, 10.7–11.7 GB of swap in use, 14–113 MiB free). They held every memory and correctness bound, and failed throughput at 0.33–1.16 GiB/s. Two controls could not run until #19 added `Loader::open_with`. Their median run is now `serve-loaded.json`. That loaded state is the one Stage 3 targets, so it stays recorded here.

## How to run it

```
cargo build --release
./target/release/elastic bench serve \
	--model ~/.cache/qmd/models/hf_tobil_qmd-query-expansion-1.7B-q4_k_m.gguf \
	--budget 384 --passes 3 --json docs/bench/serve.json
./target/release/elastic bench serve --model <same> --budget 384 --passes 3 --evict none \
	--json docs/bench/serve-evict-none.json
./target/release/elastic bench serve --model <same> --budget 384 --passes 3 --evict dontneed \
	--json docs/bench/serve-evict-dontneed.json
./target/release/elastic bench serve --model <same> --budget 384 --passes 3 --warm fault \
	--json docs/bench/serve-warm-fault.json
```

The command exits non-zero when a run does not show what its mode requires.

## What one run does

1. Invalidates the file's cached pages, reads every tensor with `F_NOCACHE`, and hashes it. These are the reference hashes. The read's speed is also reported, as the SSD read rate on the machine at that moment.
2. Calls `Loader::open` with the budget and the default `Lru` policy. `open` invalidates the whole file, and `mincore` reads 0.0 MiB after it in every run.
3. Runs 3 passes. Each pass calls `get` on all 311 tensors in file order, hashes the guard's bytes through the mapping, and drops the guard. The timed window runs from the `get` call to the end of the hash. `getrusage` counts major faults around the hash alone.
4. Samples between gets, on the same thread. Each sample reads whole-file `mincore` through `Loader::resident_bytes`, the ledger's `charged`, `self_footprint()`, system free pages, and major faults. Samples are taken outside the timed window.
5. Counts bytes read from SSD from the loader's trace, as the length of every tensor that missed.

The hash is a 4-lane multiply-xor over 32-byte blocks. It runs at 8.5–14 GiB/s on bytes already in RAM, about 10 times the read rate, so the timed hash measures the touch and not the hash. An earlier byte-at-a-time version ran at 1.7 GiB/s and was the limiter, which the in-RAM figure caught.

### Why the sampler runs on every get

The PR 4 → 5 row of the design's deviation table forbids a whole-file scan concurrent with gets. The sampler therefore runs between gets, on the serving thread, so no get is in flight during a scan.

The stride is 1, which samples after every get. A whole-file `mincore` took 50 ms median here (33–184 ms). With 311 gets per pass, that adds about 16 s per pass, all outside the timed window, so a 3-pass run takes about a minute. A coarser stride misses the peak. Every stride-16 run read a maximum of 383.92 MiB for both `mincore` and `charged`. Every stride-1 run read exactly 384.00 MiB, the budget, because the one get that fills the last page fell between stride-16 samples. Sampling did not measurably change throughput. Stride 1 gave 0.88 GiB/s median (0.76–1.10) over 5 runs, and stride 16 gave 0.97 (0.33–1.16) over 5 interleaved runs. That gap is smaller than the spread.

## Results

`serve-loaded.json` is the median stride-1 run (run 3) from these loaded runs. Its criteria:

| criterion | value | limit | result |
|---|---|---|---|
| file / budget | 3.185 | ≥ 3.0 | pass |
| hash mismatches, all passes | 0 | 0 | pass |
| max sampled `mincore` | 384.00 MiB | ≤ 386 MiB (budget + 2 MiB) | pass |
| max `charged` | 384.00 MiB | ≤ 384 MiB | pass |
| footprint growth | 6.3 MiB | ≤ 64 MiB | pass |
| GiB/s from SSD through the touch | 0.884 | ≥ 1.2 | **fail** |
| major faults / pages touched | 0 / 234,663 | ≤ 1% | pass |

| pass | misses | SSD MiB | get ms | touch ms | GiB/s | major faults | pages touched |
|---|---|---|---|---|---|---|---|
| 1 | 311 | 1217 | 985 | 464 | 0.82 | 0 | 78,221 |
| 2 | 311 | 1217 | 920 | 271 | 1.00 | 0 | 78,221 |
| 3 | 311 | 1217 | 1037 | 359 | 0.85 | 0 | 78,221 |

Every get misses because a cyclic sweep of 1217 MiB through a 384 MiB LRU never finds a tensor still resident. The loader therefore reads the whole file from SSD on every pass.

All 16 predicate runs, each with 3 passes, as median (range):

| set | runs | GiB/s | reference `F_NOCACHE` GiB/s | get s per GiB | touch µs per page | max `mincore` MiB | major faults | mismatches |
|---|---|---|---|---|---|---|---|---|
| game running, stride 1 | 3 | 1.05 (0.77–1.12) | 1.51 (1.47–1.59) | 0.74 (0.71–0.91) | 3.3 (2.9–6.0) | 384.00 | 0 | 0 |
| game running, stride 16 | 3 | 1.05 (0.98–1.10) | 1.53 (1.20–1.72) | 0.72 (0.68–0.74) | 3.5 (3.4–4.2) | 383.92 | 0 | 0 |
| game closed, stride 1 | 5 | 0.88 (0.76–1.10) | 1.55 (1.32–1.57) | 0.83 (0.70–0.98) | 4.7 (3.2–6.0) | 384.00 | 0 | 0 |
| game closed, stride 16 | 5 | 0.97 (0.33–1.16) | 1.55 (1.07–1.64) | 0.76 (0.66–1.71) | 4.1 (3.1–20.5) | 383.92 | 0 | 0 |

Footprint grew 5.7–6.8 MiB in every run. That is less than the 8 MiB bounce buffer that `read_pages` allocates for each read and frees after it. `charged` never passed 384.00 MiB.

## Machine state

The machine was not quiet for any run, and nothing the bench could do would make it quiet.

- Apple M3, 16 GB, macOS 26, 8 cores.
- **The first 6 runs** (21:57–22:01) ran while a League of Legends match was in progress. The `LeagueofLegends` game process was running, and the load average was 8–13.
- **The last 10 runs and the control** (22:12–22:19) started once the game process exited. The League client, which shows the lobby after a match, kept running and used about 2.5 cores. WindowServer, `kernel_task`, `mediaanalysisd`, and Chrome added more. The load average was 17–65.
- Pressure was `warn` for 13 of 16 predicate runs and `normal` for the rest and for the control.
- Swap held 10.7–11.7 GB of a 12 GB swap file throughout. System free memory fell to 14–113 MiB during runs.
- Another agent's `loader_real` test reads the same model file. Its `MS_INVALIDATE` and reads would change this bench's `mincore` readings. The game-closed runs waited until no such process was running, and a once-per-second watcher logged none during any of them. The game runs had no watcher. No sample in them read above the budget.

## What limits throughput

The SSD read path on a loaded machine sets the rate, and that path itself barely clears 1.2 GiB/s here.

- **The time per pass splits about 3 to 1 between `get` and the touch.** `get` covers victim invalidation and the tensor's `pread`. It took 0.70–0.98 s per GiB, which is 1.0–1.4 GiB/s. The touch faults in each 16 KiB page from the buffer cache at 3–6 µs per page, about 3–5 GiB/s. Major faults were 0, so the touch never waited on the SSD.
- **The reference `F_NOCACHE` read ran at only 1.07–1.64 GiB/s.** That read does no eviction and no page-cache work. It is the SSD's read rate on this machine at this moment.
- **`elastic bench warm --warm pread --evict ms-invalidate`, run right after the predicate runs, gave 1.22–1.79 GiB/s** (3 trials) for `pread` plus touch over a whole 1 GiB file, with eviction at 108–110 ms per GiB. [`warm.md`](warm.md) measured 2.70 GiB/s and 69 ms per GiB on a quiet machine, and 110 ms per GiB under a 4 GiB memory hog. The machine was in the memory-hog regime for these runs.
- **The arithmetic agrees with the measurement.** At `pread` 1.5 GiB/s, eviction 0.11 s per GiB, and touch 4 GiB/s, one GiB costs 0.67 + 0.11 + 0.25 = 1.03 s, which predicts 0.97 GiB/s. The quiet-machine figures from `warm.md` predict 1/(0.37 + 0.07 + 0.25) = 1.45 GiB/s, which would pass.

The design's PR 1 row already says the 1.2 GiB/s floor applies to a machine without a hog, because page reclaim limits `pread` under one. At the time, the plan was a rerun on a quiet machine, with pressure `normal` and swap mostly empty. The passing rerun at the top of this file was quieter (no game, load average about 2) but still at warn pressure with 9.5 GB of swap, so it did not fully meet that condition. Stage 3 must measure throughput against the loaded state instead (#21).

## Controls

The design's rule is that a run is void unless the controls fail as required.

| control | how it runs | required | result |
|---|---|---|---|
| no eviction | `--evict none`: the loader's budget is the file size, and the criteria still use 384 MiB | `mincore` peaks above 3 × 384 = 1152 MiB | **holds**, 1217.36 MiB at `normal` pressure ([`serve-evict-none.json`](serve-evict-none.json)) |
| `MADV_DONTNEED` eviction | `--evict dontneed` | fails the `mincore` bound | not run in these loaded runs; run after #19, and it holds (top of file) |
| fault warming | `--warm fault` | fails the throughput and fault bounds | not run in these loaded runs; run after #19, and it holds (top of file) |

The no-eviction control was written as `--evict none --budget 384`, not as `--budget <file size>`. With the budget set to the file size, the `mincore` bound would compare against the file size and pass. Keeping 384 MiB as the stated budget makes the comparison the one the design asks for.

The same control run during the game is void. Its `mincore` peaked at 1044.89 MiB, below 1152. The kernel took `pread`-warmed pages under pressure, and passes 2 and 3 took 46,878 and 57,048 major faults on tensors the ledger still counted as resident. The design lists this stealing as an open unknown. It also exposes the loader gap described below.

`Loader` has no way to change its eviction or warm syscall from outside, and this PR does not change the loader. The proposed bench-only option, in `src/loader/mod.rs`:

```rust
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Paths { pub evict: EvictCall, pub warm: WarmCall }
pub enum EvictCall { #[default] Invalidate, DontNeed }
pub enum WarmCall { #[default] Pread, Fault }

impl Loader {
	pub fn open(path, budget, policy) -> Result<Self, LoadError> { Self::open_with(path, budget, policy, Paths::default()) }
	#[doc(hidden)]
	pub fn open_with(path, budget, policy, paths: Paths) -> Result<Self, LoadError>;
}
```

`Invalidation::run` would match on `paths.evict` and call a new ranged `Mapping::advise_range(range, MADV_DONTNEED)` in place of `invalidate`. `read_pages` would return at once under `WarmCall::Fault`. `open` keeps its whole-file `MS_INVALIDATE` in every mode, so each control still starts cold. The default path does not change. The bench would then add `dontneed` to `--evict` and a `--warm fault` flag, and `Evict::holds` would require the named criteria to fail.

## Loader gap found

A `get` that hits does not check whether the kernel took the tensor's pages. Section 3 of the design says a resident `get` "run[s] `mincore` over the range" and re-warms any gap with `pread`. In the code, `Residency::admit` in `src/loader/ledger.rs` returns `Hit { rewarm }` only from runs that an earlier `Loader::audit` recorded, and nothing in the serving path calls `audit`. A tensor whose pages were stolen is therefore served through major faults at fault speed, with no re-read. The game-time control shows the effect: 46,878 and 57,048 major faults in its two hit-only passes, 60% and 73% of the pages touched. The 384 MiB predicate runs never hit, so the gap does not affect their result. It will affect Stage 3 and any workload that revisits tensors under pressure. The deviation table does not record dropping the per-hit `mincore`, so this is either a bug or an unrecorded deviation.

## Stage 3: the hit path and resizes on the real file

Unit 3 of the [stage 3 design](../design/stage3-elastic.md) checks #21 items 3 and 4 on this file with `--pattern hot`, and measures the hit probe's cost from #18.

**Verdict: item 3 is met. Item 4 is met under a changed error gate, and fails the design's gate as written.** The hot runs passed every criterion in 3 of 3 runs. They read back every stolen page with 0 major faults, and every hit pass hit on all 311 gets. The resize runs kept every byte right, and their quiescent `mincore` stayed within its bound in 6 of 6 runs, which the `MADV_DONTNEED` control breaks by 890 MiB. Under the design's gate, "no errors other than `Pinned`", all three of the first resize runs failed, with 12–32 `TooLarge` errors each. Every one was refused at the 128 MiB floor, because a shrink landed between a client's budget check and its `get` of a 167 or 243 MiB tensor. The loader answered correctly, and no client can close that window. A separate commit therefore also allows `TooLarge` refused at a budget below the full one, [as described below](#the-error-gate-changed), and three new resize runs pass under it. A later scan with the clients suspended shows that the budget also holds in the middle of a `get`, in 266 of 266 shrinks ([the transient bound](#results-a-frozen-scan-the-transient-bound)).

### What a hot client does

Each client loops over a hot set. The hot set holds the tensors, in file order, that fit the budget the client read at the start of the pass, taken first-fit. First-fit matters here: the file's first tensor, `output.weight`, is 243 MiB, larger than the 128 MiB floor, so a plain prefix would be empty at the floor. Every `get`'s bytes are hashed through the mapping and checked against an `F_NOCACHE` reference read, as in the sweep.

**Item 3, `run_hot`.** One client, a 1536 MiB budget over the 1223 MiB file, so all 311 tensors are hot. Pass 1 is cold. Pass 2 hits with nothing stolen, which times the hit probe. Before passes 3 to 5, the bench invalidates one page in every 4 of the tensors' pages through its own mapping, 19,478 pages or 304 MiB, and checks with `mincore` that they left RAM. The loader's probe must find them and read them back. The machine's own pressure would steal too few pages, and too irregularly, to test this.

**Item 4, `run_resize`.** Two clients, while a third thread calls `set_budget` alternately with 128 and 1024 MiB every 200 ms for 60 s, with the period as its deadline. After each call returns, the thread reads whole-file `mincore` once while the clients run. It then takes a write gate, which waits until both clients have dropped their guards, and reads `mincore`, `charged`, and `pinned` again. The bound applies only to that quiescent reading. The loader counts the bytes it reads back for stolen pages (`Loader::reread`), which the bench and stage 3's hold client both report. A frozen reading, taken with the clients suspended, was added later and is held to the bound too ([method](#results-a-frozen-scan-the-transient-bound)).

### Results: hot pattern (item 3)

Each run is 5 passes of 311 gets.

| run | hash mismatches | errors | hit rate, passes 2–5 | stolen per pass | read back per pass | major faults, passes 3–5 | clean hit µs per page | `output.weight` hit | result |
|---|---|---|---|---|---|---|---|---|---|
| main 1 | 0 | 0 | 1244 / 1244 | 304.34 MiB | 304.34 MiB | 0 | 0.291 | 3.92 ms | **PASS** |
| main 2 | 0 | 0 | 1244 / 1244 | 304.34 MiB | 304.34 MiB | 0 | 0.310 | 4.36 ms | **PASS** |
| main 3 (`serve-hot.json`) | 0 | 0 | 1244 / 1244 | 304.34 MiB | 304.34 MiB | 0 | 0.301 | 3.89 ms | **PASS** |
| control: fault warm (`serve-hot-warm-fault.json`) | 0 | 0 | 1244 / 1244 | 304.34 MiB | **0** | **19,478 per pass** | – | – | holds |

Pass 1 misses all 311 gets in every run. The hit-rate counter therefore reads 0 when nothing is resident, so its 100% on later passes is not a stuck counter.

**The hit probe's cost (#18).** A hit that reads nothing back costs 0.29–0.31 µs per 16 KiB page over 635 gets per run, which is 16–24% more than the 0.25 µs that #18 estimated on synthetic files. A hit on `output.weight` (15,580 pages) takes 3.9–4.4 ms. A whole hit pass over 1217 MiB spends 22–24 ms in `get`, and 54–66 ms hashing the same bytes, so the probe costs about 40% of one in-RAM read of the bytes it guards. These figures are the whole `get`: the probe, one lock, and one ledger lookup. The lock and lookup are constant per call, so the per-page cost is the probe's (inferred; not profiled). This settled the cost #18 asked about on the real file. [The sampled hit probe](#the-sampled-hit-probe-18) below limits it.

**The rewarm's cost.** A steal pass spends 1.49–1.60 s in `get`, against 22–24 ms for a clean hit pass. That is 304 MiB read back in 19,478 single-page `pread`s, about 77 µs per page or 0.2 GiB/s. The fault control spends 1.54–1.55 s in its hashes for the same 19,478 pages faulted from disk, about 79 µs each. The SSD's latency for a lone 16 KiB read sets both. With gaps this scattered, the rewarm is no faster than faulting. What it buys is that the guard is never returned over pages that are out of RAM, so the bytes the client reads never wait on the disk. A steal of long contiguous runs would read back far faster. These steals are the worst case.

**The fault control.** With `--warm fault`, a rewarm reads nothing. The bench's re-read counter stays at 0 and every stolen page faults inside the hash, 19,478 per pass, exactly the pages stolen. That shows the zero major faults and the matching re-read count of the main runs come from the rewarm. No gated criterion targets this path, because the design's gates for this unit do not include major faults, so the control's verdict is this evidence rather than a failed bound.

### The sampled hit probe (#18)

A hit now probes a tensor of more than 128 pages by sampling 32 random pages, one `mincore` each, and probes the whole tensor only if a sample is out of RAM. 142 of the 311 tensors (73,528 of 78,221 pages) take that path; the rest are probed whole as before. The question was whether a hit gets cheaper without giving back the stolen-page fix from #19.

**Verdict: a hit over resident weights is about 7x cheaper, and dense steals are still read back in full.** The probe's cost no longer grows with the tensor. A sparse steal can go unseen, and its pages then fault in, at no measurable cost to the pass.

All runs are on the model clone, `--budget 1536 --pattern hot --passes 5`, with base (`origin/main`, `558ac74`) and the sampled build alternated under `/tmp/elastic-bench.lock`. The machine was loaded: pressure `warn`, 14.7–15.9 GB of swap, a load average of 7–16, and another agent's churn-and-build stress test running.

| measure | base | sampled |
|---|---|---|
| clean hit pass (pass 2, nothing read back), `get` time | 28, 62, 196 ms | 4.7, 4.7, 9.3, 14 ms |
| `output.weight` (15,580 pages), clean hit | 4,950, 8,590, 10,453 µs | 34, 36, 59, 2,121 µs |
| `--steal-every 4` passes that read back every stolen page | 15 / 15 | 15 / 15 |
| `--steal-every 16`, stolen / read back / major faults per pass | 76.1 / 76.1 MiB / 0 | 76.1 / 55–68 MiB / 512–1,326 |
| `--steal-every 16`, `get` + touch per pass | 897–910 ms | 897–924 ms |
| `--steal-every 64`, `get` + touch per pass | 205–217 ms | 207–602 ms (one outlier, 219 median) |

Runs whose pass 2 lost pages to the kernel are left out of the first two rows: two base runs and one sampled run read back 39–309 MiB there. The 2,121 µs hit read nothing back and is shorter than a full probe of that tensor, so it is most likely a thread preempted at a load average of 14 (a guess). The arithmetic matches the best clean pass: 142 tensors × 32 samples × about 0.8 µs, plus 4,693 pages probed whole at 0.25 µs, is about 5 ms, against 4.7 ms measured. Before, the clean hit pass's `get` time was 18–61% of the hash of the same bytes. Now it is 5–7%. Each sampled hit is bounded by its 32 `mincore` calls.

**Dense steals.** At `--steal-every 4` a quarter of every tensor's pages is gone. That steal goes unseen with probability 0.75^32 = 1e-4 per tensor, and every sampled pass read back all 304.3 MiB with 0 major faults from the steal. The 794–1,028 faults in two sampled passes and 5–5,261 in seven base passes came with extra read-back beyond the 304.3 MiB, which is the kernel stealing more pages during the pass. `docs/bench/serve-hot-sampled.json` holds the median sampled run.

**Sparse steals are the cost.** At one page in 16 or 64, the sample misses some tensors, and their stolen pages fault in when the hash reads them: the unread bytes match the faults page for page (8 MiB unread, 512 faults). The pass takes the same time in both arms, because a scattered page costs the same to fault as to `pread` alone (79 against 77 µs above). Sample positions come from a counter that starts at 0 in each loader, so runs repeat exactly; `serve-hot-sampled-sparse.json` is one.

**Steals by the kernel itself.** Three more runs per arm used `--steal-every 0 --passes 60` while `elastic bench alloc --mib 3072 --hold-ms 1500` looped beside them. That pushed pressure to `warn`, once to `critical`, and swap to 17.6 GB. The kernel took pages in bursts. The sampled build read back 48, 147 and 67 MiB in its three bursts, and base read back 4–958 MiB in six. Both arms also faulted in such passes, sampled 110 MiB and base 257 MiB, because pages stolen while the hash runs fault whatever the probe found. With so few bursts, this does not compare the two arms' read-back ratios. It does show that the sampled probe finds the kernel's steals and reads them back (`serve-hot-sampled-kernel.json`).

### Results: resizing under two clients (item 4)

Each run lasts 60 s, from 1024 MiB down to 128 and back. These first runs were judged by the design's gate, at commit `c006f13`, whose `serve-resize.json` and `serve-resize-evict-dontneed.json` hold main 1 and the control. The files now hold the runs under the changed gate.

| run | resizes | hash mismatches | `TooLarge` (at the floor) | `Pinned` | quiescent `mincore` over `budget + still_pinned + 2 MiB`, max | at 128 MiB: quiescent `mincore` | `set_budget` to 128 ms | met deadline | result |
|---|---|---|---|---|---|---|---|---|---|
| main 1 | 91 | 0 | 32 (32) | 1,581,609 | −2.08 MiB | 125.5 (23.9–127.9) | 38.9 (6.5–51.6) | 91 / 91 | **FAIL**: errors |
| main 2 | 85 | 0 | 12 (12) | 24 | −2.16 MiB | 127.2 (7.3–127.8) | 42.0 (2.5–73.5) | 85 / 85 | **FAIL**: errors |
| main 3 | 104 | 0 | 27 (27) | 1,785,941 | −2.06 MiB | 126.5 (121.8–127.9) | 39.4 (12.0–59.5) | 104 / 104 | **FAIL**: errors |
| control: `MADV_DONTNEED` | 215 | 0 | 121 (121) | 572,575 | **+889.6 MiB** | **1019.6** (1019.6–1019.6) | 6.5 (1.9–17.2) | 215 / 215 | holds: the bound fails |

Medians, with ranges in parentheses. There were 0 other errors in every run. The clients made 109,000–137,000 good `get`s per run, 78–86% of them hits.

**The memory bound holds at every quiescent point.** After each shrink, with both clients between `get`s, `mincore` read at most 127.9 MiB, and `charged` matched it exactly in every step. `still_pinned` reached 115–118 MiB when a client held `output.weight` or `token_embd.weight` through a shrink. The guard's drop then evicted it before the gate opened. Under `DONTNEED`, `charged` fell to the floor just the same but `mincore` stayed at 1019.6 MiB, because `DONTNEED` leaves clean file pages in RAM. The bound therefore detects a loader that uncharges without evicting.

**The concurrent reading's excess is a double count, not an overshoot.** The reading taken right after `set_budget` returns, with both clients running, exceeded `128 + still_pinned + 2 MiB` in 11–17 of 43–52 shrinks per run, by at most 19.1–24.3 MiB. A whole-file `mincore` takes about 40 ms, and in that time the clients evict and warm tensors of up to 9.8 MiB each, so the scan can count a victim's pages before they leave and the new tensor's after they arrive. A scan that no client can change while it runs [settles this](#results-a-frozen-scan-the-transient-bound): at the same points, with the clients suspended, `mincore` never exceeded the bound in 266 shrinks.

**Why `TooLarge` happens, and why it is not a loader bug.** A client takes its hot set at 1024 MiB, which holds `output.weight` (243 MiB) and `token_embd.weight` (167 MiB). Before each `get` it skips any tensor larger than the current budget, but `set_budget` can land between that check and the admission. The loader then refuses with `TooLarge` and changes nothing, as its contract says. Each error records the budget it was refused at, and all 71 in the main runs were refused at 128 MiB. No client-side check can close the window, because the budget can change after any check. Stage 3's hold client in `elastic run` takes its tensors the same way, so the end-to-end gate in section 4, which counts every error but `Pinned`, will see the same race whenever a shrink lands during a pass.

### Results: a frozen scan (the transient bound)

**Verdict: the budget holds transiently. No overshoot was found, so no issue is filed.** In 5 of 5 runs, the frozen reading after `set_budget` returned stayed within `128 + still_pinned + 2 MiB` in 266 of 266 shrinks, at most −2.0 MiB. At the same shrinks the concurrent reading exceeded the bound in 77, by up to 42.3 MiB. The read-first control, which holds the victims and the new tensor in RAM at once, broke the frozen bound in 10 of 55 and 4 of 56 shrinks, by up to 7.4 MiB, while its quiescent bound held. The frozen scan sees an overshoot that lives inside a `get`, which the quiescent reading cannot see.

**Method.** `--resize-every` now reads `mincore` three ways after each `set_budget` returns (`src/bench/serve/freeze.rs`):

- *Concurrent*, with the clients running, as before. It is reported but not judged.
- *Frozen*. The resizer suspends both clients with Mach `thread_suspend`, wherever they are. It waits until neither is on the CPU or in an uninterruptible wait, then scans the whole file twice. It accepts the count when the two scans agree, and then resumes the clients. The scan allocates nothing and takes no lock, because a suspended client can hold either one. It is held to the bound.
- *Quiescent*, through the gate that waits for both clients to drop their guards, as before.

The concurrent and frozen readings swap order from one shrink to the next. During each shrink, a fourth thread also freezes the clients and the resizer at a uniform random delay within the previous shrink's duration. If `set_budget` is still running, that scan is held to `charged_before + pending_before + 2 MiB`. These are the bytes charged when the shrink took the lock, plus the bytes that other clients had uncharged by then but not yet invalidated. `Resize` now reports both.

**Why the freeze cannot invent an overshoot, and what it can miss.** A suspended thread finishes the syscall it is in and stops before its next instruction. The freeze scans only once every thread has stopped and two scans agree, so it reads a state the process really reached. Only the kernel's page reclaim can change the file's pages after that, and reclaim only removes pages, so a frozen reading can be low but never high. The freeze lands at arbitrary points of a `get`: between the victims' `msync` and the tensor's `pread`, between `pread` chunks, while a guard is held, or while a client waits on the lock. A `pread` in progress finishes, which only adds pages, so an overshoot during a read is still there at the scan. An `msync` in progress also finishes, which removes pages. An excess made only of pages inside an `msync` that is already running is therefore missed. It is seen only when a freeze lands before that `msync` starts. This is why the quiescent gate, or a barrier in the client loop that waits for the current `get` to finish, would not answer the question: either one samples only between `get`s, where a transient overshoot has already ended.

**The control.** `--order read-first` (`loader::Order::ReadFirst`, test-only) makes a cold admission read the tensor before it evicts the victims. While that read runs, RAM holds both sets of pages, and the excess is gone before the `get` returns. That is the overshoot the question is about, made on purpose. The frozen bound failed in both control runs, and in a prototype run too (9 of 54, +5.6 MiB). The quiescent bound held in all three, at −2.0 to −2.1 MiB. The concurrent reading exceeded the bound in the control at about the same rate as in the main runs (25 of 55 and 21 of 56, against 13–19 of 52–55), so it cannot tell the two apart. The frozen reading can: 0 of 266 against 14 of 111. A unit test (`a_frozen_scan_sees_a_read_before_its_eviction`) makes the same check on the synthetic file: 14.0 MiB frozen with read-first against 8.0 MiB as built, with a 12 MiB bound.

| run | shrinks | frozen over bound | frozen max excess MiB | concurrent over bound | concurrent max excess MiB | in-flight samples (max vs `charged_before + 2 MiB`) | quiescent max excess MiB | result |
|---|---|---|---|---|---|---|---|---|
| main 1 (`serve-resize-frozen.json`) | 55 | 0 | −2.0 | 14 | 25.8 | 30 (−241 MiB) | −2.1 | **PASS** |
| control: read first (`serve-resize-order-read-first.json`) | 55 | **10** | **+6.2** | 25 | 33.0 | 30 (−232 MiB) | −2.0 | holds: the frozen bound fails |
| main 2 | 53 | 0 | −2.0 | 13 | 31.5 | 30 (−195 MiB) | −2.3 | **PASS** |
| control: read first | 56 | **4** | **+7.4** | 21 | 30.3 | 28 (−412 MiB) | −2.0 | holds: the frozen bound fails |
| main 3 | 53 | 0 | −2.1 | 19 | 31.0 | 31 (−378 MiB) | −2.1 | **PASS** |
| main 4 | 52 | 0 | −2.0 | 17 | 35.1 | 29 (−120 MiB) | −2.3 | **PASS** |
| main 5 | 53 | 0 | −2.0 | 14 | 42.3 | 28 (−412 MiB) | −2.1 | **PASS** |

There were 0 hash mismatches and 0 unexplained errors in every run. Each run made 33,700–40,800 good `get`s and 102–112 resizes, and every shrink but one met its deadline. A freeze held the clients a median 76–81 ms (55–131 ms), the two scans plus the settling. In all 957 freezes, the first pair of scans agreed.

**The in-flight check is weak.** No in-flight sample exceeded `charged_before + 2 MiB`, a stricter bound than the one now gated. Review pointed out that a correct loader can exceed it by another client's eviction in flight, so the gate now adds `pending_before`. A recheck run on that build passed every criterion: frozen 0 of 54, in flight 0 of 29, and concurrent 20 of 54 over the bound. It ran at 00:42 UTC with pressure normal and 13.9 of 15.4 GB of swap in use. The closest was still 120 MiB under it, and the medians were 470–670 MiB under. A shrink to the floor evicts in a few large `msync` calls, and a freeze that lands inside one waits for it to finish, so most samples see the shrink's eviction already done. They do show that no cold admission refilled RAM while a shrink ran, which the loader's rule forbids. They do not test the bound near its limit.

**What the numbers rest on.** Questions from the benchmark checklist:

- *Errors.* Every run counted hashes and errors, and both were 0.
- *Did the work happen.* At the floor, the frozen reading had a median of 122–125 MiB and the quiescent one 125–126 MiB. The frozen reading reached 152–243 MiB when a client held a large tensor through the shrink, which `still_pinned` covers. The control shows that the frozen scan reads a client's state mid-`get`. The unit test `a_frozen_thread_makes_no_progress_and_resumes_after` shows that a suspended thread gets no CPU.
- *Reproducibility.* There were 5 main runs and 2 controls, alternated as M C M C M M M, plus 4 earlier prototype runs with the same result.
- *Relevance.* The runs used the real file and serve's sizes: 1024 ↔ 128 MiB every 200 ms for 60 s.

A shrink took a median 103–120 ms, against about 40 ms in the earlier sets. Pressure was at warn during these runs and normal during the earlier ones. That is the likely reason (inferred, not profiled).

### The error gate, changed

The gate now counts every `get` error except `Pinned` and a `TooLarge` refused at a budget below the run's full budget. A `TooLarge` at the full budget still fails, because no shrink explains it, and so does every I/O or format error. The loader reports the budget it refused at, and the bench compares it with the full budget. Both refusals are the loader's documented answer to a resize racing a `get`, and both change nothing. The rerun, on the same clone and machine 4 minutes later:

| run | resizes | hash mismatches | `TooLarge` (at the floor) | `Pinned` | quiescent `mincore` over `budget + still_pinned + 2 MiB`, max | at 128 MiB: quiescent `mincore` | `set_budget` to 128 ms | met deadline | result |
|---|---|---|---|---|---|---|---|---|---|
| main 1 (`serve-resize.json`) | 94 | 0 | 34 (34) | 1,573,239 | −2.05 MiB | 127.1 (118.5–128.0) | 46.8 (0.0–85.3) | 94 / 94 | **PASS** |
| main 2 | 101 | 0 | 21 (21) | 1,595,759 | −2.13 MiB | 127.0 (118.2–127.9) | 39.7 (3.4–59.8) | 101 / 101 | **PASS** |
| main 3 | 69 | 0 | 16 (16) | 1,578,610 | −2.00 MiB | 127.5 (0.0–128.0) | 40.6 (11.4–54.1) | 69 / 69 | **PASS** |
| control: `MADV_DONTNEED` (`serve-resize-evict-dontneed.json`) | 232 | 0 | 52 (52) | 566,147 | **+889.6 MiB** | **1019.6** (1009.0–1019.6) | 5.9 (1.7–21.9) | 232 / 232 | holds: the bound fails |

There were 0 other errors. The clients made 117,000–168,000 good `get`s per run, 78–89% of them hits. Quiescent `charged` again matched `mincore` exactly at every step of the main runs. The concurrent reading exceeded the floor's bound in 9–16 of 35–51 shrinks, by at most 19.1–21.3 MiB, as in the first set. Pressure was normal at every step, and swap held 12.02–12.08 GB and did not grow.

**`Pinned` errors spin.** While one client pins a large tensor through a shrink, every `get` of the other is refused with `Pinned` at once, and the client loops straight back. That gave up to 1.8 million refusals per run, and 24 in the first set's main 2, where the timing did not line up. The design allows these. The hold client in `elastic run` should back off after a `Pinned` refusal rather than spin.

**The schedule ran slower than 200 ms.** The resizes ran a median 515–570 ms apart over both sets, with gaps up to 4.1 s, so each main run made 69–104 resizes, not 300. The quiescent gate is the cause: it waits for both clients to drop their guards, a median 270–500 ms. A client between a cold read of a 243 MiB tensor and its hash holds the gate that long, and a client spinning on `Pinned` keeps re-taking it. The `DONTNEED` controls, whose evictions cost nothing, managed 230–241 ms. Every resize met its deadline.

### Machine state

The frozen-scan runs ran on 2026-11-27, 00:12–00:20 UTC (four prototype runs at 00:06–00:11), on the same M3 with 16 GB. Swap held 13.0–13.6 GB of a 14.3 GB swap file and fell slightly during the session. Pressure was at warn at every step, and the load average was 6–12 because other agents were running on the machine. Each run held `/tmp/elastic-bench.lock` and used an APFS clone of the model (`cp -c`, checked with `cmp`), as below. `pgrep` found no `loader_real` process at the start or end of any run.

The earlier item 4 sets:

The runs ran on 2026-11-26, 06:22–06:27 and 06:30–06:35 for the rerun, on the M3 with 16 GB, with no game running, though the Riot Client was open. Other agents were building and running benches on the machine, and the load average was 4.4–8.3. Pressure was normal at every pass and every resize step. Swap held 12.02–12.39 GB of a 13.3 GB swap file, and did not grow during any run. Each run held `/tmp/elastic-bench.lock`, which serializes the swap-sensitive benches on this machine, and waited for the other agents' `elastic bench pair` runs to release it.

The runs used an APFS clone of the model (`cp -c`), which has identical bytes, verified with `cmp`, but its own vnode and so its own page cache. Other agents' `loader_real` tests open the original path. Their reads and whole-file invalidations change this bench's `mincore` readings and steal its pages. In an earlier set on the original path, one resize run's quiescent `mincore` read up to 1223 MiB at a 1024 MiB budget while `loader_real` ran, and two hot runs read back up to 850 MiB for 304 MiB stolen. That set is discarded. A once-per-second watcher logged `loader_real` during two resize runs of each set, against the original path only.

### How to run it

```
cp -c ~/.cache/qmd/models/hf_tobil_qmd-query-expansion-1.7B-q4_k_m.gguf /tmp/model.gguf
./target/release/elastic bench serve --model /tmp/model.gguf --budget 1536 \
	--pattern hot --passes 5 --json docs/bench/serve-hot.json
./target/release/elastic bench serve --model /tmp/model.gguf --budget 1536 \
	--pattern hot --passes 5 --warm fault --json docs/bench/serve-hot-warm-fault.json
./target/release/elastic bench serve --model /tmp/model.gguf --budget 1024 \
	--pattern hot --resize-every 200 --floor 128 --seconds 60 --json docs/bench/serve-resize.json
./target/release/elastic bench serve --model /tmp/model.gguf --budget 1024 \
	--pattern hot --resize-every 200 --floor 128 --seconds 60 --evict dontneed \
	--json docs/bench/serve-resize-evict-dontneed.json
./target/release/elastic bench serve --model /tmp/model.gguf --budget 1024 \
	--pattern hot --resize-every 200 --floor 128 --seconds 60 \
	--json docs/bench/serve-resize-frozen.json
./target/release/elastic bench serve --model /tmp/model.gguf --budget 1024 \
	--pattern hot --resize-every 200 --floor 128 --seconds 60 --order read-first \
	--json docs/bench/serve-resize-order-read-first.json
```

`serve-resize.json` and `serve-resize-evict-dontneed.json` predate the frozen scan, so they have no `frozen` or `in_flight` fields.

`--steal-every` (default 4) sets the steal density of the hot pattern, and 0 turns stealing off.
