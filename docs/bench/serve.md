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
