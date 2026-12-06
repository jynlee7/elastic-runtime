# Stage 3 predicate: `elastic bench resize`

Stage 3 is done when, on a predicted game launch, the runtime shrinks before the game's first window, a second process can then allocate the target amount without swap growing, and the runtime grows back after the quit. This bench checks that predicate end to end with two processes, unit 7 of the [stage 3 design](../design/stage3-elastic.md). The gate is section 4's criteria over 5 alternated pairs: the main median at most 64 MiB, no main run over 256 MiB, and the control median at least 256 MiB, or the session is void.

**Verdict: not met. Stage 3 is not ticked, and the gate is unchanged.**

- **At the design's size (budget 5120 MiB, allocation 4096 MiB), the session fails on void runs.** All 3 runs gave up before Chess launched. After 60 s of warming, `mincore` read 2328–2783 of the 5120 MiB budget. Unit 2 ([pair.md](pair.md)) hit the same limit with both its C holder and the loader. With swap at 11.4 of 12.3 GB, the machine does not keep 5 GiB of a clean file resident.
- **A diagnostic session at a size the machine could hold (budget 2560 MiB, allocation 2048 MiB) is void.** Every main run passed every criterion. Each shrink ended 1.0–1.5 s before Chess's first window, and swap grew by 0 MiB in all 5 main runs. The control median was 86 MiB (0–1563), below the 256 MiB that lets the check fail, so the session proves nothing. The kernel absorbed the controls' allocations in the compressor, not in swap ([diagnosis](#why-the-controls-did-not-swap)).

Unit 7 cannot pass on this machine in its current state. The full-size session needs about 5 GiB of the file to stay resident, which needs swap headroom that this machine has not had all day.

## Results

### Session A: the design's size (`resize.json`)

`elastic bench resize` with its defaults: a 6091 MiB synthetic model with 291 tensors, budget 5120 MiB, floor 282 MiB (the largest tensor, chosen by `elastic run`), allocation 4096 MiB, 5 pairs. Run 07:04–07:07 on 2026-11-26, with 11470 of 12288 MiB swap in use, load average 3.7, and pressure at warn.

| # | arm | `mincore` after 60 s of warming (need ≥ 4608 MiB) | hold hits / misses / reread MiB | hold errors | result |
|---|---|---|---|---|---|
| 1 | control | 2783 | 2428 / 127 / 2402 | 0 | void |
| 2 | control, repeat | 2553 | 2600 / 118 / 2229 | 0 | void |
| 3 | main | 2328 | 2628 / 118 / 2229 | 0 | void |

3 void runs is more than 2, so the session fails. The bench stops a session at that point, because the rest cannot change the verdict.

### Session B, diagnostic: a 2.5 GiB budget (`resize-diag.json`)

**This session is a diagnostic, not the gate.** It used `--budget 2560 --alloc 2048` on the same synthetic model and floor. The shrink frees 2278 MiB. The allocation is 90% of that, as the design's 4096 MiB is 84% of its 4838 MiB. Run 07:08–07:12, starting with 11384 of 12288 MiB swap in use and load average 3.0–5.7. During run 1 the system added a swap file, and swap stood at 13091 of 14336 MiB at the end.

| # | arm | warm s | free at open | pressure open → peak | watcher ms from start / from `open` | `open` to window ms | shrink ms | shrink ended before window by ms | `mincore` at alloc | free at alloc | fill ms | **swap growth** | compressor growth | runtime SSD reads in alloc | quit latency ms | grow-back s | re-warm s (GiB/s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | control | 3.7 | 83 | warn → critical | 88 / 158 | 2229 | – | – | 2558 | 57 | 516 | **1563** | 2223 | 3292 | 82 | – | – |
| 2 | main | 3.5 | 67 | normal → warn | 78 / 107 | 1683 | 102 | 1473 | 282 | 1936 | 274 | **0** | 2509 | 0 | 10 | 3.02 | 3.1 (0.71) |
| 3 | control | 3.5 | 63 | normal → warn | 20 / 55 | 1474 | – | – | 2557 | 61 | 491 | **86** | 3860 | 1446 | 97 | – | – |
| 4 | main | 3.4 | 369 | normal → normal | 65 / 100 | 1525 | 90 | 1334 | 282 | 2268 | 231 | **0** | 0 | 0 | 27 | 3.04 | 3.3 (0.68) |
| 5 | control | 3.5 | 61 | normal → warn | 27 / 77 | 1519 | – | – | 2558 | 61 | 643 | **137** | 4043 | 581 | 64 | – | – |
| 6 | main | 3.5 | 600 | normal → normal | 114 / 148 | 1251 | 78 | 1025 | 282 | 2350 | 227 | **0** | 0 | 0 | 80 | 3.09 | 2.5 (0.80) |
| 7 | control | 3.4 | 86 | normal → warn | 19 / 57 | 1247 | – | – | 2547 | 64 | 382 | **57** | 4243 | 1606 | 73 | – | – |
| 8 | main | 3.5 | 394 | normal → normal | 12 / 40 | 1419 | 80 | 1298 | 282 | 2174 | 223 | **0** | 0 | 0 | 91 | 3.10 | 3.4 (0.65) |
| 9 | control | 3.5 | 66 | normal → warn | 48 / 75 | 1124 | – | – | 2558 | 14 | 440 | **0** | 3891 | 2632 | 65 | – | – |
| 10 | main | 3.5 | 165 | normal → normal | 117 / 148 | 1396 | 86 | 1162 | 282 | 2017 | 234 | **0** | 0 | 0 | 64 | 3.07 | 3.2 (0.69) |

All sizes are in MiB. Idle drift was 0 MiB in every run except run 5 (16 MiB). Compressor growth is the largest compressor reading in the swap window minus the first, read from the JSON samples. Every allocator reported a 2050 MiB footprint after its fill, so every allocation happened. The allocator started 119–145 ms after the first window, which is the bench's whole-file `mincore` read.

| criterion | value | limit | result |
|---|---|---|---|
| median swap growth, main runs | 0 MiB (0–0) | ≤ 64 MiB | pass |
| largest swap growth, main runs | 0 MiB | ≤ 256 MiB | pass |
| median swap growth, control runs | 86 MiB (0–1563) | ≥ 256 MiB, or the session is void | **fail: void** |
| valid main / control runs | 5 / 5 | ≥ 5 each | pass |
| void runs | 0 | ≤ 2 | pass |
| main runs whose shrink ended after the first window or missed its deadline | 0 | 0 | pass |
| main runs whose watcher saw the launch over 250 ms after Chess started | 0 | 0 | pass |
| main runs not back to full within grace + 0.5 s of the exit, or warming past 120 s | 0 | 0 | pass |
| runs whose final hold line shows a hash mismatch or a get error | 0 | 0 | pass |
| runs missing a required events line or mark | 0 | 0 | pass |
| shrinks with `mincore` at the window over floor + still pinned + 2 MiB | 0 | 0 | pass |

The bench prints the criteria as "shrink runs"; a main run is the shrink arm.

### Timing, from session B's main runs

- **Watcher latency** was 12–117 ms from Chess's process start (median 78 ms), and 40–148 ms from `open`. The watcher polls every 100 ms, so this is the poll interval plus the scan.
- **Shrink before the first window.** Each shrink of 2278 MiB took 78–102 ms with `met_deadline` true and 0 bytes still pinned, and ended 1025–1473 ms before Chess's first window. The first window came 1251–1683 ms after `open`. `mincore` at the window read exactly the floor, 282 MiB.
- **Quit latency** was 10–91 ms from `NOTE_EXIT` to the watcher's quit line, within the 100 ms poll.
- **Grow-back** came 3.02–3.10 s after Chess exited: the 3 s grace plus the quit latency. The re-warm then read the budget back in 2.5–3.4 s, at 0.65–0.80 GiB/s.

These numbers are unchanged. Session B took `t_exit` when the bench read Chess's exit event after `osascript` returned, which can be later than the exit. A late `t_exit` makes quit latency and grow-back read short, so both ranges are lower bounds. Since #119 a thread blocked on the event before the request stamps the exit when it happens, and `bench menu` uses the same quit. No full-size session has run since, so how far the old stamps lagged is not measured. A 3-pair check at `--size 1536 --budget 512 --alloc 256` on 2026-12-05 (load 3.8–11.9, swap 18.5–19.1 GiB in use) read quit latency 21–72 ms, positive in all 6 runs, and grow-back 3.03–3.06 s.

## Why the hold client hits and misses as it does

The hold client counts a `get` as a hit when the ledger holds the tensor, and as a miss when the ledger had to read it. `reread` is the length of every tensor that missed. Pages the kernel takes from a resident tensor and the hit path reads back are not misses and are not in `reread`.

- **Steady state is all hits.** A control run makes 2400–3250 hits and 115–129 misses. The misses are the first pass over a hot set that the warmer has not reached yet, and `reread` (2011–2402 MiB) is about that hot set read once. A main run has about 340 misses and about 5 GiB of `reread`. By size these are three hot sets read once each, inferred from the totals and not traced: the full set at start, the floor's tensor after the shrink, and the full set again after the grow, before the warmer reaches it.
- **The earlier 179 hits / 6405 misses were a bug, now fixed.** That manual run at a 768 MiB budget read about 1.4 GB/s. The hold client chose its hot set by byte length, but the ledger charges the pages a tensor touches. Skipped tensors left the chosen ones in separate runs, so the set overflowed the ledger by 160 KiB at 768 MiB. LRU then evicted each tensor just before the next pass read it. On the synthetic model, before the fix, a 15 s run with no game made 111 hits and 4467 misses and counted 18.5 GB as reread. The fix in `feat/elastic-run` (8fa4420) chooses the hot set by page span. Swap being nearly full played no part.
- **The kernel still takes the runtime's pages.** At the design's size `mincore` stayed at 2.3–2.8 GiB while the ledger charged about 5 GiB. The hit path reads those pages back, and the runtime's SSD reads show it. A control run read 581–3292 MiB from SSD during its 6 s allocation window, while a main run read 0.

## Why the controls did not swap

Unit 2 saw the same thing at 2048/1536, with a control median of 188 MiB. In session B, each control allocation found 14–86 MiB free. While the runtime held 2.5 GiB and re-read what the kernel took, the compressor grew by 2.2–4.2 GiB, more than the 2 GiB allocation. Pressure reached warn in every control, and critical in run 1. So the controls did hurt the system, but the kernel paid in the compressor and in the runtime's SSD re-reads, not in swap.

Run 1 is the exception. The session started with 904 MiB of swap free. Run 1 grew swap by 1563 MiB, reached critical pressure, and made the system add a swap file. The later controls ran with that extra file in place, and swap grew by 0–137 MiB. The main runs after it showed 0 compressor growth in 4 of 5 runs. In run 2, the first main run, the compressor grew by 2509 MiB because the machine was still settling after run 1, which left only 67 MiB free at `open`. Swap still grew by 0 MiB.

A control median of at least 256 MiB needs an allocation the compressor cannot absorb. That means the design's 4 GiB, or more. It in turn needs the runtime to keep 5 GiB resident first, and session A shows this machine cannot do that today. Unit 7 needs a rerun at 5120/4096 with swap headroom. Freeing about 5 GB of what other processes hold before the session would do it. The bench cannot do that itself.

## Vetting the numbers

- **Limiter.** Session A's limit is the warm: the machine would not keep more than about 2.8 GiB of the file in RAM. Session B's limit for the controls is the compressor, which absorbed allocations that would otherwise have swapped.
- **Tuning.** Both arms are the same release build and the same `elastic run`. They differ only by `--paused`, as the design requires.
- **Errors.** Every run's final `hold` line reads 0 hash mismatches, 0 `get` errors and 0 `too_large_after_shrink` (any other value fails the run). Every events file has its launch, quit and final hold lines, and every main run has both resizes.
- **Repeatability.** 5 alternated pairs, starting with a control. Main runs read 0 MiB of swap growth in 5 of 5. Controls spread from 0 to 1563 MiB, which is why the gate uses a median.
- **Did it happen.** Every allocator reported its 2050 MiB footprint. `mincore` at the window read the floor after every shrink and the budget in every control. Chess launched, showed a window and quit through an Apple Event in all 10 runs, and was never killed.

## How to run it

```
cargo build --release
./target/release/elastic bench resize --json docs/bench/resize.json
```

The defaults are the design's: a 6144 MiB synthetic model written to `$TMPDIR` and deleted at the end, `--budget 5120`, `--alloc 4096`, `--pairs 5`, and `elastic run`'s own floor. `--model` uses an existing file, which the bench does not delete. The command exits non-zero unless the verdict is Pass.

Every session in this document ran under `/tmp/elastic-bench.lock`, so no other bench shared the machine between its alternated arms. A wrapper quit Chess and killed any `elastic run` and allocator child on exit:

```
until mkdir /tmp/elastic-bench.lock 2>/dev/null; do sleep 10; done
trap 'pkill -x Chess; pkill -f "$PWD/target/release/elastic (run|bench alloc)"; rmdir /tmp/elastic-bench.lock' EXIT
./target/release/elastic bench resize --json docs/bench/resize.json
```

The bench itself also stops Chess, the runtime and the allocator on every exit path it controls. The wrapper covers Ctrl-C.

### The memory preflight

Before it writes a file or starts a process, the command reads swap in use, installed RAM and the free, speculative and purgeable page counts. It refuses a session the machine cannot hold. The sessions above ran for minutes and then went void, and this check would have stopped them at the start. The refusal names the numbers, how much to free, the largest processes you own by footprint, and the override:

```
./target/release/elastic bench resize --skip-memory-check
```

The rule is `swap in use + (budget + alloc - cheap room) <= RAM`. Cheap room is free + speculative + purgeable, read from the `vm.page_*_count` sysctls, which `host_statistics64`'s rate limit does not touch. The bound is inferred from the recorded sessions: three that started at 10.5-11.2 GiB of swap at 5120/4096 all went void, and two that held 2-2.5 GiB budgets passed the warm step. No full-size session has passed, so the rule's pass side is the design's arithmetic and not a measurement. At 5120/4096 it asks for at most about 7 GiB of swap in use when cheap room is 1 GiB. A reboot is the surest way to get there, and quitting the largest processes returns the swap they hold. `--skip-memory-check` runs anyway and prints the refusal as a warning.

## What one run does

The steps follow section 4 of the [stage 3 design](../design/stage3-elastic.md). Every time below is wall-clock unix seconds, the clock of the events file and of the kernel's process start time.

1. Starts `elastic run --model <file> --budget <B> --grace 3 --hold --events <file>`, with `--paused` in a control run. It waits until a `state` line shows the warmer done with `charged` at 90% of the budget, and the bench's own `mincore` of the file agrees. After 60 s the run is void.
2. Starts the sampler, which reads `vm.swapusage`, free pages, the compressor and the pressure level every 20 ms. It records 5 s of idle samples.
3. Runs `open -a Chess` at `t_open`. It finds the new Chess pid with `proc_listpids`, reads its start time `t_start` with `proc_pidinfo(PROC_PIDTBSDINFO)`, and arms `kqueue` `NOTE_EXIT` on it. It polls `CGWindowListCopyWindowInfo` every 5 ms for Chess's first on-screen layer-0 window, `t_window`.
4. At `t_window`, it reads whole-file `mincore` and free memory, then starts `elastic bench alloc`. The child maps the allocation, fills it with incompressible words, reports its fill time and footprint, holds it for 4 s and exits. Sampling stops 2 s later, at `t_end`.
5. Quits Chess with an Apple Event and takes `t_exit` from `NOTE_EXIT`, read by a thread that waits on it from before the request. Chess is killed if it still runs 5 s later, and that run has no `t_exit`. In a main run, the bench waits for the grow and then for the re-warm to end.
6. Stops `elastic run` with SIGTERM and reads the events file: the `app` lines for Chess's launch and quit, the shrink and grow `ResizeRecord`s, the re-warm's end, and the `hold` line written at exit.

The re-warm ends at the first `state` line after the grow's own line with `warming` false, written before the bench sent SIGTERM. A short warm can end inside one 1 s refresh and never show `warming` true. On SIGTERM `elastic run` writes a final state line with `warming` false, which does not mark the end of a warm.

The criteria are section 4's. A nonzero `too_large_after_shrink` fails a run like a `get` error, because `elastic run`'s floor is at least the largest tensor.
