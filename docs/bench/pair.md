# Stage 3 unit 2: `elastic bench pair`

Unit 2 of the [stage 3 design](../design/stage3-elastic.md) asks whether the probe's result holds with the real `Loader`. While a hold client keeps calling `get`, does `set_budget` to the floor let a second process allocate the target amount without swap growing? The gate is the swap criteria of section 4 over 5 alternated pairs. The shrink median must be at most 64 MiB, and no shrink run may exceed 256 MiB. The control median must be at least 256 MiB, or the session is void. A session with more than 2 void runs fails.

**Verdict: not met. Neither session passed the gate, and the gate is unchanged.**

- **At the design's size (budget 5120 MiB, allocation 4096 MiB), the session fails on void runs.** All 4 runs were void before measuring anything. The machine would not let the runtime keep 5 GiB of the file in RAM: `mincore` read 2274–2534 MiB after 60 s, while the ledger charged 5067 MiB. The probe's C holder, run on the same file minutes earlier, held 2274–2491 MiB. This is a limit of the machine's state, not of the loader ([diagnosis](#why-5-gib-could-not-be-held)).
- **At a size the machine could hold (budget 2048 MiB, allocation 1536 MiB), the session is void.** All 5 shrink runs grew swap by 0 MiB. The control median was 188 MiB (0–841), below the 256 MiB that makes the check able to fail. The controls did harm the system, but the kernel absorbed it in the compressor rather than in swap ([diagnosis](#why-the-2-gib-controls-did-not-swap)).

The design's stop rule is "if the main median exceeds 64 MiB, stop before unit 4 and redesign the release path". That rule did not fire: every shrink run measured 0 MiB. Unit 2 is still not proven, because no session ran at the design's size with controls that could fail. It needs a rerun at 5120/4096 on a machine with swap headroom.

## Results

### Session A: the design's size (`pair.json`)

`--budget 5120 --alloc 4096 --pairs 1`, floor 282 MiB (the largest tensor). The file is 6091 MiB with 291 tensors. The session started at 06:14 with 11257 MiB of 12288 MiB swap in use, load average 5.0, pressure warn.

| # | arm | `mincore` after 60 s of warming (need ≥ 4608 MiB) | hits / misses / hits that found stolen pages | errors | result |
|---|---|---|---|---|---|
| 1 | control | 2313 MiB | 2791 / 252 / 2791 | 0 | void |
| 2 | control, repeat | 2274 MiB | 2879 / 252 / 2879 | 0 | void |
| 3 | shrink | 2408 MiB | 3003 / 252 / 3003 | 0 | void |
| 4 | shrink, repeat | 2534 MiB | 2881 / 252 / 2881 | 0 | void |

4 void runs is more than 2, so the session fails. An earlier attempt at 5 pairs (06:03, 10737 MiB of 11264 MiB swap in use) voided its first two runs the same way, at 2488 and 2332 MiB, and was stopped.

### Session B: a 2 GiB budget (`pair-2g.json`)

`--budget 2048 --alloc 1536 --pairs 5`, floor 282 MiB. The allocation is 87% of the 1766 MiB the shrink frees, as the design's 4096 MiB is 84% of its 4864 MiB. The session ran from 06:19 to 06:22, starting with 11201 MiB of 12288 MiB swap in use and a load average of 4.3–6.3.

| # | arm | `mincore` at warm | idle drift | free at t0 | shrink | `mincore` at alloc | free at alloc | fill | **swap growth** | compressor growth | min free | holder SSD reads | pressure t0 → peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | control | 2032 | 0 | 60 | – | 2032 | 57 | 458 ms | **841** | 1480 | 14 | 1460 | warn → warn |
| 2 | shrink | 2032 | 0 | 54 | 99 ms | 282 | 1776 | 178 ms | **0** | 312 | 54 | 0 | normal → normal |
| 3 | control | 2032 | 0 | 118 | – | 2032 | 115 | 257 ms | **188** | 2595 | 14 | 2498 | normal → warn |
| 4 | shrink | 2032 | 0 | 158 | 82 ms | 0 | 1862 | 182 ms | **0** | 0 | 54 | 282 | normal → normal |
| 5 | control | 2009 | 0 | 816 | – | 2032 | 816 | 266 ms | **0** | 2111 | 21 | 265 | normal → warn |
| 6 | shrink | 1991 | 0 | 69 | 112 ms | 0 | 1770 | 191 ms | **0** | 439 | 53 | 282 | normal → normal |
| 7 | control | 1967 | 8 | 14 | – | 2032 | 59 | 317 ms | **194** | 2130 | 14 | 1253 | normal → warn |
| 8 | shrink | 2032 | 0 | 59 | 91 ms | 0 | 2055 | 181 ms | **0** | 0 | 59 | 282 | normal → normal |
| 9 | control | 2031 | 0 | 63 | – | 2032 | 132 | 382 ms | **0** | 2864 | 13 | 1890 | normal → warn |
| 10 | shrink | 2032 | 0 | 130 | 98 ms | 282 | 1865 | 176 ms | **0** | 0 | 62 | 0 | normal → normal |

All sizes are in MiB. Compressor growth and min free are taken over the window from t0 to 2 s after the allocator exits.

| criterion | value | limit | result |
|---|---|---|---|
| median swap growth, shrink runs | 0 MiB (0–0) | ≤ 64 MiB | pass |
| largest swap growth, shrink run | 0 MiB | ≤ 256 MiB | pass |
| median swap growth, control runs | 188 MiB (0–841) | ≥ 256 MiB, or the session is void | **fail: void** |
| void runs | 0 | ≤ 2 | pass |
| runs with a hash mismatch or a `get` error | 0 | 0 | pass |
| shrinks past the 2 s deadline | 0 | 0 | pass |
| shrinks with `mincore` over floor + still pinned + 2 MiB | 0 | 0 | pass |

Each shrink freed about 1.75 GiB in 82–112 ms with `met_deadline` true and 0 bytes still pinned. Free memory at the allocation's start was 1770–2055 MiB after a shrink and 57–816 MiB in the controls. Each allocator reported a 1537 MiB footprint after its fill, so every allocation happened. Fill time was 176–191 ms after a shrink and 257–458 ms in the controls. The hold client made about 400 passes per shrink run and about 75 per control run with 0 hash mismatches and 0 `get` errors. Its 282 MiB of reads in a shrink run is the floor's tensor, read once after the shrink evicted it.

## How to run it

```
cargo build --release
./target/release/elastic bench synth --out $TMPDIR/model6g.gguf --size 6144
./target/release/elastic bench pair --model $TMPDIR/model6g.gguf --pairs 1 --json docs/bench/pair.json
./target/release/elastic bench pair --model $TMPDIR/model6g.gguf --budget 2048 --alloc 1536 \
	--json docs/bench/pair-2g.json
rm $TMPDIR/model6g.gguf
```

The defaults are the design's: `--budget 5120`, `--alloc 4096`, `--pairs 5`, and a floor equal to the larger of the largest tensor and 256 MiB. The command exits non-zero unless the verdict is pass.

### The memory preflight

Before it writes a file or starts a process, the command reads swap in use, installed RAM and the free, speculative and purgeable page counts. It refuses a session the machine cannot hold. The sessions above ran for minutes and then went void, and this check would have stopped them at the start. The refusal names the numbers, how much to free, the largest processes you own by footprint, and the override:

```
./target/release/elastic bench pair --model $TMPDIR/model6g.gguf --skip-memory-check
```

The rule is `swap in use + (budget + alloc - cheap room) <= RAM`. Cheap room is free + speculative + purgeable, read from the `vm.page_*_count` sysctls, which `host_statistics64`'s rate limit does not touch. The bound is inferred from the recorded sessions: three that started at 10.5-11.2 GiB of swap at 5120/4096 all went void, and two that held 2-2.5 GiB budgets passed the warm step. No full-size session has passed, so the rule's pass side is the design's arithmetic and not a measurement. At 5120/4096 it asks for at most about 7 GiB of swap in use when cheap room is 1 GiB. A reboot is the surest way to get there, and quitting the largest processes returns the swap they hold. `--skip-memory-check` runs anyway and prints the refusal as a warning.

## What one run does

1. Opens the `Loader` on the file with the budget and the `Lru` policy. `open` invalidates the whole file, so every run starts cold.
2. Starts the hold client on its own thread. The client is the design's: each pass reads `usage().budget`, takes the tensors in file order whose page-rounded lengths fit it, calls `get` on each, and hashes the guard's bytes against the first read of that tensor. A pass ends early when the budget changes. The client never sleeps. A hit probes the tensor's pages with `mincore` and reads stolen ones back, which is the hit path issue #21 asks about.
3. Waits until the loader's whole-file `mincore` reads at least 90% of the budget. After 60 s the run is void. The first pass warms the budget through cold `get`s, so no separate warmer runs.
4. Starts a sampler thread that reads `vm.swapusage`, free pages, the compressor and the pressure level every 20 ms, and records a 5 s idle window.
5. At t0, a shrink run calls `set_budget(floor, now + 2 s)`. A control run does nothing. Both then read `mincore` (about 200 ms) and free memory, so both arms reach the allocation after the same delay.
6. Runs `elastic bench alloc` as a child process. It maps the allocation, fills every word with a mixed 64-bit value so the compressor cannot shrink it, prints its fill time and footprint, holds the memory 4 s, and exits.
7. Waits 2 s, then stops the sampler and the client. Swap growth is the largest swap reading from t0 to that point, minus the reading at t0. Idle drift is the spread of swap in the idle window. A run with more than 128 MiB of drift is void, and a void run is repeated once.

Holder SSD reads are this process's `ri_diskio_bytesread` from t0 to the end, so they count only reads the buffer cache did not serve. Hits and misses come from the loader's trace.

## Why 5 GiB could not be held

The machine kept about 2.3–2.6 GiB of the file in RAM, whatever held it. Two diagnostic runs of 60 s each were made under the bench lock at 06:06, before session A:

- **The probe's C holder** ([`holder.c`](../design/probes/stage3/holder.c)) warmed the 6 GiB file at 0.36 GiB/s and then held 2274–2491 MiB. Its re-read cycles, meant to run every 250 ms, each took about 4 s and read back 3599–3929 MiB, about 0.95 GiB/s.
- **The `Loader` with a 5120 MiB budget and the same hold client** was charged 5067 MiB throughout, while `mincore` read 1766–2735 MiB. Each of its 4788 hits found stolen pages, and it read 94.6 GiB from SSD in 63 s, about 1.5 GiB/s, with no allocator running. Free memory stayed at 43–66 MiB, and swap used was 11108–11481 MiB.

Both holders lost pages as fast as they read them, so the kernel was reclaiming clean file pages to keep other processes' anonymous memory resident. The design's round 2 probe ran the same morning with 11.7–14.7 GB of swap in use and a swap total that kept growing, and its holder kept 4.0–5.0 GiB resident. Here the swap total was almost used up when the sessions started: 10737 of 11264 MiB at 06:03. The same diagnostic with a 2048 MiB budget held all 2031 MiB for 60 s and re-read 653 MiB in total, which is why session B used that size.

The loader is not the limit here. It loses pages to the same reclaim as the C holder, and its hit path reads them back as the design intends. The hold client works too hard in this state: 1.5 GiB/s of re-reads on a full machine is the "runtime fights the game" case that the shrink exists to prevent. That is a cost for stage 4's inference loop to consider, not a defect this bench can fix.

## Why the 2 GiB controls did not swap

Every control did harm the rest of the system. Free memory fell to 13–21 MiB, the compressor grew 1.5–2.9 GiB, pressure went from normal to warn in 4 of 5, the allocator's fill took 257–458 ms against 176–191 ms after a shrink, and the hold client re-read up to 2.5 GiB from SSD. After a shrink, none of that happened: the compressor grew 0–439 MiB, free memory stayed at 53 MiB or more, and pressure stayed normal.

The kernel paid for a 1.5 GiB demand by compressing other processes' memory and taking file pages, and it reached for swap in only 3 of 5 controls. The design's gate measures swap because at 4 GiB the compressor overflows into it: the round 2 probe's controls grew swap by 298–1113 MiB. At 1.5 GiB, swap growth is too coarse a signal for the controls to fail reliably. That makes session B void, as the design requires, and not a pass.

A larger allocation against the 2 GiB budget would not fix this. The shrink frees only 1766 MiB, so a larger allocation would make the shrink runs swap too, and the comparison would no longer be fair.

## What this does not show

- **The design's predicate at its own size.** That needs a rerun at 5120/4096 when the runtime can hold 90% of 5 GiB, for example after a reboot or with fewer apps open. The probe held 4–5 GiB on this machine the same morning.
- **Who takes freed memory first.** The design asked for 20 ms samples around the shrink. After every shrink in session B, free memory at the allocation was within 0.3 GiB of what the shrink freed, so in these runs nobody took it first.
- **Grow-back.** This bench does not grow the budget back. Unit 7 measures that end to end.

## Machine state

- Apple M3, 16 GB, macOS 26, 8 cores.
- Swap used and total: 10737 of 11264 MiB at 06:03, 11257 of 12288 MiB at 06:14, and 11201 of 12288 MiB at 06:19. The kernel added a swap file between the first, stopped attempt and session A.
- Pressure was warn at the start of every session and normal or warn between runs. It never reached critical.
- Load average 4.3–9.6. Another agent's benches share the machine. Every measured run took `/tmp/elastic-bench.lock` for the whole session, so no other bench ran between this session's alternated arms.
