# Stage 4 check: `elastic bench prefetch`

Stage 4 is done when "a small predictor beats LRU-only residency on hit rate for a recorded access trace". This bench checks that goal with the bar in section 4 of the [design](../design/stage4-prefetch.md). The predictor is `ReuseInterval` in `src/loader/policy.rs`.

**Verdict: met. Stage 4 is ticked.** On the first run of the held-out traces, `ReuseInterval` passed every item of the bar on all 5 traces at all 3 budgets. No item was changed, and `DEAD_AFTER` stayed at 2, after that run. The control, with `Lru` in the predictor's seat, failed the check on all 15 rows.

The generator first used a block order inferred from llama.cpp's source. #37 recorded the real order with `llama-eval-callback` on the CPU backend, and the order inside a block differed on both architectures. The held-out traces were run again on that order with no bar item changed, and every item still passed on all 15 rows. The predictor's hit rate moved by at most 0.007 and its bytes by at most 3.5 MB per sweep. #40 recorded the same models on Metal, the backend qmd uses on a Mac. There, both norms of each attention block move after the Q, K and V reads (design, section 9, unit 3). The generator now uses the Metal order. The held-out traces were run a third time with no bar item changed, and every item still passed on all 15 rows. The table below is that run. Against the CPU-order run, every policy's hit rate moved by at most 0.004 and its bytes by at most 0.12 MB per sweep.

## Results

Each cell is hit rate / MB read per sweep, on the scored window. A star marks a hit rate made of synchronous prefetches. The fails column lists the bar items that the row fails. `prefetch.json` holds the same rows.

| trace | budget | scored sweeps | LRU | LRU + block | MRU | ReuseInterval | Belady (reference) | fails |
|---|---|---|---|---|---|---|---|---|
| chat, seed 1000 (1101 MB) | 25% | 405 | 0.000 / 1104.0 | 0.903* / 1104.0 | 0.032 / 1000.7 | 0.031 / 1002.6 | 0.033 / 1000.0 | none |
| chat, seed 1000 (1101 MB) | 50% | 405 | 0.000 / 1104.0 | 0.903* / 1104.0 | 0.336 / 575.7 | 0.337 / 575.7 | 0.340 / 573.1 | none |
| chat, seed 1000 (1101 MB) | 75% | 405 | 0.000 / 1104.0 | 0.903* / 1104.0 | 0.661 / 287.4 | 0.659 / 285.4 | 0.661 / 282.9 | none |
| rerank, seed 1001 (468 MB) | 25% | 58 | 0.000 / 473.3 | 0.903* / 473.3 | 0.238 / 358.7 | 0.238 / 358.6 | 0.238 / 358.7 | none |
| rerank, seed 1001 (468 MB) | 50% | 58 | 0.000 / 473.3 | 0.903* / 473.3 | 0.495 / 238.3 | 0.495 / 238.2 | 0.495 / 238.3 | none |
| rerank, seed 1001 (468 MB) | 75% | 58 | 0.000 / 473.3 | 0.903* / 473.3 | 0.745 / 119.5 | 0.745 / 119.5 | 0.745 / 119.5 | none |
| qmd, seed 1002 (1683 MB) | 25% | 272 | 0.022 / 901.0 | 0.906* / 901.0 | 0.076 / 788.4 | 0.339 / 537.2 | 0.364 / 526.5 | none |
| qmd, seed 1002 (1683 MB) | 50% | 272 | 0.261 / 787.9 | 0.929* / 787.9 | 0.394 / 446.2 | 0.709 / 222.4 | 0.735 / 207.2 | none |
| qmd, seed 1002 (1683 MB) | 75% | 272 | 0.948 / 27.1 | 0.995* / 27.1 | 0.769 / 108.4 | 0.955 / 22.0 | 0.969 / 12.5 | none |
| qmd, seed 1003 (1683 MB) | 25% | 314 | 0.010 / 959.2 | 0.904* / 959.2 | 0.058 / 843.6 | 0.294 / 585.8 | 0.309 / 577.6 | none |
| qmd, seed 1003 (1683 MB) | 50% | 314 | 0.185 / 876.3 | 0.921* / 876.3 | 0.414 / 441.9 | 0.702 / 237.9 | 0.712 / 225.6 | none |
| qmd, seed 1003 (1683 MB) | 75% | 314 | 0.955 / 23.5 | 0.996* / 23.5 | 0.829 / 80.3 | 0.960 / 20.1 | 0.973 / 10.8 | none |
| embed-heavy, seed 1004 (1215 MB) | 25% | 197 | 0.052 / 1042.7 | 0.908* / 1042.7 | 0.037 / 918.7 | 0.107 / 855.8 | 0.109 / 852.8 | none |
| embed-heavy, seed 1004 (1215 MB) | 50% | 197 | 0.052 / 1042.7 | 0.908* / 1042.7 | 0.311 / 610.4 | 0.428 / 491.4 | 0.431 / 485.9 | none |
| embed-heavy, seed 1004 (1215 MB) | 75% | 197 | 0.062 / 1034.1 | 0.909* / 1034.1 | 0.645 / 298.5 | 0.768 / 194.7 | 0.775 / 189.4 | none |

## The bar, and how close each item came

For every held-out trace and every budget of 25%, 50% and 75% of the working set, the bar has three items.

1. **The predictor's hit rate is higher than LRU's, with prefetch off for both.** This is the PLAN's bar. It held on all 15 rows. The smallest margins are on `qmd` at 75%: +0.007 (seed 1002) and +0.005 (seed 1003), which are 595 and 476 more hits out of 84375 and 97380 scored accesses. At that budget, every model fits at once except for part of a sweep, so LRU is already close to the best any policy reaches. On the single-model traces LRU scores 0 by construction (section 2 of the design), so item 1 there only shows scan resistance.
2. **The predictor reads at least 10% fewer bytes than LRU with block prefetch.** **Where Belady itself does not read 10% fewer, the predictor instead reads at most 1% more than Belady.** That second sentence was added to the bar after the tuning numbers were seen. Without it, no policy passes chat at 25%. There the 1.7B's `output.weight` takes 255 MB of the 275 MB budget, and bytes read depend on how whole tensors pack into the 20 MB that remain. On the held-out chat trace at 25%, Belady reads 9.4% fewer bytes than LRU with block prefetch, and the predictor reads 9.2% fewer. That is 0.26% more than Belady, so the row passes on the Belady clause. It is the only row that needs the clause. Every other row reads 14.0% to 81.2% fewer bytes than LRU with block prefetch.
3. **On `qmd` traces, the predictor's hit rate is higher than MRU's.** It held on all 6 `qmd` rows, by +0.131 to +0.314. This item shows that the predictor learns more than scan resistance.

## What the table shows beyond the bar

- On single-model traces (chat and rerank), the predictor, MRU and Belady are within 0.003 in hit rate, and the predictor reads at most 1% more bytes than Belady. On a cyclic sweep each interval is one sweep, so the predictor evicts the most recently used tensor, as MRU does.
- The predictor separates from MRU when models switch. On `qmd` and `embed-heavy`, the dead-tensor rule evicts a model's tensors once that model has gone two intervals without a use. MRU keeps them. On `embed-heavy`, a workload the tuning never ran, the predictor's hit rate is +0.072 to +0.121 above MRU's.
- The predictor is not close to Belady everywhere. On `qmd` at 75% it reads 77% (seed 1002) and 87% (seed 1003) more bytes than Belady, 22.1 and 20.2 MB per sweep against 12.5 and 10.8. Its bytes there are still 18% and 14% below LRU with block prefetch.
- LRU with block prefetch shows about 0.90 hit rate on every trace while it reads as much as LRU without prefetch. Those hits are synchronous prefetches, which `simulate` makes free. That is why the hit-rate items compare with prefetch off, and item 2 compares bytes.

## Why the numbers can be trusted

- **The traces were held out.** `HELD_OUT` in `src/bench/prefetch/mod.rs` lists them: chat seed 1000, rerank seed 1001, `qmd` seeds 1002 and 1003, and `embed-heavy` seed 1004. The design was tuned on seeds 3, 7, 11, 12 and 13. The list was fixed before the first run and has not changed.
- **Every run is deterministic.** The traces come from a seeded generator, and `simulate` has no clock. A second run printed the same table byte for byte, so the table has no run-to-run spread. The only spread is between seeds, and the two `qmd` seeds agree on every ordering.
- **No access was rejected.** The smallest budget, 25% of 468 MB on the reranker, is 117 MB, and that trace's largest tensor is 3.3 MB. A one-off replay counted 0 rejected accesses for LRU and the predictor on every row.
- **Every scored access happened.** A one-off replay counted hits plus misses equal to the scored accesses on every row. For example, chat has 167390 accesses, the window starts at access 41848, and each policy scores 125542.
- **The scored window starts on a sweep boundary.** It starts between 25.0% and 25.6% of each trace. MB per sweep divides the bytes read in the window by the number of sweeps that start in it, never by a sweep length.
- **The largest numbers are at the physical limit.** LRU's 1104.0 MB per sweep on chat equals the bytes of reading every tensor of every scored sweep from cold, counted page by page per tensor. It is above the 1101 MB working set because two neighbouring tensors can share a boundary page, and that page is read again when it is evicted between them. Head-less prompt sweeps lower the average by a small amount.
- **The check can fail.** `tests/bench_prefetch.rs` runs `check()` with `Lru` as the predictor and asserts that every row fails item 1.

## What this does not show

- The traces are generated, not recorded from an engine. Section 1 of the design explains why. The order of weight reads in each sweep matches a recorded llama.cpp run on the CPU backend, which `cargo test` checks against `src/bench/prefetch/recorded/`. A Metal run can reorder nodes and has not been recorded (#40).
- `qmd` and `embed-heavy` assume one budget across several model files. The loader serves one file today.
- `simulate` treats each read as instant. MB per sweep bounds decode speed when reads limit it, but no number here is a latency.
- Budget changes from stage 3 are not in the traces.

## How to run it

```
cargo build --release
./target/release/elastic bench prefetch --json docs/bench/prefetch.json
```

The command prints the table and exits non-zero when any row fails the bar. It takes about 12 s, almost all of it in the ledger's victim scan, which visits all 938 tensors on each eviction. `cargo test --test bench_prefetch` runs the same check and the control. The test profile uses `opt-level = 1`, because unoptimized it ran for more than 3 minutes against the design's 30 s limit. Traces short enough to fit would have to be at least 6 times shorter, which is one chat request per trace.
