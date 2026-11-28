# Stage 4 learned prefetch: design

The goal is a small predictor that beats LRU-only residency on hit rate for a recorded access trace, as `PLAN.md` states it. The predictor plugs into the existing `ResidencyPolicy` trait, and `simulate` scores it.

The design has three parts. A seeded generator replays the execution order of transformer inference over the real tensor lists of the three GGUF models on this machine. A policy learns each tensor's reuse interval online and evicts the tensor whose next use is predicted furthest away. The check scores that policy on held-out traces at 25%, 50% and 75% of the working set. It requires a higher hit rate than LRU and at least 10% fewer bytes read than LRU with block prefetch, or bytes within 1% of Belady's where Belady cannot reach that. On traces that switch between models, it also requires a higher hit rate than MRU.

A probe of this design ran every candidate on the real tensor lists. It is [`probes/stage4_prefetch.rs`](probes/stage4_prefetch.rs), and its numbers are in section 4.

## How this design was chosen

Two shapes were sketched and both were prototyped in the probe.

**Shape A: an online reuse-interval policy.** A `ReuseInterval` policy in `src/loader/policy.rs` keeps one `Seen { last, interval }` per tensor, updated in `on_access`. It needs no trained artifact and no training step. A tensor id is learned about only after it has been seen, so the same code runs on any model file. The evaluation code is in `src/bench/prefetch/`: the workload generator, the Belady and MRU reference policies, and the table.

**Shape B: a model trained offline.** A `train` step runs Belady over a prefix of a trace and records which tensors it kept. A `LearnedTable` policy loads the result and evicts the tensors Belady kept least often first. The probe built the simplest version, a per-tensor table, and scored it on the rest of the same trace.

Shape A is picked. The probe measured shape B losing in the way an offline model was expected to:

- Trained at the same budget on the training prefix, the table trails shape A on the scored window. On the qmd trace at 50%, its hit rate is 0.554 against 0.683. On the reranker at 25%, it is 0.003 against 0.238.
- Trained at 50% and run at another budget, it collapses. On the qmd trace at 75%, it reads 296.7 MB per sweep against 15.2 MB for shape A. Stage 3 changes the budget at run time, so "trained at the same budget" cannot hold.
- It depends on where training stops. On the reranker at 75%, scored on the same window, it reaches 0.613 when trained up to access 37661 and 0.384 when trained 153 accesses further, up to the next sweep boundary. Shape A scores 0.741.
- Its keys are tensor ids, so it does not transfer to another model file. A table keyed on role and depth would transfer across files, but it would still depend on the budget. That variant was not prototyped.
- It adds a training command and a committed weights file that must be kept in step with the fixtures.

Shape A has one state owner, the policy's `Vec<Option<Seen>>`. It has one way to predict, and its callers need nothing beyond the trait that exists today.

## 1. Where the trace comes from

There is no inference engine, so no real run produces an access sequence. `bench serve` records real loader traces, but it gets every tensor in file order. That order is a pure cyclic sweep, which is the rigged case in section 2. It also differs from execution order: the file stores `output.weight` first.

The trace is generated instead. It follows the order in which llama.cpp's graph reads weights during inference, over the real tensor lists, with a fixed seed. Each piece below makes it representative or keeps it honest.

- **Real tensor lists.** The names, offsets and lengths come from the GGUF headers of the three models in `~/.cache/qmd/models`. They are a qwen3 1.7B (Q4_K_M, 311 tensors, 1.28 GB), a qwen3 reranker 0.6B (Q8_0, 311 tensors, 639 MB) and embeddinggemma 300M (Q8_0, 316 tensors, 334 MB). CI has no model files, so the lists are committed as TSV fixtures of `name`, `offset` and `len`, about 940 rows. The page spans and `blk.N` groups that `simulate` uses are built from those rows the same way `Loader::open` builds them from a `ModelIndex`.
- **Execution order inside a block.** The order is recorded from llama.cpp on the Metal backend, which qmd uses on a Mac, not inferred. For qwen3 it is `attn_norm`, `attn_q`, `attn_v`, `attn_k`, `attn_q_norm`, `attn_k_norm`, `attn_output`, `ffn_norm`, `ffn_gate`, `ffn_up` and `ffn_down`. For gemma-embedding it is `attn_norm`, `attn_q`, `attn_k`, `attn_v`, `attn_q_norm`, `attn_k_norm`, `attn_output`, `post_attention_norm`, `ffn_norm`, `ffn_gate`, `ffn_up`, `ffn_down` and `post_ffw_norm`. The two architectures read V and K in opposite orders. On the CPU backend each norm comes right after its own matrix multiply: qwen3 reads `attn_q`, `attn_q_norm`, `attn_v`, `attn_k`, `attn_k_norm`. The first draft of this design inferred `attn_q`, `attn_k`, `attn_v`, `attn_q_norm`, `attn_k_norm` for both from the graph builders' source. llama.cpp orders its graph by expanding each output's sources, so the source order of the builder calls is not the order of the reads. Unit 3 below says how the order was recorded and what it changed, and unit 3a covers Metal.
- **One forward pass is one sweep.** A sweep reads blocks `0..N` in order, then the head. The head is `output_norm` and `output` for the 1.7B, `output_norm` and `cls.output` for the reranker, and `output_norm`, `dense_2` and `dense_3` for embeddinggemma.
- **`token_embd` is left out.** Inference reads a few rows of it per token with `get_rows`. At tensor granularity, one access would charge the whole tensor: 175 MB on the 1.7B and 214 MB of embeddinggemma's 334 MB. Every policy would pay that every token, and a policy that pins `token_embd` would look clever. Serving rows needs residency finer than a tensor, which is a non-goal here (section 9). Budgets are percentages of the working set, the bytes of the distinct pages the trace touches. A page that two tensors share counts once, as the ledger charges it once. That is 1101 MB for the 1.7B.
- **Prompt and decode.** A prompt of `p` tokens is `ceil(p / 512)` sweeps, one per ubatch. Only the last ubatch reads the head, because only it produces logits. Each decoded token is one sweep. At tensor granularity, this is the only difference between prompt and decode. The KV cache is not served by the loader, so it is not in the trace.
- **Workloads.** `chat` runs requests on the 1.7B with prompts of 20 to 1500 tokens and 10 to 120 decoded tokens. `rerank` runs batches of prefill sweeps on the reranker. `qmd` follows the real qmd query path on one shared budget: query expansion on the 1.7B (one prompt sweep and 20 to 80 decode sweeps), then 1 to 3 embedding sweeps, then 5 to 20 rerank sweeps. The loader serves one file today. `simulate` takes any `&[TensorSpec]`, so `qmd` concatenates the three files' spans with page and group offsets. That is a runtime with one budget for every local model, which is where the PLAN's goal leads. `qmd` is labelled as such in the table.
- **No MoE.** No expert model is on this machine. In GGUF, the experts of a layer are stacked in one tensor (`ffn_gate_exps` and its siblings), so every token reads every expert tensor at tensor granularity. Routing is not visible until residency is finer than a tensor.

A real access sequence can replace the generator once an engine exists. A recorded `TraceSink` already holds it as the `Hit` and `Miss` events in order, because each demand access emits exactly one of them. Extracting it is a five-line filter, added when there is a caller.

## 2. What would rig the comparison

Each item below makes a predictor look better than it is. The design removes each one.

- **A pure cyclic sweep against LRU without prefetch.** When the budget is below the sweep, LRU evicts each tensor just before its next use, so it scores 0 by construction. Any scan-resistant policy beats it. Dense inference is close to this case, so single-model traces only show scan resistance. MRU shows it as well. MRU is a row in the table, and the predictor must beat MRU on `qmd`, where switching models breaks MRU.
- **Counting synchronous prefetches as hits.** `simulate` warms prefetch candidates before the next access, so a prefetched tensor is always a hit. LRU with block prefetch scores 0.90 on the 1.7B chat trace while it reads the whole working set every sweep. Any prefetcher can reach 1.0. Bytes read are therefore scored beside hit rate, and the hit-rate bar is set with prefetch off for both sides.
- **Scoring the warm-up.** About the first quarter of each trace is not scored for any policy, so cold misses don't dilute the gap. Section 5 defines the cut.
- **Scoring on the training data, or tuning on the held-out traces.** See section 5.
- **Budgets below the largest tensor.** Rejected accesses would count as misses for every policy. The largest tensor in any trace is the 1.7B's `output.weight` at 255 MB. The smallest budget for a trace that touches it is 275 MB, 25% of the 1.7B working set. Without `token_embd`, the reranker's largest tensor is 3.3 MB.
- **Calling Belady a ceiling.** With tensors of different sizes, evicting the tensor used furthest in the future is not optimal. The probe shows it. On chat at 50%, the per-tensor table reads 565.8 MB per sweep against Belady's 571.0, and with `dead_after = 1` the predictor's hit rate on `qmd` at 75% is 0.9807 against Belady's 0.9795. The table labels Belady as a reference.

## 3. The predictor

```rust
// src/loader/policy.rs, beside Lru
#[derive(Default)]
pub struct ReuseInterval {
	/// Demand accesses seen so far. The policy's only clock; `at` is ignored.
	now: u64,
	/// By tensor index. `None` until the first access.
	seen: Vec<Option<Seen>>,
}

struct Seen {
	/// Value of `now` at the tensor's last access.
	last: u64,
	/// Accesses between the tensor's last two accesses. `None` after one access.
	interval: Option<u64>,
}

/// How far a tensor's next access is predicted to be, in accesses.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum NextUse {
	Expected(u64),
	/// Never reused, or overdue by more than DEAD_AFTER intervals.
	Unknown,
}

/// A tensor this many intervals overdue is treated as dead until it is accessed again.
const DEAD_AFTER: u32 = 2;
```

- `on_access(id, _, _)` increments `now` and ignores `at`. It records `interval = now - last` when the tensor has been seen before, and then sets `last = now`.
- `next_use(id)` is `Unknown` with no interval, or once `now - last > DEAD_AFTER * interval`. Otherwise it is `Expected(max(last + interval, now))`.
- `choose_victim` takes the evictable tensor with the largest `(next_use, last, id)`. `Unknown` sorts after every `Expected` value, so dead tensors go first. Ties go to the most recently used tensor, which is the right choice inside a sweep.
- `prefetch_after` keeps the default, which returns nothing.

On a cyclic sweep every interval is one sweep, so the policy evicts the tensor used most recently. It behaves as MRU, and on a sweep MRU is as good as Belady. The dead-tensor rule makes the difference on `qmd`. Once query expansion ends, the 1.7B tensors pass two intervals without a use and are evicted first, so the reranker's sweep can keep part of itself resident. With `DEAD_AFTER` set to infinity, the probe's predictor falls to MRU's numbers on `qmd`: 0.0536 at 25% against MRU's 0.0551.

**The clock is a count of accesses, not `at`.** In `simulate`, `at` is the access index, but in the loader it is wall time, and wall time includes reads and pauses. A tensor whose last access waited on a 200 ms read would get a longer interval than the same tensor with a hit, and an idle gap between requests would mark every tensor dead. The predicted order would then depend on I/O speed and idle time, not on the access pattern. `on_access` runs once per demand access, a hit or a miss and never a prefetch, in the loader and in `simulate`, so a counter it increments is the same clock in both. `Lru` keeps its own clock for the same reason.

**Successor prefetch was prototyped and left out.** A successor table remembers which tensor followed each one, and `prefetch_after` returns that successor. The probe found two things. First, an unguarded version read more than demand alone on 7 of the 9 trace and budget pairs, by up to 17.6 MB per sweep (640.2 against 622.6 on `qmd` at 25%). It read less on chat at 25% (959.4 against 1000.2), where bytes read depend on packing (see the bar), and 0.7 MB less on `qmd` at 50%. A prefetch runs while the accessed tensor is pinned, so it evicts the next-best victim. A demand miss one step later would have evicted the pinned tensor, which is the best victim. Guarded to prefetch only when the victim is predicted no sooner than the pinned tensor, it reads the same bytes as demand on all 9 pairs, within 0.2 MB. Second, in `simulate` a prefetch is free, so the only thing it changes is the inflated hit rate. A prefetch pays off only if it overlaps I/O with compute, which needs a warmer thread (stage 2 deferred it) and a timing model in `simulate`. Neither exists. It is unit 7, optional and outside the bar.

## 4. Metric and the probe's numbers

`HitStats` gains two fields, which `simulate` sums from each `Access::Warm(Admission { warm, .. })`:

- `bytes_read`, the pages warmed for demand misses and prefetches, times `PAGE_SIZE`.
- `prefetch_bytes`, the part of `bytes_read` warmed by prefetches.

The table reports MB read per sweep. On this machine a budget below the working set makes decode SSD-bound. One sweep at 2.8 GiB/s (stage 1b) reads 1102 MB in about 0.37 s, so bytes read per sweep set tokens per second, not hit rate.

The probe's scored windows (section 5), with block prefetch off unless named:

| trace | budget | LRU | LRU + block | MRU | predictor | Belady |
|---|---|---|---|---|---|---|
| chat 1.7B, seed 7 | 25% | 0.000 / 1101.8 | 0.903* / 1101.8 | 0.033 / 998.3 | 0.032 / 1000.2 | 0.035 / 996.2 |
|  | 50% | 0.000 / 1101.8 | 0.903* / 1101.8 | 0.335 / 574.0 | 0.336 / 574.9 | 0.341 / 571.0 |
|  | 75% | 0.000 / 1101.8 | 0.903* / 1101.8 | 0.657 / 286.4 | 0.658 / 290.4 | 0.664 / 284.7 |
| qmd, seed 11 | 25% | 0.015 / 995.4 | 0.905* / 995.4 | 0.055 / 851.0 | 0.258 / 622.6 | 0.276 / 614.7 |
|  | 50% | 0.134 / 939.0 | 0.916* / 939.0 | 0.381 / 497.3 | 0.683 / 252.6 | 0.703 / 241.3 |
|  | 75% | 0.964 / 20.2 | 0.997* / 20.2 | 0.882 / 54.7 | 0.971 / 15.2 | 0.980 / 8.8 |
| sweeps on the reranker, seed 3 | 25% | 0.000 / 473.3 | 0.903* / 473.3 | 0.238 / 358.5 | 0.238 / 358.5 | 0.238 / 358.5 |
|  | 50% | 0.000 / 473.3 | 0.903* / 473.3 | 0.490 / 239.3 | 0.490 / 239.3 | 0.490 / 239.3 |
|  | 75% | 0.000 / 473.3 | 0.903* / 473.3 | 0.741 / 120.3 | 0.741 / 120.3 | 0.741 / 120.3 |

Each cell is hit rate / MB read per sweep. MB per sweep divides the bytes read in the scored window by the number of sweeps in it, counted from the generator's sweep boundaries. A `qmd` sweep can be on any of the three models, so its MB per sweep is an average over a mix of sweep sizes. A star marks a hit rate made of synchronous prefetches. The reranker trace used chat-shaped sweeps, and unit 2 gives it a real `rerank` workload. `qmd` seeds 12 and 13 gave the same ordering at every budget. At 75%, the predictor's margin over LRU was +0.006 and +0.005 in hit rate and 19% and 14% fewer bytes. Every trace is deterministic, so the only spread is between seeds.

**The bar.** For every held-out trace and every budget of 25%, 50% and 75%:

1. With prefetch off for both, the predictor's hit rate is higher than LRU's. This is PLAN's bar.
2. The predictor reads at least 10% fewer bytes than LRU with block prefetch, the loader's default today. Where Belady itself does not reach 10% fewer, the predictor instead reads at most 1% more than Belady. Bytes read also bound any prefetch the predictor adds later.
3. On `qmd` traces, the predictor's hit rate is higher than MRU's. This is what shows that the predictor learns more than scan resistance.

The Belady clause in item 2 exists for chat at 25%. There the budget is 275 MB, and the 1.7B's `output.weight` takes 255 MB of it, so about 20 MB, two of the 10.3 MB block tensors, fits beside it. Bytes read then depend on how whole tensors pack into that room, not on the policy. Stepping the budget from 270 to 300 MB in 1 MB steps, Belady's MB per sweep moves between 866 and 1001 and does not fall steadily, and the predictor stays within 5 MB of Belady at every step. At 275 MB Belady reads 9.6% fewer bytes than LRU with block prefetch, and the predictor reads 9.2% fewer, 0.4% more than Belady. Without the clause, no policy the probe ran passes that row. The clause is checked against the same Belady run that the table prints.

The table also prints LRU with block prefetch's hit rate, marked as synchronous prefetch, and Belady, marked as a reference.

The probe ran on the first draft's inferred block order, and the numbers in this section are its output. On the recorded Metal order, the predictor's hit rates on `qmd` seed 11 are 0.260, 0.685 and 0.971 at 25%, 50% and 75%, against the probe's 0.258, 0.683 and 0.971. The CPU order gave 0.261, 0.688 and 0.971. The held-out results in `docs/bench/prefetch.md` use the Metal order.

## 5. Tuning and held-out traces

The predictor learns online and causally. At access `i` it knows only accesses before `i`, so it cannot memorise the scored window. Its one fixed choice is `DEAD_AFTER`. Choices like that, and the workload ranges, must not be picked on the traces that decide the bar.

- **Tuning traces** are every trace the probe ran: chat seed 7, `qmd` seeds 11, 12 and 13, and the reranker sweeps seed 3. `DEAD_AFTER = 2` was fixed before the first run. The sweep afterwards found 1 better on `qmd` (0.2755, 0.7030, 0.9807) and slightly worse on the reranker (0.2364 against 0.2379 at 25%), with a change under 0.002 on chat. The two do not agree, so 2 stays.
- **Held-out traces** are new seeds from 1000 up. They cover `chat`, `qmd`, `rerank`, and `embed-heavy`, a workload the probe never ran: embedding batches on embeddinggemma with a chat request on the 1.7B every few batches. No held-out trace may be run until unit 6 lands its check.
- **Scored window.** Every policy is scored on the same window. It starts at the first sweep boundary at or after 25% of the trace's accesses and runs to the end, so it holds only whole sweeps. The accesses before it warm the cache and teach the predictor.

## 6. Trait and trace-format changes

- `ResidencyPolicy`: no change. The predictor uses `on_access` and `choose_victim`.
- The trace format: no change. Nothing reads access sequences from files yet (section 1).
- `simulate(policy, tensors, accesses, budget, warmup) -> HitStats`. The new `warmup` argument is a count of leading accesses that are replayed but not scored. The bench sets it to the first sweep boundary at or after a quarter of the accesses (section 5). The nine existing call sites, all in `policy.rs` tests, pass 0. `HitStats` gains `bytes_read` and `prefetch_bytes`.

The Belady reference reads the access index from `at`, which `simulate` documents as the index in nanoseconds. It is used only in the bench, so this coupling stays inside `src/bench/prefetch/`. `ReuseInterval` does not read `at` (section 3).

## 7. Data shapes and modules

```text
src/loader/policy.rs            ReuseInterval, beside Lru
src/bench/prefetch/mod.rs       Split, Row, run(), check(), the table printer
src/bench/prefetch/workload.rs  ModelTable, Arch, Workload, Trace, generate()
src/bench/prefetch/oracle.rs    Belady, Mru
src/bench/prefetch/models/*.tsv the three models' tensor lists
src/cli/bench.rs                `elastic bench prefetch`
```

```rust
pub struct ModelTable { pub arch: Arch, pub tensors: Vec<TableRow> }
pub struct TableRow { pub name: String, pub offset: u64, pub len: u64 }
/// Execution order inside a block, by tensor-name role. Unknown architectures are an error.
pub enum Arch { Qwen3, GemmaEmbedding }

pub enum Workload { Chat, Rerank, Qmd, EmbedHeavy }
pub struct Trace {
	pub specs: Vec<TensorSpec>,
	pub accesses: Vec<TensorId>,
	/// Index in `accesses` where each sweep starts, in order. The scored window starts at one of
	/// these, and MB per sweep divides by the number of starts inside the window.
	pub sweep_starts: Vec<usize>,
	/// Bytes of the distinct pages that `accesses` touches. Budgets are fractions of this.
	pub working_set: u64,
}
pub fn generate(models: &[ModelTable], workload: Workload, seed: u64) -> Trace;

/// Which traces tune and which decide the bar. One table, read by the test and the CLI.
pub const HELD_OUT: &[(Workload, u64)] = &[(Workload::Chat, 1000), /* ... */];
```

`ModelTable::from_index(&ModelIndex)` and the TSV parser both produce `ModelTable`, so the generator never needs a model file. The RNG is a SplitMix64 inside `workload.rs`, so the crate takes no new dependency.

## 8. The check

`elastic bench prefetch` prints the table for every held-out trace and budget, and exits non-zero when the bar fails. Its `--json` flag writes the rows. `docs/bench/prefetch.md` commits the table and explains it.

`tests/bench_prefetch.rs` runs the same `check()` on the committed fixtures, so the bar holds in CI without model files. It also runs `check()` with `Lru` in the predictor's seat and asserts that the check fails. That proves the check can fail. It must finish in CI in under 30 s. The probe replays about 120k accesses per policy in about 0.2 s in release. If debug builds miss the limit, the held-out traces get shorter before the test profile changes.

## 9. PR sequence

Each unit lands on its own with its own check.

1. **`feat(loader): simulate scores after a warm-up and counts bytes read`.** Check: on the 8-block sweep in `policy.rs` tests, `bytes_read` equals the pages warmed times `PAGE_SIZE`. With `warmup` set to one sweep, the sweep that fits scores 72 hits and 0 misses. Existing tests pass with `warmup` 0.
2. **`feat(bench): model tables and a seeded workload generator`.** This unit adds `workload.rs`, the three TSV fixtures, and `elastic bench prefetch --dump-index <gguf>`, which writes them. Check: when the local GGUF files exist, a test checks each fixture against its file's header. `generate` gives the same trace for the same seed. Each sweep holds every block tensor and head tensor once, in block order, and never `token_embd`. Only the last prompt ubatch reads the head. `sweep_starts` holds one entry per sweep, and the accesses between two entries are exactly one sweep. `working_set` counts a page shared by two tensors once.
3. **`test(bench): sweep order matches a recorded llama.cpp run`.** Done in #37. `llama-eval-callback` at llama.cpp commit `9fa7a33cbbba`, CPU backend, ran one prompt ubatch and then one decode step on each of the three qmd models. The reranker ran with `--embedding --pooling rank`, and embeddinggemma ran with `--embedding`, which is how qmd runs them. `docs/design/probes/stage4_recorded/eval-callback.patch` adds the decode step and a callback that logs every weight each computed node reads, found by buffer usage and not by name. `reduce.py` there turns a log into the weight order per pass, with `token_embd` left out. The three reductions are committed under `src/bench/prefetch/recorded/`. `record.sh` there pins the commit, applies the patch, builds without Metal, records each model with the same prompt and flags, and writes the three fixtures. Run it from the repository root with a llama.cpp checkout directory as its argument. Each pass read every block and head tensor exactly once, blocks in order. The head matched section 1 on all three models, and the prompt and decode passes read the same tensors. The order inside a block differed from the inferred one on both architectures, so `Arch` now has the recorded order. Check: `a_sweep_reads_weights_in_the_order_llama_cpp_was_recorded_reading_them` compares the generated prompt and decode sweeps with each fixture and names the first access that differs. It failed on the inferred order, at access 2 on the 1.7B.
3a. **`test(bench): record the block order on Metal`.** Done in #40. The same checkout, built with `-DGGML_METAL=ON` in `build-metal`, recorded the three models with `-ngl 99`, so every layer ran on the GPU. The scheduler runs Metal's `ggml_graph_optimize` on each split before the eval callback walks it, so the callback sees the reordered nodes. With a callback set, though, each node is computed as its own graph, so the run neither fuses nor runs nodes concurrently. To check that the callback order is the order of a normal run, `record.sh` also runs each model with no callback and `GGML_METAL_GRAPH_DEBUG=2`, which logs every kernel in the order the encoder submits it, with its inputs. `encode_order.py` checks that the weight-reading kernels of the callback run appear in that order, with the Q and K norms told apart by their input, and that both runs have a prompt and a decode pass. `test_encode_order.py` there shows that the check fails on swapped Q and K norms and on a missing pass. They do on every pass of all three models. Every block and head tensor was read once per pass, blocks in order, and the heads did not change. Inside a block, both norms move after the three Q, K and V multiplies, on both architectures. Nothing else moved. The fixtures now hold the Metal order, and so does `Arch`. The held-out bench was run again with no bar item changed and still passes on all 15 rows. Every policy's hit rate moved by at most 0.004 from the CPU-order run. Check: the fixture test above, on the Metal fixtures, and `record.sh` printing `match` for every pass.
4. **`feat(bench): Belady and MRU reference policies`.** Check: on a hand-built sequence, Belady's misses match the textbook result. On a cyclic sweep larger than the budget, MRU scores above 0 where LRU scores 0.
5. **`feat(loader): ReuseInterval eviction policy`.** Check: on a cyclic sweep larger than the budget, the policy's hit rate is within 2 points of Belady's. The probe measured gaps of 0 to 0.6 points. On a two-phase trace (sweeps of set A fill the budget, then sweeps of a disjoint set B), the policy scores hits in the B phase, while MRU keeps A resident and scores 0. Given the same accesses, the policy makes the same choices, whatever `at` values come with them: the test replays one sequence with `at` as the index and again with irregular gaps, and the victims match.
6. **`feat(bench): elastic bench prefetch checks the predictor on held-out traces`.** This unit adds the CLI, `tests/bench_prefetch.rs`, the `Lru` control, and `docs/bench/prefetch.md`. MB per sweep divides the bytes read in the scored window by the number of `sweep_starts` inside it, never by a sweep length or a fixed fraction of the trace. Check: section 8, and a test that a trace mixing models and head-less prompt sweeps reports the sweep count it was built with. This is the first run of the held-out traces. Stage 4 is done when it passes.
7. **Optional, `feat(loader): guarded successor prefetch`.** Land it only with a warmer thread and a timing model in `simulate`. Check: on every held-out trace, its `bytes_read` stays within 0.5% of eviction alone, and the timing model shows less time spent waiting on reads.

A last decision sits outside the bar: whether `ReuseInterval` becomes `Loader::open`'s default. It reads fewer bytes on every trace in the probe, and the check for that change is that `elastic bench serve` still passes.

## 10. Open unknowns

- The generator is a sequence, but Metal runs some kernels of a block at the same time. In the graph-debug runs, the Q, K and V multiplies of a block share one concurrent group, except in the 1.7B's block 0, and each norm after them starts a new group. The three reads in that group have no order between them. The recorded order is the order the encoder submits them in.
- The `qmd` trace assumes one budget across three files. The loader serves one file per `Loader`, so the result that separates the predictor from MRU is about a runtime this project has not built yet. Single-file traces show the predictor equal to MRU and Belady, and well ahead of LRU.
- Budget changes from stage 3 are not in the traces. `simulate` has no `set_budget` event. A shrink in the middle of a sweep is where an online policy and a fixed one would differ most.
- `token_embd` row reads and MoE expert slices both need residency finer than a tensor.
- `simulate` treats each prefetch as instant, so no number here says anything about latency.
