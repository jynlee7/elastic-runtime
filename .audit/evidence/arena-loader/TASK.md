# Arena task: design the elastic-runtime Stage 2 streaming loader

Goal of the project: elastic-runtime is a Rust runtime for local AI models on an Apple M3 with 16 GB on macOS 26. It treats memory as elastic. It streams model weights and KV cache between RAM and SSD, and it gives memory back before a game launches (Stage 3), then grows again. Read the repo at /Users/leej741/projects/elastic-runtime (main branch) READ-ONLY: PLAN.md, README.md, docs/bench/release.md (the Stage 1b measurements, the most important input), src/stats/, src/pressure/, src/launches/, src/bench/.

Stage 2 predicate (PLAN.md): "Loads a model file larger than the memory budget and serves tensors under that budget."

## Produce
One design doc at your output path, `design.md`, of at most ~1500 words plus code blocks:
1. **Data shapes first**: the core Rust types and the public API signatures (real Rust, not prose), module layout, and which component owns each piece of state.
2. **Budget definition**: what "under budget" means and how it is measured. Note from 1b: clean file-backed pages never count toward `phys_footprint`, and the kernel can evict them on its own. Say how the runtime knows its resident bytes (e.g. `mincore`, its own accounting, or both) and what happens when the kernel and the runtime disagree.
3. **Read and evict paths** grounded in the 1b numbers. Cold mmap faults run at ~0.73 GiB/s and large `F_NOCACHE` / normal `read()` at ~2.8 GiB/s. `MADV_DONTNEED` on a file mapping sends its pages to the inactive queue. `MADV_DONTNEED` and `MADV_FREE` on anonymous memory give nothing back. `munmap` and purgeable memory work for anonymous memory. Choose how tensors are handed to callers (borrowed slices? guards? copies?) and how a tensor in use is protected from eviction.
4. **Model format**: pick one (e.g. GGUF or safetensors), say why, and name a concrete public model file to test with on a 16 GB Mac. Don't download anything.
5. **Stage 3 and 4 hooks**: Stage 3 shrinks the budget on a predicted game launch, and success is measured by a *second process* being able to allocate a target amount without swap growing. Stage 4 replaces LRU with a learned prefetch policy trained on access traces. Show the seams (a policy trait? a budget-change API with a deadline? trace recording?) that let both land without reworking Stage 2.
6. **Verification plan**: a falsifiable check for the Stage 2 predicate on this Mac with the real model file, including what is measured and the pass threshold.
7. **PR sequence**: 3–6 small, independently verifiable PRs, riskiest unknown first, each with its check.
8. **Rationale**: the alternatives you considered and rejected, and why. List open unknowns honestly.

Rules: don't modify the repo. You may write and run small throwaway probes under your own output path if a fact matters and can be settled cheaply (say what you ran). No network downloads of model files.
