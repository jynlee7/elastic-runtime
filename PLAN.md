# Elastic local AI runtime: plan

## Goal

Run local models on a 16 GB Apple Silicon Mac without fighting the rest of the machine. The runtime treats memory as elastic. It streams model weights and KV cache between RAM and SSD, prefetches what it will need next, and gives memory back *before* a game or another heavy app needs it, then grows again when that app quits.

Existing work (Slotstream, Edge0, oMLX, moe-offload) either assumes a fixed memory budget or reacts to pressure for one specific model. This project's angle: model-agnostic, predictive (shrink on app launch, not after the swap storm), and tuned for 16 GB.

## Definition of done, per stage

Each stage ends in a check you can run, not a claim.

| Stage | Done when |
|---|---|
| 0. Scaffold | `cargo run -- stats` prints system memory and this process's footprint, and a test checks the page counts against `vm_stat` within 5%. CI (fmt, clippy `-D warnings`, test) is green on an arm64 macOS runner. |
| 1a. Pressure monitor | `pressure::subscribe()` delivers one event per macOS memory-pressure transition. A root-run test that holds 64 MB sees a dispatched `warn` within 2 s of `memory_pressure -S -l warn`. XNU notifies only processes with at least 10 MB of footprint (`vm_pressure_task_footprint_min`, confirmed in `kern_memorystatus_notify.c`), so a bare `elastic monitor` (about 2 MB) also polls `kern.memorystatus_vm_pressure_level` every 250 ms and prints each change. The runtime itself, holding weights, is far above the floor. |
| 1b. Release bench | `elastic bench release` measures, for each way of giving memory back (madvise variants, munmap, purgeable memory), how fast the process footprint and system free memory change, and how long refaulting from SSD takes. Numbers are committed and explained. |
| 1c. Launch watcher | `elastic watch-launches` prints one JSON line per app launch with `is_game`. Launching a game-category app (e.g. Chess) prints `is_game: true`. |
| 2. Streaming loader | Loads a model file larger than the memory budget and serves tensors under that budget. The design is picked with `architect` from the 1b numbers. |
| 3. Elastic resizing | On a predicted game launch, the runtime shrinks before the game finishes loading (its first window), so that a second process can then allocate a target amount (e.g. 4 GiB) without swap growing, and it grows back after the game quits. Measured end to end with two processes, including watcher latency, while the runtime keeps serving `get`s from its budget. "Without swap growing" means a median swap growth of at most 64 MiB over 5 runs, alternated with 5 no-shrink control runs whose median growth is at least 256 MiB (see docs/design/stage3-elastic.md). Footprint alone is not the measure: file-backed weights never count toward it (see docs/bench/release.md). |
| 4. Learned prefetch | A small predictor beats LRU-only residency on hit rate for a recorded access trace. |
| 5. Menu-bar app | A macOS menu-bar icon shows, within 1 s of a change, the runtime's memory budget, its current footprint, the pressure level and the last shrink or grow with its cause (e.g. "shrank for Chess"). The menu can pause and resume elastic resizing. It reads the runtime's state over a local socket rather than polling `elastic stats`. |

## Hardware target

Apple M3, 16 GB, macOS 26. The CI runner is arm64 macOS but has different memory, so absolute numbers come from the local machine and CI checks behavior only.

## How work lands

- One PR per unit, `type(scope): subject`, with Why / What changed / Tradeoffs / Verification sections.
- Code is written by poteto-agents in their own worktrees under `.claude/worktrees/`, branched from `main`. Merge only after CI checks exist and pass.
- Decisions are logged in `.audit/decisions.tsv`.

## Status

- [x] 0. Scaffold
- [x] 1a. Pressure monitor
- [x] 1b. Release bench
- [x] 1c. Launch watcher
- [x] 2. Streaming loader ([design](docs/design/stage2-loader.md) chosen by arena; 5 PRs)
- [ ] 3. Elastic resizing ([design](docs/design/stage3-elastic.md)). All units merged; the end-to-end check fails at full size on this machine (it cannot keep 5 GiB resident with swap nearly full), see [resize](docs/bench/resize.md). Needs a rerun with about 5 GB freed.
- [x] 4. Learned prefetch ([design](docs/design/stage4-prefetch.md): online reuse-interval eviction, scored on held-out generated traces). Verified on generated traces whose order inside each block matches a recorded llama.cpp Metal run (#40; the CPU run of #37 differs only in where the Q and K norms fall).
- [x] 5. Menu-bar app ([design](docs/design/stage5-menubar.md): Swift `MenuBarExtra` over a Unix socket). `elastic bench menu` shows every launch, pause, resume and quit within 87 ms of the change, watcher delay included, over 5 runs against a 1 s bar, and a client held 1.5 s late fails it, see [menu](docs/bench/menu.md).
