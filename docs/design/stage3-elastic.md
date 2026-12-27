# Stage 3 elastic resizing: design

Stage 3 makes the runtime give memory back when a game launches and take it again when the game quits. The [PLAN](../../PLAN.md) predicate is a two-process test. While the runtime holds a large budget, a game launches, the runtime shrinks before the game finishes loading, and a second process allocates a target amount without swap growing. After the game quits, the runtime grows back. Issue #21 lists what stage 2 left unproven, and this stage must check each item.

This document settles five things: how a quit reaches the runtime, the resize controller, the `elastic run` process, the end-to-end bench, and the PR sequence. The probes behind every number here are in [`probes/stage3/`](probes/stage3/), with build and run steps.

## What the probes measured

All probes ran on the M3 with 16 GB, on 2026-11-26. Swap stood at 11.7 GB used when they started and at 14.7 GB when they ended. Pressure moved between normal and warn, and reached critical in 2 trials.

### A quit is visible to `proc_listpids` within about 1 ms of the exit

[`quit.c`](probes/stage3/quit.c) arms `kqueue` `EVFILT_PROC` `NOTE_EXIT` on Chess's pid and polls `proc_listpids` every 1 ms on a second thread. [`quit_trials.sh`](probes/stage3/quit_trials.sh) ran it over 5 launches of Chess, each quit with an Apple Event.

| trial | `open` to pid seen | `open` to first window | quit Apple Event to exit | `kqueue` exit to pid gone from `proc_listpids` |
|---|---|---|---|---|
| 1 | 151 ms | 1713 ms | 118 ms | 0.09 ms |
| 2 | 197 ms | 1679 ms | 112 ms | −0.07 ms |
| 3 | 127 ms | 1152 ms | 148 ms | 0.67 ms |
| 4 | 121 ms | 1212 ms | 145 ms | 0.21 ms |
| 5 | 123 ms | 1243 ms | 132 ms | 1.31 ms |

The negative gap in trial 2 means the poller ran before the `kqueue` waiter was scheduled. launchd reaps an app at once, so a quit leaves the process list as soon as the process exits. The "pid seen" column comes from a `pgrep` loop, not from the watcher. The watcher measured 58–127 ms from `open` to event in stage 1c. The "first window" column is the first on-screen, layer-0 window owned by Chess's pid, from `CGWindowListCopyWindowInfo` polled every 5 ms by [`firstwin.c`](probes/stage3/firstwin.c). That call needs no permission.

### Shrinking stops a 4 GiB allocation from growing swap, but only if the runtime is using its pages

[`swap_trials.sh`](probes/stage3/swap_trials.sh) runs a holder process on a 6 GiB file. The holder stands in for the runtime. It warms the file with 8 MiB `pread`s and maps it read-only, like the loader. After 10 s, a sampler reads `vm.swapusage`, free pages, the compressor size, and the pressure level every 100 ms. The sampler first records a 5 s idle window. In a `shrink` trial, the holder then runs `msync(MS_INVALIDATE)` over the whole file. Then [`alloc.c`](probes/stage3/alloc.c) maps 4 GiB of anonymous memory, fills it with xorshift output so the compressor cannot shrink it, and holds it for 4 s. "Swap growth" is the largest swap reading from the start of the allocation to 2 s after it ends, minus the reading at the start.

**Round 1: a holder that only warms once.** In this round the holder warmed the file and then slept. Trials ran in the order control, shrink, none, repeated 3 times. In `none`, no holder ran.

| trial | holder resident after warm | free at allocation start | swap growth |
|---|---|---|---|
| control 1 | 1895 MiB | 89 MiB | 3400 MiB, pressure reached critical |
| control 2 | 3455 MiB | 144 MiB | 499 MiB |
| control 3 | 4212 MiB | 153 MiB | 248 MiB |
| shrink 1 | 4421 MiB | 3538 MiB | 0 MiB |
| shrink 2 | 2256 MiB | 1631 MiB | 1104 MiB, pressure reached critical |
| shrink 3 | 4336 MiB | 3134 MiB | 164 MiB |
| none 1–3 | none | 1609–2235 MiB | 0, 0, 0 MiB |

The two arms overlap, so this round cannot tell shrink from control. The warm itself shows why. Warming 6 GiB ran at 0.35–0.40 GiB/s, and the kernel took pages while the warm was still running: only 1.9–4.4 GiB of the 6 GiB was resident when the warm finished. Clean file pages that nobody touches are the first thing the kernel reclaims. During the 10 s settle the kernel kept taking them, so by the time the allocation started, a passive holder held little that a shrink could free. Control 1 ran first, against a machine with 3 GB less swap in use, and absorbed the first round of swapping.

**Round 2: a holder that keeps its pages resident.** Every 250 ms the holder re-reads with `pread` the pages that `mincore` shows the kernel took. That is what the loader's hit path does when a client keeps calling `get`. Trials alternated control and shrink, 4 of each.

| trial | idle drift over 5 s | holder resident at allocation start | free at allocation start | swap growth | allocation time | holder re-read during allocation |
|---|---|---|---|---|---|---|
| control 1 | 16 MiB | 4007 MiB | 52 MiB | **1113 MiB** | 1187 ms | 2136 MiB |
| control 2 | 24 MiB | 4599 MiB | 63 MiB | **298 MiB** | 1193 ms | 1544 MiB |
| control 3 | 464 MiB | 4052 MiB | 58 MiB | **423 MiB** | 1367 ms | 2091 MiB |
| control 4 | 0 MiB | 3994 MiB | 65 MiB | **1001 MiB** | 1504 ms | 2236 MiB |
| shrink 1 | 8 MiB | 4564 MiB | 4471 MiB | **0 MiB** | 1073 ms | none |
| shrink 2 | 8 MiB | 5007 MiB | 4909 MiB | **0 MiB** | 1078 ms | none |
| shrink 3 | 32 MiB | 4055 MiB | 374 MiB | **231 MiB** | 1067 ms | none |
| shrink 4 | 40 MiB | 4591 MiB | 4642 MiB | **0 MiB** | 1067 ms | none |

Swap growth had a median of 712 MiB (298–1113) for control and 0 MiB (0–231) for shrink. The `MS_INVALIDATE` call took 299–342 ms for about 4–5 GiB. In 3 of 4 shrink trials, free memory at the allocation's start was within 0.5 GiB of what the holder had resident. In shrink 3, the last sample before the allocation read 374 MiB free. The sampler runs every 100 ms and the shrink took 333 ms, so that sample may predate the end of the shrink. The probe cannot tell that case from other processes taking the freed memory first. Pressure stayed below critical in every round 2 trial, so a pressure signal would not have triggered a shrink.

The control arm shows how a runtime that does not shrink hurts a game. While the game allocated, the holder lost up to 3.3 GiB of its pages and read 1.5–2.2 GiB back from SSD, so the two processes fought for the same memory for the whole 5 s window. The allocation also took longer: 1280 ms median for control against 1070 ms for shrink.

What these numbers do not show:

- The noise is large. One 5 s idle window drifted by 464 MiB, more than two of the control results. A swap gate needs several alternated runs and a median, not one run.
- The probes used a C holder, not the `Loader`. The loader adds per-tensor locking and a ledger, but it calls the same `pread`, `mincore`, and `msync`. Unit 2 below repeats this measurement with the real `Loader`.
- The 4 GiB allocation started a few milliseconds after the shrink. A real game starts allocating during its load, while the shrink is still in flight. The bench below handles that case.

### What this changes in the design

1. **The bench's runtime must keep calling `get`.** A runtime that holds a budget but does no work loses its pages to the kernel anyway, and then the control run cannot fail. The bench therefore runs a hold client inside the runtime. The client loops over the tensors that fit the current budget, so every `get` is a hit and the hit path re-reads stolen pages. That client is also issue #21's hit-path and concurrency check.
2. **"Without swap growing" needs a noise bound.** Swap moved by up to 464 MiB in 5 s with nothing running. The gate compares medians over alternated runs (section 4).
3. **Pressure cannot be the main trigger.** None of the round 2 controls reached critical, and the machine sits at warn most of the time. Pressure stays a fallback for untagged games, and it fires only at critical.
4. **Grow-back is slow under load.** Warming ran at 0.34–0.42 GiB/s on the loaded machine, against 1.8 GiB/s in the stage 2 quiet runs. Re-warming 5 GiB after a game takes about 13 s at that rate. The runtime raises the budget at once and warms in the background, and the bench reports the warm rate as issue #21 item 2 asks.

## How this design was chosen

Two shapes were sketched. Both use the same pure controller idea, a function from inputs and time to a budget target. They differ in what the controller is fed and who owns the set of running games.

**Shape A, an event reducer.** The watcher emits `Launched(app)` as today. A new `kqueue` thread arms `NOTE_EXIT` on every game pid the watcher reports and emits `Quit(pid)`. The controller keeps its own set of running game pids, built from those deltas.

**Shape B, a snapshot reconciler (picked).** The watcher already keeps a table of running pids, and every scan drops the pids that exited. Shape B keeps the resolved app in that table and has the watcher send `AppsChanged { events, running }` whenever the set of running apps changes. `events` holds the launches and quits since the last message. `running` holds every foreground app running now. The controller decides from `running` and uses `events` only to name the cause of a resize.

Shape B is picked for these reasons:

- **One owner for "what is running".** The watcher's scan is the only source. In shape A, the controller's pid set copies the watcher's table, and a lost or reordered event leaves the two out of step. In shape B, the next message overwrites any error.
- **It handles a game that is already running.** The watcher's first scan is a baseline, and today it reports nothing. In shape B, the first message carries the baseline as `running`, so a runtime started during a game shrinks at once. In shape A, it would never shrink for that game.
- **`kqueue` speed does not matter here.** `kqueue` reports a quit within 1 ms and polling within 100 ms. Grow-back then waits a grace period of seconds, so the 100 ms disappears. Shape A adds a thread and new `unsafe` code for a gain nobody can observe.
- **The same message serves `watch-launches` and stage 5.** The CLI prints `events`, and the menu shows `running` and the cause.

Shape A's real advantage is launch latency, and it doesn't have one. Both shapes see a launch through the same 100 ms poll.

## 1. Quit detection

Quits come from the watcher's existing 100 ms `proc_listpids` scan. The probe showed that an exited app leaves the process list within 1.3 ms of its `NOTE_EXIT`. The quit latency is therefore the poll interval, 100 ms at most, and it is measured end to end in the bench.

Changes in `src/launches/watcher.rs`:

```rust
/// A foreground app's identity, resolved once from its bundle when its pid execs it.
#[derive(Clone, Debug, Serialize)]
pub struct App {
	pub pid: i32,
	pub bundle_id: Option<String>,
	pub name: String,
	pub path: PathBuf,
	pub category: Option<AppCategory>,
	pub is_game: bool,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "event", rename_all = "lowercase")]
pub enum AppEvent {
	Launch { #[serde(serialize_with = "unix_seconds")] at: SystemTime, #[serde(flatten)] app: App },
	Quit { #[serde(serialize_with = "unix_seconds")] at: SystemTime, #[serde(flatten)] app: App },
}

/// Sent whenever the set of running foreground apps changes, and once at start with the baseline.
#[derive(Clone, Debug)]
pub struct AppsChanged {
	pub at: SystemTime,
	/// Launches and quits since the last message. Empty in the baseline message.
	pub events: Vec<AppEvent>,
	/// Every foreground app running now, the baseline's apps included.
	pub running: Vec<App>,
}

/// Which apps count as games: the declared category, plus bundle ids the user names.
#[derive(Clone, Debug, Default)]
pub struct GameRules { pub extra: Vec<String> }

/// Calls `on_change` on the watcher thread. Dropping the `Watcher` stops it.
pub fn watch(rules: GameRules, on_change: impl FnMut(AppsChanged) + Send + 'static) -> io::Result<Watcher>;
```

`Proc` gains `app: Option<App>`. It is set when `update` reports a new executable path and `launch()` resolves it to a foreground app. A pid that leaves the list with `app` set is a quit. `LaunchEvent` becomes `App` plus the `Launch` variant, and `watch-launches` prints one JSON line per `AppEvent`. Its stage 1c output keeps its fields and gains `"event": "launch"`. The existing `update` tests gain quit cases: a quit is reported once, the baseline is not reported as a launch, and a pid that is reused by a new app reports a quit followed by a launch.

## 2. The resize controller

`src/elastic/controller.rs` is pure. It makes no syscalls and reads no clock. The caller passes `now` with each input.

```rust
#[derive(Clone, Copy, Debug)]
pub struct Config {
	/// The budget with no game running.
	pub full: Bytes,
	/// The budget while a game runs. At least the largest tensor, so `get` never fails `TooLarge`.
	pub floor: Bytes,
	/// How long the reason for a shrink must stay gone before growing back.
	pub grace: Duration,
	/// The same for a shrink caused by pressure, which flaps more.
	pub pressure_grace: Duration,
	/// How long a shrink may take before `Resize::met_deadline` is false.
	pub shrink_deadline: Duration,
}

pub enum Input {
	Apps(AppsChanged),
	Pressure(PressureLevel),
	/// A wakeup the controller asked for through `Step::wake_at`.
	Tick,
	/// From the stage 5 menu. A paused controller targets `full` and ignores games and pressure.
	Pause(bool),
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Cause {
	Game { name: String },
	Pressure,
	GamesQuit { name: String },
	PressureEased,
	Paused,
	Resumed,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Target { pub budget: Bytes, pub cause: Cause, pub deadline: Instant }

#[derive(Debug, Default, PartialEq)]
pub struct Step {
	/// A new budget, only when it differs from the last target.
	pub resize: Option<Target>,
	/// When to send `Tick` next. `None` means no timer is needed.
	pub wake_at: Option<Instant>,
}

pub struct Controller {
	cfg: Config,
	games: Vec<App>,                 // running apps with is_game
	pressure: PressureLevel,
	paused: bool,
	/// When the last reason to stay small went away, and which grace applies.
	clear_since: Option<(Instant, Duration, Cause)>,
	target: Bytes,
}

impl Controller {
	pub fn new(cfg: Config) -> Self;            // target starts at full
	pub fn step(&mut self, now: Instant, input: Input) -> Step;
	pub fn games(&self) -> &[App];              // for RuntimeState
}
```

`step` updates the inputs and then recomputes the wanted budget from them. It never applies deltas to the budget. The rules, in order:

1. If the controller is paused, the target is `full`.
2. If a game is running or pressure is critical, the target is `floor`, and `clear_since` is cleared. The cause names the first game in `running`, or `Pressure`.
3. If neither holds and the target is `floor`, then on the first such step the controller sets `clear_since` to `now`, with `grace` after a game or `pressure_grace` after pressure. While `now < clear_since + grace`, the target stays `floor` and `wake_at` is the end of the grace period. After the grace period, the target is `full`, with cause `GamesQuit` or `PressureEased`. A game outranks pressure, so critical pressure can end while a game runs. Its `pressure_grace` still counts from when it ended: the grace period ends at the later of the two deadlines, and the cause follows the later one.

The rules cover these cases:

- **How much to shrink.** The controller shrinks to `floor`, not by the amount the game needs. A launch tells the runtime only that a game started, not how much memory the game wants. On a 16 GB machine, the game should get everything the runtime can give. The cost is reading the model back after the game, and that happens in the background. The runtime does no inference during a game in stage 3, so `floor` only has to hold one tensor. Stage 4 can learn a per-game reserve from the footprint a game reaches.
- **When to grow back.** The runtime grows back once `grace`, 10 s by default, has passed with no game running and pressure below critical. The grace absorbs a launcher that quits just before its game starts, and a game that crashes and restarts.
- **Overlapping games.** The target depends on whether `running` holds any game, so a second game changes nothing. The runtime grows only after the last game quits.
- **A game without the game category.** Many Steam and Windows ports declare no category. Two paths cover it. The first is `--game <bundle-id>` on `elastic run`, which feeds `GameRules` so the watcher marks the app `is_game`. The second is the pressure fallback below. A third path, treating any app whose footprint grows quickly as a game, was rejected for now. The footprint grows only as the game allocates, so the signal arrives together with the swap it should prevent, about as late as pressure.
- **Pressure as a fallback.** Only `Critical` shrinks. The machine spends most of its time at `Warn` with 9–13 GB of swap in use, so a `Warn` trigger would keep the runtime at `floor` almost always. Critical clears after `pressure_grace`, 60 s by default, and a long grace limits how often the runtime can grow into the next critical. In the probes, critical appeared in only 2 of 17 trials, so this path is a backstop, not a way to meet the predicate.

Tests are plain unit tests over input sequences with a fake `now`. They cover a launch and a quit, the grace timer through `wake_at`, a relaunch inside the grace period, two overlapping games, a baseline game at startup, `Warn` doing nothing, `Critical` then calm, pausing while shrunk, and no repeated `resize` for an unchanged target.

## 3. The runtime process

```
elastic run --model <gguf> --budget <MiB> [--floor <MiB>] [--grace <s>] [--game <bundle-id>]...
            [--paused] [--hold] [--events <path>]
```

- `--floor` defaults to the larger of the largest tensor rounded up to a page and 256 MiB.
- `--paused` starts the controller paused. The bench's control run uses it, so the control and the main run differ only in whether the controller may resize.
- `--hold` runs the hold client described below. Stage 4's inference loop replaces it.
- `--events` writes the log described in [the events file](#the-events-file). The bench learns what the runtime saw and did only from this file.

### Threads

```
watcher thread ── on_change ──┐
pressure (dispatch queue) ────┼──> mpsc::Sender<Input> ──> control thread (main)
socket, stage 5 ── Pause ─────┘                               │ owns Controller
                                                              │ calls Loader::set_budget inline
                                                              │ publishes RuntimeState
                                                              ▼
                                      warmer thread <── Warm { generation }
                                      hold client thread (with --hold)
                      all share Arc<Loader>
```

- **Control thread.** It runs `recv_timeout` until the controller's `wake_at` and calls `Controller::step`. On a `resize`, it calls `loader.set_budget(target.budget, target.deadline)` on the same thread. A 4 GiB shrink takes about 300 ms, and inputs queue meanwhile. Nothing else calls `set_budget`, so resizes never overlap. Before a shrink, it increments the warm generation, so the warmer stops at its next tensor. After a grow, it sends `Warm` to the warmer.
- **Warmer thread.** It calls `Loader::prefetch` on the tensors in file order that fit the budget, the hold client's set, until `charged` reaches the budget or the generation changes. That set fits whole, so no prefetch evicts a tensor of it to warm one past it (#156). `prefetch` already skips while an invalidation is in flight. The warmer also fills the budget at startup.
- **Hold client thread** (with `--hold` only). Each pass reads `loader.usage().budget`, takes the tensors in file order that fit that budget, calls `get` on each, and checks the bytes against a hash computed when the tensor was first read. After the shrink the hot set fits the floor, so the client keeps running without fighting the game. It counts hits, misses, hash mismatches, and `get` errors.
- **Pressure.** `pressure::subscribe` gains a `subscribe_with(f)` form that calls `f` on the dispatch queue, so it can send into the same channel. The watcher's `on_change` does the same. One channel and one consumer serialize all inputs, and the controller needs no lock.

The `Loader` is shared as `Arc<Loader>`. It is already `Sync`, and `set_budget` with concurrent `get`s is the case stage 2 designed for.

### State for stage 5

The control thread is the one writer of `RuntimeState`. It rebuilds the struct after every `step`, after every `set_budget`, and once a second for `charged` and `footprint`. It writes a line when the struct changed.

```rust
#[derive(Clone, Debug, Serialize)]
pub struct RuntimeState {
	pub seq: u64,
	#[serde(serialize_with = "unix_seconds")]
	pub at: SystemTime,
	pub budget: Bytes,
	pub full: Bytes,
	pub floor: Bytes,
	pub charged: Bytes,
	pub pinned: Bytes,
	pub footprint: Bytes,
	pub pressure: PressureLevel,
	pub paused: bool,
	pub games: Vec<String>,
	pub last_resize: Option<ResizeRecord>,
	pub warming: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct ResizeRecord {
	#[serde(serialize_with = "unix_seconds")]
	pub at: SystemTime,
	pub from: Bytes,
	pub to: Bytes,
	pub cause: Cause,          // the menu renders {kind: "game", name: "Chess"} as "shrank for Chess"
	/// `at` is when the control thread called `set_budget`. The call returned at `at + took_ms`.
	pub took_ms: u64,
	pub met_deadline: bool,
	pub still_pinned: Bytes,
}
```

The stage 5 socket is a Unix domain socket at `$TMPDIR/elastic-<uid>.sock`, with newline-delimited JSON. On connect, the server sends the current `RuntimeState`. After that, it sends one line per change, so the menu updates within the 1 s that stage 5 requires without polling. A client sends `{"pause": true}` or `{"pause": false}`, and the socket thread turns each into `Input::Pause`. Stage 3 builds none of the socket. It builds the struct and the `--events` file, whose `state` lines are the lines the socket will send.

### The events file

`RuntimeState` stays what the menu needs. It holds game names only, and its `at` is when the control thread rebuilt it. That time can trail the watcher by a whole `set_budget` call, because inputs queue while a shrink runs. So the bench cannot read launch or quit times from it. The `--events` file therefore carries three kinds of lines, tagged by `line`:

```rust
#[derive(Serialize)]
#[serde(tag = "line", rename_all = "lowercase")]
pub enum EventLine {
	/// A changed `RuntimeState`. The stage 5 socket sends only these.
	State(RuntimeState),
	/// Each `AppEvent` of an `AppsChanged`, written when the control thread receives it, before it
	/// calls `step`. `at` is the watcher's scan time, not the time of the write.
	App(AppEvent),
	/// The hold client's counters since start. Written once a second while they change, and once
	/// more when `elastic run` exits on SIGTERM.
	Hold(HoldStats),
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct HoldStats {
	pub passes: u64,
	pub hits: u64,
	pub misses: u64,
	pub hash_mismatches: u64,
	/// Every `get` error, `Pinned` included.
	pub get_errors: u64,
	/// `TooLarge` refusals of a tensor that fit the budget when the pass chose it, because a
	/// shrink landed before its `get`. Counted apart from `get_errors` so a bench that sets its
	/// floor below the largest tensor can tell the race from a real error. In `elastic run` the
	/// floor is at least the largest tensor, so this must stay 0.
	pub too_large_after_shrink: u64,
	pub reread: Bytes,
	/// The first failure counted in `get_errors`: the tensor's name, `get` or `read`, and the
	/// error, errno included.
	pub first_error: Option<HoldError>,
}
```

The control thread stays the only writer. It reads `HoldStats` from atomics that the hold client increments. Every timestamp in the file is wall-clock time in unix seconds with microseconds, the same clock the bench uses for its own marks.

`charged` is the ledger's number, not `mincore`. A whole-file `mincore` costs 29–42 ms per GiB, so the runtime does not read it once a second. The bench reads `mincore` itself.

## 4. The end-to-end bench

`elastic bench resize` runs the PLAN predicate. It spawns `elastic run` as a child process, launches and quits Chess, and runs a second process that allocates the target amount.

### Model file

No real model larger than 4 GiB is on this machine. The bench writes a synthetic GGUF with a streaming form of `gguf::testutil::GgufBuilder`. Today `build()` makes the whole file in memory, which is not possible for 6 GiB on this machine. The file has 32 blocks of Q4_K tensors sized like an 8B model, about 6 GiB in total. It goes to `$TMPDIR`, is written with `F_NOCACHE`, and is deleted at the end. The kernel does not see a difference between this file and a real model of the same size: both are clean file pages read by `pread`.

The defaults are `--budget 5120`, `--floor 256`, and `--alloc 4096`, all in MiB. The shrink frees 4.75 GiB, which covers the 4 GiB allocation and leaves some margin for other processes.

### One run

1. Write or reuse the synthetic model. Start `elastic run --hold --grace 3 --events <file>`, adding `--paused` for a control run. Wait until `charged` reaches the budget and the bench's own `mincore` of the file reads at least 90% of the budget. If that takes more than 60 s, the run is void. On a loaded machine the warm runs at about 0.4 GiB/s, so it takes about 13 s.
2. Start the sampler thread. It reads `vm.swapusage`, free pages, the compressor size, and the pressure level every 50 ms. Record 5 s of idle samples.
3. Run `open -a Chess` and record `t_open`. Find Chess's pid with `proc_listpids`, read its start time with `proc_pidinfo(PROC_PIDTBSDINFO)`, and arm `NOTE_EXIT` on it. Poll `CGWindowListCopyWindowInfo` every 5 ms for its first layer-0 window, `t_window`.
4. **Allocate when the game has finished loading.** Start the allocator child at `t_window`. It maps `--alloc` MiB of anonymous memory and fills it with incompressible data, as `alloc.c` does. Then it holds the memory for 4 s and reports its fill time. This matches the PLAN wording: by the time the game has loaded, a second process can take the target amount without swap. `--alloc-at open` starts the allocator at `t_open` instead, so the game's allocation races the shrink. That mode is reported and not gated. The allocator fills 4 GiB in about 1.07 s, about 3.7 GiB/s, and the shrink ends 0.4–0.65 s after `open`, so up to half the fill would come before the shrink. A real game reads and decompresses assets for seconds before it allocates that much, so the race mode is harsher than a real launch.
5. Read from the runtime's `--events` file the `app` line for Chess's launch, whose `at` is `t_seen_launch`, and the `ResizeRecord` of the shrink. The shrink returned at `t_shrunk`, which is its `at + took_ms`.
6. After the allocator exits, quit Chess with an Apple Event. Record `t_exit` from `NOTE_EXIT`. Read from the events file the `app` line for Chess's quit, whose `at` is `t_seen`, and the `ResizeRecord` of the grow, whose `at + took_ms` is `t_grow`. `t_warm` is the `at` of the first `state` line after the grow with `warming` false. The state is rebuilt once a second, so `t_warm` can be up to 1 s late. Kill Chess if it is still running after 5 s, so the bench never leaves Chess open.
7. Stop `elastic run` with SIGTERM and read the last `hold` line, which `elastic run` writes as it exits. Delete the model file if the bench made it.

### Definitions

- **"Before the game finishes loading"** means `t_shrunk < t_window`, and `met_deadline` is true. `t_window` is Chess's first on-screen window, 1.15–1.71 s after `open` in the probe. Chess loads fast, so this is a strict bound. A large game takes many seconds to show its first window. The bench also reports the margin, `t_window - t_shrunk`.
- **Watcher latency** is `t_seen_launch` minus Chess's process start time. The bench also reports the time from `t_open`. That number includes the time `open` takes to start the process, which was 121–197 ms to a visible pid in the probe.
- **Shrink latency** is `ResizeRecord::took_ms`, together with `t_shrunk - t_seen_launch`.
- **Quit latency** is `t_seen - t_exit`. It should be at most 100 ms plus one scan.
- **Grow-back** is `t_grow - t_exit`, which should be `grace` plus the quit latency. The bench also reports `t_warm - t_grow` and the warm rate in GiB/s.
- **Swap growth** is the largest `vm.swapusage` used value from `t_open` to 2 s after the allocator exits, minus the value at `t_open`.
- **Idle drift** is the largest minus the smallest swap reading in the 5 s idle window.

### Criteria

A session runs 5 control and 5 main runs, alternated, starting with a control. A run is void, and the bench repeats it once, if its idle drift exceeds 128 MiB, or if the runtime did not reach 90% resident before the launch. A session with more than 2 void runs fails.

The session passes when all of these hold:

- Median swap growth over the main runs is at most 64 MiB, and no main run exceeds 256 MiB. In the round 2 probe, shrink runs were 0, 0, 0, and 231 MiB.
- Median swap growth over the control runs is at least 256 MiB. In the round 2 probe, control runs were 298–1113 MiB. If the controls do not reach this, the session is void, not passed, because the check could not have failed.
- In every main run, `t_shrunk < t_window` and `met_deadline` is true.
- In every main run, the watcher saw the launch within 250 ms of Chess's process start.
- In every main run, the budget is back to full within `grace + 0.5 s` of `t_exit`, and `warming` ends within 120 s.
- In every run, the last `hold` line shows 0 `hash_mismatches` and 0 `get_errors`. A `Pinned` error counts as an error. A `TooLarge` counts as an error too, including `too_large_after_shrink`. The floor is at least the largest tensor, so `get` never fails `TooLarge`, and any nonzero `too_large_after_shrink` is a bug. The bench fails the run on it. A run fails if its events file lacks the final `hold` line, the launch or quit `app` line, or, in a main run, the shrink or grow `ResizeRecord`.
- After each shrink, the bench's `mincore` of the file reads at most `floor + still_pinned + 2 MiB`, the stage 2 read-ahead slack.

A control run differs from a main run only by `--paused`. In a control run, Chess launches, the controller logs the game but keeps the target at `full`, the hold client keeps re-reading the pages that the game's allocation takes, and swap grows. The probe's control runs show the expected pattern: 52–65 MiB free at the allocation start, 298–1113 MiB of swap growth, and 1.5–2.2 GiB re-read by the holder during the allocation.

The bench reports, without gating: the allocator's fill time, the hold client's hit rate and re-read MiB, the warm rate after grow-back, the pressure levels seen, and the swap and free memory at the start.

### Issue #21, item by item

| # | claim | check in stage 3 |
|---|---|---|
| 1 | Freed memory reaches another process | The swap growth criterion, main against control. This is the measurement the probe ran, now with the real loader and a real launch. |
| 2 | Throughput under the real workload | The warm rate after grow-back is measured with the machine in whatever state it is, and reported with the swap in use and the pressure level. It is not gated, for the same reason stage 2 did not gate the loaded runs: page reclaim sets the rate. The probe measured 0.34–0.42 GiB/s. Unit 2 also reports it. |
| 3 | The hit path on the real file | Unit 3 runs the hold client on the real 1.28 GB model with a budget larger than the file, so every pass after the first is all hits, under the machine's own pressure. It counts stolen-page re-reads and hash mismatches, and it times the hit probe. In the end-to-end bench, the hold client exercises the same path on the synthetic model. |
| 4 | Concurrency on the real file | Unit 3 runs two hold clients and a thread that resizes the budget between 1024 and 128 MiB every 200 ms on the real model, for 60 s. It checks hashes, the absence of `get` errors other than `Pinned`, and `mincore` against `budget + still_pinned` at each quiescent point. The end-to-end bench repeats a shrink under a running client. |
| 5 | A real shrink under pressure | Every main run shrinks about 4.75 GiB under the machine's own pressure and gates on `met_deadline`. The synthetic file is the right size, and its tensor layout follows an 8B model. |
| 6 | A model larger than RAM | Out of scope. Stage 3 needs a model larger than its shrink, not larger than RAM. A 20 GiB synthetic file would also need 20 GiB of the 34 GiB free disk, which is too much for a routine bench. It stays open in #21 until the Qwen download is decided. |

## 5. PR sequence

Each unit lands alone, with its own check. The riskiest unit comes first, after one small prerequisite.

1. **`feat(gguf): stream a synthetic GGUF to disk`.** This adds `GgufBuilder::write_streaming(path)`, which writes the header and then fills tensors in 8 MiB chunks with `F_NOCACHE`. It also adds a `model_8b_like(size)` layout. Check: a 6 GiB file parses back to the same tensor table, the writer's footprint grows by less than 64 MiB, and a 64 MiB file matches `build()` byte for byte in CI.
2. **`bench(loader): two-process shrink with the real loader`.** This is the riskiest unit. It answers whether the probe's result holds with the `Loader`: whether a shrink with `set_budget` lets a second process allocate 4 GiB with no swap growth while a hold client runs. It adds `elastic bench pair`, which is the probe ported to the real loader with no watcher, controller, or Chess. Commit `docs/bench/pair.md`. Check: the swap criteria of section 4 over 5 alternated pairs. If the main median exceeds 64 MiB, stop before unit 4, record the result in `.audit/decisions.tsv`, and redesign the release path.
3. **`bench(loader): hit path and resize concurrency on the real model`.** This extends `elastic bench serve` with `--pattern hot` and `--resize-every <ms>`, as section 4 describes for #21 items 3 and 4. Check: 0 hash mismatches, no errors other than `Pinned`, `mincore` within `budget + still_pinned + 2 MiB` at quiescent points, and a hit-only pass with a hit rate of at least 99%. The results go into `docs/bench/serve.md`.
4. **`feat(launches): report quits and the running app set`.** This adds `App`, `AppEvent`, `AppsChanged`, `GameRules`, and the callback form of `watch`. It moves `watch-launches` to the new types. Check: unit tests on `update` for quits, reuse, and the baseline. Also a test that launches Chess, quits it, and sees one launch and one quit within 300 ms of the exit. The Chess test is ignored in CI, like the 1c test.
5. **`feat(elastic): resize controller`.** This is the pure `Controller` from section 2. Check: the unit tests listed in section 2.
6. **`feat(cli): elastic run`.** This adds the control thread, warmer, hold client, `subscribe_with`, `RuntimeState`, `EventLine`, and `--events`. Check: an integration test on a 64 MiB synthetic model. It feeds the control loop a scripted `AppsChanged` through a test seam and asserts the events file shows the `app` lines with the scripted `at`, the shrink, the grace, the grow, and a final `hold` line, with `mincore` at the floor after the shrink. A manual run with Chess is recorded in the PR.
7. **`feat(bench): elastic bench resize verifies stage 3`.** This is section 4. Commit `docs/bench/resize.md` and the JSON. Tick stage 3 in the PLAN if the session passes, and comment on #21 with the item mapping.

Units 1 to 3 do not depend on 4 to 6, and units 4 and 5 do not depend on each other.

## 6. Open unknowns

- **Who takes freed memory first.** In shrink 3 of round 2, free memory read 374 MiB just before the allocation, and swap grew 231 MiB. Either the sample came before the shrink finished, or other processes took the freed pages first. Unit 2 samples every 20 ms around the shrink to tell these apart.
- **Chess is a weak stand-in for a game.** It is game-tagged and real, but it allocates little and shows a window in about 1.2 s. The allocator child supplies the memory demand. A real game's load mixes reads, decompression, and allocation over seconds, which gives the shrink more time than the bench does.
- **The probe's state drift.** The probes added 3 GB to swap over about 20 minutes, and every trial ran on a machine changed by the one before it. Alternating arms spreads that drift across both arms, but it does not remove it.
- **Grow-back competes with the user.** Warming 5 GiB at 0.4 GiB/s keeps the SSD busy for about 13 s after a game. The warmer could rate-limit itself. That waits until someone notices.
- **The floor during a game.** The hold client keeps running at the floor. A real inference loop at a 256 MiB floor would miss on almost every `get`. Stage 4 decides what runs during a game.

## PLAN change

The stage 3 predicate said "without swap growing". On this machine swap drifted by up to 464 MiB in 5 s with nothing running, so a strict "no growth" fails on noise alone. A runtime that does no work also loses its pages to the kernel without shrinking, so the check passes even when nothing shrinks. The PLAN now names a hold client, a no-shrink control, and medians.
