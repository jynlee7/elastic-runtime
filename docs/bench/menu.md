# Stage 5 predicate: `elastic bench menu`

Stage 5 is done when the menu-bar app shows, within 1 s of a change, the runtime's budget, footprint, pressure and the last shrink or grow with its cause, and can pause and resume resizing, all read over the local socket. This bench checks that end to end with the real app, a real `elastic run` and a real Chess launch, unit 5 of the [stage 5 design](../design/stage5-menubar.md), section 3 item 3.

**Verdict: met. Over 5 runs, the app showed every launch, pause, resume and quit within 12 ms. The bar is 1000 ms.** The control, a client held 1.5 s late, fails every action in every run, so the bench can fail.

## How it measures

Each run starts a fresh `elastic run` (release build, budget 64 MiB, floor 32 MiB, `--grace 0`, `--socket` in a temp dir, `--events`) on a generated model that fits the budget (8 blocks, hidden 1024), and the app (`menubar/make-app.sh`, release build) with `ELASTIC_MENU_TRACE`. It waits for the app's first applied line, then runs four actions 1.5 s apart: `open -a Chess`, pause, resume, and a quit Apple Event.

- **Action time.** Launch and quit use the watcher's `at` from the `app` lines in `--events`. Pause and resume use the bench's clock just before it writes `{"pause":…}` to its own connection.
- **Shown time.** The first `state` line in `--events` that reflects the action, matched by content (Chess in `games` with cause `game`; `paused` flipped; empty `games` with cause `games_quit`). The app's first trace entry with `seq` at or above that line's is when the app applied it. Lag is shown time minus action time. Both clocks are wall-clock on this machine.
- **Per field.** All fields ride on one snapshot line, so a field is shown when its line is. The JSON holds, per action, the first line after it whose `budget`, `cause`, `paused`, `games`, `footprint` or `pressure` differs from the last line before it, and the lag to the app showing it.
- **Pass.** 5 non-void runs, and the worst lag of each action at most 1000 ms.

## Results (`menu.json`)

Final run 2026-11-28 (an earlier run of the same code before a review fix had the same shape, worst lags 8, 2, 3 and 36 ms) on an Apple M3 (8 cores, 16 GB), macOS 26.1. Conditions: **load average 3.1 before the final run (5.3 before the first)** (`mediaanalysisd` at 88% of a core, WindowServer, Chrome and Messages busy), **swap 14.9 of 16.4 GB in use** and about 64 MB of free pages, so the machine was under memory pressure. The 64 MiB model does not stress that, but the system was not idle. The bench does not stop other apps.

| run | launch ms | pause ms | resume ms | quit ms | publish ms (launch/pause/resume/quit) | launch from Chess start ms | worst apply ms (all lines) | footprint / pressure changes |
|---|---|---|---|---|---|---|---|---|
| 1 | 4 | 0 | 1 | 1 | 3 / 0 / 1 / 0 | 35 | 437 | 6 / 1 |
| 2 | 7 | 1 | 3 | 1 | 6 / 0 / 2 / 1 | 78 | 108 | 5 / 1 |
| 3 | 5 | 1 | 2 | 2 | 4 / 0 / 2 / 0 | 19 | 80 | 5 / 1 |
| 4 | 12 | 2 | 3 | 1 | 12 / 2 / 3 / 1 | 95 | 82 | 5 / 1 |
| 5 | 6 | 1 | 2 | 0 | 6 / 0 / 2 / 0 | 100 | 86 | 5 / 1 |

| action | worst lag ms | bar ms | result |
|---|---|---|---|
| Launch | 12 | 1000 | pass |
| Pause | 2 | 1000 | pass |
| Resume | 3 | 1000 | pass |
| Quit | 2 | 1000 | pass |

- **Per field.** For each action, `budget`, `cause` and the action's own field (`games` for launch and quit, `paused` for pause and resume) changed on the same line and had the same lag as the headline, at most 12 ms. `footprint` changed on its own 250 ms refresh, not with the action: in the pause window its first change reached the app 31 to 284 ms after the pause (5 of 5 runs), in the launch and quit windows in 3 of 5 and 2 of 5 runs, at most 46 ms. Launch took 19 to 100 ms from Chess's process start, which adds the watcher's poll to the table's launch column.
- **Pressure.** Pressure changed once per run (the machine's own level, outside the four action windows), so no per-action pressure lag was measured, and the bench cannot cause a pressure change safely. The pressure bound rests on the runtime test in `runtime/tests.rs` (a pressure line within 100 ms) and the "worst apply" column. The slowest line of any kind took 437 ms in run 1 (likely the app's first line while its status item starts, which the design measured at 316 ms, inferred) and the others at most 108 ms.
- **What limits the number.** The lag is a thread wake in the runtime, one socket write and the app's main-queue hop, so it sits in milliseconds. Publishing used to be the limit, because a pause or a pressure change waited up to 1.05 s for the next refresh (#49 fixed it). The publish column holds nearly all of the launch lag. The first run before the review fix saw a quit at 36 ms, all of it publish time.
- **Did the work happen.** Each run's JSON has the matched `seq` of every action, and the app's trace holds 8 to 10 lines per run against 10 to 12 state lines. Pause and resume are visible in the events as `paused` flips with causes `paused` and `resumed`.

## Control: a late client

`elastic bench menu --client-delay 1500` puts a relay between the runtime and the app that holds each line 1.5 s. Everything else is the same (`menu-control.json`).

| action | worst lag ms | bar ms | result |
|---|---|---|---|
| Launch | 1511 | 1000 | fail |
| Pause | 1507 | 1000 | fail |
| Resume | 1507 | 1000 | fail |
| Quit | 1510 | 1000 | fail |

The bench exits non-zero. All 20 action lags are 1504 to 1511 ms, 4 to 11 ms over the delay, so the bench sees what it is told to see. The 1 s bound sits far from both outcomes (at most 12 ms with a live client, at least 1504 ms with a late one), so these runs do not show how close to 1 s the bench starts to fail.

## Limits

- The model is small, so a shrink or grow returns in a few milliseconds. The state line is written when `set_budget` returns, so a full-size shrink adds its duration to a launch's lag. Stage 3 measured 78 to 102 ms for a 2.3 GiB shrink and the deadline is 1 s, so this is inferred to stay under the bar for typical sizes and could pass 1 s only at the deadline. This bench does not cover it.
- Launch and quit are stamped by the watcher's scan, so the first 0 to 100 ms of watcher delay is outside the headline lag and is in the "launch from Chess start" column.
- `--grace 0` makes the quit's grow immediate, so quit and grow are one action. With the default 10 s grace, the grow comes 10 s after the quit and its lag is the same path.
- The clicks are not driven. The pause request comes from the bench's socket, not from a click in the menu, because a click needs Accessibility permission. The app's own request path is covered by `swift test` and the design's probes.
- Screen capture is blocked for this shell, so "shown" means the app applied the line to its model, about one 16 ms frame before the menu redraws.

## Reproduce

```sh
menubar/make-app.sh
cargo build --release
target/release/elastic bench menu --json docs/bench/menu.json
target/release/elastic bench menu --client-delay 1500   # must fail
```
