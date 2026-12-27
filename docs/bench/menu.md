# Stage 5 predicate: `elastic bench menu`

Stage 5 is done when the menu-bar app shows, within 1 s of a change, the runtime's budget, footprint, pressure and the last shrink or grow with its cause, and can pause and resume resizing, all read over the local socket. This bench checks that end to end with the real app, a real `elastic run` and a real Chess launch, unit 5 of the [stage 5 design](../design/stage5-menubar.md), section 3 item 3.

**Verdict: met. Over 5 runs, the app showed every launch within 72 ms of Chess's process start, every quit within 87 ms of Chess's exit, and every pause and resume within 3 ms of the request. The bar is 1000 ms.** These times include the launch watcher's delay. The control, a client held 1.5 s late, fails every action in every run, so the bench can fail.

## How it measures

Each run starts a fresh `elastic run` (release build, budget 64 MiB, floor 32 MiB, `--grace 0`, `--socket` in a temp dir, `--events`) on a generated model that fits the budget (8 blocks, hidden 1024), and the app (`menubar/make-app.sh`, release build) with `ELASTIC_MENU_TRACE`. It waits for the app's first applied line, then runs four actions 1.5 s apart: `open -a Chess`, pause, resume, and a quit Apple Event.

- **Action time.** When the change happened. Launch uses Chess's process start. Quit uses Chess's `NOTE_EXIT`, from a thread that waits on the exit before the bench sends the quit, so the time is when that thread wakes. It is the quit mark's `at` in the JSON. Pause and resume use the bench's clock just before it writes `{"pause":…}` to its own connection. For launch and quit, the watcher's `at` from the `app` line is kept as `seen_at`. The "from watcher" column is shown time minus `seen_at`, which leaves out the watcher's delay.
- **Shown time.** The first `state` line at or after `seen_at` in `--events` that reflects the action, matched by content (Chess in `games`; `paused` flipped; Chess gone from `games`). The app's first trace entry with `seq` at or above that line's is when the app applied it. Lag is shown time minus action time. Both clocks are wall-clock on this machine.
- **Per field.** All fields ride on one snapshot line, so a field is shown when its line is. The JSON holds, per action, the first line after it whose `budget`, `cause`, `paused`, `games`, `footprint` or `pressure` differs from the last line before it, and the lag to the app showing it.
- **Shrink after launch.** Not judged. When pressure has already shrunk the budget to the floor, the launch does not change it, and the cause stays `pressure`. The table reports the shrink's lag from the launch, its cause and the pressure on the line that showed the launch, or `none` when the budget did not shrink after the launch (#162).
- **Grow after quit.** Not judged. The runtime holds the grow while pressure is critical or in its 60 s grace, so the grow can come late with cause `pressure_eased`, or not within the run. The table reports the grow's lag from the quit, its cause and the pressure on the line that showed the quit, or `held` when the budget had not grown by the end of the run (#122).
- **Pass.** 5 non-void runs, and the worst lag of each action at most 1000 ms. For launch and quit, the lag includes the watcher's delay.

## Results (`menu.json`)

Final run 2026-12-01 on an Apple M3 (8 cores, 16 GB), macOS 26.1. Conditions: **load average 8.8 before the run** (other benches and builds were running), **swap 16.7 of 17.0 GB in use after it**, so the machine was under memory pressure. The 64 MiB model does not stress that, but the system was not idle. The bench does not stop other apps.

| run | launch ms | pause ms | resume ms | quit ms | from watcher ms (launch/quit) | publish ms (launch/pause/resume/quit) | worst apply ms (all lines) | footprint / pressure changes |
|---|---|---|---|---|---|---|---|---|
| 1 | 72 | 0 | 2 | 18 | 2 / 1 | 2 / 0 / 1 / 0 | 306 | 10 / 1 |
| 2 | 28 | 0 | 1 | 73 | 4 / 0 | 4 / 0 / 1 / 0 | 62 | 10 / 1 |
| 3 | 39 | 0 | 2 | 85 | 3 / 0 | 3 / 0 / 1 / 0 | 47 | 12 / 1 |
| 4 | 31 | 1 | 3 | 18 | 3 / 1 | 3 / 0 / 2 / 0 | 44 | 10 / 1 |
| 5 | 22 | 0 | 2 | 87 | 3 / 1 | 3 / 0 / 2 / 1 | 46 | 10 / 1 |

| action | worst lag ms | bar ms | result |
|---|---|---|---|
| Launch | 72 | 1000 | pass |
| Pause | 1 | 1000 | pass |
| Resume | 3 | 1000 | pass |
| Quit | 87 | 1000 | pass |

- **Per field.** For each action, `budget`, `cause` and the action's own field (`games` for launch and quit, `paused` for pause and resume) changed on the same line and had the same lag as the headline. `footprint` changed on the launch line in 5 of 5 runs. In the other windows it changed on its own 250 ms refresh, not with the action: 0 to 174 ms after the pause (4 of 5 runs), 429 ms after the resume (1 of 5) and 87 to 258 ms after the quit (2 of 5).
- **Pressure.** Pressure changed once per run (the machine's own level, outside the four action windows), so no per-action pressure lag was measured, and the bench cannot cause a pressure change safely. The pressure bound rests on the runtime test in `runtime/tests.rs` (a pressure line within 100 ms) and the "worst apply" column. The slowest line of any kind took 306 ms in run 1 (likely the app's first line while its status item starts, which the design measured at 316 ms, inferred). In the other runs, no line took more than 62 ms.
- **What limits the number.** For launch and quit, the watcher's 100 ms scan limits the number. The watcher saw each change 17 to 86 ms after it happened, and from that point to the app the time was at most 4 ms. Pause and resume skip the watcher. Their lag is a thread wake in the runtime, one socket write and the app's main-queue hop, so it stays within a few milliseconds. Publishing used to be the limit, because a pause or a pressure change waited up to 1.05 s for the next refresh (#49 fixed it).
- **The watcher's delay is gated.** The bench was run once with the watcher's scan slowed to 5 s, a local change that is not committed (2 runs). Launch reached the app 2898 and 3422 ms after Chess started, and the bench failed. Before this change, the same setup passed with launch at 4 ms, because the lag started at the watcher's own stamp.
- **Did the work happen.** Each run's JSON has the matched `seq` of every action, and the app's trace holds 13 to 18 lines per run against 15 to 19 state lines. Pause and resume are visible in the events as `paused` flips with causes `paused` and `resumed`.

## Control: a late client

`elastic bench menu --client-delay 1500` puts a relay between the runtime and the app that holds each line 1.5 s. Everything else is the same (`menu-control.json`).

| action | worst lag ms | bar ms | result |
|---|---|---|---|
| Launch | 1572 | 1000 | fail |
| Pause | 1506 | 1000 | fail |
| Resume | 1510 | 1000 | fail |
| Quit | 1604 | 1000 | fail |

The bench exits non-zero. All 20 action lags are 1501 to 1604 ms. Each is the delay plus at most 10 ms, plus the watcher's delay for launch and quit, so the bench sees what it is told to see. The 1 s bound sits far from both outcomes (at most 87 ms with a live client, at least 1501 ms with a late one), so these runs do not show how close to 1 s the bench starts to fail. The relay holds lines only after the runtime publishes them, so it cannot show that the watcher's delay is caught. The slow-watcher run above shows that.

## Limits

- The model is small, so a shrink or grow returns in a few milliseconds. The state line is written when `set_budget` returns, so a full-size shrink adds its duration to a launch's lag. Stage 3 measured 78 to 102 ms for a 2.3 GiB shrink and the deadline is 1 s, so this is inferred to stay under the bar for typical sizes and could pass 1 s only at the deadline. This bench does not cover it.
- `--grace 0` makes the quit's grow immediate unless pressure holds it, so quit and grow usually come on one line. With the default 10 s grace, the grow comes 10 s after the quit and its lag is the same path.
- The clicks are not driven. The pause request comes from the bench's socket, not from a click in the menu, because a click needs Accessibility permission. The app's own request path is covered by `swift test` and the design's probes.
- Screen capture is blocked for this shell, so "shown" means the app applied the line to its model, about one 16 ms frame before the menu redraws.

## Reproduce

```sh
menubar/make-app.sh
cargo build --release
target/release/elastic bench menu --json docs/bench/menu.json
target/release/elastic bench menu --client-delay 1500   # must fail
```
