# Stage 5: the menu-bar app

PLAN's predicate: a menu-bar icon shows the budget, footprint, pressure, and last resize with its cause within 1 s of a change, pauses and resumes resizing, and reads state over a local socket. Stage 3 built most of the runtime side. The control thread owns the `Controller`, which has `Phase::Paused` and `Input::Pause`, and it is the only writer of `RuntimeState`. This stage adds the socket and the app, and it closes a gap in how often the state is published.

## 1. Data shapes

### The snapshot is `RuntimeState`, unchanged

Each line is a full snapshot, never a diff, so a client that misses lines loses nothing. The wire bytes are the `--events` `state` lines, `{"line":"state","seq":…}`, and the control thread serializes each line once for both outputs.

The app reads these fields (`candidates` came with section 5): `seq`, `at`, `budget`, `full`, `floor`, `resident`, `footprint`, `pressure`, `paused`, `games`, and `last_resize`. Swift's `Decodable` skips unknown keys, so new fields do not break an older app, but a renamed or removed field does.

The memory row reads "Holding 1.2 GiB (model) + 20 MiB". The first figure is `resident`, the bytes of the model's resident tensors that `mincore` finds in RAM. It is not `charged`, the bytes the loader counts against the budget: macOS can take clean pages the loader still charges, and with no hold client nothing reads them back. A scan costs 18–25 ms per GiB held, so a sampler thread runs it, not the control thread. It rests 100 times as long as the last scan took and at least 1 s, which keeps it near 1% of one core, and the control thread wakes it after each resize. The second figure is `footprint`, the kernel's `ri_phys_footprint`, which counts only anonymous and dirty memory and so leaves out the clean, file-backed model pages. Footprint alone read 0.0 GiB with 1.2 GiB of weights in RAM (#137). One table turns a `Cause` into menu text:

| `cause.kind` | Menu text |
|---|---|
| `game` | shrank for Chess |
| `pressure` | shrank for memory pressure |
| `games_quit` | grew after Chess quit |
| `pressure_eased` | grew after pressure eased |
| `paused` | grew, resizing paused |
| `resumed` | shrank when resizing resumed |

### Gap: the runtime publishes up to 1.05 s late

The stage 3 design says the control thread rebuilds the state after every step. The code does so only when a step resizes (`Control::step` calls `refresh` inside `if let Some(target)`). A pause from `Full`, pressure going from normal to warn, and `footprint` all wait for the 1 s `REFRESH`, checked after a `recv_timeout` of up to 50 ms. The worst case is about 1.05 s before any socket I/O. The fix:

- `write_state(false)` after every `step`, whether or not it resized. The `differs` check already drops lines that change nothing.
- `REFRESH` drops to 250 ms for the sampled fields (`footprint`, `charged`, and `warming`). `self_footprint` is one `proc_pid_rusage` call, and a line is about 390 bytes.

A resize counts as changed when `set_budget` returns, at `last_resize.at + took_ms`. A pause sent during a shrink waits in the channel until the shrink ends, at most `shrink_deadline` (1 s).

### Socket protocol

The socket is a Unix stream socket at `<darwin user temp dir>/elastic-<uid>.sock`, with mode 0600. Both sides find the directory with `confstr(_CS_DARWIN_USER_TEMP_DIR)`, not `$TMPDIR`, because a login item and a shell can see different environments. The probe's path is 72 bytes, under the 104-byte `sun_path` limit. `elastic run --socket <path>` overrides the path for tests.

```rust
/// Client to server, one JSON object per line.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
	pub pause: bool,
}

/// The latest state line. The control thread is the only writer, and each client's writer
/// thread reads it.
pub struct Publisher {
	slot: Mutex<Published>,
	changed: Condvar,
}

#[derive(Clone)]
pub struct Published {
	pub seq: u64,
	pub line: Arc<str>,
}

impl Publisher {
	/// Called by `write_state` with the line it also writes to `--events`. Never blocks on a client.
	pub fn publish(&self, seq: u64, line: Arc<str>);
	/// Returns the latest line once its `seq` is above `seen`, or `None` after `timeout`.
	pub fn next_after(&self, seen: u64, timeout: Duration) -> Option<Published>;
}
```

- **Subscribe.** Connecting subscribes. The server sends the latest line at once, then each newer one. The server queues nothing beyond the kernel's socket buffer. When a slow client lets that buffer fill, the writer thread blocks, and the next line it sends is the latest. The client drains the old lines in the buffer first, and it keeps only the last one it reads. The control thread never blocks.
- **Pause and resume.** The client sends `{"pause":true}` or `{"pause":false}`. The reader thread turns it into `Msg::Pause` on the runtime's one input channel, beside the watcher and the pressure listener. The next state line with the new `paused` value is the acknowledgement. Pausing twice changes nothing, and `differs` writes no line.
- **Errors.** A line that does not parse as a `Request` closes that connection, so the control thread sees only typed `Msg` values.
- **Lifecycle.** At startup, `elastic run` takes an exclusive `flock` on `<path>.lock` without blocking, and it holds the lock for its lifetime. A held lock means another runtime owns the socket, and `elastic run` exits with an error. With the lock taken, a socket at the path is stale, so the runtime unlinks it and binds. The runtime checks the type with `lstat`. Anything at the path that is not a socket, a symlink included, makes `elastic run` exit with an error and leaves the file alone. The lock covers the check, the unlink, and the bind, so two runtimes that start together cannot both bind. The kernel releases the lock on a crash. SIGTERM unlinks the socket.
- **Threads.** An accept thread starts a writer and a reader for each client. Only the control thread writes the `Publisher`, so writers need no lock.

### Pause has one owner, the controller

`Phase::Paused` is the only pause state, and the app renders `paused` from the latest snapshot. Paused, the controller targets `full` and ignores games and pressure. On resume, `settle` recomputes the phase from current inputs, so a running Chess shrinks the runtime again with cause `resumed`. Pause does not persist across restarts. `--paused` sets it at startup.

Pausing during a game grows the runtime back to `full`. That is the stage 3 meaning, and the bench's control run depends on it, so the item reads **Pause resizing (keep full budget)**. Rejected: a pause flag in the socket thread gives pause two owners, and a pause that keeps the current budget needs a fifth phase that no user story asks for.

## 2. UI stack: Swift `MenuBarExtra`

Both stacks were built as throwaway probes in [probes/stage5](probes/stage5/) against one fake server, `server.py`, that speaks this protocol. Each reads the socket, sets its title, and sends pause through the function a click calls.

| | Swift `MenuBarExtra` | Rust `tray-icon` 0.21 + `tao` 0.34 |
|---|---|---|
| Source | 82 lines | 46 lines |
| New crates | 0 | 105 in the probe. The repo has 42 today |
| Cold release build | 1.3 s (`swiftc -O`) | 12.0 s |
| Binary | 139 KB | 1.4 MB |
| Socket line to state applied, steady state (measured) | 0.2 to 1.9 ms | 0.3 to 18.6 ms |
| The same for the first line, during app launch | 316 ms | 62 ms |
| Pause request reached the server | yes | yes |
| UI | SwiftUI views. The `.window` style allows a budget bar later | Plain `NSMenu` text items |

Both apply a line within 20 ms, so latency does not decide. These facts do:

- **Dependency weight.** The tray probe more than triples the crate count for one status item. `tao` is a windowing event loop, and the app uses one menu from it. Swift adds nothing.
- **The boundary is already a wire protocol.** A Rust app could reuse `RuntimeState`, but it would still read ten fields of JSON. A contract test covers drift for less: a Rust test writes a real `RuntimeState` line to `menubar/Tests/fixtures/state.json`, and `swift test` decodes it.
- **Build, sign, and notarize.** Equal. Both need a minimal `.app` bundle with `LSUIElement` to hide the Dock icon. Both run ad-hoc signed where they were built, and a local build has no quarantine attribute, so Gatekeeper skips it. This machine has no signing identity (`security find-identity -v -p codesigning` lists 0), so notarization waits until a build is distributed, at the same cost for both.
- **CI on the arm64 runner.** Swift adds `swift build` and `swift test` steps on `macos-15`, which has Xcode. Rust adds about 12 s of cold build. Whether the runner can show a status item is unknown for both, and PR 1 settles it.
- **Cost of Swift.** A second language and build, in a SwiftPM package under `menubar/` that `cargo` never sees.

Two gaps remain. Screen capture is blocked for this shell (no Screen Recording permission), so the evidence stops where SwiftUI applies the state, about one 16 ms frame before it is drawn. A real click needs Accessibility permission, so each probe sent pause from a timer.

## 3. Verifying the 1 s bound

The bound is the runtime's publish lag plus the app's apply lag. Each gets a check, and one bench checks the sum.

1. **Runtime publish lag.** An in-process test in `runtime/tests.rs` sends `Msg::Pressure(Warn)`, `Msg::Pause(true)`, and `Msg::Pause(false)`, none of which resizes, and asserts a matching state line within 100 ms of each send. It also asserts that state lines are at most 300 ms apart while `warming` is true. Both assertions fail on current `main`, which proves the test can fail.
2. **Socket lag.** `tests/elastic_socket.rs` runs `elastic run --script --socket` and connects as a client. A script step without `at` is stamped when the player sends it, and the test reads those stamps from the `app` lines in `--events`. It asserts that launch, quit, pause, and resume each reach the client, with the right `cause`, within 1 s.
3. **End to end, with the app.** `elastic bench menu --app <path>` runs launch Chess, quit, pause, and resume against a 64 MiB synthetic model, with the app started under `ELASTIC_MENU_TRACE=<file>`. The app appends `seq` and the wall-clock time of each snapshot it applies. Each action has a time on one wall clock. Launch and quit use their stamps from the `app` lines in `--events`. For pause and resume, the bench stamps each request just before it writes the request to its own socket connection. For each action, the bench finds the first `state` line in `--events` that reflects the action, and it matches by content, not by `at`. For launch, `games` contains Chess; the shrink is reported apart, since pressure can make it before the launch (#162). For quit, Chess is gone from `games`; the grow is reported apart, since pressure can hold it (#122). For pause and resume, `paused` flips. The app's first trace entry with a `seq` at or above that line's `seq` is the one that shows the action, because the app can skip lines, and the lag is the trace time minus the action time. This lag includes the publish delay. The bench passes when the maximum lag over 5 runs is at most 1.0 s.

## 4. PR sequence

Riskiest first. Each PR ends in a check.

1. **`ci(menubar): launch a MenuBarExtra on the arm64 runner`.** The SwiftPM package in `menubar/`, `menubar/make-app.sh` for the `LSUIElement` bundle and ad-hoc signature, and a CI job that starts the app against `server.py`. *Check.* On `macos-15`, `ELASTIC_MENU_TRACE` records at least 3 applied lines within 10 s. If the runner cannot host a status item, CI keeps `swift build` and `swift test`, the end-to-end check runs on the M3 only, and this PR records that.
2. **`fix(elastic): publish state after every step and every 250 ms`.** *Check.* The test in section 3, item 1, fails on `main` and passes on this branch.
3. **`feat(elastic): state socket with subscribe and pause`.** `Publisher`, the socket lifecycle, `--socket`, and stamping for script steps without `at`. *Check.* `tests/elastic_socket.rs` passes, including a client with a 1 KiB `SO_RCVBUF` that reads nothing until the server's writer blocks, then drains. It must receive fewer lines than were published, and its last line must carry the latest `seq`. The test also covers two `elastic run` processes started together on one path, where exactly one binds and the other exits with an error.
4. **`feat(menubar): show runtime state and pause from the menu`.** The decoder, the cause table, the pause item, reconnecting every 1 s while the runtime is down, and the contract fixture. *Check.* `swift test` decodes the Rust-generated fixture and fails when a field the app reads is renamed.
5. **`feat(bench): elastic bench menu`.** *Check.* The bench passes on the M3 and writes `docs/bench/menu.md`. Stage 5 is checked off in PLAN only on this result.

## 5. Treat an app as a game

Many Steam titles, Windows ports and the Riot Client declare no `LSApplicationCategoryType`, so they never shrink the runtime. `--game <bundle-id>` fixes the list at startup. The menu gets a **Treat as game** submenu that edits a list the runtime keeps in a file.

### Data shapes

```rust
/// Validated where text enters: 1 to 255 of letters, digits, `.`, `-`, `_`.
pub struct BundleId(String);
pub struct Treat { pub bundle_id: BundleId, pub treat: bool }
pub type Marked = BTreeMap<BundleId, String>; // bundle id -> name to show while not running

pub enum Request { Pause(bool), Game(Treat) }            // socket, one key per line
pub enum Input { /* … */ Treat(Treat) }                   // controller
pub struct Candidate { bundle_id: BundleId, name: String, marked: bool } // state line
```

- **The controller owns the marks.** It keeps every running app (`running`) and the `Marked` set, and derives `games` from them: a running app is a game when its bundle declares it (category or `--game`) or its bundle id is marked. The watcher's `is_game` stays the declared answer. Re-evaluating on `Input::Treat` and on `Input::Apps` is one function, so marking a running app shrinks now with cause `game` naming it, and unmarking goes through the usual grace and grows with `games_quit`. Rejected: marking inside the watcher, which would need a second channel into the watcher thread and could not re-evaluate apps already running.
- **State line.** One new field, `candidates`: the running apps that have a bundle id and declare no game, plus the marked apps that are not running, each `{bundle_id, name, marked}`, once per bundle id, sorted by name. A client that misses lines loses nothing, as with every field. Running games that declare a category are not candidates, because the runtime cannot unmark them. The existing `games` row still names them. Apps with no bundle id cannot be marked.
- **Request.** `{"game":{"bundle_id":"com.apple.TextEdit","treat":true}}`. A line is a `Request` only with exactly one known key and every field of the right type, and a bundle id that parses. Anything else closes the connection, as for pause. Marking twice, or unmarking an unmarked app, changes nothing, and `differs` writes no line.
- **Menu.** The submenu lists `candidates` as toggles, so a marked app shows a checkmark. A marked app that is not running stays listed (by the name saved when it was marked) so the user can unmark it. With no candidates it shows a disabled "No other apps running". A marked app that runs also appears in the "Playing …" row.

### Persistence

The runtime owns the file and its control thread is the only writer, as the controller owns pause. Path: `~/Library/Application Support/elastic/games.json`, because the choice is per user and must survive reboots, which the socket's temp dir does not. `elastic run --games-file <path>` overrides it, for tests and the bench.

```json
{"games":[{"bundle_id":"com.apple.TextEdit","name":"TextEdit"}]}
```

- **Write.** After each `Input::Treat`, before the state line that shows it, the control thread writes a temp file beside the target, syncs it, and renames it over the target, so a client that sees the mark can restart the runtime and find it. A failed write is reported on stderr and in the state line's `games_file_error` until a save works, which the menu shows as a row, and the mark stays in memory. The runtime does not exit over a menu click.
- **Read.** Once at startup. A missing file is an empty set. A file that is not valid (bad JSON, a bad bundle id) is moved to the first free name of `games.json.bad`, `games.json.bad.1` and so on, reported on stderr, and replaced by an empty set, so the next save cannot destroy what the user wrote. A file the runtime can neither read nor move aside stops startup, so no save replaces what it could not preserve. Two runtimes on different `--socket` paths share the default file and the last save wins, which the socket lock rules out for the default path.
- **`--game` flags** stay declared games, merged by the watcher as before. They are not in the file and the menu cannot unmark them.
