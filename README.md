# elastic-runtime

A Rust runtime for local AI models on Apple Silicon that treats memory as elastic. It streams weights and KV cache between RAM and SSD, and shrinks before a game launches instead of after the system starts swapping.

Early work in progress. See [PLAN.md](PLAN.md) for stages and what "done" means for each.

## Develop

Requires macOS on Apple Silicon and the stable Rust toolchain (`rust-toolchain.toml` pins the channel and components).

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo run -- stats              # system memory and this process's footprint as JSON
cargo run -- stats --watch 500  # one JSON line every 500 ms
cargo run -- monitor            # one JSON line per memory-pressure level change, starting with the current level
cargo run -- watch-launches     # one JSON line per app launch, with `is_game`
cargo run --release -- bench release  # how fast memory can be released and refaulted
cargo run --release -- bench synth --out /tmp/model.gguf  # stream a synthetic 6 GiB GGUF to disk
```

The binary is a thin CLI over the `elastic` library. Memory readings live in `src/stats/`, pressure events in `src/pressure/`, the launch watcher in `src/launches/` and the release bench in `src/bench/`. Unsafe FFI is confined to the `sys.rs` in each.

To add a subcommand, create `src/cli/<name>.rs` with a `pub struct Args` (clap) and `pub fn run(Args)`, then add one line to the `subcommands!` list in `src/cli/mod.rs`.

`is_game` comes from the app's `LSApplicationCategoryType` (`public.app-category.games` or any `*-games`). Many Steam and Windows-port games declare none and read `false`; library callers can add their bundle ids to `launches::GameRules::extra` to mark them as games. A Windows program run by Wine (CrossOver, Whisky, Game Porting Toolkit) has no bundle: it is reported by its `.exe` path with `is_game: true`, and Wine's own programs under `C:\windows\` are not reported.

To replace a model file while `elastic load` or `elastic run` has it open, write the new file next to it and `mv` it over the old path. Do not copy over the file in place (`cp new.gguf model.gguf`, an in-place re-download, anything that opens it with `O_TRUNC`). The loader reads the file through a shared mapping, so a truncation kills the process with SIGBUS and a rewrite changes bytes it already handed out.

Two end-to-end tests are gated:

- `tests/pressure_sim.rs` needs root to simulate pressure: `sudo -E env "PATH=$PATH" ELASTIC_PRESSURE_SIM=1 cargo test --test pressure_sim`.
- `tests/launches.rs` launches and quits Chess and needs a GUI session: `cargo test --test launches -- --ignored`.

CI runs fmt, clippy and the tests, then the pressure test under sudo, on an arm64 macOS runner. Its memory differs from the target machine, so the tests check behavior, not absolute numbers.
