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
cargo run -- monitor            # one JSON line per memory-pressure event, starting with the current level
```

The binary is a thin CLI over the `elastic` library. Shared memory readings live in `src/stats/`; pressure events live in `src/pressure/`. Unsafe FFI is confined to `sys.rs` in each.
cargo run -- watch-launches     # one JSON line per app launch, with `is_game`
ELASTIC_E2E_LAUNCHES=1 cargo test --test launches  # launches and quits Chess; needs a GUI session
```

`is_game` comes from the app's `LSApplicationCategoryType` (`public.app-category.games` or any `*-games`). Many Steam and Windows-port games declare none and read `false`; `launches::classify` is where a user list of bundle ids or paths would go.

The binary is a thin CLI over the `elastic` library. Shared memory readings live in `src/stats/` and the launch watcher in `src/launches/`; unsafe FFI is confined to the `sys.rs` in each.

To add a subcommand, create `src/cli/<name>.rs` with a `pub struct Args` (clap) and `pub fn run(Args)`, then add one line to the `subcommands!` list in `src/cli/mod.rs`.

The pressure end-to-end test (`tests/pressure_sim.rs`) needs root to simulate pressure, so it runs only with `ELASTIC_PRESSURE_SIM=1`: `sudo -E env "PATH=$PATH" ELASTIC_PRESSURE_SIM=1 cargo test --test pressure_sim`.

CI runs the three commands above, then that test under sudo, on an arm64 macOS runner. Its memory differs from the target machine, so the tests check behavior, not absolute numbers.
