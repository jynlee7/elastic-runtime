# Stage 5 probes

Throwaway probes behind the stack choice in [the stage 5 design](../../stage5-menubar.md). `server.py` stands in for the runtime's socket: it sends a state line on connect and every 0.5 s, and it applies `{"pause": bool}` from any client. `menubar.swift` is a `MenuBarExtra` client, and `rust/` is a `tray-icon` client. With `AUTOPAUSE=1`, each client sends a pause after 2 s through the function its menu item calls. Each prints the lag from a line's `at` to the moment it applied the line.

```
SOCK=$TMPDIR/elastic-probe-$(id -u).sock
python3 -I server.py "$SOCK" &
xcrun swiftc -parse-as-library -O menubar.swift -o menubar
AUTOPAUSE=1 ./menubar "$SOCK"
(cd rust && cargo build --release && AUTOPAUSE=1 ./target/release/tray-probe "$SOCK")
```

Quit each client from its menu, or stop it with Ctrl-C, then stop the server with `kill %1`.
