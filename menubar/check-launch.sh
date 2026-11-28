#!/bin/sh
# Starts the app against the fake runtime socket and requires at least 3 applied state lines
# in ELASTIC_MENU_TRACE within 10 s. Also reports whether the app owns a status-level window.
set -eu
cd "$(dirname "$0")"
work=$(mktemp -d)
sock="$work/s.sock"
trace="$work/trace"
pids=
trap 'kill $pids 2>/dev/null || true; rm -rf "$work"' EXIT

./make-app.sh >/dev/null
python3 -I ../docs/design/probes/stage5/server.py "$sock" >"$work/server.log" 2>&1 &
pids=$!
for _ in $(seq 50); do [ -S "$sock" ] && break; sleep 0.1; done
ELASTIC_MENU_TRACE="$trace" build/ElasticMenu.app/Contents/MacOS/ElasticMenu "$sock" >"$work/app.log" 2>&1 &
app=$!
pids="$pids $app"

lines=0
for _ in $(seq 100); do
	lines=0
	[ -f "$trace" ] && lines=$(wc -l <"$trace" | tr -d " ")
	[ "$lines" -ge 3 ] && break
	sleep 0.1
done
echo "applied lines: $lines"
[ ! -f "$trace" ] || cat "$trace"
swiftc -O status-windows.swift -o "$work/status-windows" 2>&1 || true
"$work/status-windows" "$app" || true
if [ "$lines" -lt 3 ]; then
	echo "app log:"; cat "$work/app.log"
	exit 1
fi
