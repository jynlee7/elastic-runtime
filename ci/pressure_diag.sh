#!/bin/bash
# Diagnostic: what does `memory_pressure -S` do on this runner, and who hears it?
set -u
ts() { python3 -c 'import time; print(int(time.time()*1000))'; }
out=$(mktemp -d)
clang -Wall -O1 ci/pressure_probe.c -o "$out/probe"
cargo build --quiet
"$out/probe" > "$out/probe.log" 2>&1 &
probe=$!
sudo "$out/probe" > "$out/probe_root.log" 2>&1 &
target/debug/elastic monitor > "$out/monitor.log" 2>&1 &
monitor=$!
sleep 2
sim() {
  echo "$(ts) sim start: memory_pressure $*"
  sudo memory_pressure "$@" 2>&1 | while IFS= read -r l; do echo "$(ts) mp| $l"; done
  echo "$(ts) sim end: rc=${PIPESTATUS[0]}"
  sleep 3
}
sim -S -l normal
sim -S -l warn
sim -S -l critical
sim -S -l warn -s 2
sim -S -l warn -s 15
echo "== probe (runner user)"; cat "$out/probe.log"
echo "== probe (root)"; cat "$out/probe_root.log"
echo "== elastic monitor"; cut -c1-60 "$out/monitor.log"
kill $probe $monitor; sudo pkill -f "$out/probe"
