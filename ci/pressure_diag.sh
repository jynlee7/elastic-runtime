#!/bin/bash
# Diagnostic: what does `memory_pressure -S` do on this runner, and who hears it?
set -u
ts() { python3 -c 'import time; print(int(time.time()*1000))'; }
out=$(mktemp -d)
clang -Wall -O1 ci/pressure_probe.c -o "$out/probe"
cargo build --quiet
for mb in 0 8 16 64 256; do "$out/probe" $mb > "$out/probe$mb.log" 2>&1 & done
target/debug/elastic monitor > "$out/monitor.log" 2>&1 &
sleep 2
trig() {
  echo "$(ts) trigger $1 start"
  sudo sysctl -w kern.memorypressure_manual_trigger=$(($1)) >/dev/null
  echo "$(ts) trigger $1 end"
  sleep "$2"
}
trig 0x20002 3; trig 0x20001 12
trig 0x10002 3; trig 0x10001 12
trig 0x20004 3; trig 0x20001 12
echo "$(ts) memory_pressure -S -l warn start"; sudo memory_pressure -S -l warn >/dev/null; echo "$(ts) end"; sleep 12
for mb in 0 8 16 64 256; do echo "== probe ${mb}MB"; cat "$out/probe$mb.log"; done
echo "== elastic monitor"; cut -c1-60 "$out/monitor.log"
pkill -f "$out/probe"; pkill -f "elastic monitor"
