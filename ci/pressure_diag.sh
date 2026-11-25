#!/bin/bash
# Diagnostic: what does `memory_pressure -S` do on this runner, and who hears it?
set -u
ts() { python3 -c 'import time; print(int(time.time()*1000))'; }
out=$(mktemp -d)
clang -Wall -O1 ci/pressure_probe.c -o "$out/probe"
cargo build --quiet
echo "== sysctls"; sysctl -a 2>/dev/null | grep -iE 'pressure|memorystatus' | cut -c1-120 | head -60
"$out/probe" > "$out/probe.log" 2>&1 &
target/debug/elastic monitor > "$out/monitor.log" 2>&1 &
sleep 2
trig() {
  echo "$(ts) trigger $1 start"
  sudo sysctl -w kern.memorypressure_manual_trigger=$(($1)) 2>&1 | sed "s/^/$(ts) sysctl| /"
  echo "$(ts) trigger $1 end"
  sleep "${2:-3}"
}
for v in 2 0x10002 0x20002 0x20004; do
  trig $v 2
  trig 1 1
  trig $(( (v & 0xffff0000) | 1 )) 7
done
echo "$(ts) real start: memory_pressure -l warn"
( timeout 150 memory_pressure -l warn > "$out/real.log" 2>&1; echo "$(ts) real end rc=$?" ) 
sleep 10
echo "$(ts) real after"
tail -5 "$out/real.log"
echo "== probe"; cat "$out/probe.log"
echo "== elastic monitor"; cut -c1-60 "$out/monitor.log"
pkill -f "$out/probe"; pkill -f "elastic monitor"
