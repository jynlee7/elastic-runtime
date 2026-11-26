#!/bin/zsh
# Usage: swap_trials.sh <file> <alloc MiB> <modes...>. One trial per mode, in order.
# Writes trial-<n>-<mode>.{samples,marks,holder,alloc} into ./out. A trial whose holder dies or
# misses a deadline, whose sampler dies, or whose allocator fails gets trial-<n>-<mode>.rejected
# with the reason, and analyze.py skips it. The holder and sampler are killed on every exit path.
P=${0:a:h}
F=$1; A=$2; shift 2
mkdir -p $P/out
n=0
hp=""; sp=""
ms() { echo $(( $($P/now) / 1000000 )) }
alive() { [[ -n $1 ]] && kill -0 $1 2>/dev/null }
# ready <word> <s>: wait for a holder line starting with word. Fails if the holder dies or s seconds pass.
ready() {
  local k
  for (( k = 0; k < $2 * 100; k++ )); do
    grep -q "^$1" $T.holder 2>/dev/null && return 0
    alive $hp || return 1
    sleep 0.01
  done
  return 1
}
stop() {
  [[ -n $sp ]] && kill $sp 2>/dev/null
  [[ -n $hp ]] && kill $hp 2>/dev/null
  wait 2>/dev/null
  sp=""; hp=""
}
reject() {
  echo "$*" > $T.rejected
  echo "trial $n $mode: rejected: $*"
  stop
}
trap stop EXIT
trap 'exit 130' INT TERM
for mode in "$@"; do
  n=$((n+1)); T=$P/out/trial-$n-$mode
  rm -f $T.rejected
  : > $T.marks
  if [[ $mode != none ]]; then
    $P/holder $F > $T.holder &
    hp=$!
    ready warm 300 || { reject "holder died or did not warm within 300 s"; continue; }
  fi
  sleep 10
  $P/sample 100 > $T.samples &
  sp=$!
  echo "idle_start $(ms)" >> $T.marks
  sleep 5
  alive $sp || { reject "sampler died"; continue; }
  if [[ $mode != none ]] && ! alive $hp; then reject "holder died before the allocation"; continue; fi
  if [[ $mode == shrink ]]; then
    echo "shrink_start $(ms)" >> $T.marks
    kill -USR1 $hp
    ready shrunk 30 || { reject "holder died or did not shrink within 30 s"; continue; }
    echo "shrink_end $(ms)" >> $T.marks
  fi
  echo "alloc_start $(ms)" >> $T.marks
  $P/alloc $A 4 > $T.alloc || { reject "allocator exited with status $?"; continue; }
  echo "alloc_end $(ms)" >> $T.marks
  grep -q '^alloc ' $T.alloc || { reject "allocator printed no fill time"; continue; }
  sleep 2
  alive $sp || { reject "sampler died"; continue; }
  if [[ $mode != none ]] && ! alive $hp; then reject "holder died during the allocation"; continue; fi
  stop
  echo "trial $n $mode: $(grep -v '^t ' $T.holder 2>/dev/null | tr '\n' ' ') $(cat $T.alloc)"
  sleep 5
done
