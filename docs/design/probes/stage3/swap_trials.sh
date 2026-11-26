#!/bin/zsh
# Usage: swap_trials.sh <file> <alloc MiB> <modes...>. One trial per mode, in order.
# Writes trial-<n>-<mode>.{samples,marks,holder,alloc} into ./out.
P=${0:a:h}
F=$1; A=$2; shift 2
mkdir -p $P/out
n=0
ms() { echo $(( $($P/now) / 1000000 )) }
for mode in "$@"; do
  n=$((n+1)); T=$P/out/trial-$n-$mode
  : > $T.marks
  if [[ $mode != none ]]; then
    $P/holder $F > $T.holder &
    hp=$!
    until grep -q warm $T.holder 2>/dev/null; do sleep 0.2; done
  fi
  sleep 10
  $P/sample 100 > $T.samples &
  sp=$!
  echo "idle_start $(ms)" >> $T.marks
  sleep 5
  if [[ $mode == shrink ]]; then
    echo "shrink_start $(ms)" >> $T.marks
    kill -USR1 $hp
    until grep -q shrunk $T.holder; do sleep 0.01; done
    echo "shrink_end $(ms)" >> $T.marks
  fi
  echo "alloc_start $(ms)" >> $T.marks
  $P/alloc $A 4 > $T.alloc
  echo "alloc_end $(ms)" >> $T.marks
  sleep 2
  kill $sp
  [[ -n $hp ]] && kill $hp
  hp=""
  wait 2>/dev/null
  echo "trial $n $mode: $(grep -v '^t ' $T.holder 2>/dev/null | tr '\n' ' ') $(cat $T.alloc)"
  sleep 5
done
