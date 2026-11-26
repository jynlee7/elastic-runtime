#!/bin/zsh
# Launch Chess, arm the quit probe on its pid, quit it via Apple Event, print latencies in ms.
P=${0:a:h}
for i in 1 2 3 4 5; do
  pkill -x Chess; sleep 1
  t0=$($P/now)
  open -a Chess
  pid=""
  while [[ -z $pid ]]; do pid=$(pgrep -x Chess); done
  tpid=$($P/now)
  $P/quit $pid > $P/q.out &
  probe=$!
  # wait for the first window owned by the pid (CGWindowList, no permission needed)
  $P/firstwin $pid > $P/w.out
  sleep 2
  tq=$($P/now)
  osascript -e 'tell application "Chess" to quit' >/dev/null 2>&1
  wait $probe
  kq=$(awk '/kqueue_exit/{print $2}' $P/q.out)
  lp=$(awk '/listpids_gone/{print $2}' $P/q.out)
  win=$(cat $P/w.out)
  echo "trial $i pid_seen=$(( (tpid-t0)/1000000 ))ms window=$(( (win-t0)/1000000 ))ms quit_cmd->kqueue=$(( (kq-tq)/1000000 ))ms kqueue->listpids_gone=$(( (lp-kq)/1000 ))us"
done
pgrep -x Chess && pkill -x Chess
echo done
