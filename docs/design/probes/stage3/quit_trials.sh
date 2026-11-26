#!/bin/zsh
# Launch Chess, arm the quit probe on its pid, quit it via Apple Event, print latencies in ms.
# Every wait has a deadline. A trial that misses one, or whose quit fails, is rejected, and Chess
# and the probe are killed before the next trial. Chess is also killed when the script exits.
P=${0:a:h}
probe=""
cleanup() {
  if [[ -n $probe ]]; then kill $probe 2>/dev/null; wait $probe 2>/dev/null; probe=""; fi
  pkill -x Chess
}
trap cleanup EXIT
trap 'exit 130' INT TERM
# gone <pid> <s>: succeed once pid has exited, fail if it still runs after s seconds.
gone() {
  local k
  for (( k = 0; k < $2 * 100; k++ )); do kill -0 $1 2>/dev/null || return 0; sleep 0.01; done
  return 1
}
reject() { echo "trial $i rejected: $*"; cleanup; }
for i in 1 2 3 4 5; do
  cleanup; sleep 1
  t0=$($P/now)
  open -a Chess || { reject "open failed"; continue; }
  pid=""
  SECONDS=0
  while [[ -z $pid ]] && (( SECONDS < 10 )); do pid=$(pgrep -x Chess); done
  [[ -n $pid ]] || { reject "no Chess pid within 10 s"; continue; }
  tpid=$($P/now)
  $P/quit $pid > $P/q.out &
  probe=$!
  # wait for the first window owned by the pid (CGWindowList, no permission needed, gives up after 20 s)
  $P/firstwin $pid > $P/w.out || { reject "no window within 20 s"; continue; }
  sleep 2
  tq=$($P/now)
  err=$(osascript -e 'tell application "Chess" to quit' 2>&1) || { reject "quit Apple Event failed: $err"; continue; }
  gone $pid 10 || { reject "Chess still running 10 s after the quit"; continue; }
  gone $probe 2 || { reject "probe still running 2 s after Chess exited"; continue; }
  wait $probe 2>/dev/null; probe=""
  kq=$(awk '/kqueue_exit/{print $2}' $P/q.out)
  lp=$(awk '/listpids_gone/{print $2}' $P/q.out)
  [[ -n $kq && -n $lp ]] || { reject "probe output incomplete: $(tr '\n' ' ' < $P/q.out)"; continue; }
  win=$(cat $P/w.out)
  echo "trial $i pid_seen=$(( (tpid-t0)/1000000 ))ms window=$(( (win-t0)/1000000 ))ms quit_cmd->kqueue=$(( (kq-tq)/1000000 ))ms kqueue->listpids_gone=$(( (lp-kq)/1000 ))us"
done
echo done
