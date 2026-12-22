#!/bin/bash
# expr4_auto control script (login node). Usage:
#   expr4_auto.sh start     start the polling loop detached (setsid + nohup, nice 19) unless one already runs
#   expr4_auto.sh ensure    same as start, quiet; for the optional cron lines (install_cron.sh)
#   expr4_auto.sh stop      SIGTERM the loop started on this host (it finishes the current step first and cancels its
#                           own XM job, if one is queued)
#   expr4_auto.sh restart   stop, wait for the lock, start (after a code redeploy)
#   expr4_auto.sh tick      one pass in the foreground (takes the same lock)
#   expr4_auto.sh status    heartbeat age + task states (no lock)
# Layout: <BASE> = <SHARED>/expr4_auto with code/ (this file is code/expr4/auto/expr4_auto.sh), out/, state/, logs/,
# run/; optional <BASE>/config.env (E4AUTO_NODE, EXPR4_ROOT, E4AUTO_JOB_PY, ...). Everything is written under <BASE>.
# Permanent stop: touch <BASE>/DONE.  Pause tasks (loop keeps its heartbeat): touch <BASE>/HOLD.
# With the optional cron lines installed, `stop` is undone within 30 min by `ensure`: use HOLD or DONE instead.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${E4AUTO_BASE:-$(cd "$HERE/../../.." && pwd)}"
if [ -f "$BASE/config.env" ]; then
  set -a; . "$BASE/config.env"; set +a
fi
export E4AUTO_BASE="$BASE"
export USER="${USER:-$(id -un)}"                       # cron sets no USER
export PATH="/usr/local/bin:/usr/bin:/bin${PATH:+:$PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export TMPDIR="$BASE/run/tmp"                          # nothing on the login node's own disk
PY=/usr/bin/python3
mkdir -p "$BASE/logs" "$BASE/run/tmp" "$BASE/state" "$BASE/out"
ts() { date -u +%FT%TZ; }

start() {
  "$PY" -B "$HERE/runner.py" probe-lock
  case $? in
    0) ;;
    1) [ "${1:-}" = quiet ] || echo "expr4_auto already running (lock held)"; return 0 ;;
    3) [ "${1:-}" = quiet ] || echo "DONE file present: not starting"; return 0 ;;
    4) echo "$(ts) configuration error (message above): not starting" | tee -a "$BASE/logs/control.log"; return 4 ;;
    *) echo "probe-lock failed"; return 1 ;;
  esac
  setsid nohup nice -n 19 "$PY" -B "$HERE/runner.py" loop >> "$BASE/logs/loop.out" 2>&1 < /dev/null &
  echo "$(ts) started expr4_auto loop pid $! on $(hostname -s)" | tee -a "$BASE/logs/control.log"
}

stop() {
  local inst pid host
  inst="$BASE/run/instance.json"
  if [ ! -f "$inst" ]; then echo "no instance file"; return 0; fi
  pid=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['pid'])" "$inst" 2>/dev/null)
  host=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['host'])" "$inst" 2>/dev/null)
  if [ "$host" != "$(hostname)" ]; then echo "the loop runs on another host ($host); stop it there"; return 1; fi
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q "runner.py loop"; then
    kill -TERM "$pid" && echo "$(ts) sent SIGTERM to $pid (it exits after its current step)" | tee -a "$BASE/logs/control.log"
  else
    echo "no running loop (pid $pid)"
  fi
}

case "${1:-status}" in
  start)   start; exit $? ;;
  ensure)  start quiet; exit $? ;;
  stop)    stop ;;
  restart) stop                                     # the loop exits after its current step (at most a few minutes)
           for _ in $(seq 1 150); do "$PY" -B "$HERE/runner.py" probe-lock; [ $? -ne 1 ] && break; sleep 2; done
           "$PY" -B "$HERE/runner.py" probe-lock
           if [ $? -eq 1 ]; then echo "old loop still holds the lock after 300 s: not restarted"; exit 1; fi
           start; exit $? ;;
  tick)    "$PY" -B "$HERE/runner.py" tick ;;
  status)  "$PY" -B "$HERE/runner.py" status ;;
  *) sed -n '2,15p' "$0"; exit 2 ;;
esac
