#!/bin/bash
# Wait (sleep loop, one squeue call per 5 min, nice 19) until job $1 has left the queue, then submit ONE follow-up
# CPU job through submit_ws3.sh (which itself checks node state / free CPUs / no own pending job).  Never submits
# while any e4cpu job exists, so it cannot double-submit; never holds a PENDING job (no --dependency), so it cannot
# make the controller's courtesy check yield.
#   chain_after.sh JOBID NAME HOURS "STAGES_TO_REDO" STAGE [STAGE ...]
# Environment: E4CPU_SHARED, E4CPU_NODE (as for submit_ws3.sh).
set -u
JOB=$1 NAME=$2 HOURS=$3 REDO=$4; shift 4
O="$E4CPU_SHARED/expr4_cpu/out"; LOG="$O/logs/chain_$NAME.log"
HERE="$(cd "$(dirname "$0")" && pwd)"
echo "$(date -u +%FT%TZ) waiting for job $JOB, then $NAME: $*" >> "$LOG"
while squeue -h -j "$JOB" 2>/dev/null | grep -q .; do sleep 300; done
for try in $(seq 1 36); do
  if squeue -h -o "%j" | grep -q '^e4cpu'; then
    echo "$(date -u +%FT%TZ) an e4cpu job exists; not submitting (try $try)" >> "$LOG"; sleep 600; continue
  fi
  for st in $REDO; do rm -f "$O/.done/$st"; done
  if bash "$HERE/submit_ws3.sh" "$NAME" "$HOURS" "$@" >> "$LOG" 2>&1; then     # rc 0 = running (or already done)
    echo "$(date -u +%FT%TZ) submitted $NAME" >> "$LOG"; exit 0
  fi
  echo "$(date -u +%FT%TZ) submit not possible now (try $try); retry in 10 min" >> "$LOG"; sleep 600
done
echo "$(date -u +%FT%TZ) gave up after 36 tries" >> "$LOG"; exit 1
