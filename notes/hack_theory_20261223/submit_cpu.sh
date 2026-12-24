#!/bin/bash
# One CPU-only Slurm job (no --gres) for the hack-theory analyses; run on the login node.
#   [HT_CPUS=2] submit_cpu.sh NAME MINUTES MEM_GB CMD [ARG ...]
# Same rules as expr4/cpu_analysis/submit_ws3.sh (the research track's CPU convention):
#   * HT_CPUS CPUs (default 2; the node has 16 schedulable CPUs, a GPU job takes 6-8 and the research track's CPU
#     jobs up to 6), declared memory, the large-RAM node only; never a GPU (CUDA_VISIBLE_DEVICES is empty);
#   * refuses when another user is waiting, when one of my hack-theory jobs is already in the queue (one at a time, so
#     that the research track's own CPU jobs always find free CPUs), or when the node would be left with fewer than
#     6 unallocated CPUs / 14 GB;
#   * a job still PENDING 75 s after submission is cancelled (my own job only): a pending job of ours would make the
#     GPU controller's courtesy check yield.  75 s = two backfill cycles: a new job has a lower priority than the
#     queued GPU jobs, so it is started by the backfill scheduler (every 30 s), not at submission.  Submit just after
#     a controller tick (minutes 7, 17, ..., 57) and keep the time limit short of the next queued job's start;
#   * the command runs under the research track's guard.py (tree RSS <= the request; stops when node MemAvailable falls
#     below 25 % of MemTotal), nice 19, ionice idle, HT_CPUS threads.
# Reads experiment folders only; writes only under <SHARED>/hack_theory_20261223/.
set -eu
NAME=$1; MINUTES=$2; MEM=$3; shift 3
CPUS="${HT_CPUS:-2}"
S=<SHARED>
H=$S/hack_theory_20261223
NODE=<NODE>
GUARD=$S/expr4_cpu/code/expr4/cpu_analysis/guard.py
mkdir -p "$H/logs" "$H/jobs" "$H/out"
# a failing squeue must never read as "nobody is waiting" (review R2, m6)
pd=$(squeue -h -t PD -o %u) || { echo "squeue failed: not submitting"; exit 3; }
if printf '%s\n' "$pd" | grep -v "^$USER\$" | grep -q .; then echo "another user is waiting: not submitting"; exit 3; fi
mine=$(squeue -h -u "$USER" -o %j) || { echo "squeue failed: not submitting"; exit 3; }
if printf '%s\n' "$mine" | grep -q '^hackth-'; then echo "a hack-theory job is already queued or running: not submitting"; exit 3; fi
read -r alloc tot amem rmem state <<<"$(scontrol show node "$NODE" | tr ' ' '\n' | awk -F= '
  $1=="CPUAlloc"{a=$2} $1=="CPUEfctv"{t=$2} $1=="AllocMem"{am=$2} $1=="RealMemory"{rm=$2} $1=="State"{s=$2}
  END{print a, t, am, rm, s}')"
case "$state" in IDLE*|MIXED*) ;; *) echo "node state $state: not submitting"; exit 3;; esac
if [ $((alloc + CPUS + 6)) -gt "$tot" ] || [ $((amem + (MEM + 14) * 1024)) -gt "$rmem" ]; then
  echo "node would be left too full ($alloc/$tot CPUs, $amem/$rmem MB allocated): not submitting"; exit 3
fi
JOB="$H/jobs/$NAME.sbatch"
{
  echo '#!/bin/bash'
  echo 'set -u'
  echo "export OMP_NUM_THREADS=$CPUS MKL_NUM_THREADS=$CPUS OPENBLAS_NUM_THREADS=$CPUS NUMEXPR_NUM_THREADS=$CPUS TORCH_NUM_THREADS=$CPUS"
  echo 'export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1'
  echo "MINAV=\$(awk '/MemTotal/ {m = int(\$2 / 1048576 / 4 + 0.999); if (m < 10) m = 10; print m}' /proc/meminfo)"
  echo "echo \"[job] start \$(date -u +%FT%TZ) node \$(hostname) MemAvailable-floor \$MINAV GiB\""
  printf '/usr/bin/python3 %q --rss-gib %q --rss-gib-gpu %q --min-avail-gib "$MINAV" --node %q --log %q -- nice -n 19 ionice -c3' \
    "$GUARD" "$MEM" "$MEM" "$NODE" "$H/logs/guard.jsonl"
  printf ' %q' "$@"
  echo
  echo 'rc=$?'
  echo "echo \"[job] end \$(date -u +%FT%TZ) rc=\$rc\""
  echo "echo \$rc > $(printf %q "$H/out/.rc_$NAME")"
  echo 'exit $rc'
} > "$JOB"
jid=$(sbatch --parsable -w "$NODE" --cpus-per-task="$CPUS" --mem="${MEM}G" --time="$MINUTES" -J "hackth-$NAME" \
      -o "$H/logs/slurm-%x-%j.out" "$JOB")
echo "submitted $jid ($NAME)"
# Until the job is seen RUNNING (or gone after a successful query), any exit of this script cancels it: a dropped ssh
# session or a killed shell must not leave a PENDING job behind (review R2, M5).  Only my own job id is ever cancelled.
cancel_mine() {
  scancel "$jid" 2>/dev/null || { sleep 2; scancel "$jid" 2>/dev/null || true; }
  left=$(squeue -h -j "$jid" -o %T 2>/dev/null || echo UNKNOWN)
  if [ -n "$left" ] && [ "$left" != "CANCELLED" ] && [ "$left" != "COMPLETING" ]; then
    echo "WARNING: job $jid may still be queued (state: $left); check squeue and cancel it by hand"; return 1
  fi
}
trap 'cancel_mine || true' EXIT
trap 'exit 130' INT TERM HUP
st=UNKNOWN
for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
  sleep 5
  # a failing squeue is UNKNOWN, not "finished" (review R2, M4)
  if st=$(squeue -h -j "$jid" -o %T 2>/dev/null); then
    if [ "$st" = "RUNNING" ] || [ -z "$st" ]; then trap - EXIT INT TERM HUP; echo "job $jid state ${st:-FINISHED}"; exit 0; fi
  else
    st=UNKNOWN
  fi
done
echo "job $jid is $st after 75 s: cancelling my own job so that no pending job sits on the node"
trap - EXIT INT TERM HUP
cancel_mine || exit 5
exit 4
