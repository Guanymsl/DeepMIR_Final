#!/bin/bash
# Submit one CPU-only Slurm job (no --gres) for the CPU analysis track; run on the login node.
#   E4CPU_SHARED=<SHARED> E4CPU_NODE=<node> [E4CPU_MEM_GB=6] submit_ws3.sh NAME HOURS STAGE [STAGE ...]
# Requests 4 CPUs and E4CPU_MEM_GB GB (an honest upper bound of the stages; the driver's guard stops the job above it).
# Node: since 2026-12-22 15:30Z the large-RAM 5090 node (the 27 GB nodes carry GPU work); before that the third node.  Refuses unless the job can start at once (an own job pending on the node would make
# the controller's courtesy check yield); a job still PENDING 30 s after submission is cancelled (our own job only).
# Survives laptop shutdown: Slurm runs it; nothing depends on the SSH session.
set -eu
NAME=$1; HOURS=$2; shift 2
MEM="${E4CPU_MEM_GB:-6}"
: "${E4CPU_NODE:?set E4CPU_NODE to the third node}"
S="${E4CPU_SHARED:?set E4CPU_SHARED to the shared research folder}"
export E4CPU_CODE="$S/expr4_cpu/code" E4CPU_OUT="$S/expr4_cpu/out" EXPR4_ROOT="$S/expr4"
export E4CPU_PY="$S/gcca/.venv/bin/python" E4CPU_M3PY="$S/robust_rm_m3/venv/bin/python"
export ROBUST_RM_REPO="$S/robust_rm_m3/repo" E4CPU_PATH_PREFIX="$S/m3_cluster_20261216/bin"
export E4CPU_VAE_DIR="$S/gcca/checkpoints/vae"
mkdir -p "$E4CPU_OUT/logs" "$E4CPU_OUT/jobs"
read -r alloc tot amem rmem state <<<"$(scontrol show node "$E4CPU_NODE" | tr ' ' '\n' | awk -F= '
  $1=="CPUAlloc"{a=$2} $1=="CPUEfctv"{t=$2} $1=="AllocMem"{am=$2} $1=="RealMemory"{rm=$2} $1=="State"{s=$2}
  END{print a, t, am, rm, s}')"
case "$state" in IDLE*|MIXED*) ;; *) echo "node state $state: not submitting"; exit 3;; esac
if [ $((alloc + 4)) -gt "$tot" ] || [ $((amem + MEM * 1024)) -gt "$rmem" ]; then
  echo "node lacks 4 CPUs / $MEM GB unallocated now ($alloc/$tot CPUs, $amem/$rmem MB): not submitting"; exit 3
fi
if squeue -h -u "$USER" -t PD -w "$E4CPU_NODE" -o %i 2>/dev/null | grep -q .; then
  echo "an own job is already pending on the node: not submitting"; exit 3
fi
JOB="$E4CPU_OUT/jobs/$NAME.sbatch"
cat > "$JOB" <<EOF
#!/bin/bash
export E4CPU_CODE="$E4CPU_CODE" E4CPU_OUT="$E4CPU_OUT" EXPR4_ROOT="$EXPR4_ROOT" E4CPU_PY="$E4CPU_PY"
export E4CPU_M3PY="$E4CPU_M3PY" ROBUST_RM_REPO="$ROBUST_RM_REPO" E4CPU_PATH_PREFIX="$E4CPU_PATH_PREFIX"
export E4CPU_NODE="$E4CPU_NODE" E4CPU_VAE_DIR="$E4CPU_VAE_DIR" E4CPU_MEM_GB="$MEM"
exec bash "$E4CPU_CODE/expr4/cpu_analysis/driver.sh" $*
EOF
jid=$(sbatch --parsable -w "$E4CPU_NODE" --cpus-per-task=4 --mem="${MEM}G" --time="$((HOURS * 60))" -J "e4cpu-$NAME" \
      -o "$E4CPU_OUT/logs/slurm-%x-%j.out" "$JOB")
echo "submitted $jid ($NAME: $*)"
for _ in 1 2 3 4 5 6; do
  sleep 5
  st=$(squeue -h -j "$jid" -o %T 2>/dev/null || true)
  if [ "$st" = "RUNNING" ] || [ -z "$st" ]; then echo "job $jid state ${st:-FINISHED}"; exit 0; fi
done
echo "job $jid still $st after 30 s: cancelling our own job so that no pending job sits on the node"
scancel "$jid"
exit 4
