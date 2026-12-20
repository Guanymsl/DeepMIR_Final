#!/bin/bash
# Stage-0 CPU job wrapper (no GPU is ever requested). Normally submitted by s0driver.py; by hand, e.g.:
#   sbatch -p gpu --nice=100 --nodelist=<GPU_NODE> --cpus-per-task=2 --mem=6G --time=60 \
#          --chdir=<WORK> --output=<WORK>/logs/%x_%j.out -J p3s0_m3 code/run_job.sh chunk m3 --threads 2 --tag main
# <WORK>/env.sh (site-specific, not committed) exports P3S0_SHARED, P3S0_WORK, P3S0_EXPR4, P3S0_M3_REPO,
# P3S0_M3_ADAPTER, P3S0_AB_PYLIB, P3S0_AB_SNAPSHOT, P3S0_NODES, PY_EVAL (eval venv python), PY_M3 (M3 venv python).
set -uo pipefail
source ./env.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
step="$1"; shift
echo "p3s0 step=$step host=$(hostname -s) job=${SLURM_JOB_ID:-none} cpus=${SLURM_CPUS_PER_TASK:-?} start=$(date -u +%FT%TZ)"
rc=0
case "$step" in
  sources)   "$PY_EVAL" code/build_sources.py "$@" || rc=$? ;;
  corrupt)   "$PY_EVAL" code/make_corruptions.py "$@" || rc=$? ;;
  ab)        "$PY_EVAL" code/score_audiobox.py "$@" || rc=$? ;;
  m3)        "$PY_M3" code/score_m3.py "$@" || rc=$? ;;
  chunk)     kind="$1"; shift
             if [ "$kind" = m3 ]; then "$PY_M3" code/score_m3.py "$@" || rc=$?; else "$PY_EVAL" code/score_audiobox.py "$@" || rc=$?; fi
             [ $rc -ne 0 ] && echo "$(date -u +%FT%TZ) job ${SLURM_JOB_ID:-none} $kind rc=$rc" >> logs/chunk_failures
             "$PY_EVAL" code/s0driver.py tick || echo "tick failed" ;;
  tick)      "$PY_EVAL" code/s0driver.py tick || rc=$? ;;
  analyze)   "$PY_EVAL" code/analyze.py "$@" || rc=$? ;;
  aggregate) "$PY_EVAL" code/analyze.py --out "$P3S0_WORK/out/tables" "$@" \
               && "$PY_EVAL" code/plot_results.py --tables "$P3S0_WORK/out/tables" --figures "$P3S0_WORK/out/figures" \
               && date -u +%FT%TZ > "$P3S0_WORK/out/AGGREGATE_DONE" || rc=$? ;;
  interim)   "$PY_EVAL" code/analyze.py --allow-partial --out "$P3S0_WORK/out_interim/tables" "$@" \
               && "$PY_EVAL" code/plot_results.py --tables "$P3S0_WORK/out_interim/tables" --figures "$P3S0_WORK/out_interim/figures" || rc=$? ;;
  *) echo "unknown step $step" >&2; exit 2 ;;
esac
echo "p3s0 step=$step rc=$rc end=$(date -u +%FT%TZ)"
exit $rc
