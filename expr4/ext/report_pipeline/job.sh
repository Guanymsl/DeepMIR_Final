#!/bin/bash
#SBATCH -J e4report
#SBATCH -p gpu
#SBATCH --nodelist=<GPU_NODE>
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --nice=100
#SBATCH -o <SHARED>/expr4_report_auto/logs/e4report-%j.out
# CPU-only report build (no --gres). Args: <mode normal|freeze|manual> <fingerprint at submission>
set -u
ROOT=${E4R_ROOT:-<SHARED>/expr4_report_auto}   # E4R_ROOT is set only by the isolated test
export E4R_ROOT=$ROOT OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export MPLBACKEND=Agg MPLCONFIGDIR=$ROOT/state/mplconfig PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$MPLCONFIGDIR"
PY=/usr/bin/python3   # fallback: stdlib only -> the runner records a failure RECEIPT
for c in <SHARED>/gcca/.venv/bin/python <HOME>/miniforge3/envs/fw_csi/bin/python; do
  if [ -x "$c" ] && "$c" -c "import numpy, matplotlib" >/dev/null 2>&1; then PY=$c; break; fi
done
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] e4report job ${SLURM_JOB_ID:-?} user ${SLURM_JOB_USER:-?} node $(hostname -s) python $PY mode ${1:-normal}"
"$PY" -B "$ROOT/code/run_build.py" --mode "${1:-normal}" --fp-submit "${2:-}"
rc=$?
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] runner exit $rc"
exit $rc
