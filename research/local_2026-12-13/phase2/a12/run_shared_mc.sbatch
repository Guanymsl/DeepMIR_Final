#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=500M
#SBATCH --time=00:20:00
#SBATCH --job-name=tnft-math-l2s
#SBATCH --output=logs/l2s-%A_%a.out
# SYNTHETIC Monte Carlo for Proposition L2' (shared parameters; stdlib Python only).
# Submit from this directory: sbatch --array=0-131%16 run_shared_mc.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p out_shared
python3 mc_shared_basis.py "$SLURM_ARRAY_TASK_ID" out_shared "${REPS:-200}"
