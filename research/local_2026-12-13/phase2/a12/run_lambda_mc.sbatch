#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=500M
#SBATCH --time=00:20:00
#SBATCH --job-name=tnft-math-l2
#SBATCH --output=logs/l2-%A_%a.out
# SYNTHETIC Monte Carlo for Proposition L2 (stdlib Python only).
# Submit from this directory: sbatch --array=0-131%16 run_lambda_mc.sbatch   (REPS env overrides 300)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p out
python3 mc_lambda_equilibrium.py "$SLURM_ARRAY_TASK_ID" out "${REPS:-300}"
