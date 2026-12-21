#!/bin/bash
#SBATCH --job-name=ace15-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
# ACE-Step 1.5 DiT-only smoke test (measured on an RTX 5070 Ti 16GB).
# Runs the uv venv directly (torch 2.10+cu128 ships its own CUDA libs).
set -euo pipefail

B=${DEEPMIR_ROOT:?export DEEPMIR_ROOT=<project root> (see README)}
REPO=$B/ACE-Step-1.5
PY=$REPO/.venv/bin/python
export ACESTEP_CHECKPOINTS_DIR=$B/checkpoints
export HF_HOME=$B/.cache/hf
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
OUT=$B/runs/smoke_${SLURM_JOB_ID}
mkdir -p "$OUT"

echo "host=$(hostname) job=$SLURM_JOB_ID cuda_visible=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

rc=0
# DDPO policy candidate: SFT (CFG, 50 steps nominal) — also try 20 steps.
"$PY" "$B/scripts/smoke_test.py" --repo "$REPO" --config acestep-v15-sft \
  --steps 50 20 --duration 10 30 --batch 1 2 --guidance 7.0 --shift 1.0 \
  --out "$OUT/sft" || rc=1
# Reference: turbo (8 steps, no CFG, shift 3).
"$PY" "$B/scripts/smoke_test.py" --repo "$REPO" --config acestep-v15-turbo \
  --steps 8 --duration 10 30 --batch 1 2 --shift 3.0 \
  --out "$OUT/turbo" || rc=1

echo "EXIT rc=$rc out=$OUT"
exit $rc
