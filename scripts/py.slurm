#!/bin/bash
#SBATCH --job-name=deepmir
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
# Generic job: sbatch -J <name> [-t hh:mm:ss] [--dependency=afterany:<id>] py.slurm '<command>'
# The command may use $PY (ACE-Step venv python), $S (scripts dir) and $B (project root).
set -uo pipefail
B=${DEEPMIR_ROOT:?export DEEPMIR_ROOT=<project root> (see README)}
export ACESTEP_CHECKPOINTS_DIR=$B/checkpoints HF_HOME=$B/.cache/hf HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export PY=$B/ACE-Step-1.5/.venv/bin/python S=$B/scripts B
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date '+%F %T')"
echo "cmd: $1"
bash -c "$1"; rc=$?
echo "EXIT rc=$rc end=$(date '+%F %T')"
exit $rc
