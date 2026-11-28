#!/bin/bash
#SBATCH --job-name=musicprefs-rm
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
# MusicPrefs reward model: (1) cache CLAP embeddings, (2) prompt-grouped 5-fold CV
# for label x feature-mode variants, (3) save a final head per variant.
set -euo pipefail

B=${DEEPMIR_ROOT:?export DEEPMIR_ROOT=<project root> (see README)}
PY=$B/ACE-Step-1.5/.venv/bin/python
RM=$B/rm
DATA=$B/data/musicprefs
OUT=$B/rm_runs
export HF_HOME=$B/.cache/hf HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$OUT"
echo "host=$(hostname) job=$SLURM_JOB_ID"

EMB=$OUT/emb_clap.npz
if [ ! -f "$EMB" ]; then
  "$PY" "$RM/extract_embeddings.py" --data-dir "$DATA" --out "$EMB"
fi

for label in mean musicality fidelity; do
  for mode in audio_text audio; do
    echo "=== label=$label mode=$mode"
    "$PY" "$RM/train_rm.py" --emb "$EMB" --csv "$DATA/human_preference.csv" \
      --label "$label" --mode "$mode" --out "$OUT/${label}_${mode}" | grep -v '^{"fold"'
  done
done
echo "EXIT ok"
