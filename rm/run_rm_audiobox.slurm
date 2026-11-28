#!/bin/bash
#SBATCH --job-name=musicprefs-rm-ab
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
# Audiobox Aesthetics as the RM encoder.
#   1) zero-shot: does each Audiobox axis (CE/CU/PC/PQ) agree with the human pair labels?
#   2) same CV diagnostic as the CLAP run: rm vs rm+sys vs system_bt (3 seeds = 3 fold splits)
#      features: scores (4-d, linear head), emb (4x768 MLP input), pen (4x768 penultimate)
set -euo pipefail
B=${DEEPMIR_ROOT:?export DEEPMIR_ROOT=<project root> (see README)}
PY=$B/ACE-Step-1.5/.venv/bin/python
RM=$B/rm
DATA=$B/data/musicprefs
OUT=$B/rm_runs
export HF_HOME=$B/.cache/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
echo "host=$(hostname) job=$SLURM_JOB_ID"

[ -f "$OUT/emb_ab_pen.npz" ] || "$PY" "$RM/extract_audiobox.py" --data-dir "$DATA" --out-dir "$OUT"

for feat in scores emb pen; do
  hid=256; [ "$feat" = scores ] && hid=0
  for so in off on; do
    flag=""; [ "$so" = on ] && flag="--sys-offset"
    for seed in 0 1 2; do
      echo "=== emb=ab_$feat hidden=$hid sys_offset=$so seed=$seed"
      "$PY" "$RM/train_rm.py" --emb "$OUT/emb_ab_$feat.npz" --csv "$DATA/human_preference.csv" \
        --label mean --mode audio --hidden $hid $flag --seed $seed \
        --out "$OUT/diag_ab/${feat}_so${so}_s$seed" | grep -v '^{"fold"'
    done
  done
done
echo "EXIT ok"
