#!/bin/bash
#SBATCH --job-name=musicprefs-rm-dragon
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
# RM following DRAGON's aesthetics model (TMLR 2025): music LAION-CLAP, 4 train / 8+1 infer
# peak-normalised 10 s chunks, kernel-regression head, rate-then-average.
#   loss krr = paper's regression (pair outcome as rating), loss bt = same kernel model, BT loss
#   same gate as before: rm vs rm+sys vs system_bt on identical prompt folds, 3 seeds
set -euo pipefail
B=${DEEPMIR_ROOT:?export DEEPMIR_ROOT=<project root> (see README)}
PY=$B/ACE-Step-1.5/.venv/bin/python
RM=$B/rm
DATA=$B/data/musicprefs
OUT=$B/rm_runs
export HF_HOME=$B/.cache/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
echo "host=$(hostname) job=$SLURM_JOB_ID"

"$PY" "$RM/train_rm_dragon.py" --selftest
[ -f "$OUT/emb_dragon.npz" ] || "$PY" "$RM/extract_dragon.py" --data-dir "$DATA" --out "$OUT/emb_dragon.npz"

for loss in krr bt; do
  for so in off on; do
    flag=""; [ "$so" = on ] && flag="--sys-offset"
    for seed in 0 1 2; do
      echo "=== dragon loss=$loss sys_offset=$so seed=$seed"
      "$PY" "$RM/train_rm_dragon.py" --emb "$OUT/emb_dragon.npz" --csv "$DATA/human_preference.csv" \
        --loss $loss --label mean $flag --seed $seed \
        --out "$OUT/diag_dragon/${loss}_so${so}_s$seed" | grep -v '^{"fold"'
    done
  done
done
echo "EXIT ok"
