#!/bin/bash
#SBATCH --job-name=musicprefs-rm-diag
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
# Does the CLAP reward carry preference information beyond "which system made it"?
#   bandlimit: full-band vs everything resampled to 16 kHz (removes the sample-rate cue)
#   sys-offset: joint per-system offset; compare acc(rm+sys) with acc(system_bt)
#   3 seeds = 3 different prompt-fold splits (fold noise is ~±2-3%)
set -euo pipefail
B=${DEEPMIR_ROOT:?export DEEPMIR_ROOT=<project root> (see README)}
PY=$B/ACE-Step-1.5/.venv/bin/python
RM=$B/rm
DATA=$B/data/musicprefs
OUT=$B/rm_runs
export HF_HOME=$B/.cache/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
echo "host=$(hostname) job=$SLURM_JOB_ID"

[ -f "$OUT/emb_clap_bl16k.npz" ] || "$PY" "$RM/extract_embeddings.py" --data-dir "$DATA" \
  --out "$OUT/emb_clap_bl16k.npz" --bandlimit-sr 16000

for emb in clap clap_bl16k; do
  for so in off on; do
    flag=""; [ "$so" = on ] && flag="--sys-offset"
    for seed in 0 1 2; do
      echo "=== emb=$emb sys_offset=$so seed=$seed"
      "$PY" "$RM/train_rm.py" --emb "$OUT/emb_$emb.npz" --csv "$DATA/human_preference.csv" \
        --label mean --mode audio $flag --seed $seed --out "$OUT/diag/${emb}_so${so}_s$seed" | grep -v '^{"fold"'
    done
  done
done
echo "EXIT ok"
