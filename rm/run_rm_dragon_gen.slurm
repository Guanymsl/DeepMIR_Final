#!/bin/bash
#SBATCH --job-name=musicprefs-rm-dragon-gen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
# RM v4 = RM v3 (DRAGON aesthetics recipe) re-run on a working CLAP encoder.
# laion/larger_clap_music (used by v3) ships a text tower at random init and near-collapsed audio
# embeddings (off-diagonal audio cos 0.97), so v3 is re-extracted with laion/larger_clap_general
# (audio off-diagonal cos 0.72, captions retrieved far above chance). The lambda grids are
# extended upward because v3 always picked the largest value.
set -euo pipefail
B=${DEEPMIR_ROOT:?export DEEPMIR_ROOT=<project root> (see README)}
PY=$B/ACE-Step-1.5/.venv/bin/python
RM=$B/rm
DATA=$B/data/musicprefs
OUT=$B/rm_runs
EMB=$OUT/emb_dragon_gen.npz
export HF_HOME=$B/.cache/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date '+%F %T')"

"$PY" "$RM/train_rm_dragon.py" --selftest
[ -f "$EMB" ] || "$PY" "$RM/extract_dragon.py" --data-dir "$DATA" --out "$EMB" --clap laion/larger_clap_general

for loss in krr bt; do
  if [ $loss = krr ]; then grid="0.01,0.1,1,10,100,1000"; else grid="0.0001,0.001,0.01,0.1,1,10"; fi
  for so in off on; do
    flag=""; [ "$so" = on ] && flag="--sys-offset"
    for seed in 0 1 2; do
      echo "=== dragon-gen loss=$loss sys_offset=$so seed=$seed grid=$grid"
      "$PY" "$RM/train_rm_dragon.py" --emb "$EMB" --csv "$DATA/human_preference.csv" \
        --loss $loss --label mean $flag --seed $seed --lam-grid "$grid" \
        --out "$OUT/diag_dragon_gen/${loss}_so${so}_s$seed" | grep -v '^{"fold"'
    done
  done
done
echo "EXIT ok end=$(date '+%F %T')"
