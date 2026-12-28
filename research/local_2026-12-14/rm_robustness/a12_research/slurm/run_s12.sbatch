#!/bin/bash
#SBATCH -p short
#SBATCH -J a12_s12
#SBATCH -N 1
#SBATCH -c 64
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o logs/s12_%j.out
cd "$SLURM_SUBMIT_DIR"
python3 scripts/s1_estimators.py data/a12_export.json results/s1_results.json 64 && \
python3 scripts/s2_credit.py data/a12_export.json results/s2_results.json 64
