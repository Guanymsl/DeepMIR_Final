#!/bin/bash
#SBATCH -p short
#SBATCH -J a12_s3
#SBATCH -N 1
#SBATCH -c 128
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/s3_%j.out
cd "$SLURM_SUBMIT_DIR"
python3 scripts/s3_adam_toy.py results/s3_results.json 128 8192
