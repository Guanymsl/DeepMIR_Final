#!/usr/bin/env bash
# SMOKE (not a result): real ACE-Step 1.5 SFT + LoRA, 10 s, on ONE RTX 5070 Ti of the lab cluster (needs ~6-9 GiB;
# the 6 GB laptop cannot hold the model and has no ACE-Step weights). Not run yet: the cluster is unreachable.
# Submit through the single controller / Slurm like every other GPU job; independent launcher review first.
# The team RM is not delivered, so the RM here is the OLD AIME RM (REFERENCE_ONLY) - plumbing only.
# Budget: ~2 x (model load 2 min + 2-4 updates x ~7 s) + resume + gen10 2 clips  ~= 10 GPU-min.
set -euo pipefail
: "${TNFT_ROOT:?set TNFT_ROOT to the TemporalDiffusionNFT checkout}"
: "${GCCA_ROOT:?set GCCA_ROOT to gcca_experiment}"
STUDY="$(cd "$(dirname "$0")/../.." && pwd)"
T="$STUDY/train"
STAMP=$(date +%Y%m%d_%H%M%S)
COMMON=(--rm old_aime_reference --smoke --seed 42 --tnft-root "$TNFT_ROOT")

# 1. A3 (standard NFT): 2 updates, stop, resume to 4 (exercises checkpoint + RNG restore on the real model)
python "$T/train10.py" --arm A3 --lr 4e-5 --updates 4 --stop-after 2 --tag "SMOKE_A3_$STAMP" "${COMMON[@]}"
python "$T/train10.py" --arm A3 --lr 4e-5 --updates 4 --resume       --tag "SMOKE_A3_$STAMP" "${COMMON[@]}"
python "$T/smoke/check_run.py" "$TNFT_ROOT/results/SMOKE_A3_$STAMP" --arm A3 --expect-updates 4

# 2. A1 (DDPO): 3 updates (rollout/recompute parity, first-pass log-ratio < clip/2, lambda 0, KL logged)
python "$T/train10.py" --arm A1 --lr 3e-4 --updates 3 --tag "SMOKE_A1_$STAMP" "${COMMON[@]}"
python "$T/smoke/check_run.py" "$TNFT_ROOT/results/SMOKE_A1_$STAMP" --arm A1 --expect-updates 3

# 3. evaluation path: 2 dev_screen prompts from the A3 smoke state with gen10 (its folder must lie under study10s)
python "$STUDY/code/gen10.py" --arm SMOKEA3 --state "$TNFT_ROOT/results/SMOKE_A3_$STAMP/state.pt" \
       --split dev_screen --k 1 --max-prompts 2 --out "$T/smoke_out/study10s/$STAMP"
python "$T/score_dir.py" --dir "$T/smoke_out/study10s/$STAMP/SMOKEA3" --rm old_aime_reference --reference-ok \
       --out "$T/smoke_out/study10s/$STAMP/SMOKEA3_scores_oldRM_REFERENCE.json"
echo "SMOKE done ($STAMP) - smoke outputs are not results"
