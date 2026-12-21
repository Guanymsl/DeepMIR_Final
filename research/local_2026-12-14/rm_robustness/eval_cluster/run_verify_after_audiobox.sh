#!/usr/bin/env bash
# (generic copy of the one-off script launched on the cluster with absolute paths)
# Waits until the audiobox worker has exited (keeps total threads <= 8), then runs verify.py with 2 threads.
# Writes results/verification.json, logs/verify.out and the marker results/VERIFY_DONE.
CE=$HOME/claude_eval; H=$HOME/tnft_r2_microbatch_v1_20261213
ROOT=$(python3 -c "import re;print(re.search(r'ROOT\s*=\s*Path\(\"([^\"]+)\"\)', open('$H/after10/advance.py').read()).group(1))")
EV=$(dirname "$ROOT")/temporal_diffusion_nft/eval_std_20261214/.venv/bin/python
while pgrep -u "$(whoami)" -f "audiobox.py --set" > /dev/null; do sleep 30; done
cd "$CE/code"
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CE/pylib \
HF_MODULES_CACHE=$CE/hf_modules NUMBA_CACHE_DIR=$CE/numba_cache OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
nice -n 19 "$EV" verify.py fa2c6eafa2cfabb5 > "$CE/logs/verify.out" 2>&1
echo "EXIT $?" >> "$CE/logs/verify.out"
touch "$CE/results/VERIFY_DONE"
