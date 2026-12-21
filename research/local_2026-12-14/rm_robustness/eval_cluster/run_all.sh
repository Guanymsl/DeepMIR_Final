#!/usr/bin/env bash
# Launch (or re-launch) the CPU-only panel evaluation driver, detached from the remote login session (nohup + setsid).
# Re-runnable: finished sets are skipped; add new set globs to code/extra_sets.txt and run this again.
set -eu
CE=$HOME/claude_eval
H=$HOME/tnft_r2_microbatch_v1_20261213
ROOT=$(python3 -c "import re;print(re.search(r'ROOT\s*=\s*Path\(\"([^\"]+)\"\)', open('$H/after10/advance.py').read()).group(1))")
P=$(dirname "$ROOT")
EV=$P/temporal_diffusion_nft/eval_std_20261214/.venv/bin/python
mkdir -p "$CE/logs" "$CE/results"
if [ -f "$CE/results/driver.pid" ] && kill -0 "$(cat "$CE/results/driver.pid")" 2>/dev/null; then
  echo "driver already running (pid $(cat "$CE/results/driver.pid"))"; exit 0
fi
cd "$CE/code"
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
  nohup setsid nice -n 19 "$EV" driver.py >> "$CE/logs/driver.out" 2>&1 < /dev/null &
echo "driver launched"
