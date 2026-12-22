#!/bin/bash
# Stage runner for the Expr4 CPU analysis track (runs inside a CPU-only Slurm job on the ws3 node).
#   driver.sh STAGE [STAGE ...]
# Environment (set by submit_ws3.sh, never hard-coded here):
#   E4CPU_CODE  code root (holds expr4/cpu_analysis, expr4/ext, research/study10s/rm)
#   E4CPU_OUT   output root (<SHARED>/expr4_cpu/out);  EXPR4_ROOT  experiment root (read only)
#   E4CPU_PY    training venv python (numpy/scipy/soundfile/torch);  E4CPU_M3PY  M3 venv python
#   E4CPU_NODE  node name for the guard's GPU-job check;  ROBUST_RM_REPO, E4CPU_PATH_PREFIX (git shim dir)
#   E4CPU_VAE_DIR  ACE-Step 1.5 VAE folder (stage vae_rt only; read only)
# Every stage runs under guard.py (tree RSS <= the job's --mem request; stop if node MemAvailable < 25 % of MemTotal,
# at least 10 GiB), nice 19, ionice idle, 4 threads.  A finished stage writes $E4CPU_OUT/.done/<stage>; a stage
# stopped for MemAvailable (rc 98) waits and is retried at most 3 times; one stopped for RSS (rc 97) fails.
# (Before 2026-12-22 15:30Z: RSS <= 6 GiB, 4-5 GiB while a GPU job ran on the node, MemAvailable >= 10 GiB.)
set -u
CA="$E4CPU_CODE/expr4/cpu_analysis"
OUT="$E4CPU_OUT"
mkdir -p "$OUT/.done" "$OUT/logs"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 TORCH_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=""          # CPU only, never touch the GPU
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Resource rule of 2026-12-22 15:30Z (host RAM first): the RSS cap is the job's own --mem request (E4CPU_MEM_GB, set by
# submit_ws3.sh; never above it, also while a GPU job runs on the node), and a stage stops when node MemAvailable falls
# below 25 % of MemTotal (at least 10 GiB).
CAP="${E4CPU_MEM_GB:-6}"
MINAV=$(awk '/MemTotal/ {m = int($2 / 1048576 / 4 + 0.999); if (m < 10) m = 10; print m}' /proc/meminfo)
gcap() { local g="${GPU_CAP:-$CAP}"; [ "$g" -lt "$CAP" ] && echo "$g" || echo "$CAP"; }
guard() { /usr/bin/python3 "$CA/guard.py" --rss-gib "$CAP" --rss-gib-gpu "$(gcap)" --min-avail-gib "$MINAV" \
            --node "$E4CPU_NODE" --log "$OUT/logs/guard.jsonl" -- "$@"; }
gpu_on_node() { squeue -h -w "$E4CPU_NODE" -t R -o %b 2>/dev/null | grep -qi gpu; }
NICE=(nice -n 19 ionice -c3)

avail_gib() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }

run() {   # run STAGE VMEM_GIB CMD...
  local st=$1 vm=$2; shift 2
  if [ -e "$OUT/.done/$st" ]; then echo "[driver] $st already done"; return 0; fi
  local try rc
  for try in 1 2 3 4; do
    echo "[driver] $(date -u +%FT%TZ) start $st (try $try, MemAvailable $(avail_gib) GiB)"
    ( ulimit -v $((vm * 1024 * 1024)); guard "${NICE[@]}" "$@" ) >> "$OUT/logs/$st.log" 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then date -u +%FT%TZ > "$OUT/.done/$st"; echo "[driver] $st PASS"; return 0; fi
    if [ $rc -eq 97 ]; then
      echo "[driver] $st stopped by guard: RSS above the job's own request ($CAP GiB, rc 97); not retried"
      return 97
    fi
    if [ $rc -eq 98 ]; then
      echo "[driver] $st stopped by guard for MemAvailable < $MINAV GiB (rc 98); waiting for MemAvailable >= $((MINAV + 4)) GiB"
      while [ "$(avail_gib)" -lt $((MINAV + 4)) ]; do sleep 120; done
      continue
    fi
    echo "[driver] $st FAIL rc=$rc (see logs/$st.log)"; return $rc
  done
  echo "[driver] $st gave up after 4 tries"; return 1
}

M3ENV=(env TEAM_RM_TRANSPORT=inprocess ROBUST_RM_REPO="$ROBUST_RM_REPO" PATH="$E4CPU_PATH_PREFIX:$PATH"
       BS1770_PATH="$CA/bs1770.py" EXPR4_RM_ADAPTER_DIR="$E4CPU_CODE/research/study10s/rm")
SITE="$EXPR4_ROOT/ext/phase3_site.json"
ab_arg() { /usr/bin/python3 -c "import json,sys;print(json.load(open('$SITE'))[sys.argv[1]])" "$1"; }

for st in "$@"; do
  case "$st" in
    tests)    run tests 8 "$E4CPU_PY" "$CA/tests/test_signals.py" || exit 1 ;;
    sources)  run sources 4 "$E4CPU_PY" "$CA/make_sources.py" --root "$EXPR4_ROOT" --set d100_base \
                --out "$OUT/p0a/sources_d100_base.csv" ;;
    timing_m3) mkdir -p "$OUT/p0a"; GPU_CAP=5 run timing_m3 24 "${M3ENV[@]}" "$E4CPU_M3PY" "$CA/score_rm.py" --rm m3 \
                --sources "$OUT/p0a/sources_d100_base.csv" --out "$OUT/p0a/timing_m3.csv" --limit 5 \
                --conditions identity,lp4000 ;;
    timing_ab) run timing_ab 24 "$E4CPU_PY" "$CA/score_rm.py" --rm audiobox \
                --sources "$OUT/p0a/sources_d100_base.csv" --out "$OUT/p0a/timing_ab.csv" --limit 5 \
                --conditions identity,lp4000 --ab-pylib "$(ab_arg EXPR4_AUDIOBOX_PYLIB)" \
                --ab-snapshot "$(ab_arg EXPR4_AUDIOBOX_SNAPSHOT)" ;;
    manifest) run manifest 8 "$E4CPU_PY" "$CA/manifest.py" --root "$EXPR4_ROOT" --out "$OUT/c1" ;;
    curves)   run curves 8 "$E4CPU_PY" "$CA/curves.py" --root "$EXPR4_ROOT" --manifest "$OUT/c1/RUN_MANIFEST.csv" \
                --out "$OUT/c4" ;;
    clips)    run clips 8 "$E4CPU_PY" "$CA/collect.py" --root "$EXPR4_ROOT" --out "$OUT/c2" ;;
    features) run features 12 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$E4CPU_PY" "$CA/run_features.py" --root "$EXPR4_ROOT" --clips "$OUT/c2/clips.csv" \
                --out "$OUT/c2/features.csv" --workers 3 --tier 1 ;;
    features_val) run features_val 12 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$E4CPU_PY" "$CA/run_features.py" --root "$EXPR4_ROOT" \
                --clips "$OUT/c2/clips.csv" --out "$OUT/c2/features.csv" --workers 3 --tier 2 ;;
    pairs)    run pairs 8 "$E4CPU_PY" "$CA/pairs.py" --root "$EXPR4_ROOT" --c2 "$OUT/c2" --manifest "$OUT/c1/RUN_MANIFEST.csv" \
                --out "$OUT/c2" --families d100,within,test100,val20,valtraj ;;
    pairs_val) run pairs_val 8 "$E4CPU_PY" "$CA/pairs.py" --root "$EXPR4_ROOT" --c2 "$OUT/c2" \
                --manifest "$OUT/c1/RUN_MANIFEST.csv" --out "$OUT/c2" --families valround --tag val ;;
    analysis) run analysis 8 "$E4CPU_PY" "$CA/analysis.py" --root "$EXPR4_ROOT" --out "$OUT" --part main ;;
    p2)       run p2 8 "$E4CPU_PY" "$CA/analysis.py" --root "$EXPR4_ROOT" --out "$OUT" --part p2 ;;
    p0a_test_m3) GPU_CAP=5 run p0a_test_m3 24 "${M3ENV[@]}" "$E4CPU_M3PY" "$CA/score_rm.py" --rm m3 \
                --sources "$OUT/p0a/sources_test100_base.csv" --out "$OUT/p0a/test100_m3.csv" ;;
    p0a_test_ab) run p0a_test_ab 24 "$E4CPU_PY" "$CA/score_rm.py" --rm audiobox \
                --sources "$OUT/p0a/sources_test100_base.csv" --out "$OUT/p0a/test100_ab.csv" \
                --ab-pylib "$(ab_arg EXPR4_AUDIOBOX_PYLIB)" --ab-snapshot "$(ab_arg EXPR4_AUDIOBOX_SNAPSHOT)" ;;
    sources_test) run sources_test 4 "$E4CPU_PY" "$CA/make_sources.py" --root "$EXPR4_ROOT" --set test100_base \
                --out "$OUT/p0a/sources_test100_base.csv" ;;
    p0a_test_feat) run p0a_test_feat 12 "$E4CPU_PY" "$CA/p0a_features.py" --sources "$OUT/p0a/sources_test100_base.csv" \
                --out "$OUT/p0a/test100_features.csv" ;;
    p0a_test_fit) run p0a_test_fit 8 "$E4CPU_PY" "$CA/p0a_fit.py" --p0a "$OUT/p0a" --c2 "$OUT/c2" --out "$OUT/p0a" \
                --set test100 ;;
    p0a_m3)   GPU_CAP=5 run p0a_m3 24 "${M3ENV[@]}" "$E4CPU_M3PY" "$CA/score_rm.py" --rm m3 \
                --sources "$OUT/p0a/sources_d100_base.csv" --out "$OUT/p0a/d100_m3.csv" ;;
    p0a_ab)   run p0a_ab 24 "$E4CPU_PY" "$CA/score_rm.py" --rm audiobox \
                --sources "$OUT/p0a/sources_d100_base.csv" --out "$OUT/p0a/d100_ab.csv" \
                --ab-pylib "$(ab_arg EXPR4_AUDIOBOX_PYLIB)" --ab-snapshot "$(ab_arg EXPR4_AUDIOBOX_SNAPSHOT)" ;;
    p0a_feat) run p0a_feat 12 "$E4CPU_PY" "$CA/p0a_features.py" --sources "$OUT/p0a/sources_d100_base.csv" \
                --out "$OUT/p0a/d100_features.csv" ;;
    x06_clips) mkdir -p "$OUT/nft"; run x06_clips 4 "$E4CPU_PY" "$CA/nft_mech_lab.py" x06clips --root "$EXPR4_ROOT" \
                --out "$OUT/nft/x06_clips.csv" ;;
    x06_feat) run x06_feat 12 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$E4CPU_PY" "$CA/run_features.py" \
                --root "$EXPR4_ROOT" --clips "$OUT/nft/x06_clips.csv" --out "$OUT/nft/x06_features.csv" --workers 3 --tier 1 ;;
    vae_rt)   mkdir -p "$OUT/nft"; run vae_rt 24 "$E4CPU_PY" "$CA/nft_mech_lab.py" vae --sources "$OUT/p0a/sources_d100_base.csv" \
                --vae "${E4CPU_VAE_DIR:?set E4CPU_VAE_DIR}" --out "$OUT/nft/vae_rt.csv" --n 12 ;;
    p0a_fit)  run p0a_fit 8 "$E4CPU_PY" "$CA/p0a_fit.py" --p0a "$OUT/p0a" --c2 "$OUT/c2" --out "$OUT/p0a" ;;
    *) echo "[driver] unknown stage $st"; exit 2 ;;
  esac
done
echo "[driver] $(date -u +%FT%TZ) finished: $*"
