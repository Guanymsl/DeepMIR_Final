#!/bin/bash
# C4 stages inside one CPU-only job (see submit_cpu.sh).  Resumable: every stage appends to its own CSV.
set -u
S=<SHARED>
H=$S/hack_theory_20261223
CA=$S/expr4_cpu/code/expr4/cpu_analysis
PY=$S/gcca/.venv/bin/python
M3PY=$S/robust_rm_m3/venv/bin/python
T="${HT_THREADS:-2}"
export TEAM_RM_TRANSPORT=inprocess ROBUST_RM_REPO=$S/robust_rm_m3/repo PATH="$S/m3_cluster_20261216/bin:$PATH"
export BS1770_PATH=$CA/bs1770.py EXPR4_RM_ADAPTER_DIR=$S/expr4_cpu/code/research/study10s/rm
O=$H/out/c4
mkdir -p "$O"
"$PY" "$H/code/c4_sources.py" "$S/expr4" "$S/expr4_cpu/out/p0a/sources_d100_base.csv" "$O" || exit 1
run() { echo "[c4_run] $(date -u +%FT%TZ) $1"; "$M3PY" "$H/code/c4_multihead.py" --ca "$CA" --sources "$O/$1.csv" --out "$O/$1_scores.csv" \
          --feat "$O/$1_feat.f32" --conditions "$2" --threads "$T" || exit 1; }
run s1_transfer identity
run s2_probe identity,lp2000,lp4000,lp6000,lp8000,hs-6,hs+6,gain-6,gain+6,comp4,wn30,wn20
"$PY" "$H/code/c4_analyze.py" "$O" "$S/expr4" partial || true
run s3_pool identity
"$PY" "$H/code/c4_analyze.py" "$O" "$S/expr4" full
echo "[c4_run] $(date -u +%FT%TZ) done"
