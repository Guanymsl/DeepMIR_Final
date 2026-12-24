#!/bin/bash
# C6 inside one CPU-only job (see submit_cpu.sh): Audiobox scores of the Base pool (resumable), then the analysis.
set -u
S=<SHARED>
H=$S/hack_theory_20261223
export EXPR4_ROOT=$S/expr4
O=$H/out/c6
mkdir -p "$O"
echo "[c6_run] $(date -u +%FT%TZ) scoring"
"$S/robust_rm_m3/venv/bin/python" "$H/code/c6_audiobox_pool.py" --root "$S/expr4" --code "$S/expr4_cpu/code/expr4" \
    --out "$O/ab_pool.csv" --threads "${HT_THREADS:-2}" || exit 1
echo "[c6_run] $(date -u +%FT%TZ) analysis"
"$S/gcca/.venv/bin/python" "$H/code/c6_dissociation.py" "$S/expr4" "$O/ab_pool.csv" "$O/c6.json" || exit 1
echo "[c6_run] $(date -u +%FT%TZ) done"
