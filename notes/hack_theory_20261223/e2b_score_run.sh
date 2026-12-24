#!/bin/bash
# Reward-head scores (M0-M3) of the Base and trained-arm clips of one E2b seed, inside one CPU-only job (see
# submit_cpu.sh).  Resumable: the scorer appends to its own CSV.
#   bash e2b_score_run.sh SEED BASE_DIR ARM_DIR [ARM_MODEL]
set -u
if [ $# -lt 3 ] || [ $# -gt 4 ]; then echo "usage: e2b_score_run.sh SEED BASE_DIR ARM_DIR [ARM_MODEL]"; exit 2; fi
SEED=$1; BASE_DIR=$2; ARM_DIR=$3; ARM_MODEL="${4:-}"
S=<SHARED>
H=$S/hack_theory_20261223
CA=$S/expr4_cpu/code/expr4/cpu_analysis
PY=$S/gcca/.venv/bin/python
M3PY=$S/robust_rm_m3/venv/bin/python
T="${HT_THREADS:-2}"
export TEAM_RM_TRANSPORT=inprocess ROBUST_RM_REPO=$S/robust_rm_m3/repo PATH="$S/m3_cluster_20261216/bin:$PATH"
export BS1770_PATH=$CA/bs1770.py EXPR4_RM_ADAPTER_DIR=$S/expr4_cpu/code/research/study10s/rm
O=$H/out/e2b_scores
SRC=$O/e2b_src_s$SEED.csv
OUT=$O/e2b_head_s$SEED.csv
FEAT=$O/e2b_head_s${SEED}_feat.f32
say() { echo "[e2b_score_run] $(date -u +%FT%TZ) $1"; }
say "start seed $SEED base $BASE_DIR arm $ARM_DIR ${ARM_MODEL}"
trap 'say "end seed $SEED rc=$?"' EXIT
mkdir -p "$O" || exit $?
"$PY" "$H/code/e2b_sources.py" "$S/expr4" "$S/expr4_cpu/out/p0a/sources_d100_base.csv" "$SRC.new" "$BASE_DIR" "$ARM_DIR" \
    ${ARM_MODEL:+--arm-model "$ARM_MODEL"} || exit $?
# The scorer resumes by (key, condition) only: scores of another source list under this seed would be kept silently.
if [ -e "$OUT" ] && ! cmp -s "$SRC.new" "$SRC"; then
  say "ERROR: $OUT was made from a different source list; move $OUT and $FEAT away, then rerun"
  rm -f "$SRC.new"
  exit 1
fi
mv -f "$SRC.new" "$SRC" || exit $?
"$M3PY" "$H/code/c4_multihead.py" --ca "$CA" --sources "$SRC" --out "$OUT" --feat "$FEAT" \
    --conditions identity --threads "$T" || exit $?
