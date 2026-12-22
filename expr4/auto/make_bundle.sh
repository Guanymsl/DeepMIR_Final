#!/bin/bash
# Build the expr4_auto code bundle from git (run locally in the repo; nothing is sent anywhere).
#   bash expr4/auto/make_bundle.sh OUT.tar.gz [MATH_REF]
# Contents (paths relative to <BASE>/code on the lab):
#   expr4/auto/ (no tests), expr4/cpu_analysis/guard.py, expr4/ext/experiments/ (fallback definitions; the audit
#   prefers each item's own ext/<ID>/resolved_config.yaml), notes/math_analysis_20261222/XM_EPS_PREREG.md, and, when
#   MATH_REF has it, expr4/math_analysis/xm_score.py. Use a fixed commit as MATH_REF (784f2e9), not a moving branch.
# Writes BUNDLE_INFO.json (commits) and MANIFEST.sha256 (sha256 of every other file). Refuses to build when the
# pre-registration or the scorer differs from the pinned sha256 in runner.py (XM_PREREG_SHA256 / XM_SCORER_SHA256).
set -euo pipefail
OUT="${1:?usage: make_bundle.sh OUT.tar.gz [MATH_REF]}"
MATH_REF="${2:-}"
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
PREREG=notes/math_analysis_20261222/XM_EPS_PREREG.md
git archive HEAD expr4/auto expr4/cpu_analysis/guard.py expr4/ext/experiments "$PREREG" | tar -x -C "$TMP"
rm -rf "$TMP/expr4/auto/tests"
find "$TMP" -name "__pycache__" -prune -exec rm -rf {} +
MATH_SHA=""
if [ -n "$MATH_REF" ]; then
  if git cat-file -e "$MATH_REF:expr4/math_analysis/xm_score.py" 2>/dev/null; then
    mkdir -p "$TMP/expr4/math_analysis"
    git show "$MATH_REF:expr4/math_analysis/xm_score.py" > "$TMP/expr4/math_analysis/xm_score.py"
    MATH_SHA="$(git rev-parse "$MATH_REF")"
  else
    echo "note: $MATH_REF has no expr4/math_analysis/xm_score.py; bundle without the XM scorer"
  fi
fi
PIN="$(sed -n 's/^XM_PREREG_SHA256 = "\([0-9a-f]\{64\}\)".*/\1/p' "$TMP/expr4/auto/runner.py")"
GOT="$(sha256sum "$TMP/$PREREG" | cut -d' ' -f1)"
if [ -z "$PIN" ] || [ "$PIN" != "$GOT" ]; then echo "pre-registration sha256 $GOT != pinned $PIN: not building"; exit 1; fi
SCORER_SHA=""
if [ -f "$TMP/expr4/math_analysis/xm_score.py" ]; then
  SPIN="$(sed -n 's/^XM_SCORER_SHA256 = "\([0-9a-f]\{64\}\)".*/\1/p' "$TMP/expr4/auto/runner.py")"
  SCORER_SHA="$(sha256sum "$TMP/expr4/math_analysis/xm_score.py" | cut -d' ' -f1)"
  if [ -z "$SPIN" ] || [ "$SPIN" != "$SCORER_SHA" ]; then
    echo "xm_score.py sha256 $SCORER_SHA (from $MATH_REF) != pinned $SPIN: not building"; exit 1
  fi
fi
cat > "$TMP/BUNDLE_INFO.json" <<EOF
{"built_utc": "$(date -u +%FT%TZ)", "head": "$(git rev-parse HEAD)", "head_dirty": $( [ -z "$(git status --porcelain -- expr4/auto)" ] && echo false || echo true ),
 "math_ref": "$MATH_REF", "math_commit": "$MATH_SHA", "prereg_sha256": "$GOT", "scorer_sha256": "$SCORER_SHA"}
EOF
( cd "$TMP" && find . -type f ! -name MANIFEST.sha256 -printf '%P\n' | LC_ALL=C sort | xargs -d '\n' sha256sum > MANIFEST.sha256 )
tar --force-local -czf "$OUT" -C "$TMP" .   # --force-local: a "C:/..." path is not a remote host
echo "bundle $OUT: $(wc -l < "$TMP/MANIFEST.sha256") files; head $(git rev-parse --short HEAD); math ${MATH_SHA:0:7}"
