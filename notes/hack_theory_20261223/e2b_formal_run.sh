#!/bin/bash
# Formal E2b run (CPU only).  Written and time-stamped before any E2b evaluation exists; plumbing only, no choices:
#   1. every file listed in the time stamp must be unchanged (script, loader, pool, Base and M3-control folders, this file, the map);
#   2. add the M0 scores of each seed's Base and arm (e2b_score_run.sh, about 12 minutes per seed, resumable);
#   3. analyse with the default options (seed 20261223, 2000 resamples, 1000 permutations);
#   4. post-checks of amendment section 3: test_pool null, default options, model tags equal to the table of section 2.6.
# usage: bash e2b_formal_run.sh [--verify-only]
set -u
H=<SHARED>/hack_theory_20261223; R=<SHARED>/expr4; PY=<SHARED>/gcca/.venv/bin/python
cd $H || exit 1
STAMP=$(ls $H/SHA256SUMS_*_e2b_v24.txt 2>/dev/null | tail -1)
[ -n "$STAMP" ] || { echo "ABORT: no e2b_v24 time stamp"; exit 1; }
echo "stamp: $STAMP"
grep -E '^[0-9a-f]{64}  ' "$STAMP" | grep -v -e 'out/e2b_dry/' -e 'logs/slurm-' > /tmp/e2b_stamp_$$.txt
n=$(wc -l < /tmp/e2b_stamp_$$.txt)
if sha256sum -c --quiet /tmp/e2b_stamp_$$.txt; then echo "stamped files unchanged: $n"; rm -f /tmp/e2b_stamp_$$.txt
else echo "ABORT: a stamped file changed or is missing"; rm -f /tmp/e2b_stamp_$$.txt; exit 1; fi
[ "${1:-}" = "--verify-only" ] && exit 0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for s in 42 43 44; do
  case $s in 44) B=ext/W32_EV_BASE_ws3;; *) B=ext/W29_EV_BASE;; esac
  bash $H/code/e2b_score_run.sh $s $B ext/W33_EV_E2B_M0_s$s ext:W33_E2B_M0_s$s:r200 || { echo "ABORT: scoring failed for seed $s"; exit 1; }
done
mkdir -p out/e2b
$PY code/e2b_analyze.py code/e2b_map.json out/e2b/e2b_result.json --root $R > out/e2b/e2b_result.stdout 2> out/e2b/e2b_result.stderr
echo "analyze rc=$?"
python3 - <<'PY'
import json, sys
j = json.load(open("out/e2b/e2b_result.json", encoding="utf-8"))
m = j.get("meta", {}); ok = True
def chk(name, cond):
    global ok
    print(("OK   " if cond else "FAIL ") + name); ok = ok and bool(cond)
chk("status OK (%s)" % str(j.get("reason"))[:200], j.get("status") == "OK")
chk("meta.test_pool is null", m.get("test_pool") is None)
chk("meta.default_run_options is true", m.get("default_run_options") is True)
want = {"42": ("ext:W33_E2B_M0_s42:r200", "ext:W29_CTL_s42:r200"), "43": ("ext:W33_E2B_M0_s43:r200", "ext:W32_CTL_s43:r200"),
        "44": ("ext:W33_E2B_M0_s44:r200", "ext:W32_CTL_s44:r200")}
for s, (arm, ctl) in want.items():
    mo = (j.get("seeds", {}).get(s) or {}).get("models") or {}
    chk("seed %s model tags equal amendment 2.6 (%s)" % (s, mo), mo.get("arm") == arm and mo.get("ctl") == ctl and mo.get("base") == "base" and mo.get("ctl_base") == "base")
print("POSTCHECK", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
