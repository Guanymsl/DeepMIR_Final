"""Run every theory/MC script in order (real_logs first: the MCs read its outputs) and record the wall time of each.
Usage: python run_all.py     (numpy / scipy / matplotlib, CPU only; each script is designed to finish in < 2 min)"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = ["real_logs.py", "mc_adam_drift.py", "mc_group_size.py", "mc_estimators.py", "mc_bon.py",
           "mc_adaptive_g.py", "mc_lcb.py", "mc_dual.py", "mc_importance.py"]

if __name__ == "__main__":
    rec = {}
    for s in SCRIPTS:
        t0 = time.time()
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        p = subprocess.run([sys.executable, str(HERE / s)], cwd=HERE, capture_output=True, text=True, env=env)
        rec[s] = {"returncode": p.returncode, "seconds": round(time.time() - t0, 1), "under_2_min": time.time() - t0 < 120,
                  "stderr_tail": p.stderr[-400:]}
        print(s, rec[s]["returncode"], rec[s]["seconds"], flush=True)
    out = HERE.parents[0] / "results" / "math_mc" / "run_all_timing.json"
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    sys.exit(max(r["returncode"] for r in rec.values()))
