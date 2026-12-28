"""Run the pre-registered E5 grid (../E5_BA_PREREG.md): 24 runs, 5 CPU workers; skips finished runs.  SYNTHETIC."""
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "synth_e5"
OUT.mkdir(parents=True, exist_ok=True)
ARMS = {"A3": {"name": "A3", "lam": 0}, "A6": {"name": "A6", "lam": 1},
        "A3R0": {"name": "A3R0", "lam": 0, "r0body": True}, "A6R0": {"name": "A6R0", "lam": 1, "r0body": True}}
GRID = [(0.0, "A3R0"), (0.0, "A6R0"), (1.0, "A3R0"), (1.0, "A6R0"), (3.0, "A3"), (3.0, "A6"), (3.0, "A3R0"), (3.0, "A6R0")]
jobs = []
for seed in (0, 1, 2):
    for bias, arm in GRID:
        out = OUT / f"E5_bias{bias:g}_{arm}_s{seed}.json"
        if not out.exists():
            cfg = {"env": "E3", "bias": bias, "seed": seed, "updates": 1500, "eval_every": 50, "lr": 3e-5, "arm": ARMS[arm]}
            jobs.append((cfg, out))
def go(job):
    cfg, out = job
    t = time.time()
    with open(str(out) + ".log", "w") as log:
        rc = subprocess.call([sys.executable, str(HERE / "synth_e5_ba.py"), "--cfg", json.dumps(cfg), "--out", str(out)],
                             stdout=log, stderr=subprocess.STDOUT)
    print(time.strftime("%H:%M:%S"), out.name, "rc", rc, "%.0fs" % (time.time() - t), flush=True)
    return rc
print(len(jobs), "runs to do", flush=True)
with ThreadPoolExecutor(5) as ex:
    rcs = list(ex.map(go, jobs))
print("done; failures:", sum(r != 0 for r in rcs), flush=True)
