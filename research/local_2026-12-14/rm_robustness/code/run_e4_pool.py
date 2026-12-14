"""Run the pre-registered E4 grid: bias {0, 1} x arm {A3, A6} x seed {0, 1, 2}; 4 CPU workers; skips finished runs."""
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "synth_e4"
OUT.mkdir(parents=True, exist_ok=True)
ARMS = {"A3": {"name": "A3", "lam": 0}, "A6": {"name": "A6", "lam": 1}}
jobs = []
for bias in (1.0, 0.0):
    for seed in (0, 1, 2):
        for arm in ("A3", "A6"):
            out = OUT / f"E4_bias{bias:g}_{arm}_s{seed}.json"
            if out.exists():
                continue
            cfg = {"env": "E3", "bias": bias, "seed": seed, "updates": 1500, "eval_every": 50, "lr": 3e-5, "arm": ARMS[arm]}
            jobs.append((cfg, out))
def go(job):
    cfg, out = job
    t = time.time()
    with open(str(out) + ".log", "w") as log:
        rc = subprocess.call([sys.executable, str(HERE / "synth_e4.py"), "--cfg", json.dumps(cfg), "--out", str(out)],
                             stdout=log, stderr=subprocess.STDOUT)
    print(time.strftime("%H:%M:%S"), out.name, "rc", rc, "%.0fs" % (time.time() - t), flush=True)
    return rc
print(len(jobs), "runs to do", flush=True)
with ThreadPoolExecutor(4) as ex:
    rcs = list(ex.map(go, jobs))
print("done; failures:", sum(r != 0 for r in rcs), flush=True)
