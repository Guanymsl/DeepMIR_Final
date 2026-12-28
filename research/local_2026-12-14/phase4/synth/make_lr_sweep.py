"""Append the per-method learning-rate sweep (SYNTHETIC) to the Phase IV GPU queue (atomic replace; the running
supervisor re-reads the queue file every 30 s and relaunches the pool when its current list is exhausted).
Question: does A6's advantage over A3 survive when EACH method gets its own best lr from the same grid?
Grid lr {1e-5,3e-5,1e-4,3e-4,1e-3} x arms {A3 (lam 0), A6 (lam 1), A6_l0.05 (real-scale lam)} x envs {E0,E2,E3} x seeds {0,1}
= 90 runs, N=1500 updates, eval every 50 (same as Phase III screens)."""
import json, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
q = ROOT / "synth" / "p4_gpu.json"
jobs = json.loads(q.read_text())
have = {j["out"] for j in jobs}
arms = [{"name": "A3", "lam": 0.0}, {"name": "A6", "lam": 1.0}, {"name": "A6_l0.05", "lam": 0.05}]
new = []
for lr in [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]:
    for env in ["E0", "E2", "E3"]:
        for arm in arms:
            for seed in [0, 1]:
                out = f"results/p4lr/{env}_{arm['name']}_lr{lr:g}_N1500_s{seed}.json"
                if out not in have:
                    new.append({"cfg": {"env": env, "seed": seed, "updates": 1500, "eval_every": 50, "lr": lr, "arm": dict(arm)}, "out": out})
(ROOT / "results" / "p4lr").mkdir(parents=True, exist_ok=True)
tmp = q.with_suffix(".json.tmp"); tmp.write_text(json.dumps(jobs + new, indent=0)); os.replace(tmp, q)
print(f"appended {len(new)}; queue now {len(jobs) + len(new)}")
