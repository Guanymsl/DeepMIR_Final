"""After m3_run.py S2: merge M3 pool scores into the 20-prompt instrumental per-clip table, add M3 correlations,
then run the PRIMARY BoN arm (math/bon/apply_prereg_m3.py). Private inputs/outputs under results_private/."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import stats

S10 = Path(__file__).resolve().parents[1]
R = S10 / "results_private"
base = list(csv.DictReader(open(R / "A0_pool_eval/per_clip_instr20.csv", encoding="utf-8")))
m3 = {(r["example_id"], r["k"]): r for r in csv.DictReader(open(R / "m3/m3_pool_scores.csv", encoding="utf-8"))}
assert len(base) == 320 and len(m3) == 320
for r in base:
    r["m3_reward"] = m3[(r["example_id"], r["k"])]["m3_reward"]
out = R / "A0_pool_eval/per_clip_instr20_m3.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(base[0].keys()))
    w.writeheader()
    w.writerows(base)

ids = sorted({r["example_id"] for r in base})
idx = {i: n for n, i in enumerate(ids)}
M = np.full((20, 16), np.nan)
cols = ["ab_PQ", "ab_CE", "ab_CU", "ab_PC", "clap_laion_unfused", "clap_hw3_music_audioset", "muq_mulan",
        "gen10_oldRM_mean", "kl_passt_softmax", "sig_last_active_s", "sig_trailing_silence_s", "sig_last1_rel_db_10s"]
V = {c: np.full((20, 16), np.nan) for c in cols}
for r in base:
    a, k = idx[r["example_id"]], int(r["k"])
    M[a, k] = float(r["m3_reward"])
    for c in cols:
        try:
            V[c][a, k] = float(r[c])
        except (ValueError, KeyError):
            pass
corr = {}
for c in cols:
    x = V[c]
    ok = np.isfinite(x)
    within = (M - M.mean(1, keepdims=True))[ok], (x - np.nanmean(x, 1, keepdims=True))[ok]
    corr[c] = {"spearman_all": float(stats.spearmanr(M[ok], x[ok])[0]),
               "pearson_within_prompt": float(np.corrcoef(*within)[0, 1]),
               "spearman_between_prompt_means": float(stats.spearmanr(M.mean(1), np.nanmean(x, 1))[0])}
k0 = M[:, 0]
summary = {"n_clips": 320, "n_prompts": 20, "m3_k0_mean": float(k0.mean()), "m3_k0_sd": float(k0.std(ddof=1)),
           "m3_all_mean": float(M.mean()), "m3_within_sd_mean": float(M.std(1, ddof=1).mean()),
           "m3_between_sd": float(M.mean(1).std(ddof=1)), "correlations": corr}
(R / "m3" / "m3_pool_correlations.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in summary.items() if k != "correlations"}, indent=1))
r = subprocess.run([sys.executable, str(S10 / "math/bon/apply_prereg_m3.py"), str(out),
                    str(S10 / "math/bon/bon_m3_primary_instr20.json")], capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-2000:])
sys.exit(r.returncode)
