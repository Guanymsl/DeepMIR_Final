"""MEASUREMENT_PREREG analyses A (true-A0 panels) and B (evaluation noise, card effect).  REAL; descriptive.
Uses the same per-clip fields and the same prompt bootstrap as dev_panel_atlas.py (METRICS, 10000 resamples, seed
20261214; per-prompt paired differences).  A: per-seed arm means (A0, A3, A6; n = 24) and paired differences A3 - A0,
A6 - A0, A6 - A3; pooled over seeds 46 and 42 with joint prompt resampling (both seeds use the same 24 prompts; the
per-prompt difference is averaged over seeds before resampling).  B: per-prompt differences between two generations of
the same checkpoint with the same generation seed (same card type: this job's s46 vs the factorial job-1 panel; card
type: this job's s42 on the 5070 Ti vs the existing 5090 panel), mean and SD.  Checkpoint paths are verified against
the expected tails.  No clip / example / prompt identifiers in the output.
usage: python meas_panel_atlas.py SIDECAR_ROOT OUT.json"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dev_panel_atlas import METRICS, load  # noqa: E402

M = "meas_a0_fixdev_lane1_s{}"
PANELS = {
    46: {"A0": (M.format(46), "A0", "meas_a0_fixdev_lane1/A0_s46.pt"),
         "A3": (M.format(46), "A3", "monday_budget2560_A3_s46_lane1/state.pt"),
         "A6": (M.format(46), "A6", "monday_budget2560_A6_s46_lane1/state.pt")},
    42: {"A0": (M.format(42), "A0", "meas_a0_fixdev_lane1/A0_s42.pt"),
         "A3": (M.format(42), "A3", "weekend_budget2560_A3_s42_lane0/state.pt"),
         "A6": (M.format(42), "A6", "monday_budget2560_A6_s42_lane0/state.pt")},
}
REPEATS = {  # (this job, earlier panel) of the same checkpoint
    "same_card_s46_A3": ((M.format(46), "A3"), ("fact_s46_job1", "A3"), "monday_budget2560_A3_s46_lane1/state.pt"),
    "same_card_s46_A6": ((M.format(46), "A6"), ("fact_s46_job1", "A6"), "monday_budget2560_A6_s46_lane1/state.pt"),
    "card_s42_A3_5070Ti_minus_5090": ((M.format(42), "A3"), ("quality_s42_2560", "A3"), "weekend_budget2560_A3_s42_lane0/state.pt"),
    "card_s42_A6_5070Ti_minus_5090": ((M.format(42), "A6"), ("quality_s42_2560", "A6"), "monday_budget2560_A6_s42_lane0/state.pt"),
}
PAIRS = [("A3", "A0"), ("A6", "A0"), ("A6", "A3")]


def ci(d, boot):
    bs = d[boot].mean(1)
    return {"mean": float(d.mean()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}


def main(root, out):
    data, seeds = {}, {}
    for s, arms in PANELS.items():
        for arm, (label, slot, tail) in arms.items():
            rows = load(root, label, slot, tail)
            if len(rows) != 24:
                raise ValueError(f"{label}/{slot}: {len(rows)} clips")
            data[(s, arm)] = rows
            seeds[(s, arm)] = {k: v["generation_seed"] for k, v in rows.items()}
    ids = sorted(data[(46, "A0")])
    if not all(sorted(r) == ids for r in data.values()):
        raise ValueError("prompt sets differ")
    for s in PANELS:
        if not (seeds[(s, "A0")] == seeds[(s, "A3")] == seeds[(s, "A6")]):
            raise ValueError(f"generation seeds differ within seed {s}")
    rng = np.random.default_rng(20261214)
    boot = rng.integers(0, len(ids), size=(10000, len(ids)))
    res = {"label": "REAL; 24 development validation prompts; true A0 (all LoRA B = 0) regenerated with A3 / A6",
           "n_prompts": len(ids), "bootstrap": 10000, "seed": 20261214, "arms": {}, "paired": {}, "pooled": {}}
    for (s, arm), rows in data.items():
        res["arms"][f"{arm}_s{s}"] = {m: float(np.mean([rows[i][m] for i in ids])) for m in METRICS}
    diffs = {}
    for s in PANELS:
        for a, b in PAIRS:
            dm = {m: np.array([data[(s, a)][i][m] - data[(s, b)][i][m] for i in ids], float) for m in METRICS}
            diffs[(s, a, b)] = dm
            res["paired"][f"{a} - {b} (s{s})"] = {m: ci(dm[m], boot) for m in METRICS}
    for a, b in PAIRS:
        res["pooled"][f"{a} - {b} (s46+s42)"] = {m: ci((diffs[(46, a, b)][m] + diffs[(42, a, b)][m]) / 2, boot)
                                                 for m in METRICS}
    rep = {}
    for name, ((la, sa), (lb, sb), tail) in REPEATS.items():
        x, y = load(root, la, sa, tail), load(root, lb, sb, tail)
        if sorted(x) != ids or sorted(y) != ids:
            raise ValueError(f"{name}: prompt sets differ")
        same = all(x[i]["generation_seed"] == y[i]["generation_seed"] for i in ids)
        rep[name] = {"same_generation_seeds": same}
        for m in METRICS:
            d = np.array([x[i][m] - y[i][m] for i in ids], float)
            rep[name][m] = {"mean": float(d.mean()), "sd": float(d.std(ddof=1)), "max_abs": float(np.abs(d).max())}
    res["B_repeat_generations"] = rep
    Path(out).write_text(json.dumps(res, indent=1))
    for k in ("A3 - A0 (s46+s42)", "A6 - A0 (s46+s42)", "A6 - A3 (s46+s42)"):
        print(k, {m: (round(v["mean"], 3), [round(c, 3) for c in v["ci95"]]) for m, v in res["pooled"][k].items()
                  if m in ("R", "CLAP_center10s", "trailing_silent_seconds")})
    for k, v in rep.items():
        print(k, v["same_generation_seeds"], {m: (round(v[m]["mean"], 4), round(v[m]["sd"], 4)) for m in ("R", "CLAP_center10s", "rms")})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
