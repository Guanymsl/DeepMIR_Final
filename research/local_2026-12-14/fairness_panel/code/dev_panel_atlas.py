"""Development-validation panel atlas (REAL, no new generation).

Reads the controller's existing per-clip evaluation JSONs (24 already-approved development validation prompts,
one generation seed per prompt shared by every checkpoint) and tabulates every evaluated checkpoint, plus paired
differences with prompt-bootstrap 95% CIs.  Output carries no clip / example / prompt identifiers.
usage: python dev_panel_atlas.py OUTPUTS_DIR OUT.json
"""
import glob, json, sys
from pathlib import Path
import numpy as np

METRICS = ["R", "worst_second", "bottom10", "temporal_variance", "CLAP_center10s", "CLAP_windows", "rms",
           "trailing_silent_seconds", "silence_fraction"]
# name -> (output label, slot).  Slot names are panel positions, not arm identities; mapping checked via "checkpoint".
CKPTS = {
    "A1_smoke16_s42": ("fair_ddpo_a1_a2_smoke_16", "A3"),
    "A2_smoke16_s42": ("fair_ddpo_a1_a2_smoke_16", "A6"),
    "A1_lr3e-4_1280_s42": ("fair_a1_lr3e4_s42_1280", "A6"),
    "A1_lr3e-4_2560_s42": ("fair_a1_lr3e4_s42_2560", "A6"),
    "A3_1280_s42": ("fair_a1_lr3e4_s42_1280", "A3"),
    "A3_2560_s42": ("quality_s42_2560", "A3"),
    "A6_2560_s42": ("quality_s42_2560", "A6"),
    "A3_2560_s50": ("quality_s50_2560", "A3"),
    "A6_1280_s50": ("anneal_s50_1280", "A3"),
    "A6_2560_s50": ("quality_s50_2560", "A6"),
    "anneal_1280_s50": ("anneal_s50_1280", "A6"),
    "anneal_2560_s50": ("anneal_s50_2560", "A6"),
    "switch_2560_s50": ("switch_s50_2560_vs_A3", "A6"),
    "A3_lr4e-5_640_s42": ("fair_lr_nft_high_s42_retry1", "A3"),
    "A6_lr4e-5_640_s42": ("fair_lr_nft_high_s42_retry1", "A6"),
    "A3_lr2.5e-6_640_s42": ("fair_lr_nft_low_s42", "A3"),
    "A6_lr2.5e-6_640_s42": ("fair_lr_nft_low_s42", "A6"),
}
EXPECT = {  # checkpoint path tail that each name must resolve to (guards against slot mix-ups)
    "A1_smoke16_s42": "fair_corrected_ddpo_smoke_s42_A1/state.pt", "A2_smoke16_s42": "fair_corrected_ddpo_smoke_s42_A2/state.pt",
    "A1_lr3e-4_1280_s42": "fair_a1_lr3e4_2560_s42/milestones/update_0320.pt",
    "A1_lr3e-4_2560_s42": "fair_a1_lr3e4_2560_s42/state.pt",
    "A3_1280_s42": "weekend_budget2560_A3_s42_lane0/milestones/update_0320.pt",
    "A3_2560_s42": "weekend_budget2560_A3_s42_lane0/state.pt", "A6_2560_s42": "monday_budget2560_A6_s42_lane0/state.pt",
    "A3_2560_s50": "monday_budget2560_A3_s50_lane0/state.pt",
    "A6_1280_s50": "monday_budget2560_A6_s50_lane0/milestones/update_0320.pt",
    "A6_2560_s50": "monday_budget2560_A6_s50_lane0/state.pt",
    "anneal_1280_s50": "codex_phase2_s50_linear_floor025_2560/milestones/update_0320.pt",
    "anneal_2560_s50": "codex_phase2_s50_linear_floor025_2560/state.pt",
    "switch_2560_s50": "codex_phase2_s50_switch_2560/state.pt",
    "A3_lr4e-5_640_s42": "fair_lr_nft_high_s42_retry1_A3/state.pt", "A6_lr4e-5_640_s42": "fair_lr_nft_high_s42_retry1_A6/state.pt",
    "A3_lr2.5e-6_640_s42": "fair_lr_nft_low_s42_A3/state.pt", "A6_lr2.5e-6_640_s42": "fair_lr_nft_low_s42_A6/state.pt",
}
PAIRS = [  # (a, b): report a - b
    ("A6_lr4e-5_640_s42", "A3_lr4e-5_640_s42"), ("A6_2560_s42", "A3_2560_s42"), ("A6_2560_s50", "A3_2560_s50"),
    ("A6_lr2.5e-6_640_s42", "A3_lr2.5e-6_640_s42"),
    ("A6_lr4e-5_640_s42", "A6_2560_s42"), ("A3_lr4e-5_640_s42", "A3_2560_s42"), ("A3_lr4e-5_640_s42", "A3_1280_s42"),
    ("A1_lr3e-4_2560_s42", "A3_2560_s42"), ("A1_lr3e-4_2560_s42", "A6_2560_s42"),
    ("anneal_2560_s50", "A6_2560_s50"), ("anneal_2560_s50", "A3_2560_s50"), ("switch_2560_s50", "A3_2560_s50"),
    ("A3_2560_s42", "A1_smoke16_s42"), ("A6_2560_s42", "A1_smoke16_s42"), ("A1_lr3e-4_2560_s42", "A1_smoke16_s42"),
    ("A3_lr4e-5_640_s42", "A1_smoke16_s42"), ("A6_lr4e-5_640_s42", "A1_smoke16_s42"),
]


def load(outputs, label, slot, expect):
    rows = {}
    for f in glob.glob(str(Path(outputs, label, slot, "*.json"))):
        d = json.loads(Path(f).read_text())
        if "R" not in d:
            continue
        assert str(d["checkpoint"]).replace("\\", "/").endswith(expect), (label, slot, "checkpoint mismatch")
        rows[d["example_id"]] = d
    return rows


def main(outputs, out):
    data, seeds = {}, {}
    for name, (label, slot) in CKPTS.items():
        if not Path(outputs, label, slot).is_dir():
            continue
        rows = load(outputs, label, slot, EXPECT[name])
        if len(rows) == 24:
            data[name] = rows
            seeds[name] = {k: v.get("generation_seed") for k, v in rows.items()}
    ids = sorted(next(iter(data.values())))
    assert all(sorted(r) == ids for r in data.values()), "prompt sets differ"
    same_seed = all(seeds[n] == seeds[next(iter(seeds))] for n in seeds)
    rng = np.random.default_rng(20261214)
    boot = rng.integers(0, len(ids), size=(10000, len(ids)))
    table = {n: {m: float(np.mean([data[n][i][m] for i in ids])) for m in METRICS} for n in data}
    pairs = {}
    for a, b in PAIRS:
        if a not in data or b not in data:
            continue
        res = {}
        for m in METRICS:
            d = np.array([data[a][i][m] - data[b][i][m] for i in ids], float)
            bs = d[boot].mean(1)
            res[m] = {"mean": float(d.mean()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}
        res["same_generation_seeds"] = seeds[a] == seeds[b]
        pairs[f"{a} - {b}"] = res
    Path(out).write_text(json.dumps({"label": "REAL; 24 development validation prompts; existing evaluations only",
                                     "n_prompts": len(ids), "shared_generation_seed_across_all": same_seed,
                                     "seed_groups": {n: str(abs(hash(tuple(sorted(seeds[n].items())))) % 997) for n in seeds},
                                     "checkpoints": table, "paired_differences": pairs, "bootstrap": 10000,
                                     "seed": 20261214}, indent=1))
    print("checkpoints", len(table), "pairs", len(pairs), "shared seeds", same_seed)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
