"""Cross-panel paired contrasts against the true A0 within one generation-seed family (REAL; CPU; descriptive).
Same 24 development prompts and generation seeds across jobs of one family; the A3/A6 regenerations were bitwise equal
across jobs (s46: 24/24 on both 5070 Ti nodes; s42 on the 5090). Pairs on (example_id, generation_seed); prompt bootstrap
B = 10000 (95% percentile), one RNG per contrast seeded from sha256(name). Inputs: ~/claude_eval/results/perclip/*.json.
Output has no example ids or captions.  usage: python cross_panel.py PERCLIP_DIR OUT.json"""
import glob, hashlib, json, sys
import numpy as np
D, OUT = sys.argv[1], sys.argv[2]
KEYS = ["PQ", "CE", "CU", "PC", "MuQ_text_sim", "CLAP_center10s_music", "sidecar_CLAP_center10s", "sidecar_R",
        "fade_cancel", "trailing_silence_s"]
def arm(setglob, a):
    f = sorted(glob.glob(f"{D}/{setglob}.perclip.json"))[0]
    rows = [r for r in json.load(open(f))["rows"] if r["arm"] == a]
    return {(r["example_id"], str(r["generation_seed"])): r for r in rows}
S46 = {"A0": ("meas_a0_fixdev_lane1_s46", "A0"), "NFT-A3": ("meas_a0_fixdev_lane1_s46", "A3"),
       "NFT-A6": ("meas_a0_fixdev_lane1_s46", "A6"), "R0A3": ("fact_r0_a3_lane1_s46", "R0A3"),
       "R0A6": ("fact_r0_a6_*_s46", "R0A6"), "PDA6": ("dm_pd_lane1_s46", "PDA6"), "DMA6": ("dm_lr_lane1_s46", "DMA6")}
S42 = {"A0": ("meas_a0_fixdev_lane1_s42", "A0"), "NFT-A3": ("meas_a0_fixdev_lane1_s42", "A3"),
       "NFT-A6": ("meas_a0_fixdev_lane1_s42", "A6"), "DDPO lr3e-4 2560": ("fair_a1_lr3e4_s42_2560", "A6"),
       "DDPO lr1e-4 1280": ("fair_ddpo_lr1e4_1280_s42_eval", "A6"), "DDPO lr6e-4 1280": ("fair_ddpo_lr6e4_1280_s42_eval", "A6"),
       "NFT-A3 1280": ("fair_ddpo_lr1e4_1280_s42_eval", "A3"),
       "NFT-A3 lr4e-5 640": ("fair_lr_nft_high_s42_retry1", "A3"), "NFT-A6 lr4e-5 640": ("fair_lr_nft_high_s42_retry1", "A6"),
       "NFT-A3 lr2.5e-6 640": ("fair_lr_nft_low_s42", "A3")}
res = {"label": __doc__.splitlines()[0], "families": {}}
for fam, spec in (("s46", S46), ("s42", S42)):
    data = {k: arm(*v) for k, v in spec.items()}
    out = {"means": {}, "vs_A0": {}}
    for k, X in data.items():
        out["means"][k] = {m: float(np.mean([r[m] for r in X.values()])) for m in KEYS} | {"n": len(X)}
    base = data["A0"]
    for k, X in data.items():
        if k == "A0":
            continue
        common = sorted(set(X) & set(base))
        rng = np.random.default_rng(int(hashlib.sha256(f"{fam}:{k}-A0".encode()).hexdigest()[:12], 16))
        idx = rng.integers(0, len(common), (10000, len(common)))
        e = {"n_pairs": len(common)}
        for m in KEYS:
            d = np.array([float(X[c][m]) - float(base[c][m]) for c in common])
            bs = d[idx].mean(1)
            e[m] = {"mean": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        out["vs_A0"][k] = e
    res["families"][fam] = out
json.dump(res, open(OUT, "w"), indent=1)
for fam, out in res["families"].items():
    print("==", fam)
    for k, e in out["vs_A0"].items():
        f = lambda m: f"{e[m]['mean']:+.3f}[{e[m]['ci95'][0]:+.2f},{e[m]['ci95'][1]:+.2f}]"
        print(f"{k:22s} n={e['n_pairs']} PQ {f('PQ')} CE {f('CE')} CU {f('CU')} MuQ {f('MuQ_text_sim')} CLAPm {f('CLAP_center10s_music')} CLAPs {f('sidecar_CLAP_center10s')} R {f('sidecar_R')}")
