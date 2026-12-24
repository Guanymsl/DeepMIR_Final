"""Numbers for the temporal trust-region derivation (TEMPORAL_TRUST_REGION.md). REAL inputs; CPU; descriptive.
(1) For every measured checkpoint, the constraint functionals of its fixed-state per-second deviation D_t (T = 30):
    global G = mean_t D_t;  power means M_q = (mean_t D_t^q)^(1/q) for q = 2, 4;  max_t D_t;  CVaR_5 = mean of the 5
    largest D_t;  tail-block mean B_tail = mean_{t>=25} D_t;  body-block mean B_body = mean_{t<25} D_t;  and the identity
    check M_2 = G * sqrt(T / S_pr) (S_pr = participation ratio).  Each functional is related to the 24-prompt Audiobox PQ
    of the checkpoints that have one (Spearman across checkpoints; associational).
(2) Mechanism probe: the within-prompt (group) per-second variance of the RM reward in the D1b rollouts of A3_2560 and
    A6_2560 (seed 45), normalised to a profile, compared with the A6 - A3 fixed-state deviation profile (seed-mean).
usage: python trust_region_numbers.py FIXED_STATE_DEVIATION.json QUALITY_VS_DEVIATION.json SLIM_A3.pt SLIM_A6.pt OUT.json"""
import json, math, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import temporal_profile as tp  # noqa: E402
from quality_vs_deviation import PANELS, spearman  # noqa: E402

T = 30


def functionals(d):
    d = np.asarray(d, float)
    m = tp.metrics(d)
    out = {"G": float(d.mean()), "M2": float(np.mean(d ** 2) ** .5), "M4": float(np.mean(d ** 4) ** .25),
           "max": float(d.max()), "CVaR5": float(np.sort(d)[-5:].mean()), "B_tail": float(d[25:].mean()),
           "B_body": float(d[:25].mean()), "S_pr": m["S_pr"], "T5": m["T5"]}
    out["M2_identity_err"] = abs(out["M2"] - out["G"] * math.sqrt(T / out["S_pr"])) / out["M2"]
    return out


def main(src, qvd, slim_a3, slim_a6, out):
    raw = json.loads(Path(src).read_text())
    F = {tp.public(c["label"]): functionals(c["D_fixed_by_second"]) for c in raw["checkpoints"]}
    q = json.loads(Path(qvd).read_text())["checkpoints"]
    lab_of = {v[3]: v[2] for v in PANELS.values()}
    pts = [(n, lab_of[n], e["means"]["PQ"]) for n, e in q.items() if lab_of.get(n)]
    res = {"scope": "REAL; descriptive", "functionals": {}, "PQ_spearman": {}, "mechanism": {}}
    for n, lab, pq in pts:
        res["functionals"][n] = {**F[lab], "PQ": pq}
    for k in ("G", "M2", "M4", "max", "CVaR5", "B_tail", "B_body"):
        res["PQ_spearman"][k] = spearman([F[l][k] for _, l, _ in pts], [p for *_, p in pts])
    res["max_identity_err"] = max(v["M2_identity_err"] for v in F.values())
    # (2) mechanism probe
    import torch
    prof = {}
    slims = {name: torch.load(path, map_location="cpu", weights_only=False)["groups"]
             for name, path in (("A3_2560_s45", slim_a3), ("A6_2560_s45", slim_a6))}
    # A6 groups 0..33 use the same prompts as A3 groups 0..33 (checked against the private D1b manifest's prompt_key);
    # primary = the common groups (review m4); the all-groups A3 profile is kept as a secondary row.
    n_common = min(len(g) for g in slims.values())
    res["mechanism"]["n_groups"] = {k: len(v) for k, v in slims.items()} | {"common": n_common}
    for name, groups in list(slims.items()) + [("A3_2560_s45_all_groups", slims["A3_2560_s45"])]:
        v = []
        for g in (groups if name.endswith("_all_groups") else groups[:n_common]):
            r, m = g["r"].double().numpy(), g["mask"].bool().numpy()
            if not m.all():
                r = np.where(m, r, np.nan)
            v.append(np.nanvar(r, axis=0, ddof=1))
        prof[name] = np.nanmean(np.array(v), 0)
    fam = {}
    for c in raw["checkpoints"]:
        lab = tp.public(c["label"])
        for f in ("A3", "A6"):
            if tp.family_of(dict(label=lab)) == f:
                fam.setdefault(f, {})[c["training_seed"]] = np.asarray(c["D_fixed_by_second"])
    seeds = sorted(set(fam["A3"]) & set(fam["A6"]))
    diff = np.mean([fam["A6"][s] - fam["A3"][s] for s in seeds], 0)
    a3m = np.mean([fam["A3"][s] for s in seeds], 0)
    for name, v in prof.items():
        res["mechanism"][name] = {"reward_var_profile_share": (v / v.sum()).tolist(), "tail5_share": float(v[25:].sum() / v.sum()),
                                  "spearman_with_A6_minus_A3_deviation": spearman(v, diff),
                                  "spearman_with_A3_deviation": spearman(v, a3m)}
    res["mechanism"]["A6_minus_A3_deviation_tail5_share"] = float(diff[25:].sum() / diff.sum())
    res["mechanism"]["n_paired_seeds"] = len(seeds)
    res["mechanism"]["spearman_A6_minus_A3_deviation_vs_A3_deviation"] = spearman(diff, a3m)  # discriminating power (review m5)
    Path(out).write_text(json.dumps(res, indent=1))
    print("identity max rel err", res["max_identity_err"])
    print("PQ spearman:", {k: round(v, 3) for k, v in res["PQ_spearman"].items()})
    for n, e in res["functionals"].items():
        print(n.ljust(28), " ".join(f"{k}={e[k]:.2e}" for k in ("G", "M2", "max", "CVaR5", "B_tail", "B_body")), f"PQ={e['PQ']:.3f}")
    for k, v in res["mechanism"].items():
        if isinstance(v, dict) and "tail5_share" in v:
            print(k, "reward-var tail5", round(v["tail5_share"], 3), "rho(var, A6-A3 dev)", round(v["spearman_with_A6_minus_A3_deviation"], 3),
                  "rho(var, A3 dev)", round(v["spearman_with_A3_deviation"], 3))


if __name__ == "__main__":
    main(*sys.argv[1:6])
