"""Per-second profile and temporal concentration of the fixed-state reference deviation (REAL; CPU; exploratory).
Input: the measurement job's fixed_state_deviation.json (private; run labels are made public here).  For every
checkpoint, D_t = mean over the 128 fixed states of the per-second mean of (v_theta - v_ref)^2 (all 30 seconds of every
fixed state are RM-valid, so the per-second profile lies inside the masked training loss).  With p_t = D_t / sum_s D_s:
  tail share     T5 = sum_{t >= 25} p_t                   (uniform 1/6)
  head share     H1 = p_0                                 (uniform 1/30)
  norm. entropy  Hn = -sum p_t log p_t / log 30           (uniform 1)
  eff. support   S_exp = exp(-sum p_t log p_t) seconds    (perplexity; uniform 30)
                 S_pr  = 1 / sum p_t^2 seconds            (participation ratio; uniform 30)
Families over training seeds (A3 / A6 / A6_perm at 2560 samples) get seed-bootstrap 95% CIs (B = 10000, seed
20261214) for the metrics of the family-mean profile and the mean of per-seed metrics, and paired seed differences
(A6 - A3, A6_perm - A6).  Single checkpoints (DDPO / A1, R0A6, LR screens, 320-update milestones) have no per-state
per-second data, so only point values; each is also placed within the A6 and A3 seed distributions (rank).
A0 is the reference itself (D_t = 0 for all t): the concentration metrics are undefined for it.
usage: python temporal_profile.py FIXED_STATE_DEVIATION.json OUT.json FIG.png"""
import json, math, re, sys
from pathlib import Path
import numpy as np

B, SEED, T = 10000, 20261214, 30


def public(label):
    return re.sub(r"_ws\d+_", "_lane1_", label)


def metrics(d):
    d = np.asarray(d, float)
    p = d / d.sum()
    h = -float(np.sum(p[p > 0] * np.log(p[p > 0])))
    return {"T5": float(p[25:].sum()), "H1": float(p[0]), "Hn": h / math.log(T), "S_exp": math.exp(h),
            "S_pr": float(1 / np.sum(p ** 2)), "D_global": float(d.mean())}


KEYS = ["T5", "H1", "Hn", "S_exp", "S_pr", "D_global"]


def family_of(c):
    lab = c["label"]
    if re.fullmatch(r"(monday|weekend)_budget2560_A3_s\d+_lane\d", lab): return "A3"
    if re.fullmatch(r"(monday|weekend)_budget2560_A6_s\d+_lane\d", lab): return "A6"
    if re.fullmatch(r"(monday|weekend)_budget2560_A6_perm_s\d+_lane\d", lab): return "A6_perm"
    return None


def boot_ci(x, rng):
    x = np.asarray(x, float)
    bs = np.sort(x[rng.integers(0, len(x), size=(B, len(x)))].mean(1))
    return [float(bs[int(.025 * B)]), float(bs[int(.975 * B) - 1])]


def main(src, out, fig):
    raw = json.loads(Path(src).read_text())
    if raw.get("reference_self_deviation_max", 1) != 0.0:
        raise ValueError("reference self-deviation is not zero")
    cks = []
    for c in raw["checkpoints"]:
        lab = public(c["label"])
        if len(c["D_fixed_by_second"]) != T:
            raise ValueError("expected 30 seconds")
        cks.append({"label": lab, "method": c["method"], "learning_rate": c["learning_rate"], "updates": c["updates"],
                    "seed": c["training_seed"], "D_fixed": c["D_fixed"], "D_t": c["D_fixed_by_second"],
                    "by_timestep": c["D_fixed_by_timestep_index"], **metrics(c["D_fixed_by_second"])})
    fam = {f: {c["seed"]: c for c in cks if family_of(dict(label=c["label"])) == f} for f in ("A3", "A6", "A6_perm")}
    rng = np.random.default_rng(SEED)
    res = {"scope": "REAL; fixed common reference-policy states; zero-update measurement; exploratory",
           "definitions": __doc__.split("\n")[2:9], "uniform": {"T5": 1 / 6, "H1": 1 / 30, "Hn": 1.0, "S_exp": 30.0, "S_pr": 30.0},
           "A0": "reference itself: D_t = 0 for every second; concentration undefined", "families": {}, "paired": {},
           "singles": {}}
    for f, d in fam.items():
        seeds = sorted(d)
        P = np.array([d[s]["D_t"] for s in seeds])
        per = {k: [d[s][k] for s in seeds] for k in KEYS}
        mean_prof = P.mean(0)
        idx = rng.integers(0, len(seeds), size=(B, len(seeds)))
        mp = {k: [] for k in KEYS}
        for row in idx:
            m = metrics(P[row].mean(0))
            for k in KEYS: mp[k].append(m[k])
        res["families"][f] = {"n_seeds": len(seeds), "seeds": seeds, "mean_profile": mean_prof.tolist(),
                              "mean_share": (mean_prof / mean_prof.sum()).tolist(),
                              "metrics_of_mean_profile": {k: {"value": metrics(mean_prof)[k],
                                                              "ci95": [float(np.quantile(mp[k], .025)), float(np.quantile(mp[k], .975))]} for k in KEYS},
                              "mean_of_seed_metrics": {k: {"mean": float(np.mean(per[k])), "ci95": boot_ci(per[k], rng),
                                                           "min": float(np.min(per[k])), "max": float(np.max(per[k]))} for k in KEYS}}
    for a, b in (("A6", "A3"), ("A6_perm", "A6"), ("A6_perm", "A3")):
        seeds = sorted(set(fam[a]) & set(fam[b]))
        res["paired"][f"{a} - {b}"] = {"n_seeds": len(seeds), **{k: {"mean": float(np.mean([fam[a][s][k] - fam[b][s][k] for s in seeds])),
                                                                     "ci95": boot_ci([fam[a][s][k] - fam[b][s][k] for s in seeds], rng)} for k in KEYS if k != "D_global"},
                                        "log_D_ratio": {"mean": float(np.mean([math.log(fam[a][s]["D_global"] / fam[b][s]["D_global"]) for s in seeds]))}}
    for c in cks:
        if family_of(dict(label=c["label"])) is None:
            e = {k: c[k] for k in ("method", "learning_rate", "updates", "seed", "D_fixed")}
            e.update({k: c[k] for k in KEYS})
            for f in ("A3", "A6"):
                vals = [fam[f][s][k] for s in fam[f] for k in ["T5"]]
                e[f"T5_rank_within_{f}_seeds"] = f"{sum(v < c['T5'] for v in vals)} of {len(vals)} seeds below"
            e["D_t"] = c["D_t"]
            res["singles"][c["label"]] = e
    # DDPO vs A6 at the same training seed (42) and vs the A6 seed distribution
    a6_42 = fam["A6"].get(42)
    res["DDPO_vs_A6"] = {lab: {k: {"ddpo": res["singles"][lab][k], "A6_s42": a6_42[k],
                                   "A6_seed_range": [min(fam["A6"][s][k] for s in fam["A6"]), max(fam["A6"][s][k] for s in fam["A6"])]}
                               for k in KEYS} for lab in res["singles"] if res["singles"][lab]["method"] == "ddpo"}
    Path(out).write_text(json.dumps(res, indent=1))
    plot(res, fig)
    for f, v in res["families"].items():
        m = v["metrics_of_mean_profile"]
        print(f, v["n_seeds"], {k: round(m[k]["value"], 3) for k in KEYS if k != "D_global"})
    for lab, e in res["singles"].items():
        print(lab[:44].ljust(44), {k: round(e[k], 3) for k in ("T5", "H1", "Hn", "S_exp", "S_pr")}, f"D={e['D_fixed']:.2e}")


def plot(res, fig):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
    series = [("A3 (2560, mean of %d seeds)" % res["families"]["A3"]["n_seeds"], res["families"]["A3"]["mean_profile"]),
              ("A6 (2560, mean of %d seeds)" % res["families"]["A6"]["n_seeds"], res["families"]["A6"]["mean_profile"]),
              ("A6_perm (2560, mean of %d seeds)" % res["families"]["A6_perm"]["n_seeds"], res["families"]["A6_perm"]["mean_profile"])]
    names = {"fair_a1_lr3e4_2560_s42": "DDPO A1 lr 3e-4 (2560, s42)", "fair_ddpo_lr6e4_1280_s42": "DDPO lr 6e-4 (1280, s42)",
             "fact_r0_a6_lane1_s46_R0A6": "R0A6 (2560, s46)"}
    for lab, nm in names.items():
        if lab in res["singles"]:
            series.append((nm, res["singles"][lab]["D_t"]))
    t = np.arange(30) + 0.5
    fig_, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for (nm, d), c in zip(series, col):
        d = np.asarray(d)
        ax[0].plot(t, d, color=c, lw=2, label=nm)
        ax[1].plot(t, d / d.sum(), color=c, lw=2, label=nm)
    ax[1].axhline(1 / 30, color="#666666", lw=1, ls="--")
    ax[1].text(0.6, 1 / 30 * 1.15, "uniform", color="#666666", fontsize=8)
    ax[0].set_yscale("log"); ax[0].set_ylabel("fixed-state deviation D_t (log)"); ax[1].set_ylabel("share of total deviation p_t")
    for a in ax:
        a.set_xlabel("audio second"); a.axvspan(25, 30, color="#efefef", zorder=0)
        a.grid(color="#e6e6e6", lw=0.6); a.spines[["top", "right"]].set_visible(False)
        for s in ("left", "bottom"): a.spines[s].set_color("#999999")
    ax[0].set_title("Absolute per-second deviation", fontsize=10, loc="left")
    ax[1].set_title("Normalised profile (last 5 s shaded)", fontsize=10, loc="left")
    ax[1].legend(fontsize=8, frameon=False, loc="upper left")
    fig_.suptitle("REAL: reference deviation on 128 fixed common states (zero-update measurement)", fontsize=10, x=0.01, ha="left")
    fig_.tight_layout()
    fig_.savefig(fig, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:4])
