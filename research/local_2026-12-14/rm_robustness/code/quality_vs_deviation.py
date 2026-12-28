"""Independent music quality versus global reference deviation and its temporal concentration (REAL; CPU;
exploratory and associational; no causal claim).
Checkpoints with both a fixed-state deviation profile and an Audiobox-scored 24-prompt development panel:
  s42 generation-seed family (same prompts and generation seeds): A3 / A6 at lr 2.5e-6 (640), 4e-5 (640), 1e-5 (2560),
  DDPO A1 lr 3e-4 (2560), and A0 (all LoRA B = 0; regenerated on an RTX 5070 Ti, the others on the RTX 5090);
  s46 family: A3 / A6 (2560), R0A6 (2560), A0.
Per checkpoint: global deviation D (fixed states), tail share T5, normalised entropy Hn, participation ratio S_pr
(temporal_profile.metrics); Audiobox CE / CU / PC / PQ, RM mean / tail, fade-cancel (factorial_analysis.feats); and,
when the family's A0 rows are cached, the paired difference to A0 (prompt bootstrap 10000; generation seeds must match).
Associations: Spearman rank correlations across all non-A0 checkpoints (between-method) and within each method family
(A3: 4 checkpoints, A6: 4 checkpoints; description only), with a permutation p-value (200000 random permutations,
seed 20261214) for the across-checkpoint correlations.  Checkpoints are not exchangeable samples: method, learning rate,
sample count, seed and card differ, so p-values are descriptive.
usage: python quality_vs_deviation.py FIXED_STATE_DEVIATION.json OUT.json FIG.png MANIFEST [MANIFEST ...]"""
import csv, json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "factorial_analysis"))
import temporal_profile as tp  # noqa: E402
import factorial_analysis as fa  # noqa: E402

PANELS = {  # (set, arm) -> (family, method, fixed-state checkpoint label or None for A0)
    ("lr_s42_panel", "A3"): ("s42", "A3", "weekend_budget2560_A3_s42_lane0", "A3 lr 1e-5, 2560"),
    ("lr_s42_panel", "A6"): ("s42", "A6", "monday_budget2560_A6_s42_lane0", "A6 lr 1e-5, 2560"),
    ("lr_s42_panel", "A1"): ("s42", "DDPO", "fair_a1_lr3e4_2560_s42", "DDPO A1 lr 3e-4, 2560"),
    ("lr_high_640", "A3"): ("s42", "A3", "fair_lr_nft_high_s42_retry1_A3", "A3 lr 4e-5, 640"),
    ("lr_high_640", "A6"): ("s42", "A6", "fair_lr_nft_high_s42_retry1_A6", "A6 lr 4e-5, 640"),
    ("lr_low_640", "A3"): ("s42", "A3", "fair_lr_nft_low_s42_A3", "A3 lr 2.5e-6, 640"),
    ("lr_low_640", "A6"): ("s42", "A6", "fair_lr_nft_low_s42_A6", "A6 lr 2.5e-6, 640"),
    ("meas_s42", "A0"): ("s42", "A0", None, "A0 (s42 family, 5070 Ti)"),
    ("fact_s46", "A3"): ("s46", "A3", "monday_budget2560_A3_s46_lane1", "A3 lr 1e-5, 2560 (s46)"),
    ("fact_s46", "A6"): ("s46", "A6", "monday_budget2560_A6_s46_lane1", "A6 lr 1e-5, 2560 (s46)"),
    ("fact_s46", "R0A6"): ("s46", "R0A6", "fact_r0_a6_lane1_s46_R0A6", "R0A6 lr 1e-5, 2560 (s46)"),
    ("fact_ref_s46", "A0"): ("s46", "A0", None, "A0 (s46 family)"),
}
QUAL = ["PQ", "CE", "CU", "PC", "RM_mean", "RM_tail6", "fade_cancel"]
DEV = ["log10_D", "T5", "Hn", "S_pr"]
NPERM, SEED = 200000, 20261214
# X - A0 only where the X panels and the A0 panel come from the same card type (review m6): the seed-46 family
# (RTX 5070 Ti).  The s42 A0 panel is on an RTX 5070 Ti while the s42 X panels here are not; the same-card s42 A0
# contrasts are in factorial_analysis/a0_benchmark.py (meas_s42 rows), and the two must not be mixed.
SAME_CARD_A0 = {"s46"}


def ranks(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x):  # average ties
        r[x == v] = r[x == v].mean()
    return r


def spearman(x, y):
    a, b = ranks(x), ranks(y)
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / math.sqrt((a @ a) * (b @ b)))


def perm_p(x, y, rng):
    obs = spearman(x, y)
    a = ranks(x); b = ranks(y); a = (a - a.mean()) / np.linalg.norm(a - a.mean()); b = (b - b.mean()) / np.linalg.norm(b - b.mean())
    P = np.argsort(rng.random((NPERM, len(b))), 1)
    sims = (b[P] @ a)
    return obs, float((1 + (np.abs(sims) >= abs(obs) - 1e-12).sum()) / (NPERM + 1))


def main(src, out, fig, manifests):
    raw = json.loads(Path(src).read_text())
    dev = {}
    for c in raw["checkpoints"]:
        m = tp.metrics(c["D_fixed_by_second"])
        dev[tp.public(c["label"])] = {"D": c["D_fixed"], "log10_D": math.log10(c["D_fixed"]), "T5": m["T5"], "Hn": m["Hn"],
                                      "S_pr": m["S_pr"]}
    rows = [r for m in manifests for r in csv.DictReader(open(m, encoding="utf-8")) if r.get("transform", "orig") == "orig"]
    F, G = {}, {}
    for r in rows:
        k = (r["set"], r["arm"])
        if k in PANELS:
            F.setdefault(k, {})[r["example_id"]] = fa.feats(r)
            G.setdefault(k, {})[r["example_id"]] = r.get("generation_seed")
    res = {"scope": "REAL; exploratory and associational (no causal claim)", "checkpoints": {}, "associations": {}}
    a0 = {PANELS[k][0]: k for k in F if PANELS[k][1] == "A0"}
    pts = []
    for k, (famname, meth, lab, name) in PANELS.items():
        if k not in F:
            continue
        if len(F[k]) != 24:
            raise SystemExit(f"{k}: {len(F[k])} rows")
        e = {"family": famname, "method": meth, "n": 24, **({"D": 0.0} if lab is None else dev[lab]),
             "means": {q: float(np.mean([v[q] for v in F[k].values()])) for q in QUAL}}
        if lab is not None and famname in a0 and famname in SAME_CARD_A0:
            d = fa.paired(F[k], F[a0[famname]], "qvd:" + name, G[k], G[a0[famname]])
            if d["same_generation_seed_frac"] != 1.0:
                raise SystemExit(f"{name}: generation seeds differ from A0")
            e["minus_A0"] = {q: d[q] for q in QUAL}
        res["checkpoints"][name] = e
        if lab is not None:
            pts.append((name, meth, e))
    rng = np.random.default_rng(SEED)
    for qk in ("PQ", "CE", "CU", "PC"):
        for dk in DEV:
            x = [p[2][dk] for p in pts]; y = [p[2]["means"][qk] for p in pts]
            rho, p = perm_p(x, y, rng)
            res["associations"][f"between_checkpoints: {qk} ~ {dk}"] = {"n": len(pts), "spearman": rho, "perm_p": p}
            for meth in ("A3", "A6"):
                sub = [q for q in pts if q[1] == meth]
                res["associations"][f"within_{meth}: {qk} ~ {dk}"] = {
                    "n": len(sub), "spearman": spearman([q[2][dk] for q in sub], [q[2]["means"][qk] for q in sub]),
                    "points": [(q[0], round(q[2][dk], 4), round(q[2]["means"][qk], 3)) for q in sub]}
    Path(out).write_text(json.dumps(res, indent=1))
    plot(res, fig)
    for n, e in res["checkpoints"].items():
        dq = e.get("minus_A0", {}).get("PQ")
        print(n.ljust(28), f"D={e['D']:.2e} T5={e.get('T5', float('nan')):.3f} PQ={e['means']['PQ']:.3f}",
              f"dPQ_vs_A0={dq['mean']:+.3f} [{dq['ci95'][0]:+.3f},{dq['ci95'][1]:+.3f}]" if dq else "")
    for k, v in res["associations"].items():
        if k.startswith("between") and k.split(": ")[1].startswith("PQ"):
            print(k, round(v["spearman"], 3), "p", round(v["perm_p"], 4))


def plot(res, fig):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"A3": "#257de0", "A6": "#f47230", "DDPO": "#f2a600", "R0A6": "#ee7fac"}
    mk = {"s42": "o", "s46": "s"}
    fig_, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    a0 = [e["means"]["PQ"] for e in res["checkpoints"].values() if e["method"] == "A0"]
    for n, e in res["checkpoints"].items():
        if e["method"] == "A0":
            continue
        for a, key in zip(ax, ("log10_D", "T5")):
            hollow = e["method"] == "A6"  # hollow so that coincident A3 / A6 points stay visible (review s10)
            a.scatter(e[key], e["means"]["PQ"], s=70 if hollow else 60, marker=mk[e["family"]],
                      facecolor="none" if hollow else col[e["method"]], edgecolor=col[e["method"]] if hollow else "white",
                      linewidth=2 if hollow else 1.5, zorder=4 if hollow else 3)
    for a in ax:
        for v in a0:
            a.axhline(v, color="#666666", lw=1, ls="--")
        a.grid(color="#e6e6e6", lw=0.6); a.spines[["top", "right"]].set_visible(False)
    if a0:
        ax[1].text(0.13, a0[0] + 0.01, "A0 (untrained)", color="#666666", fontsize=8)
    ax[1].axvline(1 / 6, color="#999999", lw=1, ls=":"); ax[1].text(1 / 6 + 0.005, ax[1].get_ylim()[1] - 0.03, "uniform", fontsize=8, color="#666666")
    ax[0].set_xlabel("global fixed-state deviation, log10 D"); ax[1].set_xlabel("tail share of deviation, last 5 s (T5)")
    ax[0].set_ylabel("Audiobox PQ (24-prompt panel mean)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=c, markerfacecolor="none" if m == "A6" else c, label=m) for m, c in col.items()] + \
        [Line2D([], [], marker=mk[f], ls="", color="#666666", label=f"{f} family") for f in mk]
    ax[1].legend(handles=h, fontsize=8, frameon=False, loc="upper right")
    fig_.suptitle("REAL: panel quality vs reference deviation (associational; checkpoints differ in method, LR, samples, seed, card)",
                  fontsize=10, x=0.01, ha="left")
    fig_.tight_layout(); fig_.savefig(fig, dpi=150)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
