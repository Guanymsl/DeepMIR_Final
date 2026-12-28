"""P1a analysis 6 (E1, E2): prompt-level paired bootstrap + sign-flip tests on the formal test set, Holm over 6 primary comparisons.
Reuse of already-reported test metrics (no new selection). FAD is set-level: its bootstrap CI and point difference come from set_metrics.json."""
import json
import numpy as np, pandas as pd
from scipy import stats
from p1a_common import *

PS = per_sample(); SM = json.load(open(PUB / "set_metrics.json"))
clap = PS.pivot(index="sample_id", columns="model", values="clap"); kl = PS.pivot(index="sample_id", columns="model", values="kl_passt")
NB = 20000; NP = 200000
rows = []
for mi, m in enumerate(METHODS):
    for ni, (name, tab) in enumerate([("clap", clap), ("kl_passt", kl)]):
        d = (tab[m] - tab["baseline"]).values; N = len(d)
        g = rng(100 + 10 * mi + ni); idx = g.integers(0, N, (NB, N)); bm = d[idx].mean(1)
        a = 0.05 / 6
        p_boot = float(min(1, 2 * min((bm <= 0).mean(), (bm >= 0).mean())))
        sgn = g.choice([-1, 1], size=(NP, N)); perm = np.abs((sgn * d).mean(1)) >= abs(d.mean()) - 1e-15
        p_perm = float((perm.sum() + 1) / (NP + 1))
        rows.append(dict(method=m, metric=name, kind="prompt-level paired", n=N, diff=d.mean(), ci95_lo=np.percentile(bm, 2.5), ci95_hi=np.percentile(bm, 97.5),
                         ci_holm6_lo=np.percentile(bm, 100 * a / 2), ci_holm6_hi=np.percentile(bm, 100 * (1 - a / 2)),
                         p_raw=p_perm, p_raw_source="paired sign-flip randomisation (200k MC)", p_bootstrap=p_boot,
                         wilcoxon_p=float(stats.wilcoxon(d).pvalue), cohen_dz=float(d.mean() / d.std(ddof=1))))
for m in METHODS:
    f = SM["paired_vs_baseline"][f"{m}_minus_baseline"]["fad"]; lo, hi = f["bootstrap_ci95"]
    se = (hi - lo) / 3.92; z = f["diff"] / se; p = float(2 * (1 - stats.norm.cdf(abs(z))))
    rows.append(dict(method=m, metric="fad", kind="set-level (published bootstrap over prompts, 1000 resamples)", n=100, diff=f["diff"],
                     ci95_lo=lo, ci95_hi=hi, p_raw=p, p_raw_source="APPROXIMATE: normal approximation from the published bootstrap CI (FAD frames not re-resampled here)"))
T = pd.DataFrame(rows)
# Holm over the 6
o = T.p_raw.values.argsort(); adj = np.empty(6); run = 0.0
for rank, i in enumerate(o):
    run = max(run, (6 - rank) * T.p_raw.values[i]); adj[i] = min(1.0, run)
T["p_holm6"] = adj; T["reject_holm_0.05"] = T.p_holm6 < 0.05
T.to_csv(OUT / "p1a_primary_comparisons_holm.csv", index=False, float_format="%.6g")
# reproduction check against the published paired CIs
chk = {}
for m in METHODS:
    pub = SM["paired_vs_baseline"][f"{m}_minus_baseline"]
    for name, key in [("clap", "clap"), ("kl_passt", "kl_passt")]:
        r = T[(T.method == m) & (T.metric == name)].iloc[0]
        chk[f"{m}|{name}"] = dict(published=[pub[key]["mean_diff"], *pub[key]["ci95"]], recomputed=[r["diff"], r.ci95_lo, r.ci95_hi])
res = dict(table=T.to_dict(orient="records"), reproduction_check_vs_published=chk,
           caveats=["CIs and p-values resample/permute prompts only: ONE training run (seed) per method and ONE generation seed per prompt, so training-seed variance is NOT included.",
                    "FAD is set-level and biased upward at 100 clips; its Holm p is approximate (normal approximation to the published bootstrap CI).",
                    "Holm uses the 6 primary comparisons (2 methods x CLAP/FAD/KL-PaSST) vs the Base; human evaluation is not in the family."])
jdump(res, "p1a_stats_results.json")

fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
for a_, (name, ttl) in zip(ax, [("clap", "delta CLAP (prompt-paired)"), ("fad", "delta FAD (set-level)"), ("kl_passt", "delta KL-PaSST (prompt-paired)")]):
    for i, m in enumerate(METHODS):
        r = T[(T.method == m) & (T.metric == name)].iloc[0]
        a_.errorbar(r["diff"], i, xerr=[[r["diff"] - r.ci95_lo], [r.ci95_hi - r["diff"]]], fmt="o", color=COL[m], capsize=4)
        a_.text(r.ci95_hi, i + 0.18, f"Holm p={r.p_holm6:.3g}", fontsize=8, ha="right")
    a_.axvline(0, color="k", lw=0.8); a_.set_yticks([0, 1]); a_.set_yticklabels([LABEL[m] for m in METHODS]); a_.set_ylim(-0.6, 1.6); a_.set_title(ttl)
fig.suptitle("Fig 9. Test-set differences vs Base, 95% CI (prompt bootstrap; excludes training-seed variance)"); fig.tight_layout(); savefig(fig, "fig9_primary_comparisons.png")
print(T[["method", "metric", "diff", "ci95_lo", "ci95_hi", "p_raw", "p_holm6", "reject_holm_0.05"]].to_string())
print(json.dumps(chk, indent=0)[:1200])
