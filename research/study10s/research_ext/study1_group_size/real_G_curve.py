"""Study 1: advantage quality vs G on the REAL 10-s pool (old RM), corrected for the finite held-out oracle, next to the
synthetic old-RM-calibrated Monte Carlo and the closed forms.

Held-out correction (RECORD.md section 5, Lemma S1.4): with 16 clips per prompt, a G-subset's advantages are scored
against A_ho = r - mean(other 16 - G clips).  The held-out mean adds independent noise of variance sigma_p^2/(16-G), so
    rho2(A_hat, A*) = rho2(A_hat, A_ho) * (1 + 1/(16 - G))        (exact in expectation under iid clips).
Inputs: ../study2_shrinkage_advantage/results/real_pool.json, mc_advantage.csv, ./results/closed_forms_G.json.
Output: results/real_G_curve.json.   Run: python real_G_curve.py   (< 1 s)
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
S2 = HERE.parents[0] / "study2_shrinkage_advantage" / "results"
ESTS = ["current", "mean", "pooled", "eb_limma_lopo", "eb_d0_30s", "rank", "median"]
MC_MAP = {"current": "current", "mean": "mean", "pooled": "pooled", "eb_limma_lopo": "eb_limma", "rank": "rank",
          "median": "median"}


def main():
    rp = json.load(open(S2 / "real_pool.json", encoding="utf8"))
    mc = {}
    with open(S2 / "mc_advantage.csv", encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["scenario"] == "calib_gauss_d16":
                mc[(int(row["G"]), row["estimator"])] = float(row["rho2_A"])
    cf = json.load(open(HERE / "results" / "closed_forms_G.json", encoding="utf8"))
    out = {"script": "real_G_curve.py", "label": "REAL-DATA old RM 10-s pool (held-out corrected) vs SYNTHETIC calib",
           "panels": {}}
    for panel, key in (("instrumental10", "main"), ("all20_sensitivity", "sensitivity_all20")):
        rows = []
        for G in (2, 4, 8):
            ho = rp[key]["subsample"][str(G)]["results"]["heldout"]["A"]
            corr = 1 + 1 / (16 - G)
            for e in ESTS:
                if e not in ho:
                    continue
                r = ho[e]
                rows.append({"G": G, "estimator": e, "rho2_heldout": r["rho2"],
                             "rho2_A_corrected": r["rho2"] * corr,
                             "ci95_corrected": [c * corr for c in r["rho2_ci95"]],
                             "ratio_vs_mean": r["rho2_ratio_vs_mean"],
                             "synthetic_calib_rho2_A": mc.get((G, MC_MAP.get(e, "")), None)})
        out["panels"][panel] = rows
    out["closed_form_rho2_mean_A"] = {G: (G - 1) / G for G in (2, 4, 8, 16, 32)}
    with open(HERE / "results" / "real_G_curve.json", "w", encoding="utf8") as f:
        json.dump(out, f, indent=1)
    for r in out["panels"]["instrumental10"]:
        print(r["G"], f"{r['estimator']:14s}", f"real_corr {r['rho2_A_corrected']:.3f}", f"[{r['ci95_corrected'][0]:.3f},{r['ci95_corrected'][1]:.3f}]",
              "syn", r["synthetic_calib_rho2_A"])


if __name__ == "__main__":
    main()
