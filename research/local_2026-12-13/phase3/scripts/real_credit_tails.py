"""Real logged training rewards (development data; groups of G=4 x 30 s, A3/A6/A6_perm 2560 runs,
early and late updates; loader reused read-only from Phase II p0_posnorm.groups()).
Question: does the random group std make A6's local credit heavy-tailed in practice, how big is the
empirical effective-lambda inflation kappa (theory (G-1)/(G-2) = 1.5 at G = 4 with a truly fixed sigma; the identity G/(G-2) below is NOT the inflation), and how
much would a pooled (batch_centered, 8 groups) scale change saturation and tail-credit concentration?
Offline credit replay only; no training, no audio. Output aggregates only."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P3 = HERE.parent
sys.path.insert(0, str(P3.parent / "local_phase2_2026-12-13" / "scripts"))
from p0_posnorm import groups  # noqa: E402

TAIL, L, EPS, B = 6, 5.0, 1e-4, 8


def kurt(x):
    x = np.asarray(x).ravel()
    x = x - x.mean()
    return float((x ** 4).mean() / (x ** 2).mean() ** 2 - 3)


def main():
    gs = list(groups())
    if "--null" in sys.argv:
        rng = np.random.default_rng(0)
        gs = [(run, seed, stage, rng.standard_normal(r.shape)) for run, seed, stage, r in gs]
    out = {"n_groups": len(gs), "note": "offline replay of logged per-second rewards; development data only"}
    by = {}
    for run, seed, stage, r in gs:
        by.setdefault((run, stage), []).append(r)
    res = {}
    for stage in ("early", "tail"):
        S, lg, lp, ag, ap, satg, satp, tg, tp, Ds, Rd = [], [], [], [], [], [], [], [], [], [], []
        for (run, st), rs in by.items():
            if st != stage:
                continue
            for k in range(0, len(rs) - B + 1, B):
                batch = rs[k:k + B]
                Rb = [r.mean(1) for r in batch]
                sp = np.sqrt(np.mean([((R - R.mean()) ** 2).mean() for R in Rb]))
                for r, R in zip(batch, Rb):
                    s = R.std()
                    D = r - r.mean(0, keepdims=True) - r.mean(1, keepdims=True) + r.mean()
                    S.append(s / sp)
                    a_g, a_p = (R - R.mean()) / (s + EPS), (R - R.mean()) / (sp + EPS)
                    l_g, l_p = D / (s + EPS), D / (sp + EPS)
                    lg.append(l_g); lp.append(l_p); ag.append(a_g); ap.append(a_p)
                    satg.append(np.mean(np.abs(a_g[:, None] + l_g) > L)); satp.append(np.mean(np.abs(a_p[:, None] + l_p) > L))
                    tg.append(np.abs(l_g)[:, -TAIL:].sum() / max(np.abs(l_g).sum(), 1e-12))
                    tp.append(np.abs(l_p)[:, -TAIL:].sum() / max(np.abs(l_p).sum(), 1e-12))
                    Ds.append(D); Rd.append(R - R.mean())
        lg, lp, ag, ap = map(np.concatenate, (lg, lp, ag, ap))
        Ds, Rd = np.concatenate(Ds), np.concatenate(Rd)
        # share of the local numerator explained by the clip's global deviation (per second, pooled fit)
        beta = (Ds * Rd[:, None]).sum(0) / (Rd ** 2).sum()
        r2 = 1 - ((Ds - beta[None] * Rd[:, None]) ** 2).sum(0) / (Ds ** 2).sum(0)
        S = np.array(S)
        kappa = (np.abs(lg).mean() / np.abs(lp).mean()) / (np.abs(ag).mean() / np.abs(ap).mean())
        # signal-slope kappa (the quantity in Prop. R1): regression slope of group-normalized credit on
        # pooled-normalized credit, local over global. Gaussian iid theory: E[sigma/s]/E[s/sigma] = G/(G-2).
        kappa_sig = ((lg * lp).sum() / (lp * lp).sum()) / ((ag * ap).sum() / (ap * ap).sum())
        lgw = np.abs(lg); lpw = np.abs(lp)
        res[stage] = {
            "groups": int(len(S)),
            "s_over_pooled_quantiles(5,25,50,75,95)": [float(np.percentile(S, q)) for q in (5, 25, 50, 75, 95)],
            "frac_s_below_half_pooled": float(np.mean(S < 0.5)),
            "max_abs_global_adv_group": float(np.abs(ag).max()), "max_abs_global_adv_pooled": float(np.abs(ap).max()),
            "excess_kurtosis_local_group": kurt(lg), "excess_kurtosis_local_pooled": kurt(lp),
            "max_abs_local_group": float(np.abs(lg).max()), "max_abs_local_pooled": float(np.abs(lp).max()),
            "saturation_lambda1_group": float(np.mean(satg)), "saturation_lambda1_pooled": float(np.mean(satp)),
            "tail_share_local_abs_group": float(np.mean(tg)), "tail_share_local_abs_pooled": float(np.mean(tp)),
            "kappa_empirical_abs": float(kappa),
            "kappa_signal_slope": float(kappa_sig),
            "tail_share_local_abs_group_pooledsum": float(lgw[:, -TAIL:].sum() / lgw.sum()),
            "tail_share_local_abs_pooled_pooledsum": float(lpw[:, -TAIL:].sum() / lpw.sum()),
            "local_numerator_R2_on_global_dev_mean": float(r2.mean()),
            "local_numerator_R2_tail_mean": float(r2[-TAIL:].mean()),
        }
    out["by_stage"] = res
    (P3 / "results").mkdir(exist_ok=True)
    (P3 / "results" / ("real_credit_tails_null.json" if "--null" in sys.argv else "real_credit_tails.json")).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
