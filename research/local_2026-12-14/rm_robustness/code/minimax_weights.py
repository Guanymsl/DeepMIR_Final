"""Bias-aware minimax window weights for local credit (Prop. RB3).  CALIBRATED analytic model, not a training result.

R(w) = (sum_k [(1-w_k) M_k + w_k beta_k])^2 + sum_k w_k^2 v_k / n ,  w in [0,1]^T  (convex; solved with L-BFGS-B).
T = 30 one-second windows: body = 0-24 s, tail = 24-30 s.
Calibration (REAL quantities, stated assumptions):
  beta_k / M_k : bias-to-signal ratio. Tail: RM rises +0.86..+1.43 under edits that lower Audiobox PQ by 0.09..1.06
                 -> rho_tail in {0.7, 1.0, 1.5} (all >= ~1 except the lower sensitivity); body: +0.01..+0.05 vs the same
                 edits -> rho_body in {0.02, 0.05, 0.1}.
  v_k          : within-group residual variance (E4: tail SD 0.63, body SD 0.39), in M_body units via sd_scale.
  M_tail/M_body: unknown -> {0.5, 1, 2};  n: effective samples per estimate {4, 16, 64}.
Also checks the KKT fixed point w_k = clip(n S (M_k - beta_k)/v_k, 0, 1)."""
import itertools, json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

OUT = Path(__file__).resolve().parents[1] / "results"
T, TAIL = 30, 6


def solve(M, beta, v, n):
    def f(w):
        S = np.sum((1 - w) * M + w * beta)
        return S * S + np.sum(w * w * v) / n
    def g(w):
        S = np.sum((1 - w) * M + w * beta)
        return 2 * S * (beta - M) + 2 * w * v / n
    r = minimize(f, np.full(T, .5), jac=g, bounds=[(0, 1)] * T, method="L-BFGS-B", options={"ftol": 1e-14, "gtol": 1e-12})
    w = r.x
    S = np.sum((1 - w) * M + w * beta)
    kkt = np.clip(n * S * (M - beta) / v, 0, 1)
    return w, float(np.abs(w - kkt).max()), float(r.fun)


rows = []
for rho_t, rho_b, ratio, n, sd_scale in itertools.product([.7, 1., 1.5], [.02, .05, .1], [.5, 1., 2.], [4, 16, 64], [.5, 1., 2.]):
    M = np.r_[np.ones(T - TAIL), np.full(TAIL, ratio)]
    beta = np.r_[np.full(T - TAIL, rho_b), np.full(TAIL, rho_t * ratio)]
    v = np.r_[np.full(T - TAIL, (.39 * sd_scale) ** 2), np.full(TAIL, (.63 * sd_scale) ** 2)]
    w, err, risk = solve(M, beta, v, n)
    rows.append(dict(rho_tail=rho_t, rho_body=rho_b, Mtail_over_Mbody=ratio, n=n, sd_scale=sd_scale,
                     w_body=float(w[:T - TAIL].mean()), w_tail=float(w[T - TAIL:].mean()), kkt_max_err=err, risk=risk))
wt = np.array([r["w_tail"] for r in rows]); wb = np.array([r["w_body"] for r in rows])
summary = {"n_configs": len(rows), "w_tail_range": [float(wt.min()), float(wt.max())],
           "w_tail_quantiles_10_50_90": [float(np.quantile(wt, q)) for q in (.1, .5, .9)],
           "w_body_range": [float(wb.min()), float(wb.max())],
           "w_tail_by_rho_tail": {str(r): [float(np.min([x["w_tail"] for x in rows if x["rho_tail"] == r])),
                                          float(np.max([x["w_tail"] for x in rows if x["rho_tail"] == r]))] for r in (.7, 1., 1.5)},
           "max_kkt_err": float(max(r["kkt_max_err"] for r in rows))}
json.dump({"label": "CALIBRATED analytic model (not a training result)", "summary": summary, "rows": rows},
          open(OUT / "minimax_weights.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
