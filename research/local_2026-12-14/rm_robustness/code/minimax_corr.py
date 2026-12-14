"""RB3-V: bias-aware minimax aggregation weights with CORRELATED window noise.  Analytic model, REAL-calibrated V.

R(w) = (sum M - w.d)^2 + w' V w / n,  d = M - beta,  w in [0,1]^T.
Checks (theory in RB3V_CORRELATED_MINIMAX.md):
  C1 interior closed form w* = n sumM V^-1 d / (1 + n q), R* = sumM^2 / (1 + n q), q = d' V^-1 d (when w* in the box);
  C2 KKT at every solution: w_k = 0 -> (Vw)_k >= n S d_k; 0<w_k<1 -> equality; w_k = 1 -> <=;
  C3 exclusion with positive correlation although d_k > 0; inclusion with negative correlation although d_k < 0;
  C4 equicorrelated unconstrained direction  V^-1 d  proportional to  d - c (sum d) 1,  c = rho / (1 + (T-1) rho).
Calibration: 243 configs of minimax_weights.py, noise variants  E4diag (old), diag(V_real), V_real, and two
HYPOTHETICAL variants of V_real with the tail-body correlation set to 0 and to -0.1 (PSD-checked).
usage: python minimax_corr.py [COV.json OUT.json]   (default results/reward_cov_d1x.json -> results/minimax_corr.json)"""
import itertools, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

R = Path(__file__).resolve().parents[1] / "results"
TAIL = 6


def solve(M, beta, V, n):
    T, d = len(M), M - beta
    f = lambda w: (M.sum() - w @ d) ** 2 + w @ V @ w / n
    g = lambda w: -2 * (M.sum() - w @ d) * d + 2 * V @ w / n
    best = None
    for w0 in (np.full(T, .5), np.zeros(T), np.ones(T)):
        r = minimize(f, w0, jac=g, bounds=[(0, 1)] * T, method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-13, "maxiter": 5000})
        if best is None or r.fun < best.fun:
            best = r
    w = best.x
    S = M.sum() - w @ d
    lhs, rhs = V @ w, n * S * d
    tol = 1e-6 * (abs(rhs).max() + abs(lhs).max() + 1e-12)
    viol = np.where(w < 1e-9, np.maximum(rhs - lhs, 0), np.where(w > 1 - 1e-9, np.maximum(lhs - rhs, 0), abs(lhs - rhs)))
    return w, float(best.fun), float(viol.max() / max(tol, 1e-300) * 1e-6)


def with_tail_body_corr(V, rho):
    T = len(V); sd = np.sqrt(np.diag(V)); C = V / np.outer(sd, sd)
    b, t = slice(0, T - TAIL), slice(T - TAIL, T)
    C = C.copy(); C[t, b] = rho; C[b, t] = rho
    ev = np.linalg.eigvalsh(C).min()
    return C * np.outer(sd, sd), float(ev)


def checks(V):
    out, rng = {}, np.random.default_rng(20261214)
    T = len(V)
    # C1: a generic correlated SPD V (random factor loadings) and positive margins; n chosen so that max w* = 0.5,
    # which keeps w* strictly inside the box whenever V^-1 d > 0 (asserted).
    A = rng.normal(size=(T, 3)); Vc = np.eye(T) + 0.3 * A @ A.T / 3
    M = np.ones(T); beta = rng.uniform(.4, .6, T); d = M - beta
    a = np.linalg.solve(Vc, d); q = d @ a
    assert (a > 0).all(), "test design needs V^-1 d > 0"
    n = .5 / (M.sum() * a.max() - .5 * q)
    assert n > 0
    w_cf = n * M.sum() * a / (1 + n * q)
    w, risk, _ = solve(M, beta, Vc, n)
    out["C1_interior"] = {"n": float(n), "inside_box": bool((w_cf > 0).all() and (w_cf < 1).all()),
                          "max_abs_w_diff": float(abs(w - w_cf).max()), "risk_rel_diff": float(abs(risk / (M.sum() ** 2 / (1 + n * q)) - 1))}
    # C3: two windows, correlated noise
    V2 = lambda r: np.array([[1., r], [r, 1.]])
    w_pos, _, _ = solve(np.array([1., 1.]), np.array([0., .95]), V2(.6), 2.)      # d2 = +0.05, positive corr
    w_neg, _, _ = solve(np.array([1., 1.]), np.array([0., 1.05]), V2(-.6), 2.)    # d2 = -0.05, negative corr
    w_neg0, _, _ = solve(np.array([1., 1.]), np.array([0., 1.05]), V2(0.), 2.)
    out["C3"] = {"d2=+0.05,rho=+0.6 -> w2": float(w_pos[1]), "d2=-0.05,rho=-0.6 -> w2": float(w_neg[1]),
                 "d2=-0.05,rho=0 -> w2": float(w_neg0[1])}
    # C4: equicorrelated direction
    rho, Tn = .4, 8
    Ve = (1 - rho) * np.eye(Tn) + rho * np.ones((Tn, Tn)); d = rng.normal(size=Tn)
    a = np.linalg.solve(Ve, d); c = rho / (1 + (Tn - 1) * rho); b = (d - c * d.sum()) / (1 - rho)
    out["C4_max_abs_diff"] = float(abs(a - b).max())
    return out


def main(cov_path=R / "reward_cov_d1x.json", out_path=R / "minimax_corr.json"):
    cov = json.load(open(cov_path))
    Vr = np.array(cov["V"]); T = len(Vr)
    V0, ev0 = with_tail_body_corr(Vr, 0.)
    Vm, evm = with_tail_body_corr(Vr, -.1)
    variants = {"E4diag": np.diag(np.r_[np.full(T - TAIL, .39 ** 2), np.full(TAIL, .63 ** 2)]),
                "diag_real": np.diag(np.diag(Vr)), "full_real": Vr,
                "HYP_tailbody_0": V0, "HYP_tailbody_-0.1": Vm}
    rows = []
    for rho_t, rho_b, ratio, n, s in itertools.product([.7, 1., 1.5], [.02, .05, .1], [.5, 1., 2.], [4, 16, 64], [.5, 1., 2.]):
        M = np.r_[np.ones(T - TAIL), np.full(TAIL, ratio)]
        beta = np.r_[np.full(T - TAIL, rho_b), np.full(TAIL, rho_t * ratio)]
        row = dict(rho_tail=rho_t, rho_body=rho_b, Mtail_over_Mbody=ratio, n=n, sd_scale=s)
        for k, V in variants.items():
            w, risk, kkt = solve(M, beta, s * s * V, n)
            row[k] = {"w_body": float(w[:T - TAIL].mean()), "w_tail": float(w[T - TAIL:].mean()), "risk": risk, "kkt": kkt}
        rows.append(row)
    summ = {}
    for k in variants:
        for rt in (.7, 1., 1.5):
            sel = [r[k] for r in rows if r["rho_tail"] == rt]
            summ[f"{k}|rho_tail={rt}"] = {"w_tail_min": min(x["w_tail"] for x in sel), "w_tail_median": float(np.median([x["w_tail"] for x in sel])),
                                          "w_tail_max": max(x["w_tail"] for x in sel),
                                          "w_body_median": float(np.median([x["w_body"] for x in sel]))}
    summ["max_kkt_violation"] = max(r[k]["kkt"] for r in rows for k in variants)
    summ["min_eig_HYP"] = {"tailbody_0": ev0, "tailbody_-0.1": evm}
    res = {"label": "Analytic model; V REAL-calibrated (D1-ext total reward covariance); HYP_* variants hypothetical",
           "checks": checks(Vr / Vr.diagonal().mean()), "summary": summ, "rows": rows}
    res["cov_file"] = Path(cov_path).name
    json.dump(res, open(out_path, "w"), indent=1)
    print(json.dumps({"checks": res["checks"], "summary": summ}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3]) if len(sys.argv) > 2 else main()
