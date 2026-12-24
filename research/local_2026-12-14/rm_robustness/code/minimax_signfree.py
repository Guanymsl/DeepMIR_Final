"""C5 for RB3-V: is the [0,1] restriction of the aggregation weights without loss under correlated noise?
Sign-free worst-case risk R~(w) = (sum_k phi_k(w_k))^2 + w'Vw/n,  phi_k(x) = |1-x| M_k + |x| beta_k  (convex on R^T).
Exact certificate (RB3V_CORRELATED_MINIMAX.md, Prop. RB3-V(e)): the box optimum w_b (with B = sum phi(w_b)) also minimises
R~ iff  (V w_b)_k <= n B (M_k + beta_k) for every k with w_b,k = 0  and  (V w_b)_k >= -n B (M_k + beta_k) for every k with
w_b,k = 1  (interior coordinates already satisfy stationarity).  Diagonal V always passes; a 2-window toy shows a failure,
confirmed by an SLSQP solve of the sign-free problem.  Grid = the 243 configs, V variants as in minimax_corr.py.
usage: python minimax_signfree.py [COV.json OUT.json]"""
import itertools, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from minimax_corr import solve, TAIL, with_tail_body_corr

R = Path(__file__).resolve().parents[1] / "results"


def certificate(M, beta, V, n, w):
    B = np.sum((1 - w) * M + w * beta)
    Vw, cap = V @ w, n * B * (M + beta)
    lo, hi = w < 1e-7, w > 1 - 1e-7
    slack = np.r_[cap[lo] - Vw[lo], Vw[hi] + cap[hi]]           # >= 0 needed
    rel = slack / np.r_[cap[lo], cap[hi]]                         # per-constraint relative margin (review RB3V F1)
    return (float(slack.min()), float(rel.min())) if len(slack) else (np.inf, np.inf)


def signfree_slsqp(M, beta, V, n, w0):
    T = len(M)
    f = lambda x: (x[T:2 * T] @ M + x[2 * T:] @ beta) ** 2 + x[:T] @ V @ x[:T] / n
    I, Z = np.eye(T), np.zeros((T, T))
    A = np.block([[I, Z, I], [-I, Z, I], [I, I, Z], [-I, I, Z]]); c = np.r_[np.zeros(2 * T), -np.ones(T), np.ones(T)]
    r = minimize(f, np.r_[w0, abs(1 - w0), abs(w0)], constraints=[{"type": "ineq", "fun": lambda x: A @ x + c}],
                 method="SLSQP", options={"ftol": 1e-14, "maxiter": 3000})
    return r.x[:T], float(r.fun)


def main(cov_path=R / "reward_cov_d1x.json", out_path=R / "minimax_signfree.json"):
    Vr = np.array(json.load(open(cov_path))["V"]); T = len(Vr)
    variants = {"diag_real": np.diag(np.diag(Vr)), "full_real": Vr, "HYP_tailbody_-0.1": with_tail_body_corr(Vr, -.1)[0]}
    out = {k: {"configs": 0, "fail": 0, "min_rel_slack_per_constraint": np.inf} for k in variants}
    r0b = {k: {"max_rel_excess_risk_R0body_rho_tail_1.5": 0.0} for k in variants}
    for rho_t, rho_b, ratio, n, s in itertools.product([.7, 1., 1.5], [.02, .05, .1], [.5, 1., 2.], [4, 16, 64], [.5, 1., 2.]):
        M = np.r_[np.ones(T - TAIL), np.full(TAIL, ratio)]
        beta = np.r_[np.full(T - TAIL, rho_b), np.full(TAIL, rho_t * ratio)]
        for k, V in variants.items():
            w, risk, _ = solve(M, beta, s * s * V, n)
            sl, rel = certificate(M, beta, s * s * V, n, w)
            o = out[k]; o["configs"] += 1; o["fail"] += int(rel < -1e-9)
            o["min_rel_slack_per_constraint"] = min(o["min_rel_slack_per_constraint"], rel)
            if rho_t == 1.5:   # R0-body weights (body 1, tail 0) against the box optimum
                wr = np.r_[np.ones(T - TAIL), np.zeros(TAIL)]
                rr = (M.sum() - wr @ (M - beta)) ** 2 + wr @ (s * s * V) @ wr / n
                r0b[k]["max_rel_excess_risk_R0body_rho_tail_1.5"] = max(r0b[k]["max_rel_excess_risk_R0body_rho_tail_1.5"], rr / risk - 1)
    M = np.array([1., 0.]); beta = np.array([0., .05]); V = np.array([[1., .95], [.95, 1.]])
    wb, rb, _ = solve(M, beta, V, 1.)
    ws, rs = signfree_slsqp(M, beta, V, 1., wb)
    toy = {"w_box": wb.round(4).tolist(), "risk_box": rb, "certificate_slack": certificate(M, beta, V, 1., wb)[0],
           "w_signfree_slsqp": ws.round(4).tolist(), "risk_signfree_slsqp": rs}
    res = {"label": "Analytic model, REAL-calibrated V; exact box-optimality certificate", "cov_file": Path(cov_path).name,
           "grid": out, "r0_body": r0b, "toy_counterexample": toy}
    json.dump(res, open(out_path, "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:3]) if len(sys.argv) > 2 else main()
