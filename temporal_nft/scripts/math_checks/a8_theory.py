"""A8 = Euclidean projection onto {|c| <= L, row means = a, column sums = 0} (MATH_V3 sec. 2).

Independent numpy implementation (dual block-coordinate ascent with bisection, and Dykstra), a KKT
certificate by linear programming, and the infeasibility / stability counterexamples. Cross-checks
tnft.credit.joint_projection (the a8-joint-projection session's code) when it is importable.
Uniform mass, all bins valid unless stated (the formal setting).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _util import G, L, T, ROOT, check, dc, save  # noqa: E402


def _root(y, target, bound, iters=200):
    """Rowwise s with sum_k clip(y_k - s, +-bound) = target (nonincreasing in s); bisection."""
    lo = y.min(1) - bound - 1.0
    hi = y.max(1) + bound + 1.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        f = np.clip(y - mid[:, None], -bound, bound).sum(1)
        lo = np.where(f > target, mid, lo)
        hi = np.where(f > target, hi, mid)
    return (lo + hi) / 2


def a8_dual(X, a, bound=L, tol=1e-11, max_iter=5000):
    """Block-coordinate ascent on the concave dual. Returns C, mu, nu, history of max violation."""
    Gn, Tn = X.shape
    if np.abs(a).max() >= bound:
        raise ValueError("infeasible or no interior point: max|a_i| >= bound")
    nu = np.zeros(Tn)
    hist = []
    for it in range(max_iter):
        mu = _root(X - nu[None], Tn * a, bound)
        nu = _root((X - mu[:, None]).T, np.zeros(Tn), bound)
        C = np.clip(X - mu[:, None] - nu[None], -bound, bound)
        viol = max(np.abs(C.mean(1) - a).max(), np.abs(C.sum(0)).max())
        hist.append(viol)
        if viol < tol:
            break
    return C, mu, nu, hist


def dual_value(X, a, mu, nu, bound=L):
    C = np.clip(X - mu[:, None] - nu[None], -bound, bound)
    return (.5 * (C - X) ** 2 + (mu[:, None] + nu[None]) * C).sum() - X.shape[1] * (mu * a).sum()


def dykstra(X, a, bound=L, iters=20000, tol=1e-11):
    """Dykstra between S1 = {row sums = T a} cap box and S2 = {col sums = 0} cap box."""
    Tn = X.shape[1]
    Y, P, Q = X.copy(), np.zeros_like(X), np.zeros_like(X)
    for it in range(iters):
        Z = Y + P
        mu = _root(Z, Tn * a, bound, 100)
        Yh = np.clip(Z - mu[:, None], -bound, bound)
        P = Z - Yh
        W = Yh + Q
        nu = _root(W.T, np.zeros(Tn), bound, 100)
        Ynew = np.clip(W - nu[None], -bound, bound)
        Q = W - Ynew
        step = np.abs(Ynew - Y).max()
        Y = Ynew
        viol = max(np.abs(Y.mean(1) - a).max(), np.abs(Y.sum(0)).max())
        # an iterate can be feasible before it is optimal: also require the iterates to have settled
        if viol < tol and step < tol and it > 0:
            break
    return Y, it


def kkt_certificate(X, C, a, bound=L, tol=1e-7):
    """LP: exist mu, nu with c = x - mu_i - nu_k on free entries, x - mu - nu >= L on c = L, <= -L on c = -L.
    Together with primal feasibility this certifies optimality (KKT is sufficient for convex QPs)."""
    Gn, Tn = X.shape
    A_eq, b_eq, A_ub, b_ub = [], [], [], []
    for i in range(Gn):
        for k in range(Tn):
            row = np.zeros(Gn + Tn)
            row[i] = 1.
            row[Gn + k] = 1.
            if C[i, k] >= bound - tol:
                A_ub.append(row); b_ub.append(X[i, k] - bound)        # mu+nu <= x - L
            elif C[i, k] <= -bound + tol:
                A_ub.append(-row); b_ub.append(-(X[i, k] + bound))    # mu+nu >= x + L
            else:
                A_eq.append(row); b_eq.append(X[i, k] - C[i, k])
    gauge = np.zeros(Gn + Tn)
    gauge[Gn] = 1.
    A_eq.append(gauge); b_eq.append(0.)
    res = linprog(np.zeros(Gn + Tn), A_ub=np.array(A_ub) if A_ub else None, b_ub=np.array(b_ub) if b_ub else None,
                  A_eq=np.array(A_eq), b_eq=np.array(b_eq) + 0, bounds=[(None, None)] * (Gn + Tn),
                  method="highs")
    primal = np.abs(C.mean(1) - a).max() < 1e-8 and np.abs(C.sum(0)).max() < 1e-8 and np.abs(C).max() <= bound + 1e-12
    return bool(res.status == 0 and primal)


def credits(seed, lam=1.0, Gn=G, Tn=T, trend=3.0, spread=1.0, level=.2):
    """Synthetic per-second rewards with a shared declining ending (saturating, like A5's clip end)."""
    rng = np.random.default_rng(seed)
    r = level * rng.standard_normal((Gn, 1)) + spread * rng.standard_normal((Gn, Tn))
    r += np.linspace(0, -trend, Tn) * rng.uniform(.5, 1.5, (Gn, 1))
    R = r.mean(1)
    sigma = R.std() + 1e-4
    a = (R - R.mean()) / sigma
    a5 = a[:, None] + lam * (r - R[:, None]) / sigma
    a6 = a[:, None] + lam * dc(r) / sigma
    return r, a, a5, a6


def tnft_joint():
    try:
        sys.path.insert(0, str(ROOT))
        import torch
        from tnft.credit import joint_projection
        return torch, joint_projection
    except Exception:
        return None, None


def run(quick=False):
    res = {}
    n = 30 if quick else 200
    rng = np.random.default_rng(1)
    agree_dual_dyk, agree_tnft, kkt_ok, strong, equiv, idem, perm, sat_draws = [], [], [], [], [], [], [], 0
    iters = []
    torch, jp = tnft_joint()
    for s in range(n):
        r, a, a5, a6 = credits(s, lam=rng.choice([1., 2., 3.]))
        C, mu, nu, hist = a8_dual(a5, a)
        iters.append(len(hist))
        sat_draws += np.abs(a6).max() > L
        Cd, _ = dykstra(a5, a, iters=4000 if quick else 20000)
        agree_dual_dyk.append(np.abs(C - Cd).max())
        if jp is not None:
            Ct, info = jp(torch.tensor(a5), torch.tensor(a), torch.ones(G, T, dtype=torch.float64), L)
            agree_tnft.append(np.abs(C - Ct.numpy()).max() if Ct is not None else np.inf)
        if s < (8 if quick else 40):
            kkt_ok.append(kkt_certificate(a5, C, a))
        strong.append(abs(dual_value(a5, a, mu, nu) - .5 * ((C - a5) ** 2).sum()))
        C6, *_ = a8_dual(a6, a)
        equiv.append(np.abs(C - C6).max())
        Ci, *_ = a8_dual(C, a)
        idem.append(np.abs(Ci - C).max())
        p, q = rng.permutation(G), rng.permutation(T)
        Cp, *_ = a8_dual(a5[p][:, q], a[p])
        perm.append(np.abs(Cp - C[p][:, q]).max())
    res["draws"] = n
    res["draws_with_saturation"] = int(sat_draws)
    res["iterations_median"] = float(np.median(iters))
    res["iterations_max"] = int(np.max(iters))
    check(res, "dual_equals_dykstra", max(agree_dual_dyk) < 1e-8, f"{max(agree_dual_dyk):.1e}")
    if agree_tnft:
        check(res, "matches_tnft_joint_projection", max(agree_tnft) < 1e-8,
              f"{max(agree_tnft):.1e} (working-tree tnft/credit.py)")
    check(res, "kkt_certificate_lp", all(kkt_ok), f"{sum(kkt_ok)}/{len(kkt_ok)}")
    check(res, "strong_duality", max(strong) < 1e-7, f"{max(strong):.1e}")
    check(res, "A8(A5)=A8(A6)", max(equiv) < 1e-8, f"{max(equiv):.1e}")
    check(res, "idempotent", max(idem) < 1e-9, f"{max(idem):.1e}")
    check(res, "permutation_equivariant", max(perm) < 1e-8, f"{max(perm):.1e}")
    # lambda = 0: A8 = a 1^T (A3); no saturation: A8 = A6 (pre-clip)
    r, a, a5, a6 = credits(3, lam=0.)
    C0, *_ = a8_dual(a5, a)
    check(res, "lambda0_is_A3", np.abs(C0 - a[:, None]).max() < 1e-10)
    r, a, a5, a6 = credits(4, lam=.2, trend=.3)
    C, *_ = a8_dual(a5, a)
    check(res, "unsaturated_is_A6", np.abs(a6).max() < L and np.abs(C - a6).max() < 1e-9)
    # dual ascent is monotone (exact block maximisation)
    r, a, a5, a6 = credits(7, lam=3.)
    nu = np.zeros(T)
    vals = []
    for _ in range(30):
        mu = _root(a5 - nu[None], T * a, L)
        vals.append(dual_value(a5, a, mu, nu))
        nu = _root((a5 - mu[:, None]).T, np.zeros(T), L)
        vals.append(dual_value(a5, a, mu, nu))
    check(res, "dual_monotone", all(np.diff(vals) > -1e-9), f"first {vals[0]:.4f} last {vals[-1]:.4f}")
    _, _, _, hist = a8_dual(a5, a)
    res["violation_history_seed7"] = hist[:60]
    infeasibility(res)
    stability(res)
    return res


def infeasibility(res):
    """Masks, unequal lengths, clipped/batch-normalised advantages: when the constraint set is empty."""
    ex = {}
    # (1) unequal valid lengths: summing rows weighted by M_i gives sum_i M_i a_i = 0, false in general
    M = np.array([30, 30, 20, 25])
    a = np.array([1., -.5, .3, -.8])
    ex["unequal_lengths"] = {"M": M.tolist(), "a": a.tolist(), "sum_M_a": float(M @ a),
                             "feasible": bool(abs(M @ a) < 1e-12)}
    # (2) balanced but disconnected support: samples {1,2} valid on bins {1,2}, sample 3 on bins {3,4}
    mask = np.zeros((3, 4), bool)
    mask[:2, :2] = True
    mask[2, 2:] = True
    a = np.array([2., 2., -4.])
    # column sums 0 on bins 1,2 force rows 1+2 to sum to 0, but they must sum to 2*(2+2) = 8
    ex["disconnected_mask"] = {"mask": mask.astype(int).tolist(), "a": a.tolist(), "sum_a": 0.0,
                               "rows12_required_total": 8.0, "rows12_total_forced_by_columns": 0.0,
                               "feasible": False}
    # LP confirms
    A_eq, b_eq = [], []
    idx = {(i, k): j for j, (i, k) in enumerate(zip(*np.nonzero(mask)))}
    for i in range(3):
        row = np.zeros(len(idx))
        for k in range(4):
            if mask[i, k]:
                row[idx[i, k]] = 1 / mask[i].sum()
        A_eq.append(row); b_eq.append(a[i])
    for k in range(4):
        row = np.zeros(len(idx))
        for i in range(3):
            if mask[i, k]:
                row[idx[i, k]] = 1
        A_eq.append(row); b_eq.append(0.)
    lp = linprog(np.zeros(len(idx)), A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=[(-L, L)] * len(idx),
                 method="highs")
    check(res, "disconnected_mask_infeasible_lp", lp.status == 2, lp.message)
    # (3) full mask: feasible iff max|a_i| <= L (row mean of entries in [-L, L] lies in [-L, L]; a 1^T works)
    a = np.array([5.2, -1.7, -1.7, -1.8])
    ex["advantage_above_bound"] = {"a": a.tolist(), "feasible": False}
    # alternative: column target = sum_i clip(a_i) (A3's own common credit), row target clip(a_i)
    ac = np.clip(a, -L, L)
    X = ac[:, None] + np.random.default_rng(0).standard_normal((4, T))
    lp2 = _lp_project_feasible(ac, col_target=ac.sum())
    check(res, "alternative_A3_matched_column_target_feasible", lp2, "row = clip(a), column sum = sum clip(a)")
    res["infeasibility"] = ex


def _lp_project_feasible(row_mean, col_target, Tn=T):
    Gn = len(row_mean)
    A_eq, b_eq = [], []
    for i in range(Gn):
        r = np.zeros(Gn * Tn); r[i * Tn:(i + 1) * Tn] = 1 / Tn
        A_eq.append(r); b_eq.append(row_mean[i])
    for k in range(Tn):
        r = np.zeros(Gn * Tn); r[k::Tn] = 1
        A_eq.append(r); b_eq.append(col_target)
    lp = linprog(np.zeros(Gn * Tn), A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=[(-L, L)] * (Gn * Tn),
                 method="highs")
    return lp.status == 0


def stability(res):
    """Zero-sum credit is not zero-sum gradient; A8 does not imply stability (class C counterexample)."""
    rng = np.random.default_rng(0)
    # per-sample regression directions differ: sum_i c_i e_i != 0 although sum_i c_i = 0
    c = np.array([1.5, -.5, -.5, -.5])
    e = rng.standard_normal((4, 8))
    g = c @ e
    check(res, "zero_sum_credit_nonzero_gradient", abs(c.sum()) < 1e-12 and np.linalg.norm(g) > .1,
          f"|sum c| = {abs(c.sum()):.0e}, |g| = {np.linalg.norm(g):.2f}")
    # common-mode part cancels exactly: e_i = ebar + e~_i => sum_i c_i e_i = sum_i c_i e~_i
    ebar = rng.standard_normal(8)
    check(res, "common_error_cancels", np.allclose(c @ (e + ebar), c @ e))
    # linear model with sample-specific Jacobians: dv = -eta sum_i c_i J_i^T (J_i v - u_i);
    # with a persistent credit sign the update matrix sum_i c_i J_i^T J_i is indefinite -> a growing mode
    J = [rng.standard_normal((6, 4)) for _ in range(2)]
    Mx = 1.0 * J[0].T @ J[0] - 1.0 * J[1].T @ J[1]       # credits (+1, -1): zero-sum
    eig = np.linalg.eigvalsh(Mx)
    eta = .05
    rho = np.abs(np.linalg.eigvals(np.eye(4) - eta * Mx)).max()
    check(res, "zero_sum_can_be_unstable", eig.min() < 0 and rho > 1, f"eigs {eig.round(2).tolist()}, rho {rho:.3f}")
    res["stability_counterexample"] = {"eigs": eig.tolist(), "rho": rho}


if __name__ == "__main__":
    out = run()
    print(save("a8_theory", out))
    for k, v in out["checks"].items():
        print(("PASS " if v["ok"] else "FAIL ") + k, v["detail"] if v["detail"] is not None else "")
    print("draws", out["draws"], "with saturation", out["draws_with_saturation"], "iters median",
          out["iterations_median"], "max", out["iterations_max"])
