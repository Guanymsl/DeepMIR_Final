"""Permutation control A6_perm (MATH_V3 sec. 7).

c^pi_ik = a_i + lam * l_{i, pi(k)},  l = DC(r)/sigma (rows and columns sum to 0), pi uniform.
(A) group-shared pi applied before the clip: every row keeps its multiset -> identical saturation, identical
    post-clip row means and the same multiset of post-clip column residuals as A6.
(A) pre-clip: E_pi[l_{i,pi(k)}] = 0 and Cov_pi = s_i s_j T/(T-1) (I - 11^T/T) structure.
(counterexample) post-clip: E_pi[clip(c^pi)]_ik = mean_k clip(c_ik) != a_i, so E_pi[gradient] != A3 gradient,
    and the expected per-second group sum is sum_i (mean_k clip(c_ik)) != 0.
"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _util import G, L, T, check, dc, save  # noqa: E402
from a8_theory import credits  # noqa: E402


def run(quick=False):
    res = {}
    rng = np.random.default_rng(0)
    r, a, a5, a6 = credits(5, lam=2.)
    ell = a6 - a[:, None]
    pi = rng.permutation(T)
    shared = a[:, None] + ell[:, pi]
    c6, cs = np.clip(a6, -L, L), np.clip(shared, -L, L)
    check(res, "shared_perm_same_row_multisets", np.allclose(np.sort(c6, 1), np.sort(cs, 1)))
    check(res, "shared_perm_same_saturation", (np.abs(a6) > L).mean() == (np.abs(shared) > L).mean())
    check(res, "shared_perm_same_post_clip_row_means", np.abs(c6.mean(1) - cs.mean(1)).max() < 1e-12)
    check(res, "shared_perm_column_residuals_permuted", np.allclose(np.sort(c6.sum(0)), np.sort(cs.sum(0))))
    check(res, "shared_perm_pre_clip_column_sums_zero", np.abs(shared.sum(0)).max() < 1e-12)
    indep = a[:, None] + np.stack([ell[i, rng.permutation(T)] for i in range(G)])
    check(res, "independent_perm_breaks_column_sums", np.abs(indep.sum(0)).max() > 1e-3,
          f"max |column sum| pre-clip = {np.abs(indep.sum(0)).max():.2f}")
    # first and second moments under a uniform permutation (exact by enumeration on a small T)
    Ts = 5
    x = rng.standard_normal((2, Ts))
    x -= x.mean(1, keepdims=True)
    P = np.array([x[:, list(p)] for p in itertools.permutations(range(Ts))])
    mean = P.mean(0)
    cov = np.einsum("nk,nl->kl", P[:, 0], P[:, 1]) / len(P)
    S = (x[0] * x[1]).mean()
    pred = S * Ts / (Ts - 1) * (np.eye(Ts) - np.ones((Ts, Ts)) / Ts)
    check(res, "perm_mean_zero", np.abs(mean).max() < 1e-12)
    check(res, "perm_cross_cov_formula", np.abs(cov - pred).max() < 1e-12, "Cov = S T/(T-1) (I - 11^T/T)")
    # counterexample: post-clip expectation
    phi = rng.standard_normal((G, T, 3))            # any per-second likelihood directions
    expected_credit = np.clip(a6, -L, L).mean(1)    # E_pi over a shared uniform pi of clip(c^pi)_ik, every k
    g_perm = np.einsum("i,ikd->d", expected_credit, phi)
    g_a3 = np.einsum("i,ikd->d", np.clip(a, -L, L), phi)
    gap = np.linalg.norm(g_perm - g_a3) / np.linalg.norm(g_a3)
    check(res, "post_clip_expected_gradient_differs", gap > 1e-3,
          f"|E g_perm - g_A3| / |g_A3| = {gap:.3f}; row-mean shift {np.abs(expected_credit - a).max():.3f}")
    check(res, "post_clip_expected_common_credit_nonzero", abs(expected_credit.sum()) > 1e-3,
          f"expected per-second group sum = {expected_credit.sum():+.3f} (A3: {a.sum():+.1e})")
    # Monte Carlo confirms the expectation formula
    draws = np.array([np.clip(a[:, None] + ell[:, rng.permutation(T)], -L, L) for _ in range(4000)])
    mc, se = draws.mean(0), draws.std(0).max() / np.sqrt(len(draws))
    err = np.abs(mc - expected_credit[:, None]).max()
    check(res, "mc_matches_row_mean_formula", err < 5 * se, f"max err {err:.3f}, 5 se = {5 * se:.3f}")
    res["example"] = {"a": a.tolist(), "post_clip_row_means": expected_credit.tolist(),
                      "saturation": float((np.abs(a6) > L).mean())}
    return res


if __name__ == "__main__":
    out = run()
    print(save("permutation", out))
    for k, v in out["checks"].items():
        print(("PASS " if v["ok"] else "FAIL ") + k, v["detail"] if v["detail"] is not None else "")
