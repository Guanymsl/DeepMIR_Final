"""Double centering as an orthogonal projection, and which compositions of A5/A6/A7/A8 hold (MATH_V3 sec. 1).

Sets (uniform mass, all valid): B = box |c| <= L; A_row = {row means = a}; A = A_row cap {column sums = 0}.
A5_pre = a 1^T + lam (r - R 1^T)/sigma, A6_pre = a 1^T + lam DC(r)/sigma. Implementation tie-in:
tnft.credit.credit_weights(method=clip_centered/double_centered, mapping=clip/projection).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _util import G, L, T, ROOT, H, check, dc, save  # noqa: E402
from a8_theory import a8_dual, credits  # noqa: E402


def operator_checks(res, Gn=G, Tn=T):
    tag = f"_{Gn}x{Tn}"
    K = np.kron(H(Tn), H(Gn))                     # vec (column-major) of H_G X H_T
    check(res, "symmetric" + tag, np.abs(K - K.T).max() < 1e-14)
    check(res, "idempotent" + tag, np.abs(K @ K - K).max() < 1e-12)
    rank = np.linalg.matrix_rank(K)
    check(res, "rank_(G-1)(T-1)" + tag, rank == (Gn - 1) * (Tn - 1), f"{rank} of {Gn * Tn}")
    ev = np.linalg.eigvalsh(K)
    check(res, "eigenvalues_0_1" + tag, np.all((np.abs(ev) < 1e-10) | (np.abs(ev - 1) < 1e-10)))
    # null space = {a 1^T + 1 b^T}, dimension G + T - 1
    basis = [np.outer(np.eye(Gn)[i], np.ones(Tn)).ravel(order="F") for i in range(Gn)]
    basis += [np.outer(np.ones(Gn), np.eye(Tn)[k]).ravel(order="F") for k in range(Tn)]
    Bm = np.array(basis).T
    check(res, "null_space_dim" + tag, np.linalg.matrix_rank(Bm) == Gn + Tn - 1 == Gn * Tn - rank)
    check(res, "null_space_killed" + tag, np.abs(K @ Bm).max() < 1e-12)


def decomposition_checks(res, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((G, T)) + np.linspace(0, -2, T)
    m = X.mean()
    al = X.mean(1) - m
    be = X.mean(0) - m
    parts = [m * np.ones((G, T)), np.outer(al, np.ones(T)), np.outer(np.ones(G), be), dc(X)]
    check(res, "four_way_sum", np.abs(sum(parts) - X).max() < 1e-12)
    gram = np.array([[np.sum(p * q) for q in parts] for p in parts])
    off = np.abs(gram - np.diag(np.diag(gram))).max()
    check(res, "four_way_orthogonal", off < 1e-10, f"max |<part_i, part_j>| = {off:.1e}")
    check(res, "pythagoras", abs(np.sum(X ** 2) - np.trace(gram)) < 1e-10)
    # least squares: additive fit m + alpha_i + beta_k is the LS fit; residual = DC(X)
    design = np.array([np.ones(G * T)] + [np.repeat(np.eye(G)[i], T) for i in range(G)]
                      + [np.tile(np.eye(T)[k], G) for k in range(T)]).T
    coef, *_ = np.linalg.lstsq(design, X.ravel(), rcond=None)
    resid = (X.ravel() - design @ coef).reshape(G, T)
    check(res, "least_squares_residual_is_DC", np.abs(resid - dc(X)).max() < 1e-10)
    # DC(X) = argmin_{Y in V} |Y - X|: random Y in V never closer
    worst = min(np.sum((dc(rng.standard_normal((G, T))) - X) ** 2) - np.sum((dc(X) - X) ** 2) for _ in range(200))
    check(res, "projection_optimal", worst > 0, f"min excess {worst:.3f}")
    # affine projection onto A (row means a, column sums 0), needs 1^T a = 0
    a = rng.standard_normal(G); a -= a.mean()
    P = a[:, None] + dc(X)
    inA = np.abs(P.mean(1) - a).max() < 1e-12 and np.abs(P.sum(0)).max() < 1e-12
    normal = X - P                                   # must be orthogonal to V = direction space of A
    ortho = max(abs(np.sum(normal * dc(rng.standard_normal((G, T))))) for _ in range(20))
    check(res, "affine_projection", inA and ortho < 1e-10)


def method_checks(res, quick=False):
    """A6_pre = P_A(A5_pre); what A6 removes; compositions that hold and that fail."""
    r, a, a5, a6 = credits(11, lam=1.)
    check(res, "A6_pre=P_A(A5_pre)", np.abs(a6 - (a[:, None] + dc(a5))).max() < 1e-12)
    local5 = a5 - a[:, None]
    profile = np.outer(np.ones(G), local5.mean(0))          # common temporal profile (column effect)
    check(res, "A5_local=profile+interaction", np.abs(local5 - profile - (a6 - a[:, None])).max() < 1e-12)
    e_prof, e_int = np.sum(profile ** 2), np.sum((a6 - a[:, None]) ** 2)
    res["energy_split_example"] = {"profile": e_prof, "interaction": e_int,
                                   "pythagoras_error": abs(np.sum(local5 ** 2) - e_prof - e_int)}
    # implementation correspondence
    try:
        sys.path.insert(0, str(ROOT))
        import torch
        from tnft.credit import credit_weights
        rt = torch.tensor(r)
        big = 1e6
        w5, _ = credit_weights(rt, method="clip_centered", adv_clip=big, mapping="clip")
        w6, _ = credit_weights(rt, method="double_centered", adv_clip=big, mapping="clip")
        sigma = r.mean(1).std() + 1e-4
        c5 = (w5.double().numpy() - .5) * 2 * big
        c6 = (w6.double().numpy() - .5) * 2 * big
        check(res, "tnft_A5_A6_match", np.abs(c5 - a5).max() < 1e-6 and np.abs(c6 - a6).max() < 1e-6,
              f"{np.abs(c5 - a5).max():.1e}, {np.abs(c6 - a6).max():.1e}")
        # A7 = P_{A_row cap B}(A5_pre): tnft global_preserving + projection, weights w = 1/2 + c/(2L)
        w7, _ = credit_weights(rt, method="global_preserving", adv_clip=L, mapping="projection")
        c7 = (w7.double().numpy() - .5) * 2 * L
        res["has_tnft"] = True
    except Exception as exc:                          # pragma: no cover
        res["has_tnft"] = repr(exc)
        c7 = None
    # compositions on draws that saturate
    stats = {"A6post_row_err": [], "A6post_col_err": [], "PBPA_vs_A8": [], "A8_of_A7_vs_A8": [],
             "A8_of_A6post_vs_A8": [], "A8_of_Arow_vs_A8": [], "A7_in_Arow_cap_B": []}
    n = 20 if quick else 100
    for s in range(n):
        r, a, a5, a6 = credits(100 + s, lam=2.)
        if np.abs(a6).max() <= L:
            continue
        a6p = np.clip(a6, -L, L)                      # A6 as trained: P_B(P_A(A5_pre))
        A8, *_ = a8_dual(a5, a)
        stats["A6post_row_err"].append(np.abs(a6p.mean(1) - a).max())
        stats["A6post_col_err"].append(np.abs(a6p.sum(0)).max())
        stats["PBPA_vs_A8"].append(np.abs(a6p - A8).max())
        a7 = row_box_projection(a5, a)
        stats["A7_in_Arow_cap_B"].append(np.abs(a7.mean(1) - a).max() + max(0, np.abs(a7).max() - L))
        stats["A8_of_A7_vs_A8"].append(np.abs(a8_dual(a7, a)[0] - A8).max())
        stats["A8_of_A6post_vs_A8"].append(np.abs(a8_dual(a6p, a)[0] - A8).max())
        Xr = a5 + np.random.default_rng(s).standard_normal((G, T))
        Xr_row = Xr - (Xr.mean(1) - a)[:, None]        # P_{A_row}(Xr)
        stats["A8_of_Arow_vs_A8"].append(np.abs(a8_dual(Xr_row, a)[0] - a8_dual(Xr, a)[0]).max())
    summary = {k: (float(np.max(v)) if v else None) for k, v in stats.items()}
    summary["draws"] = len(stats["PBPA_vs_A8"])
    res["compositions"] = summary
    check(res, "A6_post_clip_breaks_rows", summary["A6post_row_err"] > 1e-3)
    check(res, "A6_post_clip_breaks_columns", summary["A6post_col_err"] > 1e-3)
    check(res, "P_B_P_A_neq_A8", summary["PBPA_vs_A8"] > 1e-3)
    check(res, "A7_feasible_for_A_row_cap_B", summary["A7_in_Arow_cap_B"] < 1e-9)
    check(res, "P_AcapB_of_A7_neq_A8", summary["A8_of_A7_vs_A8"] > 1e-3, "nested non-affine set: no composition")
    check(res, "P_AcapB_of_A6post_neq_A8", summary["A8_of_A6post_vs_A8"] > 1e-3)
    check(res, "P_AcapB_of_P_Arow_eq_A8", summary["A8_of_Arow_vs_A8"] < 1e-8, "affine superset: composition holds")
    if c7 is not None:
        r, a, a5, a6 = credits(11, lam=1.)
        check(res, "tnft_A7_equals_row_box_projection",
              np.abs(c7 - row_box_projection(a5, a)).max() < 1e-6, f"{np.abs(c7 - row_box_projection(a5, a)).max():.1e}")


def row_box_projection(X, a, bound=L):
    """P_{A_row cap B}: per row, clip(x - tau_i) with row mean a_i (uniform mass)."""
    from a8_theory import _root
    tau = _root(X, X.shape[1] * a, bound)
    return np.clip(X - tau[:, None], -bound, bound)


def run(quick=False):
    res = {}
    operator_checks(res)
    operator_checks(res, Gn=3, Tn=5)
    decomposition_checks(res)
    method_checks(res, quick=quick)
    return res


if __name__ == "__main__":
    out = run()
    print(save("dc_projection", out))
    for k, v in out["checks"].items():
        print(("PASS " if v["ok"] else "FAIL ") + k, v["detail"] if v["detail"] is not None else "")
    print(out["compositions"])
