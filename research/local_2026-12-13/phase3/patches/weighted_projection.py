"""Phase III candidate (local research 2026-12-13): q-weighted double centring. NOT applied anywhere.

Standalone module: the block between the "P3 weighted" markers is what weighted_projection.diff appends
to the end of tnft/credit.py (the vendor copy credit_codex_worktree.py); no existing branch changes.
The header below only provides the names the block uses from that file.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor"))
from credit_codex_worktree import _monotone_root, normalized_mass  # noqa: E402

# >>> P3 weighted
# Phase III candidate: mass-weighted double centring for heterogeneous temporal mass and masks.
# Constraint set for local credit l [G,T] with q = normalized_mass(mask, mass):
#     row    sum_t q_it l_it = 0  (each clip's mean credit stays its global advantage)
#     column sum_i q_it l_it = 0  (no position-common gradient: sample i's bin t enters the
#                                  frame-averaged loss with weight q_it)
# With q_it = q_t on the support this is ordinary double centring (column- then row-centring).

WPROJ_REFINE = 2           # least-squares refinement passes of the direct solve
WBOX_TOL = 1e-10           # box projection: max row / column violation at convergence
WBOX_MAX_ITER = 2000


def _wq(q):
    q = q.double()
    if (q < 0).any() or not (q > 0).any(-1).all():
        raise ValueError("Each sample needs positive valid temporal mass")
    return q / q.sum(-1, keepdim=True)


def credit_residuals(credit, q, target=None):
    """Largest violations (row, column) of credit [G,T] against row targets (default 0):
    max_i |sum_t q_it c_it - target_i| and max_t |sum_i q_it (c_it - target_i)|, on the support."""
    q = _wq(q).to(credit.device)
    t = credit.new_zeros(credit.shape[0]).double() if target is None else target.double()
    dev = torch.where(q > 0, credit.double() - t[:, None], 0)
    return float((q * dev).sum(-1).abs().max()), float((q * dev).sum(0).abs().max())


@torch.no_grad()
def weighted_projection(local, q, return_shifts=False):
    """Exact minimiser of sum_it q_it (l_it - local_it)^2 over l with zero q-weighted row means and
    zero q-weighted column sums. KKT: l = local - mu_i - nu_t on the support (q > 0), 0 elsewhere,
    where (mu, nu) solve the bipartite system
        mu_i + sum_t q_it nu_t = sum_t q_it local_it,   sum_i q_it mu_i + D_t nu_t = sum_i q_it local_it,
    D_t = sum_i q_it, over bins with D_t > 0 (bins without mass are dropped). Its matrix is singular
    only along the gauge (mu + c, nu - c) of each connected component of the support graph, and the
    right side is always consistent (both blocks sum to sum_it q_it local_it per component), so the
    minimum-norm least-squares solution (gelsd, fp64, CPU) gives the unique l. A bin with one valid
    sample gets l = 0 there. Returns l in local's dtype/device (and mu, nu if asked).
    """
    q = _wq(q).cpu()
    support = q > 0
    x = torch.where(support, local.double().cpu(), 0)
    G, T = x.shape
    keep = support.any(0)
    Qk = q[:, keep]
    n = G + Qk.shape[1]
    K = torch.zeros(n, n, dtype=torch.float64)
    K[:G, :G] = torch.eye(G, dtype=torch.float64)
    K[:G, G:], K[G:, :G] = Qk, Qk.T
    K[G:, G:] = torch.diag(Qk.sum(0))
    mu, nu = x.new_zeros(G), x.new_zeros(T)
    out = x
    for _ in range(1 + WPROJ_REFINE):
        rhs = torch.cat([(q * out).sum(-1), (q * out).sum(0)[keep]])
        sol = torch.linalg.lstsq(K, rhs[:, None], driver="gelsd").solution[:, 0]
        step_nu = x.new_zeros(T)
        step_nu[keep] = sol[G:]
        mu, nu = mu + sol[:G], nu + step_nu
        out = torch.where(support, x - mu[:, None] - nu, 0)
    out = out.to(device=local.device, dtype=local.dtype)
    return (out, mu, nu) if return_shifts else out


@torch.no_grad()
def weighted_projection_alternating(local, q, tol=1e-13, max_iter=20000):
    """Same minimiser by von Neumann alternating projections: column-centring (subtract
    sum_i q_it l_it / D_t) and row-centring (subtract sum_t q_it l_it) are both orthogonal
    projections for <x, y>_q = sum q x y, so the iterates converge to the projection onto the
    intersection. Stops when the column violation (rows are exact after each pass) is <= tol.
    Returns (l, iterations)."""
    q = _wq(q).to(local.device)
    support = q > 0
    D = q.sum(0)
    keep = D > 0
    x = torch.where(support, local.double(), 0)
    it = 0
    for it in range(1, max_iter + 1):
        x = torch.where(support, x - torch.where(keep, (q * x).sum(0) / D.clamp_min(1e-300), 0), 0)
        x = torch.where(support, x - (q * x).sum(-1, keepdim=True), 0)
        if float((q * x).sum(0).abs().max()) <= tol:
            break
    return x.to(local.dtype), it


@torch.no_grad()
def weighted_box_projection(credit, target, q, bound, tol=WBOX_TOL, max_iter=WBOX_MAX_ITER):
    """Box version for the combined credit c = a_i + lambda l (A8 with q-weighted columns):
        min sum q (c - credit)^2,  |c| <= bound,  sum_t q_it c_it = target_i,
        sum_i q_it (c_it - target_i) = 0  (the local part keeps zero q-weighted column sums).
    KKT: c = clip(credit - mu_i - nu_t, -bound, bound); block coordinate ascent on the dual with the
    exact 1-D roots of _monotone_root (rows, then columns), as joint_projection. c_it = target_i
    (lambda = 0) satisfies every constraint and lies strictly inside the box when all
    |target_i| < bound, so no balance or Gale-Hoffman test is needed (both constraint families sum
    to sum_i target_i, whatever the masks or masses). With row-independent raw mass and equal row
    totals the problem equals joint_projection's (objective up to the factor M, column sums scaled
    by m_t / M). Returns (C or None, info); None when some |target_i| >= bound or not converged.
    """
    q = _wq(q).to(credit.device)
    support = q > 0
    has = support.any(0)
    x = torch.where(support, credit.double(), 0)
    t = target.double().to(credit.device)
    info = {"converged": False, "iterations": 0, "residual": float("nan"), "reason": ""}
    if not torch.isfinite(x).all() or not torch.isfinite(t).all():
        raise ValueError("Nonfinite projection input")
    if (t.abs() >= bound * (1 - 1e-9)).any():
        info["reason"] = "target_outside_box"
        return None, info
    column_target = (q * t[:, None]).sum(0)
    C = torch.where(support, x.clamp(-bound, bound), 0)
    res, it = max(credit_residuals(C, q, t)), 0
    if res > tol:
        nu = x.new_zeros(x.shape[1])
        for it in range(1, max_iter + 1):
            mu = _monotone_root(x - nu, q, t, bound)
            nu = torch.where(has, _monotone_root((x - mu[:, None]).T, q.T, column_target, bound), 0)
            C = torch.where(support, (x - mu[:, None] - nu).clamp(-bound, bound), 0)
            res = max(credit_residuals(C, q, t))
            if res <= tol:
                break
    info.update(converged=res <= tol, iterations=it, residual=res)
    if res > tol:
        info["reason"] = "unconverged"
        return None, info
    return C, info


@torch.no_grad()
def credit_weights_weighted(rewards, mask=None, mass=None, method="double_centered", strength=1.,
                            adv_clip=5., mapping="clip", normalization="global", solver="direct",
                            on_infeasible="fallback"):
    """credit_weights(method="double_centered") with the column step replaced by the exact
    q-weighted projection, so both zero-sum constraints hold for any masks and temporal masses.
    Equal to credit_weights where q_it = q_t on the support (full masks with a shared mass).

    normalization: "global" (credit / (s + 1e-4)); "position" (PN: credit * (s + 1e-4) /
    (sigma_t + 1e-4) with the mass-weighted per-position std sigma_t^2 = sum_i q_it (r_it - rbar_t)^2 /
    D_t, rbar_t = sum_i q_it r_it / D_t, then projected again); "position_shape" (PNstable with
    mass-weighted variance, the projection in place of mean(0) + row-centring, RMS kept).
    mapping: "clip" (w = clamp(1/2 + a / (2L), 0, 1)) or "box" (weighted_box_projection, then the
    clip formula; on_infeasible = "fallback" -> clip mapping when some |a_i| >= L or no
    convergence, "clip_target" -> project onto targets clipped to +-(1 - 1e-6) L). stats carry the
    row/column residuals of the local credit before mapping and of the mapped credit
    c = (w - 1/2) 2L against a_i after mapping.
    """
    if method != "double_centered":
        raise ValueError("credit_weights_weighted implements method='double_centered' only")
    if normalization not in ("global", "position", "position_shape"):
        raise ValueError(normalization)
    if mapping not in ("clip", "box") or on_infeasible not in ("fallback", "clip_target"):
        raise ValueError("mapping must be clip/box and on_infeasible fallback/clip_target")
    if rewards.ndim != 2 or rewards.shape[0] < 2 or adv_clip <= 0:
        raise ValueError("Expected [group>=2, temporal bins] and positive adv_clip")
    mask = torch.ones_like(rewards, dtype=torch.bool) if mask is None else mask.bool()
    if not torch.isfinite(rewards[mask]).all():
        raise ValueError("Nonfinite valid rewards")
    if solver == "direct":
        project = weighted_projection
    elif solver == "alternating":
        project = lambda v, m: weighted_projection_alternating(v, m)[0]  # noqa: E731
    else:
        raise ValueError(solver)
    L = float(adv_clip)
    q = normalized_mass(mask, mass).to(rewards.device)
    r = torch.where(mask, rewards.double(), 0)
    R = (q * r).sum(-1)
    denom = R.std(unbiased=False) + 1e-4
    ag = (R - R.mean()) / denom
    wg = (0.5 + ag.clamp(-L, L) / (2 * L)).clamp(0, 1)
    local = project((r - R[:, None]) / denom, q)
    if normalization != "global":
        D = q.sum(0)
        rbar = (q * r).sum(0) / D.clamp_min(1e-300)
        var = torch.where(D > 0, (q * (r - rbar).square()).sum(0) / D.clamp_min(1e-300), 0)
        if normalization == "position":
            local = project(local * denom / (var.sqrt() + 1e-4), q)
        else:
            keep = (D > 0).double()
            ones = torch.ones(1, 1, 5, dtype=var.dtype, device=var.device)
            conv = lambda v: torch.nn.functional.conv1d(v[None, None], ones, padding=2)[0, 0]  # noqa: E731
            smooth = conv(var * keep) / conv(keep).clamp_min(1e-300)
            floor = 0.25 * var[D > 0].mean()
            shaped = project(local / torch.maximum(smooth, floor).clamp_min(1e-24).sqrt(), q)
            size = (q * local.square()).sum(-1).mean().sqrt()
            local = shaped * size / (q * shaped.square()).sum(-1).mean().sqrt().clamp_min(1e-30)
    w, stats = map_weighted_credit(ag, wg, local, q, mask, strength, L, mapping, on_infeasible)
    stats.update(global_reward=R)
    return w.to(rewards.dtype), stats


def map_weighted_credit(ag, wg, local, q, mask, strength, L, mapping="clip", on_infeasible="fallback"):
    """Shared tail of the weighted credit functions: a = ag + strength * local, then the "clip" or
    "box" mapping, and residual stats (local before mapping; mapped credit c = (w - 1/2) 2L vs a_i)."""
    support = q > 0
    local = torch.where(support, local, 0)
    local_row, local_col = credit_residuals(local, q)
    a = ag[:, None] + strength * local
    candidate = .5 + a / (2 * L)
    info, fallback = {}, False
    if mapping == "box":
        target = ag if on_infeasible == "fallback" else ag.clamp(-L * (1 - 1e-6), L * (1 - 1e-6))
        C, info = weighted_box_projection(a, target, q, L)
        fallback = C is None
        w = candidate.clamp(0, 1) if fallback else torch.where(support, (.5 + C / (2 * L)).clamp(0, 1), 0)
    else:
        w = candidate.clamp(0, 1)
    w = torch.where(mask, w, 0)
    c = (w - .5) * 2 * L
    mapped_row, mapped_col = credit_residuals(c, q, ag)
    n = support.sum()
    return w, {"global_advantage": ag, "local_advantage": local, "combined_credit": a, "global_weight": wg, "q": q,
               "preservation_error": ((w * q).sum(-1) - wg).abs(),
               "saturation_ratio": (((w <= 1e-6) | (w >= 1 - 1e-6)) & support).sum() / n,
               "presaturation": ((a.abs() > L) & support).sum() / n,
               "target_outside_box": int((ag.abs() >= L).sum()),
               "local_row_residual": local_row, "local_column_residual": local_col,
               "mapped_row_residual": mapped_row, "mapped_column_residual": mapped_col,
               "mapped_column_residual_unweighted": float(torch.where(support, c - ag[:, None], 0).sum(0).abs().max()),
               "box_fallback": fallback, "box_info": info}
# <<< P3 weighted
