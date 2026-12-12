"""Batch-wide normalisation x temporal credit (MATH_V3 sec. 8), Rubric definition (paper A.5 eq. 7):
    a_bi = (R_bi - Rbar_b) / (sigma_raw + 1e-4),  sigma_raw = population std of all B*G raw clip rewards,
shared by the global and the local credit, prompts centred separately; comparison: sigma_cent (pooled
within-prompt std), per-group std (current trainer) and a lagged running std (EMA of past within-group variances).

Theory checks (A) on random data, the zero-sum box projection P_S (B) and an offline recompute on real per-second
reward matrices from the 2560-sample training logs (E; pseudo-batches of 8 consecutive updates = 8 prompts).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _util import G, L, OUT, check, save  # noqa: E402

EPS = 1e-4


def advantages(R, kind, running_var=None):
    """R: [B, G] clip rewards. Returns a [B, G] and the scalar or per-prompt denominator."""
    x = R - R.mean(1, keepdims=True)
    if kind == "group":
        s = R.std(1, keepdims=True)
    elif kind == "raw":
        s = R.std()
    elif kind == "cent":
        s = np.sqrt((x ** 2).mean())
    elif kind == "running":
        s = np.sqrt(running_var)
    else:
        raise ValueError(kind)
    return x / (s + EPS), s


def proj_zero_sum_box(a, bound=L, iters=200):
    """P_S(a), S = {|x_i| <= bound, sum x = 0}: x = clip(a - tau), tau the root of sum clip(a - tau) = 0."""
    lo, hi = a.min() - bound, a.max() + bound
    for _ in range(iters):
        mid = (lo + hi) / 2
        if np.clip(a - mid, -bound, bound).sum() > 0:
            lo = mid
        else:
            hi = mid
    return np.clip(a - (lo + hi) / 2, -bound, bound)


def dc(r):
    x = r - r.mean(1, keepdims=True)
    return x - x.mean(0, keepdims=True)


def theory(res, rng):
    # variance decomposition and ordering
    for _ in range(200):
        Bn = rng.integers(1, 12)
        R = rng.standard_normal((Bn, G)) * rng.uniform(.05, 2, (Bn, 1)) + rng.normal(0, 1, (Bn, 1))
        vb = R.var(1)
        lhs = R.var()
        rhs = vb.mean() + R.mean(1).var()
        assert abs(lhs - rhs) < 1e-12
    check(res, "var_raw_eq_within_plus_between", True, "population variances, exact")
    # bound and tightness
    worst = 0.
    for Bn in (1, 2, 4, 8, 16, 32):
        for _ in range(2000):
            R = rng.standard_normal((Bn, G)) * rng.exponential(1, (Bn, 1)) ** 3 + rng.normal(0, 1, (Bn, 1))
            for kind in ("raw", "cent"):
                a, _ = advantages(R, kind)
                worst = max(worst, np.abs(a).max() / np.sqrt(Bn * (G - 1)))
    check(res, "bound_sqrt_B(G-1)", worst < 1, f"max |a| / sqrt(B(G-1)) over random batches = {worst:.4f}")
    Bn = 8
    R = np.zeros((Bn, G))
    R[0] = [3., -1., -1., -1.]
    a, _ = advantages(R, "raw")
    check(res, "bound_tight_B8", abs(np.abs(a).max() - np.sqrt(24)) < 1e-3,
          f"one deviating sample (others equal), equal prompt means: max|a| = {np.abs(a).max():.4f} vs sqrt(24) = {np.sqrt(24):.4f}")
    R2 = R.copy()
    R2[1:] += np.arange(1, Bn)[:, None]          # unequal prompt means shrink raw-std advantages
    a2, _ = advantages(R2, "raw")
    a2c, _ = advantages(R2, "cent")
    check(res, "raw_shrinks_with_between_variance", np.abs(a2).max() < np.abs(a2c).max() == np.abs(a).max())
    # lambda = 0: A6 -> A3 with the same denominator; pre-clip zero sums per prompt; shared sigma keeps the
    # within-prompt global/local ratio
    r = rng.standard_normal((Bn, G, 30)) + rng.normal(0, 1, (Bn, 1, 1))
    Rr = r.mean(2)
    a, s = advantages(Rr, "raw")
    for lam in (0., 1.):
        c = a[..., None] + lam * np.stack([dc(r[b]) for b in range(Bn)]) / (s + EPS)
        if lam == 0:
            check(res, "lambda0_equals_A3", np.abs(c - a[..., None]).max() < 1e-15)
        check(res, f"prompt_column_sums_zero_lam{lam}", np.abs(c.sum(1)).max() < 1e-12)
        check(res, f"row_means_equal_a_lam{lam}", np.abs(c.mean(2) - a).max() < 1e-12)
    # P_S: identity when feasible already; zero-sum and box after; KKT form
    for _ in range(500):
        a = rng.standard_normal(G) * rng.uniform(.1, 6)
        a -= a.mean()
        p = proj_zero_sum_box(a)
        assert abs(p.sum()) < 1e-9 and np.abs(p).max() <= L + 1e-12
        if np.abs(a).max() <= L:
            assert np.abs(p - a).max() < 1e-9
        # optimality: no feasible direction improves (check against random feasible points)
        for _ in range(5):
            q = proj_zero_sum_box(rng.standard_normal(G) * 3)
            assert ((a - p) * (q - p)).sum() <= 1e-9          # variational inequality of a projection
    check(res, "zero_sum_box_projection", True, "feasible, identity inside S, variational inequality holds")


def load_groups():
    path = OUT / "train_rewards.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    return {run: np.array(rows).reshape(len(rows), G, 30) for run, rows in d.items()}


def offline(res, runs, Bn=8, lam=1.0, ema=.9):
    out = {}
    for kind in ("group", "raw", "cent", "running"):
        rms, maxabs, sat, shrink, colres, top_share, loc_rms, frac_small = [], [], [], [], [], [], [], []
        for run, r in runs.items():
            R = r.mean(2)
            run_var = R[:Bn].var(1).mean()
            for start in range(0, len(r) - Bn + 1, Bn):
                rb, Rb = r[start:start + Bn], R[start:start + Bn]
                a, s = advantages(Rb, kind, running_var=run_var)
                run_var = ema * run_var + (1 - ema) * Rb.var(1).mean()     # lagged: updated after use
                sb = s if np.ndim(s) else np.full((Bn, 1), s)
                local = np.stack([dc(rb[b]) for b in range(Bn)]) / (np.reshape(sb, (Bn, 1, 1)) + EPS)
                c = a[..., None] + lam * local
                rms.extend(np.sqrt((a ** 2).mean(1)))
                frac_small.extend(np.sqrt((a ** 2).mean(1)) < .3)
                maxabs.append(np.abs(a).max())
                sat.append((np.abs(c) > L).mean())
                colres.append(np.abs(np.clip(c, -L, L).sum(1)).mean())
                e = (c ** 2).sum((1, 2))
                top_share.append(e.max() / e.sum())
                loc_rms.extend(np.sqrt((lam * local) ** 2).mean((1, 2)))
                shrink.append(np.sqrt((Rb - Rb.mean(1, keepdims=True)) .var(1).mean()) / (Rb.std() + 1e-12))
        q = lambda x: np.percentile(x, [10, 50, 90]).round(3).tolist()
        out[kind] = {"adv_rms_p10_50_90": q(rms), "frac_prompts_adv_rms<0.3": float(np.mean(frac_small)),
                     "max_abs_a": float(np.max(maxabs)), "saturation_A6": float(np.mean(sat)),
                     "mean_abs_post_clip_column_sum": float(np.mean(colres)),
                     "top_prompt_energy_share_median": float(np.median(top_share)),
                     "local_rms_p10_50_90": q(loc_rms)}
        if kind == "raw":
            out["sigma_cent_over_sigma_raw_p10_50_90"] = q(shrink)
    res["offline_B8"] = out
    check(res, "offline_bound_holds", out["raw"]["max_abs_a"] < np.sqrt(24) and out["cent"]["max_abs_a"] < np.sqrt(24),
          f"max|a| raw {out['raw']['max_abs_a']:.2f}, cent {out['cent']['max_abs_a']:.2f}, sqrt(24) = 4.90")
    # larger B: how often would |a| > 5 occur, and how much would P_S move A3's credit
    big = {}
    allg = np.concatenate([r for r in runs.values()])
    rng = np.random.default_rng(0)
    for Bn2 in (8, 16, 32, 64):
        cnt, moved, n = 0, [], 400
        for _ in range(n):
            idx = rng.choice(len(allg), Bn2, replace=False)
            Rb = allg[idx].mean(2)
            a, _ = advantages(Rb, "raw")
            if np.abs(a).max() > L:
                cnt += 1
                for b in range(Bn2):
                    if np.abs(a[b]).max() > L:
                        moved.append(np.abs(proj_zero_sum_box(a[b]) - np.clip(a[b], -L, L)).max())
        big[Bn2] = {"bound": float(np.sqrt(Bn2 * (G - 1))), "frac_batches_with_|a|>5": cnt / n,
                    "max_change_vs_clip": float(np.max(moved)) if moved else 0.}
    res["larger_B_raw"] = big


def run(quick=False):
    res = {}
    rng = np.random.default_rng(0)
    theory(res, rng)
    runs = load_groups()
    if runs is not None:
        if quick:
            runs = {k: v[:160] for k, v in list(runs.items())[:2]}
        offline(res, runs)
    else:
        res["offline_B8"] = "results/math_checks/train_rewards.json missing (pulled from the cluster logs)"
    return res


if __name__ == "__main__":
    out = run()
    print(save("batch_norm", out))
    for k, v in out["checks"].items():
        print(("PASS " if v["ok"] else "FAIL ") + k, v["detail"] if v["detail"] is not None else "")
    print(json.dumps(out.get("offline_B8"), indent=1))
    print(json.dumps(out.get("larger_B_raw"), indent=1))
