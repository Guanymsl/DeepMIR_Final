"""Proposition 9' (corrected): common-mode NFT dynamics with an EMA old policy (MATH_V3 sec. 3).

Model (class C, one second's group-common error, scalarised, SGD in function space):
    x' = x - alpha (x - y) - s y,        s := gamma * cbar  (signed),
    y' = d y + (1 - d) x'.
x = v - ubar, y = v_old - ubar. alpha = proximal (credit-independent) coefficient, s = credit push.
Per element, the NFT gradient is (2 t^2/(N d_den)) [L beta (v - v_old) + clip(c) (v_old - u)] (sec. 4),
so alpha / |s| = L beta / |cbar| = 5 / 4.3 = 1.16 for the clip-end seconds of A4/A5.

Run: python scripts/math_checks/prop9_dynamics.py   (writes results/math_checks/prop9_dynamics.json and
docs/report_parts/fig/math_prop9_*.png). run(quick=True) is used by tests/test_math_checks.py.
"""
import math
import sys
from pathlib import Path

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _util import FIG, check, save  # noqa: E402

CBAR_END = -4.3                    # measured clip-end group-mean credit of A4/A5 (PLAN_TO_MONDAY 1.6)
L_BETA = 5.0                       # adv_clip * beta, beta = 1
RATE = math.log(20.0) / 160        # amplitude growth / update: excess deviation x20 per 80 updates
S_CAL = -RATE                      # calibrated push s = gamma*cbar (exact at d = 0: z1 = 1 - s)
ALPHA_CAL = L_BETA / abs(CBAR_END) * RATE
# A7 - B1 window ratios of the excess reference deviation, seeds 42/43/44 (PLAN_V2 sec. 2.1, class E)
DATA_RATIOS = {42: [21.4, 15.2, 22.5, 18.8, 3.0, 1.8, 1.7],
               43: [26.6, 18.4, 25.5, 15.7, 2.6, 2.0, 1.6],
               44: [20.2, 17.8, 23.2, 16.0, 2.8, 2.0, 1.6]}
DATA_DECAY = [0.12, 0.20, 0.28, 0.36, 0.44, 0.50, 0.50]   # window-mean old_decay for those intervals
# seed 42 window means of the reference deviation (PLAN_TO_MONDAY 1.4, class E)
A7_DEV = [1.7e-4, 2.1e-4, 8.0e-4, 0.014, 0.27, 0.80, 1.40, 2.42]
B1_DEV = [1.6e-4, 1.7e-4, 1.7e-4, 1.7e-4, 2.3e-4, 3.3e-4, 5.0e-4, 5.6e-4]


def decay(u, kind):
    """tnft/generator.py update_old(step=u): type 1 min(.5, .001u); type 2 min(.999, max(0, (u-75).0075))."""
    if kind == 1:
        return min(.5, max(0., .001 * u))
    if kind == 2:
        return min(.999, max(0., (u - 75) * .0075))
    if kind == "hard":
        return 0.
    if kind == "frozen":
        return 1.
    return float(kind)


def matrix(alpha, s, d, kappa=0.):
    """Transition of (x, y); kappa = reference regularisation pulling x to a fixed point (deviation coords)."""
    a = 1 - alpha - kappa
    return np.array([[a, alpha - s], [(1 - d) * a, d + (1 - d) * (alpha - s)]])


def roots(alpha, s, d):
    D = d * (1 - alpha)
    b = 1 + D - (1 - d) * s
    disc = complex(b * b - 4 * D)
    return (b + np.sqrt(disc)) / 2, (b - np.sqrt(disc)) / 2


def spectral_radius(alpha, s, d):
    return max(abs(z) for z in roots(alpha, s, d))


def schur_stable(alpha, s, d):
    """Jury: |D| < 1, p(1) = (1-d)s > 0, p(-1) = 2(1+D) - (1-d)s > 0."""
    D = d * (1 - alpha)
    return abs(D) < 1 and (1 - d) * s > 0 and 2 * (1 + D) - (1 - d) * s > 0


def symbolic(results):
    a, s, d, z, k, mu = sp.symbols("alpha s d z kappa mu", real=True)
    M = sp.Matrix([[1 - a, a - s], [(1 - d) * (1 - a), d + (1 - d) * (a - s)]])
    D = d * (1 - a)
    p_claim = z**2 - (1 + D - (1 - d) * s) * z + D
    p = (z * sp.eye(2) - M).det()
    check(results, "sym_charpoly", sp.expand(p - p_claim) == 0)
    check(results, "sym_trace", sp.simplify(M.trace() - (1 + D - (1 - d) * s)) == 0)
    check(results, "sym_det", sp.simplify(M.det() - D) == 0)
    check(results, "sym_p1", sp.simplify(p.subs(z, 1) - (1 - d) * s) == 0)
    check(results, "sym_dp1", sp.simplify(sp.diff(p, z).subs(z, 1) - (1 - D + (1 - d) * s)) == 0)
    # root through 1: implicit series z = 1 + c1 s + c2 s^2 (exact coefficient matching; needs D != 1)
    c1, c2 = sp.symbols("c1 c2")
    expansion = sp.expand(p.subs(z, 1 + c1 * s + c2 * s**2))
    sol = sp.solve([expansion.coeff(s, 1), expansion.coeff(s, 2)], [c1, c2], dict=True)[0]
    first, second = sp.simplify(sol[c1]), sp.simplify(sol[c2])
    check(results, "sym_root_at_s0", sp.simplify(p.subs({z: 1, s: 0})) == 0, "other root is D")
    check(results, "sym_first_order", sp.simplify(first + (1 - d) / (1 - D)) == 0, str(first))
    second_claim = -(1 - d)**2 * D / (1 - D)**3
    check(results, "sym_second_order", sp.simplify(second - second_claim) == 0, str(second))
    # reference regularisation
    Mk = sp.Matrix([[1 - a - k, a - s], [(1 - d) * (1 - a - k), d + (1 - d) * (a - s)]])
    pk = (z * sp.eye(2) - Mk).det()
    check(results, "sym_ref_p1", sp.simplify(pk.subs(z, 1) - (1 - d) * (k + s)) == 0)
    check(results, "sym_ref_det", sp.simplify(Mk.det() - d * (1 - a - k)) == 0)
    # heavy-ball momentum: m' = mu m + alpha (x - y) + s y ; x' = x - m' ; y' = d y + (1-d) x'
    Mm = sp.Matrix([[1 - a, a - s, -mu],
                    [(1 - d) * (1 - a), d + (1 - d) * (a - s), -(1 - d) * mu],
                    [a, s - a, mu]])
    q = (z * sp.eye(3) - Mm).det()
    q_claim = (z - 1) * (z - mu) * (z - d) + a * d * z * (z - 1) + s * (1 - d) * z**2
    check(results, "sym_momentum_cubic", sp.expand(q - q_claim) == 0)
    # first order root near 1 for momentum (implicit function at s = 0)
    eps = sp.symbols("epsilon")
    lin = sp.series(q_claim.subs(z, 1 + eps), eps, 0, 2).removeO()
    lin = sp.expand(lin)
    root = sp.solve(sp.Eq(lin.subs(s, 0).coeff(eps, 1) * eps + sp.diff(q_claim, s).subs(z, 1) * s, 0), eps)[0]
    claim = -s * (1 - d) / ((1 - mu) * (1 - d) + a * d)
    check(results, "sym_momentum_first_order", sp.simplify(root - claim) == 0, str(sp.simplify(root)))
    results["symbolic"] = {"charpoly": str(sp.expand(p)), "first_order": str(first),
                           "second_order": str(second), "momentum_cubic": str(q_claim)}


def table(results):
    rows = []
    for alpha in (1e-3, ALPHA_CAL):
        for d in (0., .12, .2, .28, .36, .5, .64, .9, .98, .99, .999):
            rho = spectral_radius(alpha, S_CAL, d)
            old = 1 - (1 - d) * S_CAL
            new = 1 - (1 - d) * S_CAL / (1 - d * (1 - alpha))
            rows.append({"alpha": alpha, "d": d, "rho": rho, "old_approx": old, "new_approx": new,
                         "rate": rho - 1, "rate_over_gamma_cbar": (rho - 1) / abs(S_CAL),
                         "x2_ratio_per_80": rho ** 160})
    results["table"] = rows
    small = [r for r in rows if r["alpha"] == ALPHA_CAL and r["d"] <= .5]
    worst = max(abs(r["rate"] / abs(S_CAL) - 1) for r in small)
    check(results, "d_independent_up_to_0.5", worst < .05, f"max rel. change of rate for d<=0.5: {worst:.4f}")
    big = [r for r in rows if r["alpha"] == ALPHA_CAL and r["d"] == .999][0]
    check(results, "slowdown_at_0.999", big["rate"] / abs(S_CAL) < .1, f"{big['rate'] / abs(S_CAL):.3f}")
    # first-order formula error
    err = max(abs(r["new_approx"] - r["rho"]) for r in rows if r["d"] <= .5)
    check(results, "first_order_error_small", err < 1e-3, f"max |approx - exact| for d <= 0.5: {err:.2e}")


def region(results, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    agree = 0
    for _ in range(n):
        alpha = rng.uniform(0, 1.5)
        d = rng.uniform(0, .999)
        s = rng.uniform(-1, 4)
        stable = spectral_radius(alpha, s, d) < 1 - 1e-12
        agree += stable == schur_stable(alpha, s, d)
    check(results, "jury_region", agree == n, f"{agree}/{n}")
    # the unstable side: cbar < 0 always has a real root > 1
    worst = min(roots(a, -s, d)[0].real - 1 for a, s, d in rng.uniform([0, 1e-4, 0], [1, .5, .999], (2000, 3)))
    check(results, "negative_cbar_unstable", worst > 0, f"min(z1 - 1) = {worst:.2e}")


def product_ratios(alpha, s, kind, updates=640, kappa=0., window=80):
    """Per-window mean x^2 ratios under a time-varying decay, starting at x = y = 1 (common drift)."""
    v = np.array([1., 1.])
    xs = []
    for u in range(1, updates + 1):
        d = decay(u, kind)
        x = (1 - alpha - kappa) * v[0] + (alpha - s) * v[1]
        v = np.array([x, d * v[1] + (1 - d) * x])
        xs.append(x * x)
    m = np.array(xs).reshape(-1, window).mean(1)
    return (m[1:] / m[:-1]).tolist()


def schedules(results):
    out = {}
    for name in (1, 2, "hard", "frozen", .9, .99):
        out[str(name)] = product_ratios(ALPHA_CAL, S_CAL, name)
    results["schedules"] = out
    t1 = out["1"][:4]
    check(results, "type1_ratios_flat", max(t1) / min(t1) < 1.1, [round(r, 2) for r in t1])
    check(results, "type2_slows_late", out["2"][-1] < 2.0, [round(r, 2) for r in out["2"]])
    # reference regularisation: unstable iff kappa < |s|
    k_lo = product_ratios(ALPHA_CAL, S_CAL, 1, kappa=.5 * abs(S_CAL))[-1]
    k_hi = product_ratios(ALPHA_CAL, S_CAL, 1, kappa=2 * abs(S_CAL))[-1]
    check(results, "reference_threshold", k_lo > 1 and k_hi < 1, [k_lo, k_hi])
    results["reference_ratio"] = {"kappa_half": k_lo, "kappa_double": k_hi}


def data_fit(results):
    """Class E data vs model: early ratios constant in d; late ratios fit linear amplitude growth."""
    early = [(DATA_DECAY[j], math.log(r)) for rs in DATA_RATIOS.values() for j, r in enumerate(rs[:4])]
    dd, lr = np.array(early).T
    slope, intercept = np.polyfit(dd, lr, 1)
    resid = lr - (slope * dd + intercept)
    se = math.sqrt((resid ** 2).sum() / (len(dd) - 2) / ((dd - dd.mean()) ** 2).sum())
    rate = math.exp(lr.mean()) ** (1 / 160)
    # SGD model with the old approximation predicts log ratio = 160*(1-d)*gamma|cbar|: slope = -160 gamma|cbar|
    old_slope = -lr.mean() / (1 - dd.mean())
    results["data_early"] = {"geomean_ratio": math.exp(lr.mean()), "amplitude_rate_per_update": rate - 1,
                             "slope_logratio_vs_d": slope, "slope_se": se,
                             "old_model_predicted_slope": old_slope}
    check(results, "data_slope_consistent_with_zero", abs(slope) < 2.5 * se + .5,
          f"slope {slope:.2f} +- {se:.2f}; old model predicted {old_slope:.2f}")
    check(results, "data_rejects_old_model", abs(slope - old_slope) > 3 * se,
          f"(slope - old) / se = {(slope - old_slope) / se:.1f}")
    # late phase: window means of k^2 (u - u0)^2 over windows (400,480], (480,560], (560,640]
    def wmean(lo, u0):
        u = np.arange(lo + 1, lo + 81)
        return np.mean(np.clip(u - u0, 0, None) ** 2)
    fits = {}
    for seed, rs in DATA_RATIOS.items():
        from scipy.optimize import brentq
        u0 = brentq(lambda u0: wmean(400, u0) / wmean(320, u0) - rs[4], 0, 319)
        pred = [wmean(480, u0) / wmean(400, u0), wmean(560, u0) / wmean(480, u0)]
        fits[seed] = {"u0": u0, "pred": pred, "obs": rs[5:]}
    results["data_late_linear_amplitude"] = fits
    err = max(abs(p - o) for f in fits.values() for p, o in zip(f["pred"], f["obs"]))
    check(results, "late_phase_linear_amplitude", err < .35, f"max |pred-obs| = {err:.2f}")


def toy(optimizer, kind, updates=640, P=64, sigma=1., seed=0, push=True, lr=None, clip=None, mom=.9):
    """Vector toy: theta in R^P, common error x = phi^T theta; gradient phi (A (x-y) + B y) + noise.
    B / A = cbar / (L beta). SGD step / Adam lr are set so the noise-dominated rate equals RATE."""
    rng = np.random.default_rng(seed)
    phi = np.ones(P) / math.sqrt(P)
    A = 1.0
    B = A * CBAR_END / L_BETA if push else 0.
    theta = np.zeros(P)
    theta[0] = 1e-3 * sigma
    old = theta.copy()
    m = np.zeros(P)
    v = np.zeros(P)
    b1, b2 = mom, .999
    if lr is None:
        # SGD: eta * A * |phi|^2 = alpha_cal; Adam: noise-phase effective eta = lr / sigma
        lr = ALPHA_CAL / A if optimizer in ("sgd", "momentum") else ALPHA_CAL * sigma / A
        if optimizer == "momentum":
            lr *= (1 - mom)
    xs = []
    for u in range(1, updates + 1):
        x, y = phi @ theta, phi @ old
        g = phi * (A * (x - y) + B * y) + sigma * rng.standard_normal(P)
        if clip is not None:
            n = np.linalg.norm(g)
            g = g * min(1., clip / n)
        if optimizer == "sgd":
            theta = theta - lr * g
        elif optimizer == "momentum":
            m = mom * m + g
            theta = theta - lr * m
        else:
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            mh, vh = m / (1 - b1 ** u), v / (1 - b2 ** u)
            if optimizer == "adamw":
                theta = theta * (1 - lr * .01)
            theta = theta - lr * mh / (np.sqrt(vh) + 1e-8)
        d = decay(u, kind)
        old = d * old + (1 - d) * theta
        xs.append(float(phi @ theta) ** 2)
    return np.array(xs)


def excess_ratios(optimizer, kind, seeds=3, **kw):
    """Window ratios of the excess deviation (push run minus matched no-push run, same noise)."""
    out = []
    for sd in range(seeds):
        ex = toy(optimizer, kind, seed=sd, push=True, **kw) - toy(optimizer, kind, seed=sd, push=False, **kw)
        w = ex.reshape(-1, 80).mean(1)
        out.append(w)
    w = np.mean(out, 0)
    return (w[1:] / np.where(np.abs(w[:-1]) > 0, w[:-1], np.nan)).tolist(), w.tolist()


def optimizers(results, quick=False):
    res = {}
    seeds = 2 if quick else 4
    for opt in ("sgd", "momentum", "adam", "adamw"):
        for kind in (1, .0, .36, 2):
            kw = {}
            if opt in ("adam", "adamw"):
                kw["clip"] = 70.0 * math.sqrt(64)   # clip ~70x the initial noise norm (1.0 / 0.014)
            r, w = excess_ratios(opt, kind, seeds=seeds, **kw)
            res[f"{opt}_{kind}"] = {"ratios": r, "window_means": w}
    results["optimizers"] = res
    sgd = [res[f"sgd_{k}"]["ratios"][1] for k in (1, .0, .36)]
    check(results, "toy_sgd_d_independent", max(sgd) / min(sgd) < 1.25, [round(x, 1) for x in sgd])
    mom = res["momentum_1"]["ratios"][1]
    check(results, "toy_momentum_same_rate_with_eta_scaled", .5 < mom / sgd[0] < 2, round(mom, 1))
    ad = res["adam_1"]["ratios"]
    check(results, "toy_adam_exponential_then_linear", ad[1] > 5 and ad[-1] < 3,
          [round(x, 2) for x in ad])
    adw = res["adamw_1"]["ratios"]
    check(results, "toy_adamw_close_to_adam", abs(math.log(adw[2] / ad[2])) < .5, [round(x, 2) for x in adw])


def figure(results):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    d = np.linspace(0, .999, 400)
    for alpha, ls in ((ALPHA_CAL, "-"), (1e-3, "--")):
        rate = [spectral_radius(alpha, S_CAL, x) - 1 for x in d]
        ax[0].plot(d, np.array(rate) / abs(S_CAL), ls, label=f"exact, alpha={alpha:.3g}")
    ax[0].plot(d, 1 - d, ":", label="old approx (1-d)")
    for j, x in enumerate(DATA_DECAY[:4]):
        for rs in DATA_RATIOS.values():
            ax[0].plot(x, math.log(rs[j]) / 160 / abs(S_CAL), "k.", ms=4)
    ax[0].set_xlabel("old-policy decay d")
    ax[0].set_ylabel("growth rate / gamma|cbar|")
    ax[0].set_title("theory (C) + A7-B1 data (E, dots)")
    ax[0].legend(fontsize=7)
    u = np.arange(80, 641, 80)
    ex = np.array(A7_DEV) - np.array(B1_DEV)
    ax[1].semilogy(u, ex, "ko-", label="A7-B1 seed 42 (E)")
    for opt, st in (("sgd", "-"), ("adam", "--")):
        w = np.array(results["optimizers"][f"{opt}_1"]["window_means"])
        w = np.abs(w) / abs(w[1]) * ex[1]
        ax[1].semilogy(u, w, st, label=f"toy {opt} (D, rescaled)")
    ax[1].set_xlabel("update")
    ax[1].set_ylabel("excess reference deviation")
    ax[1].set_title("exponential phase, then linear amplitude")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "math_prop9_rates.png", dpi=150)
    plt.close(fig)


def run(quick=False):
    results = {"calibration": {"rate": RATE, "s": S_CAL, "alpha": ALPHA_CAL}}
    symbolic(results)
    table(results)
    region(results, n=2000 if quick else 20000)
    schedules(results)
    data_fit(results)
    optimizers(results, quick=quick)
    return results


if __name__ == "__main__":
    res = run()
    figure(res)
    print(save("prop9_dynamics", res))
    for k, v in res["checks"].items():
        print(("PASS " if v["ok"] else "FAIL ") + k, v["detail"] if v["detail"] is not None else "")
