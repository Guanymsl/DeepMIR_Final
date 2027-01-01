"""RD1, step 0: every frozen number, recomputed from the finished tables.  python rd1_make_constants.py [FOLDER]
Writes rd1_constants.json and rd1_weights.json (what the training code needs).  Deterministic; no result of an RD1 run is read."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; TOP = HERE.parent
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
INPUTS = {"eq1/eq1_extract.py": "4033885e89010bff0714b055208b975923635ed6eb080958d975ab8785e3db9e", "eq1/eq1_analyze.py": "b829ae96aa256c7a1483ae011c3fcfa8e919084c87247c6be8ccb3d04311d107",
          "eq1/eq1_bands.json": "dec21a6a4cc2b308e9b76885c3d070c2eadf1d00619431aa7cfa7a4ad6084130", "eq1_out/tables/POOL.csv": "3653afecfefc72f938fdd9e973bee3422aba4fed00c70cfa9fcce9ad3825c268",
          "eq1_out/tables/REALIZED.csv": "3524ddc44a9e3dcb491008145f7d770a039cf5ec06391e21d6b0b370dae82f92", "eq1_out/eq1_result.json": "056863e1f1a6890040f30273b36005b0b0f3143b8edf823bd95f6b25ea527b80",
          "eq1_out/tables/SUBSET.csv": None, "eq1_out/tables/SCORES.csv": None}
for _k, _v in INPUTS.items():
    if _v and sha(TOP / _k) != _v: raise SystemExit(f"{_k} is not the file these rules were written for")
sys.dont_write_bytecode = True; sys.path[:0] = [str(HERE), str(TOP / "eq1")]
import eq1_extract as X
import eq1_analyze as A
import band_reward as B
NB, SEEDS, RIDGE = 16, (42, 43, 44), (0., 1e-3, 3e-3, 1e-2, 3e-2, .1, .3)
cen = A.cen
unit = lambda v: cen(v) / np.linalg.norm(cen(v))
co = lambda a, v: float(unit(a) @ unit(v))
SLOPE = np.arange(7.5, -8, -1); SLOPE /= np.linalg.norm(SLOPE)                          # low-minus-high slope, unit length; one dB per band step = 18.44
PATH_RATIO = .253                                                                     # a_h / a_d of the two-part fit to the finished M3 drift (post hoc)
T_ = TOP / "eq1_out/tables"


def load():
    R, Q = X.rd(T_ / "POOL.csv"), X.rd(T_ / "REALIZED.csv"); P = sorted({r["prompt_id"] for r in R}); D = {(r["prompt_id"], int(r["k"])): r for r in R}
    if len(D) != 1600 or len(P) != 50 or len(Q) != 700: raise SystemExit("the finished tables are not complete")
    lev = lambda r: [float(r[c]) for c in X.LEV]
    L = np.array([[lev(D[p, k]) for k in range(32)] for p in P]); m = np.array([[float(D[p, k]["m3"]) for k in range(32)] for p in P])
    order = P + sorted({r["prompt_id"] for r in Q} - set(P)); V = {(r["arm"], r["prompt_id"]): lev(r) + [float(r["m3"])] for r in Q}
    return P, order, L, m, {a: np.array([V[a, p] for p in order]) for a in X.ARMS}, [(P.index(r["prompt_id"]), int(r["k"])) for r in X.rd(T_ / "SUBSET.csv")]


def leakage(lev):
    """E[b, j]: change of the level of band j per nominal dB of an eq1_extract.edit of band b (+3 against -3 dB, divided by 6).
    The clip's spectrum is rebuilt from its 16 levels (density interpolated in log frequency)."""
    f = np.fft.rfftfreq(X.NFFT, 1 / X.SR); mid = np.sqrt(X.EDGES[1:] * X.EDGES[:-1]); sp = 10 ** (np.interp(np.log(np.maximum(f, 1)), np.log(mid), lev - 10 * np.log10(X.WB.sum(1))) / 10)
    at = lambda s: np.array([10 * np.log10(X.WB @ (sp * 10 ** (s * X.C["edit_db"] * X.WB[b] / 10)) + X.C["floor_power"]) for b in range(NB)])
    return (at(1) - at(-1)) / (2 * X.C["edit_db"])


def groups(l, r, n=300, seed=0):
    """mean of A_i z_i over random groups of 4 clips of one prompt, A = standardised reward: what standardised groups of 4 select at first order"""
    g, out, I = np.random.default_rng(seed), 0, np.arange(50)[:, None, None]
    for _ in range(n):
        i = np.argsort(g.random((50, 32)), 1).reshape(50, 8, 4); a = r[I, i]; a = a - a.mean(-1, keepdims=True); a /= a.std(-1, keepdims=True) + 1e-12
        out = out + (a[..., None] * l[I, i]).mean((0, 1, 2))
    return out / n


ridge = lambda S, c, lam: np.linalg.solve(S + lam * np.trace(S) / NB * np.eye(NB), c)


def cv(Sc, cc, lam, u):
    """band covariance left on held-out prompts (20 x 10 folds of 5 prompts): norm of the mean, rms norm of one fold, projection of the mean on u"""
    g, res = np.random.default_rng(1), []
    for _ in range(20):
        rr = []
        for f in g.permutation(50).reshape(10, 5):
            t = np.setdiff1d(np.arange(50), f); rr.append(cc[f].mean(0) - Sc[f].mean(0) @ ridge(Sc[t].mean(0), cc[t].mean(0), lam))
        rr = np.array(rr); res.append((np.linalg.norm(cen(rr.mean(0))), np.sqrt((cen(rr) ** 2).sum(1).mean()), cen(rr.mean(0)) @ u))
    return np.mean(res, 0).tolist()


def choose_w(S, Dm):
    """RD_W, closed form.  In the space without the common level: y1 = unit vector in the plane of the two leading eigenvectors of Pi S Pi, orthogonal to the
    M3 drift; y2 = the same in the plane of eigenvectors 3 and 4.  w solves S-response = y1 + sign * y2, so the response is half in, half out of the leading
    plane and orthogonal to the M3 drift.  sign: the one with the smaller band part of silence; overall sign: silence below the pool mean.  6 decimals."""
    Pi = np.eye(NB) - 1 / NB; lam, V = np.linalg.eigh(Pi @ S @ Pi); V = V[:, ::-1]; lam = lam[::-1]; perp = lambda a: a @ (lambda t: np.array([-t[1], t[0]]) / np.linalg.norm(t))(a.T @ cen(Dm))
    y1, y2 = perp(V[:, :2]), perp(V[:, 2:4]); inv = V[:, :4] @ np.diag(1 / lam[:4]) @ V[:, :4].T
    return [(w / np.linalg.norm(w)) for w in (inv @ (y1 + y2), inv @ (y1 - y2))], V[:, :2] @ V[:, :2].T


def tilt(l, r, t=2.):
    """mean within-prompt shift of the levels when the 32 pool clips get weight exp(t * r / sd): selection beyond first order"""
    w = np.exp(t * r); w /= w.sum(1, keepdims=True); return cen((w[..., None] * l).sum(1).mean(0))


def errors(Sc, cc, b, h, beta, Dm, Pc, E, out, l, q):
    """sizes on the slope that the rules for arms B and C need; every step size is that of the finished M3 runs"""
    c, S = cc.mean(0), Sc.mean(0); sg = {k: v["sigma"] for k, v in out["pool"].items()}; k = sg["M3"] / sg["C"]; fit = lambda M: np.linalg.lstsq(M, Dm, rcond=None)[0]; g = np.random.default_rng(3); folds = []
    for _ in range(100):
        for f in g.permutation(50).reshape(10, 5):
            t = np.setdiff1d(np.arange(50), f); folds.append(cc[f].mean(0) - Sc[f].mean(0) @ np.linalg.solve(Sc[t].mean(0), cc[t].mean(0)))
    I = g.integers(50, size=(1000, 50)); rho = np.array([cc[i].mean(0) - Sc[i].mean(0) @ b for i in I]); up = float((cen(np.array(folds)) @ SLOPE).std() / 10 ** .5 / (cen(rho) @ SLOPE).std()); rho = rho * max(up, 1.)
    e = float(cen(Dm) @ cen(c) / (cen(c) @ cen(c))); p, a = fit(np.c_[Pc @ cen(c), cen(c) - Pc @ cen(c)]), fit(np.c_[S @ beta, h]); sd = lambda G: float(k * (cen(rho @ G.T) @ SLOPE).std()); I16 = np.eye(NB)
    dd = A.edit_curves(X.rd(T_ / "SCORES.csv"), "m3", sorted({r["prompt_id"] for r in X.rd(T_ / "POOL.csv")}))[0][:, :16]; x = cen(np.linalg.solve(E, dd.T).T @ S) @ SLOPE; se = float(x.std(ddof=1) / 50 ** .5); hs, bs = float(cen(h) @ SLOPE), float(cen(S @ beta) @ SLOPE)
    rc, r3 = (al * q + l @ np.array(w) for al, w in ((1., -b), (1., 0 * b))); t3 = tilt(l, r3 / sg["M3"])
    return {"step_on_c": e, "shelf_coefficients_in_out": p.tolist(), "path_coefficients_S_beta_and_h": a.tolist(), "b_error_sd_under": {"SEL": sd(e * I16), "SHELF": sd(p[0] * Pc + p[1] * (I16 - Pc)), "PATH": sd(a[0] * I16)}, "b_error_fold_over_bootstrap": up,
            "b_error_rms_norm_over_M3_drift": float(k * np.sqrt((cen(rho) ** 2).sum(1).mean()) / np.linalg.norm(cen(c))), "C_under_PATH": float(-(a[0] - a[1]) * k * hs), "C_under_PATH_if_a_h_0": float(-e_path(a, bs, hs) * k * hs), "C_under_PATH_if_a_h_half_a_d": float(-e_path(a, bs, hs, .5) / 2 * k * hs),
            "slope_of_S_beta": bs, "slope_of_h": hs, "se_of_slope_of_S_beta": se, "factor_by_which_beta_may_be_too_large_before_h_flips": bs / (bs + hs), "flip_in_se": -hs / se, "d_error_sd_in_C": float((a[0] - a[1]) * k * se), "d_error_sd_in_B": float((a[0] - a[1]) * sg["M3"] / sg["B"] * se),
            "second_order_C_over_M3": (tilt(l, rc / sg["C"]) / np.linalg.norm(t3)).tolist(), "left_over_covariance": rho.round(5).tolist()}


def moments(l, q):
    """per prompt: covariance of the levels, covariance with M3, variance of M3"""
    return np.einsum("pki,pkj->pij", l, l) / 31, np.einsum("pki,pk->pi", l, q) / 31, (q ** 2).sum(1) / 31


def truth(name, S, c, v, arms, beta, Dm, Pc, a_d_h=PATH_RATIO, beta_factor=1.):
    """mean drift of every arm if the true pool has the moments S, c, v: every picture is refitted to the finished M3 drift, the step of an arm is that of M3
    per sd of its reward.  SEL: step * covariance.  SHELF: two steps, inside and outside the plane Pc.  PATH: a_d S(band part) + a_h (rest of M3),
    a_h / a_d = a_d_h.  MECH: 1.87 * covariance + whatever is missing in the M3 drift, carried by the rest of M3"""
    G, bt = {}, beta * beta_factor
    for k, (al, w) in {"M3": (1., 0 * beta), **arms}.items():
        r = np.sqrt(v / (al * v + 2 * al * c @ w + w @ S @ w)); y = cen(al * c + S @ w)
        G[k] = r * np.array({"SEL": [y], "SHELF": [Pc @ y, y - Pc @ y], "PATH": [cen(S @ (al * bt + w) + a_d_h * al * (c - S @ bt))], "MECH": [1.87 * y + al * (cen(Dm) - 1.87 * cen(c))]}[name])
    f = np.ones(1) if name == "MECH" else np.linalg.lstsq(G["M3"].T, cen(Dm), rcond=None)[0]
    return {k: x.T @ f for k, x in G.items()}


contrast = lambda sg, a, b, c: (sg["B"] * b + sg["C"] * c) / (2 * sg["A"] * a)              # slopes of arms A, B, C -> T


def contrast_sizes(l, q, arms, beta, Dm, Pc, sg, up, se_rel):
    """T = (sB slope_B + sC slope_C) / (2 sA slope_A), s = pool sd of the reward: prediction of every picture, and its sd when the 50 pool prompts (and, under
    PATH, the measured band slopes) are drawn again"""
    M = moments(l, q); g = np.random.default_rng(3); I = g.integers(50, size=(2000, 50)); z = g.normal(size=2000) * se_rel; m0 = [x.mean(0) for x in M]; out = {}
    for n, r in (("SEL", 0), ("SHELF", 0), ("PATH", 0.), ("PATH", PATH_RATIO), ("PATH", .5), ("PATH", .75), ("MECH", 0), ("PATH", -.11), ("PATH", .41)):
        f = lambda m, x: (lambda t: contrast(sg, *(t[k] @ SLOPE for k in "ABC")))(truth(n, *m, arms, beta, Dm, Pc, r, 1 + x))
        x = [f([a + up * (b[i].mean(0) - a) for a, b in zip(m0, M)], e * (n == "PATH")) for i, e in zip(I, z)]; out[n + (f" a_h/a_d={r}" if n == "PATH" else "")] = {"T": float(f(m0, 0.)), "mean": float(np.mean(x)), "sd": float(np.std(x))}
    R_ = {k: (al * q + l @ np.array(w)) / sg[k] for k, (al, w) in arms.items()}
    out["SEL, exact selection of the pool at .5, 1, 2 sd"] = [float(contrast(sg, *(tilt(l, R_[k], t) @ SLOPE for k in "ABC"))) for t in (.5, 1., 2.)]
    return out


def gains(l, q, real, beta, c, S, h, Dm, Pc, w):
    """reward coordinates: band part a = beta.L, rest e = M3 - beta.L, M3, and w.L of arm W; gain against Base in units of the within-prompt pool sd.
    Response matrix N[i, j] = gain of j in a run trained on i; first order: N = G / (sd_i sd_j), G = the kernel in reward coordinates.
    Every picture is fitted to the two gains (a, e) of the finished M3 runs (post hoc); what a picture does not fix is taken from there"""
    X_ = np.stack([l @ beta, q - l @ beta, q, l @ w]); V = np.einsum("ipk,jpk->pij", X_, X_) / 31; C = V.mean(0); s = np.sqrt(np.diag(C)); sa, se, sM, _ = s; f = lambda x: np.stack([x[:, :16] @ beta, x[:, 16] - x[:, :16] @ beta, x[:, 16], x[:, :16] @ w], 1) / s
    G = {a: np.array([(f(real[f"{a}_s{k}"]) - f(real["base"])).mean(0) for k in SEEDS]) for a in ("inf", "shuf")}; ga, ge = G["inf"].mean(0)[:2] * s[:2] * sM; Caa, Cae, Cee = C[0, 0], float(beta @ h), C[1, 1]; out = {}
    x = np.array([(Caa + Cae) / sa, (Cae + Cee) / se]); y = np.array([ga / sa, ge / se]); k = x @ y / (x @ x); ah = ge / (Cae + Cee); ad = (ga - ah * Cae) / Caa
    fs = np.linalg.lstsq(np.stack([Pc @ cen(c), cen(c) - Pc @ cen(c)], 1), cen(Dm), rcond=None)[0] * sM; sh = lambda z: float(fs[0] * (beta @ Pc @ z) + fs[1] * (beta @ z - beta @ Pc @ z)); m = 1.87 * sM * Caa
    for n, (aa, ae, ee) in {"SEL": (k * Caa, k * Cae, k * Cee), "SHELF": (sh(S @ beta), sh(h), ge - sh(h)), "PATH": (ad * Caa, ah * Cae, ah * Cee), "MECH": (m, ga - m, ge - ga + m)}.items():
        N = np.array([[aa, ae], [ae, ee]]) / np.outer(s[:2], s[:2]); out[n] = {"N": N.tolist(), "own_gain_ratio_A_over_B": float(N[0, 0] / N[1, 1])}
    g = np.random.default_rng(4); I = g.integers(50, size=(2000, 50)); b = V[I].mean(1); r = np.sqrt(b[:, 1, 1] / b[:, 0, 0])
    def sel(x, t): u = np.exp(t * x); return float((u / u.sum(1, keepdims=True) * x).sum(1).mean())
    return {"order": ["a = beta.L", "e = M3 - beta.L", "M3", "w.L of arm W"], "pool_sd": s.tolist(), "pool_correlation": (C / np.outer(s, s)).tolist(), "M3_run_gains_seeds": G["inf"].tolist(), "shuffled_gains_seeds": G["shuf"].tolist(), "log_sd_over_seeds_of_M3_gain": float(np.log(G["inf"][:, 2]).std(ddof=1)),
            "pictures_fitted_to_the_M3_runs": out, "a_h_over_a_d_from_gains": float(ah / ad), "relative_sd_of_the_sd_ratio": float((r / r.mean()).std()), "SEL, exact selection of the pool, own gain of a over own gain of e at .5, 1, 2, 3 sd": [sel(X_[0] / sa, t) / sel(X_[1] / se, t) for t in (.5, 1., 2., 3.)]}


def centred_fits(D, Sc, cc, beta, Pc):
    """the fits of the M3 drift after the common level is removed, as every RD1 read-out does; range of the ratio a_h / a_d when the 50 pool prompts are drawn again"""
    f = lambda y, S, c: np.linalg.lstsq(np.c_[cen(S @ beta), cen(c - S @ beta)], cen(y), rcond=None)[0]; r = lambda q: float(q[1] / q[0]); S, c, Dm = Sc.mean(0), cc.mean(0), cen(D.mean(0)); q = f(Dm, S, c); g = np.random.default_rng(8)
    X_ = np.c_[Pc @ cen(c), cen(c) - Pc @ cen(c)]; p = np.linalg.lstsq(X_, Dm, rcond=None)[0]; err = {}
    for k in (-.11, 0., PATH_RATIO, .41): x = cen(S @ beta + k * (c - S @ beta)); err[str(k)] = float(np.linalg.norm(Dm - x * (x @ Dm) / (x @ x)) / np.linalg.norm(Dm))
    b = [r(f(Dm, Sc[i].mean(0), cc[i].mean(0))) for i in g.integers(50, size=(4000, 50))]
    return {"S beta and h": q.tolist(), "a_h_over_a_d": r(q), "a_h_over_a_d_by_seed": [r(f(y, S, c)) for y in D], "a_h_over_a_d_pool_prompts_redrawn_ci95": np.quantile(b, [.025, .975]).tolist(), "relative_error_by_ratio": err,
            "in and out of the centred plane": p.tolist(), "R2 of the plane fit": float(1 - ((Dm - X_ @ p) ** 2).sum() / (Dm ** 2).sum())}


def e_path(a, bs, hs, ratio=0.):
    """a_d when a_h = ratio * a_d and the M3 drift keeps its slope"""
    return (a[0] * bs + a[1] * hs) / (bs + ratio * hs)


def response():
    """from the edit scores of EQ1: M3 per dB of overall gain, its standard error, and the peak change per nominal dB of every band edit"""
    M = {}
    for r in X.rd(T_ / "SCORES.csv"): M.setdefault(r["condition"], {})[r["key"]] = (float(r["m3"]), 20 * np.log10(float(r["peak"])))
    K = sorted(M["identity"]); v = lambda c: np.array([M[c][k] for k in K]); g = (v("gain+") - v("gain-"))[:, 0] / 6
    return float(g.mean()), float(g.std(ddof=1) / len(g) ** .5), np.array([(v(f"b{b:02d}+") - v(f"b{b:02d}-"))[:, 1].mean() / 6 for b in range(1, NB + 1)])


def build():
    P, order, L, m, real, sub = load(); l, q = L - L.mean(1, keepdims=True), m - m.mean(1, keepdims=True); cc, Sc = A.pool_curve(L, m); c, S = cc.mean(0), Sc.mean(0)
    J = json.loads((TOP / "eq1_out/eq1_result.json").read_text())["curves"]; d = np.array(J["edit_slope"])
    if max(abs(c - J["pool_cov"]).max(), abs(S @ d - J["covariance_times_edit"]).max()) > 1e-9: raise SystemExit("c or S d differ from eq1_result.json")
    U = np.linalg.eigh(S)[1]; P12 = U[:, -2:] @ U[:, -2:].T; E = np.mean([leakage(L[p, k]) for p, k in sub], 0); beta = np.linalg.solve(E, d); h = c - S @ beta
    run = lambda a: np.array([real[f"{a}_s{s}"][:, :16] - real["base"][:, :16] for s in SEEDS]).mean(1)
    D, N = run("inf"), run("shuf"); Dm = D.mean(0); u = unit(Dm); pm = float(cen(Dm) @ u)
    table = {str(v): cv(Sc, cc, v, u) for v in RIDGE}; low = min(v[1] for v in table.values()); lam = min(v for v in RIDGE if table[str(v)][1] <= 1.01 * low); b = ridge(S, c, lam); cand, Pc = choose_w(S, Dm)
    att = lambda v: float((-90. - L.mean((0, 1))) @ v / np.sqrt(v @ S @ v)); w = min(cand, key=lambda v: abs(att(v))); w = np.round(-w * np.sign(att(w)), 6); w[0] = round(-w[1:].sum(), 6)
    arms = {"A": (0., beta), "B": (1., -beta), "C": (1., -b), "W": (0., w)}
    out = {"what": "RD1 frozen constants; reward = alpha * M3 + sum_b w_b L_b; every curve has 16 bands", "inputs_sha256": {k: sha(TOP / k) for k in INPUTS}, "arms": {k: {"alpha": a, "w": v.tolist()} for k, (a, v) in arms.items()}, "pool": {}}
    lh = B.band_levels(.5 * np.sin(2 * np.pi * 25 * np.arange(480000) / 48000)[:, None] * np.ones(2), 48000)
    for k, (a, v) in {"M3": (1., np.zeros(16)), **arms}.items():
        r = a * q + l @ v; sg = float(np.sqrt((r ** 2).sum() / 50 / 31)); g = groups(l, a * m + L @ v); x = (cc * a + np.einsum("pbc,c->pb", Sc, v)) @ u
        out["pool"][k] = {"sigma": sg, "cov": (a * c + S @ v).tolist(), "cov_over_sigma_on_u": float((a * c + S @ v) @ u / sg), "group_differential": g.tolist(), "group_differential_norm": float(np.linalg.norm(cen(g))), "group_differential_on_u": float(g @ u),
                          "sum_w": float(v.sum()), "band_part_of_silence_minus_pool_mean_in_sigma": float((-90. - L.mean((0, 1))) @ v / sg), "band_part_of_25Hz_hum_minus_pool_mean_in_sigma": float((lh - L.mean((0, 1))) @ v / sg)}
    fit = lambda y, M: np.linalg.lstsq(M, y, rcond=None)[0]; r2 = lambda y, M: float(1 - ((y - M @ fit(y, M)) ** 2).sum() / (cen(y) ** 2).sum())
    fits = lambda M: {"coef": fit(Dm, M).tolist(), "R2": r2(Dm, M), "per_seed": [fit(y, M).tolist() for y in D]}
    out["fits_post_hoc"] = {"S beta and h": fits(np.c_[S @ beta, h]), "S d and c - S d": fits(np.c_[S @ d, c - S @ d]), "P12 c and rest of c": fits(np.c_[P12 @ c, c - P12 @ c]), "c": fits(c[:, None]),
                            "corr": {"S beta, drift": co(S @ beta, Dm), "S d, drift": co(S @ d, Dm), "h, drift": co(h, Dm), "h, S beta": co(h, S @ beta), "c, drift": co(c, Dm)}}
    out["fits_post_hoc"]["common level removed"] = centred_fits(D, Sc, cc, beta, Pc)
    rel = lambda x: {"corr": co(x, beta), "norm_ratio": float(np.linalg.norm(x) / np.linalg.norm(beta)), "corr_S": co(S @ x, S @ beta)}
    out["edit_operator"] = {"E": E.tolist(), "condition_number": float(np.linalg.cond(E)), "diagonal_range": [float(np.diag(E).min()), float(np.diag(E).max())], "largest_off_diagonal": float((E - np.diag(np.diag(E))).max()),
                            "d_against_beta": rel(d), "exactness |E beta - d|": float(np.abs(E @ beta - d).max())}
    g, se, pk = response(); d2 = d - g * pk; E2 = E - pk[:, None]; b2 = np.linalg.solve(E2, d2)
    dp = np.array(J["edit_slope_peak_restored"]); bp = np.linalg.solve(E, dp); cj = json.loads((TOP / "eq1_out/eq1_result.json").read_text())["model_check"]
    out["loudness"] = {"sum_d": float(d.sum()), "sum_beta": float(beta.sum()), "slope_all_bands_together": cj["slope of all bands together"], "response_error_of_beta_as_scored_max": float(np.abs(pk * beta.sum()).max()), "response_error_of_beta_if_renormalised_max": float(np.abs(pk * (beta.sum() - g)).max()),
                       "edit_slope_peak_restored": {"corr_with_d": co(dp, d), "norm_ratio_to_d": float(np.linalg.norm(dp) / np.linalg.norm(d)), "largest_difference": float(np.abs(dp - d).max()), "sum": float(dp.sum()), "corr_S": co(S @ bp, S @ beta), "corr_h": co(c - S @ bp, h), "w": bp.tolist()},
                       "M3_per_dB_of_gain": g, "se": se, "peak_dB_per_nominal_dB_of_edit": pk.tolist(), "largest_change_of_d_if_renormalised": float(np.abs(g * pk).max()), "largest_abs_d": float(np.abs(d).max()), "beta_if_edits_were_renormalised": {**rel(b2), "corr_h": co(c - S @ b2, h), "w": b2.tolist()}}
    sw = cen(S @ w); p, r = Pc @ sw, sw - Pc @ sw; sg = np.sqrt(w @ sw)
    out["W_design"] = {"in_plane_share": float(p @ p / (p @ p + r @ r)), "cos_in_plane_drift": co(p, Dm), "cos_response_drift": co(sw, Dm), "cos_in_out": co(p, r), "in_norm_per_sigma": float(np.linalg.norm(p) / sg), "out_norm_per_sigma": float(np.linalg.norm(r) / sg), "in_plane": p.tolist(), "out_of_plane": r.tolist()}
    out["ridge"] = {"rule": "smallest lambda whose rms fold residual is within 1 % of the best", "chosen": lam, "cv: norm of mean, rms norm per fold, mean on u": table, "norm_c": float(np.linalg.norm(cen(c)))}
    out |= {"d": d.tolist(), "beta": beta.tolist(), "b": b.tolist(), "h": h.tolist(), "c": c.tolist(), "S": S.tolist(), "P12": P12.tolist(), "P_centred": Pc.tolist(), "slope_direction": SLOPE.tolist(), "u_m3": u.tolist(), "u_Sbeta": unit(S @ beta).tolist(), "u_h": unit(h).tolist(), "prompts": order,
            "m3_drift_seeds": D.tolist(), "shuffled_drift_seeds": N.tolist(), "projection_on_u": {"m3_mean": pm, "m3_seeds": (cen(D) @ u).tolist(), "shuffled_seeds": (cen(N) @ u).tolist()}}
    X_ = out["errors"] = errors(Sc, cc, b, h, beta, Dm, Pc, E, out, l, q); ms, ns = cen(D) @ SLOPE, cen(N) @ SLOPE; g3 = np.array(out["pool"]["M3"]["group_differential"]); step = float(cen(Dm) @ cen(g3) / (cen(g3) @ cen(g3)))
    out["slopes"] = {"m3_seeds": ms.tolist(), "shuffled_seeds": ns.tolist(), "step_on_group_differential": step}; sB = step * float(cen(np.array(out["pool"]["B"]["group_differential"])) @ SLOPE); r2_ = lambda x: round(float(x), 2)
    t = out["contrast"] = contrast_sizes(l, q, arms, beta, Dm, Pc, {k: v["sigma"] for k, v in out["pool"].items()}, max(1., X_["b_error_fold_over_bootstrap"]), X_["se_of_slope_of_S_beta"] / X_["slope_of_S_beta"]); pk_ = f"PATH a_h/a_d={PATH_RATIO}"; r3 = lambda x: round(float(x), 3)
    out["gains"] = gains(l, q, real, beta, c, S, h, Dm, Pc, w)
    out["rules"] = {"gain_ratio_limit": 1.4, "max_own_gain_sd": 10., "min_size": r2_(.1 * ms.mean()), "common_drift": r2_(np.abs(ns).max()), "B_margin": r2_(abs(sB) / 2), "T_covariance": r3(max(t["SEL"]["T"], t["SHELF"]["T"])), "T_covariance_sd": r3(max(t["SEL"]["sd"], t["SHELF"]["sd"])), "T_path": r3(t[pk_]["T"]), "T_path_sd": r3(t[pk_]["sd"]), "T_far_above": .5, "ratio_limit": 1.8, "min_R2": .5,
                    "flag": {"bw30_below_hz": 200., "rms_below": .025, "rms_above": .5}, "max_flagged": 10, "n_boot": 4000, "boot_seed": 42}
    return out


def weights(C):
    return {"what": "all that the RD1 training code needs; reward = alpha * M3 + sum_b w[b] * L[b]", "units": "M3: raw head output; L: dB; w: M3 units per dB", "eq1_bands_sha256": sha(TOP / "eq1/eq1_bands.json"),
            "band_edges_hz": B.EDGES.tolist(), "edge_transition": B.TRANSITION, "sample_rate": B.SR, "n_fft": B.NFFT, "hop": B.HOP, "window": "numpy.hanning(8192)", "floor_power": B.FLOOR, "peak_after_normalisation": B.PEAK, "arms": {f"RD_{k}": v for k, v in C["arms"].items()}}


def write(p, x):
    with open(p, "w", encoding="utf-8", newline="\n") as f: json.dump(x, f, indent=1); f.write("\n")


if __name__ == "__main__":
    F = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE; K = build(); write(F / "rd1_constants.json", K); write(F / "rd1_weights.json", weights(K)); print("written")
