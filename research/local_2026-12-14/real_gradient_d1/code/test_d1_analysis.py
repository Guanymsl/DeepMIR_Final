"""Self-test of d1_analysis.py on SYNTHETIC vectors (no model).
usage: python test_d1_analysis.py <TemporalDiffusionNFT checkout>   (read-only import of tnft.credit)
Checks: (1) the weight re-implementation equals tnft.credit.credit_weights; (2) Gram-based quantities equal direct
computation with explicit vectors; (3) block designs reproduce exact components when weights are block-constant;
(4) the U-statistic is unbiased; (5) the sign-flip test is valid under H0; (6) cv_stats recovers the true
control-variate coefficient; (7) the RM-locality matrix equals a direct computation."""
import math, sys
import numpy as np
import torch
sys.path.insert(0, sys.argv[1])
from tnft.credit import credit_weights
import d1_analysis as da

rng = np.random.default_rng(20261214)
fails = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name, detail)
    ok or fails.append(name)


def tnft_weights(r, arm):
    rt = torch.tensor(r)
    if arm == "A3":
        w, _ = credit_weights(rt, method="standard", adv_clip=5., mapping="clip")
    elif arm == "A6":
        w, _ = credit_weights(rt, method="double_centered", strength=1., adv_clip=5., mapping="clip")
    else:
        w, _ = credit_weights(rt, method="double_centered", strength=1., adv_clip=5., mapping="clip",
                              placebo="temporal_permutation", seed=7)
    return w.double().numpy()


def synth(n=6, G=4, T=30, nb=6, P=300, structure=1.0):
    edges = [b * (T // nb) for b in range(nb + 1)]
    mu = rng.normal(size=(nb, P)) * structure
    labels, vecs, groups, D = [], [], [], {}
    for g in range(n):
        r = rng.normal(size=(G, T)) + rng.normal(size=(G, 1))
        r[:, edges[-2]:] += rng.normal() * 2
        m = np.ones((G, T), dtype=bool)
        ws = {a: tnft_weights(r, a) for a in da.ARMS}
        wb = {a: da.block_mean(ws[a], m, edges) for a in da.ARMS}
        d = mu[None] + rng.normal(size=(G, nb, P))
        D[g] = d
        for i in range(G):
            comps = {"null": rng.normal(size=P) * .1,
                     "glob": (wb["A3"][i] - .5) @ d[i],
                     "loc:A6": (wb["A6"][i] - wb["A3"][i]) @ d[i],
                     "loc:A6_perm": (wb["A6_perm"][i] - wb["A3"][i]) @ d[i]}
            for c, v in comps.items():
                labels.append((g, i, c, -1)); vecs.append(v)
            for b in range(nb):
                labels.append((g, i, "unit", b)); vecs.append(d[i, b])
        groups.append({"r": r, "mask": m, "wsec": ws})
    V = np.stack(vecs)
    data = {"gram": V @ V.T, "labels": labels, "block_edges": edges, "groups": groups, "checkpoint": "synthetic",
            "lambda_local": 1., "config": {"adv_clip": 5.}}
    return data, V, D


data, V, D = synth()
res = da.analyse(data)
check("1 weight re-implementation equals tnft.credit", res["weight_reimplementation_max_abs_err"] < 1e-9,
      "%.1e" % res["weight_reimplementation_max_abs_err"])
check("3 A3 block design equals exact component", res["block_approximation"]["A3_blk_vs_exact"] < 1e-6)
check("3 A6 block design equals exact component (block-constant synthetic)",
      res["block_approximation"]["A6_blk_vs_exact"] < 1e-6)

# 2. direct computation for the A3 design and the L design
S = da.Space(data)
idx = S.idx
def direct(name):
    return [sum(V[idx[(g, i, name, -1)]] for i in range(4)) for g in range(6)]
X, L = direct("glob"), direct("loc:A6")
e2 = np.mean([x @ x for x in X])
u = (sum(X[g] @ X[h] for g in range(6) for h in range(6) if g != h)) / 30
check("2 E||A3||^2 Gram vs direct", abs(res["estimators"]["A3"]["E_norm2"] - e2) < 1e-8 * e2)
check("2 ||E A3||^2_U Gram vs direct", abs(res["estimators"]["A3"]["mean_norm2_U"] - u) < 1e-8 * abs(e2))
cov = np.mean([x @ l for x, l in zip(X, L)]) - sum(X[g] @ L[h] for g in range(6) for h in range(6) if g != h) / 30
star = -cov / np.mean([l @ l for l in L])
check("2 lambda* Gram vs direct", abs(res["control_variate_fixed_scale_RB4a"]["lambda_star"]["value"] - star)
      < 1e-8 * max(1, abs(star)))
uS = sum(X[g] @ X[h] for g in range(6) for h in range(6) if g != h) / 30
uSL = sum(X[g] @ L[h] for g in range(6) for h in range(6) if g != h) / 30
kap = uSL / uS
check("2 RB4' kappa Gram vs direct", abs(res["scale_free_RB4prime"]["kappa"]["value"] - kap) < 1e-8 * max(1, abs(kap)))

# 7. locality matrix directly
Jd = np.zeros((6, 6, 6))
for g in range(6):
    r, m = data["groups"][g]["r"], data["groups"][g]["mask"]
    rb = da.block_mean(r, m, data["block_edges"])
    uu = np.mean([X[h] for h in range(6) if h != g], 0)
    for k in range(6):
        dev = rb[:, k] - rb[:, k].mean()
        for b in range(6):
            Jd[g, k, b] = (dev / 4) @ D[g][:, b] @ uu / np.linalg.norm(uu)
check("7 locality matrix Gram vs direct", np.abs(np.array(res["rm_locality_along_A3"]["J_mean"]) - Jd.mean(0)).max()
      < 1e-8 * np.abs(Jd).max())


# 4-6 with free vectors (Gram = identity)
class Free:
    def __init__(self, P):
        self.G = np.eye(P)
    def ip(self, a, b):
        return float(a @ b)


P = 50
F = Free(P)
mu = rng.normal(size=P) * .3
us = []
for _ in range(2000):
    Xs = [mu + rng.normal(size=P) for _ in range(6)]
    us.append(da.ustat(da.cross(F, Xs, Xs)))
se = np.std(us) / math.sqrt(len(us))
check("4 U-statistic unbiased for ||E X||^2", abs(np.mean(us) - mu @ mu) < 4 * se,
      "%.3f vs %.3f (se %.3f)" % (np.mean(us), mu @ mu, se))
ps = []
for _ in range(600):
    Xs = [rng.standard_t(3, size=P) for _ in range(6)]
    ps.append(da.signflip_p(da.cross(F, Xs, Xs)))
rate = np.mean(np.array(ps) <= .05)
check("5 sign-flip test valid under H0 (rate of p<=.05 <= 1/32 + MC error)", rate <= 1 / 32 + 3 * math.sqrt(.03 / 600),
      "%.3f" % rate)
eps_sd, eta_sd, a = 1., .8, .6
true = a * eps_sd ** 2 / (a ** 2 * eps_sd ** 2 + eta_sd ** 2)
Xs, Ls = [], []
for _ in range(3000):
    e = rng.normal(size=P) * eps_sd
    Xs.append(mu + e); Ls.append(-a * e + rng.normal(size=P) * eta_sd)
est = da.cv_stats(F, Xs, Ls)
check("6 cv_stats recovers the true control-variate coefficient", abs(est[0] - true) < .02,
      "%.3f vs %.3f" % (est[0], true))

# --- added for D1-ext: Monte Carlo sign-flip (n > 16) and group subsets
import d1_analysis as _da
rngx = np.random.default_rng(7)
Cnull = []
for rep_ in range(200):
    Y = rngx.normal(size=(20, 30))
    Cnull.append(_da.signflip_p(Y @ Y.T))
Cnull = np.array(Cnull)
check("5 MC sign-flip p valid under H0 (n=20)", abs((Cnull <= .1).mean() - .1) < .06 and Cnull.min() > 0,
      f"P(p<=.1)={(Cnull <= .1).mean():.3f}")
Y = rngx.normal(size=(20, 30)) + .6
check("5 MC sign-flip detects a mean (n=20)", _da.signflip_p(Y @ Y.T) < .01)
Y = rngx.normal(size=(12, 30)) + .2
C12 = Y @ Y.T
off = C12 - np.diag(np.diag(C12))
import itertools as _it
ex = np.mean([np.array((1.,) + s_) @ off @ np.array((1.,) + s_) >= off.sum() - 1e-12 * abs(off.sum())
              for s_ in _it.product((1., -1.), repeat=11)])
check("5 exact branch equals brute force (n=12)", abs(_da.signflip_p(C12) - ex) < 1e-12)
sub = _da.subset(data, [1, 3, 4])
full_idx = [k for k, l in enumerate(data["labels"]) if l[0] in (1, 3, 4)]
check("5 subset keeps the right Gram rows", np.array_equal(sub["gram"], np.asarray(data["gram"])[np.ix_(full_idx, full_idx)])
      and [l[0] for l in sub["labels"]][:1] == [0] and len(sub["groups"]) == 3)
r_sub = _da.analyse(sub)
check("5 analyse runs on a subset", r_sub["groups"] == 3)
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
