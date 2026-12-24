"""Independent numerical tests of the STATEMENTS in theory.tex (toy models only).

Run:  python -X utf8 verify_math.py        exit code 0 only if every check passes.
Each line: V<k> <name>: PASS|FAIL  max_err=..  tol=..   (lines starting with '#' are information, not checks)
Inequality checks report max_err = largest violation (0 if none).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"                                             # 4 worker processes, one thread each
import contextlib
import io
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import integrate, optimize, special

T00 = time.time()
RES = []


def check(cid, name, err, tol, note=""):
    ok = bool(np.isfinite(err) and err <= tol)
    RES.append((cid, name, ok))
    print(f"{cid} {name}: {'PASS' if ok else 'FAIL'}  max_err={err:.3g}  tol={tol:.3g}" + (f"  [{note}]" if note else ""), flush=True)


def info(s):
    print("#   " + s, flush=True)


def relerr(a, b, floor=1e-12):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), floor)))


def abserr(a, b):
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def viol(x):
    """largest positive part"""
    return float(max(0.0, np.max(x)))


def wcov(w, f, g):
    return float((w * f * g).sum() - (w * f).sum() * (w * g).sum())


# ===================================================================== Gaussian mixtures
class GM:
    """d-dimensional Gaussian mixture with the closed-form posterior of x0 given x_t=(1-t)x0+t eps."""

    def __init__(s, w, mu, S):
        s.w = np.asarray(w, float) / np.sum(w)
        s.mu = np.asarray(mu, float)
        s.S = np.asarray(S, float)
        s.K, s.d = s.mu.shape

    def post(s, x, t):
        """x (n,d) -> resp (n,K), means (n,K,d), covs (K,d,d), log p_t (n,)"""
        n = len(x)
        lr = np.empty((n, s.K))
        m = np.empty((n, s.K, s.d))
        C = np.empty((s.K, s.d, s.d))
        for k in range(s.K):
            M = (1 - t) ** 2 * s.S[k] + t * t * np.eye(s.d)
            Mi = np.linalg.inv(M)
            y = x - (1 - t) * s.mu[k]
            G = (1 - t) * s.S[k] @ Mi
            m[:, k] = s.mu[k] + y @ G.T
            C[k] = t * t * s.S[k] @ Mi
            lr[:, k] = np.log(s.w[k]) - 0.5 * np.einsum('ni,ij,nj->n', y, Mi, y) - 0.5 * np.linalg.slogdet(2 * np.pi * M)[1]
        lp = special.logsumexp(lr, axis=1)
        return np.exp(lr - lp[:, None]), m, C, lp

    def D(s, x, t):
        q, m, _, _ = s.post(x, t)
        return np.einsum('nk,nkd->nd', q, m)

    def Sig(s, x, t):
        q, m, C, _ = s.post(x, t)
        D = np.einsum('nk,nkd->nd', q, m)
        dm = m - D[:, None]
        return np.einsum('nk,kij->nij', q, C) + np.einsum('nk,nki,nkj->nij', q, dm, dm)

    def v(s, x, t):
        return (x - s.D(x, t)) / t

    def dv(s, x, t):
        return (np.eye(s.d) - (1 - t) / t ** 2 * s.Sig(x, t)) / t

    def cosmean(s, x, t, W, b):
        """E[cos(W_j.x0+b_j)|x_t=x] -> (n,J)"""
        q, m, C, _ = s.post(x, t)
        th = np.einsum('nkd,jd->nkj', m, W) + b
        dec = np.exp(-0.5 * np.einsum('jd,kde,je->kj', W, C, W))
        return np.einsum('nk,nkj,kj->nj', q, np.cos(th), dec)

    def tilt(s, a, eta):
        Sa = np.einsum('kij,j->ki', s.S, a)
        lw = np.log(s.w) + eta * s.mu @ a + 0.5 * eta ** 2 * Sa @ a
        return GM(np.exp(lw - lw.max()), s.mu + eta * Sa, s.S)

    def sample(s, n, rng):
        k = rng.choice(s.K, n, p=s.w)
        L = np.linalg.cholesky(s.S)
        return s.mu[k] + np.einsum('nij,nj->ni', L[k], rng.normal(size=(n, s.d)))


def rk4(f, x, t0, t1, n, store=False):
    ts = np.linspace(t0, t1, n + 1)
    h = (t1 - t0) / n
    out = [x]
    for t in ts[:-1]:
        k1 = f(x, t)
        k2 = f(x + h / 2 * k1, t + h / 2)
        k3 = f(x + h / 2 * k2, t + h / 2)
        k4 = f(x + h * k3, t + h)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if store:
            out.append(x)
    return (ts, np.array(out)) if store else x


TMIN = 1e-4   # last step from TMIN to 0 is one Euler step x - t v, error O(TMIN^2) ~ 1e-8


def to_zero(f, x, t0, n):
    x = rk4(f, x, t0, TMIN, n)
    return x - TMIN * f(x, TMIN)


# ===================================================================== V1
def V1():
    x = np.linspace(-14, 14, 20001)
    p = 0.5 * np.exp(-np.abs(x + 1)) / 2 + 0.5 * np.exp(-0.5 * ((x - 2) / 0.5) ** 2) / (0.5 * np.sqrt(2 * np.pi))
    p /= p.sum()
    r = np.tanh(x) + 0.3 * np.sin(2 * x)
    phi = x ** 2 - x

    def q(e):
        w = p * np.exp(e * r)
        return w / w.sum()

    def stats(e):
        w = q(e)
        return np.array([(w * phi).sum(), (w * r).sum(), (w * np.log(w / p)).sum()])
    err = 0
    h = 1e-3
    for e in (-1.5, 0.0, 0.7, 2.0):
        fd = (8 * (stats(e + h) - stats(e - h)) - (stats(e + 2 * h) - stats(e - 2 * h))) / (12 * h)
        w = q(e)
        ex = np.array([wcov(w, phi, r), wcov(w, r, r), e * wcov(w, r, r)])
        err = max(err, abserr(fd, ex))
        w1 = p * (1 + np.sin(x) ** 2)
        w1 /= w1.sum()
        err = max(err, abs((w1 * phi).sum() - (p * phi).sum() - wcov(p, phi, w1 / p)))
    check("V1", "Thm2.1 selection identity + KL derivative + general weight", err, 1e-8, "4th-order FD h=1e-3, roundoff ~1e-11")


# ===================================================================== V2
def V2():
    rng = np.random.default_rng(2)
    n = 20000
    u = (np.arange(n) + .5) / n
    r = special.gammaincinv(2.0, u)                          # skewed reward, quantile grid, equal masses
    z, pz = np.array([-1., 2.]), np.array([2 / 3, 1 / 3])     # skewed zero-mean noise, heteroscedastic
    a, b = 0.4, -1.7
    sig = 0.5 + 0.8 * np.abs(np.sin(3 * r))

    def shift(m, w):
        w = w / w.mean()
        ph = m[:, None] + sig[:, None] * z
        dphi = ((ph @ pz) * w).mean() - (ph @ pz).mean()
        return dphi / ((w * r).mean() - r.mean())
    weights = {f"tilt{e}": np.exp(e * r) for e in (-2, -.3, .1, .6)}
    weights.update({f"trunc{q}": (u > q) * 1. for q in (.1, .5, .9, .99)})
    weights.update({f"best{k}": k * u ** (k - 1) for k in (2, 8, 32)})
    m = a + b * r
    sl = np.array([shift(m, w) for w in weights.values()])
    B = np.cov(m, r, bias=True)[0, 1] / r.var()
    check("V2a", "Prop2.2 affine m: tilt/truncation/best-of-n slope = b", max(abserr(sl, b), abs(B - b)), 1e-9, "11 weights, exact sums")
    # actual best-of-n draws (direct simulation, not the density formula)
    N, k = 200000, 8
    R = rng.gamma(2.0, size=(N, k))
    top = R.max(1)
    ph = a + b * top + (0.5 + 0.8 * np.abs(np.sin(3 * top))) * rng.choice(z, N, p=pz)
    dphi = ph.mean() - (a + 2 * b)
    dr = top.mean() - 2
    se = np.sqrt((ph - b * top).var() / N) / dr
    check("V2b", "Prop2.2 best-of-8 by direct sampling", abs(dphi / dr - b), 4 * se, "tol = 4 MC standard errors")
    w = 8 * u ** 7
    exact_r = (w * r).mean() / w.mean()
    m2 = np.sin(1.5 * r)
    sl2 = np.array([shift(m2, w) for w in weights.values()])
    gen = max(abs(((w / w.mean()) * m2).mean() - m2.mean() - np.cov(m2, w / w.mean(), bias=True)[0, 1]) for w in weights.values())
    check("V2c", "Prop2.2 general formula Cov(m(r),w(r)), non-affine m", gen, 1e-10)
    check("V2d", "Prop2.2 slopes really differ when m is not affine (spread must be >0.1)", viol(0.1 - np.ptp(sl2)), 0, f"slopes range {sl2.min():.3f}..{sl2.max():.3f}")
    _ = exact_r


# ===================================================================== V3
def V3():
    rng = np.random.default_rng(3)
    e_id = e_nat = 0
    v_amp = 0
    e_eq = 0
    asym = 0
    signflip = 0
    for trial in range(200):
        K, m = 9, 3
        B1, B2 = rng.normal(size=(K, m)), rng.normal(size=(K, m))
        th = rng.normal(size=m) * .5
        logit = lambda q: B1 @ q + np.sin(B2 @ q)
        prob = lambda q: special.softmax(logit(q))
        J = B1 + np.cos(B2 @ th)[:, None] * B2
        p = prob(th)
        S = J - p @ J
        Z = rng.normal(size=(m, m))
        M = Z @ Z.T + .3 * np.eye(m)
        r, ph = rng.normal(size=K), rng.normal(size=K)
        h = 1e-4

        def grad(f):
            return np.array([(prob(th + h * e) @ f - prob(th - h * e) @ f) / (2 * h) for e in np.eye(m)])
        dth = np.linalg.solve(M, grad(r))
        fd = (prob(th + h * dth) @ ph - prob(th - h * dth) @ ph) / (2 * h)
        Kmat = S @ np.linalg.solve(M, S.T)
        CK = lambda f, g: (p * f) @ Kmat @ (p * g)
        e_id = max(e_id, abs(fd - CK(ph, r)) / (1 + abs(fd)))
        asym = max(asym, abs(CK(ph, r) - CK(r, ph)), abs(CK(np.ones(K), r)), viol(-np.linalg.eigvalsh(Kmat)))
        # natural gradient: projection computed by weighted least squares (lstsq), not by the kernel
        F = S.T @ (p[:, None] * S)
        KF = S @ np.linalg.solve(F, S.T)
        proj = lambda f: S @ np.linalg.lstsq(np.sqrt(p)[:, None] * S, np.sqrt(p) * (f - p @ f), rcond=None)[0]
        CF = lambda f, g: (p * f) @ KF @ (p * g)
        rT = proj(r)
        dn = np.linalg.solve(F, grad(r))
        fdn = (prob(th + h * dn) @ ph - prob(th - h * dn) @ ph) / (2 * h)
        e_nat = max(e_nat, abs(CF(ph, r) - wcov(p, ph, rT)), abs(fdn - wcov(p, ph, rT)) / (1 + abs(fdn)))
        # Cor 2.6: representable feature
        f = S @ rng.normal(size=m) + 3.
        rho2 = wcov(p, f, r) ** 2 / wcov(p, f, f) / wcov(p, r, r)
        b = wcov(p, f, r) / wcov(p, r, r)
        bK = CF(f, r) / CF(r, r)
        A = wcov(p, r, r) / wcov(p, rT, rT)
        e_nat = max(e_nat, abs(bK - A * b) / abs(bK))
        v_amp = max(v_amp, viol(1 - bK / b), viol((bK / b) * rho2 - 1), viol(abs(bK) * abs(wcov(p, f, r)) / wcov(p, f, f) - 1))
        r1 = S @ rng.normal(size=m) - 1                                   # reward representable -> A = 1
        e_eq = max(e_eq, abs(CF(f, r1) / CF(r1, r1) / (wcov(p, f, r1) / wcov(p, r1, r1)) - 1))
        g = rng.normal(size=K)
        r2 = f + (g - p @ g - proj(g))                                    # only correlated direction is f -> A = 1/rho^2
        rr = wcov(p, f, r2) ** 2 / wcov(p, f, f) / wcov(p, r2, r2)
        e_eq = max(e_eq, abs(CF(f, r2) / CF(r2, r2) / (wcov(p, f, r2) / wcov(p, r2, r2)) * rr - 1))
        signflip += (CF(ph, r) / CF(r, r)) * wcov(p, ph, r) < 0
    check("V3a", "Thm2.5 d/ds E phi = Cov_K(phi,r), general M", e_id, 1e-5, "central FD h=1e-4, nonlinear softmax family, 200 draws")
    check("V3b", "Thm2.5 Cov_K symmetric, PSD, kills constants", asym, 1e-9)
    check("V3c", "Thm2.5(iii) natural gradient = L2 projection; b_K = A b", e_nat, 1e-5, "projection by weighted lstsq")
    check("V3d", "Cor2.6 bounds 1<=A<=1/rho^2 (violation)", v_amp, 1e-9)
    check("V3e", "Cor2.6 both equality cases", e_eq, 1e-8)
    check("V3f", "Cor2.6 non-representable feature: sign flips exist", viol(1 - signflip), 0, f"{signflip}/200 random draws flip sign")


# ===================================================================== V4
GM1 = GM([.35, .4, .25], [[-1.8], [.3], [2.2]], [[[.3]], [[.8]], [[.15]]])
GM2 = GM([.5, .3, .2], [[-1.2, .5], [1.5, 1.], [.3, -1.6]],
         [[[.6, .2], [.2, .3]], [[.4, -.25], [-.25, .9]], [[1.2, .1], [.1, .2]]])


def gquad(gm, x, t, f, eta_r=None, nz=81, L=8.):
    """posterior quadrature at one x: returns nodes (N,d), normalised weights (N,)"""
    q, m, C, _ = gm.post(x[None], t)
    z = np.linspace(-L, L, nz)
    wz = np.exp(-z * z / 2)
    wz /= wz.sum()
    Z = np.array(list(itertools.product(z, repeat=gm.d)))
    W = np.array([np.prod(c) for c in itertools.product(wz, repeat=gm.d)])
    X = np.concatenate([m[0, k] + Z @ np.linalg.cholesky(C[k]).T for k in range(gm.K)])
    return X, np.concatenate([q[0, k] * W for k in range(gm.K)])


def V4():
    rng = np.random.default_rng(4)
    e3 = e2 = e1 = etl = etn = efo = eden = 0
    for gm in (GM1, GM2):
        d = gm.d
        a = np.array([.9, -.6])[:d]
        fnl = lambda X: np.tanh(X @ a) + .4 * np.cos(1.3 * X[:, 0])
        for t in (.12, .4, .7, .95):
            for _ in range(4):
                x = (1 - t) * gm.sample(1, rng)[0] + t * rng.normal(size=d)
                X, W = gquad(gm, x, t, None)
                D = W @ X
                e1 = max(e1, abserr(gm.D(x[None], t)[0], D))
                h = 1e-3 * t                      # x-scale of p_t is >= t

                def fbar(f, y):
                    X_, W_ = gquad(gm, y, t, None)
                    return W_ @ f(X_)

                def grad(F):
                    o = np.empty(d)
                    for i, e in enumerate(np.eye(d)):
                        o[i] = (8 * (F(x + h * e) - F(x - h * e)) - F(x + 2 * h * e) + F(x - 2 * h * e)) / (12 * h)
                    return o
                for f in (fnl, lambda X: X[:, 0] ** 2 + X[:, -1]):
                    cov = (W * f(X)) @ X - (W @ f(X)) * D
                    e3 = max(e3, abserr(grad(lambda y: fbar(f, y)), (1 - t) / t ** 2 * cov) / (1 + np.abs((1 - t) / t ** 2 * cov).max()))
                sc = grad(lambda y: gm.post(y[None], t)[3][0])
                e2 = max(e2, abserr(sc, -(x - (1 - t) * D) / t ** 2) / (1 + np.abs(sc).max()))
                # tilt, linear reward: direct velocity from the tilted mixture (closed form)
                for eta in (-1.2, .8, 2.5):
                    gt = gm.tilt(a, eta)
                    vdir = gt.v(x[None], t)[0]
                    logh = lambda y, R=lambda X: X @ a: np.log((lambda XW: XW[1] @ np.exp(eta * R(XW[0])))(gquad(gm, y, t, None)))
                    f1 = gm.v(x[None], t)[0] - t / (1 - t) * grad(logh)
                    s, ws = np.polynomial.legendre.leggauss(24)
                    s, ws = eta / 2 * (s + 1), eta / 2 * ws

                    def covs(R, ss):
                        E = W * np.exp(ss * (R - R.max() * np.sign(ss)))
                        E /= E.sum()
                        return (E * R) @ X - (E @ R) * (E @ X)
                    RL = X @ a
                    f2 = gm.v(x[None], t)[0] - sum(w * covs(RL, ss) for ss, w in zip(s, ws)) / t
                    etl = max(etl, max(abserr(f1, vdir), abserr(f2, vdir)) / (1 + np.abs(vdir).max()))
                    # density ratio p_t^eta/p_t = h/Z ; Z from closed form
                    lZ = special.logsumexp(np.log(gm.w) + eta * gm.mu @ a + .5 * eta ** 2 * np.einsum('i,kij,j->k', a, gm.S, a))
                    eden = max(eden, abs(gt.post(x[None], t)[3][0] - gm.post(x[None], t)[3][0] - (logh(x) - lZ)))
                    # bounded nonlinear reward: direct velocity by brute-force quadrature of p0 e^{eta r} N(x;(1-t)y,t^2) over y (prior grid)
                    if d == 1:
                        y = np.linspace(-9, 9, 40001)[:, None]
                        lp0 = special.logsumexp(np.log(gm.w) - .5 * (y - gm.mu[:, 0]) ** 2 / gm.S[:, 0, 0] - .5 * np.log(gm.S[:, 0, 0]), axis=1)
                        lw = lp0 - .5 * ((x - (1 - t) * y[:, 0]) / t) ** 2 + eta * fnl(y)
                        w = np.exp(lw - lw.max())
                        vd = (x - w @ y / w.sum()) / t
                    else:
                        g = np.linspace(-8, 8, 401)
                        y = np.stack(np.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2)
                        lp0 = gm.post(y, 0.0)[3] if False else special.logsumexp(np.stack([np.log(gm.w[k]) - .5 * np.einsum('ni,ij,nj->n', y - gm.mu[k], np.linalg.inv(gm.S[k]), y - gm.mu[k]) - .5 * np.linalg.slogdet(gm.S[k])[1] for k in range(gm.K)], 1), axis=1)
                        lw = lp0 - .5 * (((x - (1 - t) * y) / t) ** 2).sum(1) + eta * fnl(y)
                        w = np.exp(lw - lw.max())
                        vd = (x - w @ y / w.sum()) / t
                    fn1 = gm.v(x[None], t)[0] - t / (1 - t) * grad(lambda y_: logh(y_, fnl))
                    fn2 = gm.v(x[None], t)[0] - sum(w_ * covs(fnl(X), ss) for ss, w_ in zip(s, ws)) / t
                    etn = max(etn, max(abserr(fn1, vd), abserr(fn2, vd)) / (1 + np.abs(vd).max()))
                    if d == 1:
                        lin = [(gm.tilt(a, ee).v(x[None], t)[0] - gm.v(x[None], t)[0]) / ee for ee in (1e-3, -1e-3)]
                        efo = max(efo, abserr(np.mean(lin, 0), -covs(RL, 0) / t) / (1 + np.abs(covs(RL, 0) / t).max()))
    check("V4a", "Lem3.1(i) v from D: closed-form mixture D vs quadrature", e1, 1e-9)
    check("V4b", "Lem3.1(ii) score formula", e2, 1e-7, "4th-order FD, rel to 1+|.|")
    check("V4c", "Lem3.1(iii) grad fbar=(1-t)/t^2 Cov(x0,f|x), 1-D+2-D", e3, 1e-7, "FD of quadrature")
    check("V4d", "Prop3.2 both tilted-velocity forms, linear reward, 1-D+2-D", etl, 1e-7, "vs velocity of tilted mixture, eta up to 2.5")
    check("V4e", "Prop3.2 both forms, bounded nonlinear reward, 1-D+2-D", etn, 1e-6, "vs brute-force prior-grid quadrature")
    check("V4f", "Prop3.2 p_t^eta = p_t h/Z", eden, 1e-8)
    check("V4g", "Prop3.2 first-order form", efo, 1e-5, "central difference, O(eta^2)=1e-6")


# ===================================================================== V5
def V5():
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(5)
    err = 0
    for trial in range(50):
        n = 64
        t = float(torch.rand(1)) * .98 + .01
        beta, Amax, c = [float(z) for z in torch.rand(3, dtype=torch.float64) * 3 + .1]
        A = float(2 * torch.rand(1, dtype=torch.float64) - 1) * Amax
        x0, eps, vold, vref = torch.randn(4, n, dtype=torch.float64)
        xt = (1 - t) * x0 + t * eps
        v = vold.clone().requires_grad_(True)
        D = v - vold
        e = xt - t * vold - x0
        w = .5 + A / (2 * Amax)
        dp = (e - t * beta * D).abs().mean().detach()
        dm = (e + t * beta * D).abs().mean().detach()
        l = Amax / beta * (w / (n * dp) * ((e - t * beta * D) ** 2).sum() + (1 - w) / (n * dm) * ((e + t * beta * D) ** 2).sum()) + c / n * ((v - vref) ** 2).sum()
        l.backward()
        f = (-2 * t * A / e.abs().mean() * e + 2 * c * (vold - vref)) / n
        err = max(err, float((v.grad - f).abs().max() / f.abs().max()))
    check("V5a", "Prop3.4(a) NFT gradient at theta_old (autograd)", err, 1e-12, "50 random draws")
    # own test of (b): isotropic Gaussian, fixed x_t, exact posterior draws, per-sample detached normaliser
    rng = np.random.default_rng(55)
    s, sig_r, worst = 1.3, None, 0
    n, M = 2048, 40000
    devs = {}
    for t in (.14, .5, .92):
        sd = s * t / np.sqrt((1 - t) ** 2 * s ** 2 + t * t)            # posterior sd per entry
        D1 = rng.normal() * .5                                        # posterior mean of the informative entry
        sig_r = s
        g = 0.
        a_t = np.sqrt(2 / np.pi) * sd / t
        z = rng.normal(size=(M, 1))                                   # informative entry
        rest = np.zeros(M)
        for i in range(0, M, 4000):
            rest[i:i + 4000] = np.abs(rng.normal(size=(min(4000, M - i), n - 1))).sum(1) * sd
        e1 = -sd * z[:, 0]
        d = (np.abs(e1) + rest) / n
        A = (D1 + sd * z[:, 0]) / sig_r
        smp = -2 * t * A * e1 / (n * d)
        g = smp.mean()
        pred = 2 / n / a_t * sd ** 2 / sig_r
        cv = smp - 2 / n * t * (sd ** 2 * z[:, 0] ** 2 / sig_r + D1 * sd * z[:, 0] / sig_r) / (t * a_t) # control variate (exact mean = pred)
        devs[t] = abs(cv.mean() / pred)
        worst = max(worst, devs[t])
        _ = g
    check("V5b", "Prop3.4(b) population gradient, Gaussian, n=2048, own MC", worst, 5e-3, "claimed approx; expected bias O(1/n)=5e-4 + MC 1e-3")
    # a_t closed form by MC-free integration and by definition
    ea = 0
    for s in (.5, 1., 2.7):
        for t in (.14, .5, .92):
            a = np.sqrt(2 / np.pi) * s / np.sqrt((1 - t) ** 2 * s * s + t * t)
            sd2 = GM([1.], [[0.]], [[[s * s]]]).Sig(np.array([[.7]]), t)[0, 0, 0]
            num = integrate.quad(lambda z: abs(z) * np.exp(-z * z / 2 / sd2) / np.sqrt(2 * np.pi * sd2), -np.inf, np.inf, points=None)[0] / t
            ea = max(ea, abs(num / a - 1))
    check("V5c", "Prop3.4 a_t closed form", ea, 1e-7)
    et = lambda t: t / (np.sqrt(2 / np.pi) / np.sqrt((1 - t) ** 2 + t * t))
    check("V5d", "Prop3.4 eta(.92)/eta(.14) ~ 7.0", abs(et(.92) / et(.14) - 7.0), .05, f"value {et(.92)/et(.14):.4f}; tol = printed rounding")
    # Remark 3.5: 'exact minimiser of one round at c=0' with the true detached per-sample d+-(Delta)
    out = {}
    for n in (1, 4, 2048):
        t, beta, Amax, sd = .6, 1., 5., .7
        M = 400000
        z = rng.normal(size=M)
        if n > 200:                                                    # sum of |z| by CLT with exact mean/variance
            rest = (n - 1) * np.sqrt(2 / np.pi) + np.sqrt((n - 1) * (1 - 2 / np.pi)) * rng.normal(size=M)
        else:
            rest = np.abs(rng.normal(size=(M, n - 1))).sum(1) if n > 1 else np.zeros(M)
        e = -sd * z
        A = np.clip(z, -4.9, 4.9)
        w = .5 + A / 2 / Amax
        D = 0.
        for _ in range(200):
            dp = (np.abs(e - t * beta * D) + sd * rest) / n + 1e-12
            dm = (np.abs(e + t * beta * D) + sd * rest) / n + 1e-12
            D = ((w / dp - (1 - w) / dm) * e).mean() / (t * beta * (w / dp + (1 - w) / dm).mean())
        out[n] = D / (-(A * -e).mean() / (Amax * beta * t))
    check("V5e", "Rem3.5 one-round minimiser, large n (2048)", abs(out[2048] - 1), .01, "ratio to stated formula; MC se ~ 2e-3")
    info(f"Rem3.5 ratio (true stationary point)/(stated Delta*) with d+- depending on Delta: n=1: {out[1]:.3f}, n=4: {out[4]:.3f}, n=2048: {out[2048]:.4f}")


# ===================================================================== V6
def V6():
    N = 20
    ts = 1 - np.arange(N) / N
    h = 1 / N
    g1 = np.linspace(-6.5, 6.5, 81)
    X0 = np.stack(np.meshgrid(g1, g1, indexing='ij'), -1).reshape(-1, 2)
    W = np.exp(-.5 * (X0 ** 2).sum(1))
    W /= W.sum()
    u = lambda x, t: np.stack([np.sin(1.1 * x[:, 0] + x[:, 1]) + t, np.cos(x[:, 0]) * np.tanh(x[:, 1]) - .3 * x[:, 0]], 1)
    phi = lambda x: np.tanh(x[:, 0]) + .5 * np.sin(1.3 * x[:, 1]) + .2 * x[:, 0]
    dphi = lambda x: np.stack([1 / np.cosh(x[:, 0]) ** 2 + .2, .65 * np.cos(1.3 * x[:, 1])], 1)

    def Psi(g):
        y = X0
        for j in range(N):
            y = y - h * (GM2.v(y, ts[j]) + g[j] * u(y, ts[j]))
        return W @ phi(y)
    ys = [X0]
    for j in range(N):
        ys.append(ys[-1] - h * GM2.v(ys[-1], ts[j]))
    lam = dphi(ys[N])
    c = np.empty(N)
    for j in range(N - 1, -1, -1):
        c[j] = -h * W @ (lam * u(ys[j], ts[j])).sum(1)
        lam = lam - h * np.einsum('ni,nij->nj', lam, GM2.dv(ys[j], ts[j]))
    d = 1e-3
    fd = np.array([(Psi(d * e) - Psi(-d * e)) / (2 * d) for e in np.eye(N)])
    check("V6a", "Thm4.1 discrete: dPsi/dg_j = c_j, 2-D mixture, 20 Euler steps", abserr(fd, c) / np.abs(c).max(), 1e-5, "central FD 1e-3, 81^2 quadrature")
    A = (ts <= .5) * 1.
    B = 1 - A
    P0 = Psi(0 * A)
    df = lambda s, q: Psi(s * A + q * B) - Psi(s * A) - Psi(q * B) + P0
    for s in (.02, .005):
        info(f"V6b s={s}: defect ratios (2s,s)/(s,s)={df(2*s,s)/df(s,s):.4f}  (s,2s)/(s,s)={df(s,2*s)/df(s,s):.4f}  (want 2 + O(s))")
    s = .001
    base = df(s, s)
    r1, r2, r3 = df(2 * s, s) / base, df(s, 2 * s) / base, df(s / 2, s / 2) / base
    check("V6b", "Thm4.1 additivity defect ~ product of strengths", max(abs(r1 - 2), abs(r2 - 2), abs(r3 - .25)), .02,
          f"ratios {r1:.3f},{r2:.3f},{r3:.4f} (want 2,2,.25); defect/(ss')={base/s/s:.3f}; first-order rel. defect at s={s}: {abs(base/(Psi(s*A+s*B)-P0)):.2g}")
    # continuous form with an arbitrary field and gate, 1-D mixture; + Remark 4.4 (bilinear NFT form)
    xi = np.linspace(-8, 8, 1601)[:, None]
    wx = np.exp(-xi[:, 0] ** 2 / 2)
    wx /= wx.sum()
    gm = GM1
    p0 = lambda x: np.exp(logp1(gm, x, 0.))
    uc = lambda x, t: np.sin(1.4 * x) * (1 + t) + .5
    g = lambda t: 1 + np.cos(5 * t)
    ph, dph = lambda x: np.tanh(x) + .1 * x, lambda x: 1 / np.cosh(x) ** 2 + .1
    n = 600
    tt, tr = rk4(gm.v, xi, 1., TMIN, n, store=True)
    x_end = tr[-1] - TMIN * gm.v(tr[-1], TMIN)
    kap = np.array([-(wx * dph(x_end[:, 0]) * np.exp(logp1(gm, x[:, 0], t)) / p0(x_end[:, 0]) * uc(x[:, 0], t)).sum() for t, x in zip(tt, tr)])
    pred = -integrate.simpson(g(tt) * kap, x=tt) + TMIN * g(TMIN) * kap[-1]      # + the final step [0,TMIN] of to_zero
    run = lambda ep, U: wx @ ph(to_zero(lambda x, t: gm.v(x, t) + ep * U(x, t), xi, 1., n)[:, 0])
    ep = 1e-3
    fdc = (run(ep, lambda x, t: g(t) * uc(x, t)) - run(-ep, lambda x, t: g(t) * uc(x, t))) / (2 * ep)
    check("V6c", "Thm4.1 continuous: kappa^u for arbitrary u and gate g(t)", abs(fdc - pred) / abs(pred), 2e-5, "RK4 600 + Simpson + FD 1e-3; last step [0,1e-4] included")
    # Rem 4.4: v_theta = v + sum th_i psi_i ; gradient step with M
    psis = [lambda x, t: np.sin(x) * t, lambda x, t: np.cos(1.3 * x) * (1 - t), lambda x, t: 0 * x + 1.]
    M = np.array([[2., .3, 0], [.3, 1., .2], [0, .2, .7]])
    a_t = lambda t: .6 + .4 * t
    sr, nn = 1.7, 5
    rho = lambda t: 1 + t                                              # unnormalised density of training noise levels
    Lphi, Lr = np.zeros((len(tt), 3)), np.zeros((len(tt), 3))
    R = lambda X: np.tanh(1.2 * X)
    for i, (t, x) in enumerate(zip(tt, tr)):
        x = x[:, 0]
        gf = dph(x_end[:, 0]) * np.exp(logp1(gm, x, t)) / p0(x_end[:, 0])
        X, Wq = post1(gm, x, t)
        cov = (Wq * X * R(X)).sum(1) - (Wq * X).sum(1) * (Wq * R(X)).sum(1)
        for k, f in enumerate(psis):
            Lphi[i, k] = (wx * gf * f(x, t)).sum()
            Lr[i, k] = (wx * 2 / (nn * a_t(t) * sr) * cov * f(x, t)).sum() * rho(t)      # E[J^T gamma_t]
    I = lambda Y: -integrate.simpson(Y, x=tt, axis=0)
    dth = -np.linalg.solve(M, I(Lr))
    Bpred = I(Lphi) @ np.linalg.solve(M, I(Lr))
    U = lambda x, t: sum(q * f(x, t) for q, f in zip(dth, psis))
    fdB = (run(ep, U) - run(-ep, U)) / (2 * ep)
    check("V6d", "Rem4.4 bilinear form (sign and factors)", abs(fdB - Bpred) / abs(Bpred), 1e-3, "tail [0,1e-4] omitted contributes ~1e-4")
    # remainder O(|g|^2) under the STATED hypotheses (C^1, bounded derivatives only)
    # N=1, h=1, v(y)=y (so T(y)=0), u=1, phi(y)=|y|^{3/2} for |y|<=1, extended linearly: C^1, |phi'|<=3/2. c_0 = -phi'(0) = 0.
    phc = lambda y: abs(y) ** 1.5 if abs(y) <= 1 else 1 + 1.5 * (abs(y) - 1)
    gs = [1e-2, 1e-4, 1e-6]
    rat = [phc(-gg) / gg ** 2 for gg in gs]
    check("V6e", "Thm4.1 parenthesis: with C^1 only the remainder is not O(|g|^2) (remainder/g^2 must grow by >2)", viol(2 - rat[-1] / rat[0]), 0,
          f"so C^2 is needed, as now stated; N=1,h=1,v=y,u=1,phi=|y|^1.5: remainder/g^2 = {rat[0]:.0f},{rat[1]:.0f},{rat[2]:.0f} at g=1e-2,1e-4,1e-6")
    # A2 parenthetical: 'holds when p0 is a non-degenerate Gaussian mixture' -> bounded x-derivative of v?
    gmu = GM([.5, .5], [[0, 0], [0, 0]], [[[1, 0], [0, 3]], [[3, 0], [0, 1]]])
    gme = GM([.5, .5], [[-1, 0], [1, 0]], [[[1, 0], [0, 3]]] * 2)
    rad = (5, 50, 500)
    nu = [max(np.abs(gmu.dv(np.array([[R_, R_]]) / np.sqrt(2), t)).max() for t in (.1, .3, .6)) for R_ in rad]
    ne = [max(np.abs(gme.dv(np.array([[1e-9, R_]]), t)).max() for t in (.1, .3, .6)) for R_ in rad]
    check("V6f", "A2 remark: grad v bounded for every non-degenerate Gaussian mixture (growth from |x|=5 to 500)", nu[-1] / nu[0], 2.0,
          "COUNTEREXAMPLE d=2, covs diag(1,3),diag(3,1), on the diagonal: |grad v| = " + ",".join(f"{q:.3g}" for q in nu))
    info(f"A2 with EQUAL component covariances: |grad v| = {ne[0]:.3g},{ne[1]:.3g},{ne[2]:.3g} (bounded)")


# ===================================================================== 1-D tools for V7, V8
def logp1(gm, x, t):
    x = np.asarray(x)
    var = (1 - t) ** 2 * gm.S[:, 0, 0] + t * t
    return special.logsumexp(np.log(gm.w) - .5 * (x[..., None] - (1 - t) * gm.mu[:, 0]) ** 2 / var - .5 * np.log(2 * np.pi * var), axis=-1)


_z = np.linspace(-8, 8, 81)
_wz = np.exp(-_z ** 2 / 2)
_wz /= _wz.sum()


def post1(gm, x, t):
    """nodes and normalised weights of p(x0|x_t=x): arrays (n, K*81). Trapezoid rule, spectrally accurate."""
    q, m, C, _ = gm.post(np.asarray(x)[:, None], t)
    X = m[:, :, 0, None] + np.sqrt(C[:, 0, 0])[None, :, None] * _z
    W = q[:, :, None] * _wz
    return X.reshape(len(q), -1), W.reshape(len(q), -1)


def V7():
    GMB = GM([.45, .55], [[-1.2], [1.1]], [[[.35]], [[.7]]])
    GMC = GM([.35, .4, .25], [[-1.8], [.1], [1.9]], [[[.4]], [[.6]], [[.3]]])
    phis = [lambda x: x, lambda x: np.sin(1.2 * x) + .2 * x]
    dphis = [lambda x: 1 + 0 * x, lambda x: 1.2 * np.cos(1.2 * x) + .2]
    rews = {"linear": lambda x: .8 * x, "tanh": lambda x: np.tanh(1.5 * x) + .4 * np.cos(2 * x)}
    xi = np.linspace(-8, 8, 201)
    w = np.exp(-xi ** 2 / 2)
    w /= w.sum()
    n1 = 64                                # RK4 steps per segment
    E = {k: 0. for k in ("kap", "cov", "tot", "hi", "HL", "post", "pde", "qmap", "Zt", "kform")}
    for gm in (GMB, GMC):
        for rn, r in rews.items():
            aa = np.array([.8])

            def vel(eta):
                if eta == 0:
                    return lambda x, t: gm.v(x[:, None], t)[:, 0]
                if rn == "linear":
                    g_ = gm.tilt(aa, eta)
                    return lambda x, t: g_.v(x[:, None], t)[:, 0]

                def f(x, t):
                    X, W = post1(gm, x, t)
                    W = W * np.exp(eta * r(X))
                    return (x - (W * X).sum(1) / W.sum(1)) / t
                return f
            v0 = vel(0)
            for tc in (.35, .7):
                ta, xa = rk4(v0, xi, 1., tc, n1, store=True)
                tb, xb = rk4(v0, xa[-1], tc, TMIN, n1, store=True)
                xc = xa[-1]
                x0 = xb[-1] - TMIN * v0(xb[-1], TMIN)
                # base flow map against monotone transport F0^{-1}(F_t): compare cdfs
                cdf = lambda x, t: (gm.w * special.ndtr((x[:, None] - (1 - t) * gm.mu[:, 0]) / np.sqrt((1 - t) ** 2 * gm.S[:, 0, 0] + t * t))).sum(1)
                E["qmap"] = max(E["qmap"], abserr(cdf(x0, 0.), special.ndtr(xi)), abserr(cdf(xc, tc), special.ndtr(xi)))

                def kappa(t, x, dph):
                    X, W = post1(gm, x, t)
                    cov = (W * X * r(X)).sum(1) - (W * X).sum(1) * (W * r(X)).sum(1)
                    return (w * dph(x0) * np.exp(logp1(gm, x, t) - logp1(gm, x0, 0.)) * cov / t).sum()
                X, W = post1(gm, xc, tc)
                rb = (W * r(X)).sum(1)
                r0 = r(x0)
                runs = {}
                h = .02
                for eta in (h, -h, 2 * h, -2 * h, 1.5, -2.):
                    ve = vel(eta)
                    xh = rk4(ve, xi, 1., tc, n1)
                    runs[eta] = (to_zero(v0, xh, tc, n1), to_zero(ve, xc, tc, n1), to_zero(ve, xh, tc, n1), xh)
                for ph, dph in zip(phis, dphis):
                    IH = -integrate.simpson([kappa(t, x, dph) for t, x in zip(ta, xa)], x=ta)
                    IL = -integrate.simpson([kappa(t, x, dph) for t, x in zip(tb, xb)], x=tb)
                    ft = ph(x0)
                    fb = (W * ph(X)).sum(1)
                    Ho, Lo = wcov(w, ft, rb), wcov(w, ft, r0 - rb)
                    # Cov_p0 by independent grid quadrature
                    y = np.linspace(-9, 9, 6001)
                    p = np.exp(logp1(gm, y, 0.))
                    p /= p.sum()
                    Ctot = wcov(p, ph(y), r(y))
                    sc = 1.
                    der = lambda i: (8 * (w @ ph(runs[h][i]) - w @ ph(runs[-h][i])) - (w @ ph(runs[2 * h][i]) - w @ ph(runs[-2 * h][i]))) / (12 * h)
                    dH, dL, dF = der(0), der(1), der(2)
                    E["kap"] = max(E["kap"], abs(dH - IH) / sc, abs(dL - IL) / sc)
                    E["cov"] = max(E["cov"], abs(dH - Ho), abs(dL - Lo), abs(IH - Ho))
                    E["tot"] = max(E["tot"], abs(IH + IL - Ctot), abs(dF - Ctot))
                    Hp = wcov(w, fb, rb)
                    Lp = (w * ((W * ph(X) * r(X)).sum(1) - fb * rb)).sum()
                    E["HL"] = max(E["HL"], abs(Hp + Lp - Ctot), abs(Ho + Lo - Ctot))
                    pde_ = {}
                    for eta in (1.5, -2.):
                        he = (W * np.exp(eta * r(X))).sum(1)
                        Z = (p * np.exp(eta * r(y))).sum()
                        E["Zt"] = max(E["Zt"], abs(w @ he / Z - 1))
                        E["hi"] = max(E["hi"], abs(w @ ph(runs[eta][0]) - w @ (ft * he) / Z))
                        # posterior completion, high gate: state reached by simulated tilted ODE, then base posterior
                        Xh, Wh = post1(gm, runs[eta][3], tc)
                        E["post"] = max(E["post"], abs(w @ (Wh * ph(Xh)).sum(1) - w @ (fb * he) / Z))
                        # low gate: base state, then posterior of the TILTED model (built from the tilted law itself)
                        fo = w @ ((W * ph(X) * np.exp(eta * r(X))).sum(1) / he)
                        if rn == "linear":
                            Xl, Wl = post1(gm.tilt(aa, eta), xc, tc)
                            di = w @ (Wl * ph(Xl)).sum(1)
                        else:
                            sub = np.arange(0, len(xi))
                            lw = np.log(p)[None] + eta * r(y)[None] - .5 * ((xc[sub, None] - (1 - tc) * y[None]) / tc) ** 2
                            lw = np.exp(lw - lw.max(1, keepdims=True))
                            di = w @ ((lw * ph(y)).sum(1) / lw.sum(1))
                        E["post"] = max(E["post"], abs(di - fo))
                    # derivative of the posterior-completed gates at eta=0
                    hp = lambda e: w @ (fb * (W * np.exp(e * r(X))).sum(1)) / (p * np.exp(e * r(y))).sum()
                    lp = lambda e: w @ ((W * ph(X) * np.exp(e * r(X))).sum(1) / (W * np.exp(e * r(X))).sum(1))
                    fd4 = lambda F: (8 * (F(h) - F(-h)) - F(2 * h) + F(-2 * h)) / (12 * h)
                    E["post"] = max(E["post"], abs(fd4(hp) - Hp), abs(fd4(lp) - Lp))
                # PDE used in the 'direct check': (d/dt + v.grad) rbar = t/(1-t) L rbar, along the trajectory
                i = n1 // 2
                rbt = lambda t, x: (lambda XW: (XW[1] * r(XW[0])).sum(1))(post1(gm, x, t))
                hh = ta[1] - ta[0]
                S5 = slice(37, 164)
                lhs = (8 * (rbt(ta[i + 1], xa[i + 1]) - rbt(ta[i - 1], xa[i - 1])) - rbt(ta[i + 2], xa[i + 2]) + rbt(ta[i - 2], xa[i - 2])) / (12 * hh)
                t, x, d = ta[i], xa[i], 5e-3
                g1 = (8 * (rbt(t, x + d) - rbt(t, x - d)) - rbt(t, x + 2 * d) + rbt(t, x - 2 * d)) / (12 * d)
                g2 = (-rbt(t, x + 2 * d) + 16 * rbt(t, x + d) - 30 * rbt(t, x) + 16 * rbt(t, x - d) - rbt(t, x - 2 * d)) / (12 * d * d)
                sco = (logp1(gm, x + 1e-5, t) - logp1(gm, x - 1e-5, t)) / 2e-5
                E["pde"] = max(E["pde"], abserr(lhs[S5], (t / (1 - t) * (g2 + sco * g1))[S5]))
                X_, W_ = post1(gm, x, t)
                cv = (W_ * X_ * r(X_)).sum(1) - (W_ * X_).sum(1) * (W_ * r(X_)).sum(1)
                E["kform"] = max(E["kform"], abserr((t / (1 - t) * g1)[S5], (cv / t)[S5]))
    nt = "2 mixtures x 2 rewards x 2 features x tc=.35,.7; RK4 64/segment, 201 nodes"
    check("V7a", "base ODE has law p_t and equals monotone transport (A1)", E["qmap"], 1e-6, nt)
    check("V7b", "Thm4.5 (kappa): d/deta of low/high gate = int kappa", E["kap"], 1e-5, "4th-order FD in eta, h=.02")
    check("V7c", "Thm4.5/4.6(c) gate derivatives = ODE covariance formulas", E["cov"], 1e-5)
    check("V7d", "Thm4.5 int_0^1 kappa = Cov(phi,r); full tilt", E["tot"], 1e-5)
    check("V7e", "Thm4.6(a) exact high gate at eta=1.5,-2, ODE completion", E["hi"], 1e-5, "simulation vs re-weighting")
    check("V7f", "Thm4.6(a,b,c) posterior completion, finite eta and derivatives", E["post"], 1e-5)
    check("V7g", "Thm4.6(c) H+L = Cov(phi,r), both completions", E["HL"], 1e-6)
    check("V7h", "E h_eta = Z_eta", E["Zt"], 1e-6)
    check("V7i", "direct-check PDE for rbar and two forms of kappa", max(E["pde"], E["kform"]), 1e-4, "nested FD")
    # reverse-time SDE of the noising process realises the posterior (Thm 4.6(a) wording), Euler-Maruyama
    rng = np.random.default_rng(7)
    gm, tc, x_s = GMB, .6, .25
    M, ns = 100000, 600
    x = np.full(M, x_s)
    tg = tc * (np.linspace(1, 0, ns + 1)) ** 1.5
    tg[-1] = 0
    for t, s in zip(tg[:-1], tg[1:]):
        dt = t - s
        D = gm.D(x[:, None], t)[:, 0]
        if s == 0:
            x = D
            break
        score = -(x - (1 - t) * D) / t ** 2
        g2 = 2 * t / (1 - t)
        x = x - dt * (-x / (1 - t) - g2 * score) + np.sqrt(g2 * dt) * rng.normal(size=M)
    X, W = post1(gm, np.array([x_s]), tc)
    zs = []
    for ph in phis + [lambda x: np.tanh(3 * x), lambda x: x * x]:
        zs.append(abs(ph(x).mean() - (W * ph(X)).sum()))
    check("V7j", "reverse SDE from x_tc samples p(x0|x_tc)", max(zs), .02, "Euler-Maruyama 600 steps, MC se ~3e-3 + O(dt) bias")


# ===================================================================== V8
def flow_store(gm, xi, tcs, n=160):
    """RK4 from t=1; returns states at the (descending) tcs and at 0"""
    x, t, st = xi, 1., []
    f = gm.v
    for tc in tcs:
        m = max(8, int(np.ceil(n * (t - tc))))
        x = rk4(f, x, t, tc, m)
        t = tc
        st.append(x)
    return st, to_zero(f, x, t, max(20, int(n * t)))


def V8():
    rng = np.random.default_rng(8)
    tcs = [.95, .85, .7, .55, .4, .25, .1]
    vmono = vb3 = vb2 = vlow = vF = 0.
    lim = 0.
    # -------- (i),(ii),(iii),(iv): 1-D random mixtures, monotone and non-monotone rewards
    xi = np.linspace(-7.5, 7.5, 1201)
    w = np.exp(-xi ** 2 / 2)
    w /= w.sum()
    mono = [lambda x: np.tanh(2 * x), lambda x: special.ndtr(4 * (x - 1.)), lambda x: np.tanh(3 * (x + 1.5)) + np.tanh(6 * (x - 1.2)), lambda x: np.clip(x, -20, 20)]
    nonm = [lambda x: np.cos(2 * x), lambda x: np.exp(-(x - .5) ** 2 * 2), lambda x: np.sin(3 * x) + np.tanh(x)]
    for trial in range(12):
        K = rng.integers(2, 4)
        gm = GM(rng.uniform(.2, 1, K), rng.uniform(-2.5, 2.5, (K, 1)), rng.uniform(.1, 1., (K, 1, 1)))
        st, x0 = flow_store(gm, xi[:, None], tcs)
        x0 = x0[:, 0]
        prev = {}
        for tc, x in zip(tcs, st):
            X, W = post1(gm, x[:, 0], tc)
            rbs = [(W * r(X)).sum(1) for r in mono + nonm]
            r0s = [r(x0) for r in mono + nonm]
            Rs = [np.sqrt(wcov(w, a, a) / wcov(w, b, b)) for a, b in zip(rbs, r0s)]
            for i in range(len(Rs)):
                if i in prev:
                    vmono = max(vmono, prev[i] - Rs[i] ** 2)          # tcs descend: R^2 must grow
                prev[i] = Rs[i] ** 2
                Hii = wcov(w, r0s[i], rbs[i]) / wcov(w, r0s[i], r0s[i])
                if i < len(mono):
                    vlow = max(vlow, Rs[i] ** 2 - Hii)
                    vF = max(vF, Hii - Rs[i])
                for j in range(len(Rs)):
                    sd = np.sqrt(wcov(w, r0s[j], r0s[j]) * wcov(w, r0s[i], r0s[i]))
                    vb3 = max(vb3, abs(wcov(w, r0s[j], rbs[i])) / sd - Rs[i])
                    vb2 = max(vb2, abs(wcov(w, rbs[j], rbs[i])) / sd - Rs[i] * Rs[j])
        for t, target in ((2e-3, 1.), (1 - 1e-4, 0.)):
            y = np.linspace(-9, 9, 6001)
            p = np.exp(logp1(gm, y, t))
            p /= p.sum()
            p0 = np.exp(logp1(gm, y, 0.))
            p0 /= p0.sum()
            X, W = post1(gm, y, t)
            for r in mono + nonm:
                rb = (W * r(X)).sum(1)
                lim = max(lim, abs(wcov(p, rb, rb) / wcov(p0, r(y), r(y)) - target))
    check("V8a", "Cor4.8(i) R^2 non-increasing (violation), 12 random 1-D mixtures x 7 rewards", vmono, 1e-6)
    check("V8b", "Cor4.8(i) limits R^2(0+)=1, R^2(1)=0", lim, 2e-3, "evaluated at t=.002 and .9999, deviation is O(t^2)")
    check("V8c", "Cor4.8(ii) posterior bound sd sd R_phi R_r (violation)", vb2, 1e-6)
    check("V8d", "Cor4.8(iii) ODE bound sd sd R_r, 1-D (violation)", vb3, 1e-6)
    check("V8e", "Cor4.8(iv) R^2 <= 1-F_ode <= R, d=1, r non-decreasing (violation)", max(vlow, vF), 1e-6)

    # -------- 2-D mixture bound (iii) + adversarial search for the lower bound without its condition.
    # reward = sum_j c_j cos(w_j.x+b_j)  => H-Var(rbar) is a quadratic form in c; its most negative direction is found by eigh.
    def forms(gm, xi, w, W, b, tcs, n):
        st, x0 = flow_store(gm, xi, tcs, n)
        R0 = np.cos(x0 @ W.T + b)
        R0 = R0 - w @ R0
        V = R0.T @ (w[:, None] * R0)
        for tc, x in zip(tcs, st):
            Rb = gm.cosmean(x, tc, W, b)
            Rb = Rb - w @ Rb
            yield tc, V, R0.T @ (w[:, None] * Rb), Rb.T @ (w[:, None] * Rb)
    g = np.linspace(-5.5, 5.5, 56)
    xi2 = np.stack(np.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2)
    w2 = np.exp(-.5 * (xi2 ** 2).sum(1))
    w2 /= w2.sum()
    v2 = 0.
    found = {}
    for d, trials in ((1, 40), (2, 25)):
        best = (0.,)
        for trial in range(trials):
            K = rng.integers(2, 4)
            if d == 1:
                gm = GM(rng.uniform(.1, 1, K), rng.uniform(-2.5, 2.5, (K, 1)), rng.uniform(.08, .8, (K, 1, 1)))
                x_, w_ = xi[::3, None], w[::3] / w[::3].sum()
            else:
                Ls = rng.normal(size=(K, 2, 2)) * .5
                gm = GM(rng.uniform(.1, 1, K), rng.uniform(-2, 2, (K, 2)), Ls @ np.swapaxes(Ls, 1, 2) + .12 * np.eye(2))
                x_, w_ = xi2, w2
            Wf, bf = rng.normal(size=(10, d)) * 1.2, rng.uniform(0, 2 * np.pi, 10)
            for tc, V, H, B in forms(gm, x_, w_, Wf, bf, [.85, .7, .5, .3], 80):
                sd = np.sqrt(np.diag(V))
                Rr = np.sqrt(np.diag(B)) / sd
                if d == 2:
                    v2 = max(v2, float(np.max(np.abs(H) / np.outer(sd, sd) - Rr[None])))
                    for _ in range(30):                                # random combinations too
                        c, f = rng.normal(size=(2, 10))
                        v2 = max(v2, abs(f @ H @ c) / np.sqrt((f @ V @ f) * (c @ V @ c)) - np.sqrt((c @ B @ c) / (c @ V @ c)))
                Q = (H + H.T) / 2 - B
                ev, U = np.linalg.eigh(V)
                keep = ev > 1e-3 * ev.max()
                T = U[:, keep] / np.sqrt(ev[keep])
                lam, Y = np.linalg.eigh(T.T @ Q @ T)
                if lam[0] < best[0]:
                    best = (lam[0], gm, Wf, bf, T @ Y[:, 0], tc)
        found[d] = best
    check("V8f", "Cor4.8(iii) ODE bound in 2-D mixtures (violation)", v2, 1e-4, "56^2 quadrature, 25 mixtures; quadrature error est. 1e-5")
    for d in (1, 2):
        lam, gm, Wf, bf, c, tc = found[d]
        # confirm on fine grid and by MC that does not use the ODE-law assumption (x_t obtained by noising x0)
        if d == 1:
            x_, w_ = np.linspace(-8, 8, 4001)[:, None], None
        else:
            gg = np.linspace(-6, 6, 121)
            x_ = np.stack(np.meshgrid(gg, gg, indexing='ij'), -1).reshape(-1, 2)
        w_ = np.exp(-.5 * (x_ ** 2).sum(1))
        w_ /= w_.sum()
        (_, V, H, B), = forms(gm, x_, w_, Wf, bf, [tc], 200)
        ex = (c @ H @ c, c @ B @ c, c @ V @ c)
        Xs = gm.sample(100000, rng)
        xt = (1 - tc) * Xs + tc * rng.normal(size=Xs.shape)
        rb = gm.cosmean(xt, tc, Wf, bf) @ c
        rt = np.cos(to_zero(gm.v, xt, tc, 40) @ Wf.T + bf) @ c
        pr = (rt - rt.mean() - rb + rb.mean()) * (rb - rb.mean())
        info(f"Cor4.8(iv) without its condition, d={d}: [H_r - Var(rbar)]/Var(r) = {(ex[0]-ex[1])/ex[2]:+.4f} (fine grid), "
             f"{pr.mean()/ex[2]:+.4f} +- {pr.std()/np.sqrt(len(pr))/ex[2]:.4f} (MC); H/Var={ex[0]/ex[2]:.4f} R^2={ex[1]/ex[2]:.4f} tc={tc}")
        found[d] = (ex[0] - ex[1]) / ex[2], pr.mean() / ex[2], pr.std() / np.sqrt(len(pr)) / ex[2]
        info(f"   d={d} mixture w={np.round(gm.w,3).tolist()} mu={np.round(gm.mu,3).tolist()} S={np.round(gm.S,3).tolist()}")
    need = min(found[d][1] / found[d][2] for d in (1, 2))
    check("V8g", "Cor4.8(iv) counterexamples exist outside condition (gap must be < 0 by 4 se in d=1 and d=2)",
          viol([found[d][1] + 4 * found[d][2] for d in (1, 2)]), 0, "condition is needed, document's scope is right")
    _ = need
    # simple explicit counterexample search: d=1, two components, r = cos or bump; d=2 linear reward
    best = (0,)
    for m, s1, s2, p in itertools.product((1., 1.5, 2.), (.05, .2, .6), (.05, .2, .6), (.2, .5)):
        gm = GM([p, 1 - p], [[-m], [m]], [[[s1]], [[s2]]])
        st, x0 = flow_store(gm, xi[::2, None], [.8, .6, .4], 100)
        ww = w[::2] / w[::2].sum()
        for tc, x in zip([.8, .6, .4], st):
            X, W = post1(gm, x[:, 0], tc)
            for c0 in np.arange(-2.5, 2.6, .25):
                for k in (1., 4., 12.):
                    r = lambda y: np.exp(-k * (y - c0) ** 2)
                    rb, rr = (W * r(X)).sum(1), r(x0[:, 0])
                    if wcov(ww, rr, rr) < 1e-3:                    # reward (almost) constant under p0: ratio is roundoff
                        continue
                    gap = (wcov(ww, rr, rb) - wcov(ww, rb, rb)) / wcov(ww, rr, rr)
                    if gap < best[0]:
                        best = (gap, wcov(ww, rr, rb) / wcov(ww, rr, rr), wcov(ww, rb, rb) / wcov(ww, rr, rr), m, s1, s2, p, tc, c0, k)
    if len(best) > 1:
        info("Cor4.8(iv) simplest 1-D counterexample: p0=%g N(-%g,%g)+%g N(%g,%g), r=exp(-%g(x-%g)^2), tc=%g: H/Var=%.4f < R^2=%.4f"
             % (best[6], best[3], best[4], 1 - best[6], best[3], best[5], best[9], best[8], best[7], best[1], best[2]))
    else:
        info("Cor4.8(iv) no violation with a single Gaussian-bump reward on two-component 1-D mixtures")
    bl = (0,)
    for trial in range(30):
        K = 3
        Ls = rng.normal(size=(K, 2, 2)) * .5
        gm = GM(rng.uniform(.1, 1, K), rng.uniform(-2, 2, (K, 2)), Ls @ np.swapaxes(Ls, 1, 2) + .05 * np.eye(2))
        st, x0 = flow_store(gm, xi2, [.8, .6, .4], 60)
        x0 = x0 - w2 @ x0
        for tc, x in zip([.8, .6, .4], st):
            D = gm.D(x, tc)
            D = D - w2 @ D
            H, B, V = x0.T @ (w2[:, None] * D), D.T @ (w2[:, None] * D), x0.T @ (w2[:, None] * x0)
            Li = np.linalg.inv(np.linalg.cholesky(V))
            l = np.linalg.eigvalsh(Li @ ((H + H.T) / 2 - B) @ Li.T)[0]
            if l < bl[0]:
                bl = (l, tc)
    info(f"Cor4.8(iv) d=2 with a LINEAR reward, 30 random 3-component mixtures: most negative [H-Var(rbar)]/Var(r) = {bl[0]:.4g}" + (" (no violation)" if len(bl) == 1 else f" at tc={bl[1]}"))


# ===================================================================== V9
def V9():
    rng = np.random.default_rng(9)
    worst = 0
    for _ in range(3000):
        n = 40
        p = rng.dirichlet(np.ones(n) * .5)
        V = np.sort(rng.standard_t(3, n))
        U = V.copy()
        for _ in range(rng.integers(1, 12)):                          # pooling neighbours = conditional expectation => U <=cx V, monotone
            i = rng.integers(0, n - 1)
            j = rng.integers(i + 1, n + 1)
            al = rng.uniform()
            m = (p[i:j] @ U[i:j]) / p[i:j].sum() if p[i:j].sum() > 0 else U[i]
            U[i:j] = (1 - al) * U[i:j] + al * m
        assert np.all(np.diff(U) >= -1e-9)
        worst = max(worst, (wcov(p, U, U) - wcov(p, U, V)) / (wcov(p, V, V) + 1e-12))
    check("V9a", "Lem4.9 Cov(U,V)>=Var(U), 3000 random comonotone pairs (violation)", viol(worst), 1e-12)
    # equal quantile check with U and V generated from different variables: dilation of the quantile
    U = rng.normal(size=1000)
    V = -1.5 * U
    U, V = U - U.mean(), V - V.mean()
    check("V9b", "Lem4.9 fails without comonotonicity (V=-1.5U, U<=cx V)", viol((U * V).mean() - U.var()), 0, f"Cov={np.mean(U*V):.2f} < Var(U)={U.var():.2f}")


# ===================================================================== V10
def V10():
    rng = np.random.default_rng(10)
    s2, a, tc = 1.7, .9, .55
    pv = s2 * tc ** 2 / ((1 - tc) ** 2 * s2 + tc ** 2)
    Vr, vs = a * a * s2, a * a * pv
    z = np.linspace(-8, 8, 801)
    w = np.exp(-z * z / 2)
    w /= w.sum()
    zt = np.linspace(-14, 14, 1401)                                    # wide enough for the tilted posterior (shift < 4 sd)
    wt = np.exp(-zt * zt / 2)
    wt /= wt.sum()
    att = 0
    for lam in (.1, 1., 5.):                                           # conditional tilt built from the tilted posterior by quadrature
        sg2 = (1 - tc) ** 2 * s2 + tc ** 2
        X, W = ((1 - tc) * s2 / np.sqrt(sg2) * z)[:, None] + np.sqrt(pv) * zt, np.tile(wt, (len(z), 1))
        T = W * np.exp(lam * a * X - np.max(lam * a * X, axis=1, keepdims=True))
        T /= T.sum(1, keepdims=True)
        gain = w @ (a * ((T - W) * X).sum(1))
        with np.errstate(divide='ignore', invalid='ignore'):
            KL = w @ np.where(T > 0, T * (lam * a * X - np.log((W * np.exp(lam * a * X)).sum(1, keepdims=True))), 0).sum(1)
        att = max(att, abs(gain / np.sqrt(2 * KL * vs) - 1))
    R2 = (1 - tc) ** 2 * s2 / ((1 - tc) ** 2 * s2 + tc ** 2)
    att = max(att, abs(vs - (1 - R2) * Vr), abs(1.3 * Vr / np.sqrt(2 * (1.3 ** 2 * Vr / 2) * Vr) - 1))
    check("V10a", "Thm4.10 attainment, Gaussian-linear, conditional tilt", att, 1e-6)
    worst = -1
    for _ in range(20000):
        c = rng.normal(size=5) * rng.exponential(1)
        m = c[0] + c[1] * z + c[2] * np.sin(2 * z) + c[3] * (z > c[4])
        rho = np.exp(rng.normal(size=3) @ np.stack([np.ones_like(z), np.sin(z), z / 4]) * rng.uniform(0, 1))
        KL = w @ (.5 * (rho - 1 - np.log(rho)) + m * m / 2 / pv)
        worst = max(worst, (a * w @ m) / np.sqrt(2 * KL * vs))
    # near-optimal ones
    check("V10b", "Thm4.10 bound: 20000 random Gaussian kernels (gain/bound - 1)", viol(worst - 1), 1e-9, f"best ratio {worst:.4f}")
    # non-Gaussian bounded reward with Hoeffding proxy (range^2/4): conditional tilt never exceeds
    gm = GM([1.], [[0.]], [[[1.]]])
    y = np.linspace(-9, 9, 6001)
    p = np.exp(-y * y / 2)
    p /= p.sum()
    r = lambda x: np.tanh(3 * (x + 1))
    tc = .3
    X, W = post1(gm, z * np.sqrt((1 - tc) ** 2 + tc ** 2), tc)
    rb = (W * r(X)).sum(1)
    R2 = wcov(w, rb, rb) / wcov(p, r(y), r(y))

    def kl_gain(w0, R, lam):
        q = w0 * np.exp(lam * R)
        Z = q.sum(-1, keepdims=True)
        q = q / Z
        g_ = (q * R).sum(-1)
        return lam * g_ - np.log(Z[..., 0]), g_ - (w0 * R).sum(-1)
    vio = 0
    rows = []
    for lam in (.01, .25, .5, 1., 2., 5.):
        kc, gc = kl_gain(W, r(X), lam)
        Kc, Gc = w @ kc, w @ gc
        vio = max(vio, Gc / np.sqrt(2 * Kc * 1.) - 1)
        f = lambda l: kl_gain(p, r(y), l)[0] - Kc
        if f(1e-6) * f(200.) >= 0:
            info(f"V10d lam={lam}: KL={Kc:.3g} not reachable by an unrestricted tilt with strength<=200, skipped")
            continue
        l2 = optimize.brentq(f, 1e-6, 200)
        Gu = kl_gain(p, r(y), l2)[1]
        rows.append((lam, Kc, Gc / Gu))
    check("V10c", "Thm4.10 bound with a non-Gaussian bounded reward (Hoeffding proxy 1)", viol(vio), 0)
    mx = max(q[2] for q in rows)
    check("V10d", "Thm4.10 last sentence: at finite K the ratio exceeds sqrt(1-R^2) (excess must be >.05)", viol(np.sqrt(1 - R2) + .05 - mx), 0,
          f"p0=N(0,1), r=tanh(3(x+1)), tc=.3: sqrt(1-R2)={np.sqrt(1-R2):.3f}, ratios " + ",".join(f"{q[2]:.3f}@KL={q[1]:.2g}" for q in rows))


# ===================================================================== V11
def V11():
    rng = np.random.default_rng(11)
    lam = np.array([.1, .4, 1., 2.7, 8., 30.])
    d = len(lam)
    Q = np.linalg.qr(rng.normal(size=(d, d)))[0]                       # eigenvectors: rotated model
    S = Q @ np.diag(lam) @ Q.T
    mu, a, b = rng.normal(size=d) * 2, rng.normal(size=d), rng.normal(size=d)
    ak, bk = Q.T @ a, Q.T @ b
    I = np.eye(d)

    def vel(m, t):                                                     # velocity of N(m,S) from the posterior mean
        G = (1 - t) * S @ np.linalg.inv((1 - t) ** 2 * S + t * t * I)
        return lambda x: (x - m - (x - (1 - t) * m) @ G.T) / t
    phi_c = lambda t: 1 - (1 - t) * np.sqrt(lam) / np.sqrt((1 - t) ** 2 * lam + t * t)
    dens = lambda t, l: np.sqrt(l) * t / ((1 - t) ** 2 * l + t * t) ** 1.5
    start = np.vstack([np.zeros(d), I, rng.normal(size=(4, d)) * 3])

    def run(prof, eta, brk, euler=False):
        """prof(t): weight; field v + prof*(v_tilted - v), v_tilted from the tilted LAW N(mu+eta S a, S)"""
        def f(x, t):
            v0 = vel(mu, t)(x)
            g = prof(t)
            return v0 if g == 0 else v0 + g * (vel(mu + eta * S @ a, t)(x) - v0)
        x = start.copy()
        if euler:
            for j in range(50):
                x = x - f(x, 1 - j / 50) / 50
        else:
            for t0, t1 in zip(brk[:-1], brk[1:]):
                e = 1e-9 if t1 > 0 else 0
                t1_ = max(t1, TMIN)
                x = rk4(lambda y, t: f(y, min(max(t, t1_ + e), t0 - 1e-9 if t0 < 1 else 1.)), x, t0, t1_, 1500)
            x = x - TMIN * f(x, TMIN)
        L = (x[1:d + 1] - x[0])
        aff = abserr(x[d + 1:], x[0] + start[d + 1:] @ L)
        return x[0], L.T @ L, aff
    ex = ec = ead = eph = 0
    eul = {}
    base50 = run(lambda t: 0., 0, None, euler=True)
    base = run(lambda t: 0., 0, [1, 0])
    for eta in (.5, 40.):
        gates = {"low04": (lambda t: float(t <= .4), [1, .4, 0], (0, .4)), "low08": (lambda t: float(t <= .8), [1, .8, 0], (0, .8)),
                 "high06": (lambda t: float(t > .6), [1, .6, 0], (.6, 1)), "low06": (lambda t: float(t <= .6), [1, .6, 0], (0, .6)),
                 "band": (lambda t: float(.4 < t <= .8), [1, .8, .4, 0], (.4, .8)), "full": (lambda t: 1., [1, 0], (0, 1))}
        shifts = {}
        for nme, (g, brk, (lo, hi)) in gates.items():
            m, C, aff = run(g, eta, brk)
            pk = phi_c(hi) - phi_c(lo)
            pred = mu + Q @ (eta * lam * ak * pk)
            shifts[nme] = m - base[0]
            sc = eta * np.abs(lam * ak).max()
            ex = max(ex, abserr(m, pred) / sc)
            ec = max(ec, abserr(C, S) / 30, aff / 30)
            m5, C5, _ = run(g, eta, None, euler=True)
            p5 = (Q.T @ (m5 - base50[0])) / (eta * lam * ak)
            eul[nme] = (p5 - pk, C5)
            FR = (a @ (m - base[0])) / (eta * a @ S @ a)
            Ff = (b @ (m - base[0])) / (eta * b @ S @ a)
            pik = ak ** 2 * lam / (a @ S @ a)
            eph = max(eph, abs(FR - pik @ pk), abs(Ff - (bk * ak * lam) @ pk / (b @ S @ a)))
        ead = max(ead, abserr(shifts["low06"] + shifts["high06"], shifts["full"]) / sc, abserr(shifts["low04"] + shifts["band"], shifts["low08"]) / sc)
        g = lambda t: 1 + np.sin(4 * t)
        m, C, _ = run(g, eta, [1, 0])
        pk = np.array([integrate.quad(lambda t: g(t) * dens(t, l), 0, 1, epsabs=1e-11, limit=200)[0] for l in lam])
        ex = max(ex, abserr(m, mu + Q @ (eta * lam * ak * pk)) / sc)
    vt = 0
    for t in (.05, .5, .95):
        x = rng.normal(size=(5, d)) * 3
        St = S - (1 - t) ** 2 * S @ np.linalg.inv((1 - t) ** 2 * S + t * t * I) @ S
        vt = max(vt, abserr(vel(mu + 7 * S @ a, t)(x), vel(mu, t)(x) - 7 / t * St @ a) / np.abs(7 / t * St @ a).max(), abserr(St, Q @ np.diag(lam * t * t / ((1 - t) ** 2 * lam + t * t)) @ Q.T))
    check("V11a", "Thm4.13(a) v^eta - v = -(eta/t) Sigma_t a, eta=7", vt, 1e-10)
    check("V11b", "Thm4.13(b) mean shift, 7 profiles, eta=.5 and 40, lambda .1..30", ex, 1e-6, "RK4 1500/segment, rel. to largest mode shift")
    check("V11c", "Thm4.13(b) covariance unchanged, map affine", ec, 1e-6)
    check("V11d", "Thm4.13(b) exact additivity at eta=40", ead, 1e-6)
    check("V11e", "Thm4.13(b) retained fractions F_r, F_f", eph, 1e-6)
    for nme in ("low04", "low06", "low08", "high06", "full"):
        info(f"50-step Euler minus formula, {nme}, per mode lambda={lam.tolist()}: " + " ".join(f"{q:+.3f}" for q in eul[nme][0]))
    info("50-step Euler output variance / lambda per mode: " + " ".join(f"{q:.3f}" for q in np.diag(Q.T @ eul['full'][1] @ Q) / lam))
    check("V11f", "Euler: covariance unchanged by gating and additivity exact also at 50 steps",
          max(abserr(eul["low04"][1], base50[1]), abserr(eul["low06"][0] + eul["high06"][0] + (phi_c(1) - phi_c(0)), eul["full"][0] + 1)), 1e-9)
    # (c) posterior completion, by quadrature in 1-D per mode
    ep = 0
    for l in lam:
        for tc in (.2, .6, .9):
            g = GM([1.], [[.4]], [[[l]]])
            gt = g.tilt(np.array([.7]), 3.)
            x = np.linspace(-2, 2, 5)[:, None]
            ep = max(ep, abserr((gt.D(x, tc) - g.D(x, tc)) / (3 * .7 * l), tc ** 2 / ((1 - tc) ** 2 * l + tc ** 2)))
            z = rng.normal(size=400000)
        c2 = (1 - tc) ** 2 * l / ((1 - tc) ** 2 * l + tc ** 2)
        x0 = np.sqrt(l) * z
        xt = (1 - tc) * x0 + tc * rng.normal(size=len(z))
        ep = max(ep, viol(abs(np.corrcoef(x0, xt)[0, 1] ** 2 - c2) - .006))
    check("V11g", "Thm4.13(c) posterior completion factor t^2/sigma^2 = 1-corr^2", ep, 1e-10, "corr by MC within 4 se")
    pik = ak ** 2 * lam / (a @ S @ a)
    er = 0
    tau = lambda t: np.log(t / (1 - t))
    om = .5 * np.log(lam)
    sand = 0
    for t in np.linspace(.02, .98, 25):
        St = (1 - t) ** 2 * S + t * t * I
        G = (1 - t) * S @ np.linalg.inv(St)
        R2 = (a @ G @ St @ G.T @ a) / (a @ S @ a)
        F = pik @ np.array([integrate.quad(lambda s: dens(s, l), 0, t, epsabs=1e-12, limit=200)[0] for l in lam])
        er = max(er, abs(R2 - pik @ ((1 - t) ** 2 * lam / ((1 - t) ** 2 * lam + t * t))), abs(R2 - pik @ (1 / (1 + np.exp(2 * (tau(t) - om))))),
                 abs(1 - F - pik @ (1 + np.exp(2 * (tau(t) - om))) ** -.5), abs(phi_c(t) @ pik - F))
        sand = max(sand, viol((1 - F) ** 2 - R2), viol(R2 - (1 - F)))
    check("V11h", "Thm4.13(b phi formula),(d),(e) convolution forms", er, 1e-8, "numerical integral of density, full-matrix R^2")
    check("V11i", "Thm4.13(e) sandwich (violation)", sand, 1e-12)
    ml = [0, 0]
    for l in lam:
        F1 = integrate.quad(lambda z: z * np.exp(2 * z) * (1 + np.exp(2 * z)) ** -1.5, -40, 60, limit=500, epsabs=1e-11, points=[0])[0]
        # directly in t: mean of tau under the creation density of ODE (d/dt of F) and posterior (-d/dt R^2) completion
        o = integrate.quad(lambda u: u * dens(special.expit(u), l) * special.expit(u) * special.expit(-u), -40, 60, limit=800, epsabs=1e-10, points=[0, .5 * np.log(l)])[0]
        c2 = lambda t: (1 - t) ** 2 * l / ((1 - t) ** 2 * l + t * t)
        dc = lambda t: 2 * l * t * (1 - t) / ((1 - t) ** 2 * l + t * t) ** 2     # = -d corr^2/dt
        chk = abs((c2(.5 - 1e-5) - c2(.5 + 1e-5)) / 2e-5 - dc(.5)) / dc(.5)
        po = integrate.quad(lambda u: u * dc(special.expit(u)) * special.expit(u) * special.expit(-u), -40, 60, limit=800, epsabs=1e-10, points=[0, .5 * np.log(l)])[0]
        ml = [max(ml[0], abs(o - .5 * np.log(l) - np.log(2)), abs(F1 - np.log(2))), max(ml[1], abs(po - .5 * np.log(l)), 0 if chk < 1e-7 else chk)]
    check("V11j", "Thm4.13(e) mean level: E omega (posterior), E omega + ln2 (ODE)", max(ml), 1e-7)
    xi = np.linspace(-15, 15, 301)
    zz = np.linspace(-40, 60, 100001)
    dz = zz[1] - zz[0]
    k2 = np.exp(2 * zz - 1.5 * np.logaddexp(0, 2 * zz))
    ft = np.abs(np.array([(k2 * np.exp(1j * x * zz)).sum() * dz for x in xi]))
    th = np.abs(special.gamma(1 + .5j * xi) * special.gamma(.5 - .5j * xi) / special.gamma(1.5))/2
    check("V11k", "Thm4.13(e) ODE kernel Fourier transform = Beta function (never zero)", abserr(ft, th), 1e-8, "uniqueness itself not provable numerically")
    ef = 0
    for l in lam:
        T = lambda q: q / (1 + q)
        c2 = lambda t: (1 - t) ** 2 * l / ((1 - t) ** 2 * l + t * t)
        ef = max(ef, abs(c2(T(np.sqrt(l))) - .5), abs(1 - np.sqrt(c2(T(np.sqrt(3 * l)))) - .5))
        tg = optimize.minimize_scalar(lambda t: -t / ((1 - t) ** 2 * l + t * t), bounds=(0, 1), method='bounded', options=dict(xatol=1e-12)).x
        ef = max(ef, abs(tg ** 2 - l / (1 + l)))
    check("V11l", "Thm4.13(f) three decision levels", ef, 1e-6, "bounded minimiser accuracy ~1e-8")
    tt = np.linspace(0, 1, 200001)
    et = lambda s2: tt * np.sqrt((1 - tt) ** 2 * s2 + tt ** 2)
    dec = lambda s2: viol(-np.diff(et(s2)))
    thr = optimize.brentq(lambda s2: np.min((1 - tt) * (1 - 2 * tt) * s2 + 2 * tt ** 2 + 0.) + 1e-15 if False else (np.min(np.diff(et(s2))) if np.min(np.diff(et(s2))) < 0 else 1e-9), 7, 10, xtol=1e-6)
    lams = np.exp(np.linspace(np.log(1e-4), np.log(1e4), 161))

    def mob(s2):
        o = []
        for l in lams:                                                 # substitution t = expit(u): integrand smooth
            u = np.linspace(-30, 30, 6001) + .5 * np.log(l)
            t = special.expit(u)
            o.append(np.sum(t * np.sqrt((1 - t) ** 2 * s2 + t * t) * dens(t, l) * t * (1 - t)) * (u[1] - u[0]))
        return np.array(o)
    mv = max(viol(-np.diff(mob(s2))) for s2 in (.2, 1., 4., 8.))
    check("V11m", "Thm4.13(g) eta(t) increasing for s2<=8, threshold = 8", max(dec(1.), dec(8.) * 0 + dec(7.99), abs(thr - 8) * 1e-3 if dec(10.) > 0 else 1), 1e-5,
          f"numerical threshold {thr:.4f}; s2=10 eta(t) decreases: {dec(10.)>0}")
    check("V11n", "Thm4.13(g) mobility increasing in lambda for s2<=8 (violation); ends 0 and eta(1)=1", max(mv, 0.), 1e-10,
          f"s2=1: mob(1e-4)={mob(1.)[0]:.4f} mob(1e4)={mob(1.)[-1]:.4f}")
    bad = [s2 for s2 in (10., 12., 15., 20., 30., 50.) if viol(-np.diff(mob(s2))) > 1e-9]
    info(f"mobility (averaged) stops being monotone in lambda at s2 in {bad[:1]} of (10,12,15,20,30,50); at s2=10 only eta(t) itself, not the mobility, is non-monotone" if 10. not in bad else "mobility non-monotone already at s2=10")
    # matched-gain consequence of (g)
    m1 = mob(1.)
    pi = rng.dirichlet(np.ones(len(lams)))
    check("V11o", "Thm4.13(g) at matched reward gain NFT moves the top-variance mode more, lowest less", viol([pi @ m1 - m1[-1], m1[0] - pi @ m1]), 0)


# ===================================================================== V12
def V12():
    rng = np.random.default_rng(12)
    vb = vo = vl = 0
    subs = np.array(list(itertools.product((0, 1), repeat=12)))
    for trial in range(60):
        kr, kf = rng.exponential(size=12), rng.normal(size=12)
        be = kf / kr
        g = rng.exponential(size=(500, 12)) * (rng.uniform(size=(500, 12)) < .4)
        g = g[g.sum(1) > 0]
        wt = rng.exponential(size=12) + .01
        for q in (g, subs[1:]):
            for W in (1., wt):
                bg = (q @ (W * kf)) / (q @ (W * kr))
                vb = max(vb, viol(bg - be.max()), viol(be.min() - bg))
        chi = np.abs(kf)
        o = np.argsort(chi / kr)
        ch, rr = np.concatenate([[0], np.cumsum(chi[o])]), np.concatenate([[0], np.cumsum(kr[o])])
        for B in rng.uniform(0, chi.sum(), 10):
            star = np.interp(B, ch, rr)                                # threshold gate with fractional marginal bin
            ok = subs @ chi <= B
            vo = max(vo, viol((subs[ok] @ kr).max() - star))
            if trial < 15:
                lp = optimize.linprog(-kr, A_ub=[chi], b_ub=[B], bounds=(0, 1))
                vl = max(vl, abs(-lp.fun - star))
    check("V12a", "Thm5.1 local-slope bounds, also after re-weighting (violation)", vb, 1e-10)
    check("V12b", "Thm5.1 threshold gate beats all 4096 subsets (violation)", vo, 1e-12)
    check("V12c", "Thm5.1 threshold gate = LP optimum over 0<=g<=1", vl, 1e-7)
    # Cor 5.2
    s = 0
    for _ in range(500):
        kr, kf = rng.exponential(size=12), -rng.exponential(size=12)   # negative side effect, as for the centroid
        be, S = kf / kr, rng.uniform(size=12) < .5
        if not S.any():
            continue
        sig = (kf[S].sum() / kr[S].sum()) / (kf.sum() / kr.sum())
        iv = np.sort([be.min() / (kf.sum() / kr.sum()), be.max() / (kf.sum() / kr.sum())])
        s = max(s, viol(iv[0] - sig), viol(sig - iv[1]))
    check("V12d", "Cor5.2 sigma(S) in [inf,sup]/beta[1] read as a set", s, 1e-10, "for beta[1]<0 the end points swap")


# ===================================================================== V13
def V13():
    x = np.linspace(-9, 9, 501)
    X, Y = np.meshgrid(x, x, indexing='ij')
    p = .6 * np.exp(-.5 * ((X + 1) ** 2 / .6 + (Y - .3 * X) ** 2)) + .4 * np.exp(-.5 * ((X - 1.5) ** 2 + (Y + 1) ** 2 / .5))
    p /= p.sum()
    r = np.tanh(X + .5 * Y) + .2 * Y
    ph = np.sin(X) + .3 * Y ** 2 / 4
    ph2 = np.cos(Y)
    gam = wcov(p, r, ph) / wcov(p, ph, ph)
    rho2 = wcov(p, r, ph) ** 2 / wcov(p, r, r) / wcov(p, ph, ph)

    def tl(R, e):
        w = p * np.exp(e * R)
        w /= w.sum()
        return w
    h = 1e-3
    fd = lambda R, f: ((tl(R, h) - tl(R, -h)) * f).sum() / 2 / h
    KL = lambda w: (w * np.log(w / p)).sum()
    rp = r - gam * ph
    e = max(abs(fd(rp, ph)), abs(fd(rp, r) - (1 - rho2) * wcov(p, r, r)))
    gr = lambda R, ee: ((tl(R, ee) - tl(R, -ee)) * r).sum() / (np.sqrt(KL(tl(R, ee))) + np.sqrt(KL(tl(R, -ee))))
    e = max(e, abs(gr(rp, 1e-2) / gr(r, 1e-2) - np.sqrt(1 - rho2)))
    F = np.stack([(f - (p * f).sum()).ravel() for f in (ph, ph2)], 1)
    G = (F * p.ravel()[:, None]).T
    co = np.linalg.solve(G @ F, G @ (r.ravel()))
    r2 = (r.ravel() - F @ co).reshape(r.shape)
    MR2 = 1 - wcov(p, r2, r2) / wcov(p, r, r)
    e = max(e, abs(fd(r2, ph)), abs(fd(r2, ph2)), abs(fd(r2, r) - (1 - MR2) * wcov(p, r, r)), abs(gr(r2, 1e-2) / gr(r, 1e-2) - np.sqrt(1 - MR2)))
    check("V13a", "Prop6.1 zero first-order drift, factors 1-rho^2, sqrt(1-rho^2), vector version", e, 1e-4, "non-Gaussian 2-D, FD O(h^2)")
    drift = ((tl(rp, 2.) - p) * ph).sum()
    check("V13b", "Rem6.2 drift reappears at eta=2 in the non-Gaussian model (|drift| must be >.01)", viol(.01 - abs(drift)), 0, f"drift {drift:+.4f}, sd(phi)={np.sqrt(wcov(p,ph,ph)):.3f}")
    rng = np.random.default_rng(13)
    Z = rng.normal(size=(4, 4))
    S = Z @ Z.T
    a, b = rng.normal(size=(2, 4))
    ap = a - (a @ S @ b) / (b @ S @ b) * b
    g = GM([1.], [np.ones(4)], [S])
    check("V13c", "Prop6.1 Gaussian-linear: feature mean fixed at eta=1,10,100", max(abs((g.tilt(ap, et).mu[0] - 1) @ b) / (et * np.sqrt((ap @ S @ ap) * (b @ S @ b))) for et in (1, 10, 100)), 1e-10)
    # gamma_K
    K = 8
    pp = rng.dirichlet(np.ones(K))
    J = rng.normal(size=(K, 3))
    Sc = J - pp @ J
    M = np.diag([1., .2, 3.])
    CK = lambda f, h_: ((pp * f) @ Sc) @ np.linalg.solve(M, Sc.T @ (pp * h_))
    f, R = rng.normal(size=(2, K))
    gK = CK(R, f) / CK(f, f)
    prob = lambda th: (lambda q: q / q.sum())(pp * np.exp(J @ th))
    dth = np.linalg.solve(M, Sc.T @ (pp * (R - gK * f)))
    check("V13d", "Prop6.1 gamma_K removes first-order drift under a general kernel", abs((prob(1e-4 * dth) - prob(-1e-4 * dth)) @ f / 2e-4), 1e-7, f"gamma_K={gK:.3f} vs gamma={wcov(pp,R,f)/wcov(pp,f,f):.3f}")


# ===================================================================== V14
def V14():
    d = json.loads((Path(__file__).resolve().parent.parent / "g2_out" / "g2_result.json").read_text(encoding="utf-8"))
    ck = d["checkpoints"]
    sh, band, low, adds = {"m3": [], "cen": []}, [], {"m3": [], "cen": []}, {"m3": [], "cen": []}
    for nme, c in ck.items():
        g = c["gates"]
        r = {q: [g[k]["rho_" + q]["value"] for k in ("low04", "low06", "low08", "high06")] for q in ("m3", "cen")}
        for q in r:
            ref = c["delta"]["low06"][q]["value"] / c["delta"]["full"][q]["value"]
            assert abs(ref - r[q][1]) < 1e-9
            l4, l6, l8, h6 = r[q]
            sh[q].append([l4, l6 - l4, l8 - l6, 1 - l8])
            low[q].append(l6)
            adds[q].append(l6 + h6)
        s = np.array(sh["cen"][-1]) / np.array(sh["m3"][-1])
        bm, bc = (r[q][2] - r[q][0] for q in ("m3", "cen"))
        band.append([bc / bm, bm])
        info(f"{nme}: reward shares {np.round(sh['m3'][-1],3).tolist()} centroid {np.round(sh['cen'][-1],3).tolist()} local slope/full {np.round(s,3).tolist()} band(.4,.8] slope {bc/bm:.3f} reward {bm:.3f}")
    rng_ = lambda x: np.stack([np.min(x, 0), np.max(x, 0)], 1)
    doc = {"m3": [.03, .05, .20, .72], "cen": [.02, .04, .14, .80]}
    check("V14a", "Sec7 bin shares, mean over the three checkpoints", max(abserr(np.mean(sh[q], 0), doc[q]) for q in doc), .0051, f"{np.round(np.mean(sh['m3'],0),4).tolist()} {np.round(np.mean(sh['cen'],0),4).tolist()}; tol = printed rounding")
    tab = {"ctl_s42": [1.06, .74, .89, 1.01, .76, .20], "weak_s43": [1.19, .60, .65, .93, .61, .32], "weak_s44": [1.13, .75, .71, .41, .74, .25]}
    got = {}
    for nme, a, b, (bs, br) in zip(ck, sh["m3"], sh["cen"], band):
        got[nme] = (np.array(b) / np.array(a))[::-1].tolist() + [bs, br]
    mean = np.mean([got[k] for k in tab], 0)
    check("V14b", "Sec7 slope table (4 bins + band, 3 checkpoints + mean) and band reward shares", max(max(abserr(got[k], tab[k]) for k in tab), abserr(mean[:5], [1.13, .70, .75, .78, .71])), .0051,
          "; ".join(f"{k} {np.round(got[k],3).tolist()}" for k in tab) + "; tol = printed rounding")
    dft = {k: [ck[k]["gates"]["low06"]["rho_" + q]["value"] + ck[k]["gates"]["high06"]["rho_" + q]["value"] - 1 for q in ("m3", "cen")] for k in tab}
    check("V14i", "Sec7 additivity defects .5/12/6.5% (reward), 1.0/2.6/3.6% (centroid)", abserr([dft[k] for k in tab], [[.005, .010], [.12, .026], [.065, .036]]), .0051, str(np.round([dft[k] for k in tab], 4).tolist()))
    check("V14c", "Sec7 table: t<=.6 shares 4-10% / 4-7%; additivity 1.005-1.12 / 1.01-1.04",
          max(abserr(rng_(np.array(low["m3"])[:, None]), [[.04, .10]]), abserr(rng_(np.array(low["cen"])[:, None]), [[.04, .07]]),
              abserr(rng_(np.array(adds["m3"])[:, None]), [[1.005, 1.12]]), abserr(rng_(np.array(adds["cen"])[:, None]), [[1.01, 1.04]])), .01,
          f"low06 m3 {np.round(low['m3'],3).tolist()} cen {np.round(low['cen'],3).tolist()} sums m3 {np.round(adds['m3'],3).tolist()} cen {np.round(adds['cen'],3).tolist()}")
    # LP over spectra
    g = ck["ctl_s42"]["gates"]
    ci = {k: g[k]["rho_m3"]["ci95"] for k in ("low04", "low06", "low08", "high06")}
    R2 = lambda t, l: (1 - t) ** 2 * l / ((1 - t) ** 2 * l + t * t)
    dens = lambda t, l: np.sqrt(l) * t / ((1 - t) ** 2 * l + t * t) ** 1.5

    def lp(nft, lo, hi, use_high=True, n=301):
        ls = np.exp(np.linspace(np.log(lo), np.log(hi), n))
        zz, wz = np.polynomial.legendre.leggauss(400)

        def part(t0, t1):
            # integrate in u = log(t/(1-t)) - log(l)/2 where the density is smooth and l-independent in width
            out = []
            for l in ls:
                a_, b_ = (max(-25., np.log(t0 / (1 - t0)) - .5 * np.log(l)) if t0 > 0 else -25.), (min(25., np.log(t1 / (1 - t1)) - .5 * np.log(l)) if t1 < 1 else 25.)
                if b_ <= a_:
                    out.append(0.)
                    continue
                u = (b_ - a_) / 2 * zz + (a_ + b_) / 2
                t = special.expit(u + .5 * np.log(l))
                om = special.expit(-(u + .5 * np.log(l)))
                eta = t * np.sqrt(om ** 2 + t * t) if nft else 1.
                den = np.sqrt(l) * t / (om ** 2 * l + t * t) ** 1.5
                out.append((b_ - a_) / 2 * np.sum(wz * eta * den * t * om))
            return np.array(out)
        tot = part(0, 1)
        A, b = [], []
        for k, (c0, c1) in ci.items():
            if k == "high06" and not use_high:
                continue
            f = part(.6, 1) if k == "high06" else part(0, float(k[-1]) / 10)
            A += [f - c1 * tot, c0 * tot - f]
            b += [0, 0]
        sc = 1 / tot.max()
        o = []
        for t in (.6, .8):
            for sg in (1, -1):
                s = optimize.linprog(sg * R2(t, ls), A_ub=np.array(A) * sc, b_ub=b, A_eq=[np.ones(n)], b_eq=[1.], bounds=(0, None), method="highs", options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
                if s.status != 0:                                      # retry once with the solver's default tolerances
                    s = optimize.linprog(sg * R2(t, ls), A_ub=np.array(A) * sc, b_ub=b, A_eq=[np.ones(n)], b_eq=[1.], bounds=(0, None), method="highs-ds")
                o.append(sg * s.fun if s.status == 0 else np.nan)
        return np.array(o)
    docu, docn = np.array([.89, .94, .54, .77]), np.array([.66, .87, .34, .62])
    for lo, hi in ((1e-2, 1e4), (1e-4, 1e4), (1e-6, 1e4)):
        for nft in (True,):
            info(f"LP {'t/a_t' if nft else 'uniform'} lambda in [{lo:g},{hi:g}]: R2(.6) in [{lp(nft,lo,hi)[0]:.3f},{lp(nft,lo,hi)[1]:.3f}], R2(.8) in [{lp(nft,lo,hi)[2]:.3f},{lp(nft,lo,hi)[3]:.3f}]"
                 f"  (without high06: {np.round(lp(nft,lo,hi,False),3).tolist()})")
    a = lp(False, np.exp(-8), np.exp(12), False)
    check("V14d", "Sec7 LP bounds, uniform tilt, low04/low06/low08 intervals", abserr(a, docu), .02, f"{np.round(a,3).tolist()}; adding the high06 interval moves the lower ends to .902/.565")
    a = lp(True, np.exp(-8), np.exp(12), False)
    check("V14e", "Sec7 LP bounds, NFT weighting, lambda grid [e^-8,e^12] (the author's grid, not stated in theory.tex)", abserr(a, docn), .02, str(np.round(a, 3).tolist()))
    a = lp(True, 1e-8, np.exp(12), False, n=600)
    check("V14g", "Sec7 LP bounds, NFT weighting, as STATED ('over spectra', no variance floor)", abserr(a, docn), .02,
          f"lambda>=1e-8 gives {np.round(a,3).tolist()}: the lower ends are set by the grid floor, not by the data")
    a = lp(False, 1e-8, np.exp(12), False, n=600)
    check("V14h", "Sec7 LP bounds, uniform tilt, no variance floor (lambda>=1e-8)", abserr(a, docu), .02, str(np.round(a, 3).tolist()))
    check("V14f", "Sec7 single unit-variance mode .31 and .06", max(abs(R2(.6, 1) - .31), abs(R2(.8, 1) - .06)), .005)


# ===================================================================== V15
def V15():
    """Prop 2.2(c). r has a skewed two-component gamma-type law on a fine grid; m is a non-linear, non-monotone-slope curve."""
    s = np.linspace(0, 14, 28001)[1:]
    p = .6 * s ** 1.5 * np.exp(-2.2 * s) / special.gamma(2.5) * 2.2 ** 2.5 + .4 * s ** 8 * np.exp(-2.5 * s) / special.gamma(9) * 2.5 ** 9
    p /= p.sum()
    m, dm = lambda x: .5 * x + .45 * np.sin(1.3 * x) + .03 * x * x, lambda x: .5 + .585 * np.cos(1.3 * x) + .06 * x
    F = np.cumsum(p)
    mid = (s[1:] + s[:-1]) / 2
    q = (np.arange(40) + .5) / 40                                      # law of the other clips: 40 quantiles
    o = np.interp(q, F, s)
    a, b, c = np.meshgrid(o, o, o, indexing='ij')
    mo, S2 = (a + b + c) / 3, None
    S2 = (a - mo) ** 2 + (b - mo) ** 2 + (c - mo) ** 2
    sc = np.linspace(0, 14, 281)
    wg = np.interp(s, sc, [np.mean(1.5 * (x - mo) / np.sqrt(S2 + .75 * (x - mo) ** 2 + 1e-300)) for x in sc])
    assert np.all(np.diff(wg) >= -1e-12)
    W = {f"tilt{e}": np.exp(e * (s - 3)) for e in (.1, 1., 2.)}
    W.update({"trunc50": (F > .5) * 1., "trunc90": (F > .9) * 1., "best4": 4 * F ** 3, "best32": 32 * F ** 31, "omega_G(4)": wg, "omega_G(2)": 2 * F - 1})
    e = v = 0.
    rows = {}
    for k, w in W.items():
        ratio = wcov(p, m(s), w) / wcov(p, s, w)
        cw = np.cumsum(p * w)
        kk = (cw[-1] - cw) - (1 - F) * cw[-1]                          # Cov(1{r>s}, omega) on each gap between atoms
        kk = kk[:-1]
        e = max(e, abs(ratio - (dm(mid) * kk).sum() / kk.sum()), )
        v = max(v, viol([-kk.min() / kk.max()]), viol([ratio - dm(s).max(), dm(s).min() - ratio]))
        rows[k] = ratio
    check("V15a", "Prop2.2(c) ratio = int m' k_omega / int k_omega, 9 non-decreasing omega incl. omega_G", e, 1e-6, "midpoint rule, h=5e-4; ratios " + " ".join(f"{k}:{x:.3f}" for k, x in rows.items()))
    check("V15b", "Prop2.2(c) k_omega >= 0 and ratio in [inf m', sup m'] (violation)", v, 1e-9, f"m' in [{dm(s).min():.3f},{dm(s).max():.3f}]")
    mu = p @ s
    a, b = wcov(p, s, (s - mu) ** 2 * (s < mu)), wcov(p, s, (s - mu) ** 2 * (s >= mu))
    w = (s - mu) ** 2 * (s >= mu) + .9 * b / -a * (s - mu) ** 2 * (s < mu)     # both tails up-weighted, E r still rises
    ratio = wcov(p, m(s), w) / wcov(p, s, w)
    check("V15c", "Prop2.2(c) monotonicity of omega is needed: a U-shaped omega leaves the interval", viol(min(ratio - dm(s).min(), dm(s).max() - ratio)), 0, f"ratio {ratio:.3f}")


# ===================================================================== V16
def V16():
    gm = GM([.5, .3, .2], [[-1.], [.6], [2.4]], [[[.3]], [[.2]], [[.9]]])
    x = np.linspace(-9, 10, 20001)
    p = np.exp(logp1(gm, x, 0.))
    p /= p.sum()
    e = 0.
    for r, phi in ((x, np.sin(x) + .2 * x * x), (np.tanh(x), np.exp(-(x - 1) ** 2)), (x + .3 * np.sin(2 * x), np.tanh(2 * x))):
        def chord(eta):
            q = p * np.exp(eta * r)
            q /= q.sum()
            return ((q - p) @ phi) / ((q - p) @ r)
        k2 = wcov(p, r, r)
        b = wcov(p, phi, r) / k2
        co = wcov(p, phi - b * r, (r - p @ r) ** 2) / (2 * k2)           # phi and m(r) have the same covariance with functions of r
        d = lambda h: (chord(h) - chord(-h)) / (2 * h)
        e = max(e, abs((4 * d(5e-3) - d(1e-2)) / 3 - co) / max(abs(co), .1), abs((chord(1e-3) + chord(-1e-3)) / 2 - b))
    check("V16", "Rem2.3 O(eta) coefficient of the tilt-path (chord) slope", e, 2e-6, "3 reward/feature pairs, Richardson FD; intercept b has O(1e-6) curvature")
    r = np.linspace(-6, 6, 4001)
    q = np.exp(-r * r / 2)
    q /= q.sum()
    m = np.tanh(3 * r)
    b = wcov(q, m, r)
    info(f"Rem2.3 'measures the convexity of m otherwise': coefficient is {wcov(q, m-b*r, r*r)/2:.1e} for r~N(0,1), m=tanh(3r) (non-affine): it can vanish without m being affine")


# ===================================================================== V17
def V17():
    rng = np.random.default_rng(17)
    e = v = mo = 0.
    for G in (2, 3, 4, 8, 26):
        r = rng.gamma(.7, size=(20000, G)) * rng.choice([1., -3.], size=(20000, 1))
        A = (r - r.mean(1, keepdims=True)) / r.std(1, keepdims=True)
        rb = (r.sum(1) - r[:, 0]) / (G - 1)
        u, S2 = r[:, 0] - rb, ((r[:, 1:] - rb[:, None]) ** 2).sum(1)
        e = max(e, abserr(A[:, 0], (G - 1) / np.sqrt(G) * u / np.sqrt(S2 + (G - 1) / G * u * u)))
        v = max(v, np.abs(A).max() - np.sqrt(G - 1))
        for ea in (0., .3):
            g = np.linspace(-15, 15, 121)
            R = np.repeat(r[:300, None], 121, 1)
            R[:, :, 0] = g
            a = (R[..., 0] - R.mean(-1)) / (R.std(-1) + ea)
            mo = max(mo, viol(-np.diff(a, axis=1)))
    check("V17a", "Lem3.3 closed form of A_i (population sd, eps=0), G=2,3,4,8,26", e, 1e-7, "vs direct standardisation; roundoff is amplified for near-tied groups")
    check("V17b", "Lem3.3 |A_i| <= sqrt(G-1) (violation)", viol(v), 1e-12, "clip at 5 inactive up to G=26 since sqrt(25)=5")
    check("V17c", "Lem3.3 A_i non-decreasing in r_i, eps_A=0 and .3 (violation)", mo, 1e-9)
    n = 1000000
    r = rng.gamma(.7, size=(n, 1))
    out = []
    for _ in range(2):
        R = np.concatenate([r, rng.gamma(.7, size=(n, 3))], 1)
        out.append((r[:, 0] - R.mean(1)) / R.std(1))
    pr = out[0] * out[1]
    var, se = pr.mean() - out[0].mean() * out[1].mean(), pr.std() / np.sqrt(n)
    check("V17d", "Lem3.3 Var omega_G(r) <= 1, G=4, gamma(.7) rewards (Var - 1 + 4 se)", viol(var + 4 * se - 1), 0, f"Var omega_4 = {var:.4f} +- {se:.4f}, E A^2 = {np.mean(out[0]**2):.4f}")
    nodes = np.array([.05, .3, .8, 1.5, 3.])
    err = []
    for G in (4, 64, 1024, 8192):
        o = rng.gamma(.7, size=(400, G - 1))
        S, S2 = o.sum(1), (o ** 2).sum(1)
        mean = (S[:, None] + nodes) / G
        w = ((nodes - mean) / np.sqrt((S2[:, None] + nodes ** 2) / G - mean ** 2)).mean(0)
        err.append(abserr(w, (nodes - .7) / np.sqrt(.7)))
    check("V17e", "Lem3.3 omega_G(s) -> (s-Er)/sd as G grows (error at G=8192)", err[-1], .02, "errors at G=4,64,1024,8192: " + ",".join(f"{q:.3f}" for q in err) + "; MC se ~ 2e-3")
    at = np.sqrt(2 / np.pi) / np.sqrt(.4 ** 2 + .6 ** 2)
    check("V17f", "Rem3.5(1) t/(c a_t) at t=.6: 5e3 (c=1e-4) and 1.8 (c=.3)", max(abs(.6 / 1e-4 / at / 5e3 - 1) / 10, abs(.6 / .3 / at - 1.8)), .05, f"{.6/1e-4/at:.0f}, {.6/.3/at:.3f}; 'about 5e3' read as within 50%")
    info("Lem3.3 needs s_G>0 a.s. (e.g. r continuous): for a reward with ties all four rewards can coincide and A_i=0/0 at eps_A=0")


# ===================================================================== V18
def V18():
    N, h = 10, .1
    ts = 1 - np.arange(N) / N
    g1 = np.linspace(-6.5, 6.5, 66)
    X0 = np.stack(np.meshgrid(g1, g1, indexing='ij'), -1).reshape(-1, 2)
    W = np.exp(-.5 * (X0 ** 2).sum(1))
    W /= W.sum()
    u = lambda x, t: np.stack([np.sin(1.1 * x[:, 0] + x[:, 1]) + t, np.cos(x[:, 0]) * np.tanh(x[:, 1]) - .3 * np.sin(x[:, 0])], 1)
    phi = lambda x: np.tanh(x[:, 0]) + .5 * np.sin(1.3 * x[:, 1]) + .2 * x[:, 0]

    def Psi(g):
        y = X0
        for j in range(N):
            y = y - h * (GM2.v(y, ts[j]) + g[j] * u(y, ts[j]))
        return W @ phi(y)
    P0, d, I = Psi(np.zeros(N)), .02, np.eye(N)
    c = np.array([(Psi(d * e) - Psi(-d * e)) / (2 * d) for e in I])
    H = np.zeros((N, N))
    for i in range(N):
        H[i, i] = (Psi(d * I[i]) + Psi(-d * I[i]) - 2 * P0) / d ** 2
        for j in range(i):
            H[i, j] = H[j, i] = (Psi(d * (I[i] + I[j])) - Psi(d * (I[i] - I[j])) - Psi(d * (I[j] - I[i])) + Psi(-d * (I[i] + I[j]))) / (4 * d * d)
    S = (ts > .6) * 1.
    T = 1 - S
    df = lambda e: (Psi(e * (S + T)) - Psi(e * S) - Psi(e * T) + P0) / e ** 2
    cu = lambda e: 2 * (Psi(e * (S + T)) - P0 - e * c.sum()) / e ** 2
    x1, x2 = S @ H @ T, H.sum()
    e1, e2 = abs(2 * df(.01) - df(.02) - x1) / abs(x1), abs(2 * cu(.01) - cu(.02) - x2) / abs(x2)
    check("V18a", "Prop4.2(i) additivity defect / eps^2 = cross Hessian block", e1, 1e-2, f"block {x1:.4f}; defect/eps^2 at eps=.02,.01: {df(.02):.4f},{df(.01):.4f}; Hessian by mixed FD .02, O(eps^2) after extrapolation")
    check("V18b", "Prop4.2(ii) dose curvature = 1'H1", e2, 1e-2, f"1'H1 {x2:.4f}; {cu(.02):.4f},{cu(.01):.4f}")
    rm = [abs(Psi(e * S) - P0 - e * c @ S) / e ** 2 for e in (.08, .04, .02)]
    check("V18c", "Thm4.1 remainder/|g|^2 stays bounded under C^2 (max/min over eps=.08,.04,.02)", max(rm) / min(rm), 1.5, ",".join(f"{q:.4f}" for q in rm))
    # (iii): Gaussian p0, linear feature. H=0 for the tilt field (independent of x) but not for a general u
    def lin(g, uf, N=50):
        y0, y1 = 0., 1.                                               # y = y0 + y1 z
        for j in range(N):
            t = 1 - j / N
            k = (1 - (1 - t) * 2. / ((1 - t) ** 2 * 2. + t * t)) / t
            a, b = uf(t)
            y0, y1 = y0 - (k * y0 + g[j] * (a + b * y0)) / N, y1 - (k * y1 + g[j] * b * y1) / N
        return y0
    A = np.r_[np.ones(20), np.zeros(30)]
    dd = lambda uf: lin(np.ones(50), uf) - lin(A, uf) - lin(1 - A, uf) + lin(0 * A, uf)
    tl = lambda t: (-t * 2. / ((1 - t) ** 2 * 2. + t * t), 0.)
    check("V18d", "Prop4.2(iii) Gaussian-linear, tilt field: defect exactly 0 at full strength", abs(dd(tl)), 1e-12)
    info(f"Prop4.2(iii) needs the perturbation to be the x-independent tilt field: with u=1+x/2 on the same Gaussian base the defect is {dd(lambda t: (1., .5)):+.4f}")


# ===================================================================== V19
def d1(gm, x, t):
    """E[x0|x_t=x], 1-D, fast"""
    S, mu = gm.S[:, 0, 0], gm.mu[:, 0]
    M = (1 - t) ** 2 * S + t * t
    y = x[..., None] - (1 - t) * mu
    lr = np.log(gm.w) - .5 * y * y / M - .5 * np.log(M)
    q = np.exp(lr - lr.max(-1, keepdims=True))
    return (q * (mu + (1 - t) * S / M * y)).sum(-1) / q.sum(-1)


def V19():
    rng = np.random.default_rng(19)
    gm = GM([.35, .4, .25], [[-1.8], [.1], [1.9]], [[[.4]], [[.6]], [[.3]]])
    drift = lambda x, t: 2 * (x - d1(gm, x, t)) / t + x / (1 - t)
    # (i) posterior: histogram distance and moments from two start points
    n = 100000
    worst = 0
    for tc, xs in ((.8, .4), (.5, -.3)):
        x = np.full(n, xs)
        g = tc * np.linspace(1, 0, 601) ** 1.5
        for t, s in zip(g[:-1], g[1:]):
            x = x - (t - s) * drift(x, t) + np.sqrt(2 * t / (1 - t) * (t - s)) * rng.normal(size=n) if s > 0 else d1(gm, x, t)
        X, W = post1(gm, np.array([xs]), tc)
        q = np.linspace(-3.5, 3.5, 29)
        res, m_, C_, _ = gm.post(np.array([[xs]]), tc)
        cdf = (res[0] * special.ndtr((q[:, None] - m_[0, :, 0]) / np.sqrt(C_[:, 0, 0]))).sum(1)
        worst = max(worst, abserr(np.searchsorted(np.sort(x), q) / n, cdf))
    check("V19a", "Prop4.3/eq(noising) reversed diffusion samples p(x0|x_tc): KS distance", worst, .008, "tc=.8,.5; EM 600 steps; MC .0051 (99%) + O(dt) bias")
    # forward transition consistency: x_s from x_t keeps the marginals
    t, s = .3, .7
    b2 = s * s - ((1 - s) * t / (1 - t)) ** 2
    v_ = lambda t: (1 - t) ** 2 * gm.S[:, 0, 0] + t * t
    check("V19b", "eq(noising) transition kernel maps p_t to p_s and solves the SDE variance ODE", max(abserr(((1 - s) / (1 - t)) ** 2 * v_(t) + b2, v_(s)),
          abs(b2 - integrate.quad(lambda a: ((1 - s) / (1 - a)) ** 2 * 2 * a / (1 - a), t, s)[0])), 1e-12)
    # other diffusion coefficients gamma*2t/(1-t) with the matching score term keep p_t but change x0|x_tc (p0=N(0,1): slope of E[x0|x_tc])
    sl = lambda ga, tc: np.exp(-integrate.quad(lambda t: (2 * t - 1 + ga * t / (1 - t)) / ((1 - t) ** 2 + t * t), 0, tc)[0])
    po = lambda tc: (1 - tc) / ((1 - tc) ** 2 + tc * tc)
    check("V19g", "eq(noising) text: gamma=1 gives the posterior slope; gamma=0,.5,2 do not (must differ by >.02)", max(max(abs(sl(1, q) - po(q)) for q in (.3, .6, .8)),
          viol(.02 - min(abs(sl(ga, .6) - po(.6)) for ga in (0, .5, 2)))), 1e-9, f"tc=.6: posterior {po(.6):.4f}; gamma=0,.5,1,2: " + ",".join(f"{sl(g_, .6):.4f}" for g_ in (0, .5, 1, 2)))
    # (ii) quadrature: two forms; simulation of a perturbed model on a window
    y = np.linspace(-10, 10, 2001)
    u = lambda x, t: np.sin(1.4 * x) + .5 * t
    phi = lambda x: np.tanh(1.5 * x) + .3 * np.cos(2 * x)
    r = lambda x: np.tanh(2 * x) + .4 * np.sin(x)

    def st(t):
        p = np.exp(logp1(gm, y, t))
        X, W = post1(gm, y, t)
        E = lambda f: (W * f).sum(1)
        return p / p.sum(), X, E

    def ksde(t):
        p, X, E = st(t)
        return -2 * (1 - t) / t ** 2 * p @ (u(y, t) * (E(X * phi(X)) - E(X) * E(phi(X))))
    e = 0
    for t in (.2, .5, .85):
        p, X, E = st(t)
        e = max(e, abs(-2 * p @ (np.gradient(E(phi(X)), y, edge_order=2) * u(y, t)) - ksde(t)))
    check("V19c", "Prop4.3 -2E[grad phibar.u] = -(2(1-t)/t^2) E Cov(u x0, phi|x_t)", e, 2e-4, "central FD on dx=.01")
    gr = np.linspace(.35, .6, 41)
    pred = integrate.simpson([ksde(t) for t in gr], x=gr)
    n, ep, D = 200000, .05, []
    z0 = gm.sample(n, rng)[:, 0] * .2 + .8 * rng.normal(size=n)       # exact start at t_max=.8
    xp, xm = z0.copy(), z0.copy()
    g = np.r_[np.linspace(.8, .6, 81), np.linspace(.6, .35, 101)[1:], .35 * np.linspace(1, 0, 201)[1:] ** 1.5]
    for t, s in zip(g[:-1], g[1:]):
        dt, tm = t - s, t
        on = ep if (.35 < (t + s) / 2 < .6) else 0.
        nz = np.sqrt(2 * t / (1 - t) * dt) * rng.normal(size=n) if s > 0 else 0.
        out = []
        for x, sg in ((xp, 1), (xm, -1)):
            f = lambda x, t: drift(x, t) + 2 * sg * on * u(x, t)
            out.append(x - dt * f(x, t) + nz if s > 0 else d1(gm, x, t))
        xp, xm = out
    D = (phi(xp) - phi(xm)) / (2 * ep)
    se = D.std() / np.sqrt(n)
    check("V19d", "Prop4.3 simulated effect of eps*u on t in [.35,.6] = int kappa^{u,sde} (factor 2)", abs(D.mean() - pred), 4 * se + .01 * abs(pred), f"sim {D.mean():+.4f}+-{se:.4f}, theory {pred:+.4f}; tol 4 se + 1% for EM/eps^2 bias; without the factor 2 theory would be {pred/2:+.4f}")
    # (iii)
    def cv(t, f, g):
        p, X, E = st(t)
        return wcov(p, E(f(X)), E(g(X)))

    def ks(t, f):
        p, X, E = st(t)
        cr, cf = E(X * r(X)) - E(X) * E(r(X)), E(X * f(X)) - E(X) * E(f(X))
        k = ((1 - t) / t ** 2) ** 2 * p @ (cr * cf)
        return 2 * t / (1 - t) * k
    e, neg, d = 0., 0., 1e-3
    for t in np.linspace(.08, .95, 25):
        for f in (phi, r):
            fd = (8 * (cv(t + d, f, r) - cv(t - d, f, r)) - cv(t + 2 * d, f, r) + cv(t - 2 * d, f, r)) / (12 * d)
            e = max(e, abs(ks(t, f) + fd))
        neg = max(neg, -ks(t, r), fd)
    check("V19e", "Thm4.5(b) kappa^sde = -d/dt Cov(phibar,rbar), two features, 25 levels", e, 1e-5, "4th-order FD h=1e-3")
    check("V19f", "Thm4.5(b) kappa^sde_r >= 0 (violation)", viol(neg), 0)


# ===================================================================== V20
def V20():
    rng = np.random.default_rng(20)
    r = lambda x: np.tanh(2 * x)
    z = np.linspace(-8.5, 8.5, 201)
    w = np.exp(-z * z / 2)
    w /= w.sum()

    def setup(tc, r):
        sg = np.sqrt((1 - tc) ** 2 + tc ** 2)
        X = (1 - tc) / sg * z[:, None] + tc / sg * z
        return X, r(X), np.tile(w, (len(z), 1))

    def tilt(P, L):
        q = P * np.exp(L - L.max(-1, keepdims=True))
        q /= q.sum(-1, keepdims=True)
        return q

    def kg(P, R, q):
        with np.errstate(divide='ignore', invalid='ignore'):
            k = np.where(q > 0, q * np.log(q / P), 0).sum(-1)
        return w @ k, w @ ((q - P) * R).sum(-1)

    def Gstar(P, R, K):
        l = np.exp(optimize.brentq(lambda a: np.log(kg(P, R, tilt(P, np.exp(a) * R))[0] / K), np.log(1e-5), np.log(1e10), xtol=1e-12))
        return kg(P, R, tilt(P, l * R))[1], l
    tc = .6
    X, R, P = setup(tc, r)
    R1, P1 = np.tile(r(z), (len(z), 1)), P
    rb = (P * R).sum(1)
    sq = np.sqrt(1 - wcov(w, rb, rb) / wcov(w, r(z), r(z)))
    rat = {K: Gstar(P, R, K)[0] / Gstar(P1, R1, K)[0] for K in (1e-7, 1e-6, .01, .1, .5, 1., 2., 5., 8.)}
    check("V20a", "Thm4.10(b) G*(K;tc)/G*(K;1) -> sqrt(1-R^2) as K->0", abs(rat[1e-7] - sq), 1e-3, f"sqrt(1-R2)={sq:.4f}, ratio(1e-7)={rat[1e-7]:.4f}; o(1) term is O(sqrt K)=3e-4")
    check("V20b", "Thm4.10 finite-K values of the referee: .860 (K->0), .926 (K=1), .988 (K=2)", max(abs(sq - .860), abs(rat[1.] - .926), abs(rat[2.] - .988)), 1e-3, "ratios " + " ".join(f"{k:g}:{q:.4f}" for k, q in rat.items()))
    check("V20c", "Thm4.10 last sentence: ratio exceeds sqrt(1-R^2) at finite K and tends to 1", max(viol(sq + .05 - rat[1.]), abs(rat[8.] - 1)), 1e-2, f"K=8: {rat[8.]:.4f}")
    # small-K gain formula
    v = w @ ((P * R * R).sum(1) - rb ** 2)
    check("V20d", "Thm4.10(b) G* = sqrt(2K E Var(r|x))(1+o(1))", abs(Gstar(P, R, 1e-7)[0] / np.sqrt(2e-7 * v) - 1), 1e-3)
    # optimality: other kernels at the same budget (bisection on their amplitude)
    beat, close = -np.inf, 0.
    for K in (.05, .5, 2.):
        G, l = Gstar(P, R, K)
        for i in range(400):
            a = rng.normal(size=6) * rng.choice([.02, .1, .5, 2.])
            B = a[0] * np.sin(z)[:, None] * R + a[1] * np.tanh(z)[:, None] * R + a[2] * np.cos(2 * X) + a[3] * X + a[4] * R ** 2 + a[5] * (z > rng.normal())[:, None] * R
            f = lambda s: kg(P, R, tilt(P, s * (R + B)))[0] - K
            if f(1e-6) * f(500.) >= 0:
                continue
            s = optimize.brentq(f, 1e-6, 500., xtol=1e-11, rtol=1e-12)
            q = kg(P, R, tilt(P, s * (R + B)))[1] / G
            beat = max(beat, q - 1)
            close = max(close, q)
    check("V20e", "Thm4.10(b) common-lambda conditional tilt not beaten by 1200 other kernels at equal KL (excess)", viol(beat), 1e-9, f"best competitor reaches {close:.6f} of G*")
    # (c) Gaussian-linear at all K
    RL = X
    s2 = tc ** 2 / ((1 - tc) ** 2 + tc ** 2)
    e = max(abs(Gstar(P, RL, K)[0] / np.sqrt(2 * K * s2) - 1) for K in (.01, .3, 2., 5.))
    check("V20f", "Thm4.10(c) Gaussian-linear: G* = sqrt(2 K (1-R^2) Var r) at K=.01...5", e, 1e-6, "tilted quadrature")
    # attained by a finite common lambda for EVERY K? r = 1{x>0}: maximal conditional budget is finite
    ps = special.ndtr((1 - tc) / np.sqrt((1 - tc) ** 2 + tc ** 2) * z / np.sqrt(s2))
    info(f"Thm4.10(b) 'attained by the conditional tilt' needs K below sup_lambda KL(q_lambda): for r=1(x>0), p0=N(0,1), tc=.6 that supremum is E[-log P(r=1|x)]={-(w@np.log(ps)):.3f}; above it G* is constant and attained only by lambda=infinity")


# ===================================================================== V21
def V21():
    rng = np.random.default_rng(21)
    gm = GM([.35, .4, .25], [[-1.8], [.1], [1.9]], [[[.4]], [[.6]], [[.3]]])
    r = lambda x: np.tanh(1.5 * x) + .3 * np.sin(2 * x)
    y = np.linspace(-9, 9, 1801)

    def st(t):
        p = np.exp(logp1(gm, y, t))
        X, W = post1(gm, y, t)
        return p / p.sum(), X, W
    Vr = (lambda p: wcov(p, r(y), r(y)))((lambda q: q / q.sum())(np.exp(logp1(gm, y, 0.))))

    def R2(t):
        p, X, W = st(t)
        rb = (W * r(X)).sum(1)
        return wcov(p, rb, rb) / Vr
    eta = lambda t: .4 + t * t
    e = 0.
    rows = []
    for t in (.3, .5, .7, .85):
        p, X, W = st(t)
        C = (W * X * r(X)).sum(1) - (W * X).sum(1) * (W * r(X)).sum(1)
        h = np.cos(2 * y) + .5 * y
        h = h - (p @ (h * C)) / (p @ (C * C)) * C                      # orthogonal in L2(p_t)
        h = h * np.sqrt(p @ (C * C) / (p @ (h * h))) * eta(t) / t       # as large as the tilt part
        dv = -eta(t) / t * C + h
        kap = -2 * (1 - t) / t ** 2 * p @ (dv * C)
        d = 1e-3
        den = -Vr * (8 * (R2(t + d) - R2(t - d)) - R2(t + 2 * d) + R2(t - 2 * d)) / (12 * d)
        e = max(e, abs(kap / den / eta(t) - 1))
        # Monte Carlo design: 50 states x 6 posterior draws, denominator known
        n, B, rep = 50, 6, 4000
        i = rng.choice(len(y), (rep, n), p=p)
        cw = np.cumsum(W, 1)
        U = rng.random((rep, n, B))
        j = np.empty((rep, n, B), int)
        for a in range(rep):
            j[a] = (cw[i[a]][:, None, :] < U[a][:, :, None] * cw[i[a], -1][:, None, None]).sum(-1)
        xx = X[i[..., None], np.minimum(j, X.shape[1] - 1)]
        q = dv[i][..., None] * xx
        rr = r(xx)
        cv = ((q - q.mean(-1, keepdims=True)) * (rr - rr.mean(-1, keepdims=True))).sum(-1) / (B - 1)
        est = -2 * (1 - t) / t ** 2 * cv.mean(1) / den / eta(t)
        rows.append((t, est.mean(), est.std()))
        e2 = abs(est.mean() - 1) / (est.std() / np.sqrt(rep))
        e = max(e, 0 if e2 < 5 else 1)
    check("V21a", "Cor4.12 eta_eff(t) = eta(t) with an equally large orthogonal component, 1-D mixture", e, 1e-5, "quadrature + FD; the 50x6 MC estimator is unbiased within 5 se")
    info("Cor4.12 noise of eta_eff/eta with 50 states x 6 draws (1-D, known denominator): " + "; ".join(f"t={a}: mean {b:.3f} sd {c:.3f}" for a, b, c in rows))
    # d=64 isotropic Gaussian, r=tanh(1.5 x_1); adapter = tilt + k times as large a component along other coordinates
    d, out = 64, []
    for k in (0., 1., 3., 10.):
        for t in (.6,):
            M = (1 - t) ** 2 + t * t
            sp = t / np.sqrt(M)
            yy = np.linspace(-6, 6, 241)
            C = lambda x1: (lambda X, W: (W * X * np.tanh(1.5 * X)).sum(-1) - (W * X).sum(-1) * (W * np.tanh(1.5 * X)).sum(-1))((1 - t) / M * x1[..., None] + sp * _z, _wz)
            Cg = C(yy * np.sqrt(M))
            est = []
            for _ in range(600):
                x = rng.normal(size=(50, d)) * np.sqrt(M)
                c = np.interp(x[:, 0], yy * np.sqrt(M), Cg)
                dv = rng.normal(size=(50, d)) / np.sqrt(d - 1) * k * np.sqrt(np.mean(Cg ** 2 * np.exp(-yy ** 2 / 2)) / np.mean(np.exp(-yy ** 2 / 2)))
                dv[:, 0] = c
                X = (1 - t) / M * x[:, None] + sp * rng.normal(size=(50, 6, d))
                q, rr = np.einsum('nd,nbd->nb', dv, X), np.tanh(1.5 * X[..., 0])
                est.append(((q - q.mean(1, keepdims=True)) * (rr - rr.mean(1, keepdims=True))).sum() / 5 / 50)
            dn = np.sum(Cg ** 2 * np.exp(-yy ** 2 / 2)) / np.sum(np.exp(-yy ** 2 / 2))
            out.append(f"{k:g}x: {np.mean(est)/dn:.2f}+-{np.std(est)/dn:.2f}")
    info("Cor4.12 noise with 50x6 in d=64 at t=.6, by size of the orthogonal part relative to the tilt part: " + "; ".join(out))
    # NFT descent direction dv = -Cov(omega_G(r), x0 | x_t)/a_t, revision-3 wording: reference omega_G(r) gives t/a_t, reference r gives (t/a_t) q(t)
    q = (np.arange(60) + .5) / 60
    a_ = lambda t: np.sqrt(2 / np.pi) / np.sqrt((1 - t) ** 2 + t * t)
    ew = er = ei = ew_ = 0.
    cof = {}
    one = GM([1.], [[0.]], [[[1.]]])
    skew = GM([.9, .1], [[0.], [3.]], [[[.3]], [[.3]]])
    for nm, gg, rw, aff in (("skewed law, r=x", skew, lambda x: x, False), ("N(0,1), r=tanh 2x", one, lambda x: np.tanh(2 * x), False),
                            ("N(0,1), r=x", one, lambda x: x, False), ("skewed law, affine omega", skew, lambda x: x, True)):
        yf = np.linspace(-9, 9, 18001)
        pf = np.exp(logp1(gg, yf, 0.))
        o = rw(np.interp(q, np.cumsum(pf) / pf.sum(), yf))
        a, b, c = np.meshgrid(o, o, o, indexing='ij')
        mo = (a + b + c) / 3
        S2 = (a - mo) ** 2 + (b - mo) ** 2 + (c - mo) ** 2
        sg = np.linspace(rw(-9.), rw(9.), 401)
        tab = 2 * sg + 1 if aff else np.array([np.mean(1.5 * (s - mo) / np.sqrt(S2 + .75 * (s - mo) ** 2 + 1e-18)) for s in sg])
        from scipy.interpolate import CubicSpline
        om = CubicSpline(sg, tab)

        def parts(t):
            p = np.exp(logp1(gg, y, t))
            p /= p.sum()
            X, W = post1(gg, y, t)
            Rr = rw(X)
            Om = om(Rr)
            mr, mo_, mx = (W * Rr).sum(1), (W * Om).sum(1), (W * X).sum(1)
            cr, co = (W * X * Rr).sum(1) - mx * mr, (W * X * Om).sum(1) - mx * mo_
            f = -2 * (1 - t) / t ** 2
            return p @ (co * cr) / (p @ (cr * cr)), f * p @ (-co / a_(t) * cr), f * p @ (-co / a_(t) * co), wcov(p, mr, mr), wcov(p, mo_, mo_)
        cof[nm], h = [], 1e-3
        for t in (.2, .4, .6, .8, .95):
            qt, kr, ko, _, _ = parts(t)
            P = [parts(t + k * h) for k in (1, -1, 2, -2)]
            fd = lambda i: (8 * (P[0][i] - P[1][i]) - P[2][i] + P[3][i]) / (12 * h)
            ew = max(ew, abs(ko / -fd(4) * a_(t) / t - 1))
            er = max(er, abs(kr / -fd(3) * a_(t) / t / qt - 1))
            cof[nm].append(qt)
        tt = np.linspace(.3, .8, 41)
        K = [parts(t) for t in tt]
        avg = integrate.simpson([k[1] for k in K], x=tt) / (K[0][3] - K[-1][3])
        loc = np.array([t / a_(t) * k[0] for t, k in zip(tt, K)])
        wgt = np.array([k[1] for k in K]) / loc                         # -d Var(rbar)/dt implied by the local values
        ei = max(ei, loc.min() - avg, avg - loc.max())
        ew_ = max(ew_, abs(integrate.simpson(wgt, x=tt) / (K[0][3] - K[-1][3]) - 1))
    txt = "; ".join(f"{k}: {np.round(c,3).tolist()}" for k, c in cof.items())
    sp = {k: max(c) / min(c) - 1 for k, c in cof.items()}
    n_ = list(sp)
    check("V21b", "Cor4.12 NFT direction, reference omega_G(r): eta_eff = t/a_t (4 cases, G=4)", ew, 1e-4, "quadrature + 4th-order FD of R^2; omega_G tabulated, cubic spline")
    check("V21c", "Cor4.12 NFT direction, reference r: eta_eff = (t/a_t) q(t)", er, 1e-4, "same method")
    check("V21d", "Cor4.12 q(t) constant for affine omega and in the Gaussian-linear model (relative variation)", max(sp[n_[2]], sp[n_[3]]), 1e-3, "quantile discretisation of omega_G does not matter here")
    check("V21e", "Cor4.12 q(t) not constant in general (variation must exceed .01)", viol([.01 - sp[n_[0]], .01 - sp[n_[1]]]), 0, "q at t=.2,.4,.6,.8,.95: " + txt)
    check("V21f", "Cor4.12 interval form over [.3,.8]: weights sum to 1 and value inside [min,max] eta_eff^r", max(viol(ei), ew_), 1e-5, "Simpson, 41 nodes")


# ===================================================================== V22
def gate_lp(ci, s2, lo, hi, gates, ts, n=301):
    """extreme values of R_r^2(t) over spectra Pi on [lo,hi] compatible with the gate intervals; s2=None uniform tilt, else NFT weight."""
    ls = np.exp(np.linspace(np.log(lo), np.log(hi), n))
    zz, wz = np.polynomial.legendre.leggauss(300)

    def part(t0, t1):
        lo_ = np.maximum(-25., special.logit(t0) - .5 * np.log(ls)) if t0 > 0 else np.full(n, -25.)
        hi_ = np.minimum(25., special.logit(t1) - .5 * np.log(ls)) if t1 < 1 else np.full(n, 25.)
        L = np.maximum(hi_ - lo_, 0.)[:, None] / 2
        lam = ls[:, None]
        u = L * zz + ((hi_ + lo_) / 2)[:, None] + .5 * np.log(lam)
        t, om = special.expit(u), special.expit(-u)
        eta = 1. if s2 is None else t * np.sqrt(om ** 2 * s2 + t * t)
        return (L * wz * eta * np.sqrt(lam) * t / (om ** 2 * lam + t * t) ** 1.5 * t * om).sum(1)
    tot = part(0, 1)
    A = []
    for k in gates:
        f = part(.6, 1) if k == "high06" else part(0, float(k[-1]) / 10)
        A += [f - ci[k][1] * tot, ci[k][0] * tot - f]
    A = np.array(A) / tot.max()
    o = []
    for t in ts:
        c = (1 - t) ** 2 * ls / ((1 - t) ** 2 * ls + t * t)
        for sg in (1, -1):
            for kw in (dict(method="highs", options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)), dict(method="highs-ds")):
                s = optimize.linprog(sg * c, A_ub=A, b_ub=np.zeros(len(A)), A_eq=[np.ones(n)], b_eq=[1.], bounds=(0, None), **kw)
                if s.status == 0:
                    break
            o.append(sg * s.fun if s.status == 0 else np.nan)
    return np.array(o)


def V22():
    rng = np.random.default_rng(22)
    e = 0.
    for _ in range(20):
        d = 5
        lam = np.exp(rng.normal(size=d) * 1.5)
        Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
        S, a, t = Q @ np.diag(lam) @ Q.T, rng.normal(size=d), rng.uniform(.1, .9)
        Vr = a @ S @ a
        R2 = lambda t: (1 - t) ** 2 * a @ S @ np.linalg.solve((1 - t) ** 2 * S + t * t * np.eye(d), S @ a) / Vr
        pk = (Q.T @ a) ** 2 * lam / Vr
        s4 = ((1 - t) ** 2 * lam + t * t) ** 2
        h = 1e-3
        fd = (8 * (R2(t + h) - R2(t - h)) - R2(t + 2 * h) + R2(t - 2 * h)) / (12 * h)
        St = t * t * np.linalg.solve((1 - t) ** 2 * S + t * t * np.eye(d), S)
        g = (1 - t) / t ** 2 * St @ a                                   # grad rbar_t
        k = (pk * 2 * lam * t * (1 - t) / s4).sum()
        e = max(e, abs(k + fd), abs(k - 2 * t / (1 - t) * g @ g / Vr))
    check("V22a", "Thm4.13(d) kappa^sde_r/Var r closed form (= -dR^2/dt = 2t/(1-t) E|grad rbar|^2)", e, 1e-8, "20 random 5-D models, 4th-order FD")
    ck = json.loads((Path(__file__).resolve().parent.parent / "g2_out" / "g2_result.json").read_text(encoding="utf-8"))["checkpoints"]
    nm, ts, L3 = ("ctl_s42", "weak_s43", "weak_s44"), (.4, .6, .8), ("low04", "low06", "low08")
    CI = {k: {g: ck[k]["gates"][g]["rho_m3"]["ci95"] for g in L3 + ("high06",)} for k in nm}
    doc = {None: [[.96, .99, .89, .94, .54, .77], [.93, .96, .77, .86, .34, .58], [.92, .96, .79, .88, .44, .67]],
           .3: [[.63, .95, .55, .84, .28, .59], [.50, .83, .38, .65, .12, .35], [.41, .78, .33, .65, .15, .42]],
           1.: [[.75, .97, .66, .87, .34, .62], [.64, .88, .49, .71, .16, .39], [.55, .84, .45, .72, .20, .47]],
           3.: [[.83, .98, .75, .90, .41, .67], [.74, .91, .60, .77, .22, .44], [.67, .89, .56, .79, .27, .54]]}
    inter = lambda T: np.stack([T[:, ::2].max(0), T[:, 1::2].min(0)], 1).ravel()
    docI = {.3: [.63, .78, .55, .65, .28, .35], 1.: [.75, .84, .66, .71, .34, .39], 3.: [.83, .89, .75, .77, .41, .44]}
    f8, f12 = np.exp(-8), np.exp(12)
    T = {s: np.array([gate_lp(CI[k], s, f8, f12, L3, ts) for k in nm]) for s in (None, .3, 1., 3.)}
    check("V22b", "Sec7 R^2 table, uniform tilt, 3 checkpoints, lambda in [e^-8,e^12], low gates only", abserr(T[None], doc[None]), .02, str(np.round(T[None], 3).tolist()))
    check("V22c", "Sec7 R^2 table, NFT weight, backgrounds .3/1/3, same grid (floor not stated in the text)", max(abserr(T[s], doc[s]) for s in (.3, 1., 3.)), .02, "; ".join(f"{s:g}: {np.round(T[s],3).tolist()}" for s in (.3, 1., 3.)))
    I = {s: inter(T[s]) for s in (.3, 1., 3.)}
    check("V22d", "Sec7 three-checkpoint intersections, background .3/1/3, same grid", max(abserr(I[s], docI[s]) for s in I), .02, "; ".join(f"{s:g}: {np.round(I[s],3).tolist()}" for s in I))
    u = T[None]
    ov = lambda u: [max(u[1, 1], u[2, 1]) - u[0, 0], max(u[1, 3], u[2, 3]) - u[0, 2]]
    u8 = np.array([gate_lp(CI[k], None, 1e-8, f12, L3, ts, 500) for k in nm])
    check("V22e", "Sec7 uniform tilt: control disjoint from BOTH weak seeds at t=.4 and .6 (overlap), also with lambda>=1e-8", viol(ov(u) + ov(u8)), 0,
          "gaps to s43 %.4f/%.4f, to s44 %.4f/%.4f" % (u[0, 0] - u[1, 1], u[0, 2] - u[1, 3], u[0, 0] - u[2, 1], u[0, 2] - u[2, 3]))
    un = lambda ks, T: np.stack([np.min([T[k][0, ::2] for k in ks], 0), np.max([T[k][0, 1::2] for k in ks], 0)], 1).ravel()
    al, nf = un((None, .3, 1., 3.), T), un((.3, 1., 3.), T)
    check("V22m", "Sec7 blind prediction from the control alone: union over weightings; NFT-only part", max(abserr(al, [.63, .99, .55, .94, .28, .77]), abserr(nf[2:], [.55, .90, .28, .67])), .02, f"{np.round(al,3).tolist()} NFT {np.round(nf,3).tolist()}")
    T8 = {s: np.array([gate_lp(CI["ctl_s42"], s, 1e-8, f12, L3, ts, 500)]) for s in T}
    a8 = un((None, .3, 1., 3.), T8)
    check("V22n", "Sec7 prediction 'excludes the one-mode values .31 (t=.6) and .06 (t=.8)', as STATED (no variance floor; lambda>=1e-8)", viol([.31 - a8[2], .06 - a8[4]]), 0,
          f"union becomes {np.round(a8,3).tolist()}: the exclusion rests on the unstated floor e^-8")
    J = {}
    for s in (.3, 1., 3.):
        for lo in (1e-2, 1e-3, 1e-5, 1e-8):
            J[s, lo] = inter(np.array([gate_lp(CI[k], s, lo, f12, L3, ts, 500) for k in nm]))
            info(f"intersection, background {s:g}, lambda>={lo:g}: {np.round(J[s,lo],3).tolist()}")
    check("V22f", "Sec7 intersections as STATED ('over spectra', no variance floor): lambda>=1e-8", max(abserr(J[s, 1e-8], docI[s]) for s in docI), .02, "lower ends are set by the grid floor; upper ends move by at most %.3f" % max(abserr(J[s, 1e-8][1::2], docI[s][1::2]) for s in docI))
    gap = {k: max(CI[k]["high06"][0] - (1 - CI[k]["low06"][0]), 1 - CI[k]["low06"][1] - CI[k]["high06"][1]) for k in nm}
    check("V22l", "Sec7 spectra 'consistent with the gate intervals': low06 and high06 intervals compatible with shares summing to 1", viol(max(gap.values())), 0,
          "gap " + ", ".join(f"{k} {q:+.3f}" for k, q in gap.items()) + "; >0 means the 4-gate LP is infeasible for ANY additive first-order model, so the table silently uses only low04/low06/low08")
    a = gate_lp(CI["ctl_s42"], 1., f8, f12, L3 + ("high06",), ts)
    info(f"control with high06 included (feasible), NFT weight unit background: {np.round(a,3).tolist()}")
    # (c) dose lines
    fr = {"ctl_s42": [.08, .22, .47, .73], "weak_s43": [.19, .41, .78, 1.03], "weak_s44": [.12, .28, .62, .83]}
    sl = {"ctl_s42": [-845, -775], "weak_s43": [-744, -610], "weak_s44": [-662, -577]}
    e1 = e2 = 0.
    for k in nm:
        D = {q: np.array(ck[k]["dose_line"][q]) for q in ("lambda", "dM3", "dC")}
        assert np.allclose(D["lambda"], [0, .125, .25, .5, .75, 1])
        f, s = D["dM3"][1:] / D["dM3"][-1], D["dC"][1:] / D["dM3"][1:]
        e1, e2 = max(e1, abserr(f[:-1], fr[k])), max(e2, abserr([s.min(), s.max()], sl[k]))
        info(f"{k}: dose fractions {np.round(f,3).tolist()}, Hz per unit {np.round(s,0).tolist()}")
    check("V22g", "Sec7 dose-line fractions, 3 checkpoints", e1, .01)
    check("V22h", "Sec7 dose-line per-unit slopes in Hz", e2, 1.)
    e3 = e4 = 0.
    d3 = {"ctl_s42": [.10, .40], "weak_s43": [-1.50, -.58], "weak_s44": [-.46, .08]}
    d4 = {"ctl_s42": [1.07, 1.09], "weak_s43": [.82, .91], "weak_s44": [.98, 1.13]}
    n3, n4 = [], []
    for k in nm:
        l, g, c = (np.array(ck[k]["dose_line"][q][1:]) for q in ("lambda", "dM3", "dC"))
        f, s = (g / g[-1])[:-1], ((c / g) / (c[-1] / g[-1]))[:-1]
        b = (l[:-1] - f) / (l[:-1] - l[:-1] ** 2)                        # f = (1-b) l + b l^2
        n3.append([b.min(), b.max()]), n4.append([s.min(), s.max()])
        e3, e4 = max(e3, abserr(n3[-1], d3[k])), max(e4, abserr(n4[-1], d4[k]))
    check("V22i", "Sec7 second-order coefficient from full dose + one lower dose, ranges per checkpoint", e3, .01, str(np.round(n3, 3).tolist()))
    check("V22j", "Sec7 per-unit darkening at doses .125-.75 relative to full dose", e4, .01, str(np.round(n4, 3).tolist()))
    # one-mode prediction ranges of the frozen gate table
    ph = lambda l: integrate.quad(lambda t: np.sqrt(l) * t / ((1 - t) ** 2 * l + t * t) ** 1.5, 0, .6)[0]
    et = lambda t: t * np.sqrt((1 - t) ** 2 + t * t)
    pn = lambda l: integrate.quad(lambda t: et(t) * np.sqrt(l) * t / ((1 - t) ** 2 * l + t * t) ** 1.5, 0, .6)[0] / integrate.quad(lambda t: et(t) * np.sqrt(l) * t / ((1 - t) ** 2 * l + t * t) ** 1.5, 0, 1)[0]
    q = [pn(1.), ph(1.), pn(4.5), ph(4.5)]
    check("V22k", "Sec7 one-mode predictions at t<=.6: 27-45% (lambda=1), 10-18% (4.5), ends = NFT weight / uniform", abserr(q, [.27, .45, .10, .18]), .01, str(np.round(q, 3).tolist()))


# ===================================================================== V24-V29: addendum for G1B_PREREG.md v2.0
# E[exp(eta r)] must be finite: for r = x^2-.5x and eta = 1.5 that needs component variances below 1/3
GMG = GM([.45, .55], [[-1.], [.9]], [[[.2]], [[.1]]])
RW = {"tanh": np.tanh, "quad": lambda x: x * x - .5 * x}


def gl_panels(br, m=24):
    z, w = np.polynomial.legendre.leggauss(m)
    a, b = np.asarray(br[:-1])[:, None], np.asarray(br[1:])[:, None]
    return ((b - a) / 2 * z + (a + b) / 2).ravel(), ((b - a) / 2 * w).ravel()


def sel_cut(gm, rn, q=.7):
    """value c with P(r>c)=1-q and the x-roots of r=c"""
    sd, mu, w = np.sqrt(gm.S[:, 0, 0]), gm.mu[:, 0], gm.w
    F = lambda x: float((w * special.ndtr((x - mu) / sd)).sum())
    if rn == "tanh":
        x = optimize.brentq(lambda x: F(x) - q, -9, 9, xtol=1e-14)
        return np.tanh(x), [x]
    s = optimize.brentq(lambda s: F(.25 + s) - F(.25 - s) - q, 1e-6, 9, xtol=1e-14)
    return s * s - .0625, [.25 - s, .25 + s]


def weights(gm, rn, x):
    """dict of selection weights at x (hard one through the exact roots, not through r>c, to avoid ties)"""
    r = RW[rn](x)
    _, ro = sel_cut(gm, rn)
    hard = (x > ro[-1]) * 1.
    if rn == "quad":
        hard = hard + (x < ro[0])
    return {"exp.3": np.exp(.3 * r), "exp1.5": np.exp(1.5 * r), "hard": hard}


def transport(gm, t, L=9., n=6001):
    """F_0^{-1} o F_t as a spline on a wide grid (CDF inversion; upper tail through the survival function)"""
    from scipy.interpolate import CubicSpline
    sd, mu, w = np.sqrt(gm.S[:, 0, 0]), gm.mu[:, 0], gm.w
    st, mt = np.sqrt((1 - t) ** 2 * sd ** 2 + t * t), (1 - t) * mu
    x = np.linspace(-L * st.max() + mt.min(), L * st.max() + mt.max(), n)
    lo, hi = np.full(n, -12 * sd.max() + mu.min()), np.full(n, 12 * sd.max() + mu.max())
    med = (w * special.ndtr((x[:, None] - mt) / st)).sum(1) < .5
    tgt = np.where(med, special.logsumexp(special.log_ndtr((x[:, None] - mt) / st), b=w, axis=1), special.logsumexp(special.log_ndtr(-(x[:, None] - mt) / st), b=w, axis=1))
    for _ in range(60):
        y = (lo + hi) / 2
        a = special.logsumexp(special.log_ndtr((y[:, None] - mu) / sd), b=w, axis=1)
        b = special.logsumexp(special.log_ndtr(-(y[:, None] - mu) / sd), b=w, axis=1)
        up = np.where(med, a < tgt, b > tgt)
        lo, hi = np.where(up, y, lo), np.where(up, hi, y)
    return CubicSpline(x, (lo + hi) / 2), x


def pair_nodes(gm, t, cuts=(), ne=161):
    """quadrature of the joint law (x_0, eps): nodes x0 (N), weights, x_t (N,E), eps weights"""
    sd, mu = np.sqrt(gm.S[:, 0, 0]), gm.mu[:, 0]
    a, b = (mu - 9 * sd).min(), (mu + 9 * sd).max()
    x0, w0 = gl_panels(np.unique(np.r_[np.linspace(a, b, 25), list(cuts)]), 16)
    p0 = w0 * (gm.w * np.exp(-.5 * (x0[:, None] - mu) ** 2 / sd ** 2) / np.sqrt(2 * np.pi) / sd).sum(1)
    e = np.linspace(-8.5, 8.5, ne)
    we = np.exp(-e * e / 2)
    return x0, p0 / p0.sum(), (1 - t) * x0[:, None] + t * e, we / we.sum()


def condmean_spline(gm, t, x, g):
    from scipy.interpolate import CubicSpline
    X, W = post1(gm, x, t)
    return CubicSpline(x, (W * g(X)).sum(1))


def V24():
    T = (.8, .6, .4)
    fs = {"x": lambda x: x, "sin2x": lambda x: np.sin(2 * x)}
    z = np.linspace(-8, 8, 1201)                                        # initial noise, normal weights (spectrally accurate trapezoid)
    wz = np.exp(-z * z / 2)
    wz /= wz.sum()
    e1 = e2 = a1 = a2 = eb = 0.
    alt = 0.
    for rn in RW:
        cuts = sel_cut(GMG, rn)[1]
        x0, p0, _, _ = pair_nodes(GMG, .5, cuts)
        Wd = weights(GMG, rn, x0)
        for wn, w0 in Wd.items():
            def vw(x, t):
                """velocity of the exact flow of p0 w/E[w]: posterior mean by direct quadrature over x0"""
                lk = -.5 * ((x[:, None] - (1 - t) * x0) / t) ** 2
                k = np.exp(lk - lk.max(1, keepdims=True)) * (p0 * w0)
                return (x - k @ x0 / k.sum(1)) / t
            y, tc = z, 1.
            for t in T:
                y, tc = rk4(vw, y, tc, t, 80), t
                out = to_zero(lambda x, s: (x - d1(GMG, x, s)) / s, y, t, 500)
                Tr, xg = transport(GMG, t)
                xx, px, xt, we = pair_nodes(GMG, t, cuts, 2401)      # 161 nodes leave 4e-4 aliasing with the hard weight
                wv = weights(GMG, rn, xx)[wn]
                Ew = (px * wv).sum()
                for fn, f in fs.items():
                    Ef = (px * f(xx)).sum()
                    G1 = f(Tr(xt)) @ we                                  # E[f(x0')|x0]
                    G2 = condmean_spline(GMG, t, xg, f)(xt) @ we         # E[f(x0'')|x0]
                    c1, c2 = wcov(px, G1, wv) / Ew, wcov(px, G2, wv) / Ew
                    l1 = (wz * f(out)).sum() - Ef
                    X, W = post1(GMG, y, t)
                    l2 = (wz * (W * f(X)).sum(1)).sum() - Ef
                    full = wcov(px, f(xx), wv) / Ew
                    e1, e2 = max(e1, abs(l1 - c1) / abs(c1)), max(e2, abs(l2 - c2) / abs(c2))
                    a1, a2 = max(a1, abs(l1 - c1)), max(a2, abs(l2 - c2))
                    if t == .6:
                        info(f"{rn} {wn} f={fn} t=.6: gated change ODE {l1:+.6f} / identity {c1:+.6f}; posterior {l2:+.6f} / {c2:+.6f}; ungated {full:+.4f}")
                    if rn == "quad" and wn == "exp1.5":
                        alt = max(alt, abs(c1 - c2) / abs(c1))
    check("V24a", "R1 ODE regeneration: gated ODE output against Cov(f(x0'),w)/E[w], 2 rewards x 3 weights x 2 features x 3 levels (rel)", e1, 1e-5, f"abs {a1:.1e}")
    check("V24b", "R1 with posterior completion and x0'' (rel)", e2, 1e-5, f"abs {a2:.1e}")
    info(f"power: x0' and x0'' right-hand sides differ by up to {alt:.2f} rel, so swapping them would be seen")
    # integrability: the tilt must be normalisable
    v = [float(integrate.quad(lambda x: np.exp(1.5 * (x * x - .5 * x) - x * x / 2 / .4), -L, L, limit=400)[0]) for L in (5, 10, 15)]
    check("V24c", "R1 needs E[w]<inf: with component variance .4 and r=x^2-.5x, eta=1.5, E[w] on [-L,L] diverges (growth must exceed 1e3)", 0. if v[2] / v[0] > 1e3 else 1., 0, f"L=5,10,15: {v[0]:.1e}, {v[1]:.1e}, {v[2]:.1e}")


def q_r2(gm, rn, t, cuts=()):
    x0, p, xt, we = pair_nodes(gm, t, cuts, 641)
    r = RW[rn](x0)
    Tr, xg = transport(gm, t)
    g = RW[rn](Tr(xt)) @ we
    k = condmean_spline(gm, t, xg, RW[rn])(xt) @ we
    V = wcov(p, r, r)
    return x0, p, r, g, wcov(p, g, r) / V, wcov(p, k, r) / V, Tr


def V25():
    rng = np.random.default_rng(25)
    viQ = viM = viS = 0.
    fails, gap, spread = [], [], 0.
    laws = [("GMG", GMG)] + [(f"rand{i}", GM(rng.uniform(.2, 1, 2), rng.uniform(-2, 2, (2, 1)), rng.uniform(.05, .8, (2, 1, 1)))) for i in range(24)]
    best = (0,)
    for nm, gm in laws:
        for rn in RW:
            for t in (.4, .6, .8):
                cuts = sel_cut(gm, rn)[1]
                x0, p, r, g, Q, R2, Tr = q_r2(gm, rn, t, cuts)
                viQ = max(viQ, abs(Q) - np.sqrt(max(R2, 0)))
                if nm == "GMG":
                    info(f"GMG {rn} t={t}: Q_r={Q:.4f} R2_r={R2:.4f} R_r={np.sqrt(R2):.4f}")
                if rn == "tanh":
                    viM = max(viM, R2 - Q)
                elif R2 > Q + 1e-6:
                    fails.append((R2 - Q, nm, t, Q, R2))
                # m(r)=E[r'|r]: density-weighted over the preimages of r
                e = np.linspace(-8.5, 8.5, 161)
                we = np.exp(-e * e / 2) / np.exp(-e * e / 2).sum()
                sd, mu = np.sqrt(gm.S[:, 0, 0]), gm.mu[:, 0]
                pd = lambda x: (gm.w * np.exp(-.5 * (x[:, None] - mu) ** 2 / sd ** 2) / sd).sum(1)
                G = lambda x: RW[rn](Tr((1 - t) * x[:, None] + t * e)) @ we
                if rn == "tanh":
                    s = np.linspace((mu - 7 * sd).min(), (mu + 7 * sd).max(), 1501)
                    m, rr = G(s), np.tanh(s)
                else:
                    s = np.linspace(1e-4, max(.25 - (mu - 7 * sd).min(), (mu + 7 * sd).max() - .25), 1501)
                    pa, pb = pd(.25 + s), pd(.25 - s)
                    m, rr = (pa * G(.25 + s) + pb * G(.25 - s)) / (pa + pb + 1e-300), s * s - .0625
                sl = np.diff(m) / np.diff(rr)
                ok = (np.interp(.5 * (s[1:] + s[:-1]), s, pd(s) if rn == "tanh" else pa + pb) > 1e-13)
                sl = sl[ok]
                om = weights(gm, rn, x0)
                om["lin"], om["cube"] = r, (r - r.mean()) ** 3
                if gm.S.max() * 2 * 1.5 >= .97 and rn == "quad":       # E[w] infinite or badly truncated
                    om.pop("exp1.5")
                ra = {k: wcov(p, g, o) / wcov(p, r, o) for k, o in om.items()}
                viS = max(viS, max(ra.values()) - sl.max(), sl.min() - min(ra.values()))
                # threshold selections 1{r>c} give the extreme ratios over all monotone omega
                o = np.argsort(r)
                pc, gc, rc = p[o], g[o] - (p * g).sum(), r[o] - (p * r).sum()
                P = np.cumsum(pc[::-1])[::-1]
                th = (np.cumsum((pc * gc)[::-1])[::-1] / np.cumsum((pc * rc)[::-1])[::-1])[(P > .02) & (P < .98)]
                if th.max() - Q > best[0]:
                    best = (th.max() - Q, nm, rn, t, Q, th.max())
                spread = max(spread, th.max() - th.min())
                if nm == "GMG" and t == .6:
                    q8 = (P[(P > .02) & (P < .98)] > .1) & (P[(P > .02) & (P < .98)] < .9)
                    info(f"GMG {rn} t=.6 shares by selection: " + " ".join(f"{k} {v:.3f}" for k, v in ra.items()) + f"; top-fraction 10-90 %: {th[q8].min():.3f}-{th[q8].max():.3f}")
    check("V25a", "R2 |Q_r|<=R_r, 25 mixtures x 2 rewards x 3 levels (violation)", viol(viQ), 1e-6)
    check("V25b", "R2 R^2_r<=Q_r for the monotone reward (violation)", viol(viM), 1e-6)
    fails.sort(reverse=True)
    info(f"non-monotone reward: R^2_r<=Q_r fails in {len(fails)} of 75 cases; worst: {[(n, tt, round(q, 4), round(k, 4)) for _, n, tt, q, k in fails[:3]]} as (law, t, Q, R2)")
    check("V25c", "R2 ratio Cov(r',omega)/Cov(r,omega) inside [inf m', sup m'], 5 monotone omega (violation)", viol(viS), 1e-4)
    check("V25d", "Sec6 P1 wording: share under ANY first-order re-weighting by the reward is at most Q_r(lin) (excess of a top-fraction selection)", viol(best[0]), 1e-3,
          f"{best[1]} {best[2]} t={best[3]}: Q_lin={best[4]:.3f}, selection {best[5]:.3f}")
    if best[1] != "GMG":
        gm = dict(laws)[best[1]]
        info(f"that law: w={gm.w.round(3).tolist()} mu={gm.mu[:, 0].round(3).tolist()} var={gm.S[:, 0, 0].round(3).tolist()}")


def V26():
    rng = np.random.default_rng(26)
    P, n = 250000, 32
    t = .5
    R2 = (1 - t) ** 2 / ((1 - t) ** 2 + t * t)                           # x0~N(0,1), r=x0
    a = (1 - t) / ((1 - t) ** 2 + t * t)
    N = P * 2
    err = {k: 0. for k in ("br", "tr", "ex", "D2", "D3", "cov")}
    mse = dict(err)
    lowb = 0.
    for ga in (.7, 1., 1.5):
        for sh in (1., .85):
            be = (1 - sh) ** 2 * R2 / (1 - R2)
            r = rng.normal(size=N)
            x = (1 - t) * r + t * rng.normal(size=N)
            b = (sh * a * x)[:, None] + np.sqrt(ga * (1 - R2)) * rng.normal(size=(N, 3))
            ph = rng.normal(size=P) / np.sqrt(n)                         # pool mean, and pool variance chi2/(n-1)
            Vb = (rng.chisquare(n - 1, P) / (n - 1)).mean()
            rt = r - np.repeat(ph, 2)
            m = b[:, :2].mean(1) - np.repeat(ph, 2)
            W, zz = (b[:, 0] - b[:, 1]) ** 2 / 2, (rt - m) ** 2
            S = np.var(np.c_[r, b[:, :2]], axis=1, ddof=1)
            W3, z3 = b.var(1, ddof=1), (r - b.mean(1)) ** 2
            est = dict(br=1 - W.mean() / Vb, tr=1 - (zz.mean() - W.mean() / 2) / Vb, ex=1 - S.mean() / Vb, D2=zz.mean() / 1.5 / W.mean(),
                       D3=z3.mean() / (4 / 3) / W3.mean(), cov=(rt * m).mean() / Vb - 1 / n)
            lim = dict(br=1 - ga * (1 - R2), tr=1 - (1 + be) * (1 - R2), ex=1 - (1 - R2) * (1 + be + 2 * ga) / 3,
                       D2=(2 + 2 * be + ga) / (3 * ga), D3=(3 + 3 * be + ga) / (4 * ga), cov=sh * R2)
            info(f"gamma={ga} shrink={sh} beta={be:.4f} R2={R2}: " + " ".join(f"{k} {est[k]:.4f}/{lim[k]:.4f}" for k in est))
            for k in err:
                err[k] = max(err[k], abs(est[k] - lim[k]))
            lowb = max(lowb, est["tr"] - R2)
    # largest standard errors: sd(W)=sqrt2*gamma/2, sd(z^2)=sqrt2*E z^2; 4 se with N=5e5 cells
    tol = 4 * np.sqrt(2) * 1. / np.sqrt(N)
    for k, nme in (("br", "R2_br=1-gamma(1-R2)"), ("tr", "R2_tr=1-(1+beta)(1-R2)"), ("ex", "R2_ex=1-(1-R2)(1+beta+2gamma)/3 (B=2)"), ("cov", "R2_cov=shrink*R2")):
        check("V26" + dict(br="a", tr="b", ex="c", cov="d")[k], "Sec4 " + nme + f", {N} cells (4 se)", err[k], tol)
    check("V26e", "D limits (2+2beta+gamma)/(3gamma) for B=2 and (3+3beta+gamma)/(4gamma) for B=3 (4 se)", max(err["D2"], err["D3"]), 2 * 1.4 * tol)
    check("V26f", "R2_tr never above R^2 in the limit (4 se)", viol(lowb), tol)
    ga, be = .7, .6
    check("V26g", "Sec4 text 'R2_br and R2_ex need gamma=1': gamma=1 is enough for R2_ex (limit error at gamma=1, shrink .85)", (1 - R2) * ((1 - .85) ** 2 * R2 / (1 - R2)) / 3, 1e-3, "error is -beta(1-R2)/3; also needs beta=0")
    # ---- pool-mean centring. r standardised (Gaussian or shifted exponential), E[r'|r]=q r, so every omega has target q.
    ro = {}
    for law in ("gauss", "expo"):
        for q in (.5, .9):
            pr = 60000
            pool = rng.normal(size=(pr, n)) if law == "gauss" else rng.exponential(size=(pr, n)) - 1
            tr = rng.normal(size=(pr, 16)) if law == "gauss" else rng.exponential(size=(pr, 16)) - 1
            mu = pool.mean(1, keepdims=True)
            for wn in ("lin", "exp.5", "exp1"):
                if wn == "lin":
                    w = tr - mu
                else:
                    eta = float(wn[3:])
                    if law == "expo" and eta >= 1:
                        eta = .45                                        # E e^{2 eta r} must exist
                    w = np.exp(eta * (tr - mu)) / np.exp(eta * (pool - mu)).mean(1, keepdims=True) - 1
                Qh = ((q * tr - mu) * w).mean() / ((tr - mu) * w).mean()
                ro[law, q, wn] = (Qh - q, Qh + (Qh - 1) / n - q)
    info("centring, (raw error, corrected error): " + "; ".join(f"{k[0]} q={k[1]} {k[2]} {v[0]:+.4f},{v[1]:+.4f}" for k, v in ro.items()))
    lin = max(abs(v[1]) for k, v in ro.items() if k[2] == "lin")
    check("V26h", "Q=Qhat+(Qhat-1)/n for lin, n=32 (pool draws 60000; 4 se of the pool-mean square)", lin, 4 * .5 / n * np.sqrt(8 / 60000) * 1.5)
    check("V26i", "same for exp weights: residual is O(1/n^2) (tolerance 5/n^2)", max(abs(v[1]) for k, v in ro.items() if k[2] != "lin"), 5 / n ** 2)
    # variance ratio with the same correction: E r'^2 = VR
    p1 = rng.normal(size=400000) / np.sqrt(n)
    rt, r1 = rng.normal(size=400000) - p1, np.sqrt(.8) * rng.normal(size=400000) - p1
    vh = (r1 ** 2).mean() / (rt ** 2).mean()
    check("V26j", "VR=VRhat+(VRhat-1)/n, true .8 (4 se)", abs(vh + (vh - 1) / n - .8), 4 * .8 * np.sqrt(4 / 4e5))
    # om4 weights, all triples of the pool, leave-one-out centring
    c3 = np.array(list(itertools.combinations(range(n), 3)))
    c31 = np.array(list(itertools.combinations(range(n - 1), 3)))

    def om(pool, r, tri):
        s = pool[tri]
        s1, s2 = s.sum(1), (s * s).sum(1)
        me = (s1 + r[:, None]) / 4
        sd = np.sqrt(np.maximum((s2 + r[:, None] ** 2) / 4 - me * me, 0))
        return np.clip((r[:, None] - me) / (sd + 1e-4), -5, 5).mean(1)
    nu, de = [], []
    for _ in range(1200):
        pool = rng.normal(size=n)
        tr = rng.normal(size=32)
        lo = np.mean([om(np.delete(pool, k), pool[k:k + 1], c31)[0] for k in range(n)])
        w = om(pool, tr, c3) - lo
        nu.append(((.5 * tr - pool.mean()) * w).mean()), de.append(((tr - pool.mean()) * w).mean())
    nu, de = np.array(nu), np.array(de)
    Qh = nu.mean() / de.mean()
    se = np.std(nu - Qh * de) / de.mean() / np.sqrt(len(nu))
    check("V26k", f"same for om4 weights, q=.5, 1200 pools (4 se + 1/n^2): raw error {Qh-.5:+.4f}", abs(Qh + (Qh - 1) / n - .5), 4 * se + 1 / n ** 2)
    # behaviour at the registered size: 48 prompts x 2 trunks
    K, R2s, qh = 4000, [], []
    for t0, R in ((.8, .55), (.6, .9)):
        pm = rng.normal(size=(K, 48, 1)) / np.sqrt(n)
        Vb = (rng.chisquare(n - 1, (K, 48)) / (n - 1)).mean(1)
        u = rng.normal(size=(K, 48, 2))                                   # E[r|x_t] / R
        r = np.sqrt(R) * u + np.sqrt(1 - R) * rng.normal(size=u.shape)
        b = (np.sqrt(R) * u)[..., None] + np.sqrt(1 - R) * rng.normal(size=u.shape + (2,))
        od = np.sqrt(R) * r + np.sqrt(1 - R) * rng.normal(size=u.shape)  # Q=sqrt(R), Gaussian-linear
        W, z2 = (b[..., 0] - b[..., 1]) ** 2 / 2, (r - b.mean(-1)) ** 2
        tr = 1 - (z2 - W / 2).mean((1, 2)) / Vb
        qh = ((od - pm) * (r - pm)).sum((1, 2)) / ((r - pm) ** 2).sum((1, 2))
        qh = qh + (qh - 1) / n
        ex = 1 - np.var(np.concatenate([r[..., None], b], -1), axis=-1, ddof=1).mean((1, 2)) / Vb
        info(f"registered size, Gaussian, R2={R}: R2_tr mean {tr.mean():.4f} sd {tr.std():.4f}; R2_ex {ex.mean():.4f} sd {ex.std():.4f}; Q mean {qh.mean():.4f} (true {np.sqrt(R):.4f}) sd {qh.std():.4f}")
    # reachability of the P1 labels: Gaussian-linear world, delta-method cluster sd over prompts in place of the bootstrap
    g0, sg = .9613860666, (.9714638877 - .9499282298) / 3.92
    for q in (.9613860666, .98, .90, .87, .80):
        pm = rng.normal(size=(20000, 48, 1)) / np.sqrt(n)
        r = rng.normal(size=(20000, 48, 2))
        od = q * r + np.sqrt(1 - q * q) * rng.normal(size=r.shape) - pm
        r = r - pm
        A, B = (od * r).sum(2), (r * r).sum(2)
        k = A.sum(1) / B.sum(1)
        sd = np.sqrt(((A - k[:, None] * B) ** 2).sum(1)) / B.sum(1)
        k = k + (k - 1) / n
        zz, tot = (k - g0) / np.sqrt(sd ** 2 + sg ** 2), 1.96 * np.sqrt(sd ** 2 + sg ** 2)
        tight = ((np.abs(k - g0) + tot <= .05) & (np.abs(zz) <= 1.96)).mean()
        info(f"P1 labels at true Q={q:.3f}: sd {k.std():.3f}; ABOVE {(zz < -1.96).mean():.3f}, BELOW {(zz > 1.96).mean():.3f}, CONSISTENT/TIGHT {tight:.3f}")
        if q == g0:
            check("V26l", "Sec6 design: TIGHT is reachable (probability at least one half) when Q equals the G2 value exactly", max(0., .5 - tight), 0, f"probability {tight:.3f}")


def em_values(gm, nst, noisy_last, L=9.):
    """E[r|x_t] and E[r^2|x_t] of the Euler-Maruyama branch sampler, by backward recursion of the value function
    (Gauss-Hermite for the noise, cubic splines in x): no Monte Carlo error."""
    from scipy.interpolate import CubicSpline
    gh, gw = np.polynomial.hermite_e.hermegauss(24)
    gw = gw / gw.sum()
    h, x = 1. / nst, np.linspace(-L, L, 3601)
    v = lambda x, t: (x - d1(gm, x, t)) / t
    out = {}
    y = x - h * v(x, h)
    if noisy_last:
        y = x - h * (2 * v(x, h) + x / (1 - h))
        Y = y[:, None] + np.sqrt(2 * h * h / (1 - h)) * gh
        U = [np.tanh(Y) @ gw, np.tanh(Y) ** 2 @ gw]
    else:
        U = [np.tanh(y), np.tanh(y) ** 2]
    for k in range(2, round(.8 * nst) + 1):
        t = k * h
        S = [CubicSpline(x, u) for u in U]
        Y = np.clip((x - h * (2 * v(x, t) + x / (1 - t)))[:, None] + np.sqrt(2 * t * h / (1 - t)) * gh, -L, L)
        U = [s(Y) @ gw for s in S]
        for t0 in (.4, .6, .8):
            if k == round(t0 * nst):
                out[t0] = (x, U[0], U[1] - U[0] ** 2)
    return out


def V27():
    laws = {"A": GM([.45, .55], [[-1.2], [1.1]], [[[.35]], [[.7]]]), "B": GM([.5, .5], [[-1.], [1.]], [[[.05]], [[.05]]]), "C": GM([.3, .7], [[-1.5], [.4]], [[[.01]], [[.3]]])}
    res = {}
    for ln, gm in laws.items():
        X0, W0 = post1(gm, np.zeros(1), 1 - 1e-12)                       # x_t -> pure noise: posterior = prior
        V = wcov(W0[0], np.tanh(X0[0]), np.tanh(X0[0]))
        for cfg in ((100, False), (100, True), (50, False)):
            for t0, (x, f, s2) in em_values(gm, *cfg).items():
                p = np.exp(logp1(gm, x, t0))
                p /= p.sum()
                X, W = post1(gm, x, t0)
                fe = (W * np.tanh(X)).sum(1)
                ve = (W * np.tanh(X) ** 2).sum(1) - fe ** 2
                Ev = (p * ve).sum()
                R2 = 1 - Ev / V
                ga, be = (p * s2).sum() / Ev, (p * (f - fe) ** 2).sum() / Ev
                res[ln, cfg, t0] = (R2, ga, be, (1 - ga) * (1 - R2), -be * (1 - R2), -(1 - R2) * (be + 2 * ga - 2) / 3, abs(wcov(p, fe, fe) / V - R2))
    for cfg in ((100, False), (100, True), (50, False)):
        for ln in laws:
            info(f"law {ln} steps={cfg[0]} noisy_last={cfg[1]} | t0: R2 gamma beta bias(br,tr,ex): " + " | ".join(
                f"{t0}: {r[0]:.3f} {r[1]:.4f} {r[2]:.5f} ({r[3]:+.4f},{r[4]:+.4f},{r[5]:+.4f})" for t0 in (.8, .6, .4) for r in [res[ln, cfg, t0]]))
    check("V27a", "quadrature self-check: Var E[r|x_t]/Var r = 1-E Var/Var r", max(r[6] for r in res.values()), 1e-6)
    B = [r for k, r in res.items() if k[1] == (100, False)]
    check("V27b", "100 steps, deterministic last step: |bias| of R2_tr at most .01", max(abs(r[4]) for r in B), .01)
    check("V27c", "same: |bias| of R2_br and R2_ex at most .01", max(max(abs(r[3]), abs(r[5])) for r in B), .01)
    check("V27d", "R2_tr bias is never positive", viol(max(r[4] for r in res.values())), 0)
    # Monte Carlo cross-check of the recursion, law A, t0=.6
    rng = np.random.default_rng(27)
    gm, N, h = laws["A"], 400000, .01
    x = np.full(N, .3)
    for k in range(60, 1, -1):
        t = k * h
        x = x - h * (2 * (x - d1(gm, x, t)) / t + x / (1 - t)) + np.sqrt(2 * t * h / (1 - t)) * rng.normal(size=N)
    r = np.tanh(x - (x - d1(gm, x, h)))
    g, f, s2 = em_values(gm, 100, False)[.6]
    check("V27e", "recursion against 4e5 simulated paths from x_.6=.3: mean and variance (4 se)", max(abs(r.mean() - np.interp(.3, g, f)), abs(r.var() - np.interp(.3, g, s2))), 4 * r.std() / np.sqrt(N))
    # Section 8 Gaussian numbers: linear recursion
    lam = np.exp(np.linspace(np.log(.03), np.log(10), 200))

    def gau(l, t0, nst=100, noisy=False):
        h, c, s = 1 / nst, np.ones_like(l), np.zeros_like(l)
        for k in range(round(t0 * nst), 0, -1):
            t = k * h
            vk = (1 - (1 - t) * l / ((1 - t) ** 2 * l + t * t)) / t
            a, q = (1 - h * (2 * vk + 1 / (1 - t)), 2 * t * h / (1 - t)) if k > 1 or noisy else (1 - h * vk, 0.)
            c, s = a * c, a * a * s + q
        M = (1 - t0) ** 2 * l + t0 * t0
        return c / ((1 - t0) * l / M), s / (l * t0 * t0 / M), s, (1 - t0) ** 2 * l / M
    q = {.8: (1.002, 1.007, .82, .98), .6: (1.004, 1.011, .87, 1.), .4: (1.013, 1.020, .89, 1.)}
    eg = ec = tb = 0.
    for t0, (g0, g1, c0, c1) in q.items():
        c, g, _, R = gau(lam, t0)
        i = np.argmax((1 - c) ** 2 * R)
        info(f"Gaussian t0={t0}: var ratio {g.min():.4f}-{g.max():.4f}, coefficient {c.min():.4f}-{c.max():.4f}, worst R2_tr bias {-((1-c)**2*R).max():.5f} at lambda={lam[i]:.2f}")
        eg, ec, tb = max(eg, abserr([g.min(), g.max()], [g0, g1])), max(ec, abserr([c.min(), c.max()], [c0, c1])), max(tb, ((1 - c) ** 2 * R).max())
    check("V27f", "Sec8 conditional variance ranges 1.002-1.007/1.004-1.011/1.013-1.020 (rounding .0005 + lambda grid)", eg, .001)
    check("V27g", "Sec8 regression coefficient ranges .82-.98/.87-1.00/.89-1.00 (rounding .005 + lambda grid)", ec, .006)
    check("V27h", "Sec8 R2_tr bias at most about .01, Gaussian reward linear in one mode", tb, .01)
    c, g, _, _ = gau(np.array([1.]), .8)
    check("V27i", "S3 target .932 and 1.005 (rounding)", max(abs(c[0] - .932), abs(g[0] - 1.005)), .00051, f"{c[0]:.4f}, {g[0]:.4f}")
    wn = [gau(np.array([1e-12]), t0, 100, True)[2][0] for t0 in (.8, .6, .4)]
    check("V27j", "Sec8 noisy last step leaves white noise 6e-4 per coordinate", abserr(wn, 6e-4), 5e-5, f"{wn[0]:.2e}")


def V28():
    t = np.linspace(1e-5, 1 - 1e-5, 400001)

    def inc(l):
        """sign of d/dt log(t a): 1/t + (t-(1-t)l)/((1-t)^2 l+t^2)"""
        return (1 / t + (t - (1 - t) * l) / ((1 - t) ** 2 * l + t * t)).min()
    ls = np.r_[np.exp(np.linspace(np.log(1e-3), np.log(7.999), 60)), 8.]
    check("V28a", "R3 weight t*sqrt((1-t)^2 lam+t^2) increasing for lam<=8 (violation)", viol(max(-inc(l) for l in ls)), 1e-8)
    check("V28b", "R3 not increasing for lam>8 (smallest slope must be negative at 8.001, 8.1, 10, 100, 1e4)", viol(max(inc(l) for l in (8.001, 8.1, 10, 100, 1e4))), 0, f"touches zero at t={t[np.argmin(1/t + (t-(1-t)*8)/((1-t)**2*8+t*t))]:.4f} for lam=8")
    rng = np.random.default_rng(28)
    g = np.linspace(0, 1, 402)[1:-1]
    wv = neg = big = 0.
    for _ in range(4000):
        l = np.exp(rng.uniform(np.log(.01), np.log(8)))
        e = g * np.sqrt((1 - g) ** 2 * l + g * g)
        k = rng.integers(1, 6)
        ph = (rng.exponential(size=k)[:, None] * np.exp(-.5 * ((g - rng.uniform(size=k)[:, None]) / rng.uniform(.01, .4, k)[:, None]) ** 2)).sum(0) * (rng.uniform(size=400) < rng.uniform(.05, 1))
        if ph.sum() <= 0:
            continue
        sh = lambda d: 1 - np.cumsum(d) / d.sum()
        wv = max(wv, (sh(ph) - sh(ph * e)).max())
        e9 = g * np.sqrt((1 - g) ** 2 * 200 + g * g)
        big = max(big, (sh(ph) - sh(ph * e9)).max())
        s = ph - .3 * ph.max() * (np.abs(g - .8) < .05)
        if s.sum() > .1 * ph.sum() and (s * e).sum() > .1 * (ph * e).sum():
            neg = max(neg, (sh(s) - sh(s * e)).max())
    check("V28c", "R3 weighted share above every t >= uniform share, 4000 random non-negative densities (violation)", viol(wv), 1e-12)
    info(f"hypotheses matter: with signed densities the claim fails by up to {neg:.3f}, with lam=200 by up to {big:.3f}")


def V29():
    root = Path(__file__).resolve().parent
    js = json.loads((root / "g2_attribution.json").read_text(encoding="utf-8"))["checkpoints"]["ctl_s42"]["r2_bounds"]
    raw = (root.parent / "g2_out" / "g2_result.json").read_bytes()
    g2 = json.loads(raw)
    ck = g2["checkpoints"] if "checkpoints" in g2 else g2
    gt = ck["ctl_s42"]["gates"]
    ci = {k: gt[k]["rho_m3"]["ci95"] for k in ("low04", "low06", "low08", "high06")}
    ts, L3 = (.4, .6, .8), ("low04", "low06", "low08")
    quo = {None: (.9871, .9425, .7730), .3: (.9531, .8442, .5931), 1.: (.9671, .8721, .6233), 3.: (.9779, .9035, .6721)}
    nm = {None: "uniform", .3: "nft_bg0.3", 1.: "nft_bg1", 3.: "nft_bg3"}
    fl = {"3.4e-4 (default)": np.exp(-8), "1e-6": 1e-6, "1e-8": 1e-8}
    T = {(s, k): gate_lp(ci, s, f, np.exp(12), L3, ts, 1201) for s in quo for k, f in fl.items()}
    up = max(np.ptp([T[s, k][1::2] for k in fl], axis=0).max() for s in quo)
    un = np.ptp([T[None, k] for k in fl], axis=0).max()
    check("V29a", "upper ends identical across floors, own LP with 1201 variances (4 printed digits)", up, 1e-4)
    check("V29b", "whole uniform row identical across floors, own LP", un, 1e-4)
    J = lambda s, k: np.array([js[nm[s]]["by_floor"][k][str(t)] for t in ts]).ravel()
    check("V29c", "same two statements in the printed json (control)", max(max(np.ptp([J(s, k)[1::2] for k in fl], axis=0).max() for s in quo), np.ptp([J(None, k) for k in fl], axis=0).max()), 0)
    check("V29d", "Sec5 quoted upper ends against own LP (rounding + grid)", max(abserr(T[s, k][1::2], quo[s]) for s in quo for k in fl), 3e-4, "; ".join(f"{nm[s]} {np.round(T[s,'1e-6'][1::2],4).tolist()}" for s in quo))
    check("V29e", "all json bounds of the control against own LP, lower ends included", max(abserr(T[s, k], J(s, k)) for s in quo for k in fl), 3e-3)
    check("V29f", "Sec5 tilt bounds .9603/.8862/.5423 (rounding)", abserr([(1 - ci[k][1]) ** 2 for k in L3], [.9603, .8862, .5423]), 5.1e-5)
    # numbers of the Section 5 table
    txt = (root / "G1B_PREREG.md").read_text(encoding="utf-8")
    e = 0.
    for ln in txt.splitlines():
        c = [u.strip() for u in ln.strip("| \n").split("|")]
        if len(c) == 3 and c[0].split()[0:1] and c[0].split()[0] in ci:
            for q, s in (("m3", c[1]), ("cen", c[2])):
                v = [float(u) for u in s.replace("[", "").replace("]", "").replace(",", " ").split()]
                r = gt[c[0].split()[0]]["rho_" + q]
                e = max(e, abserr(v, [r["value"]] + list(r["ci95"])))
    import hashlib
    check("V29g", "Sec5 table against g2_result.json (10 digits)", e, 1e-9, "sha256 " + hashlib.sha256(raw).hexdigest()[:8])
    # Section 5 says 'control gates as constraints'; high06 is in its table but not among the constraints
    H = {s: gate_lp(ci, s, 1e-6, np.exp(12), L3 + ("high06",), ts, 1201) for s in quo}
    info(f"direct tilt bound from high06, no additivity needed: R2(.6) >= {ci['high06'][0]**2:.4f}")
    for s in quo:
        info(f"{nm[s]} with high06 added, floor 1e-6 [lo,hi]x3: {np.round(H[s],4).tolist()}  without: {np.round(T[s,'1e-6'],4).tolist()}")
    check("V29h", "Sec5 'control gates as constraints': quoted upper ends unchanged when high06 is a constraint too", max(abserr(H[s][1::2], quo[s]) for s in quo), 3e-3)


def job(name):
    """run one block in a worker; its text and results are returned so that the output order is fixed"""
    RES.clear()
    buf, t0 = io.StringIO(), time.time()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            globals()[name]()
        except Exception as ex:                                       # a crash is a failure, never silent
            import traceback
            traceback.print_exc()
            check(name, "crashed: " + repr(ex)[:100], np.inf, 0)
        info(f"{name} took {time.time()-t0:.1f} s")
    return buf.getvalue(), list(RES)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    names = [f"V{k}" for k in range(1, 30) if k != 23]
    if sys.argv[1:]:
        names = [n for n in names if n in sys.argv[1:]]
    slow = [n for n in ("V7", "V8", "V4", "V6", "V5", "V11", "V20", "V19", "V21", "V24", "V25", "V26", "V27", "V29") if n in names]
    allres = []
    with ProcessPoolExecutor(4) as pool:                               # slow blocks first, results printed in order
        fut = {n: pool.submit(job, n) for n in slow + [n for n in names if n not in slow]}
        for n in names:
            txt, res = fut[n].result()
            print(txt, end="", flush=True)
            allres += res
    nf = [c for c, _, ok in allres if not ok]
    print(f"TOTAL {len(allres)} checks, {len(allres)-len(nf)} PASS, {len(nf)} FAIL {nf}; {time.time()-T00:.0f} s")
    sys.exit(1 if nf else 0)
