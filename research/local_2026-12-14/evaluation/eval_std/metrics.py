"""Distribution and paired statistics. Standard definitions are kept unchanged; corrected / robust variants are
separate functions and always reported next to the standard value.

frechet(mu1,S1,mu2,S2) = |mu1-mu2|^2 + tr S1 + tr S2 - 2 tr (S1 S2)^{1/2}      (Kilgour et al. 2019; Heusel et al. 2017)
  tr (S1 S2)^{1/2} is computed as sum sqrt(max(eig(S1 S2), 0)): S1 S2 is similar to S1^{1/2} S2 S1^{1/2} (PSD), so this
  equals the scipy.linalg.sqrtm trace used by pytorch-fid / fadtk whenever that is real, and stays stable when n < d.
fd(X, Y): sample mean and np.cov (ddof = 1) of the rows (frames or clips), as in fadtk / pytorch-fid.
fd_inf: Chong & Forsyth (2020) / fadtk --inf: FD of random size-n subsets of X against all of Y, linear fit in 1/n,
  intercept reported (only meaningful when the smallest n is well above the dimension).
kid: unbiased MMD^2 with the cubic polynomial kernel k(x,y) = (x.y/d + 1)^3 (Binkowski et al. 2018).
"""
import numpy as np


def frechet(mu1, s1, mu2, s2):
    diff = mu1 - mu2
    ev = np.linalg.eigvals(s1 @ s2)
    tr_sqrt = np.sqrt(np.clip(ev.real, 0, None)).sum()
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2 * tr_sqrt)


def stats(X):
    X = np.asarray(X, np.float64)
    return X.mean(0), np.cov(X, rowvar=False)


def fd(X, Y):
    return frechet(*stats(X), *stats(Y))


def fd_inf(X, Y, ns=None, reps=5, seed=0):
    rng = np.random.default_rng(seed)
    X = np.asarray(X, np.float64)
    muy, sy = stats(Y)
    ns = ns or np.linspace(max(len(X) // 5, 2), len(X), 8).astype(int)
    pts = [(1 / n, frechet(*stats(X[rng.choice(len(X), n, replace=False)]), muy, sy)) for n in ns for _ in range(reps)]
    a, b = np.array(pts).T
    slope, icpt = np.polyfit(a, b, 1)
    return float(icpt), float(slope)


def kid(X, Y):
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    d = X.shape[1]
    k = lambda A, B: (A @ B.T / d + 1) ** 3
    m, n = len(X), len(Y)
    kxx, kyy, kxy = k(X, X), k(Y, Y), k(X, Y)
    return float((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (n * (n - 1))
                 - 2 * kxy.mean())


def paired_perm(a_items, b_items, stat, B=200, seed=0):
    """Paired permutation test: swap the two members of each pair at random (exchangeable under H0: the two arms
    produce the same distribution given the prompt). a_items/b_items are lists of per-clip arrays (rows = frames)."""
    rng = np.random.default_rng(seed)
    obs = stat(np.concatenate(a_items), np.concatenate(b_items))
    ge = 1
    for _ in range(B):
        s = rng.random(len(a_items)) < .5
        A = [b if t else a for a, b, t in zip(a_items, b_items, s)]
        Bb = [a if t else b for a, b, t in zip(a_items, b_items, s)]
        ge += stat(np.concatenate(A), np.concatenate(Bb)) >= obs
    return obs, ge / (B + 1)


def boot_ci(d, B=10000, seed=0, alpha=.05):
    d = np.asarray(d, np.float64)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def sign_flip_p(x):
    """Exact two-sided sign-flip p for the mean of independent units (e.g. training seeds)."""
    x = np.asarray(x, np.float64)
    n = len(x)
    signs = np.array(np.meshgrid(*[[-1, 1]] * n)).reshape(n, -1).T
    return float((np.abs(signs @ x) >= abs(x.sum()) - 1e-12).mean())


def mean_pairwise_cos_dist(E):
    E = np.asarray(E, np.float64)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    C = E @ E.T
    n = len(E)
    return float(1 - (C.sum() - n) / (n * (n - 1)))
