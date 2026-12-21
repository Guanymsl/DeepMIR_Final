"""Linear-Gaussian shared-basis policy used by K1 / K2 / S1 / A1.

x = m + xi, m = B theta (B: T x K basis), xi ~ N(0, Sx), Sx = AR(1) (or circulant AR(1)).
Exact score:  d/dtheta log p(x) = B^T Sx^{-1} xi.   Per-bin share: h_t = B_t * (Sx^{-1} xi)_t.
Rewards: r_t = f_t(x) + noise, with quadratic f_u(x) = g_u.x + x^T H_u x.
Stein: E[f_u(x) (Sx^{-1} xi)_t] = E[d f_u / d x_t] = (g_u + 2 H_u m)_t, hence the exact kernel
    Gamma_ut = Cov(r_u, h_t) = B_t * (g_u + 2 H_u m)_t          (K-vector).
"""
import numpy as np


def ar1_cov(T, rho, circulant=False):
    i = np.arange(T)
    d = np.abs(i[:, None] - i[None])
    if circulant:
        d = np.minimum(d, T - d)
    return rho ** d


def basis(T, K, kind="rbf", width=None):
    t = np.arange(T)
    if kind == "rbf":
        centers = np.linspace(0, T - 1, K)
        width = width or (T / K)
        Bm = np.exp(-0.5 * ((t[:, None] - centers[None]) / width) ** 2)
    elif kind == "cos":
        Bm = np.stack([np.cos(np.pi * k * (t + 0.5) / T) for k in range(K)], 1)
    elif kind == "eye":
        Bm = np.eye(T)
    else:
        raise ValueError(kind)
    return Bm


class Model:
    """rewards: dict(g [T,T] rows g_u, H [T,T,T] H_u, noise_sd, noise ('gauss'|'t3'))."""

    def __init__(self, T=30, K=6, rho=0.7, kind="cos", circulant=False, Bm=None, theta=None):
        self.T = T
        self.Bm = basis(T, K, kind) if Bm is None else Bm
        self.K = self.Bm.shape[1]
        self.Sx = ar1_cov(T, rho, circulant)
        self.L = np.linalg.cholesky(self.Sx)
        self.P = np.linalg.inv(self.Sx)
        self.theta = np.zeros(self.K) if theta is None else theta
        self.g = np.zeros((T, T))
        self.Hd = []          # list of (u, a, b, coef): term coef * x_a * x_b in f_u
        self.noise_sd = 1.0
        self.noise = "gauss"

    @property
    def m(self):
        return self.Bm @ self.theta

    def sample(self, rng, shape):
        """x, eta = Sx^{-1} xi, clean f [..., T]."""
        z = rng.standard_normal(shape + (self.T,))
        xi = z @ self.L.T
        x = self.m + xi
        eta = xi @ self.P          # P symmetric
        f = x @ self.g.T
        for (u, a, b, coef) in self.Hd:
            f[..., u] += coef * x[..., a] * x[..., b]
        return x, eta, f

    def rewards(self, rng, f):
        if self.noise == "gauss":
            e = rng.standard_normal(f.shape)
        elif self.noise == "t3":
            e = rng.standard_t(3, size=f.shape) / np.sqrt(3.0)   # unit variance
        else:
            raise ValueError(self.noise)
        return f + self.noise_sd * e

    def dfdx_mean(self):
        """D[u, t] = E[d f_u / d x_t] = (g_u + 2 H_u m)_t (H_u symmetrised implicitly)."""
        D = self.g.copy()
        m = self.m
        for (u, a, b, coef) in self.Hd:
            D[u, a] += coef * m[b]
            D[u, b] += coef * m[a]
        return D

    def Gamma(self):
        """Gamma[u, t, :] = Cov(r_u, h_t) = B_t * D[u,t]."""
        D = self.dfdx_mean()
        return D[:, :, None] * self.Bm[None, :, :]

    def k1_prediction(self, lam, G, sigma, q=None):
        T = self.T
        q = np.full(T, 1.0 / T) if q is None else q
        Gm = self.Gamma()
        glob = np.einsum("u,utk->k", q, Gm)
        diag = np.einsum("ttk->k", Gm)
        return (G - 1) / G / sigma * ((1 - lam) * glob + lam * diag), glob, diag

    def grad_ER(self, q=None):
        T = self.T
        q = np.full(T, 1.0 / T) if q is None else q
        return self.Bm.T @ (q @ self.dfdx_mean())
