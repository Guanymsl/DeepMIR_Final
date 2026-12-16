"""Study 6 library: global reference-constraint controllers, linear stability of the outer (coefficient) loop,
inner Adam-momentum stability on a quadratic penalty, and a per-coordinate AdamW toy plant.

All controllers act once per update on a windowed estimate D_hat of the global deviation D (NFT: velocity MSE to
the reference; DDPO: its own KL metric - the two are NOT comparable in absolute value, see
math/ddpo_vs_nft/DDPO_VS_NFT.md section 6). Pure numpy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


# ------------------------------------------------------------------------------------------- controllers
@dataclass
class Ctl:
    """Stateful coefficient controller. kind in {fixed, ziegler, v2, v3, dual, pid, logpi}."""
    kind: str
    target: float
    c0: float = 1e-4
    c_min: float = 1e-4
    c_max: float = 100.0
    window: int = 10
    gain: float = 1.0           # multiplies the controller's main gain (sensitivity sweeps)
    c_scale: float = 3.0        # coefficient scale for additive (dual / PID) laws
    c_act: float = 3.0          # v3 activation value
    delta: float = 0.05         # v3 rate limit
    kp: float = 0.5
    ki: float = 0.05
    kd: float = 0.0
    c: float = field(init=False)
    active: bool = field(init=False, default=False)
    hist: List[float] = field(init=False, default_factory=list)
    integ: float = field(init=False, default=0.0)
    prev_e: float = field(init=False, default=0.0)
    frozen: int = field(init=False, default=0)

    def __post_init__(self):
        self.c = float(self.c0)

    def d_hat(self):
        w = self.hist[-int(self.window):]
        return sum(w) / len(w)

    def step(self, d_obs: float) -> float:
        """Feed the deviation logged for the update just finished; returns c for the next update."""
        self.hist.append(float(d_obs))
        dh, last, eps = self.d_hat(), self.hist[-1], self.target
        k = self.kind
        if k == "fixed":
            return self.c
        if k == "ziegler":           # Ziegler et al. 2019 sec 2.2: beta <- beta (1 + K_beta e), e clipped +-0.2
            e = max(-0.2, min(0.2, dh / eps - 1.0))
            self.c = min(self.c_max, max(self.c_min, self.c * (1.0 + 0.1 * self.gain * e)))
        elif k == "v2":              # dual_reference_v2: c exp(k clip(e, +-0.2)), anti-windup
            e = max(-0.2, min(0.2, dh / eps - 1.0))
            if (dh > eps) != (last > eps):
                e = 0.0
                self.frozen += 1
            self.c = min(self.c_max, max(self.c_min, self.c * math.exp(self.gain * e)))
        elif k == "v3":              # dual_reference_v3: activation jump, rate limit delta, anti-windup
            if not self.active:
                if dh > eps:
                    self.c = max(self.c, self.c_act)
                    self.active = True
                return self.c
            e = max(-self.delta * self.gain, min(self.delta * self.gain, dh / eps - 1.0))
            if (dh > eps) != (last > eps):
                e = 0.0
                self.frozen += 1
            self.c = min(self.c_max, max(self.c_min, self.c * math.exp(e)))
        elif k == "dual":            # projected dual ascent on c (additive integral control), normalised error
            e = dh / eps - 1.0
            self.c = min(self.c_max, max(self.c_min, self.c + self.gain * self.ki * self.c_scale * e))
        elif k == "pid":             # Stooke et al. 2020 PID Lagrangian (normalised error, projected integral)
            e = dh / eps - 1.0
            self.integ = max(0.0, self.integ + e)
            de = e - self.prev_e
            self.prev_e = e
            self.c = min(self.c_max, max(self.c_min, self.gain * self.c_scale * (self.kp * e + self.ki * self.integ
                                                                               + self.kd * de)))
        elif k == "logpi":           # PI in log space on log error (scale-free)
            le = max(-1.0, min(1.0, math.log(max(dh, 1e-12) / eps)))
            self.integ += le
            self.c = min(self.c_max, max(self.c_min, self.c_scale * math.exp(self.gain * (self.kp * le + self.ki * self.integ))))
        else:
            raise ValueError(k)
        return self.c


def replay(kind: str, devs, **kw) -> Dict:
    """Replay a controller on a logged deviation sequence (exact for the open-loop log; NOT a counterfactual)."""
    ctl = Ctl(kind, **kw)
    cs, act = [], []
    for d in devs:
        cs.append(ctl.c)
        act.append(ctl.active)
        ctl.step(d)
    return {"c_used": np.array(cs), "active": np.array(act), "frozen_updates": ctl.frozen}


# ------------------------------------------------------------------------------- linear stability (outer)
def char_roots_window(kb: float, W: int, tau: float = 0.0) -> np.ndarray:
    """Roots of the linearised log-space integral loop
         x_{u+1} = x_u + k * mean_{i<W} y_{u-i},   plant: y = -b x (static, tau = 0)
       or first-order lag y_{u+1} = y_u + a(-b x_u - y_u), a = 1/(1+tau) (tau updates).
    kb = k*b (b = |d log D / d log c|). Returns the characteristic roots in z."""
    if tau <= 0:
        # z^W - z^{W-1} + (kb/W)(z^{W-1} + ... + 1) = 0
        coef = np.zeros(W + 1)
        coef[0] = 1.0
        coef[1] -= 1.0
        coef[1:] += kb / W
        return np.roots(coef)
    a = 1.0 / (1.0 + tau)
    # state: x, y and W-1 lagged y's. Build companion matrix.
    n = 2 + (W - 1)
    A = np.zeros((n, n))
    # x_{u+1} = x_u + (k/W)*(y_u + y_{u-1} + ... + y_{u-W+1}); we work in units with b = 1, k -> kb
    A[0, 0] = 1.0
    A[0, 1] = kb / W
    A[0, 2:] = kb / W
    # y_{u+1} = (1-a) y_u - a x_u
    A[1, 0] = -a
    A[1, 1] = 1 - a
    # lag chain
    if W > 1:
        A[2, 1] = 1.0
        for i in range(3, n):
            A[i, i - 1] = 1.0
    return np.linalg.eigvals(A)


def max_stable_kb(W: int, tau: float = 0.0, lo=1e-4, hi=10.0, iters=60) -> float:
    """Largest kb with all roots strictly inside the unit circle (bisection; monotone in practice)."""
    def stable(kb):
        return np.max(np.abs(char_roots_window(kb, W, tau))) < 1 - 1e-9
    if not stable(lo):
        return 0.0
    if stable(hi):
        return hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if stable(mid) else (lo, mid)
    return lo


def delay_bound_levin_may(L: int) -> float:
    """x_{n+1} = x_n - K x_{n-L} is asymptotically stable iff 0 < K < 2 sin(pi / (2(2L+1))) (Levin & May 1976)."""
    return 2.0 * math.sin(math.pi / (2 * (2 * L + 1)))


def max_stable_K_pure_delay(L: int, hi=2.5, iters=60) -> float:
    def stable(K):
        coef = np.zeros(L + 2)
        coef[0], coef[1], coef[-1] = 1.0, -1.0, K
        return np.max(np.abs(np.roots(coef))) < 1 - 1e-9
    lo = 1e-6
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if stable(mid) else (lo, mid)
    return lo


# --------------------------------------------------------------------- inner loop: momentum on a quadratic
def momentum_quadratic_roots(K: float, beta1: float = 0.9) -> np.ndarray:
    """EMA-momentum (Adam with frozen v) on a quadratic: e_{t+1} = (1 + b1 - K) e_t - b1 e_{t-1}, with
    K = alpha * c * kappa * (1 - b1), alpha = lr / sqrt(v). Stable iff 0 < K < 2 (1 + b1)."""
    return np.roots([1.0, -(1 + beta1 - K), beta1])


# ------------------------------------------------------------------------------------- AdamW toy plant
@dataclass
class PlantCfg:
    N: int = 4000
    lr: float = 1e-5
    sigma: float = 4.45e-6          # per-coordinate gradient noise (NFT RMS, STABILITY sec 5)
    snr: float = 0.2                # mean signal / noise at u = 640 (signal grows as sqrt(u/640))
    alpha_growth: float = 0.5
    h: float = 1.0                  # deviation metric scale (calibrated so free excess(640) matches logs)
    floor: float = 1.45e-4          # numerical deviation floor (bf16, STABILITY sec 1)
    obs_sd: float = 0.0             # multiplicative lognormal measurement noise of the logged D
    kappa: float = 1.0              # penalty-gradient scale (calibrated)
    steps_per_update: int = 1       # NFT 1, DDPO 2 AdamW steps per update
    b1: float = 0.9
    b2: float = 0.999
    eps: float = 1e-8
    wd: float = 0.01
    decoupled: bool = False         # penalty applied outside Adam (parameter shrink toward the reference)


def run_plant(cfg: PlantCfg, ctl: Optional[Ctl], T: int = 640, seed: int = 0, fixed_c: Optional[float] = None) -> Dict:
    rng = np.random.default_rng(seed)
    N = cfg.N
    mu_dir = rng.normal(0, 1, N)
    delta = np.zeros(N)
    m = np.zeros(N)
    v = np.zeros(N)
    t = 0
    c = ctl.c if ctl is not None else (fixed_c if fixed_c is not None else 0.0)
    D_true, D_obs, C, J, step_rms = [], [], [], [], []
    for u in range(1, T + 1):
        mu = cfg.snr * cfg.sigma * math.sqrt(u / 640.0) ** (2 * cfg.alpha_growth) * mu_dir
        for _ in range(cfg.steps_per_update):
            t += 1
            g = -mu + cfg.sigma * rng.normal(0, 1, N)          # loss gradient: descent moves delta along mu
            if not cfg.decoupled:
                g = g + c * cfg.kappa * 2 * cfg.h * delta      # penalty gradient c * dD/d delta (scaled)
            m = cfg.b1 * m + (1 - cfg.b1) * g
            v = cfg.b2 * v + (1 - cfg.b2) * g * g
            mh, vh = m / (1 - cfg.b1 ** t), v / (1 - cfg.b2 ** t)
            stp = mh / (np.sqrt(vh) + cfg.eps)
            delta = delta - cfg.lr * stp - cfg.lr * cfg.wd * delta
            if cfg.decoupled:                                   # decoupled anchor: shrink toward the reference
                delta = delta * max(0.0, 1.0 - cfg.lr * c * cfg.kappa)
        Dx = cfg.h * float(np.mean(delta ** 2))
        Dt = cfg.floor + Dx
        Do = Dt * math.exp(cfg.obs_sd * rng.normal() - 0.5 * cfg.obs_sd ** 2) if cfg.obs_sd > 0 else Dt
        D_true.append(Dt)
        D_obs.append(Do)
        C.append(c)
        J.append(float(mu_dir @ delta) / math.sqrt(N))         # first-order reward gain along the signal
        step_rms.append(float(np.sqrt(np.mean(stp ** 2))))
        if ctl is not None:
            c = ctl.step(Do)
    return {"D_true": np.array(D_true), "D_obs": np.array(D_obs), "c": np.array(C), "J": np.array(J),
            "step_rms": np.array(step_rms), "frozen": (ctl.frozen if ctl is not None else 0)}


def band_metrics(D: np.ndarray, target: float, c: np.ndarray, J: np.ndarray, step_rms: np.ndarray,
                 start: Optional[int] = None) -> Dict:
    """Control metrics on the TRUE deviation (window-10 smoothed for overshoot)."""
    Ds = np.convolve(D, np.ones(10) / 10, mode="full")[:len(D)]
    cross = np.where(Ds > target)[0]
    first = int(cross[0]) if len(cross) else None
    s = first if start is None else start
    lo, hi = 0.5 * target, 2.0 * target
    after = D[s:] if s is not None else D[-1:]
    return {"first_cross": first,
            "frac_in_band_after_cross": float(np.mean((after >= lo) & (after <= hi))) if s is not None else float("nan"),
            "overshoot_max_over_target": float(Ds[s:].max() / target) if s is not None else float(Ds.max() / target),
            "final20_over_target": float(D[-20:].mean() / target),
            "c_max": float(c.max()), "c_final": float(c[-1]),
            "J_final": float(J[-1]), "step_rms_final": float(step_rms[-20:].mean())}


# --------------------------------------------------------------- integrating plant + (P)I outer controller
def char_roots_integrating_plant(bkI: float, bkP: float) -> np.ndarray:
    """Linearised outer loop with an INTEGRATING plant in log space,
         y_{u+1} = y_u + s - b (x_u - x*)          (deviation keeps growing while c is below its balance value)
       and a velocity-form PI controller on log c,
         x_u = x_{u-1} + kI e_u + kP (e_u - e_{u-1}),  e = y - y*.
       Characteristic polynomial: z^2 + (bkP + bkI - 2) z + (1 - bkP) = 0.
       Pure integral (bkP = 0): double root pair on |z| = 1 (sustained oscillation).
       Stable iff 0 < bkP < 2, bkI > 0 and 2 bkP + bkI < 4 (Jury)."""
    return np.roots([1.0, bkP + bkI - 2.0, 1.0 - bkP])


def simulate_integrating_loop(bkI: float, bkP: float, T: int = 400, e0: float = 1.0) -> np.ndarray:
    """Direct simulation of the same linear recursions (b = 1 units, s absorbed into x*): returns |e_u|."""
    y, x_prev, e_prev = e0, 0.0, e0
    x = x_prev + bkI * e0          # first controller move
    out = [abs(e0)]
    for _ in range(T):
        y = y - x                  # y_{u+1} = y_u - (x_u - x*), x* = 0, y* = 0
        e = y
        x_new = x + bkI * e + bkP * (e - e_prev)
        e_prev, x = e, x_new
        out.append(abs(e))
    return np.array(out)


# ------------------------------------------- corrections after the independent check (anti-windup, windowing)
def radius_windowed_pi_integrating(bkI: float, bkP: float, W: int) -> float:
    """Spectral radius of the integrating plant y_{u+1} = y_u - b x_u with a velocity-form PI controller acting on the
    W-update moving average of y: x_u = x_{u-1} + kI ebar_u + kP (ebar_u - ebar_{u-1}). W = 1 reproduces
    char_roots_integrating_plant."""
    n = W + 2

    def step(s):
        ys, xprev = list(s[:W + 1]), s[W + 1]
        e_now, e_prev = float(np.mean(ys[:W])), float(np.mean(ys[1:W + 1]))
        x = xprev + bkI * e_now + bkP * (e_now - e_prev)
        return np.array([ys[0] - x] + ys[:W] + [x])

    M = np.column_stack([step(np.eye(n)[i]) for i in range(n)])
    return float(np.abs(np.linalg.eigvals(M)).max())


def relay_static_plant(kind: str, anti_windup: bool, b: float = 2.0, W: int = 10, delay: int = 0, T: int = 3000,
                       x0: float = 0.5) -> np.ndarray:
    """Nonlinear v2 / v3 law (k = 1, clip 0.2 / 0.05) on a static plant log(D/eps) = -b (x_{u-delay} - x*), x = log c,
    with or without the sign-agreement anti-windup rule. Returns the log c trajectory (x* = 0)."""
    clip = 0.2 if kind == "v2" else 0.05
    x, hist, xs = x0, [], [x0] * (delay + 1)
    out = []
    for _ in range(T):
        D = math.exp(-b * xs[-1 - delay])
        hist.append(D)
        dh = sum(hist[-W:]) / len(hist[-W:])
        e = max(-clip, min(clip, dh - 1.0))
        if anti_windup and ((dh > 1.0) != (D > 1.0)):
            e = 0.0
        x += e
        xs.append(x)
        out.append(x)
    return np.array(out)


def relay_integrating_plant(kind: str, anti_windup: bool, b: float = 0.05, W: int = 10, noise: float = 0.0,
                            kp_log: float = 0.0, T: int = 6000, seed: int = 0) -> np.ndarray:
    """Crude nonlinear check: v2 / v3 law (optionally + kp_log * clip(log(D_hat/eps), +-1) on log c) on a PURE
    integrating plant y_{u+1} = y_u - b x_eff (y = log(D/eps), drift and x* absorbed), lognormal measurement noise.
    Returns the y trajectory. Amplitudes of a pure integrator are not realistic; only the comparison is."""
    rng = np.random.default_rng(seed)
    clip = 0.2 if kind == "v2" else 0.05
    y, x, hist, ys = 0.3, 0.0, [], []
    for _ in range(T):
        Dobs = math.exp(y + noise * rng.normal())
        hist.append(Dobs)
        dh = sum(hist[-W:]) / len(hist[-W:])
        e = max(-clip, min(clip, dh - 1.0))
        if anti_windup and ((dh > 1.0) != (Dobs > 1.0)):
            e = 0.0
        x += e
        y -= b * (x + kp_log * max(-1.0, min(1.0, math.log(dh))))
        ys.append(y)
    return np.array(ys)
