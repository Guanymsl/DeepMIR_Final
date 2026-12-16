"""Study 1 helpers: closed forms vs G, the fixed-budget G* trade-off, and the GPU cost model.

Imports the shared general-G library (../study2_shrinkage_advantage/advlib.py), which itself imports
../../math/estimators/estimators.py.  Nothing is duplicated.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_S2 = Path(__file__).resolve().parents[1] / "study2_shrinkage_advantage"
if str(_S2) not in sys.path:
    sys.path.insert(0, str(_S2))
import advlib as L  # noqa: E402


# ------------------------------------------------------------------------------ fixed rollouts per update: N = B G
def mse_fixed_N_loo(G, N, Vb, Vw):
    """Per-update MSE of the LOO (= rescaled mean-centred) gradient vs the POPULATION gradient, B = N/G prompts.

    MSE = (1/B) [Vb + Vw/(G-1)] = (G/N) [Vb + Vw/(G-1)]   (weak-signal score model; Vb = tr Var_p grad J_p,
    Vw = E[sigma_p^2] tr Sigma_S, i.e. per-sample within-prompt gradient noise).  Study 1 RECORD.md section 5."""
    G = np.asarray(G, float)
    return G / N * (Vb + Vw / (G - 1))


def gstar_loo(ratio):
    """Continuous minimiser of G Vb + G Vw/(G-1):  G* = 1 + sqrt(Vw/Vb)."""
    return 1 + math.sqrt(ratio)


def mse_fixed_N_current(G, N, VbZ, T):
    """Same for the SD-normalised (current) estimator vs the STANDARDISED population gradient, after the fair
    (expected-step-matching) rescale 1/kappa_G:  MSE = (G/N) [VbZ + T/(G kappa_G^2)]  (joint-Gaussian, eps = 0)."""
    G = np.atleast_1d(np.asarray(G, float))
    k2 = np.array([L.kappa(int(g)) ** 2 if float(g).is_integer() else np.nan for g in G])
    return G / N * (VbZ + T / (G * k2))


def gstar_current(VbZ, T, Gmax=4096):
    """Integer minimiser of G VbZ + T/kappa_G^2 over G = 2..Gmax."""
    Gs = np.arange(2, Gmax + 1)
    f = Gs * VbZ + T / np.array([L.kappa(int(g)) ** 2 for g in Gs])
    return int(Gs[np.argmin(f)])


def gstar_integer_loo(ratio, Gmax=4096):
    Gs = np.arange(2, Gmax + 1)
    f = Gs + Gs * ratio / (Gs - 1)
    return int(Gs[np.argmin(f)])


# ------------------------------------------------------------------------------ cost model
def update_seconds(G, B=1, t_gen=1.484, t_other=1.0, c0=0.5):
    """T_update = c0 + B G (t_gen + t_other).  t_gen measured (10-s, 5070 Ti, base model, sequential seeds);
    t_other = RM + NFT/DDPO training per clip (UNMEASURED at 10 s); c0 = per-update overhead (30-s fit: <= 0.9 s)."""
    return c0 + B * G * (t_gen + t_other)


def budget_table(Gs, n_rollouts, t_gen, t_other, c0, B=1):
    """For a fixed rollout budget: updates, prompts covered, GPU-min.  For a fixed GPU-min (that of G = 4):
    rollouts and updates affordable at each G."""
    T4 = n_rollouts / (4 * B) * update_seconds(4, B, t_gen, t_other, c0)
    rows = []
    for G in Gs:
        U = n_rollouts / (G * B)
        sec = U * update_seconds(G, B, t_gen, t_other, c0)
        U_t = T4 / update_seconds(G, B, t_gen, t_other, c0)
        rows.append({"G": G, "B": B, "fixed_rollouts": {"updates": U, "prompts_covered": U * B, "gpu_min": sec / 60},
                     "fixed_gpu_min": {"gpu_min": T4 / 60, "updates": U_t, "rollouts": U_t * G * B,
                                       "prompts_covered": U_t * B}})
    return rows
