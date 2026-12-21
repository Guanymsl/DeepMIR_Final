"""Best-of-N analysis for the 10-s study (ported from final_project/scripts/make_report.py: bon_weights).

Input: a table V[prompt, k] of an evaluation metric and S[prompt, k] of the selector score over the
M = 16 candidates of the A0 pool (same seeds for every prompt). For each N in {1, 4, 8, 16} it returns
the EXACT expectation, over all uniformly random N-subsets of the M candidates, of the metric of the
candidate the selector ranks highest -- no Monte-Carlo noise -- with a paired prompt-bootstrap CI.
Selector = the new team RM once delivered (never the metric being reported, to avoid circularity).
"""
import math
import numpy as np


def bon_weights(M, N):
    """P(the candidate of selector rank r (0 = best) is the top of a random N-subset of M)."""
    w = np.zeros(M)
    for r in range(M - N + 1):
        w[r] = math.comb(M - 1 - r, N - 1) / math.comb(M, N)
    return w


def expected_bon(V, S, N):
    """Per-prompt expected metric of Best-of-N; V, S: arrays [prompts, M]."""
    order = np.argsort(-S, axis=1, kind="stable")
    return (np.take_along_axis(V, order, 1) * bon_weights(V.shape[1], N)).sum(1)


def boot_ci(x, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def bon_curve(V, S, Ns=(1, 4, 8, 16), B=10000):
    """Gain over N = 1 with paired bootstrap CI, per N."""
    base = expected_bon(V, S, 1)
    return {N: {"mean": float(expected_bon(V, S, N).mean()),
                "gain_vs_N1": boot_ci(expected_bon(V, S, N) - base, B)} for N in Ns if N <= V.shape[1]}
