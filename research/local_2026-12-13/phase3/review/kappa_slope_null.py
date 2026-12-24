"""Reproduce scripts/real_credit_tails.py 'kappa_signal_slope' on synthetic Gaussian nulls (no real data).

Statistic (exactly as in the script, per stage): lg = D/(s+eps), lp = D/(ref+eps), ag = (R-Rbar)/(s+eps),
ap = (R-Rbar)/(ref+eps);  kappa = (sum lg*lp / sum lp^2) / (sum ag*ap / sum ap^2).
References:
  fixed     ref = true sigma_R of the group (truly fixed)
  pooled    ref = sqrt(mean over the 8 groups of the batch of per-group population variance) (script)
  pooled_ex ref = same over the 7 other groups (independent of the own group)
Scenarios: homogeneous sigma; heterogeneous per-prompt sigma_b (lognormal, sd of log = 0.35 / 0.5).
Also: sampling spread of the statistic at the script's size (736 groups = 92 batches of 8).
"""
import numpy as np

G, T, B, EPS = 4, 30, 8, 1e-4


def stat(nb, rng, ref_kind, het=0.0):
    r = rng.standard_normal((nb, B, G, T))
    sig = np.exp(het * rng.standard_normal((nb, B, 1, 1)))
    r = r * sig
    R = r.mean(-1)                                            # [nb,B,G]
    s = R.std(-1)                                             # [nb,B]
    D = r - r.mean(-2, keepdims=True) - r.mean(-1, keepdims=True) + r.mean((-2, -1), keepdims=True)
    within = ((R - R.mean(-1, keepdims=True)) ** 2).mean(-1)  # [nb,B]
    if ref_kind == "fixed":
        ref = sig[..., 0, 0] / np.sqrt(T)
    elif ref_kind == "pooled":
        ref = np.sqrt(within.mean(-1, keepdims=True)) * np.ones((1, B))
    elif ref_kind == "pooled_ex":
        ref = np.sqrt((within.sum(-1, keepdims=True) - within) / (B - 1))
    Rd = R - R.mean(-1, keepdims=True)
    lg, lp = D / (s + EPS)[..., None, None], D / (ref + EPS)[..., None, None]
    ag, ap = Rd / (s + EPS)[..., None], Rd / (ref + EPS)[..., None]
    return ((lg * lp).sum() / (lp * lp).sum()) / ((ag * ap).sum() / (ap * ap).sum())


def main():
    rng = np.random.default_rng(12345)
    print("Large-sample value of the script statistic (20 x 20000 batches each; mean +- se):")
    for het in (0.0, 0.35, 0.5):
        for kind in ("fixed", "pooled", "pooled_ex"):
            v = np.array([stat(20000, rng, kind, het) for _ in range(20)])
            print(f"  het={het:4.2f} ref={kind:9s}: {v.mean():.4f} +- {v.std(ddof=1)/np.sqrt(len(v)):.4f}")
    print("Sampling spread at the script's size (92 batches = 736 groups), homogeneous, pooled ref:")
    v = np.array([stat(92, rng, "pooled") for _ in range(2000)])
    print(f"  mean {v.mean():.4f}, sd {v.std(ddof=1):.4f}, 2.5/97.5% {np.percentile(v,2.5):.3f}/{np.percentile(v,97.5):.3f}")
    v = np.array([stat(92, rng, "fixed") for _ in range(2000)])
    print(f"  fixed ref: mean {v.mean():.4f}, sd {v.std(ddof=1):.4f}")


if __name__ == "__main__":
    main()
