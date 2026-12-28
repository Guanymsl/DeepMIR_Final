"""Numeric checks for math/MATH_PHASE2.md (Propositions L1, L2, W1, T1). CPU, numpy.
L1  per-second credit alignment rho(lambda): closed form (iid and general covariance) vs direct credit replay.
L2  constant-LR Adam equilibrium on an independent per-second quadratic bandit: stationary error vs lambda
    (prediction: proportional to 1/rho(lambda)); SGD contrast.               [SYNTHETIC simulation]
W1  optimal tail weight w* = s2 / (s2 + 6B) under a shared-quality + tail-energy-bias model, estimated on
    the calibration fold (regen orig clips), compared with the empirical Audiobox-agreement curve.
T1  deterministic firing time of a relative-to-warm-up drift rule for power-law deviation growth.
Output: results/math_phase2.json, logs/math_phase2.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import credit_ref as CR  # noqa: E402
from c2 import RES  # noqa: E402
from p0_posnorm import groups  # noqa: E402

LOG = Path(__file__).resolve().parents[1] / "logs/math_phase2.txt"
T, TB, A = 30, 24, 5.0
L, out = [], {}
LAMS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


def rho_iid(lam, T=T):
    return np.sqrt(T) * ((1 - lam) / T + lam) / np.sqrt(1 + lam ** 2 * (T - 1))


def rho_sigma(lam, S):
    """Alignment of c_t = (1-lam) Rbar/s + lam r_t/s with r_t, given the within-group covariance S (TxT)."""
    T_ = S.shape[0]
    one = np.ones(T_)
    S1 = S @ one
    cov = (1 - lam) * S1 / T_ + lam * np.diag(S)
    var = (1 - lam) ** 2 * (one @ S1) / T_ ** 2 + lam ** 2 * np.diag(S) + 2 * lam * (1 - lam) * S1 / T_
    return cov / np.sqrt(var * np.diag(S))


# ---------------- L1 ----------------
gs = [g[3] for g in groups()]
dev = np.concatenate([g - g.mean(0, keepdims=True) for g in gs])  # within-group deviations, [N*4, 30]
S = dev.T @ dev / (len(dev) - len(gs))
direct = {}
for lam in LAMS:
    cs, rs = [], []
    for g in gs[::3]:
        r = torch.tensor(g, dtype=torch.float64)
        R = r.mean(1); sig = float(R.std(unbiased=False)) + 1e-4
        a = (R - R.mean()) / sig
        D = r - r.mean(0, keepdim=True) - r.mean(1, keepdim=True) + r.mean()
        c = a[:, None] + lam * D / sig            # unclipped credit, as in credit.py before the mapping
        cs.append(c.numpy()); rs.append((r - r.mean(0, keepdim=True)).numpy())
    cs, rs = np.concatenate(cs), np.concatenate(rs)
    direct[lam] = np.array([np.corrcoef(cs[:, t], rs[:, t])[0, 1] for t in range(T)])
L.append("== L1 per-second credit alignment rho(lambda) = corr(c_t, r_t - rbar_t)")
L.append(f"logged groups {len(gs)} (2560 A3/A6/A6_perm, s42-s52); within-group covariance S estimated from them")
ev = np.linalg.eigvalsh(S / np.mean(np.diag(S)))
teff = float(np.trace(S) ** 2 / np.sum(S ** 2))
L.append(f"effective number of independent seconds (tr S)^2/tr(S^2) = {teff:.1f} of 30; top eigenvalue share {ev[-1] / ev.sum():.2f}")
L.append(f"{'lambda':>6} {'iid T=30':>9} {'iid T_eff':>9} {'S body':>7} {'S tail':>7} {'direct body':>11} {'direct tail':>11}")
for lam in LAMS:
    rs_ = rho_sigma(lam, S)
    row = {"iid30": float(rho_iid(lam)), "iid_teff": float(rho_iid(lam, teff)), "S_body": float(rs_[:TB].mean()), "S_tail": float(rs_[TB:].mean()),
           "direct_body": float(direct[lam][:TB].mean()), "direct_tail": float(direct[lam][TB:].mean())}
    out[f"L1|{lam}"] = row
    L.append(f"{lam:6.2f} {row['iid30']:9.3f} {row['iid_teff']:9.3f} {row['S_body']:7.3f} {row['S_tail']:7.3f} {row['direct_body']:11.3f} {row['direct_tail']:11.3f}")

# ---------------- L2 ----------------
def credit_batch(r, lam):
    """r [R,G,T] -> clip-mapped advantage (w - .5) * 2A, identical to credit_ref double_centered/clip."""
    Rm = r.mean(2)
    sig = Rm.std(1) + 1e-4
    a = (Rm - Rm.mean(1, keepdims=True)) / sig[:, None]
    D = r - r.mean(1, keepdims=True) - r.mean(2, keepdims=True) + r.mean((1, 2), keepdims=True)
    tot = a[:, :, None] + lam * D / sig[:, None, None]
    w = np.clip(0.5 + tot / (2 * A), 0, 1)
    return (w - 0.5) * 2 * A


rng0 = np.random.default_rng(1)
chk = rng0.normal(size=(5, 4, T))
for lam in (0.0, 0.5, 1.0):
    for i in range(5):
        w, _ = CR.credit_weights(torch.tensor(chk[i]), method="double_centered" if lam > 0 else "standard", strength=lam if lam > 0 else 1.0)
        assert np.allclose(((w.numpy() - 0.5) * 2 * A), credit_batch(chk[i:i + 1], lam)[0], atol=1e-9), "batch credit != credit_ref"
L.append("\n== L2 Adam equilibrium on an independent per-second quadratic bandit (SYNTHETIC); batch credit == credit_ref checked")


def bandit(lam, opt="adam", Rn=1500, U=3000, lr=0.02, s=0.5, noise=0.5, seed=0):
    rng = np.random.default_rng(seed)
    th = np.zeros((Rn, T)); target = rng.normal(0, 1, (Rn, T))
    m = np.zeros_like(th); v = np.zeros_like(th); errs = []
    for u in range(1, U + 1):
        x = th[:, None, :] + s * rng.standard_normal((Rn, 4, T))
        r = -(x - target[:, None, :]) ** 2 + noise * rng.standard_normal((Rn, 4, T))
        adv = credit_batch(r, lam)
        g = -(adv * (x - th[:, None, :]) / s ** 2).mean(1)  # minimise -E[adv log pi]
        if opt == "adam":
            m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
            th -= lr * (m / (1 - 0.9 ** u)) / (np.sqrt(v / (1 - 0.999 ** u)) + 1e-8)
        else:
            th -= lr * g
        if u > U // 2 and u % 10 == 0:
            errs.append(((th - target) ** 2).mean())
    return float(np.mean(errs))


res = {}
for opt, lr in (("adam", 0.02), ("sgd", 0.004)):
    for lam in (0.0, 0.1, 0.25, 0.5, 1.0):
        res[(opt, lam)] = bandit(lam, opt, lr=lr)
L.append(f"{'lambda':>6} {'rho_iid':>7} {'pred V/V(1)=1/rho':>18} {'Adam V/V(1)':>11} {'SGD V/V(1)':>10}   (V = stationary mean squared error of theta)")
for lam in (0.0, 0.1, 0.25, 0.5, 1.0):
    pa, ps = res[("adam", lam)] / res[("adam", 1.0)], res[("sgd", lam)] / res[("sgd", 1.0)]
    out[f"L2|{lam}"] = {"rho_iid": float(rho_iid(lam)), "pred_ratio": float(1 / rho_iid(lam)), "adam_ratio": pa, "sgd_ratio": ps,
                        "adam_V": res[("adam", lam)], "sgd_V": res[("sgd", lam)]}
    L.append(f"{lam:6.2f} {rho_iid(lam):7.3f} {1 / rho_iid(lam):18.2f} {pa:11.2f} {ps:10.2f}")

# ---------------- W1 ----------------
rows = [json.loads(x) for x in (RES / "r1_rm_transforms.jsonl").read_text(encoding="utf-8").splitlines()]
orig = [d for d in rows if d["cond"] == "orig" and d["fold"] == "calib"]
Rm = np.array([d["r"] for d in orig])
z = np.array([d["tail_db"] - d["body_db"] for d in orig])
tailgap = Rm[:, TB:].mean(1) - Rm[:, :TB].mean(1)
beta = np.polyfit(z, tailgap, 1)
B = float(np.var(np.polyval(beta, z)))                       # variance of the energy-explained per-second tail shift
resid = Rm[:, :TB] - Rm[:, :TB].mean(1, keepdims=True)
s2 = float(resid.var() * TB / (TB - 1))                       # per-second idiosyncratic variance (body)
wstar = s2 / (s2 + 6 * B)
out["W1"] = {"n": len(orig), "B": B, "s2": s2, "w_star": wstar, "slope_reward_per_dB": float(beta[0])}
L.append("\n== W1 optimal tail weight under shared quality + tail energy bias (calib fold, orig clips)")
L.append(f"n={len(orig)}; tail-body reward gap ~ {beta[0]:+.4f} per dB of tail-body level; B={B:.4f}, s2={s2:.4f} -> w* = s2/(s2+6B) = {wstar:.3f}")
L.append("   (independent-noise model; RM per-second noise is autocorrelated, which raises the effective s2 of sums and pushes w* up)")
# autocorrelation-adjusted: replace s2 with the variance of the body-mean residual scaled to per-second units
ac = np.mean([np.corrcoef(resid[:, t], resid[:, t + 1])[0, 1] for t in range(TB - 1)])
out["W1"]["lag1_autocorr_body"] = float(ac)
L.append(f"   lag-1 autocorrelation of body residuals {ac:+.2f}")

# ---------------- T1 ----------------
L.append("\n== T1 relative-to-warm-up rules fire on any power-law growth: dev(u)=c u^p, baseline=mean dev[0,W) -> first u with dev>k*baseline")
for p in (0.5, 1.0, 2.0, 3.0):
    for k in (2, 4):
        W = 40
        base = np.mean(np.arange(W) ** p) if p > 0 else 1.0
        u = int(np.ceil((k * base) ** (1 / p)))
        out[f"T1|p{p}|k{k}"] = u
        L.append(f"p={p:.1f} k={k}: fires at u = {u}  (closed form W*(k/(p+1))^(1/p) = {W * (k / (p + 1)) ** (1 / p):.0f})")
(RES / "math_phase2.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
LOG.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
