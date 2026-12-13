"""K0 identity + numpy-port verification against the pinned vendored torch credit (CPU, fp64).

Checks
 1. numpy port (credit_np) == vendored credit_weights(double_centered): global adv, local adv,
    clipped weights w (adv_clip=5), elementwise max abs diff, over random inputs.
 2. K0: vendored pre-clip credit a = ag + lam*local equals
        (1-lam)(R_i - Rbar)/(s+eps) + lam (r_it - rbar_t)/(s+eps)      (exact form, eps kept)
    and the claim's eps-ignored form with s; the latter differs by O(eps/s) only.
 3. Same identity for non-uniform but row-independent mass q (extension), and its failure
    with ragged masks (rows of different length) -- documents the scope of K0.
 4. batch_credit_weights(std="group") == credit_weights per prompt; std="batch_centered"
    == credit_np(scale=pooled std).
"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "vendor"))
import credit_codex_worktree as cr  # noqa: E402
from common import credit_np, save_json, EPS  # noqa: E402

torch.set_default_dtype(torch.float64)
rng = np.random.default_rng(20261213)
out = {"port": [], "k0": [], "mass": [], "ragged": [], "batch": []}
T = 30
for trial in range(400):
    G = int(rng.choice([2, 3, 4, 8, 16, 32]))
    lam = float(rng.choice([0.0, 0.25, 0.5, 1.0, 1.5, rng.uniform(-1, 3)]))
    scale = 10 ** rng.uniform(-3, 1)
    kind = trial % 3
    if kind == 0:
        r = rng.normal(size=(G, T)) * scale + rng.normal() * 5
    elif kind == 1:   # heavy tails
        r = rng.standard_t(3, size=(G, T)) * scale
    else:             # strong shared temporal profile + small sample differences
        r = np.sin(np.arange(T) / 3)[None] + scale * rng.normal(size=(G, T))
    rt = torch.tensor(r)
    w_t, info = cr.credit_weights(rt, method="double_centered", strength=lam, adv_clip=5.0)
    c_np, ag_np, loc_np, den_np, w_np = credit_np(r, lam)
    d_port = max(np.abs(w_t.numpy() - w_np).max(),
                 np.abs(info["global_advantage"].numpy() - ag_np).max(),
                 np.abs(info["local_advantage"].numpy() - loc_np).max())
    a_vendor = info["global_advantage"].numpy()[:, None] + lam * info["local_advantage"].numpy()
    R = r.mean(-1)
    s = R.std()
    rbar = r.mean(0, keepdims=True)
    k0_exact = (1 - lam) * (R - R.mean())[:, None] / (s + EPS) + lam * (r - rbar) / (s + EPS)
    k0_noeps = (1 - lam) * (R - R.mean())[:, None] / s + lam * (r - rbar) / s
    rel = np.abs(a_vendor - k0_noeps).max() / max(np.abs(k0_noeps).max(), 1e-300)
    out["port"].append(float(d_port))
    out["k0"].append({"G": G, "lam": lam, "scale": scale, "s": float(s),
                      "maxabs_exact": float(np.abs(a_vendor - k0_exact).max()),
                      "maxrel_noeps": float(rel), "eps_over_s": float(EPS / s)})

# 3. non-uniform row-independent mass (identity still exact) and ragged masks (identity fails)
for trial in range(100):
    G = int(rng.choice([4, 8, 16]))
    lam = float(rng.uniform(0, 2))
    r = rng.normal(size=(G, T))
    m = rng.uniform(0.2, 2.0, size=T)
    q = m / m.sum()
    rt = torch.tensor(r)
    w_t, info = cr.credit_weights(rt, mass=torch.tensor(m).expand(G, T), method="double_centered",
                                  strength=lam, adv_clip=5.0)
    a_vendor = info["global_advantage"].numpy()[:, None] + lam * info["local_advantage"].numpy()
    R = (q * r).sum(-1)
    s = R.std()
    k0 = (1 - lam) * (R - R.mean())[:, None] / (s + EPS) + lam * (r - r.mean(0, keepdims=True)) / (s + EPS)
    out["mass"].append(float(np.abs(a_vendor - k0).max()))
    # ragged: random valid lengths per row
    lens = rng.integers(15, T + 1, size=G)
    mask = np.arange(T)[None] < lens[:, None]
    w_t, info = cr.credit_weights(rt, mask=torch.tensor(mask), method="double_centered",
                                  strength=lam, adv_clip=5.0)
    a_vendor = info["global_advantage"].numpy()[:, None] + lam * info["local_advantage"].numpy()
    qm = mask / mask.sum(-1, keepdims=True)
    rr = np.where(mask, r, 0)
    R = (qm * rr).sum(-1)
    s = R.std()
    rbar = rr.sum(0) / np.maximum(mask.sum(0), 1)
    k0 = (1 - lam) * (R - R.mean())[:, None] / (s + EPS) + lam * (rr - rbar[None]) / (s + EPS)
    out["ragged"].append(float(np.abs(np.where(mask, a_vendor - k0, 0)).max()))

# 4. batch path
for trial in range(60):
    B, G = int(rng.choice([2, 4, 8])), int(rng.choice([4, 8]))
    lam = float(rng.uniform(0, 1.5))
    r = rng.normal(size=(B, G, T)) * rng.uniform(0.1, 3, size=(B, 1, 1))
    rt = torch.tensor(r)
    wb, st = cr.batch_credit_weights(rt, method="double_centered", strength=lam, std="group")
    d1 = max(float(np.abs(wb[b].numpy() - cr.credit_weights(rt[b], method="double_centered",
                                                            strength=lam)[0].numpy()).max()) for b in range(B))
    wb2, st2 = cr.batch_credit_weights(rt, method="double_centered", strength=lam, std="batch_centered")
    R = r.mean(-1)
    pooled = np.sqrt(((R - R.mean(-1, keepdims=True)) ** 2).mean())
    _, _, _, _, w_np = credit_np(r, lam, scale=pooled)
    d2 = float(np.abs(wb2.numpy() - w_np).max())
    out["batch"].append({"group_vs_single": d1, "batch_centered_vs_port": d2})

summary = {
    "n_port_trials": len(out["port"]), "port_max_abs_diff": max(out["port"]),
    "k0_max_abs_exact_form": max(d["maxabs_exact"] for d in out["k0"]),
    "k0_noeps_max_rel": max(d["maxrel_noeps"] for d in out["k0"]),
    "k0_noeps_max_rel_over_eps_over_s": max(d["maxrel_noeps"] / d["eps_over_s"] for d in out["k0"]),
    "nonuniform_mass_max_abs": max(out["mass"]),
    "ragged_mask_max_abs": max(out["ragged"]), "ragged_mask_median_abs": float(np.median(out["ragged"])),
    "batch_group_vs_single_max": max(d["group_vs_single"] for d in out["batch"]),
    "batch_centered_vs_port_max": max(d["batch_centered_vs_port"] for d in out["batch"]),
}
out["summary"] = summary
save_json("k0_port.json", out)
for k, v in summary.items():
    print(f"{k}: {v:.3e}" if isinstance(v, float) else f"{k}: {v}")
