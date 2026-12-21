"""Offline statistics of the 30 per-second rewards in formal training logs (no GPU)."""
import glob
import json
import sys

import numpy as np

root = sys.argv[1]
T, W, CLIP = 30, 5, 5.0


def box(x, width=W):
    k = np.ones(width) / width
    out = np.stack([np.convolve(row, k, mode="same") for row in x])
    # edge correction: divide by the number of valid taps
    n = np.convolve(np.ones(x.shape[-1]), np.ones(width), mode="same") / width
    return out / n


def groups(arm):
    out = []
    for path in sorted(glob.glob(f"{root}/formal_{arm}_s4[234]_lane*/train_log.jsonl")):
        for line in open(path):
            d = json.loads(line)
            r = np.asarray(d["r"], dtype=float)
            if r.shape == (4, T) and np.isfinite(r).all():
                out.append((d["update"], r))
    return out


def analyse(arm):
    data = groups(arm)
    early = [r for u, r in data if u <= 40]
    rows = {"arm": arm, "groups": len(data), "early_groups": len(early)}
    s = {"between_sample_clip": [], "within_clip_temporal": [], "position_common": [],
         "a7_local_rms_over_ag": [], "box_clipcentred_local_rms_over_ag": [], "a7_saturation": [],
         "box_clipcentred_saturation": [], "ac": [], "var_ratio_box": []}
    for r in [r for _, r in data]:
        R = r.mean(1)
        denom = R.std() + 1e-4
        dev = r - R[:, None]                      # within-clip temporal deviation
        pos = dev.mean(0, keepdims=True)          # shared temporal profile in the group
        s["between_sample_clip"].append(R.var())
        s["within_clip_temporal"].append(dev.var(1).mean())
        s["position_common"].append(pos.var())
        ag = (R - R.mean()) / denom
        loc = dev / denom
        bl = box(dev) / denom
        bl = bl - bl.mean(1, keepdims=True)
        rms_ag = np.sqrt((ag ** 2).mean()) + 1e-12
        s["a7_local_rms_over_ag"].append(np.sqrt((loc ** 2).mean()) / rms_ag)
        s["box_clipcentred_local_rms_over_ag"].append(np.sqrt((bl ** 2).mean()) / rms_ag)
        for key, local in (("a7_saturation", loc), ("box_clipcentred_saturation", bl)):
            a = ag[:, None] + local
            c = .5 + a / (2 * CLIP)
            s[key].append(((c <= 0) | (c >= 1)).mean())
        d2 = dev - pos                            # sample-specific temporal deviation
        z = d2 / (d2.std() + 1e-12)
        s["ac"].append([np.mean(z[:, :T - L] * z[:, L:]) for L in range(11)])
        # locality-model variance ratio: T*Var(sum_all r) / sum_k Var(sum_{W(k)} r), group-centred
        c_all = r.sum(1) - r.sum(1).mean()
        win = box(r) * W
        win = win - win.mean(0, keepdims=True)
        s["var_ratio_box"].append(T * (c_all ** 2).mean() / max((win ** 2).mean(0).sum(), 1e-12))
    for k, v in s.items():
        v = np.asarray(v)
        rows[k] = np.round(v.mean(0), 4).tolist() if v.ndim > 1 else [round(float(np.median(v)), 4),
                                                                       round(float(np.mean(v)), 4)]
    return rows


for arm in ("A3", "A7"):
    print(json.dumps(analyse(arm)))
