"""P9 of D1X_PREREG.md: is the RM-gradient SNR gain of local credit concentrated in the last 5-s block?

Delta_full  = snr(A6_blk, lambda=1)       - snr(A3_blk)
Delta_guard = snr(A6_tailguard, lambda=1) - snr(A3_blk)
A6_tailguard: local term multiplied by 0 on the last block, then row re-centred (adaptive_offline.lever_weights).
Group jackknife SE of (Delta_full - Delta_guard) and of each Delta over the selected groups.
usage: python d1x_tailguard.py OUT.json GRAM.pt [--groups a:b]
"""
import json, sys
import numpy as np
from adaptive_offline import lever_weights
from d1_analysis import Space, block_mean, cross, load, sec_weights, subset, ustat


def designs(data):
    S = Space(data)
    n, edges = S.n, list(data["block_edges"])
    clip = float(data.get("config", {}).get("adv_clip", 5.))
    rs = [(np.asarray(g["r"], float), np.asarray(g["mask"], bool)) for g in data["groups"]]
    A3, A6, TG = [], [], []
    for g in range(n):
        r, m = rs[g]
        A3.append(S.units(g, block_mean(sec_weights(r, m, clip, 1., "standard")[0], m, edges) - .5))
        A6.append(S.units(g, block_mean(sec_weights(r, m, clip, 1., "double_centered")[0], m, edges) - .5))
        c = np.ones(r.shape[-1]); c[edges[-2]:] = 0.
        TG.append(S.units(g, block_mean(lever_weights(r, m, clip, 1., c), m, edges) - .5))
    return S, A3, A6, TG


def stats(S, A3, A6, TG, idx):
    def sn(X):                     # same snr definition as d1_analysis.metrics, without the sign-flip test
        C = cross(S, [X[i] for i in idx], [X[i] for i in idx])
        e2, u = float(np.mean(np.diag(C))), ustat(C)
        return u / (e2 - u)
    a3, a6, tg = sn(A3), sn(A6), sn(TG)
    return np.array([a6 - a3, tg - a3, (a6 - a3) - (tg - a3), a3, a6, tg])


def main(out, path, groups=None):
    data = load(path)
    if groups:
        a, b = map(int, groups.split(":"))
        data = subset(data, list(range(a, min(b, len(data["groups"])))))
    S, A3, A6, TG = designs(data)
    n = S.n
    full = stats(S, A3, A6, TG, list(range(n)))
    jk = np.array([stats(S, A3, A6, TG, [i for i in range(n) if i != g]) for g in range(n)])
    se = np.sqrt((n - 1) / n * ((jk - jk.mean(0)) ** 2).sum(0))
    names = ["Delta_full", "Delta_guard", "Delta_full_minus_guard", "snr_A3_blk", "snr_A6_blk", "snr_tailguard"]
    res = {k: {"value": float(v), "jackknife_se": float(s)} for k, v, s in zip(names, full, se)}
    res["groups"] = n
    res["P9_holds"] = bool(full[2] - 2 * se[2] > 0 and full[1] < full[0] / 2)
    open(out, "w").write(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    g = sys.argv[sys.argv.index("--groups") + 1] if "--groups" in sys.argv else None
    main(sys.argv[1], sys.argv[2], g)
