"""Offline evaluation of a cross-fitted adaptive local multiplier (EXPLORATORY; REAL D1 / D1-ext gradients).

RTC-lambda-hat: for each prompt group g, estimate the scale-free variance-optimal multiplier lambda*(b=0) (RB4',
rm_robustness/RB4_MINIMAX_CONTROL_VARIATE.md section 3) from the OTHER groups only, clip it to [0, 1] (inf, the
local-only limit, and NaN map to 1 and 0 respectively), and form X_g = A3_g + lambda_hat_{-g} L_g.  The cross-fitted
design is compared with fixed lambda in {0, .25, .5, .75, 1} and with the in-sample (optimistic) lambda* on snr,
efficiency against A3 and leave-one-out cosine.  Caveat: lambda_hat_{-g} depends on group h's data, so X_g and X_h
are weakly dependent and the U-statistics are not exactly unbiased; with n = 6 everything is noise, the evaluation is
meant for D1-ext (n up to 48).  Exploratory, not part of the D1-ext pre-registration.
usage: python adaptive_offline.py OUT.json FILE.pt [--groups a:b]
"""
import json, math, sys
import numpy as np
from d1_analysis import Space, block_mean, load, metrics, scale_free_stats, subset


def lam_from(sf):
    lam = sf[5]
    if np.isinf(lam):
        return 1.0
    if not np.isfinite(lam):
        return 0.0
    return float(min(1.0, max(0.0, lam)))


def evaluate(data):
    S = Space(data)
    n = S.n
    A3 = [S.comp(g, "glob") for g in range(n)]
    L = [S.comp(g, "loc:A6") for g in range(n)]
    T = {"A3": A3}
    out = {"groups": n, "fixed": {}, "scope": "REAL gradients; exploratory; cross-fitted lambda"}
    for lam in (0., .25, .5, .75, 1.):
        X = [a + lam * l for a, l in zip(A3, L)]
        out["fixed"][f"{lam:g}"] = {k: v for k, v in metrics(S, X, T).items() if k != "mean_zero_signflip_p"}
    lam_in = lam_from(scale_free_stats(S, A3, L))
    X = [a + lam_in * l for a, l in zip(A3, L)]
    out["in_sample"] = {"lambda": lam_in, **{k: v for k, v in metrics(S, X, T).items() if k != "mean_zero_signflip_p"}}
    lams = []
    for g in range(n):
        others = [h for h in range(n) if h != g]
        lams.append(lam_from(scale_free_stats(S, [A3[h] for h in others], [L[h] for h in others])))
    X = [a + lh * l for a, l, lh in zip(A3, L, lams)]
    out["cross_fitted"] = {"lambda_per_fold": lams, "lambda_mean": float(np.mean(lams)),
                           **{k: v for k, v in metrics(S, X, T).items() if k != "mean_zero_signflip_p"}}
    return out


def lever_weights(r, mask, clip, lam, c_sec):
    """A6 weights with the local term scaled per second by c_sec and re-centred over each row (RB5 section 5, review
    T7): local' = c * local - sum_k q_k c_k local_k.  With equal masks the column sums stay zero."""
    q = mask / mask.sum(-1, keepdims=True)
    rr = np.where(mask, r, 0.)
    R = (q * rr).sum(-1)
    sd = R.std()
    ag = (R - R.mean()) / (sd + 1e-4)
    local = (rr - R[:, None]) / (sd + 1e-4)
    local = local - (local * mask).sum(0, keepdims=True) / np.maximum(mask.sum(0, keepdims=True), 1)
    local = local - (q * local).sum(-1, keepdims=True)
    local = np.where(mask, local, 0.) * c_sec[None, :]
    local = np.where(mask, local - (q * local).sum(-1, keepdims=True), 0.)
    w = np.clip(.5 + (ag[:, None] + lam * local) / (2 * clip), 0, 1)
    return np.where(mask, w, 0.)


def block_energy(S, groups):
    Ks = [S.G[np.ix_(ii, ii)] for g in groups for i in range(S.gs)
          for ii in [[S.idx[(g, i, "unit", b)] for b in range(S.nb)]]]
    return np.diag(np.mean(Ks, 0))


def lever(data):
    """EXPLORATORY: block-energy-normalised local credit vs plain local credit, both through the same 5-s block
    approximation (unit-block vectors), lambda in {0.5, 1}; c_b = sqrt(mean(K_bb) / K_bb) in-sample and cross-fitted."""
    from d1_analysis import sec_weights
    S = Space(data)
    n, edges = S.n, list(data["block_edges"])
    clip = float(data.get("config", {}).get("adv_clip", 5.))
    rs = [(np.asarray(g["r"], float), np.asarray(g["mask"], bool)) for g in data["groups"]]
    Kall = block_energy(S, range(n))
    def c_of(K):
        c = np.sqrt(K.mean() / K)
        sec = np.zeros(edges[-1])
        for b in range(len(edges) - 1):
            sec[edges[b]:edges[b + 1]] = c[b]
        return c, sec
    out = {"c_in_sample": c_of(Kall)[0].tolist(), "designs": {}}
    A3 = [S.units(g, block_mean(sec_weights(*rs[g], clip, 1., "standard")[0], rs[g][1], edges) - .5) for g in range(n)]
    T = {"A3_blk": A3}
    out["designs"]["A3_blk"] = {k: v for k, v in metrics(S, A3, T).items() if k != "mean_zero_signflip_p"}
    for lam in (.5, 1.):
        plain = [S.units(g, block_mean(sec_weights(*rs[g], clip, lam, "double_centered")[0], rs[g][1], edges) - .5)
                 for g in range(n)]
        ins = [S.units(g, block_mean(lever_weights(*rs[g], clip, lam, c_of(Kall)[1][:rs[g][0].shape[-1]]), rs[g][1],
                                     edges) - .5) for g in range(n)]
        cf = []
        for g in range(n):
            sec = c_of(block_energy(S, [h for h in range(n) if h != g]))[1][:rs[g][0].shape[-1]]
            cf.append(S.units(g, block_mean(lever_weights(*rs[g], clip, lam, sec), rs[g][1], edges) - .5))
        guard = []                                    # tail-guarded local credit: c = 0 on the last block
        for g in range(n):
            c = np.ones(rs[g][0].shape[-1]); c[edges[-2]:] = 0.
            guard.append(S.units(g, block_mean(lever_weights(*rs[g], clip, lam, c), rs[g][1], edges) - .5))
        for name, X in ((f"A6_blk_lam{lam:g}", plain), (f"A6_lever_insample_lam{lam:g}", ins),
                        (f"A6_lever_crossfit_lam{lam:g}", cf), (f"A6_tailguard_lam{lam:g}", guard)):
            out["designs"][name] = {k: v for k, v in metrics(S, X, T).items() if k != "mean_zero_signflip_p"}
    return out


if __name__ == "__main__":
    args, keep = sys.argv[2:], None
    if "--groups" in args:
        i = args.index("--groups")
        a, b = map(int, args[i + 1].split(":"))
        keep, args = range(a, b), args[:i] + args[i + 2:]
    res = []
    for p in args:
        d = load(p)
        if keep is not None:
            d = subset(d, [g for g in keep if g < len(d["groups"])])
        r = evaluate(d)
        r["lever_exploratory"] = lever(d)
        r["file"] = p.replace("\\", "/").split("/")[-2]
        res.append(r)
        print(r["file"], "n", r["groups"], "| snr fixed:", {k: round(v["snr"], 3) for k, v in r["fixed"].items()},
              "| in-sample lam %.2f snr %.3f" % (r["in_sample"]["lambda"], r["in_sample"]["snr"]),
              "| cross-fit lam %.2f snr %.3f" % (r["cross_fitted"]["lambda_mean"], r["cross_fitted"]["snr"]))
        print("   lever c", [round(x, 2) for x in r["lever_exploratory"]["c_in_sample"]],
              {k: (round(v["snr"], 3), round(v["loo_cos_vs_A3_blk"], 3)) for k, v in r["lever_exploratory"]["designs"].items()})
    json.dump(res, open(sys.argv[1], "w"), indent=1)
