"""Within-group covariance of the per-second training reward across seconds (REAL; D1-ext samples at A3@2560).

V = pooled within-prompt-group covariance of r[:, k] (k = second), i.e. the per-sample sampling covariance that enters
the variance term of the bias-aware aggregation (RB3 / RB3-V). This is the TOTAL reward covariance (true quality + RM
error); it is not an estimate of the RM error covariance alone.
Summaries get a delete-one-group jackknife SE.  usage: python reward_cov.py OUT.json d1x_gram.pt [--groups a:b]"""
import json, sys
import numpy as np

TAIL = 6


def pooled(groups):
    T = groups[0]["r"].shape[1]
    S, dof = np.zeros((T, T)), 0
    for g in groups:
        r, m = g["r"], g["mask"]
        assert r.shape[1] == T
        if not m.all():                     # only fully valid samples (every second observed)
            r = r[m.all(1)]
        if len(r) < 2:
            continue
        c = r - r.mean(0, keepdims=True)
        S += c.T @ c
        dof += len(r) - 1
    return S / dof, dof


def summ(V):
    T = len(V)
    sd = np.sqrt(np.diag(V))
    C = V / np.outer(sd, sd)
    b, t = slice(0, T - TAIL), slice(T - TAIL, T)
    off = lambda A: A[~np.eye(len(A), dtype=bool)].mean()
    ev = np.linalg.eigvalsh(C)[::-1]
    return {"sd_body_mean": float(sd[b].mean()), "sd_tail_mean": float(sd[t].mean()),
            "var_ratio_tail_body": float((sd[t] ** 2).mean() / (sd[b] ** 2).mean()),
            "corr_body_body": float(off(C[b, b])), "corr_tail_tail": float(off(C[t, t])),
            "corr_tail_body": float(C[t, b].mean()), "corr_lag1": float(np.mean([C[k, k + 1] for k in range(T - 1)])),
            "corr_lag5": float(np.mean([C[k, k + 5] for k in range(T - 5)])),
            "top_eig_share": float(ev[0] / ev.sum()), "top3_eig_share": float(ev[:3].sum() / ev.sum()),
            **{f"corr_body_tailsec{j}": float(C[T - TAIL + j, b].mean()) for j in range(TAIL)},
            **{f"cov_sum_body_tailsec{j}": float(V[T - TAIL + j, b].sum()) for j in range(TAIL)}}


def main(out, path, keep=None):
    sys.path.insert(0, ".")
    from d1_analysis import load
    d = load(path)
    groups = d["groups"] if keep is None else [d["groups"][g] for g in keep]
    V, dof = pooled(groups)
    s = summ(V)
    jk = [summ(pooled(groups[:i] + groups[i + 1:])[0]) for i in range(len(groups))]
    G = len(groups)
    se = {k: float(np.sqrt((G - 1) / G * np.sum((np.array([j[k] for j in jk]) - np.mean([j[k] for j in jk])) ** 2))) for k in s}
    res = {"label": "REAL: D1-ext training-reward samples at A3@2560 (development prompts); total reward covariance",
           "groups": G, "dof": dof, "T": len(V), "tail_windows": TAIL, "summary": s, "jackknife_se": se,
           "V": V.tolist()}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({"groups": G, "dof": dof, **{k: f"{s[k]:.3f} ± {se[k]:.3f}" for k in s}}, indent=1))


if __name__ == "__main__":
    a, keep = sys.argv[1:], None
    if "--groups" in a:
        i = a.index("--groups"); lo, hi = map(int, a[i + 1].split(":")); keep = range(lo, hi); a = a[:i] + a[i + 2:]
    main(a[0], a[1], keep)
