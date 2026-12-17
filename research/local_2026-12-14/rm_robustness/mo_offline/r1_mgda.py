"""R1 (REAL gradients, offline, CPU): multi-objective view of the RM's six 5-s reward blocks on the D1-ext block Gram.
Objective k = E[r_k] (block-k mean reward). Its policy-gradient estimate with group baseline and global credit is
x_{g,k} = (1/G) sum_i (r_{g,i,k} - mean_i r_{g,.,k}) sum_b d_{g,i,b}  (d = per-sample per-block unit gradients in the Gram).
M_kl = U-statistic over prompt groups of <x_{g,k}, x_{h,l}>, g != h (unbiased for <mu_k, mu_l>; no self-noise term).
Reports: MGDA min-norm weights w* on the simplex (PSD-projected M, Frank-Wolfe), w*_tail vs uniform 1/6, the cosine
between the MGDA direction and the uniform (= current mean aggregation) direction, the block correlation matrix, and
the tail-vs-body conflict. Group jackknife SEs.
usage: python r1_mgda.py OUT.json FILE.pt [--groups a:b]   (run next to d1_analysis.py)"""
import json, math, sys
import numpy as np
from d1_analysis import load, Space, cross, ustat, block_mean, jackknife, subset


def objectives(d, S):
    edges = list(d["block_edges"])
    X = [[None] * S.n for _ in range(S.nb)]
    for g in range(S.n):
        r, m = d["groups"][g]["r"], d["groups"][g]["mask"]
        rb = block_mean(r, m, edges)
        for k in range(S.nb):
            dev = rb[:, k] - rb[:, k].mean()
            X[k][g] = S.units(g, np.repeat((dev / S.gs)[:, None], S.nb, axis=1))
    return X


def mgda(M, iters=20000):
    ev, V = np.linalg.eigh((M + M.T) / 2)
    M = V @ np.diag(np.clip(ev, 0, None)) @ V.T
    K = len(M); w = np.ones(K) / K
    for _ in range(iters):
        j = int(np.argmin(M @ w)); dvec = -w.copy(); dvec[j] += 1
        den = float(dvec @ M @ dvec)
        if den <= 1e-300: break
        gam = min(1., max(0., -float(w @ M @ dvec) / den))
        if gam < 1e-13: break
        w = w + gam * dvec
    return w, M


def main():
    out, path = sys.argv[1], sys.argv[2]
    d = load(path)
    if "--groups" in sys.argv:
        a, b = map(int, sys.argv[sys.argv.index("--groups") + 1].split(":"))
        d = subset(d, [g for g in range(a, b) if g < len(d["groups"])])
    S = Space(d); X = objectives(d, S); K = S.nb

    def Mfun(sub):
        M = np.zeros((K, K))
        for k in range(K):
            for l in range(k, K):
                M[k, l] = M[l, k] = ustat(cross(S, [X[k][g] for g in sub], [X[l][g] for g in sub]))
        return M

    def fn(sub):
        Mraw = Mfun(sub); w, M = mgda(Mraw); u = np.ones(K) / K
        nw, nu = math.sqrt(max(w @ M @ w, 1e-300)), math.sqrt(max(u @ M @ u, 1e-300))
        dg = np.sqrt(np.clip(np.diag(M), 1e-300, None)); C = M / np.outer(dg, dg)
        body = [k for k in range(K - 1)]
        off = [C[i, j] for i in body for j in body if i < j]
        return np.concatenate([w, [w[-1] * K, float(w @ M @ u) / (nw * nu), float(np.mean(C[-1, body])), float(np.mean(off)),
                                    float(np.diag(Mraw)[-1] / np.mean(np.diag(Mraw)[body]))]])
    full, se = jackknife(fn, S.n)
    names = [f"w_block{k}" for k in range(K)] + ["w_tail_over_uniform", "cos_mgda_vs_uniform", "corr_tail_vs_body_mean",
                                               "corr_body_pairs_mean", "tail_gradnorm2_over_body_mean"]
    res = {"checkpoint": str(d.get("checkpoint", "")).replace("\\", "/").rstrip("/").split("/")[-1], "groups": S.n,
           "blocks": K, "stats": {n: {"value": float(v), "jackknife_se": float(s)} for n, v, s in zip(names, full, se)},
           "M_full_unbiased": Mfun(list(range(S.n))).tolist(),
           "scope": "REAL ACE-Step gradients (D1-ext block Gram); offline; descriptive with group jackknife"}
    json.dump(res, open(out, "w"), indent=1)
    print(res["checkpoint"], "n", S.n, {n: "%.3f±%.3f" % (res["stats"][n]["value"], res["stats"][n]["jackknife_se"]) for n in names[K:]},
          "w", [round(float(x), 3) for x in full[:K]])


if __name__ == "__main__":
    main()
