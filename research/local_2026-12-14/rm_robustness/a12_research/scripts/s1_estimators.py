"""S1 (REAL): robust clip-level reward estimators vs independent quality. PREREG.md section 2.
Cluster bootstrap over the 24 prompts (B = 10000, shared indices across families). Pure stdlib + multiprocessing.
usage: python3 s1_estimators.py DATA_JSON OUT_JSON [NPROC]"""
import json
import math
import multiprocessing as mp
import os
import sys
import time

from common import (A6_TYPE, B_BOOT, BODY, ESTIMATORS, FAMILIES, MULTI, T, TAIL, baselines, boot_indices,
                    kendall_tau_b, load, mean, pearson, r0, summarize, var)

QM = ("PQ", "CU")
PRIMARY = [(f, "A6", "A3") for f in FAMILIES]
EXTRA = [("F42", "A6hi", "A3hi"), ("F46", "PDA6", "A3"), ("F46", "DMA6", "A3"), ("F46", "R0A6", "A3"),
         ("F46", "R0A6", "A6"), ("F46", "R0A3", "A3"), ("F42", "DDPO_lr3e4_2560", "A3"),
         ("F42", "DDPO_lr1e4_1280", "A3u320"), ("F42", "DDPO_lr6e4_1280", "A3u320")]
G = {}  # precomputed tables, inherited by forked workers


def armset(fam, which):
    a = G["arms"][fam]
    return a if which == "all" else [x for x in a if x not in A6_TYPE]


def precompute(path):
    data, prompts, arms, reps = load(path)
    bs = baselines(data, prompts)
    P = len(prompts)
    V, Tind, Q = {}, {}, {}
    for e, fn in ESTIMATORS.items():
        V[e], Tind[e] = {}, {}
        for f in data:
            V[e][f], Tind[e][f] = {}, {}
            for a in arms[f]:
                v, ti = [], []
                for p in prompts:
                    r = data[f][a][p]["r"]
                    x = fn(r, bs[f][p])
                    v.append(x)
                    ti.append(x - fn(r0(r), bs[f][p]))
                V[e][f][a], Tind[e][f][a] = v, ti
    for q in QM:
        Q[q] = {f: {a: [data[f][a][p][q] for p in prompts] for a in arms[f]} for f in data}
    G.update(data=data, prompts=prompts, arms=arms, reps=reps, V=V, Tind=Tind, Q=Q, P=P, bs=bs)
    # (i) per-prompt Kendall tau-b
    tau = {}
    for f in FAMILIES:
        for w in ("all", "nonA6"):
            A = armset(f, w)
            if len(A) < 2:
                continue
            for q in QM:
                for e in ESTIMATORS:
                    tau[(f, w, q, e)] = [kendall_tau_b([V[e][f][a][i] for a in A], [Q[q][f][a][i] for a in A])
                                         for i in range(P)]
    G["tau"] = tau
    # (iii) per-prompt covariance pieces for the tail share, and per-second between-arm variance
    sh = {}
    for f in FAMILIES:
        A = arms[f]
        for e in ESTIMATORS:
            num, den = [], []
            for i in range(P):
                ev = [V[e][f][a][i] for a in A]
                tv = [Tind[e][f][a][i] for a in A]
                me, mt = mean(ev), mean(tv)
                num.append(sum((t - mt) * (x - me) for t, x in zip(tv, ev)))
                den.append(sum((x - me) ** 2 for x in ev))
            sh[(f, e)] = (num, den)
        vt = []
        for p in prompts:
            vt.append([var([data[f][a][p]["r"][t] for a in A], ddof=0) for t in range(T)])
        sh[(f, "Vt")] = vt
    G["sh"] = sh


def nanmean(x):
    v = [a for a in x if a == a]
    return sum(v) / len(v) if v else float("nan")


def stats_for(idx):
    V, Q, tau, sh = G["V"], G["Q"], G["tau"], G["sh"]
    s = {}
    # (i)
    for (f, w, q, e), tv in tau.items():
        s[f"tau|{f}|{w}|{q}|{e}"] = nanmean([tv[i] for i in idx])
    for w in ("all", "nonA6"):
        for q in QM:
            for e in ESTIMATORS:
                s[f"tau|pool|{w}|{q}|{e}"] = nanmean(
                    [nanmean([tau[(f, w, q, e)][i] for f in MULTI]) for i in idx])
                if w == "all":
                    s[f"tau|pool4|all|{q}|{e}"] = nanmean(
                        [nanmean([tau[(f, w, q, e)][i] for f in FAMILIES]) for i in idx])
    for k in list(s):
        p = k.split("|")
        if p[0] == "tau" and p[4] != "mean":
            s["dtau|" + "|".join(p[1:])] = s[k] - s["|".join(p[:4] + ["mean"])]
    # (ii)
    def std_delta(x, y):
        d = mean([x[i] - y[i] for i in idx])
        sd = math.sqrt((var([x[i] for i in idx]) + var([y[i] for i in idx])) / 2)
        return d, (d / sd if sd > 0 else float("nan"))
    for f, xa, ya in PRIMARY + EXTRA:
        c = f"{f}:{xa}-{ya}"
        rawq, dq = {}, {}
        for q in QM:
            rawq[q], dq[q] = std_delta(Q[q][f][xa], Q[q][f][ya])
            s[f"raw|{c}|{q}"], s[f"delta|{c}|{q}"] = rawq[q], dq[q]
        for e in ESTIMATORS:
            raw, de = std_delta(V[e][f][xa], V[e][f][ya])
            s[f"raw|{c}|{e}"], s[f"delta|{c}|{e}"] = raw, de
            s[f"H|{c}|{e}"] = de - dq["PQ"]
            s[f"HCU|{c}|{e}"] = de - dq["CU"]
        for e in ESTIMATORS:
            if e != "mean":
                s[f"dH|{c}|{e}"] = s[f"H|{c}|{e}"] - s[f"H|{c}|mean"]
    for key in ("H", "HCU", "dH", "delta", "raw"):
        for e in list(ESTIMATORS) + list(QM):
            vals = [s.get(f"{key}|{f}:A6-A3|{e}") for f in FAMILIES]
            if all(v is not None for v in vals):
                s[f"{key}|seedmean|{e}"] = mean(vals)
    # (iii)
    for fams, name in [((f,), f) for f in FAMILIES] + [(MULTI, "pool")]:
        for e in ESTIMATORS:
            num = sum(sh[(f, e)][0][i] for f in fams for i in idx)
            den = sum(sh[(f, e)][1][i] for f in fams for i in idx)
            s[f"share|{name}|{e}"] = num / den if den > 0 else float("nan")
        tail = sum(sh[(f, "Vt")][i][t] for f in fams for i in idx for t in TAIL)
        tot = sum(sh[(f, "Vt")][i][t] for f in fams for i in idx for t in range(T))
        s[f"tailV|{name}"] = tail / tot
    for e in ESTIMATORS:
        if e != "mean":
            s[f"dshare|pool|{e}"] = s[f"share|pool|{e}"] - s["share|pool|mean"]
    # reliability (EXPLORATORY add-on): F42 A3 vs its regenerated replicate A3rep
    rep = G["rep"]
    for e in list(ESTIMATORS) + list(QM):
        x, y = rep[e]
        s[f"rel|{e}"] = pearson([x[i] for i in idx], [y[i] for i in idx])
    return s


def work(chunk):
    return [stats_for(idx) for idx in chunk]


def main(path, out, nproc):
    t0 = time.time()
    precompute(path)
    data, prompts, P = G["data"], G["prompts"], G["P"]
    # replicate table
    rep = {}
    reps = G["reps"]["F42"]["A3rep"]
    for e, fn in ESTIMATORS.items():
        rep[e] = (G["V"][e]["F42"]["A3"], [fn(reps[p]["r"], G["bs"]["F42"][p]) for p in prompts])
    for q in QM:
        rep[q] = (G["Q"][q]["F42"]["A3"], [reps[p][q] for p in prompts])
    G["rep"] = rep
    point = stats_for(list(range(P)))
    idxs = boot_indices(P, B=int(os.environ.get("A12_TEST_B", B_BOOT)))
    if nproc <= 1:
        boots = work(idxs)
    else:
        with mp.get_context("fork").Pool(nproc) as pool:
            parts = pool.map(work, [idxs[i::nproc] for i in range(nproc)])
        boots = [b for part in parts for b in part]
    assert len(boots) == len(idxs)
    res = {k: summarize(point[k], [b[k] for b in boots]) for k in point}
    # point-only descriptive tables and checks
    arm_means = {f: {a: {**{e: mean(G["V"][e][f][a]) for e in ESTIMATORS},
                         **{q: mean(G["Q"][q][f][a]) for q in QM},
                         "tail_mean_r": mean([mean(data[f][a][p]["r"][BODY:]) for p in prompts]),
                         "body_mean_r": mean([mean(data[f][a][p]["r"][:BODY]) for p in prompts]),
                         "last1_rel_db": mean([data[f][a][p]["last1_rel_db"] for p in prompts])}
                     for a in G["arms"][f]} for f in data}
    a0 = [data[f]["A0"][p]["r"] for f in MULTI for p in prompts]
    sign_agree = {f"{f}:A6-A3|{e}": (point[f"delta|{f}:A6-A3|{e}"] > 0) == (point[f"delta|{f}:A6-A3|PQ"] > 0)
                  for f in FAMILIES for e in ESTIMATORS}
    m1 = max(abs(a - b) for k, v in G["tau"].items() if k[3] == "posdebias"
             for a, b in zip(v, G["tau"][(k[0], k[1], k[2], "mean")]) if a == a and b == b)
    doc = {"label": "REAL", "prereg": "PREREG.md section 2", "B": len(idxs), "n_prompts": P,
           "arms": G["arms"], "checks": {
               "M1_max_abs_tau_diff_posdebias_vs_mean": m1,
               "sanity_PQ_A6_minus_A3_seedmean": point["raw|seedmean|PQ"],
               "sanity_PQ_A6_minus_A3_per_seed": {f: point[f"raw|{f}:A6-A3|PQ"] for f in FAMILIES},
               "sanity_A0_tail_mean": mean([mean(r[BODY:]) for r in a0]),
               "sanity_A0_body_mean": mean([mean(r[:BODY]) for r in a0])},
           "sign_agreement_A6_minus_A3": sign_agree, "arm_means": arm_means, "stats": res,
           "seconds": round(time.time() - t0, 1)}
    json.dump(doc, open(out, "w"), indent=1)
    print("S1 done", round(time.time() - t0, 1), "s; stats", len(res))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
