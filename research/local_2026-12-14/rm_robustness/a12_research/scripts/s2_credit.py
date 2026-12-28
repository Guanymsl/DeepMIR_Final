"""S2 (REAL, stand-in groups): temporal credit signals. PREREG.md section 3.
A6 credit = tnft/credit.py credit_weights(method="double_centered") local advantage, equal bin mass, all bins valid,
normalization "global" (lines 55-77): R_i = mean_t r_it, d = std_pop(R) + 1e-4, L = (r - R_i)/d, minus the per-second
mean over the group, minus the per-clip mean over time. Group = the distinct arms of one family for one prompt
(stand-in: real training groups are 4 samples of ONE policy). Pure stdlib + multiprocessing.
usage: python3 s2_credit.py DATA_JSON OUT_JSON [NPROC]"""
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time

from common import (B_BOOT, BODY, FAMILIES, MULTI, T, TAIL, baselines, boot_indices, load, mean, pearson, r0,
                    spearman, summarize)

VARIANTS = ("A6", "A6R0", "PB", "CC")
G = {}


def pstd(x):
    m = mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / len(x))


def double_centre(rows, d):
    R = [mean(r) for r in rows]
    L = [[(r[t] - R[i]) / d for t in range(T)] for i, r in enumerate(rows)]
    col = [mean([L[i][t] for i in range(len(L))]) for t in range(T)]
    L = [[L[i][t] - col[t] for t in range(T)] for i in range(len(L))]
    return [[v - mean(row) for v in row] for row in L]


def time_centre(rows, d):
    return [[(v - mean(r)) / d for v in r] for r in rows]


def credits(rows, b):
    """All variants for one group. d is credit.py's per-group denominator from the raw clip means."""
    d = pstd([mean(r) for r in rows]) + 1e-4
    rows0 = [r0(r) for r in rows]
    d0 = pstd([mean(r) for r in rows0]) + 1e-4
    x = [[r[t] - b[t] for t in range(T)] for r in rows]
    return {"A6": double_centre(rows, d), "A6R0": double_centre(rows0, d0), "PB": time_centre(x, d),
            "CC": time_centre(rows, d), "PBdc": double_centre(x, d)}


def precompute(path):
    data, prompts, arms, _ = load(path)
    bs = baselines(data, prompts)
    P = len(prompts)
    C = {}            # C[(fam, variant)][i] = list over arms of credit rows
    fade = {}         # fade[fam][i] = list over arms of last1_rel_db
    maxdiff = 0.0
    for f in FAMILIES:
        fade[f] = []
        for i, p in enumerate(prompts):
            rows = [data[f][a][p]["r"] for a in arms[f]]
            cr = credits(rows, bs[f][p][0])
            maxdiff = max(maxdiff, max(abs(u - v) for ra, rb in zip(cr["A6"], cr["PBdc"]) for u, v in zip(ra, rb)))
            for v in VARIANTS:
                C.setdefault((f, v), []).append(cr[v])
            fade[f].append([data[f][a][p]["last1_rel_db"] for a in arms[f]])
    r0tail = max(abs(C[(f, "A6R0")][i][k][t]) for f in FAMILIES for i in range(P)
                 for k in range(len(arms[f])) for t in TAIL)
    G.update(data=data, prompts=prompts, arms=arms, bs=bs, P=P, C=C, fade=fade,
             checks={"M2_max_abs_diff_PBdc_vs_A6": maxdiff, "M3_max_abs_tail_credit_A6R0": r0tail})
    # per-prompt pieces
    pc = {}
    for f in FAMILIES:
        for v in VARIANTS:
            t2, a2, mt, bodyst = [], [], [], []
            for i in range(P):
                L = C[(f, v)][i]
                t2.append(sum(L[k][t] ** 2 for k in range(len(L)) for t in TAIL))
                a2.append(sum(x ** 2 for row in L for x in row))
                mt.append([mean(row[BODY:]) for row in L])
                A = C[(f, "A6")][i]
                xs = [L[k][t] for k in range(len(L)) for t in range(BODY)]
                ys = [A[k][t] for k in range(len(L)) for t in range(BODY)]
                bodyst.append((len(xs), sum(xs), sum(ys), sum(a * b for a, b in zip(xs, ys)),
                               sum(a * a for a in xs), sum(b * b for b in ys)))
            pc[(f, v)] = {"tail2": t2, "all2": a2, "mtail": mt, "body": bodyst}
    G["pc"] = pc


def pearson_suff(st):
    n, sx, sy, sxy, sxx, syy = (sum(s[j] for s in st) for j in range(6))
    cov, vx, vy = sxy - sx * sy / n, sxx - sx * sx / n, syy - sy * sy / n
    return cov / math.sqrt(vx * vy) if vx > 1e-300 and vy > 1e-300 else float("nan")


def stats_for(idx):
    pc, fade, arms = G["pc"], G["fade"], G["arms"]
    s = {}
    groups = [((f,), f) for f in FAMILIES] + [(MULTI, "pool")]
    for fams, name in groups:
        for v in VARIANTS:
            t2 = sum(pc[(f, v)]["tail2"][i] for f in fams for i in idx)
            a2 = sum(pc[(f, v)]["all2"][i] for f in fams for i in idx)
            s[f"tailmass|{name}|{v}"] = t2 / a2 if a2 > 0 else float("nan")
            if v != "A6R0":   # A6R0 tail credit is 0 by construction (M3): no correlation
                m = [x for f in fams for i in idx for x in pc[(f, v)]["mtail"][i]]
                y = [x for f in fams for i in idx for x in fade[f][i]]
                s[f"rho|{name}|{v}"] = spearman(m, y)
                s[f"r|{name}|{v}"] = pearson(m, y)
            s[f"bodyret|{name}|{v}"] = pearson_suff([pc[(f, v)]["body"][i] for f in fams for i in idx])
        for v in ("PB", "CC", "A6R0"):
            s[f"dtailmass|{name}|{v}-A6"] = s[f"tailmass|{name}|{v}"] - s[f"tailmass|{name}|A6"]
            if v != "A6R0":
                s[f"dabsrho|{name}|{v}-A6"] = abs(s[f"rho|{name}|{v}"]) - abs(s[f"rho|{name}|A6"])
    for f in FAMILIES:
        for v in VARIANTS:
            for k, a in enumerate(arms[f]):
                s[f"armtail|{f}|{v}|{a}"] = mean([pc[(f, v)]["mtail"][i][k] for i in idx])
    return s


def cell_means(idx):
    """Mean credit over prompts per (fam, variant, arm, second)."""
    C, arms = G["C"], G["arms"]
    out = {}
    n = len(idx)
    for f in FAMILIES:
        for v in VARIANTS:
            for k in range(len(arms[f])):
                out[(f, v, k)] = [sum(C[(f, v)][i][k][t] for i in idx) / n for t in range(T)]
    return out


def work(chunk):
    ref = G["cells"]
    match = {key: [0] * T for key in ref}
    res = []
    for idx in chunk:
        res.append(stats_for(idx))
        cm = cell_means(idx)
        for key, vals in cm.items():
            r, m = ref[key], match[key]
            for t in range(T):
                if (vals[t] > 0) == (r[t] > 0):
                    m[t] += 1
    return res, match


def sensitivity(seed=20261216, draws=200):
    """Random 4-arm stand-in groups (point estimates only)."""
    data, prompts, arms, bs = G["data"], G["prompts"], G["arms"], G["bs"]
    rng = random.Random(seed)
    out = {}
    for f in MULTI:
        acc = {v: [0.0, 0.0, [], []] for v in ("A6", "PB")}
        for p in prompts:
            for _ in range(draws):
                sub = rng.sample(arms[f], 4)
                cr = credits([data[f][a][p]["r"] for a in sub], bs[f][p][0])
                for v in ("A6", "PB"):
                    L = cr[v]
                    acc[v][0] += sum(L[k][t] ** 2 for k in range(4) for t in TAIL)
                    acc[v][1] += sum(x ** 2 for row in L for x in row)
                    acc[v][2] += [mean(row[BODY:]) for row in L]
                    acc[v][3] += [data[f][a][p]["last1_rel_db"] for a in sub]
        out[f] = {v: {"tailmass": acc[v][0] / acc[v][1], "rho": spearman(acc[v][2], acc[v][3])} for v in acc}
    return out


def main(path, out, nproc):
    t0 = time.time()
    precompute(path)
    P = G["P"]
    full = list(range(P))
    point = stats_for(full)
    G["cells"] = cell_means(full)
    idxs = boot_indices(P, B=int(os.environ.get("A12_TEST_B", B_BOOT)))
    if nproc <= 1:
        parts = [work(idxs)]
    else:
        with mp.get_context("fork").Pool(nproc) as pool:
            parts = pool.map(work, [idxs[i::nproc] for i in range(nproc)])
    boots = [b for part in parts for b in part[0]]
    assert len(boots) == len(idxs)
    res = {k: summarize(point[k], [b[k] for b in boots]) for k in point}
    # sign stability
    stab = {}
    for (f, v, k), ref in G["cells"].items():
        cnt = [sum(part[1][(f, v, k)][t] for part in parts) / len(idxs) for t in range(T)]
        stab.setdefault((f, v), []).append(cnt)
    sign = {}
    for (f, v), rows in stab.items():
        for nm, ts in (("body", range(BODY)), ("tail", TAIL)):
            cells = [row[t] for row in rows for t in ts]
            sign[f"{f}|{v}|{nm}"] = {"mean_stability": mean(cells),
                                     "frac_cells_ge_0.95": sum(c >= 0.95 for c in cells) / len(cells)}
    for v in VARIANTS:
        for nm, ts in (("body", range(BODY)), ("tail", TAIL)):
            cells = [row[t] for f in MULTI for row in stab[(f, v)] for t in ts]
            sign[f"pool|{v}|{nm}"] = {"mean_stability": mean(cells),
                                      "frac_cells_ge_0.95": sum(c >= 0.95 for c in cells) / len(cells)}
    pr = lambda k: res[k]
    h1 = pr("dtailmass|pool|PB-A6")["ci95"][1] < 0
    h2 = pr("dabsrho|pool|PB-A6")["ci95"][1] < 0
    h3 = point["bodyret|pool|PB"] >= 0.8
    doc = {"label": "REAL (stand-in groups = arms of a family)", "prereg": "PREREG.md section 3", "B": len(idxs),
           "arms": G["arms"], "checks": G["checks"],
           "hypothesis_S2H": {"tailmass_lower_CI_excludes_0": h1, "absrho_lower_CI_excludes_0": h2,
                              "bodyret_ge_0.8": h3, "supported": h1 and h2 and h3},
           "sign_stability": sign, "sensitivity_random4": sensitivity(), "stats": res,
           "seconds": round(time.time() - t0, 1)}
    json.dump(doc, open(out, "w"), indent=1)
    print("S2 done", round(time.time() - t0, 1), "s; stats", len(res))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
