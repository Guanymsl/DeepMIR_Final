"""Shared helpers for the A12 study (pure Python 3 stdlib; A12 has no NumPy). REAL-data loading, estimators, statistics."""
import json
import math
import random

T, BODY = 30, 24                       # r[0..29] = seconds 1..30; body = 1..24, tail = 25..30
TAIL = range(BODY, T)
B_BOOT, BOOT_SEED = 10000, 20261215
A6_TYPE = {"A6", "PDA6", "DMA6", "A6hi"}  # raw-RM temporal-credit arms
FAMILIES = ("F42", "F43", "F44", "F46")
MULTI = ("F46", "F42")                 # multi-arm families (pooled analyses)


def load(path):
    """-> data[fam][arm][prompt] = clip dict, prompts (sorted), arms[fam] (distinct arms, replicate excluded), reps."""
    doc = json.load(open(path, encoding="utf-8"))
    data, reps = {}, {}
    for c in doc["clips"]:
        tgt = reps if c["replicate"] else data
        tgt.setdefault(c["family"], {}).setdefault(c["arm"], {})[c["prompt"]] = c
    prompts = sorted({c["prompt"] for c in doc["clips"]})
    arms = {f: sorted(data[f]) for f in data}
    for f in data:
        for a in data[f]:
            assert sorted(data[f][a]) == prompts, (f, a)
    return data, prompts, arms, reps


def mean(x):
    return sum(x) / len(x)


def var(x, ddof=1):
    m = mean(x)
    return sum((v - m) ** 2 for v in x) / (len(x) - ddof)


def r0(r):
    """R0-body: tail seconds replaced by the clip's body mean (rm_robustness/code/r0_body.py, body_bins=24)."""
    b = mean(r[:BODY])
    return list(r[:BODY]) + [b] * (T - BODY)


def baselines(data, prompts):
    """Leave-one-prompt-out per-position A0 baseline b_t and SD s_t (ddof 1), per family.
    F42/F46 use their own A0; F43/F44 (no A0) use the pooled F42+F46 A0 (same base model) - preregistered deviation."""
    out = {}
    src = {"F42": ["F42"], "F46": ["F46"], "F43": ["F42", "F46"], "F44": ["F42", "F46"]}
    for fam, fs in src.items():
        out[fam] = {}
        for p in prompts:
            rows = [data[f]["A0"][q]["r"] for f in fs for q in prompts if q != p]
            b = [mean([row[t] for row in rows]) for t in range(T)]
            s = [math.sqrt(var([row[t] for row in rows])) for t in range(T)]
            out[fam][p] = (b, s)
    return out


def est_mean(r, bs=None):
    return mean(r)


def est_body24(r, bs=None):
    return mean(r[:BODY])


def est_posdebias(r, bs):
    b, _ = bs
    return mean([r[t] - b[t] for t in range(T)])


def est_posstd(r, bs):
    b, s = bs
    return mean([(r[t] - b[t]) / s[t] for t in range(T)])


def est_trim10(r, bs=None):
    x = sorted(r)
    return mean(x[3:T - 3])


def est_median(r, bs=None):
    x = sorted(r)
    return (x[14] + x[15]) / 2


def est_cvar20(r, bs=None):
    return mean(sorted(r)[:6])


def est_tailcap(r, bs=None):
    b = mean(r[:BODY])
    return mean(list(r[:BODY]) + [min(r[t], b) for t in TAIL])


ESTIMATORS = {"mean": est_mean, "body24": est_body24, "posdebias": est_posdebias, "posstd": est_posstd,
              "trim10": est_trim10, "median": est_median, "cvar20": est_cvar20, "tailcap": est_tailcap}


def kendall_tau_b(x, y):
    n = len(x)
    c = d = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = x[i] - x[j], y[i] - y[j]
            if a == 0 and b == 0:
                continue
            if a == 0:
                tx += 1
            elif b == 0:
                ty += 1
            elif (a > 0) == (b > 0):
                c += 1
            else:
                d += 1
    den = math.sqrt((c + d + tx) * (c + d + ty))
    return (c - d) / den if den > 0 else float("nan")


def ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(a, b):
    ma, mb = mean(a), mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den > 0 else float("nan")


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def boot_indices(n, B=B_BOOT, seed=BOOT_SEED):
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(B)]


def summarize(point, boots):
    """Point estimate, percentile 95% CI, bootstrap P(>0); NaN replicates dropped (count reported)."""
    v = sorted(x for x in boots if x == x)
    k = len(v)
    if k == 0:
        return {"est": point, "ci95": [None, None], "p_gt0": None, "n_boot": 0}
    lo, hi = v[int(0.025 * k)], v[min(k - 1, int(math.ceil(0.975 * k)) - 1)]
    return {"est": point, "ci95": [lo, hi], "p_gt0": sum(x > 0 for x in v) / k, "n_boot": k}


def chunks(seq, n):
    k = max(1, math.ceil(len(seq) / n))
    return [seq[i:i + k] for i in range(0, len(seq), k)]
