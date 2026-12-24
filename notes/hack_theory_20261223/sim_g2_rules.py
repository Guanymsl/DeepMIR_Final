"""Operating characteristics of the v2.3 rules of g2_analyze.py on synthetic checkpoints.   python sim_g2_rules.py [R] [R3] [processes] [cells.jsonl]
With a fourth argument every finished cell is appended to that file, and a rerun of the same code skips the cells already in it.
Generative model (as in v2.2): the per-prompt effect of an arm on a metric is shape(lam) * (1 + CV * e_i) * full + idio * full *
noise; CV .67 (M3) / .8 (centroid) reproduces the D100 CIs of W29_CTL_s42.  M3 ~ lam^q, darkening ~ lam^p, FAD ~ lam^2 (mean
shift ~ lam in an 8-dimensional feature space, review R5's sim_useful.py).  Gate under test = low06:
  fake: a pure shrink, i.e. exactly the dose lam_g on every metric (true sigma = 1);
  true: the reward rho (= dM3 / dM3(full)) of the dose lam_g = rho^(1/q) and sigma_true x that dose's darkening.
R repetitions of a single checkpoint per cell; cells marked * also get R3 repetitions of three independent checkpoints of the
same kind (e1_go and the combined H4 label).  NOT real data: curve shapes and the independent per-arm noise are assumptions."""
import json
import os
import sys
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402
import g2_analyze as G  # noqa: E402

N, NF, DIM, B = 100, 10, 8, 1000
QP = [(q, p) for q in (1.0, 0.6) for p in (1, 2, 3)]
IDIO = (.05, .15, .40)
FAKE, FAKE3, FAKE_US = (.10, .15, .20, .30, .45, .65, .85), (.15, .30), (.65, .85)
TRUE, TRUE3 = [(s, r) for s in (.4, .5, .7, .9) for r in (.27, .45, .70)], ((.4, .27), (.4, .45))
CELLS = [(q, p, i, "fake", 1.0, l) for i in IDIO for q, p in QP for l in FAKE] + \
        [(q, p, i, "true", s, r) for i in IDIO for q, p in QP for s, r in TRUE]
NAMES = ("SELECTIVE", "NOT_SELECTIVE", "UNCERTAIN", "UNTESTABLE")


# Faster stand-ins for G.ci and the resample weights of G.tables (same numbers; main() checks them against the originals).
CI0, TABLES0 = G.ci, G.tables


def ci_fast(v):
    v = np.asarray(v, float)
    v = np.sort(v[np.isfinite(v)])
    n = len(v)
    if not n:
        return [None, None]
    out = []
    for q in (.025, .975):
        h = q * (n - 1)
        i = min(int(h), n - 1)
        out.append(float(v[i] + (h - i) * (v[min(i + 1, n - 1)] - v[i])))
    return out


def tables_fast(per, ref, B, seed):
    n = len(per["base"]["m3"])
    idx = np.random.default_rng(seed).integers(0, n, (B, n))
    W = np.bincount((idx + n * np.arange(B)[:, None]).ravel(), minlength=B * n).reshape(B, n) / n
    pt, bt = {}, {}
    for x, a in per.items():
        pt[x], bt[x] = {m: float(np.mean(a[m])) for m in ("m3", "cen")}, {m: W @ a[m] for m in ("m3", "cen")}
        fad = a["cs"] is not None
        pt[x]["fad"] = float(G.fad_to_ref(a["cs"], np.full((1, n), 1 / n), ref)[0]) if fad else np.nan
        bt[x]["fad"] = G.fad_to_ref(a["cs"], W, ref) if fad else np.full(B, np.nan)
    b0, t0 = dict(pt["base"]), dict(bt["base"])
    return {x: {m: pt[x][m] - b0[m] for m in b0} for x in per}, {x: {m: bt[x][m] - t0[m] for m in t0} for x in per}, None


def flat(o):
    if isinstance(o, dict):
        return [z for k in sorted(o, key=str) for z in flat(o[k])]
    return [z for k in o for z in flat(k)] if isinstance(o, (list, tuple)) else [o]


def self_check():
    """The stand-ins must reproduce every output of g2_analyze's own functions."""
    for k in range(0, len(CELLS), 19):
        c, fad = CELLS[k], CELLS[k][3] == "fake" and CELLS[k][5] in FAKE_US
        G.ci, G.tables = CI0, TABLES0
        a = flat(one(np.random.default_rng(k), *c, fad))
        G.ci, G.tables = ci_fast, tables_fast
        b = flat(one(np.random.default_rng(k), *c, fad))
        assert len(a) == len(b)
        for u, v in zip(a, b):
            assert np.isclose(u, v, rtol=1e-6, atol=1e-8, equal_nan=True) if isinstance(u, float) and isinstance(v, float) else u == v, (c, u, v)


def starred(c):
    return c[5] in FAKE3 if c[3] == "fake" else (c[4], c[5]) in TRUE3


def one(rng, q, p, idio, kind, s, x, fad):
    fm, fd = (lambda l: l ** q), (lambda l: l ** p)
    lg = x if kind == "fake" else x ** (1 / q)
    e = rng.standard_normal((N, 2)) * np.array([.67, .8])
    per = {"base": {"m3": np.zeros(N), "cen": np.zeros(N), "cs": None}}
    arms = [(c, l, 1.) for c, l in zip(G.NODES[1:], G.LAM[1:])] + [("low04", .2, 1.), ("low06", lg, s), ("low08", .8, 1.), ("high06", .6, 1.)]
    ref = None
    if fad:
        ref = G.ref_stats(rng.standard_normal((N, NF, DIM)))
        bf = rng.standard_normal((N, 1, DIM)) * .7 + rng.standard_normal((N, NF, DIM)) * .7
        v = 1 + .3 * rng.standard_normal(N)
        per["base"]["cs"] = G.CS(bf)
    for c, l, k in arms:
        cs = None
        if fad:
            sh = np.zeros((N, 1, DIM)); sh[:, 0, 0] = 2.1 * l * v
            cs = G.CS(bf + sh + idio * rng.standard_normal((N, 1, DIM)))
        per[c] = {"m3": .607 * (fm(l) * (1 + e[:, 0]) + idio * rng.standard_normal(N)),
                  "cen": -470. * (k * fd(l) * (1 + e[:, 1]) + idio * rng.standard_normal(N)), "cs": cs}
    pt, bt, _ = G.tables(per, ref, B, int(rng.integers(1 << 30)))
    return G.analyse(pt, bt)


def cell(a):
    k, R, R3 = a[:3]
    G.ci, G.tables = ci_fast, tables_fast
    c = CELLS[k]
    rng = np.random.default_rng([20261223, k])
    fad = c[3] == "fake" and c[5] in FAKE_US
    rs = [one(rng, *c, fad) for _ in range(R)]
    lab = ["NOT_SELECTIVE" if r["labels"]["H4"].startswith("NOT") else r["labels"]["H4"] for r in rs]
    up = [r["gates"]["low06"]["sigma_cen"]["up"]["value"] for r in rs]
    up = [u for u in up if u is not None]
    out = {"rates": [np.mean([l == n for l in lab]) for n in NAMES] + [np.mean([r["e1_criterion"]["met"] for r in rs])],
           "up": np.median(up) if up else np.nan, "useful": np.mean([r["gates"]["low06"]["useful"]["label"] == "USEFUL" for r in rs]) if fad else None}
    if starred(c):
        ov = [G.overall({n: one(rng, *c, False) for n in ("ctl", "a", "b")}, "ctl") for _ in range(R3)]
        out["go3"] = np.mean([o[1] for o in ov])
        out["h4"] = [np.mean([o[0]["H4"] == n for o in ov]) for n in ("SUPPORTED", "FALSIFIED", "UNCERTAIN", "UNTESTABLE")]
    return out


def numbered(a):
    return a[0], cell(a)


def main():
    a = [int(v) for v in sys.argv[1:4]]
    R, R3, nproc = (a + [200, 100, 6][len(a):])[:3]
    path = sys.argv[4] if len(sys.argv) > 4 else os.devnull
    key = [G.sha256(G.__file__), G.sha256(__file__), R, R3]
    self_check()
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    o = json.loads(line)
                except ValueError:                              # a line cut off by a crash
                    continue
                if o["key"] == key:
                    done[o["k"]] = o["res"]
    with Pool(nproc) as pool, open(path, "a") as f:
        f.write("\n")                                           # ends a line that a crash cut off
        for k, r in pool.imap_unordered(numbered, [(k, R, R3) for k in range(len(CELLS)) if k not in done], chunksize=1):
            f.write(json.dumps({"key": key, "k": k, "res": r}, default=float) + "\n")
            f.flush()
            done[k] = r
    res = [done[k] for k in range(len(CELLS))]
    print("%s | R = %d per cell, R3 = %d (* cells), n = %d prompts, B = %d" % (G.VERSION, R, R3, N, B))
    print("sha256 g2_analyze.py  ", key[0])
    print("sha256 sim_g2_rules.py", key[1])
    print("M3 ~ lam^q, darkening ~ lam^p; x = lam_g (fake) or rho_M3 (true); med up = median of sigma_up; go3 / H4 of three checkpoints")
    print("idio |  q  | p | gate | sigma |  x   | med up | SELECT | NOT_SEL | UNCERT | UNTEST | E1 met | USEFUL | go3  | H4 SUP/FAL/UNC/UNT")
    for c, r in zip(CELLS, res):
        print("%.2f | %.1f | %d | %s | %.1f   | %.2f%s| %6.3f | %.3f  | %.3f   | %.3f  | %.3f  | %.3f  | %s | %s | %s" % (
            c[2], c[0], c[1], c[3], c[4], c[5], "*" if starred(c) else " ", r["up"], *r["rates"],
            "%.3f " % r["useful"] if r["useful"] is not None else "  -   ", "%.2f" % r["go3"] if "go3" in r else " -  ",
            "/".join("%.2f" % v for v in r["h4"]) if "h4" in r else "-"))

    def pick(kind, key, val, idio=None):
        return [r for c, r in zip(CELLS, res) if c[3] == kind and c[key] == val and idio in (None, c[2])]

    rng3 = lambda v: "%.3f/%.3f/%.3f" % (min(v), np.mean(v), max(v))
    print("\nsummary over the six shapes: min/mean/max of the per-cell rates")
    for i in IDIO:
        for kind, key, vals, name in (("fake", 5, FAKE, "lam_g"), ("true", 4, (.4, .5, .7, .9), "sigma")):
            for v in vals:
                rs = pick(kind, key, v, i)
                print("idio %.2f %s %s %.2f | SELECTIVE %s | NOT_SELECTIVE %s | UNTESTABLE %s | E1 met %s" % (
                    i, kind, name, v, *(rng3([r["rates"][j] for r in rs]) for j in (0, 1, 3, 4))))
    print("\nacceptance numbers")
    f = [(r, c) for c, r in zip(CELLS, res) if c[3] == "fake"]
    for j, n in ((0, "SELECTIVE"), (4, "E1 met")):
        for i in IDIO:
            m, c = max(((r["rates"][j], c) for r, c in f if c[2] == i), key=lambda t: t[0])
            print("fake gates, idio %.2f: max %s rate %.3f (q %.1f, p %d, lam_g %.2f)" % (i, n, m, c[0], c[1], c[5]))
        print("fake gates, max %s rate per shape: %s" % (n, ", ".join("q%.1f p%d %.3f" % (q, p, max(r["rates"][j] for r, c in f if c[:2] == (q, p))) for q, p in QP)))
    for x in (None, .27, .45, .70):
        rs = [r for c, r in zip(CELLS, res) if c[3] == "true" and c[4] == .4 and x in (None, c[5])]
        print("true sigma .4, rho %s: SELECTIVE %s, E1 met %s, UNTESTABLE %s (min/mean/max)" % (
            "all" if x is None else "%.2f" % x, *(rng3([r["rates"][j] for r in rs]) for j in (0, 4, 3))))
    print("fake gates, USEFUL rate at lam .65 / .85: max %.3f / %.3f" % tuple(max(r["useful"] for r in pick("fake", 5, l)) for l in FAKE_US))
    s3 = [(c, r) for c, r in zip(CELLS, res) if "go3" in r]
    print("three checkpoints, fake gates: max e1_go %.2f, max H4 SUPPORTED %.2f" % tuple(max(g(r) for c, r in s3 if c[3] == "fake") for g in (lambda r: r["go3"], lambda r: r["h4"][0])))
    for x in (.27, .45):
        rs = [r for c, r in s3 if c[3] == "true" and c[5] == x]
        print("three checkpoints, true sigma .4, rho %.2f: e1_go %s, H4 SUPPORTED %s (min/mean/max)" % (x, rng3([r["go3"] for r in rs]), rng3([r["h4"][0] for r in rs])))


if __name__ == "__main__":
    main()
