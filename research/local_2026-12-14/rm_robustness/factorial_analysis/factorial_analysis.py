"""Pre-registered analysis of the R0-body factorial panels (FACTORIAL_PREREG sections 7.6-7.8). REAL; cached features only.
Manifest rows (same CSV schema as the panel manifests): set = fact_s42 or fact_s46, arm in {A3, A6, R0A3, R0A6}, plus an
optional A1 reference row set (set lr_s42_panel, arm A1) that is used descriptively for s42 only.
Per seed and per contrast (each contrast has its own RNG, seeded from a hash of its name, so adding manifests does not
move any CI): paired prompt-bootstrap mean differences (B = 10000, 95% percentile) for Audiobox CE/CU/PC/PQ, MuQ text
similarity, RM mean / body (0-24 s) / tail (24-30 s) from the cached per-second AIME reward, and the H2 fade-cancel
indicator with the established definition (signal cache last1_rel_db > -10, written by eval_std/extract.py; trailing
silence from the same cache, descriptive); across-prompt MuQ diversity
(mean pairwise cosine distance, bootstrap CI and label-swap permutation p, 2000 draws); the H5b interaction
I = [X(R0A6) - X(R0A3)] - [X(A6) - X(A3)] (s42 only) for PQ and diversity; and the section 5 acceptance checks.
v2 (2026-12-14, before any factorial panel exists; supersedes v1 after the fifth pre-push audit): every required
feature must be cached for every row (a missing cache file is an error, never a silent drop); every paired contrast
reports the share of prompts with the same generation seed, and acceptance inputs require it to be 1; the cross-job
R0A6 - A1 contrast is computed only if all generation seeds match; per-arm means carry n; the RB8 tail/body gain ratio
is computed against A0 rows (set fact_ref_s42 / fact_ref_s46, arm A0, same prompts and generation seeds) when such
rows are supplied, otherwise recorded as not computable.
v3 (same day, before any factorial panel exists; sixth pre-push audit): the A0 reference sets are no longer treated as
seeds; a generation seed only counts as matched when it is present (not empty) on both sides.
No clip or example identifiers in the output.
usage: python factorial_analysis.py OUT.json MANIFEST [MANIFEST ...]"""
import csv, hashlib, json, re, sys
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[2]
CACHE = BASE / "local_eval_2026-12-14" / "cache"
AXES = ["CE", "CU", "PC", "PQ"]
B, BD = 10000, 2000


def rng_for(name):
    return np.random.default_rng(int(hashlib.sha256(name.encode()).hexdigest()[:12], 16))


REQUIRED = AXES + ["RM_mean", "RM_body24", "RM_tail6", "fade_cancel", "trailing_silence_s"]
OPTIONAL_ALL_OR_NONE = ["MuQ_text_sim"]   # caption similarity: used only if cached for every row, else recorded absent


def feats(row):
    uid, out = row["uid"], {}
    z = np.load(CACHE / "audiobox" / f"{uid}.npz")
    out.update({a: float(v) for a, v in zip(AXES, z["scores"])})
    m = np.load(CACHE / "muq" / f"{uid}.npz")
    if "sim_full" in m.files:
        out["MuQ_text_sim"] = float(m["sim_full"])
    r = np.load(CACHE / "aime" / f"{uid}.npz")["r"]
    if r.shape != (30,):
        raise ValueError("expected 30 per-second rewards")
    out.update({"RM_mean": float(r.mean()), "RM_body24": float(r[:24].mean()), "RM_tail6": float(r[24:].mean())})
    g = np.load(CACHE / "signal" / f"{uid}.npz")
    out["fade_cancel"] = float(float(g["last1_rel_db"]) > -10.0)      # H2, unchanged definition (RB amplification)
    out["trailing_silence_s"] = float(g["trailing_silence_s"])
    missing = [k for k in REQUIRED if k not in out]
    if missing:
        raise ValueError(f"missing features {missing}")
    return out


def emb(uid):
    return np.load(CACHE / "muq" / f"{uid}.npz")["full"]


def div(X, idx):
    Y = X[idx] / np.linalg.norm(X[idx], axis=1, keepdims=True)
    same = idx[:, None] == idx[None, :]
    return float((1 - Y @ Y.T)[~same].mean())


def same_seed(gx, gy, ids):
    return float(np.mean([gx[i] not in (None, "") and gx[i] == gy[i] for i in ids])) if ids else 0.0


def paired(fx, fy, name, gx=None, gy=None):
    ids = sorted(set(fx) & set(fy)); rng = rng_for(name)
    boot = rng.integers(0, len(ids), size=(B, len(ids))); e = {"n": len(ids)}
    if gx is not None:
        e["same_generation_seed_frac"] = same_seed(gx, gy, ids)
    for k in REQUIRED if ids else []:
        d = np.array([fx[i][k] - fy[i][k] for i in ids]); bs = d[boot].mean(1)
        e[k] = {"mean": float(d.mean()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}
    return e


def div_contrast(ex, ey, name):
    ids = sorted(set(ex) & set(ey))
    if len(ids) < 10:
        return None
    rng = rng_for("div:" + name); X = np.stack([ex[i] for i in ids]); Y = np.stack([ey[i] for i in ids])
    n, full = len(ids), np.arange(len(ids)); obs = div(X, full) - div(Y, full)
    bs = [div(X, j) - div(Y, j) for j in (rng.integers(0, n, n) for _ in range(BD))]
    perm = []
    for _ in range(BD):
        sw = rng.random(n) < 0.5
        perm.append(div(np.where(sw[:, None], Y, X), full) - div(np.where(sw[:, None], X, Y), full))
    return {"n": n, "diff": obs, "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
            "perm_p_two_sided": float((1 + (np.abs(perm) >= abs(obs)).sum()) / (BD + 1))}


def interaction(F, E, name):
    a = ["R0A6", "R0A3", "A6", "A3"]
    ids = sorted(set.intersection(*[set(F[x]) for x in a]))
    rng = rng_for("int:" + name); out = {"n": len(ids)}
    if not ids:
        return out
    boot = rng.integers(0, len(ids), size=(B, len(ids)))
    for k in ("PQ", "CE", "CU", "RM_tail6", "RM_body24"):
        if all(k in F[x][i] for x in a for i in ids):
            d = np.array([(F["R0A6"][i][k] - F["R0A3"][i][k]) - (F["A6"][i][k] - F["A3"][i][k]) for i in ids])
            bs = d[boot].mean(1)
            out[k] = {"mean": float(d.mean()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}
    if all(x in E for x in a):
        idd = sorted(set.intersection(*[set(E[x]) for x in a]))
        M = {x: np.stack([E[x][i] for i in idd]) for x in a}; n, full = len(idd), np.arange(len(idd))
        f = lambda j: (div(M["R0A6"], j) - div(M["R0A3"], j)) - (div(M["A6"], j) - div(M["A3"], j))
        bs = [f(j) for j in (rng.integers(0, n, n) for _ in range(BD))]
        out["diversity"] = {"mean": f(full), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}
    return out


def main(out, manifests):
    rows = [r for m in manifests for r in csv.DictReader(open(m, encoding="utf-8")) if r.get("transform", "orig") == "orig"
            and (r["set"].startswith("fact_") or (r["set"], r["arm"]) == ("lr_s42_panel", "A1"))]
    F, E, G = {}, {}, {}
    errors = []
    for r in rows:
        key = (r["set"], r["arm"])
        try:
            F.setdefault(key, {})[r["example_id"]] = feats(r)
            E.setdefault(key, {})[r["example_id"]] = emb(r["uid"])
        except (OSError, KeyError, ValueError) as exc:
            errors.append(f"{key}: {type(exc).__name__}")
        G.setdefault(key, {})[r["example_id"]] = r.get("generation_seed")
    if errors:
        raise SystemExit(f"{len(errors)} rows lack required cached features (first: {errors[0]}); no output written")
    for k in OPTIONAL_ALL_OR_NONE:
        have = [k in v for d in F.values() for v in d.values()]
        if any(have) and not all(have):
            raise SystemExit(f"{k} is cached for only some rows; no output written")
        if all(have):
            REQUIRED.append(k)
    res = {"label": "REAL; R0-body factorial panels; 24 development prompts; pre-registered analysis (FACTORIAL_PREREG 7.6-7.8, v3)",
           "metrics": list(REQUIRED), "absent_optional_metrics": [k for k in OPTIONAL_ALL_OR_NONE if k not in REQUIRED],
           "seeds": {}}
    for st in sorted({k[0] for k in F if re.fullmatch(r"fact_s\d+", k[0])}):
        f = {a: F[(st, a)] for (s, a) in F if s == st}; e = {a: E[(st, a)] for (s, a) in E if s == st}
        g = {a: G[(st, a)] for (s, a) in G if s == st}
        ent = {"arms": sorted(f), "means": {a: {k: {"mean": float(np.mean([v[k] for v in d.values()])), "n": len(d)}
                                                for k in REQUIRED} for a, d in f.items()},
               "contrasts": {}, "diversity": {}}
        for x, y in (("R0A6", "A6"), ("R0A6", "A3"), ("A6", "A3"), ("R0A3", "A3"), ("R0A6", "R0A3")):
            if x in f and y in f:
                ent["contrasts"][f"{x} - {y}"] = paired(f[x], f[y], f"{st}:{x}-{y}", g[x], g[y])
                if x in e and y in e:
                    ent["diversity"][f"{x} - {y}"] = div_contrast(e[x], e[y], f"{st}:{x}-{y}")
        if all(a in f for a in ("R0A6", "R0A3", "A6", "A3")):
            ent["H5b_interaction"] = interaction(f, e, st)
        if st == "fact_s42" and ("lr_s42_panel", "A1") in F and "R0A6" in f:
            a1, ga1 = F[("lr_s42_panel", "A1")], G[("lr_s42_panel", "A1")]
            ids = sorted(set(f["R0A6"]) & set(a1))
            frac = same_seed(g["R0A6"], ga1, ids)
            ent["A1_descriptive"] = {"R0A6 - A1": paired(f["R0A6"], a1, f"{st}:R0A6-A1", g["R0A6"], ga1)
                                     if frac == 1.0 else {"unpaired": True, "same_generation_seed_frac": frac}}
        ref = F.get(("fact_ref_" + st.split("_")[-1], "A0"))
        rb8 = {}
        for a in f:
            ids = sorted(set(f[a]) & set(ref)) if ref else []
            if ids and same_seed(g[a], G[("fact_ref_" + st.split("_")[-1], "A0")], ids) == 1.0:
                tail = np.mean([f[a][i]["RM_tail6"] - ref[i]["RM_tail6"] for i in ids])
                body = np.mean([f[a][i]["RM_body24"] - ref[i]["RM_body24"] for i in ids])
                rb8[a] = {"tail_gain": float(tail), "body_gain": float(body), "n": len(ids),
                          "ratio": float(tail / body) if abs(body) > 1e-12 else None}
        ent["RB8_tail_body_gain_ratio"] = rb8 or "not computable (no A0 rows with matching prompts and generation seeds)"
        c = ent["contrasts"]; d = ent["diversity"]
        acc = {}
        paired_ok = lambda k: k in c and c[k].get("same_generation_seed_frac") == 1.0 and c[k]["n"] == 24
        if paired_ok("R0A6 - A6"):
            acc["rule2_PQ_R0A6_minus_A6"] = c["R0A6 - A6"]["PQ"]
        if paired_ok("R0A6 - A3"):
            acc["rule3_PQ_R0A6_minus_A3_ge_-0.10"] = c["R0A6 - A3"]["PQ"]["mean"] >= -0.10
        if paired_ok("R0A6 - A3") and d.get("R0A6 - A3"):
            acc["rule4_div_R0A6_minus_A3_ge_-0.05"] = d["R0A6 - A3"]["diff"] >= -0.05
        acc["all_pairing_checks_passed"] = all(paired_ok(k) for k in c)
        ent["acceptance_inputs"] = acc
        res["seeds"][st] = ent
    Path(out).write_text(json.dumps(res, indent=1))
    for st, ent in res["seeds"].items():
        print(st, ent["arms"], {k: (f"{v['PQ']['mean']:+.3f} [{v['PQ']['ci95'][0]:+.3f},{v['PQ']['ci95'][1]:+.3f}]"
                                    if "PQ" in v else "-") for k, v in ent["contrasts"].items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
