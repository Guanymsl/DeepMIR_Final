"""Independent-quality summary of the 24-prompt development panels (REAL; cached features only).

Reads the local benchmark manifest plus extra panel manifests, and the per-clip caches written by
local_eval/eval_std/extract.py (audiobox scores CE/CU/PC/PQ, MuQ caption similarity, AIME per-second reward).
Reports per (set, arm) means and paired A6 - A3 differences (prompt bootstrap, 10000, seed 20261214), and
across-prompt MuQ diversity per (set, arm) with bootstrap CI / permutation p for the same contrasts.
No clip / example identifiers in the output.
usage: python panel_quality.py OUT.json MANIFEST [MANIFEST ...]
"""
import csv, json, sys
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[2]
CACHE = BASE / "local_eval_2026-12-14" / "cache"
AXES = ["CE", "CU", "PC", "PQ"]


def feats(uid):
    out = {}
    p = CACHE / "audiobox" / f"{uid}.npz"
    if p.exists():
        s = np.load(p)["scores"]
        out.update({a: float(v) for a, v in zip(AXES, s)})
    p = CACHE / "muq" / f"{uid}.npz"
    if p.exists():
        z = np.load(p)
        if "sim_full" in z.files:
            out["MuQ_text_sim"] = float(z["sim_full"])
    p = CACHE / "aime" / f"{uid}.npz"
    if p.exists():
        r = np.load(p)["r"]
        out.update({"RM_mean": float(r.mean()), "RM_last6": float(r[-6:].mean()), "RM_body24": float(r[:24].mean())})
    return out


def main(out, manifests):
    rows = [r for m in manifests for r in csv.DictReader(open(m, encoding="utf-8"))
            if r["set"].startswith(("pair", "lr_")) and r["transform"] == "orig"]
    by, gseed = {}, {}
    for r in rows:
        by.setdefault((r["set"], r["arm"]), {})[r["example_id"]] = feats(r["uid"])
        gseed.setdefault((r["set"], r["arm"]), {})[r["example_id"]] = r.get("generation_seed")
    safe = lambda st: st.replace(":", "/").replace("_320", "@320").replace("_1280", "@1280")  # no id-like set names
    rng = np.random.default_rng(20261214)
    res = {"label": "REAL; 24 development validation prompts; independent evaluators on existing audio", "sets": {}}
    for st in sorted({k[0] for k in by}):
        arms = {a: by[(s, a)] for (s, a) in by if s == st}
        entry = {"means": {}, "A6_minus_A3": {}}
        keys = sorted({k for a in arms.values() for v in a.values() for k in v})
        for a, d in arms.items():
            entry["means"][a] = {k: float(np.mean([v[k] for v in d.values() if k in v])) for k in keys
                                 if all(k in v for v in d.values())}
            entry["means"][a]["n"] = len(d)
        if "A3" in arms and "A6" in arms:
            ids = sorted(set(arms["A3"]) & set(arms["A6"]))
            boot = rng.integers(0, len(ids), size=(10000, len(ids)))
            for k in keys:
                if not all(k in arms[a][i] for a in ("A3", "A6") for i in ids):
                    continue
                d = np.array([arms["A6"][i][k] - arms["A3"][i][k] for i in ids])
                bs = d[boot].mean(1)
                entry["A6_minus_A3"][k] = {"mean": float(d.mean()), "ci95": [float(np.quantile(bs, .025)),
                                                                              float(np.quantile(bs, .975))]}
            entry["n_pairs"] = len(ids)
        res["sets"][safe(st)] = entry
    # cross-set contrasts inside the s42 generation-seed family (same prompts, same generation seed per prompt)
    C = [("lr_s42_panel:A1", "lr_s42_panel:A3"), ("lr_s42_panel:A1", "lr_s42_panel:A6"),
         ("lr_s42_panel:A3", "lr_s42_panel:A1smoke"), ("lr_s42_panel:A6", "lr_s42_panel:A1smoke"),
         ("lr_s42_panel:A1", "lr_s42_panel:A1smoke"), ("lr_high_640:A3", "lr_s42_panel:A1smoke"),
         ("lr_high_640:A6", "lr_s42_panel:A1smoke"), ("lr_high_640:A3", "lr_s42_panel:A3"),
         ("lr_high_640:A6", "lr_s42_panel:A6"), ("lr_low_640:A3", "lr_s42_panel:A1smoke"),
         ("lr_low_640:A6", "lr_s42_panel:A1smoke"), ("lr_low_640:A3", "lr_high_640:A3"), ("lr_low_640:A6", "lr_high_640:A6"),
         ("lr_low_640:A3", "lr_s42_panel:A3"), ("lr_low_640:A6", "lr_s42_panel:A6")]
    res["contrasts"] = {}
    for x, y in C:
        kx, ky = tuple(x.split(":")), tuple(y.split(":"))
        if kx not in by or ky not in by:
            continue
        ids = sorted(set(by[kx]) & set(by[ky]))
        boot = rng.integers(0, len(ids), size=(10000, len(ids)))
        e = {}
        for k in sorted(set(by[kx][ids[0]]) & set(by[ky][ids[0]])):
            if not all(k in by[kx][i] and k in by[ky][i] for i in ids):
                continue
            d = np.array([by[kx][i][k] - by[ky][i][k] for i in ids])
            bs = d[boot].mean(1)
            e[k] = {"mean": float(d.mean()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}
        same = float(np.mean([gseed[kx][i] == gseed[ky][i] for i in ids]))   # pairing check: same generation seed
        res["contrasts"][f"{x} - {y}"] = {"n": len(ids), "same_generation_seed_frac": same, **e}
    # across-prompt diversity (MuQ clip embeddings; mean pairwise cosine distance, as in local_eval report.py), with a
    # prompt-bootstrap CI and a within-prompt label-swap permutation p for each contrast (2000 draws, same rng)
    def emb(uid):
        q = CACHE / "muq" / f"{uid}.npz"
        return np.load(q)["full"] if q.exists() else None
    E = {}
    for r in rows:
        e = emb(r["uid"])
        if e is not None:
            E.setdefault((r["set"], r["arm"]), {})[r["example_id"]] = e

    def div(X, idx):
        Y = X[idx] / np.linalg.norm(X[idx], axis=1, keepdims=True)
        same = idx[:, None] == idx[None, :]
        return float((1 - Y @ Y.T)[~same].mean())
    res["diversity_MuQ"] = {f"{safe(k[0])}:{k[1]}": {"n": len(v), "div": div(np.stack(list(v.values())), np.arange(len(v)))}
                            for k, v in sorted(E.items()) if len(v) >= 10}
    res["diversity_contrasts"] = {}
    DC = [(f"{st}:A6", f"{st}:A3") for st in sorted({k[0] for k in E})] + C
    for x, y in DC:
        kx, ky = tuple(x.split(":")), tuple(y.split(":"))
        if kx not in E or ky not in E:
            continue
        ids = sorted(set(E[kx]) & set(E[ky]))
        if len(ids) < 10:
            continue
        X, Y = np.stack([E[kx][i] for i in ids]), np.stack([E[ky][i] for i in ids])
        n, full = len(ids), np.arange(len(ids))
        obs = div(X, full) - div(Y, full)
        bs = [div(X, j) - div(Y, j) for j in (rng.integers(0, n, n) for _ in range(2000))]
        perm = []
        for _ in range(2000):
            sw = rng.random(n) < 0.5
            perm.append(div(np.where(sw[:, None], Y, X), full) - div(np.where(sw[:, None], X, Y), full))
        res["diversity_contrasts"][f"{safe(kx[0])}:{kx[1]} - {safe(ky[0])}:{ky[1]}"] = {
            "n": n, "diff": obs, "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
            "perm_p_two_sided": float((1 + (np.abs(perm) >= abs(obs)).sum()) / 2001)}
    Path(out).write_text(json.dumps(res, indent=1))
    for c, e in res["diversity_contrasts"].items():
        print("DIV", c, f"{e['diff']:+.3f} [{e['ci95'][0]:+.3f},{e['ci95'][1]:+.3f}] p={e['perm_p_two_sided']:.4f}")
    for c, e in res["contrasts"].items():
        print(c, "same_gseed", e["same_generation_seed_frac"], {k: f"{v['mean']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]"
                                                                  for k, v in e.items() if isinstance(v, dict)})
    for st, e in res["sets"].items():
        print(st, {k: f"{v['mean']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]" for k, v in e["A6_minus_A3"].items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
