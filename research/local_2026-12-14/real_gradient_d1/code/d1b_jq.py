"""Pre-registered D1b analysis (D1B_DESIGN.md, 16:10 and 16:27 addenda). REAL gradients and REAL evaluator scores.
For each checkpoint (A3_2560 = the pre-registered prediction checkpoint; A6_2560 descriptive) and each score family
s in {RM (stored per-second reward, window means), PQ, CE, CU, PC (Audiobox, 5 s windows), MuQ-MuLan text similarity
(5 s windows)}:
    J^s[g,k,b] = < sum_i (z_s[g,i,k] - mean_i z_s[g,i,k]) / G * d_{g,i,b} , u_-g > / ||u_-g||
with z_s the score standardised within the prompt group (over its samples and windows), d the unit block gradients and
u_-g the leave-one-group-out mean A3 update, all inner products from the job's hybrid Gram (d1_analysis.Space).  The
unstandardised RM version (as in D1 / D1-ext) is also reported.  Group jackknife SEs; "significant" = |z| >= 2.
Reported: global = 1'J1/K, Delta = tr J - global, the ratio Delta/global (only if |global| > 2 SE for both J^RM and
J^s, else "not estimable"), the RM - s ratio difference and its z, the tail row total J[tail,.] and tail diagonal with z,
the single cosine between the group-mean tail rows of J^RM and J^s (jackknife SE); gradient-free references: the mean
within-prompt correlation of RM and PQ tail-window scores, and the standardised RM - PQ tail difference with z; the
pre-registered PQ reading table (A3); within- / between-prompt MuQ diversity A6 vs A3 on common prompts (prompt
bootstrap 10000).  Groups used: group index < the outcome's group count, all four sidecars parse and all four clips
scored (file validity, review M5); the sidecar per-second rewards must equal the Gram file's stored rewards.
No prompt / clip identifiers in the output.
usage: python d1b_jq.py OUT.json MANIFEST.csv CACHE_DIR SLIM_A3.pt SLIM_A6.pt"""
import csv, json, math, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d1_analysis import Space, block_mean, load  # noqa: E402

FAMILIES = ("RM", "PQ", "CE", "CU", "PC", "MuQ_text")
AXES = ("CE", "CU", "PC", "PQ")
B, SEED = 10000, 20261214


def jackknife(fn, n):
    full = np.asarray(fn(list(range(n))), dtype=float)
    reps = np.array([fn([h for h in range(n) if h != g]) for g in range(n)], dtype=float)
    se = np.sqrt((n - 1) / n * ((reps - reps.mean(0)) ** 2).sum(0))
    return full, se


def zstd(q):
    s = q.std()
    return (q - q.mean()) / s if s > 0 else np.zeros_like(q)


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def checkpoint(name, slim, rows, cache):
    data = load(slim)
    S = Space(data)
    edges = list(data["block_edges"])
    K, G = S.nb, S.gs
    if K != 6 or edges != [0, 5, 10, 15, 20, 25, 30]:
        raise ValueError("Expected six 5-second blocks")
    by = {}
    for r in rows:
        by.setdefault(int(r["group"]), {})[int(r["sample"])] = r
    used, scores = [], {}
    for g in range(S.n):
        rr = by.get(g, {})
        if sorted(rr) != list(range(G)) or not all((cache / f"{rr[i]['uid']}.npz").is_file() for i in range(G)):
            continue
        r_gram, m_gram = data["groups"][g]["r"], data["groups"][g]["mask"]
        for i in range(G):
            side = np.asarray(json.loads(rr[i]["r"]), dtype=float)
            if np.abs(np.where(m_gram[i], side - r_gram[i], 0)).max() > 1e-4:
                raise ValueError(f"{name}: sidecar rewards differ from the Gram file (group {g})")
        z = [np.load(cache / f"{rr[i]['uid']}.npz") for i in range(G)]
        scores[g] = {"RM": block_mean(r_gram, m_gram, edges),                    # [G, K]
                     **{ax: np.stack([zz["ab_win"][:, j] for zz in z]) for j, ax in enumerate(AXES)},
                     "MuQ_text": np.stack([zz["sim_win"] for zz in z]),
                     "muq_full": np.stack([zz["muq_full"] for zz in z]),
                     "prompt": rr[0]["prompt_key"]}
        used.append(g)
    n = len(used)
    if n < 3:
        raise ValueError(f"{name}: fewer than 3 usable groups")
    A3 = {g: S.comp(g, "glob") for g in used}
    J = {f: np.zeros((n, K, K)) for f in FAMILIES + ("RM_raw",)}
    for j, g in enumerate(used):
        u = np.mean([A3[h] for h in used if h != g], 0)
        un = math.sqrt(max(S.ip(u, u), 1e-300))
        unit = np.array([[S.ip(S.units(g, np.eye(G)[i][:, None] * np.eye(K)[b][None, :]), u) / un
                          for b in range(K)] for i in range(G)])           # <d_{g,i,b}, u>/|u|, [G, K]
        for f in FAMILIES + ("RM_raw",):
            q = scores[g]["RM"] if f == "RM_raw" else zstd(scores[g][f])
            dev = q - q.mean(0, keepdims=True)                             # [G, K]: per window, centred over samples
            J[f][j] = dev.T @ unit / G                                     # [k, b]

    def stats(f):
        def fn(sub):
            Jm = J[f][sub].mean(0)
            glob = Jm.sum() / K
            return [glob, np.trace(Jm) - glob, Jm[-1].sum(), Jm[-1, -1]]
        v, se = jackknife(fn, n)
        keys = ("global", "Delta", "tail_row_total", "tail_diag")
        return {k: {"value": float(a), "se": float(b), "z": float(a / b) if b > 0 else float("nan")}
                for k, a, b in zip(keys, v, se)}
    out = {"groups_used": n, "groups_in_gram": S.n, "families": {f: stats(f) for f in FAMILIES + ("RM_raw",)},
           "J_mean": {f: J[f].mean(0).tolist() for f in FAMILIES + ("RM_raw",)}}
    rm = out["families"]["RM"]
    for f in FAMILIES[1:]:
        e = out["families"][f]
        estimable = abs(rm["global"]["z"]) > 2 and abs(e["global"]["z"]) > 2
        if estimable:
            def rfn(sub, f=f):
                a, b = J["RM"][sub].mean(0), J[f][sub].mean(0)
                ra = (np.trace(a) - a.sum() / K) / (a.sum() / K)
                rb = (np.trace(b) - b.sum() / K) / (b.sum() / K)
                return [ra, rb, ra - rb]
            v, se = jackknife(rfn, n)
            e["H_loc"] = {"ratio_RM": float(v[0]), "ratio_s": float(v[1]), "ratio_s_se": float(se[1]),
                          "diff_RM_minus_s": float(v[2]), "diff_se": float(se[2]),
                          "diff_z": float(v[2] / se[2]) if se[2] > 0 else float("nan")}
        else:
            e["H_loc"] = "not estimable (|global| <= 2 SE for RM or this score)"
        c, cse = jackknife(lambda sub, f=f: [cosine(J["RM"][sub].mean(0)[-1], J[f][sub].mean(0)[-1])], n)
        e["tail_row_cosine_with_RM"] = {"value": float(c[0]), "se": float(cse[0])}
    # gradient-free references (RM vs PQ tail window)
    cors, dif = [], []
    for g in used:
        a, b = scores[g]["RM"][:, -1], scores[g]["PQ"][:, -1]
        if a.std() > 0 and b.std() > 0:
            cors.append(float(np.corrcoef(a, b)[0, 1]))
        dif.append(float(zstd(scores[g]["RM"])[:, -1].mean() - zstd(scores[g]["PQ"])[:, -1].mean()))
    dv, dse = jackknife(lambda sub: [np.mean([dif[i] for i in sub])], n)
    out["gradient_free"] = {"within_prompt_corr_RM_PQ_tail": {"mean": float(np.mean(cors)) if cors else None,
                                                              "n_groups": len(cors)},
                            "std_tail_diff_RM_minus_PQ": {"mean": float(dv[0]), "se": float(dse[0]),
                                                          "z": float(dv[0] / dse[0]) if dse[0] > 0 else float("nan")}}
    pq = out["families"]["PQ"]
    t, cz = pq["tail_row_total"], pq["tail_row_cosine_with_RM"]["value"]
    if (t["value"] <= 0 or abs(t["z"]) < 2) and cz < 0.3:
        reading = "consistent with 'tail biased toward RM error' (weak support if low power)"
    elif t["value"] > 0 and abs(t["z"]) >= 2 and cz >= 0.5:
        reading = "refutes 'tail biased toward RM error'"
    else:
        reading = "inconclusive"
    out["PQ_reading"] = reading
    return out, scores, used


def diversity(sa, sb, rng):
    common = sorted(set(v["prompt"] for v in sa.values()) & set(v["prompt"] for v in sb.values()))
    def per(sc):
        emb = {v["prompt"]: v["muq_full"] / np.linalg.norm(v["muq_full"], axis=1, keepdims=True) for v in sc.values()}
        w, bt = [], []
        for p in common:
            E = emb[p]
            C = 1 - E @ E.T
            w.append(C[np.triu_indices(len(E), 1)].mean())
            others = np.concatenate([emb[q] for q in common if q != p])
            bt.append((1 - E @ others.T).mean())
        return np.array(w), np.array(bt)
    wa, ba = per(sa)
    wb, bb = per(sb)
    res = {"n_common_prompts": len(common)}
    for key, x in (("within_prompt", wb - wa), ("between_prompt", bb - ba)):
        bs = np.sort([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)])
        res[f"{key}_A6_minus_A3"] = {"mean": float(x.mean()), "ci95": [float(bs[int(.025 * B)]), float(bs[int(.975 * B) - 1])]}
    res["within_prompt_mean"] = {"A3": float(wa.mean()), "A6": float(wb.mean())}
    res["between_prompt_mean"] = {"A3": float(ba.mean()), "A6": float(bb.mean())}
    lo, hi = res["within_prompt_A6_minus_A3"]["ci95"]
    res["prediction_A6_lower_within"] = "supported (CI < 0)" if hi < 0 else ("contradicted (CI > 0)" if lo > 0 else "not supported (CI contains 0)")
    return res


def main(out_path, manifest, cache, slim_a3, slim_a6):
    rows = list(csv.DictReader(open(manifest, newline="", encoding="utf-8")))
    cache = Path(cache)
    res, sc = {"scope": "REAL D1b (seed 45): gradients from the job's hybrid Gram, evaluator scores from regenerated audio"}, {}
    for name, slim in (("A3_2560", slim_a3), ("A6_2560", slim_a6)):
        res[name], sc[name], _ = checkpoint(name, slim, [r for r in rows if r["ckpt"] == name], cache)
    res["diversity"] = diversity(sc["A3_2560"], sc["A6_2560"], np.random.default_rng(SEED))
    Path(out_path).write_text(json.dumps(res, indent=1, allow_nan=True))
    for name in ("A3_2560", "A6_2560"):
        f = res[name]["families"]
        print(name, "groups", res[name]["groups_used"], "| PQ reading:", res[name]["PQ_reading"],
              {k: (round(f[k]["tail_row_total"]["value"], 4), round(f[k]["tail_row_total"]["z"], 2)) for k in FAMILIES})
    print("diversity", res["diversity"]["within_prompt_A6_minus_A3"], res["diversity"]["prediction_A6_lower_within"])


if __name__ == "__main__":
    main(*sys.argv[1:6])
