"""X06_bonpool (owner: inference/eval): Best-of-N by M3 on a pool of K = 32 clips per prompt and model.

Generation: {base, ddpo_u200, nft_u200} x the first 50 D100 prompts x k = 0..31, CFG 1, 50 steps (seeds
seed_for("expr4x_gen", prompt_id, k), shared by the three models). Every clip gets M3, CLAP, KL-PaSST, spectral, and
the CLAP / VGGish / PaSST embeddings (score_set(embeddings=True)).

Selection (CPU, from the stored scores; M3 is the selector, every other metric is "independent"):
  * primary   disjoint blocks: for N in {1, 2, 4, 8, 16, 32} the 32 clips of a prompt are cut into 32/N blocks of
              consecutive k (block b = k in [bN, (b+1)N)); the selected clip of a block is its argmax M3 (ties: the
              lowest k). Each block gives one selected set (one clip per prompt); per-prompt values are averaged over
              the blocks, then summarised over prompts (mean, 95 % bootstrap CI over prompts). FAD is computed for every
              block's selected set (mean / min / max over blocks; prompt-bootstrap CI for block 0).
  * secondary exact expectation over all C(32, N) subsets (no resampling noise): rank the 32 clips by (M3, -k)
              ascending; the clip of rank j is the selection of a uniformly drawn N-subset with probability
              C(j-1, N-1) / C(32, N).
  * order statistics: with replacement from the empirical F of a prompt's 32 scores, E[max of N] =
              sum_j r_(j) [(j/32)^N - ((j-1)/32)^N] ("F(r)^N prediction"), against the measured disjoint-block mean and
              the exact without-replacement expectation; and the distribution of the selected rank u = j/32 against
              P(U <= j/32) = C(j, N)/C(32, N) (exact) and (j/32)^N (F^N), as Kolmogorov distances.
  * RL vs BoN at equal generation cost: an RL model's single clip (N = 1, exact expectation = the mean of its 32
    clips) against base Best-of-N, paired over prompts, for every N.
"""
from __future__ import annotations

from math import comb
from pathlib import Path

import numpy as np

import common as C

NS = (1, 2, 4, 8, 16, 32)
METRICS = ("m3", "clap", "kl_passt", "centroid_hz", "rolloff85_hz", "hf_ratio", "bw30_hz", "rms", "peak")


def select_blocks(m3: np.ndarray, n: int) -> np.ndarray:
    """m3 [P, K] -> selected k [P, K // n] (argmax per disjoint block of n consecutive k; ties -> lowest k)."""
    m3 = np.asarray(m3, np.float64)
    P, K = m3.shape
    if K % n:
        raise ValueError(f"K={K} is not a multiple of N={n}")
    return np.stack([b * n + np.argmax(m3[:, b * n:(b + 1) * n], axis=1) for b in range(K // n)], axis=1)


def rank_order(m3_row: np.ndarray) -> np.ndarray:
    """k indices sorted by (M3, -k) ascending: position j-1 holds the clip of rank j (lowest k wins ties)."""
    k = np.arange(len(m3_row))
    return np.lexsort((-k, np.asarray(m3_row, np.float64)))


def exact_weights(K: int, n: int) -> np.ndarray:
    """w[j-1] = C(j-1, n-1) / C(K, n): probability that the rank-j clip is the argmax of a uniform n-subset."""
    tot = comb(K, n)
    return np.array([comb(j - 1, n - 1) / tot for j in range(1, K + 1)], np.float64)


def exact_expectation(m3: np.ndarray, vals: np.ndarray, n: int) -> np.ndarray:
    """Per prompt, E[vals of the selected clip] over all n-subsets of the K clips. m3, vals [P, K] -> [P]."""
    m3, vals = np.asarray(m3, np.float64), np.asarray(vals, np.float64)
    w = exact_weights(m3.shape[1], n)
    return np.array([float(w @ v[rank_order(r)]) for r, v in zip(m3, vals)])


def fn_prediction(m3: np.ndarray, n: int) -> np.ndarray:
    """Per prompt E[max of n draws with replacement from the empirical F] = sum_j r_(j) [(j/K)^n - ((j-1)/K)^n]."""
    m3 = np.sort(np.asarray(m3, np.float64), axis=1)
    K = m3.shape[1]
    j = np.arange(1, K + 1)
    w = (j / K) ** n - ((j - 1) / K) ** n
    return m3 @ w


def rank_ks(m3: np.ndarray, sel: np.ndarray, n: int) -> dict:
    """Kolmogorov distance of the selected ranks u = j/K against the exact and the F^N law."""
    P, K = m3.shape
    ranks = []
    for p in range(P):
        pos = np.empty(K, int)
        pos[rank_order(m3[p])] = np.arange(1, K + 1)
        ranks += [int(pos[k]) for k in sel[p]]
    ranks = np.array(ranks)
    j = np.arange(1, K + 1)
    emp = np.array([(ranks <= x).mean() for x in j])
    exact = np.array([comb(x, n) / comb(K, n) for x in j])
    fn = (j / K) ** n
    return {"n_selected": int(len(ranks)), "ks_exact": float(np.abs(emp - exact).max()),
            "ks_fn": float(np.abs(emp - fn).max()), "mean_u": float((ranks / K).mean())}


def matrices(per: list[dict], model: str, prompts: list[str], K: int, metrics=METRICS) -> dict:
    """{metric: [P, K]} of one model (NaN where a value is missing)."""
    pi = {p: i for i, p in enumerate(prompts)}
    out = {m: np.full((len(prompts), K), np.nan) for m in metrics}
    keys = np.full((len(prompts), K), -1)
    for r in per:
        if r["model"] != model or r["prompt_id"] not in pi or int(r["k"]) >= K:
            continue
        i, k = pi[r["prompt_id"]], int(r["k"])
        keys[i, k] = 1
        for m in metrics:
            v = r.get(m)
            if v not in ("", None):
                out[m][i, k] = float(v)
    if (keys < 0).any():
        raise RuntimeError(f"{model}: {(keys < 0).sum()} pool clips missing from per_clip")
    return out


def analyse(per: list[dict], feats: dict | None, refs: dict | None, models: list[str], prompts: list[str], K: int,
            ns=NS, bs: dict | None = None, control: str = "base") -> dict:
    from ext import score as S
    bs = bs or {"n": 10000, "seed": 20261216, "fad_n": 1000}
    E = S.E()
    fkey = {k: i for i, k in enumerate(feats["keys"].tolist())} if feats is not None else {}
    out = {"K": K, "Ns": list(ns), "prompts": len(prompts), "models": {}, "rl_vs_bon": {}}
    mats, exact_pp = {}, {}
    for model in models:
        mt = matrices(per, model, prompts, K)
        mats[model] = mt
        res = {}
        for n in ns:
            if K % n:
                continue
            sel = select_blocks(mt["m3"], n)
            ent = {"blocks": int(K // n), "metrics": {}, "exact": {}}
            for m, v in mt.items():
                blk = np.take_along_axis(v, sel, axis=1).mean(1)       # per prompt, mean over blocks
                ent["metrics"][m] = {"mean": float(np.nanmean(blk)),
                                     "ci95": E.boot_mean_ci(blk[np.isfinite(blk)], int(bs["n"]), int(bs["seed"]))
                                     if np.isfinite(blk).sum() > 1 else None}
                ex = exact_expectation(mt["m3"], v, n)
                exact_pp[(model, n, m)] = ex
                ent["exact"][m] = {"mean": float(np.nanmean(ex)),
                                   "ci95": E.boot_mean_ci(ex[np.isfinite(ex)], int(bs["n"]), int(bs["seed"]))
                                   if np.isfinite(ex).sum() > 1 else None}
            meas = np.take_along_axis(mt["m3"], sel, axis=1).mean(1)
            ent["order_statistics"] = {"measured_disjoint": float(meas.mean()),
                                       "exact_without_replacement": float(exact_pp[(model, n, "m3")].mean()),
                                       "fn_prediction": float(fn_prediction(mt["m3"], n).mean()),
                                       **rank_ks(mt["m3"], sel, n)}
            if feats is not None and refs is not None:
                fads = []
                for b in range(sel.shape[1]):
                    idx = [fkey[S.clip_key({"model": model, "cfg_scale": 1.0, "steps": 50, "prompt_id": p,
                                            "k": int(sel[i, b])})] for i, p in enumerate(prompts)]
                    if b == 0:
                        f0 = S.fad_set(feats["vggish"][idx], list(prompts), refs, bs)
                        f0.pop("_boot")
                        fads.append(f0["fad"])
                        ent["fad_block0"] = {"fad": f0["fad"], "ci95": f0["fad_ci95"]}
                    else:
                        rf = refs["vggish"][[refs["index"][p] for p in prompts]]
                        fads.append(E.fad_from_frames(feats["vggish"][idx].reshape(-1, 128),
                                                      rf.reshape(-1, 128).astype(np.float64)))
                ent["fad"] = {"mean": float(np.mean(fads)), "min": float(np.min(fads)), "max": float(np.max(fads)),
                              "blocks": len(fads)}
            res[str(n)] = ent
        out["models"][model] = res
    if control in models:
        for rl in [m for m in models if m != control]:
            tab = {}
            for n in ns:
                if K % n:
                    continue
                row = {}
                for m in ("m3", "clap", "kl_passt", "centroid_hz"):
                    d = exact_pp[(rl, 1, m)] - exact_pp[(control, n, m)]
                    d = d[np.isfinite(d)]
                    row[m] = {"mean_diff": float(d.mean()) if len(d) else None,
                              "ci95": E.boot_mean_ci(d, int(bs["n"]), int(bs["seed"])) if len(d) > 1 else None,
                              "share_positive": float((d > 0).mean()) if len(d) else None,
                              "direction": f"{rl} (N=1) - {control} BoN(N)"}
                tab[str(n)] = row
            out["rl_vs_bon"][rl] = tab
    return out


def run(cfg: dict, exp: dict, out: Path, log, policy=None) -> dict:
    from ext import check, is_limited, limit_rows, result
    from ext import devset as DV
    from ext import gen as G
    from ext import score as S
    out = Path(out)
    paths = exp.get("_dev_paths") or DV.dev_paths(cfg)
    dev = limit_rows(cfg, DV.load_dev(paths), int(exp.get("prompts", 50)))
    K = int(exp.get("k", 32))
    ns = [n for n in exp.get("Ns", NS) if K % n == 0 and n <= K]
    models = list(exp.get("models", ["base", "ddpo_u200", "nft_u200"]))
    items = [{"model": m, "prompt_id": r["sample_id"], "caption": r["gen_prompt"], "k": k, "cfg_scale": 1.0, "steps": 50,
              "block": "pool"} for m in models for r in dev for k in range(K)]
    man = G.gen_set(cfg, items, out, policy=policy, log=log)
    refs = DV.ensure_refs(cfg, paths, dev, m3=False, log=log)
    S.score_set(cfg, man, out, refs=refs, metrics=("m3", "clap", "kl", "fad", "spectral"), embeddings=True,
                group_by=("model",), log=log)
    per = C.read_csv(out / "per_clip.csv")
    feats = S.load_features(out)
    prompts = [r["sample_id"] for r in dev]
    ana = analyse(per, feats, refs, models, prompts, K, ns, S.boot_cfg(cfg))
    C.write_json(out / "bon.json", ana)
    rows = []
    for model, res in ana["models"].items():
        for n, ent in res.items():
            rows.append({"model": model, "N": n, **{f"{m}_disjoint": ent["metrics"][m]["mean"] for m in METRICS},
                         **{f"{m}_exact": ent["exact"][m]["mean"] for m in METRICS},
                         "m3_fn_pred": ent["order_statistics"]["fn_prediction"], "fad_mean": (ent.get("fad") or {}).get("mean")})
    fields = ["model", "N"] + [f"{m}_disjoint" for m in METRICS] + [f"{m}_exact" for m in METRICS] + ["m3_fn_pred", "fad_mean"]
    C.write_csv(out / "bon_table.csv", rows, fields)
    mrows = G.manifest_rows(man, items)
    failed = []
    check(failed, "dit_calls", all(G.dit_ok(r) for r in mrows))
    expected = {"clips": len(items), "scored": len(items), "bon_rows": len(models) * len(ns)}
    counts = {"clips": len(mrows), "scored": len(per), "bon_rows": len(rows)}
    pre = exp.get("expected") or {}
    if pre and not is_limited(cfg) and len(dev) == int(exp.get("prompts", 50)):
        check(failed, "design_matches_prereg", all(expected[k] == int(v) for k, v in pre.items() if k in expected))
    return result(counts, expected, failed, [], outputs=[man, out / "per_clip.csv", out / "set_metrics.json",
                                                          out / "embeddings.npz", out / "bon.json", out / "bon_table.csv"])
