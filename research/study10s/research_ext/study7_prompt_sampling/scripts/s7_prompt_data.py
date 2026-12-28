"""Study 7 pre-RM prompt analysis (REAL DATA, aggregates only).

Reads the PRIVATE prompt manifests + instrumental_filter_v1 decisions, rebuilds the study10s instrumental splits,
verifies them against the frozen split hashes, then computes (aggregates only; no ids, no captions):
  1. instrumental classification statistics,
  2. caption length distribution,
  3. transparent keyword-taxonomy coverage (s7_lib.TAXONOMY),
  4. CLAP text embeddings (laion/clap-htsat-unfused @ 8fa0f1c, local cache, CPU) -> k-means clusters,
     redundancy (near duplicates), dev-vs-train coverage shift,
  5. A0 baseline per-prompt performance distribution on the 10 instrumental dev-panel prompts (old RM, Audiobox,
     CLAP): between- vs within-prompt variance.
Embeddings are cached in _private_cache/ (row order only, no ids) and never published.

Usage: python s7_prompt_data.py [--no-embed]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
B = STUDY.parents[1]
P = B.parent
sys.path.insert(0, str(HERE))
import s7_lib as L  # noqa: E402

DP = B / "data_private/instrumental"
CACHE = STUDY / "_private_cache"
RES = STUDY / "results"
CLAP_REPO, CLAP_REV = "laion/clap-htsat-unfused", "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"


def seed_for(*items):  # identical to code/splits10.py:seed_for
    return int(hashlib.sha256(':'.join(map(str, items)).encode()).hexdigest()[:8], 16) % (2**31 - 1)


def sha_ids(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def load_splits():
    pt = json.loads((DP / "policy_train_private.json").read_text(encoding="utf-8"))
    ge = json.loads((DP / "gradient_eval_private.json").read_text(encoding="utf-8"))
    dpt = json.loads((DP / "dec_policy_train.json").read_text(encoding="utf-8"))
    dge = json.loads((DP / "dec_gradient_eval.json").read_text(encoding="utf-8"))
    spl = json.loads((DP / "study10s_instrumental_splits_v1.json").read_text(encoding="utf-8"))
    train = [p for p in pt if not dpt["decisions"][p["example_id"]]["requires_voice"]]
    gi = [p for p in ge if not dge["decisions"][p["example_id"]]["requires_voice"]]
    gi = sorted(gi, key=lambda p: seed_for("weekend_validation", p["example_id"]))
    panel, screen = gi[:20], gi[20:]
    checks = {"train_instr": sha_ids([p["example_id"] for p in train]) == spl["sha256_ids"]["train_instr"],
              "dev_panel_instr": sha_ids([p["example_id"] for p in panel]) == spl["sha256_ids"]["dev_panel_instr"],
              "dev_screen_instr": sha_ids([p["example_id"] for p in screen]) == spl["sha256_ids"]["dev_screen_instr"]}
    stats = {}
    for name, d, rows in (("policy_train", dpt, pt), ("gradient_eval", dge, ge)):
        dec = d["decisions"]
        instr = [p for p in rows if not dec[p["example_id"]]["requires_voice"]]
        stats[name] = {"n": d["n"], "n_requires_voice": d["n_requires_voice"], "n_instrumental": d["n_instrumental"],
                       "frac_instrumental": d["n_instrumental"] / d["n"],
                       "n_with_negated_mention_all": d["n_with_negated_mention"],
                       "n_with_uncertain_mention_all": d["n_with_uncertain_mention"],
                       "n_with_hum_noise_all": d["n_with_hum_noise"],
                       "instrumental_with_negated_mention": int(sum(bool(dec[p["example_id"]]["negated"]) for p in instr)),
                       "instrumental_with_uncertain_mention": int(sum(bool(dec[p["example_id"]]["uncertain"])
                                                                      for p in instr)),
                       "filter_version": d["version"]}
    return train, panel, screen, checks, stats, spl


def length_stats(caps):
    w = np.array([len(c.split()) for c in caps], float)
    return {"n": int(len(w)), "words_mean": float(w.mean()), "words_sd": float(w.std(ddof=1)),
            "words_q": {q: float(np.quantile(w, q / 100)) for q in (5, 25, 50, 75, 95)}, "words_max": float(w.max())}


def clap_text_embed(caps, batch=64):
    import torch
    sys.path.insert(0, str(P / "gcca_experiment/src"))
    sys.path.insert(0, str(B / "eval"))
    from gcca.evaluation.clap import ClapScorer
    snap = None
    for cache in (B / "eval/weights/hf", Path.home() / ".cache/huggingface/hub"):
        p = cache / ("models--" + CLAP_REPO.replace("/", "--")) / "snapshots" / CLAP_REV
        if (p / "config.json").is_file():
            snap = p
            break
    if snap is None:
        raise FileNotFoundError("CLAP unfused snapshot not cached (no downloads allowed)")
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    sc = ClapScorer(str(snap), None, device="cpu")
    out = [sc.text(list(caps[i:i + batch])).numpy() for i in range(0, len(caps), batch)]
    return np.concatenate(out).astype(np.float32), str(snap.name)


def cluster_analysis(E_train, E_panel, E_screen, seed=0):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    out = {"k": {}}
    for k in (4, 6, 8, 10, 12, 16, 24):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(E_train)
        lab = km.labels_
        sizes = np.bincount(lab, minlength=k)
        sil = float(silhouette_score(E_train, lab, metric="cosine", sample_size=min(1335, len(E_train)),
                                     random_state=seed))
        lp, ls = km.predict(E_panel), km.predict(E_screen)
        tr_w = sizes / sizes.sum()
        dev = np.bincount(np.concatenate([lp, ls]), minlength=k) / (len(lp) + len(ls))
        out["k"][k] = {"silhouette_cosine": sil, "sizes_sorted_desc": sorted(map(int, sizes), reverse=True),
                       "effective_number": L.eff_num(tr_w), "max_share": float(tr_w.max()),
                       "dev100_tv_vs_train": L.tv(dev, tr_w), "dev100_clusters_empty": int((dev == 0).sum()),
                       "panel20_clusters_hit": int(len(set(lp.tolist())))}
    return out


def redundancy(E_train, E_panel, E_screen):
    S = E_train @ E_train.T
    np.fill_diagonal(S, -1)
    nn = S.max(1)
    Sd = np.concatenate([E_panel, E_screen]) @ E_train.T
    nnd = Sd.max(1)
    q = (5, 25, 50, 75, 95)
    off = S[np.triu_indices_from(S, 1)]
    return {"train_nn_cos_q": {x: float(np.quantile(nn, x / 100)) for x in q},
            "train_frac_nn_cos_ge_0.95": float((nn >= 0.95).mean()), "train_frac_nn_cos_ge_0.90": float((nn >= 0.90).mean()),
            "train_pairwise_cos_mean": float(off.mean()), "train_pairwise_cos_sd": float(off.std()),
            "dev100_to_train_nn_cos_q": {x: float(np.quantile(nnd, x / 100)) for x in q}}


def a0_baseline():
    """10 instrumental dev-panel prompts x 16 clips (A0, 10 s). Between/within-prompt variance and per-prompt spread."""
    rows = list(csv.DictReader(open(B / "results_private/A0_pool_eval/per_clip_instr10.csv", encoding="utf-8")))
    allrows = list(csv.DictReader(open(B / "results_private/A0_pool_eval/per_clip.csv", encoding="utf-8")))
    out = {}
    for tag, rr in (("instr10", rows), ("all20_incl_voice_prompts", allrows)):
        ids = sorted(set(r["example_id"] for r in rr))
        res = {"n_prompts": len(ids), "n_clips": len(rr)}
        for col in ("gen10_oldRM_mean", "ab_PQ", "ab_CE", "ab_CU", "ab_PC", "clap_laion_unfused", "muq_mulan"):
            groups = [np.array([float(r[col]) for r in rr if r["example_id"] == i and r[col] != ""]) for i in ids]
            groups = [g for g in groups if len(g) > 1]
            means = np.array([g.mean() for g in groups])
            sds = np.array([g.std(ddof=1) for g in groups])
            n_i = np.array([len(g) for g in groups])
            k = len(groups)
            grand = np.concatenate(groups).mean()
            msb = (n_i * (means - grand) ** 2).sum() / (k - 1)
            msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / (n_i.sum() - k)
            n0 = n_i.mean()
            icc = (msb - msw) / (msb + (n0 - 1) * msw)
            res[col] = {"icc1": float(icc), "between_prompt_sd": float(means.std(ddof=1)),
                        "within_prompt_sd_mean": float(sds.mean()), "within_prompt_sd_min": float(sds.min()),
                        "within_prompt_sd_max": float(sds.max()),
                        "prompt_means_sorted": [round(float(x), 4) for x in sorted(means)],
                        "prompt_sds_sorted": [round(float(x), 4) for x in sorted(sds)]}
        # per-prompt within-prompt Spearman(old RM, PQ) and (old RM, CLAP): prompt-level reliability proxy
        from scipy.stats import spearmanr
        rel = {}
        for other in ("ab_PQ", "ab_CE", "clap_laion_unfused"):
            vals = []
            for i in ids:
                g = [r for r in rr if r["example_id"] == i]
                a = [float(r["gen10_oldRM_mean"]) for r in g]
                b = [float(r[other]) for r in g]
                vals.append(float(spearmanr(a, b).statistic))
            rel[other] = {"per_prompt_rho_sorted": [round(v, 3) for v in sorted(vals)],
                          "mean": float(np.mean(vals)), "n_negative": int(sum(v < 0 for v in vals))}
        res["within_prompt_spearman_oldRM_vs"] = rel
        # does the old-RM within-prompt spread relate to the old-RM prompt mean (difficulty vs signal)?
        m = np.array(res["gen10_oldRM_mean"]["prompt_means_sorted"])
        g_m = [np.array([float(r["gen10_oldRM_mean"]) for r in rr if r["example_id"] == i]) for i in ids]
        res["spearman_prompt_mean_vs_sd_oldRM"] = float(spearmanr([g.mean() for g in g_m], [g.std(ddof=1) for g in g_m]).statistic)
        out[tag] = res
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-embed", action="store_true")
    a = ap.parse_args(argv)
    train, panel, screen, checks, cstats, spl = load_splits()
    if not all(checks.values()):
        raise SystemExit(f"split hash mismatch: {checks}")
    caps_t = [p["caption"] for p in train]
    caps_p = [p["caption"] for p in panel]
    caps_s = [p["caption"] for p in screen]
    res = {"label": "REAL DATA (prompt text); aggregates only; no ids or captions",
           "split_hash_checks": checks, "split_version": spl["version"], "classification": cstats,
           "split_counts": spl["counts"],
           "caption_length": {"train_instr": length_stats(caps_t), "dev100_instr": length_stats(caps_p + caps_s)},
           "taxonomy": {"train_instr": L.taxonomy_counts(caps_t), "dev100_instr": L.taxonomy_counts(caps_p + caps_s),
                        "dev_panel20_instr": L.taxonomy_counts(caps_p)},
           "taxonomy_definition_version": "s7_lib.TAXONOMY v1"}
    if not a.no_embed:
        f = CACHE / "clap_text_emb.npz"
        if f.is_file():
            z = np.load(f)
            E, snapname = z["E"], str(z["snap"])
        else:
            E, snapname = clap_text_embed(caps_t + caps_p + caps_s)
            CACHE.mkdir(exist_ok=True)
            np.savez_compressed(f, E=E, split=np.array([0] * len(caps_t) + [1] * len(caps_p) + [2] * len(caps_s)),
                                snap=snapname)
        Et, Ep, Es = E[:len(caps_t)], E[len(caps_t):len(caps_t) + len(caps_p)], E[len(caps_t) + len(caps_p):]
        res["embedding"] = {"model": f"{CLAP_REPO}@{snapname[:7]}", "dim": int(E.shape[1]), "device": "cpu",
                            "redundancy": redundancy(Et, Ep, Es), "clusters": cluster_analysis(Et, Ep, Es)}
        # taxonomy by cluster at k = 8 (aggregate fractions of the top 3 genre / instrument categories per cluster)
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=8, n_init=10, random_state=0).fit(Et)
        bycl = []
        for c in range(8):
            caps_c = [caps_t[i] for i in np.where(km.labels_ == c)[0]]
            tc = L.taxonomy_counts(caps_c)
            top = {fam: sorted(((v / len(caps_c), k) for k, v in tc["counts"][fam].items()), reverse=True)[:3]
                   for fam in ("genre", "instrument", "mood", "recording_quality")}
            bycl.append({"size": len(caps_c), "top": {f: [[k, round(v, 3)] for v, k in t] for f, t in top.items()}})
        res["embedding"]["k8_cluster_profiles_sorted_by_size"] = sorted(bycl, key=lambda d: -d["size"])
        np.save(CACHE / "k8_labels_train.npy", km.labels_)
    res["a0_baseline"] = a0_baseline()
    RES.mkdir(exist_ok=True)
    (RES / "s7_prompt_stats.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("split_hash_checks", "split_counts")}, indent=1))


if __name__ == "__main__":
    main()
