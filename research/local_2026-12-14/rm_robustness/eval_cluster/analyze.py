"""Per-set aggregation (numpy only). Reads the per-clip files written by extract.py / audiobox.py and the sidecars.

  python analyze.py --set SETNAME            -> results/<set>.json (aggregate, no example_id / caption text)
                                                results/perclip/<set>.perclip.json (per clip, example_id; cluster only)
Statistics
  per-arm mean, prompt bootstrap 95% percentile CI (B = 10000, seed 20261214, prompts resampled with replacement)
  paired difference arm - A3 and arm - A0 (if the set has A0), clips matched on (example_id, generation_seed), same bootstrap
  FD (Frechet distance, eval_std/metrics.py definition: sample mean, np.cov ddof=1 of the pooled frames;
      tr sqrt(S1 S2) = sum sqrt(clip(eig, 0))) for vggish / mert / clap frames: arm vs A3, arm vs A0 (same set) and arm vs
      the MusicCaps reference (n = 24 prompts vs 322 clips; NOT standard FAD). Bootstrap B = 200 over prompts (paired:
      the same resampled prompts for both arms; reference fixed); 24 prompts per arm -> strongly biased, descriptive only.
  diversity: across-prompt mean pairwise cosine distance (1 - cos) of the clip embeddings (MuQ 'full' as local
      report.py; CLAP = mean of the three non-overlapping 10 s windows of the fadtk CLAP frames). Pairs i != j only in
      bootstrap (duplicates are not distinct prompts), as local diversity_ci.py. Difference vs A3 / A0: bootstrap CI and a
      paired label-swap permutation p (B = 10000). One clip per prompt per arm, so within-prompt diversity is not
      estimable here.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402

B_MEAN = 10000
B_FD = 200
AXES = ["CE", "CU", "PC", "PQ"]
SCALARS = ["MuQ_text_sim", "MuQ_text_sim_win_mean", "MuQ_text_sim_win0", "MuQ_text_sim_win1", "MuQ_text_sim_win2",
           "CE", "CU", "PC", "PQ", "last1_rel_db", "trailing_silence_s", "fade_cancel",
           "CLAP_center10s_music", "CLAP_windows3_music",
           "sidecar_R", "sidecar_CLAP_center10s", "sidecar_CLAP_windows", "sidecar_trailing_silent_seconds"]
FD_KINDS = {"vggish": "vggish", "mert": "mert_l12_sub10", "clap": "clap_fadtk"}
FD_NOTE = {"vggish": "fadtk vggish: torchvggish 16 kHz mono, 0.96 s frames, no PCA, final ReLU removed (128-d)",
           "mert": "fadtk MERT-v1-95M default layer 12, 75 Hz frames of the whole clip (24 kHz mono), every 10th frame kept (768-d)",
           "clap": "fadtk clap-laion-music: laion_clap HTSAT-base music_audioset_epoch_15_esc_90.14, 10 s windows at 1 s hop "
                   "from 0 s, zero-padded past the end (30 windows per 30 s clip; 10 per 10 s reference clip) (512-d)"}


def rd(p):
    return json.loads(p.read_text())


def collect(set_name):
    d = C.H / "outputs" / set_name
    rows = []
    for arm, w, sc in C.clips(d):
        g = lambda kind: C.emb_path(set_name, arm, w.stem, kind)  # noqa: E731
        sig, muq, clap, ab = rd(g("signal.json")), rd(g("muq.json")), rd(g("clap.json")), rd(g("audiobox.json"))
        for j in (sig, muq, clap, ab):
            if "example_id" in j and (j["example_id"] != sc["example_id"] or j["generation_seed"] != sc["generation_seed"]):
                raise RuntimeError("per-clip file does not match its sidecar")
        r = {"arm": arm, "example_id": sc["example_id"], "generation_seed": sc["generation_seed"],
             "caption_found": muq["caption_found"],
             "MuQ_text_sim": muq.get("sim_full", float("nan")),
             "MuQ_text_sim_win_mean": float(np.mean(muq["sim_win"])) if "sim_win" in muq else float("nan"),
             "last1_rel_db": sig["last1_rel_db"], "trailing_silence_s": sig["trailing_silence_s"],
             "fade_cancel": float(sig["last1_rel_db"] > -10),
             "CLAP_center10s_music": clap.get("CLAP_center10s_music", float("nan")),
             "CLAP_windows3_music": clap.get("CLAP_windows3_music", float("nan")),
             "sidecar_R": sc.get("R"), "sidecar_CLAP_center10s": sc.get("CLAP_center10s"),
             "sidecar_CLAP_windows": sc.get("CLAP_windows"),
             "sidecar_trailing_silent_seconds": sc.get("trailing_silent_seconds"),
             "signal_other": {k: sig[k] for k in ("body_db", "end_db", "last1_db", "fade_db", "silence_fraction",
                                                  "last_active_s", "rms", "peak", "clipping_ratio")}}
        for i in range(3):
            r[f"MuQ_text_sim_win{i}"] = muq["sim_win"][i] if "sim_win" in muq else float("nan")
        r.update({ax: v for ax, v in zip(AXES, ab["scores_CE_CU_PC_PQ"])})
        r["emb"] = {k: str(g(f"{k}.npy").relative_to(C.RES)) for k in
                    ("muq_full", "muq_win", "clap_fadtk", "mert_l12_sub10", "vggish")}
        rows.append(r)
    return rows


def boot_mean(x, B=B_MEAN):
    x = np.asarray(x, np.float64)
    if not np.isfinite(x).all() or len(x) == 0:
        return {"mean": float("nan"), "ci95": [float("nan")] * 2, "n": int(len(x)), "note": "missing values"}
    rng = np.random.default_rng(C.BOOT_SEED)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return {"mean": float(x.mean()), "ci95": [float(np.quantile(m, .025)), float(np.quantile(m, .975))], "n": int(len(x))}


def frechet(mu1, s1, mu2, s2):
    """eval_std/metrics.py definition."""
    diff = mu1 - mu2
    ev = np.linalg.eigvals(s1 @ s2)
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2 * np.sqrt(np.clip(ev.real, 0, None)).sum())


class Suff:
    """Per-clip frame sufficient statistics -> pooled mean / covariance of any multiset of clips."""

    def __init__(self, frames):
        self.n = np.array([len(f) for f in frames], np.float64)
        self.s = np.stack([f.sum(0) for f in frames])
        self.xx = np.stack([f.T @ f for f in frames])

    def stats(self, idx):
        n, s = self.n[idx].sum(), self.s[idx].sum(0)
        xx = np.tensordot(np.bincount(idx, minlength=len(self.n)).astype(np.float64), self.xx, 1)
        mu = s / n
        return mu, (xx - n * np.outer(mu, mu)) / (n - 1)


def fd_block(suffs, arms, refs, ref_stats, B=B_FD):
    out = {}
    n = len(next(iter(suffs.values())).n)
    full = np.arange(n)
    rng = np.random.default_rng(C.BOOT_SEED)
    boots = [rng.integers(0, n, n) for _ in range(B)]
    st_full = {a: suffs[a].stats(full) for a in arms}
    for a in arms:
        for r in refs + (["musiccaps"] if ref_stats is not None else []):
            if r == a:
                continue
            if f"{r}_vs_{a}" in out:     # FD is symmetric and the paired bootstrap indices are shared
                out[f"{a}_vs_{r}"] = {"same_as": f"{r}_vs_{a}"}
                continue
            if r == "musiccaps":
                rs = (ref_stats["mu"], ref_stats["cov"])
                obs = frechet(*st_full[a], *rs)
                bs = [frechet(*suffs[a].stats(i), *rs) for i in boots]
                tag = f"{a}_vs_musiccaps"
            else:
                obs = frechet(*st_full[a], *st_full[r])
                bs = [frechet(*suffs[a].stats(i), *suffs[r].stats(i)) for i in boots]
                tag = f"{a}_vs_{r}"
            bs = np.array(bs)
            out[tag] = {"fd": obs, "boot_mean": float(bs.mean()), "boot_ci95": [float(np.quantile(bs, .025)),
                                                                                  float(np.quantile(bs, .975))]}
    return out


def div(E, idx):
    X = E[idx] / np.linalg.norm(E[idx], axis=1, keepdims=True)
    S = X @ X.T
    same = idx[:, None] == idx[None, :]
    return float((1 - S)[~same].mean()) if (~same).any() else float("nan")


def diversity_block(embs, arms, refs, B=B_MEAN):
    out = {}
    n = len(next(iter(embs.values())))
    full = np.arange(n)
    rng = np.random.default_rng(C.BOOT_SEED)
    boots = rng.integers(0, n, (B, n))
    for a in arms:
        v = [div(embs[a], i) for i in boots]
        out[a] = {"div": div(embs[a], full), "boot_ci95": [float(np.quantile(v, .025)), float(np.quantile(v, .975))],
                  "n_prompts": n}
    for a in arms:
        for r in refs:
            if r == a:
                continue
            Ea, Er = embs[a], embs[r]
            obs = div(Ea, full) - div(Er, full)
            bs = np.array([div(Ea, i) - div(Er, i) for i in boots])
            prng = np.random.default_rng(C.BOOT_SEED + 1)
            perm = []
            for _ in range(B):
                sw = prng.random(n) < .5
                X, Y = np.where(sw[:, None], Er, Ea), np.where(sw[:, None], Ea, Er)
                perm.append(div(X, full) - div(Y, full))
            perm = np.abs(np.array(perm))
            out[f"{a}_minus_{r}"] = {"diff": obs, "boot_ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                                     "perm_p_two_sided": float((1 + (perm >= abs(obs) - 1e-15).sum()) / (1 + B))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    a = ap.parse_args()
    log = C.log_to("analyze.log")
    t0 = time.time()
    rows = collect(a.set)
    arms = sorted({r["arm"] for r in rows})
    refs = [x for x in ("A3", "A0") if x in arms]
    key = lambda r: (r["example_id"], r["generation_seed"])  # noqa: E731
    by = {arm: {key(r): r for r in rows if r["arm"] == arm} for arm in arms}
    common_keys = sorted(set.intersection(*[set(v) for v in by.values()]))
    if len(common_keys) < 2:
        raise RuntimeError("arms share fewer than 2 (example_id, generation_seed) pairs; cannot pair this set")
    # prompt order is the same for every arm (sorted keys), so index i is the same prompt in every arm
    res = {"set": a.set, "arms": arms, "n_clips_per_arm": {k: len(v) for k, v in by.items()},
           "n_matched_prompts": len(common_keys), "paired_on": "example_id + generation_seed",
           "fd_references": refs + ["musiccaps"], "A0_present": "A0" in arms,
           "captions_found": int(sum(r["caption_found"] for r in rows)), "n_clips": len(rows),
           "bootstrap": {"B_mean": B_MEAN, "B_fd": B_FD, "seed": C.BOOT_SEED, "unit": "prompt"},
           "definitions": {
               "MuQ_text_sim": "MuQ-MuLan-large cosine(caption, whole-clip audio embedding) = local muq sim_full",
               "MuQ_text_sim_win*": "cosine(caption, 10 s window embedding), windows 0-10/10-20/20-30 s = local sim_win",
               "CE/CU/PC/PQ": "Audiobox Aesthetics, local eval_std Audiobox definition",
               "last1_rel_db": "eval_extension_signal: last1_db - body_db, body = [5, 25) s RMS level (dBFS)",
               "trailing_silence_s": "eval_extension_signal: final run of 50 ms frames with RMS < 1e-3, seconds",
               "fade_cancel": "1 if last1_rel_db > -10 dB else 0 (no audible fade-out in the last second)",
               "CLAP_center10s_music": "laion_clap music model cosine(caption, [10 s, 20 s) window); NOT the sidecar model",
               "sidecar_*": "copied from the panel sidecars (sidecar CLAP = laion/clap-htsat-unfused via transformers)"},
           "per_arm": {}, "paired": {}}
    if not all(np.isfinite(r["MuQ_text_sim"]) for r in rows):
        res["warning"] = "some clips have no caption in gradient_eval.json; their MuQ text similarity is NaN"
    for arm in arms:
        res["per_arm"][arm] = {m: boot_mean([by[arm][k][m] for k in common_keys]) for m in SCALARS}
    for arm in arms:
        for r in refs:
            if r == arm:
                continue
            res["paired"][f"{arm}_minus_{r}"] = {m: boot_mean([by[arm][k][m] - by[r][k][m] for k in common_keys])
                                                 for m in SCALARS}
    # FD
    ref_dir = C.RES / "ref_musiccaps"
    res["fd"] = {"note": "descriptive only: 24 prompts per arm (n = 24 / 322 vs MusicCaps); FD is biased upward at this n "
                         "and the musiccaps reference is NOT standard FAD (different durations / prompts)",
                 "embedding_time_handling": FD_NOTE, "musiccaps_reference_available": (ref_dir / "DONE").exists()}
    for kind, fname in FD_KINDS.items():
        frames = {arm: [np.load(C.RES / by[arm][k]["emb"][fname]).astype(np.float64) for k in common_keys] for arm in arms}
        suffs = {arm: Suff(frames[arm]) for arm in arms}
        rstats = np.load(ref_dir / f"{kind}.npz") if (ref_dir / "DONE").exists() else None
        blk = fd_block(suffs, arms, refs, rstats)
        blk["frames_per_arm"] = {arm: int(suffs[arm].n.sum()) for arm in arms}
        blk["dim"] = int(frames[arms[0]][0].shape[1])
        if rstats is not None:
            blk["musiccaps_frames"] = int(rstats["n_frames"])
            blk["musiccaps_clips"] = int(rstats["n_clips"])
        res["fd"][kind] = blk
    # diversity
    E_muq = {arm: np.stack([np.load(C.RES / by[arm][k]["emb"]["muq_full"]) for k in common_keys]).astype(np.float64)
             for arm in arms}
    E_clap = {arm: np.stack([np.load(C.RES / by[arm][k]["emb"]["clap_fadtk"])[[0, 10, 20]].mean(0) for k in common_keys])
              .astype(np.float64) for arm in arms}
    res["diversity"] = {"definition": "across-prompt mean pairwise cosine distance (1 - cos); one clip per prompt per arm, "
                                      "so within-prompt diversity cannot be computed",
                        "MuQ": diversity_block(E_muq, arms, refs), "CLAP": diversity_block(E_clap, arms, refs)}
    res["complete"] = True
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["written"] = time.strftime("%F %T")
    txt = json.dumps(res)
    if any(k[0] in txt for k in common_keys):
        raise RuntimeError("aggregate output would contain an example id")
    C.write_json(C.RES / f"{a.set}.json", res)
    C.write_json(C.RES / "perclip" / f"{a.set}.perclip.json", {"set": a.set, "rows": rows})
    log(f"{a.set}: analysis written in {time.time() - t0:.0f} s (musiccaps ref: {res['fd']['musiccaps_reference_available']})")


if __name__ == "__main__":
    main()
