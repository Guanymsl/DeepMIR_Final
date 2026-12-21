#!/usr/bin/env python3
"""Pre-checks for SSM-based credit assignment on the existing 30 s eval clips (analysis only, no training).

Check 1  Does the reward vary inside a clip?  rm_ab / rm_dragon on sliding windows. Within-clip SD vs the
         between-seed SD that DDPO's per-prompt z-score sees; is the within-clip variation shared by the two
         RMs (signal) or not (noise); is it just loudness / silence; how much does a 0.5 s shift move it.
Check 2  What does the self-similarity matrix look like?  2 s windows, hop 1 s (T = 29), features CLAP,
         Audiobox (WavLM), MFCC, chroma; raw vs per-clip centred cosine. Anisotropy, entropy of the proposed
         W-hat (clamp >= 0, no diagonal, row-normalise; 1 = uniform), share of its mass near the diagonal,
         share of SSM variance explained by the lag alone.
Check 3  Does W-hat redistribute the within-clip advantage differently from uniform averaging (= standard
         DDPO), a distance kernel with the same entropy, and a degree-matched random graph?

Usage (GPU, from the project root; the four 30 s sets come from listen30_{base,B}.tar of artifacts-v1 and
listen30_{L120,K01}.tar of artifacts-v2, report.json from make_report.py):
  $PY scripts/ssm_check.py --sets base30 B30 L120_30 K01_30 --report-json report/report.json --out ssm_check
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as AF

B = (os.environ.get("DEEPMIR_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root (README: layout)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_report as mr  # noqa: E402
import scorers as S  # noqa: E402

GRIDS = {"w10": (10.0, 2.5, 0.0), "w5": (5.0, 2.5, 0.0), "w5s": (5.0, 2.5, 0.5), "w2": (2.0, 1.0, 0.0)}
ap = argparse.ArgumentParser()
ap.add_argument("--sets", nargs="+", default=["base30", "B30", "L120_30", "K01_30"])
ap.add_argument("--out", default=f"{B}/ssm_check")
ap.add_argument("--report-json", default=f"{B}/report_n3/report.json")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(0)
T0 = time.time()


def log(*x):
    print(f"[{time.time() - T0:7.1f}s]", *x, flush=True)


def corr(x, y):
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-12))


def cut(w, sr, win, hop, off):
    L, H, o = int(round(win * sr)), int(round(hop * sr)), int(round(off * sr))
    return [w[s:s + L] for s in range(o, len(w) - L + 1, H)]


def load_set(tag):
    out = []
    fs = sorted(glob.glob(f"{B}/runs/eval/{tag}/audio/*.wav")) or sorted(glob.glob(f"{B}/runs/eval/{tag}/audio/*.flac"))
    for f in fs:  # the Release ships the 30 s sets as lossless FLAC
        n = os.path.splitext(os.path.basename(f))[0]
        x, sr = sf.read(f, dtype="float32")
        out.append(((int(n[:4]), int(n.rsplit("_k", 1)[1])), S.to_mono(x), sr))
    return out


# ---------------- scoring ----------------
heads_info = json.load(open(a.report_json))["cross_rm_heads"]
DH = heads_info["rm_dragon"]["path"]
dk = torch.load(DH, map_location="cpu", weights_only=True)
mr_heads = {"rm_dragon": (dk["Z"].float(), dk["alpha"].float(), float(dk["config"]["gamma"]))}
sc = S.Scorers(device="cuda", dragon_head=DH)
log("scorers ready; dragon head", DH)


@torch.no_grad()
def score_windows(wins, sr, bs=64):
    """Same maths as Scorers.__call__ for clips <= 10 s (one CLAP chunk), plus the embeddings."""
    o = {k: [] for k in ("rm_ab", "rm_dragon", "rms_db", "silence_frac", "clap", "abemb")}
    for s in range(0, len(wins), bs):
        ws = wins[s:s + bs]
        scores, e_in, e_pen = sc.ab.embed(ws, sr)
        x = S.audiobox_features(scores, e_in, e_pen, sc.ab_feature).to(sc.device)
        o["rm_ab"].append(sc.ab_head(x).float().cpu().numpy().reshape(-1))
        o["abemb"].append(F.normalize(e_in.flatten(1), dim=-1).numpy().astype(np.float16))
        ch = [S.peak_norm(w if sr == S.CLAP_SR else AF.resample(torch.from_numpy(w), sr, S.CLAP_SR).numpy())
              for w in ws]
        emb = sc.clap.embed_windows(ch).to(sc.device)
        de = emb if sc.dragon is sc.clap else sc.dragon.embed_windows(ch).to(sc.device)
        o["rm_dragon"].append((S.mean_kernel(de[:, None], sc.dZ, sc.dgamma) @ sc.dalpha).cpu().numpy())
        o["clap"].append(emb.cpu().numpy().astype(np.float16))
        st = np.array([S.signal_stats(w, sr) for w in ws])
        o["rms_db"].append(st[:, 0])
        o["silence_frac"].append(st[:, 2])
    return {k: np.concatenate(v) for k, v in o.items()}


MFCC = {}


def mfcc_chroma(w, sr, starts, win):
    """Frame-level MFCC (c1..c19) and STFT chroma, pooled into the given windows."""
    x = torch.from_numpy(w).cuda()
    if sr not in MFCC:
        MFCC[sr] = torchaudio.transforms.MFCC(sample_rate=sr, n_mfcc=20, melkwargs={
            "n_fft": 2048, "hop_length": sr // 100, "n_mels": 64}).cuda()
    m = MFCC[sr](x)[1:].T.cpu().numpy()  # (frames, 19), 10 ms hop
    spec = torch.stft(x, 8192, hop_length=sr // 100, window=torch.hann_window(8192, device="cuda"),
                      return_complex=True).abs() ** 2  # (bins, frames)
    f = np.fft.rfftfreq(8192, 1 / sr)
    sel = (f >= 55) & (f <= 4200)
    pc = (np.round(12 * np.log2(f[sel] / 440.0)).astype(int) + 9) % 12  # C = 0
    P = torch.zeros(12, spec.shape[1], device="cuda").index_add_(0, torch.from_numpy(pc).cuda(),
                                                                 spec[torch.from_numpy(sel).cuda()])
    ch = P.T.cpu().numpy()
    fm, fc = [], []
    for s in starts:
        i0, i1 = int(s * 100), int((s + win) * 100)
        fm.append(m[i0:i1].mean(0))
        fc.append(np.sqrt(ch[i0:i1].sum(0)))
    return np.array(fm), np.array(fc)


# ---------------- sanity: full clips through the real Scorers, and score_windows vs Scorers ----------------
data, sanity = {}, {}
for tag in a.sets:
    clips = load_set(tag)
    sr = clips[0][2]
    assert all(c[2] == sr for c in clips)
    keys = [c[0] for c in clips]
    full = {"rm_ab": [], "rm_dragon": []}
    for s in range(0, len(clips), 8):
        r = sc([c[1] for c in clips[s:s + 8]], sr, ["music"] * len(clips[s:s + 8]))
        full["rm_ab"].append(r["rm_ab"])
        full["rm_dragon"].append(r["rm_dragon"])
    full = {k: np.concatenate(v) for k, v in full.items()}
    R = mr.load_gen(f"{B}/runs/eval/{tag}", mr_heads)
    ref_ab = np.array([R[k]["rm_ab"] for k in keys])
    ref_dr = np.array([R[k]["rm_dragon"] for k in keys])
    sanity[tag] = {"n_clips": len(keys), "sr": sr,
                   "rm_ab_maxabs": float(np.abs(full["rm_ab"] - ref_ab).max()), "rm_ab_corr": corr(full["rm_ab"], ref_ab),
                   "rm_dragon_maxabs": float(np.abs(full["rm_dragon"] - ref_dr).max()),
                   "rm_dragon_corr": corr(full["rm_dragon"], ref_dr)}
    if tag == a.sets[0]:
        ws = cut(clips[0][1], sr, *GRIDS["w5"])
        r1 = sc(ws, sr, ["music"] * len(ws))
        r2 = score_windows(ws, sr)
        sanity["score_windows_vs_Scorers"] = {k: float(np.abs(r1[k] - r2[k]).max()) for k in ("rm_ab", "rm_dragon")}
    log(tag, "sanity", sanity[tag])
    # windows
    D = {"keys": keys}
    for g, (win, hop, off) in GRIDS.items():
        acc = []
        for (_, w, _) in clips:
            acc.append(score_windows(cut(w, sr, win, hop, off), sr))
        Tn = {len(x["rm_ab"]) for x in acc}
        assert len(Tn) == 1, (g, Tn)
        D[g] = {k: np.stack([x[k] for x in acc]) for k in acc[0]}
        log(tag, g, "T =", Tn.pop())
    starts = np.arange(0, 30 - 2 + 1e-6, 1.0)[: D["w2"]["rm_ab"].shape[1]]
    mf, chm = zip(*[mfcc_chroma(w, sr, starts, 2.0) for (_, w, _) in clips])
    D["w2"]["mfcc"], D["w2"]["chroma"] = np.stack(mf), np.stack(chm)
    data[tag] = D
    np.savez_compressed(f"{a.out}/{tag}_windows.npz", keys=np.array(keys),
                        **{f"{g}__{k}": v for g in GRIDS for k, v in D[g].items()})
sanity["sanity_pass"] = bool(all(sanity[t]["rm_ab_corr"] > 0.999 and sanity[t]["rm_dragon_corr"] > 0.999 for t in a.sets)
                             and max(sanity["score_windows_vs_Scorers"].values()) < 1e-3)
log("sanity_pass", sanity["sanity_pass"])


# ---------------- check 1 ----------------
def dev(X):
    return X - X.mean(1, keepdims=True)


def boot_corr(x, y, reps=1000):
    n = len(x)
    bs = [corr(x[i], y[i]) for i in (rng.integers(0, n, n) for _ in range(reps))]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def partial(x, y, Z):
    Z = np.column_stack(Z)
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return corr(rx, ry)


def check1(D):
    out = {}
    keys = D["keys"]
    for g in ("w10", "w5", "w2"):
        X = D[g]
        Tn = X["rm_ab"].shape[1]
        lag_no = int(round(GRIDS[g][0] / GRIDS[g][1]))  # first non-overlapping lag
        o = {"T": Tn}
        for rm in ("rm_ab", "rm_dragon"):
            R = X[rm].astype(float)
            m, d = R.mean(1), dev(R)
            by = {}
            for (pi, _), v in zip(keys, m):
                by.setdefault(pi, []).append(v)
            pr = [v for v in by.values() if len(v) == 2]
            sd_seed = float(np.sqrt(np.mean([(u - v) ** 2 / 2 for u, v in pr])))
            sd_within = float(np.sqrt((d ** 2).sum() / (d.shape[0] * (Tn - 1))))
            rngm = float((R.max(1) - R.min(1)).mean())
            o[rm] = {"sd_within": sd_within, "sd_seed": sd_seed, "sd_clip": float(m.std(ddof=1)),
                     "within_over_seed": sd_within / sd_seed, "mean_range": rngm, "range_over_seed": rngm / sd_seed,
                     "ac_nonoverlap": corr(d[:, :-lag_no], d[:, lag_no:]) if Tn > lag_no else None}
        da, dd = dev(X["rm_ab"].astype(float)), dev(X["rm_dragon"].astype(float))
        dr, ds = dev(X["rms_db"].astype(float)), dev(X["silence_frac"].astype(float))
        o["corr_dev_ab_dragon"] = corr(da, dd)
        o["corr_dev_ab_dragon_ci"] = boot_corr(da, dd)
        o["corr_dev_ab_rms"], o["corr_dev_dragon_rms"] = corr(da, dr), corr(dd, dr)
        o["corr_dev_ab_sil"], o["corr_dev_dragon_sil"] = corr(da, ds), corr(dd, ds)
        o["pcorr_dev_ab_dragon_given_rms_sil"] = partial(da.ravel(), dd.ravel(), [dr.ravel(), ds.ravel()])
        out[g] = o
    # 0.5 s shift (w5 vs w5s, first common windows)
    n = min(D["w5"]["rm_ab"].shape[1], D["w5s"]["rm_ab"].shape[1])
    sh = {}
    for rm in ("rm_ab", "rm_dragon"):
        x, y = D["w5"][rm][:, :n].astype(float), D["w5s"][rm][:, :n].astype(float)
        jit = float(np.std(x - y) / np.sqrt(2))
        sh[rm] = {"shift_jitter_sd": jit, "jitter_over_within": jit / out["w5"][rm]["sd_within"],
                  "corr_dev_shift": corr(dev(x), dev(y))}
    out["shift_0p5s"] = sh
    return out


# ---------------- check 2 / 3 ----------------
def ssm(X, centre):
    X = X.astype(float)
    if centre:
        X = X - X.mean(0)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    return X @ X.T


def what(Sm):
    T = len(Sm)
    W = np.clip(Sm, 0, None) * (1 - np.eye(T))
    rs = W.sum(1, keepdims=True)
    return np.where(rs > 1e-8, W / np.maximum(rs, 1e-8), (1 - np.eye(T)) / (T - 1))


def entropy(Wh):
    T = len(Wh)
    P = Wh * (1 - np.eye(T))
    return float(np.mean(-(np.where(P > 0, P * np.log(np.maximum(P, 1e-30)), 0)).sum(1) / np.log(T - 1)))


def lag_r2(Sm):
    T = len(Sm)
    L = np.abs(np.subtract.outer(np.arange(T), np.arange(T)))
    off = L > 0
    v, l = Sm[off], L[off]
    mu = np.bincount(l, weights=v) / np.maximum(np.bincount(l), 1)
    return float(1 - ((v - mu[l]) ** 2).sum() / (((v - v.mean()) ** 2).sum() + 1e-12))


def check2(D):
    X = D["w2"]
    T = X["rm_ab"].shape[1]
    L = np.abs(np.subtract.outer(np.arange(T), np.arange(T)))
    near = (L > 0) & (L <= 2)
    out = {"T": T, "near_mass_uniform": float((near.sum(1) / (T - 1)).mean())}
    for feat in ("clap", "abemb", "mfcc", "chroma"):
        o = {}
        for var, cen in (("raw", False), ("cen", True)):
            offm, offp, H, nm, r2 = [], [], [], [], []
            for F_ in X[feat]:
                Sm = ssm(F_, cen)
                off = L > 0
                offm.append(Sm[off].mean()); offp.append((Sm[off] > 0).mean())
                Wh = what(Sm)
                H.append(entropy(Wh)); nm.append((Wh * near).sum(1).mean()); r2.append(lag_r2(Sm))
            o[var] = {"offdiag_cos_mean": float(np.mean(offm)), "offdiag_pos_frac": float(np.mean(offp)),
                      "what_entropy": float(np.mean(H)), "what_near_mass": float(np.mean(nm)),
                      "lag_r2": float(np.mean(r2))}
        out[feat] = o
    return out


def dist_kernel(T, ell):
    L = np.subtract.outer(np.arange(T), np.arange(T)).astype(float)
    K = np.exp(-L ** 2 / (2 * ell ** 2)) * (1 - np.eye(T))
    return K / K.sum(1, keepdims=True)


def perm_rows(Wh):
    T = len(Wh)
    R = np.zeros_like(Wh)
    for i in range(T):
        idx = np.array([j for j in range(T) if j != i])
        R[i, idx] = Wh[i, idx][rng.permutation(T - 1)]
    return R


def check3(D):
    out = {}
    for g in ("w5", "w2"):
        X = D[g]
        T = X["rm_ab"].shape[1]
        ells = np.geomspace(0.2, 60, 400)
        Hd = np.array([entropy(dist_kernel(T, e)) for e in ells])
        og = {"T": T, "uniform_gain": 1.0 / (T - 1)}
        for feat in ("clap", "abemb"):
            for var, cen in (("raw", False), ("cen", True)):
                Whs = [what(ssm(F_, cen)) for F_ in X[feat]]
                Hm = float(np.mean([entropy(w) for w in Whs]))
                ell = float(ells[np.argmin(np.abs(Hd - Hm))])
                Dk = dist_kernel(T, ell)
                o = {"what_entropy": Hm, "matched_ell_windows": ell}
                for rm in ("rm_ab", "rm_dragon"):
                    d = dev(X[rm].astype(float))
                    A = np.stack([w @ x for w, x in zip(Whs, d)])
                    Dd = d @ Dk.T
                    Rd = np.stack([perm_rows(w) @ x for w, x in zip(Whs, d)])
                    nd = np.linalg.norm(d)
                    o[rm] = {"gain_what": float(np.linalg.norm(A) / nd), "gain_dist": float(np.linalg.norm(Dd) / nd),
                             "gain_rand": float(np.linalg.norm(Rd) / nd),
                             "corr_what_dist": corr(A, Dd), "corr_what_rand": corr(A, Rd), "corr_what_local": corr(A, d)}
                og[f"{feat}_{var}"] = o
        out[g] = og
    return out


summary = {"sanity": sanity, "grids_sec": GRIDS, "sets": {}}
for tag in a.sets:
    summary["sets"][tag] = {"check1": check1(data[tag]), "check2": check2(data[tag]), "check3": check3(data[tag])}
    log(tag, "checks done")
json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1)

# short text view
L_ = [f"sanity_pass={sanity['sanity_pass']}  " + json.dumps(sanity)]
for tag, s in summary["sets"].items():
    c1 = s["check1"]
    for g in ("w10", "w5", "w2"):
        for rm in ("rm_ab", "rm_dragon"):
            q = c1[g][rm]
            L_.append(f"{tag} C1 {g} {rm}: within/seed={q['within_over_seed']:.2f} range/seed={q['range_over_seed']:.2f} "
                      f"ac_nonoverlap={q['ac_nonoverlap']}")
        L_.append(f"{tag} C1 {g}: corr(dev ab,dragon)={c1[g]['corr_dev_ab_dragon']:+.3f} {c1[g]['corr_dev_ab_dragon_ci']} "
                  f"partial|rms,sil={c1[g]['pcorr_dev_ab_dragon_given_rms_sil']:+.3f} ab~rms={c1[g]['corr_dev_ab_rms']:+.3f} "
                  f"dragon~rms={c1[g]['corr_dev_dragon_rms']:+.3f}")
    L_.append(f"{tag} C1 shift: " + json.dumps(c1["shift_0p5s"]))
    for feat, o in s["check2"].items():
        if isinstance(o, dict):
            L_.append(f"{tag} C2 {feat}: " + json.dumps(o))
    for g, og in s["check3"].items():
        for k, o in og.items():
            if isinstance(o, dict):
                L_.append(f"{tag} C3 {g} {k}: " + json.dumps(o))
open(f"{a.out}/summary.txt", "w").write("\n".join(L_) + "\n")
print("\n".join(L_))
log("wrote", a.out)
