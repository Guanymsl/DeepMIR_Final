"""T2 (REAL panels): how the endings differ, from the 48 kHz PCM_16 WAVs. CPU only, numpy + librosa (installed in EV).

Per clip (x = float32 [2, N], 30 s):
  frame RMS     : 50 ms frames, power averaged over channels and samples (eval_extension_signal.frame_rms convention).
  body          : RMS level of [0, 24) s (dBFS, both channels). Envelope = frame dB - body dB, floored at -80 dB.
  last1_rel_db_body024 : level of [29, 30) s minus body(0-24).
  last1_rel_db_body525 : level of [29, 30) s minus level of [5, 25) s (the stored last1_rel_db definition; checked).
  decay_slope_db_s     : least-squares slope of the floored envelope over the 100 frames in [25, 30) s.
  last100_rel_db       : level of [29.9, 30) s minus body(0-24), floored at -80 dB ("abrupt-ending score").
  hard_cut             : 1 if last100_rel_db > -6 dB.
  last100_minus_last1_db : level of the last 100 ms minus level of the last 1 s (a fade inside the final second < 0).
  spectra       : mono mix, Hann 2048, hop 1024, frames whose centre lies in the region and whose RMS >= 1e-3;
                  centroid = sum(f |X|) / sum |X| over 0-24 kHz; flatness = geometric / arithmetic mean of power over
                  50 Hz - 16 kHz (eval_extension_signal definition); region value = median over frames.
                  centroid_d / flatness_d = last 3 s [27, 30) minus body [0, 24); flatness_db_d = the same in
                  10 log10 units (flatness values of these clips are ~1e-5 .. 1e-3, so the dB difference is the
                  readable one).
  onsets        : librosa.onset.onset_detect(y=mono, sr=48000, hop_length=512, units="time", backtrack=False),
                  default spectral-flux onset strength and peak picking. density = onsets / s in [25, 30) and in
                  [0, 24); onset_d = end - body.
  rm_24_29      : mean of the stored per-second RM vector r[24:30] (seconds 24..29) from the clip json.

  python ending.py compute   -> ./cache/s<seed>_<arm>.json
  python ending.py analyze   -> ./t2_results.json, ./t2_perclip.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lab_common as L  # noqa: E402

os.environ["NUMBA_CACHE_DIR"] = str(HERE / "numba_cache")

import numpy as np  # noqa: E402

CACHE = HERE / "cache"
EPS = 1e-12
FLOOR = -80.0
FR = int(0.05 * L.SR)


def wait_load(limit=14.0):
    while float(open("/proc/loadavg").read().split()[0]) > limit:
        print(f"{time.strftime('%H:%M:%S')} load above {limit}; waiting 60 s", flush=True)
        time.sleep(60)


def level_db(x, a, b):
    seg = x[:, int(round(a * L.SR)):int(round(b * L.SR))].astype(np.float64)
    return float(20 * np.log10(np.sqrt(np.square(seg).mean()) + EPS))


def clip_metrics(x, librosa):
    xd = x.astype(np.float64)
    k = xd.shape[1] // FR
    frms = np.sqrt(np.square(xd[:, :k * FR].reshape(2, k, FR)).mean((0, 2)))
    body = level_db(x, 0, 24)
    env = np.maximum(20 * np.log10(frms + EPS) - body, FLOOR)
    t = (np.arange(k) + .5) * .05
    sel = t >= 25
    slope = float(np.polyfit(t[sel], env[sel], 1)[0])
    last1 = level_db(x, 29, 30)
    last100 = level_db(x, 29.9, 30)
    m = {
        "body_db_0_24": body,
        "last1_rel_db_body024": last1 - body,
        "last1_rel_db_body525": last1 - level_db(x, 5, 25),
        "decay_slope_db_s": slope,
        "last100_rel_db": max(last100 - body, FLOOR),
        "hard_cut": float(last100 - body > -6),
        "last100_minus_last1_db": last100 - last1,
    }
    mono = xd.mean(0)
    n_fft, hop = 2048, 1024
    cnt = 1 + (mono.size - n_fft) // hop
    idx = np.arange(n_fft)[None] + hop * np.arange(cnt)[:, None]
    fr = mono[idx]
    spec = np.fft.rfft(fr * np.hanning(n_fft)[None], axis=1)
    mag, pw = np.abs(spec), np.square(np.abs(spec))
    freqs = np.fft.rfftfreq(n_fft, 1 / L.SR)
    times = (np.arange(cnt) * hop + n_fft / 2) / L.SR
    loud = np.sqrt(np.square(fr).mean(1)) >= 1e-3
    cen = (mag * freqs[None]).sum(1) / (mag.sum(1) + EPS)
    band = (freqs >= 50) & (freqs <= 16000)
    pb = pw[:, band] + EPS
    flat = np.exp(np.log(pb).mean(1)) / pb.mean(1)
    for nm, a, b in (("body", 0, 24), ("end3", 27, 30)):
        s = loud & (times >= a) & (times < b)
        m[f"centroid_hz_{nm}"] = float(np.median(cen[s])) if s.any() else float("nan")
        m[f"flatness_{nm}"] = float(np.median(flat[s])) if s.any() else float("nan")
        m[f"n_loud_frames_{nm}"] = int(s.sum())
    m["centroid_d_hz"] = m["centroid_hz_end3"] - m["centroid_hz_body"]
    m["flatness_d"] = m["flatness_end3"] - m["flatness_body"]
    m["flatness_db_d"] = float(10 * np.log10(m["flatness_end3"] + EPS) - 10 * np.log10(m["flatness_body"] + EPS))
    on = librosa.onset.onset_detect(y=mono.astype(np.float32), sr=L.SR, hop_length=512, units="time",
                                    backtrack=False)
    m["onset_rate_body"] = float(((on >= 0) & (on < 24)).sum() / 24)
    m["onset_rate_end5"] = float(((on >= 25) & (on <= 30)).sum() / 5)
    m["onset_d"] = m["onset_rate_end5"] - m["onset_rate_body"]
    return m, env


def compute():
    import librosa
    pidx = L.prompt_index()
    CACHE.mkdir(parents=True, exist_ok=True)
    for seed, arm in L.T2_ARMS:
        out = CACHE / f"s{seed}_{arm}.json"
        if out.exists():
            continue
        wait_load()
        stored = L.perclip_rows(seed, arm)
        rows, ta = [], time.time()
        for key, w, sc in L.clips(seed, arm):
            m, env = clip_metrics(L.load_wav(w), librosa)
            m.update(p=pidx[key[0]], stored_last1_rel_db=stored[key]["last1_rel_db"],
                     rm_24_29=float(np.mean(sc["r"][24:30])), rm_29=float(sc["r"][29]),
                     env=np.round(env, 2).tolist())
            rows.append(m)
        L.write_json(out, rows)
        print(f"{time.strftime('%H:%M:%S')} s{seed} {arm}: {len(rows)} clips in {time.time() - ta:.0f} s", flush=True)


METRICS = ("last1_rel_db_body024", "last1_rel_db_body525", "decay_slope_db_s", "last100_rel_db", "hard_cut",
           "last100_minus_last1_db", "centroid_d_hz", "flatness_d", "flatness_db_d", "centroid_hz_body", "centroid_hz_end3",
           "flatness_body", "flatness_end3", "onset_rate_body", "onset_rate_end5", "onset_d", "body_db_0_24",
           "rm_24_29")
CONTRASTS = {46: [("A3", "A0"), ("A6", "A0"), ("R0A3", "A0"), ("R0A6", "A0"), ("PDA6", "A0"), ("DMA6", "A0"),
                  ("A6", "A3"), ("R0A6", "A6")],
             42: [("A3", "A0"), ("A6", "A0"), ("DDPO", "A0"), ("A6", "A3")],
             43: [("A6", "A3")], 44: [("A6", "A3")]}


def rankdata(v):
    from scipy.stats import rankdata as rd
    return rd(v)


def corr_block(xs, ys, ps, name):
    """Pearson / Spearman pooled over clips, prompt-cluster bootstrap (B = 10000) for the CI."""
    xs, ys, ps = np.asarray(xs), np.asarray(ys), np.asarray(ps)
    ok = np.isfinite(xs) & np.isfinite(ys)
    xs, ys, ps = xs[ok], ys[ok], ps[ok]

    def pear(a, b):
        return float(np.corrcoef(a, b)[0, 1])

    def spear(a, b):
        return pear(rankdata(a), rankdata(b))
    up = np.unique(ps)
    groups = [np.nonzero(ps == u)[0] for u in up]
    out = {"n_clips": int(len(xs)), "n_prompts": int(len(up)),
           "sd_x": float(np.std(xs)), "sd_y": float(np.std(ys)), "n_distinct_x": int(len(np.unique(xs)))}
    if np.std(xs) == 0 or np.std(ys) == 0:
        out["note"] = "constant variable: correlation undefined"
        return out
    out["pearson"], out["spearman"] = pear(xs, ys), spear(xs, ys)
    blocks = [("pearson", pear, xs, ys), ("spearman", spear, xs, ys)]
    if max(len(g) for g in groups) > 1:   # within-prompt only when a prompt contributes several clips (pooled arms)
        xc, yc = xs.copy(), ys.copy()
        for g in groups:
            xc[g] -= xs[g].mean()
            yc[g] -= ys[g].mean()
        out["pearson_within_prompt"] = pear(xc, yc)
        blocks.append(("pearson_within_prompt", pear, xc, yc))
    for nm, f, a, b in blocks:
        rng = L.rng_for(f"{name}|{nm}")
        bs = []
        for _ in range(L.B):
            pick = rng.integers(0, len(groups), len(groups))
            ii = np.concatenate([groups[i] for i in pick])
            if np.std(a[ii]) == 0 or np.std(b[ii]) == 0:
                continue
            bs.append(f(a[ii], b[ii]))
        out[f"{nm}_ci95"] = [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))] if bs else [None, None]
        out[f"{nm}_n_boot_valid"] = len(bs)
    return out


def analyze():
    data, envs = {}, {}
    for seed, arm in L.T2_ARMS:
        rows = json.loads((CACHE / f"s{seed}_{arm}.json").read_text())
        data[(seed, arm)] = {r["p"]: r for r in rows}
        envs[f"s{seed}|{arm}"] = np.round(np.mean([r["env"] for r in rows], 0), 2).tolist()
    flat = [r for d in data.values() for r in d.values()]
    chk = np.array([r["last1_rel_db_body525"] - r["stored_last1_rel_db"] for r in flat])
    means, contrasts = {}, {}
    for (seed, arm), d in data.items():
        for k in METRICS:
            means[f"s{seed}|{arm}|{k}"] = L.boot([d[p][k] for p in sorted(d)], f"T2|mean|s{seed}|{arm}|{k}")
    for seed, pairs in CONTRASTS.items():
        for a, b in pairs:
            da, db = data[(seed, a)], data[(seed, b)]
            for k in METRICS:
                contrasts[f"s{seed}|{a}-{b}|{k}"] = L.paired({p: da[p][k] for p in da}, {p: db[p][k] for p in db},
                                                             f"T2|contrast|s{seed}|{a}-{b}|{k}")
    corr = {}
    arms46 = [a for s, a in L.T2_ARMS if s == 46]
    for target in ("rm_24_29", "rm_29"):
        xs = [data[(46, a)][p]["last100_rel_db"] for a in arms46 for p in sorted(data[(46, a)])]
        ys = [data[(46, a)][p][target] for a in arms46 for p in sorted(data[(46, a)])]
        ps = [p for a in arms46 for p in sorted(data[(46, a)])]
        corr[f"pooled_s46|last100_rel_db~{target}"] = corr_block(xs, ys, ps, f"T2|corr|pooled|{target}")
        for a in arms46:
            d = data[(46, a)]
            corr[f"s46|{a}|last100_rel_db~{target}"] = corr_block([d[p]["last100_rel_db"] for p in sorted(d)],
                                                                  [d[p][target] for p in sorted(d)], sorted(d),
                                                                  f"T2|corr|{a}|{target}")
    L.write_json(HERE / "t2_results.json", {
        "label": "REAL generated-music panels (24 development prompts per arm); CPU-only signal analysis of the WAVs",
        "bootstrap": {"B": L.B, "interval": "95% percentile", "unit": "prompt (paired on example id + generation seed)",
                      "rng": "numpy default_rng(int.from_bytes(sha256(name)[:8], 'little')), one per mean/contrast"},
        "check_last1_rel_db_vs_stored": {"max_abs": float(np.abs(chk).max()), "mean_abs": float(np.abs(chk).mean()),
                                         "n_clips": int(len(chk))},
        "means": means, "contrasts": contrasts, "correlations": corr,
        "mean_envelope_db_re_body_50ms": envs})
    L.write_json(HERE / "t2_perclip.json", {f"s{s}|{a}": [{k: v for k, v in r.items() if k != "env"}
                                                           for r in json.loads((CACHE / f"s{s}_{a}.json").read_text())]
                                            for s, a in L.T2_ARMS})
    print("analysis written", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compute", "analyze"])
    a = ap.parse_args()
    if a.cmd == "compute":
        compute()
    else:
        analyze()


if __name__ == "__main__":
    main()
