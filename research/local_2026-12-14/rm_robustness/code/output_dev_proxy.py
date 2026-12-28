"""Output-level per-second deviation from the untrained model (A0): a CPU proxy for the temporal distribution of reference
deviation (REAL audio; runs where the panel audio is; writes numbers only, never audio).
For each arm X and prompt i (paired with A0 by file stem; generation seeds must match when the sidecars record them):
  E_X(f, b) = 10 log10(band power + floor) on a 64-band log-spaced filterbank (40 Hz - 16 kHz) of the mono mix,
              STFT n_fft 2048, hop 480 (100 frames / s at 48 kHz), Hann window;
  d_X,i(t)  = mean over the 100 frames of second t and the 64 bands of (E_X - E_A0)^2, t = 0..29.
Arm profile d_X(t) = mean over prompts.  Metrics on the profile: G = mean_t d(t); T5 = share of the last 5 s;
Hn, S_pr as in temporal_profile.metrics.  Prompt bootstrap (B = 10000, seed 20261214) for T5, G and, when arms A3 and A6
are present, r_X = (T5_X - T5_A3) / (T5_A6 - T5_A3) and the A6 - A3 tail-share difference.
Primary floor 1e-6 (-60 dB re full scale); sensitivity floor 1e-9.
usage: python output_dev_proxy.py OUT.json REF_DIR LABEL=DIR [LABEL=DIR ...]"""
import json, math, sys, wave
from pathlib import Path
import numpy as np

SR, NFFT, HOP, NB, T = 48000, 2048, 480, 64, 30
FLOORS = {"primary": 1e-6, "sensitivity": 1e-9}
B, SEED = 10000, 20261214


def load(path):
    w = wave.open(str(path))
    if (w.getframerate(), w.getsampwidth()) != (SR, 2):
        raise SystemExit(f"{path.name}: unexpected format")
    x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
    return x.reshape(-1, w.getnchannels()).mean(1)


def bands():
    f = np.fft.rfftfreq(NFFT, 1 / SR)
    edges = np.geomspace(40.0, 16000.0, NB + 1)
    M = np.zeros((NB, len(f)))
    for b in range(NB):
        M[b, (f >= edges[b]) & (f < edges[b + 1])] = 1.0
    M[M.sum(1) == 0, np.argmin(np.abs(f[None, :] - edges[:-1, None]), 1)[M.sum(1) == 0]] = 1.0  # narrow low bands
    return M / M.sum(1, keepdims=True)


MB = bands()
WIN = np.hanning(NFFT)


def band_power(x):
    n = T * SR
    x = np.pad(x[:n], (0, max(0, n - len(x))))
    x = np.pad(x, (NFFT // 2, NFFT // 2))
    nfr = T * SR // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(nfr)[:, None]
    S = np.abs(np.fft.rfft(x[idx] * WIN, axis=1)) ** 2 / (WIN ** 2).sum()
    return S @ MB.T  # (frames, bands)


def per_second(px, p0, floor):
    e = (10 * np.log10(px + floor) - 10 * np.log10(p0 + floor)) ** 2
    return e.reshape(T, -1, NB).mean((1, 2))


def gen_seed(wav):
    j = wav.with_suffix(".json")
    if not j.exists():
        return None
    d = json.loads(j.read_text())
    for k in ("generation_seed", "seed", "gen_seed"):
        if k in d:
            return d[k]
    return None


def metrics(p):
    p = np.asarray(p, float); s = p / p.sum()
    h = -(s * np.log(s)).sum()
    return {"G": float(p.mean()), "T5": float(s[25:].sum()), "Hn": float(h / math.log(T)), "S_pr": float(1 / (s ** 2).sum())}


def main(out, ref_dir, arms):
    ref = {w.stem: w for w in sorted(Path(ref_dir).glob("*.wav"))}
    P0 = {k: band_power(load(w)) for k, w in ref.items()}
    res = {"scope": "REAL output-level proxy (not the fixed-state velocity deviation)", "n_ref": len(ref), "arms": {}}
    D = {}
    for spec in arms:
        lab, d = spec.split("=", 1)
        W = {w.stem: w for w in sorted(Path(d).glob("*.wav"))}
        if set(W) != set(ref):
            raise SystemExit(f"{lab}: prompt set differs from the reference ({len(W)} vs {len(ref)})")
        seeds = [(gen_seed(W[k]), gen_seed(ref[k])) for k in sorted(W)]
        known = [a == b for a, b in seeds if a is not None and b is not None]
        if known and not all(known):
            raise SystemExit(f"{lab}: generation seeds differ from the reference")
        ident = sum(W[k].read_bytes() == ref[k].read_bytes() for k in W)
        PX = {k: band_power(load(W[k])) for k in sorted(W)}
        D[lab] = {f: np.array([per_second(PX[k], P0[k], fl) for k in sorted(W)]) for f, fl in FLOORS.items()}
        res["arms"][lab] = {"n": len(W), "seed_check": f"{sum(known)} of {len(W)} sidecar pairs equal" if known else "no sidecar seeds",
                            "byte_identical_to_ref": ident}
    rng = np.random.default_rng(SEED)
    n = len(ref); I = rng.integers(0, n, (B, n))
    for f in FLOORS:
        for lab, X in D.items():
            prof = X[f].mean(0)
            boot = np.array([metrics(X[f][i].mean(0))["T5"] for i in I])
            res["arms"][lab][f] = {"profile": prof.tolist(), **metrics(prof), "T5_ci95": np.percentile(boot, [2.5, 97.5]).tolist()}
        if {"A3", "A6"} <= set(D):
            t = lambda lab, i: metrics(D[lab][f][i].mean(0))["T5"]
            d63 = np.array([t("A6", i) - t("A3", i) for i in I])
            res[f"A6_minus_A3_T5_{f}"] = {"mean": float(metrics(D["A6"][f].mean(0))["T5"] - metrics(D["A3"][f].mean(0))["T5"]),
                                          "ci95": np.percentile(d63, [2.5, 97.5]).tolist()}
            for lab in D:
                if lab in ("A3", "A6"):
                    continue
                rb = np.array([(t(lab, i) - t("A3", i)) / (t("A6", i) - t("A3", i)) for i in I])
                full = lambda l: metrics(D[l][f].mean(0))["T5"]
                res["arms"][lab][f]["r"] = {"mean": float((full(lab) - full("A3")) / (full("A6") - full("A3"))),
                                            "ci95": np.percentile(rb, [2.5, 97.5]).tolist()}
    Path(out).write_text(json.dumps(res, indent=1))
    for lab, e in res["arms"].items():
        p = e["primary"]
        print(lab, e["seed_check"], "ident", e["byte_identical_to_ref"], "G %.3g T5 %.3f [%.3f, %.3f]" % (p["G"], p["T5"], *p["T5_ci95"]),
              ("r %.3f [%.3f, %.3f]" % (p["r"]["mean"], *p["r"]["ci95"])) if "r" in p else "")
    for f in FLOORS:
        k = f"A6_minus_A3_T5_{f}"
        if k in res:
            print(k, round(res[k]["mean"], 3), [round(c, 3) for c in res[k]["ci95"]])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
