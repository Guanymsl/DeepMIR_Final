"""Ten features that no earlier analysis of the P3E runs used (rules: NEW_FEATURES_PREREG.md).  numpy + scipy, CPU.
python features.py ROOT LIST.csv OUT.csv [PROCESSES]     LIST.csv: key,path (path relative to ROOT).  Resumes; refuses a clip that is not 48 kHz stereo."""
import csv, sys, wave
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks
F = ("loud_db", "dyn_db", "onset_rate", "pulse", "chroma_entropy", "chroma_change", "percussive", "flatness", "low_db", "width_db")
SR, NFFT, HOP, EPS = 48000, 2048, 512, 1e-10


def read(p):
    try:
        import soundfile as sf
        x, sr = sf.read(str(p), dtype="float64", always_2d=True)
    except ImportError:
        with wave.open(str(p)) as w:
            assert w.getsampwidth() == 2, "without soundfile only 16-bit wav"
            sr, x = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels()) / 32768
    assert sr == SR and x.shape[1] == 2, (p, sr, x.shape)
    return x


def stft(x, n, hop):
    k = 1 + (len(x) - n) // hop
    return np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, n)[::hop][:k] * np.hanning(n), axis=1)) ** 2     # [frame, bin] power


def features(x):
    m = x.mean(1); db = lambda v: 10 * np.log10(np.maximum(v, EPS))
    out = {"loud_db": db(np.mean(m ** 2))}                                                                                # clips are peak-normalised
    w, h = int(.4 * SR), int(.1 * SR)
    lev = db(np.array([np.mean(m[i:i + w] ** 2) for i in range(0, len(m) - w + 1, h)])); lev = np.maximum(lev, -80)
    out["dyn_db"] = np.percentile(lev, 95) - np.percentile(lev, 10)
    S = stft(m, NFFT, HOP); fr = np.fft.rfftfreq(NFFT, 1 / SR); fps = SR / HOP
    L = np.log1p(1e4 * S); flux = np.maximum(np.diff(L, axis=0), 0).mean(1)
    e = flux - median_filter(flux, int(.5 * fps) | 1, mode="nearest"); sd = flux.std()
    out["onset_rate"] = len(find_peaks(e, height=.5 * sd, distance=max(1, int(.07 * fps)))[0]) / (len(m) / SR) if sd > 0 else 0.
    c = flux - flux.mean(); ac = np.correlate(c, c, "full")[len(c) - 1:]
    out["pulse"] = float(ac[int(.25 * fps):int(1. * fps) + 1].max() / ac[0]) if ac[0] > 0 else 0.
    n2 = 8192; C = stft(m, n2, 4096); f2 = np.fft.rfftfreq(n2, 1 / SR); use = (f2 >= 110) & (f2 <= 4000)                  # pitch classes, 110 Hz to 4 kHz
    pc = np.round(12 * np.log2(f2[use] / 440)).astype(int) % 12; ch = np.array([np.sqrt(C[:, use][:, pc == k]).sum(1) for k in range(12)]).T
    t = ch.sum(0); p = t / t.sum() if t.sum() > 0 else np.full(12, 1 / 12)
    out["chroma_entropy"] = float(-(p * np.log(np.maximum(p, EPS))).sum() / np.log(12))
    u = ch / np.maximum(np.linalg.norm(ch, axis=1, keepdims=True), EPS); d = max(1, round(.5 * SR / 4096))
    out["chroma_change"] = float(1 - (u[d:] * u[:-d]).sum(1).mean())                                                       # half a second apart
    A = np.sqrt(S[:, fr <= 8000]); H, P = median_filter(A, (31, 1), mode="nearest"), median_filter(A, (1, 31), mode="nearest")
    out["percussive"] = float((S[:, fr <= 8000] * (P ** 2 / np.maximum(H ** 2 + P ** 2, EPS))).sum() / max(S[:, fr <= 8000].sum(), EPS))
    b = (fr >= 50) & (fr <= 16000); act = S.sum(1) >= 1e-6 * S.sum(1).max(); Q = S[act][:, b] + EPS
    out["flatness"] = float((np.log(Q).mean(1) - np.log(Q.mean(1))).mean())
    out["low_db"] = db(S[:, fr < 150].sum() / max(S.sum(), EPS))
    s = (x[:, 0] - x[:, 1]) / 2; out["width_db"] = max(db(np.mean(s ** 2) / max(np.mean(s ** 2) + np.mean(m ** 2), EPS)), -60.)
    return {k: float(out[k]) for k in F}


def one(a):
    root, r = a
    return {"key": r["key"], **{k: repr(v) for k, v in features(read(Path(root) / r["path"])).items()}}


if __name__ == "__main__":
    from multiprocessing import Pool
    root, lst, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]); n = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    rows = list(csv.DictReader(open(lst, newline=""))); done = {r["key"] for r in csv.DictReader(open(out, newline=""))} if out.is_file() else set()
    todo = [(root, r) for r in rows if r["key"] not in done]; new = not out.is_file()
    with open(out, "a", newline="") as f, Pool(n) as pool:
        w = csv.DictWriter(f, ("key", *F)); new and w.writeheader()
        for i, r in enumerate(pool.imap(one, todo), 1):
            w.writerow(r); f.flush()
            if i % 200 == 0: print(i, "/", len(todo), flush=True)
    print("done", len(done) + len(todo), "of", len(rows), flush=True)
