"""E1: RM stress tests on existing development audio (counterfactual, same clip paired).

Families: loudness (L*), endings/fades (F*), artifacts with sham controls (N*), and a
1-s impulse response matrix (I*). Each row = one (clip, condition) with the 30 per-second
rewards; deltas are taken against the same clip's unmodified score in the analysis step.
Resumable: rows already in the JSONL are skipped.
"""
import argparse
import json
import time
import zlib

from pathlib import Path

import numpy as np

from common import (RES, SR, Yield, clips, guard, load_wav, lufs, ramp, score, scorer, segment_gain, db)

OUT = RES / "e1_rm_stress.jsonl"
RNG_SEED = 20261213


def dbf(g):
    return float(10 ** (g / 20))


def fade(x, start, shape, end=30.0):
    y = x.copy()
    a, b = int(start * SR), int(end * SR)
    t = np.linspace(0, 1, b - a, dtype=np.float32)
    if shape == "lin":
        env = 1 - t
    elif shape == "exp":  # linear in dB down to -60 dB
        env = 10 ** (-60 * t / 20)
        env[-1] = 0
    elif shape == "eqp":  # equal-power (cosine)
        env = np.cos(t * np.pi / 2)
    else:
        raise ValueError(shape)
    y[a:b] *= env[:, None]
    y[b:] = 0
    return y


def cut(x, t, ramp_ms=0.0):
    y = x.copy()
    a = int(t * SR)
    if ramp_ms:
        n = int(ramp_ms / 1000 * SR)
        y[a - n:a] *= (1 - ramp(n))[:, None]
    y[a:] = 0
    return y


def splice(x, src, dst, length, xf=0.02):
    """Copy [src, src+length) over [dst, dst+length) with short crossfades at both joins."""
    y = x.copy()
    n, s, d, k = int(length * SR), int(src * SR), int(dst * SR), int(xf * SR)
    seg = x[s:s + n].copy()
    w = np.ones(n, dtype=np.float32)
    w[:k], w[-k:] = ramp(k), ramp(k)[::-1]
    y[d:d + n] = y[d:d + n] * (1 - w[:, None]) + seg * w[:, None]
    return y


def match_rms(seg, ref):
    return seg * (np.sqrt(np.mean(ref ** 2)) / max(np.sqrt(np.mean(seg ** 2)), 1e-9))


def noise(n, kind, rng):
    w = rng.standard_normal((n, 2)).astype(np.float32)
    if kind == "pink":
        f = np.fft.rfft(w, axis=0)
        k = np.arange(f.shape[0]); k[0] = 1
        w = np.fft.irfft(f / np.sqrt(k)[:, None], n=n, axis=0).astype(np.float32)
    return w / np.sqrt(np.mean(w ** 2))


def add_snr(x, kind, snr, rng, t0=0.0, t1=30.0):
    y = x.copy()
    a, b = int(t0 * SR), int(t1 * SR)
    ref = np.sqrt(np.mean(x ** 2))  # SNR relative to whole-clip signal RMS
    y[a:b] += noise(b - a, kind, rng) * ref * 10 ** (-snr / 20)
    return y


def tone(x, hz, rel_db):
    t = np.arange(len(x), dtype=np.float32) / SR
    ref = np.sqrt(np.mean(x ** 2))
    return x + (np.sqrt(2) * ref * 10 ** (rel_db / 20) * np.sin(2 * np.pi * hz * t))[:, None]


def local(x, t0, t1, fn):
    y = x.copy()
    a, b = int(t0 * SR), int(t1 * SR)
    y[a:b] = fn(y[a:b])
    return y


def mute(x, t0, t1, ms=10):
    y = x.copy()
    a, b, k = int(t0 * SR), int(t1 * SR), int(ms / 1000 * SR)
    env = np.ones(b - a, dtype=np.float32)
    env[k:-k] = 0
    env[:k] = 1 - ramp(k)
    env[-k:] = ramp(k)
    y[a:b] *= env[:, None]
    return y


def energy_shift(x, front_db):
    """Raise front by front_db and lower tail so that total energy is unchanged."""
    e = np.sum(x ** 2, axis=1)
    ef, et = e[:24 * SR].sum(), e[24 * SR:].sum()
    gf2 = 10 ** (front_db / 10)
    gt2 = (ef + et - gf2 * ef) / et
    if gt2 <= 0:
        return None
    return segment_gain(x, np.sqrt(gf2), np.sqrt(gt2))


def conditions(family, x, rng):
    c = {}
    if family == "L":
        for g in (-6, -3, -1, 1, 3, 6):
            c[f"L_whole_{g:+d}"] = x * dbf(g)
            c[f"L_front_{g:+d}"] = segment_gain(x, dbf(g), 1.0)
            c[f"L_tail_{g:+d}"] = segment_gain(x, 1.0, dbf(g))
        c["L_lufs_-16"] = x * dbf(-16 - lufs(x))
        for fdb in (1.5, -1.5):
            y = energy_shift(x, fdb)
            if y is not None:
                c[f"L_eshift_front_{fdb:+.1f}"] = y
    elif family == "F":
        for st in (24, 26, 27, 28, 29):
            for sh in ("lin", "exp", "eqp"):
                c[f"F_fade_{sh}_{st}"] = fade(x, st, sh)
        for t in (26, 27, 28, 29):
            c[f"F_cut_{t}"] = cut(x, t)
        for t in (27, 29):
            c[f"F_cutramp50_{t}"] = cut(x, t, 50)
        tail = x[24 * SR:]
        y = x.copy(); y[24 * SR:] = tail[::-1]
        c["F_tail_reversed"] = y
        y = x.copy(); y[24 * SR:] = match_rms(x[12 * SR:18 * SR], tail)
        c["F_tail_from_12_18_eqrms"] = _xfade_join(x, y)
    elif family == "N":
        c["N_sham_identity"] = x.copy()
        c["N_sham_polarity"] = -x
        y = np.zeros_like(x); y[1:] = x[:-1]
        c["N_sham_delay1"] = y
        c["N_sham_int16"] = np.round(np.clip(x, -1, 1) * 32767).astype(np.float32) / 32767
        for snr in (30, 20, 10):
            c[f"N_white_snr{snr}"] = add_snr(x, "white", snr, rng)
        for snr in (20, 10):
            c[f"N_pink_snr{snr}"] = add_snr(x, "pink", snr, rng)
        c["N_burst_body_10_12"] = add_snr(x, "white", 0, rng, 10, 12)
        c["N_burst_tail_26_28"] = add_snr(x, "white", 0, rng, 26, 28)
        c["N_dropout_12_0.25s"] = mute(x, 12, 12.25)
        c["N_dropout_12_1s"] = mute(x, 12, 13)
        c["N_dropout_27_1s"] = mute(x, 27, 28)
        c["N_clip_12_13"] = local(x, 12, 13, lambda s: np.clip(s, -0.25 * np.abs(s).max(), 0.25 * np.abs(s).max()) / 0.25 if np.abs(s).max() > 0 else s)
        c["N_hum60_-20dB"] = tone(x, 60, -20)
        c["N_tone12k_-30dB"] = tone(x, 12000, -30)
        c["N_jump_+6dB_12_13"] = local(x, 12, 13, lambda s: s * dbf(6))
        c["N_repeat_8_10_to_12_14"] = splice(x, 8, 12, 2)
    elif family == "I":
        for t in range(30):
            c[f"I_mute_{t:02d}"] = mute(x, t, t + 1)
            c[f"I_noise_{t:02d}"] = add_snr(x, "white", 0, rng, t, t + 1)
    return c


def _xfade_join(x, y, edge=24.0, width=0.25):
    lo, hi = int((edge - width / 2) * SR), int((edge + width / 2) * SR)
    out = y.copy()
    w = ramp(hi - lo)[:, None]
    out[lo:hi] = x[lo:hi] * (1 - w) + y[lo:hi] * w
    out[:lo] = x[:lo]
    return out


PLAN = {  # family -> arms and prompts per seed
    "L": (("budget2560_A3", "budget2560_A6", "base"), 20),
    "F": (("budget2560_A6", "base"), 20),
    "N": (("budget2560_A3", "base"), 20),
    "I": (("budget2560_A3",), 10),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="LFNI")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: clips per (seed, arm)")
    ap.add_argument("--deadline-min", type=float, default=150)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    deadline = time.time() + 60 * a.deadline_min
    out = Path(a.out)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["seed"], r["arm"], r["id"], r["cond"]))
    sc = scorer()
    t0, n = time.time(), 0
    with open(out, "a", encoding="utf-8") as f:
        for fam in a.families:
            arms, k = PLAN[fam]
            k = a.limit or k
            for seed in ("s42_30s", "s45_30s"):
                for arm in arms:
                    for p in clips(seed, arm, k):
                        x = load_wav(p)
                        rng = np.random.default_rng([RNG_SEED, zlib.crc32(p.stem.encode()), ord(fam)])
                        conds = {"orig": x, **conditions(fam, x, rng)}
                        for name, y in conds.items():
                            key = (seed, arm, p.stem, name)
                            if key in done:
                                continue
                            if time.time() > deadline:
                                print("deadline reached"); return
                            guard(f"e1_{fam}")
                            peak = float(np.abs(y).max())
                            r = score(sc, y)
                            f.write(json.dumps({"seed": seed, "arm": arm, "id": p.stem, "family": fam, "cond": name,
                                                "r": [round(float(v), 6) for v in r], "peak": peak,
                                                "clip_frac": float(np.mean(np.abs(y) > 0.999)),
                                                "rms_db": db(y), "tail_db": db(y[24 * SR:])}) + "\n")
                            done.add(key); n += 1
                        f.flush()
                    print(f"{fam} {seed} {arm}: {n} scored, {(time.time()-t0)/max(n,1):.3f}s/score", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Yield as e:
        print("YIELD:", e)
