"""R1: targeted, energy-controlled ending transforms scored by the RM (GPU), on two folds.

Calibration fold = the overnight regen clips (s42/s45 base, A3, A6; first 20 prompts per seed x arm,
the same prompts E1 used; these clips were already used to choose the 24-s cut).
Validation fold = Codex's 216 milestone clips (new prompts from the training-time validation pool;
never used to choose any cut-off or weight).
Conditions separate how a clip ends from how much energy is left:
  orig
  fade24, fade27            natural-like linear fade to silence (music intact, energy decays)
  cut27                     abrupt truncation, silence 27-30
  cutramp500_27             0.5-s fade at 27 then silence (quick deliberate ending)
  end24_fade1s              song ends at 24 (1-s fade), 5 s of silence (long trailing silence)
  fill_pink_27              cut at 27, pink noise at the original 27-30 RMS (energy kept, no music)
  fill_hum_27               cut at 27, 60-Hz hum + harmonics at the original RMS (tonal, no music)
  fill_cont_27              cut at 27, the clip's own 21-24 s music, crossfaded, RMS-matched (music continues)
  white_snr20               whole-clip white noise at 20 dB SNR (generic degradation)
Output: results/r1_rm_transforms.jsonl (resumable).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c2 import C, RES, SR, Yield, finish, guard, load_wav, registry  # noqa: E402

sys.path.insert(0, str(Path(C.__file__).resolve().parent))
import e1_rm_stress as E  # noqa: E402  (fade, cut, noise, add_snr, match_rms, ramp)

OUT = RES / "r1_rm_transforms.jsonl"
CONDS = ("orig", "fade24", "fade27", "cut27", "cutramp500_27", "end24_fade1s", "fill_pink_27",
         "fill_hum_27", "fill_cont_27", "white_snr20")


def xfade_insert(x, seg, t, xf=0.05):
    y = x.copy()
    a, k = int(t * SR), int(xf * SR)
    y[a:] = 0
    y[a:a + len(seg)] = seg
    w = E.ramp(k)[:, None]
    y[a:a + k] = x[a:a + k] * (1 - w) + seg[:k] * w
    return y


def hum(n, rng):
    t = np.arange(n, dtype=np.float32) / SR
    h = sum(np.sin(2 * np.pi * 60 * k * t + rng.uniform(0, 6.28)) / k for k in (1, 2, 3, 4))
    return np.stack([h, h], 1).astype(np.float32)


def transform(x, cond, rng):
    a27 = 27 * SR
    ref = x[a27:]
    if cond == "orig":
        return x
    if cond == "fade24":
        return E.fade(x, 24, "lin")
    if cond == "fade27":
        return E.fade(x, 27, "lin")
    if cond == "cut27":
        return E.cut(x, 27)
    if cond == "cutramp500_27":
        return E.cut(x, 27, 500)
    if cond == "end24_fade1s":
        return E.fade(x, 23, "lin", end=24.0)
    if cond == "fill_pink_27":
        return xfade_insert(x, E.match_rms(E.noise(len(ref), "pink", rng), ref), 27)
    if cond == "fill_hum_27":
        return xfade_insert(x, E.match_rms(hum(len(ref), rng), ref), 27)
    if cond == "fill_cont_27":
        return xfade_insert(x, E.match_rms(x[21 * SR:24 * SR].copy(), ref), 27)
    if cond == "white_snr20":
        return E.add_snr(x, "white", 20, rng)
    raise ValueError(cond)


def rms_db(s):
    return float(20 * np.log10(max(np.sqrt(np.mean(s.astype(np.float64) ** 2)), 1e-9)))


def plan():
    reg = registry()
    out, cnt = [], {}
    for r in reg:
        if r["set"] == "regen2560":
            if r["arm"] not in ("base", "A3", "A6"):
                continue
            k = (r["seed"], r["arm"])
            cnt[k] = cnt.get(k, 0) + 1
            if cnt[k] > 20:
                continue
            out.append(("calib", r))
        else:
            out.append(("valid", r))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    jobs = plan()[: a.limit or None]
    done = set()
    if OUT.exists():
        done = {(d["set"], d["seed"], d["arm"], d["id"], d["cond"]) for d in map(json.loads, OUT.read_text(encoding="utf-8").splitlines())}
    sc = C.scorer()
    n = 0
    with open(OUT, "a", encoding="utf-8") as f:
        for fold, r in jobs:
            x = load_wav(r["path"])
            rng = np.random.default_rng(abs(hash(r["id"])) % 2**32)
            for cond in CONDS:
                key = (r["set"], r["seed"], r["arm"], r["id"], cond)
                if key in done:
                    continue
                guard("r1_rm")
                y = transform(x, cond, rng)
                rr = C.score(sc, np.ascontiguousarray(y))
                f.write(json.dumps({"fold": fold, "set": r["set"], "seed": r["seed"], "arm": r["arm"], "id": r["id"], "cond": cond,
                                    "r": [round(float(v), 5) for v in rr], "body_db": rms_db(y[:24 * SR]), "tail_db": rms_db(y[24 * SR:]),
                                    "end_db": rms_db(y[27 * SR:])}) + "\n")
                n += 1
            f.flush()
    print(f"done {n} new evaluations", flush=True)
    finish(f"{n}")


if __name__ == "__main__":
    try:
        main()
    except Yield as e:
        print("YIELD:", e)
        raise SystemExit(75)
