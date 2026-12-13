"""Tail analysis of the regenerated 2560-sample audio on the laptop (signals on CPU, RM on the RTX 4050).

  python scripts/laptop_tail_analysis.py --regen <dir with s42_30s/<label>/*.wav> --gcca <src> --rm <rm_head.pt> --out <json>

Per clip and label: per-second RMS (dBFS), last voiced time (50 ms frames >= -40 dBFS), trailing digital silence
(50 ms frames < -60 dBFS counted from the end), tail fade slope (dB/s, linear fit of per-second RMS over 24-29 s),
spectral flatness and >8 kHz energy share in body (0-23 s) and tail (24-29 s), clipping share (|x| >= 0.999),
AIME RM per second on the laptop (reproduction vs the regen record), crop-to-24-s re-score.
Matched pairs are formed by example_id within a seed; a label missing for a seed is skipped, never substituted.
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


def frames_db(x, sr, hop_s=0.05):
    h = int(hop_s * sr)
    n = len(x) // h
    f = x[:n * h].reshape(n, h)
    return 20 * np.log10(np.sqrt((f ** 2).mean(1)) + 1e-12)


def spectral(x, sr):
    n = 2048
    if len(x) < n:
        return np.nan, np.nan
    hop = 1024
    idx = np.arange(0, len(x) - n, hop)
    win = np.hanning(n)
    S = np.abs(np.fft.rfft(np.stack([x[i:i + n] * win for i in idx]), axis=1)) ** 2 + 1e-12
    flat = np.exp(np.log(S).mean(1)) / S.mean(1)
    freqs = np.fft.rfftfreq(n, 1 / sr)
    hf = S[:, freqs >= 8000].sum(1) / S.sum(1)
    return float(np.median(flat)), float(np.median(hf))


def signals(x, sr):
    m = x.mean(0)
    sec = np.array([20 * np.log10(np.sqrt((m[k * sr:(k + 1) * sr] ** 2).mean()) + 1e-12) for k in range(30)])
    fd = frames_db(m, sr)
    voiced = np.where(fd >= -40)[0]
    last_voiced = float((voiced[-1] + 1) * 0.05) if len(voiced) else 0.
    trail = 0
    for v in fd[::-1]:
        if v < -60:
            trail += 1
        else:
            break
    slope = float(np.polyfit(np.arange(24, 30), sec[24:30], 1)[0])
    fb, hb = spectral(m[:24 * sr], sr)
    ft, ht = spectral(m[24 * sr:30 * sr], sr)
    return dict(sec_db=sec.round(2).tolist(), body_db=float(sec[:24].mean()), tail_db=float(sec[24:30].mean()),
                last_voiced_s=last_voiced, trailing_silence_s=trail * 0.05, tail_slope_db_per_s=slope,
                flat_body=fb, flat_tail=ft, hf_body=hb, hf_tail=ht, clip_share=float((np.abs(x) >= 0.999).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regen", required=True)
    ap.add_argument("--gcca", required=True)
    ap.add_argument("--rm", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.gcca)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from gcca.reward_model.scorer import RewardScorer
    t0 = time.time()
    sc = RewardScorer(a.rm, device="cuda")
    rows = []
    for seed_dir in sorted(glob.glob(os.path.join(a.regen, "s*_30s"))):
        seed = os.path.basename(seed_dir)
        for lab_dir in sorted(glob.glob(os.path.join(seed_dir, "*"))):
            if not os.path.isdir(lab_dir):
                continue
            label = os.path.basename(lab_dir)
            for w in sorted(glob.glob(os.path.join(lab_dir, "*.wav"))):
                eid = os.path.basename(w)[:-4]
                x, sr = sf.read(w, always_2d=True)
                x = x.T
                row = dict(seed=seed, label=label, example_id=eid, **signals(x, sr))
                r, R, _ = sc.score_audio(x.astype(np.float32), sr)
                r = r.numpy().astype(float)
                rc, _, _ = sc.score_audio(x[:, :24 * sr].astype(np.float32), sr)
                row.update(r=r.round(4).tolist(), R=float(r[:30].mean()), body_r=float(r[:24].mean()),
                           tail_r=float(r[24:30].mean()), crop24_r=float(rc.numpy()[:24].mean()))
                js = w[:-4] + ".json"
                if os.path.exists(js):
                    rec = json.load(open(js, encoding="utf-8"))
                    rr = rec.get("r") or rec.get("rewards")
                    if rr:
                        row["laptop_vs_record_max_abs"] = float(np.abs(np.array(rr[:30], float) - r[:30]).max())
                rows.append(row)
            print(seed, label, len([r for r in rows if r["seed"] == seed and r["label"] == label]), flush=True)
    meta = dict(wall_seconds=time.time() - t0, peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30,
                device=torch.cuda.get_device_name(0), rm_sha256=sc.sha256)
    json.dump(dict(meta=meta, rows=rows), open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
