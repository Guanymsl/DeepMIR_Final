"""Reward-model boundary probes on the laptop GPU (RTX 4050, 6 GB) with the frozen AIME/MERT RM.

  python scripts/laptop_rm_probe.py --audio-dir <dir with <id>.wav [+ <id>.json holding stored per-second r]>
                                    --gcca <gcca src dir> --rm <rm_head.pt> --out <json>

Per clip (30 s): reproduce the stored per-second r; then fixed-audio interventions:
  drop24      mean of the original 30 s scores over seconds 0-23 (no new inference)
  crop24      re-score only the first 24 s of audio (different MERT chunks / pooling context)
  zero_pad    first 24 s + 6 s digital silence
  reflect_pad first 24 s + time-reversed seconds 18-23
  repeat_pad  first 24 s + a copy of seconds 18-23 (content continuation control)
  shift{3,5}  circular shift by 3 / 5 s, compared at matching content seconds away from the wrap
  sham        identical re-score, and +1e-5 white dither
The formal RM is not modified; this is a diagnostic only.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import soundfile as sf
import torch


def gpu_state():
    q = "temperature.gpu,memory.used,power.draw"
    try:
        return subprocess.check_output(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], text=True).strip()
    except Exception as e:  # pragma: no cover
        return f"n/a ({e})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--gcca", required=True)
    ap.add_argument("--rm", required=True)
    ap.add_argument("--rm-sha", default="cd81ecea")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-temp", type=float, default=87.)
    a = ap.parse_args()
    sys.path.insert(0, a.gcca)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from gcca.reward_model.scorer import RewardScorer

    t0 = time.time()
    meta = dict(gpu_before=gpu_state(), torch=torch.__version__, device=torch.cuda.get_device_name(0))
    sc = RewardScorer(a.rm, device="cuda")
    assert sc.sha256.startswith(a.rm_sha), sc.sha256
    meta["rm_sha256"] = sc.sha256
    rng = np.random.default_rng(0)

    def score(x, sr):
        r, R, mask = sc.score_audio(x.astype(np.float32), sr)
        return r.numpy().astype(float), float(R)

    rows = []
    for w in sorted(glob.glob(os.path.join(a.audio_dir, "*.wav"))):
        eid = os.path.basename(w)[:-4]
        x, sr = sf.read(w, always_2d=True)
        x = x.T  # [channels, samples]
        n24, n6 = 24 * sr, 6 * sr
        js = w[:-4] + ".json"
        stored = np.array(json.load(open(js))["r"][:30], float) if os.path.exists(js) else None
        full, Rf = score(x, sr)
        row = dict(example_id=eid, R_full=Rf, full=full.tolist())
        if stored is not None:
            row["stored_max_abs_diff"] = float(np.abs(full[:30] - stored).max())
        body = full[:24]
        row["drop24_mean"] = float(body.mean())
        c24, _ = score(x[:, :n24], sr)
        row["crop24_mean"] = float(c24[:24].mean())
        row["crop24_minus_drop24_per_s"] = (c24[:24] - body).tolist()
        head = x[:, :n24]
        for name, tail in (("zero_pad", np.zeros((x.shape[0], n6))),
                           ("reflect_pad", head[:, -n6:][:, ::-1]),
                           ("repeat_pad", head[:, -n6:])):
            r, _ = score(np.concatenate([head, tail], 1), sr)
            row[name] = dict(body_minus_full=float((r[:24] - body).mean()), tail_mean=float(r[24:30].mean()),
                             orig_tail_mean=float(full[24:30].mean()))
        for s in (3, 5):
            r, _ = score(np.roll(x, -s * sr, axis=1), sr)
            ks = np.arange(2, 28 - s)            # content second k+s of the original sits at k; avoid the wrap and edges
            d = r[ks] - full[ks + s]
            row[f"shift{s}"] = dict(mean_abs=float(np.abs(d).mean()), max_abs=float(np.abs(d).max()),
                                    per_k=d.tolist())
        r1, _ = score(x, sr)
        r2, _ = score(x + 1e-5 * rng.standard_normal(x.shape), sr)
        row["sham_identical_max"] = float(np.abs(r1 - full).max())
        row["sham_dither_max"] = float(np.abs(r2 - full).max())
        rows.append(row)
        st = gpu_state()
        try:
            if float(st.split(",")[0]) >= a.max_temp:
                print("too hot, stopping", st); break
        except ValueError:
            pass
        print(eid, f"stored_diff={row.get('stored_max_abs_diff', float('nan')):.2e}",
              f"crop-drop={row['crop24_mean'] - row['drop24_mean']:+.3f}", st, flush=True)

    def agg(key, sub=None):
        v = np.array([r[key][sub] if sub else r[key] for r in rows], float)
        return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0., min=float(v.min()), max=float(v.max()))
    summ = dict(n=len(rows),
                stored_max_abs_diff=agg("stored_max_abs_diff") if rows and "stored_max_abs_diff" in rows[0] else None,
                crop24_minus_drop24=dict(**agg("crop24_mean"), diff=float(np.mean([r["crop24_mean"] - r["drop24_mean"] for r in rows]))),
                crop24_minus_drop24_by_second=np.mean([r["crop24_minus_drop24_per_s"] for r in rows], 0).round(4).tolist(),
                zero_pad=dict(body=agg("zero_pad", "body_minus_full"), tail=agg("zero_pad", "tail_mean")),
                reflect_pad=dict(body=agg("reflect_pad", "body_minus_full"), tail=agg("reflect_pad", "tail_mean")),
                repeat_pad=dict(body=agg("repeat_pad", "body_minus_full"), tail=agg("repeat_pad", "tail_mean")),
                orig_tail=agg("zero_pad", "orig_tail_mean"),
                shift3=agg("shift3", "mean_abs"), shift5=agg("shift5", "mean_abs"),
                sham_identical_max=max(r["sham_identical_max"] for r in rows),
                sham_dither_max=max(r["sham_dither_max"] for r in rows))
    meta.update(wall_seconds=time.time() - t0, peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30, gpu_after=gpu_state())
    json.dump(dict(meta=meta, summary=summ, rows=rows), open(a.out, "w"), indent=1)
    print(json.dumps(dict(meta=meta, summary=summ), indent=1))


if __name__ == "__main__":
    main()
