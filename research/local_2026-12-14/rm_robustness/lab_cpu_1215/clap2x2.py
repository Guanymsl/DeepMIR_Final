"""T1 (REAL panels): why CLAP_center10s_music and the sidecar CLAP disagree. 2 x 2 design, CPU only, 4 threads.

Factor 1, checkpoint:
  music   = laion_clap CLAP_Module(HTSAT-base, enable_fusion=False) + music_audioset_epoch_15_esc_90.14.pt
            (~/claude_eval/code/extract.py Clap), audio via get_audio_embedding_from_data(use_tensor=True),
            caption via get_text_embedding([caption]) (one caption per call, as extract.py).
  sidecar = HF laion/clap-htsat-unfused @ 8fa0f1c6 through transformers ClapModel / ClapFeatureExtractor /
            AutoTokenizer (max 77 tokens), the gcca.evaluation.clap.ClapScorer code re-typed below; captions of the 24
            development prompts embedded as one padded batch (the panel generator embedded its prompt list in one batch).
Factor 2, preprocessing (the WAV is 48 kHz, so the 48 -> 48 kHz resample is an identity in both paths):
  P1 = PCM_16 WAV read as float32, mono = channel mean, no re-quantisation (the sidecar's path, applied to the WAV).
  P2 = extract.py path: fadtk_audio(mono, 48k, 48k) (int16 round trip, /32768) then Clap.windows' second
       re-quantisation (clip, x32767, int16 cast, /32767).
Fixed: windows start at 0, 10 and 20 s, exactly 10 s each; raw caption via common.caption; L2-normalised cosine.
"center" = window [10, 20) s; "win3" = mean over the three windows.
Stored references: CLAP_center10s_music / CLAP_windows3_music (perclip json) and the sidecar CLAP_center10s /
CLAP_windows (clip json, computed by the generator on the float32 waveform before the WAV was written).

  python clap2x2.py compute [--limit K]     # per-arm caches in ./cache (resumable)
  python clap2x2.py analyze                 # -> ./t1_results.json, ./t1_perclip.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lab_common as L  # noqa: E402

import os  # noqa: E402
os.environ["HF_MODULES_CACHE"] = str(HERE / "hf_modules")
os.environ["NUMBA_CACHE_DIR"] = str(HERE / "numba_cache")

import numpy as np  # noqa: E402

CACHE = HERE / "cache"
CELLS = ("music_P1", "music_P2", "sidecar_P1", "sidecar_P2")
STARTS = (0, 10, 20)
SIDE_ID, SIDE_REV = "laion/clap-htsat-unfused", "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"


def wait_load(limit=14.0):
    while float(open("/proc/loadavg").read().split()[0]) > limit:
        print(f"{time.strftime('%H:%M:%S')} load above {limit}; waiting 60 s", flush=True)
        time.sleep(60)


class SidecarClap:
    """gcca.evaluation.clap.ClapScorer, device cpu."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer, ClapFeatureExtractor, ClapModel
        self.model = ClapModel.from_pretrained(SIDE_ID, revision=SIDE_REV).to("cpu").eval()
        self.fe = ClapFeatureExtractor.from_pretrained(SIDE_ID, revision=SIDE_REV)
        self.tok = AutoTokenizer.from_pretrained(SIDE_ID, revision=SIDE_REV)
        assert int(self.fe.sampling_rate) == L.SR
        self.window_samples = int(self.fe.nb_max_samples)
        self.torch = torch

    def text(self, captions):
        torch = self.torch
        with torch.no_grad():
            enc = self.tok(captions, padding=True, truncation=True, max_length=77, return_tensors="pt")
            e = self.model.get_text_features(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            return torch.nn.functional.normalize(e.float(), dim=-1).numpy()

    def audio(self, windows):
        torch = self.torch
        for w in windows:
            if w.ndim != 1 or len(w) != self.window_samples:
                raise ValueError("bad window")
        with torch.no_grad():
            f = self.fe([w.astype(np.float32) for w in windows], sampling_rate=L.SR, return_tensors="pt")
            kw = {"input_features": f["input_features"]}
            if "is_longer" in f:
                kw["is_longer"] = f["is_longer"]
            e = self.model.get_audio_features(**kw)
            return torch.nn.functional.normalize(e.float(), dim=-1).numpy()


class MusicClap:
    def __init__(self, ckpt):
        import laion_clap
        import torch
        self.m = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-base", device="cpu")
        self.m.load_ckpt(str(ckpt), verbose=False)
        self.m.model.eval()
        self.torch = torch

    def text(self, cap):
        with self.torch.no_grad():
            t = self.m.get_text_embedding([cap], use_tensor=True).float()[0].numpy()
        return t / np.linalg.norm(t)

    def audio(self, windows):
        with self.torch.no_grad():
            b = self.torch.from_numpy(np.stack(windows, 0)).float()
            e = self.m.get_audio_embedding_from_data(x=b, use_tensor=True).float().numpy()
        return e / np.linalg.norm(e, axis=1, keepdims=True)


def p2_audio(X, mono):
    """extract.py Clap.run/windows preprocessing (without the 1 s hop chunking)."""
    q = X.fadtk_audio(mono, L.SR, L.SR)
    a = (np.clip(q.reshape(1, -1), -1., 1.) * 32767.).astype(np.int16)
    return (a / 32767.0).astype(np.float32)[0]


def compute(limit):
    import torch
    torch.set_num_threads(4)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    sys.path.insert(0, str(L.EVAL_CODE))
    import common as C   # read-only: caption() and the music checkpoint path
    import extract as X  # read-only: fadtk_audio
    pidx = L.prompt_index()
    caps = {e: C.caption(e) for e in pidx}
    if any(v is None for v in caps.values()):
        raise RuntimeError("caption missing for a development prompt")
    t0 = time.time()
    music = MusicClap(C.CLAP_MUSIC_CKPT)
    side = SidecarClap()
    order = sorted(pidx, key=pidx.get)
    t_side = dict(zip(order, side.text([caps[e] for e in order])))
    t_music = {e: music.text(caps[e]) for e in order}
    print(f"models + text ready in {time.time() - t0:.0f} s", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    for seed, arm in L.T1_ARMS:
        out = CACHE / f"s{seed}_{arm}.json"
        if out.exists() and not limit:
            continue
        wait_load()
        stored = L.perclip_rows(seed, arm)
        rows, ta = [], time.time()
        items = L.clips(seed, arm)[: (limit or None)]
        for key, w, sc in items:
            x = L.load_wav(w)
            mono = x.mean(0)
            q = p2_audio(X, mono)
            p1 = [np.ascontiguousarray(mono[s * L.SR:(s + 10) * L.SR], dtype=np.float32) for s in STARTS]
            p2 = [np.ascontiguousarray(q[s * L.SR:(s + 10) * L.SR], dtype=np.float32) for s in STARTS]
            em, es = music.audio(p1 + p2), side.audio(p1 + p2)
            cm, cs = em @ t_music[key[0]], es @ t_side[key[0]]
            st = stored[key]
            err = (q.astype(np.float64) - mono.astype(np.float64))
            rows.append({
                "p": pidx[key[0]],
                "music_P1": cm[:3].tolist(), "music_P2": cm[3:].tolist(),
                "sidecar_P1": cs[:3].tolist(), "sidecar_P2": cs[3:].tolist(),
                "stored_music_center": st["CLAP_center10s_music"], "stored_music_win3": st["CLAP_windows3_music"],
                "stored_sidecar_center": sc["CLAP_center10s"], "stored_sidecar_win3": sc["CLAP_windows"],
                "p2_minus_p1_snr_db": float(10 * np.log10(np.square(mono.astype(np.float64)).sum()
                                                          / max(np.square(err).sum(), 1e-30))),
                "p2_minus_p1_maxabs": float(np.abs(err).max()),
            })
        L.write_json(out if not limit else CACHE / f"smoke_s{seed}_{arm}.json", rows)
        print(f"{time.strftime('%H:%M:%S')} s{seed} {arm}: {len(rows)} clips in {time.time() - ta:.0f} s", flush=True)
        if limit:
            return


CONTRASTS = {46: [("A3", "A0"), ("A6", "A0"), ("R0A3", "A0"), ("R0A6", "A0"), ("PDA6", "A0"), ("DMA6", "A0"),
                  ("A6", "A3")],
             42: [("A3", "A0"), ("A6", "A0"), ("DDPO", "A0"), ("A6", "A3")]}


def metrics_of(row):
    m = {}
    for c in CELLS:
        m[f"{c}|center"] = row[c][1]
        m[f"{c}|win3"] = float(np.mean(row[c]))
        m[f"{c}|w0"] = row[c][0]
        m[f"{c}|w20"] = row[c][2]
    m["stored_music|center"] = row["stored_music_center"]
    m["stored_music|win3"] = row["stored_music_win3"]
    m["stored_sidecar|center"] = row["stored_sidecar_center"]
    m["stored_sidecar|win3"] = row["stored_sidecar_win3"]
    return m


def analyze():
    data = {}
    for seed, arm in L.T1_ARMS:
        rows = json.loads((CACHE / f"s{seed}_{arm}.json").read_text())
        data[(seed, arm)] = {r["p"]: metrics_of(r) for r in rows}
    all_rows = [json.loads((CACHE / f"s{s}_{a}.json").read_text()) for s, a in L.T1_ARMS]
    flat = [r for rows in all_rows for r in rows]

    def diffs(k_new, k_old):
        d = np.array([metrics_of(r)[k_new] - metrics_of(r)[k_old] for r in flat])
        return {"max_abs": float(np.abs(d).max()), "mean_abs": float(np.abs(d).mean()),
                "median_abs": float(np.median(np.abs(d))), "mean_signed": float(d.mean()), "n_clips": int(len(d))}

    repro = {
        "music_P2_center_vs_stored_music_center": diffs("music_P2|center", "stored_music|center"),
        "music_P2_win3_vs_stored_music_win3": diffs("music_P2|win3", "stored_music|win3"),
        "sidecar_P1_center_vs_stored_sidecar_center": diffs("sidecar_P1|center", "stored_sidecar|center"),
        "sidecar_P1_win3_vs_stored_sidecar_win3": diffs("sidecar_P1|win3", "stored_sidecar|win3"),
        "sidecar_P2_center_vs_sidecar_P1_center": diffs("sidecar_P2|center", "sidecar_P1|center"),
        "music_P1_center_vs_music_P2_center": diffs("music_P1|center", "music_P2|center"),
        "p2_minus_p1_waveform_snr_db": {"min": float(min(r["p2_minus_p1_snr_db"] for r in flat)),
                                        "median": float(np.median([r["p2_minus_p1_snr_db"] for r in flat])),
                                        "max_abs_sample_diff": float(max(r["p2_minus_p1_maxabs"] for r in flat))},
    }
    # Cross-checkpoint agreement at clip level (Pearson over all clips) per window and preprocessing.
    agree = {}
    for w in ("center", "win3"):
        for p in ("P1", "P2"):
            a = np.array([metrics_of(r)[f"music_{p}|{w}"] for r in flat])
            b = np.array([metrics_of(r)[f"sidecar_{p}|{w}"] for r in flat])
            agree[f"music_vs_sidecar_{p}|{w}"] = float(np.corrcoef(a, b)[0, 1])

    keys = list(next(iter(next(iter(data.values())).values())).keys())
    means, contrasts, decomp = {}, {}, {}
    for (seed, arm), d in data.items():
        for k in keys:
            means[f"s{seed}|{arm}|{k}"] = L.boot([d[p][k] for p in sorted(d)], f"T1|mean|s{seed}|{arm}|{k}")
    for seed, pairs in CONTRASTS.items():
        for a, b in pairs:
            da, db = data[(seed, a)], data[(seed, b)]
            ps = sorted(set(da) & set(db))
            for k in keys:
                contrasts[f"s{seed}|{a}-{b}|{k}"] = L.paired({p: da[p][k] for p in ps}, {p: db[p][k] for p in ps},
                                                             f"T1|contrast|s{seed}|{a}-{b}|{k}")
            for w in ("center", "win3", "w0", "w20"):
                d = {c: np.array([da[p][f"{c}|{w}"] - db[p][f"{c}|{w}"] for p in ps]) for c in CELLS}
                parts = {
                    "checkpoint_main(music-sidecar)": .5 * ((d["music_P1"] - d["sidecar_P1"]) + (d["music_P2"] - d["sidecar_P2"])),
                    "preprocessing_main(P2-P1)": .5 * ((d["music_P2"] - d["music_P1"]) + (d["sidecar_P2"] - d["sidecar_P1"])),
                    "interaction": (d["music_P2"] - d["sidecar_P2"]) - (d["music_P1"] - d["sidecar_P1"]),
                }
                if w in ("center", "win3"):
                    ds = np.array([da[p][f"stored_sidecar|{w}"] - db[p][f"stored_sidecar|{w}"] for p in ps])
                    dm = np.array([da[p][f"stored_music|{w}"] - db[p][f"stored_music|{w}"] for p in ps])
                    parts["wav16_effect(stored_sidecar - sidecar_P1)"] = ds - d["sidecar_P1"]
                    parts["repro_gap(stored_music - music_P2)"] = dm - d["music_P2"]
                for nm, v in parts.items():
                    decomp[f"s{seed}|{a}-{b}|{w}|{nm}"] = L.boot(v, f"T1|decomp|s{seed}|{a}-{b}|{w}|{nm}")
    L.write_json(HERE / "t1_results.json", {
        "label": "REAL generated-music panels (24 development prompts per arm); CPU-only recomputation",
        "bootstrap": {"B": L.B, "interval": "95% percentile", "unit": "prompt (paired on example id + generation seed)",
                      "rng": "numpy default_rng(int.from_bytes(sha256(name)[:8], 'little')), one per mean/contrast"},
        "reproduction": repro, "clip_level_cross_checkpoint_pearson": agree,
        "means": means, "contrasts": contrasts, "decomposition": decomp})
    L.write_json(HERE / "t1_perclip.json", {f"s{s}|{a}": rows for (s, a), rows in zip(L.T1_ARMS, all_rows)})
    print("analysis written", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compute", "analyze"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "compute":
        compute(a.limit)
    else:
        analyze()


if __name__ == "__main__":
    main()
