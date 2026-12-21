"""Per-clip CPU extraction for one panel set (or the MusicCaps reference). Resumable: a clip/kind whose final file
exists is skipped. Run with the eval_std venv python and PYTHONPATH=~/claude_eval/pylib.

  python extract.py --set SETNAME [--kinds signal,vggish,mert,muq,clap] [--threads 6]
  python extract.py --ref [--threads 6]

Definitions
  signal : eval_extension_signal.signal_metrics (vendored copy of the local TemporalDiffusionNFT/scripts file, sha256
           34fa01ab...), on the float32 stereo 48 kHz waveform, as local eval_std/extract.py Signal.
  muq    : as local eval_std/extract.py Muq: OpenMuQ/MuQ-MuLan-large @2e01c796, mono = mean of channels, 48->24 kHz with
           torchaudio.functional.resample (defaults); win = embeddings of the three 10 s windows [3,512], full = whole
           clip [512]; caption embedding m(texts=[caption]); sim_win / sim_full = cosine similarities.
  clap   : laion_clap HTSAT-base music_audioset_epoch_15_esc_90.14.pt, fadtk 'clap-laion-music' windowing: 48 kHz mono,
           10 s windows every 1 s from 0 s (30 windows; windows running past the end are zero-padded, as fadtk does),
           int16 re-quantisation as fadtk. Stored [30,512] (L2-normalised by laion_clap). Also the caption embedding with
           the same model and CLAP_center10s_music = cos(window starting at 10 s, caption) (the sidecar's centre window is
           also [10 s, 20 s) but the sidecar uses laion/clap-htsat-unfused via transformers, a different model).
  mert   : fadtk MERT-v1-95M default: layer 12 frames (75 Hz) of the whole clip at 24 kHz mono, conv_pos_batch_norm=False;
           every 10th frame kept (fp16, [225,768]) to fit the shared disk; frame mean/covariance stay unbiased.
  vggish : fadtk 'vggish' default: torchvggish, 16 kHz mono, 0.96 s frames, no PCA, final ReLU removed ([31,128]).
  Audio for clap/mert/vggish follows fadtk's TORCHAUDIO_RESAMPLING path in memory: mono mean, Kaiser sinc resample
  (lowpass_filter_width 64, rolloff 0.9475937, beta 14.7696565), 16-bit PCM round trip (emulated, /32768 on read).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

os.environ.setdefault("HF_MODULES_CACHE", str(C.CE / "hf_modules"))   # trust_remote_code copies go to our dir
os.environ.setdefault("NUMBA_CACHE_DIR", str(C.CE / "numba_cache"))

import numpy as np  # noqa: E402

MUQ_ID, MUQ_REV = "OpenMuQ/MuQ-MuLan-large", "2e01c796b71dca71b45251384c04cd7b237c9020"
MERT_ID = "m-a-p/MERT-v1-95M"
MERT_SUB = 10
_RS = {}


def fadtk_audio(mono, sr_in, sr_out):
    """fadtk TORCHAUDIO_RESAMPLING path + 16-bit round trip. mono: 1-D float32 numpy."""
    import torch
    import torchaudio
    x = torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32))[None]
    if sr_in != sr_out:
        key = (sr_in, sr_out)
        if key not in _RS:
            _RS[key] = torchaudio.transforms.Resample(sr_in, sr_out, lowpass_filter_width=64,
                                                      rolloff=0.9475937167399596,
                                                      resampling_method="sinc_interp_kaiser",
                                                      beta=14.769656459379492)
        x = _RS[key](x)
    y = x[0].numpy().astype(np.float64)
    q = np.clip(np.round(y * 32768.0), -32768, 32767).astype(np.int16)
    return (q / 32768.0).astype(np.float32)


class Signal:
    def __init__(self):
        sys.path.insert(0, str(C.PYLIB / "vendor_signal"))
        import eval_extension_signal as s
        self.s = s

    def run(self, x, cap):
        m = self.s.signal_metrics(x, C.SR)
        return {"json": {k: float(v) for k, v in m.items() if np.isscalar(v)} | {"second_db": m["second_db"]}}


def _patch_transformers_deepspeed():
    """muq imports transformers.deepspeed (removed in transformers 4.52); alias the integration module in memory."""
    import types
    try:
        import transformers.deepspeed  # noqa: F401
    except ImportError:
        from transformers.integrations import deepspeed as ds
        m = types.ModuleType("transformers.deepspeed")
        m.is_deepspeed_zero3_enabled = ds.is_deepspeed_zero3_enabled
        sys.modules["transformers.deepspeed"] = m


class Muq:
    def __init__(self):
        import torch
        _patch_transformers_deepspeed()
        from muq import MuQMuLan
        try:
            m = MuQMuLan.from_pretrained(MUQ_ID, revision=MUQ_REV)
        except TypeError:   # same fallback as the local extractor (huggingface_hub >= 0.3x)
            from huggingface_hub import hf_hub_download
            cfg = json.loads(Path(hf_hub_download(MUQ_ID, "config.json", revision=MUQ_REV, local_files_only=True)).read_text())
            m = MuQMuLan(config=cfg)
            sd = torch.load(hf_hub_download(MUQ_ID, "pytorch_model.bin", revision=MUQ_REV, local_files_only=True),
                            map_location="cpu")
            missing, unexpected = m.load_state_dict(sd, strict=False)
            if missing or unexpected:
                raise RuntimeError(f"MuQ-MuLan weights mismatch: {len(missing)} missing, {len(unexpected)} unexpected")
        self.m = m.to("cpu").eval()
        self.text = {}

    def run(self, x, cap):
        import torch
        import torchaudio.functional as AF
        y = AF.resample(torch.from_numpy(x.mean(0).astype(np.float32)), C.SR, 24000)
        n = lambda v: v / v.norm(dim=-1, keepdim=True)  # noqa: E731
        with torch.no_grad():
            win = self.m(wavs=y.reshape(3, 240000)).float()
            full = self.m(wavs=y[None]).float()[0]
            out = {"npy": {"muq_win": win.numpy().astype(np.float32), "muq_full": full.numpy().astype(np.float32)}}
            js = {"caption_found": cap is not None}
            if cap is not None:
                if cap not in self.text:
                    self.text[cap] = self.m(texts=[cap]).float()[0]
                t = self.text[cap]
                js["sim_win"] = [float(v) for v in (n(win) @ n(t))]
                js["sim_full"] = float((n(full) @ n(t)).item())
            out["json"] = js
        return out


class Clap:
    def __init__(self):
        import laion_clap
        self.m = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-base", device="cpu")
        self.m.load_ckpt(str(C.CLAP_MUSIC_CKPT), verbose=False)
        self.m.model.eval()
        self.text = {}

    def windows(self, mono48):
        """fadtk CLAPLaionModel._get_embedding: 10 s chunks, 1 s hop, zero-pad short chunks; returns [k,512]."""
        import torch
        a = mono48.reshape(1, -1)
        a = (np.clip(a, -1., 1.) * 32767.).astype(np.int16)
        a = (a / 32767.0).astype(np.float32)
        cs, hop = 10 * C.SR, C.SR
        chunks = [a[:, i:i + cs] for i in range(0, a.shape[1], hop)]
        chunks = [c if c.shape[1] == cs else np.pad(c, ((0, 0), (0, cs - c.shape[1]))) for c in chunks]
        embs = []
        with torch.no_grad():
            for s in range(0, len(chunks), 10):
                b = torch.from_numpy(np.concatenate(chunks[s:s + 10], 0)).float()
                embs.append(self.m.get_audio_embedding_from_data(x=b, use_tensor=True).float())
        return torch.cat(embs).numpy().astype(np.float32)

    def run(self, x, cap):
        import torch
        e = self.windows(fadtk_audio(x.mean(0), C.SR, C.SR))
        js = {"caption_found": cap is not None, "n_windows": int(len(e))}
        if cap is not None:
            if cap not in self.text:
                with torch.no_grad():
                    t = self.m.get_text_embedding([cap], use_tensor=True).float()[0].numpy()
                self.text[cap] = t / np.linalg.norm(t)
            t = self.text[cap]
            c = e[10] / np.linalg.norm(e[10])
            js["CLAP_center10s_music"] = float(c @ t)
            w3 = e[[0, 10, 20]] / np.linalg.norm(e[[0, 10, 20]], axis=1, keepdims=True)
            js["CLAP_windows3_music"] = float((w3 @ t).mean())
        return {"npy": {"clap_fadtk": e}, "json": js}


class Mert:
    def __init__(self):
        from transformers import AutoConfig, AutoModel, Wav2Vec2FeatureExtractor
        cfg = AutoConfig.from_pretrained(MERT_ID, trust_remote_code=True)
        cfg.conv_pos_batch_norm = False
        self.m = AutoModel.from_pretrained(MERT_ID, trust_remote_code=True, config=cfg).eval()
        self.p = Wav2Vec2FeatureExtractor.from_pretrained(MERT_ID, trust_remote_code=True)

    def frames(self, a24):
        import torch
        inp = self.p(a24, sampling_rate=24000, return_tensors="pt")
        with torch.no_grad():
            out = self.m(**inp, output_hidden_states=True)
            h = torch.stack(out.hidden_states).squeeze()[12]
        return h.float().numpy()

    def run(self, x, cap):
        h = self.frames(fadtk_audio(x.mean(0), C.SR, 24000))
        return {"npy": {"mert_l12_sub10": h[::MERT_SUB].astype(np.float16)}, "json": {"frames_total": int(len(h))}}


class Vggish:
    def __init__(self):
        import torch
        m = torch.hub.load(str(C.VGGISH_REPO), "vggish", source="local")
        m.postprocess = False
        m.embeddings = torch.nn.Sequential(*list(m.embeddings.children())[:-1])
        self.m = m.eval()

    def frames(self, a16):
        import torch
        with torch.no_grad():
            return self.m.forward(a16.astype(np.float64), 16000).float().cpu().numpy()

    def run(self, x, cap):
        e = self.frames(fadtk_audio(x.mean(0), C.SR, 16000))
        return {"npy": {"vggish": e.astype(np.float32)}, "json": {"frames": int(len(e))}}


EXT = {"signal": Signal, "vggish": Vggish, "mert": Mert, "muq": Muq, "clap": Clap}


def done_path(set_name, arm, stem, kind):
    return C.emb_path(set_name, arm, stem, f"{kind}.json")


def run_set(set_name, kinds, log):
    d = C.H / "outputs" / set_name
    ok, why = C.set_ready(d)
    if not ok:
        log(f"{set_name}: not ready ({why}); skipped")
        return 2
    items = C.clips(d)
    for kind in kinds:
        todo = [(a, w, sc) for a, w, sc in items if not done_path(set_name, a, w.stem, kind).exists()]
        log(f"{set_name} {kind}: {len(todo)}/{len(items)} to do")
        if not todo:
            continue
        ext, t0 = EXT[kind](), time.time()
        for i, (a, w, sc) in enumerate(todo):
            if not C.disk_ok():
                log("free disk below limit; stopping (rerun resumes)")
                (C.RES / "BLOCKED_DISK").write_text(time.strftime("%F %T"))
                return 3
            cap = C.caption(sc["example_id"])
            out = ext.run(C.load(w), cap)
            for name, arr in out.get("npy", {}).items():
                C.save_atomic(C.emb_path(set_name, a, w.stem, name + ".npy"), arr)
            js = dict(out.get("json", {}), example_id=sc["example_id"], generation_seed=sc["generation_seed"])
            C.write_json(done_path(set_name, a, w.stem, kind), js)
            if (i + 1) % 12 == 0:
                log(f"{set_name} {kind}: {i + 1}/{len(todo)} ({(time.time() - t0) / (i + 1):.1f} s/clip)")
        log(f"{set_name} {kind}: done {len(todo)} in {time.time() - t0:.0f} s")
        del ext
    return 0


def run_ref(log):
    """MusicCaps reference statistics (mean / covariance over frames) for vggish, mert (1:10 frames), clap."""
    import soundfile as sf
    out_dir = C.RES / "ref_musiccaps"
    if (out_dir / "DONE").exists():
        log("ref: already done")
        return 0
    files = sorted(C.MUSICCAPS.glob("*.mp3"))
    log(f"ref: {len(files)} files")
    acc = {}
    durs, bad = [], 0
    exts = {"vggish": Vggish(), "mert": Mert(), "clap": Clap()}
    t0 = time.time()
    for i, f in enumerate(files):
        try:
            x, sr = sf.read(str(f), dtype="float32", always_2d=True)
        except Exception:
            import librosa
            y, sr = librosa.load(str(f), sr=None, mono=False)
            x = np.atleast_2d(y).T.astype(np.float32)
        if x.shape[0] < sr or not np.isfinite(x).all():
            bad += 1
            continue
        durs.append(x.shape[0] / sr)
        mono = x.mean(1)
        feats = {"vggish": exts["vggish"].frames(fadtk_audio(mono, sr, 16000)),
                 "mert": exts["mert"].frames(fadtk_audio(mono, sr, 24000))[::MERT_SUB].astype(np.float16).astype(np.float64),
                 "clap": exts["clap"].windows(fadtk_audio(mono, sr, C.SR))}
        for k, v in feats.items():
            v = np.asarray(v, np.float64)
            n, s, xx, nc = acc.get(k, (0, 0., 0., 0))
            acc[k] = (n + len(v), s + v.sum(0), xx + v.T @ v, nc + 1)
        if (i + 1) % 25 == 0:
            log(f"ref: {i + 1}/{len(files)} ({(time.time() - t0) / (i + 1):.1f} s/clip)")
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, (n, s, xx, nc) in acc.items():
        mu = s / n
        cov = (xx - n * np.outer(mu, mu)) / (n - 1)
        np.savez(out_dir / f"{k}.npz", mu=mu, cov=cov, n_frames=n, n_clips=nc)
    C.write_json(out_dir / "meta.json", {"n_files": len(files), "n_used": len(durs), "n_bad": bad,
                                         "dur_min_s": float(min(durs)), "dur_max_s": float(max(durs)),
                                         "dur_mean_s": float(np.mean(durs)), "mert_frame_subsample": MERT_SUB})
    (out_dir / "DONE").write_text(time.strftime("%F %T"))
    log(f"ref: done in {time.time() - t0:.0f} s")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set")
    ap.add_argument("--ref", action="store_true")
    ap.add_argument("--kinds", default="signal,vggish,mert,muq,clap")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    C.set_threads(min(a.threads, 8))
    log = C.log_to("extract.log")
    if a.ref:
        sys.exit(run_ref(log))
    sys.exit(run_set(a.set, a.kinds.split(","), log))


if __name__ == "__main__":
    main()
