"""Model-based monitor metrics for the phase-22 Track A evaluation (docs REWARD_HACKING_MONITOR_PREREG.md:13-24), one part per
interpreter (each part runs in the venv that has its package; evalx.py starts them):

  --part audiobox_muq  (ACE-Step-1.5 venv: audiobox_aesthetics, torchaudio; MuQ from the pinned muq_vendor folder)
      Audiobox Aesthetics PQ / CE / CU / PC: the pinned snapshot (model.safetensors sha256 = after10 gates.AB_SHA256), mono,
      resampled to 16 kHz, official make_inference_batch 10-s windows / hop 10 s, length-weighted mean (as
      final_project/rm/audiobox_features.py), original 1-10 scale.
      MuQ-MuLan text-audio cosine: OpenMuQ/MuQ-MuLan-large at revision MUQ_SHA from the local HF cache (offline), strict
      coverage check as local_quality.py, mono resampled to 24 kHz, the whole 10-s clip, cosine(audio latent, text latent).
  --part clap  (M3 venv: laion_clap 1.1.7)
      LAION-CLAP text-audio cosine with the checkpoint M3 itself uses (music_audioset_epoch_15_esc_90.14.pt, sha256 = FREEZE
      official_protocol.clap; HTSAT-base, no fusion, as robust_rm/features.py:70-71): mono 48 kHz float, the whole 10-s
      clip (480000 samples = one CLAP window), L2-normalised embeddings; the audio embeddings are also saved for the
      diversity metric.  It shares M3's CLAP encoder, so it is not independent evidence (prereg:18).
Input --clips: JSON list of {"key", "path", "caption"}; output --out JSON {key: {metric: value}} (+ --emb .npy for clap).
Nothing is trained, generated, edited or re-generated.  A clip that cannot be scored gets null (the caller treats
null / non-finite as a non-finite metric).
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

AB_DIR = Path(os.environ.get("T22_AUDIOBOX_DIR", "audiobox_model"))   # folder with the audiobox-aesthetics checkpoint
AB_SHA256 = "a5a3c2412649cc2384ec525ffd5180ce6c4778f43bed6108e0a1303de04d014e"
AB_AXES = ("CE", "CU", "PC", "PQ")
MUQ_SHA = "2e01c796b71dca71b45251384c04cd7b237c9020"
MUQ_VENDOR = Path(os.environ.get("T22_MUQ_VENDOR", "muq_vendor"))     # folder that contains the muq package
MUQ_CACHE = Path(os.environ.get("T22_MUQ_CACHE", "muq_cache"))         # offline HF cache (see env/README.md)
# Phase 22c: the two models MuQ-MuLan builds itself from (audio.py:243 MuQ.from_pretrained, text.py:171 XLMRobertaModel), at
# the revisions prepare_muq.sh downloaded (refs/main of the offline cache); checked before loading.
MUQ_DEPS = {"OpenMuQ/MuQ-large-msd-iter": "0562a57814f6f8bbd9fdea0a25921a2fce1a841a",
            "xlm-roberta-base": "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"}
CLAP_CKPT = Path(os.environ.get("T22_CLAP_CKPT") or Path(os.environ.get("ROBUST_RM_REPO", ".")) / "checkpoints" / "music_audioset_epoch_15_esc_90.14.pt")
CLAP_SHA256 = "fae3e9c087f2909c28a09dc31c8dfcdacbc42ba44c70e972b58c1bd1caf6dedd"
SR, DURATION = 48000, 10


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def mono(path):
    import numpy as np
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SR or x.shape[0] != SR * DURATION:
        raise ValueError(f"{path}: {x.shape} at {sr} Hz, expected {SR * DURATION} frames at {SR}")
    return np.ascontiguousarray(x.mean(1), dtype=np.float32)


def clean(v):
    return float(v) if v is not None and math.isfinite(float(v)) else None


def muq_cache_problems():
    """[] if MUQ_CACHE holds exactly one snapshot per model (MuQ-MuLan at MUQ_SHA, its two dependencies at MUQ_DEPS) and
    refs/main points at it (what from_pretrained resolves offline)."""
    bad = []
    for repo, rev in {"OpenMuQ/MuQ-MuLan-large": MUQ_SHA, **MUQ_DEPS}.items():
        base = MUQ_CACHE / f"models--{repo.replace('/', '--')}"
        snaps = sorted(p.name for p in (base / "snapshots").iterdir()) if (base / "snapshots").is_dir() else []
        ref = (base / "refs" / "main").read_text().strip() if (base / "refs" / "main").is_file() else None
        if snaps != [rev] or ref != rev:
            bad.append(f"{repo}: snapshots {snaps}, refs/main {ref}, expected {rev}")
    return bad


def audiobox_muq(clips, device):
    # Phase 22c (job 1530 FAILed here): huggingface_hub.constants reads HF_HUB_CACHE / HF_HUB_OFFLINE once, at its first
    # import, and audiobox_aesthetics imports it.  Set after that import (phase 22), the switches were ignored, so
    # MuQMuLan's inner MuQ.from_pretrained looked in ~/.cache, found no config.json and called MuQ() without its config
    # ("MuQ.__init__() missing 1 required positional argument: 'config'").  Now: switches first, then every import,
    # then a check that huggingface_hub saw them, and the cache folder is also passed explicitly (hf_hub_cache_dir, the
    # vendor's own argument; MuQMuLan.from_pretrained passes cache_dir the same way).
    import sys
    if "huggingface_hub" in sys.modules or "transformers" in sys.modules:
        raise RuntimeError("huggingface_hub / transformers imported before the MuQ cache pin")
    os.environ.update(HF_HUB_CACHE=str(MUQ_CACHE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    bad = muq_cache_problems()
    if bad:
        raise ValueError("MuQ cache differs from the pinned revisions: " + "; ".join(bad))
    import torch
    import torchaudio.functional as AF
    from audiobox_aesthetics.infer import make_inference_batch
    from audiobox_aesthetics.model.aes import AesMultiOutput, Normalize
    if sha(AB_DIR / "model.safetensors") != AB_SHA256:
        raise ValueError("Audiobox snapshot hash changed")
    ab = AesMultiOutput.from_pretrained(str(AB_DIR)).to(device).eval()
    norm = {ax: Normalize(**ab.target_transform[ax]) for ax in AB_AXES}
    import huggingface_hub.constants as hub
    if Path(hub.HF_HUB_CACHE) != MUQ_CACHE or hub.HF_HUB_OFFLINE is not True:
        raise RuntimeError(f"huggingface_hub cache {hub.HF_HUB_CACHE} / offline {hub.HF_HUB_OFFLINE}: pin not applied")
    sys.path.insert(0, str(MUQ_VENDOR))         # the interpreter runs with -I (no PYTHONPATH); vendor path pinned here
    from muq import MuQMuLan
    if Path(sys.modules["muq"].__file__).resolve().parents[1] != MUQ_VENDOR.resolve():
        raise RuntimeError(f"muq imported from {sys.modules['muq'].__file__}, not {MUQ_VENDOR}")
    snap = MUQ_CACHE / "models--OpenMuQ--MuQ-MuLan-large" / "snapshots" / MUQ_SHA
    muq = MuQMuLan(json.loads((snap / "config.json").read_text()), hf_hub_cache_dir=str(MUQ_CACHE))
    params = torch.load(snap / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if muq.load_state_dict(params, strict=False).missing_keys:
        raise ValueError("MuQ snapshot does not cover the model")
    muq = muq.to(device).eval()
    out, text_cache = {}, {}
    with torch.no_grad():
        for c in clips:
            row = {}
            try:
                x = torch.from_numpy(mono(c["path"]))
                w16 = AF.resample(x[None], SR, 16000)
                win, mask, weight, bid = make_inference_batch([w16], 10, 10, sample_rate=16000)
                preds = ab({"wav": torch.stack(win).to(device), "mask": torch.stack(mask).to(device)})
                wt = torch.tensor(weight, dtype=torch.float32)
                for ax in AB_AXES:
                    v = norm[ax].inverse(preds[ax].float()).cpu().reshape(-1)
                    row[ax.lower()] = clean(float((v * wt).sum() / wt.sum()))
                if c["caption"] not in text_cache:
                    text_cache[c["caption"]] = muq(texts=[c["caption"]]).float()
                w24 = AF.resample(x, SR, 24000)[None].to(device)
                lat = muq.mulan_module.get_audio_latents(w24).float()
                row["muq"] = clean(torch.nn.functional.cosine_similarity(lat, text_cache[c["caption"]].to(device), dim=-1)
                                   .item())
            except Exception as exc:  # noqa: BLE001 - recorded; the caller treats a missing value as non-finite
                row = {k: row.get(k) for k in ("ce", "cu", "pc", "pq", "muq")}
                row["error"] = f"{type(exc).__name__}: {exc}"[:300]
            out[c["key"]] = row
    meta = {"audiobox_sha256": AB_SHA256, "muq_revision": MUQ_SHA, "muq_dependencies": MUQ_DEPS, "device": device}
    return out, meta, None


def clap(clips, device):
    import numpy as np
    import laion_clap
    import torch
    if sha(CLAP_CKPT) != CLAP_SHA256:
        raise ValueError("CLAP checkpoint differs from the one M3 uses")
    model = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-base", device=device)
    model.load_ckpt(str(CLAP_CKPT), verbose=False)
    model.eval()
    out, embs, text_cache = {}, [], {}
    with torch.no_grad():
        for c in clips:
            try:
                a = model.get_audio_embedding_from_data(x=mono(c["path"])[None], use_tensor=False)[0].astype(np.float64)
                if c["caption"] not in text_cache:
                    text_cache[c["caption"]] = model.get_text_embedding([c["caption"]], use_tensor=False)[0].astype(np.float64)
                t = text_cache[c["caption"]]
                a, t = a / np.linalg.norm(a), t / np.linalg.norm(t)
                out[c["key"]] = {"clap": clean(float(a @ t))}
                embs.append(a)
            except Exception as exc:  # noqa: BLE001
                out[c["key"]] = {"clap": None, "error": f"{type(exc).__name__}: {exc}"[:300]}
                embs.append(np.full(512, np.nan))
    meta = {"clap_checkpoint_sha256": CLAP_SHA256, "amodel": "HTSAT-base", "enable_fusion": False, "device": device}
    return out, meta, np.stack(embs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=("audiobox_muq", "clap"), required=True)
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--emb", type=Path)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    clips = json.loads(a.clips.read_text(encoding="utf-8"))
    rows, meta, emb = (audiobox_muq if a.part == "audiobox_muq" else clap)(clips, a.device)
    if emb is not None:
        import numpy as np
        np.save(a.emb, emb)
        meta["emb_sha256"] = sha(a.emb)
    tmp = Path(str(a.out) + ".next")
    tmp.write_text(json.dumps({"part": a.part, "meta": meta, "keys": [c["key"] for c in clips], "rows": rows},
                              indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
