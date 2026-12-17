"""Per-clip feature / score extraction with a resumable on-disk cache (one .npz per clip and extractor).

  python eval_std/extract.py --manifest results/manifest.csv --extractors signal,mert,muq,audiobox,aime [--device cuda]

Extractors (all frozen, inference only):
  signal   : eval_extension_signal.signal_metrics (Codex's definitions, unchanged)
  mert     : m-a-p/MERT-v1-95M, 24 kHz mono, three independent 10 s chunks; per-second mean of layers 4/8/12
             (sec [3,30,768] fp16), the clip mean of all 13 hidden states (clip [13,768]) and layer-12 frames
             subsampled 1:5 (f12 [~450,768] fp16, for frame-level FD as in fadtk)
  muq      : OpenMuQ/MuQ-MuLan-large, 24 kHz mono; audio embeddings of the three 10 s windows (win [3,512]) and of
             the whole clip (full [512]); caption embedding (text [512]); cosine similarities sim_win [3], sim_full
  audiobox : facebook/audiobox-aesthetics (pinned local copy), official 16 kHz mono 10 s windows; CE CU PC PQ and
             the per-axis projection inputs emb_in [4,768]
  aime     : the training reward model (GCCA RewardScorer, sha-pinned head); per-second r [30]
Cache key = sha1(path|transform). Writes only under EVAL_CACHE. GPU use goes through the shared laptop mutex.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

OWNER = "claude-eval"


def _mono24(x):
    import torch
    import torchaudio.functional as AF
    return AF.resample(torch.from_numpy(x.mean(0).astype(np.float32)), core.SR, 24000)


class Signal:
    def __init__(self, device):
        self.s = core._sig()

    def __call__(self, x, caption):
        m = self.s.signal_metrics(x, core.SR)
        out = {k: np.float64(v) for k, v in m.items() if np.isscalar(v)}
        out["second_db"] = np.asarray(m["second_db"], np.float32)
        return out


class Mert:
    ID = "m-a-p/MERT-v1-95M"

    def __init__(self, device):
        from transformers import AutoModel, Wav2Vec2FeatureExtractor
        self.dev = device
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(self.ID, trust_remote_code=True)
        self.m = AutoModel.from_pretrained(self.ID, trust_remote_code=True).to(device).eval()

    def __call__(self, x, caption):
        import torch
        y = _mono24(x).numpy()
        hs = []
        with torch.no_grad():
            for c in range(3):
                inp = self.fe(y[c * 240000:(c + 1) * 240000], sampling_rate=24000, return_tensors="pt").to(self.dev)
                hs.append(torch.stack(self.m(**inp, output_hidden_states=True).hidden_states)[:, 0].float().cpu())
        h = torch.cat(hs, 1)  # [13, frames, 768]
        f = h.shape[1]
        edges = np.linspace(0, f, 31).astype(int)
        sec = torch.stack([h[[4, 8, 12], a:b].mean(1) for a, b in zip(edges[:-1], edges[1:])], 1)
        # f12: layer-12 frames (75 Hz) kept every 5th frame -> frame-level FD (fadtk convention: frame pooling,
        # MERT-v1-95M layer 12); subsampling keeps the frame mean/covariance unbiased and fits the disk budget
        return {"sec": sec.numpy().astype(np.float16), "clip": h.mean(1).numpy().astype(np.float32),
                "f12": h[12, ::5].numpy().astype(np.float16), "frames": np.int64(f)}


class Muq:
    ID = "OpenMuQ/MuQ-MuLan-large"
    REV = "2e01c796b71dca71b45251384c04cd7b237c9020"  # pinned snapshot (the local cache has no refs/main)

    def __init__(self, device):
        from muq import MuQMuLan
        self.dev = device
        try:
            m = MuQMuLan.from_pretrained(self.ID, revision=self.REV)
        except TypeError:  # huggingface_hub >= 0.3x no longer passes the raw config dict; load the same files by hand
            import torch
            from huggingface_hub import hf_hub_download
            cfg = json.loads(Path(hf_hub_download(self.ID, "config.json", revision=self.REV, local_files_only=True)).read_text())
            m = MuQMuLan(config=cfg)
            sd = torch.load(hf_hub_download(self.ID, "pytorch_model.bin", revision=self.REV, local_files_only=True), map_location="cpu")
            missing, unexpected = m.load_state_dict(sd, strict=False)
            if missing or unexpected:
                raise RuntimeError(f"MuQ-MuLan weights mismatch: {len(missing)} missing, {len(unexpected)} unexpected")
        self.m = m.to(device).eval()

    def __call__(self, x, caption):
        import torch
        y = _mono24(x)
        with torch.no_grad():
            win = self.m(wavs=y.reshape(3, 240000).to(self.dev)).float()
            full = self.m(wavs=y[None].to(self.dev)).float()[0]
            out = {"win": win.cpu().numpy(), "full": full.cpu().numpy()}
            if caption:
                t = self.m(texts=[caption]).float()[0]
                n = lambda v: v / v.norm(dim=-1, keepdim=True)
                out["text"] = t.cpu().numpy()
                out["sim_win"] = (n(win) @ n(t)).cpu().numpy()
                out["sim_full"] = np.float32((n(full) @ n(t)).item())
        return out


class Audiobox:
    def __init__(self, device):
        sys.path[:0] = [str(core.AB_VENDOR), str(core.RM_CODE)]
        try:
            import rich  # noqa: F401  (the vendored utils.py imports tqdm.rich only for a download progress bar)
        except ImportError:
            import types
            import tqdm.std
            sys.modules["tqdm.rich"] = types.SimpleNamespace(tqdm=tqdm.std.tqdm)
        import audiobox_features as ab
        if not (core.AB_MODEL / "model.safetensors").is_file():
            raise FileNotFoundError("pinned Audiobox model directory missing")
        ab.AB_ID = str(core.AB_MODEL)
        self.e = ab.AudioboxEmbedder(device=device, batch_windows=4)

    def __call__(self, x, caption):
        s, e_in, _ = self.e.embed([x.mean(0)], core.SR)
        return {"scores": s[0].numpy().astype(np.float32), "emb_in": e_in[0].numpy().astype(np.float16)}


class Aime:
    def __init__(self, device):
        sys.path.insert(0, str(core.GCCA / "src"))
        from gcca.reward_model.scorer import RewardScorer
        self.sc = RewardScorer(core.GCCA / "outputs/checkpoints/rm/rm_head.pt", device=device,
                               expected_sha256=core.RM_SHA)

    def __call__(self, x, caption):
        r, _, _ = self.sc.score_audio(x.copy(), core.SR)
        r = r.detach().float().cpu().numpy() if hasattr(r, "detach") else np.asarray(r, np.float32)
        if r.shape != (30,) or not np.isfinite(r).all():
            raise ValueError("invalid reward")
        return {"r": r.astype(np.float32)}


EXT = {"signal": Signal, "mert": Mert, "muq": Muq, "audiobox": Audiobox, "aime": Aime}


def cache_path(name, key):
    return core.CACHE / name / f"{key}.npz"


def rows(manifest):
    with open(manifest, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run(manifest, names, device, log):
    """The GPU mutex is taken once, before the first extractor, and held until the last one finishes, so another
    queued GPU job (e.g. Phase IV synthetic runs) cannot slip in between extractors."""
    R = rows(manifest)
    todo_all = {n: [r for r in R if not cache_path(n, r["uid"]).exists()] for n in names}
    gpu = device == "cuda" and any(todo_all[n] for n in names if n != "signal")
    if gpu:
        core.gpu_acquire(OWNER, "Claude evaluation extraction", log)
    try:
        for name in names:
            seen, todo = set(), []
            for r in todo_all[name]:  # rows sharing a cache entry (cf/orig == regen base) are computed once
                if r["uid"] not in seen:
                    seen.add(r["uid"])
                    todo.append(r)
            log(f"{name}: {len(todo)} / {len(R)} to do")
            if not todo:
                continue
            dev = "cpu" if name == "signal" else device
            ext, t0 = EXT[name](dev), time.time()
            (core.CACHE / name).mkdir(parents=True, exist_ok=True)
            for i, r in enumerate(todo):
                if dev == "cuda" and i % 25 == 0:
                    while core.gpu_temp() >= 85:
                        log("GPU >= 85 C; cooling 60 s")
                        time.sleep(60)
                    if core._json().get("owner") not in core.FREE + (OWNER,):
                        raise RuntimeError("yield: the GPU owner file was claimed by another user; rerun resumes")
                p = cache_path(name, r["uid"])
                if p.exists():
                    continue
                x = core.transform(core.load(core.BASE / r["path"]), r["transform"], r["uid"])
                out = EXT_CALL(ext, x, r)
                tmp = p.with_name(p.stem + ".tmp.npz")
                np.savez(tmp, **out)
                os.replace(tmp, p)
                if (i + 1) % 100 == 0:
                    log(f"{name}: {i + 1}/{len(todo)} ({(time.time() - t0) / (i + 1):.2f} s/clip)")
            log(f"{name}: done {len(todo)} in {time.time() - t0:.0f} s")
            ext = None
            if dev == "cuda":
                import torch
                torch.cuda.empty_cache()
    finally:
        if gpu:
            core.gpu_release(OWNER)


def EXT_CALL(ext, x, r):
    return ext(x, r.get("caption", ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(core.ROOT / "results/manifest.csv"))
    ap.add_argument("--extractors", default="signal,mert,muq,audiobox,aime")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    logf = open(core.ROOT / "logs/extract.log", "a", buffering=1, encoding="utf-8")

    def log(m):
        logf.write(f"{time.strftime('%m-%d %H:%M:%S')} {m}\n")

    log(f"start {a.extractors} device={a.device}")
    run(a.manifest, a.extractors.split(","), a.device, log)
    log("all done")


if __name__ == "__main__":
    main()
