"""Objective evaluation suite for the 10-s text-to-music study (study10s).

  python eval10.py --clips <folder with gen10 <id>_k<k>.wav + .json> --out <dir> [--label PROVISIONAL]
                   [--metrics signal,audiobox,clap_unfused,muq,refaudio[,clap_general]] [--device cuda|cpu]
                   [--hw3-clap-csv f] [--mqascore-csv f] [--newrm-csv f] [--captions f.json]

Writes <out>/per_clip.csv (raw values, one row per clip) and <out>/summary.json (mean, SD, n per metric; set-level
FD-VGGish and diversity; versions / sha256 of every evaluator and reused source file). Resumable: per-clip feature
caches under <out>/cache/<group>/ are keyed by the wav sha256.

Existing evaluators are imported, not rewritten (see README.md for definitions):
  signal       TemporalDiffusionNFT/scripts/eval_extension_signal.signal_metrics (keys valid at 10 s) + 10-s body/last-1-s
  audiobox     local_eval_2026-12-14/eval_std/extract.Audiobox (pinned local copy, 16 kHz, one 10-s window)
  clap_unfused gcca ClapScorer, laion/clap-htsat-unfused @ 8fa0f1c (the formal gen10/holdout checkpoint)
  clap_general gcca ClapScorer, laion/larger_clap_general (final_project scorers.py checkpoint) - extra column
  muq          eval_std/extract.Muq loader (OpenMuQ/MuQ-MuLan-large @ 2e01c79), whole-clip audio vs caption
  refaudio     gcca refmetrics.FeatureExtractor (av-benchmark VGGish + hear21passt PaSST), whole 10-s clip; KL-PaSST vs
               the MusicCaps 10-s labelled segment of the same ytid; FD-VGGish pooled frames vs those segments
  clap_hw3 / mqascore / newRM: imported from CSV (example_id,k,value) when available, otherwise empty (N/A).
GPU use goes through the shared laptop lock (eval_std/core.gpu_acquire); CPU-only groups run before the lock is asked.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

EVAL = Path(__file__).resolve().parent
STUDY = EVAL.parent
B = Path(os.environ.get("STUDY10S_BASE", STUDY.parent))
EVAL_STD = Path(os.environ.get("EVAL_STD_ROOT") or (STUDY.parent / "local_2026-12-14" / "evaluation" / "eval_std"
                                                     if (STUDY.parent / "local_2026-12-14" / "evaluation" / "eval_std").is_dir()
                                                     else B / "local_eval_2026-12-14" / "eval_std"))   # public repo: research/local_2026-12-14/evaluation/eval_std
GCCA = B / "gcca_experiment"
TNFT = Path(os.environ.get("TNFT_ROOT") or (STUDY.parents[1] / "temporal_nft" if (STUDY.parents[1] / "temporal_nft").is_dir() else B / "TemporalDiffusionNFT"))   # public repo: temporal_nft/
WEIGHTS = EVAL / "weights"
MUSICCAPS_ZIP = Path(os.environ.get("STUDY10S_MUSICCAPS_ZIP", B / "HW3" / "musiccaps-1.zip"))
MUSICCAPS_ZIP_SHA = "06784ceb9c5da1df9c4a03cb45a4f9d3e111038d70dd98206400bf1d73a241cc"  # gcca eval.yaml archive pin
SR, DUR = 48000, 10
OWNER = "claude-eval10"

CLAP_UNFUSED = ("laion/clap-htsat-unfused", "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a")
CLAP_GENERAL = ("laion/larger_clap_general", "ada0c23a36c4e8582805bb38fec3905903f18b41")
REFCFG = {"torch_hub_dir": str(WEIGHTS / "torch_hub"),
          "vggish": {"sample_rate": 16000, "weights": "vggish-10086976.pth",
                     "weights_sha256": "10086976245803799d9194e9a73d9b6c1549c71d1b80106f5cade5608a561f4b"},
          "passt": {"sample_rate": 32000, "weights": "passt-s-f128-p16-s10-ap.476-swa.pt",
                    "weights_sha256": "302903fa8c4aee817b11dc982da0b29aaf8d11a3e722420476d0a12c9db70c2c"}}

SIG_KEYS = ["rms", "peak", "crest_db", "clipping_ratio", "silence_fraction", "trailing_silence_s",
            "trailing_silent_seconds_1s", "last_active_s", "flatness_all", "hf_ratio_all", "uhf_ratio_all"]
BODY_10S = (1.0, 9.0)  # 10-s body window; the 30-s module's body [5, 25) is empty at 10 s
COLUMNS = (["example_id", "k", "seed", "seed_matches_rule", "arm", "wav", "wav_sha256", "duration_s", "gen_gpu",
            "inference_s"]
           + [f"sig_{k}" for k in SIG_KEYS] + ["sig_body_db_10s", "sig_last1_db", "sig_last1_rel_db_10s"]
           + ["ab_CE", "ab_CU", "ab_PC", "ab_PQ",
              "clap_laion_unfused", "clap_laion_larger_general", "clap_hw3_music_audioset",
              "muq_mulan", "kl_passt_softmax", "kl_passt_sigmoid_avbench", "mqascore", "newRM",
              "ref_ytid", "ref_found", "gen10_oldRM_mean", "gen10_CLAP_center10s"])
METRIC_COLS = [c for c in COLUMNS if c.startswith(("sig_", "ab_", "clap_", "muq_", "kl_", "mqascore", "newRM",
                                                   "inference_s", "gen10_"))]
INFER_KEYS = ("inference_s", "inference_seconds", "infer_seconds", "gen_seconds", "generation_seconds", "elapsed_s")
GPU_GROUPS = ("audiobox", "clap_unfused", "clap_general", "muq", "refaudio")


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(chunk), b""):
            h.update(c)
    return h.hexdigest()


def _path(p):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


# ------------------------------------------------------------------ inputs
def load_wave(path, duration=DUR):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SR or x.shape[0] != int(SR * duration) or not np.isfinite(x).all():
        raise ValueError(f"{path}: expected {duration} s at {SR} Hz, got sr={sr} samples={x.shape[0]}")
    x = x.T
    return np.repeat(x, 2, 0) if x.shape[0] == 1 else x[:2]


def prompt_table(captions_json=None):
    """example_id -> {caption, ytid}. Default: the gcca prompt manifests through splits10.load (refuses the frozen set)."""
    if captions_json:
        d = json.loads(Path(captions_json).read_text(encoding="utf-8"))
        return {k: (v if isinstance(v, dict) else {"caption": v, "ytid": None}) for k, v in d.items()}
    _path(STUDY / "code")
    from splits10 import load
    out = {}
    for name in ("gradient_eval", "policy_train"):
        for p in load(GCCA, name):
            out[p["example_id"]] = {"caption": p["caption"], "ytid": p.get("ytid")}
    return out


def gen_seed_rule(example_id, k):
    try:
        _path(STUDY / "code")
        from splits10 import gen_seed
        return gen_seed(example_id, k)
    except Exception:
        return None


def discover(clips):
    rows = []
    for j in sorted(Path(clips).glob("*_k*.json")):
        meta = json.loads(j.read_text(encoding="utf-8"))
        if not {"example_id", "k"} <= set(meta):
            continue
        wav = j.with_suffix(".wav")
        if not wav.is_file():
            raise FileNotFoundError(f"{wav} missing for {j.name}")
        rows.append((meta, wav))
    if not rows:
        raise SystemExit(f"no <id>_k<k>.json + .wav pairs in {clips}")
    return rows


def read_csv_values(path):
    """CSV with columns example_id,k,<value> -> {(id, k): float}; the value column is the third one."""
    if not path:
        return None
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        head = next(r)
        for row in r:
            out[(row[0], int(row[1]))] = float(row[2]) if row[2] != "" else math.nan
    return out


# ------------------------------------------------------------------ evaluators
class Signal:
    def __init__(self):
        _path(TNFT / "scripts")
        import eval_extension_signal as es
        self.es = es

    def __call__(self, x, caption, ref):
        m = self.es.signal_metrics(x, SR)
        out = {f"sig_{k}": float(m[k]) for k in SIG_KEYS}
        body = float(self.es.level_db(x, SR, *BODY_10S))
        last1 = float(self.es.level_db(x, SR, DUR - 1.0, float(DUR)))
        out.update(sig_body_db_10s=body, sig_last1_db=last1, sig_last1_rel_db_10s=last1 - body)
        return out

    ident = f"signal|keys={','.join(SIG_KEYS)}|body={BODY_10S}"


def _eval_std():
    _path(EVAL_STD)
    import core  # noqa: F401  (sets HF offline; shared lock helpers)
    import extract
    return extract


class Audiobox:
    def __init__(self, device):
        ex = _eval_std()
        self.e = ex.Audiobox(device)
        pin = ex.core.AB_MODEL / "model.sha256"
        self.ident = "audiobox|" + (pin.read_text().split()[0] if pin.is_file() else str(ex.core.AB_MODEL))

    def __call__(self, x, caption, ref):
        s = self.e(x, caption)["scores"]  # CE CU PC PQ (eval_std/extract docstring, audiobox_features order)
        return {"ab_CE": float(s[0]), "ab_CU": float(s[1]), "ab_PC": float(s[2]), "ab_PQ": float(s[3])}


def _hf_snapshot(repo, rev):
    for cache in (WEIGHTS / "hf", Path.home() / ".cache" / "huggingface" / "hub"):
        p = cache / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
        if (p / "config.json").is_file():
            return p
    raise FileNotFoundError(f"{repo}@{rev} not in {WEIGHTS / 'hf'} or the user HF cache (no implicit download)")


class Clap:
    def __init__(self, device, repo_rev, column):
        _path(GCCA / "src")
        from gcca.evaluation.clap import ClapScorer
        self.snap = _hf_snapshot(*repo_rev)
        self.c = ClapScorer(str(self.snap), None, device=device)
        if self.c.window_samples != SR * DUR:
            raise RuntimeError(f"CLAP window {self.c.window_samples} != 10 s at 48 kHz")
        self.col, self._t = column, {}
        self.ident = f"clap|{repo_rev[0]}@{repo_rev[1]}|whole10s"

    def __call__(self, x, caption, ref):
        if caption not in self._t:
            self._t[caption] = self.c.text([caption])[0]
        a = self.c.audio([x.mean(0).astype(np.float32)])[0]  # whole 10-s clip = exactly one CLAP window
        return {self.col: float(a @ self._t[caption])}, {"emb": a.numpy().astype(np.float32)}


class Muq:
    def __init__(self, device):
        ex = _eval_std()
        self.ex, self.m, self.dev = ex, ex.Muq(device).m, device
        self.ident = f"muq|{ex.Muq.ID}@{ex.Muq.REV}|whole10s"

    def __call__(self, x, caption, ref):
        import torch
        y = self.ex._mono24(x)
        with torch.no_grad():
            a = self.m(wavs=y[None].to(self.dev)).float()[0]
            t = self.m(texts=[caption]).float()[0]
        a, t = a / a.norm(), t / t.norm()
        return {"muq_mulan": float(a @ t)}, {"emb": a.cpu().numpy().astype(np.float32)}


class RefAudio:
    """VGGish frames + PaSST logits of the whole 10-s clip (gcca refmetrics, window=None, seconds=10)."""

    def __init__(self, device):
        _path(WEIGHTS / "site")  # timm==1.0.30 (--target, no deps), as gcca third_party/metrics/site
        _path(GCCA / "src")
        from gcca.evaluation import refmetrics
        self.rm = refmetrics
        self.fx = refmetrics.FeatureExtractor(REFCFG, device=device)
        self.ident = ("refaudio|whole_clip_10s_v1|" + REFCFG["vggish"]["weights_sha256"] + "|"
                      + REFCFG["passt"]["weights_sha256"])

    def features(self, mono, sr):
        return self.fx(mono, sr, None, float(DUR))

    def __call__(self, x, caption, ref):
        f = self.features(x.mean(0), SR)
        return {}, {"vggish": f["vggish"].astype(np.float32), "passt_logits": f["passt_logits"].astype(np.float32)}


class MusicCapsRef:
    def __init__(self, path=MUSICCAPS_ZIP):
        self.path = Path(path)
        self.z = zipfile.ZipFile(self.path) if self.path.is_file() else None
        self.names = set(self.z.namelist()) if self.z else set()
        st = self.path.stat() if self.z else None
        self.ident = f"{self.path}|{st.st_size}|{int(st.st_mtime)}" if st else "missing"

    def mono(self, ytid):
        n = f"audio_mp3/{ytid}.mp3"
        if not ytid or n not in self.names:
            return None
        x, sr = sf.read(io.BytesIO(self.z.read(n)), dtype="float32", always_2d=True)
        return x.mean(1), int(sr)


# ------------------------------------------------------------------ set-level metrics
def mean_pairwise_cos_dist(E):
    """1 - mean off-diagonal cosine similarity.  Same formula as eval_std's metrics.mean_pairwise_cos_dist (inlined in the
    public copy so that this file does not need the private eval_std package)."""
    E = np.asarray(E, np.float64)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    C = E @ E.T
    n = len(E)
    return float(1 - (C.sum() - n) / (n * (n - 1)))


def diversity(keys, emb):
    """keys: list of (example_id, k); emb: [n, d]. across_prompts = mean over k of the mean pairwise cosine distance
    between clips of different prompts with that k; within_prompt = mean over prompts of the mean pairwise cosine
    distance among that prompt's k clips (needs >= 2 clips per prompt)."""
    keys, emb = list(keys), np.asarray(emb, np.float64)
    by_k, by_p = {}, {}
    for i, (e, k) in enumerate(keys):
        by_k.setdefault(k, []).append(i)
        by_p.setdefault(e, []).append(i)
    ak = [mean_pairwise_cos_dist(emb[ix]) for ix in by_k.values() if len(ix) >= 2]
    wp = [mean_pairwise_cos_dist(emb[ix]) for ix in by_p.values() if len(ix) >= 2]
    return {"across_prompts": float(np.mean(ak)) if ak else None, "across_prompts_n_k": len(ak),
            "within_prompt": float(np.mean(wp)) if wp else None, "within_prompt_n_prompts": len(wp)}


def describe(v):
    v = np.asarray([x for x in v if x is not None and x == x], np.float64)
    return {"mean": float(v.mean()) if v.size else None,
            "sd": float(v.std(ddof=1)) if v.size > 1 else None, "n": int(v.size)}


# ------------------------------------------------------------------ provenance
def provenance(groups):
    src = {"eval10.py": EVAL / "eval10.py",
           "eval_std/core.py": EVAL_STD / "core.py", "eval_std/extract.py": EVAL_STD / "extract.py",
           "eval_std/metrics.py": EVAL_STD / "metrics.py",
           "TNFT/scripts/eval_extension_signal.py": TNFT / "scripts" / "eval_extension_signal.py",
           "gcca/evaluation/clap.py": GCCA / "src/gcca/evaluation/clap.py",
           "gcca/evaluation/refmetrics.py": GCCA / "src/gcca/evaluation/refmetrics.py",
           "gcca/evaluation/metrics.py": GCCA / "src/gcca/evaluation/metrics.py",
           "gcca/common.py": GCCA / "src/gcca/common.py",
           "final_project/rm/audiobox_features.py": B / "final_project" / "rm" / "audiobox_features.py",
           "study10s/code/splits10.py": STUDY / "code" / "splits10.py"}
    out = {"sources_sha256": {k: sha256(p) for k, p in src.items() if p.is_file()}, "evaluators": {}, "packages": {}}
    try:
        _path(EVAL_STD)
        import core
        abv = sorted((core.AB_VENDOR / "audiobox_aesthetics").rglob("*.py"))
        h = hashlib.sha256()
        for f in abv:
            h.update(str(f.relative_to(core.AB_VENDOR)).replace("\\", "/").encode() + b"\0" + sha256(f).encode())
        out["sources_sha256"]["audiobox_aesthetics vendor (*.py, combined)"] = h.hexdigest()
    except Exception as e:
        out["sources_sha256"]["audiobox_aesthetics vendor"] = f"unavailable: {e}"
    if "refaudio" in groups:
        try:
            out["sources_sha256"]["gcca third_party/metrics (vendored av_bench + hear21passt)"] = _rm().vendored_sources()
        except Exception as e:
            out["sources_sha256"]["gcca third_party/metrics"] = f"unavailable: {e}"
    for pkg in ("numpy", "scipy", "soundfile", "torch", "torchaudio", "transformers", "muq", "timm",
                "audiobox_aesthetics"):
        try:
            out["packages"][pkg] = importlib.metadata.version(pkg)
        except Exception:
            out["packages"][pkg] = None
    if (WEIGHTS / "site").is_dir():
        out["packages"]["timm(eval/weights/site)"] = next((p.name for p in (WEIGHTS / "site").glob("timm-*.dist-info")), None)
    ev = out["evaluators"]
    ev["signal"] = {"definition": "eval_extension_signal.signal_metrics keys " + ",".join(SIG_KEYS)
                    + f"; body_db_10s = level [{BODY_10S[0]}, {BODY_10S[1]}) s; last1 = [9, 10) s"}
    if "audiobox" in groups:
        try:
            _path(EVAL_STD)
            import core
            ev["audiobox"] = {"model_dir": str(core.AB_MODEL),
                              "model_sha256": sha256(core.AB_MODEL / "model.safetensors"), "vendor": str(core.AB_VENDOR)}
        except Exception as e:
            ev["audiobox"] = {"error": f"{type(e).__name__}: {e}"}
    for g, rr in (("clap_unfused", CLAP_UNFUSED), ("clap_general", CLAP_GENERAL)):
        if g in groups:
            try:
                snap = _hf_snapshot(*rr)
                w = next((p for p in (snap / "model.safetensors", snap / "pytorch_model.bin") if p.exists()), None)
                if w is None:
                    raise FileNotFoundError(f"no weights file in {snap}")
                ev[g] = {"repo": rr[0], "revision": rr[1], "weights": w.name, "weights_sha256": sha256(w)}
            except Exception as e:
                ev[g] = {"repo": rr[0], "revision": rr[1], "error": f"{type(e).__name__}: {e}"}
    if "muq" in groups:
        try:
            snap = _hf_snapshot("OpenMuQ/MuQ-MuLan-large", "2e01c796b71dca71b45251384c04cd7b237c9020")
            ev["muq"] = {"repo": "OpenMuQ/MuQ-MuLan-large", "revision": snap.name,
                         "weights_sha256": sha256(snap / "pytorch_model.bin")}
        except Exception as e:
            ev["muq"] = {"error": str(e)}
    if "refaudio" in groups:
        ev["refaudio"] = {k: {"weights": REFCFG[k]["weights"], "weights_sha256_pinned": REFCFG[k]["weights_sha256"]}
                          for k in ("vggish", "passt")}
        ev["refaudio"]["version"] = ("whole_clip_10s_v1: mono, DC removed, resample 16 k / 32 k, exactly 10 s, no "
                                     "window (the standard refmetrics version crops [5, 15) of a 20-s track; unchanged, "
                                     "not used for 10-s clips)")
        ev["refaudio"]["reference"] = {"zip": str(MUSICCAPS_ZIP),
                                       "zip_sha256": sha256(MUSICCAPS_ZIP) if MUSICCAPS_ZIP.is_file() else None,
                                       "zip_sha256_pinned_gcca": MUSICCAPS_ZIP_SHA}
    return out


# ------------------------------------------------------------------ main
CACHE_META = ("wav_sha256", "ident", "caption_sha256", "values")


def run_group(name, ev, clips, prompts, out, refs, log):
    """Per-clip values (and cached arrays) for one evaluator group. A cache entry is reused only if the wav sha256,
    the evaluator identity (model id / revision / weights pin / definition version) and the caption sha256 all match."""
    cdir = out / "cache" / name
    cdir.mkdir(parents=True, exist_ok=True)
    vals, arrs = {}, {}
    for meta, wav, wsha in clips:
        key = (meta["example_id"], int(meta["k"]))
        cf = cdir / f"{key[0]}_k{key[1]}.npz"
        caption = prompts.get(key[0], {}).get("caption", "")
        csha = hashlib.sha256(caption.encode("utf-8")).hexdigest()
        if cf.is_file():
            z = np.load(cf, allow_pickle=False)
            if "ident" in z.files and (str(z["wav_sha256"]), str(z["ident"]), str(z["caption_sha256"])) == \
                    (wsha, ev.ident, csha):
                vals[key] = json.loads(str(z["values"]))
                arrs[key] = {k: z[k] for k in z.files if k not in CACHE_META}
                continue
        x = load_wave(wav)
        r = ev(x, caption, None)
        v, a = r if isinstance(r, tuple) else (r, {})
        tmp = cf.with_suffix(".tmp.npz")
        np.savez(tmp, wav_sha256=wsha, ident=ev.ident, caption_sha256=csha, values=json.dumps(v), **a)
        os.replace(tmp, cf)
        vals[key], arrs[key] = v, a
    log(f"{name}: {len(vals)} clips")
    return vals, arrs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="PROVISIONAL")
    ap.add_argument("--metrics", default="signal,audiobox,clap_unfused,muq,refaudio")  # clap_general: opt-in extra
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--captions", help="JSON {example_id: caption or {caption, ytid}} (synthetic tests)")
    ap.add_argument("--hw3-clap-csv"), ap.add_argument("--mqascore-csv"), ap.add_argument("--newrm-csv")
    ap.add_argument("--duration", type=float, default=DUR)
    a = ap.parse_args(argv)
    if a.duration != DUR:
        raise SystemExit("eval10 is for 10-s clips only")
    groups = [g.strip() for g in a.metrics.split(",") if g.strip()]
    unknown = set(groups) - {"signal", *GPU_GROUPS}
    if unknown:
        raise SystemExit(f"unknown metric group(s) {sorted(unknown)}; known: signal, {', '.join(GPU_GROUPS)}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "eval10.log", "a", encoding="utf-8")

    def log(s):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {s}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    try:
        return _run(a, groups, out, log)
    finally:
        logf.close()


def _run(a, groups, out, log):

    prompts = prompt_table(a.captions)
    clips = [(m, w, sha256(w)) for m, w in discover(a.clips)]
    for m, w, wsha in clips:
        load_wave(w)  # validate every clip before any model is loaded
        if m["example_id"] not in prompts:
            raise SystemExit(f"no caption for {m['example_id']}")
        if m.get("wav_sha256") and m["wav_sha256"] != wsha:  # gen10 Phase 17b manifest fields
            raise SystemExit(f"{w.name}: wav sha256 differs from its JSON (file changed after generation)")
        cap = prompts[m["example_id"]]["caption"]
        if m.get("prompt_sha256") and m["prompt_sha256"] != hashlib.sha256(cap.encode("utf-8")).hexdigest():
            raise SystemExit(f"{w.name}: caption used here differs from the one it was generated with")
    log(f"{len(clips)} clips from {a.clips}; groups {groups}; label {a.label}")

    results, arrays, na = {}, {}, {}
    if "signal" in groups:
        results["signal"], _ = run_group("signal", Signal(), clips, prompts, out, None, log)
    gpu = [g for g in groups if g in GPU_GROUPS]
    refs = MusicCapsRef()
    ref_feats = {}
    if gpu:
        core = None
        if a.device.startswith("cuda"):
            _path(EVAL_STD)
            import core
            log("acquiring laptop GPU lock (waits politely while another owner holds it)")
            core.gpu_acquire(OWNER, "study10s eval10 (objective metrics)", log=log, poll=60)
            log("GPU lock acquired")
        try:
            import torch
            for g in gpu:
                try:
                    ev = {"audiobox": lambda: Audiobox(a.device),
                          "clap_unfused": lambda: Clap(a.device, CLAP_UNFUSED, "clap_laion_unfused"),
                          "clap_general": lambda: Clap(a.device, CLAP_GENERAL, "clap_laion_larger_general"),
                          "muq": lambda: Muq(a.device),
                          "refaudio": lambda: RefAudio(a.device)}[g]()
                except Exception as e:
                    na[g] = f"evaluator could not be loaded: {type(e).__name__}: {e}"
                    log(f"{g}: N/A ({na[g]})")
                    continue
                results[g], arrays[g] = run_group(g, ev, clips, prompts, out, None, log)
                if g == "refaudio":
                    ytids = sorted({prompts[m["example_id"]].get("ytid") for m, _, _ in clips} - {None})
                    for y in ytids:
                        cf = out / "cache" / "musiccaps_ref" / f"{y}.npz"
                        cf.parent.mkdir(parents=True, exist_ok=True)
                        if cf.is_file():
                            z = np.load(cf)
                            if "ident" in z.files and str(z["ident"]) == refs.ident + "|" + ev.ident:
                                ref_feats[y] = {"vggish": z["vggish"], "passt_logits": z["passt_logits"]}
                                continue
                        mono = refs.mono(y)
                        if mono is None:
                            continue
                        f = ev.features(*mono)
                        f = {"vggish": f["vggish"].astype(np.float32), "passt_logits": f["passt_logits"].astype(np.float32)}
                        tmp = cf.with_suffix(".tmp.npz")
                        np.savez(tmp, ident=refs.ident + "|" + ev.ident, **f)
                        os.replace(tmp, cf)
                        ref_feats[y] = f
                    log(f"MusicCaps references: {len(ref_feats)} of {len(ytids)} ytids found in {MUSICCAPS_ZIP.name}")
                del ev
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        finally:
            if core is not None:
                core.gpu_release(OWNER)
                log("GPU lock released")

    imports = {"clap_hw3_music_audioset": read_csv_values(a.hw3_clap_csv), "mqascore": read_csv_values(a.mqascore_csv),
               "newRM": read_csv_values(a.newrm_csv)}
    rows = []
    for meta, wav, wsha in clips:
        key = (meta["example_id"], int(meta["k"]))
        p = prompts[key[0]]
        rule = gen_seed_rule(*key)
        r = {c: "" for c in COLUMNS}
        r.update(example_id=key[0], k=key[1], seed=meta.get("seed", ""),
                 seed_matches_rule="" if rule is None or "seed" not in meta else int(meta["seed"] == rule),
                 arm=meta.get("arm", ""), wav=wav.name, wav_sha256=wsha, duration_s=DUR, gen_gpu=meta.get("gpu", ""),
                 inference_s=next((meta[k] for k in INFER_KEYS if k in meta), ""),
                 gen10_oldRM_mean=meta.get("oldRM_mean", ""), gen10_CLAP_center10s=meta.get("CLAP_center10s", ""),
                 ref_ytid=p.get("ytid") or "")
        for g in results:
            r.update(results[g].get(key, {}))
        y = p.get("ytid")
        if "refaudio" in arrays and key in arrays["refaudio"]:
            r["ref_found"] = int(y in ref_feats)
            if y in ref_feats:
                rl, gl = ref_feats[y]["passt_logits"][None], arrays["refaudio"][key]["passt_logits"][None]
                r["kl_passt_softmax"] = float(_rm().kl_softmax_pairs(rl, gl)[0])
                r["kl_passt_sigmoid_avbench"] = float(_rm().kl_sigmoid_avbench_pairs(rl, gl)[0])
        for col, d in imports.items():
            if d is not None and key in d:
                r[col] = d[key]
        rows.append(r)
    with open(out / "per_clip.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)

    def col(c):
        return [float(r[c]) for r in rows if r[c] != ""]

    summary = {"label": a.label, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "clips_dir": str(Path(a.clips).resolve()),
               "n_clips": len(rows), "n_prompts": len({r["example_id"] for r in rows}), "groups": groups,
               "metrics": {c: describe(col(c)) for c in METRIC_COLS}, "set_metrics": {}, "not_available": dict(na)}
    if not any(r["inference_s"] != "" for r in rows):
        summary["not_available"]["inference_s"] = ("no inference-time field (" + ", ".join(INFER_KEYS) + ") in the clip "
                                                   "JSON (gen10.py writes generation_seconds since Phase 17b; older rows lack it)")
    for c, d in imports.items():
        if d is None:
            summary["not_available"][c] = {"clap_hw3_music_audioset":
                "HW3 checkpoint music_audioset_epoch_15_esc_90.14.pt (2.35 GB) is not on this machine and exceeds the "
                "~2 GB download cap; laion_clap package not installed. Supply --hw3-clap-csv (example_id,k,score) "
                "computed with HW3/scripts/run_clap.py's protocol.",
                "mqascore": "MQAScore code is vendored (HW3/vendor/MQAScore) but its LALM weights (Qwen3-Omni-30B or "
                "Music Flamingo, tens of GB, >=24 GB GPU) are not local; supply --mqascore-csv from the cluster.",
                "newRM": "placeholder: the new team reward model has not been delivered."}[c]
    emb = {"clap_laion_unfused": arrays.get("clap_unfused"), "clap_laion_larger_general": arrays.get("clap_general"),
           "muq_mulan": arrays.get("muq")}
    if arrays.get("refaudio"):
        emb["vggish_clipmean"] = {k: {"emb": v["vggish"].mean(0)} for k, v in arrays["refaudio"].items()}
    div = {}
    for name, d in emb.items():
        if d:
            keys = sorted(d)
            div[name] = diversity(keys, np.stack([d[k]["emb"] for k in keys]))
    summary["set_metrics"]["diversity_mean_pairwise_cosine_distance"] = div
    if arrays.get("refaudio"):
        gen_keys = [k for k in sorted(arrays["refaudio"]) if prompts[k[0]].get("ytid") in ref_feats]
        used = sorted({prompts[k[0]].get("ytid") for k in gen_keys})
        if len(used) >= 2:
            gen = np.concatenate([arrays["refaudio"][k]["vggish"] for k in gen_keys])
            ref = np.concatenate([ref_feats[y]["vggish"] for y in used])
            summary["set_metrics"]["fd_vggish_whole10s"] = {
                "value": _rm().fad(gen, ref),
                "label": f"FD on {len(gen_keys)} clips, not standard FAD (small-n FD is biased upward and unreliable)",
                "n_gen_clips": len(gen_keys), "n_gen_clips_without_reference": len(arrays["refaudio"]) - len(gen_keys),
                "n_gen_frames": int(len(gen)), "n_ref_clips": len(used),
                "n_ref_frames": int(len(ref)),
                "reference_set": "MusicCaps 10-s labelled segments (course archive HW3/musiccaps-1.zip) of the "
                                 "evaluated prompts' ytids, one per prompt",
                "version": "whole_clip_10s_v1"}
        else:
            summary["not_available"]["fd_vggish_whole10s"] = "fewer than 2 MusicCaps reference clips found"
        if not used:
            summary["not_available"]["kl_passt"] = "no MusicCaps reference clip for these prompts (needs ytid in archive)"
    summary["provenance"] = provenance(groups)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"wrote {out / 'per_clip.csv'} and summary.json")
    return summary


def _rm():
    _path(WEIGHTS / "site")
    _path(GCCA / "src")
    from gcca.evaluation import refmetrics
    return refmetrics


if __name__ == "__main__":
    main()
