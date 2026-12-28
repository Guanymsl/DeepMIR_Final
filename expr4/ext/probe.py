"""X05_m3probe (owner: inference/eval): deterministic perturbations of D100 references and X01 base CFG-1 clips,
scored with M3 and CLAP (+ spectral), paired against the identity condition (PREREG section 1).

Every operation acts on the source at its own sample rate (references 44.1 kHz PCM_16, generated clips 48 kHz float),
per channel, on the whole 10-s clip, in float64, and is written as float32 WAV with train.write_wav (no gain staging,
no clipping). Sources are only read.
  identity          the source, re-written as float32 (exact for PCM_16 and float sources)
  lp<fc>            zero-phase FFT brick-wall low-pass with a raised-cosine transition 100 Hz wide centred on fc:
                    H(f) = 1 for f <= fc-50, 0.5(1 + cos(pi (f - fc + 50) / 100)) for fc-50 < f < fc+50, 0 above
                    (rFFT of the full clip, H applied to the bins, irFFT to the original length; H(fc) = 0.5)
  hp<fc>            the complementary filter, H_hp = 1 - H_lp(fc)
  gain_m20 / m6     x * 10^(g/20)
  peaknorm_m1       x * 10^(-1/20) / max|x| (all-zero input unchanged)
  keep<T>           first T s unchanged, zeros after
  zeros             all samples 0
  snr<S>            x + n, n white Gaussian per channel, var(n) = mean(x^2) / 10^(S/10) (power over the whole clip,
                    both channels), noise generator seeded with seed_for("expr4x_probe", condition, source key)
  noise_m20         white Gaussian noise alone at RMS 0.1 (-20 dBFS RMS), seeded as above
  reverse           time reversal
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import common as C

CONDITIONS = (["identity"] + [f"lp{f}" for f in (8000, 6000, 4000, 2000, 1000, 500)] + ["hp200", "hp1000"]
              + ["gain_m20", "gain_m6", "peaknorm_m1"] + ["keep7.5", "keep5", "keep2.5"] + ["zeros"]
              + ["snr30", "snr10", "snr0"] + ["noise_m20", "reverse"])
TAPER_HZ = 100.0


def lowpass_gain(freqs: np.ndarray, fc: float, width: float = TAPER_HZ) -> np.ndarray:
    lo, hi = fc - width / 2, fc + width / 2
    h = np.zeros_like(freqs, dtype=np.float64)
    h[freqs <= lo] = 1.0
    mid = (freqs > lo) & (freqs < hi)
    h[mid] = 0.5 * (1.0 + np.cos(np.pi * (freqs[mid] - lo) / width))
    return h


def fft_filter(x: np.ndarray, sr: int, fc: float, kind: str) -> np.ndarray:
    n = x.shape[-1]
    X = np.fft.rfft(x.astype(np.float64), axis=-1)
    h = lowpass_gain(np.fft.rfftfreq(n, 1.0 / sr), fc)
    if kind == "hp":
        h = 1.0 - h
    return np.fft.irfft(X * h, n=n, axis=-1)


def perturb(x: np.ndarray, sr: int, cond: str, key: str) -> np.ndarray:
    """x [C, N] float -> perturbed float64 [C, N] (deterministic in (cond, key))."""
    x = np.asarray(x, np.float64)
    if cond == "identity":
        return x.copy()
    if cond.startswith("lp"):
        return fft_filter(x, sr, float(cond[2:]), "lp")
    if cond.startswith("hp"):
        return fft_filter(x, sr, float(cond[2:]), "hp")
    if cond.startswith("gain_m"):
        return x * 10 ** (-float(cond[6:]) / 20)
    if cond == "peaknorm_m1":
        p = np.abs(x).max()
        return x * (10 ** (-1 / 20) / p) if p > 0 else x.copy()
    if cond.startswith("keep"):
        y = x.copy()
        y[:, int(round(float(cond[4:]) * sr)):] = 0.0
        return y
    if cond == "zeros":
        return np.zeros_like(x)
    rng = np.random.default_rng(C.seed_for("expr4x_probe", cond, key))
    if cond.startswith("snr"):
        p = float(np.mean(x ** 2))
        return x + rng.standard_normal(x.shape) * np.sqrt(p / 10 ** (float(cond[3:]) / 10))
    if cond == "noise_m20":
        return rng.standard_normal(x.shape) * 0.1
    if cond == "reverse":
        return x[:, ::-1].copy()
    raise ValueError(f"unknown perturbation {cond!r}")


def sources(cfg: dict, exp: dict, dev: list[dict], out: Path, log, policy=None) -> list[dict]:
    """[{kind: ref | base, prompt_id, path, sha256}]: D100 references + X01 base CFG-1 50-step k0 clips (sha-checked
    from the X01 manifest; generated here with the same seeds through gen_set when X01 has none)."""
    from ext import gen as G
    src = [{"kind": "ref", "prompt_id": r["sample_id"], "path": r["reference_path"], "sha256": r["reference_sha256"]}
           for r in dev]
    if not exp.get("generated_sources", True):
        return src
    x01 = exp.get("x01", "X01_cfg_1v7")
    man = C.path(cfg, "ext", x01, "manifest.csv")
    want = {r["sample_id"] for r in dev}
    have = {}
    if man.is_file():
        for r in C.read_csv(man):
            if r["model"] == "base" and G.fmt_cfg(r["cfg_scale"]) == "1" and int(r["steps"]) == 50 and int(r["k"]) == 0 \
                    and r["prompt_id"] in want:
                have[r["prompt_id"]] = r
    bad = G.verify_manifest(cfg, list(have.values()))
    for p in bad:
        have = {k: v for k, v in have.items() if v["path"] != p}
    missing = [r for r in dev if r["sample_id"] not in have]
    if missing:
        log(f"X01 base CFG-1 clips: {len(have)} found, {len(missing)} generated here (same seeds)")
        items = [{"model": "base", "prompt_id": r["sample_id"], "caption": r["gen_prompt"], "k": 0, "cfg_scale": 1.0,
                  "steps": 50, "block": "probe_source"} for r in missing]
        own = G.gen_set(cfg, items, Path(out) / "source", policy=policy, log=log)
        for r in G.manifest_rows(own, items):
            have[r["prompt_id"]] = r
    return src + [{"kind": "base", "prompt_id": r["sample_id"], "path": have[r["sample_id"]]["path"],
                   "sha256": have[r["sample_id"]]["sha256"]} for r in dev]


def write_probes(cfg: dict, srcs: list[dict], conds: list[str], out: Path, log) -> Path:
    """Perturbed audio under out/audio/<kind>/<cond>/<prompt_id>.wav + out/probe_manifest.csv (restartable)."""
    import torch
    import train as T
    from ext.score import load_wave
    fields = ["model", "prompt_id", "k", "cfg_scale", "steps", "path", "sha256", "gen_seconds", "block", "source_path",
              "source_sha256", "condition", "sr"]
    man = Path(out) / "probe_manifest.csv"
    have = {(r["model"], r["prompt_id"]): r for r in (C.read_csv(man) if man.is_file() else [])}
    rows = []
    n_new = 0
    for s in srcs:
        sp = C.root(cfg) / s["path"]
        if C.sha256_file(sp) != s["sha256"]:
            raise RuntimeError(f"probe source {s['path']} differs from its recorded sha256")
        x = sr = None
        for cond in conds:
            model = f"{s['kind']}:{cond}"
            wp = Path(out) / "audio" / s["kind"] / cond / f"{s['prompt_id']}.wav"
            prev = have.get((model, s["prompt_id"]))
            if prev and wp.is_file() and prev["source_sha256"] == s["sha256"] and C.sha256_file(wp) == prev["sha256"]:
                rows.append(prev)
                continue
            if x is None:
                x, sr = load_wave(sp)
            y = perturb(x, sr, cond, f"{s['kind']}:{s['prompt_id']}")
            sha = T.write_wav(wp, torch.from_numpy(y.astype(np.float32)), sr, "FLOAT")
            rows.append({"model": model, "prompt_id": s["prompt_id"], "k": 0, "cfg_scale": "", "steps": "",
                         "path": C.rel(cfg, wp), "sha256": sha, "gen_seconds": "", "block": s["kind"],
                         "source_path": s["path"], "source_sha256": s["sha256"], "condition": cond, "sr": sr})
            n_new += 1
    C.write_csv(man, rows, fields)
    log(f"probes: {len(rows)} clips ({n_new} written)")
    return man


def run(cfg: dict, exp: dict, out: Path, log, policy=None) -> dict:
    from ext import check, is_limited, limit_rows, result
    from ext import devset as DV
    from ext import score as S
    out = Path(out)
    paths = DV.dev_paths(cfg) if not exp.get("_dev_paths") else exp["_dev_paths"]
    dev = limit_rows(cfg, DV.load_dev(paths), exp.get("prompts"))
    conds = list(exp.get("conditions") or CONDITIONS)
    unknown = [c for c in conds if c not in CONDITIONS]
    if unknown:
        raise ValueError(f"unknown conditions {unknown}")
    if "identity" not in conds:
        conds = ["identity"] + conds
    srcs = sources(cfg, exp, dev, out, log, policy)
    man = write_probes(cfg, srcs, conds, out, log)
    metrics = tuple(exp.get("metrics", ("m3", "clap", "spectral")))
    S.score_set(cfg, man, out, refs=None, metrics=metrics, group_by=("model",), prompts=DV.prompts_of(dev), log=log)
    per = C.read_csv(out / "per_clip.csv")
    bs = S.boot_cfg(cfg)
    kinds = sorted({s["kind"] for s in srcs})
    analysis = {"conditions": conds, "taper_hz": TAPER_HZ, "paired_vs_identity": {}}
    for kind in kinds:
        base = [r for r in per if r["model"] == f"{kind}:identity"]
        for cond in conds:
            if cond == "identity":
                continue
            a = [r for r in per if r["model"] == f"{kind}:{cond}"]
            analysis["paired_vs_identity"][f"{kind}:{cond}"] = {
                m: S.paired(a, base, m, n_boot=int(bs["n"]), seed=int(bs["seed"]))
                for m in ("m3", "clap", "centroid_hz") if any(r.get(m) not in ("", None) for r in a)}
    C.write_json(out / "analysis.json", analysis)
    failed = []
    n_src = len(srcs)
    check(failed, "scores_finite", all(r.get(m) not in ("", None) and np.isfinite(float(r[m]))
                                       for r in per for m in metrics if m in ("m3", "clap")))
    expected = {"sources": len(dev) * len(kinds), "probe_clips": len(dev) * len(kinds) * len(conds),
                "scored": len(dev) * len(kinds) * len(conds)}
    counts = {"sources": n_src, "probe_clips": len(C.read_csv(man)), "scored": len(per)}
    pre = exp.get("expected") or {}
    if pre and not is_limited(cfg) and len(dev) == int(exp.get("dev_n", 100)):
        check(failed, "design_matches_prereg", all(expected[k] == int(v) for k, v in pre.items() if k in expected))
    return result(counts, expected, failed, [], outputs=[man, out / "per_clip.csv", out / "set_metrics.json",
                                                          out / "analysis.json"])
