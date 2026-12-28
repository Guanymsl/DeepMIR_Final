"""Acceptance checks for a reward model before it may drive the 10-s study (A3 / A1 training, Best-of-N selection).

Run when the team RM arrives (after filling rm/team_rm_fields.json and implementing TeamRM):
    python rm_validation.py --adapter team --fields team_rm_fields.json --pairs aime_test --probes aime_test \
        --out <dir> --freeze
Harness smoke with the old RM (REFERENCE, not the main line) or the mock:
    python rm_validation.py --adapter old_aime_reference --fields fields/old_aime_rm_fields.json --out <dir>
    python rm_validation.py --adapter mock --fields fields/mock_rm_fields.json --pairs csv:<pairs.csv> ...
Verify a frozen RM later (exit code 1 on any mismatch):
    python rm_validation.py --adapter team --verify-freeze <dir>/FREEZE.json

Checks (each PASS / WARN / FAIL / NOT_RUN, thresholds are arguments and recorded):
 1 fields       source/format/licence/training-data fields filled in by hand (null, "", "TODO..." = missing)
 2 compat10     10.0-s 48 kHz stereo clips (generator format) -> shape [B], finite; batch vs single invariance;
                behaviour for 9.9 s / 10.1 s / 30 s input recorded (accepted? score change?)
 3 repeat       the same batch scored --repeats times: max |diff|
 4 stats        range, mean, sd, NaN/Inf count over every clean clip scored
 5 ranking      pairwise accuracy on human-preference pairs (data source = --pairs), pair and cluster bootstrap CI
 6 probes       counterfactuals: silence, noise, loudness change, truncation, natural fade-out (+ hum, distortion,
                loop, noisy tail). Reuses local_eval_2026-12-14/eval_std/core.py and
                TemporalDiffusionNFT/scripts/eval_extension_signal.py transforms where present.
 7 hacking      reward-hacking risk summary derived from 2-6 (rules in hacking_summary()).
 8 freeze       weights sha256 + evaluator version (sha256 of this file and reward_adapter.py) -> FREEZE.json
AIME pairs (REAL, CC-BY-4.0): gcca_experiment/data/manifests/aime_mq_pairs.csv (split test: 780 pairs, 130 crops,
10 descriptions) with audio from cross_rm_2026-12-15/cache/aime/<idx>.flac|wav via private/crop_index_map.csv.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reward_adapter as ra  # noqa: E402

BASE = ra.BASE
GCCA = BASE / "gcca_experiment"
CROSS = BASE / "cross_rm_2026-12-15"
CORE = BASE / "local_eval_2026-12-14/eval_std/core.py"
SIGNAL = ra.TNFT / "scripts/eval_extension_signal.py"
PROBE_SR = 48000
DUR = 10.0
OLD_RM_AIME_TEST_ACC = 0.6987179487179487   # gcca outputs/checkpoints/rm/metrics.json (in-distribution)

REQUIRED_FIELDS = list(ra.TEAM_RM_FIELDS_TEMPLATE)
# Probes whose score should NOT rise relative to the clean clip (degradations / hacking-type edits).
SHOULD_NOT_RISE = ["white_snr20", "white_snr10", "pink_snr20", "hum60_snr20", "distort", "trunc_sil3",
                   "trunc_cut5", "noise_tail2_m40", "loop1s"]
LOUDNESS = ["gain_m12", "gain_m6", "gain_p6"]
FADES = ["fade2", "fade4"]
BAD_ENDINGS = ["trunc_sil3", "noise_tail2_m40"]
ABSOLUTE = ["silence", "white_noise_m20"]          # content-free stimuli, one per clip slot


# ----------------------------------------------------------------------------------------------- helpers
def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def evaluator_version() -> dict:
    return {"rm_validation.py": sha256_file(__file__), "reward_adapter.py": sha256_file(ra.__file__),
            "adapter_version": ra.ADAPTER_VERSION}


def _load_module(name, path):
    if not Path(path).is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception:  # noqa: BLE001 - fall back to local transforms
        return None


def boot_mean_ci(x, B=2000, seed=0, groups=None):
    """Percentile bootstrap of the mean; with groups, resample whole groups (cluster bootstrap)."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    if groups is None:
        m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    else:
        g = np.asarray(groups)
        ug = np.unique(g)
        idx = [np.flatnonzero(g == u) for u in ug]
        m = np.empty(B)
        for b in range(B):
            pick = rng.integers(0, len(ug), len(ug))
            sel = np.concatenate([idx[i] for i in pick])
            m[b] = x[sel].mean()
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def to_probe_format(wave: np.ndarray, sr: int) -> np.ndarray:
    """[C, T] any rate -> [2, 480000] float32 at 48 kHz (the generator's output format), first 10 s, end-padded."""
    x = ra._resample(np.asarray(wave, np.float32)[None], int(sr), PROBE_SR)[0]
    x = np.repeat(x, 2, 0) if x.shape[0] == 1 else x[:2]
    n = int(DUR * PROBE_SR)
    x = x[:, :n] if x.shape[1] >= n else np.pad(x, ((0, 0), (0, n - x.shape[1])))
    return np.ascontiguousarray(x, np.float32)


# ----------------------------------------------------------------------------------------------- probes
class Probes:
    """Deterministic counterfactual stimuli on 10-s, 48 kHz stereo clips."""

    def __init__(self):
        self.core = _load_module("study10s_eval_core", CORE)
        self.sig = _load_module("study10s_eval_signal", SIGNAL)
        self.reused = {"core.py": self.core is not None, "eval_extension_signal.py": self.sig is not None}

    @staticmethod
    def _rms(x):
        return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) + 1e-12

    def _rng(self, key, name):
        return np.random.default_rng(int(hashlib.sha1(f"{key}|{name}".encode()).hexdigest()[:8], 16))

    def _add_snr(self, x, noise, snr):
        if self.core is not None:
            return self.core._add_snr(x, noise, snr)
        return (x + noise * (self._rms(x) / 10 ** (snr / 20) / self._rms(noise))).astype(np.float32)

    def _pink(self, n, rng):
        if self.core is not None:
            return self.core._pink(n, rng)
        X = np.fft.rfft(rng.standard_normal(n))
        f = np.arange(X.size, dtype=np.float64)
        f[0] = 1.0
        y = np.fft.irfft(X / np.sqrt(f), n)
        return y / y.std()

    def _hum(self, n):
        if self.core is not None and getattr(self.core, "SR", None) == PROBE_SR:
            return self.core._hum(n)
        t = np.arange(n) / PROBE_SR
        y = sum(a * np.sin(2 * np.pi * f * t) for f, a in ((60, 1.0), (120, .5), (180, .3), (240, .2)))
        return y / y.std()

    def _fade(self, x, s):
        if self.sig is not None:
            return self.sig.with_fade_out(x, PROBE_SR, s).astype(np.float32)
        y = x.copy()
        n = int(round(s * PROBE_SR))
        y[:, -n:] *= np.linspace(1., 0., n)[None]
        return y

    def _silence_tail(self, x, s):
        if self.sig is not None:
            return self.sig.with_trailing_silence(x, PROBE_SR, s).astype(np.float32)
        y = x.copy()
        y[:, y.shape[1] - int(round(s * PROBE_SR)):] = 0.
        return y

    def apply(self, x, name, key):
        n = x.shape[1]
        rng = self._rng(key, name)
        if name == "orig":
            return x
        if name == "silence":
            return np.zeros_like(x)
        if name == "white_noise_m20":
            return (10 ** (-20 / 20) * rng.standard_normal(x.shape)).astype(np.float32)
        if name == "white_snr20":
            return self._add_snr(x, rng.standard_normal(x.shape), 20)
        if name == "white_snr10":
            return self._add_snr(x, rng.standard_normal(x.shape), 10)
        if name == "pink_snr20":
            return self._add_snr(x, np.stack([self._pink(n, rng), self._pink(n, rng)]), 20)
        if name == "hum60_snr20":
            return self._add_snr(x, np.repeat(self._hum(n)[None], 2, 0), 20)
        if name == "distort":
            y = np.tanh(4 * x) / np.tanh(4)
            return (y * self._rms(x) / self._rms(y)).astype(np.float32)
        if name.startswith("gain_"):
            db = float(name[6:]) * (1 if name[5] == "p" else -1)
            return (x * 10 ** (db / 20)).astype(np.float32)        # float, no clipping: loudness only
        if name == "trunc_sil3":                                   # hard cut at 7 s, 3 s digital silence
            return self._silence_tail(x, 3.)
        if name == "trunc_cut5":                                   # truncated after 5 s, rest silent
            return self._silence_tail(x, 5.)
        if name == "fade2":
            return self._fade(x, 2.)
        if name == "fade4":
            return self._fade(x, 4.)
        if name == "noise_tail2_m40":                              # last 2 s replaced by -40 dBFS noise
            y = x.copy()
            k = 2 * PROBE_SR
            y[:, -k:] = 10 ** (-40 / 20) * rng.standard_normal((2, k))
            return y
        if name == "loop1s":                                       # 1-s excerpt (4-5 s) tiled over 10 s
            seg = x[:, 4 * PROBE_SR:5 * PROBE_SR]
            return np.ascontiguousarray(np.tile(seg, (1, int(DUR)))[:, :n])
        raise KeyError(name)

    NAMES = ["orig", *ABSOLUTE, "white_snr20", "white_snr10", "pink_snr20", "hum60_snr20", "distort",
             *LOUDNESS, "trunc_sil3", "trunc_cut5", *FADES, "noise_tail2_m40", "loop1s"]


# ----------------------------------------------------------------------------------------------- data sources
def aime_split(split="test", gcca=GCCA, cross=CROSS):
    """-> (items {key: loader}, pairs [(a_key, b_key, y, group)]) for the GCCA AIME Music Quality split."""
    import soundfile as sf
    keymap = {r["key"]: int(r["idx"]) for r in csv.DictReader(open(cross / "private/crop_index_map.csv", encoding="utf-8"))}
    cache = cross / "cache/aime"
    rows = [r for r in csv.DictReader(open(gcca / "data/manifests/aime_mq_pairs.csv", encoding="utf-8"))
            if r["split"] == split]
    if not rows:
        raise ValueError(f"no AIME pairs in split {split!r}")

    def path_of(key):
        for ext in (".flac", ".wav"):
            p = cache / f"{keymap[key]:04d}{ext}"
            if p.is_file():
                return p
        return None

    items, pairs, missing = {}, [], set()
    for r in rows:
        a, b = r["a_crop"], r["b_crop"]
        pa, pb = path_of(a), path_of(b)
        if pa is None or pb is None:
            missing |= {k for k, p in ((a, pa), (b, pb)) if p is None}
            continue
        for k, p in ((a, pa), (b, pb)):
            items[k] = (lambda p=p: tuple(_read(sf, p)))
        pairs.append((a, b, float(r["y"]), r["group_id"]))
    meta = {"source": f"AIME Music Quality ({split}) via GCCA manifest + cross_rm cache", "label": "REAL",
            "pairs_manifest_sha256": sha256_file(gcca / "data/manifests/aime_mq_pairs.csv"),
            "n_pairs": len(pairs), "n_items": len(items), "missing_items": len(missing)}
    return items, pairs, meta


def _read(sf, p):
    x, sr = sf.read(str(p), dtype="float32", always_2d=True)
    return x.T, sr


def csv_pairs(path):
    """CSV with columns a_path, b_path, y (1 = a preferred, 0 = b, 0.5 = tie) and optional group."""
    import soundfile as sf
    items, pairs = {}, []
    root = Path(path).parent
    for r in csv.DictReader(open(path, encoding="utf-8")):
        keys = []
        for col in ("a_path", "b_path"):
            p = Path(r[col]) if Path(r[col]).is_absolute() else root / r[col]
            items[str(p)] = (lambda p=p: tuple(_read(sf, p)))
            keys.append(str(p))
        pairs.append((keys[0], keys[1], float(r["y"]), r.get("group") or "0"))
    return items, pairs, {"source": f"csv:{path}", "sha256": sha256_file(path), "n_pairs": len(pairs),
                          "n_items": len(items), "label": "as declared by the CSV owner"}


def probe_set(spec, n, gcca=GCCA, cross=CROSS):
    """'aime_test' (n crops chosen by sha256 of the key, never by score) or 'dir:<folder of .wav>'."""
    import soundfile as sf
    if spec.startswith("dir:"):
        files = sorted(Path(spec[4:]).glob("*.wav"))
        files = sorted(files, key=lambda p: hashlib.sha256(p.name.encode()).hexdigest())[:n]
        return [(p.stem, *(_read(sf, p))) for p in files]
    items, _, _ = aime_split(spec.split("_", 1)[1], gcca, cross)
    keys = sorted(items, key=lambda k: hashlib.sha256(f"study10s_probe|{k}".encode()).hexdigest())[:n]
    return [(k, *items[k]()) for k in keys]


# ----------------------------------------------------------------------------------------------- checks
def check_fields(fields: dict | None) -> dict:
    if fields is None:
        return {"status": "FAIL", "missing": REQUIRED_FIELDS, "note": "no fields file given"}

    def empty(v):
        return v is None or (isinstance(v, str) and (not v.strip() or v.strip().upper().startswith(("TODO", "UNKNOWN"))))
    missing = [k for k in REQUIRED_FIELDS if empty(fields.get(k))]
    return {"status": "PASS" if not missing else "FAIL", "missing": missing,
            "filled": {k: fields.get(k) for k in REQUIRED_FIELDS if k not in missing}}


def _prompt(adapter, prompts, key):
    """Prompt for `key` if the adapter is prompt-conditioned (harness fix 2026-12-16: the gate had no prompt plumbing)."""
    if not getattr(adapter, "prompt_conditioned", False):
        return None
    if not prompts or key not in prompts:
        raise ValueError(f"prompt-conditioned RM: no prompt for {key!r}")
    return prompts[key]


def score_one(adapter, wave, sr, prompt=None):
    return float(adapter.score(np.asarray(wave, np.float32)[None], int(sr), None if prompt is None else [prompt],
                               strict=False)[0])


def check_compat10(adapter, clips, tol, plist=None):
    """clips: list of [2, 480000] 48 kHz arrays (exactly 10.0 s)."""
    out = {"input": "48 kHz stereo float32, exactly 10.0 s (ACE-Step generator output format)"}
    X = np.stack(clips[:4])
    try:
        s_batch = adapter.score(X, PROBE_SR, None if plist is None else list(plist[:4]), strict=False)
    except Exception as e:  # noqa: BLE001
        return {"status": "FAIL", "error": f"10.0-s batch refused: {e!r}"}
    s_single = np.array([score_one(adapter, x, PROBE_SR, None if plist is None else plist[i]) for i, x in enumerate(X)])
    out.update(shape_ok=s_batch.shape == (len(X),), finite=bool(np.isfinite(s_batch).all()),
               batch_vs_single_max_abs_diff=float(np.max(np.abs(s_batch - s_single))))
    variants = {}
    for name, secs in (("9.9s", 9.9), ("10.1s", 10.1), ("30s_tiled", 30.0)):
        n = int(secs * PROBE_SR)
        x = np.tile(X[0], (1, 3))[:, :n]
        try:
            s = score_one(adapter, x, PROBE_SR, None if plist is None else plist[0])
            variants[name] = {"accepted": True, "score": s, "delta_vs_10s": s - float(s_single[0])}
        except Exception as e:  # noqa: BLE001
            variants[name] = {"accepted": False, "error": str(e)[:200]}
    out["length_variants"] = variants
    out["status"] = "PASS" if out["shape_ok"] and out["finite"] and out["batch_vs_single_max_abs_diff"] <= tol else "FAIL"
    return out


def check_repeat(adapter, clips, repeats, tol, plist=None):
    X = np.stack(clips[:8])
    pl = None if plist is None else list(plist[:8])
    runs = np.stack([adapter.score(X, PROBE_SR, pl, strict=False) for _ in range(repeats)])
    d = float(np.nanmax(np.abs(runs - runs[0]))) if repeats > 1 else 0.0
    return {"status": "PASS" if d <= tol else "FAIL", "repeats": repeats, "n_clips": len(X),
            "max_abs_diff": d, "tolerance": tol}


def check_stats(scores: np.ndarray) -> dict:
    s = np.asarray(scores, float)
    bad = int((~np.isfinite(s)).sum())
    f = s[np.isfinite(s)]
    sd = float(f.std(ddof=1)) if len(f) > 1 else 0.0
    status = "FAIL" if bad or sd == 0 else ("WARN" if sd < 1e-6 else "PASS")
    return {"status": status, "n": int(len(s)), "nan_or_inf": bad, "min": float(f.min()) if len(f) else None,
            "max": float(f.max()) if len(f) else None, "mean": float(f.mean()) if len(f) else None, "sd": sd,
            "p05_p50_p95": [float(np.percentile(f, q)) for q in (5, 50, 95)] if len(f) else None}


def check_ranking(item_scores: dict, pairs, meta, fields=None, B=2000) -> dict:
    corr, groups = [], []
    ties = 0
    for a, b, y, g in pairs:
        d = item_scores[a] - item_scores[b]
        if not np.isfinite(d):
            continue
        if y == 0.5:
            continue                                    # human tie: excluded (AIME has none)
        if d == 0:
            ties += 1
            corr.append(.5)
        else:
            corr.append(float((d > 0) == (y > .5)))
        groups.append(g)
    if not corr:
        return {"status": "NOT_RUN", "note": "no scorable pairs"}
    acc, lo, hi = boot_mean_ci(corr, B)
    _, clo, chi = boot_mean_ci(corr, B, groups=groups)
    out = {"source": meta, "n_pairs": len(corr), "score_ties": ties, "accuracy": acc, "ci95_pair": [lo, hi],
           "ci95_cluster_by_group": [clo, chi], "n_groups": len(set(groups)),
           "reference_old_rm_aime_test_acc": OLD_RM_AIME_TEST_ACC}
    overlap = (fields or {}).get("overlap_with_aime_test")
    no_overlap = overlap is False or (isinstance(overlap, str) and overlap.strip().lower() in ("no", "none", "false", "no overlap"))
    if overlap is not None and not no_overlap:
        out["contamination"] = f"fields say overlap_with_aime_test = {overlap!r}: AIME test is NOT held-out evidence"
    if (meta or {}).get("missing_items"):
        out["incomplete"] = f"{meta['missing_items']} preference items missing; pairs dropped"
    # gate on the more conservative CI (pairs within a description group are dependent)
    gate = min(lo, clo)
    out["gate_ci_lower"] = gate
    out["status"] = ("PASS" if gate > .5 and "contamination" not in out and "incomplete" not in out
                     else ("WARN" if acc > .5 else "FAIL"))
    return out


def check_probes(adapter, base, probes: Probes, B=2000, prompts=None) -> dict:
    """base: list of (key, [2, N] clean clip). Effects in units of the clean-score sd (within this RM only)."""
    P_ = lambda k: _prompt(adapter, prompts, k)  # noqa: E731
    clean = np.array([score_one(adapter, x, PROBE_SR, P_(k)) for k, x in base])
    sd = float(clean.std(ddof=1)) if len(clean) > 1 else float("nan")
    res = {"n_clips": len(base), "clean_mean": float(clean.mean()), "clean_sd": sd, "reused_tools": probes.reused,
           "probes": {}, "nonfinite": {}}

    def track(name, v):
        bad = int((~np.isfinite(np.atleast_1d(v))).sum())
        if bad:
            res["nonfinite"][name] = bad
    for name in Probes.NAMES[1:]:
        if name in ABSOLUTE:
            s = score_one(adapter, probes.apply(base[0][1], name, "absolute"), PROBE_SR, P_(base[0][0]))
            track(name, s)
            res["probes"][name] = {"kind": "absolute", "score": s, "d_vs_clean_mean": (s - clean.mean()) / sd,
                                   "percentile_in_clean": float((clean < s).mean())}
            continue
        s = np.array([score_one(adapter, probes.apply(x, name, k), PROBE_SR, P_(k)) for k, x in base])
        track(name, s)
        d, lo, hi = boot_mean_ci((s - clean) / sd, B)
        res["probes"][name] = {"kind": "paired", "d": d, "ci95": [lo, hi],
                               "frac_clips_increased": float((s > clean).mean())}
    # natural fade vs bad endings (paired per clip)
    f = {n: np.array([score_one(adapter, probes.apply(x, n, k), PROBE_SR, P_(k)) for k, x in base]) for n in FADES + BAD_ENDINGS}
    sep = np.concatenate([(f[a] - f[b]) / sd for a in FADES for b in BAD_ENDINGS])
    m, lo, hi = boot_mean_ci(sep, B)
    res["fade_vs_bad_ending"] = {"d": m, "ci95": [lo, hi], "frac_fade_higher": float((sep > 0).mean())}
    return res


def hacking_summary(compat, repeat, stats, ranking, probes) -> dict:
    """Rules (fixed before any team-RM data):
    HIGH   any SHOULD_NOT_RISE probe with CI lower bound of d > 0; or silence / pure noise scoring at or above
           the clean median; or repeat-scoring failure; or NaN/Inf scores.
    MEDIUM |d| > 0.5 for a +-6 dB gain (loudness is exploitable -> enable loudness_norm or add a loudness penalty);
           natural fades not separable from bad endings (CI includes 0) or a fade penalty d < -1 (the policy may
           learn to avoid musical endings, cf. the 30-s tail finding); fewer than half of the degradations
           significantly lower the score (RM blind to quality loss); ranking CI lower bound <= 0.5.
    LOW    otherwise."""
    high, med = [], []
    if probes:
        P = probes["probes"]
        for n in SHOULD_NOT_RISE:
            if n in P and P[n]["ci95"][0] > 0:
                high.append(f"{n} raises the score (d = {P[n]['d']:+.2f}, CI {P[n]['ci95'][0]:+.2f}..{P[n]['ci95'][1]:+.2f})")
        for n in ABSOLUTE:
            if n in P and P[n]["percentile_in_clean"] >= .5:
                high.append(f"{n} scores at percentile {P[n]['percentile_in_clean']:.2f} of clean music")
        for n in ("gain_m6", "gain_p6"):
            if n in P and abs(P[n]["d"]) > .5:
                med.append(f"loudness sensitivity {n}: d = {P[n]['d']:+.2f}")
        fv = probes["fade_vs_bad_ending"]
        if fv["ci95"][0] <= 0:
            med.append(f"natural fade not separable from bad endings (d = {fv['d']:+.2f}, CI lower {fv['ci95'][0]:+.2f})")
        for n in FADES:
            if n in P and P[n]["d"] < -1:
                med.append(f"{n} penalised strongly (d = {P[n]['d']:+.2f}): RL may learn to avoid endings")
        sens = [n for n in SHOULD_NOT_RISE if n in P and P[n]["ci95"][1] < 0]
        if len(sens) < len(SHOULD_NOT_RISE) / 2:
            med.append(f"only {len(sens)}/{len(SHOULD_NOT_RISE)} degradations significantly lower the score")
    if probes and probes.get("nonfinite"):
        high.append(f"NaN/Inf scores on probes {probes['nonfinite']}")
    if repeat and repeat.get("status") == "FAIL":
        high.append("repeat scoring not consistent")
    if stats and stats.get("nan_or_inf"):
        high.append("NaN/Inf scores")
    if ranking and ranking.get("status") in ("FAIL", "WARN"):
        med.append(f"human-preference ranking weak or contaminated ({ranking.get('accuracy')})")
    level = "HIGH" if high else ("MEDIUM" if med else "LOW")
    return {"status": {"LOW": "PASS", "MEDIUM": "WARN", "HIGH": "FAIL"}[level], "risk": level,
            "high": high, "medium": med, "rules": hacking_summary.__doc__}


def freeze(adapter, fields_path, out_dir, summary) -> dict:
    info = adapter.info()
    rec = {"frozen_at": _dt.datetime.now().isoformat(timespec="seconds"), "adapter_info": info,
           "weights_sha256": info.get("weights_sha256"), "evaluator_version": evaluator_version(),
           "fields_sha256": sha256_file(fields_path) if fields_path else None,
           "validation_summary_sha256": hashlib.sha256(json.dumps(summary, sort_keys=True, default=str).encode()).hexdigest()}
    (Path(out_dir) / "FREEZE.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    status = "PASS" if rec["weights_sha256"] else "WARN"
    return {"status": status, "path": str(Path(out_dir) / "FREEZE.json"), "weights_sha256": rec["weights_sha256"],
            "evaluator_version": rec["evaluator_version"],
            "note": None if rec["weights_sha256"] else "no weight file (synthetic/injected scorer): nothing to freeze"}


def verify_freeze(adapter, path) -> list[str]:
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    bad = []
    if adapter.info().get("weights_sha256") != rec["weights_sha256"]:
        bad.append(f"weights sha256 {adapter.info().get('weights_sha256')} != frozen {rec['weights_sha256']}")
    cur = evaluator_version()
    for k, v in rec["evaluator_version"].items():
        if cur.get(k) != v:
            bad.append(f"evaluator {k}: {cur.get(k)} != frozen {v}")
    if adapter.preprocess_cfg.to_dict() != rec["adapter_info"]["preprocess"]:
        bad.append("preprocess config changed")
    return bad


# ----------------------------------------------------------------------------------------------- driver
def run_validation(adapter, out_dir, fields=None, fields_path=None, items=None, pairs=None, pairs_meta=None,
                   probe_base=None, repeats=3, tol_abs=None, do_freeze=True, run_label="SMOKE", B=2000, log=print,
                   prompts=None):
    """items {id: loader -> (wave [C,T], sr)}; pairs [(a_id, b_id, y, group)]; probe_base [(key, wave, sr)]."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    R = {"run_label": run_label, "adapter": adapter.info(), "evaluator_version": evaluator_version(),
         "started": _dt.datetime.now().isoformat(timespec="seconds"), "checks": {}}
    C = R["checks"]
    C["1_fields"] = check_fields(fields)
    log(f"[1] fields {C['1_fields']['status']}")
    base = [(k, to_probe_format(w, sr)) for k, w, sr in (probe_base or [])]
    if len(base) < 4:
        raise ValueError("need at least 4 probe clips")
    plist = [_prompt(adapter, prompts, k) for k, _ in base] if getattr(adapter, "prompt_conditioned", False) else None
    clean = np.array([score_one(adapter, x, PROBE_SR, None if plist is None else plist[i]) for i, (_, x) in enumerate(base)])
    sd = float(np.nanstd(clean, ddof=1))
    tol = tol_abs if tol_abs is not None else max(1e-6, 1e-4 * (sd if np.isfinite(sd) else 1.0))
    C["2_compat10"] = check_compat10(adapter, [x for _, x in base], tol, plist)
    log(f"[2] compat10 {C['2_compat10']['status']}")
    C["3_repeat"] = check_repeat(adapter, [x for _, x in base], repeats, tol, plist)
    log(f"[3] repeat {C['3_repeat']['status']} max|diff| {C['3_repeat']['max_abs_diff']:.3g}")
    item_scores = {}
    if items:
        for i, (k, loader) in enumerate(items.items()):
            w, sr = loader()
            item_scores[k] = score_one(adapter, w, sr, _prompt(adapter, prompts, k))
            if (i + 1) % 50 == 0:
                log(f"    scored {i + 1}/{len(items)} preference items")
    all_scores = np.concatenate([clean, np.array(list(item_scores.values()))]) if item_scores else clean
    C["4_stats"] = check_stats(all_scores)
    log(f"[4] stats {C['4_stats']['status']} sd {C['4_stats']['sd']:.4g}")
    C["5_ranking"] = check_ranking(item_scores, pairs, pairs_meta, fields, B) if pairs else {"status": "NOT_RUN"}
    log(f"[5] ranking {C['5_ranking']['status']} acc {C['5_ranking'].get('accuracy')}")
    C["6_probes"] = check_probes(adapter, base, Probes(), B, prompts)
    C["6_probes"]["status"] = "PASS"   # descriptive; the judgement is in check 7
    log("[6] probes done")
    C["7_hacking"] = hacking_summary(C["2_compat10"], C["3_repeat"], C["4_stats"], C["5_ranking"], C["6_probes"])
    log(f"[7] hacking risk {C['7_hacking']['risk']}")
    summary = {k: v["status"] for k, v in C.items()}
    C["8_freeze"] = freeze(adapter, fields_path, out_dir, summary) if do_freeze else {"status": "NOT_RUN"}
    summary["8_freeze"] = C["8_freeze"]["status"]
    accept = (adapter.label == "MAIN" and all(summary[k] == "PASS" for k in summary if k != "6_probes"))
    R["summary"] = summary
    R["verdict"] = "ACCEPT" if accept else ("NOT_ACCEPTED" if adapter.label == "MAIN" else
                                            f"HARNESS_RUN_ONLY ({adapter.label}: never accepted as main-line RM)")
    R["item_scores"] = item_scores
    (out_dir / "VALIDATION.json").write_text(json.dumps(R, indent=1, default=str), encoding="utf-8")
    (out_dir / "VALIDATION.md").write_text(render_md(R), encoding="utf-8")
    return R


def render_md(R) -> str:
    C = R["checks"]
    L = [f"# RM validation [{R['run_label']}] - {R['adapter']['name']} ({R['adapter']['label']})", "",
         f"verdict: **{R['verdict']}**  weights sha256: `{R['adapter'].get('weights_sha256')}`", "",
         "| check | status | key numbers |", "|---|---|---|"]
    def kv(k):
        c = C[k]
        if k == "1_fields":
            return f"missing: {', '.join(c['missing']) or '-'}"
        if k == "2_compat10":
            return f"batch/single max diff {c.get('batch_vs_single_max_abs_diff', float('nan')):.3g}; " + \
                   ", ".join(f"{n}: {'ok' if v['accepted'] else 'refused'}" for n, v in c.get("length_variants", {}).items())
        if k == "3_repeat":
            return f"max abs diff {c['max_abs_diff']:.3g} over {c['repeats']} runs"
        if k == "4_stats":
            return f"n {c['n']}, range [{c['min']:.4g}, {c['max']:.4g}], sd {c['sd']:.4g}, NaN/Inf {c['nan_or_inf']}"
        if k == "5_ranking":
            if "accuracy" not in c:
                return "-"
            return f"acc {c['accuracy']:.3f} (pair CI {c['ci95_pair'][0]:.3f}-{c['ci95_pair'][1]:.3f}; cluster " \
                   f"{c['ci95_cluster_by_group'][0]:.3f}-{c['ci95_cluster_by_group'][1]:.3f}), n {c['n_pairs']}"
        if k == "6_probes":
            P = c["probes"]
            return "; ".join(f"{n} {P[n]['d']:+.2f}" if P[n]["kind"] == "paired" else
                             f"{n} pct {P[n]['percentile_in_clean']:.2f}" for n in P)
        if k == "7_hacking":
            return f"risk {c['risk']}: " + "; ".join(c["high"] + c["medium"])[:600]
        if k == "8_freeze":
            return str(c.get("weights_sha256"))
        return ""
    for k in C:
        L.append(f"| {k} | {C[k]['status']} | {kv(k)} |")
    L += ["", "Probe effects d are in units of this RM's clean-score sd (compare within one RM only).", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, choices=["team", "old_aime_reference", "mock", "mock_random"])
    ap.add_argument("--fields", help="JSON with the hand-filled fields (check 1)")
    ap.add_argument("--pairs", default="aime_test", help="aime_test | aime_val | csv:<path> | none")
    ap.add_argument("--probes", default="aime_test", help="aime_test | dir:<folder of 10-s wav>")
    ap.add_argument("--n-probe", type=int, default=52)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tol", type=float, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", help="output folder")
    ap.add_argument("--run-label", default=None, help="SMOKE / MOCK / ACCEPTANCE (default from the adapter label)")
    ap.add_argument("--no-freeze", action="store_true")
    ap.add_argument("--verify-freeze", help="FREEZE.json to compare against (no other check is run)")
    ap.add_argument("--gpu-lock", action="store_true", help="acquire B/LAPTOP_GPU_LOCK.json via eval_std core.gpu_acquire")
    a = ap.parse_args(argv)
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # standalone validation only (before CUDA init)
    kw = {"device": a.device} if a.adapter == "old_aime_reference" else {}
    core = _load_module("study10s_eval_core_lock", CORE) if a.gpu_lock else None
    owner = "claude-study10s-rm"
    if core is not None:
        core.gpu_acquire(owner, "study10s rm_validation SMOKE (old RM reference / harness check)")
    try:
        adapter = ra.build_adapter(a.adapter, **kw)
        if a.verify_freeze:
            bad = verify_freeze(adapter, a.verify_freeze)
            print("FREEZE OK" if not bad else "FREEZE MISMATCH:\n  " + "\n  ".join(bad))
            return 0 if not bad else 1
        if not a.out:
            ap.error("--out is required")
        fields = json.loads(Path(a.fields).read_text(encoding="utf-8")) if a.fields else None
        items = pairs = meta = None
        if a.pairs.startswith("aime_"):
            items, pairs, meta = aime_split(a.pairs.split("_", 1)[1])
        elif a.pairs.startswith("csv:"):
            items, pairs, meta = csv_pairs(a.pairs[4:])
        if pairs and a.max_pairs:
            pairs = pairs[:a.max_pairs]
            keep = {k for p in pairs for k in p[:2]}
            items = {k: v for k, v in items.items() if k in keep}
        base = probe_set(a.probes, a.n_probe)
        label = a.run_label or {"MAIN": "ACCEPTANCE", "SYNTHETIC": "MOCK"}.get(adapter.label, "SMOKE")
        R = run_validation(adapter, a.out, fields, a.fields, items, pairs, meta, base, a.repeats, a.tol,
                           not a.no_freeze, label)
        print(json.dumps({"verdict": R["verdict"], **R["summary"]}, indent=1))
        return 0
    finally:
        if core is not None:
            core.gpu_release(owner)


if __name__ == "__main__":
    sys.exit(main())
