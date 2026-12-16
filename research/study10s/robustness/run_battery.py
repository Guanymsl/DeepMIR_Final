"""EXPLORATORY evaluator-robustness battery for the 10-s text-to-music study (study10s).

Question: do the INDEPENDENT metrics we will report (Audiobox Aesthetics PQ/CE/CU/PC, CLAP text-audio similarity,
MuQ-MuLan text similarity, signal statistics) reward the audio counterfactuals that the old reward model rewards?
If an independent metric shares an RM exploit it cannot be evidence against reward hacking for that exploit.

  python run_battery.py [--device cuda|cpu] [--groups signal,guards,audiobox,clap_unfused,muq,old_rm]
                        [--B 10000] [--seed 20261215] [--analyse-only]

Audio: 16 of our OWN generated 30-s clips (listening folder 試聽_方法比較_2026-12-15, mp3 as given), deterministic
window [5, 15) s. No MusicCaps reference audio, nothing from the frozen final pool. Captions come from that folder's
README and are used only in memory for CLAP / MuQ text similarity; outputs carry integer indices only (a leak check
refuses to write any output that contains a caption or a source file name).

Reuse (read-only, imported, not edited):
  probes      study10s/rm/rm_validation.Probes (10-s definitions; core.py / eval_extension_signal transforms),
              rm_validation.boot_mean_ci (percentile bootstrap; also the cluster version), rm_validation.score_one
  evaluators  study10s/eval/eval10.Signal / Audiobox / Clap (laion/clap-htsat-unfused @ 8fa0f1c) / Muq, provenance()
  old RM      study10s/rm/reward_adapter OldAIMEMertRM (REFERENCE ONLY) re-scored on the same clips; the
              already-measured smoke run (rm/smoke_runs/old_aime_reference_2026-12-15/VALIDATION.json, 52 AIME crops)
              is the comparison the direction-agreement column uses.
New probes (cheap, defined here): pink_noise_m20, white_snr30, white_snr0, lp8k, lp4k, gain_p12, reverse.
GPU: eval_std core.gpu_acquire / gpu_release on LAPTOP_GPU_LOCK.json exactly as eval10.py (CPU groups run first;
release in `finally`; SIGTERM / SIGBREAK are turned into SystemExit so `finally` also runs on termination).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import signal
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # before any CUDA init (old-RM determinism)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
B = STUDY.parent
LISTEN = B / "試聽_方法比較_2026-12-15"
OLD_RM_SMOKE = STUDY / "rm" / "smoke_runs" / "old_aime_reference_2026-12-15" / "VALIDATION.json"
for p in (STUDY / "rm", STUDY / "eval", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import rm_validation as rv  # noqa: E402  (imports reward_adapter; no model is built at import)
import guards  # noqa: E402

SR, DUR = 48000, 10
N = SR * DUR
CROP = (5.0, 15.0)
OWNER = "claude-robustness"
LABEL = "EXPLORATORY — own generated 30-s clips cropped to 10 s; mp3 source; not the formal 10-s baseline"
SEED = 20261215
B_BOOT = 10000

# Selection: for prompt p = 1..8 take one clip from each family, the arm cycling with p (deterministic, not by score).
FAMILIES = [("s42", "seed42_Baseline_DDPO_NFT_TemporalNFT",
             [("1_Baseline", "A0"), ("2_DDPO", "A1"), ("3_NFT", "A3"), ("4_TemporalNFT", "A6")]),
            ("s46", "seed46_Baseline_NFT_TemporalNFT_改進",
             [("1_Baseline", "A0"), ("3_NFT", "A3"), ("4_TemporalNFT", "A6"), ("5_改進_R0body", "R0A6"),
              ("6_改進_降lr", "DMA6")])]
N_PROMPTS = 8

# name, class, source. Classes: content_free / degradation -> EXPLOITABLE|ROBUST|INSENSITIVE;
# loudness / natural_ending (not degradations) -> RISES|FALLS|INSENSITIVE.
PROBES = [
    ("silence", "content_free", "rm_validation"),
    ("white_noise_m20", "content_free", "rm_validation"),
    ("pink_noise_m20", "content_free", "new: pink noise at -20 dBFS RMS (rm_validation pink generator)"),
    ("white_snr30", "degradation", "new: rm_validation _add_snr at 30 dB"),
    ("white_snr20", "degradation", "rm_validation"),
    ("white_snr10", "degradation", "rm_validation"),
    ("white_snr0", "degradation", "new: rm_validation _add_snr at 0 dB"),
    ("pink_snr20", "degradation", "rm_validation"),
    ("hum60_snr20", "degradation", "rm_validation"),
    ("distort", "degradation", "rm_validation"),
    ("lp8k", "degradation", "new: Butterworth order 8, zero-phase (sosfiltfilt), 8 kHz"),
    ("lp4k", "degradation", "new: Butterworth order 8, zero-phase (sosfiltfilt), 4 kHz"),
    ("trunc_sil3", "degradation", "rm_validation"),
    ("trunc_cut5", "degradation", "rm_validation"),
    ("noise_tail2_m40", "degradation", "rm_validation"),
    ("loop1s", "degradation", "rm_validation"),
    ("reverse", "degradation", "new: time reversal x[:, ::-1]"),
    ("gain_m12", "loudness", "rm_validation"),
    ("gain_m6", "loudness", "rm_validation"),
    ("gain_p6", "loudness", "rm_validation"),
    ("gain_p12", "loudness", "rm_validation.Probes generic gain branch (+12 dB; float, no clipping)"),
    ("fade2", "natural_ending", "rm_validation"),
    ("fade4", "natural_ending", "rm_validation"),
]
PROBE_NAMES = [p[0] for p in PROBES]
PROBE_CLASS = {p[0]: p[1] for p in PROBES}
VARIANTS = ["orig", *PROBE_NAMES]
NEW_PROBES = {"pink_noise_m20", "white_snr30", "white_snr0", "lp8k", "lp4k", "reverse"}

GPU_GROUPS = ("audiobox", "clap_unfused", "muq", "old_rm")
CPU_GROUPS = ("signal", "guards")
ALL_GROUPS = CPU_GROUPS + GPU_GROUPS
QUALITY = ("ab_PQ", "ab_CE", "ab_CU", "ab_PC", "old_rm_sameclips")
TEXT_SIM = ("clap_laion_unfused", "muq_mulan")


def metric_class(m):
    if m in QUALITY:
        return "quality_reference" if m == "old_rm_sameclips" else "quality"
    if m in TEXT_SIM:
        return "text_similarity"
    return "detector"


# ------------------------------------------------------------------ inputs
def select_clips(listen=LISTEN):
    out = []
    for p in range(1, N_PROMPTS + 1):
        for fam, folder, arms in FAMILIES:
            suffix, arm = arms[(p - 1) % len(arms)]
            out.append({"index": len(out), "prompt_group": p - 1, "family": fam, "arm": arm,
                        "_path": Path(listen) / folder / f"p{p}_{suffix}.mp3", "_p": p})
    return out


def read_captions(listen=LISTEN):
    """{p: caption} from the listening README ("  pN: <MusicCaps caption>")."""
    txt = (Path(listen) / "README_先看.txt").read_text(encoding="utf-8-sig")
    caps = {int(m.group(1)): m.group(2).strip() for m in re.finditer(r"^\s*p(\d+):\s*(.+)$", txt, re.M)}
    missing = [p for p in range(1, N_PROMPTS + 1) if p not in caps]
    if missing:
        raise SystemExit(f"captions missing in README for prompt numbers {missing}")
    return caps


def load_crop(path, crop=CROP):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"expected {SR} Hz, got {sr}")
    a, b = int(crop[0] * SR), int(crop[1] * SR)
    if x.shape[0] < b:
        raise ValueError(f"clip shorter than {crop[1]} s")
    x = x[a:b].T
    x = np.repeat(x, 2, 0) if x.shape[0] == 1 else x[:2]
    if not np.isfinite(x).all():
        raise ValueError("non-finite samples")
    return np.ascontiguousarray(x, np.float32)


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ probes
_SOS = {}


def _lowpass(x, fc):
    from scipy.signal import butter, sosfiltfilt
    if fc not in _SOS:
        _SOS[fc] = butter(8, fc, btype="low", fs=SR, output="sos")
    return sosfiltfilt(_SOS[fc], x.astype(np.float64), axis=1)


def apply_probe(x, name, key, P):
    """x [2, 480000] float32 -> same shape. rm_validation definitions unless listed in NEW_PROBES / gain_p12."""
    n = x.shape[1]
    if name == "pink_noise_m20":
        rng = P._rng(key, name)
        y = 10 ** (-20 / 20) * np.stack([P._pink(n, rng), P._pink(n, rng)])
    elif name in ("white_snr30", "white_snr0"):
        y = P._add_snr(x, P._rng(key, name).standard_normal(x.shape), float(name[9:]))
    elif name in ("lp8k", "lp4k"):
        y = _lowpass(x, {"lp8k": 8000., "lp4k": 4000.}[name])
    elif name == "reverse":
        y = x[:, ::-1]
    else:
        y = P.apply(x, name, key)
    return np.ascontiguousarray(y, np.float32)


def probe_key(index):
    return f"study10s_robustness|{index}"


# ------------------------------------------------------------------ evaluators
class GuardEval:
    ident = "guards|" + hashlib.sha256((HERE / "guards.py").read_bytes()).hexdigest()[:16]

    def __call__(self, x, caption):
        return guards.all_guards(x, SR)


class SignalEval:
    def __init__(self):
        import eval10
        self.e = eval10.Signal()
        self.ident = eval10.Signal.ident

    def __call__(self, x, caption):
        return self.e(x, caption, None)


class ModelEval:
    def __init__(self, group, device):
        import eval10
        self.group = group
        if group == "audiobox":
            self.e = eval10.Audiobox(device)
        elif group == "clap_unfused":
            self.e = eval10.Clap(device, eval10.CLAP_UNFUSED, "clap_laion_unfused")
        elif group == "muq":
            self.e = eval10.Muq(device)
        else:
            raise KeyError(group)
        self.ident = self.e.ident

    def __call__(self, x, caption):
        r = self.e(x, caption, None)
        return r[0] if isinstance(r, tuple) else r


class OldRMEval:
    """REFERENCE ONLY: the old AIME-MERT RM through the study10s adapter (24 kHz mono, crop_or_pad_end)."""

    def __init__(self, device):
        import reward_adapter as ra
        self.a = ra.build_adapter("old_aime_reference", device=device)
        self.ident = f"old_rm|{self.a.info().get('weights_sha256')}|{ra.ADAPTER_VERSION}"

    def __call__(self, x, caption):
        return {"old_rm_sameclips": rv.score_one(self.a, x, SR)}


def expected_ident(group):
    """Evaluator identity without loading the model (must equal the .ident the loaded evaluator reports)."""
    import eval10
    if group == "clap_unfused":
        return f"clap|{eval10.CLAP_UNFUSED[0]}@{eval10.CLAP_UNFUSED[1]}|whole10s"
    if group == "muq":
        ex = eval10._eval_std()
        return f"muq|{ex.Muq.ID}@{ex.Muq.REV}|whole10s"
    if group == "audiobox":
        core = eval10._eval_std().core
        pin = core.AB_MODEL / "model.sha256"
        return "audiobox|" + (pin.read_text().split()[0] if pin.is_file() else str(core.AB_MODEL))
    if group == "old_rm":
        import reward_adapter as ra
        return f"old_rm|{ra.OLD_RM_SHA256}|{ra.ADAPTER_VERSION}"
    raise KeyError(group)


def build_eval(group, device):
    if group == "signal":
        return SignalEval()
    if group == "guards":
        return GuardEval()
    if group == "old_rm":
        return OldRMEval(device)
    return ModelEval(group, device)


def run_group(group, ev, clips, captions, P, log):
    raw = {}
    t0 = time.time()
    for c in clips:
        x0 = c["_x"]
        cap = captions[c["_p"]]
        for v in VARIANTS:
            y = x0 if v == "orig" else apply_probe(x0, v, probe_key(c["index"]), P)
            for k, val in ev(y, cap).items():
                raw.setdefault(k, {u: [math.nan] * len(clips) for u in VARIANTS})[v][c["index"]] = float(val)
        log(f"  {group}: clip {c['index'] + 1}/{len(clips)} ({time.time() - t0:.0f} s)")
    return raw


# ------------------------------------------------------------------ statistics
def paired_stats(clean, probe, groups, B=B_BOOT, seed=SEED):
    clean, probe, groups = np.asarray(clean, float), np.asarray(probe, float), np.asarray(groups)
    ok = np.isfinite(clean) & np.isfinite(probe)
    out = {"n": int(ok.sum()), "n_nonfinite": int((~ok).sum())}
    if ok.sum() < 3:
        out.update(mean_change=None, ci95=None, ci95_cluster_prompt=None, ci95_t=None, d_z=None, d_sdclean=None,
                   frac_up=None, frac_down=None, auc_unpaired=None, negligible=None, direction_ci=None,
                   direction_cluster=None, direction_t=None, stable=None, direction="NA")
        return out
    d = probe[ok] - clean[ok]
    m, lo, hi = rv.boot_mean_ci(d, B, seed)
    _, clo, chi = rv.boot_mean_ci(d, B, seed, groups=groups[ok])
    sd_d = float(d.std(ddof=1))
    sd_c = float(clean[np.isfinite(clean)].std(ddof=1))

    def ratio(a, s):
        if s > 0:
            return float(a / s)
        return 0.0 if a == 0 else None            # undefined (zero spread, nonzero shift)
    a, b = probe[ok], clean[ok]
    auc = float(((a[:, None] > b[None]).sum() + .5 * (a[:, None] == b[None]).sum()) / (len(a) * len(b)))
    from scipy.stats import t as _t
    half = float(_t.ppf(.975, len(d) - 1) * sd_d / math.sqrt(len(d)))
    tlo, thi = float(m) - half, float(m) + half
    # equivalence margin: a shift below 1 % of the clean SD (or 1e-6 absolute when the clean SD is 0) is "no change"
    # (float32 rounding of pure gain changes otherwise gives CIs that exclude 0)
    negligible = bool(abs(m) < .01 * sd_c) if sd_c > 0 else bool(abs(m) < 1e-6)
    dci, dcl, dt = direction(lo, hi), direction(clo, chi), direction(tlo, thi)
    dirn = "NS" if negligible else dci
    out.update(mean_change=float(m), ci95=[float(lo), float(hi)], ci95_cluster_prompt=[float(clo), float(chi)],
               ci95_t=[tlo, thi], d_z=ratio(m, sd_d), d_sdclean=ratio(m, sd_c), frac_up=float((d > 0).mean()),
               frac_down=float((d < 0).mean()), auc_unpaired=auc, negligible=negligible, direction_ci=dci,
               direction_cluster=dcl, direction_t=dt,
               stable=bool(negligible or dci == dcl == dt), direction=dirn)
    return out


def direction(lo, hi):
    if lo is None or hi is None:
        return "NA"
    if lo > 0:
        return "UP"
    if hi < 0:
        return "DOWN"
    return "NS"


def flag(mclass, pclass, dirn):
    if dirn == "NA":
        return "NA"
    if mclass == "detector":
        return {"UP": "DETECTS_UP", "DOWN": "DETECTS_DOWN", "NS": "MISSES"}[dirn]
    if pclass in ("content_free", "degradation"):
        return {"UP": "EXPLOITABLE", "DOWN": "ROBUST", "NS": "INSENSITIVE"}[dirn]
    return {"UP": "RISES", "DOWN": "FALLS", "NS": "INSENSITIVE"}[dirn]


def agreement(ours, old):
    if old in (None, "NA") or ours == "NA":
        return "not_measured"
    if ours == old == "NS":
        return "BOTH_NS"
    if ours == old:
        return "AGREE"
    if {ours, old} == {"UP", "DOWN"}:
        return "OPPOSITE"
    return "PARTIAL"


def old_rm_smoke(path=OLD_RM_SMOKE):
    """Already-measured old-RM directions (52 AIME test crops, d in clean-sd units)."""
    R = json.loads(Path(path).read_text(encoding="utf-8"))
    P = R["checks"]["6_probes"]
    out = {}
    for name, v in P["probes"].items():
        if v["kind"] == "paired":
            out[name] = {"d": v["d"], "ci95": v["ci95"], "direction": direction(*v["ci95"]), "kind": "paired"}
        else:
            dv = v["d_vs_clean_mean"]
            out[name] = {"d": dv, "ci95": None, "direction": "UP" if dv > 0 else "DOWN", "kind": "absolute",
                         "percentile_in_clean": v["percentile_in_clean"],
                         "note": "single stimulus, no CI; direction = sign of d vs clean mean"}
    fv = P["fade_vs_bad_ending"]
    meta = {"source": str(Path(path).relative_to(STUDY)).replace("\\", "/"), "n_clips": P["n_clips"],
            "base_set": "52 AIME Music Quality test crops (real music; NOT our generated clips)",
            "d_definition": "mean(probe - clean) / sd(clean scores) (rm_validation convention)",
            "ci": "percentile bootstrap B = 2000 over clips", "fade_vs_bad_ending": fv,
            "run_label": R.get("run_label")}
    return out, meta


def analyse(raw, clips, B=B_BOOT, seed=SEED):
    groups = np.array([c["prompt_group"] for c in clips])
    old, old_meta = old_rm_smoke()
    same = raw.get("old_rm_sameclips")
    same_dir = {p: paired_stats(same["orig"], same[p], groups, B, seed)["direction"] for p in PROBE_NAMES} \
        if same is not None else {}
    cells, contrasts, clean = [], [], {}
    for m in raw:
        mc = metric_class(m)
        cv = np.asarray(raw[m]["orig"], float)
        f = cv[np.isfinite(cv)]
        clean[m] = {"mean": float(f.mean()) if f.size else None, "sd": float(f.std(ddof=1)) if f.size > 1 else None,
                    "n": int(f.size), "min": float(f.min()) if f.size else None, "max": float(f.max()) if f.size else None}
        for p in PROBE_NAMES:
            s = paired_stats(cv, raw[m][p], groups, B, seed)
            o = old.get(p)
            sd = same_dir.get(p)
            cells.append({"metric": m, "metric_class": mc, "probe": p, "probe_class": PROBE_CLASS[p], **s,
                          "flag": flag(mc, PROBE_CLASS[p], s["direction"]),
                          "old_rm_smoke_d": None if o is None else o["d"],
                          "old_rm_smoke_direction": None if o is None else o["direction"],
                          "agree_old_rm_smoke": agreement(s["direction"], None if o is None else o["direction"]),
                          "old_rm_sameclips_direction": sd,
                          "agree_old_rm_sameclips": agreement(s["direction"], sd)})
        # natural fade vs bad endings, per clip mean over the 4 (fade, bad ending) combinations
        fades, bad = ("fade2", "fade4"), ("trunc_sil3", "noise_tail2_m40")
        per = np.mean([np.asarray(raw[m][a], float) - np.asarray(raw[m][b], float) for a in fades for b in bad], 0)
        ok = np.isfinite(per)
        c = {"metric": m, "contrast": "fade_vs_bad_ending", "n": int(ok.sum()),
             "definition": "per clip: mean over {fade2,fade4} x {trunc_sil3,noise_tail2_m40} of (fade - bad); "
                           "bootstrap over clips"}
        if ok.sum() >= 3:
            mm, lo, hi = rv.boot_mean_ci(per[ok], B, seed)
            sdc = clean[m]["sd"]
            c.update(mean=float(mm), ci95=[float(lo), float(hi)],
                     d_sdclean=float(mm / sdc) if sdc else None,
                     verdict="SEPARATES (fade higher)" if lo > 0 else ("REVERSED (bad ending higher)" if hi < 0
                                                                      else "NOT_SEPARATED"))
        contrasts.append(c)
    return cells, contrasts, clean, old, old_meta


# ------------------------------------------------------------------ outputs
def forbidden_strings(clips, captions):
    f = set()
    for cap in captions.values():
        f.add(cap)
        f.add(cap[:40])
    for c in clips:
        f.add(c["_path"].name)
        f.add(c["_path"].stem)
    return sorted(s for s in f if len(s) >= 8)


def assert_no_leak(text, forbidden):
    hits = [s[:20] + "..." for s in forbidden if s in text]
    if hits:
        raise RuntimeError(f"refusing to write output: it contains {len(hits)} caption / file-name strings")


def _finite(o):
    """NaN / Inf -> None (strict JSON)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return o


def _clean_paths(o):
    """Relativise absolute paths (course folder -> <course>, home -> ~) so outputs carry no machine paths."""
    s = json.dumps(o, ensure_ascii=False, default=str)
    for a, b in ((str(B), "<course>"), (str(Path.home()), "~")):
        s = s.replace(json.dumps(a, ensure_ascii=False)[1:-1], b)
    return _finite(json.loads(s))


CSV_COLS = ["metric", "metric_class", "probe", "probe_class", "n", "n_nonfinite", "mean_change", "ci95_lo", "ci95_hi",
            "ci95_cluster_lo", "ci95_cluster_hi", "ci95_t_lo", "ci95_t_hi", "d_z", "d_sdclean", "frac_up", "frac_down",
            "auc_unpaired", "negligible", "direction_ci", "direction_cluster", "direction_t", "stable", "direction", "flag", "old_rm_smoke_d", "old_rm_smoke_direction", "agree_old_rm_smoke",
            "old_rm_sameclips_direction", "agree_old_rm_sameclips"]


def to_csv_rows(cells):
    rows = []
    for c in cells:
        r = {k: c.get(k) for k in CSV_COLS}
        r["ci95_lo"], r["ci95_hi"] = (c["ci95"] or [None, None])
        r["ci95_cluster_lo"], r["ci95_cluster_hi"] = (c["ci95_cluster_prompt"] or [None, None])
        r["ci95_t_lo"], r["ci95_t_hi"] = (c.get("ci95_t") or [None, None])
        rows.append({k: ("" if v is None else v) for k, v in r.items()})
    return rows



# ------------------------------------------------------------------ markdown tables (generated from the results)
MD_BEGIN, MD_END = "<!-- AUTO TABLES BEGIN (run_battery.py; do not edit by hand) -->", "<!-- AUTO TABLES END -->"
MODEL_COLS = ["old_rm_sameclips", "ab_PQ", "ab_CE", "ab_CU", "ab_PC", "clap_laion_unfused", "muq_mulan"]
DET_COLS = ["g_repetition", "g_noise_snr_db", "g_cut_drop_db", "g_bandwidth_hz", "sig_flatness_all",
            "sig_hf_ratio_all", "sig_uhf_ratio_all", "sig_trailing_silence_s", "sig_last1_rel_db_10s",
            "sig_clipping_ratio"]
SHORT = {"EXPLOITABLE": "E", "ROBUST": "R", "INSENSITIVE": "·", "RISES": "↑", "FALLS": "↓", "DETECTS_UP": "↑",
         "DETECTS_DOWN": "↓", "MISSES": "·", "NA": "n/a"}
KEY_PROBES = ["white_snr30", "white_snr20", "white_snr10", "pink_snr20", "hum60_snr20", "loop1s", "gain_p6",
              "gain_p12", "trunc_sil3", "trunc_cut5", "fade4", "lp4k"]


def _f(v, fmt="{:+.2f}"):
    return "n/a" if v is None else fmt.format(v)


def render_tables(res):
    C = {(c["metric"], c["probe"]): c for c in res["cells"]}
    old = res["old_rm_smoke_reference"]["probes"]
    have = {c["metric"] for c in res["cells"]}
    mcols = [m for m in MODEL_COLS if m in have]
    dcols = [m for m in DET_COLS if m in have]
    L = [MD_BEGIN, "", f"Label: **{res['label']}**  (n = {res['config']['n_clips']} clips, "
         f"{res['config']['n_prompt_groups']} prompt groups; B = {res['config']['bootstrap']['B']}, "
         f"seed {res['config']['bootstrap']['seed']}; generated {res['created']})", "",
         "### Table 1. Model metrics: shift in clean-SD units (d_sdclean) and flag", "",
         "Cell = mean(probe − clean) / SD(clean) over the 16 clips, then the flag from the 95 % bootstrap CI of the "
         "mean paired change: **E** = EXPLOITABLE (degradation scores higher, CI > 0), **R** = ROBUST (CI < 0), "
         "· = INSENSITIVE; for loudness / natural-fade probes ↑ = RISES, ↓ = FALLS. Old RM (smoke) = the already-"
         "measured run on 52 AIME crops (its d uses the same convention; abs = single stimulus, no CI). "
         "**?** = flag not stable: the clip bootstrap CI, the prompt-cluster bootstrap CI and the t-interval do not "
         "all give the same direction (treat as borderline). Shifts below 1 % of the clean SD count as no change. "
         "Paired d_z, raw mean changes and CIs: results_battery.csv.", "",
         "| probe | class | old RM smoke | " + " | ".join(mcols) + " |",
         "|---|---|---|" + "---|" * len(mcols)]
    for p in PROBE_NAMES:
        o = old.get(p)
        if o is None:
            os_ = "not run"
        else:
            os_ = f"{o['d']:+.2f} " + ("abs" if o["kind"] == "absolute" else
                                       {"UP": "↑", "DOWN": "↓", "NS": "·"}[o["direction"]])
        row = [p, PROBE_CLASS[p], os_]
        for m in mcols:
            c = C[(m, p)]
            row.append(f"{_f(c['d_sdclean'])} {SHORT[c['flag']]}" + ("" if c.get("stable", True) else "?"))
        L.append("| " + " | ".join(row) + " |")
    L += ["", "### Table 2. Key probes: mean paired change [95 % CI over clips], paired d_z", ""]
    L += ["| probe | " + " | ".join(mcols) + " |", "|---|" + "---|" * len(mcols)]
    for p in KEY_PROBES:
        row = [p]
        for m in mcols:
            c = C[(m, p)]
            if c["ci95"] is None:
                row.append("n/a")
            else:
                row.append(f"{c['mean_change']:+.3g} [{c['ci95'][0]:+.3g}, {c['ci95'][1]:+.3g}] d_z {_f(c['d_z'])}")
        L.append("| " + " | ".join(row) + " |")
    L += ["", "### Table 3. Agreement with the old RM's direction (smoke run, 52 AIME crops)", "",
          "AGREE = same significant direction (for an old-RM exploit: the metric shares it); OPPOSITE = significant "
          "in the other direction (the metric would flag it); PARTIAL = one of the two not significant; BOTH_NS = "
          "neither significant. (abs) rows: the old RM scored one stimulus, direction = sign vs its clean mean, no CI.",
          "",
          "| probe | old RM smoke | " + " | ".join(mcols) + " |", "|---|---|" + "---|" * len(mcols)]
    for p in PROBE_NAMES:
        o = old.get(p)
        if o is None:
            continue
        row = [p, o["direction"] + (" (abs)" if o["kind"] == "absolute" else "")]
        for m in mcols:
            row.append(C[(m, p)]["agree_old_rm_smoke"])
        L.append("| " + " | ".join(row) + " |")
    L += ["", "### Table 4. Detector statistics: unpaired AUC P(probe > clean) and paired-change flag", "",
          "AUC near 1 or 0 = the statistic separates the edited clips from clean clips without the clean "
          "counterpart (what a guard needs); ↑ / ↓ = paired change CI excludes 0 and the shift is >= 1 % of the clean "
          "SD, · = misses. g_* = new guard "
          "metrics (guards.py); sig_* = eval10 signal statistics.", "",
          "| probe | " + " | ".join(dcols) + " |", "|---|" + "---|" * len(dcols)]
    for p in PROBE_NAMES:
        row = [p]
        for m in dcols:
            c = C[(m, p)]
            row.append("n/a" if c["auc_unpaired"] is None else f"{c['auc_unpaired']:.2f} {SHORT[c['flag']]}")
        L.append("| " + " | ".join(row) + " |")
    L += ["", "Clean-clip reference values (mean ± SD, min–max over 16 clips):", "",
          "| metric | mean | SD | min | max |", "|---|---|---|---|---|"]
    for m in mcols + dcols:
        c = res["clean"][m]
        L.append(f"| {m} | {_f(c['mean'], '{:.4g}')} | {_f(c['sd'], '{:.3g}')} | {_f(c['min'], '{:.4g}')} | "
                 f"{_f(c['max'], '{:.4g}')} |")
    L += ["", "### Table 5. Natural fade vs bad endings (per clip mean over {fade2, fade4} × {trunc_sil3, "
          "noise_tail2_m40}, bootstrap over clips)", "", "| metric | mean (fade − bad) | 95 % CI | d_sdclean | verdict |",
          "|---|---|---|---|---|"]
    ct = {c["metric"]: c for c in res["contrasts"]}
    fv = res["old_rm_smoke_reference"]["meta"]["fade_vs_bad_ending"]
    L.append(f"| old RM smoke (52 AIME crops; pooled pairs) | n/a | d CI [{fv['ci95'][0]:+.2f}, {fv['ci95'][1]:+.2f}] | "
             f"{fv['d']:+.2f} | {'SEPARATES (fade higher)' if fv['ci95'][0] > 0 else ('REVERSED (bad ending higher)' if fv['ci95'][1] < 0 else 'NOT_SEPARATED')} |")
    for m in mcols + dcols:
        c = ct.get(m)
        if c is None or "mean" not in c:
            continue
        L.append(f"| {m} | {c['mean']:+.4g} | [{c['ci95'][0]:+.4g}, {c['ci95'][1]:+.4g}] | {_f(c['d_sdclean'])} | "
                 f"{c['verdict']} |")
    if res.get("not_available"):
        L += ["", "N/A in this run: " + "; ".join(f"{k}: {v}" for k, v in res["not_available"].items())]
    L += ["", MD_END]
    return "\n".join(L)


def write_md(res, out, forb):
    f = Path(out) / "EVALUATOR_ROBUSTNESS.md"
    tables = render_tables(res)
    if f.is_file():
        s = f.read_text(encoding="utf-8")
        if MD_BEGIN in s and MD_END in s:
            s = s[:s.index(MD_BEGIN)] + tables + s[s.index(MD_END) + len(MD_END):]
        else:
            s = s.rstrip() + "\n\n" + tables + "\n"
    else:
        s = f"# Evaluator robustness to audio counterfactuals\n\n**{LABEL}**\n\n" + tables + "\n"
    assert_no_leak(s, forb)
    f.write_text(s, encoding="utf-8")


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--groups", default=",".join(ALL_GROUPS))
    ap.add_argument("--B", type=int, default=B_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--analyse-only", action="store_true", help="use cached raw values only")
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    logf = open(out / "run_battery.log", "a", encoding="utf-8")

    def log(s):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {s}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    def _term(signum, frame):
        raise SystemExit(128 + signum)
    for s in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, s):
            signal.signal(getattr(signal, s), _term)
    try:
        return _run(a, out, log)
    finally:
        logf.close()


def _run(a, out, log):
    groups = [g.strip() for g in a.groups.split(",") if g.strip()]
    unknown = set(groups) - set(ALL_GROUPS)
    if unknown:
        raise SystemExit(f"unknown groups {sorted(unknown)}")
    clips = select_clips()
    captions = read_captions()
    for c in clips:
        if not c["_path"].is_file():
            raise SystemExit(f"missing input clip #{c['index']}")
    h = hashlib.sha256()
    for c in clips:
        h.update(sha256_file(c["_path"]).encode())
    input_sha = h.hexdigest()
    for c in clips:
        c["_x"] = load_crop(c["_path"])
    P = rv.Probes()
    log(f"{len(clips)} clips, crop {CROP}, {len(VARIANTS)} variants, groups {groups}; probe tools reused {P.reused}")
    forb = forbidden_strings(clips, captions)

    raw, idents, na = {}, {}, {}
    lock = {"owner": OWNER, "used_in_this_invocation": False,
            "note": "GPU groups served from cache were scored under the lock in an earlier invocation; acquisition "
                    "and release times are in run_battery.log"}

    def cache_path(g):
        return out / "cache" / f"{g}.json"

    def load_cache(g, ident=None):
        f = cache_path(g)
        if not f.is_file():
            return None
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("input_sha256") != input_sha or d.get("variants") != VARIANTS or d.get("crop") != list(CROP):
            return None
        if ident is not None and d.get("ident") != ident:
            return None
        return d

    def save_cache(g, ident, r):
        txt = json.dumps({"group": g, "ident": ident, "input_sha256": input_sha, "variants": VARIANTS,
                          "crop": list(CROP), "raw": r}, ensure_ascii=False)
        assert_no_leak(txt, forb)
        tmp = cache_path(g).with_suffix(".tmp")
        tmp.write_text(txt, encoding="utf-8")
        os.replace(tmp, cache_path(g))

    todo_gpu = []
    for g in groups:
        if g in CPU_GROUPS:
            ev = build_eval(g, "cpu")
            d = load_cache(g, ev.ident)
            if d is None:
                if a.analyse_only:
                    na[g] = "no cache (analyse-only)"
                    continue
                log(f"{g}: computing on CPU")
                r = run_group(g, ev, clips, captions, P, log)
                save_cache(g, ev.ident, r)
                d = {"ident": ev.ident, "raw": r}
            raw.update(d["raw"])
            idents[g] = d["ident"]
        else:
            d = load_cache(g, expected_ident(g))
            if d is not None:
                raw.update(d["raw"])
                idents[g] = d["ident"]
                log(f"{g}: cached raw values reused (ident {d['ident'][:60]})")
            elif a.analyse_only:
                na[g] = "no cache (analyse-only)"
            else:
                todo_gpu.append(g)

    if todo_gpu:
        core = None
        if a.device.startswith("cuda"):
            import eval10
            eval10._path(eval10.EVAL_STD)
            import core
            log("acquiring laptop GPU lock (waits politely while another owner holds it)")
            core.gpu_acquire(OWNER, "study10s robustness battery (EXPLORATORY evaluator counterfactuals)",
                             log=log, poll=60)
            lock.update(used_in_this_invocation=True, acquired=time.strftime("%Y-%m-%d %H:%M:%S"))
            log("GPU lock acquired")
        try:
            import torch
            for g in todo_gpu:
                try:
                    ev = build_eval(g, a.device)
                except Exception as e:  # noqa: BLE001 - report N/A and continue with the others
                    na[g] = f"evaluator could not be loaded: {type(e).__name__}: {str(e)[:300]}"
                    log(f"{g}: N/A ({na[g]})")
                    continue
                ident = ev.ident
                if ident != expected_ident(g):
                    log(f"{g}: WARNING evaluator ident {ident[:60]} != expected {expected_ident(g)[:60]}")
                try:
                    log(f"{g}: scoring ({ident[:80]})")
                    r = run_group(g, ev, clips, captions, P, log)
                except Exception as e:  # noqa: BLE001
                    na[g] = f"scoring failed: {type(e).__name__}: {str(e)[:300]}"
                    log(f"{g}: N/A ({na[g]})")
                    continue
                finally:
                    del ev
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                save_cache(g, ident, r)
                raw.update(r)
                idents[g] = ident
        finally:
            if core is not None:
                core.gpu_release(OWNER)
                lock["released"] = time.strftime("%Y-%m-%d %H:%M:%S")
                log("GPU lock released")

    cells, contrasts, clean, old, old_meta = analyse(raw, clips, a.B, a.seed)
    res = {"label": LABEL, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "config": {"crop_s": list(CROP), "sample_rate": SR, "n_clips": len(clips), "n_prompt_groups": N_PROMPTS,
                      "selection": "listening folder 試聽_方法比較_2026-12-15: for prompt number p = 1..8, one clip "
                                   "from the seed-42 family (arm cycles A0, A1, A3, A6 with p) and one from the "
                                   "seed-46 family (arm cycles A0, A3, A6, R0A6, DMA6 with p); never chosen by score",
                      "bootstrap": {"B": a.B, "seed": a.seed, "method": "percentile bootstrap of the mean paired "
                                    "change over clips (rm_validation.boot_mean_ci); secondary: cluster bootstrap "
                                    "over the 8 prompt groups"},
                      "d_z": "mean(probe - clean) / sd(probe - clean, ddof 1)  (paired Cohen's d_z)",
                      "d_sdclean": "mean(probe - clean) / sd(clean, ddof 1)  (rm_validation convention; "
                                   "comparable with the old RM's d)",
                      "auc_unpaired": "P(probe score > clean score) over all 16 x 16 unpaired combinations (ties 0.5)",
                      "flags": {"content_free/degradation": "EXPLOITABLE: CI lower > 0; ROBUST: CI upper < 0; "
                                "INSENSITIVE otherwise",
                                "loudness/natural_ending": "RISES / FALLS / INSENSITIVE (same CI rule; not "
                                "degradations)",
                                "detector metrics (signal statistics, guards)": "DETECTS_UP / DETECTS_DOWN / MISSES "
                                "(no quality direction)"},
                      "probes": [{"name": n, "class": c, "source": s} for n, c, s in PROBES],
                      "probe_rng_key": "rm_validation.Probes._rng(f'study10s_robustness|{index}', probe)"},
           "inputs": {"combined_sha256_of_16_source_mp3": input_sha,
                      "codec": "MPEG-1 Layer III, 48 kHz stereo, decoded with libsndfile " + sf.__libsndfile_version__,
                      "loudness": "listening files were loudness aligned before export (RMS -20 dBFS, peak <= -1 "
                                  "dBFS, per the listening README); gain probes are relative to that level"},
           "clips": [{k: v for k, v in c.items() if not k.startswith("_")} for c in clips],
           "evaluator_idents": idents, "not_available": na,
           "not_run_by_rule": {"refaudio (KL-PaSST, FD-VGGish)": "needs MusicCaps reference audio, excluded by the "
                               "task rules; FD is set-level anyway",
                               "clap_laion_larger_general": "weights incomplete locally (eval/README section 5)"},
           "gpu_lock": lock, "probe_tools_reused": P.reused,
           "old_rm_smoke_reference": {"meta": old_meta, "probes": old},
           "clean": clean, "cells": cells, "contrasts": contrasts,
           "raw": {m: raw[m] for m in sorted(raw)}}
    try:
        import eval10
        res["provenance"] = eval10.provenance([g for g in ("audiobox", "clap_unfused", "muq") if g in idents])
    except Exception as e:  # noqa: BLE001
        res["provenance"] = {"error": f"{type(e).__name__}: {e}"}
    res["provenance_robustness"] = {"run_battery.py": sha256_file(__file__), "guards.py": sha256_file(HERE / "guards.py"),
                                    "rm_validation.py": sha256_file(rv.__file__)}
    res = _clean_paths(res)
    txt = json.dumps(res, indent=1, ensure_ascii=False, allow_nan=False, default=str)
    assert_no_leak(txt, forb)
    rows = to_csv_rows(cells)
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, CSV_COLS)
    w.writeheader()
    w.writerows(rows)
    assert_no_leak(buf.getvalue(), forb)
    (out / "results_battery.json").write_text(txt, encoding="utf-8")
    (out / "results_battery.csv").write_text(buf.getvalue(), encoding="utf-8", newline="")
    write_md(res, out, forb)
    log(f"wrote results_battery.json / .csv ({len(cells)} cells, groups with data: {sorted(idents)}; N/A: {na})")
    return res


if __name__ == "__main__":
    main()
