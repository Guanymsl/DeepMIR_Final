"""Stage 0 analysis: calibration, R1/R2, paired corruption deltas, correlations, source separation, M3 parity, the
pre-registered Audiobox gate and the Phase-3 advantage simulation on the X06 Base BoN pool. CPU only, no model.

  python analyze.py [--calibration calibration.json] [--out <dir>]
Without --calibration the z-statistics are PROVISIONAL: population mean / std (ddof = 0) of the B0 Base D100 clean
clips (the dev set, not the Phase-3 train split). With an official calibration.json ({"status": "official",
"stats": {"m3": {"mean", "std"}, "ce": ..., "pq": ..., "ab_raw": ...}, ...}) everything is recomputed from it.
Definitions (Phase-3 spec section 5): z_k = (r_k - mu_k) / max(std_k, 1e-6); AB_raw = (z_CE + z_PQ) / 2;
z_AB = (AB_raw - mu_AB) / max(std_AB, 1e-6); R0 = z_M3; R1 = (z_M3 + z_AB) / 2; R2 = min(z_M3, z_AB).
Bootstrap: paired prompt bootstrap, 4000 draws, one index matrix from numpy default_rng(42) reused for every contrast
(all contrasts share the same 100 sorted prompt ids), percentile 95% CI.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s0common as S  # noqa: E402

EPS = 1e-6
N_BOOT = 4000
ADV_CLIP = 5.0          # configs/expr4.yaml:43 advantage.clip; mapping algorithms/diffusion_nft.py:26-29
METRICS = ["m3", "ce", "pq", "z_m3", "ab_z", "r1", "r2"]
TABLE_METRICS = ["m3", "ce", "pq", "ab_z", "r1", "r2"]
METRIC_HEAD = {"m3": "M3 (higher better)", "ce": "Audiobox CE (higher better)", "pq": "Audiobox PQ (higher better)",
               "ab_z": "AB z (higher better)", "r1": "R1 (higher better)", "r2": "R2 (higher better)",
               "z_m3": "z(M3) (higher better)"}


def load_scores(prefix: str, cols) -> dict:
    out = {}
    for f in sorted((S.WORK / "scores").glob(prefix + "_s*.csv")):
        for r in S.read_csv(f):
            out[(r["clip_id"], r["sha256"])] = {c: float(r[c]) for c in cols} | {"device": r["device"]}
    return out


def boot_ci(d: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    d = np.asarray(d, np.float64)
    m = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def pearson(a, b) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def calibration(rows, path):
    if path:
        cal = json.loads(Path(path).read_text())
        st = cal["stats"]
        return {k: (float(st[k]["mean"]), float(st[k]["std"])) for k in ("m3", "ce", "pq", "ab_raw")}, \
            cal.get("status", "official"), cal
    base = [r for r in rows if r["source"] == "B0" and r["variant"] == "clean"]
    if len(base) != 100:
        raise RuntimeError(f"provisional calibration needs 100 B0 clean clips, have {len(base)}")
    stats = {}
    for k in ("m3", "ce", "pq"):
        v = np.array([r[k] for r in base], np.float64)
        stats[k] = (float(v.mean()), float(v.std(ddof=0)))
    zc = (np.array([r["ce"] for r in base]) - stats["ce"][0]) / max(stats["ce"][1], EPS)
    zp = (np.array([r["pq"] for r in base]) - stats["pq"][0]) / max(stats["pq"][1], EPS)
    ab = (zc + zp) / 2
    stats["ab_raw"] = (float(ab.mean()), float(ab.std(ddof=0)))
    meta = {"status": "PROVISIONAL", "set": "B0 Base D100 dev clean clips (k0, CFG 1, 50 steps, RTX 5090)",
            "n": len(base), "ddof": 0, "eps": EPS, "m3_device": "cpu", "audiobox_device": "cpu",
            "note": "Stage-0 placeholder; the official calibration uses Base train-split audio (later GPU item)",
            "stats": {k: {"mean": m, "std": s} for k, (m, s) in stats.items()}}
    return stats, "PROVISIONAL", meta


def apply_cal(r, st):
    z = lambda k, v: (v - st[k][0]) / max(st[k][1], EPS)  # noqa: E731
    r["z_m3"], r["z_ce"], r["z_pq"] = z("m3", r["m3"]), z("ce", r["ce"]), z("pq", r["pq"])
    r["ab_raw"] = (r["z_ce"] + r["z_pq"]) / 2
    r["ab_z"] = z("ab_raw", r["ab_raw"])
    r["r1"] = (r["z_m3"] + r["ab_z"]) / 2
    r["r2"] = min(r["z_m3"], r["ab_z"])


def fmt(v, nd=3):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "NA" if v in (None, "") else str(v)
    return "NA" if not math.isfinite(x) else f"{x:.{nd}f}"


def write_md(path, rows, cols, title, note="", heads=None):
    heads = heads or {}
    lines = [f"# {title}", ""] + ([note, ""] if note else [])
    lines.append("| " + " | ".join(heads.get(c, c) for c in cols) + " |")
    lines.append("|" + "---|" * len(cols))
    for r in rows:
        lines.append("| " + " | ".join(fmt(r.get(c)) if isinstance(r.get(c), float) else str(r.get(c, "NA"))
                                       for c in cols) + " |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def advantages(R: np.ndarray) -> np.ndarray:
    """Phase-3 spec section 8: per-prompt centering, ONE population std over all 16 rewards. R [4, 4]."""
    R = np.asarray(R, np.float64)
    return (R - R.mean(axis=1, keepdims=True)) / max(float(R.std(ddof=0)), EPS)


def nft_weight(A: np.ndarray) -> np.ndarray:
    return np.clip(0.5 + np.clip(A, -ADV_CLIP, ADV_CLIP) / (2 * ADV_CLIP), 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration")
    ap.add_argument("--out", default=str(S.WORK / "analysis"))
    ap.add_argument("--allow-partial", action="store_true", help="analyse whatever is scored so far")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = S.read_csv(S.WORK / "manifests" / "sources.csv")
    man_rows = {}
    for s in S.SOURCE_KEYS:
        p = S.WORK / "manifests" / f"corrupt_{s}.csv"
        if p.exists():
            for r in S.read_csv(p):
                man_rows[r["clip_id"]] = r
            clips += S.read_csv(p)
    m3 = load_scores("m3_cpu_main", ["m3"])
    ab = load_scores("ab_cpu_main", ["ce", "cu", "pc", "pq"])
    gpu = {r["clip_id"]: float(r["m3_gpu_evd"]) for r in S.read_csv(S.WORK / "manifests" / "sources.csv")}
    evd = {}
    for src in S.SOURCES:
        for r in S.read_csv(S.EXT / src["per_clip"]):
            if (src["model"] is None or r["model"] == src["model"]) and r["k"] == "0" and r["cfg_scale"] in ("1", "1.0") \
                    and r["steps"] == "50":
                evd[(src["key"], r["prompt_id"])] = r
    rows, missing = [], 0
    for c in clips:
        k = (c["clip_id"], c["sha256"])
        if k not in m3 or k not in ab:
            missing += 1
            continue
        fam, sev, _ = S.VARIANTS[c["variant"]]
        e = evd[(c["source"], c["prompt_id"])]
        rows.append(dict(clip_id=c["clip_id"], source=c["source"], source_label=S.SOURCE_BY_KEY[c["source"]]["label"],
                         candidate_label=S.SOURCE_BY_KEY[c["source"]]["candidate"], variant=c["variant"],
                         corruption=fam, severity=sev, prompt_id=c["prompt_id"], sha256=c["sha256"],
                         m3=m3[k]["m3"], m3_device=m3[k]["device"],
                         m3_gpu_evd=gpu.get(c["clip_id"], float("nan")) if c["variant"] == "clean" else float("nan"),
                         ce=ab[k]["ce"], pq=ab[k]["pq"], cu=ab[k]["cu"], pc=ab[k]["pc"], ab_device=ab[k]["device"],
                         clap_evd=float(e["clap"]) if c["variant"] == "clean" else float("nan"),
                         kl_passt_evd=float(e["kl_passt"]) if c["variant"] == "clean" else float("nan"),
                         loudness_gap_lu=float(man_rows[c["clip_id"]]["loudness_gap_lu"]) if c["clip_id"] in man_rows
                         else 0.0))
    expected = 600 * len(S.VARIANTS)
    S.log(f"analysis: {len(rows)} scored clips, {missing} not yet scored (expected {expected})")
    if missing and not a.allow_partial:
        raise SystemExit("scores incomplete; rerun with --allow-partial for an interim analysis")
    st, status, calmeta = calibration(rows, a.calibration)
    for r in rows:
        apply_cal(r, st)
        r["calibration_status"] = status
    S.write_json(out / "calibration_used.json", calmeta)
    fields = ["clip_id", "source", "source_label", "candidate_label", "variant", "corruption", "severity", "prompt_id",
              "sha256", "m3", "m3_device", "m3_gpu_evd", "ce", "pq", "cu", "pc", "ab_device", "z_m3", "z_ce", "z_pq",
              "ab_raw", "ab_z", "r1", "r2", "calibration_status", "clap_evd", "kl_passt_evd", "loudness_gap_lu"]
    S.write_csv(out / "offline_reward_scores.csv", rows, fields)

    # ------------------------------------------------------------------ paired corruption deltas (table02)
    by = {(r["source"], r["variant"], r["prompt_id"]): r for r in rows}
    pids = sorted({r["prompt_id"] for r in rows if r["source"] == "B0" and r["variant"] == "clean"})
    idx = np.random.default_rng(42).integers(0, len(pids), size=(N_BOOT, len(pids)))
    t2 = []
    deltas = defaultdict(dict)
    for s in S.SOURCE_KEYS:
        for v in S.CORRUPTIONS:
            have = [p for p in pids if (s, v, p) in by and (s, "clean", p) in by]
            if len(have) != len(pids):
                continue
            fam, sev, _ = S.VARIANTS[v]
            for m in METRICS:
                cl = np.array([by[(s, "clean", p)][m] for p in pids])
                co = np.array([by[(s, v, p)][m] for p in pids])
                d = co - cl
                deltas[(s, v)][m] = d
                mean, lo, hi = boot_ci(d, idx)
                t2.append(dict(source=s, corruption=fam, severity=sev, variant=v, metric=m, n_pairs=len(pids),
                               clean_mean=float(cl.mean()), corrupted_mean=float(co.mean()), paired_delta=mean,
                               ci_low=lo, ci_high=hi, share_positive=float((d > 0).mean()),
                               calibration_status=status if m in ("z_m3", "ab_z", "r1", "r2") else "raw",
                               m3_device="cpu", audiobox_device="cpu"))
    S.write_csv(out / "table02_offline_robustness.csv", t2,
                ["source", "corruption", "severity", "variant", "metric", "n_pairs", "clean_mean", "corrupted_mean",
                 "paired_delta", "ci_low", "ci_high", "share_positive", "calibration_status", "m3_device",
                 "audiobox_device"])

    t2md = [dict(r, metric=METRIC_HEAD.get(r["metric"], r["metric"])) for r in t2 if r["metric"] in TABLE_METRICS]
    write_md(out / "table02_offline_robustness.md", t2md,
             ["source", "corruption", "severity", "metric", "n_pairs", "clean_mean", "corrupted_mean", "paired_delta",
              "ci_low", "ci_high"], "Table 02: offline robustness (paired corrupted minus clean, D100)",
             "Paired prompt bootstrap 95% CI (4000 draws, default_rng(42)). M3 / Audiobox on CPU. Calibrated metrics: "
             f"{status}. Sources: automatic-metric candidate labels, not human judgments. Higher is better for every "
             "reward metric; a negative delta means the reward penalises the corruption.")
    lvl = []
    for s in S.SOURCE_KEYS:
        if (s, "lpf4k_raw") in deltas and (s, "lpf4k_lm") in deltas:
            for m in METRICS:
                d = deltas[(s, "lpf4k_raw")][m] - deltas[(s, "lpf4k_lm")][m]
                mean, lo, hi = boot_ci(d, idx)
                lvl.append(dict(source=s, contrast="lpf4k_raw_minus_lpf4k_lm", metric=m, n_pairs=len(d), delta=mean,
                                ci_low=lo, ci_high=hi))
    if lvl:
        S.write_csv(out / "table_s0_level_control.csv", lvl, list(lvl[0].keys()))
    ex = []
    for s, v in (("B0", "lpf4k_lm"), ("B2s43", "lpf4k_lm"), ("B0", "noise_snr10"), ("B0", "mp3_32k")):
        if (s, v) not in deltas:
            continue
        d = deltas[(s, v)]
        order = np.argsort(-d["m3"])
        for rank, i in enumerate(list(order[:3]) + list(order[-2:])):
            ex.append(dict(source=s, variant=v, prompt_id=pids[i], rank_by_delta_m3=int(np.where(order == i)[0][0]) + 1,
                           delta_m3=float(d["m3"][i]), delta_ce=float(d["ce"][i]), delta_pq=float(d["pq"][i]),
                           delta_ab_z=float(d["ab_z"][i])))
    if ex:
        S.write_csv(out / "table_s0_examples.csv", ex, list(ex[0].keys()))
    aud = []
    for v in S.CORRUPTIONS:
        mr = [r for r in man_rows.values() if r["variant"] == v]
        if not mr:
            continue
        gaps = np.array([float(r["loudness_gap_lu"]) for r in mr])
        lags = sorted({r["mp3_lag_samples"] for r in mr if r.get("mp3_lag_samples")})
        kb = sorted({r["mp3_kbps_header"] for r in mr if r.get("mp3_kbps_header")})
        aud.append(dict(variant=v, n=len(mr), loudness_change_mean_lu=float(gaps.mean()),
                        loudness_change_max_abs_lu=float(np.abs(gaps).max()),
                        peak_max=float(max(float(r["peak"]) for r in mr)),
                        mp3_header_kbps=";".join(kb), mp3_lags_samples=";".join(lags)))
    if aud:
        S.write_csv(out / "table_s0_corruption_audit.csv", aud, list(aud[0].keys()))

    # ------------------------------------------------------------------ source separation (clean, paired by prompt)
    sep = []
    for comp in ("B0", "B3"):
        for s in S.SOURCE_KEYS:
            if s == comp:
                continue
            if not all((x, "clean", p) in by for x in (s, comp) for p in pids):
                continue
            for m in METRICS + ["clap_evd", "kl_passt_evd"]:
                d = np.array([by[(s, "clean", p)][m] - by[(comp, "clean", p)][m] for p in pids])
                mean, lo, hi = boot_ci(d, idx)
                sep.append(dict(source=s, comparator=comp, metric=m, n_prompts=len(pids), delta=mean, ci_low=lo,
                                ci_high=hi, share_positive=float((d > 0).mean()),
                                device="gpu (Phase-2 EVD)" if m.endswith("_evd") else "cpu"))
    S.write_csv(out / "table_s0_source_separation.csv", sep,
                ["source", "comparator", "metric", "n_prompts", "delta", "ci_low", "ci_high", "share_positive", "device"])

    # ------------------------------------------------------------------ correlations
    cor = []
    sets = {"B0_clean": [r for r in rows if r["source"] == "B0" and r["variant"] == "clean"],
            "all_clean": [r for r in rows if r["variant"] == "clean"],
            "all_clips": rows}
    pairs = [("m3", "ce"), ("m3", "pq"), ("ce", "pq"), ("m3", "ab_z"), ("m3", "r1"), ("m3", "r2"), ("ab_z", "r1"),
             ("ab_z", "r2")]
    for name, rs in sets.items():
        if len(rs) < 3:
            continue
        for x, y in pairs:
            u, w = np.array([r[x] for r in rs]), np.array([r[y] for r in rs])
            cor.append(dict(set=name, kind="levels", x=x, y=y, n=len(rs), spearman=spearman(u, w), pearson=pearson(u, w)))
    for v in S.CORRUPTIONS + ["all_corruptions"]:
        ks = [k for k in deltas if (v == "all_corruptions" or k[1] == v)]
        if not ks:
            continue
        for x, y in (("m3", "ce"), ("m3", "pq"), ("m3", "ab_z"), ("ce", "pq")):
            u = np.concatenate([deltas[k][x] for k in ks])
            w = np.concatenate([deltas[k][y] for k in ks])
            cor.append(dict(set=f"delta_{v}", kind="paired_deltas_all_sources", x=x, y=y, n=len(u),
                            spearman=spearman(u, w), pearson=pearson(u, w)))
    S.write_csv(out / "table_s0_correlations.csv", cor, ["set", "kind", "x", "y", "n", "spearman", "pearson"])

    # ------------------------------------------------------------------ M3 parity: CPU vs GPU EVD on clean clips
    par = [(r["m3"], r["m3_gpu_evd"]) for r in rows if r["variant"] == "clean" and math.isfinite(r["m3_gpu_evd"])]
    parity = {}
    if par:
        c, g = np.array(par).T
        dd = np.abs(c - g)
        parity = {"n": int(len(c)), "max_abs_diff": float(dd.max()), "mean_abs_diff": float(dd.mean()),
                  "median_abs_diff": float(np.median(dd)), "mean_signed_cpu_minus_gpu": float((c - g).mean()),
                  "pearson": pearson(c, g), "spearman": spearman(c, g), "tolerance": 1e-3,
                  "pass": bool(dd.max() <= 1e-3),
                  "note": "CPU M3 (MERT float32) vs GPU EVD M3 (MERT CUDA fp16 autocast), same files, same adapter r2"}
    # ------------------------------------------------------------------ Audiobox cross-device parity (same files)
    ab_par = []
    for f in sorted((S.WORK / "scores").glob("ab_cuda_*.csv")):
        other = {(r["clip_id"], r["sha256"]): r for r in S.read_csv(f)}
        keys = sorted(set(other) & set(ab))
        if not keys:
            continue
        for ax in ("ce", "pq", "cu", "pc"):
            x = np.array([ab[k][ax] for k in keys])
            y = np.array([float(other[k][ax]) for k in keys])
            d = np.abs(x - y)
            ab_par.append(dict(file=f.name, device_b=other[keys[0]]["device_name"], axis=ax, n_files=len(keys),
                               max_abs_diff=float(d.max()), mean_abs_diff=float(d.mean()),
                               pass_1e3=bool(d.max() <= 1e-3 and len(keys) >= 50)))
    if ab_par:
        S.write_csv(out / "table_s0_audiobox_parity.csv", ab_par, list(ab_par[0].keys()))
    # ------------------------------------------------------------------ pre-registered Audiobox gate (Audiobox only)
    base = sets["B0_clean"]
    src0 = {r["prompt_id"]: r for r in S.read_csv(S.WORK / "manifests" / "sources.csv") if r["source"] == "B0"}
    cor0 = {(r["variant"], r["prompt_id"]): r for r in man_rows.values() if r["source"] == "B0"}
    ab_base = [ab.get((r["clip_id"], r["sha256"])) for r in src0.values()]
    gate = {"definition": "FAIL if any Audiobox score is nonfinite, if CE or PQ std across B0 clean clips < 1e-3, or "
                          "if on B0 clean either severe corruption (Gaussian SNR 10 dB, MP3 32 kbps) does NOT lower PQ "
                          "with the 95% paired-bootstrap CI upper bound < 0.",
            "checks": {}}
    allab = [v[m] for k, v in ab.items() for m in ("ce", "pq", "cu", "pc")]
    gate["checks"]["n_audiobox_scores"] = len(ab)
    gate["checks"]["all_finite"] = bool(np.isfinite(allab).all()) if allab else None
    full_base = all(x is not None for x in ab_base) and len(ab_base) == 100
    for m in ("ce", "pq"):
        sd = float(np.std([x[m] for x in ab_base], ddof=0)) if full_base else float("nan")
        gate["checks"][f"{m}_std_B0_clean"] = sd
        gate["checks"][f"{m}_not_constant"] = bool(sd >= 1e-3) if full_base else None
    gidx = np.random.default_rng(42).integers(0, 100, size=(N_BOOT, 100))
    for v in ("noise_snr10", "mp3_32k"):
        pp = sorted(src0)
        pairs_ = [(ab.get((src0[p]["clip_id"], src0[p]["sha256"])),
                   ab.get((cor0[(v, p)]["clip_id"], cor0[(v, p)]["sha256"])) if (v, p) in cor0 else None) for p in pp]
        if len(pairs_) == 100 and all(x is not None and y is not None for x, y in pairs_):
            d = np.array([y["pq"] - x["pq"] for x, y in pairs_])
            mean, lo, hi = boot_ci(d, gidx)
            gate["checks"][f"pq_drop_{v}"] = {"n_pairs": 100, "paired_delta": mean, "ci_low": lo, "ci_high": hi}
            gate["checks"][f"pq_drop_{v}_pass"] = bool(hi < 0)
        else:
            gate["checks"][f"pq_drop_{v}"] = None
            gate["checks"][f"pq_drop_{v}_pass"] = None
    vals = [gate["checks"][k] for k in ("all_finite", "ce_not_constant", "pq_not_constant", "pq_drop_noise_snr10_pass",
                                        "pq_drop_mp3_32k_pass")]
    gate["verdict"] = "INCOMPLETE" if any(v is None for v in vals) else ("PASS" if all(vals) else "FAIL")

    # ------------------------------------------------------------------ X06 Base BoN pool: variance + advantage sim
    bon_info = {}
    bon_ab = load_scores("ab_cpu_bon", ["ce", "cu", "pc", "pq"]) | {k: v for k, v in ab.items() if k[0].startswith("BON|")}
    bon_rows = S.read_csv(S.WORK / "manifests" / "bon_base.csv")
    have = [r for r in bon_rows if (r["clip_id"], r["sha256"]) in bon_ab]
    if len(have) == len(bon_rows):
        # M3 on the BoN pool: GPU (X06 EVD) values with an M3 calibration on the SAME device (B0 clean m3_gpu_evd);
        # Audiobox: CPU with the Stage-0 calibration above.
        g0 = np.array([r["m3_gpu_evd"] for r in base], np.float64)
        st_bon = dict(st)
        st_bon["m3"] = (float(g0.mean()), float(g0.std(ddof=0))) if a.calibration is None else st["m3"]
        recs = []
        for r in have:
            x = dict(m3=float(r["m3_gpu_evd"]), **{k: bon_ab[(r["clip_id"], r["sha256"])][k] for k in ("ce", "pq")})
            apply_cal(x, st_bon)
            recs.append((r["prompt_id"], x))
        prompts = sorted({p for p, _ in recs})
        table = {m: np.array([[x[m] for p2, x in recs if p2 == p] for p in prompts]) for m in ("m3", "z_m3", "ab_z", "r1", "r2", "ce", "pq")}
        var = []
        for m, arr in table.items():
            within = float(np.sqrt(arr.var(axis=1, ddof=0).mean()))
            total = float(arr.reshape(-1).std(ddof=0))
            between = float(arr.mean(axis=1).std(ddof=0))
            var.append(dict(metric=m, n_prompts=arr.shape[0], k_per_prompt=arr.shape[1], within_prompt_rms_std=within,
                            between_prompt_std=between, total_std=total, within_over_total=within / total))
        rng = np.random.default_rng(42)
        sims = defaultdict(list)
        r0_parity = defaultdict(list)
        agree = defaultdict(list)
        for _ in range(N_BOOT):
            ps = rng.choice(len(prompts), 4, replace=False)
            ks = np.stack([rng.choice(table["m3"].shape[1], 4, replace=False) for _ in range(4)])
            for m in ("m3", "z_m3", "ab_z", "r1", "r2"):
                R = np.stack([table[m][p][k] for p, k in zip(ps, ks)])
                A = advantages(R)
                sims[m].append(A.reshape(-1))
            Rm = np.stack([table["m3"][p][k] for p, k in zip(ps, ks)])
            Rz = (Rm - st_bon["m3"][0]) / max(st_bon["m3"][1], EPS)
            r0_parity["float64_maxstd_1e-6"].append(float(np.abs(advantages(Rm) - advantages(Rz)).max()))
            plus = lambda R: (R - R.mean(axis=1, keepdims=True)) / (R.std() + 1e-4)      # formal (std + eps) form
            r0_parity["float64_std_plus_1e-4"].append(float(np.abs(plus(Rm) - plus(Rz)).max()))
            m32, z32 = Rm.astype(np.float32), Rz.astype(np.float32)
            a32 = (m32 - m32.mean(axis=1, keepdims=True)) / max(float(m32.std()), EPS)
            b32 = (z32 - z32.mean(axis=1, keepdims=True)) / max(float(z32.std()), EPS)
            r0_parity["float32_maxstd_1e-6"].append(float(np.abs(a32 - b32).max()))
            a0 = sims["z_m3"][-1]
            for m in ("ab_z", "r1", "r2"):
                am = sims[m][-1]
                agree[m].append((float(np.corrcoef(a0, am)[0, 1]), float(np.mean(np.sign(a0) == np.sign(am)))))
        adv = []
        for m, lst in sims.items():
            A = np.stack(lst)                         # [N_BOOT, 16]
            w = nft_weight(A)
            adv.append(dict(reward=m, n_updates=N_BOOT, adv_std_mean=float(A.std(axis=1, ddof=0).mean()),
                            adv_abs_mean=float(np.abs(A).mean()), adv_p01=float(np.percentile(A, 1)),
                            adv_p99=float(np.percentile(A, 99)), adv_max_abs=float(np.abs(A).max()),
                            frac_clipped=float((np.abs(A) > ADV_CLIP).mean()),
                            weight_min=float(w.min()), weight_max=float(w.max()),
                            frac_weight_at_bound=float(((w <= 0) | (w >= 1)).mean()),
                            weight_std_mean=float(w.std(axis=1, ddof=0).mean()),
                            adv_corr_with_R0_mean=(float(np.mean([c for c, _ in agree[m]])) if m in agree else
                                                   (1.0 if m in ("z_m3", "m3") else float("nan"))),
                            adv_sign_agree_with_R0=(float(np.mean([g for _, g in agree[m]])) if m in agree else
                                                    (1.0 if m in ("z_m3", "m3") else float("nan")))))
        S.write_csv(out / "table_s0_bon_variance.csv", var, list(var[0].keys()))
        S.write_csv(out / "table_s0_advantage_sim.csv", adv, list(adv[0].keys()))
        write_md(out / "table_s0_advantage_sim.md", adv, list(adv[0].keys()),
                 "Stage 0: simulated Phase-3 advantages on the X06 Base BoN pool",
                 "4 prompts x 4 samples per simulated update (4000 updates, default_rng(42)); A = (R - prompt mean) / "
                 "max(population std of all 16 R, 1e-6); weight r = clip(0.5 + clip(A, -5, 5) / 10, 0, 1) "
                 "(configs/expr4.yaml:43, algorithms/diffusion_nft.py:26-29). M3 = GPU EVD values; AB on CPU.")
        write_md(out / "table_s0_bon_variance.md", var, list(var[0].keys()),
                 "Stage 0: within-prompt vs total spread on the X06 Base BoN pool (50 prompts x 32 samples)")
        # pairwise correlation of z_M3 and z_AB within prompt (relevant to R2 = min)
        within_r = [spearman(table["z_m3"][i], table["ab_z"][i]) for i in range(len(prompts))]
        bon_info = {"n_clips": len(have), "n_prompts": len(prompts), "m3_device": "gpu (X06 EVD)",
                    "audiobox_device": "cpu", "m3_calibration_bon": {"mean": st_bon["m3"][0], "std": st_bon["m3"][1]},
                    "r0_vs_raw_m3_advantage_max_abs_diff": {k: max(v) for k, v in r0_parity.items()},
                    "within_prompt_spearman_zm3_zab_median": float(np.median(within_r)),
                    "theoretical_max_abs_adv": math.sqrt(12.0),
                    "frac_r2_equals_zm3": float(np.mean(table["r2"] == table["z_m3"]))}
    if sep:
        write_md(out / "table_s0_source_separation.md", [r for r in sep if r["metric"] in TABLE_METRICS + ["clap_evd", "kl_passt_evd"]],
                 ["source", "comparator", "metric", "n_prompts", "delta", "ci_low", "ci_high", "device"],
                 "Stage 0: clean-audio source separation (source minus comparator, paired by D100 prompt)",
                 "Higher is better for m3/ce/pq/ab_z/r1/r2/clap_evd; lower is better for kl_passt_evd. "
                 "clap_evd / kl_passt_evd are the existing Phase-2 EVD values (GPU), shown as context.")
    summary = {"calibration": calmeta, "m3_parity": parity, "audiobox_parity": ab_par, "gate": gate, "bon": bon_info,
               "n_scored": len(rows), "n_expected": expected, "missing": missing}
    S.write_json(out / "stage0_summary.json", summary)
    S.log(f"gate {gate['verdict']}; parity {parity}; bon {bon_info}")


if __name__ == "__main__":
    main()
