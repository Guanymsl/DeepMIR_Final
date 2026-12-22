"""Wave 28 `xgen_report` items (MATRIX_core, MATRIX_full; phase3/docs/SFT_PREREG.md section 7): the cross-generator
generator x algorithm x reward comparison of finished TEST records. CPU only; reads finished records, writes only into
its own folder, selects nothing and feeds no training decision.

Inputs (YAML):
  cells        one entry per record: {gen, card (own | ws3), arm, seed (null for the untrained base), item, record}; the
               record name may be a shell pattern that must match exactly one record of the item's test index
               (p3_test_index.json or p3e_test_index.json). `required: true` cells (the wave-28 items) count towards
               the expected counts; a missing optional cell (records of other waves) is listed, not invented. A
               required record that is absent BY RULE (the arm stopped; the item's index notes the pick as not
               evaluated, e.g. a validation-selected checkpoint NA) is listed as such and counts as accounted for;
               any other missing required record fails the item.
  calibrations {gen: ext/<CAL>/calibration.json}: each generator's FROZEN reward normalisation (published here).
  training_logs [{gen, arm, seed, run}]: root-relative run folders (training_log.csv) for the stability figure.
  listening    [{gen, label, manifest}]: root-relative manifest.csv files of listening / EVD clips (D100, k = 0) for the
               local blind packs of the `public_prompts`.
Computed:
  * Delta vs own base per (gen, card, arm, seed): prompt-paired bootstrap (4,000 draws, default_rng(42)) of every
    per-clip metric, FAD difference with 1,000 prompt resamples, GQ label vs the same generator's base on the SAME card
    (CLAP lower >= -0.01, FAD upper <= +0.50, KL upper <= +0.05) and the success layer (A / A(CLAP) / B / FAIL);
    records of one comparison must come from one card (else the comparison is refused and listed).
  * Replication per (gen, card, arm): three seeds of one strict sign and the s42 CI excluding 0 (p3_eval rule).
  * Card effect (descriptive): for cells present on both cards, absolute ws3 - own differences and the DiD of the
    Deltas; cross-generator differences of the Deltas, own card (i) and same card ws3 (ii). Descriptive only.
  * Normalisation: the mean / sd constants of every generator's calibration with its sha256, and per record the raw
    M3 / CE / PQ means and the normalised z_M3 / z_AB / R0 / R1 / R2 means under the generator's OWN calibration and
    under the 1.5 Base P3_CAL (common scale), so a different scale cannot drive the comparison.
  * Figures: generator comparison, algorithm comparison, reward comparison (v1: original-NFT recipe vs V1E, labelled),
    reward hacking (long-term average spectra of the seed-42 records, spectral centroid, Delta M3 vs Delta FAD),
    training stability (reward, gradient norm, reference drift vs updates; "not logged" where a log has no column),
    human preference (rendered only from a local ratings file; otherwise a placeholder that says so).
  * Local blind packs: per public prompt, the clips of every listening source with the same prompt and seed, renamed
    to random codes; the key file is written to blind_PRIVATE/ (kept on the lab host, never in git). No website.
"""
from __future__ import annotations

import csv
import os
import shutil
from pathlib import Path

import numpy as np

import common as C
from ext import result

KEYS = {"id", "type", "question", "cells", "calibrations", "training_logs", "listening", "public_prompts",
        "test_refs_dir", "comparisons", "minutes_estimate", "controller", "expected", "notes"}
CELL_KEYS = {"gen", "card", "arm", "seed", "item", "record", "required"}
CARDS = ("own", "ws3")
METRICS = ("m3", "ce", "pq", "clap", "kl_passt", "centroid_hz", "rolloff85_hz")
FIG_METRICS = ("m3", "clap", "fad_delta", "kl_passt")
GEN_LABEL = {"v15_base": "ACE-Step 1.5 Base", "v15_sft": "ACE-Step 1.5 SFT", "v1": "ACE-Step v1"}
ARM_LABEL = {"base": "untrained", "ddpo": "DDPO (M3)", "nft_orig": "Original NFT (M3)", "R0": "R0 z(M3)",
             "R1": "R1 mean(z_M3, z_AB)", "R2": "R2 min(z_M3, z_AB)",
             "meano": "Mean ensemble with the original-NFT recipe (LR 1e-4, c_ref 1e-4, no EMA; v1: V1E, 1.5: F1 / F2)"}
MATRIX_FIELDS = ["gen", "card", "arm", "seed", "item", "record", "gpu", "metric", "delta", "ci_lo", "ci_hi", "n", "gq",
                 "layer"]
NORM_FIELDS = ["gen", "card", "arm", "seed", "record", "scale", "m3_raw", "ce_raw", "pq_raw", "z_m3", "z_ab", "R0", "R1",
               "R2"]
LOG_COLS = {"reward": ("p3_R_mean", "reward_mean"), "grad_norm": ("p3_grad_norm_preclip", "grad_norm"),
            "drift": ("p3_drift_raw",)}
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
PALETTE = ["#257de0", "#e0662c", "#2ca05a", "#9b59b6", "#c0392b", "#7f8c8d", "#d4a017"]


# ---------------------------------------------------------------------------------------------------- loading
def _floats(per: list[dict]) -> list[dict]:
    for x in per:
        for k in list(x):
            if k not in ("prompt_id", "path", "sha256"):
                x[k] = float(x[k]) if x[k] not in ("", None) else None
    return per


def load_record(root: Path, item: str, pattern: str):
    """(record dict with per_clip / dir / gpu / name, None) or (None, reason)."""
    from ext import sft as SFT
    for fname in ("p3_test_index.json", "p3e_test_index.json"):
        idx = C.read_json(Path(root) / "ext" / item / fname)
        if idx:
            break
    if not idx:
        return None, f"{item}: no test index"
    if idx.get("stopped"):
        return None, f"BY_RULE {item}: arm stopped"
    name = SFT.match_one(list(idx.get("records") or {}), pattern)
    if name is None:
        why = [n for n in (idx.get("notes") or []) if str(n).startswith(f"{pattern}: ") and "not evaluated" in str(n)]
        if why:                                          # p3_test: a sftp3 pick skipped by rule (stopped / NA)
            return None, f"BY_RULE {item}: {why[0]}"
        return None, f"{item}: no single record matches {pattern!r} (has {sorted(idx.get('records') or {})})"
    rel = idx["records"][name]
    d = (Path(root) / rel).parent
    rec = C.read_json(Path(root) / rel) or {}
    per = _floats(C.read_csv(d / "per_clip_p3.csv")) if (d / "per_clip_p3.csv").is_file() else []
    if not per:
        return None, f"{item}/{name}: per_clip_p3.csv missing"
    return {**rec, "per_clip": per, "dir": d, "gpu": idx.get("gpu"), "name": name, "item": item,
            "seed_rule": idx.get("seed_rule"), "rel": rel}, None


def check_cells(cells) -> list[dict]:
    if not isinstance(cells, list) or not cells:
        raise ValueError("cells must be a non-empty list")
    seen = set()
    out = []
    for c in cells:
        if not isinstance(c, dict) or set(c) - CELL_KEYS or not {"gen", "card", "arm", "item", "record"} <= set(c):
            raise ValueError(f"malformed cell {c!r}")
        if c["card"] not in CARDS:
            raise ValueError(f"cell card must be one of {CARDS}: {c!r}")
        key = (c["gen"], c["card"], c["arm"], c.get("seed"))
        if key in seen:
            raise ValueError(f"duplicate cell {key}")
        if (c["arm"] == "base") != (c.get("seed") is None):
            raise ValueError(f"the base cell has seed null, every trained cell a seed: {c!r}")
        seen.add(key)
        out.append(dict(c, required=bool(c.get("required", False))))
    return out


# ---------------------------------------------------------------------------------------------------- statistics
def compare(base: dict, rec: dict, refs) -> dict:
    """Delta rec - base (same generator, same card): p3_test_stats arithmetic."""
    from ext import p3_eval as PE
    from ext import p3_math as M
    from ext import p3_metrics as PM
    from ext import score as S
    d = PM.paired_vs(base, rec, n_boot=4000, seed=42)
    fa, fb = PE._vggish(rec["dir"]), PE._vggish(base["dir"])
    if refs is not None and fa is not None and fb is not None:
        d["fad_delta"] = S.fad_paired(fa, [x["prompt_id"] for x in rec["per_clip"]], fb,
                                      [x["prompt_id"] for x in base["per_clip"]], refs, {"seed": 42, "fad_n": 1000})
    d["gq"] = M.gq_gate((d.get("clap") or {}).get("ci95"), (d.get("fad_delta") or {}).get("ci95"),
                        (d.get("kl_passt") or {}).get("ci95"))
    d["layer"] = PE.success_layer(d["gq"], (d.get("fad_delta") or {}).get("ci95"), (d.get("kl_passt") or {}).get("ci95"))
    return d


def delta_of(d: dict, m: str):
    e = (d or {}).get(m) or {}
    v = e.get("diff") if m == "fad_delta" else e.get("mean")
    ci = e.get("ci95") if isinstance(e.get("ci95"), (list, tuple)) and len(e["ci95"]) == 2 else (None, None)
    return v, ci


def replication(deltas: dict, metrics=METRICS + ("fad_delta",)) -> dict:
    """{(gen, card, arm): {metric: {means, same_sign, s42_ci_excludes_0, replicated}}} over seeds 42 / 43 / 44."""
    out = {}
    groups = sorted({(g, c, a) for (g, c, a, s) in deltas if s is not None})
    for g, c, a in groups:
        rows = [deltas.get((g, c, a, s)) for s in (42, 43, 44)]
        ent = {"seeds_present": [s for s, r in zip((42, 43, 44), rows) if r is not None], "metrics": {}}
        for m in metrics:
            vals = [delta_of(r, m)[0] if r else None for r in rows]
            ci = delta_of(rows[0], m)[1] if rows[0] else (None, None)
            signs = [None if v is None else (1 if v > 0 else -1 if v < 0 else 0) for v in vals]
            same = None not in signs and 0 not in signs and len(set(signs)) == 1
            excl = ci[0] is not None and ci[1] is not None and (ci[0] > 0 or ci[1] < 0)
            ent["metrics"][m] = {"means": vals, "same_sign": bool(same), "s42_ci95": list(ci),
                                 "s42_ci_excludes_0": bool(excl), "replicated": bool(same and excl)}
        out[f"{g}|{c}|{a}"] = ent
    return out


def normalised_means(rec: dict, stats: dict) -> dict:
    from ext import p3_math as M
    per = [x for x in rec["per_clip"] if all(x.get(k) is not None for k in ("m3", "ce", "pq"))]
    if not per:
        return {}
    c = M.components([x["m3"] for x in per], [x["ce"] for x in per], [x["pq"] for x in per], stats)
    return {"m3_raw": float(np.mean(c["m3"])), "ce_raw": float(np.mean(c["ce"])), "pq_raw": float(np.mean(c["pq"])),
            **{k: float(np.mean(c[k])) for k in ("z_m3", "z_ab", "R0", "R1", "R2")}}


def mean_of(rec: dict, m: str):
    if m == "fad":
        f = rec.get("fad")
        return float(f["fad"]) if isinstance(f, dict) and f.get("fad") is not None else (
            float(f) if isinstance(f, (int, float)) else None)
    vals = [x.get(m) for x in rec["per_clip"] if x.get(m) is not None]
    return float(np.mean(vals)) if vals else None


# ---------------------------------------------------------------------------------------------------- figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _style(ax, title=None, xlabel=None, ylabel=None):
    if title:
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="both", colors=INK2, labelsize=7)


def fig_generators(recs: dict, path: Path) -> None:
    plt = _plt()
    gens = sorted({g for (g, c, a, s) in recs if a == "base"})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), dpi=130)
    for ax, m in zip(axes, ("m3", "clap", "fad")):
        for j, card in enumerate(CARDS):
            xs = [i + (j - 0.5) * 0.38 for i in range(len(gens))]
            ys = [mean_of(recs[(g, card, "base", None)], m) if (g, card, "base", None) in recs else None for g in gens]
            ax.bar([x for x, y in zip(xs, ys) if y is not None], [y for y in ys if y is not None], width=0.36,
                   color=PALETTE[j], label=f"{card} card")
        ax.set_xticks(range(len(gens)))
        ax.set_xticklabels([GEN_LABEL.get(g, g) for g in gens], fontsize=7, rotation=12)
        _style(ax, f"untrained: {m.upper() if m != 'clap' else 'CLAP'}" + (" (lower = better)" if m == "fad" else ""))
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def fig_deltas(deltas: dict, arms: list[str], gens: list[str], title: str, path: Path, card: str = "own") -> bool:
    plt = _plt()
    have = [(g, a) for g in gens for a in arms if any((g, card, a, s) in deltas for s in (42, 43, 44))]
    if not have:
        return False
    fig, axes = plt.subplots(1, len(FIG_METRICS), figsize=(3.1 * len(FIG_METRICS), 3.4), dpi=130)
    for ax, m in zip(axes, FIG_METRICS):
        for i, (g, a) in enumerate(have):
            vals = [delta_of(deltas.get((g, card, a, s)), m)[0] for s in (42, 43, 44)]
            pts = [v for v in vals if v is not None]
            col = PALETTE[arms.index(a) % len(PALETTE)]
            if pts:
                ax.bar([i], [float(np.mean(pts))], width=0.6, color=col, alpha=0.35)
                ax.scatter([i] * len(pts), pts, s=14, color=col, zorder=3)
            ci = delta_of(deltas.get((g, card, a, 42)), m)[1]
            if ci[0] is not None:
                ax.plot([i, i], ci, color=col, linewidth=1.6)
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_xticks(range(len(have)))
        ax.set_xticklabels([f"{GEN_LABEL.get(g, g)}\n{ARM_LABEL.get(a, a)}" for g, a in have], fontsize=5.5,
                           rotation=60, ha="right")
        _style(ax, f"Delta {m} vs own base ({card} card)")
    fig.suptitle(title + "  (bar = mean of seeds, dots = seeds, line = s42 95 % CI)", fontsize=8, color=INK, x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return True


def ltas(paths: list[Path], n_fft: int = 4096) -> tuple[np.ndarray, np.ndarray] | None:
    """Long-term average power spectrum (dB) of mono downmixes, Hann frames, hop n_fft / 2."""
    import soundfile as sf
    acc, cnt, sr0 = None, 0, None
    win = np.hanning(n_fft)
    for p in paths:
        try:
            x, sr = sf.read(str(p), dtype="float32", always_2d=True)
        except Exception:  # noqa: BLE001 - an unreadable clip is skipped and counted out
            continue
        x = x.mean(axis=1)
        if len(x) < n_fft:
            continue
        sr0 = sr0 or sr
        if sr != sr0:
            continue
        frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[:: n_fft // 2] * win
        pw = (np.abs(np.fft.rfft(frames, axis=1)) ** 2).mean(axis=0)
        acc = pw if acc is None else acc + pw
        cnt += 1
    if not cnt:
        return None
    f = np.fft.rfftfreq(n_fft, 1.0 / sr0)
    return f, 10 * np.log10(acc / cnt + 1e-20)


def clip_paths(root: Path, rec: dict) -> list[Path]:
    out = []
    for x in rec["per_clip"]:
        p = x.get("path")
        if p:
            q = Path(p) if Path(p).is_absolute() else Path(root) / p
            out.append(q)
    return out


def fig_hacking(root: Path, recs: dict, deltas: dict, path_spec: Path, path_cent: Path, path_sc: Path) -> list[Path]:
    plt = _plt()
    made = []
    gens = sorted({g for (g, c, a, s) in recs})
    fig, axes = plt.subplots(1, max(1, len(gens)), figsize=(4.2 * max(1, len(gens)), 3.3), dpi=130, squeeze=False)
    for ax, g in zip(axes[0], gens):
        keys = sorted([k for k in recs if k[0] == g and k[1] == "own" and k[3] in (None, 42)], key=lambda k: str(k[2]))
        for j, k in enumerate(keys):
            r = ltas(clip_paths(root, recs[k]))
            if r is not None:
                ax.semilogx(r[0][1:], r[1][1:], linewidth=1, color=PALETTE[j % len(PALETTE)], label=ARM_LABEL.get(k[2], k[2]))
        _style(ax, f"{GEN_LABEL.get(g, g)}: long-term average spectrum (s42, own card)", "Hz", "dB")
        ax.legend(fontsize=5.5, frameon=False)
    fig.tight_layout()
    fig.savefig(path_spec, facecolor="white")
    plt.close(fig)
    made.append(path_spec)
    fig, ax = plt.subplots(figsize=(10, 3.4), dpi=130)
    keys = sorted([k for k in recs if k[1] == "own" and k[3] in (None, 42)], key=lambda k: (k[0], str(k[2])))
    data = [[x["centroid_hz"] for x in recs[k]["per_clip"] if x.get("centroid_hz") is not None] for k in keys]
    if keys:
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(keys) + 1))
        ax.set_xticklabels([f"{GEN_LABEL.get(k[0], k[0])}\n{ARM_LABEL.get(k[2], k[2])}" for k in keys], fontsize=5.5,
                           rotation=60, ha="right")
    _style(ax, "spectral centroid per clip (s42 records + base, own card)", None, "Hz")
    fig.tight_layout()
    fig.savefig(path_cent, facecolor="white")
    plt.close(fig)
    made.append(path_cent)
    fig, ax = plt.subplots(figsize=(5.4, 4.2), dpi=130)
    for j, g in enumerate(sorted({k[0] for k in deltas})):
        pts = [(delta_of(d, "m3")[0], delta_of(d, "fad_delta")[0], k[2]) for k, d in deltas.items()
               if k[0] == g and k[1] == "own"]
        pts = [p for p in pts if p[0] is not None and p[1] is not None]
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=18, color=PALETTE[j], label=GEN_LABEL.get(g, g))
            for p in pts:
                ax.annotate(p[2], (p[0], p[1]), fontsize=5, color=INK2, xytext=(2, 2), textcoords="offset points")
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.axvline(0, color=INK2, linewidth=0.8)
    _style(ax, "Delta M3 (reward) vs Delta FAD (lower = better), every arm / seed, own card", "Delta M3", "Delta FAD")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(path_sc, facecolor="white")
    plt.close(fig)
    made.append(path_sc)
    return made


def fig_training(root: Path, logs: list[dict], path: Path) -> tuple[bool, list[str]]:
    plt = _plt()
    gens = sorted({x["gen"] for x in logs})
    notes = []
    if not gens:
        return False, ["no training logs listed"]
    fig, axes = plt.subplots(3, len(gens), figsize=(4.3 * len(gens), 7.5), dpi=130, squeeze=False)
    arms = sorted({x["arm"] for x in logs})
    for j, g in enumerate(gens):
        for i, (q, cols) in enumerate(LOG_COLS.items()):
            ax = axes[i][j]
            missing = []
            for x in [x for x in logs if x["gen"] == g]:
                f = Path(root) / x["run"] / "training_log.csv"
                rows = C.read_csv(f) if f.is_file() else []
                col = next((c for c in cols if rows and c in rows[0]), None)
                if not rows or col is None:
                    missing.append(f"{x['arm']} s{x['seed']}")
                    continue
                ys = [float(r[col]) if r.get(col) not in (None, "") else np.nan for r in rows]
                xs = [int(r["round"]) for r in rows]
                ax.plot(xs, ys, linewidth=0.8, alpha=0.8, color=PALETTE[arms.index(x["arm"]) % len(PALETTE)],
                        label=f"{x['arm']} s{x['seed']}" if i == 0 else None)
            if missing:
                ax.annotate("not logged: " + ", ".join(sorted(set(missing))), xy=(0.01, 0.98), xycoords="axes fraction",
                            va="top", fontsize=5, color=INK2)
                notes.append(f"{g} {q}: not logged for {sorted(set(missing))}")
            _style(ax, f"{GEN_LABEL.get(g, g)}: {q}", "update" if i == 2 else None)
        axes[0][j].legend(fontsize=5, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return True, notes


def fig_human(out: Path, path: Path) -> str:
    """Preference shares from a local ratings file (ratings/ratings.csv: prompt_id, code, score) joined with the
    private key; without ratings a placeholder figure that says so."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 3), dpi=130)
    rf, kf = out / "ratings" / "ratings.csv", out / "blind_PRIVATE" / "key.json"
    status = "placeholder"
    if rf.is_file() and kf.is_file():
        key = C.read_json(kf) or {}
        by = {}
        for r in C.read_csv(rf):
            k = (key.get("codes") or {}).get(r.get("code"))
            try:
                s = float(r.get("score"))
            except (TypeError, ValueError):
                continue
            if k:
                by.setdefault(f"{k['gen']} {k['label']}", []).append(s)
        if by:
            names = sorted(by)
            ax.barh(range(len(names)), [float(np.mean(by[n])) for n in names], color=PALETTE[0])
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(names, fontsize=6)
            _style(ax, "local blind ratings: mean score per model (same prompt, same seed)")
            status = f"rendered from {sum(len(v) for v in by.values())} ratings"
    if status == "placeholder":
        ax.axis("off")
        ax.text(0.02, 0.6, "Human preference: no local ratings yet.\nThe blind packs are in blind_pack/ (the key stays "
                "in blind_PRIVATE/);\nput ratings/ratings.csv (prompt_id, code, score) here and rerun.", fontsize=8,
                color=INK, va="center")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return status


# ---------------------------------------------------------------------------------------------------- blind packs
def blind_packs(root: Path, out: Path, sources: list[dict], prompts: list[str]) -> dict:
    """Copies, per public prompt, the k = 0 clip of every listening source to blind_pack/<prompt>/<code>.wav. The code
    is random (os.urandom); the mapping is written to blind_PRIVATE/key.json only. Same prompt and same seed are
    checked across sources (a mismatch is listed and that clip left out)."""
    pack, priv = out / "blind_pack", out / "blind_PRIVATE"
    if pack.exists():
        shutil.rmtree(pack)
    pack.mkdir(parents=True)
    priv.mkdir(parents=True, exist_ok=True)
    codes, missing, seed_mismatch, manifest = {}, [], [], []
    for pid in prompts:
        seeds = {}
        for s in sources:
            man = Path(root) / s["manifest"]
            rows = [r for r in (C.read_csv(man) if man.is_file() else []) if r.get("prompt_id") == pid and
                    str(r.get("k")) == "0" and (not s.get("model") or r.get("model") == s["model"])]
            if len(rows) != 1:
                missing.append(f"{s['gen']}:{s['label']}:{pid}")
                continue
            r = rows[0]
            src = Path(r["path"]) if Path(r["path"]).is_absolute() else man.parent / r["path"]
            if not src.is_file():
                src = Path(root) / r["path"]
            if not src.is_file() or C.sha256_file(src) != r.get("sha256"):
                missing.append(f"{s['gen']}:{s['label']}:{pid} (file / sha256)")
                continue
            seeds.setdefault(int(r["seed"]), []).append((s, src, r))
        if len(seeds) > 1:
            seed_mismatch.append({"prompt": pid, "seeds": sorted(seeds)})
        keep = max(seeds.values(), key=len) if seeds else []
        for s, src, r in keep:
            code = os.urandom(5).hex()
            dst = pack / pid / f"{code}.wav"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            codes[code] = {"gen": s["gen"], "label": s["label"], "prompt_id": pid, "seed": int(r["seed"]),
                           "source": str(r["path"]), "sha256": r["sha256"]}
            manifest.append({"prompt_id": pid, "file": f"{pid}/{code}.wav", "sha256": r["sha256"]})
    C.write_json(priv / "key.json", {"codes": codes, "note": "PRIVATE: never commit; open only after rating"})
    with open(pack / "PACK.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["prompt_id", "file", "sha256"])
        w.writeheader()
        w.writerows(sorted(manifest, key=lambda x: (x["prompt_id"], x["file"])))
    (pack / "README.txt").write_text("Local blind listening pack (wave 28). Each folder = one prompt; every file = one "
                                     "model, same prompt and seed, random names. Rate each file 1-5 into "
                                     "ratings/ratings.csv (prompt_id, code, score). No website.\n", encoding="utf-8")
    return {"clips": len(codes), "missing": missing, "seed_mismatch": seed_mismatch, "pack_csv": pack / "PACK.csv"}


# ---------------------------------------------------------------------------------------------------- handler
def run(cfg: dict, exp: dict, out, log=None) -> dict:
    from ext import p3_metrics as PM
    from ext import p3_reward as PR
    bad = sorted(set(exp) - KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    cells = check_cells(exp.get("cells"))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = log or C.Log(out / "xgen.log")
    root = Path(C.root(cfg))
    notes, missing_req, missing_opt, by_rule = [], [], [], []
    recs, meta = {}, {}
    for c in cells:
        key = (c["gen"], c["card"], c["arm"], c.get("seed"))
        rec, why = load_record(root, c["item"], c["record"])
        if rec is None:
            if str(why).startswith("BY_RULE "):
                by_rule.append(f"{key}: {why[8:]}")
            else:
                (missing_req if c["required"] else missing_opt).append(f"{key}: {why}")
            continue
        recs[key] = rec
        meta[key] = {"item": c["item"], "record": rec["name"], "gpu": rec["gpu"], "required": c["required"]}
    rules = {r["seed_rule"] for r in recs.values()}
    if len(rules) > 1:
        raise RuntimeError(f"records use several seed rules {sorted(map(str, rules))}")
    rdir = root / (exp.get("test_refs_dir") or "ext/P3_TEST_shared")
    refs = PM.load_refs(rdir / "test_refs") if (rdir / "test_refs.json").is_file() else None
    if refs is None:
        notes.append("test reference features not found: FAD differences not computed")
    # ---- Delta vs own base, same generator and card
    deltas, refused = {}, []
    for key, rec in sorted(recs.items(), key=lambda kv: str(kv[0])):
        g, card, arm, seed = key
        if arm == "base":
            continue
        b = recs.get((g, card, "base", None))
        if b is None:
            refused.append(f"{key}: no base record of {g} on the {card} card")
            continue
        if b["gpu"] != rec["gpu"]:
            refused.append(f"{key}: base on {b['gpu']}, record on {rec['gpu']} (one-card rule)")
            continue
        deltas[key] = compare(b, rec, refs)
    rep = replication(deltas)
    # ---- card effect and cross-generator differences (descriptive)
    card_eff = {}
    for (g, card, arm, seed), rec in recs.items():
        if card != "ws3" or (g, "own", arm, seed) not in recs or \
                (meta[(g, "own", arm, seed)]["item"], meta[(g, "own", arm, seed)]["record"]) == \
                (meta[(g, card, arm, seed)]["item"], meta[(g, card, arm, seed)]["record"]):
            continue                                       # (v1 / SFT: own card = ws3, the same record twice)
        own = recs[(g, "own", arm, seed)]
        ent = {"gpu_own": own["gpu"], "gpu_ws3": rec["gpu"],
               "abs_ws3_minus_own": {m: (None if mean_of(rec, m) is None or mean_of(own, m) is None else
                                         mean_of(rec, m) - mean_of(own, m)) for m in METRICS + ("fad",)}}
        if arm != "base" and (g, "ws3", arm, seed) in deltas and (g, "own", arm, seed) in deltas:
            ent["did_delta_ws3_minus_own"] = {m: (None if delta_of(deltas[(g, "ws3", arm, seed)], m)[0] is None or
                                                  delta_of(deltas[(g, "own", arm, seed)], m)[0] is None else
                                                  delta_of(deltas[(g, "ws3", arm, seed)], m)[0] -
                                                  delta_of(deltas[(g, "own", arm, seed)], m)[0])
                                              for m in METRICS + ("fad_delta",)}
        card_eff[f"{g}|{arm}|{seed}"] = ent
    cross = {}
    gens = sorted({k[0] for k in recs})
    for card in CARDS:
        for arm in sorted({k[2] for k in deltas}, key=str):
            for seed in (42, 43, 44):
                have = {g: deltas[(g, card, arm, seed)] for g in gens if (g, card, arm, seed) in deltas}
                if len(have) < 2:
                    continue
                cross[f"{card}|{arm}|{seed}"] = {
                    "delta": {g: {m: delta_of(d, m)[0] for m in METRICS + ("fad_delta",)} for g, d in have.items()},
                    "note": ("own card: each generator on its own training / test card (1.5 Base 5090, v1 / SFT ws3)"
                             if card == "own" else "same card (ws3) for every generator")}
    # ---- normalisation
    cals, norm_rows = {}, []
    for g, rel in sorted((exp.get("calibrations") or {}).items()):
        p = root / rel
        if not p.is_file():
            notes.append(f"calibration of {g} missing: {rel}")
            continue
        cal = PR.load_calibration(p)
        cals[g] = {"path": rel, "sha256": cal["_sha256"], "n": cal.get("n"), "gpu": cal.get("gpu"),
                   "item": cal.get("item"), "stats": {k: dict(cal["stats"][k]) for k in ("m3", "ce", "pq", "ab_raw")}}
    common = cals.get("v15_base")
    for key, rec in sorted(recs.items(), key=lambda kv: str(kv[0])):
        g = key[0]
        for scale, cal in (("own", cals.get(g)), ("p3_cal_common", common)):
            if cal is None:
                continue
            nm = normalised_means(rec, cal["stats"])
            if nm:
                norm_rows.append({"gen": g, "card": key[1], "arm": key[2], "seed": key[3], "record": rec["name"],
                                  "scale": scale, **nm})
    # ---- matrix csv
    mrows = []
    for key, d in sorted(deltas.items(), key=lambda kv: str(kv[0])):
        for m in METRICS + ("fad_delta",):
            v, ci = delta_of(d, m)
            mrows.append({"gen": key[0], "card": key[1], "arm": key[2], "seed": key[3], "item": meta[key]["item"],
                          "record": meta[key]["record"], "gpu": meta[key]["gpu"], "metric": m, "delta": v,
                          "ci_lo": ci[0], "ci_hi": ci[1], "n": ((d.get(m) or {}).get("n")), "gq": d["gq"].get("gq"),
                          "layer": d.get("layer")})
    C.write_csv(out / "MATRIX.csv", mrows, MATRIX_FIELDS)
    C.write_csv(out / "NORMALIZATION.csv", norm_rows, NORM_FIELDS)
    # ---- figures
    fdir = out / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    figs = []
    fig_generators(recs, fdir / "F1_generators_untrained.png")
    figs.append(fdir / "F1_generators_untrained.png")
    if fig_deltas(deltas, ["ddpo", "nft_orig"], gens, "Algorithm comparison", fdir / "F2_algorithms_own_card.png"):
        figs.append(fdir / "F2_algorithms_own_card.png")
    if fig_deltas(deltas, ["ddpo", "nft_orig", "R0", "R1"], gens, "Same card (ws3)", fdir / "F2b_same_card_ws3.png",
                  card="ws3"):
        figs.append(fdir / "F2b_same_card_ws3.png")
    if fig_deltas(deltas, ["nft_orig", "meano", "R0", "R1", "R2"], gens,
                  "Reward comparison (original-NFT recipe: M3 vs mean ensemble; P3E recipe: R0 / R1 / R2)",
                  fdir / "F3_rewards.png"):
        figs.append(fdir / "F3_rewards.png")
    figs += fig_hacking(root, recs, deltas, fdir / "F4a_spectra_s42.png", fdir / "F4b_centroid.png",
                        fdir / "F4c_m3_vs_fad.png")
    ok, tnotes = fig_training(root, list(exp.get("training_logs") or []), fdir / "F5_training_stability.png")
    notes += tnotes
    if ok:
        figs.append(fdir / "F5_training_stability.png")
    # ---- blind packs + human figure
    pk = blind_packs(root, out, list(exp.get("listening") or []), list(exp.get("public_prompts") or []))
    human = fig_human(out, fdir / "F6_human_preference.png")
    figs.append(fdir / "F6_human_preference.png")
    # ---- report
    stats = {"cells": {f"{k[0]}|{k[1]}|{k[2]}|{k[3]}": v for k, v in meta.items()},
             "deltas_vs_own_base": {f"{k[0]}|{k[1]}|{k[2]}|{k[3]}": d for k, d in deltas.items()},
             "replication": rep, "card_effect": card_eff, "cross_generator": cross, "calibrations": cals,
             "refused": refused, "missing_required": missing_req, "missing_optional": missing_opt,
             "absent_by_rule": by_rule,
             "blind_pack": {k: v for k, v in pk.items() if k != "pack_csv"}, "human_figure": human,
             "labels": ["Delta vs own base on the same card is the primary cross-generator quantity; DiD and absolute "
                        "values are descriptive (the card differs between generators on the own-card view)",
                        "single training seed per record: CIs are prompt uncertainty; replication = 3 seeds one sign and "
                        "the s42 CI excluding 0", "optimised rewards (M3, CE, PQ, z / R) are not independent quality "
                        "evidence; reward up is not success (layers A / B / C)",
                        "'meano' = mean ensemble under the ORIGINAL-NFT recipe (LR 1e-4, c_ref 1e-4, no EMA; v1: V1E); "
                        "'R0' / 'R1' / 'R2' = the P3E recipe (LR 4e-5, c_ref 1, EMA .99, 4 x 4)",
                        "no multiplicity correction: the P3E / V1C / V1E statistics this mirrors use none"]}
    C.write_json(out / "xgen_stats.json", stats)
    lines = [f"# {exp.get('id')}: cross-generator generator x algorithm x reward comparison (analysis only)", "",
             f"Records: {len(recs)}; comparisons vs own base: {len(deltas)}; refused: {len(refused)}.", "",
             "## Normalisation constants (frozen calibrations)", "", "| generator | file | sha256 | n | M3 mean / sd | "
             "CE mean / sd | PQ mean / sd | AB_raw mean / sd |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for g, c in cals.items():
        s = c["stats"]
        lines.append(f"| {g} | `{c['path']}` | `{c['sha256'][:12]}` | {c['n']} | " + " | ".join(
            f"{s[k]['mean']:.4f} / {s[k]['std']:.4f}" for k in ("m3", "ce", "pq", "ab_raw")) + " |")
    lines += ["", "## Delta vs own base (mean, s42 CI in MATRIX.csv)", "", "| gen | card | arm | seed | dM3 | dCLAP | "
              "dFAD | dKL | GQ | layer |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    fmt = lambda v: "" if v is None else f"{v:+.4f}"                                                  # noqa: E731
    for k, d in sorted(deltas.items(), key=lambda kv: str(kv[0])):
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | " + " | ".join(fmt(delta_of(d, m)[0]) for m in
                     ("m3", "clap", "fad_delta", "kl_passt")) + f" | {d['gq'].get('gq')} | {d.get('layer')} |")
    lines += ["", "## Missing / refused", ""] + [f"- REQUIRED missing: {x}" for x in missing_req] + \
        [f"- absent by rule (stopped arm / pick NA): {x}" for x in by_rule] + \
        [f"- optional missing: {x}" for x in missing_opt] + [f"- refused: {x}" for x in refused] + \
        ["", f"Blind pack: {pk['clips']} clips, missing {len(pk['missing'])}, seed mismatches {pk['seed_mismatch']}; "
         f"human figure: {human}.", "", f"{len(figs)} figures in `figures/`."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_req = sum(1 for c in cells if c["required"])
    counts = {"required_records": n_req - len(missing_req), "matrix_csv": 1, "report": 1}   # by-rule absences count
    expected = {"required_records": n_req, "matrix_csv": 1, "report": 1}
    if missing_opt:
        notes.append(f"{len(missing_opt)} optional records of other waves missing (listed in REPORT.md)")
    log(f"{exp.get('id')}: {len(recs)} records, {len(deltas)} deltas, missing required {len(missing_req)}, optional "
        f"{len(missing_opt)}, refused {len(refused)}, figures {len(figs)}")
    outputs = [out / "xgen_stats.json", out / "MATRIX.csv", out / "NORMALIZATION.csv", out / "REPORT.md",
               pk["pack_csv"]] + figs
    return result(counts, expected, [], notes, outputs, figures=len(figs), missing_required=missing_req,
                  missing_optional=missing_opt, refused=refused, absent_by_rule=by_rule)
