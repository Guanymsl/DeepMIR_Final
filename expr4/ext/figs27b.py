"""Wave 27b `figs_report` items (FIGS_P3E, FIGS_V1C, FIGS_V1E): read-only figures of finished TEST statistics.

Reads the statistics JSON files listed in the YAML (`sources`: root-relative ext/<ID>/<name>.json written by
p3_test_stats / p3e_test_stats; their `comparisons` {"<record>__vs__<reference>": {metric: {mean, ci95, n}, fad_delta:
{diff, ci95}, gq: {gq}, layer}}) and writes into its own folder only:
  comparisons.csv           one row per (source, comparison, metric): delta, 95 % CI, n, GQ label, layer
  figures/<src>__<ref>__<metric>.png   forest plot per (source, reference, metric): records on the y axis, mean paired
                            delta with its 95 % CI, the zero line; the GQ label (and layer) written beside each row
  FIGURES.md                what was read, which sources are missing, the figure list and the GQ / layer table
Selects nothing and feeds no decision (V1E_PREREG §7). CPU only. A missing source is listed and ends the item FAIL
(counts sources < expected) after the figures of the present sources are written. Needs matplotlib (Agg backend).
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import common as C
from ext import result

FIG_KEYS = {"id", "type", "question", "sources", "metrics", "minutes_estimate", "controller", "expected", "notes"}
DEFAULT_METRICS = ("clap", "kl_passt", "fad_delta", "m3", "ce", "pq", "centroid_hz", "rolloff85_hz")
LABELS = {"clap": "CLAP (higher = better)", "kl_passt": "KL-PaSST (lower = better)",
          "fad_delta": "FAD difference, VGGish (lower = better)", "m3": "M3 (reward)", "ce": "Audiobox CE",
          "pq": "Audiobox PQ", "centroid_hz": "spectral centroid (Hz)", "rolloff85_hz": "roll-off 85 % (Hz)",
          "z_m3": "z M3", "z_ab": "z AB", "R0": "R0", "R1": "R1", "R2": "R2"}
FIELDS = ["source", "comparison", "record", "reference", "metric", "delta", "ci_lo", "ci_hi", "n", "gq", "layer"]
SRC_RE = re.compile(r"ext/[A-Za-z0-9_]+/[A-Za-z0-9_.]+\.json")
MARK, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#d9d9d9"


def _num(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) else None


def flatten(stats: dict, source: str, metrics) -> list[dict]:
    """Rows of one statistics file (pure)."""
    rows = []
    for name, d in sorted((stats.get("comparisons") or {}).items()):
        if "__vs__" not in name or not isinstance(d, dict):
            continue
        rec, ref = name.split("__vs__", 1)
        gq = (d.get("gq") or {}).get("gq") if isinstance(d.get("gq"), dict) else None
        for m in metrics:
            e = d.get(m)
            if not isinstance(e, dict):
                continue
            mean = _num(e.get("diff") if m == "fad_delta" else e.get("mean"))
            ci = e.get("ci95") if isinstance(e.get("ci95"), (list, tuple)) and len(e.get("ci95")) == 2 else [None, None]
            rows.append({"source": source, "comparison": name, "record": rec, "reference": ref, "metric": m,
                         "delta": mean, "ci_lo": _num(ci[0]), "ci_hi": _num(ci[1]), "n": e.get("n"), "gq": gq,
                         "layer": d.get("layer")})
    return rows


def forest(rows: list[dict], title: str, xlabel: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in rows if r["delta"] is not None]
    h = 0.9 + 0.38 * max(1, len(rows))
    fig, ax = plt.subplots(figsize=(7.2, h), dpi=130)
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows):
        lo, hi = r["ci_lo"], r["ci_hi"]
        if lo is not None and hi is not None:
            ax.plot([lo, hi], [y, y], color=MARK, linewidth=2, solid_capstyle="round")
        ax.plot([r["delta"]], [y], marker="o", markersize=8, color=MARK, markeredgecolor="white", markeredgewidth=2)
        tag = " / ".join(x for x in (r["gq"], r["layer"]) if x)
        if tag:
            ax.annotate(tag, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(6, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=8, color=INK2)
    ax.axvline(0.0, color=INK2, linewidth=1, zorder=0)
    ax.set_yticks(ys)
    ax.set_yticklabels([r["record"] for r in rows], fontsize=9, color=INK)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel(xlabel, fontsize=9, color=INK)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", colors=INK2, labelsize=8, length=0)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def run(cfg: dict, exp: dict, out, log=None) -> dict:
    bad = sorted(set(exp) - FIG_KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    srcs = exp.get("sources")
    if not isinstance(srcs, list) or not srcs or not all(isinstance(s, str) and SRC_RE.fullmatch(s) for s in srcs):
        raise ValueError(f"{exp.get('id')}: sources must be a non-empty list of ext/<ID>/<name>.json paths")
    metrics = list(exp.get("metrics") or DEFAULT_METRICS)
    out = Path(out)
    log = log or C.Log(out / "figs.log")
    root = Path(C.root(cfg))
    rows, missing, read, figs = [], [], [], []
    for s in srcs:
        p = root / s
        st = C.read_json(p, None) if p.is_file() else None
        if not isinstance(st, dict):
            missing.append(s)
            continue
        read.append({"source": s, "sha256": C.sha256_file(p), "records": st.get("records"), "gpu": st.get("gpu")})
        rows += flatten(st, s, metrics)
    fdir = out / "figures"
    for s in [x["source"] for x in read]:
        sid = s.split("/")[1]
        refs = sorted({r["reference"] for r in rows if r["source"] == s})
        for ref in refs:
            for m in metrics:
                sel = [r for r in rows if r["source"] == s and r["reference"] == ref and r["metric"] == m]
                if not any(r["delta"] is not None for r in sel):
                    continue
                f = fdir / f"{sid}__{ref}__{m}.png"
                forest(sel, f"{sid}: records vs {ref}", f"paired delta vs {ref}: {LABELS.get(m, m)} (95 % CI)", f)
                figs.append(f)
    C.write_csv(out / "comparisons.csv", rows, FIELDS)
    lines = [f"# {exp.get('id')}: figures of finished TEST statistics (analysis only, no decision)", "",
             "Sources read:", ""] + [f"- `{x['source']}` sha256 `{x['sha256'][:12]}` records {x['records']} gpu {x['gpu']}"
                                    for x in read]
    if missing:
        lines += ["", "Sources MISSING (not plotted): " + ", ".join(f"`{m}`" for m in missing)]
    lines += ["", "| source | comparison | GQ | layer |", "| --- | --- | --- | --- |"]
    seen = set()
    for r in rows:
        k = (r["source"], r["comparison"])
        if k not in seen:
            seen.add(k)
            lines.append(f"| {r['source'].split('/')[1]} | {r['comparison']} | {r['gq'] or ''} | {r['layer'] or ''} |")
    lines += ["", f"{len(figs)} figures in `figures/`; every number is in `comparisons.csv`. Optimised rewards (M3, CE, "
              "PQ, z / R columns) are not independent quality evidence."]
    (out / "FIGURES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"{exp.get('id')}: {len(read)} / {len(srcs)} sources, {len(rows)} rows, {len(figs)} figures; missing {missing}")
    counts = {"sources": len(read), "csv": 1, "summary": 1}
    expected = {"sources": len(srcs), "csv": 1, "summary": 1}
    notes = [f"missing sources: {missing}"] if missing else []
    return result(counts, expected, [], notes, [out / "comparisons.csv", out / "FIGURES.md"] + figs,
                  figures=len(figs), missing=missing)
