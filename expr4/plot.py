"""Expr4 tables and figures (owner: eval).  make_all(cfg) writes <root>/results/:

    table1_objective.{csv,md}   CLAP up / FAD down / KL-PaSST down (best value per column in bold, by the unrounded number)
    table2_human.{csv,md}       overall / quality / alignment vote shares; "Pending" until real responses exist
    figure1_training_reward.{png,pdf}   mean raw M3 reward per rollout round, A1 and A3 on a shared y scale (completed range only)
    figure2_objective.{png,pdf}         1 x 3 bar chart of the measured values (bars: bootstrap 95 % CI over prompts)
    figure3_human.{png,pdf}             only when valid responses exist; 33.33 % chance line
    per_sample_metrics.csv, spectral_diagnostics.csv, training_logs.csv   copies / merges of the inputs

Missing numbers are never drawn or written as 0 (empty CSV cell, "-" in Markdown, "n/a" in a figure).
PNG at 300 dpi + PDF (embedded TrueType fonts).  Every figure is checked for clipped or overlapping text.
"""
from __future__ import annotations

import json
import logging
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C  # noqa: E402

log = logging.getLogger("expr4.plot")

COLORS = {"baseline": "#6b7280", "ddpo": "#0072B2", "diffusion_nft": "#D55E00"}   # grey / blue / vermillion (colour-blind safe)
SHORT = {"baseline": "A0 Base", "ddpo": "A1 DDPO", "diffusion_nft": "A3 DiffusionNFT"}
DASH = "-"


def _style():
    import matplotlib as mpl
    mpl.use("Agg")
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e5e7eb", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True, "figure.dpi": 100,
    })


def _paths(cfg: dict) -> dict[str, Path]:
    root = C.root_of(cfg)
    return {"root": root, "eval": root / "eval", "results": root / "results", "runs": root / "runs", "bt": root / "blind_test"}


def _models(cfg: dict) -> list[str]:
    return C.model_keys(C.eval_cfg(cfg))


def _f(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else float(x)


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


# ----------------------------------------------------------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------------------------------------------------------
def _fmt(v, nd):
    return DASH if v is None else f"{v:.{nd}f}"


def _bold_flags(vals: list, higher_better: bool) -> list[bool]:
    ok = [v for v in vals if v is not None]
    if not ok:
        return [False] * len(vals)
    best = max(ok) if higher_better else min(ok)
    return [v is not None and v == best for v in vals]


def table1_data(cfg: dict) -> dict:
    ec, p = C.eval_cfg(cfg), _paths(cfg)
    sm = _load_json(p["eval"] / "set_metrics.json") or {}
    rows = []
    for k in _models(cfg):
        m = (sm.get("models") or {}).get(k) or {}
        rows.append({"key": k, "label": ec["models"][k]["label"], "clap": _f((m.get("clap") or {}).get("mean")),
                     "fad": _f((m.get("fad") or {}).get("value")), "kl": _f((m.get("kl_passt") or {}).get("mean")),
                     "clap_ci": (m.get("clap") or {}).get("ci95"), "fad_ci": (m.get("fad") or {}).get("bootstrap_ci95"),
                     "kl_ci": (m.get("kl_passt") or {}).get("ci95")})
    return {"rows": rows, "available": bool(sm)}


def make_table1(cfg: dict, decimals=(4, 3, 3)) -> dict:
    p = _paths(cfg)
    d = table1_data(cfg)
    rows = d["rows"]
    cols = [("clap", "CLAP ↑", True), ("fad", "FAD ↓", False), ("kl", "KL-PaSST ↓", False)]
    flags = {c: _bold_flags([r[c] for r in rows], hb) for c, _, hb in cols}
    md = ["| Model | " + " | ".join(h for _, h, _ in cols) + " |", "|---|" + "---:|" * len(cols)]
    for i, r in enumerate(rows):
        cells = []
        for j, (c, _, _) in enumerate(cols):
            s = _fmt(r[c], decimals[j])
            cells.append(f"**{s}**" if flags[c][i] else s)
        md.append(f"| {r['label']} | " + " | ".join(cells) + " |")
    md.append("")
    md.append("CLAP: cosine similarity between audio and original caption (music-audioset CLAP), mean of 100 prompts. FAD: VGGish Frechet "
              "distance of each model's 100 clips to the same 100 MusicCaps references (one set-level value; 100-sample estimate). "
              "KL-PaSST: mean over 100 prompts of KL(reference || generated) over PaSST AudioSet class distributions (nats). "
              "Bold = best column value by the unrounded number; \"-\" = not yet measured.")
    p["results"].mkdir(parents=True, exist_ok=True)
    (p["results"] / "table1_objective.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    C.write_csv(p["results"] / "table1_objective.csv",
                [{"model": r["label"], "CLAP": r["clap"], "FAD": r["fad"], "KL_PaSST": r["kl"]} for r in rows],
                ["model", "CLAP", "FAD", "KL_PaSST"])
    return d


def make_table2(cfg: dict, decimals: int = 1) -> dict:
    ec, p = C.eval_cfg(cfg), _paths(cfg)
    hs = _load_json(p["bt"] / "human_summary.json")
    real = bool(hs) and hs.get("state") == "RESULTS" and hs.get("n_respondents", 0) > 0
    heads = [("overall", "Overall Preference ↑"), ("quality", "Audio Quality ↑"), ("alignment", "Text Alignment ↑")]
    models = _models(cfg)
    table = {k: {} for k in models}
    for dim, _ in heads:
        vals = [_f((((hs or {}).get("dimensions") or {}).get(dim) or {}).get("models", {}).get(k, {}).get("percent")) if real else None
                for k in models]
        fl = _bold_flags(vals, True)
        for k, v, b in zip(models, vals, fl):
            table[k][dim] = (v, b)
    md = ["| Model | " + " | ".join(h for _, h in heads) + " |", "|---|" + "---:|" * len(heads)]
    csv_rows = []
    for k in models:
        cells, row = [], {"model": ec["models"][k]["label"]}
        for dim, h in heads:
            v, b = table[k][dim]
            s = "Pending" if v is None else f"{v:.{decimals}f}%"
            cells.append(f"**{s}**" if b else s)
            row[h.replace(" ↑", "")] = "Pending" if v is None else v
        md.append(f"| {ec['models'][k]['label']} | " + " | ".join(cells) + " |")
        csv_rows.append(row)
    note = ("Pending: no valid responses yet (nothing is simulated)." if not real else
            f"Share of valid votes per model; {hs['n_respondents']} respondents, {hs['n_questions']} questions each (valid votes per "
            f"dimension: {hs['dimensions']['overall']['valid_votes']}); chance level 33.33%. Bold = highest share per column."
            + (f" {hs['warning']}." if hs.get("warning") else ""))
    md += ["", note]
    p["results"].mkdir(parents=True, exist_ok=True)
    (p["results"] / "table2_human.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    C.write_csv(p["results"] / "table2_human.csv", csv_rows, ["model"] + [h.replace(" ↑", "") for _, h in heads])
    return {"real": real}


# ----------------------------------------------------------------------------------------------------------------------
# layout verification (clipping / overlap)
# ----------------------------------------------------------------------------------------------------------------------
def check_layout(fig) -> list[str]:
    """Every visible text must lie inside the canvas and no two texts may overlap."""
    from matplotlib.text import Text
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    skip = set()  # tick labels whose tick lies outside the view limits are never drawn
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim)
            for tick in axis.get_major_ticks():
                if not (lo - 1e-9 <= tick.get_loc() <= hi + 1e-9):
                    skip.update({id(tick.label1), id(tick.label2)})
    items = []
    for t in fig.findobj(Text):
        if id(t) in skip:
            continue
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(r)
        if bb.width <= 0 or bb.height <= 0:
            continue
        items.append((t, bb))
    problems = []
    for t, bb in items:
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1:
            problems.append(f"clipped: '{t.get_text()[:30]}'")
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            ox, oy = min(a.x1, b.x1) - max(a.x0, b.x0), min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > 1.5 and oy > 1.5:
                problems.append(f"overlap: '{items[i][0].get_text()[:20]}' / '{items[j][0].get_text()[:20]}'")
    return problems


def _save(fig, stem: str, results: Path, dpi: int) -> list[str]:
    problems = check_layout(fig)
    results.mkdir(parents=True, exist_ok=True)
    fig.savefig(results / f"{stem}.png", dpi=dpi)
    fig.savefig(results / f"{stem}.pdf")
    import matplotlib.pyplot as plt
    plt.close(fig)
    for pr in problems:
        log.warning("%s: %s", stem, pr)
    return problems


# ----------------------------------------------------------------------------------------------------------------------
# figure 1: training reward curves
# ----------------------------------------------------------------------------------------------------------------------
def parse_rewards(cell) -> list[float] | None:
    if cell is None or str(cell).strip() == "":
        return None
    s = str(cell).strip()
    try:
        v = json.loads(s)
        v = v if isinstance(v, list) else [v]
    except ValueError:
        v = [x for x in re.split(r"[\s,;|]+", s.strip("[]() ")) if x]
    try:
        out = [float(x) for x in v]
    except (TypeError, ValueError):
        return None
    return out if out and all(math.isfinite(x) for x in out) else None


def load_training_curve(path: Path) -> dict | None:
    """-> {round: mean raw reward} for completed rounds (reward = mean of the raw rewards of the group; falls back to the
    logged reward_mean when raw_rewards is not parseable).  No interpolation, no zero-filling."""
    if not path.is_file():
        return None
    rows = C.read_csv(path)
    out = {}
    for r in rows:
        try:
            rnd = int(float(r["round"]))
        except (KeyError, ValueError):
            continue
        rw = parse_rewards(r.get("raw_rewards"))
        v = float(np.mean(rw)) if rw else None
        if v is None and r.get("reward_mean") not in (None, ""):
            try:
                v = float(r["reward_mean"])
            except ValueError:
                v = None
        if v is not None and math.isfinite(v):
            out[rnd] = v
    return out or None


def trailing_mean(rounds: np.ndarray, vals: np.ndarray, w: int):
    """Mean over the last w consecutive rounds; only where all w rounds exist (no padding)."""
    pos = {int(r): v for r, v in zip(rounds, vals)}
    xs, ys = [], []
    for r in rounds:
        win = [pos.get(int(r) - j) for j in range(w)]
        if all(x is not None for x in win):
            xs.append(int(r))
            ys.append(float(np.mean(win)))
    return np.array(xs), np.array(ys)


def make_figure1(cfg: dict) -> dict:
    import matplotlib.pyplot as plt
    _style()
    ec, p = C.eval_cfg(cfg), _paths(cfg)
    w, dpi = int(ec["plot"]["smooth_window"]), int(ec["plot"]["dpi"])
    methods = [(k, mc["method"]) for k, mc in ec["models"].items() if mc.get("method")]
    curves = {k: load_training_curve(p["runs"] / m / "training_log.csv") for k, m in methods}
    stem = "figure1_training_reward"
    if not any(curves.values()):
        for ext in ("png", "pdf"):
            (p["results"] / f"{stem}.{ext}").unlink(missing_ok=True)
        return {"drawn": False, "reason": "no training logs"}
    fig, axes = plt.subplots(1, len(methods), figsize=(7.2, 2.9), sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    allv = [v for c in curves.values() if c for v in c.values()]
    lo, hi = min(allv), max(allv)
    pad = 0.06 * (hi - lo if hi > lo else 1.0)
    ranges = {}
    for ax, (k, m) in zip(axes, methods):
        c = curves[k]
        ax.set_title(f"{SHORT[k]}", loc="left")
        ax.set_xlabel("Rollout round")
        if c is None:
            ax.text(0.5, 0.5, "no completed rounds yet", transform=ax.transAxes, ha="center", va="center", color="#6b7280")
            continue
        rr = np.array(sorted(c))
        vv = np.array([c[r] for r in rr])
        # break the line at missing rounds instead of connecting over them
        brk = np.where(np.diff(rr) > 1)[0] + 1
        for seg_r, seg_v in zip(np.split(rr, brk), np.split(vv, brk)):
            ax.plot(seg_r, seg_v, color=COLORS[k], lw=0.9, alpha=0.45, label="raw (4-rollout mean)" if seg_r is not None and seg_r[0] == rr[0] else None)
        sx, sy = trailing_mean(rr, vv, w)
        if len(sx):
            ax.plot(sx, sy, color=COLORS[k], lw=2.0, label=f"{w}-round trailing mean")
        for cp in (50, 100, 150, 200):
            if rr.min() <= cp <= rr.max():
                ax.axvline(cp, color="#9ca3af", lw=0.8, ls=":")
        ax.set_xlim(max(0, rr.min() - 1), rr.max() + 1)
        ax.set_ylim(lo - pad, hi + pad)
        ax.legend(loc="best", frameon=False)
        ranges[k] = [int(rr.min()), int(rr.max())]
    axes[0].set_ylabel("Mean raw M3 reward")
    probs = _save(fig, stem, p["results"], dpi)
    return {"drawn": True, "ranges": ranges, "problems": probs}


# ----------------------------------------------------------------------------------------------------------------------
# figure 2: objective metrics
# ----------------------------------------------------------------------------------------------------------------------
def make_figure2(cfg: dict) -> dict:
    import matplotlib.pyplot as plt
    _style()
    ec, p = C.eval_cfg(cfg), _paths(cfg)
    d = table1_data(cfg)
    stem = "figure2_objective"
    if not d["available"]:
        for ext in ("png", "pdf"):
            (p["results"] / f"{stem}.{ext}").unlink(missing_ok=True)
        return {"drawn": False, "reason": "no set_metrics.json"}
    panels = [("clap", "CLAP ↑", "cosine similarity (audio, caption)", True, 4, "clap_ci"),
              ("fad", "FAD ↓", "Fréchet distance (VGGish)", False, 2, "fad_ci"),
              ("kl", "KL-PaSST ↓", "KL(ref ‖ gen), nats", False, 3, "kl_ci")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), layout="constrained")
    models = [r["key"] for r in d["rows"]]
    x = np.arange(len(models))
    for ax, (c, title, ylab, hb, nd, ci) in zip(axes, panels):
        vals = [r[c] for r in d["rows"]]
        flags = _bold_flags(vals, hb)
        top = max([v for v in vals if v is not None] + [0.0])
        for i, (r, v) in enumerate(zip(d["rows"], vals)):
            if v is None:
                ax.text(i, 0, "n/a", ha="center", va="bottom", color="#6b7280")
                continue
            ax.bar(i, v, width=0.62, color=COLORS[r["key"]], edgecolor="#111827" if flags[i] else "none", linewidth=1.2)
            cinterval = r[ci]
            if cinterval and None not in cinterval:
                ax.errorbar(i, v, yerr=[[max(v - cinterval[0], 0)], [max(cinterval[1] - v, 0)]], color="#111827", capsize=3, lw=1.0)
                top = max(top, cinterval[1])
        for i, v in enumerate(vals):
            if v is None:
                continue
            r = d["rows"][i]
            cinterval = r[ci]
            y = cinterval[1] if cinterval and None not in cinterval else v
            ax.annotate(f"{v:.{nd}f}", (i, y), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=8.5, fontweight="bold" if flags[i] else "normal")
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[k].replace(" ", "\n", 1) for k in models])
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylab)
        ax.set_ylim(0, top * 1.18 if top > 0 else 1)
        ax.grid(axis="x", visible=False)
    probs = _save(fig, stem, p["results"], int(ec["plot"]["dpi"]))
    return {"drawn": True, "problems": probs}


# ----------------------------------------------------------------------------------------------------------------------
# figure 3: human preference
# ----------------------------------------------------------------------------------------------------------------------
def make_figure3(cfg: dict) -> dict:
    import matplotlib.pyplot as plt
    _style()
    ec, p = C.eval_cfg(cfg), _paths(cfg)
    stem = "figure3_human"
    hs = _load_json(p["bt"] / "human_summary.json")
    if not (hs and hs.get("state") == "RESULTS" and hs.get("n_respondents", 0) > 0):
        for ext in ("png", "pdf"):
            (p["results"] / f"{stem}.{ext}").unlink(missing_ok=True)
        return {"drawn": False, "reason": "no valid responses (Pending)"}
    dims = [("overall", "Overall\npreference"), ("quality", "Audio\nquality"), ("alignment", "Text\nalignment")]
    models = _models(cfg)
    fig, ax = plt.subplots(figsize=(6.0, 3.2), layout="constrained")
    wd = 0.26
    ymax = 0
    for j, k in enumerate(models):
        for i, (dim, _) in enumerate(dims):
            m = hs["dimensions"][dim]["models"][k]
            v = m["percent"]
            ci = m["cluster_bootstrap_ci95_percent"]
            xpos = i + (j - 1) * wd
            ax.bar(xpos, v, width=wd * 0.92, color=COLORS[k], label=SHORT[k] if i == 0 else None)
            top = v
            if ci and None not in ci:
                ax.errorbar(xpos, v, yerr=[[max(v - ci[0], 0)], [max(ci[1] - v, 0)]], color="#111827", capsize=2.5, lw=0.9)
                top = ci[1]
            ax.annotate(f"{v:.1f}", (xpos, top), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8)
            ymax = max(ymax, top)
    chance = 100 * float(ec["human"]["chance"])
    ax.axhline(chance, color="#111827", ls="--", lw=1.0, label=f"chance ({chance:.2f}%)")
    ax.set_xticks(range(len(dims)))
    ax.set_xticklabels([t for _, t in dims])
    ax.set_ylabel("Share of valid votes (%)")
    ax.set_ylim(0, max(ymax * 1.15, chance * 1.4))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(0, 1.13), columnspacing=1.0, handlelength=1.6)
    ax.set_title(f"{hs['n_respondents']} respondents, {hs['n_questions']} questions each (bars: respondent-bootstrap 95% CI)", fontsize=8.5,
                 loc="left", pad=22)
    probs = _save(fig, stem, p["results"], int(ec["plot"]["dpi"]))
    return {"drawn": True, "problems": probs}


# ----------------------------------------------------------------------------------------------------------------------
# merged inputs and the stage
# ----------------------------------------------------------------------------------------------------------------------
def collect_inputs(cfg: dict) -> dict:
    """results/per_sample_metrics.csv, spectral_diagnostics.csv (copies) and training_logs.csv (both methods, one file)."""
    ec, p = C.eval_cfg(cfg), _paths(cfg)
    done = {}
    for name in ("per_sample_metrics.csv", "spectral_diagnostics.csv"):
        src = p["eval"] / name
        if src.is_file():
            (p["results"]).mkdir(parents=True, exist_ok=True)
            (p["results"] / name).write_bytes(src.read_bytes())
            done[name] = True
    rows, fields = [], ["method"]
    for k, mc in ec["models"].items():
        m = mc.get("method")
        f = p["runs"] / m / "training_log.csv" if m else None
        if f and f.is_file():
            for r in C.read_csv(f):
                rows.append({"method": m, **r})
                fields += [c for c in r if c not in fields]
    if rows:
        C.write_csv(p["results"] / "training_logs.csv", rows, fields)
        done["training_logs.csv"] = len(rows)
    return done


def make_all(cfg: dict) -> dict:
    p = _paths(cfg)
    p["results"].mkdir(parents=True, exist_ok=True)
    res = {"inputs": collect_inputs(cfg), "table1": make_table1(cfg)["available"], "table2": make_table2(cfg)["real"],
           "figure1": make_figure1(cfg), "figure2": make_figure2(cfg), "figure3": make_figure3(cfg)}
    problems = [x for k in ("figure1", "figure2", "figure3") for x in res[k].get("problems", [])]
    C.write_json(p["results"] / "plot_checks.json", {"layout_problems": problems, "details": res})
    C.write_json(p["results"] / "STATUS.json", {"state": "PASS" if not problems else "WARN", "stage": "plot", "layout_problems": problems,
                                                "errors": []})
    return res


if __name__ == "__main__":
    make_all(C.load_cfg_cli(sys.argv[1] if len(sys.argv) > 1 else None))
