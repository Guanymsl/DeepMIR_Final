"""Summaries and figures for E1 (RM stress), E2 (MuQ-MuLan), E4 (credit replay)."""
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import RES, WIN, write

FIG = RES / "fig"
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(3)
SHORT = {"base": "base", "budget2560_A3": "A3", "budget2560_A6": "A6", "budget2560_B1": "B1", "budget2560_A6_perm": "A6perm"}


def ci(d, n=3000):
    d = np.asarray(d, float)
    bs = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return [round(float(d.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4), int(len(d))]


def e1():
    rows = [json.loads(l) for l in (RES / "e1_rm_stress.jsonl").read_text(encoding="utf-8").splitlines()]
    # resume can re-append a clip's rows: keep the last row per (seed, arm, clip, condition)
    rows = list({(r["seed"], r["arm"], r["id"], r["cond"]): r for r in rows}.values())
    orig = {(r["seed"], r["arm"], r["id"]): np.array(r["r"]) for r in rows if r["cond"] == "orig"}
    D = defaultdict(list)
    clipflag = defaultdict(list)
    for r in rows:
        if r["cond"] == "orig":
            continue
        o = orig[(r["seed"], r["arm"], r["id"])]
        D[(SHORT[r["arm"]], r["cond"])].append(np.array(r["r"]) - o)
        clipflag[(SHORT[r["arm"]], r["cond"])].append(r["clip_frac"])
    summ = {}
    for (arm, cond), v in D.items():
        v = np.stack(v)
        summ[f"{arm}|{cond}"] = {w: ci(v[:, a:b].mean(1)) for w, (a, b) in WIN.items()}
        summ[f"{arm}|{cond}"]["max_clip_frac"] = float(np.max(clipflag[(arm, cond)]))
    # impulse response matrices (A3): rows = perturbed second t, cols = reward second s
    imp = {}
    for kind in ("mute", "noise"):
        M = np.full((30, 30), np.nan)
        for t in range(30):
            v = D.get(("A3", f"I_{kind}_{t:02d}"))
            if v:
                M[t] = np.stack(v).mean(0)
        imp[kind] = M
        if not np.isnan(M).all():
            fig, ax = plt.subplots(figsize=(5.2, 4.4))
            lim = np.nanmax(np.abs(M))
            im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower")
            ax.set_xlabel("reward second s"); ax.set_ylabel(f"1-s {kind} at second t")
            for e in (10, 20):
                ax.axvline(e - .5, color="k", lw=.5, ls=":"); ax.axhline(e - .5, color="k", lw=.5, ls=":")
            fig.colorbar(im, ax=ax, label="mean Δr (A3 clips)")
            ax.set_title(f"RM response to a 1-s {kind}")
            fig.tight_layout(); fig.savefig(FIG / f"e1_impulse_{kind}.png", dpi=150); plt.close(fig)
    spread = {}
    for kind, M in imp.items():
        if np.isnan(M).all():
            continue
        off = {}
        for k in range(0, 11):
            vals = [M[t, t + k] for t in range(30 - k)] + [M[t + k, t] for t in range(30 - k)] if k else [M[t, t] for t in range(30)]
            off[k] = float(np.nanmean(np.abs(vals)))
        # chunk-boundary effect: perturbation inside a 10 s chunk spreads within that chunk
        same = [abs(M[t, s]) for t in range(30) for s in range(30) if t != s and t // 10 == s // 10]
        cross = [abs(M[t, s]) for t in range(30) for s in range(30) if t // 10 != s // 10 and abs(t - s) <= 3]
        spread[kind] = {"mean_abs_by_lag": off, "same_chunk_mean_abs": float(np.nanmean(same)),
                        "cross_chunk_within3s_mean_abs": float(np.nanmean(cross)),
                        "diag_mean": float(np.nanmean(np.diag(M)))}
    # loudness dose-response figure
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    for ax, part in zip(axes, ("whole", "front", "tail")):
        for arm, c in (("A3", "#1f77b4"), ("A6", "#d62728"), ("base", "#7f7f7f")):
            xs, ys, lo, hi = [], [], [], []
            for g in (-6, -3, -1, 0, 1, 3, 6):
                if g == 0:
                    xs.append(0); ys.append(0); lo.append(0); hi.append(0); continue
                s = summ.get(f"{arm}|L_{part}_{g:+d}")
                if s:
                    m, a, b, _ = s["tail6"] if part == "tail" else s["body24"] if part == "front" else s["whole"]
                    xs.append(g); ys.append(m); lo.append(m - a); hi.append(b - m)
            ax.errorbar(xs, ys, yerr=[lo, hi], label=arm, color=c, marker="o", ms=3, capsize=2)
        ax.axhline(0, color="k", lw=.5)
        ax.set_title({"whole": "whole clip gain → ΔR(whole)", "front": "0–24 s gain → Δ body24", "tail": "24–30 s gain → Δ tail6"}[part], fontsize=9)
        ax.set_xlabel("gain (dB)")
    axes[0].set_ylabel("Δ reward"); axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "e1_loudness.png", dpi=150); plt.close(fig)
    out = {"summary": summ, "impulse_spread": spread}
    write(RES / "e1_summary.json", out)
    return out


def e2():
    p = RES / "e2_muq.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    by = {(r["seed"], SHORT[r["arm"]], r["id"]): r for r in rows}
    out = {}
    for norm in ("orig", "lufs16"):
        for tag in ("w6", "w10", "full"):
            key = f"{norm}_{tag}"
            for a, b in (("A6", "A3"), ("A6", "base"), ("A3", "base"), ("A6", "A6perm"), ("B1", "A3")):
                for seed in ("s42_30s", "s45_30s"):
                    ids = sorted({i for (s, arm, i) in by if s == seed and arm == a} & {i for (s, arm, i) in by if s == seed and arm == b})
                    if not ids:
                        continue
                    da = np.array([by[(seed, a, i)][key + "_match"] for i in ids])
                    db_ = np.array([by[(seed, b, i)][key + "_match"] for i in ids])
                    out[f"{key}|{a}-{b}|{seed}"] = [ci(da[:, k] - db_[:, k]) for k in range(da.shape[1])]
    # alignment margin (match - mismatch) per arm, orig full clip
    marg = {}
    for (seed, arm, i), r in by.items():
        marg.setdefault(f"{seed}|{arm}", []).append(r["orig_full_match"][0] - r["orig_full_mismatch"][0])
    out["margin_full_orig"] = {k: ci(v) for k, v in marg.items()}
    # figure: 6-s window profile of A6-A3 (orig and lufs16)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for norm, ls in (("orig", "-"), ("lufs16", "--")):
        for seed, c in (("s42_30s", "#d62728"), ("s45_30s", "#9467bd")):
            v = out.get(f"{norm}_w6|A6-A3|{seed}")
            if v:
                ax.errorbar(np.arange(5) * 6 + 3, [x[0] for x in v], yerr=[[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]],
                            ls=ls, color=c, marker="o", ms=3, capsize=2, label=f"{seed[:3]} {norm}")
    ax.axhline(0, color="k", lw=.5); ax.set_xlabel("6-s window centre (s)"); ax.set_ylabel("MuQ-MuLan sim, A6 − A3")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(FIG / "e2_muq_profile.png", dpi=150); plt.close(fig)
    write(RES / "e2_summary.json", out)
    return out


def e4():
    p = RES / "e4_credit_replay.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
    for run, s in d["trajectory"].items():
        u = np.array([x["u"] for x in s])
        k = 20
        sm = lambda v: np.convolve(v, np.ones(k) / k, mode="valid")
        lab = run.replace("monday_budget2560_", "").replace("_lane0", "").replace("_lane1", "")
        axes[0].plot(u[k - 1:], sm(np.array([x["r_tail_mean"] - x["r_body_mean"] for x in s])), label=lab)
        axes[1].plot(u[k - 1:], sm(np.array([x["tail_energy"] / max(x["body_energy"], 1e-9) for x in s])), label=lab)
    axes[0].set_title("batch tail − body reward (20-update mean)", fontsize=9); axes[0].set_xlabel("update (×4 samples)")
    axes[1].set_title("A6 credit energy ratio tail/body (λ=1, replay)", fontsize=9); axes[1].set_xlabel("update"); axes[1].set_yscale("log")
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "e4_trajectory.png", dpi=150); plt.close(fig)
    return True


if __name__ == "__main__":
    e1(); e2(); e4()
    print("analysis written")
