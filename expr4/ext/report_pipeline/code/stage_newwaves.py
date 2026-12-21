"""Stage 4b (added 2026-12-20): tables for waves 25o (matched LR), 25p (ACE-Step v1) and 25r (Rubric-approx
leave-one-out, s43/s44 replications and their mechanical gates), from the same stats as the earlier tables.

  tables/matched_lr                method x regularization x LR matrix (5090): delta vs same-card Base with 95% CI, GQ,
                                   drift (last reference_deviation of the training log), grad norm, replication gate
  tables/matched_lr_cross_method   DDPO - NFT at matched nominal LR (s42; PHASE2_W25O_PREREG analysis 3 / suppl. 1)
  tables/backbone_v1_vs_15         every method vs its OWN backbone's Base (v1 -> P2_V1_base_evd, 1.5 -> X01_cfg_1v7)
                                   side by side + DiD (descriptive)
  tables/rubric_loo                leave-one-out of P2_RUB_approx_ws2_s42 with the pre-registered class
  figures/i_matched_lr.png         delta M3 / FAD / CLAP and drift vs LR (s42 lines, other seeds as points)

Gate decisions are read (read-only) from ext/<gate>/D100_GATE.json; in freeze mode a decision written after the
cutoff is shown as AFTER_FREEZE_CUTOFF.  Arms that do not exist yet are shown as NOT_STARTED or gated.  Everything
here is descriptive single-seed evidence unless a row says otherwise; CIs are prompt-paired bootstraps only.
"""
import csv
import json
from pathlib import Path

import numpy as np

import paths
import stage_tables as T
from registry import ARMS, LR_CELLS, LR_GATES, RUBLOO, V1_GATES

DATA = paths.DATA
ORDER = [("m3", "M3", 3), ("clap", "CLAP", 4), ("fad", "FAD", 3), ("kl_passt", "KL", 3), ("centroid_hz", "centroid_Hz", 0)]
DCOLS = [f"d{lab}_95CI" for _, lab, _ in ORDER]
NOTE_CI = ("D100 dev set (100 prompts, one clip each, CFG 1, 50 steps). 95% CI = prompt-paired bootstrap (4,000 draws; "
           "FAD 1,000 draws, cohort re-estimated); it does not include training-seed variance (same-config reruns differ "
           "by up to ~4.4 FAD on the 5090, 13.4-15.4 on the 5070 Ti). GQ: CLAP lower >= -.01, FAD upper <= +.50, KL "
           "upper <= +.05 and >= 1 independent improvement; NONINF = non-inferior without improvement.")


# ------------------------------------------------------------------------------------------------ helpers
def dcells(rec):
    return [T.ci(rec, m, d) for m, _, d in ORDER]


def absvals(stats, key):
    r = stats["families"]["absolute"].get(key, {})
    if r.get("state") != "OK":
        return ["", "", ""]
    x = r["metrics"]
    return [f"{x['fad']['delta']:.2f}", f"{x['m3']['delta']:.3f}", f"{x['clap']['delta']:.4f}"]


def arm_state(stats, key):
    m = stats["meta"][key]
    rec = stats["families"]["vs_base"].get(key, {})
    st = m["state"]
    if st == "PASS" and rec.get("state") != "OK":
        missing = ",".join(rec.get("missing", []))
        st = f"PASS (comparison pending: {missing})" if missing else "PASS (evd not local)"
    return st


def gate_status(gid):
    """PASS / NOT_QUALIFIED from ext/<gate>/D100_GATE.json; otherwise the item state (read-only)."""
    d = Path(paths.EXT) / gid
    if not d.is_dir():
        return "not_started"
    sp = d / "STATUS.json"
    try:
        state = json.loads(sp.read_text(encoding="utf-8")).get("state") or "NOSTATUS"
    except (OSError, ValueError):
        state = "NOSTATUS"
    g = d / "D100_GATE.json"
    cut = paths.CUTOFF
    if g.is_file() and (cut is None or g.stat().st_mtime <= cut):
        try:
            dec = json.loads(g.read_text(encoding="utf-8")).get("decision")
        except (OSError, ValueError):
            dec = None
        return dec if dec in ("PASS", "NOT_QUALIFIED") else f"{state} (decision unreadable)"
    if cut is not None and (g.is_file() or (sp.is_file() and sp.stat().st_mtime > cut)):
        return "AFTER_FREEZE_CUTOFF"
    if state == "FAIL":
        return "FAIL (no decision: input check failed)"
    return state


def gated_state(state, gate):
    """State of a 25r s43/s44 item that only runs if its gate decides PASS."""
    if not state.startswith("NOT_STARTED"):
        return state
    if gate == "NOT_QUALIFIED":
        return "GATED (gate NOT_QUALIFIED; never starts)"
    if gate.startswith("FAIL"):
        return "GATED (gate FAIL; never starts)"
    if gate == "PASS":
        return "NOT_STARTED (released by gate PASS)"
    return f"NOT_STARTED (gate {gate})"


def tlog_stats(key):
    p = DATA / ARMS[key]["id"] / "run" / "training_log.csv"
    if not p.is_file():
        return None
    with p.open(newline="", encoding="utf-8-sig") as h:
        rows = list(csv.DictReader(h))
    if not rows:
        return None

    def col(c):
        out = []
        for r in rows:
            try:
                out.append(float(r.get(c, "")))
            except (TypeError, ValueError):
                out.append(np.nan)
        return np.array(out)
    dev, g = col("reference_deviation"), col("grad_norm")
    dev = dev[np.isfinite(dev)]
    g = g[-20:]
    g = g[np.isfinite(g)]
    return {"rounds_logged": len(rows), "drift_last": float(dev[-1]) if len(dev) else None,
            "grad_med_last20": float(np.median(g)) if len(g) else None}


def desc_means(key):
    """Unpaired per-arm means from per_clip.csv (fallback when an arm cannot be prompt-paired)."""
    a = ARMS[key]
    d = DATA / a["id"] / a["evd"] if a["evd"] else DATA / a["id"]
    p = d / "per_clip.csv"
    if not p.is_file():
        return None
    with p.open(newline="", encoding="utf-8-sig") as h:
        rows = [r for r in csv.DictReader(h) if int(r["steps"]) == 50 and float(r["cfg_scale"]) == 1.0
                and int(r["k"]) == 0 and (a["model"] is None or r["model"] == a["model"])]
    if not rows:
        return None
    out = {"n": len(rows)}
    for m, _, _ in ORDER:
        if m == "fad":
            continue
        v = np.array([float(r[m]) for r in rows])
        out[m] = float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else None
    return out


def short(stats, fam, key, metrics=("m3", "fad", "clap", "kl_passt")):
    r = stats["families"][fam].get(key, {})
    if r.get("state") != "OK":
        return "pending"
    lab = {"m3": "M3", "fad": "FAD", "clap": "CLAP", "kl_passt": "KL", "centroid_hz": "centroid"}
    dig = {"clap": 4, "centroid_hz": 0}
    return " | ".join(f"{lab[m]} {T.ci(r, m, dig.get(m, 3))}" for m in metrics)


# ------------------------------------------------------------------------------------------------ matched LR
def lr_rows():
    """(method, regularization, LR, seed, key, role, cell tag or None).  PHASE2_W25O_PREREG existing matrix + 25o/25r."""
    rows = []
    new = {(m, r, f"{lr:.0e}".replace("e-0", "e-")): t for t, (m, r, lr) in LR_CELLS.items()}

    def cell(meth, reg, lr):
        t = new[(meth, reg, lr)]
        rows.append((meth, reg, lr, 42, f"lr_{t}_s42", "new cell (25o)", t))
        for s in (43, 44):
            rows.append((meth, reg, lr, s, f"lr_{t}_s{s}", "replication (25r, gated)", t))
    D, W, S = ("DDPO", "beta .04"), ("NFT", "c 1e-4 (weak)"), ("NFT", "c 1 (strong)")
    cell(*D, "4e-5")
    cell(*D, "1e-4")
    rows += [(*D, "3e-4", 42, "ddpo_lr3e4", "existing cell", None),
             (*D, "6e-4", 42, "ddpo_r04", "existing, formal LR: R04 rerun on the 5090 (X09_rep_evd)", None),
             (*D, "6e-4", 42, "a1_ddpo_orig_g90", "reference, formal Expr4 DDPO u200 (trained 5070 Ti, generated 5090)",
              None),
             (*D, "6e-4", 43, "ddpo_b04_s43", "existing, formal LR (r200 snapshot of the 600r run)", None),
             (*D, "6e-4", 44, "ddpo_b04_s44", "existing, formal LR (r200 snapshot of the 600r run)", None),
             (*D, "6e-4", 45, "ddpo_b04_s45", "existing, formal LR", None),
             (*D, "2e-3", None, "leg_T11", "legacy runner (context)", None),
             (*D, "6e-3", None, "leg_T12", "legacy runner (context)", None),
             (*W, "1e-5", None, "leg_T05", "legacy runner (context)", None),
             (*W, "4e-5", 42, "q4_lw_s42", "existing cell", None),
             (*W, "4e-5", None, "leg_T06", "legacy runner (context)", None),
             (*W, "4e-5", 43, "q4_lw_s43", "existing cell", None),
             (*W, "4e-5", 44, "q4_lw_s44", "existing cell", None),
             (*W, "1e-4", 42, "nft_1686", "existing, formal NFT (1686)", None),
             (*W, "1e-4", 42, "nft_rep2_90", "existing, formal NFT same-config rerun", None),
             (*W, "1e-4", 42, "nft_rep3_90", "existing, formal NFT same-config rerun", None),
             (*W, "1e-4", 43, "nft_s43", "existing cell", None),
             (*W, "1e-4", 44, "nft_s44", "existing cell", None)]
    cell(*W, "6e-4")
    rows += [(*S, "4e-5", 42, "q4_ls_s42", "existing cell", None),
             (*S, "4e-5", 43, "q4_ls_s43", "existing cell", None),
             (*S, "4e-5", 44, "q4_ls_s44", "existing cell", None),
             (*S, "1e-4", 42, "c1_90_s42", "existing cell", None),
             (*S, "1e-4", 43, "c1_90_s43", "existing cell", None),
             (*S, "1e-4", 44, "c1_90_s44", "existing cell", None)]
    cell(*S, "6e-4")
    return rows


def matched_lr_table(stats, gates):
    vb, meta = stats["families"]["vs_base"], stats["meta"]
    header = ["method", "regularization", "LR", "seed", "key", "arm_id", "role", "card", "rounds", "state"] + DCOLS + \
             ["abs_FAD", "abs_M3", "GQ", "drift_last_reference_deviation", "grad_norm_median_last20", "rounds_logged",
              "rep_gate"]
    out, recs = [], []
    for meth, reg, lr, seed, key, role, tag in lr_rows():
        m, rec = meta[key], vb.get(key, {})
        st = arm_state(stats, key)
        gate = gates.get(LR_GATES[tag], "") if tag else ""
        if tag and seed != 42:
            st = gated_state(st, gate)
        tl = tlog_stats(key) if rec.get("state") == "OK" else None
        seed_txt = m["seed"] if seed is None and m["seed"] is not None else (seed if seed is not None else "")
        row = [meth, reg, lr, seed_txt, key, m["id"] + (f" / {m['model']}" if m["model"] else ""), role, m["card"],
               m["rounds"], st] + dcells(rec) + absvals(stats, key)[:2] + [rec.get("gq", "")]
        row += [f"{tl['drift_last']:.4g}" if tl and tl["drift_last"] is not None else "",
                f"{tl['grad_med_last20']:.4g}" if tl and tl["grad_med_last20"] is not None else "",
                tl["rounds_logged"] if tl else "", f"{LR_GATES[tag]}: {gate}" if tag else ""]
        out.append(row)
        recs.append(dict(method=meth, reg=reg, lr=lr, seed=seed_txt, key=key, role=role, state=st, gq=rec.get("gq"),
                         drift=tl["drift_last"] if tl else None))
    T.write("matched_lr", header, out, "Matched learning rate: method × regularization × LR (RTX 5090, Δ vs same-card "
            "Base, D100)", NOTE_CI + " Cells: PHASE2_W25O_PREREG.md existing matrix + wave 25o (s42) + wave 25r "
            "replications (s43/s44, only if the cell's gate P2_LR_rep_gate_* decides PASS). Single-seed cells are "
            "DESCRIPTIVE; differences smaller than the same-config rerun range are not LR effects. drift = last finite "
            "reference_deviation of run/training_log.csv; grad norm = median grad_norm over the last 20 logged rounds "
            "(shown only for finished arms; re-evaluation items without a training log are blank). 6e-4 DDPO "
            "references differ from the new cells in seed, training card or runtime (prereg supplement 1). Legacy rows "
            "(T05/T06/T11/T12) use the old runtime: context only.")
    T.family_table(stats, "matched_lr_xmethod", "matched_lr_cross_method",
                   "Matched nominal LR: DDPO β.04 − NFT (s42, RTX 5090) — descriptive",
                   "Prompt-paired arm − arm differences (positive ΔFAD = DDPO / first arm worse). Single seed, "
                   "DESCRIPTIVE; matched nominal LR does not mean matched effective step size. 6e-4 DDPO references: R04 "
                   "(5090 s42 rerun) and the formal Expr4 DDPO u200 (trained on the 5070 Ti) — see prereg supplement 1.")
    return recs


# ------------------------------------------------------------------------------------------------ v1 vs 1.5
def v1_pairing(stats):
    meta, ab = stats["meta"], stats["families"]["absolute"]
    m = meta["v1base"]
    bad = {k: meta[k]["state"] for k in meta if meta[k]["group"] in ("base_v1", "v1_nft")
           and str(meta[k]["state"]).startswith("INVALID")}
    if bad:
        return "INCOMPATIBLE (" + "; ".join(f"{k}: {v}" for k, v in bad.items()) + "): those rows show unpaired " \
               "descriptive means only", bad
    if ab.get("v1base", {}).get("state") == "OK":
        return ("compatible: P2_V1_base_evd per_clip.csv has the same 100 D100 prompt ids, k=0, CFG 1, 50 steps and "
                "VGGish frames (100, 10, 128) as the 1.5 arms, so the prompt-paired bootstrap is used (same prompt and "
                "generation-seed ID, different model / noise)"), {}
    return f"pending (P2_V1_base_evd: {m['state']}); checked automatically when it PASSes", {}


def backbone_table(stats, gates):
    vb, bb, meta = stats["families"]["vs_base"], stats["families"]["backbone"], stats["meta"]
    pairing, bad = v1_pairing(stats)
    header = ["method", "seed", "backbone", "comparison", "key", "arm_id", "state"] + DCOLS + \
             ["abs_FAD", "abs_M3", "abs_CLAP", "GQ", "v1_exp_gate"]
    rows = []
    bm = {k: desc_means(k) for k in bad} if bad else {}
    base_desc = desc_means("v1base") if bad else None

    def desc_cells(key):
        d, b = bm.get(key), (base_desc if key != "v1base" else None)
        if not d:
            return [""] * len(ORDER)
        if key == "v1base":
            return [f"abs {d[m]:.3f} (unpaired)" if m != "fad" and d.get(m) is not None else "" for m, _, _ in ORDER]
        if not b:
            return [""] * len(ORDER)
        return [f"{d[m] - b[m]:+.3f} (unpaired means)" if m != "fad" and d.get(m) is not None and b.get(m) is not None
                else "" for m, _, _ in ORDER]

    for key, bk, comp in (("v1base", "v1", "absolute (v1 Base, 5090)"), ("base5090", "1.5", "absolute (1.5 Base X01, 5090)")):
        cells = desc_cells(key) if key in bad else [""] * len(ORDER)
        rows.append(["Base", 42, bk, comp, key, meta[key]["id"], meta[key]["state"]] + cells + absvals(stats, key) +
                    ["", ""])
    name = "Base: v1 - 1.5 (different models)"
    rows.append(["Base", 42, "v1 - 1.5", "v1 Base - 1.5 Base (different models; descriptive)", "v1base - base5090", "",
                 bb[name]["state"] if bb[name]["state"] == "OK" else "PENDING"] + dcells(bb[name]) + ["", "", "", "", ""])
    for arm, k15 in (("formal", "nft_1686"), ("strong", "c1_90_s42")):
        lab = {"formal": "NFT formal (c 1e-4)", "strong": "NFT c=1"}[arm]
        gate = gates.get(V1_GATES[arm], "")
        for s in (42, 43, 44):
            kv = f"v1_{arm}_s{s}"
            dn = f"{arm} s{s}: DiD (v1 - v1 Base) - (1.5 - 1.5 Base)"
            o15 = bb[dn]["k15"]
            st = arm_state(stats, kv)
            if s != 42:
                st = gated_state(st, gate)
            cells = desc_cells(kv) if kv in bad else dcells(vb.get(kv, {}))
            rows.append([lab, s, "v1", "vs v1 Base (P2_V1_base_evd)", kv, meta[kv]["id"], st] + cells +
                        absvals(stats, kv) + [vb.get(kv, {}).get("gq", ""), f"{V1_GATES[arm]}: {gate}"])
            rows.append([lab, s, "1.5", "vs 1.5 Base (X01_cfg_1v7)", o15, meta[o15]["id"], arm_state(stats, o15)] +
                        dcells(vb.get(o15, {})) + absvals(stats, o15) + [vb.get(o15, {}).get("gq", ""), ""])
            rows.append([lab, s, "DiD", "(v1 Δ) − (1.5 Δ), prompt-paired, descriptive", f"{kv} vs {o15}", "",
                         bb[dn]["state"] if bb[dn]["state"] == "OK" else "PENDING"] + dcells(bb[dn]) +
                        ["", "", "", "", ""])
    T.write("backbone_v1_vs_15", header, rows, "ACE-Step v1 vs 1.5: each method vs its own backbone's Base (RTX 5090, "
            "D100)", NOTE_CI + " v1 arms are compared with v1's own Base EVD (P2_V1_base_evd), never with the 1.5 Base. "
            f"v1 pairing: {pairing}. v1 specifics (PHASE2_V1_IMPL.md): 3.5B DiT, shift 3, 108 latent frames cut to 10 s "
            "(31 ms tail), UMT5 text encoder, 16 kHz vocoder bandwidth — absolute v1 − 1.5 differences mix all of these "
            "and are descriptive. The 1.5 rows repeat the master-table values. s43/s44 v1 arms run only if "
            "P2_V1_exp_gate_* decides PASS (PHASE2_W25R_PREREG.md). Single seed per row: DESCRIPTIVE.")
    return pairing


# ------------------------------------------------------------------------------------------------ Rubric LOO
def loo_class(stats, key):
    r = stats["families"]["vs_base"].get(key, {})
    if r.get("state") != "OK":
        return "pending"
    if r["metrics"]["m3"]["delta"] < -1.0:
        return "COLLAPSE"
    return "DEGRADED" if r["gq"] == "FAIL" else r["gq"]


def rubric_loo_table(stats):
    vb, lo, meta = stats["families"]["vs_base"], stats["families"]["rubric_loo"], stats["meta"]
    header = ["key", "arm_id", "knob_reverted_to_formal", "card", "seed", "rounds", "state"] + DCOLS + \
             ["abs_FAD", "abs_M3", "GQ", "class_prereg", "LOO_minus_approx_dM3_95CI", "LOO_minus_approx_dFAD_95CI",
              "LOO_minus_approx_dCLAP_95CI"]
    spec = [("rubric_like", "none: collapsed approx arm (pooled advantage, LR 3e-4, c_ref 1e-3, 39 timesteps, 125u)"),
            ("nft_ctrl_70", "all four: formal NFT s42 on the 5070 Ti (200 rounds; anchor)")]
    spec += [(f"rubloo_{t}", k) for t, k in RUBLOO.items()]
    rows, classes = [], {}
    for key, knob in spec:
        m, rec = meta[key], vb.get(key, {})
        c = loo_class(stats, key)
        classes[key] = c
        lr = lo.get(f"{key} - Rubric-approx", {})
        rows.append([key, m["id"], knob, m["card"], m["seed"] if m["seed"] is not None else "", m["rounds"],
                     arm_state(stats, key)] + dcells(rec) + absvals(stats, key)[:2] + [rec.get("gq", ""), c] +
                    ([T.ci(lr, "m3", 3), T.ci(lr, "fad", 3), T.ci(lr, "clap", 4)] if key.startswith("rubloo_")
                     else ["", "", ""]))
    T.write("rubric_loo", header, rows, "Rubric-paper-like approx: leave-one-out attribution (RTX 5070 Ti, s42, 125 "
            "updates, Δ vs same-card Base)", NOTE_CI + " class (PHASE2_W25R_RUB_LOO_PREREG.md §3): COLLAPSE = ΔM3 "
            "point < −1.0; DEGRADED = not COLLAPSE but GQ FAIL; otherwise the GQ verdict (NONINF / PASS). Attribution "
            "rule: a knob whose revert arm is not COLLAPSE is one necessary condition of the collapse in this setting "
            "(several or none may qualify). Single seed: DESCRIPTIVE. The approx arm is an approximation on ACE-Step "
            "1.5 with M3, not a reproduction of the Rubric paper.")
    return classes


# ------------------------------------------------------------------------------------------------ figure
def fig_matched_lr(stats, made, log):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import stage_figs as F
    vb = stats["families"]["vs_base"]
    lines = {"DDPO β.04": [(4e-5, "lr_ddpo_lr4e5_s42"), (1e-4, "lr_ddpo_lr1e4_s42"), (3e-4, "ddpo_lr3e4"),
                           (6e-4, "ddpo_r04")],
             "NFT c=1e-4 (weak)": [(4e-5, "q4_lw_s42"), (1e-4, "nft_1686"), (6e-4, "lr_nft_lr6e4_weak_s42")],
             "NFT c=1 (strong)": [(4e-5, "q4_ls_s42"), (1e-4, "c1_90_s42"), (6e-4, "lr_nft_lr6e4_strong_s42")]}
    extra = {"DDPO β.04": [(4e-5, "lr_ddpo_lr4e5_s%d"), (1e-4, "lr_ddpo_lr1e4_s%d"), (6e-4, "ddpo_b04_s%d")],
             "NFT c=1e-4 (weak)": [(4e-5, "q4_lw_s%d"), (1e-4, "nft_s%d"), (6e-4, "lr_nft_lr6e4_weak_s%d")],
             "NFT c=1 (strong)": [(4e-5, "q4_ls_s%d"), (1e-4, "c1_90_s%d"), (6e-4, "lr_nft_lr6e4_strong_s%d")]}
    cols = dict(zip(lines, (F.PAL[1], F.PAL[0], F.PAL[2])))
    panels = [("m3", "ΔM3 vs Base"), ("fad", "ΔFAD vs Base"), ("clap", "ΔCLAP vs Base"), ("drift", "drift (last reference_deviation)")]
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.4))
    for j, (m, lab) in enumerate(panels):
        for name, pts in lines.items():
            xs, ys, lo, hi = [], [], [], []
            for lr, k in pts:
                if m == "drift":
                    tl = tlog_stats(k) if vb.get(k, {}).get("state") == "OK" else None
                    if tl and tl["drift_last"] is not None and tl["drift_last"] > 0:
                        xs.append(lr)
                        ys.append(tl["drift_last"])
                        lo.append(0)
                        hi.append(0)
                    continue
                r = vb.get(k, {})
                if r.get("state") == "OK":
                    x = r["metrics"][m]
                    xs.append(lr)
                    ys.append(x["delta"])
                    lo.append(x["delta"] - x["ci95"][0])
                    hi.append(x["ci95"][1] - x["delta"])
            if xs:
                ax[j].errorbar(xs, ys, yerr=[lo, hi], color=cols[name], marker="o", lw=1.8, capsize=3, label=name + " s42")
            for lr, pat in extra[name]:
                for s in (43, 44):
                    k = pat % s
                    if k not in vb or vb[k].get("state") != "OK":
                        continue
                    if m == "drift":
                        tl = tlog_stats(k)
                        if tl and tl["drift_last"] and tl["drift_last"] > 0:
                            ax[j].plot(lr, tl["drift_last"], ls="none", marker="x", color=cols[name], alpha=.6)
                    else:
                        ax[j].plot(lr, vb[k]["metrics"][m]["delta"], ls="none", marker="x", color=cols[name], alpha=.6)
        ax[j].set_xscale("log")
        ax[j].set_xlim(2.5e-5, 1e-3)
        if m == "drift":
            ax[j].set_yscale("log")
        else:
            ax[j].axhline(0, color=F.INK2, lw=.8)
        ax[j].set_xlabel("learning rate (log)")
        ax[j].set_title(lab)
    ax[0].legend(fontsize=7.5)
    fig.suptitle("(i) Matched LR on the RTX 5090 (D100; lines = s42 with 95% prompt CI, x = s43/s44; 6e-4 DDPO = R04 "
                 "rerun). DESCRIPTIVE, single seed per point; CI excludes training-seed variance", x=.01, ha="left",
                 fontsize=10.5)
    fig.tight_layout()
    F.save(fig, "i_matched_lr.png", made)


# ------------------------------------------------------------------------------------------------ entry points
def run(stats, log):
    gates = {g: gate_status(g) for g in list(LR_GATES.values()) + list(V1_GATES.values())}
    res = {"gates": gates, "tables": [], "figures": [], "errors": []}
    for name, fn in (("matched_lr", lambda: res.__setitem__("matched_lr", matched_lr_table(stats, gates))),
                     ("backbone_v1_vs_15", lambda: res.__setitem__("v1_pairing", backbone_table(stats, gates))),
                     ("rubric_loo", lambda: res.__setitem__("rubric_loo_class", rubric_loo_table(stats)))):
        try:
            fn()
            res["tables"].append(name)
            if name == "matched_lr":
                res["tables"].append("matched_lr_cross_method")
        except Exception as e:          # one broken table must not block the others
            import traceback
            log(f"NEW-WAVE TABLE ERROR {name}: {e!r}\n{traceback.format_exc()[-1200:]}")
            res["errors"].append(f"{name}: {e!r}")
    try:
        fig_matched_lr(stats, res["figures"], log)
    except Exception as e:
        import traceback
        log(f"NEW-WAVE FIGURE ERROR i_matched_lr: {e!r}\n{traceback.format_exc()[-1200:]}")
        res["errors"].append(f"i_matched_lr.png: {e!r}")
    gq = {}
    for k, r in stats["families"]["vs_base"].items():
        if r.get("state") == "OK" and stats["meta"][k]["group"] in ("matched_lr", "v1_nft", "rubric_loo"):
            gq[r["gq"]] = gq.get(r["gq"], 0) + 1
    res["gq_counts_new_waves"] = gq
    log(f"new-wave tables: {res['tables']}; figures {res['figures']}; gates {gates}; errors {res['errors']}")
    return res


def assets_lines(stats, nw, b3):
    meta, vb = stats["meta"], stats["families"]["vs_base"]
    gates = (nw or {}).get("gates", {})
    L = ["## New waves (25o matched LR, 25p ACE-Step v1, 25r Rubric LOO + replication gates, 25q DDPO B3)", "",
         "Tables (`tables/`, .csv and .md): **matched_lr** (method × regularization × LR on the 5090: Δ vs same-card "
         "Base with 95% CI, GQ, drift, grad norm, replication gate), **matched_lr_cross_method** (DDPO − NFT at "
         "matched nominal LR, s42), **backbone_v1_vs_15** (each method vs its own backbone's Base, plus DiD), "
         "**rubric_loo** (leave-one-out of the Rubric-paper-like approx arm with the pre-registered class). Figure: "
         "`figures/i_matched_lr.png`. DDPO B3 outputs: `b3_ddpo/`. These arms are not in master_vs_base / "
         "absolute_metrics. Every single-seed row is DESCRIPTIVE; CIs are prompt-paired (no training-seed variance).", ""]
    L += ["### Matched LR (25o, s42, RTX 5090; Δ vs same-card Base)", ""]
    for tag, (meth, reg, lr) in LR_CELLS.items():
        k = f"lr_{tag}_s42"
        r = vb.get(k, {})
        txt = (short(stats, "vs_base", k) + f" → GQ **{r['gq']}**") if r.get("state") == "OK" else \
            str(meta[k]["state"]).lower()
        reps = ", ".join(f"s{s} {meta[f'lr_{tag}_s{s}']['state'].lower()}" for s in (43, 44))
        lrs = f"{lr:.0e}".replace("e-0", "e-")
        L.append(f"- {meth} {reg} LR {lrs}: {txt}; gate {LR_GATES[tag]}: {gates.get(LR_GATES[tag], '?')} ({reps})")
    L += ["", "### ACE-Step v1 (25p; each v1 arm vs v1's own Base P2_V1_base_evd)", "",
          f"- pairing: {(nw or {}).get('v1_pairing', 'n/a')}",
          f"- v1 Base − 1.5 Base (different models; descriptive): "
          f"{short(stats, 'backbone', 'Base: v1 - 1.5 (different models)')}"]
    for arm in ("formal", "strong"):
        k = f"v1_{arm}_s42"
        r = vb.get(k, {})
        txt = (short(stats, "vs_base", k) + f" → GQ **{r['gq']}**") if r.get("state") == "OK" else \
            str(meta[k]["state"]).lower()
        L.append(f"- {meta[k]['label']}: {txt}; gate {V1_GATES[arm]}: {gates.get(V1_GATES[arm], '?')}")
    L += ["", "### Rubric-approx leave-one-out (25r; RTX 5070 Ti, s42, 125 updates; class per prereg §3)", ""]
    cls = (nw or {}).get("rubric_loo_class", {})
    for k in ["rubric_like"] + [f"rubloo_{t}" for t in RUBLOO]:
        r = vb.get(k, {})
        txt = short(stats, "vs_base", k, ("m3", "fad", "clap")) if r.get("state") == "OK" else \
            str(meta[k]["state"]).lower()
        L.append(f"- {meta[k]['label']}: class **{cls.get(k, 'pending')}**; {txt}")
    b3 = b3 or {}
    L += ["", "### DDPO B3 (25q; DESCRIPTIVE; diagnostic card RTX 5070 Ti)", "",
          f"- stage status: {b3.get('status', 'n/a')}; verdict: {b3.get('verdict') or 'PENDING'}; seeds evaluated: "
          f"{b3.get('seeds_evaluated') or []}",
          f"- failed_items (present but not STATUS PASS, excluded per review C1): {b3.get('failed_items') or []}",
          f"- missing_items: {b3.get('missing_items') if b3.get('missing_items') is not None else 'n/a'}"]
    if b3.get("after_cutoff_items"):
        L.append(f"- written after the freeze cutoff (excluded): {b3['after_cutoff_items']}")
    L.append(f"- analysis: `{b3.get('script', 'expr4lib/analysis/p2_ddpo_b3.py')}` pinned from expr4 commit "
             f"{b3.get('script_commit', '5e320d7')} (sha256 {str(b3.get('script_sha256', ''))[:12]}); B3 = local one-step "
             "geometry on 4 fixed prompts, it cannot show that DDPO is stable because of the KL term.")
    errs = list((nw or {}).get("errors", [])) + list((nw or {}).get("stage_errors", []))
    L += ["", "New-wave stage errors: " + ("; ".join(errs) if errs else "none"), ""]
    return L
