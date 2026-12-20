"""Stage 4: tables (CSV + Markdown) from cache/stats.json."""
import csv
from pathlib import Path

import paths
from registry import ARMS, NEW_GROUPS

OUT = paths.OUT
TAB = OUT / "tables"
MET = [("clap", "CLAP", 4), ("fad", "FAD", 3), ("kl_passt", "KL", 3), ("m3", "M3", 3), ("centroid_hz", "centroid_Hz", 0)]
P2_GROUPS = ("expr4_orig", "nft_formal", "nft_c1", "q4_lowlr", "adaptive_ref", "ref_dose", "u600", "timestep_strat",
             "ddpo", "settings")


def fmt(v, d):
    return f"{v:+.{d}f}" if d else f"{v:+.0f}"


def ci(rec, m, d):
    if rec.get("state") != "OK":
        return ""
    x = rec["metrics"][m]
    return f"{fmt(x['delta'], d)} [{fmt(x['ci95'][0], d)},{fmt(x['ci95'][1], d)}]"


def write(name, header, rows, md_title, md_note=""):
    TAB.mkdir(parents=True, exist_ok=True)
    with (TAB / f"{name}.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(header)
        w.writerows(rows)
    lines = [f"# {md_title}", ""]
    if md_note:
        lines += [md_note, ""]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    (TAB / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


NOTE = ("D100 dev set (100 prompts, one clip each, CFG 1, 50 steps). Δ = arm − same-card Base; 95% CI = prompt-paired "
        "bootstrap (4,000 draws; FAD 1,000 draws with the cohort re-estimated). CIs cover prompt sampling only, not "
        "training-seed variance (same-config reruns differ by up to ~4.4 FAD, see variability table). GQ: CLAP lower ≥ −.01, "
        "FAD upper ≤ +.50, KL upper ≤ +.05, plus ≥1 independent improvement (CLAP lower > 0, FAD upper < 0 or KL upper "
        "< 0); NONINF = non-inferior without improvement.")


def master(stats, groups, name, title):
    vb, ab, meta = stats["families"]["vs_base"], stats["families"]["absolute"], stats["meta"]
    header = ["key", "arm_id", "model_filter", "label", "group", "card", "seed", "rounds", "state"] + \
             [f"d{lab}_95CI" for _, lab, _ in MET] + ["abs_FAD", "abs_M3", "GQ"]
    rows = []
    for k, a in ARMS.items():
        if a["group"] not in groups:
            continue
        m = meta[k]
        rec = vb.get(k, {})
        st = m["state"] if rec.get("state") == "OK" or m["state"] != "PASS" else "PASS (evd not local)"
        absr = ab.get(k, {})
        row = [k, m["id"], m["model"], m["label"], m["group"], m["card"], m["seed"] if m["seed"] is not None else "",
               m["rounds"], st] + [ci(rec, mm, d) for mm, _, d in MET]
        row += [f"{absr['metrics']['fad']['delta']:.2f}" if absr.get("state") == "OK" else "",
                f"{absr['metrics']['m3']['delta']:.3f}" if absr.get("state") == "OK" else "",
                rec.get("gq", "")]
        rows.append(row)
    write(name, header, rows, title, NOTE)
    return rows


def family_table(stats, fam, name, title, note=""):
    recs = stats["families"][fam]
    header = ["contrast", "state"] + [f"d{lab}_95CI" for _, lab, _ in MET] + ["dFAD_95CI_check"]
    rows = []
    for k, rec in recs.items():
        st = rec["state"] if rec["state"] == "OK" else "PENDING: " + ",".join(rec.get("missing", []))
        rows.append([k, st] + [ci(rec, mm, d) for mm, _, d in MET] + [""])
    header = header[:-1]
    rows = [r[:-1] for r in rows]
    write(name, header, rows, title, note)


def abs_table(stats):
    ab, meta = stats["families"]["absolute"], stats["meta"]
    header = ["key", "label", "card", "seed", "rounds", "CLAP", "FAD", "FAD_95CI", "KL", "M3", "centroid_Hz", "hf_ratio"]
    rows = []
    for k, rec in ab.items():
        if rec.get("state") != "OK" or meta[k]["group"] in NEW_GROUPS:   # new-wave arms: in their own tables
            continue
        m, x = meta[k], rec["metrics"]
        rows.append([k, m["label"], m["card"], m["seed"], m["rounds"], f"{x['clap']['delta']:.4f}",
                     f"{x['fad']['delta']:.2f}", f"[{x['fad']['ci95'][0]:.2f},{x['fad']['ci95'][1]:.2f}]",
                     f"{x['kl_passt']['delta']:.3f}", f"{x['m3']['delta']:.3f}", f"{x['centroid_hz']['delta']:.0f}",
                     f"{x['hf_ratio']['delta']:.5f}"])
    write("absolute_metrics", header, rows, "Absolute D100 metrics per arm (FAD vs the D100 reference audio)",
          "Single-arm values; FAD CI from the same 1,000 prompt resamples.")


def ar_controller_table(summ):
    header = ["key", "rounds_logged", "delta", "c_final", "c_min_r100_200", "c_max_r100_200", "c_max/min_r100_200",
              "Dbar_median_r100_200", "Dbar/delta"]
    rows = []
    for k, s in summ.items():
        f = lambda v, p=3: "" if v is None else f"{v:.{p}g}"
        rows.append([k, s["rounds_logged"], f(s["delta"]), f(s["c_final"]), f(s["c_min_100_200"]),
                     f(s["c_max_100_200"]), f(s["c_maxmin_ratio_100_200"]), f(s["Dbar_median_100_200"]),
                     f(s["Dbar_median_100_200"] / s["delta"]) if s["Dbar_median_100_200"] and s["delta"] else ""])
    write("ar_controller_summary", header, rows, "Adaptive-reference controller trajectories (pre-registered report)",
          "c = reference_coefficient_used; D̄ = window-10 mean reference_deviation (dual_D); oscillation = c max/min "
          "over rounds 100–200. Rows for running arms are partial.")


def run(stats, ar_summ, log):
    master(stats, P2_GROUPS, "master_vs_base", "Master table: Phase-2 arms vs same-card Base (D100)")
    master(stats, ("legacy_ext",), "legacy_ext_vs_base", "Legacy extension arms (old runtime, 5090) vs Base (context)")
    abs_table(stats)
    family_table(stats, "ar_vs_c1", "ar_vs_fixed_c1", "Adaptive reference − fixed c=1 (same card, same seed)",
                 "25l/25n secondary comparison. Promotion rule (25l): GQ pass, or non-inferior with ΔM3 ≥ +.10 vs "
                 "c=1 and FAD point ≤ c=1.")
    family_table(stats, "ar_vs_formal", "ar_vs_formal", "Adaptive reference − formal NFT (same card, same seed)")
    family_table(stats, "q4", "q4_factorial", "Q4 LR × reference factorial per seed (5090, 200 rounds)",
                 "Cells: low LR 4e-5 / high LR 1e-4 × weak c=1e-4 / strong c=1. s42 cells: lowweak_s42, lr4e5_ref1, "
                 "1686, highstrong_s42.")
    family_table(stats, "xgpu", "cross_gpu", "Cross-GPU reproduction (treatment − same-card Base, and DiD)",
                 "DiD = (5090 Δ) − (5070 Ti Δ), prompt-paired; descriptive. Inference-only rows regenerate one "
                 "checkpoint on each card.")
    family_table(stats, "variability", "training_variability", "Same-config reruns (formal NFT s42)")
    family_table(stats, "ddpo_beta", "ddpo_beta", "DDPO β=.02 − β=.04 per seed (same card)",
                 "s43/s44 β=.04 = round-200 snapshot of the 600-round runs; s45 on 5090, s46 on 5070 Ti.")
    family_table(stats, "settings", "settings_arms", "ACE-Step 1.5 settings arms (Rubric-paper-like approximation "
                 "and official-like light) — pairwise", "Rubric-like is an approximation, not a reproduction "
                 "(different RM, prompts, LoRA scale, 1 prompt/update, 10 s clips).")
    family_table(stats, "misc", "misc_contrasts", "Other contrasts (timestep stratification, reference dose)")
    if ar_summ:
        ar_controller_table(ar_summ)
    log(f"tables written: {len(list(TAB.glob('*.csv')))} csv")
