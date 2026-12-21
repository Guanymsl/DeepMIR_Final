"""Team AMBA DeepMIR final report, cluster-side automated build: regenerate all D100 tables / figures /
REPORT_ASSETS.md into $E4R_OUTDIR.  Normally called by run_build.py inside the `e4report` CPU-only Slurm job that
driver.sh (cron) submits; never run it on the login node.

Arms that are not finished are skipped and listed as pending; the next build picks them up (per-arm FAD bootstrap draws
and spectra are cached under the persistent cache/ and data/spectra/, so only new arms cost time).  D100 dev set only;
nothing is uploaded anywhere.
"""
import json
import os
import re
import time
import traceback
from pathlib import Path

import paths
import stage_figs
import stage_stats
import stage_sync
import stage_tables
from registry import ARMS, NEW_GROUPS, NEW_GROUPS_25, NEWER_GROUPS  # noqa: F401

OUT = paths.OUT
LOG = []


def log(msg):
    line = f"[{time.strftime('%H:%M:%SZ', time.gmtime())}] {msg}"
    print(line, flush=True)
    LOG.append(line)


def g(stats, fam, key, m):
    r = stats["families"][fam].get(key, {})
    if r.get("state") != "OK":
        return "pending"
    x = r["metrics"][m]
    d = 4 if m == "clap" else (0 if m == "centroid_hz" else 3)
    return f"{x['delta']:+.{d}f} [{x['ci95'][0]:+.{d}f},{x['ci95'][1]:+.{d}f}]"


def line4(stats, fam, key):
    return " | ".join(f"{lab} {g(stats, fam, key, m)}" for m, lab in
                      (("clap", "CLAP"), ("fad", "FAD"), ("kl_passt", "KL"), ("m3", "M3")))


def assets_md(stats, notes, figs, parity, pending_spec, status, extra_lines=None):
    meta = stats["meta"]
    vb = stats["families"]["vs_base"]
    L = ["# REPORT_ASSETS — Team AMBA DeepMIR final report (D100 dev set)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} "
         f"({time.strftime('%Y-%m-%d %H:%M', time.gmtime(time.time() + 8 * 3600))} Taiwan) by the cluster-side automated "
         f"build (`build_report.py`, Slurm job {os.environ.get('SLURM_JOB_ID', 'n/a')}, mode {paths.MODE}); ext/ read "
         f"{json.loads((paths.DATA / '_sync_state.json').read_text(encoding='utf-8')).get('synced', '?')}. "
         f"{stats['n_arms_loaded']} arms with complete D100 EVD loaded.", "",
         "Scope: D100 dev set only (100 prompts, one clip/prompt, CFG 1, 50 steps); the frozen final test set is not "
         "used. All 95% CIs are prompt-paired bootstraps (4,000 draws; FAD 1,000) and do **not** include training-seed "
         "variance. M3-trained audio stays internal; the spectrogram figures are for the report only.", ""]
    if paths.CUTOFF is not None:
        L += [f"**Report-freeze snapshot**: only results whose evaluation files existed at "
              f"{time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(paths.CUTOFF))} "
              f"({time.strftime('%Y-%m-%d %H:%M', time.gmtime(paths.CUTOFF + 8 * 3600))} Taiwan) are included; later "
              f"ones are listed as AFTER_FREEZE_CUTOFF.", ""]
    if parity:
        L += [f"Pipeline check: re-computed contrasts match the earlier `ext/analysis/p2_ar_var.py` output "
              f"({parity['rows']} metric rows, max |diff| {parity['max_abs_diff']:.1e}).", ""]
    L += ["## Tables (`tables/`, each as .csv and .md)", "",
          "| file | content |", "|---|---|",
          "| master_vs_base | every Phase-2 arm: card, seed, rounds, Δ vs same-card Base for CLAP/FAD/KL/M3/centroid "
          "with 95% CI, absolute FAD/M3, GQ verdict; pending arms listed with their state |",
          "| legacy_ext_vs_base | T01–T45 extension arms (old runtime, 5090), context only |",
          "| absolute_metrics | absolute D100 metrics per arm (FAD with CI) |",
          "| ar_vs_fixed_c1 / ar_vs_formal | adaptive reference − fixed c=1 / − formal NFT, same card & seed |",
          "| ar_controller_summary | c and D̄ trajectory summary, oscillation ratio (pre-registered report item) |",
          "| q4_factorial | LR main, reference main, interaction per seed |",
          "| cross_gpu | same config on 5090 vs 5070 Ti (Δ vs same-card Base) + DiD |",
          "| training_variability | same-fingerprint formal NFT s42 rerun differences |",
          "| ddpo_beta | DDPO β=.02 − β=.04 per seed (s42–s46) |",
          "| settings_arms | Rubric-paper-like approximation / official-like light vs formal and c=1 |",
          "| misc_contrasts | timestep stratification, reference dose |", ""]
    # key numbers
    L += ["## Key numbers", "", "### Master table (arm − same-card Base)", ""]
    show = ["nft_1686", "nft_r01", "c1_90_s42", "c1_90_s43", "c1_90_s44", "c1_70_s42", "ar_pi_s42", "ar_dual_s42",
            "ar_prop_s42", "arws2_pi06_s42", "arws2_pi24_s42", "ar_pi_s43", "ar_pi_s44", "u600_c3_90", "u600_c3_70",
            "ddpo_b04_s43", "ddpo_b04_s44", "ddpo_b04_s46", "rubric_like", "official_like"]
    for k in show:
        r = vb.get(k, {})
        if r.get("state") == "OK":
            L.append(f"- **{meta[k]['label']}** ({meta[k]['card']}): {line4(stats, 'vs_base', k)} → GQ **{r['gq']}**")
        else:
            L.append(f"- {meta[k]['label']} ({meta[k]['card']}): {meta[k]['state'].lower()}")
    gqs = {}
    for k, r in vb.items():
        if r.get("state") == "OK" and meta[k]["group"] in stage_tables.P2_GROUPS:   # new waves: own section
            gqs.setdefault(r["gq"], []).append(k)
    L += ["", "GQ verdicts among Phase-2 arms: " + "; ".join(f"{v} {len(ks)}" for v, ks in sorted(gqs.items())) +
          (f" (PASS: {', '.join(gqs.get('PASS', []))})" if gqs.get("PASS") else ""), ""]
    # AR vs c1
    L += ["### Adaptive reference − fixed c=1 (same card, seed)", ""]
    for k, r in stats["families"]["ar_vs_c1"].items():
        L.append(f"- {meta[k]['label']} ({meta[k]['card']}): " + (line4(stats, "ar_vs_c1", k) if r["state"] == "OK"
                                                                   else "pending"))
    if notes.get("b", {}).get("summary"):
        L += ["", "Controller summary (rounds 100–200): " + "; ".join(
            f"{k} c_final {s['c_final']:.3g}, c max/min {s['c_maxmin_ratio_100_200'] or float('nan'):.3g}, "
            f"D̄/δ {(s['Dbar_median_100_200'] or 0) / (s['delta'] or 1):.2f}"
            + ("" if meta[k]["state"] == "PASS" else f" (partial, {s['rounds_logged']} rounds)")
            for k, s in notes["b"]["summary"].items() if s.get("c_maxmin_ratio_100_200"))]
    L += ["", "### Q4 interaction (low−high LR × strong−weak ref; FAD)", ""]
    for s in (42, 43, 44):
        L.append(f"- s{s}: interaction {line4(stats, 'q4', f's{s}_interaction')}")
    L += ["", "### Cross-GPU (Δ vs same-card Base; 5090 / 5070 Ti)", ""]
    xg = stats["families"]["xgpu"]
    for name, r in xg.items():
        if name.endswith("| 5090") or name.endswith("| 5070Ti"):
            continue
        if "DiD" in name:
            p = name.split(" | ")[0]
            L.append(f"- {p}: 5090 FAD {g(stats, 'xgpu', p + ' | 5090', 'fad')}, 5070 Ti FAD "
                     f"{g(stats, 'xgpu', p + ' | 5070Ti', 'fad')}; DiD FAD {g(stats, 'xgpu', name, 'fad')}, "
                     f"M3 {g(stats, 'xgpu', name, 'm3')}")
    L.append(f"- c=3 − c=1, 600r: 5090 {line4(stats, 'xgpu', 'NFT c=3 - c=1, 600r | 5090')}; 5070 Ti "
             f"{line4(stats, 'xgpu', 'NFT c=3 - c=1, 600r | 5070Ti')}")
    L += ["", "### Training variability (formal NFT s42 reruns, absolute)", ""]
    for card, s in notes.get("h", {}).items():
        L.append(f"- {card}: " + "; ".join(f"{m} values {', '.join(f'{v:.3g}' for v in x['values'])} (SD {x['sd']:.3g})"
                                           for m, x in s.items()))
    L += ["", "### DDPO β=.02 − β=.04", ""]
    for k, r in stats["families"]["ddpo_beta"].items():
        L.append(f"- {k}: " + (line4(stats, "ddpo_beta", k) if r["state"] == "OK" else "pending"))
    # figures
    L += ["", "## Figures (`figures/`, PNG 150 dpi)", "", "| file | shows |", "|---|---|"]
    desc = {"a_learning_curves.png": "(a) train reward_mean (MA10) and reference_deviation (MA10, log) for formal NFT, "
                                     "c=1, AR controllers, DDPO, Rubric-like and official-like arms",
            "b_ar_controller.png": "(b) adaptive c trajectory (reference_coefficient_used) and D̄ vs δ for AR arms",
            "c_spectrum_diff.png": "(c) mean log-mel spectrum difference vs same-card Base with 95% prompt CI",
            "c_spectrogram_examples.png": "(c) example log-mel spectrograms, 3 fixed D100 prompts × arms",
            "d_x05_probe.png": "(d) X05: M3/CLAP response to 20 perturbations, real vs generated sources",
            "d_x05_replication.png": "(d) X05 68-prompt replication: low-pass source interaction",
            "d_x06_bon.png": "(d) X06: best-of-N by M3 (exact subset expectation) for Base/DDPO/NFT",
            "e_b3_gradients.png": "(e) B3 gradient ratio, AdamW step change and cosine at round 50/200",
            "f_q4_interaction.png": "(f) Q4 LR × reference interaction plot, s42–s44, four metrics",
            "g_cross_gpu.png": "(g) cross-GPU forest plot incl. 600-round pair and inference-only rows",
            "h_training_variability.png": "(h) same-config formal NFT s42 reruns per card"}
    for f in figs:
        L.append(f"| {f} | {desc.get(f, '')} |")
    for k in ("d_x05", "d_x06", "e", "c"):
        if k in notes and k != "c":
            pass
    if "d_x06" in notes:
        x = notes["d_x06"]
        L += ["", "X06 (N=1 → 32): selected M3 " + "; ".join(
            f"{m} {x['m3'][m]['1']:.3f}→{x['m3'][m]['32']:.3f}" for m in x["m3"]) + "; selected CLAP " + "; ".join(
            f"{m} {x['clap'][m]['1']:.3f}→{x['clap'][m]['32']:.3f}" for m in x["clap"])]
    if "d_x05_rep" in notes and "lp4k_loudness:identity" in notes["d_x05_rep"]:
        v = notes["d_x05_rep"]["lp4k_loudness:identity"]
        L.append(f"X05 replication (4 kHz LP, loudness restored): M3 interaction {v['m3'][0]:+.3f} "
                 f"[{v['m3'][1]:+.3f},{v['m3'][2]:+.3f}], CLAP {v['clap'][0]:+.3f} [{v['clap'][1]:+.3f},{v['clap'][2]:+.3f}]")
    if "e" in notes:
        L.append("B3 (median c=1 ratio / step change at r200): " + "; ".join(
            f"{lab} {v['200']['ratio_c1_median']:.3g} / {v['200']['disp_c1_median']:.3g}" for lab, v in notes["e"].items()
            if "200" in v))
    if notes.get("c", {}).get("band_means"):
        bm = notes["c"]["band_means"]
        L.append("Spectra (vs same-card Base): raw dB difference below 1 kHz / level-normalised tilt "
                 "(≥4 kHz minus <1 kHz; negative = darker): " + "; ".join(
                     f"{k} {v['mean_db_diff_lt1k']:+.1f} / {v.get('tilt_db_ge4k_minus_lt1k', float('nan')):+.1f}"
                     for k, v in bm.items()))
    if extra_lines:                     # waves 25o / 25p / 25r / 25q (stage_newwaves.py, stage_b3ddpo.py)
        L += [""] + list(extra_lines)
    # missing / pending
    L += ["", "## Missing / pending arms", ""]
    pend = [(k, m) for k, m in meta.items() if vb.get(k, {}).get("state") != "OK" and m["group"] != "base"
            and m["group"] not in NEW_GROUPS]
    for k, m in pend:
        st = status.get(m["id"], {})
        extra = ""
        if st.get("files", {}).get("run/training_log.csv"):
            extra = " (training log partial)"
        L.append(f"- {m['id']}{(' / ' + m['model']) if m['model'] else ''}: {m['state']}{extra}")
    n_new = sum(1 for k, m in meta.items() if m["group"] in NEW_GROUPS_25 and
                stats["families"]["absolute"].get(k, {}).get("state") != "OK")
    if n_new:
        L.append(f"- {n_new} new-wave arms (25o/25p/25r) not loaded yet: their state is shown in the new tables")
    n_newer = sum(1 for k, m in meta.items() if m["group"] in NEWER_GROUPS and
                  stats["families"]["absolute"].get(k, {}).get("state") != "OK")
    if n_newer:                         # waves 26f-26j (added 2026-12-21)
        L.append(f"- {n_newer} newer-wave arms (26f-26j) not loaded yet: their state is shown in the 26f-26j tables")
    if pending_spec:
        for tag, r in pending_spec.items():
            L.append(f"- spectra Slurm job {r['job']} ({len(r['keys'])} arms) still {r.get('queue', '?')}")
    if notes.get("errors"):
        L += ["", "Figure errors: " + "; ".join(notes["errors"])]
    L += ["", "## Re-run", "",
          "Built automatically on the lab cluster (`expr4_report_auto/`, see its README.md): a cron driver submits a "
          "CPU-only Slurm job whenever the input fingerprint (arm states / evaluation files / controller PASS-FAIL "
          "records / code) changes. Force a rebuild with `bash driver.sh --force`; pause with `touch HOLD`.", "",
          "## Notes", "",
          "- Rubric-like arm = Rubric-paper-like approximation on ACE-Step 1.5 with M3; not a reproduction.",
          "- Cross-GPU: single arms are not bitwise comparable across cards; read the treatment-minus-same-card-Base "
          "deltas (and DiD) only.",
          "- Same-config reruns differ by up to ~4.4 FAD on one card (5090: 18.0 vs 13.6), so single-seed arm differences smaller than that "
          "are not interpretable as method effects."]
    (OUT / "REPORT_ASSETS.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def scrub_check():
    """No hostnames / private IPs in the outputs."""
    bad = re.compile(r"icc" r"id|\b10\.\d+\.\d+\.\d+|\b192\.168\.|\b172\.(1[6-9]|2\d|3[01])\.|140\.112\.", re.I)
    hits = []
    for p in list((OUT / "tables").glob("*")) + [OUT / "REPORT_ASSETS.md"]:
        if p.is_file() and bad.search(p.read_text(encoding="utf-8", errors="ignore")):
            hits.append(p.name)
    return hits


def main():
    t0 = time.time()
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    status = stage_sync.sync(log)
    pending = {}
    try:
        pending = stage_sync.spectra_stage(status, log)
    except Exception as e:
        log(f"spectra stage failed (continuing with cached spectra): {e}")
    stats, _, _ = stage_stats.run(status, log)
    parity = stage_stats.parity_check(stats, log)
    figs, notes = stage_figs.run(stats, log)
    stage_tables.run(stats, notes.get("b", {}).get("summary"), log)
    # ---- new-wave stages (added 2026-12-20): isolated, a failure is recorded in RECEIPT.json and never fails the build
    stage_errors = []

    def isolated(name, fn, default):
        try:
            return fn()
        except Exception as e:
            log(f"STAGE ERROR {name}: {e!r}\n{traceback.format_exc()[-1500:]}")
            stage_errors.append(f"{name}: {e!r}"[:600])
            return default
    nw = isolated("new_wave_tables", lambda: __import__("stage_newwaves").run(stats, log), {})
    b3 = isolated("b3_ddpo", lambda: __import__("stage_b3ddpo").run(log),
                  {"status": "STAGE_FAILED (exception; see build_log)", "verdict": "PENDING", "label": "DESCRIPTIVE"})
    if isinstance(nw, dict):
        nw["stage_errors"] = list(stage_errors)
    extra = isolated("new_wave_assets", lambda: __import__("stage_newwaves").assets_lines(stats, nw, b3), [])
    # ---- waves 26f-26j (added 2026-12-21): same isolation; their section follows the 25o-25r section
    w26 = isolated("waves26_tables", lambda: __import__("stage_waves26").run(stats, log), {})
    extra = list(extra) + list(isolated("waves26_assets", lambda: __import__("stage_waves26").assets_lines(stats, w26),
                                        []))
    assets_md(stats, notes, figs, parity, pending, status, extra)
    (OUT / "cache" / "figure_notes.json").write_text(json.dumps(notes, indent=1, default=str), encoding="utf-8")
    hits = scrub_check()
    log("scrub check: " + ("OK (no hostnames/IPs)" if not hits else f"FOUND in {hits}"))
    log(f"done in {time.time() - t0:.0f}s")
    (OUT / "cache" / "build_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    return {"stats": stats, "notes": notes, "figs": figs, "parity": parity, "scrub_hits": hits,
            "cutoff_excluded": list(stage_sync.LAST_CUTOFF_EXCLUDED), "log": LOG,
            "new_waves": {"tables": (nw or {}).get("tables", []), "figures": (nw or {}).get("figures", []),
                          "errors": (nw or {}).get("errors", []), "gates": (nw or {}).get("gates", {}),
                          "v1_pairing": (nw or {}).get("v1_pairing"),
                          "rubric_loo_class": (nw or {}).get("rubric_loo_class", {}),
                          "gq_counts_new_waves": (nw or {}).get("gq_counts_new_waves", {})},
            "b3_ddpo": b3, "stage_errors": stage_errors,
            "waves26": {k: (w26 or {}).get(k) for k in ("tables", "errors", "gates", "pinned", "watched_states",
                                                        "rsf_rule26f_conditions", "ar2", "reg", "gq_counts_waves26",
                                                        "n_arms_loaded_waves26", "n_arms_pending_waves26",
                                                        "w26j_comparisons_with_3_seeds", "lora_drift_errors")}}


if __name__ == "__main__":
    raise SystemExit("run via run_build.py inside the e4report Slurm job (see README.md)")
