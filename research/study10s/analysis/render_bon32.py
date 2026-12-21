#!/usr/bin/env python3
"""Render the phase-22d Best-of-N analysis (bon32.py output JSON) into BON_RESULTS.md + bon_curves.csv.
Standard library only; copies aggregates only (the per-prompt H2 cross-hardware block, which names prompts, is skipped).

usage: render_bon32.py BON32_OUT.json OUT_DIR
"""
import csv, json, math, os, sys

ARM = {"a0": "ACE-Step A0", "a3_u160": "Standard NFT u160 (stopped by rule)", "a1_u160": "Standard DDPO u160",
       "a1_u640": "Standard DDPO u640"}
NS = ["1", "2", "4", "8", "16", "32"]
Q = ["m3", "pq", "ce", "cu", "pc", "clap", "muq", "bw30", "bw30_below_4khz", "hf_ratio"]


def gauss_emax(n):
    """E[max of n iid N(0,1)] by numerical integration (the Gaussian order-statistic prediction for R_N)."""
    if n == 1:
        return 0.0
    phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    h, s = 0.001, 0.0
    x = -9.0
    while x < 9.0:
        s += x * n * phi(x) * Phi(x) ** (n - 1) * h
        x += h
    return s


def f(x, nd=3):
    return "—" if x is None else (("%." + str(nd) + "f") % x if abs(x) < 100 else "%.0f" % x)


def ci(v, c, nd=3):
    return "%s [%s, %s]" % (f(v, nd), f(c[0], nd), f(c[1], nd)) if c else f(v, nd)


def main(path, outdir):
    j = json.load(open(path, encoding="utf-8"))
    os.makedirs(outdir, exist_ok=True)
    arms = [a for a in ARM if a in j["arms"]]
    L = ["# Best-of-N with M3 selection, N = 1…32 (auto-generated from bon32.py by analysis/render_bon32.py)", "",
         "Pre-registration: `docs/PREREG_P22D_BON.md` (decided after the u160 results were seen). 20 dev_panel_instr prompts × "
         "32 candidates per arm: k = 0..15 generated on RTX 5070 Ti, k = 16..31 on RTX 5090; all 640 clips per arm scored on "
         "one RTX 5090. Values are exact expectations over all size-N subsets of the 32 candidates (no Monte Carlo); 95%% CIs from "
         "a prompt-cluster bootstrap (B = %d). Reward model: M3 (gate NOT_ACCEPTED; licence fields pending)." % j.get("B", 0), "",
         "Arms present: %s. Missing: %s." % (", ".join(ARM[a] for a in arms), ", ".join(ARM.get(a, a) for a in j.get("arms_missing", [])) or "none"), ""]
    rows = []
    for a in arms:
        A = j["arms"][a]
        M = A["metrics"]
        L += ["## %s" % ARM[a], "", "σ_w (within-prompt M3 SD) = %s; H1 half shift of M3 (k16–31 − k0–15) = %s%s." % (
            ci(A["sigma_w"], A.get("sigma_w_ci95")), ci(A["H1_half_shift"]["m3"]["mean"], A["H1_half_shift"]["m3"]["ci95"]),
            " (CI excludes 0: see S1_by_half in the JSON)" if A.get("H1_m3_ci_excludes_0") else ""), "",
              "| N | M3 μ_N | R_N (observed) | R_N Gaussian prediction | PQ | CE | CU | CLAP | MuQ | bw30 (Hz) | share bw30<4k |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in NS:
            g = lambda q: ci(M[q]["mu_N"][n], M[q]["mu_N_ci95"][n]) if q in M else "—"
            L.append("| %s | %s | %s | %.3f | %s | %s | %s | %s | %s | %s | %s |" % (
                n, ci(A["m3_mu_N"][n], A["m3_mu_N_ci95"][n]), ci(A["R_N"][n], A["R_N_ci95"][n]), gauss_emax(int(n)),
                g("pq"), g("ce"), g("cu"), ci(M["clap"]["mu_N"][n], M["clap"]["mu_N_ci95"][n], 4), g("muq"),
                ci(M["bw30"]["mu_N"][n], M["bw30"]["mu_N_ci95"][n], 0), g("bw30_below_4khz")))
            for q in Q:
                if q in M:
                    rows.append([a, n, q, M[q]["mu_N"][n], *M[q]["mu_N_ci95"][n], M[q].get("dq_N", {}).get(n),
                                 *(M[q].get("dq_N_ci95", {}).get(n) or [None, None])])
        L += ["", "Gain over N = 1 (dq_N) at N = 32 and diminishing returns:", "",
              "| metric | dq_32 [95% CI] | 8→16 | 16→32 | dq_8 / dq_32 | N_50 | transfer ratio Q/R at 32 |", "|---|---|---|---|---|---|---|"]
        for q in ("pq", "ce", "cu", "pc", "clap", "muq", "bw30"):
            if q in M:
                m = M[q]
                L.append("| %s | %s | %s | %s | %s | %s | %s |" % (
                    q, ci(m["dq_N"]["32"], m["dq_N_ci95"]["32"], 4 if q == "clap" else 3), f(m["increments"]["8->16"], 4),
                    f(m["increments"]["16->32"], 4), f(m.get("dq8_over_dqmax")), m.get("N50"),
                    f((m.get("transfer_ratio_Q_over_R") or {}).get("32"))))
        L += ["", "Quality–compute (S5):", "", "| N | NFE / selected clip | gen GPU-s (5070 Ti half / 5090 half) | M3 selection GPU-s | M3 | PQ | CE | CLAP |",
              "|---|---|---|---|---|---|---|---|"]
        for s in A["S5_quality_compute"]:
            g = s["gen_gpu_seconds_per_selected_clip"]; qq = s["quality"]
            L.append("| %d | %d | %.1f / %.1f | %.2f | %.3f | %.3f | %.3f | %.4f |" % (s["N"], s["NFE_per_selected_clip"], g["k0_15"], g["k16_31"],
                     s["selection_gpu_seconds_per_selected_clip"], qq["m3"], qq["pq"], qq["ce"], qq["clap"]))
        L.append("")
    pe1 = j.get("PE1", {})
    if pe1:
        L += ["## PE1 — does M3 selection transfer to independent quality? (Bonferroni family %d, CI level %.4f)" % (pe1["family"], pe1["level"]), "",
              "| arm / metric | dq_32 | CI | verdict |", "|---|---|---|---|"]
        L += [("| %s | %.4f | [%.4f, %.4f] | %s |" % (k, v["dq32"], v["ci"][0], v["ci"][1], v["verdict"]))
              if isinstance(v, dict) else "| %s | %s | — | — |" % (k, v) for k, v in pe1["estimates"].items()]
    pe2 = j.get("PE2", {})
    if pe2:
        L += ["", "## PE2 — Best-of-32 on the base model vs the RL policy at N = 1: D = μ_32(A0) − μ_1(A1 uU) (family %d, CI level %.4f)" % (pe2["family"], pe2["level"]), "",
              "| metric / U | D | Bonferroni CI | 95% CI |", "|---|---|---|---|"]
        L += [("| %s | %.4f | [%.4f, %.4f] | [%.4f, %.4f] |" % (k, v["D"], v["ci"][0], v["ci"][1], v["ci95"][0], v["ci95"][1]))
              if isinstance(v, dict) else "| %s | %s | — | — |" % (k, v) for k, v in pe2["estimates"].items()]
        mn = pe2.get("matched_N")
        if isinstance(mn, dict) and mn:
            L += ["", "Matched-N contrasts μ_N(A1 uU) − μ_N(A0) (secondary): see `matched_N` in bon32_out.json."]
    L += ["", "Notes:", "- R_N is the selected-M3 gain in units of the within-prompt SD; the Gaussian prediction is E[max of N iid N(0,1)]. "
          "Observed R_N below the prediction means a lighter upper tail than Gaussian.",
          "- The k = 16..31 half was generated on a different GPU type than k = 0..15; H1 reports the shift, it is not an exclusion rule.",
          "- One training seed for the RL arms; CIs cover prompts and sampling, not training seeds."]
    open(os.path.join(outdir, "BON_RESULTS.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    with open(os.path.join(outdir, "bon_curves.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["arm", "N", "metric", "mu_N", "mu_lo", "mu_hi", "dq_N", "dq_lo", "dq_hi"])
        w.writerows(rows)
    slim = {k: v for k, v in j.items() if k not in ("H2_xhw",)}
    for A in slim.get("arms", {}).values():      # prompt ids -> counts
        if "H1_m3_ci_excludes_0" in A:
            A["H1_m3_ci_excludes_zero"] = A.pop("H1_m3_ci_excludes_0")
        A["excluded_prompts"] = len(A.get("excluded_prompts") or [])
        A["nonfinite_prompts_per_metric"] = {m: (len(v) if isinstance(v, list) else v)
                                             for m, v in (A.get("nonfinite_prompts_per_metric") or {}).items()}
    json.dump(slim, open(os.path.join(outdir, "bon32_out.json"), "w", encoding="utf-8"), indent=1)
    print("OK", outdir, "arms", arms)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
