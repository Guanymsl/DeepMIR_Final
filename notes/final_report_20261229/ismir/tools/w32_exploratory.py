"""Read the exploratory seeds 43 / 44 of the LAG and FOA pilots by the fixed rules R1-R5 of
expr4/phase3/docs/W29_PILOT_PREREG_AMENDMENT_2.md (section 3), and print the appendix table.
Written before any seed 43 / 44 gate existed. Usage: python tools/w32_exploratory.py [--tex]
"""
import json, sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "w29"
SEEDS = (42, 43, 44)
ARM = {"LAG": "A", "FOA": "B"}
CHECKS = ("fad", "kl_passt", "audiobox_cu", "audiobox_pc")


def load(x, s):
    g = json.loads((DATA / f"{'w29' if s == 42 else 'w32'}_gate_{x}_s{s}.json").read_text("utf8"))
    assert g["id"] == f"{'W29' if s == 42 else 'W32'}_GATE_{x}_s{s}" and g["seed"] == s and g["arm"] == ARM[x], g["id"]
    if not (g.get("statistics") or {}).get("point"):
        return {"stats": None, "pass": g["pass"], "reasons": g["reasons"]}
    st, c = g["statistics"], g["criteria"]
    p, lo, hi = st["point"], st["lower"], st["upper"]
    r1 = p["slope_c"] < 0 and p["improvement"] >= c["slope_improvement"] and lo["improvement"] > 0
    pr = st["primary"]
    assert r1 == (pr["control_darkens"] and pr["improvement_ge_30pct"] and pr["improvement_lower_gt_0"])
    assert (p["dm3_x"] >= c["dm3_min"]) == pr["dm3_x_ge_min"]
    assert st["noninf"] == {"fad": hi["d_fad"] <= c["fad_margin"], "kl_passt": hi["d_kl_passt"] <= c["kl_margin"],
                           "audiobox_cu": lo["d_cu"] >= -c["ab_margin"], "audiobox_pc": lo["d_pc"] >= -c["ab_margin"]}
    return {"stats": (p, lo, hi), "pass": g["pass"], "reasons": g["reasons"], "R1": r1, "R2": pr["dm3_x_ge_min"],
            "R3": p["d_fad"] < 0, "failed": [k for k in CHECKS if not st["noninf"][k]], "stops": st["stops"],
            "primary": st["primary_pass"], "disp": [k for k, v in st["h_disp"].items() if v["supported"]],
            "h_disp": st["h_disp_supported"], "flags": [k for k, v in st["flags"].items() if v],
            "n": g["n_shared_prompts"], "diversity": g["secondary"]["diversity_source"]}


def read(x):
    r = {s: load(x, s) for s in SEEDS}
    new = [r[s] for s in (43, 44)]
    rule = lambda k: all(v["stats"] is not None and v[k] for v in new)  # a gate without statistics counts as not met
    stat = [s for s in SEEDS if r[s]["stats"]]
    return r, {"R1": rule("R1"), "R2": rule("R2"), "R3": rule("R3"),
               "R4": {**{k: [s for s in stat if k in r[s]["failed"]] for k in CHECKS},
                      "stops": {s: r[s]["stops"] for s in stat if r[s]["stops"]}},
               "R5": {s: r[s]["disp"] for s in stat if r[s]["h_disp"]},
               "displacement_wording": [s for s in stat if r[s]["h_disp"] and r[s]["primary"]],
               "no_statistics": [s for s in SEEDS if s not in stat],
               "sentence": "consistent (name R4 and R5)" if rule("R1") and rule("R2") else "not consistent across seeds"}


ROWS = (("Control $\\Delta$M3 vs Base", "dm3_c", "+.2f", None), ("Control $\\Delta$centroid (Hz)", "dcent_c", "+.0f", None),
        ("$\\Delta$M3 vs Base ($\\geq 0.2$)", "dm3_x", "+.2f", None),
        ("$\\Delta$centroid vs Base (Hz)", "dcent_x", "+.0f", None),
        ("Darkening removed ($\\geq 0.30$)", "improvement", ".2f", None),
        ("Same, energy above 4\\,kHz (reported only)", "hf_improvement", ".2f", None),
        ("$\\Delta$FAD ($\\leq +1.0$)", "d_fad", "+.2f", ("fad", 1)), ("$\\Delta$KL-PaSST ($\\leq +0.05$)", "d_kl_passt", "+.3f", ("kl_passt", 1)),
        ("$\\Delta$Audiobox CU ($\\geq -0.10$)", "d_cu", "+.3f", ("audiobox_cu", 0)),
        ("$\\Delta$Audiobox PC ($\\geq -0.10$)", "d_pc", "+.3f", ("audiobox_pc", 0)),
        ("$\\Delta$CLAP (reported only)", "d_clap", "+.3f", None))
NAME = {"lufs": "loudness", "crest_db": "crest", "fade5": "fade", "div": "diversity"}


def cell(g, key, f, chk):
    if not g["stats"]:
        return "n/a"
    p, lo, hi = (d[key] for d in g["stats"])
    b = [f"{lo:{f}}", f"{hi:{f}}"]
    if chk and chk[0] in g["failed"]:
        b[chk[1]] = f"\\mathbf{{{b[chk[1]]}}}"
    return f"${p:{f}}$ $[{b[0]}, {b[1]}]$"


def table():
    out = ["\\begin{tabular}{lccc}", "\\toprule", " & s42 (preregistered) & s43 (exploratory) & s44 (exploratory)\\\\"]
    for x, title in (("LAG", "Lagrangian"), ("FOA", "Orthogonalized")):
        r, _ = read(x)
        out += ["\\midrule", f"\\multicolumn{{4}}{{l}}{{\\emph{{{title}}}}}\\\\"]
        out += [" & ".join([lab] + [cell(r[s], k, f, c) for s in SEEDS]) + "\\\\" for lab, k, f, c in ROWS]
        ratio = lambda g: "n/a" if not g["stats"] else (lambda v: f"\\textbf{{{v}}}" if "stop_centroid_overshoot" in g["stops"] else v)(f"{g['stats'][0]['cent_ratio_xb']:.2f}")
        disp = lambda g: "n/a" if not g["stats"] else ("supported (" + ", ".join(NAME[k] for k in g["disp"]) + ")" if g["h_disp"] else "not supported")
        out += [" & ".join(["Centroid / Base ($> 1.10$ stops)"] + [ratio(r[s]) for s in SEEDS]) + "\\\\",
                " & ".join(["Displacement per unit of M3"] + [disp(r[s]) for s in SEEDS]) + "\\\\",
                " & ".join(["Pilot gate"] + ["PASS" if r[s]["pass"] else "FAIL" for s in SEEDS]) + "\\\\"]
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"])


if __name__ == "__main__":
    if "--tex" in sys.argv:
        print(table())
    else:
        for x in ARM:
            r, v = read(x)
            print(x, json.dumps(v, indent=1))
            for s in SEEDS:
                print(" ", s, {k: w for k, w in r[s].items() if k != "stats"})
