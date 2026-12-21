"""B3 real-model gradient decomposition: s42 v2 vs the four Q4 cross-seed items (descriptive).

For each run / checkpoint / prompt: pooled reference-to-policy gradient ratio c*|g_ref|/|g_pol| and the relative change
of the real one-step AdamW displacement versus c=0 (|d_c - d_0| / |d_0|) at c=1e-4 and c=1 (replayed prompts only:
the first two of four per checkpoint, by design).
Pre-registered descriptive criteria (PHASE2_W25I_PREREG.md, B3): c=1e-4 ratio < .1% and displacement change < 1%;
c=1 displacement change > 10%.

Usage: python ext/analysis/p2_b3_xseed.py B3_DIR OUT.json   (B3_DIR holds <item>/checkpoint_step.json)
"""
import json
import statistics as st
import sys
from pathlib import Path

ITEMS = ["P2_B3_NFT_exact_s42_v2", "P2_B3_xseed_s43_weak", "P2_B3_xseed_s43_strong",
         "P2_B3_xseed_s44_weak", "P2_B3_xseed_s44_strong"]


def summarize(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    out = {"max_linearity_error": d.get("max_linearity_error"), "tolerance": d.get("tolerance"), "checkpoints": {}}
    for rnd, ck in d["checkpoints"].items():
        rows = {"ratio_c1e-4": [], "ratio_c1": [], "disp_c1e-4": [], "disp_c1": [], "cos_pooled": [], "cos_disp_c1": []}
        for p in ck["prompts"]:
            pol, ref = p["pooled"]["left_norm"], p["pooled"]["right_norm"]
            rows["ratio_c1e-4"].append(1e-4 * ref / pol)
            rows["ratio_c1"].append(ref / pol)
            rows["cos_pooled"].append(p["pooled"]["cosine"])
            reps = {r["coefficient"]: r for r in p["replays"]}
            if not reps:  # by design only the first two prompts per checkpoint are replayed
                continue
            zero = reps[0.0]["update_norm"]
            rows["disp_c1e-4"].append(reps[1e-4]["difference_norm_vs_zero"] / zero)
            rows["disp_c1"].append(reps[1.0]["difference_norm_vs_zero"] / zero)
            rows["cos_disp_c1"].append(reps[1.0]["vs_zero"]["cosine"])
        # round 0: current == reference, so g_ref = 0 and its cosine is undefined (None) -> summarized as None
        out["checkpoints"][rnd] = {k: ({"median": st.median(v), "min": min(v), "max": max(v)} if v else None)
                                   for k, v in ((k, [x for x in v if x is not None]) for k, v in rows.items())}
    return out


def main():
    root, dest = Path(sys.argv[1]), Path(sys.argv[2])
    rep = {i: summarize(root / i / "checkpoint_step.json") for i in ITEMS if (root / i / "checkpoint_step.json").is_file()}
    crit = {}
    for i, r in rep.items():
        cs = r["checkpoints"].values()
        late = [c for r_, c in r["checkpoints"].items() if r_ != "0"]  # round 0 has g_ref = 0 by construction
        crit[i] = {"c1e-4_ratio_lt_0.1pct": all(c["ratio_c1e-4"]["max"] < 1e-3 for c in cs),
                   "c1e-4_disp_lt_1pct": all(c["disp_c1e-4"]["max"] < .01 for c in cs),
                   "c1_disp_gt_10pct_r50_r200": all(c["disp_c1"]["min"] > .10 for c in late)}
    dest.write_text(json.dumps({"items": rep, "criteria": crit}, indent=1), encoding="utf-8")
    for i, r in rep.items():
        print(i, "lin_err %.4f" % r["max_linearity_error"], crit[i])
        for rnd, c in r["checkpoints"].items():
            g = lambda k, f="median": float("nan") if c[k] is None else c[k][f]
            print("  r%-3s ratio(1e-4) %.2e  disp(1e-4) %.4f  ratio(1) %.3f  disp(1) %.3f [%.3f,%.3f]  cos(g_pol,g_ref) %+.3f  cos(d1,d0) %+.3f" % (
                rnd, g("ratio_c1e-4"), g("disp_c1e-4", "max"), g("ratio_c1"), g("disp_c1"),
                g("disp_c1", "min"), g("disp_c1", "max"), g("cos_pooled"), g("cos_disp_c1")))


if __name__ == "__main__":
    main()
