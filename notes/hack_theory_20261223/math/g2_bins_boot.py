#!/usr/bin/env python3
"""POST-HOC (defined 2026-12-24, AFTER the G2 result was read): joint prompt-bootstrap intervals for the noise-level bins,
the dose line and the additivity defect of the G2 gate data.  Nothing computed here is a pre-registered test.

Reads exactly the per-clip files of the stamped G2 analysis through g2_analyze's own loader (resolve / load_arm); no FAD.
With --stamped RESULT.json every input folder, file hash and point estimate is checked against the stamped result.

First-order reading (theory.tex, Thm 4.1 / Prop 4.2 / Thm 5.1): if gate effects add up, differences of gate effects
estimate the attribution measure of the trained adapter:
    [0,.4] = low04      (.4,.6] = low06 - low04      (.6,.8] = low08 - low06      (.8,1] = full - low08
"slope" = centroid change per unit of reward gain inside a region; "relative" = divided by the full adapter's slope;
"contrast" = d_cen(region) - slope_full * d_m3(region): above zero means the region darkens LESS per unit of reward than
the adapter as a whole (well defined even when the region's reward gain is close to zero).
Prompts are resampled jointly for all conditions and all checkpoints (same indices), percentile intervals; a ratio whose
denominator is not positive in more than 5 % of the resamples is reported without an interval.

usage: python g2_bins_boot.py MAP.json OUT.json --root ROOT [--code DIR] [--stamped RESULT.json] [--boot 10000] [--seed 20261224]
       python g2_bins_boot.py --selftest
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

VERSION = "g2_bins_boot v1 (2026-12-24, post hoc)"
REGIONS = {  # name: (upper condition, lower condition or None, noise levels)
    "bin_00_04": ("low04", None, "[0,0.4]"),
    "bin_04_06": ("low06", "low04", "(0.4,0.6]"),
    "bin_06_08": ("low08", "low06", "(0.6,0.8]"),
    "bin_08_10": ("full", "low08", "(0.8,1]"),
    "band_04_08": ("low08", "low04", "(0.4,0.8]"),
    "low_00_06": ("low06", None, "[0,0.6]"),
    "low_00_08": ("low08", None, "[0,0.8]"),
    "high_06_10_by_difference": ("full", "low06", "(0.6,1] as full - low06"),
    "high_06_10_direct": ("high06", None, "(0.6,1] as the high06 gate itself"),
}
DOSES = (("scale0125", 0.125), ("scale025", 0.25), ("scale050", 0.5), ("scale075", 0.75), ("full", 1.0))
CONDS = ("scale0125", "scale025", "scale050", "scale075", "full", "low04", "low06", "low08", "high06")
UNDEF_MAX = 0.05


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]


def stat(pt, bt, ok=None):
    bt = np.asarray(bt, float)
    good = np.isfinite(bt) if ok is None else (np.isfinite(bt) & ok)
    und = float(1.0 - good.mean())
    val = None if pt is None or not np.isfinite(pt) else float(pt)
    return {"value": val, "ci95": ci(bt[good]) if und <= UNDEF_MAX else [None, None], "undefined_fraction": und}


def div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b != 0, a / np.where(b != 0, b, 1.0), np.nan)


def checkpoint(D, W):
    """D[cond][m] = per-prompt differences to Base ([n]) for m in m3, cen; W [B, n] resample weights.
    -> (report, replicate arrays used for the pooled summary)."""
    pt = {x: {m: float(np.mean(D[x][m])) for m in ("m3", "cen")} for x in CONDS}
    bt = {x: {m: W @ np.asarray(D[x][m], float) for m in ("m3", "cen")} for x in CONDS}
    fm, fc, fmb, fcb = pt["full"]["m3"], pt["full"]["cen"], bt["full"]["m3"], bt["full"]["cen"]
    full_ok = fmb > 0
    s_full, s_full_b = fc / fm, div(fcb, fmb)
    out = {"full": {"d_m3": stat(fm, fmb), "d_cen": stat(fc, fcb), "slope_hz_per_unit": stat(s_full, s_full_b, full_ok)},
           "regions": {}, "dose": {}}
    rep = {}
    for name, (hi, lo, txt) in REGIONS.items():
        m_pt = pt[hi]["m3"] - (pt[lo]["m3"] if lo else 0.0)
        c_pt = pt[hi]["cen"] - (pt[lo]["cen"] if lo else 0.0)
        m_bt = bt[hi]["m3"] - (bt[lo]["m3"] if lo else 0.0)
        c_bt = bt[hi]["cen"] - (bt[lo]["cen"] if lo else 0.0)
        pos = (m_bt > 0) & full_ok
        slope_b, rel_b = div(c_bt, m_bt), div(div(c_bt, m_bt), s_full_b)
        con_b = c_bt - s_full_b * m_bt
        out["regions"][name] = {
            "noise_levels": txt,
            "d_m3": stat(m_pt, m_bt), "d_cen": stat(c_pt, c_bt),
            "share_m3": stat(m_pt / fm, div(m_bt, fmb), full_ok),
            "share_cen": stat(c_pt / fc, div(c_bt, fcb), fcb != 0),
            "slope_hz_per_unit": stat(c_pt / m_pt if m_pt > 0 else None, slope_b, pos),
            "slope_relative_to_full": stat(c_pt / m_pt / s_full if m_pt > 0 else None, rel_b, pos),
            "contrast_hz": dict(stat(c_pt - s_full * m_pt, con_b, full_ok),
                                fraction_of_resamples_above_zero=float(np.mean(con_b[full_ok] > 0))),
        }
        rep[name] = {"rel": np.where(pos, rel_b, np.nan), "share_m3": div(m_bt, fmb), "share_cen": div(c_bt, fcb),
                     "contrast": con_b,
                     "pt": (c_pt / m_pt / s_full if m_pt > 0 else np.nan, m_pt / fm, c_pt / fc, c_pt - s_full * m_pt)}
    for x, lam in DOSES:
        m_pt, c_pt, m_bt, c_bt = pt[x]["m3"], pt[x]["cen"], bt[x]["m3"], bt[x]["cen"]
        pos = (m_bt > 0) & full_ok
        out["dose"][x] = {
            "lambda": lam, "d_m3": stat(m_pt, m_bt), "d_cen": stat(c_pt, c_bt),
            "fraction_of_full_m3": stat(m_pt / fm, div(m_bt, fmb), full_ok),
            "fraction_of_full_cen": stat(c_pt / fc, div(c_bt, fcb), fcb != 0),
            "slope_hz_per_unit": stat(c_pt / m_pt if m_pt > 0 else None, div(c_bt, m_bt), pos),
            "slope_relative_to_full": stat(c_pt / m_pt / s_full if m_pt > 0 else None, div(div(c_bt, m_bt), s_full_b), pos),
        }
    h_m, h_c = pt["scale050"]["m3"] / fm - 0.5, pt["scale050"]["cen"] / fc - 0.5
    out["nonlinearity"] = {  # zero for a linear dose response; -h/(8 (c + h/2)) for Psi = c*lam + h*lam^2/2
        "m3_half_dose_fraction_minus_half": stat(h_m, div(bt["scale050"]["m3"], fmb) - 0.5, full_ok),
        "cen_half_dose_fraction_minus_half": stat(h_c, div(bt["scale050"]["cen"], fcb) - 0.5, fcb != 0),
    }
    am = pt["low06"]["m3"] + pt["high06"]["m3"] - fm
    ac = pt["low06"]["cen"] + pt["high06"]["cen"] - fc
    amb = bt["low06"]["m3"] + bt["high06"]["m3"] - fmb
    acb = bt["low06"]["cen"] + bt["high06"]["cen"] - fcb
    out["additivity_low06_plus_high06_minus_full"] = {
        "m3": stat(am, amb), "cen": stat(ac, acb),
        "m3_relative_to_full": stat(am / fm, div(amb, fmb), full_ok), "cen_relative_to_full": stat(ac / fc, div(acb, fcb), fcb != 0),
    }
    return out, rep


def pooled(reps):
    """Mean over checkpoints, resample by resample (the resamples are the same prompts in every checkpoint)."""
    out = {}
    for name in REGIONS:
        row = {}
        for j, key in enumerate(("rel", "share_m3", "share_cen", "contrast")):
            b = np.mean([r[name][key] for r in reps], axis=0)          # nan if any checkpoint is undefined
            p = float(np.mean([r[name]["pt"][j] for r in reps]))
            row[{"rel": "slope_relative_to_full", "contrast": "contrast_hz"}.get(key, key)] = stat(p, b)
        row["contrast_hz"]["fraction_of_resamples_above_zero"] = float(np.mean(np.mean([r[name]["contrast"] for r in reps], axis=0) > 0))
        out[name] = row
    return out


def weights(n, B, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (B, n))
    W = np.zeros((B, n))
    np.add.at(W, (np.repeat(np.arange(B), n), idx.ravel()), 1.0 / n)
    return W


def analyse(data, B, seed):
    n = len(next(iter(next(iter(data.values())).values()))["m3"])
    W = weights(n, B, seed)
    res, reps = {}, []
    for name, D in data.items():
        res[name], rep = checkpoint(D, W)
        reps.append(rep)
    return {"checkpoints": res, "mean_over_checkpoints": pooled(reps), "n_prompts": n}


def load(map_path, root, code, stamped):
    sys.path.insert(0, str(code))
    import g2_analyze as g
    mp = json.loads(Path(map_path).read_text(encoding="utf-8"))
    root, _, _, table = g.resolve(mp, {"root": root, "e1_control": "ctl_s42"})
    st = json.loads(Path(stamped).read_text(encoding="utf-8")) if stamped else None
    data, prompts, worst = {}, None, 0.0
    for name, rec in table.items():
        def arm(x, p=None):
            a = g.load_arm(root, rec["arms"][x], p, rec["sha256"].get(x))
            if st is not None:
                want = st["inputs"][f"{name}:{x}"]
                if want["sha256"] != a["sha256"] or want["dir"] != a["dir"] or want["model"] != a["model"]:
                    raise ValueError(f"{name}:{x}: not the input of the stamped result")
            return a
        base = arm("base")
        if prompts is None:
            prompts = base["prompts"]
        elif prompts != base["prompts"]:
            raise ValueError("the prompt lists of the checkpoints differ")
        D = {}
        for x in CONDS:
            a = arm(x, base["prompts"])
            D[x] = {"m3": a["m3"] - base["m3"], "cen": a["cen"] - base["cen"]}
            if st is not None:
                for m in ("m3", "cen"):
                    worst = max(worst, abs(float(D[x][m].mean()) - st["checkpoints"][name]["delta"][x][m]["value"]))
        data[name] = D
    if st is not None and worst > 1e-6:
        raise ValueError(f"point estimates differ from the stamped result by up to {worst}")
    return data, {"g2_analyze": g.VERSION, "max_abs_difference_to_stamped_point_estimates": worst if st is not None else None,
                  "stamped_inputs_verified": st is not None}


def selftest():
    rng = np.random.default_rng(1)
    n = 4000
    m_true = np.array([0.03, 0.07, 0.25, 0.65])
    s_true = np.array([-700.0, -500.0, -450.0, -830.0])             # local slopes (Hz per unit)
    c_true = m_true * s_true
    noise = lambda sd: rng.normal(0, sd, n)
    bins_m = [m + noise(0.05) for m in m_true]                        # additive by construction
    bins_c = [c + noise(20.0) for c in c_true]
    cum = lambda v, k: sum(v[:k])
    D = {"low04": {"m3": cum(bins_m, 1), "cen": cum(bins_c, 1)}, "low06": {"m3": cum(bins_m, 2), "cen": cum(bins_c, 2)},
         "low08": {"m3": cum(bins_m, 3), "cen": cum(bins_c, 3)}, "full": {"m3": cum(bins_m, 4), "cen": cum(bins_c, 4)},
         "high06": {"m3": bins_m[2] + bins_m[3], "cen": bins_c[2] + bins_c[3]}}
    for x, lam in DOSES[:-1]:
        D[x] = {"m3": lam * D["full"]["m3"], "cen": lam * D["full"]["cen"]}
    r = analyse({"a": D, "b": D}, 2000, 7)
    a = r["checkpoints"]["a"]
    full_slope = c_true.sum() / m_true.sum()
    ok = True

    def chk(name, cond):
        nonlocal ok
        print(("OK   " if cond else "FAIL ") + name)
        ok = ok and bool(cond)

    names = ["bin_00_04", "bin_04_06", "bin_06_08", "bin_08_10"]
    for k, nm in enumerate(names):
        g = a["regions"][nm]
        chk(f"{nm} share_m3 {g['share_m3']['value']:.4f} ~ {m_true[k]:.2f}", abs(g["share_m3"]["value"] - m_true[k]) < 0.01)
        lo, hi = g["slope_relative_to_full"]["ci95"]
        chk(f"{nm} relative slope interval [{lo:.3f},{hi:.3f}] holds {s_true[k] / full_slope:.3f}", lo <= s_true[k] / full_slope <= hi)
        lo, hi = g["contrast_hz"]["ci95"]
        want = c_true[k] - full_slope * m_true[k]
        chk(f"{nm} contrast interval [{lo:.2f},{hi:.2f}] holds {want:.2f}", lo <= want <= hi)
    b = a["regions"]["band_04_08"]
    want = (c_true[1] + c_true[2]) / (m_true[1] + m_true[2]) / full_slope
    chk("band (.4,.8] relative slope", abs(b["slope_relative_to_full"]["value"] - want) < 0.02)
    d1, d2 = a["regions"]["high_06_10_by_difference"], a["regions"]["high_06_10_direct"]
    chk("high06: difference and direct agree on additive data", abs(d1["d_m3"]["value"] - d2["d_m3"]["value"]) < 1e-9)
    add = a["additivity_low06_plus_high06_minus_full"]
    chk("additivity defect is zero on additive data", abs(add["m3"]["value"]) < 1e-9 and abs(add["cen"]["value"]) < 1e-6)
    chk("dose line: half dose fraction minus half is zero", abs(a["nonlinearity"]["m3_half_dose_fraction_minus_half"]["value"]) < 1e-9)
    chk("dose line: relative slope is one", all(abs(a["dose"][x]["slope_relative_to_full"]["value"] - 1) < 1e-9 for x, _ in DOSES))
    p = r["mean_over_checkpoints"]["bin_06_08"]["slope_relative_to_full"]["value"]
    chk("pooled value of two identical checkpoints equals the checkpoint value", abs(p - a["regions"]["bin_06_08"]["slope_relative_to_full"]["value"]) < 1e-12)
    # a quadratic dose response Psi = c*lam + h*lam^2/2 gives the documented nonlinearity index
    c0, h0 = 1.0, -0.6
    D2 = {x: dict(v) for x, v in D.items()}
    for x, lam in DOSES:
        D2[x] = {"m3": np.full(n, c0 * lam + h0 * lam * lam / 2), "cen": D[x]["cen"]}
    a2 = analyse({"a": D2}, 200, 3)["checkpoints"]["a"]
    chk("nonlinearity index of a quadratic dose response", abs(a2["nonlinearity"]["m3_half_dose_fraction_minus_half"]["value"]
                                                              - (-h0 / (8 * (c0 + h0 / 2)))) < 1e-9)
    # a region without reward gain has no slope interval
    D3 = {x: dict(v) for x, v in D.items()}
    D3["low04"] = {"m3": rng.normal(0, 0.05, n), "cen": D["low04"]["cen"]}
    a3 = analyse({"a": D3}, 500, 3)["checkpoints"]["a"]
    chk("no interval for a slope whose denominator changes sign", a3["regions"]["bin_00_04"]["slope_relative_to_full"]["ci95"] == [None, None])
    print("SELFTEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main():
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    ap = argparse.ArgumentParser()
    ap.add_argument("map")
    ap.add_argument("out")
    ap.add_argument("--root", required=True)
    ap.add_argument("--code", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--stamped")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261224)
    a = ap.parse_args()
    data, meta = load(a.map, a.root, a.code, a.stamped)
    res = analyse(data, a.boot, a.seed)
    res["meta"] = dict(meta, version=VERSION, status="POST HOC: defined after the G2 result was read; no pre-registered test",
                       bootstrap=a.boot, seed=a.seed, argv=sys.argv[1:], numpy=np.__version__)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    for name, r in res["checkpoints"].items():
        print(name, "full slope", round(r["full"]["slope_hz_per_unit"]["value"], 1), r["full"]["slope_hz_per_unit"]["ci95"])
        for nm, g in r["regions"].items():
            print("  %-26s share_m3 %6.3f %s  rel_slope %s %s  contrast %8.1f %s  P(>0) %.3f" % (
                nm, g["share_m3"]["value"], np.round(g["share_m3"]["ci95"], 3).tolist(),
                None if g["slope_relative_to_full"]["value"] is None else round(g["slope_relative_to_full"]["value"], 3),
                [None if v is None else round(v, 3) for v in g["slope_relative_to_full"]["ci95"]],
                g["contrast_hz"]["value"], np.round(g["contrast_hz"]["ci95"], 1).tolist(),
                g["contrast_hz"]["fraction_of_resamples_above_zero"]))
    print("mean over checkpoints")
    for nm, g in res["mean_over_checkpoints"].items():
        print("  %-26s rel_slope %s %s  contrast %8.1f %s  P(>0) %.3f" % (
            nm, None if g["slope_relative_to_full"]["value"] is None else round(g["slope_relative_to_full"]["value"], 3),
            [None if v is None else round(v, 3) for v in g["slope_relative_to_full"]["ci95"]],
            g["contrast_hz"]["value"], np.round(g["contrast_hz"]["ci95"], 1).tolist(),
            g["contrast_hz"]["fraction_of_resamples_above_zero"]))


if __name__ == "__main__":
    main()
