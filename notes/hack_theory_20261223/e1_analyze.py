#!/usr/bin/env python3
"""E1 analysis: GPU_SPEC.md section 4 as amended by E1_E2B_AMENDMENT_1.md (noise-level-gated NFT against its control).
numpy only, CPU, read-only on the experiment folders.  Uses the helpers of g2_analyze.py (same folder).

    python e1_analyze.py <map.json> <out.json> [--root DIR] [--refs DIR] [--boot 2000] [--seed 20261223]

map.json (folders relative to --root / $EXPR4_ROOT):
    {"base": "ext/W29_EV_BASE",
     "control": {"run": "W29_CTL_s42",     "dir": "ext/W29_EV_CTL_s42"},
     "low":     {"run": "W33_E1_LOW_s42",  "dir": "ext/W33_EV_E1_LOW_s42"},
     "high":    {"run": "W33_E1_HIGH_s42", "dir": "ext/W33_EV_E1_HIGH_s42"},
     "notes": "..."}
    At least one of low / high.  Rows are selected by folder + model tag + k = 0; the tag of a round is ext:<run>:<round>
    (r050 .. r200), all read from "dir".  Optional in a group: "base" (its own Base arm) and "r050" .. "r200" (another
    folder for that round, or {"dir": .., "model": ..}).  control needs all four rounds, low / high need r200; their other
    rounds are read when they exist (case B below needs all of them).  Any other key is an error (also "root" / "refs": use the
    options).  Every arm must hold exactly the 100 D100 prompts; see check_map and check_arms for the identity checks.

Statistics (d = mean paired difference to the Base of the group; X = low or high at r200, C = control):
    slope ratio         R(X) = [dC(X) / dM3(X)] / [dC(C r200) / dM3(C r200)]                     (THEORY.md P4)
    matched-gain ratio  R'(X): both arms at the same dM3; the nodes of a trajectory are round 0 (Base), 50, 100, 150, 200;
        "lin" = linear between the two nodes, "up" / "lo" = the larger / smaller ratio of the linear and the power
        interpolation (envelope and fallback of G.sigma_rows).  The case is chosen for the point and for every resample:
        A  the control reaches dM3(X r200):   dC(X r200) / dC(control where its dM3 = dM3(X r200)).  Undefined: u0 dM3(X)
           <= 0, u1 match in the first segment (Base to r050), u3 no control darkening at the match.
        B  dM3(X r200) above every control node:   dC(X where its dM3 = dM3(C r200)) / dC(C r200); may be <= 0.  Undefined:
           u2 a round of X was not evaluated, b0 dM3(C r200) <= 0, b1 match in the first segment of X, b2 dC(C r200) >= 0.
    CIs: 95 % percentile, prompt-paired bootstrap, every arm recomputed on the same resampled prompts.
Testable:
    R   the CI of dM3(X) is above 0, of dM3(C r200) above 0, of dC(C r200) below 0; at most 5 % undefined resamples
    R'  the CI of dM3(X) is above 0; the point estimate is defined; the CI of the control darkening at the match (A: c_lin,
        B: dC(C r200); all resamples that have one) is below 0; at most 5 % undefined resamples (all codes together)
Labels (fixed before any E1 evaluation):
    low  (line 0.7)   R : CI upper < 0.7 SUPPORTED, CI lower > 0.7 FALSIFIED;  R': CI upper of "up" / CI lower of "lo"
    high (line 0.5)   R : CI lower > 0.5 SUPPORTED, CI upper < 0.5 FALSIFIED;  R': CI lower of "lo" / CI upper of "up"
    otherwise UNCERTAIN
Verdict: R untestable -> UNTESTABLE;  only R testable -> UNCERTAIN with basis "slope_ratio_only";  both testable -> the
    common label, or UNCERTAIN when the two labels differ (labels_agree false).
more_seeds_condition (seeds 43 / 44; needs a separate decision of the project owner): for low, R is testable with a point
    <= 0.7 AND R' is testable with a point of "up" <= 0.7.
Any error gives {"status": "ERROR", "reason": ...} and exit code 0; an output that cannot be written gives exit code 1.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

import g2_analyze as G

ROUNDS = (0, 50, 100, 150, 200)
RKEYS = ("r050", "r100", "r150", "r200")
LOW_LINE, HIGH_LINE, UNDEF_MAX, N_PROMPTS = 0.7, 0.5, 0.05, 100
GROUPS = {"control": ("CTL", RKEYS), "low": ("LOW", ("r200",)), "high": ("HIGH", ("r200",))}    # mark in the run name, rounds needed
OPTIONS = ("--root", "--refs", "--boot", "--seed")
UNDEF = ("u0", "u1", "u2", "u3", "b0", "b1", "b2")
MODES = {"A": "A: control at the gain of the gated arm", "B": "B: gated arm at the gain of the control"}
VERSION = "e1_analyze v2.3 (2026-12-24, amendment 1 with A9)"


# ------------------------------------------------------------------------------------------------ rules
def band(group, v):
    if v is None:
        return None
    if v < 0:
        return "<0 brighter than its Base"
    if group == "high":
        return ">=0.8 as predicted" if v >= 0.8 else "0.5-0.8" if v >= HIGH_LINE else "<0.5"
    return "<0.2 stronger than predicted" if v < 0.2 else "0.2-0.5 as predicted" if v < 0.5 else \
        "0.5-0.7 weaker than predicted" if v <= LOW_LINE else ">0.7"


def label(group, up, lo, testable):
    """up / lo: the upper / lower CI bound used for the claims "small" / "large"."""
    if not testable or up is None or lo is None:
        return "UNTESTABLE"
    if group == "low":
        return "SUPPORTED" if up < LOW_LINE else "FALSIFIED" if lo > LOW_LINE else "UNCERTAIN"
    return "SUPPORTED" if lo > HIGH_LINE else "FALSIFIED" if up < HIGH_LINE else "UNCERTAIN"


def combine(l_slope, l_matched):
    """-> verdict, basis, labels_agree (None unless both ratios are testable)."""
    if l_slope == "UNTESTABLE":
        return "UNTESTABLE", None, None
    if l_matched == "UNTESTABLE":
        return "UNCERTAIN", "slope_ratio_only", None
    agree = l_slope == l_matched
    return l_slope if agree else "UNCERTAIN", "slope_ratio_and_matched_gain", agree


def more_seeds(low):
    if not low:
        return False
    R, M = low["R_slope_ratio"], low["R_matched_gain"]
    return bool(R["testable"] and R["value"] <= LOW_LINE and M["testable"] and M["up"]["value"] <= LOW_LINE)


# ------------------------------------------------------------------------------------------------ statistics
def slope_ratio(x_pt, c_pt, x_bt, c_bt, conds):
    """R with its CI -> record, slope of X (point, resamples), slope of C (point, resamples)."""
    ok_b = (x_bt["m3"] > 0) & (c_bt["m3"] > 0) & (c_bt["cen"] < 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        sx, sc = np.divide(x_pt["cen"], x_pt["m3"]), np.divide(c_pt["cen"], c_pt["m3"])
        sx_b = np.where(x_bt["m3"] > 0, x_bt["cen"] / x_bt["m3"], np.nan)
        sc_b = np.where(c_bt["m3"] > 0, c_bt["cen"] / c_bt["m3"], np.nan)
        v, b = float(np.divide(sx, sc)), np.where(ok_b, sx_b / sc_b, np.nan)
    und = float(np.mean(~np.isfinite(b)))
    why = [k for k, good in conds.items() if not good] + (["more than 5 % undefined resamples"] if und > UNDEF_MAX else [])
    ok = not why and bool(np.isfinite(v))
    return {"value": v, "ci95": G.ci(b) if ok else [None, None], "testable": ok, "undefined_fraction": und,
            "why_untestable": why or None}, sx, sx_b, sc, sc_b


def matched_rows(y, c, yx, cx):
    """y, c [B, 5]: dM3, dC of the control nodes; yx, cx: the same for X (NaN in a round that was not evaluated).
    -> code (-1 defined, else the index in UNDEF), up, lo, lin, ctl (control darkening at the match), in_b, round (of the
    matched trajectory: the control in case A, X in case B)."""
    a = G.sigma_rows(y, c, yx[:, -1], cx[:, -1])
    out = {k: a[k] for k in ("code", "up", "lo", "lin")}
    out.update(ctl=a["c_lin"], in_b=a["code"] == 2, round=np.where(np.isfinite(a["c_lin"]), ROUNDS[-1] * a["cmp"]["lam"], np.nan))
    if np.isnan(yx).any():
        return out                                        # case B stays undefined (u2)
    yc, cc = y[:, -1], c[:, -1]
    b = G.sigma_rows(yx, cx, yc, cc)                      # dC(C r200) / c_X, the inverse of the ratio; code 3: c_X >= 0, linear only
    with np.errstate(divide="ignore", invalid="ignore"):
        lin = b["c_lin"] / cc
        up, lo = np.where(b["code"] == 3, lin, 1 / b["lo"]), np.where(b["code"] == 3, lin, 1 / b["up"])
    code = np.where(b["code"] == 0, 4, np.where(b["code"] == 1, 5, np.where(cc >= 0, 6, -1)))
    new = {"code": code, "up": up, "lo": lo, "lin": lin, "ctl": cc, "round": ROUNDS[-1] * b["cmp"]["lam"]}
    for k in new:
        out[k] = np.where(out["in_b"], np.where(code >= 0, np.nan, new[k]) if k in ("up", "lo", "lin", "round") else new[k], out[k])
    return out


def matched_ratio(g, y_pt, c_pt, y_bt, c_bt, x_pt, x_bt, x_gain_ok, missing):
    """R' of group g; x_pt, x_bt = (dM3, dC) at the nodes of X."""
    sp, sb = matched_rows(y_pt, c_pt, *x_pt), matched_rows(y_bt, c_bt, *x_bt)
    code, mode = int(sp["code"][0]), "B" if sp["in_b"][0] else "A"
    und = {u: float(np.mean(sb["code"] == i)) for i, u in enumerate(UNDEF)}
    und["total"] = float(np.mean(sb["code"] >= 0))
    c_ci = G.ci(sb["ctl"])                                # every resample that has one, also those with a value >= 0
    why = [] if x_gain_ok else ["gated arm dM3 CI includes 0"]
    if code >= 0:
        why.append("undefined point estimate: " + UNDEF[code])
    if not (c_ci[1] is not None and c_ci[1] < 0):
        why.append("matched control dC CI includes 0")
    if und["total"] > UNDEF_MAX:
        why.append("more than 5 % undefined resamples (" + ", ".join("%s %.3f" % (u, und[u]) for u in UNDEF) + ")")
    out = {"testable": not why, "why_untestable": why or None, "undefined_fraction": und, "point_code": UNDEF[code] if code >= 0 else "defined",
           "match_mode": MODES[mode], "mode_fraction": {"A": float(np.mean(~sb["in_b"])), "B": float(np.mean(sb["in_b"]))},
           "case_b_unavailable": "rounds of the gated arm not evaluated: " + ", ".join(missing) if missing and und["u2"] + (code == 2) > 0 else None}
    for k in ("up", "lo", "lin"):
        out[k] = {"value": float(sp[k][0]) if code < 0 else None, "ci95": G.ci(sb[k]) if not why else [None, None]}
    out["point_band"] = band(g, None if why else out["up" if g == "low" else "lo"]["value"])
    same = sb["in_b"] == sp["in_b"][0]                    # the round belongs to the control (A) or to X (B): never mixed
    out["matched_round"], out["matched_round_of"] = float(sp["round"][0]) if np.isfinite(sp["round"][0]) else None, "control" if mode == "A" else g
    out["matched_round_ci95"] = G.ci(sb["round"][same])
    out["matched_control_dC"] = {"value": float(sp["ctl"][0]), "ci95": c_ci}
    return out


def analyse(d_pt, d_bt):
    """d_pt[arm][m], d_bt[arm][m] (m in m3, cen): differences to Base; arms "C050".."C200", "low", "high" (r200),
    and "low050".."low150", "high050".."high150" where they were evaluated."""
    out = {"delta": {a: {m: {"value": d_pt[a][m], "ci95": G.ci(d_bt[a][m])} for m in ("m3", "cen")} for a in d_pt}}
    above = lambda a, m: bool(out["delta"][a][m]["ci95"][0] > 0)
    below = lambda a, m: bool(out["delta"][a][m]["ci95"][1] < 0)
    nodes, B = ["C%03d" % r for r in ROUNDS[1:]], len(d_bt["C200"]["m3"])
    line = lambda d, m, b, arms: np.column_stack([np.zeros(b)] + [np.atleast_1d(d[a][m]) if a in d else np.full(b, np.nan) for a in arms])
    both = lambda d, b, arms: (line(d, "m3", b, arms), line(d, "cen", b, arms))                         # round 0 = Base = 0
    (y_pt, c_pt), (y_bt, c_bt) = both(d_pt, 1, nodes), both(d_bt, B, nodes)
    out["control_trajectory"] = {"round": list(ROUNDS), "dM3": y_pt[0].tolist(), "dC": c_pt[0].tolist(),
                                 "dM3_monotone": bool(np.all(np.diff(y_pt[0]) > 0))}
    out["groups"] = {}
    for g in ("low", "high"):
        if g not in d_pt:
            continue
        gain_ok = above(g, "m3")
        conds = {"gated arm dM3 CI includes 0": gain_ok, "control dM3 CI includes 0": above("C200", "m3"),
                 "control dC CI includes 0": below("C200", "cen")}
        R, sx, sx_b, sc, sc_b = slope_ratio(d_pt[g], d_pt["C200"], d_bt[g], d_bt["C200"], conds)
        out["control_slope_hz_per_m3"] = {"value": float(sc), "ci95": G.ci(sc_b)}
        own = [g + a[1:] for a in nodes[:-1]]
        M = matched_ratio(g, y_pt, c_pt, y_bt, c_bt, both(d_pt, 1, own + [g]), both(d_bt, B, own + [g]), gain_ok,
                          ["r" + a[-3:] for a in own if a not in d_pt])
        l1 = label(g, R["ci95"][1], R["ci95"][0], R["testable"])
        l2 = label(g, M["up"]["ci95"][1], M["lo"]["ci95"][0], M["testable"])
        verdict, basis, agree = combine(l1, l2)
        reason = ("R untestable: " + "; ".join(R["why_untestable"] or ["no point estimate"]) if l1 == "UNTESTABLE" else
                  "R' untestable: " + "; ".join(M["why_untestable"] or []) if l2 == "UNTESTABLE" else
                  "R and R' have the same label" if agree else "R and R' have different labels")
        out["groups"][g] = {"slope_hz_per_m3": {"value": float(sx), "ci95": G.ci(sx_b)}, "R_slope_ratio": R, "R_matched_gain": M,
                            "label_R": l1, "label_R_matched": l2, "labels_agree": agree, "verdict": verdict, "basis": basis,
                            "verdict_reason": reason, "point_band": band(g, R["value"] if R["testable"] else None)}
    out["more_seeds_condition_met"] = more_seeds(out["groups"].get("low"))
    return out


# ------------------------------------------------------------------------------------------------ input
def check_map(mp):
    """Structure of the map -> {group: run name}; anything unexpected is an error."""
    if not isinstance(mp, dict):
        raise ValueError("the map is not a JSON object")
    extra = sorted(set(mp) - {"base", "notes", *GROUPS})
    if extra:
        raise ValueError(f"unknown keys in the map: {extra}")
    if "control" not in mp:
        raise ValueError("no control group")
    if "low" not in mp and "high" not in mp:
        raise ValueError("neither a low nor a high group")
    runs = {}
    for g, (mark, _) in GROUPS.items():
        if g not in mp:
            continue
        rec = mp[g]
        if not isinstance(rec, dict):
            raise ValueError(f"group {g}: not an object")
        extra = sorted(set(rec) - {"base", "run", "dir", *RKEYS})
        if extra:
            raise ValueError(f"group {g}: unknown keys {extra}")
        for k in ("run", "dir"):
            if not isinstance(rec.get(k), str) or not rec[k].strip():
                raise ValueError(f'group {g}: "{k}" is missing')
        name = rec["run"]
        if mark not in name.upper():
            raise ValueError(f"group {g}: the run name {name!r} does not contain {mark}")
        if name in runs.values():
            raise ValueError(f"group {g}: the run name {name!r} is used by two groups")
        if not rec.get("base", mp.get("base")):
            raise ValueError(f"group {g}: no Base arm")
        runs[g] = name
    return runs


def round_entries(root, rec, need):
    """{round: {"dir", "model"}} of a group: every needed or overridden round, and the others when "dir" holds their tag."""
    with open(G.locate(root, rec["dir"]) / "per_clip.csv", newline="", encoding="utf-8") as f:
        have = {r["model"] for r in csv.DictReader(f) if int(r["k"]) == 0}
    out = {}
    for r in RKEYS:
        tag, e = f"ext:{rec['run']}:{r}", rec.get(r)
        if e is not None:
            out[r] = {"model": tag, **({"dir": e} if isinstance(e, str) else e)}
        elif r in need or tag in have:
            out[r] = {"dir": rec["dir"], "model": tag}
    return out


def check_arms(arms, bases, runs):
    """arms[(group, round)], bases[group] as loaded: model tags and audio identity."""
    for g, b in bases.items():
        if b["model"] != "base":
            raise ValueError(f"{g}: the model tag of its Base is {b['model']!r}, not 'base'")
    for (g, r), a in arms.items():
        if runs[g] not in a["model"]:
            raise ValueError(f"{g}:{r}: the model tag {a['model']!r} does not contain the run name {runs[g]!r}")
        if not a["model"].endswith(":" + r):
            raise ValueError(f"{g}:{r}: the model tag {a['model']!r} does not end with :{r}")
    named = {**{f"{g}:{r}": a for (g, r), a in arms.items()}, **{f"{g}:base": b for g, b in bases.items()}}
    blank = [k for k, a in named.items() if not all(a["audio"])]
    if blank:
        raise ValueError(f"clips without audio sha256 in {blank}")
    keys, worst = [f"{g}:{r}" for g, r in arms], 0.0
    for i, u in enumerate(keys):
        for w in keys[i + 1:] + [u.split(":")[0] + ":base"]:                 # two Bases may be the same folder
            f = G.same_fraction(named[u], named[w])
            if f > G.SAME_AUDIO_MAX:
                raise ValueError(f"{u} and {w} have the same audio for {100 * f:.0f} % of the prompts")
            worst = max(worst, f)
    return {"arms": len(keys), "max_same_audio_fraction": worst}


def options(args):
    """G.options (unknown, repeated and valueless options are errors) with the option table of this script."""
    keep, G.OPTIONS = G.OPTIONS, OPTIONS
    try:
        return G.options(args)
    finally:
        G.OPTIONS = keep


# ------------------------------------------------------------------------------------------------ run
def run(map_path, B, seed, opt):
    mp = json.loads(Path(map_path).read_text(encoding="utf-8"))
    runs = check_map(mp)
    root = opt.get("root") or os.environ.get("EXPR4_ROOT") or None
    refd = G.locate(root, opt.get("refs") or G.DEFAULT_REFS)
    with open(refd / "data" / "test.csv", newline="", encoding="utf-8") as f:
        ref_ids = sorted(r["sample_id"] for r in csv.DictReader(f))
    n = len(ref_ids)
    if n != N_PROMPTS or len(set(ref_ids)) != n:
        raise ValueError(f"the reference must hold exactly {N_PROMPTS} different prompts, found {n} rows")
    arms, bases = {}, {}
    for g in runs:
        bases[g] = G.load_arm(root, mp[g].get("base", mp.get("base")))
        if bases[g]["prompts"] != ref_ids:
            raise ValueError(f"group {g}: the Base arm does not hold exactly the {N_PROMPTS} reference prompts")
        for r, entry in round_entries(root, mp[g], GROUPS[g][1]).items():
            arms[(g, r)] = G.load_arm(root, entry, ref_ids)
    audio = check_arms(arms, bases, runs)
    inputs = {k: {x: a[x] for x in ("dir", "model", "sha256")}
              for k, a in [(f"{g}:base", b) for g, b in bases.items()] + [(f"{g}:{r}", a) for (g, r), a in arms.items()]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (B, n))
    W = np.zeros((B, n))
    np.add.at(W, (np.repeat(np.arange(B), n), idx.ravel()), 1.0 / n)          # one set of resampled prompts for every arm
    d_pt, d_bt, traj = {}, {}, {}
    for (g, r), a in arms.items():
        d = {m: a[m] - bases[g][m] for m in ("m3", "cen")}
        pt, bt = {m: float(d[m].mean()) for m in d}, {m: W @ d[m] for m in d}
        name = "C" + r[1:] if g == "control" else g if r == "r200" else g + r[1:]
        d_pt[name], d_bt[name] = pt, bt
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = np.where(bt["m3"] > 0, bt["cen"] / bt["m3"], np.nan)
        traj[f"{g}:{r}"] = {**{m: {"value": pt[m], "ci95": G.ci(bt[m])} for m in pt},
                            "slope_hz_per_m3": {"value": pt["cen"] / pt["m3"] if pt["m3"] else None, "ci95": G.ci(slope)}}
    out = analyse(d_pt, d_bt)
    out["trajectory_descriptive"] = traj
    return dict(out, status="OK", reason="analysis complete", inputs=inputs, runs=runs, audio_check=audio, n_prompts=n)


def write_json(out, path):
    """Atomic: a temporary file next to the output, then os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(G.clean(out), indent=1, allow_nan=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.is_file():
            tmp.unlink()


def main(argv):
    t0 = time.time()
    if len(argv) < 3 or argv[1].startswith("--") or argv[2].startswith("--"):
        G.say(__doc__)
        return 2
    out_path = Path(argv[2])
    meta = {"version": VERSION, "argv": argv[1:], "numpy": np.__version__,
            "lines": {"low": LOW_LINE, "high": HIGH_LINE, "undefined_max": UNDEF_MAX, "same_audio_max": G.SAME_AUDIO_MAX,
                      "boot_min": G.BOOT_MIN}}
    try:
        meta["self_sha256"], meta["g2_analyze_sha256"] = G.sha256(__file__), G.sha256(G.__file__)
        val = options(argv[3:]).get
        B, seed = int(val("--boot", 2000)), int(val("--seed", 20261223))
        if B < G.BOOT_MIN:
            raise ValueError(f"--boot must be at least {G.BOOT_MIN}, got {B}")
        meta.update(bootstrap=B, seed=seed, map_sha256=G.sha256(argv[1]))
        out = run(argv[1], B, seed, {"root": val("--root"), "refs": val("--refs")})
    except Exception as e:  # noqa: BLE001
        out = {"status": "ERROR", "reason": f"analysis failed: {type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
    out["meta"] = dict(meta, seconds=round(time.time() - t0, 1))
    try:
        write_json(out, out_path)
    except Exception as e:  # noqa: BLE001
        print(ascii(f"could not write {out_path}: {type(e).__name__}: {e}"), file=sys.stderr)
        return 1
    G.say(json.dumps({"status": out["status"], "reason": out["reason"], "more_seeds_condition_met": out.get("more_seeds_condition_met")}))
    for g, r in (out.get("groups") or {}).items():
        R, M = r["R_slope_ratio"], r["R_matched_gain"]
        G.say("%-5s R %s %s (%s) | R' up %s %s lo %s %s (%s) case %s, round %s of %s | verdict %s (%s) | band %s" % (
            g, R["value"], R["ci95"], r["label_R"], M["up"]["value"], M["up"]["ci95"], M["lo"]["value"], M["lo"]["ci95"],
            r["label_R_matched"], M["match_mode"][0], M["matched_round"], M["matched_round_of"], r["verdict"], r["verdict_reason"], r["point_band"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
