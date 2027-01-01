"""RD1, step 2: labels and allowed sentences.  Rules: RD1_REWARD_DECOMPOSITION_PREREG.md
python rd1_analyze.py TABLES OUT.json      TABLES: the folder written by rd1_extract.py.  One run only: refuses if OUT.json or TABLES/RD1_ANALYSIS_DONE.json exists.
Order: the stamps of the package, the folder of OUT.json, every input, every run's config and every logged reward and advantage are checked first.  The marker of the one run is
written when all labels are computed and the result is on the disk; a stop or a crash before that prints no result and does not use up the run."""
import csv, json, os, sys
from pathlib import Path
import numpy as np
import rd1_rules as Q
import band_reward as B
from rd1_make_constants import TOP, INPUTS, sha, load, write
from rd1_extract import LOG, RUNS, SEEDS, HEAD, need, stamped
from eq1_extract import LEV
from eq1_analyze import cen, corr, draws, interval
K, R = Q.K, Q.R
NULLS = ("NO_DRIFT_IN_MARGIN", "NOT_AMPLIFIED")                      # labels that a run which learned nothing could also give
SLOPE = "the low-minus-high slope of the spectrum"
SCOPE = "In this recipe, after 125 updates on the development prompts, relative to Base: "
IF_BC = " This reading holds only if the measured band slopes of M3 are not too large by a factor of about {f}, and if one unit of standardised reward moves arms A, B and C by the same step to within a factor of about two."
IF_GAB = " This reading holds only if one unit of standardised reward moves arms A and B by about the same step; a step of B below about 0.8 of that of A can produce it without any difference between the two parts."
IF_W = " This is a first-order reading: a drift common to all training, or a covariance that grows during training, could give the same ratio."
IF_PATH = {"BELOW_PATH": "the measured band slopes of M3 are not too large by a factor of about 1.11 or more, which the sampling error of these slopes alone violates in about 17 % of cases", "DARKENS": "the measured band slopes of M3 are not too small by a factor of about 1.3 or more"}
WHY = {"COLLAPSED": "a run collapsed", "OUT_OF_RANGE": "the gain of a run in its own reward passed the limit"}
PROBE = "for a band reward whose covariance-predicted drift is orthogonal to the M3 drift, the response inside the two leading directions of Base variation is "
T_IS = "the joint drift of arms B and C, in units of the drift of arm A, is "
ONE = {("GAB", "RAISED_MORE"): "trained on alone, the linear band preference of M3 rises by more than {g} times as many pool standard deviations as the rest of M3 does when that is trained on alone." + IF_GAB,
       ("A", "DARKENS"): "training on the linear band preference of M3 alone darkens the audio.",
       ("A", "BRIGHTENS"): "training on the linear band preference of M3 alone brightens the audio, against every picture written down before the runs.",
       ("A", "NO_DRIFT_IN_MARGIN"): "training on the linear band preference of M3 alone moves " + SLOPE + " by less than {bm} dB, against every picture written down before the runs.",
       ("B", "DARKENS"): "M3 minus its measured band slopes still darkens the audio, by more than any shuffled-reward run; the three pictures without a direct darkening effect of the rest of M3 do not predict this. It speaks against a weaker response to the rest of M3 only if " + IF_PATH["DARKENS"] + ".",
       ("B", "BRIGHTENS"): "M3 minus its measured band slopes brightens the audio; this alone does not separate covariance-driven drift from a weaker response to the rest of M3.",
       ("B", "NO_DRIFT_IN_MARGIN"): "M3 minus its measured band slopes moves " + SLOPE + " by less than {bm} dB.",
       ("BC", "ABOVE_COVARIANCE"): T_IS + "larger than a drift driven by the Base covariance with the reward predicts, with or without amplification of the two leading directions." + IF_BC.format(f="1.8 or more"),
       ("BC", "BETWEEN"): T_IS + "larger than a drift driven by the Base covariance with the reward predicts, and far smaller than the picture with a separate darkening effect of the rest of M3 predicts." + IF_BC.format(f="1.8 or more"),
       ("BC", "BELOW_PATH"): T_IS + "smaller than predicted if the rest of M3 acted with a quarter of the strength of the band preference, a reference ratio of .253 (fits to the finished M3 runs give -.11 to .41 depending on the fit)." + IF_BC.format(f="1.11 or more, which the sampling error of these slopes alone violates in about 17 % of cases"),
       ("W", "SHELF_AMPLIFIED"): PROBE + "more than {k} times as strong, relative to the Base covariance, as outside them." + IF_W,
       ("W", "NOT_AMPLIFIED"): PROBE + "less than {k} times as strong, relative to the Base covariance, as outside them." + IF_W,
       ("W", "SHELF_REDUCED"): PROBE + "weaker, by a factor of more than {k}, than outside them; no picture written down before the runs predicts this." + IF_W}
LONG = {"SEL": "drift proportional to the Base covariance with the reward", "SHELF": "drift proportional to the Base covariance with the reward, with the two leading directions amplified", "PATH": "a response to the rest of M3 with the reference ratio, a quarter of the strength of the response to the band preference", "MECH": "a separate darkening effect of the rest of M3"}


def overall(L):
    """one sentence on the four pictures, never 'shown'"""
    l = Q.left(L); cond = [IF_PATH[L[a]] for a in ("B", "BC") if L.get(a) in IF_PATH]; out = [p for p in Q.PICTURES if p not in l]
    if not out: return "+".join(l), "the five labels speak against none of the four pictures."
    return "+".join(l) or "NONE", "the labels speak against: " + "; ".join(LONG[p] for p in out) + ". " + ("Not spoken against: " + "; ".join(LONG[p] for p in l) + ". This is not evidence that one of these is the mechanism." if l else "No picture written down before the runs survives.") + " This assumes first-order drift with one common step." + (" What speaks against the picture with the reference ratio holds only if " + " and ".join(cond) + "." if cond else "") + (" What the gain comparison speaks against holds only if arms A and B make about the same step." if L.get("GAB") == "RAISED_MORE" else "")


def measured_c(rows):
    """covariance-driven drift in slope that the logged clips of arm C predict (375 groups of 4): (prediction, its standard error), dB at the M3 step size"""
    x = []
    for it in sorted({r["item"] for r in rows}):
        R_ = sorted((r for r in rows if r["item"] == it), key=lambda r: (int(float(r["round"])), int(float(r["clip"])))); L = np.array([[float(r[c]) for c in LEV] for r in R_]).reshape(-1, 4, 16); a = np.array([float(r["reward_used"]) for r in R_]).reshape(-1, 4)
        a = a - a.mean(1, keepdims=True); a = a / (a.std(1, keepdims=True) + 1e-12); x += list(((L - L.mean(1, keepdims=True)) @ Q.VC * a).mean(1))
    x = np.array(x) * K["slopes"]["step_on_group_differential"]; return float(x.mean()), float(x.std(ddof=1) / len(x) ** .5)


Z_FORM = {"std_plus_epsilon": lambda s, e: s + e, "max_std_epsilon": lambda s, e: np.maximum(s, e), "sqrt_var_plus_epsilon": lambda s, e: np.sqrt(s ** 2 + e)}


def check_run(item, cfg, run, rows, ref):
    """stops on a wrong reward; returns the deviations that are only reported"""
    a, s = item[3], int(item[-2:]); al, w = K["arms"][a]["alpha"], np.array(K["arms"][a]["w"]); x = (cfg or {}).get("band_reward") or {}; z = (run or {}).get("standardisation") or {}
    if not cfg: raise SystemExit(f"{item}: no config recorded")
    if cfg.get("seed") != s: raise SystemExit(f"{item}: the config has another seed")
    if z.get("formula") not in Z_FORM or z.get("ddof") not in (0, 1) or not isinstance(z.get("epsilon"), (int, float)) or not 0 <= z["epsilon"] < .1: raise SystemExit(f"{item}: the run did not record how it standardised the rewards")
    if x.get("alpha") != al or np.shape(x.get("w")) != (16,) or np.abs(np.array(x["w"]) - w).max() > 1e-12: raise SystemExit(f"{item}: alpha or the weights differ from rd1_constants.json")
    T = {c: np.array([float(r[c]) for r in rows]) for c in LOG if c != "prompt_id"}; n, k = T["round"].astype(int), T["clip"].astype(int)
    if len(rows) != 500 or set(zip(T["round"].tolist(), T["clip"].tolist())) != {(i, j) for i in range(1, 126) for j in range(4)} or any(len({r["prompt_id"] for r, q in zip(rows, n) if q == i}) != 1 for i in range(1, 126)): raise SystemExit(f"{item}: the log is not rounds 1 to 125 with clips 0 to 3 of one prompt")
    L = np.array([T[c] for c in LEV]).T; want = B.combine(T["m3"], L, al, w); size = 1 + np.abs(T["m3"]) + np.abs(L) @ np.abs(w)
    if not np.isfinite(T["reward_used"]).all() or (np.abs(T["reward_used"] - want) > 1e-6 * size).any(): raise SystemExit(f"{item}: a logged reward is not alpha*m3 + w.L of its row")
    o = np.lexsort((k, n)); r, adv = T["reward_used"][o].reshape(-1, 4), T["advantage"][o].reshape(-1, 4); q = r - r.mean(1, keepdims=True); den = Z_FORM[z["formula"]](r.std(1, ddof=z["ddof"], keepdims=True), z["epsilon"]) + 1e-300
    if not (np.abs(adv - q / den) <= 1e-5 + 4e-6 * size[o].reshape(-1, 4).max(1, keepdims=True) / den).all(): raise SystemExit(f"{item}: the advantages are not the rewards standardised within their 4 clips by the recorded formula")
    dev = []; bad = int((~(np.abs(T["peak"] - B.PEAK) <= 1e-4)).sum())      # not a number counts as a failed check
    if bad: dev.append(f"{item}: {bad} of 500 training clips did not arrive at peak 0.8913, or their peak is not a number (the band levels are of the normalised clip, M3 is of the clip as it arrived)")
    first = T["m3"][o][:4]
    if len(ref) != 4: dev.append(f"{item}: the raw M3 of round 1 could not be compared, because the log of the finished M3 run was not available")
    elif not np.abs(np.sort(first) - np.sort(ref)).max() <= .05: dev.append(f"{item}: the raw M3 of round 1 differs from that of the finished M3 run with the same seed")
    return dev


def flagged(r):
    f = R["flag"]; v = np.array([float("nan" if r[c] in ("", None) else r[c]) for c in ("m3", "bw30_hz", "rms")])
    return str(r["silent"]).lower() in ("1", "1.0", "true") or not np.isfinite(v).all() or v[1] < f["bw30_below_hz"] or v[2] < f["rms_below"] or v[2] > f["rms_above"]


def run_labels(Z, base, keep, W):
    """Z {arm: [3, 100, 16]}; keep {arm: [100] bool}"""
    p, b = {}, {}
    for a, z in Z.items():
        k = keep[a]; d = cen(z - base)[:, k]; w = W[:, k] / W[:, k].sum(1, keepdims=True); p[a] = d.mean(1); b[a] = np.array([w @ x for x in d])
    return Q.labels(p, b)


def over(d, W, k=True):
    """d [seed, 100]: interval of the mean over the prompts that are finite in all three runs (and in k); None if fewer than 50 are"""
    k = k & np.isfinite(d).all(0)
    if k.sum() < 50: return None
    w = W[:, k] / W[:, k].sum(1, keepdims=True); return interval(d[:, k].mean(1), (w @ d[:, k].T).T)


worst = lambda X: next((w for w in WHY if w in [x["stopped"] for x in X]), None)


def decide(l, without, stop, learned, n, always=False):
    """label after the collapse, range, flag and learning rules.  learned: the runs raised their own reward (asked of a small drift; always asked of BC,
    because arms B and C that learn nothing would give T = 0, which lies above the covariance prediction; the GAB label contains its own gate)"""
    if stop: return "UNRESOLVED", WHY[stop]
    if l != without: return "UNRESOLVED", "the label depends on flagged clips"
    if l == "NOT_LEARNED": return l, "arm A or arm B did not raise its own reward, so nothing is compared"
    if (always or l in NULLS) and not learned: return "UNRESOLVED", "the runs did not raise their own reward"
    if l in NULLS and n == 50: return "UNRESOLVED", "a small drift cannot be claimed at update 50"
    return l, ""


def moved(disp, n):
    """adapter displacement D of every run at update n and the ratios to arm A per seed; None = not available.  Description: nothing reads it back"""
    D = {it: (disp.get(it) or {}).get(str(n)) for it in RUNS}; r = lambda a, s: None if None in (x := (D[f"RD_{a}_s{s}"], D[f"RD_A_s{s}"])) else x[0] / x[1]
    return {"runs": D, "ratio_to_A": {f"{a}/A": {f"s{s}": r(a, s) for s in SEEDS} for a in "BCW"}}


show = lambda x: " ".join(f"{k} {'not available' if v is None else format(v, '.3g')}" for k, v in x.items())


def check_base(rows, levels=True):
    """stops unless the 100 Base rows are those of the finished EQ1 table: prompts, M3, band levels (not if levels is False).  Also run by rd1_extract.py --finished, before the runs"""
    num = lambda r, c: float("nan" if r[c] in ("", None) else r[c]); T = {r["prompt_id"]: r for r in rows}; old = load()[4]["base"]
    if len(T) != len(rows) or set(T) != set(K["prompts"]): raise SystemExit("the Base prompts are not the 100 of the finished table")
    for p in K["prompts"]: flagged(T[p]); [num(T[p], c) for c in ("clap", "centroid_hz")]      # columns that the analysis reads as numbers
    if levels and not np.abs(np.array([[num(T[p], c) for c in LEV] for p in K["prompts"]]) - old[:, :16]).max() <= 1e-4: raise SystemExit("the Base levels are not those of the finished table")
    if not np.abs(np.array([num(T[p], "m3") for p in K["prompts"]]) - old[:, 16]).max() <= 1e-4: raise SystemExit("the Base M3 values are not those of the finished table")


def analyze(clips, meta, train):
    dev = [*meta.get("notes", []), *(f"renamed item: {a} = {b}" for a, b in meta.get("renamed", {}).items())]; go = {it: r["continued_from"] for it, r in meta["run"].items() if r.get("continued_from")}
    for it in RUNS:
        if it not in meta["skipped"]: dev += check_run(it, meta["config"].get(it), meta["run"].get(it), [r for r in train if r["item"] == it], meta["m3_round1_finished_run"].get(it[-2:], []))
    if len({json.dumps(r["standardisation"], sort_keys=True) for r in meta["run"].values()}) > 1: raise SystemExit("the runs did not all standardise the rewards in the same way")
    P = K["prompts"]; T = {(r["arm"], int(r["seed"]), int(r["update"]), r["prompt_id"]): r for r in clips}; g = lambda a, s, n, cols: np.array([[float("nan" if T[a, s, n, p][c] in ("", None) else T[a, s, n, p][c]) for c in cols] for p in P])
    has = lambda a, n: all((a, s, n, p) in T for s in SEEDS for p in P)
    if not all(np.isfinite(float(r[c] or "nan") if isinstance(r[c], str) else r[c]) for r in clips for c in LEV): raise SystemExit("a band level is missing or not finite")
    if len(T) != len(clips): raise SystemExit("repeated rows")
    check_base([r for r in clips if r["arm"] == "base"]); base = g("base", 0, 0, LEV)
    W = draws(R["n_boot"], R["boot_seed"]); OWN = {}; fb = np.array([flagged(T["base", 0, 0, p]) for p in P]); res = {}; C_ = [r for r in train if r["item"].startswith("RD_C")]; meas = measured_c(C_) if C_ else None
    for n in (125, 50):
        arms = [a for a in "ABCW" if has(a, n)]; Z = {a: np.array([g(a, s, n, LEV) for s in SEEDS]) for a in arms}; fl = {a: np.array([[flagged(T[a, s, n, p]) for p in P] for s in SEEDS]) for a in arms}
        L, num = run_labels(Z, base, {a: np.ones(100, bool) for a in arms}, W); keep = {a: ~(fl[a].any(0) | fb) for a in arms}; ok = [a for a in arms if keep[a].sum() >= 50]
        Lc, numc = run_labels({a: Z[a] for a in ok}, base, keep, W); res[n] = {}
        for a in arms:
            al, w = K["arms"][a]["alpha"], np.array(K["arms"][a]["w"]); own = np.array([(g(a, s, n, LEV) - base) @ w + (al * (g(a, s, n, ["m3"]) - g("base", 0, 0, ["m3"]))[:, 0] if al else 0.) for s in SEEDS]); gain = over(own, W)     # alpha = 0: M3 does not enter
            x = {"label_all_clips": L.get(a), "label_without_flagged": Lc.get(a), "numbers": num[a], "numbers_without_flagged": numc.get(a), "flagged_per_run": fl[a].sum(1).tolist(), "gain_in_own_reward": gain, "drift_seeds": cen(Z[a] - base).mean(1).tolist()}
            OWN[n, a] = own / K["pool"][a]["sigma"]; x["own_gain_in_pool_sd"] = [float(v) for v in np.array(gain["seeds"]) / K["pool"][a]["sigma"]] if gain else None
            x["learned"] = bool(gain) and Q.sign(gain) == 1; x["stopped"] = Q.stopped(x["flagged_per_run"], x["own_gain_in_pool_sd"] or [0.]); x["label"], x["why"] = decide(L.get(a), Lc.get(a), x["stopped"], x["learned"], n); res[n][a] = x
        if set("AB") <= set(arms):
            def pair(k):                                                              # the same prompts for both arms: finite in all six runs, at least 50
                k = k & np.isfinite(OWN[n, "A"]).all(0) & np.isfinite(OWN[n, "B"]).all(0)
                if k.sum() < 50: return "UNRESOLVED", {"seed_word": "NOT_SEED_ROBUST"}
                w = W[:, k] / W[:, k].sum(1, keepdims=True); o = [OWN[n, a][:, k] for a in "AB"]; return Q.gain_ratio(*(x.mean(1) for x in o), *((w @ x.T).T for x in o))
            (l0, n0), (l1, n1) = pair(np.ones(100, bool)), pair(~(fl["A"].any(0) | fl["B"].any(0) | fb)); c_ = worst([res[n][a] for a in "AB"])
            res[n]["GAB"] = {"label_all_clips": l0, "label_without_flagged": l1, "numbers": n0, "numbers_without_flagged": n1, "stopped": c_}; res[n]["GAB"]["label"], res[n]["GAB"]["why"] = decide(l0, l1, c_, True, n)
        if set("ABC") <= set(arms): y = [res[n][a] for a in "ABC"]; c_ = worst(y); res[n]["BC"] = {"label_all_clips": L["BC"], "label_without_flagged": Lc.get("BC"), "numbers": num["BC"], "numbers_without_flagged": numc.get("BC"), "stopped": c_}; res[n]["BC"]["label"], res[n]["BC"]["why"] = decide(L["BC"], Lc.get("BC"), c_, all(x["learned"] for x in y), n, always=True)
    final = {}
    for a in ("GAB", "W", "BC", "A", "B"):
        x = res[125].get(a)
        if x and not x["stopped"]: final[a] = {"label": x["label"], "update": 125, "why": x["why"], "seed_word": x["numbers"]["seed_word"]}
        elif x and a in res[50] and not res[50][a]["stopped"]: y = res[50][a]; final[a] = {"label": y["label"], "update": 50, "why": WHY[x["stopped"]] + " at update 125" + ("; " + y["why"] if y["why"] else ""), "seed_word": y["numbers"]["seed_word"]}
        else: final[a] = {"label": "UNRESOLVED", "update": 125, "why": (WHY[x["stopped"]] + " at update 125, and update 50 cannot replace it") if x else "a run is missing", "seed_word": "NOT_SEED_ROBUST"}
    same = all(v["update"] == 125 for v in final.values()); word, text = overall({a: v["label"] for a, v in final.items()}) if same else ("NOT_GIVEN", ""); said = []
    for a, v in final.items():
        if (a, v["label"]) in ONE: said.append(("" if v["seed_word"] == "SEED_ROBUST" else "In these three runs only. ") + (SCOPE if v["update"] == 125 else SCOPE.replace("125", f"50 ({WHY[res[125][a]['stopped']]} at 125)")) + ONE[a, v["label"]].format(bm=R["B_margin"], k=R["ratio_limit"], g=R["gain_ratio_limit"]))
    if text and word != "+".join(Q.PICTURES): said.append(("" if all(v["seed_word"] == "SEED_ROBUST" or (a, v["label"]) not in ONE for a, v in final.items()) else "In these three runs only. ") + SCOPE + text)
    desc = {"fad": meta["fad"]}; numbers = []; num = lambda i: f"{i['mean']:+.1f} dB (95 % interval {i['ci95'][0]:+.1f} to {i['ci95'][1]:+.1f})"
    if "C" in res[125] and not res[125]["C"]["stopped"]: numbers.append(SCOPE + f"training on M3 minus its regression on the 16 levels moved {SLOPE} by {num(res[125]['C']['numbers']['slope'])}; the finished M3 runs moved it by {np.mean(K['slopes']['m3_seeds']):+.1f} dB. Description only; no rule was attached to this number.")
    for a in "ABCW":
        for n in (125, 50):
            if a in res[n]: desc[f"{a}_{n}"] = {c: over(d, W) for c in ("m3", "clap", "centroid_hz") for d in [np.array([(g(a, s, n, [c]) - g("base", 0, 0, [c]))[:, 0] for s in SEEDS])]}
    D = {a: np.mean(res[125][a]["drift_seeds"], 0) for a in res[125] if a in Q.K["arms"]}; sg = {a: K["pool"][a]["sigma"] for a in K["pool"]}; M = cen(np.mean(K["m3_drift_seeds"], 0))
    G = K["gains"]; be, sd = np.array(K["beta"]), np.array(G["pool_sd"]); wW = np.array(K["arms"]["W"]["w"]); coord = lambda a, s, n: (lambda L, m: np.stack([L @ be, m - L @ be, m, L @ wW], 1) / sd)(g(a, s, n, LEV), g(a, s, n, ["m3"])[:, 0])
    gm = {f"{a}_{n}": np.array([coord(a, s, n) - coord("base", 0, 0) for s in SEEDS]) for n in (125, 50) for a in (*"ABCW", "M3") if has(a, n)}
    desc["response matrix: gains of (a, e, M3, w.L) in pool sd"] = {k: {c: over(x[:, :, j], W) for j, c in enumerate(("a", "e", "M3", "w"))} for k, x in gm.items()} | {"finished M3 runs at 125, by seed": G["M3_run_gains_seeds"], "shuffled runs at 125, by seed": G["shuffled_gains_seeds"]}
    if {"A_125", "B_125"} <= set(gm):
        x = gm["A_125"][:, :, 1] - gm["B_125"][:, :, 0]; desc["reciprocity: gain of e in run A minus gain of a in run B, pool sd"] = over(x, W); k = np.all([np.isfinite(gm[f"{a}_125"]).all((0, 2)) for a in "AB"], 0); y = np.mean(G["M3_run_gains_seeds"], 0)[:2]
        if k.sum() >= 50: X = np.array([gm[f"{a}_125"][:, k].mean((0, 1))[:2] for a in "AB"]).T; desc["additivity: gains (a, e) of the M3 runs as a combination of runs A and B"] = {"weights": np.linalg.lstsq(X, y, rcond=None)[0].tolist(), "weights_at_a_common_step": [sg["A"] / sg["M3"], sg["B"] / sg["M3"]], "note": "two numbers, two weights: always exact; only the signs and sizes of the weights say something"}
    desc["shape_correlation"] = {a: {k: float(corr(D[a], np.array(v))) for k, v in {"M3 drift": M, "S beta": K["u_Sbeta"], "minus h": (-np.array(K["u_h"])).tolist(), "own covariance": K["pool"][a]["cov"]}.items()} for a in D}
    if {"A", "B"} <= set(D): X = np.c_[D["A"], D["B"]]; q = np.linalg.lstsq(X, M, rcond=None)[0]; desc["superposition: M3 drift on the drifts of A and B"] = {"weights": q.tolist(), "both_positive": bool((q > 0).all()), "relative_error": float(np.linalg.norm(M - X @ q) / np.linalg.norm(M))}
    if meas: desc["C: slope that the covariance in the logged training clips predicts"] = {"dB": meas[0], "se": meas[1]}
    if "A" in D: y = cen(np.array(K["S"]) @ np.array(K["beta"])); Pc = np.array(K["P_centred"]); desc["shelf_ratio_of_A"] = float((y @ Pc @ D["A"] / (y @ Pc @ y)) / ((y @ D["A"] - y @ Pc @ D["A"]) / (y @ y - y @ Pc @ y)))
    if has("M3", 50): desc["finished_M3_runs_at_update_50"] = {"drift_seeds": (d := cen(np.array([g("M3", s, 50, LEV) for s in SEEDS]) - base).mean(1)).tolist(), "slope": (d @ Q.VC).tolist()}
    size = {n: moved(meta.get("displacement") or {}, n) for n in (125, 50)}; final["GAB"]["displacement_B_over_A"] = size[final["GAB"]["update"]]["ratio_to_A"]["B/A"]
    return {"labels": final, "adapter_displacement": {"note": "size in weight space, scale x ||BA||_F; not the step of the theory; no label uses it"} | {f"update_{n}": x for n, x in size.items()}, "pictures_not_spoken_against": word, "allowed_sentences": said, "descriptive_sentences": numbers, "deviations": dev, "continued_runs": go, "renamed": meta.get("renamed", {}), "skipped": meta["skipped"], "flagged_base": int(fb.sum()), "update_125": res[125], "update_50_descriptive": res[50], "descriptive": desc}


def main(tables, out):
    stamp = stamped(); t, out = Path(tables), Path(out); mark = t / "RD1_ANALYSIS_DONE.json"
    if not out.parent.is_dir(): raise SystemExit(f"the folder for {out.name} does not exist")
    if out.exists() or mark.exists(): raise SystemExit("the result exists: this analysis runs once")
    rd = lambda n: list(csv.DictReader(open(t / n, newline="", encoding="utf-8"))); C, TR = rd("CLIPS.csv"), rd("TRAIN.csv")
    need(C, HEAD, "CLIPS.csv"); need(TR, ("item", *LOG, "end"), "TRAIN.csv")
    if any(r["end"] != "." for r in C + TR): raise SystemExit("a table has a torn line")
    J = analyze(C, json.loads((t / "META.json").read_text(encoding="utf-8")), TR); J["inputs_sha256"] = {n: sha(t / n) for n in ("CLIPS.csv", "TRAIN.csv", "META.json")} | {"rd1_constants.json": sha(Q.HERE / "rd1_constants.json"), "SHA256SUMS": stamp}
    tmp = out.with_name(out.name + ".tmp")
    try:
        write(tmp, J)
        with open(mark, "x", encoding="utf-8", newline="\n") as f: json.dump(J["inputs_sha256"], f, indent=1)             # the one run is used up here, before anything is printed
    except BaseException: tmp.unlink(missing_ok=True); raise
    os.replace(tmp, out)
    for a, v in J["labels"].items(): print(a, v["label"], f"update {v['update']}", v["seed_word"], v["why"], *([f"| adapter displacement B/A at update {v['update']} (description, not a test of equal steps): " + show(v["displacement_B_over_A"])] if a == "GAB" else []))
    for n in ("update_125", "update_50"):
        x = J["adapter_displacement"][n]; print(f"adapter displacement, {n} (description only):", show(x["runs"])); print(*(f"  {k}: {show(y)}" for k, y in x["ratio_to_A"].items()), sep="\n")
    print("pictures not spoken against:", J["pictures_not_spoken_against"]); print("\n".join(["sentences that may be written:", *J["allowed_sentences"], "description, numbers only:", *J["descriptive_sentences"], "deviations and notes:", *(J["deviations"] or ["none"]), "runs continued from a checkpoint (description only):", *([f"{a}: from {', '.join(map(str, b))}" for a, b in J["continued_runs"].items()] or ["none"])]))


if __name__ == "__main__":
    if len(sys.argv) != 3: raise SystemExit(__doc__)
    main(*sys.argv[1:])
