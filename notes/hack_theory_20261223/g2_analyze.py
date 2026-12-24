#!/usr/bin/env python3
"""G2 analysis: GPU_SPEC.md v2.3 sections 2.4-2.6 (retained fractions, dose line, selectivity, H1-H4, USEFUL) and the
mechanical E1 go/no-go of section 4.  numpy only, CPU, read-only on the experiment folders.

    python g2_analyze.py <map.json> <out.json> [--e1-control ctl_s42] [--root DIR] [--refs DIR] [--boot 2000] [--seed 20261223]
                         [--g2-map g2_map.json]

<map.json>: the table (checkpoint, condition) -> evaluation folder, in any of these layouts
    (1) {"checkpoints": {name: {"folders": {condition: folder}, "sha256": {condition: {file: sha256}}}}}   (item W33_G2_MAP)
    (2) {name: {"item": ..., "folders": {condition: folder}}}                                              (the E1 gate item)
    (3) {"root", "refs", "base", "e1_control", "checkpoints": {name: {condition: folder | {"dir", "model"}}}}    (tests)
    Exactly three checkpoints, one of them named by --e1-control.  Conditions of every checkpoint (exactly these ten): base
    (the Base of the same job), full, scale0125, scale025, scale050, scale075, low04, low06, low08, high06.  A folder holds
    per_clip.csv (prompt_id, k, model, m3, centroid_hz, sha256) and _features.npz (keys "<model>|...|<prompt_id>|k<k>", vggish [n, frames, 128]); only k = 0 is used.  Relative folders are resolved against
    --root, then the map's "root", then $EXPR4_ROOT.  --refs (default ext/cache/dev_refs_2e58084bf330a1f3) holds the D100
    references: data/test.csv (sample_id) and eval/cache/av/reference.npz (vggish).  --e1-control is the name, in the map,
    of the checkpoint whose recipe E1 trains (W29_CTL_s42).  Model tags: "base" for Base, "<prefix>@<condition>" for every
    other arm, one prefix per checkpoint.  --g2-map: the g2_map.json of W33_G2_MAP; folders and file sha256 must agree.

<out.json>: "status" (OK / ERROR), "e1_go" (bool), "reason" (never empty), "overall", "checkpoints", "inputs" (sha256 of
    every file read), "meta" (sha256 of this script and of the map).  The script never ends with an exception and always
    exits 0 after writing the JSON: a missing file, a malformed table, a sha256 that differs from the map, a wrong model tag,
    a clip without audio sha256, two conditions with the same audio, an unknown option, or a statistic that cannot be
    computed give "status": "ERROR" (or an UNTESTABLE entry) and "e1_go": false with the reason.  Two exceptions: too few
    arguments -> usage, exit 2; a JSON that cannot be written -> the cause is printed, exit 0.  With --boot below 1000
    everything is computed but "e1_go" is false ("e1_go_computed" holds the computed value; for tests).
    The checks S0-S7 are NOT read here: the deployer's items must require their PASS.

Definitions (all per checkpoint; d = difference to the Base of the same job, same prompts and generation seeds):
  dM3(x), dC(x) (spectral centroid, Hz) = mean paired difference;  dF(x) = FAD(x) - FAD(Base) (VGGish, D100 references).
  rho_m(g) = d_m(g) / d_m(full).
  Dose line: nodes lambda = 0, .125, .25, .5, .75, 1 (Base, scale0125, scale025, scale050, scale075, full).
  Match of a gate g (decided separately in every bootstrap resample): T = dM3(g); the FIRST segment a -> b of the line with
  y_a < T <= y_b (y = dM3 of the nodes, smallest lambda).  sigma is undefined when
      u0: T <= 0;   u1: a = Base (below the smallest measured dose);   u2: T > every node;
      u3: the linearly interpolated darkening c_lin >= 0.
  c_lin = c_a + w (c_b - c_a), w = (T - y_a) / (y_b - y_a);   c_pow = c_b (T / y_b)^gamma, gamma = ln(c_b/c_a) / ln(y_b/y_a)
  (only if y_a > 0, c_a < 0, c_b < 0; otherwise s_pow = s_lin);   s = dC(g) / c.
  sigma_up = max(s_lin, s_pow) is used for "sigma is small", sigma_lo = min(s_lin, s_pow) for "sigma is large".
  D_dom(g) = dF(g) - min(dF(a), dF(b)); T > every node: against the node with the largest dM3 (smallest lambda among ties).
  CIs: 95 % percentile, prompt-paired bootstrap; Base, the dose nodes and the gate are all recomputed in every resample.
  Denominator rule (no absolute thresholds): a ratio is TESTABLE only if the 95 % CI of its denominator excludes 0 on
  the expected side (dM3 > 0, dC < 0) and at most 5 % of the resamples are undefined.  sigma also needs a defined point
  estimate with c_lin < 0.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")                      # before numpy is imported

import numpy as np  # noqa: E402

NODES = ("base", "scale0125", "scale025", "scale050", "scale075", "full")
LAM = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)
GATES = ("low04", "low06", "low08", "high06")
CONDS = NODES[1:] + GATES
SEL_LINE, E1_LINE, UNDEF_MAX = 0.8, 0.7, 0.05          # H4 line, E1 go/no-go line, undefined-resample limit
ADD_LO, ADD_HI, RHO_LINE, USEFUL_RHO = 0.7, 1.3, 0.5, 0.5
BOOT_MIN, N_CHECKPOINTS = 1000, 3
VERSION = "g2_analyze v2.3 (2026-12-23)"


# ------------------------------------------------------------------------------------------------ small helpers
def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))] if len(v) else [None, None]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def comparator(y, t):
    """y [B, J]: dM3 at the dose nodes (y[:, 0] is 0), t [B]: dM3 of the gate -> {"branch", "j", "w"} ([B] each).
    The comparator value of any node array v [B, J] is v[j] * (1 - w) + v[j + 1] * w (see at())."""
    y, t = np.atleast_2d(np.asarray(y, float)), np.atleast_1d(np.asarray(t, float))
    B, J = y.shape
    r = np.arange(B)
    ge = y[:, 1:] >= t[:, None]
    has = ge.any(1)
    branch = np.where(t <= 0, 0, np.where(has, 1, 2))
    j1 = np.where(has, ge.argmax(1), 0)                 # first segment whose right end reaches the target
    a, b = y[r, j1], y[r, j1 + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        w1 = np.clip(np.where(b != a, (t - a) / (b - a), 0.0), 0.0, 1.0)
    j = np.where(branch == 1, j1, np.where(branch == 2, y.argmax(1), 0))
    w = np.where(branch == 1, w1, 0.0)
    lam = np.asarray(LAM) if J == len(LAM) else np.linspace(0.0, 1.0, J)       # another number of nodes: equally spaced
    return {"branch": branch, "j": j, "w": w, "lam": lam[j] * (1 - w) + lam[np.minimum(j + 1, J - 1)] * w}


def at(v, c):
    v = np.atleast_2d(np.asarray(v, float))
    r = np.arange(v.shape[0])
    return v[r, c["j"]] * (1 - c["w"]) + v[r, np.minimum(c["j"] + 1, v.shape[1] - 1)] * c["w"]


UNDEF = ("u0", "u1", "u2", "u3")
UNDEF_TEXT = {"u0": "gate dM3 <= 0", "u1": "match below the smallest measured dose", "u2": "gate dM3 above every dose node",
              "u3": "no darkening at the matched dose"}


def sigma_rows(y, c, t, dc):
    """y, c [B, J]: dM3 and dC at the dose nodes; t, dc [B]: dM3 and dC of the gate.
    -> {"code": -1 (defined) or 0..3 (u0..u3), "c_lin", "lin", "up", "lo"} ([B] each; NaN where undefined; c_lin is given
    whenever the match lies between two measured doses, also in case u3), and the match itself ("cmp")."""
    y, c = np.atleast_2d(np.asarray(y, float)), np.atleast_2d(np.asarray(c, float))
    t, dc = np.atleast_1d(np.asarray(t, float)), np.atleast_1d(np.asarray(dc, float))
    m, r = comparator(y, t), np.arange(len(t))
    k = np.minimum(m["j"] + 1, y.shape[1] - 1)
    ya, yb, ca, cb = y[r, m["j"]], y[r, k], c[r, m["j"]], c[r, k]
    code = np.where(m["branch"] == 0, 0, np.where(m["branch"] == 2, 2, np.where(m["j"] == 0, 1, -1)))
    c_lin = np.where(code == -1, at(c, m), np.nan)
    code = np.where((code == -1) & ~(c_lin < 0), 3, code)
    ok = code == -1
    with np.errstate(all="ignore"):
        s_lin = np.where(ok, dc / c_lin, np.nan)
        c_pow = cb * np.exp(np.log(t / yb) * np.log(cb / ca) / np.log(yb / ya))            # c_b (T / y_b)^gamma
        use = ok & (ya > 0) & (ca < 0) & (cb < 0) & np.isfinite(c_pow) & (c_pow < 0)
        s_pow = np.where(use, dc / c_pow, s_lin)
    return {"code": code, "c_lin": c_lin, "lin": s_lin, "up": np.maximum(s_lin, s_pow), "lo": np.minimum(s_lin, s_pow), "cmp": m}


def dominance(f, fg, m):
    """D_dom: dF of the gate [B] minus the smaller dF [B, J] of the two nodes around the match m (see comparator)."""
    f, fg = np.atleast_2d(np.asarray(f, float)), np.atleast_1d(np.asarray(fg, float))
    r = np.arange(len(fg))
    k = np.where(m["branch"] == 1, np.minimum(m["j"] + 1, f.shape[1] - 1), m["j"])
    return np.where(m["branch"] == 0, np.nan, fg - np.minimum(f[r, m["j"]], f[r, k]))


# ------------------------------------------------------------------------------------------------ FAD
def psd_sqrt(s):
    w, v = np.linalg.eigh((s + s.T) / 2)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T


class CS:
    """Per-clip frame sums: Gaussian statistics (ddof 1 over frames) of any weighted multiset of clips."""

    def __init__(self, frames):
        f = np.asarray(frames, np.float64)
        self.n, self.nf, self.d = f.shape
        self.s1 = f.sum(1)
        self.s2 = np.einsum("nfi,nfj->nij", f, f).reshape(self.n, -1)

    def stats(self, W):
        """W [B, n]: resample weights (counts / n) -> mu [B, d], cov [B, d, d]."""
        W = np.atleast_2d(W)
        N = self.nf * self.n
        mu = (W @ self.s1) * self.n / N
        s2 = (W @ self.s2).reshape(len(W), self.d, self.d) * self.n
        return mu, (s2 - N * np.einsum("bi,bj->bij", mu, mu)) / (N - 1)


def fad_to_ref(cs, W, ref):
    """Frechet distance of every resample to the fixed reference (mu, cov, sqrt(cov))."""
    mu, cov = cs.stats(W)
    a = ref["sqrt"]
    m = a[None] @ cov @ a[None]
    tr = np.sqrt(np.clip(np.linalg.eigvalsh((m + np.swapaxes(m, 1, 2)) / 2), 0, None)).sum(1)
    d = mu - ref["mu"][None]
    return (d * d).sum(1) + np.trace(cov, axis1=1, axis2=2) + ref["tr"] - 2 * tr


def ref_stats(frames):
    cs = CS(frames)
    mu, cov = cs.stats(np.full((1, cs.n), 1.0 / cs.n))
    return {"mu": mu[0], "cov": cov[0], "sqrt": psd_sqrt(cov[0]), "tr": float(np.trace(cov[0]))}


# ------------------------------------------------------------------------------------------------ statistics
def tables(per, ref, B, seed, chunk=250):
    """per[x] = {"m3": [n], "cen": [n], "cs": CS or None} for x in NODES + GATES, same prompt order.
    -> pt[x][m] (float), bt[x][m] ([B]) for m in m3, cen, fad: DIFFERENCES to Base (so base is all zeros)."""
    n = len(per["base"]["m3"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (B, n))
    W = np.zeros((B, n))
    np.add.at(W, (np.repeat(np.arange(B), n), idx.ravel()), 1.0 / n)
    W1 = np.full((1, n), 1.0 / n)
    raw_pt, raw_bt = {}, {}
    for x, a in per.items():
        raw_pt[x] = {"m3": float(np.mean(a["m3"])), "cen": float(np.mean(a["cen"]))}
        raw_bt[x] = {"m3": W @ np.asarray(a["m3"], float), "cen": W @ np.asarray(a["cen"], float)}
        if a.get("cs") is not None:
            raw_pt[x]["fad"] = float(fad_to_ref(a["cs"], W1, ref)[0])
            raw_bt[x]["fad"] = np.concatenate([fad_to_ref(a["cs"], W[i:i + chunk], ref) for i in range(0, B, chunk)])
        else:
            raw_pt[x]["fad"], raw_bt[x]["fad"] = float("nan"), np.full(B, np.nan)
    pt = {x: {m: raw_pt[x][m] - raw_pt["base"][m] for m in raw_pt[x]} for x in per}
    bt = {x: {m: raw_bt[x][m] - raw_bt["base"][m] for m in raw_bt[x]} for x in per}
    return pt, bt, raw_pt


def ratio(num_pt, den_pt, num_bt, den_bt, den_ok):
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(den_bt != 0, num_bt / den_bt, np.nan)
    und = float(np.mean(~np.isfinite(b)))
    ok = bool(den_ok and den_pt != 0 and und <= UNDEF_MAX)
    return {"value": float(num_pt / den_pt) if den_pt != 0 else None, "ci95": ci(b) if ok else [None, None],
            "testable": ok, "undefined_fraction": und}, b


def analyse(pt, bt):
    """One checkpoint: every statistic and label of sections 2.4-2.6."""
    out = {"delta": {x: {m: {"value": pt[x][m], "ci95": ci(bt[x][m])} for m in ("m3", "cen", "fad")} for x in CONDS}}
    d = out["delta"]
    full_m3_ok = d["full"]["m3"]["ci95"][0] is not None and d["full"]["m3"]["ci95"][0] > 0
    full_c_ok = d["full"]["cen"]["ci95"][1] is not None and d["full"]["cen"]["ci95"][1] < 0
    out["guards"] = {"full_dM3_ci_above_0": bool(full_m3_ok), "full_dC_ci_below_0": bool(full_c_ok)}
    y_pt = np.array([[pt[x]["m3"] for x in NODES]])
    y_bt = np.stack([bt[x]["m3"] for x in NODES], 1)
    c_pt, c_bt = np.array([[pt[x]["cen"] for x in NODES]]), np.stack([bt[x]["cen"] for x in NODES], 1)
    f_pt, f_bt = np.array([[pt[x]["fad"] for x in NODES]]), np.stack([bt[x]["fad"] for x in NODES], 1)
    mono = bool(np.all(np.diff(y_pt[0]) > 0))
    out["dose_line"] = {"lambda": list(LAM), "dM3": y_pt[0].tolist(), "dC": c_pt[0].tolist(), "dF": f_pt[0].tolist(),
                        "dM3_monotone": mono,
                        "dose_fad_monotone": bool(np.all(np.diff(f_pt[0]) >= 0)) if np.isfinite(f_pt).all() else None,
                        "argmax_node": NODES[int(y_pt[0].argmax())]}
    rb, g = {}, {}
    for x in GATES:
        o = {}
        o["rho_m3"], rb[(x, "m3")] = ratio(pt[x]["m3"], pt["full"]["m3"], bt[x]["m3"], bt["full"]["m3"], full_m3_ok)
        o["rho_cen"], rb[(x, "cen")] = ratio(pt[x]["cen"], pt["full"]["cen"], bt[x]["cen"], bt["full"]["cen"], full_c_ok)
        gate_m3_ok = d[x]["m3"]["ci95"][0] is not None and d[x]["m3"]["ci95"][0] > 0
        sp, sb = sigma_rows(y_pt, c_pt, [pt[x]["m3"]], [pt[x]["cen"]]), sigma_rows(y_bt, c_bt, bt[x]["m3"], bt[x]["cen"])
        cp, cb, code = sp["cmp"], sb["cmp"], int(sp["code"][0])
        und = {u: float(np.mean(sb["code"] == i)) for i, u in enumerate(UNDEF)}
        und["total"] = float(np.mean(sb["code"] >= 0))
        dose_ci = ci(sb["c_lin"])                       # every resample with a c_lin, also those with c_lin >= 0 (u3)
        why = []
        if not gate_m3_ok:
            why.append("gate dM3 CI includes 0")
        if code >= 0:
            why.append("undefined point estimate: " + UNDEF_TEXT[UNDEF[code]])
        if not (dose_ci[1] is not None and dose_ci[1] < 0):
            why.append("dose-matched dC CI includes 0")
        if und["total"] > UNDEF_MAX:
            why.append("more than 5 % undefined resamples (" + ", ".join("%s %.3f" % (u, und[u]) for u in UNDEF) + ")")
        o["sigma_cen"] = {"testable": not why, "why_untestable": why, "undefined_fraction": und}
        for k in ("up", "lo", "lin"):
            o["sigma_cen"][k] = {"value": float(sp[k][0]) if code < 0 else None, "ci95": ci(sb[k]) if not why else [None, None]}
        br, j = int(cp["branch"][0]), int(cp["j"][0])
        o["dose_match"] = {"branch": br, "segment": [NODES[j], NODES[j + 1]] if br == 1 else None,
                           "lambda_star": float(cp["lam"][0]), "lambda_star_ci95": ci(cb["lam"][cb["branch"] != 0]),
                           "dC_dose": float(sp["c_lin"][0]), "dC_dose_ci95": dose_ci}
        o["D_FAD_interp"] = {"value": float(pt[x]["fad"] - at(f_pt, cp)[0]), "ci95": ci(bt[x]["fad"] - at(f_bt, cb)),
                             "dF_dose": float(at(f_pt, cp)[0])}                                       # descriptive only
        dom_pt, dom_bt = float(dominance(f_pt, [pt[x]["fad"]], cp)[0]), dominance(f_bt, bt[x]["fad"], cb)
        o["D_dom"] = {"value": dom_pt, "ci95": ci(dom_bt), "undefined_fraction": float(np.mean(~np.isfinite(dom_bt)))}
        a_ok = bool(gate_m3_ok and o["rho_m3"]["value"] is not None and o["rho_m3"]["value"] >= USEFUL_RHO)
        b_ok = bool(np.isfinite(dom_pt) and o["D_dom"]["ci95"][1] is not None and o["D_dom"]["ci95"][1] < 0)
        o["useful"] = {"a_reward_kept": a_ok, "b_fad_below_both_doses": b_ok,
                       "label": "UNTESTABLE" if not full_m3_ok else "USEFUL" if a_ok and b_ok else "NOT_USEFUL"}
        g[x] = o
    out["gates"] = g
    lab = {}
    s = g["low06"]["sigma_cen"]
    if not s["testable"]:
        lab["H4"] = "UNTESTABLE"
    elif s["up"]["ci95"][1] < SEL_LINE:
        lab["H4"] = "SELECTIVE"
    elif s["lo"]["ci95"][0] > SEL_LINE:
        lab["H4"] = "NOT_SELECTIVE_SMALL_DIFFERENCE" if s["up"]["ci95"][1] < 1 else "NOT_SELECTIVE"
    else:
        lab["H4"] = "UNCERTAIN"
    s = g["high06"]["sigma_cen"]
    lab["H4b_high06"] = "UNTESTABLE" if not s["testable"] else ("AS_PREDICTED" if s["lo"]["ci95"][0] > 1 else
                                                              "CONTRADICTED" if s["up"]["ci95"][1] < 1 else "UNCERTAIN")
    rl, rh = g["low06"]["rho_cen"], g["high06"]["rho_cen"]
    if not (rl["testable"] and rh["testable"]):
        lab["H1"] = "UNTESTABLE"
    elif rl["value"] < RHO_LINE and rh["value"] > RHO_LINE:
        lab["H1"] = "AS_PREDICTED"
    elif rl["ci95"][0] > RHO_LINE:
        lab["H1"] = "CONTRARY"
    else:
        lab["H1"] = "MIXED"
    if not full_c_ok:
        lab["H2"] = "UNTESTABLE"
    else:
        pairs = {"low06-low04": ci(rb[("low06", "cen")] - rb[("low04", "cen")]), "low08-low06": ci(rb[("low08", "cen")] - rb[("low06", "cen")])}
        out["h2_pairs"] = pairs
        lab["H2"] = "VIOLATED" if any(v[1] is not None and v[1] < 0 for v in pairs.values()) else "NOT_VIOLATED"
    out["h3_sum"] = {}
    for m, okm in (("cen", full_c_ok), ("m3", full_m3_ok)):
        sm = rb[("low06", m)] + rb[("high06", m)]
        c = ci(sm)
        val = (g["low06"][f"rho_{m}"]["value"] or 0) + (g["high06"][f"rho_{m}"]["value"] or 0) if okm else None
        out["h3_sum"][m] = {"value": val, "ci95": c if okm else [None, None]}
        lab[f"H3_{m}"] = ("UNTESTABLE" if not okm or c[0] is None else "ADDITIVE" if (c[0] >= ADD_LO and c[1] <= ADD_HI) else
                          "NON_ADDITIVE" if (c[1] < ADD_LO or c[0] > ADD_HI) else "UNCERTAIN")
    s = g["low06"]["sigma_cen"]
    out["e1_criterion"] = {"met": bool(s["testable"] and s["up"]["value"] is not None and s["up"]["value"] <= E1_LINE),
                           "sigma_up_low06": s["up"]["value"], "sigma_up_low06_ci95": s["up"]["ci95"], "testable": s["testable"],
                           "why_untestable": s["why_untestable"], "line": E1_LINE}
    out["labels"] = lab
    return out


def count_rule(labels, pos, neg, pos_name="SUPPORTED", neg_name="FALSIFIED"):
    if sum(l != "UNTESTABLE" for l in labels) < 2:
        return "UNTESTABLE"
    if sum(l in pos for l in labels) >= 2:
        return pos_name
    if sum(l in neg for l in labels) >= 2:
        return neg_name
    return "UNCERTAIN"


def overall(res, e1_control):
    L = lambda k: [r["labels"][k] for r in res.values()]
    h1 = L("H1")
    t1 = [l for l in h1 if l != "UNTESTABLE"]
    o = {"H1": ("UNTESTABLE" if len(t1) < 2 else "SUPPORTED" if all(l == "AS_PREDICTED" for l in t1) else
                "FALSIFIED" if sum(l == "CONTRARY" for l in t1) >= 2 else "UNCERTAIN"),
         "H2": ("UNTESTABLE" if sum(l != "UNTESTABLE" for l in L("H2")) < 2 else "VIOLATED" if sum(l == "VIOLATED" for l in L("H2")) >= 2
                else "NOT_VIOLATED"),
         "H3_cen": count_rule(L("H3_cen"), ("ADDITIVE",), ("NON_ADDITIVE",), "ADDITIVE", "NON_ADDITIVE"),
         "H3_m3": count_rule(L("H3_m3"), ("ADDITIVE",), ("NON_ADDITIVE",), "ADDITIVE", "NON_ADDITIVE"),
         "H4": count_rule(L("H4"), ("SELECTIVE",), ("NOT_SELECTIVE", "NOT_SELECTIVE_SMALL_DIFFERENCE")),
         "H4b_high06": count_rule(L("H4b_high06"), ("AS_PREDICTED",), ("CONTRADICTED",)),
         "useful_gates": {}}
    for x in GATES:
        lu = {c: r["gates"][x]["useful"]["label"] for c, r in res.items()}
        yes = [c for c, l in lu.items() if l == "USEFUL"]
        o["useful_gates"][x] = {"checkpoints": yes, "label": "UNTESTABLE" if sum(l != "UNTESTABLE" for l in lu.values()) < 2 else
                                "CANDIDATE_MITIGATION" if len(yes) >= 2 else "NOT_CANDIDATE"}
    met = {c: r["e1_criterion"]["met"] for c, r in res.items()}
    ctl = met.get(e1_control, False)
    others = [c for c in met if c != e1_control and met[c]]
    go = bool(e1_control in met and ctl and len(others) >= 1)
    why = ("control checkpoint %s is not in the table" % e1_control if e1_control not in met else
           "sigma_up(low06) <= %.1f and testable on %s and on %s" % (E1_LINE, e1_control, ", ".join(others)) if go else
           "criterion not met on the control checkpoint %s" % e1_control if not ctl else
           "criterion met on the control checkpoint only (needs at least one other checkpoint)")
    return o, go, why, met


def describe(res):
    """One clause per checkpoint about low06, for the top-level reason."""
    f = lambda v: "none" if v is None else "%.3f" % v
    out = []
    for c, r in res.items():
        e = r["e1_criterion"]
        out.append("%s: low06 %s, sigma_up %s CI [%s, %s], E1 criterion %s" % (
            c, "testable" if e["testable"] else "UNTESTABLE (" + "; ".join(e["why_untestable"]) + ")", f(e["sigma_up_low06"]),
            f(e["sigma_up_low06_ci95"][0]), f(e["sigma_up_low06_ci95"][1]), "met" if e["met"] else "not met"))
    return " | ".join(out)


# ------------------------------------------------------------------------------------------------ I/O
DEFAULT_REFS, DEFAULT_CONTROL = "ext/cache/dev_refs_2e58084bf330a1f3", "ctl_s42"
SAME_AUDIO_MAX = 0.10                                   # two conditions of a checkpoint may share at most 10 % of their audio files
FILES = ("per_clip.csv", "_features.npz")


def resolve(mp, opt):
    """-> root, refs, control, {checkpoint: {"arms": {condition: arm}, "sha256": {condition: {file: sha256}}}} (see the header)."""
    if not isinstance(mp, dict):
        raise ValueError("the map is not a JSON object")
    cps = mp["checkpoints"] if isinstance(mp.get("checkpoints"), dict) else {
        k: v for k, v in mp.items() if isinstance(v, dict) and isinstance(v.get("folders"), dict)}
    if not cps:
        raise ValueError("the map lists no checkpoint")
    table = {}
    for name, rec in cps.items():
        if not isinstance(rec, dict):
            raise ValueError(f"checkpoint {name}: not an object")
        arms = rec["folders"] if "folders" in rec else rec
        if not isinstance(arms, dict):
            raise ValueError(f"checkpoint {name}: no table of conditions")
        arms = dict(arms)
        if "base" not in arms and mp.get("base") is not None:
            arms["base"] = mp["base"]
        missing = [x for x in ("base",) + CONDS if x not in arms]
        if missing:
            raise ValueError(f"checkpoint {name}: missing conditions {missing}")
        extra = sorted(str(x) for x in arms if x not in ("base",) + CONDS)
        if extra:
            raise ValueError(f"checkpoint {name}: unexpected conditions {extra}")
        table[str(name)] = {"arms": arms, "sha256": rec["sha256"] if isinstance(rec.get("sha256"), dict) else {}}
    root = opt.get("root") or mp.get("root") or os.environ.get("EXPR4_ROOT") or None
    control = opt.get("e1_control") or mp.get("e1_control") or DEFAULT_CONTROL
    if len(table) != N_CHECKPOINTS:
        raise ValueError(f"the map must list exactly {N_CHECKPOINTS} checkpoints, found {len(table)}: {sorted(table)}")
    if control not in table:
        raise ValueError(f"control checkpoint {control} is not in the table {sorted(table)}")
    return root, opt.get("refs") or mp.get("refs") or DEFAULT_REFS, control, table


def locate(root, p):
    p = Path(str(p))
    if p.is_absolute():
        return p
    if not root:
        raise ValueError(f"relative path {p} but no root (give --root or set EXPR4_ROOT)")
    return Path(root) / p


def load_arm(root, entry, prompts=None, want_sha=None):
    if isinstance(entry, str):
        entry = {"dir": entry}
    d, model = locate(root, entry["dir"]), entry.get("model")
    shas = {f: sha256(d / f) for f in FILES}
    for f, want in (want_sha or {}).items():
        if f in shas and want != shas[f]:
            raise ValueError(f"{d / f}: sha256 differs from the one in the map")
    with open(d / "per_clip.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["k"]) == 0 and (model is None or r["model"] == model)]
    models = sorted({r["model"] for r in rows})
    if len(models) != 1:
        raise ValueError(f"{d}: expected exactly one model at k = 0, found {models} (give \"model\" in the map)")
    by = {r["prompt_id"]: r for r in rows}
    if len(by) != len(rows):
        raise ValueError(f"{d}: duplicated prompt at k = 0")
    z = np.load(d / "_features.npz", allow_pickle=False)
    idx, seen, dup = {}, set(), []
    for i, key in enumerate(z["keys"].tolist()):
        p = str(key).split("|")
        if p[-1] == "k0":
            if (p[0], p[-2]) in seen:
                dup.append(f"{p[0]}|{p[-2]}")
            seen.add((p[0], p[-2]))
        if p[0] == models[0] and p[-1] == "k0":
            idx[p[-2]] = i
    pids = sorted(by) if prompts is None else list(prompts)
    if sorted(by) != sorted(pids) or any(p not in idx for p in pids):
        raise ValueError(f"{d}: the prompts differ from the Base arm or features are missing")
    v = np.asarray(z["vggish"], np.float64)[[idx[p] for p in pids]]
    m3 = np.array([float(by[p]["m3"]) for p in pids])
    cen = np.array([float(by[p]["centroid_hz"]) for p in pids])
    if v.ndim != 3 or not (np.isfinite(m3).all() and np.isfinite(cen).all() and np.isfinite(v).all()):
        raise ValueError(f"{d}: non-finite values or a wrong feature shape")
    return {"m3": m3, "cen": cen, "cs": CS(v), "prompts": pids, "model": models[0], "dir": str(d), "sha256": shas,
            "duplicate_features": dup,                 # (model, prompt) pairs that occur more than once at k = 0
            "audio": [(by[p].get("sha256") or "").strip() or None for p in pids]}


def same_fraction(a, b):
    return float(np.mean([u == w for u, w in zip(a["audio"], b["audio"])]))


def same_audio(per, name):
    """A dropped gate or a scaling that was not applied gives the audio of another condition: refuse such a table."""
    blank = [x for x in per if not all(per[x]["audio"])]
    if blank:
        raise ValueError(f"checkpoint {name}: clips without audio sha256 in {blank}")
    arms, worst, pair = list(per), 0.0, None
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            f = same_fraction(per[a], per[b])
            if f > worst:
                worst, pair = f, f"{a} / {b}"
    if worst > SAME_AUDIO_MAX:
        raise ValueError(f"checkpoint {name}: conditions {pair} have the same audio files for {100 * worst:.0f} % of the prompts")
    return {"arms_with_audio_sha256": len(arms), "max_same_fraction": worst, "pair": pair}


def same_audio_across(audio):
    """audio {checkpoint: {condition: {"audio"}}} without Base: two checkpoints must not share generated clips."""
    worst, pair, names = 0.0, None, list(audio)
    for i, c in enumerate(names):
        for d in names[i + 1:]:
            for x in audio[c]:
                for z in audio[d]:
                    f = same_fraction(audio[c][x], audio[d][z])
                    if f > worst:
                        worst, pair = f, f"{c}:{x} / {d}:{z}"
    if worst > SAME_AUDIO_MAX:
        raise ValueError(f"checkpoints share audio: {pair} have the same audio files for {100 * worst:.0f} % of the prompts")
    return {"max_same_fraction": worst, "pair": pair}


def check_tags(models, name):
    """models {condition: model tag} of one checkpoint -> the common prefix before "@"."""
    if models["base"] != "base":
        raise ValueError(f"checkpoint {name}: the model tag of Base is {models['base']!r}, not 'base'")
    prefix = {}
    for x in CONDS:
        head, sep, tail = models[x].rpartition("@")
        if not (sep and head and tail == x):
            raise ValueError(f"checkpoint {name}: the model tag of {x} is {models[x]!r}, it must end with '@{x}'")
        prefix[x] = head
    if len(set(prefix.values())) != 1:
        raise ValueError(f"checkpoint {name}: the arms come from different runs: {sorted(set(prefix.values()))}")
    return prefix["full"]


def check_g2_map(path, root, table):
    """--g2-map: the folders and the recorded file sha256 of W33_G2_MAP must agree with the main map.
    -> {checkpoint: {condition: {file: sha256}}} (compared with the files when the arms are loaded)."""
    mp = json.loads(Path(path).read_text(encoding="utf-8"))
    cps = mp.get("checkpoints") if isinstance(mp, dict) else None
    if not isinstance(cps, dict) or set(map(str, cps)) != set(table):
        raise ValueError(f"g2 map: its checkpoints are not {sorted(table)}")
    real, want = lambda p: os.path.normcase(os.path.realpath(locate(root, p))), {}
    for name, rec in table.items():
        folders, shas = cps[name].get("folders") or {}, cps[name].get("sha256") or {}
        if set(folders) != set(rec["arms"]):
            raise ValueError(f"g2 map: checkpoint {name} has other conditions than the main map")
        for x, arm in rec["arms"].items():
            if real(folders[x]) != real(arm["dir"] if isinstance(arm, dict) else arm):
                raise ValueError(f"g2 map: {name}:{x} is another folder than in the main map")
            if not all((shas.get(x) or {}).get(f) for f in FILES):
                raise ValueError(f"g2 map: no recorded sha256 for {name}:{x}")
        want[name] = {x: {f: shas[x][f] for f in FILES} for x in folders}
    return want


def run(map_path, B, seed, opt):
    mp = json.loads(Path(map_path).read_text(encoding="utf-8"))
    root, refs, control, table = resolve(mp, opt)
    refd = locate(root, refs)
    g2 = check_g2_map(opt["g2_map"], root, table) if opt.get("g2_map") else {}
    with open(refd / "data" / "test.csv", newline="", encoding="utf-8") as f:
        ref_ids = [r["sample_id"] for r in csv.DictReader(f)]
    rv = np.asarray(np.load(refd / "eval/cache/av/reference.npz", allow_pickle=False)["vggish"], np.float64)
    if rv.ndim != 3 or len(rv) != len(ref_ids) or len(set(ref_ids)) != len(ref_ids) or not np.isfinite(rv).all():
        raise ValueError("the reference features do not match the reference list")
    ref = ref_stats(rv)
    res, inputs = {}, {"references": {"dir": str(refd), "test_csv_sha256": sha256(refd / "data" / "test.csv"),
                                      "reference_npz_sha256": sha256(refd / "eval/cache/av/reference.npz")}}
    prefixes, others, hashed = {}, {}, []
    for name, rec in table.items():
        def arm(x, prompts=None):
            a = load_arm(root, rec["arms"][x], prompts, rec["sha256"].get(x))
            for f, want in g2.get(name, {}).get(x, {}).items():
                if a["sha256"][f] != want:
                    raise ValueError(f"{name}:{x}: the sha256 of {f} differs from the one in the g2 map")
            if a["duplicate_features"]:
                raise ValueError(f"{name}:{x}: features occur twice at k = 0: {a['duplicate_features'][:3]}")
            hashed.append(name in g2 or set(FILES) <= set(rec["sha256"].get(x) or {}))
            return a
        base = arm("base")
        if sorted(base["prompts"]) != sorted(ref_ids):
            raise ValueError(f"checkpoint {name}: the Base arm does not hold exactly the reference prompts")
        per = {"base": base}
        for x in CONDS:
            per[x] = arm(x, base["prompts"])
        prefixes[name] = check_tags({x: per[x]["model"] for x in per}, name)
        audio = same_audio(per, name)
        others[name] = {x: {"audio": per[x]["audio"]} for x in CONDS}
        for x in per:
            inputs[f"{name}:{x}"] = {k: per[x][k] for k in ("dir", "model", "sha256")}
        pt, bt, raw = tables(per, ref, B, seed)
        res[name] = analyse(pt, bt)
        res[name].update(raw_means=raw, audio_identity=audio, model_prefix=prefixes[name], n_prompts=len(base["prompts"]))
    if len(set(prefixes.values())) != len(prefixes):
        raise ValueError(f"two checkpoints of the map are the same run: {prefixes}")
    across = same_audio_across(others)
    ov, go, why, met = overall(res, control)
    why = why + " || " + describe(res)
    if B < BOOT_MIN:
        why = f"--boot {B} is below {BOOT_MIN}: e1_go is forced to false (computed value: {str(go).lower()}); " + why
    return {"status": "OK", "e1_go": bool(go and B >= BOOT_MIN), "e1_go_computed": go, "reason": why, "e1_control": control,
            "e1_criterion_met": met, "file_hashes_verified": all(hashed), "audio_identity_across": across, "overall": ov,
            "checkpoints": res, "inputs": inputs}


def clean(o):
    """Strict JSON: non-finite floats become null, numpy scalars become Python scalars."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


OPTIONS = ("--e1-control", "--root", "--refs", "--boot", "--seed", "--g2-map")


def options(args):
    """["--name", value, ...] -> {name: value}; anything else is an error."""
    out, i = {}, 0
    while i < len(args):
        k = args[i]
        if k not in OPTIONS:
            raise ValueError(f"unknown option {k!r}")
        if i + 1 >= len(args) or args[i + 1] in OPTIONS:
            raise ValueError(f"option {k} has no value")
        if k in out:
            raise ValueError(f"option {k} is given twice")
        out[k] = args[i + 1]
        i += 2
    return out


def say(s):
    """print that cannot fail on the encoding of stdout."""
    try:
        print(str(s).encode("ascii", "backslashreplace").decode("ascii"), flush=True)
    except (OSError, ValueError):
        pass


def main(argv):
    t0 = time.time()
    if len(argv) < 3 or argv[1].startswith("--") or argv[2].startswith("--"):
        say(__doc__)
        return 2
    out_path = Path(argv[2])
    meta = {"version": VERSION, "argv": argv[1:], "numpy": np.__version__,
            "lines": {"H4": SEL_LINE, "E1": E1_LINE, "undefined_max": UNDEF_MAX, "H3": [ADD_LO, ADD_HI], "H1": RHO_LINE,
                      "useful_rho": USEFUL_RHO, "same_audio_max": SAME_AUDIO_MAX, "boot_min": BOOT_MIN}}
    try:
        meta["self_sha256"] = sha256(__file__)
        val = options(argv[3:]).get
        B, seed = int(val("--boot", 2000)), int(val("--seed", 20261223))
        if B < 1:
            raise ValueError(f"--boot must be positive, got {B}")
        meta.update(bootstrap=B, seed=seed)
        meta["map_sha256"] = sha256(argv[1])
        out = run(argv[1], B, seed, {"root": val("--root"), "refs": val("--refs"), "e1_control": val("--e1-control"),
                                         "g2_map": val("--g2-map")})
    except Exception as e:  # noqa: BLE001  (the gate must get a JSON, never a crash)
        out = {"status": "ERROR", "e1_go": False, "file_hashes_verified": False, "reason": f"analysis failed: {type(e).__name__}: {e}",
               "traceback": traceback.format_exc()[-3000:]}
    out["e1_reason"] = out["reason"]
    out["meta"] = dict(meta, seconds=round(time.time() - t0, 1))
    try:
        out = clean(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
        tmp.replace(out_path)
    except Exception as e:  # noqa: BLE001
        say(f"could not write {out_path}: {type(e).__name__}: {e}")
        return 0
    say(json.dumps({k: out.get(k) for k in ("status", "e1_go", "reason", "overall")}, ensure_ascii=True))
    if out["status"] == "OK":
        for c, r in out["checkpoints"].items():
            dl = r["delta"]
            say("%-12s dM3 full %+.3f low06 %+.3f | dC full %+.0f low06 %+.0f | %s" % (
                c, dl["full"]["m3"]["value"], dl["low06"]["m3"]["value"], dl["full"]["cen"]["value"], dl["low06"]["cen"]["value"], r["labels"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
