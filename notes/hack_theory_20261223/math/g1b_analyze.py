#!/usr/bin/env python3
"""G1b noise-and-regenerate audit: pre-registered analysis (G1B_PREREG.md v2.2, sections 3-6).

  python g1b_analyze.py --pool POOL.csv --g1b G1B.csv --colmap g1b_colmap.json --out OUTDIR [--boot 10000] [--seed 20261225]
  python g1b_analyze.py --selftest

Python >= 3.10, numpy and the standard library only. "sec. N" in a comment = section N of G1B_PREREG.md.
"""
import argparse
import csv
import datetime
import hashlib
import itertools
import json
import platform
import sys
from pathlib import Path

import numpy as np

# ===================================================================================================================
# FROZEN CONSTANTS (G1B_PREREG.md sections 3-6). Echoed into the output.
# ===================================================================================================================
C = {
    # sec. 3: design
    "n_prompts": 48, "n_pool": 32, "n_trunk": 4, "levels": [0.8, 0.6, 0.4],
    "sde_level": 0.6, "n_sde_trunk": 2, "n_branch": 2,
    # sec. 4: exp selection function, om4, bootstrap
    "eta_target_gain": 0.6072979553, "eta_bracket": [0.0, 20.0], "eta_tol": 1e-10,
    "om4_eps": 1e-4, "om4_clip": 5.0,
    "boot": 10000, "seed": 20261225, "unstable_fraction": 0.01,
    # sec. 5: G2 gate fractions [value, lower, upper]
    "g2": {
        "high06": {"m3": [0.9613860666, 0.9499282298, 0.9714638877],
                   "centroid": [0.9695750256, 0.9649142868, 0.9740001389]},
        "low04": {"m3": [0.0124405260, 0.0051558292, 0.0200266329],
                  "centroid": [0.0125803199, 0.0105904979, 0.0145636954]},
        "low06": {"m3": [0.0438037593, 0.0315417999, 0.0586239772],
                  "centroid": [0.0404017873, 0.0346156890, 0.0462339649]},
        "low08": {"m3": [0.2089156041, 0.1580719995, 0.2635986822],
                  "centroid": [0.1626097509, 0.1390089069, 0.1869821997]},
    },
    "se_divisor": 3.92,
    "additivity_defect_m3": [0.005, -0.010, 0.022],
    # sec. 5: bounds on R^2_r(t) derived from G2
    "r2_upper": {
        "U_tilt": {"0.4": 0.9871, "0.6": 0.9425, "0.8": 0.7730},
        "U_nft_bg0.3": {"0.4": 0.9531, "0.6": 0.8442, "0.8": 0.5931},
        "U_nft_bg1": {"0.4": 0.9671, "0.6": 0.8721, "0.8": 0.6233},
        "U_nft_bg3": {"0.4": 0.9779, "0.6": 0.9035, "0.8": 0.6721},
    },
    "r2_lower": {
        "L_low": {"0.4": 0.9603478, "0.6": 0.8861888, "0.8": 0.5422869},
        "L_direct": {"0.6": 0.9023636},
    },
    # sec. 5: the same for the R^2 of the om4 reward, kappa^2 times the bounds above (only t = 0.6 enters a label)
    "kappa": 0.945496, "kappa2": 0.893964,
    "r2_lower_om4": {
        "L_low_om": {"0.4": 0.8585164, "0.6": 0.7922209, "0.8": 0.4847850},
        "L_direct_om": {"0.6": 0.8066806},
    },
    # sec. 6: decision rules
    "c1_max_abs_mean": 0.35, "c1_var_range": [0.55, 1.60], "c2_min_complete": 0.95,
    "flag_shift": 0.25, "flag_ratio_range": [0.80, 1.25], "z_crit": 1.96,
}
# ===================================================================================================================
# END OF FROZEN CONSTANTS
# ===================================================================================================================

LEVELS = C["levels"]
LK = [f"{t:.1f}" for t in LEVELS]                      # level keys "0.8", "0.6", "0.4"
PROMPTS = [f"x_dev_{i:03d}" for i in range(C["n_prompts"])]
LB = f"{C['sde_level']:.1f}"                             # level key of Part B, "0.6"
DECISION = ("lin", "exp", "om4")                       # sec. 4: decision weights
SELECTIONS = DECISION + ("eqp",)                       # eqp: sensitivity only, in no rule
KINDS = ("trunk", "ode", "sde")


class InputError(Exception):
    """Input violates the pre-registered layout; the program exits with code 2."""


# ---------------------------------------------------------------------------------------------------- input (sec. 3)
def _read_csv(path, needed):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rd = csv.DictReader(fh)
        header = rd.fieldnames or []
        miss = [c for c in needed if c not in header]
        if miss:
            raise InputError(f"{path}: missing columns {miss}; found {header}")
        rows = list(rd)
    for i, r in enumerate(rows, start=2):
        if None in r or None in r.values():
            raise InputError(f"{path} line {i}: number of fields differs from the header")
    return rows


def _num(s, what):
    try:
        v = float(s)
    except (TypeError, ValueError):
        v = float("nan")
    if not np.isfinite(v):
        raise InputError(f"{what}: not a finite number: {s!r}")
    return v


def _index(s, n, what):
    v = _num(s, what)
    if v != int(v) or not 0 <= int(v) < n:
        raise InputError(f"{what}: {s!r} is not an index in 0..{n - 1}")
    return int(v)


def load_pool(path, colmap):
    """sec. 3 'Existing data used': rows model == base of the 48 prompts, exactly 32 clips each."""
    m = colmap["pool"]
    rows = _read_csv(path, [m[k] for k in ("prompt_id", "k", "model", "m3", "centroid_hz")])
    per = {p: {} for p in PROMPTS}
    for r in rows:
        p = r[m["prompt_id"]].strip()
        if r[m["model"]].strip() != "base" or p not in per:
            continue
        k = int(_num(r[m["k"]], f"pool {p} k"))
        if k in per[p]:
            raise InputError(f"pool: duplicate row prompt {p} k {k}")
        per[p][k] = (_num(r[m["m3"]], f"pool {p} k{k} m3"), _num(r[m["centroid_hz"]], f"pool {p} k{k} centroid"))
    bad = {p: len(v) for p, v in per.items() if len(v) != C["n_pool"]}
    if bad:
        raise InputError(f"pool: need exactly {C['n_pool']} base rows for each of {C['n_prompts']} prompts; wrong: {bad}")
    a = np.array([[per[p][k] for k in sorted(per[p])] for p in PROMPTS])
    return a[..., 0], a[..., 1]


def load_g1b(path, colmap):
    """sec. 3 design and appendix layout. Returns score arrays (NaN = not usable: missing or silent) and clip counts.
    Shapes: trunk (P, 4), ode (P, 4, 3 levels), sde (P, 2 trunks, 2 branches; t = 0.6 only)."""
    g = colmap["g1b"]
    m = g["columns"]
    need = ("prompt_id", "kind", "trunk", "t_start", "branch", "m3", "centroid_hz", "silent")
    lack = [k for k in need if k not in m]
    if lack:
        raise InputError(f"colmap: g1b columns not mapped: {lack}")
    rows = _read_csv(path, [m[k] for k in need])
    kinds = {}
    for logical in KINDS:
        v = g["kind_values"][logical]
        for x in (v if isinstance(v, list) else [v]):
            kinds[str(x).strip()] = logical
    norm = lambda x: str(x).strip().lower()
    values = lambda k: {norm(x) for x in g[k]}
    silent_vals, loud_vals = values("silent_values"), values("not_silent_values")
    trunk_t, trunk_b = values("trunk_t_start_values"), values("trunk_branch_values")
    if silent_vals & loud_vals:
        raise InputError("colmap: a value is in both silent_values and not_silent_values")

    P, J, L, JB, B = C["n_prompts"], C["n_trunk"], len(LEVELS), C["n_sde_trunk"], C["n_branch"]
    arr = {"trunk": np.full((P, J, 2), np.nan), "ode": np.full((P, J, L, 2), np.nan), "sde": np.full((P, JB, B, 2), np.nan)}
    cnt = lambda: {"trunk": {"trunk": 0}, "ode": dict.fromkeys(LK, 0), "sde": {LB: 0}}
    present, silent = cnt(), cnt()
    pidx = {p: i for i, p in enumerate(PROMPTS)}
    seen = set()
    for i, r in enumerate(rows, start=2):
        w = f"g1b line {i}"
        p = r[m["prompt_id"]].strip()
        if p not in pidx:
            raise InputError(f"{w}: unknown prompt {p!r}")
        kind = kinds.get(r[m["kind"]].strip())
        if kind is None:
            raise InputError(f"{w}: unknown kind {r[m['kind']]!r}")
        key = (pidx[p], _index(r[m["trunk"]], J, f"{w} trunk index"))
        if kind == "trunk":
            level = "trunk"
            if norm(r[m["t_start"]]) not in trunk_t:
                raise InputError(f"{w}: unknown t_start {r[m['t_start']]!r} on a trunk row")
            if norm(r[m["branch"]]) not in trunk_b:
                raise InputError(f"{w}: unexpected branch {r[m['branch']]!r} on a trunk row")
        else:
            t = round(_num(r[m["t_start"]], f"{w} t_start"), 2)
            if t not in LEVELS:
                raise InputError(f"{w}: unknown level t_start = {r[m['t_start']]!r}")
            level = f"{t:.1f}"
            b = _index(r[m["branch"]], 1 if kind == "ode" else B, f"{w} branch")
            if kind == "ode":
                key += (LEVELS.index(t),)
            else:
                if level != LB or key[1] >= JB:
                    raise InputError(f"{w}: unexpected sde row at level {level}, trunk {key[1]}"
                                     f" (sde only at level {LB}, trunks 0..{JB - 1})")
                key += (b,)
        if (kind, key) in seen:
            raise InputError(f"{w}: duplicate clip {kind} {p} {key[1:]}")
        seen.add((kind, key))
        present[kind][level] += 1
        s = norm(r[m["silent"]])
        if s in silent_vals:
            silent[kind][level] += 1
            continue                                   # not usable (sec. 4); its scores are not read and may be non-finite
        if s not in loud_vals:
            raise InputError(f"{w}: silent flag {r[m['silent']]!r} is in neither silent_values nor not_silent_values")
        arr[kind][key] = (_num(r[m["m3"]], f"{w} m3"), _num(r[m["centroid_hz"]], f"{w} centroid"))
    data = {}
    for kind, a in arr.items():
        data[f"{kind}_r"], data[f"{kind}_c"] = a[..., 0], a[..., 1]
    expected = {"trunk": {"trunk": P * J}, "ode": dict.fromkeys(LK, P * J), "sde": {LB: P * JB * B}}
    counts = {"rows": len(rows), "by_kind_and_level": {k: {lv: {   # sec. 4: unusable clips per kind and level
        "expected": n, "missing": n - present[k][lv], "silent": silent[k][lv],
        "unusable": n - present[k][lv] + silent[k][lv]} for lv, n in d.items()} for k, d in expected.items()}}
    return data, counts


# ------------------------------------------------------------------------------------- selection functions (sec. 4)
def solve_eta(pool_r, target=C["eta_target_gain"]):
    """sec. 4 'exp': eta* with mean_p[ sum r e^{eta r}/sum e^{eta r} - mu_p ] = target; bisection on [0, 20], tol 1e-10."""
    d = pool_r - pool_r.mean(1, keepdims=True)

    def gain(eta):
        w = np.exp(eta * (d - d.max(1, keepdims=True)))
        return float(((d * w).sum(1) / w.sum(1)).mean())

    lo, hi = C["eta_bracket"]
    if not gain(lo) <= target <= gain(hi):
        raise InputError(f"eta*: target gain {target} is not reached on [{lo}, {hi}] (gain({hi}) = {gain(hi):.4f})")
    while hi - lo > C["eta_tol"]:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if gain(mid) < target else (lo, mid)
    eta = 0.5 * (lo + hi)
    return eta, gain(eta)


_TRIPLES = {}


def _triples(n):
    if n not in _TRIPLES:
        t = np.array(list(itertools.combinations(range(n), 3)))
        _TRIPLES[n] = (t, np.stack([(t != k).all(1) for k in range(n)]))
    return _TRIPLES[n]


def om4_prompt(pool, x):
    """sec. 4 'om4' for one prompt: om_p at the values x (triples of all n pool clips; NaN stays NaN) and the
    leave-one-out values om_p^{(-k)}(r_k) of the pool clips (triples of the other n - 1 clips)."""
    trip, keep = _triples(len(pool))
    centre = pool.mean()
    g = (pool - centre)[trip]
    m3 = g.mean(1)
    ss3 = ((g - m3[:, None]) ** 2).sum(1)

    def adv(v):                                        # group {v, triple}: v - mean4 = 3/4 (v - m3); var4 = ss3/4 + 3/16 (v - m3)^2
        dv = (v - centre)[:, None] - m3[None]
        a = 0.75 * dv / (np.sqrt(ss3 / 4 + 3 / 16 * dv * dv) + C["om4_eps"])
        return np.clip(a, -C["om4_clip"], C["om4_clip"])

    return adv(x).mean(1), (adv(pool) * keep).sum(1) / keep.sum(1)


# ------------------------------------------------------------------------------------------ per-prompt sums (sec. 4)
def per_prompt(pool_r, pool_c, data, eta=None, om4=True):
    """Per-prompt sums of everything that enters sec. 4. A bootstrap resample is a re-weighting of these rows, so all
    clips of a prompt (pool, trunks, cells) move together. eta*, Z_p and om_p are fixed here, on the full pool."""
    P, n = pool_r.shape
    JB, B = data["sde_r"].shape[1:]
    assert B == 2, "the formulas of sec. 4 Part B are written for two branches"
    mu, muc = pool_r.mean(1), pool_c.mean(1)
    Vr, Vc = pool_r.var(1, ddof=1), pool_c.var(1, ddof=1)
    ex = lambda a, k: a.reshape((P,) + (1,) * k)
    # deviations from the pool mean: rt, ro, rs_b, ct, co, cs_b
    rt, ct = data["trunk_r"] - ex(mu, 1), data["trunk_c"] - ex(muc, 1)
    ro, co = data["ode_r"] - ex(mu, 2), data["ode_c"] - ex(muc, 2)
    rs, cs = data["sde_r"] - ex(mu, 2), data["sde_c"] - ex(muc, 2)
    nz = lambda a, ok: np.where(ok, a, 0.0)

    s = {"P": np.ones(P), "Vr": Vr, "Vc": Vc,
         "Ccr": ((pool_c - ex(muc, 1)) * (pool_r - ex(mu, 1))).sum(1) / (n - 1)}
    # C1 (sec. 4 and 6): every usable trunk
    ok = np.isfinite(rt)
    s["c1_n"], s["c1_z"], s["c1_rt2"] = ok.sum(1), nz(rt / np.sqrt(ex(Vr, 1)), ok).sum(1), nz(rt ** 2, ok).sum(1)

    # selection weights w_pj (sec. 4)
    W = {"lin": rt, "eqp": rt / ex(Vr, 1)}
    if eta is not None:
        Zp = np.exp(eta * (pool_r - ex(mu, 1))).mean(1)
        W["exp"] = np.exp(eta * rt) / ex(Zp, 1) - 1
    if om4:
        flat = data["sde_r"].reshape(P, -1)
        res = [om4_prompt(pool_r[p], np.concatenate([data["trunk_r"][p], flat[p]])) for p in range(P)]
        o, loo = np.stack([a for a, _ in res]), np.stack([b for _, b in res])
        o = o - loo.mean(1, keepdims=True)
        ot, os_ = o[:, :rt.shape[1]], o[:, rt.shape[1]:].reshape(rs.shape)
        s["Vo"] = loo.var(1, ddof=1) * ((n - 1) / n) ** 2          # sec. 4: normaliser of the om4 reward
        W["om4"] = ot

    for l, lk in enumerate(LK):
        # Part A: complete = trunk and ODE clip usable
        r1, c1 = ro[:, :, l], co[:, :, l]
        ok = np.isfinite(rt) & np.isfinite(r1)
        s[f"A{lk}_n"] = ok.sum(1)
        for sel, w in W.items():
            for y, yo, yt in (("r", r1, rt), ("c", c1, ct)):
                s[f"A{lk}_{sel}_{y}_num"] = nz(yo * w, ok).sum(1)
                s[f"A{lk}_{sel}_{y}_den"] = nz(yt * w, ok).sum(1)
        s[f"A{lk}_ro2"], s[f"A{lk}_rt2"] = nz(r1 ** 2, ok).sum(1), nz(rt ** 2, ok).sum(1)
        s[f"A{lk}_dr"], s[f"A{lk}_dc"] = nz(r1 - rt, ok).sum(1), nz(c1 - ct, ok).sum(1)

    # Part B (t = 0.6, trunks 0 and 1): complete = trunk and both SDE clips usable
    rb, cb = rt[:, :JB], ct[:, :JB]
    ok = np.isfinite(rb) & np.isfinite(rs).all(-1)
    s["B_n"] = ok.sum(1)
    for q, xt, xs in [("r", rb, rs), ("c", cb, cs)] + ([("o", ot[:, :JB], os_)] if om4 else []):
        m = xs.mean(-1)
        z = xt - m
        allv = np.concatenate([xt[..., None], xs], -1)
        for name, v in (("W", (xs[..., 0] - xs[..., 1]) ** 2 / 2), ("z2", z ** 2), ("S", allv.var(-1, ddof=1)),
                        ("tm", xt * m), ("mz", -z), ("s2", (xs ** 2).mean(-1))):
            s[f"B_{q}_{name}"] = nz(v, ok).sum(1)
    ds, dc = rs[..., 0] - rs[..., 1], cs[..., 0] - cs[..., 1]
    s["B_dcdr"], s["B_dr2"] = nz(dc * ds, ok).sum(1), nz(ds ** 2, ok).sum(1)
    return {k: np.asarray(v, float) for k, v in s.items()}


# ------------------------------------------------------------------------------------------------ estimators (sec. 4)
def estimators(S, n, sels=SELECTIONS, om4=True):
    """S: name -> array over resamples of summed per-prompt quantities. Returns name -> (values, [denominators])."""
    E = {}
    corr = lambda q: q + (q - 1) / n                   # sec. 4: removes the O(1/n) bias of centring with pool means
    Vbar = {"r": S["Vr"] / S["P"], "c": S["Vc"] / S["P"]}
    if om4:
        Vbar["o"] = S["Vo"] / S["P"]
    # C1 (sec. 6)
    E["C1_mean"] = (S["c1_z"] / S["c1_n"], [S["c1_n"]])
    E["C1_var"] = (S["c1_rt2"] / S["c1_n"] / Vbar["r"] - 1 / n, [S["c1_n"], S["Vr"]])
    pool_slope = S["Ccr"] / S["Vr"]
    E["pool_slope_hz_per_m3"] = (pool_slope, [S["Vr"]])
    for lk in LK:
        a = f"A{lk}_"
        nA = S[a + "n"]
        for sel in sels:                               # Part A: Qhat and Q
            for y in "rc":
                den = S[f"{a}{sel}_{y}_den"]
                qh = S[f"{a}{sel}_{y}_num"] / den
                E[f"Qhat_{y}|{sel}|{lk}"] = (qh, [den])
                E[f"Q_{y}|{sel}|{lk}"] = (corr(qh), [den])
        Qr, dQr = E[f"Q_r|lin|{lk}"]
        Qc, dQc = E[f"Q_c|lin|{lk}"]
        vrh = S[a + "ro2"] / S[a + "rt2"]
        VR = corr(vrh)
        E[f"VRhat|{lk}"] = (vrh, [S[a + "rt2"]])
        E[f"VR|{lk}"] = (VR, [S[a + "rt2"]])
        rho = Qr / np.sqrt(np.where(VR > 0, VR, np.nan))
        E[f"rho_r|{lk}"] = (rho, dQr + [VR])
        for sel in sels:                               # variance-normalised share; UNSTABLE if Q_r or VR is, or if VR <= 0
            q, dq = E[f"Q_r|{sel}|{lk}"]
            E[f"Qn_r|{sel}|{lk}"] = (q / np.sqrt(np.where(VR > 0, VR, np.nan)), dq + [S[a + "rt2"], VR])
        E[f"R2_lo|{lk}"] = (rho ** 2, dQr + [VR])      # lower bound of R^2_r(t)
        E[f"d_ode|{lk}"] = (S[a + "dr"] / nA / np.sqrt(Vbar["r"]), [nA, S["Vr"]])
        E[f"d_ode_centroid_hz|{lk}"] = (S[a + "dc"] / nA, [nA])
        E[f"K_hi|{lk}"] = (Qc / Qr, dQc + dQr + [Qr])
        E[f"K_lo|{lk}"] = ((1 - Qc) / (1 - Qr), dQc + dQr + [1 - Qr])
    for sel in sels:                                   # differences between levels (decision weights)
        if sel in DECISION:
            q = {lk: E[f"Q_r|{sel}|{lk}"] for lk in LK}
            E[f"DQ_hi|{sel}"] = (q["0.4"][0] - q["0.6"][0], q["0.4"][1] + q["0.6"][1])
            E[f"DQ_lo|{sel}"] = (q["0.6"][0] - q["0.8"][0], q["0.6"][1] + q["0.8"][1])
    nB = S["B_n"]
    for q, V in Vbar.items():                          # Part B, for M3 (r), centroid (c), om4 reward (o)
        b = f"B_{q}_"
        mW, mz2 = S[b + "W"] / nB, S[b + "z2"] / nB
        dn = [nB, V]
        E[f"R2_br_{q}|{LB}"] = (1 - mW / V, dn)
        E[f"R2_tr_{q}|{LB}"] = (1 - (mz2 - mW / 2) / V, dn)
        E[f"R2_ex_{q}|{LB}"] = (1 - S[b + "S"] / nB / V, dn)
        E[f"R2_cov_{q}|{LB}"] = (S[b + "tm"] / nB / V - 1 / n, dn)
        E[f"D_{q}|{LB}"] = (mz2 / (1.5 * mW), [nB, mW])
        E[f"d_sde_{q}|{LB}"] = (S[b + "mz"] / nB / np.sqrt(V), dn)
        E[f"TVR_{q}|{LB}"] = (S[b + "s2"] / nB / V - 1 / n, dn)
    # structure checks and within-branch slope (sec. 4)
    (R2, dR), (Qr, dQr), (lo, dlo) = E[f"R2_ex_r|{LB}"], E[f"Q_r|lin|{LB}"], E[f"R2_lo|{LB}"]
    E[f"T3|{LB}"] = (R2 - lo, dR + dlo)
    E[f"T4|{LB}"] = (Qr - R2, dR + dQr)
    ws = S["B_dcdr"] / S["B_dr2"]
    E[f"branch_slope_hz_per_m3|{LB}"] = (ws, [S["B_dr2"]])
    E[f"branch_slope_rel|{LB}"] = (ws / pool_slope, [S["B_dr2"], S["Vr"], pool_slope])
    return E


def bootstrap(per, n, boot, seed, sels=SELECTIONS, om4=True):
    """sec. 4 'Uncertainty': prompt bootstrap, percentile 95 % intervals, sd with ddof 1, UNSTABLE rule."""
    names = sorted(per)
    M = np.stack([per[k] for k in names], 1)
    P = len(M)
    idx = np.random.default_rng(seed).integers(0, P, size=(boot, P))
    cnt = np.zeros((boot, P))
    np.add.at(cnt, (np.arange(boot)[:, None], idx), 1.0)
    T = np.vstack([M.sum(0), cnt @ M])                 # row 0 = the data themselves
    with np.errstate(all="ignore"):
        E = estimators({k: T[:, i] for i, k in enumerate(names)}, n, sels, om4)
    out = {}
    for name, (v, dens) in E.items():
        bv = v[1:]
        good = np.isfinite(bv)
        bad = ~good
        for d in dens:                                 # sec. 4: zero, or opposite sign to the full-sample denominator
            bad = bad | ~(d[1:] * np.sign(d[0]) > 0)
        unstable = bad.mean() > C["unstable_fraction"]
        out[name] = {"value": _f(v[0]), "boot_sd": _f(bv[good].std(ddof=1)) if good.sum() > 1 else None,
                     "ci95": None if unstable else [_f(x) for x in np.percentile(bv[good], [2.5, 97.5])],
                     "frac_denominator_zero_or_sign_change": float(bad.mean()), "tag": "UNSTABLE" if unstable else None}
    return out


def _f(x):
    x = float(x)
    return x if np.isfinite(x) else None


# -------------------------------------------------------------------------------------------- decision rules (sec. 6)
def g2_share(gate, quantity):
    """sec. 5: the adapter's share above t (high gate: its fraction; low gate: 1 - fraction) and se_G2."""
    v, lo, hi = C["g2"][gate][quantity]
    return 1 - v if gate.startswith("low") else v, (hi - lo) / C["se_divisor"]


def z_value(est, ref, se):
    """sec. 6 P1: z_w = (Q - ref)/sqrt(sd_boot^2 + se_G2^2); None if it cannot be computed."""
    if est["value"] is None or est["boot_sd"] is None:
        return None
    return (est["value"] - ref) / float(np.sqrt(est["boot_sd"] ** 2 + se ** 2))


def joint_label(z, unstable=False):
    """sec. 6 P1: label rule L over the z values of the three decision weights; NO_TEST if one of them is UNSTABLE."""
    assert len(z) == 3
    if unstable or any(x is None for x in z):
        return "NO_TEST"
    if all(x < -C["z_crit"] for x in z):
        return "ADAPTER_ABOVE_SELECTION"
    if all(x > C["z_crit"] for x in z):
        return "ADAPTER_BELOW_SELECTION"
    if all(abs(x) <= C["z_crit"] for x in z):
        return "SELECTION_CONSISTENT"
    return "WEIGHT_DEPENDENT"


def _with_suffix(label, reasons, valid):
    """Label with suffix _A1FLAG if there is a reason; UNTESTABLE (no suffix) if a validity check failed."""
    if not valid:
        return {"label": "UNTESTABLE", "label_without_suffix": "UNTESTABLE", "suffix_reasons": []}
    return {"label": label + ("_A1FLAG" if reasons else ""), "label_without_suffix": label, "suffix_reasons": reasons}


def _a1_reasons(a1_flag, vr):
    """sec. 6: the suffix reasons shared by the P1 rule, the P1n rule and R3_CHECK (a missing interval does not contain 1)."""
    why = ["A1_ODE is raised at this level"] if a1_flag else []
    if vr["ci95"] is None or not vr["ci95"][0] <= 1 <= vr["ci95"][1]:
        why.append("the 95 % interval of VR does not contain 1")
    return why


def compare(q, qn, vr, a1_flag, ref, se, valid=True):
    """sec. 6: the P1 rule and the P1n rule at one level. q, qn: weight -> estimate dict of Q_r and Qn_r; vr: estimate dict
    of VR; a1_flag: A1_ODE of the level; ref, se: adapter share above t and its se. eqp enters no rule. Returns the
    numbers, the label of the P1 rule ("label") and of the P1n rule ("P1n"). A label refers to the share above t."""
    per = {w: {"Q": q[w]["value"], "ci95": q[w]["ci95"], "sd_boot": q[w]["boot_sd"], "z": z_value(q[w], ref, se), "tag": q[w]["tag"],
               "Qn": qn[w]["value"], "Qn_ci95": qn[w]["ci95"], "Qn_sd_boot": qn[w]["boot_sd"], "zn": z_value(qn[w], ref, se),
               "Qn_tag": qn[w]["tag"]} for w in q}
    rule = lambda z, tag: joint_label([per[w][z] for w in DECISION], any(per[w][tag] == "UNSTABLE" for w in DECISION))
    lab, labn = rule("z", "tag"), rule("zn", "Qn_tag")
    why, whyn = _a1_reasons(a1_flag, vr), _a1_reasons(a1_flag, vr)
    if lab in ("ADAPTER_ABOVE_SELECTION", "ADAPTER_BELOW_SELECTION") and labn != lab:
        why.append(f"not reproduced by the variance-normalised shares (their label: {labn})")
    return {"adapter_share_above_t": ref, "se_G2": se, "weights": per, "VR": vr, **_with_suffix(lab, why, valid),
            "P1n": _with_suffix(labn, whyn, valid)}


def decide_p1(q, qn, vr, a1_flag, valid=True):
    """sec. 6 P1 and P1n at t = 0.6 against high06, with L_min and R3_CHECK."""
    r = compare(q, qn, vr, a1_flag, *g2_share("high06", "m3"), valid)
    cis = [r["weights"][w]["ci95"] for w in DECISION]
    r["L_min"] = None if None in cis else min(c[0] for c in cis)
    x = r["weights"]["om4"]
    above = lambda z, tag: z is not None and tag != "UNSTABLE" and z > C["z_crit"]
    lab = "NO_TEST" if x["tag"] == "UNSTABLE" or x["z"] is None else "REJECTED" if above(x["z"], None) else "NOT_REJECTED"
    why = _a1_reasons(a1_flag, vr)
    if lab == "REJECTED" and not above(x["zn"], x["Qn_tag"]):
        why.append("zn_om4 is not > 1.96")
    r["R3_CHECK"] = _with_suffix(lab, why, valid)
    return r


def _no_test(ests):
    return any(x["ci95"] is None for x in ests)          # an estimate has no interval exactly if it is UNSTABLE


def decide_upper(ests, bound, valid=True):
    """sec. 6 P2, U bounds: REJECTED if the lower interval end of one of the statistics exceeds the bound."""
    if not valid:
        return "UNTESTABLE"
    if _no_test(ests):
        return "NO_TEST"
    return "REJECTED" if any(x["ci95"][0] > bound for x in ests) else "NOT_REJECTED"


def decide_lower(respect, below, bound, blocked, valid=True):
    """sec. 6 P2, L bounds. RESP: a lower interval end of the statistics in respect is >= bound. BEL (below not empty, i.e.
    t = 0.6): all upper ends of the statistics in below are < bound and not blocked (blocked: T3_VIOLATED or A1_SDE is raised,
    or T3 has no interval)."""
    if not valid:
        return "UNTESTABLE"
    if _no_test(respect + below):
        return "NO_TEST"
    resp = any(x["ci95"][0] >= bound for x in respect)
    bel = bool(below) and not blocked and all(x["ci95"][1] < bound for x in below)
    return "OPEN_CONFLICT" if resp and bel else "RESPECTED" if resp else "BELOW" if bel else "OPEN"


def decide_t4(est, valid=True):
    """sec. 6 P2: T4 HOLDS / VIOLATED / OPEN."""
    if not valid:
        return "UNTESTABLE"
    if _no_test([est]):
        return "NO_TEST"
    return "HOLDS" if est["ci95"][0] > 0 else "VIOLATED" if est["ci95"][1] < 0 else "OPEN"


def ratio_off(ci):
    """sec. 6 flags: interval entirely outside [0.80, 1.25], or no interval."""
    lo, hi = C["flag_ratio_range"]
    return ci is None or ci[0] > hi or ci[1] < lo


def decide_flags(e):
    """sec. 6 flags. e: name -> estimate dict."""
    shift = lambda k: e[k]["value"] is None or abs(e[k]["value"]) > C["flag_shift"]
    below0 = lambda k: e[k]["ci95"] is not None and e[k]["ci95"][1] < 0
    dn = [f"{d}|{w}" for w in DECISION for d in ("DQ_hi", "DQ_lo")]
    dq = [k for k in dn if below0(k)]
    used = [f"VR|{lk}" for lk in LK] + [f"TVR_r|{LB}", f"D_r|{LB}", f"T3|{LB}"] + dn
    return {"A1_ODE": {lk: bool(shift(f"d_ode|{lk}") or ratio_off(e[f"VR|{lk}"]["ci95"])) for lk in LK},
            "A1_SDE": bool(shift(f"d_sde_r|{LB}") or ratio_off(e[f"TVR_r|{LB}"]["ci95"]) or ratio_off(e[f"D_r|{LB}"]["ci95"])),
            "T3_VIOLATED": bool(below0(f"T3|{LB}")),
            "Q_NOT_MONOTONE": {w: any(k.endswith("|" + w) for k in dq) for w in DECISION}, "Q_NOT_MONOTONE_where": dq,
            "missing_intervals": [k for k in used if e[k]["ci95"] is None]}


def decide_validity(c1_mean, c1_var, n_a, n_b, cells_a, cells_b):
    """sec. 6 C1 and C2. n_a: level -> complete part-A cells; n_b: complete part-B cells."""
    lo, hi = C["c1_var_range"]
    c1 = c1_mean is not None and c1_var is not None and abs(c1_mean) <= C["c1_max_abs_mean"] and lo <= c1_var <= hi
    c2 = all(v / cells_a >= C["c2_min_complete"] for v in n_a.values()) and n_b / cells_b >= C["c2_min_complete"]
    return {"C1": {"pass": bool(c1), "mean_std_dev": c1_mean, "variance_ratio": c1_var},
            "C2": {"pass": bool(c2), "complete_A": n_a, "cells_A_per_level": cells_a, "complete_B": n_b, "cells_B": cells_b},
            "valid": bool(c1 and c2)}


# --------------------------------------------------------------------------------------------------------- analysis
def analyse(pool_r, pool_c, data, boot=C["boot"], seed=C["seed"]):
    if not (pool_r.var(1) > 0).all():
        raise InputError("pool: a prompt has zero M3 variance")
    n = pool_r.shape[1]
    eta, gain = solve_eta(pool_r)
    per = per_prompt(pool_r, pool_c, data, eta)
    e = bootstrap(per, n, boot, seed)
    val = decide_validity(e["C1_mean"]["value"], e["C1_var"]["value"], {lk: int(per[f"A{lk}_n"].sum()) for lk in LK},
                          int(per["B_n"].sum()), data["trunk_r"].size, data["sde_r"][..., 0].size)
    ok = val["valid"]
    flags = decide_flags(e)
    at = lambda lk: ({w: e[f"Q_r|{w}|{lk}"] for w in SELECTIONS}, {w: e[f"Qn_r|{w}|{lk}"] for w in SELECTIONS}, e[f"VR|{lk}"],
                     flags["A1_ODE"][lk])
    p1 = decide_p1(*at("0.6"), ok)

    # secondary comparisons (sec. 6): share above t from the low gates, P1 rule ("label") and P1n rule ("P1n")
    sec = {lk: {"gate": gate, **compare(*at(lk), *g2_share(gate, "m3"), ok)}
           for gate, lk in (("low04", "0.4"), ("low06", "0.6"), ("low08", "0.8"))}
    cen = []                                           # centroid: numbers only, no verdict
    for gate, lk in (("high06", "0.6"), ("low04", "0.4"), ("low06", "0.6"), ("low08", "0.8")):
        x, (ref, se) = e[f"Q_c|lin|{lk}"], g2_share(gate, "centroid")
        cen.append({"gate": gate, "level": lk, "Q_c": x["value"], "ci95": x["ci95"], "sd_boot": x["boot_sd"], "tag": x["tag"],
                    "adapter_share_above_t": ref, "se_G2": se, "z": z_value(x, ref, se), "label": "NOT_INTERPRETED"})

    # P2 (sec. 6)
    blocked = flags["T3_VIOLATED"] or flags["A1_SDE"] or e[f"T3|{LB}"]["ci95"] is None
    p2 = {}
    for lk in LK:
        lo, at6 = [e[f"R2_lo|{lk}"]], lk == LB
        tr, br = ([e[f"R2_tr_r|{lk}"]], [e[f"R2_br_r|{lk}"]]) if at6 else ([], [])
        p2[lk] = {"R2_lo": lo[0],
                  "upper": {m: {"bound": b[lk], "label": decide_upper(lo + tr, b[lk], ok)} for m, b in C["r2_upper"].items()},
                  "lower_reward": {m: {"bound": b[lk], "label": decide_lower(lo + tr, tr + br, b[lk], blocked, ok)}
                                   for m, b in C["r2_lower"].items() if lk in b}}
        if at6:
            tro, bro = [e[f"R2_tr_o|{lk}"]], [e[f"R2_br_o|{lk}"]]
            p2[lk]["lower_om4_reward"] = {m: {"bound": b[lk], "label": decide_lower(tro, tro + bro, b[lk], blocked, ok)}
                                          for m, b in C["r2_lower_om4"].items()}
            for q, name in (("r", "reward"), ("o", "om4_reward")):
                p2[lk][name] = {k: e[f"{k}_{q}|{lk}"] for k in ("R2_ex", "R2_tr", "R2_br")}
            p2[lk]["T4"] = decide_t4(e[f"T4|{lk}"], ok)
    return {"verdict": p1["label"], "validity": val, "flags": flags, "P1": p1, "secondary": sec, "secondary_centroid": cen,
            "P2": p2, "estimates": e, "eta": {"eta_star": eta, "gain_at_eta": gain, "target": C["eta_target_gain"]},
            "constants": C}


def summary(r):
    num = lambda v, d=3: "null" if v is None else f"{v:+.{d}f}"
    itv = lambda x, d=3: f"[{x['ci95'][0]:+.{d}f}, {x['ci95'][1]:+.{d}f}]" if x["ci95"] else f"[{x['tag'] or 'no interval'}]"
    s = lambda k: f"{num(r['estimates'][k]['value'])} {itv(r['estimates'][k])}"
    v, p, f = r["validity"], r["P1"], r["flags"]
    why = lambda x: f"; reasons: {'; '.join(x['suffix_reasons'])}" if x["suffix_reasons"] else ""
    L = [f"P1 (primary): {p['label']}{why(p)}",
         f"  adapter share above t = 0.6: {p['adapter_share_above_t']:.4f} (se {p['se_G2']:.4f}); VR(0.6) = {s('VR|0.6')}"]
    for w, q in p["weights"].items():
        nq = {"ci95": q["Qn_ci95"], "tag": q["Qn_tag"]}
        L += [f"  {w}: Q_r(0.6)  = {num(q['Q'], 4)} {itv(q, 4)} sd {num(q['sd_boot'], 4)} z  = {num(q['z'], 2)}"
              + ("  (sensitivity, in no rule)" if w == "eqp" else ""),
              f"       Qn_r(0.6) = {num(q['Qn'], 4)} {itv(nq, 4)} sd {num(q['Qn_sd_boot'], 4)} zn = {num(q['zn'], 2)}"]
    L += [f"  L_min = {num(p['L_min'], 4)}",
          f"P1n (secondary; conditional on A1 in the variance): {p['P1n']['label']}{why(p['P1n'])}",
          f"R3_CHECK: {p['R3_CHECK']['label']}{why(p['R3_CHECK'])}",
          f"C1 {'pass' if v['C1']['pass'] else 'FAIL'}: mean {num(v['C1']['mean_std_dev'])}, variance ratio {num(v['C1']['variance_ratio'])}"
          f" | C2 {'pass' if v['C2']['pass'] else 'FAIL'}: A " + ", ".join(f"{lk}: {x}" for lk, x in v["C2"]["complete_A"].items())
          + f" of {v['C2']['cells_A_per_level']}; B {v['C2']['complete_B']} of {v['C2']['cells_B']}",
          "Flags: " + (", ".join([f"A1_ODE({lk})" for lk in LK if f["A1_ODE"][lk]] + [k for k in ("A1_SDE", "T3_VIOLATED") if f[k]]
                                 + [f"Q_NOT_MONOTONE({x})" for x in f["Q_NOT_MONOTONE_where"]]) or "none")
          + (f"; flag statistics without interval: {', '.join(f['missing_intervals'])}" if f["missing_intervals"] else ""),
          f"eta* = {r['eta']['eta_star']:.6f}"]
    if "clips" in r:
        L.append("Unusable clips (missing + silent): " + ", ".join(
            f"{k}{'' if k == 'trunk' else ' ' + lv} {c['missing']}+{c['silent']}"
            for k, d in r["clips"]["by_kind_and_level"].items() for lv, c in d.items()))
    block = lambda rows: [f"  {name:20s} " + " | ".join(s(k) for k in keys) for name, keys in rows]
    for lk in LK:
        L.append(f"--- t = {lk}")
        L += block([("Q_r lin/exp", [f"Q_r|{q}|{lk}" for q in ("lin", "exp")]), ("Q_r om4/eqp", [f"Q_r|{q}|{lk}" for q in ("om4", "eqp")]),
                    ("Qn_r lin/exp", [f"Qn_r|{q}|{lk}" for q in ("lin", "exp")]), ("Qn_r om4/eqp", [f"Qn_r|{q}|{lk}" for q in ("om4", "eqp")]),
                    ("VR, rho_r", [f"VR|{lk}", f"rho_r|{lk}"]), ("R2_lo, d_ode", [f"R2_lo|{lk}", f"d_ode|{lk}"]),
                    ("Q_c lin, K_hi, K_lo", [f"Q_c|lin|{lk}", f"K_hi|{lk}", f"K_lo|{lk}"])])
        if lk == LB:
            L += block([("R2 ex/tr/br", [f"R2_{q}_r|{lk}" for q in ("ex", "tr", "br")]),
                        ("om4 R2 ex/tr/br", [f"R2_{q}_o|{lk}" for q in ("ex", "tr", "br")]),
                        ("centr. R2 ex/tr/br", [f"R2_{q}_c|{lk}" for q in ("ex", "tr", "br")]),
                        ("R2_cov, D, TVR", [f"R2_cov_r|{lk}", f"D_r|{lk}", f"TVR_r|{lk}"]),
                        ("d_sde, T3, T4", [f"d_sde_r|{lk}", f"T3|{lk}", f"T4|{lk}"]), ("branch slope / pool", [f"branch_slope_rel|{lk}"])])
        q = r["P2"][lk]
        for name in ("upper", "lower_reward", "lower_om4_reward"):
            if name in q:
                L.append(f"  P2 {name}: " + ", ".join(f"{m} {x['bound']:.4f} {x['label']}" for m, x in q[name].items()))
        if "T4" in q:
            L.append(f"  T4 {q['T4']}")
    L.append("Differences between levels (0.4 - 0.6 | 0.6 - 0.8)")
    L += block([(f"DQ {w}", [f"DQ_hi|{w}", f"DQ_lo|{w}"]) for w in DECISION])
    L.append("Secondary (first-order additivity assumed; every value and label refers to the share above t)")
    for lk, x in r["secondary"].items():
        L += [f"  M3 t = {lk} ({x['gate']}): adapter {x['adapter_share_above_t']:.4f}; P1 rule {x['label']}; P1n rule {x['P1n']['label']}",
              "    z / zn: " + ", ".join(f"{w} {num(q['z'], 2)} / {num(q['zn'], 2)}" for w, q in x["weights"].items())]
    L += [f"  centroid t = {x['level']} ({x['gate']}): Q_c {num(x['Q_c'])} {itv(x)}, adapter {x['adapter_share_above_t']:.4f},"
          f" z {num(x['z'], 2)}; {x['label']}" for x in r["secondary_centroid"]]
    return "\n".join(L)


# ------------------------------------------------------------------------- Gaussian-linear world (self-test and tests)
def simulate(rng, tau, a=-300.0, su=600.0, n=32, J=4, gamma=1.0, shrink=0.0, r_mean=0.0, c_mean=2000.0):
    """r = r_mean + x, c = c_mean + a x + u; x ~ N(0, tau_p^2), u ~ N(0, su^2). Both coordinates are noised, regenerated by
    their ODE map (3 levels), and at t = 0.6, trunks 0 and 1, from the same noised state by posterior draws with
    variance x gamma and conditional mean x (1 - shrink)."""
    tau = np.asarray(tau, float)
    P, JB = len(tau), C["n_sde_trunk"]
    sd = np.stack([tau, np.full(P, float(su))], -1)                      # (P, 2 coordinates)
    pool = rng.standard_normal((P, n, 2)) * sd[:, None]
    x0 = rng.standard_normal((P, J, 2)) * sd[:, None]
    ode = np.empty((P, J, len(LEVELS), 2))
    for l, t in enumerate(LEVELS):
        v = sd[:, None] ** 2
        D = (1 - t) ** 2 * v + t ** 2
        xt = (1 - t) * x0 + t * rng.standard_normal(x0.shape)
        ode[:, :, l] = xt * np.sqrt(v / D)
        if t == C["sde_level"]:
            mean, var = (1 - shrink) * (1 - t) * v / D * xt[:, :JB], gamma * v * t ** 2 / D
            sde = mean[:, :, None] + np.sqrt(var)[:, :, None] * rng.standard_normal((P, JB, 2, 2))
    r = lambda z: r_mean + z[..., 0]
    c = lambda z: c_mean + a * z[..., 0] + z[..., 1]
    d = {f"{k}_{q}": f(z) for k, z in (("trunk", x0), ("ode", ode), ("sde", sde)) for q, f in (("r", r), ("c", c))}
    return r(pool), c(pool), d


def selftest():
    rng = np.random.default_rng(1)
    tau = rng.uniform(0.4, 0.9, 600)
    pr, pc, d = simulate(rng, tau)
    r = analyse(pr, pc, d, boot=400, seed=2)
    e, truth = r["estimates"], {}
    for t, lk in zip(LEVELS, LK):
        R2 = (1 - t) ** 2 * tau ** 2 / ((1 - t) ** 2 * tau ** 2 + t ** 2)
        q, r2 = (tau ** 2 * np.sqrt(R2)).sum() / (tau ** 2).sum(), (tau ** 2 * R2).sum() / (tau ** 2).sum()
        truth.update({f"Q_r|lin|{lk}": q, f"Q_r|exp|{lk}": q, f"Q_r|om4|{lk}": (tau * np.sqrt(R2)).sum() / tau.sum(),
                      f"Q_r|eqp|{lk}": np.sqrt(R2).mean(), f"R2_lo|{lk}": q * q, f"VR|{lk}": 1, f"d_ode|{lk}": 0})
        truth.update({f"Qn_r|{w}|{lk}": truth[f"Q_r|{w}|{lk}"] for w in SELECTIONS})
        if lk == LB:
            truth.update({f"R2_{k}_r|{lk}": r2 for k in ("br", "tr", "ex", "cov")})
            truth.update({f"D_r|{lk}": 1, f"TVR_r|{lk}": 1, f"d_sde_r|{lk}": 0})
    bad = [f"{k}: {e[k]['value']:.4f} (truth {v:.4f})" for k, v in truth.items() if abs(e[k]["value"] - v) > 4.5 * e[k]["boot_sd"]]
    if not r["validity"]["valid"]:
        bad.append("validity checks failed on valid synthetic data")
    print("SELFTEST " + ("FAIL\n" + "\n".join(bad) if bad else f"PASS ({len(truth)} estimates within 4.5 bootstrap sd of the closed form)"))
    return 1 if bad else 0


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--pool", "--g1b", "--colmap", "--out"):
        ap.add_argument(a)
    ap.add_argument("--boot", type=int, default=C["boot"])
    ap.add_argument("--seed", type=int, default=C["seed"])
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not (a.pool and a.g1b and a.colmap and a.out):
        ap.error("--pool, --g1b, --colmap and --out are required")
    if a.boot < 2:
        ap.error("--boot must be at least 2")
    try:
        colmap = json.loads(Path(a.colmap).read_text(encoding="utf-8-sig"))
        pool_r, pool_c = load_pool(a.pool, colmap)
        data, counts = load_g1b(a.g1b, colmap)
        res = analyse(pool_r, pool_c, data, a.boot, a.seed)
    except (InputError, OSError, KeyError, ValueError) as err:         # ValueError covers JSON and decoding errors
        print(f"INPUT ERROR: {type(err).__name__}: {err}", file=sys.stderr)
        return 2
    res["clips"] = counts
    res["meta"] = {"argv": list(sys.argv[1:] if argv is None else argv), "boot": a.boot, "seed": a.seed,
                   "utc_time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="microseconds"),
                   "python": platform.python_version(), "numpy": np.__version__,
                   "sha256": {"script": sha256(__file__), "pool": sha256(a.pool), "g1b": sha256(a.g1b), "colmap": sha256(a.colmap)}}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(res, indent=1, sort_keys=True, allow_nan=False)
    (out / "g1b_result.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(summary(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
