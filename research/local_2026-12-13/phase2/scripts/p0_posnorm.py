"""P0: position-normalization candidates on logged reward groups (offline credit replay, NOT training).

Data: the 1,104 R0 groups (23 runs x early/late) of Codex's rollout capture, the full 640-update
logs of five s45/s46 runs, and the 24 R2 rounds (8 prompts x 4 samples) of the R2-A3 run.
Every candidate's local credit is compared (a) raw and (b) rescaled per group to the RMS of A6's
local credit, so that a method cannot look better merely because it shrinks the credit.
Constraint checks are on the local matrix before clipping (row sums = global preservation,
column sums = per-second zero sum) and on the final weights after clipping.
Reference implementation of the committed credit.py (TNFT 3a7abdf == HEAD for credit.py) is
used for A6, the repository's normalization="position", and the A8 joint mapping.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c2 import B, RES, finish, hb, write  # noqa: E402
import credit_ref as CR  # noqa: E402  (overnight copy of the committed credit.py)

torch.set_num_threads(2)
ROLL = B / "codex_independent_audit/advanced_2026-12-12/cluster_development_and_rollouts.json"
FULL = B / "overnight_local_2026-12-13/results/full_logs_s45_s46.json"
A, TB = 5.0, 24  # adv_clip, body/tail boundary (seconds)


def dc(m):
    """Double centering = orthogonal projection onto {row sums 0, column sums 0} (full mask)."""
    return m - m.mean(0, keepdims=True) - m.mean(1, keepdims=True) + m.mean()


def base(r):
    R = r.mean(1)
    sig = R.std() + 1e-4
    a = (R - R.mean()) / sig
    D = dc(r)
    s = np.sqrt(((r - r.mean(0, keepdims=True)) ** 2).mean(0))  # per-position population SD
    return a, sig, D, s


def cand(r, name):
    """Local credit (before strength) for each candidate; all exactly double-centred unless noted."""
    a, sig, D, s = base(r)
    sbar = np.sqrt((s ** 2).mean())
    eps = 1e-4
    if name == "A6":
        return D / sig
    if name == "PN_raw":  # divide columns, no re-centering: row sums broken
        return D / (s + eps)
    if name == "PN_repo":  # credit.py normalization="position": scale, then subtract row means
        L = D / (s + eps)
        return L - L.mean(1, keepdims=True)
    if name.startswith("PNpow"):  # shape family between A6 (beta=0) and PN (beta=1)
        b = float(name[5:])
        return dc(D / (s + eps) ** b)
    if name.startswith("PNshrink"):  # shrink per-position variance (G-1 dof) toward the group's pooled one
        k = float(name[8:])
        g = r.shape[0] - 1
        return dc(D / np.sqrt((g * s ** 2 + k * sbar ** 2) / (g + k)))
    if name == "PNsmooth5":  # moving-average (5 s, edge-renormalised) of the variance profile
        ker = np.ones(5)
        v = np.convolve(s ** 2, ker, "same") / np.convolve(np.ones_like(s), ker, "same")
        return dc(D / np.sqrt(v))
    if name == "PNrobust":  # mean absolute deviation scale (Gaussian-consistent)
        mad = np.abs(r - np.median(r, 0, keepdims=True)).mean(0) * np.sqrt(np.pi / 2)
        return dc(D / (mad + eps))
    if name == "PNfloor50":
        return dc(D / np.maximum(s, 0.5 * sbar))
    if name == "PNstable":  # Phase II candidate (patch): 5-s smoothed variance, floor (0.5 sbar)^2, exact DC
        ker = np.ones(5)
        v = np.convolve(s ** 2, ker, "same") / np.convolve(np.ones_like(s), ker, "same")
        return dc(D / np.sqrt(np.maximum(v, 0.25 * sbar ** 2)))
    if name == "PNregion":  # one scale for body, one for tail
        sc = np.where(np.arange(r.shape[1]) < TB, np.sqrt((s[:TB] ** 2).mean()), np.sqrt((s[TB:] ** 2).mean()))
        return dc(D / sc)
    raise ValueError(name)


NAMES = ["A6", "PN_raw", "PN_repo", "PNpow0.5", "PNpow0.75", "PNshrink3", "PNshrink10",
         "PNsmooth5", "PNrobust", "PNfloor50", "PNregion", "PNstable"]


def weights(r, L, lam=1.0, mapping="clip"):
    a, sig, D, s = base(r)
    wg = np.clip(0.5 + np.clip(a, -A, A) / (2 * A), 0, 1)
    tot = a[:, None] + lam * L
    if mapping == "clip":
        return np.clip(0.5 + tot / (2 * A), 0, 1), wg
    rt = torch.tensor(r)
    mask = torch.ones_like(rt, dtype=torch.bool)
    q = CR.normalized_mass(mask, None).to(rt.dtype)
    cand_ = 0.5 + torch.tensor(tot) / (2 * A)
    w, info = CR.joint_weights(torch.tensor(tot), torch.tensor(a), mask, None, cand_, torch.tensor(wg), q, A)
    return w.numpy(), wg


def stats(r, L, Lref, mapping="clip"):
    rms = np.sqrt((L ** 2).mean()) + 1e-12
    ref = np.sqrt((Lref ** 2).mean())
    Lm = L * ref / rms  # equal-RMS version
    w, wg = weights(r, Lm, 1.0, mapping)
    dev = w - wg[:, None]
    e = (Lm ** 2)
    a, sig, D, s = base(r)
    return {
        "rms_ratio": float(rms / ref),
        "tail_frac": float(e[:, TB:].sum() / e.sum()),
        "tail_frac_w": float((dev[:, TB:] ** 2).sum() / max((dev ** 2).sum(), 1e-18)),
        "row_viol": float(np.abs(L.mean(1)).max() / rms),
        "col_viol": float(np.abs(L.mean(0)).max() / rms),
        "pres_err": float(np.abs(w.mean(1) - wg).max()),
        "sat": float(((w <= 1e-6) | (w >= 1 - 1e-6)).mean()),
        "kurt_max": float(np.abs(L).max() / rms),
        "frac_gt4": float((np.abs(L) > 4 * rms).mean()),
        "s_min_ratio": float(s.min() / np.sqrt((s ** 2).mean())),
        # sign of the total per-second advantage vs the sign of the per-second group-centred reward
        # (identical for A6 at lambda=1 by Prop. 4); only where |r - mean_t| > 0.05
        "dir_disagree": float(((np.sign(a[:, None] + Lm) != np.sign(r - r.mean(0, keepdims=True)))
                               & (np.abs(r - r.mean(0, keepdims=True)) > 0.05)).mean()),
        "sat_raw": float(((weights(r, L, 1.0, "clip")[0] <= 1e-6) | (weights(r, L, 1.0, "clip")[0] >= 1 - 1e-6)).mean()),
    }


def noise_sens(r, name, rng, sd):
    L0 = cand(r, name)
    L1 = cand(r + rng.normal(0, sd, r.shape), name)
    n0 = np.linalg.norm(L0) + 1e-12
    return float(np.linalg.norm(L1 / np.linalg.norm(L1) * n0 - L0) / n0)


def bias_leverage(r, name, delta):
    """Add +delta to the tail seconds of sample 0 only (a systematic, sample-specific tail bias).
    Leverage = change in sample 0's mean tail weight per unit delta, at A6-matched RMS of the
    unbiased group; also its change in global weight (identical for all methods)."""
    L0 = cand(r, name)
    ref = np.sqrt((cand(r, "A6") ** 2).mean())
    k = ref / (np.sqrt((L0 ** 2).mean()) + 1e-12)  # fixed scale from the unbiased group
    rb = r.copy()
    rb[0, TB:] += delta
    w0, _ = weights(r, L0 * k)
    w1, _ = weights(rb, cand(rb, name) * k)
    return float((w1[0, TB:].mean() - w0[0, TB:].mean()) / delta), float((w1[0, :TB].mean() - w0[0, :TB].mean()) / delta)


def groups():
    d = json.loads(ROLL.read_text(encoding="utf-8"))["rollouts"]
    for run, v in d.items():
        if v["config"].get("prompts_per_update"):
            continue
        for stage in ("early", "tail"):
            for g in v[stage]:
                yield run, v["config"]["seed"], stage, np.array(g["r"], float)


def agg(rows, key):
    x = np.array([r[key] for r in rows])
    return {"mean": float(x.mean()), "p50": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max())}


def main():
    t0 = time.time()
    gs = list(groups())
    out = {"n_groups": len(gs), "note": "offline credit replay on logged rewards; not training"}
    rng = np.random.default_rng(0)
    per = {n: {"early": [], "tail": []} for n in NAMES + ["PN_repo_joint", "PN_repo_perm"]}
    seeds = {}
    for gi, (run, seed, stage, r) in enumerate(gs):
        hb(f"group {gi}")
        Lref = cand(r, "A6")
        for n in NAMES:
            L = cand(r, n)
            st = stats(r, L, Lref)
            st["noise05"] = noise_sens(r, n, rng, 0.05)
            st["noise10"] = noise_sens(r, n, rng, 0.10)
            st["bias_tail"], st["bias_body"] = bias_leverage(r, n, 1.0)
            per[n][stage].append(st)
            seeds.setdefault((n, seed), []).append(st["tail_frac"])
        Lp = cand(r, "PN_repo")
        per["PN_repo_joint"][stage].append(stats(r, Lp, Lref, mapping="joint"))
        perm = rng.permutation(r.shape[1])
        per["PN_repo_perm"][stage].append(stats(r, Lp[:, perm], Lref))
    keys = ["rms_ratio", "dir_disagree", "tail_frac", "tail_frac_w", "row_viol", "col_viol", "pres_err", "sat", "sat_raw",
            "kurt_max", "frac_gt4", "s_min_ratio", "noise05", "noise10", "bias_tail", "bias_body"]
    table = {}
    for n, st in per.items():
        for stage, rows in st.items():
            table[f"{n}|{stage}"] = {k: agg(rows, k) for k in keys if k in rows[0]}
    out["table"] = table
    out["per_seed_tail_frac"] = {f"{n}|{s}": float(np.mean(v)) for (n, s), v in seeds.items()}
    # stage trajectory on full logs: tail_frac per 80-update block
    full = json.loads(FULL.read_text(encoding="utf-8"))
    traj = {}
    for run, rows in full.items():
        for n in ("A6", "PN_repo", "PNshrink3", "PNpow0.5", "PNstable"):
            blocks = []
            for b in range(0, 640, 80):
                tf = []
                for j in rows[b:b + 80]:
                    r = np.array(j["r"], float)
                    L = cand(r, n)
                    e = L ** 2
                    tf.append(e[:, TB:].sum() / e.sum())
                blocks.append(float(np.mean(tf)) if tf else None)
            traj[f"{run}|{n}"] = blocks
    out["trajectory_tail_frac"] = traj
    # R2 rounds: per-prompt credit with batch normalisation (kappa_b = denom_b / denom_B, raw batch std)
    d = json.loads(ROLL.read_text(encoding="utf-8"))["rollouts"]
    r2 = []
    for run, v in d.items():
        if not v["config"].get("prompts_per_update"):
            continue
        Bp, G = v["config"]["prompts_per_update"], v["config"]["group_size"]
        for stage in ("early", "tail"):
            for g in v[stage]:
                rr = np.array(g["r"], float).reshape(Bp, G, -1)
                Rb = rr.mean(-1)
                denB = Rb.reshape(-1).std() + 1e-4
                for b in range(Bp):
                    den_b = Rb[b].std() + 1e-4
                    kap = den_b / denB
                    la6, lpn = cand(rr[b], "A6"), cand(rr[b], "PN_repo")
                    e6, ep = la6 ** 2, lpn ** 2
                    r2.append({"stage": stage, "kappa": kap, "a6_rms_batch": float(np.sqrt(e6.mean()) * kap),
                               "pn_rms_batch": float(np.sqrt(ep.mean()) * kap), "glob_rms_batch": float(kap),
                               "a6_tail": float(e6[:, TB:].sum() / e6.sum()), "pn_tail": float(ep[:, TB:].sum() / ep.sum())})
    out["r2"] = {k: agg(r2, k) for k in r2[0] if k != "stage"}
    out["r2_n"] = len(r2)
    out["seconds"] = time.time() - t0
    write(RES / "p0_posnorm.json", out)
    for n in per:
        e, t = table[f"{n}|early"], table[f"{n}|tail"]
        print(f"{n:14s} rms {e['rms_ratio']['p50']:.3f} tail {e['tail_frac']['mean']:.3f}/{t['tail_frac']['mean']:.3f} "
              f"row {e['row_viol']['max']:.2e} col {e['col_viol']['max']:.2e} pres {e['pres_err']['max']:.3f} "
              f"sat {e['sat']['mean']:.4f}/{t['sat']['mean']:.4f} dir {e['dir_disagree']['mean']:.3f} kmax {e['kurt_max']['p95']:.2f} "
              + (f"n05 {e['noise05']['mean']:.3f} biasT {e['bias_tail']['mean']:.3f} biasB {e['bias_body']['mean']:.3f}" if 'noise05' in e else ""))
    print("R2:", {k: round(v["mean"], 4) for k, v in out["r2"].items()}, "n", len(r2))
    print(f"{out['seconds']:.0f}s")
    finish()


if __name__ == "__main__":
    main()
