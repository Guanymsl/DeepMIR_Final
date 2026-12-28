"""S3 (TOY): Adam second-moment inflation after a gradient-energy spike. PREREG.md section 4.
Closed form F(t) = 1 + A b2^(t-s)/(1-b2^t), A = (1-b2) E (s = spike start or centre), exact sum version, and a Monte Carlo
of real Adam (b1 0.9, b2 0.999, eps 1e-8, bias correction) on independent coordinates with Gaussian gradients; paired
design (same z with and without the spike). Pure stdlib + multiprocessing.
usage: python3 s3_adam_toy.py OUT_JSON [NPROC] [COORDS_PER_TASK]"""
import json
import math
import multiprocessing as mp
import random
import sys
import time

B1, B2, EPS = 0.9, 0.999, 1e-8
E_TOT, SIG2, TMAX = 6283.0, 3.95e-4, 3000
CK = (450, 640, 1000, 1400)
RHOS = (2.0, 1.5)


def profile(ramp, plateau, power, start=380, keep=None):
    """Excess power shape: c rises linearly over `ramp` updates (c = j/ramp), then `plateau` updates at c = 1;
    power = c^2 ('sq') or c ('lin'). keep = number of updates kept (truncation at a fixed end)."""
    cs = [j / ramp for j in range(1, ramp + 1)] + [1.0] * plateau
    if keep is not None:
        cs = cs[:keep]
    w = [c * c if power == "sq" else c for c in cs]
    return {start + i: x for i, x in enumerate(w)}


def scaled(shape, total):
    s = sum(shape.values())
    return {k: v * total / s for k, v in shape.items()}


def build_scenarios():
    sc = {}
    box = {k: E_TOT / 41 for k in range(380, 421)}
    sc["box41"] = {"e": box, "sigma2": SIG2, "reps": 16, "note": "primary: E spread uniformly over updates 380-420"}
    sc["box41_eps"] = {"e": box, "sigma2": SIG2 / 5.5e6, "reps": 16,
                       "note": "per-coordinate sigma^2 = 3.95e-4 / 5.5e6 (eps sensitivity)"}
    for power in ("sq", "lin"):
        r18 = scaled(profile(18, 23, power), E_TOT)          # ramp 18 + plateau 23 = updates 380-420
        peak = max(r18.values())
        sfx = "" if power == "sq" else "_lin"
        sc["R18_E" + sfx] = {"e": r18, "sigma2": SIG2, "reps": 8,
                             "note": f"ramp 18 + plateau 23, power ~ c^{2 if power == 'sq' else 1}, total E"}
        if power == "sq":
            sc["R50_E"] = {"e": scaled(profile(50, 23, power), E_TOT), "sigma2": SIG2, "reps": 8,
                           "note": "ramp 50 + plateau 23 (380-452), same total E"}
        sc["R50_peakEnd" + sfx] = {"e": {k: v * peak for k, v in profile(50, 23, power, keep=41).items()},
                                   "sigma2": SIG2, "reps": 8,
                                   "note": "same peak power as R18, ramp 50 cut at update 420 (c reaches 41/50)"}
        sc["R50_peakPlat" + sfx] = {"e": {k: v * peak for k, v in profile(50, 23, power).items()},
                                    "sigma2": SIG2, "reps": 8,
                                    "note": "same peak power as R18, ramp 50 + plateau 23 (380-452)"}
    return sc


SCEN = build_scenarios()


def F_short(t, s, E):
    return 1 + (1 - B2) * E * B2 ** (t - s) / (1 - B2 ** t)


def F_exact(t, e):
    return 1 + (1 - B2) * sum(v * B2 ** (t - k) for k, v in e.items() if k <= t) / (1 - B2 ** t)


def root(f, rho, lo, hi=50000.0):
    """t > lo with f(t) = rho^2 (f decreasing past the spike), by bisection on real t."""
    target = rho * rho
    if f(lo) <= target:
        return lo
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def sim(task):
    name, rep, n, seed = task
    sc = SCEN[name]
    sig = math.sqrt(sc["sigma2"])
    scale = [1.0] * (TMAX + 1)
    for k, v in sc["e"].items():
        scale[k] = math.sqrt(1 + v)
    ib1 = [0.0] + [1 / (1 - B1 ** t) for t in range(1, TMAX + 1)]
    ib2 = [0.0] + [1 / (1 - B2 ** t) for t in range(1, TMAX + 1)]
    c1, c2 = 1 - B1, 1 - B2
    SVs, SVb, SAs, SAb = ([0.0] * (TMAX + 1) for _ in range(4))
    ratio_ck = {t: 0.0 for t in CK}
    gauss = random.Random(seed).gauss
    sqrt = math.sqrt
    segs, prev = [], 1
    for t in sorted(CK) + [TMAX]:
        segs.append((prev, t))
        prev = t + 1
    for _ in range(n):
        ms = mb = vs = vb = 0.0
        for a, b in segs:
            for t in range(a, b + 1):
                gb = sig * gauss(0.0, 1.0)
                gs = gb * scale[t]
                mb = B1 * mb + c1 * gb
                ms = B1 * ms + c1 * gs
                vb = B2 * vb + c2 * gb * gb
                vs = B2 * vs + c2 * gs * gs
                vhb = vb * ib2[t]
                vhs = vs * ib2[t]
                SVb[t] += vhb
                SVs[t] += vhs
                SAb[t] += abs(mb * ib1[t]) / (sqrt(vhb) + EPS)
                SAs[t] += abs(ms * ib1[t]) / (sqrt(vhs) + EPS)
            if b in ratio_ck:
                ratio_ck[b] += vhs / vhb
    return name, rep, n, SVs, SVb, SAs, SAb, ratio_ck


def first_below(curve, start, thr):
    for t in range(start + 1, TMAX + 1):
        if curve[t] <= thr:
            return t
    return None


def first_above(curve, start, thr):
    """First t after the curve's minimum (over t > start) with curve >= thr. Right after the spike the |step| ratio is
    still inflated by spike momentum in m-hat, so crossings before the minimum are not recovery."""
    tmin = min(range(start + 1, TMAX + 1), key=lambda t: curve[t])
    for t in range(tmin, TMAX + 1):
        if curve[t] >= thr:
            return t
    return None


def msd(x):
    m = sum(x) / len(x)
    se = math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x)) if len(x) > 1 else float("nan")
    return {"mean": m, "ci95_mc": [m - 1.96 * se, m + 1.96 * se], "se": se}


def main(out, nproc, ncoord):
    t0 = time.time()
    tasks = [(name, rep, ncoord, 1000 * i + rep) for i, (name, sc) in enumerate(SCEN.items()) for rep in range(sc["reps"])]
    with mp.get_context("fork").Pool(nproc) as pool:
        results = pool.map(sim, tasks, chunksize=1)
    doc = {"label": "TOY (simulation + closed form; no real data)", "prereg": "PREREG.md section 4",
           "params": {"beta1": B1, "beta2": B2, "eps": EPS, "E": E_TOT, "sigma2": SIG2, "T": TMAX,
                      "coords_per_task": ncoord}, "scenarios": {}}
    for name, sc in SCEN.items():
        rs = [r for r in results if r[0] == name]
        e = sc["e"]
        s1, s_end = min(e), max(e)
        cen = sum(k * v for k, v in e.items()) / sum(e.values())
        Etot = sum(e.values())
        pool_v = [0.0] + [sum(r[3][t] for r in rs) / sum(r[4][t] for r in rs) for t in range(1, TMAX + 1)]
        pool_a = [0.0] + [sum(r[5][t] for r in rs) / sum(r[6][t] for r in rs) for t in range(1, TMAX + 1)]
        per_rep_v = [[0.0] + [r[3][t] / r[4][t] for t in range(1, TMAX + 1)] for r in rs]
        per_rep_a = [[0.0] + [r[5][t] / r[6][t] for t in range(1, TMAX + 1)] for r in rs]
        ck = {}
        for t in CK:
            fe, fs, fc = F_exact(t, e), F_short(t, s1, Etot), F_short(t, cen, Etot)
            ck[str(t)] = {
                "F_exact": fe, "F_short_start": fs, "F_short_centre": fc,
                "relerr_short_start_vs_exact": fs / fe - 1, "relerr_short_centre_vs_exact": fc / fe - 1,
                "sim_vhat_ratio_pooled": pool_v[t], "sim_vhat_ratio_reps": msd([p[t] for p in per_rep_v]),
                "sim_mean_coordinatewise_ratio": sum(r[7][t] for r in rs) / sum(r[2] for r in rs),
                "sim_vs_exact_relerr": pool_v[t] / fe - 1,
                "sim_step_ratio_pooled": pool_a[t], "sim_step_ratio_reps": msd([p[t] for p in per_rep_a]),
                "F_exact^-1/2": fe ** -0.5, "step_vs_Fexact^-1/2_relerr": pool_a[t] / fe ** -0.5 - 1}
        rec = {}
        for rho in RHOS:
            sv = [first_below(p, s_end, rho * rho) for p in per_rep_v]
            sa = [first_above(p, s_end, 1 / rho) for p in per_rep_a]
            rec[str(rho)] = {
                "closed_short_start": root(lambda t: F_short(t, s1, Etot), rho, float(s_end)),
                "closed_short_centre": root(lambda t: F_short(t, cen, Etot), rho, float(s_end)),
                "closed_exact": root(lambda t: F_exact(t, e), rho, float(s_end)),
                "sim_vhat_pooled": first_below(pool_v, s_end, rho * rho),
                "sim_vhat_reps": msd(sv) if None not in sv else {"missing_reps": sv.count(None)},
                "sim_step_pooled": first_above(pool_a, s_end, 1 / rho),
                "sim_step_reps": msd(sa) if None not in sa else {"missing_reps": sa.count(None)}}
        doc["scenarios"][name] = {"note": sc["note"], "sigma2": sc["sigma2"], "reps": len(rs),
                                  "coords": sum(r[2] for r in rs), "spike": [s1, s_end], "energy_centroid": cen,
                                  "E_total": Etot, "checkpoints": ck, "recovery": rec,
                                  "curve_every_50": {str(t): [pool_v[t], pool_a[t]] for t in range(50, TMAX + 1, 50)}}
    doc["seconds"] = round(time.time() - t0, 1)
    json.dump(doc, open(out, "w"), indent=1)
    print("S3 done", doc["seconds"], "s")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4, int(sys.argv[3]) if len(sys.argv) > 3 else 8192)
