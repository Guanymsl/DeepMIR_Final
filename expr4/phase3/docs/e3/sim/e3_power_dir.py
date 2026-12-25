"""E3 direction-test power (VGGish primary).  python e3_power_dir.py feats.npz pool.csv OUT_JSON
arm shift = (Cov(e,PC)/Var(PC)) * dPC [+ common drift = mean R3 shift] + prompt residuals resampled from an existing arm."""
import csv, json, sys
import numpy as np
F = np.load(sys.argv[1]); rows = list(csv.DictReader(open(sys.argv[2], newline=""))); rng = np.random.default_rng(20261227)
pk = {k: i for i, k in enumerate(F["pool_keys"].tolist())}; P = sorted({r["prompt_id"] for r in rows}); pi = {p: i for i, p in enumerate(P)}
M, C = np.full((50, 32), np.nan), np.full((50, 32), np.nan)
for r in rows: M[pi[r["prompt_id"]], int(r["k"])] = float(r["m3"]); C[pi[r["prompt_id"]], int(r["k"])] = float(r["pc"])
idx = np.array([[pk[f"base|cfg1|s50|{p}|k{k}"] for k in range(32)] for p in P]); assert np.isfinite(M).all() and np.isfinite(C).all()
u = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True); cen = lambda x: x - x.mean(1, keepdims=True)
def parts(gm, gc, d):
    a, b, d = u(gm), u(gc), u(d); c = (a * b).sum(-1, keepdims=True)
    pm, pc = u(a - c * b), u(b - c * a); return (d * pm).sum(-1), (d * pc).sum(-1), (d * a).sum(-1), (d * b).sum(-1)
out = {}
for s in ("vggish", "clap_audio", "passt_logits"):
    E = cen(F["pool_" + s].astype(float)[idx]); Mc, Cc = cen(M), cen(C)
    gm, gc = np.einsum("pk,pkd->d", Mc, E) / (50 * 31), np.einsum("pk,pkd->d", Cc, E) / (50 * 31); vpc = (Cc ** 2).sum() / (50 * 31)
    perm = [np.argsort(rng.random((50, 32)), 1) for _ in range(1000)]
    Gm = np.stack([np.einsum("pk,pkd->d", np.take_along_axis(Mc, q, 1), E) for q in perm]); Gc = np.stack([np.einsum("pk,pkd->d", np.take_along_axis(Cc, q, 1), E) for q in perm])
    d = {}
    for a in ("R0", "R1", "R2", "R3"):
        x = []
        for sd in (42, 43, 44):
            kb, kr = [[k.split("|")[3] for k in F[f"{a}_{sd}_{q}_keys"].tolist()] for q in ("base", "raw_u200")]; assert kb == kr and len(kb) == 20
            x.append(F[f"{a}_{sd}_raw_u200_{s}"].astype(float) - F[f"{a}_{sd}_base_{s}"])
        d[a] = np.mean(x, 0)
    o = {"cos_g": float(u(gm) @ u(gc)), "arms": {}, "power": {}}
    for a, x in d.items():
        pm, pc, cm, cc = parts(gm, gc, x.mean(0)); n = parts(Gm, Gc, x.mean(0))
        o["arms"][a] = dict(p_M=float(pm), p_PC=float(pc), null975_M=float(np.quantile(n[0], .975)), null975_PC=float(np.quantile(n[1], .975)), norm=float(np.linalg.norm(x.mean(0))))
    slope = gc / vpc; r0 = d["R0"]
    for common in (0, 1):
        for g in (0.0, .1, .2, .33, .5):
            hitA = hitB = 0; pcs = []; NS = 300
            for _ in range(NS):
                q = rng.integers(0, 20, 20); x = d["R3"][q] - d["R3"].mean(0) + slope * g + common * d["R3"].mean(0)
                pm, pc, *_ = parts(gm, gc, x.mean(0)); n = parts(Gm, Gc, x.mean(0)); A = pc > np.quantile(n[1], .975); pcs.append(pc)
                b = rng.integers(0, 20, (300, 20)); y0, y1 = r0[b].mean(1), x[b].mean(1); D0, D1 = [(lambda z: z[0] - z[1])(parts(gm, gc, y)) for y in (y0, y1)]
                B_ = (pm - pc < 0) and np.quantile(D0 - D1, .025) > 0; hitA += A; hitB += A and B_
            o["power"][f"common={common}|dPC={g}"] = [hitA / NS, hitB / NS, float(np.median(pcs))]
    out[s] = o; print(s, "cos %.2f" % o["cos_g"]); [print("  ", a, {k: round(v, 3) for k, v in z.items()}) for a, z in o["arms"].items()]
    [print("  ", k, "A %.2f  A&B %.2f  median p_PC %.2f" % tuple(v)) for k, v in o["power"].items()]
json.dump(out, open(sys.argv[3], "w"), indent=1)
