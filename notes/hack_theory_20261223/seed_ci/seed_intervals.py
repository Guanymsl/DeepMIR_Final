"""Intervals that include training-seed variance, for every three-seed comparison already published in the report.
No new evaluation; only the stored per-seed differences and their 95 % prompt-bootstrap CIs are read.
 seed only   : mean +- t(.975, df 2) * sd / sqrt 3                       (same prompts, new training seed)
 prompt+seed : mean +- sqrt( (1.96 * SEp)^2 + (4.303 * sd / sqrt 3)^2 )  (new prompts and a new training seed)
SEp = root mean square over seeds of (CI width / 3.92): prompts are shared by the seeds, so their errors are taken as fully
correlated, which is the conservative end.  With three seeds the t factor is 4.30: a wide interval can mean 'three seeds are few'
as well as 'seeds differ', so the seed sd is printed too.      python seed_intervals.py DATA_DIR OUT_DIR"""
import csv, json, sys
from pathlib import Path
import numpy as np
D, OUT = Path(sys.argv[1]), Path(sys.argv[2]); T, Z = 4.302653, 1.959964
M = ["m3", "clap", "fad", "kl_passt", "centroid_hz"]
J = lambda f: json.loads((D / f).read_text(encoding="utf-8"))
alg, mea, sft, sr2, v1, sh = (J(f) for f in ("w28b/stats_alg.json", "w28b/stats_meano.json", "w28b/sft_stats_core.json", "w28b/sft_stats_r2.json", "v1p3/p3_test_stats.json", "shuffle/shuffle_result.json"))
v1d = J("v1p3/v1_ddpo_extract.json")
def cmp_(d, names):
    out = []
    for n in names:
        c = dict(d["comparisons"][n]); c["fad"] = c.get("fad") or c.get("fad_delta")
        out.append({m: (next(c[m][k] for k in ("mean", "delta", "diff") if k in c[m]), *c[m]["ci95"]) for m in M if c.get(m)})
    return out
G = {}
G["1.5 Base | DDPO"] = cmp_(alg, ["B1__vs__B0", "D_s43__vs__B0", "D_s44__vs__B0"])
G["1.5 Base | NFT 1e-4"] = cmp_(alg, ["B2__vs__B0", "N_s43__vs__B0", "N_s44__vs__B0"])
G["1.5 Base | NFT 1e-4, mean ensemble"] = cmp_(mea, [f"M_s{s}__vs__B0" for s in (42, 43, 44)])
rows = list(csv.DictReader(open(D / "p3e/comparisons.csv", encoding="utf-8")))
def p3e(rec, ref):
    out = []
    for s in (42, 43, 44):
        d = {}
        for r in rows:
            if f"_s{s}/" in r["source"] and r["record"] == rec and r["reference"] == ref:
                k = {"fad_delta": "fad"}.get(r["metric"], r["metric"])
                if k in M: d[k] = tuple(float(r[c]) for c in ("delta", "ci_lo", "ci_hi"))
        assert d, (rec, ref, s); out.append(d)
    return out
for a in ("R0", "R1", "R2", "R3"):
    for k in ("ema", "raw"): G[f"1.5 Base | P3E {a} {k}"] = p3e(f"{a}e_{k}_u200", "B0")
for a in ("R1", "R2", "R3"): G[f"1.5 Base | P3E {a} ema minus R0 ema"] = p3e(f"{a}e_ema_u200", "R0e_ema_u200")
for n, k in (("DDPO", "D"), ("NFT 1e-4", "N"), ("P3E R0 ema", "R0e"), ("P3E R1 ema", "R1e"), ("P3E R0 raw", "R0r"), ("P3E R1 raw", "R1r")):
    G["1.5 SFT | " + n] = cmp_(sft, [f"{k}_s{s}__vs__S0" for s in (42, 43, 44)])
for n, k in (("P3E R2 ema", "R2e"), ("P3E R2 raw", "R2r")): G["1.5 SFT | " + n] = cmp_(sr2, [f"{k}_s{s}__vs__S0" for s in (42, 43, 44)])
G["v1 | DDPO"] = cmp_(v1d, [f"D_s{s}__vs__V0" for s in (42, 43, 44)])
for n, k in (("NFT 1e-4", "F"), ("NFT cref 1", "S"), ("NFT 1e-4, mean ensemble", "E"), ("P3E R0 ema", "R0e"), ("P3E R1 ema", "R1e"), ("P3E R0 raw", "R0r"), ("P3E R1 raw", "R1r")):
    G["v1 | " + n] = cmp_(v1, [f"{k}_s{s}__vs__V0" for s in (42, 43, 44)])
for n, k in (("informative minus permuted", "R_informative_minus_shuffled"), ("permuted minus Base", "T_shuffled_minus_base"), ("informative minus Base", "informative_minus_base")):
    G["D100 1.5 Base | " + n] = [{m: (x["delta"], *x["ci95"]) for m, x in sh[k][s].items() if m in M} for s in ("42", "43", "44")]
res = {}; ex = lambda lo, hi: lo > 0 or hi < 0
for g, S in G.items():
    res[g] = {}
    for m in M:
        if not all(m in s for s in S): continue
        a = np.array([s[m] for s in S], float); d = a[:, 0]; mu, sd = d.mean(), d.std(ddof=1); se = np.sqrt(np.mean(((a[:, 2] - a[:, 1]) / (2 * Z)) ** 2))
        h1, h2 = T * sd / 3 ** .5, np.hypot(Z * se, T * sd / 3 ** .5)
        res[g][m] = dict(seeds=d.round(4).tolist(), mean=round(mu, 4), seed_sd=round(sd, 4), seed_ci=[round(mu - h1, 4), round(mu + h1, 4)],
            prompt_seed_ci=[round(mu - h2, 4), round(mu + h2, 4)], n_seeds_prompt_ci_excl0=int(sum(ex(x[1], x[2]) for x in a)), same_sign=bool(abs(np.sign(d).sum()) == 3),
            excl0_seed=bool(ex(mu - h1, mu + h1)), excl0_prompt_seed=bool(ex(mu - h2, mu + h2)))
(OUT / "seed_intervals.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
f = {"m3": "%+.3f", "clap": "%+.4f", "fad": "%+.2f", "kl_passt": "%+.3f", "centroid_hz": "%+.0f"}
L = ["| comparison | " + " | ".join("Δ" + m for m in M) + " |", "|---" * (len(M) + 1) + "|"]
for g, r in res.items():
    L.append(f"| {g} | " + " | ".join((f[m] % r[m]["mean"] + " [" + f[m] % r[m]["prompt_seed_ci"][0] + ", " + f[m] % r[m]["prompt_seed_ci"][1] + "]" + ("*" if r[m]["excl0_prompt_seed"] else "")) if m in r else "–" for m in M) + " |")
(OUT / "seed_intervals_table.md").write_text("\n".join(L) + "\n", encoding="utf-8")
a = [x for r in res.values() for x in r.values()]; n3 = [x for x in a if x["n_seeds_prompt_ci_excl0"] == 3 and x["same_sign"]]
print("cells", len(a), "| all three prompt CIs exclude 0, same sign:", len(n3), "| of these still excl 0 with seed variance:", sum(x["excl0_prompt_seed"] for x in n3), "(seed only:", sum(x["excl0_seed"] for x in n3), ")")
print("\n".join(L).replace("Δ", "d").replace("–", "-"))
