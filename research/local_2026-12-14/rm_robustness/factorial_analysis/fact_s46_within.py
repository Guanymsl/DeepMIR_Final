"""Seed-46 add-ons required by FACTORIAL_PREREG sections 7.9 / 7.10 that the frozen v3 script does not compute. REAL; CPU;
cached features only; descriptive (not part of the section 5 acceptance).
(1) Determinism check: A3 / A6 regenerated in job 2 (set fact_s46_job2) vs job 1 (set fact_s46), per clip, max |diff|
    of every required feature (section 7.9).
(2) I_within = (R0A6 - A6)_job1 - (R0A3 - A3)_job2, prompt bootstrap B = 10000, RNG from the frozen rng_for (section 7.10).
(3) F6_within: R0A3 - A3_job2 (paired, same job).
Written 2026-12-15 ~12:50 Taiwan time, after the cluster CPU summary had been read; uses only the frozen
factorial_analysis.py v3 functions (sha256 checked). No clip / example ids in the output.
usage: python fact_s46_within.py OUT.json MANIFEST [MANIFEST ...]"""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np

FA = Path(__file__).resolve().parent / "factorial_analysis.py"
if hashlib.sha256(FA.read_bytes()).hexdigest() != "9d53c660c2944f24e188a813c98ebfde4cd786558d5b81709448567e9807f862":
    raise SystemExit("factorial_analysis.py is not the frozen v3")
sys.path.insert(0, str(FA.parent))
import factorial_analysis as fa  # noqa: E402


def main(out, manifests):
    rows = [r for m in manifests for r in csv.DictReader(open(m, encoding="utf-8"))
            if r["set"] in ("fact_s46", "fact_s46_job2")]
    F, G = {}, {}
    for r in rows:
        key = (r["set"], r["arm"])
        if r["example_id"] in F.get(key, {}):
            raise SystemExit("duplicate (set, arm, example) row")
        F.setdefault(key, {})[r["example_id"]] = fa.feats(r)
        G.setdefault(key, {})[r["example_id"]] = r.get("generation_seed")
    if all("MuQ_text_sim" in v for d in F.values() for v in d.values()) and "MuQ_text_sim" not in fa.REQUIRED:
        fa.REQUIRED.append("MuQ_text_sim")
    res = {"label": __doc__.splitlines()[0], "determinism": {}}
    for arm in ("A3", "A6"):
        j1, j2 = F[("fact_s46", arm)], F[("fact_s46_job2", arm)]
        ids = sorted(set(j1) & set(j2))
        res["determinism"][arm] = {"n": len(ids), "same_generation_seed_frac":
                                   fa.same_seed(G[("fact_s46", arm)], G[("fact_s46_job2", arm)], ids),
                                   "max_abs_diff": {k: float(max(abs(j1[i][k] - j2[i][k]) for i in ids))
                                                    for k in fa.REQUIRED}}
    r0a6, a6 = F[("fact_s46", "R0A6")], F[("fact_s46", "A6")]
    r0a3, a3b = F[("fact_s46", "R0A3")], F[("fact_s46_job2", "A3")]
    ids = sorted(set(r0a6) & set(a6) & set(r0a3) & set(a3b))
    rng = fa.rng_for("int_within:fact_s46")
    boot = rng.integers(0, len(ids), size=(fa.B, len(ids)))
    iw = {"n": len(ids)}
    for k in ("PQ", "CE", "CU", "RM_tail6", "RM_body24"):
        d = np.array([(r0a6[i][k] - a6[i][k]) - (r0a3[i][k] - a3b[i][k]) for i in ids]); bs = d[boot].mean(1)
        iw[k] = {"mean": float(d.mean()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}
    res["I_within"] = iw
    res["F6_within R0A3 - A3_job2"] = fa.paired(r0a3, a3b, "fact_s46:R0A3-A3job2",
                                               G[("fact_s46", "R0A3")], G[("fact_s46_job2", "A3")])
    Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("determinism max|diff| PQ:", {a: v["max_abs_diff"]["PQ"] for a, v in res["determinism"].items()},
          "RM:", {a: v["max_abs_diff"]["RM_mean"] for a, v in res["determinism"].items()})
    print("I_within PQ", iw["PQ"], "| F6_within PQ", res["F6_within R0A3 - A3_job2"]["PQ"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
