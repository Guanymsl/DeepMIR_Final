"""How often does the F3 rule give each label?  Noise = the real scatter of the five finished arms.   python f3_power.py DATA_DIR OUT.json [PART]
Each simulated arm takes the centred drifts of one finished arm (random), with 100 prompts drawn from its 20 (the same draw for all arms) and
three seeds drawn from its 3; the seed part is multiplied by sqrt(3/2) and the prompt part by sqrt(20/19) for the variance a finite set loses.
"shared seeds": the three arms share their three seed draws, and each arm has the noise of its nearest finished arm (NM3: R0, NPC: RPC, CLP: R1)."""
import csv, json, sys
from pathlib import Path
import numpy as np
import f3_analyze as A
D, NSIM = Path(sys.argv[1]), 4000
P = json.loads((A.HERE / "f3_predictions.json").read_text(encoding="utf-8"))
sd = np.array([P["unit_sd"][f] for f in A.F]); arr = lambda k: np.array([P[k][a] for a in A.ARMS]); common, cov = np.array(P["common"]), np.array(P["seed_cov"])


def load(a, s, q):
    with open(D / f"P3E_CK_{a}_s{s}_S5/{q}/per_clip_p3.csv", newline="", encoding="utf-8") as f:
        return np.array([[float(r[c]) for c in A.F] for r in sorted(csv.DictReader(f), key=lambda r: r["prompt_id"])])


R = np.array([[(load(a, s, "raw_u200") - load(a, s, "base")) / sd for s in A.SEEDS] for a in ("R0", "R1", "R2", "R3", "RPC")])
R -= R.mean((1, 2), keepdims=True); S = R.mean(2, keepdims=True); W = (R - S) * np.sqrt(20 / 19); S = S * np.sqrt(1.5)


def noise(rng, shared):
    v, same = rng.integers(0, 20, A.NP), rng.integers(0, 3, 3)
    return np.stack([S[i][same if shared else rng.integers(0, 3, 3)] + W[i][rng.permutation(3)][:, v] for i in ((0, 4, 1) if shared else rng.integers(0, 5, 3))])


def own(T):
    """the own reward moves by the usual amount in every scenario"""
    T = np.array(np.broadcast_to(T, (3, 8)), float)
    for i, a in enumerate(A.ARMS):
        T[i, A.F.index(A.OWN[a][0])] = P["kappa"] * A.OWN[a][1]
    return T


p = arr("proportional")
TRUTH = {"proportional": p, "1.33 x proportional": 1.33 * p, "0.75 x proportional": .75 * p, "0.5 x proportional": .5 * p, "common_plus_difference": arr("common_plus_difference"),
         "common": common, "zero": 0., "half proportional, half common": (p + common) / 2}


def damage(v):
    """all six score features of NM3 and NPC fall by v, nothing else moves"""
    T = np.zeros((3, 8)); T[:2, :6] = -v
    return T


# worlds in which PREDICTS would mislead; added last, so that the random numbers of the rows above stay the same
TRUTH.update({"damage 0.20": damage(.2), "damage 0.15": damage(.15), "proportional, spectrum reversed": p * np.where(np.arange(8) < 6, 1, [[-1], [-1], [1]])})


def run(name, shared):
    rng, T, c, s = np.random.default_rng([20261226, list(TRUTH).index(name), shared]), own(TRUTH[name]), {}, {"NM3": 0, "NPC": 0, "any": 0, "any reversed": 0}
    for _ in range(NSIM):
        x = T[:, None, None] + noise(rng, shared); r = A.primary(x, p, common, cov); c[r["label"]] = c.get(r["label"], 0) + 1
        l = {a: v["label"] for a, v in A.singles(x, cov, A.ARMS).items()}
        for a in l: s[a] += l[a] == "SUPPORTED"
        s["any"] += any(v != "NOT_SUPPORTED" for v in l.values()); s["any reversed"] += "REVERSED" in l.values()
    return {"primary": {k: round(v / NSIM, 3) for k, v in sorted(c.items())}, "centroid tests, not gated": {k: round(v / NSIM, 3) for k, v in s.items()}}


if __name__ == "__main__":
    names = list(TRUTH); names = names[int(sys.argv[3])::3] if len(sys.argv) > 3 else names
    out = {}
    for n in names:
        for shared in (0, 1):
            k = n + (" | shared seeds" if shared else ""); out[k] = run(n, shared); print(f"{k:46s}", out[k], flush=True)
    q = Path(sys.argv[2]); q.write_text(json.dumps(out, indent=1), encoding="utf-8")
