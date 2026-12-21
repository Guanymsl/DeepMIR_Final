"""Pure-Python (stdlib only) Monte Carlo for Proposition L2, meant for CPU Slurm array tasks (no NumPy needed).
Independent per-second quadratic bandit, G=4, T=30, credit = double-centred (lambda) + clip mapping (A=5),
policy-gradient on per-second means, Adam or SGD. Reports the stationary mean squared error of theta.
SYNTHETIC. Usage: python3 mc_lambda_equilibrium.py <task_index> <out_dir>   (task -> (opt, lambda, seed))
"""
import json
import math
import random
import sys
import time

T, G, A = 30, 4, 5.0
LAMS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0)
OPTS = (("adam", 0.02), ("sgd", 0.004))
SEEDS = (11, 12, 13)
CLIPS = (5.0, 1e9)  # repo clip mapping A=5, and effectively no clip (tests the clip-truncation caveat)
TASKS = [(o, lr, lam, s, a) for a in CLIPS for o, lr in OPTS for lam in LAMS for s in SEEDS]


def credit(r, lam, A=A):
    """r: G lists of T rewards -> G lists of T clip-mapped advantages (matches credit.py double_centered/clip)."""
    R = [sum(x) / T for x in r]
    mR = sum(R) / G
    sig = math.sqrt(sum((v - mR) ** 2 for v in R) / G) + 1e-4
    col = [sum(r[i][t] for i in range(G)) / G for t in range(T)]
    out = []
    for i in range(G):
        a = (R[i] - mR) / sig
        row = []
        for t in range(T):
            d = r[i][t] - col[t] - R[i] + mR
            w = min(1.0, max(0.0, 0.5 + (a + lam * d / sig) / (2 * A)))
            row.append((w - 0.5) * 2 * A)
        out.append(row)
    return out


def run(opt, lr, lam, seed, reps=150, U=3000, s=0.5, noise=0.5, clipA=A):
    rng = random.Random(seed)
    errs = []
    for _ in range(reps):
        th = [0.0] * T
        tgt = [rng.gauss(0, 1) for _ in range(T)]
        m = [0.0] * T
        v = [0.0] * T
        acc, n = 0.0, 0
        for u in range(1, U + 1):
            x = [[th[t] + s * rng.gauss(0, 1) for t in range(T)] for _ in range(G)]
            r = [[-(x[i][t] - tgt[t]) ** 2 + noise * rng.gauss(0, 1) for t in range(T)] for i in range(G)]
            adv = credit(r, lam, clipA)
            for t in range(T):
                g = -sum(adv[i][t] * (x[i][t] - th[t]) for i in range(G)) / (G * s * s)
                if opt == "adam":
                    m[t] = 0.9 * m[t] + 0.1 * g
                    v[t] = 0.999 * v[t] + 0.001 * g * g
                    th[t] -= lr * (m[t] / (1 - 0.9 ** u)) / (math.sqrt(v[t] / (1 - 0.999 ** u)) + 1e-8)
                else:
                    th[t] -= lr * g
            if u > U // 2 and u % 10 == 0:
                acc += sum((th[t] - tgt[t]) ** 2 for t in range(T)) / T
                n += 1
        errs.append(acc / n)
    return errs


if __name__ == "__main__":
    k, outdir = int(sys.argv[1]), sys.argv[2]
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 150
    opt, lr, lam, seed, clipA = TASKS[k]
    t0 = time.time()
    e = run(opt, lr, lam, seed, reps=reps, clipA=clipA)
    rec = {"task": k, "opt": opt, "lr": lr, "lambda": lam, "seed": seed, "clipA": clipA, "reps": reps, "mean_err": sum(e) / len(e),
           "sd_err": math.sqrt(sum((x - sum(e) / len(e)) ** 2 for x in e) / max(1, len(e) - 1)), "seconds": time.time() - t0}
    with open(f"{outdir}/task_{k:03d}.json", "w") as f:
        json.dump(rec, f)
    print(json.dumps(rec))
