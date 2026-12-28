"""Pure-Python (stdlib only) Monte Carlo for Proposition L2' (shared parameters). SYNTHETIC.
Like mc_lambda_equilibrium.py, but the per-second policy means are tied through K shared parameters:
mu_t = sum_k w_k B[t][k] (orthonormal cosine basis, K < T), so each parameter's gradient mixes seconds,
as LoRA weights do in the real model. Optimizers act per parameter (Adam or SGD).
Usage: python3 mc_shared_basis.py <task_index> <out_dir> [reps]
"""
import json
import math
import random
import sys
import time

from mc_lambda_equilibrium import G, LAMS, SEEDS, T, credit

KS = (3, 8)
OPTS = (("adam", 0.02), ("sgd", 0.004))
TASKS = [(K, o, lr, lam, s) for K in KS for o, lr in OPTS for lam in LAMS for s in SEEDS]


def basis(K):
    B = [[math.cos(math.pi * k * (t + 0.5) / T) for k in range(K)] for t in range(T)]
    for k in range(K):  # orthonormal columns, scaled so that ||column||^2 = T (unit per-second variance)
        n = math.sqrt(sum(B[t][k] ** 2 for t in range(T)) / T)
        for t in range(T):
            B[t][k] /= n
    return B


def run(K, opt, lr, lam, seed, reps=200, U=3000, s=0.5, noise=0.5, clipA=5.0):
    rng = random.Random(seed * 1000 + K)
    B = basis(K)
    errs = []
    for _ in range(reps):
        wt = [rng.gauss(0, 1) / math.sqrt(K) for _ in range(K)]
        tgt = [sum(wt[k] * B[t][k] for k in range(K)) for t in range(T)]
        w = [0.0] * K
        m = [0.0] * K
        v = [0.0] * K
        acc, n = 0.0, 0
        for u in range(1, U + 1):
            mu = [sum(w[k] * B[t][k] for k in range(K)) for t in range(T)]
            x = [[mu[t] + s * rng.gauss(0, 1) for t in range(T)] for _ in range(G)]
            r = [[-(x[i][t] - tgt[t]) ** 2 + noise * rng.gauss(0, 1) for t in range(T)] for i in range(G)]
            adv = credit(r, lam, clipA)
            gt = [-sum(adv[i][t] * (x[i][t] - mu[t]) for i in range(G)) / (G * s * s) for t in range(T)]
            for k in range(K):
                g = sum(gt[t] * B[t][k] for t in range(T)) / T
                if opt == "adam":
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * g * g
                    w[k] -= lr * (m[k] / (1 - 0.9 ** u)) / (math.sqrt(v[k] / (1 - 0.999 ** u)) + 1e-8)
                else:
                    w[k] -= lr * T / K * g  # same per-second step scale as the untied model
            if u > U // 2 and u % 10 == 0:
                acc += sum((mu[t] - tgt[t]) ** 2 for t in range(T)) / T
                n += 1
        errs.append(acc / n)
    return errs


if __name__ == "__main__":
    k, outdir = int(sys.argv[1]), sys.argv[2]
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    K, opt, lr, lam, seed = TASKS[k]
    t0 = time.time()
    e = run(K, opt, lr, lam, seed, reps=reps)
    mean = sum(e) / len(e)
    rec = {"task": k, "K": K, "opt": opt, "lr": lr, "lambda": lam, "seed": seed, "reps": reps, "mean_err": mean,
           "sd_err": math.sqrt(sum((x - mean) ** 2 for x in e) / max(1, len(e) - 1)), "seconds": time.time() - t0}
    with open(f"{outdir}/task_{k:03d}.json", "w") as f:
        json.dump(rec, f)
    print(json.dumps(rec))
