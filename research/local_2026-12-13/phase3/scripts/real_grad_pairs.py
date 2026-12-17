"""Pairwise cross-group cosines of block gradients (independent groups, 15 unique pairs) for the real
init-checkpoint archive: is there a prompt-independent consistent direction? Placebo: A6_perm.
Exact sign-flip test is not valid for pairwise statistics (pairs share groups); we report a
group-level permutation null instead: randomly flip the sign of whole groups (each group's vectors
negated together) - under H0 (mean direction zero, symmetric) the mean pairwise cosine is symmetric."""
import itertools, json, random
from pathlib import Path
import torch
SRC = Path(__file__).resolve().parents[2] / "codex_independent_audit/takeover_2026-12-12/archived_match_cpu_s45"
V = {}
for f in sorted(SRC.glob("group_*.pt")):
    g = torch.load(f, map_location="cpu", weights_only=False)
    for c in ("glob", "loc:A6", "loc:A6_perm"):
        b = g["blocks"][c].double()
        V.setdefault((c, "body"), []).append(b[0]); V.setdefault((c, "tail"), []).append(b[1]); V.setdefault((c, "all"), []).append(b.sum(0))
    del g
res = {}
rng = random.Random(0)
for key, vs in V.items():
    n = len(vs); U = [v / v.norm() for v in vs]
    C = [[float(U[j] @ U[k]) for k in range(n)] for j in range(n)]
    pairs = list(itertools.combinations(range(n), 2))
    obs = sum(C[j][k] for j, k in pairs) / len(pairs)
    # group sign-flip null: all 2^n sign patterns (exact)
    null = []
    for signs in itertools.product((1, -1), repeat=n):
        null.append(sum(signs[j] * signs[k] * C[j][k] for j, k in pairs) / len(pairs))
    p = sum(1 for x in null if x >= obs - 1e-12) / len(null)
    res[f"{key[0]}|{key[1]}"] = {"mean_pair_cos": obs, "n_pos": sum(C[j][k] > 0 for j, k in pairs), "pairs": len(pairs), "p_signflip_one_sided": p}
out = Path(__file__).resolve().parents[1] / "results/real_grad_pairs.json"
out.write_text(json.dumps(res, indent=1))
for k, v in res.items(): print(k, {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()})
