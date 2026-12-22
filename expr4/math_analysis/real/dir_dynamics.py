"""Phase 3 task 6 (parameter side): when does the cross-seed shared NFT direction appear, and is it stable? (read-only)

Usage (lab CPU node, pytorch container, 2 threads, <= 3 GiB):
    python dir_dynamics.py --root <EXPR4_ROOT> --out <OUT_DIR> [--mem-gib 3]

For the runs in RUNS (NFT 1.5 c1e-4, NFT 1.5 strong reference, NFT v1, and two DDPO 1.5 controls; XM / REG are never
read) the LoRA factors at r0 / r50 / r100 / r150 / r200 are kept (float32; every run here has B0 = 0, checked, so
dW(r) = B_r A_r exactly). All inner products are Frobenius products of weight-space matrices computed through r x r
Gram products (no d_out x d_in matrix is formed):
  cum      cos(dW_a(r), dW_b(r)) between runs of one architecture, r in {50, 100, 150, 200}
  inc      cos of the segment increments dW(r) - dW(r - 50) between runs (r = 50: from theta_0)
  within   cos(dW(r), dW(200)) and cos of consecutive increments inside one run; ||dW(r)||^2
each split into v/o projections, q/k projections and total. Early in training dW ~ B A0 lies in the row space of the
seed-specific random A0, so cross-seed weight-space cosines are structurally near 0 there. Two init-free measures:
  outsub   overlap of the column spaces of B (output side; B0 = 0, so B is not tied to A0): ||Qa^T Qb||_F^2 / r
  dasub    overlap of the row spaces of dA = A - A0 (input side)
averaged over modules per class, with the random-subspace baseline r / d. Checkpoints are memory-mapped and read one at a time; a
guard thread stops the job if node MemAvailable < 25 % of MemTotal or own RSS > --mem-gib.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import torch

torch.set_num_threads(2)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from adam_sim_measured import load, start_guard  # noqa: E402
from eps_probe import RUNS as ALL_RUNS, group_of, mod_key  # noqa: E402

KEEP = ["nft_s42_formal", "nft_s42_R03", "nft_s43", "nft_s44", "nft_strong_s43", "nft_strong_s44",
        "v1_nft_s42", "v1_nft_s43", "v1_nft_s44", "ddpo_s42_formal", "ddpo_s43"]
RUNS = {k: ALL_RUNS[k] for k in KEEP}
assert not any(("XM" in v or "REG" in v) for v in RUNS.values())
ROUNDS = [0, 50, 100, 150, 200]
ARCH = {k: ("v1" if k.startswith("v1") else "15") for k in KEEP}


def factors_of(lora):
    """{module: (B, A, proj)} in float32 for one checkpoint."""
    out = {}
    for k, v in lora.items():
        ab, att, proj = group_of(k)
        mk = mod_key(k) + "|" + k.replace("lora_A", "lora_X").replace("lora_B", "lora_X")
        out.setdefault(mk, {"proj": proj})[ab] = v.detach().float().clone()
    return {mk: (d["B"], d["A"], d["proj"]) for mk, d in out.items()}


def ip(F1, F2):
    """<F1, F2>_F per projection class for factor lists F = {module: [(coef, B, A), ...]}."""
    acc = {"vo": 0.0, "qk": 0.0}
    for mk, terms1 in F1.items():
        terms2 = F2[mk]
        cls = "vo" if terms1[0][3] in ("v", "o") else "qk"
        for c1, B1, A1, _ in terms1:
            for c2, B2, A2, _ in terms2:
                acc[cls] += c1 * c2 * float(torch.trace((B1.double().T @ B2.double()) @ (A2.double() @ A1.double().T)))
    acc["total"] = acc["vo"] + acc["qk"]
    return acc


def cos(F1, F2):
    a, b, c = ip(F1, F2), ip(F1, F1), ip(F2, F2)
    return {k: (a[k] / (b[k] * c[k]) ** 0.5 if b[k] > 0 and c[k] > 0 else None) for k in a}


def cum(fs, r):
    return {mk: [(1.0, B, A, p)] for mk, (B, A, p) in fs[r].items()}


def inc(fs, r):
    prev = r - 50
    return {mk: [(1.0, B, A, p), (-1.0, fs[prev][mk][0], fs[prev][mk][1], p)] for mk, (B, A, p) in fs[r].items()}


def _q(X):
    return torch.linalg.qr(X.double(), mode="reduced").Q


def sub_overlap(fx, fy, r, a0x, a0y):
    """Mean over modules of ||Qx^T Qy||_F^2 / rank, per class, plus the random baseline rank / d.
    a0x is None: column space of B (output side); else row space of A - A0 (input side)."""
    acc = {"vo": [], "qk": []}
    base = {"vo": [], "qk": []}
    for mk, (Bx, Ax, p) in fx[r].items():
        By, Ay, _ = fy[r][mk]
        if a0x is None:
            X, Y = Bx, By
        else:
            X, Y = (Ax - a0x[mk]).T, (Ay - a0y[mk]).T
        if float(X.abs().max()) == 0.0 or float(Y.abs().max()) == 0.0:
            continue
        Qx, Qy = _q(X), _q(Y)
        k = Qx.shape[1]
        cls = "vo" if p in ("v", "o") else "qk"
        acc[cls].append(float(((Qx.T @ Qy) ** 2).sum()) / k)
        base[cls].append(k / X.shape[0])
    out = {c: (sum(v) / len(v) if v else None) for c, v in acc.items()}
    out.update({f"baseline_{c}": (sum(v) / len(v) if v else None) for c, v in base.items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mem-gib", type=float, default=3.0)
    a = ap.parse_args()
    start_guard(a.mem_gib)
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    F, A0, res = {}, {}, {"missing": [], "within": {}, "pairs": {}, "rounds": ROUNDS[1:]}
    for label, rel in RUNS.items():
        ck = root / rel / "checkpoints"
        if not all((ck / f"round_{r:03d}" / "state.pt").exists() for r in ROUNDS):
            res["missing"].append(rel)
            continue
        fs = {}
        for r in ROUNDS:
            s = load(ck / f"round_{r:03d}" / "state.pt")
            fs[r] = factors_of(s["lora"])
            del s
        assert all(float(B.abs().max()) == 0.0 for B, _, _ in fs[0].values()), label   # B0 = 0 -> dW = B A
        A0[label] = {mk: A for mk, (_, A, _) in fs[0].items()}
        del fs[0]
        fs[0] = {mk: (torch.zeros_like(B), A, p) for mk, (B, A, p) in fs[50].items()}   # dW(0) = 0 for increments
        F[label] = fs
        w = {"norm2": {}, "cos_to_r200": {}, "cos_consecutive_inc": {}}
        for r in ROUNDS[1:]:
            w["norm2"][str(r)] = ip(cum(fs, r), cum(fs, r))
            w["cos_to_r200"][str(r)] = cos(cum(fs, r), cum(fs, 200))
            if r >= 100:
                w["cos_consecutive_inc"][str(r)] = cos(inc(fs, r), inc(fs, r - 50))
        res["within"][label] = w
        print(label, "loaded", round(time.time() - t0, 1), flush=True)
    for x, y in itertools.combinations(F, 2):
        if ARCH[x] != ARCH[y]:
            continue
        res["pairs"][f"{x}|{y}"] = {"cum": {str(r): cos(cum(F[x], r), cum(F[y], r)) for r in ROUNDS[1:]},
                                    "inc": {str(r): cos(inc(F[x], r), inc(F[y], r)) for r in ROUNDS[1:]},
                                    "outsub": {str(r): sub_overlap(F[x], F[y], r, None, None) for r in ROUNDS[1:]},
                                    "dasub": {str(r): sub_overlap(F[x], F[y], r, A0[x], A0[y]) for r in ROUNDS[1:]}}
    res["seconds"] = time.time() - t0
    json.dump(res, open(out / "dir_dynamics.json", "w"), indent=0)
    print("wrote", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
