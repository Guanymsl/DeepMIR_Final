"""Pre-registered D1-ext checks (D1X_PREREG.md): R1 reproducibility and the sketch-error report.

R1: for prompt groups 0..5, the exact within-group Gram blocks of d1x_gram.pt are compared with the same blocks of the
    D1 file of the same checkpoint (relative Frobenius difference; pass if every group <= 0.05).
Sketch error: every within-group block recomputed from the stored bf16 CountSketch vectors versus the exact block
    (relative Frobenius error), i.e. the size of the error carried by the cross-group entries.
usage: python d1x_checks.py OUT.json d1x_gram.pt d1_gram.pt
"""
import json, sys
import torch


def blocks(data):
    labels = [tuple(x) for x in data["labels"]]
    out = {}
    for k, lab in enumerate(labels):
        out.setdefault(lab[0], []).append(k)
    return labels, out


def main(out, x_path, d_path):
    X = torch.load(x_path, map_location="cpu", weights_only=False)
    D = torch.load(d_path, map_location="cpu", weights_only=False)
    xl, xg = blocks(X)
    dl, dg = blocks(D)
    W = X["gram_within"].double()
    r1 = {}
    for g in sorted(set(xg) & set(dg)):
        if g > 5:
            continue
        assert [xl[k][1:] for k in xg[g]] == [dl[k][1:] for k in dg[g]], "label order differs"
        a = W[sorted(xg).index(g)]
        b = D["gram"].double()[dg[g]][:, dg[g]]
        r1[str(g)] = float(torch.linalg.norm(a - b) / torch.linalg.norm(b))
    S = X["sketch"].float().double()
    sk = []
    for j, g in enumerate(sorted(xg)):
        s = S[xg[g]]
        sk.append(float(torch.linalg.norm(s @ s.T - W[j]) / torch.linalg.norm(W[j])))
    res = {"groups_completed": int(X["groups_completed"]), "stop_reason": X["stop_reason"],
           "R1_rel_frobenius": r1, "R1_pass": bool(r1) and max(r1.values()) <= 0.05,
           "sketch_within_rel_frobenius": {"median": float(torch.tensor(sk).median()), "max": max(sk),
                                           "mean": sum(sk) / len(sk)},
           "confirmatory_n_new_groups": int(X["groups_completed"]) - 6,
           "confirmatory_allowed": int(X["groups_completed"]) >= 22}
    open(out, "w").write(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main(*sys.argv[1:4])
