"""Pre-registered D1b reproducibility check (D1B_DESIGN 16:27 addendum item 1) and slim export for the offline J^q analysis.
REAL; CPU only; run on the cluster where the gram files live.
Check: for every prompt group present in both the D1b file and the D1-ext file of the same checkpoint, the exact
within-group Gram block (relative Frobenius difference) and the stored per-second RM rewards (max abs difference over
valid seconds).  Pass = max block error <= 0.05 and max reward difference <= 0.01.  A same-seed, same-code rerun: RM-side
statistics are consistency checks only.
Slim export: the keys d1_analysis.load reads (labels, block_edges, checkpoint, lambda_local, config, gram_kind, gram and
per-group r / mask / wsec) plus each group's prompt id (kept on private storage only; never published).
usage: python d1b_repro.py OUT.json D1B_FILE D1X_FILE SLIM_OUT.pt"""
import json, sys
import torch


def blocks(data):
    out = {}
    for k, lab in enumerate([tuple(x) for x in data["labels"]]):
        out.setdefault(lab[0], []).append(k)
    return out


def main(out, b_path, x_path, slim_path):
    X = torch.load(b_path, map_location="cpu", weights_only=False)
    D = torch.load(x_path, map_location="cpu", weights_only=False)
    xg, dg = blocks(X), blocks(D)
    xl, dl = [tuple(l) for l in X["labels"]], [tuple(l) for l in D["labels"]]
    WX, WD = X["gram_within"].double(), D["gram_within"].double()
    xs, ds = sorted(xg), sorted(dg)
    gram_err, r_err, id_match = {}, {}, {}
    for g in sorted(set(xg) & set(dg)):
        if [xl[k][1:] for k in xg[g]] != [dl[k][1:] for k in dg[g]]:
            raise ValueError(f"label order differs in group {g}")
        a, b = WX[xs.index(g)], WD[ds.index(g)]
        gram_err[str(g)] = float(torch.linalg.norm(a - b) / torch.linalg.norm(b))
        ga, gb = X["groups"][g], D["groups"][g]
        m = ga["mask"].bool() & gb["mask"].bool()
        r_err[str(g)] = float((ga["r"].double() - gb["r"].double()).abs()[m].max())
        ia, ib = ga.get("example_id"), gb.get("example_id")
        id_match[str(g)] = None if ia is None or ib is None else bool(ia == ib)
    res = {"groups_d1b": len(xg), "groups_d1x": len(dg), "common_groups": len(gram_err),
           "within_gram_rel_frobenius": {"max": max(gram_err.values()), "median": sorted(gram_err.values())[len(gram_err) // 2]},
           "rm_reward_max_abs_diff": {"max": max(r_err.values())},
           "prompt_ids_equal": (None if any(v is None for v in id_match.values()) else all(id_match.values())),
           "pass": max(gram_err.values()) <= 0.05 and max(r_err.values()) <= 0.01,
           "group_keys": sorted(X["groups"][0].keys()), "file_keys": sorted(X.keys())}
    open(out, "w").write(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("group_keys", "file_keys")}))
    slim = {k: X[k] for k in ("labels", "block_edges", "checkpoint", "lambda_local", "config", "gram_kind") if k in X}
    slim["gram"] = X["gram"].float()
    slim["groups"] = [{"r": g["r"], "mask": g["mask"], "wsec": g["wsec"], "example_id": g.get("example_id")}
                      for g in X["groups"]]
    torch.save(slim, slim_path)


if __name__ == "__main__":
    main(*sys.argv[1:5])
