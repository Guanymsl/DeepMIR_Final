"""Does a CountSketch Gram (k = 2^16, the one stored in every d1_gram.pt) reproduce the D1 statistics?

For each existing exact-Gram file: (a) "hybrid" Gram = exact inner products within a prompt group, sketched inner
products across groups; (b) "sketch" Gram = every entry from the sketch.  Each is run through analyse() and compared
with the exact analysis, as |difference| / jackknife SE of the exact analysis.  The design of the larger D1-ext
diagnostic (which cannot hold 1000+ exact 5.5M-dimensional vectors in a 22 GB job) depends on (a) being accurate.
usage: python sketch_validation.py OUT.json FILE.pt [FILE.pt ...]
"""
import json, sys
import numpy as np
import torch
from d1_analysis import analyse, load

KEYS = [("estimators", d, f) for d in ("A3", "A6", "L", "L_perm", "A6_lam0.5_lin", "A3_body")
        for f in ("snr", "eff_vs_A3", "loo_cos_vs_A3")]


def get(r, path):
    for p in path:
        r = r[p]
    return r


def flat(res, exact):
    """(name, value, exact value, exact jackknife SE or None) for comparable scalars."""
    out = []
    for path in KEYS:
        out.append(("/".join(path), get(res, path), get(exact, path), None))
    for blk in ("scale_free_RB4prime", "rm_locality_along_A3"):
        for k, v in exact[blk].items():
            if isinstance(v, dict) and "value" in v:
                out.append((blk + "/" + k, res[blk][k]["value"], v["value"], v["jackknife_se"]))
    return out


if __name__ == "__main__":
    report = []
    for path in sys.argv[2:]:
        data = load(path)
        sk = torch.load(path, map_location="cpu", weights_only=False)["sketch"].double().numpy()
        Gs = sk @ sk.T
        grp = np.array([l[0] for l in data["labels"]])
        same = grp[:, None] == grp[None, :]
        Gh = np.where(same, data["gram"], Gs)
        exact = analyse(data)
        rel_norm = np.abs(np.diag(Gs) - np.diag(data["gram"])) / np.diag(data["gram"])
        entry = {"file": path.replace("\\", "/").split("/")[-2], "diag_rel_err_sketch_max": float(rel_norm.max())}
        for name, G in (("hybrid", Gh), ("sketch", Gs)):
            d2 = dict(data, gram=G)
            r = analyse(d2)
            rows = flat(r, exact)
            z = [abs(a - b) / s for _, a, b, s in rows if s and s > 0 and np.isfinite(a) and np.isfinite(b)]
            rel = [abs(a - b) / max(abs(b), 1e-12) for _, a, b, s in rows if s is None]
            entry[name] = {"max_abs_diff_over_jackknife_se": float(max(z)), "median_diff_over_se": float(np.median(z)),
                           "max_rel_diff_estimator_metrics": float(max(rel)),
                           "rows": [(n_, float(a), float(b)) for n_, a, b, _ in rows]}
        report.append(entry)
        print(entry["file"], "diag", "%.2e" % entry["diag_rel_err_sketch_max"],
              "| hybrid max|d|/SE %.3f, max rel %.3f" % (entry["hybrid"]["max_abs_diff_over_jackknife_se"],
                                                        entry["hybrid"]["max_rel_diff_estimator_metrics"]),
              "| sketch max|d|/SE %.3f, max rel %.3f" % (entry["sketch"]["max_abs_diff_over_jackknife_se"],
                                                        entry["sketch"]["max_rel_diff_estimator_metrics"]))
    json.dump(report, open(sys.argv[1], "w"), indent=1)
