"""Predictions of F3, computed from data that existed before any F3 run.   python f3_predict.py bias_drift.json OUT.json
Source: the Base pool correlations (rho) and the drift of the five finished rewards, both in ../bias_drift/bias_drift.json."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
NEW = {"NM3": "-M3", "NPC": "-PC", "CLP": "CLAP"}


def main(argv):
    raw = Path(argv[0]).read_bytes()
    d = json.loads(raw)
    R, D = np.array(d["rho_base"]), np.array(d["raw_u200"]["drift_sd_units"])
    kappa = float((R * D).sum() / (R * R).sum())
    slope = float(((R - R.mean(0)) * (D - D.mean(0))).sum() / ((R - R.mean(0)) ** 2).sum())
    out = {"source_sha256": hashlib.sha256(raw).hexdigest(), "features": d["features"], "unit_sd": d["within_prompt_sd"],
           "kappa": round(kappa, 4), "slope": round(slope, 4), "rho": {}, "proportional": {}, "common_plus_difference": {},
           "common": D.mean(0).round(4).tolist()}
    s = np.array(d["raw_u200"]["drift_by_seed"])                                      # [reward, seed, feature]
    s = (s - s.mean(1, keepdims=True)).reshape(-1, s.shape[2])
    out["seed_cov"] = (s.T @ s / 10).round(6).tolist()                                # pooled over five rewards, 10 degrees of freedom
    for arm, name in NEW.items():
        r = np.array([d["candidates"][name][f][0] for f in d["features"]])
        out["rho"][arm] = r.tolist()
        out["proportional"][arm] = (kappa * r).round(4).tolist()
        out["common_plus_difference"][arm] = (D.mean(0) + slope * (r - R.mean(0))).round(4).tolist()
    out["reversal"] = {"NM3": (-D[d["rewards"].index("R0")]).round(4).tolist(), "NPC": (-D[d["rewards"].index("RPC")]).round(4).tolist()}   # descriptive only
    Path(argv[1]).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("kappa %.3f slope %.3f" % (kappa, slope), d["features"])
    for k in ("proportional", "common_plus_difference"):
        for arm in NEW:
            print(f"{k:24s}{arm} " + " ".join("%+.2f" % v for v in out[k][arm]))
    print("common                      " + " ".join("%+.2f" % v for v in out["common"]))


if __name__ == "__main__":
    main(sys.argv[1:])
