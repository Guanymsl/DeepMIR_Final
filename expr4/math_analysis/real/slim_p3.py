"""Shrink the lab outputs of eps_probe.py / gradscale_log.py / adam_sim_measured.py into the committed real/data files.

Usage: python slim_p3.py --eps <eps_probe.json> --gs <gradscale_log.json> --sim <adam_sim_measured.json> --out real/data
Keeps every number p3_eps_mechanism.py reads; drops per-module eps lists except at r200 (eps 0, 1e-7, 1e-6) and the
absolute paths of the runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

KEEP_FIN = ("n", "u_norm_ratio_to_ref", "cos_to_ref", "frac_sqrtv_lt_e", "mean_phi", "drift_cf_ratio", "d2",
            "drift_share_lt_eps", "drift_share_lt_10eps", "frac_lt_10eps", "mean_phi_s2", "mean_s2")


def fin(x):
    return {k: x[k] for k in KEEP_FIN if k in x}


def r6(x):
    if isinstance(x, float):
        return float(f"{x:.6g}")
    if isinstance(x, list):
        return [r6(v) for v in x]
    if isinstance(x, dict):
        return {k: r6(v) for k, v in x.items()}
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", required=True)
    ap.add_argument("--gs", required=True)
    ap.add_argument("--sim", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    E = json.load(open(a.eps, encoding="utf-8"))
    out = {"eps_list": E["eps_list"], "runs": {}, "column_profile_corr": E["column_profile_corr"],
           "cross_run_weight_cos": E["cross_run_weight_cos"], "missing": E["missing"]}
    idx = [E["eps_list"].index(e) for e in (0.0, 1e-7, 1e-6)]
    for run, rec in E["runs"].items():
        R = {}
        for r, ent in rec["rounds"].items():
            e = {"step": ent["step"], "eps": ent["eps"], "lr": ent["lr"], "global": fin(ent["global"]),
                 "groups": {k: fin(v) for k, v in ent["groups"].items()},
                 "anatomy": {mk: {ab: {k: v for k, v in d.items() if k in ("norm2", "dnorm2", "mean_v", "frac_lt_10eps",
                                                                            "median_log10_sqrtv", "shape", "twoway")}
                                  for ab, d in a_.items() if ab in ("A", "B")} for mk, a_ in ent["anatomy"].items()}}
            if "modules" in ent:
                e["layers"] = {k: fin(v) for k, v in ent["layers"].items()}
                e["modules"] = {k: {"n": v["n"], "frac_lt_10eps": v["frac_lt_10eps"],
                                    "drift_share_lt_10eps": v["drift_share_lt_10eps"],
                                    "u_norm_ratio_eps0_1e-7_1e-6": [v["u_norm_ratio_to_ref"][i] for i in idx],
                                    "cos_eps0_1e-7_1e-6": [v["cos_to_ref"][i] for i in idx]} for k, v in ent["modules"].items()}
                e["weight_space_attr"] = ent["weight_space_attr"]
            R[r] = e
        out["runs"][run] = {"rel": rec["rel"], "n_params": rec["n_params"], "B0_all_zero": rec["B0_all_zero"], "rounds": R}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(r6(out), open(Path(a.out) / "eps_probe_slim.json", "w", encoding="utf-8"), separators=(",", ":"))
    G = json.load(open(a.gs, encoding="utf-8"))
    json.dump({k: (None if v is None else {"grad_norm": r6(v["grad_norm"]), "lr": sorted({x for x in v["lr"] if x is not None})})
               for k, v in G.items()}, open(Path(a.out) / "gradscale_log.json", "w", encoding="utf-8"), separators=(",", ":"))
    S = json.load(open(a.sim, encoding="utf-8"))
    json.dump(r6(S), open(Path(a.out) / "adam_sim_measured.json", "w", encoding="utf-8"), indent=0)


if __name__ == "__main__":
    main()
