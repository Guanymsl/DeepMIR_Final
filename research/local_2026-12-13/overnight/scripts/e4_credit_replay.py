"""E4: offline temporal-credit replay on saved training reward matrices (CPU).

NOT model training: each method is applied to the same logged reward groups, so we measure
how the credit itself behaves (energy split body/tail, saturation, constraint residuals,
perturbation sensitivity, cost), not what the policy would have learned.
Sources: (a) Codex's capture of 24 runs x (16 early + 32 late) groups; (b) full 640-update
logs of five s45/s46 runs fetched read-only. Uses the committed tnft/credit.py (credit_ref).
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

import credit_ref as C
torch.set_num_threads(2)
from common import B, RES, write

ROLL = B / "codex_independent_audit/advanced_2026-12-12/cluster_development_and_rollouts.json"
FULL = RES / "full_logs_s45_s46.json"

METHODS = {  # name -> credit_weights kwargs (arm letters follow scripts/research_matrix.py)
    "A3_standard": dict(method="standard"),
    "A5_clip_centered": dict(method="clip_centered"),
    "A6_double_centered": dict(method="double_centered"),
    "A6_perm": dict(method="double_centered", placebo="temporal_permutation"),
    "A7_global_preserving_proj": dict(method="global_preserving", mapping="projection"),
    "A8_joint": dict(method="double_centered", mapping="joint"),
    "matched_scalar_avg": dict(method="double_centered", placebo="average"),
    "A6_smooth3": dict(method="double_centered", smoothing="moving_average"),
    "A6_posnorm": dict(method="double_centered", normalization="position"),
    "group_centered": dict(method="group_centered"),
}
LAMBDAS = (0, .1, .25, .5, .75, 1, 1.5, 2)


def metrics(r, kw, lam, seed=0, noise=0.0, rng=None):
    rr = torch.tensor(r, dtype=torch.float64)
    if noise:
        rr = rr + torch.tensor(rng.normal(0, noise, size=rr.shape))
    t0 = time.perf_counter()
    w, info = C.credit_weights(rr, strength=lam, seed=seed, **kw)
    dt = time.perf_counter() - t0
    wg = info["global_weight"][:, None]
    dev = (w - wg)  # temporal deviation of per-second weight from the clip's global weight
    q = info["q"]
    return {
        "w": w.numpy(),
        "sat": float(info["saturation_ratio"]),
        "pres_err": float(info["preservation_error"].max()),           # row-mean shift
        "col_resid": float((dev.sum(0)).abs().max()),                  # per-second zero-sum residual
        "dev_rms": float(dev.square().mean().sqrt()),
        "body_energy": float(dev[:, :24].square().mean()),
        "tail_energy": float(dev[:, 24:].square().mean()),
        "glob_rms": float((wg - .5).square().mean().sqrt()),
        "time_ms": dt * 1e3,
        "joint_ok": bool(info["joint_converged"]) if "joint_converged" in info else True,
        "joint_iter": float(info["joint_iterations"]) if "joint_iterations" in info else 0.0,
    }


def groups():
    d = json.loads(ROLL.read_text(encoding="utf-8"))["rollouts"]
    for run, v in d.items():
        if v["config"].get("prompts_per_update"):  # skip R2 batch (32-row) groups here
            continue
        for stage in ("early", "tail"):
            for g in v[stage]:
                yield run, stage, g["update"], np.array(g["r"])


def main():
    out = {"note": "offline credit replay; not training", "methods": list(METHODS), "lambdas": LAMBDAS}
    rng = np.random.default_rng(1213)
    gs = list(groups())
    out["n_groups"] = len(gs)
    # 1) method x lambda x stage table on Codex capture (all 23 R0 runs)
    table = {}
    for name, kw in METHODS.items():
        for lam in LAMBDAS:
            if name == "A3_standard" and lam != 1:
                continue
            for stage in ("early", "tail"):
                rows = []
                for run, st, u, r in gs:
                    if st != stage:
                        continue
                    m = metrics(r, kw, lam, seed=u)
                    m2 = metrics(r, kw, lam, seed=u, noise=0.05, rng=rng)  # reward perturbation sensitivity
                    m["perturb_w_change"] = float(np.sqrt(np.mean((m["w"] - m2["w"]) ** 2)))
                    m.pop("w")
                    rows.append(m)
                agg = {k: float(np.mean([x[k] for x in rows])) for k in rows[0] if k != "joint_ok"}
                agg["joint_ok_frac"] = float(np.mean([x["joint_ok"] for x in rows]))
                agg["tail_body_energy_ratio"] = agg["tail_energy"] / max(agg["body_energy"], 1e-12)
                table[f"{name}|{lam}|{stage}"] = agg
        print("done", name, flush=True)
    out["table"] = table
    # 2) stage trajectory on full logs: where does A6 local credit energy sit over training?
    full = json.loads(FULL.read_text(encoding="utf-8"))
    traj = {}
    for run, rows in full.items():
        series = []
        for j in rows:
            r = np.array(j["r"])
            m = metrics(r, METHODS["A6_double_centered"], 1.0, seed=j["u"])
            rr = r - r.mean(0, keepdims=True)
            series.append({"u": j["u"], "R": j["R"], "dev": j["dev"], "gn": j["gn"],
                           "body_energy": m["body_energy"], "tail_energy": m["tail_energy"], "sat": m["sat"],
                           "r_body_sd": float(r[:, :24].mean(1).std()), "r_tail_sd": float(r[:, 24:].mean(1).std()),
                           "r_tail_mean": float(r[:, 24:].mean()), "r_body_mean": float(r[:, :24].mean()),
                           "within_body_sd": float(rr[:, :24].std()), "within_tail_sd": float(rr[:, 24:].std())})
        traj[run] = series
    out["trajectory"] = traj
    write(RES / "e4_credit_replay.json", out)
    print("written", flush=True)


if __name__ == "__main__":
    main()
