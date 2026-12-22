"""Read-only per-coordinate probe of the saved AdamW state (CPU, 2 threads).

Usage: python adam_state_probe.py --root <EXPR4_ROOT> --out <OUT_DIR>
For every run (same list as drift_geometry.py) and checkpoint r in {50, 100, 150, 200}:
  sqrt(v_hat) distribution, fraction of near-inactive coordinates (sqrt(v_hat) < eps, < 10 eps; |u| < .01 with
  u = m_hat / (sqrt(v_hat) + eps)), the eps-shrink factor E_i[(sqrt(v_hat_i) / (sqrt(v_hat_i) + eps))^2] (the factor by
  which eps shortens a noise-driven Adam walk if the state were stationary), the per-coordinate signal estimate
  s2_i = (m_hat_i^2 / v_hat_i - b) / (1 - b), b = (1 - beta1) / (1 + beta1) (excess consistency over white noise),
  E_i[sqrt(phi_i)] (pure-noise point prediction of kappa is .181 * E_i[sqrt(phi_i)]),
  and the same statistics per group (LoRA A / B x self / cross attention x projection) and per module.
Nothing is written next to the runs; one JSON goes to --out.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time
from pathlib import Path

import torch

torch.set_num_threads(2)

RUNS = {
    "nft_s42_formal": "runs/diffusion_nft", "nft_s42_R03": "ext/R03_nft_rep5090/runs/diffusion_nft",
    "nft_s43": "ext/P2_Q4_high_weak_s43_u200/run", "nft_s44": "ext/P2_Q4_high_weak_s44_u200/run",
    "ddpo_s42_formal": "runs/ddpo", "ddpo_s42_R04": "ext/R04_ddpo_rep5090/runs/ddpo",
    "ddpo_s43": "ext/P2_DDPO_formal_s43_u600/run", "ddpo_s44": "ext/P2_DDPO_formal_s44_u600/run",
    "ddpo_s45": "ext/P2_DDPO_b04_s45/run", "ddpo_s46": "ext/P2_DDPO_b04_s46/run",
}
# XM and REG are excluded on purpose until their pre-registered predictions are scored (XM_EPS_PREREG.md, Q2-pre).
EXTRA_GLOBS = ["ext/P2_Q4_*strong*/run", "ext/P2_V1D_*/run"]
QS = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]


def group_of(name):
    ab = "A" if "lora_A" in name else ("B" if "lora_B" in name else "?")
    att = "cross" if "cross" in name else "self"
    proj = "o"
    for key, lab in (("q_proj", "q"), ("to_q", "q"), ("k_proj", "k"), ("to_k", "k"), ("v_proj", "v"), ("to_v", "v")):
        if key in name:
            proj = lab
            break
    return ab, att, proj


def short(name):
    m = re.search(r"\.(\d+)\.", name)
    ab, att, proj = group_of(name)
    return f"L{m.group(1) if m else '?'}.{att}.{proj}.{ab}"


def summarize(sv, u, eps, b):
    n = sv.numel()
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(0))[:2_000_000]
    qsv = torch.quantile(sv[idx], torch.tensor(QS, dtype=sv.dtype)).tolist()
    au = u.abs()
    act = sv > 10 * eps
    s2 = ((u ** 2) - b) / (1 - b)
    return {"n": int(n), "frac_sqrtv_lt_eps": float((sv < eps).float().mean()),
            "frac_sqrtv_lt_10eps": float((sv < 10 * eps).float().mean()),
            "frac_abs_u_lt_.01": float((au < 0.01).float().mean()),
            "eps_shrink": float(((sv / (sv + eps)) ** 2).mean()),
            "E_sqrt_phi": float((sv / (sv + eps)).mean()),
            "sqrt_v_quantiles": dict(zip(map(str, QS), qsv)),
            "abs_u_mean": float(au.mean()), "abs_u_median": float(torch.quantile(au[idx], 0.5)),
            "abs_u_mean_active": float(au[act].mean()) if bool(act.any()) else None,
            "s2_mean_active": float(s2[act].mean()) if bool(act.any()) else None,
            "frac_u2_gt_.5": float((u ** 2 > 0.5).float().mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, nargs="+", default=[50, 100, 150, 200])
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = dict(RUNS)
    for gpat in EXTRA_GLOBS:
        for d in sorted(glob.glob(str(root / gpat)))[:24]:
            runs.setdefault(Path(d).parent.name, os.path.relpath(d, root))
    t0 = time.time()
    res = {"runs": {}, "missing": []}
    for label, rel in runs.items():
        ck = root / rel / "checkpoints"
        rounds = [r for r in a.rounds if (ck / f"round_{r:03d}" / "state.pt").exists()]
        if not rounds:
            res["missing"].append(rel)
            continue
        rec = {}
        for r in rounds:
            s = torch.load(ck / f"round_{r:03d}" / "state.pt", map_location="cpu", weights_only=False)
            keys = list(s["lora"].keys())
            opt = s["optimizer"]
            g = opt["param_groups"][0]
            ids = [i for grp in opt["param_groups"] for i in grp["params"]]
            b1, b2 = g["betas"]
            eps = g["eps"]
            b = (1 - b1) / (1 + b1)
            svs, us, groups, mods = [], [], {}, []
            for i, k in zip(ids, keys):
                st = opt["state"].get(i)
                if st is None:
                    continue
                t = float(st["step"])
                mh = st["exp_avg"].double() / (1 - b1 ** t)
                vh = st["exp_avg_sq"].double() / (1 - b2 ** t)
                sv = vh.sqrt().reshape(-1)
                u = (mh.reshape(-1) / (sv + eps))
                svs.append(sv); us.append(u)
                gk = "/".join(group_of(k))
                groups.setdefault(gk, ([], []))
                groups[gk][0].append(sv); groups[gk][1].append(u)
                mods.append((short(k), float((sv < 10 * eps).float().mean()), float(((sv / (sv + eps)) ** 2).mean()), int(sv.numel())))
            SV, U = torch.cat(svs), torch.cat(us)
            entry = {"global": summarize(SV, U, eps, b), "eps": eps, "step": t,
                     "groups": {gk: summarize(torch.cat(v[0]), torch.cat(v[1]), eps, b) for gk, v in groups.items()}}
            mods.sort(key=lambda x: -x[1])
            entry["modules_frac_inactive_gt_.5"] = sum(1 for m in mods if m[1] > 0.5)
            entry["modules_top10_inactive"] = mods[:10]
            entry["n_modules"] = len(mods) // 2
            rec[str(r)] = entry
            del s, SV, U, svs, us, groups
        res["runs"][label] = rec
        print(label, "done", round(time.time() - t0, 1), flush=True)
    res["seconds"] = time.time() - t0
    json.dump(res, open(out / "adam_state_probe.json", "w"), indent=1)
    print("wrote", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
