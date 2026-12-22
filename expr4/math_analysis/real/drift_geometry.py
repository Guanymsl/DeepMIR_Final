"""Read-only drift geometry + saved AdamW moments of Expr4 LoRA checkpoints (CPU, 2 threads).

Usage (lab CPU node, inside the pytorch container; paths are arguments, nothing is hard-coded):
    python drift_geometry.py --root <EXPR4_ROOT> --out <OUT_DIR> [--rounds 0 50 100 150 200]

For every run folder in RUNS (relative to --root; missing ones are skipped and listed) and every saved checkpoint
round (checkpoints/round_XXX/state.pt; read with map_location=cpu, never written) it records:
  parameter drift   ||theta_r - theta_0|| total / LoRA-A / LoRA-B, coordinate concentration (top-1% share, kurtosis)
  weight drift      dW_m = B_r A_r - B_0 A_0 per LoRA module (unscaled; alpha / r = 1 in the formal config), computed
                    through r x r Gram products (no d_out x d_in matrix is formed): ||dW||^2 total, per layer, per
                    projection, participation ratio over modules
  segment geometry  cosines between consecutive checkpoint displacements, in parameter space and in weight space
  AdamW state       bias-corrected m_hat, v_hat at the checkpoint (exp_avg, exp_avg_sq, step; betas / eps / lr from the
                    saved param group): consistency |m_hat| / (sqrt(v_hat) + eps) (mean, median, p90, A vs B), the state
                    step rms(m_hat / (sqrt(v_hat) + eps)) (in units of lr), gradient rms sqrt(mean v_hat), cosine between
                    the momentum direction and the cumulative drift
  cross-run         for runs that share theta_0: cosine of their parameter and weight displacements at equal rounds
It also copies each run's training_log.csv summary (per-round grad norm, reward std, advantages) and extracts the
fixed-bank velocity MSE entries of the B3 diagnostics (ext/P2_B3*/**.json) when present.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import torch

torch.set_num_threads(2)

RUNS = {
    "nft_s42_formal": "runs/diffusion_nft",
    "nft_s42_R03": "ext/R03_nft_rep5090/runs/diffusion_nft",
    "nft_s43": "ext/P2_Q4_high_weak_s43_u200/run",
    "nft_s44": "ext/P2_Q4_high_weak_s44_u200/run",
    "ddpo_s42_formal": "runs/ddpo",
    "ddpo_s42_R04": "ext/R04_ddpo_rep5090/runs/ddpo",
    "ddpo_s43": "ext/P2_DDPO_formal_s43_u600/run",
    "ddpo_s44": "ext/P2_DDPO_formal_s44_u600/run",
    "ddpo_s45": "ext/P2_DDPO_b04_s45/run",
    "ddpo_s46": "ext/P2_DDPO_b04_s46/run",
}
EXTRA_GLOBS = ["ext/P2_Q4_*strong*/run", "ext/P2_XM_*/run", "ext/P2X_REG_*/run", "ext/P2_V1D_*/run"]
# runs whose LoRA layout differs (e.g. ACE-Step v1) are handled the same way: every quantity is per run


def module_key(name: str):
    if "lora_A" in name:
        return name.replace("lora_A", "lora_X"), "A"
    if "lora_B" in name:
        return name.replace("lora_B", "lora_X"), "B"
    return None, None


def layer_of(name: str):
    m = re.search(r"\.(\d+)\.", name)
    return int(m.group(1)) if m else -1


def proj_of(name: str):
    for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if p in name:
            return p
    return "other"


def load(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def flat(d: dict, keys):
    return torch.cat([d[k].detach().double().reshape(-1) for k in keys])


def gram_inner(U1, V1, U2, V2):
    """<U1 V1, U2 V2>_F with U: d_out x k, V: k x d_in, via k x k products."""
    return float(torch.trace((U1.T @ U2) @ (V2 @ V1.T)))


def factors(L: dict, L0: dict, mod: dict):
    """Rank-2r factors of F(L) = B A - B0 A0 for one module: U = [B, -B0], V = [A; A0] (float64)."""
    return (torch.cat([L[mod["B"]].double(), -L0[mod["B"]].double()], 1),
            torch.cat([L[mod["A"]].double(), L0[mod["A"]].double()], 0))


def inner_W(L1, L2, L0, mods):
    """sum over modules of <F(L1), F(L2)>_F and the per-module values (L = None means F = 0)."""
    tot, per = 0.0, {}
    for m, v in mods.items():
        if L1 is None or L2 is None:
            per[m] = 0.0
            continue
        U1, V1 = factors(L1, L0, v)
        U2, V2 = factors(L2, L0, v)
        per[m] = gram_inner(U1, V1, U2, V2)
        tot += per[m]
    return tot, per


def adam_stats(state: dict, keys, lora: dict):
    opt = state.get("optimizer") or {}
    st, groups = opt.get("state", {}), opt.get("param_groups", [])
    if not st or not groups:
        return {"present": False}
    g = groups[0]
    ids = [i for grp in groups for i in grp["params"]]
    if len(ids) != len(keys):
        return {"present": True, "error": f"param count {len(ids)} != lora tensors {len(keys)}"}
    b1, b2 = g["betas"]
    eps, lr, wd = g["eps"], g["lr"], g.get("weight_decay")
    shape_ok = all(tuple(st[i]["exp_avg"].shape) == tuple(lora[k].shape) for i, k in zip(ids, keys) if i in st)
    cons_all, cons_A, cons_B, step_sq, v_sum, n_tot = [], [], [], 0.0, 0.0, 0
    mvec = []
    for i, k in zip(ids, keys):
        if i not in st:
            continue
        s = st[i]
        t = float(s["step"])
        mh = s["exp_avg"].double() / (1 - b1 ** t)
        vh = s["exp_avg_sq"].double() / (1 - b2 ** t)
        u = mh / (vh.sqrt() + eps)
        c = u.abs().reshape(-1)
        cons_all.append(c)
        (cons_A if "lora_A" in k else cons_B).append(c)
        step_sq += float((u ** 2).sum())
        v_sum += float(vh.sum())
        n_tot += u.numel()
        mvec.append(u.reshape(-1))
    call = torch.cat(cons_all)
    q = torch.quantile(call[torch.randperm(call.numel(), generator=torch.Generator().manual_seed(0))[:2_000_000]].float(),
                       torch.tensor([0.5, 0.9]))
    return {"present": True, "shape_ok": shape_ok, "step": t, "betas": [b1, b2], "eps": eps, "lr": lr,
            "weight_decay": wd, "consistency_mean": float(call.mean()), "consistency_median": float(q[0]),
            "consistency_p90": float(q[1]),
            "consistency_mean_A": float(torch.cat(cons_A).mean()) if cons_A else None,
            "consistency_mean_B": float(torch.cat(cons_B).mean()) if cons_B else None,
            "state_step_rms_over_lr": math.sqrt(step_sq / n_tot), "grad_rms": math.sqrt(v_sum / n_tot),
            "_u": torch.cat(mvec)}


def summarize_log(run_dir: Path):
    p = run_dir / "training_log.csv"
    if not p.exists():
        return None
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    keep = [k for k in ("round", "grad_norm", "reward_std", "reference_deviation", "ddpo_kl", "nft_old_deviation")
            if rows and k in rows[0]]
    adv = [k for k in (rows[0].keys() if rows else []) if k.startswith("advantage_")]
    rew = [k for k in (rows[0].keys() if rows else []) if k.startswith("raw_reward_")]
    out = []
    for r in rows:
        rec = {k: r[k] for k in keep}
        rec["adv"] = [r[k] for k in adv]
        rec["rew"] = [r[k] for k in rew]
        out.append(rec)
    return out


def b3_extract(root: Path):
    res = {}
    for f in glob.glob(str(root / "ext" / "P2_B3*" / "**" / "*.json"), recursive=True):
        if os.path.getsize(f) > 50_000_000:
            continue
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        hits = []

        def walk(x, ctx):
            if isinstance(x, dict):
                c = dict(ctx)
                for key in ("round", "inputs", "coefficient", "beta", "item", "j"):
                    if key in x and isinstance(x[key], (int, float, str)):
                        c[key] = x[key]
                for key in ("mse_sde", "msefwd", "kl", "drift"):
                    if key in x and isinstance(x[key], (int, float)):
                        hits.append({**c, key: x[key]})
                    elif key in x and isinstance(x[key], dict) and "median" in x[key]:
                        hits.append({**c, key: x[key]["median"]})
                for v in x.values():
                    walk(v, c)
            elif isinstance(x, list):
                for v in x[:5000]:
                    walk(v, ctx)
        walk(d, {})
        if hits:
            res[os.path.relpath(f, root)] = hits[:4000]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, nargs="+", default=[0, 50, 100, 150, 200])
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    runs = dict(RUNS)
    for gpat in EXTRA_GLOBS:
        for d in sorted(glob.glob(str(root / gpat)))[:24]:
            runs.setdefault(Path(d).parent.name, os.path.relpath(d, root))
    result = {"runs": {}, "missing": [], "theta0_groups": {}}
    keep = {}
    for label, rel in runs.items():
        rd = root / rel
        ck = rd / "checkpoints"
        if not ck.is_dir():
            result["missing"].append(rel)
            continue
        rounds = [r for r in a.rounds if (ck / f"round_{r:03d}" / "state.pt").exists()]
        if 0 not in rounds or len(rounds) < 2:
            result["missing"].append(rel + " (no round 0 or < 2 checkpoints)")
            continue
        s0 = load(ck / "round_000" / "state.pt")
        lora0 = {k: v.detach().float().clone() for k, v in s0["lora"].items()}
        del s0
        keys = list(lora0.keys())
        mods = {}
        for k in keys:
            mk, ab = module_key(k)
            if mk:
                mods.setdefault(mk, {})[ab] = k
        mods = {m: v for m, v in mods.items() if "A" in v and "B" in v}
        th0 = flat(lora0, keys)
        h0 = float(th0.abs().sum())
        result["theta0_groups"].setdefault(f"{h0:.6e}", []).append(label)
        isA = torch.cat([torch.full((lora0[k].numel(),), "lora_A" in k, dtype=torch.bool) for k in keys])
        rec = {"rel": rel, "n_params": int(th0.numel()), "n_modules": len(mods), "rounds": {}, "log": None}
        prev_th, prev_L, prev2_L, prev_seg, prev_round = th0, None, None, None, 0
        seg_cos, segW_cos = [], []
        for r in rounds[1:]:
            s = load(ck / f"round_{r:03d}" / "state.pt")
            lora = {k: v.detach().float().clone() for k, v in s["lora"].items()}
            th = flat(lora, keys)
            d = th - th0
            d2 = d ** 2
            n = d2.numel()
            topk = torch.topk(d2, max(1, n // 100)).values.sum()
            dW2, e_mod = inner_W(lora, lora, lora0, mods)
            per_layer, per_proj = {}, {}
            for m, e in e_mod.items():
                per_layer[layer_of(m)] = per_layer.get(layer_of(m), 0.0) + e
                per_proj[proj_of(m)] = per_proj.get(proj_of(m), 0.0) + e
            ev = torch.tensor(list(e_mod.values()), dtype=torch.float64)
            pr = float(ev.sum() ** 2 / (ev ** 2).sum()) if float((ev ** 2).sum()) > 0 else None
            seg = th - prev_th
            if prev_seg is not None:
                seg_cos.append({"to": r, "cos": float(torch.dot(seg, prev_seg) / (seg.norm() * prev_seg.norm() + 1e-300))})
                # weight space: seg_now = F_r - F_p, seg_prev = F_p - F_pp (F = 0 at round 0)
                rr, _ = inner_W(lora, lora, lora0, mods)
                pp, _ = inner_W(prev_L, prev_L, lora0, mods)
                rp, _ = inner_W(lora, prev_L, lora0, mods)
                qq, _ = inner_W(prev2_L, prev2_L, lora0, mods)
                pq, _ = inner_W(prev_L, prev2_L, lora0, mods)
                rq, _ = inner_W(lora, prev2_L, lora0, mods)
                num = rp - pp - rq + pq
                den1, den2 = rr - 2 * rp + pp, pp - 2 * pq + qq
                segW_cos.append({"to": r, "cos": num / math.sqrt(max(den1, 1e-300) * max(den2, 1e-300))})
            ad = adam_stats(s, keys, lora)
            u = ad.pop("_u", None)
            if u is not None and u.numel() == d.numel():
                ad["cos_momentum_vs_drift"] = float(torch.dot(-u, d) / (u.norm() * d.norm() + 1e-300))
                ad["cos_momentum_vs_last_segment"] = float(torch.dot(-u, seg) / (u.norm() * seg.norm() + 1e-300))
            rec["rounds"][r] = {
                "seg_norm": float(seg.norm()), "seg_from": prev_round,
                "dist": float(d.norm()), "dist_A": float(d[isA].norm()), "dist_B": float(d[~isA].norm()),
                "B_norm": float(th[~isA].norm()), "A0_norm": float(th0[isA].norm()),
                "top1pct_share": float(topk / d2.sum()), "kurtosis": float((d2 ** 2).mean() / d2.mean() ** 2),
                "dW2": dW2, "dW_participation_ratio": pr, "dW2_per_proj": per_proj,
                "dW2_per_layer": {str(k): v for k, v in sorted(per_layer.items())}, "adam": ad}
            del s
            prev_seg, prev2_L, prev_L, prev_th, prev_round = seg, prev_L, lora, th, r
        keep[label] = (lora0, prev_L, rounds[-1], mods)
        rec["segment_cos_param"] = seg_cos
        rec["segment_cos_weight"] = segW_cos
        rec["log"] = summarize_log(rd)
        result["runs"][label] = rec
        print(label, "done", round(time.time() - t0, 1), flush=True)
    # cross-run cosines (last common round only) for runs sharing theta_0
    cross = []
    labels = list(keep)
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            li, lj = labels[i], labels[j]
            if not any(li in g and lj in g for g in result["theta0_groups"].values()):
                continue
            L0, La, ra, mods = keep[li]
            _, Lb, rb, _ = keep[lj]
            if ra != rb:
                continue
            keys = list(L0.keys())
            a_, b_ = flat(La, keys) - flat(L0, keys), flat(Lb, keys) - flat(L0, keys)
            ab, _ = inner_W(La, Lb, L0, mods)
            aa, _ = inner_W(La, La, L0, mods)
            bb, _ = inner_W(Lb, Lb, L0, mods)
            cross.append({"a": li, "b": lj, "round": ra, "cos_param": float(torch.dot(a_, b_) / (a_.norm() * b_.norm())),
                          "cos_weight": ab / math.sqrt(aa * bb)})
    result["cross_run"] = cross
    result["b3_extract"] = b3_extract(root)
    result["seconds"] = time.time() - t0
    json.dump(result, open(out / "drift_geometry.json", "w"), indent=1, default=float)
    print("wrote", out / "drift_geometry.json", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
