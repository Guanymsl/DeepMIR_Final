"""Condense the B3 checkpoint-step JSONs (copied read-only from the lab) and drift_geometry.json into small tables.

Usage: python extract_b3.py --b3 <dir with P2_B3_*/...json> --dg <drift_geometry.json> --out <data dir>
Outputs (no paths, no account names):
  b3_items.csv      one row per (B3 cell, inputs, round, prompt, clip, timestep): the raw per-item velocity MSE
  b3_velocity.csv   one row per (B3 cell, inputs, round, prompt, timestep): mean over clips of the fixed-input velocity
                    MSE (mse_sde_values) and KL (kl_values), LoRA distance to reference at that checkpoint
  drift_geometry_slim.json   per-run checkpoint geometry and AdamW-state statistics (no per-round training logs)
  train_log_stats.json       per run: grad-norm / reward-std quantiles and advantage-distribution moments
"""
import argparse, csv, glob, json, math, os
from pathlib import Path

CELL = {  # B3 folder -> (method, arm, seed)
    "P2_B3_BANK_nft_s42_R03": ("nft", "c1e-4", 42), "P2_B3_BANK_nft_s43": ("nft", "c1e-4", 43),
    "P2_B3_BANK_nft_s44": ("nft", "c1e-4", 44), "P2_B3_DDPO_s42_formal": ("ddpo", "b.04", 42),
    "P2_B3_DDPO_s42_R04": ("ddpo", "b.04_R04", 42), "P2_B3_FP32_DDPO_s42_R04": ("ddpo", "b.04_R04_fp32", 42),
    "P2_B3FP32_DDPO_s42_R04": ("ddpo", "b.04_R04_fp32", 42),
    "P2_B3_DDPO_s43_u600": ("ddpo", "b.04", 43), "P2_B3_DDPO_s44_u600": ("ddpo", "b.04", 44),
    "P2_B3_DDPO_s45_b04": ("ddpo", "b.04", 45), "P2_B3_DDPO_s46_b04": ("ddpo", "b.04", 46),
    "P2_B3_xseed_s43_strong": ("nft", "c1", 43), "P2_B3_xseed_s44_strong": ("nft", "c1", 44),
    "P2_B3_xseed_s43_weak": ("nft", "c1e-4", 43), "P2_B3_xseed_s44_weak": ("nft", "c1e-4", 44),
    "P2_B3_NFT_exact_s42_v2": ("nft", "c1e-4", 42),
}


def mean(v):
    v = [x for x in v if isinstance(x, (int, float)) and math.isfinite(x)]
    return sum(v) / len(v) if v else None


def b3_rows(b3dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(b3dir, "P2_B3_*", "*.json"))):
        cell = Path(f).parent.name
        if cell not in CELL:
            continue
        d = json.load(open(f, encoding="utf-8"))
        method, arm, seed = CELL[cell]
        for r, ck in d.get("checkpoints", {}).items():
            groups = {k: v for k, v in ck.items() if isinstance(v, dict) and "prompts" in v}
            if "prompts" in ck:
                groups = {"fixed_round0_old": ck}
            for inp, g in groups.items():
                for pi, p in enumerate(g["prompts"]):
                    for j, bt in p.get("by_timestep", {}).items():
                        mse = mean(bt.get("mse_sde_values", []))
                        if mse is None and "mse_sde_norm" in bt:
                            mse = None
                        rows.append({"cell": cell, "method": method, "arm": arm, "seed": seed, "inputs": inp,
                                     "round": int(r), "prompt": pi, "j": int(j), "t": bt.get("timestep"),
                                     "kappa": bt.get("kappa"), "mse_sde": mse, "kl": mean(bt.get("kl_values", [])),
                                     "cos_pol_ref": bt.get("cosine"),
                                     "lora_distance": ck.get("lora_distance_to_reference")})
    return rows


def b3_items(b3dir):
    """Per-item rows (prompt, clip, timestep) of the fixed-input velocity MSE, plus the bank cohort hash, so the
    bank metric can be bootstrapped over items (paired across runs: every cell uses the same bank)."""
    rows = []
    for f in sorted(glob.glob(os.path.join(b3dir, "P2_B3_*", "*.json"))):
        cell = Path(f).parent.name
        if cell not in CELL:
            continue
        d = json.load(open(f, encoding="utf-8"))
        method, arm, seed = CELL[cell]
        for r, ck in d.get("checkpoints", {}).items():
            for inp, g in ck.items():
                if not (isinstance(g, dict) and "prompts" in g):
                    continue
                cohort = (g.get("cohort_sha256") or [""])[0][:16]
                for pi, p in enumerate(g["prompts"]):
                    for c in p.get("clips", []):
                        if isinstance(c.get("mse_sde"), (int, float)):
                            rows.append({"cell": cell, "method": method, "arm": arm, "seed": seed, "inputs": inp,
                                         "round": int(r), "prompt": p.get("sample_id", pi), "clip": c.get("clip"),
                                         "j": c.get("j"), "mse_sde": c["mse_sde"], "kl": c.get("kl"),
                                         "cohort": cohort if inp == "bank" else ""})
    return rows


def log_stats(runs):
    out = {}
    for lab, rec in runs.items():
        log = rec.get("log") or []
        if not log:
            continue
        def col(k, lo=1, hi=10 ** 9):
            v = []
            for x in log:
                try:
                    if lo <= int(float(x["round"])) <= hi:
                        v.append(float(x[k]))
                except (KeyError, ValueError, TypeError):
                    pass
            return v
        def q(v, p):
            if not v:
                return None
            v = sorted(v)
            return v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))]
        adv = []
        for x in log:
            for a in x.get("adv", []):
                try:
                    adv.append(float(a))
                except ValueError:
                    pass
        s = {}
        for k in ("grad_norm", "reward_std"):
            for lo, hi, tag in ((1, 50, "1_50"), (151, 200, "151_200")):
                v = col(k, lo, hi)
                s[f"{k}_median_{tag}"] = q(v, 0.5)
        if adv:
            n = len(adv); m = sum(adv) / n
            var = sum((a - m) ** 2 for a in adv) / n
            s["adv_n"] = n
            s["adv_abs_mean"] = sum(abs(a) for a in adv) / n
            s["adv_kurtosis"] = (sum((a - m) ** 4 for a in adv) / n) / var ** 2 if var > 0 else None
            s["adv_frac_abs_gt_1.5"] = sum(abs(a) > 1.5 for a in adv) / n
            s["adv_max_abs"] = max(abs(a) for a in adv)
        rew = []
        for x in log:
            rr = [float(a) for a in x.get("rew", []) if a not in ("", None)]
            if len(rr) > 1:
                mu = sum(rr) / len(rr)
                rew.append([a - mu for a in rr])
        if rew:
            flat = [a for g in rew for a in g]
            n = len(flat); var = sum(a * a for a in flat) / n
            s["within_group_reward_kurtosis"] = (sum(a ** 4 for a in flat) / n) / var ** 2 if var > 0 else None
        out[lab] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b3", required=True); ap.add_argument("--dg", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = b3_rows(a.b3)
    with open(out / "b3_velocity.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    items = b3_items(a.b3)
    with open(out / "b3_items.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(items[0].keys())); w.writeheader(); w.writerows(items)
    dg = json.load(open(a.dg, encoding="utf-8"))
    slim = {"theta0_groups": list(dg["theta0_groups"].values()), "cross_run": dg["cross_run"], "runs": {}}
    for lab, rec in dg["runs"].items():
        slim["runs"][lab] = {k: v for k, v in rec.items() if k not in ("log",)}
    json.dump(slim, open(out / "drift_geometry_slim.json", "w", encoding="utf-8"), indent=1)
    json.dump(log_stats(dg["runs"]), open(out / "train_log_stats.json", "w", encoding="utf-8"), indent=1)
    print(len(rows), "b3 rows;", len(slim["runs"]), "runs")


if __name__ == "__main__":
    main()
