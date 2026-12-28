"""R2 offline: why low-LR R2 (both arms) finished 320 samples while R1 A6 aborted at 244 (OFFLINE LOG ANALYSIS).
Read-only inputs: Codex's audit copies of R2 logs, R1 logs fetched read-only into cache/r1logs, R0 2560 logs.
No causal claims: arms differ in several factors at once (LR, LoRA r/alpha, prompts/update, timesteps/sample,
reference coefficient, abort window). Output: results/r2_offline.json, logs/r2_offline.txt.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c2 import B, RES, write  # noqa: E402

TK = B / "codex_independent_audit/takeover_2026-12-12"
ROOT = Path(__file__).resolve().parents[1]
ARMS = {  # name: (log, lr, r, alpha, prompts/update, timesteps/sample, ref coef, abort window)
    "R1_A3": (ROOT / "cache/r1logs/r1_A3.jsonl", 1e-4, 16, 32, 1, 8, 1e-4, 20),
    "R1_A6": (ROOT / "cache/r1logs/r1_A6.jsonl", 1e-4, 16, 32, 1, 8, 1e-4, 20),
    "R2_A3": (TK / "rubric320/A3/train_log.jsonl", 3e-4, 32, 64, 8, 39, 1e-3, 5),
    "R2_A6": (TK / "rubric320/A6/train_log.jsonl", 3e-4, 32, 64, 8, 39, 1e-3, 5),
    "R2lr_A3": (TK / "sunday_live_0408/lower_A3/train_log.jsonl", 1e-4, 32, 64, 8, 39, 1e-3, 5),
    "R2lr_A6": (TK / "sunday_live_0408/lower_A6/train_log.jsonl", 1e-4, 32, 64, 8, 39, 1e-3, 5),
}


def rows(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def main():
    out, lines = {}, []
    R0 = json.loads((B / "overnight_local_2026-12-13/results/all_dev_budget2560.json").read_text(encoding="utf-8"))
    r0 = {}
    for k, v in R0.items():
        arm = k.split("_budget2560_")[1].rsplit("_s", 1)[0]
        if arm in ("A3", "A6") and len(v) >= 640:
            r0.setdefault(arm, []).append(np.array([x[1] for x in v[:640]], float))
    for arm in ("A3", "A6"):
        d = np.median(np.stack(r0[arm]), 0)  # dev after update u+1 (u zero-based), median over seeds
        out[f"R0_{arm}"] = {"lr": 1e-5, "r": 8, "alpha": 8, "ppu": 1, "tps": 4, "ref": 1e-4, "steps": list(range(1, 641)),
                            "samples": [4 * (i + 1) for i in range(640)], "dev": d.tolist(), "n_seeds": len(r0[arm])}
    for name, (p, lr, r, al, ppu, tps, ref, win) in ARMS.items():
        L = rows(p)
        dev = np.array([x["reference_deviation"] for x in L])
        gn = np.array([x["gradient_norm"] for x in L])
        sat = np.array([x["saturation_ratio"] for x in L])
        lrms = np.array([x["local_advantage_rms"] for x in L])
        kap = [k for x in L for k in x.get("per_prompt_kappa", [])]
        steps = np.array([x["optimizer_updates"] for x in L])
        samples = np.array([x["generated_samples"] for x in L])
        # dev logged at update u is measured before that update's step? use optimizer_updates as the clock as logged
        out[name] = {"lr": lr, "r": r, "alpha": al, "ppu": ppu, "tps": tps, "ref": ref, "abort_window": win,
                     "steps": steps.tolist(), "samples": samples.tolist(), "dev": dev.tolist(), "gn": gn.tolist(),
                     "sat_mean": float(sat.mean()), "local_rms_mean": float(lrms.mean()),
                     "kappa": {"mean": float(np.mean(kap)), "p05": float(np.percentile(kap, 5)), "p95": float(np.percentile(kap, 95))} if kap else None,
                     "pairs_per_step": ppu * 4 * tps, "seconds": float(L[-1]["elapsed_seconds"])}
    # matched comparisons
    def at(name, key, val):
        d = out[name]
        xs = np.array(d[key]); i = np.searchsorted(xs, val)
        return float(d["dev"][i]) if i < len(xs) and xs[i] == val else None
    tab = {}
    for name, d in out.items():
        m = np.array(d["dev"]) > 0
        st = np.array(d["steps"])[m]; dv = np.array(d["dev"])[m]
        sl = float(np.polyfit(np.log(st), np.log(dv), 1)[0]) if m.sum() >= 3 else None
        tab[name] = {"dev@step10": at(name, "steps", 10), "dev@step40": at(name, "steps", 40), "dev@step61": at(name, "steps", 61),
                     "dev@samples160": at(name, "samples", 160), "dev@samples244": at(name, "samples", 244), "dev@samples320": at(name, "samples", 320),
                     "growth_exponent_steps": sl, "steps_per_320_samples": 320 // (4 * d["ppu"]),
                     "lr_x_steps_at_320": d["lr"] * 320 // (4 * d["ppu"]),
                     "alpha_over_r": d["alpha"] / d["r"], "pairs_per_step": d["ppu"] * 4 * d["tps"]}
    out["table"] = tab
    # dev / (lr * steps)^2 at the last logged step (quadratic small-step law, Codex's RUBRIC_R2 note)
    for name, d in out.items():
        if name == "table":
            continue
        s = d["steps"][-1]; tab[name]["dev_over_(lr*steps)^2_last"] = d["dev"][-1] / (d["lr"] * s) ** 2
    write(RES / "r2_offline.json", out)
    lines.append(f"{'arm':9} {'lr':>7} {'r/a':>6} {'ppu':>3} {'tps':>3} {'ref':>6} {'st/320':>6} {'dev@st10':>9} {'dev@st40':>9} {'dev@s160':>9} {'dev@s244':>9} {'dev@s320':>9} {'expo':>5} {'dev/(lr*N)^2':>12}")
    for name, t in tab.items():
        d = out[name]
        f = lambda v: f"{v:9.5f}" if v is not None else "        -"
        lines.append(f"{name:9} {d['lr']:7.0e} {d['r']:>2}/{d['alpha']:<3} {d['ppu']:>3} {d['tps']:>3} {d['ref']:6.0e} {t['steps_per_320_samples']:6d} "
                     f"{f(t['dev@step10'])} {f(t['dev@step40'])} {f(t['dev@samples160'])} {f(t['dev@samples244'])} {f(t['dev@samples320'])} "
                     f"{t['growth_exponent_steps'] if t['growth_exponent_steps'] is None else round(t['growth_exponent_steps'], 2):>5} {t['dev_over_(lr*steps)^2_last']:12.0f}")
    for name in ARMS:
        d = out[name]
        lines.append(f"{name}: grad_norm first/last {d['gn'][0]:.4f}/{d['gn'][-1]:.4f} max {max(d['gn']):.4f} (clip at 1.0 never active: {max(d['gn']) < 1}); "
                     f"sat {d['sat_mean']:.4f}; local_rms {d['local_rms_mean']:.3f}; kappa {d['kappa']}; wall {d['seconds']:.0f}s")
    (ROOT / "logs/r2_offline.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
