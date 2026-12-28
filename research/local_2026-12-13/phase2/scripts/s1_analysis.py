"""Analyse the SYNTHETIC training grids (s1_synth_*.json). Not ACE-Step, not music.
Metrics on 32 held-out prompts, true per-second reward of the policy mean (higher = better, max 0):
  body = true reward seconds 0-23, tail = seconds 24-29, E = tail energy (the biased proxy pays for it),
  exploit = proxy - true over the whole clip. Paired by seed against A3 with the same (bias, coupling)."""
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results"


def load(name):
    return json.loads((R / f"s1_synth_{name}.json").read_text(encoding="utf-8"))


def at(log, u, k):
    for x in log:
        if x["u"] == u:
            return x[k]
    raise KeyError(u)


def ci(v):
    v = np.asarray(v, float)
    se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
    return float(v.mean()), float(v.mean() - 2.571 * se), float(v.mean() + 2.571 * se)  # t(5) 95%


def main():
    out = {"label": "SYNTHETIC small-MLP experiment; not ACE-Step; not music"}
    lines = [out["label"]]
    res = load("main")
    runs = {}
    for r in res:
        c = r["cfg"]
        runs[(c["method"], c["bias"], c["coupling"], c["seed"])] = r["log"]
    methods = sorted({k[0] for k in runs}, key=lambda m: (m != "A3", m))
    for bias in (0.0, 1.0):
        for coup in ("high", "low"):
            lines.append(f"\n== bias {bias} coupling {coup}: mean over 6 seeds; [diff vs A3, paired, 95% t-CI]")
            lines.append(f"{'method':18} {'body@100':>8} {'body@200':>8} {'body@600':>8} {'tail@600':>8} {'E@600':>6} {'dev@600':>8} {'exploit':>7} | d_body@100 | d_body@600 | d_tail@600 | d_E@600")
            for m in methods:
                seeds = [s for s in range(6) if (m, bias, coup, s) in runs]
                if not seeds:
                    continue
                g = lambda u, k, mm=m: np.array([at(runs[(mm, bias, coup, s)], u, k) for s in seeds])
                ex = g(600, "eval_proxy") - (g(600, "eval_body") * 24 + g(600, "eval_tail") * 6) / 30
                row = {"body100": g(100, "eval_body"), "body200": g(200, "eval_body"), "body600": g(600, "eval_body"),
                       "tail600": g(600, "eval_tail"), "E600": g(600, "eval_tail_energy"), "dev600": g(600, "dev"), "exploit": ex}
                base = {"body100": g(100, "eval_body", "A3"), "body600": g(600, "eval_body", "A3"),
                        "tail600": g(600, "eval_tail", "A3"), "E600": g(600, "eval_tail_energy", "A3")}
                d = {k: ci(row[k] - base[k]) for k in base}
                out[f"{m}|{bias}|{coup}"] = {**{k: float(v.mean()) for k, v in row.items()}, **{f"d_{k}": v for k, v in d.items()}}
                f = lambda t: f"{t[0]:+.3f}[{t[1]:+.3f},{t[2]:+.3f}]"
                lines.append(f"{m:18} {row['body100'].mean():8.3f} {row['body200'].mean():8.3f} {row['body600'].mean():8.3f} {row['tail600'].mean():8.3f} "
                             f"{row['E600'].mean():6.2f} {row['dev600'].mean():8.4f} {row['exploit'].mean():7.3f} | {f(d['body100'])} | {f(d['body600'])} | {f(d['tail600'])} | {f(d['E600'])}")
    # momentum grid: AdamW vs SGD around the lambda switch at u=100
    mom = load("momentum")
    lines.append("\n== momentum grid (bias 1, coupling high): eval body/tail/E around the switch at u=100; mean over 6 seeds")
    mm = {}
    for r in mom:
        c = r["cfg"]
        mm.setdefault((c["method"], c["opt"]), []).append(r["log"])
    for (m, opt), logs in sorted(mm.items()):
        us = [0, 50, 100, 110, 120, 150, 200, 300, 600]
        b = [np.mean([at(L, u, "eval_body") for L in logs]) for u in us]
        t = [np.mean([at(L, u, "eval_tail") for L in logs]) for u in us]
        e = [np.mean([at(L, u, "eval_tail_energy") for L in logs]) for u in us]
        out[f"mom|{m}|{opt}"] = {"u": us, "body": b, "tail": t, "E": e}
        lines.append(f"{m:15} {opt:5} body " + " ".join(f"{x:+.3f}" for x in b) + " | E " + " ".join(f"{x:.2f}" for x in e))
    lines.append("   (u = " + ", ".join(map(str, [0, 50, 100, 110, 120, 150, 200, 300, 600])) + ")")
    if (R / "s1_synth_ref.json").exists():
        ref = load("ref")
        lines.append("\n== reference-regularisation grid (bias 1, coupling high): u=600 means over 6 seeds")
        rr = {}
        for r in ref:
            c = r["cfg"]
            L = r["log"]
            rr.setdefault((c["method"], c["ref"]), []).append((at(L, 600, "eval_body"), at(L, 600, "eval_tail"), at(L, 600, "eval_tail_energy"), at(L, 600, "dev"), at(L, 100, "eval_body")))
        for (m, refc), v in sorted(rr.items()):
            v = np.array(v)
            out[f"ref|{m}|{refc}"] = v.mean(0).tolist()
            lines.append(f"{m:18} ref {refc:5}: body@100 {v[:, 4].mean():+.3f} body@600 {v[:, 0].mean():+.3f} tail {v[:, 1].mean():+.3f} E {v[:, 2].mean():.2f} dev {v[:, 3].mean():.4f}")
    if (R / "s1_synth_floor.json").exists():
        fl = load("floor")
        us = [0, 100, 140, 200, 260, 300, 400, 600, 800, 1000, 1200]
        lines.append("\n== floor/reset grid (bias 1, 1200 updates): eval body (true reward 0-23 s) / tail energy; mean over 6 seeds; paired d vs A6 at 1200")
        ff = {}
        for r in fl:
            c = r["cfg"]
            ff.setdefault((c["method"], c["coupling"]), {})[c["seed"]] = r["log"]
        for coup in ("high", "low"):
            lines.append(f"-- coupling {coup}; u = " + ",".join(map(str, us)))
            for m in ("A3", "A6", "A6_switch_100", "A6_switch_100_reset", "A6_anneal_150_250", "A6_floor25", "A6_floor50", "A6_calib70", "A6_calib70_floor25"):
                if (m, coup) not in ff:
                    continue
                runs_ = ff[(m, coup)]
                b = [np.mean([at(L, u, "eval_body") for L in runs_.values()]) for u in us]
                e = [np.mean([at(L, u, "eval_tail_energy") for L in runs_.values()]) for u in us]
                tl = np.mean([at(L, 1200, "eval_tail") for L in runs_.values()])
                db = ci([at(runs_[s], 1200, "eval_body") - at(ff[("A6", coup)][s], 1200, "eval_body") for s in runs_])
                dt = ci([at(runs_[s], 1200, "eval_tail") - at(ff[("A6", coup)][s], 1200, "eval_tail") for s in runs_])
                out[f"floor|{m}|{coup}"] = {"u": us, "body": b, "E": e, "tail1200": float(tl), "d_body1200_vs_A6": db, "d_tail1200_vs_A6": dt}
                lines.append(f"{m:20} body " + " ".join(f"{x:+.3f}" for x in b) + f" | E@1200 {e[-1]:.2f} tail@1200 {tl:+.3f} | d_body vs A6 {db[0]:+.3f}[{db[1]:+.3f},{db[2]:+.3f}] d_tail {dt[0]:+.3f}[{dt[1]:+.3f},{dt[2]:+.3f}]")
    (R / "s1_analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (R.parent / "logs/s1_analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
