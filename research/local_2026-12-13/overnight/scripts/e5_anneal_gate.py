"""E5: lambda-annealing triggers (real logs), body-gate under real torch AdamW (toy model),
and adaptive-lambda small-sample behaviour (synthetic). Evidence levels are labelled in the output.
"""
import json
from collections import defaultdict

import numpy as np
import torch

from common import RES, write

torch.set_num_threads(2)


# ---------- (1) annealing triggers on real training logs (causal, no future information) ----------
def anneal_triggers():
    full = json.loads((RES / "full_logs_s45_s46.json").read_text(encoding="utf-8"))
    out = {}
    for run, rows in full.items():
        gap_ema, trig, series = None, None, []
        for j in rows:
            r = np.array(j["r"])
            gap = float(r[:, 24:].mean() - r[:, :24].mean())  # tail minus body reward of this batch
            gap_ema = gap if gap_ema is None else 0.95 * gap_ema + 0.05 * gap
            if j["u"] == 40:
                base_gap = gap_ema
            if trig is None and j["u"] > 40 and gap_ema - base_gap >= 0.3:
                trig = j["u"]
            series.append({"u": j["u"], "gap": gap, "gap_ema": gap_ema})
        u = np.array([s["u"] for s in series])
        g = np.array([s["gap_ema"] for s in series])
        out[run] = {"trigger_update_gap_rise_0.3": trig,
                    "trigger_samples": None if trig is None else 4 * trig,
                    "gap_ema_at": {str(k): float(g[np.searchsorted(u, k)]) for k in (40, 160, 320, 480, 639)}}
    schedules = {
        "fixed": lambda u, t: 1.0,
        "switch_at_320": lambda u, t: 1.0 if u < 320 else 0.0,
        "linear_to_0": lambda u, t: max(0.0, 1 - u / 640),
        "delayed_linear": lambda u, t: 1.0 if u < 320 else max(0.0, 1 - (u - 320) / 320),
        "gap_triggered_halflife80": lambda u, t: 1.0 if (t is None or u < t) else 0.5 ** ((u - t) / 80),
    }
    # cumulative temporal-credit budget sum(lambda^2) in the second half (body-decline window, updates 320-640)
    budget = {}
    for name, f in schedules.items():
        budget[name] = {run: float(sum(f(u, out[run]["trigger_update_gap_rise_0.3"]) ** 2 for u in range(320, 640)) / 320)
                        for run in out}
    return {"evidence": "E (real logs); trigger = causal EMA(0.95) of batch tail-minus-body reward rising 0.3 above its value at update 40",
            "runs": out, "second_half_lambda_sq_budget": budget}


# ---------- (2) body gate under real AdamW, toy two-objective model ----------
def body_gate(trials=200, steps=60, seed=0):
    """Shared parameters, body loss Lb and tail loss Lt (random PSD quadratics, conflicting optima).
    Update direction = grad(Lt) + beta*grad(Lb). Question: does raw-gradient projection (PCGrad-style
    'body gate') still protect the body after Adam preconditioning? We log, per step, the first-order
    body change b^T u along the ACTUAL AdamW displacement u, and the realised change in Lb.
    disp_gate projects the actual displacement instead (b^T u <= 0 by construction)."""
    g = torch.Generator().manual_seed(seed)
    modes = [("plain", .1), ("plain", .3), ("plain", 1.), ("plain", 2.), ("plain", 4.), ("pcgrad_raw", .3), ("pcgrad_raw", 1.), ("disp_gate", .3), ("disp_gate", 1.)]
    res = {f"{m}|beta{bt}": defaultdict(list) for m, bt in modes}
    for trial in range(trials):
        d = 32
        A = torch.randn(d, d, generator=g) / d ** .5
        Hb = A @ A.T + 0.1 * torch.eye(d)
        Ct = torch.randn(d, d, generator=g) / d ** .5
        Ht = Ct @ Ct.T + 0.1 * torch.eye(d)
        xb, xt = torch.randn(d, generator=g), torch.randn(d, generator=g) * 2
        Lb = lambda v: 0.5 * (v - xb) @ Hb @ (v - xb)
        Lt = lambda v: 0.5 * (v - xt) @ Ht @ (v - xt)
        for mode, beta in modes:
            key = f"{mode}|beta{beta}"
            x = torch.nn.Parameter(torch.zeros(d))
            opt = torch.optim.AdamW([x], lr=0.05, weight_decay=0.0)
            fo_viol = raw_viol = rel_inc = 0
            dLb = []
            for s in range(steps):
                opt.zero_grad()
                gb = torch.autograd.grad(Lb(x), x)[0]
                gt = torch.autograd.grad(Lt(x), x)[0]
                if mode == "pcgrad_raw" and gt @ gb < 0:
                    gt = gt - (gt @ gb) / (gb @ gb + 1e-12) * gb
                direction = gt + beta * gb
                raw_viol += float(gb @ direction) < 0      # raw descent direction would raise Lb (never for pcgrad)
                x.grad = direction.detach()
                before = x.detach().clone()
                lb0 = float(Lb(before))
                opt.step()
                u = x.detach() - before
                if mode == "disp_gate" and gb @ u > 0:
                    with torch.no_grad():
                        x.copy_(before + u - (gb @ u) / (gb @ gb + 1e-12) * gb)
                    u = x.detach() - before
                fo_viol += float(gb @ u) > 1e-5 * float(gb.norm() * u.norm())           # AdamW displacement raises Lb to first order
                lb1 = float(Lb(x.detach()))
                dLb.append(lb1 - lb0)
                rel_inc += lb1 > lb0 * (1 + 1e-3)
            r = res[key]
            r["raw_direction_body_conflict_frac"].append(raw_viol / steps)
            r["adam_first_order_body_increase_frac"].append(fo_viol / steps)
            r["realised_body_increase_frac_rel1e-3"].append(rel_inc / steps)
            r["mean_dLb_per_step"].append(float(np.mean(dLb)))
            r["final_tail"].append(float(Lt(x.detach())))
            r["final_body"].append(float(Lb(x.detach())))
    return {"evidence": "T (toy quadratic model, real torch.optim.AdamW, 200 trials x 60 steps); not the music model",
            **{k: {kk: float(np.mean(vv)) for kk, vv in v.items()} for k, v in res.items()}}


# ---------- (3) adaptive lambda with few groups (synthetic) ----------
def adaptive_lambda(reps=4000, seed=1):
    rng = np.random.default_rng(seed)
    out = {}
    for signal in (0.0, 0.3):
        for n in (4, 8, 16, 32, 64):
            est_same, est_cross, true_gain_same, true_gain_cross = [], [], [], []
            for _ in range(reps):
                # per-group scalar projections: proxy target y, baseline g0, candidate direction h
                h = rng.normal(signal, 1, n)            # E[h*(y-g0)] = signal * E[h]... simplified 1-D model
                e = rng.normal(0, 1, n)
                resid = signal * h + e                  # y - g0 component along h
                lam_true = signal / (1 + signal ** 2) * (1 + signal ** 2) if signal else 0.0
                lam_same = float(np.clip((h * resid).sum() / (h * h).sum(), 0, 2))
                half = n // 2
                lam_cross = float(np.clip((h[:half] * resid[:half]).sum() / (h[:half] ** 2).sum(), 0, 2))
                # in-sample apparent gain vs out-of-sample gain of chosen lambda (risk reduction)
                est_same.append(lam_same)
                est_cross.append(lam_cross)
                gain = lambda lam, hh, rr: float(((rr) ** 2).mean() - ((rr - lam * hh) ** 2).mean())
                true_gain_same.append(gain(lam_same, h, resid))
                hn, en = rng.normal(signal, 1, n), rng.normal(0, 1, n)
                true_gain_cross.append(gain(lam_cross, hn, signal * hn + en))
            out[f"signal{signal}_n{n}"] = {"lam_same_mean": float(np.mean(est_same)), "lam_cross_mean": float(np.mean(est_cross)),
                                         "lam_cross_sd": float(np.std(est_cross)),
                                         "apparent_in_sample_gain": float(np.mean(true_gain_same)),
                                         "fresh_data_gain_crossfit": float(np.mean(true_gain_cross))}
    return {"evidence": "S (synthetic 1-D projection model)", "results": out}


if __name__ == "__main__":
    write(RES / "e5_anneal_gate.json", {"anneal": anneal_triggers(), "body_gate": body_gate(), "adaptive_lambda": adaptive_lambda()})
    print("written")
