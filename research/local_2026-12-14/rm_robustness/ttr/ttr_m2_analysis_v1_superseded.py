"""Pre-registered analysis of the M2 temporal trust-region pilot (TTR_M2_PREREG.md sections 2, 3 and 5). REAL; CPU.
Written 2026-12-14 before any M2A6 checkpoint, trace or panel exists.  Runs on the lab cluster next to the data; the
output JSON has no clip, example or prompt identifiers.

Inputs
  --outcome   the controller's copy of the job outcome (launch.py output: arm_summaries, ratios, validation, ...)
  --fixdev    the job's fixed_state_deviation.json (fixdev_v2; per_state_by_second for every checkpoint)
  --panel     outputs/<job> (arm folders A3, A6, PDA6, M2A6; one .wav + .json sidecar per prompt)
  --features  per-clip features computed on the cluster (JSON {"arms": {arm: {example_id: {CE, CU, PC, PQ,
              MuQ_text_sim, last1_rel_db, trailing_silence_s, muq_emb}}}}; muq_emb = path of a .npy vector)
  --a0-panel  optional: the measurement job's panel with an A0 arm (cross-job descriptive contrast only)
  --compare   optional: the measurement job's panel, for the bitwise A3 / A6 regeneration check (T3_TEMPORAL s9 m12)
  --target    the drift target (7.7e-4 for seed 46, 1.5e-3 for seed 42)
  --seed      the training seed (selects the T3_TEMPORAL s9 interpolation points)

Definitions (fixed before data)
  Fixed-state profile D_t: mean over the 128 fixed states of the per-second mean squared velocity difference
  (fixdev_v2 per_state_by_second); shares p_t = D_t / sum_s D_s (all seconds of every fixed state are RM-valid);
  T5 = sum_{t >= 25} p_t, S_pr = 1 / sum p_t^2, Hn = -sum p log p / log 30, M2/G = sqrt(mean D_t^2) / mean D_t.
  These are exactly code/temporal_profile.metrics (the measurement-job definitions).
  H1 primary: paired state bootstrap over the 128 states (B = 10000); sensitivity: paired rollout-cluster bootstrap
  over the 16 reference rollouts (states are ordered group-major, sample, timestep; 8 timesteps per rollout).
  Panel contrasts: paired prompt bootstrap (B = 10000), one RNG per contrast seeded from (20261214, sha256(name)).
  RM body / tail = mean of the sidecar per-second reward over seconds 0-23 / 24-29.  CLAP = sidecar CLAP_center10s
  (primary, HW3 protocol), CLAP_windows secondary.  fade_cancel = 1[last1_rel_db > -10] (the established H2 definition).
  Diversity: across-prompt mean pairwise cosine distance of MuQ embeddings (one clip per prompt per arm).
usage: python ttr_m2_analysis.py --outcome O.json --fixdev F.json --panel DIR --features FEAT.json --target 7.7e-4
       --seed 46 --out OUT.json [--a0-panel DIR] [--compare DIR]"""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np

B, BD, T, TAIL = 10000, 2000, 30, 25
ARM, CTRL = "M2A6", "PDA6"
ROLLOUT_STATES = 8           # fixdev_v2: NT timesteps per rollout, states appended rollout by rollout
INTERP = {42: [(1.42e-4, .337), (7.29e-4, .540), (6.66e-3, .695), (8.70e-3, .706)],   # T3_TEMPORAL s9 M1 (2)
          46: [(7.88e-4, .575), (6.52e-3, .737)]}
PANEL_KEYS = ["CE", "CU", "PC", "PQ", "CLAP_center10s", "CLAP_windows", "MuQ_text_sim", "RM_mean", "RM_body24",
              "RM_tail6", "fade_cancel", "trailing_silence_s"]


def rng_for(name):
    return np.random.default_rng([20261214, int(hashlib.sha256(name.encode()).hexdigest()[:12], 16)])


def metrics(d):
    d = np.asarray(d, float)
    p = d / d.sum()
    h = -float(np.sum(p[p > 0] * np.log(p[p > 0])))
    return {"T5": float(p[TAIL:].sum()), "S_pr": float(1 / np.sum(p ** 2)), "Hn": h / math.log(T),
            "M2_over_G": float(math.sqrt(np.mean(d ** 2)) / d.mean()), "G": float(d.mean()),
            "body_D": float(d[:TAIL].mean()), "tail_D": float(d[TAIL:].mean())}


def interp_t5(g, seed):
    """T5 of the unconstrained A6 at the same fixed-state G (linear in log G), T3_TEMPORAL s9 M1 (2)."""
    pts, flag = sorted(INTERP[seed]), "same seed"
    if not pts[0][0] <= g <= pts[-1][0]:
        pts, flag = sorted(INTERP[42] + INTERP[46]), "pooled / extrapolated"
    x, y = np.log([p[0] for p in pts]), [p[1] for p in pts]
    if not pts[0][0] <= g <= pts[-1][0]:
        i = 0 if g < pts[0][0] else len(pts) - 2
        val = y[i] + (math.log(g) - x[i]) * (y[i + 1] - y[i]) / (x[i + 1] - x[i])
        return float(val), flag
    return float(np.interp(math.log(g), x, y)), flag


def fixed_state(fixdev):
    raw = json.loads(Path(fixdev).read_text())
    if raw.get("reference_self_deviation_max", 1.0) > 1e-6:
        raise ValueError("reference self-deviation above the registered tolerance")
    rows = {c["label"]: np.asarray(c["per_state_by_second"], float) for c in raw["checkpoints"]}
    for lab, X in rows.items():
        if X.shape != (raw["n_states"], T):
            raise ValueError(f"{lab}: per_state_by_second has shape {X.shape}")
        if abs(X.mean() - np.mean([c for c in next(r for r in raw["checkpoints"] if r["label"] == lab)
                                     ["D_fixed_by_second"]])) > 1e-9 * max(1.0, X.mean()):
            raise ValueError(f"{lab}: per-state rows do not average to the stored profile")
    return raw, rows


def h1(rows, seed):
    n = len(next(iter(rows.values())))
    if n % ROLLOUT_STATES:
        raise ValueError("state count is not a multiple of the rollout size")
    out = {"per_arm": {lab: metrics(X.mean(0)) for lab, X in rows.items()}}
    for lab in rows:
        g = out["per_arm"][lab]["G"]
        t5i, flag = interp_t5(g, seed)
        out["per_arm"][lab]["T5_minus_same_G_unconstrained_A6"] = {"value": out["per_arm"][lab]["T5"] - t5i,
                                                                   "interpolated_T5": t5i, "points": flag}
    pairs = [(ARM, CTRL), (ARM, "A6"), (CTRL, "A6"), (ARM, "A3"), (CTRL, "DMA6"), (ARM, "DMA6")]
    out["paired"] = {}
    for a, b in pairs:
        if a not in rows or b not in rows:
            continue
        X, Y = rows[a], rows[b]
        obs = {k: metrics(X.mean(0))[k] - metrics(Y.mean(0))[k] for k in ("T5", "S_pr", "Hn", "M2_over_G")}
        obs["log_G_ratio"] = math.log(X.mean() / Y.mean())
        ent = {"observed": obs}
        for scheme in ("state", "rollout"):
            rng = rng_for(f"h1:{scheme}:{a}-{b}")
            if scheme == "state":
                idx = rng.integers(0, n, size=(B, n))
            else:
                m = n // ROLLOUT_STATES
                pick = rng.integers(0, m, size=(B, m))
                idx = (pick[:, :, None] * ROLLOUT_STATES + np.arange(ROLLOUT_STATES)).reshape(B, -1)
            PX, PY = X[idx].mean(1), Y[idx].mean(1)          # B x 30 bootstrap mean profiles
            def vec(P):
                p = P / P.sum(1, keepdims=True)
                with np.errstate(divide="ignore", invalid="ignore"):
                    h = -np.where(p > 0, p * np.log(p), 0).sum(1)
                return {"T5": p[:, TAIL:].sum(1), "S_pr": 1 / (p ** 2).sum(1), "Hn": h / math.log(T),
                        "M2_over_G": np.sqrt((P ** 2).mean(1)) / P.mean(1)}
            vx, vy = vec(PX), vec(PY)
            ent[f"ci95_{scheme}_bootstrap"] = {k: [float(np.quantile(vx[k] - vy[k], .025)),
                                                   float(np.quantile(vx[k] - vy[k], .975))] for k in vx}
        out["paired"][f"{a} - {b}"] = ent
    e = out["paired"].get(f"{ARM} - {CTRL}")
    if e:
        d, ci = e["observed"]["T5"], e["ci95_state_bootstrap"]["T5"]
        if d <= -0.05 and ci[1] < 0:
            verdict = "reduces concentration"
        elif abs(d) < 0.05 and -0.10 < ci[0] and ci[1] < 0.10:
            verdict = "no effect (coupling)"
        else:
            verdict = "partial"
        rc = e["ci95_rollout_bootstrap"]["T5"]
        out["H1_verdict"] = verdict
        out["H1_rollout_sensitivity_agrees"] = (verdict == "reduces concentration" and d <= -0.05 and rc[1] < 0) or \
            (verdict == "no effect (coupling)" and -0.10 < rc[0] and rc[1] < 0.10) or verdict == "partial"
    return out


def sidecars(folder):
    out = {}
    for j in sorted(Path(folder).glob("*.json")):
        m = json.loads(j.read_text())
        r = np.asarray(m["r"], float)
        if r.shape != (T,):
            raise ValueError("expected 30 per-second rewards")
        out[m["example_id"]] = {"gen": m["generation_seed"], "RM_mean": float(r.mean()), "RM_body24": float(r[:24].mean()),
                                "RM_tail6": float(r[24:].mean()), "CLAP_center10s": float(m["CLAP_center10s"]),
                                "CLAP_windows": float(m["CLAP_windows"]),
                                "wav_sha256": hashlib.sha256(j.with_suffix(".wav").read_bytes()).hexdigest()}
    return out


def merge(panel, arms, features):
    F, E = {}, {}
    for a in arms:
        side = sidecars(Path(panel) / a)
        feat = features["arms"][a]
        if set(side) != set(feat):
            raise ValueError(f"{a}: feature rows do not match the sidecars")
        F[a], E[a] = {}, {}
        for i, s in side.items():
            f = feat[i]
            row = dict(s, CE=f["CE"], CU=f["CU"], PC=f["PC"], PQ=f["PQ"], MuQ_text_sim=f["MuQ_text_sim"],
                       fade_cancel=float(f["last1_rel_db"] > -10.0), trailing_silence_s=float(f["trailing_silence_s"]))
            F[a][i] = row
            E[a][i] = np.load(f["muq_emb"]).reshape(-1)
    return F, E


def paired(fx, fy, name):
    ids = sorted(set(fx) & set(fy))
    same = float(np.mean([fx[i]["gen"] not in (None, "") and fx[i]["gen"] == fy[i]["gen"] for i in ids])) if ids else 0.0
    e = {"n": len(ids), "same_generation_seed_frac": same}
    boot = rng_for(name).integers(0, len(ids), size=(B, len(ids)))
    for k in PANEL_KEYS:
        if all(k in fx[i] and k in fy[i] for i in ids):
            d = np.array([fx[i][k] - fy[i][k] for i in ids]); bs = d[boot].mean(1)
            e[k] = {"mean": float(d.mean()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}
    return e


def div(X, idx):
    Y = X[idx] / np.linalg.norm(X[idx], axis=1, keepdims=True)
    same = idx[:, None] == idx[None, :]
    return float((1 - Y @ Y.T)[~same].mean())


def div_contrast(ex, ey, name):
    ids = sorted(set(ex) & set(ey))
    rng = rng_for("div:" + name); X = np.stack([ex[i] for i in ids]); Y = np.stack([ey[i] for i in ids])
    n, full = len(ids), np.arange(len(ids)); obs = div(X, full) - div(Y, full)
    bs = [div(X, j) - div(Y, j) for j in (rng.integers(0, n, n) for _ in range(BD))]
    perm = []
    for _ in range(BD):
        sw = rng.random(n) < 0.5
        perm.append(div(np.where(sw[:, None], Y, X), full) - div(np.where(sw[:, None], X, Y), full))
    return {"n": n, "level_x": div(X, full), "level_y": div(Y, full), "diff": obs,
            "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
            "perm_p_two_sided": float((1 + (np.abs(perm) >= abs(obs)).sum()) / (BD + 1))}


def controls(outcome, raw_fix, target):
    o = json.loads(Path(outcome).read_text())
    s = o["arm_summaries"]
    f20 = {a: s[a]["final20_reference_deviation"] for a in (ARM, CTRL)}
    dfix = {r["label"]: r["D_fixed"] for r in raw_fix["checkpoints"]}
    c1 = all(0.5 * target <= v <= 2 * target for v in f20.values())
    r_log, r_fix = f20[ARM] / f20[CTRL], dfix[ARM] / dfix[CTRL]
    c2 = 1 / 1.3 <= r_log <= 1.3 and 1 / 1.3 <= r_fix <= 1.3
    c3 = o.get("state") == "PASS" and o.get("worst_reference_window", 1) <= 0.05 and o.get("matched_eval_pairs") == 24
    return o, {"C1_final20_in_band": c1, "final20": f20, "band": [0.5 * target, 2 * target],
               "C2_matched_global_deviation": c2, "ratio_train_log": r_log, "ratio_fixed_state": r_fix,
               "C3_audits_guard_pairs": c3, "worst_reference_window": o.get("worst_reference_window"),
               "all_controls_hold": bool(c1 and c2 and c3)}


def decide(ctrl, h1v, c, fade):
    """TTR_M2_PREREG s5 (with the s9 clarification of 'partial improvement')."""
    pq = c["PQ"]["mean"]
    guards = c["CLAP_center10s"]["mean"] >= -0.01 and c["MuQ_text_sim"]["mean"] >= -0.01 and \
        c["CE"]["mean"] >= -0.10 and c["CU"]["mean"] >= -0.10
    substantive = ctrl["all_controls_hold"] and pq >= 0.10 and guards
    partial = 0.05 <= pq < 0.10 and guards
    if not ctrl["all_controls_hold"]:
        return substantive, "controls fail: descriptive only; no automatic second seed"
    if substantive:
        return substantive, "substantive improvement: add ttr_m2_5090_s42 after dm_pair_5090_s42 (pool seeds by joint prompt resampling)"
    if h1v == "no effect (coupling)":
        return substantive, "negative: coupling defeats penalty shaping (Prop D); stop penalty-shape branches including CVaR5"
    if h1v == "reduces concentration" and partial and fade >= -0.10:
        return substantive, "M2 defect (extremes remain): study CVaR5 with a new reviewed launcher"
    if h1v == "reduces concentration":
        return substantive, "negative: lower temporal concentration without quality gain; stop the M2 branch and CVaR5"
    return substantive, "partial mechanism without substantive quality gain: record; no automatic follow-up"


def main(a):
    raw_fix, rows = fixed_state(a.fixdev)
    outcome, ctrl = controls(a.outcome, raw_fix, a.target)
    res = {"label": "REAL; M2 temporal trust-region pilot; seed %d; 24 development prompts; pre-registered analysis "
                    "(TTR_M2_PREREG s2, s3, s5)" % a.seed,
           "controls": ctrl, "fixed_state": h1(rows, a.seed),
           "fixed_states_sha256": raw_fix["fixed_states_sha256"], "gpu": raw_fix.get("gpu")}
    features = json.loads(Path(a.features).read_text())
    arms = ["A3", "A6", CTRL, ARM]
    F, E = merge(a.panel, arms, features)
    res["means"] = {x: {k: {"mean": float(np.mean([v[k] for v in F[x].values()])), "n": len(F[x])} for k in PANEL_KEYS}
                    for x in arms}
    res["contrasts"], res["diversity"] = {}, {}
    for x, y in ((ARM, CTRL), (ARM, "A6"), (ARM, "A3"), (CTRL, "A3"), ("A6", "A3")):
        res["contrasts"][f"{x} - {y}"] = paired(F[x], F[y], f"{x}-{y}")
        res["diversity"][f"{x} - {y}"] = div_contrast(E[x], E[y], f"{x}-{y}")
    c = res["contrasts"][f"{ARM} - {CTRL}"]
    if c["n"] != 24 or c["same_generation_seed_frac"] != 1.0:
        ctrl["C3_audits_guard_pairs"] = False; ctrl["all_controls_hold"] = False
    res["H2_direction"] = {"body_up": c["RM_body24"]["mean"] > 0, "tail_down": c["RM_tail6"]["mean"] < 0,
                           "mean_RM": c["RM_mean"]["mean"]}
    fade = c["fade_cancel"]["mean"]
    res["substantive_improvement"], res["decision"] = decide(ctrl, res["fixed_state"].get("H1_verdict"), c, fade)
    if a.a0_panel:
        a0 = sidecars(Path(a.a0_panel) / "A0")
        f0 = features.get("a0_arms", {}).get("A0")
        if f0:
            for i, s in a0.items():
                s.update({k: f0[i][k] for k in ("CE", "CU", "PC", "PQ", "MuQ_text_sim")})
        res["cross_job_vs_A0"] = {x: paired(F[x], a0, f"{x}-A0 cross-job") for x in arms}
    if a.compare:
        res["regeneration_bitwise"] = {}
        for x in ("A3", "A6"):
            ref = {i: v["wav_sha256"] for i, v in sidecars(Path(a.compare) / x).items()}
            res["regeneration_bitwise"][x] = f"{sum(ref.get(i) == v['wav_sha256'] for i, v in F[x].items())} of {len(F[x])} wavs equal"
    Path(a.out).write_text(json.dumps(res, indent=1, allow_nan=False))
    print(json.dumps({"controls": ctrl["all_controls_hold"], "H1": res["fixed_state"].get("H1_verdict"),
                      "dPQ": c["PQ"]["mean"], "decision": res["decision"]}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("outcome", "fixdev", "panel", "features", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--target", type=float, required=True)
    p.add_argument("--seed", type=int, required=True, choices=sorted(INTERP))
    p.add_argument("--a0-panel"); p.add_argument("--compare")
    main(p.parse_args())
