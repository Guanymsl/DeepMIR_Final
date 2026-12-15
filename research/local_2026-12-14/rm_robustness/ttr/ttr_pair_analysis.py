"""Pre-registered analysis of the temporal trust-region pair (TTR_PAIR_PREREG.md sections 3, 4 and 5). REAL; CPU.
Written 2026-12-14 before any dual_reference_v3 run exists (supersedes ttr_m2_analysis_v1_superseded.py).  Runs on the
lab cluster next to the data; the output JSON has no clip, example or prompt identifiers.

Inputs
  --outcome   the controller's copy of the job outcome whose panel contains both cells (normally ttr3_m2_lane1_s46)
  --fixdev    that job's fixed_state_deviation.json (fixdev_v2; per_state_by_second for every checkpoint)
  --panel     outputs/<job> of that job (arm folders A3, A6, PDA6, PD3A6, M23A6; one .wav + .json sidecar per prompt)
  --panel2    optional: the other job's panel, used only if --panel lacks one cell (cross-job; C3 then needs bitwise
              identical A3 and A6 regenerations, 24 of 24)
  --features  per-clip features computed on the cluster (JSON {"arms": {arm: {example_id: {CE, CU, PC, PQ,
              MuQ_text_sim, last1_rel_db, trailing_silence_s, muq_emb}}}}; muq_emb = path of a .npy vector;
              optional "a0_arms": {"A0": {...}} for the cross-job A0 contrasts)
  --a0-panel  optional: the measurement job's panel with an A0 arm (cross-job descriptive contrasts only)
  --compare   optional: the measurement job's panel, for the bitwise A3 / A6 regeneration check (T3_TEMPORAL s9 m12)
  --target    the drift target (7.7e-4 for seed 46, 1.5e-3 for seed 42); --seed the training seed

Definitions (fixed before data; TTR_PAIR_PREREG s4)
  Fixed-state profile D_t: mean over the 128 fixed states of the per-second mean squared velocity difference
  (fixdev_v2 per_state_by_second); shares p_t = D_t / sum_s D_s; T5 = sum of the last 5 seconds (t = 25..29, 0-based),
  S_pr = 1 / sum p_t^2, Hn = -sum p log p / log 30, M2/G = sqrt(mean D_t^2) / mean D_t (code/temporal_profile.metrics).
  H1 primary CI: paired rollout-cluster bootstrap over the 16 reference rollouts (8 timesteps each; states are ordered
  group-major, sample, timestep), B = 10000; the per-state bootstrap is a sensitivity analysis only.
  H1: "reduced" if dT5 <= -0.08 and the primary CI upper bound < 0; "none" if |dT5| < 0.04 and the primary CI lies in
  (-0.10, 0.10); otherwise "unclear"; "not measured" without a common fixed-state measurement.
  Panel contrasts: paired prompt bootstrap (B = 10000), one RNG per contrast seeded from (20261214, sha256(name)).
  RM body / tail = mean of the sidecar per-second reward over seconds 0-23 / 24-29.  CLAP = sidecar CLAP_center10s
  (primary), CLAP_windows secondary.  fade_cancel = 1[last1_rel_db > -10] (the established H2 definition).
  Diversity: across-prompt mean pairwise cosine distance of MuQ embeddings (one clip per prompt per arm).
  Q (point estimates of M23A6 - PD3A6): "worse" if dPQ <= -0.10 or dCLAP <= -0.02 or dMuQ <= -0.02; else "better" if
  dPQ >= +0.10 and dCLAP >= -0.01 and dMuQ >= -0.01 and dCE >= -0.10 and dCU >= -0.10; else "neutral".
usage: python ttr_pair_analysis.py --outcome O.json --fixdev F.json --panel DIR --features FEAT.json --target 7.7e-4
       --seed 46 --out OUT.json [--panel2 DIR] [--a0-panel DIR] [--compare DIR]"""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np

B, BD, T, TAIL = 10000, 2000, 30, 25
ARM, CTRL = "M23A6", "PD3A6"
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
    pairs = [(ARM, CTRL), (ARM, "A6"), (CTRL, "A6"), (ARM, "A3"), (CTRL, "A3"), (ARM, "PDA6"), (CTRL, "PDA6"),
             (ARM, "DMA6"), (CTRL, "DMA6")]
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
    out["H1_verdict"] = "not measured"
    if e:
        d, ci = e["observed"]["T5"], e["ci95_rollout_bootstrap"]["T5"]          # primary: rollout clusters
        if d <= -0.08 and ci[1] < 0:
            verdict = "reduced"
        elif abs(d) < 0.04 and -0.10 < ci[0] and ci[1] < 0.10:
            verdict = "none"
        else:
            verdict = "unclear"
        sc = e["ci95_state_bootstrap"]["T5"]
        out["H1_verdict"] = verdict
        out["H1_state_bootstrap_sensitivity"] = {"ci95": sc, "same_verdict": (
            (verdict == "reduced" and sc[1] < 0) or (verdict == "none" and -0.10 < sc[0] and sc[1] < 0.10) or
            verdict == "unclear")}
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
    if ARM not in s or CTRL not in s:
        raise ValueError("the outcome does not contain both cells")
    f20 = {a: s[a]["final20_reference_deviation"] for a in (ARM, CTRL)}
    c1 = all(0.5 * target <= v <= 2 * target for v in f20.values())
    r_log = f20[ARM] / f20[CTRL]
    dfix = {r["label"]: r["D_fixed"] for r in raw_fix["checkpoints"]} if raw_fix else {}
    r_fix = dfix[ARM] / dfix[CTRL] if ARM in dfix and CTRL in dfix else None
    c2 = 1 / 1.3 <= r_log <= 1.3 and (r_fix is None or 1 / 1.3 <= r_fix <= 1.3)
    c3 = o.get("state") == "PASS" and o.get("worst_reference_window", 1) <= 0.05 and o.get("matched_eval_pairs") == 24
    return o, {"C1_final20_in_band": c1, "final20": f20, "band": [0.5 * target, 2 * target],
               "C2_matched_global_deviation": c2, "ratio_train_log": r_log, "ratio_fixed_state": r_fix,
               "C3_audits_guard_pairs": c3, "worst_reference_window": o.get("worst_reference_window"),
               "controller_summaries": {a: {k: s[a].get(k) for k in ("c_max_used", "c_final", "first_constrained_update",
                                                                     "constrained_updates", "updates_at_c_max",
                                                                     "adam_final", "gradient_norm_by_80_updates")}
                                        for a in (ARM, CTRL)},
               "all_controls_hold": bool(c1 and c2 and c3)}


def quality_verdict(c):
    d = {k: c[k]["mean"] for k in ("PQ", "CLAP_center10s", "MuQ_text_sim", "CE", "CU")}
    if d["PQ"] <= -0.10 or d["CLAP_center10s"] <= -0.02 or d["MuQ_text_sim"] <= -0.02:
        return "worse"
    if d["PQ"] >= 0.10 and d["CLAP_center10s"] >= -0.01 and d["MuQ_text_sim"] >= -0.01 and d["CE"] >= -0.10 and \
            d["CU"] >= -0.10:
        return "better"
    return "neutral"


def decide(ctrl, h1v, q, c):
    """TTR_PAIR_PREREG s5: ordered rules, the first that holds applies."""
    if not ctrl["all_controls_hold"]:
        return 1, "controls fail: descriptive only; no automatic second seed or follow-up GPU work"
    if q == "better":
        return 2, "add the seed-42 pair (ttr3_pd_5090_s42 + ttr3_m2_5090_s42); pool seeds by joint prompt resampling"
    if q == "worse":
        return 3, "negative: stop the M2 branch; CVaR5 not run"
    if h1v == "none":
        return 4, "negative: coupling defeats penalty shaping (Prop D); stop all penalty-shape branches including CVaR5"
    if h1v == "reduced" and c["PQ"]["mean"] >= 0.05 and c["fade_cancel"]["mean"] > -0.10:
        return 5, "M2 does not reach the extreme seconds: study CVaR5 with a new reviewed launcher"
    if h1v == "reduced":
        return 6, "negative: lower temporal concentration without quality gain; stop M2 and CVaR5"
    return 7, "shape unclear or not measured, quality neutral: record; no automatic follow-up GPU work"


def main(a):
    raw_fix, rows = fixed_state(a.fixdev) if a.fixdev else (None, {})
    outcome, ctrl = controls(a.outcome, raw_fix, a.target)
    res = {"label": "REAL; temporal trust-region pair (PD3A6 p = 1 vs M23A6 p = 2, dual_reference_v3); seed %d; 24 "
                    "development prompts; pre-registered analysis (TTR_PAIR_PREREG s3-s5)" % a.seed,
           "controls": ctrl, "fixed_state": h1(rows, a.seed) if (ARM in rows and CTRL in rows) else
           {"H1_verdict": "not measured", "per_arm": {lab: metrics(X.mean(0)) for lab, X in rows.items()}},
           "fixed_states_sha256": raw_fix["fixed_states_sha256"] if raw_fix else None,
           "gpu": raw_fix.get("gpu") if raw_fix else None}
    features = json.loads(Path(a.features).read_text())
    have = {x.name for x in Path(a.panel).iterdir() if x.is_dir()}
    arms = [x for x in ("A3", "A6", "PDA6", CTRL, ARM) if x in have]
    F, E = merge(a.panel, arms, features)
    res["cross_job_cells"] = []
    if CTRL not in F or ARM not in F:
        if not a.panel2:
            raise ValueError("the panel lacks a cell and no --panel2 was given")
        miss = [x for x in (CTRL, ARM) if x not in F]
        F2, E2 = merge(a.panel2, ["A3", "A6"] + miss, features)
        bit = {x: sum(F[x][i]["wav_sha256"] == F2[x].get(i, {}).get("wav_sha256") for i in F[x]) for x in ("A3", "A6")}
        res["cross_job_bitwise_A3_A6"] = bit
        if bit != {"A3": 24, "A6": 24}:
            ctrl["C3_audits_guard_pairs"] = False; ctrl["all_controls_hold"] = False
        for x in miss:
            F[x], E[x] = F2[x], E2[x]
            arms.append(x)
        res["cross_job_cells"] = miss
    res["means"] = {x: {k: {"mean": float(np.mean([v[k] for v in F[x].values()])), "n": len(F[x])} for k in PANEL_KEYS}
                    for x in arms}
    res["contrasts"], res["diversity"] = {}, {}
    for x, y in ((ARM, CTRL), (ARM, "A6"), (CTRL, "A6"), (ARM, "A3"), (CTRL, "A3"), (ARM, "PDA6"), (CTRL, "PDA6"),
                 ("A6", "A3")):
        if x in F and y in F:
            res["contrasts"][f"{x} - {y}"] = paired(F[x], F[y], f"{x}-{y}")
            res["diversity"][f"{x} - {y}"] = div_contrast(E[x], E[y], f"{x}-{y}")
    c = res["contrasts"][f"{ARM} - {CTRL}"]
    if c["n"] != 24 or c["same_generation_seed_frac"] != 1.0:
        ctrl["C3_audits_guard_pairs"] = False; ctrl["all_controls_hold"] = False
    res["H2_direction"] = {"body_up": c["RM_body24"]["mean"] > 0, "tail_down": c["RM_tail6"]["mean"] < 0,
                           "mean_RM": c["RM_mean"]["mean"]}
    res["Q_verdict"] = quality_verdict(c)
    res["decision_rule"], res["decision"] = decide(ctrl, res["fixed_state"]["H1_verdict"], res["Q_verdict"], c)
    if a.a0_panel:
        a0 = sidecars(Path(a.a0_panel) / "A0")
        f0 = features.get("a0_arms", {}).get("A0")
        if f0:
            for i, s_ in a0.items():
                s_.update({k: f0[i][k] for k in ("CE", "CU", "PC", "PQ", "MuQ_text_sim")})
                s_["fade_cancel"] = float(f0[i]["last1_rel_db"] > -10.0)
                s_["trailing_silence_s"] = float(f0[i]["trailing_silence_s"])
        res["cross_job_vs_A0"] = {x: paired(F[x], a0, f"{x}-A0 cross-job") for x in arms}
    if a.compare:
        res["regeneration_bitwise"] = {}
        for x in ("A3", "A6"):
            ref = {i: v["wav_sha256"] for i, v in sidecars(Path(a.compare) / x).items()}
            res["regeneration_bitwise"][x] = f"{sum(ref.get(i) == v['wav_sha256'] for i, v in F[x].items())} of {len(F[x])} wavs equal"
    Path(a.out).write_text(json.dumps(res, indent=1, allow_nan=False))
    print(json.dumps({"controls": ctrl["all_controls_hold"], "H1": res["fixed_state"]["H1_verdict"],
                      "Q": res["Q_verdict"], "dPQ": c["PQ"]["mean"], "rule": res["decision_rule"],
                      "decision": res["decision"]}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("outcome", "panel", "features", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--fixdev"); p.add_argument("--panel2")
    p.add_argument("--target", type=float, required=True)
    p.add_argument("--seed", type=int, required=True, choices=sorted(INTERP))
    p.add_argument("--a0-panel"); p.add_argument("--compare")
    main(p.parse_args())
