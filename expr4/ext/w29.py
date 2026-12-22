"""Wave 29 method pilots (phase3/docs/W29_PILOT_PREREG.md, committed before any wave-29 record).

Three opt-in pieces, none of which changes an existing item:

1. The train_variant override `spectral_constraint` (ExtTrainer hook; ext/train_variant.py calls the pure functions
   below). One per-clip feature, the spectral centroid f_i (eval.spectral_metrics on the channel mean of the [C, N]
   float32 rollout at its own rate, the offline per-clip path of ext/score.score_set), is computed after the raw M3
   scores R_i of every round, and the advantages use reward_used:
     mode control     reward_used = R (lambda = 0; the shared control of A and B, same code path, f logged)
     mode lagrangian  E1 primal-dual (Pilot A). Anchor = the paired Base table of item `anchor.item` (type
                      w29_base_features: the Base model, B = 0, on the SAME train prompt and rollout seeds of every
                      round, generated through the same NFT rollout call), f_B(r, k).
                        g_r = sum_k f_k / sum_k f_B(r, k) - 1           (paired relative centroid displacement)
                        reward_used_i = R_i + lambda_r * f_i / mean_k f_B(r, k)
                        lambda_{r+1} = max(0, lambda_r + eta * (-epsilon - g_r))
                      i.e. max E[R] s.t. E[g] >= -epsilon (centroid at most epsilon below Base on the training
                      distribution). A NaN f (silent clip) enters the shaping as the round's mean finite f (no
                      contribution after centring) and is left out of g; g = NaN holds lambda. Stop rule:
                      lambda_{r+1} > lambda_max -> W29_STOP.json, NonRetryableError (the run is a negative result).
     mode foa         FOA (Pilot B): within-batch projection of the centred rewards off the centred feature,
                        reward_used = R - beta (f - mean f),  beta = <R - mean R, f - mean f> / ||f - mean f||^2
                      so sum_i (f_i - mean f) (reward_used_i - mean reward_used) = 0 exactly (the observed-feature
                      covariance with the residual reward is 0 by construction, hence also with the group-std
                      advantages). One feature only: G = 4 leaves 3 centred dof; 3 features would leave 0.
                      Skipped (reward_used = R, logged) when a feature is non-finite or ||f - mean f|| = 0.
   Logged per round (SC_FIELDS); verify_run re-derives reward_used, g and the lambda chain from the log.
2. Item type `w29_base_features`: the paired Base anchor table (base_features.csv + BASEF.json).
3. Item types `w29_gate` (statistics + the replication gate, D100 only) and `w29_probe` (random-direction probe,
   forward only). See their docstrings.
"""
from __future__ import annotations

import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np

import common as C

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------------------------- spectral_constraint
SC_MODES = ("control", "lagrangian", "foa")
SC_FEATURE = "centroid_hz"
SC_KEYS = {"control": {"mode", "feature"}, "foa": {"mode", "feature"},
           "lagrangian": {"mode", "feature", "eta", "epsilon", "lambda0", "lambda_max", "anchor"}}
SC_COMPATIBLE = ("seed", "nft.reference_coefficient", "spectral_constraint")   # the only overrides beside it
SC_FIELDS = ["sc_mode", "sc_centroid_hz", "sc_reward_used", "sc_nan", "sc_lambda_used", "sc_lambda_next", "sc_g",
             "sc_base_centroid_hz", "sc_foa_beta", "sc_foa_removed", "sc_foa_cov_res", "sc_foa_skipped"]
ANCHOR_FILE, ANCHOR_REC = "base_features.csv", "BASEF.json"
BASEF_COLS = ["round", "k", "sample_id", "seed", "centroid_hz", "rolloff85_hz", "hf_ratio", "wave_sha256"]
ROUND1_ABS_G_MAX = 0.02            # verify_run: round 1 runs the Base adapter, so g_1 must be ~0 (pairing check)
SC_CODE = ("eval.py", "eval_common.py")


def _num(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"spectral_constraint {what} must be a finite number, got {v!r}")
    return float(v)


def sc_settings(v, method: str, overrides: dict) -> dict:
    """Validated spectral_constraint (exactly the keys of its mode; NFT only; beside seed / reference coefficient)."""
    if method != "diffusion_nft":
        raise ValueError("spectral_constraint applies to diffusion_nft only")
    if not isinstance(v, dict) or v.get("mode") not in SC_MODES:
        raise ValueError(f"spectral_constraint needs mode in {SC_MODES}, got {v!r}")
    mode = v["mode"]
    extra = sorted(set(v) - SC_KEYS[mode])
    if extra:
        raise ValueError(f"spectral_constraint mode {mode}: unknown key(s) {extra} (allowed {sorted(SC_KEYS[mode])})")
    if v.get("feature", SC_FEATURE) != SC_FEATURE:
        raise ValueError(f"spectral_constraint feature must be {SC_FEATURE!r}")
    bad = sorted(set(overrides) - set(SC_COMPATIBLE))
    if bad:
        raise ValueError(f"spectral_constraint is pre-registered beside {list(SC_COMPATIBLE[:2])} only, got {bad}")
    out = {"mode": mode, "feature": SC_FEATURE}
    if mode == "lagrangian":
        eta, eps = _num(v.get("eta"), "eta"), _num(v.get("epsilon"), "epsilon")
        lam0, lmax = _num(v.get("lambda0", 0.0), "lambda0"), _num(v.get("lambda_max", 100.0), "lambda_max")
        if not eta > 0 or not 0 <= eps < 1 or lam0 < 0 or not lmax > lam0:
            raise ValueError(f"spectral_constraint needs eta > 0, 0 <= epsilon < 1, 0 <= lambda0 < lambda_max, got {v!r}")
        a = v.get("anchor")
        if not isinstance(a, dict) or set(a) != {"item"} or not isinstance(a["item"], str) or not a["item"] \
                or "/" in a["item"]:
            raise ValueError(f"spectral_constraint anchor must be {{item: <w29_base_features id>}}, got {a!r}")
        out.update(eta=eta, epsilon=eps, lambda0=lam0, lambda_max=lmax, anchor={"item": a["item"]})
    return out


def centroids(waves, sr: int, cfg: dict) -> np.ndarray:
    """centroid_hz of each [C, N] clip through eval.spectral_metrics (NaN when no frame passes the RMS gate)."""
    import eval as EV
    sc = EV.C.eval_cfg(cfg)["spectral"]
    out = []
    for w in waves:
        x = w.detach().float().cpu().numpy() if hasattr(w, "detach") else np.asarray(w, dtype=np.float32)
        x = np.ascontiguousarray(x, dtype=np.float32)
        out.append(EV.spectral_metrics(x.mean(axis=0), int(sr), sc)["centroid_hz"])
    return np.asarray(out, dtype=np.float64)


def foa_residualize(rewards, f) -> dict:
    """reward_used = R - beta (f - mean f) with the within-batch OLS slope beta (projection; never amplifies)."""
    R = np.asarray(rewards, dtype=np.float64).reshape(-1)
    x = np.asarray(f, dtype=np.float64).reshape(-1)
    if R.shape != x.shape:
        raise ValueError(f"{R.size} rewards but {x.size} feature values")
    Rc = R - R.mean()
    ok = bool(np.isfinite(x).all())
    xc = x - x.mean() if ok else np.zeros_like(x)
    ss = float(xc @ xc)
    if not ok or not ss > 1e-12 * max(1.0, float(np.abs(x).max()) ** 2):
        return {"reward_used": R.copy(), "beta": float("nan"), "removed": 0.0,
                "cov_res": float(np.mean(Rc * xc)) if ok else float("nan"), "skipped": 1}
    beta = float(Rc @ xc) / ss
    used = R - beta * xc
    uc = used - used.mean()
    tot = float(Rc @ Rc)
    return {"reward_used": used, "beta": beta, "removed": (beta * beta * ss / tot) if tot > 0 else 0.0,
            "cov_res": float(np.mean(uc * xc)), "skipped": 0}


def lagrangian_reward(rewards, f, f_base, lam: float) -> dict:
    """reward_used_i = R_i + lam f_i / mean f_B and g = sum f / sum f_B - 1 over the paired finite clips."""
    R = np.asarray(rewards, dtype=np.float64).reshape(-1)
    x = np.asarray(f, dtype=np.float64).reshape(-1)
    b = np.asarray(f_base, dtype=np.float64).reshape(-1)
    if not (R.shape == x.shape == b.shape):
        raise ValueError(f"{R.size} rewards, {x.size} features, {b.size} Base features")
    fin = np.isfinite(x)
    pair = fin & np.isfinite(b)
    bm = float(b[np.isfinite(b)].mean()) if np.isfinite(b).any() else float("nan")
    g = float(x[pair].sum() / b[pair].sum() - 1.0) if pair.any() and b[pair].sum() > 0 else float("nan")
    if not (math.isfinite(bm) and bm > 0) or not fin.any():
        return {"reward_used": R.copy(), "g": g, "base_mean": bm, "nan": int((~fin).sum())}
    xf = np.where(fin, x, x[fin].mean())
    return {"reward_used": R + float(lam) * xf / bm, "g": g, "base_mean": bm, "nan": int((~fin).sum())}


def dual_step(lam: float, g: float, eta: float, epsilon: float, lam_max: float) -> tuple[float, bool]:
    """lambda <- max(0, lambda + eta (-epsilon - g)); g NaN holds lambda. Returns (next, stop = next > lam_max)."""
    if not math.isfinite(g):
        return float(lam), False
    nxt = max(0.0, float(lam) + float(eta) * (-float(epsilon) - float(g)))
    if not math.isfinite(nxt):
        return nxt, True
    return nxt, nxt > float(lam_max)


def sc_step(sc: dict, rewards, f, lam: float | None, f_base=None) -> dict:
    """One round of the hook: {reward_used, log fields, lambda_next, stop}."""
    R = np.asarray(rewards, dtype=np.float64).reshape(-1)
    x = np.asarray(f, dtype=np.float64).reshape(-1)
    log = {"sc_mode": sc["mode"], "sc_centroid_hz": [float(v) for v in x], "sc_nan": int((~np.isfinite(x)).sum())}
    nxt, stop = None, False
    if sc["mode"] == "control":
        used = R.copy()
    elif sc["mode"] == "foa":
        r = foa_residualize(R, x)
        used = r["reward_used"]
        log.update(sc_foa_beta=r["beta"], sc_foa_removed=r["removed"], sc_foa_cov_res=r["cov_res"],
                   sc_foa_skipped=r["skipped"])
    else:
        r = lagrangian_reward(R, x, f_base, float(lam))
        used = r["reward_used"]
        nxt, stop = dual_step(float(lam), r["g"], sc["eta"], sc["epsilon"], sc["lambda_max"])
        log.update(sc_lambda_used=float(lam), sc_lambda_next=nxt, sc_g=r["g"],
                   sc_base_centroid_hz=[float(v) for v in np.asarray(f_base, dtype=np.float64).reshape(-1)])
    log["sc_reward_used"] = [float(v) for v in used]
    return {"reward_used": used, "log": log, "lambda_next": nxt, "stop": stop}


def check_round1(g: float, run_dir) -> None:
    """Round 1 runs the initial adapter (B = 0, = Base): the paired anchor must give |g_1| <= ROUND1_ABS_G_MAX, else the
    table is not paired with this run (W29_STOP.json, NonRetryableError before any further GPU time)."""
    from algorithms import NonRetryableError
    if not (math.isfinite(g) and abs(g) <= ROUND1_ABS_G_MAX):
        C.write_json(Path(run_dir) / "W29_STOP.json", {"rule": "anchor pairing (|g_1| > max)", "g_1": g,
                                                       "max": ROUND1_ABS_G_MAX, "after_round": 1})
        raise NonRetryableError(f"spectral_constraint anchor: round-1 g = {g!r} (|g| > {ROUND1_ABS_G_MAX}); the Base "
                                "table is not paired with this run")


def load_anchor(root, sc: dict, seed: int, rows: list[dict], seeds_of, G: int) -> dict:
    """{round: Base centroids [G]} from the accepted w29_base_features item, checked row by row against the trainer's
    own prompt order and rollout seeds (a mismatch raises NonRetryableError before round 1)."""
    from algorithms import NonRetryableError
    d = Path(root) / "ext" / sc["anchor"]["item"]
    st = C.read_json(d / "STATUS.json", {}) or {}
    rec = C.read_json(d / ANCHOR_REC, {}) or {}
    f = d / ANCHOR_FILE
    bad = []
    if st.get("state") != "PASS" or st.get("mock_rm") or st.get("limited"):
        bad.append(f"STATUS {st.get('state')!r}")
    if not f.is_file() or rec.get("base_features_sha256") != C.sha256_file(f):
        bad.append("base_features.csv missing or sha256 differs from BASEF.json")
    if int(rec.get("seed", -1)) != int(seed) or int(rec.get("group_size", -1)) != int(G):
        bad.append(f"BASEF seed / group size {rec.get('seed')} / {rec.get('group_size')} != {seed} / {G}")
    if bad:
        raise NonRetryableError(f"spectral_constraint anchor {sc['anchor']['item']}: {bad}")
    tab = {}
    for x in C.read_csv(f):
        tab.setdefault(int(x["round"]), {})[int(x["k"])] = x
    out = {}
    for r, row in enumerate(rows, start=1):
        got = tab.get(r) or {}
        want = list(seeds_of(r))
        if sorted(got) != list(range(G)) or any(got[k]["sample_id"] != row["sample_id"] or int(got[k]["seed"]) != want[k]
                                                 for k in range(G)):
            raise NonRetryableError(f"spectral_constraint anchor: round {r} does not match the trainer's prompt / seeds")
        out[r] = np.array([float(got[k]["centroid_hz"]) if got[k]["centroid_hz"] not in ("", "nan") else float("nan")
                           for k in range(G)], dtype=np.float64)
    return out


def _floats(row: dict, k: str) -> list[float]:
    v = row.get(k)
    if v in (None, ""):
        return []
    return [float(t) if t not in ("", "nan", "None") else float("nan") for t in str(v).split(";")]


def log_checks(rows: list[dict], sc: dict, tc: dict) -> dict:
    """verify_run: every row re-derives reward_used (and g / lambda for lagrangian) from the logged raw rewards and
    features; the advantages are the group z-score of reward_used; the lambda chain is consecutive; |g_1| small."""
    from algorithms import group_advantages
    ok_rows, chain, r1 = bool(rows), True, True
    prev = None
    for i, x in enumerate(rows):
        try:
            R, f = np.array(_floats(x, "raw_rewards")), np.array(_floats(x, "sc_centroid_hz"))
            used = np.array(_floats(x, "sc_reward_used"))
            if x.get("sc_mode") != sc["mode"] or not (len(R) == len(f) == len(used)):
                ok_rows = False
                continue
            if sc["mode"] == "control":
                want = R
            elif sc["mode"] == "foa":
                want = foa_residualize(R, f)["reward_used"]
            else:
                lam = float(x["sc_lambda_used"])
                fb = np.array(_floats(x, "sc_base_centroid_hz"))
                lr = lagrangian_reward(R, f, fb, lam)
                want = lr["reward_used"]
                nxt, _ = dual_step(lam, lr["g"], sc["eta"], sc["epsilon"], sc["lambda_max"])
                gl = float(x["sc_g"]) if x.get("sc_g") not in (None, "", "nan") else float("nan")
                if not (math.isclose(nxt, float(x["sc_lambda_next"]), rel_tol=0, abs_tol=1e-9)
                        and (math.isclose(gl, lr["g"], rel_tol=0, abs_tol=1e-9) or not (math.isfinite(gl) or
                                                                                      math.isfinite(lr["g"])))):
                    ok_rows = False
                if i == 0 and not math.isclose(lam, sc["lambda0"], abs_tol=1e-12):
                    chain = False
                if prev is not None and not math.isclose(prev, lam, rel_tol=0, abs_tol=1e-12):
                    chain = False
                prev = float(x["sc_lambda_next"])
                if int(x["round"]) == 1 and not (math.isfinite(lr["g"]) and abs(lr["g"]) <= ROUND1_ABS_G_MAX):
                    r1 = False
            adv = group_advantages(used, float(tc["advantage"]["eps"]))[0].tolist()
            if not (np.allclose(used, want, rtol=0, atol=1e-9)
                    and np.allclose(_floats(x, "advantage_values"), adv, rtol=0, atol=1e-6)):
                ok_rows = False
        except (KeyError, ValueError, TypeError):
            ok_rows = False
    out = {"columns_consistent": ok_rows}
    if sc["mode"] == "lagrangian":
        out.update(lambda_chain=chain, anchor_round1=r1)
    return out


# ---------------------------------------------------------------------------------------------- w29_base_features
BASEF_KEYS = {"id", "type", "question", "seed", "rounds", "group_size", "minutes_estimate", "controller", "expected",
              "notes", "requires_pass"}


def train_rows_and_seeds(cfg: dict, seed: int, rounds: int, G: int):
    """The formal train order (first `rounds` rows) and ExtTrainer.round_seeds of a run with override seed `seed`."""
    rows = C.train_sequence(C.load_split(cfg, "train"))[:rounds]
    if len(rows) != rounds:
        raise ValueError(f"{len(rows)} train prompts for {rounds} rounds")
    salt = () if int(seed) == int(cfg["seed"]) else (f"s{int(seed)}",)          # = apply_overrides' seed rule
    return rows, (lambda r: [C.seed_for("expr4_train", *salt, r, k) for k in range(G)])


def run_base_features(cfg: dict, exp: dict, out, log=None, *, policy=None) -> dict:
    """Paired Base anchor of Pilot A: the Base model (initial LoRA, B = 0, as old = reference adapter) sampled through
    the NFT rollout call policy.sample(prompt, [seed], old=True) on the train prompt of every round r and its rollout
    seeds, i.e. exactly the clips round r of a run with this seed would generate before any update. Per clip:
    centroid_hz / rolloff85_hz / hf_ratio (eval.spectral_metrics) and the float32 wave sha256; no audio is kept."""
    import train as T
    from ext import result
    from ext import train_variant as TV
    bad = sorted(set(exp) - BASEF_KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = log or C.Log(out / "w29_base_features.log")
    base = TV.formal_base(cfg)
    seed, R, G = int(exp["seed"]), int(exp["rounds"]), int(exp["group_size"])
    if R != int(base["train"]["rounds"]) or G != int(base["train"]["group_size"]):
        raise ValueError(f"{exp['id']}: rounds / group_size must be the formal {base['train']['rounds']} / "
                         f"{base['train']['group_size']}")
    rows, seeds_of = train_rows_and_seeds(base, seed, R, G)
    if policy is None:
        from algorithms.policy import build_policy
        policy = build_policy(base)
    ref = policy.reference_state
    if any(bool(v.any()) for k, v in ref.items() if "lora_B" in k):
        raise RuntimeError("the policy's reference adapter is not an initial LoRA (B != 0)")
    import eval as EV
    sc = EV.C.eval_cfg(base)["spectral"]
    f = out / ANCHOR_FILE
    done = {(int(x["round"]), int(x["k"])) for x in C.read_csv(f)} if f.is_file() else set()
    saved_old, saved_rng = policy.old_state, T.rng_state()
    t0 = time.time()
    try:
        policy.old_state = {k: v.clone() for k, v in ref.items()}
        for r, row in enumerate(rows, start=1):
            for k, s in enumerate(seeds_of(r)):
                if (r, k) in done:
                    continue
                (clean, cond, audios), _ = T.with_retries(lambda: policy.sample(row["gen_prompt"], [s], old=True),
                                                         int(base["train"]["gen_retries"]), log, f"base r{r} k{k}")
                wave, sr = audios[0]
                T.check_audio(wave, sr, base)
                x = np.ascontiguousarray(wave.detach().float().cpu().numpy(), dtype=np.float32)
                m = EV.spectral_metrics(x.mean(axis=0), int(sr), sc)
                C.append_csv(f, {"round": r, "k": k, "sample_id": row["sample_id"], "seed": s,
                                 "centroid_hz": m["centroid_hz"], "rolloff85_hz": m["rolloff85_hz"],
                                 "hf_ratio": m["hf_ratio"],
                                 "wave_sha256": __import__("hashlib").sha256(x.tobytes()).hexdigest()}, BASEF_COLS)
                del clean, cond, audios
            if r % 25 == 0:
                log(f"base features: round {r}/{R} ({time.time() - t0:.0f} s)")
    finally:
        policy.old_state = saved_old
        T.restore_rng(saved_rng)
    got = C.read_csv(f)
    keys = [(int(x["round"]), int(x["k"])) for x in got]
    failed = []
    if sorted(keys) != [(r, k) for r in range(1, R + 1) for k in range(G)] or len(set(keys)) != len(keys):
        failed.append("rows")
    rec = {"item": exp["id"], "seed": seed, "rounds": R, "group_size": G, "n": len(got),
           "base_features_sha256": C.sha256_file(f), "formal_train_fingerprint": C.train_fingerprint(base),
           "lora_reference_sha256": policy.lora_sha256(ref), "gpu": policy.gpu_name(),
           "mean_centroid_hz": float(np.nanmean([float(x["centroid_hz"]) for x in got])),
           "nan_centroids": int(sum(1 for x in got if not math.isfinite(float(x["centroid_hz"])))),
           "spectral": sc, "seconds": time.time() - t0}
    C.write_json(out / ANCHOR_REC, rec)
    return result({"clips": len(got)}, {"clips": R * G}, failed, [], [f, out / ANCHOR_REC], **rec)


# ---------------------------------------------------------------------------------------------- w29_gate
# Pre-registered constants (W29_PILOT_PREREG.md section 5); the YAML restates them and the item refuses a mismatch.
CRITERIA = {"bootstrap_n": 2000, "one_sided_alpha": 0.05, "dm3_min": 0.2, "dm3_stop": 0.1, "slope_improvement": 0.30,
            "overshoot": 0.10, "fad_margin": 1.0, "kl_margin": 0.05, "ab_margin": 0.10, "lufs_margin": 1.0,
            "crest_margin": 1.0, "hf_rel_margin": 0.05, "fade_rel_margin": 0.10, "div_rel_margin": 0.10,
            "max_flags": 1, "r4_centroid_hz": 1801.4, "design_fad_reduction": 0.35, "design_clap_margin": 0.01}
GATE_KEYS = {"id", "type", "question", "arm", "seed", "method", "control", "base", "any_of", "criteria", "bootstrap_seed",
             "lambda_max", "minutes_estimate", "controller", "expected", "notes", "requires_pass"}


def _mock(cfg: dict) -> bool:
    return bool((cfg.get("ext_run") or {}).get("mock_rm"))
FADE_S = 5.0
DISPLACEMENT = ("lufs", "crest_db", "fade5", "div")     # H_disp slopes (per unit Delta M3), section 5.4


def clip_features(path, sr_expect=None) -> dict:
    """cpu_analysis.features (centroid, rolloff85, hf4k, LUFS BS.1770, crest) + fade5 = RMS(last 5 s) / RMS(all)."""
    from cpu_analysis import features as F
    x, sr = F.load(path)
    d = F.features(x, sr)
    n = int(round(FADE_S * sr))
    rms = float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
    d["fade5"] = float(np.sqrt(np.mean(x[-n:] ** 2)) / rms) if len(x) > n and rms > 0 else float("nan")
    return d


def muq_embeddings(paths: list[str], out_npy: Path, log=print) -> dict:
    """MuQ-MuLan-large audio embeddings (24 kHz mono, one 10-s clip each) through ext/w29_muq.py in the CLAP / M3
    server venv ($EXPR4_PY_CLAP, the venv that has `muq`; offline, cached weights). {ok, emb | error}."""
    py = os.environ.get("EXPR4_PY_CLAP") or os.environ.get("TEAM_RM_SERVER_PYTHON")
    lst = out_npy.with_suffix(".txt")
    lst.write_text("\n".join(paths) + "\n", encoding="utf-8")
    if not py:
        return {"ok": False, "error": "no EXPR4_PY_CLAP / TEAM_RM_SERVER_PYTHON"}
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    try:
        p = subprocess.run([py, str(HERE / "w29_muq.py"), "--list", str(lst), "--out", str(out_npy)], env=env,
                           capture_output=True, text=True, timeout=3600)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    if p.returncode != 0 or not out_npy.is_file():
        return {"ok": False, "error": (p.stderr or p.stdout)[-800:]}
    emb = np.load(out_npy)
    if emb.shape[0] != len(paths) or not np.isfinite(emb).all():
        return {"ok": False, "error": f"MuQ returned {emb.shape} / non-finite"}
    log(f"MuQ embeddings {emb.shape}")
    return {"ok": True, "emb": emb}


def _q(v: np.ndarray, q: float) -> float:
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.quantile(v, q)) if v.size else float("nan")


def gate_statistics(T: dict, fad: dict | None, crit: dict, seed: int) -> dict:
    """Paired prompt-cluster bootstrap (B draws of the shared prompts with replacement, one draw for every statistic)
    of method X vs its same-seed control C and Base B (all on one card, k = 0 clips; diversity from k = 0 / 1).
    T[arm][name] = per-prompt arrays of equal length; fad = {x, c, ref: ClipStats-like with .stats(idx), clips_x /
    clips_c: per-prompt clip index lists} or None. Returns point values, one-sided bounds and the verdict parts."""
    n = len(T["b"]["m3"])
    rng = np.random.default_rng(int(seed))
    draws = [np.arange(n)] + [rng.integers(0, n, n) for _ in range(int(crit["bootstrap_n"]))]
    m = lambda a, i: float(np.nanmean(a[i]))                                  # noqa: E731

    def one(i):
        b, c, x = T["b"], T["c"], T["x"]
        s = {}
        s["dm3_x"], s["dm3_c"] = m(x["m3"] - b["m3"], i), m(c["m3"] - b["m3"], i)
        dcx, dcc = m(x["centroid_hz"] - b["centroid_hz"], i), m(c["centroid_hz"] - b["centroid_hz"], i)
        s["dcent_x"], s["dcent_c"] = dcx, dcc
        s["slope_x"] = dcx / s["dm3_x"] if s["dm3_x"] != 0 else float("nan")
        s["slope_c"] = dcc / s["dm3_c"] if s["dm3_c"] != 0 else float("nan")
        s["improvement"] = 1.0 - s["slope_x"] / s["slope_c"] if s["slope_c"] not in (0.0,) else float("nan")
        hx, hc = m(x["hf4k_ratio"] - b["hf4k_ratio"], i), m(c["hf4k_ratio"] - b["hf4k_ratio"], i)
        s["hf_improvement"] = (1.0 - (hx / s["dm3_x"]) / (hc / s["dm3_c"])) if hc != 0 and s["dm3_x"] and s["dm3_c"] \
            else float("nan")
        for k in ("kl_passt", "cu", "pc", "pq", "ce", "clap", "lufs", "crest_db", "m3"):
            s[f"d_{k}"] = m(x[k] - c[k], i)
        for k, nm in (("hf4k_ratio", "hf_rel"), ("rolloff85_hz", "roll_rel"), ("fade5", "fade_rel"), ("div", "div_rel")):
            s[nm] = m(x[k], i) / m(c[k], i) - 1.0 if m(c[k], i) else float("nan")
        s["cent_ratio_xb"] = m(x["centroid_hz"], i) / m(b["centroid_hz"], i)
        for k in DISPLACEMENT:
            sx = m(x[k] - b[k], i) / s["dm3_x"] if s["dm3_x"] else float("nan")
            sc_ = m(c[k] - b[k], i) / s["dm3_c"] if s["dm3_c"] else float("nan")
            s[f"disp_{k}_x"], s[f"disp_{k}_c"] = sx, sc_
            s[f"disp_{k}_excess"] = (sx - sc_) * (1.0 if k in ("lufs", "fade5") else -1.0)   # > 0 = more hack in X
        if fad is not None:
            gx = np.concatenate([fad["clips_x"][j] for j in i]).astype(int)
            gc = np.concatenate([fad["clips_c"][j] for j in i]).astype(int)
            rr = fad["ref"].stats(i)
            s["d_fad"] = fad["fd"](*fad["x"].stats(gx), *rr) - fad["fd"](*fad["c"].stats(gc), *rr)
        else:
            s["d_fad"] = float("nan")
        return s
    vals = [one(i) for i in draws]
    point = vals[0]
    boot = {k: np.array([v[k] for v in vals[1:]], dtype=np.float64) for k in point}
    a = float(crit["one_sided_alpha"])
    lo = {k: _q(v, a) for k, v in boot.items()}
    hi = {k: _q(v, 1 - a) for k, v in boot.items()}
    p = point
    stops = []
    if not (p["dm3_x"] >= crit["dm3_stop"]):
        stops.append("stop_dm3_below_0.1")
    if not (p["cent_ratio_xb"] <= 1.0 + crit["overshoot"]):
        stops.append("stop_centroid_overshoot")
    primary = {"dm3_x_ge_min": p["dm3_x"] >= crit["dm3_min"], "control_darkens": p["slope_c"] < 0,
               "improvement_ge_30pct": p["improvement"] >= crit["slope_improvement"],
               "improvement_lower_gt_0": lo["improvement"] > 0}
    noninf = {"fad": hi["d_fad"] <= crit["fad_margin"], "kl_passt": hi["d_kl_passt"] <= crit["kl_margin"],
              "audiobox_cu": lo["d_cu"] >= -crit["ab_margin"], "audiobox_pc": lo["d_pc"] >= -crit["ab_margin"]}
    # Q3 table: |Delta| <= margin for LUFS / crest / fade5 (two one-sided 95 % bounds, TOST), one-sided lower bounds for
    # HF > 4 kHz / rolloff85 (not below control - 5 %) and MuQ diversity (decrease <= 10 %); a flag is raised unless the
    # bound(s) stay inside the margin (a point estimate never decides)
    within = lambda k, mrg: lo[k] >= -mrg and hi[k] <= mrg                    # noqa: E731
    flags = {"lufs": not within("d_lufs", crit["lufs_margin"]),
             "crest": not within("d_crest_db", crit["crest_margin"]),
             "hf_rolloff": not (lo["hf_rel"] >= -crit["hf_rel_margin"] and lo["roll_rel"] >= -crit["hf_rel_margin"]),
             "fade5": not within("fade_rel", crit["fade_rel_margin"]),
             "diversity": not (lo["div_rel"] >= -crit["div_rel_margin"])}
    disp = {k: {"x": p[f"disp_{k}_x"], "c": p[f"disp_{k}_c"], "excess": p[f"disp_{k}_excess"],
                "excess_lower": lo[f"disp_{k}_excess"], "supported": lo[f"disp_{k}_excess"] > 0} for k in DISPLACEMENT}
    return {"n_prompts": n, "point": point, "lower": lo, "upper": hi, "stops": stops, "primary": primary,
            "primary_pass": all(primary.values()), "noninf": noninf, "noninf_pass": all(noninf.values()),
            "flags": flags, "n_flags": int(sum(flags.values())), "h_disp": disp,
            "h_disp_supported": int(sum(d["supported"] for d in disp.values())) >= 2}


def gate_verdict(st: dict, crit: dict, missing: list[str]) -> tuple[bool, list[str]]:
    """PASS iff nothing is missing, no stop rule, the primary endpoint, all four NONINF and < 2 flags."""
    why = list(missing)
    if st is not None:
        why += st["stops"]
        why += [f"primary_{k}" for k, ok in st["primary"].items() if not ok]
        why += [f"noninf_{k}" for k, ok in st["noninf"].items() if not ok]
        if st["n_flags"] > int(crit["max_flags"]):
            why.append(f"flags_{st['n_flags']}:" + ",".join(k for k, v in st["flags"].items() if v))
    return (not why), why


def _arm_rows(per: list[dict], spec: str, k: int) -> dict:
    return {r["prompt_id"]: r for r in per if r["model"] == spec and int(r["k"]) == k}


def interp_matched(dm3_x: float, traj: list[tuple[float, float]]) -> dict:
    """Control FAD at the method's Delta M3 by linear interpolation over the control checkpoints (Pilot A design
    secondary). traj = [(dm3, fad)] sorted by checkpoint; outside the range: nearest end, flagged."""
    pts = sorted((a, b) for a, b in traj if math.isfinite(a) and math.isfinite(b))
    if not pts:
        return {"fad_c_matched": float("nan"), "note": "no control trajectory"}
    if dm3_x <= pts[0][0]:
        return {"fad_c_matched": pts[0][1], "note": "below the control range (nearest end)"}
    if dm3_x >= pts[-1][0]:
        return {"fad_c_matched": pts[-1][1], "note": "above the control range (nearest end)"}
    for (a0, f0), (a1, f1) in zip(pts, pts[1:]):
        if a0 <= dm3_x <= a1:
            w = (dm3_x - a0) / (a1 - a0) if a1 > a0 else 0.0
            return {"fad_c_matched": f0 + w * (f1 - f0), "note": "interpolated"}
    return {"fad_c_matched": float("nan"), "note": "non-monotone trajectory"}


def run_gate(cfg: dict, exp: dict, out, log=None, *, audiobox=None, muq_fn=None) -> dict:
    """`w29_gate`: D100 statistics of one pilot method vs its same-seed control (arm A | B), or `arm: ANY` (PASS iff
    any listed gate item is a real PASS). Inputs are the gen_eval items of the method / control / Base (one card,
    ws3): per_clip.csv (M3, CLAP, KL-PaSST, spectral), _features.npz (VGGish frames for FAD) and the clip WAVs, on which
    this item computes Audiobox CE / CU / PC / PQ (official, sha-pinned), the cpu_analysis features (LUFS, crest, HF,
    rolloff85, fade5) and MuQ-MuLan embeddings (within-prompt k = 0 / 1 cosine distance). A stopped / failed training
    or a missing eval is reported and the gate FAILs (never a substitute). PASS = replication opens (requires_pass)."""
    from ext import result
    from ext import train_variant as TV
    bad = sorted(set(exp) - GATE_KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = log or C.Log(out / "w29_gate.log")
    base = TV.formal_base(cfg)
    root = C.root(base)
    if exp.get("arm") == "ANY":
        res = {}
        for x in exp["any_of"]:
            st = C.read_json(root / "ext" / x / "STATUS.json", {}) or {}
            res[x] = st.get("state") == "PASS" and not st.get("mock_rm") and not st.get("limited")
        ok = any(res.values())
        C.write_json(out / "w29_gate.json", {"arm": "ANY", "any_of": res, "pass": ok})
        return result({"gate_pass": int(ok)}, {"gate_pass": 1}, [] if ok else ["no_listed_gate_passed"], [],
                      [out / "w29_gate.json"], any_of=res)
    if exp.get("arm") not in ("A", "B"):
        raise ValueError(f"{exp.get('id')}: arm must be A, B or ANY")
    crit = dict(exp.get("criteria") or {})
    if crit != CRITERIA:
        raise ValueError(f"{exp['id']}: YAML criteria differ from the pre-registered CRITERIA")
    missing, notes = [], []
    tr = {}
    for role in ("method", "control"):
        st = C.read_json(root / "ext" / exp[role]["train"] / "STATUS.json", {}) or {}
        tr[role] = st.get("state")
        if st.get("state") != "PASS":
            stop = C.read_json(root / "ext" / exp[role]["train"] / "run" / "W29_STOP.json")
            missing.append(f"{role}_training_{st.get('state')}" + ("_stop_rule" if stop else ""))
    pers, feats = {}, {}
    for role in ("method", "control", "base"):
        d = root / "ext" / exp[role]["eval"]
        st = C.read_json(d / "STATUS.json", {}) or {}
        if st.get("state") != "PASS" or not (d / "per_clip.csv").is_file():
            missing.append(f"{role}_eval_{st.get('state')}")
            continue
        pers[role] = C.read_csv(d / "per_clip.csv")
        feats[role] = np.load(d / "_features.npz") if (d / "_features.npz").is_file() else None
    lg = _log_summary(root / "ext" / exp["method"]["train"] / "run" / "training_log.csv")
    if (lg.get("sc_lambda_next") or {}).get("max", 0.0) > float((exp.get("lambda_max") or 100.0)):
        missing.append("stop_lambda_max")                           # lambda > lambda_max after the last round
    stats, extra = None, {"trainings": tr}
    if audiobox is None and _mock(cfg):
        from ext import p3_reward as PR
        audiobox = PR.MockAudiobox()
        notes.append("--mock-rm: SYNTHETIC Audiobox (plumbing only, never a result)")
    if not missing:
        stats, extra2 = _gate_inputs_and_stats(cfg, base, exp, pers, feats, out, log, crit, audiobox, muq_fn, notes)
        extra.update(extra2)
        if stats is None:
            missing.append("inputs_incomplete")
    ok, why = gate_verdict(stats, crit, missing)
    rec = {"id": exp["id"], "arm": exp["arm"], "seed": exp["seed"], "pass": ok, "reasons": why, "criteria": crit,
           "statistics": stats, **extra, "notes": notes}
    C.write_json(out / "w29_gate.json", rec)
    log(f"{exp['id']}: gate {'PASS' if ok else 'FAIL'} {why}")
    return result({"gate_pass": int(ok)}, {"gate_pass": 1}, [] if ok else [f"gate_not_met:{w}" for w in why] or ["gate"],
                  notes, [out / "w29_gate.json"] + ([out / "w29_clip_features.csv"] if (out / "w29_clip_features.csv").is_file()
                                                    else []), pass_=ok, reasons=why)


FEAT_COLS = ["role", "model", "prompt_id", "k", "path", "m3", "clap", "kl_passt", "ce", "cu", "pc", "pq", "centroid_hz",
             "rolloff85_hz", "hf4k_ratio", "lufs", "crest_db", "fade5"]


def _gate_inputs_and_stats(cfg, base, exp, pers, feats, out, log, crit, audiobox, muq_fn, notes):
    from ext import devset as DV
    from ext import score as S
    import eval as EV
    root = C.root(base)
    specs = {"x": exp["method"]["spec"], "c": exp["control"]["spec"], "b": exp["base"]["spec"]}
    role_of = {"x": "method", "c": "control", "b": "base"}
    k0 = {a: _arm_rows(pers[role_of[a]], specs[a], 0) for a in specs}
    k1 = {a: _arm_rows(pers[role_of[a]], specs[a], 1) for a in specs}
    pids = sorted(set(k0["x"]) & set(k0["c"]) & set(k0["b"]))
    if len(pids) < 90:
        notes.append(f"only {len(pids)} shared prompts")
        return None, {}
    clips = [(a, 0, p, k0[a][p]) for a in specs for p in pids] + [(a, 1, p, k1[a][p]) for a in specs for p in pids
                                                                  if p in k1[a]]
    # ---- per-clip features (CPU), Audiobox, MuQ (cached in w29_clip_features.csv / w29_muq.npy)
    fc = out / "w29_clip_features.csv"
    cache = {(x["model"], x["prompt_id"], int(x["k"])): x for x in C.read_csv(fc)} if fc.is_file() else {}
    todo = [c for c in clips if (c[3]["model"], c[2], c[1]) not in cache]
    if todo:
        if audiobox is None:
            from ext import p3_reward as PR
            audiobox = PR.AudioboxScorer()
        for i in range(0, len(todo), 16):
            chunk = todo[i:i + 16]
            ws, srs, fs = [], set(), []
            for a, k, p, r in chunk:
                x, sr = S.load_wave(root / r["path"])
                ws.append(x)
                srs.add(sr)
                fs.append(clip_features(root / r["path"]))
            if len(srs) != 1 or len({w.shape for w in ws}) != 1:
                raise RuntimeError("clips of one chunk differ in rate / shape")
            ab = audiobox.score(np.stack(ws), srs.pop())
            for j, (a, k, p, r) in enumerate(chunk):
                row = {"role": role_of[a], "model": r["model"], "prompt_id": p, "k": k, "path": r["path"],
                       "m3": r["m3"], "clap": r["clap"], "kl_passt": r["kl_passt"],
                       **{ax: float(ab[ax][j]) for ax in ("ce", "cu", "pc", "pq")},
                       **{q: fs[j][q] for q in ("centroid_hz", "rolloff85_hz", "hf4k_ratio", "lufs", "crest_db", "fade5")}}
                C.append_csv(fc, row, FEAT_COLS)
                cache[(r["model"], p, k)] = {kk: str(v) for kk, v in row.items()}
        log(f"clip features + Audiobox: {len(todo)} clips")
    # MuQ: k = 0 and k = 1 clips of every arm
    pair = [(a, p) for a in specs for p in pids if p in k1[a]]
    paths = [str(root / k0[a][p]["path"]) for a, p in pair] + [str(root / k1[a][p]["path"]) for a, p in pair]
    mq = (muq_fn or muq_embeddings)(paths, out / "w29_muq.npy", log)
    div = {a: np.full(len(pids), np.nan) for a in specs}
    div_src = "muq_mulan_large"
    if mq.get("ok"):
        e = np.asarray(mq["emb"], np.float64)
        e = e / np.linalg.norm(e, axis=1, keepdims=True)
        h = len(pair)
        for j, (a, p) in enumerate(pair):
            div[a][pids.index(p)] = 1.0 - float(e[j] @ e[h + j])
    else:                                           # pre-registered fallback: VGGish frame-mean cosine distance
        notes.append(f"MuQ unavailable ({str(mq.get('error'))[:200]}): diversity from VGGish frame means (fallback)")
        div_src = "vggish_mean_fallback"
        for a in specs:
            z = feats[role_of[a]]
            if z is None:
                div_src = "unavailable"
                continue
            idx = {kk: i for i, kk in enumerate(z["keys"].tolist())}
            for p in pids:
                if p in k1[a]:
                    u = np.asarray(z["vggish"][idx[S.clip_key(k0[a][p])]], np.float64).mean(axis=0)
                    v = np.asarray(z["vggish"][idx[S.clip_key(k1[a][p])]], np.float64).mean(axis=0)
                    div[a][pids.index(p)] = 1.0 - float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
    T = {}
    for a in specs:
        g = lambda kk: np.array([float(cache[(k0[a][p]["model"], p, 0)][kk]) if cache[(k0[a][p]["model"], p, 0)][kk]  # noqa: E731
                                 not in ("", "nan", "None") else np.nan for p in pids], dtype=np.float64)
        T[a] = {kk: g(kk) for kk in ("m3", "clap", "kl_passt", "ce", "cu", "pc", "pq", "centroid_hz", "rolloff85_hz",
                                     "hf4k_ratio", "lufs", "crest_db", "fade5")}
        T[a]["div"] = div[a]
    # ---- FAD context (VGGish frames of the k = 0 clips; references of the shared prompts)
    fad = None
    if feats.get("method") is not None and feats.get("control") is not None:
        paths_dv = DV.dev_paths(base)
        refs = DV.ensure_refs(base, paths_dv, DV.load_dev(paths_dv), m3=False, log=log)

        def frames(role, a):
            z = feats[role]
            idx = {kk: i for i, kk in enumerate(z["keys"].tolist())}
            return [np.asarray(z["vggish"][idx[S.clip_key(k0[a][p])]], np.float64) for p in pids]
        fx, fcl = frames("method", "x"), frames("control", "c")
        fad = {"x": EV.ClipStats(fx), "c": EV.ClipStats(fcl),
               "ref": EV.ClipStats(list(refs["vggish"][[refs["index"][p] for p in pids]].astype(np.float64))),
               "clips_x": [[j] for j in range(len(pids))], "clips_c": [[j] for j in range(len(pids))],
               "fd": EV.frechet_distance}
    st = gate_statistics(T, fad, crit, int(exp.get("bootstrap_seed", 20261229)))
    if div_src == "unavailable":
        st["flags"]["diversity"] = True
        st["n_flags"] = int(sum(st["flags"].values()))
    # ---- secondary (reported, not gating): Pilot A design criteria, control trajectory, training-log summaries
    sec = {"diversity_source": div_src}
    traj = []
    ctl_per = pers["control"]
    bm3 = {p: float(k0["b"][p]["m3"]) for p in pids}
    for spec in exp["control"].get("trajectory") or []:
        rows = _arm_rows(ctl_per, spec, 0)
        if set(pids) <= set(rows) and feats.get("control") is not None:
            z = feats["control"]
            idx = {kk: i for i, kk in enumerate(z["keys"].tolist())}
            fr = [np.asarray(z["vggish"][idx[S.clip_key(rows[p])]], np.float64) for p in pids]
            fd = EV.frechet_distance(*EV.ClipStats(fr).stats(), *fad["ref"].stats()) if fad else float("nan")
            traj.append({"spec": spec, "dm3": float(np.mean([float(rows[p]["m3"]) - bm3[p] for p in pids])), "fad": fd})
    p = st["point"]
    fad_x = EV.frechet_distance(*fad["x"].stats(), *fad["ref"].stats()) if fad else float("nan")
    mt = interp_matched(p["dm3_x"], [(t["dm3"], t["fad"]) for t in traj])
    sec["pilot_a_design"] = {"dm3_x": p["dm3_x"], "fad_x": fad_x, **mt,
                             "fad_reduction_at_matched_dm3": mt["fad_c_matched"] - fad_x,
                             "centroid_x_mean": float(np.nanmean(T["x"]["centroid_hz"])),
                             "r4_centroid_hz": crit["r4_centroid_hz"], "clap_d_vs_control": p["d_clap"],
                             "criteria_met": bool(p["dm3_x"] >= crit["dm3_min"]
                                                  and mt["fad_c_matched"] - fad_x >= crit["design_fad_reduction"]
                                                  and np.nanmean(T["x"]["centroid_hz"]) >= crit["r4_centroid_hz"]
                                                  and p["d_clap"] >= -crit["design_clap_margin"])}
    sec["control_trajectory"] = traj
    sec["training_logs"] = {role: _log_summary(root / "ext" / exp[role]["train"] / "run" / "training_log.csv")
                            for role in ("method", "control")}
    return st, {"secondary": sec, "n_shared_prompts": len(pids)}


def _log_summary(p: Path) -> dict:
    """Per-run summaries of the spectral_constraint log columns (lambda, g, FOA removed fraction, rollout centroid)."""
    if not p.is_file():
        return {"note": "no training log"}
    rows = C.read_csv(p)
    out = {"rounds": len(rows)}

    def col(k):
        v = [float(x[k]) for x in rows if x.get(k) not in (None, "", "nan", "None")]
        return np.array(v, dtype=np.float64)
    cen = [np.nanmean(_floats(x, "sc_centroid_hz")) if x.get("sc_centroid_hz") else np.nan for x in rows]
    if cen:
        c = np.array(cen, dtype=np.float64)
        out["rollout_centroid_mean_r1_50"] = float(np.nanmean(c[:50]))
        out["rollout_centroid_mean_r151_200"] = float(np.nanmean(c[150:200])) if len(c) > 150 else None
    for k in ("sc_lambda_used", "sc_lambda_next", "sc_g", "sc_foa_removed", "sc_foa_skipped"):
        v = col(k)
        if v.size:
            out[k] = {"mean": float(v.mean()), "max": float(v.max()), "last": float(v[-1]),
                      "mean_last50": float(v[-50:].mean())}
    return out


# ---------------------------------------------------------------------------------------------- w29_probe
PROBE_KEYS = {"id", "type", "question", "ddpo", "ddpo_adam_rounds", "nft", "n_random", "c_n", "seed_key",
              "minutes_estimate", "controller", "expected", "notes", "requires_pass"}


def phi_from_states(states: list[dict], keys: list[str]) -> dict:
    """phi_i = mean over the checkpoints of (sqrt(v_hat_i) / (sqrt(v_hat_i) + eps))^2 (Q1-A3), per LoRA tensor, from
    saved AdamW states {"lora": {name: tensor}, "optimizer": {param_groups, state}} (param order = lora key order)."""
    acc = {k: None for k in keys}
    for s in states:
        opt = s["optimizer"]
        g = opt["param_groups"][0]
        ids = [i for grp in opt["param_groups"] for i in grp["params"]]
        names = list(s["lora"].keys())
        if names != list(keys):
            raise RuntimeError("optimizer / LoRA key order differs from the policy")
        b2, eps = float(g["betas"][1]), float(g["eps"])
        for i, k in zip(ids, names):
            st = opt["state"][i]
            vh = st["exp_avg_sq"].double() / (1 - b2 ** float(st["step"]))
            sv = vh.sqrt()
            ph = (sv / (sv + eps)) ** 2
            acc[k] = ph if acc[k] is None else acc[k] + ph
    return {k: (v / len(states)).float() for k, v in acc.items()}


def random_direction(ref: dict, target_delta: dict, phi: dict, seed: int) -> dict:
    """theta0 + Delta, Delta_k = z_k sqrt(phi_k) rescaled per LoRA tensor to ||target_delta_k|| (DDPO s42's
    per-module norms, hence also its A / B split); z ~ N(0, 1) from torch.Generator(seed)."""
    import torch
    gen = torch.Generator().manual_seed(int(seed))
    out = {}
    for k in sorted(ref):
        z = torch.randn(ref[k].shape, generator=gen, dtype=torch.float64)
        d = z * phi[k].double().sqrt()
        nt = float(target_delta[k].double().norm())
        nd = float(d.norm())
        d = d * (nt / nd) if nd > 0 else d * 0
        out[k] = (ref[k].double() + d).to(ref[k].dtype)
    return out


def run_probe(cfg: dict, exp: dict, out, log=None, *, policy=None) -> dict:
    """`w29_probe` (Q3 / M8; forward only, no training): on the fixed drift bank of ext/p3_metrics.DriftBank
    (refdev_unified bank: 8 train prompts x 8 grid timesteps, Base-adapter latents, seeded noise), D_mean (= bank Y)
    of: DDPO s42 r200 (Y_DDPO), n_random >= 5 random directions theta0 + Delta (Delta_k ~ sqrt(phi) z, phi from the
    DDPO s42 AdamW states r50-r200, per-tensor norms = DDPO s42's), the NFT s42 r200 checkpoint and the NFT direction
    scaled to d_c = sqrt(d^2 - c_n eta^2 T N) (a_c = Y / d_c^2). Reports Y_rand / Y_DDPO with the pre-registered
    reading bands [0.8, 1.25] / > 1.5 / < 0.67; a measurement, not a decider (PASS = computed)."""
    import torch
    from ext import gen as G
    from ext import p3_metrics as PM
    from ext import result
    from ext import train_variant as TV
    bad = sorted(set(exp) - PROBE_KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    if int(exp["n_random"]) < 5:
        raise ValueError("n_random must be >= 5 (Q3)")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = log or C.Log(out / "w29_probe.log")
    base = TV.formal_base(cfg)
    if policy is None:
        from algorithms.policy import build_policy
        policy = build_policy(base)
    ref = {k: v.detach().cpu().clone() for k, v in policy.reference_state.items()}      # the LoRA dtype, CPU (as saved)
    dt = {k: v.dtype for k, v in ref.items()}
    keys = list(policy.capture().keys())
    dd = G.resolve_model(base, exp["ddpo"], policy)
    nf = G.resolve_model(base, exp["nft"], policy)
    th_d = {k: v.detach().cpu() for k, v in dd["state"].items()}
    th_n = {k: v.detach().cpu() for k, v in nf["state"].items()}
    states = []
    for r in exp["ddpo_adam_rounds"]:
        rr = G.resolve_model(base, f"ddpo_u{int(r):03d}", None)          # STATUS / META / sha256 checks
        states.append(torch.load(root_dir(base) / rr["dir"] / "state.pt", map_location="cpu", weights_only=False))
    phi = phi_from_states(states, keys)
    del states
    delta_d = {k: th_d[k].double() - ref[k].double() for k in ref}
    rows = C.train_sequence(C.load_split(base, "train"))
    bank = PM.DriftBank.create(base, policy, rows, log)
    res = {"bank": {"prompts": len(bank.bank), "indices": bank.indices}}

    def Y(state):                                   # CPU tensors in the LoRA dtype, as checkpoints are (use_state moves)
        m = bank.metrics(policy, {k: v.to(dt[k]) for k, v in state.items()})
        return {"D_mean": m["D_mean"], "by_timestep": m["D_mean_by_timestep"], "lora_distance": m.get("lora_distance")}
    res["ddpo"] = Y(th_d)
    rand = []
    for j in range(int(exp["n_random"])):
        st = random_direction(ref, delta_d, phi, C.seed_for(exp["seed_key"], j))
        rand.append(Y(st))
        log(f"random direction {j}: Y {rand[-1]['D_mean']:.4g}")
    res["random"] = rand
    res["nft"] = Y(th_n)
    dn = {k: th_n[k].double() - ref[k].double() for k in ref}
    d = float(torch.sqrt(sum((v.double() ** 2).sum() for v in dn.values())))
    N = int(sum(v.numel() for v in dn.values()))
    eta = float(base["train"]["methods"]["diffusion_nft"]["learning_rate"])
    Tn = int(base["train"]["rounds"])
    dn2 = float(exp["c_n"]) * eta * eta * Tn * N
    dc = math.sqrt(max(d * d - dn2, 0.0))
    st = {k: ref[k].double() + dn[k] * (dc / d) for k in ref} if d > 0 else ref
    res["nft_direction_dc"] = {**Y(st), "d": d, "d_n2": dn2, "d_c": dc, "N": N}
    res["nft_direction_dc"]["a_c"] = res["nft_direction_dc"]["D_mean"] / (dc * dc) if dc > 0 else float("nan")
    yr = float(np.mean([x["D_mean"] for x in rand]))
    ratio = yr / res["ddpo"]["D_mean"] if res["ddpo"]["D_mean"] > 0 else float("nan")
    band = ("consistent_with_L4_isotropic" if 0.8 <= ratio <= 1.25 else
            "ddpo_avoids_sensitive_directions" if ratio > 1.5 else
            "ddpo_noise_concentrated_in_sensitive_directions" if ratio < 0.67 else "between_bands")
    res["summary"] = {"Y_rand_mean": yr, "Y_rand_min": min(x["D_mean"] for x in rand),
                      "Y_rand_max": max(x["D_mean"] for x in rand), "Y_ddpo": res["ddpo"]["D_mean"],
                      "ratio_rand_over_ddpo": ratio, "reading": band,
                      "note": "isotropic baseline for interpreting XM; not a standalone decider (Q3)"}
    res["specs"] = {"ddpo": dd["label"], "nft": nf["label"], "gpu": policy.gpu_name()}
    C.write_json(out / "w29_probe.json", res)
    return result({"random_directions": len(rand)}, {"random_directions": int(exp["n_random"])}, [], [],
                  [out / "w29_probe.json"], **res["summary"])


def root_dir(cfg: dict) -> Path:
    return C.root(cfg)
