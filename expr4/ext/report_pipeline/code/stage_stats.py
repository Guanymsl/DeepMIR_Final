"""Stage 3: prompt-paired bootstrap contrasts on D100 (same estimator as ext.phase2_paired_results.bootstrap_report:
rng 42, 4000 prompt resamples for CLAP/KL/M3/centroid/hf, the first 1000 for FAD with the cohort re-estimated each draw;
per-arm FAD draw vectors are cached so re-runs only score new arms)."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

import paths  # noqa: E402

OUT = paths.OUT
sys.path.insert(0, str(paths.EXPR4LIB))      # pinned copy of expr4/{common,eval,eval_common}.py + ext/{score,...}.py
from ext import phase2_paired_results as P  # noqa: E402
from ext import score as S  # noqa: E402

from registry import ARMS, BASE_GROUPS, C70, C90, NEW_GROUPS  # noqa: E402

DATA = paths.DATA
FADC = paths.CACHE / "fad"
METRICS = P.METRICS                     # clap, kl_passt, m3, centroid_hz, hf_ratio
N_FAD = 1000
BASE_OF = {C90: "base5090", C70: "base5070"}


def card_of(gpu, fallback):
    g = (gpu or "").lower()
    return C90 if "5090" in g else (C70 if "5070" in g else fallback)


def arm_meta(key, status):
    a = ARMS[key]
    st = status.get(a["id"], {})
    ov = st.get("overrides") or {}
    seed = ov.get("seed", a["seed"] if a["seed"] is not None else (42 if st.get("exists") else None))
    rounds = a["rounds"] if a["group"] in ("base", "expr4_orig", "base_v1", "base_rub4030") else (
        st.get("evd_round") or st.get("rounds") or a["rounds"] or 200)
    card = a["card"] if a["group"] in ("base", "expr4_orig") else card_of(st.get("gpu"), a["card"])
    state = st.get("state") if st.get("exists") else "NOT_STARTED"
    return dict(key=key, id=a["id"], model=a["model"] or "", label=a["label"], group=a["group"], card=card,
                seed=seed, rounds=rounds, state=state or "NOSTATUS", overrides=ov)


def load_arm_steps(directory, model, steps):
    """P.load_arm (expr4lib/ext/phase2_paired_results.py) with only the `steps == 50` row filter replaced by `steps`
    (wave 26i 40-step shift-3 EVDs); same D100 one-clip-per-prompt, finiteness and VGGish-shape checks."""
    rows = [r for r in P.read_csv(directory / 'per_clip.csv') if int(r['steps']) == int(steps)
            and float(r['cfg_scale']) == 1.0 and (model is None or r['model'] == model)]
    ordered = sorted(rows, key=lambda r: r['prompt_id'])
    ids = [r['prompt_id'] for r in ordered]
    if len(ids) != 100 or len(set(ids)) != 100 or any(int(r['k']) != 0 for r in ordered):
        raise ValueError(f'{directory.name}: has no exact D100 one-audio-per-prompt panel at {steps} steps')
    metrics = {k: np.array([P.numeric(row, k) for row in ordered], dtype=np.float64) for k in METRICS}
    if not all(np.isfinite(col).all() for col in metrics.values()):
        raise ValueError(f'{directory.name}: invalid score')
    with np.load(directory / '_features.npz', allow_pickle=False) as vectors:
        index = {str(k): i for i, k in enumerate(vectors['keys'])}
        if len(index) != len(vectors['keys']):
            raise ValueError(f'{directory.name}: duplicate feature row keys')
        selected = [index[S.clip_key(r)] for r in ordered]
        frames = vectors['vggish'][selected].astype(np.float64)
    if frames.shape != (100, 10, 128) or not np.isfinite(frames).all():
        raise ValueError(f'{directory.name}: wrong VGGish feature shape')
    return ids, metrics, frames


def load_all(status, log):
    arms, meta, ids = {}, {}, None
    for key, a in ARMS.items():
        meta[key] = m = arm_meta(key, status)
        d = DATA / a["id"] / a["evd"] if a["evd"] else DATA / a["id"]
        if m["state"] != "PASS" or not (d / "per_clip.csv").is_file() or not (d / "_features.npz").is_file():
            continue
        try:
            if a.get("steps", 50) == 50:
                arm_ids, metrics, frames = P.load_arm(d, a["model"])
            else:                           # wave 26i 40-step shift-3 EVDs (new-wave groups only)
                arm_ids, metrics, frames = load_arm_steps(d, a["model"], a["steps"])
        except Exception as e:  # incomplete panel etc.
            m["state"] = f"INVALID ({e})"
            log(f"  skip {key}: {e}")
            continue
        if ids is None:
            ids = arm_ids
        elif arm_ids != ids:
            if a["group"] in NEW_GROUPS:    # new-wave arm (e.g. ACE-Step v1): report as not pairable, keep the build
                m["state"] = "INVALID (prompt set differs from the D100 lock; not pairable)"
                log(f"  skip {key}: prompt set differs from the D100 lock")
                continue
            raise ValueError(f"{key}: prompt set differs from the D100 lock")
        sha = hashlib.sha256((d / "_features.npz").read_bytes() + (a["model"] or "").encode()).hexdigest()[:12]
        arms[key] = dict(metrics=metrics, frames=frames, sha=sha)
    return arms, meta, ids


def fad_draws(arms, ids, log):
    rng = np.random.default_rng(42)
    draws = rng.integers(len(ids), size=(4000, len(ids)))
    meta = json.loads((DATA / "reference.json").read_text(encoding="utf-8-sig"))
    index = {p: i for i, p in enumerate(meta["ids"])}
    if set(ids) != set(index):
        raise ValueError("VGGish reference IDs do not match D100")
    ev = S.E()
    with np.load(DATA / "reference.npz", allow_pickle=False) as cache:
        ref = cache["vggish"][[index[p] for p in ids]].astype(np.float64)
    refst = ev.ClipStats(list(ref))
    picks = np.vstack([np.arange(len(ids)), draws[:N_FAD]])
    FADC.mkdir(parents=True, exist_ok=True)
    rstats = None
    fad = {}
    for key, a in arms.items():
        f = FADC / f"{key}_{a['sha']}_{N_FAD}.npy"
        if f.is_file():
            fad[key] = np.load(f)
            continue
        if rstats is None:
            rstats = [refst.stats(p) for p in picks]
        st = ev.ClipStats(list(a["frames"]))
        v = np.array([ev.frechet_distance(*st.stats(p), *r) for p, r in zip(picks, rstats)])
        tmp = f.with_name(f.name + ".part")
        with open(tmp, "wb") as h:          # atomic: a killed job never leaves a truncated cache file
            np.save(h, v)
        os.replace(tmp, f)
        fad[key] = v
        log(f"  FAD draws computed: {key} (FAD {v[0]:.2f})")
    return draws, fad


def contrast(var, arms, fad, draws):
    rec = {}
    for m in METRICS:
        v = sum(c * arms[a]["metrics"][m] for a, c in var.items())
        rec[m] = (float(v.mean()), *np.quantile(v[draws].mean(axis=1), [.025, .975]).tolist())
    v = sum(c * fad[a] for a, c in var.items())
    rec["fad"] = (float(v[0]), *np.quantile(v[1:], [.025, .975]).tolist())
    return rec


def gq(rec):
    ok = rec["clap"][1] >= -.01 and rec["fad"][2] <= .5 and rec["kl_passt"][2] <= .05
    imp = rec["clap"][1] > 0 or rec["fad"][2] < 0 or rec["kl_passt"][2] < 0
    return "PASS" if ok and imp else ("NONINF" if ok else "FAIL")


def define_contrasts(meta, have):
    """Returns {family: {name: (variation, info)}}; contrasts with missing arms are kept with state PENDING."""
    fam = {k: {} for k in ("vs_base", "absolute", "ar_vs_c1", "ar_vs_formal", "q4", "xgpu", "variability",
                           "ddpo_beta", "settings", "misc", "matched_lr_xmethod", "backbone", "rubric_loo")}
    for k, m in meta.items():
        fam["absolute"][k] = ({k: 1}, {"arm": k})
        if m["group"] not in BASE_GROUPS:   # ACE-Step v1 arms carry base="v1base"; all others: same-card 1.5 Base
            fam["vs_base"][k] = ({k: 1, ARMS[k].get("base") or BASE_OF[m["card"]]: -1}, {"arm": k})
    c1 = {(C90, 42): "c1_90_s42", (C90, 43): "c1_90_s43", (C90, 44): "c1_90_s44",
          (C70, 42): "c1_70_s42", (C70, 43): "c1_70_s43", (C70, 44): "c1_70_s44"}
    formal = {(C90, 42): "nft_1686", (C90, 43): "nft_s43", (C90, 44): "nft_s44", (C70, 42): "nft_ctrl_70"}
    for k, m in meta.items():
        if m["group"] == "adaptive_ref":
            if (m["card"], m["seed"]) in c1:
                fam["ar_vs_c1"][k] = ({k: 1, c1[(m["card"], m["seed"])]: -1}, {"arm": k})
            if (m["card"], m["seed"]) in formal:
                fam["ar_vs_formal"][k] = ({k: 1, formal[(m["card"], m["seed"])]: -1}, {"arm": k})
    cohorts = {42: dict(lw="q4_lw_s42", ls="q4_ls_s42", hw="nft_1686", hs="c1_90_s42")}
    for s in (43, 44):
        cohorts[s] = dict(lw=f"q4_lw_s{s}", ls=f"q4_ls_s{s}", hw=f"nft_s{s}", hs=f"c1_90_s{s}")
    for s, c in cohorts.items():
        fam["q4"][f"s{s}_lr_main_low_minus_high"] = ({c["ls"]: .5, c["lw"]: .5, c["hs"]: -.5, c["hw"]: -.5}, {"seed": s})
        fam["q4"][f"s{s}_ref_main_strong_minus_weak"] = ({c["ls"]: .5, c["lw"]: -.5, c["hs"]: .5, c["hw"]: -.5},
                                                         {"seed": s})
        fam["q4"][f"s{s}_interaction"] = ({c["ls"]: 1, c["lw"]: -1, c["hs"]: -1, c["hw"]: 1}, {"seed": s})
    pairs = [("formal NFT s42 R03 / R01", "nft_r03", "nft_r01"),
             ("formal NFT s42, mean of 3 reruns", ("nft_1686", "nft_rep2_90", "nft_rep3_90"),
              ("nft_r01", "nft_ctrl_70", "nft_rep3_70")),
             ("NFT c=1 s42 200r", "c1_90_s42", "c1_70_s42"),
             ("NFT c=1 s43 200r", "c1_90_s43", "c1_70_s43"),
             ("NFT c=1 s44 200r", "c1_90_s44", "c1_70_s44"),
             ("NFT c=1 s42 600r", "u600_c1_90", "u600_c1_70"),
             ("NFT c=3 s42 600r", "u600_c3_90", "u600_c3_70"),
             ("AR-pi d1.2e-3 s43", "ar_pi_s43", "arws2_pi12_s43"),
             ("AR-pi d1.2e-3 s44", "ar_pi_s44", "arws2_pi12_s44"),
             ("DDPO b.04 s42 R04 / R02", "ddpo_r04", "ddpo_r02"),
             ("A3 NFT ckpt, inference only", "a3_nft_orig_g90", "a3_nft_orig_g70"),
             ("A1 DDPO ckpt, inference only", "a1_ddpo_orig_g90", "a1_ddpo_orig_g70")]
    for name, a90, a70 in pairs:
        t90 = {a90: 1} if isinstance(a90, str) else {a: 1 / 3 for a in a90}
        t70 = {a70: 1} if isinstance(a70, str) else {a: 1 / 3 for a in a70}
        fam["xgpu"][f"{name} | 5090"] = ({**t90, "base5090": -1}, {"pair": name, "card": C90})
        fam["xgpu"][f"{name} | 5070Ti"] = ({**t70, "base5070": -1}, {"pair": name, "card": C70})
        did = {**t90, "base5090": -1, **{a: -c for a, c in t70.items()}, "base5070": 1}
        fam["xgpu"][f"{name} | DiD 5090-5070Ti"] = (did, {"pair": name, "card": "DiD"})
    fam["xgpu"]["NFT c=3 - c=1, 600r | 5090"] = ({"u600_c3_90": 1, "u600_c1_90": -1}, {"pair": "c3-c1 600r", "card": C90})
    fam["xgpu"]["NFT c=3 - c=1, 600r | 5070Ti"] = ({"u600_c3_70": 1, "u600_c1_70": -1},
                                                  {"pair": "c3-c1 600r", "card": C70})
    fam["xgpu"]["Base 5070Ti - Base 5090 (descriptive)"] = ({"base5070": 1, "base5090": -1}, {"pair": "Base", "card": "x"})
    v = fam["variability"]
    v["5090 rep2 - 1686"] = ({"nft_rep2_90": 1, "nft_1686": -1}, {"card": C90})
    v["5090 rep3 - 1686"] = ({"nft_rep3_90": 1, "nft_1686": -1}, {"card": C90})
    v["5090 rep3 - rep2"] = ({"nft_rep3_90": 1, "nft_rep2_90": -1}, {"card": C90})
    v["5090 R03 - 1686 (archived runtime)"] = ({"nft_r03": 1, "nft_1686": -1}, {"card": C90})
    v["5070Ti ctrl - R01"] = ({"nft_ctrl_70": 1, "nft_r01": -1}, {"card": C70})
    v["5070Ti rep3 - R01"] = ({"nft_rep3_70": 1, "nft_r01": -1}, {"card": C70})
    v["5070Ti rep3 - ctrl"] = ({"nft_rep3_70": 1, "nft_ctrl_70": -1}, {"card": C70})
    d = fam["ddpo_beta"]
    d["s42 b.02 - b.04(R04)"] = ({"ddpo_b02_s42": 1, "ddpo_r04": -1}, {"seed": 42})
    for s in (43, 44, 45, 46):
        d[f"s{s} b.02 - b.04"] = ({f"ddpo_b02_s{s}": 1, f"ddpo_b04_s{s}": -1}, {"seed": s})
    d["s42 LR 3e-4 - formal(R04)"] = ({"ddpo_lr3e4": 1, "ddpo_r04": -1}, {"seed": 42})
    st = fam["settings"]
    st["Rubric-like - formal NFT ctrl (5070Ti)"] = ({"rubric_like": 1, "nft_ctrl_70": -1}, {})
    st["Rubric-like - c=1 s42 (5070Ti)"] = ({"rubric_like": 1, "c1_70_s42": -1}, {})
    st["official-like - formal NFT 1686 (5090)"] = ({"official_like": 1, "nft_1686": -1}, {})
    st["official-like - c=1 s42 (5090)"] = ({"official_like": 1, "c1_90_s42": -1}, {})
    st["official-like - T17 G8 100r (5090)"] = ({"official_like": 1, "leg_T17": -1}, {})
    mi = fam["misc"]
    mi["TS - ctrl (5070Ti)"] = ({"ts_70": 1, "nft_ctrl_70": -1}, {})
    mi["TS - R01 (5070Ti)"] = ({"ts_70": 1, "nft_r01": -1}, {})
    mi["ctrl - R01 (5070Ti)"] = ({"nft_ctrl_70": 1, "nft_r01": -1}, {})
    for tag in ("03", "06", "3"):
        mi[f"c={tag.replace('0', '.', 1) if tag.startswith('0') else tag} - c=1 s42 (5090)"] = (
            {f"dose_{tag}": 1, "c1_90_s42": -1}, {})
    # ---- new waves (descriptive contrasts; tables in stage_newwaves.py)
    x = fam["matched_lr_xmethod"]      # PHASE2_W25O_PREREG analysis 3 + supplement 1 (s42, 5090, matched nominal LR)
    for lr, dd, nw, ns in (("4e-5", "lr_ddpo_lr4e5_s42", "q4_lw_s42", "q4_ls_s42"),
                           ("1e-4", "lr_ddpo_lr1e4_s42", "nft_1686", "c1_90_s42")):
        x[f"LR {lr}: DDPO b.04 - NFT weak (s42)"] = ({dd: 1, nw: -1}, {"lr": lr})
        x[f"LR {lr}: DDPO b.04 - NFT c=1 (s42)"] = ({dd: 1, ns: -1}, {"lr": lr})
    for ref, lab in (("ddpo_r04", "DDPO b.04 R04 (5090 s42)"), ("a1_ddpo_orig_g90", "Expr4 DDPO u200 (trained 5070 Ti, gen 5090)")):
        x[f"LR 6e-4: NFT weak - {lab}"] = ({"lr_nft_lr6e4_weak_s42": 1, ref: -1}, {"lr": "6e-4"})
        x[f"LR 6e-4: NFT c=1 - {lab}"] = ({"lr_nft_lr6e4_strong_s42": 1, ref: -1}, {"lr": "6e-4"})
    b = fam["backbone"]                # PHASE2_V1_VS_15_PREREG: v1 vs its own Base, 1.5 vs X01; DiD descriptive
    b["Base: v1 - 1.5 (different models)"] = ({"v1base": 1, "base5090": -1}, {"arm": "base"})
    for arm, k15 in (("formal", "nft_1686"), ("strong", "c1_90_s42")):
        for s in (42, 43, 44):
            o15 = k15 if s == 42 else ({"formal": "nft_s%d", "strong": "c1_90_s%d"}[arm] % s)
            b[f"{arm} s{s}: DiD (v1 - v1 Base) - (1.5 - 1.5 Base)"] = (
                {f"v1_{arm}_s{s}": 1, "v1base": -1, o15: -1, "base5090": 1}, {"arm": arm, "seed": s, "k15": o15})
    r = fam["rubric_loo"]              # PHASE2_W25R_RUB_LOO_PREREG: LOO arm - collapsed approx arm (same card/seed/125u)
    for tag in ("lr1e4", "groupstd", "cref1e4", "ts4"):
        r[f"rubloo_{tag} - Rubric-approx"] = ({f"rubloo_{tag}": 1, "rubric_like": -1}, {"arm": f"rubloo_{tag}"})
    # ---- waves 26f-26j (added 2026-12-21; tables in stage_waves26.py).  Isolated: a failure here only leaves the new
    # families empty (recorded in CONTRAST_ERRORS_26FJ -> RECEIPT.waves26) and never touches the families above.
    try:
        fam.update(define_contrasts_26fj())
    except Exception as e:  # noqa: BLE001
        CONTRAST_ERRORS_26FJ.append(repr(e)[:600])
    return fam


CONTRAST_ERRORS_26FJ = []


def define_contrasts_26fj():
    """Descriptive prompt-paired contrasts of waves 26f / 26g / 26i / 26j (same estimator `contrast`; contrasts with a
    missing arm stay PENDING).  Arm - same-card Base is the existing vs_base family (with GQ); single factor - formal
    control (same seed, same sampler) also gets the same gq() margins (PHASE2X_W26F_PREREG A "Reported")."""
    from registry import AR2, AR2_C1, AR2_CTL, AR2_PI, REG_PAIRS, RSF, RSF_LOO, SEEDS3, XM, XM_BASE, XM_SENS, XM_FORMAL
    f = {k: {} for k in ("rsf_vs_ctrl", "rsf_approx_minus_loo", "xm_vs_formal", "xm_vs_formal_did", "xm_sensitivity", "ar2_pairs",
                         "reg_pairs", "rub_pairs")}
    for tag in RSF:                    # PHASE2X_W26F_PREREG A: single addition - formal control, same seed (26j: s43/s44)
        if tag == "base":
            continue
        for s in SEEDS3:
            f["rsf_vs_ctrl"][f"{tag} s{s} - RSF base s{s}"] = ({f"rsf_{tag}_s{s}": 1, f"rsf_base_s{s}": -1},
                                                               {"arm": f"rsf_{tag}_s{s}", "seed": s, "tag": tag,
                                                                "gq_vs_ctrl": True})
        if RSF_LOO.get(tag):           # second main-effect estimate: approx - its LOO (s42, 5070 Ti, 125u)
            f["rsf_approx_minus_loo"][f"approx - LOO {RSF_LOO[tag]} ({tag})"] = (
                {"rubric_like": 1, f"rubloo_{RSF_LOO[tag]}": -1}, {"tag": tag, "loo": f"rubloo_{RSF_LOO[tag]}"})
    for tag in XM:                     # 26f B: XM arm - formal same-seed run (cross-card, XM_EPS_PREREG_AMENDMENT_1 A3.3)
        for s in SEEDS3:
            x, fk = f"xm_{tag}_s{s}", XM_FORMAL[tag][s]
            f["xm_vs_formal"][f"{tag} s{s}: XM - formal"] = ({x: 1, fk: -1},
                                                             {"arm": x, "seed": s, "tag": tag, "formal": fk,
                                                              "comparison": "cross-card (raw paired difference)"})
            fb = ARMS[fk].get("base") or BASE_OF[ARMS[fk]["card"]]
            f["xm_vs_formal_did"][f"{tag} s{s}: (XM - own Base) - (formal - its Base)"] = (
                {x: 1, XM_BASE[tag]: -1, fk: -1, fb: 1},
                {"arm": x, "seed": s, "tag": tag, "formal": fk, "base": XM_BASE[tag], "formal_base": fb,
                 "comparison": "cross-card difference in differences (amendment 1 A3.3(ii))"})
        f["xm_sensitivity"][f"{tag} s42: (XM - own Base) - (5070 Ti formal - base5070)"] = (   # A3.3(iii), report only
            {f"xm_{tag}_s42": 1, XM_BASE[tag]: -1, XM_SENS[tag]: -1, "base5070": 1},
            {"arm": f"xm_{tag}_s42", "seed": 42, "tag": tag, "formal": XM_SENS[tag], "base": XM_BASE[tag],
             "formal_base": "base5070", "comparison": "same card type, sensitivity (amendment 1 A3.3(iii))"})
    for s in SEEDS3:                   # PHASE2X_AR2_PREREG: A - PI = floor + rate limit; B - A = EMA + deadband; vs c=1
        a, b = f"ar2_pirl_s{s}", f"ar2_piemadb_s{s}"
        for name, var in ((f"pirl s{s} - PI control", {a: 1, AR2_PI[s]: -1}),
                          (f"piemadb s{s} - pirl s{s}", {b: 1, a: -1}),
                          (f"piemadb s{s} - PI control", {b: 1, AR2_PI[s]: -1}),
                          (f"pirl s{s} - c=1", {a: 1, AR2_C1[s]: -1}),
                          (f"piemadb s{s} - c=1", {b: 1, AR2_C1[s]: -1})):
            f["ar2_pairs"][name] = (var, {"seed": s})
    for tag in AR2_CTL:
        f["ar2_pairs"][f"ctl_{tag} s42 - c=1"] = ({f"ar2ctl_{tag}": 1, AR2_C1[42]: -1}, {"seed": 42})
    for pair, x, n in REG_PAIRS:       # PHASE2X_REG_PREREG section 7: X - N per seed ((c) - (a) only s42)
        for s in ((42,) if pair == "ddpo_equiv" else SEEDS3):
            f["reg_pairs"][f"{pair} s{s}: {x} - {n}"] = ({f"reg_{x}_s{s}": 1, f"reg_{n}_s{s}": -1},
                                                         {"pair": pair, "seed": s, "x": f"reg_{x}_s{s}",
                                                          "n": f"reg_{n}_s{s}"})
    ru = f["rub_pairs"]                # PHASE2X_RUBRIC_PREREG section 7 (+ 26j replicates)
    for s in SEEDS3:
        c = f"rsf_base_s{s}"
        ru[f"r32a64g s{s} - RSF base s{s}"] = ({f"rub_r32a64g_s{s}": 1, c: -1}, {"seed": s, "gq_vs_ctrl": True})
        ru[f"k40s3 s{s} - RSF base s{s} (different samplers)"] = ({f"rub_k40s3_s{s}": 1, c: -1}, {"seed": s})
        ru[f"k40s3 s{s}: DiD (k40s3 - Base40/3) - (RSF base - Base50)"] = (
            {f"rub_k40s3_s{s}": 1, "rubb_ws2": -1, c: -1, "base5070": 1}, {"seed": s})
        ru[f"ema09 EMA s{s} - RSF base s{s}"] = ({f"rub_ema09_s{s}": 1, c: -1}, {"seed": s, "gq_vs_ctrl": True})
        ru[f"ema09 raw s{s} - RSF base s{s}"] = ({f"rub_ema09raw_s{s}": 1, c: -1}, {"seed": s, "gq_vs_ctrl": True})
        ru[f"ema09 s{s}: EMA - raw"] = ({f"rub_ema09_s{s}": 1, f"rub_ema09raw_s{s}": -1}, {"seed": s})
    ru["Base 40/3 - Base 50 (5070 Ti)"] = ({"rubb_ws2": 1, "base5070": -1}, {"seed": 42})
    ru["Base 40/3 - Base 50 (5090)"] = ({"rubb_5090": 1, "base5090": -1}, {"seed": 42})
    ru["full pilot25: EMA - raw"] = ({"rub_pilot25": 1, "rub_pilot25raw": -1}, {"seed": 42})
    ru["full 125u: EMA - raw"] = ({"rub_full": 1, "rub_fullraw": -1}, {"seed": 42})
    return f


def run(status, log):
    arms, meta, ids = load_all(status, log)
    if not arms:
        raise SystemExit("no arms with D100 EVD available")
    draws, fad = fad_draws(arms, ids, log)
    fam = define_contrasts(meta, arms)
    res = {}
    for f, cs in fam.items():
        res[f] = {}
        for name, (var, info) in cs.items():
            missing = sorted(a for a in var if a not in arms)
            if missing:
                res[f][name] = {"state": "PENDING", "missing": missing, "variation": var, **info}
                continue
            rec = contrast(var, arms, fad, draws)
            out = {"state": "OK", "variation": var, **info,
                   "metrics": {m: {"delta": r[0], "ci95": [r[1], r[2]]} for m, r in rec.items()}}
            if f == "vs_base" or info.get("gq_vs_ctrl"):   # gq_vs_ctrl: 26f/26i "GQ vs the formal control" rows only
                out["gq"] = gq(rec)
            res[f][name] = out
    report = {"panel": "D100 fixed, CFG1, 50 steps, one clip per prompt", "bootstrap_prompts": int(len(draws)),
              "bootstrap_fad": N_FAD, "n_arms_loaded": len(arms), "meta": meta, "families": res}
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    (OUT / "cache" / "stats.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    return report, arms, meta


def parity_check(report, log):
    """Compare against the earlier ext/analysis/p2_ar_var.py output (paired20/ar_var_partial.json)."""
    p = paths.STATIC / "paired20" / "ar_var_partial.json"
    if not p.is_file():
        return None
    old = json.loads(p.read_text(encoding="utf-8"))["contrasts"]
    mapping = {"ar_pi_minus_base": ("vs_base", "ar_pi_s42"), "ar_dual_minus_base": ("vs_base", "ar_dual_s42"),
               "c1_5090_minus_base": ("vs_base", "c1_90_s42"), "w1686_minus_base": ("vs_base", "nft_1686"),
               "var5090_rep2_minus_1686": ("variability", "5090 rep2 - 1686"),
               "varws2_ctrl_minus_r01": ("variability", "5070Ti ctrl - R01")}
    worst = 0.0
    n = 0
    for ok, (f, nk) in mapping.items():
        if ok not in old or old[ok].get("state") == "PENDING":
            continue
        new = report["families"][f].get(nk, {})
        if new.get("state") != "OK":
            continue
        for m, v in old[ok]["metrics"].items():
            a = np.array([v["delta"], *v["ci95"]])
            b = np.array([new["metrics"][m]["delta"], *new["metrics"][m]["ci95"]])
            worst = max(worst, float(np.max(np.abs(a - b))))
            n += 1
    log(f"parity vs p2_ar_var.py output: {n} metric rows compared, max |diff| = {worst:.2e}")
    return {"rows": n, "max_abs_diff": worst}
