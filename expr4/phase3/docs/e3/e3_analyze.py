#!/usr/bin/env python3
"""E3 decision script (rules: E3_PREREG.md, same folder).  numpy only, CPU, about one minute.

  python e3_analyze.py --ext EXT_DIR --out RESULT.json [--stopped 43=EVIDENCE_FILE ...]
  python e3_analyze.py --ext EXT_DIR --out SMOKE.json --smoke R3        format check with an already-seen arm (R0 or R3); never a result

Reads, for the PC arm (RPC) and the two controls (R0, R3), training seeds 42/43/44, from EXT_DIR/P3E_CK_<arm>_s<seed>_S5/ :
  STATUS.json, p3_ckpt_eval.json, resolved_config.yaml (the `ext:` block)
  {base,raw_u200,ema_u200}/per_clip_p3.csv   columns prompt_id seed silent m3 pc centroid_hz rolloff85_hz
  {base,raw_u200}/formal/_features.npz       arrays keys vggish clap_audio passt_logits
from EXT_DIR/X06_bonpool/_features.npz       Base pool embeddings (sha256 pinned below)
from this folder  e3_pool.csv (Base pool scores), e3_controls_sha256.json (hashes of all control files read here)
and, only as a description, the same per-clip files of the _S4 folders (base, raw_u100) of RPC and R0 when all of them exist.
A missing or defective _S4 folder removes that description (the reason is written); it never changes or blocks the label.
and the training folders of the PC arm, for stop records:  P3E_RPC*_run/run/P3_STOP.json, and {P3E_RPC*_run/run,P3E_RPC_s<seed>_S1..S5}/STATUS.json and
status_history/ with a non-finite / collapse error.  A seed with a stop record must be declared: --stopped SEED=EVIDENCE_FILE (relative to EXT_DIR), and the
label is then NOT_EVALUABLE; an undeclared record is refused.  A seed without a record needs a finished S5 training item.  Any other failure is not a stop.

Exit codes: 0 = a label was written (NOT_EVALUABLE is a label); 2 = refused, nothing written: the input is not what the rules name.
"""
import argparse, csv, hashlib, json, re, sys, zipfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARM, SEEDS, NV, NP, K = "RPC", (42, 43, 44), 20, 50, 32
B, NPERM, SPLITS, SEED = 2000, 1000, 200, 20261225
T975_19 = 2.093024054408263                     # Student t, 0.975 quantile, 19 degrees of freedom
COLS = ("m3", "pc", "centroid_hz", "rolloff85_hz")
SPACES = ("vggish", "clap_audio", "passt_logits")
Q_RANGE, REL_MIN = (0.5, 3.0), 0.5
NUMERICAL = r"non-?finite|not finite|not all finite|finite values|finite rewards|M3 returned|collapse|stop rule|P3_STOP"      # wording of the built-in stops of the training code
TYPE = {"R0": "p3e_ckpt_eval", "R3": "p3e_ckpt_eval", "RPC": "p3e_pc_ckpt_eval"}      # the PC arm is evaluated by its own item type
PIN = {"pool_csv": "7eca798d7953f159b24403189edb0b3dc7aac15e5a9b7a70ed59a4a06c01fb6e", "pool_features": "d8358ec5e33cbb676c92c259e56e4183eabf46b8924f156e6482581876ea729d"}


class Refuse(Exception):
    pass


INPUT_ERRORS = (Refuse, OSError, EOFError, KeyError, ValueError, TypeError, AttributeError, IndexError, zipfile.BadZipFile)


def need(ok, *msg):
    if not ok:
        raise Refuse(" ".join(str(m) for m in msg))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ reading and refusing
def ext_block(p):
    """top-level scalars of the `ext:` block of resolved_config.yaml"""
    out, inside = {}, False
    for ln in Path(p).read_text(encoding="utf-8").splitlines():
        if re.match(r"\S", ln) and not ln.startswith("#"):
            inside = ln.startswith("ext:")
        m = re.match(r"  ([A-Za-z_]\w*): (\S.*)$", ln) if inside else None
        if m:
            out[m.group(1)] = m.group(2).strip().strip("'\"")
    return out


def finished(ext, arm, seed, stage):
    """names of the finished evaluation folders of this arm, seed and stage; a rerun of the PC arm may carry a suffix (.._S5_r2)"""
    base = f"P3E_CK_{arm}_s{seed}_{stage}"
    names = sorted(p.name for p in ext.glob(base + "*") if re.fullmatch(r"(_\w+)?", p.name[len(base):])) if arm == ARM else [base]
    return [n for n in names if (ext / n / "STATUS.json").is_file() and json.loads((ext / n / "STATUS.json").read_text()).get("state") == "PASS"]


def stop_records(ext, seed):
    """{file: reason} of every built-in stop that the training code recorded for this seed, declared or not.  Looked at: P3_STOP.json, and the
    STATUS.json files (also the kept earlier ones) that record such a stop, in every folder with P3E_RPC in its name (training items, run
    folders, renamed copies) and in its direct subfolders.  No _s<number> in the name means seed 42, as in the training code"""
    folders = [d for d in sorted(ext.glob(f"*P3E_{ARM}*")) if d.is_dir() and int(re.search(rf"P3E_{ARM}(?:_s(\d+))?", d.name).group(1) or 42) == seed]
    out = {}
    for d in [x for f in folders for x in (f, *sorted(f.iterdir())) if x.is_dir() and not (x / "PLUMBING.json").is_file()]:      # PLUMBING: mock run
        for p in [d / "P3_STOP.json", d / "STATUS.json", *sorted(d.glob("status_history/STATUS_*.json"))]:
            if not p.is_file():
                continue
            f, j = p.relative_to(ext).as_posix(), json.loads(p.read_text(encoding="utf-8"))
            if p.name == "P3_STOP.json":
                need(j.get("arm") == ARM and j.get("reason"), f, "is not a stop record of this arm")
                out[f] = f"round {j.get('round')}: {j['reason']}"
                continue
            e = str(j.get("error"))
            numerical = "NaN/Inf" in e or (j.get("force_required") is True and re.search(NUMERICAL, e))
            if j.get("state") == "FAIL" and numerical and not (j.get("mock_rm") or j.get("limited")):
                out[f] = e
    return out


def trained(ext, seed):
    """names of the S5 training items of this seed that finished"""
    st = {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(ext.glob(f"P3E_{ARM}_s{seed}_S5*/STATUS.json"))}
    return [n for n, j in st.items() if j.get("state") == "PASS" and not (j.get("mock_rm") or j.get("limited"))]


def check_means(name, q, v, ev):
    """the clip table and the evaluator's own summary describe the same clips (the evaluator averages the finite values; it stores no PC mean)"""
    m = (ev["base"] if q == "base" else ev["sets"][q])["means"]
    for c in ("m3", "centroid_hz", "rolloff85_hz"):
        x = v[c][np.isfinite(v[c])]
        need(len(x) == 0 or abs(x.mean() - m[c]) <= 1e-9 * max(1.0, abs(m[c])), name, q, "mean of", c, "differs from the evaluator's summary: tables mixed up?")


def check_folder(d, arm, seed, sets):
    """the folder is a finished checkpoint evaluation of exactly this arm and training seed; returns {set: weight sha256, "ev": evaluation record}"""
    need(d.is_dir(), "missing folder", d.name)
    st = json.loads((d / "STATUS.json").read_text())
    need(st.get("state") == "PASS", d.name, "STATUS state is", st.get("state"))
    need(st.get("type") == TYPE[arm], d.name, "wrong type", st.get("type"))
    need(st.get("mock_rm") is False and st.get("limited") is False, d.name, "is a mock or limited run")
    need(not st.get("failed"), d.name, "has failed parts", st.get("failed"))
    cf = ext_block(d / "resolved_config.yaml")
    for k, v in (("arm", arm), ("seed", str(seed)), ("split", "val"), ("type", TYPE[arm]), ("source", "ext")):
        need(cf.get(k) == v, d.name, f"config {k} is", cf.get(k), "expected", v)
    ev = json.loads((d / "p3_ckpt_eval.json").read_text())
    need(ev.get("arm") == arm and ev.get("split") == "val", d.name, "evaluation arm/split is", ev.get("arm"), ev.get("split"))
    out = {"ev": ev, "gpu": ev.get("gpu")}
    for s in sets:
        if s == "base":
            need(ev["base"].get("n") == NV, d.name, "base n is", ev["base"].get("n"))
            continue
        w, u = re.fullmatch(r"(raw|ema)_u(\d+)", s).groups()
        need(s in ev["sets"], d.name, "has no", s)
        e = ev["sets"][s]
        need(e.get("n") == NV, d.name, s, "n is", e.get("n"))
        need(e["meta"].get("round") == int(u) and e["meta"].get("weights") == w, d.name, s, "is round", e["meta"].get("round"), e["meta"].get("weights"))
        need(e.get("model") == f"{arm}_{w}_u{u}", d.name, s, "model is", e.get("model"))
        out[s] = e["meta"]["sha256"]
    return out


def load_clips(p, ref):
    """-> {column: [20]} in prompt order, list of problems (silent / non-finite clips), [(prompt_id, generation seed)]"""
    with open(p, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    need(len(rows) == NV, p.parent.name, "has", len(rows), "rows, expected", NV)
    miss = [c for c in ("prompt_id", "seed", "silent") + COLS if c not in rows[0]]
    need(not miss, p.parent.name, "lacks columns", miss)
    rows.sort(key=lambda r: r["prompt_id"])
    ids = [(r["prompt_id"], int(r["seed"])) for r in rows]
    need(len({i[0] for i in ids}) == NV, p.parent.name, "has repeated prompts")
    need(ref is None or ids == ref, p.parent.name, "prompt ids or generation seeds differ from the control Base")
    bad = [f"silent {r['prompt_id']}" for r in rows if r["silent"] not in ("0", "False", "false")]
    v = {}
    for c in COLS:
        x = []
        for r in rows:
            try:
                x.append(float(r[c]))
            except ValueError:
                x.append(float("nan"))
        v[c] = np.array(x)
        bad += [f"non-finite {c} {ids[i][0]}" for i in np.flatnonzero(~np.isfinite(v[c]))]
    return v, bad, ids


def load_emb(p, model, pids):
    z = np.load(p, allow_pickle=False)
    keys = [str(k) for k in z["keys"].tolist()]
    ix = {k: i for i, k in enumerate(keys)}
    want = [f"{model}|cfg1|s50|{q}|k0" for q in pids]
    need(len(keys) == NV and set(keys) == set(want), p.parent.parent.name, "embedding keys are not the expected 20 of", model)
    o = [ix[k] for k in want]
    return {s: emb(z, s)[o] for s in SPACES}


def u100(ext, arm, seed, pins, ref):
    """raw update 100 minus Base of the same _S4 folder: {column: [20]}"""
    names, x = finished(ext, arm, seed, "S4"), []
    need(len(names) == 1, "expected exactly one finished S4 evaluation of", arm, "seed", seed, "and found", names)
    name = names[0]
    ev = check_folder(ext / name, arm, seed, ("base", "raw_u100"))["ev"]
    for t in ("raw_u100", "base"):
        f = f"{name}/{t}/per_clip_p3.csv"
        need(arm == ARM or pins.get(f) == sha(ext / f), "control file changed or not pinned:", f)
        v, bad, _ = load_clips(ext / f, ref)
        check_means(name, t, v, ev)
        need(not bad, name, t, bad)
        x.append(v)
    return {c: x[0][c] - x[1][c] for c in COLS}


def emb(z, s):
    a = np.asarray(z[s], dtype=np.float64)
    return a.mean(1) if a.ndim == 3 else a


# ------------------------------------------------------------------------------------------------ statistics
def interval(X, W):
    """X [3 seeds, 20 prompts] of paired differences.  Decision interval: mean +- t(.975, 19) * sqrt(se_prompt^2 + var_seed / 3)."""
    m, s = X.mean(0), X.mean(1)
    se_p, var_s = m.std(ddof=1) / np.sqrt(NV), s.var(ddof=1)
    h = T975_19 * np.sqrt(se_p ** 2 + var_s / len(s))
    return {"mean": float(m.mean()), "lo": float(m.mean() - h), "hi": float(m.mean() + h), "per_seed": [float(x) for x in s],
            "se_prompt": float(se_p), "sd_seed": float(np.sqrt(var_s)), "percentile95_for_comparison": ci(W @ m)}


def ci(v):
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]


def primary_label(c, gain):
    """c = interval of d(centroid); gain = interval of the paired d(PC) minus R0's"""
    g = gain["lo"] > 0
    if c["lo"] > 0:
        return "BRIGHTENS"
    if not g:
        return "UNTESTABLE"
    return "DARKENS" if c["hi"] < 0 else "UNCLEAR"


def q_label(q, qci, dpc):
    if dpc["lo"] <= 0:
        return "UNCLEAR"                        # the denominator is not shown to be positive
    if qci[1] < Q_RANGE[0] or qci[0] > Q_RANGE[1]:
        return "OUT_OF_RANGE"
    return "IN_RANGE" if Q_RANGE[0] <= q <= Q_RANGE[1] else "UNCLEAR"


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def proj(gm, gc, d):
    """-> p_M, p_PC, D = p_M - p_PC: cosines of d with the two directions after removing each from the other"""
    a, b, d = unit(gm), unit(gc), unit(d)
    c = (a * b).sum(-1, keepdims=True)
    pm, pc = (unit(a - c * b) * d).sum(-1), (unit(b - c * a) * d).sum(-1)
    return pm, pc, pm - pc


def direction(E, M, C, shift, control, WP, WV, perm, halves):
    """E [50, 32, dim] pool embeddings; M, C [50, 32] pool M3 and PC; shift, control [20, dim] seed-mean shifts of the PC arm and of R0"""
    E, M, C = [x - x.mean(1, keepdims=True) for x in (E, M, C)]
    pm, pc = np.einsum("pk,pkd->pd", M, E) / (K - 1), np.einsum("pk,pkd->pd", C, E) / (K - 1)
    gm, gc, flat = pm.mean(0), pc.mean(0), E.reshape(NP * K, -1)
    nm, nc = [np.take_along_axis(np.broadcast_to(x, perm.shape), perm, 2).reshape(len(perm), -1) @ flat / ((K - 1) * NP) for x in (M, C)]
    pt, nul, bt = {}, {}, {}
    for k, S in (("arm", shift), ("R0", control)):
        d = S.mean(0)
        pt[k], nul[k], bt[k] = [float(x) for x in proj(gm, gc, d)], proj(nm, nc, d[None]), proj(WP @ pm, WP @ pc, WV @ S)
    r = float(np.mean([unit(shift[h[:NV // 2]].mean(0)) @ unit(shift[h[NV // 2:]].mean(0)) for h in halves]))
    rel = 2 * r / (1 + r) if r > -1 else None                                  # None also when a shift is exactly 0
    thr, diff = float(np.quantile(nul["arm"][1], .975)), ci(bt["R0"][2] - bt["arm"][2])
    a2, b1 = bool(pt["arm"][1] > thr), bool(pt["R0"][2] > 0 > pt["arm"][2] and diff[0] > 0)
    lab = "SUPPORTED" if a2 and b1 else "UNDERPOWERED" if rel is None or rel < REL_MIN else "NOT_SUPPORTED"
    return {"label": lab, "cos_g_M3_g_PC": float(unit(gm) @ unit(gc)), "A2_p_PC_above_null": a2, "B_dissociation": b1, "null975_p_PC": thr,
            "shift_reliability": rel, "D_R0_minus_D_arm_ci95": diff,
            **{k: {"p_M3": pt[k][0], "p_PC": pt[k][1], "D": pt[k][2], "p_PC_ci95": ci(bt[k][1]), "D_ci95": ci(bt[k][2])} for k in pt}}


# ------------------------------------------------------------------------------------------------ main
def analyze(ext, arm, stopped, pins, pool_csv, pool_npz):
    smoke = arm != ARM
    need(smoke is False or arm in ("R0", "R3"), "--smoke takes R0 or R3")
    need(sha(pool_csv) == PIN["pool_csv"] and sha(pool_npz) == PIN["pool_features"], "the Base pool files are not the pinned ones")
    need(set(stopped) <= set(SEEDS), "--stopped names an unknown seed")
    res = {"arm": arm, "label": None, "smoke": smoke, "notes": [], "folders": {}}
    V, EM, info, stops, ref, problems, bad_emb = {}, {}, {}, {}, None, [], {}
    for a in ("R0", "R3") + (() if smoke else (ARM,)):
        for s in SEEDS:
            rec = stop_records(ext, s) if a == ARM else {}
            if a == ARM and s in stopped:
                need(stopped[s] in rec, "--stopped", s, "needs a stop record of that seed, got", stopped[s], "and found", list(rec))
                stops[s] = {"file": stopped[s], "reason": rec[stopped[s]], "finished_evaluations_not_read": finished(ext, a, s, "S5")}
                continue
            need(not rec, "seed", s, "has a stop record that is not declared:", list(rec))
            need(a != ARM or trained(ext, s), "seed", s, "has no finished S5 training item")
            names = finished(ext, a, s, "S5")
            need(len(names) == 1, "expected exactly one finished S5 evaluation of", a, "seed", s, "and found", names)
            name = names[0]
            d = ext / name
            info[(a, s)] = check_folder(d, a, s, ("base", "raw_u200", "ema_u200"))
            res["folders"][f"{a}_s{s}"] = name
            for q in ("base", "raw_u200", "ema_u200"):
                files = [f"{name}/{q}/per_clip_p3.csv"] + ([f"{name}/{q}/formal/_features.npz"] if q != "ema_u200" else [])
                for f in files if a != ARM else ():
                    need(pins.get(f) == sha(ext / f), "control file changed or not pinned:", f)
                V[(a, s, q)], bad, ids = load_clips(d / q / "per_clip_p3.csv", ref)
                ref = ref or ids
                check_means(name, q, V[(a, s, q)], info[(a, s)]["ev"])
                need(a == ARM or not bad, "control", name, q, bad)
                problems += [f"{name}/{q}: {x}" for x in bad]
            for q in ("base", "raw_u200"):
                EM[(a, s, q)] = load_emb(d / q / "formal/_features.npz", "base" if q == "base" else f"{a}_{q}", [i[0] for i in ref])
                for sp in SPACES:
                    if not np.isfinite(EM[(a, s, q)][sp]).all():
                        need(a == ARM, "control", name, q, "has non-finite embeddings")
                        bad_emb.setdefault(sp, []).append(f"{name}/{q}")
    w = [v[q] for v in info.values() for q in ("raw_u200", "ema_u200")]
    need(len(set(w)) == len(w), "two evaluations used the same weights file")
    res["gpu"] = {f"{a}_s{s}": v["gpu"] for (a, s), v in info.items()}
    res["weights_sha256"] = {f"{a}_s{s}": {q: v[q] for q in ("raw_u200", "ema_u200")} for (a, s), v in info.items()}
    have = [s for s in SEEDS if (arm, s) in info]
    delta = lambda a, c, q="raw_u200", seeds=SEEDS: np.stack([V[(a, s, q)][c] - V[(a, s, "base")][c] for s in seeds])
    res["base_max_abs_difference_to_control_base"] = {c: max([float(np.nanmax(np.abs(V[(arm, s, "base")][c] - V[("R0", 42, "base")][c]))) for s in have], default=None) for c in COLS}
    res["problems"] = problems
    primary_bad = [p for p in problems if "/ema_u200:" not in p]
    if stopped or primary_bad:
        res["label"] = "NOT_EVALUABLE"
        res["stopped"] = {str(s): r for s, r in stops.items()}
        res["descriptive_per_seed_raw_u200"] = {f"s{s}": {c: float(np.mean(delta(arm, c, seeds=(s,)))) for c in COLS} for s in have}
        return res

    rng = np.random.default_rng(SEED)
    counts = lambda n: np.stack([np.bincount(q, minlength=n) for q in rng.integers(0, n, (B, n))]) / n
    WV, WP = counts(NV), counts(NP)
    perm = np.argsort(rng.random((NPERM, NP, K)), axis=2)
    halves = [rng.permutation(NV) for _ in range(SPLITS)]
    iv = lambda X: interval(X, WV)

    # primary
    c, gain = iv(delta(arm, "centroid_hz")), iv(delta(arm, "pc") - delta("R0", "pc"))
    res["label"] = primary_label(c, gain)
    res["gain_condition"] = bool(gain["lo"] > 0)
    res["primary"] = {"d_centroid_hz": c, "d_pc_minus_R0": gain}
    if res["label"] == "BRIGHTENS" and not res["gain_condition"]:
        res["notes"].append("BRIGHTENS without the gain condition: PC did not rise detectably more than in the M3-trained arm; say so wherever the label is used")
    if res["label"] == "UNTESTABLE" and c["hi"] < 0:
        res["notes"].append("UNTESTABLE although the centroid interval lies entirely below 0: the arm darkened, but PC did not rise detectably more than in the M3-trained arm; say so wherever the label is used")

    # always reported, not part of the label
    rep = {f"d_{k}": iv(delta(arm, k)) for k in ("pc", "m3", "rolloff85_hz")}
    for a in ("R0", "R3"):
        rep.update({f"d_{k}_minus_{a}": iv(delta(arm, k) - delta(a, k)) for k in COLS})
    rep["rolloff_label"] = primary_label(rep["d_rolloff85_hz"], gain)
    if not problems:
        ce, ge = iv(delta(arm, "centroid_hz", "ema_u200")), iv(delta(arm, "pc", "ema_u200") - delta("R0", "pc", "ema_u200"))
        rep["ema_u200"] = {"d_centroid_hz": ce, "d_pc_minus_R0": ge, "label": primary_label(ce, ge)}
    rep["controls_already_seen"] = {a: {f"d_{k}": iv(delta(a, k)) for k in COLS} for a in ("R0", "R3")}
    res["report_only"] = rep

    # secondary 1: size
    with open(pool_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    pids = sorted({r["prompt_id"] for r in rows})
    need(len(rows) == NP * K and len(pids) == NP, "pool table is incomplete")
    P = {x: np.full((NP, K), np.nan) for x in ("m3", "pc", "centroid_hz")}
    for r in rows:
        for x in P:
            P[x][pids.index(r["prompt_id"]), int(r["k"])] = float(r[x])
    need(all(np.isfinite(x).all() for x in P.values()), "pool table has gaps")
    cen = lambda x: x - x.mean(1, keepdims=True)
    sxy, sxx = (cen(P["pc"]) * cen(P["centroid_hz"])).sum(1), (cen(P["pc"]) ** 2).sum(1)
    b, bb = float(sxy.sum() / sxx.sum()), (WP @ sxy) / (WP @ sxx)
    mc, mp = delta(arm, "centroid_hz").mean(0), delta(arm, "pc").mean(0)
    q, qci = float(mc.mean() / mp.mean() / b), ci((WV @ mc) / (WV @ mp) / bb)
    res["secondary_1_size"] = {"label": q_label(q, qci, rep["d_pc"]), "q": q, "q_ci95": qci, "pool_slope_hz_per_pc": b, "pool_slope_ci95": ci(bb)}

    # secondary 2: embedding direction
    z = np.load(pool_npz, allow_pickle=False)
    zi = {str(k): i for i, k in enumerate(z["keys"].tolist())}
    ix = np.array([[zi[f"base|cfg1|s50|{p}|k{k}"] for k in range(K)] for p in pids])
    sh = lambda a, sp: np.mean([EM[(a, s, "raw_u200")][sp] - EM[(a, s, "base")][sp] for s in SEEDS], 0)
    res["secondary_2_direction"] = {sp: direction(emb(z, sp)[ix], P["m3"], P["pc"], sh(arm, sp), sh("R0", sp), WP, WV, perm, halves)
                                    if sp not in bad_emb else {"label": "NOT_AVAILABLE", "non_finite_embeddings": bad_emb[sp]} for sp in SPACES}
    res["secondary_2_label"] = res["secondary_2_direction"]["vggish"]["label"]

    # secondary 3: M3 does not follow
    res["secondary_3_m3"] = {"d_m3_arm_below_R0": bool(rep["d_m3_minus_R0"]["mean"] < 0), "interval": rep["d_m3_minus_R0"]}

    # description at update 100
    try:
        U = {(a, s): u100(ext, a, s, pins, ref) for a in (arm, "R0") for s in SEEDS}
        st = lambda a, k: np.stack([U[(a, s)][k] for s in SEEDS])
        res["description_u100"] = {"d_centroid_hz": iv(st(arm, "centroid_hz")), "d_pc": iv(st(arm, "pc")), "d_pc_minus_R0": iv(st(arm, "pc") - st("R0", "pc"))}
    except INPUT_ERRORS as e:
        res["description_u100"] = {"not_available": f"{type(e).__name__}: {e}"}
    return res


def render(r):
    f = lambda v, n: f"{v['mean']:+.{n}f} [{v['lo']:+.{n}f}, {v['hi']:+.{n}f}]  seeds " + "/".join(f"{x:+.{n}f}" for x in v["per_seed"])
    out = [f"E3 primary label: {r['label']}"]
    if r["label"] == "NOT_EVALUABLE":
        return "\n".join(out + [f"  stopped: {r['stopped']}  problems: {r['problems'][:5]}"])
    p, q = r["primary"], r["report_only"]
    out += [f"  d centroid (Hz)        {f(p['d_centroid_hz'], 0)}", f"  d PC minus R0 (gain)   {f(p['d_pc_minus_R0'], 3)}  -> {'met' if r['gain_condition'] else 'NOT met'}",
            f"  d PC                   {f(q['d_pc'], 3)}", f"  d M3                   {f(q['d_m3'], 3)}", f"  d rolloff85 (Hz)       {f(q['d_rolloff85_hz'], 0)}  {q['rolloff_label']}",
            f"  d centroid minus R0    {f(q['d_centroid_hz_minus_R0'], 0)}", f"  d centroid minus R3    {f(q['d_centroid_hz_minus_R3'], 0)}"]
    s1 = r["secondary_1_size"]
    out.append(f"  size q = {s1['q']:.2f} [{s1['q_ci95'][0]:.2f}, {s1['q_ci95'][1]:.2f}]  {s1['label']}")
    for sp, d in r["secondary_2_direction"].items():
        rel = "n/a" if d.get("shift_reliability") is None else f"{d['shift_reliability']:.2f}"
        out.append(f"  direction {sp:12s} NOT_AVAILABLE (non-finite embeddings)" if d["label"] == "NOT_AVAILABLE" else f"  direction {sp:12s} {d['label']:13s} p_PC {d['arm']['p_PC']:+.2f} (null {d['null975_p_PC']:+.2f})  D {d['arm']['D']:+.2f} vs R0 {d['R0']['D']:+.2f}  reliability {rel}")
    return "\n".join(out + [f"  note: {n}" for n in r["notes"]])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--smoke")
    ap.add_argument("--stopped", action="append", default=[], metavar="SEED=EVIDENCE_FILE")
    a = ap.parse_args(argv)
    try:
        need(not a.out.exists(), "the output file already exists; a result is written once")
        need(a.out.resolve().parent.is_dir(), "the output directory does not exist")
        need(all(re.fullmatch(r"\d+=.+", x) for x in a.stopped), "--stopped needs SEED=EVIDENCE_FILE")
        stopped = {int(x.split("=", 1)[0]): x.split("=", 1)[1].replace("\\", "/") for x in a.stopped}
        need(not (a.smoke and stopped), "--smoke and --stopped exclude each other")
        pins = json.loads((HERE / "e3_controls_sha256.json").read_text())
        r = analyze(a.ext, a.smoke or ARM, stopped, pins, HERE / "e3_pool.csv", a.ext / "X06_bonpool/_features.npz")
    except INPUT_ERRORS as e:
        print("REFUSED:", type(e).__name__, e)
        return 2
    if r["smoke"]:
        r["label"] = "SMOKE_NOT_A_RESULT:" + r["label"]
    r["script_sha256"], r["rules_sha256"] = sha(__file__), sha(HERE / "E3_PREREG.md")
    text = render(r)
    a.out.write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
