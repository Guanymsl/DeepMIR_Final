"""Stage 4c (added 2026-12-21): tables for waves 26f (Rubric single-factor additions RSF, cross-matched regularization
XM), 26g (Adaptive Reference V2), 26i (matched-shape regularization REG, Rubric port) and 26j (s43/s44 seed
replication), from the same stats as the earlier tables (prompt-paired bootstrap of stage_stats.contrast, GQ of
stage_stats.gq; contrasts in stage_stats.define_contrasts_26fj).

  tables/rsf_single_factor  RSF arms vs same-card Base and vs P2_RSF_base (same seed), LoRA drift, reference deviation,
                            factor main effect two ways ((single - base) and (approx - its LOO)), GQ vs Base and vs the control,
                            the conditions of the 26f naming rule (never a cause label)
  tables/xm_cross_matched   XM arms vs same-card Base and vs the formal same-seed run, 26f-B prediction check
  tables/ar2                AR2 arms + controls vs Base / c=1 / PI control, controller statistics G1-G3
  tables/reg_shape          REG arms vs Base, X - N pairs, the section-7 trigger values (T1-T4, G1 HOLD check)
  tables/rubric_port        Rubric-port single factors, 40/3 Base EVDs, full-recipe pilot / gate / full arm
  tables/w26j_replication   per-seed differences s42/s43/s44, mean, "same sign in k of n seeds"

LoRA drift = effective LoRA displacement D = (alpha / r) * sqrt(sum_m ||B_m A_m||_F^2) of the raw LoRA at every saved
checkpoint (round > 0), computed by the pinned expr4lib/analysis/rubric_gate.py (effective_displacement and _lora_ra,
byte-identical to expr4 ext/rubric_gate.py at commit b39e0fa) from ext/<item>/run/checkpoints/round_*/state.pt
(read-only) and cached per checkpoint sha in cache/lora_disp_26fj.json.  Reference deviation = last finite
reference_deviation of run/training_log.csv (as in matched_lr).  AR2 controller statistics come from the pinned
expr4lib/analysis/p2x_ar2_gate.py (byte-identical to expr4 ext/analysis/p2x_ar2_gate.py at commit b9fea82, incl.
amendment A1) run on the mirrored training_log.csv / val_m3.csv; deployment decisions belong to the controller gate
items, which are read read-only from ext/<gate>/D100_GATE.json (RUBRIC_GATE.json for the Rubric pilot gate).

Every row is DESCRIPTIVE single-seed evidence unless it says otherwise; CIs are prompt-paired bootstraps only.  Arms that
do not exist yet are pending rows; nothing here can fail the build (build_report.py isolates this stage).  Every table
ends with card_check: 'ok' when all arms of the row's computed contrasts ran on one GPU type (STATUS card), 'CARD
MISMATCH: ...' otherwise ('' while nothing is computed).
"""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np

import paths
import stage_newwaves as NW
import stage_tables as T
from registry import (AR2, AR2_C1, AR2_CTL, AR2_GATES, AR2_PI, ARMS, NEWER_GROUPS, REG, REG_GATES, REG_PAIRS, RSF,
                      RSF_LOO, RUB_GATE, SEEDS3, WATCH_26FJ, XM, XM_FORMAL)

DATA = paths.DATA
M4 = [("m3", "M3", 3), ("clap", "CLAP", 4), ("kl_passt", "KL", 3), ("fad", "FAD", 3)]
DC4 = [f"d{lab}_95CI" for _, lab, _ in M4]
ANALYSIS = paths.EXPR4LIB / "analysis"
PINNED = {"rubric_gate.py": "b39e0fa", "p2x_ar2_gate.py": "b9fea82"}
NO_CAUSE = "no cause label (prereg rule is necessary, not sufficient)"
LD_CACHE = paths.CACHE / "lora_disp_26fj.json"
NOTE = NW.NOTE_CI + (" LoRA drift D = (alpha/r)·sqrt(Σ‖B A‖²_F) of the raw LoRA at the saved checkpoints (pinned "
                     "ext/rubric_gate.py formula); refdev_last = last finite reference_deviation of the training log "
                     "(finished arms only). Single seed per row: DESCRIPTIVE.")


# ------------------------------------------------------------------------------------------------ helpers
def c4(rec):
    return [T.ci(rec or {}, m, d) for m, _, d in M4]


def delta(rec, m):
    return rec["metrics"][m]["delta"] if (rec or {}).get("state") == "OK" else None


def fam(stats, f, name):
    return stats["families"].get(f, {}).get(name, {})


def vb(stats, key):
    return stats["families"]["vs_base"].get(key, {})


def fam_state(stats, rec):
    if rec.get("state") == "OK":
        return "OK"
    miss = rec.get("missing") or []
    return "PENDING" + (": " + ", ".join(f"{k} {str(stats['meta'].get(k, {}).get('state', '?'))[:24]}"
                                          for k in miss) if miss else "")


def card_check(stats, *recs):
    """'ok' when every computed contrast in recs pairs arms of one GPU type, 'CARD MISMATCH: ...' when one does not, ''
    when none is computed yet.  Card = meta card (STATUS gpu of the run; the registry card before it has run)."""
    meta, bad, n = stats["meta"], [], 0
    for r in recs:
        if (r or {}).get("state") != "OK":
            continue
        n += 1
        var = r.get("variation") or {}
        cards = sorted({str(meta[a]["card"]) for a in var if a in meta})
        if len(cards) > 1:
            bad.append(" & ".join(f"{a} ({meta[a]['card']})" for a in var if a in meta))
    return ("CARD MISMATCH: " + "; ".join(bad)) if bad else ("ok" if n else "")


def seed_txt(m):
    return m["seed"] if m["seed"] is not None else ""


def finished(stats, key):
    return vb(stats, key).get("state") == "OK" or stats["families"]["absolute"].get(key, {}).get("state") == "OK"


def refdev(stats, key):
    tl = NW.tlog_stats(key) if finished(stats, key) else None
    return f"{tl['drift_last']:.4g}" if tl and tl["drift_last"] is not None else ""


def load_pinned(name):
    spec = importlib.util.spec_from_file_location(f"e4r_pinned_{name[:-3]}", ANALYSIS / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # top level = constants and defs only
    return mod


def pinned_info():
    return {n: {"commit": c, "sha256": hashlib.sha256((ANALYSIS / n).read_bytes()).hexdigest()}
            for n, c in PINNED.items() if (ANALYSIS / n).is_file()}


def gate_text(gid, fname="D100_GATE.json"):
    """Decision of a controller gate item, read-only (same rules as stage_newwaves.gate_status; any decision string is
    shown, plus the gate's `outcome` field when it has one)."""
    d = Path(paths.EXT) / gid
    if not d.is_dir():
        return "not_started"
    sp = d / "STATUS.json"
    try:
        state = json.loads(sp.read_text(encoding="utf-8")).get("state") or "NOSTATUS"
    except (OSError, ValueError):
        state = "NOSTATUS"
    g = d / fname
    cut = paths.CUTOFF
    if g.is_file() and (cut is None or g.stat().st_mtime <= cut):
        try:
            j = json.loads(g.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return f"{state} (decision unreadable)"
        dec = j.get("decision")
        if not isinstance(dec, str):
            return f"{state} (decision unreadable)"
        return dec + (f" (outcome {j['outcome']})" if isinstance(j.get("outcome"), str) else "")
    if cut is not None and (g.is_file() or (sp.is_file() and sp.stat().st_mtime > cut)):
        return "AFTER_FREEZE_CUTOFF"
    if state == "FAIL":
        return "FAIL (no decision: input check failed)"
    return state


def item_state(iid):
    d = Path(paths.EXT) / iid
    if not d.is_dir():
        return "NOT_STARTED"
    try:
        return json.loads((d / "STATUS.json").read_text(encoding="utf-8")).get("state") or "NOSTATUS"
    except (OSError, ValueError):
        return "NOSTATUS"


def set_fad(key):
    """`fad` of the arm's EVD set_metrics.json (the FAD definition of PHASE2X_REG_PREREG section 7)."""
    a = ARMS[key]
    p = (DATA / a["id"] / a["evd"] if a["evd"] else DATA / a["id"]) / "set_metrics.json"
    try:
        j = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(j, dict) and isinstance(j.get("fad"), (int, float)):
        return float(j["fad"])
    if isinstance(j, dict) and len(j) == 1:
        v = next(iter(j.values()))
        if isinstance(v, dict) and isinstance(v.get("fad"), (int, float)):
            return float(v["fad"])
    return None


def refdev_window_mean(key, lo, hi):
    """Mean logged reference_deviation over rounds lo..hi (PHASE2X_REG_PREREG section 7: D(X), rounds 181-200)."""
    p = DATA / ARMS[key]["id"] / "run" / "training_log.csv"
    if not p.is_file():
        return None
    import csv
    with p.open(newline="", encoding="utf-8-sig") as h:
        rows = list(csv.DictReader(h))
    v = []
    for r in rows:
        try:
            if lo <= int(float(r["round"])) <= hi:
                v.append(float(r["reference_deviation"]))
        except (KeyError, TypeError, ValueError):
            pass
    v = [x for x in v if math.isfinite(x)]
    return float(np.mean(v)) if len(v) == hi - lo + 1 else None


# ------------------------------------------------------------------------------------------------ LoRA drift
def lora_drift(stats, log):
    """{item_id: {round: D}} for every finished new-wave train arm (raw LoRA at each saved checkpoint, round > 0)."""
    try:
        cache = json.loads(LD_CACHE.read_text(encoding="utf-8")) if LD_CACHE.is_file() else {}
    except (OSError, ValueError):
        cache = {}
    ids = sorted({ARMS[k]["id"] for k, m in stats["meta"].items() if m["group"] in NEWER_GROUPS
                  and m["group"] != "base_rub4030" and finished(stats, k)})
    out, errors, mod, torch, changed = {}, [], None, None, False
    for iid in ids:
        ck = Path(paths.EXT) / iid / "run" / "checkpoints"
        res = {}
        for d in sorted(ck.glob("round_*")) if ck.is_dir() else []:
            try:
                rnd = int(d.name[6:])
            except ValueError:
                continue
            st = d / "state.pt"
            if rnd == 0 or not st.is_file() or (paths.CUTOFF is not None and st.stat().st_mtime > paths.CUTOFF):
                continue
            try:
                sha = json.loads((d / "META.json").read_text(encoding="utf-8")).get("state_sha256")
            except (OSError, ValueError):
                sha = None
            sig = sha or f"{st.stat().st_size}:{int(st.stat().st_mtime)}"
            c = cache.get(iid, {}).get(str(rnd))
            if c and c.get("sig") == sig:
                res[rnd] = c["D"]
                continue
            try:
                if mod is None:
                    import torch                     # noqa: F811  (CPU only; the job has no GPU)
                    mod = load_pinned("rubric_gate.py")
                sd = torch.load(st, map_location="cpu", weights_only=False)
                r_, a_ = mod._lora_ra(Path(paths.E4), iid, sd)
                D = float(mod.effective_displacement(sd["lora"], a_ / r_))
                del sd
            except Exception as e:  # noqa: BLE001
                errors.append(f"{iid} round {rnd}: {e!r}"[:300])
                continue
            cache.setdefault(iid, {})[str(rnd)] = {"sig": sig, "D": D, "alpha_over_r": a_ / r_}
            res[rnd] = D
            changed = True
        out[iid] = res
    if changed:
        LD_CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = LD_CACHE.with_name(LD_CACHE.name + ".part")
        tmp.write_text(json.dumps(cache, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, LD_CACHE)
    n = sum(len(v) for v in out.values())
    log(f"  LoRA drift: {n} checkpoints of {len(out)} items ({'some newly computed' if changed else 'all cached'}); "
        f"errors {len(errors)}")
    return out, errors


def d_final(ld, key):
    r = ld.get(ARMS[key]["id"]) or {}
    return f"{r[max(r)]:.4g}" if r else ""


def d_by(ld, key):
    r = ld.get(ARMS[key]["id"]) or {}
    return " / ".join(f"u{k} {r[k]:.4g}" for k in sorted(r))


# ------------------------------------------------------------------------------------------------ RSF (26f A)
def rsf_table(stats, ld):
    meta = stats["meta"]
    header = ["factor", "seed", "key", "arm_id", "card", "rounds", "state"] + [f"vsBase_{c}" for c in DC4] + \
             ["abs_FAD", "abs_M3", "GQ_vs_Base", "control_key"] + [f"vsCtrl_{c}" for c in DC4] + \
             ["GQ_vs_Ctrl", "LoRA_D_final", "LoRA_D_by_ckpt", "refdev_last", "LOO_key"] + \
             [f"approxMinusLOO_{c}" for c in DC4] + [f"sign_agree_{lab}" for _, lab, _ in M4] + \
             ["rule26f_conditions", "card_check"]
    rows, labels = [], {}
    for tag, lab in RSF.items():
        for s in SEEDS3:
            key = f"rsf_{tag}_s{s}"
            m, rb = meta[key], vb(stats, key)
            ctrl = fam(stats, "rsf_vs_ctrl", f"{tag} s{s} - RSF base s{s}") if tag != "base" else {}
            loo = RSF_LOO.get(tag)
            al = fam(stats, "rsf_approx_minus_loo", f"approx - LOO {loo} ({tag})") if (loo and s == 42) else {}
            agree = []
            for mm, _, _ in M4:
                d1, d2 = delta(ctrl, mm), delta(al, mm)
                agree.append("" if d1 is None or d2 is None else ("yes" if d1 * d2 > 0 else "no"))
            cg = vb(stats, f"rsf_base_s{s}").get("gq") or "pending"
            gqs = f"GQ single vs Base {rb.get('gq') or 'pending'}; GQ RSF control vs Base {cg}"
            if tag == "base":
                cond = "control (no factor)"
            elif not loo:
                cond = f"n/a (factor not in the approx recipe: no LOO estimate); {gqs}; {NO_CAUSE}"
            elif s != 42:
                cond = f"n/a (approx and LOO exist for s42 only; see w26j_replication); {gqs}; {NO_CAUSE}"
            elif rb.get("state") != "OK" or ctrl.get("state") != "OK" or al.get("state") != "OK":
                cond = f"pending; {NO_CAUSE}"
            else:
                d1, d2, dvb = delta(ctrl, "m3"), delta(al, "m3"), delta(rb, "m3")
                lo, hi = ctrl["metrics"]["m3"]["ci95"]
                ag = dict(zip([ml for _, ml, _ in M4], agree))
                cond = "; ".join([
                    f"ΔM3 single−base {d1:+.3f}" + (" (CI includes 0)" if lo <= 0 <= hi else "") +
                    f" / approx−LOO {d2:+.3f}",
                    "sign agreement: " + ", ".join(f"{ml} {ag[ml]}" for ml in ("M3", "CLAP", "FAD", "KL")),
                    f"collapse direction (both ΔM3 < 0): {'yes' if d1 < 0 and d2 < 0 else 'no'}",
                    f"single vs Base ΔM3 {dvb:+.3f} (COLLAPSE class ΔM3 < −1.0: {'yes' if dvb < -1.0 else 'no'})",
                    gqs + f"; GQ single vs control {ctrl.get('gq') or 'n/a'}", NO_CAUSE])
            if s == 42 and tag != "base":
                labels[tag] = cond
            rows.append([lab, s, key, m["id"], m["card"], m["rounds"], NW.arm_state(stats, key)] + c4(rb) +
                        NW.absvals(stats, key)[:2] + [rb.get("gq", ""), "" if tag == "base" else f"rsf_base_s{s}"] +
                        (c4(ctrl) if tag != "base" else [""] * 4) + [ctrl.get("gq", "")] +
                        [d_final(ld, key), d_by(ld, key), refdev(stats, key),
                         f"rubloo_{loo}" if (loo and s == 42) else ""] +
                        (c4(al) if (loo and s == 42) else [""] * 4) + agree + [cond, card_check(stats, rb, ctrl, al)])
    T.write("rsf_single_factor", header, rows, "Rubric single-factor additions (wave 26f A; RTX 5070 Ti, 125 updates): "
            "arm vs same-card Base and vs formal control P2_RSF_base (same seed)", NOTE + " Factor main effect two "
            "ways (PHASE2X_W26F_PREREG.md A): vsCtrl = (single − base), same seed; approxMinusLOO = (approx − its LOO): "
            "P2_RUB_approx_ws2_s42 minus the 25r leave-one-out item that removes the same factor (pooled ↔ groupstd, "
            "LR 3e-4 ↔ lr1e4, c_ref 1e-3 ↔ cref1e4, 39 timesteps ↔ ts4; s42 only; p8bstd has no LOO). sign_agree = "
            "the two point estimates have the same sign. GQ_vs_Ctrl = the same GQ margins applied to (single − "
            "control). The prereg (§A) forbids calling a factor 'the cause' of the approx collapse unless both "
            "estimates agree in sign and the single-add arm alone fails GQ. The 26f rule only restricts naming; this "
            "table reports its conditions per metric (rule26f_conditions: sign agreement on M3, CLAP, FAD and KL, "
            "the collapse direction ΔM3 < 0, whether the single-add arm reaches the COLLAPSE class of "
            "PHASE2_W25R_RUB_LOO_PREREG §3, and the GQ of the single-add arm and of the control vs Base) and never "
            "assigns a cause. s43/s44 "
            "= wave 26j replicates (start only after their s42 arm PASSes). Single seed per row: DESCRIPTIVE.")
    return labels


# ------------------------------------------------------------------------------------------------ XM (26f B)
XM_NODE = {"ddpo": "third GPU", "nft": "fourth GPU"}      # XM_EPS_PREREG_AMENDMENT_1B node split
XM_BOUNDS = ("Training-card bounds quoted with every XM − formal number (XM_EPS_PREREG_AMENDMENT_1 A3.3(ii)): NFT c = 1, "
             "three seeds, ≤ .015 M3 and ≤ .06 FAD; NFT c = 1e-4, s42 card means, .03 M3 and .06 FAD; DDPO β .04, s42, "
             "ΔFAD within .08, ΔM3 unresolved. The generation part that the DiD cancels is ≤ .10 FAD, ≤ .008 M3, ≤ .002 "
             "CLAP, ≤ .012 KL-PaSST (measured on the s42 checkpoints and Base). The DDPO bound rests on one 5090 run; DDPO "
             "ΔM3 has no bound, so it cannot meet the A5 rule. A5: an XM − formal difference is never reported as a method "
             "effect unless it exceeds the bound and agrees in sign with the s42 sensitivity comparison (formal run "
             "trained on a 5070 Ti). 'card-sensitive' is the pre-registered label for a sign that differs there; it does "
             "not show that the card is the cause: the three other formal NFT s42 runs on the RTX 5090 (rep2, rep3, R03) "
             "also give the opposite FAD and KL-PaSST signs. Sensitivity columns: table xm_cross_matched.")


def xm_sens(stats, tag):
    """A3.3(iii), report only: the s42 sensitivity contrast and the metrics whose sign differs from the primary DiD."""
    xs = fam(stats, "xm_sensitivity", f"{tag} s42: (XM - own Base) - (5070 Ti formal - base5070)")
    xd = fam(stats, "xm_vs_formal_did", f"{tag} s42: (XM - own Base) - (formal - its Base)")
    if xs.get("state") != "OK" or xd.get("state") != "OK":
        return xs, "pending"
    bad = [lab for m, lab, _ in M4 if delta(xs, m) * delta(xd, m) < 0]
    return xs, ("card-sensitive: " + ", ".join(bad)) if bad else "same sign on all four"


def xm_table(stats, ld):
    meta = stats["meta"]
    header = ["method", "regularization", "seed", "key", "arm_id", "card", "rounds", "state"] + \
             [f"vsBase_{c}" for c in DC4] + ["abs_FAD", "abs_M3", "GQ_vs_Base", "formal_key", "formal_arm_id",
                                             "formal_state", "formal_vsBase_dM3_95CI", "formal_GQ"] + \
             [f"XMminusFormal_{c}" for c in DC4] + ["LoRA_D_final", "refdev_last", "formal_refdev_last",
                                                   "prediction_check_26fB", "card_check"] + \
             [f"XMminusFormal_DiD_{c}" for c in DC4] + ["XMminusFormal_comparison"] + \
             [f"s42_sensitivity_DiD_{c}" for c in DC4] + ["s42_card_sensitive", "generation_card_XM/formal"]
    rows = []
    for tag, (iid, lab) in XM.items():
        for s in SEEDS3:
            key, fk = f"xm_{tag}_s{s}", XM_FORMAL[tag][s]
            m, rb, fr = meta[key], vb(stats, key), vb(stats, fk)
            x = fam(stats, "xm_vs_formal", f"{tag} s{s}: XM - formal")
            xd = fam(stats, "xm_vs_formal_did", f"{tag} s{s}: (XM - own Base) - (formal - its Base)")
            xs, flag = xm_sens(stats, tag) if s == 42 else ({}, "")
            d, dfm = delta(rb, "m3"), delta(fr, "m3")
            if d is None:
                pred = "pending"
            elif tag == "ddpo":
                pred = ("ΔM3 vs Base > +.05: moves clearly (DDPO half of the strength-explanation prediction; see "
                        "the NFT rows)" if d > .05 else "|ΔM3 vs Base| ≤ .05: ≈ 0 (DDPO half of the estimator / LR "
                        "pattern; see the NFT rows)" if abs(d) <= .05 else
                        "ΔM3 vs Base < −.05: neither pre-registered pattern") + \
                       (f"; formal DDPO ΔM3 {dfm:+.3f}" if dfm is not None else "")
            else:
                pred = (f"ΔM3 vs Base: XM {d:+.3f}, formal {dfm:+.3f}" if dfm is not None else
                        f"ΔM3 vs Base: XM {d:+.3f}, formal pending") + \
                       " (strength explanation predicts XM moves clearly less; no numeric threshold pre-registered)"
            rows.append([{"nft": "NFT", "ddpo": "DDPO"}[tag], lab, s, key, m["id"], m["card"], m["rounds"],
                         NW.arm_state(stats, key)] + c4(rb) + NW.absvals(stats, key)[:2] + [rb.get("gq", ""), fk,
                         meta[fk]["id"] + (f" / {meta[fk]['model']}" if meta[fk]["model"] else ""),
                         NW.arm_state(stats, fk), T.ci(fr, "m3", 3), fr.get("gq", "")] + c4(x) +
                        [d_final(ld, key), refdev(stats, key), refdev(stats, fk), pred,
                         card_check(stats, rb, fr, x)] + c4(xd) +
                        [f"cross-card: XM trained on {m['card']} ({XM_NODE[tag]}) vs formal on {meta[fk]['card']}; the "
                         "DiD cancels the generation part only (XM_EPS_PREREG_AMENDMENT_1 A3.3(ii))"] +
                        c4(xs) + [flag, f"{m['card']} / {meta[fk]['card']}"])
    T.write("xm_cross_matched", header, rows, "Cross-matched regularization strength (wave 26f B; RTX 5070 Ti, DDPO "
            "arm third GPU / NFT arm fourth GPU per XM_EPS_PREREG_AMENDMENT_1 / 1B, 200 updates): XM arm vs its own "
            "node's Base and vs the formal same-seed run (cross-card: raw and DiD)", NOTE + " NFT c_ref 4.428e-3 = the "
            "uniform-grid mean of DDPO β·w_k at β .04; DDPO β 9.03e-4 = NFT's formal c 1e-4 (DDPO_NFT_REGULARIZATION_MATH). "
            "Formal comparators (5090): NFT s42 = 1686 (P2_Q4_modern_base_s42), s43/s44 = P2_Q4_high_weak_s4x_u200; "
            "DDPO s42 = R04 rerun (X09_rep_evd, re-evaluation item: no training log), s43/s44 = round-200 snapshot of "
            "the 600-round runs (as in matched_lr). prediction_check_26fB restates PHASE2X_W26F_PREREG.md B: DDPO β "
            "9.03e-4 ΔM3 vs Base > +.05 (strength explanation) or |ΔM3| ≤ .05 (estimator / LR more likely); "
            "the prediction is a conjunction of the DDPO half (DDPO rows) and the NFT half (NFT rows); descriptive "
            "single-seed statements, never causal. s43/s44 = wave 26j replicates. card_check reads CARD MISMATCH on "
            "purpose: XM − formal is cross-card. " + XM_BOUNDS)


# ------------------------------------------------------------------------------------------------ AR2 (26g)
def ar2_gate_stats(stats, G, key, pi_key, c1_key, v2):
    """Statistics of the pinned p2x_ar2_gate.gate() for one AR run (None if not applicable / not finished)."""
    meta = stats["meta"]
    ov = (meta[key].get("overrides") or {}).get("adaptive_reference")
    if not ov or not finished(stats, key):
        return None
    run = DATA / ARMS[key]["id"] / "run"
    if not (run / "training_log.csv").is_file():
        return None
    pi_ok = bool(pi_key) and finished(stats, pi_key) and (DATA / ARMS[pi_key]["id"] / "run" / "training_log.csv").is_file()
    c1_ok = bool(c1_key) and finished(stats, c1_key) and (DATA / ARMS[c1_key]["id"] / "run" / "val_m3.csv").is_file() \
        and (run / "val_m3.csv").is_file()
    pi = DATA / ARMS[pi_key]["id"] / "run" if pi_ok else run
    c1 = DATA / ARMS[c1_key]["id"] / "run" if c1_ok else run
    r = G.gate(run, pi, c1, delta=float(ov["delta"]), lo=float(ov["lo"]), hi=float(ov["hi"]),
               step_max=float(ov["step_max"]) if v2 and "step_max" in ov else float("inf"))
    g1, g2, g3 = r["G1_c_stability"], r["G2_drift_tracking"], r["G3_m3_non_inferior_to_c1"]
    out = {"c_min": g1["c_min"], "c_max": g1["c_max"], "frac_on_hi": g1["frac_on_hi"],
           "max_abs_dlogc": g1["max_abs_dlogc"], "late_sign_changes": g1["late_sign_changes"],
           "late_range_ratio": g1["late_range_ratio"], "arm_drift": g2["arm_max_drift_ratio"],
           "pi_drift": g2["pi_control_max_drift_ratio"] if pi_ok else None,
           "g3": (g3["mean_diff_vs_c1"], g3["n_paired"]) if c1_ok else None}
    if v2:
        out["G1"] = "PASS" if g1["pass"] else "FAIL"
        out["G2"] = ("PASS" if g2["pass"] else "FAIL") if pi_ok else "pending (PI control)"
        out["G3"] = ("PASS" if g3["pass"] else "FAIL") if c1_ok else "pending (c=1 control)"
        vals = (out["G1"], out["G2"], out["G3"])
        out["all"] = "FAIL" if "FAIL" in vals else ("PASS" if all(v == "PASS" for v in vals) else "pending")
    return out


def ar2_table(stats, ld, gates, log):
    meta = stats["meta"]
    G = load_pinned("p2x_ar2_gate.py")
    header = ["role", "seed", "key", "arm_id", "controller", "card", "rounds", "state"] + [f"vsBase_{c}" for c in DC4] + \
             ["abs_FAD", "abs_M3", "GQ_vs_Base", "vsC1_dM3_95CI", "vsC1_dFAD_95CI", "vsPI_dM3_95CI", "vsPI_dFAD_95CI",
              "c_min", "c_max", "frac_c_on_hi", "max_abs_dlogc", "late_sign_changes_r101_200",
              "late_cmax_over_cmin_r101_200", "max_drift_over_delta_r51_200", "PI_control_max_drift_over_delta",
              "G1_c_stability", "G2_drift_tracking", "G3_valM3_minus_c1(mean, n)", "G1_G2_G3", "rep_gate",
              "LoRA_D_final", "refdev_last", "card_check"]
    spec = []
    for s in SEEDS3:
        for tag, lab in AR2.items():
            spec.append(("V2 arm (" + {"pirl": "A", "piemadb": "B"}[tag] + ")", s, f"ar2_{tag}_s{s}", tag, True,
                         AR2_PI[s], AR2_C1[s], f"{tag} s{s}"))
    for tag in AR2_CTL:
        spec.append(("new same-card control", 42, f"ar2ctl_{tag}", None, False, None, AR2_C1[42], f"ctl_{tag} s42"))
    spec += [("reused control c=1", 42, "c1_70_s42", None, False, None, None, None),
             ("reused control weak (c_ref 1e-4)", 42, "nft_ctrl_70", None, False, None, None, None)]
    for s in (43, 44):
        spec += [(f"reused control c=1 (s{s} replicates)", s, AR2_C1[s], None, False, None, None, None),
                 (f"reused control PI (s{s} replicates)", s, AR2_PI[s], None, False, None, None, None)]
    spec += [("5090 cross-hardware reference (context)", 42, k, None, False, None, None, None)
             for k in ("ar_pi_s42", "ar_dual_s42", "ar_prop_s42")]
    rows, verdicts, errors = [], {}, []
    for role, s, key, tag, v2, pik, c1k, pname in spec:
        m, rb = meta[key], vb(stats, key)
        st = NW.arm_state(stats, key)
        gate = ""
        if v2:
            gate = gates.get(AR2_GATES[tag], "")
            if s != 42:
                st = NW.gated_state(st, gate)
        try:
            gs = ar2_gate_stats(stats, G, key, pik, c1k, v2)
        except Exception as e:  # noqa: BLE001
            gs = None
            errors.append(f"{key}: {e!r}"[:300])
        ovr = m.get("overrides") or {}
        ar = ovr.get("adaptive_reference") or {}
        if ar.get("controller"):
            ctl = str(ar["controller"])
        elif isinstance(ovr.get("nft.reference_coefficient"), (int, float)):
            ctl = f"fixed c={ovr['nft.reference_coefficient']:g}"
        elif key == "nft_ctrl_70":
            ctl = "fixed (formal c_ref 1e-4)"
        else:                           # arm not run yet: the controller of its YAML
            ctl = {"ar2_pirl": "pi_rl", "ar2_piemadb": "pi_ema_db", "ar2ctl_c3": "fixed c=3", "ar2ctl_pi": "pi",
                   "ar2ctl_dual": "dual", "ar2ctl_prop": "prop"}.get(key.rsplit("_s", 1)[0] if key.startswith("ar2_")
                                                                     else key, "")
        vc1 = fam(stats, "ar2_pairs", f"{pname} - c=1") if pname else {}
        vpi = fam(stats, "ar2_pairs", f"{pname} - PI control") if (pname and v2) else {}

        def f4(v, p=4):
            return "" if v is None else f"{v:.{p}g}"
        row = [role, s, key, m["id"], ctl, m["card"], m["rounds"], st] + c4(rb) + NW.absvals(stats, key)[:2] + \
              [rb.get("gq", ""), T.ci(vc1, "m3", 3), T.ci(vc1, "fad", 3), T.ci(vpi, "m3", 3), T.ci(vpi, "fad", 3)]
        if gs:
            row += [f4(gs["c_min"]), f4(gs["c_max"]), f4(gs["frac_on_hi"], 3), f4(gs["max_abs_dlogc"], 3),
                    gs["late_sign_changes"], f4(gs["late_range_ratio"], 3), f4(gs["arm_drift"]), f4(gs["pi_drift"]),
                    gs.get("G1", ""), gs.get("G2", ""),
                    (f"{gs['g3'][0]:+.4f} (n {gs['g3'][1]})" if gs["g3"] else "") +
                    (f" → {gs['G3']}" if gs.get("G3") else ""), gs.get("all", "")]
            if v2:
                verdicts[key] = gs.get("all", "")
        else:
            row += [""] * 12
        row += [f"{AR2_GATES[tag]}: {gate}" if v2 else "", d_final(ld, key) if m["group"] == "ar2" else "",
                refdev(stats, key), card_check(stats, rb, vc1, vpi)]
        rows.append(row)
    T.write("ar2", header, rows, "Adaptive Reference V2 (wave 26g; RTX 5070 Ti, 200 updates): arms, controls and "
            "controller statistics", NOTE + " A = pi_rl (floor 0.1 + rate limit 0.25, bundled), B = pi_ema_db (A + "
            "EMA signal + deadband); A − PI = floor + rate limit, B − A = EMA + deadband (ar2_pairs in stats.json). "
            "Controller statistics and G1–G3 are computed by the pinned ext/analysis/p2x_ar2_gate.py (PHASE2X_AR2_PREREG "
            "§5 + amendment A1: drift = trailing 10-round box mean of the logged reference_deviation / δ) on the "
            "mirrored logs; G1–G3 verdicts are shown for the V2 arms only (controls: statistics only, no step limit). "
            "The deployment decision of the s43/s44 replicates belongs to the controller gate item P2X_AR2_rep_gate_* "
            "(26j Part B; rep_gate column; `not_started` = not deployed or not run). A gate PASS is controller "
            "behaviour only, not a quality claim. 5090 rows are cross-hardware context, not statistical controls.")
    return verdicts, errors


# ------------------------------------------------------------------------------------------------ REG (26i)
def reg_table(stats, ld, gates):
    meta = stats["meta"]
    header = ["row_type", "pair", "role", "seed", "key", "arm_id", "card", "rounds", "state"] + DC4 + \
             ["abs_FAD", "abs_M3", "set_FAD", "GQ_vs_Base", "D_refdev_mean_r181_200", "LoRA_D_final",
              "T1_absdFAD_gt_4.4", "T2_absdM3bar_gt_0.80", "T3_GQ_differs", "T4_Dratio_outside_0.5_2",
              "G1_HOLD_check", "rep_gate", "card_check"]
    rows, info = [], {}

    def dwin(k):
        return refdev_window_mean(k, 181, 200) if finished(stats, k) else None

    for tag, (role, lab) in REG.items():
        for s in ((42,) if tag == "ddpo_wmse" else SEEDS3):
            key = f"reg_{tag}_s{s}"
            m, rb = meta[key], vb(stats, key)
            st = NW.arm_state(stats, key)
            gate = ""
            pair = "ddpo" if tag.startswith("ddpo") else "nft"
            if s != 42:
                gate = gates.get(REG_GATES[pair], "")
                st = NW.gated_state(st, gate)
            sf, dw = (set_fad(key) if finished(stats, key) else None), dwin(key)
            rows.append(["arm vs same-card Base", "", f"{role} {lab}", s, key, m["id"], m["card"], m["rounds"], st] +
                        c4(rb) + NW.absvals(stats, key)[:2] + ["" if sf is None else f"{sf:.3f}", rb.get("gq", ""),
                        "" if dw is None else f"{dw:.4g}", d_final(ld, key)] + [""] * 5 +
                        [f"{REG_GATES[pair]}: {gate}" if s != 42 else "", card_check(stats, rb)])
    for pair, x, n in REG_PAIRS:
        for s in ((42,) if pair == "ddpo_equiv" else SEEDS3):
            kx, kn = f"reg_{x}_s{s}", f"reg_{n}_s{s}"
            rec = fam(stats, "reg_pairs", f"{pair} s{s}: {x} - {n}")
            ok = rec.get("state") == "OK"
            fx, fn = (set_fad(kx), set_fad(kn)) if ok else (None, None)
            mx = stats["families"]["absolute"].get(kx, {})
            mn = stats["families"]["absolute"].get(kn, {})
            m3x = mx["metrics"]["m3"]["delta"] if mx.get("state") == "OK" else None
            m3n = mn["metrics"]["m3"]["delta"] if mn.get("state") == "OK" else None
            gx, gn = vb(stats, kx).get("gq"), vb(stats, kn).get("gq")
            dx, dn = dwin(kx), dwin(kn)
            t1 = (f"|ΔFAD| {abs(fx - fn):.3f} → {'yes' if abs(fx - fn) > 4.4 else 'no'}"
                  if fx is not None and fn is not None else "")
            t2 = (f"|ΔM̄3| {abs(m3x - m3n):.3f} → {'yes' if abs(m3x - m3n) > .80 else 'no'}"
                  if ok and m3x is not None and m3n is not None else "")
            t3 = (f"{gx} vs {gn} → {'yes' if (gx == 'PASS') != (gn == 'PASS') else 'no'}"   # binary strict GQ
                  if ok and gx and gn else "")
            t4 = ""
            if ok and dx is not None and dn:
                q = dx / dn
                t4 = f"D ratio {q:.3g} → {'yes' if not (.5 <= q <= 2) else 'no'}"
            hold = ""
            if pair == "ddpo_equiv":
                stc = meta[kx]["state"]
                if stc in ("FAIL",):
                    hold = "HOLD ((c) FAIL)"
                elif ok and fx is not None and fn is not None and m3x is not None and m3n is not None:
                    trig = [w for w, c in (("|ΔFAD|>4.4", abs(fx - fn) > 4.4), ("|ΔM̄3|>0.80", abs(m3x - m3n) > .80),
                                           ("GQ differs", (gx == "PASS") != (gn == "PASS"))) if c]
                    hold = ("HOLD (" + ", ".join(trig) + ")") if trig else "not HOLD"
                else:
                    hold = "pending"
                info["G1_hold_check_s42"] = hold
                t1 = t2 = t3 = t4 = ""        # G1 uses its own thresholds (shown in G1_HOLD_check)
            gate = gates.get(REG_GATES["ddpo" if pair.startswith("ddpo") else "nft"], "") if s == 42 else ""
            rows.append([f"{x} − {n} (prompt-paired)", pair, "", s, f"{kx} − {kn}", "", "", "",
                         "OK" if ok else fam_state(stats, rec)] + c4(rec) + ["", "", "", "", "", "", t1, t2, t3, t4,
                                                                             hold, f"gate: {gate}" if gate else "",
                                                                             card_check(stats, rec)])
    extra = "; ".join(f"{i}: {item_state(i)}" for i in ("P2X_REG_smoke", "P2X_REG_ckpt_diag"))
    T.write("reg_shape", header, rows, "Matched-shape regularization (wave 26i; RTX 5090, 200 updates): arms vs "
            "same-card Base and ablation − control pairs", NOTE + " Arms (PHASE2X_REG_PREREG.md §3): (a) DDPO formal β KL, "
            "(b) DDPO constant MSE c 4.428e-3, (c) DDPO β·w_k MSE (implementation-equivalence check of (a)), (d) NFT "
            "formal c_ref 1e-4, (e) NFT c_k = 1e-4·w_k/w̄; 'matched' = same uniform-grid mean coefficient, not the "
            "same gradient. §7 trigger values for P_DDPO = ((b), (a)) and P_NFT = ((e), (d)): T1 |FAD(X) − FAD(N)| > "
            "4.4 (FAD = set_metrics.json fad), T2 |M̄3(X) − M̄3(N)| > 0.80, T3 GQ(X) ≠ GQ(N) (both vs X01_cfg_1v7), "
            "T4 D(X)/D(N) ∉ [1/2, 2] with D = mean reference_deviation of rounds 181–200; G1 HOLD check on (c) vs "
            "(a) (|ΔFAD| > 4.4, |ΔM̄3| > 0.80, GQ differs, or (c) FAIL). T3/G1 GQ = binary strict GQ (PASS vs not "
            "PASS), as in the gate (phase2_quality_gate reg_replication_decision): NONINF vs FAIL is not a difference. These are the values of the pre-registered "
            "rule restated descriptively; the replication decision belongs to the controller gate items "
            f"P2X_REG_rep_gate_ddpo / _nft (26j Part B; `not_started` = not deployed or not run). {extra}.")
    return info


# ------------------------------------------------------------------------------------------------ Rubric port (26i)
def rubric_table(stats, ld, gates):
    meta = stats["meta"]
    header = ["role", "seed", "key", "arm_id", "weights", "sampler", "card", "rounds", "state", "comparison"] + DC4 + \
             ["abs_FAD", "abs_M3", "GQ", "LoRA_D_by_ckpt", "refdev_last", "card_check"]
    rows = []

    def arm_row(role, s, key, weights, sampler, comp, rec, st=None, gq=True, drift=True):
        m = meta[key]
        rows.append([role, s, key, m["id"], weights, sampler, m["card"], m["rounds"], st or NW.arm_state(stats, key),
                     comp] + c4(rec) + NW.absvals(stats, key)[:2] + [rec.get("gq", "") if gq else "",
                     d_by(ld, key) if drift else "", refdev(stats, key) if drift else "", card_check(stats, rec)])

    def pair_row(role, s, name, comp, weights="", sampler=""):
        rec = fam(stats, "rub_pairs", name)
        rows.append([role, s, name, "", weights, sampler, "", "", "OK" if rec.get("state") == "OK" else
                     fam_state(stats, rec), comp] + c4(rec) + ["", "", rec.get("gq", ""), "", "",
                                                               card_check(stats, rec)])

    for key, card in (("rubb_ws2", "5070 Ti"), ("rubb_5090", "5090")):
        m = meta[key]
        rows.append(["control: Base 40 steps / shift 3", 42, key, m["id"], "initial LoRA (B = 0)", "40 / shift 3",
                     m["card"], 0, m["state"], "absolute"] + [""] * 4 + NW.absvals(stats, key)[:2] + ["", "", "", ""])
        pair_row("control: sampler effect at Base", 42, f"Base 40/3 - Base 50 ({card})",
                 "Base 40/3 − Base 50 steps, same card (descriptive)", "initial LoRA", "40/3 vs 50")
    for s in SEEDS3:
        tag_s = "" if s == 42 else " (26j replicate)"
        arm_row("ablation: LoRA r32/α64 gaussian" + tag_s, s, f"rub_r32a64g_s{s}", "raw", "50", "vs same-card Base (50 "
                "steps, P2_WS2_recover_X01b)", vb(stats, f"rub_r32a64g_s{s}"))
        pair_row("ablation: LoRA r32/α64 gaussian" + tag_s, s, f"r32a64g s{s} - RSF base s{s}",
                 f"vs control P2_RSF_base_s{s}", "raw", "50")
        arm_row("ablation: 40-step shift-3 grid" + tag_s, s, f"rub_k40s3_s{s}", "raw", "40 / shift 3",
                "vs same-sampler Base 40/3 (P2X_RUB_base4030_ws2)", vb(stats, f"rub_k40s3_s{s}"))
        pair_row("ablation: 40-step shift-3 grid" + tag_s, s, f"k40s3 s{s} - RSF base s{s} (different samplers)",
                 f"vs control P2_RSF_base_s{s} (40/3 vs 50 steps; descriptive)", "raw", "40/3 vs 50")
        pair_row("ablation: 40-step shift-3 grid" + tag_s, s,
                 f"k40s3 s{s}: DiD (k40s3 - Base40/3) - (RSF base - Base50)",
                 "DiD: (k40s3 − Base 40/3) − (RSF base − Base 50)", "raw", "40/3 & 50")
        for w, k in (("EMA", f"rub_ema09_s{s}"), ("raw", f"rub_ema09raw_s{s}")):
            arm_row("ablation: adapter EMA 0.9" + tag_s, s, k, w, "50", "vs same-card Base (50 steps)", vb(stats, k),
                    drift=(w == "raw"))
            pair_row("ablation: adapter EMA 0.9" + tag_s, s, f"ema09 {w} s{s} - RSF base s{s}",
                     f"vs control P2_RSF_base_s{s}", w, "50")
        pair_row("ablation: adapter EMA 0.9" + tag_s, s, f"ema09 s{s}: EMA - raw", "EMA − raw weights, same run",
                 "EMA − raw", "50")
    gate = gates.get(RUB_GATE, "")
    for w, k in (("EMA", "rub_pilot25"), ("raw", "rub_pilot25raw")):
        arm_row("full recipe pilot (25 updates)", 42, k, w, "40 / shift 3", "vs same-sampler Base 40/3 "
                "(P2X_RUB_base4030_5090)", vb(stats, k), drift=(w == "raw"))
    pair_row("full recipe pilot (25 updates)", 42, "full pilot25: EMA - raw", "EMA − raw weights, same run",
             "EMA − raw", "40 / shift 3")
    rows.append(["gate (analysis only)", 42, RUB_GATE, RUB_GATE, "", "", "5090", "", gate,
                 "RUBRIC_GATE.json decision (G1 integrity, G2 drift, G3 on-policy, G4 quality)"] + [""] * 10)
    for w, k in (("EMA", "rub_full"), ("raw", "rub_fullraw")):
        arm_row("full recipe (125 updates; runs only after gate PASS)", 42, k, w, "40 / shift 3",
                "vs same-sampler Base 40/3 (P2X_RUB_base4030_5090)", vb(stats, k),
                st=NW.gated_state(NW.arm_state(stats, k), gate), drift=(w == "raw"))
    pair_row("full recipe (125 updates; runs only after gate PASS)", 42, "full 125u: EMA - raw",
             "EMA − raw weights, same run", "EMA − raw", "40 / shift 3")
    verb = ""
    gp = Path(paths.EXT) / RUB_GATE / "RUBRIC_GATE.json"
    if gp.is_file() and (paths.CUTOFF is None or gp.stat().st_mtime <= paths.CUTOFF):
        try:
            verb = " RUBRIC_GATE.json (verbatim): `" + json.dumps(json.loads(gp.read_text(encoding="utf-8")),
                                                                 sort_keys=True, separators=(",", ":")) + "`"
        except (OSError, ValueError) as e:
            verb = f" RUBRIC_GATE.json unreadable: {e!r}"
    smokes = "; ".join(f"{i}: {item_state(i)}" for i in ("P2X_RUB_smoke_ws2", "P2X_RUB_smoke_full"))
    T.write("rubric_port", header, rows, "Rubric-aligned NFT port (wave 26i + 26j replicates): single factors on the "
            "RTX 5070 Ti, full-recipe pilot / gate / full arm on the RTX 5090", NOTE + " PHASE2X_RUBRIC_PREREG.md: every "
            "comparison uses the same card; single factors vs the formal control P2_RSF_base_s4x (125 updates) and "
            "the same-card Base; 40-step arms vs the same-sampler Base EVD (40 steps / shift 3) with the same "
            "prompt-paired bootstrap and GQ margins (GQ on 'vs control' rows = the same margins applied to arm − "
            "control; the prereg computes these deltas directly from the per-clip files; "
            "here they come from the same estimator as every other table, descriptive). EMA items: evd/ = EMA weights, "
            "evd_raw/ = raw weights; LoRA drift is that of the raw LoRA (shown on the raw rows). The full arm starts "
            "only after P2X_RUB_full_gate decides PASS (NOT_QUALIFIED / invalid input: it never starts). Not a "
            f"reproduction of the Rubric paper. Smokes: {smokes}." + verb)


# ------------------------------------------------------------------------------------------------ 26j replication
def w26j_specs():
    """(track, arm, comparison, {seed: (family, name)}, is_vs_base)."""
    sp = []
    S = SEEDS3
    sp.append(("RSF (26f A)", "base (formal NFT control)", "vs same-card Base", {s: ("vs_base", f"rsf_base_s{s}")
                                                                                  for s in S}, True))
    for tag, lab in RSF.items():
        if tag == "base":
            continue
        sp.append(("RSF (26f A)", lab, "single − RSF base (same seed)",
                   {s: ("rsf_vs_ctrl", f"{tag} s{s} - RSF base s{s}") for s in S}, False))
        sp.append(("RSF (26f A)", lab, "vs same-card Base", {s: ("vs_base", f"rsf_{tag}_s{s}") for s in S}, True))
    for lab, k, pfx in (("LoRA r32/α64 gaussian", "rub_r32a64g", "r32a64g"), ("40-step shift-3 grid", "rub_k40s3", "k40s3"),
                        ("adapter EMA 0.9 (EMA weights)", "rub_ema09", "ema09 EMA"),
                        ("adapter EMA 0.9 (raw weights)", "rub_ema09raw", "ema09 raw")):
        nm = (lambda s, p=pfx: f"{p} s{s} - RSF base s{s} (different samplers)") if pfx == "k40s3" else \
            (lambda s, p=pfx: f"{p} s{s} - RSF base s{s}")
        sp.append(("Rubric single factors (26i A)", lab, "arm − RSF base (same seed)" +
                   (" (40/3 vs 50 steps)" if pfx == "k40s3" else ""), {s: ("rub_pairs", nm(s)) for s in S}, False))
        if pfx == "k40s3":
            sp.append(("Rubric single factors (26i A)", lab, "DiD (k40s3 − Base40/3) − (RSF base − Base50)",
                       {s: ("rub_pairs", f"k40s3 s{s}: DiD (k40s3 - Base40/3) - (RSF base - Base50)") for s in S},
                       False))
        sp.append(("Rubric single factors (26i A)", lab, "vs same-card Base" + (" (40/3)" if pfx == "k40s3" else ""),
                   {s: ("vs_base", f"{k}_s{s}") for s in S}, True))
    sp.append(("Rubric single factors (26i A)", "adapter EMA 0.9", "EMA − raw (same run)",
               {s: ("rub_pairs", f"ema09 s{s}: EMA - raw") for s in S}, False))
    for tag, (_, lab) in XM.items():
        sp.append(("XM (26f B)", lab, "XM − formal (same seed; cross-card, raw)",
                   {s: ("xm_vs_formal", f"{tag} s{s}: XM - formal") for s in S}, False))
        sp.append(("XM (26f B)", lab, "XM − formal (same seed; cross-card, DiD against each side's own Base)",
                   {s: ("xm_vs_formal_did", f"{tag} s{s}: (XM - own Base) - (formal - its Base)") for s in S}, False))
        sp.append(("XM (26f B)", lab, "vs same-card Base", {s: ("vs_base", f"xm_{tag}_s{s}") for s in S}, True))
    for lab, nm in (("A pi_rl", "pirl s{s} - PI control"), ("B pi_ema_db", "piemadb s{s} - pirl s{s}"),
                    ("B pi_ema_db", "piemadb s{s} - PI control"), ("A pi_rl", "pirl s{s} - c=1"),
                    ("B pi_ema_db", "piemadb s{s} - c=1")):
        sp.append(("AR2 (26g; s43/s44 gated)", lab, nm.replace(" s{s}", "").replace("{s}", ""),
                   {s: ("ar2_pairs", nm.format(s=s)) for s in S}, False))
    for tag in AR2:
        sp.append(("AR2 (26g; s43/s44 gated)", AR2[tag], "vs same-card Base", {s: ("vs_base", f"ar2_{tag}_s{s}")
                                                                                for s in S}, True))
    for pair, x, n in REG_PAIRS:
        if pair == "ddpo_equiv":
            continue
        sp.append(("REG (26i; s43/s44 gated)", f"{REG[x][0]} {REG[x][1]}", f"{REG[x][0]} − {REG[n][0]} (same seed)",
                   {s: ("reg_pairs", f"{pair} s{s}: {x} - {n}") for s in S}, False))
        for t in (x, n):
            sp.append(("REG (26i; s43/s44 gated)", f"{REG[t][0]} {REG[t][1]}", "vs same-card Base",
                       {s: ("vs_base", f"reg_{t}_s{s}") for s in S}, True))
    return sp


def w26j_table(stats):
    header = ["track", "arm", "comparison", "metric", "s42", "s43", "s44", "seeds_with_result", "mean_of_seed_deltas",
              "same_sign_k_of_n", "GQ_s42/s43/s44", "card_check"]
    rows, n3, seen = [], 0, set()
    for track, arm, comp, by_seed, is_vb in w26j_specs():
        recs = {s: fam(stats, f, nm) for s, (f, nm) in by_seed.items()}
        gqs = " / ".join(str(recs[s].get("gq") or ("pending" if recs[s].get("state") != "OK" else "")) for s in SEEDS3) \
            if is_vb else ""
        have = [s for s in SEEDS3 if recs[s].get("state") == "OK"]
        cc = card_check(stats, *[recs[s] for s in SEEDS3])
        if len(have) == 3 and (track, arm, comp) not in seen:
            n3 += 1
            seen.add((track, arm, comp))
        for m, lab, d in M4:
            cells = []
            for s in SEEDS3:
                r = recs[s]
                if r.get("state") == "OK":
                    cells.append(T.ci(r, m, d))
                else:
                    miss = r.get("missing") or []
                    cells.append("pending" + (" (" + ", ".join(f"{k}: {str(stats['meta'].get(k, {}).get('state', '?'))[:20]}"
                                                               for k in miss) + ")" if miss else ""))
            v = [recs[s]["metrics"][m]["delta"] for s in have]
            if v:
                mu = float(np.mean(v))
                sg = 1 if mu > 0 else (-1 if mu < 0 else 0)
                k = sum(1 for x in v if (x > 0 and sg > 0) or (x < 0 and sg < 0))
                mean_txt = T.fmt(mu, d)
                kn = (f"{k}/{len(v)} ({'+' if sg > 0 else '−' if sg < 0 else '0'}); "
                      f"+{sum(1 for x in v if x > 0)}/−{sum(1 for x in v if x < 0)}")
            else:
                mean_txt, kn = "", ""
            rows.append([track, arm, comp, lab] + cells + [len(v), mean_txt, kn, gqs, cc])
    T.write("w26j_replication", header, rows, "Wave 26j seed replication: per-seed differences s42 / s43 / s44 "
            "(descriptive)", NW.NOTE_CI + " PHASE2X_W26J_PREREG.md analysis: per seed the same comparisons as each "
            "source prereg (RSF and Rubric factors vs P2_RSF_base of the same seed and vs the same-card Base; XM vs "
            "the formal same-seed run; AR2 and REG as in their own documents); across seeds the per-seed paired "
            "differences, their mean and the number of seeds whose difference has the same sign as that mean (k of n "
            "available seeds), followed by the count of positive / negative seed differences (+a/−b). Three seeds support only 'same sign in k/3 seeds'; no significance or causal claim. An "
            "arm with a missing seed is reported with the seeds it has. Replicates start only after their s42 arm "
            "PASSes (Part A); AR2 / REG replicates exist only if their Part B gate decides PASS. Each cell's CI is the "
            "prompt-paired bootstrap of that seed only (no training-seed variance). XM − formal rows are cross-card, so "
            "their card_check reads CARD MISMATCH on purpose. " + XM_BOUNDS)
    return n3


# ------------------------------------------------------------------------------------------------ entry points
def run(stats, log):
    gate_ids = list(AR2_GATES.values()) + list(REG_GATES.values())
    gates = {g: gate_text(g) for g in gate_ids}
    gates[RUB_GATE] = gate_text(RUB_GATE, "RUBRIC_GATE.json")
    res = {"tables": [], "errors": [], "gates": gates, "pinned": pinned_info(),
           "watched_states": {i: item_state(i) for i in WATCH_26FJ if i not in gates}}
    try:
        from stage_stats import CONTRAST_ERRORS_26FJ
        res["errors"] += [f"contrasts: {e}" for e in CONTRAST_ERRORS_26FJ]
    except Exception:  # noqa: BLE001
        pass
    try:
        ld, lerr = lora_drift(stats, log)
        res["lora_drift_errors"] = lerr
    except Exception as e:  # noqa: BLE001
        import traceback
        log(f"WAVES26 LoRA drift ERROR: {e!r}\n{traceback.format_exc()[-1200:]}")
        res["errors"].append(f"lora_drift: {e!r}"[:600])
        ld = {}
    for name, fn in (("rsf_single_factor", lambda: res.__setitem__("rsf_rule26f_conditions", rsf_table(stats, ld))),
                     ("xm_cross_matched", lambda: xm_table(stats, ld)),
                     ("ar2", lambda: res.__setitem__("ar2", dict(zip(("verdicts", "errors"),
                                                                     ar2_table(stats, ld, gates, log))))),
                     ("reg_shape", lambda: res.__setitem__("reg", reg_table(stats, ld, gates))),
                     ("rubric_port", lambda: rubric_table(stats, ld, gates)),
                     ("w26j_replication", lambda: res.__setitem__("w26j_comparisons_with_3_seeds", w26j_table(stats)))):
        try:
            fn()
            res["tables"].append(name)
        except Exception as e:          # one broken table must not block the others
            import traceback
            log(f"WAVES26 TABLE ERROR {name}: {e!r}\n{traceback.format_exc()[-1200:]}")
            res["errors"].append(f"{name}: {e!r}"[:600])
    gq, loaded, pending = {}, 0, 0
    for k, m in stats["meta"].items():
        if m["group"] not in NEWER_GROUPS or m["group"] == "base_rub4030":
            continue
        r = stats["families"]["vs_base"].get(k, {})
        if r.get("state") == "OK":
            loaded += 1
            gq[r["gq"]] = gq.get(r["gq"], 0) + 1
        else:
            pending += 1
    res.update(gq_counts_waves26=gq, n_arms_loaded_waves26=loaded, n_arms_pending_waves26=pending)
    log(f"waves 26f-26j tables: {res['tables']}; loaded {loaded}, pending {pending}; gates {gates}; "
        f"errors {res['errors']}")
    return res


def assets_lines(stats, res):
    meta = stats["meta"]
    res = res or {}
    gates = res.get("gates", {})

    def sh(st, f, k, metrics=("m3", "fad", "clap", "kl_passt")):
        return NW.short(st, f, k, metrics) if f in st["families"] else "pending"
    L = ["## Newer waves (26f–26j: Rubric single factors, cross-matched regularization, AR2, matched-shape "
         "regularization, Rubric port, seed replication)", "",
         "Tables (`tables/`, .csv and .md): **rsf_single_factor** (26f A: vs same-card Base and vs P2_RSF_base, LoRA "
         "drift, reference deviation, factor main effect as (single − base) and (approx − LOO), GQ vs Base and vs control, 26f naming-rule "
         "conditions; no cause label), "
         "**xm_cross_matched** (26f B: vs Base and vs the formal same-seed run, prediction check), **ar2** (26g: arms, "
         "controls, controller statistics G1–G3), **reg_shape** (26i: arms, X − N pairs, §7 trigger values), "
         "**rubric_port** (26i: single factors, 40/3 Base EVDs, full-recipe pilot / gate / full arm), "
         "**w26j_replication** (per-seed differences s42/s43/s44, mean, same sign k/n). These arms are not in "
         "master_vs_base / absolute_metrics. Every single-seed row is DESCRIPTIVE; CIs are prompt-paired (no "
         "training-seed variance).", "",
         f"Loaded new-wave arms: {res.get('n_arms_loaded_waves26', 0)}; pending: {res.get('n_arms_pending_waves26', 0)} "
         f"(plus {sum(1 for k, m in meta.items() if m['group'] == 'base_rub4030' and stats['families']['absolute'].get(k, {}).get('state') != 'OK')} Base 40/3 "
         f"EVD items not yet available); "
         f"GQ among loaded: " + ("; ".join(f"{k} {v}" for k, v in sorted(res.get("gq_counts_waves26", {}).items()))
                                 or "none"), ""]

    def one(k, metrics=("m3", "fad", "clap", "kl_passt")):
        r = stats["families"]["vs_base"].get(k, {})
        return (sh(stats, "vs_base", k, metrics) + f" → GQ **{r['gq']}**") if r.get("state") == "OK" else \
            str(meta[k]["state"]).lower()
    L += ["### Rubric single factors (26f A; RTX 5070 Ti, s42; Δ vs same-card Base)", ""]
    labels = res.get("rsf_rule26f_conditions", {})
    for tag, lab in RSF.items():
        k = f"rsf_{tag}_s42"
        c = fam(stats, "rsf_vs_ctrl", f"{tag} s42 - RSF base s42") if tag != "base" else {}
        L.append(f"- {lab}: {one(k)}" + (f"; vs RSF base: {sh(stats, 'rsf_vs_ctrl', f'{tag} s42 - RSF base s42', ('m3', 'fad'))}"
                                          if c else "") + (f"; 26f naming-rule conditions: {labels[tag]}" if tag in labels else ""))
    L += ["", "### Cross-matched regularization (26f B; XM on RTX 5070 Ti, formal on RTX 5090, s42)", ""]
    for tag, (_, lab) in XM.items():
        L.append(f"- {lab}: {one(f'xm_{tag}_s42')}; XM − formal, cross-card: raw "
                 f"{sh(stats, 'xm_vs_formal', f'{tag} s42: XM - formal', ('m3', 'fad'))}; DiD "
                 f"{sh(stats, 'xm_vs_formal_did', f'{tag} s42: (XM - own Base) - (formal - its Base)', ('m3', 'fad'))}; "
                 f"s42 sensitivity comparison (A3.3(iii)): {xm_sens(stats, tag)[1]}")
    L.append(f"- {XM_BOUNDS}")
    L += ["", "### Adaptive Reference V2 (26g; RTX 5070 Ti, s42)", ""]
    ver = (res.get("ar2") or {}).get("verdicts", {})
    for tag, lab in AR2.items():
        k = f"ar2_{tag}_s42"
        L.append(f"- {lab}: {one(k)}; G1–G3 (pinned gate script, descriptive): {ver.get(k) or 'n/a'}; gate "
                 f"{AR2_GATES[tag]}: {gates.get(AR2_GATES[tag], '?')}")
    L += ["", "### Matched-shape regularization (26i; RTX 5090, s42)", ""]
    for pair, x, n in REG_PAIRS:
        L.append(f"- {REG[x][0]} − {REG[n][0]}: {sh(stats, 'reg_pairs', f'{pair} s42: {x} - {n}', ('m3', 'fad', 'clap'))}"
                 + (f"; gate {REG_GATES[pair]}: {gates.get(REG_GATES[pair], '?')}" if pair in REG_GATES else
                    f"; G1 HOLD check: {(res.get('reg') or {}).get('G1_hold_check_s42', 'n/a')}"))
    L += ["", "### Rubric port (26i; s42)", ""]
    for k in ("rubb_ws2", "rub_r32a64g_s42", "rub_k40s3_s42", "rub_ema09_s42", "rub_ema09raw_s42", "rubb_5090",
              "rub_pilot25", "rub_pilot25raw", "rub_full", "rub_fullraw"):
        L.append(f"- {meta[k]['label']}: " + (str(meta[k]["state"]).lower() if meta[k]["group"] == "base_rub4030"
                                               else one(k)))
    L.append(f"- gate {RUB_GATE}: {gates.get(RUB_GATE, '?')}")
    L += ["", "### Seed replication (26j)", "",
          f"- comparisons with all three seeds available: {res.get('w26j_comparisons_with_3_seeds', 0)} (table "
          "w26j_replication: per-seed Δ, mean, same sign k/n; no significance claim; the raw and DiD versions of a "
          "cross-card comparison count separately)"]
    errs = list(res.get("errors", []))
    L += ["", "Newer-wave (26f–26j) stage errors: " + ("; ".join(errs) if errs else "none"), ""]
    return L
