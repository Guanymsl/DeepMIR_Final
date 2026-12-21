"""`rubric_pilot_gate` (ANALYSIS ONLY, CPU, no training / generation): the mechanical pilot gate of
ext/docs/PHASE2X_RUBRIC_PREREG.md section 5. Reads the accepted outputs of the 25-update pilot of the full Rubric recipe
and of the same-card Base EVD at the same sampler, writes RUBRIC_GATE.json and returns

  PASS                         every gate item holds -> the full arm (after: [this item]) may start;
  failed scientific_gate_not_qualified   inputs valid, a gate item fails -> the full arm never starts;
  failed gate_input_<name>     an input is missing / not accepted / inconsistent -> the full arm never starts.

Gate items (all thresholds fixed in the prereg before any pilot result; none may be relaxed):
  G1 integrity   pilot STATUS PASS (not mock, not limited), rounds = 25, every on-policy reference_deviation finite;
                 raw and EMA EVD complete on the same D100 prompts as the Base EVD; pilot and Base on the same card.
  G2 drift       effective LoRA displacement of the raw round-25 LoRA, D = sqrt(sum_m ||(alpha / r) B_m A_m||_F^2),
                 linearly projected to the 125-update budget: D(25) * 125 / 25 <= D_EDGE = 3.314 (the approx arm's
                 D at update 50, its last checkpoint before the collapse; same formula, RTX 5070 Ti).
  G3 on-policy   mean reference_deviation over updates 16-25 <= REFDEV_MAX = 9.14e-4 (half of the approx arm's
                 1.829e-3 over the same updates; the collapsed lr-3e-4 arms approx / LOO-groupstd / LOO-cref1e4 are
                 all >= 1.83e-3, formal / LOO-lr1e4 / LOO-ts4 are <= 6.4e-4).
  G4 quality     for the raw AND the EMA weights versus the Base EVD (paired D100, point estimates, the GQ margins of
                 ext/phase2_quality_gate.quality(strict=False), unchanged): dCLAP >= -0.01, dFAD <= +0.5,
                 dKL-PaSST <= +0.05.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import common as C

PILOT_ROUNDS = 25
BUDGET_ROUNDS = 125
D_EDGE = 3.314
REFDEV_WINDOW = (16, 25)
REFDEV_MAX = 9.14e-4
EXP_KEYS = {"id", "type", "question", "pilot", "base_evd", "expected", "minutes_estimate", "controller", "label",
            "notes"}


def effective_displacement(lora: dict, scale: float) -> float:
    """D = scale * sqrt(sum_m ||B_m A_m||_F^2) with ||B A||_F^2 = tr((B^T B)(A A^T)) in float64 (B0 = 0, so this is
    the change of the adapted weights from the initial policy)."""
    import torch
    A = {k.replace("lora_A", "@"): v for k, v in lora.items() if "lora_A" in k}
    B = {k.replace("lora_B", "@"): v for k, v in lora.items() if "lora_B" in k}
    if not A or set(A) != set(B):
        raise ValueError(f"LoRA state without matching lora_A / lora_B pairs ({len(A)} A, {len(B)} B)")
    tot = 0.0
    for k in sorted(A):
        a, b = A[k].detach().double().cpu(), B[k].detach().double().cpu()
        tot += float(torch.trace((b.t() @ b) @ (a @ a.t())))
    return float(scale) * math.sqrt(max(tot, 0.0))


def _accepted(root: Path, name: str, problems: list) -> dict:
    st = C.read_json(root / "ext" / name / "STATUS.json") or {}
    if st.get("state") != "PASS" or st.get("mock_rm") is not False or st.get("limited") or st.get("failed"):
        problems.append(f"{name}_not_accepted")
    return st


def _evd(out: Path, rec_path: Path, problems: list, tag: str) -> tuple[dict, dict, dict] | None:
    """(per-prompt rows keyed by prompt_id, set group, EVD record) of an EVD folder; sha256-checked."""
    rec = C.read_json(rec_path)
    if not rec:
        problems.append(f"{tag}_evd_missing")
        return None
    pc, sm = out / rec.get("per_clip_path", ""), out / rec.get("set_metrics_path", "")
    if not pc.is_file() or C.sha256_file(pc) != rec.get("per_clip_sha256") or not sm.is_file() or \
            C.sha256_file(sm) != rec.get("set_metrics_sha256"):
        problems.append(f"{tag}_evd_files")
        return None
    rows = C.read_csv(pc)
    by = {}
    for r in rows:
        if int(r["k"]) != 0 or float(r["cfg_scale"]) != 1.0 or int(r["steps"]) != int(rec.get("steps", -1)):
            continue
        if r["prompt_id"] in by:
            problems.append(f"{tag}_evd_duplicate_prompt")
            return None
        by[r["prompt_id"]] = r
    groups = C.read_json(sm) or {}
    if len(groups) != 1:
        problems.append(f"{tag}_evd_groups")
        return None
    return by, next(iter(groups.values())), rec


def _deltas(arm: tuple, base: tuple) -> dict:
    a, ga, _ = arm
    b, gb, _ = base
    ids = sorted(b)
    out = {}
    for m in ("m3", "clap", "kl_passt"):
        va = np.array([float(a[i][m]) for i in ids])
        vb = np.array([float(b[i][m]) for i in ids])
        if not (np.isfinite(va).all() and np.isfinite(vb).all()):
            raise ValueError(f"non-finite {m}")
        out[m] = {"delta": float(va.mean() - vb.mean()), "arm": float(va.mean()), "base": float(vb.mean()),
                  "ci95": None}
    fa, fb = ga.get("fad"), gb.get("fad")
    if fa is None or fb is None or not (math.isfinite(float(fa)) and math.isfinite(float(fb))):
        raise ValueError("FAD missing or non-finite")
    out["fad"] = {"delta": float(fa) - float(fb), "arm": float(fa), "base": float(fb), "ci95": None}
    return out


def evaluate(root: Path, pilot: str, base_evd: str) -> dict:
    """The gate record (no side effects). decision PASS | NOT_QUALIFIED | INVALID_INPUT."""
    import torch
    import train as T
    problems, items = [], {}
    st = _accepted(root, pilot, problems)
    bst = _accepted(root, base_evd, problems)
    res = st.get("result") or {}
    rd = root / "ext" / pilot / "run"
    tst = C.read_json(rd / "STATUS.json") or {}
    if int(tst.get("rounds_done") or -1) != PILOT_ROUNDS or tst.get("state") != "PASS" or \
            int(tst.get("optimizer_steps") or -1) != PILOT_ROUNDS:
        problems.append("pilot_rounds")
    ew = res.get("eval_weights") or {}
    if (ew.get("primary"), ew.get("second")) != ("ema", "raw"):
        problems.append("pilot_eval_weights")
    rows = C.read_csv(rd / "training_log.csv") if (rd / "training_log.csv").is_file() else []
    refdev = {}
    for r in rows:
        try:
            refdev[int(r["round"])] = float(r["reference_deviation"])
        except (KeyError, TypeError, ValueError):
            pass
    if sorted(refdev) != list(range(1, PILOT_ROUNDS + 1)) or not all(math.isfinite(v) for v in refdev.values()):
        problems.append("pilot_refdev_rows")
    ck = rd / "checkpoints" / T.ckpt_name(PILOT_ROUNDS)
    meta = T.complete_checkpoint(ck) if ck.is_dir() else None
    if not meta or (tst.get("checkpoints") or {}).get(T.ckpt_name(PILOT_ROUNDS)) != meta.get("state_sha256"):
        problems.append("pilot_checkpoint")
    out_p, out_b = root / "ext" / pilot, root / "ext" / base_evd
    ev = {"ema": _evd(out_p, rd / "evd" / "EVD_COMPLETE.json", problems, "pilot_ema"),
          "raw": _evd(out_p, rd / "evd_raw" / "EVD_COMPLETE.json", problems, "pilot_raw")}
    base = _evd(out_b, out_b / "evd" / "EVD_COMPLETE.json", problems, "base")
    for tag, e in ev.items():
        if e is not None and e[2].get("weights") != tag:
            problems.append(f"pilot_{tag}_weights_label")
    if base is not None and all(e is not None for e in ev.values()):
        ids = sorted(base[0])
        if len(ids) != 100 or any(sorted(e[0]) != ids for e in ev.values()):
            problems.append("cohort_not_paired_d100")
        samp = {(e[2].get("steps"), float(e[2].get("shift", -1))) for e in (*ev.values(), base)}
        if samp != {_resolved_sampler(root, pilot)}:
            problems.append("sampler_differs")
        gpus = {str(st.get("gpu")), str(bst.get("gpu"))}
        if len(gpus) != 1:
            problems.append("card_differs")
    rec = {"pilot": pilot, "base_evd": base_evd, "thresholds": {
        "pilot_rounds": PILOT_ROUNDS, "budget_rounds": BUDGET_ROUNDS, "d_edge": D_EDGE,
        "refdev_window": list(REFDEV_WINDOW), "refdev_max": REFDEV_MAX,
        "gq_margins": {"clap_min": -.01, "fad_max": .5, "kl_passt_max": .05}}}
    if problems:
        return dict(rec, decision="INVALID_INPUT", problems=sorted(set(problems)), items=items)
    items["G1_integrity"] = {"pass": True}
    sd = torch.load(ck / "state.pt", map_location="cpu", weights_only=False)
    r_, a_ = _lora_ra(root, pilot, sd)
    D = effective_displacement(sd["lora"], a_ / r_)
    proj = D * BUDGET_ROUNDS / PILOT_ROUNDS
    items["G2_drift"] = {"pass": bool(proj <= D_EDGE), "D_round25": D, "projected_D_round125": proj,
                         "alpha_over_r": a_ / r_, "lora_r": r_, "lora_alpha": a_}
    lo, hi = REFDEV_WINDOW
    w = float(np.mean([refdev[i] for i in range(lo, hi + 1)]))
    items["G3_onpolicy_refdev"] = {"pass": bool(w <= REFDEV_MAX), "mean": w}
    from ext.phase2_quality_gate import quality
    q = {}
    for tag in ("raw", "ema"):
        m = _deltas(ev[tag], base)
        q[tag] = {"pass": bool(quality(m, strict=False)), "metrics": m}
    items["G4_quality"] = {"pass": all(v["pass"] for v in q.values()), **q}
    ok = all(v["pass"] for v in items.values())
    return dict(rec, decision="PASS" if ok else "NOT_QUALIFIED", problems=[], items=items)


def _resolved_sampler(root: Path, pilot: str) -> tuple[int, float] | None:
    """(steps, shift) of the pilot's resolved training config (run/resolved_config.yaml)."""
    import yaml
    p = root / "ext" / pilot / "run" / "resolved_config.yaml"
    if not p.is_file():
        return None
    a = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("train", {}).get("acestep") or {}
    return (int(a["steps"]), float(a["shift"])) if "steps" in a and "shift" in a else None


def _lora_ra(root: Path, pilot: str, sd: dict) -> tuple[int, int]:
    """LoRA r / alpha of the pilot from its resolved config (run/resolved_config.yaml, train fingerprint header checked
    against the checkpoint), cross-checked with the live lora_A ranks."""
    import yaml
    p = root / "ext" / pilot / "run" / "resolved_config.yaml"
    text = p.read_text(encoding="utf-8")
    cfg = yaml.safe_load(text)
    lc = cfg["train"]["lora"]
    r, a = int(lc["r"]), int(lc["alpha"])
    ranks = {int(v.shape[0]) for k, v in sd["lora"].items() if "lora_A" in k}
    if ranks != {r}:
        raise ValueError(f"checkpoint LoRA ranks {sorted(ranks)} != resolved r {r}")
    if sd.get("fingerprint") and sd["fingerprint"] not in text.splitlines()[0]:
        raise ValueError("pilot resolved config does not carry the checkpoint's train fingerprint")
    return r, a


def run(cfg: dict, exp: dict, out, log=print) -> dict:
    from ext import result
    unknown = sorted(set(exp) - EXP_KEYS)
    if unknown:
        raise ValueError(f"{exp.get('id')}: unknown rubric_pilot_gate key(s) {unknown}")
    if exp.get("expected") is not None and dict(exp["expected"]) != {"gate_items": 4}:
        raise ValueError(f"{exp.get('id')}: YAML expected {exp['expected']} != {{'gate_items': 4}}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    root = C.root(cfg)
    rec = evaluate(root, str(exp["pilot"]), str(exp["base_evd"]))
    C.write_json(out / "RUBRIC_GATE.json", rec)
    log(f"{exp.get('id')}: rubric pilot gate {rec['decision']} {rec.get('problems') or ''}")
    if rec["decision"] == "PASS":
        failed = []
    elif rec["decision"] == "NOT_QUALIFIED":
        failed = ["scientific_gate_not_qualified"]
    else:
        failed = [f"gate_input_{p}" for p in rec["problems"]]
    n = len(rec["items"]) if rec["decision"] != "INVALID_INPUT" else 0
    return result(counts={"gate_items": n}, expected={"gate_items": 4}, failed=failed,
                  notes=["analysis only (CPU): no training, no generation"], outputs=[out / "RUBRIC_GATE.json"],
                  decision=rec["decision"])
