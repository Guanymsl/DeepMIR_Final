"""Score the XM DDPO runs against XM_EPS_PREREG.md exactly as committed in 2fab3da (read-only, CPU).

Usage (lab CPU node, pytorch container; every path is an argument):
    python xm_score.py --root <EXPR4_ROOT> --out <OUT_DIR> [--formal-check]

What it does
  * For each pre-registered XM DDPO item ext/P2_XM_ddpo_b903em6_s{42,43,44}: reads ext/<ITEM>/STATUS.json. Only items
    whose state is PASS are measured. Nothing is written next to the runs.
  * Measures, with the definitions of real/drift_geometry.py and real/adam_state_probe.py (unchanged):
      d      = ||theta_200 - theta_0||  over every tensor of state["lora"] (float64)
      R      = d^2 / d_n^2,  d_n^2 = C_N200 * lr^2 * 200 * N   (C_N200 = 1.035 as written in the prereg)
      Phi    = mean over r in {50, 100, 150, 200} of E_i[phi_i],  phi_i = (sqrt(v_hat_i) / (sqrt(v_hat_i) + eps))^2,
               v_hat bias-corrected with the saved step
      P_eps  = Phi / .980,   rho = R / P_eps
      f10    = fraction of coordinates with sqrt(v_hat) < 10 eps at r200
      kappa  = mean |m_hat / (sqrt(v_hat) + eps)| at r200;  kappa_hat = .181 * E_i[sqrt(phi_i)] at r200
  * Applies the decision table of prereg section 3 per seed and the majority rule (>= 2 of 3 seeds; with only 2
    seeds, 2/2), plus the secondary checks (b)-(e). Thresholds are the literal numbers of the committed prereg; the
    test tests/test_xm_score.py re-reads the committed file and asserts equality.
  * --formal-check also measures the three formal DDPO runs with the same code and compares rho with the prereg's
    formal values (.987 / .970 / .977): a self-check of the measurement path, not part of the verdict.
Outputs: <OUT_DIR>/xm_eps_verdict.json and <OUT_DIR>/XM_EPS_VERDICT.md. Exit code 0 also when the verdict is pending.
Dependencies: python3, numpy is not needed; torch only to read the checkpoints (imported lazily).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

PREREG_COMMIT = "2fab3da"
PREREG_PATH = "notes/math_analysis_20261222/XM_EPS_PREREG.md"
PREREG_BLOB_SHA1 = "f2aee87df608ad544559390f2185796821df3373"   # git rev-parse 2fab3da:<PREREG_PATH>

# ------------------------------------------------------------------ constants written in the prereg (section 1)
SEEDS = (42, 43, 44)
ITEM_FMT = "P2_XM_ddpo_b903em6_s{seed}"
KL_BETA_XM = 9.03e-4
LR = 6e-4
T_UPDATES = 200
EPS = 1e-8
BETAS = (0.9, 0.999)
N_PARAMS = 5_505_024
C_N200 = 1.035
D_N = 20.25                       # sqrt(C_N200 * LR^2 * T * N), stated in the prereg
PHI_MC = 0.980
KAPPA_COEF = 0.181                # kappa_hat = .181 * E_i[sqrt(phi_i)] (prereg table; see note in verdict)
PHI_ROUNDS = (50, 100, 150, 200)

# formal references (prereg section 1 table), per seed
FORMAL_D = {42: 17.61, 43: 17.50, 44: 17.65}
FORMAL_PHI = {42: 0.751, 43: 0.755, 44: 0.762}
FORMAL_RHO = {42: 0.987, 43: 0.970, 44: 0.977}
# f10 per seed is not printed per seed in the prereg (only the range 40.5-42.8 %); these are the r200 values of
# real/data/adam_state_probe.json as committed in 2fab3da (ddpo_s42_formal / ddpo_s43 / ddpo_s44), whose min / max are
# the prereg's 40.5 % / 42.8 %.
FORMAL_F10 = {42: 0.4275565445423126, 43: 0.42716944217681885, 44: 0.4050096869468689}
FORMAL_RUN_REL = {42: "runs/ddpo", 43: "ext/P2_DDPO_formal_s43_u600/run", 44: "ext/P2_DDPO_formal_s44_u600/run"}

# ------------------------------------------------------------------ thresholds (prereg sections 2 and 3)
RHO_EPS_LO, RHO_EPS_HI = 0.93, 1.02          # [.93, 1.02]   H_eps supported
RHO_PARTIAL_HI = 1.10                        # (1.02, 1.10]  partial
RHO_KL = 1.20                                # (1.10, 1.20) insufficient;  >= 1.20 and d in [19.5, 21.9]: H_KL
D_KL_LO, D_KL_HI = 19.5, 21.9
RHO_B_LO, RHO_B_HI = 0.95, 1.05              # (b) consistency check
C_PHI_REL = 0.05                             # (c) premise |Phi_XM / Phi_formal - 1| <= 5 %
C_D_LO, C_D_HI = 16.9, 18.4                  # (c) then d_XM in [16.9, 18.4]
D_PHI_SLACK = 0.02                           # (d) Phi_XM <= Phi_formal + .02
D_F10_SLACK = 0.02                           # (d) f10_XM >= f10_formal - 2 percentage points
D_D_FACTOR = 1.03                            # (d) d_XM <= 1.03 d_formal
E_KAPPA_LO, E_KAPPA_HI = 0.97, 1.40          # (e) report only
MAJ_OF_3, MAJ_OF_2 = 2, 2

CATS = {
    "H_EPS_SUPPORTED": "H_eps 支持；KL 的額外收縮 ≤ 約 3%",
    "PARTIAL": "部分：eps 仍是主要因素，β 相關的拉力另有約 2–10%",
    "H_EPS_INSUFFICIENT": "H_eps 不足：≥ 10% 來自 β 相關的拉力；H_KL 也未達門檻",
    "H_KL_SUPPORTED": "H_KL 支持；H_eps 被否證",
    "EXTRA_NON_BETA_SHRINK": "還有 eps 以外、與 β 無關的額外收縮；H_eps 不完整（方向與 KL 相反）",
    "UNCLASSIFIED": "ρ ≥ 1.20 但 d 不在 [19.5, 21.9]：預註冊表未涵蓋，不判讀",
}
FAIL_STATES = ("FAIL", "FAILED", "ERROR", "CANCELLED", "TIMEOUT", "BLOCKED", "SKIPPED", "ABANDONED")


def classify(rho: float, d: float) -> str:
    """Prereg section 3 table (one seed). Interval ends exactly as written: [.93, 1.02], (1.02, 1.10], (1.10, 1.20)."""
    if rho < RHO_EPS_LO:
        return "EXTRA_NON_BETA_SHRINK"
    if rho <= RHO_EPS_HI:
        return "H_EPS_SUPPORTED"
    if rho <= RHO_PARTIAL_HI:
        return "PARTIAL"
    if rho < RHO_KL:
        return "H_EPS_INSUFFICIENT"
    if D_KL_LO <= d <= D_KL_HI:
        return "H_KL_SUPPORTED"
    return "UNCLASSIFIED"


def majority(cats: list[str], n_expected: int = 3) -> dict:
    """>= 2 of 3 seeds in one category; with only 2 seeds, 2/2; otherwise PENDING (待決)."""
    n = len(cats)
    counts = {c: cats.count(c) for c in set(cats)}
    top = max(counts.items(), key=lambda kv: kv[1]) if counts else (None, 0)
    if n >= 3:
        ok = top[1] >= MAJ_OF_3
    elif n == 2:
        ok = top[1] >= MAJ_OF_2
    else:
        ok = False
    return {"n_seeds": n, "counts": counts, "verdict": top[0] if ok else "PENDING",
            "rule": ">= 2/3 seeds" if n >= 3 else ("2/2 seeds" if n == 2 else "fewer than 2 seeds")}


def secondary(seed: int, m: dict) -> dict:
    rho, d, phi, f10 = m["rho"], m["d"], m["Phi"], m["f10"]
    out = {"b_rho_in_[.95,1.05]": RHO_B_LO <= rho <= RHO_B_HI}
    prem_c = abs(phi / FORMAL_PHI[seed] - 1.0) <= C_PHI_REL
    out["c_premise_Phi_within_5pct"] = prem_c
    out["c_d_in_[16.9,18.4]"] = (C_D_LO <= d <= C_D_HI) if prem_c else None
    d1 = phi <= FORMAL_PHI[seed] + D_PHI_SLACK
    d2 = f10 >= FORMAL_F10[seed] - D_F10_SLACK
    d3 = d <= D_D_FACTOR * FORMAL_D[seed]
    out["d_Phi_le_formal+.02"], out["d_f10_ge_formal-2pp"], out["d_d_le_1.03_formal"] = d1, d2, d3
    out["d_all_hold"] = d1 and d2 and d3
    out["d_note"] = ("(d) 不成立時只否證「每座標 KL 梯度與 policy 梯度不相關」這個前提，不否證 (a)"
                     if not out["d_all_hold"] else "")
    kr = m["kappa_measured"] / m["kappa_hat"] if m["kappa_hat"] else None
    out["e_kappa_ratio"] = kr
    out["e_kappa_ratio_in_[.97,1.40]_report_only"] = (E_KAPPA_LO <= kr <= E_KAPPA_HI) if kr is not None else None
    return out


# ------------------------------------------------------------------ measurement (torch only here)
def _load(p: Path):
    import torch
    torch.set_num_threads(2)
    return torch.load(p, map_location="cpu", weights_only=False)


def _flat(lora: dict, keys):
    import torch
    return torch.cat([lora[k].detach().float().double().reshape(-1) for k in keys])


def _adam_global(state: dict) -> dict:
    """Same per-coordinate statistics as adam_state_probe.summarize (global part only)."""
    import torch
    opt = state["optimizer"]
    g = opt["param_groups"][0]
    ids = [i for grp in opt["param_groups"] for i in grp["params"]]
    b1, b2 = g["betas"]
    eps = g["eps"]
    svs, us, t = [], [], None
    for i in ids:
        st = opt["state"].get(i)
        if st is None:
            continue
        t = float(st["step"])
        mh = st["exp_avg"].double() / (1 - b1 ** t)
        vh = st["exp_avg_sq"].double() / (1 - b2 ** t)
        sv = vh.sqrt().reshape(-1)
        svs.append(sv)
        us.append(mh.reshape(-1) / (sv + eps))
    SV, U = torch.cat(svs), torch.cat(us)
    return {"eps_shrink": float(((SV / (SV + eps)) ** 2).mean()), "E_sqrt_phi": float((SV / (SV + eps)).mean()),
            "frac_sqrtv_lt_10eps": float((SV < 10 * eps).float().mean()), "abs_u_mean": float(U.abs().mean()),
            "eps": float(eps), "betas": [float(b1), float(b2)], "lr": float(g["lr"]), "step": t,
            "weight_decay": g.get("weight_decay"), "n_state": int(SV.numel())}


def _kl_beta(run_dir: Path):
    for p in (run_dir / "resolved_config.yaml", run_dir.parent / "resolved_config.yaml"):
        if p.exists():
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                mm = re.match(r"^\s*kl_beta\s*:\s*([-+0-9.eE]+)\s*$", line)
                if mm:
                    return float(mm.group(1))
    return None


def measure_run(run_dir: Path) -> dict:
    ck = run_dir / "checkpoints"
    need = [0] + list(PHI_ROUNDS)
    miss = [r for r in need if not (ck / f"round_{r:03d}" / "state.pt").exists()]
    if miss:
        return {"error": f"missing checkpoints {miss}"}
    s0 = _load(ck / "round_000" / "state.pt")
    keys = list(s0["lora"].keys())
    th0 = _flat(s0["lora"], keys)
    del s0
    per_round = {}
    d = None
    for r in PHI_ROUNDS:
        s = _load(ck / f"round_{r:03d}" / "state.pt")
        per_round[r] = _adam_global(s)
        if r == T_UPDATES:
            d = float((_flat(s["lora"], keys) - th0).norm())
        del s
    last = per_round[T_UPDATES]
    n = int(th0.numel())
    dn2 = C_N200 * last["lr"] ** 2 * T_UPDATES * n
    phi = sum(per_round[r]["eps_shrink"] for r in PHI_ROUNDS) / len(PHI_ROUNDS)
    R = d * d / dn2
    p_eps = phi / PHI_MC
    m = {"d": d, "N": n, "d_n": math.sqrt(dn2), "R": R, "Phi": phi, "P_eps": p_eps, "rho": R / p_eps,
         "f10": last["frac_sqrtv_lt_10eps"], "kappa_measured": last["abs_u_mean"],
         "E_sqrt_phi_r200": last["E_sqrt_phi"], "kappa_hat": KAPPA_COEF * last["E_sqrt_phi"],
         "per_round_eps_shrink": {str(r): per_round[r]["eps_shrink"] for r in PHI_ROUNDS},
         "optimizer": {k: last[k] for k in ("eps", "betas", "lr", "step", "weight_decay", "n_state")},
         "kl_beta": _kl_beta(run_dir)}
    return m


def config_checks(m: dict, kl_expected: float | None) -> list[str]:
    bad = []
    o = m["optimizer"]
    if abs(o["eps"] - EPS) > 1e-15:
        bad.append(f"eps {o['eps']} != {EPS}")
    if abs(o["lr"] - LR) > 1e-12:
        bad.append(f"lr {o['lr']} != {LR}")
    if int(round(o["step"] or -1)) != T_UPDATES:
        bad.append(f"step {o['step']} != {T_UPDATES}")
    if [round(b, 6) for b in o["betas"]] != list(BETAS):
        bad.append(f"betas {o['betas']} != {BETAS}")
    if m["N"] != N_PARAMS:
        bad.append(f"N {m['N']} != {N_PARAMS}")
    if kl_expected is not None and (m["kl_beta"] is None or abs(m["kl_beta"] - kl_expected) > 1e-9):
        bad.append(f"kl_beta {m['kl_beta']} != {kl_expected}")
    return bad


def item_state(item_dir: Path):
    p = item_dir / "STATUS.json"
    if not item_dir.is_dir():
        return "ABSENT"
    if not p.exists():
        return "NO_STATUS"
    try:
        return str(json.load(open(p, encoding="utf-8")).get("state", "UNKNOWN"))
    except Exception as e:  # noqa: BLE001
        return f"UNREADABLE:{type(e).__name__}"


def score(root: Path, formal_check: bool = False) -> dict:
    t0 = time.time()
    res = {"prereg": {"commit": PREREG_COMMIT, "path": PREREG_PATH, "blob_sha1": PREREG_BLOB_SHA1},
           "scored_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seeds": {}, "label": "【實證】"}
    cats, terminal = [], 0
    for seed in SEEDS:
        item = ITEM_FMT.format(seed=seed)
        idir = root / "ext" / item
        st = item_state(idir)
        rec = {"item": item, "status": st}
        if st != "PASS":
            if any(f in st.upper() for f in FAIL_STATES):
                terminal += 1
                rec["counted"] = False
                rec["why"] = "terminal non-PASS state: excluded"
            else:
                rec["counted"] = False
                rec["why"] = "not finished"
            res["seeds"][str(seed)] = rec
            continue
        terminal += 1
        m = measure_run(idir / "run")
        if "error" in m:
            rec.update({"counted": False, "why": m["error"]})
            res["seeds"][str(seed)] = rec
            continue
        bad = config_checks(m, KL_BETA_XM)
        rec["measured"] = m
        rec["config_mismatch"] = bad
        if bad:
            rec.update({"counted": False, "why": "configuration differs from the prereg: " + "; ".join(bad)})
            res["seeds"][str(seed)] = rec
            continue
        c = classify(m["rho"], m["d"])
        rec.update({"counted": True, "category": c, "reading": CATS[c], "secondary": secondary(seed, m)})
        cats.append(c)
        res["seeds"][str(seed)] = rec
    maj = majority(cats)
    maj["final"] = terminal == len(SEEDS)
    if not maj["final"] and maj["verdict"] != "PENDING":
        maj["note"] = "provisional: at least one seed is not finished; the prereg rule is applied to finished seeds"
    maj["reading"] = CATS.get(maj["verdict"], "待決")
    res["verdict"] = maj
    if formal_check:
        fc = {}
        for seed, rel in FORMAL_RUN_REL.items():
            m = measure_run(root / rel)
            if "error" not in m:
                m["rho_prereg"] = FORMAL_RHO[seed]
                m["abs_diff_rho"] = abs(m["rho"] - FORMAL_RHO[seed])
                m["config_mismatch"] = config_checks(m, None)
                m["category_if_scored"] = classify(m["rho"], m["d"])
            fc[str(seed)] = m
        res["formal_check"] = fc
    res["notes"] = [
        "kappa_hat uses the prereg's literal coefficient .181 (the raw MC consistency); q1_ladder.py's kappa0 is "
        ".1833 (= .181 / sqrt(.980)). (e) is report-only, so this does not affect any verdict.",
        "One-step-per-checkpoint statistics; Phi averages r50-r200 as written. test100 is not used.",
    ]
    res["seconds"] = time.time() - t0
    return res


def write_md(res: dict, path: Path) -> None:
    v = res["verdict"]
    L = ["# XM DDPO eps 預註冊計分（自動產生）", "",
         f"- 預註冊：`{res['prereg']['path']}` @ {res['prereg']['commit']}（blob {res['prereg']['blob_sha1'][:12]}）",
         f"- 計分時間（UTC）：{res['scored_utc']}　標籤：{res['label']}",
         f"- **判定：{v['verdict']}**（{v['reading']}）；規則 {v['rule']}；計入 seed 數 {v['n_seeds']}；"
         f"final = {v['final']}" + (f"；{v['note']}" if v.get("note") else ""), "",
         "| seed | status | d | R | Φ | P_eps | ρ | f10 | κ̄/κ̂ | 類別 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s, rec in res["seeds"].items():
        m = rec.get("measured")
        if m and rec.get("counted"):
            kr = rec["secondary"]["e_kappa_ratio"]
            L.append(f"| s{s} | {rec['status']} | {m['d']:.3f} | {m['R']:.4f} | {m['Phi']:.4f} | {m['P_eps']:.4f} | "
                     f"{m['rho']:.4f} | {m['f10']:.4f} | {kr:.3f} | {rec['category']} |")
        else:
            L.append(f"| s{s} | {rec['status']} | | | | | | | | 未計入：{rec.get('why', '')} |")
    L += ["", "次要檢查（不改變判定）："]
    for s, rec in res["seeds"].items():
        if rec.get("counted"):
            sc = rec["secondary"]
            L.append(f"- s{s}: (b) {sc['b_rho_in_[.95,1.05]']}; (c) 前提 {sc['c_premise_Phi_within_5pct']} → "
                     f"{sc['c_d_in_[16.9,18.4]']}; (d) Φ {sc['d_Phi_le_formal+.02']} / f10 {sc['d_f10_ge_formal-2pp']} / "
                     f"d {sc['d_d_le_1.03_formal']}; (e) 只報告 {sc['e_kappa_ratio_in_[.97,1.40]_report_only']}")
    if "formal_check" in res:
        L += ["", "量測路徑自我檢查（formal DDPO，與預註冊 ρ 比較）："]
        for s, m in res["formal_check"].items():
            if "error" in m:
                L.append(f"- s{s}: {m['error']}")
            else:
                L.append(f"- s{s}: ρ = {m['rho']:.4f}（預註冊 {m['rho_prereg']}，差 {m['abs_diff_rho']:.4f}）")
    L += ["", "註：" + " ".join(res["notes"])]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, help="Expr4 results root (contains ext/ and runs/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--formal-check", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = score(Path(a.root), a.formal_check)
    json.dump(res, open(out / "xm_eps_verdict.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    write_md(res, out / "XM_EPS_VERDICT.md")
    print(json.dumps({"verdict": res["verdict"]["verdict"], "final": res["verdict"]["final"],
                      "n_seeds": res["verdict"]["n_seeds"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
