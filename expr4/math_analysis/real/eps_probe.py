"""Phase 3 read-only probe of the saved AdamW state: eps counterfactuals, LoRA A/B anatomy, weight-space geometry.

Usage (lab CPU node, pytorch container, 2 threads, <= 3 GiB):
    python eps_probe.py --root <EXPR4_ROOT> --out <OUT_DIR> [--mem-gib 3]
Checkpoints are memory-mapped and read one at a time; a guard thread stops the job (exit 3) if the node's MemAvailable
< 25 % of MemTotal or this process's RSS exceeds --mem-gib (helpers shared with adam_sim_measured.py).

Per run (list below; XM and REG are excluded until their pre-registered predictions are scored) and checkpoint
r in {50, 100, 150, 200}, from exp_avg / exp_avg_sq / step (bias-corrected, betas and eps from the saved group):
  T1 eps counterfactual   u(e) = m_hat / (sqrt(v_hat) + e) for e in EPS_LIST (e = 0: u = m_hat / sqrt(v_hat), 0 where
                          v_hat = 0). Per group (A/B x self/cross x q/k/v/o), per layer and per module: sum u(e)^2,
                          <u(e), u(1e-8)>, #coordinates with sqrt(v_hat) < e, mean phi(e) = (sqrt(v)/(sqrt(v)+e))^2, and
                          the drift-reweighted factor sum dtheta_i^2 ((sqrt(v_i)+1e-8)/(sqrt(v_i)+e))^2. This is a
                          one-step counterfactual with the moments held fixed, not retraining.
  T2 model inputs         mean phi, mean phi * s^2 with s_i^2 = (m_hat_i^2 / v_hat_i - b) / (1 - b), b = (1-b1)/(1+b1)
                          (excess momentum consistency, no eps), the drift share carried by coordinates with
                          sqrt(v_hat) < eps and < 10 eps.
  T3 LoRA anatomy         per module: ||A||^2, ||B||^2, ||dA||^2, ||dB||^2, mean v_hat over A and over B, fraction of
                          sqrt(v_hat) < 10 eps; two-way decomposition of log10 sqrt(v_hat) (rows / columns) of A
                          (r x d_in) and B (d_out x r); column profiles of A at r200 (input channels) compared within a
                          run (k_A vs v_A of one layer, across layers) and across runs (same module).
  T4 weight-space         ||dW||^2 per group at r200 with dW = B A - B0 A0, and with the coordinates whose sqrt(v_hat) <
                          10 eps (at r200) reset to theta_0 (and the complement), to attribute weight change to
                          eps-limited vs active coordinates.
  T6 cross-run            weight-space cosines of dW (r200) between runs of one architecture (per module and total);
                          parameter-space cosines only within a theta_0 group.
Nothing is written next to the runs; one JSON goes to --out.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import torch

torch.set_num_threads(2)

RUNS = {
    "ddpo_s42_formal": "runs/ddpo", "ddpo_s42_R04": "ext/R04_ddpo_rep5090/runs/ddpo",
    "ddpo_s43": "ext/P2_DDPO_formal_s43_u600/run", "ddpo_s44": "ext/P2_DDPO_formal_s44_u600/run",
    "ddpo_s45": "ext/P2_DDPO_b04_s45/run", "ddpo_s46": "ext/P2_DDPO_b04_s46/run",
    "ddpo_b02_s42": "ext/P2_DDPO_kl02/run", "ddpo_b02_s43": "ext/P2_DDPO_kl02_s43/run",
    "ddpo_b02_s44": "ext/P2_DDPO_kl02_s44/run", "ddpo_b02_s45": "ext/P2_DDPO_b02_s45/run",
    "ddpo_b02_s46": "ext/P2_DDPO_b02_s46/run",
    "ddpo_lr3e4_s42": "ext/P2_DDPO_lr3e4/run", "ddpo_lr1e4_s42": "ext/P2_LR_ddpo_lr1e4_s42/run",
    "ddpo_lr4e5_s42": "ext/P2_LR_ddpo_lr4e5_s42/run",
    "nft_s42_formal": "runs/diffusion_nft", "nft_s42_R03": "ext/R03_nft_rep5090/runs/diffusion_nft",
    "nft_s43": "ext/P2_Q4_high_weak_s43_u200/run", "nft_s44": "ext/P2_Q4_high_weak_s44_u200/run",
    "nft_strong_s43": "ext/P2_Q4_high_strong_s43_u200/run", "nft_strong_s44": "ext/P2_Q4_high_strong_s44_u200/run",
    "v1_ddpo_s42": "ext/P2_V1D_ddpo_formal_s42/run", "v1_ddpo_s43": "ext/P2_V1D_ddpo_formal_s43/run",
    "v1_ddpo_s44": "ext/P2_V1D_ddpo_formal_s44/run",
    "v1_nft_s42": "ext/P2_V1_nft_formal_s42/run", "v1_nft_s43": "ext/P2_V1_nft_formal_s43/run",
    "v1_nft_s44": "ext/P2_V1_nft_formal_s44/run",
}
assert not any(("XM" in v or "REG" in v) for v in RUNS.values())
EPS_LIST = [0.0, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6]
EPS_REF = 1e-8
ROUNDS = [50, 100, 150, 200]
XRUN_KEEP = ("ddpo", "nft")          # runs kept for the cross-run weight-space cosines (all of the list)


def group_of(name):
    ab = "A" if "lora_A" in name else ("B" if "lora_B" in name else "?")
    att = "cross" if "cross" in name else "self"
    proj = "o"
    for key, lab in (("q_proj", "q"), ("to_q", "q"), ("k_proj", "k"), ("to_k", "k"), ("v_proj", "v"), ("to_v", "v")):
        if key in name:
            proj = lab
            break
    return ab, att, proj


def layer_of(name):
    m = re.search(r"\.(\d+)\.", name)
    return int(m.group(1)) if m else -1


def mod_key(name):
    ab, att, proj = group_of(name)
    return f"L{layer_of(name)}.{att}.{proj}"


def load(p):
    try:
        return torch.load(p, map_location="cpu", weights_only=False, mmap=True)
    except Exception:  # noqa: BLE001  (older zip formats cannot be memory-mapped)
        return torch.load(p, map_location="cpu", weights_only=False)


def twoway(x):
    """Fractions of the variance of a 2-D array explained by row means and by column means."""
    gm = x.mean()
    rm, cm = x.mean(1, keepdim=True), x.mean(0, keepdim=True)
    sst = float(((x - gm) ** 2).sum())
    if sst <= 0:
        return {"row": None, "col": None}
    return {"row": float(((rm - gm) ** 2).sum() * x.shape[1] / sst), "col": float(((cm - gm) ** 2).sum() * x.shape[0] / sst)}


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = float(a.norm() * b.norm())
    return float((a * b).sum()) / den if den > 0 else None


def new_acc():
    return {"n": 0, "u2": [0.0] * len(EPS_LIST), "uu": [0.0] * len(EPS_LIST), "lt": [0] * len(EPS_LIST),
            "phi": [0.0] * len(EPS_LIST), "cf": [0.0] * len(EPS_LIST), "d2": 0.0, "d2_lt_eps": 0.0, "d2_lt_10eps": 0.0,
            "phi_s2": 0.0, "s2": 0.0, "n_lt_10eps": 0}


def add(acc, sv, mh, d, b, eps_ref):
    acc["n"] += sv.numel()
    uref = mh / (sv + eps_ref)
    d2 = d * d
    acc["d2"] += float(d2.sum())
    acc["d2_lt_eps"] += float(d2[sv < eps_ref].sum())
    lt10 = sv < 10 * eps_ref
    acc["d2_lt_10eps"] += float(d2[lt10].sum())
    acc["n_lt_10eps"] += int(lt10.sum())
    pos = sv > 0
    c = torch.where(pos, (mh * mh) / torch.where(pos, sv * sv, torch.ones_like(sv)), torch.zeros_like(sv))
    s2 = (c - b) / (1 - b)
    phiref = (sv / (sv + eps_ref)) ** 2
    acc["phi_s2"] += float((phiref * s2).sum())
    acc["s2"] += float(s2.sum())
    for k, e in enumerate(EPS_LIST):
        if e == 0.0:
            u = torch.where(pos, mh / torch.where(pos, sv, torch.ones_like(sv)), torch.zeros_like(sv))
            ph = pos.double()
            ratio = torch.where(pos, (sv + eps_ref) / torch.where(pos, sv, torch.ones_like(sv)), torch.zeros_like(sv))
        else:
            u = mh / (sv + e)
            ph = (sv / (sv + e)) ** 2
            ratio = (sv + eps_ref) / (sv + e)
        acc["u2"][k] += float((u * u).sum())
        acc["uu"][k] += float((u * uref).sum())
        acc["lt"][k] += int((sv < e).sum()) if e > 0 else int((~pos).sum())
        acc["phi"][k] += float(ph.sum())
        acc["cf"][k] += float((d2 * ratio * ratio).sum())


def merge(dst, src):
    for k, v in src.items():
        if isinstance(v, list):
            dst[k] = [a + b for a, b in zip(dst[k], v)]
        else:
            dst[k] += v


def finish(acc):
    n = max(acc["n"], 1)
    k_ref = EPS_LIST.index(EPS_REF)
    out = {"n": acc["n"], "eps": EPS_LIST,
           "u_norm": [math.sqrt(x) for x in acc["u2"]],
           "u_norm_ratio_to_ref": [math.sqrt(x / acc["u2"][k_ref]) if acc["u2"][k_ref] > 0 else None for x in acc["u2"]],
           "cos_to_ref": [acc["uu"][k] / math.sqrt(acc["u2"][k] * acc["u2"][k_ref]) if acc["u2"][k] > 0 and acc["u2"][k_ref] > 0 else None
                          for k in range(len(EPS_LIST))],
           "frac_sqrtv_lt_e": [x / n for x in acc["lt"]], "mean_phi": [x / n for x in acc["phi"]],
           "drift_cf_ratio": [x / acc["d2"] if acc["d2"] > 0 else None for x in acc["cf"]],
           "d2": acc["d2"], "drift_share_lt_eps": acc["d2_lt_eps"] / acc["d2"] if acc["d2"] > 0 else None,
           "drift_share_lt_10eps": acc["d2_lt_10eps"] / acc["d2"] if acc["d2"] > 0 else None,
           "frac_lt_10eps": acc["n_lt_10eps"] / n, "mean_phi_s2": acc["phi_s2"] / n, "mean_s2": acc["s2"] / n}
    return out


def factors(LA, LB, LA0, LB0):
    """Factors (U, V) with dW = U V. B0 == 0 gives the rank-r form (B, A); otherwise rank 2r [B, -B0], [A; A0]."""
    if float(LB0.abs().max()) == 0.0:
        return LB.double(), LA.double()
    return torch.cat([LB.double(), -LB0.double()], 1), torch.cat([LA.double(), LA0.double()], 0)


def gram(U1, V1, U2, V2):
    return float(torch.trace((U1.T @ U2) @ (V2 @ V1.T)))


def probe_run(label, rd, out_prof, out_fac):
    ck = rd / "checkpoints"
    rounds = [r for r in ROUNDS if (ck / f"round_{r:03d}" / "state.pt").exists()]
    if not (ck / "round_000" / "state.pt").exists() or not rounds:
        return None
    s0 = load(ck / "round_000" / "state.pt")
    L0 = {k: v.detach().float().clone() for k, v in s0["lora"].items()}
    del s0
    keys = list(L0.keys())
    mods = {}
    for k in keys:
        ab = group_of(k)[0]
        mods.setdefault(mod_key(k) + "|" + k.replace("lora_A", "lora_X").replace("lora_B", "lora_X"), {})[ab] = k
    rec = {"rel": str(rd), "n_params": int(sum(v.numel() for v in L0.values())), "rounds": {}}
    B0zero = all(float(L0[k].abs().max()) == 0.0 for k in keys if group_of(k)[0] == "B")
    rec["B0_all_zero"] = B0zero
    for r in rounds:
        s = load(ck / f"round_{r:03d}" / "state.pt")
        L = s["lora"]
        opt = s["optimizer"]
        g = opt["param_groups"][0]
        ids = [i for grp in opt["param_groups"] for i in grp["params"]]
        assert len(ids) == len(keys), (label, len(ids), len(keys))
        b1, b2 = g["betas"]
        eps = float(g["eps"])
        b = (1 - b1) / (1 + b1)
        G, LAY, MOD = {}, {}, {}
        glob_acc = new_acc()
        anat = {}
        sv_store = {}
        step = None
        for i, k in zip(ids, keys):
            st = opt["state"].get(i)
            if st is None:
                continue
            assert tuple(st["exp_avg"].shape) == tuple(L[k].shape), (label, k)
            step = float(st["step"])
            mh = st["exp_avg"].double() / (1 - b1 ** step)
            vh = st["exp_avg_sq"].double() / (1 - b2 ** step)
            sv = vh.sqrt()
            d = L[k].double() - L0[k].double()
            ab, att, proj = group_of(k)
            gk = f"{ab}/{att}/{proj}"
            tacc = new_acc()
            add(tacc, sv.reshape(-1), mh.reshape(-1), d.reshape(-1), b, eps)
            for accd, key in ((G, gk), (LAY, f"{ab}/L{layer_of(k)}")):
                accd.setdefault(key, new_acc())
                merge(accd[key], tacc)
            merge(glob_acc, tacc)
            if r == rounds[-1]:
                MOD[mod_key(k) + "." + ab] = tacc
            mk = mod_key(k)
            a = anat.setdefault(mk, {})
            lg = torch.log10(sv.clamp_min(1e-13))
            a[ab] = {"norm2": float((L[k].double() ** 2).sum()), "dnorm2": float((d ** 2).sum()),
                     "mean_v": float(vh.mean()), "frac_lt_10eps": float((sv < 10 * eps).double().mean()),
                     "median_log10_sqrtv": float(lg.median()), "shape": list(sv.shape), "twoway": twoway(lg)}
            if r == rounds[-1]:
                sv_store[k] = sv.float()
                if ab == "A":
                    out_prof.setdefault(label, {})[mk] = lg.mean(0).float()      # column profile over input channels
                    a["A_row_mean_log10_sqrtv"] = lg.mean(1).tolist()
                else:
                    a["B_col_norm2"] = (L[k].double() ** 2).sum(0).tolist()       # per rank: ||B[:, r]||^2
        entry = {"step": step, "eps": eps, "lr": float(g["lr"]), "betas": [b1, b2],
                 "global": finish(glob_acc), "groups": {k: finish(v) for k, v in G.items()},
                 "layers": {k: finish(v) for k, v in LAY.items()}, "anatomy": anat}
        if r == rounds[-1]:
            entry["modules"] = {k: finish(v) for k, v in MOD.items()}
            # T4: weight-space attribution with eps-limited coordinates (sqrt(v) < 10 eps at this checkpoint) reset
            wsa = {}
            for mk, v in mods.items():
                if "A" not in v or "B" not in v:
                    continue
                kA, kB = v["A"], v["B"]
                A, B, A0, B0 = L[kA].double(), L[kB].double(), L0[kA].double(), L0[kB].double()
                mA, mB = sv_store[kA] < 10 * eps, sv_store[kB] < 10 * eps
                Ae, Be = torch.where(mA, A0, A), torch.where(mB, B0, B)       # eps-limited coords reset
                Aa, Ba = torch.where(mA, A, A0), torch.where(mB, B, B0)       # active coords reset
                ab_, att, proj = group_of(kA)
                gk = f"{att}/{proj}"
                w = wsa.setdefault(gk, {"full": 0.0, "epsreset": 0.0, "activereset": 0.0, "B_A0_part": 0.0,
                                        "n_A_lt10": 0, "n_A": 0, "n_B_lt10": 0, "n_B": 0})

                def sq(Bx, Ax):   # ||Bx Ax - B0 A0||_F^2 through r x r Gram products
                    U, V = torch.cat([Bx, -B0], 1), torch.cat([Ax, A0], 0)
                    return gram(U, V, U, V)
                w["full"] += sq(B, A)
                w["epsreset"] += sq(Be, Ae)
                w["activereset"] += sq(Ba, Aa)
                w["B_A0_part"] += sq(B, A0)
                w["n_A_lt10"] += int(mA.sum()); w["n_A"] += mA.numel()
                w["n_B_lt10"] += int(mB.sum()); w["n_B"] += mB.numel()
                if label.split("_")[0] in XRUN_KEEP or label.startswith("v1"):
                    U, V = factors(L[kA].float(), L[kB].float(), L0[kA], L0[kB])
                    out_fac.setdefault(label, {})[mk.split("|")[0]] = (U.float(), V.float())
            entry["weight_space_attr"] = wsa
        rec["rounds"][str(r)] = entry
        del s, L, opt
        print(label, r, "done", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--mem-gib", type=float, default=3.0)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from adam_sim_measured import start_guard  # lazy: the local analysis never imports the lab entry point
    start_guard(a.mem_gib)
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"runs": {}, "missing": [], "eps_list": EPS_LIST}
    prof, fac = {}, {}
    for label, rel in RUNS.items():
        if a.only and label not in a.only:
            continue
        rec = probe_run(label, root / rel, prof, fac)
        if rec is None:
            res["missing"].append(rel)
            continue
        rec["rel"] = rel
        res["runs"][label] = rec
        print(label, "all done", round(time.time() - t0, 1), flush=True)
    # column-profile correlations (input channels of A at r200)
    pc = {"within": {}, "across_runs": {}}
    for label, P in prof.items():
        w = {"k_vs_v_cross": [], "k_vs_v_self": [], "q_vs_k_self": [], "cross_k_across_layers": [], "self_q_across_layers": [],
             "cross_k_vs_self_q_same_layer": []}
        layers = sorted({int(m.split(".")[0][1:]) for m in P})
        for L_ in layers:
            def gp(att, proj):
                return P.get(f"L{L_}.{att}.{proj}")
            for nm, x, y in (("k_vs_v_cross", gp("cross", "k"), gp("cross", "v")), ("k_vs_v_self", gp("self", "k"), gp("self", "v")),
                             ("q_vs_k_self", gp("self", "q"), gp("self", "k")),
                             ("cross_k_vs_self_q_same_layer", gp("cross", "k"), gp("self", "q"))):
                if x is not None and y is not None and x.numel() == y.numel():
                    w[nm].append(corr(x.double(), y.double()))
        for att, proj, nm in (("cross", "k", "cross_k_across_layers"), ("self", "q", "self_q_across_layers")):
            vs = [P[f"L{L_}.{att}.{proj}"].double() for L_ in layers if f"L{L_}.{att}.{proj}" in P]
            for i in range(len(vs)):
                for j in range(i + 1, len(vs)):
                    if vs[i].numel() == vs[j].numel():
                        w[nm].append(corr(vs[i], vs[j]))
        pc["within"][label] = {k: ({"mean": sum(v) / len(v), "min": min(v), "max": max(v), "n": len(v)} if v else None)
                               for k, v in w.items()}
    labels = list(prof)
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            Pa, Pb = prof[labels[i]], prof[labels[j]]
            common = [m for m in Pa if m in Pb and Pa[m].numel() == Pb[m].numel()]
            if not common:
                continue
            byp = {}
            for m in common:
                att_proj = ".".join(m.split(".")[1:])
                byp.setdefault(att_proj, []).append(corr(Pa[m].double(), Pb[m].double()))
            pc["across_runs"][f"{labels[i]}|{labels[j]}"] = {k: sum(v) / len(v) for k, v in byp.items()}
    res["column_profile_corr"] = pc
    # T6: weight-space cosines between runs (r200), per projection group and total
    xr = {}
    fl = list(fac)
    norms = {}
    for l_ in fl:
        norms[l_] = {m: gram(U.double(), V.double(), U.double(), V.double()) for m, (U, V) in fac[l_].items()}
    for i in range(len(fl)):
        for j in range(i + 1, len(fl)):
            Fa, Fb = fac[fl[i]], fac[fl[j]]
            common = [m for m in Fa if m in Fb and Fa[m][0].shape[0] == Fb[m][0].shape[0] and Fa[m][1].shape[1] == Fb[m][1].shape[1]]
            if len(common) < 10:
                continue
            tot_ab = tot_aa = tot_bb = 0.0
            byp, per_mod = {}, []
            for m in common:
                ab = gram(Fa[m][0].double(), Fa[m][1].double(), Fb[m][0].double(), Fb[m][1].double())
                aa, bb = norms[fl[i]][m], norms[fl[j]][m]
                tot_ab += ab; tot_aa += aa; tot_bb += bb
                att_proj = ".".join(m.split(".")[1:])
                t = byp.setdefault(att_proj, [0.0, 0.0, 0.0])
                t[0] += ab; t[1] += aa; t[2] += bb
                if aa > 0 and bb > 0:
                    per_mod.append(ab / math.sqrt(aa * bb))
            pm = sorted(per_mod)
            xr[f"{fl[i]}|{fl[j]}"] = {"cos_total": tot_ab / math.sqrt(tot_aa * tot_bb) if tot_aa > 0 and tot_bb > 0 else None,
                                      "cos_by_proj": {k: v[0] / math.sqrt(v[1] * v[2]) if v[1] > 0 and v[2] > 0 else None for k, v in byp.items()},
                                      "per_module_cos_median": pm[len(pm) // 2] if pm else None,
                                      "per_module_cos_mean": sum(pm) / len(pm) if pm else None, "n_modules": len(common)}
    res["cross_run_weight_cos"] = xr
    res["seconds"] = time.time() - t0
    json.dump(res, open(out / "eps_probe.json", "w"), indent=0, default=float)
    print("wrote", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
