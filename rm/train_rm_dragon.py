#!/usr/bin/env python3
"""MusicPrefs reward model following DRAGON's aesthetics model (Bai et al., TMLR 2025).

What the paper specifies (§4.1, §5.1, App. B.2 setting 4b, App. C.2) and we follow:
  frozen music LAION-CLAP audio encoder on 10 s / 48 kHz chunks, peak-normalised to
  [-0.5, 0.5]; a kernel-regression prediction head; 4 chunk embeddings per piece for
  training, 8 + 1 (down-sampled whole clip) for inference; rate-then-average (score each
  chunk, average the scores); ratings standardised by population mean / std;
  audio only (no text).

What the paper leaves open, and what we chose:
  * "kernel regression": kernel ridge regression with every training chunk embedding as an
    anchor (App. B.2 setting 6 says more training embeddings enlarge "the kernel matrix in
    the prediction head"); RBF kernel on L2-normalised embeddings, bandwidth = median
    heuristic x {0.5, 1, 2, 4}; ridge lambda from a grid; both picked on a prompt-held-out
    validation split.

What MusicPrefs forces us to change: it has pairwise labels, not 1-5 ratings.
  --loss krr  closest to the paper: each clip's "rating" is its pair outcome (+1 win, -1 loss,
              0 tie; with --label mean also +-0.5), standardised; closed-form kernel ridge
              regression; hyper-parameters by validation MSE.
  --loss bt   same kernel model r(x) = sum_j alpha_j k(x, z_j) (rate-then-average over the
              clip's 4 training chunks), fitted with the Bradley-Terry pair loss + RKHS penalty
              lambda * alpha' K alpha (L-BFGS); hyper-parameters by validation BT loss.

Evaluation is the same as train_rm.py (identical prompt folds for the same --seed):
held-out pairwise accuracy vs. system_bt, and with --sys-offset an unpenalised per-system
offset so that acc(rm+sys) - acc(system_bt) measures information beyond "which system".
Finally fits on all prompts and saves rm_dragon.pt (tensors only; torch.load weights_only).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_rm import fit_system_bt, load, mask_of, metrics, prompt_split  # noqa: E402

GAMMA_GRID = [0.5, 1.0, 2.0, 4.0]
LAM_GRID = {"krr": [1e-3, 1e-2, 1e-1, 1.0, 10.0], "bt": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]}


def sqdist(x, z):
    """Squared distance between L2-normalised rows."""
    return (2.0 - 2.0 * x @ z.T).clamp(min=0.0)


def kernel(x, z, gamma, block=8192):
    return torch.cat([torch.exp(-gamma * sqdist(x[i:i + block], z)) for i in range(0, len(x), block)])


def mean_kernel(chunks, z, gamma, block=8192):
    """chunks (n, c, D) -> (n, M): mean over a clip's chunks of k(chunk, anchors).
    Rate-then-average is linear in alpha, so the clip score is mean_kernel @ alpha."""
    n, c, d = chunks.shape
    out = torch.empty(n, len(z), device=z.device)
    step = max(1, block // c)
    for i in range(0, n, step):
        x = chunks[i:i + step].reshape(-1, d)
        out[i:i + step] = torch.exp(-gamma * sqdist(x, z)).view(-1, c, len(z)).mean(1)
    return out


def krr_solve(K, t, P, lam):
    """argmin ||t - K a - P b||^2 + lam a'Ka  (P unpenalised: intercept or per-system offsets).
    a = A^-1 (t - P b), b = (P' A^-1 P)^-1 P' A^-1 t, A = K + lam I."""
    A = K.to(torch.float64, copy=True)
    A.diagonal().add_(lam)
    L = torch.linalg.cholesky(A)
    del A
    Pd = P.double()
    sol = torch.cholesky_solve(torch.cat([t.double()[:, None], Pd], 1), L)
    a0, Q = sol[:, 0], sol[:, 1:]
    b = torch.linalg.solve(Pd.T @ Q, Pd.T @ a0)
    return (a0 - Q @ b).float(), b.float()


def bt_fit(K, Kclip, la, lb, y, sa, sb, lam, n_sys, sys_offset, iters):
    """Kernel Bradley-Terry: r = Kclip @ alpha; logit = r_a - r_b (+ s_a - s_b)."""
    dev = K.device
    alpha = torch.zeros(K.shape[0], device=dev, requires_grad=True)
    s = torch.zeros(n_sys, device=dev, requires_grad=sys_offset)
    params = [alpha] + ([s] if sys_offset else [])
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=iters, history_size=20,
                            line_search_fn="strong_wolfe", tolerance_grad=1e-7, tolerance_change=1e-10)

    def closure():
        opt.zero_grad()
        r = Kclip @ alpha
        loss = F.binary_cross_entropy_with_logits(r[la] - r[lb] + s[sa] - s[sb], y)
        loss = loss + lam * (alpha @ (K @ alpha))
        if sys_offset:
            loss = loss + 1e-3 * (s ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return alpha.detach(), s.detach()


def clips_of(D, m):
    return torch.unique(torch.cat([D["ia"][m], D["ib"][m]]))


def fit(C, D, tr, va, args, dev, seed):
    """Fit on train pairs, pick (gamma, lambda) on val pairs.
    Returns dict(Z, alpha, gamma, lam, offsets (n_sys) or None, val metric)."""
    n_sys = len(D["systems"])
    tr_clips, va_clips = clips_of(D, tr), clips_of(D, va)
    nt = C["train"].shape[1]
    Z = C["train"][tr_clips.to(dev)].reshape(-1, C["train"].shape[-1])     # anchors, clip-major
    anc_clip = tr_clips.repeat_interleave(nt)
    if args.sys_offset:
        P = F.one_hot(C["sys"][anc_clip], n_sys).float().to(dev)
        Pva = F.one_hot(C["sys"][va_clips], n_sys).float().to(dev)
    else:
        P = torch.ones(len(Z), 1, device=dev)
        Pva = torch.ones(len(va_clips), 1, device=dev)
    # krr targets: pair outcome per clip, standardised with the training-anchor population
    t_raw = C["tgt"][anc_clip].to(dev)
    mu, sd = t_raw.mean(), t_raw.std().clamp(min=1e-6)
    t = (t_raw - mu) / sd
    t_va = ((C["tgt"][va_clips].to(dev)) - mu) / sd
    # bt pairs in local clip indexing
    pos_tr = torch.full((len(C["tgt"]),), -1, dtype=torch.long)
    pos_tr[tr_clips] = torch.arange(len(tr_clips))
    pos_va = torch.full((len(C["tgt"]),), -1, dtype=torch.long)
    pos_va[va_clips] = torch.arange(len(va_clips))
    la, lb = pos_tr[D["ia"][tr]].to(dev), pos_tr[D["ib"][tr]].to(dev)
    va_a, va_b = pos_va[D["ia"][va]].to(dev), pos_va[D["ib"][va]].to(dev)
    y_tr, y_va = D["y"][tr].to(dev), D["y"][va].to(dev)
    sa_tr, sb_tr = D["sa"][tr].to(dev), D["sb"][tr].to(dev)
    sa_va, sb_va = D["sa"][va].to(dev), D["sb"][va].to(dev)
    sys_va = C["sys"][va_clips].to(dev)

    g = torch.Generator().manual_seed(seed)
    sub = Z[torch.randperm(len(Z), generator=g)[:2000].to(dev)]
    d2 = sqdist(sub, sub)
    gamma0 = float(1.0 / d2[torch.triu(torch.ones_like(d2, dtype=torch.bool), 1)].median().clamp(min=1e-8))

    best, grid = None, []
    for gf in GAMMA_GRID:
        gamma = gamma0 * gf
        K = kernel(Z, Z, gamma)
        Kva = mean_kernel(C["infer"][va_clips.to(dev)], Z, gamma)
        for lam in (args.lam_grid or LAM_GRID[args.loss]):
            if args.loss == "krr":
                alpha, b = krr_solve(K, t, P, lam)
                pred = Kva @ alpha + Pva @ b
                score = float(((pred - t_va) ** 2).mean())
                off = b if args.sys_offset else None
                r_va = Kva @ alpha + (b[sys_va] if args.sys_offset else 0.0)
            else:
                Kclip = K.view(len(tr_clips), nt, len(Z)).mean(1)
                alpha, s = bt_fit(K, Kclip, la, lb, y_tr, sa_tr, sb_tr, lam, n_sys, args.sys_offset, args.bt_iters)
                r_va = Kva @ alpha
                logit = r_va[va_a] - r_va[va_b] + (s[sa_va] - s[sb_va] if args.sys_offset else 0.0)
                score = float(F.binary_cross_entropy_with_logits(logit, y_va))
                off = s if args.sys_offset else None
                r_va = r_va + (s[sys_va] if args.sys_offset else 0.0)
            d_va = (r_va[va_a] - r_va[va_b]).cpu()
            grid.append({"gamma_factor": gf, "lam": lam, "val_score": round(score, 5),
                         "val_acc": round(float(metrics(d_va, {**D, "y": D["y"][va], "ym": D["ym"][va],
                                                               "yf": D["yf"][va]}, slice(None))["acc"]), 4)})
            if best is None or score < best["val_score"]:
                best = {"Z": Z, "alpha": alpha, "gamma": gamma, "gamma_factor": gf, "lam": lam,
                        "offsets": off, "val_score": score}
        del K, Kva
    best["grid"] = grid
    best["gamma0"] = gamma0
    return best


def score_all(C, model):
    """Head-only clip scores f (8+1 inference chunks, rate-then-average) for every clip."""
    return (mean_kernel(C["infer"], model["Z"], model["gamma"]) @ model["alpha"]).cpu()


def selftest(dev) -> int:
    torch.manual_seed(0)
    M, d, p, lam = 300, 16, 4, 0.1
    Z = F.normalize(torch.randn(M, d, device=dev), dim=-1)
    K = kernel(Z, Z, 2.0)
    t = torch.randn(M, device=dev)
    P = F.one_hot(torch.randint(0, p, (M,)), p).float().to(dev)
    a, b = krr_solve(K, t, P, lam)
    big = torch.zeros(M + p, M + p, dtype=torch.float64, device=dev)
    big[:M, :M] = K.double() + lam * torch.eye(M, device=dev, dtype=torch.float64)
    big[:M, M:] = P.double()
    big[M:, :M] = P.double().T
    ref = torch.linalg.solve(big, torch.cat([t.double(), torch.zeros(p, device=dev, dtype=torch.float64)]))
    e1 = float((torch.cat([a, b]).double() - ref).abs().max() / ref.abs().max())  # relative
    chunks = F.normalize(torch.randn(7, 3, d, device=dev), dim=-1)
    mk = mean_kernel(chunks, Z, 2.0, block=4)
    e2 = float((mk - torch.stack([kernel(c, Z, 2.0).mean(0) for c in chunks])).abs().max())
    # BT: data generated from a kernel model must be fitted better than chance
    w = torch.randn(M, device=dev)
    r_true = K @ w
    la, lb = torch.randint(0, M, (2000,), device=dev), torch.randint(0, M, (2000,), device=dev)
    y = (r_true[la] > r_true[lb]).float()
    zeros = torch.zeros(2000, dtype=torch.long, device=dev)
    alpha, _ = bt_fit(K, K, la, lb, y, zeros, zeros, 1e-5, 1, False, 200)
    r = K @ alpha
    bt_acc = float(((r[la] > r[lb]).float() == y).float().mean())
    ok = e1 < 1e-5 and e2 < 1e-5 and bt_acc > 0.9
    print(f"selftest krr_vs_dense={e1:.2e} mean_kernel={e2:.2e} bt_train_acc={bt_acc:.3f} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", help="npz from extract_dragon.py")
    ap.add_argument("--csv")
    ap.add_argument("--out")
    ap.add_argument("--loss", choices=["krr", "bt"], default="krr")
    ap.add_argument("--label", choices=["musicality", "fidelity", "mean"], default="mean")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--sys-offset", action="store_true")
    ap.add_argument("--bt-iters", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lam-grid", type=lambda v: [float(x) for x in v.split(",")], default=None,
                    help="comma list overriding LAM_GRID[loss]")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.selftest:
        return selftest(dev)
    if not (args.emb and args.csv and args.out):
        ap.error("--emb, --csv and --out are required")

    # same RNG use as train_rm.py, so the prompt folds are identical for the same seed
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    D = load(args.emb, args.csv, args.label)
    n_sys = len(D["systems"])
    z = np.load(args.emb)
    n = len(z["names"])
    sys_of = torch.full((n,), -1, dtype=torch.long)
    sys_of[D["ia"]], sys_of[D["ib"]] = D["sa"], D["sb"]
    tgt = torch.zeros(n)
    tgt[D["ia"]], tgt[D["ib"]] = 2 * D["y"] - 1, 1 - 2 * D["y"]
    C = {"train": torch.from_numpy(z["chunks_train"]).to(dev), "infer": torch.from_numpy(z["chunks_infer"]).to(dev),
         "sys": sys_of, "tgt": tgt}
    os.makedirs(args.out, exist_ok=True)

    prompts = np.array(sorted(set(D["pr"].tolist())))
    rng.shuffle(prompts)
    folds = np.array_split(prompts, args.folds)
    per_fold = []
    for k, test_p in enumerate(folds):
        test_p = set(test_p.tolist())
        rest = [p for p in prompts.tolist() if p not in test_p]
        val_p, train_p = prompt_split(rest, args.val_frac, rng)
        te, tr, va = mask_of(D, test_p), mask_of(D, train_p), mask_of(D, val_p)
        model = fit(C, D, tr, va, args, dev, args.seed * 100 + k)
        f = score_all(C, model)
        d_rm = (f[D["ia"]] - f[D["ib"]])
        rec = {"fold": k, "n_test_pairs": int(te.sum()), "n_anchors": int(len(model["Z"])),
               "gamma_factor": model["gamma_factor"], "lam": model["lam"],
               "rm": metrics(d_rm[te], D, te)}
        if args.sys_offset:
            o = model["offsets"].cpu()
            rec["rm+sys"] = metrics((d_rm + o[D["sa"]] - o[D["sb"]])[te], D, te)
        s = fit_system_bt(D, tr | va, n_sys, dev).cpu()
        rec["system_bt"] = metrics((s[D["sa"]] - s[D["sb"]])[te], D, te)
        per_fold.append(rec)
        print(json.dumps(rec), flush=True)
        del model

    methods = ["rm"] + (["rm+sys"] if args.sys_offset else []) + ["system_bt"]
    summary = {}
    for method in methods:
        summary[method] = {}
        for key in ["acc", "acc_musicality", "acc_fidelity"]:
            v = np.array([fr[method][key] for fr in per_fold])
            summary[method][key] = [round(float(v.mean()), 4), round(float(v.std()), 4)]
    print(f"== CV summary (DRAGON aesthetics recipe, loss={args.loss}, label={args.label}, "
          f"sys_offset={args.sys_offset}, seed={args.seed}; mean, std over {args.folds} prompt-folds)")
    for method, m in summary.items():
        print(f"  {method:10s} acc={m['acc'][0]:.3f}±{m['acc'][1]:.3f}  "
              f"musicality={m['acc_musicality'][0]:.3f}  fidelity={m['acc_fidelity'][0]:.3f}")
    print("  chosen (gamma_factor, lam) per fold: " +
          " ".join(f"({fr['gamma_factor']},{fr['lam']:g})" for fr in per_fold))
    ref = "rm+sys" if args.sys_offset else "rm"
    delta = np.array([fr[ref]["acc"] - fr["system_bt"]["acc"] for fr in per_fold])
    summary["delta_vs_system_bt"] = {"method": ref, "per_fold": delta.round(4).tolist(),
                                     "mean": round(float(delta.mean()), 4)}
    print(f"  {ref} - system_bt per fold: {' '.join(f'{d:+.3f}' for d in delta)}  "
          f"mean={delta.mean():+.3f}  folds>0: {(delta > 0).sum()}/{len(delta)}")

    val_p, train_p = prompt_split(prompts.tolist(), args.val_frac, rng)
    model = fit(C, D, mask_of(D, train_p), mask_of(D, val_p), args, dev, args.seed * 100 + 99)
    cfg = {"recipe": "dragon_aesthetics", "loss": args.loss, "label": args.label,
           "sys_offset": bool(args.sys_offset), "clap_id": str(z["clap_id"]), "feature": str(z["feature"]),
           "gamma": model["gamma"], "gamma_factor": model["gamma_factor"], "lam": model["lam"],
           "systems": D["systems"],
           "offsets": (model["offsets"].cpu().tolist() if model["offsets"] is not None else None)}
    torch.save({"Z": model["Z"].cpu(), "alpha": model["alpha"].cpu(), "config": cfg},
               os.path.join(args.out, "rm_dragon.pt"))
    json.dump({"args": vars(args), "summary": summary, "folds": per_fold, "final": cfg,
               "final_grid": model["grid"]}, open(os.path.join(args.out, "cv_results.json"), "w"), indent=2)
    print(f"saved {args.out}/rm_dragon.pt", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
