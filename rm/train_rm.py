#!/usr/bin/env python3
"""Bradley-Terry reward model on MusicPrefs, from cached CLAP embeddings.

r(clip) = MLP(features(clip audio emb, prompt text emb));  P(a > b) = sigmoid(r_a - r_b).
Labels: a_wins -> 1, b_wins -> 0, tie -> 0.5 (soft BT target).

Evaluation: k-fold cross-validation grouped by prompt (no prompt appears in both
train and test). Metric: pairwise accuracy on non-tie pairs. Two baselines run on
the same folds:
  * clap_cos   - zero-shot CLAP text-audio cosine (no training)
  * system_bt  - one BT score per generating system; measures how much of the
                 signal is just "which model made this clip". The RM is only
                 useful for DDPO if it beats this (ACE-Step is none of the 7 systems).
With --sys-offset the model is r = s[system] + f(clip): a learned per-system offset
absorbs "which model made it", so the head f has to explain the rest. Every
MusicPrefs pair is cross-system, so within-system skill cannot be measured
directly; instead, f carries information beyond system identity iff
acc(rm+sys) > acc(system_bt) on held-out prompts. For DDPO only f matters (all
samples come from ACE-Step, so the offset is a constant), and only f is used.
Finally trains one model on all prompts and saves it as rm_head.pt.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clap_features import RewardHead, feature_dim, pair_features  # noqa: E402

LAB = {"a_wins": 1.0, "b_wins": 0.0, "tie": 0.5}


def load(emb_path, csv_path, label):
    z = np.load(emb_path)
    idx = {n: i for i, n in enumerate(z["names"].tolist())}
    pidx = {p: i for i, p in enumerate(z["prompts"].tolist())}
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    systems = sorted({r["system_a"] for r in rows} | {r["system_b"] for r in rows})
    sidx = {s: i for i, s in enumerate(systems)}
    ia = torch.tensor([idx[r["audio_a"]] for r in rows])
    ib = torch.tensor([idx[r["audio_b"]] for r in rows])
    pr = torch.tensor([pidx[r["prompt"]] for r in rows])
    ym = torch.tensor([LAB[r["musicality"]] for r in rows])
    yf = torch.tensor([LAB[r["fidelity"]] for r in rows])
    y = {"musicality": ym, "fidelity": yf, "mean": (ym + yf) / 2}[label]
    sa = torch.tensor([sidx[r["system_a"]] for r in rows])
    sb = torch.tensor([sidx[r["system_b"]] for r in rows])
    a = torch.from_numpy(z["audio_emb"])
    t = torch.from_numpy(z["text_emb"]) if "text_emb" in z.files else None  # audio-only encoders
    bl = int(z["bandlimit_sr"]) if "bandlimit_sr" in z.files else 0
    enc = str(z["encoder"]) if "encoder" in z.files else "clap"
    feat = str(z["feature"]) if "feature" in z.files else "clap"
    return dict(a=a, t=t, ia=ia, ib=ib, pr=pr, y=y, ym=ym, yf=yf, sa=sa, sb=sb,
                systems=systems, clap_id=str(z["clap_id"]), bandlimit_sr=bl, encoder=enc, feature=feat)


def text_of(D):
    return None if D["t"] is None else D["t"][D["pr"]]


def acc(diff, y):
    m = y != 0.5  # 'mean' labels can be 0.25/0.75: compare predicted side with y > 0.5
    return float(((diff[m] > 0) == (y[m] > 0.5)).float().mean()) if m.any() else float("nan")


def metrics(diff, D, sel):
    return {"acc": acc(diff, D["y"][sel]), "acc_musicality": acc(diff, D["ym"][sel]),
            "acc_fidelity": acc(diff, D["yf"][sel])}


def prompt_split(prompt_ids, frac, rng):
    p = np.array(sorted(set(prompt_ids)))
    rng.shuffle(p)
    k = max(1, int(round(len(p) * frac)))
    return set(p[:k].tolist()), set(p[k:].tolist())


def mask_of(D, prompts):
    return torch.tensor([int(p) in prompts for p in D["pr"]])


def fit_rm(D, train_m, val_m, args, device, n_sys):
    """Returns (head, system offsets [zeros unless --sys-offset], Fa, Fb, best_epoch)."""
    Fa = pair_features(D["a"][D["ia"]], text_of(D), args.mode).to(device)
    Fb = pair_features(D["a"][D["ib"]], text_of(D), args.mode).to(device)
    y, sa, sb = D["y"].to(device), D["sa"].to(device), D["sb"].to(device)
    if args.drop_ties:
        train_m = train_m & (D["y"] != 0.5)
    tr, va = train_m.to(device), val_m.to(device)
    head = RewardHead(feature_dim(D["a"].shape[1], args.mode), args.hidden, args.dropout).to(device)
    s = torch.zeros(n_sys, device=device, requires_grad=args.sys_offset)
    groups = [{"params": head.parameters()}]
    if args.sys_offset:
        groups.append({"params": [s], "lr": 1e-2, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd)

    def logits(m):
        return head(Fa[m]) - head(Fb[m]) + s[sa[m]] - s[sb[m]]

    best, best_state, best_ep, bad = float("inf"), None, 0, 0
    for ep in range(args.epochs):
        head.train()
        loss = F.binary_cross_entropy_with_logits(logits(tr), y[tr])
        if args.sys_offset:
            loss = loss + 1e-3 * (s ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        head.eval()
        with torch.no_grad():
            vl = float(F.binary_cross_entropy_with_logits(logits(va), y[va]))
        if vl < best - 1e-4:
            best, best_ep, bad = vl, ep, 0
            best_state = ({k: v.detach().clone() for k, v in head.state_dict().items()},
                          s.detach().clone())
        else:
            bad += 1
            if bad >= args.patience:
                break
    head.load_state_dict(best_state[0])
    head.eval()
    return head, best_state[1], Fa, Fb, best_ep


def fit_system_bt(D, train_m, n_sys, device):
    s = torch.zeros(n_sys, device=device, requires_grad=True)
    opt = torch.optim.Adam([s], lr=0.05)
    sa, sb, y = D["sa"].to(device), D["sb"].to(device), D["y"].to(device)
    tr = train_m.to(device)
    for _ in range(500):
        loss = F.binary_cross_entropy_with_logits(s[sa[tr]] - s[sb[tr]], y[tr]) + 1e-3 * (s ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return s.detach()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", choices=["musicality", "fidelity", "mean"], default="mean")
    ap.add_argument("--mode", choices=["audio", "audio_text"], default="audio_text")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--drop-ties", action="store_true")
    ap.add_argument("--sys-offset", action="store_true",
                    help="learn a per-system offset jointly, so the head must explain within-system variation")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    D = load(args.emb, args.csv, args.label)
    n_sys = len(D["systems"])
    if D["t"] is None and args.mode != "audio":
        ap.error(f"{args.emb} has no text embeddings: use --mode audio")
    has_cos = D["t"] is not None and D["t"].shape[1] == D["a"].shape[1]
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

        head, s_rm, Fa, Fb, ep = fit_rm(D, tr, va, args, device, n_sys)
        with torch.no_grad():
            d_rm = (head(Fa) - head(Fb)).cpu()
        s_rm = s_rm.cpu()
        d_rmsys = (d_rm + s_rm[D["sa"]] - s_rm[D["sb"]])[te]
        d_rm = d_rm[te]
        s = fit_system_bt(D, tr | va, n_sys, device).cpu()
        d_sys = (s[D["sa"]] - s[D["sb"]])[te]
        rec = {"fold": k, "n_test_pairs": int(te.sum()), "best_epoch": ep,
               "rm": metrics(d_rm, D, te), "system_bt": metrics(d_sys, D, te)}
        if has_cos:
            tpr = text_of(D)
            d_cos = ((D["a"][D["ia"]] * tpr).sum(-1) - (D["a"][D["ib"]] * tpr).sum(-1))[te]
            rec["clap_cos"] = metrics(d_cos, D, te)
        if args.sys_offset:
            rec["rm+sys"] = metrics(d_rmsys, D, te)
        per_fold.append(rec)
        print(json.dumps(rec), flush=True)

    methods = ["rm"] + (["rm+sys"] if args.sys_offset else []) + (["clap_cos"] if has_cos else []) + ["system_bt"]
    summary = {}
    for method in methods:
        summary[method] = {}
        for key in ["acc", "acc_musicality", "acc_fidelity"]:
            v = np.array([f[method][key] for f in per_fold])
            summary[method][key] = [round(float(v.mean()), 4), round(float(v.std()), 4)]
    print(f"== CV summary (encoder={D['encoder']}/{D['feature']}, label={args.label}, mode={args.mode}, "
          f"sys_offset={args.sys_offset}, "
          f"bandlimit_sr={D['bandlimit_sr']}, seed={args.seed}; mean, std over {args.folds} prompt-folds)")
    for method, m in summary.items():
        print(f"  {method:10s} acc={m['acc'][0]:.3f}±{m['acc'][1]:.3f}  "
              f"musicality={m['acc_musicality'][0]:.3f}  fidelity={m['acc_fidelity'][0]:.3f}")
    ref = "rm+sys" if args.sys_offset else "rm"
    delta = np.array([f[ref]["acc"] - f["system_bt"]["acc"] for f in per_fold])
    summary["delta_vs_system_bt"] = {"method": ref, "per_fold": delta.round(4).tolist(),
                                     "mean": round(float(delta.mean()), 4)}
    print(f"  {ref} - system_bt per fold: {' '.join(f'{d:+.3f}' for d in delta)}  "
          f"mean={delta.mean():+.3f}  folds>0: {(delta > 0).sum()}/{len(delta)}")

    # Final model on all prompts (small prompt-held-out val only for early stopping).
    val_p, train_p = prompt_split(prompts.tolist(), args.val_frac, rng)
    head, s_fin, _, _, ep = fit_rm(D, mask_of(D, train_p), mask_of(D, val_p), args, device, n_sys)
    cfg = {"mode": args.mode, "in_dim": feature_dim(D["a"].shape[1], args.mode),
           "hidden": args.hidden, "dropout": args.dropout, "label": args.label,
           "clap_id": D["clap_id"], "bandlimit_sr": D["bandlimit_sr"], "best_epoch": ep,
           "encoder": D["encoder"], "feature": D["feature"],
           "sys_offset": bool(args.sys_offset),
           "system_offsets": dict(zip(D["systems"], s_fin.cpu().tolist()))}
    torch.save({"state_dict": {k: v.cpu() for k, v in head.state_dict().items()}, "config": cfg},
               os.path.join(args.out, "rm_head.pt"))
    json.dump({"args": vars(args), "summary": summary, "folds": per_fold, "final": cfg},
              open(os.path.join(args.out, "cv_results.json"), "w"), indent=2)
    print(f"saved {args.out}/rm_head.pt", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
