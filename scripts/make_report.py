"""Overnight report (CPU only; run with CUDA_VISIBLE_DEVICES= so it never opens a
GPU context). Robust to missing / unfinished runs: every section reports what it found.

  1. Reward-model CV tables: v1 (music-CLAP MLP, rm_runs/diag), v2 (Audiobox MLP, diag_ab),
     v3 (DRAGON on larger_clap_music, diag_dragon), v4 (DRAGON on larger_clap_general,
     diag_dragon_gen). Mean over seeds of the 5-fold prompt-disjoint CV accuracy.
  2. Cross-RM heads: the v4 loss with the higher CV accuracy, sys-offset off -> rm_dragon and
     sys-offset on -> rm_dragon_so (seed-0 final fits). Every saved general-CLAP chunk
     embedding (gen_eval emb/, DDPO eval_emb/) is rescored with both heads.
  3. Base model on the test split: mean +- SE (SE over prompts, seeds averaged within prompt).
  4. Best-of-N (N = 1, 4, 8, 16) from the 16 base test seeds: exact expectation over random
     N-subsets, selector x evaluated metric, bootstrap CI over prompts.
  5. DDPO runs (every runs/ddpo/<TAG>_<desc> dir; tag = name up to the first "_"):
     evaluator independence per run, update diagnostics, train-metric trends (= the sanity
     verdict for the S* runs), val curves, matched-epoch / matched-sample comparisons vs A.
  6. Paired test: each <TAG>_test vs base_test on identical (prompt, seed) pairs (k = 0..3);
     DDPO-equivalent Best-of-N.
  7. 30 s listening sets vs base30; reward-hacking flags (independent-evaluator based);
     listening list.

Usage: CUDA_VISIBLE_DEVICES= $PY make_report.py [--root $B] [--out $B/report]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import warnings

import numpy as np
import torch

AXES = ["CE", "CU", "PC", "PQ"]
METRICS = ["rm_ab", "rm_dragon", "rm_dragon_so", "clap_text"] + AXES + ["rms_db", "peak", "silence_frac"]
HIGHER = ["rm_ab", "rm_dragon", "rm_dragon_so", "clap_text"] + AXES  # quality metrics
# Encoder family of every scorer. A metric is an *independent* check of a run only if none of
# the run's reward keys shares its encoder: rm_ab and the four Audiobox axes all read the
# Audiobox-Aesthetics embedding; rm_dragon(_so) and clap_text all read larger_clap_general.
FAMILY = {**{m: "audiobox" for m in ["rm_ab"] + AXES},
          **{m: "clap" for m in ["rm_dragon", "rm_dragon_so", "clap_text"]},
          **{m: "signal" for m in ["rms_db", "peak", "silence_frac"]}}
EMB_CLAP = "laion/larger_clap_general"  # CLAP of every saved emb/ and eval_emb/ file (scorers.py)
VAL_COLS = ["rm_ab", "rm_dragon", "rm_dragon_so", "clap_text", "PQ", "CE", "CU", "silence_frac", "rms_db"]
SHOW = ["rm_ab", "rm_dragon", "rm_dragon_so", "clap_text", "PQ", "CE", "CU", "PC", "rms_db", "silence_frac", "peak"]
RNG = np.random.default_rng(0)
NBOOT = 2000
BAD_LINES: dict[str, int] = {}


# ----------------------------------------------------------------------------- helpers
def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f"{x:.{nd}f}" if isinstance(x, (float, np.floating)) else str(x)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(fmt(c) if not isinstance(c, str) else c for c in r) + " |" for r in rows]
    return "\n".join(out)


def jsonl(path):
    """Tolerant: a truncated / corrupt line (killed writer) is skipped and counted in BAD_LINES."""
    if not os.path.exists(path):
        return []
    out, bad = [], 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line.replace("NaN", "null")))
            except json.JSONDecodeError:
                bad += 1
    if bad:
        BAD_LINES[path] = bad
    return out


def nmean(v):
    v = np.asarray([x for x in v if x is not None], float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float("nan")


def boot_ci(per_prompt):
    """mean and 95% bootstrap CI over prompts of a (P,) vector (NaNs dropped)."""
    v = per_prompt[np.isfinite(per_prompt)]
    if len(v) < 2:
        return float("nan"), float("nan"), float("nan")
    idx = RNG.integers(0, len(v), size=(NBOOT, len(v)))
    m = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def ci_str(m, lo, hi, nd=4):
    if not math.isfinite(m):
        return "–"
    star = " *" if (lo > 0 or hi < 0) else ""
    return f"{m:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]{star}"


def reward_spec(args):
    """same parsing as ddpo_train.py: "-key" = minimise that scorer."""
    return [(k[1:], -1.0) if k.startswith("-") else (k, 1.0) for k in str(args.get("reward", "rm_ab")).split(",")]


def indep_metrics(args):
    fam = {FAMILY.get(k) for k, _ in reward_spec(args)}
    return [m for m in HIGHER if FAMILY[m] not in fam]


def samples_per_epoch(args):
    p, g = args.get("prompts_per_epoch"), args.get("group")
    return p * g if p and g else None


def run_desc(args):
    if not args:
        return "(no args.json)"
    spe, ops = samples_per_epoch(args), args.get("opt_steps_per_epoch")
    per = spe // ops if spe and ops else "?"
    return (f"reward `{args.get('reward')}`, KL β {args.get('kl_beta')}, SDE noise a {args.get('noise_level')}, "
            f"{args.get('prompts_per_epoch')} prompts × G {args.get('group')} = {spe} samples/epoch in {ops} "
            f"updates of {per}, lr {args.get('lr')}, seed {args.get('seed')}; val {args.get('eval_prompts')} "
            f"prompts × {args.get('eval_seeds')} seeds every {args.get('eval_every')} epochs")


# ----------------------------------------------------------------------------- 1. RM CV
def cv_table(root, sub):
    groups = {}
    for f in sorted(glob.glob(f"{root}/rm_runs/{sub}/*/cv_results.json")):
        name = os.path.basename(os.path.dirname(f))
        cfg = name.rsplit("_s", 1)[0]
        s = json.load(open(f))["summary"]
        g = groups.setdefault(cfg, {"rm": [], "rm+sys": [], "system_bt": [], "delta": [], "mus": [], "fid": []})
        g["rm"].append(s["rm"]["acc"][0])
        g["mus"].append(s["rm"]["acc_musicality"][0])
        g["fid"].append(s["rm"]["acc_fidelity"][0])
        g["system_bt"].append(s["system_bt"]["acc"][0])
        if "rm+sys" in s:
            g["rm+sys"].append(s["rm+sys"]["acc"][0])
        if "delta_vs_system_bt" in s:
            g["delta"].append(s["delta_vs_system_bt"]["mean"])
    rows, js = [], {}
    for cfg, g in groups.items():
        mean = lambda v: float(np.mean(v)) if v else float("nan")  # noqa: E731
        js[cfg] = {k: mean(v) for k, v in g.items()} | {"n_seeds": len(g["rm"])}
        rows.append([cfg, len(g["rm"]), mean(g["rm"]), mean(g["rm+sys"]), mean(g["system_bt"]),
                     mean(g["delta"]), mean(g["mus"]), mean(g["fid"])])
    return rows, js


def pick_heads(root, js4):
    heads, info = {}, {}
    for name, so in [("rm_dragon", "sooff"), ("rm_dragon_so", "soon")]:
        cands = [(v["rm"], c) for c, v in js4.items() if c.endswith(so) and math.isfinite(v["rm"])]
        if not cands:
            continue
        acc, cfg = max(cands)
        path = f"{root}/rm_runs/diag_dragon_gen/{cfg}_s0/rm_dragon.pt"
        if not os.path.exists(path):
            continue
        dk = torch.load(path, map_location="cpu", weights_only=True)
        if dk["config"]["clap_id"] != EMB_CLAP:  # saved embeddings are general-CLAP only
            info[name] = {"config": cfg, "skipped": f"head trained on {dk['config']['clap_id']}"}
            continue
        heads[name] = (dk["Z"].float(), dk["alpha"].float(), float(dk["config"]["gamma"]))
        info[name] = {"config": cfg, "cv_acc": acc, "path": path, "clap_id": dk["config"]["clap_id"],
                      "n_anchors": int(len(dk["Z"]))}
    return heads, info


def kscore(emb, owner, n, head):
    """DRAGON rate-then-average: mean over a clip's chunks of k(chunk, Z), then @ alpha."""
    Z, alpha, gamma = head
    x = torch.from_numpy(np.asarray(emb, np.float32))
    x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-8)  # fp16 round trip; rows were unit norm
    own = torch.from_numpy(np.asarray(owner, np.int64))
    acc = torch.zeros(n, len(Z))
    for s in range(0, len(x), 4096):
        d = (2.0 - 2.0 * x[s:s + 4096] @ Z.T).clamp(min=0.0)
        acc.index_add_(0, own[s:s + 4096], torch.exp(-gamma * d))
    cnt = torch.bincount(own, minlength=n).clamp(min=1).float()
    return ((acc / cnt[:, None]) @ alpha).numpy()


# ----------------------------------------------------------------------------- loading clips
def load_gen(d, heads):
    """gen_eval dir -> {(pi, k): row} with rescored DRAGON heads; None if absent."""
    rows = jsonl(f"{d}/scores.jsonl")
    if not rows:
        return None
    R = {(r["pi"], r["k"]): r for r in rows if "pi" in r and "k" in r}
    files = sorted(glob.glob(f"{d}/emb/*.npz"))
    if heads and files:
        embs, owners, keys, off = [], [], [], 0
        for f in files:
            try:
                z = np.load(f)
                e, o, ks = z["emb"], z["owner"], z["ks"]
            except Exception:  # noqa: BLE001  (partial file of a killed job)
                continue
            pi = int(os.path.basename(f)[:4])
            embs.append(e)
            owners.append(o + off)
            keys += [(pi, int(k)) for k in ks]
            off += len(ks)
        if embs:
            emb, owner = np.concatenate(embs), np.concatenate(owners)
            for name, h in heads.items():
                sc = kscore(emb, owner, off, h)
                for j, key in enumerate(keys):
                    if key in R:
                        R[key][name] = float(sc[j])
    return R or None


def to_mat(R, key, P=None, K=None):
    P = P or (max(p for p, _ in R) + 1)
    K = K or (max(k for _, k in R) + 1)
    M = np.full((P, K), np.nan)
    for (p, k), r in R.items():
        if p < P and k < K:
            v = r.get(key)
            if v is not None:
                M[p, k] = v
    return M


def summarize(R, K=None):
    out = {}
    for m in METRICS:
        M = to_mat(R, m, K=K)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pp = np.nanmean(M, 1) if np.isfinite(M).any() else np.array([np.nan])
        pp = pp[np.isfinite(pp)]
        out[m] = (float(pp.mean()), float(pp.std(ddof=1) / math.sqrt(len(pp)))) if len(pp) > 1 else (float("nan"),) * 2
    return out


def paired(RL, RB, K):
    """per metric: (mean diff, CI lo, hi, win rate) on the common (prompt, seed) pairs, k < K."""
    common = sorted(set(k for k in RL if k[1] < K) & set(RB))
    if not common:
        return None, 0
    P = max(p for p, _ in common) + 1
    out = {}
    for m in METRICS:
        D = np.full((P, K), np.nan)
        for (p, k) in common:
            a, b = RL[(p, k)].get(m), RB[(p, k)].get(m)
            if a is not None and b is not None:
                D[p, k] = a - b
        if not np.isfinite(D).any():
            out[m] = (float("nan"),) * 4
            continue
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pp = np.nanmean(D, 1)
        mean, lo, hi = boot_ci(pp)
        d = D[np.isfinite(D)]
        win = float(((d > 0) + 0.5 * (d == 0)).mean())
        out[m] = (mean, lo, hi, win)
    return out, len(common)


# ----------------------------------------------------------------------------- 4. Best-of-N
def bon_weights(M, N):
    """P(rank r of M, by selector descending, is the max of a uniform random N-subset)."""
    w = np.zeros(M)
    for r in range(M - N + 1):
        w[r] = math.comb(M - 1 - r, N - 1) / math.comb(M, N)
    return w


def best_of_n(R, selectors=("rm_ab", "rm_dragon", "rm_dragon_so", "clap_text", "PQ")):
    M = max(k for _, k in R) + 1  # 16 for base_test
    Ns = sorted(set([n for n in (1, 4, 8, 16) if n <= M] + [M]))
    mats = {m: to_mat(R, m, K=M) for m in METRICS}
    full = np.isfinite(mats["rm_ab"]).all(1)
    res = {}
    for sel in selectors:
        S = mats[sel]
        ok = full & np.isfinite(S).all(1)
        if ok.sum() < 2:
            continue
        order = np.argsort(-S[ok], axis=1, kind="stable")
        res[sel] = {}
        for N in Ns:
            w = bon_weights(M, N)
            res[sel][N] = {}
            for m in METRICS:
                V = mats[m][ok]
                if not np.isfinite(V).all():
                    continue
                pp = (np.take_along_axis(V, order, 1) * w).sum(1)
                res[sel][N][m] = boot_ci(pp) + (int(ok.sum()),)
    return res


def equiv_n(bon_sel, metric, gain):
    """N (log-interpolated) at which Best-of-N by the training reward gives the same metric gain."""
    if not bon_sel or not math.isfinite(gain):
        return None
    pts = [(N, v[metric][0]) for N, v in sorted(bon_sel.items()) if metric in v]
    if len(pts) < 2:
        return None
    base = pts[0][1]
    g = [(N, val - base) for N, val in pts]
    if any(g1 <= g0 for (_, g0), (_, g1) in zip(g, g[1:])):
        return "n/a (BoN-by-rm_ab curve not increasing in this metric)"
    if gain <= 0:
        return "≤1"
    for (n0, g0), (n1, g1) in zip(g, g[1:]):
        if g0 <= gain <= g1:
            t = (gain - g0) / (g1 - g0)
            return f"{math.exp(math.log(n0) + t * (math.log(n1) - math.log(n0))):.1f}"
    return f">{g[-1][0]}"


# ----------------------------------------------------------------------------- 5. DDPO runs
def load_run(d, heads):
    tr, ev = jsonl(f"{d}/train_log.jsonl"), jsonl(f"{d}/eval_log.jsonl")
    if not tr and not ev:
        return None
    vals = {}  # epoch -> {(pi, k): {metric: v}}
    for f in sorted(glob.glob(f"{d}/eval_emb/ep*.npz")):
        ep = int(os.path.basename(f)[2:6])
        try:
            z = np.load(f)
            idx = z["idx"]
        except Exception:  # noqa: BLE001
            continue
        n = len(idx)
        rows = {tuple(int(t) for t in idx[j]): {m: float(z[m][j]) for m in METRICS if m in z.files}
                for j in range(n)}
        for name, h in heads.items():
            sc = kscore(z["emb"], z["owner"], n, h)
            for j in range(n):
                rows[tuple(int(t) for t in idx[j])][name] = float(sc[j])
        vals[ep] = rows
    args = json.load(open(f"{d}/args.json")) if os.path.exists(f"{d}/args.json") else {}
    stop = open(f"{d}/YIELDED").read().strip() if os.path.exists(f"{d}/YIELDED") else ""
    return {"train": tr, "eval": ev, "vals": vals, "args": args, "stop": stop, "dir": d}


def discover_runs(root, heads):
    runs, empty = {}, []
    for d in sorted(glob.glob(f"{root}/runs/ddpo/*/")):
        d = d.rstrip("/")
        name = os.path.basename(d)
        r = load_run(d, heads)
        if not r or not r["train"]:
            empty.append(name)
            continue
        tag = name.split("_")[0]
        if tag in runs:
            tag = name
        r["name"] = name
        runs[tag] = r
    order = sorted(runs, key=lambda t: (t.startswith("S"), len(t), t))
    return {t: runs[t] for t in order}, empty


def is_sanity(tag):
    return tag.startswith("S")


def first_last(tr, key, k=10):
    v = [r[key] for r in tr if r.get(key) is not None]
    return (float(np.mean(v[:k])), float(np.mean(v[-k:]))) if v else (float("nan"),) * 2


def trend(tr, key, sgn=None, k=5):
    """OLS slope per epoch of train_<key> (t ignores autocorrelation: indicative only).
    sgn = +1/-1 for a trained key -> verdict relative to the reward direction."""
    pts = [(r["epoch"], r[f"train_{key}"]) for r in tr if r.get(f"train_{key}") is not None]
    x = np.array([p[0] for p in pts], float)
    y = np.array([p[1] for p in pts], float)
    ok = np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(y) < 2 * k:
        return None
    xc = x - x.mean()
    b = float((xc * (y - y.mean())).sum() / (xc ** 2).sum())
    res = y - y.mean() - b * xc
    se = math.sqrt(float((res ** 2).sum()) / (len(y) - 2) / float((xc ** 2).sum()))
    t = b / se if se > 0 else float("nan")
    sig = math.isfinite(t) and abs(t) >= 2
    if sgn is not None:
        verdict = ("follows reward" if sgn * b > 0 else "AGAINST reward") if sig else "flat / unclear"
    else:
        verdict = ("up" if b > 0 else "down") if sig else "flat"
    return {"n": int(len(y)), "first": float(y[:k].mean()), "last": float(y[-k:].mean()), "slope": b, "t": t,
            "verdict": verdict}


def val_means(run):
    return {ep: {m: nmean([r.get(m) for r in rows.values()]) for m in METRICS} for ep, rows in run["vals"].items()}


def val_section(run):
    """all val points (epoch, updates, samples seen, metric means) + start/best/last paired."""
    if not run["vals"]:
        return [], {}
    a = run["args"]
    spe, ops = samples_per_epoch(a) or 0, a.get("opt_steps_per_epoch") or 0
    mean = val_means(run)
    eps = sorted(mean)
    if len(eps) > 25:
        eps_show = sorted(set(eps[:: max(1, len(eps) // 20)] + [eps[-1]]))
    else:
        eps_show = eps
    rows = [[str(ep), str(ep * ops), str(ep * spe)] + [mean[ep][m] for m in VAL_COLS] for ep in eps_show]
    best = max(eps, key=lambda e: mean[e]["rm_ab"] if math.isfinite(mean[e]["rm_ab"]) else -1e9)
    pd, n = paired(run["vals"][eps[-1]], run["vals"][eps[0]], K=1000) if len(eps) > 1 else (None, 0)
    return rows, {"epochs": eps, "best_rm_ab_epoch": best, "mean": {int(k): v for k, v in mean.items()},
                  "last_vs_start": pd, "last_vs_start_n": n}


def same_val_set(a, b):
    return (a.get("eval_prompts"), a.get("eval_seeds"), a.get("eval_steps")) == \
           (b.get("eval_prompts"), b.get("eval_seeds"), b.get("eval_steps"))


def matched(runs, ref_tag="A"):
    """X - ref on the val set at (i) the same epoch (= same number of updates) and (ii) the same
    number of SDE samples seen, when X and ref use different batch sizes."""
    ref = runs.get(ref_tag)
    out = {}
    if not ref or not ref["vals"]:
        return out
    spe_r = samples_per_epoch(ref["args"])

    def rebase(R, R0, Rref0):
        # difference-in-differences: (run_ep - run_0) - (ref_ep' - ref_0) per (prompt, seed), written as
        # run_ep - run_0 + ref_0 compared with ref_ep'. Same GPU -> run_0 == ref_0 and this is the plain
        # difference; a run on another GPU (5070 Ti vs 5090: bf16 kernels, VAE tile size) has a constant
        # base-model offset that this removes.
        if R0 is None or Rref0 is None:
            return R
        o = {}
        for key, rec in R.items():
            if key in R0 and key in Rref0:
                o[key] = {}
                for m in METRICS:
                    v = (rec.get(m), R0[key].get(m), Rref0[key].get(m))
                    o[key][m] = None if any(x is None for x in v) else float(v[0]) - float(v[1]) + float(v[2])
        return o

    for tag, run in runs.items():
        if tag == ref_tag or is_sanity(tag) or not run["vals"] or not same_val_set(run["args"], ref["args"]):
            continue
        rows = []
        r0, a0 = run["vals"].get(0), ref["vals"].get(0)
        if r0 and a0:
            pd, n = paired(r0, a0, K=1000)
            if pd:
                rows.append(("base offset (ep 0, raw)", 0, 0, n, pd))
        for ep in sorted(set(run["vals"]) & set(ref["vals"])):
            if ep == 0:
                continue
            pd, n = paired(rebase(run["vals"][ep], r0, a0), ref["vals"][ep], K=1000)
            if pd:
                rows.append(("same epoch", ep, ep, n, pd))
        spe = samples_per_epoch(run["args"])
        if spe and spe_r and spe != spe_r:
            for ep in sorted(run["vals"]):
                s = ep * spe
                if s and s % spe_r == 0 and s // spe_r in ref["vals"]:
                    pd, n = paired(rebase(run["vals"][ep], r0, a0), ref["vals"][s // spe_r], K=1000)
                    if pd:
                        rows.append(("same samples", ep, s // spe_r, n, pd))
        out[tag] = rows
    return out


def hack_flags(tag, where, pd, args):
    """Reward hacking judged only by evaluators that do NOT share an encoder with the reward."""
    if not pd:
        return []
    fl = []
    spec = reward_spec(args)
    trained = {k for k, _ in spec}
    fin = lambda m: m in pd and math.isfinite(pd[m][0])  # noqa: E731
    ind = [m for m in indep_metrics(args) if fin(m)]
    up = all(fin(k) and ((pd[k][1] > 0) if s > 0 else (pd[k][2] < 0)) for k, s in spec)
    if up and ind:
        down = [m for m in ind if pd[m][0] < 0]
        sig = [m for m in ind if pd[m][2] < 0]
        if len(down) == len(ind):
            fl.append(f"{tag} ({where}): trained reward significantly better, every independent evaluator "
                      f"down ({', '.join(ind)}; {len(sig)} of them significantly) -> reward hacking")
        elif sig:
            fl.append(f"{tag} ({where}): trained reward better but independent {', '.join(sig)} significantly down")
    elif up:
        fl.append(f"{tag} ({where}): trained reward better, but no independent evaluator exists for reward "
                  f"`{args.get('reward')}` -> hacking can neither be shown nor ruled out")
    if "silence_frac" not in trained and fin("silence_frac") and abs(pd["silence_frac"][0]) > 0.03 \
            and (pd["silence_frac"][1] > 0 or pd["silence_frac"][2] < 0):
        fl.append(f"{tag} ({where}): silence_frac shift {pd['silence_frac'][0]:+.3f}")
    if "rms_db" not in trained and fin("rms_db") and abs(pd["rms_db"][0]) > 1.5:
        fl.append(f"{tag} ({where}): loudness shift {pd['rms_db'][0]:+.2f} dB")
    if "clap_text" not in trained and fin("clap_text") and pd["clap_text"][2] < 0:
        fl.append(f"{tag} ({where}): prompt adherence (clap_text) significantly down {pd['clap_text'][0]:+.4f}")
    return fl


def plot_runs(runs, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        return f"(no plots: {e})"
    made = []
    main = {t: r for t, r in runs.items() if not is_sanity(t) and r["vals"]}
    panels = [("rm_ab", "val rm_ab (train reward of A-type runs)"), ("rm_dragon", "val rm_dragon (cross-RM, sys-off)"),
              ("rm_dragon_so", "val rm_dragon_so (cross-RM, sys-on)"), ("clap_text", "val clap_text"),
              ("PQ", "val Audiobox PQ"), ("CE", "val Audiobox CE"), ("silence_frac", "val silence_frac"),
              ("rms_db", "val rms dB")]
    for xmode in ["epoch", "samples"]:
        if not main:
            break
        fig, axs = plt.subplots(2, 4, figsize=(18, 8))
        for ax, (m, title) in zip(axs.flat, panels):
            for tag, run in main.items():
                mean = val_means(run)
                eps = sorted(mean)
                sc = 1 if xmode == "epoch" else (samples_per_epoch(run["args"]) or 1)
                ax.plot([e * sc for e in eps], [mean[e][m] for e in eps], marker=".", label=tag)
            ax.set_title(title)
            ax.set_xlabel("epoch" if xmode == "epoch" else "SDE samples seen")
            ax.grid(alpha=.3)
        axs.flat[0].legend()
        fig.tight_layout()
        fn = f"ddpo_val_curves{'' if xmode == 'epoch' else '_by_samples'}.png"
        fig.savefig(f"{out}/{fn}", dpi=110)
        plt.close(fig)
        made.append(fn)
    fig, axs = plt.subplots(1, 4, figsize=(18, 4))
    for ax, (m, title) in zip(axs, [("train_rm_ab", "train rm_ab (SDE samples, MA 10)"),
                                    ("ratio_dev", "|ratio-1| (MA 10)"), ("grad_norm", "grad norm (MA 10)"),
                                    ("train_silence_frac", "train silence_frac (MA 10)")]):
        for tag, run in runs.items():
            if is_sanity(tag):
                continue
            tr = [r for r in run["train"] if r.get(m) is not None]
            if not tr:
                continue
            y = np.array([r[m] for r in tr], float)
            k = min(10, len(y))
            ax.plot([r["epoch"] for r in tr][k - 1:], np.convolve(y, np.ones(k) / k, "valid"), label=tag)
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=.3)
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(f"{out}/ddpo_train_curves.png", dpi=110)
    plt.close(fig)
    made.append("ddpo_train_curves.png")
    san = {t: r for t, r in runs.items() if is_sanity(t)}
    if san:
        fig, axs = plt.subplots(1, len(san), figsize=(6 * len(san), 4), squeeze=False)
        for ax, (tag, run) in zip(axs[0], san.items()):
            for key, sgn in reward_spec(run["args"]):
                tr = [r for r in run["train"] if r.get(f"train_{key}") is not None]
                y = np.array([r[f"train_{key}"] for r in tr], float)
                ax.plot([r["epoch"] for r in tr], y, ".", alpha=.5, label=f"train {key}")
                k = min(5, len(y))
                if k:
                    ax.plot([r["epoch"] for r in tr][k - 1:], np.convolve(y, np.ones(k) / k, "valid"),
                            label=f"MA {k} (reward {'max' if sgn > 0 else 'min'})")
            ax.set_title(f"{tag}: {run['args'].get('reward')}")
            ax.set_xlabel("epoch")
            ax.grid(alpha=.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(f"{out}/ddpo_sanity.png", dpi=110)
        plt.close(fig)
        made.append("ddpo_sanity.png")
    return ", ".join(made)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=(os.environ.get("DEEPMIR_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    ap.add_argument("--out", default="")
    ap.add_argument("--split-json", default="")
    a = ap.parse_args()
    root, out = a.root, a.out or f"{a.root}/report"
    os.makedirs(out, exist_ok=True)
    split = json.load(open(a.split_json or f"{root}/data/musiccaps/split_seed0.json", encoding="utf-8"))
    md, js = ["# Overnight report (auto-generated by make_report.py)\n"], {}

    # 1. RM CV
    md.append("## 1. Reward models: 5-fold prompt-disjoint CV pairwise accuracy (mean over seeds)\n")
    md.append("`rm` = clip-level RM alone; `rm+sys` = with learned per-system offsets; `system_bt` = "
              "system-identity Bradley-Terry baseline; `Δ` = (rm or rm+sys) − system_bt per fold.\n")
    for sub, label in [("diag", "v1 music-CLAP MLP (broken CLAP)"), ("diag_ab", "v2 Audiobox MLP"),
                       ("diag_dragon", "v3 DRAGON, larger_clap_music (broken CLAP)"),
                       ("diag_dragon_gen", "v4 DRAGON, larger_clap_general")]:
        rows, j = cv_table(root, sub)
        js[f"cv_{sub}"] = j
        md.append(f"### {label} (`rm_runs/{sub}`)\n")
        md.append(md_table(["config", "seeds", "rm", "rm+sys", "system_bt", "Δ", "musicality", "fidelity"], rows)
                  if rows else "(no results)")
        md.append("")
    heads, hinfo = pick_heads(root, js.get("cv_diag_dragon_gen", {}))
    js["cross_rm_heads"] = hinfo
    md.append("Cross-RM heads used for rescoring: " + (json.dumps(hinfo) if hinfo else
              "**none** (v4 not finished) — rm_dragon columns are empty") + "\n")

    # 2. base
    E = f"{root}/runs/eval"
    base = load_gen(f"{E}/base_test", heads)
    md.append("## 2. Base ACE-Step 1.5 SFT on the MusicCaps test split (10 s, 50 ODE steps)\n")
    if base:
        s = summarize(base)
        js["base_test"] = {"n_clips": len(base), "summary": s}
        md.append(f"{len(base)} clips ({len(set(p for p, _ in base))} prompts, batch "
                  f"{sorted({str(r.get('bs')) for r in base.values()})}). Mean ± SE over prompts.\n")
        md.append(md_table(["metric", "mean", "SE"], [[m, s[m][0], s[m][1]] for m in METRICS]))
    else:
        md.append("(base_test missing)")
    md.append("")

    # 3. Best-of-N
    md.append("## 3. Best-of-N on the base model (exact expectation over N-subsets of 16 seeds; 95% bootstrap CI)\n")
    bon = best_of_n(base) if base else {}
    js["best_of_n"] = {s: {N: {m: v[:3] for m, v in d.items()} for N, d in v2.items()} for s, v2 in bon.items()}
    for sel, byN in bon.items():
        md.append(f"### selector = `{sel}` (rows: N; values: mean of selected clip; self-evaluation is "
                  f"optimistic — read the other columns)\n")
        cols = ["rm_ab", "rm_dragon", "rm_dragon_so", "clap_text", "PQ", "CE", "CU", "PC", "silence_frac", "rms_db"]
        rows = [[f"N={N}"] + [d.get(m, (float('nan'),))[0] for m in cols] for N, d in sorted(byN.items())]
        g = byN[max(byN)]
        g1 = byN.get(1, {})
        rows.append([f"Δ({max(byN)}−1)"] + [(g[m][0] - g1[m][0]) if m in g and m in g1 else float("nan") for m in cols])
        md.append(md_table(["N"] + cols, rows))
        md.append("")

    # 4. DDPO runs
    runs, empty = discover_runs(root, heads)
    md.append("## 4. DDPO runs\n")
    if empty:
        md.append(f"Run dirs with no completed epoch (failed / not started, ignored): {', '.join(empty)}\n")
    md.append("### 4.0 Evaluator independence\n")
    md.append("Only evaluators that share no encoder with the training reward count as evidence against reward "
              "hacking (rm_ab and the Audiobox axes CE/CU/PC/PQ share the Audiobox embedding; rm_dragon, "
              "rm_dragon_so and clap_text share larger_clap_general).\n")
    md.append(md_table(["run", "reward", "shares encoder with reward", "independent evaluators"],
                       [[t, f"`{r['args'].get('reward')}`",
                         ", ".join(m for m in HIGHER if m not in indep_metrics(r["args"])) or "–",
                         ", ".join(indep_metrics(r["args"])) or "**none**"] for t, r in runs.items()]))
    md.append("")
    js["ddpo"], flags = {}, []
    trend_keys = ["rm_ab", "PQ", "CE", "CU", "PC", "clap_text", "rms_db", "silence_frac"]
    for tag, run in runs.items():
        tr, args = run["train"], run["args"]
        spec = reward_spec(args)
        last = tr[-1]
        diag = {k: first_last(tr, k) for k in ["clipfrac", "clipfrac_first", "ratio_dev", "sample_logp_dev",
                                               "approx_kl", "grad_norm"]}
        trends = {}
        for k, s in spec:
            trends[k] = (s, trend(tr, k, s))
        for k in trend_keys:
            if k not in trends:
                trends[k] = (None, trend(tr, k))
        vrows, vj = val_section(run)
        js["ddpo"][tag] = {"name": run["name"], "args": args, "epochs": len(tr), "wall_h": last.get("wall_h"),
                           "stop": run["stop"], "diag_first10_last10": diag,
                           "train_trends": {k: v[1] for k, v in trends.items()}, "val": vj,
                           "mean_epoch_s": float(np.mean([r["epoch_s"] for r in tr])),
                           "max_mem_gib": max((r.get("mem_gib", 0) for r in tr), default=None)}
        md.append(f"### {tag} (`runs/ddpo/{run['name']}`)\n")
        md.append(f"{run_desc(args)}.\n")
        md.append(f"{len(tr)} epochs, {fmt(last.get('wall_h'), 2)} h, {js['ddpo'][tag]['mean_epoch_s']:.1f} s/epoch, "
                  f"mem {fmt(js['ddpo'][tag]['max_mem_gib'], 2)} GiB; "
                  f"{'stopped: ' + run['stop'] if run['stop'] else 'not yielded'}.\n")
        md.append("Update diagnostics, mean of first 10 → last 10 epochs (clipfrac_first and sample_logp_dev must be "
                  "0: the first minibatch is exactly on-policy): " + ", ".join(
                      f"{k} {fmt(v[0], 5)} → {fmt(v[1], 5)}" for k, v in diag.items()) + "\n")
        md.append("Train metrics on the SDE samples (first 5 vs last 5 epochs; OLS slope per epoch, t ignores "
                  "autocorrelation):\n")
        md.append(md_table(["train metric", "role", "first 5", "last 5", "slope/epoch", "t", "verdict"],
                           [[k, ("TRAINED (" + ("max" if s > 0 else "min") + ")") if s is not None else "–",
                             v["first"], v["last"], f"{v['slope']:+.2e}", f"{v['t']:+.1f}", v["verdict"]]
                            for k, (s, v) in trends.items() if v]))
        md.append("")
        if vrows:
            md.append("Val (ODE): every val point\n")
            md.append(md_table(["epoch", "updates", "samples"] + VAL_COLS, vrows))
            if vj.get("last_vs_start"):
                lvs = vj["last_vs_start"]
                md.append(f"\nlast − start (paired over {vj['last_vs_start_n']} val clips, 95% CI over val prompts; "
                          f"* = excludes 0): " + ", ".join(f"{m} {ci_str(*lvs[m][:3])}" for m in
                                                           ["rm_ab", "rm_dragon", "rm_dragon_so", "clap_text", "PQ",
                                                            "silence_frac"]))
                flags += hack_flags(tag, "val last vs start", lvs, args)
            md.append(f"\nbest val rm_ab at epoch {vj['best_rm_ab_epoch']} (selection on val; test uses `latest` "
                      f"unless stated).\n")
        else:
            md.append("(no val evals)\n")
    js["sanity"] = {t: {k: v for k, v in js["ddpo"][t]["train_trends"].items() if k in
                        {kk for kk, _ in reward_spec(runs[t]["args"])}} for t in runs if is_sanity(t)}
    mt = matched(runs)
    js["matched_vs_A"] = {t: [{"kind": k, "ep": e, "ep_A": eA, "n": n, "diff": pd} for k, e, eA, n, pd in rows]
                          for t, rows in mt.items()}
    if mt:
        md.append("### 4.1 Matched comparisons on the val set: run − A (paired on identical val prompt, seed)\n")
        md.append("`same epoch` = same number of LoRA updates; `same samples` = same number of SDE samples seen "
                  "(matters when the batch differs). The `base offset` row is the raw epoch-0 difference (base model "
                  "under both runs): exactly 0 on the same GPU; nonzero when the run used another GPU (5070 Ti vs 5090). "
                  "Every other row is the difference-in-differences (run_ep − run_0) − (A_ep − A_0) per val clip, "
                  "which removes that offset.\n")
        for tag, rows in mt.items():
            md.append(f"#### {tag} − A\n")
            md.append(md_table(["match", f"{tag} ep", "A ep", "pairs", "Δ rm_ab", "Δ rm_dragon", "Δ clap_text", "Δ PQ",
                                "Δ silence"],
                               [[k, str(e), str(eA), str(n)] + [ci_str(*pd[m][:3]) for m in
                                                               ["rm_ab", "rm_dragon", "clap_text", "PQ", "silence_frac"]]
                                for k, e, eA, n, pd in rows]))
            md.append("")
    md.append("Plots: " + (plot_runs(runs, out) if runs else "(no runs)") + "\n")

    # 5. paired test
    md.append("## 5. Test split: DDPO adapters vs base, paired on identical (prompt, seed), k = 0..3\n")
    md.append("Δ = adapter − base, mean over prompts [95% bootstrap CI]; * = CI excludes 0; win = share of "
              "pairs where the adapter scores higher. All test sets are generated on one 5070 Ti with 4 clips per call "
              "(the same batch shape and seeds as base_test), so the pairs differ only in the LoRA.\n")
    tests = {}
    for d in sorted(glob.glob(f"{E}/*_test")):
        t = os.path.basename(d)[:-5]
        if t in ("base", "base5090"):
            continue
        tests[t] = load_gen(d, heads)
    b5090 = load_gen(f"{E}/base5090_test", heads)
    js["paired_test"] = {}
    if b5090 and base:
        pd, n = paired(b5090, base, K=4)
        js["paired_test"]["null_base5090_vs_base_5070ti"] = {"n_pairs": n, "diff": pd}
        md.append(f"### Null control: base on 5090 − base on 5070 Ti, same seeds ({n} pairs)\n")
        md.append(md_table(["metric", "Δ [CI]", "win"], [[m, ci_str(*pd[m][:3]), pd[m][3]] for m in SHOW]))
        md.append("")
    for tag, R in tests.items():
        if not R or not base:
            md.append(f"- {tag}_test: (missing or empty)")
            continue
        args = runs[tag]["args"] if tag in runs else {}
        pd, n = paired(R, base, K=4)
        if not pd:
            md.append(f"- {tag}_test: no (prompt, seed) pair in common with base_test")
            continue
        bs_t, bs_b = sorted({str(r.get("bs")) for r in R.values()}), sorted({str(r.get("bs")) for r in base.values()})
        js["paired_test"][tag] = {"n_pairs": n, "ref": "base_test", "diff": pd, "bs": bs_t, "bs_base": bs_b}
        md.append(f"### {tag} − base_test ({n} pairs; batch {bs_t} vs base {bs_b})\n")
        if bs_t != bs_b:
            md.append("**Batch shapes differ from base_test: part of Δ may be numerical, not the LoRA.**\n")
        md.append(md_table(["metric", "Δ vs base [CI]", "win"], [[m, ci_str(*pd[m][:3]), pd[m][3]] for m in SHOW]))
        if {k for k, _ in reward_spec(args)} == {"rm_ab"}:
            eqn = {m: equiv_n(bon.get("rm_ab"), m, pd[m][0]) for m in ["rm_ab", "rm_dragon", "clap_text", "PQ"]}
            js["paired_test"][tag]["bon_equiv_N_by_rm_ab_selection"] = eqn
            md.append(f"\nBest-of-N equivalent (base + rm_ab selection giving the same Δ): {eqn}\n")
        flags += hack_flags(tag, "test", pd, args)
        md.append("")

    # 6. 30 s sets
    md.append("## 6. 30 s listening sets (40 test prompts × 2 seeds) vs base30\n")
    b30 = load_gen(f"{E}/base30", heads)
    js["set30"] = {}
    sets30 = {}
    for d in sorted(glob.glob(f"{E}/*30")):
        t = os.path.basename(d)[:-2].rstrip("_")  # A30 -> A, A2_30 -> A2
        if t != "base":
            sets30[t] = load_gen(d, heads)
    if not sets30:
        md.append("(no 30 s sets)")
    for tag, R in sets30.items():
        if not R or not b30:
            md.append(f"- {tag}30: (missing)")
            continue
        pd, n = paired(R, b30, K=2)
        if not pd:
            continue
        js["set30"][tag] = {"n_pairs": n, "diff": pd}
        md.append(f"### {tag}30 − base30 ({n} pairs)\n")
        md.append(md_table(["metric", "Δ [CI]", "win"], [[m, ci_str(*pd[m][:3]), pd[m][3]] for m in SHOW]))
        flags += hack_flags(tag, "30 s set", pd, runs[tag]["args"] if tag in runs else {})
        md.append("")
    md.append("## 7. Reward-hacking flags\n")
    md.append("\n".join(f"- {f}" for f in flags) if flags else "- none triggered (heuristics: trained reward "
              "significantly up while every independent evaluator is down; silence ±0.03; loudness ±1.5 dB; "
              "clap_text significantly down)")
    js["flags"] = flags
    md.append("")

    # 8. listening list
    md.append("## 8. Listening list\n")
    caps = split["test"]
    if b30:
        for tag, R in sets30.items():
            if not R:
                continue
            gains = []
            for p in sorted(set(pp for pp, _ in R)):
                d = [R[(p, k)]["rm_ab"] - b30[(p, k)]["rm_ab"] for k in range(2) if (p, k) in R and (p, k) in b30]
                if d:
                    gains.append((float(np.mean(d)), p))
            gains.sort()
            md.append(f"### {tag}30 vs base30: 4 biggest rm_ab gains and 4 biggest drops\n")
            rows = []
            for g, p in gains[-4:][::-1] + gains[:4]:
                yt = caps[p]["ytid"]
                rows.append([f"{g:+.3f}", caps[p]["caption"][:90].replace("|", "/"),
                             f"runs/eval/base30/audio/{p:04d}_{yt}_k0.wav", f"runs/eval/{tag}30/audio/{p:04d}_{yt}_k0.wav"])
            md.append(md_table(["Δrm_ab", "caption", "base", tag], rows))
            md.append("")
    md.append("Other audio: `runs/eval/<tag>_test/audio/` (first 10 test prompts), "
              "`runs/ddpo/<run>/eval_audio/epXXXX/` (4 val prompts per val point).\n")
    if BAD_LINES:
        md.append("## Appendix: corrupt jsonl lines skipped\n")
        md.append("\n".join(f"- {p}: {n}" for p, n in BAD_LINES.items()))
    js["bad_jsonl_lines"] = BAD_LINES

    open(f"{out}/report.md", "w", encoding="utf-8").write("\n".join(md))
    json.dump(js, open(f"{out}/report.json", "w"), indent=1, default=lambda o: None)
    print(f"[report] wrote {out}/report.md ({len(md)} blocks), heads={list(heads)}, runs={list(runs)}, "
          f"empty={empty}, tests={[t for t, R in tests.items() if R]}, set30={[t for t, R in sets30.items() if R]}, "
          f"base={'yes' if base else 'no'}, flags={len(flags)}, bad_lines={sum(BAD_LINES.values())}")


if __name__ == "__main__":
    main()
