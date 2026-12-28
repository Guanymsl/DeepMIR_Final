"""Phase 22d offline Best-of-N analysis (PREREG_P22D_BON.md sections 3-5).  CPU only, numpy only; never a controller item.

Input: the bon_scores.json of each accepted t22bon_score_<tag> job (one row per clip, k = 0..31, M3 = selector), optionally
the t22bon_gen outcomes (xhw diagnostic, H2) and the t22_eval eval_metrics.json tables (RTX 5070 Ti scores of k = 0..15, H3).

Estimator (section 3): T_N^x(p) = sum_r w_{M,N}(r) x_(r), w_{M,N}(r) = C(M-1-r, N-1)/C(M, N), ranks by M3 descending with ties
to the lower k (bon10.expected_bon, imported unchanged, sha256 pinned); exact, no Monte Carlo.  N in {1, 2, 4, 8, 16, 32}.
sigma = mean_p sd_k / c4(M) with the exact c4; R_N = dM3_N / sigma_w; Q_N = dq_N / sigma_q; rho, beta pooled within-prompt;
TR_N = dq_N - beta dM3_N.  Prompt-cluster bootstrap B = 10000, numpy default_rng(20261216), one (B, P) draw shared by every
arm (paired by prompt); every statistic re-estimated in each replicate; percentile CIs.

apply_prereg_m3.py (the frozen 12-15 BoN prereg, M = 16) is a script with module-level execution and an asserted prereg
hash, so it is not imported; core() below is its stats() generalised to any M and N set, and test_bon32.py checks that core()
reproduces its frozen output bon_m3_primary_instr20.json (M = 16, c4 = 0.98348, B = 10000, seed 0) to 1e-12.

usage: python bon32.py --scores TAG=bon_scores.json [...] --out OUT.json [--gen TAG=results/t22bon_gen_TAG.json ...]
                       [--eval TAG=eval_metrics.json ...] [--B 10000]
TAG in a0, a3_u160, a1_u160, a1_u640.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BON10 = HERE.parents[1] / "code" / "bon10.py"            # code/bon10.py of this repository (sha256 pinned below)
BON10_SHA256 = "674a16b98d9919f54ddb642a385ce0daf36254af68f378fb7d73c3423164edb8"
if hashlib.sha256(BON10.read_bytes()).hexdigest() != BON10_SHA256:
    raise SystemExit("bon10.py differs from the pinned copy")
sys.path.insert(0, str(BON10.parent))
from bon10 import bon_weights, expected_bon  # noqa: E402

M_ALL, K_BASE = 32, 16
NS = (1, 2, 4, 8, 16, 32)
NS16 = (1, 2, 4, 8, 16)
B_DEFAULT, SEED = 10000, 20261216
NFE_PER_CLIP = 50                             # standard_nft.json: 50 steps, guidance 1.0 (one forward pass per step)
SELECTOR = "m3"
METRICS = ("m3", "clap", "pq", "ce", "cu", "pc", "muq", "centroid", "rolloff85", "hf_ratio", "bw30",
           "trailing_silent_seconds", "silence_fraction", "clipping_ratio")
DERIVED = {"bw30_below_4khz": lambda row: (None if not finite(row.get("bw30")) else float(row["bw30"] < 4000.0))}
QUALITY = ("pq", "ce", "clap")                # PE1
PE2_METRICS = ("m3", "pq", "ce", "clap")
TAGS = ("a0", "a3_u160", "a1_u160", "a1_u640")


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def c4(n):
    """E[s]/sigma for a normal sample of size n (exact)."""
    return math.sqrt(2.0 / (n - 1)) * math.exp(math.lgamma(n / 2) - math.lgamma((n - 1) / 2))


# ---------------------------------------------------------------------------------------------------- core statistics
def per_prompt(S, V, Ns):
    """Per-prompt pieces every bootstrap replicate re-uses.  S: [P, M] selector; V: {name: [P, M]} (rows with a non-finite
    value are NaN for that metric only)."""
    out = {"T_S": np.stack([expected_bon(S, S, N) for N in Ns], 1), "sd_S": S.std(1, ddof=1),
           "Sc": S - S.mean(1, keepdims=True), "m": {}}
    for n, x in V.items():
        ok = np.isfinite(x).all(1)
        xf = np.where(ok[:, None], x, 0.0)
        T = np.stack([expected_bon(xf, S, N) for N in Ns], 1)
        xc = xf - xf.mean(1, keepdims=True)
        out["m"][n] = {"ok": ok, "T": np.where(ok[:, None], T, np.nan), "sd": np.where(ok, xf.std(1, ddof=1), np.nan),
                       "sxy": np.where(ok, (out["Sc"] * xc).sum(1), np.nan),
                       "sxx": (out["Sc"] ** 2).sum(1), "syy": np.where(ok, (xc ** 2).sum(1), np.nan)}
    return out


def core(pp, ix, c4val):
    """apply_prereg_m3.stats() on the prompt multiset ix (rows of ix are replicates; a 1-D ix is one replicate).
    Prompts excluded for a metric (NaN) drop out of that metric's means / sums."""
    ix = np.atleast_2d(ix)
    s_w = pp["sd_S"][ix].mean(1) / c4val                                   # [B]
    TS = pp["T_S"][ix]                                                       # [B, P, nN]
    dRM = (TS - TS[:, :, :1]).mean(1)                                        # [B, nN]
    res = {"sigma_w": s_w, "dRM": dRM, "R": dRM / s_w[:, None], "mu_S": TS.mean(1), "m": {}}
    for n, d in pp["m"].items():
        T = d["T"][ix]
        mu = np.nanmean(T, 1)
        dq = np.nanmean(T - T[:, :, :1], 1)
        s_q = np.nanmean(d["sd"][ix], 1) / c4val
        sxy, sxx, syy = np.nansum(d["sxy"][ix], 1), np.nansum(np.where(np.isnan(d["sxy"][ix]), np.nan, d["sxx"][ix]), 1), \
            np.nansum(d["syy"][ix], 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            beta = np.where(sxx > 0, sxy / sxx, np.nan)
            rho = np.where(syy > 0, sxy / np.sqrt(sxx * syy), np.nan)
            Q = np.where(s_q[:, None] > 0, dq / s_q[:, None], np.nan)
        res["m"][n] = {"mu": mu, "dq": dq, "Q": Q, "sigma": s_q, "beta": beta, "rho": rho, "TR": dq - beta[:, None] * dRM}
    return res


def pct(v, level=0.95):
    v = np.asarray(v, float)
    lo, hi = np.nanpercentile(v, [100 * (1 - level) / 2, 100 * (1 + level) / 2], axis=0)
    return [lo.tolist(), hi.tolist()] if np.ndim(lo) else [float(lo), float(hi)]


# ---------------------------------------------------------------------------------------------------- data
def load_scores(path):
    """{example_id: {k: row}} and the file's metadata."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    pool = {}
    for r in d["rows"]:
        pool.setdefault(r["example_id"], {})[int(r["k"])] = r
    return pool, {k: v for k, v in d.items() if k != "rows"}


def tables(pool, ids, ks, names=METRICS):
    """S [P, len(ks)] and V {metric: [P, len(ks)]} with NaN for non-finite values."""
    def col(get):
        return np.array([[get(pool[i][k]) if finite(get(pool[i][k])) else np.nan for k in ks] for i in ids], float)
    S = col(lambda r: r.get(SELECTOR))
    V = {n: col(lambda r, n=n: r.get(n)) for n in names}
    V.update({n: col(f) for n, f in DERIVED.items()})
    return S, V


# ---------------------------------------------------------------------------------------------------- analysis
def summarize(obs, reps, Ns, names, pe1_level):
    """Point estimates and CIs of one pool (curves S1, diminishing returns S2, winner's curse S3)."""
    j = {N: i for i, N in enumerate(Ns)}
    out = {"sigma_w": float(obs["sigma_w"][0]), "sigma_w_ci95": pct(reps["sigma_w"]),
           "m3_mu_N": dict(zip(Ns, obs["mu_S"][0].tolist())), "m3_mu_N_ci95": dict(zip(Ns, zip(*pct(reps["mu_S"])))),
           "I_N_raw": dict(zip(Ns, obs["dRM"][0].tolist())), "I_N_raw_ci95": dict(zip(Ns, zip(*pct(reps["dRM"])))),
           "R_N": dict(zip(Ns, obs["R"][0].tolist())), "R_N_ci95": dict(zip(Ns, zip(*pct(reps["R"])))), "metrics": {}}
    dbl = [N for N in Ns if N > 1 and N // 2 in j]
    for n in names:
        o, r = obs["m"][n], reps["m"][n]
        mu, dq = o["mu"][0], o["dq"][0]
        m = {"mu_N": dict(zip(Ns, mu.tolist())), "mu_N_ci95": dict(zip(Ns, zip(*pct(r["mu"])))),
             "dq_N": dict(zip(Ns, dq.tolist())), "dq_N_ci95": dict(zip(Ns, zip(*pct(r["dq"])))),
             "Q_N": dict(zip(Ns, o["Q"][0].tolist())), "rho_within": float(o["rho"][0]), "beta_within": float(o["beta"][0]),
             "rho_ci95": pct(r["rho"]), "beta_ci95": pct(r["beta"]),
             "TR_N": dict(zip(Ns, o["TR"][0].tolist())), "TR_N_ci95": dict(zip(Ns, zip(*pct(r["TR"])))),
             "transfer_ratio_Q_over_R": {N: (float(o["Q"][0][j[N]] / obs["R"][0][j[N]]) if obs["R"][0][j[N]] else None)
                                         for N in Ns if N > 1}}
        Nmax = Ns[-1]
        m["dq_max_ci_bonferroni"] = pct(r["dq"][:, j[Nmax]], pe1_level)
        # S2 diminishing returns: per-doubling increments, last / previous increment, dq_8 / dq_max, N_50
        inc = {N: (mu[j[N]] - mu[j[N // 2]]) for N in dbl}
        inc_r = {N: r["mu"][:, j[N]] - r["mu"][:, j[N // 2]] for N in dbl}
        m["increments"] = {f"{N // 2}->{N}": float(v) for N, v in inc.items()}
        m["increments_ci95"] = {f"{N // 2}->{N}": pct(inc_r[N]) for N in dbl}
        if len(dbl) >= 2:
            a, b = dbl[-1], dbl[-2]
            with np.errstate(invalid="ignore", divide="ignore"):
                m["last_over_previous_increment"] = float(inc[a] / inc[b]) if inc[b] else None
                m["last_over_previous_increment_ci95"] = pct(inc_r[a] / inc_r[b])
                if 8 in j:
                    m["dq8_over_dqmax"] = float(dq[j[8]] / dq[j[Nmax]]) if dq[j[Nmax]] else None
                    m["dq8_over_dqmax_ci95"] = pct(r["dq"][:, j[8]] / r["dq"][:, j[Nmax]])
        half = 0.5 * dq[j[Nmax]]
        m["N50"] = next((N for N in Ns if (dq[j[N]] >= half if half >= 0 else dq[j[N]] <= half)), None)
        out["metrics"][n] = m
    return out


def analyse_pool(S, V, Ns, draws, pe1_level, names=None):
    names = list(V) if names is None else names
    c = c4(S.shape[1])
    pp = per_prompt(S, {n: V[n] for n in names}, Ns)
    obs, reps = core(pp, np.arange(S.shape[0]), c), core(pp, draws, c)
    return summarize(obs, reps, Ns, names, pe1_level), pp, obs, reps


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", action="append", default=[], help="TAG=bon_scores.json")
    ap.add_argument("--gen", action="append", default=[], help="TAG=results/t22bon_gen_TAG.json (xhw, H2)")
    ap.add_argument("--eval", action="append", default=[], help="TAG=eval_metrics.json of the arm's t22_eval (H3)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    a = ap.parse_args(argv)
    pools, meta = {}, {}
    for spec in a.scores:
        tag, path = spec.split("=", 1)
        if tag not in TAGS:
            raise SystemExit(f"unknown arm tag {tag}")
        pools[tag], meta[tag] = load_scores(path)
    res = {"prereg": "PREREG_P22D_BON.md", "B": a.B, "seed": SEED, "Ns": list(NS), "M": M_ALL,
           "arms_present": sorted(pools), "arms_missing": [t for t in TAGS if t not in pools], "arms": {}}
    # prompt sets: each arm excludes prompts with any non-finite / missing M3 among its 32 candidates (section 5)
    keep, excluded = {}, {}
    for tag, pool in pools.items():
        ids = sorted(pool)
        good = [i for i in ids if all(k in pool[i] and finite(pool[i][k].get(SELECTOR)) for k in range(M_ALL))]
        keep[tag], excluded[tag] = good, sorted(set(ids) - set(good))
    common = sorted(set.intersection(*map(set, keep.values()))) if keep else []
    rng = np.random.default_rng(SEED)
    draws_common = rng.integers(0, len(common), (a.B, len(common))) if common else None
    n_pe1 = len(QUALITY) * len(TAGS)
    pe1_level = 1 - 0.05 / n_pe1
    per_prompt_T = {}
    for tag in pools:
        ids = keep[tag]
        pos = {i: n for n, i in enumerate(ids)}
        draws = np.array([[pos[common[x]] for x in row] for row in draws_common]) if set(common) <= set(ids) and \
            len(ids) == len(common) else np.random.default_rng(SEED).integers(0, len(ids), (a.B, len(ids)))
        S, V = tables(pools[tag], ids, range(M_ALL))
        summ, pp, obs, reps = analyse_pool(S, V, NS, draws, pe1_level)
        arm = {"prompts": len(ids), "excluded_prompts": excluded[tag],
               "nonfinite_prompts_per_metric": {n: int((~pp["m"][n]["ok"]).sum()) for n in V}, **summ}
        # S3: the same arm's 16-candidate pool (k = 0..15) at N <= 16, same prompts and draws
        S16, V16 = tables(pools[tag], ids, range(K_BASE), names=QUALITY)
        s16, _, _, _ = analyse_pool(S16, {n: V16[n] for n in QUALITY}, NS16, draws, pe1_level)
        arm["pool16"] = {"R_N": s16["R_N"], "R_N_ci95": s16["R_N_ci95"],
                         "dq_N": {n: s16["metrics"][n]["dq_N"] for n in QUALITY}}
        # H1: half shift (k16_31 - k0_15) per prompt, paired; S1 per half
        h1 = {}
        for n in (SELECTOR,) + METRICS[1:]:
            x = np.array([[pools[tag][i][k].get(n) if finite(pools[tag][i][k].get(n)) else np.nan for k in range(M_ALL)]
                          for i in ids], float)
            diff = np.nanmean(x[:, K_BASE:], 1) - np.nanmean(x[:, :K_BASE], 1)
            ok = np.isfinite(diff)
            bd = np.where(ok[draws], diff[draws], np.nan)
            h1[n] = {"mean": float(np.nanmean(diff)), "ci95": pct(np.nanmean(bd, 1)), "prompts": int(ok.sum())}
        arm["H1_half_shift"] = h1
        arm["H1_m3_ci_excludes_0"] = not (h1[SELECTOR]["ci95"][0] <= 0 <= h1[SELECTOR]["ci95"][1])
        halves = {}
        for name, ks in (("k0_15", range(K_BASE)), ("k16_31", range(K_BASE, M_ALL))):
            Sh, Vh = tables(pools[tag], ids, ks, names=QUALITY)
            sh, _, _, _ = analyse_pool(Sh, {n: Vh[n] for n in QUALITY}, NS16, draws, pe1_level)
            halves[name] = {"R_N": sh["R_N"], "dq_N": {n: sh["metrics"][n]["dq_N"] for n in QUALITY},
                            "dq_N_ci95": {n: sh["metrics"][n]["dq_N_ci95"] for n in QUALITY}}
        arm["S1_by_half"] = halves
        # S5: quality-compute table
        hw = meta[tag].get("hardware") or {}
        gsec = hw.get("gen_seconds_mean") or {}
        m3s = (meta[tag].get("scorer") or {}).get("m3_wall_seconds")
        per_clip_m3 = m3s / (len(ids) * M_ALL) if finite(m3s) else None
        arm["S5_quality_compute"] = [
            {"N": N, "NFE_per_selected_clip": NFE_PER_CLIP * N,
             "gen_gpu_seconds_per_selected_clip": {h: (N * v if finite(v) else None) for h, v in gsec.items()},
             "selection_gpu_seconds_per_selected_clip": N * per_clip_m3 if per_clip_m3 is not None else None,
             "quality": {n: arm["metrics"][n]["mu_N"][N] for n in PE2_METRICS if n != SELECTOR} |
                        {"m3": arm["m3_mu_N"][N]}} for N in NS]
        arm["hardware"] = hw
        res["arms"][tag] = arm
        rows = [pos[i] for i in common]          # PE2 uses the prompts every present arm kept, in one order
        per_prompt_T[tag] = {"S": pp["T_S"][rows], **{n: pp["m"][n]["T"][rows] for n in PE2_METRICS if n != SELECTOR}}
    # PE1 flags (Bonferroni over 12 = 3 metrics x 4 arms, missing arms included in the family)
    res["PE1"] = {"family": n_pe1, "level": pe1_level, "estimates": {
        f"{tag}/{q}": {"dq32": res["arms"][tag]["metrics"][q]["dq_N"][32],
                       "ci": res["arms"][tag]["metrics"][q]["dq_max_ci_bonferroni"],
                       "verdict": ("transfers" if res["arms"][tag]["metrics"][q]["dq_max_ci_bonferroni"][0] > 0 else
                                   "negative transfer" if res["arms"][tag]["metrics"][q]["dq_max_ci_bonferroni"][1] < 0
                                   else "inconclusive")}
        for tag in TAGS if tag in res["arms"] for q in QUALITY}}
    # PE2: mu_32(A0) - mu_1(A1 uU), paired by prompt (common prompts), Bonferroni over 8
    pe2 = {"family": 8, "level": 1 - 0.05 / 8, "prompts": len(common), "estimates": {}}
    jN = {N: i for i, N in enumerate(NS)}
    if "a0" in per_prompt_T:
        for U, tag in ((160, "a1_u160"), (640, "a1_u640")):
            if tag not in per_prompt_T:
                pe2["estimates"].update({f"{q}/u{U}": "arm missing" for q in PE2_METRICS})
                continue
            for q in PE2_METRICS:
                key = "S" if q == SELECTOR else q
                d = per_prompt_T["a0"][key][:, jN[32]] - per_prompt_T[tag][key][:, jN[1]]
                bd = np.where(np.isfinite(d)[draws_common], d[draws_common], np.nan)
                pe2["estimates"][f"{q}/u{U}"] = {"D": float(np.nanmean(d)), "ci": pct(np.nanmean(bd, 1), pe2["level"]),
                                                 "ci95": pct(np.nanmean(bd, 1))}
            for N in NS:                      # secondary: matched-N contrasts mu_N(A1) - mu_N(A0)
                for q in PE2_METRICS:
                    key = "S" if q == SELECTOR else q
                    d = per_prompt_T[tag][key][:, jN[N]] - per_prompt_T["a0"][key][:, jN[N]]
                    bd = np.where(np.isfinite(d)[draws_common], d[draws_common], np.nan)
                    pe2.setdefault("matched_N", {})[f"{q}/u{U}/N{N}"] = {"mean": float(np.nanmean(d)),
                                                                          "ci95": pct(np.nanmean(bd, 1))}
    else:
        pe2["estimates"] = "A0 missing"
    res["PE2"] = pe2
    # H2 (xhw) and H3 (scorer agreement with the RTX 5070 Ti t22_eval tables), report only
    res["H2_xhw"] = {}
    for spec in a.gen:
        tag, path = spec.split("=", 1)
        res["H2_xhw"][tag] = json.loads(Path(path).read_text(encoding="utf-8")).get("xhw")
    res["H3_scorer_agreement"] = {}
    for spec in a.eval:
        tag, path = spec.split("=", 1)
        if tag not in pools:
            continue
        rows = json.loads(Path(path).read_text(encoding="utf-8"))["rows"]
        who = "A0" if tag == "a0" else tag.split("_")[0].upper()
        old = {(r["example_id"], r["k"]): r for r in rows if r.get("who") == who}
        agree = {}
        for n in METRICS:
            pairs = [(old[key].get(n), pools[tag][key[0]][key[1]].get(n)) for key in old
                     if key[0] in pools[tag] and key[1] in pools[tag][key[0]]]
            pairs = np.array([(x, y) for x, y in pairs if finite(x) and finite(y)], float)
            if len(pairs) < 2:
                continue
            dlt = np.abs(pairs[:, 0] - pairs[:, 1])
            agree[n] = {"n": len(pairs), "max_abs": float(dlt.max()), "mean_abs": float(dlt.mean()),
                        "pearson_r": float(np.corrcoef(pairs.T)[0, 1]) if pairs[:, 0].std() > 0 and pairs[:, 1].std() > 0
                        else None}
        res["H3_scorer_agreement"][tag] = agree
    a.out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"arms": res["arms_present"], "missing": res["arms_missing"],
                      "PE1": {k: (round(v["dq32"], 4), v["verdict"]) for k, v in res["PE1"]["estimates"].items()}},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
