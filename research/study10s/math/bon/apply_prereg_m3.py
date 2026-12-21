"""Apply BON_PREDICTIONS_PREREG.md (sha256 3be77ac2...52da, frozen 2026-12-15 19:10 +08) to the real 10-s A0 pool,
PRIMARY ARM: selector = the delivered team RM M3 (Robust_RM 087c9469, M3_best.pt sha256 07e44165...), column
m3_reward.  Same code path and rules as apply_prereg_oldrm.py (the exploratory arm), written before any M3 selection
curve was computed: only the selector column, the labels, P1 (instead of P2) and P5 (descriptive) differ; the old
RM joins the primary set as the 7th metric, exactly as prereg section 0 says ("the old RM, as an independent metric
when selecting by the new RM"), so K = 7 primary metrics are reported.

Definitions (prereg section 0): T_N^x(p) = bon10.expected_bon(V=x, S=selector, N), N = 1..16;
dRM(N) = mean_p[T_N^RM - T_1^RM]; sigma_w = mean_p(s_p)/c4(16), c4(16) = 0.98348; R_N = dRM(N)/sigma_w;
Q_N(q) = dq(N)/sigma_q; rho_q, beta_q = pooled within-prompt correlation / slope of q on RM after removing prompt
means; prompt bootstrap B = 10000, seed 0, paired across N and metrics, every statistic (incl. sigma, beta)
re-estimated inside each replicate.  K = 7 as written (Bonferroni alpha* = 0.05/7) even though this arm reports 6
primary metrics (the old RM is the selector here, so it is not also a reported metric) -- the conservative reading.

usage: python apply_prereg_m3.py PER_CLIP_CSV OUT.json"""
import csv, json, sys, hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "code"))
from bon10 import expected_bon  # noqa: E402

PREREG_SHA = "3be77ac2e950668db1a1a8aa4f8fb55fbf6257954a08f5ab77388c1c4b9e52da"
assert hashlib.sha256((HERE / "BON_PREDICTIONS_PREREG.md").read_bytes()).hexdigest() == PREREG_SHA, "prereg changed"
C4 = 0.98348
B, SEED, K = 10000, 0, 7
NS = list(range(1, 17))
SEL = "m3_reward"
PRIMARY = {"PQ": "ab_PQ", "CE": "ab_CE", "CU": "ab_CU", "PC": "ab_PC",
           "CLAP_center10s_music": "clap_hw3_music_audioset", "MuQ_text_sim": "muq_mulan",
           "old_RM": "gen10_oldRM_mean"}
SECONDARY = {"fade_cancel": None, "trailing_silence_s": "sig_trailing_silence_s", "last1_rel_db": "sig_last1_rel_db_10s"}
BAND = {2: (0.552, 0.570), 4: (0.948, 1.060), 8: (1.246, 1.504), 16: (1.472, 1.931)}
GAUSS16, CEIL16, SIGMA30 = 1.766, 2.694, 0.369

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
ids = sorted({r["example_id"] for r in rows})
by = {(r["example_id"], int(r["k"])): r for r in rows}
excluded = [i for i in ids if sum((i, k) in by for k in range(16)) < 16]
ids = [i for i in ids if i not in excluded]
P = len(ids)


def table(col, fn=None):
    out = np.empty((P, 16))
    for a, i in enumerate(ids):
        for k in range(16):
            r = by[(i, k)]
            out[a, k] = fn(r) if fn else float(r[col])
    return out


S = table(SEL)
V = {n: table(c) for n, c in PRIMARY.items()}
V["fade_cancel"] = table(None, lambda r: float(float(r["sig_last1_rel_db_10s"]) > -10.0))
for n, c in SECONDARY.items():
    if c:
        V[n] = table(c)
T = {n: np.stack([expected_bon(x, S, N) for N in NS], 1) for n, x in V.items()}   # [P, 16]
TRM = np.stack([expected_bon(S, S, N) for N in NS], 1)
sd = lambda x: x.std(1, ddof=1)                                                     # noqa: E731


def stats(ix):
    """All statistics on the prompt subset ix (a bootstrap replicate or the identity)."""
    s_w = sd(S[ix]).mean() / C4
    dRM = (TRM[ix] - TRM[ix, :1]).mean(0)
    out = {"sigma_w": s_w, "R": dRM / s_w, "dRM": dRM}
    Sc = S[ix] - S[ix].mean(1, keepdims=True)
    for n, x in V.items():
        xc = x[ix] - x[ix].mean(1, keepdims=True)
        dq = (T[n][ix] - T[n][ix, :1]).mean(0)
        s_q = sd(x[ix]).mean() / C4
        vs, vx = (Sc ** 2).sum(), (xc ** 2).sum()
        beta = (Sc * xc).sum() / vs if vs > 0 else np.nan
        rho = (Sc * xc).sum() / np.sqrt(vs * vx) if vx > 0 else np.nan
        out[n] = {"dq": dq, "Q": dq / s_q if s_q > 0 else np.full(16, np.nan), "rho": rho, "beta": beta,
                  "TR": dq - beta * dRM, "d16_minus_d8": dq[15] - dq[7]}
    return out


obs = stats(np.arange(P))
rng = np.random.default_rng(SEED)
reps = [stats(rng.integers(0, P, P)) for _ in range(B)]


def ci(get, level=0.95):
    v = np.array([get(r) for r in reps], float)
    lo, hi = np.nanpercentile(v, [100 * (1 - level) / 2, 100 * (1 + level) / 2], axis=0)
    return lo.tolist() if np.ndim(lo) else float(lo), hi.tolist() if np.ndim(hi) else float(hi)


lvl_star = 1 - 0.05 / K
res = {"label": "PRIMARY arm of BON_PREDICTIONS_PREREG (selector = team RM M3); real 10-s instrumental A0 pool",
       "prereg_sha256": PREREG_SHA, "P": P, "excluded_prompts": len(excluded), "B": B, "seed": SEED, "K": K,
       "sigma_w_selector_10s": float(obs["sigma_w"]), "R_N": dict(zip(NS, map(float, obs["R"]))),
       "R_N_ci95": dict(zip(NS, zip(*ci(lambda r: r["R"])))), "metrics": {}}
R16 = float(obs["R"][15])
res["P1"] = {"R16_in_band": BAND[16][0] <= R16 <= BAND[16][1], "R16_point_range_1.60_1.77": 1.60 <= R16 <= 1.77,
             "R16_below_gaussian_1.766": R16 < GAUSS16,
             "band_check_by_N": {N: BAND[N][0] <= float(obs["R"][N - 1]) <= BAND[N][1] for N in BAND}}
res["D3"] = ("integrity: recheck (R16 > ceiling)" if R16 > CEIL16 else "above band: heavier upper tail" if R16 > BAND[16][1]
             else "below band: lighter / more left-skewed upper tail" if R16 < BAND[16][0] else "inside band: consistent")
for n in V:
    o = obs[n]
    m = {"rho_within": float(o["rho"]), "beta_within": float(o["beta"]),
         "dq_N": dict(zip(NS, map(float, o["dq"]))), "Q_N": dict(zip(NS, map(float, o["Q"]))),
         "Q16_ci95": ci(lambda r: r[n]["Q"][15]), "dq16_ci95": ci(lambda r: r[n]["dq"][15]),
         "Nstar": int(NS[int(np.nanargmax(o["dq"]))])}
    lo8, _ = ci(lambda r: r[n]["dq"][7], lvl_star)
    _, hi168 = ci(lambda r: r[n]["d16_minus_d8"], lvl_star)
    _, hi16s = ci(lambda r: r[n]["dq"][15], lvl_star)
    lo8u, _ = ci(lambda r: r[n]["dq"][7]); _, hi168u = ci(lambda r: r[n]["d16_minus_d8"])
    m["D1_flag_bonferroni"] = bool(lo8 > 0 and hi168 < 0)
    m["D1_flag_unadjusted"] = bool(lo8u > 0 and hi168u < 0)
    m["D2_negative_transfer_flag"] = bool(hi16s < 0)
    m["D4_TR_ci95"] = {N: ci(lambda r, N=N: r[n]["TR"][N - 1]) for N in (4, 8, 16)}
    m["D4_verdict"] = {N: ("linear" if lo <= 0 <= hi else "sub-linear" if hi < 0 else "super-linear")
                       for N, (lo, hi) in m["D4_TR_ci95"].items()}
    res["metrics"][n] = m
q16 = lambda n: res["metrics"][n]["Q16_ci95"]   # noqa: E731
res["P5_descriptive"] = {"rho_CE": res["metrics"]["CE"]["rho_within"], "rho_PQ": res["metrics"]["PQ"]["rho_within"],
    "rho_CLAP": res["metrics"]["CLAP_center10s_music"]["rho_within"],
    "preference_like (rho_CE, rho_PQ in 0.1-0.5 and |rho_CLAP| <= 0.2)": bool(0.1 <= res["metrics"]["CE"]["rho_within"] <= 0.5 and 0.1 <= res["metrics"]["PQ"]["rho_within"] <= 0.5 and abs(res["metrics"]["CLAP_center10s_music"]["rho_within"]) <= 0.2)}
json.dump(res, open(sys.argv[2], "w"), indent=1)
print(json.dumps({"P": P, "sigma_w": res["sigma_w_selector_10s"], "R": {N: round(res["R_N"][N], 3) for N in (2, 4, 8, 16)},
                  "P1": res["P1"], "D3": res["D3"], "P5": res["P5_descriptive"],
                  "Q16": {n: (round(res["metrics"][n]["Q_N"][16], 3), [round(x, 3) for x in q16(n)]) for n in PRIMARY},
                  "rho": {n: round(res["metrics"][n]["rho_within"], 3) for n in PRIMARY},
                  "flags": {n: (res["metrics"][n]["D1_flag_bonferroni"], res["metrics"][n]["D2_negative_transfer_flag"],
                                res["metrics"][n]["D4_verdict"]) for n in PRIMARY}}, indent=1))
