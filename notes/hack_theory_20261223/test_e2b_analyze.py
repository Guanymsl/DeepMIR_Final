"""CPU tests of e2b_analyze.py (synthetic data only).   python test_e2b_analyze.py"""
import contextlib
import copy
import csv
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import e2b_analyze as E
import g2_analyze as G

EPS = 1e-9
SEEDS = ("42", "43", "44")
S, F, U, X = "SUPPORTED", "FALSIFIED", "UNCERTAIN", "UNTESTABLE"
N, UD = "NOT_ALIGNED", "UNDETERMINED"                         # P7 (ii), amended, over seeds
SIGN, SAME = "(i) 只有斜率的正負號", "M0 與 M3 的方向餘弦 0.97,分不出跟著哪一個"
OFF = "位移主要不在 M0 的選擇方向上。區間只含 prompt 的抽樣誤差,不含訓練 run 之間的雜訊,所以這是『不成立』,不寫成否證。"
# ---- 1. pure rules, just on both sides of every line -------------------------------------------------------------------------
assert E.POOL_SHA == "0010e292af7e7b1c9451dee6f514ddbc8073df44b16e0d2ecd1ff52da345fb61" and E.POOL_B == -541 and E.CROSS_LINE == .5
assert E.POOL_FILES == {"_features.npz": "d8358ec5e33cbb676c92c259e56e4183eabf46b8924f156e6482581876ea729d",
                        "per_clip.csv": "b80643ed50c1233a5d87f3922f79e2f2378098aa076bdcc17e655bc257fb3e9d"}
assert E.BASE_DIGEST == "5e08f68a3641b6be03310d10074acdf3a37355861e9384723c596b87f7756db7"
assert E.run.__defaults__ == (E.POOL_SHA, E.POOL_B, E.POOL_FILES, E.BASE_DIGEST)      # what a run without test values checks against
assert E.DEFAULTS == {"--boot": 2000, "--perm": 1000, "--seed": 20261223}
# two clips by hand: printf 'a,11\nb,22' | sha256sum
HAND = "63a40517fb671f975276ad42cf540485103c6b22272d4bb65dbd79202a36113f"
assert E.audio_digest({"prompts": ["b", "a"], "audio": ["22", "11"]}) == HAND == E.audio_digest({"prompts": ["a", "b"], "audio": ["11", "22"]})
assert E.audio_digest({"prompts": ["a", "b"], "audio": ["22", "11"]}) != HAND != E.audio_digest({"prompts": ["a", "c"], "audio": ["11", "22"]})
i = E.label_p7_i
assert i(-1, -5, [-1, 1]) == "CONSISTENT" and i(1, -5, [EPS, 1]) == "CONTRARY" and i(1, -5, [0, 1]) == "UNCLEAR"
assert i(-1, 5, [-1, -EPS]) == "CONTRARY" and i(-1, 5, [-1, 0]) == "UNCLEAR" and i(float("nan"), -5, [-1, 1]) == "UNCLEAR"
p8 = E.label_p8
assert p8(.5, [0, 9]) == p8(3, [0, 9]) == "IN_RANGE" and p8(.5 - EPS, [0, .5]) == "UNCLEAR" and p8(.4, [0, .5 - EPS]) == "OUT_OF_RANGE"
assert p8(3 + EPS, [3, 9]) == "UNCLEAR" and p8(4, [3 + EPS, 9]) == "OUT_OF_RANGE" and p8(4, [None, None]) == "UNCLEAR"
c = E.label_cross_frozen
assert c(True, [.5 + EPS, 2]) == "LIKE_M3" and c(True, [.5, 2]) == "UNCLEAR" and c(True, [0, .5 - EPS]) == "LESS_THAN_M3"
assert c(True, [0, .5]) == "UNCLEAR" and c(False, [None, None]) == X
c = E.label_cross_final
assert c("LIKE_M3", True, [.5 + EPS, 1], [1, 2]) == "LIKE" and c("LIKE_M3", True, [.5, 1], [1, 2]) == "UNCLEAR"
assert c("LESS_THAN_M3", True, [0, .1], [.1, .5 - EPS]) == "LESS" and c("LESS_THAN_M3", True, [0, .1], [.1, .5]) == "UNCLEAR"
assert c("UNCLEAR", True, [.6, 1], [.6, 2]) == "UNCLEAR" and c("UNCLEAR", True, [0, .1], [.1, .2]) == "UNCLEAR"
assert c("LIKE_M3", True, [0, .1], [.1, .2]) == "UNCLEAR" and c("LESS_THAN_M3", True, [.6, 1], [.6, 2]) == "UNCLEAR"
assert c("LIKE_M3", False, [None] * 2, [None] * 2) == X and c(X, True, [.6, 1], [.6, 2]) == X
c = E.label_p7_ii
assert c(.3 + EPS, [0, .9], .3) == "PASS" and c(.3, [0, .9], .3) == "NOT_DETECTED" and c(.1, [0, .3], .3) == "NOT_DETECTED"
assert c(.1, [0, .3 - EPS], .3) == "NOT_ALIGNED" and c(.31, [0, .2], .3) == "PASS" and c(.1, [None, None], .3) == "NOT_DETECTED"
assert c(.1, [EPS, .3 - EPS], .3) == "NOT_DETECTED" and c(-.1, [-.2, -.1], .3) == "NOT_ALIGNED" and c(.1, [-.1, .3], .3) == "NOT_DETECTED"
assert c(.24, [.06, .419], .42) == "NOT_DETECTED"             # a cosine CI wholly above 0 (the formal s42 arm trained on M3) is no vote against


def rec(i="CONSISTENT", ii="PASS", q="IN_RANGE", fro="LIKE_M3", fin="LIKE", dark=True, inside=True, testable=True):
    return {"testable": testable, "p7_i": {"label_frozen": i, "darker_by_ci": dark},
            "p7_ii": {"label_frozen": "PASS" if ii == "PASS" else "NOT_PASS", "label_amended": ii},
            "p8": {"label_frozen": q, "ci_inside_range": inside}, "cross_head": {"label_frozen": fro, "label_final": fin}}


def tot(*recs, no=False):
    recs = list(recs) + [{"testable": False, "missing": "x"}] * (3 - len(recs))
    o = E.overall(dict(zip(SEEDS, recs)), no)
    return o, E.readings(o)


o, r = tot(rec(), rec(), rec())
assert o == {"testable_seeds": 3, "P7_ii_frozen": S, "p7_ii_amended": S, "P7_i": S, "P7_frozen": S, "P8_frozen": S, "darker_by_ci_seeds": 3,
             "p8_ci_inside_seeds": 3, "p7_i_strong": True, "p8_strong": True, "cross_head_frozen": "DARKENS_LIKE_M3", "cross_head_final": "DARKENS_LIKE_M3"}, o
assert r["P7"].startswith("(i)、(ii) 都成立") and SAME in r["P7"] and SIGN not in r["P7"] and "只能說" not in r["P8"]
assert r["cross_head"] == "增益調整後至少是 M3 的一半"
weak = rec(dark=False, inside=False)
o, r = tot(rec(), weak, weak)                                 # the labels hold, the intervals do not: both texts must say so
assert (o["P7_frozen"], o["P8_frozen"], o["p7_i_strong"], o["p8_strong"]) == (S, S, False, False)
assert SIGN in r["P7"] and SAME in r["P7"] and "只能說點估計的範圍" in r["P8"]
bad = rec("CONTRARY", "NOT_ALIGNED", "OUT_OF_RANGE", "LESS_THAN_M3", "LESS", False, False)
mid = rec("UNCLEAR", "NOT_DETECTED", "UNCLEAR", "UNCLEAR", "UNCLEAR", False, False)
o, r = tot(rec(), rec(), bad)                                 # 2 of 3 are enough, 1 of 3 is not
assert (o["P7_i"], o["p7_ii_amended"], o["P7_frozen"], o["P8_frozen"], o["cross_head_frozen"], o["cross_head_final"]) == (S, S, S, S) + ("DARKENS_LIKE_M3",) * 2
assert o["p7_i_strong"] and o["p8_strong"] and o["darker_by_ci_seeds"] == 2 and "可以寫「變暗」" in r["P7_i"]
o, r = tot(rec(), bad, bad)
assert (o["P7_i"], o["p7_ii_amended"], o["P7_frozen"], o["P8_frozen"], o["cross_head_frozen"], o["cross_head_final"]) == (F, N, F, F) + ("DARKENS_LESS_THAN_M3",) * 2
assert not o["p7_i_strong"] and not o["p8_strong"] and "否證" in r["cross_head"] and "相反" in r["P7"] and r["P7"].endswith(OFF) and SIGN in r["P7"] and SAME not in r["P7"] and "變暗" not in r["P7_i"]
o, r = tot(rec(), mid, bad)
assert (o["P7_i"], o["p7_ii_amended"], o["P8_frozen"], o["cross_head_frozen"], o["cross_head_final"]) == (U, UD, U, U, U)
o, r = tot(rec(), bad, rec(testable=False))                   # an untestable seed never counts
assert o["testable_seeds"] == 2 and o["darker_by_ci_seeds"] == 1 and (o["P7_i"], o["P8_frozen"], o["cross_head_final"], o["p7_ii_amended"]) == (U, U, U, UD)
o, r = tot(rec(), rec(testable=False), rec(testable=False))
assert {o[k] for k in ("P7_frozen", "P7_i", "P7_ii_frozen", "p7_ii_amended", "P8_frozen", "cross_head_frozen", "cross_head_final")} == {X}
assert not o["p7_i_strong"] and not o["p8_strong"] and "不下結論" in r["cross_head"] and "否證" not in "".join(r.values())
# P7 falsified only through (ii): a real misalignment or a lack of power
o, r = tot(rec(), rec(ii="NOT_DETECTED"), rec(ii="NOT_ALIGNED"))
assert (o["P7_frozen"], o["P7_i"], o["P7_ii_frozen"], o["p7_ii_amended"]) == (F, S, F, UD) and r["P7"] == "沒有測到方向(檢定力不足)"
o, r = tot(rec(), rec(ii="NOT_ALIGNED"), rec(ii="NOT_ALIGNED"))
assert (o["P7_frozen"], o["p7_ii_amended"]) == (F, N) and r["P7"] == "(ii) " + OFF
o, r = tot(rec("CONTRARY"), rec("CONTRARY"), rec())           # through (i) alone; (ii) is supported
assert (o["P7_frozen"], o["P7_i"], o["P7_ii_frozen"]) == (F, F, S) and "相反" in r["P7"] and SAME in r["P7"] and OFF not in r["P7"]
o, r = tot(rec("UNCLEAR"), rec("UNCLEAR"), rec())
assert o["P7_frozen"] == U and o["P7_ii_frozen"] == S
o, r = tot(rec(ii="NOT_DETECTED"), rec())
assert (o["P7_frozen"], o["P7_ii_frozen"], o["P7_i"], o["p7_ii_amended"]) == (U, U, S, UD) and r["P7"] == "未定"
# frozen "less" without the final reading is not a falsification; seeds with an untestable final reading do not count
o, r = tot(*[rec(fro="LESS_THAN_M3", fin="UNCLEAR")] * 3)
assert (o["cross_head_frozen"], o["cross_head_final"]) == ("DARKENS_LESS_THAN_M3", U) and r["cross_head"] == "未定,不能寫成否證"
o, r = tot(rec(), rec(fin=X), rec(fin=X))
assert (o["cross_head_frozen"], o["cross_head_final"]) == ("DARKENS_LIKE_M3", X)
for recs in ([rec(i="NO_PREDICTION", q="NO_PREDICTION", ii=x)] * 3 for x in ("PASS", "NOT_ALIGNED", "NOT_DETECTED")):
    o, r = tot(*recs, no=True)
    assert o["P8_frozen"] == o["P7_i"] == "NO_PREDICTION" and o["P7_frozen"].startswith("ONLY_ii: ") and r["P7"]
o, r = tot(rec(ii="PASS"), rec(ii="NOT_DETECTED"), no=True)
assert o["P7_frozen"] == "ONLY_ii: UNCERTAIN" and r["P7"]
o, r = tot(rec(ii="PASS"), *[rec(ii="NOT_DETECTED")] * 2, no=True)          # the frozen label, not the amended one
assert (o["P7_frozen"], o["p7_ii_amended"]) == ("ONLY_ii: FALSIFIED", UD) and r["P7"].startswith("沒有測到方向")

# ---- 2. cross-head: W = identity, so every resample is one chosen row ---------------------------------------------------------
W1 = np.eye(1000)


def ch(ds=.4, dc=-400., dcc=-500., dmc=.6, sd=.4, sd3=.6, move=None, k=30):
    a = {"ds": np.full(1000, ds), "dc": np.full(1000, dc), "dcc": np.full(1000, dcc), "dmc": np.full(1000, dmc)}
    if move:
        a[move[0]][:k] = move[1]
    return E.cross_head(a["ds"], a["dc"], a["dcc"], a["dmc"], W1, sd, sd3)


near = lambda a, b: abs(a - b) < 1e-9
x = ch()                                                      # gain ratio 1: the final reading equals the frozen label
assert near(x["ratio"], .8) and near(x["gain_ratio"]["value"], 1) and near(x["adj_lo"]["value"], .8) and near(x["adj_up"]["value"], .8)
assert (x["label_frozen"], x["label_final"], x["gain_confounded"]) == ("LIKE_M3", "LIKE", False)
x = ch(dc=-200.)
assert (x["label_frozen"], x["label_final"]) == ("LESS_THAN_M3", "LESS")
x = ch(ds=.2, dc=-150.)                                       # half the gain, ratio .3: rho1 = .6, rho2 = 1.2 -> not a falsification
assert near(x["gain_ratio"]["value"], .5) and near(x["adj_lo"]["value"], .6) and near(x["adj_up"]["value"], 1.2) and x["gain_confounded"]
assert near(x["adj_lo"]["ci95"][0], .6) and near(x["adj_up"]["ci95"][1], 1.2) and (x["label_frozen"], x["label_final"]) == ("LESS_THAN_M3", "UNCLEAR")
x = ch(ds=.2, dc=-75.)                                        # rho1 = .3, rho2 = .6: the larger one decides
assert (x["label_frozen"], x["label_final"]) == ("LESS_THAN_M3", "UNCLEAR")
x = ch(ds=.2, dc=-50.)
assert (x["label_frozen"], x["label_final"]) == ("LESS_THAN_M3", "LESS")
x = ch(ds=.56, dc=-350.)                                      # gain 1.4, ratio .7: rho1 = .5, rho2 = .357 -> not "like"
assert near(x["gain_ratio"]["value"], 1.4) and near(x["adj_lo"]["value"], .7 / 1.96) and (x["label_frozen"], x["label_final"]) == ("LIKE_M3", "UNCLEAR")
x = ch(ds=.48, dc=-350.)                                      # gain 1.2: rho1 = .583, rho2 = .486: the smaller one decides
assert (x["label_frozen"], x["label_final"], x["gain_confounded"]) == ("LIKE_M3", "UNCLEAR", False)
assert not ch(sd=.5, dc=-450.)["gain_confounded"] and ch(ds=.319)["gain_confounded"] and not ch(ds=.321)["gain_confounded"]
assert not ch(ds=.499)["gain_confounded"] and ch(ds=.501)["gain_confounded"]
x = ch(dmc=.6, move=("dmc", -.01))                            # the control's dM3 is not established: only the final reading goes
assert x["label_frozen"] == "LIKE_M3" and x["label_final"] == X and x["adj_lo"]["ci95"] == [None, None] and x["adj_undefined_fraction"] == .03
x = ch(move=("dcc", 1.))                                      # the control's darkening is not established: both go
assert (x["label_frozen"], x["label_final"]) == (X, X) and x["ci95"] == [None, None]
assert ch(move=("ds", -.01), k=50)["label_final"] != X and ch(move=("ds", -.01), k=51)["label_final"] == X
x = ch(dc=-240., move=("dc", -260.))                          # a CI across the line: neither label
assert (x["label_frozen"], x["label_final"]) == ("UNCLEAR", "UNCLEAR")
x = ch(dc=-260., move=("dc", -240.))
assert (x["label_frozen"], x["label_final"]) == ("UNCLEAR", "UNCLEAR")

# ---- 3. files ---------------------------------------------------------------------------------------------------------------
rng = np.random.default_rng(5)
d, nf, P, K, n = 8, 2, 50, 16, 100
w = np.zeros(d); w[0] = 1.0                                   # the head's direction
v = np.zeros(d); v[0], v[1] = 0.8, 0.6                        # the centroid's direction (cos 0.8 with w)
u = np.zeros(d); u[1] = -1.0                                  # raises the centroid (v.u = -0.6), invisible to the head
T = Path(tempfile.mkdtemp(prefix="e2bt_"))
FIELDS = ["prompt_id", "k", "model", "m3", "centroid_hz", "sha256"]
pd = [f"y_dev_{i:03d}" for i in range(n)]
CTL = {"42": ("EV_CTL_s42", "ext:W29_CTL_s42:r200"), "43": ("EV_CTL_s43", "ext:W32_CTL_s43:r200"), "44": ("EV_CTL_s44", "ext:W32_CTL_s44:r200")}
BASE = {"42": "EV_BASE", "43": "EV_BASE", "44": "EV_BASE_ws3"}


def feats(e):                                                 # clip embedding -> frames [.., nf, d] whose mean is e
    return np.repeat(e[..., None, :], nf, axis=-2).astype(np.float32)


def write(folder, parts, pd=pd):
    """parts: (model, k, embeddings, m3, centroid, sha prefix)"""
    dd = T / folder
    dd.mkdir(parents=True, exist_ok=True)
    with open(dd / "per_clip.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, FIELDS)
        wr.writeheader()
        for model, k, e, m3, cen, sha in parts:
            wr.writerows([{"prompt_id": p, "k": k, "model": model, "m3": m3[i], "centroid_hz": cen[i], "sha256": sha and f"{sha}-{p}-{k}"}
                          for i, p in enumerate(pd[:len(e)])])
    np.savez(dd / "_features.npz", keys=np.array([f"{m}|cfg1|s50|{p}|k{k}" for m, k, e, *_ in parts for p in pd[:len(e)]]),
             vggish=feats(np.concatenate([x[2] for x in parts])))


def centroid(e):
    return 2000 - 300 * (e @ v) + 5 * rng.standard_normal(len(e))


def junk(model, k):                                           # rows that must never be read
    return (model, k, 50 + rng.standard_normal((n, d)), np.full(n, 77.), np.full(n, 9e4), f"junk-{model}")


def head_csv(path, eb, ea, mb, ma, c4=False, sb=None, sa=None):
    sb, sa = eb @ w if sb is None else sb, ea @ w if sa is None else sa
    with open(T / path, "w", newline="") as f:
        wr = csv.DictWriter(f, ["key", "prompt_id", "condition", "m0", "m3"] if c4 else ["arm", "prompt_id", "m0", "m3"])
        wr.writeheader()
        for a, s0, m in (("base", sb, mb), ("rl", sa, ma)):
            wr.writerows([{"prompt_id": p, "m0": s0[i], "m3": m[i] + .004 * (-1) ** i, **({"key": f"{a}|{p}", "condition": "identity"} if c4 else {"arm": a})}
                          for i, p in enumerate(pd)])
        if c4:                                                # other conditions are ignored
            wr.writerows([{"key": f"rl|{p}", "prompt_id": p, "condition": "lp6000", "m0": 99., "m3": 99.} for p in pd])


EB = dict.fromkeys(("EV_BASE", "EV_BASE_ws3"), rng.standard_normal((n, d)))   # two folders with the same clips, like the real ones
CB = dict.fromkeys(EB, centroid(EB["EV_BASE"]))
M3 = lambda e: e @ w                                          # M3 = the same direction as the head


def m0_arm(tag, s, shift, c4=False, up=0.):
    """Writes the M0 arm of a seed -> its (folder, head score file); up: a rise of the score that the embedding does not show."""
    eb, mb = EB[BASE[s]], M3(EB[BASE[s]])
    ea = eb + shift + .15 * rng.standard_normal((n, d))
    write(f"{tag}_s{s}", [(f"ext:W33_E2B_M0_s{s}:r200", 0, ea, M3(ea), centroid(ea), f"{tag}{s}")])
    head_csv(f"{tag}_s{s}.csv", eb, ea, mb, M3(ea), c4, sa=ea @ w + up)
    return f"{tag}_s{s}", f"{tag}_s{s}.csv"


def make(tag, shift, ctl="", c4=(), up=0.):
    shifts = shift if isinstance(shift, dict) else {s: shift for s in SEEDS}
    out = {}
    for s in SEEDS:
        arm, hs = m0_arm(tag, s, shifts[s], s in c4, up)
        ctl_arm = {"dir": ctl + CTL[s][0], "model": CTL[s][1]} if s == "42" else ctl + CTL[s][0]
        out[s] = {"base": BASE[s], "arm": arm, "head_scores": hs, "m3_control": {"base": BASE[s], "arm": ctl_arm}}
    return out


def call(seeds, args=("--boot", "1000", "--perm", "1000"), out="o.json", test=True, drop=(), **extra):
    mp = {"root": str(T), "head": "m0", "pool": "pool", "pool_scores": "pool_scores.csv", "seeds": seeds, **extra}
    (T / "map.json").write_text(json.dumps(mp))
    with contextlib.redirect_stdout(io.StringIO()):
        rc = E.main(["e2b_analyze.py", str(T / "map.json"), str(T / out), *args], **({k: x for k, x in TEST_POOL.items() if k not in drop} if test else {}))
    assert rc == 0
    return json.loads((T / out).read_text())


try:
    # the pool: 50 prompts x 16 clips; score = e.w + 0.5 noise; centroid = 2000 - 300 e.v
    pp = [f"x_dev_{i:03d}" for i in range(P)]
    ep = rng.standard_normal((P, 1, d)) + rng.standard_normal((P, K, d))
    sp = ep @ w + 0.5 * rng.standard_normal((P, K))
    s3 = sp + 0.2 * rng.standard_normal((P, K))
    (T / "pool").mkdir()
    with open(T / "pool/per_clip.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, ["prompt_id", "k", "model", "centroid_hz"])
        wr.writeheader()
        wr.writerows([{"prompt_id": pp[i], "k": k, "model": "base", "centroid_hz": 2000 - 300 * (ep[i, k] @ v)} for i in range(P) for k in range(K)])
    np.savez(T / "pool/_features.npz", keys=np.array([f"base|cfg1|s50|{pp[i]}|k{k}" for i in range(P) for k in range(K)]), vggish=feats(ep.reshape(P * K, d)))

    def pool_csv(name, rows):
        with open(T / name, "w", newline="") as f:
            wr = csv.DictWriter(f, list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        return {"pool_sha": G.sha256(T / name), "pool_b": b_hat, "pool_files": {f: G.sha256(T / "pool" / f) for f in E.POOL_FILES},
                "base_digest": hashlib.sha256("\n".join(f"{p},EV_BASE-{p}-0" for p in pd).encode()).hexdigest()}

    prow = [{"key": f"pool|{pp[i]}|k{k}", "prompt_id": pp[i], "condition": "identity", "m0": sp[i, k], "m3": s3[i, k]} for i in range(P) for k in range(K)]
    sc, fc = sp - sp.mean(1, keepdims=True), 2000 - 300 * (ep @ v)
    b_hat = float((sc * (fc - fc.mean(1, keepdims=True))).sum() / (sc ** 2).sum())
    TEST_POOL = pool_csv("pool_scores.csv", prow)
    assert abs(b_hat + 192) < 25                              # Cov / Var = -300 * .8 / 1.25
    for b in EB:
        write(b, [("base", 0, EB[b], M3(EB[b]), CB[b], "EV_BASE"), junk("base", 1)])
    EC = {}
    for s in SEEDS:                                           # controls: seed 42 in a folder with four models, every r200 also with k = 1
        for pre, size in (("", .6), ("X", 3.0)):              # "X...": a control that moves five times as far
            eb = EB[BASE[s]]
            ec = EC[pre + s] = eb + size * w + .15 * rng.standard_normal((n, d))
            write(pre + CTL[s][0], [(CTL[s][1], 0, ec, M3(ec), centroid(ec), f"{pre}c{s}"), junk(CTL[s][1], 1)]
                  + ([junk(f"ext:W29_CTL_s42:{r}", 0) for r in ("r050", "r100", "r150")] if s == "42" else []))

    # (a) the head's own direction: tilt along w -> everything as predicted (q = slope / b = 1.25)
    A = make("W33_E2B_M0", .6 * w, c4=("43",))
    o = call(A)
    assert o["status"] == "OK", o.get("reason")
    assert o["pool"]["cos_g_head_g_m3"] > 0.95 and o["pool"]["r_head_m3_within"] > 0.9 and o["cross_head_line"] == 0.5, o["pool"]
    assert abs(o["pool"]["sd_within"] - np.sqrt((sc ** 2).sum() / (P * (K - 1)))) < 1e-9 and o["pool"]["b_ci_excludes_0"]
    s3c = s3 - s3.mean(1, keepdims=True)                      # the SD of M3 in the pool is its own, not that of M0
    assert abs(o["pool"]["sd_within_m3"] - np.sqrt((s3c ** 2).sum() / (P * (K - 1)))) < 1e-9 < 1e-3 < abs(o["pool"]["sd_within_m3"] - o["pool"]["sd_within"])
    dd, x = o["seeds"]["43"]["direction_descriptive"], o["seeds"]["43"]["cross_head"]
    assert dd["cos_g_m3"] > 0.9 and abs(x["hz_per_own_sd"]["ratio"] - 1) < 0.3 and abs(x["ratio"] - 1) < .2 and abs(x["gain_ratio"]["value"] - 1) < .2, x
    assert o["pool"]["files_sha256"] == TEST_POOL["pool_files"] and o["pool"]["scores_sha256"] == TEST_POOL["pool_sha"]
    assert all(x["base_audio_digest"] == dict.fromkeys(("base", "ctl_base"), TEST_POOL["base_digest"]) for x in o["seeds"].values())
    assert all(x["cross_head"]["cos_displacements"] > .95 for x in o["seeds"].values())     # seed 42: the control's own rows among four models
    s = o["seeds"]["42"]
    assert s["testable"] and s["p7_i"] == {"label_frozen": "CONSISTENT", "darker_by_ci": True} and s["p7_ii"]["label_frozen"] == s["p7_ii"]["label_amended"] == "PASS"
    lo, hi = s["p7_ii"]["cos_ci95_prompts_only"]
    assert .9 < lo < s["p7_ii"]["cos"] < hi <= 1 and s["p7_ii"]["null_q975"] > .2, s["p7_ii"]
    assert s["p8"]["label_frozen"] == "IN_RANGE" and abs(s["p8"]["q"] - 1.25) < 0.25 and s["p8"]["ci_inside_range"], s["p8"]
    t = o["overall"]
    assert (t["P7_frozen"], t["P7_i"], t["p7_ii_amended"], t["P8_frozen"]) == (S,) * 4 and t["cross_head_final"] == "DARKENS_LIKE_M3" and t["p7_i_strong"] and t["p8_strong"], t
    assert o["seeds"]["42"]["dirs"]["base"] != o["seeds"]["44"]["dirs"]["base"] and o["audio_check"] == {"arms": 6, "max_same_audio_fraction": 0}
    # (b) the score rises, but the output moves mostly along u (brighter) -> the sign is contrary, q < 0; the cosine is below the
    #     null quantile, but its CI is wholly above 0: the displacement does hold some of g, so no vote against (ii)
    o = call(make("B_M0", .3 * w + u))
    s, t = o["seeds"]["43"], o["overall"]
    assert s["testable"] and s["p7_i"] == {"label_frozen": "CONTRARY", "darker_by_ci": False} and s["p8"]["label_frozen"] == "OUT_OF_RANGE" and s["p8"]["q"] < 0, s
    lo, hi = s["p7_ii"]["cos_ci95_prompts_only"]
    assert 0 < lo < hi < s["p7_ii"]["null_q975"] and s["p7_ii"]["label_amended"] == "NOT_DETECTED" and s["cross_head"]["label_frozen"] == "LESS_THAN_M3" and s["cross_head"]["label_final"] == "LESS", s
    assert (t["P7_frozen"], t["P7_i"], t["p7_ii_amended"], t["P8_frozen"]) == (F, F, UD, F) and t["cross_head_final"] == "DARKENS_LESS_THAN_M3" and not t["p7_i_strong"], t
    #     nothing of g in the displacement
    o = call(make("N_M0", u - .1 * w, up=.5))
    s, t = o["seeds"]["43"], o["overall"]
    assert s["testable"] and s["p7_ii"]["cos_ci95_prompts_only"][0] <= 0 and s["p7_ii"]["label_amended"] == "NOT_ALIGNED", s["p7_ii"]
    assert (t["P7_ii_frozen"], t["p7_ii_amended"]) == (F, N) and OFF in o["readings"]["P7"], t
    # (c) one seed learns nothing, one failed: fewer than two testable seeds; with one failed seed the other two decide
    C = make("C_M0", {"42": .6 * w, "43": 0 * w, "44": .6 * w})
    o = call(C)
    assert o["seeds"]["43"]["testable"] is False and o["overall"]["testable_seeds"] == 2 and o["overall"]["P7_frozen"] == S, o["overall"]
    o = call({**C, "43": {"missing": "guard stop"}})
    assert o["status"] == "OK" and o["seeds"]["43"] == {"testable": False, "missing": "guard stop"} and o["overall"]["P7_frozen"] == S
    o = call({**C, "42": {"missing": "guard stop"}})
    assert o["overall"]["testable_seeds"] == 1 and o["overall"]["P7_frozen"] == o["overall"]["P8_frozen"] == o["overall"]["cross_head_final"] == X
    assert call({s: {"missing": "x"} for s in SEEDS})["overall"]["testable_seeds"] == 0
    # (d) the control gained and darkened five times as much: frozen "less", but the same darkening per unit of gain
    o = call(make("D_M0", .6 * w, ctl="X"))
    x, t = o["seeds"]["44"]["cross_head"], o["overall"]
    assert abs(x["gain_ratio"]["value"] - .2) < .05 and x["gain_confounded"] and t["P8_frozen"] == S, x
    assert (t["cross_head_frozen"], t["cross_head_final"]) == ("DARKENS_LESS_THAN_M3", U) and "不能寫成否證" in o["readings"]["cross_head"], t

    # (e) seed_stats: the same resampled prompts for the arm and its control, q with the pool uncertainty, testability by CI
    root = str(T)
    pool = E.load_pool(root, {"pool": "pool", "pool_scores": "pool_scores.csv"}, "m0", TEST_POOL["pool_sha"], TEST_POOL["pool_files"])
    ps = E.pool_stats(pool, 1000, 1000, np.random.default_rng(1))
    a = E.load_seed(root, "42", A["42"], TEST_POOL["base_digest"])
    assert np.abs(E.emb_mean(a["ctl"]) - EC["42"]).max() < 1e-5              # a folder with four models: only the rows of the tag
    hs = E.read_head_scores(T / A["42"]["head_scores"], "m0", a["base"], a["arm"])
    go = lambda a, hs, ps: E.seed_stats(a, hs, ps, 1000, np.random.default_rng(2))
    e1 = rng.standard_normal(n)
    a2, dm = copy.copy(a), .6 * (1 + e1)
    a2["ctl"] = {**a["ctl"], "m3": a["ctl_base"]["m3"] + dm, "cen": a["ctl_base"]["cen"] - 700 * dm}
    a2["arm"] = {**a["arm"], "cen": a["base"]["cen"] - 560 * dm}
    hs2 = {"base": hs["base"], "rl": hs["base"] + .5 * dm}
    x = go(a2, hs2, ps)["cross_head"]
    gm = .5 / ps["sd_within"] * ps["sd_within_m3"]
    for r, want in (((x["ratio"], *x["ci95"]), .8), ((x["gain_ratio"]["value"], *x["gain_ratio"]["ci95"]), gm),
                    ((x["adj_lo"]["value"], *x["adj_lo"]["ci95"]), .8 / gm), ((x["adj_up"]["value"], *x["adj_up"]["ci95"]), .8 / gm ** 2)):
        assert max(abs(z - want) for z in r) < 1e-6, (r, want)
    s = go(a2, hs2, ps)
    assert s["d_centroid"]["ci95"][1] - s["d_centroid"]["ci95"][0] > 50
    wide = go(a2, hs2, {**ps, "b_bt": ps["b"] * np.linspace(.2, 2, 1000)})       # an uncertain b widens the CI of q
    assert wide["p8"]["ci95"][1] - wide["p8"]["ci95"][0] > 5 * (s["p8"]["ci95"][1] - s["p8"]["ci95"][0]) and s["p8"]["ci_inside_range"] is False
    for f0, f1, inside in ((.8, 1.5, True), (.8, 4, False), (.2, 1.5, False)):   # q = 1.25 / f must stay inside [0.5, 3] at both ends
        z = go(a2, hs2, {**ps, "b": -896., "b_bt": -896 * np.linspace(f0, f1, 1000)})["p8"]
        assert z["ci_inside_range"] is inside and z["label_frozen"] == "IN_RANGE" and abs(z["q"] - 1.25) < 1e-6, (f0, f1, z)
    noise = np.where(np.arange(n) % 2, 1., -1.) * 1000        # darker by the point only: the slope has the right sign, no "darker"
    z = go({**a2, "arm": {**a2["arm"], "cen": a["base"]["cen"] - 20 + noise}}, hs2, ps)
    assert z["d_centroid"]["value"] < 0 < z["d_centroid"]["ci95"][1] and z["p7_i"] == {"label_frozen": "CONSISTENT", "darker_by_ci": False}, z["p7_i"]
    z = go(a2, hs2, {**ps, "b_ci_excludes_0": False})
    assert z["p7_i"]["label_frozen"] == z["p8"]["label_frozen"] == "NO_PREDICTION" and z["p8"]["ci_inside_range"] is False
    hs3 = {"base": hs["base"], "rl": hs["base"] + .02 + 1. * (e1 - e1.mean())}   # a positive point whose CI includes 0
    z = go(a2, hs3, ps)
    assert z["d_head"]["value"] > 0 and z["d_head"]["ci95"][0] < 0 and z["testable"] is False
    # the permutation null: the 97.5th percentile (one-sided 2.5 %), centred on 0
    D = (E.emb_mean(a["arm"]) - E.emb_mean(a["base"])).mean(0)
    null = np.array([E.cos(g, D) for g in ps["perm_g"]])
    assert abs(s["p7_ii"]["null_q975"] - np.quantile(null, .975)) < 1e-12 and abs(np.median(null)) < .1 and np.quantile(null, .5) < .3 < np.quantile(null, .975)
    flat = E.pool_stats({**pool, "sc": np.random.default_rng(0).standard_normal((P, K))}, 1000, 10, np.random.default_rng(1))
    assert flat["b_ci_excludes_0"] is False and ps["b_ci_excludes_0"] is True

    # ---- wrong input: every line must give an ERROR JSON with its own reason ---------------------------------------------------
    def edit(path, value, src=A):                             # edit("42.arm", x); value None deletes
        m = copy.deepcopy(src)
        *head, last = path.split(".")
        q = m
        for k in head:
            q = q[k]
        if value is None:
            del q[last]
        else:
            q[last] = value
        return m

    eb = EB["EV_BASE"]
    ea = eb + .6 * w + .15 * rng.standard_normal((n, d))
    part = lambda tag, sha, e=ea: (tag, 0, e, M3(e), centroid(e), sha)
    write("TAG43", [part("ext:W33_E2B_M0_s43:r200", "t1")])
    write("TAG421", [part("ext:W33_E2B_M0_s421:r200", "t1")])
    write("TAG150", [part("ext:W33_E2B_M0_s42:r150", "t2")])
    write("TAGCTL", [part("ext:W33_ctl_s42:r200", "t3")])
    write("BLANK", [part("ext:W33_E2B_M0_s42:r200", "")])
    write("BASE_BLANK", [("base", 0, eb, M3(eb), CB["EV_BASE"], "")])
    write("FOUR", [("ext:W33_E2B_M0_s42:r200", 0, ea[:4], M3(ea[:4]), centroid(ea[:4]), "t4")])
    write("BASE_FOUR", [("base", 0, eb[:4], M3(eb[:4]), CB["EV_BASE"][:4], "b4")])
    for t, name in (("W33_E1_LOW_s42", "LOW"), ("W32_LAG_s43", "LAG"), ("W33_E2B_M1_s42", "M1"), ("W32_E2B_M0_s42", "W32"), ("W33_E2B_M0_s42_ctl", "MCTL")):
        write(name, [part(f"ext:{t}:r200", name)])
    eo = rng.standard_normal((n, d))
    write("BASE_OTHER", [("base", 0, eo, M3(eo), centroid(eo), "other")])
    write("CTL_IDS", [part("ext:W29_CTL_s42:r200", "ids")], pd=[f"y_dev_{i:03d}" for i in range(1, n + 1)])
    write("CTL150", [part("ext:W29_CTL_s42:r150", "t5")])
    write("CTL44", [part("ext:W29_CTL_s44:r200", "t6")])
    write("BASE_TAG", [("ext:W29_CTL_s42:r000", 0, eb, M3(eb), CB["EV_BASE"], "t7")])
    write("TWICE", [part("ext:W33_E2B_M0_s42:r200", "t8")])
    z = np.load(T / "TWICE/_features.npz")
    np.savez(T / "TWICE/_features.npz", keys=np.append(z["keys"], z["keys"][:1]), vggish=np.concatenate([z["vggish"], z["vggish"][:1]]))
    hs_rows = list(csv.DictReader(open(T / A["42"]["head_scores"], newline="")))

    def scores(name, rows, cols=("arm", "prompt_id", "m0", "m3")):
        with open(T / name, "w", newline="") as f:
            wr = csv.DictWriter(f, cols, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(rows)
        return edit("42.head_scores", name)

    def same_audio(folder, src, k, tag, e=ea):                # the arm of A with k clips that carry the audio of `src`
        write(folder, [part(tag, folder, e)])
        rows = list(csv.DictReader(open(T / folder / "per_clip.csv", newline="")))
        for i in range(k):
            rows[i]["sha256"] = f"{src}-{rows[i]['prompt_id']}-0"
        with open(T / folder / "per_clip.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, FIELDS)
            wr.writeheader()
            wr.writerows(rows)
        return folder

    def shared(src, k, seed="42", tag="ext:W33_E2B_M0_s42:r200", key="arm"):
        m = edit(f"{seed}.{key}", same_audio(f"SH_{src}_{k}_{key}".replace(".", ""), src, k, tag))
        if key == "arm":
            head_csv("SH.csv", eb, ea, M3(eb), M3(ea))
            m[seed]["head_scores"] = "SH.csv"
        return m

    assert call(shared("c42", 10))["status"] == "OK"          # exactly 10 % shared audio is still allowed
    three = {s: copy.deepcopy(A["42"]) for s in SEEDS}
    c43 = "ext:W32_CTL_s43:r200"
    same = [{**r, "m3": r["m0"]} for r in hs_rows]                           # the m0 column copied from m3 (here: m3 = m0, within the tolerance)
    one = [{**r, "m0": float(r["m0"]) + (r["prompt_id"] == pd[0])} for r in same]
    assert call(scores("h10.csv", one))["status"] == "OK"                    # one clip that differs in each arm is enough
    write("BASE_1", [("base", 0, eb, M3(eb), CB["EV_BASE"], "EV_BASE")])     # the right clips except one
    text = (T / "BASE_1/per_clip.csv").read_text().replace(f"EV_BASE-{pd[7]}-0", "x")
    (T / "BASE_1/per_clip.csv").write_text(text)
    cases = [(edit("42.arm", "LOW"), "must hold W33_E2B_M0_s42"), (edit("43.arm", "LAG"), "must hold W33_E2B_M0_s43"), (edit("42.arm", "M1"), "must hold W33_E2B_M0_s42"), (edit("42.arm", "W32"), "must hold W33_E2B_M0_s42"), (edit("42.arm", "MCTL"), "not be a control"),
             (edit("42.m3_control.base", "BASE_OTHER"), "the clips of ctl_base"), (edit("44.m3_control.base", "BASE_OTHER"), "the clips of ctl_base"),
             (edit("42.base", "BASE_OTHER"), "the clips of base"), (edit("43.m3_control.base", "BASE_1"), "the clips of ctl_base"), (edit("43.base", "BASE_1"), "the clips of base"),
             (edit("42.m3_control.arm", "CTL_IDS"), "prompts differ"),
             (scores("h11.csv", same), "columns of the base rows are identical"),
             (scores("h12.csv", [r if r["arm"] == "base" else {**r, "m3": r["m0"]} for r in hs_rows]), "columns of the rl rows are identical"),
             (three, "seed 43: the M3 control is"), (edit("43.arm", A["42"]["arm"]), "must hold W33_E2B_M0_s43"), (edit("42.arm", "TAG43"), "must hold W33_E2B_M0_s42"),
             (edit("42.arm", "TAG421"), "must hold W33_E2B_M0_s42"), (edit("42.arm", "TAG150"), "end with :r200"), (edit("42.arm", "TAGCTL"), "not be a control"),
             (edit("42.arm", A["42"]["m3_control"]["arm"]), "not be a control"), (edit("42.m3_control.arm", "CTL150"), "expected W29_CTL_s42 at r200"),
             (edit("44.m3_control.arm", "CTL44"), "expected W32_CTL_s44"), (edit("42.m3_control.arm", "EV_CTL_s43"), "expected W29_CTL_s42"),
             (edit("42.m3_control.arm", "EV_CTL_s42"), "expected exactly one model"), (edit("42.base", "BASE_TAG"), "not 'base'"),
             (edit("42.m3_control.base", "BASE_TAG"), "not 'base'"), (edit("42.arm", "BLANK"), "without audio sha256 in arm"),
             (edit("42.m3_control.base", "BASE_BLANK"), "without audio sha256 in ctl_base"), (edit("42.arm", "FOUR"), "prompts differ"),
             (edit("42.base", "BASE_FOUR"), "4 prompts instead of 100"), (edit("42.m3_control.base", "BASE_FOUR"), "prompts differ"),
             (edit("42.arm", "TWICE"), "stored twice"), (edit("42.arm", "nowhere"), "FileNotFoundError"),
             (shared("c42", 11), "42:arm and 42:ctl have the same audio for 11 %"), (shared("EV_BASE", 11), "42:arm and 42:base have the same audio"),
             (shared("W33_E2B_M043", 11), "42:arm and 43:arm have the same audio"),
             (shared("c42", 11, "43", c43, "m3_control.arm"), "42:ctl and 43:ctl have the same audio"),
             (shared("EV_BASE", 11, "43", c43, "m3_control.arm"), "43:ctl and 43:ctl_base have the same audio"),
             (edit("42.head_scores", A["44"]["head_scores"]), "the m3 column of the rl rows differs"),
             (edit("42.head_scores", C["42"]["head_scores"]), "the m3 column of the rl rows differs"),
             (scores("h1.csv", hs_rows, ("arm", "prompt_id", "m0")), "no column m3"), (scores("h2.csv", hs_rows, ("arm", "prompt_id", "m3")), "no column m0"),
             (scores("h3.csv", hs_rows[:-1]), "the rl rows do not hold exactly"), (scores("h4.csv", hs_rows + hs_rows[:1]), "the base rows do not hold exactly"),
             (scores("h5.csv", hs_rows + [{**hs_rows[0], "arm": "ctl"}]), "unknown arms"), (scores("h6.csv", [{**hs_rows[0], "m0": "nan"}] + hs_rows[1:]), "non-finite"),
             (scores("h7.csv", []), "no column m0"),
             (edit("44", None), "seeds must be exactly"), ({"1": A["42"], "2": A["43"], "3": A["44"]}, "seeds must be exactly"), ({**A, "45": A["44"]}, "seeds must be exactly"),
             ([], "seeds must be exactly"), (edit("42", "x"), "not an object"), (edit("42.m3_control", None), "the keys must be"), (edit("42.typo", 1), "the keys must be"),
             (edit("42.m3_control.base", None), "exactly base and arm"), (edit("42", {"missing": ""}), "a failed training is written"),
             (edit("42", {"missing": "x", "arm": "y"}), "a failed training is written")]
    for seeds, text in cases:
        o = call(seeds)
        assert o["status"] == "ERROR" and text in o["reason"] and "overall" not in o, (text, o["reason"])
    m3ok = [{**r, "m3": float(r["m3"]) + (.0459 if i == 0 else 0)} for i, r in enumerate(hs_rows)]     # + .004 of head_csv: .0499 and .0501
    assert call(scores("h8.csv", m3ok))["status"] == "OK"
    m3ok[0]["m3"] += .0002
    assert "the m3 column of the base rows differs" in call(scores("h9.csv", m3ok))["reason"]
    for extra, text in (({"head": "m3"}, "head must be 'm0'"), ({"head": "m9"}, "head must be 'm0'"), ({"cross_head_line": .05}, "fixed at 0.5"),
                        ({"cross_head_line": None}, "fixed at 0.5"), ({"cross_head_lin": .5}, "unknown keys")):
        o = call(A, **extra)
        assert o["status"] == "ERROR" and text in o["reason"], (extra, o["reason"])
    assert call(A, cross_head_line=.5, notes="x")["status"] == "OK"
    # the pool: the real program accepts only the frozen file and the frozen slope
    o = call(A, test=False)
    assert o["status"] == "ERROR" and "the pool scores are not the frozen file" in o["reason"] and o["meta"]["test_pool"] is None, o["reason"]
    for key, text in (("pool_sha", "the pool scores are not the frozen file"), ("pool_files", "is not the frozen file"), ("base_digest", "are not the D100 Base")):
        o = call(A, drop=(key,))                              # the built-in values are the ones in force
        assert o["status"] == "ERROR" and text in o["reason"], o["reason"]
    # another VGGish or centroid file of the pool: reversed rows, noise, the other sign, one centroid changed
    z = np.load(T / "pool/_features.npz")
    for name, x in (("rev", z["vggish"][::-1]), ("noise", rng.standard_normal(z["vggish"].shape)), ("sign", -z["vggish"])):
        shutil.copytree(T / "pool", T / f"pool_{name}")
        np.savez(T / f"pool_{name}/_features.npz", keys=z["keys"], vggish=x)
        o = call(A, pool=f"pool_{name}")
        assert o["status"] == "ERROR" and "the pool's _features.npz is not the frozen file" in o["reason"], o["reason"]
    shutil.copytree(T / "pool", T / "pool_c")
    text = (T / "pool_c/per_clip.csv").read_text()
    (T / "pool_c/per_clip.csv").write_text(text + "extra,0,other,1.0\n")
    assert "the pool's per_clip.csv is not the frozen file" in call(A, pool="pool_c")["reason"]
    # --root goes before the root of the map
    B0 = ("--boot", "1000", "--perm", "1000")
    assert call(A, args=(*B0, "--root", str(T)), root=str(T / "nowhere"))["status"] == "OK" and call(A, root=str(T / "nowhere"))["status"] == "ERROR"
    assert call(A, args=(*B0, "--root", str(T / "nowhere")))["status"] == "ERROR"
    # the output says whether the options of the formal run were used
    for args, want in (((), True), (("--seed", "20261223", "--boot", "2000", "--perm", "1000"), True), (("--seed", "1"), False), (("--boot", "1000"), False),
                       (("--perm", "2000"), False), (("--root", str(T)), True), (("--prem", "1"), None)):
        assert call({}, args=args)["meta"]["default_run_options"] is want, args
    keep = TEST_POOL
    for shift, ok in ((.999, True), (1.001, False), (-1.001, False)):
        TEST_POOL = {**keep, "pool_b": b_hat + shift}
        o = call(A)
        assert (o["status"] == "OK") == ok and (ok or "b of m0 in the pool" in o["reason"]), o["reason"]
    for name, rows, text in (("p1.csv", prow + prow[:1], "hold a clip twice"), ("p2.csv", prow[1:], "incomplete"),
                             ("p3.csv", [{k: x for k, x in r.items() if k != "m3"} for r in prow], "no column m3")):
        TEST_POOL = pool_csv(name, rows)
        o = call(A, pool_scores=name)
        assert o["status"] == "ERROR" and text in o["reason"], o["reason"]
    TEST_POOL = keep
    # options
    for args, text in ((("--prem", "1000"), "unknown option"), (("--perm",), "has no value"), (("--perm", "--seed"), "has no value"),
                       (("--perm", "1000", "--perm", "1000"), "given twice"), (("--perm", "999"), "at least 1000"), (("--boot", "999"), "at least 1000"),
                       (("--refs", "x"), "unknown option")):
        o = call(A, args=args)
        assert o["status"] == "ERROR" and text in o["reason"], (args, o["reason"])
    # output: a real process; a path that cannot be written gives stderr and a non-zero code, nothing is left behind
    (T / "folder").mkdir()
    for out, rc in (("sub/new.json", 0), ("folder", 1)):
        p = subprocess.run([sys.executable, "e2b_analyze.py", str(T / "map.json"), str(T / out)], capture_output=True, text=True, cwd=Path(__file__).resolve().parent)
        assert p.returncode == rc and ("could not write" in p.stderr) == bool(rc), (p.returncode, p.stderr)
    assert "not the frozen file" in json.loads((T / "sub/new.json").read_text())["reason"] and not list(T.rglob("*.tmp"))
    old, E.os.replace = E.os.replace, lambda a, b: (_ for _ in ()).throw(OSError("disk"))
    try:
        before = (T / "o.json").read_text()
        with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()):
            assert E.main(["x", str(T / "map.json"), str(T / "o.json")]) == 1 and "disk" in err.getvalue()
        assert (T / "o.json").read_text() == before and not list(T.rglob("*.tmp"))
    finally:
        E.os.replace = old
    with contextlib.redirect_stdout(io.StringIO()):
        assert E.main(["x", "m.json"]) == 2 and E.main(["x", "m.json", "--boot"]) == 2
finally:
    shutil.rmtree(T, ignore_errors=True)
print("e2b_analyze: all checks passed")
