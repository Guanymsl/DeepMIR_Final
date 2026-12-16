"""Tests of bon32.py (phase 22d offline Best-of-N analysis).  usage: python test_bon32.py [PER_CLIP_CSV PREREG_OUT_JSON]
The optional pair is the frozen 12-15 BoN input / output (the frozen 12-15 BoN files, not published: A0_pool_eval/
per_clip_instr20_m3.csv and math/bon/bon_m3_primary_instr20.json); without it the regression test is reported SKIP."""
import csv
import itertools
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bon32 as B  # noqa: E402

PASSED, FAILED = [], []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  {detail}"))


def brute(x, s, N):
    """Mean over all N-subsets of x at the subset's argmax of s (ties -> lower index)."""
    tot, cnt = 0.0, 0
    for sub in itertools.combinations(range(len(s)), N):
        best = min(sub, key=lambda k: (-s[k], k))
        tot += x[best]
        cnt += 1
    return tot / cnt


def test_closed_form():
    rng = np.random.default_rng(1)
    worst = 0.0
    for M in (1, 2, 3, 5, 7, 9):
        for trial in range(20):
            s = rng.integers(0, 4, M).astype(float) if trial % 2 else rng.normal(size=M)   # even trials: ties
            x = rng.normal(size=M)
            for N in range(1, M + 1):
                cf = B.expected_bon(x[None], s[None], N)[0]
                worst = max(worst, abs(cf - brute(x, s, N)))
    check("closed form == brute-force subset enumeration (M <= 9, with and without ties)", worst < 1e-12, worst)
    s = np.round(rng.normal(size=32), 1)                       # many ties at M = 32
    x = rng.normal(size=32)
    worst = max(abs(B.expected_bon(x[None], s[None], N)[0] - brute(x, s, N)) for N in (1, 2, 3, 30, 31, 32))
    check("closed form == enumeration at M = 32, N in {1, 2, 3, 30, 31, 32} with ties", worst < 1e-12, worst)
    check("weights sum to 1 for every (M, N) with M <= 32",
          all(abs(B.bon_weights(M, N).sum() - 1) < 1e-12 for M in range(1, 33) for N in range(1, M + 1)))
    x = rng.normal(size=(4, 32))
    s = rng.normal(size=(4, 32))
    check("N = 1 is the pool mean; N = M is the argmax", np.allclose(B.expected_bon(x, s, 1), x.mean(1)) and
          np.allclose(B.expected_bon(x, s, 32), x[np.arange(4), s.argmax(1)]))


def test_c4():
    check("c4(16) matches the prereg constant 0.98348", abs(B.c4(16) - 0.98348) < 5e-6, B.c4(16))
    sims = np.random.default_rng(2).normal(size=(200000, 32)).std(1, ddof=1).mean()
    check("c4(32) matches simulation", abs(B.c4(32) - sims) < 1e-3, (B.c4(32), sims))


def test_core_vs_loop():
    """core() on a 2-D draw matrix == a loop of 1-D replicates (vectorisation is exact)."""
    rng = np.random.default_rng(3)
    S = rng.normal(size=(12, 32))
    V = {"pq": S * 0.5 + rng.normal(size=(12, 32)), "clap": rng.normal(size=(12, 32))}
    V["clap"][3, 5] = np.nan                                   # prompt 3 excluded for clap only
    pp = B.per_prompt(S, V, B.NS)
    draws = rng.integers(0, 12, (7, 12))
    full = B.core(pp, draws, B.c4(32))
    worst = 0.0
    for b in range(7):
        one = B.core(pp, draws[b], B.c4(32))
        worst = max(worst, abs(one["R"][0] - full["R"][b]).max(), abs(one["m"]["pq"]["TR"][0] - full["m"]["pq"]["TR"][b]).max(),
                    np.nanmax(abs(one["m"]["clap"]["dq"][0] - full["m"]["clap"]["dq"][b])))
    check("vectorised bootstrap == per-replicate loop", worst < 1e-12, worst)
    ok = B.core(pp, np.arange(12), B.c4(32))["m"]["clap"]["mu"][0]
    want = np.stack([B.expected_bon(np.delete(V["clap"], 3, 0), np.delete(S, 3, 0), N) for N in B.NS], 1).mean(0)
    check("per-metric exclusion drops only that prompt", np.allclose(ok, want))


def test_regression(csv_path, ref_path):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    ids = sorted({r["example_id"] for r in rows})
    by = {(r["example_id"], int(r["k"])): r for r in rows}

    def table(col):
        return np.array([[float(by[(i, k)][col]) for k in range(16)] for i in ids])
    S = table("m3_reward")
    cols = {"PQ": "ab_PQ", "CE": "ab_CE", "CLAP_center10s_music": "clap_hw3_music_audioset"}
    V = {n: table(c) for n, c in cols.items()}
    Ns = tuple(range(1, 17))
    pp = B.per_prompt(S, V, Ns)
    draws = np.random.default_rng(0).integers(0, len(ids), (10000, len(ids)))
    obs, reps = B.core(pp, np.arange(len(ids)), 0.98348), B.core(pp, draws, 0.98348)
    ref = json.loads(Path(ref_path).read_text(encoding="utf-8"))
    d = abs(obs["sigma_w"][0] - ref["sigma_w_selector_10s"])
    d = max(d, max(abs(obs["R"][0][N - 1] - ref["R_N"][str(N)]) for N in Ns))
    check("regression: sigma_w and R_N (N = 1..16) == apply_prereg_m3 output", d < 1e-12, d)
    lo, hi = B.pct(reps["R"])
    d = max(max(abs(lo[N - 1] - ref["R_N_ci95"][str(N)][0]), abs(hi[N - 1] - ref["R_N_ci95"][str(N)][1])) for N in Ns)
    check("regression: R_N bootstrap CI (B = 10000, seed 0) == apply_prereg_m3 output", d < 1e-12, d)
    worst = 0.0
    for n in cols:
        m, o = ref["metrics"][n], obs["m"][n]
        worst = max(worst, abs(o["rho"][0] - m["rho_within"]), abs(o["beta"][0] - m["beta_within"]),
                    max(abs(o["dq"][0][N - 1] - m["dq_N"][str(N)]) for N in Ns),
                    max(abs(o["Q"][0][N - 1] - m["Q_N"][str(N)]) for N in Ns))
        q16 = B.pct(reps["m"][n]["Q"][:, 15])
        worst = max(worst, abs(q16[0] - m["Q16_ci95"][0]), abs(q16[1] - m["Q16_ci95"][1]))
        for N in (4, 8, 16):
            tr = B.pct(reps["m"][n]["TR"][:, N - 1])
            worst = max(worst, abs(tr[0] - m["D4_TR_ci95"][str(N)][0]), abs(tr[1] - m["D4_TR_ci95"][str(N)][1]))
    check("regression: rho, beta, dq_N, Q_N, Q16 CI, TR CIs of PQ / CE / CLAP == apply_prereg_m3 output", worst < 1e-12, worst)


def fake_scores(path, tag, rng, shift=0.0, nan_prompt=None):
    ids = [f"p{i:02d}" for i in range(20)]
    rows = []
    for i in ids:
        q = rng.normal()
        for k in range(32):
            s = rng.normal() + shift
            r = {"arm": tag, "update": None, "example_id": i, "k": k, "pool_half": "k0_15" if k < 16 else "k16_31",
                 "m3": s, "clap": 0.2 + 0.01 * rng.normal(), "pq": 7 + 0.3 * s + q + 0.2 * rng.normal(),
                 "ce": 6 + 0.4 * s + 0.2 * rng.normal(), "cu": 7.0, "pc": 3.0, "muq": 0.1, "centroid": 2000.0,
                 "rolloff85": 4000.0, "hf_ratio": 0.02, "bw30": 3000.0 if rng.random() < 0.3 else 6000.0,
                 "trailing_silent_seconds": 0.0, "silence_fraction": 0.0, "clipping_ratio": 0.0,
                 "gen_seconds": 1.5 if k < 16 else 1.0}
            if i == nan_prompt and k == 7:
                r["m3"] = None
            rows.append(r)
    path.write_text(json.dumps({"arm": tag, "rows": rows, "hardware": {"gen_seconds_mean": {"k0_15": 1.5, "k16_31": 1.0}},
                                "scorer": {"m3_wall_seconds": 64.0}}), encoding="utf-8")


def test_end_to_end():
    rng = np.random.default_rng(4)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        fake_scores(d / "a0.json", "A0", rng)
        fake_scores(d / "a1.json", "A1_u160", rng, shift=0.5, nan_prompt="p03")
        out = d / "out.json"
        B.main(["--scores", f"a0={d / 'a0.json'}", "--scores", f"a1_u160={d / 'a1.json'}", "--out", str(out), "--B", "500"])
        r = json.loads(out.read_text())
    a0, a1 = r["arms"]["a0"], r["arms"]["a1_u160"]
    check("end to end: missing arms listed, PE1 family 12", r["arms_missing"] == ["a3_u160", "a1_u640"] and
          r["PE1"]["family"] == 12 and len(r["PE1"]["estimates"]) == 6)
    check("end to end: the prompt with a missing M3 is excluded (and only in its arm)",
          a1["excluded_prompts"] == ["p03"] and a1["prompts"] == 19 and a0["prompts"] == 20)
    check("end to end: M3 inflation positive and increasing in N", all(a0["I_N_raw"][str(N)] < a0["I_N_raw"][str(M)]
                                                                     for N, M in zip(B.NS, B.NS[1:])))
    check("end to end: PQ transfers in the synthetic pool (beta > 0)", a0["metrics"]["pq"]["dq_N"]["32"] > 0 and
          a0["metrics"]["pq"]["beta_within"] > 0)
    q = a0["S5_quality_compute"]
    check("end to end: quality-compute table NFE = 50 N, GPU-s = N x per-clip time",
          [x["NFE_per_selected_clip"] for x in q] == [50 * N for N in B.NS] and
          abs(q[-1]["gen_gpu_seconds_per_selected_clip"]["k16_31"] - 32.0) < 1e-12 and
          abs(q[0]["selection_gpu_seconds_per_selected_clip"] - 64.0 / 640) < 1e-12)
    check("end to end: PE2 needs A0 and the A1 arm on common prompts; u640 reported missing",
          r["PE2"]["prompts"] == 19 and r["PE2"]["estimates"]["m3/u640"] == "arm missing"
          and "m3/u160" in r["PE2"]["estimates"])
    check("end to end: degeneracy-under-selection metric present", "bw30_below_4khz" in a0["metrics"])
    check("end to end: H1 and 16-pool comparison present", "m3" in a0["H1_half_shift"] and "16" in a0["pool16"]["R_N"])


if __name__ == "__main__":
    test_closed_form()
    test_c4()
    test_core_vs_loop()
    if len(sys.argv) == 3 and Path(sys.argv[1]).is_file() and Path(sys.argv[2]).is_file():
        test_regression(sys.argv[1], sys.argv[2])
    else:
        print("SKIP regression (frozen 12-15 files not given)")
    test_end_to_end()
    print(f"{len(PASSED)} PASS, {len(FAILED)} FAIL")
    sys.exit(1 if FAILED else 0)
