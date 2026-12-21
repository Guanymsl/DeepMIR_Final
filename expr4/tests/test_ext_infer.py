"""CPU tests of the extension inference / eval side (ext/run_ext.py, gen, score, devset, probe, bon, uncert).

Mock DiT = the trainer's FakePolicy driven through a stock-ACE-Step-like CFG sampler (tests/test_ext_infer_fakes.py),
mock M3 = reward.MockReward, stub CLAP / VGGish / PaSST extractors (eval._dispatch replaced)."""
from __future__ import annotations

import itertools
import json
import math
import os
import time
from math import comb
from pathlib import Path

import numpy as np
import pytest
import torch

import common as C
import trainer_fakes as F

pytestmark = pytest.mark.skipif(not F.setup(), reason="GCCA code (gcca_experiment) not found")

import test_ext_infer_fakes as X  # noqa: E402
from ext import collect as CL  # noqa: E402
from ext import bon as B  # noqa: E402
from ext import devset as DV  # noqa: E402
from ext import gen as G  # noqa: E402
from ext import probe as P  # noqa: E402
from ext import run_ext as R  # noqa: E402
from ext import score as S  # noqa: E402
from ext import uncert as U  # noqa: E402


def _cfg(root: Path, mock=True, **run):
    cfg = C.load_config(root=root)
    cfg["eval"]["bootstrap"].update(n=500, fad_n=40)             # small bootstraps keep the CPU tests fast
    cfg["ext_run"] = {"mock_rm": mock, "limit_prompts": run.get("limit_prompts"), "limit_rounds": None,
                      "limited": run.get("limit_prompts") is not None}
    return cfg


@pytest.fixture(scope="module")
def policy_cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("polroot")
    cfg = _cfg(root)
    return cfg, X.cfg_policy(cfg)


def _items(models, cfgs, steps, pids, ks, cap="calm piano piece"):
    return [{"model": m, "prompt_id": p, "caption": f"{cap} {p}", "k": k, "cfg_scale": c, "steps": s}
            for m, c, s, p, k in itertools.product(models, cfgs, steps, pids, ks)]


# ---------------------------------------------------------------------------------------------------- dispatch
def test_handlers_cover_contract():
    assert set(R.HANDLERS) == {"devset", "gen_eval", "m3_probe", "bon_pool", "m3_uncert", "train_variant", "grad_bank",
                               "smoke", "collect"}
    assert R.HANDLERS["train_variant"] == "ext.train_variant:run" and R.HANDLERS["grad_bank"] == "ext.gradbank:run"
    with pytest.raises(ValueError):
        R.handler("nope")


def test_every_experiment_yaml_is_valid_and_has_controller_block():
    allowed_lane = {0: (600, 100), 1: (1200, 50)}
    ids = []
    for p in sorted(R.EXPERIMENTS.glob("X*.yaml")):
        exp = R.load_experiment(p.stem)
        ids.append(exp["id"])
        c = exp["controller"]
        mx_min, mx_mem = allowed_lane[c["lane"]]
        assert isinstance(c["minutes"], int) and 10 <= c["minutes"] <= mx_min, p.name
        assert isinstance(c["mem_gb"], int) and c["mem_gb"] <= mx_mem, p.name
        assert isinstance(c["cpus"], int) and c["cpus"] <= 16, p.name
        assert isinstance(c["after"], list), p.name
    assert {"XS_smoke", "X00_devset", "X01_cfg_1v7", "X01b_ctrl_5070", "X02_cfg_grid", "X03_steps", "X04_lcurve",
            "X05_m3probe", "X06_bonpool", "X07_m3uncert"} <= set(ids)
    lanes = {i: R.load_experiment(i)["controller"]["lane"] for i in ids if not i.startswith("XS_smoke_")}
    assert lanes["X01b_ctrl_5070"] == 1 and all(v == 0 for k, v in lanes.items() if k != "X01b_ctrl_5070")
    assert R.load_experiment("XS_smoke")["controller"]["after"] == []
    for i in ("X01_cfg_1v7", "X01b_ctrl_5070", "X02_cfg_grid", "X03_steps", "X04_lcurve", "X05_m3probe", "X06_bonpool"):
        assert R.load_experiment(i)["controller"]["after"] == ["XS_smoke", "X00_devset"]
    assert R.load_experiment("X07_m3uncert")["controller"]["after"] == ["XS_smoke", "X00_devset", "X06_bonpool",
                                                                       "X05_m3probe"]


def test_design_counts_match_prereg():
    want = {"X01_cfg_1v7": 600, "X01b_ctrl_5070": 300, "X02_cfg_grid": 1740, "X03_steps": 1200, "X04_lcurve": 600}
    for i, n in want.items():
        exp = R.load_experiment(i)
        assert R.design_count(exp, 100) == n == exp["expected"]["clips"]
    x5 = R.load_experiment("X05_m3probe")
    assert len(x5["conditions"]) == 21 and x5["conditions"] == P.CONDITIONS
    assert 21 * 200 == x5["expected"]["probe_clips"]
    x6 = R.load_experiment("X06_bonpool")
    assert len(x6["models"]) * x6["prompts"] * x6["k"] == 4800 == x6["expected"]["clips"]


# ---------------------------------------------------------------------------------------------------- STATUS logic
def _fake_exp_dir(tmp_path, monkeypatch, kind="devset"):
    d = tmp_path / "exps"
    d.mkdir(exist_ok=True)
    (d / "XT_dummy.yaml").write_text(f"id: XT_dummy\ntype: {kind}\nn: 1\n", encoding="utf-8")
    monkeypatch.setattr(R, "EXPERIMENTS", d)


def test_status_pass_fail_and_idempotent(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    _fake_exp_dir(tmp_path, monkeypatch)
    calls = []
    mode = {"v": "pass"}

    def fake_run(cfg, exp, out, log):
        calls.append(1)
        f = Path(out) / "result.json"
        C.write_json(f, {"x": 1})
        if mode["v"] == "boom":
            raise RuntimeError("boom")
        if mode["v"] == "kill":
            raise KeyboardInterrupt("SIGTERM")
        cnt = {"a": 2} if mode["v"] != "short" else {"a": 1}
        failed = ["some_check"] if mode["v"] == "check" else []
        return {"counts": cnt, "expected": {"a": 2}, "failed": failed, "notes": [], "outputs": [f]}

    import types
    mod = types.ModuleType("fake_handler_mod")
    mod.run = fake_run
    monkeypatch.setitem(__import__("sys").modules, "fake_handler_mod", mod)
    monkeypatch.setitem(R.HANDLERS, "devset", "fake_handler_mod:run")
    st = R.run_experiment("XT_dummy", root=str(root))
    assert st["state"] == "PASS" and st["stage"] == "ext:XT_dummy" and st["counts"] == st["expected"] == {"a": 2}
    for k in ("experiment", "type", "failed", "started", "ended", "elapsed_s", "gpu", "peak_vram_gb", "peak_rss_gb",
              "resolved_config_sha256", "code_sha256", "mock_rm", "notes"):
        assert k in st, k
    p = root / "ext" / "XT_dummy" / "STATUS.json"
    m0 = p.stat().st_mtime_ns
    time.sleep(0.05)
    st2 = R.run_experiment("XT_dummy", root=str(root))            # idempotent: verified, rewritten, not recomputed
    assert st2["state"] == "PASS" and st2.get("idempotent") and len(calls) == 1
    assert p.stat().st_mtime_ns != m0 and st2["ended"] >= st["ended"]
    (root / "ext" / "XT_dummy" / "result.json").write_text("tampered", encoding="utf-8")
    st3 = R.run_experiment("XT_dummy", root=str(root))            # output differs -> handler runs again
    assert st3["state"] == "PASS" and len(calls) == 2 and not st3.get("idempotent")
    mode["v"] = "short"
    assert R.run_experiment("XT_dummy", root=str(root), force=True)["failed"] == ["counts_differ_from_expected"]
    mode["v"] = "check"
    assert "some_check" in R.run_experiment("XT_dummy", root=str(root))["failed"]
    mode["v"] = "boom"
    st = R.run_experiment("XT_dummy", root=str(root))
    assert st["state"] == "FAIL" and st["reason"] == "error" and "boom" in st["error"]
    mode["v"] = "kill"
    with pytest.raises(KeyboardInterrupt):
        R.run_experiment("XT_dummy", root=str(root))
    st = C.read_json(p)
    assert st["state"] == "FAIL" and st["reason"] == "interrupted"
    mode["v"] = "pass"
    st = R.run_experiment("XT_dummy", root=str(root), mock_rm=True, limit_prompts=2)
    assert st["mock_rm"] is True and st["limited"] is True
    assert (root / "ext" / "XT_dummy" / "resolved_config.yaml").is_file()
    assert list((root / "ext" / "XT_dummy" / "status_history").glob("STATUS_*"))


def test_status_written_when_config_fails(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    d = tmp_path / "exps"
    d.mkdir()
    (d / "XT_bad.yaml").write_text("id: XT_other\ntype: devset\n", encoding="utf-8")
    monkeypatch.setattr(R, "EXPERIMENTS", d)
    st = R.run_experiment("XT_bad", root=str(root))
    assert st["state"] == "FAIL" and C.read_json(root / "ext" / "XT_bad" / "STATUS.json")["state"] == "FAIL"


def test_resolved_config_keeps_train_fingerprint(tmp_path):
    cfg = C.load_config(root=tmp_path)
    fp = C.train_fingerprint(cfg)
    cfg2, _ = R.resolve("X01_cfg_1v7", root=str(tmp_path))
    assert C.train_fingerprint(cfg2) == fp and cfg2["ext"]["id"] == "X01_cfg_1v7"


# ---------------------------------------------------------------------------------------------------- generation
def test_seeds_paired_and_manifest(tmp_path, policy_cfg):
    cfg0, pol = policy_cfg
    cfg = C.with_root(cfg0, tmp_path)
    items = _items(["base"], [1.0, 7.0], [3, 4], ["p0", "p1"], [0, 1])
    man = G.gen_set(cfg, items, tmp_path / "ext" / "XG", policy=pol, log=lambda *_: None)
    rows = C.read_csv(man)
    assert len(rows) == len(items) and list(rows[0])[:11] == ["model", "prompt_id", "k", "seed", "cfg_scale", "steps",
                                                               "path", "sha256", "gen_seconds", "peak", "gpu"]
    seeds = {}
    for r in rows:
        seeds.setdefault((r["prompt_id"], r["k"]), set()).add(r["seed"])
        assert r["path"].startswith("ext/XG/audio/base/cfg") and C.sha256_file(tmp_path / r["path"]) == r["sha256"]
    assert all(len(v) == 1 for v in seeds.values())
    assert len({next(iter(v)) for v in seeds.values()}) == 4
    assert int(rows[0]["seed"]) == C.seed_for("expr4x_gen", "p0", "0")
    m0 = {r["path"]: (tmp_path / r["path"]).stat().st_mtime_ns for r in rows}
    G.gen_set(cfg, items, tmp_path / "ext" / "XG", policy=pol, log=lambda *_: None)      # restart: nothing regenerated
    assert {r["path"]: (tmp_path / r["path"]).stat().st_mtime_ns for r in C.read_csv(man)} == m0
    with pytest.raises(ValueError):
        G.gen_set(cfg, items + items[:1], tmp_path / "ext" / "XG", policy=pol)


def test_cfg_call_counting_and_override_restored(tmp_path, policy_cfg):
    cfg0, pol = policy_cfg
    cfg = C.with_root(cfg0, tmp_path)
    before = (pol.gcfg["scale"], pol.K, list(pol.ts))
    items = _items(["base"], [1.0, 7.0], [5], ["p0"], [0])
    rows = C.read_csv(G.gen_set(cfg, items, tmp_path / "ext" / "XC", policy=pol, log=lambda *_: None))
    by = {G.fmt_cfg(r["cfg_scale"]): r for r in rows}
    assert by["1"]["dit_calls"] == "5" and by["1"]["dit_rows"] == "1" and by["1"]["uncond_null"] == ""
    assert by["7"]["dit_calls"] == "5" and by["7"]["dit_rows"] == "2" and by["7"]["uncond_null"] == "1"
    assert all(G.dit_ok(r) for r in rows)
    w1, _ = S.load_wave(tmp_path / by["1"]["path"])
    w7, _ = S.load_wave(tmp_path / by["7"]["path"])
    assert np.abs(w1 - w7).max() > 0
    assert (pol.gcfg["scale"], pol.K, list(pol.ts)) == before
    with pytest.raises(RuntimeError):
        with G.sampler(pol, 3.0, 7):
            assert pol.K == 7 and pol.gcfg["scale"] == 3.0 and len(pol.ts) == 8
            raise RuntimeError("x")
    assert (pol.gcfg["scale"], pol.K, list(pol.ts)) == before
    bad = dict(by["7"], dit_rows="1")
    assert not G.dit_ok(bad)


def test_cfg1_bit_identical_to_formal_path(tmp_path, policy_cfg):
    cfg0, pol = policy_cfg
    cfg = C.with_root(cfg0, tmp_path)
    steps = int(cfg["train"]["acestep"]["steps"])
    items = _items(["base"], [1.0], [steps], ["p0"], [0])
    r = C.read_csv(G.gen_set(cfg, items, tmp_path / "ext" / "XI", policy=pol, log=lambda *_: None))[0]
    res = G.formal_identity(cfg, pol, "base", items[0]["caption"], int(r["seed"]), tmp_path / r["path"])
    assert res["identical"] and res["max_abs_diff"] == 0.0


def test_resolve_model_checks(tmp_path, policy_cfg):
    cfg0, pol = policy_cfg
    cfg = C.with_root(cfg0, tmp_path)
    X.fake_checkpoint(cfg, pol, "ddpo", 50)
    m = G.resolve_model(cfg, "ddpo_r050", pol)
    assert m["kind"] == "formal" and m["round"] == 50 and "state" in m
    assert G.resolve_model(cfg, "ddpo_u050")["state_sha256"] == m["state_sha256"]
    with pytest.raises(RuntimeError):
        G.resolve_model(cfg, "nft_u200")                          # no run
    st = C.read_json(C.run_dir(cfg, "ddpo") / "STATUS.json")
    st["checkpoints"]["round_050"] = "0" * 64
    C.write_json(C.run_dir(cfg, "ddpo") / "STATUS.json", st)
    with pytest.raises(RuntimeError, match="records"):
        G.resolve_model(cfg, "ddpo_r050")
    with pytest.raises(ValueError):
        G.resolve_model(cfg, "ddpo_x200")
    X.fake_checkpoint(cfg, pol, "variant", 10, run_dir=C.path(cfg, "ext", "T99", "run"))
    assert G.resolve_model(cfg, "ext:T99:r010", pol)["kind"] == "ext"


# ---------------------------------------------------------------------------------------------------- probes
def test_probe_operations():
    sr = 48000
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, sr * 10)) * 0.1
    f = np.fft.rfftfreq(x.shape[1], 1 / sr)
    for fc in (8000, 1000, 500):
        y = P.perturb(x, sr, f"lp{fc}", "k")
        Y, Xs = np.fft.rfft(y, axis=1), np.fft.rfft(x, axis=1)
        assert np.abs(Y[:, f >= fc + 50]).max() < 1e-9 * np.abs(Xs).max()
        assert np.allclose(Y[:, f <= fc - 50], Xs[:, f <= fc - 50])
        assert math.isclose(float(P.lowpass_gain(np.array([fc]), fc)[0]), 0.5)
        assert np.allclose(y + P.perturb(x, sr, f"hp{fc}", "k"), x)
    assert np.allclose(P.perturb(x, sr, "gain_m6", "k"), x * 10 ** (-6 / 20))
    assert math.isclose(np.abs(P.perturb(x, sr, "peaknorm_m1", "k")).max(), 10 ** (-1 / 20))
    k = P.perturb(x, sr, "keep2.5", "k")
    assert np.all(k[:, int(2.5 * sr):] == 0) and np.array_equal(k[:, :int(2.5 * sr)], x[:, :int(2.5 * sr)])
    assert not P.perturb(x, sr, "zeros", "k").any()
    for snr in (30, 10, 0):
        n = P.perturb(x, sr, f"snr{snr}", "k") - x
        assert abs(10 * np.log10(np.mean(x ** 2) / np.mean(n ** 2)) - snr) < 0.05
    assert np.array_equal(P.perturb(x, sr, "snr10", "k"), P.perturb(x, sr, "snr10", "k"))
    assert not np.array_equal(P.perturb(x, sr, "snr10", "k"), P.perturb(x, sr, "snr10", "other"))
    assert abs(np.sqrt(np.mean(P.perturb(x, sr, "noise_m20", "k") ** 2)) - 0.1) < 1e-3
    assert np.array_equal(P.perturb(x, sr, "reverse", "k"), x[:, ::-1])
    assert np.array_equal(P.perturb(x, sr, "identity", "k"), x)
    assert len(P.CONDITIONS) == 21 and len(set(P.CONDITIONS)) == 21
    with pytest.raises(ValueError):
        P.perturb(x, sr, "bogus", "k")


# ---------------------------------------------------------------------------------------------------- BoN
def _brute(m3_row, vals, n):
    K = len(m3_row)
    tot = []
    for sub in itertools.combinations(range(K), n):
        best = max(sub, key=lambda k: (m3_row[k], -k))
        tot.append(vals[best])
    return float(np.mean(tot))


def test_bon_selection_matches_brute_force():
    rng = np.random.default_rng(1)
    K = 8
    m3 = np.round(rng.normal(size=(5, K)), 1)          # rounding -> ties
    vals = rng.normal(size=(5, K))
    for n in (1, 2, 4, 8):
        ex = B.exact_expectation(m3, vals, n)
        for p in range(5):
            assert math.isclose(ex[p], _brute(m3[p], vals[p], n), rel_tol=1e-12, abs_tol=1e-12)
        sel = B.select_blocks(m3, n)
        for p in range(5):
            for b in range(K // n):
                blk = list(range(b * n, (b + 1) * n))
                assert sel[p, b] == max(blk, key=lambda k: (m3[p, k], -k))
        if n <= 4:                                       # K^n tuples: brute force only for small n
            pred = B.fn_prediction(m3, n)
            for p in range(5):
                brute = np.mean([max(m3[p, list(t)]) for t in itertools.product(range(K), repeat=n)])
                assert math.isclose(pred[p], brute, rel_tol=1e-9)
    assert math.isclose(sum(B.exact_weights(32, 4)), 1.0)
    ks = B.rank_ks(m3, B.select_blocks(m3, K), K)
    assert ks["mean_u"] == 1.0


def test_bon_analyse_shapes():
    rng = np.random.default_rng(2)
    K, prompts = 4, ["a", "b", "c"]
    per = []
    for m in ("base", "rl"):
        for p in prompts:
            for k in range(K):
                per.append({"model": m, "prompt_id": p, "k": k, "m3": rng.normal(), "clap": rng.normal(),
                            "kl_passt": rng.random(), "centroid_hz": 1000 + rng.random(), "rolloff85_hz": 1,
                            "hf_ratio": 0.1, "bw30_hz": 1, "rms": 0.1, "peak": 0.5})
    out = B.analyse(per, None, None, ["base", "rl"], prompts, K, (1, 2, 4), {"n": 200, "seed": 0, "fad_n": 10})
    assert set(out["models"]["base"]) == {"1", "2", "4"}
    assert set(out["rl_vs_bon"]["rl"]) == {"1", "2", "4"}
    e1 = out["models"]["base"]["1"]
    assert math.isclose(e1["metrics"]["m3"]["mean"], e1["exact"]["m3"]["mean"])   # N=1: every clip once


# ---------------------------------------------------------------------------------------------------- scoring
def test_paired_and_diversity():
    a = [{"prompt_id": "p", "k": 0, "m": 2.0}, {"prompt_id": "q", "k": 0, "m": 1.0}, {"prompt_id": "r", "k": 0, "m": ""}]
    b = [{"prompt_id": "p", "k": 0, "m": 1.0}, {"prompt_id": "q", "k": 0, "m": 3.0}]
    out = S.paired(a, b, "m", n_boot=200, seed=0)
    assert out["n_pairs"] == 2 and math.isclose(out["mean_diff"], -0.5) and out["share_positive"] == 0.5
    e = np.array([[1, 0], [1, 0], [0, 1], [1, 0]], float)
    d = S.diversity(e, ["x", "x", "y", "y"])
    assert d["diversity_prompts"] == 2 and math.isclose(d["diversity"], 0.5)


def test_score_set_with_stub_extractors(tmp_path, policy_cfg, monkeypatch):
    import eval as E
    monkeypatch.setattr(E, "_dispatch", X.stub_dispatch)
    cfg0, pol = policy_cfg
    cfg = C.with_root(cfg0, tmp_path)
    paths = DV.dev_paths(cfg, n=3)
    X.synthetic_dev(cfg, paths, 3)
    dev = DV.load_dev(paths)
    refs = DV.ensure_refs(cfg, paths, dev, log=lambda *_: None)
    assert refs["vggish"].shape == (3, 10, 128) and len(refs["m3"]) == 3
    items = [{"model": "base", "prompt_id": r["sample_id"], "caption": r["gen_prompt"], "k": k, "cfg_scale": c,
              "steps": 3} for r in dev for c in (1.0, 7.0) for k in (0, 1)]
    out = tmp_path / "ext" / "XS"
    man = G.gen_set(cfg, items, out, policy=pol, log=lambda *_: None)
    sets = S.score_set(cfg, man, out, refs=refs, embeddings=True, log=lambda *_: None)
    per = C.read_csv(out / "per_clip.csv")
    assert list(per[0])[:16] == ["prompt_id", "k", "model", "cfg_scale", "steps", "m3", "clap", "kl_passt",
                                 "centroid_hz", "rolloff85_hz", "hf_ratio", "bw30_hz", "peak", "rms", "silent",
                                 "gen_seconds"]
    assert "fad" not in per[0]
    assert set(sets) == {"base|cfg1|s3", "base|cfg7|s3"}
    for g in sets.values():
        assert {"n", "means", "ci95", "fad", "fad_ci95"} <= set(g) and g["n"] == 6 and g["diversity_prompts"] == 3
    z = np.load(out / "embeddings.npz")
    assert {"keys", "clap_audio", "vggish_mean", "passt_probs"} <= set(z.files) and len(z["keys"]) == 12
    assert np.allclose(z["passt_probs"].sum(1), 1, atol=1e-5)
    # cached M3: a second scoring reuses every score
    calls = []
    import reward as RW
    real = RW.MockReward.score
    monkeypatch.setattr(RW.MockReward, "score", lambda self, *a, **k: calls.append(1) or real(self, *a, **k))
    S.score_set(cfg, man, out, refs=refs, log=lambda *_: None)
    assert not calls
    assert not (tmp_path / "eval").exists()                     # eval caches stay inside the ext folders


# ---------------------------------------------------------------------------------------------------- dev set
def test_devset_candidates_and_selection():
    cfg = C.load_config(root=Path("."))
    d = cfg["data"]
    excl = next(iter(d["excluded_pools"]))
    rows = []
    for i in range(12):
        rows.append({"ytid": f"y{i}", "pool": "" if i % 2 else "pilot_train",
                     "caption": f"A calm solo piano melody number {i}.", "aspect_list": "['piano', 'instrumental']",
                     "start_s": "0", "end_s": "10", "pool_rank": i, "example_id": f"e{i}"})
    rows.append({"ytid": "y3", "pool": excl, "caption": "x", "aspect_list": "[]", "start_s": "0", "end_s": "10",
                 "pool_rank": 0, "example_id": "z"})
    rows.append({"ytid": "h1", "pool": d["test_pools"][0], "caption": "x", "aspect_list": "[]", "start_s": "0",
                 "end_s": "10", "pool_rank": 0, "example_id": "h"})
    cand, st = DV.candidates(rows, d, forbid_ytids={"y5"})
    ids = [r["ytid"] for r in cand]
    assert "y5" not in ids and "y3" not in ids and "h1" not in ids and len(ids) == 10
    assert ids == sorted(ids, key=lambda y: (C.seed_for("expr4x_dev", y), y))
    assert st["rej_expr4_split_ytid"] == 1 and st["rej_excluded_pool_ytid"] == 1
    feats = {r["ytid"]: {"decodable": True, "audio_ok": True, "pcm_sha256": r["ytid"], "vocal_ratio": 0.05,
                         "vocal_ratio_window_max": 0.1} for r in cand}
    feats[ids[0]]["vocal_ratio"] = 0.5                         # vocal -> rejected
    ok_ids = [y for y in ids[1:] if y != "y7"]
    first, dup = ok_ids[0], ok_ids[1]
    feats[dup]["pcm_sha256"] = first                           # same decoded audio as an accepted clip -> rejected
    t = np.arange(441000) / 44100

    def clip(r):
        x = (0.2 * np.sin(2 * np.pi * (100 + 150 * int(r["ytid"][1:])) * t)).astype(np.float32)
        return np.stack([x, x])
    sel, st, _ = DV.select(cand, d, 3, {DV_norm("A calm solo piano melody number 7.")}, lambda r: feats[r["ytid"]], clip)
    got = [r["ytid"] for r, _, _ in sel]
    assert ids[0] not in got and dup not in got and first in got and "y7" not in got and len(got) == 3
    assert st["rej_vocal_stem"] == 1 and st["rej_dup_audio"] == 1
    sel, st, _ = DV.select(cand, d, 100, set(), lambda r: feats[r["ytid"]], clip)
    assert st["accepted"] == len(sel) < 100                     # shortfall: all used, nothing loosened


def DV_norm(c):
    import dataset as DS
    return DS.norm_caption(c)


def test_dev_lock_detects_changes(tmp_path):
    cfg = C.load_config(root=tmp_path)
    paths = DV.dev_paths(cfg, n=2)
    lock = X.synthetic_dev(cfg, paths, 2)
    assert lock["counts"]["dev"] == 2 and DV.verify_dev(paths)
    assert paths.dir == tmp_path / "ext" / "data" and paths.cache == tmp_path / "ext" / "cache"
    wav = next(paths.refs.glob("*.wav"))
    wav.write_bytes(wav.read_bytes()[:-2] + b"\x01\x02")
    with pytest.raises(RuntimeError, match="LOCK"):
        DV.verify_dev(paths)


def test_x00_verify_only_never_builds_and_smoke_derives(tmp_path, monkeypatch):
    import eval as E
    cfg = _cfg(tmp_path)
    paths = DV.dev_paths(cfg, n=3)

    def no_build(*a, **k):
        raise AssertionError("HTDemucs build must not run in verify-only mode")
    monkeypatch.setattr(DV, "build", no_build)
    monkeypatch.setattr(DV, "ensure_dev", no_build)
    monkeypatch.setattr(E, "_dispatch", X.stub_dispatch)
    monkeypatch.setattr(S, "boot_cfg", lambda c: {"n": 500, "seed": 20261216, "fad_n": 40})
    assert R.load_experiment("X00_devset")["build"] == "local_only"
    exp = {"n": 3, "build": "local_only"}
    with pytest.raises(FileNotFoundError, match="never runs HTDemucs"):
        DV.run(cfg, exp, tmp_path / "ext" / "X00_devset", print)
    lock = X.synthetic_dev(cfg, paths, 3)
    res = DV.run(cfg, exp, tmp_path / "ext" / "X00_devset", print)
    assert res["counts"] == res["expected"] and not res["failed"] and any("verify-only" in n for n in res["notes"])
    small = DV.derive_dev(cfg, paths, DV.dev_paths(cfg, tmp_path / "ext" / "XS_smoke" / "dev", n=2))
    assert small["counts"]["dev"] == 2 and small["derived_from"]["lock_sha256"] == DV.lock_sha(paths)
    assert small["htdemucs_sha256"] == lock["htdemucs_sha256"]
    rows = C.read_csv(paths.csv)
    other = paths.refs / Path(rows[2]["reference_path"]).name
    other.write_bytes(other.read_bytes()[:-2] + b"\x01\x02")       # tamper one reference
    with pytest.raises(RuntimeError, match="reference x_dev_002"):
        DV.run(cfg, exp, tmp_path / "ext" / "X00_devset", print)


# ---------------------------------------------------------------------------------------------------- uncertainty
def _tunejury_like():
    layers, d = [], 2048
    for h in (1024, 512, 256, 128):
        layers += [torch.nn.Linear(d, h), torch.nn.BatchNorm1d(h), torch.nn.ReLU(), torch.nn.Dropout(0.5)]
        d = h
    return torch.nn.Sequential(*layers, torch.nn.Linear(d, 1)).eval()


def test_mc_dropout_keeps_batchnorm_frozen():
    head = _tunejury_like()
    inv = U.inventory(head)
    assert inv["n_dropout"] == 4 and inv["n_batchnorm"] == 4 and inv["dropout_p"] == [0.5]
    bn = [m for m in head.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    before = [(m.running_mean.clone(), m.running_var.clone(), int(m.num_batches_tracked)) for m in bn]
    x = torch.randn(1, 2048)
    a = U.mc_passes(head, x, "clip", 6)
    b = U.mc_passes(head, x, "clip", 6)
    c = U.mc_passes(head, x, "other", 6)
    assert np.array_equal(a, b) and not np.array_equal(a, c) and a.std() > 0
    assert all(torch.equal(m.running_mean, r[0]) and torch.equal(m.running_var, r[1]) and int(m.num_batches_tracked) == r[2]
               for m, r in zip(bn, before))
    assert not any(m.training for m in head.modules())
    with torch.inference_mode():
        assert float(head(x)) == float(head(x))


def test_uncert_process_restartable(tmp_path):
    sc = U.SyntheticScorer()
    import soundfile as sf
    items = []
    for i in range(3):
        p = tmp_path / f"c{i}.wav"
        sf.write(p, (np.random.default_rng(i).standard_normal((48000, 2)) * 0.1).astype(np.float32), 48000)
        items.append({"key": f"k{i}", "group": "ref", "prompt_id": f"p{i}", "path": str(p), "sha256": C.sha256_file(p),
                      "text": "t"})
    out = tmp_path / "mc.csv"
    assert U.process(sc, sc.head, items, 4, out) == 3
    assert U.process(sc, sc.head, items, 4, out) == 0
    rows = C.read_csv(out)
    assert all(float(r["replay_max_abs_diff"]) <= 1e-6 and len(r["passes"].split(";")) == 4 for r in rows)
    cal = U.calibration([dict(r, group="pool:base", prompt_id="p") for r in rows])
    assert cal["pool"]["n"] == 3 and "PROVISIONAL" in cal["status"]


# ---------------------------------------------------------------------------------------------------- CPU dry run
def test_run_ext_smoke_dry_run_on_cpu(tmp_path, monkeypatch):
    """`python3 ext/run_ext.py --exp XS_smoke --mock-rm --limit-prompts 2` with the mock DiT, stub extractors and a
    synthetic 2-prompt dev set (the real one needs HTDemucs + MusicCaps); twice (second = idempotent)."""
    import eval as E
    root = tmp_path / "root"
    root.mkdir()
    cfg = C.load_config(root=root)
    pol = X.cfg_policy(cfg)
    for m in ("ddpo", "diffusion_nft"):
        X.fake_checkpoint(cfg, pol, m, 200)
    monkeypatch.setattr(E, "_dispatch", X.stub_dispatch)
    monkeypatch.setattr(S, "boot_cfg", lambda c: {"n": 500, "seed": 20261216, "fad_n": 40})
    monkeypatch.setattr(G, "_policy", lambda c: pol)
    monkeypatch.setattr(DV, "ensure_dev", lambda c, paths, log=print: DV.verify_dev(paths) if paths.lock.is_file()
                        else X.synthetic_dev(c, paths, paths.n))
    before = {p for p in root.rglob("*")}
    rc = R.main(["--exp", "XS_smoke", "--root", str(root), "--mock-rm", "--limit-prompts", "2"])
    st = C.read_json(root / "ext" / "XS_smoke" / "STATUS.json")
    assert rc == 0, (st.get("failed"), st.get("error"), st.get("counts"), st.get("expected"))
    assert st["state"] == "PASS" and st["mock_rm"] and st["limited"]
    assert st["counts"]["gen.clips"] == 3 * 2 * 2 + 2 and st["counts"]["probe.probe_clips"] == 2 * 2 * 3
    new = {p for p in root.rglob("*")} - before
    assert new and all(p.relative_to(root).parts[0] == "ext" for p in new)
    chk = C.read_json(root / "ext" / "XS_smoke" / "gen" / "checks.json")
    assert chk["formal_identity"][0]["identical"] and all(x["max_abs_diff"] > 0 for x in chk["cfg_differs"])
    rc = R.main(["--exp", "XS_smoke", "--root", str(root), "--mock-rm", "--limit-prompts", "2"])
    st2 = C.read_json(root / "ext" / "XS_smoke" / "STATUS.json")
    assert rc == 0 and st2.get("idempotent") and st2["counts"] == st["counts"]
    assert os.path.isfile(root / "ext" / "XS_smoke" / "uncert" / "mc.csv")


def test_collect_benchmark_publish_and_checkpoint_manifest(tmp_path):
    root = tmp_path / "root"
    yt, cap = "AbCdEfGhIjK", "A secret caption about a lonely violin."
    C.write_csv(root / "data" / "test.csv", [{"ytid": yt, "caption": cap}], ["ytid", "caption"])
    x = root / "ext" / "X01_cfg_1v7"
    C.write_json(x / "STATUS.json", {"state": "PASS", "elapsed_s": 3600, "notes": [f"clip of {yt} at {root}/x.wav",
                                                                                 "/data/someone/expr4"]})
    C.write_json(x / "set_metrics.json", {"main|base|cfg7|s50": {"n": 100, "means": {"clap": 0.3, "m3": 0.1,
                                                                                      "kl_passt": 1.2}, "fad": 5.0}})
    (root / "ext" / "X02_cfg_grid").mkdir(parents=True)
    C.write_json(root / "ext" / "X02_cfg_grid" / "STATUS.json", {"state": "FAIL", "failed": ["error"]})
    rep = root / "ext" / "R01_seed43" / "runs" / "ddpo"
    C.write_csv(rep / "training_log.csv", [{"round": 0, "reward_mean": 0.1, "caption": cap}],
                ["round", "reward_mean", "caption"])
    (rep / "checkpoints" / "round_000").mkdir(parents=True)
    (rep / "checkpoints" / "round_000" / "state.pt").write_bytes(b"abc")
    assert R.main(["--exp", "X99a_collect", "--root", str(root)]) == 0
    out = root / "ext" / "X99a_collect"
    st = json.loads((out / "STATUS.json").read_text())
    assert st["state"] == "PASS" and any("X02_cfg_grid" in n for n in st["notes"])
    bench = C.read_csv(out / "EXPR4_EXTENSION_BENCHMARK.csv")
    assert list(bench[0]) == CL.COLS
    row = next(r for r in bench if r["Experiment"] == "X01_cfg_1v7")
    assert row["Infer CFG"] == "7" and row["Method"] == "base" and float(row["FAD"]) == 5.0 and row["GPU-h"] == "1.0"
    assert next(r for r in bench if r["Experiment"] == "X02_cfg_grid")["Status"] == "FAIL"
    man = C.read_csv(out / "CHECKPOINT_MANIFEST.csv")
    assert len(man) == 1 and man[0]["path"].startswith("$EXPR4_ROOT/ext/R01_seed43/") and man[0]["bytes"] == "3"
    pub = list((out / "publish").rglob("*"))
    assert any(f.name == "training_log_ddpo.csv" for f in pub) and not any(f.suffix in (".wav", ".pt") for f in pub)
    for f in pub:
        if f.is_file():
            t = f.read_text(encoding="utf-8")
            assert yt not in t and cap not in t and str(root) not in t and "/data/someone" not in t, f
    assert "caption" not in (out / "publish" / "R01_seed43" / "training_log_ddpo.csv").read_text()
    assert R.main(["--exp", "X99a_collect", "--root", str(root)]) == 0          # never idempotent: re-collects
    assert not json.loads((out / "STATUS.json").read_text()).get("idempotent")
