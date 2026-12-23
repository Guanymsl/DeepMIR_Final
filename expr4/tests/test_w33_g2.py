"""Wave 33, G2 part: conditions, latents, S0-S6 item, evaluation item, E1 decision (CPU fakes; no real model)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

import common as C
import trainer_fakes as F


pytestmark = pytest.mark.skipif(not F.setup(), reason="GCCA code (gcca_experiment) not found")
import test_ext_infer_fakes as X  # noqa: E402
import w33_fakes as K  # noqa: E402
from ext import devset as DV  # noqa: E402
from ext import gen as G  # noqa: E402
from ext import lora_gate as LG  # noqa: E402
from ext import run_ext as R  # noqa: E402
from ext import w33 as W  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
STRONG = 1.0
QUIET = lambda *_: None                                                                                 # noqa: E731


def _cfg(root, **run):
    cfg = C.load_config(root=root)
    cfg["eval"]["bootstrap"].update(n=200, fad_n=20)
    cfg["ext_run"] = {"mock_rm": True, "limit_prompts": None, "limit_rounds": None, "limited": False, **run}
    return cfg


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("w33")
    cfg = _cfg(root)
    pol = K.kv_policy(cfg)
    X.fake_checkpoint(cfg, pol, "diffusion_nft", 200, scale=0.3)
    paths = DV.dev_paths(cfg, n=2)
    X.synthetic_dev(cfg, paths, 2)
    return cfg, pol, paths, G.resolve_model(cfg, "nft_u200", pol)["state"]


def _latent(pol, state, seed=3):
    pol.generate("calm piano", seed, state)
    return pol.last_clean.clone()


def _at50(pol):
    return G.sampler(pol, 1.0, 50)


def test_reference_copy_is_byte_identical():
    assert hashlib.sha256((HERE / "ext/lora_gate.py").read_bytes()).hexdigest() == W.REFERENCE_SHA256


def test_condition_names_and_steps():
    want = {"base": (None, 1.0, 0), "none": ("none", 1.0, 0), "full": ("full", 1.0, 50), "low04": ("low04", 1.0, 20),
            "low06": ("low06", 1.0, 30), "low08": ("low08", 1.0, 40), "high06": ("high06", 1.0, 20),
            "scale025": ("full", 0.25, 50), "scale050": ("full", 0.5, 50), "scale075": ("full", 0.75, 50)}
    for n, (g, s, on) in want.items():
        c = W.parse_condition(n)
        assert (c["gate"], c["scale"], c["on_steps"]) == (g, s, on)
    assert min(LG.gate_steps("low06", 50)) == 20 and max(LG.gate_steps("high06", 50)) == 19
    for bad in ("scale000", "scale100", "lowish", "scale5"):
        with pytest.raises(Exception):
            W.parse_condition(bad)


def test_scaled_state_only_touches_B_and_refuses_other_tensors(world):
    st = world[3]
    before = {k: v.clone() for k, v in st.items()}
    s = W.scaled_state(st, 0.5)
    for k in st:
        assert torch.equal(st[k], before[k])
        assert torch.equal(s[k], st[k] * 0.5 if "lora_B" in k else st[k])
    with pytest.raises(RuntimeError):
        W.scaled_state({**st, "decoder.norm.weight": torch.ones(2)}, 0.5)
    with pytest.raises(RuntimeError):
        W.scaled_state({k: v for k, v in st.items() if "lora_A" in k}, 0.5)


def test_full_none_and_the_cache_trap(world):
    _, pol, _, st = world
    base = {k: (torch.zeros_like(v) if "lora_B" in k else v) for k, v in st.items()}
    with _at50(pol):
        plain, zero = _latent(pol, st), _latent(pol, base)
        got = {}
        for name, refresh in (("full", "always"), ("none", "always"), ("low06", "always"), ("low06", "flip"),
                              ("low06", "never"), ("high06", "always"), ("high06", "flip"), ("high06", "never")):
            with W.condition(pol, name, refresh=refresh):
                got[name, refresh] = _latent(pol, st)
        assert torch.equal(got["full", "always"], plain) and torch.equal(got["none", "always"], zero)
        assert not torch.equal(plain, zero)
        for g in ("low06", "high06"):
            assert torch.equal(got[g, "always"], got[g, "flip"])
            assert not torch.equal(got[g, "always"], got[g, "never"])       # the K/V trap is visible in this fake
            assert not torch.equal(got[g, "always"], plain) and not torch.equal(got[g, "always"], zero)
        assert torch.equal(_latent(pol, st), plain)                          # stock path back after the conditions


def test_gated_steps_match_a_hand_written_sampler(world):
    """x_{k+1} = x_k + dt * velocity(x_k) without any cache, adapters on exactly at the gated steps."""
    _, pol, _, st = world
    with _at50(pol):
        for name, on in (("low06", range(20, 50)), ("high06", range(0, 20))):
            with W.condition(pol, name):
                got = _latent(pol, st)
            cond = pol._cond("calm piano")
            x = torch.randn(1, pol.T, 64, generator=torch.Generator().manual_seed(3))
            with torch.no_grad(), pol.use_state(st):
                for k in range(50):
                    from transformers.cache_utils import DynamicCache, EncoderDecoderCache
                    for m in pol.lora_toggles():
                        m.enable_adapters(k in on)
                    tt = torch.full((1,), pol.ts[k], dtype=torch.bfloat16)
                    v = pol.model.decoder(x, tt, tt, cond["attn"], cond["enc"], cond["enc_m"], cond["ctx"], False,
                                          EncoderDecoderCache(DynamicCache(), DynamicCache()))[0]
                    x = x + (pol.ts[k + 1] - pol.ts[k]) * v
                for m in pol.lora_toggles():
                    m.enable_adapters(True)
            assert torch.allclose(got, x, atol=1e-6), name


def test_scale_restores_state_and_equals_hand_scaled(world):
    _, pol, _, st = world
    sha = pol.lora_sha256()
    with _at50(pol):
        with W.condition(pol, "scale050"):
            a = _latent(pol, st)
        assert pol.lora_sha256() == sha
        half = {k: (v * 0.5 if "lora_B" in k else v) for k, v in st.items()}
        assert torch.equal(a, _latent(pol, half)) and not torch.equal(a, _latent(pol, st))


def test_scaling_the_live_parameters_has_no_effect_and_is_noticed(world, monkeypatch):
    """generate() loads the state it is given: the scale must sit in that state, and a lost scale must raise."""
    _, pol, _, st = world
    with _at50(pol):
        full = _latent(pol, st)
        with pol.use_state(W.scaled_state(st, 0.5)):
            assert torch.equal(_latent(pol, st), full)                            # live scaling is overwritten
        recs = []
        with W.condition(pol, "scale050", sink=lambda s, r: recs.append(r)):
            _latent(pol, st)
        assert recs[0]["lora_state_sha256"] == f"lora:{pol.lora_sha256(W.scaled_state(st, 0.5))}"
        real = pol.assign
        monkeypatch.setattr(pol, "assign", lambda state: real(st))                # a policy that loads something else
        with W.condition(pol, "scale050"), pytest.raises(RuntimeError, match="live LoRA parameter"):
            _latent(pol, st)
        monkeypatch.undo()
    named = pol.lora_named
    monkeypatch.setattr(pol, "lora_named", named + [("condition_encoder.layers.0.self_attn.q_proj.lora_A.default.weight", named[0][1])])
    with pytest.raises(RuntimeError, match="not in the decoder"):
        with W.condition(pol, "full"):
            pass


def test_condition_restores_after_an_error_and_refuses_nesting(world):
    _, pol, _, st = world
    stock = type(pol).generate
    with pytest.raises(ZeroDivisionError):
        with W.condition(pol, "low06"):
            1 / 0
    assert "generate" not in vars(pol) and type(pol).generate is stock
    assert all(m.on for m in pol.lora_toggles()) and not pol.model.decoder._forward_pre_hooks
    with W.condition(pol, "low06"):
        with pytest.raises(RuntimeError):
            with W.condition(pol, "low04"):
                pass
    # a sampler with another number of steps is refused (24 calls instead of 50)
    with pytest.raises(Exception):
        with G.sampler(pol, 1.0, 24), W.condition(pol, "low06"):
            pol.generate("calm piano", 3, st)


def test_lora_name_rule():
    ok = ["decoder.layers.0.self_attn.q_proj.lora_A.default.weight", "decoder.base_model.model.layers.11.cross_attn.o_proj.lora_B.default.weight",
          "decoder.layers.3.cross_attn.k_proj.lora_A"]
    bad = ["decoder.proj_in.lora_A.default.weight", "encoder.layers.0.self_attn.q_proj.lora_A", "decoder.layers.0.mlp.fc.lora_B",
           "condition_encoder.decoder.layers.0.self_attn.q_proj.lora_A"]
    assert all(W.LORA_NAME.search(n) for n in ok) and not any(W.LORA_NAME.search(n) for n in bad)


def test_checks_item_passes_on_the_fake_and_counts(world, tmp_path):
    cfg = _cfg(tmp_path / "root")                       # a stronger fake LoRA: S7 (iii) asks for a 1 % difference in the audio
    pol = K.kv_policy(cfg)
    X.fake_checkpoint(cfg, pol, "diffusion_nft", 200, scale=STRONG)
    paths = world[2]
    out = tmp_path / "chk"
    out.mkdir()
    r = W.run_checks(cfg, {"checkpoint": "nft_u200", "prompts": 2, "_dev_paths": paths}, out, QUIET, policy=pol)
    s = C.read_json(out / "s_checks.json")
    assert r["failed"] == [] and r["counts"] == r["expected"], (r["failed"], s["results"])
    assert s["results"]["S0"]["max_abs_diff"] == 0 and s["results"]["S6"]["unhooked_reference"] < 0.01
    assert r["counts"] == {"clips": 32} and len(s["results"]["S7"]["applied_state_sha256"]) == 3
    s7 = s["results"]["S7"]
    assert s7["lambda0_vs_base"] == [0, 0] == s7["lambda1_vs_full"] and s7["same_tolerance"] == 1e-3          # S0 is exactly 0 here
    assert set(s7["pairs"]) == {"scale025|scale050", "scale025|scale075", "scale025|full", "scale050|scale075", "scale050|full",
                                "scale075|full"} and s7["different_prompts_needed"] == 2
    assert {n: round(f["lora_B_norm_ratio"], 6) for n, f in s7["states"].items()} == {"scale025": .25, "scale050": .5, "scale075": .75}
    assert s["facts"]["attention"]["self_with_cache"] == 0
    assert s["facts"]["cross_attention_warm_cache_calls"]["seen"] == s["facts"]["cross_attention_warm_cache_calls"]["if_reused_after_the_first_step"]
    assert all(v["stale_cache_vs_always_first_prompt"] >= 0 for v in s["results"]["S5"].values())


def test_scale_facts_notice_a_wrong_state():
    st = {"decoder.layers.0.self_attn.q_proj.lora_A.x": torch.ones(2, 3), "decoder.layers.0.self_attn.q_proj.lora_B.x": torch.full((3, 2), 2.0),
          "decoder.layers.1.self_attn.q_proj.lora_B.x": torch.full((3, 2), -1.0)}
    f = W.scale_facts(st, W.scaled_state(st, 0.25), 0.25)
    assert f["lora_A_identical"] and abs(f["lora_B_norm_ratio"] / 0.25 - 1) < 1e-12
    both = {n: v * 0.25 for n, v in st.items()}                                     # A scaled as well
    assert not W.scale_facts(st, both, 0.25)["lora_A_identical"]
    one = dict(W.scaled_state(st, 0.25), **{"decoder.layers.1.self_attn.q_proj.lora_B.x": torch.full((3, 2), -1.0)})     # one B forgotten
    assert abs(W.scale_facts(st, one, 0.25)["lora_B_norm_ratio"] / 0.25 - 1) > 1e-2


def _s7(**change):
    ok = {"lambda0_vs_base": [0.0] * 10, "lambda1_vs_full": [0.0] * 10, "same_tolerance": 1e-3, "different_from": 1e-2,
          "different_prompts_needed": 9, "pairs": {f"p{i}": [0.5] * 10 for i in range(6)},
          "states": {n: {"lambda": x, "lora_A_identical": True, "lora_B_norm_ratio": x}
                     for n, x in (("scale025", .25), ("scale050", .5), ("scale075", .75))}}
    return {**ok, **change}


@pytest.mark.parametrize("change, fails", [
    ({}, None),
    ({"lambda0_vs_base": [0.0] * 9 + [1e-3]}, None),                                                     # on the limit
    ({"lambda0_vs_base": [0.0] * 9 + [1.01e-3]}, "S7_lambda0_equals_base"),                              # one clip outside
    ({"lambda0_vs_base": [0.0] * 9 + [float("nan")]}, "S7_lambda0_equals_base"),
    ({"lambda1_vs_full": [0.0] * 9 + [1e-3]}, None),
    ({"lambda1_vs_full": [1.01e-3] + [0.0] * 9}, "S7_lambda1_equals_full"),
    ({"lambda1_vs_full": [1.9e-2] * 10, "same_tolerance": 2e-2}, None),                                  # tolerance from S0
    ({"pairs": {**{f"p{i}": [0.5] * 10 for i in range(5)}, "p5": [1e-2] * 9 + [0.0]}}, None),            # 9 of 10
    ({"pairs": {**{f"p{i}": [0.5] * 10 for i in range(5)}, "p5": [1e-2] * 8 + [0.0099] * 2}}, "S7_scales_differ"),      # 8 of 10
    ({"pairs": {f"p{i}": [0.5] * 10 for i in range(5)}}, "S7_scales_differ"),                            # a pair is missing
])
def test_s7_limits(change, fails):
    v = W.s7_verdicts(_s7(**change))
    assert [n for n, ok in v.items() if not ok] == ([fails] if fails else [])


@pytest.mark.parametrize("ratio, same_a, ok", [(0.25 * (1 + 0.9e-5), True, True), (0.25 * (1 + 1.1e-5), True, False),
                                               (0.25 * (1 - 1.1e-5), True, False), (0.25, False, False)])
def test_s7_state_limits(ratio, same_a, ok):
    s = _s7()
    s["states"]["scale025"].update(lora_B_norm_ratio=ratio, lora_A_identical=same_a)
    assert W.s7_verdicts(s)["S7_scaled_states"] is ok


def test_checks_item_refuses_audio_that_is_not_finite(world, tmp_path):
    cfg = _cfg(tmp_path / "root")
    pol = K.kv_policy(cfg)
    X.fake_checkpoint(cfg, pol, "diffusion_nft", 200, scale=3.0)                    # the fake model overflows
    out = tmp_path / "chk"
    out.mkdir()
    with pytest.raises(RuntimeError, match="not finite"):
        W.run_checks(cfg, {"checkpoint": "nft_u200", "prompts": 1, "_dev_paths": world[2]}, out, QUIET, policy=pol)


def test_checks_item_fails_when_the_scaling_is_lost(world, tmp_path, monkeypatch):
    """S7 (iii) and (iv): the three scale conditions silently equal to full (the failure the spec names) must not PASS."""
    cfg, pol, paths, _ = world
    real = W.scaled_state
    monkeypatch.setattr(W, "scaled_state", lambda s, k: real(s, k if k in (0.0, 1.0) else 1.0))
    out = tmp_path / "chk"
    out.mkdir()
    r = W.run_checks(cfg, {"checkpoint": "nft_u200", "prompts": 1, "_dev_paths": paths}, out, QUIET, policy=pol)
    assert {"S7_scales_differ", "S7_scaled_states", "S7_state_sha"} <= set(r["failed"]) and "S7_lambda1_equals_full" not in r["failed"]


def test_checks_item_fails_without_refresh(world, tmp_path, monkeypatch):
    """If the gate did not refresh the cache, S5 / S6 must notice."""
    cfg, pol, paths, _ = world
    real = LG.LoraGate

    class Broken(real):
        def _hook(self, *a, **k):
            self.refresh = "never"
            return real._hook(self, *a, **k)
    if not hasattr(real, "_hook"):
        pytest.fail("LoraGate._hook renamed: update this test")
    monkeypatch.setattr(W.LG, "LoraGate", Broken)
    monkeypatch.setattr(W, "gate_record", lambda g, ts: {"gate_calls": 50, "on_calls": len(g.on), "cache_refreshes":
                                                         50 if g.refresh == "always" else 1, "t_on_max": 0, "t_on_min": 0, "t_dev_max": 0.0})
    out = tmp_path / "chk"
    out.mkdir()
    r = W.run_checks(cfg, {"checkpoint": "nft_u200", "prompts": 1, "_dev_paths": paths}, out, QUIET, policy=pol)
    assert any(f.startswith("S6_") for f in r["failed"]), r["failed"]


def test_wrong_card_is_refused_before_generation(world, tmp_path):
    cfg, pol, paths, _ = world
    for fn, exp in ((W.run_checks, {"checkpoint": "nft_u200"}), (W.run_eval, {"arms": [{"name": "base", "checkpoint": "nft_u200", "condition": "base"}]})):
        with pytest.raises(RuntimeError, match="5070"):
            fn(cfg, {**exp, "gpu_contains": "5070", "_dev_paths": paths}, tmp_path, QUIET, policy=pol)
    assert not (tmp_path / "gen").exists()


ARMS = [{"name": n, "checkpoint": "nft_u200", "condition": n} for n in ("base", "full", "low06", "scale050")]


@pytest.fixture(scope="module")
def evaluated(world):
    import eval as E
    mp = pytest.MonkeyPatch()
    mp.setattr(E, "_dispatch", X.stub_dispatch)
    cfg, pol, paths, _ = world
    out = C.path(cfg, "ext", "W33_T")
    out.mkdir(parents=True)
    exp = {"arms": ARMS, "_dev_paths": paths, "expected": {"clips": 8}}
    r = W.run_eval(cfg, exp, out, QUIET, policy=pol)
    yield cfg, pol, paths, out, exp, r
    mp.undo()


def test_eval_item_outputs(evaluated):
    cfg, pol, paths, out, exp, r = evaluated
    assert r["failed"] == [] and r["counts"] == {"clips": 8, "scored": 8} == r["expected"]
    per = C.read_csv(out / "per_clip.csv")
    on, shas = {"base": 0, "full": 50, "low06": 30, "scale050": 50}, []
    for a in on:
        d = out / "evd" / a
        man = C.read_csv(d / "manifest.csv")
        assert [int(m["on_calls"]) for m in man] == [on[a]] * 2 and {m["condition"] for m in man} == {a}
        assert [int(m["cache_refreshes"]) for m in man] == [0 if a == "base" else 50] * 2
        shas.append({m["lora_state_sha256"] for m in man})
        assert {float(m["lora_scale"]) for m in man} == {0.5 if a == "scale050" else 1.0}
        p = C.read_csv(d / "per_clip.csv")
        assert p == [x for x in per if x["block"] == a] and len(p) == 2
        f = np.load(d / "_features.npz")
        assert len(f["keys"]) == 2 and all(len(f[k]) == 2 for k in f.files)
        z = np.load(d / "latents.npz")
        assert z["latents"].dtype == np.float16 and z["latents"].shape[0] == 2 and len(set(z["keys"])) == 2
        assert a in C.read_json(d / "set_metrics.json")
    assert all(len(x) == 1 for x in shas) and shas[1] == shas[2] and len({x for v in shas for x in v}) == 3
    base, full = (C.read_csv(out / "evd" / a / "manifest.csv") for a in ("base", "full"))
    assert [m["seed"] for m in base] == [m["seed"] for m in full] and base[0]["sha256"] != full[0]["sha256"]
    for f in r["outputs"]:
        assert Path(f).is_file()


def test_full_arm_is_the_stock_evaluation(evaluated, tmp_path):
    cfg, pol, paths, out, *_ = evaluated
    dev = DV.load_dev(paths)
    items = [{"model": "nft_u200", "prompt_id": d["sample_id"], "caption": d["gen_prompt"], "k": 0, "cfg_scale": 1.0,
              "steps": 50, "block": "x"} for d in dev]
    man = G.gen_set(cfg, items, C.path(cfg, "ext", "W33_STOCK"), policy=pol, log=QUIET)
    assert [r["sha256"] for r in C.read_csv(man)] == [r["sha256"] for r in C.read_csv(out / "evd/full/manifest.csv")]


def test_eval_restart_reuses_clips_and_needs_the_records(evaluated, monkeypatch):
    cfg, pol, paths, out, exp, r = evaluated
    n = []
    real = type(pol).sample
    monkeypatch.setattr(type(pol), "sample", lambda self, *a, **k: n.append(1) or real(self, *a, **k))
    again = W.run_eval(cfg, exp, out, QUIET, policy=pol)
    assert not n and again["counts"] == r["counts"] and again["failed"] == []
    victim = next((out / "gen/low06/latents").glob("*.npz"))
    keep = victim.read_bytes()
    victim.unlink()
    try:
        with pytest.raises(RuntimeError, match="no latent"):
            W.run_eval(cfg, exp, out, QUIET, policy=pol)
    finally:
        victim.write_bytes(keep)


def test_s4_modes(evaluated):
    cfg, pol, paths, out, *_ = evaluated
    ref = {"file": "W33_T/per_clip.csv", "select": {"block": "full"}, "mode": "same_card"}
    ok = W.run_s4(cfg, {}, out, ref)
    assert ok["ok"] and ok["m3_mean_diff"] == 0 and ok["same_wav_sha"] == 2
    bad = W.run_s4(cfg, {}, out, {**ref, "select": {"block": "base"}})
    assert not bad["ok"] and bad["same_wav_sha"] == 0
    sign = {"file": "W33_T/per_clip.csv", "select": {"block": "full"}, "mode": "same_sign", "base_file": "W33_T/per_clip.csv",
            "base_select": {"block": "base"}}
    s = W.run_s4(cfg, {}, out, sign)
    assert s["ok"] and s["gain_here"] == s["gain_existing"]
    s = W.run_s4(cfg, {}, out, {**sign, "select": {"block": "base"}, "base_select": {"block": "full"}})
    assert not s["ok"]
    with pytest.raises(RuntimeError, match="two rows"):
        W.run_s4(cfg, {}, out, {**ref, "select": {}})


def test_latents_only_item(world, tmp_path):
    cfg, pol, paths, _ = world
    out = C.path(cfg, "ext", "W33_LAT")
    out.mkdir(parents=True)
    r = W.run_eval(cfg, {"arms": ARMS[:1], "_dev_paths": paths, "k": [1, 2], "score": False, "expected": {"clips": 4}}, out,
                   QUIET, policy=pol)
    assert r["failed"] == [] and r["counts"] == {"clips": 4} and not (out / "per_clip.csv").exists()


def test_arm_validation():
    for arms in ([{"name": "a", "checkpoint": "x", "condition": "nope"}], [{"name": "a b", "checkpoint": "x", "condition": "full"}],
                 [{"name": "a", "checkpoint": "x", "condition": "full"}] * 2, [{"name": "a", "checkpoint": "x", "condition": "full", "z": 1}],
                 [{"name": "a", "checkpoint": "base", "condition": "full"}]):
        with pytest.raises(Exception):
            W._arms({"arms": arms})


# ------------------------------------------------------------------------------------------------------ mapping table
def test_map_item(evaluated, tmp_path):
    cfg, _, _, src, _, _ = evaluated
    root = C.root(cfg)
    C.write_json(src / "STATUS.json", {"state": "PASS"})
    exp = {"id": "W33_G2_MAP", "items": {"ctl": "W33_T"}, "conditions": ["full", "low06", "scale050"]}
    r = W.run_map(cfg, exp, tmp_path, QUIET)
    m = C.read_json(tmp_path / "g2_map.json")["checkpoints"]["ctl"]
    assert r["failed"] == [] and r["counts"] == r["expected"] == {"folders": 4} and m["item"] == "W33_T"
    assert m["folders"] == {c: f"ext/W33_T/evd/{c}" for c in ("base", "full", "low06", "scale050")}
    for c, folder in m["folders"].items():
        assert set(m["sha256"][c]) == set(W.MAP_FILES)
        assert all(C.sha256_file(root / folder / f) == h for f, h in m["sha256"][c].items())
        assert {x["condition"] for x in C.read_csv(root / folder / "manifest.csv")} == {c}
    for more in (["full", "low06"], ["full", "low06", "scale050", "low08"]):                    # one too many / one missing
        assert W.run_map(cfg, {**exp, "conditions": more}, tmp_path, QUIET)["failed"] == ["ctl_conditions"]
    C.write_json(src / "STATUS.json", {"state": "FAIL"})
    assert W.run_map(cfg, exp, tmp_path, QUIET)["failed"] == ["ctl_item_FAIL"]
    (src / "STATUS.json").unlink()
    assert W.run_map(cfg, exp, tmp_path, QUIET)["failed"] == ["ctl_item_None"]
    f = src / "evd" / "full" / "latents.npz"
    f.rename(f.with_suffix(".gone"))
    try:
        r = W.run_map(cfg, exp, tmp_path, QUIET)
        assert "ctl_full_files" in r["failed"] and r["counts"] == {"folders": 3}
    finally:
        f.with_suffix(".gone").rename(f)


# ------------------------------------------------------------------------------------------------------ E1 decision
GO_SCRIPT = """import json, sys
m = json.load(open(sys.argv[1]))
ok = all(set(v["folders"]) >= {"base", "full", "low06"} for v in m.values()) and len(m) == 2
MODE = %r
if MODE == "crash":
    sys.exit(3)
if MODE != "silent":
    j = {"e1_go": {"go": ok, "no": False, "text": "true"}[MODE], "reason": "because"}
    open(sys.argv[2], "w").write(json.dumps(j))
"""


@pytest.mark.parametrize("mode,go", [("go", True), ("no", False), ("text", False), ("silent", False), ("crash", False)])
def test_e1_gate_item_runs_the_pinned_script_and_fails_closed(world, tmp_path, monkeypatch, mode, go):
    cfg = C.with_root(world[0], tmp_path)
    monkeypatch.setattr(W, "__file__", str(tmp_path / "code" / "ext" / "w33.py"))
    s = tmp_path / "code" / "ext" / "g2_analyze.py"
    s.parent.mkdir(parents=True)
    s.write_text(GO_SCRIPT % mode, encoding="utf-8")
    exp = {"id": "W33_E1_GATE", "items": {"a": "IA", "b": "IB"},
           "analysis": {"script": "ext/g2_analyze.py", "sha256": C.sha256_file(s), "args": ["{mapping}", "{out}"]}}
    for i in ("IA", "IB"):
        for a in ("base", "full", "low06"):
            C.write_csv(tmp_path / "ext" / i / "evd" / a / "manifest.csv", [{"prompt_id": "p", "condition": a}], ["prompt_id", "condition"])
        C.write_json(tmp_path / "ext" / i / "STATUS.json", {"state": "PASS"})
    out = tmp_path / "ext" / "GATE"
    out.mkdir()
    C.write_json(out / "e1_analysis.json", {"e1_go": True, "reason": "stale answer of an earlier attempt"})
    r = W.run_e1_gate(cfg, exp, out, QUIET)
    assert (r["failed"] == []) is go and r["counts"] == {"gate_pass": int(go)} and C.read_json(out / "e1_gate.json")["go"] is go
    if mode == "go":
        with pytest.raises(RuntimeError, match="pinned"):
            W.run_e1_gate(cfg, {**exp, "analysis": {**exp["analysis"], "sha256": "0" * 64}}, out, QUIET)
        C.write_json(tmp_path / "ext" / "IA" / "STATUS.json", {"state": "FAIL"})
        r = W.run_e1_gate(cfg, exp, out, QUIET)
        assert r["counts"] == {"gate_pass": 0} and not C.read_json(out / "e1_gate.json")["go"]


def test_registration_changes_no_existing_type():
    for t in ("w33_checks", "w33_eval", "w33_map", "w33_e1_gate"):
        assert t in R.HANDLERS and R.TRAINER_CODE[t] == ["ext/w33.py", "ext/lora_gate.py"]
    others = [f for t, fs in R.TRAINER_CODE.items() if not t.startswith("w33") for f in fs]
    assert not {"ext/w33.py", "ext/lora_gate.py"} & set(others + list(R.CODE_FILES))
