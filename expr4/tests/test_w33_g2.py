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


def _pin(cfg, pol):
    return {"nft_u200": G.resolve_model(cfg, "nft_u200", pol)["state_sha256"]}


def _check_exp(cfg, pol, paths, **kw):
    return {"checkpoint": "nft_u200", "checkpoint_sha256": _pin(cfg, pol), "prompts": 1, "_dev_paths": paths, **kw}


def _no_clips(monkeypatch, pol):
    def stop(*a, **k):
        raise AssertionError("a clip was generated")
    monkeypatch.setattr(type(pol), "sample", stop)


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
            "scale025": ("full", 0.25, 50), "scale050": ("full", 0.5, 50), "scale075": ("full", 0.75, 50), "scale0125": ("full", 0.125, 50)}
    for n, (g, s, on) in want.items():
        c = W.parse_condition(n)
        assert (c["gate"], c["scale"], c["on_steps"]) == (g, s, on)
    assert min(LG.gate_steps("low06", 50)) == 20 and max(LG.gate_steps("high06", 50)) == 19
    for bad in ("scale000", "scale0000", "scale100", "scale0", "scale05", "scale5", "scale1125", "scale0250", "scale01255", "scale0.5",
                "scale025 ", "Scale025", "lowish", "low02", "low4", "", "scale"):
        with pytest.raises(ValueError):
            W.parse_condition(bad)


def test_condition_names_above_one():
    """scale1_XXX = x 1.XXX, always three decimals; the older names keep their meaning and nothing can be read in two ways."""
    for n, s in (("scale1_347", 1.347), ("scale1_952", 1.952), ("scale1_146", 1.146), ("scale1_500", 1.5), ("scale1_001", 1.001)):
        c = W.parse_condition(n)
        assert (c["gate"], c["scale"], c["on_steps"]) == ("full", s, 50)
    for n, s in (("scale0742", 0.742), ("scale0512", 0.512), ("scale0873", 0.873)):
        assert W.parse_condition(n)["scale"] == s
    for bad in ("scale1_000", "scale1_5", "scale1_50", "scale1_3470", "scale1347", "scale1.347", "scale2_000", "scale0_742", "scale1_",
                "scale1_347 ", "scale1_347\n", "Scale1_347", "scale1_-47", "scale1_\u0663\u0664\u0667"):
        with pytest.raises(ValueError):
            W.parse_condition(bad)
    st = {"l.lora_A.weight": torch.randn(4, 8), "l.lora_B.weight": torch.randn(8, 4)}
    for s in (0.742, 0.512, 0.873, 1.347, 1.952, 1.146):                                          # factors that are not powers of two
        f = W.scale_facts(st, W.scaled_state(st, s), s)
        assert W.scale_ok(f) and abs(f["lora_B_norm_ratio"] - s) < 1e-5 and not W.scale_ok({**f, "lambda": s + 1e-3})


def test_expected_steps_are_literal_and_match_the_time_grid():
    """The table in w33.py is written by hand; here it is compared with the grid t = 1 - k / 50 and with the reference gate."""
    ks = {"none": [], "full": range(50), "low04": range(30, 50), "low06": range(20, 50), "low08": range(10, 50), "high06": range(20)}
    assert set(ks) == set(W.EXPECTED_ON)
    for g, on in ks.items():
        ts = [1 - k / 50 for k in on]
        n, hi, lo = W.EXPECTED_ON[g]
        assert n == len(ts) and (not ts or (abs(hi - max(ts)) < 1e-9 and abs(lo - min(ts)) < 1e-9)) and sorted(LG.gate_steps(g, 50)) == list(on)
    src = (HERE / "ext/w33.py").read_text(encoding="utf-8")
    assert "gate_steps" not in src[src.index("def gate_problems("):src.index("def assert_reference_gate(")]


def _rec(name, **kw):
    on, hi, lo = W.EXPECTED_ON[name]
    return {"gate_calls": 50, "on_calls": on, "cache_refreshes": 50, "t_on_max": hi if on else "", "t_on_min": lo if on else "", **kw}


def test_gate_problems_sees_one_step():
    for g in W.EXPECTED_ON:
        assert W.gate_problems(g, _rec(g)) == []
    assert W.gate_problems("scale0125", _rec("full")) == [] and W.gate_problems("low06", _rec("low06", cache_refreshes=1), 1) == []
    # k = 19 / 20: boundary moved by one step, or the window shifted with the same number of steps, or low and high swapped
    assert W.gate_problems("low06", _rec("low06", on_calls=31, t_on_max=0.62)) == ["on_calls", "t_on_max"]
    assert W.gate_problems("low06", _rec("low06", t_on_max=0.62, t_on_min=0.04)) == ["t_on_max", "t_on_min"]
    assert W.gate_problems("high06", _rec("high06", on_calls=21, t_on_min=0.60)) == ["on_calls", "t_on_min"]
    assert set(W.gate_problems("low06", _rec("high06"))) == {"on_calls", "t_on_max", "t_on_min"}
    assert W.gate_problems("full", _rec("full", cache_refreshes=1)) == ["cache_refreshes"]
    assert W.gate_problems("none", _rec("none", t_on_max=0.6)) == ["t_on_max"] and W.gate_problems("low04", _rec("low04", t_on_min="")) == ["t_on_min"]
    base = {"gate_calls": 0, "on_calls": 0, "cache_refreshes": 0, "t_on_max": "", "t_on_min": ""}
    assert W.gate_problems("base", base) == [] and W.gate_problems("base", _rec("full")) and W.gate_problems("full", base)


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
    r = W.run_checks(cfg, _check_exp(cfg, pol, paths, prompts=2, expected={"clips": 32}), out, QUIET, policy=pol)
    s = C.read_json(out / "s_checks.json")
    assert r["failed"] == [] and r["counts"] == r["expected"], (r["failed"], s["results"])
    s6 = s["results"]["S6"]
    assert s["results"]["S0"]["max_abs_diff"] == 0 and (s6["same_limit"], s6["different_limit"]) == (1e-4, 5e-3) and s6["steps"] == [20, 30]
    assert r["counts"] == {"clips": 32} and len(s["results"]["S7"]["applied_state_sha256"]) == 3
    s7 = s["results"]["S7"]
    assert s7["lambda0_vs_base"] == [0, 0] == s7["lambda1_vs_full"] and s7["same_tolerance"] == 1e-3          # S0 is exactly 0 here
    assert set(s7["pairs"]) == {"scale025|scale050", "scale025|scale075", "scale025|full", "scale050|scale075", "scale050|full",
                                "scale075|full"} and s7["different_prompts_needed"] == 2
    assert {n: round(f["lora_B_norm_ratio"], 6) for n, f in s7["states"].items()} == {"scale025": .25, "scale050": .5, "scale075": .75}
    assert s["facts"]["attention"]["self_with_cache"] == 0
    warm, n = s["facts"]["cross_attention_warm_cache_calls"], sum(k.endswith("cross_attn") for k, _ in pol.model.decoder.named_modules())
    assert n > 0 and warm["seen"] == n * 49 == warm["if_reused_after_the_first_step"]
    assert warm["gated"] == {g: {"cross": n * 50, "cross_warm": 0} for g in ("low06", "high06")}
    for n, v in s6["relative_rms"].items():
        for k, x in v.items():
            assert n.endswith("_never") or x["gap"] == 0, (n, k)                                 # the very same call, repeated
            assert n[:-9] in ("base", "full") or n.endswith("_never") or x["gap_wrong_state"] >= 5e-3, (n, k)
            assert x["context"] == {"device": "cpu", "autocast": False, "autocast_dtype": "bfloat16", "inference_mode": True,
                                    "thread": "service-generate"}
    # the LoRA product is fp32 in the sampler's thread and bf16 in velocity(): seen with the adapters on only, and fully explained
    assert all(1e-4 < x["velocity_gap"] < x["velocity_gap_wrong_state"] for x in s6["relative_rms"]["full_unhooked"].values())
    assert all(x["velocity_gap"] == 0 for g in ("base_unhooked", "high06") for x in s6["relative_rms"][g].values())
    assert s6["e1_condition"] == {"bf16_repeat_vs_velocity": 0, "limit": 1e-4, "ok": True} and r["notes"] == []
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


PAIRS = ["scale025|scale050", "scale025|scale075", "scale025|full", "scale050|scale075", "scale050|full", "scale075|full"]


def _s7(**change):
    ok = {"lambda0_vs_base": [0.0] * 10, "lambda1_vs_full": [0.0] * 10, "same_tolerance": 1e-3, "different_from": 1e-2,
          "different_prompts_needed": 9, "scales": ["scale025", "scale050", "scale075"], "pairs": {p: [0.5] * 10 for p in PAIRS},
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
    ({"lambda1_vs_full": [0.9e-2] * 10, "same_tolerance": 0.95e-2}, None),                               # tolerance from S0
    ({"lambda1_vs_full": [1.9e-2] * 10, "same_tolerance": 2e-2}, "S7_same_limit_below_different_limit"),    # "same" would mean "different"
    ({"same_tolerance": 1e-2}, "S7_same_limit_below_different_limit"),
    ({"pairs": {**{p: [0.5] * 10 for p in PAIRS}, PAIRS[5]: [1e-2] * 9 + [0.0]}}, None),            # 9 of 10
    ({"pairs": {**{p: [0.5] * 10 for p in PAIRS}, PAIRS[5]: [1e-2] * 8 + [0.0099] * 2}}, "S7_scales_differ"),      # 8 of 10
    ({"pairs": {p: [0.5] * 10 for p in PAIRS[:5]}}, "S7_scales_differ"),                            # a pair is missing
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
        W.run_checks(cfg, _check_exp(cfg, pol, world[2]), out, QUIET, policy=pol)


def test_checks_item_fails_when_the_scaling_is_lost(world, tmp_path, monkeypatch):
    """S7 (iii) and (iv): the three scale conditions silently equal to full (the failure the spec names) must not PASS."""
    cfg, pol, paths, _ = world
    real = W.scaled_state
    monkeypatch.setattr(W, "scaled_state", lambda s, k: real(s, k if k in (0.0, 1.0) else 1.0))
    out = tmp_path / "chk"
    out.mkdir()
    r = W.run_checks(cfg, _check_exp(cfg, pol, paths), out, QUIET, policy=pol)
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
    r = W.run_checks(cfg, _check_exp(cfg, pol, paths), out, QUIET, policy=pol)
    assert any(f.startswith("S6_") for f in r["failed"]), r["failed"]
    assert {"fact_low06_never_reuses_a_cache", "fact_high06_never_reuses_a_cache"} <= set(r["failed"])


def test_wrong_card_is_refused_before_generation(world, tmp_path):
    cfg, pol, paths, _ = world
    for fn, exp in ((W.run_checks, {"checkpoint": "nft_u200"}), (W.run_eval, {"arms": [{"name": "base", "checkpoint": "nft_u200", "condition": "base"}]})):
        with pytest.raises(RuntimeError, match="5070"):
            fn(cfg, {**exp, "gpu_contains": "5070", "_dev_paths": paths}, tmp_path, QUIET, policy=pol)
    assert not (tmp_path / "gen").exists()


ARMS = [{"name": n, "checkpoint": "nft_u200", "condition": n} for n in ("base", "full", "low06", "scale050", "scale0125")]
S7A = {"arm": "scale0125", "against": ["scale050", "full"], "prompts": 10, "limit": False, "record_vs": "base"}


@pytest.fixture(scope="module")
def evaluated(world):
    import eval as E
    mp = pytest.MonkeyPatch()
    mp.setattr(E, "_dispatch", X.stub_dispatch)
    cfg, pol, paths, _ = world
    out = C.path(cfg, "ext", "W33_T")
    out.mkdir(parents=True)
    exp = {"arms": ARMS, "_dev_paths": paths, "checkpoint_sha256": _pin(cfg, pol), "s7_audio": S7A, "expected": {"clips": 10}}
    r = W.run_eval(cfg, exp, out, QUIET, policy=pol)
    yield cfg, pol, paths, out, exp, r
    mp.undo()


def test_eval_item_outputs(evaluated):
    cfg, pol, paths, out, exp, r = evaluated
    assert r["failed"] == [] and r["counts"] == {"clips": 10, "scored": 10} == r["expected"]
    per = C.read_csv(out / "per_clip.csv")
    on, shas = {"base": 0, "full": 50, "low06": 30, "scale050": 50, "scale0125": 50}, []
    for a in on:
        d = out / "evd" / a
        man = C.read_csv(d / "manifest.csv")
        assert [int(m["on_calls"]) for m in man] == [on[a]] * 2 and {m["condition"] for m in man} == {a}
        assert [int(m["cache_refreshes"]) for m in man] == [0 if a == "base" else 50] * 2
        shas.append({m["lora_state_sha256"] for m in man})
        assert {float(m["lora_scale"]) for m in man} == {{"scale050": 0.5, "scale0125": 0.125}.get(a, 1.0)}
        assert {m["gate_code_sha256"] for m in man} == {W.code_identity()}
        p = C.read_csv(d / "per_clip.csv")
        assert p == [x for x in per if x["block"] == a] and len(p) == 2
        f = np.load(d / "_features.npz")
        assert len(f["keys"]) == 2 and all(len(f[k]) == 2 for k in f.files)
        z = np.load(d / "latents.npz")
        assert z["latents"].dtype == np.float16 and z["latents"].shape[0] == 2 and len(set(z["keys"])) == 2
        assert a in C.read_json(d / "set_metrics.json")
    assert all(len(x) == 1 for x in shas) and shas[1] == shas[2] and len({x for v in shas for x in v}) == 4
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


# ------------------------------------------------------------------------------------------------------ review fixes
def test_wrong_or_missing_checkpoint_sha_stops_before_the_first_clip(world, tmp_path, monkeypatch):
    cfg, pol, paths, _ = world
    pin = _pin(cfg, pol)
    _no_clips(monkeypatch, pol)
    arms = ARMS[:2]
    for bad, msg in (({"nft_u200": "0" * 64}, "the item expects"), ({}, "names no expected"), (None, "names no expected"),
                     ({"nft_u200": pin["nft_u200"][:12]}, "names no expected")):
        with pytest.raises(RuntimeError, match=msg):
            W.run_eval(cfg, {"arms": arms, "_dev_paths": paths, "checkpoint_sha256": bad}, tmp_path, QUIET, policy=pol)
        with pytest.raises(RuntimeError, match=msg):
            W.run_checks(cfg, _check_exp(cfg, pol, paths, checkpoint_sha256=bad), tmp_path, QUIET, policy=pol)
    with pytest.raises(ValueError, match="no arm uses"):
        W.run_eval(cfg, {"arms": arms, "_dev_paths": paths, "checkpoint_sha256": {**pin, "other": "0" * 64}}, tmp_path, QUIET, policy=pol)
    with pytest.raises(AssertionError, match="was generated"):                                   # the right pin gets as far as a clip
        W.run_eval(cfg, {"arms": arms, "_dev_paths": paths, "checkpoint_sha256": pin}, tmp_path, QUIET, policy=pol)


def test_changed_reference_gate_is_refused_at_run_time(world, tmp_path, monkeypatch):
    cfg, pol, paths, _ = world
    _no_clips(monkeypatch, pol)
    other = tmp_path / "lora_gate.py"
    other.write_bytes(Path(LG.__file__).read_bytes() + b"\n")
    monkeypatch.setattr(LG, "__file__", str(other))
    for fn, exp in ((W.run_checks, _check_exp(cfg, pol, paths)), (W.run_eval, {"arms": ARMS, "_dev_paths": paths})):
        with pytest.raises(RuntimeError, match="pinned reference"):
            fn(cfg, exp, tmp_path, QUIET, policy=pol)


def _files(out):
    return {p.relative_to(out).as_posix(): C.sha256_file(p) for p in out.rglob("*") if p.is_file()}


@pytest.mark.parametrize("old, new", [("low04", "high06"), ("scale025", "scale075")])
def test_clips_of_another_condition_are_neither_reused_nor_regenerated(world, tmp_path, monkeypatch, old, new):
    """gen_set alone would reuse them: same prompt, seed, checkpoint and wav."""
    cfg, pol, paths, _ = world
    out = C.path(cfg, "ext", f"W33_REUSE_{old}")
    out.mkdir(parents=True)
    exp = {"arms": [{"name": "a", "checkpoint": "nft_u200", "condition": old}], "_dev_paths": paths, "score": False,
           "checkpoint_sha256": _pin(cfg, pol)}
    assert W.run_eval(cfg, exp, out, QUIET, policy=pol)["failed"] == []
    before = _files(out)
    _no_clips(monkeypatch, pol)
    with pytest.raises(RuntimeError, match=f"made with condition '{old}'"):
        W.run_eval(cfg, {**exp, "arms": [{**exp["arms"][0], "condition": new}]}, out, QUIET, policy=pol)
    with monkeypatch.context() as m:
        m.setattr(W, "code_identity", lambda: "lora_gate.py:x w33.py:y")
        with pytest.raises(RuntimeError, match="made with gate_code_sha256"):
            W.run_eval(cfg, exp, out, QUIET, policy=pol)
    assert _files(out) == before
    p = next((out / "gen/a/latents").glob("*.npz"))                                                     # a record of the old format
    with np.load(p) as z:
        kept = {k: z[k] for k in z.files if k not in ("condition", W.CODE_FIELD)}
    np.savez(p, **kept)
    with pytest.raises(RuntimeError, match="made with condition None"):
        W.run_eval(cfg, exp, out, QUIET, policy=pol)


def test_killed_write_does_not_block_a_restart(evaluated):
    cfg, pol, paths, out, exp, r = evaluated
    lat = out / "gen/low06/latents"
    junk = lat / "x_k0.tmp.npz"
    junk.write_bytes(b"half a file")
    try:
        assert W.run_eval(cfg, exp, out, QUIET, policy=pol)["failed"] == []
    finally:
        junk.unlink()


def test_a_record_with_another_seed_is_refused(evaluated):
    cfg, pol, paths, out, exp, r = evaluated
    p = next((out / "gen/low06/latents").glob("*.npz"))
    keep = p.read_bytes()
    with np.load(p) as z:
        d = {k: z[k] for k in z.files}
    np.savez(p, **{**d, "seed": np.array(int(d["seed"]) + 1)})
    try:
        with pytest.raises(RuntimeError, match="seed"):
            W.run_eval(cfg, exp, out, QUIET, policy=pol)
    finally:
        p.write_bytes(keep)


def test_eval_fails_when_the_gate_steps_are_swapped(world, monkeypatch):
    """S3 must not ask the gate which steps it should have used."""
    cfg, pol, paths, _ = world
    real = LG.gate_steps
    monkeypatch.setattr(LG, "gate_steps", lambda name, steps: real({"low06": "high06", "high06": "low06"}.get(name, name), steps))
    arms = [a for a in ARMS if a["name"] in ("full", "low06")]
    out = C.path(cfg, "ext", "W33_SWAP")
    out.mkdir(parents=True)
    exp = {"arms": arms, "_dev_paths": paths, "score": False, "checkpoint_sha256": _pin(cfg, pol), "expected": {"clips": 4}}
    assert W.run_eval(cfg, exp, out, QUIET, policy=pol)["failed"] == ["S3_low06"]
    chk = out / "chk"
    chk.mkdir()
    assert "S3_steps_grid_and_refreshes" in W.run_checks(cfg, _check_exp(cfg, pol, paths), chk, QUIET, policy=pol)["failed"]


def test_eval_fails_on_a_wrong_number_of_clips_and_on_one_state_for_two_scales(world, monkeypatch):
    cfg, pol, paths, _ = world
    arms = [a for a in ARMS if a["name"] in ("full", "scale050")]
    out = C.path(cfg, "ext", "W33_COUNT")
    out.mkdir(parents=True)
    exp = {"arms": arms, "_dev_paths": paths, "score": False, "checkpoint_sha256": _pin(cfg, pol)}
    assert W.run_eval(cfg, {**exp, "expected": {"clips": 5}}, out, QUIET, policy=pol)["failed"] == ["design_matches_prereg"]
    assert W.run_eval(_cfg(C.root(cfg), limited=True), {**exp, "expected": {"clips": 5}}, out, QUIET, policy=pol)["failed"] == []
    real = W.read_latent

    def same_sha(p):
        z, seed, rec = real(p)
        return z, seed, {**rec, W.STATE_FIELD: "lora:one"}
    monkeypatch.setattr(W, "read_latent", same_sha)
    assert W.run_eval(cfg, {**exp, "expected": {"clips": 4}}, out, QUIET, policy=pol)["failed"] == ["S7_applied_states"]


def test_wrong_scaled_state_stops_before_the_first_clip(world, tmp_path, monkeypatch):
    cfg, pol, paths, _ = world
    _no_clips(monkeypatch, pol)
    real = W.scaled_state
    monkeypatch.setattr(W, "scaled_state", lambda s, k: real(s, 0.25 if k == 0.125 else k))
    with pytest.raises(RuntimeError, match="scale0125: the scaled state is wrong"):
        W.run_eval(cfg, {"arms": ARMS, "_dev_paths": paths, "checkpoint_sha256": _pin(cfg, pol)}, tmp_path, QUIET, policy=pol)


def test_s7_audio_from_the_clips_of_the_item(evaluated):
    cfg, pol, paths, out, exp, r = evaluated
    s = C.read_json(out / "checks.json")
    assert set(s["S7_scaled_states"]) == {"scale050", "scale0125"} and all(W.scale_ok(f) for f in s["S7_scaled_states"].values())
    a = s["S7_audio"]
    assert set(a["pairs"]) == {"scale0125|scale050", "scale0125|full"} and all(len(v) == 2 and min(v) > 0 for v in a["pairs"].values())
    assert a["ok"] and a["different_prompts_needed"] == 2 and a["limit"] is False
    arms, dev = W._arms(exp), DV.load_dev(paths)
    per = {n: C.read_csv(out / "evd" / n / "manifest.csv") for n in ("base", "full", "low06", "scale050", "scale0125")}
    x, y = (torch.from_numpy(W_load(cfg, per[n][0])) for n in ("scale0125", "full"))
    assert abs(a["pairs"]["scale0125|full"][0] - float((x - y).pow(2).mean().sqrt() / y.pow(2).mean().sqrt())) < 1e-6     # full = denominator
    z, own = torch.from_numpy(W_load(cfg, per["base"][0])), a["record_only_vs_own_base"]                  # recorded, never judged
    assert own["pair"] == "scale0125|base" and own["prompts"] == 2 == len(own["relative_rms"]) and own["threshold"] == 1e-2
    assert abs(own["relative_rms"][0] - float((x - z).pow(2).mean().sqrt() / z.pow(2).mean().sqrt())) < 1e-6              # Base = denominator
    assert own["prompts_at_or_above_threshold"] == sum(v >= 1e-2 for v in own["relative_rms"])
    no_effect = W.s7_audio(cfg, {**S7A, "limit": True}, arms, {**per, "base": per["scale0125"]}, dev)
    assert no_effect["record_only_vs_own_base"]["relative_rms"] == [0, 0] and no_effect["record_only_vs_own_base"]["prompts_at_or_above_threshold"] == 0
    assert no_effect["ok"] == W.s7_audio(cfg, {**S7A, "limit": True}, arms, per, dev)["ok"] and no_effect["same_file"] == []
    real = W.S7_DIFFERENT
    try:
        W.S7_DIFFERENT = 1e-9
        assert W.s7_audio(cfg, {**S7A, "limit": True}, arms, per, dev)["ok"]
        W.S7_DIFFERENT = 1e9
        assert not W.s7_audio(cfg, {**S7A, "limit": True}, arms, per, dev)["ok"] and W.s7_audio(cfg, S7A, arms, per, dev)["ok"]
    finally:
        W.S7_DIFFERENT = real
    twin = {**per, "scale0125": per["scale050"]}                                                 # the same audio under two conditions
    for limit in (False, True):
        b = W.s7_audio(cfg, {**S7A, "limit": limit}, arms, twin, dev)
        assert not b["ok"] and len(b["same_file"]) == 2
    for bad in ({**S7A, "against": []}, {**S7A, "against": ["base", "scale0125"]}, {**S7A, "arm": "full"}, {**S7A, "x": 1},
                {**S7A, "record_vs": "full"}, {k: v for k, v in S7A.items() if k != "record_vs"}):
        with pytest.raises(ValueError):
            W.s7_audio(cfg, bad, arms, per, dev)


def test_arms_base_full_matched_with_a_scale_above_one(world, tmp_path, monkeypatch):
    """The arms of a displacement-matched evaluation: folder names from the arm names, the factor in lora_scale, one applied state
    per arm, and the audio check with the unscaled arm first (the arm it is compared with must have the larger scale)."""
    cfg, pol, paths, _ = world
    out = C.path(cfg, "ext", "W33_UP")
    out.mkdir(parents=True)
    arms = [{"name": n, "checkpoint": "nft_u200", "condition": c} for n, c in (("base", "base"), ("full", "full"), ("matched", "scale1_347"))]
    s7 = {"arm": "full", "against": ["matched"], "prompts": 10, "limit": False, "record_vs": "base"}
    exp = {"arms": arms, "_dev_paths": paths, "score": False, "checkpoint_sha256": _pin(cfg, pol), "s7_audio": s7, "expected": {"clips": 6}}
    r = W.run_eval(cfg, exp, out, QUIET, policy=pol)
    assert r["failed"] == [] and r["counts"]["clips"] == 6
    man = {n: C.read_csv(out / "evd" / n / "manifest.csv") for n in ("base", "full", "matched")}
    assert {n: {float(m["lora_scale"]) for m in v} for n, v in man.items()} == {"base": {1.0}, "full": {1.0}, "matched": {1.347}}
    assert {m["condition"] for m in man["matched"]} == {"scale1_347"} and all(int(m["on_calls"]) == 50 for m in man["matched"])
    sha = {n: {m["lora_state_sha256"] for m in v} for n, v in man.items()}
    assert all(len(v) == 1 for v in sha.values()) and len(set.union(*sha.values())) == 3
    assert {m["checkpoint_sha256"] for m in man["matched"]} == {m["checkpoint_sha256"] for m in man["full"]}
    c = C.read_json(out / "checks.json")
    assert set(c["S7_scaled_states"]) == {"matched"} and abs(c["S7_scaled_states"]["matched"]["lora_B_norm_ratio"] - 1.347) < 1e-5
    assert set(c["S7_audio"]["pairs"]) == {"full|matched"} and c["S7_audio"]["ok"] and min(c["S7_audio"]["pairs"]["full|matched"]) > 0
    ready, dev = W._arms(exp), DV.load_dev(paths)
    with pytest.raises(ValueError):                                                              # the larger scale first is refused
        W.s7_audio(cfg, {**s7, "arm": "matched", "against": ["full"]}, ready, man, dev)
    _no_clips(monkeypatch, pol)                                                                  # a wrong factor stops before a clip
    real = W.scaled_state
    monkeypatch.setattr(W, "scaled_state", lambda s, k: real(s, 0.347 if k == 1.347 else k))
    with pytest.raises(RuntimeError, match="matched: the scaled state is wrong"):
        W.run_eval(cfg, exp, tmp_path, QUIET, policy=pol)


def W_load(cfg, row):
    from ext import score as S
    return S.load_wave(C.root(cfg) / row["path"])[0]


def test_eval_item_fails_with_the_same_audio_and_reports_s4(evaluated, monkeypatch):
    cfg, pol, paths, out, exp, r = evaluated
    keep = (out / "checks.json").read_bytes()
    monkeypatch.setattr(W, "s7_audio", lambda *a: {"ok": False})
    lines = []
    ref = {"file": "W33_T/per_clip.csv", "select": {"block": "full"}, "mode": "same_card"}
    try:
        assert W.run_eval(cfg, exp, out, lines.append, policy=pol)["failed"] == ["S7_audio_differs"]
        monkeypatch.undo()
        real = DV.load_dev(paths)
        s4 = W.run_s4(cfg, {}, out, ref)
        assert s4["same_wav_sha"] == len(real) == 2                                              # what run_eval writes to checks.json
    finally:
        (out / "checks.json").write_bytes(keep)


def test_checks_item_scale_list_from_the_yaml(world, tmp_path):
    """The number of clips and pairs follows from the list (the committed item keeps the three scales)."""
    cfg = _cfg(tmp_path / "root")
    pol = K.kv_policy(cfg)
    X.fake_checkpoint(cfg, pol, "diffusion_nft", 200, scale=1.5 * STRONG)                        # 0.125 against 0.25 must be audible in the fake
    out = tmp_path / "chk"
    out.mkdir()
    four = ["scale050", "scale0125", "scale075", "scale025"]
    r = W.run_checks(cfg, _check_exp(cfg, pol, world[2], s7_scales=four, expected={"clips": 152}), out, QUIET, policy=pol)
    s7 = C.read_json(out / "s_checks.json")["results"]["S7"]
    assert r["counts"] == {"clips": 18} == r["expected"] and "design_matches_prereg" in r["failed"]             # (12 + 4) x 1 + 2
    assert s7["scales"] == ["scale0125", "scale025", "scale050", "scale075"] and len(s7["pairs"]) == 10 and len(s7["states"]) == 4
    assert W.s7_verdicts(s7) == {k: True for k in W.s7_verdicts(s7)}
    for bad in (["scale025", "scale050"], ["scale025", "scale050", "low06"], ["scale025", "scale050", "scale100"]):
        with pytest.raises(ValueError):
            W.run_checks(cfg, _check_exp(cfg, pol, world[2], s7_scales=bad), out, QUIET, policy=pol)


def _gap(**kw):
    return {"on": True, "gap": 0.0, "gap_wrong_state": 0.02, "bf16_repeat_vs_velocity": [0.0, 0.0], **kw}


@pytest.mark.parametrize("cond, step, change, fails", [
    ("low06", 20, {}, None),
    ("low06", 20, {"gap": 1e-4}, None),                                                             # on the limits
    ("low06", 30, {"gap_wrong_state": 5e-3}, None),
    ("low06", 20, {"gap": 1.01e-4}, "S6_low06"),
    ("high06", 30, {"gap": 1.01e-4}, "S6_high06"),
    ("high06", 30, {"gap": float("nan")}, "S6_high06"),
    ("low06", 30, {"gap_wrong_state": 4.99e-3}, "S6_low06_has_power"),
    ("high06", 20, {"gap_wrong_state": float("nan")}, "S6_high06_has_power"),
    ("full_unhooked", 20, {"gap": 1.01e-4}, "S6_unhooked_call_repeats"),
    ("base_unhooked", 30, {"gap": 1.01e-4}, "S6_unhooked_call_repeats"),
    ("base_unhooked", 30, {"gap_wrong_state": 0.0}, None),                                          # B = 0: no other state exists
    ("low06_never", 20, {"gap": 0.5, "gap_wrong_state": 0.0}, None),                                # recorded only
])
def test_s6_limits(cond, step, change, fails):
    names = ("full_unhooked", "base_unhooked", "low06", "high06", "low06_never", "high06_never")
    s6 = {"relative_rms": {n: {k: _gap(**(change if (n, k) == (cond, step) else {})) for k in (20, 30)} for n in names},
          "steps": [20, 30], "same_limit": W.S6_SAME, "different_limit": W.S6_DIFFERENT}
    assert [n for n, ok in W.s6_verdicts(s6).items() if not ok] == ([fails] if fails else [])
    if cond in ("low06", "high06", "full_unhooked", "base_unhooked"):                               # a step that was never captured
        del s6["relative_rms"][cond][step]
        assert not all(W.s6_verdicts(s6).values())


def _captured(pol, st, name, **kw):
    with W.Capture(pol.model.decoder, {20, 30}) as cap, W.condition(pol, name, **kw):
        pol.generate("calm piano", 3, st)
    return cap, {k: v.detach().clone() for k, v in pol.last_cond.items()}


def test_s6_finds_a_gate_that_acts_on_the_wrong_steps_or_with_an_old_cache(world):
    _, pol, _, st = world
    on = LG.gate_steps("low06", 50)
    good, cond = _captured(pol, st, "low06")
    g = W.step_gaps(pol, good, st, on, cond)
    assert all(v["gap"] == 0 and v["gap_wrong_state"] >= W.S6_DIFFERENT for v in g.values()), g
    late, cond = _captured(pol, st, "low04")                                                        # on from k = 30, must be on from k = 20
    g = W.step_gaps(pol, late, st, on, cond)
    assert g[20]["gap"] >= W.S6_DIFFERENT and g[20]["gap_wrong_state"] == 0 and g[30]["gap"] == 0
    swapped, cond = _captured(pol, st, "high06")
    g = W.step_gaps(pol, swapped, st, on, cond)
    assert all(v["gap"] >= W.S6_DIFFERENT and v["gap_wrong_state"] == 0 for v in g.values())
    old, cond = _captured(pol, st, "low06", refresh="never")                                        # Base keys / values from step 0
    g = W.step_gaps(pol, old, st, on, cond)
    assert all(v["gap"] > W.S6_SAME for v in g.values())
    assert all(not torch.is_inference(t) for c in old.got.values() for t in [c["x"], c["v"], *c["kwargs"].values()] if torch.is_tensor(t))
    assert all(m.on for m in pol.lora_toggles())


def test_s6_e1_condition_is_reported_and_does_not_block_g2(world, tmp_path, monkeypatch):
    """velocity() that differs from the sampler for any reason besides autocast: G2 (which never calls it) may go on, E1 may not."""
    cfg, pol, paths, _ = world
    real = type(pol).velocity
    monkeypatch.setattr(type(pol), "velocity", lambda self, x, t, cond: real(self, x, t, cond) * 1.001)
    out = tmp_path / "chk"
    out.mkdir()
    r = W.run_checks(cfg, _check_exp(cfg, pol, paths), out, QUIET, policy=pol)
    e = C.read_json(out / "s_checks.json")["results"]["S6"]["e1_condition"]
    assert not e["ok"] and 5e-4 < e["bf16_repeat_vs_velocity"] < 2e-3 and not [x for x in r["failed"] if x.startswith("S6")]
    assert any("E1 must not be deployed" in n for n in r["notes"])


@pytest.mark.parametrize("what", ["S5", "S6", "cache"])
def test_checks_item_can_fail(world, tmp_path, monkeypatch, what):
    cfg, pol, paths, _ = world
    out = tmp_path / "chk"
    out.mkdir()
    if what == "S5":                                                        # flip mode gives other audio than a new cache at every step
        real = W.condition

        def cond(policy, name, *, refresh="always", **kw):
            return real(policy, "low04" if (name, refresh) == ("low06", "flip") else name, refresh=refresh, **kw)
        monkeypatch.setattr(W, "condition", cond)
        want = "S5_low06_flip_equals_always"
    elif what == "S6":                                                      # the wrong adapter state is too close: no power
        monkeypatch.setattr(W, "step_gaps", lambda *a, **k: {20: _gap(gap_wrong_state=0.0049), 30: _gap()})
        want = "S6_low06_has_power"
    else:                                                                   # the unhooked model does not reuse its cache
        real = W.attention_facts
        from contextlib import contextmanager

        @contextmanager
        def facts(dec, f):
            with real(dec, f):
                yield
            f["cross_warm"] = 0
        monkeypatch.setattr(W, "attention_facts", facts)
        want = "fact_cross_attention_reuses_its_cache_without_a_hook"
    assert want in W.run_checks(cfg, _check_exp(cfg, pol, paths), out, QUIET, policy=pol)["failed"]


def test_map_refuses_two_arms_with_one_condition(evaluated, tmp_path):
    cfg, _, _, src, _, _ = evaluated
    root = tmp_path / "root"
    item = root / "ext" / "IA"
    for a in ("x", "y"):
        C.write_csv(item / "evd" / a / "manifest.csv", [{"prompt_id": "p", "condition": "full"}], ["prompt_id", "condition"])
    C.write_json(item / "STATUS.json", {"state": "PASS"})
    with pytest.raises(RuntimeError, match="two arms with condition 'full'"):
        W.evd_map(root, {"a": "IA"})


# ------------------------------------------------------------------------------------------------------ mapping table
def test_map_item(evaluated, tmp_path):
    cfg, _, _, src, _, _ = evaluated
    root = C.root(cfg)
    C.write_json(src / "STATUS.json", {"state": "PASS"})
    exp = {"id": "W33_G2_MAP", "items": {"ctl": "W33_T"}, "conditions": ["full", "low06", "scale050", "scale0125"]}
    r = W.run_map(cfg, exp, tmp_path, QUIET)
    m = C.read_json(tmp_path / "g2_map.json")["checkpoints"]["ctl"]
    assert r["failed"] == [] and r["counts"] == r["expected"] == {"folders": 5} and m["item"] == "W33_T"
    assert m["folders"] == {c: f"ext/W33_T/evd/{c}" for c in ("base", "full", "low06", "scale050", "scale0125")}
    for c, folder in m["folders"].items():
        assert set(m["sha256"][c]) == set(W.MAP_FILES)
        assert all(C.sha256_file(root / folder / f) == h for f, h in m["sha256"][c].items())
        assert {x["condition"] for x in C.read_csv(root / folder / "manifest.csv")} == {c}
    for more in (["full", "low06", "scale050"], ["full", "low06", "scale050", "scale0125", "low08"]):                    # one too many / one missing
        assert W.run_map(cfg, {**exp, "conditions": more}, tmp_path, QUIET)["failed"] == ["ctl_conditions"]
    C.write_json(src / "STATUS.json", {"state": "FAIL"})
    assert W.run_map(cfg, exp, tmp_path, QUIET)["failed"] == ["ctl_item_FAIL"]
    (src / "STATUS.json").unlink()
    assert W.run_map(cfg, exp, tmp_path, QUIET)["failed"] == ["ctl_item_None"]
    f = src / "evd" / "full" / "latents.npz"
    f.rename(f.with_suffix(".gone"))
    try:
        r = W.run_map(cfg, exp, tmp_path, QUIET)
        assert "ctl_full_files" in r["failed"] and r["counts"] == {"folders": 4}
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
