"""ACE-Step v1 backend (algorithms/policy_v1.py, v1_config.py, ext/train_variant `backend`, ext/gen, ext/v1_smoke), CPU:
fake v1 models (tests/v1_fakes.py) through the real policy code, trainer and NFT update. Pre-v1 training fingerprints
must be byte-identical to the baseline (tests/data/legacy_train_fingerprints.json). NOT results."""
import json
import math
from pathlib import Path

import pytest
import torch
import yaml

import test_ext_train_helpers as H

pytestmark = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")

import common as C  # noqa: E402
import reward as RW  # noqa: E402
import v1_fakes as VF  # noqa: E402
from algorithms import v1_config as V1C  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "ext" / "experiments"


@pytest.fixture
def cfg(tmp_path):
    return C.load_config(root=tmp_path)


@pytest.fixture
def tree(tmp_path_factory, tmp_path, monkeypatch):
    base = tmp_path_factory.getbasetemp() / "ext_train_formal"
    base.mkdir(exist_ok=True)
    return H.formal_tree(base, monkeypatch, tmp_path)


# ---------------------------------------------------------------------------------------------------- pure helpers
def test_duration_frames_and_tail_cut():
    assert V1C.output_samples(107) == 477031 and V1C.output_samples(108) == 481489
    assert V1C.frames_for(10.0) == 108 == V1C.V1_ACESTEP["frames"]
    w = torch.randn(2, 481489)
    t = V1C.trim_tail(w, 480000)
    assert t.shape == (2, 480000) and torch.equal(t, w[:, :480000])
    with pytest.raises(RuntimeError):
        V1C.trim_tail(torch.randn(2, 479999), 480000)


def test_latent_layout_roundtrip():
    lat = torch.randn(1, 8, 16, 108)
    s = V1C.seq_from_latent(lat)
    assert s.shape == (1, 108, 128) and torch.equal(s[0, 5], lat[0, :, :, 5].reshape(-1))
    assert torch.equal(V1C.latent_from_seq(s), lat)
    with pytest.raises(ValueError):
        V1C.latent_from_seq(torch.randn(1, 108, 64))


def test_ts50_is_the_upstream_scheduler_arithmetic():
    s = VF.FakeScheduler(1000, 3.0)
    s.set_timesteps(50)
    ts = [float(x) for x in s.sigmas]
    assert ts == V1C.TS50 and len(ts) == 51 and ts[0] == 1.0 and ts[-1] == 0.0
    assert all(a > b for a, b in zip(ts, ts[1:]))
    assert all(torch.equal(torch.tensor([ts[j]]) * 1000, s.timesteps[j:j + 1]) for j in range(50))
    env = json.loads((HERE.parent.parent.parent / "setup" / "env_manifest.json").read_text()) \
        if (HERE.parent.parent.parent / "setup" / "env_manifest.json").is_file() else None
    if env:
        assert env["scheduler_grid_50"]["ts"] == V1C.TS50 and env["lyrics"]["full_ids"] == V1C.LYRIC_IDS_INSTRUMENTAL


# ---------------------------------------------------------------------------------------------------- config / overrides
def test_backend_override_resolution(cfg):
    from ext import train_variant as TV
    out = TV.apply_overrides(cfg, "diffusion_nft", {"backend": "acestep_v1"}, n_train=200)
    tc = out["train"]
    assert tc["acestep"] == V1C.V1_ACESTEP and tc["lora"]["target_modules"] == V1C.LORA_TARGETS
    assert tc["lora"]["r"] == 8 and tc["lora"]["alpha"] == 8 and tc["lora"]["dropout"] == 0.0
    assert tc["ext"] == {"backend": "acestep_v1", "changed": ["backend"]}
    assert C.train_fingerprint(out) != C.train_fingerprint(cfg)
    assert cfg["train"]["acestep"]["model_config"] == "acestep-v15-base"          # input untouched
    assert TV.expected_counts(out) == TV.expected_counts(cfg)
    s = TV.apply_overrides(cfg, "diffusion_nft", {"backend": "acestep_v1", "nft.reference_coefficient": 1.0, "seed": 43})
    assert s["train"]["diffusion_nft"]["reference_coefficient"] == 1.0 and s["train"]["lora"]["init_seed"] == 43
    assert s["train"]["acestep"]["backend"] == "acestep_v1"
    d = TV.apply_overrides(cfg, "ddpo", {"backend": "acestep_v1"})             # v1 DDPO: PHASE2X_V1DDPO_PREREG.md
    assert d["train"] == out["train"] and d["train"]["ddpo"] == cfg["train"]["ddpo"]  # (tests/test_v1_ddpo.py)
    with pytest.raises(ValueError, match="with ddpo cannot be combined"):
        TV.apply_overrides(cfg, "ddpo", {"backend": "acestep_v1", "advantage": "rank"})
    for bad in ("acestep_v15", "v1", "ACE-Step-v1"):
        with pytest.raises(ValueError, match="backend"):
            TV.apply_overrides(cfg, "diffusion_nft", {"backend": bad})


def test_legacy_fingerprints_byte_identical(tmp_path):
    from ext import train_variant as TV
    gold = json.loads((HERE / "data" / "legacy_train_fingerprints.json").read_text(encoding="utf-8"))["fingerprints"]
    full = C.load_config(root=tmp_path)
    got = {"formal": C.train_fingerprint(full)}
    for p in sorted(EXP.glob("*.yaml")):
        e = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        vs = [(p.stem, e)] if e.get("type") == "train_variant" and not e.get("variants") else \
             [(f"{p.stem}/{v.get('name')}", v) for v in (e.get("variants") or [])]
        for key, v in vs:
            if key in gold:
                got[key] = C.train_fingerprint(TV.apply_overrides(full, TV._method(v), v.get("overrides") or {}, n_train=200))
    assert len(gold) == 110 and got == gold


def test_v1_yamls(tmp_path):
    from ext import run_ext as R
    from ext import train_variant as TV
    full = C.load_config(root=tmp_path)
    ids = ["P2_V1_smoke_5090", "P2_V1_smoke_ws2", "P2_V1_base_evd", "P2_V1_nft_formal_s42", "P2_V1_nft_strong_s42"]
    for i in ids:
        e = R.load_experiment(i)
        assert len(i) <= 48 and not any(i.endswith(f"_r{k}") for k in range(2, 10)) and "final_eval" not in json.dumps(e)
        c = e["controller"]
        mx = {0: (600, 100), 1: (1200, 50)}[c["lane"]]
        assert 10 <= c["minutes"] <= mx[0] and c["mem_gb"] <= mx[1] and c["cpus"] <= 16
        assert e["type"] == "gen_eval" or c["minutes"] == math.ceil(1.5 * e["minutes_estimate"])
    assert R.load_experiment("P2_V1_smoke_ws2")["controller"]["lane"] == 1
    assert R.load_experiment("P2_V1_smoke_ws2")["controller"]["ws2_shared_clap"] is True
    assert R.load_experiment("P2_V1_smoke_ws2")["limits"] == {"trainer_vram_reserved_gb": 15.0, "gpu_used_gb": 15.5}
    for i in ids[3:]:
        e = R.load_experiment(i)
        assert e["controller"]["after"] == ["P2_V1_smoke_5090", "P2_V1_smoke_ws2", "P2_V1_base_evd"]
        p = TV.plan(dict(full, ext=e), e, tmp_path / i)                      # YAML `expected` == resolved plan
        assert p["cfg"]["train"]["acestep"]["backend"] == "acestep_v1" and p["method"] == "diffusion_nft"
    assert TV.plan(dict(full, ext=R.load_experiment(ids[4])), R.load_experiment(ids[4]),
                   tmp_path / "s")["cfg"]["train"]["diffusion_nft"]["reference_coefficient"] == 1.0
    cfg, _ = R.resolve("P2_V1_base_evd", root=tmp_path)
    assert cfg["train"]["acestep"] == V1C.V1_ACESTEP
    cfg2, _ = R.resolve("X09_rep_evd", root=tmp_path)
    assert C.train_fingerprint(cfg2) == C.train_fingerprint(full)            # other gen_eval YAMLs untouched
    assert R.HANDLERS["v1_smoke"] == "ext.v1_smoke:run" and "algorithms/policy_v1.py" in R.CODE_FILES


def test_top_level_backend_only_for_gen_eval(tmp_path, monkeypatch):
    from ext import run_ext as R
    exp = {"id": "XV", "type": "train_variant", "method": "nft", "backend": "acestep_v1", "overrides": {}}
    monkeypatch.setattr(R, "load_experiment", lambda i: exp)
    with pytest.raises(ValueError, match="top-level backend"):
        R.resolve("XV", root=tmp_path)


# ---------------------------------------------------------------------------------------------------- policy
def test_policy_interface(cfg):
    from algorithms import policy_v1 as V1
    pol = VF.make_v1_policy(cfg)
    lay = pol.lora_info
    assert lay["n_blocks"] == 24 and lay["n_modules"] == 192 and not lay["add_proj_adapted"] and not lay["outside_blocks"]
    assert lay["suffixes"] == sorted(f"{a}.{b}" for a in ("attn", "cross_attn") for b in V1C.LORA_TARGETS)
    assert lay["n_params"] == 192 * 8 * (128 + 128)
    ref = pol.reference_state
    assert all(v.dtype == torch.float32 for v in ref.values())
    assert all(not v.any() for k, v in ref.items() if "lora_B" in k) and all(v.any() for k, v in ref.items() if "lora_A" in k)
    a0 = ref[sorted(k for k in ref if "lora_A" in k)[0]]
    assert not torch.equal(a0, a0.bfloat16().float())                      # fp32 A draws (1.5: init_dtype float32)
    pol2 = VF.make_v1_policy(cfg)
    assert pol2.lora_sha256() == pol.lora_sha256()                           # seeded init, process independent
    assert VF.make_v1_policy(cfg, seed=43).lora_sha256() != pol.lora_sha256()
    assert pol.K == 50 and pol.ts == V1C.TS50
    assert pol.frozen_hashes()["non_lora_requires_grad"] == 0
    clean, cond, audios = pol.sample("calm piano melody", [1234], old=False)
    assert clean.shape == (1, 108, 128) and clean.dtype == torch.float32 and set(cond) == {"enc", "enc_m"}
    wave, sr = audios[0]
    assert sr == 48000 and wave.shape == (2, 480000) and pol.last_decode_samples == 481489
    w2, _ = pol.generate("calm piano melody", 1234, pol.reference_state)
    assert torch.equal(w2, wave)
    w3, _ = pol.generate("calm piano melody", 1235, pol.reference_state)
    assert not torch.equal(w3, wave)
    ze = pol.zero_effect_check("calm piano melody", 7)
    assert ze["lora_B_all_zero"] and ze["velocity_max_abs_diff"] == 0.0 and ze["lora_toggle_layers"] == 192
    x = torch.randn(1, 108, 128, requires_grad=False)
    v = pol.velocity(x, torch.tensor([pol.ts[10]]), cond)
    assert v.shape == (1, 108, 128) and v.dtype == torch.float32
    v.square().mean().backward()
    assert all(p.grad is not None for n, p in pol.lora_named if "lora_B" in n)
    assert all(p.grad is None for n, p in pol.transformer.named_parameters() if "lora_" not in n)
    with pytest.raises(NotImplementedError):
        pol.trajectory("x", 1)
    with pytest.raises(NotImplementedError):
        pol.sample("x", [1, 2])
    ident = pol.identity()
    assert ident["backend"] == "acestep_v1" and ident["sampler"]["trim_to"] == 480000 and ident["lyric_ids"] == V1.LYRIC_IDS_INSTRUMENTAL


def test_state_snapshots_and_old_decay(cfg):
    pol = VF.make_v1_policy(cfg, n_blocks=2)
    g = torch.Generator().manual_seed(3)
    new = {k: torch.randn(v.shape, generator=g) for k, v in pol.capture().items()}
    before = pol.capture()
    with pol.use_state(new):
        assert pol.lora_sha256() == pol.lora_sha256(new)
    assert pol.lora_sha256() == pol.lora_sha256(before)
    pol.assign(new)
    d = pol.update_old(100, 1)
    assert d == pytest.approx(0.1)
    k = next(iter(new))
    assert torch.allclose(pol.old_state[k], 0.1 * pol.reference_state[k] + 0.9 * new[k])


def test_policy_config_guards(cfg):
    from algorithms import policy_v1 as V1
    tc = V1.v1_train_section(cfg["train"])
    bad = dict(tc, acestep=dict(tc["acestep"], shift=1.0))
    with pytest.raises(ValueError, match="pinned v1 block"):
        V1.ExprV1Policy(bad, 10.0, 48000, "[Instrumental]", True, device="cpu", parts=VF.parts(2))
    with pytest.raises(ValueError, match="instrumental"):
        V1.ExprV1Policy(tc, 10.0, 48000, "[verse]\nla la", False, device="cpu", parts=VF.parts(2))
    with pytest.raises(ValueError, match="frames"):
        V1.ExprV1Policy(tc, 20.0, 48000, "[Instrumental]", True, device="cpu", parts=VF.parts(2))


def test_sampler_override_and_dit_probe(cfg):
    from ext import gen as G
    pol = VF.make_v1_policy(cfg, n_blocks=2)
    with pytest.raises(NotImplementedError):
        with G.sampler(pol, 7.0, 50):
            pass
    with G.sampler(pol, 1.0, 10) as p, G.DitProbe(p) as probe:
        assert p.K == 10 and len(p.ts) == 11 and p.ts[0] == 1.0
        wave, sr = p.generate("warm strings", 5, p.reference_state)
        rec = probe.record()
    assert pol.K == 50 and pol.ts == V1C.TS50 and wave.shape == (2, 480000)
    row = dict(rec, cfg_scale="1", steps=10)
    assert rec == {"dit_calls": 10, "dit_rows": "1", "uncond_null": ""} and G.dit_ok(row)


def test_nft_update_on_v1_policy(cfg):
    from algorithms.diffusion_nft import nft_update, nft_weights
    pol = VF.make_v1_policy(cfg, n_blocks=2)
    items = [pol.sample("fast drums", [s], old=True)[:2] for s in (1, 2)]
    opt = torch.optim.AdamW(pol.lora_params, lr=1e-3)
    frozen = pol.frozen_hashes()
    before = pol.capture()
    m = nft_update(pol, opt, items, nft_weights([1.0, -1.0], 5.0), [[3, 40], [0, 49]],
                   [{3: 11, 40: 12}, {0: 13, 49: 14}], cfg["train"]["diffusion_nft"], 5.0, 1.0, 1)
    assert math.isfinite(m["loss"]) and m["backward_calls"] == 4 and m["grad_norm"] > 0
    assert pol.lora_sha256() != pol.lora_sha256(before) and pol.frozen_hashes() == frozen
    assert m["nft_old_decay"] == pytest.approx(0.001)


# ---------------------------------------------------------------------------------------------------- trainer
def test_v1_run_through_ext_trainer(tree):
    from ext import train_variant as TV
    cfg, _ = tree
    pol = VF.make_v1_policy(cfg, n_blocks=2)
    out = C.root(cfg) / "ext" / "V1_e2e"
    st = TV.run(cfg, H.exp("V1_e2e", "nft", {"backend": "acestep_v1", "rounds": 2}), out, policy=pol,
                reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    rd = out / "run"
    r0 = C.read_json(rd / "val" / "round_000" / "COMPLETE.json")
    assert r0["backend"] == "acestep_v1" and "copied_from" not in r0 and r0["zero_effect"]["velocity_max_abs_diff"] == 0.0
    rows = C.read_csv(rd / "val" / "round_000" / "val_m3.csv")
    assert len(rows) == 2 and all(r["shared_from"] == "" for r in rows)
    sd = torch.load(rd / "checkpoints" / "round_002" / "state.pt", map_location="cpu", weights_only=False)
    assert "algorithms/policy_v1.py" in sd["code_sha256"] and "algorithms/v1_config.py" in sd["code_sha256"]
    assert C.read_json(rd / "STATUS.json")["policy"]["backend"] == "acestep_v1"
    log = C.read_csv(rd / "training_log.csv")
    assert len(log) == 2 and all(int(r["backward_calls"]) > 0 for r in log)


def test_v1_resume_smoke(tree):
    from ext import train_variant as TV
    cfg, _ = tree
    pol = VF.make_v1_policy(cfg, n_blocks=2)
    sub = {"id": "V1S", "type": "train_variant", "limits": {},
           "variants": [{"name": "nft3", "method": "diffusion_nft", "overrides": {"backend": "acestep_v1", "rounds": 3},
                         "resume_test": True, "resume_after": 2}]}
    res = TV.run_smoke(cfg, sub, C.root(cfg) / "ext" / "V1S", C.Log(C.root(cfg) / "v1s.log"), policy=pol,
                       reward=RW.MockReward())
    assert res["state"] == "PASS", res["failed"]
    assert res["extra"]["checks"]["nft3_resume_restores_state"] is True


def test_v1_smoke_stage1_with_fakes(tree, monkeypatch, tmp_path):
    from ext import v1_smoke as VS
    from algorithms import policy_v1 as V1
    cfg, _ = tree
    root = tmp_path / "v1root"
    (root / "repo" / "acestep" / "models" / "lyrics_utils").mkdir(parents=True)
    (root / "repo" / "acestep" / "models" / "lyrics_utils" / "vocab.json").write_text("{}")
    monkeypatch.setattr(V1, "v1_root", lambda: root)
    monkeypatch.setattr(VS, "tokenizer_probe", lambda r, t: {"ids": list(V1.LYRIC_IDS_INSTRUMENTAL)})
    pol = VF.make_v1_policy(cfg)
    out = C.root(cfg) / "ext" / "P2_V1_smoke_t"
    res = VS.run(cfg, {"id": "P2_V1_smoke_t", "type": "v1_smoke", "stages": ["S1"], "s1": {"n_clips": 2}}, out,
                 C.Log(out / "log.txt"), policy=pol)
    assert res["counts"] == {"stages_done": ["S1"]} == res["expected"]
    assert res["failed"] == ["s1_vocab_sha256"]                                # fake vocab; every other S1 check passes
    rep = C.read_json(out / "SMOKE_REPORT.json")
    assert rep["S1"]["add_proj_calls"] == 0 and rep["S1"]["add_proj_modules"] == 48
    assert all(c["samples"] == 480000 and c["decode_samples"] == 481489 for c in rep["S1"]["clips"])
    with pytest.raises(ValueError, match="prefix"):
        VS.run(cfg, {"id": "x", "stages": ["S2"]}, out, print, policy=pol)
