"""Rubric port (teammate commit 9954a3b, review fixes F1-F6): ext/rubric_variant.py, ext/rubric_gate.py,
algorithms/policy_rubric.py and the P2X_RUB_* YAMLs. CPU, fake policy / mock reward / synthetic gate inputs.
Engineering checks only, NOT results."""
import hashlib
import json
import math
import re
from pathlib import Path

import pytest
import torch
import yaml

import test_ext_train_helpers as H
import trainer_fakes as F

import common as C
import reward as RW

HERE = Path(__file__).resolve().parent
EXPR4 = HERE.parent
EXP = EXPR4 / "ext" / "experiments"
FORBIDDEN = ("bach" + "elor1", "icc" + "id")              # cluster account / host names (spelled split on purpose)
BARRIER = ["P3X_TEST_R0_s44", "P3X_TEST_R1_s44", "P3X_TEST_R2_s44"]
# sha256 of the two files every existing method path records. The Rubric port edits neither (git diff b1ba8eb
# codex/x-rubric is empty for both). policy.py is still the b1ba8eb file; train_variant.py is the wave-26i tree
# (AR2 + v1 DDPO + matched-regularization edits, merged before the port), so the pin is that tree's file.
# Wave 27b then added the V1E Mean Ensemble reward hook (override `reward`, ext/v1e.py; the wave-26i file was
# 96c2ee01aae88388958431abf9d872bb953cf4dc624f5554a1a4421339f88748); test_w27b_v1e::test_old_behaviour_unchanged and
# test_v1e_config_differs_from_v1_nft_formal_only_in_the_reward guard the paths without it, so the pin is the 27b file.
# Wave 28 then added the generator override (train.acestep.weights_sha256: own round 0, policy DiT check, ext/sft.py
# code record) and allowed the `reward` override on the 1.5 train section (the 27b file was
# 8f83b031baf41379c9a02297be80e84da58b4e39fa010a29e138eb46edeb79db); a config without weights_sha256 / reward takes
# the 27b paths (tests/test_w28_sft.py: the configs of every existing counterpart are unchanged), so the pin is the 28 file.
# Wave 29 then added the spectral_constraint override (ext/w29.py; the 28 file was
# f44f7d75905d7fe5165576793690116372c5ef86490eb4ac036eed028c2a83ba); a config without it takes the 28 paths
# (tests/test_w29_pilots.py::test_existing_items_unchanged / test_control_run_trains_exactly_like_the_plain_recipe), so
# the pin is the 29 file.
# The shuffled-reward control then added the reward_shuffle override (ext/reward_shuffle.py; the 29 file was
# 7cf82cda93133048431f38f36468ad5b0f81c159f00e53104195f8faab71f47e); a config without it takes the 29 paths
# (tests/test_reward_shuffle.py: test_existing_items_do_not_see_the_new_code and
# test_identity_order_reproduces_the_plain_run_bit_for_bit), so the pin is the file with that override.
# Wave 33b then added the reward_head override (ext/reward_head.py; the file before it was
# c4be656f8e16179820955d18a55575d0329ce80da39aaf48498dc6d3f9637a0a); a config without it takes the earlier paths
# (tests/test_reward_head.py compares the code records, tests/test_v1_ddpo.py the resolved configs of the older items;
# test_w29_pilots.py::test_control_run_trains_exactly_like_the_plain_recipe runs them), so the pin is the 33b file.
# The reward_sign override (ext/reward_sign.py) came next; the file before it was
# 5a462c285e07437c14b097783c29d751d3ce5279b30bd75b8816275920eac95c; a config without it takes the 33b paths
# (tests/test_reward_sign.py: test_existing_items_do_not_see_the_new_code and
# test_undoing_the_sign_reproduces_the_plain_run_bit_for_bit), so the pin is the file with that override.
# The band_reward override (RD1, ext/rd1.py) came next; the file before it was
# 15b5c9b83c55dd20b164028dd93cfc41f04adf62716161517545c171e7f54b1d; a config without it takes the earlier paths
# (tests/test_rd1_trainer.py: test_existing_items_do_not_see_the_new_code and
# test_alpha_one_and_zero_weights_is_the_old_path_bit_for_bit), so the pin is the file with that override.
B1BA8EB_SHA256 = {"algorithms/policy.py": "3ceb8c7a08521320a7a48808fb6d259e8a90f8f72fac8acc9980be304fff4b9a",
                  "ext/train_variant.py": "aeba9c9059eed086b061e159b05a500279f7eb4abea401754e873ea4050c7611"}
W26I_PRIORITY = {"P2X_REG_smoke": 180,
                 "P2X_REG_ddpo_kl_s42": 181,
                 "P2X_REG_ddpo_mse_s42": 182,
                 "P2X_REG_ddpo_wmse_s42": 183,
                 "P2X_REG_nft_mse_s42": 184,
                 "P2X_REG_nft_wmse_s42": 185,
                 "P2X_REG_ckpt_diag": 186,
                 "P2X_RUB_smoke_full": 187,
                 "P2X_RUB_base4030_5090": 188,
                 "P2X_RUB_full_pilot25_s42": 189,
                 "P2X_RUB_full_gate": 190,
                 "P2X_RUB_full_lr1e4_s42": 191,
                 "P2X_RUB_smoke_ws2": 192,
                 "P2X_RUB_base4030_ws2": 193,
                 "P2X_RUB_r32a64g_s42": 194,
                 "P2X_RUB_k40s3_s42": 195,
                 "P2X_RUB_ema09_s42": 196}

needs_gcca = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")


def _rv():
    from ext import rubric_variant as RV
    return RV


def _tv():
    from ext import train_variant as TV
    return TV


def _yaml(i):
    return yaml.safe_load((EXP / f"{i}.yaml").read_text(encoding="utf-8"))


def _rub_ids():
    return sorted(p.stem for p in EXP.glob("P2X_RUB_*.yaml"))


def _rexp(exp_id, ov, **kw):
    return H.exp(exp_id, "diffusion_nft", ov, type="rubric_variant", **kw)


@pytest.fixture
def tree(tmp_path_factory, tmp_path, monkeypatch):
    base = tmp_path_factory.getbasetemp() / "ext_train_formal"
    base.mkdir(exist_ok=True)
    return H.formal_tree(base, monkeypatch, tmp_path)


# ---------------------------------------------------------------------------------------------------- byte identity
def test_existing_method_files_are_byte_identical_to_b1ba8eb():
    for rel, sha in B1BA8EB_SHA256.items():
        assert hashlib.sha256((EXPR4 / rel).read_bytes()).hexdigest() == sha, rel


def test_existing_code_records_do_not_depend_on_the_new_modules():
    import train as T
    from ext import run_ext as R
    TV = _tv()
    for rec in (T.code_record(), TV.ext_code_record()):
        assert not any("rubric" in k for k in rec), sorted(rec)
    assert not any("rubric" in f for f in R.CODE_FILES)
    for kind, files in R.TRAINER_CODE.items():
        if not kind.startswith("rubric"):
            assert not any("rubric" in f for f in files), kind


def test_existing_resolution_unchanged_and_rubric_without_keys_is_train_variant(tmp_path):
    """Gold of tests/data/p3_port_train_variant_resolution.json (formal + every pre-port train_variant YAML): the
    train_variant resolution is unchanged, and rubric_variant without a Rubric key resolves to exactly the same train
    section / fingerprint / expected counts for every NFT entry (DDPO entries are refused by rubric_variant)."""
    TV, RV = _tv(), _rv()
    gold = json.loads((HERE / "data" / "p3_port_train_variant_resolution.json").read_text(encoding="utf-8"))["entries"]
    full = C.load_config(root=tmp_path)
    assert C.train_fingerprint(full) == gold["formal"]["train_fingerprint"]
    n_nft = n_ddpo = 0
    for p in sorted(EXP.glob("*.yaml")):
        e = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if e.get("type") != "train_variant":
            continue
        vs = [(p.stem, e)] if not e.get("variants") else [(f"{p.stem}/{v.get('name')}", v) for v in e["variants"]]
        for key, v in vs:
            if key not in gold:
                continue
            m = TV._method(v)
            r = TV.apply_overrides(full, m, v.get("overrides") or {}, n_train=200)
            got = {"train_fingerprint": C.train_fingerprint(r), "expected": TV.expected_counts(r),
                   "train_sha256": hashlib.sha256(C.canonical(r["train"])).hexdigest()}
            assert json.loads(json.dumps(got)) == gold[key], key
            if m == "diffusion_nft" and "backend" not in (v.get("overrides") or {}):
                q = RV.apply_rubric_overrides(full, m, v.get("overrides") or {}, n_train=200)
                assert C.canonical(q["train"]) == C.canonical(r["train"]), key
                n_nft += 1
            elif m == "ddpo":
                with pytest.raises(ValueError, match="diffusion_nft only"):
                    RV.apply_rubric_overrides(full, m, v.get("overrides") or {}, n_train=200)
                n_ddpo += 1
    assert n_nft >= 20 and n_ddpo >= 10
    # formal NFT through rubric_variant with formal-valued Rubric keys = the formal train section
    same = RV.apply_rubric_overrides(full, "diffusion_nft", {"acestep.steps": 50, "acestep.shift": 1.0, "lora.r": 8,
                                                             "lora.alpha": 8, "lora.init": "kaiming", "precision": "bf16",
                                                             "nft.beta": 1.0, "weight_decay": 0.01})
    assert C.canonical(same["train"]) == C.canonical(full["train"])


def test_train_variant_still_refuses_rubric_keys(tmp_path):
    TV, RV = _tv(), _rv()
    full = C.load_config(root=tmp_path)
    for k in RV.RUBRIC_KEYS:
        with pytest.raises(ValueError, match="unknown override"):
            TV.apply_overrides(full, "diffusion_nft", {k: 1})


def test_no_train_variant_item_relies_on_ema_use_for_eval():
    """26f review finding: train_variant validates ema.use_for_eval but evaluates the raw weights. A deployable
    train_variant item (no smoke `variants`) must therefore not set it; EMA evaluation needs rubric_variant."""
    for p in sorted(EXP.glob("*.yaml")):
        e = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if e.get("type") == "train_variant" and not e.get("variants"):
            assert not ((e.get("overrides") or {}).get("ema") or {}).get("use_for_eval"), p.name


# ---------------------------------------------------------------------------------------------------- overrides
def test_rubric_keys_resolve(tmp_path):
    RV = _rv()
    full = C.load_config(root=tmp_path)
    ov = {"acestep.steps": 40, "acestep.shift": 3.0, "lora.r": 32, "lora.alpha": 64, "lora.init": "gaussian",
          "precision": "fp32", "nft.beta": 0.5, "weight_decay": 1e-4, "train_timesteps_per_sample": 39}
    r = RV.apply_rubric_overrides(full, "diffusion_nft", ov, n_train=200)
    tc = r["train"]
    assert (tc["acestep"]["steps"], tc["acestep"]["shift"]) == (40, 3.0)
    assert (tc["lora"]["r"], tc["lora"]["alpha"], tc["lora"]["init"]) == (32, 64, "gaussian")
    assert tc["precision"]["decoder"] == "fp32" and tc["diffusion_nft"]["beta"] == 0.5
    assert tc["optimizer"]["weight_decay"] == 1e-4 and tc["train_timesteps_per_sample"] == 39
    assert set(tc["ext"]["changed"]) == set(ov)
    assert tc["ext"]["rubric"] == {"steps": 40, "shift": 3.0, "r": 32, "alpha": 64, "init": "gaussian",
                                   "decoder_precision": "fp32", "beta": 0.5, "weight_decay": 1e-4}
    fps = {C.train_fingerprint(full)}
    for k, v in ov.items():
        if k == "train_timesteps_per_sample":
            continue
        one = RV.apply_rubric_overrides(full, "diffusion_nft", {k: v}, n_train=200)
        fps.add(C.train_fingerprint(one))
    assert len(fps) == 9                                        # each key alone changes the training config
    from algorithms.policy_rubric import DECODER_PRECISIONS, INIT_MODES
    assert RV.INIT_MODES == INIT_MODES and set(RV.PRECISION_ALIASES.values()) == set(DECODER_PRECISIONS)


@pytest.mark.parametrize("ov,match", [
    ({"acestep.steps": 0}, "integer"), ({"acestep.steps": True}, "integer"), ({"acestep.steps": 40.5}, "integer"),
    ({"acestep.shift": 0}, "> 0"), ({"acestep.shift": float("nan")}, "finite"), ({"lora.r": 0}, "integer"),
    ({"lora.alpha": 64.5}, "integer"), ({"lora.init": "xavier"}, "lora.init"), ({"precision": "fp16"}, "precision"),
    ({"nft.beta": 0}, "> 0"), ({"weight_decay": -1e-4}, ">= 0"), ({"acestep.steps": 3}, "train_timesteps_per_sample"),
    ({"acestep.steps": 3, "train_timesteps_per_sample": 4, "timestep_sampling": "stratified"}, "train_timesteps"),
    ({"backend": "acestep_v1"}, "backend"), ({"lora.r": 32, "backend": "acestep_v1"}, "backend"),
    ({"abort_reference_deviation": {"threshold": 0.05}}, "unknown override"),
    ({"prompt_contrastive": {"alpha": 1.0}}, "unknown override")])
def test_rubric_refusals(tmp_path, ov, match):
    RV = _rv()
    with pytest.raises(ValueError, match=match):
        RV.apply_rubric_overrides(C.load_config(root=tmp_path), "diffusion_nft", ov, n_train=200)


def test_plan_refusals(tmp_path):
    RV = _rv()
    full = C.load_config(root=tmp_path)
    with pytest.raises(ValueError, match="multi-variant"):
        RV.plan(full, dict(_rexp("T00_v", {}), variants=[{"name": "a"}]), tmp_path / "v")
    with pytest.raises(ValueError, match="unknown rubric_variant key"):
        RV.plan(full, dict(_rexp("T00_k", {}), evd_prompt=4), tmp_path / "k")
    with pytest.raises(ValueError, match="diffusion_nft only"):
        RV.plan(full, H.exp("T00_d", "ddpo", {}, type="rubric_variant"), tmp_path / "d")
    p = RV.plan(full, dict(_rexp("T00_s", {"rounds": 3, "ema": {"decay": 0.9, "use_for_eval": True}}), evd_prompts=4),
                tmp_path / "s")
    assert p["evd_cfg"]["ext_run"]["limit_prompts"] == 4 and p["cfg"].get("ext_run") is None
    assert (p["primary_tag"], p["alt_tag"]) == ("ema", "raw") and p["expected"]["val_raw_rounds"] == [3]
    p = RV.plan(full, _rexp("T00_e", {"ema": {"decay": 0.9}}), tmp_path / "e")     # use_for_eval defaults to true
    assert (p["primary_tag"], p["alt_tag"]) == ("ema", "raw")
    p = RV.plan(full, _rexp("T00_f", {"ema": {"decay": 0.9, "use_for_eval": False}}), tmp_path / "f")
    assert (p["primary_tag"], p["alt_tag"]) == ("raw", "ema") and p["expected"]["evd_ema"] is True


# ---------------------------------------------------------------------------------------------------- YAMLs
def test_rubric_yamls(tmp_path):
    from ext import rubric_gate as RG
    from ext import run_ext as R
    RV = _rv()
    ids = [i for i in _rub_ids() if not re.search(r"_s4[34]$", i)]  # wave-26j seed replicates: test_w26j_seed_reps.py
    assert ids == ["P2X_RUB_base4030_5090", "P2X_RUB_base4030_ws2", "P2X_RUB_ema09_s42", "P2X_RUB_full_gate",
                   "P2X_RUB_full_lr1e4_s42", "P2X_RUB_full_pilot25_s42", "P2X_RUB_k40s3_s42", "P2X_RUB_r32a64g_s42",
                   "P2X_RUB_smoke_full", "P2X_RUB_smoke_ws2"]
    full = C.load_config(root=tmp_path)
    fps = {C.train_fingerprint(full): "formal"}
    for i in ids:
        txt = (EXP / f"{i}.yaml").read_text(encoding="utf-8")
        assert not any(w in txt.lower() for w in FORBIDDEN), i
        assert not re.search(r"/home/|/scratch/|/mnt/|/shared/|[A-Za-z]:\\\\", txt), i
        e = R.load_experiment(i)
        R.handler(e["type"])
        assert e["id"] == i and len(i) <= 48 and not re.search(r"_r[2-9]$", i)
        assert e.get("label") in ("smoke", "control", "ablation", "full", "gate", "full (pilot: 25 of the 125 updates)")
        c = e["controller"]
        assert c["priority"] == W26I_PRIORITY[i] and c["minutes"] == math.ceil(3 * e["minutes_estimate"])   # wave 26i
        assert isinstance(c["after"], list) and c["lane"] in (0, 1) and c["mem_gb"] <= (100 if c["lane"] == 0 else 50)
        if c["lane"] == 0:
            assert c["after_ended"] == BARRIER, i                       # lane-0 barrier (wave 26e review B1)
        else:
            assert "after_ended" not in c and c.get("ws2_shared_clap") is True, i
        if e["type"] == "rubric_variant":
            p = RV.plan(full, e, tmp_path / i)                          # raises if `expected` != the plan
            assert p["expected"] == {k: (list(v) if isinstance(v, list) else v) for k, v in e["expected"].items()}
            assert p["train_fingerprint"] not in fps, (i, fps.get(p["train_fingerprint"]))
            fps[p["train_fingerprint"]] = i
            if e["label"] != "smoke":
                smoke = "P2X_RUB_smoke_full" if c["lane"] == 0 else "P2X_RUB_smoke_ws2"
                assert smoke in c["after"], i
            else:
                assert e["overrides"]["rounds"] == 3 and e["evd_prompts"] == 4
            assert p["cfg"]["train"]["precision"]["decoder"] == "bf16_autocast"     # fp32 unverified (E2): unused
        elif e["type"] == "rubric_base_evd":
            assert set(e["overrides"]) == set(RV.BASE_EVD_KEYS) and e["expected"] == {"clips": 100}
            assert e["gpu_contains"] == ("5090" if c["lane"] == 0 else "5070")
        else:
            assert e["type"] == "rubric_pilot_gate" and set(e) <= RG.EXP_KEYS
            assert e["question"].startswith("ANALYSIS ONLY") and e["expected"] == {"gate_items": 4}
            assert set(c["after"]) == {e["pilot"], e["base_evd"]}
    assert "P2X_RUB_full_gate" in _yaml("P2X_RUB_full_lr1e4_s42")["controller"]["after"]
    full_ov = _yaml("P2X_RUB_full_lr1e4_s42")["overrides"]
    assert _yaml("P2X_RUB_full_pilot25_s42")["overrides"] == dict(full_ov, rounds=25)
    assert _yaml("P2X_RUB_smoke_full")["overrides"] == dict(full_ov, rounds=3)


def test_rubric_ids_are_prefix_unambiguous():
    """The controller matches items by id prefix (ORDER.json exp_prefix too): no new id is a prefix of another id or
    prefix, or the reverse."""
    ids = sorted(p.stem for p in EXP.glob("*.yaml"))
    order = json.loads((EXP / "ORDER.json").read_text(encoding="utf-8"))

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "exp_prefix":
                    yield v
                yield from walk(v)
        elif isinstance(o, list):
            for v in o:
                yield from walk(v)
    others = set(ids) | set(walk(order))
    new = _rub_ids()
    assert [(a, b) for a in new for b in others if a != b and (b.startswith(a) or a.startswith(b))] == []
    deps = {d for i in new for d in _yaml(i)["controller"]["after"] + _yaml(i)["controller"].get("after_ended", [])}
    assert deps <= set(ids)


# ---------------------------------------------------------------------------------------------------- policy (F1)
def _fake_expr4_init(self, tcfg, duration_s, lyrics, instrumental, device="cpu"):
    """Stand-in for Expr4Policy.__init__ on CPU: the trainer_fakes model with a bf16 base decoder."""
    from gcca.ace_step.policy import GuidedPolicy
    from gcca.common import load_yaml
    from tnft.runtime import GCCA
    assert "init" not in tcfg["lora"]                           # policy_rubric strips it before GuidedPolicy
    a, d = tcfg["acestep"], tcfg["ddpo"]
    r = load_yaml(GCCA / "configs/rollout.yaml")
    g = load_yaml(GCCA / "configs/guidance.yaml")
    r.update(model_config="FAKE", duration=float(duration_s), steps=int(a["steps"]), shift=float(a["shift"]),
             lyrics=lyrics, instrumental=instrumental, transition=d["transition"], noise_level=float(d["noise_level"]),
             n_blocks=int(duration_s), decoder_batch=1, lora=dict(tcfg["lora"]))
    g["scale"] = float(a["guidance"])
    GuidedPolicy.__init__(self, r, g, device="cpu", load=False)
    self.model = F.FakeModel()
    self.model.decoder.base.to(torch.bfloat16)
    dec = self.model.decoder
    self.lora_named = [("decoder.lora_A", dec.lora_A), ("decoder.lora_B", dec.lora_B)]
    self.lora_params = [p for _, p in self.lora_named]
    self.init_lora(int(tcfg["lora"]["init_seed"]))
    for p in self.lora_params:
        p.data = p.data.float()
    self.reference_state, self.old_state = self.capture(), self.capture()
    self.last_clean = self.last_cond = None
    self.T = 250


def _rubric_policy(monkeypatch, tmp_path, ov):
    from algorithms import policy as P
    from algorithms import policy_rubric as PR
    RV = _rv()
    monkeypatch.setattr(P.Expr4Policy, "__init__", _fake_expr4_init)
    cfg = RV.apply_rubric_overrides(C.load_config(root=tmp_path), "diffusion_nft", ov)
    return PR.RubricPolicy(cfg["train"], cfg["duration_s"], cfg["lyrics"], cfg["instrumental"], device="cpu"), cfg


@needs_gcca
def test_f1_fp32_decoder_without_assigning_the_read_only_property(monkeypatch, tmp_path):
    pol, cfg = _rubric_policy(monkeypatch, tmp_path, {"precision": "fp32"})
    assert pol.decoder_dtype == torch.float32 and pol._decoder_fp32
    assert all(p.dtype == torch.float32 for p in pol.lora_params)
    with pytest.raises(AttributeError):                         # what the teammate's line 203 did: a crash
        pol.decoder_dtype = torch.float32
    g = torch.Generator().manual_seed(0)
    cond = {"enc": torch.randn(1, 4, 8, generator=g), "enc_m": torch.ones(1, 4),
            "ctx": torch.randn(1, 250, 64, generator=g), "attn": torch.ones(1, 250)}
    v = pol.velocity(torch.randn(1, 250, 64, generator=g), torch.tensor([0.5]), cond)
    assert v.dtype == torch.float32 and v.shape == (1, 250, 64) and torch.isfinite(v).all()
    assert _rv().rubric_policy_problems(pol, cfg) == []
    bf, cfg_bf = _rubric_policy(monkeypatch, tmp_path, {})
    assert bf.decoder_dtype == torch.bfloat16 and not bf._decoder_fp32
    assert any("fp32 decoder path" in x for x in _rv().rubric_policy_problems(bf, cfg))   # F2: precision mismatch


@needs_gcca
def test_gaussian_init_on_fp32_masters(monkeypatch, tmp_path):
    from algorithms.policy_rubric import gaussian_lora_init
    pol, cfg = _rubric_policy(monkeypatch, tmp_path, {"lora.init": "gaussian"})
    r, seed = int(cfg["train"]["lora"]["r"]), int(cfg["train"]["lora"]["init_seed"])
    a = pol.reference_state["decoder.lora_A"]
    want = torch.randn(a.shape, generator=torch.Generator().manual_seed((seed + 0 * 1000003) & 0x7FFFFFFF)) / r
    assert torch.equal(a, want) and a.dtype == torch.float32
    assert not torch.equal(a, a.bfloat16().float())             # E8: fp32 values, not rounded to bf16
    assert not pol.reference_state["decoder.lora_B"].any()
    assert pol.lora_sha256() == pol.lora_sha256(pol.reference_state) == pol.lora_sha256(pol.old_state)
    assert abs(float(a.std()) - 1 / r) < 0.2 / r
    with pytest.raises(ValueError):
        gaussian_lora_init(pol.lora_named, 1, 0)
    k, _ = _rubric_policy(monkeypatch, tmp_path, {})
    assert torch.equal(k.reference_state["decoder.lora_A"], F.make_policy(cfg).reference_state["decoder.lora_A"])


# ---------------------------------------------------------------------------------------------------- F2
@needs_gcca
@pytest.mark.parametrize("ov,needle", [({"lora.r": 32}, "LoRA r"), ({"lora.alpha": 64}, "LoRA alpha"),
                                       ({"acestep.steps": 40}, "steps"), ({"acestep.shift": 3.0}, "time grid"),
                                       ({"precision": "fp32"}, "fp32")])
def test_f2_mismatched_policy_is_refused(tmp_path, ov, needle):
    from algorithms import NonRetryableError
    RV = _rv()
    full = C.load_config(root=tmp_path)
    pol = F.make_policy(full)                                   # built for the formal config (r 8, 50 steps, shift 1)
    cfg = RV.apply_rubric_overrides(full, "diffusion_nft", ov)
    assert any(needle in x for x in RV.rubric_policy_problems(pol, cfg))
    before = pol.lora_sha256()
    with pytest.raises(NonRetryableError, match="F2"):
        RV.rubric_reset_policy(pol, cfg, 42)
    assert pol.lora_sha256() == before                          # nothing touched before the refusal
    assert RV.rubric_policy_problems(pol, full) == []


@needs_gcca
def test_f2_refusal_through_the_handler(tree):
    from algorithms import NonRetryableError
    RV = _rv()
    cfg, pol = tree
    out = C.root(cfg) / "ext" / "T00_f2"
    with pytest.raises(NonRetryableError):
        RV.run(cfg, _rexp("T00_f2", {"lora.r": 32}), out, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    st = C.read_json(out / "STATUS.json")
    assert st["state"] == "FAIL" and "F2" in st["error"] and not (out / "run" / "checkpoints").exists()


# ---------------------------------------------------------------------------------------------------- trainer
def _sha(state):
    from algorithms.policy import state_sha256
    return state_sha256(state)


@needs_gcca
def test_rubric_without_keys_trains_exactly_like_train_variant(tree):
    TV, RV = _tv(), _rv()
    cfg, pol = tree
    root = C.root(cfg)
    ov = {"seed": 43, "group_size": 2}
    a = TV.run(cfg, H.exp("T00_tv", "diffusion_nft", ov), root / "ext" / "T00_tv", policy=pol,
               reward=RW.MockReward(), evd_fn=H.EvdStub())
    b = RV.run(cfg, _rexp("T00_rv", ov), root / "ext" / "T00_rv", policy=pol, reward=RW.MockReward(),
               evd_fn=H.EvdStub())
    assert a["state"] == b["state"] == "PASS" and a["counts"] == b["counts"]
    assert a["train_fingerprint"] == b["train_fingerprint"]
    ra, rb = root / "ext" / "T00_tv" / "run", root / "ext" / "T00_rv" / "run"
    assert H.strip(C.read_csv(ra / "training_log.csv")) == H.strip(C.read_csv(rb / "training_log.csv"))
    assert [x["m3"] for x in C.read_csv(ra / "val_m3.csv")] == [x["m3"] for x in C.read_csv(rb / "val_m3.csv")]
    sa = torch.load(ra / "checkpoints" / "round_003" / "state.pt", weights_only=False)
    sb = torch.load(rb / "checkpoints" / "round_003" / "state.pt", weights_only=False)
    assert all(torch.equal(sa["lora"][k], sb["lora"][k]) for k in sa["lora"])
    extra = set(sb["code_sha256"]) - set(sa["code_sha256"])
    assert extra == {"expr4/ext/rubric_variant.py", "expr4/algorithms/policy_rubric.py"}
    assert not (rb / "val_raw").exists() and not (rb / "val_ema").exists()


@needs_gcca
@pytest.mark.parametrize("use_for_eval", [True, False])
def test_ema_weights_are_the_evaluated_weights(tree, use_for_eval):
    """26f review finding: with ema.use_for_eval the validation (val/) and the EVD (evd/) use the EMA weights from
    ext_state["ema"]; the raw weights are evaluated in val_raw/ + evd_raw/ (and the reverse without use_for_eval)."""
    RV = _rv()
    cfg, pol = tree
    root = C.root(cfg)
    i = f"T00_ema{int(use_for_eval)}"
    evd = H.EvdStub()
    st = RV.run(cfg, _rexp(i, {"ema": {"decay": 0.5, "use_for_eval": use_for_eval}}), root / "ext" / i, policy=pol,
                reward=RW.MockReward(), evd_fn=evd)
    assert st["state"] == "PASS", st["failed"]
    prim, alt = ("ema", "raw") if use_for_eval else ("raw", "ema")
    assert st["counts"][f"val_{alt}_rounds"] == [2, 3] and st["counts"][f"evd_{alt}"] is True
    rd = root / "ext" / i / "run"
    for r in (2, 3):
        sd = torch.load(rd / "checkpoints" / f"round_{r:03d}" / "state.pt", weights_only=False)
        sha = {"raw": _sha(sd["lora"]), "ema": _sha(sd["ext_state"]["ema"])}
        assert sha["raw"] != sha["ema"]                         # the check below can tell the two apart
        pc = C.read_json(rd / "val" / f"round_{r:03d}" / "COMPLETE.json")
        ac = C.read_json(rd / f"val_{alt}" / f"round_{r:03d}" / "COMPLETE.json")
        assert (pc["weights"], pc["lora_sha256"]) == (prim, sha[prim])
        assert (ac["weights"], ac["lora_sha256"]) == (alt, sha[alt])
        assert {x["lora_sha256"] for x in C.read_csv(rd / "val" / f"round_{r:03d}" / "val_m3.csv")} == {sha[prim]}
    assert len(evd.calls) == 2
    assert (evd.calls[0]["out_dir"].name, evd.calls[0]["lora_sha256"]) == ("evd", sha[prim])
    assert (evd.calls[1]["out_dir"].name, evd.calls[1]["lora_sha256"]) == (f"evd_{alt}", sha[alt])
    assert C.read_json(rd / "evd" / "EVD_COMPLETE.json")["weights"] == prim
    assert C.read_json(rd / f"evd_{alt}" / "EVD_COMPLETE.json")["eval_lora_sha256"] == sha[alt]
    st2 = RV.run(cfg, _rexp(i, {"ema": {"decay": 0.5, "use_for_eval": use_for_eval}}), root / "ext" / i, policy=pol,
                 reward=RW.MockReward(), evd_fn=evd)
    assert st2["state"] == "PASS" and len(evd.calls) == 2       # complete: nothing re-evaluated


@needs_gcca
def test_weights_override_is_scoped():
    from ext import gen as G
    RV = _rv()
    raw = {"decoder.lora_A": torch.zeros(2, 2), "decoder.lora_B": torch.zeros(2, 2)}
    ema = {"decoder.lora_A": torch.ones(2, 2), "decoder.lora_B": torch.zeros(2, 2)}
    orig = G.resolve_model

    def stub(cfg, s, policy=None):
        return {"spec": s, "state": raw, "state_sha256": "raw", "label": "L"}
    G.resolve_model = stub
    try:
        with RV.weights_override("ext:X:r003", ema, "ema"):
            got = G.resolve_model({}, "ext:X:r003", policy=object())
            other = G.resolve_model({}, "ext:Y:r003", policy=object())
        assert torch.equal(got["state"]["decoder.lora_A"], ema["decoder.lora_A"])
        assert got["state_sha256"] == f"ema:{_sha(ema)}" and "[ema weights]" in got["label"]
        assert other["state"] is raw and other["state_sha256"] == "raw"
        assert G.resolve_model is stub
    finally:
        G.resolve_model = orig


@needs_gcca
def test_gaussian_round0_own_and_resume_equals_uninterrupted(tree, tmp_path):
    import shutil
    import train as T
    RV = _rv()
    cfg, pol = tree
    ov = {"lora.init": "gaussian", "ema": {"decay": 0.5, "use_for_eval": True}}
    a = C.root(cfg) / "ext" / "A"
    st = RV.run(cfg, _rexp("T00_g", ov), a, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    r0 = C.read_json(a / "run" / "val" / "round_000" / "COMPLETE.json")
    assert r0["generated_for"] == "rubric_variant" and r0["lora"]["init"] == "gaussian" and "copied_from" not in r0
    assert r0["zero_effect"]["lora_B_all_zero"] and r0["zero_effect"]["velocity_rel_diff"] == 0.0
    s0 = torch.load(a / "run" / "checkpoints" / "round_000" / "state.pt", weights_only=False)
    want = torch.randn(s0["lora"]["decoder.lora_A"].shape, generator=torch.Generator().manual_seed(42)) / 8
    assert torch.equal(s0["lora"]["decoder.lora_A"], want) and not s0["lora"]["decoder.lora_B"].any()
    root2 = tmp_path / "second"
    for d in ("data", "runs"):
        shutil.copytree(C.root(cfg) / d, root2 / d)
    cfg2 = C.with_root(cfg, root2)
    b = root2 / "ext" / "B"
    p = RV.plan(cfg2, _rexp("T00_g", ov), b)
    RV.rubric_reset_policy(pol, p["cfg"], 42)
    part = T.train(p["cfg"], "diffusion_nft", policy=pol, reward=RW.MockReward(), until=2, trainer_cls=RV.RubricTrainer)
    assert part["state"] == "RUNNING" and part["rounds_done"] == 2
    pol.assign({k: torch.randn(v.shape) for k, v in pol.reference_state.items()})
    st2 = RV.run(cfg2, _rexp("T00_g", ov), b, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st2["state"] == "PASS" and st2["counts"] == st["counts"]
    ra, rb = a / "run", b / "run"
    assert H.strip(C.read_csv(rb / "training_log.csv")) == H.strip(C.read_csv(ra / "training_log.csv"))
    la = torch.load(ra / "checkpoints" / "round_003" / "state.pt", weights_only=False)
    lb = torch.load(rb / "checkpoints" / "round_003" / "state.pt", weights_only=False)
    assert all(torch.equal(la["lora"][k], lb["lora"][k]) for k in la["lora"])
    assert all(torch.equal(la["ext_state"]["ema"][k], lb["ext_state"]["ema"][k]) for k in la["lora"])
    for sub in ("val", "val_raw"):
        for r in (2, 3):
            ca = C.read_json(ra / sub / f"round_{r:03d}" / "COMPLETE.json")
            cb = C.read_json(rb / sub / f"round_{r:03d}" / "COMPLETE.json")
            assert (ca["lora_sha256"], ca["mean_m3"]) == (cb["lora_sha256"], cb["mean_m3"]), (sub, r)


@needs_gcca
def test_base_evd_uses_the_requested_sampler(tmp_path, monkeypatch):
    from gcca.ace_step.policy import time_grid
    RV = _rv()
    H.fake_lock(monkeypatch)
    full = C.load_config(root=tmp_path)
    exp = {"id": "T00_base", "type": "rubric_base_evd", "overrides": {"acestep.steps": 40, "acestep.shift": 3.0}}
    tcfg = RV.apply_rubric_overrides(full, "diffusion_nft", exp["overrides"])
    pol = F.make_policy(tcfg)
    seen = []

    def stub(cfg, spec, out_dir, policy, log):
        seen.append((spec, policy.K, list(policy.ts), policy.lora_sha256()))
        return H.EvdStub()(cfg, spec, out_dir, policy, log)
    res = RV.run_base_evd(full, exp, tmp_path / "ext" / "T00_base", policy=pol, evd_fn=stub)
    assert seen == [("base", 40, time_grid(40, 3.0), pol.lora_sha256(pol.reference_state))]
    rec = C.read_json(tmp_path / "ext" / "T00_base" / "evd" / "EVD_COMPLETE.json")
    assert (rec["steps"], rec["shift"], rec["n_clips"]) == (40, 3.0, 2) and res["counts"] == {"clips": 2}
    with pytest.raises(Exception, match="sampler"):
        RV.run_base_evd(full, exp, tmp_path / "ext" / "T00_b2", policy=F.make_policy(full), evd_fn=stub)
    with pytest.raises(ValueError, match="accepts only"):
        RV.run_base_evd(full, dict(exp, overrides={"lora.r": 32}), tmp_path / "ext" / "T00_b3", policy=pol)


# ---------------------------------------------------------------------------------------------------- gate
def test_effective_displacement_matches_dense():
    from ext.rubric_gate import effective_displacement
    g = torch.Generator().manual_seed(1)
    lora = {}
    dense = 0.0
    for m in ("a.q_proj", "b.v_proj"):
        A, B = torch.randn(4, 16, generator=g), torch.randn(12, 4, generator=g)
        lora[f"{m}.lora_A.default.weight"], lora[f"{m}.lora_B.default.weight"] = A, B
        dense += float(((2.0 * B.double() @ A.double()) ** 2).sum())
    assert math.isclose(effective_displacement(lora, 2.0), math.sqrt(dense), rel_tol=1e-12)
    with pytest.raises(ValueError):
        effective_displacement({"x.lora_A.w": torch.zeros(1, 1)}, 1.0)


def _gate_tree(root: Path, *, b_scale=1e-3, refdev=2e-4, clap_shift_ema=0.0, pilot_state="PASS", base_n=100,
               gpu="GPU X", shift=3.0):
    """Synthetic accepted pilot / Base outputs in the layout rubric_variant / rubric_base_evd write (engineering)."""
    pilot, base = root / "ext" / "PIL", root / "ext" / "BAS"
    rd = pilot / "run"
    ck = rd / "checkpoints" / "round_025"
    ck.mkdir(parents=True)
    g = torch.Generator().manual_seed(0)
    lora = {}
    for m in range(3):
        lora[f"m{m}.q_proj.lora_A.default.weight"] = torch.randn(2, 8, generator=g)
        lora[f"m{m}.q_proj.lora_B.default.weight"] = b_scale * torch.randn(8, 2, generator=g)
    torch.save({"lora": lora, "fingerprint": "f" * 64}, ck / "state.pt")
    sha = C.sha256_file(ck / "state.pt")
    C.write_json(ck / "META.json", {"round": 25, "state_sha256": sha})
    (rd / "resolved_config.yaml").write_text(f"# resolved; train fingerprint = {'f' * 64}\n" + yaml.safe_dump(
        {"train": {"lora": {"r": 2, "alpha": 4}, "acestep": {"steps": 40, "shift": shift}}}), encoding="utf-8")
    C.write_json(rd / "STATUS.json", {"state": "PASS", "rounds_done": 25, "optimizer_steps": 25,
                                      "checkpoints": {"round_025": sha}})
    C.write_csv(rd / "training_log.csv", [{"round": r, "reference_deviation": refdev} for r in range(1, 26)],
                ["round", "reference_deviation"])
    C.write_json(pilot / "STATUS.json", {"state": pilot_state, "mock_rm": False, "limited": False, "failed": [],
                                         "gpu": gpu, "result": {"eval_weights": {"primary": "ema", "second": "raw"}}})
    C.write_json(base / "STATUS.json", {"state": "PASS", "mock_rm": False, "limited": False, "failed": [], "gpu": gpu})

    def evd(out, sub, weights, clap_shift, n):
        ed = out / sub
        ed.mkdir(parents=True, exist_ok=True)
        rows = [{"prompt_id": f"d{j:03d}", "k": 0, "model": "M", "cfg_scale": 1.0, "steps": 40, "m3": 0.1 * j,
                 "clap": 0.3 + clap_shift, "kl_passt": 1.0} for j in range(n)]
        C.write_csv(ed / "per_clip.csv", rows, list(rows[0]))
        C.write_json(ed / "set_metrics.json", {"evd|M|cfg1|s40": {"fad": 5.0, "n_prompts": n}})
        C.write_json(ed / "EVD_COMPLETE.json", {
            "weights": weights, "steps": 40, "shift": 3.0,
            "per_clip_path": (ed / "per_clip.csv").relative_to(out).as_posix(),
            "per_clip_sha256": C.sha256_file(ed / "per_clip.csv"),
            "set_metrics_path": (ed / "set_metrics.json").relative_to(out).as_posix(),
            "set_metrics_sha256": C.sha256_file(ed / "set_metrics.json")})
    evd(pilot, "run/evd", "ema", clap_shift_ema, 100)
    evd(pilot, "run/evd_raw", "raw", 0.0, 100)
    evd(base, "evd", "initial LoRA (B = 0)", 0.0, base_n)
    return "PIL", "BAS"


@pytest.mark.parametrize("kw,decision,bad", [
    ({}, "PASS", None),
    ({"b_scale": 1.0}, "NOT_QUALIFIED", "G2_drift"),
    ({"refdev": 1e-3}, "NOT_QUALIFIED", "G3_onpolicy_refdev"),
    ({"clap_shift_ema": -0.05}, "NOT_QUALIFIED", "G4_quality"),
    ({"pilot_state": "FAIL"}, "INVALID_INPUT", "PIL_not_accepted"),
    ({"base_n": 99}, "INVALID_INPUT", "cohort_not_paired_d100"),
    ({"shift": 1.0}, "INVALID_INPUT", "sampler_differs")])
def test_pilot_gate_decisions(tmp_path, kw, decision, bad):
    from ext import rubric_gate as RG
    pil, bas = _gate_tree(tmp_path, **kw)
    rec = RG.evaluate(tmp_path, pil, bas)
    assert rec["decision"] == decision, rec
    if decision == "NOT_QUALIFIED":
        assert not rec["items"][bad]["pass"] and sum(not v["pass"] for v in rec["items"].values()) == 1
    elif decision == "INVALID_INPUT":
        assert bad in rec["problems"]
    cfg = C.with_root(C.load_config(root=tmp_path), tmp_path)
    res = RG.run(cfg, {"id": "G", "type": "rubric_pilot_gate", "pilot": pil, "base_evd": bas}, tmp_path / "ext" / "G")
    want = {"PASS": [], "NOT_QUALIFIED": ["scientific_gate_not_qualified"]}.get(decision)
    assert res["failed"] == (want if want is not None else [f"gate_input_{x}" for x in rec["problems"]])
    assert C.read_json(tmp_path / "ext" / "G" / "RUBRIC_GATE.json")["decision"] == decision


def test_gate_refuses_a_wrong_expected_block(tmp_path):
    from ext import rubric_gate as RG
    pil, bas = _gate_tree(tmp_path)
    cfg = C.with_root(C.load_config(root=tmp_path), tmp_path)
    with pytest.raises(ValueError, match="gate_items"):
        RG.run(cfg, {"id": "G", "type": "rubric_pilot_gate", "pilot": pil, "base_evd": bas,
                     "expected": {"gate_items": 3}}, tmp_path / "ext" / "G")


def test_limit_checks_are_never_vacuous(tmp_path):
    RV = _rv()
    rd = tmp_path / "run"
    (rd / "evd").mkdir(parents=True)
    p = {"run_dir": rd, "evd_dir": rd / "evd", "evd_alt_dir": None}
    lim = {"limits": {"trainer_vram_reserved_gb": 15.0, "gpu_used_gb": 15.5}}
    assert RV._limit_checks(p, {}) == []
    assert RV._limit_checks(p, lim) == ["limit_trainer_vram_reserved_gb_not_measured", "limit_gpu_used_gb_not_measured"]
    C.write_csv(rd / "resources.csv", [{"round": 1, "peak_vram_reserved_gb": 11.0, "gpu_used_gb": 12.0}],
                ["round", "peak_vram_reserved_gb", "gpu_used_gb"])
    assert RV._limit_checks(p, lim) == []
    C.write_json(rd / "evd" / "EVD_COMPLETE.json", {"peak_vram_gb": 15.2})              # EVD peak counts too
    assert RV._limit_checks(p, lim) == ["limit_trainer_vram_reserved_gb"]
    with pytest.raises(ValueError, match="limits key"):
        RV._limit_checks(p, {"limits": {"vram": 1}})


@needs_gcca
def test_f2_gaussian_built_policy_cannot_serve_a_kaiming_config(monkeypatch, tmp_path):
    from algorithms import NonRetryableError
    RV = _rv()
    pol, _ = _rubric_policy(monkeypatch, tmp_path, {"lora.init": "gaussian"})
    full = C.load_config(root=tmp_path)
    assert any("gaussian" in x for x in RV.rubric_policy_problems(pol, full))
    with pytest.raises(NonRetryableError):
        RV.rubric_reset_policy(pol, full, 42)


def test_gate_thresholds_are_the_preregistered_ones():
    from ext import rubric_gate as RG
    assert (RG.PILOT_ROUNDS, RG.BUDGET_ROUNDS, RG.D_EDGE, RG.REFDEV_WINDOW, RG.REFDEV_MAX) == \
        (25, 125, 3.314, (16, 25), 9.14e-4)
    doc = (EXPR4 / "ext" / "docs" / "PHASE2X_RUBRIC_PREREG.md").read_text(encoding="utf-8")
    for s in ("3.314", "9.14e-4", "16-25", "-0.01", "+0.5", "+0.05"):
        assert s in doc, s
