"""ACE-Step v1 Flow-SDE DDPO (algorithms/policy_v1_ddpo.py; ext/train_variant ddpo + backend acestep_v1), CPU: fake v1
models (tests/v1_fakes.py) through the real policy code, GCCA's bound Flow-SDE functions, algorithms/ddpo.py and the
ExtTrainer. Every YAML that existed at the base commit must resolve byte-identically (same train fingerprint and same
canonical resolved train section, tests/data/v1ddpo_baseline_resolution.json, generated at b1ba8eb with
resolution_records below). PHASE2X_V1DDPO_PREREG.md / PHASE2X_V1DDPO_IMPL.md. NOT results."""
import hashlib
import json
import math
import re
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
NEW_IDS = ["P2_V1D_smoke", "P2_V1D_ddpo_formal_s42", "P2_V1D_ddpo_formal_s43", "P2_V1D_ddpo_formal_s44"]
BARRIER = ["P3X_TEST_R0_s44", "P3X_TEST_R1_s44", "P3X_TEST_R2_s44"]
CAPTION = "calm piano melody"


def resolution_records(full: dict, exp_dir: Path) -> dict:
    """{key: [train fingerprint, sha256 of the canonical resolved train section]} for the formal config, the formal
    DDPO / NFT resolutions (no override) and every YAML that resolves through ext/train_variant.apply_overrides
    (train_variant items and their smoke variants, p3_train items through ext/p3_train.P3_OVERRIDES)."""
    from ext import train_variant as TV
    from ext import p3_train as P3

    def rec(tcfg):
        return [C.train_fingerprint(tcfg), hashlib.sha256(C.canonical(tcfg["train"])).hexdigest()]

    out = {"formal": rec(full), "formal_ddpo": rec(TV.apply_overrides(full, "ddpo", {}, n_train=200)),
           "formal_nft": rec(TV.apply_overrides(full, "diffusion_nft", {}, n_train=200))}
    for p in sorted(exp_dir.glob("*.yaml")):
        e = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if e.get("type") == "train_variant":
            vs = [(f"{p.stem}/{v.get('name')}", v) for v in e["variants"]] if e.get("variants") else [(p.stem, e)]
            for key, v in vs:
                out[key] = rec(TV.apply_overrides(full, TV._method(v), v.get("overrides") or {}, n_train=200))
        elif e.get("type") == "p3_train":
            s = int(e.get("seed", 42))
            ov = dict(P3.P3_OVERRIDES) if s == 42 else dict(P3.P3_OVERRIDES, seed=s)
            out[p.stem] = rec(TV.apply_overrides(full, "diffusion_nft", ov, n_train=200))
    return out


def make_ddpo_policy(cfg: dict, n_blocks: int = 2, seed: int | None = None, ddpo: dict | None = None):
    from algorithms import policy_v1_ddpo as V1D
    tc = V1C.v1_train_section(cfg["train"])
    if seed is not None:
        tc["lora"]["init_seed"] = seed
    if ddpo:
        tc["ddpo"] = dict(tc["ddpo"], **ddpo)
    return V1D.ExprV1DDPOPolicy(tc, cfg["duration_s"], cfg["sample_rate"], cfg["lyrics"], cfg["instrumental"],
                                device="cpu", parts=VF.parts(n_blocks))


@pytest.fixture
def cfg(tmp_path):
    return C.load_config(root=tmp_path)


@pytest.fixture
def tree(tmp_path_factory, tmp_path, monkeypatch):
    base = tmp_path_factory.getbasetemp() / "ext_train_formal"
    base.mkdir(exist_ok=True)
    return H.formal_tree(base, monkeypatch, tmp_path)


def _sde_reference(k: int, a: float, x: torch.Tensor, v: torch.Tensor):
    """Flow-SDE transition of the prereg written out independently (fp64)."""
    ts = V1C.TS50
    t, tn = ts[k], ts[k + 1]
    dt = tn - t
    s = a * math.sqrt(t / (1.0 - (ts[1] if t >= 1.0 else t)))
    mean = x.double() * (1 + s ** 2 / (2 * t) * dt) + v.double() * (1 + s ** 2 * (1 - t) / (2 * t)) * dt
    return mean, s * math.sqrt(-dt)


# ---------------------------------------------------------------------------------------------------- policy
def test_trajectory_shapes_and_dtypes(cfg):
    from algorithms.ddpo import ddpo_rollout
    from gcca.ace_step.policy import GuidedPolicy
    pol = make_ddpo_policy(cfg)
    assert pol.K == 50 and pol.ts == V1C.TS50 and pol.noise_level == 0.7 and pol.transition_type == "flow_sde"
    tr = ddpo_rollout(pol, CAPTION, 1234)                                     # the formal trainer's call
    assert tr.xs.shape == (51, 108, 128) and tr.xs.dtype == torch.float32 and tr.xs.device.type == "cpu"
    assert list(tr.timesteps) == pol.ts == V1C.TS50
    assert len(tr.stds) == 50 and all(isinstance(s, float) and math.isfinite(s) and s > 0 for s in tr.stds)
    assert tr.stds[0] == pytest.approx(0.7, rel=1e-12)                       # std_0 = a for any grid with ts[0] = 1
    assert tr.stds == [_sde_reference(k, 0.7, torch.zeros(1), torch.zeros(1))[1] for k in range(50)]
    assert tr.logp_joint.shape == (50,) and tr.logp_joint.dtype == torch.float64 and torch.isfinite(tr.logp_joint).all()
    assert tr.logp_blocks.shape == (50, 10) and tr.logp_blocks.dtype == torch.float64
    assert torch.allclose(tr.logp_blocks.sum(1), tr.logp_joint, rtol=1e-12, atol=0)
    assert tr.audio.shape == (2, 480000) and tr.audio.dtype == torch.float32 and tr.sample_rate == 48000
    assert pol.last_decode_samples == 481489 and set(tr.cond) == {"enc", "enc_m"}
    assert tr.seed == 1234 and tr.noise_seed == GuidedPolicy.noise_seed(1234) != 1234
    drawn, draw = [], pol.randn                                               # x_0 = the v1 ODE sampler's own draw:
    pol.randn = lambda **kw: drawn.append(draw(**kw)) or drawn[-1]            # captured inside policy_v1._sample_latent
    pol.sample(CAPTION, [1234], old=False)
    pol.randn = draw
    assert len(drawn) == 1 and torch.equal(tr.xs[0], V1C.seq_from_latent(drawn[0]).float()[0])
    out = pol.log_probability(tr, 7)
    assert len(out) == 4 and out[0].shape == (1, 10) and out[0].dtype == torch.float64
    assert out[1].shape == (1,) and out[1].dtype == torch.float64 and out[1].requires_grad
    assert out[2].shape == (1, 108, 128) and out[2].dtype == torch.float32 and out[2].requires_grad
    assert out[3].shape == (1, 108, 128) and out[3].dtype == torch.float32
    mean, std = pol.transition(tr.xs[7][None], out[3].detach(), 7)
    assert isinstance(std, float) and std == tr.stds[7] and torch.equal(mean, out[2].detach())
    ident = pol.identity()
    assert ident["ddpo_rollout"]["noise_level"] == 0.7 and "policy_v1_ddpo_py_sha256" in ident["code"]
    assert ident["code"]["policy_v1_py_sha256"] and ident["backend"] == "acestep_v1"
    with pytest.raises(IndexError):
        pol.log_probability(tr, 50)


def test_transition_and_logprob_are_the_analytic_gaussian(cfg):
    pol = make_ddpo_policy(cfg)
    tr = pol.trajectory(CAPTION, 7)
    cond = tr.cond
    for k in (0, 1, 24, 48, 49):
        x = tr.xs[k][None]
        with torch.no_grad():
            v = pol.velocity(x, torch.tensor([pol.ts[k]]), cond)
            mean, std = pol.transition(x, v, k)
        ref_mean, ref_std = _sde_reference(k, 0.7, x, v)
        assert std == ref_std and torch.allclose(mean.double(), ref_mean, rtol=1e-6, atol=1e-6), k
        a = tr.xs[k + 1][None]
        dens = torch.distributions.Normal(mean.double(), std).log_prob(a.double()).sum()
        assert abs(float(tr.logp_joint[k]) - float(dens)) <= 1e-6 * abs(float(dens)), k     # fp32 elements, fp64 sum
        _, joint, mean_r, _ = pol.log_probability(tr, k)
        assert float(joint[0].detach()) == float(tr.logp_joint[k]) and torch.equal(mean_r.detach(), mean), k   # CPU: bitwise


def test_zero_noise_drift_is_the_v1_euler_step(cfg):
    """At noise level 0 the Flow-SDE mean is x + v dt: the upstream v1 scheduler step (omega 0) on the same grid."""
    pol = make_ddpo_policy(cfg)
    sched = VF.FakeScheduler(1000, 3.0)
    sched.set_timesteps(50)
    g = torch.Generator().manual_seed(0)
    pol.noise_level = 0.0
    for k in (0, 10, 37, 49):
        x, v = torch.randn(1, 108, 128, generator=g), torch.randn(1, 108, 128, generator=g)
        mean, std = pol.transition(x, v, k)
        sched._i = k
        euler = sched.step(V1C.latent_from_seq(v), sched.timesteps[k], V1C.latent_from_seq(x), omega=0.0)[0]
        assert std == 0.0 and torch.allclose(mean, V1C.seq_from_latent(euler), rtol=1e-6, atol=1e-6), k


def test_replay_with_recorded_noise_reproduces_the_trajectory(cfg):
    from algorithms import ddpo as D
    pol = make_ddpo_policy(cfg)
    tr = pol.trajectory(CAPTION, 11)
    eps = pol.replay_noise(tr)
    assert eps.shape == (50, 108, 128) and eps.dtype == torch.float32
    with torch.no_grad():
        for k in range(50):
            _, _, mean, v = pol.log_probability(tr, k)
            _, std = pol.transition(tr.xs[k][None], v, k)
            assert std == tr.stds[k] and torch.equal((mean + std * eps[k][None])[0], tr.xs[k + 1]), k
    again = pol.trajectory(CAPTION, 11)
    assert torch.equal(again.xs, tr.xs) and torch.equal(again.logp_joint, tr.logp_joint) and torch.equal(again.audio, tr.audio)
    other = pol.trajectory(CAPTION, 12)
    assert not torch.equal(other.xs[0], tr.xs[0]) and not torch.equal(other.xs[1:], tr.xs[1:])
    # the formal update on v1 trajectories: replay checks pass exactly on CPU, one optimizer step
    tr2 = pol.trajectory("fast drums", 13)
    opt = torch.optim.AdamW(pol.lora_params, lr=1e-3)
    frozen, before = pol.frozen_hashes(), pol.capture()
    m = D.ddpo_update(pol, opt, [tr, tr2], [[0, 49], [17, 31]], [1.0, -1.0], cfg["train"]["ddpo"], 5.0, 1.0, 1)
    assert m["logprob_check_max"] == 0.0 and m["ddpo_parity_events"] == 0 and m["ddpo_first_pass_max"] == 0.0
    assert m["ddpo_mean_gap_max"] < 1e-3                                       # fp32 rounding of (mean + std eps) - std eps
    assert m["backward_calls"] == 4 and m["optimizer_steps"] == 1 and math.isfinite(m["grad_norm"]) and m["grad_norm"] > 0
    assert m["ddpo_kl"] == 0.0                                                 # first update: current LoRA = reference
    assert pol.lora_sha256() != pol.lora_sha256(before) and pol.frozen_hashes() == frozen
    bad = type(tr)(**{**tr.__dict__, "stds": [s * (1 + 1e-9) for s in tr.stds]})
    with pytest.raises(D.ReplayError, match="std"):
        D.ddpo_update(pol, opt, [bad, tr2], [[3], [4]], [1.0, -1.0], cfg["train"]["ddpo"], 5.0, 1.0, 2)
    worse = type(tr)(**{**tr.__dict__, "timesteps": [*tr.timesteps[:-1], 1e-6]})
    with pytest.raises(D.ReplayError, match="time grid"):
        D.ddpo_update(pol, opt, [worse, tr2], [[3], [4]], [1.0, -1.0], cfg["train"]["ddpo"], 5.0, 1.0, 2)


def test_policy_guards(cfg):
    with pytest.raises(ValueError, match="flow_sde"):
        make_ddpo_policy(cfg, ddpo={"transition": "ace_renoise"})
    for bad in (0.0, -0.7, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="noise_level"):
            make_ddpo_policy(cfg, ddpo={"noise_level": bad})
    pol = make_ddpo_policy(cfg)
    with pytest.raises(NotImplementedError):                                  # the v1 NFT policy itself is unchanged
        VF.make_v1_policy(cfg, n_blocks=2).trajectory("x", 1)
    with pytest.raises(RuntimeError, match="Flow-SDE grid"):
        pol.ts = [0.5, *pol.ts[1:]]
        pol.trajectory("x", 1)


# ---------------------------------------------------------------------------------------------------- config
def test_existing_yamls_resolve_byte_identically(tmp_path):
    from ext import train_variant as TV
    gold = json.loads((HERE / "data" / "v1ddpo_baseline_resolution.json").read_text(encoding="utf-8"))
    assert gold["base_commit"] == "b1ba8eb" and gold["n"] == len(gold["records"]) == 175
    full = C.load_config(root=tmp_path)
    got = resolution_records(full, EXP)
    for key in ("formal", "formal_ddpo", "formal_nft", "P2_DDPO_kl02", "P2_DDPO_formal_s43_u600", "P2_V1_nft_formal_s42",
                "P3X_R0_s43_S1"):                                             # required named cases (rule 4)
        assert got[key] == gold["records"][key], key
    assert {k: got.get(k) for k in gold["records"]} == gold["records"]
    later = ("P2_RSF_", "P2_XM_", "P2X_AR2_", "P2X_REG_", "P2X_RUB_", "P2_RSL_",   # YAMLs added after the golden commit (waves 26f / 26g / 26i / 26l)
             "SFT_NFT_", "SFT_DDPO_", "SFT_SMK_tv",                                 # wave 28 (SFT generator; tests/test_w28_sft.py)
             "W29_", "SHUF_NFT_", "W32_",                                           # waves 29, 31, 32 (their own tests)
             "W33_E2B_M0_", "FLIP_NFT_",                                            # wave 33b, F2 (tests/test_reward_head.py, test_f12_items.py)
             "RD_", "RD50_",                                                        # RD1 (tests/test_rd1_trainer.py)
             "P2_Q4_high_weak_s45_u200", "P2_Q4_high_weak_s46_u200", "P2_Q4_high_weak_s47_u200")   # S6 (tests/test_s6_items.py)
    extra = sorted(k for k in set(got) - set(gold["records"]) if not k.startswith(later))
    assert extra == sorted(["P2_V1D_smoke/v1d_ddpo3", *NEW_IDS[1:]])
    f = TV.apply_overrides(full, "ddpo", {}, n_train=200)
    assert f["train"] == full["train"] and "ext" not in f["train"]            # formal DDPO: no override, no ext block


def test_v1_ddpo_overrides(cfg):
    from ext import train_variant as TV
    d = TV.apply_overrides(cfg, "ddpo", {"backend": "acestep_v1"}, n_train=200)
    tc = d["train"]
    assert tc["acestep"] == V1C.V1_ACESTEP and tc["lora"]["target_modules"] == V1C.LORA_TARGETS
    assert tc["ddpo"] == cfg["train"]["ddpo"] and tc["methods"] == cfg["train"]["methods"]
    assert tc["ext"] == {"backend": "acestep_v1", "changed": ["backend"]}
    assert TV.expected_counts(d) == TV.expected_counts(cfg)
    s = TV.apply_overrides(cfg, "ddpo", {"backend": "acestep_v1", "seed": 43, "rounds": 300, "prompt_order": "repeat",
                                         "kl_beta": 0.02, "learning_rate": 3e-4}, n_train=200)
    assert s["train"]["lora"]["init_seed"] == 43 and s["train"]["ddpo"]["kl_beta"] == 0.02
    assert s["train"]["methods"]["ddpo"]["learning_rate"] == 3e-4 and s["train"]["rounds"] == 300
    for k, v in (("advantage", "rank"), ("adaptive_reference", {"delta": 0.01}), ("timestep_sampling", "stratified"),
                 ("group_size", 8), ("train_timesteps_per_sample", 8), ("prompts_per_round", 2),
                 ("ema", {"decay": 0.9}), ("reward_correction", {})):
        with pytest.raises(ValueError, match="with ddpo cannot be combined"):
            TV.apply_overrides(cfg, "ddpo", {"backend": "acestep_v1", k: v})
    with pytest.raises(ValueError, match="cannot be combined"):              # the NFT v1 refusals are unchanged
        TV.apply_overrides(cfg, "diffusion_nft", {"backend": "acestep_v1", "ema": {"decay": 0.9}})
    pol = make_ddpo_policy(cfg)
    assert TV.policy_config_problems(pol, d) == []
    pol.noise_level = 0.5
    assert any("Flow-SDE" in x for x in TV.policy_config_problems(pol, d))


def test_digests_do_not_depend_on_the_new_module_unconditionally():
    import train as T
    from ext import run_ext as R
    from ext import train_variant as TV
    name = "algorithms/policy_v1_ddpo.py"
    assert name not in T.code_record() and name not in TV.ext_code_record()
    assert name not in R.CODE_FILES and all(name not in v for v in R.TRAINER_CODE.values())


# ---------------------------------------------------------------------------------------------------- trainer
def test_v1_ddpo_run_through_ext_trainer(tree, monkeypatch):
    from algorithms import policy_v1 as V1
    from algorithms import policy_v1_ddpo as V1D
    from ext import train_variant as TV
    cfg, _ = tree
    pol = make_ddpo_policy(cfg)
    built = []
    monkeypatch.setattr(V1D, "build_policy_v1_ddpo", lambda c, device="cuda": built.append(c) or pol)
    out = C.root(cfg) / "ext" / "V1D_e2e"
    st = TV.run(cfg, H.exp("V1D_e2e", "ddpo", {"backend": "acestep_v1", "rounds": 2}), out, reward=RW.MockReward(),
                evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    assert len(built) == 1 and built[0]["train"]["ext"]["backend"] == "acestep_v1"
    assert built[0]["train"]["ddpo"] == cfg["train"]["ddpo"] and built[0]["train"]["acestep"] == V1C.V1_ACESTEP
    rd = out / "run"
    assert C.read_json(rd / "val" / "round_000" / "COMPLETE.json")["backend"] == "acestep_v1"
    sd = torch.load(rd / "checkpoints" / "round_002" / "state.pt", map_location="cpu", weights_only=False)
    assert sd["method"] == "ddpo"
    assert {"algorithms/policy_v1.py", "algorithms/v1_config.py", "algorithms/policy_v1_ddpo.py"} <= set(sd["code_sha256"])
    ident = C.read_json(rd / "STATUS.json")["policy"]
    assert ident["backend"] == "acestep_v1" and ident["ddpo_rollout"]["transition"] == "flow_sde"
    log = C.read_csv(rd / "training_log.csv")
    assert len(log) == 2 and all(int(r["backward_calls"]) == 16 for r in log)
    assert all(float(r["logprob_check_max"]) == 0.0 and int(float(r["ddpo_parity_events"])) == 0 and
               float(r["ddpo_first_pass_max"]) == 0.0 and r["method"] == "ddpo" for r in log)
    assert st["counts"] == st["expected"] and st["counts"]["backward_calls"] == 32
    # the v1 NFT path keeps its own builder and a code record without the DDPO module
    monkeypatch.setattr(V1, "build_policy_v1", lambda c, device="cuda": (_ for _ in ()).throw(LookupError("nft builder")))
    with pytest.raises(LookupError, match="nft builder"):
        TV.run(cfg, H.exp("V1N_route", "nft", {"backend": "acestep_v1", "rounds": 1}), C.root(cfg) / "ext" / "V1N_route",
               reward=RW.MockReward(), evd_fn=H.EvdStub())

    def record(x, method):
        t = object.__new__(TV.ExtTrainer)
        t.x, t.method, t.rc = x, method, None
        return TV.ExtTrainer._code_record(t)
    v1n, v1d = record({"backend": "acestep_v1"}, "diffusion_nft"), record({"backend": "acestep_v1"}, "ddpo")
    assert "algorithms/policy_v1.py" in v1n and "algorithms/policy_v1_ddpo.py" not in v1n
    assert v1n == {**TV.ext_code_record(), **V1.code_record()}               # the v1 NFT record is the pre-change one
    assert v1d == {**v1n, **V1D.code_record()} and set(V1D.code_record()) == {"algorithms/policy_v1_ddpo.py"}
    assert record({}, "ddpo") == record({}, "diffusion_nft") == TV.ext_code_record()   # 1.5 paths: no v1 entries


def test_v1_ddpo_smoke_yaml_through_run_smoke(tree, monkeypatch):
    from algorithms import policy_v1_ddpo as V1D
    from ext import run_ext as R
    from ext import train_variant as TV
    cfg, _ = tree
    pol = make_ddpo_policy(cfg)
    built = []
    monkeypatch.setattr(V1D, "build_policy_v1_ddpo", lambda c, device="cuda": built.append(c) or pol)
    e = R.load_experiment("P2_V1D_smoke")
    res = TV.run_smoke(cfg, e, C.root(cfg) / "ext" / "P2_V1D_smoke", C.Log(C.root(cfg) / "v1d.log"), reward=RW.MockReward())
    assert res["state"] == "PASS", res["failed"]
    ch = res["extra"]["checks"]
    assert ch["v1d_ddpo3_resume_restores_state"] is True and ch["v1d_ddpo3_ddpo_parity_events_le_max"] is True
    assert ch["v1d_ddpo3_counts"] and ch["v1d_ddpo3_run_verified"] and ch["v1d_ddpo3_grad_finite_nonzero"]
    assert len(built) == 1 and built[0]["train"]["lora"]["init_seed"] == 42
    rep = C.read_json(C.root(cfg) / "ext" / "P2_V1D_smoke" / "SMOKE_REPORT.json")["variants"]["v1d_ddpo3"]
    assert rep["ddpo_parity_events"] == 0 and rep["ddpo_logprob_check_max"] == 0.0 and rep["method"] == "ddpo"
    mixed = dict(e, variants=[*e["variants"], {"name": "x", "method": "ddpo", "overrides": {"rounds": 3}}])
    with pytest.raises(ValueError, match="mix"):
        TV.run_smoke(cfg, mixed, C.root(cfg) / "ext" / "MIX", print, policy=pol, reward=RW.MockReward())
    gated = dict(e, variants=[{"name": "n", "method": "diffusion_nft", "overrides": {"backend": "acestep_v1", "rounds": 3}}])
    with pytest.raises(ValueError, match="ddpo_gates"):
        TV.run_smoke(cfg, gated, C.root(cfg) / "ext" / "GATED", print, policy=pol, reward=RW.MockReward())


# ---------------------------------------------------------------------------------------------------- YAMLs
def test_v1d_yamls(tmp_path):
    from ext import run_ext as R
    from ext import train_variant as TV
    full = C.load_config(root=tmp_path)
    stems = {p.stem for p in EXP.glob("*.yaml")}
    order = json.loads((EXP / "ORDER.json").read_text(encoding="utf-8"))
    old = (stems - set(NEW_IDS)) | {x["exp_prefix"] for x in order["items"]}
    assert set(BARRIER) <= stems
    for i in NEW_IDS:
        e = R.load_experiment(i)
        assert len(i) <= 48 and re.fullmatch(r"[A-Za-z0-9_]+", i) and not re.search(r"_r[2-9]$", i), i
        assert not [o for o in old | (set(NEW_IDS) - {i}) if o.startswith(i) or i.startswith(o)], i
        text = (EXP / f"{i}.yaml").read_text(encoding="utf-8")
        assert not re.search(r"/home/|/scratch/|/shared/|/mnt/|/Users/|[A-Za-z]:[\\/]|youtube|ytid", text, re.I), i
        c = e["controller"]
        assert set(c) == {"lane", "priority", "minutes", "mem_gb", "cpus", "after", "after_ended"}
        assert c["lane"] == 0 and c["after_ended"] == BARRIER
        assert c["priority"] == {"P2_V1D_smoke": 152, "P2_V1D_ddpo_formal_s42": 153, "P2_V1D_ddpo_formal_s43": 154,
                                 "P2_V1D_ddpo_formal_s44": 155}[i]          # wave 26h priorities (after P2_XM_*)
        assert c["minutes"] == 3 * e["minutes_estimate"] and c["minutes"] <= 600 and c["mem_gb"] <= 100 and c["cpus"] <= 16
        assert e["type"] == "train_variant" and e["question"]
    s = R.load_experiment("P2_V1D_smoke")
    assert s["controller"]["after"] == ["P2_V1_smoke_5090"] and s["ddpo_gates"] == {"parity_events_max": 0}
    assert [v["overrides"] for v in s["variants"]] == [{"backend": "acestep_v1", "rounds": 3}]
    assert s["variants"][0]["method"] == "ddpo" and s["variants"][0]["resume_test"] is True and not s["variants"][0].get("evd")
    for i, seed in zip(NEW_IDS[1:], (42, 43, 44)):
        e = R.load_experiment(i)
        p = TV.plan(dict(full, ext=e), e, tmp_path / i)                      # YAML `expected` == resolved plan
        tc = p["cfg"]["train"]
        assert p["method"] == "ddpo" and tc["acestep"] == V1C.V1_ACESTEP and tc["rounds"] == 200
        assert tc["ddpo"] == full["train"]["ddpo"] and tc["methods"]["ddpo"]["learning_rate"] == 6e-4
        assert tc["lora"]["init_seed"] == seed and (tc["ext"].get("seed") == seed if seed != 42 else "seed" not in tc["ext"])
        assert e["expected"]["backward_calls"] == 3200 and e["expected"]["evd"] is True
        want = ["P2_V1D_smoke", "P2_V1_smoke_5090", "P2_V1_base_evd"] if seed == 42 else \
            ["P2_V1D_ddpo_formal_s42", "P2_V1D_smoke", "P2_V1_base_evd"]
        assert e["controller"]["after"] == want
