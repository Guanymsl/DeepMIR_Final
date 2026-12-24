"""Extension training variants (ext/train_variant.py), CPU: fake policy + mock reward through the real Trainer.
Phase A: no override = the formal run bit for bit; overrides; round-0 reuse read-only; resume; STATUS always rewritten.
NOT results."""
import sys
import time

import pytest
import torch

import test_ext_train_helpers as H

pytestmark = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")

import common as C  # noqa: E402
import reward as RW  # noqa: E402

FORMAL_FP_FULL = "6dd49a6579ead421db8e3b4de317fa193580565a8d3d193a1c026531c6f825b9"   # VERIFY_FINAL_REPORT 6dd49a65
# Formal path before the extension hooks (train.py / algorithms at the PASS state), recorded on this platform with
# the session's formal mini tree: sha256 of the training-log rows (timing columns removed) and of the round-3 LoRA.
PRE_HOOK_REFERENCE = {
    ("2.7.1+cu126", "win32"): {
        "small_config_fingerprint": "7605f242e98e210339c31ab8f995da3dd11ee824e2dc9435e94ded1609d93d45",
        "ddpo": ("afe7dda83ac82e37792cb4311756bb587e3e9b082f5a7b6d6ede81ab207f4590",
                 "033f1ff179c3be0f5c4402cfbfe3fb40f14a31e833cb941b7679cb101d5207e9",
                 "91605b0a8c0fffeb3dce1d84d3690913b7c116f95866e568714874e667f6aeb7"),
        "diffusion_nft": ("39ac84f1eff8011cc3b06b8461c74a5e1173b080d6669cdab64a01a2ffed1fcc",
                          "b46990ffcf644b6a79555048afe484a67cd9dd9a92d842b435d74910edd72ccd",
                          "9773e024f771ff0124e66687bcb61f45f9158667325786adbda79cd122ba2b87")}}


@pytest.fixture
def tree(tmp_path_factory, tmp_path, monkeypatch):
    base = tmp_path_factory.getbasetemp() / "ext_train_formal"
    base.mkdir(exist_ok=True)
    return H.formal_tree(base, monkeypatch, tmp_path)


def _tv():
    from ext import train_variant as TV
    return TV


def _log_sha(rows):
    import hashlib
    import json
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------------- resolution
def test_no_override_resolves_to_formal_config(tmp_path):
    TV = _tv()
    full = C.load_config(root=tmp_path)
    assert C.train_fingerprint(full) == FORMAL_FP_FULL
    for m in C.METHODS:
        tc = full["train"]
        noop = {"seed": 42, "learning_rate": tc["methods"][m]["learning_rate"], "rounds": 200, "group_size": 4,
                "train_timesteps_per_sample": 4, "advantage": "group_std", "prompt_order": "formal"}
        noop.update({"kl_beta": 0.04} if m == "ddpo" else {"nft.reference_coefficient": 1e-4})
        for ov in ({}, {"seed": 42}, noop):
            out = TV.apply_overrides(full, m, ov, n_train=200)
            assert out["train"] == full["train"] and "ext" not in out["train"]
            assert C.train_fingerprint(out) == FORMAL_FP_FULL
            assert {k: v for k, v in out.items() if k != "train"} == {k: v for k, v in full.items() if k != "train"}
        e = TV.expected_counts(TV.apply_overrides(full, m, {}, n_train=200))
        assert e == {"rounds": 200, "optimizer_steps": 200, "training_log_rows": 200, "backward_calls": 3200,
                     "generated_samples": 800, "checkpoints": [0, 50, 100, 150, 200],
                     "val_rounds": [0, 50, 100, 150, 200], "evd": True}


def test_overrides_resolve(tmp_path):
    TV = _tv()
    full = C.load_config(root=tmp_path)
    o = TV.apply_overrides(full, "ddpo", {"seed": 43}, n_train=200)
    assert o["train"]["lora"]["init_seed"] == 43 and o["train"]["ext"] == {"seed": 43, "changed": ["seed"]}
    assert o["seed"] == 42                                        # the experiment seed itself is unchanged
    assert C.train_fingerprint(o) != FORMAL_FP_FULL
    o = TV.apply_overrides(full, "ddpo", {"rounds": 400, "prompt_order": "repeat"}, n_train=200)
    assert o["train"]["checkpoint_rounds"] == [0, 50, 100, 150, 200, 400]
    assert o["train"]["ext"]["prompt_order"] == "repeat"
    o = TV.apply_overrides(full, "ddpo", {"rounds": 100}, n_train=200)
    assert o["train"]["checkpoint_rounds"] == [0, 50, 100] and "prompt_order" not in o["train"]["ext"]
    o = TV.apply_overrides(full, "ddpo", {"rounds": 120}, n_train=200)
    assert o["train"]["checkpoint_rounds"] == [0, 50, 100, 120]
    o = TV.apply_overrides(full, "diffusion_nft", {"nft.old_decay": "none", "nft.reference_coefficient": 0.1},
                           n_train=200)
    assert o["train"]["diffusion_nft"]["old_decay_type"] == 0
    assert o["train"]["diffusion_nft"]["reference_coefficient"] == 0.1
    e = TV.expected_counts(TV.apply_overrides(full, "ddpo", {"group_size": 16, "train_timesteps_per_sample": 2},
                                              n_train=200))
    assert e["backward_calls"] == 200 * 16 * 2 and e["generated_samples"] == 3200
    with pytest.raises(ValueError, match="prompt_order: repeat"):
        TV.apply_overrides(full, "ddpo", {"rounds": 400}, n_train=200)
    with pytest.raises(ValueError, match="applies to ddpo only"):
        TV.apply_overrides(full, "diffusion_nft", {"kl_beta": 0.0}, n_train=200)
    with pytest.raises(ValueError, match="unknown override"):
        TV.apply_overrides(full, "ddpo", {"clip": 3}, n_train=200)
    with pytest.raises(ValueError, match="offline only"):
        TV.apply_overrides(full, "ddpo", {"advantage": "loo"}, n_train=200)
    with pytest.raises(NotImplementedError):
        TV.apply_overrides(full, "ddpo", {"reward_lcb": 1.0}, n_train=200)
    ag = TV.apply_overrides(full, "diffusion_nft", {"adaptive_g": {}}, n_train=200)
    assert ag["train"]["group_size"] == 8 and ag["train"]["rounds"] == 400
    assert ag["train"]["checkpoint_rounds"] == [0, 50, 100, 150, 200]
    assert TV.expected_counts(ag)["generated_samples"] == 800 and TV.expected_counts(ag)["backward_calls"] == 3200


def test_first_round_seeds_timesteps_noise_formal(tree):
    """No override: the ExtTrainer hooks return the formal seeds / timesteps / noise seeds; a salt changes all three."""
    import train as T
    TV = _tv()
    cfg, pol = tree
    for m in C.METHODS:
        c = dict(cfg, _run_dir=str(cfg["root"] + "/ext/Z/run"))
        ft, et = T.Trainer(cfg, m, pol, RW.MockReward()), TV.ExtTrainer(c, m, pol, RW.MockReward())
        for r in (1, 2, 3):
            assert et.round_seeds(r) == ft.round_seeds(r) == [C.seed_for("expr4_train", r, k) for k in range(4)]
            assert et.timesteps(r) == ft.timesteps(r)
            ts = ft.timesteps(r)
            assert et.noise_seeds(r, ts) == ft.noise_seeds(r, ts)
        assert [x["sample_id"] for x in et.train_rows] == [x["sample_id"] for x in ft.train_rows]
        assert all(et.code[k] == v for k, v in ft.code.items()) and len(et.code) == len(ft.code) + 3
        salted = TV.apply_overrides(cfg, m, {"seed": 43})
        st = TV.ExtTrainer(dict(salted, _run_dir=str(cfg["root"] + "/ext/Z2/run")), m, pol, RW.MockReward())
        assert st.round_seeds(1) == [C.seed_for("expr4_train", "s43", 1, k) for k in range(4)]
        assert st.round_seeds(1) != ft.round_seeds(1) and st.timesteps(1) != ft.timesteps(1)


def test_formal_path_matches_pre_hook_reference(tree):
    """The formal Trainer after the hook refactor reproduces the recorded pre-refactor run bit for bit."""
    from algorithms.policy import state_sha256
    ref = PRE_HOOK_REFERENCE.get((torch.__version__, sys.platform))
    if ref is None:
        pytest.skip(f"no recorded reference for torch {torch.__version__} on {sys.platform}")
    cfg, _ = tree
    assert C.train_fingerprint(cfg) == ref["small_config_fingerprint"]
    for m in C.METHODS:
        rd = C.run_dir(cfg, m)
        sd = torch.load(rd / "checkpoints" / "round_003" / "state.pt", weights_only=False)
        got = (_log_sha(H.strip(C.read_csv(rd / "training_log.csv"))), state_sha256(sd["lora"]), state_sha256(sd["old_lora"]))
        assert got == ref[m], m


# ---------------------------------------------------------------------------------------------------- handler
@pytest.mark.parametrize("method", ["ddpo", "diffusion_nft"])
def test_ext_run_without_override_equals_formal_run(tree, method):
    import train as T
    TV = _tv()
    cfg, pol = tree
    root = C.root(cfg)
    before = H.snapshot(root / "runs") | {"data/" + k: v for k, v in H.snapshot(root / "data").items()}
    evd = H.EvdStub()
    out = root / "ext" / "T00_formal_like"
    st = TV.run(cfg, H.exp("T00_formal_like", method, {"seed": 42}), out, policy=pol, reward=RW.MockReward(), evd_fn=evd)
    assert st["state"] == "PASS", st["failed"]
    assert st["counts"] == st["expected"]
    assert st["counts"]["rounds"] == 3 and st["counts"]["backward_calls"] == 3 * 4 * 4
    assert st["counts"]["checkpoints"] == [0, 2, 3] and st["counts"]["evd"] is True
    assert st["train_fingerprint"] == st["formal_train_fingerprint"] == C.train_fingerprint(cfg)
    rd, fd = out / "run", C.run_dir(cfg, method)
    assert H.strip(C.read_csv(rd / "training_log.csv"), T.LOG_FIELDS) == H.strip(C.read_csv(fd / "training_log.csv"))
    for name in ("round_000", "round_002", "round_003"):
        a = torch.load(rd / "checkpoints" / name / "state.pt", weights_only=False)
        b = torch.load(fd / "checkpoints" / name / "state.pt", weights_only=False)
        assert all(torch.equal(a["lora"][k], b["lora"][k]) for k in a["lora"])
        assert all(torch.equal(a["old_lora"][k], b["old_lora"][k]) for k in a["old_lora"])
        assert a["fingerprint"] == b["fingerprint"]
    v_ext = {(r["round"], r["sample_id"]): r["wav_sha256"] for r in C.read_csv(rd / "val_m3.csv")}
    v_for = {(r["round"], r["sample_id"]): r["wav_sha256"] for r in C.read_csv(fd / "val_m3.csv")}
    assert v_ext == v_for
    r0 = C.read_json(rd / "val" / "round_000" / "COMPLETE.json")
    assert r0["reused_by_extension"] and r0["copied_from"] == "runs/_shared_round0/val/round_000"
    assert evd.calls and evd.calls[0]["spec"] == "ext:T00_formal_like:r003"
    assert evd.calls[0]["lora_sha256"] == C.read_json(rd / "checkpoints" / "round_003" / "META.json")["lora_sha256"]
    ext_st = C.read_json(out / "STATUS.json")
    assert ext_st["state"] == "PASS" and ext_st["stage"] == "ext:T00_formal_like" and not ext_st["mock_rm"]
    for k in ("experiment", "type", "failed", "counts", "expected", "started", "ended", "elapsed_s", "gpu",
              "peak_vram_gb", "peak_rss_gb", "resolved_config_sha256", "code_sha256", "notes"):
        assert k in ext_st
    after = H.snapshot(root / "runs") | {"data/" + k: v for k, v in H.snapshot(root / "data").items()}
    assert after == before                                     # runs/ and data/ untouched (content and mtime)


def test_status_rewritten_on_every_exit_path(tree):
    TV = _tv()
    cfg, pol = tree
    out = C.root(cfg) / "ext" / "T00_idem"
    e = H.exp("T00_idem", "ddpo", {"rounds": 2})
    st1 = TV.run(cfg, e, out, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st1["state"] == "PASS"
    log_m = (out / "run" / "training_log.csv").stat().st_mtime_ns
    s1 = (out / "STATUS.json").stat().st_mtime_ns
    time.sleep(1.1)
    evd = H.EvdStub()
    st2 = TV.run(cfg, e, out, policy=pol, reward=RW.MockReward(), evd_fn=evd)
    assert st2["state"] == "PASS" and not evd.calls              # nothing recomputed
    assert (out / "run" / "training_log.csv").stat().st_mtime_ns == log_m
    assert (out / "STATUS.json").stat().st_mtime_ns != s1 and st2["ended"] != st1["ended"]
    assert (out / "status_history").is_dir()
    # a damaged output is found by the re-verification (no silent PASS)
    pc = out / C.read_json(out / "run" / "evd" / "EVD_COMPLETE.json")["per_clip_path"]
    pc.write_text(pc.read_text() + "x\n")
    evd = H.EvdStub()
    st3 = TV.run(cfg, e, out, policy=pol, reward=RW.MockReward(), evd_fn=evd)
    assert st3["state"] == "PASS" and len(evd.calls) == 1        # EVD redone, training not
    # failure: STATUS FAIL with the error, exception re-raised
    out2 = C.root(cfg) / "ext" / "T00_fail"
    with pytest.raises(RuntimeError, match="EVD stub failure"):
        TV.run(cfg, H.exp("T00_fail", "ddpo", {"rounds": 1}), out2, policy=pol, reward=RW.MockReward(),
               evd_fn=H.EvdStub(fail=True))
    f = C.read_json(out2 / "STATUS.json")
    assert f["state"] == "FAIL" and f["failed"] == ["exception"] and "EVD stub failure" in f["error"]
    assert f["train_status"] == "PASS"                             # training itself finished and is kept


def test_round0_missing_fails_without_generating(tree):
    import shutil
    TV = _tv()
    cfg, pol = tree
    shutil.rmtree(C.root(cfg) / "runs" / "_shared_round0")
    out = C.root(cfg) / "ext" / "T00_r0"
    with pytest.raises(FileNotFoundError, match="shared round-0"):
        TV.run(cfg, H.exp("T00_r0", "ddpo", {"rounds": 1}), out, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert C.read_json(out / "STATUS.json")["state"] == "FAIL"
    assert not (C.root(cfg) / "runs" / "_shared_round0").exists()


def test_formal_config_mismatch_is_refused(tree):
    TV = _tv()
    cfg, pol = tree
    bad = C.with_root(cfg, C.root(cfg))
    bad["train"]["max_grad_norm"] = 2.0
    out = C.root(cfg) / "ext" / "T00_fp"
    from algorithms import NonRetryableError
    with pytest.raises(NonRetryableError, match="not the one of the formal"):
        TV.run(bad, H.exp("T00_fp", "ddpo", {"rounds": 1}), out, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert C.read_json(out / "STATUS.json")["force_required"]


def test_overrides_through_the_trainer(tree):
    """Seed salt, G, timesteps per clip, lr, kl_beta, rounds with repeat: counts, seeds, log columns, checkpoints."""
    TV = _tv()
    cfg, pol = tree
    root = C.root(cfg)
    e = H.exp("T00_mix", "ddpo", {"seed": 43, "group_size": 2, "train_timesteps_per_sample": 16, "learning_rate": 2e-3,
                                  "kl_beta": 0.0, "rounds": 5, "prompt_order": "repeat"})
    st = TV.run(cfg, e, root / "ext" / "T00_mix", policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    assert st["counts"]["backward_calls"] == 5 * 2 * 16 and st["counts"]["generated_samples"] == 10
    assert st["counts"]["checkpoints"] == [0, 2, 3, 5] == st["counts"]["val_rounds"]
    rows = C.read_csv(root / "ext" / "T00_mix" / "run" / "training_log.csv")
    assert [r["prompt_sample_id"] for r in rows] == ["t_train_001", "t_train_002", "t_train_000", "t_train_001",
                                                     "t_train_002"]
    assert rows[0]["seeds"] == ";".join(str(C.seed_for("expr4_train", "s43", 1, k)) for k in range(2))
    assert {r["group_size"] for r in rows} == {"2"} and {r["kl_beta_used"] for r in rows} == {"0.0"}
    assert all(len(r["timesteps"].split("|")) == 2 and len(r["timesteps"].split("|")[0].split(",")) == 16 for r in rows)
    sd = torch.load(root / "ext" / "T00_mix" / "run" / "checkpoints" / "round_000" / "state.pt", weights_only=False)
    assert sd["lr"] == 2e-3
    f0 = torch.load(C.run_dir(cfg, "ddpo") / "checkpoints" / "round_000" / "state.pt", weights_only=False)
    assert not torch.equal(sd["lora"]["decoder.lora_A"], f0["lora"]["decoder.lora_A"])        # salted A init
    assert not sd["lora"]["decoder.lora_B"].any()
    r0 = C.read_json(root / "ext" / "T00_mix" / "run" / "val" / "round_000" / "COMPLETE.json")
    assert r0["reused_by_extension"] and r0["extension_lora_init_sha256"] != r0["lora_init_sha256"]
    # NFT: G = 8 per-clip backward passes, theta_old <- theta (old_decay none), reference coefficient
    e = H.exp("T00_nft", "diffusion_nft", {"group_size": 8, "nft.old_decay": "none", "nft.reference_coefficient": 0.1})
    st = TV.run(cfg, e, root / "ext" / "T00_nft", policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS" and st["counts"]["backward_calls"] == 3 * 8 * 4
    rows = C.read_csv(root / "ext" / "T00_nft" / "run" / "training_log.csv")
    assert {r["nft_old_decay"] for r in rows} == {"0.0"} and {r["reference_coefficient_used"] for r in rows} == {"0.1"}
    assert len(rows[0]["raw_rewards"].split(";")) == 8


def test_plumbing_run_is_marked_and_moved_aside(tree):
    TV = _tv()
    cfg, pol = tree
    out = C.root(cfg) / "ext" / "T00_plumb"
    e = H.exp("T00_plumb", "ddpo", {}, expected={"rounds": 200})
    lim = dict(cfg, ext_run={"limit_rounds": 1, "mock_rm": True})
    st = TV.run(lim, e, out, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS" and st["limited"] and st["mock_rm"] and st["counts"]["rounds"] == 1
    assert C.read_json(out / "run" / "PLUMBING.json")["mock_rm"]
    with pytest.raises(ValueError, match="YAML `expected`"):                 # the full run checks the YAML counts
        TV.run(cfg, e, out, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    e["expected"] = TV.expected_counts(TV.apply_overrides(cfg, "ddpo", {}))
    st = TV.run(cfg, e, out, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS" and not st["limited"] and st["counts"]["rounds"] == 3
    assert not (out / "run" / "PLUMBING.json").exists() and list(out.glob("_plumbing_*"))
    with pytest.raises(RuntimeError, match="holds a real run"):              # plumbing never touches a real run
        TV.run(lim, e, out, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())


@pytest.mark.parametrize("method,ov", [
    ("ddpo", {"seed": 43, "advantage": "shrink", "adaptive_reference": {}, "group_size": 3}),
    ("diffusion_nft", {"advantage": "rank", "adaptive_reference": {}, "prompt_sampling": "difficulty"}),
    ("diffusion_nft", {"seed": 44, "adaptive_g": {"first": 2, "expand_to": 4, "warmup": 1, "budget": 14,
                                                  "max_rounds": 6}}),
    ("ddpo", {"advantage": "pooled", "prompt_sampling": "progress", "rounds": 5}),
])
def test_resume_equals_uninterrupted(tree, tmp_path, method, ov):
    """Interrupted after round 2 + a 'new process' (scrambled LoRA) = uninterrupted, bit for bit (CPU), including
    the extension state (pool, dual, two-stage, sampler)."""
    import shutil
    import train as T
    TV = _tv()
    cfg, pol = tree
    e = H.exp("T00_res", method, ov)
    a = C.root(cfg) / "ext" / "A"
    st = TV.run(cfg, e, a, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    root2 = tmp_path / "second"
    for d in ("data", "runs"):
        shutil.copytree(C.root(cfg) / d, root2 / d)
    cfg2 = C.with_root(cfg, root2)
    b = root2 / "ext" / "B"
    p = TV.plan(cfg2, e, b)
    TV.reset_policy(pol, p["cfg"], 42)
    part = T.train(p["cfg"], method, policy=pol, reward=RW.MockReward(), until=2, trainer_cls=TV.ExtTrainer)
    assert part["state"] == "RUNNING" and part["rounds_done"] == 2
    pol.assign({k: torch.randn(v.shape) for k, v in pol.reference_state.items()})
    st2 = TV.run(cfg2, e, b, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st2["state"] == "PASS" and st2["counts"] == st["counts"]
    ra, rb = a / "run", b / "run"
    assert H.strip(C.read_csv(rb / "training_log.csv")) == H.strip(C.read_csv(ra / "training_log.csv"))
    R = st["counts"]["rounds"]
    la = torch.load(ra / "checkpoints" / f"round_{R:03d}" / "state.pt", weights_only=False)
    lb = torch.load(rb / "checkpoints" / f"round_{R:03d}" / "state.pt", weights_only=False)
    assert all(torch.equal(la["lora"][k], lb["lora"][k]) for k in la["lora"])
    assert la["ext_state"] == lb["ext_state"]
    if (ra / "sampling_log.csv").is_file():
        assert C.read_csv(ra / "sampling_log.csv") == C.read_csv(rb / "sampling_log.csv")
