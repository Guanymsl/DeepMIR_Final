"""Mock end-to-end tests (CPU): fake ACE-Step policy + synthetic reward through the real train / inference / smoke
code (owner: trainer). NOT results."""
import shutil

import numpy as np
import pytest
import torch

import trainer_fakes as F

pytestmark = pytest.mark.skipif(not F.setup(), reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")

import common as C  # noqa: E402
import reward as RW  # noqa: E402

TIMING = {"seconds", "seconds_rollout", "seconds_reward", "seconds_update", "peak_vram_gb", "rss_gb", "rss_tree_gb",
          "gpu_used_gb", "peak_vram_reserved_gb"}


@pytest.fixture
def formal(tmp_path, monkeypatch):
    """A tiny formal tree: 3 train / 2 val / 2 test prompts, rounds = 3, verify_lock replaced by a fixed record."""
    F.write_data(tmp_path)
    monkeypatch.setattr(C, "verify_lock", lambda cfg: {"lock": {}, "sha256": "LOCK_TEST"})
    cfg = F.small_config(tmp_path)
    pol = F.make_policy(cfg)
    return cfg, pol


def _strip(rows):
    return [{k: v for k, v in r.items() if k not in TIMING} for r in rows]


@pytest.mark.parametrize("method", ["ddpo", "diffusion_nft"])
def test_train_interrupt_resume_equals_uninterrupted(formal, tmp_path, method):
    import train as T
    cfg, pol = formal
    st = T.train(cfg, method, policy=pol, reward=RW.MockReward())
    assert st["state"] == "PASS" and st["rounds_done"] == 3 and st["optimizer_steps"] == 3
    assert st["backward_calls"] == 3 * 16 and st["skipped"] == 0
    rd = C.run_dir(cfg, method)
    log_full = C.read_csv(rd / "training_log.csv")
    lora_full = torch.load(rd / "checkpoints" / "round_003" / "state.pt", weights_only=False)["lora"]
    assert [int(r["round"]) for r in log_full] == [1, 2, 3]
    import plot as P                                           # the plot owner's reader accepts the log
    curve = P.load_training_curve(rd / "training_log.csv")
    assert curve == {int(r["round"]): pytest.approx(float(r["reward_mean"])) for r in log_full}
    assert len(log_full[0]["raw_rewards"].split(";")) == 4 and len(log_full[0]["loss_input_values"].split(";")) == 4
    # train.csv order is [2, 0, 1]: round 1 uses the row with order 0 (= t_train_001)
    assert [r["prompt_sample_id"] for r in log_full] == ["t_train_001", "t_train_002", "t_train_000"]
    assert log_full[0]["seeds"] == ";".join(str(C.seed_for("expr4_train", 1, k)) for k in range(4))
    for d in ("round_000", "round_002", "round_003"):
        assert (rd / "val" / d / "COMPLETE.json").is_file() and len(list((rd / "val" / d).glob("*.wav"))) == 2
    assert C.read_json(rd / "val" / "round_000" / "COMPLETE.json")["zero_effect"]["lora_B_all_zero"]
    # same tree again: idempotent
    assert T.train(cfg, method, policy=pol, reward=RW.MockReward())["rounds_done"] == 3
    # interrupted run in a second tree (round 1 + 2, then a new process resumes from latest)
    root2 = tmp_path / "second"
    shutil.copytree(tmp_path / "data", root2 / "data")
    shutil.copytree(tmp_path / "runs" / "_shared_round0", root2 / "runs" / "_shared_round0")
    cfg2 = C.with_root(cfg, root2)
    pol.assign(pol.reference_state)
    pol.old_state = {k: v.clone() for k, v in pol.reference_state.items()}
    st = T.train(cfg2, method, policy=pol, reward=RW.MockReward(), until=2)
    assert st["state"] == "RUNNING" and st["rounds_done"] == 2
    pol.assign({k: torch.randn(v.shape) for k, v in pol.reference_state.items()})      # a "new process"
    st = T.train(cfg2, method, policy=pol, reward=RW.MockReward())
    assert st["state"] == "PASS" and st["optimizer_steps"] == 3
    rd2 = C.run_dir(cfg2, method)
    lora_res = torch.load(rd2 / "checkpoints" / "round_003" / "state.pt", weights_only=False)["lora"]
    assert all(torch.equal(lora_full[k], lora_res[k]) for k in lora_full)          # CPU: bitwise
    assert _strip(C.read_csv(rd2 / "training_log.csv")) == _strip(log_full)
    v1 = {r["sample_id"]: r["wav_sha256"] for r in C.read_csv(rd / "val_m3.csv") if r["round"] == "3"}
    v2 = {r["sample_id"]: r["wav_sha256"] for r in C.read_csv(rd2 / "val_m3.csv") if r["round"] == "3"}
    assert v1 == v2


def test_resume_refuses_changed_config_or_code(formal):
    import train as T
    from algorithms import NonRetryableError
    cfg, pol = formal
    T.train(cfg, "ddpo", policy=pol, reward=RW.MockReward(), until=2)
    bad = C.with_root(cfg, cfg["root"])
    bad["train"]["methods"]["ddpo"]["learning_rate"] = 1e-3
    with pytest.raises(RuntimeError, match="different resolved config"):
        T.train(bad, "ddpo", policy=pol, reward=RW.MockReward())
    # a checkpoint written by other code is refused by the trainer itself
    tr = T.Trainer(dict(cfg, _lock_sha256="LOCK_TEST"), "ddpo", pol, RW.MockReward())
    tr.code = dict(tr.code, **{"expr4/train.py": "0" * 64})
    with pytest.raises(NonRetryableError, match="code"):
        tr.start()
    # wrong data lock
    tr = T.Trainer(dict(cfg, _lock_sha256="OTHER"), "ddpo", pol, RW.MockReward())
    with pytest.raises(NonRetryableError, match="data lock"):
        tr.start()


def test_resume_after_eval_section_edit_and_status_on_refusal(formal):
    """Review finding 1: an interrupted run resumes after an edit of a non-training section; a refused resume
    (train config changed) writes FAIL with force_required instead of leaving a stale retryable STATUS."""
    import train as T
    cfg, pol = formal
    T.train(cfg, "ddpo", policy=pol, reward=RW.MockReward(), until=2)
    edited = C.with_root(cfg, cfg["root"])
    edited["eval"]["n_prompts"] = 7
    edited["smoke"]["rounds"] = 5
    st = T.train(edited, "ddpo", policy=pol, reward=RW.MockReward())
    assert st["state"] == "PASS" and st["optimizer_steps"] == 3
    assert list((C.run_dir(cfg, "diffusion_nft").parent / "ddpo" / "status_history").glob("resolved_config_*.yaml"))
    bad = C.with_root(cfg, cfg["root"])
    bad["train"]["methods"]["ddpo"]["learning_rate"] = 1e-3
    (C.run_dir(cfg, "ddpo") / "STATUS.json").unlink()            # force a real resume attempt
    with pytest.raises(RuntimeError, match="different resolved config"):
        T.train(bad, "ddpo", policy=pol, reward=RW.MockReward())
    st = C.read_json(C.run_dir(cfg, "ddpo") / "STATUS.json")
    assert st["state"] == "FAIL" and st["retry_allowed"] is False and st["force_required"] is True


class M3LikeNan(RW.MockReward):
    """Like M3Reward.score: raises FloatingPointError on a non-finite score."""
    def score(self, waves, sr, prompts):
        raise FloatingPointError("M3 returned [nan]")


def test_m3_nonfinite_is_not_retryable(formal):
    import train as T
    cfg, pol = formal
    with pytest.raises(FloatingPointError):
        T.train(cfg, "ddpo", policy=pol, reward=M3LikeNan())
    st = C.read_json(C.run_dir(cfg, "ddpo") / "STATUS.json")
    assert st["state"] == "FAIL" and st["retry_allowed"] is False and st["force_required"] is True


def test_stale_lock_is_broken(tmp_path):
    lk = tmp_path / "l"
    lk.mkdir()
    C.write_json(lk / "owner.json", {"pid": 1, "beat": 0.0})       # a holder that died long ago
    t0 = __import__("time").time()
    with C.dir_lock(lk, wait_s=30, poll_s=0.05, log=lambda *a: None):
        assert __import__("time").time() - t0 < 5                    # broken at once, not waited out
    assert not lk.exists()
    lk.mkdir()
    C.write_json(lk / "owner.json", {"pid": 2, "beat": __import__("time").time()})   # a live holder
    with pytest.raises(TimeoutError):
        with C.dir_lock(lk, wait_s=0.3, poll_s=0.05, log=lambda *a: None):
            pass


class NanReward(RW.MockReward):
    def score(self, waves, sr, prompts):
        s = super().score(waves, sr, prompts)
        s[1] = np.nan
        return s


def test_nan_reward_fails_and_blocks_plain_retry(formal):
    import train as T
    cfg, pol = formal
    with pytest.raises(Exception):
        T.train(cfg, "diffusion_nft", policy=pol, reward=NanReward())
    st = C.read_json(C.run_dir(cfg, "diffusion_nft") / "STATUS.json")
    assert st["state"] == "FAIL" and st["retry_allowed"] is False and "finite" in st["error"]
    assert st["last_valid_checkpoint"].endswith("round_000")
    with pytest.raises(SystemExit, match="force-retry"):
        T.train(cfg, "diffusion_nft", policy=pol, reward=RW.MockReward())
    st = T.train(cfg, "diffusion_nft", policy=pol, reward=RW.MockReward(), force_retry=True)
    assert st["state"] == "PASS"
    assert list((C.run_dir(cfg, "diffusion_nft") / "status_history").glob("*FAIL.json"))


def test_silent_collapse_guard(formal):
    import train as T
    cfg, pol = formal
    cfg["train"]["guards"]["silent_rounds"] = 2
    quiet = F.make_policy(cfg, audio_scale=0.0)
    with pytest.raises(Exception, match="collapse"):
        T.train(cfg, "ddpo", policy=quiet, reward=RW.MockReward())
    assert C.read_json(C.run_dir(cfg, "ddpo") / "STATUS.json")["state"] == "FAIL"


def test_inference_three_models(formal):
    import inference as I
    import train as T
    cfg, pol = formal
    with pytest.raises(RuntimeError, match="not a PASSed run"):
        I.generate(cfg, "ddpo", policy=pol)
    for m in C.METHODS:
        pol.assign(pol.reference_state)
        pol.old_state = {k: v.clone() for k, v in pol.reference_state.items()}
        assert T.train(cfg, m, policy=pol, reward=RW.MockReward())["state"] == "PASS"
    for m in C.MODELS:
        st = I.generate(cfg, m, policy=pol)
        assert st["state"] == "PASS" and st["done"] == 2 and st["repro"]["max_abs_diff"]
    man = C.read_csv(C.path(cfg, "outputs", "generation_manifest.csv"))
    assert sorted((r["model"], r["sample_id"]) for r in man) == sorted((m, f"t_test_{i:03d}") for m in C.MODELS
                                                                        for i in range(2))
    assert all(int(r["seed"]) == C.seed_for("expr4_test", r["sample_id"]) for r in man)
    by = {(r["model"], r["sample_id"]): r["wav_sha256"] for r in man}
    assert by[("baseline", "t_test_000")] != by[("ddpo", "t_test_000")]
    assert all(C.sha256_file(C.root(cfg) / r["wav_path"]) == r["wav_sha256"] for r in man)
    # baseline = initial LoRA: the same clip as the shared round-0 model
    assert man[0]["checkpoint"].startswith("FAKE + initial LoRA")
    # rerun = resume: nothing regenerated, same hashes
    st = I.generate(cfg, "baseline", policy=pol)
    assert st["state"] == "PASS"
    assert {(r["model"], r["sample_id"]): r["wav_sha256"]
            for r in C.read_csv(C.path(cfg, "outputs", "generation_manifest.csv"))} == by


def test_smoke_train_part(tmp_path):
    import train as T
    cfg = C.load_config(root=tmp_path)
    pol = F.make_policy(cfg)
    st = T.smoke(cfg, "train", policy=pol, reward=RW.MockReward())
    assert st["state"] == "PASS", st.get("failed")
    rep = C.read_json(tmp_path / "smoke" / "train" / "SMOKE_REPORT.json")
    assert rep["prompt_source"].startswith("builtin")
    for m in C.METHODS:
        r = rep["methods"][m]
        assert r["checks"]["resume_restores_state"] and r["resume_rerun_reward_max_abs_diff"] == 0.0
        assert r["lora_change_l2"] > 0
    assert rep["checks"]["frozen_acestep_unchanged"] and rep["checks"]["m3_frozen_probe_identical"]
    assert "slurm_mem_gb_recommended" in rep["resources"]
    assert not (tmp_path / "runs").exists()                    # isolated under smoke/


def test_smoke_gen_part(tmp_path):
    import train as T
    cfg = C.load_config(root=tmp_path)
    pol = F.make_policy(cfg)
    st = T.smoke(cfg, "gen", policy=pol, reward=RW.MockReward())
    assert st["state"] == "PASS", st.get("failed")
    rep = C.read_json(tmp_path / "smoke" / "gen" / "SMOKE_REPORT.json")
    assert rep["checks"]["lora_zero_effect"] and rep["checks"]["models_differ"]
    assert rep["eval_pipeline"].startswith("SKIPPED")
    assert len(C.read_csv(tmp_path / "smoke" / "gen" / "outputs" / "generation_manifest.csv")) == 6
    assert not (tmp_path / "outputs").exists()
