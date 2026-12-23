"""Wave-28 fix: (1) the train_variant guard accepts the pinned SFT generator (and nothing else) as the formal train
config, while the recorded fingerprint and the round-0 key keep the generator; (2) p3_test accepts `formal:<method>`
under any baseline key (CARD_TEST_B12: B1w / B2w). CPU, fake policy, mock rewards: NOT results."""
import copy
import inspect

import pytest
import yaml

import test_ext_train_helpers as H

import common as C
import reward as RW
from algorithms import NonRetryableError
from ext import run_ext as R
from ext import sft as SFT
from ext import train_variant as TV
from ext import v1e as V1E
from test_ext_train_variant import FORMAL_FP_FULL, tree  # noqa: F401
from test_phase3_trainer import FakeEval, _ok, _scorer, p3tree  # noqa: F401
from test_w28_sft import CAL

needs_gcca = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")
METHODS = ("ddpo", "diffusion_nft")
TRAININGS = [f"SFT_{a}_s{s}" for a in ("NFT", "DDPO", "MEANO") for s in (42, 43, 44)]


def sft(cfg):
    """A copy of cfg with the pinned generator (as run_ext.resolve does); cfg is not changed."""
    return SFT.apply_generator(copy.deepcopy(cfg), SFT.GENERATOR)


def _sft_policy(monkeypatch, pol):
    monkeypatch.setattr(pol, "acestep_model_config", SFT.MODEL_CONFIG, raising=False)
    monkeypatch.setattr(pol, "checkpoint_sha256", SFT.WEIGHTS_SHA256, raising=False)


# ---------------------------------------------------------------------------------------------------- fingerprints
def test_real_config_fingerprints(tmp_path):
    base = C.load_config(root=tmp_path)
    assert C.train_fingerprint(base) == TV.formal_guard_fingerprint(base) == FORMAL_FP_FULL
    s = sft(base)
    raw = C.train_fingerprint(s)
    assert raw != FORMAL_FP_FULL and TV.formal_guard_fingerprint(s) == FORMAL_FP_FULL
    assert C.train_fingerprint(s) == raw                                      # the comparison changed nothing


@pytest.mark.parametrize("item", TRAININGS)
def test_every_sft_training_passes_the_guard_and_records_the_generator(tmp_path, item):
    cfg, exp = R.resolve(item, root=str(tmp_path))
    base = TV.formal_base(cfg)
    assert exp["generator"] == SFT.GENERATOR
    assert TV.formal_guard_fingerprint(base) == FORMAL_FP_FULL != C.train_fingerprint(base)


@pytest.mark.parametrize("seed", (42, 43, 44))
def test_base_meano_guard_is_the_plain_fingerprint(tmp_path, seed):
    cfg, _ = R.resolve(f"BASE_MEANO_s{seed}", root=str(tmp_path))
    base = TV.formal_base(cfg)
    assert SFT.without_generator(base) is base
    assert TV.formal_guard_fingerprint(base) == C.train_fingerprint(base) == FORMAL_FP_FULL


def test_without_generator_undoes_only_the_pinned_pair(tmp_path):
    base = C.load_config(root=tmp_path)
    s = sft(base)
    keep = copy.deepcopy(s)
    back = SFT.without_generator(s)
    assert s == keep and back["train"] == base["train"] and back is not s
    for k in s:
        assert k == "train" or back[k] is s[k]
    for edit in ({"weights_sha256": "0" * 64}, {"model_config": "acestep-v15-turbo"}, {"weights_sha256": None}):
        bad = copy.deepcopy(s)
        bad["train"]["acestep"].update(edit)
        assert SFT.without_generator(bad) is bad and TV.formal_guard_fingerprint(bad) != FORMAL_FP_FULL
    half = copy.deepcopy(s)
    del half["train"]["acestep"]["weights_sha256"]                           # SFT folder without the weights pin
    assert SFT.without_generator(half) is half and TV.formal_guard_fingerprint(half) != FORMAL_FP_FULL
    pinned_base = copy.deepcopy(base)
    pinned_base["train"]["acestep"]["weights_sha256"] = SFT.WEIGHTS_SHA256   # Base folder, SFT weights pin
    assert TV.formal_guard_fingerprint(pinned_base) != FORMAL_FP_FULL
    assert SFT.without_generator({}) == {}


def _leaves(d, pre=()):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _leaves(v, pre + (k,))
        else:
            yield pre + (k,)


def _set(d, path, value):
    for k in path[:-1]:
        d = d[k]
    d[path[-1]] = value


def test_every_other_changed_train_key_still_changes_the_guard(tmp_path):
    """With the generator on, a change of ANY other leaf of the train section moves the guard exactly when it moves the
    plain fingerprint of the same change without the generator (nothing else became invisible)."""
    base = C.load_config(root=tmp_path)
    seen = 0
    for path in _leaves(base["train"]):
        if path == ("acestep", "model_config"):
            continue
        a, b = copy.deepcopy(base), sft(base)
        _set(a["train"], path, "CHANGED")
        _set(b["train"], path, "CHANGED")
        assert TV.formal_guard_fingerprint(b) == C.train_fingerprint(a), path
        seen += C.train_fingerprint(a) != FORMAL_FP_FULL
    assert seen >= 20
    extra = sft(base)
    extra["train"]["acestep"]["new_key"] = 1
    assert TV.formal_guard_fingerprint(extra) != FORMAL_FP_FULL


# ---------------------------------------------------------------------------------------------------- the trainer
@needs_gcca
@pytest.mark.parametrize("method", METHODS)
def test_sft_run_passes_the_guard_with_its_own_round_0(tree, monkeypatch, method):  # noqa: F811
    """Both methods through TV.run: PASS, the recorded fingerprint keeps the generator, and round 0 is generated by the
    run itself (runs/_shared_round0 = 1.5 Base is neither copied nor touched)."""
    cfg, pol = tree
    root = C.root(cfg)
    s = sft(cfg)
    plain, raw = C.train_fingerprint(cfg), C.train_fingerprint(s)
    assert plain != raw
    assert C.read_json(root / "runs" / method / "STATUS.json")["fingerprint"] == plain
    p = TV.plan(s, H.exp("T00_sft", method, {"rounds": 1}), root / "ext" / "T00_sft")
    assert p["formal_train_fingerprint"] == raw == p["cfg"]["_ext"]["formal_train_fingerprint"]
    shared = H.snapshot(root / "runs")
    _sft_policy(monkeypatch, pol)
    out = root / "ext" / "T00_sft"
    st = TV.run(s, H.exp("T00_sft", method, {"rounds": 1}), out, policy=pol, reward=RW.MockReward(),
                evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    assert H.snapshot(root / "runs") == shared
    done = C.read_json(out / "run" / "val" / "round_000" / "COMPLETE.json")
    assert done["backend"] == SFT.MODEL_CONFIG and "reused_by_extension" not in done
    assert done["fingerprint"] != plain
    run_cfg = yaml.safe_load((out / "run" / "resolved_config.yaml").read_text(encoding="utf-8"))
    assert run_cfg["train"]["acestep"] == s["train"]["acestep"]


@needs_gcca
def test_base_run_still_uses_the_shared_round_0(tree):  # noqa: F811
    cfg, pol = tree
    out = C.root(cfg) / "ext" / "T00_base"
    st = TV.run(cfg, H.exp("T00_base", "diffusion_nft", {"rounds": 1}), out, policy=pol,
                reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    done = C.read_json(out / "run" / "val" / "round_000" / "COMPLETE.json")
    assert done["reused_by_extension"] is True and done["fingerprint"] == C.train_fingerprint(cfg)


@needs_gcca
def test_sft_meano_run_passes_the_guard(tree, monkeypatch):  # noqa: F811
    """SFT_MEANO reaches the same guard through V1E.run_train (the item that has the reward override)."""
    from ext import p3_reward as PR
    from test_w27b_v1e import SpreadAudiobox
    cfg, pol = tree
    root = C.root(cfg)
    s = {"kind": V1E.REWARD_KIND, "calibration": SFT.CAL_PATH, "calibration_sha256": "c" * 64, "split": "train",
         "n": 200, "ids_sha256": "b" * 64, "stats": {k: dict(v) for k, v in CAL["stats"].items()}}
    monkeypatch.setattr(V1E, "resolve_reward", lambda *a, **k: (s, CAL))
    exp = {"id": "T00_mo", "type": "v1e_train", "method": "diffusion_nft", "generator": SFT.GENERATOR,
           "reward": {"calibration": SFT.CAL_PATH}, "overrides": {"rounds": 1}}
    _sft_policy(monkeypatch, pol)
    rw = V1E.MeanEnsembleReward(PR.P3Scorer(RW.MockReward(), SpreadAudiobox(), CAL), s)
    c = sft(cfg)
    st = V1E.run_train(c, exp, root / "ext" / "T00_mo", policy=pol, reward=rw, evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    done = C.read_json(root / "ext" / "T00_mo" / "run" / "val" / "round_000" / "COMPLETE.json")
    assert done["backend"] == SFT.MODEL_CONFIG


@needs_gcca
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("path,value", [(("max_grad_norm",), 2.0), (("lora", "r"), 7),
                                        (("acestep", "weights_sha256"), "0" * 64), (("acestep", "shift"), 9.0)])
def test_sft_with_another_changed_key_is_refused(tree, monkeypatch, method, path, value):  # noqa: F811
    cfg, pol = tree
    _sft_policy(monkeypatch, pol)
    bad = sft(cfg)
    _set(bad["train"], path, value)
    out = C.root(cfg) / "ext" / "T00_bad"
    with pytest.raises(NonRetryableError, match="not the one of the formal"):
        TV.run(bad, H.exp("T00_bad", method, {"rounds": 1}), out, policy=pol,
               reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert C.read_json(out / "STATUS.json")["force_required"] and not (out / "run").exists()


@needs_gcca
def test_sft_config_with_a_base_policy_is_refused(tree):  # noqa: F811
    cfg, pol = tree                                                             # the fake policy keeps its own DiT name
    with pytest.raises(Exception, match="model_config|generator|DiT|checkpoint"):
        TV.run(sft(cfg), H.exp("T00_pol", "diffusion_nft", {"rounds": 1}), C.root(cfg) / "ext" / "T00_pol", policy=pol,
               reward=RW.MockReward(), evd_fn=H.EvdStub())


# ---------------------------------------------------------------------------------------------------- formal: specs
def test_only_card_test_b12_uses_a_formal_spec_under_another_key():
    from ext import p3_eval as PE
    other = {}
    for p in sorted((C.HERE / "ext" / "experiments").glob("*.yaml")):
        e = yaml.safe_load(p.read_text(encoding="utf-8"))
        b = (e or {}).get("baselines") if isinstance(e, dict) else None
        if not isinstance(b, dict):
            continue
        for k, v in b.items():
            if str(v).startswith("formal:"):
                if k in PE.FORMAL_BASELINES:
                    assert v == f"formal:{PE.FORMAL_BASELINES[k]}", (p.stem, k, v)
                else:
                    other.setdefault(p.stem, {})[k] = v
    assert other == {"CARD_TEST_B12": {"B1w": "formal:ddpo", "B2w": "formal:diffusion_nft"}}


@needs_gcca
def test_formal_spec_under_another_key_gives_the_same_clips(p3tree):  # noqa: F811
    """B1w / B2w (CARD_TEST_B12) = B1 / B2 regenerated: same LoRA, seeds and audio."""
    from ext import p3_eval as PE
    cfg, pol = p3tree
    root, sc = C.root(cfg), _scorer(cfg)

    def run(i, baselines, **kw):
        H.reset(pol)
        e = {"id": i, "type": "p3_test", "baselines": baselines, "calibration": "ext/P3_CAL/calibration.json",
             "reuse_formal": False, "seed_rule": "formal_test", **kw}
        st = PE.run_test(cfg, e, root / "ext" / i, policy=pol, scorer=sc, evaluator=FakeEval())
        assert _ok(st), (st["failed"], st["notes"])
        return C.read_json(root / "ext" / i / "p3_test_index.json")
    a = run("T_B12", {"B1": "formal:ddpo", "B2": "formal:diffusion_nft"})
    b = run("T_B12w", {"B1w": "formal:ddpo", "B2w": "formal:diffusion_nft"})
    assert list(a["records"]) == ["B1", "B2"] and list(b["records"]) == ["B1w", "B2w"]
    sha = {}
    for i, k in (("T_B12", "B1"), ("T_B12", "B2"), ("T_B12w", "B1w"), ("T_B12w", "B2w")):
        rows = C.read_csv(root / "ext" / i / k / "clips.csv")
        assert rows
        sha[k] = [(r["prompt_id"], r["seed"], r["sha256"], r["lora_sha256"]) for r in rows]
    assert sha["B1"] == sha["B1w"] and sha["B2"] == sha["B2w"] and sha["B1"] != sha["B2"]


@needs_gcca
def test_formal_spec_refusals(p3tree):  # noqa: F811
    from ext import p3_eval as PE
    cfg, pol = p3tree
    root = C.root(cfg)

    def run(c, baselines, i="T_bad", **kw):
        H.reset(pol)
        e = {"id": i, "type": "p3_test", "baselines": baselines, "calibration": "ext/P3_CAL/calibration.json",
             "reuse_formal": False, **kw}
        c["ext"] = e
        return PE.run_test(c, e, root / "ext" / i, policy=pol, scorer=_scorer(cfg), evaluator=FakeEval())
    with pytest.raises(ValueError, match="is not one of"):
        run(copy.deepcopy(cfg), {"B1w": "formal:sft"})
    with pytest.raises(ValueError, match="cannot use the formal"):
        run(sft(cfg), {"B1w": "formal:ddpo"}, generator=SFT.GENERATOR)
    assert not (root / "ext" / "T_bad" / "B1w").exists()


def test_guard_is_used_once_and_only_for_the_comparison():
    src = inspect.getsource(TV.run)
    assert 'formal.get("fingerprint") != formal_guard_fingerprint(p["base"])' in src
    assert "without_generator" not in inspect.getsource(TV.plan)


# --------------------------------------------------------------------------------------------- CARD_STATS rerun item
def test_cardfix_stats_is_the_pre_registered_statistics_under_a_new_id():
    """CARD_STATS already ended PASS without B1w / B2w, so its rerun needs its own id; every field that decides the
    statistics or the resources is the pre-registered one; only id, question and the dependency on CARD_TEST_B12 differ."""
    old, new = R.load_experiment("CARD_STATS"), R.load_experiment("CARDFIX_STATS")
    diff = {k for k in set(old) | set(new) if old.get(k) != new.get(k)}
    assert diff == {"id", "question", "controller"}
    assert new["question"].startswith(old["question"])
    a, b = old["controller"], new["controller"]
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"after", "after_ended"}
    assert a["after"] == [] and b["after"] == ["CARD_TEST_B12"]                # the retry's PASS, not only its end
    assert set(b["after"]) | set(b["after_ended"]) == set(a["after_ended"]) and not set(b["after"]) & set(b["after_ended"])
