"""Reversed-reward run: the reward_sign override in ext/train_variant.py + ext/reward_sign.py. CPU only, fake policy."""
from pathlib import Path

import numpy as np
import pytest
import yaml

import common as C
import test_ext_train_helpers as H

from ext import reward_sign as SG  # noqa: E402
from ext import run_ext as R  # noqa: E402

EXP = Path(__file__).resolve().parent.parent / "ext" / "experiments"
OV = {"mode": "negate"}
needs_tree = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")


# ---------------------------------------------------------------------------------------------------- arithmetic
def test_the_weight_of_a_clip_becomes_one_minus_itself():
    """Advantages change sign exactly and r -> 1 - r, for ordinary, extreme and tied groups; the clips are never reached."""
    from algorithms import group_advantages
    rng = np.random.default_rng(0)
    groups = [rng.normal(size=4) * 10 ** rng.uniform(-3, 3) for _ in range(200)] + [np.array([0, 0, 0, 1e6]), np.array([1, 1, 2, 2.0])]
    r = lambda a: np.clip(0.5 + np.clip(a, -5, 5) / 10, 0, 1)                                                      # noqa: E731
    for g in groups:
        a, b = (np.asarray(group_advantages(v, 1e-8)[0]) for v in (g, SG.step(g)["reward_used"]))
        assert np.allclose(b, -a, rtol=0, atol=1e-6) and np.allclose(r(b), 1 - r(a), rtol=0, atol=1e-7)
        assert np.abs(a).max() <= np.sqrt(3) + 1e-5
    flat = [np.asarray(group_advantages(v, 1e-8)[0]) for v in (np.full(4, 0.3), SG.step([0.3] * 4)["reward_used"])]
    assert np.allclose(flat, 0, atol=1e-6)                                              # no spread: no preference either way


def test_step_does_not_touch_its_input():
    x = [0.3, -0.2, 0.9, 0.1]
    s = SG.step(x)
    assert x == [0.3, -0.2, 0.9, 0.1] and s["reward_used"].tolist() == [-0.3, 0.2, -0.9, -0.1]
    assert s["log"] == {"sign_mode": "negate", "sign_reward_used": [-0.3, 0.2, -0.9, -0.1]} and list(s["log"]) == SG.SIGN_FIELDS


# ---------------------------------------------------------------------------------------------------- guards
def test_settings_refuse_everything_else():
    assert SG.settings(dict(OV), "diffusion_nft", {"rounds": 125, "seed": 43, "reward_sign": OV}) == OV
    for v, m, ov in ((OV, "ddpo", {"reward_sign": OV}), ({"mode": "keep"}, "diffusion_nft", {}), (True, "diffusion_nft", {}),
                     ({"mode": "negate", "scale": 2}, "diffusion_nft", {}), (-1, "diffusion_nft", {}),
                     (OV, "diffusion_nft", {"reward_sign": OV, "learning_rate": 3e-4}),
                     (OV, "diffusion_nft", {"reward_sign": OV, "reward_shuffle": {"mode": "within_prompt"}}),
                     (OV, "diffusion_nft", {"reward_sign": OV, "reward_head": {}})):
        with pytest.raises(ValueError):
            SG.settings(v, m, ov)


def test_resolved_config_differs_from_the_control_only_in_the_switch():
    from ext import train_variant as TV
    full = C.load_config()
    for s in (42, 43, 44):
        e = R.load_experiment(f"P2_RSF_base_s{s}")
        assert set(e["overrides"]) <= {"seed", "rounds"}
        a, b = (TV.apply_overrides(full, TV._method(e), ov, n_train=200) for ov in (e["overrides"], {**e["overrides"], "reward_sign": dict(OV)}))
        assert b["train"]["ext"].pop("reward_sign") == OV
        b["train"]["ext"]["changed"].remove("reward_sign")
        assert a == b


def test_existing_items_do_not_see_the_new_code():
    from ext import train_variant as TV
    full, seen = C.load_config(), 0
    assert R.OPTIONAL_TRAINER_CODE["reward_sign"] == ["ext/reward_sign.py"] and (R.EXT / "reward_sign.py").is_file()
    assert not any("reward_sign" in f for files in R.TRAINER_CODE.values() for f in files)
    assert "ext/reward_sign.py" in R.optional_code({"type": "train_variant", "overrides": {"reward_sign": OV}})
    for p in sorted(EXP.glob("*.yaml")):
        e = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        uses = "reward_sign" in (e.get("overrides") or {})
        assert ("ext/reward_sign.py" in R.optional_code(e)) == uses, p.stem
        if uses or e.get("type") != "train_variant" or e.get("variants"):
            continue
        try:
            r = TV.apply_overrides(full, TV._method(e), e.get("overrides") or {}, n_train=200)
        except (ValueError, NotImplementedError):
            continue
        assert "reward_sign" not in (r["train"].get("ext") or {}), p.stem
        seen += 1
    assert seen >= 10


# ---------------------------------------------------------------------------------------------------- trainer (fake policy)
@pytest.fixture
def tree(tmp_path_factory, tmp_path, monkeypatch):
    base = tmp_path_factory.getbasetemp() / "ext_train_formal"
    base.mkdir(exist_ok=True)
    return H.formal_tree(base, monkeypatch, tmp_path)


def _run(cfg, pol, xid, ov):
    import reward as RW
    from ext import train_variant as TV
    out = C.root(cfg) / "ext" / xid
    st = TV.run(cfg, H.exp(xid, "diffusion_nft", ov), out, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    return st, C.read_csv(out / "run" / "training_log.csv"), out / "run"


def _fresh_score(row, cfg):
    """The stand-in reward of one stored validation clip, computed again from its file."""
    import reward as RW
    from ext.score import load_wave
    text = {v["sample_id"]: v[cfg["train"]["reward"]["text_field"]] for v in C.load_split(cfg, "val")}
    x, sr = load_wave(C.root(cfg) / row["wav_path"])
    return float(RW.MockReward().score(x[None], sr, [text[row["sample_id"]]])[0])


def _state(run, r=3):
    import torch
    return torch.load(run / "checkpoints" / f"round_{r:03d}" / "state.pt", weights_only=False)


@needs_tree
def test_undoing_the_sign_reproduces_the_plain_run_bit_for_bit(tree, monkeypatch):
    """With +R in place of -R the hook changes nothing: every shared log column and the LoRA are equal."""
    import torch
    cfg, pol = tree
    a, ra, da = _run(cfg, pol, "TG_plain", {})
    keep = lambda R_: {"reward_used": np.asarray(R_, dtype=np.float64), "log": {"sign_mode": "keep", "sign_reward_used": [float(v) for v in R_]}}  # noqa: E731
    monkeypatch.setattr(SG, "step", keep)
    with pytest.raises(RuntimeError, match=r"fails verification: \['reward_sign_mode', 'reward_sign_reward_used'\]"):
        _run(cfg, pol, "TG_keep", {"reward_sign": dict(OV)})                              # the log check notices the missing sign
    db = C.root(cfg) / "ext" / "TG_keep" / "run"
    rb = C.read_csv(db / "training_log.csv")
    assert a["state"] == "PASS", a["failed"]
    assert not any(f in ra[0] for f in SG.SIGN_FIELDS) and all(f in rb[0] for f in SG.SIGN_FIELDS)
    shared = [f for f in ra[0] if f in rb[0]]
    assert set(ra[0]) == set(shared) and H.strip(ra, shared) == H.strip(rb, shared)
    la, lb = _state(da), _state(db)
    assert all(torch.equal(la["lora"][k], lb["lora"][k]) for k in la["lora"])
    assert not any("reward_sign" in k for k in la["code_sha256"]) and any(k.endswith("reward_sign.py") for k in lb["code_sha256"])


@needs_tree
@pytest.mark.parametrize("seed", [None, 43])
def test_reversed_run(tree, seed):
    """Round 1 generates and scores the clips of the plain run; its advantages are the negated ones; the raw columns keep the
    true scores in every round; the log check finds a changed mode, score, advantage and raw reward."""
    import torch
    cfg, pol = tree
    ov = {} if seed is None else {"seed": seed}
    tag = seed or "f"
    a, ra, da = _run(cfg, pol, f"TG_plain{tag}", ov)
    b, rb, db = _run(cfg, pol, f"TG_neg{tag}", {**ov, "reward_sign": dict(OV)})
    assert a["state"] == b["state"] == "PASS", (a["failed"], b["failed"])
    assert len(ra) == len(rb) and all(x["sign_mode"] == "negate" for x in rb)
    for x in rb:
        raw, used = SG._floats(x, "raw_rewards"), SG._floats(x, "sign_reward_used")
        assert used == [-v for v in raw] and abs(float(x["reward_mean"]) - np.mean(raw)) < 1e-6
    for f in ("raw_rewards", "reward_mean", "reward_std"):
        assert ra[0][f] == rb[0][f], f
    assert np.allclose(SG._floats(rb[0], "advantage_values"), [-v for v in SG._floats(ra[0], "advantage_values")], atol=1e-6)
    la, lb = _state(da), _state(db)
    assert any(not torch.equal(la["lora"][k], lb["lora"][k]) for k in la["lora"])
    for d in (da, db):                                  # validation keeps the sign of the reward model: score the stored clips again
        v = C.read_csv(d / "val_m3.csv")
        assert {int(x["round"]) for x in v} > {0}
        for x in v:
            assert abs(float(x["m3"])) > 0.01 and abs(float(x["m3"]) - _fresh_score(x, cfg)) < 1e-3, (x["round"], x["sample_id"])
    c = {"train": cfg["train"]}
    assert SG.log_checks(rb, c) == {"mode": True, "reward_used": True, "advantages": True}
    first = lambda col, f: [dict(rb[0], **{col: ";".join(str(t) for t in f(SG._floats(rb[0], col)))}), *rb[1:]]     # noqa: E731
    bump = lambda v: [v[0] + 1e-3, *v[1:]]                                                                         # noqa: E731
    assert not SG.log_checks([dict(rb[0], sign_mode="keep"), *rb[1:]], c)["mode"]
    assert not SG.log_checks(first("sign_reward_used", bump), c)["reward_used"]
    assert not SG.log_checks(first("raw_rewards", bump), c)["reward_used"]
    assert not SG.log_checks(first("advantage_values", bump), c)["advantages"]
    assert not SG.log_checks(first("sign_reward_used", lambda v: [-t for t in v]), c)["reward_used"]
    assert not SG.log_checks(first("advantage_values", lambda v: [-t for t in v]), c)["advantages"]
    assert not any(SG.log_checks([], c).values()) and not any(SG.log_checks(ra, c).values())
