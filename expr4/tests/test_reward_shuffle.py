"""Shuffled-reward control (ext/docs/SHUFFLE_CONTROL_PREREG.md): the reward_shuffle override in ext/train_variant.py +
ext/reward_shuffle.py, its three YAMLs and the preregistered analysis. CPU only, synthetic data / fake policy."""
import copy
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

import common as C
import test_ext_train_helpers as H

from ext import reward_shuffle as SH  # noqa: E402
from ext import run_ext as R  # noqa: E402

EXP = Path(__file__).resolve().parent.parent / "ext" / "experiments"
SEEDS = (42, 43, 44)
NEW = [f"SHUF_NFT_s{s}" for s in SEEDS]
OV = {"mode": "within_prompt"}
FORBIDDEN = ("bach" + "elor1", "icc" + "id", "/shared/", "/home/", "c:" + "/users", "app" + "data")   # split on purpose
needs_tree = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")


# ---------------------------------------------------------------------------------------------------- the order
def test_order_is_uniform_and_uncorrelated_with_the_reward():
    """All 24 orders (identity included) are equally likely and the mean correlation is 0, not -1/3 (derangement)."""
    n = 12000
    seen = {p: 0 for p in itertools.permutations(range(4))}
    x, c = np.array([0.1, 0.9, 0.4, -0.3]), []
    for r in range(n):
        p = SH.permutation(7, r, 4)
        seen[tuple(p)] += 1
        c.append(SH.correlation(x[p], x))
    e = n / 24
    assert sum((v - e) ** 2 / e for v in seen.values()) < 49.7                       # chi-square, 23 df, p = 0.001
    assert abs(np.mean(c)) < 4 / np.sqrt(3 * n)                                     # variance of the correlation = 1/3


def test_order_depends_on_seed_and_round_only():
    a = [SH.permutation(42, r, 4) for r in range(1, 126)]
    assert a == [SH.permutation(42, r, 4) for r in range(1, 126)]
    assert a != [SH.permutation(43, r, 4) for r in range(1, 126)]
    # the realised orders stated in the preregistration
    for s, identity, corr in ((42, 2, -0.003), (43, 4, -0.008), (44, 4, -0.059)):
        fixed = np.array([sum(k == v for k, v in enumerate(SH.permutation(s, r, 4))) for r in range(1, 126)])
        assert int((fixed == 4).sum()) == identity and round(float(((fixed - 1) / 3).mean()), 3) == corr


def test_step_keeps_the_reward_values():
    rewards = [0.3, -0.2, 0.9, 0.1]
    s = SH.step(rewards, 42, 5)
    p = s["log"]["shuf_perm"]
    assert sorted(s["reward_used"]) == sorted(rewards) and s["log"]["shuf_reward_used"] == [rewards[k] for k in p]
    assert SH.step([0.5] * 4, 42, 5)["log"]["shuf_corr"] != SH.step([0.5] * 4, 42, 5)["log"]["shuf_corr"]   # nan


# ---------------------------------------------------------------------------------------------------- guards
def test_settings_refuse_everything_that_is_not_preregistered():
    assert SH.settings(dict(OV), "diffusion_nft", {"rounds": 125, "seed": 43, "reward_shuffle": OV}) == OV
    for v, m, ov in ((OV, "ddpo", {"reward_shuffle": OV}), ({"mode": "derangement"}, "diffusion_nft", {}),
                     ({"mode": "within_prompt", "seed": 1}, "diffusion_nft", {}), (True, "diffusion_nft", {}),
                     (OV, "diffusion_nft", {"reward_shuffle": OV, "train.learning_rate": 3e-4})):
        with pytest.raises(ValueError):
            SH.settings(v, m, ov)


def test_resolved_config_differs_from_the_control_only_in_the_switch():
    from ext import train_variant as TV
    full = C.load_config()
    for s in SEEDS:
        a, b = (R.load_experiment(i) for i in (f"P2_RSF_base_s{s}", f"SHUF_NFT_s{s}"))
        ra, rb = (TV.apply_overrides(full, TV._method(e), e["overrides"], n_train=200) for e in (a, b))
        assert rb["train"]["ext"].pop("reward_shuffle") == OV
        rb["train"]["ext"]["changed"].remove("reward_shuffle")
        assert ra == rb
        assert SH.run_seed(ra) == s


# ---------------------------------------------------------------------------------------------------- YAMLs
def test_yamls():
    order = json.loads((EXP / "ORDER.json").read_text(encoding="utf-8"))
    old = ({p.stem for p in EXP.glob("*.yaml")} | {x["exp_prefix"] for x in order["items"]}) - set(NEW)
    used = set()
    for s, i in zip(SEEDS, NEW):
        e, c = R.load_experiment(i), R.load_experiment(f"P2_RSF_base_s{s}")
        assert e["id"] == i and re.fullmatch(r"[A-Za-z0-9_]+", i) and len(i) <= 48
        assert not [o for o in old | (set(NEW) - {i}) if o.startswith(i) or i.startswith(o)], i
        k = e["controller"]
        assert k["lane"] == 1 and k["ws2_shared_clap"] is True and k["minutes"] >= 2 * e["minutes_estimate"]
        assert k["after"] == [f"P2_RSF_base_s{s}", "XS_smoke_train", "X00_devset"] and "after_ended" not in k
        used.add(k["priority"])
        x, y = copy.deepcopy(e), copy.deepcopy(c)
        assert x["overrides"].pop("reward_shuffle") == OV
        for d in (x, y):
            for f in ("id", "question", "minutes_estimate"):
                d.pop(f)
            for f in ("priority", "minutes", "after"):
                d["controller"].pop(f)
        assert x == y, i
        txt = (EXP / f"{i}.yaml").read_text(encoding="utf-8")
        assert "SHUFFLE_CONTROL_PREREG.md" in txt and not any(w in txt.lower() for w in FORBIDDEN), i
        assert "test_refs_dir" not in e
    assert len(used) == 3


def test_existing_items_do_not_see_the_new_code():
    from ext import train_variant as TV
    full = C.load_config()
    assert R.OPTIONAL_TRAINER_CODE["reward_shuffle"] == ["ext/reward_shuffle.py"]
    assert not any("reward_shuffle" in f for files in R.TRAINER_CODE.values() for f in files)
    for p in sorted(EXP.glob("*.yaml")):
        e = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        assert ("ext/reward_shuffle.py" in R.optional_code(e)) == (p.stem in NEW), p.stem
        if p.stem in NEW or e.get("type") != "train_variant" or e.get("variants"):
            continue
        try:
            r = TV.apply_overrides(full, TV._method(e), e.get("overrides") or {}, n_train=200)
        except (ValueError, NotImplementedError):
            continue
        assert "reward_shuffle" not in (r["train"].get("ext") or {}), p.stem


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


def _lora(run, r=3):
    import torch
    return torch.load(run / "checkpoints" / f"round_{r:03d}" / "state.pt", weights_only=False)


@needs_tree
def test_identity_order_reproduces_the_plain_run_bit_for_bit(tree, monkeypatch):
    """With the identity in every round the hook changes nothing: every shared log column and the LoRA are equal."""
    import torch
    cfg, pol = tree
    a, ra, da = _run(cfg, pol, "TS_plain", {})
    monkeypatch.setattr(SH, "permutation", lambda seed, r, G: list(range(G)))
    b, rb, db = _run(cfg, pol, "TS_identity", {"reward_shuffle": dict(OV)})
    assert a["state"] == b["state"] == "PASS", (a["failed"], b["failed"])
    assert not any(f in ra[0] for f in SH.SHUF_FIELDS) and all(f in rb[0] for f in SH.SHUF_FIELDS)
    shared = [f for f in ra[0] if f in rb[0]]
    assert set(ra[0]) == set(shared) and H.strip(ra, shared) == H.strip(rb, shared)
    la, lb = _lora(da), _lora(db)
    assert all(torch.equal(la["lora"][k], lb["lora"][k]) for k in la["lora"])
    assert not any("reward_shuffle" in k for k in la["code_sha256"])
    assert any(k.endswith("reward_shuffle.py") for k in lb["code_sha256"])


@needs_tree
def test_shuffled_run(tree):
    """Round 1 generates and scores the same clips as the plain run; the advantages follow the logged order; the log
    check finds a changed order, a changed score and a changed advantage."""
    import torch
    cfg, pol = tree
    a, ra, da = _run(cfg, pol, "TS_plain", {})
    b, rb, db = _run(cfg, pol, "TS_shuf", {"reward_shuffle": dict(OV)})
    assert b["state"] == "PASS", b["failed"]
    seed = int(cfg["seed"])
    moved = False
    for x in rb:
        p = SH.permutation(seed, int(x["round"]), 4)
        raw, used = SH._floats(x, "raw_rewards"), SH._floats(x, "shuf_reward_used")
        assert [int(v) for v in SH._floats(x, "shuf_perm")] == p and used == [raw[k] for k in p]
        moved |= p != [0, 1, 2, 3]
    assert moved
    assert ra[0]["raw_rewards"] == rb[0]["raw_rewards"]
    p = SH.permutation(seed, 1, 4)
    adv = SH._floats(ra[0], "advantage_values")
    assert np.allclose(SH._floats(rb[0], "advantage_values"), [adv[k] for k in p], atol=1e-6)
    la, lb = _lora(da), _lora(db)
    assert any(not torch.equal(la["lora"][k], lb["lora"][k]) for k in la["lora"])
    c = {"seed": seed, "train": cfg["train"]}
    assert all(SH.log_checks(rb, c).values())
    first = lambda col, f: [dict(rb[0], **{col: f(SH._floats(rb[0], col))}), *rb[1:]]
    j = lambda v: ";".join(str(t) for t in v)
    assert not SH.log_checks(first("shuf_perm", lambda v: j([int(t) for t in v[::-1]])), c)["order"]
    assert not SH.log_checks(first("shuf_reward_used", lambda v: j([v[0] + 1e-3, *v[1:]])), c)["reward_used"]
    assert not SH.log_checks(first("advantage_values", lambda v: j([v[0] + 1e-3, *v[1:]])), c)["advantages"]
    assert not SH.log_checks(rb, {"seed": seed + 1, "train": cfg["train"]})["order"]
    assert not any(SH.log_checks([], c).values())


@needs_tree
def test_seed_override_reaches_the_order(tree):
    cfg, pol = tree
    st, rows, _ = _run(cfg, pol, "TS_shuf43", {"seed": 43, "reward_shuffle": dict(OV)})
    assert st["state"] == "PASS", st["failed"]
    assert [[int(v) for v in SH._floats(x, "shuf_perm")] for x in rows] == [SH.permutation(43, int(x["round"]), 4) for x in rows]


# ---------------------------------------------------------------------------------------------------- analysis
def test_label_table():
    from ext.analysis import p2x_shuffle_control as A
    yes = {s: {"delta": 1.0, "ci95": [0.5, 1.5]} for s in SEEDS}
    weak = {**yes, 42: {"delta": 1.0, "ci95": [-0.1, 2.0]}}               # s42 interval includes 0
    flip = {**yes, 44: {"delta": -0.1, "ci95": [-1.0, 0.8]}}              # one seed has the other sign
    for no in (weak, flip):
        assert A.label(no, yes, no) == "REWARD"
        assert A.label(yes, no, no) == "TRAINING"
        assert A.label(no, no, no) == "UNRESOLVED"
    assert A.label(yes, yes, weak) == "BOTH"
    assert A.label(weak, yes, yes) == "REWARD + M3_ROSE"
    assert A.label({**yes, 43: None}, yes, weak) == "UNRESOLVED"


def test_analysis_amendment_1():
    from ext.analysis import p2x_shuffle_control as A
    c = A.round_correlations([{"shuf_corr": "0.5"}, {"shuf_corr": ""}, {"shuf_corr": "-1.0"}])
    assert c[0] == 0.5 and np.isnan(c[1]) and c[2] == -1.0
    inf = {"inf_s42": 1.4, "inf_s43": 1.8, "inf_s44": 1.4}
    full = A.update_size({**inf, "shuf_s42": 1.4, "shuf_s43": 1.8, "shuf_s44": 1.4})
    assert not full["open"] and full["ratio"][43] == 1.0
    assert A.update_size({**inf, "shuf_s42": 1.4, "shuf_s43": 0.9, "shuf_s44": 1.4})["open"]
    assert A.update_size({**inf, "shuf_s42": 1.4, "shuf_s43": 1.8})["open"]
