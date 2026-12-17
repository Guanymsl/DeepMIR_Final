"""ext/experiments/{T*, X08_gradbank, XS_smoke_train}.yaml (owner: trainer): one YAML per pre-registered training
variant, `expected` equal to the trainer's own plan, controller block within the lane limits, no private data."""
import math
import re
from pathlib import Path

import pytest
import yaml

import common as C
from ext import train_variant as TV

EXP = Path(__file__).resolve().parents[1] / "ext" / "experiments"
T_IDS = [f"T{i:02d}" for i in range(1, 41) if i not in (31, 32)]          # T31 / T32 pending on X07: no YAML
LANE0 = {"X08_gradbank", "T02", "T04", "T09", "T10", "T12", "T19", "T20", "T23", "T24", "T29", "T30", "XS_smoke_train"}   # XS_smoke_train: lane 0 since phase 24e (user decision 2026-12-17, ws2 down)
MINE = T_IDS + ["X08_gradbank", "XS_smoke_train"]


def _load(i):
    return yaml.safe_load((EXP / f"{i}.yaml").read_text(encoding="utf-8"))


def test_one_yaml_per_variant():
    have = {p.stem for p in EXP.glob("T*.yaml")}
    assert have == set(T_IDS)
    assert (EXP / "X08_gradbank.yaml").is_file() and (EXP / "XS_smoke_train.yaml").is_file()


@pytest.mark.parametrize("i", MINE)
def test_controller_block(i):
    e = _load(i)
    assert e["id"] == i and e["type"] in ("train_variant", "grad_bank")
    c = e["controller"]
    assert set(c) == {"lane", "minutes", "mem_gb", "cpus", "after"}
    assert c["lane"] == (0 if i in LANE0 else 1)
    assert all(isinstance(c[k], int) and not isinstance(c[k], bool) for k in ("lane", "minutes", "mem_gb", "cpus"))
    assert 10 <= c["minutes"] <= (600 if c["lane"] == 0 else 1200)
    assert c["minutes"] == math.ceil(1.5 * e["minutes_estimate"])
    assert 1 <= c["mem_gb"] <= (100 if c["lane"] == 0 else 50) and 1 <= c["cpus"] <= 16
    want_after = {"XS_smoke_train": [], "X08_gradbank": ["XS_smoke_train"]}.get(i, ["XS_smoke_train", "X00_devset"])
    assert c["after"] == want_after


@pytest.mark.parametrize("i", T_IDS)
def test_expected_matches_the_trainer_plan(i, tmp_path):
    e = _load(i)
    full = C.load_config(root=tmp_path)
    m = TV._method(e)
    cfg = TV.apply_overrides(full, m, e["overrides"], n_train=200)
    assert TV.expected_counts(cfg) == e["expected"]
    assert C.train_fingerprint(cfg) != C.train_fingerprint(full)          # every variant changes the config
    assert set(cfg["train"]["ext"]["changed"]) <= set(e["overrides"]) | {"prompt_order"}
    tc = cfg["train"]
    if not tc["ext"].get("adaptive_g"):
        assert e["expected"]["backward_calls"] == tc["group_size"] * tc["rounds"] * tc["train_timesteps_per_sample"]


def test_gradbank_and_smoke_yaml(tmp_path):
    from ext import gradbank as GB
    x = _load("X08_gradbank")
    assert x["expected"] == GB.expected_counts(x) and x["n_prompts"] == 32 and x["n_samples"] == 16
    assert x["states"] == list(GB.STATES)
    s = _load("XS_smoke_train")
    full = C.load_config(root=tmp_path)
    for v in s["variants"]:
        TV.apply_overrides(full, TV._method(v), v["overrides"], n_train=200)       # every variant resolves
    hooks = set().union(*(set(v["overrides"]) for v in s["variants"]))
    assert hooks >= {"seed", "group_size", "rounds", "advantage", "adaptive_reference", "prompt_sampling", "adaptive_g",
                     "nft.old_decay", "nft.reference_coefficient", "learning_rate", "kl_beta",
                     "train_timesteps_per_sample"}
    assert max(v["overrides"].get("group_size", 0) for v in s["variants"]) == 32
    assert sum(bool(v.get("resume_test")) for v in s["variants"]) == 2 and sum(bool(v.get("evd")) for v in s["variants"]) == 1


@pytest.mark.parametrize("i", MINE)
def test_no_private_data(i):
    text = (EXP / f"{i}.yaml").read_text(encoding="utf-8")
    assert not re.search(r"/home/|/scratch/|/mnt/|/data/|[A-Za-z]:\\\\|youtube|ytid", text, re.I)
