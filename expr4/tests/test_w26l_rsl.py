"""Wave 26l (ext/docs/PHASE2X_W26L_PREREG.md): reference regularization vs the LR-3e-4 collapse, RTX 5070 Ti.

Each arm is the 26f RSF base recipe (formal NFT, 125 updates) with only learning_rate / nft.reference_coefficient changed;
s43/s44 replicates add only `seed` and wait for their own s42 arm.
"""
import re
from pathlib import Path

import pytest
import yaml

import common as C
from ext import train_variant as TV

EXP = Path(__file__).resolve().parents[1] / "ext" / "experiments"
FORBIDDEN = ("bach" + "elor1", "icc" + "id")
ARMS = {"P2_RSL_lr3e4_c1": {"learning_rate": 0.0003, "nft.reference_coefficient": 1.0},
        "P2_RSL_lr3e4_c1e2": {"learning_rate": 0.0003, "nft.reference_coefficient": 0.01},
        "P2_RSL_lr2e4": {"learning_rate": 0.0002}}
ITEMS = [(stem, s, f"{stem}_s{s}") for s in (42, 43, 44) for stem in ARMS]
PRIORITY = {i: 238 + k for k, (_, _, i) in enumerate(ITEMS)}


def _load(i):
    return yaml.safe_load((EXP / f"{i}.yaml").read_text(encoding="utf-8"))


def test_exact_set_and_priorities():
    have = {p.stem for p in EXP.glob("P2_RSL_*.yaml")}
    assert have == {i for _, _, i in ITEMS}
    assert sorted(PRIORITY.values()) == list(range(238, 247))


@pytest.mark.parametrize("stem,s,i", ITEMS)
def test_arm_differs_from_rsf_base_only_as_preregistered(stem, s, i):
    txt = (EXP / f"{i}.yaml").read_text(encoding="utf-8")
    assert txt.startswith("# Wave 26l (ext/docs/PHASE2X_W26L_PREREG.md)")
    assert not any(w in txt.lower() for w in FORBIDDEN)
    assert not re.search(r"/home/|/scratch/|/mnt/|/shared/|[A-Za-z]:\\\\", txt)
    base, y = _load("P2_RSF_base_s42"), _load(i)
    assert y["id"] == i and len(i) <= 44
    want = {**base["overrides"], **ARMS[stem]}
    if s != 42:
        want["seed"] = s
    assert y["overrides"] == want
    cb, cy = dict(base["controller"]), dict(y["controller"])
    assert cy.pop("priority") == PRIORITY[i] and cb.pop("priority") < 238
    after = cy.pop("after")
    assert after == ([] if s == 42 else [f"{stem}_s42"]) + cb.pop("after")
    assert cb == cy                                     # lane 1, minutes, mem_gb, cpus, ws2_shared_clap
    assert cy["lane"] == 1 and 10 <= cy["minutes"] <= 1200 and cy["mem_gb"] <= 50
    drop = ("id", "question", "overrides", "controller")
    assert {k: v for k, v in base.items() if k not in drop} == {k: v for k, v in y.items() if k not in drop}


@pytest.mark.parametrize("stem,s,i", ITEMS)
def test_resolves_with_the_intended_lr_cref_and_seed(stem, s, i, tmp_path):
    from ext import run_ext as R
    e = R.load_experiment(i)
    R.handler(e["type"])
    assert e["type"] == "train_variant"
    full = C.load_config(root=tmp_path)
    cfg = TV.apply_overrides(full, TV._method(e), e["overrides"], n_train=200)
    base = TV.apply_overrides(full, TV._method(e), _load("P2_RSF_base_s42")["overrides"], n_train=200)
    assert TV.expected_counts(cfg) == TV.expected_counts(base)
    assert C.train_fingerprint(cfg) != C.train_fingerprint(base)
    lr = ARMS[stem]["learning_rate"]
    assert abs(float(cfg["train"]["methods"]["diffusion_nft"]["learning_rate"]) - lr) < 1e-12
    cref = ARMS[stem].get("nft.reference_coefficient")
    got = float(cfg["train"]["diffusion_nft"]["reference_coefficient"])
    assert abs(got - (cref if cref is not None else float(base["train"]["diffusion_nft"]["reference_coefficient"]))) < 1e-12
    assert int(cfg["train"]["lora"]["init_seed"]) == (s if s != 42 else int(base["train"]["lora"]["init_seed"]))
