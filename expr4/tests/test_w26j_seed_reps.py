"""Wave 26j Part A (ext/docs/PHASE2X_W26J_PREREG.md): outcome-independent s43/s44 replicates of the 26f / 26i arms.

Each replicate is its s42 YAML with only seed, id, question, header comment, priority and the `after` on its s42 arm
changed; lane-0 replicates keep the P3X s44 barrier.
"""
import re
from pathlib import Path

import pytest
import yaml

import common as C
from ext import train_variant as TV

EXP = Path(__file__).resolve().parents[1] / "ext" / "experiments"
FORBIDDEN = ("bach" + "elor1", "icc" + "id")              # cluster account / host names (spelled split on purpose)
BARRIER = ["P3X_TEST_R0_s44", "P3X_TEST_R1_s44", "P3X_TEST_R2_s44"]
SOURCES = {0: ["P2_XM_nft_c4428em6_s42", "P2_XM_ddpo_b903em6_s42"],
           1: ["P2_RSF_base_s42", "P2X_RUB_r32a64g_s42", "P2X_RUB_k40s3_s42", "P2X_RUB_ema09_s42", "P2_RSF_pooled_s42",
               "P2_RSF_lr3e4_s42", "P2_RSF_cref1e3_s42", "P2_RSF_ts39_s42", "P2_RSF_p8bstd_s42"]}


def _priorities():
    out = {}
    for lane, start in ((0, 200), (1, 220)):            # whole s43 set first, then s44 (prereg Part A, order)
        p = start
        for s in (43, 44):
            for src in SOURCES[lane]:
                out[(src, s)] = p
                p += 1
    return out


PRIORITY = _priorities()
REPS = [(src, s, src[:-3] + f"s{s}") for (src, s) in PRIORITY]


def _load(i):
    return yaml.safe_load((EXP / f"{i}.yaml").read_text(encoding="utf-8"))


def test_exact_replicate_set():
    have = {p.stem for p in EXP.glob("*.yaml") if re.match(r"(P2_XM_|P2_RSF_|P2X_RUB_).*_s4[34]$", p.stem)}
    assert have == {r for _, _, r in REPS}
    assert sorted(PRIORITY.values()) == list(range(200, 204)) + list(range(220, 238))


@pytest.mark.parametrize("src,s,rep", REPS)
def test_only_allowed_fields_differ(src, s, rep):
    txt = (EXP / f"{rep}.yaml").read_text(encoding="utf-8")
    assert txt.startswith("# Wave 26j (ext/docs/PHASE2X_W26J_PREREG.md)") and src in txt.splitlines()[1]
    assert not any(w in txt.lower() for w in FORBIDDEN)
    assert not re.search(r"/home/|/scratch/|/mnt/|/shared/|[A-Za-z]:\\\\", txt)
    a, b = _load(src), _load(rep)
    assert b["id"] == rep and len(rep) <= 48 and f"s{s}" in b["question"] and src in b["question"]
    assert "seed" not in a["overrides"] and b["overrides"] == {**a["overrides"], "seed": s}
    ca, cb = dict(a["controller"]), dict(b["controller"])
    assert cb.pop("priority") == PRIORITY[(src, s)] and ca.pop("priority") < 200
    assert cb.pop("after") == [src] + ca.pop("after")
    assert ca == cb                     # lane, minutes, mem_gb, cpus, after_ended, ws2_shared_clap unchanged
    if cb["lane"] == 0:
        assert cb["after_ended"] == BARRIER
    drop = ("id", "question", "overrides", "controller")
    assert {k: v for k, v in a.items() if k not in drop} == {k: v for k, v in b.items() if k not in drop}


@pytest.mark.parametrize("src,s,rep", REPS)
def test_replicate_resolves_with_the_new_seed(src, s, rep, tmp_path):
    from ext import run_ext as R
    e = R.load_experiment(rep)
    R.handler(e["type"])
    full = C.load_config(root=tmp_path)
    if e["type"] == "rubric_variant":
        from ext import rubric_variant as RV
        p = RV.plan(full, e, tmp_path / rep)                        # raises if `expected` != the plan
        p42 = RV.plan(full, _load(src), tmp_path / src)
        assert p["expected"] == p42["expected"]
        assert p["train_fingerprint"] != p42["train_fingerprint"]
        cfg = p["cfg"]
    else:
        assert e["type"] == "train_variant"
        cfg = TV.apply_overrides(full, TV._method(e), e["overrides"], n_train=200)
        cfg42 = TV.apply_overrides(full, TV._method(e), _load(src)["overrides"], n_train=200)
        assert TV.expected_counts(cfg) == TV.expected_counts(cfg42)
        assert C.train_fingerprint(cfg) != C.train_fingerprint(cfg42)
    assert int(cfg["train"]["lora"]["init_seed"]) == s and "seed" in cfg["train"]["ext"]["changed"]
