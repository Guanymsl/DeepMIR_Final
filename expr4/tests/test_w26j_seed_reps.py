"""Wave 26j Part A (ext/docs/PHASE2X_W26J_PREREG.md): outcome-independent s43/s44 replicates of the 26f / 26i arms.

Each replicate is its s42 YAML with only seed, id, question, header comment, priority and the `after` on its s42 arm
changed; lane-0 replicates keep the P3X s44 barrier.
"""
import hashlib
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
    if cb["lane"] == 0 or src.startswith("P2_XM_"):      # XM keeps the barrier on its amendment-1 / 1B lane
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


# XM_EPS_PREREG_AMENDMENT_1 (A1) / 1B (node split): the six XM YAMLs differ from their reviewed text (sha256 pinned below)
# only in controller.lane, the card words of `question` and one added comment line, equally in s42 and its replicates.
XM_ORIG = {"P2_XM_ddpo_b903em6_s42": "7c6a749af769015fe89d5a46674e588e1dc69c0969799928c3cea0ca33643548",
           "P2_XM_ddpo_b903em6_s43": "d625174b204a44cca9e591156b087ff31257bda0efc12aad66e80ee8ca9245b0",
           "P2_XM_ddpo_b903em6_s44": "5738c327ccaf7391940482ecbb627ab86522d3fa1d4903936449d03944677b4d",
           "P2_XM_nft_c4428em6_s42": "eb598625cb49c382abe83f3298a4b7ce3c8649027b2547ca06dc77847602584f",
           "P2_XM_nft_c4428em6_s43": "374e1826dd85939b21d13a3ee4c2867688c32bd651dea6c066b01295b4609513",
           "P2_XM_nft_c4428em6_s44": "2005f740073f834469b1089e9bf3c436e01d53c2fbd228c1ab074a990687ef30"}
XM_NODE = {"ddpo_b903em6": ("third", 2, "1b"), "nft_c4428em6": ("fourth", 3, "1")}      # all seeds of an arm on one node


@pytest.mark.parametrize("name", sorted(XM_ORIG))
def test_xm_amendment1_changes_only_lane_card_words_and_comment(name):
    gpu, lane, am = XM_NODE[name[len("P2_XM_"):-4]]
    t = (EXP / f"{name}.yaml").read_text(encoding="utf-8")
    note = [ln for ln in t.splitlines(True) if ln.startswith("# XM_EPS_PREREG_AMENDMENT_1")]
    assert len(note) == 1 and f"{gpu} GPU (RTX 5070 Ti, lane {lane})" in note[0]
    new_q = f"RTX 5070 Ti {gpu} GPU (amendment {am})"
    assert t.count(new_q) == 1 and "RTX 5090" not in t and t.count(f"\n  lane: {lane}\n") == 1
    assert _load(name)["controller"]["lane"] == lane and new_q in _load(name)["question"]
    back = t.replace(note[0], "").replace(new_q, "RTX 5090").replace(f"\n  lane: {lane}\n", "\n  lane: 0\n")
    assert hashlib.sha256(back.encode("utf-8")).hexdigest() == XM_ORIG[name]
