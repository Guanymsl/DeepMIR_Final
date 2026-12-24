"""Wave 33a (phase3/docs/W33_MECHANISM_PREREG.md): the five G2 YAMLs are exactly the approved items. CPU only."""
import json
import re
from pathlib import Path

import pytest
import yaml

import trainer_fakes as TF

if not TF.setup():
    pytest.skip("GCCA project (gcca_experiment) not found; set GCCA_ROOT", allow_module_level=True)

import common as C  # noqa: E402,F401

from ext import run_ext as R  # noqa: E402
from ext import w33 as W  # noqa: E402

EXP = Path(__file__).resolve().parent.parent / "ext" / "experiments"
HEADER = "# wave 33a (phase3/docs/W33_MECHANISM_PREREG.md)"
CKPT = {"W33_G2_CTL_s42": ("ctl_s42", "ext:W29_CTL_s42:r200", 1), "W33_G2_WEAK_s43": ("weak_s43", "ext:P2_Q4_high_weak_s43_u200:r200", 2),
        "W33_G2_WEAK_s44": ("weak_s44", "ext:P2_Q4_high_weak_s44_u200:r200", 1)}
NEW = ["W33_CHECK", *CKPT, "W33_G2_MAP"]
CONDS = ["full", "low04", "low06", "low08", "high06", "scale050", "scale075", "scale025", "scale0125"]
PIN = {"W33_G2_CTL_s42": "056a695a10eeb393eca97588a527a5d9efbd654f4c32ae54c755666b1227bab1",                # from the existing evaluations
       "W33_G2_WEAK_s43": "c6d4b18939770c8d675914ce90729e96d98e415b4c99cfd6d5a3bbb49a2c8b2d",
       "W33_G2_WEAK_s44": "8c70801a77626d6a95f9c41676ddfe6157ae6bca5620b4ca801de875e68dc5f8"}
FORBIDDEN = ("bach" + "elor1", "icc" + "id", "/shared/", "/home/", "c:" + "/users", "app" + "data")   # split on purpose
load = R.load_experiment


def test_the_items_are_exactly_the_approved_ones():
    assert sorted(p.stem for p in EXP.glob("W33_*.yaml") if p.read_text(encoding="utf-8").startswith(HEADER)) == sorted(NEW)
    order = json.loads((EXP / "ORDER.json").read_text(encoding="utf-8"))
    old = {p.stem for p in EXP.glob("*.yaml")} | {x["exp_prefix"] for x in order["items"]}
    for i in NEW:
        e = load(i)
        assert e["id"] == i and re.fullmatch(r"[A-Za-z0-9_]+", i) and len(i) <= 48
        assert not [o for o in old - {i} if o.startswith(i) or i.startswith(o)], i
        txt = (EXP / f"{i}.yaml").read_text(encoding="utf-8")
        assert not any(w in txt.lower() for w in FORBIDDEN), i
        assert "TEST" not in i and "test_refs_dir" not in e and "test100" not in txt and "overrides" not in e   # D100, no training
        R.handler(e["type"])
        assert R.optional_code(e) == [] and R.p3_gen_models(e) == []


@pytest.mark.parametrize("i", CKPT)
def test_g2_items(i):
    e, (_, ck, lane) = load(i), CKPT[i]
    assert e["type"] == "w33_eval" and e["dev_n"] == 100 and e["k"] == [0] and e["gpu_contains"] == "5070"
    arms = W._arms(e)
    assert [a["condition"] for a in arms] == ["base", *CONDS] == [a["name"] for a in arms]
    assert [a["model"] for a in arms] == ["base"] + [ck] * 9
    assert e["expected"] == {"clips": 1000} and e.get("score", True) is True
    assert e["checkpoint_sha256"] == {ck: PIN[i]}
    assert e["s7_audio"] == {"arm": "scale0125", "against": ["scale025", "scale050", "scale075", "full"], "prompts": 10,
                             "limit": i == "W33_G2_CTL_s42", "record_vs": "base"}
    s4 = e["s4"]
    assert ck in s4["select"].values()
    if i == "W33_G2_CTL_s42":                                                    # evaluated on the same card type before
        assert s4["mode"] == "same_card" and s4["tol"] == 0.001 and s4["file"] == "W29_EV_CTL_s42/per_clip.csv" and lane == 1
    else:                                                                        # trained and evaluated on the 5090
        assert s4["mode"] == "same_sign" and s4["file"] == ck.split(":")[1] + "/run/evd/per_clip.csv"
        assert s4["base_file"] == "X01_cfg_1v7/per_clip.csv"
        assert s4["base_select"] == {"block": "main", "model": "base", "cfg_scale": "1", "steps": "50"}


def test_check_and_map_items():
    c, m = load("W33_CHECK"), load("W33_G2_MAP")
    assert c["type"] == "w33_checks" and c["checkpoint"] == CKPT["W33_G2_CTL_s42"][1] and c["prompts"] == 10
    assert c["s6_steps"] == [20, 30] and c["expected"] == {"clips": 152} and "s6_tol" not in c
    assert (c["s6_same"], c["s6_different"]) == (1e-4, 5e-3) == (W.S6_SAME, W.S6_DIFFERENT)                # Amendment 1
    assert c["s7_scales"] == ["scale025", "scale050", "scale075"]                                 # no extra clips for scale0125
    assert c["checkpoint_sha256"] == {c["checkpoint"]: PIN["W33_G2_CTL_s42"]}
    assert m["type"] == "w33_map" and m["items"] == {n: i for i, (n, _, _) in CKPT.items()}
    assert sorted(m["conditions"]) == sorted(CONDS) and m["expected"] == {"folders": 30}


def test_controller_settings_and_dependencies():
    ctl = {i: load(i)["controller"] for i in NEW}
    assert sorted(ctl, key=lambda i: ctl[i]["priority"]) == NEW and [ctl[i]["priority"] for i in NEW] == [981, 982, 983, 984, 985]
    for i, c in ctl.items():
        lane = CKPT[i][2] if i in CKPT else 1
        need = [] if i == "W33_CHECK" else ["W33_CHECK"] if i in CKPT else list(CKPT)
        assert c["lane"] == lane and c["ws2_shared_clap"] is True and c["mem_gb"] <= 16 and "after_ended" not in c, i
        assert c["after"] == ["X00_devset"] + (["W30I_WS3_SMOKE"] if lane == 2 else []) + need, i
        assert load(i).get("requires_pass", []) == need, i
        assert c["minutes"] >= 2 * load(i)["minutes_estimate"], i


def test_nothing_else_depends_on_wave_33():
    for p in EXP.glob("*.yaml"):
        if not p.stem.startswith("W33_"):
            c = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("controller") or {}
            assert not [x for x in list(c.get("after") or []) + list(c.get("after_ended") or []) if x.startswith("W33_")], p.stem


def test_the_document_states_the_limits():
    t = " ".join((EXP.parent.parent / "phase3" / "docs" / "W33_MECHANISM_PREREG.md").read_text(encoding="utf-8").split())
    for w in ("exploratory development-set runs", "**No test100 evaluation**", "No 5090 and no ws4 job", "all other items need its PASS",
              "may be rerun **once**", "5 items", "with its new sha256, before the first G2 metric is read", "the script decides",
              "94fb3bfc94a22b98551f172275ff25de25f25e90b244347a4218f269c0df49ed",                      # GPU_SPEC.md v2.2
              "b63a72124ba3724bbdd11882a0e9dfcb2ff2455d732163e6e0207d19d8544ca4",                      # g2_analyze.py
              "max(2 x the relative rms of S0, 1e-3) for all 10 prompts", "at least 9 of the 10 prompts", "in all six pairs",
              "**not** the final version of the rules", "v2.3", "`scale0125`", "approved by the project owner on 2026-12-24",
              "counts as untestable", "replaced by §7, Amendment 1", "exactly one more run of `W33_CHECK`", "<= 1e-4 | >= 5e-3 |",
              "E1 may be deployed only if the largest relative rms is <= 1e-4", "3000 clips, exactly 300 of them `scale0125`",
              "e8b1b2c652aed9e678c432ee6efd3421dbed5be3d23f2bd75aaf3fa207814c97",                      # g2_analyze.py v2.3
              *PIN.values()):
        assert w in t, w
