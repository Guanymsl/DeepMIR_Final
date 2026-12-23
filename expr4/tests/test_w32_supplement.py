"""Wave 32 (phase3/docs/W29_PILOT_PREREG_AMENDMENT_2.md): exploratory seeds 43 / 44 of the wave-29 pilots. The 19 YAMLs
must be the preregistered W29 seed 43 / 44 items except for ids, card settings and the seed 42 requirement. CPU only."""
import copy
import json
import re
from pathlib import Path

import pytest
import yaml

import common as C

from ext import run_ext as R  # noqa: E402
from ext import w29 as W  # noqa: E402

EXP = Path(__file__).resolve().parent.parent / "ext" / "experiments"
HEADER = "# wave 32 (phase3/docs/W29_PILOT_PREREG_AMENDMENT_2.md)"
NEW = sorted(p.stem for p in EXP.glob("*.yaml") if p.read_text(encoding="utf-8").startswith(HEADER))
KINDS = ("BASEF", "CTL", "FOA", "LAG", "EV_CTL", "EV_FOA", "EV_LAG", "GATE_FOA", "GATE_LAG")
LANE = {43: 1, 44: 2}
BASE = {43: "W29_EV_BASE", 44: "W32_EV_BASE_ws3"}
FORBIDDEN = ("bach" + "elor1", "icc" + "id", "/shared/", "/home/", "c:" + "/users", "app" + "data")   # split on purpose
load = R.load_experiment


def _seed(i):
    return 44 if i == BASE[44] else int(i[-2:])


def _original(i):
    return "W29_EV_BASE" if i == BASE[44] else i.replace("W32_", "W29_")


def test_the_items_are_exactly_the_approved_ones():
    assert set(NEW) == {f"W32_{k}_s{s}" for k in KINDS for s in (43, 44)} | {BASE[44]} and len(NEW) == 19
    assert NEW == sorted(p.stem for p in EXP.glob("W32_*.yaml"))
    order = json.loads((EXP / "ORDER.json").read_text(encoding="utf-8"))
    old = {p.stem for p in EXP.glob("*.yaml")} | {x["exp_prefix"] for x in order["items"]}
    for i in NEW:
        e = load(i)
        assert e["id"] == i and re.fullmatch(r"[A-Za-z0-9_]+", i) and len(i) <= 48
        assert not [o for o in old - {i} if o.startswith(i) or i.startswith(o)], i
        txt = (EXP / f"{i}.yaml").read_text(encoding="utf-8")
        assert not any(w in txt.lower() for w in FORBIDDEN), i
        assert "TEST" not in i and "test_refs_dir" not in e                                  # D100 only, never test100
        R.handler(e["type"])


@pytest.mark.parametrize("i", NEW)
def test_same_as_the_preregistered_item(i):
    """After mapping W32 ids back to W29 ids, only question / requires_pass / controller (and the Base item of the seed 44
    gates) may differ from the wave-29 original."""
    new, old = copy.deepcopy(load(i)), copy.deepcopy(load(_original(i)))
    for e in (new, old):
        for k in ("question", "requires_pass", "controller"):
            e.pop(k, None)
    s = json.dumps(new, sort_keys=True).replace(BASE[44], "W29_EV_BASE").replace("W32_", "W29_")
    assert json.loads(s) == old
    assert new.get("overrides", {}).get("seed", _seed(i)) == _seed(i) == new.get("seed", _seed(i))


@pytest.mark.parametrize("i", NEW)
def test_controller_settings(i):
    """Card, limits and dependencies: one card per seed, own inputs only, no seed 42 gate, no other wave-32 seed."""
    e, s = load(i), _seed(i)
    c, o = e["controller"], load(_original(i))["controller"]
    assert c["lane"] == LANE[s] and 970 <= c["priority"] <= 980 and c["ws2_shared_clap"] is True
    assert c["minutes"] == o["minutes"] and c["cpus"] == o["cpus"]
    train = e["type"] == "train_variant"
    assert c["mem_gb"] == (12 if train and s == 44 else o["mem_gb"])
    assert ("W30I_WS3_SMOKE" in c["after"]) == (s == 44)
    assert set(c["after"]) - {"W30I_WS3_SMOKE"} == set(o["after"])
    kind = i[4:-4]
    needs = {"LAG": {f"W32_BASEF_s{s}"}, "EV_CTL": {f"W32_CTL_s{s}"}, "EV_FOA": {f"W32_FOA_s{s}"},
             "EV_LAG": {f"W32_LAG_s{s}"}}.get(kind, set())
    assert set(e.get("requires_pass", [])) == needs
    if e["type"] == "w29_gate":
        arm = kind[-3:]
        needs = {f"W32_{x}_s{s}" for x in ("CTL", arm, "EV_CTL", f"EV_{arm}")} | ({BASE[44]} if s == 44 else set())
        assert e["criteria"] == W.CRITERIA and e["base"] == {"eval": BASE[s], "spec": "base"}
    assert set(c.get("after_ended", [])) == needs
    if needs:                                                   # inputs come first in the lane's priority order
        assert max(load(x)["controller"]["priority"] for x in needs) < c["priority"]


def test_one_priority_order_per_lane():
    for lane, n in ((1, 9), (2, 10)):
        p = [load(i)["controller"]["priority"] for i in NEW if load(i)["controller"]["lane"] == lane]
        assert len(p) == n == len(set(p))


def test_nothing_else_depends_on_the_supplement():
    for p in EXP.glob("*.yaml"):
        if p.stem not in NEW:
            c = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("controller") or {}
            assert not (set(c.get("after") or []) | set(c.get("after_ended") or [])) & set(NEW), p.stem


def test_resolved_training_config_is_the_preregistered_one(tmp_path):
    from ext import train_variant as TV
    full = C.load_config(root=tmp_path)
    for s in (43, 44):
        for a in ("CTL", "FOA", "LAG"):
            r = [TV.apply_overrides(full, "diffusion_nft", load(f"{w}_{a}_s{s}")["overrides"], n_train=200)["train"]
                 for w in ("W32", "W29")]
            txt = [json.dumps(x, sort_keys=True, default=str).replace("W32_", "W29_") for x in r]
            assert txt[0] == txt[1]


def test_code_lists():
    for i in NEW:                              # the inventory tests of test_reg_match / test_p3_evd leave these to this test
        e = load(i)
        assert R.optional_code(e) == (["ext/w29.py"] if e["type"] == "train_variant" else []), i
        assert R.p3_gen_models(e) == [], i


def test_the_amendment_states_the_limits():
    t = (EXP.parent.parent / "phase3" / "docs" / "W29_PILOT_PREREG_AMENDMENT_2.md").read_text(encoding="utf-8")
    flat = " ".join(t.split())
    for w in ("exploratory", "Both seed 42 gates FAILed", "**never** reported as \"replicated\"", "No test100 evaluation",
              "may be rerun **once**", "19 items"):
        assert w in flat, w
