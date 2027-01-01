"""F1 and F2 (phase3/docs/f1f2/): the nine YAMLs are exactly the frozen items, and they agree with the frozen analysis scripts. CPU only."""
import copy
import hashlib
import importlib
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

import trainer_fakes as TF

if not TF.setup():
    pytest.skip("GCCA project (gcca_experiment) not found; set GCCA_ROOT", allow_module_level=True)

import common as C  # noqa: E402

from ext import run_ext as R  # noqa: E402
from ext import w33 as W  # noqa: E402

EXP = Path(__file__).resolve().parent.parent / "ext" / "experiments"
DOCS = EXP.parent.parent / "phase3" / "docs" / "f1f2"
SEEDS = (42, 43, 44)
F1 = [f"F1_{k}_s{s}" for k in ("INF", "SHUF") for s in SEEDS]
F2 = [f"FLIP_NFT_s{s}" for s in SEEDS]
COND = {"F1_INF_s42": "scale0742", "F1_INF_s43": "scale0512", "F1_INF_s44": "scale0873",
        "F1_SHUF_s42": "scale1_347", "F1_SHUF_s43": "scale1_952", "F1_SHUF_s44": "scale1_146"}
PIN = {"F1_INF_s42": "cec6d0e861cccef14f590794633687cedaa589d09c02e3886536e91278d1de85",       # result.evd.checkpoint_sha256 of the
       "F1_INF_s43": "3253b2bc0a8492bb42fcef3524906366b2160e1c1c81eca27f3b2af808642951",       # accepted training items
       "F1_INF_s44": "69f4de91970a4ac068a1cd6e2ee892d9e60377209396f3a53a4fa5f4431c32ce",
       "F1_SHUF_s42": "dec1e3d8204ebe85994f8b4f0205e5e27bc42789d8963424fed416e46cf68a6e",
       "F1_SHUF_s43": "f5a7f9e858d94e10f23011f26ba03cc17f86beaadda29f81c3ef9df7eccac3ce",
       "F1_SHUF_s44": "8bebd6e3eb38b93828ee2fe812cc1866cba8caf95311fa87e2308bc6e775d101"}
STAMP = "e4818f360275e03e2afb51c0538b4fb9b1a067d9d2dedd1fca0cbe173fda3fc7"                      # of SHA256SUMS, 2026-12-25T19:44:48Z
FORBIDDEN = ("bach" + "elor1", "icc" + "id", "/shared/", "/home/", "c:" + "/users", "app" + "data")   # split on purpose
LATER = [f"P2_Q4_high_weak_s{s}_u200" for s in (45, 46, 47)]                                   # tests/test_s6_items.py
LATER += [p.stem for p in EXP.glob("RD*.yaml") if p.stem.startswith(("RD_", "RD50_", "RD1_"))]          # tests/test_rd1_trainer.py
load = R.load_experiment


@pytest.fixture
def frozen(monkeypatch):
    monkeypatch.syspath_prepend(str(DOCS))
    yield importlib.import_module("f1_matched_size"), importlib.import_module("f2_sign_flip"), importlib.import_module("f12_common")
    for m in ("f1_matched_size", "f2_sign_flip", "f12_common"):
        sys.modules.pop(m, None)


def test_the_rules_are_the_stamped_files():
    raw = (DOCS / "SHA256SUMS").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == STAMP
    listed = dict(reversed(x.split(maxsplit=1)) for x in raw.decode().splitlines())
    listed = {k.lstrip("*"): v for k, v in listed.items()}
    assert set(listed) | {"SHA256SUMS"} == {p.name for p in DOCS.iterdir() if p.is_file()}
    for f, want in listed.items():
        assert C.sha256_file(DOCS / f) == want, f


def test_ids_and_controller_settings():
    order = json.loads((EXP / "ORDER.json").read_text(encoding="utf-8"))
    new = F1 + F2
    assert sorted(p.stem for p in [*EXP.glob("F1_*.yaml"), *EXP.glob("FLIP_*.yaml")]) == sorted(new)
    old = {p.stem for p in EXP.glob("*.yaml")} | {x["exp_prefix"] for x in order["items"]}
    rest = [((yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("controller") or {}).get("priority", 0)
            for p in EXP.glob("*.yaml") if p.stem not in new and p.stem not in LATER]
    prio = [load(i)["controller"]["priority"] for i in new]
    assert prio == sorted(set(prio)) and prio[0] > max(rest)                          # F1, then F2, after everything else
    for i in new:
        e, k = load(i), load(i)["controller"]
        txt = (EXP / f"{i}.yaml").read_text(encoding="utf-8")
        assert e["id"] == i and re.fullmatch(r"[A-Za-z0-9_]+", i) and len(i) <= 48
        assert not [o for o in old - {i} if o.startswith(i) or i.startswith(o)], i
        assert not any(w in txt.lower() for w in FORBIDDEN) and "test100" not in txt and "test_refs_dir" not in e, i
        assert k["lane"] == 1 and k["ws2_shared_clap"] is True and k["minutes"] >= 2 * e["minutes_estimate"] and "after_ended" not in k, i
        assert k["queue"] is False, i                                                  # the controller waits for a free card (note, section 3)
        R.handler(e["type"])


@pytest.mark.parametrize("i", F1)
def test_f1_items(i, frozen):
    e, s, inf = load(i), int(i[-2:]), "_INF_" in i
    trained = ("P2_RSF_base_s{}" if inf else "SHUF_NFT_s{}").format(s)
    spec = f"ext:{trained}:r125"
    assert set(e) == {"id", "type", "question", "gpu_contains", "dev_n", "k", "arms", "checkpoint_sha256", "s7_audio", "expected",
                      "minutes_estimate", "requires_pass", "controller"}              # no s4: check C4 is made by the analysis
    assert e["type"] == "w33_eval" and e["dev_n"] == 100 and e["k"] == [0] and e["gpu_contains"] == "5070"
    arms = W._arms(e)
    assert [(a["name"], a["model"], a["condition"]) for a in arms] == [("base", "base", "base"), ("full", spec, "full"), ("matched", spec, COND[i])]
    assert e["checkpoint_sha256"] == {spec: PIN[i]} and e["expected"] == {"clips": 300}
    assert load(trained)["expected"]["rounds"] == 125 and f"scale {arms[2]['spec']['scale']}," in " ".join(e["question"].split())
    assert e["s7_audio"] == {"arm": "matched" if inf else "full", "against": ["full" if inf else "matched"], "prompts": 10, "limit": False,
                             "record_vs": "base"}
    scale = {a["name"]: a["spec"]["scale"] for a in arms}
    assert all(scale[b] > scale[e["s7_audio"]["arm"]] for b in e["s7_audio"]["against"])            # what w33.s7_audio asks for
    assert e["requires_pass"] == ["W33_CHECK", trained] and e["controller"]["after"] == ["X00_devset", trained]
    assert R.optional_code(e) == [] and R.p3_gen_models(e) == []
    f = frozen[0]                                                                      # the names, arms and factors of the script
    kind = "inf" if inf else "shuf"
    assert f.ITEM[kind].format(s) == i and f.TRAINED[kind].format(s) == trained and f.SCALE[kind, s] == scale["matched"]
    assert f.ARMS == tuple(a["name"] for a in arms)
    row = {"checkpoint_spec": spec, "checkpoint_sha256": PIN[i], "lora_scale": str(scale["matched"])}
    f.check_arm(i, [row] * 100, "matched", f.SCALE[kind, s], trained, PIN[i])
    with pytest.raises(ValueError):
        f.check_arm(i, [{**row, "lora_scale": "1.0"}] * 100, "matched", f.SCALE[kind, s], trained, PIN[i])


@pytest.mark.parametrize("s", SEEDS)
def test_f2_items(s, frozen):
    from ext import train_variant as TV
    e, c = load(f"FLIP_NFT_s{s}"), load(f"P2_RSF_base_s{s}")
    assert e["overrides"] == {**c["overrides"], "reward_sign": {"mode": "negate"}} and c["overrides"].get("seed", 42) == s
    assert e["controller"]["after"] == [f"P2_RSF_base_s{s}", "XS_smoke_train", "X00_devset"]
    assert R.optional_code(e) == ["ext/reward_sign.py"]
    full = C.load_config()
    ra, rb = (TV.apply_overrides(full, TV._method(x), x["overrides"], n_train=200) for x in (c, e))
    assert rb["train"]["ext"].pop("reward_sign") == {"mode": "negate"}
    rb["train"]["ext"]["changed"].remove("reward_sign")
    assert ra == rb and TV.expected_counts(ra) == TV.expected_counts(rb)
    f = frozen[1]                                                                      # the names and the run check of the script
    assert f.MINUS.format(s) == e["id"] and f.PLUS.format(s) == c["id"]
    row = {"sign_mode": "negate", "raw_rewards": "0.5;-0.25;1.0;0.0", "sign_reward_used": "-0.5;0.25;-1.0;-0.0"}
    cfg = yaml.safe_load(yaml.safe_dump(TV.apply_overrides(full, TV._method(e), e["overrides"], n_train=200)))
    f.check_run(cfg, [row] * 125, s)
    for bad_cfg, log, seed in ((ra, [row] * 125, s), (cfg, [row] * 124, s), (cfg, [row] * 125, s + 1),
                               (cfg, [{**row, "sign_reward_used": row["raw_rewards"]}] * 125, s)):
        with pytest.raises(ValueError):
            f.check_run(bad_cfg, log, seed)
    x, y = copy.deepcopy(e), copy.deepcopy(c)
    for d in (x, y):
        for f in ("id", "question", "minutes_estimate", "overrides"):
            d.pop(f)
        for f in ("priority", "minutes", "after", "queue"):
            d["controller"].pop(f, None)
    assert x == y
