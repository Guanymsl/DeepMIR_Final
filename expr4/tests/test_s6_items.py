"""S6 (phase3/docs/s6/): the three items are the accepted seed-43 run with another seed, and they agree with the frozen analysis script. CPU only."""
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
from ext import train_variant as TV  # noqa: E402

EXP = Path(__file__).resolve().parent.parent / "ext" / "experiments"
DOCS = EXP.parent.parent / "phase3" / "docs" / "s6"
NEW = {f"P2_Q4_high_weak_s{s}_u200": s for s in (45, 46, 47)}
OLD = {f"P2_Q4_high_weak_s{s}_u200": s for s in (43, 44)}
RECIPE = "6dd49a6579ead421db8e3b4de317fa193580565a8d3d193a1c026531c6f825b9"      # result.formal_train_fingerprint of the accepted runs 43 and 44
TRAIN = {43: "1a0e3fdfab2cb96c51ac738a5a824ecd45d5a9206e2e864da940c2ae9891f6f8",      # result.train_fingerprint of the same runs
         44: "5784df5a87f48c48b181780504f106dabd9df99be27123e85a6e8e3901d8a05e",
         45: "c5bd598cba9957d4112ad488c108e4df5fc779c2a82f666b5361359db420b756",      # expected; computed with the code that trained 43 and 44
         46: "c9cd2648b1635e5b316f73255677354ed3d465884285449aa8976b75913defbb",
         47: "b5a39bfdf97848ac0d08d573ad11e04b365174a27f94966c76a3544da26871a6"}
STAMP = "37e75c73da84b140d85dca7fe76becf2e7a4b6b5275416126bd5afecc517b9d3"
FORBIDDEN = ("bach" + "elor1", "icc" + "id", "/shared/", "/home/", "c:" + "/users", "app" + "data")   # split on purpose
load = R.load_experiment


@pytest.fixture
def frozen(monkeypatch):
    monkeypatch.syspath_prepend(str(DOCS))
    yield importlib.import_module("s6_analyze")
    sys.modules.pop("s6_analyze", None)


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
    everything = {p.stem: yaml.safe_load(p.read_text(encoding="utf-8")) or {} for p in EXP.glob("*.yaml")}
    assert sorted(i for i in everything if re.match(r"P2_Q4_high_weak_s\d+_u200", i)) == sorted({**OLD, **NEW})
    old = set(everything) | {x["exp_prefix"] for x in order["items"]}
    rest = [(e.get("controller") or {}).get("priority", 0) for i, e in everything.items()
            if i not in NEW and not i.startswith(("RD_", "RD50_", "RD1_"))]                         # RD1 items were added later
    prio = [load(i)["controller"]["priority"] for i in NEW]
    assert prio == [1039, 1040, 1041] and prio[0] > max(rest)                          # behind everything else
    for i in NEW:
        txt = (EXP / f"{i}.yaml").read_text(encoding="utf-8")
        assert load(i)["id"] == i and re.fullmatch(r"[A-Za-z0-9_]+", i) and len(i) <= 48
        for name in (i, i + "_r2"):                                                    # and the name of a technical repeat
            assert not [o for o in old - {i} if o.startswith(name) or name.startswith(o)], name
        assert not any(w in txt.lower() for w in FORBIDDEN) and "test100" not in txt and "test_refs" not in txt, i


@pytest.mark.parametrize("i", NEW)
def test_only_the_seed_and_the_place_in_the_queue_differ(i):
    e = copy.deepcopy(load(i))
    k = e["controller"]
    assert k.pop("queue") is False and k.pop("priority") > 0 and k["lane"] == 0 and "after_ended" not in k      # courtesy mode, RTX 5090
    assert e["overrides"] == {"seed": NEW[i]} and e["expected"]["rounds"] == 200 and e["expected"]["evd"] is True
    for ref, s in OLD.items():
        assert {**e, "id": ref, "overrides": {"seed": s}} == load(ref)
    assert R.optional_code(e) == [] and R.p3_gen_models(e) == []


def test_resolved_configs_and_fingerprints():
    full = C.load_config()
    assert C.train_fingerprint(TV.formal_base(full) if hasattr(TV, "formal_base") else full) == RECIPE
    plain = {}
    for i, s in {**OLD, **NEW}.items():
        e = load(i)
        r = TV.apply_overrides(full, TV._method(e), e["overrides"], n_train=200)
        assert C.train_fingerprint(r) == TRAIN[s], i
        assert r["train"]["ext"] == {"seed": s, "changed": ["seed"]}
        assert {k: v for k, v in TV.expected_counts(r).items() if k in e["expected"]} == \
               {k: v for k, v in e["expected"].items() if k in TV.expected_counts(r)}
        r["train"].pop("ext")
        assert r["train"]["lora"].pop("init_seed") == s
        plain[s] = r
    assert all(r == plain[43] for r in plain.values())                                 # nothing but the seed


def test_the_frozen_script_reads_these_names(frozen):
    assert [frozen.ITEM.format(s) for s in frozen.NEW] == list(NEW) and frozen.REPEAT == "_r2"
    assert frozen.ROUND == 200 and "5090" in frozen.CARD
    rules = (DOCS / "S6_MORE_SEEDS_PREREG.md").read_text(encoding="utf-8")
    assert "P2_Q4_high_weak_s45_u200" in rules and "_r2" in rules
