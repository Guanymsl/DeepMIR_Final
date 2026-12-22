"""Wave 28 (phase3/docs/SFT_PREREG.md): ACE-Step 1.5 SFT as a third generator, the MEANO reward on the 1.5 train
section (F1 / F2), the single-job P3E recipe on SFT and v1 (ext/sft.py profiles), requires_pass, xgen and the wave-28
YAMLs (chains, barrier, counterparts). CPU only, synthetic configs / run folders. NOT results."""
import copy
import json
import os
import re
import sys
from pathlib import Path

import pytest
import yaml

import trainer_fakes as F

import common as C

READY = F.setup()

from ext import run_ext as R  # noqa: E402
from ext import sft as SFT  # noqa: E402
from ext import v1e as V1E  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "ext" / "experiments"
SEEDS = (42, 43, 44)
FORBIDDEN = ("bach" + "elor1", "icc" + "id", "/shared/", "/home/", "c:" + "/users", "app" + "data")   # split on purpose
HEADER = "# wave 28 (phase3/docs/SFT_PREREG.md)"
NEW = sorted(p.stem for p in EXP.glob("*.yaml") if p.read_text(encoding="utf-8").startswith(HEADER))
# lane-0 main items not recorded at the 11:20Z snapshot that surely end (every `after` dep recorded PASS): the barrier
# every wave-28 lane-0 training waits for (rev 2)
BARRIER = ({"P3E_R1_s44_S5"} | {f"P3E_R{a}_s{s}_S5" for a in (2, 3) for s in SEEDS}
           | {f"P3E_TEST_R{a}_s{s}" for a in range(4) for s in SEEDS} | {"V1E_nft_mean_s43", "V1E_nft_mean_s44"})
# other existing items wave 28 may wait for (recorded PASS at 11:20Z, or surely ending)
ENDED_OK = BARRIER | {"X00_devset", "P3E_R0_s42_S5", "P3E_R1_s42_S5", "V1E_CAL"} | {f"P3E_TEST_STATS_s{s}" for s in SEEDS}
PRE = ["SFT_SMK_tv", "SFT_SMK_p3", "BASE_SMK_mo", "SFT_SMK_mo", "V1_SMK_p3", "W28B_TEST_NFT", "W28B_TEST_DDPO"]
L0_ORDER = (PRE + [f"SFT_{a}_s{s}" for s in SEEDS for a in ("NFT", "R0", "R1")] + [f"SFT_DDPO_s{s}" for s in SEEDS]
            + [f"BASE_MEANO_s{s}" for s in SEEDS] + [f"W28B_TEST_MEANO_s{s}" for s in SEEDS]
            + [f"SFT_MEANO_s{s}" for s in SEEDS] + [f"V1_{a}_s{s}" for s in SEEDS for a in ("R0", "R1")]
            + [f"SFT_R2_s{s}" for s in SEEDS])
NOT_SURE = ("V1C_TEST_DDPO_", "V1C_STATS_DDPO", "V1E_TEST_")                 # need a V1D / V1E PASS: may never end
CAL = {"stats": {"m3": {"mean": -0.8, "std": 0.7}, "ce": {"mean": 6.0, "std": 1.2}, "pq": {"mean": 7.4, "std": 0.7},
                 "ab_raw": {"mean": 0.0, "std": 0.9}}, "n": 200, "_sha256": "c" * 64}


def load(i):
    return R.load_experiment(i)


def chain(lane):
    """The lane's wave-28 items in chain order (head: no same-lane wave-28 dependency; then the item whose first
    after_ended is the previous one). Lane 2 priorities saturate at 49 (band 30-49), so the order is the links'."""
    items = {i: load(i) for i in NEW if load(i)["controller"]["lane"] == lane}
    nxt = {}
    head = []
    for i, e in items.items():
        ae = e["controller"].get("after_ended", [])
        if ae and ae[0] in items:
            assert ae[0] not in nxt, (i, nxt.get(ae[0]))                     # a strict chain: one successor each
            nxt[ae[0]] = i
        else:
            head.append(i)
    assert len(head) == 1, head
    out = [items[head[0]]]
    while out[-1]["id"] in nxt:
        out.append(items[nxt[out[-1]["id"]]])
    assert len(out) == len(items)
    pr = [e["controller"]["priority"] for e in out]
    assert pr == sorted(pr)
    return out


# ---------------------------------------------------------------------------------------------------- YAMLs
def test_wave28_yamls_well_formed():
    assert len(NEW) == 82
    stems = {p.stem for p in EXP.glob("*.yaml")}
    order = json.loads((EXP / "ORDER.json").read_text(encoding="utf-8"))
    old = (stems - set(NEW)) | {x["exp_prefix"] for x in order["items"]}
    bounds = {0: (100, 16, 600), 1: (50, 16, 1200), 2: (16, 8, 600)}
    for i in NEW:
        e = load(i)
        assert e["id"] == i and len(i) <= 48 and re.fullmatch(r"[A-Za-z0-9_]+", i) and not re.search(r"_r[2-9]$", i)
        assert not [o for o in old | (set(NEW) - {i}) if o.startswith(i) or i.startswith(o)], i
        c = e["controller"]
        mem, cpus, mins = bounds[c["lane"]]
        assert c["mem_gb"] <= mem and c["cpus"] <= cpus and 10 <= c["minutes"] <= mins
        assert all(isinstance(c[k], int) and not isinstance(c[k], bool) for k in ("lane", "priority", "minutes",
                                                                                   "mem_gb", "cpus"))
        band = (30, 49) if c["lane"] == 2 else (300, 399)
        assert band[0] <= c["priority"] <= band[1], i                     # below every main item, above 900+ fillers
        assert all(d in stems for d in list(c["after"]) + list(c.get("after_ended", [])))
        assert c["minutes"] >= 2 * e.get("minutes_estimate", 0) or c["minutes"] >= e.get("minutes_estimate", 0) + 20, i
        R.handler(e["type"])
        txt = (EXP / f"{i}.yaml").read_text(encoding="utf-8").lower()
        assert not any(w in txt for w in FORBIDDEN), i


def _deps(i):
    c = load(i)["controller"]
    return set(c["after"]) | set(c.get("after_ended", []))


def _upstream(i):
    out, todo = set(), [i]
    while todo:
        for d in _deps(todo.pop()):
            if d in set(NEW) and d not in out:
                out.add(d)
                todo.append(d)
    return out


def test_wave28_dependencies_cannot_deadlock_or_block_main():
    """No fallible `after` (only X00_devset, PASS); after_ended only on wave-28 items or existing items that surely end;
    nothing waits for the v1 DDPO / V1E chains (whose items can be stopped forever); no existing item depends on wave 28;
    every requires_pass item is also waited for; lane 2 is a strict chain; lane 0 has no chain (rev 2, review P28 M3):
    short items wait only for their own prerequisites, every training only for the barrier + its requires_pass items."""
    new = set(NEW)
    for i in NEW:
        e = load(i)
        c = e["controller"]
        assert set(c["after"]) <= {"X00_devset"}, i
        for d in c.get("after_ended", []):
            assert d in new or d in ENDED_OK, (i, d)
            assert not d.startswith(NOT_SURE), (i, d)
        assert set(e.get("requires_pass", [])) <= set(c.get("after_ended", [])), i
    for p in EXP.glob("*.yaml"):
        if p.stem in new:
            continue
        c = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("controller") or {}
        if p.read_text(encoding="utf-8").startswith("# wave 29"):   # the wave-29 root waits (after_ended only) for
            assert not set(c.get("after") or []) & new, p.stem       # wave-28 core items: tests/test_w29_pilots.py
            continue
        assert not (set(c.get("after") or []) | set(c.get("after_ended") or [])) & new, p.stem
    for lane in (2,):
        items = chain(lane)
        for k, e in enumerate(items):
            ae = e["controller"].get("after_ended", [])
            if k == 0:
                assert not [d for d in ae if d in new], e["id"]
            else:
                assert ae[0] == items[k - 1]["id"], e["id"]
            assert [d for d in ae if d in new and load(d)["controller"]["lane"] == lane] == ([items[k - 1]["id"]]
                                                                                            if k else []), e["id"]
    l0 = sorted((load(i) for i in NEW if load(i)["controller"]["lane"] == 0), key=lambda e: e["controller"]["priority"])
    assert [e["id"] for e in l0] == L0_ORDER                                    # importance order (SFT_PREREG section 8)
    assert [e["controller"]["priority"] for e in l0] == list(range(300, 300 + len(L0_ORDER)))
    lane0 = set(L0_ORDER)
    for e in l0:
        i, ae = e["id"], e["controller"].get("after_ended", [])
        if i in PRE:                                                            # short: own prerequisites only
            assert set(ae) <= {"SFT_CAL", "V1E_CAL"} and not set(ae) & lane0, i
        elif i.startswith("W28B_TEST_MEANO_s"):
            assert ae == [f"BASE_MEANO_s{i[-2:]}"], i
        else:                                                                   # trainings: barrier + own prerequisites
            assert set(ae) == set(e["requires_pass"]) | BARRIER and len(ae) == len(set(ae)), i
            assert set(ae) & lane0 <= set(PRE), i                                # never another training / test
    for s in SEEDS:                                                             # M2: F1 never depends on SFT_CAL
        assert load(f"BASE_MEANO_s{s}")["requires_pass"] == ["BASE_SMK_mo"]
        assert not {"SFT_CAL", "SFT_SMK_mo"} & _upstream(f"BASE_MEANO_s{s}")
        assert not {"SFT_CAL", "SFT_SMK_mo"} & _upstream(f"W28B_TEST_MEANO_s{s}")
    assert chain(2)[0]["id"] == "SFT_CAL"


def test_post_hoc_gate_readers_wait_for_every_run_they_read():
    """Review P28 B1: an item resolving sftp3:<P>_<arm>_s<s> lists the item, its seed's R0 / R1 and (s != 42) the
    seed-42 R0 / R1 in controller.after_ended (the post-hoc gate reads all of them; ext/sft.require_ended refuses
    otherwise)."""
    n = 0
    for i in NEW:
        e = load(i)
        specs = [v for v in (e.get("baselines") or {}).values()] + \
            [m for g in e.get("grid") or [] for m in g.get("models") or []]
        ae = set(e["controller"].get("after_ended", []))
        for sp in specs:
            m = re.match(r"sftp3:([A-Z0-9]+)_(R[0-2])_s(\d+):", str(sp))
            if not m:
                continue
            pre, arm, s = m.group(1), m.group(2), int(m.group(3))
            need = {f"{pre}_{arm}_s{s}", f"{pre}_R0_s{s}", f"{pre}_R1_s{s}"} | \
                ({f"{pre}_R0_s42", f"{pre}_R1_s42"} if s != 42 else set())
            assert need <= ae, (i, sorted(need - ae))
            n += 1
    assert n == 3 * (9 + 6) + 2 * 5          # 3 specs x (SFT R0/R1/R2, V1 R0/R1 tests x 3 seeds) + 2 x 5 listening items


def test_cut_sets_do_not_block_kept_items():
    """Cut 1 = SFT_R2 and its dependants; cut 2 = F3 / F4 (+ R2). Holding a cut set never blocks a kept item."""
    new = set(NEW)
    deps = {i: set(load(i)["controller"]["after"]) | set(load(i)["controller"].get("after_ended", [])) for i in NEW}

    def closure(seed):
        out, todo = set(seed), list(seed)
        while todo:
            x = todo.pop()
            for i in new:
                if x in deps[i] and i not in out:
                    out.add(i)
                    todo.append(i)
        return out
    r2_train = [f"SFT_R2_s{s}" for s in SEEDS]
    r2 = closure(r2_train)
    assert r2 == set(r2_train) | {f"SFT_TEST_R2_s{s}" for s in SEEDS} | {"LST_SFT_R2_s42", "SFT_STATS_R2", "MATRIX_full"}
    v1_train = [f"V1_{a}_s{s}" for a in ("R0", "R1") for s in SEEDS]           # V1_SMK_p3 (a smoke) is kept
    v1 = closure(v1_train)
    assert "MATRIX_v1p3" in v1 and "MATRIX_core" not in v1
    # lane 2 tests R2 after v1, so holding F3 / F4 alone would strand the R2 tests: cut 2 holds F3 / F4 AND SFT R2
    assert not set(r2_train) & v1 and {f"SFT_TEST_R2_s{s}" for s in SEEDS} <= v1
    cut2 = closure(v1_train + r2_train)
    assert cut2 - r2 == set(v1_train) | {f"V1_TEST_{a}_s{s}" for a in ("R0", "R1") for s in SEEDS} | \
        {"LST_V1_R0_s42", "LST_V1_R1_s42", "V1_STATS_P3", "MATRIX_v1p3"}
    assert not [i for i in cut2 if i.startswith(("SFT_NFT", "SFT_R0", "SFT_R1", "SFT_DDPO", "SFT_MEANO", "BASE_",
                                                 "SFT_TEST_NFT", "SFT_TEST_R0", "SFT_TEST_R1", "W28B", "CARD", "LST_SFT_R0",
                                                 "LST_SFT_R1", "SFT_STATS_CORE", "SFT_STATS_MEANO", "MATRIX_core"))]
    core = closure(["SFT_CAL"])
    assert "MATRIX_core" in core and not {f"BASE_MEANO_s{s}" for s in SEEDS} & core


def test_counterparts_differ_only_in_the_changed_column():
    for s in SEEDS:
        n, d = load(f"SFT_NFT_s{s}"), load(f"SFT_DDPO_s{s}")
        assert n["generator"] == d["generator"] == SFT.GENERATOR and n["method"] == "diffusion_nft" and d["method"] == "ddpo"
        want = {} if s == 42 else {"seed": s}
        assert n["overrides"] == d["overrides"] == want
        if s != 42:
            assert load(f"P2_Q4_high_weak_s{s}_u200")["overrides"] == want
            b = load(f"P2_DDPO_formal_s{s}_u600")["overrides"]
            assert b == {"seed": s, "rounds": 600, "prompt_order": "repeat"}
            assert n["expected"] == load(f"P2_Q4_high_weak_s{s}_u200")["expected"]
        bm, sm = load(f"BASE_MEANO_s{s}"), load(f"SFT_MEANO_s{s}")
        assert bm["overrides"] == sm["overrides"] == want and "generator" not in bm and sm["generator"] == SFT.GENERATOR
        assert bm["reward"] == {"calibration": V1E.P3_CAL_PATH} and sm["reward"] == {"calibration": SFT.CAL_PATH}
        for a in ("R0", "R1", "R2"):
            e = load(f"SFT_{a}_s{s}")
            assert (e["type"], e["arm"], e["seed"], e["calibration"]) == ("sft_p3_train", a, s, SFT.CAL_PATH)
            assert e["val_refs"] == load(f"P3E_{a}_s{s}_S5")["val_refs"] and "smoke_rounds" not in e
        for a in ("R0", "R1"):
            e = load(f"V1_{a}_s{s}")
            assert (e["type"], e["backend"], e["arm"], e["calibration"]) == ("v1p3_train", "acestep_v1", a, SFT.V1_CAL_PATH)
    for i in NEW:
        e = load(i)
        if e["type"] == "p3_test":
            assert e["calibration"] == V1E.P3_CAL_PATH and e["calibration_sha256"] == V1E.P3_CAL_SHA256
            assert e["seed_rule"] == "formal_test" and e["reuse_formal"] is False


def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def _diff(a, b):
    a, b = _flat(a), _flat(b)
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


@pytest.mark.parametrize("seed", SEEDS)
def test_sft_configs_differ_from_base_only_in_the_dit(tmp_path, seed):
    from ext import p3e as X
    from ext import train_variant as TV
    base = C.load_config(root=tmp_path)
    sft = SFT.apply_generator(copy.deepcopy(base), SFT.GENERATOR)
    for method, ov in (("diffusion_nft", {} if seed == 42 else {"seed": seed}),
                       ("ddpo", {} if seed == 42 else {"seed": seed})):
        d = _diff(TV.apply_overrides(base, method, ov), TV.apply_overrides(sft, method, ov))
        assert d == ["train.acestep.model_config", "train.acestep.weights_sha256"], d
    for arm in ("R0", "R1", "R2"):
        a, b = X.resolve_ext(base, arm, CAL, 200, seed), SFT.resolve_p3(sft, arm, CAL, 200, seed)
        assert _diff(a, b) == ["train.acestep.model_config", "train.acestep.weights_sha256"]
        assert C.train_fingerprint(a) != C.train_fingerprint(b)
    with pytest.raises(ValueError, match="not the formal"):
        SFT.apply_generator(sft, SFT.GENERATOR)


@pytest.mark.parametrize("seed", SEEDS)
def test_v1_p3e_recipe_keeps_the_p3e_settings(tmp_path, seed):
    from algorithms import v1_config as V1
    from ext import p3e as X
    base = C.load_config(root=tmp_path)
    v1 = dict(base, train=V1.v1_train_section(base["train"]))
    for arm in ("R0", "R1"):
        a, b = X.resolve_ext(base, arm, CAL, 200, seed), SFT.resolve_p3(v1, arm, CAL, 200, seed)
        d = _diff(a, b)
        assert all(k.startswith(("train.acestep.", "train.lora.target_modules")) or k == "train.ext.backend"
                   for k in d), d
        assert b["train"]["ext"]["backend"] == "acestep_v1" and V1.is_v1(b)
        for k in ("methods", "diffusion_nft", "advantage", "rounds", "group_size", "prompts_per_round",
                  "train_timesteps_per_sample", "checkpoint_rounds", "prompt_order"):
            assert a["train"].get(k) == b["train"].get(k), k
        for k in ("ema", "p3", "zero_signal", "batch_std_mode", "batch_std_floor", "seed"):
            assert a["train"]["ext"].get(k) == b["train"]["ext"].get(k), k
        assert (a["train"]["lora"]["r"], a["train"]["lora"]["alpha"]) == (b["train"]["lora"]["r"], b["train"]["lora"]["alpha"])


def test_meano_reward_override_on_the_15_train_section(tmp_path):
    from ext import train_variant as TV
    base = C.load_config(root=tmp_path)
    s = {"kind": V1E.REWARD_KIND, "calibration": V1E.P3_CAL_PATH, "calibration_sha256": V1E.P3_CAL_SHA256,
         "split": "train", "n": 200, "ids_sha256": "b" * 64, "stats": {k: dict(v) for k, v in CAL["stats"].items()}}
    for cfg in (base, SFT.apply_generator(copy.deepcopy(base), SFT.GENERATOR)):
        for ov in ({}, {"seed": 43}):
            a, b = TV.apply_overrides(cfg, "diffusion_nft", ov), TV.apply_overrides(cfg, "diffusion_nft", dict(ov, reward=s))
            d = [k for k in _diff(a, b) if k != "train.ext.changed"]
            assert all(k.startswith("train.ext.reward.") for k in d), d
            assert "ema" not in b["train"]["ext"] and b["train"]["prompts_per_round"] == 1
    with pytest.raises(ValueError, match="applies to diffusion_nft"):
        TV.apply_overrides(base, "ddpo", {"reward": s})
    with pytest.raises(ValueError, match="cannot be combined"):
        TV.apply_overrides(base, "diffusion_nft", {"reward": s, "learning_rate": 4e-5})
    with pytest.raises(ValueError, match="one backend"):
        V1E.with_reward({"id": "x", "variants": [{"method": "diffusion_nft", "overrides": {"backend": "acestep_v1"}},
                                                 {"method": "diffusion_nft", "overrides": {}}]}, s)
    sub = V1E.with_reward({"id": "x", "method": "diffusion_nft", "overrides": {"seed": 43}, "reward": {}}, s)
    assert sub["overrides"] == {"seed": 43, "reward": s} and "reward" not in {k for k in sub if k != "overrides"}


def test_calibration_for_each_generator(tmp_path):
    base = C.load_config(root=tmp_path)
    from algorithms import v1_config as V1
    assert V1E.calibration_for(base) == V1E.P3_CAL_PATH
    assert V1E.calibration_for(dict(base, train=V1.v1_train_section(base["train"]))) == V1E.CAL_PATH
    sft = SFT.apply_generator(copy.deepcopy(base), SFT.GENERATOR)
    assert V1E.calibration_for(sft, SFT.GENERATOR) == SFT.CAL_PATH
    with pytest.raises(ValueError, match="disagree"):
        V1E.calibration_for(sft, None)
    with pytest.raises(ValueError, match="disagree"):
        V1E.calibration_for(base, SFT.GENERATOR)
    flags = {"mock_rm": False, "limit_rounds": None, "limit_prompts": None}
    cfg = C.with_root(base, tmp_path)
    with pytest.raises(ValueError, match="reward must be"):                 # SFT calibration on the 1.5 Base
        V1E.resolve_reward(cfg, {"calibration": SFT.CAL_PATH}, flags, backend=None)
    with pytest.raises(RuntimeError, match="frozen sha256"):                # P3_CAL: STATUS missing
        V1E.resolve_reward(cfg, {"calibration": V1E.P3_CAL_PATH}, flags, backend=None)
    C.write_json(tmp_path / "ext" / "P3_CAL" / "STATUS.json", {"state": "PASS", "outputs": {V1E.P3_CAL_PATH: "d" * 64}})
    with pytest.raises(RuntimeError, match="frozen sha256"):                # another calibration.json than the pin
        V1E.resolve_reward(cfg, {"calibration": V1E.P3_CAL_PATH}, flags, backend=None)


# ---------------------------------------------------------------------------------------------------- run_ext
def test_requires_pass(tmp_path):
    from algorithms import NonRetryableError
    R.check_requires(tmp_path, {"id": "x"})
    with pytest.raises(ValueError, match="non-empty list"):
        R.check_requires(tmp_path, {"id": "x", "requires_pass": "SFT_CAL"})
    with pytest.raises(NonRetryableError, match="SFT_CAL: None"):
        R.check_requires(tmp_path, {"id": "x", "requires_pass": ["SFT_CAL"]})
    for st in ({"state": "FAIL"}, {"state": "PASS", "mock_rm": True}, {"state": "PASS", "limited": True}):
        C.write_json(tmp_path / "ext" / "SFT_CAL" / "STATUS.json", st)
        with pytest.raises(NonRetryableError):
            R.check_requires(tmp_path, {"id": "x", "requires_pass": ["SFT_CAL"]})
    C.write_json(tmp_path / "ext" / "SFT_CAL" / "STATUS.json", {"state": "PASS", "mock_rm": False, "limited": False})
    R.check_requires(tmp_path, {"id": "x", "requires_pass": ["SFT_CAL"]})


def test_requires_pass_failure_is_a_fast_non_retryable_fail(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(R, "handler", lambda kind: (lambda *a, **k: called.append(1)))
    st = R.run_experiment("SFT_SMK_p3", root=str(tmp_path))
    assert st["state"] == "FAIL" and not called
    assert st["retry_allowed"] is False and "requires_pass" in st["error"]


def test_code_lists_and_types():
    root = HERE.parent
    for t in ("sft_calibration", "sft_p3_train", "v1p3_train", "xgen_report", "v1e_train"):
        R.handler(t)
        assert all((root / f).is_file() for f in R.TRAINER_CODE[t]), t
    assert R.BACKEND_TYPES[:3] == ("gen_eval", "p3_test", "v1e_calibration") and "v1p3_train" in R.BACKEND_TYPES
    assert "v1e_train" in SFT.GENERATOR_TYPES and "v1p3_train" not in SFT.GENERATOR_TYPES
    assert "ext/sft.py" in R.optional_code(load("SFT_NFT_s42")) and "ext/sft.py" in R.optional_code(load("V1_TEST_R0_s42"))
    assert "ext/sft.py" in R.optional_code(load("LST_V1_R0_s42")) and "ext/sft.py" in R.optional_code(load("CARD_TEST_P3E"))
    assert R.optional_code(load("W28B_TEST_NFT")) == [] and R.optional_code(load("CARD_TEST_B12")) == []
    for i in NEW:                                         # what tests/test_p3_evd + test_reg_match skip for wave 28
        e = load(i)
        sft = bool(e.get("generator")) or any(str(v).startswith(("sftp3:", "p3e:")) for v in (e.get("baselines") or {}).values()) \
            or any(str(m).startswith("sftp3:") for g in e.get("grid") or [] for m in g.get("models") or [])
        assert R.optional_code(e) == (R.SFT_CODE if sft else []), i
    assert R.TRAINER_CODE["train_variant"] == ["ext/train_variant.py"]


# ---------------------------------------------------------------------------------------------------- policy identity
class _Pol:
    K, ts, lora_params = 50, None, []

    def __init__(self, mc, sha):
        self.acestep_model_config = mc
        if sha is not None:
            self.checkpoint_sha256 = sha


def test_policy_must_carry_the_pinned_dit(tmp_path):
    from ext import train_variant as TV
    base = C.load_config(root=tmp_path)
    sft = SFT.apply_generator(copy.deepcopy(base), SFT.GENERATOR)
    assert TV.policy_config_problems(_Pol(SFT.MODEL_CONFIG, SFT.WEIGHTS_SHA256), sft) == []
    assert TV.policy_config_problems(_Pol(SFT.MODEL_CONFIG, None), sft)                 # no record -> refused
    assert TV.policy_config_problems(_Pol(SFT.MODEL_CONFIG, "e" * 64), sft)
    assert TV.policy_config_problems(_Pol("acestep-v15-base", SFT.WEIGHTS_SHA256), sft)
    assert TV.policy_config_problems(_Pol("acestep-v15-base", None), base) == []        # Base: unchanged behaviour
    assert TV.policy_config_problems(_Pol("FAKE", None), base) == []                    # test doubles as before
    assert TV.policy_config_problems(_Pol(SFT.MODEL_CONFIG, SFT.WEIGHTS_SHA256), base)  # an SFT policy never serves Base
    assert TV.policy_config_problems(_Pol("FAKE", SFT.WEIGHTS_SHA256), sft)
    with pytest.raises(RuntimeError, match="generator mismatch"):
        SFT.check_same_generator(SFT.MODEL_CONFIG, "acestep-v15-base", "x")
    SFT.check_same_generator("acestep-v15-base", None, "x")


def test_eval_spec_generator_refusals(tmp_path):
    from ext import p3_eval as PE
    base = C.with_root(C.load_config(root=tmp_path), tmp_path)
    sft = SFT.apply_generator(copy.deepcopy(base), SFT.GENERATOR)
    t = {"id": "t", "type": "p3_test", "calibration": V1E.P3_CAL_PATH, "reuse_formal": False}
    for cfg, b in ((sft, {"X": "formal:ddpo"}), (sft, {"X": "p3e:P3E_R0_s42_S5:ema_u200"}),
                   (base, {"X": "sftp3:SFT_R0_s42:ema_final"})):
        with pytest.raises(ValueError, match="cannot use the formal|does not belong"):
            PE.run_test(cfg, dict(t, baselines=b), tmp_path / "o")


# ---------------------------------------------------------------------------------------------------- post-hoc gates
def _ev(stopped=False, have=True, diag=True, grew=True):
    return {"entry": {"stopped": stopped, "have50": have, "diag_ready": diag},
            "s5": {"stopped": stopped, "have100": have, "drift75": 1.0, "drift100": 1.2 if grew else 1.0,
                   "m3_raw50": 0.0, "m3_raw100": 0.0}}


def _patch(monkeypatch, ev, ckpts, stop=None):
    """ev: {(arm, seed): _ev(...)}; ckpts: {(arm, seed): {50, 100, 200}}; stop: {(arm, seed): round}."""
    from ext import p3e as X
    key = lambda run: (Path(run).parent.name.split("_")[1], int(Path(run).parent.name.split("_s")[-1]))  # noqa: E731
    monkeypatch.setattr(SFT, "entry_evidence", lambda run: ev[key(run)]["entry"])
    monkeypatch.setattr(SFT, "s5_evidence", lambda run: ev[key(run)]["s5"])
    monkeypatch.setattr(X, "_has_ckpt", lambda run, r: r in ckpts.get(key(run), set()))
    monkeypatch.setattr(SFT, "_stop_round", lambda run: (stop or {}).get(key(run)))


def _ended(root, prefix="SFT", state="PASS", arms=("R0", "R1", "R2"), seeds=SEEDS):
    for a in arms:
        for s in seeds:
            C.write_json(Path(root) / "ext" / SFT.item_name(a, s, prefix) / "STATUS.json", {"state": state})


def test_post_hoc_gates_and_final_update(tmp_path, monkeypatch):
    allk = {50, 100, 200}
    ev = {(a, s): _ev() for a in ("R0", "R1", "R2") for s in SEEDS}
    ck = {(a, s): set(allk) for a in ("R0", "R1", "R2") for s in SEEDS}
    _ended(tmp_path)
    _ended(tmp_path, "V1", arms=("R0", "R1"))
    _patch(monkeypatch, ev, ck)
    assert SFT.final_info(tmp_path, 42, "R0")["final"] == 200
    assert SFT.final_info(tmp_path, 43, "R2")["final"] == 200                    # R2 follows the R0 / R1 gates
    ev[("R1", 42)] = _ev(grew=False)
    ev[("R0", 42)] = _ev(grew=False)                                              # plateau: S5 closed -> u100
    assert SFT.final_info(tmp_path, 42, "R1")["final"] == 100
    assert SFT.final_info(tmp_path, 44, "R0")["final"] == 100                     # seeds 43 / 44 need seed-42 S5 open
    ev[("R0", 42)] = _ev(diag=False)                                              # entry closed -> u50
    assert SFT.final_info(tmp_path, 42, "R0")["final"] == 50
    ev[("R1", 42)] = _ev()                                                        # review P28 M1: a closed entry(42)
    assert not SFT.gates(tmp_path, 43)["entry"]["open"]                           # closes entry(43 / 44) as staged P3E
    assert SFT.final_info(tmp_path, 43, "R0")["final"] == SFT.final_info(tmp_path, 44, "R1")["final"] == 50
    ev[("R0", 42)] = _ev()
    ev[("R1", 42)] = _ev()
    _patch(monkeypatch, ev, ck, stop={("R0", 43): 120})                           # stopped at 120 <= final 200:
    assert SFT.final_info(tmp_path, 43, "R0")["final"] is None                    # no test record (by rule)
    ck[("R1", 44)] = {50, 100}
    _patch(monkeypatch, ev, ck)
    assert SFT.final_info(tmp_path, 44, "R1")["final"] == 100                     # highest complete candidate
    assert SFT.item_name("R0", 43, "V1") == "V1_R0_s43" and SFT.gates(tmp_path, 42, "V1")["prefix"] == "V1"


def test_post_hoc_gates_refuse_runs_that_have_not_ended(tmp_path, monkeypatch):
    """Review P28 B1: the gates read both voting runs (and for seeds 43 / 44 the seed-42 pair); a run still training
    or without STATUS refuses (non-retryable) instead of closing a gate; once it ended, R0 and R1 get the same F."""
    from algorithms import NonRetryableError
    ev = {(a, s): _ev() for a in ("R0", "R1", "R2") for s in SEEDS}
    ck = {(a, s): {50, 100, 200} for a in ("R0", "R1", "R2") for s in SEEDS}
    _patch(monkeypatch, ev, ck)
    _ended(tmp_path, arms=("R0",), seeds=(42,))
    with pytest.raises(NonRetryableError, match=r"SFT_R1_s42 \(status None\)"):          # partner: no STATUS yet
        SFT.final_info(tmp_path, 42, "R0")
    _ended(tmp_path, state="RUNNING", arms=("R1",), seeds=(42,))
    with pytest.raises(NonRetryableError, match=r"SFT_R1_s42 \(status 'RUNNING'\)"):      # partner still training
        SFT.final_info(tmp_path, 42, "R0")
    _ended(tmp_path, state="FAIL", arms=("R1",), seeds=(42,))                              # ended (FAIL counts)
    assert SFT.final_info(tmp_path, 42, "R0")["final"] == SFT.final_info(tmp_path, 42, "R1")["final"] == 200
    _ended(tmp_path, arms=("R0", "R1"), seeds=(43,))
    _ended(tmp_path, state="RUNNING", arms=("R0",), seeds=(42,))
    with pytest.raises(NonRetryableError, match="SFT_R0_s42"):                              # seed 43 reads seed 42
        SFT.final_info(tmp_path, 43, "R1")
    _ended(tmp_path, arms=("R0",), seeds=(42,))
    assert SFT.final_info(tmp_path, 43, "R1")["final"] == 200
    _ended(tmp_path, state="RUNNING", arms=("R2",), seeds=(43,))
    with pytest.raises(NonRetryableError, match="SFT_R2_s43"):                              # R2: its own run too
        SFT.final_info(tmp_path, 43, "R2")
    _ended(tmp_path, arms=("R2",), seeds=(43,))
    assert SFT.final_info(tmp_path, 43, "R2")["final"] == 200


def test_full_weights_sha256_helper(tmp_path):
    import hashlib
    f = tmp_path / "w.bin"
    f.write_bytes(b"x" * 100003)
    assert SFT.file_sha256(f, chunk=4096) == hashlib.sha256(b"x" * 100003).hexdigest()
    assert SFT.file_sha256(tmp_path / "missing") is None
    assert SFT.weights_file().parts[-2:] == (SFT.MODEL_CONFIG, "model.safetensors")


def test_base_meano_smoke_mirrors_base_meano(tmp_path):
    """Review P28 M2: BASE_SMK_mo is the 1.5 Base MEANO run (no generator, P3_CAL) cut to 3 rounds with a restore."""
    smk, run = load("BASE_SMK_mo"), load("BASE_MEANO_s42")
    assert smk["type"] == run["type"] == "v1e_train" and "generator" not in smk and "generator" not in run
    assert smk["reward"] == run["reward"] == {"calibration": V1E.P3_CAL_PATH} and "requires_pass" not in smk
    assert [(v["method"], v["overrides"], v["resume_test"]) for v in smk["variants"]] == \
        [(run["method"], {"rounds": 3}, True)]
    sft = load("SFT_SMK_mo")
    assert {k for k in smk if k not in ("id", "question", "reward", "variants", "controller")} == \
        {k for k in sft if k not in ("id", "question", "reward", "variants", "controller", "generator", "requires_pass")}


def test_profile_checks():
    p = SFT.profile_of(load("SFT_R2_s43"))
    assert p["prefix"] == "SFT" and not p["v1"]
    p = SFT.profile_of(load("V1_R1_s44"))
    assert p["prefix"] == "V1" and p["v1"] and p["calibration"] == V1E.CAL_PATH
    with pytest.raises(ValueError, match="arm in"):
        SFT.profile_of(dict(load("V1_R1_s44"), arm="R2"))
    with pytest.raises(ValueError, match="needs top-level backend"):
        SFT.profile_of(dict(load("V1_R1_s44"), generator=SFT.GENERATOR))
    with pytest.raises(ValueError, match="needs generator"):
        SFT.profile_of({k: v for k, v in load("SFT_R0_s42").items() if k != "generator"})


def test_frozen_sft_calibration_refusals(tmp_path):
    base = C.with_root(C.load_config(root=tmp_path), tmp_path)
    with pytest.raises(RuntimeError, match="not PASS"):
        SFT.frozen_calibration(base)
    C.write_json(tmp_path / "ext" / "SFT_CAL" / "STATUS.json", {"state": "PASS", "outputs": {}})
    with pytest.raises(RuntimeError, match="does not record"):
        SFT.frozen_calibration(base)
    C.write_json(tmp_path / "ext" / "SFT_CAL" / "STATUS.json", {"state": "PASS", "mock_rm": True, "outputs": {}})
    with pytest.raises(RuntimeError, match="plumbing"):
        SFT.frozen_calibration(base)


# ---------------------------------------------------------------------------------------------------- xgen
def test_xgen_cells_and_by_rule_absence(tmp_path):
    from ext import xgen as XG
    for i in ("MATRIX_core", "MATRIX_v1p3", "MATRIX_full"):
        e = load(i)
        cells = XG.check_cells(e["cells"])
        assert set(e) <= XG.KEYS and {c["gen"] for c in cells} == {"v15_base", "v15_sft", "v1"}
        assert all(c["arm"] in XG.ARM_LABEL for c in cells)
        req = {c["item"] for c in cells if c["required"]}
        assert req <= set(NEW), sorted(req - set(NEW))                          # only wave-28 records are required
        assert req <= set(e["controller"]["after_ended"])
    assert len(XG.check_cells(load("MATRIX_full")["cells"])) > len(XG.check_cells(load("MATRIX_core")["cells"]))
    d = tmp_path / "ext" / "T1"
    C.write_json(d / "p3_test_index.json", {"gpu": "g", "seed_rule": "formal_test", "records": {},
                                            "notes": ["R0v_s42: sftp3:SFT_R0_s42:valsel not evaluated: NA"]})
    rec, why = XG.load_record(tmp_path, "T1", "R0v_s42")
    assert rec is None and why.startswith("BY_RULE ")
    rec, why = XG.load_record(tmp_path, "T1", "R0e_s42")
    assert rec is None and not why.startswith("BY_RULE ")
    C.write_json(tmp_path / "ext" / "T2" / "p3e_test_index.json", {"stopped": True})
    assert XG.load_record(tmp_path, "T2", "x")[1].startswith("BY_RULE ")
    with pytest.raises(ValueError, match="duplicate"):
        XG.check_cells([{"gen": "a", "card": "own", "arm": "base", "seed": None, "item": "i", "record": "r"}] * 2)


# ---------------------------------------------------------------------------------------------------- plan / train (CPU)
# the Phase 3 test tree (24 train prompts, stages scaled: S5 = 12 rounds; tests/test_phase3_ext.py)
from test_phase3_ext import p3etree  # noqa: E402,F401


@pytest.fixture
def p3etree_cpu(request):
    """p3etree, skipped (not an error) where the environment exposes no usable torch device (review P28 L6)."""
    try:
        return request.getfixturevalue("p3etree")
    except Exception as exc:                                       # noqa: BLE001
        if "device" in str(exc).lower():
            pytest.skip(f"no usable torch device in this environment: {str(exc)[:120]}")
        raise
from test_phase3_trainer import FakeEval, p3tree  # noqa: E402,F401


def _with(cfg, exp, v1=False, sft=False):
    from algorithms import v1_config as V1
    c = copy.deepcopy(cfg)
    if sft:
        SFT.apply_generator(c, SFT.GENERATOR)
    if v1:
        c["train"] = V1.v1_train_section(c["train"])
    c["ext"] = exp
    c["ext_run"] = {"mock_rm": False, "limit_prompts": None, "limit_rounds": None, "limited": False}
    return c


def _strip(item):
    return {k: v for k, v in load(item).items() if k != R.REQUIRES_KEY}         # as run_experiment hands it over


@pytest.mark.skipif(not READY, reason="GCCA code (gcca_experiment) not found")
def test_plan_single_job_p3e_recipe_on_sft_and_v1(p3etree_cpu):
    from algorithms import NonRetryableError
    from algorithms import v1_config as V1
    from ext import p3e as X
    from ext import train_variant as TV
    cfg, _ = p3etree_cpu
    root = C.root(cfg)
    n = len(C.load_split(cfg, "train"))
    for item, v1, sft, smoke in (("SFT_R1_s43", False, True, "SFT_SMK_p3"), ("V1_R0_s44", True, False, "V1_SMK_p3")):
        exp = _strip(item)
        c = _with(cfg, exp, v1=v1, sft=sft)
        with pytest.raises(NonRetryableError, match=f"ext/{smoke} is None"):
            SFT.plan_p3(c, exp, root / "ext" / item, cal=CAL)
        C.write_json(root / "ext" / smoke / "STATUS.json", {"state": "PASS"})
        p = SFT.plan_p3(c, exp, root / "ext" / item, cal=CAL)
        t = p["cfg"]["train"]
        want = X.resolve_ext(TV.formal_base(cfg), exp["arm"], CAL, n, exp["seed"])["train"]
        assert t["rounds"] == p["until"] == X.STAGES_E["S5"] and t["ext"]["ema"] == want["ext"]["ema"]
        assert t["ext"]["p3"]["save_rounds"] == want["ext"]["p3"]["save_rounds"] == p["save_rounds"]
        assert t["diffusion_nft"] == want["diffusion_nft"] and t["prompts_per_round"] == want["prompts_per_round"]
        assert t["lora"]["init_seed"] == exp["seed"] and t["ext"]["seed"] == want["ext"]["seed"]
        assert p["cfg"]["_ext"]["round0_dir"].endswith("_sft_no_shared_round0")
        assert (t["ext"].get("backend") == "acestep_v1") == v1 and V1.is_v1(p["cfg"]) == v1
        assert (t["acestep"].get("model_config") == SFT.MODEL_CONFIG) == sft
        assert p["profile"]["prefix"] == item.split("_")[0]
        with pytest.raises(ValueError, match="items are named"):
            SFT.plan_p3(c, dict(exp, id=item + "x"), root / "ext" / "o", cal=CAL)
        with pytest.raises(RuntimeError, match="resolved train section is not"):
            SFT.plan_p3(_with(cfg, exp), exp, root / "ext" / "o", cal=CAL)        # the formal 1.5 Base config
    sm = _strip("SFT_SMK_p3")
    p = SFT.plan_p3(_with(cfg, sm, sft=True), sm, root / "ext" / "SFT_SMK_p3", cal=CAL)
    assert p["smoke"] == (2, 1) and p["until"] == 2
    with pytest.raises(NonRetryableError, match="frozen calibration refused"):         # no SFT_CAL in the tree
        SFT.plan_p3(_with(cfg, sm, sft=True), sm, root / "ext" / "SFT_SMK_p3")


@pytest.mark.skipif(not READY, reason="GCCA code (gcca_experiment) not found")
@pytest.mark.skipif(sys.platform == "win32" and not os.environ.get("W28_RUN_TRAINER_TESTS"),
                    reason="torch CPU training dies with an access violation on the Windows build laptop (as "
                           "test_phase3_trainer); run on the lab host (Linux CPU)")
def test_sft_smoke_and_single_job_run_train_on_cpu(p3etree_cpu, monkeypatch):
    """SFT_SMK_p3 (2 rounds, resumed after 1) and one full single-job SFT arm (scaled S5) through ext/sft.run_train on
    the fake 1.5 policy presented as the SFT DiT; own round 0; ext/sft.py in the code record. SYNTHETIC rewards."""
    import test_ext_train_helpers as H
    from ext import p3_reward as PR
    from ext import p3e as X
    import reward as RW
    cfg, pol = p3etree_cpu
    root = C.root(cfg)
    cls = SFT._trainer_cls()

    class T(cls):
        def make_evaluator(self):
            return FakeEval()
    monkeypatch.setattr(SFT, "_trainer_cls", lambda: T)
    monkeypatch.setattr(pol, "acestep_model_config", SFT.MODEL_CONFIG, raising=False)
    monkeypatch.setattr(pol, "checkpoint_sha256", SFT.WEIGHTS_SHA256, raising=False)
    cal = PR.load_calibration(root / "ext" / "P3_CAL" / "calibration.json")
    monkeypatch.setattr(SFT, "p3_calibration", lambda c, pr, mock: cal)
    sm = _strip("SFT_SMK_p3")
    H.reset(pol)
    st = SFT.run_train(_with(cfg, sm, sft=True), sm, root / "ext" / "SFT_SMK_p3", policy=pol,
                       reward=PR.P3Scorer(RW.MockReward(), PR.MockAudiobox(), cal))
    assert not st["failed"] and st["counts"] == st["expected"], (st["failed"], st["counts"], st["expected"])
    rd = root / "ext" / "SFT_SMK_p3" / "run"
    assert [int(x["round"]) for x in C.read_csv(rd / "training_log.csv")] == [1, 2]
    assert not (rd / "_sft_no_shared_round0").exists()
    sd = __import__("torch").load(rd / "checkpoints" / "round_002" / "state.pt", weights_only=False)
    assert any(k.endswith("sft.py") for k in sd["code_sha256"])
    C.write_json(root / "ext" / "SFT_SMK_p3" / "STATUS.json", {"state": "PASS"})
    ex = _strip("SFT_R0_s42")
    H.reset(pol)
    st = SFT.run_train(_with(cfg, ex, sft=True), ex, root / "ext" / "SFT_R0_s42", policy=pol,
                       reward=PR.P3Scorer(RW.MockReward(), PR.MockAudiobox(), cal))
    assert not st["failed"] and st["counts"] == st["expected"], (st["failed"], st["counts"], st["expected"])
    rd = root / "ext" / "SFT_R0_s42" / "run"
    assert len(C.read_csv(rd / "training_log.csv")) == X.STAGES_E["S5"]
    assert st["extra"]["generator"] == SFT.GENERATOR and st["extra"]["weights_sha256"] == SFT.WEIGHTS_SHA256
    assert SFT.run_model_config(rd) == SFT.MODEL_CONFIG
    summ = C.read_json(rd / "p3_val_summary.json")
    assert summ["selection_final"] is not None
    monkeypatch.setattr(pol, "acestep_model_config", "acestep-v15-base", raising=False)
    H.reset(pol)
    with pytest.raises(Exception, match="model_config|generator|DiT"):              # a Base DiT policy is refused
        SFT.run_train(_with(cfg, ex, sft=True), ex, root / "ext" / "SFT_R0_s42b", policy=pol,
                      reward=PR.P3Scorer(RW.MockReward(), PR.MockAudiobox(), cal))
