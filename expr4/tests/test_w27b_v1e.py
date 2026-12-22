"""Wave 27b (phase3/docs/V1E_PREREG.md): the V1E Mean Ensemble reward on ACE-Step v1 NFT (ext/v1e.py, the train_variant
`reward` override, the v1e_calibration / v1e_train handlers), the figures items (ext/figs27b.py) and the 27b YAMLs.
Old behaviour is pinned alongside (no `reward` = the formal path, no extra log columns, the V1C items unchanged).
CPU, fake v1 policies, mock M3 / Audiobox, synthetic run folders. NOT results."""
import copy
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import trainer_fakes as F

import common as C

READY = F.setup()
needs_gcca = pytest.mark.skipif(not READY, reason="GCCA code (gcca_experiment) not found")

from ext import run_ext as R  # noqa: E402
from ext import v1e as V1E  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "ext" / "experiments"
TRAIN = ["V1E_nft_mean_s42", "V1E_nft_mean_s43", "V1E_nft_mean_s44"]
TESTS = ["V1E_TEST_s42", "V1E_TEST_s43", "V1E_TEST_s44"]
FIGS = ["FIGS_P3E", "FIGS_V1C", "FIGS_V1D", "FIGS_V1E"]
P3EL = ["P3EL_R0_s42_u200", "P3EL_R2_s42_u200"]                   # 1.5 R0 / R2 listening audio (mirrors of P3EL_R1)
NEW = ["V1E_CAL", "V1E_smoke"] + TRAIN + TESTS + ["V1E_TEST_STATS"] + FIGS + P3EL
CHAIN = ["V1C_TEST_STATS"] + TESTS + ["V1E_TEST_STATS"]           # lane 2 (rev 3): after the last 27a item without V1D
V1D = ("P2_V1D_", "V1C_TEST_DDPO_", "V1C_STATS_DDPO")              # the v1 DDPO chain (may end with no record)
FORBIDDEN = ("bach" + "elor1", "icc" + "id")                       # cluster account / host names (split on purpose)
CAL15 = {"stats": {"m3": {"mean": 0.0, "std": 1.0}, "ce": {"mean": 5.0, "std": 0.5}, "pq": {"mean": 6.0, "std": 0.5},
                   "ab_raw": {"mean": 0.0, "std": 1.0}}, "n": 200, "problems": []}


def settings(**kw):
    s = {"kind": V1E.REWARD_KIND, "calibration": V1E.CAL_PATH, "calibration_sha256": "a" * 64, "split": "train",
         "n": 200, "ids_sha256": "b" * 64,
         "stats": {"m3": {"mean": -0.86, "std": 0.77}, "ce": {"mean": 6.06, "std": 1.25},
                   "pq": {"mean": 7.42, "std": 0.76}, "ab_raw": {"mean": 0.0, "std": 0.92}}}
    s.update(kw)
    return s


# ---------------------------------------------------------------------------------------------------- YAMLs
def test_v1e_yamls():
    stems = {p.stem for p in EXP.glob("*.yaml")}
    order = json.loads((EXP / "ORDER.json").read_text(encoding="utf-8"))
    old = (stems - set(NEW)) | {x["exp_prefix"] for x in order["items"]}
    items = {i: R.load_experiment(i) for i in NEW}
    bounds = {0: (100, 16, 600), 1: (50, 16, 1200), 2: (16, 8, 600)}
    for i, e in items.items():
        assert e["id"] == i and len(i) <= 48 and re.fullmatch(r"[A-Za-z0-9_]+", i) and not re.search(r"_r[2-9]$", i)
        assert not [o for o in old | (set(NEW) - {i}) if o.startswith(i) or i.startswith(o)], i      # prefix-unambiguous
        assert not i.startswith(("P3_", "P3X_", "P3E_", "V1C_"))
        c = e["controller"]
        mem, cpus, mins = bounds[c["lane"]]
        assert c["mem_gb"] <= mem and c["cpus"] <= cpus and 10 <= c["minutes"] <= mins and c["priority"] < 900
        assert all(isinstance(c[k], int) and not isinstance(c[k], bool) for k in ("lane", "priority", "minutes",
                                                                                   "mem_gb", "cpus"))
        assert all(d in stems for d in list(c["after"]) + list(c.get("after_ended", [])))
        R.handler(e["type"])
        txt = (EXP / f"{i}.yaml").read_text(encoding="utf-8")
        assert not any(w in txt.lower() for w in FORBIDDEN) and "/shared/" not in txt and "/home/" not in txt
    # lane 0 (5090): calibration after v1 DDPO (110-113 by wave 27h), smoke, three seeds; before P3E S5 (120)
    pr = {i: items[i]["controller"]["priority"] for i in NEW}
    assert [items[i]["controller"]["lane"] for i in ["V1E_CAL", "V1E_smoke"] + TRAIN] == [0] * 5
    assert (pr["V1E_CAL"], pr["V1E_smoke"], *[pr[i] for i in TRAIN]) == (114, 114, 115, 116, 117)
    assert items["V1E_smoke"]["controller"]["after"] == ["V1E_CAL"]
    for i in TRAIN:
        assert items[i]["controller"]["after"] == ["V1E_CAL", "V1E_smoke"] and "after_ended" not in items[i]["controller"]
    cal = items["V1E_CAL"]
    assert cal["type"] == "v1e_calibration" and cal["backend"] == "acestep_v1" and cal["split"] == "train"
    assert cal["n_prompts"] == V1E.CAL_N and set(cal) <= V1E.CAL_KEYS
    # lane 2 (ws3): the V1E chain after V1C_TEST_STATS (rev 3, not after the V1D chain), priorities above 27a's (11-20)
    assert max(R.load_experiment(i)["controller"]["priority"] for i in ("V1C_TEST_DDPO_s44", "V1C_STATS_DDPO")) < pr[TESTS[0]]
    c27a = R.load_experiment("V1C_TEST_STATS")["controller"]["priority"]
    chain_pr = [c27a] + [pr[i] for i in CHAIN[1:]]
    assert chain_pr == sorted(chain_pr) and len(set(chain_pr)) == len(chain_pr)
    for prev, cur in zip(CHAIN, CHAIN[1:]):
        assert prev in items[cur]["controller"]["after_ended"] and items[cur]["controller"]["lane"] == 2, (prev, cur)
    for s, t in zip((42, 43, 44), TESTS):
        e, d = items[t], R.load_experiment(f"V1C_TEST_DDPO_s{s}")
        assert e["baselines"] == {f"E_s{s}": f"ext:V1E_nft_mean_s{s}:r200"}
        assert f"V1E_nft_mean_s{s}" in e["controller"]["after_ended"] and e["controller"]["after"] == []
        same = ("type", "backend", "calibration", "calibration_sha256", "test_refs_dir", "seed_rule", "reuse_formal",
                "minutes_estimate")
        assert {k: e[k] for k in same} == {k: d[k] for k in same}            # the V1C protocol, unchanged
        assert {k: v for k, v in e["controller"].items() if k not in ("priority", "after_ended")} == \
            {k: v for k, v in d["controller"].items() if k not in ("priority", "after_ended")}
    st = items["V1E_TEST_STATS"]
    assert st["comparator"] == "V0" and st["pairs"] == [[f"E_s{s}", f"F_s{s}"] for s in (42, 43, 44)]
    assert st["groups"]["v1e_vs_nft_formal"] == st["pairs"]
    assert set(st["items"]) == {"V1C_TEST_BASE", "V1C_TEST_s42", "V1C_TEST_s43", "V1C_TEST_s44"} | set(TESTS)
    for f in FIGS:                       # analysis only, lane 1, after their statistics items ENDED
        e = items[f]
        assert e["type"] == "figs_report" and e["controller"]["lane"] == 1 and e["controller"]["priority"] == 84
        assert {s.split("/")[1] for s in e["sources"]} == set(e["controller"]["after_ended"])
    assert items["FIGS_V1C"]["controller"]["after_ended"] == ["V1C_TEST_STATS"]       # rev 3: DDPO figures split out
    assert items["FIGS_V1D"]["controller"]["after_ended"] == ["V1C_STATS_DDPO"]


def _closure(i, seen=None):
    """Every experiment id an item waits for (after + after_ended), transitively, over the YAML controller blocks."""
    seen = set() if seen is None else seen
    c = (R.load_experiment(i).get("controller") or {}) if (EXP / f"{i}.yaml").is_file() else {}
    for d in list(c.get("after", [])) + list(c.get("after_ended", [])):
        if d not in seen:
            seen.add(d)
            _closure(d, seen)
    return seen


def test_no_v1e_item_waits_for_v1_ddpo():
    """Review B1 (rev 3): a v1 DDPO failure leaves V1C_STATS_DDPO without a record (pending forever), so no 27b item but
    the DDPO figures may depend on that chain, directly or transitively."""
    for i in NEW:
        hit = sorted(d for d in _closure(i) if d.startswith(V1D))
        if i == "FIGS_V1D":
            assert "V1C_STATS_DDPO" in hit
        else:
            assert hit == [], (i, hit)
    assert "V1C_TEST_STATS" in _closure("V1E_TEST_s42") and "V1E_nft_mean_s42" in _closure("V1E_TEST_s42")


def test_p3el_r0_r2_mirror_p3el_r1():
    """The two 27b listening items are P3EL_R1_s42_u200 (wave 27a) with only the arm, the id and the priority changed."""
    r1 = R.load_experiment("P3EL_R1_s42_u200")
    for arm, i in zip(("R0", "R2"), P3EL):
        want = json.loads(json.dumps(r1).replace("P3E_R1_s42_S5", f"P3E_{arm}_s42_S5"))
        want["id"], want["controller"]["priority"] = i, 25
        e = R.load_experiment(i)
        assert e == want, i
        assert R.p3e_gen_models(e) == [f"p3e:P3E_{arm}_s42_S5:ema_u200", f"p3e:P3E_{arm}_s42_S5:raw_u200"]
        assert R.optional_code(e) == R.P3E_GEN_CODE and R.load_experiment(f"P3E_{arm}_s42_S5")["stage"] == "S5"
        assert e["controller"]["after"] == ["X00_devset"] and e["controller"]["after_ended"] == [f"P3E_{arm}_s42_S5"]


def test_v1e_train_yaml_is_v1_nft_formal_plus_reward():
    for s in (42, 43, 44):
        f, e = R.load_experiment(f"P2_V1_nft_formal_s{s}"), R.load_experiment(f"V1E_nft_mean_s{s}")
        assert e["type"] == "v1e_train" and e["method"] == f["method"] == "diffusion_nft"
        assert e["overrides"] == f["overrides"] and e["expected"] == f["expected"]
        assert e["reward"] == {"calibration": V1E.CAL_PATH}
        assert {k: e["controller"][k] for k in ("lane", "minutes", "mem_gb", "cpus")} == \
            {k: f["controller"][k] for k in ("lane", "minutes", "mem_gb", "cpus")}


def test_code_lists():
    root = HERE.parent
    for t in ("v1e_calibration", "v1e_train", "figs_report"):
        R.handler(t)
        assert all((root / f).is_file() for f in R.TRAINER_CODE[t]), t
    assert "v1e_calibration" in R.BACKEND_TYPES and "v1e_train" not in R.BACKEND_TYPES
    assert R.TRAINER_CODE["train_variant"] == ["ext/train_variant.py"]            # existing lists unchanged
    assert R.BACKEND_TYPES[:2] == ("gen_eval", "p3_test")


# ---------------------------------------------------------------------------------------------------- config diff
def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


@pytest.mark.parametrize("seed", [42, 43, 44])
def test_v1e_config_differs_from_v1_nft_formal_only_in_the_reward(tmp_path, seed):
    from ext import train_variant as TV
    base = C.load_config(root=tmp_path)
    f = R.load_experiment(f"P2_V1_nft_formal_s{seed}")
    e = V1E.with_reward(R.load_experiment(f"V1E_nft_mean_s{seed}"), settings())
    cf = TV.apply_overrides(base, f["method"], f["overrides"])
    ce = TV.apply_overrides(base, e["method"], e["overrides"])
    a, b = _flat(cf), _flat(ce)
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    assert all(k.startswith("train.ext.reward.") for k in diff if k != "train.ext.changed"), diff
    assert "train.ext.changed" in diff
    assert sorted(set(b["train.ext.changed"]) - set(a["train.ext.changed"])) == ["reward"]
    assert ce["train"]["ext"]["reward"] == V1E.reward_settings(settings())
    assert cf["train"]["lora"]["init_seed"] == ce["train"]["lora"]["init_seed"] == seed
    assert C.train_fingerprint(cf) != C.train_fingerprint(ce)                  # the reward is in the fingerprint
    for k in ("methods", "diffusion_nft", "lora", "acestep", "advantage", "rounds", "group_size",
              "train_timesteps_per_sample", "checkpoint_rounds", "prompts_per_round"):
        assert cf["train"][k] == ce["train"][k], k
    assert "ema" not in ce["train"]["ext"]


def test_reward_override_refusals(tmp_path):
    from ext import train_variant as TV
    base = C.load_config(root=tmp_path)
    ok = {"backend": "acestep_v1", "reward": settings()}
    TV.apply_overrides(base, "diffusion_nft", ok)
    TV.apply_overrides(base, "diffusion_nft", {"reward": settings()})      # wave 28 (F1 / F2): the 1.5 train section too
    with pytest.raises(ValueError, match="applies to diffusion_nft"):
        TV.apply_overrides(base, "ddpo", {"reward": settings()})
    with pytest.raises(ValueError, match="cannot be combined with \\['reward'\\]"):   # the v1 DDPO guard, first
        TV.apply_overrides(base, "ddpo", ok)
    for extra in ({"learning_rate": 3e-4}, {"nft.reference_coefficient": 1.0}, {"group_size": 8}):
        with pytest.raises(ValueError, match="cannot be combined"):
            TV.apply_overrides(base, "diffusion_nft", {**ok, **extra})
    with pytest.raises(ValueError, match="cannot be combined"):     # EMA: the v1 backend refuses it in any case
        TV.apply_overrides(base, "diffusion_nft", {**ok, "ema": {"decay": 0.9}})
    for bad, msg in ((settings(split="test"), "only train"), (settings(split="val"), "only train"),
                     (settings(kind="p3_min_ensemble_R2"), "unknown"), (settings(n=1), ">= 2"),
                     (settings(calibration_sha256="X"), "sha256"), (settings(calibration="/abs/c.json"), "root-relative"),
                     ({k: v for k, v in settings().items() if k != "stats"}, "exactly the keys")):
        with pytest.raises(ValueError, match=msg):
            V1E.reward_settings(bad)
    s = settings()
    s["stats"]["pq"]["std"] = 1e-4
    with pytest.raises(ValueError, match="< 0.001"):
        V1E.reward_settings(s)
    s = settings()
    s["stats"]["m3"]["mean"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        V1E.reward_settings(s)


# ---------------------------------------------------------------------------------------------------- reward math
def test_r1_is_p3_math_and_score_stays_m3():
    import reward as RW
    from ext import p3_math as M
    from ext import p3_reward as PR
    rng = np.random.default_rng(0)
    waves = torch.as_tensor(rng.normal(0, 0.1, size=(4, 2, 4800)), dtype=torch.float32)
    texts = ["a calm piano piece"] * 4
    sc = PR.P3Scorer(RW.MockReward(), PR.MockAudiobox(), None)
    rw = V1E.MeanEnsembleReward(sc, settings())
    R1, log = rw.train_scores(waves, 48000, texts)
    raw = sc.raw(waves, 48000, texts)
    st = settings()["stats"]
    want = M.components(raw["m3"], raw["ce"], raw["pq"], st)["R1"]
    assert np.array_equal(R1, want)
    z = lambda x, k: (np.asarray(x) - st[k]["mean"]) / st[k]["std"]          # noqa: E731
    ab = (z(raw["ce"], "ce") + z(raw["pq"], "pq")) / 2
    np.testing.assert_allclose(R1, (z(raw["m3"], "m3") + z(ab, "ab_raw")) / 2, rtol=0, atol=1e-12)
    w = V1E.effective_weights(st)                                             # R1 = w . (m3, ce, pq) + const
    lin = w["m3"] * raw["m3"] + w["ce"] * raw["ce"] + w["pq"] * raw["pq"]
    np.testing.assert_allclose(R1 - lin, np.full(4, (R1 - lin)[0]), atol=1e-10)
    assert log["v1e_R1"] == [float(x) for x in R1] and log["v1e_m3"] == [float(x) for x in raw["m3"]]
    assert math.isclose(log["v1e_R1_mean"], float(np.mean(R1)))
    assert np.array_equal(rw.score(waves, 48000, texts), RW.MockReward().score(waves, 48000, texts))   # val / EVD: M3
    assert rw.info()["kind"] == V1E.REWARD_KIND


# ---------------------------------------------------------------------------------------------------- end to end
class FakeEval:
    def __call__(self, rows, prompts, out_dir, model):
        return {"per_clip": {r["prompt_id"]: {"clap": 0.3, "kl_passt": 1.0, "spectral_centroid_hz": 1000.0,
                                              "spectral_rolloff_hz": 4000.0} for r in rows}, "fad": None}


@pytest.fixture
def tree(tmp_path_factory, tmp_path, monkeypatch):
    import test_ext_train_helpers as H
    base = tmp_path_factory.getbasetemp() / "ext_train_formal"
    base.mkdir(exist_ok=True)
    cfg, pol = H.formal_tree(base, monkeypatch, tmp_path)
    C.write_json(C.root(cfg) / "ext" / "P3_CAL" / "calibration.json", CAL15)
    monkeypatch.setattr(V1E, "CAL_N", 3)                     # the formal test tree has 3 train prompts
    return cfg, pol


def _v1(cfg):
    from algorithms import v1_config as V1
    return dict(cfg, train=V1.v1_train_section(cfg["train"]))


class SpreadAudiobox:
    """SYNTHETIC CE / PQ with a usable spread on the (very quiet) fake v1 clips: deterministic in the audio bytes."""
    label = "SYNTHETIC"

    def score(self, waves, sample_rate):
        x = waves.detach().double().cpu().numpy()
        h = np.array([(abs(float(c.sum())) * 1e6 + 1e3 * float(np.abs(c).mean())) % 1.0 for c in x])
        return {"ce": 5.0 + h, "cu": 5.0 + 0 * h, "pc": 3.0 + 0 * h, "pq": 6.0 + 0.5 * np.sqrt(h) + 0.1 * h}

    def info(self):
        return {"name": "spread_audiobox", "label": self.label}

    def close(self):
        pass


def _mock_scorer(cal=None):
    import reward as RW
    from ext import p3_reward as PR
    return PR.P3Scorer(RW.MockReward(), SpreadAudiobox(), cal)


def _calibrate(cfg, pol):
    """V1E_CAL on the fake v1 Base with mock scorers, then its STATUS as run_ext writes it (outputs sha256)."""
    root = C.root(cfg)
    out = root / "ext" / V1E.CAL_ITEM
    exp = {"id": "V1E_CAL", "type": "v1e_calibration", "backend": "acestep_v1", "split": "train", "n_prompts": 3,
           "batch": 2}
    res = V1E.run_calibration(_v1(cfg), exp, out, policy=pol, scorer=_mock_scorer())
    assert not res["failed"] and res["counts"] == res["expected"], (res["failed"], res["notes"])
    C.write_json(out / "STATUS.json", {"state": "PASS", "mock_rm": False, "limited": False,
                                       "outputs": {C.rel(cfg, p): C.sha256_file(p) for p in res["outputs"]}})
    return res


@needs_gcca
def test_calibration_is_v1_base_on_train_prompts_only(tree, monkeypatch):
    import v1_fakes as VF
    from ext import p3_calib as PC
    cfg, _ = tree
    root = C.root(cfg)
    pol = VF.make_v1_policy(cfg, n_blocks=2)
    with pytest.raises(ValueError, match="split train"):                      # refused before any file is read
        V1E.run_calibration(_v1(cfg), {"id": "V1E_CAL", "type": "v1e_calibration", "backend": "acestep_v1",
                                       "split": "test"}, root / "o1", policy=pol)
    with pytest.raises(ValueError, match="split train"):
        V1E.run_calibration(_v1(cfg), {"id": "V1E_CAL", "type": "v1e_calibration", "split": "train"}, root / "o2")
    with pytest.raises(ValueError, match="unknown keys"):
        V1E.run_calibration(_v1(cfg), {"id": "V1E_CAL", "type": "v1e_calibration", "backend": "acestep_v1",
                                       "split": "train", "test_prompts": 3}, root / "o3")
    with pytest.raises(RuntimeError, match="not ACE-Step v1"):
        V1E.run_calibration(cfg, {"id": "V1E_CAL", "type": "v1e_calibration", "backend": "acestep_v1",
                                  "split": "train"}, root / "o4", policy=pol)
    real = V1E.held_out_ids
    monkeypatch.setattr(V1E, "held_out_ids", lambda b: real(b) | {V1E.train_ids(b, 1)[0]})
    with pytest.raises(RuntimeError, match="overlap VAL / TEST"):
        V1E.run_calibration(_v1(cfg), {"id": "V1E_CAL", "type": "v1e_calibration", "backend": "acestep_v1",
                                       "split": "train", "n_prompts": 3}, root / "o5", policy=pol)
    monkeypatch.undo()
    monkeypatch.setattr(V1E, "CAL_N", 3)
    res = _calibrate(cfg, pol)
    cal = C.read_json(root / "ext" / "V1E_CAL" / "calibration.json")
    base = _v1(cfg)
    train = [r["sample_id"] for r in C.train_sequence(C.load_split(base, "train"))]
    assert cal["split"] == "train" and cal["backend"] == "acestep_v1" and cal["item"] == "V1E_CAL"
    assert cal["ids"] == train[:3] and cal["ids_sha256"] == V1E.ids_sha256(train[:3]) and cal["held_out_disjoint"]
    assert not set(cal["ids"]) & V1E.held_out_ids(base)
    assert not cal["problems"] and set(V1E.STAT_KEYS) <= set(cal["stats"])
    rows = C.read_csv(root / "ext" / "V1E_CAL" / "calibration" / "scores.csv")
    assert [int(r["seed"]) for r in rows] == [C.seed_for(PC.CAL_KEY, i) for i in train[:3]]
    assert set(res["extra"]["effective_weights"]) == {"m3", "ce", "pq"}
    assert pol.lora_sha256(pol.reference_state) == pol.lora_sha256(pol.capture())    # generated with the Base (B = 0)


@needs_gcca
def test_resolve_reward_refusals(tree):
    import v1_fakes as VF
    cfg, _ = tree
    root = C.root(cfg)
    flags = {"mock_rm": False, "limit_rounds": None, "limit_prompts": None, "force_retry": False}
    with pytest.raises(RuntimeError, match="not PASS"):
        V1E.resolve_reward(cfg, {"calibration": V1E.CAL_PATH}, flags)
    _calibrate(cfg, VF.make_v1_policy(cfg, n_blocks=2))
    s, cal = V1E.resolve_reward(cfg, {"calibration": V1E.CAL_PATH}, flags)
    assert s["n"] == 3 and s["split"] == "train" and s["calibration_sha256"] == C.sha256_file(root / V1E.CAL_PATH)
    assert s["stats"] == {k: {"mean": cal["stats"][k]["mean"], "std": cal["stats"][k]["std"]} for k in V1E.STAT_KEYS}
    for spec in ({"calibration": "ext/P3_CAL/calibration.json"}, {}, {"calibration": V1E.CAL_PATH, "x": 1}):
        with pytest.raises(ValueError, match="reward must be"):
            V1E.resolve_reward(cfg, spec, flags)
    p = root / V1E.CAL_PATH
    good = p.read_bytes()
    d = json.loads(good)
    d["split"] = "val"
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(RuntimeError, match="sha256"):                          # no longer the recorded file
        V1E.resolve_reward(cfg, {"calibration": V1E.CAL_PATH}, flags)
    st = C.read_json(root / "ext" / "V1E_CAL" / "STATUS.json")
    st["outputs"][V1E.CAL_PATH] = C.sha256_file(p)
    C.write_json(root / "ext" / "V1E_CAL" / "STATUS.json", st)
    with pytest.raises(RuntimeError, match="TRAIN-split"):
        V1E.resolve_reward(cfg, {"calibration": V1E.CAL_PATH}, flags)
    p.write_bytes(good)
    st["outputs"][V1E.CAL_PATH] = C.sha256_file(p)
    st["mock_rm"] = True
    C.write_json(root / "ext" / "V1E_CAL" / "STATUS.json", st)
    with pytest.raises(RuntimeError, match="plumbing"):
        V1E.resolve_reward(cfg, {"calibration": V1E.CAL_PATH}, flags)


@needs_gcca
@pytest.mark.parametrize("seed", [42, 43, 44])
def test_v1e_end_to_end_train_then_test(tree, monkeypatch, seed):
    """V1E_CAL -> V1E training (fake v1 policy built from the run's own config, as on the cluster; mock M3 / Audiobox)
    -> the V1E TEST item on a base-config policy through p3_eval.ext_state (wave 27a run_init_seed: the resolved V1E
    config, with its calibration floats, must re-fingerprint exactly)."""
    import test_ext_train_helpers as H
    import v1_fakes as VF
    from algorithms import policy_v1 as V1P
    from ext import p3_eval as PE
    from ext import p3_reward as PR
    cfg, _ = tree
    root = C.root(cfg)
    _calibrate(cfg, VF.make_v1_policy(cfg, n_blocks=2))

    def build(c, device="cuda"):
        return V1P.ExprV1Policy(dict(c["train"]), c["duration_s"], c["sample_rate"], c["lyrics"], c["instrumental"],
                                device="cpu", parts=VF.parts(2))
    monkeypatch.setattr(V1P, "build_policy_v1", build)
    rid = f"V1E_X_s{seed}"
    exp = {"id": rid, "type": "v1e_train", "method": "diffusion_nft", "reward": {"calibration": V1E.CAL_PATH},
           "overrides": {"backend": "acestep_v1", "rounds": 2, **({"seed": seed} if seed != 42 else {})}}
    flags = {"mock_rm": False, "limit_rounds": None, "limit_prompts": None, "force_retry": False}
    s, cal = V1E.resolve_reward(cfg, exp["reward"], flags)
    rw = V1E.MeanEnsembleReward(PR.P3Scorer(__import__("reward").MockReward(), SpreadAudiobox(), cal), s)
    st = V1E.run_train(cfg, exp, root / "ext" / rid, reward=rw, evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    run = root / "ext" / rid / "run"
    rc = yaml.safe_load((run / "resolved_config.yaml").read_text(encoding="utf-8"))
    assert rc["train"]["ext"]["reward"] == s and rc["train"]["lora"]["init_seed"] == seed
    assert "reward" in rc["train"]["ext"]["changed"]
    log = C.read_csv(run / "training_log.csv")
    assert len(log) == 2 and all(f in log[0] for f in V1E.LOG_FIELDS)
    for row in log:                                       # the reward columns are R1; the components are logged
        r1 = [float(x) for x in row["v1e_R1"].split(";")]
        assert [float(x) for x in row["raw_rewards"].split(";")] == r1
        assert math.isclose(float(row["reward_mean"]), float(np.mean(r1)), rel_tol=1e-12)
        assert len(row["v1e_m3"].split(";")) == 4
    sd = torch.load(run / "checkpoints" / "round_002" / "state.pt", weights_only=False)
    assert {k for k in sd["code_sha256"] if k.endswith(("v1e.py", "p3_math.py", "p3_reward.py"))} and \
        all(v for k, v in sd["code_sha256"].items() if k.endswith("v1e.py"))      # V1E runs record the reward code
    C.write_json(root / "ext" / rid / "STATUS.json", {"state": "PASS"})
    pol = VF.make_v1_policy(cfg, n_blocks=2)                     # the TEST policy: base config, LoRA init seed 42
    base_ref = pol.lora_sha256(pol.reference_state)
    lora, _sha = PE.ext_state(_v1(cfg), f"ext:{rid}:r002", pol)
    assert pol.lora_sha256(lora) == pol.lora_sha256(sd["lora"]) and pol.lora_sha256(pol.reference_state) == base_ref
    t = {"id": f"V1E_TEST_X_s{seed}", "type": "p3_test", "backend": "acestep_v1", "baselines": {f"E_s{seed}": f"ext:{rid}:r002"},
         "calibration": "ext/P3_CAL/calibration.json", "reuse_formal": False}
    out = PE.run_test(_v1(cfg), t, root / "ext" / t["id"], policy=pol,
                      scorer=_mock_scorer(PR.load_calibration(root / "ext" / "P3_CAL" / "calibration.json")),
                      evaluator=FakeEval())
    assert not out["failed"] and out["counts"] == out["expected"], (out["failed"], out["notes"])


@needs_gcca
def test_v1e_smoke_variant_runs_with_the_ensemble_reward(tree, monkeypatch):
    import test_ext_train_helpers as H
    import v1_fakes as VF
    from ext import p3_reward as PR
    cfg, _ = tree
    root = C.root(cfg)
    _calibrate(cfg, VF.make_v1_policy(cfg, n_blocks=2))
    exp = copy.deepcopy(R.load_experiment("V1E_smoke"))
    exp["limits"] = {"trainer_vram_reserved_gb": 1e9, "gpu_used_gb": 1e9}
    flags = {"mock_rm": False, "limit_rounds": None, "limit_prompts": None, "force_retry": False}
    s, cal = V1E.resolve_reward(cfg, exp["reward"], flags)
    rw = V1E.MeanEnsembleReward(PR.P3Scorer(__import__("reward").MockReward(), SpreadAudiobox(), cal), s)
    st = V1E.run_train(cfg, exp, root / "ext" / "V1E_smoke", policy=VF.make_v1_policy(cfg, n_blocks=2), reward=rw,
                       evd_fn=H.EvdStub())
    assert st["state"] == "PASS", (st["failed"], st.get("checks"))
    rows = C.read_csv(root / "ext" / "V1E_smoke" / "v1e_mean3" / "run" / "training_log.csv")
    assert len(rows) == 3 and rows[0]["v1e_R1"]


@needs_gcca
def test_old_behaviour_unchanged(tree, monkeypatch):
    """No `reward` override: the formal reward path, no v1e columns, no v1e code record; a V1E config needs a reward
    object carrying exactly its settings."""
    import reward as RW
    import test_ext_train_helpers as H
    import v1_fakes as VF
    from ext import train_variant as TV
    cfg, _ = tree
    root = C.root(cfg)
    pol = VF.make_v1_policy(cfg, n_blocks=2)
    st = TV.run(cfg, H.exp("V1_plain", "diffusion_nft", {"backend": "acestep_v1", "rounds": 2}), root / "ext" / "V1_plain",
                policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS"
    head = C.read_csv(root / "ext" / "V1_plain" / "run" / "training_log.csv")[0]
    assert not [k for k in head if k.startswith("v1e_")]
    rc = yaml.safe_load((root / "ext" / "V1_plain" / "run" / "resolved_config.yaml").read_text(encoding="utf-8"))
    assert "reward" not in rc["train"]["ext"]
    sd = torch.load(root / "ext" / "V1_plain" / "run" / "checkpoints" / "round_002" / "state.pt", weights_only=False)
    assert not [k for k in sd["code_sha256"] if k.endswith(("v1e.py", "p3_reward.py"))]
    p = TV.plan(cfg, {"id": "V1E_bad", "method": "diffusion_nft",
                      "overrides": {"backend": "acestep_v1", "rounds": 2, "reward": settings(n=3)}}, root / "ext" / "V1E_bad")
    c2 = dict(p["cfg"], _lock_sha256=C.verify_lock(p["cfg"])["sha256"])
    with pytest.raises(TypeError, match="train_scores"):
        TV.ExtTrainer(c2, "diffusion_nft", pol, RW.MockReward())
    other = V1E.MeanEnsembleReward(_mock_scorer(), settings(n=4))
    with pytest.raises(ValueError, match="differ from train.ext.reward"):
        TV.ExtTrainer(c2, "diffusion_nft", pol, other)


# ---------------------------------------------------------------------------------------------------- figures
def _stats(records, ref="V0"):
    comps = {}
    for i, n in enumerate(records):
        d = {m: {"mean": 0.01 * (i + 1), "ci95": [-0.01, 0.02 * (i + 1)], "n": 100}
             for m in ("clap", "kl_passt", "m3", "ce", "pq", "centroid_hz", "rolloff85_hz")}
        d["fad_delta"] = {"diff": -0.1 * i, "ci95": [-0.3, 0.1]}
        d["gq"] = {"gq": "PASS" if i else "NONINF"}
        d["layer"] = "A" if i else "B"
        comps[f"{n}__vs__{ref}"] = d
    return {"gpu": ["RTX 5070 Ti"], "records": [ref] + records, "comparisons": comps}


def test_figs_report(tmp_path):
    pytest.importorskip("matplotlib")
    from ext import figs27b as FG
    cfg = C.with_root(C.load_config(root=tmp_path), tmp_path)
    C.write_json(tmp_path / "ext" / "V1C_TEST_STATS" / "p3_test_stats.json", _stats(["F_s42", "S_s42"]))
    exp = {"id": "FIGS_V1C", "type": "figs_report",
           "sources": ["ext/V1C_TEST_STATS/p3_test_stats.json", "ext/V1C_STATS_DDPO/p3_test_stats.json"]}
    res = FG.run(cfg, exp, tmp_path / "ext" / "FIGS_V1C")
    assert res["counts"] == {"sources": 1, "csv": 1, "summary": 1} != res["expected"]     # a missing source: FAIL
    rows = C.read_csv(tmp_path / "ext" / "FIGS_V1C" / "comparisons.csv")
    assert len(rows) == 2 * 8 and {r["record"] for r in rows} == {"F_s42", "S_s42"}
    pngs = sorted((tmp_path / "ext" / "FIGS_V1C" / "figures").glob("*.png"))
    assert len(pngs) == 8 and all(p.read_bytes()[:4] == b"\x89PNG" for p in pngs)
    md = (tmp_path / "ext" / "FIGS_V1C" / "FIGURES.md").read_text(encoding="utf-8")
    assert "MISSING" in md and "V1C_STATS_DDPO" in md
    for bad in (["/abs/x.json"], ["ext/../x.json"], []):
        with pytest.raises(ValueError, match="sources"):
            FG.run(cfg, dict(exp, sources=bad), tmp_path / "o")
    assert FG.flatten({"comparisons": {"bad": {}}}, "s", ["clap"]) == []
