"""Wave 33b, E2b (phase3/docs/W33_MECHANISM_PREREG.md, E2b section): the reward_head override in ext/train_variant.py +
ext/reward_head.py + ext/reward_head_server/, and its six YAMLs. CPU only, synthetic audio / fake policy / fake encoders."""
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

import common as C
import test_ext_train_helpers as H

from ext import reward_head as RH  # noqa: E402
from ext import run_ext as R  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "ext" / "experiments"
HEADER = "# wave 33b (phase3/docs/W33_MECHANISM_PREREG.md, E2b section)"
FORBIDDEN = ("bach" + "elor1", "icc" + "id", "/shared/", "/home/", "c:" + "/users", "app" + "data")   # split on purpose
M0 = {"name": "M0", "checkpoint": "study/checkpoints/M0_best.pt",
      "sha256": "7395a7d86366e78168be7b33f34e84ec157cc2709a2a136243323d9b3dd0517c"}
CONTROL = {42: "W29_CTL_s42", 43: "W32_CTL_s43", 44: "W32_CTL_s44"}
EVAL_OF = {42: "W29_EV_CTL_s42", 43: "W32_EV_CTL_s43", 44: "W32_EV_CTL_s44"}
LANE = {42: 1, 43: 1, 44: 2}
PRIORITY = {42: (986, 987), 43: (988, 989), 44: (990, 991)}
TRAIN = [f"W33_E2B_M0_s{s}" for s in CONTROL]
EVALS = [f"W33_EV_E2B_M0_s{s}" for s in CONTROL]
NEW = sorted(TRAIN + EVALS)
RECIPE = {"nft.reference_coefficient": 0.3, "spectral_constraint": {"mode": "control", "feature": "centroid_hz"}}
OV = {**RECIPE, "reward_head": M0}
needs_tree = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")
posix = pytest.mark.skipif(os.name != "posix", reason="the scoring client needs POSIX pipes (select.poll)")
load = R.load_experiment


def resolved(i):
    from ext import train_variant as TV
    e = load(i)
    return TV.apply_overrides(C.load_config(), TV._method(e), e["overrides"], n_train=200)


# ---------------------------------------------------------------------------------------------------- the only difference
@pytest.mark.parametrize("s", CONTROL)
def test_resolved_config_differs_from_the_control_only_in_the_head(s):
    a, b = resolved(CONTROL[s]), resolved(f"W33_E2B_M0_s{s}")
    assert a["train"]["reward"] == b["train"]["reward"] == C.load_config()["train"]["reward"]      # still the M3 pin
    assert b["train"]["ext"].pop("reward_head") == M0
    b["train"]["ext"]["changed"].remove("reward_head")
    assert a == b and int(b["train"]["ext"].get("seed", b["seed"])) == s


@pytest.mark.parametrize("s", CONTROL)
def test_training_yaml_is_the_control_yaml_plus_the_head(s):
    x, y = copy.deepcopy(load(f"W33_E2B_M0_s{s}")), copy.deepcopy(load(CONTROL[s]))
    assert x["overrides"].pop("reward_head") == M0
    k = x["controller"]
    assert k["lane"] == LANE[s] and k["priority"] == PRIORITY[s][0] and k["ws2_shared_clap"] is True
    for d in (x, y):
        d.pop("id"), d.pop("question")
        for f in ("priority", "after"):
            d["controller"].pop(f, None)
        d["controller"].pop("after_ended", None)
    if s == 42:                                     # the W29 control had its own minutes; memory settings are the same
        assert x["controller"]["mem_gb"] == y["controller"]["mem_gb"]
    assert x == y


@pytest.mark.parametrize("s", CONTROL)
def test_evaluation_is_the_control_evaluation_at_k0(s):
    x, y = copy.deepcopy(load(f"W33_EV_E2B_M0_s{s}")), copy.deepcopy(load(EVAL_OF[s]))
    t = f"W33_E2B_M0_s{s}"
    assert x["requires_pass"] == [t] == x["controller"]["after_ended"]
    assert x["controller"]["lane"] == LANE[s] and x["controller"]["priority"] == PRIORITY[s][1]
    assert x["grid"][0]["models"] == [f"ext:{t}:r200"] and x["grid"][0]["k"] == [0] and x["expected"] == {"clips": 100}
    assert x["grid"][0]["cfg_scale"] == [1] and x["grid"][0]["steps"] == [50] and x["dev_n"] == 100 and len(x["grid"]) == 1
    assert x["score"] == y["score"] and x["checks"] == y["checks"] and x["type"] == y["type"] == "gen_eval"
    assert x["gpu_contains"] == y["gpu_contains"] and x["grid"][0]["block"] == y["grid"][0]["block"]
    assert set(x["score"]["metrics"]) == {"m3", "clap", "kl", "fad", "spectral"} and x["score"]["embeddings"] is True


# ---------------------------------------------------------------------------------------------------- YAMLs
def test_the_items_are_exactly_the_approved_ones():
    assert sorted(p.stem for p in EXP.glob("*.yaml") if p.read_text(encoding="utf-8").startswith(HEADER)) == NEW
    assert sorted(p.stem for p in EXP.glob("W33_*E2B*.yaml")) == NEW
    order = json.loads((EXP / "ORDER.json").read_text(encoding="utf-8"))
    old = {p.stem for p in EXP.glob("*.yaml")} | {x["exp_prefix"] for x in order["items"]}
    for i in NEW:
        e, txt = load(i), (EXP / f"{i}.yaml").read_text(encoding="utf-8")
        assert e["id"] == i and re.fullmatch(r"[A-Za-z0-9_]+", i) and len(i) <= 48
        assert not [o for o in old - {i} if o.startswith(i) or i.startswith(o)], i
        assert not any(w in txt.lower() for w in FORBIDDEN) and "test100" not in txt and "test_refs_dir" not in e, i
        c = e["controller"]
        assert c["lane"] in (1, 2) and c["priority"] > 985 and c["minutes"] >= 2 * e["minutes_estimate"], i
        assert ("W30I_WS3_SMOKE" in c["after"]) == (c["lane"] == 2) and "X00_devset" in c["after"], i
        R.handler(e["type"])
    assert len({load(i)["controller"]["priority"] for i in NEW}) == 6


def test_nothing_outside_wave_33b_uses_the_new_code_or_depends_on_it():
    from ext import train_variant as TV
    files = ["ext/reward_head.py", "ext/reward_head_server/m3_score_server.py"]
    assert R.OPTIONAL_TRAINER_CODE["reward_head"] == files and all((HERE.parent / f).is_file() for f in files)
    assert not any("reward_head" in f for v in R.TRAINER_CODE.values() for f in v)
    full = C.load_config()
    for p in sorted(EXP.glob("*.yaml")):
        e = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        assert set(files).issubset(R.optional_code(e)) == (p.stem in TRAIN), p.stem
        if p.stem in NEW:
            continue
        c = e.get("controller") or {}
        assert not (set(c.get("after") or []) | set(c.get("after_ended") or [])) & set(NEW), p.stem
        if e.get("type") == "train_variant" and not e.get("variants"):
            try:
                r = TV.apply_overrides(full, TV._method(e), e.get("overrides") or {}, n_train=200)
            except (ValueError, NotImplementedError):
                continue
            assert "reward_head" not in (r["train"].get("ext") or {}), p.stem
    for i in TRAIN:                                  # the same code list as the control plus the two files
        assert sorted(set(R.optional_code(load(i))) - set(files)) == sorted(R.optional_code(load("W32_CTL_s43")))


def test_the_document_fixes_the_design():
    t = " ".join((HERE.parent / "phase3" / "docs" / "W33_MECHANISM_PREREG.md").read_text(encoding="utf-8").split())
    assert t.count("(wave 33b): the same recipe") == 1
    t = t[t.index("## 8. E2b (wave 33b): the same recipe"):]
    assert [f"### 8.{i} " in t for i in range(1, 7)] == [True] * 5 + [False] and "### 7." not in t
    for w in (M0["sha256"], "5d2dfc89a1db95367f1b327f1343f824a2304e063295b06a92da71b021534800", "**No test100 evaluation**",
              "no 5090 and no ws4 job", "amended after an independent review, before any E2b evaluation exists", "update 210",
              "cannot be generalised to other reward models", "may be rerun **once**", "no pooled p value", "stay unread",
              "The G2 result was known before E2b was deployed", "time-stamped on 2026-12-23T16:51:03Z", "E1 is not run",
              "**No E2b rule was changed because of G2.**"):
        assert w in t, w
    for s in CONTROL:
        a, b = PRIORITY[s]
        ws = {1: "ws2", 2: "ws3"}[LANE[s]]
        base = {1: "W29_EV_BASE", 2: "W32_EV_BASE_ws3"}[LANE[s]]
        assert f"| `W33_E2B_M0_s{s}` | training, 200 updates | {LANE[s]} ({ws}) | {a} | `{CONTROL[s]}` | |" in t
        assert f"| `W33_EV_E2B_M0_s{s}` | evaluation of r200 | {LANE[s]} ({ws}) | {b} | `{EVAL_OF[s]}` | `{base}` |" in t


# ---------------------------------------------------------------------------------------------------- guards
def test_settings_refuse_everything_that_is_not_preregistered():
    assert RH.HEADS == {"M0": {k: M0[k] for k in ("checkpoint", "sha256")}}
    assert RH.settings(copy.deepcopy(M0), "diffusion_nft", dict(OV, seed=43)) == M0
    bad = [("ddpo", M0, OV), ("diffusion_nft", dict(M0, name="M1"), OV), ("diffusion_nft", dict(M0, sha256="0" * 64), OV),
           ("diffusion_nft", dict(M0, checkpoint="checkpoints/tunejury.pt"), OV), ("diffusion_nft", "M0", OV),
           ("diffusion_nft", dict(M0, scale=2.0), OV), ("diffusion_nft", M0, {"reward_head": M0}),
           ("diffusion_nft", M0, dict(OV, rounds=125)), ("diffusion_nft", M0, dict(OV, reward_shuffle={"mode": "x"})),
           ("diffusion_nft", M0, dict(OV, spectral_constraint={"mode": "foa"}))]
    for m, v, ov in bad:
        with pytest.raises(ValueError):
            RH.settings(v, m, ov)


def test_reward_scale_does_not_change_the_update():
    """The loss sees A = (R - mean) / (std + 1e-4) of the four rewards of a prompt: a head with another output scale or
    offset gives the same A up to 1e-4 / std, and |A| <= sqrt(3) < clip = 5, so the clip never binds."""
    from algorithms import group_advantages
    cfg = C.load_config()["train"]
    assert cfg["advantage"] == {"eps": 1e-4, "clip": 5.0} and cfg["group_size"] == 4
    rng = np.random.default_rng(0)
    for _ in range(200):
        z = rng.normal(0, .625, 4)
        a, std, _ = group_advantages(z.tolist(), 1e-4)
        b, stdb, _ = group_advantages((z * (0.428 / 0.625) - 3.0).tolist(), 1e-4)
        assert np.abs(a.numpy() - b.numpy()).max() <= np.sqrt(3) * 1e-4 / min(std, stdb) + 2e-5
        assert np.abs(a.numpy()).max() <= np.sqrt(3) + 1e-6


def _cfg(tmp_path, **reward):
    cfg = copy.deepcopy(resolved("W33_E2B_M0_s42"))
    cfg["train"]["reward"].update(reward)
    return cfg


@pytest.mark.parametrize("content", [None, b"another checkpoint"])
def test_wrong_checkpoint_stops_before_the_server(tmp_path, monkeypatch, content):
    from algorithms import NonRetryableError
    monkeypatch.setenv("ROBUST_RM_REPO", str(tmp_path))
    if content is not None:
        (tmp_path / "study" / "checkpoints").mkdir(parents=True)
        (tmp_path / M0["checkpoint"]).write_bytes(content)
    monkeypatch.setattr(RH, "_client_module", lambda *a: pytest.fail("the client was built"))
    with pytest.raises(NonRetryableError, match="sha256"):
        RH.build(_cfg(tmp_path))


def test_a_run_never_trains_on_another_reward():
    import reward as RW
    RH.check_reward_object(RW.MockReward(), M0)
    RH.check_reward_object(types.SimpleNamespace(label="MAIN", reward_head=dict(M0)), M0)
    for other in (types.SimpleNamespace(label="MAIN"), types.SimpleNamespace(label="MAIN", reward_head=dict(M0, name="M3"))):
        with pytest.raises(ValueError):
            RH.check_reward_object(other, M0)


def test_status_checks():
    good = {"reward": {"weights_sha256": M0["sha256"], "training_reward_head": dict(M0)}}
    m3 = {"reward": {"weights_sha256": C.load_config()["train"]["reward"]["weights_sha256"], "expr4_reward": "M3Reward"}}
    assert all(RH.status_checks(good, M0, False).values()) and not any(RH.status_checks(m3, M0, False).values())
    assert not any(RH.status_checks({}, M0, False).values())
    assert RH.status_checks({"reward": {"label": "SYNTHETIC"}}, M0, True) == {"mock": True}
    assert RH.status_checks(m3, M0, True) == {"mock": False}


# ---------------------------------------------------------------------------------------------------- trainer (fake policy)
@pytest.fixture
def tree(tmp_path_factory, tmp_path, monkeypatch):
    base = tmp_path_factory.getbasetemp() / "ext_train_formal"
    base.mkdir(exist_ok=True)
    return H.formal_tree(base, monkeypatch, tmp_path)


def _head_reward():
    """A stand-in for HeadReward: synthetic scores, but it presents itself as the pinned head (not as a mock)."""
    import reward as RW

    class Fake(RW.MockReward):
        label, reward_head, closed = "MAIN", dict(M0), 0

        def info(self):
            return {"label": "MAIN", "weights_sha256": M0["sha256"], "training_reward_head": dict(M0)}

        def close(self):
            type(self).closed += 1
    return Fake()


def _run(cfg, pol, xid, ov, reward=None, evd=None, **kw):
    from ext import train_variant as TV
    out = C.root(cfg) / "ext" / xid
    st = TV.run(cfg, H.exp(xid, "diffusion_nft", ov, **kw), out, policy=pol, reward=reward, evd_fn=evd or H.EvdStub())
    return st, out / "run"


@needs_tree
def test_run_with_the_head_equals_the_control_except_for_the_score_name(tree, monkeypatch):
    """Same synthetic scores in both runs: log, LoRA and validation clips are equal. The head reward is built for the
    training only, is closed before the EVD, and the validation scores of rounds > 0 are not called m3."""
    import reward as RW
    import torch
    from ext import gen as G
    from ext import train_variant as TV
    cfg, pol = tree
    a, da = _run(cfg, pol, "TH_ctl", RECIPE, reward=RW.MockReward())
    built = []
    monkeypatch.setattr(RH, "build", lambda c, device="cuda": built.append(_head_reward()) or built[-1])
    monkeypatch.setattr(RW, "build_reward", lambda *x, **k: pytest.fail("the trainer built the M3 reward"))

    class Evd(H.EvdStub):
        def __call__(self, c, *x):
            assert built[0].closed == 1                                              # one scoring server at a time
            assert c["train"]["reward"] == cfg["train"]["reward"]                    # the EVD scores the M3 pin
            return super().__call__(c, *x)
    b, db = _run(cfg, pol, "TH_head", OV, evd=Evd())
    assert a["state"] == b["state"] == "PASS", (a["failed"], b["failed"])
    assert len(built) == 1 and built[0].closed == 1
    ra, rb = (C.read_csv(d / "training_log.csv") for d in (da, db))
    assert len(ra) == 3 and H.strip(ra) == H.strip(rb)
    la, lb = (torch.load(d / "checkpoints" / "round_003" / "state.pt", weights_only=False) for d in (da, db))
    assert all(torch.equal(la["lora"][k], lb["lora"][k]) for k in la["lora"])
    extra = {k for k in lb["code_sha256"] if k not in la["code_sha256"]}
    assert len(extra) == 2 and any(k.endswith("ext/reward_head.py") for k in extra) \
        and any(k.endswith("reward_head_server/m3_score_server.py") for k in extra)
    assert all(la["code_sha256"][k] == lb["code_sha256"][k] for k in la["code_sha256"])
    va, vb = (C.read_csv(d / "val_m3.csv") for d in (da, db))
    assert len(va) == len(vb) > 0 and RH.VAL_COLUMN not in va[0]
    for x, y in zip(va, vb):
        assert (x["round"], x["sample_id"], x["wav_sha256"]) == (y["round"], y["sample_id"], y["wav_sha256"])
        if int(y["round"]) == 0:
            assert y["m3"] == x["m3"] != "" and y[RH.VAL_COLUMN] == ""
        else:
            assert y["m3"] == "" and y[RH.VAL_COLUMN] == x["m3"] != ""
    rec = C.read_json(db / "val" / "round_003" / "COMPLETE.json")
    assert rec["reward_head"] == "M0" and "mean_m3" not in rec and np.isfinite(rec["mean_reward_head_score"])
    assert C.read_json(db / "STATUS.json")["reward"]["training_reward_head"] == M0
    # the checkpoint can be evaluated like every other ext training, and a run on M3 would not pass the verification
    m = G.resolve_model(cfg, "ext:TH_head:r003")
    assert m["kind"] == "ext" and m["round"] == 3 and m["state_sha256"]
    p = TV.plan(cfg, H.exp("TH_head", "diffusion_nft", OV), db.parent)
    assert TV.verify_run(p)[1] == []
    st = C.read_json(db / "STATUS.json")
    C.write_json(db / "STATUS.json", dict(st, reward={"weights_sha256": cfg["train"]["reward"]["weights_sha256"]}))
    assert TV.verify_run(p)[1] == ["reward_head_weights_sha256", "reward_head_name"]


@needs_tree
def test_the_trainer_refuses_a_reward_that_is_not_the_head(tree):
    """The guard must be called where the trainer is built, not only exist (review of wave 33b, F2)."""
    r = _head_reward()
    r.reward_head = dict(M0, name="M3")
    cfg, pol = tree
    with pytest.raises(ValueError, match="is not the M0 head"):
        _run(cfg, pol, "TH_other", OV, reward=r)
    assert not list((C.root(cfg) / "ext" / "TH_other" / "run").glob("checkpoints/round_*/state.pt"))


@needs_tree
def test_the_server_is_closed_when_the_training_fails(tree, monkeypatch):
    cfg, pol = tree
    r = _head_reward()
    monkeypatch.setattr(RH, "build", lambda c, device="cuda": r)
    monkeypatch.setattr(type(r), "score", lambda self, *a: (_ for _ in ()).throw(RuntimeError("scoring server died")))
    evd = H.EvdStub()
    try:
        st, _ = _run(cfg, pol, "TH_fail", OV, evd=evd)
        assert st["state"] != "PASS"
    except Exception as e:  # noqa: BLE001
        assert "scoring server died" in str(e)
    assert r.closed == 1 and evd.calls == []


# the next two need no GCCA project: they run wherever the suite runs
def test_validation_never_stores_the_head_score_as_m3(tmp_path):
    """RH.validate on a stub trainer: rounds > 0 have an empty m3 column, a round-0 row keeps its M3 score."""
    import train as T
    logged, d0 = [], tmp_path / "val" / "round_000"
    C.write_csv(d0 / "val_m3.csv", [{"round": 0, "sample_id": "v0", "m3": 1.25}], T.VAL_FIELDS)
    C.write_json(d0 / "COMPLETE.json", {"round": 0})
    tr = types.SimpleNamespace(
        dir=tmp_path, val_dir=lambda r: tmp_path / "val" / f"round_{r:03d}", method="diffusion_nft", head=dict(M0),
        log=logged.append, policy=types.SimpleNamespace(lora_sha256=lambda s: "lora"),
        _val_generate=lambda out, r, s: [{"round": r, "sample_id": f"v{i}", "m3": -3.0 - i} for i in range(2)])
    RH.validate(tr, 50, {})
    rows = C.read_csv(tr.val_dir(50) / "val_m3.csv")
    assert [(x["m3"], float(x[RH.VAL_COLUMN])) for x in rows] == [("", -3.0), ("", -4.0)]
    rec = C.read_json(tr.val_dir(50) / "COMPLETE.json")
    assert rec == {"round": 50, "n": 2, "lora_sha256": "lora", "mean_reward_head_score": -3.5, "reward_head": "M0"}
    both = C.read_csv(tmp_path / "val_m3.csv")
    assert [(x["round"], x["m3"], x[RH.VAL_COLUMN]) for x in both] == \
        [("0", "1.25", ""), ("50", "", "-3.0"), ("50", "", "-4.0")]
    assert len(logged) == 1 and "not M3" in logged[0]


@pytest.mark.parametrize("training_fails", [False, True])
def test_run_closes_the_scoring_server_before_the_evd(tmp_path, monkeypatch, training_fails):
    """The real train_variant.run with stubs around it: the server of the head is closed exactly once when the training
    ends, also when it ends with an error, and it is already closed when the EVD (which starts an M3 server) begins."""
    from ext import train_variant as TV
    cfg = dict(copy.deepcopy(resolved("W33_E2B_M0_s42")), root=str(tmp_path))
    out, seen, done = tmp_path / "ext" / "TH_close", [], []
    p = {"cfg": cfg, "base": cfg, "method": "diffusion_nft", "expected": {"rounds": 200}, "notes": [], "mock_rm": False,
         "limited": False, "run_dir": out / "run", "evd_dir": out / "evd", "train_fingerprint": "t" * 64,
         "formal_train_fingerprint": "f" * 64}
    r = _head_reward()

    class Stop(Exception):
        pass

    def train(c, method, *, reward, trainer_cls, **kw):
        assert reward is r and r.closed == 0 and trainer_cls is TV.ExtTrainer
        done.append(method)
        if training_fails:
            raise RuntimeError("scoring server died")

    def evd(*a, **k):
        seen.append(r.closed)
        raise Stop("the EVD was reached")
    monkeypatch.setattr(TV, "plan", lambda *a, **k: p)
    monkeypatch.setattr(TV, "_prepare_run_dir", lambda *a: None)
    monkeypatch.setattr(TV, "verify_run", lambda *a: ({"rounds": 200}, []) if done else ({}, ["not trained"]))
    monkeypatch.setattr(TV, "verify_evd", lambda *a: (False, ["no EVD"], {}))
    monkeypatch.setattr(TV, "reset_policy", lambda *a: None)
    monkeypatch.setattr(TV, "run_evd", evd)
    monkeypatch.setattr(TV.T, "train", train)
    monkeypatch.setattr(RH, "build", lambda c, device="cuda": r)
    with pytest.raises(RuntimeError if training_fails else Stop):
        TV.run(cfg, {"id": "TH_close", "type": "train_variant", "overrides": OV}, out, log=lambda *a: None, policy=object())
    assert done == ["diffusion_nft"] and r.closed == 1 and seen == ([] if training_fails else [1])
    assert C.read_json(out / "STATUS.json")["state"] == "FAIL"


# ---------------------------------------------------------------------------------------------------- the scoring server
CONFIG = "def resolve_device(d):\n    return 'cpu'\n"
HEAD = '''import torch


class TuneJury(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = torch.nn.Linear(2048, n)

    def forward(self, x):
        return self.net(x).sum(1, keepdim=True)


def load_head(device, checkpoint):
    s = torch.load(checkpoint, map_location="cpu", weights_only=True)
    m = TuneJury(len(s["net.bias"]))
    m.load_state_dict(s, strict=True)
    return m.to(device).eval()
'''
SCORE = '''import hashlib
from pathlib import Path
from threading import RLock

import numpy as np

from robust_rm.models.tunejury import load_head

SCORING_LOCK = RLock()


def vec(b, n):
    return np.random.default_rng(int(hashlib.sha256(b).hexdigest()[:12], 16)).normal(size=n).astype(np.float32)


class Store:
    protocol = {"version": 3, "clap": "fake", "mert": "fake"}
    clap = mert = None

    def encode(self, jobs):
        return np.stack([vec(identity.encode(), 1536) for _, _, identity in jobs])

    def text(self, prompts):
        return {p: vec(p.encode(), 512) for p in prompts}


def scorer(device):
    return Store(), load_head(device, Path(__file__).parent / "study/checkpoints/M3_best.pt")
'''


def _expected(repo, name, clip, prompt):
    """The head on the features of one clip, computed without the server."""
    import hashlib
    import torch
    ns = {}
    exec("import hashlib\nimport numpy as np\n" + SCORE[SCORE.index("def vec"):SCORE.index("class Store")], ns)
    i = hashlib.sha256(np.ascontiguousarray(clip.T, dtype="<f4").tobytes()).hexdigest()
    f = np.concatenate((ns["vec"](i.encode(), 1536), ns["vec"](prompt.encode(), 512)))
    s = torch.load(repo / f"study/checkpoints/{name}_best.pt", weights_only=True)
    return float((s["net.weight"].numpy() @ f + s["net.bias"].numpy()).sum())


@pytest.fixture
def own_modules():
    """These modules are imported from other places here than in the rest of the suite: restore them afterwards."""
    def mine():
        return {k: v for k, v in sys.modules.items() if k in ("reward_adapter", "score", RH._MODULE)
                or k.split(".")[0] in ("robust_rm", "tunejury")}
    before = mine()
    for k in before:
        del sys.modules[k]
    yield
    for k in mine():
        del sys.modules[k]
    sys.modules.update(before)


@pytest.fixture
def fake_rm(tmp_path, monkeypatch, own_modules):
    """A git checkout with fake encoders and two small heads, and the real adapter + server files whose two pins
    (M3 sha256, commit) are replaced by the ones of this checkout. Everything else is the code of the training."""
    import reward as RW
    import torch
    repo, ad = tmp_path / "rm", tmp_path / "adapter"
    (repo / "robust_rm" / "models").mkdir(parents=True)
    (repo / "study" / "checkpoints").mkdir(parents=True)
    for f, t in (("score.py", SCORE), ("robust_rm/__init__.py", ""), ("robust_rm/config.py", CONFIG),
                 ("robust_rm/models/__init__.py", ""), ("robust_rm/models/tunejury.py", HEAD)):
        (repo / f).write_text(t, encoding="utf-8")
    for k, (name, n) in enumerate((("M0", 1), ("M3", 1), ("BIG", 2))):
        g = torch.Generator().manual_seed(k)
        torch.save({"net.weight": torch.randn(n, 2048, generator=g), "net.bias": torch.randn(n, generator=g)},
                   repo / "study" / "checkpoints" / f"{name}_best.pt")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false"]
    for c in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "x"]):
        subprocess.run(git + c, check=True)
    commit = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    sha = {n: C.sha256_file(repo / f"study/checkpoints/{n}_best.pt") for n in ("M0", "M3", "BIG")}
    shutil.copytree(RW.ADAPTER_DIR, ad, ignore=shutil.ignore_patterns("__pycache__", "smoke_runs"))
    t = (ad / "reward_adapter.py").read_text(encoding="utf-8")
    for old, new in (("087c9469983385c6066f32139e672bbfa43f5a62", commit),
                     ("07e44165321f00bb3d8dfe221d4ee342739929268a2a42504bde9294c9a070aa", sha["M3"])):
        assert t.count(f'"{old}"') == 1
        t = t.replace(f'"{old}"', f'"{new}"')
    (ad / "reward_adapter.py").write_text(t, encoding="utf-8")
    monkeypatch.setattr(RW, "ADAPTER_DIR", ad)
    monkeypatch.setenv("ROBUST_RM_REPO", str(repo))
    monkeypatch.setenv("TEAM_RM_SERVER_PYTHON", sys.executable)
    monkeypatch.setenv(RH.ENV, "outer value")
    monkeypatch.syspath_prepend(str(ad))
    cfg = _cfg(tmp_path, commit=commit, weights_sha256=sha["M3"], version=f"robust_rm_{commit[:8]}_M3_adapter_r2",
               freeze_file=str(tmp_path / "pin.json"))
    pre = {"target_sr": 48000, "channels": "stereo", "loudness_norm": False, "target_lufs": None, "duration_s": 10.0,
           "crop_pad": "official_first_30s", "tolerance_samples": 1}
    C.write_json(tmp_path / "pin.json", {"adapter_info": {"preprocess": pre, "official_protocol": {
        "version": 3, "clap": "fake", "mert": "fake"}}})
    cfg["train"]["ext"]["reward_head"] = dict(M0, sha256=sha["M0"])
    return types.SimpleNamespace(cfg=cfg, repo=repo, sha=sha, commit=commit, pin=tmp_path / "pin.json")


@posix
def test_server_scores_with_the_pinned_head(fake_rm):
    """The real client, protocol, wrapper, official server and TeamRM; only encoders and head weights are fake."""
    import reward as RW
    clips = np.random.default_rng(0).normal(0, .1, (3, 2, 4800)).astype(np.float32)
    prompts = ["a", "b", "a"]
    h, m = RH.build(fake_rm.cfg, device="cpu"), RW.M3Reward(fake_rm.cfg, device="cpu")
    try:
        got, ref = h.score(clips, 48000, prompts), m.score(clips, 48000, prompts)
        for name, s in (("M0", got), ("M3", ref)):
            assert np.allclose(s, [_expected(fake_rm.repo, name, c, p) for c, p in zip(clips, prompts)], atol=2e-3)
        assert np.abs(got - ref).min() > .1
        i, j = h.info(), m.info()
        assert i["weights_sha256"] == fake_rm.sha["M0"] and i["expr4_reward"] == "HeadReward" and "weights_path" not in i
        assert i["training_reward_head"] == fake_rm.cfg["train"]["ext"]["reward_head"]
        assert i["reward_head"]["replaced_head_sha256"] == fake_rm.sha["M3"] == j["weights_sha256"]
        assert i["version"] == f"robust_rm_{fake_rm.commit[:8]}_M0_adapter_r2" and j["version"].endswith("M3_adapter_r2")
        for k in ("preprocess", "official_protocol", "microbatch", "determinism", "repo_commit", "reward_adapter_sha256"):
            assert i[k] == j[k], k                                                   # everything before the head is the same
        assert i["microbatch"] == 1 and os.environ[RH.ENV] == "outer value"
        json.dumps(i)
    finally:
        h.close(), m.close()
    assert h.adapter.proc.poll() == 0


@posix
def test_server_refuses_a_wrong_head(fake_rm, monkeypatch):
    from algorithms import NonRetryableError
    head = fake_rm.cfg["train"]["ext"]["reward_head"]
    # another architecture: the server stops at the start
    head.update(checkpoint="study/checkpoints/BIG_best.pt", sha256=fake_rm.sha["BIG"])
    with pytest.raises(RuntimeError, match="architecture"):
        RH.build(fake_rm.cfg, device="cpu")
    # the file changes between the check of the client and the load of the server
    head.update(checkpoint=M0["checkpoint"], sha256=fake_rm.sha["M3"])
    with monkeypatch.context() as c:
        c.setattr(C, "sha256_file", lambda p: fake_rm.sha["M3"])
        with pytest.raises(RuntimeError, match="checkpoint sha256"):
            RH.build(fake_rm.cfg, device="cpu")
    # an encoder that differs from the frozen pin
    head.update(sha256=fake_rm.sha["M0"])
    pin = C.read_json(fake_rm.pin)
    pin["adapter_info"]["official_protocol"]["mert"] = "another"
    C.write_json(fake_rm.pin, pin)
    with pytest.raises(NonRetryableError, match="official_protocol"):
        RH.build(fake_rm.cfg, device="cpu")


@posix
def test_the_checkout_commit_is_checked(fake_rm, monkeypatch):
    """A pin whose commit has the same first 8 characters (same version string) but is another commit: only the commit
    check can see it. The run stops without a retry and the server is stopped."""
    from algorithms import NonRetryableError
    rc, closed, close = fake_rm.cfg["train"]["reward"], [], RH.HeadReward.close

    def spy(self):
        close(self)
        closed.append(self.adapter.proc.poll())
    monkeypatch.setattr(RH.HeadReward, "close", spy)
    rc["commit"] = fake_rm.commit[:8] + ("0" if fake_rm.commit[8] != "0" else "1") * 32
    with pytest.raises(NonRetryableError, match=r"differs from its pin: \['repo_commit'\]"):
        RH.build(fake_rm.cfg, device="cpu")
    assert closed == [0]


def test_shared_adapter_module_is_untouched(monkeypatch, own_modules):
    """The EVD of the same process uses the module `reward_adapter`; the head's client is a private copy."""
    import reward as RW
    monkeypatch.syspath_prepend(str(RW.ADAPTER_DIR))
    import reward_adapter as ra
    before = (ra.HERE, ra.M3_SHA256, ra.TeamRM.version, ra.TeamRMSubprocess.version, ra.TeamRM)
    m = RH._client_module(M0, "v")
    assert m is not ra and m.HERE == RH.SERVER_DIR and m.M3_SHA256 == M0["sha256"] and m.TeamRMSubprocess.version == "v"
    assert before == (ra.HERE, ra.M3_SHA256, ra.TeamRM.version, ra.TeamRMSubprocess.version, ra.TeamRM)
    assert sys.modules["reward_adapter"] is ra


@pytest.mark.skipif(not (Path(os.environ.get("EXPR4_ROBUST_RM_LOCAL", "/nonexistent")) / M0["checkpoint"]).is_file(),
                    reason="EXPR4_ROBUST_RM_LOCAL (a Robust_RM checkout at 087c9469 with M0 / M3) is not set")
def test_real_heads_through_the_real_adapter(monkeypatch, own_modules):
    """The real TeamRM.__init__ (commit, M3 sha256) and the official load_head on the real M0 / M3 files; the encoders are
    replaced by fixed vectors. The swapped scorer returns exactly load_head(M0) on the features, not load_head(M3)."""
    import importlib.util
    import threading
    import torch
    import reward as RW
    repo = Path(os.environ["EXPR4_ROBUST_RM_LOCAL"])

    class TuneJury(torch.nn.Module):                 # the upstream file is a download of the cluster checkout; same layout
        def __init__(self, input_dim, hidden_layers, dropout_rate):
            super().__init__()
            layers, d = [], input_dim
            for h in hidden_layers:
                layers += [torch.nn.Linear(d, h), torch.nn.BatchNorm1d(h), torch.nn.ReLU(), torch.nn.Dropout(dropout_rate)]
                d = h
            self.net = torch.nn.Sequential(*layers, torch.nn.Linear(d, 1))

        def forward(self, x):
            return self.net(x)
    monkeypatch.setitem(sys.modules, "tunejury", types.ModuleType("tunejury"))
    mod = types.ModuleType("tunejury.model")
    mod.TuneJury = TuneJury
    monkeypatch.setitem(sys.modules, "tunejury.model", mod)
    monkeypatch.syspath_prepend(str(repo))
    monkeypatch.syspath_prepend(str(RW.ADAPTER_DIR))
    from robust_rm.models.tunejury import load_head
    rng = np.random.default_rng(1)
    audio, text = rng.normal(size=(2, 1536)).astype(np.float32), rng.normal(size=512).astype(np.float32)

    class Store:
        protocol, clap, mert, n = {"version": 3}, None, None, 0

        def encode(self, jobs):
            self.n += 1
            return audio[self.n - 1:self.n]

        def text(self, prompts):
            return {p: text for p in prompts}
    fake = types.ModuleType("score")
    fake.SCORING_LOCK = threading.RLock()
    fake.scorer = lambda device: (Store(), load_head(device, repo / "study/checkpoints/M3_best.pt"))
    monkeypatch.setitem(sys.modules, "score", fake)
    import reward_adapter as ra
    spec = importlib.util.spec_from_file_location("e2b_wrapper", RH.SERVER_FILE)
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    kw = dict(device="cpu", repo=str(repo), microbatch=1)
    clips = np.zeros((2, 2, 480000), np.float32) + rng.normal(0, .01, (2, 2, 480000)).astype(np.float32)
    x = torch.from_numpy(np.concatenate((audio, np.stack([text, text])), axis=1))
    with torch.inference_mode():
        want = {n: load_head("cpu", repo / f"study/checkpoints/{n}_best.pt")(x).numpy().reshape(-1) for n in ("M0", "M3")}
    head = w.head_class(ra, dict(M0, version="robust_rm_087c9469_M0_adapter_r2"))(**kw)
    assert np.allclose(head.score(clips, 48000, ["p", "p"]), want["M0"], atol=1e-5)
    assert np.allclose(ra.TeamRM(**kw).score(clips, 48000, ["p", "p"]), want["M3"], atol=1e-5)
    assert np.abs(want["M0"] - want["M3"]).min() > 1e-3
    assert head.info()["reward_head"]["replaced_head_sha256"] == ra.M3_SHA256 and head.info()["weights_sha256"] == M0["sha256"]
    with pytest.raises(ValueError, match="checkpoint sha256"):
        w.head_class(ra, dict(M0, sha256="0" * 64, version="v"))(**kw)
