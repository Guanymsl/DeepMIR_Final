"""Extended adaptive reference controllers (ext/train_variant.py `adaptive_reference`: controller dual | pi |
proportional, c0, lo, hi, rate, k_i, k_p, gain, window, update_every). CPU; the trainer tests use the fake policy +
mock reward through the real Trainer (tests/test_ext_train_helpers.py). NOT results."""
import math
from pathlib import Path

import pytest
import torch

import common as C
import test_ext_train_helpers as H
from ext import train_variant as TV

needs_gcca = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")

# T33 resolved with the pre-extension ext/train_variant.py (sha256 dfdb0e08e751000b...); the same value is the training
# fingerprint recorded in the T33 run's STATUS.json on the cluster (run 2026-12-17, PASS).
T33_FP = "14621412cc7e9b9568c04890c8193271a180bca668368aff8e0113eb9a88a3e2"
DDPO_DUAL_FP = "2791547535f75a00e58e94d35d0854ef685d2b950bcb49061a8181d010f6edb4"     # {adaptive_reference: {}}, ddpo
T33_EXT = {"param": "reference_coefficient", "init": 1e-4, "lo": 1e-4, "hi": 10.0, "delta": 0.05, "rate": 0.1,
           "window": 20}
DDPO_EXT = {"param": "kl_beta", "init": 0.04, "lo": 1e-3, "hi": 10.0, "delta": 0.01, "rate": 0.1, "window": 20}
EXP_DIR = Path(TV.__file__).resolve().parent / "experiments"


def _full(tmp_path):
    return C.load_config(root=tmp_path)


def _ar(full, spec, method="diffusion_nft", **ov):
    return TV.apply_overrides(full, method, dict(ov, adaptive_reference=spec), n_train=200)


# ---------------------------------------------------------------------------------------------------- backward compat.
def test_t33_resolution_and_fingerprint_unchanged(tmp_path):
    full = _full(tmp_path)
    for spec in ({"delta": 0.05}, {}, None, {"controller": "dual"}, {"delta": 0.05, "controller": "dual"}):
        o = _ar(full, spec)
        assert o["train"]["ext"] == {"adaptive_reference": T33_EXT, "changed": ["adaptive_reference"]}
        assert list(o["train"]["ext"]["adaptive_reference"]) == ["param", "init", "lo", "hi", "delta", "rate", "window"]
        assert C.train_fingerprint(o) == T33_FP
        assert {k: v for k, v in o.items() if k != "train"} == {k: v for k, v in full.items() if k != "train"}
        assert {k: v for k, v in o["train"].items() if k != "ext"} == full["train"]
    o = _ar(full, {}, method="ddpo")
    assert o["train"]["ext"]["adaptive_reference"] == DDPO_EXT and C.train_fingerprint(o) == DDPO_DUAL_FP
    assert C.train_fingerprint(_ar(full, {"controller": "dual"}, method="ddpo")) == DDPO_DUAL_FP


def test_t33_yaml_plan_unchanged(tmp_path):
    import yaml
    exp = yaml.safe_load((EXP_DIR / "T33.yaml").read_text(encoding="utf-8"))
    p = TV.plan(_full(tmp_path), exp, tmp_path / "T33")             # also checks the YAML `expected` counts
    assert p["train_fingerprint"] == T33_FP
    assert p["cfg"]["train"]["ext"]["adaptive_reference"] == T33_EXT


@needs_gcca
def test_legacy_trainer_columns_and_state(tmp_path, monkeypatch):
    import reward as RW
    import train as T
    (tmp_path / "cache").mkdir()
    cfg, pol = H.formal_tree(tmp_path / "cache", monkeypatch, tmp_path / "t")
    c = TV.apply_overrides(cfg, "diffusion_nft", {"adaptive_reference": {"delta": 0.05}})
    tr = TV.ExtTrainer(dict(c, _run_dir=str(tmp_path / "t" / "ext" / "L" / "run")), "diffusion_nft", pol, RW.MockReward())
    assert tr.LOG_FIELDS == T.LOG_FIELDS + TV.EXT_FIELDS and not tr.ar_ext and tr.dual == 1e-4
    assert set(tr.ext_state()) == {"pool", "dual", "two", "sampler", "ckpt_rounds"}
    assert "dual_controller_state" not in tr.summary()["ext"]


# ---------------------------------------------------------------------------------------------------- resolution
def test_extended_resolution_defaults(tmp_path):
    full = _full(tmp_path)
    o = _ar(full, {"controller": "pi", "delta": 6e-4, "k_i": 0.015, "k_p": 0.15})
    assert o["train"]["ext"] == {"adaptive_reference": {
        "param": "reference_coefficient", "controller": "pi", "init": 1e-4, "lo": 1e-4, "hi": 10.0, "delta": 6e-4,
        "window": 20, "update_every": 1, "k_i": 0.015, "k_p": 0.15}, "changed": ["adaptive_reference"]}
    assert C.train_fingerprint(o) != T33_FP
    a = _ar(full, {"controller": "proportional", "gain": 2, "c0": 0.5, "lo": 0.01, "hi": 3, "window": 5,
                   "update_every": 4})["train"]["ext"]["adaptive_reference"]
    assert a == {"param": "reference_coefficient", "controller": "proportional", "init": 0.5, "lo": 0.01, "hi": 3.0,
                 "delta": 0.05, "window": 5, "update_every": 4, "gain": 2.0}
    a = _ar(full, {"rate": 0.1})["train"]["ext"]["adaptive_reference"]          # extended dual = PREREG numbers
    assert a == dict(T33_EXT, controller="dual", update_every=1)
    assert _ar(full, {"lo": 1e-3})["train"]["ext"]["adaptive_reference"]["init"] == 1e-3        # c0 defaults to lo


@pytest.mark.parametrize("spec,match", [
    ({"kappa": 1.0}, "unknown"),
    ({"controller": "pid"}, "controller must be"),
    ({"controller": 1}, "controller must be"),
    ({"controller": "pi", "k_i": 0.03}, r"needs \['k_p'\]"),
    ({"controller": "pi", "k_p": 0.3}, r"needs \['k_i'\]"),
    ({"controller": "proportional"}, r"needs \['gain'\]"),
    ({"controller": "dual", "gain": 1.0}, "do not apply"),
    ({"controller": "pi", "k_i": 0.03, "k_p": 0.3, "rate": 0.1}, "do not apply"),
    ({"controller": "proportional", "gain": 1.0, "k_i": 0.1}, "do not apply"),
    ({"controller": "pi", "k_i": 0.0, "k_p": 0.3}, "k_i must be a finite number > 0"),
    ({"controller": "pi", "k_i": 0.03, "k_p": -0.3}, "k_p must be"),
    ({"controller": "pi", "k_i": float("nan"), "k_p": 0.3}, "k_i must be"),
    ({"controller": "proportional", "gain": float("inf")}, "gain must be"),
    ({"controller": "proportional", "gain": True}, "gain must be"),
    ({"controller": "proportional", "gain": "1"}, "gain must be"),
    ({"rate": 0.0}, "rate must be"),
    ({"rate": 0.1, "delta": 0.0}, "delta must be"),
    ({"rate": 0.1, "delta": float("nan")}, "delta must be"),
    ({"rate": 0.1, "lo": 0.0}, "lo must be"),
    ({"rate": 0.1, "hi": float("inf")}, "hi must be"),
    ({"rate": 0.1, "lo": 1.0, "hi": 1.0}, "lo < hi"),
    ({"rate": 0.1, "lo": 2.0, "hi": 1.0}, "lo < hi"),
    ({"rate": 0.1, "c0": 5e-5}, "lo <= c0 <= hi"),
    ({"rate": 0.1, "c0": 11.0}, "lo <= c0 <= hi"),
    ({"rate": 0.1, "c0": -1.0}, "c0 must be"),
    ({"window": 0}, "window must be an integer"),
    ({"window": 21}, "window must be an integer"),
    ({"window": 2.5}, "window must be an integer"),
    ({"window": 20.0}, "window must be an integer"),
    ({"window": True}, "window must be an integer"),
    ({"update_every": 0}, "update_every must be an integer"),
    ({"update_every": 1.5}, "update_every must be an integer"),
    ({"delta": 0.0}, "delta must be"),                                  # legacy form: delta still validated
    ({"delta": -0.05}, "delta must be"),
    ({"delta": float("inf")}, "delta must be"),
    ([("delta", 0.05)], "must be a mapping"),
])
def test_validation_errors(tmp_path, spec, match):
    with pytest.raises(ValueError, match=match):
        _ar(_full(tmp_path), spec)


@pytest.mark.parametrize("spec", [
    {"controller": "pi", "k_i": 0.03, "k_p": 0.3}, {"controller": "proportional", "gain": 1.0}, {"rate": 0.1},
    {"window": 5}, {"update_every": 2}, {"c0": 0.04}, {"delta": 0.01, "controller": "dual", "lo": 1e-3},
])
def test_extended_controllers_are_nft_only(tmp_path, spec):
    with pytest.raises(ValueError, match="diffusion_nft only"):
        _ar(_full(tmp_path), spec, method="ddpo")


# ---------------------------------------------------------------------------------------------------- update math
def _cfg(**kw):
    a = {"param": "reference_coefficient", "controller": "dual", "init": 1e-4, "lo": 1e-4, "hi": 10.0, "delta": 0.05,
         "window": 20, "update_every": 1}
    a.update(kw)
    return a


def test_controller_update_math():
    # dual: the PREREG expression c exp(rate (D - delta) / delta), clipped
    a = _cfg(rate=0.1)
    assert TV.controller_update(a, 1e-3, 0.1, None) == 1e-3 * math.exp(0.1 * (0.1 - 0.05) / 0.05)
    assert TV.controller_update(a, 1e-4, 0.0, 0.7) == 1e-4                       # floor; prev error ignored
    assert TV.controller_update(a, 9.0, 50.0, None) == 10.0                      # ceiling
    assert TV.controller_update(a, 1.0, 1e6, None) == 10.0                       # exp overflow -> hi, no exception
    # pi: log c' = log c + k_i e + k_p (e - e_prev), e_{-1} := e_0
    p = _cfg(controller="pi", k_i=0.03, k_p=0.3, init=0.01)
    e0, e1 = (0.02 - 0.05) / 0.05, (0.08 - 0.05) / 0.05
    assert TV.controller_update(p, 0.01, 0.02, None) == 0.01 * math.exp(0.03 * e0)          # no derivative kick
    c1 = 0.01 * math.exp(0.03 * e0)
    assert TV.controller_update(p, c1, 0.08, e0) == c1 * math.exp(0.03 * e1 + 0.3 * (e1 - e0))
    assert TV.controller_update(p, c1, 0.08, e0) > c1 * math.exp(0.03 * e1)                 # P term leads
    assert TV.controller_update(p, 1e-4, 0.0, -1.0) == 1e-4                     # clipped at lo ...
    assert TV.controller_update(p, 1e-4, 0.0, -1.0) == TV.controller_update(p, 1e-4, 0.0, None)
    # ... and leaves the bound on the first positive error (state = clipped c: no integral wind-up)
    assert TV.controller_update(p, 1e-4, 0.1, -1.0) == 1e-4 * math.exp(0.03 * 1.0 + 0.3 * 2.0)
    assert TV.controller_update(p, 9.9, 5.0, 0.0) == 10.0
    # proportional: c = clip(c0 + gain max(0, e)), memoryless
    q = _cfg(controller="proportional", gain=2.0, init=0.2, lo=0.1, hi=3.0)
    assert TV.controller_update(q, 2.5, 0.01, None) == 0.2                      # e < 0 -> c0, whatever c was
    assert TV.controller_update(q, 0.2, 0.1, 5.0) == 0.2 + 2.0 * 1.0
    assert TV.controller_update(q, 0.2, 1.0, None) == 3.0                       # ceiling
    assert TV.controller_update(_cfg(controller="proportional", gain=1.0, init=0.1, lo=0.1), 0.3, 0.05, None) == 0.1


def test_replay_window_and_update_every():
    D = [0.0, 0.01, 0.02, 0.09, 0.03, 0.12, 0.06, 0.05]
    p = _cfg(controller="pi", k_i=0.05, k_p=0.4, init=0.5, window=3, update_every=2)
    rows = TV.adaptive_reference_replay(p, D, guard_window=4)
    c, prev, guard = 0.5, None, []
    for r, row in enumerate(rows, start=1):
        guard = (guard + [D[r - 1]])[-4:]
        Dbar = sum(guard[-3:]) / len(guard[-3:])
        e = (Dbar - 0.05) / 0.05
        assert row["c_used"] == c and row["D"] == Dbar and row["error"] == e and row["updated"] == (r % 2 == 0)
        if r % 2 == 0:
            ep = e if prev is None else prev                   # previous UPDATE's error (2 rounds back), not round r-1
            c = min(max(c * math.exp(0.05 * e + 0.4 * (e - ep)), 1e-4), 10.0)
            prev = e
        assert row["c_next"] == c
    assert [x["c_used"] for x in rows][0:2] == [0.5, 0.5] and rows[2]["c_used"] == rows[3]["c_used"]
    assert rows[1]["D"] == (0.0 + 0.01) / 2 and rows[3]["D"] == (0.01 + 0.02 + 0.09) / 3      # partial, then window 3
    # proportional with update_every 3: held for two rounds after each update
    q = _cfg(controller="proportional", gain=1.0, init=0.1, window=1, update_every=3)
    rows = TV.adaptive_reference_replay(q, D)
    c6 = 0.1 + 1.0 * ((0.12 - 0.05) / 0.05)                   # round 6 (window 1: Dbar = 0.12); round 3 had e < 0
    assert [x["c_used"] for x in rows] == [0.1] * 6 + [c6, c6]
    assert [x["updated"] for x in rows] == [False, False, True, False, False, True, False, False]
    # legacy settings: the PREREG dual every round over the whole guard window
    rows = TV.adaptive_reference_replay(T33_EXT, D)
    c, w = 1e-4, []
    for r, row in zip(range(len(D)), rows):
        w.append(D[r])
        Dbar = sum(w) / len(w)
        c = float(min(max(c * math.exp(0.1 * (Dbar - 0.05) / 0.05), 1e-4), 10.0))
        assert row["c_next"] == c and row["updated"]


def test_replay_extended_dual_equals_legacy():
    D = [0.0] + [0.01 * (1.07 ** i) for i in range(60)]
    leg = TV.adaptive_reference_replay(dict(T33_EXT, delta=0.02), D)
    ext = TV.adaptive_reference_replay(dict(T33_EXT, delta=0.02, controller="dual", update_every=1), D)
    assert [x["c_next"] for x in leg] == [x["c_next"] for x in ext]
    assert max(x["c_next"] for x in leg) > 1e-3                                 # non-trivial trajectory


# ---------------------------------------------------------------------------------------------------- trainer
PI = {"controller": "pi", "k_i": 0.05, "k_p": 0.5, "c0": 0.01, "delta": 2e-7, "window": 3, "update_every": 2}


def _run(cfg, pol, name, ov, method="diffusion_nft"):
    import reward as RW
    out = C.root(cfg) / "ext" / name
    st = TV.run(cfg, H.exp(name, method, ov), out, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    return out / "run", st


@needs_gcca
def test_trainer_follows_the_controller(tmp_path, monkeypatch):
    """The logged c / Dbar / error of a trainer run = the replay of its own logged reference_deviation column."""
    import train as T
    (tmp_path / "cache").mkdir()
    cfg, pol = H.formal_tree(tmp_path / "cache", monkeypatch, tmp_path / "t")
    for name, spec in (("PI", PI), ("PROP", {"controller": "proportional", "gain": 0.004, "c0": 1e-3, "delta": 2e-7,
                                            "window": 2}),
                       ("DUALX", {"controller": "dual", "rate": 0.2, "c0": 0.05, "delta": 2e-7, "update_every": 3})):
        rd, st = _run(cfg, pol, name, {"adaptive_reference": spec, "rounds": 7, "prompt_order": "repeat"})
        with open(rd / "training_log.csv", encoding="utf-8") as f:
            assert f.readline().rstrip("\n").split(",") == T.LOG_FIELDS + TV.EXT_FIELDS + TV.AR_FIELDS
        rows = C.read_csv(rd / "training_log.csv")
        a = TV.apply_overrides(cfg, "diffusion_nft", {"adaptive_reference": spec})["train"]["ext"]["adaptive_reference"]
        rep = TV.adaptive_reference_replay(a, [float(r["reference_deviation"]) for r in rows])
        for r, x in zip(rows, rep):
            assert float(r["reference_coefficient_used"]) == x["c_used"]
            assert float(r["dual_D"]) == x["D"] and float(r["dual_error"]) == x["error"]
            assert float(r["dual_next"]) == x["c_next"] and r["dual_controller"] == spec["controller"]
        assert len({x["c_used"] for x in rep}) > 2, name                         # the controller did move c
        sd = torch.load(rd / "checkpoints" / "round_007" / "state.pt", weights_only=False)
        k = a["update_every"]
        assert sd["ext_state"]["dual"] == rep[-1]["c_next"]
        assert sd["ext_state"]["dual_ctl"] == {"prev_error": rep[(7 // k) * k - 1]["error"], "updates": 7 // k,
                                               "last_update_round": (7 // k) * k}
        assert st["extra"]["train_fingerprint"] != T33_FP


@needs_gcca
def test_extended_dual_with_prereg_numbers_equals_legacy_run(tmp_path, monkeypatch):
    """`rate: 0.1` (extended record, same numbers) reproduces the legacy run: same c, Dbar, LoRA; only the
    fingerprint and the two extra log columns differ."""
    import train as T
    (tmp_path / "cache").mkdir()
    cfg, pol = H.formal_tree(tmp_path / "cache", monkeypatch, tmp_path / "t")
    common = {"rounds": 7, "prompt_order": "repeat"}
    ra, sa = _run(cfg, pol, "LEG", dict(common, adaptive_reference={"delta": 2e-7}))
    rb, sb = _run(cfg, pol, "EXT", dict(common, adaptive_reference={"delta": 2e-7, "rate": 0.1}))
    with open(ra / "training_log.csv", encoding="utf-8") as f:
        assert f.readline().rstrip("\n").split(",") == T.LOG_FIELDS + TV.EXT_FIELDS
    la, lb = C.read_csv(ra / "training_log.csv"), C.read_csv(rb / "training_log.csv")
    keys = ("reference_deviation", "reference_coefficient_used", "dual_D", "dual_next", "loss", "grad_norm")
    assert [{k: r[k] for k in keys} for r in la] == [{k: r[k] for k in keys} for r in lb]
    assert len({r["reference_coefficient_used"] for r in la}) > 2
    a = torch.load(ra / "checkpoints" / "round_007" / "state.pt", weights_only=False)
    b = torch.load(rb / "checkpoints" / "round_007" / "state.pt", weights_only=False)
    assert all(torch.equal(a["lora"][k], b["lora"][k]) for k in a["lora"])
    assert "dual_ctl" not in a["ext_state"] and b["ext_state"]["dual_ctl"]["updates"] == 7
    assert sa["extra"]["train_fingerprint"] != sb["extra"]["train_fingerprint"]


@needs_gcca
@pytest.mark.parametrize("until", [2, 3])
def test_resume_restores_controller_state(tmp_path, monkeypatch, until):
    """Interrupted after an update round (2) or inside a hold (3) + a 'new process' = uninterrupted, bit for bit."""
    import shutil
    import reward as RW
    import train as T
    (tmp_path / "cache").mkdir()
    cfg, pol = H.formal_tree(tmp_path / "cache", monkeypatch, tmp_path / "t")
    e = H.exp("T_ctl_res", "diffusion_nft", {"adaptive_reference": PI, "rounds": 7, "prompt_order": "repeat"})
    ra, st = _run(cfg, pol, "A", e["overrides"])
    root2 = tmp_path / "second"
    for d in ("data", "runs"):
        shutil.copytree(C.root(cfg) / d, root2 / d)
    cfg2 = C.with_root(cfg, root2)
    b = root2 / "ext" / "B"
    p = TV.plan(cfg2, e, b)
    TV.reset_policy(pol, p["cfg"], 42)
    part = T.train(p["cfg"], "diffusion_nft", policy=pol, reward=RW.MockReward(), until=until, trainer_cls=TV.ExtTrainer)
    assert part["state"] == "RUNNING" and part["rounds_done"] == until
    saved = torch.load(b / "run" / "checkpoints" / "latest" / "state.pt", weights_only=False)
    assert saved["ext_state"]["dual_ctl"]["updates"] == until // 2
    pol.assign({k: torch.randn(v.shape) for k, v in pol.reference_state.items()})
    st2 = TV.run(cfg2, e, b, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st2["state"] == "PASS" and st2["counts"] == st["counts"]
    rb = b / "run"
    assert H.strip(C.read_csv(rb / "training_log.csv")) == H.strip(C.read_csv(ra / "training_log.csv"))
    la = torch.load(ra / "checkpoints" / "round_007" / "state.pt", weights_only=False)
    lb = torch.load(rb / "checkpoints" / "round_007" / "state.pt", weights_only=False)
    assert all(torch.equal(la["lora"][k], lb["lora"][k]) for k in la["lora"])
    assert la["ext_state"] == lb["ext_state"] and la["ext_state"]["dual_ctl"]["updates"] == 3


@needs_gcca
def test_state_dict_roundtrip_and_refusals(tmp_path, monkeypatch):
    import reward as RW
    from algorithms import NonRetryableError
    (tmp_path / "cache").mkdir()
    cfg, pol = H.formal_tree(tmp_path / "cache", monkeypatch, tmp_path / "t")
    c = dict(TV.apply_overrides(cfg, "diffusion_nft", {"adaptive_reference": PI}),
             _run_dir=str(tmp_path / "t" / "ext" / "S" / "run"))
    tr = TV.ExtTrainer(c, "diffusion_nft", pol, RW.MockReward())
    assert tr.ar_ext and tr.dual == 0.01 and tr.LOG_FIELDS[-2:] == TV.AR_FIELDS
    tr.guards["refdev"] = [1e-7, 3e-7, 5e-7]
    assert tr.controller_step(1, tr.dual)["dual_next"] == 0.01                  # round 1: hold (update_every 2)
    out = tr.controller_step(2, tr.dual)
    assert out["dual_D"] == (1e-7 + 3e-7 + 5e-7) / 3 and out["dual_error"] == (out["dual_D"] - 2e-7) / 2e-7
    assert out["dual_next"] == TV.controller_update(c["train"]["ext"]["adaptive_reference"], 0.01, out["dual_D"], None)
    assert out["dual_next"] != 0.01 and tr.dual == out["dual_next"]
    sd = tr.state_dict()
    assert sd["ext_state"]["dual_ctl"] == {"prev_error": out["dual_error"], "updates": 1, "last_update_round": 2}
    tr2 = TV.ExtTrainer(c, "diffusion_nft", pol, RW.MockReward())
    tr2.load_state_dict(sd)
    assert tr2.dual == tr.dual and tr2.dual_ctl == tr.dual_ctl
    assert tr2.summary()["ext"]["dual_controller_state"] == tr.dual_ctl
    del sd["ext_state"]["dual_ctl"]
    with pytest.raises(NonRetryableError, match="controller state"):
        TV.ExtTrainer(c, "diffusion_nft", pol, RW.MockReward()).load_state_dict(sd)
    tr.guards["refdev"] = [1e-7, float("nan")]
    with pytest.raises(NonRetryableError, match="non-finite"):
        tr.controller_step(4, tr.dual)
    bad = dict(c, train=dict(c["train"], ext={"adaptive_reference": dict(c["train"]["ext"]["adaptive_reference"],
                                                                         param="kl_beta")}))
    with pytest.raises(ValueError, match="diffusion_nft only"):
        TV.ExtTrainer(bad, "ddpo", pol, RW.MockReward())
