"""Matched-regularization checkpoint diagnostic (ext/reg_ckpt_diag.py, PHASE2X_REG_PREREG.md section 6), CPU: fake
policy + mock reward. Five 3-round arms trained through the real ExtTrainer, then the production handler on their
checkpoints (read-only), the missing-target path, the guards, and the committed P2X_REG_smoke YAML end to end
(run_smoke + reg_ckpt_diag.smoke). NOT results."""
import csv

import pytest
import torch
import yaml

import test_ext_train_helpers as H

pytestmark = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")

import common as C  # noqa: E402
import reward as RW  # noqa: E402

ARMS = {"P2X_REG_ddpo_kl_s42": ("ddpo", {}),
        "P2X_REG_ddpo_mse_s42": ("ddpo", {"reference_term": {"form": "velocity_mse", "coefficient": 4.428e-3}}),
        "P2X_REG_ddpo_wmse_s42": ("ddpo", {"reference_term": {"form": "ddpo_weighted_mse", "kl_beta": 0.04}}),
        "P2X_REG_nft_mse_s42": ("diffusion_nft", {}),
        "P2X_REG_nft_wmse_s42": ("diffusion_nft", {"reference_term": {"form": "ddpo_weighted_mse", "grid_mean": 1e-4}})}


def _rd():
    from ext import reg_ckpt_diag as RD
    return RD


@pytest.fixture
def tree(tmp_path_factory, tmp_path, monkeypatch):
    base = tmp_path_factory.getbasetemp() / "ext_train_formal"
    base.mkdir(exist_ok=True)
    return H.formal_tree(base, monkeypatch, tmp_path)


# ---------------------------------------------------------------------------------------------------- design
def test_pair_plan_covers_the_grid_once_per_prompt():
    RD = _rd()
    from ext import reg_match as RM
    plan = RD.pair_plan(4, 50)
    flat = sorted(j for clip in plan for j in clip)
    assert flat == list(range(50)) and all(len(set(c)) == len(c) for c in plan)
    w = RM.config_weights(C.load_config()["train"])
    for method in ("ddpo", "diffusion_nft"):
        co = RD.shape_coefficients(method, w)
        prof = [co["profile"] * w[j] for clip in plan for j in clip]
        assert sum(prof) / len(prof) == pytest.approx(co["constant"], rel=1e-5 if method == "ddpo" else 1e-12)
    assert [RD.band(j, 50) for j in (0, 9, 10, 39, 40, 49)] == [0, 0, 1, 3, 4, 4]
    with pytest.raises(ValueError, match="uniform-grid mean"):
        RD.shape_coefficients("ddpo", w, {"ddpo": {"kl_beta": 0.04, "constant": 4.5e-3}})
    with pytest.raises(ValueError, match="must be equal"):
        RD.shape_coefficients("diffusion_nft", w, {"diffusion_nft": {"grid_mean": 1e-4, "constant": 2e-4}})


def test_code_rule():
    RD = _rd()
    runtime = {"expr4/train.py": "a", "expr4/algorithms/ddpo.py": "b", "expr4/ext/reg_match.py": "c"}
    rule = RD.code_rule(runtime)
    assert rule(dict(runtime)) == []
    assert rule(dict(runtime, **{"expr4/train.py": "z"})) == []                 # orchestration may differ
    assert rule(dict(runtime, **{"expr4/algorithms/ddpo.py": "z"}))              # the update module may not
    assert rule(dict(runtime, **{"expr4/ext/reg_match.py": "z"}))
    assert rule({k: v for k, v in runtime.items() if "reg_match" not in k})     # file set differs
    assert rule({}) and rule(None)


# ---------------------------------------------------------------------------------------------------- handler
def _arms(cfg, pol, monkeypatch, skip=()):
    """Train the five arms (mini config, 3 rounds) and add the run_ext `result` block to their STATUS; the arm YAMLs
    are served from memory with the committed overrides."""
    from ext import run_ext
    from ext import train_variant as TV
    specs = {i: {"id": i, "type": "train_variant", "method": m, "overrides": ov} for i, (m, ov) in ARMS.items()}
    real = run_ext.load_experiment
    monkeypatch.setattr(run_ext, "load_experiment", lambda i: dict(specs[i]) if i in specs else real(i))
    for i, (m, ov) in ARMS.items():
        committed = real(i)
        assert committed["method"] == m and (committed.get("overrides") or {}) == ov
        if i in skip:
            continue
        out = C.path(cfg, "ext", i)
        res = TV.run(cfg, H.exp(i, m, ov), out, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
        assert res["state"] == "PASS", res["failed"]
        status = C.read_json(out / "STATUS.json")
        status["result"] = res["extra"]
        C.write_json(out / "STATUS.json", status)


def _spec(rounds=(2, 3), n_prompts=1):
    RD = _rd()
    spec = {"id": "TEST_REG_DIAG", "type": "reg_ckpt_diag", "targets": list(ARMS), "rounds": list(rounds),
            "n_prompts": n_prompts, "matched": RD.MATCHED, "parity_tolerance": 1e-3}
    spec["expected"] = RD.expected_counts(spec, 3, 50)
    return spec


def test_diag_on_five_cpu_arms(tree, monkeypatch):
    RD = _rd()
    cfg, pol = tree
    _arms(cfg, pol, monkeypatch)
    before = {i: H.snapshot(C.path(cfg, "ext", i, "run")) for i in ARMS}
    out = C.path(cfg, "ext", "TEST_REG_DIAG")
    res = RD.run(cfg, _spec(), out, log=lambda *a: None, policy=pol, reward=RW.MockReward())
    assert res["failed"] == [], res["failed"]
    assert res["counts"] == res["expected"] == {"targets": 5, "checkpoints": 10, "pairs": 500, "manual_steps": 30,
                                                "gradient_parity_checks": 6}
    assert {i: H.snapshot(C.path(cfg, "ext", i, "run")) for i in ARMS} == before      # targets read-only
    body = C.read_json(out / "reg_ckpt_diag.json")
    assert body["failures"] == [] and body["max_adamw_analytic_rel_error"] <= 1e-3
    assert set(body["targets"]) == set(ARMS) and body["bank"]["prompts"]
    own = {"P2X_REG_ddpo_kl_s42": "profile", "P2X_REG_ddpo_mse_s42": "constant", "P2X_REG_ddpo_wmse_s42": "profile",
           "P2X_REG_nft_mse_s42": "constant", "P2X_REG_nft_wmse_s42": "profile"}
    for i, rep in body["targets"].items():
        assert rep["code_differences"] == {}
        for r in ("2", "3"):
            ck = rep["checkpoints"][r]
            assert ck["values"]["own_term_shape"] == own[i]
            assert ck["values"]["kl_value_parity_rel_error"] <= 1e-3
            assert ("gradient_parity" in ck) == (rep["method"] == "ddpo")
            if rep["method"] == "ddpo":
                assert ck["gradient_parity"]["rel_error"] <= 1e-3
            assert len(ck["prompts"]) == 1 and len(ck["bands"]) == 5
            for s in ("constant", "profile"):
                assert ck["pooled"][s]["norm"] > 0
                st = ck["prompts"][0]["adamw_steps"][s]
                assert st["adamw"]["analytic_rel_error"] <= 1e-3 and st["rel_change_vs_zero"] >= 0
            assert sum(b[f"{k}_share"] for b in ck["bands"] for k in ("profile",)) == pytest.approx(1.0, rel=1e-4)
    with open(out / "reg_ckpt_pairs.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 500
    w = body["grid_weights"]
    for i in ARMS:
        for r in ("2", "3"):
            js = sorted(int(x["j"]) for x in rows if x["target"] == i and x["round"] == r)
            assert js == list(range(50))                                # the whole grid once per prompt
            assert sum(w[j] for j in js) / 50 == pytest.approx(sum(w) / 50, rel=1e-12)
    st = C.read_json(C.path(cfg, "ext", "P2X_REG_ddpo_kl_s42", "STATUS.json"))
    assert st["state"] == "PASS"


def test_diag_records_unavailable_target_and_runs_the_rest(tree, monkeypatch):
    RD = _rd()
    cfg, pol = tree
    _arms(cfg, pol, monkeypatch, skip=("P2X_REG_nft_wmse_s42",))
    out = C.path(cfg, "ext", "TEST_REG_DIAG")
    res = RD.run(cfg, _spec(rounds=(3,)), out, log=lambda *a: None, policy=pol, reward=RW.MockReward())
    assert "target_unavailable" in res["failed"]
    assert res["counts"]["targets"] == 4 and res["counts"] != res["expected"]
    body = C.read_json(out / "reg_ckpt_diag.json")
    assert [u["id"] for u in body["unavailable"]] == ["P2X_REG_nft_wmse_s42"]
    assert len(body["targets"]) == 4 and (out / "reg_ckpt_pairs.csv").is_file()


def test_diag_guards(tree, monkeypatch):
    RD = _rd()
    cfg, pol = tree
    with pytest.raises(ValueError, match="M3 scorer"):
        RD.run(dict(cfg, ext_run={"mock_rm": True, "limit_prompts": None, "limit_rounds": None}), _spec(),
               C.path(cfg, "ext", "X"), policy=pol, reward=RW.MockReward())
    with pytest.raises(ValueError, match="pre-registered"):
        RD.run(cfg, dict(_spec(), matched={"ddpo": {"kl_beta": 0.04, "constant": 4.4e-3},
                                            "diffusion_nft": {"grid_mean": 1e-4, "constant": 1e-4}}),
               C.path(cfg, "ext", "X"), policy=pol, reward=RW.MockReward())
    with pytest.raises(ValueError, match="parity_tolerance"):
        RD.run(cfg, dict(_spec(), parity_tolerance=2e-3), C.path(cfg, "ext", "X"), policy=pol, reward=RW.MockReward())
    with pytest.raises(ValueError, match="differs from the design"):
        RD.run(cfg, dict(_spec(), expected={"targets": 5}), C.path(cfg, "ext", "X"), policy=pol, reward=RW.MockReward())
    with pytest.raises(ValueError, match="round 0"):
        RD.run(cfg, _spec(rounds=(0, 3)), C.path(cfg, "ext", "X"), policy=pol, reward=RW.MockReward())


# ---------------------------------------------------------------------------------------------------- smoke YAML
def test_p2x_reg_smoke_yaml_runs_on_cpu(tree):
    from ext import train_variant as TV
    cfg, pol = tree
    exp = yaml.safe_load((TV.HERE / "experiments" / "P2X_REG_smoke.yaml").read_text(encoding="utf-8"))
    out = C.root(cfg) / "ext" / "P2X_REG_smoke"
    before = H.snapshot(C.root(cfg) / "runs")
    res = TV.run(cfg, exp, out, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert res["state"] == "PASS", res["failed"]
    assert res["counts"] == res["expected"] and res["failed"] == []
    checks = res["extra"]["checks"]
    names = [v["name"] for v in exp["variants"]]
    for n in names:
        assert checks[f"{n}_resume_restores_state"] and checks[f"{n}_run_verified"] and checks[f"{n}_counts"]
    for n in ("ddpo_mse", "ddpo_wmse", "nft_wmse"):
        assert checks[f"{n}_reg_columns_consistent"]
    assert checks["ddpo_wmse_reg_equiv_kl_parity"] and checks["reg_ckpt_diag_pass"]
    assert res["counts"]["reg_ckpt_diag"] == {"targets": 5, "checkpoints": 5, "pairs": 250, "manual_steps": 15,
                                              "gradient_parity_checks": 3}
    assert (out / "reg_ckpt_diag" / "reg_ckpt_diag.json").is_file()
    assert H.snapshot(C.root(cfg) / "runs") == before
    st = torch.load(out / "ddpo_mse" / "run" / "checkpoints" / "round_003" / "state.pt", map_location="cpu",
                    weights_only=False)
    assert any(k.endswith("reg_match.py") for k in st["code_sha256"])
