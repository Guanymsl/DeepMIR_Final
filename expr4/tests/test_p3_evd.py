"""Phase 3 EVD: model spec p3:<ID>:<pick> (ext/gen.resolve_p3) and ext/experiments/P3D_EVD_s42.yaml. The u50 EMA / raw
LoRA of a Phase 3 arm is loaded by the Phase 3 test loader (ext/p3_eval) and generated on D100 by the unchanged gen_eval
path. CPU, fake policy, synthetic P3 run folders (state.pt / META / WEIGHTS / lora_*.pt / STATUS). NOT results."""
import copy
import inspect
import re
from pathlib import Path

import pytest
import torch
import yaml

import trainer_fakes as F

import common as C

READY = F.setup()
needs_gcca = pytest.mark.skipif(not READY, reason="GCCA code (gcca_experiment) not found")

import train as T  # noqa: E402
from ext import gen as G  # noqa: E402
from ext import run_ext as R  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "ext" / "experiments"
ITEM = "P3D_EVD_s42"
MODELS = [f"p3:P3_{a}_S3:{p}" for a in ("R0", "R1", "R2") for p in ("ema_u50", "raw_u50")]
X01_BASE = "X01_cfg_1v7:main|base|cfg1|s50"
BARRIER = ["P3X_TEST_R0_s44", "P3X_TEST_R1_s44", "P3X_TEST_R2_s44"]
FORBIDDEN = ("bach" + "elor1", "icc" + "id")              # cluster account / host names (spelled split on purpose)
CAL = {"stats": {"m3": {"mean": 0.0, "std": 1.0}, "ce": {"mean": 5.0, "std": 0.5}, "pq": {"mean": 6.0, "std": 0.5},
                 "ab_raw": {"mean": 0.0, "std": 1.0}}, "n": 200, "problems": []}


def _optional_code_201b0d4(exp):
    """run_ext.optional_code before the p3 model spec (201b0d4): only train_variant reference_term adds a file."""
    if not exp or exp.get("type") != "train_variant":
        return []
    keys = set(exp.get("overrides") or {})
    for v in exp.get("variants") or []:
        keys |= set(v.get("overrides") or {})
    return ["ext/reg_match.py"] if "reference_term" in keys else []


@pytest.fixture(scope="module")
def pol_cfg(tmp_path_factory):
    import test_ext_infer_fakes as X
    root = tmp_path_factory.mktemp("p3evd_pol")
    cfg = C.load_config(root=root)
    cfg["ext_run"] = {"mock_rm": True, "limit_prompts": None, "limit_rounds": None, "limited": False}
    return cfg, X.cfg_policy(cfg)


def _tree(cfg0, pol, root: Path, items=("P3_R0_S3",), scale=0.05) -> dict:
    """Synthetic accepted P3 run folder(s) at u50, written the way P3Trainer writes them, under the real stage-S3 YAMLs
    (arm / seed / calibration path) with the real resolved training fingerprint."""
    from ext import p3_eval as PE
    from ext import p3_math as M
    from ext import p3_reward as PR
    from ext import train_variant as TV
    cfg = C.with_root(cfg0, root)
    F.write_data(root, n_train=200)                                  # 50 updates x 4 prompts
    C.write_json(root / "ext" / "P3_CAL" / "calibration.json", CAL)
    base = TV.formal_base(cfg)
    lc = cfg["train"]["lora"]
    for n, item in enumerate(items):
        exp = R.load_experiment(item)
        cal = PR.load_calibration(root / exp["calibration"], exp.get("calibration_sha256"))
        arm, arm_run, fp = PE._arm_setup(base, exp, cal)
        r = int(M.STAGES["S3"])
        d = arm_run / "checkpoints" / T.ckpt_name(r)
        d.mkdir(parents=True, exist_ok=True)
        g = torch.Generator().manual_seed(100 + n)
        raw = {k: (torch.randn(v.shape, generator=g) * scale if "lora_B" in k else v.clone())
               for k, v in pol.reference_state.items()}
        ema = {k: (0.5 * v if "lora_B" in k else v.clone()) for k, v in raw.items()}
        torch.save({"format": T.FORMAT, "method": "diffusion_nft", "round": r, "lora": raw, "fingerprint": fp,
                    "reference_sha256": pol.lora_sha256(pol.reference_state)}, d / "state.pt")
        sha = C.sha256_file(d / "state.pt")
        C.write_json(d / "META.json", {"round": r, "method": "diffusion_nft", "state_sha256": sha, "fingerprint": fp})
        w = {"round": r, "arm": arm, "lora_scale": float(lc["alpha"]) / float(lc["r"])}
        for tag, st in (("raw", raw), ("ema", ema)):
            torch.save(st, d / f"lora_{tag}.pt")
            w[f"lora_{tag}_sha256"] = C.sha256_file(d / f"lora_{tag}.pt")
            w[f"lora_{tag}_state_sha256"] = pol.lora_sha256(st)
        C.write_json(d / "WEIGHTS.json", w)
        C.write_json(arm_run / "STATUS.json", {"state": "PASS", "rounds_done": r, "fingerprint": fp,
                                                "checkpoints": {T.ckpt_name(r): sha}})
        C.write_json(root / "ext" / item / "STATUS.json", {"state": "PASS"})
    return cfg


def _ck(cfg, run="P3_R0_run"):
    return C.root(cfg) / "ext" / run / "run" / "checkpoints" / "round_050"


# ---------------------------------------------------------------------------------------------------- spec
def test_spec_parses_and_does_not_overlap_the_existing_specs():
    assert G.P3_SPEC.match("p3:P3_R0_S3:ema_u50").groups() == ("P3_R0_S3", "ema_u50")
    assert G.P3_SPEC.match("p3:P3X_R1_s43_S3:raw_u50").groups() == ("P3X_R1_s43_S3", "raw_u50")
    assert G.P3_PICKS == {"ema_u50": "ema", "raw_u50": "raw"}
    for bad in ("p3:P3_R0_S3:valsel", "p3:P3_R0_S3:ema_u25", "p3:P3_R0_S3", "p3::ema_u50", "P3:P3_R0_S3:ema_u50",
                "p3:P3_R0_S3:ema_u50:x", "p3:P3 R0:ema_u50"):
        assert not G.P3_SPEC.match(bad), bad
        with pytest.raises(ValueError, match="unknown model spec"):
            G.resolve_model({}, bad)
    for old in ("base", "ddpo_u200", "nft_r050", "ext:T01:r010", "rep:R01_nft_rep5070:nft_u200"):
        assert not G.P3_SPEC.match(old)
    for m in MODELS:
        assert not (G.SPEC.match(m) or G.EXT_SPEC.match(m) or G.REP_SPEC.match(m))
    assert G.clip_rel(MODELS[0], "p0", 0, 1.0, 50) == "audio/p3_P3_R0_S3_ema_u50/cfg1_s50/p0_k0.wav"


@needs_gcca
def test_resolve_p3_goes_through_the_phase3_loader(tmp_path, pol_cfg, monkeypatch):
    from ext import p3_eval as PE
    cfg0, pol = pol_cfg
    cfg = _tree(cfg0, pol, tmp_path, items=("P3_R0_S3", "P3X_R0_s43_S3"))
    calls = []
    real = PE.checkpoint_weights

    def spy(arm_run, r, tag, fp):
        calls.append((C.rel(cfg, arm_run), r, tag))
        return real(arm_run, r, tag, fp)
    monkeypatch.setattr(PE, "checkpoint_weights", spy)
    w = C.read_json(_ck(cfg) / "WEIGHTS.json")
    for pick, tag in (("ema_u50", "ema"), ("raw_u50", "raw")):
        m = G.resolve_model(cfg, f"p3:P3_R0_S3:{pick}", pol)
        disk = torch.load(_ck(cfg) / f"lora_{tag}.pt", weights_only=False)
        assert m["kind"] == "p3" and m["method"] == "diffusion_nft" and m["round"] == 50 and m["arm"] == "R0"
        assert m["state_sha256"] == w[f"lora_{tag}_sha256"] and (m["lora_r"], m["lora_alpha"]) == (8, 8)
        assert m["label"] == f"ext/P3_R0_run/run/checkpoints/round_050/lora_{tag}.pt"
        assert set(m["state"]) == set(disk) and all(torch.equal(m["state"][k], disk[k]) for k in disk)
        nopol = G.resolve_model(cfg, f"p3:P3_R0_S3:{pick}")
        assert "state" not in nopol and nopol["state_sha256"] == m["state_sha256"]
    assert calls == [("ext/P3_R0_run/run", 50, t) for t in ("ema", "ema", "raw", "raw")]      # with / without policy
    s43 = G.resolve_model(cfg, "p3:P3X_R0_s43_S3:ema_u50", pol)                 # A4 seed run: its own run folder
    assert s43["label"].startswith("ext/P3_R0_s43_run/run/checkpoints/round_050/")
    assert calls[-1] == ("ext/P3_R0_s43_run/run", 50, "ema")


TAMPER = ["lora_sha", "state_pt", "status_record", "run_status", "item_status", "stop", "meta_fingerprint",
          "weights_state_record", "not_s3", "no_item"]


@needs_gcca
@pytest.mark.parametrize("how", TAMPER)
def test_tampered_or_unaccepted_run_refuses(tmp_path, pol_cfg, how):
    cfg0, pol = pol_cfg
    cfg = _tree(cfg0, pol, tmp_path)
    d, rd = _ck(cfg), _ck(cfg).parents[1]
    spec, exc, msg = "p3:P3_R0_S3:ema_u50", RuntimeError, None
    if how == "lora_sha":                                     # weights file changed after WEIGHTS.json was written
        st = torch.load(d / "lora_ema.pt", weights_only=False)
        torch.save({k: v + 1e-3 for k, v in st.items()}, d / "lora_ema.pt")
        msg = "sha256 differs from WEIGHTS.json"
    elif how == "state_pt":
        with open(d / "state.pt", "ab") as f:
            f.write(b"x")
        msg = "incomplete"
    elif how == "status_record":
        st = C.read_json(rd / "STATUS.json")
        st["checkpoints"]["round_050"] = "0" * 64
        C.write_json(rd / "STATUS.json", st)
        msg = "records"
    elif how == "run_status":
        C.write_json(rd / "STATUS.json", dict(C.read_json(rd / "STATUS.json"), state="RUNNING"))
        msg = "not PASS"
    elif how == "item_status":
        C.write_json(C.root(cfg) / "ext" / "P3_R0_S3" / "STATUS.json", {"state": "FAIL"})
        msg = "P3_R0_S3/STATUS.json is 'FAIL'"
    elif how == "stop":
        C.write_json(rd / "P3_STOP.json", {"reason": "test"})
        msg = "stopped"
    elif how == "meta_fingerprint":                           # trained under another config
        C.write_json(d / "META.json", dict(C.read_json(d / "META.json"), fingerprint="f" * 64))
        msg = "fingerprint differs"
    elif how == "weights_state_record":
        C.write_json(d / "WEIGHTS.json", dict(C.read_json(d / "WEIGHTS.json"), lora_ema_state_sha256="0" * 64))
        msg = "state record"
    elif how == "not_s3":
        spec, exc, msg = "p3:P3_R0_S2:ema_u50", ValueError, "stage-S3"
    elif how == "no_item":
        spec, exc = "p3:P3_R9_S3:ema_u50", FileNotFoundError
    with pytest.raises(exc, match=msg):
        G.resolve_model(cfg, spec, pol)


@needs_gcca
def test_mismatched_alpha_refuses_even_with_the_same_layout(tmp_path, pol_cfg, monkeypatch):
    cfg0, pol = pol_cfg
    cfg = _tree(cfg0, pol, tmp_path)
    st = torch.load(_ck(cfg) / "lora_ema.pt", weights_only=False)
    mine = pol.capture()
    assert set(st) == set(mine) and all(st[k].shape == mine[k].shape for k in mine)      # the layout matches
    G.resolve_model(cfg, "p3:P3_R0_S3:ema_u50", pol)                                    # accepted as built
    with monkeypatch.context() as mp:                         # policy built with another alpha (scaling 2 instead of 1)
        mp.setattr(pol, "lora_cfg", dict(pol.lora_cfg, alpha=16))
        with pytest.raises(RuntimeError, match="policy LoRA r / alpha 8 / 16"):
            G.resolve_model(cfg, "p3:P3_R0_S3:ema_u50", pol)
    with monkeypatch.context() as mp:                         # live PEFT modules scaled differently
        mp.setattr(pol, "lora_live_summary", lambda: {"adapters": [("default", 8, 16.0, 2.0)]}, raising=False)
        with pytest.raises(RuntimeError, match="live adapter"):
            G.resolve_model(cfg, "p3:P3_R0_S3:ema_u50", pol)
    cfg16 = copy.deepcopy(cfg)                                # gen_eval config with alpha 16
    cfg16["train"]["lora"]["alpha"] = 16
    with pytest.raises(RuntimeError):
        G.resolve_model(cfg16, "p3:P3_R0_S3:ema_u50", pol)
    w = C.read_json(_ck(cfg) / "WEIGHTS.json")                # checkpoint recorded under alpha / r = 2
    C.write_json(_ck(cfg) / "WEIGHTS.json", dict(w, lora_scale=2.0))
    with pytest.raises(RuntimeError, match="lora_scale"):
        G.resolve_model(cfg, "p3:P3_R0_S3:ema_u50", pol)
    with pytest.raises(RuntimeError, match="lora_scale"):                                # also without a policy
        G.resolve_model(cfg, "p3:P3_R0_S3:ema_u50")


# ---------------------------------------------------------------------------------------------------- seeds
def test_gen_eval_seed_function_takes_no_model():
    from ext import p3_eval as PE
    assert list(inspect.signature(G.gen_seed).parameters) == ["prompt_id", "k"]
    for pid in ("p0", "t_test_000", "dev_123"):
        assert G.gen_seed(pid, 0) == C.seed_for("expr4x_gen", pid, "0") == PE.SEED_RULES["evd_k0"](pid)


@needs_gcca
def test_seeds_are_independent_of_the_model_spec(tmp_path, pol_cfg, monkeypatch):
    """gen_set (the gen_eval generator) draws the same per-prompt seed for base and both p3 picks: the seeds of the
    X01_cfg_1v7 Base EVD (seed_for("expr4x_gen", prompt_id, k)); clips differ only through the LoRA."""
    import numpy as np
    from ext import score as S
    cfg0, pol = pol_cfg
    cfg = _tree(cfg0, pol, tmp_path)
    seen = []
    real = G.gen_seed

    def spy(*a, **k):
        seen.append((a, k))
        return real(*a, **k)
    monkeypatch.setattr(G, "gen_seed", spy)
    models = ["base", "p3:P3_R0_S3:ema_u50", "p3:P3_R0_S3:raw_u50"]
    items = [{"model": m, "prompt_id": p, "caption": f"calm piano {p}", "k": 0, "cfg_scale": 1.0, "steps": 50,
              "block": "p3evd"} for m in models for p in ("p0", "p1")]
    rows = C.read_csv(G.gen_set(cfg, items, tmp_path / "ext" / "XP3", policy=pol, log=lambda *_: None))
    assert len(rows) == 6 and all(len(a) == 2 and not k for a, k in seen)          # (prompt_id, k) only
    by = {}
    for r in rows:
        by.setdefault(r["prompt_id"], set()).add(int(r["seed"]))
    assert by == {p: {C.seed_for("expr4x_gen", p, "0")} for p in ("p0", "p1")}
    w = C.read_json(_ck(cfg) / "WEIGHTS.json")
    for r in rows:
        assert G.dit_ok(r)
        if r["model"].startswith("p3:"):
            tag = G.P3_PICKS[r["model"].split(":")[2]]
            assert r["checkpoint_sha256"] == w[f"lora_{tag}_sha256"]
            assert r["path"] == "ext/XP3/" + G.clip_rel(r["model"], r["prompt_id"], 0, 1.0, 50)
    wav = {(r["model"], r["prompt_id"]): S.load_wave(tmp_path / r["path"])[0] for r in rows}
    assert np.abs(wav[("base", "p0")] - wav[(models[1], "p0")]).max() > 0
    assert np.abs(wav[(models[1], "p0")] - wav[(models[2], "p0")]).max() > 0


# ---------------------------------------------------------------------------------------------------- YAML
def test_p3d_evd_yaml_resolves_and_validates(tmp_path):
    e = R.load_experiment(ITEM)
    assert e["type"] == "gen_eval" and R.handler(e["type"]).__name__ == "gen_eval"
    cfg, exp = R.resolve(ITEM, root=str(tmp_path))
    assert C.train_fingerprint(cfg) == C.train_fingerprint(C.load_config(root=tmp_path))
    assert R.design_count(exp, 100) == 600 == exp["expected"]["clips"] and exp["dev_n"] == 100
    [g] = exp["grid"]
    assert g["models"] == MODELS and g["cfg_scale"] == [1] and g["steps"] == [50] and g["k"] == [0]
    for m in g["models"]:
        item, _ = G.P3_SPEC.match(m).groups()
        s = R.load_experiment(item)
        assert s["type"] == "p3_train" and s["stage"] == "S3" and int(s.get("seed", 42)) == 42
    assert exp["gpu_contains"] == "5090" and exp["checks"] == {"dit_calls": True}
    p2 = R.load_experiment("P2_WS2_rep_evd")
    assert exp["score"] == p2["score"] and exp["score"]["embeddings"] is True          # the Phase 2 evd metrics
    x01 = R.load_experiment("X01_cfg_1v7")                     # the 5090 Base EVD these clips pair with
    assert x01["gpu_contains"] == "5090" and x01["dev_n"] == 100 and "base" in x01["grid"][0]["models"]
    assert 1 in x01["grid"][0]["cfg_scale"] and 50 in x01["grid"][0]["steps"] and 0 in x01["grid"][0]["k"]
    for i in ("P2_WS2_rep_evd", "X09_rep_evd"):                # no same-run Base in the Phase 2 evd items: none here
        assert all("base" not in gg["models"] for gg in R.load_experiment(i)["grid"])
    assert "base" not in g["models"]
    keys = {f"p3evd|{m}|cfg1|s50" for m in MODELS}
    assert len(exp["compare"]) == 9
    for a, b in exp["compare"]:
        assert a in keys and (b in keys or b == X01_BASE)
    c = exp["controller"]
    assert c == {"lane": 0, "priority": 900, "minutes": 60, "mem_gb": 40, "cpus": 8,
                 "after": ["X01_cfg_1v7", "P3_TEST_R0", "P3_TEST_R1", "P3_TEST_R2"], "after_ended": BARRIER}
    assert all(isinstance(c[k], int) and not isinstance(c[k], bool) for k in ("lane", "priority", "minutes", "mem_gb", "cpus"))
    assert c["minutes"] == 3 * exp["minutes_estimate"] and 10 <= c["minutes"] <= 600 and c["mem_gb"] <= 100
    allids = {p.stem for p in EXP.glob("*.yaml")}
    assert all(d in allids for d in c["after"] + c["after_ended"])
    lane0 = [x["controller"]["priority"] for x in (yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                                                   for p in EXP.glob("*.yaml") if p.stem != ITEM and "_RPC_" not in p.stem   # not wave 33e and S6, planned after this item had ended
                                                   and not re.fullmatch(r"P2_Q4_high_weak_s4[567]_u200", p.stem))
             if isinstance(x.get("controller"), dict) and x["controller"].get("lane") == 0
             and "priority" in x["controller"]]
    assert lane0 and max(lane0) < c["priority"]                # lowest lane-0 priority: runs only when nothing else is ready
    order = __import__("json").loads((EXP / "ORDER.json").read_text(encoding="utf-8"))
    others = (allids - {ITEM}) | {x["exp_prefix"] for x in order["items"]}
    assert not [o for o in others if o.startswith(ITEM) or ITEM.startswith(o)]          # prefix-unambiguous
    assert len(ITEM) <= 48 and re.fullmatch(r"[A-Za-z0-9_]+", ITEM) and not re.search(r"_r[2-9]$", ITEM)
    assert not ITEM.startswith(("P3_", "P3X_", "P3E_"))       # outside the frozen Phase 3 / A4 / P3E YAML sets
    txt = (EXP / f"{ITEM}.yaml").read_text(encoding="utf-8")
    assert not any(w in txt.lower() for w in FORBIDDEN) and "/shared/" not in txt and "/home/" not in txt
    assert not re.search(r"/scratch/|/mnt/|/data/|[A-Za-z]:\\\\|youtube|ytid", txt, re.I)


def test_code_lists_existing_items_unchanged():
    e = R.load_experiment(ITEM)
    assert R.p3_gen_models(e) == MODELS
    assert R.optional_code(e) == R.P3_GEN_CODE == R.TRAINER_CODE["p3_test"]          # the Phase 3 test items' list
    assert all((R.EXT.parent / f).is_file() for f in R.P3_GEN_CODE)
    assert R.code_sha256("gen_eval", R.optional_code(e)) != R.code_sha256("gen_eval")
    n = 0
    for p in sorted(EXP.glob("*.yaml")):
        if p.stem in (ITEM, "P3EL_R1_s42_u200", "P3EL_R0_s42_u200", "P3EL_R2_s42_u200"):   # p3e: items of waves 27a /
            continue                                       # 27b: tests/test_w27a_v1c.py, test_w27b_v1e.py (stale since 27b)
        if p.read_text(encoding="utf-8").startswith(("# wave 28", "# wave 29", "# wave 32")):   # their code lists:
            continue                                       # tests/test_w28_sft.py, test_w29_pilots.py, test_w32_supplement.py
        if p.stem.startswith("SHUF_NFT_"):                 # wave 31: tests/test_reward_shuffle.py
            continue
        if p.stem.startswith("RD_"):                       # RD1 trainings: tests/test_rd1_trainer.py
            continue
        if p.stem.startswith("FLIP_NFT_"):                 # F2: tests/test_f12_items.py
            continue
        if p.stem in ("W33_E2B_M0_s42", "W33_E2B_M0_s43", "W33_E2B_M0_s44"):   # wave 33b trainings: tests/test_reward_head.py
            continue                                       # (code list = the control's plus the two reward-head files)
        x = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        assert R.p3_gen_models(x) == [] and R.optional_code(x) == _optional_code_201b0d4(x), p.stem
        n += x.get("type") == "gen_eval"
    assert n >= 10                                            # the existing gen_eval items were all checked


# ---------------------------------------------------------------------------------------------------- old specs
@needs_gcca
def test_existing_specs_resolve_without_the_p3_path(tmp_path, pol_cfg, monkeypatch):
    import test_ext_infer_fakes as X
    cfg0, pol = pol_cfg
    cfg = C.with_root(cfg0, tmp_path)

    def boom(*a, **k):
        raise AssertionError("an existing spec reached resolve_p3")
    monkeypatch.setattr(G, "resolve_p3", boom)
    X.fake_checkpoint(cfg, pol, "ddpo", 50)
    X.fake_checkpoint(cfg, pol, "variant", 10, run_dir=C.path(cfg, "ext", "T99", "run"))
    X.fake_checkpoint(cfg, pol, "diffusion_nft", 200, run_dir=C.path(cfg, "ext", "R01_nft_rep5070", "runs", "diffusion_nft"))
    keys = {"spec", "kind", "method", "round", "dir", "state_sha256", "label", "state"}
    b = G.resolve_model(cfg, "base", pol)
    assert b["kind"] == "base" and b["method"] is None and "state" in b
    for spec, kind, method, r in (("ddpo_u050", "formal", "ddpo", 50), ("ext:T99:r010", "ext", None, 10),
                                  ("rep:R01_nft_rep5070:nft_u200", "replicate", "diffusion_nft", 200)):
        m = G.resolve_model(cfg, spec, pol)
        assert set(m) == keys and (m["kind"], m["method"], m["round"]) == (kind, method, r), spec
    with pytest.raises(RuntimeError):
        G.resolve_model(cfg, "nft_u200")
