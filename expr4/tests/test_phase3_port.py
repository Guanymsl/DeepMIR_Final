"""Phase 3 port of the teammate multi-prompt / batch_std / EMA code into ext/train_variant.py (review fixes F2-F4) and the
Phase 3 YAMLs. Every pre-port train_variant YAML must resolve exactly as before. CPU, no model. NOT results."""
import json
from pathlib import Path

import pytest
import torch
import yaml

import trainer_fakes as F

import common as C

READY = F.setup()
HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "ext" / "experiments"
FORBIDDEN = ("bach" + "elor1", "icc" + "id")              # cluster account / host names (spelled split on purpose)


def _cal():
    st = {"m3": {"mean": 0.4, "std": 0.2}, "ce": {"mean": 5.5, "std": 1.0}, "pq": {"mean": 6.5, "std": 0.8},
          "ab_raw": {"mean": 0.0, "std": 0.9}}
    return {"stats": st, "n": 200, "_sha256": "CALTEST", "problems": []}


def test_pre_port_yamls_resolve_exactly_as_before(tmp_path):
    from ext import train_variant as TV
    gold = json.loads((HERE / "data" / "p3_port_train_variant_resolution.json").read_text(encoding="utf-8"))["entries"]
    full = C.load_config(root=tmp_path)
    got = {"formal": {"train_fingerprint": C.train_fingerprint(full)}}
    for p in sorted(EXP.glob("*.yaml")):
        e = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if e.get("type") != "train_variant":
            continue
        vs = [(p.stem, e)] if not e.get("variants") else [(f"{p.stem}/{v.get('name')}", v) for v in e["variants"]]
        for key, v in vs:
            if key not in gold:
                continue
            r = TV.apply_overrides(full, TV._method(v), v.get("overrides") or {}, n_train=200)
            import hashlib
            got[key] = {"train_fingerprint": C.train_fingerprint(r), "expected": TV.expected_counts(r),
                        "train_sha256": hashlib.sha256(C.canonical(r["train"])).hexdigest()}
    assert len(gold) == 146 and set(got) == set(gold)
    for k in gold:
        assert json.loads(json.dumps(got[k])) == gold[k], k


def test_phase3_overrides_resolve(tmp_path):
    from ext import p3_train as P3
    from ext import train_variant as TV
    full = C.load_config(root=tmp_path)
    t = P3.resolve_train(full, "R1", _cal(), n_train=200)
    tc = t["train"]
    assert tc["prompts_per_round"] == 4 and tc["group_size"] == 4 and tc["train_timesteps_per_sample"] == 4
    assert tc["rounds"] == 50 and tc["checkpoint_rounds"] == [0, 5, 10, 20, 25, 30, 40, 50]
    assert tc["methods"]["diffusion_nft"]["learning_rate"] == 4e-5 and tc["diffusion_nft"]["reference_coefficient"] == 1.0
    assert tc["diffusion_nft"]["beta"] == 1.0 and tc["acestep"]["steps"] == 50 and tc["acestep"]["guidance"] == 1.0
    assert tc["lora"] == full["train"]["lora"] and tc["optimizer"] == full["train"]["optimizer"]
    assert tc["advantage"] == full["train"]["advantage"]                      # clip 5 unchanged
    x = tc["ext"]
    assert x["advantage"] == {"name": "batch_std", "mode": "raw", "floor": 1e-6}
    assert x["ema"] == {"decay": 0.99, "use_for_eval": True, "warmup": False} and x["zero_signal"] == "skip"
    assert x["p3"]["arm"] == "R1" and x["p3"]["calibration"]["sha256"] == "CALTEST"
    fps = {a: C.train_fingerprint(P3.resolve_train(full, a, _cal(), n_train=200)) for a in ("R0", "R1", "R2")}
    assert len(set(fps.values())) == 3                                        # only the arm differs ...
    strip = lambda c: {**c["train"], "ext": {k: v for k, v in c["train"]["ext"].items() if k != "p3"}}  # noqa: E731
    assert strip(P3.resolve_train(full, "R0", _cal(), 200)) == strip(P3.resolve_train(full, "R2", _cal(), 200))
    e = TV.expected_counts(t)
    assert e["generated_samples"] == 800 and e["optimizer_steps"] == TV.REALISED     # zero-signal skips realised
    assert P3.expected_counts(50) ["backward_calls"] == 50 * 64 and P3.expected_counts(25)["rollouts"] == 400


def test_port_refusals_f3_f4(tmp_path):
    from ext import train_variant as TV
    full = C.load_config(root=tmp_path)
    for bad in ({"backend": "acestep_v1", "prompts_per_round": 4}, {"backend": "acestep_v1", "ema": {"decay": .99}},
                {"backend": "acestep_v1", "advantage": "batch_std"}):
        with pytest.raises(ValueError, match="acestep_v1"):
            TV.apply_overrides(full, "diffusion_nft", bad, n_train=200)
    with pytest.raises(ValueError, match="diffusion_nft only"):
        TV.apply_overrides(full, "ddpo", {"prompts_per_round": 4, "rounds": 50}, n_train=200)
    with pytest.raises(ValueError, match="batch path"):
        TV.apply_overrides(full, "diffusion_nft", {"zero_signal": "skip"}, n_train=200)
    with pytest.raises(ValueError, match="need advantage: batch_std"):
        TV.apply_overrides(full, "diffusion_nft", {"batch_std_floor": 1e-6}, n_train=200)
    with pytest.raises(ValueError, match="prompt_order: repeat"):
        TV.apply_overrides(full, "diffusion_nft", {"prompts_per_round": 4, "rounds": 51}, n_train=200)
    with pytest.raises(ValueError, match="ema"):
        TV.apply_overrides(full, "diffusion_nft", {"ema": {"decay": 1.0}}, n_train=200)
    out = TV.apply_overrides(full, "diffusion_nft", {"prompts_per_round": 1, "ema": False}, n_train=200)
    assert out["train"] == full["train"]                                      # no-op values stay formal


def test_f2_policy_config_guard():
    from ext import train_variant as TV

    class P:
        K, ts, lora_cfg = 50, None, {"r": 8, "alpha": 8, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}
        lora_params = [torch.zeros(2, dtype=torch.float32)]
    cfg = C.load_config()
    assert TV.policy_config_problems(P(), cfg) == []
    p = P()
    p.lora_cfg = dict(P.lora_cfg, r=16)
    assert any("LoRA r" in x for x in TV.policy_config_problems(p, cfg))
    p = P()
    p.K = 30
    assert any("steps" in x for x in TV.policy_config_problems(p, cfg))
    p = P()
    p.lora_params = [torch.zeros(2, dtype=torch.bfloat16)]
    assert any("fp32" in x for x in TV.policy_config_problems(p, cfg))


def test_phase3_yamls(tmp_path):
    from ext import run_ext as R
    ids = sorted(p.stem for p in EXP.glob("P3_*.yaml"))
    assert len(ids) == 26                                                             # 23 (A2) + 3 RAWEMA_S1 (A3)
    for i in ids:
        e = R.load_experiment(i)
        c = e["controller"]
        want = {"P3_CAL": 80, "P3_VALREF": 81, "P3_TEST_STATS": 83}.get(i, 82 if i.startswith("P3_RAWEMA") else 117)
        assert c["priority"] == want and c["lane"] == (0 if want == 117 else 1)          # deploy table (prereg A2)
        assert c["minutes"] >= e["minutes_estimate"] and isinstance(c.get("after"), list)
        txt = (EXP / f"{i}.yaml").read_text(encoding="utf-8")
        assert not any(w in txt.lower() for w in FORBIDDEN)                       # public-repo rule
    for arm in ("R0", "R1", "R2"):
        s1, s2, s3 = (R.load_experiment(f"P3_{arm}_{s}") for s in ("S1", "S2", "S3"))
        assert {s1["controller"]["lane"], s2["controller"]["lane"], s3["controller"]["lane"]} == {0}
        assert s1["controller"]["after"] == ["P3_CAL", "P3_VALREF"]
        assert s1["controller"]["after_ended"] == ["P2_LR_ddpo_lr4e5_s42"]               # prereg A2.1 lane-0 order
        assert s2["controller"]["after"] == [] and s3["controller"]["after"] == []      # a stopped arm never blocks
        assert s2["controller"]["after_ended"] == ["P3_R0_S1", "P3_R1_S1", "P3_R2_S1"]
        assert s3["controller"]["after_ended"] == ["P3_R0_S2", "P3_R1_S2", "P3_R2_S2"]
        for s in ("S1", "S2", "S3"):
            assert R.load_experiment(f"P3_RAWEMA_{arm}_{s}")["controller"] == dict(
                R.load_experiment(f"P3_RAWEMA_{arm}_{s}")["controller"], lane=1, after=[f"P3_{arm}_{s}"])
        t = R.load_experiment(f"P3_TEST_{arm}")
        assert t["controller"]["lane"] == 0 and set(t["controller"]["after_ended"]) >= {"P3_R0_S3", "P3_R1_S3", "P3_R2_S3"}
    assert R.load_experiment("P3_CAL")["controller"]["lane"] == 1
    assert R.load_experiment("P3_TEST_B0")["controller"]["after_ended"] == ["P3_R0_S3", "P3_R1_S3", "P3_R2_S3"]
    for i in ids:                                                               # handlers import and key sets hold
        e = R.load_experiment(i)
        R.handler(e["type"])


def test_phase3_ids_are_prefix_unambiguous():
    """The controller matches items by id prefix: no P3 id may be a prefix of another id (or the reverse)."""
    ids = sorted(p.stem for p in EXP.glob("*.yaml"))
    p3 = [i for i in ids if i.startswith("P3_")]
    assert [(a, b) for a in p3 for b in ids if a != b and (b.startswith(a) or a.startswith(b))] == []


def test_a4_seed_path():
    """A4: seed 42 resolves exactly as before; s43 / s44 change only the seed salt, the LoRA init seed and the run folder."""
    from ext import p3_train as P3
    from ext import train_variant as TV
    base = TV.formal_base(__import__("common").load_config())
    cal = {"_sha256": "x" * 64, "n": 200, "stats": {k: {"mean": 0.0, "std": 1.0} for k in ("m3", "ce", "pq", "ab_raw")}}
    t0 = P3.resolve_train(base, "R0", cal, n_train=200)
    t42 = P3.resolve_train(base, "R0", cal, n_train=200, seed=42)
    t43 = P3.resolve_train(base, "R0", cal, n_train=200, seed=43)
    C = __import__("common")
    assert C.train_fingerprint(t0) == C.train_fingerprint(t42)
    assert C.train_fingerprint(t43) != C.train_fingerprint(t42)
    assert t43["train"]["lora"]["init_seed"] == 43 and t43["train"]["ext"].get("seed") == 43
    assert t42["train"]["lora"]["init_seed"] == 42
    strip = lambda t: {k: v for k, v in t["train"].items() if k not in ("lora", "ext")}
    assert strip(t43) == strip(t42)                       # nothing else in the training config moves
    assert {k: v for k, v in t43["train"]["lora"].items() if k != "init_seed"} == \
        {k: v for k, v in t42["train"]["lora"].items() if k != "init_seed"}
    assert P3.run_name("R1") == "P3_R1_run" and P3.run_name("R1", 44) == "P3_R1_s44_run"
