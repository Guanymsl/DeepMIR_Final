"""Wave 27a (phase3/docs/V1C_PREREG.md): the v1 backend of p3_test (`backend: acestep_v1`, baseline spec `init`,
--limit-prompts), the p3_test_stats comparator / replication groups / success layer, the P3E model spec
p3e:<ID>:<pick> (ext/gen.resolve_p3e), the informational gen_eval check `sha_vs`, and the V1C / P3EL YAMLs. Old
behaviour is pinned alongside (default comparator, 1.5 path, existing items). CPU, fake policies, synthetic run folders.
NOT results."""
import json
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
V1C = ["V1C_TEST_BASE", "V1C_TEST_s42", "V1C_TEST_s43", "V1C_TEST_s44", "V1C_TEST_STATS"]
DDPO = ["V1C_TEST_DDPO_s42", "V1C_TEST_DDPO_s43", "V1C_TEST_DDPO_s44", "V1C_STATS_DDPO"]
P3EL = "P3EL_R1_s42_u200"
NEW = V1C + DDPO + [P3EL]
CHAIN = [P3EL, "V1C_TEST_BASE", "V1C_TEST_s42", "V1C_TEST_s43", "V1C_TEST_s44", "V1C_TEST_STATS"] + DDPO
LISTEN = ["x_dev_001", "x_dev_004", "x_dev_008", "x_dev_010", "x_dev_026", "x_dev_030", "x_dev_048", "x_dev_061",
          "x_dev_066", "x_dev_074", "x_dev_077", "x_dev_079"]
FORBIDDEN = ("bach" + "elor1", "icc" + "id")              # cluster account / host names (spelled split on purpose)
CAL = {"stats": {"m3": {"mean": 0.0, "std": 1.0}, "ce": {"mean": 5.0, "std": 0.5}, "pq": {"mean": 6.0, "std": 0.5},
                 "ab_raw": {"mean": 0.0, "std": 1.0}}, "n": 200, "problems": []}


# ---------------------------------------------------------------------------------------------------- YAMLs
def test_v1c_and_p3el_yamls():
    from ext import p3_eval as PE
    stems = {p.stem for p in EXP.glob("*.yaml")}
    order = json.loads((EXP / "ORDER.json").read_text(encoding="utf-8"))
    old = (stems - set(NEW)) | {x["exp_prefix"] for x in order["items"]}
    items = {i: R.load_experiment(i) for i in NEW}
    for i, e in items.items():
        assert e["id"] == i and len(i) <= 48 and re.fullmatch(r"[A-Za-z0-9_]+", i) and not re.search(r"_r[2-9]$", i)
        assert not [o for o in old | (set(NEW) - {i}) if o.startswith(i) or i.startswith(o)], i      # prefix-unambiguous
        assert not i.startswith(("P3_", "P3X_", "P3E_"))                 # outside the frozen Phase 3 / A4 / P3E sets
        c = e["controller"]
        assert c["lane"] == 2 and c["mem_gb"] == 16 and c["cpus"] in (4, 8) and c["minutes"] == 3 * e["minutes_estimate"]
        assert 10 <= c["minutes"] <= 600 and all(isinstance(c[k], int) and not isinstance(c[k], bool)
                                                 for k in ("lane", "priority", "minutes", "mem_gb", "cpus"))
        assert all(d in stems for d in list(c["after"]) + list(c["after_ended"]))
        R.handler(e["type"])
        txt = (EXP / f"{i}.yaml").read_text(encoding="utf-8")
        assert not any(w in txt.lower() for w in FORBIDDEN) and "/shared/" not in txt and "/home/" not in txt
        assert not re.search(r"/scratch/|/mnt/|[A-Za-z]:\\\\|youtube|ytid", txt, re.I)
    for i in V1C[:4] + DDPO[:3]:         # v1 backend, the TEST protocol of the Phase 3 test
        e = items[i]
        assert e["type"] == "p3_test" and e["backend"] == "acestep_v1" and not e.get("arm")
        assert set(e) <= PE.TEST_KEYS and e["seed_rule"] == "formal_test" and e["reuse_formal"] is False
        assert e["calibration"] == "ext/P3_CAL/calibration.json" and e["test_refs_dir"] == "ext/P3_TEST_shared"
        assert e["controller"]["cpus"] == 8
    assert items["V1C_TEST_BASE"]["baselines"] == {"V0": "init"}
    for s in (42, 43, 44):
        assert items[f"V1C_TEST_s{s}"]["baselines"] == {f"F_s{s}": f"ext:P2_V1_nft_formal_s{s}:r200",
                                                        f"S_s{s}": f"ext:P2_V1_nft_strong_s{s}:r200"}
    # one strict chain (one lane-2 job at a time on ws3); critical path: the listening audio first (wave 27a rev 2);
    # priorities below the wave-27p deferral band (900+)
    pr = [items[i]["controller"]["priority"] for i in CHAIN]
    assert pr == sorted(pr) and len(set(pr)) == len(pr) and max(pr) < 900
    for prev, cur in zip(CHAIN, CHAIN[1:]):
        assert prev in items[cur]["controller"]["after_ended"], (prev, cur)
    assert all(items[P3EL]["controller"]["priority"] < items[i]["controller"]["priority"] for i in V1C + DDPO)
    for s in (42, 43, 44):                # V1C-DDPO: ends whatever the training did (ext_state refuses non-PASS)
        e = items[f"V1C_TEST_DDPO_s{s}"]
        assert e["baselines"] == {f"D_s{s}": f"ext:P2_V1D_ddpo_formal_s{s}:r200"}
        assert f"P2_V1D_ddpo_formal_s{s}" in e["controller"]["after_ended"] and e["controller"]["after"] == []
        tr = R.load_experiment(f"P2_V1D_ddpo_formal_s{s}")
        assert tr["method"] == "ddpo" and tr["overrides"]["backend"] == "acestep_v1" and tr["expected"]["rounds"] == 200
        assert 200 in tr["expected"]["checkpoints"] and tr["expected"]["evd"] is True
        assert {k: v for k, v in e.items() if k not in ("id", "question", "baselines", "controller")} == \
            {k: v for k, v in items["V1C_TEST_BASE"].items() if k not in ("id", "question", "baselines", "controller")}
    sd = items["V1C_STATS_DDPO"]
    assert sd["type"] == "p3_test_stats" and set(sd) <= PE.STATS_KEYS and sd["comparator"] == "V0"
    assert sd["items"] == V1C[:4] + DDPO[:3] and sorted(sd["controller"]["after_ended"]) == sorted(V1C[:4] + DDPO[:3])
    assert sd["pairs"] == [[f"D_s{s}", f"F_s{s}"] for s in (42, 43, 44)]
    assert sd["groups"]["ddpo_vs_nft_formal"] == sd["pairs"] and sd["groups"]["ddpo_a1"] == ["D_s42", "D_s43", "D_s44"]
    assert sd["test_refs_dir"] == items["V1C_TEST_STATS"]["test_refs_dir"]
    st = items["V1C_TEST_STATS"]
    assert st["type"] == "p3_test_stats" and set(st) <= PE.STATS_KEYS and st["items"] == V1C[:4]
    assert st["comparator"] == "V0" and sorted(st["controller"]["after_ended"]) == sorted(V1C[:4])
    recs = {r for i in V1C[:4] for r in items[i]["baselines"]}
    assert st["groups"] == {"nft_formal_c1e-4": ["F_s42", "F_s43", "F_s44"], "nft_c1": ["S_s42", "S_s43", "S_s44"]}
    assert {r for g in st["groups"].values() for r in g} | {"V0"} == recs
    # P3EL: gen_eval on D100, EMA (primary) / raw u200 / same-card Base; ends whatever S5 did (resolver refuses non-PASS)
    e = items[P3EL]
    assert e["type"] == "gen_eval" and e["gpu_contains"] == "5070" and e["dev_n"] == 100
    [g] = e["grid"]
    assert g["models"] == ["p3e:P3E_R1_s42_S5:ema_u200", "p3e:P3E_R1_s42_S5:raw_u200", "base"]
    assert g["cfg_scale"] == [1] and g["steps"] == [50] and g["k"] == [0] and e["expected"]["clips"] == 300
    assert R.design_count(e, 100) == 300
    assert e["checks"]["sha_vs"] == {"item": "X01b_ctrl_5070", "model": "base", "prompts": LISTEN}
    assert "base" in R.load_experiment("X01b_ctrl_5070")["grid"][0]["models"]
    assert e["controller"]["after"] == ["X00_devset"]
    assert e["controller"]["after_ended"] == ["P3E_R1_s42_S5"]
    keys = {f"p3el|{m}|cfg1|s50" for m in g["models"]}
    assert all(a in keys and b in keys for a, b in e["compare"])


def test_code_lists():
    e = R.load_experiment(P3EL)
    assert R.p3e_gen_models(e) == ["p3e:P3E_R1_s42_S5:ema_u200", "p3e:P3E_R1_s42_S5:raw_u200"]
    assert R.p3_gen_models(e) == [] and R.optional_code(e) == R.P3E_GEN_CODE
    assert R.P3E_GEN_CODE == ["ext/p3e.py"] + R.P3_GEN_CODE and all((R.EXT.parent / f).is_file() for f in R.P3E_GEN_CODE)
    assert R.code_sha256("gen_eval", R.optional_code(e)) != R.code_sha256("gen_eval")
    assert R.optional_code(R.load_experiment("P3D_EVD_s42")) == R.P3_GEN_CODE           # the existing p3: item unchanged
    for p in sorted(EXP.glob("*.yaml")):
        if p.stem not in (P3EL, "P3EL_R0_s42_u200", "P3EL_R2_s42_u200"):     # + the wave-27b mirrors (test_w27b_v1e)
            assert R.p3e_gen_models(yaml.safe_load(p.read_text(encoding="utf-8")) or {}) == [], p.stem
    assert R.BACKEND_TYPES[:2] == ("gen_eval", "p3_test")       # wave 27b appends v1e_calibration (test_w27b_v1e)


def test_resolve_applies_the_v1_section_only_where_asked(tmp_path, monkeypatch):
    from algorithms import v1_config as V1
    full = C.load_config(root=tmp_path)
    cfg, exp = R.resolve("V1C_TEST_BASE", root=str(tmp_path))
    assert cfg["train"] == V1.v1_train_section(full["train"]) and V1.is_v1(cfg)
    for i in ("V1C_TEST_STATS", "P3_TEST_B0", P3EL):                      # no backend: the formal 1.5 train section
        c2, _ = R.resolve(i, root=str(tmp_path))
        assert c2["train"] == full["train"] and C.train_fingerprint(c2) == C.train_fingerprint(full)
    bad = {"id": "XB", "type": "p3_test_stats", "backend": "acestep_v1", "items": []}
    monkeypatch.setattr(R, "load_experiment", lambda i: bad)
    with pytest.raises(ValueError, match="top-level backend"):
        R.resolve("XB", root=str(tmp_path))
    monkeypatch.setattr(R, "load_experiment", lambda i: dict(bad, type="p3_test", backend="acestep_2"))
    with pytest.raises(ValueError, match="top-level backend"):
        R.resolve("XB", root=str(tmp_path))


# ---------------------------------------------------------------------------------------------------- pure helpers
def test_reset_cfg_view_and_is_v1(tmp_path):
    from algorithms import v1_config as V1
    from ext import p3_eval as PE
    full = C.load_config(root=tmp_path)
    assert not PE._is_v1(full) and PE._reset_cfg(full) is full
    v1 = dict(full, train=V1.v1_train_section(full["train"]))
    view = PE._reset_cfg(v1)
    assert PE._is_v1(v1) and view["train"]["ext"]["backend"] == "acestep_v1"
    assert "backend" not in (v1["train"].get("ext") or {})                       # the config itself is not changed
    assert {k: v for k, v in view["train"].items() if k != "ext"} == {k: v for k, v in v1["train"].items() if k != "ext"}


def _cmp(mean, ci, fad=None, gq="PASS", layer=None):
    keys = ("clap", "kl_passt", "m3", "ce", "pq", "centroid_hz", "rolloff85_hz")
    d = {k: {"mean": mean, "ci95": ci, "n": 100} for k in keys}
    if fad is not None:
        d["fad_delta"] = {"diff": fad[0], "ci95": fad[1]}
    d["gq"] = {"gq": gq}
    if layer:
        d["layer"] = layer
    return d


def test_replication_summary():
    from ext import p3_eval as PE
    comps = {"A1__vs__V0": _cmp(0.2, [0.1, 0.3], (-1.0, [-1.5, -0.2]), layer="A"),
             "A2__vs__V0": _cmp(0.1, [-0.1, 0.3]), "A3__vs__V0": _cmp(0.3, [0.2, 0.4], gq="NONINF"),
             "B1__vs__V0": _cmp(0.2, [-0.05, 0.4]), "B2__vs__V0": _cmp(0.1, [0.0, 0.2]),
             "B3__vs__V0": _cmp(-0.1, [-0.2, 0.0], gq="FAIL"),
             "C1__vs__V0": _cmp(0.2, [0.1, 0.3])}
    rep = PE.replication_summary(comps, {"a": ["A1", "A2", "A3"], "b": ["B1", "B2", "B3"], "c": ["C1", "C2", "C3"]}, "V0")
    a, b, c = rep["a"], rep["b"], rep["c"]
    assert a["gq"] == ["PASS", "PASS", "NONINF"] and a["gq_pass"] == 2 and a["missing"] == []
    assert a["layer"] == ["A", None, None]
    assert a["metrics"]["clap"] == {"means": [0.2, 0.1, 0.3], "same_sign": True, "first_ci95": [0.1, 0.3],
                                    "first_ci_excludes_0": True, "replicated": True}
    assert a["metrics"]["fad"]["means"] == [-1.0, None, None] and not a["metrics"]["fad"]["replicated"]
    assert a["metrics"]["fad"]["first_ci_excludes_0"] is True                   # s42 alone is not a replication
    assert not b["metrics"]["clap"]["same_sign"] and not b["metrics"]["clap"]["first_ci_excludes_0"]
    assert not b["metrics"]["clap"]["replicated"] and b["gq_pass"] == 2 and b["gq"] == ["PASS", "PASS", "FAIL"]
    assert c["missing"] == ["C2", "C3"] and not c["metrics"]["clap"]["replicated"] and c["gq"] == ["PASS", None, None]
    zero = PE.replication_summary({"Z1__vs__V0": _cmp(0.0, [0.1, 0.2])}, {"z": ["Z1"]}, "V0")
    assert not zero["z"]["metrics"]["clap"]["same_sign"]                         # a zero mean has no sign
    # rev 3 §9: [record, reference] entries take that pair's comparison, not record vs primary
    comps["D1__vs__F1"] = _cmp(-0.2, [-0.3, -0.1], layer="FAIL", gq="FAIL")
    comps["D2__vs__F2"] = _cmp(-0.1, [-0.3, 0.1])
    comps["D1__vs__V0"] = _cmp(0.5, [0.4, 0.6])
    pr = PE.replication_summary(comps, {"p": [["D1", "F1"], ["D2", "F2"], ["D3", "F3"]], "d": ["D1"]}, "V0")
    assert pr["p"]["records"] == [["D1", "F1"], ["D2", "F2"], ["D3", "F3"]] and pr["p"]["missing"] == [["D3", "F3"]]
    assert pr["p"]["metrics"]["clap"]["means"] == [-0.2, -0.1, None] and pr["p"]["gq"] == ["FAIL", "PASS", None]
    assert pr["p"]["layer"] == ["FAIL", None, None] and not pr["p"]["metrics"]["clap"]["replicated"]
    assert pr["d"]["metrics"]["clap"]["means"] == [0.5]


def test_success_layer():
    from ext import p3_eval as PE
    assert PE.success_layer({"gq": "PASS"}, [-1.0, -0.1], [0.0, 0.1]) == "A"           # FAD improved
    assert PE.success_layer({"gq": "PASS"}, [-1.0, 0.2], [-0.2, -0.01]) == "A"          # KL-PaSST improved
    assert PE.success_layer({"gq": "PASS"}, [-1.0, 0.2], [-0.1, 0.02]) == "A(CLAP)"     # only CLAP (shares M3's encoder)
    assert PE.success_layer({"gq": "PASS"}, None, None) == "A(CLAP)"
    assert PE.success_layer({"gq": "NONINF"}, [-1.0, -0.1], None) == "B"               # NONINF is never an improvement
    assert PE.success_layer({"gq": "FAIL"}, [-1.0, -0.1], None) == "FAIL"
    assert PE.success_layer({"gq": "NA"}, None, None) == "NA" == PE.success_layer({}, None, None)


def test_p3e_spec_parses_and_does_not_overlap():
    assert G.P3E_SPEC.match("p3e:P3E_R1_s42_S5:ema_u200").groups() == ("P3E_R1_s42_S5", "ema", "200")
    assert G.P3E_SPEC.match("p3e:P3E_R0_s43_S4:raw_u100").groups() == ("P3E_R0_s43_S4", "raw", "100")
    for bad in ("p3e:P3E_R1_s42_S5:valsel", "p3e:P3E_R1_s42_S5:ema_200", "p3e:P3E_R1_s42_S5", "p3e::ema_u200",
                "P3E:P3E_R1_s42_S5:ema_u200", "p3e:P3E_R1_s42_S5:ema_u200:x", "p3e:P3E R1:ema_u200",
                "p3e:P3E_R1_s42_S5:ema_u20"):
        assert not G.P3E_SPEC.match(bad), bad
        with pytest.raises(ValueError, match="unknown model spec"):
            G.resolve_model({}, bad)
    for old in ("base", "ddpo_u200", "nft_r050", "ext:T01:r010", "rep:R01_nft_rep5070:nft_u200", "p3:P3_R0_S3:ema_u50"):
        assert not G.P3E_SPEC.match(old)
    for m in ("p3e:P3E_R1_s42_S5:ema_u200", "p3e:P3E_R1_s42_S5:raw_u200"):
        assert not (G.SPEC.match(m) or G.EXT_SPEC.match(m) or G.REP_SPEC.match(m) or G.P3_SPEC.match(m))
    assert G.clip_rel("p3e:P3E_R1_s42_S5:ema_u200", "x_dev_001", 0, 1.0, 50) == \
        "audio/p3e_P3E_R1_s42_S5_ema_u200/cfg1_s50/x_dev_001_k0.wav"


# ---------------------------------------------------------------------------------------------------- sha_vs
def _manifest(root: Path, item: str, model: str, pids, gpu: str, salt: bytes = b"") -> list[dict]:
    rows = []
    for p in pids:
        rel = f"ext/{item}/" + G.clip_rel(model, p, 0, 1, 50)
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"RIFF" + p.encode() + salt)
        rows.append({"model": model, "prompt_id": p, "k": "0", "seed": "1", "cfg_scale": "1", "steps": "50", "path": rel,
                     "sha256": C.sha256_file(f), "gpu": gpu})
    return rows


def test_sha_vs_is_informational_and_verifies_bytes(tmp_path):
    cfg = C.load_config(root=tmp_path)
    pids = LISTEN[:4]
    other = _manifest(tmp_path, "X01b_ctrl_5070", "base", pids[:3], "ws2-card")
    C.write_csv(tmp_path / "ext" / "X01b_ctrl_5070" / "manifest.csv", other, list(other[0]))
    mine = _manifest(tmp_path, "P3EL_T", "base", pids[:1], "ws3-card") + \
        _manifest(tmp_path, "P3EL_T", "base", pids[1:4], "ws3-card", salt=b"!")
    spec = {"item": "X01b_ctrl_5070", "model": "base", "prompts": pids}
    info = R.sha_vs(cfg, mine, spec)
    assert info["compared"] == 3 and info["equal"] == 1
    assert info["prompts"][pids[0]]["equal"] is True and info["prompts"][pids[0]]["verified_on_disk"] is True
    assert info["prompts"][pids[1]]["equal"] is False and info["prompts"][pids[1]]["other_gpu"] == "ws2-card"
    assert "missing in the other item" in info["prompts"][pids[3]]["note"]
    (tmp_path / other[0]["path"]).write_bytes(b"changed")                         # recorded sha no longer on disk
    info2 = R.sha_vs(cfg, mine, spec)
    assert info2["prompts"][pids[0]]["equal"] is False and info2["prompts"][pids[0]]["verified_on_disk"] is False
    assert "not available" in R.sha_vs(cfg, mine, dict(spec, item="NOPE"))["note"]


# ---------------------------------------------------------------------------------------------------- p3e resolver
@pytest.fixture(scope="module")
def pol_cfg(tmp_path_factory):
    import test_ext_infer_fakes as X
    root = tmp_path_factory.mktemp("w27a_pol")
    cfg = C.load_config(root=root)
    cfg["ext_run"] = {"mock_rm": True, "limit_prompts": None, "limit_rounds": None, "limited": False}
    return cfg, X.cfg_policy(cfg)


def _p3e_tree(cfg0, pol, root: Path, item="P3E_R1_s42_S5", run_state="PASS", scale=0.05):
    """Synthetic P3E extension run folder at the item's final update, written the way the P3E trainer writes it, under the
    real stage YAML (arm / seed / calibration) with the real resolved extended-training fingerprint."""
    from ext import p3_eval as PE
    from ext import p3_reward as PR
    from ext import p3e as P3E
    from ext import train_variant as TV
    cfg = C.with_root(cfg0, root)
    F.write_data(root, n_train=200)
    C.write_json(root / "ext" / "P3_CAL" / "calibration.json", CAL)
    base = TV.formal_base(cfg)
    lc = cfg["train"]["lora"]
    exp = R.load_experiment(item)
    cal = PR.load_calibration(root / exp["calibration"], exp.get("calibration_sha256"))
    with P3E._patched_arm_setup("ext"):
        arm, arm_run, fp = PE._arm_setup(base, exp, cal)
    r = int(P3E.STAGES_E[exp["stage"]])
    d = arm_run / "checkpoints" / T.ckpt_name(r)
    d.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(7)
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
    C.write_json(arm_run / "STATUS.json", {"state": run_state, "rounds_done": r, "fingerprint": fp,
                                            "checkpoints": {T.ckpt_name(r): sha}})
    C.write_json(root / "ext" / item / "STATUS.json", {"state": "PASS", "result": {}})
    return cfg, d


@needs_gcca
def test_resolve_p3e_goes_through_the_p3e_loader(tmp_path, pol_cfg, monkeypatch):
    from ext import p3_eval as PE
    cfg0, pol = pol_cfg
    cfg, d = _p3e_tree(cfg0, pol, tmp_path)
    orig_setup = PE._arm_setup
    calls = []
    real = PE.checkpoint_weights

    def spy(arm_run, r, tag, fp):
        calls.append((C.rel(cfg, arm_run), r, tag))
        return real(arm_run, r, tag, fp)
    monkeypatch.setattr(PE, "checkpoint_weights", spy)
    w = C.read_json(d / "WEIGHTS.json")
    for tag in ("ema", "raw"):
        m = G.resolve_model(cfg, f"p3e:P3E_R1_s42_S5:{tag}_u200", pol)
        disk = torch.load(d / f"lora_{tag}.pt", weights_only=False)
        assert m["kind"] == "p3e" and m["round"] == 200 and m["arm"] == "R1" and m["pick"] == f"{tag}_u200"
        assert m["state_sha256"] == w[f"lora_{tag}_sha256"] and m["label"] == \
            f"ext/P3E_R1_run/run/checkpoints/round_200/lora_{tag}.pt"
        assert set(m["state"]) == set(disk) and all(torch.equal(m["state"][k], disk[k]) for k in disk)
        nopol = G.resolve_model(cfg, f"p3e:P3E_R1_s42_S5:{tag}_u200")
        assert "state" not in nopol and nopol["state_sha256"] == m["state_sha256"]
    assert calls == [("ext/P3E_R1_run/run", 200, t) for t in ("ema", "ema", "raw", "raw")]
    assert PE._arm_setup is orig_setup                                          # the P3E patch was undone


@needs_gcca
def test_resolve_p3e_accepts_a_running_run_folder(tmp_path, pol_cfg):
    """The run folder STATUS is RUNNING while a later stage of the same run trains; the item's own PASS and the checkpoint
    hashes decide (as the P3E test loader does)."""
    cfg0, pol = pol_cfg
    cfg, d = _p3e_tree(cfg0, pol, tmp_path, run_state="RUNNING")
    assert G.resolve_model(cfg, "p3e:P3E_R1_s42_S5:ema_u200", pol)["round"] == 200


P3E_TAMPER = ["lora_sha", "state_pt", "item_status", "skipped", "skip_file", "stop", "meta_fingerprint",
              "weights_state_record", "status_record", "wrong_round", "not_stage", "no_item", "lora_scale"]


@needs_gcca
@pytest.mark.parametrize("how", P3E_TAMPER)
def test_p3e_tampered_or_unaccepted_refuses(tmp_path, pol_cfg, how):
    cfg0, pol = pol_cfg
    cfg, d = _p3e_tree(cfg0, pol, tmp_path)
    rd, root = d.parents[1], C.root(cfg)
    spec, exc, msg = "p3e:P3E_R1_s42_S5:ema_u200", RuntimeError, None
    if how == "lora_sha":
        st = torch.load(d / "lora_ema.pt", weights_only=False)
        torch.save({k: v + 1e-3 for k, v in st.items()}, d / "lora_ema.pt")
        msg = "sha256 differs from WEIGHTS.json"
    elif how == "state_pt":
        with open(d / "state.pt", "ab") as f:
            f.write(b"x")
        msg = "incomplete"
    elif how == "item_status":
        C.write_json(root / "ext" / "P3E_R1_s42_S5" / "STATUS.json", {"state": "RUNNING"})
        msg = "P3E_R1_s42_S5/STATUS.json is 'RUNNING'"
    elif how == "skipped":                                    # a closed gate ends the item PASS without a checkpoint
        C.write_json(root / "ext" / "P3E_R1_s42_S5" / "STATUS.json", {"state": "PASS", "result": {"skipped_by_gate": True}})
        msg = "skipped by its gate"
    elif how == "skip_file":
        C.write_json(root / "ext" / "P3E_R1_s42_S5" / "p3e_skipped.json", {"skipped_by_gate": True})
        msg = "skipped by its gate"
    elif how == "stop":
        C.write_json(rd / "P3_STOP.json", {"reason": "test"})
        msg = "stopped"
    elif how == "meta_fingerprint":
        C.write_json(d / "META.json", dict(C.read_json(d / "META.json"), fingerprint="f" * 64))
        msg = "fingerprint differs"
    elif how == "weights_state_record":
        C.write_json(d / "WEIGHTS.json", dict(C.read_json(d / "WEIGHTS.json"), lora_ema_state_sha256="0" * 64))
        msg = "state record"
    elif how == "status_record":
        st = C.read_json(rd / "STATUS.json")
        st["checkpoints"]["round_200"] = "0" * 64
        C.write_json(rd / "STATUS.json", st)
        msg = "another state.pt"
    elif how == "wrong_round":
        spec, exc, msg = "p3e:P3E_R1_s42_S5:ema_u100", ValueError, "ends at u200"
    elif how == "not_stage":
        spec, exc, msg = "p3e:P3E_GATE_S5_s42:ema_u200", ValueError, "not a P3E extension stage item"
    elif how == "no_item":
        spec, exc = "p3e:P3E_R9_s42_S5:ema_u200", FileNotFoundError
    elif how == "lora_scale":
        C.write_json(d / "WEIGHTS.json", dict(C.read_json(d / "WEIGHTS.json"), lora_scale=2.0))
        msg = "lora_scale"
    with pytest.raises(exc, match=msg):
        G.resolve_model(cfg, spec, pol)


@needs_gcca
def test_p3e_clips_use_the_gen_eval_seeds(tmp_path, pol_cfg):
    """gen_set draws seed_for("expr4x_gen", prompt_id, k) for base and both P3E picks; clips differ only by the LoRA."""
    import numpy as np
    from ext import score as S
    cfg0, pol = pol_cfg
    cfg, d = _p3e_tree(cfg0, pol, tmp_path)
    models = ["base", "p3e:P3E_R1_s42_S5:ema_u200", "p3e:P3E_R1_s42_S5:raw_u200"]
    items = [{"model": m, "prompt_id": p, "caption": f"calm piano {p}", "k": 0, "cfg_scale": 1.0, "steps": 50,
              "block": "p3el"} for m in models for p in ("p0", "p1")]
    rows = C.read_csv(G.gen_set(cfg, items, tmp_path / "ext" / "XP3EL", policy=pol, log=lambda *_: None))
    assert len(rows) == 6 and {(r["prompt_id"], int(r["seed"])) for r in rows} == \
        {(p, C.seed_for("expr4x_gen", p, "0")) for p in ("p0", "p1")}
    w = C.read_json(d / "WEIGHTS.json")
    for r in rows:
        assert G.dit_ok(r)
        if r["model"].startswith("p3e:"):
            assert r["checkpoint_sha256"] == w[f"lora_{r['model'].split(':')[2][:3]}_sha256"]
    wav = {(r["model"], r["prompt_id"]): S.load_wave(tmp_path / r["path"])[0] for r in rows}
    assert np.abs(wav[("base", "p0")] - wav[(models[1], "p0")]).max() > 0
    assert np.abs(wav[(models[1], "p0")] - wav[(models[2], "p0")]).max() > 0


# ---------------------------------------------------------------------------------------------------- p3_test v1 / init
class FakeEval:
    """Formal-metric stand-in: constant CLAP / KL per clip, FAD None (as tests/test_phase3_trainer.py)."""

    def __call__(self, rows, prompts, out_dir, model):
        return {"per_clip": {r["prompt_id"]: {"clap": 0.3, "kl_passt": 1.0, "spectral_centroid_hz": 1000.0,
                                              "spectral_rolloff_hz": 4000.0} for r in rows}, "fad": None}


@pytest.fixture
def tree(tmp_path_factory, tmp_path, monkeypatch):
    import test_ext_train_helpers as H
    base = tmp_path_factory.getbasetemp() / "ext_train_formal"
    base.mkdir(exist_ok=True)
    cfg, pol = H.formal_tree(base, monkeypatch, tmp_path)
    C.write_json(C.root(cfg) / "ext" / "P3_CAL" / "calibration.json", CAL)
    return cfg, pol


def _scorer(cfg):
    import reward as RW
    from ext import p3_reward as PR
    cal = PR.load_calibration(C.root(cfg) / "ext" / "P3_CAL" / "calibration.json")
    return PR.P3Scorer(RW.MockReward(), PR.MockAudiobox(), cal)


def _ok(st):
    return not st["failed"] and st["counts"] == st["expected"]


def _texp(i, baselines, **kw):
    return {"id": i, "type": "p3_test", "baselines": baselines, "calibration": "ext/P3_CAL/calibration.json",
            "reuse_formal": False, **kw}


@needs_gcca
def test_v1_refusals_come_before_any_file_is_read(tmp_path):
    from algorithms import v1_config as V1
    from ext import p3_eval as PE
    full = C.load_config(root=tmp_path)                       # no data, no calibration under tmp_path
    v1 = dict(full, train=V1.v1_train_section(full["train"]))
    with pytest.raises(ValueError, match="no Phase 3 arm"):
        PE.run_test(v1, {"id": "X", "type": "p3_test", "arm": "R0", "calibration": "ext/P3_CAL/calibration.json",
                         "backend": "acestep_v1"}, tmp_path / "o1")
    for b, spec in (("B0", "formal:baseline"), ("V0", "formal:baseline")):
        with pytest.raises(ValueError, match="cannot use the formal B0-B2"):
            PE.run_test(v1, _texp("X", {b: spec}, backend="acestep_v1"), tmp_path / "o2")
    for cfg in (full, v1):
        with pytest.raises(ValueError, match="is not formal"):
            PE.run_test(cfg, _texp("X", {"V0": "base"}), tmp_path / "o3")
    with pytest.raises(ValueError, match="unknown keys"):
        PE.run_test(full, _texp("X", {"V0": "init"}, comparator="V0"), tmp_path / "o4")


@needs_gcca
def test_v1_test_items_end_to_end(tree):
    """V1C path on the fake v1 policy: Base (init) record, a trained v1 NFT checkpoint via ext_state, the statistics with
    comparator V0 / replication groups / success layer, --limit-prompts and the restart reuse of verified clips, and the
    one-backend rule."""
    import reward as RW
    import test_ext_train_helpers as H
    import v1_fakes as VF
    from algorithms import v1_config as V1
    from ext import p3_eval as PE
    from ext import train_variant as TV
    cfg, _ = tree
    root = C.root(cfg)
    pol = VF.make_v1_policy(cfg, n_blocks=2)
    st = TV.run(cfg, H.exp("V1_e2e", "nft", {"backend": "acestep_v1", "rounds": 2}), root / "ext" / "V1_e2e",
                policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    C.write_json(root / "ext" / "V1_e2e" / "STATUS.json", {"state": "PASS"})
    v1 = dict(cfg, train=V1.v1_train_section(cfg["train"]))          # what run_ext.resolve gives a backend item
    sc = _scorer(cfg)
    n_test = len(C.load_split(v1, "test"))
    tb = _texp("V1C_TEST_BASE", {"V0": "init"}, backend="acestep_v1", seed_rule="formal_test")
    st = PE.run_test(v1, tb, root / "ext" / tb["id"], policy=pol, scorer=sc, evaluator=FakeEval())
    assert _ok(st), (st["failed"], st["notes"])
    assert st["counts"] == {"records": 1, "clips": n_test}
    idx = C.read_json(root / "ext" / tb["id"] / "p3_test_index.json")
    assert idx["backend"] == "acestep_v1" and list(idx["records"]) == ["V0"]
    rec = C.read_json(root / idx["records"]["V0"])
    assert rec["meta"]["spec"] == "init" and rec["meta"]["backend"] == "acestep_v1"
    assert rec["meta"]["sha256"] == pol.lora_sha256(pol.reference_state)
    clips = C.read_csv(root / "ext" / tb["id"] / "V0" / "clips.csv")
    assert [int(x["seed"]) for x in clips] == [C.seed_for("expr4_test", x["prompt_id"]) for x in clips]
    assert {x["lora_sha256"] for x in clips} == {pol.lora_sha256(pol.reference_state)}
    # restart: a rerun into the same folder reuses every verified clip byte for byte (no regeneration)
    calls = []
    real_gen = pol.generate

    def spy(*a, **k):
        calls.append(a[0])
        return real_gen(*a, **k)
    pol.generate = spy
    try:
        st = PE.run_test(v1, tb, root / "ext" / tb["id"], policy=pol, scorer=sc, evaluator=FakeEval())
    finally:
        del pol.generate
    assert _ok(st) and calls == []
    assert [x["sha256"] for x in C.read_csv(root / "ext" / tb["id"] / "V0" / "clips.csv")] == [x["sha256"] for x in clips]
    t42 = _texp("V1C_TEST_s42", {"F_s42": "ext:V1_e2e:r002"}, backend="acestep_v1")
    st = PE.run_test(v1, t42, root / "ext" / t42["id"], policy=pol, scorer=sc, evaluator=FakeEval())
    assert _ok(st), (st["failed"], st["notes"])
    sd = torch.load(root / "ext" / "V1_e2e" / "run" / "checkpoints" / "round_002" / "state.pt", weights_only=False)
    c42 = C.read_csv(root / "ext" / t42["id"] / "F_s42" / "clips.csv")
    assert {x["lora_sha256"] for x in c42} == {pol.lora_sha256(sd["lora"])} != {clips[0]["lora_sha256"]}
    ss = {"id": "V1C_TEST_STATS", "type": "p3_test_stats", "items": ["V1C_TEST_BASE", "V1C_TEST_s42"],
          "comparator": "V0", "groups": {"nft": ["F_s42", "F_s43"]}}
    st = PE.run_test_stats(cfg, ss, root / "ext" / ss["id"])
    assert _ok(st), st["notes"]
    rep = C.read_json(root / "ext" / ss["id"] / "p3_test_stats.json")
    assert list(rep["comparisons"]) == ["F_s42__vs__V0"] and rep["comparator"] == "V0"
    assert rep["comparisons"]["F_s42__vs__V0"]["gq"]["gq"] == "NA"                # no FAD reference in the fake tree
    assert rep["comparisons"]["F_s42__vs__V0"]["layer"] == "NA"
    assert rep["replication"]["nft"]["missing"] == ["F_s43"] and not rep["replication"]["nft"]["metrics"]["m3"]["replicated"]
    # rev 3 §9: a DDPO-like record and the named pair D vs F (the reference as comparator), pair groups
    td = _texp("V1C_TEST_DDPO_s42", {"D_s42": "ext:V1_e2e:r002"}, backend="acestep_v1")
    st = PE.run_test(v1, td, root / "ext" / td["id"], policy=pol, scorer=sc, evaluator=FakeEval())
    assert _ok(st), (st["failed"], st["notes"])
    sp = dict(ss, id="V1C_STATS_DDPO", items=["V1C_TEST_BASE", "V1C_TEST_s42", "V1C_TEST_DDPO_s42"],
              pairs=[["D_s42", "F_s42"], ["D_s43", "F_s43"]], groups={"p": [["D_s42", "F_s42"], ["D_s43", "F_s43"]]})
    st = PE.run_test_stats(cfg, sp, root / "ext" / sp["id"])
    assert _ok(st), st["notes"]
    rep = C.read_json(root / "ext" / sp["id"] / "p3_test_stats.json")
    assert list(rep["comparisons"]) == ["F_s42__vs__V0", "D_s42__vs__V0", "D_s42__vs__F_s42"]
    assert rep["comparisons"]["D_s42__vs__F_s42"]["gq"]["gq"] == "NA" and rep["comparisons"]["D_s42__vs__F_s42"]["layer"] == "NA"
    assert rep["pairs"] == sp["pairs"] and any("D_s43 vs F_s43" in n for n in rep["notes"])
    assert rep["replication"]["p"]["missing"] == [["D_s43", "F_s43"]]
    for bad in ([["D_s42"]], [["D_s42", "D_s42"]], "D_s42,F_s42", [["D_s42", 3]]):
        with pytest.raises(ValueError, match="pairs"):
            PE.run_test_stats(cfg, dict(sp, id="S3", pairs=bad), root / "ext" / "S3")
    # one backend per statistics item
    C.write_json(root / "ext" / "FAKE15" / "p3_test_index.json", {"gpu": idx["gpu"], "seed_rule": "formal_test",
                                                                   "records": {}})
    with pytest.raises(RuntimeError, match="several backends"):
        PE.run_test_stats(cfg, dict(ss, id="S2", items=["V1C_TEST_BASE", "FAKE15"]), root / "ext" / "S2")
    # --limit-prompts cuts the TEST rows (smoke only)
    lim = dict(v1, ext_run={"mock_rm": False, "limit_prompts": 1, "limit_rounds": None, "limited": True})
    st = PE.run_test(lim, dict(tb, id="V1C_LIM"), root / "ext" / "V1C_LIM", policy=pol, scorer=sc, evaluator=FakeEval())
    assert _ok(st) and st["counts"] == {"records": 1, "clips": 1}


@needs_gcca
@pytest.mark.parametrize("method", ["nft", "ddpo"])
@pytest.mark.parametrize("seed", [42, 43, 44])
def test_v1c_ext_runs_of_every_seed(tree, monkeypatch, seed, method):
    """Wave 27a fix: P2_V1_nft_formal / nft_strong / P2_V1D_ddpo_formal s43 / s44 were trained with `overrides: seed`,
    which also sets train.lora.init_seed, so their reference LoRA A is not the base config's (seed 42). As on the
    cluster, the training policy is built from the run's own config (init seed = s) and the TEST policy from the base
    config (seed 42); ext_state checks the checkpoint's reference against the init of the run's own seed (read from
    run/resolved_config.yaml), the clips use the trained LoRA, and the policy is back at the base init afterwards."""
    import reward as RW
    import test_ext_train_helpers as H
    import v1_fakes as VF
    from algorithms import policy_v1 as V1P
    from algorithms import policy_v1_ddpo as V1D
    from algorithms import v1_config as V1
    from ext import p3_eval as PE
    from ext import train_variant as TV
    cfg, _ = tree
    root = C.root(cfg)

    def build(c, device="cuda"):                       # what build_policy_v1(_ddpo)(run config) gives, on the fakes
        tc = dict(c["train"])
        if method == "ddpo":
            return V1D.ExprV1DDPOPolicy(tc, c["duration_s"], c["sample_rate"], c["lyrics"], c["instrumental"],
                                        device="cpu", parts=VF.parts(2))
        return V1P.ExprV1Policy(tc, c["duration_s"], c["sample_rate"], c["lyrics"], c["instrumental"], device="cpu",
                                parts=VF.parts(2))
    monkeypatch.setattr(V1P, "build_policy_v1", build)
    monkeypatch.setattr(V1D, "build_policy_v1_ddpo", build)
    rid = f"V1X_{method}_s{seed}"
    ov = {"backend": "acestep_v1", "rounds": 2, **({"seed": seed} if seed != 42 else {})}
    st = TV.run(cfg, H.exp(rid, "diffusion_nft" if method == "nft" else "ddpo", ov), root / "ext" / rid,
                reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    C.write_json(root / "ext" / rid / "STATUS.json", {"state": "PASS"})
    rc = yaml.safe_load((root / "ext" / rid / "run" / "resolved_config.yaml").read_text(encoding="utf-8"))
    assert rc["train"]["lora"]["init_seed"] == seed
    v1 = dict(cfg, train=V1.v1_train_section(cfg["train"]))
    pol = VF.make_v1_policy(cfg, n_blocks=2)                  # the TEST policy: base config, LoRA init seed 42
    assert int(v1["train"]["lora"]["init_seed"]) == 42
    base_ref = pol.lora_sha256(pol.reference_state)
    sd = torch.load(root / "ext" / rid / "run" / "checkpoints" / "round_002" / "state.pt", weights_only=False)
    assert (sd["reference_sha256"] == base_ref) == (seed == 42)          # the s43 / s44 reference is another init
    spec = f"ext:{rid}:r002"
    lora, sha = PE.ext_state(v1, spec, pol)
    assert pol.lora_sha256(lora) == pol.lora_sha256(sd["lora"]) and pol.lora_sha256(pol.reference_state) == base_ref
    t = _texp(f"V1C_TEST_X_{method}_s{seed}", {f"F_s{seed}": spec}, backend="acestep_v1")
    st = PE.run_test(v1, t, root / "ext" / t["id"], policy=pol, scorer=_scorer(cfg), evaluator=FakeEval())
    assert _ok(st), (st["failed"], st["notes"])
    clips = C.read_csv(root / "ext" / t["id"] / f"F_s{seed}" / "clips.csv")
    assert {x["lora_sha256"] for x in clips} == {pol.lora_sha256(sd["lora"])}
    assert pol.lora_sha256(pol.reference_state) == base_ref
    # the check itself is unchanged: a checkpoint whose reference is not the init of the run's seed is refused
    monkeypatch.setattr(PE, "run_init_seed", lambda b, e, s: seed + 1)
    with pytest.raises(RuntimeError, match="trained from another LoRA init"):
        PE.ext_state(v1, spec, pol)
    assert pol.lora_sha256(pol.reference_state) == base_ref
    monkeypatch.undo()
    # the seed comes only from the run's own resolved config, and only if it is the checkpoint's training config
    rp = root / "ext" / rid / "run" / "resolved_config.yaml"
    text = rp.read_text(encoding="utf-8")
    other = 45
    rp.write_text(text.replace(f"init_seed: {seed}", f"init_seed: {other}"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="train fingerprints differ"):
        PE.ext_state(v1, spec, pol)
    rp.unlink()
    with pytest.raises(RuntimeError, match="resolved_config.yaml missing"):
        PE.ext_state(v1, spec, pol)
    rp.write_text(text, encoding="utf-8")
    assert PE.ext_state(v1, spec, pol)[1] == sha


@needs_gcca
def test_v1c_generator_released_before_the_scorers(tree, monkeypatch):
    """V1C_PREREG rev 4: with a generator built by run_test (the controller path), every record is generated first,
    the generator is released (no reference left, collected) before the scorers are built, a module of it that
    something else still references has its storage released, and the clips and scores equal those of a run with a
    caller's policy (never released)."""
    import gc
    import weakref
    import reward as RW
    import test_ext_train_helpers as H
    import v1_fakes as VF
    from algorithms import v1_config as V1
    from ext import p3_eval as PE
    from ext import p3_reward as PR
    from ext import train_variant as TV
    cfg, _ = tree
    root = C.root(cfg)
    st = TV.run(cfg, H.exp("V1R_s43", "diffusion_nft", {"backend": "acestep_v1", "rounds": 2, "seed": 43}),
                root / "ext" / "V1R_s43", policy=VF.make_v1_policy(cfg, n_blocks=2), reward=RW.MockReward(),
                evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    C.write_json(root / "ext" / "V1R_s43" / "STATUS.json", {"state": "PASS"})
    v1 = dict(cfg, train=V1.v1_train_section(cfg["train"]))
    t = _texp("V1C_REL", {"V0": "init", "F_s43": "ext:V1R_s43:r002"}, backend="acestep_v1")
    st = PE.run_test(v1, dict(t, id="V1C_REL_A"), root / "ext" / "V1C_REL_A", policy=VF.make_v1_policy(cfg, n_blocks=2),
                     scorer=_scorer(cfg), evaluator=FakeEval())
    assert _ok(st), (st["failed"], st["notes"])
    events, refs, held = [], [], []

    def build(base):
        p = VF.make_v1_policy(cfg, n_blocks=2)
        held.append(p.dcae)                                # an outside reference (as a cache in upstream code could be)
        real = p.generate

        def spy(*a, **k):
            events.append("generate")
            return real(*a, **k)
        p.generate = spy                                   # a reference cycle: only gc.collect frees it
        refs.append(weakref.ref(p))
        return p

    def scorer(base, cal, mock=False, device=None):
        gc.collect()
        events.append(("scorer", refs[0]() is None))
        return _scorer(cfg)
    monkeypatch.setattr(PE, "_build_test_policy", build)
    monkeypatch.setattr(PR, "build_scorer", scorer)
    st = PE.run_test(v1, dict(t, id="V1C_REL_B"), root / "ext" / "V1C_REL_B", evaluator=FakeEval())
    assert _ok(st), (st["failed"], st["notes"])
    n_test = len(C.load_split(v1, "test"))
    assert events.count("generate") == 2 * n_test and events[-1] == ("scorer", True)       # released, then scorers
    assert len(refs) == 1 and refs[0]() is None
    assert all(x.numel() == 0 for x in list(held[0].parameters()) + list(held[0].buffers()))
    rel = [x for x in (root / "ext" / "V1C_REL_B" / "p3_test.log").read_text(encoding="utf-8").splitlines()
           if "generator released before scoring" in x]
    assert len(rel) == 1 and f"modules still referenced ['{type(held[0]).__name__}'] -> storage released" in rel[0]
    for name in ("V0", "F_s43"):
        a, b = (C.read_json(root / "ext" / i / name / "p3_test_record.json") for i in ("V1C_REL_A", "V1C_REL_B"))
        assert a["means"] == b["means"] and a["meta"]["sha256"] == b["meta"]["sha256"]
        ca, cb = (C.read_csv(root / "ext" / i / name / "clips.csv") for i in ("V1C_REL_A", "V1C_REL_B"))
        assert [(x["prompt_id"], x["seed"], x["sha256"]) for x in ca] == [(x["prompt_id"], x["seed"], x["sha256"]) for x in cb]


@needs_gcca
def test_init_on_the_15_policy_equals_formal_b0_and_default_stats_unchanged(tree):
    """`init` on ACE-Step 1.5 = the formal baseline model: same LoRA, same seeds -> byte-identical clips. Without a
    comparator the statistics keep the B0 + R0 EMA u50 loop and write no comparator / replication / layer keys."""
    from ext import p3_eval as PE
    cfg, pol = tree
    root = C.root(cfg)
    tb = _texp("P3_TEST_B0X", {"B0": "formal:baseline", "V0": "init"})
    st = PE.run_test(cfg, tb, root / "ext" / tb["id"], policy=pol, scorer=_scorer(cfg), evaluator=FakeEval())
    assert _ok(st), (st["failed"], st["notes"])
    idx = C.read_json(root / "ext" / tb["id"] / "p3_test_index.json")
    assert "backend" not in idx and list(idx["records"]) == ["B0", "V0"]
    b0 = C.read_csv(root / "ext" / tb["id"] / "B0" / "clips.csv")
    v0 = C.read_csv(root / "ext" / tb["id"] / "V0" / "clips.csv")
    assert [x["sha256"] for x in b0] == [x["sha256"] for x in v0] and len(b0) == len(C.load_split(cfg, "test"))
    assert C.read_json(root / idx["records"]["V0"])["meta"]["backend"] == "acestep_1.5"
    ss = {"id": "P3_TEST_STATSX", "type": "p3_test_stats", "items": [tb["id"]]}
    st = PE.run_test_stats(cfg, ss, root / "ext" / ss["id"])
    assert _ok(st)
    rep = C.read_json(root / "ext" / ss["id"] / "p3_test_stats.json")
    assert list(rep["comparisons"]) == ["V0__vs__B0"] and "comparator" not in rep and "replication" not in rep
    assert "layer" not in rep["comparisons"]["V0__vs__B0"]
    assert rep["comparisons"]["V0__vs__B0"]["m3"]["mean"] == 0.0 and "reference R0_ema_u50 not available" in rep["notes"]
