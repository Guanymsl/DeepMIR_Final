"""Wave 30i (infrastructure, no new experiment): the fourth-GPU qualification items W30I_WS4_EVAL / W30I_WS4_SMOKE and
the opt-in gen_eval gate checks.sha_vs.gate.  The old sha_vs behaviour (informational) is pinned alongside.  CPU, fake
manifests / fake generation and scoring, mock reward. NOT results."""
import json
import re
from pathlib import Path

import pytest
import yaml

import test_ext_train_helpers as H

import common as C

from ext import run_ext as R  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "ext" / "experiments"
NEW = ["W30I_WS4_EVAL", "W30I_WS4_SMOKE"]
D100 = [f"x_dev_{i:03d}" for i in range(100)]
FORBIDDEN = ("bach" + "elor1", "icc" + "id", "gpu-" + "ws")     # account / host names (spelled split on purpose)
needs_gcca = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")


def load(i):
    return R.load_experiment(i)


# ---------------------------------------------------------------------------------------------------- YAMLs
def test_w30i_yamls_lane3_chain_and_hygiene():
    stems = {p.stem for p in EXP.glob("*.yaml")}
    order = json.loads((EXP / "ORDER.json").read_text(encoding="utf-8"))
    old = (stems - set(NEW)) | {x["exp_prefix"] for x in order["items"]}
    for i in NEW:
        e = load(i)
        txt = (EXP / f"{i}.yaml").read_text(encoding="utf-8")
        assert txt.startswith("# wave 30i") and e["id"] == i and re.fullmatch(r"[A-Za-z0-9_]{1,48}", i)
        assert not [o for o in old | (set(NEW) - {i}) if o.startswith(i) or i.startswith(o)], i      # prefix-unambiguous
        c = e["controller"]
        assert c["lane"] == 3 and c["mem_gb"] == 12 and c["cpus"] == 8 and c["ws2_shared_clap"] is True   # review P30I m3
        assert c["minutes"] == 3 * e["minutes_estimate"] and 10 <= c["minutes"] <= 600
        assert c["after"] == ["X00_devset"] + (["W30I_WS4_EVAL"] if i == "W30I_WS4_SMOKE" else []) and \
            "after_ended" not in c and all(d in stems or d in NEW for d in c["after"])
        assert "requires_pass" not in e                                    # the first lane-3 items need nothing else
        R.handler(e["type"])
        assert not any(w in txt.lower() for w in FORBIDDEN) and "/shared/" not in txt and "/home/" not in txt
        assert not re.search(r"/scratch/|/mnt/|[A-Za-z]:\\\\|final_eval|test100", txt, re.I)
    ev, sm = load("W30I_WS4_EVAL"), load("W30I_WS4_SMOKE")
    assert "after_ended" not in ev["controller"] and "after_ended" not in sm["controller"] and \
        "W30I_WS4_EVAL" in sm["controller"]["after"]           # review P30I B1: SMOKE needs EVAL PASS, not just EVAL ended
    assert ev["controller"]["priority"] < sm["controller"]["priority"]


def test_w30i_eval_is_base_d100_parity_gate():
    e = load("W30I_WS4_EVAL")
    assert e["type"] == "gen_eval" and e["gpu_contains"] == "5070" and e["dev_n"] == 100
    assert e["grid"] == [{"block": "ws4q", "models": ["base"], "cfg_scale": [1], "steps": [50], "k": [0]}]
    assert e["expected"] == {"clips": 100} == {"clips": R.design_count(e, 100)}
    sv = e["checks"]["sha_vs"]
    assert sv == {"item": "P3EL_R1_s42_u200", "model": "base", "gate": True, "prompts": D100}
    assert e["checks"]["cross_gpu"] == "X01b_ctrl_5070" and e["checks"]["dit_calls"] is True
    p3el = load("P3EL_R1_s42_u200")                  # the reference: Base k0 CFG 1 / 50 steps on the same D100 prompts
    assert "base" in p3el["grid"][0]["models"] and p3el["grid"][0]["k"] == [0] and p3el["dev_n"] == 100
    assert p3el["grid"][0]["cfg_scale"] == [1] and p3el["grid"][0]["steps"] == [50] and "prompts" not in p3el["grid"][0]
    assert set(e["score"]["metrics"]) == {"m3", "clap", "kl", "fad", "spectral"}           # every evaluation model loads


def test_w30i_smoke_is_the_ws2_recipe_unchanged_with_16gb_limits():
    e, ref = load("W30I_WS4_SMOKE"), load("P2_WS2_resume_smoke")
    assert e["type"] == ref["type"] == "train_variant"
    assert e["limits"] == {"trainer_vram_reserved_gb": 12.8, "gpu_used_gb": 13.6}
    assert 13.6e9 / 2 ** 20 / 16303 < 0.80                                  # whole-card limit < 80 % of 16303 MiB
    strip = [{k: v for k, v in x.items() if k != "evd"} for x in e["variants"]]
    assert strip == ref["variants"]                                          # recipe, rounds, resume test unchanged
    assert [x.get("evd") for x in e["variants"]] == [None, True]             # EVD of the NFT variant's final checkpoint
    assert all(set(x.get("overrides", {})) == {"rounds"} for x in e["variants"])   # nothing changed to fit 16 GB


# ---------------------------------------------------------------------------------------------------- sha_vs gate
def _manifest(root: Path, item: str, model: str, pids, gpu: str, salt: bytes = b"") -> list[dict]:
    from ext import gen as G
    rows = []
    for p in pids:
        rel = f"ext/{item}/" + G.clip_rel(model, p, 0, 1, 50)
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"RIFF" + p.encode() + salt)
        rows.append({"model": model, "prompt_id": p, "k": "0", "seed": "1", "cfg_scale": "1", "steps": "50", "path": rel,
                     "sha256": C.sha256_file(f), "gpu": gpu})
    return rows


def test_sha_vs_identical_rule():
    spec = {"item": "P3EL_R1_s42_u200", "model": "base", "prompts": D100[:3], "gate": True}
    assert R.sha_vs_identical(spec, {"compared": 3, "equal": 3})
    assert not R.sha_vs_identical(spec, {"compared": 3, "equal": 2})       # one clip differs
    assert not R.sha_vs_identical(spec, {"compared": 2, "equal": 2})       # one prompt missing on either side
    assert not R.sha_vs_identical(spec, {"compared": 0, "equal": 0})       # reference not available
    assert not R.sha_vs_identical(dict(spec, prompts=[]), {"compared": 0, "equal": 0})


class _Pol:
    def gpu_name(self):
        return "NVIDIA GeForce RTX 5070 Ti"


def _fake_gen_eval(tmp_path, monkeypatch, exp, mine_salt=b"", ref_pids=None):
    """gen_eval with generation and scoring replaced by fakes: the clips are written by _manifest (bytes = prompt id +
    salt), the reference item ext/P3EL_T has clips for ref_pids."""
    from ext import devset as DV
    from ext import gen as G
    from ext import score as S
    cfg = C.load_config(root=tmp_path)
    pids = [p for g in exp["grid"] for p in D100[:3]]
    ref = _manifest(tmp_path, "P3EL_T", "base", ref_pids if ref_pids is not None else pids, "ws3-card")
    C.write_csv(tmp_path / "ext" / "P3EL_T" / "manifest.csv", ref, list(ref[0]))
    dev = [{"sample_id": p, "gen_prompt": f"caption {p}"} for p in D100[:3]]
    calls = {"gen": 0}
    monkeypatch.setattr(DV, "dev_paths", lambda cfg, *a, **k: tmp_path / "devpaths")
    monkeypatch.setattr(DV, "load_dev", lambda paths: dev)
    monkeypatch.setattr(DV, "prompts_of", lambda d: {r["sample_id"]: r["gen_prompt"] for r in d})
    out = tmp_path / "ext" / "W30I_T"

    def gen_set(cfg, items, o, policy=None, log=None):
        calls["gen"] += 1
        rows = _manifest(tmp_path, "W30I_T", "base", [i["prompt_id"] for i in items], "ws4-card", salt=mine_salt)
        C.write_csv(Path(o) / "manifest.csv", rows, list(rows[0]))
        return Path(o) / "manifest.csv"

    def score_set(cfg, man, o, **kw):
        rows = C.read_csv(man)
        C.write_csv(Path(o) / "per_clip.csv", [dict(r, block="ws4q", m3="0.5") for r in rows], list(rows[0]) + ["block", "m3"])
        C.write_json(Path(o) / "set_metrics.json", {})

    monkeypatch.setattr(G, "gen_set", gen_set)
    monkeypatch.setattr(G, "manifest_rows", lambda man, items: C.read_csv(man))
    monkeypatch.setattr(G, "dit_ok", lambda r: True)
    monkeypatch.setattr(S, "score_set", score_set)
    out.mkdir(parents=True, exist_ok=True)
    res = R.gen_eval(cfg, exp, out, print, policy=_Pol())
    return res, C.read_json(out / "checks.json"), calls


def _exp(gate):
    sv = {"item": "P3EL_T", "model": "base", "prompts": D100[:3]}
    if gate is not None:
        sv["gate"] = gate
    return {"id": "W30I_T", "type": "gen_eval", "gpu_contains": "5070", "dev_n": 3,
            "grid": [{"block": "ws4q", "models": ["base"], "cfg_scale": [1], "steps": [50], "k": [0]}],
            "checks": {"dit_calls": True, "sha_vs": sv}, "score": {"metrics": ["m3"]}, "expected": {"clips": 3}}


@needs_gcca
def test_gen_eval_sha_vs_gate_pass_and_fail(tmp_path, monkeypatch):
    res, ck, _ = _fake_gen_eval(tmp_path / "a", monkeypatch, _exp(True))
    assert ck["sha_vs"]["compared"] == 3 == ck["sha_vs"]["equal"] and "sha_vs_identical" not in res["failed"]
    res, ck, _ = _fake_gen_eval(tmp_path / "b", monkeypatch, _exp(True), mine_salt=b"!")       # bytes differ
    assert ck["sha_vs"]["equal"] == 0 and "sha_vs_identical" in res["failed"]
    res, ck, _ = _fake_gen_eval(tmp_path / "c", monkeypatch, _exp(True), ref_pids=D100[:2])     # reference lacks one
    assert ck["sha_vs"]["compared"] == 2 and "sha_vs_identical" in res["failed"]


@needs_gcca
def test_gen_eval_sha_vs_default_stays_informational(tmp_path, monkeypatch):
    for gate in (None, False):                                                # old YAMLs (P3EL) and explicit false
        res, ck, _ = _fake_gen_eval(tmp_path / str(gate), monkeypatch, _exp(gate), mine_salt=b"!")
        assert ck["sha_vs"]["equal"] == 0 and "sha_vs_identical" not in res["failed"]


@needs_gcca
def test_gen_eval_refuses_a_non_bool_gate_before_generating(tmp_path, monkeypatch):
    for bad in ("yes", 1, None):
        e = _exp(True)
        e["checks"]["sha_vs"]["gate"] = bad
        with pytest.raises((ValueError, TypeError), match="gate"):
            _fake_gen_eval(tmp_path / str(bad), monkeypatch, e)


def test_existing_sha_vs_yaml_has_no_gate():
    assert "gate" not in load("P3EL_R1_s42_u200")["checks"]["sha_vs"]      # wave 27a item: informational as deployed


# ---------------------------------------------------------------------------------------------------- smoke via fakes
@needs_gcca
def test_w30i_smoke_yaml_through_run_smoke(tmp_path_factory, tmp_path, monkeypatch):
    """The W30I_WS4_SMOKE variants (resume test + EVD on one variant) run end to end on the real Trainer with a fake
    policy, mock reward and an EVD stub; the 12.8 / 13.6 GB checks are named from the YAML limits."""
    import reward as RW
    from ext import train_variant as TV
    base = tmp_path_factory.getbasetemp() / "ext_train_formal"
    base.mkdir(exist_ok=True)
    cfg, pol = H.formal_tree(base, monkeypatch, tmp_path)
    e = load("W30I_WS4_SMOKE")
    res = TV.run_smoke(cfg, e, C.root(cfg) / "ext" / "W30I_WS4_SMOKE", C.Log(C.root(cfg) / "w30i.log"), policy=pol,
                       reward=RW.MockReward(), evd_fn=H.EvdStub())
    ck = res["extra"]["checks"]
    assert ck["ddpo_g4_resume_restores_state"] is True and ck["nft_g4_resume_restores_state"] is True
    assert ck.get("evd_complete") is True
    assert not [k for k in ck if "_le_" in k and not re.search(r"_le_(12\.8|13\.6)gb$", k)]
