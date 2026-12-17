"""XS_smoke_train handler (ext/train_variant.run_smoke) with the committed YAML on the CPU fake policy + mock reward:
the GPU smoke's code path runs end to end before it reaches the cluster. NOT results."""
import pytest
import yaml

import test_ext_train_helpers as H

pytestmark = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")

import common as C  # noqa: E402
import reward as RW  # noqa: E402


def test_xs_smoke_train_yaml_runs_on_cpu(tmp_path, monkeypatch):
    from ext import train_variant as TV
    (tmp_path / "cache").mkdir()
    cfg, pol = H.formal_tree(tmp_path / "cache", monkeypatch, tmp_path / "t")
    exp = yaml.safe_load((TV.HERE / "experiments" / "XS_smoke_train.yaml").read_text(encoding="utf-8"))
    out = C.root(cfg) / "ext" / "XS_smoke_train"
    before = H.snapshot(C.root(cfg) / "runs")
    evd = H.EvdStub()
    res = TV.run(cfg, exp, out, policy=pol, reward=RW.MockReward(), evd_fn=evd)
    assert res["state"] == "PASS", res["failed"]
    assert res["counts"] == res["expected"] and res["failed"] == []
    checks = res["extra"]["checks"]
    assert checks["ddpo_mix_resume_restores_state"] and checks["nft_mix_resume_restores_state"]
    assert checks["gradbank_pass"] and checks["evd_complete"]
    assert res["counts"]["nft_mix"]["generated_samples"] == 24 and res["counts"]["ddpo_g32"]["generated_samples"] == 32
    assert len(evd.calls) == 1 and evd.calls[0]["spec"] == "ext:XS_smoke_train:r003"
    rep = C.read_json(out / "SMOKE_REPORT.json")
    assert set(rep["variants"]) == {v["name"] for v in exp["variants"]}
    assert rep["variants"]["nft_mix"]["group_sizes"] == [8, 8, 8]
    assert C.read_json(out / "STATUS.json")["state"] == "PASS"
    assert H.snapshot(C.root(cfg) / "runs") == before
