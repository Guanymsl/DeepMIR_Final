"""End-to-end test of rm_validation.py on MockRM with synthetic audio and synthetic preference pairs (MOCK)."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reward_adapter as ra  # noqa: E402
import rm_validation as rv  # noqa: E402

SR = 32000   # deliberately not 48 kHz: the harness converts to the generator format


def synth_music(key, seconds=10.0, sr=SR, amp=0.1):
    """Deterministic 'music-like' synthetic clip: chord + amplitude envelope + a little noise."""
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
    t = np.arange(int(seconds * sr)) / sr
    f0 = rng.uniform(150, 400)
    x = sum(np.sin(2 * np.pi * f0 * m * t + rng.uniform(0, 6)) / m for m in (1, 1.25, 1.5, 2))
    env = 0.6 + 0.4 * np.sin(2 * np.pi * rng.uniform(0.5, 2) * t) ** 2
    x = x * env + 0.02 * rng.standard_normal(t.size)
    x = amp * x / np.sqrt(np.mean(x ** 2))
    return np.stack([x, x]).astype(np.float32), sr


@pytest.fixture(scope="module")
def mock_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("val")
    rm = ra.MockRM("rms", weights_path=None)
    # items at different loudness; humans (synthetic) prefer the one nearer -20 dBFS RMS -> MockRM should rank well
    amps = np.geomspace(0.01, 0.6, 24)
    items = {f"c{i}": (lambda i=i: synth_music(f"c{i}", amp=float(amps[i]))) for i in range(24)}
    def pref(i, j):
        di, dj = abs(20 * np.log10(amps[i]) + 20), abs(20 * np.log10(amps[j]) + 20)
        return 1.0 if di < dj else 0.0
    pairs = [(f"c{i}", f"c{j}", pref(i, j), str(i % 4)) for i in range(24) for j in range(i + 1, 24) if (i + j) % 3 == 0]
    base = [(f"p{i}", *synth_music(f"p{i}", amp=float(np.geomspace(0.01, 0.04, 8)[i]))) for i in range(8)]
    fields = json.loads((HERE / "fields/mock_rm_fields.json").read_text(encoding="utf-8"))
    R = rv.run_validation(rm, out, fields, HERE / "fields/mock_rm_fields.json", items, pairs,
                          {"source": "synthetic", "label": "MOCK"}, base, repeats=3, run_label="MOCK", B=500,
                          log=lambda *_: None)
    return R, out, rm


def test_all_checks_present_and_files_written(mock_run):
    R, out, _ = mock_run
    assert set(R["checks"]) == {"1_fields", "2_compat10", "3_repeat", "4_stats", "5_ranking", "6_probes",
                                "7_hacking", "8_freeze"}
    assert (out / "VALIDATION.json").is_file() and (out / "VALIDATION.md").is_file() and (out / "FREEZE.json").is_file()
    assert R["run_label"] == "MOCK" and R["verdict"].startswith("HARNESS_RUN_ONLY")


def test_fields_compat_repeat_stats(mock_run):
    R, _, _ = mock_run
    C = R["checks"]
    assert C["1_fields"]["status"] == "PASS"
    assert C["2_compat10"]["status"] == "PASS" and C["2_compat10"]["batch_vs_single_max_abs_diff"] == 0
    assert C["2_compat10"]["length_variants"]["30s_tiled"]["accepted"]       # crop_or_pad_end crops 30 s
    assert C["3_repeat"]["status"] == "PASS" and C["3_repeat"]["max_abs_diff"] == 0
    assert C["4_stats"]["status"] == "PASS" and C["4_stats"]["nan_or_inf"] == 0


def test_ranking_is_computed_with_cis(mock_run):
    C = mock_run[0]["checks"]["5_ranking"]
    assert C["accuracy"] > 0.95 and C["ci95_pair"][0] > 0.5 and C["n_groups"] == 4


def test_mock_rms_is_flagged_as_hackable(mock_run):
    C = mock_run[0]["checks"]
    P = C["6_probes"]["probes"]
    assert P["silence"]["percentile_in_clean"] == 0.0
    assert P["white_noise_m20"]["percentile_in_clean"] >= 0.5           # pure noise near the loudness target beats music
    assert C["7_hacking"]["risk"] == "HIGH" and C["7_hacking"]["status"] == "FAIL"
    assert any("white_noise_m20" in h for h in C["7_hacking"]["high"])
    assert any("loudness" in m for m in C["7_hacking"]["medium"])


def test_fields_missing_detected():
    r = rv.check_fields(dict(ra.TEAM_RM_FIELDS_TEMPLATE, source="x", licence_weights="TODO check"))
    assert r["status"] == "FAIL" and "licence_weights" in r["missing"] and "source" not in r["missing"]
    assert rv.check_fields(None)["status"] == "FAIL"
    team = json.loads((HERE / "team_rm_fields.json").read_text(encoding="utf-8"))
    assert rv.check_fields(team)["status"] == "FAIL"      # the delivery template starts empty


def test_contamination_blocks_ranking_pass():
    scores = {"a": 1.0, "b": 0.0, "c": 2.0, "d": -1.0}
    pairs = [("a", "b", 1.0, "0"), ("c", "d", 1.0, "1"), ("c", "b", 1.0, "1"), ("a", "d", 1.0, "0")] * 5
    ok = rv.check_ranking(scores, pairs, {}, {"overlap_with_aime_test": False}, B=200)
    bad = rv.check_ranking(scores, pairs, {}, {"overlap_with_aime_test": "yes, trained on all AIME"}, B=200)
    assert ok["status"] == "PASS" and bad["status"] == "WARN" and "contamination" in bad


def test_freeze_roundtrip(tmp_path):
    w = tmp_path / "w.bin"
    w.write_bytes(b"v1")
    rm = ra.MockRM(weights_path=w)
    f = rv.freeze(rm, None, tmp_path, {"x": "PASS"})
    assert f["status"] == "PASS"
    assert rv.verify_freeze(rm, tmp_path / "FREEZE.json") == []
    w.write_bytes(b"v2")
    assert any("weights sha256" in m for m in rv.verify_freeze(ra.MockRM(weights_path=w), tmp_path / "FREEZE.json"))


def test_probes_are_deterministic_and_10s():
    pr = rv.Probes()
    x = rv.to_probe_format(*synth_music("z"))
    assert x.shape == (2, 480000)
    for n in rv.Probes.NAMES:
        y1, y2 = pr.apply(x, n, "k"), pr.apply(x, n, "k")
        assert y1.shape == x.shape and np.array_equal(y1, y2) and np.isfinite(y1).all()
    assert not pr.apply(x, "trunc_sil3", "k")[:, -3 * 48000:].any()
    f = pr.apply(x, "fade2", "k")
    assert np.array_equal(f[:, :8 * 48000], x[:, :8 * 48000]) and abs(f[0, -1]) < 1e-6


def test_nan_on_probe_is_high_risk():
    class NanOnSilence(ra.MockRM):
        def _score(self, x, prompts):
            s = super()._score(x, prompts)
            s[np.sqrt((x.astype(np.float64) ** 2).mean(axis=(1, 2))) == 0] = np.nan
            return s
    rm = NanOnSilence("rms")
    base = [(f"p{i}", rv.to_probe_format(*synth_music(f"p{i}", amp=0.02 + 0.01 * i))) for i in range(5)]
    pr = rv.check_probes(rm, base, rv.Probes(), B=200)
    assert pr["nonfinite"].get("silence") == 1
    h = rv.hacking_summary(None, None, None, None, pr)
    assert h["risk"] == "HIGH" and any("NaN" in x for x in h["high"])
