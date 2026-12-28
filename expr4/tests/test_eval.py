import json
import math

import numpy as np
import pytest

import eval as E
import eval_common as C
from synth import make_root

CFG_SMALL = {"eval": {"n_prompts": 8, "require_lock": False, "bootstrap": {"n": 200, "fad_n": 50, "seed": 1},
                      "fad": {"split_half_repeats": 3}}}


def cfg_for(root):
    import copy
    return {**copy.deepcopy(CFG_SMALL), "root": str(root)}


# ---------------------------------------------------------------- one-to-one ids
def test_check_ids_ok(tmp_path):
    ids = make_root(tmp_path)
    r = E.check_ids(cfg_for(tmp_path))
    assert r["ids"] == ids and set(r["groups"]) == {"reference", "baseline", "ddpo", "diffusion_nft"}


def test_check_ids_missing_extra_duplicate(tmp_path):
    ids = make_root(tmp_path)
    (tmp_path / "outputs" / "ddpo" / f"{ids[0]}.wav").unlink()
    import shutil
    shutil.copy(tmp_path / "outputs" / "baseline" / f"{ids[1]}.wav", tmp_path / "outputs" / "baseline" / "e4_test_999.wav")
    with pytest.raises(E.EvalError) as e:
        E.check_ids(cfg_for(tmp_path))
    msg = str(e.value)
    assert "ddpo: 1 missing" in msg and "baseline: 1 ids not in test.csv" in msg


def test_check_ids_duplicate_row_and_count(tmp_path):
    make_root(tmp_path)
    p = tmp_path / "data" / "test.csv"
    rows = C.read_csv(p)
    rows.append(dict(rows[0]))
    C.write_csv(p, rows, list(rows[0]))
    with pytest.raises(E.EvalError) as e:
        E.check_ids(cfg_for(tmp_path))
    assert "duplicate sample_id" in str(e.value) and "expected 8" in str(e.value)


def test_lock_required_and_checked(tmp_path, monkeypatch):
    make_root(tmp_path)
    cfg = cfg_for(tmp_path)
    cfg["eval"]["require_lock"] = True
    with pytest.raises(E.EvalError, match="LOCK.json is missing"):
        E.check_ids(cfg)
    (tmp_path / "data" / "LOCK.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(E, "_dataset_verify", lambda root: {"files": {"test.csv": "x"}, "counts": {"references": 8}})
    assert E.check_ids(cfg)["lock"]["verified"] == 1
    monkeypatch.setattr(E, "_dataset_verify", lambda root: {"files": {}, "counts": {}})
    with pytest.raises(E.EvalError, match="no files"):
        E.check_ids(cfg)

    def boom(root):
        raise RuntimeError("data LOCK mismatch: ['x']")
    monkeypatch.setattr(E, "_dataset_verify", boom)
    with pytest.raises(E.EvalError, match="mismatch"):
        E.check_ids(cfg)


def test_reference_sha_column_checked(tmp_path):
    ids = make_root(tmp_path)
    p = tmp_path / "data" / "test.csv"
    rows = C.read_csv(p)
    for r in rows:
        r["reference_sha256"] = C.sha256_file(tmp_path / "data" / "references" / f"{r['sample_id']}.wav")
    C.write_csv(p, rows, list(rows[0]))
    E.check_ids(cfg_for(tmp_path))
    rows[2]["reference_sha256"] = "1" * 64
    C.write_csv(p, rows, list(rows[0]))
    with pytest.raises(E.EvalError, match="reference sha256"):
        E.check_ids(cfg_for(tmp_path))


def test_audio_report_flags(tmp_path):
    import soundfile as sf
    sf.write(tmp_path / "short.wav", np.zeros((16000 * 5, 1), "float32") + 0.1, 16000)
    sf.write(tmp_path / "silent.wav", np.zeros((16000 * 10, 1), "float32"), 16000)
    assert any("duration" in e for e in E.audio_report(tmp_path / "short.wav", 10.0, 0.05)["errors"])
    assert "silent" in E.audio_report(tmp_path / "silent.wav", 10.0, 0.05)["errors"]


# ---------------------------------------------------------------- FAD
def test_frechet_closed_form_diagonal():
    rng = np.random.default_rng(0)
    d = 16
    mu1, mu2 = rng.normal(size=d), rng.normal(size=d)
    a, b = rng.uniform(.5, 3, d), rng.uniform(.5, 3, d)
    want = float(((mu1 - mu2) ** 2).sum() + ((np.sqrt(a) - np.sqrt(b)) ** 2).sum())
    got = E.frechet_distance(mu1, np.diag(a), mu2, np.diag(b))
    assert math.isclose(got, want, rel_tol=1e-10)
    assert math.isclose(E.frechet_scipy(mu1, np.diag(a), mu2, np.diag(b)), want, rel_tol=1e-8)


def test_frechet_closed_form_scaled_identity_and_zero():
    d = 5
    s = np.eye(d)
    assert E.frechet_distance(np.zeros(d), s, np.zeros(d), s) == pytest.approx(0, abs=1e-12)
    # S2 = c^2 S1 -> d^2 = |dmu|^2 + (c-1)^2 tr S1
    rng = np.random.default_rng(1)
    q = rng.normal(size=(d, d))
    s1 = q @ q.T + np.eye(d)
    c = 1.7
    mu = rng.normal(size=d)
    assert E.frechet_distance(np.zeros(d), s1, mu, c * c * s1) == pytest.approx(mu @ mu + (c - 1) ** 2 * np.trace(s1), rel=1e-9)


def test_frechet_sampled_gaussians_and_symmetry_and_scipy_agree():
    rng = np.random.default_rng(2)
    d = 6
    A = rng.normal(size=(d, d))
    cov = A @ A.T / d + 0.3 * np.eye(d)
    x = rng.multivariate_normal(np.zeros(d), cov, 400000)
    y = rng.multivariate_normal(np.ones(d), 2 * cov, 400000)
    want = d + (np.sqrt(2) - 1) ** 2 * np.trace(cov)  # mu diff^2 = d, S2 = 2 S1
    assert E.fad_from_frames(x, y) == pytest.approx(want, rel=0.02)
    assert E.fad_from_frames(x, y) == pytest.approx(E.fad_from_frames(y, x), rel=1e-9)
    dg = E.fad_diagnostics(x[:3000], y[:3000])
    assert dg["agree_with_scipy"] and dg["finite_psd_ok"] and not dg["rank_deficient"]


def test_frechet_singular_covariance_is_stable_and_real():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(50, 128))   # 50 frames, 128 dims: rank-deficient covariance
    y = rng.normal(size=(50, 128)) + 0.2
    v = E.fad_from_frames(x, y)
    assert np.isfinite(v) and v > 0
    dg = E.fad_diagnostics(x, y)
    assert dg["rank_deficient"] and dg["finite_psd_ok"] and dg["gen_cov_rank"] <= 49


def test_clipstats_matches_direct_stats():
    rng = np.random.default_rng(4)
    frames = [rng.normal(size=(10, 8)) + i * 0.1 for i in range(12)]
    cs = E.ClipStats(frames)
    mu, s = cs.stats()
    m2, s2 = E.gaussian_stats(np.concatenate(frames))
    assert np.allclose(mu, m2) and np.allclose(s, s2)
    idx = np.array([0, 0, 3, 5, 11])
    m3, s3 = E.gaussian_stats(np.concatenate([frames[i] for i in idx]))
    mu, s = cs.stats(idx)
    assert np.allclose(mu, m3) and np.allclose(s, s3)


# ---------------------------------------------------------------- KL
def test_kl_direction_and_value():
    p = np.array([[0.9, 0.05, 0.05]])
    q = np.array([[0.4, 0.3, 0.3]])
    kl_pq = float((p * np.log(p / q)).sum())
    kl_qp = float((q * np.log(q / p)).sum())
    assert abs(kl_pq - kl_qp) > 0.05
    # reference = p, generated = q  ->  KL(ref || gen)
    got = E.kl_softmax_pairs(np.log(p), np.log(q))[0]
    assert got == pytest.approx(kl_pq, rel=1e-12) and got != pytest.approx(kl_qp, rel=1e-3)
    # shift invariance of logits, zero for identical
    assert E.kl_softmax_pairs(np.log(p) + 7, np.log(q) - 3)[0] == pytest.approx(kl_pq, rel=1e-12)
    assert E.kl_softmax_pairs(np.log(p), np.log(p))[0] == pytest.approx(0, abs=1e-15)


def test_kl_matches_torch_kl_div_like_avbench():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(5)
    ref, gen = rng.normal(size=(20, 527)) * 3, rng.normal(size=(20, 527)) * 3
    t = torch.nn.functional.kl_div(torch.log_softmax(torch.tensor(gen), 1), torch.log_softmax(torch.tensor(ref), 1),
                                   reduction="none", log_target=True).sum(1).numpy()
    assert np.allclose(E.kl_softmax_pairs(ref, gen), t, rtol=1e-9, atol=1e-12)


def test_cosine_rows_scale_invariant_and_range():
    rng = np.random.default_rng(6)
    a, b = rng.normal(size=(5, 12)), rng.normal(size=(5, 12))
    c = E.cosine_rows(a, b)
    assert np.allclose(c, E.cosine_rows(3 * a, 0.2 * b)) and (np.abs(c) <= 1 + 1e-12).all()
    assert np.allclose(E.cosine_rows(a, a), 1)


# ---------------------------------------------------------------- spectral
SC = C.default_eval_cfg()["spectral"]


def test_spectral_sine_and_noise():
    sr = 48000
    t = np.arange(sr * 3) / sr
    s = 0.3 * np.sin(2 * np.pi * 1000 * t)
    m = E.spectral_metrics(s, sr, SC)
    assert m["centroid_hz"] == pytest.approx(1000, abs=60) and m["hf_ratio"] < 1e-3 and m["bw30_hz"] < 1500
    n = np.random.default_rng(0).normal(size=sr * 3) * 0.1
    m = E.spectral_metrics(n, sr, SC)
    assert m["hf_ratio"] == pytest.approx((24000 - 4000) / 24000, abs=0.02) and m["bw30_hz"] > 23000
    assert m["centroid_hz"] == pytest.approx(12000, rel=0.05)


def test_spectral_silence_is_nan_not_zero():
    m = E.spectral_metrics(np.zeros(48000), 48000, SC)
    assert all(math.isnan(v) for v in m.values())


# ---------------------------------------------------------------- the stage with stub extractors
def _stub_dispatch(cfg, name, ids, captions):
    root = C.root_of(cfg)
    rng = np.random.default_rng(0)
    d = root / "eval" / "cache" / name
    d.mkdir(parents=True, exist_ok=True)
    for g in E.group_dirs(cfg):
        shift = {"reference": 0.0, "baseline": 1.0, "ddpo": 0.5, "diffusion_nft": 0.7}[g]
        if name == "clap":
            np.savez(d / f"{g}.npz", audio_emb=rng.normal(size=(len(ids), 8)) + shift)
        else:
            np.savez(d / f"{g}.npz", vggish=rng.normal(size=(len(ids), 10, 128)) + shift,
                     passt_logits=rng.normal(size=(len(ids), 527)) * (1 + shift))
    if name == "clap":
        np.savez(d / "text.npz", text_emb=rng.normal(size=(len(ids), 8)))


def test_run_eval_end_to_end_with_stub_extractors(tmp_path, monkeypatch):
    ids = make_root(tmp_path)
    monkeypatch.setattr(E, "_dispatch", _stub_dispatch)
    # a val folder to exercise the val spectral rows
    import soundfile as sf
    for rnd in (0, 50):
        d = tmp_path / "runs" / "ddpo" / "val" / f"round_{rnd:03d}"
        d.mkdir(parents=True)
        sf.write(d / "e4_val_000.wav", 0.1 * np.random.default_rng(rnd).normal(size=(48000 * 2, 1)).astype("float32"), 48000)
    res = E.run_eval(cfg_for(tmp_path))
    out = tmp_path / "eval"
    rows = C.read_csv(out / "per_sample_metrics.csv")
    assert len(rows) == 8 * 4 and {r["model"] for r in rows} == {"baseline", "ddpo", "diffusion_nft", "reference"}
    assert all(r["kl_passt"] == "" for r in rows if r["model"] == "reference")
    sm = json.loads((out / "set_metrics.json").read_text())
    assert set(sm["models"]) == {"baseline", "ddpo", "diffusion_nft"}
    assert sm["models"]["ddpo"]["n"] == 8 and np.isfinite(sm["models"]["ddpo"]["fad"]["value"])
    assert sm["protocol"]["kl_passt"]["direction"].startswith("KL(softmax(reference)")
    assert sm["protocol"]["clap"]["scaling"] == "none" and "diffusion_nft_minus_baseline" in sm["paired_vs_baseline"]
    # mean of per-sample == set value
    mean_clap = np.mean([float(r["clap"]) for r in rows if r["model"] == "ddpo"])
    assert mean_clap == pytest.approx(sm["models"]["ddpo"]["clap"]["mean"])
    sp = C.read_csv(out / "spectral_diagnostics.csv")
    assert {r["split"] for r in sp} == {"test", "val"} and sum(r["split"] == "val" for r in sp) == 2
    assert json.loads((out / "STATUS.json").read_text())["state"] == "PASS"
    # the original wavs are untouched
    assert C.sha256_file(tmp_path / "outputs" / "ddpo" / f"{ids[0]}.wav")


def test_run_eval_refuses_bad_ids_before_any_extraction(tmp_path, monkeypatch):
    ids = make_root(tmp_path)
    (tmp_path / "outputs" / "baseline" / f"{ids[3]}.wav").unlink()
    called = []
    monkeypatch.setattr(E, "_dispatch", lambda *a, **k: called.append(1))
    with pytest.raises(E.EvalError):
        E.run_eval(cfg_for(tmp_path))
    assert not called


def test_refcache_only_needs_no_generated_audio(tmp_path, monkeypatch):
    make_root(tmp_path)
    import shutil
    shutil.rmtree(tmp_path / "outputs")
    calls = []
    monkeypatch.setattr(E, "_dispatch", lambda cfg, name, ids, caps, only=None: calls.append((name, only)))
    st = E.run_eval(cfg_for(tmp_path), refcache_only=True)
    assert st["state"] == "PASS" and st["references_cached"] == 8 and calls == [("clap", ["reference"]), ("av", ["reference"])]
    assert json.loads((tmp_path / "eval" / "STATUS.json").read_text())["part"] == "refcache"


def test_status_fail_written(tmp_path):
    ids = make_root(tmp_path)
    (tmp_path / "data" / "references" / f"{ids[0]}.wav").unlink()
    with pytest.raises(E.EvalError):
        E.run_eval(cfg_for(tmp_path), refcache_only=True)
    assert json.loads((tmp_path / "eval" / "STATUS.json").read_text())["state"] == "FAIL"
    with pytest.raises(E.EvalError):
        E.run_eval(cfg_for(tmp_path))
    assert json.loads((tmp_path / "eval" / "STATUS.json").read_text())["state"] == "FAIL"
