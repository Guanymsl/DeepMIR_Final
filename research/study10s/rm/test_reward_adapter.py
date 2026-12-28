"""Unit tests for reward_adapter.py (MockRM + synthetic audio only; no model weights, no GPU)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reward_adapter as ra  # noqa: E402

SR = 48000


def tone(seconds=10.0, sr=SR, amp=0.1, freq=440.0, channels=2, phase=0.0):
    t = np.arange(int(round(seconds * sr))) / sr
    x = amp * np.sin(2 * np.pi * freq * t + phase)
    return np.repeat(x[None], channels, 0).astype(np.float32)


def batch(*clips):
    return np.stack(clips)


def test_score_shape_dtype_and_order():
    rm = ra.MockRM("rms")
    x = batch(tone(amp=0.1), tone(amp=0.01), tone(amp=0.3))
    s = rm.score(x, SR)
    assert s.shape == (3,) and s.dtype == np.float64 and np.isfinite(s).all()
    # target -20 dBFS: amp 0.1 sine = -23 dBFS is closest
    assert s.argmax() == 0


def test_torch_input_accepted_and_equal_to_numpy():
    rm = ra.MockRM("rms")
    x = batch(tone(), tone(amp=0.05))
    assert np.array_equal(rm.score(x, SR), rm.score(torch.from_numpy(x), SR))


def test_deterministic_repeat_and_seeded_random():
    for mode in ("rms", "seeded_random"):
        rm = ra.MockRM(mode, seed=3)
        x = batch(tone(), tone(freq=220.0), tone(amp=0.2))
        runs = np.stack([rm.score(x, SR) for _ in range(4)])
        assert np.abs(runs - runs[0]).max() == 0
    a = ra.MockRM("seeded_random", seed=3).score(batch(tone()), SR)
    b = ra.MockRM("seeded_random", seed=4).score(batch(tone()), SR)
    assert a[0] != b[0]                       # seed matters
    rm = ra.MockRM("seeded_random", seed=3)
    assert rm.score(batch(tone(), tone(freq=220.0)), SR)[0] == rm.score(batch(tone()), SR)[0]  # batch-invariant


def test_preprocess_resample_mono_stereo_lengths():
    cfg = ra.PreprocessConfig(target_sr=16000, channels="mono", duration_s=10.0)
    y, rep = ra.preprocess(batch(tone()), SR, cfg)
    assert y.shape == (1, 1, 160000) and rep[0]["padded_samples"] == 0
    cfg2 = ra.PreprocessConfig(target_sr=24000, channels="stereo", duration_s=10.0)
    y2, _ = ra.preprocess(batch(tone(channels=1)), SR, cfg2)
    assert y2.shape == (1, 2, 240000) and np.array_equal(y2[0, 0], y2[0, 1])
    with pytest.raises(ValueError):
        ra.preprocess(np.zeros((1, 3, SR), np.float32), SR, cfg2)      # 3 channels refused for stereo


def test_crop_pad_rules():
    short, long = batch(tone(9.5)), batch(tone(10.5))
    end = ra.PreprocessConfig(target_sr=SR, channels="mono", duration_s=10.0, crop_pad="crop_or_pad_end")
    y, rep = ra.preprocess(short, SR, end)
    assert y.shape[-1] == 10 * SR and rep[0]["padded_samples"] == SR // 2 and not y[0, 0, -10:].any()
    y, rep = ra.preprocess(long, SR, end)
    assert y.shape[-1] == 10 * SR and rep[0]["cropped_samples"] == SR // 2
    assert np.array_equal(y[0, 0], tone(10.5)[0, :10 * SR])            # keeps the first 10 s
    cen = ra.PreprocessConfig(target_sr=SR, channels="mono", duration_s=10.0, crop_pad="center_crop_or_pad")
    y, _ = ra.preprocess(long, SR, cen)
    assert np.array_equal(y[0, 0], tone(10.5)[0, SR // 4:SR // 4 + 10 * SR])
    rej = ra.PreprocessConfig(target_sr=SR, channels="mono", duration_s=10.0, crop_pad="reject")
    ra.preprocess(batch(tone(10.0)), SR, rej)
    with pytest.raises(ValueError):
        ra.preprocess(short, SR, rej)


def test_nonfinite_input_and_bad_shapes_refused():
    rm = ra.MockRM()
    x = batch(tone())
    x[0, 0, 5] = np.nan
    with pytest.raises(ValueError):
        rm.score(x, SR)
    with pytest.raises(ValueError):
        rm.score(tone(), SR)                   # [C, T] is not a batch
    with pytest.raises(ValueError):
        rm.score(batch(tone()), 0)


def test_loudness_normalisation_equalises_lufs():
    cfg = ra.PreprocessConfig(target_sr=SR, channels="stereo", loudness_norm=True, target_lufs=-23.0)
    y, rep = ra.preprocess(batch(tone(amp=0.02), tone(amp=0.4)), SR, cfg)
    bs = ra._loudness_module()
    lufs = [bs.integrated_loudness(c.T.astype(np.float64), SR) for c in y]
    assert all(abs(v + 23.0) < 0.05 for v in lufs)
    rm = ra.MockRM("rms", preprocess_cfg=cfg)        # rms reward becomes loudness-invariant
    s = rm.score(batch(tone(amp=0.02), tone(amp=0.4)), SR)
    assert abs(s[0] - s[1]) < 1e-3
    y, rep = ra.preprocess(np.zeros((1, 2, 10 * SR), np.float32), SR, cfg)
    assert rep[0]["silent"] and not y.any()                # silence untouched and flagged


def test_info_contains_sha256_and_preprocess(tmp_path):
    w = tmp_path / "w.bin"
    w.write_bytes(b"fake weights")
    rm = ra.MockRM(weights_path=w)
    info = rm.info()
    import hashlib
    assert info["weights_sha256"] == hashlib.sha256(b"fake weights").hexdigest()
    assert info["preprocess"]["target_sr"] == 16000 and info["preprocess"]["duration_s"] == 10.0
    assert info["label"] == "SYNTHETIC" and info["main_line_allowed"] is False
    assert info["determinism"]["scope"].startswith("per score() call")
    json.dumps(info)                                       # serialisable for run records
    d = tmp_path / "d"
    d.mkdir()
    (d / "a.bin").write_bytes(b"1")
    assert ra.weights_sha256(d) == ra.weights_sha256(d)    # directory hash is stable


def test_team_rm_m3_refuses_without_checkout(monkeypatch, tmp_path):
    # TeamRM = delivered M3 (Robust_RM). Without a Robust_RM checkout it must refuse, never fall back.
    monkeypatch.delenv("ROBUST_RM_REPO", raising=False)
    with pytest.raises(FileNotFoundError):
        ra.TeamRM()
    with pytest.raises(FileNotFoundError):
        ra.TeamRM(repo=tmp_path)
    assert ra.TeamRM.label == "MAIN" and ra.TeamRM.prompt_conditioned
    assert ra.M3_SHA256.startswith("07e44165") and ra.M3_COMMIT.startswith("087c9469")
    assert set(ra.TEAM_RM_FIELDS_TEMPLATE) >= {"training_data", "licence_weights", "weights_sha256"}


def test_official_first_30s_rule():
    # Robust_RM read_wave semantics (adapter revision 2): never pad, keep at most the first 30 s.
    off = ra.PreprocessConfig(target_sr=SR, channels="stereo", duration_s=10.0, crop_pad="official_first_30s")
    for secs in (9.9, 10.0, 10.1, 30.0):
        x = batch(tone(secs))
        y, rep = ra.preprocess(x, SR, off)
        assert np.array_equal(y, x) and rep[0]["padded_samples"] == 0 and rep[0]["cropped_samples"] == 0
    y, rep = ra.preprocess(batch(tone(35.0)), SR, off)
    assert y.shape[-1] == 30 * SR and rep[0]["cropped_samples"] == 5 * SR
    assert np.array_equal(y[0], tone(35.0)[:, :30 * SR])                 # keeps the first 30 s
    rej = ra.PreprocessConfig(target_sr=SR, channels="stereo", duration_s=10.0, crop_pad="reject")
    x = batch(tone(10.0))
    assert np.array_equal(ra.preprocess(x, SR, off)[0], ra.preprocess(x, SR, rej)[0])   # 10.0 s: identical


def test_team_rm_microbatch_makes_scores_batch_invariant():
    # Fake TeamRM (no checkout): _score depends on the batch it is given, like CUDA fp16 kernels do.
    tr = ra.TeamRM.__new__(ra.TeamRM)
    ra.RewardAdapter.__init__(tr, ra.PreprocessConfig(target_sr=SR, channels="stereo", duration_s=10.0,
                                                      crop_pad="official_first_30s"))
    tr.modules = lambda: []
    tr._score = lambda x, prompts: x.mean(axis=(1, 2)) + 1e-3 * len(x)
    x = batch(tone(amp=.1), tone(amp=.2), tone(amp=.3), tone(amp=.4), tone(amp=.5))
    p = list("abcde")
    tr.microbatch = 0                                                    # revision 1: whole batch
    assert not np.array_equal(tr.score(x, SR, p), np.concatenate([tr.score(x[i:i + 1], SR, p[i:i + 1]) for i in range(5)]))
    for m in (1, 2):
        tr.microbatch = m
        s = tr.score(x, SR, p)
        assert len(tr.last_reports) == 5
        if m == 1:
            assert np.array_equal(s, np.concatenate([tr.score(x[i:i + 1], SR, p[i:i + 1]) for i in range(5)]))
    tr.microbatch = 1
    with pytest.raises(ValueError):
        tr.score(x, SR, p[:4])
    with pytest.raises(ValueError):
        tr.score(x, SR, None)                                            # prompt-conditioned


@pytest.mark.skipif(sys.platform == "win32", reason="pipes + select: Linux only (cluster)")
def test_team_rm_subprocess_fails_loudly_when_server_cannot_start(monkeypatch, tmp_path):
    # The real m3_score_server.py under this interpreter: TeamRM refuses the empty checkout -> client raises.
    monkeypatch.setenv("ROBUST_RM_REPO", str(tmp_path))
    with pytest.raises(RuntimeError, match="failed to start"):
        ra.TeamRMSubprocess(server_python=sys.executable, startup_timeout_s=300)
    with pytest.raises(FileNotFoundError):
        ra.TeamRMSubprocess(server_python=str(tmp_path / "no_python"))
    monkeypatch.setenv("TEAM_RM_TRANSPORT", "socket")
    with pytest.raises(ValueError):
        ra.build_adapter("team")


def test_team_rm_m3_refuses_wrong_checkpoint(monkeypatch, tmp_path):
    (tmp_path / "score.py").write_text("")
    (tmp_path / "study/checkpoints").mkdir(parents=True)
    (tmp_path / "study/checkpoints/M3_best.pt").write_bytes(b"not the M3 checkpoint")
    with pytest.raises(ValueError):
        ra.TeamRM(repo=tmp_path)


def test_old_rm_is_reference_only_with_injected_scorer():
    class FakeScorer:                                      # mimics gcca RewardScorer.score_audio
        sha256 = ra.OLD_RM_SHA256

        def score_audio(self, wave, sr):
            n = math.ceil(wave.shape[-1] / sr - 1e-6)
            r = torch.arange(n).float()
            return r, float(r.mean()), torch.ones(n, dtype=torch.bool)

    rm = ra.OldAIMEMertRM(scorer=FakeScorer())
    assert rm.label == "REFERENCE_ONLY" and not rm.info()["main_line_allowed"]
    assert rm.preprocess_cfg.target_sr == 24000 and rm.preprocess_cfg.channels == "mono"
    s = rm.score(batch(tone(), tone()), SR)
    assert np.allclose(s, 4.5)                             # mean of 0..9 = whole-clip R over 10 bins
    assert rm.info()["weights_sha256"] == ra.OLD_RM_SHA256


def test_eval_mode_enforced():
    class Net(ra.MockRM):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(0.5))

        def modules(self):
            return [self.net]
    rm = Net()
    rm.net.train()
    with pytest.raises(RuntimeError):
        rm.score(batch(tone()), SR)
    rm.net.eval()
    rm.score(batch(tone()), SR)


def test_bridge_broadcasts_scalar_to_10_bins_and_taps_caption():
    rm = ra.MockRM("rms")
    bridge = ra.TrainRewardBridge(rm, 10.0)
    x = torch.from_numpy(batch(tone(amp=0.1), tone(amp=0.3)))
    out = bridge(x, sample_rate=SR)
    assert out.values.shape == (2, 10) and out.mask.all()
    assert torch.allclose(out.values[:, 0], torch.tensor(rm.score(x, SR), dtype=torch.float32))
    assert (out.values == out.values[:, :1]).all()
    with pytest.raises(ValueError):
        bridge(torch.from_numpy(batch(tone(30.0))), sample_rate=SR)      # a 30-s clip is refused
    cond = ra.MockRM("seeded_random", prompt_conditioned=True)
    tap = ra.CaptionTap()
    b2 = ra.TrainRewardBridge(cond, 10.0, tap)
    with pytest.raises(RuntimeError):
        b2(x[:1], sample_rate=SR)
    tap.caption = "a calm piano piece"
    v1 = b2(x[:1], sample_rate=SR).values[0, 0]
    tap.caption = "loud metal"
    v2 = b2(x[:1], sample_rate=SR).values[0, 0]
    assert v1 != v2                                        # the tapped caption reaches the RM


def test_build_adapter_names():
    assert isinstance(ra.build_adapter("mock"), ra.MockRM)
    assert ra.build_adapter("mock_random").mode == "seeded_random"
    with pytest.raises(FileNotFoundError):
        ra.build_adapter("team", repo="/nonexistent_robust_rm")
    with pytest.raises(ValueError):
        ra.build_adapter("nonsense")


def test_scoring_leaves_trainer_rng_and_flags_untouched():
    import random
    rm = ra.MockRM("seeded_random")
    torch.manual_seed(123); np.random.seed(5); random.seed(7)
    ref = (torch.rand(3), np.random.rand(3), random.random())
    torch.manual_seed(123); np.random.seed(5); random.seed(7)
    rm.score(batch(tone()), SR)
    got = (torch.rand(3), np.random.rand(3), random.random())
    assert torch.equal(ref[0], got[0]) and np.array_equal(ref[1], got[1]) and ref[2] == got[2]
    assert not torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic is False                # restored
