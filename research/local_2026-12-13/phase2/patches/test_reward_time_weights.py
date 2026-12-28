"""Tests for patches/reward_time_weights.py (destined for tnft/reward_weights.py). Run: python patches/test_reward_time_weights.py"""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from reward_time_weights import apply_reward_time_weights, time_weights  # noqa: E402
import credit_ref as CR  # noqa: E402

TAIL = {"kind": "tail", "edge_seconds": 24, "tail_weight": 0.25}


def test_absent_is_identity():
    r = torch.randn(4, 30)
    assert apply_reward_time_weights(r, None) is r


def test_unit_weight_is_identity_and_tail_scaled():
    r = torch.randn(4, 30, dtype=torch.float64)
    assert torch.equal(apply_reward_time_weights(r, {**TAIL, "tail_weight": 1.0}), r)
    y = apply_reward_time_weights(r, TAIL)
    assert torch.equal(y[:, :24], r[:, :24]) and torch.allclose(y[:, 24:], 0.25 * r[:, 24:])


def test_two_second_bins_and_batch_shape():
    r = torch.randn(8, 4, 15)
    y = apply_reward_time_weights(r, TAIL, bin_seconds=2)
    assert torch.allclose(y[..., 12:], 0.25 * r[..., 12:]) and torch.equal(y[..., :12], r[..., :12])


def test_smooth_weights_monotone_and_bounded():
    w = time_weights({"kind": "smooth", "start_seconds": 20, "min_weight": 0.25}, 30)
    assert torch.all(w[:20] == 1) and abs(float(w[-1]) - 0.25) < 1e-12
    assert torch.all(w[1:] <= w[:-1] + 1e-12)


def test_rejects_bad_specs():
    bad = [{"kind": "tail", "edge_seconds": 24}, {"kind": "tail", "edge_seconds": 24, "tail_weight": 1.5},
           {"kind": "tail", "edge_seconds": 25, "tail_weight": .5, "x": 1}, {"kind": "foo"}, "tail",
           {"kind": "smooth", "start_seconds": 29.5, "min_weight": .2}]
    for spec in bad:
        try:
            time_weights(spec, 30)
        except ValueError:
            continue
        raise AssertionError(f"accepted {spec}")
    try:
        time_weights({"kind": "tail", "edge_seconds": 25, "tail_weight": .5}, 15, bin_seconds=2)
        raise AssertionError("accepted an edge inside a 2-s bin")
    except ValueError:
        pass


def test_offsets_still_cancel_after_weighting():
    torch.manual_seed(0)
    for _ in range(50):
        r = torch.randn(4, 30, dtype=torch.float64)
        b = torch.randn(30, dtype=torch.float64)
        for method in ("standard", "double_centered"):
            w0, _ = CR.credit_weights(apply_reward_time_weights(r, TAIL), method=method)
            w1, _ = CR.credit_weights(apply_reward_time_weights(r + b, TAIL), method=method)
            assert torch.allclose(w0, w1, atol=1e-12)


def test_exploit_leverage_reduced():
    """A tail-only increase of delta per tail second moves the clip mean by 6w*delta/(24+6w) * 30/30."""
    r = torch.zeros(1, 30, dtype=torch.float64)
    d = r.clone(); d[:, 24:] += 1.0
    full = float(d.mean() - r.mean())
    wtd = float(apply_reward_time_weights(d, TAIL).mean() - apply_reward_time_weights(r, TAIL).mean())
    assert abs(full - 0.2) < 1e-12 and abs(wtd - 0.05) < 1e-12  # weighted rewards averaged over 30 bins


if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); n += 1; print("ok", k)
    print(f"ALL PASSED ({n})")
