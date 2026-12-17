"""Unit tests for r0body_train.py (run: TNFT_CODE=<training code root> python test_r0body.py).
Uses the real tnft.credit.credit_weights from the training code (read-only import)."""
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ["TNFT_CODE"]); sys.path.insert(0, str(HERE))
import tnft.credit as credit  # noqa: E402
import r0body_train as L  # noqa: E402

G, T = 4, 30


def masses():
    yield None
    yield credit.frame_mass(T, 750, duration=30.0, bin_seconds=1).expand(G, T)   # equal frame counts per bin
    yield credit.frame_mass(T, 300, duration=30.0, bin_seconds=1).expand(G, T)


def test_unequal_mass_rejected():
    for mass in (credit.frame_mass(T, 323, duration=30.0, bin_seconds=1).expand(G, T),
                 torch.rand(G, T, dtype=torch.float64) + 0.5):
        try:
            L.r0_body(torch.randn(G, T), torch.ones(G, T, dtype=torch.bool), mass, credit.normalized_mass)
            raise AssertionError("unequal mass must be rejected")
        except ValueError:
            pass


def test_transform_and_credit():
    g = torch.Generator().manual_seed(0)
    n = 0
    for mass in masses():
        for trial in range(50):
            r = torch.randn(G, T, generator=g, dtype=torch.float64) * 0.5 + torch.randn(G, 1, generator=g, dtype=torch.float64)
            mask = torch.ones(G, T, dtype=torch.bool)
            q = credit.normalized_mass(mask, mass)
            r0 = L.r0_body(r, mask, mass, credit.normalized_mass)
            assert torch.equal(r0[:, :24], r[:, :24])                       # body unchanged
            assert torch.allclose(r0[:, 24:], r0[:, 24:25].expand(G, 6))    # tail constant per row
            R = (q.to(r0.dtype) * r0).sum(-1)
            B = (q[:, :24] * r[:, :24]).sum(-1) / q[:, :24].sum(-1)
            assert torch.allclose(R, B, atol=1e-12)                          # clip mean == q-weighted body mean
            for method in ("double_centered", "clip_centered", "standard"):
                kw = dict(method=method, strength=1.0, adv_clip=5.0, mapping="clip")
                w_full, _ = credit.credit_weights(r0, mask, mass, **kw)
                w_glob, _ = credit.credit_weights(r0, mask, mass, **dict(kw, method="standard"))
                if method == "double_centered":
                    # tail frames carry only the global credit: local credit at the tail is exactly 0
                    assert torch.allclose(w_full[:, 24:], w_glob[:, 24:], atol=1e-12), (mass is None, trial)
            n += 1
    return n


def test_wrapper():
    orig = L.install(credit)
    try:
        g = torch.Generator().manual_seed(1)
        r = torch.randn(G, T, generator=g, dtype=torch.float64)
        mask = torch.ones(G, T, dtype=torch.bool)
        w1, s1 = credit.credit_weights(r, mask, None, method="double_centered", strength=1.0, adv_clip=5.0, mapping="clip")
        w2, _ = orig(L.r0_body(r, mask, None, credit.normalized_mass), mask, None, method="double_centered", strength=1.0,
                     adv_clip=5.0, mapping="clip")
        assert torch.equal(w1, w2)
        assert s1.get("reward_transform") == L.TRANSFORM
        try:
            credit.credit_weights(r, torch.ones(G, T, dtype=torch.bool).index_fill_(1, torch.tensor([3]), False), None,
                                  method="double_centered")
            raise AssertionError("incomplete rewards must be rejected")
        except ValueError:
            pass
        try:
            credit.credit_weights(torch.randn(G, 15), None, None, method="double_centered")
            raise AssertionError("wrong bin count must be rejected")
        except ValueError:
            pass
    finally:
        credit.credit_weights = orig


def test_train_binding():
    """train.py imports credit_weights at module level: the wrapper must be installed before train.py runs."""
    src = (Path(os.environ["TNFT_CODE"]) / "scripts" / "train.py").read_text()
    assert "from tnft.credit import credit_weights" in src
    assert src.count("credit_weights(") >= 1      # every call site uses the module-level bound name


if __name__ == "__main__":
    n = test_transform_and_credit(); test_unequal_mass_rejected(); test_wrapper(); test_train_binding()
    print(f"r0body tests PASS ({n} transform/credit cases, unequal-mass rejection, wrapper, train.py binding)")
