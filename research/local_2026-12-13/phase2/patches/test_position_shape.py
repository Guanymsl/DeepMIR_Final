"""Tests for the normalization="position_shape" candidate (patches/credit_position_shape.py).
Run: python patches/test_position_shape.py  (pytest-compatible function names; no pytest needed)."""
import importlib.util
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
B = HERE.parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


NEW = load("credit_new", HERE / "credit_position_shape.py")
OLD = load("credit_old", HERE / "credit_HEAD_9ad3b1f.py")
torch.manual_seed(0)


def loc(mod, r, norm, **kw):
    return mod.credit_weights(r, method="double_centered", normalization=norm, **kw)


def test_constraints_exact():
    for G in (2, 4, 8):
        for _ in range(20):
            r = torch.randn(G, 30, dtype=torch.float64) * torch.rand(30, dtype=torch.float64) * 3
            L = loc(NEW, r, "position_shape")[1]["local_advantage"]
            assert L.sum(1).abs().max() < 1e-10 and L.sum(0).abs().max() < 1e-10


def test_same_rms_as_global():
    for _ in range(20):
        r = torch.randn(4, 30, dtype=torch.float64)
        a = loc(NEW, r, "position_shape")[1]["local_advantage"]
        g = loc(NEW, r, "global")[1]["local_advantage"]
        assert abs(a.square().mean().sqrt() - g.square().mean().sqrt()) < 1e-10


def test_constant_variance_reduces_to_A6():
    base = 0.5 * torch.tensor([1., 1., -1., -1.], dtype=torch.float64)[:, None]  # orthogonal to signs
    signs = torch.tensor([1., -1., 1., -1.], dtype=torch.float64)[:, None]
    c = torch.where(torch.rand(30) < 0.5, 1.0, -1.0).double()
    r = base + signs * c  # identical per-position variance at every second
    a = loc(NEW, r, "position_shape")[1]["local_advantage"]
    g = loc(NEW, r, "global")[1]["local_advantage"]
    assert torch.allclose(a, g, atol=1e-10)


def test_partial_mask_rejected():
    r = torch.randn(4, 30, dtype=torch.float64)
    m = torch.ones(4, 30, dtype=torch.bool)
    m[0, 25:] = False
    try:
        NEW.credit_weights(r, m, method="double_centered", normalization="position_shape")
    except ValueError:
        return
    raise AssertionError("partial mask accepted")


def test_lambda_zero_equals_standard():
    r = torch.randn(4, 30, dtype=torch.float64)
    w0 = NEW.credit_weights(r, method="standard")[0]
    w1 = loc(NEW, r, "position_shape", strength=0.0)[0]
    assert torch.allclose(w0, w1)


def test_affine_invariance():
    r = torch.randn(4, 30, dtype=torch.float64)
    a = loc(NEW, r, "position_shape")[1]["local_advantage"]
    b = loc(NEW, 3.7 * r - 1.2, "position_shape")[1]["local_advantage"]
    # exact up to the 1e-4 epsilon in the global denominator (relative effect ~1e-4 / std(R))
    assert (a - b).abs().max() < 5e-3 * a.abs().max()


def test_small_denominator_bounded():
    r = torch.randn(4, 30, dtype=torch.float64)
    r[:, 26:] = r[:1, 26:]  # four identical samples at the last four seconds: zero variance there
    L = loc(NEW, r, "position_shape")[1]["local_advantage"]
    old = loc(OLD, r, "position")[1]["local_advantage"]
    assert torch.isfinite(L).all()
    ratio = (L.abs().max() / L.square().mean().sqrt()).item()
    assert ratio < 6, ratio
    # Known trade-off (see math/P0_position_normalization.md, Prop. 4): with the global scale,
    # A6 at lambda=1 gives zero total advantage where all samples agree (a_i + l_it = 0);
    # any per-position rescaling, the repository's "position" included, loses that identity.
    ag = loc(NEW, r, "global")[1]["global_advantage"][:, None]
    g = loc(NEW, r, "global")[1]["local_advantage"]
    assert (ag + g)[:, 26:].abs().max() < 1e-8
    assert (ag + L)[:, 26:].abs().max() > 1e-3 and (ag + old)[:, 26:].abs().max() > 1e-3


def test_other_branches_unchanged():
    for _ in range(10):
        r = torch.randn(4, 30, dtype=torch.float64)
        for norm in ("global", "position"):
            for m in ("double_centered", "global_preserving", "clip_centered"):
                a = NEW.credit_weights(r, method=m, normalization=norm)[0]
                b = OLD.credit_weights(r, method=m, normalization=norm)[0]
                assert torch.equal(a, b)


def test_logged_groups_tail_energy_lower():
    d = json.loads((B / "codex_independent_audit/advanced_2026-12-12/cluster_development_and_rollouts.json").read_text(encoding="utf-8"))["rollouts"]
    tf_new, tf_a6 = [], []
    for v in d.values():
        if v["config"].get("prompts_per_update"):
            continue
        for g in v["early"][:4]:
            r = torch.tensor(g["r"], dtype=torch.float64)
            for mod, norm, out in ((NEW, "position_shape", tf_new), (NEW, "global", tf_a6)):
                L = loc(mod, r, norm)[1]["local_advantage"]
                e = L.square()
                out.append((e[:, 24:].sum() / e.sum()).item())
    mn, ma = sum(tf_new) / len(tf_new), sum(tf_a6) / len(tf_a6)
    assert mn < ma - 0.08, (mn, ma)


if __name__ == "__main__":
    names = [k for k in dir() if k.startswith("test_")]
    for k in names:
        globals()[k]()
        print("ok", k)
    print(f"ALL PASSED ({len(names)}/{len(names)})")
