"""A8 joint-constrained temporal credit (PLAN_V2 sec. 2.2-2.4) and the pre-A8 regression.

For "clip" and "joint" the weights are affine in the credit: c = (w - 1/2) * 2 * adv_clip.
"""
import hashlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

import tnft.credit as credit_module
from tnft.credit import credit_weights, frame_map, frame_mass, joint_projection

ROOT = Path(__file__).resolve().parents[1]
# sha256 of `git show 89da052:tnft/credit.py`, the snapshot jobs 1401-1403 run from. Update it
# (and train.py's REVIEWED_PARENTS) only after reviewing a change outside the A8 markers.
SNAPSHOT_SHA256 = "832ecb0c836befe8ad40b6f93d6d9bed3bc4b7d0b7339dd60b31238a03a7549f"
CLIP = 5.
OTHER_CENTRINGS = ("clip_centered", "global_preserving", "group_centered", "direct_additive", "direct")


def credit_of(w):
    return (w.double() - .5) * 2 * CLIP


def make_rewards(seed, G=4, T=30, dtype=torch.float64, spread=1., trend=2.4, level=.2):
    # A small whole-clip spread (level) relative to the per-second spread makes clipping bind.
    g = torch.Generator().manual_seed(seed)
    base = level * torch.randn(G, 1, generator=g, dtype=torch.float64)
    noise = spread * torch.randn(G, T, generator=g, dtype=torch.float64)
    drift = torch.linspace(0, -trend, T, dtype=torch.float64) * torch.rand(G, 1, generator=g, dtype=torch.float64)
    return (base + noise + drift).to(dtype)


def scattered_mask(seed, G, T=30, holes=3):
    # Equal valid counts keep sum_i M_i a_i = 0 (balanced); the invalid positions differ.
    g = torch.Generator().manual_seed(seed)
    mask = torch.ones(G, T, dtype=torch.bool)
    for i in range(G):
        mask[i, torch.randperm(T, generator=g)[:holes]] = False
    return mask


def setting(name, seed, G):
    if name == "uniform":
        return None, None
    if name == "frames":  # non-uniform bin mass, row-independent, as train.py passes it
        return None, frame_mass(30, 101).double().expand(G, 30)
    if name == "masked":
        return scattered_mask(seed, G), None
    raise ValueError(name)


def joint(r, mask=None, mass=None, method="double_centered", strength=1.):
    return credit_weights(r, mask, mass, method=method, strength=strength, mapping="joint")


def raw_mass(mask, mass, G, T=30):
    raw = torch.ones(G, T, dtype=torch.float64) if mass is None else mass.double().clone()
    return raw if mask is None else raw * mask


# ---------------------------------------------------------------- identities with A3 / A6


@pytest.mark.parametrize("dtype,atol", [(torch.float64, 1e-12), (torch.float32, 1e-6)])
@pytest.mark.parametrize("G", [2, 4, 8, 16])
@pytest.mark.parametrize("name", ["uniform", "frames"])
def test_lambda_zero_is_standard(dtype, atol, G, name):
    # Full masks only: with masks a 1^T itself breaks the per-second zero-sum.
    mask, mass = setting(name, G, G)
    r = make_rewards(G, G, dtype=dtype)
    w, stats = joint(r, mask, mass, strength=0.)
    w3, _ = credit_weights(r, mask, mass, method="standard", mapping="clip")
    assert w.dtype == w3.dtype == dtype and not stats["joint_fallback"]
    assert torch.allclose(w, w3, atol=atol, rtol=0)


@pytest.mark.parametrize("dtype,atol", [(torch.float64, 1e-12), (torch.float32, 1e-6)])
@pytest.mark.parametrize("name", ["uniform", "frames"])
def test_without_saturation_equals_clipped_A6(dtype, atol, name):
    for seed in range(5):
        mask, mass = setting(name, seed, 4)
        r = make_rewards(seed, dtype=dtype, spread=.15, trend=.3, level=1.)
        w6, _ = credit_weights(r, mask, mass, method="double_centered", mapping="clip")
        assert ((w6 > 1e-6) & (w6 < 1 - 1e-6)).all(), "test input must not saturate"
        for method in ("double_centered", "clip_centered"):
            w, stats = joint(r, mask, mass, method=method)
            assert not stats["joint_fallback"] and stats["joint_converged"]
            assert torch.allclose(w, w6, atol=atol, rtol=0)


@pytest.mark.parametrize("name", ["uniform", "frames", "masked"])
@pytest.mark.parametrize("strength", [1., 3.])
def test_proposition_12_every_centring_projects_to_A8(name, strength):
    # A6 - A5 (and the other centrings' differences) are row + column shifts, i.e. normal to
    # the affine set in the mass-weighted metric, so all project to the same point.
    for seed in range(4):
        mask, mass = setting(name, seed, 4)
        r = make_rewards(seed)
        ref, stats = joint(r, mask, mass, strength=strength)
        assert float(stats["joint_presaturation"]) > 0 and not stats["joint_fallback"]
        for method in OTHER_CENTRINGS:
            w, other = joint(r, mask, mass, method=method, strength=strength)
            assert not other["joint_fallback"]
            assert (credit_of(w) - credit_of(ref)).abs().max() < 1e-9, method


def test_saturated_update_differs_from_clip_and_restores_zero_sum():
    r = make_rewards(0)
    w, stats = joint(r, strength=3.)
    w6, _ = credit_weights(r, method="double_centered", strength=3., mapping="clip")
    assert float(stats["joint_presaturation"]) > 0
    clip_columns = credit_of(w6).sum(0).abs().max()
    assert clip_columns > .1 and torch.isclose(clip_columns, stats["joint_clip_column_violation"])
    assert credit_of(w).sum(0).abs().max() < 1e-8
    assert 0 < float(stats["joint_changed_fraction"]) <= 1 and float(stats["joint_mean_abs_change"]) > 0


# ---------------------------------------------------------------- constraints and optimality


@pytest.mark.parametrize("G", [2, 4, 8, 16])
@pytest.mark.parametrize("name", ["uniform", "frames", "masked"])
@pytest.mark.parametrize("strength", [.5, 2., 4.])
def test_constraints_hold(G, name, strength):
    for seed in range(3):
        mask, mass = setting(name, seed, G)
        w, stats = joint(make_rewards(seed, G), mask, mass, strength=strength)
        c, q = credit_of(w), stats["q"]
        valid = q > 0
        assert not stats["joint_fallback"] and stats["joint_converged"]
        assert float(stats["joint_residual"]) <= 1e-10
        assert ((q * c).sum(-1) - stats["global_advantage"]).abs().max() < 1e-8
        assert torch.where(valid, c, 0).sum(0).abs().max() < 1e-8
        assert c.abs().max() <= CLIP + 1e-12 and (w[~valid] == 0).all()
        assert stats["preservation_error"].max() < 1e-9


@pytest.mark.parametrize("name", ["uniform", "frames", "masked"])
def test_projection_is_optimal_and_idempotent(name):
    G = 4
    for seed in range(5):
        mask, mass = setting(name, seed, G)
        m = raw_mass(mask, mass, G)
        g = torch.Generator().manual_seed(100 + seed)
        a = torch.randn(G, generator=g, dtype=torch.float64)
        a = a - (m.sum(-1) * a).sum() / m.sum()
        a = 1.5 * a / a.abs().max()
        x = a[:, None] + 3 * torch.randn(G, 30, generator=g, dtype=torch.float64)
        C, info = joint_projection(x, a, m, CLIP)
        assert C is not None and info["converged"] and info["iterations"] > 0
        again, second = joint_projection(C, a, m, CLIP)
        assert second["iterations"] == 0 and torch.equal(again, C)
        # Variational inequality of the m-weighted projection: <m (x - C), Z - C> <= 0 for feasible Z.
        feasible = [joint_projection(a[:, None] + 4 * torch.randn(G, 30, generator=g, dtype=torch.float64),
                                     a, m, CLIP)[0] for _ in range(4)]
        if mask is None:
            feasible.append(a[:, None].expand(G, 30))
        for Z in feasible:
            assert float((m * (x - C) * (Z - C)).sum()) <= 1e-6


@pytest.mark.parametrize("name", ["uniform", "frames", "masked"])
def test_permutation_equivariance(name):
    for seed in range(3):
        mask, mass = setting(name, seed, 4)
        r = make_rewards(seed)
        w, _ = joint(r, mask, mass, strength=2.)
        g = torch.Generator().manual_seed(seed)
        rows, cols = torch.randperm(4, generator=g), torch.randperm(30, generator=g)
        permuted = lambda x: None if x is None else x[rows][:, cols]
        wp, _ = joint(permuted(r), permuted(mask), permuted(mass), strength=2.)
        assert (credit_of(wp) - permuted(credit_of(w))).abs().max() < 1e-9


# ---------------------------------------------------------------- masks and fallback


def test_unequal_lengths_fall_back_to_row_projection():
    r = make_rewards(3)
    mask = torch.ones(4, 30, dtype=torch.bool)
    mask[1, 27:] = False
    mask[3, 24:] = False
    with pytest.warns(RuntimeWarning, match="unbalanced"):
        w, stats = joint(r, mask, strength=2.)
    wp, _ = credit_weights(r, mask, method="double_centered", strength=2., mapping="projection")
    assert stats["joint_fallback"] and not stats["joint_feasible"] and not stats["joint_converged"]
    assert torch.equal(w, wp) and (w[~mask] == 0).all()
    assert float(stats["joint_residual"]) > 1e-3  # the fallback keeps row means, not column sums
    assert stats["preservation_error"].max() < 1e-9


def test_infeasible_mask_patterns_fall_back():
    # Balanced (equal lengths) yet infeasible: rows 0,1 and rows 2,3 cover disjoint seconds,
    # so each pair must have zero total advantage. Only the pair subset {0,1} detects it.
    r = make_rewards(5)
    mask = torch.zeros(4, 30, dtype=torch.bool)
    mask[:2, :15] = True
    mask[2:, 15:] = True
    with pytest.warns(RuntimeWarning, match="infeasible"):
        w, stats = joint(r, mask)
    wp, _ = credit_weights(r, mask, method="double_centered", mapping="projection")
    assert stats["joint_fallback"] and torch.equal(w, wp)
    a = stats["global_advantage"]
    assert (a.abs() < CLIP).all() and abs(float(a[:2].sum())) > .1
    C, info = joint_projection(torch.zeros(4, 30, dtype=torch.float64), a, mask.double(), CLIP)
    assert C is None and info["reason"] == "infeasible"


def test_target_outside_box_and_row_dependent_mass():
    m = torch.ones(2, 30, dtype=torch.float64)
    C, info = joint_projection(torch.zeros(2, 30, dtype=torch.float64), torch.tensor([6., -6.]), m, CLIP)
    assert C is None and info["reason"] == "infeasible"
    mass = .5 + torch.rand(4, 30, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    with pytest.raises(ValueError, match="row-independent"):
        joint(make_rewards(0), None, mass)


def test_unconverged_solve_is_reported():
    g = torch.Generator().manual_seed(9)
    a = torch.tensor([1.5, -.5, .4, -1.4], dtype=torch.float64)
    x = a[:, None] + 6 * torch.randn(4, 30, generator=g, dtype=torch.float64)
    m = torch.ones(4, 30, dtype=torch.float64)
    with pytest.warns(RuntimeWarning, match="tolerance"):
        C, info = joint_projection(x, a, m, CLIP, max_iter=1)
    assert C is None and info["reason"] == "unconverged" and info["iterations"] == 1
    assert info["residual"] > 1e-6 and not info["converged"]
    C, info = joint_projection(x, a, m, CLIP)
    assert info["converged"] and info["iterations"] > 1


@pytest.mark.parametrize("level,spread", [(6.5, .0085), (6.5, .03), (-1., .01), (6.5, 1e-3)])
def test_fp32_rounding_of_the_advantage_mean_never_falls_back(level, spread):
    # Review finding: fp32 z-scores sum to O(ulp(R)/std(R)), which used to exceed the absolute
    # balance tolerance and silently send full-mask groups to the row-only fallback.
    mass = frame_mass(30, 750).expand(4, 30)
    for seed in range(40):
        g = torch.Generator().manual_seed(seed)
        r64 = level + spread * (torch.randn(4, 1, generator=g, dtype=torch.float64)
                                + 3 * torch.randn(4, 30, generator=g, dtype=torch.float64))
        w, stats = credit_weights(r64.float(), None, mass, method="double_centered", mapping="joint")
        assert not stats["joint_fallback"] and stats["joint_converged"]
        assert credit_of(w).sum(0).abs().max() < 1e-4


def test_frame_mass_with_masks():
    # Same holes in every row: equal row masses, feasible. Holes at different bins with
    # non-uniform bin mass: unequal row masses, unbalanced, so the documented fallback.
    mass = frame_mass(30, 101).double().expand(4, 30)
    same = torch.ones(4, 30, dtype=torch.bool)
    same[:, [2, 17, 29]] = False
    w, stats = joint(make_rewards(8), same, mass, strength=2.)
    c, q = credit_of(w), stats["q"]
    assert not stats["joint_fallback"] and float(stats["joint_residual"]) <= 1e-10
    assert ((q * c).sum(-1) - stats["global_advantage"]).abs().max() < 1e-8
    assert torch.where(same, c, 0).sum(0).abs().max() < 1e-8 and (w[~same] == 0).all()
    scattered = scattered_mask(8, 4)
    assert len({float(mass[i][scattered[i]].sum()) for i in range(4)}) > 1
    with pytest.warns(RuntimeWarning, match="unbalanced"):
        _, stats = joint(make_rewards(8), scattered, mass, strength=2.)
    assert stats["joint_fallback"]


def _dykstra(x, a, m, iterations=40000):
    """Independent solver: Dykstra's alternating projection in the m-weighted metric onto the box
    and the affine set {q-weighted row means = a, column sums over the support = 0} (numpy)."""
    G, T = x.shape
    support = m > 0
    q = m / m.sum(1, keepdims=True)
    rows = [np.where(np.arange(G)[:, None] == i, q, 0).ravel() for i in range(G)]
    cols = [np.where((np.arange(T)[None, :] == k) & support, 1., 0).ravel() for k in range(T)]
    J, b = np.array(rows + cols), np.concatenate([a, np.zeros(T)])
    Winv = np.where(support, 1 / np.where(support, m, 1), 0).ravel()
    K = np.linalg.pinv((J * Winv) @ J.T)

    def affine(y):
        return y - Winv * (J.T @ (K @ (J @ y - b)))

    def box(y):
        return np.where(support.ravel(), np.clip(y, -CLIP, CLIP), 0)

    cur, p, r = np.where(support, x, 0).ravel(), 0., 0.
    for _ in range(iterations):
        y = box(cur + p)
        p = cur + p - y
        nxt = affine(y + r)
        r = y + r - nxt
        cur = nxt
    return box(cur).reshape(G, T)


@pytest.mark.parametrize("name", ["uniform", "frames", "masked", "frames_masked"])
def test_matches_independent_dykstra_solver(name):
    G = 4
    if name == "frames_masked":
        mask = torch.ones(G, 30, dtype=torch.bool)
        mask[:, [4, 11]] = False
        mass = frame_mass(30, 101).double().expand(G, 30)
    else:
        mask, mass = setting(name, 3, G)
    m = raw_mass(mask, mass, G)
    w, stats = joint(make_rewards(3), mask, mass, strength=2.)
    assert not stats["joint_fallback"] and float(stats["joint_presaturation"]) > 0
    x = stats["global_advantage"][:, None] + 2. * stats["local_advantage"]
    reference = _dykstra(x.numpy(), stats["global_advantage"].numpy(), m.numpy())
    valid = m.numpy() > 0  # invalid bins carry w = 0, i.e. no credit
    assert np.abs(credit_of(w).numpy() - reference)[valid].max() < 1e-7


def test_every_fallback_is_reported():
    r = make_rewards(3)
    mask = torch.ones(4, 30, dtype=torch.bool)
    mask[3, 24:] = False
    with pytest.warns(RuntimeWarning) as record:
        for _ in range(3):
            joint(r, mask)
    messages = {str(item.message) for item in record if "fell back" in str(item.message)}
    assert len(messages) == 3  # distinct texts, so Python's once-per-text filter shows each one


def test_train_like_fp32_call():
    mass = frame_mass(30, 750).expand(4, 30)  # float32, as in train.py
    r = make_rewards(11, dtype=torch.float32)
    w, stats = credit_weights(r, None, mass, method="double_centered", strength=1., adv_clip=5.,
                              mapping="joint")
    assert w.dtype == torch.float32 and ((w >= 0) & (w <= 1)).all()
    assert not stats["joint_fallback"] and float(stats["joint_residual"]) <= 1e-10
    assert stats["preservation_error"].max() < 1e-6
    assert credit_of(w).sum(0).abs().max() < 1e-5  # zero-sum up to fp32 rounding of w
    for key in stats:
        if key.startswith("joint_"):
            float(stats[key])  # loggable like the existing scalar stats


# ---------------------------------------------------------------- prototype (a8check.py)


def _dc(X):
    return X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + X.mean()


def _prototype_a8(Ct, a, iters=200, tol=1e-10):
    """The numpy prototype's solver: Gauss-Seidel over coordinates, 80-step bisection each."""
    def bisect(f, lo=-60., hi=60.):
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        return (lo + hi) / 2
    G, T = Ct.shape
    mu, nu = np.zeros(G), np.zeros(T)
    for _ in range(iters):
        for i in range(G):
            mu[i] = bisect(lambda s: np.clip(Ct[i] - nu - s, -CLIP, CLIP).mean() - a[i])
        for k in range(T):
            nu[k] = bisect(lambda s: np.clip(Ct[:, k] - mu - s, -CLIP, CLIP).sum())
        C = np.clip(Ct - mu[:, None] - nu[None, :], -CLIP, CLIP)
        if max(abs(C.mean(1) - a).max(), abs(C.sum(0)).max()) < tol:
            break
    return C


def test_reproduces_prototype():
    rng = np.random.default_rng(0)
    r = rng.normal(size=(4, 30)) + np.linspace(0, -2.4, 30)
    R = r.mean(1)
    s = R.std() + 1e-4
    a = (R - R.mean()) / s
    a5 = a[:, None] + (r - R[:, None]) / s
    a6 = a[:, None] + _dc(r) / s
    assert np.abs(a[:, None] + _dc(a5) - a6).max() < 1e-12  # P_A(A5) = A6 before clipping
    assert np.abs(a6).max() > CLIP  # this draw saturates
    w6, stats = joint(torch.from_numpy(r))
    w5, _ = joint(torch.from_numpy(r), method="clip_centered")
    pre_clip = stats["global_advantage"][:, None] + stats["local_advantage"]
    assert torch.allclose(pre_clip, torch.from_numpy(a6), atol=1e-12, rtol=0)
    assert np.abs(credit_of(w6).numpy() - _prototype_a8(a6, a)).max() < 1e-8
    assert (credit_of(w5) - credit_of(w6)).abs().max() < 1e-9


# ---------------------------------------------------------------- research matrix


def test_A8_arm_is_A6_with_joint_mapping():
    sys.path.insert(0, str(ROOT / "scripts"))
    from research_matrix import CORE, GATED, matrix, screens, training_config

    a6 = next(row for row in screens() if row["id"] == "A6")
    a8 = GATED["A8"]
    assert a8["method"] == a6["method"] == CORE["A6"] == "double_centered"
    assert a8["placebo"] == a6["placebo"] == "none"
    assert a8["config"] == {**a6["config"], "mapping": "joint"}
    c6, c8 = training_config(a6, 42, 640), training_config(a8, 42, 640)
    assert c8.pop("mapping") == "joint" and c8 == c6
    assert "A8" not in CORE and "A8" not in {row["id"] for row in screens()}
    for lane in range(3):
        for stage in ("screen", "formal"):
            assert "A8" not in {row["id"] for row in matrix(stage, lane)[0]}


# ---------------------------------------------------------------- regression against 89da052


def _strip_a8(text):
    out, inside = [], False
    for line in text.splitlines(keepends=True):
        marker = line.strip()
        if marker.startswith("# >>> A8 "):  # "A8 joint", "A8 batch"
            assert not inside
            inside = True
        elif marker.startswith("# <<< A8 "):
            assert inside
            inside = False
        elif not inside:
            out.append(line)
    assert not inside
    return "".join(out)


@pytest.fixture(scope="module")
def legacy():
    """tnft/credit.py at 89da052, rebuilt by deleting the A8 blocks and verified by hash."""
    source = _strip_a8(Path(credit_module.__file__).read_text(encoding="utf-8"))
    assert hashlib.sha256(source.encode()).hexdigest() == SNAPSHOT_SHA256
    module = types.ModuleType("credit_89da052")
    exec(compile(source, "credit_89da052.py", "exec"), module.__dict__)
    return module


def _outcome(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as error:  # identical inputs must fail identically
        return type(error), str(error)


def _assert_bit_identical(new, old):
    if isinstance(old, tuple) and isinstance(old[0], type):
        assert new == old
        return
    assert not (isinstance(new, tuple) and isinstance(new[0], type)), new
    (w, stats), (w0, stats0) = new, old
    assert stats.keys() == stats0.keys()
    for x, y in [(w, w0), *((stats[k], stats0[k]) for k in stats0)]:
        assert x.dtype == y.dtype and x.shape == y.shape
        assert torch.equal(x.reshape(-1).view(torch.uint8), y.reshape(-1).view(torch.uint8))


def test_pre_A8_source_is_unchanged(legacy):
    for name in ("normalized_mass", "bounded_projection", "credit_weights", "match_rms",
                 "smooth_credit", "temporal_indices", "frame_map", "frame_mass"):
        assert hasattr(legacy, name)
    for name in ("joint_projection", "joint_weights", "batch_credit_weights", "RunningRewardStd",
                 "lambda_schedule"):
        assert not hasattr(legacy, name)


@pytest.mark.parametrize("method", ["standard", "direct_additive", "direct", "clip_centered",
                                    "global_preserving", "group_centered", "double_centered"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_every_pre_A8_path_is_bit_identical(legacy, method, dtype):
    G, T = 4, 30
    prefix = torch.ones(G, T, dtype=torch.bool)
    prefix[1, 26:] = False
    prefix[3, 21:] = False
    mass = frame_mass(T, 101).expand(G, T)
    for case, (mask, m) in enumerate([(None, None), (None, mass), (prefix, None), (prefix, mass)]):
        r = make_rewards(1000 + case, G, T, dtype=dtype)
        for mapping in ("projection", "clip", "sigmoid", "bounded_affine"):
            for placebo in ("none", "temporal_permutation", "sample_shuffle", "random_zero_mean",
                            "reverse", "shift", "average"):
                for normalization in ("global", "position"):
                    for smoothing in ("none", "moving_average", "gaussian", "multiscale"):
                        for strength in (0., 2.5):
                            kwargs = dict(method=method, strength=strength, mapping=mapping,
                                          placebo=placebo, seed=17, normalization=normalization,
                                          smoothing=smoothing, shift_bins=3)
                            _assert_bit_identical(_outcome(credit_weights, r, mask, m, **kwargs),
                                                  _outcome(legacy.credit_weights, r, mask, m, **kwargs))
    for G in (2, 8):
        r = make_rewards(7, G, T, dtype=dtype)
        for adv_clip in (1., 5.):
            for mapping in ("projection", "clip", "sigmoid", "bounded_affine"):
                kwargs = dict(method=method, strength=1.5, mapping=mapping, adv_clip=adv_clip)
                _assert_bit_identical(_outcome(credit_weights, r, **kwargs),
                                      _outcome(legacy.credit_weights, r, **kwargs))


def test_alignment_helpers_are_bit_identical(legacy):
    w = make_rewards(3, dtype=torch.float32)
    for frames in (750, 101):
        for mode in ("segment", "linear"):
            new, old = frame_map(w, frames, 30., mode=mode), legacy.frame_map(w, frames, 30., mode=mode)
            assert all(torch.equal(x, y) for x, y in zip(new, old))
        assert torch.equal(frame_mass(30, frames), legacy.frame_mass(30, frames))
