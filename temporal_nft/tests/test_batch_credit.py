"""Multi-prompt credit with a shared scale, the running std and the lambda schedule (tnft.credit)."""
import json
import math

import pytest
import torch

from tnft.credit import (RunningRewardStd, batch_credit_weights, batch_reward_variance, credit_weights,
                         frame_mass, lambda_schedule)

CLIP = 5.


def credit_of(w):
    return (w.double() - .5) * 2 * CLIP


def batch(seed, B=3, G=4, T=30, dtype=torch.float64, level=.2, spread=1., offsets=1.):
    g = torch.Generator().manual_seed(seed)
    base = level * torch.randn(B, G, 1, generator=g, dtype=torch.float64)
    shift = offsets * torch.randn(B, 1, 1, generator=g, dtype=torch.float64)  # per-prompt offset
    noise = spread * torch.randn(B, G, T, generator=g, dtype=torch.float64)
    drift = torch.linspace(0, -2.4, T, dtype=torch.float64) * torch.rand(B, G, 1, generator=g, dtype=torch.float64)
    return (shift + base + noise + drift).to(dtype)


def bits(x):
    return x.reshape(-1).view(torch.uint8)


# ---------------------------------------------------------------- equivalences


@pytest.mark.parametrize("method", ["standard", "clip_centered", "global_preserving", "double_centered"])
@pytest.mark.parametrize("mapping", ["clip", "projection", "joint"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("G", [2, 4, 8])
def test_group_std_is_credit_weights_bit_for_bit(method, mapping, dtype, G):
    for B, mass in ((1, None), (3, None), (3, frame_mass(30, 101).expand(G, 30))):
        r = batch(G + B, B, G, dtype=dtype)
        w, stats = batch_credit_weights(r, None, mass, method=method, strength=1.7, mapping=mapping, std="group")
        for b in range(B):
            wb, sb = credit_weights(r[b], None, mass, method=method, strength=1.7, mapping=mapping)
            assert torch.equal(bits(w[b]), bits(wb))
            for key in ("global_advantage", "local_advantage", "global_weight", "q"):
                assert torch.equal(bits(stats[key][b]), bits(sb[key]))


def test_group_std_with_masks_matches_credit_weights():
    r = batch(5)
    mask = torch.ones(3, 4, 30, dtype=torch.bool)
    mask[0, 1, 25:] = False
    mask[2, 3, 20:] = False
    for mapping in ("clip", "projection"):
        w, _ = batch_credit_weights(r, mask, None, strength=2., mapping=mapping, std="group")
        for b in range(3):
            wb, _ = credit_weights(r[b], mask[b], None, method="double_centered", strength=2., mapping=mapping)
            assert torch.equal(bits(w[b]), bits(wb))


@pytest.mark.parametrize("std", ["batch_centered", "batch_raw"])
@pytest.mark.parametrize("mapping", ["clip", "joint"])
def test_lambda_zero_is_A3_with_the_shared_scale(std, mapping):
    r = batch(1, B=4)
    w, stats = batch_credit_weights(r, strength=0., mapping=mapping, std=std)
    R = r.mean(-1)
    sigma = batch_reward_variance(R, std).sqrt()
    a = (R - R.mean(-1, keepdim=True)) / (sigma + 1e-4)
    expected = (.5 + a.clamp(-CLIP, CLIP) / (2 * CLIP)).clamp(0, 1)[..., None].expand_as(w)
    assert torch.allclose(w, expected, atol=1e-12, rtol=0)
    assert not stats.get("joint_fallback", torch.zeros(1, dtype=torch.bool)).any()
    # B = 1: the prompt-centred batch std is the group std, so this is credit_weights' A3.
    w1, _ = batch_credit_weights(r[:1], strength=0., mapping=mapping, std="batch_centered")
    w3, _ = credit_weights(r[0], method="standard", mapping="clip")
    assert torch.allclose(w1[0], w3, atol=1e-12, rtol=0)


# ---------------------------------------------------------------- centring and scale


@pytest.mark.parametrize("std", ["group", "batch_centered", "batch_raw"])
def test_per_prompt_zero_sums_before_clipping(std):
    r = batch(2, B=5)
    _, stats = batch_credit_weights(r, strength=1.5, std=std)
    a, local, q = stats["global_advantage"], stats["local_advantage"], stats["q"]
    assert a.sum(-1).abs().max() < 1e-12  # each prompt separately, not only the batch total
    assert local.sum(1).abs().max() < 1e-12  # per prompt and second
    assert (q * local).sum(-1).abs().max() < 1e-12  # per sample
    pre_clip = a[..., None] + 1.5 * local
    assert pre_clip.sum(1).abs().max() < 1e-12


def test_one_scale_for_global_and_local_and_for_every_prompt():
    r = batch(3, B=4)
    _, stats = batch_credit_weights(r, method="clip_centered", strength=1., std="batch_centered")
    R, denom = stats["global_reward"], stats["denom"]
    assert torch.equal(denom, denom[0].expand_as(denom))
    assert torch.allclose(stats["global_advantage"] * denom[:, None], R - R.mean(-1, keepdim=True), atol=1e-12)
    assert torch.allclose(stats["local_advantage"] * denom[:, None, None], r - R[..., None], atol=1e-12)
    centred = batch_reward_variance(R, "batch_centered")
    raw = batch_reward_variance(R, "batch_raw")
    assert torch.isclose(centred, (R - R.mean(-1, keepdim=True)).square().mean())
    assert torch.isclose(raw, R.reshape(-1).var(unbiased=False)) and raw >= centred


def test_prompt_offsets_change_only_the_raw_std():
    r = batch(4, B=4)
    shifted = r + 10 * torch.arange(4, dtype=r.dtype)[:, None, None]
    w, s = batch_credit_weights(r, strength=1., std="batch_centered")
    ws, ss = batch_credit_weights(shifted, strength=1., std="batch_centered")
    assert torch.allclose(w, ws, atol=1e-10) and torch.isclose(s["sigma"], ss["sigma"])
    _, raw = batch_credit_weights(r, strength=1., std="batch_raw")
    _, raw_shifted = batch_credit_weights(shifted, strength=1., std="batch_raw")
    assert raw_shifted["sigma"] > 5 * raw["sigma"]


def test_post_clip_residuals():
    r = batch(6, B=3)
    w, s = batch_credit_weights(r, strength=3., mapping="clip", std="batch_centered")
    c, q, a = credit_of(w), s["q"], s["global_advantage"]
    assert (s["presaturation"] > 0).all()
    assert torch.allclose(s["column_residual"], c.sum(1).abs().amax(-1), atol=1e-12)
    assert torch.allclose(s["row_residual"], ((q * c).sum(-1) - a).abs().amax(-1), atol=1e-12)
    assert (s["column_residual"] > .1).any()
    w8, s8 = batch_credit_weights(r, strength=3., mapping="joint", std="batch_centered")
    assert s8["column_residual"].max() < 1e-9 and s8["row_residual"].max() < 1e-9
    assert not s8["joint_fallback"].any() and (s8["joint_residual"] <= 1e-10).all()
    _, sp = batch_credit_weights(r, strength=3., mapping="projection", std="batch_centered")
    assert sp["row_residual"].max() < 1e-7


# ---------------------------------------------------------------- A8 feasibility under a shared std


def extremal(B, G=4, T=30):
    """All batch variance in one sample of prompt 0: |a_00| = sqrt(B (G - 1)) up to eps."""
    r = torch.zeros(B, G, T, dtype=torch.float64)
    r[0, 0] = G - 1.
    r[0, 1:] = -1.
    return r


def test_advantage_bound_sqrt_B_G_minus_1():
    for B, G in ((8, 4), (9, 4), (2, 16), (5, 3)):
        _, s = batch_credit_weights(extremal(B, G), strength=0., std="batch_centered")
        sigma = float(s["sigma"])
        assert math.isclose(float(s["global_advantage"].abs().max()) * (sigma + 1e-4) / sigma,
                            math.sqrt(B * (G - 1)), rel_tol=1e-12)
        assert s["advantage_bound"] == math.sqrt(B * (G - 1))
    for seed in range(200):
        g = torch.Generator().manual_seed(seed)
        B, G = int(torch.randint(1, 12, (1,), generator=g)), int(torch.randint(2, 9, (1,), generator=g))
        R = torch.randn(B, G, 1, generator=g, dtype=torch.float64) ** 3  # heavy tails
        for std in ("batch_centered", "batch_raw"):
            _, s = batch_credit_weights(R.expand(B, G, 30), strength=0., std=std)
            assert s["global_advantage"].abs().max() <= math.sqrt(B * (G - 1)) + 1e-12


def test_A8_feasible_at_B8_G4_and_falls_back_beyond():
    w, s = batch_credit_weights(extremal(8), strength=1., mapping="joint", std="batch_centered")
    assert 4.89 < float(s["global_advantage"].abs().max()) < math.sqrt(24) < CLIP  # eps keeps it below
    assert not s["joint_fallback"].any() and s["column_residual"].max() < 1e-9
    with pytest.warns(RuntimeWarning, match="infeasible"):
        w, s = batch_credit_weights(extremal(9), strength=1., mapping="joint", std="batch_centered")
    assert float(s["global_advantage"].abs().max()) > CLIP
    assert s["joint_fallback"][0] and not s["joint_fallback"][1:].any()
    projection, _ = batch_credit_weights(extremal(9), strength=1., mapping="projection", std="batch_centered")
    assert torch.equal(w[0], projection[0])


def test_small_running_std_falls_back_instead_of_failing():
    state = RunningRewardStd("batch_centered", decay=.9)
    state.update(1e-3 * batch(7, B=2).mean(-1))  # history with a tiny spread
    r = batch(8, B=2, level=2.)
    with pytest.warns(RuntimeWarning, match="row-only"):
        w, s = batch_credit_weights(r, strength=1., mapping="joint", std="running", running=state)
    assert s["std_source"] == "running_lagged" and s["joint_fallback"].all()
    assert torch.isfinite(w).all() and ((w >= 0) & (w <= 1)).all()


# ---------------------------------------------------------------- running std


def test_running_std_is_lagged_and_matches_the_ema():
    state = RunningRewardStd("batch_centered", decay=.9)
    batches = [batch(10 + t, B=2) for t in range(4)]
    variances = [float(batch_reward_variance(b.mean(-1), "batch_centered")) for b in batches]
    expected, ema = [], None
    for t, b in enumerate(batches):
        _, s = batch_credit_weights(b, strength=1., std="running", running=state)
        expected.append(math.sqrt(variances[0]) if t == 0 else math.sqrt(ema))
        assert s["std_source"] == ("first_batch_own" if t == 0 else "running_lagged")
        assert float(s["sigma"]) == pytest.approx(expected[-1], rel=1e-12)
        ema = variances[t] if ema is None else .9 * ema + .1 * variances[t]
    assert state.count == 4 and state.variance == pytest.approx(ema, rel=1e-12)


def test_running_std_uses_no_future_batch():
    a = [batch(20 + t, B=2) for t in range(5)]
    b = a[:3] + [batch(99, B=2, level=5.), batch(98, B=2, level=5.)]
    for lagged in (True, False):
        outs = []
        for sequence in (a, b):
            state = RunningRewardStd("batch_raw", decay=.8, lagged=lagged)
            outs.append([batch_credit_weights(x, strength=1., std="running", running=state)[0] for x in sequence])
        for t in range(3):
            assert torch.equal(bits(outs[0][t]), bits(outs[1][t]))
        assert not torch.equal(outs[0][3], outs[1][3])


def test_running_std_checkpoint_resume_is_exact():
    data = [batch(30 + t, B=3) for t in range(6)]
    straight = RunningRewardStd("batch_centered", decay=.95)
    full = [batch_credit_weights(x, strength=1., mapping="joint", std="running", running=straight)[0] for x in data]
    first = RunningRewardStd("batch_centered", decay=.95)
    part = [batch_credit_weights(x, strength=1., mapping="joint", std="running", running=first)[0] for x in data[:2]]
    saved = json.loads(json.dumps(first.state_dict()))
    resumed = RunningRewardStd("batch_centered", decay=.95)
    resumed.load_state_dict(saved)
    part += [batch_credit_weights(x, strength=1., mapping="joint", std="running", running=resumed)[0] for x in data[2:]]
    assert all(torch.equal(bits(x), bits(y)) for x, y in zip(full, part))
    with pytest.raises(ValueError, match="differ"):
        RunningRewardStd("batch_raw", decay=.95).load_state_dict(saved)


def test_zero_variance_and_including_the_current_batch():
    flat = torch.ones(2, 4, 30, dtype=torch.float64)
    for lagged in (True, False):
        state = RunningRewardStd("batch_centered", lagged=lagged)
        w, s = batch_credit_weights(flat, strength=1., mapping="joint", std="running", running=state)
        assert torch.equal(w, torch.full_like(w, .5)) and float(s["sigma"]) == 0 and state.value() == 0
    state = RunningRewardStd("batch_centered", decay=.5, lagged=False)
    x, y = batch(40, B=2), batch(41, B=2)
    batch_credit_weights(x, std="running", running=state)
    _, s = batch_credit_weights(y, std="running", running=state)
    vx, vy = (float(batch_reward_variance(z.mean(-1), "batch_centered")) for z in (x, y))
    assert s["std_source"] == "running_including_current"
    assert float(s["sigma"]) == pytest.approx(math.sqrt(.5 * vx + .5 * vy), rel=1e-12)


def test_invalid_arguments():
    r = batch(0)
    with pytest.raises(ValueError):
        batch_credit_weights(r, std="running")
    with pytest.raises(ValueError):
        batch_credit_weights(r, std="group", running=RunningRewardStd())
    with pytest.raises(ValueError):
        batch_credit_weights(r, method="direct")
    with pytest.raises(ValueError):
        RunningRewardStd("group")


# ---------------------------------------------------------------- lambda schedule


def test_lambda_schedule():
    assert lambda_schedule(0, 640) == 1. and lambda_schedule(640, 640) == 0.
    assert lambda_schedule(160, 640) == pytest.approx(.75)  # lambda_0 (1 - t/T)
    assert lambda_schedule(900, 640) == 0.
    assert lambda_schedule(37, 640, start=1.3, shape="constant") == 1.3
    assert lambda_schedule(50, 640, hold=100) == 1. and lambda_schedule(370, 640, hold=100) == pytest.approx(.5)
    cosine = [lambda_schedule(u, 100, start=2., end=.5, shape="cosine") for u in range(101)]
    assert cosine[0] == 2. and cosine[-1] == pytest.approx(.5) and cosine[50] == pytest.approx(1.25)
    assert all(x >= y for x, y in zip(cosine, cosine[1:]))
    for bad in (dict(update=-1, total=10), dict(update=0, total=10, hold=10), dict(update=0, total=10, shape="step")):
        with pytest.raises(ValueError):
            lambda_schedule(**bad)


# ---------------------------------------------------------------- permutations and group sizes


@pytest.mark.parametrize("mapping", ["clip", "joint"])
@pytest.mark.parametrize("std", ["batch_centered", "batch_raw"])
def test_matched_permutations(mapping, std):
    r = batch(50, B=4)
    mass = frame_mass(30, 101).double().expand(4, 4, 30)
    w, s = batch_credit_weights(r, None, mass, strength=2., mapping=mapping, std=std)
    g = torch.Generator().manual_seed(1)
    prompts = torch.randperm(4, generator=g)
    samples = torch.stack([torch.randperm(4, generator=g) for _ in range(4)])  # one per prompt
    seconds = torch.randperm(30, generator=g)  # the same time permutation for every prompt and the mass

    def permute(x):
        x = x[prompts]
        x = torch.stack([x[b][samples[b]] for b in range(4)])
        return x[..., seconds]

    wp, sp = batch_credit_weights(permute(r), None, permute(mass), strength=2., mapping=mapping, std=std)
    assert torch.isclose(sp["sigma"], s["sigma"], rtol=1e-14, atol=0)
    assert (credit_of(wp) - credit_of(permute(w))).abs().max() < 1e-9


@pytest.mark.parametrize("G", [2, 4, 8, 16])
@pytest.mark.parametrize("B", [1, 2, 8])
def test_group_sizes(G, B):
    r = batch(60 + G + B, B, G)
    w, s = batch_credit_weights(r, strength=1.5, mapping="joint", std="batch_centered")
    assert w.shape == (B, G, 30) and s["global_advantage"].shape == (B, G)
    assert s["global_advantage"].sum(-1).abs().max() < 1e-12
    assert s["global_advantage"].abs().max() <= math.sqrt(B * (G - 1))
    feasible = ~s["joint_fallback"]
    assert (s["column_residual"][feasible] < 1e-9).all()
    if B * (G - 1) < CLIP ** 2:
        assert feasible.all()
