"""Temporal Flow-GRPO (DDPO) fixes B1/B2/B5 on a small differentiable Gaussian policy.

The mock policy has the same interface as DDPOGenerator: log_probability returns
(block log-prob sums [1, K] fp64, joint [1] fp64, transition mean, velocity), and the
parameters live in gen.lora_params. It can add scripted per-second log-ratio offsets to
chosen calls, so per-second ratios can be placed inside or outside the clip band exactly.
"""
import json
import math
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tnft.ddpo import DDPO_DEFAULTS, DDPO_METHODS, ppo_loss, train_group

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

BOUNDS = [(0, 2), (2, 5), (5, 9), (9, 12)]  # unequal seconds: q = [2, 3, 4, 3] / 12
FRAMES, CHANNELS, STEPS = 12, 3, 4
TIMESTEPS = [[0, 2], [1, 3], [3, 0]]


# ---------------------------------------------------------------------------------------
# Frozen copy of tnft/ddpo.py train_group at 89da052 (before B1/B2), for the regression test.
def legacy_ppo_loss(log_ratio, advantage, clip):
    ratio = log_ratio.clamp(-20, 20).exp()
    clipped = ratio.clamp(1-clip, 1+clip)
    raw = -advantage * ratio
    bound = -advantage * clipped
    return torch.maximum(raw, bound), (raw >= bound).detach(), ratio


LEGACY_PARITY_LIMIT = 1e-2


def legacy_train_group(gen, opt, trajs, timesteps, stats, cfg, method):
    n = len(trajs)
    clip = cfg.get("ddpo_clip", 1e-4)
    passes = cfg.get("ddpo_passes", 2)
    reference_beta = cfg.get("ddpo_kl_beta", .04)
    adv = stats["global_advantage"].clamp(-cfg["adv_clip"], cfg["adv_clip"])
    local = stats["local_advantage"].clamp(-cfg["adv_clip"], cfg["adv_clip"])
    records = []
    with torch.no_grad(), gen.use_state(gen.reference_state):
        ref_means = {(i, j): gen.log_probability(tr, j)[2].float().cpu()
                     for i, tr in enumerate(trajs) for j in timesteps[i]}
    old = {}
    parity = 0.
    for i, tr in enumerate(trajs):
        frames, channels = tr.xs.shape[-2:]
        for step in timesteps[i]:
            out = gen.log_probability(tr, step)
            old[i, step] = (out[1][0].detach(), out[0][0].detach())
            del out
            gap = float(abs(old[i, step][0] - tr.logp_joint[step].to(gen.device))) / (frames * channels)
            parity = max(parity, gap)
            if gap > LEGACY_PARITY_LIMIT:
                raise RuntimeError(f"DDPO rollout/recompute parity failed at step {step}: {gap:.3g}")
    first_pass = 0.
    for inner in range(passes):
        opt.zero_grad(set_to_none=True)
        for i, tr in enumerate(trajs):
            frames, channels = tr.xs.shape[-2:]
            block_size = torch.tensor([end-start for start, end in tr.bounds], device=gen.device)
            fractions = block_size / frames
            for step in timesteps[i]:
                block, joint, mean, _ = gen.log_probability(tr, step)
                old_joint, old_block = old[i, step]
                diff = (joint[0]-old_joint)/(frames*channels)
                loss, active, ratio = legacy_ppo_loss(diff, adv[i].to(gen.device), clip)
                if inner == 0:
                    first_pass = max(first_pass, float(abs(diff.detach())))
                    if first_pass > clip / 2:
                        raise RuntimeError(f"DDPO first-pass log-ratio {first_pass:.3g} exceeds clip/2 at step {step}")
                if method == "local_ddpo":
                    dblock = (block[0]-old_block)/(block_size*channels)
                    local_ratio = dblock.clamp(-20, 20).exp()
                    loss = loss - active * (fractions * local[i].to(gen.device) * local_ratio).sum()
                ref_mean = ref_means[i, step].to(gen.device)
                kl = (mean - ref_mean).square().mean() / (2 * tr.stds[step]**2)
                loss = loss + reference_beta * kl
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite DDPO loss")
                (loss/(n*len(timesteps[i]))).backward()
                records.append((float(loss.detach()), float(kl.detach()), float(ratio.detach())))
        norm = torch.nn.utils.clip_grad_norm_(gen.lora_params, cfg["max_grad_norm"])
        if not torch.isfinite(norm):
            raise RuntimeError("Nonfinite DDPO gradient")
        opt.step()
    count = len(records)
    return {"loss":sum(v[0] for v in records)/count,
            "ddpo_reference_transition_kl":sum(v[1] for v in records)/count,
            "ddpo_clip_fraction":sum(abs(v[2]-1)>clip for v in records)/count,
            "gradient_norm":float(norm),
            "ddpo_rollout_parity_max":parity,
            "ddpo_first_pass_logratio_max":first_pass}
# ---------------------------------------------------------------------------------------


class MockPolicy:
    """Linear-velocity Flow-SDE step: mean = x + dt (x W + b), action ~ N(mean, std^2 I)."""

    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.device = torch.device("cpu")
        self.weight = torch.nn.Parameter(.3 * torch.randn(CHANNELS, CHANNELS, generator=g))
        self.bias = torch.nn.Parameter(.3 * torch.randn(CHANNELS, generator=g))
        self.lora_params = [self.weight, self.bias]
        self.reference_state = [p.detach().clone() for p in self.lora_params]
        # (phase, sample, step) -> per-second log-ratio offsets. train_group calls
        # log_probability in phases of one call per (sample, timestep): 0 reference means,
        # 1 old-policy recompute, 2 first PPO pass, 3 second PPO pass.
        self.script = {}
        self.calls_per_phase = sum(map(len, TIMESTEPS))
        self.calls = 0

    @contextmanager
    def use_state(self, state):
        saved = [p.detach().clone() for p in self.lora_params]
        with torch.no_grad():
            for p, s in zip(self.lora_params, state):
                p.copy_(s)
        try:
            yield
        finally:
            with torch.no_grad():
                for p, s in zip(self.lora_params, saved):
                    p.copy_(s)

    def raw(self, tr, step, offsets=None):
        x, action = tr.xs[step], tr.xs[step + 1]
        v = x @ self.weight + self.bias
        mean = x + tr.dt * v
        std = tr.stds[step]
        lp = -(action - mean).square() / (2 * std**2) - math.log(std) - .5 * math.log(2 * math.pi)
        blocks = torch.stack([lp[s:e].double().sum() for s, e in tr.bounds])
        joint = lp.double().sum()
        if offsets is not None:
            sizes = torch.tensor([e - s for s, e in tr.bounds], dtype=torch.float64)
            shift = torch.as_tensor(offsets, dtype=torch.float64) * sizes * CHANNELS
            blocks, joint = blocks + shift, joint + shift.sum()
        return blocks[None], joint[None], mean[None], v[None]

    def log_probability(self, tr, step):
        phase = self.calls // self.calls_per_phase
        self.calls += 1
        return self.raw(tr, step, self.script.get((phase, tr.index, step)))


def make_group(seed=1):
    policy = MockPolicy()
    g = torch.Generator().manual_seed(seed)
    trajs = []
    for i in range(len(TIMESTEPS)):
        tr = SimpleNamespace(index=i, bounds=BOUNDS, dt=-.2, stds=[.3] * STEPS)
        xs = [torch.randn(FRAMES, CHANNELS, generator=g)]
        with torch.no_grad():
            for k in range(STEPS):
                mean = xs[-1] + tr.dt * (xs[-1] @ policy.weight + policy.bias)
                xs.append(mean + tr.stds[k] * torch.randn(FRAMES, CHANNELS, generator=g))
            tr.xs = torch.stack(xs)
            tr.logp_joint = torch.stack([policy.raw(tr, k)[1][0] for k in range(STEPS)])
        trajs.append(tr)
    stats = {"global_advantage": torch.tensor([1.2, -.7, .3]),
             "local_advantage": torch.randn(len(TIMESTEPS), len(BOUNDS), generator=g)}
    return trajs, stats


def config(**kw):
    cfg = {"adv_clip": 5., "max_grad_norm": 1., "lambda_local": 1., "ddpo_passes": 2,
           "ddpo_clip": 1e-4, "ddpo_kl_beta": .04}
    cfg.update(kw)
    return cfg


def run(method, cfg, lr=1e-3, script=None, fn=train_group, group=None):
    trajs, stats = group or make_group()
    policy = MockPolicy()
    policy.script = script or {}
    opt = torch.optim.AdamW(policy.lora_params, lr=lr, weight_decay=.01)
    metrics = fn(policy, opt, trajs, TIMESTEPS, stats, cfg, method)
    return SimpleNamespace(metrics=metrics, params=[p.detach().clone() for p in policy.lora_params],
                           grads=[p.grad.detach().clone() for p in policy.lora_params],
                           opt_state=[{k: v.clone() for k, v in opt.state[p].items()} for p in policy.lora_params])


def assert_identical(a, b):
    for x, y in zip(a.params, b.params):
        assert torch.equal(x, y)
    for x, y in zip(a.grads, b.grads):
        assert torch.equal(x, y)
    for x, y in zip(a.opt_state, b.opt_state):
        assert x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)


def surrogate(ratio, advantage, clip):
    """Independent PPO surrogate, written in the min form of the PPO objective."""
    return -torch.minimum(advantage * ratio, advantage * ratio.clamp(1 - clip, 1 + clip))


def reference_gradient(method, cfg, script_phase, group):
    """Autograd of the intended loss, written directly from the formulas, at fixed parameters.

    Used with lr = 0 so that every PPO pass sees the initial (= reference) parameters; the
    reference KL and its gradient are then exactly zero.
    """
    trajs, stats = group
    policy = MockPolicy()
    clip, lam, cap = cfg["ddpo_clip"], cfg["lambda_local"], cfg["adv_clip"]
    adv = stats["global_advantage"].clamp(-cap, cap).double()
    local = stats["local_advantage"].clamp(-cap, cap).double()
    total = 0.
    for i, tr in enumerate(trajs):
        sizes = torch.tensor([e - s for s, e in tr.bounds], dtype=torch.float64)
        q = sizes / FRAMES
        for step in TIMESTEPS[i]:
            with torch.no_grad():
                old_blocks, old_joint, _, _ = policy.raw(tr, step)
            blocks, joint, _, _ = policy.raw(tr, step, script_phase.get((i, step)))
            rho = torch.exp((joint[0] - old_joint[0]) / (FRAMES * CHANNELS))
            rho_k = torch.exp((blocks[0] - old_blocks[0]) / (sizes * CHANNELS))
            if method == "ddpo":
                term = surrogate(rho, adv[i], clip)
            elif method == "local_ddpo":
                term = surrogate(rho, adv[i], clip) + lam * (q * surrogate(rho_k, local[i], clip)).sum()
            else:
                term = (q * surrogate(rho_k, (adv[i] + lam * local[i]).clamp(-cap, cap), clip)).sum()
            total = total + term / (len(trajs) * len(TIMESTEPS[i]))
    total.backward()
    return [p.grad.detach().clone() for p in policy.lora_params]


# ------------------------------------------------------------------------- regression


def test_methods_and_defaults_are_the_pre_fix_values():
    assert DDPO_METHODS == ("ddpo", "local_ddpo", "segment_ddpo")
    assert DDPO_DEFAULTS == {"ddpo_passes": 2, "ddpo_clip": 1e-4, "ddpo_kl_beta": .04}


@pytest.mark.parametrize("passes", [1, 2])
def test_standard_ddpo_is_bit_identical_to_89da052(passes):
    cfg = config(ddpo_passes=passes)
    old = run("ddpo", cfg, fn=legacy_train_group)
    new = run("ddpo", cfg)
    assert_identical(old, new)
    for key in ("loss", "ddpo_reference_transition_kl", "gradient_norm",
                "ddpo_rollout_parity_max", "ddpo_first_pass_logratio_max"):
        assert old.metrics[key] == new.metrics[key], key
    # The pre-fix ddpo_clip_fraction counted |rho - 1| > clip; it is kept under a new name.
    assert old.metrics["ddpo_clip_fraction"] == new.metrics["ddpo_ratio_outside_fraction"]
    if passes == 2:
        # The second pass leaves the clip band, so the clipped branch is exercised.
        assert 0 < new.metrics["ddpo_ratio_outside_fraction"] <= .5
        assert 0 < new.metrics["ddpo_clip_fraction"] <= .5
    assert new.metrics["ddpo_local_clip_fraction"] is None
    assert new.metrics["ddpo_local_surrogate"] is None
    assert new.metrics["ddpo_effective_lambda"] == 0.


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        run("ppo", config())


# -------------------------------------------------------------------------- lambda = 0


@pytest.mark.parametrize("passes", [1, 2])
def test_local_ddpo_at_lambda_zero_is_exactly_ddpo(passes):
    cfg = config(ddpo_passes=passes)
    reference = run("ddpo", cfg, fn=legacy_train_group)
    standard = run("ddpo", cfg)
    temporal = run("local_ddpo", config(ddpo_passes=passes, lambda_local=0.))
    # One AdamW step (passes=1) and the full two-pass update: same loss, gradient, parameters.
    assert_identical(standard, temporal)
    assert_identical(reference, temporal)
    for key in ("loss", "ddpo_reference_transition_kl", "gradient_norm", "ddpo_clip_fraction",
                "ddpo_ratio_outside_fraction", "ddpo_first_pass_logratio_max"):
        assert standard.metrics[key] == temporal.metrics[key], key
    assert temporal.metrics["ddpo_effective_lambda"] == 0.
    assert temporal.metrics["ddpo_local_clip_fraction"] is not None


def test_lambda_is_applied_to_the_local_term():
    # B1: before the fix lambda_local had no effect on local_ddpo.
    one = run("local_ddpo", config(ddpo_passes=1, lambda_local=1.))
    two = run("local_ddpo", config(ddpo_passes=1, lambda_local=2.))
    assert one.metrics["ddpo_effective_lambda"] == 1. and two.metrics["ddpo_effective_lambda"] == 2.
    assert not torch.allclose(one.grads[0], two.grads[0])


# ------------------------------------------------------------------------- linearity


def test_local_term_is_linear_in_lambda_when_unclipped():
    # First pass with per-second ratios moved off 1 but inside the band; whole-clip log-ratio
    # sum_k q_k off_k = -c/120 stays below the first-pass check.
    clip = .05
    offsets = [.6 * clip, -.4 * clip, .2 * clip, -.3 * clip]
    script = {(2, i, s): offsets for i in range(3) for s in TIMESTEPS[i]}
    group = make_group()
    runs = {lam: run("local_ddpo", config(ddpo_passes=1, ddpo_clip=clip, lambda_local=lam,
                                          max_grad_norm=1e9), script=script, group=group)
            for lam in (0., 1., 2.5)}
    assert runs[0.].metrics["ddpo_local_clip_fraction"] == 0
    assert runs[0.].metrics["ddpo_local_ratio_outside_fraction"] == 0
    q = torch.tensor([2., 3., 4., 3.], dtype=torch.float64) / FRAMES
    rho = torch.tensor(offsets, dtype=torch.float64).exp()
    local = group[1]["local_advantage"].clamp(-5, 5).double()
    expected = sum(float((q * -local[i] * rho).sum()) for i in range(3) for _ in TIMESTEPS[i]) / 6
    for lam, r in runs.items():
        assert r.metrics["ddpo_local_surrogate"] == pytest.approx(expected, rel=1e-6)
        assert r.metrics["loss"] - runs[0.].metrics["loss"] == pytest.approx(lam * expected, rel=1e-6, abs=1e-12)
        for g, g0, g1 in zip(r.grads, runs[0.].grads, runs[1.].grads):
            torch.testing.assert_close(g - g0, lam * (g1 - g0), rtol=1e-4, atol=1e-6)
    for g, g0 in zip(runs[1.].grads, runs[0.].grads):
        assert not torch.allclose(g, g0)


# --------------------------------------------------------------------- per-second clip


def test_ppo_loss_clips_each_second_on_its_own_ratio():
    clip = .1
    # inside; above with A>0 (clipped); above with A<0; below with A>0; below with A<0 (clipped)
    log_ratio = torch.tensor([.02, .3, .3, -.3, -.3], dtype=torch.float64, requires_grad=True)
    advantage = torch.tensor([1., 2., -2., 1.5, -1.5], dtype=torch.float64)
    loss, active, ratio = ppo_loss(log_ratio, advantage, clip)
    assert active.tolist() == [True, False, True, True, False]
    loss.sum().backward()
    expected = torch.where(active, -advantage * ratio.detach(), torch.zeros_like(ratio))
    torch.testing.assert_close(log_ratio.grad, expected)
    # Clipped seconds keep the clipped value; active ones keep -A rho.
    bound = -advantage * ratio.detach().clamp(1 - clip, 1 + clip)
    torch.testing.assert_close(loss.detach(), torch.where(active, -advantage * ratio.detach(), bound))


def clipping_script(clip):
    # Second pass only. Per-second log-ratios [9c, 0, 3c, c/2]: seconds 0 and 2 leave the band.
    # Whole-clip log-ratio sum_k q_k off_k = 2.625c also leaves it.
    offsets = [9 * clip, 0., 3 * clip, .5 * clip]
    return {(3, i, s): offsets for i in range(3) for s in TIMESTEPS[i]}, offsets


def clipping_group():
    trajs, stats = make_group()
    # Sample 0: A > 0 so its whole-clip term is clipped in pass 2; sample 1: A < 0, not clipped.
    stats["global_advantage"] = torch.tensor([1.2, -.7, .3])
    # Per-second advantage signs decide which out-of-band seconds are clipped:
    # rho_k > 1 + c is clipped iff l_ik > 0. Seconds 0 and 2 are out of band.
    stats["local_advantage"] = torch.tensor([[1., -1., -1., 1.],     # second 0 clipped
                                             [-1., 1., 1., -1.],     # second 2 clipped
                                             [1., 1., 1., 1.]])      # seconds 0 and 2 clipped
    return trajs, stats


def test_local_ddpo_per_second_clipping_gradient_and_fractions():
    clip, lam = .05, .7
    script, _ = clipping_script(clip)
    group = clipping_group()
    cfg = config(ddpo_clip=clip, lambda_local=lam, max_grad_norm=1e9)
    out = run("local_ddpo", cfg, lr=0., script=script, group=group)
    m = out.metrics
    records, seconds = 2 * 6, 2 * 6 * 4
    # Whole clip: every second-pass record is outside the band; clipped where A > 0
    # (samples 0 and 2, two timesteps each).
    assert m["ddpo_ratio_outside_fraction"] == 6 / records
    assert m["ddpo_clip_fraction"] == 4 / records
    # Per second: 2 of 4 seconds outside per second-pass record; clipped seconds per record are
    # 1 (sample 0), 1 (sample 1) and 2 (sample 2), each over two timesteps.
    assert m["ddpo_local_ratio_outside_fraction"] == 12 / seconds
    assert m["ddpo_local_clip_fraction"] == (2 + 2 + 4) / seconds
    # The second-pass gradient matches the residual formula with per-second clipping, including
    # sample 0 whose whole-clip term is clipped: its active seconds still contribute.
    expected = reference_gradient("local_ddpo", cfg, {k[1:]: v for k, v in script.items()}, group)
    for g, e in zip(out.grads, expected):
        torch.testing.assert_close(g, e.float(), rtol=1e-4, atol=1e-6)
    # The pre-fix code zeroed every second of a sample whose whole-clip term was clipped.
    legacy = run("local_ddpo", cfg, lr=0., script=script, group=group, fn=legacy_train_group)
    assert not torch.allclose(legacy.grads[0], out.grads[0])


def test_ddpo_has_no_per_second_term_but_logs_per_second_ratios():
    clip = .05
    script, _ = clipping_script(clip)
    group = clipping_group()
    cfg = config(ddpo_clip=clip, max_grad_norm=1e9)
    out = run("ddpo", cfg, lr=0., script=script, group=group)
    assert out.metrics["ddpo_local_ratio_outside_fraction"] == 12 / 48
    assert out.metrics["ddpo_local_clip_fraction"] is None
    expected = reference_gradient("ddpo", cfg, {k[1:]: v for k, v in script.items()}, group)
    for g, e in zip(out.grads, expected):
        torch.testing.assert_close(g, e.float(), rtol=1e-4, atol=1e-6)


# --------------------------------------------------------------------- segment_ddpo


def test_segment_ddpo_matches_ddpo_when_every_ratio_is_one():
    # On the first pass every ratio is 1, and sum_k q_k / (|k| C) = 1 / (F C), so per-segment
    # PPO with the global advantage has the whole-clip loss and gradient.
    cfg = config(ddpo_passes=1, max_grad_norm=1e9)
    standard = run("ddpo", cfg)
    segment = run("segment_ddpo", config(ddpo_passes=1, max_grad_norm=1e9, lambda_local=0.))
    assert segment.metrics["loss"] == pytest.approx(standard.metrics["loss"], rel=1e-6)
    for g, e in zip(segment.grads, standard.grads):
        torch.testing.assert_close(g, e, rtol=1e-4, atol=1e-6)


def test_segment_ddpo_differs_from_ddpo_inside_the_band_when_ratios_differ():
    # Unequal per-second ratios, all inside the band: the gradients are
    # -A sum_k q_k rho_k d(dblock_k) versus -A rho sum_k q_k d(dblock_k).
    clip = .05
    offsets = [.6 * clip, -.4 * clip, .2 * clip, -.3 * clip]
    script = {(2, i, s): offsets for i in range(3) for s in TIMESTEPS[i]}
    group = make_group()
    cfg = config(ddpo_passes=1, ddpo_clip=clip, lambda_local=0., max_grad_norm=1e9)
    segment = run("segment_ddpo", cfg, script=script, group=group)
    standard = run("ddpo", cfg, script=script, group=group)
    assert segment.metrics["ddpo_local_clip_fraction"] == 0
    assert standard.metrics["ddpo_ratio_outside_fraction"] == 0
    assert not torch.allclose(segment.grads[0], standard.grads[0], rtol=1e-4, atol=1e-6)


def test_segment_ddpo_at_lambda_zero_is_not_whole_clip_ppo():
    clip = .05
    script, _ = clipping_script(clip)
    group = clipping_group()
    cfg = config(ddpo_clip=clip, lambda_local=0., max_grad_norm=1e9)
    segment = run("segment_ddpo", cfg, lr=0., script=script, group=group)
    standard = run("ddpo", cfg, lr=0., script=script, group=group)
    assert not torch.allclose(segment.grads[0], standard.grads[0])
    expected = reference_gradient("segment_ddpo", cfg, {k[1:]: v for k, v in script.items()}, group)
    for g, e in zip(segment.grads, expected):
        torch.testing.assert_close(g, e.float(), rtol=1e-4, atol=1e-6)
    m = segment.metrics
    assert m["ddpo_clip_fraction"] is None
    # Lambda = 0: each second uses A_i. Out-of-band seconds 0 and 2 (rho > 1 + c) are clipped
    # where A_i > 0 (samples 0 and 2): 2 seconds x 2 timesteps x 2 samples.
    assert m["ddpo_local_clip_fraction"] == 8 / 48
    assert m["ddpo_local_ratio_outside_fraction"] == 12 / 48


@pytest.mark.parametrize("lam", [.7, 6.])
def test_segment_ddpo_uses_the_combined_clamped_advantage(lam):
    # lambda = 6 pushes a_i + lambda l_ik past adv_clip = 5 on in-band (unclipped) seconds,
    # e.g. sample 0 second 3: 1.2 + 6 = 7.2, so the clamp changes the gradient.
    clip = .05
    script, _ = clipping_script(clip)
    group = clipping_group()
    cfg = config(ddpo_clip=clip, lambda_local=lam, max_grad_norm=1e9)
    out = run("segment_ddpo", cfg, lr=0., script=script, group=group)
    script_phase = {k[1:]: v for k, v in script.items()}
    expected = reference_gradient("segment_ddpo", cfg, script_phase, group)
    for g, e in zip(out.grads, expected):
        torch.testing.assert_close(g, e.float(), rtol=1e-4, atol=1e-6)
    if lam > 5:
        unclamped = reference_gradient("segment_ddpo", dict(cfg, adv_clip=1e9), script_phase, group)
        assert not torch.allclose(unclamped[0], expected[0])


# ------------------------------------------------------------------------------- B5


def test_train_maps_each_ddpo_method_to_its_credit():
    from train import DDPO_CREDIT, DDPO_METHODS as TRAIN_METHODS

    assert TRAIN_METHODS == set(DDPO_METHODS) == set(DDPO_CREDIT)
    # Temporal arms need nonzero local credit; a fallback to 'standard' would silently turn
    # them into their lambda = 0 controls.
    assert DDPO_CREDIT == {"ddpo": "standard", "local_ddpo": "double_centered",
                           "segment_ddpo": "double_centered"}


def test_zero_passes_is_rejected():
    with pytest.raises(ValueError):
        run("ddpo", config(ddpo_passes=0))


def test_train_config_overrides_ddpo_defaults():
    from train import apply_ddpo_defaults

    assert apply_ddpo_defaults({}) == DDPO_DEFAULTS
    custom = {"ddpo_passes": 1, "ddpo_clip": 2e-4, "ddpo_kl_beta": 0.}
    assert apply_ddpo_defaults(dict(custom)) == custom
    assert apply_ddpo_defaults({"ddpo_clip": 3e-4})["ddpo_clip"] == 3e-4


@pytest.mark.parametrize("name", ["standard_nft.json", "pilot.json"])
def test_existing_configs_resolve_as_before(name):
    from train import apply_ddpo_defaults

    cfg = json.loads((ROOT / "configs" / name).read_text())
    before = dict(cfg)
    before.update(ddpo_passes=2, ddpo_clip=1e-4, ddpo_kl_beta=.04)
    after = apply_ddpo_defaults(dict(cfg))
    assert after == before and list(after) == list(before)
