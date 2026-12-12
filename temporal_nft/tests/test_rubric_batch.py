"""R2 multi-prompt rounds (scripts/train.py, cfg['prompts_per_update'] = B > 1), CPU only.

Batch-wide reward normalization as in the Rubric paper (App. A.5/A.10): rewards centered within
each prompt group, divided by one batch-level std, clipped to +-adv_clip. No ACE-Step import.
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from tnft.credit import credit_weights, frame_map, frame_mass  # noqa: E402
from tnft.objective import nft_loss  # noqa: E402
from train import (DDPO_METHODS, PHASES, PhaseTimer, accumulation_scale, batch_credit,  # noqa: E402
                   noise_seed, placebo_seed, prompts_per_update, round_counters, round_prompts,
                   seed_for, timestep_seed, to_device)

BASE = {"adv_clip": 5., "lambda_local": 1., "group_size": 4, "steps": 50,
        "train_timesteps_per_sample": 4, "shift_bins": 5}


def cfg(**kw):
    return {**BASE, **kw}


def rewards(B=3, G=4, T=30, seed=0, scales=None, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(B, G, T, generator=g, dtype=torch.float64)
    if scales is not None:
        r = r * torch.tensor(scales, dtype=torch.float64)[:, None, None]
    return r.to(dtype)


def full(r):
    return torch.ones_like(r, dtype=torch.bool)


def mass_for(r, frames=750):
    """Row-independent frame mass; 750 frames / 30 bins is uniform, 1000 / 30 is not."""
    T = r.shape[-1]
    return frame_mass(T, frames, duration=float(T), bin_seconds=1).to(r.dtype).expand_as(r)


def reference_weights(r, mask, mass, method, lam, clip, kind="raw"):
    """Independent transcription: ag = (R_b - mean_b)/denom_B, double-centered local / denom_B."""
    q = mass.double() * mask
    q = q / q.sum(-1, keepdim=True)
    rr = torch.where(mask, r.double(), 0)
    R = (q * rr).sum(-1)                                              # [B,G]
    if kind == "raw":
        sigma = R.reshape(-1).std(unbiased=False)
    else:
        sigma = (R - R.mean(-1, keepdim=True)).reshape(-1).std(unbiased=False)
    d = sigma + 1e-4
    out = []
    for b in range(r.shape[0]):
        ag = (R[b] - R[b].mean()) / d
        if method == "standard":
            local = torch.zeros_like(rr[b])
        else:
            local = (rr[b] - R[b][:, None]) / d
            local = local - (local * mask[b]).sum(0, keepdim=True) / mask[b].sum(0, keepdim=True).clamp_min(1)
            local = local - (q[b] * local).sum(-1, keepdim=True)
            local = torch.where(mask[b], local, 0)
        a = ag[:, None] + lam * local
        out.append(torch.where(mask[b], (.5 + a / (2 * clip)).clamp(0, 1), 0))
    return torch.stack(out)


# ---------------------------------------------------------------------------------------------
# (a) one prompt: kappa == 1 exactly and the weights are credit_weights' bit for bit
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("method,placebo", [("standard", "none"), ("double_centered", "none"),
                                            ("double_centered", "temporal_permutation"),
                                            ("clip_centered", "sample_shuffle")])
def test_single_prompt_is_credit_weights(method, placebo, dtype):
    r = rewards(1, 4, 30, seed=1, dtype=dtype)
    mask, mass = full(r), mass_for(r)
    w, s = batch_credit(r, mask, mass, cfg(), method, placebo, [7])
    w0, s0 = credit_weights(r[0], mask[0], mass[0], method=method, strength=1., adv_clip=5.,
                            mapping="clip", placebo=placebo, seed=7)
    assert float(s["per_prompt_kappa"][0]) == 1.
    assert torch.equal(w[0], w0)
    assert torch.equal(s["global_advantage"], s0["global_advantage"])
    assert torch.equal(s["local_advantage"], s0["local_advantage"])
    assert torch.equal(s["global_weight"], s0["global_weight"])


@pytest.mark.parametrize("method", ["standard", "double_centered", "group_centered", "direct_additive"])
def test_per_prompt_ablation_is_credit_weights(method):
    """batch_norm=False (kappa=1) reproduces the per-group trainer prompt by prompt."""
    r = rewards(3, 4, 30, seed=2, scales=[.3, 1., 4.])
    mask, mass = full(r), mass_for(r, 1000)
    w, s = batch_credit(r, mask, mass, cfg(batch_norm=False), method, "none", [1, 2, 3])
    assert torch.equal(s["per_prompt_kappa"], torch.ones(3, dtype=r.dtype))
    for b in range(3):
        wb, _ = credit_weights(r[b], mask[b], mass[b], method=method, strength=1., adv_clip=5.,
                               mapping="clip", seed=b + 1)
        assert torch.equal(w[b], wb)


# (b) batch normalization against an independent reference; one scale for global and local
@pytest.mark.parametrize("kind", ["raw", "prompt_centered"])
@pytest.mark.parametrize("method", ["standard", "double_centered"])
def test_matches_reference(method, kind):
    r = rewards(3, 4, 30, seed=3, scales=[.2, 1., 3.])
    r[1] += 2.  # prompt means differ too
    mask, mass = full(r), mass_for(r, 1000)
    c = cfg(lambda_local=1.7, batch_std=kind)
    w, s = batch_credit(r, mask, mass, c, method, "none", [0, 0, 0])
    ref = reference_weights(r, mask, mass, method, 1.7, 5., kind)
    assert torch.allclose(w, ref, atol=1e-12, rtol=0)
    if method == "standard":
        assert torch.equal(w, w[..., :1].expand_as(w))
    # Global and local terms carry the same per-prompt factor kappa_b = denom_b / denom_B.
    R = s["global_reward"].reshape(3, 4)
    denom_b = R.std(-1, unbiased=False) + 1e-4
    assert torch.allclose(s["per_prompt_kappa"], denom_b / s["batch_denom"], atol=0, rtol=1e-14)
    for b in range(3):
        _, sb = credit_weights(r[b], mask[b], mass[b], method=method, strength=1.7, adv_clip=5.)
        k = s["per_prompt_kappa"][b]
        assert torch.equal(s["global_advantage"][4 * b:4 * b + 4], k * sb["global_advantage"])
        assert torch.equal(s["local_advantage"][4 * b:4 * b + 4], k * sb["local_advantage"])


def test_masked_bins_match_reference():
    r = rewards(2, 4, 12, seed=4, scales=[.5, 2.])
    mask = full(r)
    mask[0, 1, -2:] = False
    mask[1, 3, 0] = False
    mass = frame_mass(12, 300, duration=12., bin_seconds=1).double().expand_as(r)
    w, _ = batch_credit(r, mask, mass, cfg(), "double_centered", "none", [0, 0])
    assert torch.allclose(w, reference_weights(r, mask, mass, "double_centered", 1., 5.), atol=1e-12, rtol=0)
    assert (w[~mask] == 0).all()


# (c) lambda = 0 removes the local term exactly
def test_lambda_zero_double_centered_equals_standard():
    r = rewards(3, 4, 30, seed=5, scales=[.5, 1., 2.])
    mask, mass = full(r), mass_for(r, 1000)
    wd, _ = batch_credit(r, mask, mass, cfg(lambda_local=0.), "double_centered", "none", [0] * 3)
    ws, _ = batch_credit(r, mask, mass, cfg(lambda_local=0.), "standard", "none", [0] * 3)
    assert torch.equal(wd, ws)


# (d) pre-clip local credit: zero-sum over the group per position and zero q-mean per row
def test_local_credit_zero_sum_per_prompt():
    r = rewards(3, 4, 30, seed=6, scales=[.3, 1., 5.])
    mask, mass = full(r), mass_for(r, 1000)
    _, s = batch_credit(r, mask, mass, cfg(), "double_centered", "none", [0] * 3)
    local = s["local_advantage"].reshape(3, 4, 30)
    q = s["q"].reshape(3, 4, 30)
    assert local.abs().max() > .1
    assert local.sum(1).abs().max() < 1e-12            # every prompt, every position
    assert (q * local).sum(-1).abs().max() < 1e-12     # every sample
    assert torch.allclose(s["global_advantage"].reshape(3, 4).sum(-1), torch.zeros(3, dtype=r.dtype), atol=1e-12)


# (e) prompts stay separate preference groups
def test_prompt_isolation():
    r = rewards(3, 4, 30, seed=7, scales=[.4, 1., 2.5])
    mask, mass = full(r), mass_for(r)
    seeds = [11, 12, 13]
    c = cfg()
    w, s = batch_credit(r, mask, mass, c, "double_centered", "temporal_permutation", seeds)
    perm = [2, 0, 1]
    wp, _ = batch_credit(r[perm], mask[perm], mass[perm], c, "double_centered", "temporal_permutation",
                         [seeds[i] for i in perm])
    assert torch.allclose(wp, w[perm], atol=1e-12, rtol=0)
    # Pooling the B*G samples into one group (what R2 must not do) gives different credit.
    pooled, _ = credit_weights(r.reshape(12, 30), mask.reshape(12, 30), mass.reshape(12, 30),
                               method="double_centered", adv_clip=5.)
    assert not torch.allclose(pooled.reshape(3, 4, 30), w, atol=1e-3)
    # Prompt 2's rewards reach prompt 0 only through denom_B (the kappa factor).
    r2 = r.clone()
    r2[2] = 7. * r2[2] + 3.
    w2, s2 = batch_credit(r2, mask, mass, c, "double_centered", "temporal_permutation", seeds)
    assert not torch.allclose(w2[0], w[0])
    k, k2 = s["per_prompt_kappa"][0], s2["per_prompt_kappa"][0]
    assert torch.allclose(s2["global_advantage"][:4] / k2, s["global_advantage"][:4] / k, atol=1e-12, rtol=0)
    assert torch.allclose(s2["local_advantage"][:4] / k2, s["local_advantage"][:4] / k, atol=1e-12, rtol=0)
    assert torch.allclose(k2 / k, s["batch_denom"] / s2["batch_denom"], atol=0, rtol=1e-14)
    # With per-prompt normalization prompt 0 does not see prompt 2 at all.
    a, _ = batch_credit(r, mask, mass, cfg(batch_norm=False), "double_centered", "none", seeds)
    b, _ = batch_credit(r2, mask, mass, cfg(batch_norm=False), "double_centered", "none", seeds)
    assert torch.equal(a[:2], b[:2])


# (f) raw vs prompt-centered batch std
def test_raw_and_prompt_centered_std():
    r = rewards(3, 4, 30, seed=8, scales=[.5, 1., 2.])
    mask, mass = full(r), mass_for(r)
    shifted = r.clone()
    shifted[1] += 50.
    out = {}
    for kind in ("raw", "prompt_centered"):
        out[kind] = [batch_credit(x, mask, mass, cfg(batch_std=kind), "double_centered", "none", [0] * 3)
                     for x in (r, shifted)]
    (_, raw0), (_, raw1) = out["raw"]
    (wc0, pc0), (wc1, pc1) = out["prompt_centered"]
    assert float(raw1["batch_reward_std"]) > 10 * float(raw0["batch_reward_std"])
    assert torch.allclose(pc1["batch_reward_std"], pc0["batch_reward_std"], atol=1e-12, rtol=0)
    assert torch.allclose(wc1, wc0, atol=1e-10, rtol=0)
    # Uniform shift of every prompt leaves the raw std unchanged too (the global mean is removed).
    _, raw2 = batch_credit(r + 50., mask, mass, cfg(), "double_centered", "none", [0] * 3)
    assert torch.allclose(raw2["batch_reward_std"], raw0["batch_reward_std"], atol=1e-12, rtol=0)


# ---------------------------------------------------------------------------------------------
# (g) microbatch-1 accumulation of loss/(B*G*t) = gradient of the full-batch mean NFT loss
B_, G_, S_, F_, C_, T_ = 2, 3, 2, 12, 5, 6


def nft_problem(seed=0):
    g = torch.Generator().manual_seed(seed)
    N = B_ * G_
    rnd = lambda *shape: torch.randn(*shape, generator=g, dtype=torch.float64)
    x0, noise = rnd(N, F_, C_), rnd(N, S_, F_, C_)
    t = .05 + .9 * torch.rand(N, S_, generator=g, dtype=torch.float64)
    W0, Wold, Wref = rnd(C_, C_), rnd(C_, C_), rnd(C_, C_)
    valid = torch.ones(N, F_, dtype=torch.bool)
    valid[1, -3:] = False
    return x0, noise, t, W0, Wold, Wref, valid


def full_batch_grad(weights, seed=0):
    x0, noise, t, W0, Wold, Wref, valid = nft_problem(seed)
    W = W0.clone().requires_grad_(True)
    total = 0.
    for s in range(S_):
        ts = t[:, s]
        xt = (1 - ts[:, None, None]) * x0 + ts[:, None, None] * noise[:, s]
        loss, _ = nft_loss(xt @ W, xt @ Wold, xt @ Wref, x0, xt, ts, weights, beta=.7, adv_clip=5.,
                           reference_coefficient=1e-3, frame_valid=valid)
        total = total + loss / S_
    total.backward()
    return W.grad


def accumulated_grad(weights, seed=0):
    x0, noise, t, W0, Wold, Wref, valid = nft_problem(seed)
    W = W0.clone().requires_grad_(True)
    for n in range(B_ * G_):          # prompt-major (b, k)
        for s in range(S_):            # timesteps j of that sample
            ts = t[n, s:s + 1]
            xt = (1 - ts[:, None, None]) * x0[n:n + 1] + ts[:, None, None] * noise[n:n + 1, s]
            loss, _ = nft_loss(xt @ W, xt @ Wold, xt @ Wref, x0[n:n + 1], xt, ts, weights[n:n + 1],
                               beta=.7, adv_clip=5., reference_coefficient=1e-3, frame_valid=valid[n:n + 1])
            (loss / accumulation_scale(B_, G_, S_)).backward()
    return W.grad


def frame_weights(c):
    r = rewards(B_, G_, T_, seed=9, scales=[.2, 3.])
    mask = full(r)
    mass = frame_mass(T_, F_, duration=float(T_), bin_seconds=1).double().expand_as(r)
    w, _ = batch_credit(r, mask, mass, c, "double_centered", "none", [0] * B_)
    fw = torch.cat([frame_map(w[b], F_, float(T_), mask[b], bin_seconds=1)[0] for b in range(B_)])
    return fw, r, mask, mass


def test_microbatch_accumulation_equals_full_batch():
    weights = torch.rand(B_ * G_, F_, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    assert torch.allclose(accumulated_grad(weights), full_batch_grad(weights), atol=1e-12, rtol=1e-10)
    assert accumulation_scale(1, 4, 4) == 4 * 4  # B == 1: the original group_size * len(js)


def test_accumulation_alone_is_not_batch_normalization():
    fw_batch, r, mask, mass = frame_weights(cfg())
    fw_prompt, _, _, _ = frame_weights(cfg(batch_norm=False))
    g_batch = accumulated_grad(fw_batch)
    # The accumulated gradient with batch-normalized weights is the full-batch gradient of the
    # reference (denom_B) weights ...
    ref = reference_weights(r, mask, mass, "double_centered", 1., 5.)
    fw_ref = torch.cat([frame_map(ref[b], F_, float(T_), mask[b], bin_seconds=1)[0] for b in range(B_)])
    assert torch.allclose(g_batch, full_batch_grad(fw_ref), atol=1e-12, rtol=1e-10)
    # ... whereas accumulating per-prompt-normalized groups gives a different update.
    assert not torch.allclose(accumulated_grad(fw_prompt), g_batch, atol=1e-6, rtol=1e-4)


# ---------------------------------------------------------------------------------------------
# (h) configuration guard (no ACE-Step)
@pytest.mark.parametrize("extra", [{}, {"mapping": "joint"}, {"smoothing": "multiscale"},
                                   {"reward_noise": {"kind": "x", "strength": 1.}},
                                   {"prompts_per_update": 1, "mapping": "projection"}])
def test_single_prompt_configs_unchanged(extra):
    c = cfg(**extra)
    before = dict(c)
    assert prompts_per_update(c, "double_centered") == 1
    assert prompts_per_update(c, "ddpo") == 1
    assert c == before  # never writes defaults back (records of B == 1 runs stay identical)


@pytest.mark.parametrize("extra,method", [
    ({"mapping": "joint"}, "double_centered"), ({"mapping": "projection"}, "double_centered"),
    ({"mapping": "sigmoid"}, "standard"), ({}, "global_preserving"),
    ({"smoothing": "moving_average"}, "double_centered"), ({"smoothing": "coarse_multiscale"}, "double_centered"),
    ({"normalization": "position"}, "double_centered"),
    ({"reward_noise": {"kind": "gaussian", "strength": .5}}, "double_centered"),
    ({}, "direct"), ({"batch_std": "median"}, "double_centered"), ({"batch_norm": "yes"}, "double_centered"),
] + [({}, m) for m in sorted(DDPO_METHODS)])
def test_multi_prompt_rejects_unsupported(extra, method):
    with pytest.raises(ValueError):
        prompts_per_update(cfg(prompts_per_update=4, **extra), method)


@pytest.mark.parametrize("value", [0, -2, 2.0, True, "4"])
def test_invalid_prompt_counts(value):
    with pytest.raises(ValueError):
        prompts_per_update(cfg(prompts_per_update=value), "standard")


def test_multi_prompt_accepts_supported():
    assert prompts_per_update(cfg(prompts_per_update=4), "double_centered") == 4
    assert prompts_per_update(cfg(prompts_per_update=8, mapping="clip"), "global_preserving") == 8
    assert prompts_per_update(cfg(prompts_per_update=2, batch_std="prompt_centered", batch_norm=False),
                              "standard") == 2
    r = rewards(2, 4, 30)
    with pytest.raises(ValueError):
        batch_credit(r, full(r), mass_for(r), cfg(mapping="projection"), "double_centered", "none", [0, 0])


# ---------------------------------------------------------------------------------------------
# Round bookkeeping: prompts, seeds, counters
def test_round_prompts():
    prompts = [{"example_id": f"p{i}"} for i in range(10)]
    schedule = torch.randperm(10, generator=torch.Generator().manual_seed(42)).tolist()
    for u in range(25):  # B == 1 is the original choice
        assert round_prompts(prompts, schedule, u, 1) == [prompts[schedule[u % len(schedule)]]]
    seen = [p for u in range(10) for p in round_prompts(prompts, schedule, u, 3)]
    assert seen == [prompts[schedule[i % 10]] for i in range(30)]  # epochs in schedule order
    for u in range(10):
        ids = [p["example_id"] for p in round_prompts(prompts, schedule, u, 4)]
        assert len(set(ids)) == 4  # no duplicate prompt (identical seeds) within a round
    with pytest.raises(ValueError):
        round_prompts(prompts, schedule, 0, 11)


def test_seed_keys():
    s, u = 42, 7
    for k in range(4):  # B == 1: the trainer's original seed expressions
        assert timestep_seed(s, u, 0, k, 1) == seed_for(s, u, k, "timestep")
        for j in (0, 13):
            assert noise_seed(s, u, 0, k, j, 1) == seed_for(s, u, k, j, "noise")
    assert placebo_seed(s, u, "abc", 1) == seed_for(s, u, "placebo")
    ts = {timestep_seed(s, u, b, k, 3) for b in range(3) for k in range(4)}
    ns = {noise_seed(s, u, b, k, j, 3) for b in range(3) for k in range(4) for j in range(4)}
    assert len(ts) == 12 and len(ns) == 48
    assert placebo_seed(s, u, "a", 3) != placebo_seed(s, u, "b", 3)
    assert placebo_seed(s, u, "a", 3) == seed_for(s, u, "a", "placebo")


def test_single_group_path_keeps_original_expressions():
    """Guard: the B == 1 loop still uses the original seeds, credit call and loss scaling."""
    src = (ROOT / "scripts/train.py").read_text(encoding="utf-8")
    for line in ["t0=time.time();p=prompts[schedule[update%len(schedule)]]",
                 "seed=seed_for(cfg['seed'],update,p['example_id'],k)",
                 "seed=seed_for(cfg['seed'],update,'placebo')",
                 "seed_for(cfg['seed'],update,k,'timestep')",
                 "seed_for(cfg['seed'],update,k,j,'noise')",
                 "(loss/(cfg['group_size']*len(js))).backward()",
                 "opt.step();decay=gen.update_old(update+1,cfg['old_decay_type'])"]:
        assert line in src, line


@pytest.mark.parametrize("B", [1, 4])
def test_counters_accumulate(B):
    c = cfg()
    G, t, steps = c["group_size"], c["train_timesteps_per_sample"], c["steps"]
    for update in range(5):
        generated = (update + 1) * B * G   # restored from the checkpoint on resume / fork
        row = round_counters(c, generated, B, update)
        assert row["sampling_rounds"] == update + 1 and row["prompts_per_update"] == B
        assert row["training_timestep_evaluations"] == (update + 1) * B * G * t
        assert row["denoiser_backward_evals"] == row["training_timestep_evaluations"]
        assert row["denoiser_forward_evals"] == (update + 1) * B * G * (steps + 3 * t)
    assert round_counters(c, 8, 1, 1, is_ddpo=True)["training_timestep_evaluations"] is None


def test_to_device_and_timer():
    cond = {"enc": torch.randn(1, 3, 4), "attn": torch.ones(1, 3, dtype=torch.long), "note": "x"}
    back = to_device(to_device(cond, "cpu"), "cpu")
    assert back["note"] == "x" and all(torch.equal(back[k], cond[k]) for k in ("enc", "attn"))
    timer = PhaseTimer()
    for phase in PHASES:
        timer.lap(phase)
    log = timer.log()
    assert set(log) == {f"time_{p}" for p in PHASES} and min(log.values()) >= 0
