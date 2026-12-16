"""CPU tests for scripts/gradient_diagnostics_v2.py with a tiny LoRA-like mock velocity model."""
import copy
import math
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gradient_diagnostics_v2 as gd  # noqa: E402

F, C, D, R = 60, 4, 4, 2          # frames (2 per second over 30 s), channels, width, LoRA rank


def cfg(lam=1.):
    return {"duration": 30., "credit_resolution_seconds": 1, "steps": 10, "train_timesteps_per_sample": 2,
            "group_size": 4, "nft_beta": 1., "adv_clip": 5., "reference_coefficient": 1e-4, "lambda_local": lam,
            "_ts": [1 - i / 10 for i in range(10)]}


class Mock:
    """v = tanh(x (W0 + B A)^T) + 0.3 * M tanh(...) with M mixing frames (temporal interaction)."""

    def __init__(self, seed=0, trained=False):
        g = torch.Generator().manual_seed(seed)
        self.W0 = torch.randn(C, C, generator=g) * .5
        self.M = torch.randn(F, F, generator=g) / F
        self.A = torch.randn(R, C, generator=g).requires_grad_(True)
        self.B = (torch.randn(C, R, generator=g) * (.3 if trained else 0.)).requires_grad_(True)
        self.params = [self.A, self.B]
        # reference = LoRA with B = 0 (as at initialisation); equals the current policy when untrained
        self.init = [self.A.detach().clone(), torch.zeros_like(self.B.detach())]
        self.old_state = [p.detach().clone() + (.05 * torch.randn(p.shape, generator=g) if trained else 0)
                          for p in self.params]

    def velocity(self, xt, t, cond):
        h = torch.tanh(xt @ (self.W0 + self.B @ self.A).T * (1 + t[:, None, None]))
        return h + .3 * torch.einsum("fg,bgc->bfc", self.M, h) + cond["bias"]

    @contextmanager
    def use(self, state):
        keep = [p.detach().clone() for p in self.params]
        with torch.no_grad():
            for p, s in zip(self.params, state):
                p.copy_(s)
        try:
            yield
        finally:
            with torch.no_grad():
                for p, s in zip(self.params, keep):
                    p.copy_(s)

    def policy(self):
        same = lambda s: all(torch.equal(p.detach(), q) for p, q in zip(self.params, s))
        return gd.Policy(self.velocity, self.params, old=lambda: self.use(self.old_state),
                         ref=lambda: self.use(self.init), old_is_current=same(self.old_state),
                         ref_is_current=same(self.init))


def data(seed=1):
    g = torch.Generator().manual_seed(seed)
    items = [(torch.randn(1, F, C, generator=g), {"bias": torch.randn(1, F, C, generator=g) * .1}) for _ in range(4)]
    r = torch.randn(4, 30, generator=g) + torch.linspace(0, 1, 30)
    return items, r, torch.ones(4, 30, dtype=torch.bool)


ARMS = ["A3", "A5", "A6", "A6_perm", "A7", "A8", "M"]


def test_matched_scalar_preserves_final_frame_weight():
    _, rewards, mask = data()
    mask[0, -3:] = False
    mass = torch.linspace(1, 4, rewards.shape[-1]).expand_as(rewards)
    config = {**cfg(1.), "adv_clip": .8}
    aligned, stats = gd.arm_weights(rewards, mask, mass, "A6", config, 19)
    scalar, _ = gd.arm_weights(rewards, mask, mass, "M", config, 19)
    expected = (stats["q"] * aligned).sum(-1, keepdim=True)
    torch.testing.assert_close(scalar, torch.where(mask, expected, 0))
    torch.testing.assert_close((stats["q"] * scalar).sum(-1), expected[:, 0])


def test_matched_permutation_replicates():
    _, rewards, mask = data()
    mass = torch.ones_like(rewards)
    perm, _ = gd.arm_weights(rewards, mask, mass, "A6_perm@1", cfg(1.), 19)
    again, _ = gd.arm_weights(rewards, mask, mass, "A6_perm@1", cfg(1.), 19)
    other, _ = gd.arm_weights(rewards, mask, mass, "A6_perm@2", cfg(1.), 19)
    assert torch.equal(perm, again) and not torch.equal(perm, other)


def run(model, lam=1., arms=ARMS, targets=("loc:A6", "glob")):
    items, r, m = data()
    return gd.group_gradients(model.policy(), items, r, m, cfg(lam), arms, targets, 5, "test", log=lambda *a: None)


def direct(model, arm, lam=1.):
    """Arm gradient by plain backward of the full loss (the train.py way), no decomposition."""
    items, r, m = data()
    c = cfg(lam)
    mass = gd.frame_mass(30, F, duration=30., bin_seconds=1).expand_as(r)
    w, _ = gd.arm_weights(r, m, mass, arm, c, gd.seed_for(gd.TAG, "test", "placebo"))
    fw, fm = gd.frame_map(w, F, 30., m, bin_seconds=1)
    for p in model.params:
        p.grad = None
    for k, (x0, cond) in enumerate(items):
        steps = torch.randperm(c["steps"], generator=torch.Generator().manual_seed(
            gd.seed_for(gd.TAG, "test", k, "timestep")))[:c["train_timesteps_per_sample"]].tolist()
        for j in steps:
            t = torch.tensor([c["_ts"][j]])
            noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(gd.seed_for(gd.TAG, "test", k, j, "noise")))
            xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * noise
            with torch.no_grad():
                with model.use(model.old_state):
                    old = model.velocity(xt, t, cond)
                with model.use(model.init):
                    ref = model.velocity(xt, t, cond)
            cur = model.velocity(xt, t, cond)
            loss, _ = gd.nft_loss(cur, old, ref, x0, xt, t, fw[k:k + 1], beta=1., adv_clip=5.,
                                  reference_coefficient=1e-4, frame_valid=fm[k:k + 1])
            (loss / 8).backward()
    return torch.cat([p.grad.reshape(-1) for p in model.params]).double()


def test_lambda_zero_matches_standard():
    res = run(Mock(trained=True), lam=0.)
    g3 = gd.arm_gradient(res, "A3")
    for a in ("A5", "A6", "A6_perm"):            # same clip mapping: bit-identical weights and gradients
        assert torch.equal(res["weights"][a]["w"], res["weights"]["A3"]["w"])
        assert torch.equal(res["sample"][f"loc:{a}"], torch.zeros_like(res["sample"][f"loc:{a}"]))
        assert torch.equal(gd.arm_gradient(res, a), g3)
    for a in ("A7", "A8"):                       # projection / joint solvers: equal to rounding
        assert torch.allclose(gd.arm_gradient(res, a), g3, rtol=0, atol=1e-6 * float(g3.norm()))


@pytest.mark.parametrize("trained", [False, True])
def test_decomposition_equals_direct_backward(trained):
    model = Mock(trained=trained)
    res = run(model)
    for a in ARMS:
        g = gd.arm_gradient(res, a)
        ref = direct(Mock(trained=trained), a)
        assert torch.allclose(g, ref, rtol=1e-5, atol=1e-7 * float(ref.norm())), a


def test_blocks_sum_and_last_block_explicit():
    res = run(Mock(trained=True), targets=("loc:A6", "glob", "loc:A6_perm"))
    for tgt in ("loc:A6", "glob"):
        b = res["blocks"][tgt]
        assert b.shape[0] == 6
        assert torch.allclose(b.sum(0), res["sample"][tgt].sum(0), rtol=1e-6, atol=1e-12)
    # 10-second blocks: the derived last block (20-30 s) equals the two explicit/derived 5-second blocks.
    res10 = gd.group_gradients(Mock(trained=True).policy(), *data(), cfg(), ARMS, ("loc:A6",), 10, "test",
                               log=lambda *a: None)
    b5, b10 = res["blocks"]["loc:A6"], res10["blocks"]["loc:A6"]
    assert b10.shape[0] == 3
    tol = 1e-6 * float(b5.norm())
    assert torch.allclose(b10[0], b5[0] + b5[1], rtol=0, atol=tol)
    assert torch.allclose(b10[2], b5[4] + b5[5], rtol=0, atol=tol)


def test_null_component_exactly_zero_at_initial_policy():
    model = Mock(trained=False)
    pol = model.policy()
    assert pol.old_is_current and pol.ref_is_current
    res = run(model)
    assert res["stats"]["null_cotangent_max"] == 0.
    assert torch.equal(res["sample"]["null"], torch.zeros_like(res["sample"]["null"]))


def test_trained_null_component_nonzero():
    res = run(Mock(trained=True))
    assert res["stats"]["null_cotangent_max"] > 0


def build_optimizer(seed=0, steps=5):
    g = torch.Generator().manual_seed(seed)
    params = [torch.randn(3, 4, generator=g).requires_grad_(True), torch.randn(5, generator=g).requires_grad_(True)]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=.01)
    for _ in range(steps):
        for p in params:
            p.grad = torch.randn(p.shape, generator=g)
        torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
    return params, opt, g


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
@pytest.mark.parametrize("steps", [0, 5])
def test_optimizer_clone_is_exact(steps, device):
    cpu_params, opt, g = build_optimizer(steps=steps)
    params = [p.detach().to(device).clone().requires_grad_(True) for p in cpu_params]
    state = opt.state_dict() if steps else None
    saved = copy.deepcopy(opt.state_dict())
    grad = torch.randn(17, generator=g) * 3  # CPU gradient and clipping, as in the matched pilot
    original_grad = grad.clone()
    before = [p.detach().clone() for p in params]
    up = gd.adamw_update(params, grad, state, lr=1e-3, weight_decay=.01, max_norm=1.)
    # caller's parameters and optimizer state untouched
    assert all(torch.equal(p, b) for p, b in zip(params, before))
    assert torch.equal(grad, original_grad)
    after = opt.state_dict()
    for i in saved["state"]:
        for k in saved["state"][i]:
            assert torch.equal(saved["state"][i][k], after["state"][i][k])
    # the real optimizer, stepped once with the same gradient, moves the parameters by exactly `delta`
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=.01)
    if state is not None:
        opt.load_state_dict(saved)
    for p, gg in zip(params, gd.split_flat(grad, params)):
        p.grad = gg.to(device=p.device).clone()
    torch.nn.utils.clip_grad_norm_(params, 1.)
    opt.step()
    real = torch.cat([(p.detach() - b).reshape(-1).double() for p, b in zip(params, before)])
    assert torch.equal(real, up["delta"])
    # fp64 decomposition vs the fp32 parameter update: equal up to fp32 rounding of theta + delta
    assert up["clipped"] and up["manual_rel_error"] < 1e-3
    pieces = up["pieces"]
    total = pieces["weight_decay"] + pieces["carry"] + pieces["fresh"]
    assert float((total - up["delta"]).norm() / up["delta"].norm()) < 1e-3
    if steps == 0:                                    # first Adam step is sign-like: |update| = lr up to eps
        assert torch.allclose(pieces["adam_step"].abs(), torch.full_like(pieces["adam_step"], 1e-3), rtol=1e-4)
        assert up["fresh_optimizer"]


def test_ab_inner_matches_explicit():
    g = torch.Generator().manual_seed(3)
    mk = lambda: {"m1.lora_A.w": torch.randn(2, 6, generator=g), "m1.lora_B.w": torch.randn(5, 2, generator=g),
                  "m2.lora_A.w": torch.randn(2, 3, generator=g), "m2.lora_B.w": torch.randn(3, 2, generator=g)}
    x, y = gd.lora_pairs(mk()), gd.lora_pairs(mk())
    explicit = sum(float(((x[m][1] @ x[m][0]) * (y[m][1] @ y[m][0])).sum()) for m in x)
    assert math.isclose(gd.ab_inner(x, y), explicit, rel_tol=1e-12)


def test_across_known_values():
    X = torch.tensor([[1., 0.], [1., 0.], [1., 0.]])
    s = gd.across(X)
    assert s["trace_cov"] == 0 and s["mean_pairwise_cos"] == pytest.approx(1)
    Y = torch.tensor([[1., 0.], [-1., 0.]])
    s = gd.across(Y)
    assert s["trace_cov"] == pytest.approx(2.) and s["signal_unbiased"] == pytest.approx(-1.)


def test_init_lora_state_reproducible():
    a = gd.init_lora_state([("x.lora_A.w", (2, 4)), ("x.lora_B.w", (4, 2))], 42)
    b = gd.init_lora_state([("x.lora_B.w", (4, 2)), ("x.lora_A.w", (2, 4))], 42)
    assert torch.equal(a["x.lora_A.w"], b["x.lora_A.w"]) and not a["x.lora_B.w"].any()


def test_body_tail_edges_match_five_second_blocks():
    """Edges 0,24,30 (body 0-23 s, tail 24-29 s) partition the component; the tail equals the explicit
    5-second blocks 25-29 plus second 24 taken from edges 0,24,25,30."""
    res = run(Mock(trained=True))
    bt = gd.group_gradients(Mock(trained=True).policy(), *data(), cfg(), ARMS, ("loc:A6",), 5, "test",
                            log=lambda *a: None, block_edges=[0, 24, 30])
    fine = gd.group_gradients(Mock(trained=True).policy(), *data(), cfg(), ARMS, ("loc:A6",), 5, "test",
                              log=lambda *a: None, block_edges=[0, 24, 25, 30])
    b, f, b5 = bt["blocks"]["loc:A6"], fine["blocks"]["loc:A6"], res["blocks"]["loc:A6"]
    tol = 1e-6 * float(b5.norm())
    assert b.shape[0] == 2 and torch.allclose(b.sum(0), res["sample"]["loc:A6"].sum(0), rtol=0, atol=tol)
    assert torch.allclose(f[2], b5[5], rtol=0, atol=tol)
    assert torch.allclose(b[1], f[1] + f[2], rtol=0, atol=tol)
    with pytest.raises(ValueError):
        gd.group_gradients(Mock(trained=True).policy(), *data(), cfg(), ARMS, ("loc:A6",), 5, "test",
                           log=lambda *a: None, block_edges=[0, 24])


def test_matched_a6_strength_arms_share_rewards_and_match_the_fixed_controls():
    arms = ("A3", "A6", "A6@0", "A6@0.25", "A6@0.5")
    result = run(Mock(trained=True), arms=arms, targets=())
    for strength in (0., .25, .5, 1.):
        arm = f"A6@{strength:g}" if strength < 1 else "A6"
        observed = gd.arm_gradient(result, arm)
        expected = direct(Mock(trained=True), "A3" if not strength else "A6", lam=strength)
        torch.testing.assert_close(observed, expected, rtol=1e-5, atol=1e-7*float(expected.norm()))
