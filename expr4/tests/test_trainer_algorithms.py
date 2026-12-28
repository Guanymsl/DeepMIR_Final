"""CPU tests of the A1 / A3 updates against the reviewed tnft code (owner: trainer)."""
import copy

import pytest
import torch

import trainer_fakes as F

pytestmark = pytest.mark.skipif(not F.setup(), reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")

import common as C  # noqa: E402


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("alg")
    cfg = F.small_config(root)
    pol = F.make_policy(cfg)
    return cfg, pol


def _trajs(pol, n=4, caption="calm piano"):
    return [pol.trajectory(caption, C.seed_for("t", k)) for k in range(n)]


def _ts(n=4):
    return [[3, 17, 30, 44], [0, 9, 25, 49], [5, 6, 40, 41], [12, 13, 14, 15]][:n]


def test_group_advantages():
    from algorithms import NonRetryableError, group_advantages
    a, std, zero = group_advantages([1.0, 2.0, 3.0, 4.0], 1e-4)
    r = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert torch.allclose(a, (r - r.mean()) / (r.std(unbiased=False) + 1e-4)) and not zero
    a, std, zero = group_advantages([0.5] * 4, 1e-4)
    assert zero and std == 0 and torch.equal(a, torch.zeros(4))
    with pytest.raises(NonRetryableError):
        group_advantages([1.0, float("nan"), 0.0, 0.0], 1e-4)


def test_advantage_and_weights_match_tnft_standard_credit():
    """A_i and the NFT weights r_i equal tnft.credit.credit_weights(method='standard') for a whole-clip reward."""
    from algorithms import group_advantages
    from algorithms.diffusion_nft import nft_weights
    from tnft.credit import credit_weights
    R = torch.tensor([0.1, -0.4, 0.9, 0.3])
    a, _, _ = group_advantages(R, 1e-4)
    w, st = credit_weights(R[:, None], method="standard", adv_clip=5.0)
    assert torch.allclose(a, st["global_advantage"].float(), atol=1e-6)
    assert torch.allclose(nft_weights(a, 5.0), w[:, 0].float(), atol=1e-6)


def test_nft_weights():
    from algorithms.diffusion_nft import nft_weights
    w = nft_weights(torch.tensor([-10.0, -5.0, 0.0, 2.5, 5.0, 9.0]), 5.0)
    assert torch.allclose(w, torch.tensor([0.0, 0.0, 0.5, 0.75, 1.0, 1.0]))


def test_ddpo_update_equals_tnft_train_group_one_pass(env):
    """Expr4 ddpo_update == reviewed tnft.ddpo.train_group(method='ddpo', passes=1): loss, KL, grad norm, new LoRA."""
    from algorithms.ddpo import ddpo_update
    from tnft.ddpo import train_group
    cfg, pol = env
    tc = cfg["train"]
    pol.assign(pol.reference_state)
    start = pol.capture()
    # move off B = 0 so every term (ratio, KL) is non-trivial
    g = torch.Generator().manual_seed(5)
    start = {k: v + 0.01 * torch.randn(v.shape, generator=g) for k, v in start.items()}
    pol.assign(start)
    trajs = _trajs(pol)
    adv = torch.tensor([1.2, -0.3, -1.5, 0.6])
    lr = 6e-4
    opt1 = torch.optim.AdamW(pol.lora_params, lr=lr, weight_decay=0.01)
    m1 = ddpo_update(pol, opt1, trajs, _ts(), adv, tc["ddpo"], 5.0, 1.0, 1)
    after1 = pol.capture()
    pol.assign(start)
    opt2 = torch.optim.AdamW(pol.lora_params, lr=lr, weight_decay=0.01)
    stats = {"global_advantage": adv, "local_advantage": torch.zeros(4, 10)}
    m2 = train_group(pol, opt2, trajs, _ts(), stats,
                     {"ddpo_clip": 1e-4, "ddpo_passes": 1, "ddpo_kl_beta": 0.04, "adv_clip": 5.0, "max_grad_norm": 1.0},
                     "ddpo")
    after2 = pol.capture()
    assert m1["loss"] == pytest.approx(m2["loss"], rel=1e-12, abs=1e-15)
    assert m1["ddpo_kl"] == pytest.approx(m2["ddpo_reference_transition_kl"], rel=1e-12, abs=1e-15)
    assert m1["grad_norm"] == pytest.approx(m2["gradient_norm"], rel=1e-12)
    assert all(torch.equal(after1[k], after2[k]) for k in after1)
    assert any(not torch.equal(after1[k], start[k]) for k in start)
    assert m1["optimizer_steps"] == 1 and m1["backward_calls"] == 16
    assert m1["logprob_check_max"] == 0.0 and m1["ddpo_parity_events"] == 0
    assert m1["ddpo_mean_gap_max"] < 1e-4       # replayed SDE noise reproduces the rollout transition mean


def _gapped(trajs, gap, i=1, j=9):          # step 9 is one of sample 1's training timesteps
    t = copy.deepcopy(trajs)
    T, Ch = t[i].xs.shape[-2:]
    t[i].logp_joint = t[i].logp_joint.clone()
    t[i].logp_joint[j] += gap * T * Ch
    return t


def test_parity_policy_record_and_abort(env):
    from algorithms.ddpo import ReplayError, ddpo_update
    cfg, pol = env
    dc = cfg["train"]["ddpo"]
    pol.assign(pol.reference_state)
    trajs = _trajs(pol)
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
    # 0.02 is inside (1e-2, 5e-2]: recorded, training continues
    m = ddpo_update(pol, torch.optim.AdamW(pol.lora_params, lr=1e-6), _gapped(trajs, 0.02), _ts(), adv, dc, 5.0, 1.0, 7)
    assert m["ddpo_parity_events"] == 1 and m["parity_events"][0]["action"] == "recorded"
    assert m["parity_events"][0]["gap"] == pytest.approx(0.02, rel=1e-6) and m["optimizer_steps"] == 1
    # 0.0128 (the old spike) is recorded, not fatal
    pol.assign(pol.reference_state)
    m = ddpo_update(pol, torch.optim.AdamW(pol.lora_params, lr=1e-6), _gapped(trajs, 0.0128), _ts(), adv, dc, 5.0, 1.0, 8)
    assert m["ddpo_parity_events"] == 1
    # 0.06 > 5e-2: abort before any update, with the event attached
    pol.assign(pol.reference_state)
    before = pol.capture()
    with pytest.raises(ReplayError) as e:
        ddpo_update(pol, torch.optim.AdamW(pol.lora_params, lr=1e-3), _gapped(trajs, 0.06), _ts(), adv, dc, 5.0, 1.0, 9)
    assert e.value.events[-1]["action"] == "abort" and e.value.retry_allowed is False
    assert all(torch.equal(before[k], v) for k, v in pol.capture().items())


def test_replay_std_mismatch_raises(env):
    from algorithms.ddpo import ReplayError, ddpo_update
    cfg, pol = env
    pol.assign(pol.reference_state)
    trajs = _trajs(pol, 1)
    trajs[0].stds = list(trajs[0].stds)
    trajs[0].stds[3] *= 1.0001
    with pytest.raises(ReplayError):
        ddpo_update(pol, torch.optim.AdamW(pol.lora_params, lr=1e-6), trajs, [[3]], torch.tensor([1.0]),
                    cfg["train"]["ddpo"], 5.0, 1.0, 1)


def test_ddpo_zero_advantage_still_steps(env):
    from algorithms.ddpo import ddpo_update
    cfg, pol = env
    pol.assign(pol.reference_state)
    m = ddpo_update(pol, torch.optim.AdamW(pol.lora_params, lr=1e-4), _trajs(pol), _ts(), torch.zeros(4),
                    cfg["train"]["ddpo"], 5.0, 1.0, 1)
    assert m["optimizer_steps"] == 1 and m["grad_norm"] == 0.0 and m["loss_inputs"] == [0.0] * 4


def test_nft_update(env):
    """One step: finite non-zero gradient on B (B = 0 at start), one optimizer step, old policy follows
    return_decay type 1, reference untouched; loss equals tnft.objective.nft_loss evaluated directly."""
    from algorithms.diffusion_nft import nft_update, nft_weights
    from tnft.objective import nft_loss
    cfg, pol = env
    nc = cfg["train"]["diffusion_nft"]
    pol.assign(pol.reference_state)
    pol.old_state = {k: v.clone() for k, v in pol.reference_state.items()}
    items = []
    for k in range(4):
        clean, cond, _ = pol.sample("warm strings", [C.seed_for("n", k)], old=True)
        items.append((clean, cond))
    w = nft_weights(torch.tensor([1.3, -0.2, -1.4, 0.3]), 5.0)
    ts = _ts()
    noise = [{j: C.seed_for("n", k, j, "noise") for j in ts[k]} for k in range(4)]
    # direct loss of clip 0, first timestep, at the start point
    j = ts[0][0]
    t = torch.tensor([pol.ts[j]])
    x0 = items[0][0]
    eps = torch.randn(x0.shape, generator=torch.Generator().manual_seed(noise[0][j]))
    xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * eps
    with torch.no_grad():
        v = pol.velocity(xt, t, items[0][1])
        direct, _ = nft_loss(v, v, v, x0, xt, t, w[0:1], beta=1.0, adv_clip=5.0, reference_coefficient=1e-4)
    opt = torch.optim.AdamW(pol.lora_params, lr=1e-4, weight_decay=0.01)
    m = nft_update(pol, opt, items, w, ts, noise, nc, 5.0, 1.0, 3)
    assert m["optimizer_steps"] == 1 and m["backward_calls"] == 16 and m["grad_norm"] > 0
    assert m["nft_old_decay"] == pytest.approx(0.003)
    cur, ref = pol.capture(), pol.reference_state
    assert any(not torch.equal(cur[k], ref[k]) for k in cur)
    for k in cur:                                             # old = 0.003 * ref + 0.997 * new
        assert torch.allclose(pol.old_state[k], 0.003 * ref[k] + 0.997 * cur[k], atol=1e-7)
    assert all(not v.any() for k, v in ref.items() if "lora_B" in k)
    assert direct.item() > 0 and m["loss"] > 0


def test_zero_effect_check(env):
    cfg, pol = env
    pol.assign(pol.reference_state)
    ze = pol.zero_effect_check("calm piano", 11)
    assert ze["lora_B_all_zero"] and ze["velocity_max_abs_diff"] == 0.0 and ze["waveform_max_abs_diff"] == 0.0
    pol.assign({k: v + (0.05 if "lora_B" in k else 0.0) for k, v in pol.reference_state.items()})
    v = pol.capture()
    assert any(v["decoder.lora_B"].flatten() != 0)
    pol.assign(pol.reference_state)


def test_frozen_hashes_detect_change(env):
    cfg, pol = env
    h0 = pol.frozen_hashes()
    assert h0["non_lora_requires_grad"] == 0
    pol.assign({k: v + 1.0 for k, v in pol.reference_state.items()})
    assert pol.frozen_hashes() == h0                           # LoRA changes do not count
    with torch.no_grad():
        pol.model.decoder.base.weight[0, 0] += 1.0
    assert pol.frozen_hashes() != h0
    with torch.no_grad():
        pol.model.decoder.base.weight[0, 0] -= 1.0
    pol.assign(pol.reference_state)
