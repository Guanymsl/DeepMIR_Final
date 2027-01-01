"""Matched regularization (ext/reg_match.py, ext/docs/PHASE2X_REG_PREREG.md section 4), CPU only: the runtime GCCA
flow-SDE transition, the fake ACE-Step policy (real recompute / update code, latents [1, 250, 64] = the real shape,
fp32), the real ExtTrainer, the P2X_REG YAMLs, the byte-identical resolution of every pre-existing YAML and the
trainer-digest rules. Tolerances are the pre-registered ones (never raised). NOT results."""
import hashlib
import json
import re
from pathlib import Path

import pytest
import torch
import yaml

import test_ext_train_helpers as H

pytestmark = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")

import common as C  # noqa: E402
import reward as RW  # noqa: E402
import trainer_fakes as F  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "ext" / "experiments"
BETA = 0.04
GRID_MEAN = 4.42796388e-3                     # uniform-grid mean of 0.04 w_k (PHASE2X_REG_PREREG.md section 2)
NEW = ["P2X_REG_smoke", "P2X_REG_ddpo_kl_s42", "P2X_REG_ddpo_mse_s42", "P2X_REG_ddpo_wmse_s42",
       "P2X_REG_nft_mse_s42", "P2X_REG_nft_wmse_s42", "P2X_REG_ckpt_diag"]
ARMS = NEW[1:6]
BARRIER = ["P3X_TEST_R0_s44", "P3X_TEST_R1_s44", "P3X_TEST_R2_s44"]


def _rm():
    from ext import reg_match as RM
    return RM


def _stub(steps=50, shift=1.0, a=0.7):
    return _rm().TransitionStub(steps, shift, a)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("regm")
    cfg = F.small_config(root)
    return cfg, F.make_policy(cfg)


@pytest.fixture
def tree(tmp_path_factory, tmp_path, monkeypatch):
    base = tmp_path_factory.getbasetemp() / "ext_train_formal"
    base.mkdir(exist_ok=True)
    return H.formal_tree(base, monkeypatch, tmp_path)


def _ts():
    return [[3, 17, 30, 44], [0, 9, 25, 49], [5, 6, 40, 41], [12, 13, 14, 15]]   # includes t = 1 (j 0), t = .02 (j 49)


def _perturbed(pol, scale=0.05, seed=5):
    pol.assign(pol.reference_state)
    g = torch.Generator().manual_seed(seed)
    start = {k: v + scale * torch.randn(v.shape, generator=g) for k, v in pol.capture().items()}
    pol.assign(start)
    return start


def _trajs(pol, n=4, caption="calm piano"):
    return [pol.trajectory(caption, C.seed_for("rm", k)) for k in range(n)]


def _grads(pol):
    return [p.grad.detach().clone() for p in pol.lora_params]


# ---------------------------------------------------------------------------------------------------- grid algebra
def test_grid_weights_runtime_closed_form_and_known_values():
    RM = _rm()
    s = _stub()
    w = RM.kl_weights(s)
    assert len(w) == 50 and s.ts[0] == 1.0 and s.ts[-1] == 0.0
    for j in range(50):
        assert w[j] == pytest.approx(RM.closed_form_weight(s.ts[j], s.ts[j + 1], s.ts[1], 0.7), rel=1e-12)
    c = [BETA * x for x in w]
    assert c[0] == min(c) == pytest.approx(BETA * 0.02 * 0.02 / (2 * 0.49), rel=1e-12)            # 1.633e-5
    assert c[49] == max(c) == pytest.approx(BETA * 1.245 ** 2 * 0.02 * 49 / (2 * 0.49), rel=1e-12)  # 0.0620
    assert sum(c) / 50 == pytest.approx(GRID_MEAN, rel=1e-8)
    h49 = sum(1.0 / m for m in range(1, 50))                       # closed form of the grid sum: 50 H_49 - 49
    assert sum(c) / 50 == pytest.approx((c[0] + BETA * 1.245 ** 2 * 0.02 / 0.98 * (50 * h49 - 49)) / 50, rel=1e-10)
    assert all(a < b for a, b in zip(c, c[1:]))
    assert w == RM.config_weights(C.load_config()["train"])         # the configured grid gives the same weights


def test_b_is_dmean_dv_and_mean_is_affine():
    RM = _rm()
    s = _stub()
    g = torch.Generator().manual_seed(1)
    for j in (0, 1, 24, 48, 49):
        a, b, sig = RM.transition_coefficients(s, j)
        x = torch.randn(7, dtype=torch.float64, generator=g)
        v = torch.randn(7, dtype=torch.float64, generator=g)
        mean, std = s.transition(x, v, j)
        jac = torch.autograd.functional.jacobian(lambda vv: s.transition(x, vv, j)[0], v)
        assert torch.allclose(jac, b * torch.eye(7, dtype=torch.float64), rtol=0, atol=1e-15)
        assert torch.allclose(mean, a * x + b * v, rtol=0, atol=1e-14) and std == sig


def test_t1_boundary_and_grid_refinement():
    RM = _rm()
    a0, b0, s0 = RM.transition_coefficients(_stub(), 0)
    assert b0 == pytest.approx(-0.02, rel=1e-12) and s0 == pytest.approx(0.7, rel=1e-12)    # s sqrt(-dt), s via t_1
    assert a0 == pytest.approx(1 - 0.49 / 0.02 * 0.02 / 2, rel=1e-12)
    for K in (50, 200, 1000):                     # w_K-1 -> (1 + a^2/2)^2 (1 - 1/K) / (2 a^2); w_0 = 1 / (2 a^2 K^2)
        w = RM.kl_weights(_stub(K))
        assert w[-1] == pytest.approx(1.245 ** 2 * (1 - 1 / K) / 0.98, rel=1e-9)
        assert w[0] == pytest.approx(1 / (0.98 * K * K), rel=1e-9)


def test_coefficient_forms_and_matching():
    RM = _rm()
    w = RM.kl_weights(_stub())
    wbar = sum(w) / 50
    assert RM.coefficients({"form": "velocity_mse", "coefficient": 4.428e-3}, w) == [4.428e-3] * 50
    kb = RM.coefficients({"form": "ddpo_weighted_mse", "kl_beta": BETA}, w)
    assert kb == [BETA * x for x in w]
    gm = RM.coefficients({"form": "ddpo_weighted_mse", "grid_mean": BETA * wbar}, w)
    assert all(a == pytest.approx(b, rel=1e-12) for a, b in zip(gm, kb))
    nft = RM.coefficients({"form": "ddpo_weighted_mse", "grid_mean": 1e-4}, w)
    assert sum(nft) / 50 == pytest.approx(1e-4, rel=1e-12)
    assert RM.effective_kl_beta({"form": "ddpo_weighted_mse", "grid_mean": 1e-4}, w) == pytest.approx(9.0335e-4, rel=1e-4)
    assert RM.effective_kl_beta({"form": "velocity_mse", "coefficient": 1.0}, w) is None
    assert 0 < abs(4.428e-3 / (BETA * wbar) - 1) <= 1e-5          # arm (b): the matched constant, 8.2e-6 off


# ---------------------------------------------------------------------------------------------------- fake policy (fp32)
def test_fake_policy_pair_kl_equals_weighted_mse(env):
    """Prereg 4.1: the formal KL line equals w_j mean |v - v_ref|^2 on the real recompute path (rel 1e-3)."""
    RM = _rm()
    cfg, pol = env
    _perturbed(pol)
    tr = _trajs(pol, 1)[0]
    w = RM.kl_weights(pol)
    assert w == RM.kl_weights(_stub())
    assert tuple(tr.xs.shape[-2:]) == (250, 64)                    # the real latent shape
    for j in (0, 1, 24, 25, 48, 49):
        with torch.no_grad():
            _, _, mean, v = pol.log_probability(tr, j)
            with pol.use_state(pol.reference_state):
                _, _, mref, vref = pol.log_probability(tr, j)
        kl = float((mean - mref).square().mean() / (2 * tr.stds[j] ** 2))
        wm = w[j] * float((v.float() - vref.float()).square().mean())
        assert kl > 0 and abs(wm - kl) <= 1e-3 * kl, (j, kl, wm)


def test_ddpo_update_reg_none_is_bit_identical_to_formal(env):
    from algorithms.ddpo import ddpo_update
    RM = _rm()
    cfg, pol = env
    start = _perturbed(pol, 0.01)
    trajs = _trajs(pol)
    adv = torch.tensor([1.2, -0.3, -1.5, 0.6])
    m1 = ddpo_update(pol, torch.optim.AdamW(pol.lora_params, lr=6e-4, weight_decay=0.01), trajs, _ts(), adv,
                     cfg["train"]["ddpo"], 5.0, 1.0, 1)
    a1 = pol.capture()
    pol.assign(start)
    m2 = RM.ddpo_update_reg(pol, torch.optim.AdamW(pol.lora_params, lr=6e-4, weight_decay=0.01), trajs, _ts(), adv,
                            cfg["train"]["ddpo"], 5.0, 1.0, 1, reg=None)
    assert set(m1) == set(m2) and all(m1[k] == m2[k] for k in m1)
    assert all(torch.equal(a1[k], v) for k, v in pol.capture().items())


def _ddpo_grads(pol, start, trajs, adv, dcfg, **kw):
    RM = _rm()
    pol.assign(start)
    m = RM.ddpo_update_reg(pol, torch.optim.SGD(pol.lora_params, lr=0.0), trajs, _ts(), adv, dcfg, 5.0, 1e9, 1, **kw)
    return m, _grads(pol)


@pytest.mark.parametrize("key", ["kl_beta", "grid_mean"])
@pytest.mark.parametrize("zero_adv", [True, False])
def test_ddpo_weighted_mse_reproduces_formal_kl_loss_and_gradient(env, zero_adv, key):
    """Prereg 4.2 (the parity test of arm (c)): loss and gradient of the weighted MSE == the formal beta KL (fp32)."""
    RM = _rm()
    cfg, pol = env
    dcfg = cfg["train"]["ddpo"]
    assert float(dcfg["kl_beta"]) == BETA
    start = _perturbed(pol, 0.05)
    trajs = _trajs(pol)
    adv = torch.zeros(4) if zero_adv else torch.tensor([1.2, -0.3, -1.5, 0.6])
    w = RM.kl_weights(pol)
    reg = {"form": "ddpo_weighted_mse", key: BETA if key == "kl_beta" else BETA * sum(w) / len(w)}
    m1, g1 = _ddpo_grads(pol, start, trajs, adv, dcfg, reg=None)
    m2, g2 = _ddpo_grads(pol, start, trajs, adv, dcfg, reg=reg, coefs=RM.coefficients(reg, w))
    assert m2["ddpo_kl"] == m1["ddpo_kl"] > 0 and m2["reference_deviation"] == m1["reference_deviation"]
    assert abs(m2["loss"] - m1["loss"]) <= 1e-4 * abs(m1["loss"]) + 1e-9
    assert abs(m2["reg_term"] - BETA * m1["ddpo_kl"]) <= 1e-3 * BETA * m1["ddpo_kl"]
    assert abs(m2["grad_norm"] - m1["grad_norm"]) <= 1e-3 * m1["grad_norm"]
    for a, b in zip(g1, g2):
        assert float((a - b).norm()) <= 1e-3 * float(a.norm()) + 1e-12
    assert m1["grad_norm"] > 0 and m2["reference_term_form"] == "ddpo_weighted_mse"
    assert m2["reg_coef_mean"] == pytest.approx(sum(BETA * w[j] for js in _ts() for j in js) / 16, rel=1e-12)


def test_ddpo_velocity_mse_gradient_is_constant_coefficient_mse(env):
    """Arm (b): with A = 0 the gradient is that of c mean_pairs mean |v - v_ref|^2 at the DDPO states (rel 1e-5);
    the logged deviation stays the exact KL."""
    RM = _rm()
    cfg, pol = env
    dcfg = cfg["train"]["ddpo"]
    start = _perturbed(pol, 0.05)
    trajs = _trajs(pol)
    c = 4.428e-3
    reg = {"form": "velocity_mse", "coefficient": c}
    m, g = _ddpo_grads(pol, start, trajs, torch.zeros(4), dcfg, reg=reg, coefs=RM.coefficients(reg, RM.kl_weights(pol)))
    m0, _ = _ddpo_grads(pol, start, trajs, torch.zeros(4), dcfg, reg=None)
    assert m["ddpo_kl"] == m0["ddpo_kl"] and m["reg_coef_mean"] == c
    pol.assign(start)
    for p in pol.lora_params:
        p.grad = None
    with torch.no_grad(), pol.use_state(pol.reference_state):
        vref = {(i, j): pol.log_probability(tr, j)[3].float() for i, tr in enumerate(trajs) for j in _ts()[i]}
    vals = []
    for i, tr in enumerate(trajs):
        for j in _ts()[i]:
            mse = (pol.log_probability(tr, j)[3].float() - vref[i, j]).square().mean()
            (c * mse / 16).backward()
            vals.append(float(mse.detach()))
    for a, p in zip(g, pol.lora_params):
        assert float((a - p.grad).norm()) <= 1e-5 * float(p.grad.norm())
    assert m["reg_velocity_mse"] == pytest.approx(sum(vals) / 16, rel=1e-6)
    assert m["reg_term"] == pytest.approx(c * sum(vals) / 16, rel=1e-6)


def test_ddpo_reference_frozen_and_guards(env):
    RM = _rm()
    cfg, pol = env
    start = _perturbed(pol, 0.05)
    ref_before = {k: v.clone() for k, v in pol.reference_state.items()}
    trajs = _trajs(pol)
    opt = torch.optim.AdamW(pol.lora_params, lr=1e-3)
    reg = {"form": "velocity_mse", "coefficient": 0.1}
    RM.ddpo_update_reg(pol, opt, trajs, _ts(), torch.tensor([1.0, -1.0, 0.5, -0.5]), cfg["train"]["ddpo"], 5.0, 1.0, 1,
                       reg=reg, coefs=[0.1] * 50)
    assert all(torch.equal(ref_before[k], pol.reference_state[k]) for k in ref_before)
    assert any(not torch.equal(start[k], v) for k, v in pol.capture().items())
    with pytest.raises(ValueError, match="one coefficient per grid index"):
        RM.ddpo_update_reg(pol, opt, trajs, _ts(), torch.zeros(4), cfg["train"]["ddpo"], 5.0, 1.0, 1, reg=reg)
    with pytest.raises(ValueError, match="not a DDPO form"):
        RM.ddpo_update_reg(pol, opt, trajs, _ts(), torch.zeros(4), cfg["train"]["ddpo"], 5.0, 1.0, 1,
                           reg={"form": "kl_sample"}, coefs=[0.1] * 50)


def _nft_items(pol):
    items = []
    for k in range(4):
        clean, cond, _ = pol.sample("warm strings", [C.seed_for("rmn", k)], old=False)
        items.append((clean, cond))
    return items, [{j: C.seed_for("rmn", k, j, "noise") for j in _ts()[k]} for k in range(4)]


def test_nft_update_reg_none_and_constant_coefficients_are_bit_identical(env):
    from algorithms.diffusion_nft import nft_update, nft_weights
    RM = _rm()
    cfg, pol = env
    nc = cfg["train"]["diffusion_nft"]
    start = _perturbed(pol, 0.01)
    items, noise = _nft_items(pol)
    old0 = {k: v.clone() for k, v in pol.reference_state.items()}
    w = nft_weights(torch.tensor([1.3, -0.2, -1.4, 0.3]), 5.0)

    def run(fn):
        pol.assign(start)
        pol.old_state = {k: v.clone() for k, v in old0.items()}
        m = fn(torch.optim.AdamW(pol.lora_params, lr=1e-4, weight_decay=0.01))
        return m, pol.capture(), {k: v.clone() for k, v in pol.old_state.items()}

    m1, a1, o1 = run(lambda o: nft_update(pol, o, items, w, _ts(), noise, nc, 5.0, 1.0, 3))
    for coefs in (None, [float(nc["reference_coefficient"])] * 50):
        m2, a2, o2 = run(lambda o: RM.nft_update_reg(pol, o, items, w, _ts(), noise, nc, 5.0, 1.0, 3, coefs=coefs))
        assert all(m1[k] == m2[k] for k in m1)
        assert all(torch.equal(a1[k], a2[k]) for k in a1) and all(torch.equal(o1[k], o2[k]) for k in o1)
    assert set(m2) - set(m1) == set(RM.REG_FIELDS)


def test_nft_profile_coefficients_gradient(env, monkeypatch):
    """Prereg 4.4 as amended (PHASE2X_REG_PREREG.md section 10): arm (e) with c_j = 1e-4 w_j / mean(w).
    (a) precondition: with old = current, A = 0 and every c_j = 0 the update gradient is exactly 0;
    (b) every tnft nft_loss call of the update receives reference_coefficient = c_j of its own grid index;
    (c) the update gradient equals the gradient of the hand-built sum_pairs nft_loss(c_j) / (G n) (rel 1e-5).
    The original form of (c) compared with sum c_j grad deviation / (G n) alone and failed (rel 3.0e-5 > 1e-5): autograd
    adds the deviation branch to one of the two exactly cancelling policy branches before the other, so the fp32 sum
    loses ~ulp(policy branch); the tolerance was not raised."""
    from algorithms.diffusion_nft import nft_weights               # (sets up the tnft path first)
    import tnft.objective as TO
    RM = _rm()
    cfg, pol = env
    nc = cfg["train"]["diffusion_nft"]
    start = _perturbed(pol, 0.05)
    items, noise = _nft_items(pol)
    wts = nft_weights(torch.zeros(4), 5.0)
    reg = {"form": "ddpo_weighted_mse", "grid_mean": 1e-4}
    coefs = RM.coefficients(reg, RM.kl_weights(pol))
    seen, real = [], TO.nft_loss

    def spy(*a, **kw):
        seen.append(kw["reference_coefficient"])
        return real(*a, **kw)

    def run(cs):
        pol.assign(start)
        pol.old_state = {k: v.clone() for k, v in start.items()}        # old = current
        m = RM.nft_update_reg(pol, torch.optim.SGD(pol.lora_params, lr=0.0), items, wts, _ts(), noise, nc, 5.0, 1e9,
                              3, coefs=cs)
        return m, _grads(pol)

    m0, g0 = run([0.0] * 50)
    assert all(not bool(g.any()) for g in g0)                        # (a)
    monkeypatch.setattr(TO, "nft_loss", spy)
    m, g = run(coefs)
    monkeypatch.setattr(TO, "nft_loss", real)
    assert seen == [coefs[j] for js in _ts() for j in js]             # (b)
    pol.assign(start)
    pol.old_state = {k: v.clone() for k, v in start.items()}
    for p in pol.lora_params:
        p.grad = None
    devs = []
    for k, (x0, cond) in enumerate(items):
        for j in _ts()[k]:
            t = torch.tensor([pol.ts[j]])
            eps = torch.randn(x0.shape, generator=torch.Generator().manual_seed(int(noise[k][j])))
            xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * eps
            with torch.no_grad():
                with pol.use_state(pol.old_state):
                    vo = pol.velocity(xt, t, cond)
                with pol.use_state(pol.reference_state):
                    vr = pol.velocity(xt, t, cond)
            loss, d = real(pol.velocity(xt, t, cond), vo, vr, x0, xt, t, wts[k:k + 1], beta=float(nc["beta"]),
                           adv_clip=5.0, reference_coefficient=coefs[j])
            (loss / 16).backward()
            devs.append((coefs[j], float(d["reference_deviation"])))
    for a, p in zip(g, pol.lora_params):                              # (c)
        assert float((a - p.grad).norm()) <= 1e-5 * float(p.grad.norm())
    assert m["reg_coef_mean"] == pytest.approx(sum(c for c, _ in devs) / 16, rel=1e-12)
    assert m["reg_term"] == pytest.approx(sum(c * d for c, d in devs) / 16, rel=1e-6)
    assert m["reference_term_form"] == "ddpo_weighted_mse"
    assert all(not v.any() for k, v in pol.reference_state.items() if "lora_B" in k)          # reference untouched


# ---------------------------------------------------------------------------------------------------- resolution
def test_reference_term_resolution_and_guards(tmp_path):
    from ext import train_variant as TV
    RM = _rm()
    full = C.load_config(root=tmp_path)
    fp0 = C.train_fingerprint(full)
    specs = {("ddpo", "b"): {"form": "velocity_mse", "coefficient": 4.428e-3},
             ("ddpo", "c"): {"form": "ddpo_weighted_mse", "kl_beta": 0.04},
             ("diffusion_nft", "e"): {"form": "ddpo_weighted_mse", "grid_mean": 1e-4}}
    fps = set()
    for (m, _), spec in specs.items():
        r = TV.apply_overrides(full, m, {"reference_term": spec}, n_train=200)
        assert r["train"]["ext"] == {"reference_term": spec, "changed": ["reference_term"]}
        assert r["train"]["ddpo"] == full["train"]["ddpo"] and r["train"]["diffusion_nft"] == full["train"]["diffusion_nft"]
        assert TV.expected_counts(r) == TV.expected_counts(full)
        fps.add(C.train_fingerprint(r))
        assert RM.label(m, r["train"]["ext"]["reference_term"])
    assert len(fps) == 3 and fp0 not in fps
    s = TV.apply_overrides(full, "ddpo", {"reference_term": specs[("ddpo", "b")], "seed": 43, "rounds": 3}, n_train=200)
    assert s["train"]["lora"]["init_seed"] == 43
    bad = [({"form": "velocity_mse", "coefficient": 1e-3}, "diffusion_nft", "does not apply"),
           ({"form": "velocity_mse"}, "ddpo", "exactly one"),
           ({"form": "ddpo_weighted_mse", "kl_beta": 0.04, "grid_mean": 1e-4}, "ddpo", "exactly one"),
           ({"form": "velocity_mse", "coefficient": 1e-3, "x": 1}, "ddpo", "exactly one"),
           ({"form": "velocity_mse", "coefficient": 0.0}, "ddpo", "> 0"),
           ({"form": "velocity_mse", "coefficient": -1.0}, "ddpo", "> 0"),
           ({"form": "velocity_mse", "coefficient": float("nan")}, "ddpo", "> 0"),
           ({"form": "velocity_mse", "coefficient": True}, "ddpo", "> 0"),
           ({"form": "velocity_mse", "coefficient": "4e-3"}, "ddpo", "> 0"),
           ({"form": "kl_sample", "kl_beta": 0.04}, "ddpo", "unknown"),
           ("velocity_mse", "ddpo", "mapping")]
    for spec, m, msg in bad:
        with pytest.raises(ValueError, match=msg):
            TV.apply_overrides(full, m, {"reference_term": spec}, n_train=200)
    ok = {"form": "ddpo_weighted_mse", "kl_beta": 0.04}
    for extra in ({"kl_beta": 0.02}, {"nft.reference_coefficient": 1e-3}, {"group_size": 8},
                  {"train_timesteps_per_sample": 2}, {"advantage": "batch_std"}, {"timestep_sampling": "stratified"},
                  {"adaptive_reference": {"target": 1e-3}}, {"backend": "acestep_v1"}, {"nft.old_decay": 0}):
        m = "diffusion_nft" if set(extra) & {"nft.reference_coefficient", "nft.old_decay", "adaptive_reference"} else "ddpo"
        with pytest.raises((ValueError, NotImplementedError)):
            TV.apply_overrides(full, m, {"reference_term": ok, **extra}, n_train=200)


def test_yaml_floats_parse_as_floats():
    for i in ("P2X_REG_ddpo_mse_s42", "P2X_REG_nft_wmse_s42"):
        e = yaml.safe_load((EXP / f"{i}.yaml").read_text(encoding="utf-8"))
        v = list(e["overrides"]["reference_term"].values())[1]
        assert isinstance(v, float) and v in (4.428e-3, 1e-4)


# ---------------------------------------------------------------------------------------------------- regression
def test_preexisting_yamls_resolve_byte_identically(tmp_path):
    """Every train_variant YAML / variant of base commit b1ba8eb (and the formal config, both methods) resolves to the
    same train fingerprint, sha256 of the canonical train section and expected counts as before reg_match existed."""
    from ext import train_variant as TV
    body = json.loads((HERE / "data" / "xreg_baseline_resolution.json").read_text(encoding="utf-8"))
    gold = body["entries"]
    assert body["base_commit"] == "b1ba8eb" and len(gold) == 148
    for key in ("formal", "formal_ddpo_no_override", "formal_diffusion_nft_no_override",
                "P2_VAR_nft_formal_s42_5090_rep2", "P2_DDPO_kl02", "XS_smoke_train/ddpo_mix"):
        assert key in gold, key
    full = C.load_config(root=tmp_path)

    def rec(r):
        return {"train_fingerprint": C.train_fingerprint(r), "train_sha256": hashlib.sha256(C.canonical(r["train"])).hexdigest(),
                "expected": TV.expected_counts(r)}

    got = {"formal": {"train_fingerprint": C.train_fingerprint(full),
                      "train_sha256": hashlib.sha256(C.canonical(full["train"])).hexdigest()}}
    for m in ("ddpo", "diffusion_nft"):
        got[f"formal_{m}_no_override"] = rec(TV.apply_overrides(full, m, {}, n_train=200))
    for p in sorted(EXP.glob("*.yaml")):
        e = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if e.get("type") != "train_variant" or p.stem.startswith("P2X_REG_"):
            continue
        vs = [(p.stem, e)] if not e.get("variants") else [(f"{p.stem}/{v.get('name')}", v) for v in e["variants"]]
        for key, v in vs:
            got[key] = rec(TV.apply_overrides(full, TV._method(v), v.get("overrides") or {}, n_train=200))
    assert set(got) >= set(gold)
    for k in gold:
        assert json.loads(json.dumps(got[k])) == gold[k], k
    assert gold["formal_ddpo_no_override"]["train_fingerprint"] == gold["formal"]["train_fingerprint"]
    for i in ("P2X_REG_ddpo_kl_s42", "P2X_REG_nft_mse_s42"):                 # the same-code controls are formal
        e = yaml.safe_load((EXP / f"{i}.yaml").read_text(encoding="utf-8"))
        r = TV.apply_overrides(full, TV._method(e), e["overrides"], n_train=200)
        assert rec(r) == gold[f"formal_{TV._method(e)}_no_override"]


# ---------------------------------------------------------------------------------------------------- digests
def test_reg_match_not_in_any_existing_trainer_digest():
    from ext import run_ext as R
    from ext import train_variant as TV
    assert "ext/reg_match.py" not in R.CODE_FILES and "ext/reg_match.py" not in R.TRAINER_CODE["train_variant"]
    assert "reg_match.py" not in TV.EXT_CODE
    assert not any(k.endswith("reg_match.py") for k in TV.ext_code_record())
    assert {k for k, v in R.TRAINER_CODE.items() if "ext/reg_match.py" in v} == {"reg_ckpt_diag"}
    here = R.EXT.parent

    def old_formula(kind):                                          # run_ext.code_sha256 at b1ba8eb
        h = hashlib.sha256()
        for f in R.CODE_FILES + R.TRAINER_CODE.get(kind or "", []):
            p = here / f
            h.update(f.encode() + b"\0" + (C.sha256_file(p).encode() if p.is_file() else b"missing") + b"\n")
        return h.hexdigest()

    for p in sorted(EXP.glob("*.yaml")):
        e = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        extra = R.optional_code(e)
        if p.read_text(encoding="utf-8").startswith(("# wave 28", "# wave 29", "# wave 32")):   # 28 (SFT_CODE or []) /
            assert "ext/reg_match.py" not in extra, p.stem          # 29, 32 (ext/w29.py or []): tests/test_w28_sft.py,
            continue                                                # tests/test_w29_pilots.py, test_w32_supplement.py
        if p.stem.startswith("SHUF_NFT_"):                          # shuffled-reward control: tests/test_reward_shuffle.py
            assert extra == ["ext/reward_shuffle.py"], p.stem
            continue
        if p.stem.startswith("RD_"):                                # RD1 trainings: tests/test_rd1_trainer.py
            assert extra == ["ext/rd1.py", "ext/band_reward.py"], p.stem
            continue
        if p.stem.startswith("FLIP_NFT_"):                          # reversed-reward runs: tests/test_f12_items.py
            assert extra == ["ext/reward_sign.py"], p.stem
            continue
        if p.stem in ("W33_E2B_M0_s42", "W33_E2B_M0_s43", "W33_E2B_M0_s44"):   # wave 33b: tests/test_reward_head.py
            assert extra == ["ext/reward_head.py", "ext/reward_head_server/m3_score_server.py", "ext/w29.py"], p.stem
            continue
        if p.stem.startswith("P2X_REG_"):
            uses = "reference_term" in json.dumps(e.get("overrides") or {}) + json.dumps(e.get("variants") or [])
            assert extra == (["ext/reg_match.py"] if uses else []), p.stem
            continue
        if R.p3_gen_models(e):                                      # P3D_EVD_*: gen_eval with p3:<ID>:<pick> models
            assert e["type"] == "gen_eval" and extra == R.P3_GEN_CODE and "ext/reg_match.py" not in extra, p.stem
            continue
        if R.p3e_gen_models(e):                                     # wave 27a P3EL_*: gen_eval with p3e:<ID>:<pick>
            assert e["type"] == "gen_eval" and extra == R.P3E_GEN_CODE and "ext/reg_match.py" not in extra, p.stem
            continue
        assert extra == [], p.stem
        assert R.code_sha256(e.get("type"), extra) == old_formula(e.get("type")), p.stem


# ---------------------------------------------------------------------------------------------------- trainer
def _train(cfg, pol, exp_id, method, overrides):
    from ext import train_variant as TV
    out = C.root(cfg) / "ext" / exp_id
    st = TV.run(cfg, H.exp(exp_id, method, overrides), out, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    assert st["counts"] == st["expected"]
    return out / "run", st


def _lora(rd, r):
    return torch.load(rd / "checkpoints" / f"round_{r:03d}" / "state.pt", map_location="cpu", weights_only=False)


def test_trainer_weighted_mse_tracks_formal_ddpo(tree):
    """Prereg 4.5: arm (c) through the real ExtTrainer reproduces arm (a) (per-round ddpo_kl and final LoRA, 1e-3)."""
    RM = _rm()
    cfg, pol = tree
    rd_a, st_a = _train(cfg, pol, "T00_reg_a", "ddpo", {})
    rd_c, st_c = _train(cfg, pol, "T00_reg_c", "ddpo", {"reference_term": {"form": "ddpo_weighted_mse", "kl_beta": 0.04}})
    la, lc = C.read_csv(rd_a / "training_log.csv"), C.read_csv(rd_c / "training_log.csv")
    assert len(la) == len(lc) == 3
    for x, y in zip(la, lc):
        ka, kc = float(x["ddpo_kl"]), float(y["ddpo_kl"])
        assert abs(ka - kc) <= 1e-3 * abs(ka), (x["round"], ka, kc)
        assert y["reference_term_form"] == "ddpo_weighted_mse" and float(y["kl_beta_used"]) == 0.04
        assert abs(float(y["reg_term"]) - 0.04 * kc) <= 1e-3 * 0.04 * kc + 1e-12
        assert "reference_term_form" not in x
    s0, sa, sc = _lora(rd_a, 0), _lora(rd_a, 3), _lora(rd_c, 3)
    assert all(torch.equal(s0["lora"][k], _lora(rd_c, 0)["lora"][k]) for k in s0["lora"])
    for k in sa["lora"]:
        d = float((sa["lora"][k] - s0["lora"][k]).norm())
        assert d > 0 and float((sc["lora"][k] - sa["lora"][k]).norm()) <= 1e-3 * d, k
    assert not any(n.endswith("reg_match.py") for n in sa["code_sha256"])
    assert set(sc["code_sha256"]) - set(sa["code_sha256"]) == set(RM.code_record())
    assert sc["code_sha256"][next(iter(RM.code_record()))] == next(iter(RM.code_record().values()))
    from ext import train_variant as TV
    # the handler's own STATUS keeps its convention (ext_code_record() digest, also for reference_term runs); under
    # run_ext that STATUS is then rewritten with run_ext.code_sha256(type, optional_code), which adds ext/reg_match.py
    digest = C.sha256_text(C.canonical(TV.ext_code_record()).decode())
    assert C.read_json(rd_a.parent / "STATUS.json")["code_sha256"] == digest
    assert C.read_json(rd_c.parent / "STATUS.json")["code_sha256"] == digest


def test_trainer_constant_mse_and_nft_profile_runs(tree):
    RM = _rm()
    from ext import train_variant as TV
    cfg, pol = tree
    w = RM.config_weights(cfg["train"])
    rd_b, _ = _train(cfg, pol, "T00_reg_b", "ddpo", {"reference_term": {"form": "velocity_mse", "coefficient": 4.428e-3}})
    rd_e, _ = _train(cfg, pol, "T00_reg_e", "diffusion_nft",
                     {"reference_term": {"form": "ddpo_weighted_mse", "grid_mean": 1e-4}})
    lb, le = C.read_csv(rd_b / "training_log.csv"), C.read_csv(rd_e / "training_log.csv")
    for row in lb:
        assert row["reference_term_form"] == "velocity_mse" and row["kl_beta_used"] == ""
        assert float(row["reg_coef_mean"]) == 4.428e-3
        assert float(row["reg_term"]) == pytest.approx(4.428e-3 * float(row["reg_velocity_mse"]), rel=1e-9)
        assert float(row["ddpo_kl"]) >= 0
    for row in le:
        js = [int(j) for clip in row["timesteps"].split("|") for j in clip.split(",")]
        assert row["reference_term_form"] == "ddpo_weighted_mse" and row["reference_coefficient_used"] == ""
        assert float(row["reg_coef_mean"]) == pytest.approx(sum(1e-4 * w[j] / (sum(w) / 50) for j in js) / len(js),
                                                            rel=1e-9)
        assert float(row["reg_velocity_mse"]) == pytest.approx(float(row["reference_deviation"]), rel=1e-12)
    for rd in (rd_b, rd_e):
        assert any(n.endswith("reg_match.py") for n in _lora(rd, 3)["code_sha256"])
    tc = TV.apply_overrides(cfg, "ddpo", {"reference_term": {"form": "velocity_mse", "coefficient": 4.428e-3}})["train"]
    bad = [dict(r, reg_coef_mean="0.5") for r in lb]
    assert RM.log_checks(lb, tc["ext"]["reference_term"], tc) == {"reg_columns_consistent": True}
    assert RM.log_checks(bad, tc["ext"]["reference_term"], tc) == {"reg_columns_consistent": False}
    tcc = TV.apply_overrides(cfg, "ddpo", {"reference_term": {"form": "ddpo_weighted_mse", "kl_beta": 0.04}})["train"]
    broken = [dict(r, reference_term_form="ddpo_weighted_mse", reg_coef_mean=str(
        sum(0.04 * w[j] for clip in r["timesteps"].split("|") for j in map(int, clip.split(","))) / 16),
        reg_term=str(2 * 0.04 * float(r["ddpo_kl"]) + 1e-6)) for r in lb]
    out = RM.log_checks(broken, tcc["ext"]["reference_term"], tcc)
    assert out["reg_columns_consistent"] and not out["reg_equiv_kl_parity"]


# ---------------------------------------------------------------------------------------------------- YAMLs
def test_new_yaml_ids_conventions_and_barrier(tmp_path):
    from ext import reg_ckpt_diag as RD
    from ext import run_ext as R
    from ext import train_variant as TV
    ids = {p.stem for p in EXP.glob("*.yaml")}
    order = json.loads((EXP / "ORDER.json").read_text(encoding="utf-8"))
    prefixes = {x["exp_prefix"] for x in order["items"]}
    # wave 26j Part B adds the two REG gates and their s43/s44 replicates (tested in test_w26j_rep_gates.py)
    partb = re.compile(r"P2X_REG_(rep_gate_(ddpo|nft)|(ddpo_mse|ddpo_kl|nft_wmse|nft_mse)_s4[34])")
    assert set(NEW) <= ids and sorted(i for i in ids if i.startswith("P2X_REG_") and not partb.fullmatch(i)) == sorted(NEW)
    old = (ids - set(NEW)) | prefixes
    for i in NEW:
        assert len(i) <= 48 and re.fullmatch(r"[A-Za-z0-9_]+", i) and not re.search(r"_r[2-9]$", i), i
        assert not [o for o in old if o.startswith(i) or i.startswith(o)], i
        assert not [o for o in NEW if o != i and (o.startswith(i) or i.startswith(o))], i
    full = C.load_config(root=tmp_path)
    for i in NEW:
        e = R.load_experiment(i)
        R.handler(e["type"])
        c = e["controller"]
        assert set(c) <= {"lane", "minutes", "mem_gb", "cpus", "after", "after_ended", "priority"}
        assert c["lane"] == 0 and c["mem_gb"] == 40 and c["cpus"] == 6
        assert c["priority"] == {"P2X_REG_smoke": 180, "P2X_REG_ddpo_kl_s42": 181, "P2X_REG_ddpo_mse_s42": 182,
                                 "P2X_REG_ddpo_wmse_s42": 183, "P2X_REG_nft_mse_s42": 184, "P2X_REG_nft_wmse_s42": 185,
                                 "P2X_REG_ckpt_diag": 186}[i]                   # wave 26i priorities
        assert c["minutes"] == 3 * e["minutes_estimate"]
    smoke = R.load_experiment("P2X_REG_smoke")
    assert smoke["controller"]["after"] == ["XS_smoke_train", "X00_devset"]
    assert smoke["controller"]["after_ended"] == BARRIER                       # lane-0 barrier
    assert "SMOKE" in smoke["question"] and smoke["reg_ckpt_diag"] == {"rounds": [3], "n_prompts": 1}
    assert all(v["overrides"]["rounds"] == 3 and v["resume_test"] for v in smoke["variants"])
    labels = {"P2X_REG_ddpo_kl_s42": "REPRODUCTION", "P2X_REG_ddpo_mse_s42": "ABLATION",
              "P2X_REG_ddpo_wmse_s42": "REPRODUCTION", "P2X_REG_nft_mse_s42": "REPRODUCTION",
              "P2X_REG_nft_wmse_s42": "ABLATION"}
    for i in ARMS:
        e = R.load_experiment(i)
        assert e["question"].startswith(labels[i])
        assert e["controller"]["after"] == ["XS_smoke_train", "X00_devset", "P2X_REG_smoke"]     # inherits the barrier
        assert "after_ended" not in e["controller"]
        p = TV.plan(full, dict(e), tmp_path / i, {"mock_rm": False, "limit_rounds": None, "limit_prompts": None})
        assert p["expected"]["rounds"] == 200 and p["cfg"]["train"]["lora"]["init_seed"] == 42
    diag = R.load_experiment("P2X_REG_ckpt_diag")
    assert diag["question"].startswith("ANALYSIS ONLY") and diag["targets"] == ARMS
    assert diag["controller"]["after"] == ["P2X_REG_smoke"] and diag["controller"]["after_ended"] == ARMS
    assert diag["matched"] == RD.MATCHED and diag["parity_tolerance"] == RD.PARITY_TOLERANCE == 1e-3
    assert diag["expected"] == RD.expected_counts(diag, 3, 50)
    assert diag["rounds"] == [50, 100, 150, 200]
