"""ACE-Step v1 policy against the REAL upstream code (CPU, login node): alias import + pinned file sha256, the weights
manifest (sizes; the full sha256 runs at every real load), real PEFT injection into a tiny random-init
ACEStepTransformer2DModel (2 blocks, no pretrained weights), the real upstream scheduler / Euler step and diffusers
randn_tensor through ExprV1Policy (text encoder and DCAE stay fake). Skipped unless $ACESTEP_V1_ROOT holds the
deployed v1 tree and peft / diffusers import. NOT results."""
import os
from pathlib import Path

import pytest
import torch

import test_ext_train_helpers as H

ROOT = Path(os.environ.get("ACESTEP_V1_ROOT", "/nonexistent"))
pytestmark = pytest.mark.skipif(not (H.READY and (ROOT / "repo" / "acestep").is_dir()),
                                reason="needs GCCA_ROOT and the deployed ACE-Step v1 tree ($ACESTEP_V1_ROOT)")

import common as C  # noqa: E402
import v1_fakes as VF  # noqa: E402


def _up():
    pytest.importorskip("peft")
    pytest.importorskip("diffusers")
    from algorithms import policy_v1 as V1
    return V1, V1.load_upstream(ROOT / "repo")


def test_upstream_pins_and_alias_import():
    V1, up = _up()
    rec = V1.verify_upstream(ROOT / "repo")
    assert rec["commit"] == V1.CODE_COMMIT and rec["files"] == len(V1.UPSTREAM_SHA256)
    assert set(up.files) <= set(V1.UPSTREAM_SHA256) and "acestep/pipeline_ace_step.py" not in up.files
    assert not torch.backends.cuda.matmul.allow_tf32 and torch.get_float32_matmul_precision() == "highest"
    import sys
    assert "acestep.pipeline_ace_step" not in sys.modules


def test_weights_manifest_sizes():
    V1, _ = _up()
    rec = V1.verify_weights(ROOT, V1.WEIGHTS_MANIFEST_SHA256, full=False)
    assert rec["files"] == 14 and rec["revision"] == V1.WEIGHTS_REVISION and rec["bytes"] == 8275795939
    with pytest.raises(RuntimeError, match="pinned"):
        V1.verify_weights(ROOT, "0" * 64, full=False)


def _tiny_policy(cfg):
    V1, up = _up()
    from diffusers.utils.torch_utils import randn_tensor
    torch.manual_seed(0)
    tr = up.transformer.ACEStepTransformer2DModel(num_layers=2, inner_dim=256, num_attention_heads=2,
                                                  attention_head_dim=128, text_embedding_dim=VF.D_TEXT).eval()
    parts = VF.parts(2)
    parts.transformer, parts.scheduler_cls, parts.randn, parts.inject = (tr, up.scheduler.FlowMatchEulerDiscreteScheduler,
                                                                         randn_tensor, V1.inject_lora)
    tc = V1.v1_train_section(cfg["train"])
    return V1, V1.ExprV1Policy(tc, cfg["duration_s"], cfg["sample_rate"], cfg["lyrics"], cfg["instrumental"],
                               device="cpu", parts=parts)


def test_tiny_real_transformer_through_the_policy(tmp_path):
    cfg = C.load_config(root=tmp_path)
    V1, pol = _tiny_policy(cfg)
    lay = pol.lora_info
    assert lay["n_blocks"] == 2 and lay["n_modules"] == 16 and not lay["outside_blocks"] and not lay["add_proj_adapted"]
    assert lay["suffixes"] == sorted(f"{a}.{b}" for a in ("attn", "cross_attn") for b in V1.LORA_TARGETS)
    assert all(p.dtype == torch.float32 for p in pol.lora_params) and pol.frozen_hashes()["non_lora_requires_grad"] == 0
    assert pol.ts == V1.TS50                                               # live upstream scheduler == pinned grid
    calls = {"n": 0}
    hooks = [m.register_forward_hook(lambda *a: calls.__setitem__("n", calls["n"] + 1))
             for n, m in pol.transformer.named_modules() if n.split(".")[-1] in ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out")]
    clean, cond, audios = pol.sample("calm solo piano", [42], old=False)
    for h in hooks:
        h.remove()
    assert calls["n"] == 0
    assert clean.shape == (1, 108, 128) and audios[0][0].shape == (2, 480000)
    n_lyr = len(V1.LYRIC_IDS_INSTRUMENTAL)
    assert cond["enc"].shape[1] == cond["enc_m"].shape[1] and bool((cond["enc_m"][:, -n_lyr:] == 1).all())
    # the trainer's velocity(x_t, t) == the sampler's DiT call at grid step j (layout + timestep convention)
    sched = pol._scheduler(50)
    lat = torch.randn(1, 8, 16, 108)
    c = {k: v for k, v in cond.items()}
    for j in (0, 17, 49):
        with torch.no_grad():
            a = pol._dit(lat, c, sched.timesteps[j].expand(1))
            b = pol.velocity(V1.seq_from_latent(lat), torch.tensor([pol.ts[j]]), c)
        assert torch.equal(V1.seq_from_latent(a).float(), b)
    ze = pol.zero_effect_check("calm solo piano", 3)
    assert ze["lora_B_all_zero"] and ze["velocity_max_abs_diff"] == 0.0 and ze["lora_toggle_layers"] == 16
    from algorithms.diffusion_nft import nft_update, nft_weights
    opt = torch.optim.AdamW(pol.lora_params, lr=1e-3)
    frozen = pol.frozen_hashes()
    items = [pol.sample("fast drums", [s], old=True)[:2] for s in (1, 2)]
    m = nft_update(pol, opt, items, nft_weights([1.0, -1.0], 5.0), [[0, 25], [10, 49]], [{0: 1, 25: 2}, {10: 3, 49: 4}],
                   cfg["train"]["diffusion_nft"], 5.0, 1.0, 1)
    assert m["grad_norm"] > 0 and torch.isfinite(torch.tensor(m["loss"])) and pol.frozen_hashes() == frozen
