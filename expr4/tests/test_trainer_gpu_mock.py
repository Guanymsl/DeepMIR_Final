"""Optional CUDA mock (EXPR4_TEST_GPU=1): the fake DiT on the GPU under bf16 autocast, so rollout / replay rounding,
CUDA noise generators and the parity / mean-gap diagnostics are exercised. < 300 MiB of VRAM. NOT a result."""
import os

import pytest
import torch

import trainer_fakes as F

pytestmark = pytest.mark.skipif(not (os.environ.get("EXPR4_TEST_GPU") == "1" and torch.cuda.is_available()
                                     and F.setup()), reason="set EXPR4_TEST_GPU=1 on a CUDA machine")

import common as C  # noqa: E402
import reward as RW  # noqa: E402


def test_gpu_ddpo_replay_and_nft(tmp_path):
    from algorithms.ddpo import ddpo_update
    from algorithms.diffusion_nft import nft_update, nft_weights
    cfg = F.small_config(tmp_path)
    pol = F.make_policy(cfg, device="cuda")
    trajs = [pol.trajectory("calm piano", C.seed_for("g", k)) for k in range(4)]
    ts = [[0, 10, 25, 49]] * 4
    m = ddpo_update(pol, torch.optim.AdamW(pol.lora_params, lr=1e-4), trajs, ts, torch.tensor([1.0, -1.0, 0.3, -0.3]),
                    cfg["train"]["ddpo"], 5.0, 1.0, 1)
    print("GPU mock DDPO: parity max", m["logprob_check_max"], "mean gap (sigma units)", m["ddpo_mean_gap_max"],
          "first pass", m["ddpo_first_pass_max"], "grad", m["grad_norm"])
    assert m["logprob_check_max"] < 1e-2 and m["ddpo_mean_gap_max"] < 0.05 and m["grad_norm"] > 0
    items = [pol.sample("warm strings", [k], old=True)[:2] for k in range(4)]
    noise = [{j: 100 * k + j for j in ts[k]} for k in range(4)]
    m = nft_update(pol, torch.optim.AdamW(pol.lora_params, lr=1e-4), items, nft_weights(torch.tensor([1.0, -1.0, 0.3, -0.3]), 5.0),
                   ts, noise, cfg["train"]["diffusion_nft"], 5.0, 1.0, 1)
    assert m["grad_norm"] > 0 and m["optimizer_steps"] == 1


def test_gpu_smoke_train(tmp_path):
    import train as T
    cfg = C.load_config(root=tmp_path)
    st = T.smoke(cfg, "train", policy=F.make_policy(cfg, device="cuda"), reward=RW.MockReward())
    rep = C.read_json(tmp_path / "smoke" / "train" / "SMOKE_REPORT.json")
    print("GPU mock smoke resources:", rep["resources"])
    assert st["state"] == "PASS", st.get("failed")
