"""ACE-Step v1 backend: pinned identities, the train.acestep block and pure helpers (no torch-model / GCCA imports, so
config resolution - ext/train_variant.apply_overrides, ext/run_ext.resolve - stays light). The policy itself is
algorithms/policy_v1.py; PHASE2_V1_IMPL.md documents every value."""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path

import torch

BACKEND = "acestep_v1"
ALIAS = "acestep_v1_upstream"
MODEL_CONFIG = "ACE-Step-v1-3.5B"
WEIGHTS_REPO = "ACE-Music/ACE-Step-v1-3.5B"
WEIGHTS_REVISION = "82cd0d7b6322bd28cd4e830fe675ddb6180ce36c"
WEIGHTS_MANIFEST_SHA256 = "5a360f6d76755a356b5e0b168b98fa86c117a022b3ae451c614e15b6d236c945"
CODE_REPO = "ace-step/ACE-Step"
CODE_COMMIT = "2571b814cadfee592e10db0daa14a629148981e9"
LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]
LATENT_C, LATENT_H = 8, 16
HOP_44K = 4096                                  # 44.1 kHz samples per latent frame (mel hop 512 x 8)
VOCODER_SR = 44100
LYRICS = "[Instrumental]"
LYRIC_IDS_INSTRUMENTAL = [261, 259, 1, 718, 1951, 763, 56, 1, 2]
TEXT_MAX_LENGTH = 256
# sha256 of every upstream file the policy imports (repo @ CODE_COMMIT; recomputed and checked at load)
UPSTREAM_SHA256 = {
    "acestep/__init__.py": "53e7839b5d44445c61cbac0e12bc018a2a2d135a447cbea7a74e3dc41fdc634b",
    "acestep/models/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "acestep/models/ace_step_transformer.py": "4dcc6846cb21bcc5c73fe7b2cf46897665c323a48b2b60fd7cf30af187874845",
    "acestep/models/attention.py": "3d96526855f1cdf725d99d26bf16699b3881b486bd34c8bd7d6013a1309300da",
    "acestep/models/customer_attention_processor.py": "e3fbe7f5541cd1751e3118b943d66d6fd73b7ef13b8c0e59732e9c9f537ace41",
    "acestep/models/lyrics_utils/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "acestep/models/lyrics_utils/lyric_encoder.py": "8ec6e6ca6eca564945fb7d5c83c895a36b863612400b245c62b44fc05e26230c",
    "acestep/music_dcae/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "acestep/music_dcae/music_dcae_pipeline.py": "1d57cfed52e94264e407d8715d966661806f34fbbdc2ef90f12b95ee85278f9a",
    "acestep/music_dcae/music_log_mel.py": "55fdba5c8b55ed9436511cb4fecf964988b81da8697451d28b103a8ade763be2",
    "acestep/music_dcae/music_vocoder.py": "dac829cf8c9968f70b35c77189bdbdc01689db05fd29945a113a8865e3965723",
    "acestep/schedulers/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "acestep/schedulers/scheduling_flow_match_euler_discrete.py": "d3d724dec32d4f2d3df62d4dc9de30c1b74c0d2602e19063ec00031e2f7ebe8d",
}
VOCAB_SHA256 = "c2a66ea48c478c0bb9acb5497144b926acdeaa37128faa799508d40f2b9cc558"   # lyrics_utils/vocab.json (S1)
# upstream scheduler sigmas for 50 steps, shift 3 (env_manifest.json, login node); checked against the live scheduler
TS50 = [1.0, 0.9931243658065796, 0.9860570430755615, 0.9787898063659668, 0.9713141322135925, 0.9636208415031433,
        0.9557003974914551, 0.9475425481796265, 0.9391363859176636, 0.9304704666137695, 0.9215325713157654,
        0.9123097062110901, 0.9027879238128662, 0.8929525017738342, 0.8827877640724182, 0.872276782989502,
        0.8614016175270081, 0.8501429557800293, 0.8384801745414734, 0.8263911604881287, 0.813852071762085,
        0.8008373379707336, 0.7873193025588989, 0.7732682228088379, 0.7586519122123718, 0.7434356212615967,
        0.7275816798210144, 0.71104896068573, 0.6937931180000305, 0.6757655143737793, 0.6569132208824158,
        0.6371784210205078, 0.6164975166320801, 0.5948008894920349, 0.5720117688179016, 0.5480455756187439,
        0.5228086709976196, 0.49619725346565247, 0.4680958390235901, 0.43837571144104004, 0.406892865896225,
        0.3734856843948364, 0.33797216415405273, 0.3001466393470764, 0.25977569818496704, 0.21659347414970398,
        0.17029574513435364, 0.12053270637989044, 0.06690017879009247, 0.008928571827709675, 0.0]

# the train.acestep block of a v1 run (replaces the 1.5 block; part of the training fingerprint)
V1_ACESTEP = {"backend": BACKEND, "model_config": MODEL_CONFIG, "weights_repo": WEIGHTS_REPO,
              "weights_revision": WEIGHTS_REVISION, "weights_manifest_sha256": WEIGHTS_MANIFEST_SHA256,
              "code_repo": CODE_REPO, "code_commit": CODE_COMMIT, "steps": 50, "shift": 3.0, "scheduler": "euler",
              "omega_scale": 0.0, "guidance": 1.0, "frames": 108, "trim": "tail", "lm_planner": False,
              "audio_subtype": "FLOAT", "text_max_length": TEXT_MAX_LENGTH, "dtype": "bf16"}


# ---------------------------------------------------------------------------------------------------- config
def is_v1(cfg_or_tc: dict) -> bool:
    tc = cfg_or_tc.get("train", cfg_or_tc)
    return (tc.get("acestep") or {}).get("backend") == BACKEND


def v1_train_section(tc: dict) -> dict:
    """The train section with the v1 backend (a new dict): acestep block -> V1_ACESTEP, LoRA targets -> v1 names."""
    out = copy.deepcopy(tc)
    out["acestep"] = dict(V1_ACESTEP)
    out["lora"] = dict(out["lora"], target_modules=list(LORA_TARGETS))
    return out


def output_samples(frames: int, sr: int = 48000) -> int:
    """Length of MusicDCAE.decode(sr) for T latent frames: torchaudio Resample(44100 -> sr) of 4096 T samples gives
    ceil(4096 T * sr / 44100) samples."""
    g = math.gcd(VOCODER_SR, int(sr))
    return -(-HOP_44K * int(frames) * (int(sr) // g) // (VOCODER_SR // g))


def frames_for(duration_s: float, sr: int = 48000) -> int:
    """Smallest latent length whose decoded clip covers duration_s (10 s -> 108; 107 frames give 477031 < 480000)."""
    n = int(round(float(duration_s) * sr))
    t = max(1, int(float(duration_s) * VOCODER_SR / HOP_44K))
    while output_samples(t, sr) < n:
        t += 1
    return t


def trim_tail(wave: torch.Tensor, n: int) -> torch.Tensor:
    """[C, N >= n] -> [C, n] (keeps the first n samples; refuses a short clip)."""
    if wave.ndim != 2 or wave.shape[-1] < n:
        raise RuntimeError(f"v1 decode gave {tuple(wave.shape)}, need [C, >= {n}]")
    return wave[:, :n].contiguous()


def seq_from_latent(lat: torch.Tensor) -> torch.Tensor:
    """[B, 8, 16, T] -> [B, T, 128] (the trainer / nft_loss layout)."""
    b, c, h, t = lat.shape
    return lat.permute(0, 3, 1, 2).reshape(b, t, c * h)


def latent_from_seq(x: torch.Tensor) -> torch.Tensor:
    """[B, T, 128] -> [B, 8, 16, T] (inverse of seq_from_latent)."""
    b, t, ch = x.shape
    if ch != LATENT_C * LATENT_H:
        raise ValueError(f"v1 latent sequence must have {LATENT_C * LATENT_H} channels, got {ch}")
    return x.reshape(b, t, LATENT_C, LATENT_H).permute(0, 2, 3, 1).contiguous()



def v1_root() -> Path:
    r = os.environ.get("ACESTEP_V1_ROOT")
    if r:
        return Path(r)
    e = os.environ.get("EXPR4_ROOT")
    if not e:
        raise RuntimeError("ACE-Step v1 root unknown: set ACESTEP_V1_ROOT or EXPR4_ROOT (default <EXPR4_ROOT>/../acestep_v1)")
    return Path(e).resolve().parent / "acestep_v1"
