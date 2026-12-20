"""Unit tests and standalone local GPU/CPU verification for the 6 Rubric-aligned DiffusionNFT practices:
  1. Multi-prompt batch (prompts_per_round=8) + batch-wide std advantage normalization (advantage='batch_std')
  2. High timestep coverage (39/40 = 99%) + shifted flow-matching grid (acestep.steps=40, acestep.shift=3.0)
  3. Adapter weight EMA (official NVlabs warm-up decay, persisted in checkpoint, used for val & EVD)
  4. Reference regularization (nft.reference_coefficient=1e-3, nft.beta, abort_reference_deviation guard)
  5. Fixed shorter stopping budget (rounds=125 -> checkpoints [0, 50, 100, 125])
  6. LoRA r/alpha/gaussian init (std=1/r, B=0), fp32 precision, weight_decay

Runnable both via pytest AND directly via `python expr4/tests/test_rubric_nft_alignment.py` (no gcca_experiment or
ACE-Step weights required; runs real ExtTrainer + real expr4/algorithms/diffusion_nft.py + real tnft.objective.nft_loss
on local CUDA GPU if available, otherwise CPU).
"""
from __future__ import annotations

import hashlib
import math
import os
import sys
import tempfile
import types
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch import nn
import yaml

EXPR4_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPR4_DIR.parent
TNFT_ROOT = REPO_ROOT / "temporal_nft"
for p in (str(EXPR4_DIR), str(TNFT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import common as C  # noqa: E402
import train as T  # noqa: E402
from ext import estimators as E  # noqa: E402
from ext import train_variant as TV  # noqa: E402
from tnft.objective import nft_loss  # noqa: E402

FORMAL_FP_FULL = "6dd49a6579ead421db8e3b4de317fa193580565a8d3d193a1c026531c6f825b9"
T33_FP = "14621412cc7e9b9568c04890c8193271a180bca668368aff8e0113eb9a88a3e2"
DDPO_DUAL_FP = "2791547535f75a00e58e94d35d0854ef685d2b950bcb49061a8181d010f6edb4"


def shifted_time_grid(steps: int, shift: float) -> list[float]:
    """ACE-Step / SD3 rectified-flow shifted grid: t_s = shift * t / (1 + (shift - 1) * t), t in linspace(1, 0, steps+1)."""
    ts = np.linspace(1.0, 0.0, int(steps) + 1, dtype=np.float64)
    s = float(shift)
    out = (s * ts) / (1.0 + (s - 1.0) * ts)
    out[-1] = 0.0
    return [float(x) for x in out]


def _ensure_standalone_setup_paths():
    """Allow importing expr4/algorithms/diffusion_nft.py & policy.py without GCCA_ROOT installed locally, while still
    using the REAL temporal_nft/tnft/objective.py (exact reviewed sha256) and REAL expr4/algorithms/diffusion_nft.py."""
    import algorithms as ALG
    if os.environ.get("GCCA_ROOT") and (Path(os.environ["GCCA_ROOT"]) / "src").is_dir():
        return
    # Verify real temporal_nft reviewed hashes are untouched!
    h = ALG.tnft_hashes()
    bad = sorted(k for k, v in h.items() if v != ALG.REVIEWED_TNFT[k])
    assert not bad, f"temporal_nft reviewed files modified: {bad}"
    # Provide lightweight in-memory stub ONLY for gcca imports used by policy.py top-level import
    if "gcca" not in sys.modules:
        g_mod = types.ModuleType("gcca")
        g_common = types.ModuleType("gcca.common")
        g_common.load_yaml = lambda p: yaml.safe_load(Path(p).read_text(encoding="utf-8"))
        g_ace = types.ModuleType("gcca.ace_step")
        g_pol = types.ModuleType("gcca.ace_step.policy")
        g_pol.time_grid = shifted_time_grid

        class _StubGuidedPolicy:
            pass

        g_pol.GuidedPolicy = _StubGuidedPolicy
        sys.modules["gcca"] = g_mod
        sys.modules["gcca.common"] = g_common
        sys.modules["gcca.ace_step"] = g_ace
        sys.modules["gcca.ace_step.policy"] = g_pol
    if "tnft.ddpo" not in sys.modules:
        d_mod = types.ModuleType("tnft.ddpo")

        class _StubDDPOGenerator:
            pass

        d_mod.DDPOGenerator = _StubDDPOGenerator
        d_mod.ppo_loss = None
        sys.modules["tnft.ddpo"] = d_mod
    ALG.setup_paths = lambda check=True: h


# ---------------------------------------------------------------------------------------------------- standalone RF double
class StandaloneLoRADecoder(nn.Module):
    """Multi-band rectified-flow velocity denoiser with real LoRA (lora_A, lora_B, scaling = alpha / r).
    Channels 0..C//2-1 represent musical/structural content (prompt-aligned, generated primarily at large t);
    Channels C//2..C-1 represent high-frequency spectral detail (refined primarily at small t)."""

    def __init__(self, C: int = 32, r: int = 8, alpha: float = 8.0, base_seed: int = 0):
        super().__init__()
        self.C, self.r, self.alpha = C, int(r), float(alpha)
        self.scaling = float(alpha) / float(r)
        g = torch.Generator().manual_seed(base_seed)
        self.base = nn.Linear(C, C)
        with torch.no_grad():
            # Base velocity gently drifts x_t -> prompt target (cond['target']) with small coupling
            self.base.weight.copy_(torch.randn(C, C, generator=g) * 0.04)
            self.base.bias.zero_()
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.zeros(self.r, C))
        self.lora_B = nn.Parameter(torch.zeros(C, self.r))
        self.adapters_on = True

    def enable_adapters(self, on: bool):
        self.adapters_on = bool(on)

    def forward(self, x: torch.Tensor, t: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # In rectified flow, x_t = (1-t) x_0 + t eps, true velocity v = eps - x_0.
        # At time t, moving toward target gives v_base ≈ (x - target) + small base mixing.
        # Notice: structural channels (low freq) are sensitive to large t; detail channels (high freq) to small t!
        half = self.C // 2
        t_col = t.to(x.dtype).reshape(-1, 1, 1)
        gate_lo = (0.35 + 0.65 * t_col)               # large t strongly controls musical structure
        gate_hi = (1.0 - 0.70 * t_col)                # small t strongly controls high-freq spectral rolloff
        gate = torch.cat([gate_lo.expand(-1, 1, half), gate_hi.expand(-1, 1, self.C - half)], dim=-1)
        out = (x - target) * 0.65 + self.base(x)
        if self.adapters_on:
            delta = ((x @ self.lora_A.t().to(x.dtype)) @ self.lora_B.t().to(x.dtype)) * self.scaling
            out = out + delta * gate
        return out


class StandaloneRFPolicy:
    """Standalone GPU/CPU rectified-flow policy implementing the exact interface of Expr4Policy / NFTGenerator
    for local verification without requiring GCCA or ACE-Step 1.5 weights."""

    def __init__(self, cfg: dict, device: str = "cpu", C_dim: int = 32, T_frames: int = 16):
        from algorithms.policy import PolicyExtras, gaussian_lora_init, state_sha256
        tc = cfg["train"]
        self.device = device
        self.C_dim, self.T_frames = C_dim, T_frames
        self.sample_rate = int(cfg["sample_rate"])
        self.audio_len = int(round(float(cfg["duration_s"]) * self.sample_rate))
        self.steps = int(tc["acestep"]["steps"])
        self.shift = float(tc["acestep"]["shift"])
        self.K = self.steps
        self.ts = shifted_time_grid(self.steps, self.shift)
        self.r = int(tc["lora"]["r"])
        self.alpha = float(tc["lora"]["alpha"])
        self.init_mode = str(tc["lora"].get("init", "kaiming"))
        self.fp32 = str((tc.get("precision") or {}).get("decoder", "bf16_autocast")) == "fp32"
        self.model = nn.Module()
        self.model.decoder = StandaloneLoRADecoder(C=C_dim, r=self.r, alpha=self.alpha).to(device)
        dec = self.model.decoder
        self.lora_named = [("decoder.lora_A", dec.lora_A), ("decoder.lora_B", dec.lora_B)]
        self.lora_params = [p for _, p in self.lora_named]
        self.init_lora(int(tc["lora"]["init_seed"]))
        if self.init_mode == "gaussian":
            gaussian_lora_init(self, int(tc["lora"]["init_seed"]), self.r)
        for p in self.lora_params:
            p.data = p.data.float()
        self.reference_state = self.capture()
        self.old_state = self.capture()
        self.last_clean = self.last_cond = None
        self._state_sha256 = state_sha256
        self._extras = PolicyExtras

    def init_lora(self, seed: int) -> None:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        with torch.no_grad():
            for name, p in self.lora_named:
                if "lora_B" in name:
                    p.zero_()
                else:
                    # PEFT kaiming_uniform(a=sqrt(5)) -> bound = 1 / sqrt(fan_in)
                    bound = 1.0 / math.sqrt(p.shape[1])
                    p.copy_(torch.empty(p.shape).uniform_(-bound, bound, generator=g).to(p.device, p.dtype))

    def gpu_name(self) -> str:
        dev = torch.device(self.device)
        return torch.cuda.get_device_name(dev) if dev.type == "cuda" and torch.cuda.is_available() else "cpu"

    def capture(self) -> dict:
        return {n: p.detach().float().cpu().clone() for n, p in self.lora_named}

    @torch.no_grad()
    def assign(self, state: dict) -> None:
        for n, p in self.lora_named:
            p.copy_(state[n].to(p.device, p.dtype))

    @contextmanager
    def use_state(self, state: dict):
        cur = self.capture()
        self.assign(state)
        try:
            yield
        finally:
            self.assign(cur)

    def lora_sha256(self, state: dict | None = None) -> str:
        return self._state_sha256(state if state is not None else self.capture())

    def frozen_modules(self) -> dict:
        return {"dit": self.model}

    @torch.no_grad()
    def frozen_hashes(self) -> dict:
        return self._extras.frozen_hashes(self)

    def lora_toggles(self) -> list:
        return [self.model.decoder]

    @contextmanager
    def adapters_disabled(self):
        self.model.decoder.enable_adapters(False)
        try:
            yield
        finally:
            self.model.decoder.enable_adapters(True)

    @torch.no_grad()
    def zero_effect_check(self, caption: str, seed: int) -> dict:
        return self._extras.zero_effect_check(self, caption, seed)

    def _cond(self, caption: str) -> dict:
        h = int(hashlib.sha256(caption.encode()).hexdigest()[:8], 16)
        g = torch.Generator(device="cpu").manual_seed(h)
        # Prompt target: structural (low-freq) channels have prompt-specific targets; high-freq channels near +0.6
        # (representing healthy natural high-frequency energy in clean music).
        half = self.C_dim // 2
        lo = torch.randn(1, 1, half, generator=g) * 0.8
        hi = torch.full((1, 1, self.C_dim - half), 0.6) + torch.randn(1, 1, self.C_dim - half, generator=g) * 0.1
        target = torch.cat([lo, hi], dim=-1).expand(1, self.T_frames, self.C_dim).clone()
        return {"target": target, "prompt_difficulty": float((h % 100) / 100.0)}

    def velocity(self, x: torch.Tensor, t: torch.Tensor, cond: dict) -> torch.Tensor:
        target = cond["target"].to(self.device)
        if not self.fp32 and torch.device(self.device).type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = self.model.decoder(x.to(self.device), t.to(self.device), target)
            return out.float()
        return self.model.decoder(x.to(self.device).float(), t.to(self.device).float(), target.float()).float()

    def _audio(self, clean: torch.Tensor) -> torch.Tensor:
        # Pack latent summary into [2, audio_len] float32 waveform (keeps exact duration_s * sample_rate shape!)
        half = self.C_dim // 2
        lo_mean = clean[0, :, :half].mean(dim=0)      # [half]
        hi_mean = clean[0, :, half:].mean(dim=0)      # [half]
        t = torch.linspace(0.0, 1.0, self.audio_len)
        # Low-band carrier encodes structural latent; high-band carrier encodes HF energy
        lo_amp = float(torch.sigmoid(lo_mean.mean()).item()) * 0.3 + 0.05
        hi_amp = float(torch.clamp(hi_mean.mean(), -2.0, 2.0).item())
        wave = lo_amp * torch.sin(2.0 * math.pi * 220.0 * t) + 0.15 * math.tanh(hi_amp) * torch.sin(2.0 * math.pi * 6000.0 * t)
        # Embed compact summary in first C_dim samples of channel 1 (or keep audio valid & non-silent)
        ch0 = wave.float()
        ch1 = wave.float().clone()
        # Store exact latent mean vector in ch1[:C_dim] scaled small so waveform stays valid & audible
        ch1[:self.C_dim] = clean[0].mean(dim=0).float().cpu() * 0.01
        return torch.stack([ch0, ch1], dim=0)

    @torch.no_grad()
    def sample(self, caption: str, seeds: list[int], old: bool = True):
        state = self.old_state if old else self.capture()
        cond = self._cond(caption)
        with self.use_state(state):
            g = torch.Generator(device="cpu").manual_seed(int(seeds[0]))
            x = torch.randn(1, self.T_frames, self.C_dim, generator=g).to(self.device)
            for k in range(self.K):
                t = torch.tensor([self.ts[k]], device=self.device)
                v = self.velocity(x, t, cond)
                x = x + (self.ts[k + 1] - self.ts[k]) * v
        self.last_clean = x.detach().float().cpu().clone()
        self.last_cond = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in cond.items()}
        return self.last_clean.clone(), self.last_cond, [(self._audio(self.last_clean), self.sample_rate)]

    def generate(self, caption: str, seed: int, state: dict):
        with self.use_state(state):
            _, _, audios = self.sample(caption, [seed], old=False)
        return audios[0]

    @torch.no_grad()
    def update_old(self, step: int, decay_type: int = 1) -> float:
        if decay_type == 0:
            decay = 0.0
        elif decay_type == 1:
            decay = min(0.5, max(0.0, step * 0.001))
        elif decay_type == 2:
            decay = min(0.999, max(0.0, (step - 75) * 0.0075))
        else:
            raise ValueError(decay_type)
        for n, p in self.lora_named:
            self.old_state[n].mul_(decay).add_(p.detach().float().cpu(), alpha=1.0 - decay)
        return decay


class LowPassBiasedReward:
    """Synthetic proxy RM modeling M3's documented pathology (X05/X06):
      - True musical quality Q_true(x, prompt): rewards alignment of low-freq structural channels to the prompt target
        AND penalizes destroying high-frequency natural energy (hf_mean dropping below natural +0.6).
      - Proxy reward R_proxy(x, prompt):
          + weak true prompt alignment signal (0.25 * alignment)
          + SPURIOUS low-pass shortcut (+0.60 * (-hf_mean), rewarding dull / low-passed audio, like M3's 4 kHz LPF bias!)
          + prompt-level offset (heterogeneous prompt difficulty -> inter-prompt variance)
          + per-clip stochastic noise (sigma=0.06)
    """

    def __init__(self, C_dim: int = 32, lpf_bias: float = 0.60, noise_std: float = 0.06):
        self.C_dim = C_dim
        self.lpf_bias = float(lpf_bias)
        self.noise_std = float(noise_std)

    def _target_lo(self, text: str) -> tuple[np.ndarray, float]:
        h = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
        g = torch.Generator(device="cpu").manual_seed(h)
        half = self.C_dim // 2
        lo = (torch.randn(half, generator=g) * 0.8).numpy()
        prompt_offset = ((h % 200) / 200.0 - 0.5) * 1.6   # large inter-prompt variance (~0.46 std)
        return lo, prompt_offset

    def decompose(self, waves: torch.Tensor, texts: list[str]) -> dict:
        half = self.C_dim // 2
        proxy, true_q, hf_vals, align_vals = [], [], [], []
        for i, text in enumerate(texts):
            lat_mean = (waves[i, 1, :self.C_dim].detach().cpu().numpy() * 100.0)
            lo_hat, hi_hat = lat_mean[:half], lat_mean[half:]
            lo_tgt, p_off = self._target_lo(text)
            align = -float(np.mean((lo_hat - lo_tgt) ** 2))
            hf_level = float(np.mean(hi_hat))
            hf_penalty = -float((hf_level - 0.6) ** 2)
            # Deterministic per-clip observation noise keyed by waveform content
            nh = int(hashlib.sha256(lat_mean.tobytes()).hexdigest()[:8], 16)
            rng = np.random.default_rng(nh)
            eps = float(rng.normal(0.0, self.noise_std))
            r_p = p_off + 0.35 * align + self.lpf_bias * (-hf_level) + eps
            q_t = align + 0.8 * hf_penalty
            proxy.append(r_p)
            true_q.append(q_t)
            hf_vals.append(hf_level)
            align_vals.append(align)
        return {
            "proxy": np.asarray(proxy, dtype=np.float64),
            "true_quality": np.asarray(true_q, dtype=np.float64),
            "hf_level": np.asarray(hf_vals, dtype=np.float64),
            "alignment": np.asarray(align_vals, dtype=np.float64),
        }

    def score(self, waves: torch.Tensor, sr: int, texts: list[str]) -> np.ndarray:
        return self.decompose(waves, texts)["proxy"]

    def info(self) -> dict:
        return {"kind": "synthetic_lpf_biased_rm", "lpf_bias": self.lpf_bias, "noise_std": self.noise_std}

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------------------------------- unit tests
def test_backward_compatibility_and_existing_yamls():
    """Verify formal config fingerprint, T33/DDPO dual fingerprints, and ALL existing T*.yaml & P2_*.yaml remain unchanged."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        full = C.load_config(root=tmp)
        assert C.train_fingerprint(full) == FORMAL_FP_FULL, "Formal fingerprint changed!"
        # No-op overrides (including new keys set to formal defaults) produce exact formal config & fingerprint
        for m in C.METHODS:
            noop = {
                "seed": 42, "learning_rate": full["train"]["methods"][m]["learning_rate"], "rounds": 200,
                "group_size": 4, "prompts_per_round": 1, "train_timesteps_per_sample": 4,
                "acestep.steps": 50, "acestep.shift": 1.0, "advantage": "group_std", "prompt_order": "formal",
                "lora.r": 8, "lora.alpha": 8, "lora.init": "kaiming",
                "lora.target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
                "weight_decay": 0.01, "precision": "bf16_autocast", "ema": False,
                "abort_reference_deviation": False,
            }
            noop.update({"kl_beta": 0.04} if m == "ddpo" else {"nft.reference_coefficient": 1e-4, "nft.beta": 1.0})
            out = TV.apply_overrides(full, m, noop, n_train=200)
            assert out["train"] == full["train"] and "ext" not in out["train"]
            assert C.train_fingerprint(out) == FORMAL_FP_FULL

        # T33 and DDPO legacy adaptive_reference fingerprints unchanged
        t33 = TV.apply_overrides(full, "diffusion_nft", {"adaptive_reference": {"delta": 0.05}}, n_train=200)
        assert C.train_fingerprint(t33) == T33_FP
        ddpo_d = TV.apply_overrides(full, "ddpo", {"adaptive_reference": {}}, n_train=200)
        assert C.train_fingerprint(ddpo_d) == DDPO_DUAL_FP

        # Every existing train_variant YAML (including T01..T45 and P2_RUB_full*) plans & matches its `expected`!
        exp_dir = EXPR4_DIR / "ext" / "experiments"
        checked = 0
        for yf in sorted(exp_dir.glob("*.yaml")):
            e = yaml.safe_load(yf.read_text(encoding="utf-8"))
            if e.get("type") == "train_variant" and not e.get("variants"):
                m = TV._method(e)
                cfg = TV.apply_overrides(full, m, e.get("overrides") or {}, n_train=200)
                if e.get("expected") is not None:
                    assert TV.expected_counts(cfg) == e["expected"], f"{yf.name} expected mismatch"
                checked += 1
        assert checked >= 80, f"Expected >= 80 train_variant YAMLs checked, got {checked}"


def test_six_practices_math_and_overrides():
    """Verify exact math and override resolution for all 6 Rubric practices."""
    _ensure_standalone_setup_paths()
    with tempfile.TemporaryDirectory() as td:
        full = C.load_config(root=Path(td))
        # 1. Multi-prompt + batch_std math
        R = np.array([[0.1, 0.2, 0.3, 0.4], [1.0, 1.05, 1.1, 1.15]])
        adv_raw, sig_raw = E.batch_std(R, mode="raw")
        assert math.isclose(sig_raw, float(np.std(R.reshape(-1), ddof=0)), rel_tol=1e-12)
        # Inter-prompt std is much larger than intra-prompt std -> small-spread prompt gets smaller |A| than group_std!
        g0 = E.group_std(R[1])
        assert np.max(np.abs(adv_raw[1])) < 0.35 * np.max(np.abs(g0))
        # Per-prompt zero mean preserved
        assert np.allclose(adv_raw.mean(axis=1), 0.0, atol=1e-12)

        adv_pc, sig_pc = E.batch_std(R, mode="prompt_centered")
        assert sig_pc < sig_raw and np.allclose(adv_pc.mean(axis=1), 0.0, atol=1e-12)

        # 2. Shifted time grid: steps=40, shift=3.0 puts ~75% of training timesteps in t > 0.5
        ts40_s3 = shifted_time_grid(40, 3.0)[:-1]
        ts50_s1 = shifted_time_grid(50, 1.0)[:-1]
        frac_s3 = sum(t > 0.5 for t in ts40_s3) / len(ts40_s3)
        frac_s1 = sum(t > 0.5 for t in ts50_s1) / len(ts50_s1)
        assert frac_s3 >= 0.72 and frac_s1 == 0.50

        # 3. Official NVlabs EMA warm-up decay
        assert math.isclose(TV.ema_decay_at(0, 0.9), 0.1, rel_tol=1e-12)
        assert math.isclose(TV.ema_decay_at(1, 0.9), 2.0 / 11.0, rel_tol=1e-12)
        assert math.isclose(TV.ema_decay_at(90, 0.9), 0.9, rel_tol=1e-12)

        # 4-6. Full 6-practice override bundle resolution
        ov = {
            "prompts_per_round": 8, "group_size": 4, "advantage": "batch_std", "batch_std_mode": "raw",
            "acestep.steps": 40, "acestep.shift": 3.0, "train_timesteps_per_sample": 39,
            "ema": {"decay": 0.9, "use_for_eval": True}, "nft.reference_coefficient": 1e-3, "nft.beta": 1.0,
            "rounds": 125, "prompt_order": "repeat", "lora.r": 32, "lora.alpha": 64, "lora.init": "gaussian",
            "learning_rate": 3e-4, "weight_decay": 1e-4, "precision": "fp32",
            "abort_reference_deviation": {"threshold": 0.05, "window": 5},
        }
        res = TV.apply_overrides(full, "diffusion_nft", ov, n_train=200)
        assert TV.expected_counts(res) == {
            "rounds": 125, "optimizer_steps": 125, "training_log_rows": 125,
            "backward_calls": 125 * 8 * 4 * 39, "generated_samples": 125 * 8 * 4,
            "checkpoints": [0, 50, 100, 125], "val_rounds": [0, 50, 100, 125], "evd": True,
        }
        assert res["train"]["lora"]["r"] == 32 and res["train"]["lora"]["alpha"] == 64
        assert res["train"]["lora"]["init"] == "gaussian"
        assert res["train"]["precision"]["decoder"] == "fp32"
        assert res["train"]["optimizer"]["weight_decay"] == 1e-4

        # Validation error checks
        for bad_m, bad_ov in [
            ("ddpo", {"prompts_per_round": 4}),
            ("ddpo", {"advantage": "batch_std"}),
            ("diffusion_nft", {"acestep.steps": 10, "train_timesteps_per_sample": 11}),
            ("diffusion_nft", {"prompts_per_round": 8, "rounds": 50}),   # 400 > 200 without repeat
            ("diffusion_nft", {"ema": {"decay": 1.0}}),
            ("diffusion_nft", {"lora.init": "xavier"}),
            ("diffusion_nft", {"precision": "int8"}),
        ]:
            try:
                TV.apply_overrides(full, bad_m, bad_ov, n_train=200)
                raise AssertionError(f"Expected ValueError for {bad_m} {bad_ov}")
            except ValueError:
                pass


def _make_mini_tree(root: Path, n_train: int = 32, n_val: int = 8) -> dict:
    cfg = C.load_config(root=root)
    cfg["duration_s"] = 0.1
    cfg["sample_rate"] = 4800
    cfg["train"]["val_prompts"] = n_val
    fields = ["sample_id", "split", "caption", "gen_prompt", "order"]
    words = ["calm piano", "fast drums", "warm strings", "bright synth", "slow guitar", "deep bass", "jazz brass", "soft flute"]
    for split, n in (("train", n_train), ("val", n_val)):
        rows = [
            {"sample_id": f"{split}_{i:03d}", "split": split,
             "caption": f"{words[i % len(words)]} theme {i} tempo {80 + (i * 7) % 60}",
             "gen_prompt": f"{words[i % len(words)]} theme {i} tempo {80 + (i * 7) % 60}",
             "order": i if split == "train" else ""}
            for i in range(n)
        ]
        C.write_csv(root / "data" / f"{split}.csv", rows, fields)
    return cfg


def test_trainer_e2e_resume_ema_gaussian_and_abort():
    """End-to-end test through REAL ExtTrainer + REAL nft_update + REAL nft_loss:
      - Gaussian LoRA init (std ~ 1/r, B=0, zero_effect_check passes)
      - Multi-prompt (P=4 x G=4) + batch_std + shift=3.0 + EMA
      - Bitwise-exact checkpoint/resume including EMA state
      - Validation & EVD use EMA weights (not raw weights)
      - abort_reference_deviation triggers NonRetryableError when threshold exceeded
    """
    _ensure_standalone_setup_paths()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base_cfg = _make_mini_tree(root, n_train=24, n_val=4)
        ov = {
            "prompts_per_round": 4, "group_size": 4, "advantage": "batch_std", "batch_std_mode": "raw",
            "acestep.steps": 10, "acestep.shift": 3.0, "train_timesteps_per_sample": 9,
            "ema": {"decay": 0.9, "use_for_eval": True}, "nft.reference_coefficient": 1e-3,
            "rounds": 4, "prompt_order": "repeat", "lora.r": 32, "lora.alpha": 64, "lora.init": "gaussian",
            "learning_rate": 3e-4, "weight_decay": 1e-4, "precision": "fp32",
        }
        cfg = TV.apply_overrides(base_cfg, "diffusion_nft", ov, n_train=24)
        cfg["train"]["checkpoint_rounds"] = [0, 2, 4]
        cfg["_run_dir"] = str(root / "ext" / "RUB_E2E" / "run")

        pol = StandaloneRFPolicy(cfg, device=device)
        # Check Gaussian LoRA init std ~ 1/32 = 0.03125 and B == 0
        a_std = float(pol.reference_state["decoder.lora_A"].std())
        assert 0.020 < a_std < 0.045, f"Gaussian init std {a_std} outside expected range around 1/32=0.03125"
        ze = pol.zero_effect_check("calm piano", 42)
        assert ze["lora_B_all_zero"] and ze["velocity_rel_diff"] == 0.0

        rm = LowPassBiasedReward()
        tr = TV.ExtTrainer(cfg, "diffusion_nft", pol, rm, log=lambda *a: None)
        tr.start()
        tr.fit(until=2)
        assert tr.counters["round"] == 2 and tr.counters["optimizer_steps"] == 2
        assert tr.counters["generated"] == 2 * 4 * 4 and tr.counters["backward_calls"] == 2 * 4 * 4 * 9
        assert tr.ema_step == 2
        raw_sha_r2 = pol.lora_sha256()
        ema_sha_r2 = pol.lora_sha256(tr.ema_state)
        assert raw_sha_r2 != ema_sha_r2, "EMA weights should differ from raw weights after 2 updates"
        # Check validation at round 2 used EMA weights!
        v2 = C.read_json(tr.val_dir(2) / "COMPLETE.json")
        assert v2["lora_sha256"] == ema_sha_r2, "Validation did not use EMA weights!"

        # Bitwise-exact resume test from round 2 -> finish to round 4
        pol2 = StandaloneRFPolicy(cfg, device=device)
        # Scramble pol2 weights to verify resume restores everything
        with torch.no_grad():
            for p in pol2.lora_params:
                p.add_(1.234)
        tr2 = TV.ExtTrainer(cfg, "diffusion_nft", pol2, rm, log=lambda *a: None)
        tr2.start(resume_from=2)
        assert tr2.ema_step == 2 and pol2.lora_sha256(tr2.ema_state) == ema_sha_r2
        assert pol2.lora_sha256() == raw_sha_r2
        tr2.fit()
        assert tr2.counters["round"] == 4 and tr2.ema_step == 4
        rows = C.read_csv(tr2.dir / "training_log.csv")
        assert len(rows) == 4
        assert all(int(r["prompts_per_round"]) == 4 for r in rows)
        assert all(float(r["batch_reward_std"]) > 0 for r in rows)
        assert [int(r["ema_step"]) for r in rows] == [1, 2, 3, 4]

        # Test abort_reference_deviation guard triggers cleanly when threshold is tiny
        cfg_ab = TV.apply_overrides(base_cfg, "diffusion_nft",
                                    dict(ov, rounds=5, abort_reference_deviation={"threshold": 1e-12, "window": 1}),
                                    n_train=24)
        cfg_ab["_run_dir"] = str(root / "ext" / "RUB_ABORT" / "run")
        pol_ab = StandaloneRFPolicy(cfg_ab, device=device)
        tr_ab = TV.ExtTrainer(cfg_ab, "diffusion_nft", pol_ab, rm, log=lambda *a: None)
        tr_ab.start()
        from algorithms import NonRetryableError
        try:
            tr_ab.fit()
            raise AssertionError("Expected NonRetryableError from abort_reference_deviation")
        except NonRetryableError as e:
            assert "abort_reference_deviation" in str(e)


def run_local_ab_benchmark() -> dict:
    """Controlled local comparison through REAL ExtTrainer + REAL nft_update + REAL nft_loss:
    Compares Baseline Expr4 NFT vs 6-Fix Rubric-Aligned NFT (and key ablations) under a Low-Pass-Biased Proxy RM.
    Runs on CPU to avoid tiny-tensor CUDA sync overhead (real CUDA GPU path is verified in test_trainer_e2e_*)."""
    _ensure_standalone_setup_paths()
    device = "cpu"
    rm = LowPassBiasedReward(C_dim=32, lpf_bias=0.60, noise_std=0.06)

    # Toy 32-dim linear decoder has ~10x smaller parameter count/sensitivity than a 2B DiT, so we scale toy LR by 20x
    # (2e-3 for formal-like, 2e-3 / 6e-3 for Rubric-like) so real optimization drift & LPF hacking occur in 25-80 rounds.
    # Every arm is evaluated as delta vs ITS OWN round-0 base (same steps & shift -> zero ODE discretization confounder!).
    arms = {
        "Baseline_Expr4": {
            # Formal expr4 A3: 1 prompt x G=4, group_std, ts=4/50 (8%), shift=1.0, c_ref=1e-4, no EMA, r8/a8 kaiming
            "rounds": 80, "prompt_order": "repeat", "learning_rate": 2.0e-3,
        },
        "Fix1_BatchStd_8x4": {
            "prompts_per_round": 8, "group_size": 4, "advantage": "batch_std", "batch_std_mode": "raw",
            "rounds": 25, "prompt_order": "repeat", "learning_rate": 2.0e-3,
        },
        "Fix123_Batch_Shift3_EMA": {
            "prompts_per_round": 8, "group_size": 4, "advantage": "batch_std", "batch_std_mode": "raw",
            "acestep.steps": 10, "acestep.shift": 3.0, "train_timesteps_per_sample": 9,
            "ema": {"decay": 0.9, "use_for_eval": True},
            "rounds": 25, "prompt_order": "repeat", "learning_rate": 2.0e-3,
        },
        "Rubric_6Fixes_safeLR": {
            "prompts_per_round": 8, "group_size": 4, "advantage": "batch_std", "batch_std_mode": "raw",
            "acestep.steps": 10, "acestep.shift": 3.0, "train_timesteps_per_sample": 9,
            "ema": {"decay": 0.9, "use_for_eval": True}, "nft.reference_coefficient": 1e-3,
            "rounds": 25, "prompt_order": "repeat",
            "lora.r": 32, "lora.alpha": 64, "lora.init": "gaussian",
            "learning_rate": 2.0e-3, "weight_decay": 1e-4, "precision": "fp32",
        },
        "Rubric_6Fixes_highLR": {
            "prompts_per_round": 8, "group_size": 4, "advantage": "batch_std", "batch_std_mode": "raw",
            "acestep.steps": 10, "acestep.shift": 3.0, "train_timesteps_per_sample": 9,
            "ema": {"decay": 0.9, "use_for_eval": True}, "nft.reference_coefficient": 1e-3,
            "rounds": 25, "prompt_order": "repeat",
            "lora.r": 32, "lora.alpha": 64, "lora.init": "gaussian",
            "learning_rate": 6.0e-3, "weight_decay": 1e-4, "precision": "fp32",
        },
    }

    results = {}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base_cfg = _make_mini_tree(root, n_train=64, n_val=12)
        base_cfg["train"]["rounds"] = 64
        base_cfg["train"]["checkpoint_rounds"] = [0, 64]
        base_cfg["train"]["latest_every"] = 0
        val_rows = C.load_split(base_cfg, "val")

        def eval_policy(pol, state):
            waves = []
            for v in val_rows:
                w, _ = pol.generate(v["gen_prompt"], C.seed_for("expr4_val", v["sample_id"]), state)
                waves.append(w)
            d = rm.decompose(torch.stack(waves), [v["gen_prompt"] for v in val_rows])
            return {k: float(np.mean(v)) for k, v in d.items()}

        # Build formal shared round-0 validation once (for shift=1/50-step arms)
        ref_pol = StandaloneRFPolicy(base_cfg, device=device)
        formal_fp = C.train_fingerprint(base_cfg)
        tr_r0 = T.Trainer(base_cfg, "diffusion_nft", ref_pol, rm, log=lambda *a: None)
        tr_r0.shared_round0()
        results["Base_Round0"] = {"refdev_last10": 0.0, "grad_norm_std": 0.0, "lora_l2": 0.0}

        for name, ov in arms.items():
            cfg = TV.apply_overrides(base_cfg, "diffusion_nft", ov, n_train=64)
            cfg["train"]["checkpoint_rounds"] = [0, cfg["train"]["rounds"]]
            cfg["_run_dir"] = str(root / "ext" / name / "run")
            cfg["_ext"] = {"formal_train_fingerprint": formal_fp}
            pol = StandaloneRFPolicy(cfg, device=device)
            own_r0 = eval_policy(pol, pol.reference_state)
            tr = TV.ExtTrainer(cfg, "diffusion_nft", pol, rm, log=lambda *a: None)
            tr.start()
            tr.fit()
            print(f"  done arm: {name}", flush=True)
            eval_state = tr.ema_state if (tr.ema_cfg and tr.ema_cfg.get("use_for_eval", True)) else pol.capture()
            ev = eval_policy(pol, eval_state)
            rows = C.read_csv(tr.dir / "training_log.csv")
            refdevs = [float(r["reference_deviation"]) for r in rows]
            gnorms = [float(r["grad_norm"]) for r in rows]
            l2 = math.sqrt(sum(float((eval_state[k] - pol.reference_state[k]).double().square().sum()) for k in eval_state))
            results[name] = {
                **ev,
                "delta_proxy": ev["proxy"] - own_r0["proxy"],
                "delta_true_q": ev["true_quality"] - own_r0["true_quality"],
                "delta_hf": ev["hf_level"] - own_r0["hf_level"],
                "refdev_last10": float(np.mean(refdevs[-10:])),
                "grad_norm_mean": float(np.mean(gnorms)),
                "grad_norm_std": float(np.std(gnorms)),
                "lora_l2": l2,
                "rounds": cfg["train"]["rounds"],
                "terms_per_step": cfg["train"]["prompts_per_round"] * cfg["train"]["group_size"] * cfg["train"]["train_timesteps_per_sample"],
            }
    return {"device": device, "results": results}


if __name__ == "__main__":
    print("=== 1. Running backward-compatibility & existing YAML checks ===")
    test_backward_compatibility_and_existing_yamls()
    print("PASS: backward compatibility & all existing YAMLs verified!")

    print("=== 2. Running 6-practice math & override validation tests ===")
    test_six_practices_math_and_overrides()
    print("PASS: all 6 practice math & override checks passed!")

    print("=== 3. Running E2E ExtTrainer + EMA + Gaussian LoRA + Resume + Abort tests ===")
    test_trainer_e2e_resume_ema_gaussian_and_abort()
    print("PASS: E2E ExtTrainer + EMA + Gaussian LoRA + Resume + Abort passed!")

    print("=== 4. Running local GPU/CPU A/B benchmark (Baseline Expr4 vs Rubric 6-Fix NFT) ===")
    bench = run_local_ab_benchmark()
    print(f"Device: {bench['device']}")
    hdr = f"{'Arm':<26} | {'Terms':>5} | {'dProxy':>8} | {'dTrueQ':>8} | {'dHF(LPF)':>9} | {'RefDev':>9} | {'|g| std':>8} | {'LoRA L2':>8}"
    print(hdr)
    print("-" * len(hdr))
    for arm, m in bench["results"].items():
        if arm == "Base_Round0":
            print(f"{arm:<26} | {'-':>5} | {0.0:>+8.4f} | {0.0:>+8.4f} | {0.0:>+9.4f} | {0.0:>9.5f} | {0.0:>8.4f} | {0.0:>8.4f}")
        else:
            print(f"{arm:<26} | {m['terms_per_step']:>5d} | {m['delta_proxy']:>+8.4f} | {m['delta_true_q']:>+8.4f} | "
                  f"{m['delta_hf']:>+9.4f} | {m['refdev_last10']:>9.5f} | {m['grad_norm_std']:>8.4f} | {m['lora_l2']:>8.4f}")
