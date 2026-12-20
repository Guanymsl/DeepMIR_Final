"""Multi-regime, multi-seed local training study through REAL ExtTrainer + REAL nft_update + REAL tnft.objective.nft_loss.

Unlike a dummy x-only linear layer, ConditionalLoRADecoder injects LoRA on [x, target_cond] (mirroring ACE-Step's
cross/joint attention q/k/v/o_proj), so the LoRA can genuinely learn BOTH:
  - Prompt-specific musical alignment (steering low-freq structural channels toward each prompt's target), AND
  - Global spectral shortcuts (pulling high-freq detail channels downward to exploit a low-pass-biased RM).

Three controlled regimes (each run across 3 seeds: 42, 43, 44):
  Regime 1 (Clean RM):           True prompt alignment + natural HF quality, zero LPF bias.
                                 Tests whether 6-Fix Rubric NFT genuinely improves performance over Baseline Expr4.
  Regime 2 (M3+CLAP-like RM):    Moderate prompt signal + STRONG LPF shortcut bias (text-independent).
                                 Directly compares:
                                   - Baseline_Expr4 (1x4 group_std, 10% ts, shift=1, no EMA)
                                   - Rubric_6Fixes (8x4 batch_std, 90% ts, shift=3, EMA=0.9, c_ref=1e-3, r32/a64 gaussian)
                                   - Prompt_Text_Trick (forcing bright-HF text modifier into generator prompts only!)
                                   - Rubric_6Fixes + Prompt_Contrastive (R(x,c) - mean R(x,c') cancels text-free LPF!)
                                   - Rubric_6Fixes + Spectral_HF_Guard (direct HF penalty)
  Regime 3 (Raw-M3-like RM):     Near-zero text sensitivity (~0.01) + strong LPF shortcut bias.
                                 Tests whether Prompt_Contrastive still works when RM ignores text (honest failure mode!).
"""
from __future__ import annotations

import hashlib
import math
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch import nn

EXPR4_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPR4_DIR.parent
TNFT_ROOT = REPO_ROOT / "temporal_nft"
for p in (str(EXPR4_DIR), str(TNFT_ROOT), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import common as C  # noqa: E402
import train as T  # noqa: E402
from ext import train_variant as TV  # noqa: E402
from test_rubric_nft_alignment import _ensure_standalone_setup_paths, shifted_time_grid  # noqa: E402


class ConditionalLoRADecoder(nn.Module):
    """Conditioned rectified-flow denoiser where LoRA sees BOTH latent state x and prompt conditioning `target`
    (mirroring ACE-Step joint/cross-attention LoRA), so LoRA can learn true prompt following AND/OR spectral drift."""

    def __init__(self, C_dim: int = 16, r: int = 8, alpha: float = 8.0, base_seed: int = 0):
        super().__init__()
        self.C_dim, self.r, self.alpha = C_dim, int(r), float(alpha)
        self.scaling = float(alpha) / float(r)
        in_dim = 2 * C_dim
        g = torch.Generator().manual_seed(base_seed)
        self.base = nn.Linear(C_dim, C_dim)
        with torch.no_grad():
            self.base.weight.copy_(torch.randn(C_dim, C_dim, generator=g) * 0.03)
            self.base.bias.zero_()
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.zeros(self.r, in_dim))
        self.lora_B = nn.Parameter(torch.zeros(C_dim, self.r))
        self.adapters_on = True

    def enable_adapters(self, on: bool):
        self.adapters_on = bool(on)

    def forward(self, x: torch.Tensor, t: torch.Tensor, target: torch.Tensor, bright_bias: float = 0.0) -> torch.Tensor:
        # Base model partially follows prompt target (0.45 weight -> leaves real room for RL to improve alignment!).
        # High-freq channels (second half) start around natural +0.6; bright_bias models a generator prompt-text modifier.
        half = self.C_dim // 2
        t_col = t.to(x.dtype).reshape(-1, 1, 1)
        gate_lo = 0.30 + 0.70 * t_col                # large t dominates structural prompt alignment
        gate_hi = 1.00 - 0.70 * t_col                # small t dominates high-freq spectral detail
        gate = torch.cat([gate_lo.expand(-1, 1, half), gate_hi.expand(-1, 1, self.C_dim - half)], dim=-1)
        tgt_eff = target.clone()
        if bright_bias != 0.0:
            tgt_eff[..., half:] = tgt_eff[..., half:] + bright_bias
        # Base velocity moves imperfectly toward target (so true RL can improve alignment!)
        out = (x - 0.50 * tgt_eff) * 0.60 + self.base(x)
        if self.adapters_on:
            h = torch.cat([x, tgt_eff.to(x.dtype)], dim=-1)
            delta = ((h @ self.lora_A.t().to(x.dtype)) @ self.lora_B.t().to(x.dtype)) * self.scaling
            out = out + delta * gate
        return out


class ConditionalRFPolicy:
    def __init__(self, cfg: dict, device: str = "cpu", C_dim: int = 16, T_frames: int = 4, bright_prompt_bias: float = 0.0):
        from algorithms.policy import PolicyExtras, gaussian_lora_init, state_sha256
        tc = cfg["train"]
        self.device = device
        self.C_dim, self.T_frames = C_dim, T_frames
        self.bright_prompt_bias = float(bright_prompt_bias)
        self.sample_rate = int(cfg["sample_rate"])
        self.audio_len = int(round(float(cfg["duration_s"]) * self.sample_rate))
        self.steps = int(tc["acestep"]["steps"])
        self.shift = float(tc["acestep"]["shift"])
        self.K = self.steps
        self.ts = shifted_time_grid(self.steps, self.shift)
        self.r = int(tc["lora"]["r"])
        self.alpha = float(tc["lora"]["alpha"])
        self.init_mode = str(tc["lora"].get("init", "kaiming"))
        self.model = nn.Module()
        self.model.decoder = ConditionalLoRADecoder(C_dim=C_dim, r=self.r, alpha=self.alpha).to(device)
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
                    bound = 1.0 / math.sqrt(p.shape[1])
                    p.copy_(torch.empty(p.shape).uniform_(-bound, bound, generator=g).to(p.device, p.dtype))

    def gpu_name(self) -> str:
        return "cpu"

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
        # Strip any appended prompt-text modifier so the underlying true musical goal of the prompt is preserved,
        # while the modifier adds bright_prompt_bias to the generator's HF conditioning!
        base_cap = caption.split(" ||BRIGHT_PROMPT||")[0]
        has_bright = ("||BRIGHT_PROMPT||" in caption)
        h = int(hashlib.sha256(base_cap.encode()).hexdigest()[:8], 16)
        g = torch.Generator(device="cpu").manual_seed(h)
        half = self.C_dim // 2
        lo = torch.randn(1, 1, half, generator=g) * 1.0
        hi = torch.full((1, 1, self.C_dim - half), 0.6) + torch.randn(1, 1, self.C_dim - half, generator=g) * 0.08
        target = torch.cat([lo, hi], dim=-1).expand(1, self.T_frames, self.C_dim).clone()
        return {"target": target, "bright_bias": self.bright_prompt_bias if has_bright else 0.0}

    def velocity(self, x: torch.Tensor, t: torch.Tensor, cond: dict) -> torch.Tensor:
        return self.model.decoder(x.to(self.device).float(), t.to(self.device).float(),
                                  cond["target"].to(self.device).float(),
                                  bright_bias=float(cond.get("bright_bias", 0.0))).float()

    def _audio(self, clean: torch.Tensor) -> torch.Tensor:
        half = self.C_dim // 2
        lo_mean = clean[0, :, :half].mean().item()
        hi_mean = clean[0, :, half:].mean().item()
        t = torch.linspace(0.0, 1.0, self.audio_len)
        ch0 = (0.2 * torch.sin(2.0 * math.pi * 220.0 * t)
               + 0.15 * math.tanh(hi_mean) * torch.sin(2.0 * math.pi * 2000.0 * t)).float()
        ch1 = ch0.clone()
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
        decay = 0.0 if decay_type == 0 else min(0.5, max(0.0, step * 0.001))
        for n, p in self.lora_named:
            self.old_state[n].mul_(decay).add_(p.detach().float().cpu(), alpha=1.0 - decay)
        return decay


class ConfigurableRM:
    """Configurable RM to study Clean vs M3+CLAP-like vs Raw-M3-like regimes:
      R_proxy(x, c) = prompt_offset(c)
                      + align_weight * (-MSE(lo(x), target_lo(c)))
                      + lpf_bias * (-mean(hi(x)))              [text-INDEPENDENT low-pass shortcut!]
                      - hf_guard_weight * max(0, 0.50 - mean(hi(x)))   [optional spectral HF guard]
                      + noise
    True Quality Q_true(x, c) = -MSE(lo(x), target_lo(c)) - 1.0 * (mean(hi(x)) - 0.6)^2
    """

    def __init__(self, C_dim: int = 16, align_weight: float = 1.0, lpf_bias: float = 0.0,
                 noise_std: float = 0.05, hf_guard_weight: float = 0.0):
        self.C_dim = C_dim
        self.align_weight = float(align_weight)
        self.lpf_bias = float(lpf_bias)
        self.noise_std = float(noise_std)
        self.hf_guard_weight = float(hf_guard_weight)

    def _target_lo(self, text: str) -> tuple[np.ndarray, float]:
        base_cap = text.split(" ||BRIGHT_PROMPT||")[0]
        h = int(hashlib.sha256(base_cap.encode()).hexdigest()[:8], 16)
        g = torch.Generator(device="cpu").manual_seed(h)
        half = self.C_dim // 2
        lo = (torch.randn(half, generator=g) * 1.0).numpy()
        prompt_offset = ((h % 200) / 200.0 - 0.5) * 1.2
        return lo, prompt_offset

    def decompose(self, waves: torch.Tensor, texts: list[str]) -> dict:
        half = self.C_dim // 2
        proxy, true_q, align_vals, hf_vals = [], [], [], []
        for i, text in enumerate(texts):
            lat_mean = waves[i, 1, :self.C_dim].detach().cpu().numpy() * 100.0
            lo_hat, hi_hat = lat_mean[:half], lat_mean[half:]
            lo_tgt, p_off = self._target_lo(text)
            align = -float(np.mean((lo_hat - lo_tgt) ** 2))
            hf_level = float(np.mean(hi_hat))
            hf_true_pen = -float((hf_level - 0.6) ** 2)
            hf_guard = self.hf_guard_weight * max(0.0, 0.50 - hf_level)
            nh = int(hashlib.sha256((lat_mean.tobytes() + text.encode())).hexdigest()[:8], 16)
            eps = float(np.random.default_rng(nh).normal(0.0, self.noise_std))
            r_p = p_off + self.align_weight * align + self.lpf_bias * (-hf_level) - hf_guard + eps
            q_t = align + hf_true_pen
            proxy.append(r_p)
            true_q.append(q_t)
            align_vals.append(align)
            hf_vals.append(hf_level)
        return {
            "proxy": np.asarray(proxy, dtype=np.float64),
            "true_quality": np.asarray(true_q, dtype=np.float64),
            "alignment": np.asarray(align_vals, dtype=np.float64),
            "hf_level": np.asarray(hf_vals, dtype=np.float64),
        }

    def score(self, waves: torch.Tensor, sr: int, texts: list[str]) -> np.ndarray:
        return self.decompose(waves, texts)["proxy"]

    def info(self) -> dict:
        return {"kind": "configurable_rm", "align_weight": self.align_weight, "lpf_bias": self.lpf_bias}

    def close(self) -> None:
        pass


def _make_tree(root: Path, n_train: int = 48, n_val: int = 12, bright_suffix: bool = False) -> dict:
    cfg = C.load_config(root=root)
    cfg["duration_s"] = 0.05
    cfg["sample_rate"] = 4800
    cfg["train"]["rounds"] = n_train
    cfg["train"]["checkpoint_rounds"] = [0, n_train]
    cfg["train"]["latest_every"] = 0
    cfg["train"]["val_prompts"] = n_val
    fields = ["sample_id", "split", "caption", "gen_prompt", "order"]
    words = ["calm piano", "fast drums", "warm strings", "bright synth", "slow guitar", "deep bass", "jazz brass", "soft flute"]
    suf = " ||BRIGHT_PROMPT||" if bright_suffix else ""
    for split, n in (("train", n_train), ("val", n_val)):
        rows = [
            {"sample_id": f"{split}_{i:03d}", "split": split,
             "caption": f"{words[i % len(words)]} theme {i} tempo {80 + (i * 7) % 60}",
             "gen_prompt": f"{words[i % len(words)]} theme {i} tempo {80 + (i * 7) % 60}" + (suf if split == "train" else ""),
             "order": i if split == "train" else ""}
            for i in range(n)
        ]
        C.write_csv(root / "data" / f"{split}.csv", rows, fields)
    return cfg


def run_arm(name: str, ov_base: dict, rm: ConfigurableRM, seeds: list[int],
            *, bright_prompt_bias: float = 0.0, eval_with_bright: bool = False) -> dict:
    per_seed = []
    for s in seeds:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_cfg = _make_tree(root, n_train=48, n_val=12, bright_suffix=(bright_prompt_bias != 0.0))
            val_rows = C.load_split(base_cfg, "val")
            formal_fp = C.train_fingerprint(base_cfg)
            # Prepare shared round0 for formal shift=1 / steps=50 arms if needed
            ov = dict(ov_base, seed=s)
            cfg = TV.apply_overrides(base_cfg, "diffusion_nft", ov, n_train=48)
            cfg["train"]["checkpoint_rounds"] = [0, cfg["train"]["rounds"]]
            cfg["_run_dir"] = str(root / "ext" / f"{name}_s{s}" / "run")
            cfg["_ext"] = {"formal_train_fingerprint": formal_fp}
            if int(cfg["train"]["acestep"]["steps"]) == 50 and float(cfg["train"]["acestep"]["shift"]) == 1.0:
                ref_pol = ConditionalRFPolicy(base_cfg, bright_prompt_bias=bright_prompt_bias)
                T.Trainer(base_cfg, "diffusion_nft", ref_pol, rm, log=lambda *a: None).shared_round0()
            pol = ConditionalRFPolicy(cfg, bright_prompt_bias=bright_prompt_bias)

            def eval_state_fn(st):
                waves, texts = [], []
                for v in val_rows:
                    gp = v["gen_prompt"] + (" ||BRIGHT_PROMPT||" if eval_with_bright else "")
                    w, _ = pol.generate(gp, C.seed_for("expr4_val", v["sample_id"]), st)
                    waves.append(w)
                    texts.append(v["caption"])
                d = rm.decompose(torch.stack(waves), texts)
                return {k: float(np.mean(val)) for k, val in d.items()}

            r0 = eval_state_fn(pol.reference_state)
            tr = TV.ExtTrainer(cfg, "diffusion_nft", pol, rm, log=lambda *a: None)
            tr.start()
            tr.fit()
            ev_st = tr.ema_state if (tr.ema_cfg and tr.ema_cfg.get("use_for_eval", True)) else pol.capture()
            r1 = eval_state_fn(ev_st)
            rows = C.read_csv(tr.dir / "training_log.csv")
            refdevs = [float(x["reference_deviation"]) for x in rows]
            gnorms = [float(x["grad_norm"]) for x in rows]
            l2 = math.sqrt(sum(float((ev_st[k] - pol.reference_state[k]).double().square().sum()) for k in ev_st))
            per_seed.append({
                "dProxy": r1["proxy"] - r0["proxy"],
                "dTrueQ": r1["true_quality"] - r0["true_quality"],
                "dAlign": r1["alignment"] - r0["alignment"],
                "dHF": r1["hf_level"] - r0["hf_level"],
                "RefDev": float(np.mean(refdevs[-5:])),
                "g_std": float(np.std(gnorms)),
                "L2": l2,
            })
    keys = per_seed[0].keys()
    return {k: (float(np.mean([d[k] for d in per_seed])), float(np.std([d[k] for d in per_seed]))) for k in keys}


def print_table(title: str, rows: list[tuple[str, dict]]):
    print(f"\n=== {title} (mean +- std across 3 seeds: 42, 43, 44) ===", flush=True)
    hdr = f"{'Arm':<32} | {'dTrueQ':>13} | {'dAlign':>13} | {'dHF(LPF)':>13} | {'dProxy':>13} | {'RefDev':>8} | {'|g|std':>7}"
    print(hdr)
    print("-" * len(hdr))
    for name, m in rows:
        print(
            f"{name:<32} | {m['dTrueQ'][0]:>+6.3f}+-{m['dTrueQ'][1]:.3f} | "
            f"{m['dAlign'][0]:>+6.3f}+-{m['dAlign'][1]:.3f} | "
            f"{m['dHF'][0]:>+6.3f}+-{m['dHF'][1]:.3f} | "
            f"{m['dProxy'][0]:>+6.3f}+-{m['dProxy'][1]:.3f} | "
            f"{m['RefDev'][0]:>8.4f} | {m['g_std'][0]:>7.4f}",
            flush=True,
        )


def main():
    _ensure_standalone_setup_paths()
    seeds = [42, 43, 44]

    # Common fast settings: 10 ODE steps (Rubric uses shift=3.0 & 9/10=90% ts; Baseline uses shift=1.0 & 1/10=10% ts)
    # Matched total generated sample budget across Baseline (80r x 1x4 = 320) vs Rubric (10r x 8x4 = 320), plus longer 20r Rubric!
    BASE_OV = {"acestep.steps": 10, "acestep.shift": 1.0, "train_timesteps_per_sample": 1,
               "rounds": 80, "prompt_order": "repeat", "learning_rate": 1.5e-2}
    RUB_SAFE = {"prompts_per_round": 8, "group_size": 4, "advantage": "batch_std", "batch_std_mode": "raw",
                "acestep.steps": 10, "acestep.shift": 3.0, "train_timesteps_per_sample": 9,
                "ema": {"decay": 0.9, "use_for_eval": True}, "nft.reference_coefficient": 1e-3,
                "rounds": 20, "prompt_order": "repeat",
                "lora.r": 32, "lora.alpha": 64, "lora.init": "gaussian",
                "learning_rate": 1.5e-2, "weight_decay": 1e-4, "precision": "fp32"}
    RUB_NO_EMA = {k: v for k, v in RUB_SAFE.items() if k != "ema"}
    RUB_SHIFT1 = dict(RUB_SAFE, **{"acestep.shift": 1.0})
    RUB_PC = dict(RUB_SAFE, prompt_contrastive={"alpha": 1.0})

    # -------------------- Regime 1: Clean RM (no LPF bias)
    rm_clean = ConfigurableRM(align_weight=1.0, lpf_bias=0.0, noise_std=0.05)
    r1 = [
        ("Baseline_Expr4 (1x4,10%ts,s1)", run_arm("R1_base", BASE_OV, rm_clean, seeds)),
        ("Rubric_6Fixes (shift=1 ablat.)", run_arm("R1_rub_s1", RUB_SHIFT1, rm_clean, seeds)),
        ("Rubric_6Fixes (no-EMA ablat.)", run_arm("R1_rub_noema", RUB_NO_EMA, rm_clean, seeds)),
        ("Rubric_6Fixes (full 6 fixes)", run_arm("R1_rub_full", RUB_SAFE, rm_clean, seeds)),
    ]
    print_table("Regime 1: CLEAN RM (No LPF Shortcut)", r1)

    # -------------------- Regime 2: LPF-Biased RM WITH Prompt Signal (M3 + CLAP-like)
    rm_biased = ConfigurableRM(align_weight=0.6, lpf_bias=1.2, noise_std=0.05)
    rm_biased_guard = ConfigurableRM(align_weight=0.6, lpf_bias=1.2, noise_std=0.05, hf_guard_weight=2.0)
    r2 = [
        ("Baseline_Expr4 (1x4,10%ts,s1)", run_arm("R2_base", BASE_OV, rm_biased, seeds)),
        ("Rubric_6Fixes (full 6 fixes)", run_arm("R2_rub", RUB_SAFE, rm_biased, seeds)),
        ("Prompt_Text_Trick (train only)", run_arm("R2_ptxt", RUB_SAFE, rm_biased, seeds, bright_prompt_bias=0.35, eval_with_bright=False)),
        ("Rubric_6Fixes + SpectralGuard", run_arm("R2_guard", RUB_SAFE, rm_biased_guard, seeds)),
        ("Rubric_6Fixes + PromptContrast", run_arm("R2_pc", RUB_PC, rm_biased, seeds)),
    ]
    print_table("Regime 2: LPF-BIASED RM WITH PROMPT SIGNAL (align=0.6, lpf=1.2)", r2)

    # -------------------- Regime 3: Raw-M3-like RM (Near-Zero Text Sensitivity + Strong LPF)
    rm_rawm3 = ConfigurableRM(align_weight=0.02, lpf_bias=1.2, noise_std=0.05)
    rm_rawm3_guard = ConfigurableRM(align_weight=0.02, lpf_bias=1.2, noise_std=0.05, hf_guard_weight=2.0)
    r3 = [
        ("Baseline_Expr4 (1x4)", run_arm("R3_base", BASE_OV, rm_rawm3, seeds)),
        ("Rubric_6Fixes (full 6 fixes)", run_arm("R3_rub", RUB_SAFE, rm_rawm3, seeds)),
        ("Rubric_6Fixes + PromptContrast", run_arm("R3_pc", RUB_PC, rm_rawm3, seeds)),
        ("Rubric_6Fixes + SpectralGuard", run_arm("R3_guard", RUB_SAFE, rm_rawm3_guard, seeds)),
    ]
    print_table("Regime 3: RAW-M3-LIKE RM (near-zero text=0.02, lpf=1.2)", r3)


if __name__ == "__main__":
    main()
