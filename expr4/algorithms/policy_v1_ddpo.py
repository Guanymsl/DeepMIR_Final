"""Flow-SDE DDPO rollouts for the ACE-Step v1 backend (ext/docs/PHASE2X_V1DDPO_PREREG.md, PHASE2X_V1DDPO_IMPL.md).

ExprV1DDPOPolicy = algorithms/policy_v1.ExprV1Policy (models, LoRA, conditioning, layout, round-0 / validation / EVD
sampler: all unchanged and inherited) + the DDPO interface that the formal algorithms/ddpo.py reads:
  trajectory(caption, seed)   one on-policy Flow-SDE rollout under the CURRENT LoRA: states x_0..x_K, per-step std,
                              joint / block log-probabilities, decoded audio (GCCA's Trajectory record);
  log_probability(tr, k)      differentiable replay of one cached transition -> (block sums [1, n_blocks] fp64,
                              joint [1] fp64, mean mu_theta(x_k) [1, T, 128], velocity v [1, T, 128]);
  transition(x, v, k)         GCCA GuidedPolicy.transition itself (reviewed, bound unchanged), 'flow_sde' only;
  noise_seed / replay_noise   GuidedPolicy.noise_seed (bound unchanged) / PolicyExtras.replay_noise (inherited).
The math is the 1.5 Flow-SDE of GCCA (gcca/ace_step/policy.py), evaluated on the v1 grid policy.ts (the upstream
FlowMatchEulerDiscreteScheduler sigmas, shift 3, 50 steps, ts[0] = 1, ts[50] = 0) with the v1 flow conventions
x_t = (1 - t) x_0 + t eps, v = eps - x_0 (the same as 1.5): with t = ts[k], dt = ts[k+1] - t < 0, a = noise_level,
    s = a sqrt(t / (1 - t'))  (t' = ts[1] if t >= 1 else t),
    mean = x (1 + s^2 dt / (2 t)) + v (1 + s^2 (1 - t) / (2 t)) dt,   std = s sqrt(-dt),
    x_{k+1} = mean + std eps_k,  log p = sum over all T x 128 elements of log N(x_{k+1}; mean, std^2)
(gaussian_logp_elements, fp32 per element, fp64 sum). At a = 0 the mean is the v1 Euler step x + v dt (the drift of
the v1 sampler with omega 0; mathematically - the v1 ODE keeps bf16 states and rounds its step in bf16, these states
are fp32). prompt_emb is the masked mean of the v1 encoder output (text + speaker + lyric tokens); ddpo.py never reads it.
std_k uses t_k > 0 for every k < K, so the last step (t_49 = 0.00893 -> 0) has a finite std.
v = policy.velocity(x, t, cond): the same v1 DiT call as NFT training (bf16 autocast, timestep t * 1000 float32, fp32
output), conditional only (CFG 1).
Noise: x_0 = the v1 sampler's own initial draw for `seed` (randn_tensor((1, 8, 16, T), Generator(seed), bf16) ->
seq layout, fp32), so a DDPO rollout starts from the same latent as the v1 ODE clip of that seed; eps_k = torch.randn
([T, 128]) in step order from Generator(noise_seed(seed)) on the policy device, exactly the draws
PolicyExtras.replay_noise regenerates. States are fp32 in the trainer layout [K+1, T, 128]; the final state is cast to
bf16 for MusicDCAE.decode and the clip is tail-cut to duration_s (as the v1 sampler). Decoder batch 1.
Validation, round 0 and EVD keep the v1 ODE sampler (sample / generate), as 1.5 DDPO keeps the stock ODE for them.
Not here: any change to policy_v1.py, the upstream files (sha-pinned by policy_v1.verify_upstream at load) or GCCA.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import torch

from .policy_v1 import ExprV1Policy, LATENT_C, LATENT_H, seq_from_latent, latent_from_seq  # noqa: F401
from gcca.ace_step.policy import GuidedPolicy, Trajectory, block_sums, gaussian_logp_elements  # noqa: E402
from gcca.ace_step.blocks import block_bounds  # noqa: E402

TRANSITION = "flow_sde"


def _sha_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class ExprV1DDPOPolicy(ExprV1Policy):
    # reviewed GCCA code, bound unchanged (Flow-SDE transition law, per-trajectory noise seed)
    transition = GuidedPolicy.transition
    noise_seed = staticmethod(GuidedPolicy.noise_seed)

    def __init__(self, tcfg: dict, duration_s: float, sample_rate: int, lyrics: str, instrumental: bool,
                 device: str = "cuda", parts=None):
        d = tcfg["ddpo"]
        if d["transition"] != TRANSITION:
            raise ValueError(f"v1 DDPO supports transition {TRANSITION!r} only, got {d['transition']!r} ('ace_renoise' "
                             "is ACE-Step 1.5's own infer_method='sde' step on a linear grid, not a v1 sampler)")
        a = float(d["noise_level"])
        if not (math.isfinite(a) and a > 0):
            raise ValueError(f"v1 DDPO needs a finite noise_level > 0, got {d['noise_level']!r}")
        super().__init__(tcfg, duration_s, sample_rate, lyrics, instrumental, device=device, parts=parts)
        self.transition_type = TRANSITION
        self.noise_level = a
        self.n_blocks = int(duration_s)              # GCCA: n_blocks = duration (1 s blocks; logged only)
        self.decoder_batch = 1
        self._sde_grid_check()

    # ---------------------------------------------------------------- Flow-SDE pieces
    def _sde_grid_check(self) -> None:
        """The Flow-SDE needs ts[0] = 1 > ts[1], strictly decreasing, ts[k] > 0 for k < K (finite s, std > 0)."""
        ts = self.ts
        if len(ts) != self.K + 1 or ts[0] != 1.0 or not all(x > y for x, y in zip(ts, ts[1:])) or \
                ts[self.K - 1] <= 0.0 or ts[self.K] < 0.0:
            raise RuntimeError(f"v1 time grid is not a valid Flow-SDE grid (K {self.K}, ts[0] {ts[0]}, ts[-1] {ts[-1]})")

    def sde_identity(self) -> dict:
        return {"backend": "acestep_v1", "transition": self.transition_type, "noise_level": self.noise_level,
                "K": self.K, "ts": list(self.ts), "n_blocks": self.n_blocks, "decoder_batch": self.decoder_batch,
                "frames": self.frames, "omega": self.omega, "guidance": self.gcfg["scale"],
                "precision": "bf16 autocast DiT, fp32 states / transition, fp64 log-prob sums"}

    def sde_identity_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.sde_identity(), sort_keys=True).encode()).hexdigest()[:16]

    @torch.no_grad()
    def _initial_state(self, seed: int) -> torch.Tensor:
        """x_0 [1, T, 128] fp32: the v1 sampler's initial draw for `seed` (policy_v1._sample_latent), seq layout."""
        dev = self.device
        g = torch.Generator(device=dev).manual_seed(int(seed))
        x = self.randn(shape=(1, LATENT_C, LATENT_H, self.frames), generator=[g], device=torch.device(dev),
                       dtype=self.decoder_dtype)
        return seq_from_latent(x).float()

    def _t(self, k: int) -> torch.Tensor:
        return torch.tensor([self.ts[k]], dtype=torch.float32)

    # ---------------------------------------------------------------- DDPO interface
    @torch.no_grad()
    def trajectory(self, caption: str, seed: int) -> Trajectory:
        """One Flow-SDE rollout under the current LoRA (on-policy), with its decoded, tail-cut clip."""
        self._sde_grid_check()
        t0 = time.time()
        dev = self.device
        cond = self._cond(caption)
        x0 = self._initial_state(seed)
        _, T, Cc = x0.shape
        gen = torch.Generator(device=dev).manual_seed(self.noise_seed(seed))
        xs = torch.empty(self.K + 1, T, Cc, dtype=torch.float32, device=dev)
        xs[0] = x0[0].to(dev)
        bounds = block_bounds(T, self.n_blocks)
        lpj = torch.empty(self.K, dtype=torch.float64, device=dev)
        lpb = torch.empty(self.K, self.n_blocks, dtype=torch.float64, device=dev)
        stds = []
        pid = self.lora_sha256()[:16]
        for k in range(self.K):
            x = xs[k][None]
            v = self.velocity(x, self._t(k), cond)
            mean, std = self.transition(x, v, k)
            noise = torch.randn(tuple(x.shape[1:]), generator=gen, device=dev)[None]
            a = mean + std * noise
            xs[k + 1] = a[0]
            lp = gaussian_logp_elements(a, mean, std)
            lpj[k] = lp.double().sum(dim=(1, 2))[0]          # the same reduction as log_probability (GCCA)
            lpb[k] = block_sums(lp, bounds)[0]
            stds.append(float(std))
        wave = self._decode(latent_from_seq(xs[-1][None]).to(self.decoder_dtype))
        m = cond["enc_m"].float()
        prompt = (cond["enc"].float() * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        return Trajectory(caption=caption, seed=int(seed), noise_seed=self.noise_seed(seed),
                          guidance_hash=self.sde_identity_hash(), policy_id=pid, timesteps=list(self.ts), stds=stds,
                          bounds=bounds, xs=xs.cpu(), logp_joint=lpj.cpu(), logp_blocks=lpb.cpu(),
                          cond={k: v.detach().cpu().clone() for k, v in cond.items()},
                          prompt_emb=prompt[0].detach().cpu(), audio=wave, sample_rate=self.sr,
                          meta={"time_s": time.time() - t0, "decode_samples": self.last_decode_samples})

    def log_probability(self, trajectory: Trajectory, step: int):
        """Differentiable log-probability of the cached action x_{k+1} given x_k under the current LoRA (one DiT call,
        decoder batch 1, the trajectory's own conditioning). Returns (blocks, joint, mean, v) like GCCA's
        recompute_step(..., return_mean=True)."""
        k = int(step)
        if not 0 <= k < self.K:
            raise IndexError(f"step {k} outside the {self.K}-step grid")
        dev = self.device
        cond = {n: c.to(dev) for n, c in trajectory.cond.items()}
        x = trajectory.xs[k][None].to(dev)
        a = trajectory.xs[k + 1][None].to(dev)
        v = self.velocity(x, self._t(k), cond)
        mean, std = self.transition(x, v, k)
        lp = gaussian_logp_elements(a, mean, std)
        return block_sums(lp, trajectory.bounds), lp.double().sum(dim=(1, 2)), mean, v

    def rollout(self, caption: str, seeds: list[int]) -> list[Trajectory]:
        return [self.trajectory(caption, int(s)) for s in seeds]

    def identity(self) -> dict:
        rec = super().identity()
        rec["code"] = dict(rec["code"], policy_v1_ddpo_py_sha256=_sha_lf(Path(__file__)))
        rec["ddpo_rollout"] = self.sde_identity()
        return rec


def build_policy_v1_ddpo(cfg: dict, device: str = "cuda") -> ExprV1DDPOPolicy:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return ExprV1DDPOPolicy(cfg["train"], cfg["duration_s"], cfg["sample_rate"], cfg["lyrics"], cfg["instrumental"],
                            device=device)


def code_record() -> dict:
    """Added to the checkpoint code record of v1 DDPO runs only (ext/train_variant.ExtTrainer._code_record)."""
    return {"algorithms/policy_v1_ddpo.py": _sha_lf(Path(__file__))}
