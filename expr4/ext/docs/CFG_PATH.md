# What "CFG scale s" means in the Expr4 extension experiments (X01, X01b, X02, XS_smoke)

Answer in one line: with `cfg_scale > 1` the extension clips are produced by the **stock ACE-Step 1.5 Base sampler with
its own guidance, APG (adaptive projected guidance) with momentum −0.75**, not textbook CFG. The unconditional branch
is the learned `null_condition_emb`. Both branches go through **one DiT call per Euler step on a doubled batch**.
With `cfg_scale = 1` the guidance code is skipped, and the clip is bit-identical to the formal `inference.py` call.

Every line reference below is to a pinned commit:

- **ACE-Step 1.5:** commit `ca1e85fe9430179831e6bc6be790c332190a3866`, as deployed with GCCA (`third_party/ACE-Step-1.5`).
- **GCCA:** `src/gcca/ace_step/policy.py`, `configs/guidance.yaml`.
- **tnft:** `temporal_nft/tnft/generator.py`.
- **Expr4:** this repository.

## 1. Call chain (identical to the formal generation)

| step | file:line | what happens |
|---|---|---|
| ext override | `expr4/ext/gen.py` `sampler()` | sets `policy.gcfg["scale"] = s`, `policy.K = steps`, `policy.ts = time_grid(steps, shift)`; restores all three on exit (also on errors) |
| ext generate | `expr4/ext/gen.py` `generate_one()` | calls `policy.generate(caption, seed, state)`, the formal call (`expr4/inference.py:124`) |
| Expr4 policy | `expr4/algorithms/policy.py:139-145` | `use_state(state)`, then `self.sample(caption, [seed], old=False)` |
| formal scale | `expr4/algorithms/policy.py:167`, `expr4/configs/expr4.yaml:34` | the formal value is `g["scale"] = float(a["guidance"])`, i.e. `guidance: 1.0`; only `ext.gen.sampler` changes it |
| tnft | `temporal_nft/tnft/generator.py:60-64` | bf16 autocast, then `generate_stock(caption, seeds)` |
| GCCA | `src/gcca/ace_step/policy.py:443-447` → `431-441` | `generate_music(handler, None, GenerationParams(inference_steps=self.K, guidance_scale=float(self.gcfg["scale"]), shift, seed, thinking/CoT off), GenerationConfig(seeds))` |
| hook | `temporal_nft/tnft/generator.py:49-58` | captures the conditioning, then calls the **unchanged** `_orig_generate_audio(**kw)` |
| ACE-Step | `acestep/inference.py:854` | `"guidance_scale": params.guidance_scale` goes into the DiT kwargs |
| ACE-Step | `acestep/core/generation/handler/service_generate_execute.py:122` | `"diffusion_guidance_scale": guidance_scale` |
| ACE-Step | `.../service_generate_execute.py:274, 277` | `self.model.generate_audio(**generate_kwargs)` (PyTorch path) |
| ACE-Step | `acestep/models/base/modeling_acestep_v15_base.py:1836` | `generate_audio(...)` |

Turbo models would have their guidance forced to 1.0 (`acestep/core/generation/handler/generate_music.py:309-318`).
Base is not turbo (`checkpoints/acestep-v15-base/config.json:80`, `"is_turbo": false`), and Expr4 refuses turbo
models (`expr4/algorithms/policy.py`, `Expr4Policy.__init__`).

## 2. What `generate_audio` does with `diffusion_guidance_scale = s`

All references are in `acestep/models/base/modeling_acestep_v15_base.py`.

- **Line 1967:** `momentum_buffer = MomentumBuffer()`. A fresh buffer per call, i.e. per clip (B = 1), so clips do not
  influence each other.
- **Line 1996:** `do_cfg_guidance = diffusion_guidance_scale > 1.0`. At s = 1 nothing below runs.
- **Lines 1997-2002**, the **unconditional branch**:
  - `encoder_hidden_states = cat([enc, self.null_condition_emb.expand_as(enc)])`. The learned null embedding replaces
    the whole packed text + lyric encoder sequence. `null_condition_emb` is a `[1, 1, hidden]` parameter (line 1625).
  - The encoder mask, `context_latents` (source latents / chunk masks) and the attention mask are duplicated unchanged.
    The only difference between the branches is the conditioning sequence.
- **Lines 2038-2050:** `x = cat([xt, xt])`, then ONE `self.decoder(hidden_states=x, ..., use_cache=True)` call per step
  on batch 2B. "2 × DiT evaluations per step" means two rows of one batched forward, not two calls. ACE-Step's own
  VRAM pre-check says the same: CFG "runs two forward passes per step (doubling activation memory)"
  (`generate_music.py`, `_vram_preflight_check`).
- **Line 2054:** guidance applies for `t` in [cfg_interval_start, cfg_interval_end] = [0, 1] (defaults at 1859-1860).
  That is every step.
- **Line 2056:** `pred_cond, pred_null_cond = vt.chunk(2)`.
- **Lines 2058-2064:** `use_adg` is False (default at 1864; `GenerationParams.use_adg = False`, `inference.py:148`), so the
  step calls `apg_forward(pred_cond, pred_uncond, guidance_scale=s, momentum_buffer=momentum_buffer, dims=[1])`.
- **Lines 2162-2167**, Euler ODE: `xt = xt - vt * dt`. `sampler_mode = "euler"` and `infer_method = "ode"` are the
  defaults: lines 1871 and 1852, and `inference.py:152-153`. The Heun corrector, a second decoder call, is never used.
- **Velocity norm clamp and EMA:** off, because `velocity_norm_threshold = velocity_ema_factor = 0` (lines 1872-1873).
- **DCW:** off for Base. `dcw_enabled = None` resolves to `is_turbo`, which is False for Base
  (`inference.py:159`; `generate_music.py:181-193`; `service_generate_execute.py:64-70`).

`apg_forward` lives at `acestep/models/common/apg_guidance.py:33-56` (re-exported by `models/base/apg_guidance.py`):

```
diff  = pred_cond - pred_uncond
diff <- momentum_buffer.update(diff); running_average      # MomentumBuffer(momentum = -0.75), lines 5-13:
                                                           #   r_t = diff_t + (-0.75) r_{t-1}
diff <- diff * min(1, 2.5 / ||diff||_dims)                 # norm_threshold = 2.5 (default)
diff = diff_parallel + diff_orthogonal                     # projection onto pred_cond over dims = [1], in float64
v    = pred_cond + (s - 1) * (diff_orthogonal + 0 * diff_parallel)    # eta = 0 (default)
```

`dims = [1]` is the time axis of the `[B, T, C]` latents, so norm and projection are taken per channel, over time.
Textbook CFG (`cfg_forward`, line 59-60: `uncond + s (cond − uncond)`) is NOT used.

Three consequences:

- **The scale differs from textbook CFG.** At s = 7 the guided velocity is `pred_cond + 6 · (projected, norm-clipped,
  momentum-filtered difference)`, not `uncond + 7 · (cond − uncond)`. Doses are therefore not comparable with CFG
  numbers from other models.
- **Guidance has memory across steps.** The momentum buffer is reset per clip.
- **CFG 7 is ACE-Step's own default for Base:** `GenerationParams.guidance_scale = 7.0` (`inference.py:147`) and
  `generate_audio(diffusion_guidance_scale=7.0)` (line 1855). X01's CFG-7 arm is therefore the official Base sampler.
  The Expr4 formal runs used CFG 1.0, which is purely conditional.

## 3. GCCA's own guidance code is not on this path

GCCA has its own copy of the guidance:

- `configs/guidance.yaml:16-24`: apg, scale 7.0, norm_threshold 2.5, eta 0, dims [1], **momentum null** (an explicit
  GCCA deviation: stateless APG), cfg_interval [0, 1], unconditional `null_condition_emb`, use_adg false.
- `policy.py`, `guided_velocity` / `apg` / `rows_for` at lines 286-322 and 367-374.

That code is used only by `rollout()` / `trajectory()`, the training rollouts (`_generate_audio_hook` at 376: anything
but `_mode == "rollout"` goes to the stock `_orig_generate_audio`). `generate_stock` sets `_mode = None`
(lines 443-447), so every extension clip uses ACE-Step's **stateful** APG (momentum −0.75), not GCCA's stateless
variant. The formal Expr4 training ran at guidance 1.0, where neither variant is active.

## 4. Run-time checks (recorded in `checks.json` and STATUS.json of X01 / X01b / XS_smoke)

| check | how | gate |
|---|---|---|
| unconditional branch evaluated | `ext.gen.DitProbe`, a read-only forward pre-hook on `policy.model.decoder`: for doubled batches, `encoder_hidden_states[B:]` must equal `null_condition_emb.expand_as(...)` exactly (`uncond_null = 1`) | yes |
| 2 × DiT per step | the same hook counts calls and rows: per clip `dit_calls == steps`, rows 2 at s > 1, rows 1 at s = 1 (`ext.gen.dit_ok`, on every clip of every grid) | yes |
| output ≠ CFG 1 | `cfg_differs`: CFG-7 vs CFG-1 clip of the same prompt and seed, `max abs diff > 0` (X01: first 3 prompts per model) | yes |
| CFG 1 = formal path | `formal_identity`: the stored CFG-1 / 50-step clip is regenerated through `inference.model_state` + `policy.generate` with no override, same process and GPU; `max abs diff == 0` (formal repro on the RTX 5090 was 0.0) | yes |
| cross-GPU | X01b: max abs diff vs the X01 (RTX 5090) clip of the same key | no (informational) |

`ext.gen.sampler` touches nothing but the three attributes above. The CPU tests check that the override is restored
(`tests/test_ext_infer.py::test_cfg_call_counting_and_override_restored`). They also count calls and rows through a
CPU double that reproduces the stock batching and APG
(`tests/test_ext_infer_fakes.py`, `test_cfg1_bit_identical_to_formal_path`). The real ACE-Step path is verified only
by the GPU smoke `XS_smoke`.
