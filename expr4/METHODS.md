# Expr4 training methods: A1 DDPO and A3 DiffusionNFT on ACE-Step 1.5 Base

Owner: trainer (`train.py`, `inference.py`, `algorithms/`, `reward.py`, `common.py`, `run.py`, `configs/expr4.yaml`).
Every number below is in `configs/expr4.yaml`; the run copies it to `runs/<method>/resolved_config.yaml`.

## 1. Sources

| What | Source | Version used |
|---|---|---|
| DDPO | Black et al., *Training Diffusion Models with Reinforcement Learning*, [arXiv:2305.13301](https://arxiv.org/abs/2305.13301); reference code [kvablack/ddpo-pytorch](https://github.com/kvablack/ddpo-pytorch) | paper v4 |
| Flow-SDE rollout for flow models | Liu et al., *Flow-GRPO*, [arXiv:2505.05470](https://arxiv.org/abs/2505.05470); [yifan123/flow_grpo](https://github.com/yifan123/flow_grpo) | paper |
| DiffusionNFT | Zheng et al., *DiffusionNFT: Online Diffusion Reinforcement with Forward Process*, [arXiv:2509.16117](https://arxiv.org/abs/2509.16117); official [NVlabs/DiffusionNFT](https://github.com/NVlabs/DiffusionNFT) | commit `cbb14f84b8312b620390dfcbe2fab69c1383b104`, `scripts/train_nft_sd3.py`, vendored unmodified in `temporal_nft/third_party/DiffusionNFT/train_nft_sd3.py` |
| Generator | [ace-step/ACE-Step-1.5](https://github.com/ace-step/ACE-Step-1.5), DiT checkpoint `acestep-v15-base` (Hugging Face `ACE-Step/acestep-v15-base`) | commit `ca1e85fe9430179831e6bc6be790c332190a3866` |
| Reward M3 | [Guanymsl/Robust_RM](https://github.com/Guanymsl/Robust_RM), `M3_best.pt` | commit `087c9469983385c6066f32139e672bbfa43f5a62`, weights sha256 `07e44165321f00bb3d8dfe221d4ee342739929268a2a42504bde9294c9a070aa` |
| Reviewed implementations reused unmodified | `temporal_nft/tnft/{generator,ddpo,objective,runtime}.py` (sha256 pinned in `algorithms/__init__.py`, checked at import); the teammates' GCCA `src/gcca/ace_step/policy.py` (`$GCCA_ROOT`); `research/study10s/rm/reward_adapter.py` + `m3_score_server.py` | Phase 22 review pins |

## 2. ACE-Step 1.5 Base: time convention and sampler

ACE-Step 1.5 is a rectified flow. In `acestep/models/base/modeling_acestep_v15_base.py` (commit above):
`x_t = t·ε + (1−t)·x_0` (`renoise`, line 1833), the DiT predicts the velocity `v = ε − x_0`, and
`x̂_0 = x_t − t·v` (`get_x0_from_noise`, lines 1822–1826). `generate_audio` (line 1836) builds the grid
`t = linspace(1, 0, steps+1)` and, if `shift ≠ 1`, `t ← shift·t / (1 + (shift−1)·t)` (lines 1949–1951). With the
default `sampler_mode="euler"`, `infer_method="ode"`, no norm clamp and no velocity EMA, it takes the Euler step
`x_{t_prev} = x_t − v·(t_curr − t_prev)`. This is the same convention as SD3 and the official DiffusionNFT code
(`xt = (1−t)·x0 + t·noise`, `x0_pred = xt − t·v`), so the NFT loss carries over without a change of variables.
GCCA's `time_grid(steps, shift)` reproduces the grid exactly (`algorithms/policy.time_grid_ok`).

Settings shared by every arm and phase (training rollouts, in-loop validation, test generation):
`acestep-v15-base`, 50 steps, shift 1.0, guidance 1.0 (the CFG branch is off, so there is one decoder call per step),
lyrics `"[Instrumental]"`, `instrumental=True`, duration 10.0 s, and output at 48 kHz stereo. The language-model
planner is off: GCCA calls `generate_music(handler, None, …)` with `thinking` and all CoT flags False, so the
caption reaches the DiT unchanged. Guidance 1.0 is the setting under which the learning rates were selected and the
DDPO log-probability replay was reviewed. ACE-Step's own default (`diffusion_guidance_scale = 7.0`) is **not** used.

## 3. Shared training setup (A1 and A3)

- LoRA rank 8, α 8, dropout 0, on the DiT attention `q_proj/k_proj/v_proj/o_proj` (ACE-Step `inject_lora_into_dit`).
  `GuidedPolicy.init_lora(42)` draws A ~ kaiming_uniform(a=√5) from a seeded CPU generator and sets B = 0, so the
  initial policy is exactly the base model. The LoRA masters are fp32; the forward passes run under bf16 autocast;
  TF32 is off.
- AdamW (β 0.9/0.999, ε 1e-8, weight decay 0.01), constant learning rate (A1 6e-4, A3 1e-4, fixed), and
  `clip_grad_norm_` at 1.0.
- Round r = 1..200 uses the train prompt with `order == r−1`: one shared shuffle, and each prompt is used exactly
  once. Each round draws G = 4 clips with seeds `seed_for("expr4_train", r, k)`. The training timesteps (4 of the 50
  grid indices per clip) come from `seed_for("expr4_train", r, k, "timestep")`. Every round does exactly one
  `optimizer.step()`; the log counts optimizer steps, backward calls and skipped steps separately.
- Reward: M3 on the decoded 10-s clip, with the text `gen_prompt` (the raw caption). M3 is frozen and is never
  optimised, and the raw scores are logged. Advantage within the group (the official group-relative form):
  `A_i = (R_i − mean R) / (std_pop R + 1e-4)` in float32. This equals tnft `credit_weights(method="standard")`,
  which a test checks.
- **Zero group variance.** If std = 0, then every `R_i − mean R` is exactly 0, so `A = 0`: there is no division by
  zero, and NFT gets weights of exactly 0.5. The round still takes its optimizer step and is logged with
  `zero_variance = 1`. No round is ever skipped or resampled. What that step does:
  - A1: no policy gradient, only the KL term.
  - A3: no reward direction. With r = 0.5 the positive and negative terms leave a small pull of θ towards θ_old
    (∝ t²‖v_θ − v_old‖², exactly as in the official code), plus the reference term and weight decay.
- `loss_input_k` in `training_log.csv` is the value that actually enters the loss: the clipped `A_i` for A1, and
  the optimality weight `r_i` for A3.

## 4. A1: DDPO (`algorithms/ddpo.py`)

**Rollout.** We use the Flow-SDE of Flow-GRPO (GCCA `transition="flow_sde"`, noise level a = 0.7). The rollout runs
under the **current** LoRA, so it is on-policy. For a grid step t → t' with dt = t' − t < 0:

- `s = a·√(t / (1−t))` (at t = 1, the denominator uses `1 − t_1`);
- `μ = x·(1 + s²·dt/(2t)) + v·(1 + s²·(1−t)/(2t))·dt`;
- `σ = s·√(−dt)`;
- `x' = μ + σ·ε`.

The log-probability of the cached action is the Gaussian `log N(x'; μ, σ²I)` summed over all T×C latent elements
(GCCA `sample_step`, `transition`, `gaussian_logp_elements`).

**Loss**, per round (port of the reviewed `tnft.ddpo.train_group`, method `ddpo`, λ_local = 0):

`L = mean_{i,k} [ max(−A_i·ρ, −A_i·clip(ρ, 1−c, 1+c)) + β·KL_k ]`, where:
- `ρ = exp((log p_θ − log p_old)/(T·C))`;
- `c = 1e-4`;
- `β = 0.04`;
- `KL_k = mean‖μ_θ − μ_ref‖² / (2σ_k²)`, with μ_ref taken under the initial LoRA;
- the mean runs over the 4 clips and their 4 training timesteps.

Each (clip, timestep) pair has its own backward pass with `loss/(G·4)`, followed by one clip and one step.

**One inner epoch.** With one inner epoch, `ρ = 1` at the only pass, so the clip is inactive and the gradient is
`−A_i·∇log p_θ`. This is exactly the DDPO score-function estimator (DDPO_SF); the PPO form is kept only so that the
reviewed code path stays the same. A first-pass guard `|log ρ| ≤ c/2` checks it.

**Differences from the DDPO paper:**
- the SDE is the Flow-GRPO one, because ACE-Step is a flow model, not DDIM with η = 1;
- a KL term to the initial LoRA is added (Flow-GRPO style; it was part of the setting under which lr 6e-4 was
  selected);
- 4 of the 50 timesteps are trained per clip;
- `inner_epochs = 1`.

`train_group` with `ddpo_passes = 1` and `ddpo_update` give bit-identical updates on the CPU test policy
(`tests/test_trainer_algorithms.py::test_ddpo_update_equals_tnft_train_group_one_pass`).

**Replay checks (pre-declared policy).** Before the update, `log p_old` is recomputed in the training layout (grad
mode, detached) and compared with the rollout record. Four checks follow:

1. **Exact checks (abort on any difference):** the time grid is identical, and σ_k is identical.
2. **Transition-mean diagnostic (logged as `ddpo_mean_gap_max`):** the rollout noise ε_k is regenerated from the
   trajectory's noise seed, and the check reports `max|μ_replay − (x' − σ·ε)| / σ`, the mean gap in units of σ.
3. **Log-prob parity, per element:** `gap = |log p_replay − log p_rollout| / (T·C)`.
   - gap > **1e-2**: recorded in `runs/ddpo/ddpo_parity_events.csv` (round, sample, step, gap, action), and
     training continues;
   - gap > **5e-2**: the run aborts (`ReplayError`, STATUS FAIL, `retry_allowed=false`, last valid checkpoint
     kept).

   The count and the maximum of all gaps go to STATUS.json (`ddpo_parity`) and to `training_log.csv`
   (`logprob_check_max`, `ddpo_parity_events`).

   Rationale:
   - The PPO ratio uses the recomputed `log p_old`, not the rollout value, so a replay gap never enters the loss;
     the check is only a guard against a broken replay.
   - bf16 rollout-versus-replay rounding was measured at 1e-4 to 5.5e-3 per element, with one 1.28e-2 spike that
     aborted an earlier run at the old limit of 1e-2.
   - A wrong step, σ or LoRA state gives O(1) gaps. The rule "record (1e-2, 5e-2], abort > 5e-2" was used in the
     reviewed retry, where no gap occurred in 480 updates.
   - The rule is fixed before the formal runs and is not tuned afterwards.
4. **First-pass log-ratio check:** if `|log ρ| > c/2 = 5e-5`, the run aborts.

## 5. A3: DiffusionNFT (`algorithms/diffusion_nft.py`)

Port of official `train_nft_sd3.py` lines 912–970, implemented in the reviewed `tnft.objective.nft_loss`:

- **Rollout:** G = 4 clips from the stock Euler ODE under the *old* policy `θ_old`. The clean latent `x_0` and the
  conditioning are cached.
- **Reward → optimality probability:** `r_i = clamp(0.5 + clip(A_i, −5, 5)/(2·5), 0, 1)` (official lines 912 and 928–929).
- **Forward noising:** at the 4 training grid indices j per clip, `x_t = (1−t)·x_0 + t·ε`, with ε from
  `seed_for("expr4_train", r, k, j, "noise")`.
- **Implicit policies:** `v⁺ = β·v_θ + (1−β)·v_old` and `v⁻ = (1+β)·v_old − β·v_θ`, with β = 1.0.
- **Loss:** `L = (A_max/β)·mean[ r·‖x_t − t·v⁺ − x_0‖²/w⁺ + (1−r)·‖x_t − t·v⁻ − x_0‖²/w⁻ ] + c_ref·mean‖v_θ − v_ref‖²`.
  - `w±` are the detached fp64 mean absolute x_0 errors, clamped at 1e-5 (official adaptive weighting).
  - `A_max = 5`.
  - `c_ref = 1e-4`.
  - `v_ref` is the initial LoRA, i.e. the base model.
- **Old policy:** after each step, `θ_old ← d·θ_old + (1−d)·θ` with `d = min(0.5, 0.001·round)` (official
  `return_decay`, type 1).
- **Velocity:** the conditional DiT velocity without guidance or momentum (`NFTGenerator.velocity`).
- **Step:** one backward pass per (clip, timestep) with `loss/(G·4)`, one clip, one step.
- **Evaluation:** the current θ, not θ_old.
- **Mapping:** ACE-Step and SD3 share t ∈ [0, 1] (t = 1 is noise) and the target `v = ε − x_0`. The official
  per-prompt `stat_tracker` grouping equals our group of 4 clips of one prompt.

## 6. In-loop validation, test generation, checkpoints

**Validation** runs at rounds 0, 50, 100, 150 and 200, on the 20 validation prompts with 1 clip each. Seeds are
`seed_for("expr4_val", sample_id)` and are identical across rounds and methods. Output goes to
`runs/<m>/val/round_XXX/` (float32 WAV, `val_m3.csv`, `COMPLETE.json`). The RNG state is saved and restored
around validation, so validation does not change training.

**Round 0** is the initial LoRA, i.e. the base model:
- It is generated once under `runs/_shared_round0` (with a lock) and copied to both runs (sha256 checked).
- Before it is generated, a zero-effect check runs. Every `lora_B` must be exactly 0, and the DiT velocity with
  adapters on versus off must have a relative difference ≤ 1e-5. The difference between two full generated clips
  is recorded but not gated, because of possible kernel nondeterminism.

**Test generation** (`run.py --stage inference --model X`):
- 100 test prompts, 1 clip each, seed `seed_for("expr4_test", sample_id)`.
- The sampler, steps, guidance and inputs are identical for all three models. Baseline is the initial LoRA
  (B = 0); ddpo and diffusion_nft load their round-200 checkpoint. The checkpoint is refused unless STATUS is PASS,
  META.json matches the sha256, the config fingerprint matches, and the LoRA init matches.
- The raw 10-s output is written as float32 WAV, with no gain, clipping, selection or repair. Peaks ≥ 1 and silent
  outputs are kept and noted in the manifest.
- A technical failure is retried with the same seed (2 retries). Non-finite audio is a FAIL and is not retried.
- All three models must run on the same GPU type, which `context.json` checks.
- The manifest is `outputs/<model>/manifest.csv`, merged into `outputs/generation_manifest.csv`.
- One clip per model is regenerated and its maximum absolute difference is recorded. This is a determinism
  record, not a gate.

**Checkpoints** are written at rounds 0, 50, 100, 150 and 200, plus `latest` after every round. Each `state.pt`
holds:
- the LoRA, old-policy LoRA, reference sha256, AdamW and scheduler state;
- the torch, CUDA, numpy and python RNG states;
- the prompt cursor, counters, guard state and parity summary;
- the train-config fingerprint, sha256 of every training source file, and the data LOCK sha256.

`META.json` is written last and carries the sha256 of `state.pt`.

**Resume** starts from the latest complete checkpoint:
- It is refused on any mismatch of the train config, code, data lock or LoRA init (`NonRetryableError`).
- Rows, checkpoints and validation folders beyond the resume point are moved to `discarded/` or `_superseded_*`.
  Nothing is deleted.

## 7. Failure guards

Every FAIL STATUS carries two flags. `retry_allowed` says whether an automatic resubmission can succeed.
`force_required` marks a failure that is a property of the run; a rerun then needs `--force-retry` after diagnosis.

| Condition | Action |
|---|---|
| NaN/Inf reward (M3 itself raises), loss, gradient norm or audio | FAIL, `retry_allowed=false`, `force_required=true` |
| DDPO replay error: grid or σ mismatch, log-prob gap > 5e-2, first-pass log-ratio > 5e-5 | FAIL, `retry_allowed=false`, `force_required=true` |
| Frozen weights changed: sha256 of the non-LoRA state_dict tensors (parameters and persistent buffers) of the DiT, VAE and text encoder. Checked at every milestone, before that checkpoint is written | FAIL, `retry_allowed=false`, `force_required=true` |
| All 4 clips silent (peak < 1e-4) in 3 consecutive rounds | FAIL (collapse), `retry_allowed=false`, `force_required=true` |
| Train config of the run folder changed (train fingerprint), data LOCK changed, code or LoRA init differ from the checkpoint | FAIL, `retry_allowed=false`, `force_required=true` |
| Missing file (e.g. Base weights) | FAIL, `retry_allowed=false`, rerun without `--force-retry` once fixed |
| Technical generation failure | 2 retries with the same seed; still failing → FAIL, `retry_allowed=true` |
| SIGTERM (Slurm limit) or other exception | FAIL, `retry_allowed=true`; the next run resumes from `latest` |
| Mean reference deviation > 0.05 over 20 rounds | **warning only**, in STATUS `warnings` and the log; the Phase-22 abort rule is not reused. The quantity is the KL for A1 and ‖v_θ − v_ref‖² for A3 |

Other protections:
- Edits of the non-training config sections (eval, data, smoke, inference) do not block a resume. The old
  `resolved_config.yaml` is archived and replaced.
- Only one job per run folder or output folder: a heartbeat lock in `.run.lock`. A lock without a heartbeat for
  5 min (an OOM-killed job) is broken; the shared round-0 lock and the manifest lock work the same way.
- Earlier STATUS files are archived in `status_history/`.

## 8. What Expr4 changes relative to the reviewed code

1. `algorithms/policy.py`:
   - `Expr4Policy.__init__` takes the DiT folder from the config (`acestep-v15-base` instead of GCCA's
     `acestep-v15-sft`) and the checkpoint and ACE-Step locations from `$ACESTEP_CHECKPOINTS_DIR` and
     `$ACESTEP_REPO`;
   - it then repeats the 8 lines of `NFTGenerator.__init__` and `DDPOGenerator.__init__` verbatim;
   - there is no automatic download;
   - added, with no effect on training: frozen hashes, the zero-effect check, SDE noise replay, and identity.
2. `algorithms/ddpo.py`: `train_group` restricted to `method="ddpo"` with one pass. The fixed `PARITY_LIMIT = 1e-2`
   is replaced by the pre-declared record/abort rule of §4. Added: the exact σ and grid checks, the mean-gap
   diagnostic, and per-round metrics.
3. `algorithms/diffusion_nft.py`: the NFT update with seeded forward noise and one step per round. `nft_loss` and
   `update_old` are unchanged.
4. Loop, seeds, checkpoints, validation, guards and logging are new (`train.py`). The tnft `scripts/train.py` is not
   used.

## 9. Status after the formal run (2026-12-16) and open points

- **Resolved: Base weights.** `acestep-v15-base` was downloaded from Hugging Face `ACE-Step/acestep-v15-base` at commit
  `e432212fec32b8965a14ffa57ae653438d6abd14` (MIT). `model.safetensors` has sha256 `4177f600…`, verified against the
  hub's LFS hash and again at load time.
- **Resolved: GPU validation.** The GPU smoke runs passed: generation, and training after the freeze fix of
  `algorithms/policy.py`. Before that fix, 675 VAE / text-encoder parameters still had `requires_grad`. Both formal
  runs completed 200 rounds (`results/final_report.md`):
  - DDPO replay gap per element: max 3.3e-3, 0 events above 1e-2.
  - Peak trainer VRAM: 7.1 GB on an RTX 5070 Ti.
- **Open: learning rates.** A1 6e-4 and A3 1e-4 were selected on `acestep-v15-sft` (Phase 22), not on Base. They are
  kept fixed as the spec requires.
- **M3 licence gate: NOT_ACCEPTED.** The licence fields of the Robust_RM repo and weights are unconfirmed. This is
  recorded in `reward.info()` and is not resolved here.
- **The test suite checks** that DDPO equals the reviewed `train_group` and that NFT uses the reviewed `nft_loss`.
  It cannot check numerical behaviour of the real ACE-Step DiT under bf16.
