# DDPO_VS_NFT: A1 (DDPO) and A3 (DiffusionNFT) as implemented, and what a fair 10-s comparison must equalise

Scope: maths, code reading and descriptive checks on real logs. No training was run. Code is read-only
(`TemporalDiffusionNFT/`, local VERSION d26670d; GCCA sampler `gcca_experiment/src/gcca/ace_step/policy.py`).
Real-data numbers come from `real_check.py` → `real_check_results.json` / `REAL_CHECK_tables.md` (label: **old RM,
30-s clips**). Nothing here ranks the methods.

Tags: **[PROVEN]** derived here (assumptions stated) · **[STANDARD]** known result + citation · **[REAL-DATA]** computed
by `real_check.py` on the exported logs · **[HYPOTHESIS]** plausible, not shown · **[NEGATIVE]** checked and does not
hold, or cannot be determined from the available data. "Code" = read directly from the file:line given.

Paths: `train.py` = `TemporalDiffusionNFT/scripts/train.py`; `credit.py`, `objective.py`, `ddpo.py`, `generator.py` =
`TemporalDiffusionNFT/tnft/`; `policy.py` = `gcca_experiment/src/gcca/ace_step/policy.py`; `rollout.yaml` =
`gcca_experiment/configs/rollout.yaml`; `../estimators/` = this study's estimator work (reused, not redone).

---

## 0. Summary

1. Both arms share the rollout schedule, the reward, the group advantage a = (R − mean)/(popSD + 1e-4)
   (`credit.py:56-59`; |a| ≤ √3 at G = 4, so the ±5 clamp never binds, `../estimators/ESTIMATORS.md` §0.1) and
   the 1/(G·J) averaging over 4 samples × 4 grid timesteps. The timestep indices are even the *same* for both
   (`train.py:669-673`). [Code]
2. Per latent element and per (sample, timestep), the two objectives have the same three-part shape (§2.4) [PROVEN]:
   - NFT: (t/m)·[C·β·δ² − 2·a·δ·h] + λ·(v_θ − v_ref)², with δ = v_θ − v_old, h = u − v_old (the forward-process
     regression residual), C = adv_clip = 5, λ = 1e-4.
   - DDPO (ratio ≈ 1): A·w_k·δ·ξ + A·κ_k·δ² + β_KL·κ_k·(v_θ − v_ref)², with ξ the reverse-SDE noise that produced
     the action, w_k² = 2κ_k, β_KL = 0.04.
3. DDPO pass 1 is a score-function policy gradient of the **SDE-sampler** objective. Its scale is (G−1)/(G·K·N)
   (K = 50 steps, N = latent elements), on top of the group-SD bias. Pass 2 is a PPO-style surrogate on stale samples.
   The importance ratio is exp(mean log-ratio), not the joint ratio. [PROVEN / STANDARD]
4. NFT takes one Adam step per round toward the advantage-weighted flow-matching target v_old + (a/(Cβ))·h.
   Its function-space optimum is v_old + (2/β)·E[(w − ½)h | x_t]. This equals the DiffusionNFT paper's
   v_old + (2/β)Δ (Thm 3.2, checked in the local paper text) when v_old is the exact velocity of the old samples.
   It is also a value-gradient (guidance) shift: −(t/((1−t)βC))·∇ₓE[a | x_t]. [PROVEN + STANDARD]
5. The timestep weighting is opposite. NFT's signal weight is ∝ t (high noise). DDPO's is
   w_k ∝ √((1−t)/t): the last 5 of 50 steps carry 62 % of w_k² and of the KL weight κ_k. [PROVEN, numbers REAL-DATA §E]
6. **Under AdamW, lr is not comparable across the two objectives.** The step is ≈ lr·m̂/√v̂, so it does not depend on
   the gradient scale. The 17× gradient-norm gap does not matter (NFT/DDPO 17.2 [15.2, 19.5]; matched formal pairs
   20.4–21.7) [REAL-DATA], except through Adam's ε: DDPO's per-coordinate gradient is only 14–20·ε, so ε trims its
   steps by at least ≈ 5–7 %. What does differ:
   - optimizer steps per update: 1 for NFT, 2 for DDPO;
   - gradient SNR (noise-dominated steps move ∝ lr·√n, signal-dominated ∝ lr·n);
   - each method's internal brake.

   Match a **common functional deviation** (velocity MSE to the reference on a fixed probe set) and the
   parameter displacement. Do not match lr (§5). [PROVEN in the stated model]
7. The reference terms are not in the same units. Converted to velocity MSE, DDPO's 0.04·KL equals
   0.04·κ_k·(v_θ − v_ref)²: 44× NFT's 1e-4 on average over the grid, and concentrated at low noise.
   NFT's reference term is ≈ 3·10⁻⁵ of its own proximal term (order-of-magnitude estimate). Removing it or scaling it
   ×100 left the deviation unchanged over 40 updates [REAL-DATA, weak: at the numerical floor]. The KL thresholds in
   `screen_rules.py` (0.05 / 0.02 / 2e-4) correspond to velocity-MSE 0.45 / 0.18 / 1.8e-3 under a uniform-step
   assumption, i.e. ≈ 9× looser than A3's (§6) [PROVEN arithmetic, HYPOTHESIS applicability].
8. Compute per update (G = 4, J = 4), same 200 rollout NFE [Code]:

   | | training forwards | training backwards | AdamW steps |
   |---|---|---|---|
   | NFT | 48 | 16 | 1 |
   | DDPO | 64 | 32 | 2 |

   That is 1.17× in forward-equivalents if bwd = 2 fwd [PROVEN arithmetic]. Measured 30-s update time
   DDPO/NFT [REAL-DATA]:
   - RTX 5090: 1.168 [1.150, 1.198];
   - RTX 5070 Ti: 1.103 [1.096, 1.109];
   - peak VRAM ratio: 0.998–1.000.

   **Equal rollout counts ≠ equal compute.** In DDPO's time for 640 rollouts, NFT makes 748 (5090) or 706 (5070 Ti).
9. Missing data. The exported logs contain no DDPO KL or clip fraction, and no DDPO gradient SNR exists anywhere.
   So DDPO deviation growth vs lr, and the A1 branch of the screening rules, cannot be checked on real data
   [NEGATIVE].

---

## 1. Notation and code map

G = 4 samples per prompt (`group_size`). J = 4 training timesteps per sample (`train_timesteps_per_sample`).
K = 50 grid steps, t_k = 1 − k/50 (`policy.py:79-83`, shift 1). N = F·64 latent elements (F = 250 frames at 10 s,
750 at 30 s; `TRAINING_PREP.md` §3). avg_e = (1/N)Σ_e. C = adv_clip = 5, β = nft_beta = 1, λ = reference_coefficient
= 1e-4, ε = ddpo_clip = 1e-4, β_KL = ddpo_kl_beta = 0.04, a = noise_level = 0.7 (`rollout.yaml:9`).

| step | NFT (A3, `--method standard`) | DDPO (A1, `--method ddpo`) |
|---|---|---|
| prompt | `prompts[schedule[update % n]]`, schedule = randperm(seed) (`train.py:420, 623`) | same |
| rollout seed | `seed_for(seed, update, example_id, k)` (`train.py:629`) | same |
| sampler | stock Euler ODE from the **old (EMA)** LoRA, guidance 1 (`train.py:636` → `generator.py:60-69`, `old=True`) | Flow-SDE, a = 0.7, **current** LoRA, log-probs stored (`train.py:631` → `ddpo.py:35-43`; `policy.py:376-425`) |
| reward → advantage | `credit_weights(method='standard')`: R_i, a_i (`credit.py:53-60`), local ≡ 0 (`:62-63`) | same call with `DDPO_CREDIT['ddpo']='standard'` (`train.py:57, 662-667`); A_i = clamp(a_i, ±5) (`ddpo.py:85`) |
| per-sample weight | w_i = clamp(½ + a_i/(2C), 0, 1) (`credit.py:121-126`) ∈ [0.327, 0.673] | — |
| timesteps | `randperm(50)[:4]`, seed `seed_for(seed, update, k, 'timestep')` (`train.py:669-673`) | same indices (transition k → k+1) |
| training loss | `nft_loss` (`objective.py:9-38`), loop `train.py:687-705` | `train_group` (`ddpo.py:65-176`), call `train.py:678-684` |
| optimiser | `AdamW(lora_params, lr, weight_decay=0.01)` (`train.py:421`; torch defaults β = (0.9, 0.999), ε = 1e-8); one clip(1.0) + one step per update (`train.py:708-710`) | same optimiser object; clip(1.0) + step **per pass**, 2 passes (`ddpo.py:27, 110, 155-158`) |
| old policy | EMA: old ← d·old + (1−d)·θ, d = min(0.5, 0.001·(update+1)), update = 0-based loop index (`generator.py:84-96`, `train.py:710`) | recomputed from the current LoRA before pass 1 of every update (`ddpo.py:92-107`); no EMA: `update_old` is skipped by the `if not is_ddpo` guard (`train.py:707`; `decay = None` at `:684`) |
| reference | v_ref = initial LoRA (B = 0) (`generator.py:27`) | same state, transition means cached once per update (`ddpo.py:89-91`) |
| logged deviation | `reference_deviation` = avg (v_θ − v_ref)² (`objective.py:35`, `train.py:704, 720`) | `ddpo_reference_transition_kl` (`ddpo.py:166`); `reference_deviation` = None in the unmodified trainer (`train.py:677, 720`). The 10-s wrapper copies the KL into it (`train/train10.py:165-171`) |
| logged gradient norm | pre-clip norm of the single step (`train.py:708, 720`) | pre-clip norm of the **last** pass only (`ddpo.py:155, 173`) |

---

## 2. (a) The objectives exactly as implemented, and their gradients

### 2.1 NFT (A3)

For sample i with clean latent x0 (ODE sample of the old policy) and grid time t = t_j, fresh noise ε
(`train.py:691-694`, seed `seed_for(seed, update, k, j, 'noise')`):
x_t = (1−t)·x0 + t·ε, u = ε − x0 (flow-matching target), v_θ = v_θ(x_t, t, c) (`generator.py:71-81`). v_old and
v_ref are the same network evaluated under the old and reference LoRA states, without grad (`train.py:695-697`).

Transcription of `objective.py:24-36` [Code]:
- (24-25) v⁺ = β·v_θ + (1−β)·v_old, v⁻ = (1+β)·v_old − β·v_θ (v_old detached);
- (26) x̂± = x_t − t·v±;
- (28-30) d± = avg_e |x̂± − x0| in fp64, detached, clamped ≥ 1e-5 (one scalar per sample);
- (31) l⁺ = (x̂⁺ − x0)²/d⁺, l⁻ = (x̂⁻ − x0)²/d⁻ (elementwise);
- (34) policy = (C/β)·avg_e[w·l⁺ + (1−w)·l⁻] (w broadcast over frames, `:32-33`; all frames valid at 10 s);
- (35) dev = avg_e (v_θ − v_ref)²;
- (36) ℓ = policy + λ·dev.

Per update: L_NFT = (1/(G·J))·Σ_i Σ_{j∈J_i} ℓ_ij. Implementation: `(loss/(G·len(js))).backward()` (`train.py:703`),
then `clip_grad_norm_(…, 1.0)`, `opt.step()`, `update_old` (`train.py:708-710`).

**Per-element form [PROVEN].** Since x̂± − x0 = t·(u − v±), d± = t·m± with m± = avg_e|u − v±|. So
l± = t·(u − v±)²/m±. Let δ = v_θ − v_old and h = u − v_old; then v⁺ − u = βδ − h and v⁻ − u = −βδ − h. When
m⁺ = m⁻ = m (exact at δ = 0, approximate nearby):
  w(βδ − h)² + (1−w)(βδ + h)² = β²δ² − 2β(2w−1)δh + h²,
  ℓ = (t/m)·avg_e[ C·β·δ² − 2C(2w−1)·δh ] + λ·avg_e(v_θ − v_ref)² + const(θ),
and in the unclamped region (always at G = 4) 2w − 1 = a/C, so the linear term is −2a·δh.
Completing the square, the policy part is (t/m)·Cβ·avg_e(δ − a·h/(Cβ))² + const. Each sample therefore regresses v_θ
toward the target v_old + (a/(Cβ))·(u − v_old) [PROVEN]. With a ∈ [−√3, √3], a/(Cβ) ∈ [−0.35, 0.35].

**Gradient [PROVEN].** ∂ℓ/∂v_θ (elementwise, per sample) = (2t/N)·[ w(v⁺ − u)/m⁺ − (1−w)(v⁻ − u)/m⁻ ]·C
+ (2λ/N)(v_θ − v_ref). ∇_θ ℓ = Σ_e (∂ℓ/∂v_θ,e)·∇_θ v_θ,e. At δ = 0:
  ∇_θ ℓ = −(2t·a/m)·avg_e[ h·∇_θ v_θ ] + 2λ·avg_e[(v_θ − v_ref)·∇_θ v_θ].
At δ = 0 this is independent of C and β (agrees with `../estimators/ESTIMATORS.md` §6.3, written there as
−2t·a·(x̂ − x0)/d). Away from δ = 0, the term 2C·β·(t/m)·δ (proximal pull to v_old) appears. NFT's old policy lags
the current one by ≈ d/(1−d) of one step (§5.4), so δ is small but not zero.

### 2.2 DDPO (A1)

Transition (`policy.py:324-331`, flow_sde): for state x_k at t = t_k, dt = t_{k+1} − t_k = −1/50,
  s_k = a·√(t/(1−t)) (t = 1 uses t_1 in the denominator), μ_θ = x_k(1 + s_k²dt/(2t)) + v_θ(x_k)·(1 + s_k²(1−t)/(2t))·dt,
  σ_k = s_k·√|dt|; log π_θ(x_{k+1}|x_k) = Σ_e [−(x_{k+1} − μ_θ)²/(2σ_k²) − log σ_k − ½ log 2π]
  (`policy.py:91-92, 513-517`). Write c_k = 1 + s_k²(1−t)/(2t). For t < 1, c_k = 1 + a²/2 = 1.245; at t = 1, c_0 = 1.

Transcription of `ddpo.py` for one update with trajectories τ_i and timestep sets J_i [Code]:
- (89-91) μ_ref(i,k) cached under the reference LoRA (no grad);
- (95-107) old joint/block log-probs recomputed with the current LoRA in the training layout. The rollout/recompute
  gap per element must be ≤ 1e-2 (`:62, 104-107`);
- (110) for pass p = 1, 2:
  - (117) recompute (block, joint, μ_θ) with grad;
  - (119) Δ̄_ik = (log π_θ − log π_old)/(F·64) = (log π_θ − log π_old)/N, the **per-element mean** log-ratio (in the
    code's `F·C`, C is the 64 latent channels, not adv_clip);
  - (121, 50-56) ρ = exp(clamp(Δ̄, ±20)); ppo_ik = max(−A_i·ρ, −A_i·clip(ρ, 1−ε, 1+ε));
  - (122-128) pass 1 only: max|Δ̄| ≤ ε/2, else abort;
  - (141) kl_ik = avg_e(μ_θ − μ_ref)²/(2σ_k²);
  - (142) L_ik = ppo_ik + β_KL·kl_ik;
  - (145) backward of L_ik/(G·J);
  - (155-158) clip(1.0), AdamW step.

So each update makes 2 optimizer steps (logged `optimizer_updates = (update+1)·passes`, `train.py:721`).

**Per-element form [PROVEN].** Let ξ = (x_{k+1} − μ_old)/σ_k. At pass 1 this equals the noise drawn at rollout up to
the bf16 rollout/recompute gap (old = rollout parameters; the code's comment puts the gap at about 1e-4 per element
and the check allows ≤ 1e-2, `ddpo.py:59-62, 104-107`). Let δ = v_θ − v_old at x_k, so μ_θ − μ_old = c_k·dt·δ = −c_k|dt|·δ. Then
  Δ log π_e = [(x_{k+1} − μ_old)² − (x_{k+1} − μ_θ)²]/(2σ_k²) = −w_k·δ_e·ξ_e − κ_k·δ_e²,
  w_k = c_k·√|dt|/s_k, κ_k = c_k²·|dt|/(2s_k²), hence w_k² = 2κ_k (Fisher information of the Gaussian mean
  shift, per unit velocity; numerically checked to 1e-16, REAL-DATA §E).
  kl_ik = κ_k·avg_e(v_θ − v_ref)², because μ_θ − μ_ref = c_k·dt·(v_θ − v_ref) (same x_k).
Inside the clip band, ρ = 1 + Δ̄ + O(Δ̄²) with |Δ̄| ≲ 1e-4, so
  L_ik = −A_i + A_i·avg_e[ w_k·δ·ξ + κ_k·δ² ] + β_KL·κ_k·avg_e(v_θ − v_ref)² + O(Δ̄²).

**Gradient [PROVEN].** ∇_θρ = ρ·∇_θΔ̄ and ∂log π_e/∂v_θ,e = (ξ_e/σ_k)·(−c_k|dt|) = −w_k·ξ_e. Hence, for an active
(unclipped) record,
  ∇_θ L_ik = ρ·A_i·w_k·avg_e[ ξ_e·∇_θ v_θ,e ] + 2β_KL·κ_k·avg_e[(v_θ − v_ref)·∇_θ v_θ];
for a clipped record (A_i > 0 and ρ > 1+ε, or A_i < 0 and ρ < 1−ε) the PPO part is 0. At pass 1, ρ = 1 and ξ is the
rollout noise. At pass 2, ξ_e = (x_{k+1} − μ_old)/σ_k still uses the pass-1 parameters as "old", but v_θ, μ_θ and
the factor ρ are evaluated at the updated parameters. (The ∇ log π_e form at pass 2 has (x_{k+1} − μ_θ)/σ_k in place
of ξ; it differs from ξ by w_k·δ, of order the step.)

### 2.3 Units of the logged quantities [PROVEN]

- NFT `reference_deviation` = avg_e(v_θ − v_ref)² on forward-noised states, t uniform on the grid.
- DDPO `ddpo_reference_transition_kl` = mean over records of κ_k·avg_e(v_θ − v_ref)² on SDE states. The records come
  from **both passes** (`ddpo.py:110, 147, 166`), each evaluated at the parameters *before* that pass's step. So the
  logged KL averages the pre-step-1 and pre-step-2 values and never sees the post-update parameters. It lags the
  adapter that is saved and evaluated by one step.

Both are squared velocity differences of the **same network** (both call the decoder with the same conditioning,
`generator.py:71-81`, `policy.py:286-315` with CFG off at guidance 1). They are weighted differently (λ uniform vs
β_KL·κ_k) and measured on different state distributions. So D_NFT and KL_DDPO/κ̄ are comparable only if the per-step
deviation D_k is flat in k, which is not shown (§6).

### 2.4 Side by side (per element, per sample-timestep record)

| part | NFT | DDPO (ρ ≈ 1) |
|---|---|---|
| signal (linear in δ) | −2a·(t/m)·δ·h, h = u − v_old (forward-process residual) | A·w_k·δ·ξ, ξ = reverse-SDE noise of the action |
| quadratic in δ | +C·β·(t/m)·δ² ≥ 0: proximal to v_old, strength set by adv_clip and β | Σ_i A_i Σ_{k∈J_i} κ_k·avg δ²: each sample draws its own timesteps and κ_k spans ≈ 3800×, so Σ_i A_i = 0 does not cancel it. It is an indefinite quadratic of random sign, i.e. **no consistently positive proximal term**; the hard PPO clip plays that role |
| reference | λ·(v_θ − v_ref)², λ = 1e-4, uniform in t | β_KL·κ_k·(v_θ − v_ref)², 0.04·κ_k ∈ [1.6e-5, 0.062] |
| time weight | t/m, bounded, largest at high noise | w_k ∈ [0.029, 1.76] (max/min 61.6), largest at low noise |
| state | x_t = forward noising of an ODE sample of the EMA old policy | x_k on the SDE trajectory of the current policy |
| anchor (old) | EMA parameters | rollout parameters (exactly on-policy at pass 1) |

All entries [PROVEN] from §2.1–2.2; the numeric ranges are [REAL-DATA] §E of `REAL_CHECK_tables.md` (they are
constants of the grid, computed by `real_check.py`).

---

## 3. (b) Expected gradients: when each is a policy gradient, and what NFT converges to

### 3.1 DDPO pass 1 is a scaled, SD-reweighted policy gradient of the SDE objective

- Timestep subsampling: J_i is a uniformly random 4-subset of {0,…,49}, so E_J[(1/J)Σ_{k∈J} f_k] = (1/K)Σ_k f_k
  [PROVEN: simple random sampling].
- Initial noise does not depend on θ, so ∇_θ log p_θ(τ) = Σ_k ∇_θ log π_θ(x_{k+1}|x_k).
- At pass 1 (ρ = 1, no clip active, guard `ddpo.py:122-128`), the PPO part of the gradient is
  ĝ₁ = −(1/(G·K·N))·Σ_i A_i·∇_θ log p_θ(τ_i), in expectation over J.
- With mean-centring only (b_i = R_i − R̄), E[(1/G)Σ_i b_i·∇log p(τ_i)] = ((G−1)/G)·∇_θ J(θ)
  [STANDARD: Williams 1992; PROVEN for G = 4 in `../estimators/ESTIMATORS.md` §5]. So ĝ₁ estimates
  −((G−1)/G)·(1/(K·N))·∇J_SDE: unbiased up to a **positive constant**, with descent on −J.
- With the group-SD division (`credit.py:56-59`) there is no constant factor in general. Under joint Gaussianity it is
  0.798·∇J_p/σ_p per prompt [PROVEN there; STANDARD: Liu et al. 2025, Dr. GRPO]. This is the same estimator NFT uses.
- J_SDE is the expected reward of the **Flow-SDE sampler with a = 0.7**. Evaluation uses the stock ODE for both arms
  (`train.py:428-429`; `code/gen10.py:228, 250` → `generator.py:60-69`) [Code].
- In continuous time this SDE has the same marginals as the probability-flow ODE of the same velocity field
  [STANDARD: Liu et al. 2025, Flow-GRPO, arXiv:2505.05470. The drift and σ_t = a√(t/(1−t)) match `policy.py:12-15,
  328-330`; equation numbers not checked locally]. With 50 Euler–Maruyama steps, J_SDE ≠ J_ODE by an unmeasured
  discretisation gap [HYPOTHESIS: size unknown]. So DDPO optimises a proxy of the evaluated objective; NFT trains and
  evaluates on ODE samples.
- The 1/N factor comes from the per-element mean log-ratio (`ddpo.py:119`). The gradient scale therefore depends on the
  latent length (N = 16,000 at 10 s, 48,000 at 30 s) [PROVEN]. Under Adam this scale is mostly normalised away (§5),
  but the PPO clip ε acts on the same mean (§6).

### 3.2 DDPO pass 2 and the clip: a surrogate, not an unbiased estimator

- After one AdamW step θ₁ ≠ θ_old, but the samples are still from θ_old. An unbiased off-policy score-function
  estimator would weight by the joint ratio exp(Σ_e Δlog π_e) = exp(N·Δ̄). The code weights by exp(Δ̄) ∈ [1 − ~1e-4,
  1 + ~1e-4] (`ddpo.py:52, 119`), i.e. effectively ρ ≈ 1. So pass 2 is the on-policy estimator re-evaluated at θ₁ on
  stale samples: biased by O(‖θ₁ − θ_old‖) [PROVEN structure; the size is HYPOTHESIS].
- Whether this per-element-mean ratio matches Flow-GRPO's public code is not verified locally [HYPOTHESIS].
- The clip zeroes the PPO gradient of a record once ρ leaves [1−ε, 1+ε] in the improving direction [STANDARD: Schulman
  et al. 2017]. Earlier 30-s DDPO runs logged clip fractions of 0 at lr 1e-5 and 4.8 % at 3e-4 (project docs, quoted in
  `../../train/TRAINING_PREP.md` §4; context only, not recomputed).
- Conclusion: DDPO's update is "policy gradient at pass 1 + one PPO-surrogate step". It is an unbiased policy gradient
  only for pass 1, only for the SDE objective, and only up to the positive constant above and the SD reweighting
  [PROVEN].

### 3.3 NFT: one regression step per round; optimum and convergence

**Expected step [PROVEN].** ∇_θ v_θ depends only on (x_t, t, c). So, at δ = 0 and treating m as given,
E[∇ℓ | x_t] = −(2t/m)·avg_e[ E[a·h | x_t]·∇_θ v_θ ] + reference term, with
  E[a·h | x_t] = Cov(a, u | x_t) + E[a | x_t]·b(x_t),  b(x_t) := E[u | x_t] − v_old(x_t).
b is a consistency error. It is 0 only if v_old is the exact marginal velocity of the distribution its samples come
from. Here x0 comes from a 50-step Euler ODE of the EMA policy, so b ≠ 0 in general [PROVEN that it enters;
size HYPOTHESIS]. This is the "consistency" component that a third-party analysis isolates
(DiffusionART, Prop. 1, as transcribed in `deepmir_local_research_wt/research/local_2026-12-14/phase4/lit/
LIT_DIFFUSION_RL.md:139`; not re-read).

**Function-space optimum of one round [PROVEN].** Assume constant m⁺ = m⁻ = m, no clamp, unlimited capacity.
Set the pointwise derivative of E[ℓ | x_t] in v to 0:
  Cβ(t/m)(v − v_old) − (t/m)E[a·h | x_t] + λ(v − v_ref) = 0
  ⇒ v* = [Cβ(t/m)·v_old + λ·v_ref + (t/m)·E[a·h | x_t]] / (Cβ(t/m) + λ).
For λ = 0: v* = v_old + E[a·h | x_t]/(Cβ) = v_old + (2/β)·E[(w − ½)·h | x_t].
With per-sample normalisers, weight each sample by ρ_i = t/m_i in the conditional expectations
(Ẽ[·] = E[ρ·]/E[ρ]); with m⁺ ≠ m⁻ the two branches get different weights [PROVEN].

**Relation to the paper [STANDARD + PROVEN mapping].** DiffusionNFT (Zheng et al. 2025, arXiv:2509.16117) defines:
- v⁺ = (1−β)v_old + βv_θ and v⁻ = (1+β)v_old − βv_θ;
- the loss E[r‖v⁺ − v‖² + (1−r)‖v⁻ − v‖²];
- Thm 3.2: v_θ* = v_old + (2/β)Δ, with Thm 3.1: Δ = α(x_t)[v⁺ − v_old], α = (π⁺_t/π^old_t)·E_old r.

I checked these statements in the local copy `TemporalDiffusionNFT/third_party/DiffusionNFT/paper.txt:113-152`.
Since π⁺_t/π^old_t = E[r | x_t]/E r and v⁺(x_t) = E[r·u | x_t]/E[r | x_t], we get α(v⁺ − v_old) =
E[r·(u − v_old) | x_t] = E[r·h | x_t]. With r = w and b = 0 (the paper's exact-model assumption), E[w·h | x_t] =
E[(w − ½)·h | x_t]. So the implemented loss with constant normalisers and λ = 0 has exactly the paper's optimum.
The paper's r = ½ + ½·clip(r_norm/Z_c, −1, 1) (paper.txt:176, 199-200) is the code's w with Z_c = C·popSD.

**Guidance form [PROVEN, linear path x_t = (1−t)x0 + tε, v_old exact].**
- Tweedie: E[ε | x_t = x] = −t·∇ₓ log p_t(x) [STANDARD: Efron 2011]. So E[u | x] = (−t∇log p_t(x) − x)/(1−t).
- Tilting by r multiplies p_t by α(x) = E[r | x_t = x] (up to a constant). Hence v⁺ − v_old = −(t/(1−t))·∇ₓ log α.
- Therefore Δ = α(v⁺ − v_old) = −(t/(1−t))·∇ₓα(x), and with r = w, ∇α = ∇E[a | x_t]/(2C).
- The round optimum is v* = v_old − (t/((1−t)·β·C))·∇ₓE[a | x_t = x]. This is reward guidance on the velocity, with the
  group advantage as the "classifier". It agrees with Prop. 3 of the unified path-space view (Xu et al., arXiv
  2608.14430), as transcribed in `LIT_DIFFUSION_RL.md:168` (not re-read).

**DDPO in the same language [PROVEN, reparameterisation].** x_{k+1} = μ_θ + σ_kξ, and
∇_θE[V_{k+1}(x_{k+1})] = E[V·∇log π] = E[∇ₓV_{k+1}·∇_θμ_θ] [STANDARD: score-function = pathwise identity, Gaussian
case], with ∇_θμ_θ = −c_k|dt|·∇_θv_θ. So DDPO's expected direction also moves v along −∇ₓV, with weight c_k|dt|, on
SDE state marginals.
- Both expected directions are value-gradient directions. They differ in time weight (NFT t/(1−t) with bounded
  per-element coefficient 2t/m; DDPO c_k|dt| on V_{k+1}), in state distribution and in estimator noise (§4).
  [PROVEN at this level; the efficiency consequences are HYPOTHESIS]

**What NFT converges to.**
- Under the paper's idealisation (exact minimisation each round, exact v_old), each round moves to v_old + (2/β)Δ.
- The paper states that "with appropriate guidance strength, policy improvement can be guaranteed", e.g. β = α(x_t)
  gives v* = v⁺ (paper.txt:141) [STANDARD, as stated there].
- As implemented, each round is **one** AdamW step (not the minimiser), the old policy is an EMA that lags by
  ≈ d/(1−d) steps, and b ≠ 0. The expected update vanishes where E[(t/m)·a·h | x_t] + reference term = 0 on the
  visited states, i.e. when no reward-correlated regression residual is left [PROVEN, definitional].
- Whether the iteration converges, and to which distribution, is not established [NEGATIVE: no proof here].
- NFT is not constructed as an unbiased gradient of E[R]. Its direction is a weighted regression toward a reward-tilted
  velocity [PROVEN].

---

## 4. (c) Sources of gradient variance

Shared:
- Reward noise and the group SD. σ/s0 has CV 0.756 at G = 4 (Gaussian); ρ²(a) ≤ 3/4
  (`../estimators/ESTIMATORS.md` §0.3) [PROVEN there].
- G = 4 samples per update and one prompt per update.
- Subsampling J = 4 of K = 50 steps. The without-replacement variance factor of the step average is
  (K−J)/(J(K−1)) = 0.235 times the across-step variance [PROVEN: SRSWOR].

DDPO-specific:
1. **Score noise.** The record's signal coefficient is A·w_k·ξ_e with ξ i.i.d. N(0,1). The noise term is the
   projection of white noise onto ∇_θv_θ. The signal is Cov(A, ξ_k), the part of the reward explained by the noise
   injected at step k [PROVEN form]. With K = 50 noise injections plus the initial noise, each step explains only a
   fraction of the reward variance [HYPOTHESIS: additive-contribution model].
2. **Uneven step weights.** w_k² = 2κ_k ranges 8e-4 to 3.1. The last 5 steps (t ≤ 0.1) carry 62.4 % of Σw_k², and a
   4-draw contains one of them with probability 0.353 [REAL-DATA §E, constants of the grid]. This predicts heavy
   tails in the per-update norm [HYPOTHESIS]. On real logs, DDPO/NFT p90/p50 of gn is 1.19 [0.95, 1.42] and sd(log10 gn)
   0.93 [0.76, 1.09]. So **no clear heavier tail is visible in total norms** [NEGATIVE for that prediction, REAL-DATA].
3. **Noise level.** For t < 1, w_k = (1 + a²/2)·√|dt|·√((1−t)/t)/a ∝ (1 + a²/2)/a, which grows as a → 0
   (ODE limit) [PROVEN].
4. **Pass 2 reuses pass 1's samples.** It adds an optimizer step but no new information, so the two steps' noise is
   correlated [PROVEN structure].

NFT-specific:
1. **Forward noise.** h = u − v_old contains the irreducible Var(u | x_t) > 0 (x0 is not determined by x_t for
   t > 0). The signal is only Cov(a, u | x_t) (+ b-term) [PROVEN].
2. **Timestep weight.** t/m is bounded, t ∈ [0.02, 1], emphasising high noise. NFT's estimator has no
   low-noise blow-up [PROVEN; consistent with the "scale-bounded" remark of Xu et al. as transcribed in
   `LIT_DIFFUSION_RL.md:170`].
3. **Adaptive normaliser.** 1/m (detached, per sample) randomly reweights samples and makes the step scale-free
   [PROVEN].
4. **Rollout randomness.** It is only the initial noise: x0 is the deterministic ODE map (`generator.py:60-69`).
   All within-group reward spread is initial-noise spread [Code].

Real data:
- NFT per-group squared-norm SNR ‖E X‖²/(E‖X‖² − ‖E X‖²) is 0.005 (A3 checkpoint) to 0.079 (A6 checkpoint) on the
  confirmation set (`real_gradient_d1_2026-12-14/D1X_RESULTS.md:25, 93, 103`) [REAL-DATA, quoted]. Single-update
  gradients are therefore noise-dominated.
- There is no DDPO SNR measurement in the project [NEGATIVE].
- Gradient norms, updates 1-160, one run per trajectory after removing forks/reruns (§A of REAL_CHECK):
  NFT A3 (lr 1e-5) / DDPO = 17.2 [15.2, 19.5] (all DDPO lrs pooled); by DDPO lr: 19.7 (1e-5), 19.9 (1e-4),
  14.5 (3e-4), 14.2 (6e-4). Matched formal pairs (same seed, lane and lr 1e-5): 21.7, 20.4, 20.8 [REAL-DATA].
- The norms sit 100–3000× below the clip threshold 1.0 (max 0.075 NFT, 0.0056 DDPO over 1-160), so the clip never
  acts in these windows [REAL-DATA].
- Why the DDPO gradient is ≈ 20× smaller: the per-element coefficients differ by only a few × (§2.4).
  A plausible cause is that white noise ξ projects weakly onto the smooth directions of ∇_θv_θ, while the residual h
  is structured [HYPOTHESIS, untested].

---

## 5. (d) Effective update magnitude under AdamW, and what to match instead of lr

Optimiser: `torch.optim.AdamW(lora_params, lr=η, weight_decay=0.01)` (`train.py:421`); torch defaults β1 = 0.9,
β2 = 0.999, ε = 1e-8. Per coordinate: m_n = β1·m_{n−1} + (1−β1)g_n, v_n = β2·v_{n−1} + (1−β2)g_n², bias-corrected
m̂ = m/(1−β1ⁿ), v̂ = v/(1−β2ⁿ), θ ← θ(1 − ηλ_wd) − η·m̂/(√v̂ + ε) [STANDARD: Kingma & Ba 2015; Loshchilov & Hutter 2019].
Let u_n = m̂/(√v̂ + ε) be the normalised step.

**5.1 Step 1 [PROVEN].** m̂₁ = g₁ and v̂₁ = g₁², so u₁ = g₁/(|g₁| + ε) ≈ sign(g₁). Every coordinate with |g| ≫ ε moves
by ≈ η, whatever the method or gradient scale. A coordinate with |g| ≈ ε moves ≈ η/2, so ε already trims step 1 for
small-gradient coordinates (5.2). (Only LoRA-B gets gradient at step 1 because B = 0;
`../estimators/STABILITY.md` §5 measured 41 % of coordinates moving by exactly η.)

**5.2 Scale invariance and the ε regime [PROVEN; REAL-DATA input].**
- u(c·g; ε) = u(g; ε/c) (`../estimators/ESTIMATORS.md` §6.2), for c constant over the whole Adam history. A constant
  gradient scale cancels except through ε; a factor that changes from step to step does not cancel.
  The damping factor is √v̂/(√v̂ + ε) ≈ 1 − ε/r_g, where r_g is the per-coordinate RMS gradient.
- Real per-coordinate RMS (geo-mean run-median gn/√5,505,024): NFT A3 2.8e-6 = 277ε (≈ 0.4 % damping); DDPO
  1.4e-7 – 2.0e-7 = 14–20ε (≈ 5–7 %, more on small-gradient coordinates) [REAL-DATA §A/§G]. r_g here is the RMS
  across coordinates; by Jensen the coordinate-average of ε/r_g is larger, so 5–7 % is a **lower bound**.
- So DDPO's effective lr is a few % below nominal, unevenly across coordinates.

**5.3 Steady state: SNR sets the step, not the gradient size [PROVEN in the model; "≈" HYPOTHESIS-level].**
Model one coordinate as g_n = μ + σζ_n, ζ i.i.d. with mean 0 and variance 1, with (μ, σ) constant over the run and ε
negligible. Treat √v̂ ≈ √(μ² + σ²) as constant.
- At n = 160–320, 1 − β2ⁿ is only 0.15–0.27. So the bias correction is not ≈ 1, and v̂ averages roughly all n past
  steps (not ≈ 1000). The result still holds because the bias-corrected v̂ is unbiased for E g² under stationarity.
- Assumptions that are only approximate here:
  - constant (μ, σ) fails early, because LoRA-A's gradient grows from 0 together with B;
  - neglecting ε is off by ≈ 5–7 % for DDPO (5.2).
- The independent check's Monte Carlo (i.i.d. Gaussian g) matched the formulas below within 2 % at n = 320 and 3000,
  and +5 % at n = 160 under pure noise (early bias-corrected steps). See `INDEPENDENT_CHECK.md`.
- E m = μ and Var m = σ²(1−β1)/(1+β1). So E[u²] ≈ (μ² + σ²(1−β1)/(1+β1))/(μ² + σ²).
- Hence RMS(u) ∈ [√((1−β1)/(1+β1)), 1] = [0.229, 1]: 0.229 for pure noise, 1 for pure signal.
- E[u] = μ/√(μ² + σ²) = sign(μ)·√(SNR/(1+SNR)) with SNR = μ²/σ².
- After n steps, Σ_i m_i ≈ Σ_i g_i (each g has total EMA weight 1). Displacement² ≈ η²[n²·SNR + n]/(1 + SNR).
- Noise regime (n·SNR ≪ 1): RMS displacement ≈ η√n, **independent of gradient scale and gradient quality**.
- Drift regime (n·SNR ≫ 1): ≈ η·n·√(SNR/(1+SNR)).

This matches the two regimes in `../estimators/STABILITY.md` §5. That analysis also found that velocity deviation
grows faster than either regime predicts (excess ∝ t³), so the map from displacement to function change is
nonlinear [REAL-DATA there].

**5.4 What differs between the arms at equal η.**
- (i) **Steps per update** [Code; coherence HYPOTHESIS]. NFT 1, DDPO 2, both on the same batch. Over 160 updates:
  160 vs 320 AdamW steps. Pass 2's gradient is the pass-1 estimator re-evaluated at θ₁, so its noise is positively
  correlated with pass 1's. Long-run per-update displacement is then between √2× and 2× one step: √(2(1+ρ)) in the
  noise regime for step-noise correlation ρ (the independent check simulated 1.40 / 1.68 / 1.95 at ρ = 0 / 0.5 / 1),
  and 2× in the drift regime. Over a single update the two steps share 90 % of m, so the move is ≈ 2 steps.
  The AdamW state is shared across the two passes. So DDPO's momentum and bias-correction horizons span half as many
  updates as NFT's, and weight decay (η·0.01 per step, negligible) is applied twice per update.
- (ii) **SNR** [NEGATIVE for DDPO; REAL-DATA for NFT]. The drift/noise split depends on it. NFT per-group SNR is
  0.005–0.079; DDPO's is unknown.
- (iii) **ε damping** [REAL-DATA]. DDPO ≥ ≈ 5–7 % (lower bound), NFT ≈ 0.4 % (5.2).
- (iv) **Internal brakes act mostly on direction and only weakly on step length under Adam** [PROVEN qualitatively;
  corrected after the independent check].
  - The PPO clip zeroes some records. Adam divides by the running √v̂ (an average over past steps), not by the current
    gradient. So clipping shortens the step roughly in proportion to the clipped share of the momentum: weak, but not
    zero.
  - A transient update whose gradient is scaled by (1 − f) gives |u| ≈ 1 − 0.1·f (simulated 0.95 at f = 0.5,
    0.90 at f = 1).
  - Sustained reductions shrink the mean step more (simulated at SNR 1: −5 % for a 50 % cut, −22 % for a 90 % cut).
  - With g = 0, m decays ×0.9 per step while the bias-corrected √v̂ decays only ≈ ×0.994–0.998 (n = 100–320).
  - NFT's proximal term C·β·(t/m)·δ enters the gradient direction. Its weight relative to the signal is what Adam
    preserves.
  - A sustained gradient-norm clip is also normalised away (`../estimators/STABILITY.md` §5).
- (v) **Old-policy lag** [PROVEN under a steady drift of one step per update]. NFT's EMA lag
  L = d·δ_step/(1−d), the fixed point of ℓ = d(ℓ + δ) with old ← d·old + (1−d)·θ (`generator.py:95`): 0.19 steps at
  update 160 (d = 0.16), 1 step from update 500 on (d = 0.5). For uncorrelated random steps the RMS lag would instead
  be d/√(1−d²) (0.16 and 0.58 at the same d). DDPO has no lag at pass 1.

**Therefore** [PROVEN in the model]:
- Equal η gives (nearly) equal step-1 displacement for coordinates with |g| ≫ ε, and nothing else.
- The 17–20× gradient-norm gap is irrelevant to the step length except through ε.
- The NFT grid (1e-5 … 1e-4) and the DDPO grid (1e-4 … 6e-4) differ because of (i)–(v), not because of gradient scale.
- The 30-s finding that DDPO at 1e-5 does not move cannot be translated into an "equivalent NFT lr" by any scale
  argument.

**5.5 What to match instead [PROVEN comparability of units; the choice of target is a design decision].**
1. **Common functional deviation D_probe(θ).** avg over a fixed probe set {(x0, t, ε)} of avg_e(v_θ − v_ref)²,
   evaluated identically for both arms' adapters at the milestones. It is in the same units for both, because both
   arms change the same velocity network at the same LoRA sites.
2. **Common path KL on fixed SDE probe trajectories.** KL_probe(θ) = Σ_k κ_k·avg_e(v_θ − v_ref)²(x_k), i.e. DDPO's
   own metric extended to NFT adapters.
3. **Parameter displacement.** ‖θ_n − θ_0‖/√P and per-update ‖θ_{n+1} − θ_n‖/√P. Same parametrisation, so directly
   comparable; θ_0 is fixed by the LoRA init seed (`generator.py:21`). Milestones 80/160 store θ.

Not to be matched or compared raw: η; gradient norm; each arm's own deviation metric or thresholds (different units
and states, §6).

**5.6 How to calibrate lr per method.**
- **Primary (tuning-budget fairness).** Each method gets its own pre-registered grid of 3 lrs: NFT 1e-5 / 4e-5 / 1e-4,
  DDPO 1e-4 / 3e-4 / 6e-4. Same seed, same 160 updates, same selection rule (`FAIR_COMPARISON_SPEC.md` §4).
- **Secondary (matched strength, no extra training).** From the screening runs' milestones, compute D_probe and
  ‖θ − θ0‖ for every lr. Report the reward at matched D_probe by interpolating in log η between adjacent grid points
  (reward-vs-deviation frontier). Under 5.3, displacement is ∝ η to first order, so log-log interpolation is a
  first-order approximation. The observed nonlinearity (5.3) means only bracketed (not extrapolated) values may be
  reported [HYPOTHESIS-level accuracy].
- **Optional tertiary (needs GPU, pre-declare before any result).** One extra run per method at
  η* = exp(log-interpolated η that reaches a pre-declared D_probe target at update 160). Example target: the geometric
  mean of the two methods' D_probe at their selected lr.

---

## 6. (e) The reference constraint in each method, in comparable units

| | NFT (A3) | DDPO (A1) |
|---|---|---|
| penalised quantity | λ·avg_e(v_θ − v_ref)² at forward-noised states, t uniform on the grid (`objective.py:35-36`) | β_KL·avg_e(μ_θ − μ_ref)²/(2σ_k²) = β_KL·κ_k·avg_e(v_θ − v_ref)² at SDE states (`ddpo.py:141-142`) |
| coefficient on velocity MSE | 1e-4 at every t | 0.04·κ_k: mean 4.43e-3, median 1.22e-3, range 1.6e-5 (t = 1) to 0.062 (t = 0.02); 62.4 % of Σκ_k in t ≤ 0.1 |
| ratio DDPO/NFT, grid average | — | 44.3× (different state distributions) |
| relative to the arm's own policy term | λ/(C·β·t/m) ≈ 2.8e-5 at mean t (m ≈ 0.71 from the logged loss under a Gaussian-residual approximation, §G) | no quadratic proximal term to compare with; per element the KL gradient is 2β_KL·κ_k·Δv vs a signal coefficient A·w_k·ξ |
| per-update trust region | implicit: C·β·(t/m)·δ² toward the EMA old policy (≈ 3.6 per element at mean t) | PPO clip ε = 1e-4 on the per-element **mean** log-ratio = N·ε joint nats: 1.6 at 10 s, 4.8 at 30 s; first-pass guard ε/2 |
| anchor | v_ref = initial LoRA, B = 0 (`generator.py:27`) | same state; means cached per update (`ddpo.py:89-91`) |

All rows [PROVEN] from §2, numbers [REAL-DATA] §E/§G, except "≈ 2.8e-5" and "≈ 3.6", which are [HYPOTHESIS]-level
estimates.

- **Equal coefficients would require** [PROVEN arithmetic, uniform weighting over steps]: DDPO β_KL = 1e-4/κ̄ = 9.0e-4
  instead of 0.04, or NFT λ = 4.4e-3 instead of 1e-4. Do **not** do this in the comparison. These are method-intrinsic
  defaults and the state distributions differ anyway. Report them as they are (`FAIR_COMPARISON_SPEC.md` §2).
- **Is NFT's reference term active?** In the screen_H runs (lr 1e-5, 40 updates), λ ∈ {0, 1e-4, 1e-3, 1e-2} gives the
  same deviation (1.49e-4 – 1.66e-4 over updates 21-40, all at the numerical floor) [REAL-DATA, weak: no movement to
  constrain yet]. NFT's per-round anchor is effectively the EMA old policy, not the reference [HYPOTHESIS].
- **Is DDPO's KL active?** Its coefficient is 44× larger on average and concentrated at low noise. Per element the
  KL-to-signal gradient ratio is β_KL·c_k·√|dt|·|Δv|/(|A|·s_k·|ξ|): ≈ 0.01·|Δv|/|A| at t = 0.5, larger at small t.
  Summed over N elements, the coherent KL term can outgrow the incoherent signal noise by up to √N
  [HYPOTHESIS: untested].
- **Threshold units** [PROVEN arithmetic; applicability HYPOTHESIS]. If the per-step deviation D_k were flat in k,
  KL ≈ κ̄·D with κ̄ = 0.111. The A1 thresholds in `train/screen_rules.py` / the 10-s abort then correspond to
  velocity-MSE D of:
  - abort 0.05 → 0.45;
  - UNSTABLE 0.02 → 0.18;
  - NOT_MOVING 2e-4 → 1.8e-3.

  A3 uses 0.05 / 0.02 on D directly, so A1's abort and UNSTABLE limits are ≈ 9× looser.
- **The uniform-step conversion is doubtful** [HYPOTHESIS]. The logged DDPO KL at lr 1e-5 (≤ 1.7e-4, "not moving")
  would mean D ≈ 1.5e-3, which is 10× NFT's measured D floor (1.45e-4) on the same network. So either DDPO's
  numerical floor is larger, or its deviation is concentrated where κ_k is large. Only a common probe (5.5) settles
  this.

### 6.1 Reference constraint (directive Study 6): two different quantities, and when one converts to the other

The two logged "reference" numbers are **different quantities**:
- DDPO: transition KL to the reference, KL_DDPO = mean over records (i, k) of KL(π_θ(·|x_k) ‖ π_ref(·|x_k)) per
  element (`ddpo.py:141`, logged `ddpo.py:166`).
- NFT: reference velocity MSE, D_NFT = mean over (i, j) of avg_e(v_θ − v_ref)²(x_t) (`objective.py:35`, logged
  `train.py:704, 720`).

In the 10-s study, `train/train10.py:165-171` writes KL_DDPO into the field `reference_deviation` for A1. The **same
column name, and the same abort threshold 0.05, therefore mean different things for A1 and A3** [Code].

**Exact per-record relation [PROVEN, no assumption beyond the code].** Both Gaussians share the variance σ_k² and are
evaluated at the same state x_k, and μ_θ − μ_ref = c_k·dt·(v_θ − v_ref). Hence, per record,
  KL_record = κ_k · avg_e(v_θ − v_ref)²(x_k),  κ_k = c_k²|dt|/(2s_k²),
which is an exact rescaling, not a small-step approximation (the KL of two equal-variance Gaussians is exactly the
squared mean gap over 2σ²). So per record, KL_record/κ_k **is** a velocity MSE: the same functional as D_NFT, evaluated
at that record's state.

**What a conversion between the logged aggregates needs.** Write D_k^SDE for the velocity MSE on SDE states at step k,
and D^fwd for the velocity MSE on forward-noised states. Then:
- KL_DDPO estimates (1/K)Σ_k κ_k·D_k^SDE;
- D_NFT estimates (1/K)Σ_k D_k^fwd (t uniform on the same grid).

Converting one into the other requires **both** of the following assumptions. Neither is verified, so **no valid
conversion exists from the current logs**:
- (A1) **Same state distribution.** D_k^SDE = D_k^fwd. This fails in general: the SDE states of the current policy and
  the forward-noised states of the EMA policy's ODE samples are different distributions, and the velocity gap depends
  on the state.
- (A2) **Flat time profile.** D_k = D for all k. Only then is KL_DDPO = κ̄·D with κ̄ = 0.111. If the deviation sits at
  low noise (large κ_k), KL/κ̄ overstates D; if it sits at high noise, KL/κ̄ understates it. A κ-weighted and a uniform
  average of a profile that is not flat differ by a factor that can lie anywhere in [κ_min/κ̄, κ_max/κ̄] =
  [0.0037, 14.0] [PROVEN bound, REAL-DATA constants].

The real logs give one hint against (A1)+(A2) together (§6, last bullet): applied to the DDPO KL floor, KL/κ̄ is 10×
the NFT floor on the same network [HYPOTHESIS].

**What to do instead** (spec §2, §5):
1. Log the step index k and κ_k (or KL_record/κ_k) per DDPO record. This gives an exact velocity MSE on SDE states with
   no assumption.
2. Evaluate the **same** probe functional for both arms' adapters: D_probe on fixed forward-noised probes, and
   KL_probe = Σ_k κ_k·D_k on fixed SDE probe trajectories.
3. Do not compare raw KL_DDPO with raw D_NFT, or the A1 and A3 thresholds, as if they were in the same units.

---

## 7. (f) Compute per update

Per update, G = 4 samples, J = 4 timesteps, guidance 1 so one decoder branch [Code]:

| item | NFT | DDPO | source |
|---|---|---|---|
| rollout | 4 × 50 = 200 fwd (no grad), stock ODE, from the EMA LoRA | 4 × 50 = 200 fwd (no grad), Flow-SDE + log-probs, 51 states kept per sample (CPU) | `train.py:628-642`; `generator.py:60-69`; `policy.py:376-425` |
| VAE decode + reward | 4 | 4 | `train.py:639` |
| training forwards | 16 × 3 = 48 (old, ref no-grad; current with grad) | 16 ref (no grad) + 16 old recompute (grad mode, no backward) + 2 × 16 current = 64 | `train.py:695-698`; `ddpo.py:89-91, 95-107, 117` |
| training backwards | 16 | 32 | `train.py:703`; `ddpo.py:145` |
| AdamW steps / clips | 1 / 1 | 2 / 2 | `train.py:708-710`; `ddpo.py:155-158` |
| LoRA state swaps (`use_state` = capture + 2 assigns of all LoRA tensors) | 2 per sample-timestep + 1 per rollout = 36 | 1 per update (reference cache) | `generator.py:40-47`; `train.py:696-697`; `ddpo.py:89` |
| fwd-equivalents if bwd = 2 fwd | 200 + 48 + 32 = 280 | 200 + 64 + 64 = 328 → **1.171×** (training part 1.6×) | arithmetic, REAL-DATA §E |
| trainer work counters | logged (`denoiser_forward_evals`, …) | **None** (`train.py:272-283`) | Code |
| inference (evaluation) | 50 NFE stock ODE, guidance 1, LoRA r8 | identical | `code/gen10.py:228, 250`; `generator.py:60-69` |

**Measured on the same GPU type** (30-s, old RM; update 1 dropped; forks and same-seed reruns de-duplicated)
[REAL-DATA, §B]. lane0 = RTX 5090, lanes 1–2 = RTX 5070 Ti (`TemporalDiffusionNFT/docs/report_parts/
COMMON_RULES.md:32`). Runs whose names carry no lane are excluded from these ratios.

| | RTX 5090 | RTX 5070 Ti |
|---|---|---|
| NFT A3 s/update (26 runs) | 9.84 | 15.84 |
| DDPO A1 s/update (3 runs) | 11.49 | 17.47 |
| **DDPO/NFT seconds** [95 % CI] | **1.168 [1.150, 1.198]** | **1.103 [1.096, 1.109]** |
| matched formal triplet (same seed / lane / campaign) | 1.197 (s42) | 1.093 (s43), 1.105 (s44) |
| DDPO − NFT | 1.66 s | 1.63 s |
| DDPO/NFT peak VRAM | 0.9975 | 0.9999 (8.62–8.66 GiB both) |
| training-loop minutes per 640 rollouts (160 updates) | NFT 26.2, DDPO 30.6 | NFT 42.2, DDPO 46.6 |
| NFT rollouts in DDPO's time for 640 | 748 | 706 |

- **Fwd-equivalent model** [REAL-DATA consistency]. It predicts 1.17. This matches the 5090 (1.168). On the
  5070 Ti, rollouts take a larger share of time (NFT training share at t = 4: 0.22 vs 0.27 on the 5090, from the
  t-scan), so the DDPO overhead is relatively smaller. **The DDPO/NFT cost ratio depends on the GPU type**, so the
  comparison must fix it.
- **Pass-level split** [NEGATIVE]. DDPO's absolute extra (≈ 1.65 s) is the same on two GPUs whose NFT costs differ
  1.61×. Fitting per-pass forward/backward costs from the NFT t-scan gives B/F = 2.56 on one GPU and 0.82 on the
  other: the split is not identified. CPU-side work (trajectory handling, NFT's 36 LoRA swaps) probably matters
  [HYPOTHESIS].
- **G-scan** [REAL-DATA]. Time per update is ∝ G (G2/G4 0.546, G8/G4 2.01, G16/G4 4.01).
- **10-s transfer** [HYPOTHESIS]. Nothing here was measured at 10 s. Fixed per-update costs (Python, LoRA swaps,
  reward model) do not shrink with frame count, while the DiT passes do, so the 10-s ratio may move either way. The
  10-s runs log per-phase timers (`time_rollout`, `time_reward`, `time_credit`, `time_forward_backward`,
  `time_optimizer`, `train.py:254-269, 725`); the spec requires reporting them.

**Equal rollout counts ≠ equal compute** [PROVEN from the table; REAL-DATA magnitude]. At 640 rollouts DDPO costs
10–17 % more GPU time (30 s), twice the backward passes and twice the AdamW steps.

---

## 8. (g) Sample efficiency: "same sample budget" vs "same compute"

- **Same sample budget** = the same number of RM-scored rollouts, `generated_samples` = G × updates (`train.py:643`).
  The screen uses 160 updates = 640 rollouts; the extension uses 640 updates = 2560.
  - Equalised: RM calls, prompt exposures (same schedule and seed), per-sample training timesteps (4), and even the
    initial noise seeds and timestep indices (`train.py:629, 669-673`).
  - The initial-noise identity depends on ACE-Step drawing x_T from the same `prepare_noise(seed)` in both code paths
    (`policy.py:395`). I could not check the stock path locally (ACE-Step source not present) [HYPOTHESIS].
- **Not equalised by a sample budget** [PROVEN / REAL-DATA]:
  - GPU time (+10–17 % for DDPO at 30 s);
  - backward passes (2×) and AdamW steps (2×);
  - the sampler that produced the scored audio (SDE a = 0.7 for DDPO, ODE for NFT; the evaluation is ODE for both);
  - the information extracted per sample (one regression target per (sample, t) for NFT; one score term per
    transition for DDPO).
- **Same compute** = the same GPU-seconds (same GPU type). In DDPO's time for 640 rollouts, NFT would process
  706–748 (30 s). So reward-vs-rollouts and reward-vs-GPU-seconds can order the arms differently, and both curves must
  be reported [PROVEN: different x-axes].
- The DiffusionNFT paper reports 3–25× wall-clock efficiency over FlowGRPO on image rewards (paper.txt:330)
  [STANDARD: their claim, image domain, different implementation]. Nothing in this project tests it for music.
- **Context only, not a ranking: the seed-46 fairness panel** (`rm_robustness_2026-12-14/ddpo_s46/DDPO_S46_RESULTS.md`
  §3, quoted, not recomputed; 30 s, old RM, one training seed, 24 development prompts, RTX 5070 Ti).
  - Setup: DDPO A1 at lr 3e-4 vs NFT A3 at lr 1e-5, both 640 updates × G = 4 = 2560 rollouts.
  - Reported A1 − A3: PQ +0.22 [+0.06, +0.40] and MuQ text similarity −0.038 [−0.072, −0.006]. Diversity A1 vs A0
    was −0.055 (p 0.046).
  - Equal rollouts, not equal compute (§7). The two lrs come from different screens; DDPO's lr was tuned on seed 42
    only. Single seed and automatic metrics only.
  - It illustrates why the 10-s spec fixes compute reporting, per-method lr screens and a pre-registered rule. It says
    nothing about which method is better.

---

## 9. Negative results and open gaps

- [NEGATIVE] No DDPO KL, clip-fraction or ratio-outside columns in `trainlog_noids.csv`. DDPO deviation growth vs lr,
  and screen_rules' A1 branch, cannot be checked on real data. The DDPO mean loss rises with lr (mean/0.04:
  5e-5 – 7e-5 at 1e-5, 9.8e-5 at 1e-4, 1.9e-4 – 2.5e-4 at 3e-4, 5.4e-4 at 6e-4). It is not the KL: the PPO term is
  mixed in, so it is at best a lower-bound proxy [HYPOTHESIS].
- [NEGATIVE] No DDPO gradient-SNR measurement exists; the Adam drift/noise split for DDPO is unknown.
- [NEGATIVE] The heavy-tail prediction from DDPO's uneven step weights is not visible in total gradient norms (§4).
- [NEGATIVE] The per-pass forward/backward cost split is not identified from the logs (§7).
- [NEGATIVE] No proof that the NFT iteration as implemented (one step per round, EMA old, b ≠ 0) converges, or to
  what (§3.3).
- [HYPOTHESIS] The J_SDE vs J_ODE gap for 50 Euler–Maruyama steps at a = 0.7; the coherence of DDPO's two passes;
  the 10-s compute ratio; whether DDPO's KL is active.
- Not claimed anywhere: that either method is better.

## References

- Black, K. et al. (2023). Training diffusion models with reinforcement learning (DDPO). arXiv:2305.13301.
- Efron, B. (2011). Tweedie's formula and selection bias. JASA 106, 1602-1614.
- Kingma, D. P. & Ba, J. (2015). Adam: A method for stochastic optimization. ICLR.
- Liu, J. et al. (2025). Flow-GRPO: Training flow matching models via online RL. arXiv:2505.05470.
- Liu, Z. et al. (2025). Understanding R1-Zero-like training: a critical perspective (Dr. GRPO). arXiv:2503.20783.
- Loshchilov, I. & Hutter, F. (2019). Decoupled weight decay regularization (AdamW). ICLR.
- Schulman, J. et al. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
- Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist RL. Machine Learning 8.
- Zheng, K. et al. (2025). DiffusionNFT: Online diffusion reinforcement with forward process. arXiv:2509.16117. Local
  text: `TemporalDiffusionNFT/third_party/DiffusionNFT/paper.txt` (Eq. 3–6, Thm 3.1–3.2 at lines 113-152; reward map
  at 176, 199-200; efficiency claim at 330).
- Third-party results cited only through the project's literature notes (not re-read):
  - DiffusionART, Prop. 1;
  - Xu et al., arXiv 2608.14430, Prop. 3 and the scale-bounded remark.

  Both are in `deepmir_local_research_wt/research/local_2026-12-14/phase4/lit/LIT_DIFFUSION_RL.md:139, 168, 170`.
