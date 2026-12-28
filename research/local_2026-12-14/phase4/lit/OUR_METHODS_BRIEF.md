# Our setting and methods, for novelty comparison

This brief is written so that literature reviewers can judge mathematical equivalence.

## Setting

- Text-to-music latent flow-matching model (ACE-Step), LoRA fine-tuning.
- RL algorithm: DiffusionNFT (Zheng et al., arXiv 2509.16117), negative-aware fine-tuning on the forward process.
- Reward model (RM) gives a **per-second** score vector r_{g,k}, k = 1..30, for a 30-s clip. Each score comes from a centred 5-s pooling window, so neighbouring seconds overlap.
- Per prompt we draw G = 4 samples; a batch holds B prompts.
- Latent: [750 frames, 64 ch]; 25 frames per second.

## NFT loss as implemented

Notation:
- x_t = (1−t)x_0 + tε, velocity target ε − x_0.
- Old policy v_o, current v, reference v_r.

Implicit policies and per-frame losses:
- v⁺ = βv + (1−β)sg(v_o), v⁻ = (1+β)sg(v_o) − βv.
- x^± = x_t − t v^±.
- d^± = sg(max(mean|x^± − x_0|, 1e-5)).
- l^±_frame = mean_ch (x^± − x_0)² / d^±.

L = (1/β)·mean_{samples, frames}[ w·l⁺ + (1−w)·l⁻ ] + c_ref·mean (v − v_r)².

- Standard NFT: w is one scalar per sample, the optimality probability from the clip-level advantage.
- **Ours: w varies over musical time (per frame / per second)**, with the same detached denominators.

## Credits

Base quantities:
- R_g = mean_k r_{g,k}.
- Clip advantage a_g = (R_g − mean_group R)/std_group(R) ("A3", the standard GRPO/NFT credit).
- Mapping w = clamp(0.5 + c/(2·adv_clip), 0, 1).

**A6, "double-centered" temporal credit:** c_{g,k} = a_g + λ·ℓ_{g,k}.
- ℓ is the two-way residual: r_{g,k} − R_g − mean_g'(r_{g',k}) + mean_{g',k'} r, divided by the same group std.
- So ℓ sums to 0 over time within each sample (clip advantage preserved in expectation over time) and sums to 0 over samples at each second (no per-second bias).
- In other words, the interaction term of a two-way ANOVA decomposition of the G×T reward matrix.

Variants studied:
- **λ schedules:** constant; annealed 1 → 0.25 (non-zero floor); annealed to 0.
- **Box-constrained projection:** min Σ q_k (w_k − cand_k)² s.t. 0 ≤ w ≤ 1, Σ q_k w_k = w_global. KKT solution w = clip(cand − τ, 0, 1). It keeps the clip mean bounded.
- **Weighted (mass-aware) double centering** for masks or heterogeneous frame mass.
- **Pooled std:** the denominator is pooled across all B prompts (or a running std) instead of the per-group std.
  - Our theory: group std with G = 4 inflates the effective λ by κ = (G−1)/(G−2) = 1.5, and the local credit becomes Student-t with 3 dof.
  - Pooled std gives κ = ν/(ν−1) with ν = B(G−1).
- **`local_only` tail scaling:** down-weight only the local term in the last seconds, where the RM has a known tail bias.

## Our theoretical claims so far (to check for prior art)

- **K1.** With score-function-type estimators, E[ĝ_λ] = (1−λ)μ₀ + λD.
  - μ₀ is the true gradient of the clip reward; D keeps only the "diagonal" pairs (per-second reward × per-second log-likelihood contribution).
  - λ rescales the step only if the reward–gradient coupling is local in time. Otherwise λ also rotates the direction.
- **K1-c, unidentifiability.** Two environments with identical joint reward distributions can have D = μ₀ versus D = 0. So no reward statistic can select λ.
- **K2.** The one-step optimal λ* = (bc − ad)/(ae − bd) under a quadratic model. It is an ascent solution only if ae − bd > 0. With a proxy RM whose bias is localized, λ* estimated on the proxy is too large.
- **M1.** The minimax-robust λ is non-increasing in the bias bound.
- **R1 / P1.** The normalization theory stated above under "Pooled std".
- **Real-gradient finding (descriptive).** The local credit's tail concentration in reward space (0.50 L2 share in the last 6 s vs 0.17 for a permutation placebo) maps to 0.57 vs 0.28 in LoRA-parameter gradient space. The reward-space → parameter-space amplification (+0.19) is the same for the placebo.

## Phase IV questions (where novelty might be)

1. Reward-space credit balance (orthogonality, double centering) does **not** imply parameter-gradient balance: Δg = K Δw with K the credit-to-gradient map. When do reward-space projections commute with KᵀK?
2. Finer credit may accelerate exploitation of a biased RM.
3. Interaction of stochastic normalization, local credit and shared parameters.
4. Non-identifiability of optimal temporal credit strength from reward statistics.
5. Dual time: musical time k versus diffusion noise level τ. Credit c(i,k,τ) = a_i + λ(τ)ℓ_{i,k}.
6. Robust credit estimators with guaranteed improvement under bounded RM bias.
