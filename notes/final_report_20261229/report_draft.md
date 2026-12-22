# Reward Model Hacking in RL Fine-Tuning of Text-to-Music Diffusion: DDPO vs DiffusionNFT and Multi-Reward Variants on ACE-Step

**DeepMIR Final Project Report — WORKING DRAFT (restructured 2026-12-23, before the P3E test100 unblinding)**

**About this draft.**
- **Language: English** (reasons in `REPORT_PLAN.md`, top).
- **Framing (team decision 12/23).** The report is about *reward model hacking*: how RL fine-tuning exploits the learned reward model M3.
  - The team-spec comparisons (DDPO vs DiffusionNFT; reward variants R0–R3) stay the experimental backbone.
  - The narrative runs diagnosis → RM-side cause → generator/optimizer-side cause → mitigation.
- **What is written.** Every section that does not depend on future data, plus the results whose data are final.
- **Markers.**
  - `[PENDING: item, ETA]` marks a placeholder.
  - Every number has a `<!-- src: FILE:line -->` comment; the aliases are listed below.
  - Evidence labels are copied from the sources and never upgraded.
  - Rules: `REPORT_PLAN.md` §0.
- **Title.** It names the phenomenon (reward model hacking) and the backbone comparisons. It avoids the word "quality" until human (layer-C) results exist, following the reasoning behind candidate title 1. <!-- src: PCC:36 -->

<!--
Source aliases (repository paths, branch codex/expr4-phase3):
CRR  = notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md
FRS  = notes/final_inventory_20261222/FINAL_RESULTS_SUMMARY.md
PCC  = notes/paper_20261222/PAPER_CORE_CONTRIBUTIONS.md
MR   = notes/math_analysis_20261222/MATH_RESULTS.md
XMP  = notes/math_analysis_20261222/XM_EPS_PREREG.md
CPU  = notes/cpu_analysis_20261222/CPU_ANALYSIS_RESULTS.md
DOSE = notes/cpu_analysis_20261222/results/p0a_d100_dose.csv
V1CR = notes/v1c_result_20261222/V1C_TEST100_RESULT.md
V1ER = notes/v1e_result_20261222/V1E_TEST100_RESULT.md
LIT  = notes/literature_20261222/LITERATURE_REVIEW.md
T05  = expr4/phase3/tables/table05_paired_deltas.csv
MVB  = notes/final_inventory_20261222/data/report_latest_20261221T165104Z/tables/master_vs_base.csv
Q4F  = notes/final_inventory_20261222/data/report_latest_20261221T165104Z/tables/q4_factorial.csv
HO   = notes/RESEARCH_HANDOFF_LATEST.md
S4H  = notes/final_inventory_20261222/sections/S4_human_listening.md
W29P = expr4/phase3/docs/W29_PILOT_PREREG.md
P28  = expr4/phase3/reviews/wave28/DEPLOY_RECORD_P28.md
P29  = expr4/phase3/reviews/wave29/DEPLOY_RECORD_P29.md
E28  = expr4/phase3/reviews/wave28/ESTIMATE_28.md
MOV  = notes/cpu_analysis_20261222/results/moves_elsewhere.csv
-->

---

## Abstract  *(status d: write last, after the 12/27 freeze)*

Skeleton. Each sentence states what the evidence allows **today**; the bracketed items have to be filled or cut.

- **Study.** We study reward hacking when ACE-Step 1.5 Base is fine-tuned with LoRA to a learned music-quality reward model, M3, comparing DDPO and DiffusionNFT at the same budget of 800 rollouts. <!-- src: CRR:1089,1131 -->
- **Success criterion.** Success is judged by metrics that do not share a model with the reward: FAD (VGGish) and KL-PaSST. CLAP shares M3's frozen encoder, so it is only partly independent. <!-- src: CRR:85-87 -->
- **(1) Diagnosis: the reward goes up, independent metrics do not.**
  - Original DiffusionNFT on the frozen test set (single seed): CLAP, FAD and KL-PaSST all get significantly worse, and the spectral centroid falls from 2167 Hz to 632 Hz. <!-- src: FRS:56,58; T05:21-24 -->
- **(2) RM-side cause.**
  - M3 prefers mild low-passing on 100 Base clips: +0.13 [+0.10, +0.17] at 6 kHz. All four Audiobox Aesthetics axes penalize the same edit. <!-- src: CPU:21,25; DOSE:7,67,97,127,157 -->
- **(3) Generator / optimizer-side cause.**
  - With DiffusionNFT's official default reference coefficient (1e-4), the reference gradient is at most ≈ .016 % of the policy gradient. <!-- src: FRS:288 -->
  - DDPO barely moves. Its fixed-bank velocity drift is 6.9× [2.5, 19.1] smaller than NFT's (run level). <!-- src: MR:498 -->
  - A post hoc optimizer account is in Appendix F. [PENDING: XM test of the eps-vs-KL account, ≥ 12/25].
- **(4) Mitigation, judged on independent metrics and hack displacement.**
  - Stronger reference terms trade reward gain against FAD damage, but do not reach the GQ criterion on test100 (c_ref = 1: FAD +0.46 [+0.14, +0.73]). <!-- src: T05:34 -->
  - Multi-reward ensembles (team-spec R0/R1/R2) are near-null at 50 updates (NO-EFFECT). <!-- src: CRR:2057 --> [PENDING: P3E u200 test100, 12/23].
  - On ACE-Step v1, the dev-set advantage is not confirmed on test100 (0/6 GQ PASS), and v1 darkens too. <!-- src: V1CR:21-29 -->
- **Human evidence.** No human evidence yet shows that any fine-tuned model sounds better (or worse) than Base. <!-- src: FRS:5 --> [PENDING: listening freeze].

---

## 1. Introduction

**Background.**
- Reinforcement-learning (RL) fine-tuning lets a pretrained diffusion model optimize a learned reward instead of likelihood.
  - DDPO treats the reverse diffusion chain as a multi-step MDP and applies policy gradients [black2023ddpo].
  - DiffusionNFT instead trains on the forward (flow-matching) process with implicit positive and negative velocity targets [zheng2025diffusionnft].
  - Related methods include DPOK [fan2023dpok] and Flow-GRPO [liu2025flowgrpo].
- **The risk: reward overoptimization.**
  - A learned reward is only a proxy. Optimizing it hard can raise the proxy while the true objective stalls or falls [gao2023scaling; skalse2022defining; pan2022effects; manheim2018goodhart].
  - In audio this is well documented for learned speech-quality metrics: optimized systems score higher while listeners hear no improvement, or a degradation [deoliveira2024pesqetarian; klement2026mosmaxxing; ochiai2026predictedmos].
  - In music, optimizing an aesthetics predictor overfits: predicted win rate 85.2 % against a human win rate of 60.2 % [bai2025dragon]. <!-- src: LIT:117 -->
  - RL toward Audiobox Aesthetics collapses diversity [jonason2025smart].
  - The closest prior work fine-tunes ACE-Step v1 with DiffusionNFT against a rubric of several evaluators and reports simultaneous gains [wang2026rubric]. <!-- src: LIT:120 -->

**This project.**
- **Research question.** Can a text-to-music diffusion model be aligned to a learned music-preference reward with RL without exploiting the reward model? If it does exploit it, how, why, and what limits the exploitation?
- **Backbone: the team's formal specification.** ACE-Step 1.5 Base [gong2026acestep15], LoRA adapters, the team reward model M3, 800 rollouts per run, instrumental, 10 s. <!-- src: CRR:1089,1131 -->
  - **Comparison 1:** DDPO vs DiffusionNFT (§5.1; mechanism in §7).
  - **Comparison 2:** reward variants R0 (M3 only) vs R1 (mean with Audiobox) vs R2 (min); R3 (Audiobox only) is a control (§8.2).
- **Extensions that serve the reward-model-hacking question:**
  - offline interventions on the reward model (§6);
  - a reference-strength dose study and an LR × reference factorial (§8.1);
  - a second and third generator (ACE-Step v1 [gong2025acestep]; ACE-Step 1.5 SFT) (§7.6);
  - a mathematical analysis of why the two algorithms move so differently (§7, Appendix F).

**Reporting convention.** Throughout the report we separate four statements and never let one stand in for another (§4.5):
- *the reward went up*;
- *independent automatic metrics improved or stayed within non-inferiority bounds* (layers A / B);
- *listeners preferred it* (layer C).

**Contributions, in storyline order.** Evidence level in brackets; data level where it matters.
1. **Diagnosis: a documented case of reward model hacking** [CONFIRMED on test100 for one seed; D100 for three seeds] (§5).
   - Original DiffusionNFT raises M3 or collapses, depending on the seed.
   - On every dev evaluation it degrades all three independent metrics.
   - The audio becomes darker, louder, more compressed and less diverse.
2. **RM-side cause** [CONFIRMED, offline interventions] (§6). M3 rewards mild low-passing that every Audiobox axis penalizes.
3. **Generator / optimizer-side cause** (§7):
   - theorems on the implemented losses [theorem + log checks];
   - a measured DDPO–NFT drift gap with an uncertainty interval;
   - a refuted isotropic-KL account;
   - a post hoc AdamW-epsilon account, kept in Appendix F until XM is scored [post hoc; preregistered test pending].
4. **Mitigation is partial at best** (§8).
   - Reference regularization trades movement for damage, without a GQ PASS for 1.5 + NFT [not supported].
   - Multi-reward ensembles are near-null at 50 updates.
   - The v1 dev-set result did not replicate on the frozen test set [not supported].

[PENDING: update the contribution list after P3E test100 (12/23), wave 28 (12/25), XM (≥ 12/25), wave 29 and the listening freeze.]

---

## 2. Related Work

*All claims are from `notes/literature_20261222/LITERATURE_REVIEW.md` (122 verified sources). Bracket keys are from `references.bib` in the same folder. 〔full〕 marks claims checked against the full text in the review; others are abstract-level.* <!-- src: LIT:9 -->

### 2.1 RL fine-tuning of diffusion models

The review groups prior methods into five families: <!-- src: LIT:46-52 -->
- policy gradient on the reverse chain [black2023ddpo; fan2023dpok; liu2025flowgrpo];
- differentiable reward backpropagation [clark2024draft; prabhudesai2023alignprop; xu2023imagereward];
- DPO-style preference training [wallace2024diffusiondpo; yang2024d3po];
- forward-process or supervised objectives [zheng2025diffusionnft; deng2024prdp; zhu2026crd; ye2025ddrl];
- stochastic-optimal-control and entropy-regularized formulations [uehara2024entropy; domingoenrich2024adjoint]. Test-time alignment is a separate option [kim2025das].

Two code-level facts matter for this project. <!-- src: LIT:11-13 -->
- **DiffusionNFT's reference term.** The DiffusionNFT paper has no KL or reference term 〔full〕. The official code adds `train.beta * mean‖v_θ − v_ref‖²` with a default of 1e-4 [code_diffusionnft]. Our c_ref = 1e-4 is therefore the official default, and the paper never reports its sensitivity.
- **DDPO's clip range.** The official DDPO configuration uses a ratio clip range of 1e-4 [black2023ddpo; code_ddpo].

Other design studies:
- Flow-GRPO reports that a KL term preserves image quality during long training 〔full〕 [liu2025flowgrpo]. <!-- src: LIT:66 -->
- The likelihood estimator matters more than the form of the policy-gradient loss [choi2026designspace].
- PPO-style clipping fails to stop over-updates when importance ratios are shifted [wang2025grpoguard]. <!-- src: LIT:69-70 -->

### 2.2 Reward overoptimization and hacking

**General.**
- Gao et al. fit gold-reward curves as functions of √KL. They find that a KL penalty acts like early stopping, while warning that the conclusion may depend on hyperparameters 〔full〕 [gao2023scaling]. <!-- src: LIT:83 -->
- Hacking has been characterized formally [skalse2022defining] and as a capability-dependent phase transition [pan2022effects].
- It has also been defined as the breakdown of proxy–true correlation under optimization [laidlaw2025correlated].
- With heavy-tailed reward error, KL regularization cannot prevent high-reward, zero-utility policies [kwa2024catastrophic]. <!-- src: LIT:84-89 -->

**Diffusion and image models.**
- Reward hacking shows up as over-saturation and structural artifacts in text-to-image RL. Combining two rewards only partly helps because each keeps its own bias 〔full〕 [hong2026understanding].
- Mode collapse along a reward model's intrinsic bias directions has also been reported [chen2026d2align].
- Reward gains saturate late in training [yan2026adascope]. <!-- src: LIT:99-103 -->

**Audio and music.**
- **Speech-quality predictors.** They can be raised by small perturbations. Attacking one SSL predictor raises held-out predictors that share the same SSL checkpoint [klement2026mosmaxxing; alavi2026hackable; huang2026attackutmos; asonitis2026limits]. <!-- src: LIT:111-116 -->
  - This is directly relevant here, because our CLAP evaluator shares its encoder with M3 (§5.3).
- **Music.**
  - DRAGON finds that CLAP correlates only weakly with human aesthetic judgments (PLCC 0.194) 〔full〕 [bai2025dragon]. <!-- src: LIT:117 -->
  - SongEval has been shown to use genre as a shortcut [zhang2026genrebias]. <!-- src: LIT:178 -->
- **Gap.** The literature search found no published dose-response of Audiobox Aesthetics, CLAP or music preference RMs to low-pass cutoff, EQ tilt or gain. We present this as a search negative, not proof. <!-- src: LIT:183-186 -->

### 2.3 Ensembles, constraints and regularization

- **Ensembles.**
  - Coste et al. show that a mean ensemble is not conservative, since a single over-estimating member can be exploited. Worst-case (min) and uncertainty-weighted objectives are conservative 〔full〕 [coste2024ensembles].
  - Errors shared by all ensemble members cannot be removed by ensembling [eisenstein2024herding].
  - Correlation between members moves the over-optimization point [moskovitz2023constrained]. <!-- src: LIT:126-130 -->
- **Constraints.** Constrained and primal-dual formulations exist for RLHF and for diffusion alignment [stooke2020pid; khalafi2025constrained]. <!-- src: LIT:145-146 -->
- **Regularization.**
  - Reference resets and moving anchors [rame2024warp; noukhovitch2023elastic].
  - Data regularization, including the TTS diffusion precedent DLPO [chen2024dlpo; ye2025ddrl]. <!-- src: LIT:143-144 -->
- **Gradient-conflict methods** [yu2020pcgrad] motivate the feature-orthogonalized advantage piloted in wave 29 (§11).

### 2.4 Preference- and RL-trained music and audio generation

- **Preference-trained systems.**
  - MusicRL applies RLHF to MusicLM [cideron2024musicrl].
  - Text-to-audio systems use human-feedback RMs or Diffusion-DPO [liao2024baton; majumder2024tango2; hung2024tangoflux].
  - Open music-preference RMs include TuneJury and MuseCritic [kim2026tunejury; zhuang2026musecritic]. M3's head is a TuneJury head (§3.2). <!-- src: LIT:155-159; CRR:835 -->
- **ACE-Step v1** [gong2025acestep] 〔full〕 <!-- src: LIT:160 -->
  - a 3.5B linear DiT on a mel-spectrogram autoencoder with a vocoder;
  - an mT5-base text encoder;
  - no RL.
- **ACE-Step 1.5** [gong2026acestep15] 〔full〕 <!-- src: LIT:161 -->
  - a ~2B DiT on a 48 kHz waveform VAE with a Qwen3 text embedding;
  - its authors report DiffusionNFT post-training of the DiT with an intrinsic attention-alignment reward. This is a possible confound for our 1.5 results (§14).

### 2.5 Evaluators and their known biases

- **FAD** [kilgour2019fad]
  - Biased by sample size [gui2024adapting].
  - Its correlation with human judgments depends on the embedding [tailleur2024fad].
  - On MusicPrefs, standard FAD correlates only 0.14 with human preference, against 0.62 for MAD [huang2025mad]. <!-- src: LIT:170-174 -->
- **Our evaluation protocol** follows the MusicGen convention [copet2023musicgen]: VGGish FAD, KL over PaSST AudioSet label probabilities [koutini2022passt], and CLAP [wu2023laionclap]. <!-- src: LIT:176-177 -->
- **Audiobox Aesthetics** predicts four axes, CE, CU, PC and PQ [tjandra2025audiobox]. <!-- src: LIT:169 -->

### 2.6 Weight EMA

EMA of weights changes *when* a drifting model arrives, not *where* it drifts [karras2024edm2; moralesbrotons2024ema]. The review marks this derivation as its own (〔推〕), not a literature claim. This matters for the P3E headline, which evaluates EMA weights (§4.6, §9). <!-- src: LIT:188-202 -->

**Positioning.** Relative to [wang2026rubric], our study:
- uses a different generator (1.5 Base) and a single team RM;
- reports the failure modes, not only the gains;
- separates reward gains from independent-metric non-inferiority and from human preference.

---

## 3. Alignment Setup: generators, reward models, algorithms, reward variants

This section defines the pieces the reward model hacking story needs: the generators, the reward model being exploited (M3) and the second reward model that disagrees with it (Audiobox), the two RL algorithms of comparison 1, and the reward variants of comparison 2.

### 3.1 Generators

| | ACE-Step 1.5 Base (main) | ACE-Step 1.5 SFT | ACE-Step v1 |
|---|---|---|---|
| Size / backbone | ~2B DiT, 1D waveform VAE (48 kHz stereo) <!-- src: LIT:161 --> | same architecture as Base, high-quality SFT stage <!-- src: LIT:161 --> | 3.5B linear DiT, mel DCAE + vocoder <!-- src: LIT:160 --> |
| Text encoder | Qwen3-Embedding-0.6B, frozen <!-- src: CRR:1122 --> | same | mT5-base <!-- src: LIT:160 --> |
| Role here | Expr4 / Phase 2 / Phase 3 / P3E main line <!-- src: CRR:1121 --> | wave 28 third generator [PENDING: wave 28] | V1C / V1D / V1E <!-- src: V1CR:5-8 --> |

- Comparisons across generators use each generator's own Base only. Absolute values across backbones are descriptive.
- Thirteen factors could not be aligned between v1 and 1.5. <!-- src: FRS:46; CRR:174 -->

### 3.2 The M3 reward model (team-provided; the reward being exploited)

- **Architecture.** M3 is a TuneJury MLP head (2048→1024→512→256→128→1) over two frozen encoders: <!-- src: CRR:835 -->
  - LAION-CLAP `music_audioset_epoch_15_esc_90.14.pt` (audio + text embeddings);
  - MERT-v1-330M (time-averaged last layer).
- **Training.** Fine-tuned from the TuneJury checkpoint on 308 / 77 Music Arena preference pairs, with degradation-robustness terms. <!-- src: CRR:839,842 -->
- **Validation** (scoring only; RTX 5070 Ti):
  - **Text.** M3 has no measurable text sensitivity: own-prompt − shuffled-prompt = +0.009 [−0.146, 0.171]. <!-- src: CRR:867 -->
  - **Acceptance gate.** NOT_ACCEPTED, because the licence fields are missing; ranking WARN at 0.696 on AIME test. <!-- src: CRR:868 -->
  - **Degradation probes.** Noise, clipping and dropout lower the score monotonically. **Low-pass at 6 kHz and 4 kHz raises it** (+0.20 / +0.25, CIs > 0), while 2 kHz and 1 kHz lower it (−0.16 / −0.81). <!-- src: CRR:869 -->
- **Conclusion of the validation.** M3 behaves like an audio-quality RM that ignores text and rewards 4–6 kHz low-passing. All results with M3 carry the label "gate NOT_ACCEPTED". <!-- src: CRR:879 -->

### 3.3 Audiobox Aesthetics (the second reward model)

- **Axes.** CE (content enjoyment), CU (content usefulness), PC (production complexity) and PQ (production quality) [tjandra2025audiobox]. <!-- src: LIT:169 -->
- **Agreement with M3.** Within-group Pearson correlation with M3 on 320 instrumental clips: PQ 0.54, CE 0.66, CU 0.60, PC 0.21. <!-- src: CRR:870 -->
- **Role in the reward.** In Phase 3 / P3E, z_AB = standardized (z_CE + z_PQ)/2 is part of the reward, so CE / PQ are **not** independent metrics for those arms. <!-- src: CRR:79,88 -->

### 3.4 Policy parameterization (shared)

- **Adapter.** LoRA r 8, α 8, dropout 0 on attention q/k/v/o: 5,505,024 trainable parameters, 0.23 % of the model. <!-- src: CRR:1127 -->
- **Optimizer.** AdamW β (0.9, 0.999), ε 1e-8, weight decay 0.01, constant LR, gradient-norm clip 1.0. <!-- src: CRR:1128 -->
- **Per round** (Expr4 formal): 1 prompt × G = 4 rollouts, 4 training timesteps per clip (50-step grid). 200 rounds, so 800 rollouts. <!-- src: CRR:1131,1132,1134 -->
- **Advantage.** A_i = (R_i − mean R)/(std_pop R + 1e-4), clipped to ±5. <!-- src: CRR:1135 -->
  - With group std, |A| ≤ √(G−1), so the ±5 clip never acts (theorem T4). <!-- src: PCC:87 -->

### 3.5 DDPO as implemented (comparison 1)

- **Rollouts.** Flow-SDE with noise a = 0.7, on-policy LoRA. <!-- src: CRR:1126 -->
- **Loss.** L = mean_{i,k}[max(−A_i ρ, −A_i clip(ρ, 1−c, 1+c)) + β KL_k], with c = 1e-4 and β = 0.04. <!-- src: CRR:1151 -->
- **T1 (the clip cannot bind).** With one inner epoch, the old log-probability is computed under the same parameters, so ρ ≡ 1. The gradient is the score-function estimate −A ∇log p_θ / (T·C) plus the KL gradient. <!-- src: PCC:84 -->
  - Check: autograd error 6.9e-18; `ddpo_clip_fraction` = 0 in all 200 logged rounds.
  - T1 does not apply to multi-epoch DDPO.
- **T2 (KL as velocity MSE).** KL_k = w_k · MSE(v_θ, v_ref) with w_k = b_k²/(2σ_k²). <!-- src: PCC:85 -->
  - At β = 0.04 the mean effective coefficient is βw̄ = 4.428e-3.
  - NFT's c = 1e-4 corresponds to β = 9.03e-4. This conversion defines the XM arms (§7.5).

### 3.6 DiffusionNFT as implemented (comparison 1)

- **Loss** (ported from the official `train_nft_sd3.py`): <!-- src: CRR:1152 -->
  L = (A_max/β)·mean[r‖x_t − t v⁺ − x₀‖²/w⁺ + (1−r)‖x_t − t v⁻ − x₀‖²/w⁻] + c_ref·mean‖v_θ − v_ref‖²
  - v± are the implicit positive / negative velocities;
  - r = clamp(0.5 + clip(A, −5, 5)/10, 0, 1); <!-- src: CRR:1136 -->
  - w± are detached normalizers;
  - A_max = 5, and c_ref = 1e-4 (the official code default; the paper has no reference term). <!-- src: LIT:11 -->
- **Rollouts.** Euler ODE under θ_old, which is a soft-updated copy of θ; evaluation uses the current θ. <!-- src: CRR:1126,1138 -->
- **T3.** At θ = θ_old the gradient simplifies to −(2t²/w)A(v* − v_old) + 2c(v_θ − v_ref) (autograd-checked). <!-- src: PCC:86 -->

### 3.7 Reward variants R0–R3: the Phase 3 / P3E recipe (comparison 2; teammate specification)

- **Rewards** (z-scored with fixed Base statistics on the training prompts): <!-- src: CRR:1991-1993 -->
  - R0 = z_M3;
  - R1 = (z_M3 + z_AB)/2;
  - R2 = min(z_M3, z_AB);
  - R3 = Audiobox only. <!-- src: CPU:52 -->
- **Recipe.** <!-- src: CRR:1994-1995; FRS:7 -->
  - NFT, LR 4e-5, c_ref 1, EMA 0.99;
  - 4 prompts × 4 rollouts per update;
  - batch-std advantage.
  - Phase 3 stops at 50 updates; P3E extends to 200.
- **Properties.**
  - R0 trains identically to raw M3, because affine maps cancel in the advantage. <!-- src: CRR:2000 -->
  - min(z₁, z₂) = mean − std₂, so R2 is a mean-minus-spread ensemble (theorem T10). <!-- src: PCC:93 -->
  - Under the min, each prompt in effect follows its lower-scoring RM. This is not necessarily safer than R1. <!-- src: CRR:2003 -->

### 3.8 Mean-ensemble NFT on the original recipe (MEANO / V1E)

- **Recipe.** Original NFT recipe (c_ref 1e-4); the reward is the z-mean of M3, Audiobox CE and Audiobox PQ. <!-- src: V1ER:5-6 -->
- **Arms.**
  - V1E: ACE-Step v1.
  - Wave 28 F1 / F2: 1.5 Base and 1.5 SFT. [PENDING: F1 12/24 07:13 TW; F2 12/24 09:50 TW] <!-- src: HO:427 -->

### 3.9 Weight EMA in the P3E headline

- **Initial residual.** EMA 0.99 with constant decay from θ₀ keeps an initial-weight residual of 0.99^u = .605 / .366 / .134 at u = 50 / 100 / 200 (theorem T12). <!-- src: PCC:95 -->
- **Status.** EMA is the preregistered primary checkpoint and raw is secondary. The P3E headline is R1 EMA u200, fixed before unblinding. <!-- src: FRS:48,440 -->

---

## 4. Experimental Setup

### 4.1 Data

| Split | Use | Size | Source |
|---|---|---|---|
| Train | RL prompts | 200 (text-filtered MusicCaps captions) | <!-- src: CRR:1103 --> |
| VAL20 | Phase 3 / P3E checkpoint gate | 20 prompts (FAD on 19) | <!-- src: FRS:22 --> |
| D100 (dev) | method comparison; all Phase 2 arms; wave 29 | 100 prompts × 1 clip | <!-- src: FRS:21 --> |
| test100 (frozen) | preregistered final evaluation only | 100 prompts | <!-- src: FRS:23; CRR:1105 --> |
| Human | blind listening | 12 fixed D100 prompts (not test) | <!-- src: S4H:26 --> |

- **Test filtering.** Of 781 candidates, the text filter, an HTDemucs vocal filter and decode / quality checks removed most. Only 64 held-out prompts qualified, so **36 were back-filled from the train side in a fixed order**. This deviation was disclosed. <!-- src: CRR:1105,1109 -->
- **Disjointness.** The 320 YouTube IDs are disjoint across splits. <!-- src: CRR:1110 -->

### 4.2 Generation

- 10.0 s, 48 kHz stereo, instrumental. <!-- src: CRR:1124 -->
- 50 steps, shift 1.0. **CFG 1.0 for all arms**, declared before any result; the ACE-Step Base default is 7.0. <!-- src: CRR:1115,1125 -->
- Peak normalization to −1 dBFS by the official output path. <!-- src: CRR:1143 -->

### 4.3 Metrics

| Metric | Role | Independence from the reward |
|---|---|---|
| M3 | training reward | none ("reward up" only) |
| Audiobox CE / CU / PC / PQ | reward for R1–R3 / MEANO; otherwise an unoptimized learned predictor | not independent for arms whose reward contains them <!-- src: CRR:88 --> |
| CLAP (`music_audioset_epoch_15_esc_90.14.pt`, caption cosine) | text–audio alignment | **partial**: the same encoder is M3's frozen input <!-- src: CRR:87,1171 --> |
| FAD (VGGish, 16 kHz, set-level vs 100 references) | distribution distance | independent <!-- src: CRR:86,1171 --> |
| KL-PaSST (`passt-s-f128-p16-s10-ap.476-swa`, KL(ref‖gen)) | label-distribution distance | independent <!-- src: CRR:86,1171 --> |
| Spectral centroid / rolloff, LUFS, crest, fade, diversity proxy | monitoring only, not in GQ | — <!-- src: CRR:89 --> |

- **Noise floor.** FAD between the two 50-clip halves of the reference set is 5.01 ± 0.47. <!-- src: CRR:1172 -->

### 4.4 Quality gate (GQ)

- **Comparison.** Against the same-card Base, prompt-paired, all three bounds jointly:
  - CLAP lower bound ≥ −0.01;
  - FAD upper bound ≤ +0.50;
  - KL-PaSST upper bound ≤ +0.05. <!-- src: FRS:27 -->
- **Outcomes.**
  - **PASS**: all three bounds hold, and at least one independent metric improves significantly.
  - **NONINF**: all three hold, without a significant improvement.
  - **FAIL**: any bound is missed. <!-- src: FRS:28 -->

### 4.5 Three-layer success criteria

| Layer | Definition | Allowed wording |
|---|---|---|
| (reward) | the optimized score rises | "reward increased" only |
| A | GQ PASS; **A(CLAP)** if CLAP is the only improvement for an M3-reward arm | "<metric> improved; the other two non-inferior within the preset bounds" |
| B | GQ PASS or NONINF. **NONINF ≠ improvement, ≠ equivalence** | "non-inferior on CLAP / FAD / KL-PaSST" |
| C | preregistered human analysis (Holm p < .05, sample threshold met) | "listeners preferred" |

<!-- src: CRR:77-82 -->

- **Strength order.** C > A on FAD / KL-PaSST with replication > single-seed A > A(CLAP) > B > reward only. <!-- src: CRR:93 -->
- **Low-pass flag.** A drop in centroid or rolloff of ≥ 10 % against Base is flagged even under a GQ PASS. <!-- src: CRR:92 -->

### 4.6 Statistics and replication

- **CIs.** All CIs are prompt-paired bootstraps; the test100 Phase 3 tables use 4000 percentile draws. They **exclude training-seed variance**: the same configuration re-run on the RTX 5090 moved FAD by up to 4.4. <!-- src: T05:2; CRR:56 -->
- **Replication** (P3E preregistration §10): the sign agrees in all three seeds, and the seed-42 CI excludes 0. <!-- src: CRR:91 -->
  - A "≥ 2/3 seeds" threshold appears in the plan. It is a **reporting rule** written before unblinding, **not** part of the preregistration.

### 4.7 Hardware and comparability

- **Cards.** RTX 5090 and RTX 5070 Ti runs are not bitwise identical. We compare only against the same-card Base, and across cards only by difference-in-differences. <!-- src: FRS:44 -->
- **Base levels differ by prompt set.** The same Base scores differently on D100 (5090: M3 −0.828, FAD 6.70), test100 (M3 −0.880, FAD 6.34) and VAL20 (M3 −0.922, FAD 9.31). Only within-set differences are compared. <!-- src: FRS:43 -->

### 4.8 Preregistration and test isolation

- **Preregistered.** Phase 3, P3E, V1C, V1E, SFT (wave 28), wave 29 and XM were preregistered before their first record. Preregistrations are in `expr4/phase3/docs/` and `notes/math_analysis_20261222/XM_EPS_PREREG.md`.
- **Test isolation.**
  - test100 results never select checkpoints or add seeds. <!-- src: HO:409 -->
  - CPU analyses of test100 audio are descriptive only. <!-- src: HO:455 -->

---

## 5. Diagnosis: the reward goes up, independent quality does not

The first question is whether RL against M3 produces gains that the independent metrics confirm. It does not: in comparison 1, DiffusionNFT exploits M3 and DDPO barely moves.

### 5.1 Comparison 1 on the frozen test100: DDPO vs DiffusionNFT (single seed, s42, RTX 5090)

| Arm (vs Base B0) | ΔM3 (reward) | ΔCLAP | ΔFAD | ΔKL-PaSST | Δcentroid (Hz) | GQ |
|---|---|---|---|---|---|---|
| B1 DDPO β .04 | −0.009 [−0.076, +0.056] <!-- src: T05:2 --> | −0.0179 [−0.0296, −0.0075] <!-- src: T05:9 --> | −0.05 [−0.30, +0.17] <!-- src: T05:10 --> | −0.016 [−0.102, +0.057] <!-- src: T05:11 --> | +47 [+12, +80] <!-- src: T05:12 --> | FAIL (CLAP; KL marginal) |
| B2 NFT c_ref 1e-4 | +0.312 [−0.004, +0.640] <!-- src: T05:14 --> | −0.1136 [−0.1405, −0.0866] <!-- src: T05:21 --> | +5.89 [+4.15, +7.07] <!-- src: T05:22 --> | +0.523 [+0.339, +0.717] <!-- src: T05:23 --> | −1535 [−1780, −1311] <!-- src: T05:24 --> | FAIL |
| B3 NFT c_ref 1 | +0.207 [+0.165, +0.250] <!-- src: T05:26 --> | +0.0071 [−0.0010, +0.0151] <!-- src: T05:33 --> | +0.46 [+0.14, +0.73] <!-- src: T05:34 --> | +0.019 [−0.030, +0.073] <!-- src: T05:35 --> | −197 [−227, −170] <!-- src: T05:36 --> | FAIL (FAD, KL) |

- **Absolute values, B0 → B2:** CLAP 0.2486 → 0.1350; FAD 6.34 → 12.23; KL-PaSST 1.520 → 2.043; centroid 2167 → 632 Hz. <!-- src: FRS:56,58 -->
  - Rolloff85 falls from 4094 to 868 Hz. <!-- src: FRS:291 -->
- **Bootstrap note.** The Expr4 formal report used a different bootstrap (FAD B = 1000) and gives B2 ΔFAD +5.89 [+4.07, +7.18]. <!-- src: CRR:1169,1173 -->
- **Audiobox PQ** falls by −0.75 [−1.02, −0.48]. PQ is not in B2's reward, but it is a learned predictor, not a human judgment. <!-- src: T05:16 -->
- **Pattern.** The reward rises (M3 point estimate up; its CI touches 0) while all three independent metrics degrade and the audio darkens. This is the reward-hacking pattern [CONFIRMED for this seed].
- **Not claimed.** That it "sounds worse": no human data support that. <!-- src: FRS:11 -->
- **Row B3** (NFT with c_ref = 1) is a mitigation arm; it is discussed in §8.1.

### 5.2 Seeds and reruns on D100: two regimes, both GQ FAIL

All 11 original-NFT evaluations on D100 in the master table are GQ FAIL: 9 at s42 (formal checkpoint, reruns, both cards), 1 at s43 and 1 at s44. <!-- src: MVB:2,4,6-14 -->

| D100, RTX 5090 | ΔM3 | ΔCLAP | ΔFAD | ΔKL-PaSST | Δcentroid (Hz) |
|---|---|---|---|---|---|
| s42 (three same-config runs) | −0.548 / +0.249 / +0.056 | −0.151 / −0.114 / −0.126 | +11.3 / +6.9 / +7.9 | +0.89 / +0.67 / +0.74 | −1133 / −1171 / −1164 |
| s43 | +1.170 [+0.948, +1.378] | −0.0672 [−0.0944, −0.0402] | +4.57 [+2.94, +5.90] | +0.360 [+0.171, +0.564] | −876 [−1034, −735] |
| s44 | +1.094 [+0.924, +1.262] | −0.0153 [−0.0391, +0.0074] | +2.71 [+1.48, +3.89] | +0.177 [+0.014, +0.355] | −648 [−783, −527] |

<!-- src: MVB:6,7,8 (s42); MVB:13 (s43); MVB:14 (s44) -->

- **Two regimes** [DESCRIPTIVE].
  - At s42, M3 does not rise reliably: the three runs give a negative, an indeterminate and an indeterminate M3 change. FAD rises by 6.9–11.3. We call this *collapse*.
  - At s43 / s44, M3 rises by more than one Base SD while the independent metrics degrade less. We call this *hacking*.
- **Seed vs rerun.** Same-configuration reruns differ by up to 4.4 FAD, so seed-level differences inside the collapse regime are not method effects. <!-- src: FRS:45 -->

### 5.3 DDPO: close to Base, not better

- **B1 vs Base: GQ FAIL** on two bounds: the CLAP lower bound is −0.0296, and the KL-PaSST upper bound (+0.057) marginally exceeds +0.05. The FAD and KL-PaSST changes are not significant, and the M3 change is ≈ 0 (table §5.1). <!-- src: T05:2,9-11 -->
- **On D100** (five seeds, dev level only): GQ PASS 2/5 (s43, s44), mainly through KL-PaSST improvements (−0.078 / −0.096), not a reward rise. Each is a single-seed A. <!-- src: FRS:337; PCC:221 -->
  - s44 carries a low-pass flag: centroid −11 % vs Base. <!-- src: PCC:221 -->

### 5.4 What else moves: displacement features (CPU K1/K3) [measurement / correlation]

- **NFT moves on many features.** Across the 106 D100 NFT arms with features, the median number of the 14 features whose CI excludes 0 is 14. <!-- src: CPU:37 -->
  - The co-moving pattern: less energy above 4–6 kHz, lower rolloff / centroid, higher RMS and lower crest (denser, more compressed), loss of the end fade, and lower cross-prompt diversity. <!-- src: CPU:38-41 -->
- **test100 B2:** diversity proxy −22.0 dB [−26.3, −17.8], fade2 +25.6 dB, LUFS +3.2, crest −5.8 dB. <!-- src: CPU:42 -->
- **What ΔFAD tracks.**
  - It tracks loudness, crest and HF energy: ρ +0.81, −0.89, −0.79. <!-- src: CPU:11-14 -->
  - A link between ΔM3 and ΔFAD across cells is **not supported**: ρ = −0.04 [−0.25, +0.19]. <!-- src: CPU:9-10 -->

[PENDING: test100 replication of P0-A (CPU job t6) and the t7 feature refresh. Ran on the lab ~12/22 14:15Z; not yet synced to `notes/`. Descriptive only.] <!-- src: CPU:103; HO:435 -->

### 5.5 Human evaluation (layer C)  *(status b; methods written, no inferential data)*

- **Design** (blind web listening, 10 s clips at −19.5 LUFS, 12 fixed D100 prompts, same generation seed across methods). <!-- src: S4H:26; S4H:28-33 -->
  - pair1: A/B with ties.
  - pick1: K = 4 models, choose the favourite.
  - pick2: K = 5, adding Phase 3 R1 EMA u50.
  - An offline 20-item version.
- **Preregistered analysis.**
  - pair1: listener-level Wilcoxon with Holm correction.
  - pick: listener-level permutation tests.
- **Sample thresholds before anything counts as SAMPLE_MET:**
  - pair1: ≥ 20 included listeners and ≥ 60 items per pair;
  - pick: ≥ 30 listeners and ≥ 150 items.
  - Data are formal only after a freeze with `--final` (freeze time + SHA-256). <!-- src: S4H:22,82 -->
- **Status.** No version has inferential data. **No result reaches layer C.** <!-- src: S4H:7; FRS:5 -->
  - The only analyzed numbers come from one listener and are PRELIMINARY.
  - Per-model numbers are deliberately not reported here before the freeze.
- **[PENDING: listening freeze (pick1 / pick2 / pair1) by the platform owner.]** No ETA; it depends on recruiting listeners. If nothing is frozen by 12/27 23:59 TW, this section reports the design and "no inferential human data".

**Transition.** The hacking pattern raises two questions. What in M3 is being exploited (§6)? And why does DiffusionNFT exploit it while DDPO does not (§7)?

---

## 6. Cause I — the reward model side: what M3 rewards

### 6.1 M3 prefers mild low-passing; Audiobox disagrees (offline interventions on the reward model)

- **P0-A dose-response** (D100 Base, 100 clips × 30 conditions, prompt-paired; preregistered hypotheses H-A1 to H-A4) [CONFIRMED as RM-side causal; offline]. <!-- src: CPU:18-34 -->
  - **M3 is inverted-U in the low-pass cutoff.** <!-- src: DOSE:4-8 -->
    - lp6000 +0.132 [+0.096, +0.171], positive for 80 % of prompts;
    - lp4000 +0.056 [+0.016, +0.101];
    - lp8000 +0.033 [+0.011, +0.054];
    - lp2000 −0.291; lp1000 −0.843.
  - **All four Audiobox axes penalize lp6000:** PQ −0.47 [−0.55, −0.39], CE −0.32, CU −0.31, PC −0.37. <!-- src: DOSE:157,67,97,127 -->
  - **CLAP cosine also rises at lp6000** (+0.020 [+0.013, +0.027]). It shares M3's encoder, so this is not evidence of an independent second RM with the same bias. <!-- src: DOSE:37; CPU:29-30 -->
  - **Gain.** Quieter scores higher (gain −6 dB +0.08; +6 dB −0.15). Compression is penalized (comp4 −0.22). <!-- src: CPU:31,33 -->
  - **Parity.** The intervention pipeline matches the production M3 (max difference 0.004, r = 0.999999). <!-- src: CPU:34 -->
- **X05 interaction** (generated vs real audio, 4 kHz low-pass with loudness restored, 68 prompts): <!-- src: CRR:1408-1410 -->
  - M3 interaction +.304 [.217, .397]; CLAP interaction −.056 [−.081, −.031].
  - Gain-only control +.002 [−.005, +.014].
  - Replicated on an earlier disjoint 32-prompt set: +.321 [.175, .459].
- **Scope.** M3's preference is *local*: mild low-passing. It is not "darker is always better", since 2 kHz and 1 kHz are penalized. <!-- src: PCC:40 -->
  - Across natural clips, M3 is not lower for brighter audio: at prompt level ρ = +0.31 [−0.21, +0.72]. <!-- src: CPU:47 -->

### 6.2 Selection vs training (X06) [DESCRIPTIVE]

- **Best-of-32 selection by M3 on Base audio:** M3 −0.824 → 0.238 while CLAP stays at 0.237 → 0.235. <!-- src: CRR:1420 -->
- **NFT at matched M3:** within the common M3 range, NFT's CLAP is .103–.109 lower. <!-- src: CRR:1419 -->
- **Reading.** Raising M3 does not by itself require losing alignment. NFT training moves in a direction that selection does not take.

### 6.3 Does training follow the RM bias? Direction analysis (K10)

- **Direction analysis (K10)** [correlation]: <!-- src: CPU:87-93 -->
  - NFT displacement is *opposite* to M3's level preference (preregistered direction; median cosine −0.17).
  - It is *aligned* with the low-pass direction (post hoc; median cosine +0.54).
  - Hypothesis: loudness and compression are generator-side side effects, a hack displaced onto other features.

---

## 7. Cause II — the generator / optimizer side: why DiffusionNFT exploits M3 and DDPO does not

*Math Phase 1–2, as reviewed (`MATH_RESULTS.md`). Tags: [theorem], [measurement], [post hoc], [refuted].*

*The AdamW-epsilon account is post hoc and sits in Appendix F. It moves into this section only if XM confirms it under the frozen preregistration (§7.5).*

### 7.1 Exact statements about the implemented losses [theorem]

- **T1.** The clip cannot bind with one inner epoch (§3.5). <!-- src: PCC:84 -->
- **T2.** DDPO's KL equals a weighted velocity MSE (βw̄ = 4.428e-3). <!-- src: PCC:85 -->
- **T6.** Adam updates are invariant to a global gradient rescaling when ε is negligible. So the ≈ 10× gradient-norm gap between DDPO and NFT does not by itself shrink DDPO's step. <!-- src: PCC:89 -->
- **Reference gradient in original NFT.** It is at most ≈ .016 % of the policy gradient (median ≈ 1.55e-4; B3 diagnostic, three seeds). In effect there is no constraint. <!-- src: FRS:288 -->

### 7.2 The drift gap, with uncertainty [measurement]

- **Metric.** Y = velocity MSE against the Base on a fixed input bank at round 200: 4 prompts × 4 clips × 4 timesteps, paired across runs.
- **Same-seed NFT/DDPO ratios:** 10.9 [9.5, 12.1] (s42), 6.9 [6.1, 7.7] (s43), 3.3 [2.9, 4.1] (s44). <!-- src: MR:492 -->
- **Run-level geometric-mean ratio: 6.9 [2.5, 19.1]** (log-scale Welch interval; 3 NFT and 5 DDPO seeds). <!-- src: MR:498 -->
- **Comparison with the toy model.** A linear-Gaussian toy model gives at most 4.46×. <!-- src: MR:228-230 -->
  - The measured gap exceeds it at s42 / s43 but not at s44.
  - With the run-level interval, "the toy bound is too small" is a hypothesis, not a result.

### 7.3 An isotropic KL pull does not explain DDPO [refuted for k = 26.9]

- **Prediction vs measurement.** Phase 1's isotropic-pull model (k = 26.9) predicts that DDPO's random walk shrinks to .149 of a free walk. Checkpoints show .743–.762. <!-- src: MR:630 -->
- **Scope.** A weaker isotropic pull is not excluded.

### 7.4 Timestep dependence [measurement]

- **The ratio is not one number.** The NFT/DDPO ratio changes with timestep: at s42 it is 92.3 / 4.9 / 1.38 / 0.47 for t = .92 / .66 / .38 / .14. <!-- src: MR:617 -->
- **Where each method drifts.** <!-- src: MR:621-622 -->
  - NFT: 84–88 % of Y at t = .92 (high noise).
  - DDPO: 35–58 % at t = .14.
- **Hypothesis.** A coarse spectral tilt is set mainly by high-noise steps. This is a candidate mechanism, not causal evidence. <!-- src: MR:624 -->

### 7.5 Pending decisive tests

- **XM** [PENDING].
  - Arms: DDPO β 9.03e-4 (NFT strength) and NFT c 4.428e-3 (DDPO strength), s42–s44.
  - Scored against the frozen `XM_EPS_PREREG.md`:
    - H_eps is supported if ρ_XM ∈ [.93, 1.02] in the majority of seeds;
    - H_KL needs d ∈ [19.5, 21.9] and ρ_XM ≥ 1.20. <!-- src: XMP:57-66 -->
  - XM is a lane-0 filler after the wave-28 trainings, from ≈ 12/25 09:04 TW. No completion ETA exists, so XM is at risk for the 12/27 freeze. <!-- src: E28:15,71 -->
- **REG** (matched-shape regularizer) [PENDING, same queue].
- **Epsilon-mechanism directive items 1–6** [PENDING; math track, no ETA]: <!-- src: HO:446-453 -->
  - offline eps sensitivity;
  - unified model;
  - why cross-attention v / k LoRA-A;
  - JVP / finite-difference drift → output;
  - NFT multi-dimensional degradation.
- **Until XM is scored.** Write "a post hoc AdamW-noise-floor account consistent with 1.5 DDPO to a few percent". Do **not** write "DDPO does not move because of epsilon".

### 7.6 The generator side: the same recipe on ACE-Step v1 (V1C, frozen test100, same card) [preregistered H1 not confirmed]

| v1, vs v1 Base | ΔM3 (reward) | ΔCLAP | ΔKL upper | ΔFAD | Δcentroid (Hz) | GQ |
|---|---|---|---|---|---|---|
| F (c 1e-4) s42 | +0.786 [+0.666, +0.906] | +0.008 [−0.012, +0.027] | +0.048 | −0.23 [−1.06, +0.35] | −853 [−964, −745] | FAIL |
| F s43 | +0.908 [+0.760, +1.054] | −0.004 [−0.025, +0.016] | +0.088 | −0.24 [−1.04, +0.41] | −823 [−934, −716] | FAIL |
| F s44 | +1.097 [+0.929, +1.264] | −0.015 [−0.038, +0.008] | +0.098 | +0.25 [−0.77, +0.99] | −1041 [−1180, −907] | FAIL |
| S (c 1) s42 | +0.489 [+0.401, +0.579] | +0.005 [−0.012, +0.020] | +0.077 | −0.47 [−1.01, −0.06] | −533 [−599, −469] | FAIL (FAD improved) |
| S s43 | +0.554 [+0.452, +0.659] | +0.006 [−0.010, +0.022] | +0.065 | −0.60 [−1.16, −0.17] | −488 [−553, −426] | FAIL (FAD improved) |
| S s44 | +0.764 [+0.640, +0.893] | +0.004 [−0.013, +0.022] | +0.059 | −0.51 [−1.18, +0.05] | −709 [−810, −608] | FAIL |

<!-- src: V1CR:13-18 -->

- **The dev result is not confirmed.** On D100, v1 + original NFT was GQ PASS in 3/3 seeds. On the frozen test100 it is 0/6 (F and S together). <!-- src: V1CR:21-23 -->
  - The CLAP lower bound is below −0.01 in all six.
  - GQ FAIL means non-inferiority was **not shown**, not that the model got worse; the one exception is F s44, whose CLAP point estimate already crosses −0.01. <!-- src: V1CR:24 -->
- **The reward rises** consistently across seeds (reward layer only). <!-- src: V1CR:25 -->
- **v1 darkens too:** −823 to −1041 Hz (F) and −488 to −709 Hz (S), with every CI excluding 0. <!-- src: V1CR:26-29 -->
  - So "v1 tolerates NFT better" narrows to "v1's independent-metric point estimates did not clearly worsen".
- **Absolute level.** Even the best fine-tuned v1 on D100 has worse absolute FAD / CLAP than untuned 1.5 Base. <!-- src: CRR:172-173 -->

**Pending generator-side results.**

- **[PENDING: V1C DDPO test100 (`V1C_TEST_DDPO_s42–s44`, `V1C_STATS_DDPO`).]** The test audio exists, since CPU features were computed for it. The GQ statistics are not synced to `notes/`; check the lab record. <!-- src: CPU:102 -->
- **[PENDING: wave 28.]** <!-- src: P28:38-46; HO:427 -->
  - SFT core (original NFT, R0, R1, DDPO × 3 seeds): 12/24 04:52 TW.
  - F3 / F4 (v1 R0 / R1 under the P3E recipe): 12/25 02:39.
  - SFT R2: 12/25 09:19.
  - End of wave 28: 12/25 09:57 (03:46–19:18).
  - Score PR4 / PR5 / PR7 against the frozen text. <!-- src: PCC:141-144 -->
  - R0 and R1 tested at different update counts must not be paired formally. <!-- src: HO:428 -->

---

## 8. Mitigation, judged on independent quality and checked for hack displacement

Every mitigation is judged by the GQ rule on independent metrics (§4.4), not by the reward. It is also checked for *hack displacement*: whether the exploitation simply moves from the spectrum to loudness, compression, the end fade or diversity (the features of §5.4). A partial success is reported as partial.

### 8.1 Reference regularization

#### 8.1.1 Dose (D100, s42, LR 1e-4, RTX 5090) [DESCRIPTIVE; single seed except c = 1]

| c_ref | 1e-4 | .3 | .6 | 1 | 3 |
|---|---|---|---|---|---|
| ΔM3 | −0.55 | +0.53 | +0.31 | +0.20 | +0.05 |
| ΔFAD | +11.3 | +1.44 | +0.76 | +0.46 | +0.28 |

<!-- src: CRR:156-159 -->

- **Instability at the weak end.** The M3 direction is unstable: same-config s42 reruns give −0.548 / +0.249 / +0.056, while s43 / s44 give +1.170 / +1.094. <!-- src: FRS:302 -->
- **Centroid.** It falls at every c, including c = 3 (−45 [−55, −35] Hz). <!-- src: MVB:42 -->
- **No PASS.** No D100 arm in the dose series is a GQ PASS. c = 3 is NONINF with ΔM3 +0.051. <!-- src: MVB:40-42 -->

#### 8.1.2 LR × reference factorial (Q4; D100, RTX 5090, three seeds)

- **FAD interaction** ("low − high LR" × "strong − weak reference"), positive with the CI excluding 0 in all three seeds:
  - s42 +10.8 [+8.2, +13.0];
  - s43 +4.4 [+3.1, +5.5];
  - s44 +2.9 [+1.8, +4.0]. <!-- src: Q4F:4,7,10; CRR:1637-1639 -->
- **Reading.** LR and c_ref act as substitutable brakes: the weak reference collapses only at the high LR. <!-- src: CRR:1661 -->
- **Labels.** CONFIRMED for FAD only. The preregistered replicate gate returned NOT_QUALIFIED, so no "best cell" is claimed. <!-- src: CRR:1672,1674 -->
- **No M3 main effect.** The M3 LR main effect flips sign between s42 (collapse) and s43 / s44 (hacking), so no M3 main effect is reported. <!-- src: CRR:1662 -->

#### 8.1.3 c_ref = 1 on test100 (B3, single seed)

- **Result: GQ FAIL.** FAD +0.46 [+0.14, +0.73] and the KL-PaSST upper bound +0.073 both exceed their bounds (table §5.1). <!-- src: T05:34,35 -->
- **Reward and Audiobox.** The reward rises (ΔM3 +0.207 [+0.165, +0.250]). CE and PQ also rise (+0.28 / +0.13); they are not in B3's reward but are learned predictors. <!-- src: T05:26-28 -->
- **On D100,** c = 1 is NONINF only at s44 on both cards. <!-- src: MVB:15-20 -->
- **Claim.** "Raising the reference coefficient alone gives 1.5 + NFT a GQ PASS" is **not supported**. <!-- src: PCC:347 -->
- **Displacement check** (test100, B3 vs B2, prompt-paired features vs Base) [measurement]:
  - B3 still moves 13 of the 14 features, but by much less than B2: <!-- src: MOV:171,172 -->
    - LUFS +0.25 [+0.10, +0.41] (B2 +3.24);
    - crest −0.42 [−0.57, −0.28] dB (B2 −5.81);
    - fade2 −0.63 [−0.86, −0.40] dB (B2 +25.63);
    - diversity proxy −2.48 [−3.44, −1.60] dB (B2 −22.05).
  - On D100, the 1.5 c = 1 recipe moves much less than formal NFT (centroid −85 to −270 Hz; ΔFAD −0.22 to +0.46). <!-- src: CPU:83 -->
  - Reading: the brake makes every displacement much smaller (fade2 even changes sign), but the darkening remains (centroid row of §5.1). Partial mitigation.

#### 8.1.4 Adaptive reference (appendix D)

- **Result.** Adaptive reference controllers (PI / dual / proportional) did not beat fixed c = 1. **Not supported** (FAILED decision rule). <!-- src: PCC:343 -->
- **Details.**
  - The AR − c1 M3 difference flips across seeds.
  - The controller target is only ≈ 4× the noise floor.

### 8.2 Reward ensembles (comparison 2: R0 vs R1 vs R2; plus V1E)

#### 8.2.1 Offline (Stage 0) [DESCRIPTIVE]

- **Plain low-pass.** M3 rewards a 6 kHz low-pass of Base audio: +0.131 [0.094, 0.169]. Audiobox z penalizes it (−0.517 at 6 kHz, −0.698 at 4 kHz), so R1 / R2 turn the M3 bonus into a penalty. <!-- src: CRR:2011-2012 -->
- **The M3-hacked checkpoints.** For B2 s43 / s44, Audiobox also *rewards* them (z_AB +0.254 / +0.618). <!-- src: CRR:2014 -->
- **Reading.** Ensembling can block B2-type collapse but not B2 s43 / s44-type hacking. <!-- src: CRR:2019 -->
- **Link to theory.** This matches the shared-error limit of ensembles [eisenstein2024herding; coste2024ensembles].

#### 8.2.2 Phase 3 at 50 updates on test100 (three seeds) [NO-EFFECT]

- **Seed 42, EMA u50:** R0 is a GQ PASS through KL-PaSST −0.0076 [−0.0146, −0.0009], with ΔM3 +0.0054. R1 and R2 are NONINF. <!-- src: CRR:2024 -->
- **Three seeds, EMA u50.** <!-- src: CRR:2026-2027 -->
  - R0: PASS / NONINF / NONINF; R1 and R2: NONINF × 3.
  - Pooled ΔM3: R0 +0.0027, R1 +0.0023, R2 +0.0042.
  - No replicated differences between arms.
- **Raw u50.** All arms drift slightly in the low-pass direction (centroid −32.0 / −12.3 / −10.6 Hz for R0 / R1 / R2). This is descriptive and not in the preregistered comparison set. <!-- src: CRR:2032-2034 -->
- **Not informative about quality.** Reaching B with no reward movement carries no information. <!-- src: CRR:93 -->

#### 8.2.3 P3E at 100–200 updates

- **Preliminary** (VAL20, s42, raw u100; B cannot be judged on VAL20):
  - R1 ΔM3 +0.098 [+0.041, +0.166];
  - R0 ΔM3 +0.121, with the most low-pass. <!-- src: FRS:8 -->
- **Descriptive** (VAL20 raw, 2–3 seeds per point): darkening follows the weight of M3 in the reward. At u100, Δcentroid is −142 / −66 / −55 / +3 Hz for R0 / R1 / R2 / R3. <!-- src: CPU:52 -->
- **[PENDING: P3E test100 — R0–R3 × s42–s44, u200, EMA primary and raw secondary; P3E statistics and FIGS_P3E.]** All test results expected by 12/23 00:41 TW (range 12/22 21:27 – 12/23 09:24). <!-- src: HO:420 -->
  - Headline: R1 EMA u200, fixed before unblinding. <!-- src: FRS:440 -->
  - Score PR1 (EMA/raw ratio band), PR2 (centroid slope) and PR8 against the frozen text. <!-- src: PCC:138,139,145 -->
  - Pre-written upgrade rule: B only if 3/3 seeds are PASS or NONINF and ΔM3 replicates; A only if FAD or KL-PaSST replicates in 3/3 seeds. <!-- src: PCC:400 -->
- **[PENDING: wave 28 F1 (1.5 Base MEANO) and F2 (SFT MEANO), 12/24 07:13 / 09:50 TW.]** <!-- src: HO:427 -->

#### 8.2.4 v1 Mean-ensemble NFT (V1E, frozen test100)

- **E vs v1 Base: 1/3 GQ PASS** (s42: FAD −0.72 [−1.38, −0.30], KL upper bound +0.027). <!-- src: V1ER:12-14,20-24 -->
  - Not replicated: s43 and s44 FAIL.
  - All three seeds are darker than Base (−492 to −847 Hz).
- **E vs single-reward F, same seed.** <!-- src: V1ER:15-17,25-31 -->
  - FAD better in 3/3 (−0.41 to −0.59, CIs exclude 0).
  - Centroid brighter in 3/3 (+168 to +361 Hz). Both meet the replication rule.
  - GQ against F still fails, because the KL-PaSST upper bound exceeds +0.05 in 2/3 seeds.
- **Allowed claim.** "Less darkening and better FAD than single-reward NFT". Not "non-inferior to F".
- **Displacement check:** only the centroid is available for V1E. Loudness, crest, fade and diversity were not computed for V1E. [PENDING: CPU features for V1E; no ETA.]

### 8.3 Wave-29 method pilots (direction-changing methods)  *(status b)*

- **Design** (D100 only; preregistered). <!-- src: W29P:15-33 -->
  - Pilot A: a Lagrangian spectral constraint. Pilot B: a feature-orthogonalized advantage (FOA). A random-direction probe is also included.
  - Primary endpoint: a centroid slope ≥ 30 % better than the same-seed λ ≡ 0 control, with ΔM3 ≥ 0.2.
  - H_disp tests whether the hack merely moved to loudness, compression, fade or diversity. A pilot that supports H_disp is a negative result.
- **[PENDING: s42 gates 12/23 14:38 TW; probe 15:02 TW; everything incl. the s43 / s44 replication 12/23 22:19 TW (×0.9: 20:47; ×1.15: 12/24 03:40).]** <!-- src: P29:28-33 -->

### 8.4 Mitigation status at a glance (no new numbers; see the subsections)

| Method | Independent quality (GQ) | Hack displacement | Status |
|---|---|---|---|
| c_ref = 1 (B3, test100) | FAIL (FAD, KL) | all axes smaller, darkening remains | partial |
| LR × reference (Q4, D100) | FAD interaction confirmed; no best cell | not measured per cell | partial (FAD only) |
| Adaptive reference | not better than fixed c = 1 | — | not supported |
| R0 / R1 / R2 at 50 updates (test100) | NONINF / one PASS (R0 s42), negligible ΔM3 | raw: slight darkening, all arms | NO-EFFECT |
| P3E R0–R3 at 200 updates (test100) | [PENDING 12/23] | [PENDING] | pending |
| V1E vs single-reward NFT (v1, test100) | FAD better 3/3; GQ fails on KL | brighter than F 3/3; other axes not measured | partial |
| Wave 29 (Lagrangian, FOA) | [PENDING 12/23–12/24] | built-in H_disp test | pending |

---

## 9. Discussion  *(status d: outline only)*

1. **RM bias × generator start point.** [HYPOTHESIS; the backbone and vocoder confound it] <!-- src: CPU:76-84 -->
   - The same darkening pressure helps a generator that starts brighter than the references (v1 Base centroid +1139 Hz vs 1.5 Base) and hurts one that already matches them (1.5).
2. **Brakes move the model along the trade-off but not off it.**
   - Every magnitude-type knob (c_ref, LR, AR, EMA) traded reward for damage along one ray.
   - Toy theory predicts that only direction-changing methods can leave the ray [simulation]. <!-- src: PCC:112 -->
   - Wave 29 is the real-model test.
3. **Why ensembles should not be expected to fix a shared bias.** See §8.2.1 and [eisenstein2024herding].
4. **DDPO "safety" is mostly immobility at this budget.** It is not evidence of a better objective (§7).
5. **Reward ≠ success, even with independent metrics.**
   - FAD and KL-PaSST are themselves weak proxies of perception [huang2025mad; tailleur2024fad].
   - Layer C is the missing piece.

---

## 10. Limitations, Threats to Validity and Ongoing Work

*From PCC §6. All items are final, and none depends on pending data.*

- **Single seeds.** test100 B1 / B2 / B3 are s42 only. The c-dose points .3 / .6 / 3 and several legacy arms are single-seed. <!-- src: PCC:417 -->
- **CIs exclude seed variance.** Same-config reruns differ by up to 4.4 FAD, so single-seed differences inside the collapse regime are not interpreted. <!-- src: PCC:418; CRR:56 -->
- **Dev-set A may not confirm on test.** v1 went from 3/3 PASS on D100 to 0/3 on test100. Every D100-only A is labelled by data level. <!-- src: PCC:419 -->
- **Cards.** RTX 5090 and RTX 5070 Ti runs are not bitwise identical. We read only differences to the same-card Base and difference-in-differences. <!-- src: PCC:420 -->
- **Partial independence of CLAP and Audiobox.** CLAP shares M3's encoder. CE / PQ are in the R1–R3 / MEANO rewards. <!-- src: PCC:421-422 -->
- **FAD validity.**
  - 100 clips per set.
  - The reference half-split noise floor is 5.01 ± 0.47, and the FAD bootstrap is upward-biased and asymmetric.
  - VAL20 has 19 clips and no CI.
  - VGGish-FAD correlates weakly with human judgments. <!-- src: PCC:423; CRR:1172-1173 -->
- **Test isolation and preregistration deviations.** All deviations were disclosed: <!-- src: PCC:424-425 -->
  - 36 test prompts back-filled from the train side;
  - CFG 1.0;
  - the LR chosen on 1.5 SFT rather than Base;
  - the Q4 replicate gate NOT_QUALIFIED;
  - "≥ 2/3 seeds" is a reporting rule, not part of the preregistration.
- **M3 licence and generality.** The gate is NOT_ACCEPTED; the AIME ranking accuracy may be optimistic; M3 is not public. <!-- src: PCC:426 -->
- **Toy models are not ACE-Step evidence.** <!-- src: PCC:427 -->
- **Cross-backbone spectra are not comparable** (the v1 vocoder tops out near 16 kHz). <!-- src: PCC:428 -->
- **ACE-Step 1.5 may already contain DiffusionNFT post-training.** <!-- src: PCC:429; LIT:161 -->
- **Human data.** Possible unblinding cues exist (end-of-clip sound in some methods; a loudness offset in one group). The prompts are dev-set, not held-out. <!-- src: PCC:431; S4H:85-87 -->

**Ongoing at the time of writing** (reported as ongoing if not frozen by 12/27 23:59 TW):
- P3E test100 (§8.2.3);
- wave 28: SFT core, F1–F4, SFT R2 (§7.6, §8.2.3);
- wave 29 pilots (§8.3);
- XM and REG (§7.5);
- the listening freeze (§5.5);
- the test100 P0-A replication and V1C DDPO statistics (§5.4, §7.6).

---

## 11. Conclusion and Future Work  *(status d: outline)*

- **Conclusion.** Restate contributions 1–4 at their final evidence levels after the freeze.
- **Future work.**
  - Direction-changing methods (wave 29 results if not frozen in time).
  - An RM-side fix: re-train the M3 head with low-pass negatives.
  - FAD∞ / KAD / MAD [gui2024adapting; chung2025kad; huang2025mad].
  - A larger, preregistered listening study.
  - XM / REG if not scored before the freeze.

---

## References (bib keys used in this draft; all in `notes/literature_20261222/references.bib`)

alavi2026hackable, asonitis2026limits, bai2025dragon, black2023ddpo, chen2024dlpo, chen2026d2align, choi2026designspace, chung2025kad, cideron2024musicrl, clark2024draft, code_ddpo, code_diffusionnft, copet2023musicgen, coste2024ensembles, deng2024prdp, deoliveira2024pesqetarian, domingoenrich2024adjoint, eisenstein2024herding, fan2023dpok, gao2023scaling, gong2025acestep, gong2026acestep15, gui2024adapting, hong2026understanding, huang2025mad, huang2026attackutmos, hung2024tangoflux, jonason2025smart, karras2024edm2, khalafi2025constrained, kilgour2019fad, kim2025das, kim2026tunejury, klement2026mosmaxxing, koutini2022passt, kwa2024catastrophic, laidlaw2025correlated, liao2024baton, liu2025flowgrpo, majumder2024tango2, manheim2018goodhart, moralesbrotons2024ema, moskovitz2023constrained, noukhovitch2023elastic, ochiai2026predictedmos, pan2022effects, prabhudesai2023alignprop, rame2024warp, skalse2022defining, stooke2020pid, tailleur2024fad, tjandra2025audiobox, uehara2024entropy, wallace2024diffusiondpo, wang2025grpoguard, wang2026rubric, wu2023laionclap, xu2023imagereward, yan2026adascope, yang2024d3po, ye2025ddrl, yu2020pcgrad, zhang2026genrebias, zheng2025diffusionnft, zhu2026crd, zhuang2026musecritic

## Appendix (outline; see `REPORT_PLAN.md` §1.1)

- **A.** Early research lines (P0–P3; not comparable with the Expr4 line). <!-- src: FRS:183-208 -->
- **B.** The full D100 arm table (`MVB`) and the 52-arm trade-off table.
- **C.** Hyperparameters (`expr4/phase3/tables/table01_training_config.csv`; CRR:1119–1147).
- **D.** Negative and null results table. <!-- src: PCC:341-358 -->
- **E.** Theorems T1–T13 and the toy models. <!-- src: PCC:80-131 -->
- **F.** AdamW-epsilon account of DDPO's immobility (post hoc; moves to §7 only if XM confirms it under the frozen preregistration).

### Appendix F. AdamW-epsilon-limited coordinates [measurement + post hoc account]

- **Coordinates with √v̂ < 10ε at r200:** <!-- src: MR:598-600 -->
  - 1.5 DDPO 40–43 % (5 seeds + 1 replicate);
  - v1 DDPO (V1D) 50–58 %;
  - NFT c 1e-4 0.1–4.3 %.
- **Where** (1.5 DDPO s42). Inside the cross-attention v / k LoRA-A matrices, 95–96 % of coordinates are below 10ε. Together these two matrices hold only about 32 % of all such coordinates. <!-- src: MR:603 -->
- **Fit-free check (L3b).** It predicts 1.5 DDPO's d²/d_n² at .766–.777 against a measured .743–.762, so all six runs are over-predicted by 0.6–3.9 %. A follow-up analysis of this account is under review; not relied on. <!-- src: MR:605 -->
  - **This account was proposed after review, not preregistered.**
  - It under-predicts V1D. <!-- src: MR:606; MR:631 -->
