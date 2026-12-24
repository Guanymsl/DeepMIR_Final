# LIT_CHECK: prior art for claims A-F (web check, 2026-12-24)

Read depth: mostly arXiv abstract pages; "full text" only where stated (long pages were partly truncated).
"NOT FOUND" = not found in this limited search, not proof of absence. Search-snippet-only items are marked 未驗證.

## Verdicts

### A. Selection identity (first-order drift of any feature = Cov with reward): KNOWN (for LLM post-training)
- Wang, Zhang, Du, Wu, Song, "Forecasting How RLHF Responds to Reward-Model Edits Before Training", 2026, arXiv:2611.03244
  https://arxiv.org/html/2611.03244 . Uses the Price selection term (cites Price 1970); forecasts feature response from within-prompt
  covariance of feature with the reward CHANGE, on current-policy samples, before training; 82% explained at 200 steps (abstract);
  reports that the ranking of implanted edits reverses by step 200. **Closest work; read in full before writing.** Last ~29k chars not read.
- Soubki, Tan, Cranmer, "Trait Hitchhiking in LLM Post-Training", 2026, arXiv:2611.14683, https://arxiv.org/html/2611.14683 .
  Derives the Price equation for untargeted traits under GRPO; explicitly attribution, not forecast (needs successor-policy likelihoods).
- Overlap: the identity and the "Price equation" framing are taken. Not seen there: diffusion/flow or audio; slope Cov(f,r)/Var(r) as
  side effect per unit reward gain from base samples; breeder's-equation / G-matrix vocabulary. Do NOT claim the identity as new.
- Also adjacent: Kwa, Thomas, Garriga-Alonso, "Catastrophic Goodhart", NeurIPS 2024, arXiv:2407.14503 (未驗證, search result only):
  KL-regularised optimum and heavy-tailed reward error; not a feature-drift identity.

### B. Timestep-gated adapter at inference to attribute gain/side effects: PARTLY KNOWN
- Li et al., "MixGRPO", 2025, arXiv:2507.21802, https://arxiv.org/html/2507.21802 (appendix "Hybrid Inference", full text read):
  first p_mix*T sampling steps use the GRPO model, the rest the original; sweeps p_mix (Table 18); picks 80% to mitigate hacking.
  It credits the hybrid strategy to its ref. [50] (not identified: 未驗證; follow it up).
- Overlap: switching the tuned model on for part of the steps and reading reward/hacking. Not seen: interval/complement gating,
  decomposition of side effects by noise level, or the finding "reward gain is created at high noise" as a measured attribution
  for a LoRA (MixGRPO's sweep only gives prefixes).
- Related (training-side only): He et al., TempFlow-GRPO, arXiv:2508.04324 (early steps high impact).

### C. Gain created above noise level t = Var(E[r(x0)|x_t]); "reward predictability curve": NOT FOUND
- Lee, Chang, Kim, Ye, "Reward Score Matching", 2026, arXiv:2604.17415 (https://arxiv.org/abs/2604.17415): value-guided target with
  per-timestep strength; search summary says it involves Cov(r(x0)|x_t) (未驗證 in the paper itself). Closest formal object.
- Chen, Ban, Kao, Hsieh, "ReCAST", 2026, arXiv:2609.13425: per-reward, per-step weights from a Renyi discriminability gain.
  An empirical "when is the reward informative" curve; no variance identity seen on the abstract page.
- Critical-window theory (Biroli et al.; Li & Chen; Sclocchi et al.; Raya & Ambrogioni; Georgiev et al.; table below) is about
  feature/class emergence, not reward value functions; no reward fine-tuning link seen on their abstract pages.
- Note: the identity itself is the textbook law of total variance; present it as an application, not a theorem of its own.

### D. Timestep-restricted reward fine-tuning, and a bound on low-noise-only gain: PARTLY KNOWN (bound: NOT FOUND)
- Clark, Vicol, Swersky, Fleet, DRaFT, ICLR 2024, arXiv:2309.17400: backprop through last K steps only (DRaFT-K; LV for K=1).
- Domingo-Enrich, Drozdzal, Karrer, Chen, Adjoint Matching, arXiv:2409.08861: memoryless noise schedule is required because of the
  noise-sample dependence. Its "initial value function bias" discussion is the natural ancestor of a low-noise-only bound (未驗證:
  only the abstract opened; read the theory section).
- MixGRPO (window over early steps); TempFlow-GRPO (arXiv:2508.04324, weights early steps); Yan et al., "Do Less, Achieve More",
  arXiv:2605.15855 (listed CVPR 2026; early RL high-variance, late RL feeds hacking; adaptive window).
- Potaptchik, Lee, Albergo, "Tilt Matching", arXiv:2512.21829: exact tilting via velocity dynamics; abstract says nothing on timesteps.
- Liu et al., Flow-GRPO, arXiv:2505.05470: nothing on which timesteps in the abstract. AlignProp: full-chain backprop (withdrawn, see table).
- No theorem bounding low-noise-only gain by conditional reward variance was found.

### E. Reward hacking in diffusion/flow/audio RL (claimed cause, one line): KNOWN
- Zhang et al., TDPO, ICML 2024, arXiv:2402.08552: ignoring temporal inductive bias; critic primacy bias.
- Wang et al., GRPO-Guard, arXiv:2510.22319: shifted importance ratios, so clipping fails (differs across timesteps).
- Wang et al., Pref-GRPO, arXiv:2508.20751: pointwise scores plus normalisation give "illusory advantages".
- Zheng et al., DiffusionNFT, arXiv:2509.16117: forward-process method; no hacking cause on the abstract page (未驗證).
- Eyring et al., ReNO, NeurIPS 2024, arXiv:2406.04312: names hacking in reward fine-tuning; optimises noise instead; no mechanism in abstract.
- Liu et al., Flow-GRPO: reports little hacking. MixGRPO: attributes hacking to reward-model limits.
- Gao, Schulman, Hilton, "Scaling Laws for Reward Model Overoptimization", arXiv:2210.10760 (proxy vs gold; LLM).
- Music: Wang et al., "Rubric-Based Optimization for Text-to-Music Generation", arXiv:2610.03589: optimising one evaluator degrades others
  (search summary, 未驗證 beyond title/authors). Kim et al., TuneJury, arXiv:2606.17006: a search summary reports a reward-vs-fidelity
  trade-off (未驗證). Cideron et al., MusicRL, arXiv:2402.04229 (hacking content 未驗證). MR-FlowDPO arXiv:2512.10264 (未驗證).

### F. Residualised / decorrelated reward with first-order no-drift guarantee: PARTLY KNOWN
- Lamparth, Fein, Haupt, Hussing, Kochenderfer, "Reward Bias Substitution", arXiv:2605.27996, https://arxiv.org/html/2605.27996 :
  projection r - g*phi removes reliance at the audit distribution; shows this does not remove drift at the policy distribution, and
  that pressure moves to correlated proxies. **A reviewer will use this against a naive guarantee.** Appendices not read.
- Zhao et al., "Bias Fitting to Mitigate Length Bias of Reward Model in RLHF", arXiv:2505.12843: regress out length; empirical only.
- Kim, Oh, Lee, "Mitigating Length Bias in RLHF through a Causal Lens", arXiv:2511.12573: counterfactual augmentation; empirical only.
- Not found: prior use in diffusion/flow/audio fine-tuning, or the statement "zero Cov(feature, residual reward) under base => zero
  first-order drift". The latter follows at once from A, so claim it as a corollary, first order in eta, at the base distribution only.

## References (VERIFIED = a page confirming it was opened; venue only as that page states)
| Ref | Data | Status |
|---|---|---|
| Price 1970 | G. R. Price, "Selection and covariance", Nature 227:520-521, doi 10.1038/227520a0 | VERIFIED (Crossref) |
| Robertson 1966 | A. Robertson, "A mathematical model of the culling process in dairy cattle", Animal Production 8(1):95-108 | VERIFIED (Cambridge page). That it is the usual source of the "secondary theorem": 未驗證 beyond secondary mentions |
| Lande 1979 | R. Lande, "Quantitative genetic analysis of multivariate evolution, applied to brain:body size allometry", Evolution 33:402-416 | VERIFIED (Crossref) |
| Lande & Arnold 1983 | "The measurement of selection on correlated characters", Evolution 37(6):1210-1226 | VERIFIED (Crossref) |
| Schluter 1996 | D. Schluter, "Adaptive radiation along genetic lines of least resistance", Evolution 50(5):1766-1774 | VERIFIED (Crossref) |
| DDPO | Black, Janner, Du, Kostrikov, Levine, "Training Diffusion Models with Reinforcement Learning", arXiv:2305.13301 | VERIFIED (arXiv; ICLR 2024 venue 未驗證) |
| DiffusionNFT | Zheng, Chen, Ye, Wang, Zhang, Jiang, Su, Ermon, Zhu, Liu, "DiffusionNFT: Online Diffusion Reinforcement with Forward Process", ICLR 2026 (Oral, per arXiv comments), arXiv:2509.16117 | VERIFIED (id confirmed) |
| DPOK | Fan, Watkins, Du, Liu, Ryu, Boutilier, Abbeel, Ghavamzadeh, K. Lee, K. Lee, "DPOK: Reinforcement Learning for Fine-tuning Text-to-Image Diffusion Models", NeurIPS 2023, arXiv:2305.16381 | VERIFIED |
| Uehara et al. | Uehara, Zhao, Black, Hajiramezanali, Scalia, Diamant, Tseng, Biancalani, Levine, "Fine-Tuning of Continuous-Time Diffusion Models as Entropy-Regularized Control", arXiv:2402.15194, 2024 | VERIFIED |
| Adjoint Matching | Domingo-Enrich, Drozdzal, Karrer, R. T. Q. Chen, "...: Fine-tuning Flow and Diffusion Generative Models with Memoryless Stochastic Optimal Control", arXiv:2409.08861 | VERIFIED (ICLR 2025 seen only in search listing) |
| DRaFT | Clark, Vicol, Swersky, Fleet, "Directly Fine-Tuning Diffusion Models on Differentiable Rewards", ICLR 2024, arXiv:2309.17400 | VERIFIED |
| AlignProp | Prabhudesai, Goyal, Pathak, Fragkiadaki, "Aligning Text-to-Image Diffusion Models with Reward Backpropagation", arXiv:2310.03739 | VERIFIED. **Marked withdrawn (v3+), subsumed by arXiv:2407.08737** "Video Diffusion Alignment via Reward Gradients" (Prabhudesai, Mendonca, Qin, Fragkiadaki, Pathak): cite that, or v2 explicitly |
| Flow-GRPO | J. Liu, G. Liu, Liang, Li, J. Liu, Wang, Wan, Zhang, Ouyang, "Flow-GRPO: Training Flow Matching Models via Online RL", arXiv:2505.05470 | VERIFIED (NeurIPS 2025 seen only in search listing) |
| Biroli et al. | Biroli, Bonnaire, de Bortoli, Mézard, "Dynamical Regimes of Diffusion Models", Nature Communications 15, 9957 (2024), arXiv:2402.18491 | VERIFIED |
| Li & Chen | Marvin Li, Sitan Chen, "Critical windows: non-asymptotic theory for feature emergence in diffusion models", arXiv:2403.01633; ICML 2024 (PMLR 235) | VERIFIED (arXiv); venue from search listing |
| Sclocchi et al. | Sclocchi, Favero, Wyart, "A Phase Transition in Diffusion Models Reveals the Hierarchical Nature of Data", arXiv:2402.16991 | VERIFIED (journal version / PNAS 未驗證) |
| Raya & Ambrogioni | "Spontaneous Symmetry Breaking in Generative Diffusion Models", NeurIPS 2023, arXiv:2305.19693 | VERIFIED |
| Georgiev et al. | Georgiev, Vendrow, Salman, Park, Madry, "The Journey, Not the Destination: How Data Guides Diffusion Models", arXiv:2312.06205 | VERIFIED |
| Dieleman | S. Dieleman, "Diffusion is spectral autoregression", blog, 2 Sep 2024, sander.ai/2024/09/02/spectral-autoregression.html | VERIFIED |
| Rissanen et al. | Rissanen, Heinonen, Solin, "Generative Modelling With Inverse Heat Dissipation", arXiv:2206.13397 | VERIFIED (ICLR 2023 未驗證) |
| ACE-Step | Gong, Zhao, Wang, Xu, Guo, "ACE-Step: A Step Towards Music Generation Foundation Model", arXiv:2506.00045, 2025 | VERIFIED |
| ACE-Step 1.5 | Gong, Song, Zhao, Wang, Xu, Guo, Yang, "ACE-Step 1.5: Pushing the Boundaries of Open-Source Music Generation", arXiv:2602.00744, 2026 | VERIFIED |
| TuneJury | Y. Kim, J. Lee, Xia, Ma, Koo, Saito, Mitsufuji, Donahue, "TuneJury: An Open Metric for Improving Music Generation Preference Alignment", arXiv:2606.17006, 2026 | VERIFIED |
| Music Arena | Y. Kim, Chi, Angelopoulos, Chiang, Saito, Watanabe, Mitsufuji, Donahue, "Music Arena: Live Evaluation for Text-to-Music", NeurIPS 2025 Creative AI Track, arXiv:2507.20900 | VERIFIED |

## What a reviewer would say we must cite
1. Wang et al. 2611.03244 and Soubki et al. 2611.14683 (Price / covariance forecasting of drift): mandatory, and state the difference.
2. Lamparth et al. 2605.27996 (limits of projecting out a bias) if we propose residualised reward.
3. MixGRPO hybrid inference (and its ref. [50]) for timestep-gated use of the tuned model.
4. DRaFT, Adjoint Matching, TempFlow-GRPO, Reward Score Matching, ReCAST for "which timesteps matter".
5. Gao et al. (overoptimisation), TDPO, GRPO-Guard, Pref-GRPO for hacking in this area.
6. Price 1970, Robertson 1966, Lande 1979, Lande & Arnold 1983 for the selection identity; Biroli / Li & Chen / Sclocchi / Raya for critical windows.

## To do before submission
- Read in full: 2611.03244, 2611.14683, Adjoint Matching theory section, Reward Score Matching Cov(r|x_t) part, MixGRPO ref. [50].
- Several 2026 preprints are recent and still revising; re-check versions at submission time.
