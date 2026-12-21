# Expr4 Phase 3: Efficient and Robust Reward Optimization

## 1. Objective
Implement and run a controlled comparison of M3-only, mean ensemble, and worst-case ensemble rewards for ACE-Step 1.5 DiffusionNFT LoRA fine-tuning. Improve optimization stability using a modest multi-prompt batch and conservative reference regularization. Minimize GPU time. Do not perform broad hyperparameter sweeps.

## 2. Audit before implementation
Inspect the existing Expr4 repository, Phase 2 report, configs, checkpoints, split manifests, and M3 inference interface. M3 source repository, if needed: https://github.com/Guanymsl/Robust_RM. Reuse the exact existing M3 weights and preprocessing. Do not substitute a different model silently. Verify actual checkpoint paths, permissions, model licenses, and dependency compatibility. Do not invent missing artifacts. Record git commit, resolved config, model revisions, GPU, and software versions. Preserve existing results and branches; implement in a separate branch or isolated directory. Do not overwrite original checkpoints.

Audit the existing multi-prompt/EMA branch if available. Specifically check read-only decoder_dtype assignment, reset_policy silently ignoring architecture/config overrides, merge conflicts, and raw/EMA checkpoint loading. Verify the actual model configuration rather than trusting CLI flags. Fix only relevant bugs. If required artifacts are missing, stop and report the blocker.

## 3. Experimental arms
- B0: existing ACE-Step 1.5 Base.
- B1: existing DDPO + M3.
- B2: existing original DiffusionNFT + M3.
- B3: existing stable DiffusionNFT + M3 (select using prior validation only; record exact checkpoint/config).
- R0: new DiffusionNFT + normalized M3.
- R1: new DiffusionNFT + mean(M3, Audiobox).
- R2: new DiffusionNFT + min(M3, Audiobox).

Only train R0/R1/R2. Initialize each independently from the same Base and identical LoRA initialization seed. Never initialize one arm from another. R3 Audiobox-only and additional seeds are optional, not authorized for the initial run. Existing baselines may be reused only if their test manifest, generation settings and evaluation implementation match; otherwise regenerate or clearly label non-comparable results.

## 4. Dataset
Reuse exact existing MusicCaps instrumental splits: train 200, validation 20, test 100. Preserve prompt IDs, split hashes and generation settings. No test data for calibration, tuning, stopping, or checkpoint selection. Use 20 preselected prompts for human evaluation, with no selection based on observed scores. Duration 10 seconds.

## 5. Reward models and calibration
M3: existing frozen checkpoint. Audiobox Aesthetics: official https://github.com/facebookresearch/audiobox-aesthetics and https://huggingface.co/facebook/audiobox-aesthetics. Verify official API, input sample rate, checkpoint, license, and CE/PQ output semantics. Use official preprocessing; do not invent an API. Both RMs in eval/inference mode, no gradients. CE=Content Enjoyment, PQ=Production Quality. Do not use CU or PC.

Use cached Base-generated training-split audio (prefer 200 clips, one per train prompt; generate only missing clips). Use the same calibration clips for all arms. Compute fixed population mean and std (ddof=0) for M3, CE, PQ. z_k=(r_k-mu_k)/max(std_k,1e-6). AB_raw=(z_CE+z_PQ)/2. Compute its own fixed mean/std on the same calibration set; z_AB=(AB_raw-mu_AB)/max(std_AB,1e-6). Save calibration manifest, raw scores, statistics and checkpoint identifiers. If any score is nonfinite or near constant, investigate before training. No per-update recalibration or reward clipping unless already required by the original NFT advantage mapping; log that mapping explicitly.

R0=z_M3; R1=(z_M3+z_AB)/2; R2=min(z_M3,z_AB). Compute scalar aggregation per clip BEFORE advantage normalization. R0 need not run Audiobox on every training rollout; evaluate it at checkpoints. For R1/R2 log all raw and normalized component scores. Do not treat CE and PQ as independent ensemble members. Do not use CLAP as a training reward.

## 6. Stage 0: offline evaluation
Reuse available Base, DDPO, NFT hacking candidates, NFT collapse candidates, and stable NFT audio. Score clean audio and paired LPF 4/6/8 kHz, Gaussian noise and MP3 variants using M3, CE, PQ, R1 and R2. Reuse existing corruption files where possible; otherwise record exact corruption settings and use loudness-matched LPF comparisons. Do not assume every mild LPF is perceptually worse. Use matched prompt/audio IDs and report paired deltas, confidence intervals, score correlations, and representative examples. Distinguish suspected hacking (proxy rises while independent quality declines) from collapse (quality declines without demonstrated proxy gain). Do not claim human preference without labels. If Audiobox is nonfunctional, constant, or fails to distinguish obvious severe degradation, stop before expensive RL and report findings. If mild LPF findings are ambiguous, report them rather than silently choosing another reward.

## 7. Training configuration
- Backbone: exact existing ACE-Step 1.5 Base; frozen reference.
- Algorithm: existing validated DiffusionNFT objective; beta=1.0.
- AdamW LR=4e-5; retain existing optimizer betas, weight decay, gradient clipping, scheduler and timestep weighting unless incompatible; record resolved values. No new sweep.
- Reference coefficient c_ref=1.0, applied to existing velocity MSE reference loss with original reduction and weighting. No additional KL penalty. Do not confuse reference MSE with exact KL or KL-PaSST.
- LoRA rank=8, alpha=8, same target modules and initialization scheme as original.
- BF16 model compute, FP32 reward/advantage statistics and loss reductions where practical. Preserve original optimizer precision. Verify finite gradients.
- 4 distinct prompts per optimizer update; 4 rollouts per prompt; 16 clips total. 50 inference steps, 4 training timesteps per clip, CFG=1.0, 10s audio. Preserve original sampling shift, timestep selection, NFT target construction, old-policy refresh semantics, and advantage-to-NFT mapping. Verify them against actual code.
- 50 optimizer updates per arm, seed 42, 800 rollouts and 3200 sample-timestep terms per arm.
- EMA enabled, decay 0.99 per optimizer step (proposed default, not a reproduced Rubric setting); initialize from initial trainable LoRA weights, update only after actual optimizer steps. Save raw and EMA weights separately. Do not silently replace rollout policy with EMA. Evaluate EMA as primary new-arm checkpoint, also report raw at final checkpoint.
- Checkpoint and validation every 10 optimizer updates; also validate at update 25 for pilot decision.

## 8. Multi-prompt update implementation
For each update:
1. Select four training prompts using a deterministic shared schedule across arms; generate four clips per prompt from the same pre-update rollout policy. Use matched rollout seeds where feasible.
2. Score all 16 clips using the arm's scalar reward. Compute per-prompt mean mu_p and a single population std over all 16 scalar rewards (not four independent group stds). A[p,i]=(R[p,i]-mu_p)/max(std_batch,1e-6). If all rewards are constant, skip the zero-signal update or handle explicitly and log it; do not fabricate signal.
3. Feed advantages through the original NFT advantage mapping, preserving its required range/clipping. Log raw and mapped advantage distributions.
4. Compute existing NFT objective plus c_ref * reference velocity MSE over 16 clips x 4 timesteps. Reference is frozen and evaluated without gradients on matching inputs.
5. Use microbatching/gradient accumulation if necessary. Normalize gradients by the full effective batch/term count, respecting original weighting; do not sum unnormalized microbatch means. No optimizer step between prompts. Verify equivalence to a full-batch update on a small deterministic test.
6. Perform exactly one optimizer step, then one EMA update. Keep counters for rollouts, backward calls, sample-timestep terms, and optimizer steps separate.

## 9. Smoke test and staged execution
Before training, verify calibration, audio integrity, frozen parameters, optimizer parameter list, actual LoRA configuration, reference loss scaling, finite gradients, EMA update, save/load, and resume. Confirm 4 prompts and 16 clips contribute to each optimizer update. Confirm all arms start from identical weights. Run 5 updates per arm; if valid, resume the same run to 25, then to 50. No restarting from scratch without a documented reason. If NaN/Inf, OOM, invalid audio, or severe validation collapse occurs, stop affected arm and diagnose. Use microbatching/offloading for OOM before changing effective batch. Do not automatically change LR/reference/EMA per arm. If a common config change is necessary, report and request approval before restarting all arms. If reward barely moves, report; do not silently lower reference coefficient. No automatic extra runs.

## 10. Evaluation
Validation: same fixed 20 prompts and paired generation seeds, at Base, updates 10/20/25/30/40/50 (as reached). Log M3, CE, PQ, ensemble scores, CLAP, FAD, KL-PaSST, spectral centroid/rolloff, reference deviation, gradient norm, reward/advantage std, wall time and peak VRAM. FAD on small validation set is noisy; do not treat it as a precise estimate.

Primary final checkpoint: update 50 EMA for all completed new arms, or clearly mark stopped arms. Secondary validation-selected checkpoint: apply the same predefined rule to all arms, using only validation (prefer higher M3/AB with no obvious independent metric deterioration); record exact rule before examining test results. Do not cherry-pick test checkpoints. Evaluate final raw weights separately. Test on exact existing 100 prompts with identical generation/evaluation protocol across all comparable arms. Report raw metric values and paired deltas versus Base and R0. Use the existing metric implementations, paired prompt bootstrap where appropriate, and recompute distribution-level metrics within bootstrap resamples. One training seed is a pilot, not evidence of across-seed robustness.

Human evaluation: generate blinded, randomized audio for 20 fixed prompts, primarily compare Base, R0, R1, R2; include existing DDPO/NFT only if budget permits. Save hidden mapping separately. Ask raters for preference, audio quality and prompt alignment, allow ties. Do not invent human scores or claim completed listening before labels arrive.

## 11. Interpretation
- B2 vs R0: combined recipe change, not isolated causal evidence for batch size, LR, EMA, or reference strength. Different update counts also matter.
- B3 vs R0: compare against existing stable recipe; document remaining confounds.
- R0 vs R1: mean ensemble effect under fixed training recipe.
- R0 vs R2 and R1 vs R2: conservative aggregation effect.
- M3 and Audiobox are optimized metrics, not independent quality evidence. CLAP may share features with M3, so it is not fully independent either. Use FAD, KL-PaSST and human judgments as complementary evidence.
- Do not equate a low-pass score bias with proven human preference failure, or collapse with proven reward hacking. Do not claim the Rubric paper recipe has been replicated.

## 12. Deliverables
Create a separate phase3 directory with resolved configs for R0/R1/R2, calibration.json and manifest, offline_reward_scores.csv, offline_report.md, training logs, checkpoints (raw/EMA), validation_metrics.csv, test_metrics.csv, per_sample_scores.csv, blind evaluation manifest and private key, plots, README with exact commands, and final_report.md. Include failures, missing dependencies, deviations, elapsed time, GPU usage, and reproducibility limitations. Preserve previous results. Use existing project conventions where possible.

## 13. Budget and execution policy
Initial budget: three arms x 50 updates = 150 optimizer updates, 2400 training rollouts, 9600 sample-timestep terms, excluding calibration/validation/test. Do not run R3, additional seeds, broad sweeps, backbone changes, longer clips, or full Rubric replication without approval. Prioritize offline validation and the three controlled arms. Report measured throughput after smoke test and estimated remaining runtime. If compute budget is insufficient, stop at the same pilot budget for all arms where possible and report incomplete status. Never fabricate results.

## 14. Mandatory standardized figures and tables
Generate all figures automatically from saved CSV files using a single reproducible `plot_results.py` script (Matplotlib). Do not hand-edit plots or fabricate missing values. Use a consistent white background, DejaVu Sans, 10 pt axis labels, 9 pt ticks/legends, 1.8 pt lines, light horizontal grid, and tight layout. Use a fixed purple/yellow palette with distinct markers: B0 gray #777777, B1 blue-gray #607D8B, B2 muted red #B65C62, B3 slate #52677D, R0 dark purple #563D7C (circle), R1 gold #D5A526 (square), R2 violet #9B78C6 (triangle). Keep model order B0, B1, B2, B3, R0, R1, R2 in every figure/table. Use dashed horizontal Base reference lines where relevant. Never use dual y-axes. Export each figure as PDF and PNG (300 dpi), with identical content, under `figures/`. Use 7.2-inch width for multi-panel figures, 3.5-inch width for single-panel figures; choose height to avoid overlap. All labels in English. No smoothing by default; show actual checkpoints. Use 95% paired bootstrap CIs where valid, label their source, and never present single-seed prompt uncertainty as training-seed variability. Missing/incomparable results must be NA, not zero. Clearly distinguish raw and EMA; primary plots use EMA for new arms and explicitly identify existing baseline weight type.

Required figures (fixed filenames):
1. `fig01_offline_corruption`: paired reward deltas (corrupted minus clean) for M3, Audiobox CE, PQ, calibrated AB, R1 and R2; LPF cutoff, noise and MP3 grouped by corruption; 95% paired CIs; separate source groups when available. Include sample counts.
2. `fig02_offline_model_scores`: distributions of calibrated M3, AB, R1 and R2 across existing Base/DDPO/NFT hacking candidates/NFT collapse candidates/stable NFT. Use boxplots with individual points where practical; distinguish candidate labels from verified human judgments.
3. `fig03_reward_curves`: validation M3, CE, PQ, calibrated AB, R1 and R2 in six panels, x=optimizer updates, common R0/R1/R2 colors; score all arms with the same evaluation reward definitions. Do not compare each arm's own objective as though it were the same metric.
4. `fig04_quality_curves`: CLAP, FAD, KL-PaSST vs optimizer updates, three panels, Base reference and actual validation checkpoints. Mark higher/lower-is-better in axis labels.
5. `fig05_training_stability`: reference velocity MSE, gradient norm, NFT loss, weighted reference loss, batch reward std, and advantage std vs optimizer updates. Log-scale only where appropriate and label it. Plot per-update values; do not silently discard failed updates.
6. `fig06_final_test_metrics`: separate panels for M3, CE, PQ, CLAP, FAD, KL-PaSST across all comparable arms, with CIs where valid. No shared numeric scale across metrics. Include sample counts and checkpoint type in caption/metadata.
7. `fig07_reward_quality_tradeoff`: scatter of validation M3 versus CLAP and M3 versus FAD, colored by arm, labeled by checkpoint update; optionally connect chronological points. This is descriptive, not proof of hacking.
8. `fig08_spectral_diagnostics`: spectral centroid and rolloff distributions on matched test clips, plus paired LPF reward response if available. Record rolloff definition and audio preprocessing.
9. `fig09_human_preference`: only after actual labels arrive; win/tie/loss fractions and counts for each comparison, with uncertainty accounting for prompt/rater dependence where feasible. Otherwise omit and mark pending.

Required tables: save machine-readable CSV plus matching Markdown tables under `tables/`, with stable columns, full precision in CSV, 3 decimals in display (FAD 2 decimals, time/VRAM 2 decimals), and NA for missing values. Include metric direction in display headings. Do not bold a best value when comparisons are invalid or missing.
- `table01_training_config`: arm, backbone, reward, seed, prompts_per_update, samples_per_prompt, inference_steps, training_timesteps, lr, reference_coefficient, nft_beta, lora_rank, lora_alpha, precision, ema_decay, planned_updates, actual_updates, rollouts, checkpoint_type.
- `table02_offline_robustness`: source, corruption, severity, metric, n_pairs, clean_mean, corrupted_mean, paired_delta, ci_low, ci_high.
- `table03_validation_metrics`: arm, seed, update, checkpoint_type, n_prompts, m3, ce, pq, ab_z, r1, r2, clap, fad, kl_passt, spectral_centroid_hz, spectral_rolloff_hz.
- `table04_final_test_metrics`: arm, seed, checkpoint_update, checkpoint_type, n_prompts, m3, ce, pq, ab_z, r1, r2, clap, fad, kl_passt, comparability_status. Primary table uses fixed final checkpoint; secondary validation-selected/raw results in separate tables.
- `table05_paired_deltas`: arm, comparator, metric, n_prompts, delta, ci_low, ci_high, ci_method. Comparators Base and R0; distribution-level metrics recomputed per bootstrap resample.
- `table06_compute_budget`: arm, status, optimizer_updates, rollouts, sample_timestep_terms, training_wall_hours, reward_inference_hours, evaluation_wall_hours, peak_vram_gib, gpu_model, failure_reason. Define timing categories to avoid double counting.
- `table07_human_preference`: comparison, n_prompts, n_raters, n_judgments, wins, ties, losses, win_rate, ci_low, ci_high; only actual labels.

Produce `figures/README.md` mapping each figure to input CSV, metric definitions, checkpoint type, CI method and exact regeneration command. Include figures and tables in `final_report.md` using relative paths. Run plotting after offline evaluation, pilot, and final evaluation using available data; clearly mark incomplete outputs. Plotting must not trigger additional model training or generation. Prioritize figures 1, 3, 4, 5, 6 and tables 1–6 if time is limited.
