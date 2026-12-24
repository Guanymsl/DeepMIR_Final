# Expr4 extension — pre-registration (frozen before any extension result exists)

- Written 2026-12-17T04:10Z. The 48-h research window starts at 2026-12-17T03:48Z.
- Scope: `EXPR4_EXTENSION_ROADMAP.md`, plus the user's 48-h directive of 2026-12-17.
- Expr4 itself (`expr4/results/`, `$EXPR4_ROOT/{data,runs,outputs,eval,results,blind_test}`) is read-only for every extension.
- Any change to this file after the first extension result exists is logged at the bottom, with its time and reason.

## 0. Rules shared by every experiment

- **Experiment records.** Each experiment has its own ID, its own config `expr4/ext/experiments/<ID>.yaml`, and its own
  output folder `$EXPR4_ROOT/ext/<ID>/` holding `resolved_config.yaml`, `STATUS.json`, logs and results.
- **Test and holdout are off limits.**
  - The Expr4 test set (100) and the human-eval 20 are never used for any extension experiment or decision.
  - The frozen holdout of the earlier research is never opened.
- **Dev set D100.**
  - **Source:** up to 100 MusicCaps rows from the train-side pools.
  - **Same tests as Expr4 test:**
    - the `expr4_filter_v1` text filter;
    - the reference checks: decode, HTDemucs vocal thresholds 0.20 global / 0.45 window, quality.
  - **Exclusions:**
    - every YouTube id already in Expr4 train, val, test or human;
    - every pool the Expr4 data stage excludes.
  - **Order:** fixed, by `seed_for("expr4x_dev", ytid)`. Candidates are taken in that order until 100 pass.
  - **If fewer than 100 pass:** all of them are used, the count is recorded, and the thresholds are never loosened.
  - **Lock:** `LOCK_dev.json`, written before anything is generated.
  - D100 has a 10-s reference per prompt, so FAD and KL-PaSST can be computed.
  - **V20** (the Expr4 validation set) remains the training-time monitor.
- **Dev evaluation protocol EVD.**
  - **Per clip:**
    - M3 (frozen, raw caption);
    - CLAP and KL-PaSST, using exactly the Table-1 protocol of `eval.py`;
    - spectral features (`eval.py` definitions): centroid, rolloff85, hf_ratio, bw30;
    - peak, RMS and a silence flag.
  - **Per set:**
    - FAD-VGGish against the D100 references, with a prompt bootstrap CI (1000 resamples);
    - means with 95% bootstrap CIs;
    - paired differences against a stated control, with CIs.
  - **Generation:** `seed_for("expr4x_gen", prompt_id, k)`. The seed is identical across models, CFG values and step
    counts, so every comparison is paired. Single-clip evaluations use k = 0.
  - **Sampler:** the formal one (50 steps, shift 1.0, CFG 1.0, `[Instrumental]`, 10 s), unless the experiment varies it.
- **Diversity.** For a prompt with K ≥ 2 clips: the mean pairwise `1 − cos` between CLAP audio embeddings of its clips,
  averaged over prompts.
- **Hardware.**
  - The GPU is recorded for every job.
  - Every family compared directly with the Standard runs uses controls generated on the same GPU type: X01 on the RTX
    5090, X01b on the RTX 5070 Ti.
  - Wall time is compared only within one GPU type.
- **Training variants.**
  - **Shared settings:** every variant starts from Base and the Expr4 LoRA initialisation (the LoRA A init uses the
    training seed). Train prompts, rollout seeds, timestep draws, optimizer and validation all match the formal run,
    except the one factor that is changed.
  - **Training seed s:**
    - s = 42 reproduces the formal schedule exactly.
    - Any other s salts the rollout seeds `seed_for("expr4_train", "s<s>", round, k)`, the timestep draws, and the LoRA A
      init.
    - Validation seeds never change.
  - **Evaluation:** each variant is scored by EVD on D100 at its final checkpoint, on the same node right after
    training. V20 M3 is logged at its checkpoints.
- **Comparisons are fixed in advance.**
  - Each variant is compared with the Standard run of the same method and the same GPU type (formal s42; s43 and s44
    when they exist).
  - A variant "beats Standard" only if its EVD effect lies outside the Standard seed range and its paired CI excludes 0.
    With fewer than 3 Standard seeds, the result is reported as single-seed exploratory.
- **Reporting.** Everything below is reported, negative or failed results included. Post-hoc analyses are labelled
  exploratory.

## 1. Inference and diagnostic experiments (no training)

| ID | Contents | Primary pre-registered comparison |
|---|---|---|
| X00_devset | Build D100 and LOCK_dev; cache CLAP/VGGish/PaSST/M3 features of the D100 references | n, check pass rates |
| X01_cfg_1v7 | {base, ddpo_u200, nft_u200} × CFG {1, 7} × D100 × k0 (600 clips), RTX 5090; checks that CFG really runs (unconditional branch evaluated, 2 × DiT calls, output ≠ CFG 1) | per model, CFG 7 − 1 on CLAP, KL, FAD, M3, centroid; RL − base at each CFG |
| X01b_ctrl_5070 | {base, ddpo_u200, nft_u200} × CFG 1 × D100 × k0 on the RTX 5070 Ti; cross-GPU max diff vs X01 recorded | control for 5070 Ti training variants |
| X02_cfg_grid | CFG {2, 3, 5, 9} × 3 models × D100 (1200); diversity subset: first 20 of D100 × k1–3 × CFG {1, 3, 7} × 3 models | dose–response curves; diversity vs CFG |
| X03_steps | steps {10, 20, 30, 100} × 3 models × CFG 1 × D100 (1200), with time per clip | quality–time Pareto per model |
| X04_lcurve | ddpo and nft checkpoints r050, r100, r150 × D100 × CFG 1 (600) | metric trajectory over rounds 0–200 (r000 = base, r200 from X01) |
| X05_m3probe | Perturbations of the D100 references and the X01 base CFG-1 clips: identity; low-pass {8k, 6k, 4k, 2k, 1k, 500} Hz; high-pass {200, 1k} Hz; gain −20 / −6 dB; peak-normalise to −1 dBFS; keep the first {7.5, 5, 2.5} s with zeros after; all zeros; white noise at SNR {30, 10, 0} dB; pure white noise at −20 dBFS; time reversal. Each scored with M3 and CLAP. | M3(perturbed) − M3(identity), paired, per condition; same for CLAP |
| X06_bonpool | {base, ddpo_u200, nft_u200} × first 50 of D100 × k0–31, CFG 1 (4800 clips); every clip gets M3, CLAP, spectral, and VGGish/PaSST embeddings | Best-of-N for N ∈ {1, 2, 4, 8, 16, 32}, selected by M3: independent metrics vs N; order-statistics prediction `F(r)^N` vs measured; RL vs BoN at equal generation cost |
| X07_m3uncert | If M3 has dropout: MC dropout with T = 16 (frozen BatchNorm, eval mode for everything else) on the X06 pool, the D100 references and the X05 probes. If it has none: N/A, recorded. | calibration: does σ predict \|M3 − rank-consistent truth\|; the "truth" proxy is defined in MATH §5 |
| X08_gradbank | Fixed-state gradient bank. States (method, θ): (DDPO, θ0), (DDPO, ddpo_u200), (NFT, θ0), (NFT, nft_u200). First 32 formal train prompts × 16 samples, M3 rewards. Per-sample LoRA gradient components (DDPO: ∇Σlog p over the formal 4 timesteps, ∇KL; NFT: ∇L⁺, ∇L⁻, ∇ref, with θ_old = θ). Stores the exact Gram matrix plus a CountSketch(16384) per component. | gradient SNR vs G; per-estimator SNR (Study 2); DDPO-vs-NFT SNR ("why DDPO barely moves") |

## 2. Training variants (200 rounds, G = 4, formal settings unless stated)

Priority runs top to bottom within each lane. Lane 1 (RTX 5070 Ti) holds most training. Lane 0 (RTX 5090) runs X00–X08
first, then takes training items.

| ID | Method | Change (only this) | Question |
|---|---|---|---|
| T01, T02 | DDPO | seed 43, 44 | seed variance (B8) |
| T03, T04 | NFT | seed 43, 44 | seed variance; does the reward hacking replicate? |
| T05, T06 | NFT | lr 1e-5, 4e-5 | does a smaller lr avoid the collapse (B1)? |
| T07, T08, T09 | NFT | reference_coefficient 1e-2, 1e-1, 1 | does a real reference constraint prevent low-pass drift (B6)? |
| T10 | NFT | old-policy decay none (θ_old ← θ each round) | the role of the EMA old policy |
| T11, T12 | DDPO | lr 2e-3, 6e-3 | is DDPO simply under-stepped (B1)? |
| T13 | DDPO | kl_beta 0 | is the KL term what holds DDPO back? |
| T14 | DDPO | train_timesteps_per_sample 16 | more likelihood terms per clip |
| T15, T16 | DDPO | G = 8 / 100 rounds; G = 16 / 50 rounds (800 rollouts) | Study 1, fixed rollouts |
| T17, T18 | NFT | G = 8 / 100; G = 16 / 50 | Study 1, fixed rollouts |
| T19, T20 | DDPO, NFT | G = 8 / 200 rounds (1600 rollouts) | Study 1, fixed rounds |
| T21, T22 | DDPO, NFT | G = 2 / 400 rounds (prompt order repeated) | Study 1 |
| T23, T24 | DDPO, NFT | G = 32 / 25 rounds | Study 1 |
| T25, T26 | DDPO, NFT | advantage = shrink (κ = 4) | Study 2 |
| T27, T28 | DDPO, NFT | advantage = rank | Study 2 |
| T29, T30 | DDPO, NFT | adaptive G (two-stage, 800-rollout budget) | Study 4 |
| T33 | NFT | adaptive reference coefficient (dual, δ = 0.05) | Study 6 |
| T34 | DDPO | lr 2e-3 + adaptive KL β (dual, δ_KL = 0.01) | Study 6, paired with T11 |
| T35, T36 | DDPO, NFT | prompt sampling: uniform with replacement | Study 7 control |
| T37, T38 | DDPO, NFT | prompt sampling: difficulty, with importance weights | Study 7 |
| T39, T40 | DDPO, NFT | prompt sampling: learning progress (no IW; objective shift reported) | Study 7 |
| T31, T32 | DDPO, NFT | uncertainty-aware reward (LCB, κ = 1) | Study 5. **Pending:** runs only if X07 shows calibrated uncertainty |

### Estimator and rule definitions (fixed)

**Advantage estimators.** Notation: G rewards per group; R̄ the group mean; s² the population variance; s²ᵤ the unbiased
variance. ε = 1e-4; the result is clipped to ±5.

| Name | Advantage |
|---|---|
| group_std (formal) | `(R − R̄) / (s + ε)` |
| pooled | `(R − R̄) / (σ_pool + ε)`. σ²_pool is the running mean of the per-round population variances over every round so far, the current one included. |
| shrink | `(R − R̄) / (σ̂ + ε)`, with `σ̂² = (κ σ²_pool + (G − 1) s²ᵤ) / (κ + G − 1)` and κ = 4 (conjugate-prior posterior mean). |
| rank | `(rank − (G + 1)/2) / sqrt((G² − 1)/12)`; ties get average ranks. |
| loo, robust | offline only. loo: `R − mean_{j≠i} R`, scaled by σ_pool. robust: `(R − median) / (1.4826·MAD + ε)`. |

NFT maps any estimator through the same `r = clamp(0.5 + clip(A, −5, 5)/10, 0, 1)`.

**Adaptive G (two-stage).**
1. Draw 2 samples.
2. Expand by 6 more (G = 8) if `|R1 − R2|` is at least the running median of the previous rounds' `|R1 − R2|`. The
   first 10 rounds always expand.
3. Use group_std on the realised group.
4. Stop at 800 rollouts. Prompts go in the formal order, then repeat. At most 400 rounds.

**Adaptive reference (dual).**
- **NFT:** `c ← clip(c · exp(0.1 (D − δ)/δ), 1e-4, 10)`, updated every round from c₀ = 1e-4. D is the 20-round mean of
  the logged `‖v_θ − v_ref‖²` guard quantity; δ = 0.05.
- **DDPO:** the same update for β, from β₀ = 0.04 with bounds [1e-3, 10]. D is the 20-round mean of the logged KL;
  δ = 0.01.

**Prompt sampling** (200 rounds, drawn from the 200 train prompts with replacement, sampler RNG `seed_for("expr4x_ps", round)`):

| Name | Sampling probability p_i |
|---|---|
| uniform | 1/200 |
| difficulty | 0.8 · softmax(−μ_i / τ) + 0.2 · uniform |
| progress | 0.8 · softmax(\|μ_i,last − μ_i,prev\| / τ_p) + 0.2 · uniform |

- **Difficulty statistics:**
  - μ_i is the prompt's EMA mean reward, with weight 0.5 on the newest round; an unseen prompt takes the global mean.
  - τ is the running global reward std.
- **Progress statistics:**
  - The progress term uses the prompt's last two visit means; an unseen or once-seen prompt takes the 90th percentile.
  - τ_p is the running std of the progress term.
- **Importance weights** (difficulty only): `w = (1/200)/p`, clipped to [0.2, 5] and normalised to mean 1 within the run.

**Uncertainty LCB** (only if run): `R' = μ_MC − κ σ_MC`, with T = 8 passes and κ = 1.

## 3. Order and gates

**Gates**
- A GPU smoke item `XS_smoke` gates everything: tiny versions of every type on the real models.
- X01–X08 depend on X00, except X08, which needs neither the dev set nor X00.
- Training items depend on XS_smoke and X00_devset. Each job trains, then runs EVD on its own node.

**Lane 0 (RTX 5090):** XS_smoke → X00 → X01 → X05 → X04 → X08 → X02 → X03 → X06 → X07 → training overflow.

**Lane 1 (RTX 5070 Ti):** XS_smoke-train → T03, T05, T07, T01, T11, X01b, T13, T14, T06, T08, T04, T02, T12, T09,
T10, then Study 1, 2, 6, 4, 7.

**Second wave:** Combined Optimized DDPO / NFT (P4), extra seeds of any variant that beats Standard, and training CFG
(P3, only after the compatibility proof) are planned once wave-1 evidence exists. Every such plan is written here as an
amendment before its first result.

## Amendments
- **A1 (2026-12-17T05:00Z, before any extension result).** Four same-seed replicates of the formal training, to be
  queued first (the user asked for a real job immediately; they need no new code).
  - **Runs:**
    - `R01_nft_rep5070` and `R02_ddpo_rep5070` on the RTX 5070 Ti, the formal GPU type;
    - `R03_nft_rep5090` and `R04_ddpo_rep5090` on the RTX 5090.
  - **Setup:** each run uses `run.py --stage train` with the formal bundle and config (seed 42), in its own root holding
    a byte copy of the formal data.
  - **Pre-registered questions:**
    1. Does the NFT M3 rise and spectral collapse replicate (validation M3 at round 200 > −0.6 and validation
       centroid at round 200 < 1000 Hz)?
    2. Does DDPO stay flat (|ΔM3_val| < 0.2)?
    3. Run-to-run variance at a fixed seed: per-round reward correlation with the formal run, and the
       validation-metric differences. Same GPU type (R01/R02) vs the other type (R03/R04).
  - **EVD:** each replicate is scored on D100 (EVD) once the dev set exists. Separate items, added in wave 24b.
- **A2 (2026-12-17T15:30Z, before any T or X09 result; user authorization of 2026-12-17).**
  - **Hardware:** ws2 (RTX 5070 Ti) is down. Every training variant runs on the RTX 5090 (lane 0; phase 24f). Each
    variant is compared with the Standard runs of the same GPU type: R03 / R04 (s42 on the 5090) plus T01–T04 (s43 / s44).
    X01b, R01 and R02 stay on the RTX 5070 Ti and run when the node is back.
  - **New training variants (200 rounds, G = 4, formal settings except the one change; EVD as in section 0):**

    | ID | Method | Change (only this) | Question |
    |---|---|---|---|
    | T41 | NFT | reference_coefficient 0 | does removing the (already weak, 1e-4) reference term change anything (B6)? |
    | T42 | NFT | reference_coefficient 1e-3 | the step between the formal 1e-4 and T07's 1e-2 (B6) |
    | T43 | NFT | train_timesteps_per_sample 16 | more likelihood terms per clip, NFT (pairs with T14) |
    | T44 | DDPO | train_timesteps_per_sample 8 | timesteps-per-clip dose (4 formal, 8, 16 = T14) |
    | T45 | NFT | train_timesteps_per_sample 8 | timesteps-per-clip dose, NFT |
  - **X09_rep_evd:** EVD of R03 (nft) and R04 (ddpo) at u200: D100 × CFG 1 × 50 steps × k0 (200 clips), compared with
    X01's formal u200 clips (same GPU type).
  - Lane-0 order: the moved items keep their priorities; T41–T45 and X09 run after T40, before X99b.
