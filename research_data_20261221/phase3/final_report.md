# Expr4 Phase 3: final report (R0 / R1 / R2, DiffusionNFT on ACE-Step 1.5 Base)

Written 2026-12-21 (data snapshot 13:26Z). Governing documents: `docs/PHASE3_SPEC_TEAMMATE.md` (spec),
`docs/PHASE3_PREREG.md` (prereg, amendments A1–A4), `docs/IMPLEMENTATION_P3.md`, `docs/MATH_CHECKS_P3.md`. The
conclusions below come from `docs/P3_THREE_SEED_RESULTS_20261221.md` and `docs/P3_S42_TEST_RESULTS_20261221.md`. This
report does not go beyond them. All numbers in the tables and figures are generated from the saved run records (§8).

**Status.**
- All automated Phase 3 items are complete. That covers calibration, R0/R1/R2 × seeds 42/43/44 × 50 updates, in-chain
  validation, lane-1 raw/EMA analysis, the 100-prompt test, and the test statistics.
- Phase 3 human evaluation has **not** been run, and no labels exist (table07 / fig09 pending; §6).

## 1. Summary

- **Primary weights (EMA u50).** At the spec budget (50 updates, LR 4e-5, c_ref 1, EMA 0.99), every arm stays
  non-inferior to Base in all three seeds, with no independent quality gain in the quality-gate sense. The only
  replicated independent-metric change is tiny: R0 ΔKL-PaSST −0.0047 (§3.3). The quality-gate label is NONINF in 8 of
  9 arm-seeds and PASS in one (R0, seed 42). NONINF is non-inferiority under the preregistered bounds,
  **not** equivalence.
- **The seed-42 R0 PASS is not robust.** It came from a small independent improvement and did not recur as a PASS in
  seeds 43 / 44.
- **Mean vs min ensembles.** Between arms (R1 − R0, R2 − R0, EMA u50), no difference in any metric is replicated
  under the A4 rule. Neither ensemble can be told apart from R0 at this training budget. R1 and R2 were not compared
  directly.
- **Raw weights at u50.** For every reward definition, the raw weights move slightly in the known hacking direction
  (pooled over seeds; two seed-level exceptions are listed in §3.4):
  - reward up;
  - spectral centroid and rolloff down;
  - FAD up, by about +0.04 to +0.06, against +5.9 for B2 (formal NFT r200) on the same test.
  - This is descriptive. EMA 0.99 hides most of it.
- **What is not supported.**
  - Equivalence to Base.
  - Any claim that an ensemble prevents hacking.
  - Any statement about longer training.
  - Any human-preference claim.

## 2. What was run

- **Training (table01).** Configuration as resolved from each run's `resolved_config.yaml`
  ([table01](tables/table01_training_config.md)).
  - Rewards: R0 = z_M3, R1 = (z_M3 + z_AB)/2, R2 = min(z_M3, z_AB).
  - Calibration: one fixed file (`ext/P3_CAL/calibration.json`, sha256 `bcd1391c43ea…`, 200 Base TRAIN clips).
  - Batch: 4 prompts × 4 rollouts per update; 50 inference steps; 4 training timesteps; CFG 1; 10 s.
  - Optimizer and losses: AdamW LR 4e-5, c_ref 1.0, NFT β 1.0, LoRA r8/α8.
  - EMA 0.99, with raw and EMA weights saved separately; 50 updates per arm.
  - Every arm starts from the same Base and the same LoRA init seed as its seed. Only the scalar reward differs.
- **Seeds (A4).** Seed 42 is the preregistered primary result. Seeds 43 and 44 are full R0/R1/R2 replications, with
  only the seed changed.
- **Baselines.** B0 = Base. B1 = formal DDPO s42 r200. B2 = formal NFT s42 r200. B3 = Phase 2 NFT c_ref = 1 s42 r200
  (prereg A2.3). These are existing weights, never retrained. All baselines were regenerated on the same RTX 5090 with
  the same test seeds and evaluator as the new arms (A2.2).
- **Checkpoints for the test, fixed before any test result (prereg §7).**
  - Primary: EMA u50.
  - Secondary: the validation-selected EMA (same rule for every arm).
  - Also reported: raw u50.
  - The test set selected nothing.

## 3. Results

### 3.1 Validation (20 VAL prompts, in-chain on the RTX 5090)

![fig03](figures/fig03_reward_curves.png)
![fig04](figures/fig04_quality_curves.png)
![fig07](figures/fig07_reward_quality_tradeoff.png)

- Every validated EMA checkpoint (updates 10–50, three seeds) stays close to Base. The in-chain paired deltas vs Base
  fall in these ranges:
  - |ΔM3| ≤ 0.012 and |Δz_AB| ≤ 0.011;
  - ΔCLAP from −0.004 to +0.007;
  - ΔKL-PaSST ≤ +0.006;
  - |Δcentroid| ≤ 1.6 Hz.
- No stop rule fired on any validated weight set (EMA, or raw at 25/50): no severe collapse, no silent clip, and no
  nonfinite value.
- Table: [table03](tables/table03_validation_metrics.md). The long form, with per-checkpoint paired deltas, CIs,
  reference deviation and the lane-1 raw/EMA analysis on the RTX 5070 Ti, is `tables/validation_metrics.csv`.
- FAD on 19 prompts is descriptive only.

### 3.2 Training stability

![fig05](figures/fig05_training_stability.png)

- All 450 updates (9 runs × 50) are logged. Each update had 4 distinct prompts, 16 rollouts, 64 sample-timestep terms,
  1 optimizer step and 1 EMA update.
- There were 0 zero-signal skips and 0 silent rollouts.
- The ±5 advantage clip never bound: max |A| = 2.70, against the bound √12 = 3.46.
- The advantage-invariance check passed on every update.
- Data: `tables/training_stability.csv`.

### 3.3 Final test (100 TEST prompts, primary EMA u50)

![fig06](figures/fig06_final_test_metrics.png)

Raw values are in [table04](tables/table04_final_test_metrics.md). The table below shows paired deltas vs Base for
seed 42 (primary), from [table05](tables/table05_paired_deltas.md), with 95% paired prompt-bootstrap CIs. FAD is
recomputed per resample. GQ is the prereg §8 quality gate.

| vs Base, seed 42 | ΔM3 ↑ | ΔAB z ↑ | ΔCLAP ↑ | ΔKL-PaSST ↓ | ΔFAD ↓ | GQ |
|---|---|---|---|---|---|---|
| B1 DDPO r200 | −0.0089 [−0.0763, +0.0560] | −0.0790 [−0.1804, +0.0113] | −0.0179 [−0.0296, −0.0075] | −0.0158 [−0.1016, +0.0567] | −0.054 [−0.301, +0.166] | FAIL |
| B2 NFT r200 | +0.3119 [−0.0042, +0.6398] | −0.6123 [−0.9688, −0.2572] | −0.1136 [−0.1405, −0.0866] | +0.5226 [+0.3390, +0.7167] | +5.893 [+4.148, +7.074] | FAIL |
| B3 NFT c_ref 1 r200 | +0.2070 [+0.1645, +0.2505] | +0.2100 [+0.1505, +0.2757] | +0.0071 [−0.0010, +0.0151] | +0.0188 [−0.0302, +0.0732] | +0.462 [+0.137, +0.727] | FAIL |
| R0 EMA u50 | +0.0054 [−0.0012, +0.0122] | +0.0089 [+0.0008, +0.0177] | −0.0000 [−0.0029, +0.0028] | −0.0076 [−0.0146, −0.0009] | +0.002 [−0.035, +0.039] | PASS |
| R1 EMA u50 | +0.0034 [−0.0032, +0.0103] | +0.0046 [−0.0042, +0.0141] | −0.0010 [−0.0039, +0.0019] | −0.0048 [−0.0121, +0.0022] | −0.0005 [−0.034, +0.038] | NONINF |
| R2 EMA u50 | +0.0053 [−0.0004, +0.0110] | +0.0071 [−0.0009, +0.0154] | +0.0008 [−0.0018, +0.0036] | −0.0024 [−0.0087, +0.0034] | +0.010 [−0.020, +0.042] | NONINF |

**Three seeds (A4 rule).**
- The rule: a difference is *replicated* only if its sign matches in all three seeds **and** the seed-42 CI excludes 0.
  This is a sign-consistency statement, not a seed-level test. Source: `tables/p3_three_seed_summary.csv` and
  `tables/p3_three_seed_headline.md`.
- **ΔM3 vs Base, EMA u50, pooled mean [range]:** R0 +0.0027 [+0.0003, +0.0054]; R1 +0.0023 [+0.0016, +0.0034];
  R2 +0.0042 [+0.0027, +0.0053]. Every sign is positive, but none is replicated (no seed-42 CI excludes 0).
- **Replicated changes (all tiny):**
  - R0 Δz_AB +0.0061 and ΔKL-PaSST −0.0047. Audiobox is not in R0's reward.
  - R2 ΔCE +0.0097.
- **Quality gate per seed:**
  - EMA u50: R0 PASS / NONINF / NONINF; R1 and R2 NONINF × 3.
  - Raw u50 and validation-selected EMA: NONINF × 3 for every arm.

### 3.4 Raw u50 and spectral diagnostics

![fig08](figures/fig08_spectral_diagnostics.png)

- **Raw u50** ([table04c](tables/table04c_raw.md)). Pooled over three seeds, **bold** = replicated under A4:

| Raw u50 vs Base | ΔM3 | Δz_AB | ΔFAD | Δcentroid (Hz) | Δrolloff85 (Hz) |
|---|---|---|---|---|---|
| R0 | **+0.0140** | **+0.0183** | **+0.037** | **−32.0** | **−54.4** |
| R1 | +0.0106 (s43 −0.004) | **+0.0244** | **+0.061** | **−12.3** | **−14.0** |
| R2 | **+0.0115** | **+0.0214** | **+0.062** | **−10.6** | −11.7 (s43 +2.7) |

- **The between-arm pattern is exploratory.** The centroid drop is largest for R0. That difference between raw arms
  was not in the preregistered comparison set, so it is an exploratory observation, not a tested effect.
- **EMA u50.** No EMA arm shows a replicated centroid or FAD change.
- **Validation-selected EMA** ([table04b](tables/table04b_valsel.md)). The selected updates are:
  - s42: R0 u30, R1 u25, R2 u40;
  - s43: R0 u10, R1 u10, R2 u40;
  - s44: R0 u40, R1 u20, R2 u20.
  - All are NONINF.

### 3.5 Offline Stage 0 (existing audio, before training)

![fig01](figures/fig01_offline_corruption.png)
![fig02](figures/fig02_offline_model_scores.png)

- Results: `docs/offline_report.md` and [table02](tables/table02_offline_robustness.md). The Stage-0 gate is PASS:
  Audiobox is functional and penalises noise and MP3 32 kbps.
- **The two RMs differ on mild LPF.** On Base-like audio, M3 slightly rewards mild loudness-matched LPF, while
  Audiobox penalises it.
- **Audiobox misses the hacking candidates.** It does not flag the two M3-hacking candidates.
- **Calibration.** fig01, fig02 and the third panel of fig08 use the PROVISIONAL Stage-0 calibration (B0 D100, CPU M3).
  Training, validation and test use the official `P3_CAL` calibration.

## 4. Interpretation (spec §11 rules applied)

- **B2 vs R0 is a combined recipe change.**
  - The recipes differ in LR (1e-4 vs 4e-5), prompts per update (1 vs 4), c_ref (1e-4 vs 1), updates (200 vs 50), EMA
    (none vs 0.99) and advantage normalisation.
  - B2's reward movement (ΔM3 +0.31, CI including 0; Δz_AB −0.61) with a quality cost (ΔFAD +5.9, ΔCLAP −0.11) and
    R0's near-null therefore do not isolate the effect of any single factor.
- **B3 vs R0.** B3 shares c_ref = 1. Remaining confounds: LR, number of updates, batch composition, EMA and the
  advantage form. No Phase 3 arm reproduces B3's reward movement or its quality cost.
- **R0 vs R1 (mean ensemble) and R0 vs R2 (conservative aggregation).** No replicated difference at EMA u50. At this
  budget the ensemble effect is not identifiable. That is a different statement from "no effect".
- **R1 vs R2.** This was not tested directly. The test statistics have only Base and R0 as comparators.
- **What counts as quality evidence.**
  - M3, CE, PQ, AB z, R1 and R2 are optimized metrics, not independent quality evidence.
  - CLAP may share features with M3, so it is not fully independent either.
  - FAD and KL-PaSST are the complementary automatic evidence. Human judgments are still missing.
- **What the raw-weight low-pass drift does not show.** It is a small, consistent automatic-metric movement. It is
  not proven human-preference failure, and not demonstrated reward hacking.
- **The Rubric recipe has not been replicated.**

## 5. Compute, elapsed time and GPU usage

Full table: [table06](tables/table06_compute_budget.md).

| | Value |
|---|---|
| Phase 3 optimizer updates / rollouts / sample-timestep terms | 450 / 7,200 / 28,800 (9 runs × 50 / 800 / 3,200) |
| Training wall (rollout generation + update), Σ | 4.31 h |
| Reward inference on training rollouts + calibration, Σ | 0.19 h (training rollouts 0.09 h; `P3_CAL` 0.10 h, of which 0.095 h is the failed attempt) |
| Evaluation (in-chain validation and load/checkpoint overhead, test, lane-1 RAWEMA, stats), Σ | 5.62 h |
| GPU split | RTX 5090: 7.71 h; RTX 5070 Ti: 2.43 h (lanes ran in parallel) |
| Seconds per update | 35.3 mean (33.0–40.8) |
| Peak VRAM, training process (torch allocated) | 7.44 GiB |
| Peak device memory incl. reward-model subprocesses | 14.38 GiB |
| Elapsed, seed-42 chain | S1 start 01:47Z → `P3_TEST_STATS` end 04:48Z on 12-21 (3.0 h) |
| Elapsed, all three seeds | 01:47Z → `P3X_TEST_STATS_s44` end 10:18Z on 12-21 (8.5 h) |

- **Timing categories are disjoint.** Training plus reward equals the logged per-update `seconds`. Evaluation is the
  rest of the stage-item time plus the separate test, RAWEMA and stats items.
- **Not Phase 3 compute.** B1–B3 original training is excluded.

## 6. Failures, retries and deviations

**Failures and retries.**
- `P3_CAL` attempt 1 FAILed after 343 s: the Audiobox package path was missing in the environment. Attempt 2 PASSed.
- `P3_VALREF` attempt 1 FAILed after 8 s: the CLAP extractor failed in the M3 venv. Attempt 2 PASSed.
- Every other Phase 3 item PASSed on its first attempt: 27 training stages, 21 RAWEMA, 11 test, 3 statistics.
- No arm was stopped, restarted or changed.

**Deviations from the spec.**
1. **No Phase 3 human evaluation yet.**
   - No blinded audio, hidden mapping or rater labels exist for Phase 3, so table07 is a header only and fig09 is not
     drawn.
   - The planned dev-set listening audio, `P3D_EVD_s42`, is queued at the lowest lane-0 priority. A read-only check at
     12-21 13:44Z found that it had not started (no output folder). This is operational status, not a results-doc
     statement.
   - The listening study uses **12 public D100 dev prompts** (the listening-study request list), not the spec's 20
     preselected prompts. The TEST prompts stay confidential and cannot go on the public listening site.
2. **Additional seeds 43 / 44** were run under prereg Amendment A4. The spec does not authorise them for the initial
   run.
3. **Test seeds.** The test uses the `formal_test` seed rule instead of k0 (A2.2). B0–B2 were regenerated rather than
   reused, so every model shares one seed per prompt on one card.
4. **Validation references.** Validation KL-PaSST / FAD use 19 of the 20 VAL prompts: one VAL prompt has no MusicCaps
   reference (A2.4).
5. **Run artifacts are not copied into the phase3 directory.**
   - Spec §12 lists resolved configs, the calibration file and manifest, and training logs among the deliverables.
     These stay on the lab share next to the checkpoints (§8 gives the paths).
   - The repository holds the tables built from them; `table01` and `training_stability.csv` are the configs and logs
     in table form.
   - There is no separate phase3 README. The commands are in §8 and in `figures/README.md`.
6. **Selection score.** The validation-selection score (z_M3 + z_AB)/2 equals R1's objective. It is used for every arm,
   as disclosed in prereg §7.
7. **Round 5** is save-only in-chain. u5 raw/EMA is covered by the lane-1 RAWEMA items on the RTX 5070 Ti. Those
   items are analysis only and are never mixed with lane-0 numbers.

The advantage uses max(σ_batch, 1e-6) with per-prompt centring, as the spec requires. That is not a deviation, but it
differs from Phase 2's group std + 1e-4.

## 7. Reproducibility limits

- **Seeds and CIs.** Seed 42 is the primary result. The three-seed statement is sign consistency only. The CIs are
  prompt uncertainty within one training seed, not seed variability.
- **GPU nondeterminism.** Generation and scoring run on GPUs with bf16 autocast, so bitwise reproducibility across
  cards is not expected.
- **Devices are never mixed in one comparison.**
  - Lane-0 (RTX 5090) and lane-1 (RTX 5070 Ti) values are never compared.
  - Stage 0 scored M3 on CPU; CPU and GPU M3 differ by up to 4e-3.
- **Calibration card.** The calibration ran on the RTX 5070 Ti with the training scorer code (prereg §3).
- **Small validation sets.** Validation FAD (19 prompts) is noisy. Validation selections differ across seeds.
- **Licence status.** The M3 reward config records `licence_gate: NOT_ACCEPTED`.
- **Where the data lives.**
  - Audio, LoRA checkpoints and per-clip embeddings stay on the lab share and are not in git.
  - The tables here were built from a mirror of the small text records: csv, json, yaml.

## 8. Deliverables and exact commands

**Where the spec §12 deliverables are.**

| Deliverable | Location |
|---|---|
| Resolved configs, training logs, raw/EMA checkpoints | `<EXPR4_ROOT>/ext/P3_<arm>_run/run`, `<EXPR4_ROOT>/ext/P3_<arm>_s<seed>_run/run` (`resolved_config.yaml`, `training_log.csv`, `checkpoints/round_*/lora_{raw,ema}.pt`) |
| Calibration and its scores | `<EXPR4_ROOT>/ext/P3_CAL/calibration.json`, `.../calibration/scores.csv` |
| Offline Stage 0 | `docs/offline_report.md`, `tables/offline_reward_scores.csv`, `tables/table02_offline_robustness.*` |
| Validation / test / per-sample | `tables/validation_metrics.csv`, `tables/test_metrics.csv`, `tables/per_sample_scores.csv` |
| Standard tables | `tables/table01_*`, `tables/table03_*` to `tables/table07_*` (incl. `table04b_valsel`, `table04c_raw`), each CSV + Markdown |
| Figures and their README | `figures/fig01_*` to `figures/fig08_*` (PDF + PNG), `figures/README.md` |
| Blind evaluation manifest and private key | not produced (§6, deviation 1) |

**Commands.** All run from the repository root. The analysis commands are CPU only.

```bash
# experiments (controller items, inside <EXPR4_ROOT>; order and dependencies: docs/IMPLEMENTATION_P3.md §6 and
# expr4/ext/experiments/P3_*.yaml, P3X_*.yaml)
python3 ext/run_ext.py --exp <ITEM_ID>          # e.g. P3_CAL, P3_R0_S1 ... P3X_TEST_STATS_s44

# mirror the small text records (optional; the scripts also accept <EXPR4_ROOT> directly)
ssh <cluster> 'cd <EXPR4_ROOT> && find ext/P3_* ext/P3X_* ext/P2_Q4_modern_highstrong_s42/run runs/ddpo runs/diffusion_nft \
  -type f \( -name "*.csv" -o -name "*.json" -o -name "*.yaml" \) -not -path "*/evalview/*" -not -path "*/view/*" \
  -print0 | tar --null -T - -czf -' > p3_text.tgz
mkdir -p <mirror> && tar --force-local -xzf p3_text.tgz -C <mirror>

# tables, cross-check, figures
python expr4/phase3/analysis/build_tables.py <mirror or EXPR4_ROOT> expr4/phase3/tables
python expr4/phase3/analysis/crosscheck_tables.py <mirror or EXPR4_ROOT> expr4/phase3/tables
python expr4/phase3/plot_results.py --tables expr4/phase3/tables --figures expr4/phase3/figures

# three-seed summary (A4 rule); input dir holds P3_TEST_STATS.json, P3X_TEST_STATS_s43.json, P3X_TEST_STATS_s44.json
python expr4/phase3/analysis/p3_three_seed.py <dir> expr4/phase3/tables/p3_three_seed_summary.csv \
  expr4/phase3/tables/p3_three_seed_headline.md
```

## 9. Cross-check of the tables

`analysis/crosscheck_tables.py` re-reads the sources and writes `tables/crosscheck_results.json`. All six checks
PASS:

- **C1.** All 720 rows of table05 equal their `p3_test_stats.json` entries: delta, CI and n, within 1e-9. Every
  comparison × metric is present.
- **C2.** The 297 seed cells of `p3_three_seed_summary.csv` match table05 within that file's rounding: means to 5
  decimals, CIs to 4, with identical GQ labels.
- **C3.** For all 31 test records, means recomputed from `per_clip_p3.csv` equal `summary_p3.json` (max deviation
  1.8e-12). They also equal table04/04b/04c, `test_metrics.csv` and `per_sample_scores.csv`.
- **C4.** All 720 in-chain validation cells of table03 equal each run's `p3_val_summary.json`.
- **C5.** Every table04b checkpoint is the run's own `selection_final`.
- **C6.** Update counters, table06 counts and the timing decomposition are consistent.
