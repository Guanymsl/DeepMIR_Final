# Phase 3 — three-seed test results (s42 / s43 / s44), A4 reporting rule

Written 2026-12-21 ~11:20Z, after `P3X_TEST_STATS_s44` PASSed.

**Sources:**
- `P3_TEST_STATS` (s42), `P3X_TEST_STATS_s43`, `P3X_TEST_STATS_s44`.
- 100 TEST prompts, paired against the shared Base `P3_TEST_B0`, RTX 5090, `formal_test` seeds.
- Prompt-paired bootstrap CIs (4,000 draws; FAD and KL-PaSST recomputed in 1,000 resamples).
- Aggregation script `phase3/analysis/p3_three_seed.py`.
- Full table `phase3/tables/p3_three_seed_summary.csv` (99 rows); headline table `phase3/tables/p3_three_seed_headline.md`.

**Rule (PHASE3_PREREG.md A4, fixed before any seed-42 result was read):**
- Seed 42 is the primary result.
- s43/s44 are reported per seed and pooled only descriptively (mean and range of the per-seed paired deltas).
- A difference is called *replicated* only if:
  - its sign matches in all three seeds; and
  - the seed-42 CI excludes 0.
- Test results select nothing.
- With three seeds this is a sign-consistency statement, not a seed-level significance test. The CIs describe prompt uncertainty, not seed variability.

## 1. Quality gate per seed (vs Base)

| Weights | R0 (z_M3) | R1 (mean) | R2 (min) |
|---|---|---|---|
| EMA u50 (primary) | PASS / NONINF / NONINF | NONINF ×3 | NONINF ×3 |
| raw u50 | NONINF ×3 | NONINF ×3 | NONINF ×3 |
| validation-selected EMA | NONINF ×3 | NONINF ×3 | NONINF ×3 |

- NONINF means non-inferior under the preregistered bounds (CLAP lower ≥ −.01, FAD upper ≤ +.50, KL upper ≤ +.05) with no independent improvement.
- It is **not** equivalence: no equivalence margin was preregistered, and none is claimed.
- The single PASS (s42, R0 EMA) came from a small independent improvement. It did not recur as a PASS in s43/s44.

## 2. EMA u50, the primary weights: at Base
- **ΔM3 vs Base, pooled mean [range of the three seeds]:**
  - R0 +0.0027 [+0.0003, +0.0054];
  - R1 +0.0023 [+0.0016, +0.0034];
  - R2 +0.0042 [+0.0027, +0.0053].
  - All signs are positive, but no seed-42 CI excludes 0, so none is replicated.
- **R0 has two replicated changes, both tiny:**
  - Δz_AB +0.0061 [+0.0038, +0.0089]. Audiobox is not in R0's reward.
  - ΔKL-PaSST −0.0047 [−0.0076, −0.0032].
- **R2** has a replicated ΔCE of +0.0097.
- **Between arms (R1 − R0, R2 − R0, EMA u50):** no replicated difference in any metric. Mean and min aggregation cannot be told apart at this training budget.

## 3. Raw u50: small but consistent movement in the low-pass direction

| Raw u50 vs Base | ΔM3 | Δz_AB | ΔFAD | Δcentroid (Hz) | Δrolloff85 (Hz) |
|---|---|---|---|---|---|
| R0 | **+0.0140** (3/3) | **+0.0183** | **+0.037** | **−32.0** | **−54.4** |
| R1 | +0.0106 (s43 −0.004) | **+0.0244** | **+0.061** | **−12.3** | **−14.0** |
| R2 | **+0.0115** | **+0.0214** | **+0.062** | **−10.6** | −11.7 (s43 +2.7; not replicated) |

Values are pooled means. Bold = replicated under A4.

**Per-seed values, with seed-42 CIs:**
- R0: centroid −18.8 [−23.5, −14.3], −44.5, −32.9; FAD +0.064 [+0.009, +0.117], +0.001, +0.045.
- R1: centroid −14.3 [−17.8, −10.9], −7.1, −15.6; FAD +0.066 [+0.008, +0.131], +0.034, +0.081.
- R2: centroid −8.0 [−10.3, −6.0], −2.0, −21.9; FAD +0.067 [+0.016, +0.109], +0.043, +0.077.

**Reading (descriptive):**
- After 50 updates at LR 4e-5 / c_ref 1, the raw weights of all three reward definitions move the same way in every seed:
  - reward up;
  - spectral centroid and rolloff down;
  - FAD up.
- This is the direction of the Phase 1/2 reward-hacking mechanism (M3's preference for low-passed audio), at about 1/100 of the Phase 2 magnitudes. Examples: formal NFT ΔFAD +5.9; Phase 3 ΔFAD +0.04 to +0.06.
- FAD stays far inside the +0.50 bound, so GQ is still NONINF.
- The centroid drop is largest for R0, at −32 Hz pooled; it is about −11 to −12 Hz for the two ensembles.
  - This is consistent with the offline finding that Audiobox penalizes low-pass.
  - The between-arm difference for raw weights was **not** in the preregistered comparison set (only EMA arms vs R0 EMA). It is an exploratory observation, not a tested effect.
- EMA .99 hides most of this. EMA u50 keeps about 0.6 of the weight on the initial adapter (MATH_CHECKS P2), and no EMA arm shows a replicated centroid or FAD change.

## 4. What this supports and what it does not
- **Supported:**
  - At the teammate's budget, every arm stays non-inferior to Base in all three seeds, with no independent quality gain.
  - The seed-42 R0 PASS is not robust.
  - The raw weights already drift slightly in the known hacking direction, in every seed and every reward definition.
- **Not supported:**
  - Equivalence to Base.
  - Any claim that the ensemble prevents hacking: the drift is smaller, but this was not tested.
  - Any statement about longer training. That is exactly what the P3E extension (100/200 updates, R3 = Audiobox-only control) now measures. Those results are not in yet.
- **Not used:** no checkpoint, extension or further run was chosen from these test results. P3E was preregistered before them and gated on validation only.

## 5. Next measurements already deployed
- **P3E** (wave 26j): forks from u50, extension to 100/200 updates, R3 control, per-seed tests.
- The raw/EMA centroid and FAD trajectory under continued training is the direct follow-up to §3.
