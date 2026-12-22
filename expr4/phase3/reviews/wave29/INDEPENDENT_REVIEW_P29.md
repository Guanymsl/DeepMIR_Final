DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 6efb62a05ee4e2159b3a7747d1d656029be9d120d19203fcc9ff48956e58b22f (1010 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2

# Independent review, wave 29 (method pilots against M3 reward hacking), Rev 1b

Result: ADOPT. No blocker. Two medium items must be handled before any wave-29 gate result exists. Neither touches
the bundle, the plan or a YAML (section 6, R1 and R2).

Reviewed: branch codex/w29-pilots, commits c55a46a, 914d182 and 0d22acf (head), base 00ae77f. Bundle expr4_w29_v1,
plan 320a43de… on base plan 02d82489…, spec p25_spec_29.json. Review date 2026-12-22 (UTC); work finished 13:55Z.

## 1. Mandate and user directive

- **Authorization.** The 2026-12-18 user authorization (header) covers the deployment route.
- **User directive of 2026-12-22, as it applies to this wave.**
  - The method pilots (spectral-constraint Lagrangian, FOA) run only after the deployed waves 27 / 28 and after
    already-deployed work, and must delay no existing item.
  - Initial budget: 3.6 GPU-h certain plus at most 8.4 GPU-h conditional. No sweeps and no matrix expansion without
    new, sufficient scientific evidence.
  - The pilots must show more than reduced spectral degradation. They must check whether independent quality metrics
    truly improve, and whether the reward hacking has only been displaced to other axes.
  - All conclusions need independent review.
- **Constraints from the coordinator's task.**
  - D100 only, never test100.
  - Do not touch other users' jobs.
  - The third GPU (lane 2) runs inference / evaluation only.
- **Reviewer's limits.** No code was edited, nothing was deployed or pushed, and the cluster was not touched. All
  work was read-only on the worktree, the build folder and a scratch extraction of built_29.tar.

## 2. Bundle, plan and spec (all PASS)

### Bundle

- The manifest was recomputed from `reviewed/expr4_w29_v1/SHA256SUMS`, extracted from built_29.tar:
  - sha256 = 6efb62a0…b58b22f;
  - 1010 entries, 1011 files (SHA256SUMS itself is the extra file);
  - `sha256sum -c` passes;
  - no `__pycache__`.
- The 998 expr4 files are byte-equal to the git blobs at 0d22acf.
- The 71 git files left out are results/ (55), *.pdf (8) and *.png (8), the same rule as earlier waves. No Python
  code reads the excluded `results/experiment_config.yaml`.
- The 12 non-expr4 files match the launcher bundle expr4_w27a_launch_v1 (9323afe0…).
- EXPECTED_P29.json agrees: bundle_manifest_sha256 = the recomputed value, bundle_files 1010.

### Plan

- `generated/29/plan.json` has sha 320a43de… and `base/29/plan.json` has sha 02d82489… (= the live pin).
- Top-level keys are equal. The first 658 items are identical to the base plan, in the same order. 30 items are
  appended.
- All 30 new items are lane 1, priority 997 / 998 / 999.
- No existing item changes. plan_set, priority_set and hold_set are empty, same_target_retries is [] and
  controller_code_change is false.
- The 30 EXPECTED items are equal to the 30 new plan items.

### Spec

- live_sha256 (plan, SHA256SUMS, advance, gates, run_job, run.slurm, resource_guard, handoff) matches both `live/`
  and `snap/live/`.
- The spec sha ad8dbd9c… equals EXPECTED spec_sha256.
- p24.py is ab14a462…, unchanged since wave 27.
- `publish/p25_spec_29.json` differs from the candidate spec only in expr4_root, which is `<SHARED>/expr4` in the
  published copy.

## 3. Design versus the sources (MATH_RESULTS §Pilot 設計 and §Q3)

| Deviation | Verdict |
|---|---|
| Lagrangian anchor = paired Base centroid per rollout instead of R4 | **Accepted.** The R4 premise is contradicted on D100 (R4 1801 Hz is brighter than Base 1752–1755 Hz). min(0, R4 − Base) = 0, so the design's own "do not penalize darkening below the reference" reduces to a Base anchor. The paired per-prompt version also removes the between-prompt spread (relative sd ≈ 0.4) that a constant anchor would add to g. |
| ε = 0.05, η = 0.5, λ_0 = 0, λ_max = 100, no sweep | **Accepted.** These are the only values used. |
| λ > 100 stop cannot fire | **Accepted, acknowledged in prereg §3.1.** Each step is at most 0.475, so λ ≤ 95 after 200 rounds; the rule is only a configuration guard (L1). |
| FOA residualizes on the centroid only, within the group of 4 | **Accepted.** 3 features would leave 0 dof. The 1/3 null variance loss is pre-registered as the comparison for `sc_foa_removed` (§3.2, tested). |
| One primary for both pilots (Q3 slope ≥ 30 %, lower bound > 0, ΔM3 ≥ 0.2) | **Accepted.** Q3 says "主要終點不變" for A, B and C. The Pilot A design rule (ΔFAD ≥ .35 at matched ΔM3) stays as a reported secondary and as the FAD NONINF bound. See R1: an improvement rule for independent quality is still missing. |
| Pilot C dropped | **Accepted.** Its precondition (the CPU overlap check between training audio and the FAD reference) has not been done. Its 1.2 GPU-h stays unspent and C needs its own prereg. |
| Probe uses DriftBank (refdev_unified bank) instead of the B3 bank | **Accepted.** B3 has no deployable item, ratios are only taken within one bank, and the probe gates nothing. |
| Q3 "≤ 0.6 GPU-h per pilot" against a measured ≈ 0.67 h of training | **Accepted.** Reconciliation 4 uses the measured times, and the s42 total meets 3.6 at the point estimate (L2). |

### Supporting evidence I added for the primary endpoint

From `notes/cpu_analysis_20261222/results/moves_elsewhere.csv` (D100, n = 100), every existing regularization strength
lies on nearly the same Δcentroid / ΔM3 line:

| Run | Δcentroid (Hz) | ΔM3 | Slope (Hz per M3) |
|---|---|---|---|
| NFT c = 0.3 (the control recipe) | −463 [−550, −391] | 0.528 [0.442, 0.619] | ≈ −877 |
| c = 0.6 | | | −869 |
| c = 1 | | | −872 |
| AR-prop | | | −790 |
| low-LR weak | | | −1029 |

- A ≥ 30 % slope improvement (slope above ≈ −610) is therefore outside what reference-strength changes produce.
- The FOA signal loss (an effectively weaker reward) should not by itself pass the primary.
- The control's centroid shift has a tight CI, so the primary has adequate power at n = 100.

## 4. Statistics

- **Bootstrap (verified in code).** Paired prompt-cluster bootstrap with B = 2000 and seed 2029000 + seed. One index
  draw is shared by every statistic. One-sided 95 % bounds come from the percentile at α = 0.05. At least 90 shared
  prompts are required.
- **FAD.** FAD is recomputed per draw from VGGish frame statistics against the same prompts' references. A missing
  feature file gives a NaN bound, which fails NONINF (conservative).
- **Primary (point and bound).** The gate requires all of:
  - ΔM3_X ≥ 0.2;
  - slope_C < 0;
  - improvement ≥ 0.30;
  - its lower bound > 0.
- **NONINF.** One-sided bounds against Q3's margins: FAD ≤ +1.0, KL-PaSST ≤ +0.05, Audiobox CU and PC ≥ −0.10.
- **Flags.** TOST (both one-sided 95 % bounds inside the margin) for LUFS, crest and fade5. One-sided bounds for
  HF / rolloff (≥ −5 %) and diversity (≥ −10 %).
- **H_disp test.** Per unit M3, with hack signs +1 for LUFS and fade5 and −1 for crest and diversity. It is supported
  if ≥ 2 lower bounds are > 0. It is reported, not gated.
- **Signs and stops.** The signs match the CPU finding that hacking moves 14 / 14 features together (darker, louder,
  more compressed, fade gone, less diverse). The stop rules (ΔM3 < 0.1, centroid > 1.10 × Base, λ > λ_max, anchor
  pairing failure) are implemented and read by the gate.
- **Gate logic.**
  - The gate is all-of: inputs present, no stop, primary, all four NONINF, ≤ 1 flag.
  - GATE_ANY = either pilot gate.
  - Replication runs through requires_pass, each with the matching after_ended:
    - CTL ← ANY;
    - FOA ← GATE_FOA;
    - LAG ← GATE_LAG and its own BASEF;
    - BASEF ← GATE_LAG.
  - A failed requirement FAILs the item before GPU work. A gate item's failure is written as FAIL, not REVIEW
    (run_job's expr4 acceptance), so the chain cannot stall on a negative gate.
- **Error rates (not stated in the prereg; my reading, see L3).**
  - False pass, per arm. Under "no slope improvement" it is bounded by the primary's one-sided α ≈ 0.05. That bound
    covers prompt-sampling error only: training-seed variance is not in the interval, which is what the s43 / s44
    replication is for.
  - GATE_ANY. It opens the CTL replication at a false-pass rate of at most ≈ 0.10.
  - NONINF and flags. Their all-of conditions can only lower the pass probability. They add false-FAIL risk, never
    false-pass risk.
  - Percentile bounds of a ratio of ratios at n = 100 may be mildly anti-conservative. That is acceptable for a
    screening gate followed by replication.

## 5. Code

### `ext/w29.py`

| Part | What I checked |
|---|---|
| `dual_step` | max(0, λ + η(−ε − g)); NaN g holds λ; the stop flag fires when the next λ > λ_max. The sign is correct: g < −ε raises λ, which credits brighter clips. |
| `lagrangian_reward` | g over paired finite clips; a NaN f takes the batch's finite mean, so it contributes 0 after the group z-score; Base mean over finite anchors. |
| `foa_residualize` | Exact projection of the centred reward off the centred feature; idempotent. It is skipped (reward unchanged, logged) when f is non-finite or has zero spread, and `removed` lies in [0, 1]. Orthogonality also holds for the group-std advantages (tested over 500 random cases). |
| `check_round1` | Round 1 runs the Base adapter. If \|g_1\| > 0.02, it writes W29_STOP.json and raises NonRetryableError before any update. |
| `load_anchor` | Refuses a BASEF whose STATUS is not a real PASS, whose sha differs from BASEF.json, or whose seed / G / per-round sample_id / per-row seeds differ from the trainer's own `train_rows` / `round_seeds`. |
| BASEF generation | Uses the same rollout call as the trainer, `policy.sample(prompt, [seed], old=True)`, with old_state = the reference adapter (B = 0 is asserted). The RNG is saved and restored, and resume works per (round, k). |
| Seed rule | The salt rule equals the trainer's (`seed == cfg.seed` means no salt). |
| `log_checks` | `verify_run` re-derives R_used, g, λ_next, the consecutive λ chain, round-1 \|g\| and the group z-score advantages from the log. |
| `run_gate` and its helper | Uses the same-card (5070 Ti) D100 evaluations, k = 0 for the endpoints and k = 0 / 1 for diversity. Audiobox comes from the sha-pinned scorer. Per-clip features come from cpu_analysis plus fade5. MuQ runs through `EXPR4_PY_CLAP`, which is the M3-server venv where the lab MuQ check succeeded (emb 3 × 512). The VGGish fallback is pre-registered, and "unavailable" raises the diversity flag. |
| Probe | φ comes from the DDPO AdamW states, scaled per tensor to the DDPO r200 norms. n_random ≥ 5 is enforced. It is forward only, a measurement. |

### `ext/train_variant.py`

- **Opt-in hook.** The hook is opt-in through `spectral_constraint` and accepted only beside `seed` and
  `nft.reference_coefficient`. It is refused on any other path: DDPO, batch path, EMA, RC, reward / reference_term /
  backend overrides, or a DiT pin.
- **Control.** Control mode returns R unchanged on the same code path. The lab test
  `test_control_run_trains_exactly_like_the_plain_recipe` shows identical LoRA weights, log columns and advantages
  against the plain recipe. The centroid computation uses no RNG.
- **λ state.** λ is stored in ext_state and the checkpoint `ext` field. On resume it is restored, and refused if
  missing or non-finite. The lab test `test_lagrangian_run_paired_anchor_lambda_state_and_resume` shows resume equals
  the uninterrupted run.
- **Stop at the round boundary.** `_sc_stop` fires at the start of the next round, so the violating round is logged.
- **Code record.** The record gains `ext/w29.py` plus eval / eval_common only in wave-29 runs.

### `ext/run_ext.py`

- Three handlers are added.
- TRAINER_CODE lists are added for the 3 new types.
- OPTIONAL_TRAINER_CODE gains `spectral_constraint` → `ext/w29.py`, a key no existing YAML uses.

### Existing items

- **train_variant.py pin.** The `ext/train_variant.py` pin moves from f44f7d75… (wave 28) to 7cf82cda…. I recomputed
  7cf82cda… on the bundle copy.
- **Old bundles.** Existing items keep their own reviewed bundles, and wave 29 creates no same-target retries.
- **Tests.** `test_existing_items_unchanged` and the digest tests in test_reg_match / test_p3_evd pass. The skip-loop
  edits in test_p3_evd / test_reg_match / test_w28_sft only extend the existing wave-28 exemption to "# wave 29"
  files, and the wave-29 root is still asserted to use no `after` on wave-28 items.

### The 30 YAMLs

- Each pilot differs from its control only in the `spectral_constraint` block, plus the anchor item for LAG, and the
  seed for s43 / s44.
- Evaluations are `gen_eval` with dev_n 100, gpu_contains 5070 and k = 0 / 1. No YAML names test100 or p3_test.
- requires_pass ⊆ after_ended everywhere.
- Every wave-29 dependency points to an earlier chain position. Each item n waits (after_ended) for item n − 1, so at
  most one wave-29 job is attempted at any time.
- Limits are inside the lane-1 bounds (50 GB / 16 CPUs / 1200 min). Trainings use 40 GB host RAM, as the existing
  P2_WS2_strong runs do.

## 6. Findings

### R1 (medium; required before the first wave-29 gate result, doc only)

**Problem.** Two decision rules are missing from the prereg:

- **Replication success.** §5.6 calls the per-seed gates "the replication readout" and the three-seed analysis
  "descriptive". It never says when a pilot counts as replicated.
- **Quality improvement.** NONINF tests "not worse", and §12 correctly says a NONINF pass is not an improvement, but
  no rule says when the pilots *improve* independent quality. That is exactly the user's 2026-12-22 item 4.

**Fix.** Commit a dated amendment (e.g. `W29_PILOT_PREREG_AMEND1.md`) before the s42 gates end: point 12/23 06:09Z,
low case 04:37Z. For example:

- "replicated" iff the per-seed gate PASSes at s42, s43 and s44;
- "independent-quality improvement" only if, in ≥ 2 of 3 seeds, the one-sided 95 % upper bound of ΔFAD(X − C) < 0
  (or the matched-M3 FAD reduction has a lower bound > 0) with no NONINF failure;
- otherwise the result is reported as "spectral improvement without measured quality loss";
- if H_disp is supported, "by displacement" is added, as §5.4 already says.

No code, YAML, plan or bundle change is needed.

### R2 (medium; reporting rule, faithful to Q3, errs toward false FAIL)

**Problem.** The LUFS, crest and fade5 flags are two-sided TOST against the control, following Q3's table
(|Δ| ≤ 1.0 LU, |Δ| ≤ 1.0 dB, ≤ 10 %). A pilot that partly *reverses* the hack syndrome (quieter, less compressed, fade
restored) can raise flags in the anti-hack direction. Two flags FAIL the gate and keep the replication closed.

**Size of the risk.** For the dose03 recipe, the control's D100 shift against Base (moves_elsewhere.csv) is:

- LUFS +0.31 ± 0.30 LU, so even a full reversal cannot raise the LUFS flag;
- crest −0.94 ± 0.32 dB, so the crest flag fires only if X reverses roughly ≥ 70 % of it;
- fade5 is unknown.

The risk is limited and conservative: it never produces a false pass.

**Required reading (no code change).** In the gate readout, label every raised flag with its direction (hack versus
anti-hack), using the point values and bounds already in `w29_gate.json`. A gate that FAILs only on anti-hack-direction
flags is reported as such. It can be cited as evidence for a separately reviewed replication wave, never auto-opened.

### L1. λ_max is a guard only

- It cannot fire in 200 rounds, as stated.
- The real "constraint not attainable" signal is g staying below −ε. Report the mean g over r151–200 and the λ
  trajectory; both are logged.

### L2. Budget

- s42 = 3.60 GPU-h at the point estimate, with zero headroom. BASEF (25 min) and the gates (12 min) are not measured.
- In the high case (×1.15), s42 is about 4.1 h, and the whole wave including replication is 11.94 h (replay). That is
  still ≤ 3.6 + 8.4 = 12.0.
- Report the actual GPU-h after s42 and charge any overrun to the conditional part, which has 6.78 h planned.

### L3. Error-rate statement

- Add the section-4 error-rate reading to the R1 amendment: per-arm false pass ≈ α, given the trained models; GATE_ANY
  at most ≈ 2α; training-seed variance is covered only by the replication.

### L4. Schedule robustness

I re-ran sim29.py on the 12:22Z snapshot, with wave 29 (worktree) and without it (the same YAMLs minus W29_*), with
`--full` and the end times dumped:

| Case | Existing items replayed | End later | Start later |
|---|---|---|---|
| point (×1.0) | 155 | 0 | 0 |
| low (×0.9) | 155 | 0 | 0 |
| high (×1.15) | 155 | 0 | 0 |

- The ETAs reproduce the builder's.
- The last existing item stays at 12/25 18:53Z (point), 11:02Z (low) and 12/26 06:46Z (high).
- **Stress tests (W29 durations only).**
  - W29 ×1.5: 0 existing items delayed in all three existing-duration cases.
  - W29 ×2.0: SFT_STATS_CORE / W28B_STATS_MEANO / SFT_STATS_MEANO / MATRIX_core (lane 1) end 6–62 min later in some
    cases (point: SFT_STATS_CORE +20 min).
  - W29 ×3.0: up to +98 min.
  - These delays are bounded by one wave-29 job, because of the strict chain. The last existing item never moves.
- If the s42 part ends after about 12/23 10:30Z (beyond the high case), the coordinator should consider a reviewed
  hold on the 999 items until SFT_STATS_CORE has started.

### L5. Barrier

- CARD_STATS, FIGS_P3E, P3E_MATCHED and W28B_STATS_ALG have `after: []`.
- I checked recursively on the snapshot that every non-terminal ancestor (121 ancestors, 30 non-terminal) has no
  unmet `after` and is not held or stopped. All four therefore surely end.
- A REVIEW / MISSING end (for example a Slurm kill without a result file) would stall the chain ("needs a look"). That
  is the pre-existing after_ended semantics.

### L6. Lab test provenance

- The lab runs (labtest29d: test_w29_pilots 28 / 28, 13:29–13:30Z) used the working tree seconds before commit
  0d22acf (13:30:25Z) and the build (13:31:04Z).
- My local runs on the bundle copy:
  - test_w29_pilots: 23 / 23 non-training tests pass. The 5 torch-training tests skip locally (needs_tree), so for
    those the evidence is the lab's only.
  - test_rubric_port, test_w28_sft, test_w27b_v1e, test_w27a_v1c, test_p3_evd (18), test_ext_train_yaml (135) and
    test_w26l_rsl (19) pass. GCCA_ROOT was set to a local checkout for the suites that need it.
  - test_reg_match: 2 known local-environment failures (`test_ddpo_velocity_mse_gradient_is_constant_coefficient_mse`,
    `test_trainer_constant_mse_and_nft_profile_runs`). They are identical on earlier bases, and the lab passes 21.
  - test_ext_infer::test_handlers_cover_contract is pre-existing stale: a fixed phase-1 handler set that also fails on
    the base.

### L7. Hygiene

- The commit diff, BUILD_REPORT_29 / ESTIMATE_29 / ITEMS_29, the review diff and `publish/p25_spec_29.json` contain no
  credentials, user names, home or shared paths, local Windows paths or emails.
- `review/EXPECTED_P29.json`, the candidate `p25_spec_29.json` and `labtest/*.out` contain cluster paths and account
  names. They are deploy-side only and must not be committed. The committable spec is the one in publish/.
- "ws2" in the YAML question strings is the existing lane label, already used in committed item names.

### L8. Gate features are computed twice

- Each gate item recomputes the control and Base features, Audiobox and MuQ: there is no cache shared across gates.
- This costs runtime only (about +3–5 min per gate). It is inside the 60-min limit and is a budget risk under L2.

## 7. Checks

| Check | Result | Basis |
|---|---|---|
| math | PASS | Dual sign, projection, pairing, bootstrap and stop logic are correct. R1 / R2 concern decision and reporting rules, not math errors. |
| code | PASS | Section 5. The opt-in hook leaves existing items unchanged. |
| literature | PASS | Primal-dual constraint with a projected dual step (constrained-RL Lagrangian); within-group residualization (orthogonal projection); Q3 design followed with stated reconciliations. |
| dataset | PASS | D100 only, the shared Base evaluation on the same card, no test100; the frozen dev set comes through X00_devset. |
| safety | PASS | Lane 1 only and no lane-2 training; at most one wave-29 job at a time; total within max_active = 5; a barrier that surely ends; 0 of 155 delayed (reproduced); no other users' jobs; limits inside the lane bounds; ≈ 10.9 GB measured peak on the 16 GB card. |
| resume | PASS | λ is checkpointed and restored, with refusal when missing; resume equals uninterrupted (lab test); BASEF resumes per row; no same-target retries. |

## 8. Deployment notes for the coordinator

- Deploy from built_29.tar's `reviewed/expr4_w29_v1` (manifest above) and `generated/29/plan.json` (320a43de…), with
  `base/29/plan.json` = 02d82489… = the live pin.
- Deploy before about 12/23 02:30Z: the first wave-29 job then starts 12/23 02:37Z (point) and the ETA is unchanged.
- Commit the R1 amendment, with the R2 reading and the L3 sentence, before 12/23 04:30Z.
- Do not commit `review/EXPECTED_P29.json` or the candidate spec (L7).
