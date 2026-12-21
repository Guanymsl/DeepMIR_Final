# Phase 2X prereg: Rubric-aligned DiffusionNFT port (single factors, gated full recipe)

Written 2026-12-21, before any run of these items. Code: new experiment types `rubric_variant`, `rubric_base_evd` and `rubric_pilot_gate` (ext/docs/PHASE2X_RUBRIC_IMPL.md). They port the teammate's commit 9954a3b (Rubric-aligned DiffusionNFT) with review fixes F1-F6. `train_variant.py` and `algorithms/policy.py` are unchanged, so every deployed item resolves and runs as before. All arms use seed 42, a single seed, and are descriptive. No arm reproduces the Rubric paper.

## 1. Questions

- **A (single factors, RTX 5070 Ti).** Three Rubric-recipe factors could not be run with existing code: LoRA r32/α64 with Gaussian init, the 40-step shift-3 grid, and evaluating with the adapter EMA. Each is added alone to formal NFT at the Rubric budget (125 updates). Does it move the policy and/or change quality, compared with the same-card formal control at the same budget?
- **B (full recipe, RTX 5090).** Is the full Rubric recipe safe enough on ACE-Step 1.5 at lr 1e-4 to spend about 9 GPU-hours on 125 updates? A 25-update pilot and a mechanical gate decide this. The full arm runs only if the gate passes.

## 2. Arms (labels: full / ablation / control / smoke / gate; none is a reproduction)

| id | label | card (lane) | updates | change vs formal NFT | control |
|---|---|---|---|---|---|
| P2X_RUB_smoke_ws2 | smoke | 5070 Ti (1) | 3 | r32/α64 gaussian + 40 steps/shift 3 + EMA 0.9 evaluated; EVD on 4 prompts | - |
| P2X_RUB_base4030_ws2 | control | 5070 Ti (1) | - | Base (B = 0) EVD at 40 steps / shift 3 | - |
| P2X_RUB_r32a64g_s42 | ablation | 5070 Ti (1) | 125 | LoRA r 32, α 64, A ~ N(0, 1/r²), B = 0 | P2_RSF_base_s42; Base 50-step P2_WS2_recover_X01b |
| P2X_RUB_k40s3_s42 | ablation | 5070 Ti (1) | 125 | 40-step shift-3 grid (rollout, training timesteps, validation, EVD) | P2_RSF_base_s42; Base P2X_RUB_base4030_ws2 |
| P2X_RUB_ema09_s42 | ablation | 5070 Ti (1) | 125 | adapter EMA 0.9 (warm-up min((1+s)/(10+s), 0.9)) used for validation + EVD; raw also evaluated | P2_RSF_base_s42 (raw); Base P2_WS2_recover_X01b |
| P2X_RUB_smoke_full | smoke | 5090 (0) | 3 | full recipe (below); EVD on 4 prompts | - |
| P2X_RUB_base4030_5090 | control | 5090 (0) | - | Base (B = 0) EVD at 40 steps / shift 3 | - |
| P2X_RUB_full_pilot25_s42 | full (pilot) | 5090 (0) | 25 | full recipe | Base P2X_RUB_base4030_5090 |
| P2X_RUB_full_gate | gate (analysis only) | 5090 (0) | - | gate G1-G4 (section 5) | - |
| P2X_RUB_full_lr1e4_s42 | full | 5090 (0) | 125 | full recipe; runs only after gate PASS | Base P2X_RUB_base4030_5090 |

Full recipe (the teammate's `P2_RUB_full_lr1e4_s42` without the unported abort guard):
- P = 8 prompts × G = 4, raw batch-wide std advantage
- 39 of 40 timesteps, shift 3
- EMA 0.9 used for evaluation
- c_ref 1e-3
- LoRA r32/α64 with Gaussian init
- lr 1e-4, weight decay 1e-4, bf16 (decoder bf16 autocast, fp32 LoRA masters)

Not scheduled:
- **fp32 decoder.** F1 is fixed, but stock sampling with an fp32 decoder and bf16 encoders/VAE has not been verified on the real model (review E2). No item uses it.
- **nft.beta.** The Rubric recipe and formal NFT both use β = 1, so a β arm tests no recipe difference.
- **Weight decay as a single factor.** Over 125 AdamW steps at lr 1e-4, decoupled decay scales the weights by (1 − lr·wd)^125: 1 − 1.25e-4 at wd 0.01 versus 1 − 1.25e-6 at wd 1e-4. That is negligible next to the LoRA movement.
- **RC arm.** F5: RC κ = 1 failed O2.
- **abort_reference_deviation.** Review F7: a design question.
- **prompt_contrastive.** Supported only by a synthetic study.

## 3. Controls and cards

Every comparison uses the same card:
- **Lane-1 single factors.** Compared with `P2_RSF_base_s42`: formal NFT, 125 updates, RTX 5070 Ti, wave 26f. For the Base comparison: `P2_WS2_recover_X01b` (Base, 50 steps, 5070 Ti) and the new `P2X_RUB_base4030_ws2` (40 steps / shift 3).
- **Full-recipe arms.** Compared with the new `P2X_RUB_base4030_5090`. No trained 125-update formal NFT control exists on the 5090. `P2_Q4_modern_base_s42` (formal, 200 updates, 5090) is cited only as context, never as the control.

## 4. Ordering and compute (estimates)

- Lane-0 items all carry `after_ended: [P3X_TEST_R0_s44, P3X_TEST_R1_s44, P3X_TEST_R2_s44]`, so they cannot start before the Phase 3 chain ends.
- Lane-1 training items wait for `XS_smoke_train`, `X00_devset`, `P2_WS2_ctrl_weak_s42_u200` and the lane-1 smoke. The lane-1 Base EVD waits for `X00_devset`, `P2_WS2_clap_parity` and the lane-1 smoke. Like the wave-26f short arms (≤ 60 min), these items can delay a Phase 3 lane-1 analysis item by at most the queue depth.
- Lane 1: smoke 15 + Base EVD 12 + r32 55 + k40s3 50 + ema09 60 ≈ 3.2 h on the RTX 5070 Ti.
  - Peak VRAM: formal NFT reached 10.92 GB on this card. The r32 LoRA has 22,020,096 parameters; fp32 master, gradient and Adam moments add ≈ 0.35 GB, so the estimate is ≈ 11.3 GB.
  - The smoke checks the reserved and used peaks against 15.0 / 15.5 GB.
- Lane 0: smoke 25 + Base EVD 12 + pilot 125 + gate 5 ≈ 2.8 h on the RTX 5090. The full arm adds ≈ 520 min (≈ 8.7 h), and only if the gate passes.
  - Per update: 32 clips at 40 steps ≈ 60 s, plus 1,248 backward passes ≈ 180 s.
- Controller minutes are 3 × the estimate. For the full arm that is 1,560 min, above the 600-min lane-0 value used by older YAML tests. The lead must confirm the controller accepts it, or else restrict the item.

## 5. Pilot gate (mechanical; `ext/rubric_gate.py`; thresholds fixed here)

The full arm starts only when `P2X_RUB_full_gate` passes. All four items must hold.

**G1 integrity.** All of the following:
- the pilot STATUS is PASS, not mock, not limited;
- it ran 25 updates;
- every on-policy `reference_deviation` is finite;
- the raw (evd_raw/) and EMA (evd/) EVDs are complete on exactly the 100 D100 prompts of the Base EVD;
- the same sampler (the pilot's resolved 40 / 3) and the same card name are used throughout, and the pilot ran 25 optimizer steps.

**G2 drift.** Effective LoRA displacement of the raw round-25 LoRA:

  D = sqrt(Σ_m ‖(α/r) B_m A_m‖²_F), with B_0 = 0.

Projected linearly to the budget, it must satisfy D(25) · 125 / 25 ≤ **3.314**. The threshold is the approx arm's D at update 50 (`P2_RUB_approx_ws2_s42`, same formula, RTX 5070 Ti), its last checkpoint before the collapse.

Context from existing runs (same formula):

| Run | D at the listed updates |
|---|---|
| formal ws2 | 0.731 / 1.133 / 1.784 / 3.540 (u50 / 100 / 150 / 200) |
| formal 5090 | 0.735 / 1.123 / 1.795 / 3.693 |
| approx | 3.314 / 10.18 / 12.14 (u50 / 100 / 125) |
| LOO lr1e4 | 0.978 / 2.507 / 4.198 |
| LOO ts4 | 2.430 / 3.577 / 5.268 |

Equivalently, the gate needs D(25) ≤ 0.663.

**G3 on-policy.** The mean on-policy `reference_deviation` over updates 16-25 must be ≤ **9.14e-4**, half of the approx arm's 1.829e-3 over the same updates. Existing means over updates 16-25:
- collapsed lr-3e-4 arms: approx 1.829e-3, LOO-groupstd 2.147e-3, LOO-cref1e4 1.878e-3;
- non-collapsed arms: formal ws2 2.22e-4, formal 5090 2.34e-4, LOO-lr1e4 2.47e-4, LOO-ts4 6.31e-4.

Caveat: the full recipe measures the deviation on a different timestep distribution (39 of 40 at shift 3) and with c_ref 1e-3. The threshold is applied as written all the same.

**G4 quality.** For the raw and for the EMA weights separately, against `P2X_RUB_base4030_5090` (paired D100 point estimates), using the GQ margins of `phase2_quality_gate.quality(strict=False)` unchanged:
- ΔCLAP ≥ -0.01
- ΔFAD ≤ +0.5
- ΔKL-PaSST ≤ +0.05

**Outcomes:**
- **PASS.** The full arm runs.
- **NOT_QUALIFIED.** STATUS FAIL `scientific_gate_not_qualified`. The full arm never starts. The pilot is reported as a 25-update full-recipe arm.
- **Invalid input.** FAIL `gate_input_*`. Same consequence.

No threshold may be raised after a result. Re-running the gate on the same pilot is allowed only after a technical fault.

**Prediction, recorded now.** The 9954a3b review estimates that, at lr 1e-4, r32/α64 Gaussian moves the weights 2.8-3.7× faster per update than the collapsed approx arm did. G2 is therefore expected to fail, and the full arm is expected not to run.

## 6. Success and stop rules

- **A smoke passes** when: STATUS PASS, counts equal the plan, own round 0 passes the zero-effect check, the raw and EMA validation and EVD folders verify, and the VRAM limits hold (lane 1: training reserved peak and EVD allocated peak ≤ 15.0 GB, GPU used ≤ 15.5 GB; a limit that cannot be measured fails).
  - Failure stops every item that lists the smoke in `after`.
  - Nothing is rerun without a diagnosis.
- **Single-factor arms** are reported whatever the outcome. There is no automatic replication: any s43 / s44 follow-up needs its own prereg.
- Non-retryable failures (F2 policy mismatch, non-finite loss, frozen weights changed) stop the item.

## 7. Reported

For each arm against its control and the same-card Base:
- ΔM3, ΔCLAP, ΔKL-PaSST and ΔFAD on D100.
- The existing paired bootstrap and the GQ verdict, where the existing tools apply. `phase2_quality_gate.signed_eval` reads 50-step EVDs only, so for the 40-step arms the same deltas are computed directly from the per-clip files and the set FAD.
- LoRA displacement D at every checkpoint, and the on-policy reference-deviation trajectory.
- Validation M3 at 0 / 50 / 100 / 125.
- For EMA arms, raw and EMA side by side.
- For the full-recipe arms, the gate record (RUBRIC_GATE.json) verbatim.

## 8. Not claimed

- **No reproduction of the Rubric paper.** The setups differ in every listed respect:

  | Aspect | Here | Rubric paper |
  |---|---|---|
  | Model | ACE-Step 1.5 Base | ACE-Step v1 |
  | Reward | scalar M3 | ALM rubric |
  | Clip length | 10-s clips | 30 s |
  | Sampler | Euler ODE | DPM-solver |
  | Prompt-contrastive reward | none | - |

- No causal attribution: single seed, descriptive.
- A NOT_QUALIFIED gate says nothing about the recipe in general. It only means the 125-update arm is not run.
- The teammate's synthetic study (tests/local_rubric_study.py at 9954a3b) is not evidence and is not cited as such.
- fp32 is not tested.
- Test-set (final) results are never used here.
