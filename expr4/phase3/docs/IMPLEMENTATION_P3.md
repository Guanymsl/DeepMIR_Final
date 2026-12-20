# Expr4 Phase 3 — implementation notes (R0 / R1 / R2 DiffusionNFT arms)

Status: code + CPU tests, written 2026-12-20 ~17:00Z (12/21 ~01:00 Taiwan). Nothing here has run on a GPU, and no
Phase 3 calibration, validation or test number exists yet. Governing documents: `PHASE3_SPEC_TEAMMATE.md`,
`PHASE3_PREREG.md` (+ Amendment A1), `MATH_CHECKS_P3.md`. All paths are relative to `<EXPR4_ROOT>` (= `expr4/`).

## 1. What was built

| file | role |
|---|---|
| `ext/train_variant.py` | port of the teammate multi-prompt / batch-std / EMA code (commit 9954a3b) into the reviewed ext trainer, with review fixes F2–F4 |
| `ext/estimators.py` | `batch_std(R[P,G], mode, eps, clip, floor)` — per-prompt centring + ONE std over the batch |
| `ext/p3_math.py` | constants, calibration, components, advantages, R0 invariance, EMA, ΔW / drift norms, stop / selection / GQ rules, A1.6 labels (pure numpy / torch) |
| `ext/p3_reward.py` | official Audiobox scorer (sha256-pinned), `P3Scorer` (M3 + Audiobox → every component), mock scorers for tests, calibration loader |
| `ext/p3_metrics.py` | clip-set scoring (rewards + CLAP / spectral / KL-PaSST / FAD via `ext/score.py`), paired deltas, unified fixed-bank drift (`num_refdev_unified` form) |
| `ext/p3_train.py` | `P3Trainer` (arm reward, logging, raw+EMA checkpoints, diagnostics, in-chain validation, stop rules) + `p3_train` handler (one item per arm and stage) |
| `ext/p3_calib.py` | `p3_calibration` (200 Base TRAIN clips → calibration.json) and `p3_val_refs` (MusicCaps references of the 20 VAL prompts) |
| `ext/p3_eval.py` | `p3_ckpt_eval` (A1.2 raw vs EMA, lane 1), `p3_test` (per-arm / baseline test records, one card), `p3_test_stats` (prereg §8 statistics, CPU) |
| `ext/run_ext.py` | six handlers registered + their TRAINER_CODE lists |
| `ext/experiments/P3_*.yaml` | 23 items (§6) |
| `tests/test_phase3_{math,port,trainer}.py`, `tests/data/p3_port_train_variant_resolution.json` | CPU tests (§8) |

## 2. Port of the teammate code and review fixes

- Ported keys (`train_variant.PORTED_KEYS`): `prompts_per_round`, `advantage: batch_std` + `batch_std_mode` /
  `batch_std_floor`, `ema`, `zero_signal`. With `prompts_per_round > 1` a round draws P consecutive train prompts
  (`_select_train_rows`), G rollouts each with seeds `seed_for("expr4_train", r, b, k)` (b = prompt slot), timesteps /
  noise keyed `(r, b, k, …)`; the P·G clips go through ONE call of the existing `Trainer.update` → `nft_update`.
- Not ported (not needed by Phase 3, so moot): LoRA / backend / precision / weight-decay / abort / contrastive / RC
  overrides. F1 (decoder dtype override) therefore does not apply.
- **F2** `policy_config_problems` (`train_variant.py`, called first in `reset_policy`): the loaded policy must match the
  resolved config (steps K, time grid for ACE-Step 1.5, LoRA r / alpha / targets, fp32 LoRA masters) or the item fails
  NonRetryable. The time-grid check is skipped for the v1 backend (its own scheduler grid; v1 tests showed the false
  positive and now pass).
- **F3** every ported key is in the `known` set, so unknown keys still raise.
- **F4** `backend: acestep_v1` with any ported key or `advantage: batch_std` raises.
- Every pre-port train_variant YAML resolves bit-identically: 146 entries (all YAMLs, variants and formal) were
  snapshotted with the 11f1fd7 code before the port (fingerprint, expected counts, sha256 of the resolved `train`
  block) and are compared in `test_phase3_port.py::test_pre_port_yamls_resolve_exactly_as_before`.

## 3. Advantage, NFT map and clipping (MATH_CHECKS §1–§3; coordinator note 1)

- Rewards per update: R[p, i], p = 4 prompts, i = 4 rollouts, the arm's scalar (R0 = z_M3, R1 = (z_M3 + z_AB)/2,
  R2 = min(z_M3, z_AB); z_AB = z of AB_raw = (z_CE + z_PQ)/2 — CE / PQ are combined first, never two RMs).
  Aggregation happens on the scalar reward, BEFORE any advantage normalisation (`P3Trainer._batch_rewards`,
  `p3_math.components` / `arm_reward`).
- A = (R − μ_p) / max(σ_batch, 1e-6), σ_batch = population std (ddof 0) of all 16 raw rewards
  (`estimators.batch_std(mode="raw", floor=1e-6)`, `estimators.py:36`; called from `ExtTrainer._batch_advantages`,
  `train_variant.py:790`). This is the max-floor form, not Phase 2's additive 1e-4.
- Zero-signal update (every A exactly 0): logged, no backward, no optimizer step, no EMA update
  (`zero_signal: skip`, `train_variant.py:839`); counted in `zero_signal_skipped`.
- NFT map unchanged: r = clamp(0.5 + clip(A, ±5)/10, 0, 1) in `algorithms/diffusion_nft.py:26-29` (`nft_weights`),
  with clip = `train.advantage.clip` = 5 passed by `Trainer.update` (`train.py:383`, `:390`). One backward per
  (clip, timestep) with loss/64, one `clip_grad_norm_` (`diffusion_nft.py:65`, max norm 1.0), one `opt.step()`
  (`:68`), one old-policy update (`:69`) per update.
- |A| ≤ √12 ≈ 3.46 for 4×4 with per-prompt centring and one batch std, so the ±5 clip never binds; checked every
  update (`p3_adv_max_abs`, stop if violated) and in `test_phase3_math.py` (20,000 random heavy-tailed batches).
- Logged every update (`training_log.csv`): `p3_reward_std_batch`, `p3_adv_std`, `p3_adv_e_a2` (= within-prompt
  variance fraction), `p3_adv_max_abs`, `p3_adv_clip_binds`, the 16 NFT weights, every reward component per clip.
- **R0 invariance (A1.5)** every R0 update: A from raw M3 vs A from z_M3 (and vs the trainer's own A), logged
  `p3_inv_max_abs_dA`, `p3_inv_max_abs_dr`; pass iff ≤ 1e-5 / ≤ 1e-6, else the item stops (implementation error).
  Offline CPU test over 500 random batches: max |ΔA| < 1e-10. R1 depends only on the calibration std ratio,
  R2 also on the means (tested).

## 4. EMA, checkpoints and diagnostics (A1.1, A1.4)

- EMA: decay 0.99 per optimizer step, constant, no warm-up, initialised from the initial LoRA, fp32 on CPU
  (`ExtTrainer._update_ema`). It is NOT the NFT old policy: the old policy (rollouts) keeps the original
  `update_old` rule. After 50 steps 0.99^50 = 0.605 of the EMA weight is still on the init (expect the EMA ΔW to be
  roughly 0.2–0.3 of raw at u50). EMA state + step are in every checkpoint; resume refuses a checkpoint without it.
- Checkpoints 0 / 5 / 10 / 20 / 25 / 30 / 40 / 50 (plus `latest` every update): `state.pt` (raw LoRA, optimizer, old
  policy, EMA, RNG, counters) and `lora_raw.pt`, `lora_ema.pt`, `WEIGHTS.json` (sha256 of each).
- Per update (fp32, cheap): `p3_update_norm` = ‖θ_t − θ_{t−1}‖ (actual AdamW step, not LR × updates), `p3_drift_raw`
  = ‖θ_t − θ_0‖, `p3_drift_ema` = ‖θ_EMA − θ_0‖, the pre-clip gradient norm, NFT / reference losses.
- Per checkpoint only (`p3_checkpoints.csv`): ‖ΔW‖_F = Σ_modules ‖s·B·A‖ (s = α/r = 1) for raw and EMA and their
  ratio; gradient decomposition on one FIXED microbatch (first sorted train prompt, 4 Base clips, 4 fixed timesteps,
  weights fixed from the arm's reward): ‖g_NFT‖ (c_ref = 0), ‖g_ref‖ (c_ref-weighted MSE), cosine. Computed with
  `autograd.grad`, RNG and `.grad` buffers restored. CPU test: raw / EMA LoRA, optimizer and EMA after 2 updates are
  bit-identical with the diagnostics on and off.
- Bookkeeping check every update (stop rule 4): 4 distinct prompts, 16 rollouts, 64 terms, 1 optimizer step, 1 EMA
  update (or a logged zero-signal skip).

## 5. Validation, stop rules, selection (prereg §5–§7)

- In-chain (lane 0, inside the stage item): Base at round 0 (the shared formal round 0 is copied only if its `gpu`
  equals this card, otherwise generated here with the zero-effect check), EMA at 10 / 20 / 25 / 30 / 40 / 50 and raw
  at 25 / 50; 20 VAL prompts, paired seeds `seed_for("expr4_val", id)`; M3, CE, PQ, AB_z, R1, R2, CLAP, KL-PaSST,
  spectral, FAD (descriptive), unified drift. Round 5 is a save-only checkpoint.
- Stop (writes `P3_STOP.json`, the arm never resumes, other arms continue): nonfinite loss / gradient / reward /
  advantage or audio; OOM after the existing fallback; > 2 of 16 rollout clips silent (peak < 1e-4) in 3 consecutive
  updates; > 2 of 20 validation clips silent; bookkeeping mismatch; severe collapse of any validated set vs Base
  (mean ΔCLAP < −0.05 or mean ΔKL > +0.50 or > 2 invalid clips) — EMA at every val round, raw at 25 / 50 (A1.3).
  FAD and "reward barely moves" are never stop rules.
- §7 selection (`p3_val_summary.json`, recomputed after every val round): EMA candidates {10, 20, 25, 30, 40, 50} with
  ΔCLAP ≥ −0.01 and ΔKL ≤ +0.05; max mean (z_M3 + z_AB)/2; ties → earlier; none → NA. Only the arm's own VAL
  records are used; `selection_final` is written once round 50 is validated.

## 6. Items (TBD-IMPL fill-in)

| item | type | lane | after / after_ended | est. min |
|---|---|---|---|---|
| `P3_CAL` | p3_calibration | 1 | — | 25 |
| `P3_VALREF` | p3_val_refs | 1 | — | 10 |
| `P3_R{0,1,2}_S1` | p3_train (→ u5) | 0 | P3_CAL, P3_VALREF | 15 each |
| `P3_R{0,1,2}_S2` | p3_train (→ u25) | 0 | ended: all three S1 | 30 each |
| `P3_R{0,1,2}_S3` | p3_train (→ u50) | 0 | ended: all three S2 | 35 each |
| `P3_RAWEMA_R{0,1,2}_S2` | p3_ckpt_eval (5/10/20/25) | 1 | own S2 | 25 each |
| `P3_RAWEMA_R{0,1,2}_S3` | p3_ckpt_eval (30/40/50) | 1 | own S3 | 20 each |
| `P3_TEST_B0` | p3_test (B0) | 0 | ended: all three S3 | 10 |
| `P3_TEST_R{0,1,2}` | p3_test (EMA u50, raw u50, val-selected) | 0 | ended: all S3 + P3_TEST_B0 | 30 each |
| `P3_TEST_B123` | p3_test (B1, B2, B3) | 0 | ended: the three arm tests | 25 |
| `P3_TEST_STATS` | p3_test_stats (CPU) | 1 | ended: all test items | 10 |

- Lane-0 order is enforced by the `after` / `after_ended` edges: S1 ×3 → S2 ×3 → S3 ×3 → B0 → arm tests (EMA u50
  record first inside each item) → B1–B3. No arm's test can start while another arm's training is unfinished.
  S2 / S3 / test items use `after_ended`, not `after`: a stopped arm's later items end at once (the handler
  refuses NonRetryable without the previous stage's checkpoint or with `P3_STOP.json`), so they never block the
  other arms. Every YAML has `priority: PRIO_TBD` and `lane` as plain fields for the coordinator.
- Calibration seed rule: `seed_for("expr4_p3_cal", sample_id)`, 200 TRAIN prompts in train order, Base LoRA,
  CFG 1, 50 steps, 10 s; restartable from its scores.csv. Abort rule as prereg §3.
- Test seed rule: `seed_rule: formal_test` = `seed_for("expr4_test", id)`, the seed of the existing formal
  `outputs/{baseline,ddpo,diffusion_nft}` test clips (read-only check: 100 rows each, RTX 5090, 10 s, 48 kHz), so
  B0–B2 clips can be reused when card, prompts, seed, settings and wav sha256 all match (checked per clip; otherwise
  regenerated and labelled). `seed_rule: evd_k0` (`seed_for("expr4x_gen", id, "0")`) is available; it forces B0–B2
  regeneration. Every clip set is (re)scored by the same evaluator on the same card.
- Minutes are estimates, not measurements: ~60 s per update (4× the formal NFT round: 51 min / 200 rounds including
  validation on the 5090), ~1.5 min per validated 20-clip weight set, ~2.5 s per test clip + scoring. Per arm ≈ 80 min
  of lane 0 (S1 15 + S2 30 + S3 35); lane-0 total ≈ 3 × 80 + 10 + 3 × 30 + 25 ≈ 6.1 h. S1 records seconds per update
  and peak VRAM (`seconds_per_update_mean`, `peak_vram_gb_max` in the item result) — re-estimate from S1.

## 7. Environment needed by the items (controller env, not in git)

- `EXPR4_AUDIOBOX_PYLIB` — directory holding the vendored `audiobox_aesthetics` 0.0.4 package + `vendor_rm`
  (`audiobox_features.py`); `EXPR4_AUDIOBOX_SNAPSHOT` — the official checkpoint snapshot. The weights file is checked
  against sha256 `a5a3c241…d014e` before use. Official preprocessing (the package's own resampling / windowing),
  official CE / PQ heads; stereo is averaged to mono before scoring (one score per clip).
- `EXPR4_MUSICCAPS_AUDIO` — course MusicCaps mp3 archive for `P3_VALREF` (read-only check: 19 of 20 VAL ytids present;
  KL / FAD of validation then use 19 prompts, `min_refs: 18`).
- M3 is the existing M3 reward of the controller runtime (checkpoint, weights and preprocessing unchanged).

## 8. Tests run (CPU, this laptop, `CUDA_VISIBLE_DEVICES=-1`)

- `test_phase3_math.py` 11 passed; `test_phase3_port.py` 5 passed; `test_phase3_trainer.py` see the hand-back report.
- Existing suites touched by the port: `test_policy_v1.py` 15 passed, `test_ext_train_estimators.py` 6 passed,
  `test_ext_train_variant.py` 15/15 passed (the resume test passes alone; the full file run hit the known Windows
  access violation inside torch's CUDA probe in another thread — environmental, seen before the port too).

## 9. Risks and not verified

- Nothing ran on a GPU: Audiobox inside the training loop, the real M3 + Audiobox throughput, VRAM with 16 clips per
  update, the 5070 Ti calibration / RAWEMA runtime, `FormalEvaluator` on real audio and the test reference builder are
  untested end to end. S1 is the real-model smoke; a `--mock-rm` plumbing run uses a separate `run_name`.
- The shared formal round 0 is reused only if its COMPLETE.json `gpu` equals the card's name; not checked on the
  cluster, so the S1 items may generate their own Base round 0 (20 clips, a few minutes).
- B3 = `P2_Q4_modern_highstrong_s42` round 200 (Phase 2 NFT, c_ref 1, seed 42, LR 1e-4) is my reading of prereg §1;
  it has no test clips and is regenerated in `P3_TEST_B123`.
- Validation KL / FAD use 19 of 20 VAL prompts if the missing MusicCaps clip stays missing.
- The test-reference builder (`p3_eval.test_refs`) reads `data/test.csv` `reference_path` (fallback
  `data/references/<id>.wav`); not run on the real tree.
- Results are single-seed; optimised rewards (M3, CE, PQ, AB, R1, R2) are not independent quality evidence.
