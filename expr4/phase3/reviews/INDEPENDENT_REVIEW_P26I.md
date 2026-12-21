DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 41b228dc8cdbc951defa72b932c07c2b199fb173b6054ec6a238ed6867aa1f9f (554 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2
# Independent review: wave 26i (matched-shape regularization + Rubric NFT port), commit 9b095a0, plan dde7c34e -> 5cddaf88

Blockers: none. Everything was read from `git show 9b095a0:` and from the candidate folder. I ran no GPU job and changed no repo file.

## 1. Math: PASS
- **w_k.** Re-derived from gcca `GuidedPolicy.transition` (flow_sde).
  - t<1: b_k = (1+a²/2)Δt and σ_k² = a²t(−Δt)/(1−t), so w_k = b_k²/(2σ_k²) = (1+a²/2)²(−Δt)(1−t)/(2a²t).
  - t=1: w_0 = (−Δt)(1−t_1)/(2a²).
  - Recomputed numerically (K=50, a=0.7): βw_0 = 1.633e-5, βw_49 = 6.200e-2, βw̄ = 4.427964e-3, 1e-4/w̄ = 9.0335e-4. The gap 4.428e-3 vs βw̄ is 8.16e-6 relative. All match prereg §2/§3.
- **Arm (c) equals DDPO's KL.** `ddpo.py:93-94` computes kl = mean((μθ−μref)²)/(2σ²) with x_k shared, so μθ−μref = b_k(vθ−vref) and KL_k = w_k·mean((vθ−vref)²) exactly.
  - c_k = β·w_k; the grid-mean form uses m·w_k/w̄, i.e. β_eff = m/w̄. Both are correct in `reg_match.coefficients`.
  - The NFT override routes c_j into the unchanged `tnft/objective.py:35-36` term `reference_coefficient * deviation`.
  - On the real bf16 model, KL-vs-MSE parity is checked mechanically every round (smoke and arm (c)), rel 1e-3. If it fails, the smoke fails, G0 stops all five arms, and (c) is held under G1. That is a safe failure mode.
- **G1/G2 are mechanical and frozen** (§7). The thresholds 4.4 / 0.80 / GQ / [1/2, 2] are fixed in the prereg and the code. (c) is never replicated. The replication YAMLs need their own review.
- **Rubric gate.** `rubric_gate.py` constants equal prereg §5: D_EDGE 3.314 (i.e. D(25) ≤ 0.663), window 16–25, REFDEV_MAX 9.14e-4, G4 margins via `quality(strict=False)` (−0.01 / +0.5 / +0.05, checked in `phase2_quality_gate.py:152`). D = (α/r)·sqrt(Σ tr((BᵀB)(AAᵀ))) in float64 is correct.
- **Claims are scoped conservatively.** "Matched" means equal uniform-grid mean coefficient. (b) and (e) are labelled "not a KL". Single seed, no equivalence claim, and no Rubric-paper reproduction (§8 table).
- **§10 amendment: accepted as a genuine test-design fix.** I reproduced the mechanism independently with a copy of objective.py on a [1,250,64] fp32 latent, with old = current, w = 0.5 and β = 1:
  - At c = 0 the gradient is exactly 0.
  - At c > 0, the gradient vs the analytic c·∇dev has relative error 1.5e-3 (c 5.6e-4), 8e-3 (c 1e-4) and ≈1 (c ≈ 1e-8).
  - So the original comparison cannot be met in fp32 regardless of the code: two O(1) policy branches cancel around a tiny deviation term.
  - The redesign is tighter on what matters. (b) is an exact spy check that every nft_loss call gets its own c_j. (c) matches the gradient against a hand-built Σ nft_loss(c_j)/(Gn) on the same noise, at the same 1e-5 tolerance. Linearity in reference_coefficient is structural.
  - A wrong index, coefficient, scaling or noise in `nft_update_reg` would fail (b) or (c).
  - The NFT bit-identity tests (None and constant 1e-4 → `torch.equal`) are unchanged.

## 2. Code: PASS
- **No `reference_term`:**
  - `ExtTrainer.update` falls through to `super().update`, and LOG_FIELDS, the code record, `verify_run` and `_log_checks` are untouched.
  - `ddpo_update_reg` and `nft_update_reg` are line-for-line copies; only the reference term is pluggable. With reg=None they make the same calls in the same order, and the lab tests check `torch.equal`.
  - The resolution golden tests are not loosened. 148 entries (xreg at b1ba8eb) and 175 (v1_ddpo) are still compared entry by entry. The v1_ddpo `later` prefix list only excludes the new P2X_REG_/P2X_RUB_ ids from the "unexpected extra keys" check.
- **Merges.** I compared `-U0` diffs:
  - b1ba8eb→b9273dd vs 26edf5c→ea856fa: identical for train_variant.py and run_ext.py.
  - b1ba8eb→9389c2d vs ea856fa→eff3767: identical for run_ext.py.
  - So both additions were kept verbatim. AR2 `ema_D`, the v1 DDPO `_ddpo_log_checks` and the reg hooks coexist.
  - `git diff b1ba8eb 9389c2d -- train_variant.py policy.py` is empty. The pinned shas 96c2ee01… (merged train_variant) and 3ceb8c7a… (policy, = b1ba8eb) match 9b095a0.
- **`code_sha256` change.** Each job runs from its reviewed bundle, checked against the manifest in `run_job.reviewed_run`. Existing items keep their pinned bundles. The new items' dependencies are only checked for PASS, with no code-hash cross-check. `phase2_quality_gate`'s same-digest checks apply only to the old factorial groups.
- **EMA evaluation in `rubric_variant` is real.**
  - Validation uses `_ema_at(r)`: the live EMA, or the checkpoint's `ext_state["ema"]`. It is passed into `_val_generate`, which calls `generate(..., state)`.
  - The EVD uses `weights_override`, which replaces `resolve_model()["state"]` (gen_set reads `mdl["state"]`) and tags `state_sha256` as `ema:<sha>`, so raw clips are never reused.
  - The EVD record carries `weights`, and the gate checks that label.
- **F2.** `rubric_reset_policy`, which raises NonRetryableError on any policy/config mismatch, runs before `T.train`, i.e. before any update.
- **Resume.** Reg coefficients are recomputed deterministically at init and checked against the config grid (rel 1e-12). The smoke has `resume_test` for all five variants. The Rubric gaussian init is redrawn from `init_seed`, EMA is restored from the checkpoint, `_drop_after` archives `val_<alt>`, and the resume-equals-uninterrupted test passes.

## 3. Ordering and dependencies: PASS
- **Lane-0 barrier.** In `gates.e4_payload`, `after` waits for a pending dependency and needs PASS; `after_ended` needs PASS or FAIL. All 11 lane-0 items are gated:
  - REG smoke and RUB smoke_full, base4030_5090, pilot and gate carry the barrier directly.
  - The five REG arms and ckpt_diag are gated transitively through `after: P2X_REG_smoke`.
  - The barrier items P3X_TEST_R0/R1/R2_s44 have not started yet.
- **Lane-1 delay.** `QUEUE_DEPTH = 2` per lane, so a Phase-3 lane-1 item (priority 84) can wait behind at most two controller jobs. The longest new lane-1 item is 180 min, and the new items sit behind the existing RSF/AR2 items (152–166).
- **Dependency states.** All external dependencies are PASS in live/state.json: XS_smoke_train, X00_devset, P2_WS2_ctrl_weak_s42_u200, P2_WS2_clap_parity. Every other dependency is an item of this wave.
- **Excluded full arm.** `P2X_RUB_full_lr1e4_s42` is absent from the plan, no item references it, and the generator lists it under `skipped`.

## 4. Plan: PASS
- **Append only.** The base plan is byte-equal to live (dde7c34e). The first 385 items of the generated plan are identical, exactly 16 are appended, and the top-level keys are unchanged.
- **Spec vs YAML.** Each item's lane, priority, minutes, mem, cpus, after, after_ended, argv, status and accept equal its bundle YAML. The env equals same-lane existing items except the per-item `ACESTEP_PROJECT_ROOT`.
- **Bundle content.** Spot-checked 11 bundle files, all equal to git 9b095a0.
- **Controller code is unchanged.** p24.py, new/, the launcher and the deploy/rollback scripts are byte-identical to 26h, and new/ hashes equal live.
- **Bounds.** Lane 0: max 375 min / 48 GB (limit 600 / 100). Lane 1: max 180 min / 40 GB (limit 1200 / 50).
- **Time limits are 3× the estimates.** The pilot (31,200 backward passes, about 100 min of training plus 2 EVDs) fits 375 min, and the REG arms (about 40 min measured on the 5090) fit 126 min.

## 5. Safety: PASS
- The added lines of `git diff 26edf5c 9b095a0` contain no credentials, tokens, IPs, cluster user names or host names. The rubric test asserts the forbidden-name check.

## Notes (none blocking)
- N1: `test_ext_infer::test_handlers_cover_contract` is a stale exact-set assertion that already fails on b1ba8eb. Adding handlers cannot change its outcome.
- N2: The `P2X_REG_ckpt_diag` estimate (30 min, limit 90) has not been measured: 4,000 pairs × 2–3 backward passes. A timeout only FAILs this analysis item, and nothing depends on it.
- N3: The `P2_WS2_recover_X01b` ledger state is FAIL. Its reviewed retry `_r2` is PASS, so cite the `_r2` output as the lane-1 50-step Base control. This is report-only and not a dependency.
- N4: The Rubric prereg sentence "train_variant.py is unchanged" holds for the port only. In the merged tree the file carries the opt-in x-reg edits, and the moved sha pin is justified by the empty port diff.
- N5: The full arm (1,560 min) exceeds `EXPR4_BOUNDS` lane 0 (600). If the gate PASSes, it needs resumable stages and its own review, as the spec note says.
- N6: The cherry-picked commit e937ce4 carries the teammate's author name and email in its git metadata. Plan items contain cluster paths, as in every prior wave; these are not committed repo files.
- N7: KL/MSE parity on the real model is first exercised by the smoke. Failing it is safe (G0/G1), not a wrong result.
