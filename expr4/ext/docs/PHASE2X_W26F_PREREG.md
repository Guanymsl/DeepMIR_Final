# Wave 26f prereg: Rubric single-factor additions and cross-matched regularization strength

Written 2026-12-21 ~05:00Z, before any of these runs. Code change: none. Every arm uses override keys that existing code already supports, resolved and checked on the lab host: each YAML resolves through `apply_overrides`, its `expected` block equals `expected_counts`, and all fingerprints are distinct. All arms are seed 42, single-seed, descriptive. No arm here is a reproduction of a paper.

## A. Rubric single-factor additions (RTX 5070 Ti, lane 1; ablation)

**Question.** Which single Rubric-recipe change, added alone to the formal ACE-Step 1.5 NFT, moves the policy and/or harms quality?

The question complements the deployed Rubric-approx leave-one-out (LOO) items. Each LOO item removes one factor from the approx recipe: lr1e4, groupstd, cref1e4, ts4. Together they make a partial 2⁴ factorial on the same card at the same budget:

| Corner | Factors |
|---|---|
| base (control) | none |
| single additions (this wave) | one factor |
| LOO (deployed) | three factors |
| approx (deployed) | all four |

The four approx factors are pooled advantage, lr 3e-4, c_ref 1e-3 and 39 timesteps. One Rubric-recipe factor that the approx omitted is added singly here: P = 8 × G = 4 with raw batch-wide std. (Review 26f blocker: adapter EMA 0.9 is NOT tested here. In `train_variant`, `ema.use_for_eval` is validated but never read; validation and EVD use the raw weights, so an EMA arm would reproduce the base arm. EMA evaluation needs new code and moves to the Rubric-port track.) LoRA r32/α64, 40 steps/shift 3 and fp32 are not supported by existing code; they belong to the separate Rubric-port track.

**Arms** (125 updates; checkpoints and validation at 0/50/100/125; D100 EVD; same card as the LOO, approx and `P2_WS2_*` controls):
- `P2_RSF_base_s42`: formal NFT, control.
- `P2_RSF_pooled_s42`, `P2_RSF_lr3e4_s42`, `P2_RSF_cref1e3_s42`, `P2_RSF_ts39_s42`: one approx factor each.
- `P2_RSF_p8bstd_s42`: the omitted multi-prompt / batch-std factor.
- `P2_RSF_smoke`: 3 rounds each of (P8 + batch std + EMA state) and (EMA state), with a checkpoint-restore test and no EVD. The P>1 path has never run on the real model. p8bstd lists the smoke in `after`; a smoke FAIL stops it.

**Ordering.**
- The five short arms (≈50 min each) may run while lane 1 is otherwise idle. They can delay a Phase 3 lane-1 analysis item (RAWEMA/STATS) by up to two arms (queue depth 2). Phase 3 training and tests are on lane 0 and are unaffected.
- ts39 (≈160 min) and p8bstd (≈400 min) also wait (`after_ended`) for `P3X_TEST_STATS_s43/s44`, so they never delay a Phase 3 analysis.

**Reported.** For every arm versus `P2_RSF_base_s42` and versus the same-card Base: ΔM3, ΔCLAP, ΔKL-PaSST, ΔFAD with the existing paired bootstrap, the GQ verdict, LoRA drift and reference deviation. A factor's main effect is reported two ways, as (single − base) and (approx − its LOO), and is labelled as single-seed descriptive. No factor is called "the cause" of the approx collapse unless both estimates agree in sign and the single-add arm alone fails GQ.

## B. Cross-matched regularization strength (RTX 5090, lane 0; ablation)

**Question.** Is DDPO's near-zero movement in Phase 2 explained by the strength of its KL regularizer?

The algebra is in `DDPO_NFT_REGULARIZATION_MATH`: per element, KL = w_k · MSE_v with w_k = b_k²/(2σ_k²). The uniform-grid mean of β·w_k at β = .04 is 4.428e-3, and NFT's formal c = 1e-4 corresponds to β = 9.03e-4.

**Arms** (formal methods, 200 updates, D100 EVD, same card as the formal DDPO/NFT and their Base):
- `P2_XM_nft_c4428em6_s42`: NFT with DDPO-strength reference regularization.
- `P2_XM_ddpo_b903em6_s42`: DDPO with NFT-strength regularization.

**Ordering.** Both carry `after_ended: [P3X_TEST_R0_s44, P3X_TEST_R1_s44, P3X_TEST_R2_s44]`, so they cannot run before the Phase 3 chain ends. The controller backfills free slots, which is why this barrier is needed (wave 26e, review B1).

**Predictions, recorded now:**
- If regularizer strength is the main reason DDPO does not move, the DDPO β 9.03e-4 arm moves clearly more than formal DDPO (ΔM3 vs Base > +.05), and the NFT c 4.428e-3 arm moves clearly less than formal NFT.
- If DDPO β 9.03e-4 still shows ΔM3 ≈ 0 (|ΔM3| ≤ .05), the estimator or LR, not the regularizer strength, is the more likely explanation. The matched-LR results already point that way.

These are descriptive single-seed statements, never causal claims. The matched-shape variants (weighted vs unweighted MSE) are a separate track with its own prereg.

## Gates and what is not claimed
- No automatic replication is deployed in this wave. Any s43/s44 follow-up needs its own prereg, with a mechanical condition written before it is deployed.
- Existing GQ rules and tolerances are used unchanged. Test-set (final) results are never used here.

## Compute (estimates)
- Lane 1: 5 × ≈50 min (base + 4 single factors) + ts39 ≈160 + p8bstd ≈165–400 + smoke 25 ≈ 9–13 h on the RTX 5070 Ti.
- Lane 0: ≈51 + 48 min ≈ 1.7 h on the RTX 5090, after Phase 3.
