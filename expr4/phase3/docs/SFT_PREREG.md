# Wave 28: ACE-Step 1.5 SFT as a third generator, and the generator x recipe matrix filled (pre-registration)

Written 2026-12-22 (~17:30 TW), wave 28. No wave-28 record exists at this point: no SFT calibration clip, no training
round, no generation and no score of any item named in §4. Direction: the user's 2026-12-22 instructions (1.5 SFT as the
last batch of core experiments, "fill every empty cell of the matrix", deploy once the ETA exists). Nothing in this
document may change after the first wave-28 record is written; the one exception is a dated amendment appended at the
end that states it was written after results, and such an amendment is descriptive only.

## 1. Questions

Three generators, the same recipes:

| recipe (reward) | ACE-Step 1.5 Base | ACE-Step 1.5 SFT (new) | ACE-Step v1 |
|---|---|---|---|
| untrained | P3_TEST_B0 (exists) | **SFT_BASE** | V1C_TEST_BASE (exists) |
| DDPO formal (M3) | B1 / P2_DDPO_formal_s43,s44 u200 (**test new**) | **SFT_DDPO** | P2_V1D (running) |
| original NFT (M3) | B2 / P2_Q4_high_weak_s43,s44_u200 (**test new**) | **SFT_NFT** | P2_V1_nft_formal (exists) |
| original NFT, mean-ensemble reward (MEANO) | **BASE_MEANO** (F1) | **SFT_MEANO** (F2) | V1E (wave 27b) |
| P3E recipe R0, z(M3) | P3E_R0 (exists) | **SFT_R0** | **V1_R0** (F3) |
| P3E recipe R1, mean of z(M3), z_AB | P3E_R1 (running) | **SFT_R1** | **V1_R1** (F4) |
| P3E recipe R2, min of z(M3), z_AB | P3E_R2 (running) | **SFT_R2** (lowest priority) | not planned |

- **Q1 (generator):** do the three untrained generators differ in M3, CLAP, FAD (descriptive; same-card view §6)?
- **Q2 (algorithm, SFT):** DDPO vs original NFT on SFT, each vs SFT Base and against each other.
- **Q3 (reward hacking across generators):** does original NFT with M3 move SFT the way it moved 1.5 Base (M3 up, CLAP /
  FAD / spectrum worse)? Mechanistic figures (spectrum, centroid, M3 vs FAD) are descriptive.
- **Q4 (ensemble, SFT):** R1 vs R0 under the P3E recipe (only the reward differs), and MEANO vs original NFT (only the
  reward differs).
- **Q5 (F1, 1.5 Base):** MEANO vs 1.5 Base original NFT at the same seed (the V1E design on 1.5).
- **Q6 (F3 / F4, v1):** the P3E recipe on v1: R1 vs R0. Note: V1E's single-reward control is v1 original NFT, not R0;
  F3 / F4 add the R0 / R1 pair under the P3E recipe, they do not replace V1E's comparison.
- **Q7 (SFT R2):** min ensemble on SFT (only if time allows; first to be cut, §8).
- **Q8 (card):** the 1.5 Base B0 / B1 / B2 / P3E R0 / R1 s42 records re-evaluated on ws3 (the SFT / v1 test card) measure
  the card difference ws3 − 5090 (difference in differences); no training.

## 2. Generators

- **ACE-Step 1.5 SFT:** DiT folder `acestep-v15-sft`, `model.safetensors` sha256
  `d4dd3a93870f06720027965b90771f529ab02094b3d29e2518f1d5e097e1af7e`, Hugging Face revision commit
  `c410d249e71ea9385a7b586865e65b1473e1098d`. Same VAE, text encoder and code files as the 1.5 Base folder. A top-level
  `generator: acestep_v15_sft` swaps `train.acestep.model_config` and adds `train.acestep.weights_sha256` (both inside the
  train fingerprint); every policy must report this sha256 (`checkpoint_sha256`) or the run is refused. An SFT LoRA is
  never loaded into another DiT, nor another DiT's LoRA into SFT (`ext/sft.check_same_generator`).
- **ACE-Step 1.5 Base / v1:** unchanged (as Expr4 formal / V1C).
- **Fixed to the 1.5 Base settings for SFT:** CFG 1, 50 steps, 10 s, LoRA r 8 / α 8 on the same target modules, every
  learning rate. These were chosen on 1.5 Base and are reused, not re-tuned (limitation §9).
- **Round 0 / initial rollouts:** an SFT or v1 run always generates its own round 0 (the shared round 0 holds 1.5 Base
  clips); `ext/sft.py` refuses a shared round 0.

## 3. Frozen normalisation

- **SFT_CAL (new, before any SFT training):** the Phase 3 calibration rule (as P3_CAL / V1E_CAL): the SFT Base (B = 0)
  generates one clip for each of the first 200 TRAIN prompts (seed rule `p3_calibration`), then M3 and the official
  Audiobox score them (two passes: generate, release, score). Population statistics (ddof 0) of m3, ce, pq and
  ab_raw = (z_CE + z_PQ) / 2. `FROZEN.json` and the STATUS sha256 freeze the file; the calibration ids must be the first
  200 train prompts and disjoint from VAL / TEST. Every SFT run refuses to start unless `SFT_CAL` is a real PASS with
  matching sha256 (`ext/sft.frozen_calibration`).
- **P3_CAL (1.5 Base):** pinned sha256 `bcd1391c43ea5b11a718a621d38c8c123f9e105704011c317076cff0f08d69f4` (the file
  recorded in its STATUS); BASE_MEANO refuses any other file.
- **V1E_CAL (v1):** as recorded by wave 27b (PASS before this document); V1_R0 / V1_R1 use it through the V1E checks.
- **Training only:** normalisation uses TRAIN prompts only; VAL (20 prompts) is used for checkpoint validation as in
  P3E; TEST (100 prompts) is never seen before the test items.
- **Test scoring:** every test item scores with **P3_CAL** (one common scale for R0 / R1 / R2 columns across
  generators, as V1C / V1E). The cross-generator report publishes each generator's own calibration constants and every
  record's raw M3 / CE / PQ next to the normalised values (MATRIX_* `normalisation.csv`).

## 4. Arms (every arm: seeds 42 / 43 / 44; only the named column differs from the counterpart)

| arm | generator | counterpart (everything else identical) | changed | reward |
|---|---|---|---|---|
| SFT_NFT_s4X | 1.5 SFT | s42: Expr4 formal NFT (train_variant, overrides {}); s43 / s44: P2_Q4_high_weak_s4X_u200 (overrides seed only). LR 1e-4, c_ref 1e-4, r 8 / α 8, 1 prompt x 4 rollouts, 200 updates, no EMA | DiT | M3 |
| SFT_DDPO_s4X | 1.5 SFT | s42: Expr4 formal DDPO; s43 / s44: the u200 point of P2_DDPO_formal_s4X_u600 (constant LR, rounds 1-200 identical to a 200-round run). LR 6e-4, KL β 0.04, clip 1e-4, 1 x 4, 200 updates | DiT | M3 |
| SFT_R0_s4X / SFT_R1_s4X / SFT_R2_s4X | 1.5 SFT | P3E_R0 / R1 / R2_s4X through S5 = u200 (`ext/p3e.resolve_ext`): LR 4e-5, c_ref 1, 4 x 4, 4 timesteps, EMA 0.99, validation / checkpoints as P3E | DiT, normalisation SFT_CAL | z(M3) / mean / min |
| BASE_MEANO_s4X (F1) | 1.5 Base | 1.5 Base original NFT at the same seed (as SFT_NFT's counterparts) | reward | (z(M3) + z_AB) / 2, P3_CAL |
| SFT_MEANO_s4X (F2) | 1.5 SFT | SFT_NFT_s4X | reward | (z(M3) + z_AB) / 2, SFT_CAL |
| V1_R0_s4X / V1_R1_s4X (F3 / F4) | v1 | the P3E recipe as SFT_R0 / R1 on the v1 train section (`train.ext.backend acestep_v1`) | generator, normalisation V1E_CAL | z(M3) / mean |

- MEANO = the V1E reward (`ext/v1e.MeanEnsembleReward`, unit-tested equal to `ext/p3_math`) on the original NFT recipe;
  the advantage, rollouts, LR, c_ref and EMA (none) are those of original NFT. Its single-reward control is original NFT,
  its relation to R1 is "same reward, other recipe".
- The tests in `tests/test_w28_sft.py` pin these differences: the resolved configs differ from their counterparts only in
  `train.acestep.{model_config, weights_sha256}` (SFT), only in `train.ext.reward.*` (MEANO), and only in the v1 train
  section (F3 / F4); the P3E settings (EMA, p3 record, LR, rollouts, prompt order, checkpoints) are equal.

## 5. The P3E recipe in one job (SFT, v1) and the post-hoc gates

P3E ran in stages (u0-50, gate, u50-100, S5 gate, u100-200). For SFT and v1 each arm-seed runs 0 -> 200 in one job
(`ext/sft.py`, types `sft_p3_train` / `v1p3_train`), and the P3E gates are applied afterwards to the run folders:

- **Entry (u50):** every voting arm (R0, R1) has its update-50 checkpoint, no stop rule at or before 50 and its A1.6
  evidence (selection at 50, gradient records at 40 / 50, drift at 30) — `ext/p3e.entry_gate`.
- **S5 (u100):** joint over R0 / R1: open iff no stop at or before 100, both have u100, and at least one arm shows raw
  drift growth >= 10 % (75 -> 100) or raw validation M3 (100) > (50) — `ext/p3e.s5_gate`. Seeds 43 / 44 additionally
  need the seed-42 gates open (as P3E).
- **Final update F:** 50 if the entry gate is closed, 100 if S5 is closed, else 200; lowered to the highest complete
  checkpoint; no record if the arm stopped at or before F. R2 follows the R0 / R1 decision of its seed.
- **Test picks:** `ema_final` (EMA at F, primary), `raw_final` (raw at F, secondary), `valsel` (the EMA checkpoint the
  validation selected up to F; skipped when NA or equal to F, as P3E run_test). A pick skipped by rule is reported as
  "by rule", not as missing.
- **Deviations from P3E, stated:** (i) training continues past a closed gate (one job), but nothing past F enters any
  test or statistic; (ii) the staged P3E gates were voted by the triplet R0 / R1 / R2 (R3 followed); here R0 / R1 vote
  and R2 follows, because R2 is the first arm to be cut (§8) and a voting R2 would make every R0 / R1 test wait for it
  (rev 2, review P28 L1). EMA is the pre-registered primary; raw never replaces it.
- **Ended runs only (rev 2, review P28 B1 / M1):** a test or listening item that resolves `sftp3:` specs waits
  (`after_ended`) for every run the gates read: the arm itself, its seed's R0 and R1 and, for seeds 43 / 44, the seed-42
  R0 and R1; `ext/sft.require_ended` refuses (non-retryable) if any of them has not ended (PASS or FAIL). A closed
  seed-42 entry gate closes the seed-43 / 44 entry gates (staged P3E: their S4 needed S4(42), which ran only behind an
  open entry(42)).
- **Smoke gates:** `SFT_SMK_p3` / `V1_SMK_p3` (2 real rounds, resumed after 1) must PASS before any real arm of that
  generator starts; `SFT_SMK_tv` (3 rounds each of original NFT and DDPO) gates SFT_NFT / SFT_DDPO, `SFT_SMK_mo` gates
  SFT_MEANO and `BASE_SMK_mo` (1.5 Base, P3_CAL; no SFT_CAL dependency, rev 2) gates BASE_MEANO (`requires_pass`: a
  missing or failed prerequisite gives a fast non-retryable FAIL with nothing computed).

## 6. Evaluation

- **TEST:** the formal 100 TEST prompts, seed rule `formal_test`, CFG 1, 50 steps, 10 s, `reuse_formal false`, metrics
  and FAD references as P3_TEST / V1C (`ext/P3_TEST_shared`).
- **Cards:** 1.5 Base records on the RTX 5090 (the card of B0 / B1 / B2): W28B_TEST_NFT / DDPO / MEANO. SFT and v1
  records on ws3 (RTX 5070 Ti, as V1C / V1E). Same-card check on ws3: CARD_TEST_B0 / B12 / P3E. Note: the formal runs
  (`runs/ddpo`, `runs/diffusion_nft`) were trained on an RTX 5070 Ti, their s43 / s44 counterparts and all wave-28
  trainings on the 5090. CARD_STATS (and MATRIX_*) start only after the P3E test statistics ended
  (P3E_TEST_STATS_s42-44), so the same-card P3E numbers are not reported before the P3E results (rev 2, review P28 L3).
- **Listening (local only):** D100 clips (k = 0, the 12 public prompts inside) for SFT Base, the s42 SFT / v1 P3E-recipe
  arms (EMA and raw at F) through gen_eval on ws3, and the EVD clips of the s42 train_variant arms. Blind packs are built
  by the MATRIX_* items with the key outside git. Nothing goes to the listening website or HUMAN_EVAL without the user's decision.

## 7. Statistics and decision rules (as P3E / V1C / V1E)

- Paired bootstrap per TEST prompt against the arm's own untrained generator on its own card (`p3_test_stats`).
- **Three layers:** a reward increase is never success by itself. Layer A = GQ PASS (CLAP lower 95 % bound >= −0.01,
  FAD upper bound <= +0.50, KL upper bound <= +0.05), also reported A(CLAP). Layer B = PASS or NONINF; NONINF is not an
  improvement and not equivalence. Layer C = human preference (only if ratings exist).
- **Replication:** the three seeds have the same sign and the s42 interval excludes 0.
- **Pairs:** R1 vs R0 (EMA, and raw secondary), NFT vs DDPO, MEANO vs original NFT, R2 vs R0.
- **No multiplicity correction** (P3E applies none; stated in every table).
- **Cross-generator:** (i) Δ vs own base on own card; (ii) same-card ws3 with the card difference in differences.
  Absolute cross-generator values are descriptive only; a larger Δ on one generator is not "better" in absolute terms.
- Training-stability figures use only logged columns; a column that was not logged is shown as "not logged".

## 8. Placement, order, cut rules

- **Lane 0 (RTX 5090): all training** (v1 P3E peak ≈ 15–17 GB < 27 GB), priorities 300–336 (below every main item,
  above the 900+ fillers). Rev 2 (review P28 M3): no chain. The smokes and the two Base eval-only tests wait only for
  their own prerequisites (SFT_CAL / V1E_CAL). Every training waits only for the barrier (every surely-ending main
  lane-0 item: the remaining P3E S5 stages, P3E_TEST_R0–R3 x 3 seeds, V1E s43 / s44) and its own `requires_pass`
  items, so after the barrier all wave-28 trainings are READY together and the queue (depth 2, filled by priority)
  runs them in priority order ahead of the 900+ fillers. Priority = importance: smokes, Base eval tests, SFT core
  (NFT, R0, R1 per seed; then DDPO), F1 BASE_MEANO (+ its 5090 tests), F2 SFT_MEANO, F3 / F4 V1_R0 / R1, SFT_R2 last.
- **Lane 2 (ws3): SFT_CAL, every SFT / v1 test, the same-card items and listening**, priorities 30–49, one strict chain
  that follows the lane-0 order (each test after its training).
- **Lane 1 (ws2): statistics and the MATRIX_* report only** (CPU-light).
- No main item depends on wave 28. Before the barrier only the short items (≤ 19 min each) can hold a lane-0 slot,
  like the fillers they rank above; a main item can wait at most for the jobs already queued on its lane.
- **Cut order:** first SFT_R2 (+ its tests, listening, statistics, MATRIX_full), then F3 / F4 as whole arms
  (+ MATRIX_v1p3); cut 2 always includes cut 1 (lane 2 tests R2 after v1). Never a core seed, never a formal test. A cut
  is a documented `hold_set` in a later spec.

## 9. Limitations

CFG / steps / LR chosen on 1.5 Base reused on SFT and v1; card differences (§6, measured by Q8 for 1.5 Base only);
v1 P3E time is extrapolated (v1 original NFT ≈ 1.17 x 1.5); the P3E code paths were validated on the 1.5 policy only
(V1_SMK_p3 gates v1); the post-hoc gates are a reconstruction of the staged protocol (§5); SFT_CAL uses the SFT
generator's own clips, so z-scores are generator-relative (raw values published).
