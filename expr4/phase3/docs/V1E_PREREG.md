# V1E: ACE-Step v1 DiffusionNFT with the Mean Ensemble reward (pre-registration)

Written 2026-12-22 (~12:00 TW), wave 27b. No V1E calibration clip, training round, generation or score exists at this
point. Direction: the user's 2026-12-22 instruction, which asks for the Mean Ensemble first with three seeds. The run must
use the same LR, reference coefficient, LoRA, updates, rollouts, EMA and seeds as v1 single-reward NFT. Reward
normalisation may use train / validation data only. The work must end in a formal evaluation, statistics and listening
audio for the 12 public prompts. Nothing in this document may change after the first V1E record (calibration, training
or test) is written. The one exception is a dated amendment appended at the end that states it was written after
results; such an amendment is descriptive only.

Revision 2 (2026-12-22, before any V1E record): the listening audio is for local listening by the user first; whether it
goes onto the listening website is the user's decision (§5); §3 states exactly how the lane-0 order after V1D works
(priority, not a dependency). No design value changed.

Revision 3 (2026-12-22, before any V1E record; independent review of wave 27b, blocker B1): no V1E item may depend on a
v1 DDPO item, directly or through another item. A V1D failure leaves `V1C_STATS_DDPO` without a record, so the earlier
lane-2 order (`V1E_TEST_s42` after `V1C_STATS_DDPO`) could have stalled the V1E evaluation forever. `V1E_TEST_s42` now
waits for `V1C_TEST_STATS` and its own training (§7), and the figures of the V1C DDPO statistics are their own item
(`FIGS_V1D`), so `FIGS_V1C` waits for the NFT statistics only. §7 also lists the two listening-audio items of the same
wave (1.5 R0 / R2, not V1E) and corrects the EVD-phase memory estimate. No design value changed.

## 1. Question

Take the v1 NFT formal recipe (ACE-Step v1 3.5B, DiffusionNFT arm A3, c_ref 1e-4). Replace its single reward M3 with the
Phase 3 Mean Ensemble R1 and keep every other training setting fixed. Does the trained model then differ, on prompts that
took no part in any decision, from:

- **H1 (primary): v1 NFT formal at the same training seed.** Each seed is a paired comparison `E_s4X` vs `F_s4X`, with `F` as
  the comparator. A GQ label and a success layer are reported per seed, and replication is checked over the three seeds.
- **H2 (secondary): v1 Base.** `E_s4X` vs `V0`, reported as the number of seeds with GQ PASS (of 3).

The ACE-Step 1.5 R0 / R1 / R2 study ("does the ensemble help on 1.5") runs separately. V1E neither waits for it nor reads
it.

## 2. Reward

- **Raw scores per clip.** All three come from the Phase 3 training scorer (`ext/p3_reward.P3Scorer.raw`):
  - M3 (Robust_RM 087c9469, M3 weights 07e44165): the same M3 server and adapter as v1 NFT formal.
  - CE and PQ: official Audiobox Aesthetics, weights sha256 pinned in `ext/p3_reward.AB_SHA256`.
- **Mean Ensemble R1** (exactly `ext/p3_math.components`, unit-tested against it). μ and σ are the population statistics
  (ddof 0) of the V1E calibration (§3):
  - z_k = (r_k − μ_k) / max(σ_k, 1e-6) for k ∈ {M3, CE, PQ};
  - AB_raw = (z_CE + z_PQ) / 2;
  - z_AB = (AB_raw − μ_AB) / max(σ_AB, 1e-6);
  - **R1 = (z_M3 + z_AB) / 2**.
- **Use in training.** R1 replaces M3 as the per-rollout training reward. The advantage is the v1 NFT formal one,
  unchanged: group-standardised over the G = 4 clips of the round's prompt, A = clip((R1 − mean_g) / (std_g + 1e-4), ±5).
  - Group standardisation removes any positive affine change of one reward. The calibration therefore matters only through
    the relative weights of the three raw scores:
    R1 = m3 / (2 σ_M3) + ce / (4 σ_AB σ_CE) + pq / (4 σ_AB σ_PQ) + const.
  - The calibration item records these effective weights.
- **One known non-identity.** The 1e-4 in the advantage denominator now applies to R1 units instead of raw M3 units. The
  M3 calibration std is about 0.8, so the two scales are of the same order, and the term is negligible next to group stds.
  It is recorded and not corrected.
- **Unchanged.** Validation (20 VAL prompts, rounds 0 / 50 / 100 / 150 / 200, column `m3`) and the D100 EVD keep scoring M3
  and the EVD metrics with the same code as v1 NFT formal. Validation selects nothing (round 200 is fixed).
- **Logs.** In V1E the training-log reward columns (`raw_rewards`, `reward_mean`, `reward_std`) hold R1. The per-clip raw
  components are logged as well (`v1e_m3`, `v1e_ce`, `v1e_pq`, `v1e_z_m3`, `v1e_z_ab`, `v1e_R1`). These are descriptive
  only.

## 3. Normalisation data (`V1E_CAL`): v1 Base outputs on train prompts only

- **Data.**
  - Prompts: the 200 prompts of `data/train.csv`, in the formal order (`common.train_sequence`).
  - Clips: one clip per prompt with seed `seed_for("expr4_p3_cal", sample_id)`, the Phase 3 calibration rule.
  - Model: the v1 initial LoRA (B = 0, init seed 42), i.e. v1 Base.
  - Generation: CFG 1, 50 steps, 10 s, the pinned v1 sampler (shift 3, 108 frames cut to 10 s), through the
    validation / test generation path (`policy.generate`).
  - Scoring: `P3Scorer.raw`, the training scorer.
  - Statistics: population mean and std of M3, CE, PQ and AB_raw (`ext/p3_math.calibration_stats`).
- **Splits.** VAL is not needed, since 200 train clips match Phase 3's n.
- **TEST is never read.** The statistics define the training reward, so any test audio in them would leak the test set
  into training. The item refuses any split other than train and checks that its prompt ids are disjoint from the TEST
  and VAL ids.
- **Why not the existing `P3_CAL`.** P3_CAL holds ACE-Step 1.5 Base statistics. The Phase 3 recipe standardises against
  the trained model's own Base, and v1 Base scores come from a different distribution.
- **Card and time.** The 5090 (lane 0, the V1E training card), at priority 114: ordered after the v1 DDPO items
  (110–113) by priority and before `V1E_smoke` (which needs `V1E_CAL` PASS). The order after V1D is a priority, not a
  dependency, so that a V1D failure cannot block V1E (rev 3: the same holds for every V1E item, evaluation included,
  §7). The controller keeps up to two jobs per lane in Slurm, so
  `V1E_CAL` / `V1E_smoke` can take the second slot while a V1D item still waits for its own predecessor (V1D smoke or
  s42); they may therefore run between V1D items, delaying V1D by about their 20–30 min. V1D reads nothing V1E writes,
  so this changes no result. All parameters are fixed here, before any V1E result. The item writes a manifest of its
  clips (sha256 per clip) and records the GPU.
- **Abort.** Any non-finite score, or any std < 1e-3, ends the item FAIL with no training: the V1E training items need
  `V1E_CAL` PASS (controller `after`).
- **Pinning.** Each training item reads `ext/V1E_CAL/calibration.json` and refuses unless:
  - its sha256 equals the output sha256 in `ext/V1E_CAL/STATUS.json` (state PASS);
  - split = train, n = 200, and there are no problems;
  - its ids are exactly the first 200 train ids.

  The sha256, the four (mean, std) pairs and the id-list sha256 are written into the resolved training config
  (`train.ext.reward`), so the train fingerprint covers them.

## 4. Fixed parameters: V1E vs v1 NFT formal

Checked in code: both training configs are resolved, and the only differing entries are `train.ext.reward` and its name
in `train.ext.changed` (unit test `test_w27b_v1e.py`).

| | v1 NFT formal (`P2_V1_nft_formal_s4X`) | V1E (`V1E_nft_mean_s4X`) |
| --- | --- | --- |
| model / sampler | ACE-Step v1 3.5B (weights 82cd0d7b), shift 3, 50 steps, CFG 1, 10 s, bf16 | same |
| method | DiffusionNFT (arm A3), β 1.0, old_decay_type 1 | same |
| learning rate | 1e-4 (AdamW, constant) | same |
| reference coefficient c_ref | 1e-4 | same |
| AdamW wd / betas / eps, grad-norm clip | 0.01 / (0.9, 0.999) / 1e-8, 1.0 | same |
| precision | bf16 autocast, fp32 LoRA master, tf32 off | same |
| LoRA | r 8, α 8, dropout 0, to_q / to_k / to_v / to_out.0, init seed = training seed | same |
| updates (rounds = optimizer steps) | 200 | same |
| rollouts | 1 prompt × G 4 per round = 800 clips, 4 timesteps per clip (3,200 backward calls) | same |
| advantage | group std, eps 1e-4, clip ±5 | same (on R1, §2) |
| EMA | none (the v1 backend refuses the `ema` override; the evaluated weights are the trained `lora`) | none (same) |
| training seeds | 42 / 43 / 44 (prompt order, rollout seeds and timestep draws salted by the seed) | same |
| checkpoints, validation | rounds 0 / 50 / 100 / 150 / 200; 20 VAL prompts, M3 | same |
| D100 EVD | round 200, 5090 | same |
| training card | lane 0, RTX 5090 | same |
| **reward** | M3 | **R1 = (z_M3 + z_AB) / 2 (§2), V1E_CAL statistics** |

The prompt order, rollout seeds and timestep draws depend only on the training seed. Round 1 of `E_s4X` and `F_s4X`
therefore uses the same prompt, the same initial weights and the same noise, and the runs diverge only through the reward.

> **Correction, 2026-12-31.** The prompt order does not depend on the training seed, as the table and the sentence above say. It is a fixed column
> of the locked training split and is the same for seeds 42, 43 and 44. The training seed sets the start of the adapter, the rollout seeds, the
> timestep draws and the forward noise. The comparison of `E_s4X` with `F_s4X` is not affected. The runs were finished when this was written.

**Non-training differences (recorded).**
- The scorer also loads Audiobox (about 1–2 GB more card memory).
- The jobs run under the wave-27a launcher, a software watchdog. It polls tree RSS + swap every 0.5 s and the card every
  1 s, and stops only its own job at tree memory ≥ the item's mem_gb, card ≥ 85 % or node MemAvailable < 6 GiB. It also
  sets MKL / OpenBLAS / NumExpr threads equal to OMP_NUM_THREADS. **It is software protection, not a cgroup hard limit.**
- The code commit differs. The formal and v1 NFT code paths are unchanged, which the legacy-fingerprint and old-behaviour
  tests check.

## 5. Evaluation protocol

- **TEST, ws3 (lane 2), the V1C protocol unchanged** (`V1C_PREREG.md` §3):
  - backend acestep_v1, CFG 1, 50 steps, 10 s, one clip per prompt, seed rule `formal_test`;
  - Phase 3 test evaluator; test references `ext/P3_TEST_shared`;
  - calibration `ext/P3_CAL/calibration.json`, used only for the descriptive z / R columns, as for every V1C record.
    Raw M3 / CE / PQ deltas do not depend on any calibration.
  - Records `E_s42`, `E_s43`, `E_s44` = `ext:V1E_nft_mean_s4X:r200`, one item per seed.
  - The comparators `V0` (`V1C_TEST_BASE`) and `F_s4X` (`V1C_TEST_s4X`) are the V1C records on the same card with the same
    seeds; they are never regenerated.
  - Loading: `p3_eval.ext_state` refuses unless the training item is STATUS PASS with a complete round-200 checkpoint
    trained from its own LoRA init (the run's resolved init seed).
- **Statistics (`V1E_TEST_STATS`, CPU).** Records: V1C_TEST_BASE, V1C_TEST_s42–s44 and V1E_TEST_s42–s44.
  - Every record is compared with `V0`, plus the named pairs `[E_s4X, F_s4X]` with F as comparator.
  - Method: prompt-paired bootstrap, 4,000 draws (numpy `default_rng(42)`); FAD difference with 1,000 prompt resamples
    (seed 42); GQ label (`ext/p3_math.gq_gate`, margins unchanged); success layer.
  - Replication groups: `v1e_mean` (E vs V0), `v1e_vs_nft_formal` (E vs F per seed) and `nft_formal_c1e-4` (F vs V0, for
    reference).
  - The item refuses records from several cards, seed rules or backends.
- **Replication** (metric level): the three seeds' mean deltas all have one strict sign AND the s42 CI excludes 0. A
  missing seed means "not replicated".
- **Low-pass monitoring** (`COMPLETE_RESEARCH_REPORT` §0.5): spectral centroid / roll-off drop vs the comparator:
  - < 5 %: no note;
  - 5–10 %: noted;
  - ≥ 10 %: flagged.
- **D100 and listening audio.** Each training item writes its own D100 EVD of round 200 on the 5090 with the same
  code and seed rule as v1 Base EVD and v1 NFT formal: `seed_for("expr4x_gen", prompt_id, "0")`, CFG 1, 50 steps. The 12
  public prompts (x_dev_001 004 008 010 026 030 048 061 066 074 077 079) are therefore generated directly for
  E_s42–s44 and can be placed beside the existing v1 Base / NFT clips for local listening. They are D100 clips, never
  TEST clips. After training, each item's `EVD_COMPLETE.json` / `per_clip.csv` is checked to confirm the 12 clips exist.
  Whether the clips go onto the listening website is the user's decision; this design makes no website request.

## 6. What counts as success (layers, never merged)

0. **Reward.** M3, CE, PQ, z_AB and R1 are optimised by V1E. CE and PQ are inside R1, so a CE / PQ gain over F is not
   independent evidence. A reward gain never counts as success.
1. **Layer A.** Only a GQ PASS counts.
   - A PASS with FAD or KL-PaSST significantly better is labelled **A**.
   - A PASS reached only through CLAP is labelled **A(CLAP)**, because CLAP shares the LAION-CLAP audio encoder with M3.
2. **Layer B.** NONINF = "not worse beyond the margins". It is never reported as an improvement.
3. **Human preference.** Not measured here. A listening result counts only under its own pre-registered analysis.

**Decision rules.**
- "On v1 the Mean Ensemble improves on single-reward NFT" requires all of the following for at least one of FAD or
  KL-PaSST:
  - `E_s42` vs `F_s42` is GQ PASS at layer A on that metric;
  - that metric replicates over the three seeds (E vs F).
- Other outcomes and how they are reported:
  - single-seed layer A: "single-seed evidence";
  - A(CLAP): reported as A(CLAP);
  - NONINF: "not worse than single-reward NFT";
  - FAIL: reported as FAIL.
- H2: report the count of GQ PASS vs `V0` (of 3), with layers.
- Strength order, as in §0.5: human > replicated A (FAD / KL) > single-seed A > A(CLAP) > B > reward only.

## 7. Items, order, resources

| item | lane / card | priority | waits for | estimate / controller minutes | mem / CPUs |
| --- | --- | --- | --- | --- | --- |
| `V1E_CAL` | 0 / 5090 | 114 | (priority only: after v1 DDPO 110–113, §3) | 10 / 30 | 40 GB / 6 |
| `V1E_smoke` (3 rounds, resume test, no EVD; not a result) | 0 / 5090 | 114 | `V1E_CAL` PASS | 10 / 30 | 48 GB / 8 |
| `V1E_nft_mean_s42`, `_s43`, `_s44` | 0 / 5090 | 115 / 116 / 117 | `V1E_CAL` and `V1E_smoke` PASS | 47 / 105 | 40 GB / 6 |
| `V1E_TEST_s42` | 2 / ws3 | 21 | `V1C_TEST_STATS` ENDED and own training ENDED | 10 / 30 | 16 GB / 8 |
| `V1E_TEST_s43` → `_s44` | 2 / ws3 | 22 / 23 | previous V1E test ENDED and own training ENDED | 10 / 30 | 16 GB / 8 |
| `V1E_TEST_STATS` (CPU) | 2 / ws3 | 24 | `V1C_TEST_BASE`, `V1C_TEST_s42`–`s44` and `V1E_TEST_s42`–`s44` ENDED | 10 / 30 | 16 GB / 4 |

- **Lane 2 (rev 3).** `V1E_TEST_s42` waits for `V1C_TEST_STATS`, the last lane-2 item that does not depend on v1 DDPO, and
  for its own training. The V1E chain itself stays strict (s43 after s42, s44 after s43, STATS after all seven tests). One
  GPU job at a time on ws3 is kept by Slurm: every controller job asks `--gres=gpu:1` and the node has `Gres=gpu:1`.
  Priorities 17–20 < 21 put the V1C DDPO tests first whenever both are ready; with two jobs per lane in Slurm, a ready
  V1E test can also take the free slot between two DDPO tests. No V1E item depends on `P2_V1D_*`, `V1C_TEST_DDPO_*` or
  `V1C_STATS_DDPO`, directly or transitively.
- **Estimates.**
  - v1 NFT formal measured 42.0–43.5 min on the 5090 (peak RSS 7.2 GB, card 13.1 GB). V1E adds Audiobox scoring of 4 clips
    per round and one model load. Expected peaks: training phase RSS 8.5–9.5 GB, card 14.5–15.5 GB of 32 GB (the 85 %
    stop is 27.2 GB). The training reward stays loaded during the D100 EVD, so the EVD phase is the highest: card up to
    about 15.8 GB, RSS up to about 11 GiB (rev 3; `V1E_smoke` has no EVD, so this phase is first measured by s42).
  - The calibration is 200 v1 clips plus scoring; v1 Base EVD (100 clips) took 3.5 min on the 5090.
  - Test items: one model × 100 clips, as `V1C_TEST_DDPO_s4X`.
- **Analysis-only items (no decision).** `FIGS_P3E`, `FIGS_V1C`, `FIGS_V1D` and `FIGS_V1E` (lane 1, CPU, priority 84) draw
  PNG + CSV + md summaries from the existing statistics files. They read results only and write only their own folders.
  Each waits only for the statistics it draws: `FIGS_P3E` for `P3E_TEST_STATS_s42`–`s44`, `FIGS_V1C` for
  `V1C_TEST_STATS`, `FIGS_V1D` for `V1C_STATS_DDPO`, `FIGS_V1E` for `V1E_TEST_STATS` (rev 3: the DDPO figures were split
  out of `FIGS_V1C`).
- **Listening audio of the same wave, not V1E (rev 3).** `P3EL_R0_s42_u200` and `P3EL_R2_s42_u200` (lane 2, ws3, priority
  25, 15 / 45 min, 16 GB / 8) are exact mirrors of `P3EL_R1_s42_u200` (V1C_PREREG §8): ACE-Step 1.5 R0 / R2 seed 42 at
  u200, EMA (primary) and raw, plus the same-card 1.5 Base, on D100 (which contains the 12 public prompts), CFG 1, 50
  steps, seed `seed_for("expr4x_gen", pid, k)`. Each waits for `X00_devset` PASS and its own `P3E_*_s42_S5` ENDED. For
  local listening by the user (no website request); they select nothing and feed no decision.

## 8. Failure handling

- The controller never relaunches a recorded item, so there is no automatic retry.
- At most ONE reviewed `_r2` per failed item, with every setting unchanged. Specifically:
  - training items restart from scratch;
  - for a test item, the whole V1E TEST set (and V0 / F, if the card changes) is regenerated on one card. Records are
    never mixed across cards.
- A `V1E_CAL` FAIL stops the V1E arm. Training never starts on a failed or replaced calibration without a new dated
  amendment written before any V1E training round.
- There is no change of LR, c_ref, rounds, G or seeds, and no extra seed, because of any result.

## 9. What V1E does not claim

- **Not a claim about rewards.** A higher M3 / CE / PQ / R1 does not show that the ensemble is better.
- **No comparison with ACE-Step 1.5 R1.** The models differ, and the recipes differ: 1.5 R1 uses 4 prompts per round,
  batch-std advantages and EMA. Values from the two are put side by side only descriptively.
- **Only the mean.** The Min Ensemble (R2) is not run for v1.
- **Seed variability.** CIs are prompt uncertainty only; seed variability enters through the three-seed replication rule.
- **No selection.** TEST and D100 results select no checkpoint, add no seed and change nothing in this design.
- **Scope of the z-scales.** They are v1-Base statistics on train prompts. They define this reward only and are not a
  general normalisation of the three scores.
