# V1C: independent confirmation test of the finished ACE-Step v1 NFT checkpoints (pre-registration)

Written 2026-12-22, before any V1C generation or score exists. Wave 27a (third GPU, lane 2 = ws3, RTX 5070 Ti 16 GB).
No model is retrained. Revision 2 (same day, still before any V1C result; the ws3 smoke used `--limit-prompts` runs in a
scratch folder, which are never results) adds the decision layers, the A(CLAP) label, the advance fallback, the watchdog
statement and the P3EL order from the independent review. Revision 3 (2026-12-22 ~11:40 TW, still before any V1C record,
on the user's direction of ~11:20 TW) adds the v1 DDPO formal checkpoints (§9), moves the listening-audio item P3EL to the
front of the lane-2 chain, and records the watchdog as finally built (§7: process-tree RSS + swap; host-memory stops end
with SIGKILL within 5 s) and the resources measured by the ws3 smoke. **Disclosure:** the ws3 smoke ran the real V1C code
on 4 TEST prompts (V0) and on 2-6 TEST prompts (F_s42, S_s42) in a scratch folder; their log lines, which include the
mean M3 / CLAP of those few clips, were displayed to the builder while reading timings. No model, round, setting, prompt
set, metric, margin or decision rule was chosen or changed because of them (DDPO was added on the user's direction, the
chain order and the watchdog for scheduling and safety reasons), and those scratch outputs are never results. Nothing in
this document may be changed after the first V1C record is written, except by a dated amendment appended at the end that
states it was written after results (and is then descriptive only).

Revision 3, implementation note (2026-12-22 ~12:10 TW, still before any V1C record; no design change). (a) The seed-43 /
44 training runs (NFT formal, NFT c=1, DDPO formal) were trained with `overrides: seed`, which also sets the LoRA init
seed, so their reference LoRA is not the seed-42 init; the test code's "same init" check now compares each checkpoint
with the init of the run's own seed, read from the run's resolved config (§9 table corrected). Without the fix every
s43 / s44 item would have ended FAIL before generating. (b) §7 adds the GPU memory measured at a full M3 scoring batch.
A ws3 smoke with the fixed code ran F_s43 / S_s43 / F_s44 / S_s44 on 2 TEST prompts each in a scratch folder; no metric
value of it was displayed (only exit codes, peaks, seeds and LoRA hashes), and it is never a result.

Revision 4 (2026-12-22 ~12:50 TW, still before any V1C record; no design change). Source of the GPU peak: the ACE-Step
v1 generator (7.6 GiB allocated) stayed resident while the M3 / Audiobox scorers and the CLAP-PaSST extractor
subprocess ran, which gave 84.6 % of the card at one full M3 batch (rev 3 note). Change (code only): `p3_test`
generates the clips of every record of an item first, then releases the generator it built (no reference left, `gc`,
`torch.cuda.empty_cache`), and only then loads the scorers. Generation settings, seeds, prompts and every batch size
are unchanged, and so are the scores, which are the same functions of the same waves. Re-measured on ws3 with the real
code (scratch folder, Base + F_s43 + S_s43 on 16 TEST prompts each = two full M3 batches per record): peak whole-card
GPU memory **8,716 MiB = 53.5 %** (generation phase; scoring phase ≤ 7,608 MiB = 46.7 %), peak tree memory 8.1 GiB,
node MemAvailable ≥ 22.5 GiB. Same clips, same scores on real data: the 4 Base TEST clips shared with the rev 3 smoke
(old code) are byte-identical; CLAP, KL-PaSST, M3 and the spectral metrics are identical, and the Audiobox axes differ
by at most 4.8e-7 (relative 1e-7; batch composition 4 vs 16 clips). Only those differences were displayed, not the
values.

## 1. Question

On D100 (the 100-prompt development set) the v1 original-recipe NFT (c_ref 1e-4) was GQ PASS against its own v1 Base in
3 of 3 training seeds, and v1 NFT with c_ref 1 in 2 of 3 (s43 FAIL). D100 was used for the v1 decisions (expansion gate,
reporting). Does the same pattern hold on prompts that took no part in any v1 decision?

- **H1 (primary).** v1 NFT formal (c_ref 1e-4) r200 vs v1 Base on TEST: GQ PASS in 3 of 3 seeds.
- **H2 (secondary).** v1 NFT c_ref 1 r200 vs v1 Base on TEST: number of seeds with GQ PASS, compared with D100's 2 of 3.

## 2. Data and models

- **Prompts.** The 100 TEST prompts of the locked Expr4 data (`data/LOCK.json` sha256 `9564152b…`), the same rows as the
  Phase 3 test. No v1 item ever read the test split: v1 smoke, v1 Base EVD and v1 training used train / VAL / D100 only.
  The TEST set was opened before only for the ACE-Step 1.5 Phase 3 tests, never for a v1 model or decision.
- **References.** The existing Phase 3 test references `ext/P3_TEST_shared/test_refs` (FAD and KL-PaSST), and the Phase 3
  calibration `ext/P3_CAL/calibration.json` (only for the descriptive z / R columns).
- **Models (all from finished, STATUS-PASS runs; checked read-only before deployment).**

  | record | model | spec |
  | --- | --- | --- |
  | `V0` | v1 Base (initial LoRA, B = 0) | `init` |
  | `F_s42`, `F_s43`, `F_s44` | v1 NFT formal, c_ref 1e-4, round 200 | `ext:P2_V1_nft_formal_s4X:r200` |
  | `S_s42`, `S_s43`, `S_s44` | v1 NFT c_ref 1, round 200 | `ext:P2_V1_nft_strong_s4X:r200` |

  Round 200 is the only formal v1 checkpoint and the one used on D100. It is fixed here; no other round is evaluated.

## 3. Protocol

- **Seed rule.** CFG 1, 50 steps, 10 s, one clip per prompt, seed rule `formal_test` = `seed_for("expr4_test", prompt_id)`
  (the Phase 3 test rule; the seed depends on the prompt only, never on the model). The v1 sampler is the pinned v1 one
  (shift 3, 108 latent frames cut to 10 s; `ext/docs/PHASE2_V1_IMPL.md`).
- **Card.** All seven records are generated and scored on ONE card, ws3 (RTX 5070 Ti). The statistics item refuses records
  from several cards, several seed rules or several backends.
- **Comparator.** Every v1 NFT record is compared with `V0`, the v1 Base generated on the same card (ws3) with the same
  seeds; never with a record from another card or with an ACE-Step 1.5 record.
- Metrics, per clip, by the Phase 3 test evaluator: M3, CE, PQ (with the descriptive z / R composites), CLAP, KL-PaSST,
  spectral centroid and roll-off; FAD per set. The CLAP extractor reads the shared, parity-checked CLAP cache (the same
  weights as the other cards; ws3 has no node-local copy).
- Paired statistics, each record vs `V0`: prompt-paired bootstrap of the mean delta, 4,000 draws, numpy
  `default_rng(42)`; FAD difference with 1,000 prompt resamples (seed 42); GQ label (`ext/p3_math.gq_gate`).
- **GQ** (unchanged): non-inferior = CLAP CI lower ≥ −0.01, FAD-difference CI upper ≤ +0.50, KL-PaSST CI upper ≤ +0.05;
  improvement = CLAP lower > 0, or FAD upper < 0, or KL upper < 0. PASS = non-inferior and improved; NONINF = non-inferior
  without an improvement; FAIL otherwise.
- **Replication (metric level, per arm).** A metric replicates when the three seeds' mean deltas vs `V0` all have the same
  strict sign AND the s42 CI excludes 0. Computed mechanically by the statistics item (`groups`); a missing seed means
  "not replicated".
- **Items and order** (rev 3; lane 2, one GPU job at a time, each waits until the previous one ENDED, PASS or FAIL):
  `P3EL_R1_s42_u200` (listening audio, §8; on the critical path of the human listening test, so it runs first) →
  `V1C_TEST_BASE` → `V1C_TEST_s42` → `V1C_TEST_s43` → `V1C_TEST_s44` → `V1C_TEST_STATS` (CPU) → `V1C_TEST_DDPO_s42` →
  `V1C_TEST_DDPO_s43` → `V1C_TEST_DDPO_s44` (§9; each also waits until its v1 DDPO training item ENDED) →
  `V1C_STATS_DDPO` (CPU). The statistics items report any missing record as missing.

## 4. Decision rules

- H1 confirmed: 3 of 3 formal seeds GQ PASS. Partly confirmed: 2 of 3. Not confirmed: 0 or 1 of 3.
- H2: report the count; "consistent with D100" if at least 2 of 3 PASS.
- Each PASS is also labelled with its layer (§5): A or A(CLAP). A confirmation reached only through A(CLAP) is reported as
  such and is not called an independent-metric improvement.
- A failed or missing item is reported as such. There is no retry with other settings, no other checkpoint and no new
  seed because of a TEST result.

## 5. What counts as success (layers, never merged)

0. **Reward.** M3, CE, PQ and the R / z composites are the optimised rewards or built from them. A higher reward is not
   evidence of better audio and never counts as success by itself.
1. **Layer A: objective-metric improvement.** Only a GQ PASS. FAD and KL-PaSST are the independent quality metrics: a PASS
   with FAD or KL-PaSST significantly better is labelled **A**. CLAP shares the LAION-CLAP audio encoder with the M3 reward,
   so a PASS reached only through CLAP is labelled **A(CLAP)** (`ext/p3_eval.success_layer`).
2. **Layer B: quality non-inferiority.** NONINF means "not worse beyond the margins". NONINF ≠ improvement, and it is never
   reported as one.
3. **Human preference.** Not measured in this wave. No V1C result says anything about listener preference.

## 6. What V1C does not claim

- v1 vs ACE-Step 1.5: different models (size, shift, text encoder, vocoder) and, here, different cards (V1C on ws3, the
  1.5 Phase 3 test on the 5090). Absolute values are put side by side only descriptively.
- TEST results never select a checkpoint, never add a seed and never change this design.
- Three training seeds; the CIs are prompt uncertainty, not training-seed variability.

## 7. Resources, watchdog and the advance fallback

- Each item: Slurm `--mem 16G`, 8 CPUs, one GPU (one GPU job at a time on ws3). Thread caps: `OMP_NUM_THREADS` from the
  controller (4) and the same value for MKL / OpenBLAS / NumExpr.
- **The watchdog is software protection, not a cgroup hard limit.** Slurm on this cluster does not enforce `--mem` (no
  cgroup memory limit). The wave's launcher polls every 0.5 s (GPU memory every 1 s) and stops ITS OWN process group:
  tree memory = RSS + swapped-out pages (VmSwap) of the job's whole process tree (rev 3: the first ws3 smoke showed an
  RSS-only guard missing an 18 GiB allocation whose cold pages the kernel had swapped out); warning at tree memory
  ≥ 14 GiB; stop at tree memory ≥ 16 GiB, at whole-card GPU memory ≥ 85 %, or at node `MemAvailable` (never `MemFree`)
  < 6 GiB. Stop = SIGTERM to the job's process group; for the host-memory stops (tree memory, node MemAvailable) SIGKILL
  after at most 5 s, at once if the tree reaches 17 GiB or MemAvailable falls below 4 GiB during those 5 s; for the
  GPU-memory, deadline and operator stops SIGKILL after 30 s (the GPU is the job's alone). The reason and the peaks are
  written; the job exits non-zero, so the item ends FAIL. Other users' processes are never signalled. Polling can miss an
  allocation that rises and falls between two samples, and the kernel OOM killer could act first on an extremely fast
  spike (the ws3 smoke caught a 4 GiB one-shot allocation 1.0 s after it started, at 2.5 GiB).
- **Measured on ws3 (rev 3; smoke with the real code on a few prompts, scratch folder).** v1 `p3_test`: peak tree memory
  8.0-8.6 GiB, node MemAvailable ≥ 22.0 GiB, whole-card GPU memory 81.5-83.1 % with 2-6 prompts and **84.6 % (13,796 of
  16,303 MiB) with 8 prompts, i.e. one full M3 scoring batch of 8** (the v1 model in the job plus the CLAP / PaSST
  extractor subprocess, which scores one clip at a time). The 100-prompt items score 12 full batches of 8 plus one of 4,
  so the 85 % stop would have left only about 60 MiB. **Rev 4:** with the generator released before scoring, the same
  path peaks at 8,716 MiB = 53.5 % (16 prompts per record, Base and NFT s43), tree memory 8.1 GiB. The threshold and
  the batch are unchanged; a V1C item that reaches a stop still ends FAIL under the fallback below (no retry with other
  settings). P3EL (ACE-Step 1.5, 8 prompts): 5.5 GiB, 60.6 %.
- **Fallback decided in advance.** A V1C item that hits a guard (or fails otherwise) ends FAIL and is never retried
  automatically (the controller never relaunches a recorded item). The only allowed remedy is ONE reviewed `_r2` set that
  re-runs the whole V1C set (`V0` plus all six models) either on the same card (ws3) or on the 5090 after the P3E queue,
  with every setting and the batch unchanged. Records are never mixed across cards: a partial result of the first attempt
  is not combined with records of the `_r2` set, and the statistics item refuses mixed cards in any case.

## 8. Second-priority item: P3E R1 u200 listening audio (`P3EL_R1_s42_u200`)

- **Purpose: human-evaluation audio only.** It generates the D100 dev set (100 prompts, seed
  `seed_for("expr4x_gen", prompt_id, "0")`, the P3D_EVD_s42 / X01 rule) with three models on ws3: P3E R1 seed 42 **EMA
  u200** (primary), **raw u200** (secondary) and **ACE-Step 1.5 Base** as the same-card control (cross-card generation is
  not bit-identical, so ws3 cannot borrow the 5090 or ws2 Base clips).
- **The checkpoint is fixed by P3E_PREREG §7** (EMA at the final update u200 primary, raw u200 secondary). This item never
  selects anything, never reads the TEST set and has no effect on any P3E, Phase 3 or V1C decision.
- Rev 3: it is the first lane-2 item; it starts after `P3E_R1_s42_S5` has ENDED (S5 ended PASS on 2026-12-22), and
  `V1C_TEST_BASE` waits for it. Its model resolver refuses
  unless `P3E_R1_s42_S5` is STATUS PASS (not gate-skipped) with a complete round_200 checkpoint whose hashes and training
  fingerprint match; if it refuses, the item ends FAIL and the chain continues. Same resources and watchdog as V1C.
- After generation it records, for the 12 listening prompts (x_dev_001 004 008 010 026 030 048 061 066 074 077 079),
  whether each ws3 Base clip has the same sha256 as the ws2 Base clip in `ext/X01b_ctrl_5070` (informational, never a
  gate).

## 9. Rev 3: V1C-DDPO, the finished v1 DDPO formal checkpoints (before any V1C record)

- **Question (descriptive extension of §1, decided by the user before any V1C record).** On the same TEST prompts, card and
  protocol: v1 DDPO formal r200 vs v1 Base (`V0`), and v1 DDPO formal vs v1 NFT formal (c_ref 1e-4) per training seed.
  Reported with the same GQ labels and layers (§5); no hypothesis is pre-declared as confirmed or not for DDPO.
- **Models.** `D_s42`, `D_s43`, `D_s44` = `ext:P2_V1D_ddpo_formal_s4X:r200` (round 200, the final and only formal
  checkpoint; `ext/experiments/P2_V1D_ddpo_formal_s4X.yaml`, `ext/docs/PHASE2X_V1DDPO_PREREG.md`). Those trainings have not
  run yet; each item `V1C_TEST_DDPO_s4X` waits until its training item ENDED (PASS or FAIL) and its loader
  (`p3_eval.ext_state`) refuses unless the training item is STATUS PASS with a complete round_200 checkpoint (META sha256 of
  `state.pt`) trained from the same v1 LoRA init; a refusal ends the item FAIL and the chain continues.
- **Identical generation and evaluation.** Each DDPO item is the V1C_TEST_BASE YAML except its record: backend acestep_v1,
  CFG 1, 50 steps, 10 s, seed rule `formal_test`, calibration `ext/P3_CAL/calibration.json`, test references
  `ext/P3_TEST_shared`, the Phase 3 test evaluator, card ws3, comparator `V0` of `V1C_TEST_BASE` (same card, same seeds).
  The weights evaluated are the checkpoint's `lora` (the trained adapter; neither v1 recipe uses EMA), exactly as for F / S.
- **Statistics (`V1C_STATS_DDPO`, CPU).** Records of V1C_TEST_BASE, s42-s44 and DDPO s42-s44: every record vs `V0` (the
  V1C_TEST_STATS numbers, recomputed identically) and the named pairs `D_s4X` vs `F_s4X` (the NFT formal record as
  comparator: same bootstrap 4,000 / rng 42, FAD 1,000 resamples, GQ label and layer). Replication groups: `ddpo_a1`
  (D vs V0) and `ddpo_vs_nft_formal` (D vs F per seed), same definition as §3. One card / seed rule / backend enforced.
  `V1C_TEST_STATS` (NFT only) stays separate so the NFT results do not wait for the DDPO training.
- **Training-parameter differences (from the YAMLs and the resolved training configs; everything else identical).**

  | | v1 DDPO formal (`P2_V1D_ddpo_formal_s4X`) | v1 NFT formal (`P2_V1_nft_formal_s4X`) | v1 NFT c=1 (`P2_V1_nft_strong_s4X`) |
  | --- | --- | --- | --- |
  | method | DDPO, arm A1 | DiffusionNFT, arm A3 | DiffusionNFT, arm A3 |
  | learning rate (AdamW, constant) | 6e-4 | 1e-4 | 1e-4 |
  | regulariser | KL β = 0.04, ratio clip 1e-4, flow-SDE noise level 0.7, 1 inner epoch | NFT β = 1.0, c_ref 1e-4, old_decay_type 1 | NFT β = 1.0, c_ref 1.0, old_decay_type 1 |
  | LoRA | r 8, α 8, dropout 0, to_q / to_k / to_v / to_out.0, init seed = training seed (42 / 43 / 44) | same | same |
  | rounds / optimizer steps | 200 / 200 | same | same |
  | prompts × G per round | 1 × 4 (800 rollouts) | same | same |
  | timesteps per clip / backward calls | 4 / 3,200 | same | same |
  | AdamW wd / betas / eps, grad-norm clip, precision | 0.01 / (0.9, 0.999) / 1e-8, 1.0, bf16 autocast + fp32 LoRA | same | same |
  | EMA | none (evaluated = trained `lora`) | none | none |
  | reward | M3 (Robust_RM 087c9469, weights 07e44165) | same | same |
  | training seed | 42 / 43 / 44 | same | same |
  | training card | lane 0, RTX 5090 | lane 0, RTX 5090 | lane 0, RTX 5090 |
  | v1 sampler | v1 3.5B (weights 82cd0d7b), shift 3, 50 steps, CFG 1 | same | same |

  DDPO and NFT therefore differ only in the method, its learning rate and its regulariser (the A1 / A3 recipes of the 1.5
  study ported unchanged); the comparison is method-level as registered for 1.5, not a matched-strength comparison.
- **Public listening audio.** The v1 Base and v1 NFT D100 EVD clips (5090, seed `seed_for("expr4x_gen", prompt_id, "0")`,
  CFG 1, 50 steps) already cover the 12 listening prompts; each v1 DDPO training item writes its own D100 EVD of r200 on the
  same card (lane 0, 5090) with the same EVD code and seed rule (`ext/train_variant.run_evd` → `ext/score.evd`), so the same
  12 prompts will exist for DDPO and can be used directly; V1C itself generates TEST clips only and produces no new
  listening audio. Whether the 12 DDPO clips exist is checked after training from each item's `EVD_COMPLETE.json` /
  `per_clip.csv`.
- **Fallback.** As §7: a guard hit or failure ends the DDPO item FAIL without retry; the only remedy is one reviewed `_r2`
  of the whole V1C set including V0 on one card. DDPO records are never compared with a V0 from another card.
