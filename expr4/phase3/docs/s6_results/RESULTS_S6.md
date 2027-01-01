# S6 results: three more training seeds of the main NFT comparison, on development prompts

**M3 score: pooled CONFIRMED; new seeds REPLICATED_IN_NEW_SEEDS.**
**CLAP similarity: pooled CONFIRMED; new seeds REPLICATED_IN_NEW_SEEDS.**
**KL-PaSST: pooled CONFIRMED; new seeds REPLICATED_IN_NEW_SEEDS.**
**FAD: pooled CONFIRMED; new seeds REPLICATED_IN_NEW_SEEDS.**
**Spectral centroid in Hz: pooled CONFIRMED; new seeds REPLICATED_IN_NEW_SEEDS.**

Rules: `s6/S6_MORE_SEEDS_PREREG.md`. Question of the rules: whether the five changes that NFT training with reward M3 made to ACE-Step 1.5 Base hold when seed variation is counted. Each measure is trained minus Base on the same prompts. The extension was decided after the results of seeds 42 to 44 had been read.

No run was stopped, no run was replaced by a technical repeat, and no prompt was left out.

## Reading 1: pooled over all 6 seeds

"Interval" is the 95 % interval with prompt and seed variation (df 5). The label of the new-seeds-alone reading is repeated in the last column.

| measure | predicted | mean | interval | seed sd | prompt se | s42 | s43 | s44 | s45 | s46 | s47 | pooled label | new-seed label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M3 score | up | +1.056 | [+0.4962, +1.616] | 0.4985 | 0.102 | +0.2419 | +1.17 | +1.094 | +1.793 | +0.9224 | +1.115 | CONFIRMED | REPLICATED_IN_NEW_SEEDS |
| CLAP similarity | down | -0.05871 | [-0.1047, -0.01268] | 0.03587 | 0.01352 | -0.1122 | -0.06716 | -0.01535 | -0.08419 | -0.03577 | -0.03762 | CONFIRMED | REPLICATED_IN_NEW_SEEDS |
| KL-PaSST | up | +0.3801 | [+0.1002, +0.6601] | 0.1832 | 0.1038 | +0.7137 | +0.3601 | +0.1766 | +0.4221 | +0.3307 | +0.2776 | CONFIRMED | REPLICATED_IN_NEW_SEEDS |
| FAD | up | +4.374 | [+1.733, +7.014] | 2.136 | 0.7121 | +6.713 | +4.572 | +2.711 | +7.008 | +1.771 | +3.468 | CONFIRMED | REPLICATED_IN_NEW_SEEDS |
| Spectral centroid in Hz | down | -916.2 | [-1162, -670] | 178.5 | 81.5 | -1187 | -876.4 | -648.2 | -984.7 | -839.3 | -961.8 | CONFIRMED | REPLICATED_IN_NEW_SEEDS |

## Reading 2: new seeds alone (45, 46, 47)

A new seed is a hit if its difference has the predicted sign and its own 95 % interval (bootstrap over the prompts) excludes zero on that side. The rules define no mean or joint interval for this reading, so each seed is shown with its own interval.

| measure | s45 | s46 | s47 | hits | new-seed label | pooled label |
|---|---|---|---|---|---|---|
| M3 score | +1.793 [+1.625, +1.971] | +0.9224 [+0.7493, +1.091] | +1.115 [+0.975, +1.257] | 3 of 3 | REPLICATED_IN_NEW_SEEDS | CONFIRMED |
| CLAP similarity | -0.08419 [-0.1124, -0.0561] | -0.03577 [-0.06226, -0.009759] | -0.03762 [-0.06254, -0.01349] | 3 of 3 | REPLICATED_IN_NEW_SEEDS | CONFIRMED |
| KL-PaSST | +0.4221 [+0.2085, +0.649] | +0.3307 [+0.1104, +0.5467] | +0.2776 [+0.09816, +0.4528] | 3 of 3 | REPLICATED_IN_NEW_SEEDS | CONFIRMED |
| FAD | +7.008 [+5.166, +8.226] | +1.771 [+0.6311, +2.92] | +3.468 [+2.008, +4.613] | 3 of 3 | REPLICATED_IN_NEW_SEEDS | CONFIRMED |
| Spectral centroid in Hz | -984.7 [-1160, -819.1] | -839.3 [-996.9, -692.4] | -961.8 [-1134, -798.9] | 3 of 3 | REPLICATED_IN_NEW_SEEDS | CONFIRMED |

## Sentences the rules allow

These are the sentences printed by the analysis script, unchanged. For each measure the pooled sentence and the new-seed sentence belong together; the rules do not allow the first without the second. No correction is made for several measures, and each sentence speaks about one measure only.

M3 score

> On the 100 development prompts, over 6 training seeds, the M3 score changed in the predicted direction: +1.056 [+0.4962, +1.616] against Base (95 % interval with prompt and seed variation). The extension was decided after the results of seeds 42 to 44 had been read, on test and on development prompts, so this pooled interval is not independent evidence.
>
> Each of the 3 finished new seeds (of 3 planned) moved the M3 score in the predicted direction, with a prompt interval that excludes zero, on the same 100 prompts and Base clips as the old seeds.

CLAP similarity

> On the 100 development prompts, over 6 training seeds, the CLAP similarity changed in the predicted direction: -0.05871 [-0.1047, -0.01268] against Base (95 % interval with prompt and seed variation). The extension was decided after the results of seeds 42 to 44 had been read, on test and on development prompts, so this pooled interval is not independent evidence.
>
> Each of the 3 finished new seeds (of 3 planned) moved the CLAP similarity in the predicted direction, with a prompt interval that excludes zero, on the same 100 prompts and Base clips as the old seeds.

KL-PaSST

> On the 100 development prompts, over 6 training seeds, KL-PaSST changed in the predicted direction: +0.3801 [+0.1002, +0.6601] against Base (95 % interval with prompt and seed variation). The extension was decided after the results of seeds 42 to 44 had been read, on test and on development prompts, so this pooled interval is not independent evidence.
>
> Each of the 3 finished new seeds (of 3 planned) moved KL-PaSST in the predicted direction, with a prompt interval that excludes zero, on the same 100 prompts and Base clips as the old seeds.

FAD

> On the 100 development prompts, over 6 training seeds, FAD changed in the predicted direction: +4.374 [+1.733, +7.014] against Base (95 % interval with prompt and seed variation). The extension was decided after the results of seeds 42 to 44 had been read, on test and on development prompts, so this pooled interval is not independent evidence.
>
> Each of the 3 finished new seeds (of 3 planned) moved FAD in the predicted direction, with a prompt interval that excludes zero, on the same 100 prompts and Base clips as the old seeds.

Spectral centroid in Hz

> On the 100 development prompts, over 6 training seeds, the spectral centroid in Hz changed in the predicted direction: -916.2 [-1162, -670] against Base (95 % interval with prompt and seed variation). The extension was decided after the results of seeds 42 to 44 had been read, on test and on development prompts, so this pooled interval is not independent evidence.
>
> Each of the 3 finished new seeds (of 3 planned) moved the spectral centroid in Hz in the predicted direction, with a prompt interval that excludes zero, on the same 100 prompts and Base clips as the old seeds.

## What the seed means, and what was run

- The three new runs (`P2_Q4_high_weak_s45_u200`, `_s46_u200`, `_s47_u200`) use, in the rules' words, "the recipe of seeds 43 and 44, unchanged except for the seed"; same card type (RTX 5090); 200 updates.
- What is held fixed, as the rules state it: all six seeds share the 100 prompts and the same Base clips. "The new-seed reading is independent in training seed only, not in prompts or Base clips."
- What a seed changes: the rules name the training seed and say that the `train_fingerprint` of each run includes it. They do not list which sources of randomness inside training the seed controls.
- The rules say that captions and generation seeds of seeds 43 and 44 were checked against Base outside the analysis script, and that the same check is due for seeds 45 to 47. The files this note was written from do not record that check for seeds 45 to 47. The session that ran the analysis reports, outside those files, that its pairing check passed for seeds 43 to 47 (caption hash, k, generation seed, CFG and steps against Base, 100 prompts); this note did not repeat it.
- Other repeats of seed 42 never count as seeds. The headline set is fixed at seeds 42 to 47.
- Evaluation: only the 100 development prompts, one clip per prompt and seed, CFG 1, 50 steps. No test prompt enters these numbers.
- Base and seed 42 come from item `X01_cfg_1v7` (CFG 1 rows only); seeds 43 and 44 from `P2_Q4_high_weak_s43_u200` and `_s44_u200`.

## Old seeds and sensitivity (numbers only, no label)

Labels exist only for the pooled reading and the new-seed reading. The hit status of an old seed carries none.

Old seeds that are individually not a hit:

| measure | seed | difference | own interval |
|---|---|---|---|
| M3 score | 42 | +0.2419 | [-0.05664, +0.5304] |
| CLAP similarity | 44 | -0.01535 | [-0.03909, +0.007397] |

Every other old seed is a hit for every measure. Their intervals:

| measure | s42 | s43 | s44 |
|---|---|---|---|
| M3 score | +0.2419 [-0.05664, +0.5304] | +1.17 [+0.9484, +1.378] | +1.094 [+0.9243, +1.262] |
| CLAP similarity | -0.1122 [-0.142, -0.0835] | -0.06716 [-0.09445, -0.04025] | -0.01535 [-0.03909, +0.007397] |
| KL-PaSST | +0.7137 [+0.4891, +0.9511] | +0.3601 [+0.1712, +0.5643] | +0.1766 [+0.01388, +0.3547] |
| FAD | +6.713 [+4.808, +8.09] | +4.572 [+2.943, +5.902] | +2.711 [+1.48, +3.894] |
| Spectral centroid in Hz | -1187 [-1375, -1006] | -876.4 [-1034, -734.9] | -648.2 [-783.1, -526.9] |

Sensitivity run (descriptive; no label, replaces nothing): seed 42 replaced by `P2_Q4_modern_base_s42` (same recipe and seed, trained on the card type of the others). The values of seeds 43 to 47 are the same as above.

| measure | pooled mean | pooled interval | seed sd | prompt se | replacement seed 42 | its own interval |
|---|---|---|---|---|---|---|
| M3 score | +0.9245 | [+0.076, +1.773] | 0.7809 | 0.1122 | -0.5481 | [-0.9227, -0.1837] (not a hit) |
| CLAP similarity | -0.06514 | [-0.1227, -0.007546] | 0.04856 | 0.01369 | -0.1507 | [-0.1815, -0.1196] |
| KL-PaSST | +0.4102 | [+0.07946, +0.7409] | 0.251 | 0.102 | +0.8939 | [+0.6888, +1.111] |
| FAD | +5.139 | [+1.118, +9.16] | 3.518 | 0.8128 | +11.31 | [+8.624, +13.62] |
| Spectral centroid in Hz | -907.2 | [-1141, -673.8] | 162.7 | 81.15 | -1133 | [-1319, -957.7] |

## Reported by the other session after the analysis, not in the rules

Everything in this section was reported after the fact by the session that ran the analysis. It was not recomputed for this note and changes no label.

- The mean, seed SD and interval of the four per-clip measures were recomputed from the per-clip tables and agreed to five decimals. FAD was not recomputed.
- In seeds 45 to 47 no clip is silent; the rms stays between 0.063 and 0.287 (Base 0.031 to 0.250); the clips differ from each other in rms, bandwidth and centroid. The audio was not listened to.
- Run record: Slurm job 3510, CPU only, 2027-01-01T03:07:02Z to 03:07:20Z, run once, exit code 0, stderr empty. The three new runs took 41.9 / 41.5 / 40.3 minutes on one card type.

## How often these labels appear by chance (from section 6 of the rules, fixed before the runs)

The rules give the rates from a simulation (200 000 experiments per cell) under this assumption: "mean, seed SD and prompt error on the development prompts equal the three-seed test estimates. Those are rough estimates from three seeds". They name the two columns with the old three seeds fixed as
"the honest ones": the old seeds were already known and lay on the predicted side, and all six seeds share the 100 prompts and the
same Base clips. With the old seeds fixed, a true mean of zero still gives, in percent:

| Measure | CONFIRMED (6 seeds, old three fixed) | REPLICATED_IN_NEW_SEEDS (3 new, old three fixed) |
|---|---|---|
| M3 | 25 | 8 |
| CLAP | 18 | 7 |
| KL-PaSST | 38 | 13 |
| FAD | 69 | 21 |
| Centroid | 74 | 26 |

The rules call these columns an upper end for the false rates (they take the whole prompt error as shared by all seeds). For six
fresh seeds the rate of a false CONFIRMED is about 2 %, and the ceiling for a false REPLICATED_IN_NEW_SEEDS with three new seeds is
12.5 %, "but only without fixing the old seeds; with them fixed there is no such ceiling". For the fixed columns the old values are the development results for M3, CLAP and KL-PaSST and, as a stand-in, the test results for FAD and centroid.

Five measures, no correction (section 5 of the rules): "If all five true changes were zero and independent, at least one false CONFIRMED would appear in about 9 % of experiments with six fresh seeds and in about 97 % with the old seeds fixed (section 6), and at least one false REPLICATED_IN_NEW_SEEDS with three new seeds in about 14 % and 57 %." All five labels are listed at the top of this note; no count is given without them.

The header of the rules file reads "Status: DRAFT until stamped. No new run exists." That line is part of the frozen text: the file was frozen by its hash in `s6/SHA256SUMS` (the hash this note and OUT.json carry) while no new run existed, and it was not edited afterwards. In the rules' words: "The new-seed reading is independent in training seed only, not in
prompts or Base clips. What both readings can show is that the change on these 100 prompts and these Base clips holds across training seeds."

## What this does and does not show

What the labels mean by the rules

- CONFIRMED: the pooled interval excludes zero on the predicted side. The pooled interval is not independent evidence, because the extension was decided after the results of seeds 42 to 44 had been read.
- REPLICATED_IN_NEW_SEEDS: at least two new seeds finished (here three) and every finished one is a hit. This reading is independent in training seed only, not in prompts or Base clips.
- In the rules' words: "What both readings can show is that the change on these 100 prompts and these Base clips holds across training seeds."

Limits stated in the rules

- Seed 42 was trained on another card type than seeds 43 to 47.
- The items were made with different code versions (the printout counts 2 code versions of the runs; OUT.json holds three different code hashes among the headline items, one for Base and seed 42, one for seeds 43 and 44, one for seeds 45 to 47, and a fourth for the sensitivity run). The session that runs the experiments reports, and the script does not verify, a comparison of the source that trained seeds 43 and 44 with the live source: the training, reward, evaluation, dataset and algorithm files and the main config are identical; the variant trainer only gained options that are off without their own key, plus a check before training; the evaluator only gained an optional cache path; the training fingerprints of seeds 43 and 44 computed with both versions equal the recorded ones.
- The script records the code versions and requires one `formal_train_fingerprint` (the training config before the seed is set) for seeds 43 to 47. The `train_fingerprint` of each run includes its seed; it is recorded, not compared.
- The result holds for this recipe, 200 updates and these 100 prompts, with one clip per prompt and seed.
- The sensitivity run is descriptive only. Its feature file was never registered with a hash; reproducing the stored FAD is the check.

## Provenance

| item | value |
|---|---|
| OUT.json | sha256 570a01b1283f130cae0e27b057346242a524e8d39982c1542141d244299a669f |
| printout.txt | sha256 9dbe6d9d3843952183501f74ab9183099fa2b951430cdc7333a0108a45f7663e |
| layout.txt | sha256 5f7a996135d327768a73e4a602d8482bc07ad2e3a482d44ad76e22767591a328 |
| rules file | sha256 12c4be2213dc4f112a2c260a6b07464987ecc449af3002bb1d4eecdd3d729fcc, equal to the value in `s6/SHA256SUMS` and to the one stored in OUT.json |
| frozen package | sha256 of `s6/SHA256SUMS`: 37e75c73da84b140d85dca7fe76becf2e7a4b6b5275416126bd5afecc517b9d3 |
| analysis time | 2027-01-01T03:07:18Z (stored in OUT.json) |
| this note | written from the result files and the rules; the analysis was not rerun |
