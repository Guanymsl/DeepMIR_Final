# S6: three more training seeds of the main NFT comparison, read on development prompts

Status: DRAFT until stamped. No new run exists.

## 1. Question and what was known before
Do the five changes that NFT training with reward M3 made to ACE-Step 1.5 Base hold when seed variation is counted?
With seeds 42, 43 and 44 on the test prompts, only two of the five changes (FAD, centroid) exclude zero once it is counted.
- All test results of seeds 42, 43 and 44 were known when this extension was decided. It was decided after reading them.
- The development-prompt results of seeds 42, 43 and 44 also exist and have been seen. Only seeds 45, 46 and 47 are new.
- The project forbids adding seeds because of test results and then reading them on the test prompts. So the new seeds are
  read on the 100 development prompts only. The three-seed test table stays as reported.

## 2. Runs
- New items, full names: `P2_Q4_high_weak_s45_u200`, `P2_Q4_high_weak_s46_u200`, `P2_Q4_high_weak_s47_u200`: the recipe of
  seeds 43 and 44, unchanged except for the seed; same card type (RTX 5090); 200 updates; each with its development evaluation
  (100 prompts, one clip each, CFG 1, 50 steps).
- Old arms: Base and seed 42 (`nft_u200`) from item `X01_cfg_1v7`, CFG 1 rows only; `P2_Q4_high_weak_s43_u200` and `_s44_u200`.
- The headline set is fixed: seeds 42 to 47. No further seed is added after these, whatever they show.
- Items `P2_Q4_high_weak_s45_u600` and `P2_Q4_high_s45_gate` never ran and are not part of this. Names are matched in full.
- Other repeats of seed 42 never count as seeds.
- A run without a PASS is put into one of three classes by its STATUS records; section 8 lists the records and error texts.
  - Guard stop: the trainer's own guards stopped it for something the run itself did. It is not repeated and never forced on;
    it is reported by name and left out.
  - Set-up fault or technical failure: it never started, or a prerequisite, config, data or resume check, a killed job or a
    machine or disk error ended it. It may be repeated once with the same configuration, seed and code; so may a job that ended
    without training because another job was waiting. A job must have ended before it counts as killed.
    A job that left no folder never started and may be submitted again under the same name.
  - Unknown: everything else. The script refuses it. It needs a written amendment before any score of a new run is read.
- No run is resumed or force-retried in its own folder under its own name. A PASS of a new run that was started more than once is refused.
- A run cancelled by hand cannot be told from one that gave way to another job. That no run is cancelled because of what it shows is
  a promise recorded in the handover, not something the script can check.
- Such a technical repeat has the original name plus `_r2`, for example `P2_Q4_high_weak_s45_u200_r2`, and is read instead of the
  original only if the original is in the second class. The repeat is judged by the same three classes.
  The output names the replacement. A second repeat (`_r3`) is not accepted by the script; it would need an amendment written before any score of a new run is read.
- Nobody reads the scores of a new run before all three are finished or stopped. The analysis is run once. These two are promises: the
  script records the analysis time and, for each run, its end time, state, error text and number of files in `status_history/`, but it
  cannot enforce them.
- Scores are the files of the development evaluation: `per_clip.csv`, `set_metrics.json` and whatever is derived from them. Training
  logs, including the rewards of training clips, may be watched while a run is going. No run is stopped, repeated or left out because
  of them, only by the trainer's own guards.

## 3. Measures
Each is trained minus Base on the same prompts. Predicted: M3 up, CLAP down, KL-PaSST up, FAD up, spectral centroid down.
- Each seed's own 95 % interval: bootstrap over the prompts (4000 draws; RNG seed 42; the same draws for all arms).
- FAD belongs to a set of clips, not to one clip. It is recomputed from the stored VGGish frames: 1000 draws of prompts, clips
  and references of the same prompts drawn together, the same draws for Base. The undrawn value must reproduce the stored
  FAD within 0.0001, or the script refuses.
- A prompt for which any arm has a clip without a value leaves all arms for the four per-clip measures. FAD keeps all 100.

## 4. Two readings, always reported together
**Pooled over all n seeds.** Mean of the seed differences, plus or minus the square root of
(1.959964 x prompt SE)^2 + (t x seed SD / sqrt(n))^2. Prompt SE is the root mean square over seeds of (interval width) /
(2 x 1.959964). t is the .975 point of Student's t with n - 1 degrees of freedom (2.570582 for n = 6).

**New seeds alone.** A new seed is a hit if its difference has the predicted sign and its own interval excludes zero on that side.

| Label | When |
|---|---|
| CONFIRMED | the pooled interval excludes zero on the predicted side |
| REVERSED | the pooled interval excludes zero on the other side |
| NOT_SHOWN | the pooled interval contains zero |
| REPLICATED_IN_NEW_SEEDS | at least two new seeds finished and every finished one is a hit |
| NOT_REPLICATED_IN_NEW_SEEDS | at least two new seeds finished and at least one of them is not a hit |
| NO_REPLICATION_READING | exactly one new seed finished |
| NO_RESULT | no new seed finished, or more than 10 prompts have a clip without a value; no other label is given |

With one or two stopped runs the pooled reading uses the 5 or 4 finished seeds with t for 4 or 3 degrees of freedom (2.776445,
3.182446). Leaving out stopped runs may favour milder runs; whenever `--stopped` is used, the printout and the
JSON say so with the last sentence of section 5.

## 5. Sentences
One per label; only the numbers and the metric name are filled in. Names: the M3 score, the CLAP similarity, KL-PaSST, FAD,
the spectral centroid in Hz.
- CONFIRMED: "On the 100 development prompts, over {n} training seeds, {metric} changed in the predicted direction: {mean} [{lo}, {hi}] against Base (95 % interval with prompt and seed variation). The extension was decided after the results of seeds 42 to 44 had been read, on test and on development prompts, so this pooled interval is not independent evidence."
- REVERSED: "On the 100 development prompts, over {n} training seeds, {metric} changed against the predicted direction: {mean} [{lo}, {hi}] against Base (95 % interval with prompt and seed variation). The extension was decided after the results of seeds 42 to 44 had been read, on test and on development prompts, so this pooled interval is not independent evidence."
- NOT_SHOWN: "On the 100 development prompts, {n} training seeds do not settle the direction of the change in {metric}: {mean} [{lo}, {hi}] against Base (95 % interval with prompt and seed variation). The extension was decided after the results of seeds 42 to 44 had been read, on test and on development prompts, so this pooled interval is not independent evidence."
- REPLICATED_IN_NEW_SEEDS: "Each of the {k} finished new seeds (of 3 planned) moved {metric} in the predicted direction, with a prompt interval that excludes zero, on the same 100 prompts and Base clips as the old seeds."
- NOT_REPLICATED_IN_NEW_SEEDS: "Of the {k} finished new seeds (of 3 planned), {hits} moved {metric} in the predicted direction with a prompt interval that excludes zero, on the same 100 prompts and Base clips as the old seeds."
- NO_REPLICATION_READING: "Fewer than two new seeds finished ({k} of 3 planned), so the new seeds alone are not read for {metric}."
- NO_RESULT: "The extension gives no result for {metric}: {reason}."
- Added once whenever a run was stopped: "At least one of the three planned new runs was stopped by the trainer's own guards and is left out, which may favour milder runs."

Never: a statement about the test prompts from these runs; that an effect is absent; a comparison of size between development
and test prompts; a pooled sentence without the new-seed sentence next to it.

**Several metrics.** No correction. The five directions were fixed separately, and each sentence speaks about one metric only.
No sentence may say "at least one metric changed"; a count ("k of five") is allowed only with all five labels listed. If all five
true changes were zero and independent, at least one false CONFIRMED would appear in about 9 % of experiments with six fresh seeds and
in about 97 % with the old seeds fixed (section 6), and at least one false REPLICATED_IN_NEW_SEEDS with three new seeds in about 14 % and
57 %.

## 6. How often the labels appear (simulation, `s6_power.py`, 200 000 experiments per cell)
Assumption: mean, seed SD and prompt error on the development prompts equal the three-seed test estimates. Those are rough
estimates from three seeds. Rates in percent, true mean equal to the estimate / half of it / zero:

| Metric | CONFIRMED, 6 seeds | 5 seeds | 4 seeds | REPLICATED, 3 new | CONFIRMED, 6 seeds, old three fixed | REPLICATED, 3 new, old three fixed |
|---|---|---|---|---|---|---|
| M3 | 88 / 34 / 2.0 | 78 / 27 / 1.9 | 62 / 20 / 1.8 | 71 / 28 / 3.7 | 94 / 68 / 25 | 71 / 35 / 8 |
| CLAP | 74 / 25 / 2.0 | 63 / 20 / 2.0 | 48 / 15 / 1.8 | 57 / 22 / 3.6 | 81 / 50 / 18 | 56 / 26 / 7 |
| KL-PaSST | 67 / 21 / 1.9 | 59 / 18 / 1.8 | 46 / 13 / 1.6 | 47 / 15 / 2.1 | 88 / 67 / 38 | 57 / 32 / 13 |
| FAD | 99 / 59 / 1.8 | 98 / 50 / 1.8 | 92 / 39 / 1.7 | 92 / 40 / 2.1 | 100 / 97 / 69 | 93 / 64 / 21 |
| Centroid | 100 / 89 / 1.9 | 100 / 81 / 1.9 | 99 / 65 / 1.8 | 100 / 70 / 2.8 | 100 / 100 / 74 | 100 / 87 / 26 |

False REVERSED at a true mean of zero: about 2 % (1.6 to 2.0) in every cell for 4, 5 and 6 seeds.
If only two new seeds finish, a true mean of zero gives REPLICATED_IN_NEW_SEEDS more often than with three (in brackets: with the old
three fixed): M3 10.4 % (18 %), CLAP 10.1 % (16 %), KL-PaSST 6.1 % (24 %), FAD 6.3 % (34 %), centroid 8.2 % (40 %). These rates depend on the assumed seed SD. At a true mean of zero
their ceiling is 12.5 % for three new seeds and 25 % for two, but only without fixing the old seeds; with them fixed there is no such ceiling.

**The last two columns are the honest ones.** The old seeds are already known and lie on the predicted side. All six seeds share the
100 prompts and the same Base clips, so the old values also tell something about the error that the new seeds will share. With the
old seeds fixed and that shared error drawn given their mean, a true mean of zero still gives CONFIRMED in 18 to 74 % of cases and
REPLICATED_IN_NEW_SEEDS in 7 to 26 %. The 2 % holds only for six fresh seeds. These columns are an upper end for the false rates: they
take the whole prompt error as shared by all seeds, while a part of it comes from each seed's own clips and is not shared.
The new-seed reading is independent in training seed only, not in prompts or Base clips. What both readings can show is that the
change on these 100 prompts and these Base clips holds across training seeds. (For these columns the old values are the development
results for M3, CLAP and KL-PaSST and, as a stand-in, the test results for FAD and centroid.)

## 7. Limits
- Seed 42 was trained on another card type than seeds 43 to 47.
- The items were made with different code versions. The session that runs the experiments reports (the script does not verify this)
  a comparison of the source that trained seeds 43 and 44 with the live source: the training, reward, evaluation, dataset and
  algorithm files and the main config are identical; the variant trainer only gained options that are off without their own
  key, plus a check before training; the evaluator only gained an optional cache path; the training fingerprints of seeds 43 and
  44 computed with both versions equal the recorded ones.
- The script records the code versions and requires one `formal_train_fingerprint` (the training config before the seed is set) for
  seeds 43 to 47. The `train_fingerprint` of each run includes its seed; it is recorded, not compared.
- The result holds for this recipe, 200 updates and these 100 prompts, with one clip per prompt and seed.
- Descriptive sensitivity: the pooled numbers again with seed 42 replaced by `P2_Q4_modern_base_s42` (same recipe and seed,
  trained on the card type of the others). It gets no label and replaces nothing. If it cannot be read, that is stored instead.
  Its feature file was never registered with a hash; reproducing the stored FAD is the check.

## 8. Script
`python s6_analyze.py ROOT REFERENCE_DIR OUT.json [--stopped NAME ...] [--repeat NAME_r2 ...]`; paths are read relative to ROOT:
- `ext/<item>/STATUS.json`, `ext/<item>/run/evd/{per_clip.csv, set_metrics.json, _features.npz}` for seeds 43 to 47;
- `ext/X01_cfg_1v7/{STATUS.json, per_clip.csv, set_metrics.json, embeddings.npz, manifest.csv}` for Base and seed 42;
- REFERENCE_DIR: the evaluation cache of the 100 development references (`ext/cache/dev_refs_<hash>/eval/cache/av`).

`--repeat` names a finished technical repeat. `--stopped` names the item that the trainer's guards stopped: the original, or its `_r2`
(then `--repeat` is not given for it). Each seed is named at most once over both.

**Classes.** The records are `STATUS.json`, `run/STATUS.json` (written by the trainer) and `status_history/*.json` of the item. An item that
was started again keeps its first failure only in the last two. The script takes the first class that fits:
- **UNKNOWN because scores exist**: `run/evd/per_clip.csv` or `run/evd/set_metrics.json` is there, but the item is given as failed.
- **UNKNOWN because of an earlier PASS**: `STATUS.json` or `status_history/` holds a record with `state` PASS, but the item is given as failed.
- **GUARD STOP**: `run/STATUS.json` has `state` FAIL and `force_required` true, and its error starts, after the exception name, with:
  - "generated audio is not finite" (`train.py`, `check_audio`)
  - "M3 returned" (`reward.py`, `M3Reward.score`)
  - "need >= 2 finite rewards, got" (`algorithms/__init__.py`, `group_advantages`)
  - "non-finite NFT loss at round" (`algorithms/diffusion_nft.py`, `nft_update`)
  - "non-finite NFT gradient norm at round" (the same function)
  - "collapse: every clip silent for" (`train.py`, `Trainer.book`)
  - "frozen weights changed by round" (`train.py`, `Trainer.fit`)
  - "initial LoRA is not effect-free" (`train.py`, `Trainer.shared_round0`; this recipe replaces that function, so it is not expected)
  - "round N: rewards ... are not ... finite values" (`ext/train_variant.py`, batch path; N is any round, ... any text; not expected here)
  - "round N: non-finite advantages" (the same place; not expected here)
- **GUARD STOP reported by the scorer**: `run/STATUS.json` has `state` FAIL, whatever `force_required` says, and its error contains one of
  the following. The scorer is a child process, so its errors reach the trainer without the mark. Other errors of the scoring server
  (died, timed out, protocol, unusable, failed to start) are technical.
  - "M3 scoring server error: FloatingPointError"
  - "M3 scoring server error: ValueError: audio contains NaN/Inf"
- **UNKNOWN because of a guard text elsewhere**: neither GUARD STOP above fits, but the error of `run/STATUS.json`, `STATUS.json` or any
  record in `status_history/` or `run/status_history/` contains a text of the two lists above. So a guard stop that was started again never becomes repeatable.
- **SET-UP FAULT**: some record has `state` FAIL and `force_required` true, and the error of every such record contains one of:
  - "prerequisite(s) not a real PASS" (`ext/run_ext.py`, `check_requires`)
  - "the base train config (fingerprint" (`ext/train_variant.py`, `run`)
  - "the loaded policy does not match the resolved config (F2)" (`ext/train_variant.py`, `reset_policy`)
  - "data LOCK check failed" (`train.py`, `_train_locked`)
  - "belongs to a different resolved config" (`train.py`, `_check_resolved`)
  - "formal shared round-0 validation cannot be reused by this variant" (`ext/train_variant.py`, `ExtTrainer.shared_round0`)
  - "shared round-0 validation does not match this run" (`train.py`, `Trainer.shared_round0`; replaced in this recipe, not expected)
  - "resume refused:" (`load_state_dict` of `Trainer` and of `ExtTrainer`)
  - "initial LoRA is not the shared init" (`train.py`, `Trainer.start`; checked before the first update)
- **UNKNOWN with the mark**: any other record with `state` FAIL and `force_required` true. This includes a guard text without the trainer's own
  record, for example a value that is not finite in the evaluation after a finished training.
- **UNKNOWN in the evaluation**: `run/STATUS.json` has `state` PASS and an error of the item contains one of the following. A repeat would
  fail again in the same way.
  - "EVD per_clip.csv has"
  - "M3 scoring server error: FloatingPointError"
- **TECHNICAL FAILURE**: no record has the mark, and there is no folder at all, or `STATUS.json` has `state` RUNNING, or `state` FAIL with
  `force_required` false. Other errors of the evaluation, such as "EvalError: extractor 'clap' failed", belong here.
- **UNKNOWN**: all else. `state` FAIL without a `force_required` key is not abnormal: the item finished without an exception, but a final
  check failed. A folder without `STATUS.json` and a FAIL after an earlier PASS do not occur in normal operation.

All texts except the two batch-path texts and the two scorer texts were confirmed literally in the code that will train seeds 45 to 47; the
batch-path and scorer texts were named by the same session from that code. None of the guard texts has yet occurred in a real record, two
set-up texts have. (Reported by the session that runs the experiments; the script does not verify this.)

`--stopped` accepts a GUARD STOP only. `--repeat` accepts an original that is a SET-UP FAULT or a TECHNICAL FAILURE only. UNKNOWN is refused by
both. The output stores the class, the state ("no folder" if there is none) and the error text of each item that is not read, and the
number of files in `status_history/` of each run. Exactly one file is required there for a new run that is read: the record of the running job.

It refuses (exit code 2, no file, no label) if a new run has no PASS and is not named, a named original or a stopped item has a
PASS, a repeat has a PASS but is not named, an item named with `--stopped` is not a GUARD STOP, the original of an item named with its
`_r2` is not a SET-UP FAULT or a TECHNICAL FAILURE, a new run has a PASS but any FAIL record, or not exactly one file, in its `status_history/` (the old arms are exempt),
a name is not one of the six allowed, a file differs from its registered hash, the recipe, seed, update, card type or old checkpoint is not the expected one, the 100 prompts of an
arm differ from those of Base, the reference is not the locked one, or OUT exists. Captions and generation seeds of
seeds 43 and 44 were checked against Base outside this script; the same check is due for seeds 45 to 47.
`python s6_analyze.py ROOT REFERENCE_DIR --layout-check` runs the same reader and checks on the old arms only; it prints structure, no result, and writes nothing.
`test_s6.py` tests the rules with made-up data only.
