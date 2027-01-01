# GPU request RD1: which part of the learned reward makes the music darker?

1. **How much**: 12 training runs and 5 short evaluation items, about 7 GPU hours in total on one card.
2. **What is trained**: the same music generator, the same recipe and training prompts as the finished M3 runs; only the reward formula changes.
3. **What is measured**: 100 clips per run on the development prompts. The test set is never used. No downloads, no listening test.
4. **Question**: does the darkening come from M3's direct taste for dark spectra, from the rest of M3, or from how this model moves under any reward?
5. **Not promised**: three seeds per reward. Some questions can end undecided; the rules say beforehand which (section 5 of the rules).

Nothing starts without the owner's own yes in the session that runs the jobs. Rules: `RD1_REWARD_DECOMPOSITION_PREREG.md`.
Statements about the trainer and the finished runs come from the implementer's reading of the trainer and the run records; the writer of this package has not seen them.

## Known from the implementer
- The update-50 checkpoints of the three finished M3 runs exist (88.7 MB each). Their hashes are in `run/STATUS.json` and in `META.json` beside each state file; nobody has hashed the files again yet.
- All finished runs and the Base item ran on an RTX 5070 Ti.
- `band_levels` costs about .02 s per clip on a PC. Raw M3 is logged at full precision. The largest peak per round of the finished runs is .891251.

## Items
| Items | Content | Time (from finished runs, not measured for RD1) |
|---|---|---|
| `RD_A_s42, _s43, _s44`, same for `RD_B`, `RD_C`, `RD_W` | training, 125 updates, then the usual evaluation at update 125 in `run/evd` | 28-29 min each, 5.8 h |
| `RD50_A`, `RD50_B`, `RD50_C`, `RD50_W` | evaluation of the three checkpoints at update 50 with the existing item type, `model` = `ext:<run>:r050`, for example `ext:RD_A_s42:r050` | 11-13 min each, 0.8 h |
| `RD50_M3` | the same for `P2_RSF_base_s42..44`; optional, description only; if it is not run, put `RD50_M3` in the skip list | 11-13 min |

Peak memory of the finished runs: 10.9 GB.
Order: all `_s42` first, then `_s43`, then `_s44`. Card type: the one of `P2_RSF_base_s42..44` and of the Base item `P2_WS2_recover_X01b`.
Checkpoints at 0, 50, 100 and 125 are needed. If a checkpoint at 50 is missing, leave out that item and name it in the skip list; do not train again.

## The one override
Config of the finished run `P2_RSF_base_s<seed>`, everything kept (also the other keys of its `train.ext`), plus this one key in `train.ext`:
```
band_reward: {alpha: <arms.RD_x.alpha>, w: <the 16 numbers arms.RD_x.w>}
```
Copy the numbers from `rd1_weights.json` at full precision. In the rollout, after M3 is computed and before rewards are standardised within the 4 clips:
```
levels = band_reward.band_levels(wave.T, 48000)     # the trainer has [channel, sample]; band_levels wants [sample, 2]; the same waveform that M3 gets
reward = band_reward.combine(m3_raw, levels, alpha, w)
```
**The implementer transposes.** `band_levels` refuses [channel, sample], batches and mono with a ValueError; it does not guess. Pass a detached tensor or an array.

**What may differ in the resolved config**: the key `train.ext.band_reward`, and the list of overridden keys `train.ext.changed`, which must be exactly
sorted(list of the finished run + ['band_reward']). The finished lists are ['rounds'] for seed 42 and ['rounds', 'seed'] for seeds 43 and 44. Nothing else: there are no name or path keys.
The top-level `seed` is 42 in all runs. The real seed is `train.ext.seed` (absent for seed 42) and `train.lora.init_seed`; both are checked.

Before any training:
```
sha256sum -c SHA256SUMS
python rd1_extract.py --finished ROOT
python rd1_extract.py --config NEW/resolved_config.yaml FINISHED/run/resolved_config.yaml RD_A_s42      # 12 times, one per run
```
`--finished` stops where the extraction or the analysis would stop at Base or at a finished M3 run: records and columns of Base, its prompts, M3 and band levels against the finished table with the tolerance of the
analysis (it reads the 100 Base clips, and needs `eq1` and `eq1_out` next to `rd1`), and the configs of the finished M3 runs. It also prints notes, among them a check of the evaluation of these runs at update 125.
RD1 does not use that evaluation, but an RD1 run will have the same layout. `--config` names every key that differs and checks alpha, the 16 weights and
the seed against `rd1_constants.json`. Both print OK and give exit code 0, or name the fault and give exit code 1. Do not start training after an exit code 1; ask. The package may be changed only before the first run, with new stamps.
M3 is the raw output of its head. Nothing else changes: same seeds, prompts, noise, optimiser, guard settings. `band_reward.py` raises on a wrong shape, a wrong rate or any number
that is not finite; the run must stop then, not repair, and the implementer wraps this error so that the record of the run says "not to be repeated". The `band_reward` key, the log below and the checks do not exist in the trainer yet.

## New log, one row per training clip (500 per run)
`run/rd1_training_clips.csv`, columns: `round, prompt_id, clip, peak, m3, L01, ..., L16, reward_used, advantage`
- round 1-125, clip 0-3; `peak` = largest absolute sample as the waveform arrives; `advantage` = the output of the trainer's existing standardisation, after its clip at +-5 (four clips can never reach it).
- Do not change that standardisation: rewards cast to float32, then (r - mean)/(s + epsilon) in float32, s = sd with ddof 0, epsilon = 1e-4 (config key `advantage.eps`).
- floats written with `repr` in double precision; rewards before the cast to float32.
- every round exactly once, also after a continuation (see Failures).

## New record, one file per run
`run/rd1_run.json`, written before the record of the item closes:
```
{"standardisation": {"formula": "std_plus_epsilon", "ddof": 0, "epsilon": 0.0001},
 "checkpoints": {"50": <sha256 of the state file at update 50>, "125": <sha256 at update 125>},
 "continued_from": []}
```
`continued_from`: the checkpoints (0, 50 or 100) from which a killed run was continued, in order; empty if it never was. The field must be there.
The hashes must be those of `checkpoints.round_050` and `checkpoints.round_125` in the trainer's own `run/STATUS.json`, which are also `state_sha256` in `run/checkpoints/round_050/META.json` and `round_125/META.json`.
The extractor compares all that exist and stops if two differ.
With s = sd of the 4 rewards (with that ddof) the formula means (r - mean)/(s + epsilon). If the code turns out to do something else, stop and ask; the analysis also knows `max_std_epsilon`,
(r - mean)/max(s, epsilon), and `sqrt_var_plus_epsilon`, (r - mean)/sqrt(s^2 + epsilon), and demands one formula for all 12 runs.

## New record, one small file per run: adapter displacement
`run/rd1_displacement.json`, computed inside the item, after the last update and before the record closes, so that its sha256 is in `outputs` of `STATUS.json`:
```
{"definition": "scale*||BA||_F", "0": 0.0, "50": <D at update 50>, "125": <D at update 125>}
```
D is the quantity of the F1 rules, which say: "The adapter displacement is D = scale x ||BA||_F over all LoRA pairs." Use the function that computed it there, on the state files at updates 50 and 125,
the ones whose sha256 is in `rd1_run.json`. Those files hold the raw adapter; this recipe keeps no EMA. The value at the start is exactly 0, because the trainer refuses to start if any lora_B is not zero;
only then is D the displacement from the start. It is description only: a missing or unusable file is no reason to repeat or stop a run. No label uses it.

## Checks before training counts
1. On the training machine: `python test_band_reward.py` (needs `band_reward.py`, `rd1_weights.json`, `rd1_golden.json`) prints PASS.
2. In every round the trainer recomputes both numbers in double precision from the row it wrote, with exactly the constants of `rd1_analyze.py`, and stops if one is off by more than the tolerance:
```
size      = 1 + |m3| + sum_b |L_b * w_b|                                 # per clip
reward    : |reward_used - (alpha*m3 + sum_b w_b*L_b)|  <=  1e-6 * size
den       = s + 1e-4                                                     # s = sd (ddof 0) of the 4 logged rewards
advantage : |advantage - (reward_used - mean)/den|      <=  1e-5 + 4e-6 * (largest size of the 4 clips) / den
```
   The advantage is computed by the trainer in float32, so 1e-6 relative cannot hold for it: 23 % to 99.99 % of clean groups would exceed that. Test this check on stored numbers before the first run.
3. Round 1: raw M3 of the 4 clips equals round 1 of `P2_RSF_base_s<seed>` within .05, as the model is still Base. If not, stop after round 1 and ask.
4. `peak` is .8913 within 1e-4 on every clip. If not, go on and report it.
5. `sha256sum -c`, `--finished` and `--config` above pass (the last for all 12 runs).
6. With `band_reward: {alpha: 1, w: 16 zeros}` the code must give the rewards of the old path on stored numbers (a unit test, no run).

## What must be recorded
The names below are those of the real records of one finished training run and one finished evaluation item. The extractor stops if something in this list is absent, except where it says "note".
- Every item, `RD_*` and `RD50_*`: `STATUS.json` with state PASS and `mock_rm` false.
- `RD_*`, as the trainer already writes it: in `STATUS.json`, `result.evd` with `spec`, `round` 125, `checkpoint_sha256` and `per_clip_sha256`; `outputs` with the sha256 of `run/evd/per_clip.csv` and of
  `run/checkpoints/round_125/state.pt`. All records of the state at 125 must agree. File `run/resolved_config.yaml`.
- `RD_*`, **new: the implementer must add these files to `outputs` of `STATUS.json`**, because the trainer registers a fixed list: `run/rd1_training_clips.csv`, `run/rd1_run.json`, `run/rd1_displacement.json` (the last: note).
  When the first run has finished, look only at the names in `outputs` and see that the three are there, before the next run starts.
- `RD50_*`: `per_clip.csv` with `model` = `ext:<run>:r050`, and `manifest.csv`, both in `outputs`, as the existing item type does. One table may hold the three seeds. No new record type is needed.
- Columns of every `per_clip.csv`, also that of Base: `prompt_id, k, model, cfg_scale, steps, path, sha256, m3, clap, centroid_hz, rolloff85_hz, bw30_hz, peak, rms, silent`.
- Columns of every `manifest.csv`: `path, sha256, model, checkpoint_sha256`, and `seed` (note). `model` is `ext:<run>:r050` or `ext:<run>:r125`; `checkpoint_sha256` is the hash of the state file.
  It must equal the hash in the record of the training run. Two different rows for one clip stop the extractor. `run/evd/manifest.csv` is used if it exists; if not, the other records of the state at 125 decide and the seeds are a note. The item itself refuses to load a checkpoint whose hash differs from that record.
- Columns of `run/rd1_training_clips.csv`: all 23 named above.
- Clips: `path` under `ext/<item>/` of the item itself, for `RD_*` and `RD50_*`. Not checked for Base, because its clips may be reused ones of an older item; Base is compared by its levels and its M3 values instead.
- Evaluation: exactly the 100 development prompts of Base, one clip each, 50 steps, CFG 1, the evaluation seeds of the finished runs.
- Finished runs `P2_RSF_base_s42..44`, in the same result tree: `run/resolved_config.yaml`; `run/STATUS.json` or `run/checkpoints/round_050/META.json` with the hash of the state at update 50 (note if absent);
  `run/training_log.csv` with columns `round` and `raw_rewards` (values separated by semicolons), used only to compare M3 in round 1 (note if absent or in another format).

Who checks the rest:
- Checked by the extractor from the records, as a note: evaluation seeds against those of Base (`seed` in `manifest.csv`), card type against that of Base (`host_gpu` in `STATUS.json`);
  the first line of `run/resolved_config.yaml`, which has the sha256 of the content and the fingerprint that `run/STATUS.json` repeats.
- **Not checked by the package**, because the trainer registers no sha256 for them: that `run/evd/manifest.csv` and `run/resolved_config.yaml` are unchanged since the run. The rows of that manifest must fit the clips of the
  registered table (path and sha256) and the recorded state; the config must equal the finished one except for the reward. `resolved_config_sha256` in `STATUS.json` is not the hash of this file and is not used.
- **Reported by the implementer, not checked by the package**: that the evaluation used raw weights and not EMA, the sha256 of the trainer files used, and that the trainer's check 2 ran in every round.

## Failures
| What happened | What to do |
|---|---|
| Infrastructure: job killed, machine error, item gave way to another user, or check 2 stopped although the logged numbers meet the tolerances above (the check itself was wrong) | continue from the last checkpoint (0, 50 or 100) or repeat with the same seed, if no evaluation of that run has been read; report it |
| `band_reward` raised a ValueError | not to be repeated; the arm gets no label |
| Check 2 stopped and the logged numbers really miss the tolerances | not to be repeated; the arm gets no label; find the cause before any other run starts |
| The trainer's own guards stopped the run | not to be repeated; the arm gets no label |
| The run finishes but makes noise or silence | a result; evaluate it |

- Continuing: cut `rd1_training_clips.csv` back to the round of the checkpoint, so that every round appears exactly once, and add that round to `continued_from`. Such a run is valid. The analysis lists it.
- To tell a false stop of check 2 from a real one, recompute the stopped round from the logged row with the formulas above. Keep the row and the result of this recomputation in the report.
- No label: put the run and the `RD50_*` item of that arm in the skip list.
- New names: if an item gave way before its model started, its repeat is called `<item>_r2` (then `_r3`, ...). Write one line per such item in a text file, for example `RD_A_s42 = RD_A_s42_r2`.
  The extractor accepts only this form, at most one line per item, and refuses a stand-in for an item that is itself PASS. `model` then carries the new name, for example `ext:RD_A_s42_r2:r050`.

## Afterwards, on the CPU, once
```
sha256sum -c SHA256SUMS
python rd1_extract.py ROOT TABLES [MISSING_ITEM,...|-] [RENAMED.txt]
python rd1_analyze.py TABLES rd1_result.json
```
Both programs check the stamps of the package themselves and refuse if a file is not the stamped one. `-` means that nothing is missing.
"Once" means: the single run is used when the labels have been computed and written. Only then does the analysis leave `RD1_ANALYSIS_DONE.json` in TABLES, and it refuses to run again on them, whatever the
output name. A stop before that (a missing output folder, an absent column, a failed check) does not use it up and prints no label.
Both need the folders `eq1` and `eq1_out` next to `rd1`. Do not look at the audio or the spectra of single arms before all items are there. Search the outputs for user and machine names before publishing.
