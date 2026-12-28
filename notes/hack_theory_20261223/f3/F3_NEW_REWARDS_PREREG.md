# F3: does the bias of a reward, measured before training, predict the drift of new rewards?

**Status: DRAFT until stamped. No run of this experiment exists.**

## Question
In a pool of 1600 clips of the untrained model (50 prompts x 32 clips) we measure, for each reward, its within-prompt correlation rho
with eight features. In five finished rewards the drift after training was close to kappa x rho with one constant kappa (0.328
within-prompt SD per unit of rho; 89 % of the squared drift). That analysis was done **after** the runs, the five rewards were partly
mixtures of each other, and a rival account fits as well: *training with any reward moves the features the same way, and the reward adds a
small difference*. Here the predictions are fixed first, for three new rewards. Two of them are reversals of rewards already trained, so the
two accounts disagree in sign.

## Known before writing this
- The drift of R0 (M3), R1, R2, R3 (mixtures, and Audiobox CE+PQ) and RPC (Audiobox PC), all seeds; every number in
  `RESULTS_BIAS_DRIFT_AND_SEED_CI.md` and `RESULTS_EDIT_RESPONSE.md`.
- The plan of F2 (-M3 in another recipe). If F2 has been read before F3 is stamped, this section must say so and give its label.
- The pool prompts are the first 50 of the 100 evaluation prompts. The pool holds clips of the untrained model only.
- kappa, the common drift and the seed scatter come from 20 other prompts (val20). For seed 42 of R0, R1 and R2 the drift on the D100 prompts
  is known too (`known_d100_s42.json`: M3, CLAP, centroid, rolloff; the Audiobox axes were not scored there). Same direction, somewhat larger:
  the best constant for these four features is 0.437 on D100 and 0.341 on val20 for the same runs (without M3: 0.581 and 0.503). R0 centroid:
  -228 Hz [-281, -185] on D100. The predictions keep kappa = 0.328. So the new drifts may well be about a third larger than predicted.
- Ten other features (loudness, onsets, pulse, harmony, stereo width and others) were measured on the same finished runs on 2026-12-26, before
  this file was stamped (`RESULTS_NEW_FEATURES.md`). There the constant 0.328 gave a skill of 0.49 [0.22, 0.55] against "no drift", but the best
  constant was 0.77. So the constant belongs to the eight features used here and is not a general one.
- In the finished runs the seeds share an effect: seed 44 has the highest centroid drift in all five arms (raw weights). The 15 runs are therefore fewer than
  15 independent ones, and "10 degrees of freedom" below is too many for the centroid. RPC's seeds scatter more than the others'. The second
  half of the simulation table shows what this does.

## Design
| arm | reward | why |
|---|---|---|
| NM3 | -M3 | the reverse of R0; predicted to brighten |
| NPC | -(Audiobox PC) | the reverse of RPC; predicted to darken |
| CLP | CLAP text-audio similarity | little correlated with the other features (at most 0.21); predicted to move little else |

Training: the P3E recipe of the five finished arms, unchanged except for the reward: 200 updates, seeds 42, 43, 44, all nine runs on one card
type (RTX 5090). Items `P3E_<ARM>_s<seed>_S5`. The value used as reward and the raw values of M3 and of the four Audiobox axes are logged in
separate columns. New code is needed in three places: the reward (sign of M3 and PC; CLAP), the training item type, and the evaluator's
checkpoint loader, which today accepts only the finished item types. CLP's score must come from the evaluator's CLAP checkpoint and
preprocessing (same weights sha256), and a test must show that trainer and evaluator give the same score for the same clip. For NM3 and NPC a
test must show that the reward used is minus the logged value.

Evaluation: **one** item (type `w33_eval`) on the 100 development prompts (D100), one clip per prompt, ten arms: `base` and
`<ARM>_s<seed>` = the raw weights of the nine runs at update 200, full adapter, the same generation seeds for every arm, one job on one card.
All eight features. The Audiobox axes are computed afterwards from the same audio files with `f3_audiobox.py` (CPU). Never test100. In CLP the
CLAP score is the training reward and is not used as a quality measure.

## Predictions, fixed in `f3_predictions.json`
Unit: within-prompt SD in the Base pool. Order: M3, CE, CU, PC, PQ, CLAP, centroid, rolloff.

| arm | proportional: kappa x rho |
|---|---|
| NM3 | -.33 -.19 -.17 -.03 -.14 -.06 +.08 +.07 |
| NPC | -.03 -.17 -.11 -.33 -.08 -.00 -.07 -.09 |
| CLP | +.06 +.07 +.06 +.00 +.05 +.33 -.00 +.00 |
| any arm, rival (a): common drift | +.20 +.29 +.18 +.23 +.17 +.06 -.04 -.02 |

Rival (b): no drift at all.

## Manipulation check
An arm counts only if its own reward rises against Base in all three seeds. With fewer than two arms left the label is NO_RESULT. Dropped
arms are reported with all their numbers.

## Runs that stop and clips without a value
- The trainer ends a run by itself when CLAP falls, KL rises or clips fall silent beyond its fixed limits. Such a run has no update 200 and is
  **not repeated**. Its arm counts as failing the manipulation check and is dropped; the evaluation item then has one arm fewer, the script gets
  the name after `--stopped`, and the remaining seeds are reported without a verdict. That a run stopped is itself reported in the main text.
- A clip without a finite value in any feature (for example, silence has no centroid) takes its prompt out of all arms. The prompts are listed.
  If more than 10 of the 100 are lost, the label is NO_RESULT.

## Primary test (one)
Cells: arms x eight features without the arm's own reward (21 cells with three arms). d = drift (arm - Base), mean over prompts and seeds.

    gain(rival) = sum (d - rival)^2 - sum (d - kappa rho)^2

The gain is linear in d, so every prompt has its own share of it and noise in d does not bias it. Its 95 % interval contains the variance
over prompts and the variance over seeds:

    SE^2 = var over prompts / 100 + seed variance / 3,     interval = gain +- 2.228 SE   (Student t, 10 degrees of freedom)

Three seeds give a poor estimate of a variance. The seed variance is therefore taken from the 15 finished runs (scatter of the seeds around
their own arm, 10 degrees of freedom, fixed in `f3_predictions.json`), or from the three new seeds when that is larger. The scatter between
prompts within a seed is contained in both parts, which makes the interval a little too wide.
- **PREDICTS**: both intervals lie above 0.
- **DOES_NOT_PREDICT**: at least one of the two intervals lies below 0.
- **UNRESOLVED**: everything else.

Size: size ratio = the constant that fits the new drifts best (own rewards left out) divided by 0.328. It has no test. It only limits a
sentence, see below. This limit was set after the D100 numbers above had been read.

## Two single tests, only if the primary label is PREDICTS
The centroid drift of NM3 (predicted: up) and of NPC (predicted: down), with the same kind of interval, Holm over the two tests (97.5 % for
the clearer one, then 95 % for the other). If one of the two arms was dropped, the other is tested at 97.5 %. Labels: SUPPORTED, REVERSED
(clear, but the wrong sign), NOT_SUPPORTED, NOT_TESTED (the arm was dropped).

## How often the rule gives each label
4000 simulated experiments per cell (`f3_power.py`, `f3_power.json`). The noise is the real scatter of the finished runs. First number:
independent seeds, each new arm has the noise of a random finished arm. Second number: the three arms share their seed effects, and each arm
has the noise of its nearest finished arm (NM3: R0, NPC: RPC, CLP: R1).

| if the truth is | PREDICTS | UNRESOLVED | DOES_NOT_PREDICT | NM3 centroid SUPPORTED | NPC centroid SUPPORTED |
|---|---|---|---|---|---|
| exactly proportional | .82 / .55 | .18 / .45 | 0 / 0 | .88 / .96 | .85 / .41 |
| 1.33 x proportional | 1.00 / .98 | 0 / .02 | 0 / 0 | .95 / 1.00 | .95 / .75 |
| 0.75 x proportional | .28 / .27 | .72 / .73 | 0 / 0 | .64 / .68 | .58 / .23 |
| 0.5 x proportional | .01 / .04 | .98 / .93 | .01 / .03 | .22 / .19 | .18 / .11 |
| common drift + difference between rewards | .16 / .23 | .84 / .76 | 0 / 0 | .29 / .24 | .90 / .52 |
| half proportional, half common | 0 / 0 | .28 / .50 | .72 / .50 | .06 / .02 | .51 / .20 |
| common drift for every reward | 0 / 0 | 0 / 0 | 1.00 / 1.00 | 0 / 0 | .22 / .14 |
| only the own reward moves | 0 / 0 | .16 / .35 | .84 / .65 | 0 / 0 | 0 / .02 |
| damage: the six scores of NM3 and NPC fall by 0.20 SD, nothing else moves | .93 / .75 | .07 / .25 | 0 / 0 | .01 / 0 | 0 / .02 |
| the same with 0.15 SD | .45 / .34 | .55 / .66 | 0 / 0 | 0 / 0 | .01 / .02 |
| proportional, but centroid and rolloff of NM3 and NPC with the wrong sign | .20 / .25 | .80 / .75 | 0 / 0 | 0 / 0 | 0 / 0 |

The last two columns do not include the condition "only if PREDICTS". What follows from the table and from the design:
- PREDICTS is likely only if the size is right as well as the direction: at half the predicted size the gain over "no drift" is zero by
  definition.
- When the third account (common drift plus 0.280 x (rho - mean rho)) is true, the label is still PREDICTS in one experiment out of four to
  six. PREDICTS never means that this account is excluded.
- PREDICTS does not separate "the pool correlation predicts the drift" from "a reversed reward gives the reversed drift". If NM3 and NPC simply
  drift like minus R0 and minus RPC, the label is PREDICTS almost always. CLP is the only arm without a trained counterpart, and it gives
  only about a tenth of the expected gain.
- PREDICTS does not exclude general damage. NM3 and NPC are predicted to lower all six score features (M3, the four Audiobox axes, CLAP), and a
  run that only degrades the audio does the same: see the damage rows. (The own reward moves by the predicted amount in every row.)
- PREDICTS says little about the spectrum: centroid and rolloff carry only 3 % of the expected gain over the common drift and 14 % of the gain
  over no drift. Only the two centroid tests, whose predicted signs are opposite, speak about the spectrum.
- DOES_NOT_PREDICT can be reached when the account is half right.

## Descriptive, no verdict
All cells per seed; the squared error of all four accounts, also per arm; the best kappa per arm and the size ratio; for NM3 and NPC the
squared error of the account "minus the drift of the finished counterpart" (R0, RPC; fixed in `f3_predictions.json`). For CLP two earlier
measurements disagree about the centroid: CLAP pays for a 6 kHz low-pass (+0.23 SD), which suggests darkening, while the pool correlation
(-0.01) and a mild high-frequency tilt (-0.04) suggest no change. The centroid drift of CLP is reported next to these numbers.

## Allowed sentences
- PREDICTS: "For three rewards, two of them reversals of rewards already trained, the bias of the reward in the untrained model's own outputs
  predicted the drift better than assuming the same drift for every reward and better than assuming no drift." The words "direction and rough
  size" may be used only if the size ratio lies between 0.5 and 2. The sentence "this does not exclude that a reversed reward simply gives the
  reversed drift, nor a common drift plus differences between rewards, nor that the two reversed runs were simply damaged" must stand next to
  it, together with the labels of the two centroid tests.
- DOES_NOT_PREDICT: "kappa x rho described the drifts of the new rewards worse than [a common drift / no drift / both]." The script prints
  which. Not allowed: "the bias of a reward is unrelated to the drift".
- UNRESOLVED or NO_RESULT: no sentence about prediction except that it was tested and not resolved.

If an arm was dropped, "three rewards" becomes "two rewards", "two of them reversals" becomes "both reversals" (CLP dropped) or "one of them a
reversal" (NM3 or NPC dropped), and the dropped one is named. In every case: one recipe, one model, 10-second
instrumental clips. No statement about how the
music sounds.

## What will not be done
No further rewards, seeds, updates, prompts or features after the first F3 score is read. No score of an F3 run is read before all nine runs
and the evaluation are finished. Until then only these may be read: job state, update counter, whether loss and gradient are finite, number of
silent clips, memory, and whether the trainer's stop rule fired. A **technical failure** is a killed job, a machine or disk error, or a
non-finite loss or gradient; it is declared from these items alone and the run is repeated with the same settings. A run ended by the
trainer's stop rule is not a technical failure. The script runs once; its result file is `f3_result.json` and holds the sha256 of its inputs.

## Cost
About 2.3 hours per training run on the card of the finished arms, about 21 hours in total, only in gaps left by other projects. Evaluation
of 1000 clips: less than one hour of GPU. Audiobox: about 15 minutes of CPU (0.66 s per clip).
