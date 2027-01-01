# RD1: where does the darkening come from?  Rules fixed before any run exists

Everything below, `rd1_constants.json` and the scripts are frozen by `SHA256SUMS`. Numbers that decide are in `rd1_constants.json` under `rules`.
"Post hoc" marks facts that were known when these rules were written; they are not evidence of this experiment.

## 1. Question and design
Training the generator on the learned reward M3 makes its audio darker. M3 is split into exact additive parts and each part is trained on alone.
L = 16 half-octave band levels of a clip (dB, clip scaled to peak 0.8913). S = covariance of L within a prompt, c = Cov(L, M3) within a prompt, both from
the finished pool (50 development prompts x 32 Base clips). d = the measured change of M3 per dB of nominal band edit. An edit of one band moves the
neighbouring levels too: realised change = E x nominal edit, so the slope per dB of level is **beta = E^-1 d** (condition number of E 1.40, corr(beta, d) .996; no
regularisation). h = c - S beta. All rewards have the form **r = alpha * M3 + sum_b w_b L_b**, M3 = raw head output, no z-score.

| Arm | alpha | w | Meaning |
|---|---|---|---|
| RD_A | 0 | beta | the linear band preference of M3, called a |
| RD_B | 1 | -beta | the rest of M3, called e. a + e = M3 exactly |
| RD_C | 1 | -b, b = S^-1 c | M3 minus its regression on the levels: no linear covariance with any level in the pool |
| RD_W | 0 | see table | band reward with its response half inside, half outside the two leading directions of S, orthogonal to the M3 drift |

Seeds 42, 43, 44 for every arm: 12 runs. All else equals the finished runs `P2_RSF_base_s42..44` (125 updates of 4 clips, rewards standardised within
the 4 clips of a prompt). The constant of a reward and, for arms A and W, its scale have no effect.
Evaluation: the 100 development prompts, 50 steps, CFG 1, raw weights, update 125 (decides) and update 50 (fallback, otherwise description).
The comparison is Base on the same card type (`P2_WS2_recover_X01b`). The test set is not used.

| band | w of RD_A | w of RD_B | w of RD_C | w of RD_W |
|---|---|---|---|---|
| 1 | 0.0012211946735012093 | -0.0012211946735012093 | 0.0031390635646546933 | -0.014147 |
| 2 | 0.002121534337884207 | -0.002121534337884207 | -0.001611188423041932 | -0.177867 |
| 3 | -0.0015890064577858702 | 0.0015890064577858702 | -0.0016280940304881175 | -0.224003 |
| 4 | 0.0019316786472666693 | -0.0019316786472666693 | -0.0001391521302733876 | -0.042682 |
| 5 | 0.01761492798653951 | -0.01761492798653951 | -0.017825881192917704 | 0.192796 |
| 6 | 0.009328797160919106 | -0.009328797160919106 | -0.013066995623988421 | 0.330661 |
| 7 | -0.0006449398735248936 | 0.0006449398735248936 | -0.0067995114679924645 | 0.32061 |
| 8 | -0.022921495389722858 | 0.022921495389722858 | 0.017578083374708516 | 0.260755 |
| 9 | -0.019254153619625264 | 0.019254153619625264 | 0.01166252392614882 | 0.116395 |
| 10 | 0.008976613232651545 | -0.008976613232651545 | -0.005309309476717324 | -0.113817 |
| 11 | -0.0003776654281318679 | 0.0003776654281318679 | -0.00472401433048719 | -0.299666 |
| 12 | -0.0008752924344838103 | 0.0008752924344838103 | -0.0005273429458417097 | -0.400706 |
| 13 | 0.020342623701919662 | -0.020342623701919662 | -0.008775613429543529 | -0.343937 |
| 14 | -0.007030753083121242 | 0.007030753083121242 | -0.0030731718739031534 | -0.150897 |
| 15 | -0.020440540329616393 | 0.020440540329616393 | 0.013707125800424774 | 0.147535 |
| 16 | 0.0004042513482445288 | -0.0004042513482445288 | -0.0001531058244735318 | 0.39897 |

b: ridge was allowed and not needed (lambda 0 chosen by leaving out prompts). Held-out mean residual covariance has norm .026 against |c| = 2.78; single
held-out folds have rms norm 1.96. RD_W: weights sum to 0; the two halves of its response have equal norm; its sign is the one that avoids silence.

## 2. Pictures and what they predict
All four were fitted to the finished M3 runs, so their fit to those runs is post hoc. They are not exhaustive.
- **SEL**: one step for everything; drift proportional to Cov(L, reward).
- **SHELF**: SEL, but the two leading directions of S are amplified.
- **PATH**: drift = a_d S(band part) + a_h (rest); the band part moves the model more easily. Reference ratio used here: a_h/a_d = .253.
- **MECH**: the rest of M3 has a separate darkening effect.

**The ratio .253 is a reference point, not a well-determined fit.** Three fits to the same finished runs, all post hoc:

| Fit | a_h/a_d |
|---|---|
| least squares on the 16 raw levels, common level included | .253 |
| the same with the common level removed, as in every RD1 read-out: drift = 3.87 S beta - 0.44 h | -.11 (seeds -.37, -.17, +.13; 95 % range over redrawn pool prompts -1.12 to .18) |
| own gains of the M3 runs | .41 |

The reference lies outside that range, but the drift hardly separates the ratios: relative error .150 at -.11, .152 at 0, .168 at .253. Predicted T (section 3) at -.11, 0, .253, .41: .270,
.222, .109, .040. So smaller ratios lie farther from the covariance prediction. No label and no sentence says that .253 is the fitted value.

Post hoc facts (raw levels, common level included): drift of the M3 runs = 4.47 S beta + 1.13 h (R2 .969), or 4.52 S d + 1.13 (c - S d) (R2 .972); inside and outside the leading plane 8.07 and
2.12 (R2 .990), with the common level removed 7.05 and 2.18 (R2 .945); c alone R2 .80. corr(S d, drift) = .990, but a random d reaches that with probability about .01. The gains of the M3 runs in the next
table's units are a .88 and e .80 (three-seed means).

| Read-out | SEL | SHELF | PATH | MECH |
|---|---|---|---|---|
| own gain of A, pool sd | 1.12 | 2.82 | 2.19 | 1.19 |
| own gain of B, pool sd | 1.12 | 1.09 | .91 | .67 |
| **ratio A/B** | **1.00** | **2.58** | **2.41** | **1.77** |
| gain of e in A = gain of a in B | -.19 | -.53 | -.15 | +.33 |
| shelf ratio of W | 1.0 | 3.2 | 1.0 | 1.0 |
| T (section 3) | -.222 | -.217 | +.109 | +1.47 |
| slope of B, dB, before saturation | -12.1 | -13.6 | -2.2 | +10.3 |
| slope of C, dB, before saturation | 0 | 0 | +6.8 | +14.5 |

Gain rows are fitted to the gains of the M3 runs, slope rows to their drift. The two fits disagree: with the drift step SEL would give own gains of 3.8 sd.
For PATH with a_h/a_d 0, .5, .75: T = .222, .000, -.111. SEL fits the two gains of the M3 runs badly.

## 3. Statistics and labels
**Every read-out of the spectrum first removes the common level** (the mean of the 16 band levels). Own gains use the rewards as trained, with all levels.
Every interval uses 4000 bootstrap draws of the 100 prompts (seed 42), the same draws for all arms. **Seed rule**: the three seeds have the same sign and the
95 % prompt interval of their mean excludes 0. `SEED_ROBUST`: an interval that adds the seed variation (Student t, 2 degrees of freedom) also excludes 0. If
it does not, the sentence starts with "In these three runs only."

**GAB, primary.** gA = mean gain of a in the runs A, gB = mean gain of e in the runs B, both against Base and divided by the pool sd
(0.2976 and 0.6120). Paired by seed: gA - 1.4 gB.
- Learning gate first: gA and gB must each be positive by the seed rule. If one is not, the word is `NOT_LEARNED`: nothing is compared and no sentence is given.
- `RAISED_MORE`: gA - 1.4 gB positive by the seed rule.
- otherwise `UNRESOLVED`. There is no opposite label: it would have power .4 to .55 and saturation of arm A would produce it too.
- 1.4 and not 1: exact selection from the pool, with one common strength, already gives up to 1.25, because a and e have different tails.
- **Equal steps are assumed, not tested.** The gate stops a stalled arm B, not a weaker one. False RAISED_MORE under SEL is about .05, .13, .27, .51 and .85 when the step of B is .8, .7, .6, .5
  and .3 of that of A (section 5). At a true ratio of 1.25, which exact selection allows, it is .05, .11, .20 and .36 when the step of B is 1, .9, .8 and .7 of that of A. Every GAB sentence therefore carries this condition.
- **Adapter displacement, printed next to the label.** D = scale x ||BA||_F over all LoRA pairs (the definition of the F1 rules), at updates 50 and 125. The analysis prints D of every run and the ratios
  B/A, C/A and W/A per seed; B/A stands right next to the GAB label. D is a size in weight space, not the step of the theory. It is reported so that a reader can see whether arm B moved as far as arm A.
  It carries no label and changes no label. Equal D does not show equal steps, and unequal D does not show unequal steps. Without the file of a run the analysis still runs and prints "not available".

**W, shelf.** Drift of W = q_in x (part in the plane) + q_out x (part outside). q_out must be positive by the seed rule and R2 at least .5.
- `SHELF_AMPLIFIED`: q_in - 1.8 q_out > 0 (and q_in > 0). `NOT_AMPLIFIED`: < 0 (and q_in > 0). `SHELF_REDUCED`: q_in - q_out/1.8 < 0. Each by the seed rule.
Order: q_out and R2, then `SHELF_REDUCED` (this one does not ask for q_in > 0), then q_in > 0, then the other two.

**BC, secondary.** slope = mean of the 8 low bands minus mean of the 8 high bands. T = (sB slope_B + sC slope_C) / (2 sA slope_A), s = pool sd of the reward.
Two one-sided 5 % tests that include the seed variation and the sampling error of the prediction (sd .098 and .082):
T above -.217 (covariance) and T below .109 (PATH at .253).
- only the second holds: `BELOW_PATH`. Only the first: `BETWEEN` if the interval also ends below .5, else `ABOVE_COVARIANCE`. Both or neither: `UNRESOLVED`.
- arm A must have the label DARKENS, and A, B and C must each have raised their own reward (seed rule). If one bootstrap slope of A is not positive: `UNRESOLVED`.
- the interval of T also contains the seed error of slope_A. It contains the seed variation already, so a BC label is always SEED_ROBUST.

**A and B, secondary.** `DARKENS` / `BRIGHTENS`: seed rule, mean slope beyond 1.79 dB (a tenth of the M3 drift), and the prompt interval beyond 1.34 dB, the largest
slope of a shuffled-reward run (this is the control for drift common to all training). `NO_DRIFT_IN_MARGIN`: the 90 % interval with seed variation lies inside
+-6.43 dB (half of what covariance-driven drift predicts for B). Otherwise `UNRESOLVED`. "Small" is a statement inside this margin, not "no drift".
Order: `NO_DRIFT_IN_MARGIN` is tested first, so a clear drift of 2 to 6 dB is called `NO_DRIFT_IN_MARGIN`.

**Arm C has no label of its own**: no margin for its drift had adequate power. It serves T. If it is not stopped at update 125, one descriptive
sentence is printed with its slope, the 95 % interval and the mean slope of the M3 runs: numbers only, no conclusion.

**Small labels** (`NO_DRIFT_IN_MARGIN`, `NOT_AMPLIFIED`) need an arm that raised its own reward (seed rule); otherwise `UNRESOLVED`.

**Flagged and stopped runs.** A clip is flagged if silent, M3 not finite, 30 dB bandwidth below 200 Hz, rms below .025 or above .5 (1 of 1600 pool clips, 0 of 700 finished
evaluation clips). Two words stop an arm at an update:
- `COLLAPSED`: a run has more than 10 of 100 clips flagged.
- `OUT_OF_RANGE`: no run collapsed, but the own gain of a run is above 10 pool sd (the largest finished gain is 1.61). This is not called a collapse in any sentence: the first-order reading
  is no longer trusted at such a step.

Either way each label that uses this arm is taken at update 50, for all its arms at 50; small labels are not given there. Stopped at both updates: `UNRESOLVED`. How often the range rule
fires although nothing collapsed (own gains of the drift fit, log-normal seed sd .29, arms independent; the old limit of 6 sd for comparison):

| Picture, step | arm A, 10 sd | arm W, 10 sd | any of the four arms, 10 sd | arm A, 6 sd | any of four, 6 sd |
|---|---|---|---|---|---|
| SEL, 1 | .001 | .002 | .007 | .17 | .58 |
| SEL, 1.5 | .08 | .10 | .33 | .82 | 1.00 |
| SHELF, 1 (1.5) | .000 (.004) | .000 (.000) | .000 (.011) | .01 (.28) | .03 (.63) |
| PATH, 1 (1.5) | .000 (.004) | .000 (.005) | .000 (.019) | .01 (.28) | .06 (.78) |
| MECH, 1 (1.5) | .000 (.000) | .000 (.000) | .000 (.000) | .00 (.00) | .00 (.00) |

The pictures do not fix the own gains of B and C; under SEL they equal that of A, otherwise the larger of A and W was used, so "any of four" is an upper bound there. With the gain-fitted steps
all own gains are smaller. `COLLAPSED` has no rate under a picture, because the pictures say nothing about flagged clips; at the observed base rate (1 of 1600) it practically never fires.

**Clips that cannot be used.** Every label must also come out the same without the prompts that have a flagged clip in any run used; if it does not, or if fewer than 50 prompts remain, it is
`UNRESOLVED`. A prompt whose M3 is not finite is left out wherever M3 enters (own gains of B and C, GAB in both arms, descriptive gains), in all three runs; again at least 50 must remain.
A missing run gives `UNRESOLVED`.

## 4. Decision table
Allowed sentences are printed by `rd1_analyze.py`; no other causal sentence may be written. Each is limited to this recipe, 125 updates, development prompts.
Seed word: "In these three runs only." precedes a sentence whose label is not SEED_ROBUST.

| Label | Speaks against | Must not be written |
|---|---|---|
| GAB RAISED_MORE | SEL | "PATH is shown"; "the shelf is shown" (SHELF and MECH predict it too) |
| GAB UNRESOLVED | nothing | "both parts are equally easy to move" |
| GAB NOT_LEARNED | nothing | "the rest of M3 cannot be learned" |
| W SHELF_AMPLIFIED | SEL, PATH | any name for the mechanism (for example the optimiser) |
| W NOT_AMPLIFIED | SHELF | "the response is proportional to S" |
| W SHELF_REDUCED | all four | the same |
| BC ABOVE_COVARIANCE | SEL, SHELF | "PATH is shown" |
| BC BETWEEN | SEL, SHELF, MECH | "PATH is shown" |
| BC BELOW_PATH | PATH at a_h/a_d = .253, MECH | "the mechanism is selection"; "PATH is refuted" (ratios above about .4 are not excluded) |
| A DARKENS | nothing | "M3 darkens because of its band preference" |
| A BRIGHTENS or NO_DRIFT_IN_MARGIN | all four | "the measured slopes are wrong" |
| B BRIGHTENS | MECH | a choice among the other three; "the rest of M3 prefers bright music" |
| B DARKENS | SEL, SHELF, PATH | "there is a hidden mechanism" |
| B NO_DRIFT_IN_MARGIN | nothing | "the rest of M3 has no effect on the spectrum" |
| any UNRESOLVED | nothing | "no drift", "no difference" |

Never, whatever the result:
- "C does not drift, so the drift is covariance-driven": zero covariance with the levels is removed by any linear image of the pool covariance.
- "the parts add up, so beta is right": a + e = M3 holds for every beta, so additivity cannot validate beta. "Removing the regression works in general."
- "arm A drifts in the shape of M3, so ..." beyond the drift of arm A itself.
- "equal steps were shown", whatever the displacement ratio is.
- any statement about the test set, other recipes, other generators, other reward models, human preference or audio quality.

**Conditions printed with the sentences.** "Too large by k" means: measured slopes = k times the true ones.

"Wrong rejection" = PATH at .253 is true, the slopes are wrong by exactly the factor, and the label still rejects it (steps .5 / 1 / 1.5). "Fails by chance" = probability that the condition
is violated by the sampling error of the edit slopes alone (relative se .103; true = measured x (1 + .103 z); in brackets with the roles of true and measured exchanged).

| Sentence | Condition | Wrong rejection of PATH there | Fails by chance |
|---|---|---|---|
| BC BELOW_PATH | measured slopes not too large by 1.11 or more | .07 / .07 / .06 | **.17** (.14): .96 standard errors |
| B DARKENS, against PATH only | measured slopes not too small by 1.3 or more | .00 / .01 / .08 | .002 (.012): 2.9 standard errors |
| BC ABOVE_COVARIANCE, BETWEEN | measured slopes not too large by 1.8 or more: the sign of h flips there and "the rest of M3" loses its meaning | does not apply (these labels do not reject PATH) | under .0001: 4.3 standard errors |

**BELOW_PATH is conditional on an assumption that sampling error alone violates in about 17 % of cases**: 1.11 is less than one standard error, so nobody can say that the condition is met. Its
printed sentence says this. Averaged over the sampling error, without the condition, PATH at .253 is rejected in .03 to .04 of cases (section 5), since most errors are not that large; this number
covers sampling errors only. Errors of the slopes from other sources (section 6 point 4) have no probability here and are covered only by the conditions.

Other conditions:

| Sentence | Condition | Why |
|---|---|---|
| GAB RAISED_MORE | A and B make about the same step; a step of B below about .8 of that of A can produce it | false rate at .8: .05 if the true ratio is 1, .20 if it is 1.25 (.36 at .7) |
| all BC | A, B and C make steps equal to within about two | section 6 point 3 |
| all W | first order: a drift common to all training, or a covariance that grows during training, could give the same ratio | not simulated |

The slope conditions are printed again with the list of pictures when a picture is rejected through such a label. The predictions of SEL and SHELF do not use the slopes.
If "speaks against" removes all but one picture, the remaining one is "not spoken against", never "shown".

**Descriptive only**: M3, FAD, CLAP, centroid; the full matrix of gains of a, e, M3 and w.L (new runs, finished M3 runs, shuffled runs); reciprocity (gain of e in A against
gain of a in B: expected -.15 to -.19, SHELF -.53, MECH +.33, noise .08 to .13); additivity of the M3 gains from A and B (two numbers, two weights: always exact; only positive weights near
.47 and .97 would be informative); superposition of the drifts; drift shapes; adapter displacement and its ratios; slope of C and the slope that the clips logged in the runs of C predict; update 50.

## 5. Power (`rd1_power.json`, 1000 simulated experiments per cell, calling `labels` and `gain_ratio` of `rd1_rules.py`)
What this leaves out: flagged clips, the range rule (section 3), the fallback to update 50, missing runs, and the learning gates of BC, A, B and W. The gate of GAB is included. 200 bootstrap
draws instead of 4000. So these are powers for runs that learn and are not stopped.

**Primary, GAB = RAISED_MORE, three seeds.** Run-to-run sd of log gain .29 (finished M3 runs). How much of it the runs of one seed share is unknown.

| True own-gain ratio | nothing shared | half | 80 % | SEED_ROBUST (half) |
|---|---|---|---|---|
| 1.00 (SEL) | .01 | .00 | .00 | .00 |
| 1.25 (nonlinear selection) | .06 | .05 | .02 | .00 |
| 1.77 (MECH) | .31 | .35 | .40 | .06 |
| 2.41 (PATH) | .67 | .82 | .92 | .27 |
| 2.41, half step | .60 | .71 | .77 | .20 |
| 2.41, but A saturates at 1.6 sd | .31 | .37 | .42 | .06 |
| 2.58 (SHELF) | .74 | .88 | .97 | .32 |
| 3.95 (PATH at .253) | .97 | 1.00 | 1.00 | .59 |

With five seeds per arm the label at 2.41 is not more frequent (.77, as all five signs must agree), but SEED_ROBUST rises from .27 to .61.
`NOT_LEARNED` comes up in at most .005 of these cases, at half step in .02 to .03.

**False GAB label under SEL (true ratio 1) when arm B makes a smaller step than arm A**, with the gate:

| Step of B / step of A | nothing shared | half | 80 % | NOT_LEARNED (half) |
|---|---|---|---|---|
| 1 | .01 | .00 | .00 | .00 |
| .8 | .06 | .05 | .03 | .00 |
| .7 | .14 | .13 | .11 | .00 |
| .6 | .25 | .27 | .30 | .01 |
| .5 | .44 | .51 | .59 | .01 |
| .3 | .80 | .85 | .87 | .07 |
| .1 | .62 | .63 | .63 | .37 |
| 0 (B stalls in all runs) | .08 | .08 | .08 | .92 |
| one run of B stalls, two at full step | .04 | .03 | .02 | .49 |

The same at a true ratio of 1.25 (half shared; computed by `test_rd1.py` with the functions of `rd1_power.py`, not in the JSON): .05, .11, .20, .36 at a step of 1, .9, .8, .7.

**False rejection of PATH at .253 when the measured slopes are wrong** (steps .5 / 1 / 1.5):

| true / measured slopes | measured too | BELOW_PATH | B DARKENS |
|---|---|---|---|
| .7 | large by 1.43 | .75 / .89 / .92 | .00 |
| .8 | large by 1.25 | .34 / .45 / .48 | .00 |
| .833 | large by 1.2 | .23 / .30 / .30 | .00 |
| .901 | large by 1.11 | .07 / .07 / .06 | .00 |
| 1 | - | .01 / .00 / .00 | .00 |
| 1.2 | small by 1.2 | .00 | .00 / .00 / .01 |
| 1.3 | small by 1.3 | .00 | .00 / .01 / .08 |
| 1.4 | small by 1.4 | .00 | .01 / .09 / .46 |
| 1.5 | small by 1.5 | .00 | .02 / .29 / .81 |
| 1.8 | small by 1.8 | .00 | .10 / .89 / 1.00 |

**Secondary, step of the M3 runs (range over steps .5 to 1.5 in brackets).**

| Truth | B | BC | W | true picture rejected |
|---|---|---|---|---|
| SEL | BRIGHTENS .99 (.79-1.00) | BELOW_PATH .95 (.90-.96) | NOT_AMPLIFIED 1.00 | .01 (.01-.03) |
| SHELF | BRIGHTENS .99 (.83-1.00) | BELOW_PATH .96 (.91-.96) | SHELF_AMPLIFIED .95 (.93-.95) | .02 (.01-.03) |
| PATH .253 | NO_DRIFT .82 (.98-.62) | ABOVE or BETWEEN .84 (.80-.85) | NOT_AMPLIFIED 1.00 | .04 (.03-.04) |
| PATH .4 | NO_DRIFT .59 | ABOVE or BETWEEN .63, BELOW_PATH .14 | NOT_AMPLIFIED 1.00 | .14 |
| PATH .5 | BRIGHTENS .62 | ABOVE or BETWEEN .42, BELOW_PATH .27 | NOT_AMPLIFIED 1.00 | .27 |
| PATH .75 | BRIGHTENS .94 | BELOW_PATH .76 | NOT_AMPLIFIED 1.00 | .76 |
| PATH .253, both slope conditions hold | NO_DRIFT .91 (.99-.75) | ABOVE or BETWEEN .93 (.86-.93), BELOW_PATH .00 (.00-.01) | NOT_AMPLIFIED 1.00 | .00 (.00-.01) |
| MECH | DARKENS 1.00 (.78-1.00) | ABOVE_COVARIANCE 1.00 | NOT_AMPLIFIED 1.00 (.96-1.00) | .00 |
| no drift at all | NO_DRIFT 1.00 (the gates can block it) | none | any label under .02 (.04 with larger seed noise) | - |

The slope conditions are text: they change no label, so a new factor leaves the other rows as they are. In the row "both slope conditions hold" the error of the slopes is drawn from its sampling
distribution, limited to errors inside 1.11 and 1.3; the row above it has no such limit.
The last column counts A, B, BC and W; GAB adds at most .06 for SEL. Larger seed noise changes these by at most a few points, except W under MECH at half step (.71).

**What the 12 runs can decide with real power**: whether the two leading directions are amplified (W); whether the rest of M3 darkens by itself (B, BC).
**With fair power**: SEL against the other three (GAB, .67 to .92 if A does not saturate); covariance against PATH if a_h/a_d is near .25 (BC, .8).
**Not decidable here**: PATH with a_h/a_d of about .4 or more against covariance-driven drift by T; PATH against SHELF or MECH by the gain ratio; a claim about new
seeds from the gain ratio; the size of the gain ratio; whether C has exactly no drift.
**Smallest changes that would help** (not part of this package): two more seeds for A and B (4 runs, about 2 h), which buys a claim beyond the three runs; 32 Base clips on
each of the 125 training prompts (about 2.7 h), which would cut the pool error by about half (factor .53 = sqrt(50/175), assumed in the simulation) and raises BETWEEN or ABOVE under PATH from .84 to .88.

**Alternatives rejected.** C alone: power .34 to .83, depends on the step. C/A alone: false up to .24 if A saturates. Dropping C for more seeds of B: B/A is weak under
saturation. Dropping A: it is the unit. More seeds for W: already above .93. Scaling by M3 instead of A: false .16 at half step; the finished runs may be saturated.

## 6. Weak points known now
1. Every prediction is first order, from Base. Drift of second order for C is .13 to .39 of the M3 drift in norm, though under 3 % of it in slope; for a_h/a_d near .5 and large
   steps it can hide the effect of PATH on C.
2. GAB needs one common step per unit of standardised reward. If A saturates (its predicted drift is about three times that of M3) the power falls to about .4. The label cannot
   be produced by saturation of A, but it can by a weaker step of B alone. The gate removes most full stalls of B (.08 remain), not a partial one (.51 at half step;
   at a true ratio of 1.25 already .20 at .8 of the step).
   The adapter displacement makes an unequal movement visible but cannot settle this point.
3. T needs A, B and C to make equal steps; if B and C make half the step and nothing saturates, a false "above covariance" has probability up to about .17 in the read-out comparison
   and .03 to .05 in the full rule.
4. beta and b have sampling errors. The sign of h flips only if beta is 1.8 times too large (4.3 standard errors of the edits), but BELOW_PATH is already unsafe beyond 1.11, which is less than one
   standard error (chance .17). Errors from the edits leaving the path of real
   audio, from reconstructed spectra or from another population of clips are not covered by that.
5. S, c, b and the pool sd come from 50 development prompts that are also evaluation prompts; the runs train on other prompts. That the clips made during training have the
   same covariance as the pool clips is an assumption; the training log lets us describe it.
6. All pictures were fitted to the M3 runs, and the gain fit and the drift fit disagree (a_h/a_d .41 against .253). The gains of MECH rest on a step of 1.87 chosen for it.
7. The range rule rarely fires at step 1 (at most .007 for any of the four arms) but at 1.5 times the step under SEL it stops some arm with probability about .33; its labels then come from update 50.
8. Rewards of A and C rise for silence (+1.3 and +1.9 pool sd) and for a low hum (+1.6 and +2.0). The flags are meant to catch this; they were not calibrated on collapsed audio.
   The levels use the mean of the two channels, as in EQ1. A clip with the channels in antiphase therefore sits at the floor in every band, and no flag on rms catches it.
9. The levels of arm rewards ignore loudness by construction; M3 changes by -.014 per dB of gain.
10. Three seeds. The flipped-reward runs are not a reference here: no band-level table of them was available.

## 7. What counts as a deviation
Statements about the trainer come from the implementer's reading of it; the writer of these rules has not seen it.

**The extractor stops** (no table, no label) if
- a file of this package is not the one in `SHA256SUMS` (the analysis checks this too);
- the config of a run differs from that of the finished M3 run of the same seed in any key but two: `train.ext.band_reward`, and the trainer's list of overridden keys `train.ext.changed`, which must be the sorted
  old list with `band_reward` added; or if that finished config is missing, or alpha, a weight or the seed is not that of the arm and run;
- the sha256 of an evaluated checkpoint (update 50 or 125, in the records and `manifest.csv` of the evaluation) is not the one its training run recorded, or the table names another run or update, or the manifest has two different rows for one clip;
- a needed column is absent, a table has other prompts than the 100 of Base, or a clip of an RD item lies outside the folder of that item.

Its config check is run with `--config`, and its check of the finished items with `--finished`, before the first run. A change of the package after the first run is a deviation.

**The analysis stops** (no label) if the seed, a weight, a logged reward or a logged advantage is wrong, if the log is not exactly rounds 1 to 125 with clips 0 to 3, each once, if a level is not finite, or if
the levels or the M3 values of Base differ from the finished table by more than rounding. Tolerances: reward 1e-6 x size with size = 1 + |m3| + sum |w_b L_b|; advantage 1e-5 + 4e-6 x (largest size of the 4 clips)/den,
where den is the denominator of the recorded formula (sd + 1e-4, ddof 0). The advantages are recomputed with the formula, ddof and epsilon that the runs recorded, which must be the same in all runs.

**Reported, no stop**: a training clip whose peak is not .8913 within 1e-4 or not a number; M3 in round 1 that differs from the finished run with the same seed, or could not be compared; other evaluation seeds or
another card type than Base, or no record of them; a run config that does not have the checksum written in its first line; no record of the finished M3 runs at update 50 (for `RD50_M3`, description only); a missing or unusable displacement file.

**Reported by the implementer, not checked by the package**: raw weights and not EMA in the evaluation, the sha256 of the trainer files, and that the trainer's own check ran in every round.
The place of the Base clips is not checked either, because they may be reused clips of an older item; their levels and M3 values are.
Nor does the package check that `run/evd/manifest.csv` and `run/resolved_config.yaml` of a training run are unchanged since the run: the trainer registers no sha256 for them. Their content is compared as said above.

**Failed and repeated runs.**
- Infrastructure stop (job killed, machine error, item gave way, or the trainer's check stopped although the logged numbers meet the tolerances above): the run may be continued from its last checkpoint or repeated with
  the same seed, before any evaluation of it was read. A continued run is valid if its record says so (`continued_from`) and every round appears exactly once. The printout lists such runs; no label depends on it.
- A ValueError from `band_reward.py`, a stop of the trainer's check because the logged numbers really miss the tolerances, or a stop by the trainer's own guards: the run is not repeated and its arm gets no label.
- An item that was repeated under the name ITEM_rN (N at least 2) is used only through the mapping file given to the extractor: one line per item, this form only, and not if the plain item is itself PASS. It is printed.

**One run of the analysis.** The single run is used when the labels have been computed and written. Then `RD1_ANALYSIS_DONE.json`, with the input hashes, is left in the folder of the tables, and the analysis refuses
if that file exists, whatever the output name. A stop or crash before that prints no label and does not use up the run.

Also deviations, to be reported: another card type, a repeated run, any change of a file in `SHA256SUMS`, a second run of the analysis. The marker cannot prevent this: whoever extracts again into another folder can analyse again, and that is a second run of the analysis too. Results are reported whatever they are.

## Appendix: reading the gains
Let r1, r2 be two rewards with within-prompt pool sd s1, s2. Assume (i) rewards are standardised within the group, so training on r_i sees r_i/s_i; (ii) the drift is first order in the step;
(iii) the step k is the same for every run. The change of the mean of a reward r_j after training on r_i is then
    gain(j | i) = k G(r_i, r_j) / s_i,      N_ij = gain(j | i) / s_j = k G_ij / (s_i s_j),
where G is the symmetric form that maps a reward to the response of the model (G = covariance for SEL). Hence:
1. Own gains: N_ii = k G_ii / s_i^2. For SEL G_ii = s_i^2 and N_ii = k for every arm, so the ratio of A to B is 1. Any ratio other than 1 means that G is not a multiple of the covariance, or that (ii) or
   (iii) fails. Exact selection of the pool instead of first order gives 1.12, 1.21, 1.25, 1.23 at strengths .5, 1, 2, 3.
2. For PATH, G = a_d Cov(a, .) on the band part and a_h Cov(e, .) on the rest, which does not fix a symmetric G_ae; G_ae = a_h Cov(a, e) is used here (with a_d instead,
   the cross gain would be -.37 and not -.15). N_AA = k a_d and N_BB = k a_h, ratio a_d/a_h. SHELF: G_aa = k1 beta'P S beta + k2 beta'(1-P) S beta, G_ae the same with h; G_ee is not fixed by the picture and is set by the gain of e in the M3 runs.
   MECH: G_aa = 1.87 s_M Cov(a, a) (a step chosen from the M3 drift), N_AA = 1.19, and the other entries follow from the gains of the M3 runs.
3. Reciprocity: N_AB = N_BA because G is symmetric. Additivity: gain(j | M3) = (s_A/s_M) gain(j | A) + (s_B/s_M) gain(j | B), weights .47 and .97.
4. Standardisation by 4 clips replaces s by the sd of the group. In the pool this multiplies own gains by .781 (a), .769 (e) and .770 (M3), so it cancels in the ratio to 2 %.
5. Resampling the 50 pool prompts moves s_A/s_B by 3.5 %.
Post hoc illustration only: step equivalents from earlier analyses of the M3 runs are 3.6 to 4.6 for the band part and 1.4 to 1.6 for the rest, a ratio of 2.3 to 3.2.
