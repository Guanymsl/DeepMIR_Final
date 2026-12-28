# F2: the same recipe trained on -M3 (preregistration)

Draft of 2026-12-26, written before any run of this experiment exists.

## Question
If the darkening of the NFT runs comes from the direction in which M3 scores clips, then training against M3 should brighten the
audio. If it comes from the recipe whatever the reward says, training on -M3 should darken it too. The shuffled control removed
the information from the reward; this experiment keeps the information and reverses its sign.

## Why the comparison is clean
The recipe turns the four rewards of a round into advantages A (group z-score), then into weights
r = clamp(0.5 + clip(A, -5, 5) / 10, 0, 1). For a clip x0, noised to x_t = (1 - t) x0 + t e, it minimises

    (5 / beta) [ r e+ / sg(d+) + (1 - r) e- / sg(d-) ] + 1e-4 mean |v - v_ref|^2,

    v+- = v_old +- beta (v - v_old),   e+- = mean |x_t - t v+- - x0|^2,   d+- = mean |x_t - t v+- - x0|_1  (per clip),

where sg stops the gradient and beta = 1. With four clips |A| <= sqrt 3, so no clip or clamp is active, and replacing M3 by -M3 gives
exactly A -> -A and r -> 1 - r. In the reward term this is the same as exchanging v+ and v-, that is reflecting v about v_old.
At v = v_old both denominators are equal and the gradient of the reward term is proportional to (2r - 1). In round 1, v = v_old =
v_ref and LoRA B is 0, so the reference term and the weight decay of B have no gradient: for the same clips the whole step of B is
reversed. Later the reference term and weight decay do not change sign, and the clips come from different models, so the reversal
is then a property of the rule, not of each update.

Hence, for a feature mean X with d+ = X(+M3 run) - X(Base) and d- = X(-M3 run) - X(Base):
- **odd** part (d+ - d-) / 2: the part that follows the sign of the reward;
- **even** part (d+ + d-) / 2: the part common to both signs. It contains everything the recipe does regardless of sign, and
  also second-order effects of the reward. It is not a clean estimate of "generic training".

This split is used for means of per-clip features only. **It is not used for FAD**: FAD is a distance from a reference set and can rise
in both directions, so an even part in FAD would say nothing about its cause.

## Design
| | +M3 (finished) | -M3 (new) |
|---|---|---|
| Items | `P2_RSF_base_s42 / s43 / s44` | `FLIP_NFT_s42 / s43 / s44` |
| Score used for clip k | M3 | -M3 |
| Everything else | formal NFT recipe, 125 updates, 500 clips | the same |

LoRA initialisation, prompts, rollout seeds, timesteps and training noise are those of the +M3 run with the same seed, so round 1
generates the same clips up to GPU nondeterminism. Same card type as the +M3 runs. Opt-in override `reward_sign: {mode: negate}`,
allowed beside `seed` and `rounds` only. Every raw M3 column, monitoring and validation keep the true score; the score
actually used is logged in its own column, and verification re-derives it and the advantages for every round. About 27 minutes per run.
There is no separate short test run. Code used: `ext/reward_sign.py`, `ext/train_variant.py`, `ext/run_ext.py`; the deployment note records their
sha256. The analysis checks again that each run's config negates the reward and has its seed, and that all 125 log rows used minus the score.

Evaluation: D100, 50 steps, CFG 1, raw weights at update 125, same-card Base `P2_WS2_recover_X01b`. Never test100.

## Known before this was written
+M3 against Base on D100: M3 +0.645 / +1.018 / +0.595; centroid -572 / -680 / -640 Hz; FAD +1.74 / +2.61 / +0.91 (mean +1.75, with seed
variance [-0.58, +4.08], so the FAD rise of these runs is itself not seed-robust). Shuffled scores against
Base: centroid +50 / -8 / -7 Hz. In 1600 Base clips the within-prompt correlation of M3 with the centroid is -0.24. In a milder recipe,
training on a reward with a positive correlation to the centroid brightened the audio (+127 Hz [+16, +238]), but the pre-registered
condition that this reward itself rises more than under M3 was **not** met (+0.145 [-0.107, +0.398]). The expected answer is BRIGHTENS; the
experiment can fail to show it.

**The first secondary test is nearly decided by these numbers.** The odd part is (d+ - d-) / 2, and d+ is known: if -M3 changed nothing
(d- = 0) the odd part would already be about -315 Hz and negative in every seed. It can fail only if -M3 darkens at least about as much as +M3.
It is kept as a consistency statement and adds little evidence of its own.

## Analysis
Intervals: paired prompt bootstrap, 4000 draws (the first 1000 for FAD), generator seed 42, the same draws for all arms and seeds.
**Supported** = the stated sign in all three seeds, and the 95 % interval of the three-seed mean (seeds held fixed) excludes 0. Every
supported or reversed result also gets `SEED_ROBUST` or `NOT_SEED_ROBUST`: does mean +- sqrt((1.96 SE_prompt)^2 + (4.303 sd_seed / sqrt 3)^2) exclude 0?

**Clips without a value.** A clip without a finite value in any per-clip metric (in practice a silent clip, which the generator keeps but which
has no spectral centroid) loses its prompt in every per-clip metric in **all** arms, so the pairing stays intact; the counts per arm are
reported. FAD always uses all 100 clips. If more than 10 prompts
would be left out, the label is UNRESOLVED. With no such clip the numbers are those of the plain paired analysis.

**Manipulation check.** M3(-M3 run) - M3(Base) must be supported as negative. Otherwise the label is NO_MANIPULATION and nothing is
concluded about direction.

**Primary: d- for the spectral centroid.**
| d-(centroid) | Label |
|---|---|
| supported as positive | **BRIGHTENS**: the spectral drift follows the sign of the reward |
| supported as negative | **DARKENS_ANYWAY**: the recipe darkens for both signs; this contradicts the reward account |
| neither | **UNRESOLVED** |

**Secondary, in this order, only after the manipulation check; the second is tested only if the first is supported.**
1. The odd part of the centroid is negative: the two signs separate, whatever -M3 does against Base. (|odd| > |even| is not a separate
   test: it holds exactly when d+ and d- have opposite signs, which is what BRIGHTENS already says.)
2. The even part of M3 is positive: the M3 gain from +M3 is larger than the loss from -M3.

**What the two words mean.** "Supported" holds the seeds fixed: it is a statement about these three runs. Simulated without any effect (6000
worlds, Gaussian clip values, `test_f12.py`), the rule gives a supported or reversed contrast in 4.4 % of worlds. If training runs also
differ among themselves, with a standard deviation of 1.4 times the prompt standard error **of one run**, the rate is 15.7 % for a statement
about new runs, against 2.0 % when SEED_ROBUST is also required. (1.4 fits the FAD of informative minus Base in the finished control: its
three seeds scatter by 1.72 prompt standard errors, and 1.72^2 = 1 + 1.4^2. The same ratio is 1.08 for the FAD of informative minus
shuffled, 0.5 to 2.3 for the centroid contrasts and 3 to 4.8 for M3, so three seeds do not pin it down, and for M3 the rate is higher.) **So
without SEED_ROBUST every sentence about the result must say "in these three runs".**

**Descriptive, no label.** FAD, CLAP, KL-PaSST, high-frequency ratio, loudness, crest factor and the level of the last 5 s for the -M3 run
against Base and against the +M3 run, and, except for FAD, their odd and even parts; the mean of every metric in every arm;
D = scale x ||BA||_F for every run and D(-M3) / D(+M3); the odd and even parts of the four Audiobox axes, scored on the CPU from the stored
clips. The label is written before this part runs; if a piece of it fails, the reason is stored and the label stays.

**Second reading of an earlier observation (descriptive).** In five other training arms of the milder recipe the features M3, CE, CU, PC and
PQ rose for every reward. A first-order account (drift proportional to the correlation between feature and reward) explains most of this common
drift, but perhaps not all: 92.5 % of its sum of squares with raw weights, 87.7 % with EMA weights. If there is also a sign-independent
part, the same five features should have a positive even part here. The table prints the five even parts and their intervals. A positive one is
compatible with such a part but does not show it: it can also be a second-order effect of the reward, and recipe and panel differ. No label
follows, except that the even part of M3 is also secondary test 2.

## Allowed wording
- BRIGHTENS: "training against M3 with the same recipe raises the spectral centroid, so the darkening follows the sign of the reward".
- DARKENS_ANYWAY: this is reported in the main text, and the statement that M3's preference causes the darkening is withdrawn for
  this recipe.
- UNRESOLVED or NO_MANIPULATION: "this experiment did not decide".
- Odd part of the centroid supported: "the two signs separate", always with "this was nearly decided by the known +M3 runs". Even part of M3
  supported: "M3 gains more under +M3 than it loses under -M3". Neither changes the label or replaces a missing one.
- BRIGHTENS is always printed with FAD, CLAP and the change of M3 of the same runs, because a damaged model can give the same two signs (see
  the limits).
- Nothing about sound quality, human preference, test100, DDPO or other reward models follows from the label.

## Limits fixed now
- Three seeds, 125 updates, no other sign, scale, recipe or metric after a result is read.
- Lower M3 together with a higher centroid is not specific to a reversed preference: added noise or a broken model can do both. The label
  says in which direction the spectrum moves, not that the audio is still music.
- A run that the trainer's own checks reject (its status is not PASS, for example after divergence) is reported with its seed and reason and is
  not repeated; the label is then UNRESOLVED. A technical failure (killed job, machine or disk error) may be repeated with the same seed.
- If the script refuses its input (for example because a recomputed FAD differs from the accepted one), no label is written and the outcome is
  UNRESOLVED, with the reason. The analysis may be repeated only after a technical cause, unrelated to the values, is found and named.
- The three contrasts share one Base arm; with that, the simulated rate without any effect is 5.2 % instead of 4.4 %.
- The result covers one recipe, one model and one development panel.

## Code
`f2_sign_flip.py` with `f12_common.py`; the decision rules are pure functions, tested in `test_f12.py`. FAD and its bootstrap reuse the code
of the shuffled-reward control; the draws are the same as there. Output: `decision` and `contrasts` per metric.
