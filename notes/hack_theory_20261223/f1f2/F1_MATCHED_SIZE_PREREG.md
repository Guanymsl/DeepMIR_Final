# F1: does the direction of the update matter once its size is matched? (preregistration)

Draft of 2026-12-26, written before any clip of this experiment exists. Inference only: no training, no new adapter.

## Status of this experiment
This is a **new follow-up**, designed after the shuffled-reward control (`SHUFFLE_CONTROL_PREREG.md`) was read. That control
is closed: its label (REWARD) and its rule "no further seeds, updates, shuffling modes or metrics" stay as they are, and
nothing here may be used to change or restate its label. F1 has its own questions and its own labels.

## Question
In the control, the informative runs moved the adapter further than the shuffled runs. The adapter displacement is
D = scale x ||BA||_F over all LoRA pairs.

| Seed | D informative | D shuffled | ratio q_s |
|---|---|---|---|
| 42 | 1.3864 | 1.0294 | 0.7425 |
| 43 | 1.8126 | 0.9287 | 0.5123 |
| 44 | 1.4243 | 1.2429 | 0.8726 |

So "the reward points somewhere harmful" and "larger updates harm more" are both still possible. F1 rescales the finished
adapters so that both kinds have the same D, once at the smaller and once at the larger size.

## Known before this was written
D100, FAD (Base 6.766): informative 8.506 / 9.372 / 7.671, shuffled 6.216 / 6.692 / 6.087. Spectral centroid in Hz
(Base 1752): informative 1181 / 1073 / 1112, shuffled 1802 / 1745 / 1745. Dose lines (scales 0.125 to 1) of three other
adapters have also been read. No rescaled version of the six adapters below has been generated.

**A known offset.** The shuffled runs already lie below Base in FAD: -0.55 [-0.88, -0.23], -0.07 [-0.16, -0.00], -0.68 [-1.32, -0.10]. A
rescaled informative adapter that did nothing at all would therefore still have a higher FAD than the shuffled run in every seed
(S = +0.55 / +0.07 / +0.68). So S alone cannot show that the informative update raises FAD; the contrast V below tests that.

## Design
Panel D100 (100 development prompts, one clip each, k = 0), 50 steps, CFG 1, raw weights at update 125, one card type (the
RTX 5070 Ti that trained and evaluated all six adapters). Never test100.

One evaluation item per checkpoint, three arms each: Base, full (scale 1), rescaled.

| Checkpoint | Rescaled by | D after rescaling is that of |
|---|---|---|
| `P2_RSF_base_s42 / s43 / s44` | 0.742 / 0.512 / 0.873 | the shuffled run of the same seed |
| `SHUF_NFT_s42 / s43 / s44` | 1.347 / 1.952 / 1.146 | the informative run of the same seed |

The scale multiplies the LoRA branch. 6 x 3 x 100 = 1800 clips, about one hour. The scales are fixed; none is added after a
result is read. Items `F1_INF_s42 / s43 / s44` and `F1_SHUF_s42 / s43 / s44` (type `w33_eval`), arms `base`, `full`, `matched`; conditions of
`matched`: `scale0742 / scale0512 / scale0873` and `scale1_347 / scale1_952 / scale1_146`. The evaluator's own check that a larger scale lies further
from Base is recorded and does not stop an item (`limit: false` in all six), except when two clips are the
same file; in it `against` is the arm with the larger scale (`full` for the
informative items; `matched`, with `arm: full`, for the shuffled ones). Code used: `ext/w33.py`, `ext/run_ext.py`; the deployment note records their
sha256.

**Checks before any label.**
- C1: all six items PASS, and every clip names the adapter state (sha256) that the accepted training run evaluated and the scale of the
  table.
- C2: D after rescaling is within 1 % of its target, recomputed from the adapter and the applied scale. The adapter file must have the
  sha256 of C1.
- C3: the Base arms of the six items agree: for every prompt, the centroid differs from that of the first item by at most 1 %, or is
  missing in both.
- C4: each regenerated full arm reproduces its accepted evaluation: |mean centroid difference| <= 1 % of the mean and |FAD
  difference| <= 0.10.
If C1 fails for any item, nothing is computed and both labels are UNRESOLVED. If C2 fails for any adapter, the contrasts are given as numbers
only: no verdict, no seed word, both labels UNRESOLVED. If C3 or C4 fails, or the accepted evaluation needed for C4 cannot be read, the labels
are still computed, from arms of these six items only, and the failure is stated next to them.

**Clips without a value.** A clip without a finite value in any per-clip metric (in practice a silent clip, which the generator keeps but which
has no spectral centroid) loses its prompt in every per-clip metric in **all** arms, so the pairing stays intact; the counts per arm are
reported. FAD always uses all 100 clips. If more than 10 prompts
would be left out, the centroid label is UNRESOLVED and no per-clip metric is reported; the FAD label stands. With no such clip the numbers
are those of the plain paired analysis.

## Contrasts
For seed s, with inf and shuf the two adapters and q_s the ratio above:
- **S_s** = X(inf x q_s) - X(shuf): both at the smaller size;
- **L_s** = X(inf) - X(shuf x 1/q_s): both at the larger size;
- **U_s** = X(shuf x 1/q_s) - X(Base): what the shuffled direction does at the informative size;
- **V_s** = X(inf x q_s) - X(Base): what the informative direction does at the shuffled size.
X is FAD (primary) or the mean spectral centroid (secondary).

**Interval.** Paired prompt bootstrap, 4000 draws (the first 1000 for FAD), generator seed 42, the same draws for every arm
and seed: the settings of the control. For each contrast the script gives every seed's interval and the interval of the
three-seed mean over the same draws (seeds held fixed).

**Supported** = the expected sign in all three seeds, and the 95 % interval of the three-seed mean excludes 0.
Expected signs: positive for FAD and negative for the centroid, in all four contrasts.
**Reversed** = the opposite sign in all three seeds, and the interval of the mean excludes 0.

Every supported or reversed contrast also gets `SEED_ROBUST` or `NOT_SEED_ROBUST`, by whether the interval that includes seed variance
excludes 0: mean +- sqrt((1.96 SE_prompt)^2 + (4.303 sd_seed / sqrt 3)^2), where SE_prompt is the bootstrap standard
deviation of the three-seed mean. The report must print this word with the label. A label counts as
SEED_ROBUST only if every contrast it rests on is (S and L for DIRECTION). A clause that rests on V or U follows the seed word of V or U.

**What the two words mean.** "Supported" holds the seeds fixed: it is a statement about these six adapters. Simulated without any effect
(6000 worlds, Gaussian clip values, `test_f12.py`), the rule gives a supported or reversed contrast in 4.4 % of worlds and at least one of S
and L in 8.5 %; DIRECTION needs both. If training runs also differ among themselves, with a standard deviation of 1.4 times the prompt
standard error **of one run**, the rate is 15.7 % (28.7 % for at least one of S and L) for a statement about new runs, against 2.0 % (4.0 %)
when SEED_ROBUST is also required. (1.4 fits the FAD of informative minus Base in the finished control: its three seeds scatter by 1.72
prompt standard errors, and 1.72^2 = 1 + 1.4^2. The same ratio is 1.08 for the FAD of informative minus shuffled, 0.5 to 2.3 for the
centroid contrasts and 3 to 4.8 for M3, so three seeds do not pin it down, and for M3 the rate is higher.) **So without SEED_ROBUST every
sentence about the result must say "in these three pairs of runs".**

## Labels (one for FAD, one for the centroid)
| S | L | Label |
|---|---|---|
| supported | supported | **DIRECTION**: at equal adapter displacement the informative adapter has the higher FAD (the lower centroid) |
| supported | not | **DIRECTION_SMALL_ONLY** |
| not | supported | **DIRECTION_LARGE_ONLY** |
| not | not | **NOT_SEPARATED** |
| either one reversed | | **CONFLICT**: both values are reported, no claim |

U is reported separately as `SIZE_EFFECT_SUPPORTED`, `SIZE_EFFECT_REVERSED` or `SIZE_EFFECT_NOT_SUPPORTED`, and V as SUPPORTED, REVERSED or
NOT_SUPPORTED (`informative_small`). DIRECTION together with a supported U means that both contrasts are supported, not that the effect has
been divided between them. "Not supported" never means "no effect".

FAD is the primary outcome. The centroid label is secondary and is always reported as such, whatever it shows.

## Descriptive only, no label
- M3, CLAP, KL-PaSST and high-frequency ratio for S, L, U and V; the mean of every metric in every arm.
- **Output displacement** O: the mean over clips of the root-mean-square distance between the VGGish frames of an arm and those
  of Base for the same prompt and noise. Equal D does not imply equal O. The table gives O for every arm, the ratio at the larger size,
  O(shuf x 1/q) / O(inf), and at the smaller size, O(shuf) / O(inf x q). If the first ratio is below 0.9 in some seeds, the report names
  them: "in seed(s) ..., at the same weight displacement, the informative update also changes the audio more".

## Allowed wording
In the known results the shuffled runs lie below Base in FAD. An informative adapter that did nothing at all would therefore already give a
positive S, so S alone does not show that following M3 raises FAD above Base. The sentences follow from that:
- DIRECTION: "with the adapter displacement matched, the updates that follow M3 give a higher FAD than updates of the same size from
  shuffled scores". Only if V is also supported: "... and at the smaller size they still raise FAD above Base".
- DIRECTION_SMALL_ONLY / DIRECTION_LARGE_ONLY: the same first sentence with "at the smaller (larger) size", plus "at the other size this was
  not shown".
- With DIRECTION and DIRECTION_SMALL_ONLY, V is printed next to S. V supported: add "part of the difference at the smaller size is there because
  the shuffled runs lie below Base", if they do in this evaluation. V not supported or reversed: add "the difference at the smaller size may come
  entirely from the shuffled runs lying below Base".
- SIZE_EFFECT_REVERSED: only "the enlarged shuffled update lies below Base in FAD, as the unscaled one already does". SIZE_EFFECT_SUPPORTED: only
  "the enlarged shuffled update lies above Base in FAD". SIZE_EFFECT_NOT_SUPPORTED: no sentence.
- Centroid: always called secondary. The first sentences are the same with "a lower spectral centroid" in place of "a higher FAD"; if V is
  supported, "... and at the smaller size they still lower the centroid below that of Base", otherwise "against Base this was not shown at the
  smaller size". The two sentences about the offset are not used: the shuffled runs differ from Base by +50 / -8 / -7 Hz, with mixed signs, so
  an informative adapter that did nothing could not make S supported. For U: "the
  enlarged shuffled update lies below (above) Base in spectral centroid", only if U is supported (reversed).
- Never: "size does not matter", or any statement about test100, DDPO, other recipes, other reward models or human preference.
- NOT_SEPARATED: "matching the size did not settle whether direction or size is responsible".

## Limits fixed now
- A rescaled adapter is not a model that training would have reached. The shuffled adapter at a scale above 1 extrapolates.
- Matching uses one norm of the weights. Another norm could give other scales.
- Three seeds, 100 development prompts, and adapters whose unscaled results were known.
- The error rates above are for Gaussian means and independent contrasts; the real contrasts share arms.
- A technical failure (killed job, machine or disk error) may be repeated with the same settings. Nothing else is added or repeated.
- If the script refuses its input (for example because a recomputed FAD differs from the accepted one), no label is written and the outcome is
  UNRESOLVED, with the reason. The analysis may be repeated only after a technical cause, unrelated to the values, is found and named.

## Code
`f1_matched_size.py` with `f12_common.py`; the decision rules are pure functions, tested in `test_f12.py`. FAD and its bootstrap reuse the
code of the shuffled-reward control, which refuses a FAD that differs from the accepted one; the draws are the same as there. The label is
written to the output file before the descriptive part runs. Output: `labels` and `contrasts` per metric.
