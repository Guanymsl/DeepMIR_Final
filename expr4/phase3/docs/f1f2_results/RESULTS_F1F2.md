# F1 and F2: results

Read once on 2026-12-31 (F1 and F2 started 21:03:18Z, both finished by 21:04:17Z), with the scripts frozen in `../f1f2/` before any clip of
these experiments existed. The labels, the numbers and the sentences under "What the rules allow to be said" come from `f1.json`, `f2.json`
and the rules. Paragraphs marked *after the fact* were written after the numbers were seen and change no label. Intervals are 95 % paired prompt bootstraps of the three-seed mean, seeds held fixed; "with seeds" is
the interval that includes the variance between training runs. Panel D100, never test100.

## F1: update direction at matched adapter displacement

**FAD (primary): DIRECTION, SEED_ROBUST. Centroid (secondary): DIRECTION, SEED_ROBUST.**

| Contrast | FAD, mean | with seeds | seeds 42 / 43 / 44 | verdict |
|---|---|---|---|---|
| S, both at the smaller size | +1.31 [+0.57, +1.89] | [+0.31, +2.30] | +1.63 / +1.03 / +1.26 | supported, seed-robust |
| L, both at the larger size | +2.26 [+1.25, +3.05] | [+0.30, +4.22] | +2.37 / +2.90 / +1.51 | supported, seed-robust |
| V, informative at the smaller size, minus Base | +0.87 [+0.10, +1.52] | [-0.07, +1.81] | +1.08 / +0.96 / +0.58 | supported, **not** seed-robust |
| U, shuffled at the larger size, minus Base | -0.51 [-0.80, -0.23] | [-1.06, +0.04] | -0.63 / -0.29 / -0.61 | reversed, **not** seed-robust |

| Contrast | Centroid in Hz, mean | with seeds | seeds 42 / 43 / 44 | verdict |
|---|---|---|---|---|
| S | -486 [-568, -416] | [-706, -265] | -485 / -402 / -569 | supported, seed-robust |
| L | -647 [-752, -555] | [-746, -548] | -647 / -650 / -644 | supported, seed-robust |
| V | -474 [-571, -396] | [-713, -235] | -435 / -410 / -577 | supported, seed-robust |
| U | +16 [-12, +44] | [-120, +153] | +76 / -30 / +3 | not supported |

What the rules allow to be said:
- With the adapter displacement matched, the updates that follow M3 give a higher FAD than updates of the same size from shuffled scores.
- In these three pairs of runs, at the smaller size they still raise FAD above Base, and part of the difference at the smaller size is
  there because the shuffled runs lie below Base.
- In these three pairs of runs, the enlarged shuffled update lies below Base in FAD, as the unscaled one already does.
- Secondary: with the adapter displacement matched, the updates that follow M3 give a lower spectral centroid than updates of the same size
  from shuffled scores, and at the smaller size they still lower the centroid below that of Base.
- In seeds 42 and 43, at the same weight displacement, the informative update also changes the audio more (output ratio shuffled to
  informative at the larger size: 0.59 / 0.26 / 1.02).

Not claimed: that size does not matter, or anything about the test prompts, DDPO, other recipes, other reward models or human preference.
Matching used one norm of the weights. A rescaled adapter is not a model that training would have reached, and the shuffled adapters at a
scale above 1 (1.35 / 1.95 / 1.15) extrapolate. The results of the unscaled adapters were known when the rules were written. The error rates
stated in the rules assume Gaussian means and independent contrasts, while the real contrasts share arms. The label of the closed shuffled-reward control (REWARD) is not changed.

Checks C1 to C4 passed. The regenerated Base and full arms gave the accepted centroid and FAD exactly; no prompt was left out.

## F2: the same recipe trained on minus M3

**BRIGHTENS, NOT_SEED_ROBUST.** Manipulation check: supported, not seed-robust.

| -M3 run minus Base | mean | with seeds | seed 42 | seed 43 | seed 44 |
|---|---|---|---|---|---|
| Centroid in Hz (primary) | +929 [+837, +1026] | [-1004, +2862] | +555 | +410 | +1823 |
| M3 (manipulation check) | -1.52 [-1.64, -1.40] | [-5.10, +2.06] | -0.52 | -3.17 | -0.87 |
| FAD | +6.06 [+5.04, +6.98] | [-16.65, +28.76] | +0.35 | **+16.59** | +1.23 |
| CLAP | -0.090 [-0.109, -0.071] | [-0.345, +0.165] | -0.017 | **-0.207** | -0.046 |
| KL-PaSST | +1.26 [+1.12, +1.40] | [-2.98, +5.49] | +0.22 | **+3.22** | +0.33 |

What the rules allow to be said:
- In these three runs, training against M3 with the same recipe raises the spectral centroid, so the darkening follows the sign of the
  reward. FAD, CLAP and M3 of the same runs are in the table, because a damaged model can give the same two signs.
- In these three runs, the two signs separate (odd part of the centroid -780 Hz [-850, -712], with seeds [-1754, +195]); this was nearly
  decided by the known +M3 runs.
- The even part of M3 is not supported as positive: -0.38 [-0.47, -0.30], seeds +0.06 / -1.08 / -0.14. No sentence follows.

The label says in which direction the spectrum moves, not that the audio is still music.

**Seed 43 collapsed** (*after the fact*, from the per-clip table). In 92 of its 100 clips RMS, bandwidth and centroid are nearly the
same whatever the prompt: RMS 0.55 to 0.59 (the loudest Base clip has 0.24), a 30 dB bandwidth of 23.4 Hz (Base: at least 539 Hz), centroid 2152 Hz with a
standard deviation of 41 Hz between clips, mean CLAP 0.004. CLAP and M3 still differ between these clips (-0.24 to
+0.24 and -5.5 to -3.1). By the definition of the bandwidth, the strongest component lies at or below 23.4 Hz and everything above it is more
than 30 dB weaker in average power. The centroid weighs magnitudes instead of power and can therefore still be near 2 kHz (rolloff85 6.3 to
7.6 kHz). Loudness in LUFS falls by 17 LU although RMS rises, so the clips are not simply quiet. This is read from the tables; nobody has listened to them. The run passed the
trainer's own checks.
- The centroid rise of this seed (+410 Hz) comes from these clips: +452 Hz on average in the 92, -72 Hz in the other 8. **So seed 43 is no
  evidence that training against M3 brightens intact audio.** The audio of seeds 42 and 44 has not been shown to be
  intact either, and the rules give no label for a subset of the seeds.
- No rule allows leaving the seed or the clips out. They stay in every number above, and the label stands as the rules define it.
- One prompt (`x_dev_024`) collapsed in the same way in seeds 42 and 44. Without it their centroid changes are +556 and +1837 Hz instead of
  +555 and +1823 Hz. No clip of Base, of the +M3 runs or of F1 looks like this. Seed 42 has a second odd clip
  (`x_dev_020`: bandwidth 234 Hz, RMS 0.021, both below every Base clip); without both, its change is +550 Hz. Quieter than every Base clip,
  but not narrower, are also `x_dev_099` in seed 42, `x_dev_073` in seed 43, and `x_dev_002` and `x_dev_057` in seed 44.

**Seeds 42 and 44** (*after the fact*). Seed 42 (+555 Hz) does not separate from Base in FAD (+0.35 [-0.20, +1.17]) or CLAP
(-0.017 [-0.037, +0.002]), but KL-PaSST is worse (+0.22 [+0.08, +0.38]). Seed 44, with the largest rise (+1823 Hz), is worse than Base in all
three: FAD +1.23 [+0.39, +2.22], CLAP -0.046 [-0.069, -0.024], KL-PaSST +0.33 [+0.17, +0.49].

Descriptive: the even parts of five features, that is, the change common to both signs of the reward.

| Even part | mean | with seeds |
|---|---|---|
| M3 | -0.38 [-0.47, -0.30] | [-1.90, +1.13] |
| CE | -0.61 [-0.72, -0.48] | [-2.51, +1.30] |
| CU | -0.50 [-0.60, -0.39] | [-2.23, +1.24] |
| PC | -0.35 [-0.48, -0.22] | [-1.28, +0.59] |
| PQ | -0.50 [-0.60, -0.38] | [-2.41, +1.42] |

In these three runs all five means are negative, and their intervals with seeds held fixed exclude 0; with seed variance all five include 0.
*After the fact:* seed 43 makes up 75 to 94 % of each sum. This neither shows a sign-independent rise of these features nor excludes one.

Displacement ratio D(-M3) / D(+M3): 0.99 / 1.24 / 1.10.

The three contrasts share one Base arm; with that, the simulated rate without any effect is 5.2 % instead of 4.4 %.

Nothing here is a statement about sound quality, human preference, the test prompts, DDPO or other reward models.

## Record
- Items: `F1_INF_s42/43/44`, `F1_SHUF_s42/43/44`, `FLIP_NFT_s42/43/44`, all PASS at the first attempt, 2026-12-31 12:40 to 15:17Z, RTX 5070 Ti.
  Code bundle: `ext/reward_sign.py` `a9125ac7`, `ext/train_variant.py` `15b5c9b8`, `ext/run_ext.py` `9e8554c4`, `ext/w33.py` `aa0d2d71`
  (first 8 digits of the sha256).
- Each frozen script ran once on real data, exit code 0, nothing refused. Two things came before: a first job that stopped at an import error
  before any output, and a test of the input path that recomputed the FAD of three arms published earlier. `f1.json` `06c2758e`, `f2.json` `ede3524f`.
- **A failed check of ours.** Before the analyses, an extra check (not part of the rules) compared the adapter state recorded by each F1 item
  with file times factor. Its first version printed DIFFERENT for all six items (`extra_looks_v1.txt`): it compared bare tensor hashes with
  fields that hold `lora:<hash>` and the hash of the file, so it could never agree. Version 2 compares in the recorded form and must reject
  three wrong states (factor applied twice, factor + 0.001, unscaled); it agrees for all six (`extra_looks_v2.txt`). No score had been read and
  no analysis started at that time. For the three FLIP runs the check passed both times: round 1 gives the same raw scores as the +M3 run,
  and the advantages of all 125 rounds are those of minus the score.
- The Audiobox table (`audiobox_f2.csv`, 700 clips, made by `audiobox_f2.py` in two halves, joined by `audiobox_merge.py`) was complete before F2 started; it feeds descriptive rows only.
- An independent check recomputed the per-clip contrasts, their intervals and the FAD point values from the raw tables without the frozen
  scripts (largest relative difference 2e-12) and derived the labels again; all agree. It could not recompute the FAD bootstrap, the output
  distances, the displacements or the contrasts in LUFS, crest factor and fade, whose columns are not in the per-clip tables. In a first draft
  of this page it found nine errors: four of rounding, one missing phrase, the size of the collapse in seed 43, the collapsed clip in seeds 42
  and 44, a one-sided text on those two seeds, and the even parts without intervals. A second look found three sentences that said too much.
  All are corrected here.
- After publication, a separate checker of the session that wrote the rules compared the page with the rules, both JSON files, the printouts and
  the per-clip tables. It found no wrong number or label and nothing against the rules. It suggested four changes of wording and two more
  limits, which this version contains. It did not check the audio, the bootstraps or this Record section.
