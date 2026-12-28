# Correcting the M3 reward for brightness, tested on the Base pool (2026-12-26, exploratory)

Script `calib/calib_pool.py`, output `calib/calib_pool.json`. Inputs: 1600 finished Base clips (50 prompts x 32), no new audio, no
training. The rules in the script header were fixed before the first run. There is no pass/fail verdict. Not independently verified.

**Question.** M3 prefers the darker clip of the same prompt. Can that be subtracted before training without losing the M3 gain?

**Correction.** corrected reward = M3 - b x centroid, both within prompt, in within-prompt SD. b = -0.238 (mean of five folds); each
prompt is tested with a b estimated on the other 40 prompts.

**Test.** Pick the best of n clips by the reward and compare it with the mean of all 32 clips of that prompt.
Brackets are 95 % bootstrap intervals over prompts.

| reward | centroid, best of 4 (Hz) | M3 gain kept, best of 4 | centroid, best of 32 (Hz) | M3 gain kept, best of 32 |
|---|---|---|---|---|
| M3 | -269 [-341, -190] | 1 | -489 [-669, -306] | 1 |
| mean(M3, Audiobox), R1 | -138 [-207, -69] | 0.890 [0.876, 0.904] | -300 [-540, -31] | 0.978 [0.961, 0.991] |
| min(M3, Audiobox), R2 | -151 [-221, -79] | 0.889 [0.859, 0.916] | -309 [-554, -40] | 0.919 [0.871, 0.961] |
| M3 - centroid | +12 [-69, +95] | 0.966 [0.958, 0.974] | +233 [-94, +583] | 0.957 [0.926, 0.981] |
| M3 - 2 x centroid | +332 [+224, +438] | 0.859 [0.830, 0.887] | +854 [+452, +1292] | 0.838 [0.750, 0.909] |
| M3 - centroid - rolloff | +12 [-73, +101] | 0.965 [0.955, 0.974] | +184 [-144, +536] | 0.962 [0.933, 0.984] |

**What this shows.**
1. With four clips per prompt, as in one training round, the corrected reward shows no measurable darkening and keeps about 97 % of
   the M3 gain. Most of what M3 rewards in this pool is therefore not brightness.
2. Mixing in Audiobox roughly halves the darkening at best of 4. It gains more CE and PQ (0.76 / 0.68 SD against 0.54 / 0.43 SD).
3. With strong selection (best of 32) the corrected reward leans to the bright side; the interval includes zero. The correction is
   linear and the relation is not, so a correction fitted on average clips need not hold for extreme ones.

**What this does not show.**
- Nothing here was trained. Selection inside the Base pool cannot leave the Base distribution; training can. The edit test
  (`RESULTS_EDIT_RESPONSE.md`) already shows M3 paying for a 6 kHz low-pass that the pool does not contain.
- Only the features that are subtracted are protected. Other drifts of M3 (CE, CU, PQ up) stay as they were.
- M3 gain is not human preference. If listeners like the darker clips, the correction removes something wanted.

**Next (GPU, after the course).** Train M3 - centroid with the mild recipe, three seeds, next to the finished M3 runs, with rules
written first. Prediction from the proportional rule (kappa 0.328): centroid drift about 0 Hz against about -89 Hz for M3.
