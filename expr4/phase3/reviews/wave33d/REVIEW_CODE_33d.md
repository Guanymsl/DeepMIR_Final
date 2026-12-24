CODE REVIEW: PASS 94355c64d1378ec44b001970314db8ce1ccb5c86

Item `W33_G1B_BASE` (G1b branching audit, untrained Base model, inference only). Independent review; the reviewer wrote none of
the code. Commit 94355c6 (tree 55bcdf95) is one commit on top of 2492dd5, on which the review started.

Result: no must-fix finding. Two should-fix points, neither in the code: one wrong sentence in the committed rules text, and a
built package that still holds the older commit. Line numbers refer to `expr4/ext/g1b.py` at 94355c6 unless another file is named.

## 1. Findings

**F1, should-fix (text only): `phase3/docs/W33_MECHANISM_PREREG.md:301` at 94355c6.** "The largest rounding on the 100-step grid is
0.003125" is wrong for this code. That number belongs to `torch.linspace(1, 0, 101)` in bfloat16, which the item does not use. No clip
is affected. A corrected sentence exists in the working copy, uncommitted. I checked it: it is right (section 3). It must be committed;
that later commit is not the one judged here.

**F2, should-fix (deployment, outside the commit): the built package in the wave folder is from 2492dd5.** Its `g1b.py` and item file
are identical to 2492dd5 and differ from 94355c6; the `TREE` file there also names 2492dd5. Scenario: this package is deployed, the
item makes the old layout (2 trunks, stochastic completions at all levels) and ends with PASS, because both layouts have 960 clips and
`design_matches_prereg` (line 530) compares only the total. Rebuild from the final commit, and check 38,400 network calls in
`checks.json` (the old layout gives 48,000).

**F3, note: a result file can exist although the item failed (lines 516-524).** `g1b_per_clip.csv` is written before the last check and
also after an earlier check failed; an old file stays when a later attempt stops at S1. All three cases were reproduced on 94355c6.
On 2492dd5 this contradicted section 9.3 ("writes no such file"). Section 9.3 at 94355c6 now says that only the file of an item with
state PASS may be read, so code and text agree. The protection now lies in the reader: the draft rules (v2.1) promise a wrapper that
refuses an item that is not PASS. I have not seen that wrapper.
The draft's sentence "the item writes the file only if all 960 clips were generated and scored" is slightly too strong for the same
reason.

**F4, note: a non-finite score fails by an exception, not by the named check (line 524).** NaN is stored as an empty cell, so
`float('')` raises before `all_scores_finite` is recorded. The runner turns every exception into state FAIL, so the outcome is right;
only the message is unclear ("could not convert string to float") and `checks.json` keeps its early content.

**F5, note: gaps in the tests.** Six mutations are not noticed by the tests (section 4). The guards themselves are right in the present code:
four were run directly, two (order of the stamp check, identical clips) were only read. The most useful addition is one test that a NaN score gives a failed item, because section 9.3
relies on it; next, `caption_sha256` in the manifest compared with the text of the prompt.

**F6, note: `v_first_maxdiff` is 0 without a comparison for most clips (line 460).** The first completion of a state writes the velocity
file and records 0.0. In the new layout 480 of the 576 states have a single completion. A real comparison exists only for the 192 `ode`
and second `sde` clips of the 96 states with stochastic completions. The value is recorded, not enforced.

**F7, notes carried over from 2492dd5 that still apply (none needs a change before the run)**
- S1 continues from kept states with its own slice of the time grid (`s1_loop`, line 170); it does not run `completion()` (line 134).
  That `completion()` uses the right slice is shown by the tests only (a mutation there is caught).
- `code_identity()` (line 227) hashes only `g1b.py`. A resume after a change in `gen.py` or the policy code would mix code versions.
  Same precedent as `w33.py`.
- `t_rounding_max` is recorded, not enforced.
- The design count is checked only after generation and scoring; `plan()` already fixes it.
- `check_stamp` (line 253) compares file names without folders. Two listed files with one name would shadow each other; the planned
  files have different names.
- The item file lists only `X00_devset` under `after`, although `X06_bonpool` is needed. It exists, and the item stops before any clip if
  it does not fit.
- `noised` uses t0 = 0.6 exactly, the `ode` grid starts at 0.6015625. Both texts state this.

**Closed since 2492dd5:** the draft analysis and its column map did not fit the item's columns, and at first not the new layout. The draft
files of 20:08 load a synthetic 960-row table made from `plan()` at 94355c6 with the item's own column names. If these files change
again before the stamp, repeat this check.

## 2. What was verified on which commit

### On 94355c6

- **The diff.** Four files. Comparing the parsed code of `g1b.py`: 45 top-level parts in both commits, only the module docstring and
  `plan()` differ. Sampler, noising, S1, stamp check, resume, scoring, `EXTRA` and `MERGED` are therefore unchanged. S2 and S3 are tests;
  their code is not in the diff.
- **Counts from the real item file.** 192 trunk + 576 `ode` + 192 `sde` = 960 clips; 9,600 + 17,280 + 11,520 = 38,400 network calls.
  `sde` only at 0.6 and trunks 0 and 1 (start step 40 of 100, 60 calls); `ode` start steps 10 / 20 / 30 of 50 (40 / 30 / 20 calls).
  960 different clip names. (S1 adds a few hundred calls that are not in the 38,400.)
- **States.** Every `sde` completion has the start-noise seed, the trunk and the text of an `ode` completion of the same prompt, trunk and
  level. The two `sde` completions of a state have different step seeds.
- **Seeds.** 192 trunk + 576 `ode` + 192 `sde` + 576 start-noise seeds = 1,536 values, all different. None is among the seeds of the
  existing pool manifest (1,600 rows) or among the pool formula's seeds for 100 prompts x 64 indices.
- **Bad settings.** A stochastic level without an `ode` clip, too many stochastic trunks and `ode_branches: 0` stop in `plan()`. A
  missing field stops with a KeyError. Both happen before a model is loaded.
- **Section 9 of the rules text** agrees with the code on the clip table, the call count, noising, the `sde` formula and start step, the
  `ode` steps, S1 to S3, the output columns and the FAIL rule. My own recursion gives the quoted numbers: 0.97325 and 1.01106 from
  t0 = 0.6, 0.93185 and 1.00493 from t0 = 0.8. The only wrong statement is F1.
- **Tests.** `tests/test_w33_g1b.py`: 11 passed. 20 mutations, see section 4.
- **Failure paths, run directly:** an exception inside a completion restores the original generator; a damaged WAV is made again with
  identical bytes; captions in the manifest are right; wrong call counts, a NaN score and a failed S1 each fail the item.

### On 2492dd5, in code that 94355c6 does not change

- **Mathematics.** Own derivation of the reverse SDE with g^2 = 2t / (1 - t): identical to the formula used. Own simulation with a Gaussian
  mixture and known velocity (400,000 samples, start at 0.8 / 0.6 / 0.4): mean, variance, third moment and quantiles of x_0 are
  reproduced (variance 1.304 to 1.308 against 1.314 at 100 steps). The noise-free last step, the noising, the signs and the step indices
  are right.
- **`ode` against the evaluation sampler.** The real sampling loop (read-only) is plain Euler for Base at guidance 1.0. The completion
  uses the same algorithm, number format, grid and conditioning. Base is not a turbo model, so no extra correction step is active.
  Text-to-music conditioning uses no random numbers. Start step 20 is the state at which the `high06` gate hands over.
- **S1 limit.** In the earlier check run on the same card type, two identical runs differed by exactly 0. Harmless nondeterminism is not
  expected to reach 1e-4. S1 fails for a wrong restart step (mutation caught on 94355c6).
- **Resume.** Seed, steps, checkpoint, trunk hash, caption hash, level, file hashes and the hash of `g1b.py` are compared; writing is atomic.
- **Stamp check** runs before any model is loaded and refuses missing, unlisted or changed files.
- **Memory.** Only the trunk latents stay in host memory; nothing on the card grows with the number of clips. Read from the code, not
  measured.
- **Other item types** are unchanged (two registration lines in `run_ext.py`).
- **Pool.** 48 prompts x 32 Base clips, guidance 1, 50 steps, one checkpoint hash, one caption hash per prompt, no silent clip.

## 3. The corrected rounding sentence (working copy, not part of 94355c6)

It is right. Measured with the functions of `g1b.py` on the CPU:

| Path | Largest error | Where |
|---|---|---|
| `sde`, exact time rounded to the nearest bfloat16 value | 0.001875 | steps 33 and 42; in the range used (from step 40): step 42, t = 0.58 |
| `ode`, whole 50-step grid computed in bfloat16 | 0.0028125 | step 19, t = 0.62 |
| the same, from t = 0.6 on | 0.001875 | step 21, t = 0.58 |
| the same, from t = 0.4 on | 0.00125 | step 36, t = 0.28 |

"Takes its step sizes from that grid" is right (`ode`, line 74); the `sde` step sizes are exact. "Recorded per clip" holds for the
completions; the cell is empty for trunks. An earlier run on the same card type also recorded 0.0028125 as the largest value. The
values from t = 0.6 and 0.4 on were measured on the CPU only; `t_rounding_max` of the `ode` clips will show them for the card.

## 4. Mutation tests

**94355c6: 20 mutations, 15 caught, 5 not.**
- Layout, all 10 caught: `sde` at all levels; at the wrong level; for all trunks; for the last instead of the first trunks; `ode` only for
  the trunks with `sde`; another start noise for `sde`; guard for the new fields removed; completions of trunks 2 and 3 made from trunks 0 and 1;
  item file with 3 trunks; item file with `sde` at 0.4.
- Others caught: wrong trunk with the right hash recorded; `ode` in float32; clips of other code reused; S1 restart at the wrong step;
  start-noise seed without the level.
- **Not caught:** all completions with the text of the first prompt; check for non-finite scores switched off; generator not restored after
  an exception; stored files reused without comparing their hash (a second check of all files still runs at the end); check for
  identical completions switched off.

**2492dd5, in functions that did not change: 14 mutations, 13 caught, 1 not.**
- Caught: sign of the velocity; noise scale; missing noise-free last step; start step off by one; shared step noise; noise repeated at
  every step; velocity at the next time; noising swapped; S1 always ok; S1 result ignored; stamp check skipped; wrong trunk; `ode`
  completion that skips a step.
- **Not caught:** stamp check moved behind loading the model, but still before the first clip. Harmless: nothing can be generated.

## 5. Not checked

- Nothing was run on a GPU or with the real music model by the reviewer. S1 on the real network runs first in the item itself.
- The reading rules, thresholds and statistics of the draft pre-registration, except that its layout, columns and call count fit the item.
- The wrapper that starts the analysis, the deployment scripts and the controller.
- The statement that no G1b clip existed when the rules were written.
- The run time (30 minutes) and the real memory peak.
- The check for identical completions was read, not triggered.

## 6. Style

- The comment in `ext/run_ext.py:111` says `ext/docs/g1b`; the files are in `phase3/docs/g1b`.
- `tests/test_w33_g1b.py:231` says "the three clips of one state"; most states now have one.
