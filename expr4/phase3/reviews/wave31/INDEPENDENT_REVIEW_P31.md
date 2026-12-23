DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: fdc0f5bdf2fe9e9d052f8555e678c95bcf7f62c06f2bf06a565d8947f5d2af56 (1027 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2

# Independent review: wave 31, shuffled-reward control for DiffusionNFT (3 runs, lane 1)

**Result: ADOPT.** No blocker. Two SHOULD FIX items concern the analysis script and the wording of the preregistration. Neither touches the runs, and neither needs a new bundle. All tests ran on a scratch copy of the reviewed bundle.

## What I checked
1. **Intervention.** Full read of `ext/reward_shuffle.py` and its hooks. In my own trainer test (fake policy, seeds 42/43/44) the weights equal `nft_weights(group_advantages(R[perm]))` exactly. Timesteps, noise seeds, prompts, rollout seeds and the round 1 latents and rewards equal those of the plain run. The only extra log columns are the four `shuf_*` ones. `reward_mean` and validation keep the true scores. With the identity order the result is bit-identical to the plain run, and without the override the formal path is unchanged.
2. **Order stream.** Uniform over 25,000 draws (chi-square). No seed collision with the rollout, timestep or noise seeds, and no effect on global random state. The 375 real orders are identical on numpy 1.26.4, 2.2.6 and the cluster's 2.3.5.
3. **End-of-run verification.** Correct 125-round logs never failed: 3 seeds x 8 reward types x 8 repeats, with simulated resumes at rounds 50 and 77, plus the 125 real M3 score groups of the matched s42 run under all three seeds. Refused as they should be: training on true rewards, another seed's order, one round with true advantages, swapped rounds, empty or garbage cells.
4. **Resume.** A kill in reward call 2, 3, 4 or 5 followed by a resume gives the same log rows and LoRA, bit for bit.
5. **Preregistration.** `label()` and `supported()` match the document for all sign and interval combinations. All 12 results in the "known before" table, and the time and VRAM figures, match the cluster records. No `SHUF_*` record existed when I looked. The rho of -0.03 and the test100 seed 42 statement match the project's notes and report. The realised identity counts (2/4/4) and mean correlations reproduce.
6. **Analysis script.** On the real Base and informative s42 data it reproduces the s42 row exactly, and D = 1.386. On synthetic data the signs, prompt pairing and label are right. A missing, failed, wrong-round or altered shuffled arm gives UNRESOLVED; a failed informative arm raises an error.
7. **Deployment.** `sha256sum --check` passes on 1027 files. The bundle equals the worktree apart from CRLF/LF, and TREE differs from 5993c08 only by the 11 declared files. The tool scripts are byte-identical to wave 28fix. The plan goes from 697 to 700 items: the first 697 are unchanged, the 3 new ones are on lane 1 (40 GB, 6 CPUs, 90 min), and no other key differs. Matched runs: 1580 to 1636 s, 10.9 GB VRAM, 6.0 to 6.8 GB RSS, under the watchdog limits. No unbounded retry; a failed s42 does not block s43. No credentials in the new files.
8. **Drift.** The matched runs used older bundles (w26f, w26j). On the shared path every later change is an opt-in branch that these items do not reach.
9. **Local test failures.** Confirmed: the same tests fail with the same messages on the unmodified HEAD.

## Findings
**BLOCKER:** none.

**SHOULD FIX (before any SHUF result is read)**
- **S1. `ext/analysis/p2x_shuffle_control.py:141` crashes on an undefined correlation.** If the four rewards of a round are equal, the run passes and logs `shuf_corr` as an empty cell. `float("")` then raises, although lines 142-143 mean to count such rounds. Reproduced. Fix: `float(x["shuf_corr"] or "nan")`. It is unlikely with M3 (smallest group SD in the matched s42 run: 0.098). The analysis runs after the training, so a later commit is enough.
- **S2. The REWARD label can be over-read** (`ext/docs/SHUFFLE_CONTROL_PREREG.md`, "Question" and "Use in the report"). Shuffled advantages point in unrelated directions from round to round, so the weights may move much less than in the informative runs. Little FAD loss would then not exclude "updates of this size damage the audio". D is reported, but no rule says how to read it. Proposed dated amendment: "If D of the shuffled runs is clearly smaller than D of the informative runs (1.39 / 1.81 / 1.42), REWARD does not exclude the update-size explanation, and the report must say so." The REWARD sentence should also repeat that "not supported" does not mean zero.

**NOTE**
- N1. The preregistration and the script are not committed yet. Commit them before the first run starts, so that "committed with this document" is true and the time order can be shown.
- N2. Low power: T and R add up to the informative effect, whose s42 interval is [+0.744, +2.622]. BOTH needs each part to exclude 0 at s42, so an even split will probably end as UNRESOLVED.
- N3. A verification failure raises before the D100 evaluation (`ext/train_variant.py:1708`). It would cost the evaluation, not the checkpoints. I could not provoke a false one.
- N4. Priority 300 is shared with an existing lane 1 item (`e4x_W28B_STATS_ALG`). Harmless.
- N5. numpy does not promise the same `permutation` stream in every future version, so re-verify these logs with a version tested above.
- N6. The AUTHORIZATION line above is the text the deploy tool expects. The owner's approval of this scope on 2026-12-23 is known to me only from the brief and the preregistration.

## Not checked
- The real GPU / M3 path: my trainer tests use a fake policy and a fake reward.
- The dry run and `walk31.py`: I read the author's logs and did not rerun them.
- The live controller now: I compared the plan with the snapshot in `live/`. The deploy tool must still refuse if the live plan has changed.
- The audio features of the analysis script (loudness, crest, fade) on real wav files.
- Cluster access: two short read-only connections (result table, STATUS files, numpy version). Nothing was written, submitted or cancelled.
