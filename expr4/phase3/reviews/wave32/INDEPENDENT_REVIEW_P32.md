DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 3c4edd5eac4f8142addfa00d3f6628e49f0581c4320b41f0a15c9b1b575f2b70 (1050 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2

# Independent review, wave 32 (seeds 43 / 44 of the wave-29 pilots, exploratory)

**Result: ADOPT.** No blocker. Two wording gaps in Amendment 2 should be fixed before any seed 43 / 44 gate is read
(S1, S2). The amendment must be committed and pushed before the first job starts (C1). Three test files were edited after
the bundle was built; I accept that without a new bundle (T1).

The AUTHORIZATION line is the fixed text the tool expects. The approval of this wave (2026-12-23, two methods, two seeds,
19 items) was given to me in the task; I did not see the original message.

## Condition from the amendment itself
- **C1.** Amendment 2 line 4 says it is committed and pushed before the first wave-32 job starts. At review time it, the 19
  YAMLs and the new test were still uncommitted. Deploy only after that push.

## What I checked
- **Manifest.** `sha256(SHA256SUMS)` equals the value above; 1050 entries; `sha256sum -c` passes for all of them. The
  bundle's `expr4/` equals the worktree file by file (line endings ignored), except the three test files of T1. Deploy
  tool, launcher and rollback scripts are byte-identical to wave 31.
- **Plan (own script).** Top-level values equal; the 700 existing items are identical and in the same order; 19 items added:
  9 on lane 1 (s43), 10 on lane 2 (s44 and its Base). None on lane 0 or 3. The new priorities (971-980) come after every
  unfinished lane 1 / 2 item (largest 309).
- **YAMLs (all 19 read against their W29 originals).** Overrides, training seeds, criteria and bootstrap seeds are the
  same. Every reference points to the W32 run of the same seed. s43 uses `W29_EV_BASE` (ws2, PASS in the ledger snapshot);
  s44 uses `W32_EV_BASE_ws3`. One card per seed.
- **Code paths (read).** `load_anchor`, `check_round1` and `run_gate` in `ext/w29.py` take ids and paths from the YAML. No
  s42 or W29 id is hard-coded there. The anchor is refused unless it is PASS and its hash, seed, group size and per-row
  sample ids and seeds match.
- **Failure handling (gates.py, advance.py, run_job.py read).** `after_ended` opens on PASS or FAIL. A training or
  evaluation whose `requires_pass` input failed ends FAIL before any work. A gate with a failed input reports FAIL with
  reasons. An id with a record is never launched again, so there is no retry loop. An input that ends REVIEW stops its
  dependants without using a GPU until someone looks.
- **Safety.** Jobs are pinned to one node, take one GPU, and use the normal Slurm queue. There is no `scancel` in the
  controller or launcher; every kill goes to the launcher's own process group. So these items cannot touch another user's
  job, the job on ws4, or lane 0. The ws3 items use the same watchdog launcher as earlier ws3 items (byte-identical). In
  the ledger, earlier ws3 items asked for 16 GB (33 items) or 12 GB (4 items, including the `P2_XM_ddpo_*` trainings,
  which PASSed), so 12 / 16 GB is not new there. The watchdog stops a job at its request or when the node runs low.
- **CLAP variables on `W32_BASEF_*`.** Harmless. Only `eval.py` reads the cache variable in Python code, and the anchor
  stage generates audio and computes spectral values without CLAP.
- **Seed 42 table** against the two gate files: correct except N1.
- **Tests on scratch copies (Windows, CPU).** `test_w32_supplement.py`: 43 passed. `test_w29_pilots.py`: 28 passed. The
  three inventory tests of T1: see there.
- **Hygiene.** The 25 files to commit contain no account name, host path, email or person's name (the tests hold split
  pattern strings on purpose).

## Findings
**BLOCKER:** none.

**T1. Test edits after the bundle: no new bundle needed.** `test_reg_match.py`, `test_v1_ddpo.py` and `test_p3_evd.py` got
longer exemption lists. No run executes them, and `run_ext.py` hashes no file under `tests/`, so results and run digests
cannot depend on them. Commit them with the rest and record that the bundle holds the older copies.
- Reproduced: on HEAD, the `test_v1_ddpo` and `test_p3_evd` checks already fail and the `test_reg_match` one passes; with
  the wave 32 files all three fail; with the edits all three pass.
- The exemptions hide nothing. My own script over all YAMLs: the 582 existing items keep the same content, code list and
  code digest. The 6 W32 trainings list only `ext/w29.py`, the other 13 items list nothing extra, and each W32 type has the
  same digest as its W29 counterpart. The 175 golden configurations are still compared in full.

**SHOULD FIX (documentation; no new bundle; before any s43 / s44 gate is read)**
- **S1. The displacement result is missing.** `W29_PILOT_PREREG_AMENDMENT_2.md` lines 18-26 and 58-63. The seed 42 FOA gate
  has `h_disp_supported: true` (LUFS excess +0.513, lower bound +0.026; fade5 +0.045, lower bound +0.013); LAG is false.
  Prereg §5.4 and Amendment 1 A2 require such a pilot to be reported as "spectral improvement by displacement". The table
  does not show this, and the allowed sentence "X reduced the darkening while M3 still rose" could be used for FOA without
  it. Add the row, and say that the §5.4 wording applies in every seed where H_disp is supported.
- **S2. A fired stop rule need not be named.** Lines 59-60 require the sentence to name a failed NONINF check only. FOA
  meets R1 with 1.91 of the darkening removed, which is an overshoot (centroid 1.12 x Base, stop rule fired). Require the
  sentence to name any fired stop rule too, and the overshoot in particular.

No job reads the bundled copy of the amendment. If the text changes, say in it that the bundled copy is the earlier one.

**NOTE**
- **N1.** Line 25: the LAG ΔCU is −0.07047, so −0.070, not −0.071.
- **N2.** R1-R4 do not say what happens when a gate has no statistics (a training stopped or failed). Suggest: R1-R3 count
  as not met for that seed, and the reason is given.
- **N3.** The prereg header (lines 6-7) allows a dated amendment appended at the end, "descriptive only". This one is a
  separate file and says "exploratory". Adding "descriptive only" would match it.
- **N4.** A rerun after an infrastructure loss (line 72-73) also needs reruns of the evaluation and gates that already
  ended FAIL because of it. The text should say these belong to the same single rerun.
- **N5.** `run_gate` does not check that its inputs come from one card. The YAMLs guarantee it here.
- **N6.** The new comments in `test_reg_match.py:456-458` and `test_p3_evd.py:319-320` say `test_w32_supplement.py` checks
  the W32 code lists. It does not. Add that assertion (trainings `["ext/w29.py"]`, others `[]`) in the same commit.

## Not checked
- The cluster itself: no connection was made. Node state, free disk and the live queue are as in the author's snapshot
  (2026-12-23 11:37 UTC); the deploy tool refuses if the live plan differs.
- The measured times and memory in lines 35-36 and 82-83 (I had no resource logs, only the figures in the task).
- The author's build and fake-deploy runs: I read the logs (normal, changed plan, existing wave, moved queue; all as
  expected) and did not rerun them.
- The author's wider test runs, including those on the lab CPU, and the two float comparisons said to fail only on Windows.
  Of the three edited files I ran only the edited tests.
- No GPU run of the new items. No results of the shuffled-reward control were opened.
