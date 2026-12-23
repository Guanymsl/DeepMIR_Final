DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 808039439eb3b33a681bdc2c030816939471bf89a88fa9dd042604b4dc7b0436 (914 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2

# Independent review: wave 28 SFT fix, variant 28fixb (branch codex/w28-sft, 512e5e1 + uncommitted fix)

**Result: ADOPT.** No blocker found. This covers variant 28fixb only. 28fixc shares the bundle, but I did not review
its plan.

- The guard still refuses every other config difference I tried, and the 9 SFT trainings now pass it.
- The plan change is limited to what the build report claims. No running or finished item is altered.
- Deploy before SFT_NFT_s44 gets a record and before any other plan deploy. After either, the script refuses and
  changes nothing.
- No real 200-round SFT training, and no SFT EVD on a GPU, has run with this code (see "Not verified").

**Authorization.** I copied the header string from the review request. `p24.py` accepts no other value. I did not see
the user's approval myself and do not confirm it here.

**Literature = PASS** because the fix adds no citation, hypothesis, arm, metric or hyperparameter. There was nothing
new to check.

**Dataset = PASS** because no prompt set, reference set or split changes. The data LOCK (9564152b...) is the same and
is still enforced by the controller and by `C.verify_lock` in training. I did not re-audit the data.

## Pins verified

- **Bundle** `expr4_w28fix_v1`: the manifest hash is the one in the header. All 914 files match; none extra or missing.
  - Against `expr4_w28_v1` (1fbc18db...): 2 files added (`ext/experiments/CARDFIX_STATS.yaml`,
    `tests/test_w28_sft_fix.py`) and 5 changed (`ext/p3_eval.py`, `ext/sft.py`, `ext/train_variant.py`,
    `tests/test_rubric_port.py`, `tests/test_w28_sft.py`). None removed; `launch.py` is identical.
  - Against the worktree: all 902 `expr4/` files are equal. The 71 files not shipped are results / figures.
- **Candidate files**: `p24.py` 3bc3bcea..., `p25_spec_28fixb.json` 6204e229..., `EXPECTED_P28FIXB.json` c146c713...,
  `deploy_phase24.sh` 1bbcada3..., `rollback_phase24.sh` f55aa3ca..., `generated/28fixb/plan.json` 626142e6...
- **Base plan** 1542ffa9... equals the snapshot's live plan and the plan of the last accepted wave.
- **Own rebuild** from the source tar: bundle manifest and plan are identical. `EXPECTED` differs only in build path
  and timestamps.

## 1. Guard fix (math, code)

`without_generator` puts back the Base folder only for the exact pinned pair (SFT folder + SFT weights sha256). It is
used only for the comparison with the formal run. The recorded fingerprint keeps the generator.

- **Real configs.** SFT_NFT, SFT_DDPO and SFT_MEANO, s42-44 (9 items) resolve to `acestep-v15-sft` with weights
  d4dd3a93... Their comparison fingerprint equals the formal 6dd49a6579ea; the recorded one is 6f99f3414f53.
- **Mutation test.** I changed or added 93 config values and deleted 58. All were detected except `root`, a path
  that the fingerprint excludes by design. A wrong or missing weights hash, Base folder + SFT hash, and turbo folder +
  SFT hash are all refused.
- **Through the real `TV.run()`.** The 9 SFT items and BASE_MEANO_s42 pass. 12 run-level changes (LoRA r / alpha,
  reward text field, weights hash, NFT, DDPO and optimizer settings) are all refused.
- **Old bundle.** The same script refuses all 9 SFT items, which reproduces the bug.
- **Round 0.** An SFT run generates its own. A Base run refuses an SFT round-0 record. An SFT run refuses a Base
  record even with the early branch disabled.
- **Checkpoints.** Base to SFT and SFT to Base are refused, in the test path and in the EVD loader.
- **Scope of the guard.** It covers the `train` section plus top-level scalars. The prompt set is protected by the data
  LOCK, not by this fingerprint. This was so before the fix.
- **SFT_PREREG.md** is unchanged and the fix alters no registered setting.

## 2. p3_eval change

| YAML | `formal:` specs | Effect |
|---|---|---|
| CARD_TEST_B12 | B1w `formal:ddpo`, B2w `formal:diffusion_nft` | now resolves; this is the fix |
| P3_TEST_B0 | B0 `formal:baseline` | unchanged |
| P3_TEST_B123 | B1, B2 | unchanged |

`formal:foo`, `formal:` and a nonsense spec are refused before any file is read. `formal:` specs stay refused for SFT
tests.

## 3. Plan

692 to 697 items. Order is kept and nothing is removed.

- **Added (5):** SFT_NFT_s42_r2, SFT_NFT_s43_r2, CARD_TEST_B12_r2, SFT_TEST_NFT_s42_r2, CARDFIX_STATS.
- **Existing items changed (6):** only `after_ended` ids are appended.
- **Rebundled (13):** the plan changes nothing else for them; their reviews move to the new bundle.
- None of the added, changed or rebundled ids has a record in the snapshot, and the deploy checks this again.
- argv, memory, cpus, minutes, lane, priority and seed equal the originals. Trainings are on lane 0; nothing new is on
  lane 3.
- Dependencies are acyclic and all ids are known. The statistics items wait for the retried tests.
- **Same folder.** A retry becomes ready only after the original has ended FAIL or REVIEW, so two attempts cannot run
  together.
- **Retry into the failed folder is safe.** With the real failed STATUS files, the rerun archives the old STATUS and
  starts. My own test ran a guard failure and then a retry in the same folder: PASS for both methods.

## 4. Deploy timing and live state

| Situation | Result |
|---|---|
| SFT_NFT_s43 queued, running or FAIL before the deploy | deploy applies (dry run) |
| s43 starts or fails after the deploy | its old review and bundle stay valid; `_r2` becomes ready after the FAIL |
| s43 ends REVIEW | refused, nothing changed (dry run) |
| s44 or SFT_TEST_NFT_s43 has a record, or the plan changed | refused, nothing changed (dry run) |
| Wave 29 progress since the snapshot | tolerated; `state.json` and results are not pinned (dry run) |

- s43 cannot PASS on the old bundle, because the guard refusal is deterministic.
- Running jobs are untouched: the deploy has no `sbatch` or `scancel`, and `expr4_w28_v1` / `expr4_w29_v1` are not
  modified. Other people's jobs are ignored.
- A job that starts exactly while plan and SHA256SUMS are being swapped could fail its start check. The script prints a
  note about this. It is not new in this wave.

## 5. p24.py and rollback

I read the whole patch (+93/-28) against the last accepted version, and both shell scripts. No defect found.

Rollback restores plan, SHA256SUMS and 55 reviews byte for byte (dry run). It leaves HOLD set, and it refuses once a
new item has a record. Both are existing behaviour.

## 6. Memory

Requests and the watchdog launcher are the same as accepted in wave 28. Peaks are from the snapshot's STATUS files.

| Items | Peak VRAM | Peak RSS | Limits |
|---|---|---|---|
| Trainings (SFT smokes, SFT_R0_s42) | 11.5-15.4 GB | 5.8-9.4 GB | about 27 GB VRAM, 40 GB RAM |
| Lane-2 tests | 7.8 GB | 8.7-9.6 GB | about 13.6 GB VRAM, 16 GB RAM |
| Statistics (CARD_STATS) | about 0 | 0.64 GB | 16 GB RAM |

## Tests run

All on copies, with at most 4 threads. Slurm was fake; ssh, scp, rsync and Slurm commands were blocked, and none was
called.

| Test | Result |
|---|---|
| `test_w28_sft_fix.py` + `test_w28_sft.py` | 59 passed, 1 skipped |
| Author's negative tests | 19/19 |
| Author's dry runs | 3 deploy + rollback PASS, 3 refusals as expected |
| My dry runs | 2 wave-29 drift cases PASS, s43 REVIEW refused |
| My retry + EVD-loader test (fake policy, mock reward) | 2 passed |
| My mutation, spec, round-0, checkpoint and rerun scripts | all as described above |

Two earlier pytest runs failed because of my own environment settings (missing `GCCA_ROOT`, then a hidden GPU). The
result above is the run with the correct settings.

## Non-blocking notes

1. **Low.** SFT_PREREG.md does not name CARDFIX_STATS. Report it as a rerun of the registered CARD_STATS that adds B1w
   and B2w.
2. **Low.** `ext/rubric_variant.py` keeps the old-style guard. No SFT item reaches it.
3. **Info.** `diffs/expr4_w28fix_v1.diff` compares with the launcher bundle, not with `expr4_w28_v1`.

## Not verified

- The live cluster. I used the snapshot plus the coordinator's status of 02:11Z.
- A full SFT training or an SFT EVD on a real GPU. The smokes covered 3 rounds and resume, without EVD.
- The failed run folders beyond the files in the snapshot. That no `run/` folder exists there is inferred from the code
  order and the short run times.
- The one skipped test (torch CPU training, skipped on Windows), and the author's `ext_train_variant` result
  (14 passed, 1 failed), which I did not re-run.
