DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 8db395836d4de598edb2f385ab210a07440f0c38cfe7f58d85ebd9c47e1b4570 (721 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2
# Independent review of wave 26k (bundle expr4_phase3_w26k_v1, source e76e1f9 on codex/w26k-deploy)

I did not write any of this code. I reviewed the candidate folder `tmp/expr4_phase3_wave26k/` and the worktree
`expr4_w26k` (clean, HEAD e76e1f9). I did not touch the live controller and I did not deploy.

## Verdict

**No blockers.**
- The wave appends exactly 17 items and changes nothing else:
  - no existing plan row changes;
  - no top-level plan value changes;
  - no controller code changes.
- Every existing item keeps running from the bundle its own review pins.
- The Part C code (`p3:` model spec) is additive. It is reached only by `P3D_EVD_s42`.
- Part B is byte-identical to `codex/w26j-partb-wip` 425cefc. Its line-by-line code review
  (`phase3/reviews/REVIEW_W26J_PARTB_CODE.md`) is ADOPT with no blockers.

There are five non-blocking findings (F1–F5) below. They cover runtime-FAIL risk, record fidelity and one stale test.

## Blockers

None.

## Findings (non-blocking)

**F1. A crashed gate looks the same as a NOT_QUALIFIED gate, and both silently suppress the replicates (operational).**
- **Where:** `ext/phase2_quality_gate.py:420` (`run_mechanical`, REG) and `:747` (`run_ar2_replication`).
- **Scenario:** an input refusal, a raise, or the 10-minute timeout ends the gate FAIL. The controller treats that
  exactly like `scientific_gate_not_qualified`, so the s43/s44 items never start.
  - The deployed `lr_replication` gates show this pattern. 4 of 5 ended FAIL in the live ledger. According to the
    Part B code review, only one of them reached a scientific decision.
- **Minimal fix (operator, no code change):** after each of the four gates ends, check that `D100_GATE.json` /
  `AR2_GATE.json` exists in `ext/<gate>/`. A FAIL without that file is a crash, not a verdict. It needs a reviewed
  `<gate>_r2`, not a write-up as "did not replicate".

**F2. `P3D_EVD_s42` resolves its models lazily, so a late refusal wastes GPU time (minor; failure is safe).**
- **Where:** `ext/gen.py:356`. `gen_set` calls `resolve_model` when it first meets each model.
- **Scenario:** suppose the R2 checkpoints fail a `resolve_p3` check (`gen.py:133–221`). The job then ends FAIL only
  after it has generated the R0 and R1 clips: up to 400 clips, about 10 minutes of lane-0 time at priority 900.
  - No other item is affected.
  - The controller never relaunches the item.
  - A reviewed `_r2` reuses the verified clips (sha / seed / checkpoint checks at `gen.py:362–366`).
- **Minimal fix (optional, a later wave):** resolve every distinct model of the grid in `gen_eval` before calling
  `gen_set`.

**F3. The STATUS `code_sha256` of the 12 replicates will differ from their s42 sources (record only).**
- **Where:** `ext/run_ext.py:82`. `CODE_FILES` contains `ext/run_ext.py` and `ext/gen.py`, which this wave and the
  P3E waves changed. `run_ext.py:283` writes the hash.
- **Scenario:** a later s42-vs-s43/s44 analysis that requires equal STATUS `code_sha256` would refuse to compare them.
- **Why this is harmless here:**
  - Training identity is carried by the checkpoint trainer record: `train.py:123` `code_files()` +
    `ext/train_variant.py:133` `EXT_CODE`, + `reg_match` / `adaptive_ref_v2` when used.
  - I diffed the 26i, 26j and 26k bundle manifests. 26i→26k changes only `ext/gen.py`, `ext/run_ext.py`,
    `ext/phase2_quality_gate.py`, `ext/p3e*.py`. None of these is in that record. 26j→26k changes only the first three.
  - No item in this wave compares STATUS `code_sha256` across seeds. `run_mechanical` and `run_ar2_replication` have no
    such check.
  - 26j Part A replicates already have the same property.
- **Minimal fix:** none now. Downstream replicate analyses should compare the trainer record, not STATUS
  `code_sha256`.

**F4. `tests/test_ext_infer.py:56` `test_handlers_cover_contract` fails (pre-existing, stale).**
- The test pins a 9-key `HANDLERS` set. `run_ext.HANDLERS` gained handler types in earlier waves.
- Neither `run_ext.HANDLERS` nor `tests/test_ext_infer.py` is touched in `88a3774..e76e1f9`, so the result is identical
  to the base tree.
- **Minimal fix:** update the expected set in a later commit. This does not block deployment.

**F5. Two `P3D_EVD_s42` assumptions are not verified against the real run folders (residual; failure is safe).**
- **Assumption 1, fingerprint:** `resolve_p3` reads the stage-S3 YAMLs from the 26k bundle, not from the 26a bundle
  that trained the arms. If the fingerprint it recomputes differs from the one recorded in the run, it refuses.
  - I checked that `P3_R0/R1/R2_S3.yaml`, `p3_math.py`, `p3_reward.py`, `common.py`, `train.py` and
    `configs/expr4.yaml` are byte-identical between the 26a and 26k bundles.
  - The `p3_train.py` / `p3_eval.py` / `train_variant.py` diffs are a seed parameter that is the identity at seed 42,
    plus opt-in branches the P3 overrides do not use. So the recomputed fingerprint should match.
- **Assumption 2, run STATUS:** the run-level STATUS is PASS with a `checkpoints` record after S3.
  - The trainer writes `"PASS" if done` (`train.py:692`) with the checkpoint map.
  - P3 rounds = 50 = the S3 end.
- I did not read the cluster files.
- **Optional:** do a read-only look at `ext/P3_R{0,1,2}_run/run/STATUS.json` before deploying. If either assumption
  fails, `P3D_EVD_s42` ends FAIL and nothing else is affected.

## 1. Plan delta

**Base plan vs generated plan**
- `base/26k/plan.json` sha256 = `d19b19a5…` = `live/plan.json` = spec `live_sha256`.
- `generated/26k/plan.json` sha256 = `fa4c2a84…` = EXPECTED `new_plan_sha256`.
- Items: 525 → 542.
- The first 525 items are equal element by element and in order: no existing item changed.
- Top-level keys are identical. `plan_set` is `{}`.

**The 17 new items.** All have kind `expr4_stage`, gate `expr4`, seed 42 and `queue: true`.

| id (without `e4x_`) | lane | prio | min | mem/cpu | after (+ after_ended) |
|---|---|---|---|---|---|
| P2X_REG_rep_gate_ddpo | 0 | 204 | 10 | 24/6 | X01_cfg_1v7, REG_ddpo_mse_s42, REG_ddpo_kl_s42 (+ended REG_ddpo_wmse_s42) |
| P2X_REG_rep_gate_nft | 0 | 205 | 10 | 24/6 | X01_cfg_1v7, REG_nft_wmse_s42, REG_nft_mse_s42 |
| P2X_REG_{ddpo_mse,ddpo_kl}_s43/_s44 | 0 | 206–209 | 126 | 40/6 | rep_gate_ddpo, XS_smoke_train, X00_devset, P2X_REG_smoke |
| P2X_REG_{nft_wmse,nft_mse}_s43/_s44 | 0 | 210–213 | 120 | 40/6 | rep_gate_nft, XS_smoke_train, X00_devset, P2X_REG_smoke |
| P2X_AR2_rep_gate_pirl / _piemadb | 1 | 214/215 | 10 | 24/6 | the arm's s42, AR2_ctl_pi_d12_s42, P2_WS2_strong_s42_u200 |
| P2X_AR2_{pirl,piemadb}_d12_s43/_s44 | 1 | 216–219 | 77 | 40/6 | the arm's gate, P2X_AR2_smoke, P2_WS2_rep_evd, P2_WS2_clap_parity |
| P3D_EVD_s42 | 0 | 900 | 60 | 40/8 | X01_cfg_1v7, P3_TEST_R0/R1/R2 (+ended P3X_TEST_R0/R1/R2_s44) |

**Item-level checks**
- Lane, priority, minutes and memory equal each YAML's `controller` block and the spec `order_add`.
- Lane bounds hold:
  - lane 0: at most 126 min and 40 GB;
  - lane 1: at most 77 min and 40 GB;
  - every item has at least 10 min.
- Ids are at most 28 characters including `e4x_`.
- Every `after` / `after_ended` target is a plan item.

**Replicates against their s42 sources**
- The 12 replicates differ from their s42 sources only in id, question, the `seed` override, `priority` and the gate
  added to `after`.
- env, slurm and minutes are equal, including the ws2 CLAP environment of the AR2 arms.

**Lane-0 barrier**
- Every lane-0 item reaches `after_ended: [P3X_TEST_R0/R1/R2_s44]`:
  - gate → REG s42 arm → `P2X_REG_smoke`;
  - replicate → `P2X_REG_smoke` directly;
  - `P3D_EVD_s42` directly.
- The three barrier items are PASS in the snapshot.

**Prefixes, skipped entries, output collisions**
- Each of the 17 `exp_prefix` entries matches exactly one YAML.
- None is a prefix of another ORDER / `order_add` prefix, and none is prefixed by one.
- None is already in `ORDER.json`, so no `order_add` entry is silently dropped (`p24.py:218`).
- The 4 "skipped" entries are identical to the EXPECTED of wave 26j:
  - `P2X_RUB_full_lr1e4_s42`;
  - `P2_WS2_RC_s42_u200`;
  - `P2_B3_NFT_exact_s42` and `_v2`, which are ambiguous.
- `already_deployed` grows 288 → 412, exactly the 124 items of 26j.
- No new item shares a STATUS path or an `ACESTEP_PROJECT_ROOT` with any other item. The existing duplicates are all
  `_r2` retry pairs.

## 2. Bundle pinning and resume safety

**How an item's bundle is chosen**
- `advance.py:184` → `gates.registered_gate` → `gates.review()` (`gates.py:251–279`) reads `reviews/<item id>.json`.
- The bundle is the one named there, after its `SHA256SUMS` hash is checked against the review.
- That review goes into the ticket. `run_job.reviewed_run` (`run_job.py:1099–1110`) re-verifies the manifest hash and
  every listed file.
- `e4_run` (`run_job.py:1049–1060`) re-checks `e4_review_problem(item, job["reviewed"])`. This covers the item digest
  over id / lane / seed / minutes / kind / gate / expr4. It also recomputes the payload and requires it to equal the
  ticket.
- `launch.py` runs with cwd = that bundle.

**What this wave changes on the live tree**
- `p24.py` writes only new names: the bundle, 17 `reviews/*.json` and the report.
- `precheck` (`p24.py:546`) refuses if any of these exists.
- `activate` (`p24.py:634`) swaps only `plan.json` and `SHA256SUMS`.

**Consequences for earlier waves**
- No WAITING, RUNNING or PASS item of an earlier wave can load the 26k `gen.py`, `run_ext.py` or
  `phase2_quality_gate.py`.
- Their code_sha cannot change and their resume is unaffected.
- PASSed items never rerun: a recorded item is never relaunched, and run_ext's idempotent path is per output folder.

**Payload invariance**
- `e4_payload` (`gates.py:785`) depends only on the item, its dependencies and the ledger. No new id ends in `_rN`, so
  no existing dependency chain changes.
- The dry run confirms it: 172 of 172 unrecorded pre-existing items get identical decisions.
- The four queued ATTEMPT jobs (2× P2_RSF, P3E_SMOKE_CONT, P3E_R3_s44_S3) pass the pending policy.

**P3E**
- All P3E items stay pinned to `expr4_phase3_w26j_v1`, so their fork, migration and code-record comparisons see the
  same code as before.
- `P3D_EVD_s42` only reads the R0–R2 s42 run folders, which P3E treats as read-only (`p3e.py:65–69`):
  - `STATUS.json`;
  - `checkpoints/round_050/{META.json, state.pt, WEIGHTS.json, lora_*.pt}`;
  - the S3 item STATUS.
- It writes nothing there. P3E's `fork_run` before/after tree hash therefore cannot be disturbed.
- No P3E item reads `ext/P3D_EVD_s42`.

## 3. P3D_EVD_s42

**Integrity checks in `resolve_p3` (`gen.py:133–221`)**
- The S3 item and stage are checked.
- The item STATUS and the run STATUS must both be PASS.
- The run STATUS fingerprint must equal the resolved arm config.
- There must be no `P3_STOP.json`.
- The checkpoint must be complete: META + `state.pt` sha, recorded in the run STATUS `checkpoints`.
- The Phase 3 test loader `p3_eval.checkpoint_weights` checks the META fingerprint and the `lora_<tag>.pt` sha against
  `WEIGHTS.json`.
- The tensor rank must equal the trained r. `WEIGHTS.json` `lora_scale` must equal alpha/r; `p3_train.py:246` writes it.
- With the policy:
  - keys and shapes must equal `policy.capture()`, which is what the trainer saved (`p3_train.py:241–252`);
  - policy and gen_eval-config r/alpha must equal the trained values;
  - live PEFT adapter r / alpha / scaling must match;
  - `policy_config_problems` must report nothing;
  - the `lora_<tag>_state_sha256` record must match.
- The P3 overrides do not touch LoRA r/alpha, so a formal-config policy is the right one. The GCCA `GuidedPolicy`
  exposes `lora_cfg` and `lora_live_summary`.

**Seeds**
- `gen_seed(prompt_id, k) = seed_for("expr4x_gen", prompt_id, k)` (`gen.py:43`). It is unchanged since the first
  extension commit, as is `common.seed_for`.
- It takes no model argument. With k = 0 on the same D100 `sample_id`s, every clip is seed-paired with
  `X01_cfg_1v7` base cfg1/s50 on the same card. `test_p3_evd` asserts this too.

**Data**
- `gen_eval` reads only `DV.dev_paths(cfg)` (`run_ext.py:446`), the D100 references and X01's `per_clip.csv` /
  `_features.npz`.
- `resolve_p3` reads the train split only, for `n_train`, exactly like the Phase 3 test loader.
- No test-split read appears in the call path. `e4_spec_problem` also refuses any `final_eval` string.

**Outputs**
- Everything goes to `ext/P3D_EVD_s42/` and `controller/e4x_P3D_EVD_s42/`. `precheck` refuses if they exist.
- Clip names replace `:` (`gen.py:51`).

**Existing specs**
- `P3_SPEC` matches only `p3:…`. Every other spec takes the old path; only an error message text changed.
- `optional_code` returns the 201b0d4 result for every other YAML (`test_code_lists_existing_items_unchanged`).

## 4. Merge integrity

**Branch layout**
- Both branches fork from 201b0d4.
- 88a3774 adds only presentation docs and the handoff note on top of 201b0d4.

**Union check**
- `git diff 88a3774..e76e1f9` lists exactly the union of `201b0d4..425cefc` (20 files) and `201b0d4..364bc7c`
  (6 files).
- Every file touched by only one branch has a blob identical to that branch tip.
- The 88a3774 files are unchanged.

**`tests/test_reg_match.py`**
- The merged file contains both hunks verbatim: the P3 `p3_gen_models` branch at about line 460, and the Part B
  `partb` exclusion at about line 553.
- No assertion from either side is lost.

**Bundle against the source tree**
- The bundle's 709 `expr4/` files are byte-identical to `git archive e76e1f9 expr4`. Only `results/`,
  `ext/results/` and pdf/png are excluded.
- The launcher manifest is `93edf0e6…`.
- The bundle vs the 26j bundle:
  - code changes are only `ext/gen.py`, `ext/run_ext.py` and `ext/phase2_quality_gate.py`;
  - 17 new or moved YAMLs;
  - 4 YAMLs removed from `ext/gated/`;
  - tests and docs.

## 5. Tests

**Lab host, merged tree (from the coordinator)**
- rc 0 for 18 files, including:
  - `test_w26j_rep_gates`: 107;
  - `test_p3_evd`: 18;
  - `test_reg_match`: 21;
  - `test_phase3_*`;
  - `test_ext_train_yaml`: 135.
- `test_ext_infer`: 21 passed and 1 failed. The failure is F4.

**Lab host, merged tree (run by me)**
- `test_phase2_w25i_hooks`: 18 passed.
- `test_ddpo_checkpoint_step`: 19 passed.
- `test_nft_checkpoint_step`: 7 passed.
- `test_matched_filter_probe`: 2 passed.
- `test_phase2_ddpo_configs`: 2 passed.

**Dry run (`dryrun.sh 26k`, WSL)**
- `FAKE DEPLOY, DUPLICATE REFUSAL, AND ROLLBACK PASS`.
- `precheck`, `verify-items`, `pending`, `simulate` and `live-check` all pass.
- `P3D_EVD_s42` is READY at deploy. The other 16 items wait on their dependencies.

## 6. Public-repo hygiene

- The added lines of `88a3774..e76e1f9` contain no username, host name, IP or absolute private path.
- The new tests guard against such strings in the new YAMLs.
- The host paths that do appear in the candidate (`plan.json`, spec) are not committed files.
