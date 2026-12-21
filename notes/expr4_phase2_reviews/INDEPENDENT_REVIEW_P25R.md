DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 1aa52f2f2af3ea24ba8bbea826d2ec2f8db1347a0e9e438e644a722604ef3240 (328 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2
# Independent review, wave 25r (expr4_phase2_w25r_gates_rubloo_v1): mechanical LR-replication / v1-expansion gates, and the Rubric-approx leave-one-out
Scope: the 22 new items (6 collect gates, 12 gated s43/s44 train_variant replicates on lane 0, 4 LOO train_variant
arms on lane 1), the bundle, the plan, the change to ext/phase2_quality_gate.py, its tests and the two preregs.
ADOPT covers the controller deploy. Conditions C1-C3 concern only prereg wording and the offline LOO analysis. They
do not touch any executed code path. They must be closed before any 25o/v1 s42 or LOO result is opened. D1 is a
deploy-time check.

## Bundle, plan and controller (resume=PASS)
- Manifest. I recomputed it with p24's rule. It equals SHA256SUMS: 328 rows, sha256 1aa52f2f == EXPECTED
  bundle_manifest_sha256. `sha256sum -c` passes on all 328 files. No symlinks; non_text_files is [].
- Worktree match. All 316 expr4/ files in the bundle are byte-identical to the author worktree. The other 12 files
  are the launcher bundle expr4_p23b_v2 (93edf0e6). p24.py, deploy_phase24.sh, rollback_phase24.sh and
  deploy_p24_from_wsl.sh are byte-identical to 25q (p24.py 7dfa8317).
- Changes against the 25q bundle (expr4_phase2_w25q_ddpo_b3_v1):
  - ADDED: the 2 preregs, the 22 YAMLs and tests/test_phase2_w25r_gates.py.
  - CHANGED: ext/phase2_quality_gate.py.
  - ALSO CHANGED, not in the author's list: ext/analysis/p2_ddpo_b3.py and ext/docs/PHASE2_DDPO_B3_PREREG.md. Both
    are the 25q amendment A2 (closes 25q conditions C1/C2). With CR removed, both equal commit 5e320d7 exactly. No
    25r item runs or reads either file; the deployed 25q items keep their own bundle. Not blocking, but the deploy
    record should say so (note N2).
  - Nothing removed.
- `python3 -B p24.py p25_spec_25r.json verify-items ../live` (WSL): PASS, 22 items. The 3 skips are the known ones:
  WS2_RC no prefix, and NFT_exact s42/_v2 ambiguous.
- Plan:
  - `new-plan ../live` gives 5f2d9d12 == EXPECTED new_plan_sha256 == generated/25r/plan.json.
  - The base is 0995e459 = live/plan.json = base/25r/plan.json = the spec pin.
  - In the new plan the 270 old items are unchanged and in their original order, and the non-item keys are equal.
    22 items are appended.
- Controller code. new/ equals live/ for all six controller files (spec controller_code_change false; code_after {}).
  live/SHA256SUMS bb78dd14 matches the pin.
- Priorities:
  - lane 0 at 122-139 collides with nothing: the old lane-0 maximum is 121.
  - lane 1 at 81-84 collides with nothing: old lane-1 priorities are 51-56, 62-80 and 106-109.
  - The lane-0 items that also sit at 81-84 are on a different lane. The controller caps jobs per lane at
    QUEUE_DEPTH (advance.py:281-284), so the LOO arms cannot take lane-0 slots.
  - Ids are at most 32 characters. None ends in _r2.._r9. No new id is a prefix of an existing id or ORDER prefix,
    or the reverse (tested).
- Dependencies, from the `after` lists in generated/25r/plan.json:
  - Every gate's `after` lists every run it reads:
    - ddpo_lr1e4: X01, 1e4_s42, lr3e4.
    - nft_weak: X01, 6e4_weak_s42, Q4_modern_base_s42.
    - nft_strong: X01, 6e4_strong_s42, Q4_modern_highstrong_s42.
    - v1 gates: P2_V1_base_evd plus their own s42 arm.
  - Exception: ddpo_lr4e5 lists X01, 4e5_s42 and lr3e4 but leaves out 1e4_s42 on purpose (see Literature d).
  - Each replicate's `after` = [its gate] + the s42 item's own `after`, byte-for-byte (YAML diff and plan-item diff).
  - LOO arms: `after` = approx's (XS_smoke_train, X00_devset, P2_WS2_ctrl_weak_s42_u200), plus
    after_ended [P2_B3_DDPO_smoke].
  - Every dependency is a plan item. No cycles.
- Dry run. dry25r.log ends with FAKE DEPLOY, DUPLICATE REFUSAL, AND ROLLBACK PASS. Gates and replicates WAIT on
  their inputs. LOO WAITs for the B3 smoke. pending allowed only the 4 queued e4x jobs.
- Live state. In the live/state.json snapshot (19:07 TW), none of P2_LR_*_s42, P2_V1_* or any 25r id has a job
  record. The 25o s42 items show "Dependencies passed" and are not yet launched.

## Legacy safety (safety=PASS)
- The only executed-code change is ext/phase2_quality_gate.py. No train_variant, trainer, algorithms, configs,
  run_ext or controller file changed against 25q.
- signed_eval gains a `base=None` argument (phase2_quality_gate.py:15-22).
  - With base None, line 22 parses as `(name == 'X01_cfg_1v7') if base is None else bool(base)`. That is exactly the
    old rule. The existing modes never pass `base`.
  - test_signed_eval_default_rule_unchanged covers X01 with base omitted vs base=True, the factorial path without
    features, and P2_V1_base_evd refused by default.
- run() adds a single dispatch (lines 157-158), taken only for mode in MECHANICAL_MODES = ('lr_replication',
  'v1_expansion'). factorial_entry / long_entry / confirmation_entry reach the unchanged body (lines 159-214).
  Everything else is appended after line 215.
- With CR removed, the 25q bundle copy of the file equals 5e320d7, so the diff above is the entire change.
- tests/ had no earlier test of this module, so old-mode invariance rests on the diff, which touches no line of the
  old path.

## Math (math=PASS)
- GQ reuses quality(strict=True) and independent_gain() unchanged (lines 109-124). gq_record (lines 332-337) only
  reports the margins it reads. The margins match the prereg exactly: CLAP lo >= -.01, FAD hi <= .50, KL hi <= .05,
  plus one independent gain.
- Bootstrap is identical to the Q4 gate:
  - default_rng(42).integers(100, size=(4000, 100)) (line 425 = line 194).
  - draws_for and contrast are reused, so FAD is recomputed on the first 1,000 cohorts.
  - The accepted FAD point must be reproduced within 1e-4 (line 92).
  - The reference cache must match its sha256: locked_reference (lines 313-329) runs the same checks as lines
    180-193, plus is_file().
  - The run is deterministic.
- lr_replication_decision (lines 340-358):
  - It triggers on |dFAD| > 4.4, |dM3| > .80, or (Q applicable and GQ(X) != GQ(Q)). Any one is enough.
  - The comparisons are strict >. Non-finite input raises.
  - Tested at the exact binary boundaries 12.4-8.0 == 4.4 and 1.3-.5 == .8, at nextafter, and on both sides.
  - Point estimates are the accepted set_metrics FAD and the mean of the 100 per-clip M3 values (CFG 1, 50 steps, k0,
    from signed_eval). Both match prereg §1.
- v1_expansion_decision (lines 361-377):
  - formal = GQ OR FAD hi <= .50. Since GQ already contains FAD hi <= .50, this is just FAD hi <= .50; the prereg says
    so at line 109.
  - strong = GQ only.
  - The boundary .50 counts as qualifying (<=, as written).
- Thresholds are code constants (lines 224-226). The YAML cannot set them. The YAML wiring must equal LR_CELLS /
  V1_CELLS, or the gate raises (lines 265-270, 283-287).

## Code (code=PASS)
- Fail-closed. The gate raises, which run_ext turns into STATUS FAIL with failed ["error"] and no D100_GATE.json,
  when any of these hold:
  - Any input is not an accepted full EVD: PASS, mock_rm False, not limited, no failures, sha256 of
    per_clip/set_metrics/features (lines 19-31).
  - The cohort is not 100 prompts, or a score is non-finite.
  - The runs block is not exactly the registered inputs (line 406).
  - Any input's STATUS gpu lacks the registered card (lines 412-415).
  - check_run_identity fails (lines 290-299): method, float-normalised overrides, seed 42, 200 rounds / optimizer
    steps, and a formal train fingerprint.
  - Formal train fingerprints differ (line 419).
  - The Base is not gen_eval (line 420).
  - The v1 Base's resolved config fails its sha256, or its backend is not acestep_v1 (lines 302-310).
  - The 4e-5 adjacent cell is neither terminal PASS nor terminal FAIL (line 279).
  - The YAML keys are missing or extra (lines 253-258).
  So a gate cannot PASS on incomplete inputs.
- NOT_QUALIFIED returns failed ['scientific_gate_not_qualified'] (line 462), the same contract as the Q4 gates (line
  213). The item's accept requires state PASS with failed [], so the item ends FAIL.
  - gates.py e4_payload keeps every downstream `after` waiting with "no accepted PASS" (gates.py:804-810).
  - A recorded item is never relaunched (gates.py:663-664).
  - test_run_ext_status_contract checks PASS, NOT_QUALIFIED→FAIL and error→FAIL through run_ext.
- D100_GATE.json records, for each input:
  - every condition's values, threshold, applicability and verdict;
  - each input's GQ with its CIs;
  - the neighbor selection;
  - its STATUS sha256, the sha256 of its verified outputs, code_sha256 and gpu.
  - gate_source_sha256 is in STATUS.result, not in D100_GATE.json; see C3.
- PyYAML reads `4e-05` in P2_LR_ddpo_lr4e5_s42.yaml as the string '4e-05'. Both _norm (lines 244-250) and the
  trainer's float() handle it; tested.
- The gate `runs` blocks equal each input's own YAML: I checked all 11 pairs, and test_gate_yaml checks them too.
  They also agree with the STATUS fields the author confirmed on the cluster: overrides, 200/200 counts,
  fingerprint 6dd49a65, gpu 5090.
- My own `TV.plan` resolution on the current configs gives formal_train_fingerprint 6dd49a6579ea, so new s42 runs
  share the lock.
- The v1 Base layout is safe:
  - P2_V1_base_evd is gen_eval like X01, so it has ext/<id>/{per_clip.csv, set_metrics.json, embeddings.npz
    (vggish_frames)}, group evd|base|cfg1|s50 and model 'base'.
  - run_ext writes resolved_config_sha256 for every type (run_ext.py:209), and cfg["ext"] = exp carries
    `backend: acestep_v1` (run_ext.py:113).
  - A layout surprise can only make the gate FAIL, never PASS.
- LOO YAMLs:
  - Item specs equal e4x_P2_RUB_approx_ws2_s42 except id/argv/status/stage/ACESTEP_PROJECT_ROOT, priority,
    after_ended, and minutes (ts4 only).
  - ws2_shared_clap is true on lane 1. EXPR4_CLAP_CKPT and EXPR4_CLAP_HF_CACHE are identical to approx.
  - p24 make_item refuses the shared CLAP env off lane 1.

## Tests
- Windows, PYTHONUTF8=1, PYTHONDONTWRITEBYTECODE=1, -p no:cacheprovider:
  - `tests/test_phase2_w25r_gates.py`: 70 passed in 34 s.
  - tests/ has no other test of phase2_quality_gate, factorial_entry, long_entry or confirmation_entry.
  - Full suite: FULLSUITE_PLACEHOLDER
  - No __pycache__ was left in expr4/. The expr4/.pytest_cache directory already existed before my runs.
- Coverage of the new test file:
  - both decision functions, including boundaries and both signs;
  - wiring refusal; fallback selection; a non-terminal adjacent cell raising;
  - run identity, including the string '4e-05';
  - end to end with 7 kinds of bad input;
  - v1 per-arm rules and the v1 Base backend/sha check;
  - the run_ext STATUS contract;
  - the 18 Part-A YAMLs: ids, keys, `after` = the inputs read, and each replicate equal to its s42 except the seed,
    via TV.plan.
- The 4 LOO YAMLs have no test. I resolved them myself with ext.train_variant.plan:
  - Each `expected` equals the resolved plan. plan() raises on any mismatch before GPU work
    (train_variant.py:877-880).
  - Against approx, the resolved cfg.train differs in exactly one knob, plus ext.changed:
    - lr1e4: methods.diffusion_nft.learning_rate 3e-4→1e-4.
    - groupstd: ext.advantage {pooled, kappa 4} removed. The formal group_std path is used
      (train_variant.py:396-404).
    - cref1e4: diffusion_nft.reference_coefficient 1e-3→1e-4.
    - ts4: train_timesteps_per_sample 39→4.
  - backward_calls 125×4×39 = 19,500 and 125×4×4 = 2,000; generated 500; checkpoints [0, 50, 100, 125].
  - The formal values are learning_rate 1e-4, train_timesteps_per_sample 4 and reference_coefficient 1e-4
    (configs/expr4.yaml:23,42,56), with group_std as the default.

## Dataset (dataset=PASS)
- Gates read only D100: devset.dev_paths → ext/data, load_dev after verify_dev, and C.verify_lock. The reference cache
  is pinned by its sha256 (349c5e1b…), equal to the Q4 gates' (tested).
- The training items use the formal train split.
- No new file names final_eval / holdout. gates.e4_spec_problem would refuse such an item spec anyway.
- Pre-result. When the snapshot was taken, no input this wave registers rules for had a result:
  - 25o s42: not launched.
  - v1 s42: waiting for smokes.
  - LOO arms: absent.
- The approx result (FAD +13.5, M3 -3.36) is known. It is the stated motivation, and the LOO prereg labels everything
  DESCRIPTIVE. The COLLAPSE threshold (dM3 point < -1.0) is fixed in RUB_LOO §3 before any LOO result.

## Literature (literature=PASS): fidelity of each W25R reading to the original rules
- Source texts: 25o §5 is PHASE2_W25O_PREREG.md:46-48; supplement 2 is :62-69; the v1 expansion gate is
  PHASE2_V1_VS_15_PREREG.md:99-101.
- a. Absolute, strict point differences. Faithful.
  - The original says only "點差超過". It gives no direction, and 4.4 is a range (18.0-13.6).
  - A one-sided reading would add a condition.
  - "超過" means strictly greater.
- b. GQ verdict as a boolean; not applicable for the DDPO 1e-4 cell. Faithful.
  - That cell is itself the same-method 1e-4 cell, so "not applicable" gives the same outcome as "never differs".
- c. 4e-5 fallback. Faithful to supplement 2 ("若它 FAIL，改用 3e-4"), and conservative where the text is silent.
  - With a FAIL 1e-4 cell, condition 3 is not evaluable and does not trigger. Counting FAIL as "GQ fail" would add a
    trigger path.
  - A non-terminal state stops the gate.
  - Neither choice relaxes the rule.
- d. The 4e-5 gate's `after` leaves out 1e-4_s42 on purpose. Correct and safe, but not the strongest wiring.
  - Safe: the gate reads the STATUS itself (lines 272-281) and has only three outcomes:
    - PASS: fully verified like any input.
    - Terminal FAIL: the registered fallback.
    - Anything else: an explicit error.
    It cannot release on a non-terminal or wrong neighbor.
  - Ordering: 1e-4 is submitted no later than 4e-5. Its priority is 114 vs 117; the controller sorts ascending
    (advance.py:385) with at most 2 lane-0 jobs (advance.py:281-284); a single 5090 runs FIFO. So 1e-4 has ended
    before 4e-5 can PASS.
  - The prereg's reason, "`after` needs PASS", is true. But the controller's `after_ended` (gates.py:667-668,
    811-817) exists for exactly this wait-for-PASS-or-FAIL case and would make the ordering a controller guarantee.
    See N1.
- e. If the s42 cell itself fails, there is no gate and no replicate. Faithful to 25o ("不重跑、不改設定").
- f. Retry lineage is not tracked. Acceptable: a reviewed retry keeps the original --exp (p24.py:362-363), so it
  rewrites ext/<original>/STATUS.json.
- Same-method LR 1e-4 cell for the NFT arms: 1686 for weak and highstrong for strong, i.e. the same matrix row.
  - This is the natural reading: the 25o matrix rows are "方法／正則化", and the first condition's "(同方法、同正則化)"
    qualifies the same cells.
  - It is in the 25r wiring table (PHASE2_W25R_PREREG.md:46-51) but not argued in the ambiguity list; see C3.
- v1 a. Per arm. Conservative and consistent with "否定結果：不擴大 seed" (V1 prereg :101). "Any arm qualifies → both
  arms expand" would relax the rule.
- v1 b. FAD hi <= .50 as the only mechanical "opposite pattern" test, for the formal arm only. It is the original's own
  example. No CLAP/KL/M3 triggers are added. The 1.5 reference pattern quoted (R03-Base: FAD +7.9 [5.9, 9.4]) is
  descriptive only.
- v1 c. Strong arm uses GQ only. The original's example names the formal arm, and the 1.5 c=1 arm is not described as
  degraded (V1 prereg :93). Narrower, not relaxed.
- v1 d. The Base is v1's own P2_V1_base_evd. Matches the 25p record (V1 prereg :138).
- v1 e. Long range is HOLD. Matches the original's multi-seed GQ requirement.
- No reading adds or relaxes a trigger. Wherever the text is silent, the narrower reading is taken and stated.
- GQ, the bootstrap and the margins are unchanged.

## Deploy-time check
- D1. PHASE2_W25R_PREREG.md:10 requires that no result exists yet for the 25o s42 cells or the v1 200-round arms.
  - The p24 precheck checks only this wave's own ids.
  - At deploy, confirm that no ext/STATUS of P2_LR_{ddpo_lr1e4,ddpo_lr4e5,nft_lr6e4_weak,nft_lr6e4_strong}_s42 or
    P2_V1_nft_{formal,strong}_s42 is terminal, or if one is, that nobody has opened it.
  - Record the deploy time and those states in the deploy note.

## Conditions, to close before any gated or LOO result is opened (wording / offline analysis only; no threshold changes)
- C1. RUB_LOO §3 (PHASE2_W25R_RUB_LOO_PREREG.md:29-31) has overlapping classes.
  - DEGRADED is "非 COLLAPSE，但 GQ FAIL", but strict GQ FAIL includes the NONINF case (margins hold, no independent
    gain).
  - Fix: DEGRADED = not COLLAPSE and at least one non-inferiority margin fails; NONINF = margins hold, no independent
    gain; PASS = strict GQ. The order is COLLAPSE > DEGRADED > NONINF > PASS.
- C2. RUB_LOO §3 does not name the 5070 Ti same-card Base EVD or the bootstrap.
  - Name them before any LOO result: the Base the approx numbers at line 7 were computed against (base5070 =
    P2_WS2_recover_X01b in ext/analysis/p2_ws2_same_card.py:18), and default_rng(42) 4,000/1,000 as in the gates.
  - Also say that the classification uses the r125 EVD of each arm, which is the only EVD trained.
- C3. PHASE2_W25R_PREREG.md wording:
  - (i) Add to §2 "歧義" the same-row reading of "同方法 LR 1e-4 格" for the NFT weak/strong cells, with its reason.
  - (ii) §5 line 151 says D100_GATE.json holds the gate source sha256. The code puts gate_source_sha256 in
    STATUS.result (line 463). Fix the text, or accept STATUS as the record.

## Non-blocking notes
1. N1, robustness of the 4e-5 gate. If 1e-4_s42 ever ends without a terminal STATUS (REVIEW, never submitted, or
   SIGKILL leaving STATUS RUNNING), the 4e-5 gate records FAIL (error). Its replicates then need a reviewed
   `P2_LR_rep_gate_ddpo_lr4e5_r2`. `after_ended: [P2_LR_ddpo_lr1e4_s42]` would instead hold the gate until the chain
   ends PASS/FAIL. Use it in future waves. It is not required here: the failure is fail-closed and the ordering
   holds in practice.
2. N2. The bundle carries the 25q amendment A2 files (p2_ddpo_b3.py, PHASE2_DDPO_B3_PREREG.md). They are identical
   to 5e320d7 apart from line endings: the worktree copy of p2_ddpo_b3.py is CRLF, while the 25q bundle copy was LF.
   Mention them in the deploy record.
3. N3. In the fallback case, D100_GATE.json keeps the 1e-4 STATUS state (neighbor_selection.primary_state) but not
   its sha256. The record would be more complete with it.
4. N4. Limitation of the registered rule, not of the code. The NFT-weak adjacent cell is 1686 (FAD 18.0), the top of
   the 5090 rerun range 13.6-18.0. A 6e-4 cell near 13 would trigger condition 1 on rerun noise alone. Report the
   replication as "triggered by rule", not as evidence of an LR effect.
5. N5. The LOO arms wait for P2_B3_DDPO_smoke to end. If it ends REVIEW/MISSING, they stop until someone looks.
6. N6. Timing. Lane 1 runs B3 DDPO first: about 336 min of caps. LOO adds about 8.7 GPU-h estimated and 13.5 h of
   caps. The LR replicates (up to about 6.6 h if all trigger) and the v1 replicates come after the 25o and v1 s42
   items. Most of 25r will finish after the 12/21 18:00 freeze. Report anything unfinished as pending.
7. N7. Not verified by me: cluster STATUS contents (taken from the author's confirmation), the real v1 Base layout on
   disk, and GPU behaviour. All of these fail closed.
