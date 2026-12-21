DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 8dcd9720781ac5967e7aaab6bd997b45652c035d9e9f4499e4d870843684125c (437 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2
# Independent review, wave 26c (prereg A3): P3_RAWEMA_R{0,1,2}_S1, analysis only. No blockers.

## Evidence
- `sha256sum -c SHA256SUMS` OK; its hash = manifest; 437 entries; the 6 changed files equal the worktree byte for byte.
- 26b -> 26c bundle diff: +3 YAMLs, PREREG (+A3), test file, 26b review records, phase3/monitor/blocked_monitor.py.
  p24.py, new/* and deploy/rollback scripts are byte-identical to 26b; code_after = live hashes; changed_code = [].
- YAMLs vs deployed P3_RAWEMA_R0_S2.yaml: differ only in comments, id/arm/question, checkpoints [5], minutes_estimate 15,
  controller.minutes 45 (= 3 x 15) and after [P3_<arm>_S1]. Same type, split val, weights [raw, ema], calibration
  ext/P3_CAL/calibration.json, val_refs ext/P3_VALREF/val_refs, lane 1, priority 82, mem 40 GB, 6 CPUs.

## 1. Analysis only — PASS
- run_ext sets out = <root>/ext/<exp_id>, i.e. ext/P3_RAWEMA_<arm>_S1. run_ckpt_eval writes only under `out` (log, clips,
  base/, raw_u5/, ema_u5/, p3_ckpt_eval.json; drift bank only when the arm has none, and then into `out`).
- Arm run dir is read-only here: checkpoint_weights reads META/WEIGHTS/lora_*.pt (sha256 + fingerprint checked), and the
  arm bank p3_drift_bank.pt (created in the run dir by S1 training) is loaded, not written. No write of
  p3_val_summary.json / selection_final, which only p3_train writes. Trainer never deletes old checkpoint dirs, so
  S2 training on lane 0 cannot disturb the u5 files being read.
- No other plan item references the new ids (string scan over all 321 existing items: none); P3_TEST_STATS reads only
  P3_TEST_* records.
## 2. Lane 0 unaffected — PASS
- No item has the new ids in after / after_ended; lane is fixed per item (NODES[lane], run.slurm checks the node).
## 3. Plan delta — PASS
- base plan.json = 9051bedb… (live); generated = e6864330…. 321 -> 324 items; existing 321 identical and in the same
  order; top-level keys unchanged; added exactly e4x_P3_RAWEMA_R{0,1,2}_S1. Deps e4x_P3_<arm>_S1 exist; graph acyclic;
  no missing deps anywhere. Spec order_add = 26b's 153 entries (unchanged prefix) + these 3; same_target_retries empty.
- Resources: 40 GB <= 50, 6 CPUs <= 16, 45 min <= 1200. Plan items equal the S2 RAWEMA items except minutes (45 vs 75).
## 4. Protocol = A1.2 — PASS
- Same handler, seeds seed_for("expr4_val", id) for Base and both weights, same calibration path (fingerprint check
  fails loudly if it differs from the arm's training), same val refs, same 20 VAL prompts (val_prompts slice).
  The 19-of-20 KL/FAD set (e4_val_006 has no MusicCaps clip) comes from the shared val_refs "missing" list, is fixed for
  all arms/checkpoints and is disclosed in A3 (restating A2.4). A3 states P3_RAWEMA_*_S2 stays the official u5 record.
## 5. Safety — PASS
- No credentials, usernames, hostnames or IPs in the 3 YAMLs, the A3 text or the test diff.

## Notes (no action required)
- N1 S1 items share lane-1 priority 82 with the official RAWEMA items: an official S2 RAWEMA may start ~15–45 min later
  on lane 1 if the S1 queue has not drained. No lane-0 effect.
- N2 blocked_monitor.py (new in bundle) is read-only, unreferenced by plan/controller; its cron setup is out of scope.
- N3 Plan env paths hold the cluster account path, as in every existing item (not in the new repo files).
- N4 Arm stopped before u5 -> item fails loudly; nothing depends on it. N5 Handler also reports R0–R2/spectral/drift.
- N6 pytest not rerun by reviewer (author: 17 passed, rc 0); assertions read to match the YAMLs (26 P3 YAMLs).
