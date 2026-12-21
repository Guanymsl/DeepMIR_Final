DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 47b796cf5ff9ab641b4867fb7680bee1d9214b9da4018971b84b3ce43f80c854 (431 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2
# Independent review: wave 26b (P3_CAL_r2 / P3_VALREF_r2 infrastructure retries), plan 9051bedb

No blockers. Evidence below. Reviewer: fresh context. Read-only: local files, `ssh 5090` reads, a local gate simulation and the synthetic dryrun.sh in a temp dir. No Slurm job was submitted.

## 1. p24.py diff and retry items: PASS
- `diff 26a/p24.py 26b/p24.py` has 2 hunks only. (a) `same_target_retries` is added to the allowed spec keys. (b) `if S["wave"]=="25h": original=...` becomes a loop over `(["P2_WS2_recover_X01b"] if wave=="25h" else []) + spec.same_target_retries`. The loop body is unchanged.
- 25h behaviour is unchanged: the 25h spec has no new key, so it gets the same single retry. A later spec that copies the key by mistake stops in `die()`, because `<id>_r2` is already in the base plan.
- Kept guards: the original must be in base, the retry must not exist yet, lane must be 1, argv[2] must be the original target, and the retry must pass `e4_spec_problem`. The yaml sha is inherited from the original. It equals the bundle's P3_CAL.yaml (ea4ee994) and P3_VALREF.yaml (8f0c57da).
- I flattened and diffed the generated items against the deployed originals. Only `/id` and `/expr4/env/ACESTEP_PROJECT_ROOT` (now `controller/<id>_r2/acestep_root`) differ. These all match the originals: argv (`--exp P3_CAL` / `P3_VALREF`), status path, accept (PASS, stage, mock_rm false), lane 1, priorities 80/81, minutes 75/30, slurm 40 GB/6 CPU and 24 GB/4 CPU, and seed 42.
- EXPECTED items equal the generated plan items. `item_sha256` equals `gates.e4_item_digest` for both.

## 2. Plan delta: PASS
- base/26b/plan.json = live/plan.json = the 26a new plan, sha 58b19d2d. The generated plan's sha is 9051bedb.
- The generated plan's first 319 items are identical to base. Its top-level keys are identical. Exactly 2 items are appended: e4x_P3_CAL_r2 and e4x_P3_VALREF_r2.
- new/ advance.py, gates.py, run_job.py, run.slurm, resource_guard.py and handoff.py are byte-identical to both 26a and live (`changed_code []`).
- Bundle vs 26a: every .py and .yaml file is unchanged. Only phase3 docs, tables and reviews are added or changed, and no runtime code reads them (grep).
- The LOCK pin (9564152b) is unchanged.

## 3. Dependency chain and output folder: PASS
- live gates `e4_chain` / `e4_passed` accept the latest PASS among `<dep>, <dep>_r2..r9`.
- The retry rule `(.+)_r([2-9])` makes r2 wait until the original has ended. The live ledger has e4x_P3_CAL FAIL (1844) and e4x_P3_VALREF FAIL (1846), so both retries are READY.
- "stopped" in e4_payload is a per-tick reason, not a terminal ledger state.
- I simulated live gates.py with the generated plan and a pinned LOCK fixture. Results for S1:
  - with the current ledger: "stopped: CAL no accepted PASS"
  - while CAL_r2 is ATTEMPT: "waits for e4x_P3_CAL_r2"
  - with CAL_r2 PASS and VALREF still FAIL: stopped on VALREF
  - with both r2 PASS: READY, upstream {CAL: CAL_r2, VALREF: VALREF_r2}
  - if CAL_r2 FAILs: stopped again. This fails safe.
- S1's after_ended dependency P2_LR_ddpo_lr4e5_s42 is already PASS (1842).
- The retry runs `run_ext.py --exp P3_CAL`, so it writes to `$EXPR4_ROOT/ext/P3_CAL/`. S1, S2, S3 and RAWEMA read the fixed paths `ext/P3_CAL/calibration.json` and `ext/P3_VALREF/val_refs`, so they find its outputs.
- Precedent: the 25h retry X01b_r2 PASSed (1705) by the same route.
- dryrun.sh 26b result: "FAKE DEPLOY, DUPLICATE REFUSAL, AND ROLLBACK PASS". Precheck PASS, both items READY, duplicate refused, rollback restored the plan and SHA256SUMS.

## 4. Reusing the 200 clips; FAIL records preserved: PASS
- I read the remote FAIL STATUS. The run started 17:41:04Z and ended 17:46:47Z on the RTX 5070 Ti, with mock_rm false and limited false. run_ext.log shows clips 20..200/200 at 1.6 s/clip, then the FileNotFoundError at Audiobox build. M3 and Audiobox scored nothing.
- scores.csv has 200 distinct e4_train_* ids. I recomputed sha256 for all 200 wavs on /shared: 0 mismatches. m3 is empty in all rows.
- `_clip_ok` requires the file, the seed equal to `seed_for("expr4_p3_cal", sample_id)`, and a sha256 match. Clips that pass are reused; only M3 and Audiobox are scored.
- The settings are the same as for the generated clips:
  - The rows come from `load_split(base,"train")[:200]` under the pinned LOCK.
  - The original run passed the B = 0 check (`reset_policy` + lora_B check) before generating.
  - CFG, steps and duration come from `formal_base`, and the code is identical to 26a.
- Preservation: the controller keeps results/e4x_P3_CAL.json and its ledger FAIL under the old id. run_ext `C.archive_status` copies the FAIL STATUS.json to `status_history/STATUS_<ts>_FAIL.json` before writing RUNNING. Nothing is deleted.

## 5. Environment fixes vs. metric definitions: PASS
- The site file now names `/shared/.../ext/cache/audiobox_pylib_p3`. The snapshot is still `/shared/.../models--facebook--audiobox-aesthetics/snapshots/9b1dd8e5...`, and MusicCaps is still under /shared.
- I re-ran `diff -rq --no-dereference /home/bachelor1/claude_eval/pylib <shared copy>`: IDENTICAL. The aggregate sha256 of all files is 495d3f08 for both. The copy is read-only and has no symlinks.
- AudioboxScorer still checks the weights against the pinned AB_SHA256. CLAP `_check_weight` still checks its checkpoint against the pinned sha.
- No code, preprocessing or reward/metric definition changed: the bundle has no .py diff and the controller has no diff.

## 6. Remaining node-local risk for the other 21 items (NOTEs, not blockers)
- N1 (ws2 default HF cache): lane-1 RAWEMA x6 and VALREF now depend on ws2's default HF cache, which is node state outside the bundle.
  - The CLAP checkpoint is sha-pinned at load.
  - The roberta/bert/bart text-encoder and tokenizer caches that were already on ws2 are not pinned by code. The author's Slurm check covered load + text embedding, but not numeric CLAP parity with the 5090 node.
  - Risk is low: the CLAP state dict overrides the text-branch weights, and only the tokenizer comes from the cache.
  - Recommended before RAWEMA starts (hours away): compare the ws2 roberta-base snapshot file hashes with the /shared w25g cache, and record the blob sha (fae3e9c0) and revision (b3708341) in the deploy record.
- N2 (lane 0, 5090 node): CLAP comes from the 5090 host's /home default cache. This works because lane 0 is pinned to that node, and Stage 0 ran there. The only change on that node is the identical pylib copy.
- N3 (other paths): Audiobox snapshot, MusicCaps, M3 repo/venv, ACE-Step checkpoints, torch_hub and the metrics vendor are all under /shared. TEST_STATS (lane 1) is CPU-only statistics with no model load. Neither the P3 yamls nor ext/p3_*.py contain `/home` or `expanduser`.
- N4 (metadata only): the r2 calibration.json `gpu` will be null, because no clip is regenerated and no earlier calibration.json exists. The generating card (RTX 5070 Ti) is recorded in the archived FAIL STATUS. VALREF reuses its 19 already-written refs (e4_val_006 missing, min 18). Their sha256 is recorded fresh, but `meta.decode` will be empty for the reused clips.
- N5: the retries cover infrastructure only. If CAL_r2 FAILs a science gate (std < 1e-3 or nonfinite), S1 correctly stays stopped and needs a reviewed decision, not an automatic retry.
