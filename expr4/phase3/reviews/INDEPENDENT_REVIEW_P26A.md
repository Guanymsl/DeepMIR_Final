DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 717ec596ef7fa04320fda1f7cf704cc51bae0f8f93b79c22271900b004c68ab3 (425 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2
# Independent review: wave 26a (Expr4 Phase 3, 23 controller items), plan 58b19d2d

Result: zero BLOCKERs, 10 NOTEs. Paths are relative to `expr4/` unless prefixed `cand/` (= `phase24_candidate/`).
Reviewer had fresh context; ran no GPU work and changed no code. The only file written is this one.

## 0. Bundle / plan integrity (verified)
- `cand/reviewed/expr4_phase3_w26a_v1/SHA256SUMS`: sha256 717ec596…, 425 entries, all file hashes recompute. Each of the
  425 `expr4/` files matches the worktree byte for byte (CRLF-normalised). The rebuild after this review started changed
  only `tests/test_phase3_port.py`: the earlier bundle 15eb2f3b… differed from the worktree in that file alone, and every
  code file's mtime is older than the first build. `EXPECTED_P26A.json` names 717ec596….
- `cand/generated/26a/plan.json` sha256 58b19d2d…, base `cand/base/26a/plan.json` aad83f67… (= live). The diff is
  296 → 319 items. It adds exactly the 23 `e4x_P3_*` ids, removes none and changes none: no priority, lane, minutes or
  spec of any existing item is different. Top-level plan keys are unchanged. `ext/experiments/ORDER.json` is unchanged
  (59 entries). The spec's `order_add` adds exactly 23 `P3_*` prefixes.
- Item env is identical to the existing Phase 2 NFT item `e4x_P2_Q4_modern_highstrong_s42`, except for the per-item
  `ACESTEP_PROJECT_ROOT`. So the M3 server, venvs and checkpoints are unchanged.

## 1. Spec fidelity (math) — PASS
- Arms: `ext/p3_math.py:88-97`. z_k = (r−μ)/max(σ,1e-6) (`:59-60`), AB_raw = (z_CE+z_PQ)/2 re-standardised to z_AB,
  R0 = z_M3, R1 = (z_M3+z_AB)/2, R2 = min. Each is aggregated per clip before any advantage (`ext/p3_train.py:152-166`).
- Calibration: TRAIN split only, 200 prompts in train order, initial LoRA B=0 (`ext/p3_calib.py:53-58,78-80,84`), ddof 0,
  abort when std < 1e-3 or a score is nonfinite (`p3_math.py:63-85`). `load_calibration` refuses a file with problems
  (`ext/p3_reward.py:197-213`). Val and test data are never read by calibration.
- Advantage: per-prompt centring plus ONE population σ over all 16 rewards, denominator max(σ,1e-6)
  (`ext/estimators.py:36-54`, called at `ext/train_variant.py:798`). Unchanged NFT map with clip 5
  (`algorithms/diffusion_nft.py:26-29`). |A| ≤ √12 is checked every update (`p3_train.py:175-176`).
- Fixed config: `P3_OVERRIDES` (`p3_train.py:56-59`) gives LR 4e-5, c_ref 1, P4×G4×T4, 50 rounds, batch_std raw with
  floor 1e-6, EMA 0.99 with no warm-up, zero-signal skip. Formal `configs/expr4.yaml:32-43` gives 50 steps, shift 1,
  CFG 1, LoRA r8/α8 on q/k/v/o with init seed 42, bf16 autocast with fp32 master, AdamW .9/.999 wd .01, clip 1,
  constant schedule, old_decay_type 1. Seed 42 and 10 s are formal.
- Stages S1/S2/S3 = 5/25/50 (`p3_math.py:33`). Raw and EMA weights are saved at 5/10/20/25/30/40/50
  (`p3_train.py:232-264`).
- One recipe for all arms: `resolve_train` differs only in `ext.p3.arm` (`p3_train.py:529-542`; port test asserts the
  three configs are identical except the arm). No per-arm LR, reference, EMA or timestep setting exists.
- M3 is `reward.build_reward(cfg)`, unchanged (`p3_reward.py:190-194`). Audiobox: official package; the weights sha256
  `a5a3c241…d014e` is enforced (`p3_reward.py:31,75-77`); CE and PQ are taken by axis order CE,CU,PC,PQ, which matches
  `rm/audiobox_features.py:21`; eval mode, no grad.
- NFT loss scale: one backward per term with loss/(len(items)·t) = /64 (`algorithms/diffusion_nft.py:58`), one clip,
  one step, one `update_old`. EMA is updated only after a real step (`train_variant.py:751,879`) and is never the
  rollout policy (`algorithms/policy.py:139-144` `use_state`).

## 2. Fairness / ordering — PASS
- Gate semantics are confirmed in `cand/new/gates.py:811-817`: `after_ended` needs the dependency's latest attempt to be
  PASS or FAIL. A recorded item is never relaunched (`:663-664`).
- S2 and S3 use `after_ended` on all three previous stages. TEST_B0 needs all three S3 ended; TEST_R* need all S3 plus
  B0; B123 needs the three arm tests; STATS needs all five. So no test starts before every arm's training has ended, and
  the DAG is acyclic with every dependency present (checked by script).
- A stopped arm cannot resume: `P3_STOP.json` is refused at `p3_train.py:134-139`, and resume from scratch is refused at
  `:627-632`. Its tests report "stopped" with no substitute (`ext/p3_eval.py:288-293`). The other arms continue.
- Validation-selected checkpoint: read only from the arm's in-chain `p3_val_summary.json` `selection_final`
  (`p3_eval.py:294-306`), built from VAL records (`p3_train.py:502-515`). The rule matches prereg §7
  (`p3_math.py:217-234`). RAWEMA output is never read for selection, and no test number feeds anything upstream.

## 3. Code correctness — PASS
- Port: P prompts × G clips under one rollout policy, b-major seeds/timesteps/noise keyed (r,b,k)
  (`train_variant.py:813-889`).
  - F2: policy/config guard at `:1321-1355`.
  - F3: ported keys are in `known`.
  - F4: v1 plus ported keys raises (`:404`).
  - Every pre-port YAML (146 entries) resolves bit-identically (port test).
- R0 invariance (A1.5): tolerances 1e-5/1e-6 (`p3_math.py:40,128-145`). The check also compares against the trainer's
  own advantages and stops the item on violation (`p3_train.py:221-228`); verify re-checks it (`:612-614`).
  Float32 rounding (~2e-7) is far below the tolerance, so a false stop is not expected.
- A1.4 logging: per update, update-norm and raw/EMA drift (`p3_train.py:212-216`). Per checkpoint, ‖ΔW‖ and the
  gradient decomposition (`:255-259,323-375`), using autograd.grad with RNG and .grad restored. The reference-term
  reduction matches `tnft/objective.py:35-36`.
- Stop rules (§5, A1.3): nonfinite, silent 3-streak, bookkeeping, √12 bound, R0 invariance, and collapse on EMA at every
  val round plus raw at 25/50 (`p3_train.py:168-229,466-496`). Thresholds are at `p3_math.py:38-43`.
- Resume (A2.5): the calibration sha256 is inside `train.ext.p3`, so it is in the train fingerprint
  (`p3_train.py:535`). `Trainer.load_state_dict` refuses a fingerprint, code, data-lock or reference mismatch
  (`train.py:237-249`). The EMA state is required on resume (`train_variant.py:1049`). Test items re-derive the
  fingerprint and check the checkpoint META and the WEIGHTS sha256 (`p3_eval.py:90-102`).
- `reuse_formal: false` (`p3_eval.py:310-314`) forces B0–B2 regeneration on the arms' card (A2.2).
  `site_env` (`p3_reward.py:44-59`) is env-first, then `$EXPR4_ROOT/ext/phase3_site.json`; paths only.

## 4. Safety / data — PASS
- All 40 changed or new files were scanned: no credentials, usernames, host names or IPs. The largest file is
  `tests/data/p3_port_train_variant_resolution.json` at 76 KB of text; no binaries.
- The test split is used only by the TEST items; calibration uses TRAIN and validation uses VAL. Phase 2
  items/checkpoints are untouched; B3 is read-only through `ext_state`.

## 5. Resume / ops — PASS
- Lane 0 items: ≤48 GB, ≤8 CPUs, ≤105 min. Lane 1 items: ≤40 GB, ≤6 CPUs, ≤75 min. All are inside
  `EXPR4_BOUNDS` (`cand/new/gates.py:684`), seed 42, and ≥10 min.
- Stages resume from the latest complete checkpoint, with rows past it archived. Calibration and test generation are
  restartable from verified clips.

## 6. Tests — adequate
- Lab CPU, as reported by the coordinator: math 11, port 6, trainer 6, policy_v1 15, estimators 6, train_variant 14+1
  skip, all rc 0.
- Coverage is good for:
  - the math (√12 bound, invariance, aggregation order, selection, GQ);
  - the port (146-YAML parity, F2–F4);
  - the end-to-end 3-stage flow (counts, raw/EMA, identical init and seeds across arms, bit-identity of the
    diagnostics, stage-order refusal, eval items).
- Gaps: no test of `run_calibration` / `run_val_refs`, of the `P3_STOP` → later-stage refusal or "stopped" test path,
  or of an in-chain collapse stop. `test_full_batch_vs_microbatch_gradient` is a toy linear model and does not exercise
  `nft_update`. The loss/64 scaling is evident from the code instead.

## NOTES (none blocking)
- N1 (prereg §5 wording):
  - **Issue.** §5 says each stage "needs the previous stage to PASS". What is implemented is that the previous stage
    reached its end checkpoint with no `P3_STOP` (`p3_train.py:627-632`). So a stage that FAILs only its post-hoc
    `verify` (counts or log contiguity) still lets the next stage resume, and the arm's tests run normally.
  - **Impact.** The failure stays visible in the ledger.
  - **Optional hardening.** S2/S3 also require `ext/P3_<arm>_S{n-1}/STATUS.json` state PASS, and `p3_test` records
    the stage states.
- N2: deploy precondition. `$EXPR4_ROOT/ext/phase3_site.json` (Audiobox pylib/snapshot, MusicCaps folder) must exist
  before P3_CAL/P3_VALREF start. Otherwise they FAIL and S1 stays blocked (`after` = PASS). The chain stops; no results
  are wrong.
- N3: minutes are fixed before the S1 throughput is known (`IMPLEMENTATION_P3.md` §6, 3× estimate). If S1's
  `seconds_per_update_mean` is above about 3.5 min, S2 (90 min) and S3 (105 min) will time out. An arm that hits a
  timeout or other infrastructure FAIL is then reported "stopped" by its tests (reason None). Recovery needs reviewed
  `_r2` retries of the stage and the downstream tests. The run folder does resume from its latest checkpoint.
- N4: lane-0 VRAM with M3 server + Audiobox + ACE-Step + in-chain CLAP/PaSST evaluator is untested on the GPU (S1 is
  the real smoke). An OOM FAILs the stage and stops the arm; no results are wrong.
- N5: R0 scores Audiobox on every rollout (allowed by spec §5; costs time only). A nonfinite CE/PQ stops R0 as well.
  The rule is identical for all arms.
- N6: calibration runs on lane 1 (5070 Ti) and training on the 5090. Cross-card score differences are tiny, R0 is
  invariant to them, and this is documented in prereg §3.
- N7: priority 117 places Phase 3 after any not-yet-started lane-0 item with a lower number. A2.1 supersedes the
  "above not-yet-started Phase 2" phrase of prereg §10. This affects scheduling only.
- N8: `test_refs` reads `data/test.csv` `reference_path`, which is not yet run on the real tree (`p3_eval.py:237-249`).
  If it fails, every test item FAILs; no results are wrong.
- N9: an `after_ended` dependency that ends REVIEW/MISSING (an infrastructure crash) blocks its dependents with
  "needs a look". This is existing controller behaviour.
- N10: the first bundle (15eb2f3b) carried a stale `test_phase3_port.py` assertion. It is fixed in 717ec596, so record
  the deploy under 717ec596.
