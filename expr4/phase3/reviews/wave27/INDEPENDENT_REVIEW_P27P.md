DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 4505c30126a5bb3e8796ceaf8b195ed3334baf1f7718808cbf848e18cf49b6ed (735 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2

# Independent review: wave 27p (priority only; 42 untraced XM / REG / Rubric-full / RSF / RSL items +750)

Reviewer: a separate Claude agent. I did not write this wave. Everything was read-only. I ran read-only SSH queries on
the live controller at 03:27Z and 03:32Z, and re-ran the dry run (it writes only to a WSL mktemp directory).

**Verdict: ADOPT, no blockers.**
- The wave is exactly what it claims: 42 priority fields change, nothing else.
- It is safe for running and queued jobs and for csi-umi-q4. Rollback works.
- Compared with the live plan it is a strict improvement for the three user tasks.
- It is a soft deferral, not a hold. See N1: a follow-up hold wave is recommended for at least the long items.

## Blockers
None.

## Non-blocking findings

**N1. Semantics: a priority change is not a hold. Deferred items still fill idle slots.**

At 03:27Z, 13 of the 42 items already had "Dependencies passed" in the live gates:
- lane 0: XM_nft_s42, XM_ddpo_s42, REG_smoke, RUB_smoke_full;
- lane 1: RSF_{base,pooled,lr3e4,cref1e3,ts39,p8bstd}_s44 and RSL_{lr3e4_c1,lr3e4_c1e2,lr2e4}_s42.

Why this matters:
- The controller does not preempt. Each lane holds at most QUEUE_DEPTH = 2 jobs (advance.py:34, 281-284), and every node has one GPU (sinfo: gpu:1) with Slurm FIFO.
- So a kept item that becomes ready after a deferred item has taken a slot must wait. The wait is the running job's remaining time plus the whole queued job.

Measured runtimes (results/*.json `elapsed_seconds`):

| Job | Runtime |
|---|---|
| RSF base_s43 / cref1e3_s43 | 26–27 min |
| RSF ts39_s43 | 78 min |
| RSF p8bstd_s42 | 161 min (9650.9 s) |
| RUB ema09_s43 | 33 min |

The 1200 minutes for p8bstd in the plan is only the Slurm time limit. Slurm's StartTime estimate of 22:35Z for the pending CK_R0_s43 (2166) is based on that limit. It is not a forecast: p8bstd_s43 started at 02:35Z and should end around 05:15Z.

Expected extra wait for a P3E CK, TEST_STATS or MATCHED item on lane 1:
- typically under 1 h;
- realistic worst case about 4 h (p8bstd_s44 running with ts39_s44 queued);
- tail case up to the 20 h limit, if p8bstd_s44 runs abnormally long.

Where the damage can land:
- Lane 1: nothing on lane 0 depends on a CK, so the damage is limited to the end of the P3E chain (the last CK items, TEST_STATS s42/s43/s44 and MATCHED).
- Lane 0: the deferred items sit behind 7 ready P3E_R*_S5 items, 2 queued P3E_R* jobs, 12 P3E TEST items and V1D. So they cannot start for roughly a day. After that they can delay P3E TEST or V1D formal items in the same way. The longest is RUB_full_pilot25_s42 (375 min limit; it needs smoke_full first).

Compared with the live plan, the wave still helps:
- Without it, XM_s42 (150/151) would run before v1 DDPO V1D (152-155) on lane 0.
- Without it, RSF_base_s44 (229) would run before Rubric s44 (230-232) on lane 1.
- The first real difference comes at the next lane-1 free slot with no CK ready, estimated around 07:15Z: Rubric r32a64g_s44 starts instead of RSF_base_s44.

Does it match the user's 「延後」?
- Yes, if 延後 means "behind the three tasks, keeping settings and results". The note says this honestly.
- No, if it means "do not run until the three tasks finish".

**Recommendation:** yes, a later wave should use the per-item `hold` field.
- Hold at least the long fillers: RSF_p8bstd_s44, RSF_ts39_s44 and RUB_full_pilot25_s42. Hold all 42 if 延後 is read strictly.
- Item reviews do not pin `hold`. gates.py:687 says "pinned by the review (not priority / hold)", so the 26x reviews and digests stay valid.
- advance.held() (advance.py:142-145) defers an item that has a hold string. Removing the field releases it.
- p24.py has no `hold_set` yet. It needs one modelled on `priority_set`:
  - untraced items only;
  - the exact old value must match;
  - an assertion that only that field changed;
  - negative tests;
  - its own review, because it is a tool change.
- Trade-off: holds leave lane 1 idle between CKs (about 3 h idle for every 5 h lane-0 R item). Under the user's critical-path rule, holding only the long items is a reasonable middle ground.

**N2. Rubric capacity s44 is kept.**
- The items are r32a64g / k40s3 / ema09, all ready. Limits are 165/150/180 min; real runtime is about 33 min.
- They are not one of the three tasks, and they are not in the user's defer list. Keeping them follows the literal instruction.
- They will be the first lane-1 fillers. Whether to keep them is the coordinator's call.

**N3. Rollback has a time window.**
- `rollback_check` (p24.py:784-793) refuses once any of the 42 items has a record, ticket, result or artifact.
- So once a deferred filler starts, the script refuses. The recovery is then a new priority wave, not a rollback.
- A later wave that changes plan.json also blocks this rollback ("roll that back first").
- Rollback deliberately leaves HOLD set, so ticks stop until someone removes it.

**N4. The deploy installs a duplicate bundle.**
- It adds reviewed/expr4_phase3_w27p_v1, a byte-identical copy of the 26m bundle (735 files), on the live controller.
- No item pins it. This is clutter only, and the same pattern as 26m.

**N5. One phrase in the note is slightly strong.**
- "every kept item … is launched first" is true only when both items are ready at the same tick.
- The note's next sentence gives that caveat, so the note is accurate overall.

**FYI, outside this wave.**
- At 03:27Z, squeue %r showed "InvalidAccount" for the three pending jobs. By 03:32Z it showed None/(None), and scontrol showed Reason=None with planned start times. It was transient.
- Slurm accounting is disabled, so sacct does not work.

## Evidence by check

### 1. Plan diff — PASS
- **Base plan.** base/27p/plan.json is byte-identical to live/plan.json (sha afd14a24…). The cluster still had afd14a24 at 03:27Z and 03:32Z.
- **Generated plan.** generated/27p/plan.json has sha 77cdc64f…, which equals EXPECTED new_plan_sha256. The dry run's `new-plan` reproduced it.
- **Structure.** Both plans have 551 items, the same id order, the same key order in every item, and identical top-level keys and values.
  - Exactly 42 items differ, and in each one only `priority` differs.
  - The changed set equals spec priority_set and EXPECTED priority_set.
  - Every change is old+750, and every new value is ≤ 999 (maximum 996).
- **Bytes.** Both files are 877544 bytes and 26303 lines.
  - Exactly 42 lines differ, all of them `"priority": N` lines (3 digits to 3 digits).
  - The format (indent 1, ensure_ascii False, no trailing newline) re-serializes byte for byte.
- **Relative order.**
  - Lane 0: 27 items, 150-213 → 900-963, order kept.
  - Lane 1: 15 items, 229-246 → 979-996, order kept.
- **No collisions.** The highest non-deferred priority is 155 on lane 0 and 232 on lane 1. No other item is in 900-999.

### 2. Selection — PASS
- **Search.** A case-insensitive search of plan ids for XM|REG|RUB|RSF|RSL finds 71 items.
  - All 42 untraced ones are selected, except the three Rubric capacity s44 items, which are intentionally kept.
  - The other 29 are traced: PASS or FAIL, or ATTEMPT for RSF_p8bstd_s43.
- **Family counts.**

  | Family | Items | Members |
  |---|---|---|
  | XM | 6 | nft/ddpo × s42/s43/s44 |
  | REG | 17 | smoke, ckpt_diag, 5 arms at s42, 2 rep gates, 8 at s43/s44 |
  | Rubric full pilot | 4 | smoke_full, base4030_5090, full_pilot25_s42, full_gate |
  | RSF | 6 | the s44 items |
  | RSL | 9 | — |

  Total: 42.
- **Nothing missed.** The only other family candidate is the yaml P2X_RUB_full_lr1e4_s42. It is not in the plan (EXPECTED skipped: no ORDER entry), so it cannot run.
- **No traces, checked live at 03:27Z for all 42.** No state.json job, no tickets/, results/ or artifacts/ entry, and no output folder under expr4/controller or expr4/ext.
- **Review pins.** All 42 live reviews are "Claude-independent" ADOPT with no `priority` field.
  - e4_item_digest is unchanged for all 42, and it equals each live review's item_sha256 (42/42).
  - No review anywhere in the plan carries `priority` or DEFER/REJECT, so advance.priority() overrides nothing and the plan priority applies.
- **Kept items are untouched:**
  - every P3E_* item, including the ATTEMPT jobs 2164, 2166 and 2167;
  - RSF_p8bstd_s43 (2162, RUNNING);
  - P2_V1D_*;
  - Rubric capacity s44;
  - AR2, Q4 u600 and LR. These three are blocked anyway: each needs a reviewed rep-gate retry.

### 3. Safety — PASS
- **No Slurm calls.** The deploy and rollback scripts and p24.py contain no scancel, sbatch, scontrol or kill. Nothing is cancelled, resubmitted or duplicated.
- **What a job reads.** `priority` is used only to sort items in advance.py (lines 128-139, 385). It is not in EXPR4_ITEM_KEYS, the ticket payload, the launch request, gates.py or run_job.py.
- **Running and queued jobs.** Their plan rows are unchanged. The run.slurm SHA256SUMS check sees a consistent plan.json row because the two files are renamed back to back, the same mechanism as every earlier no-code wave.
- **Pending-job policy.** controller_code_change is false.
  - Live at 03:32Z, 2164, 2166 and 2167 are PENDING with an ATTEMPT record and a ticket with expr4.queue = true, so they are allowed.
  - 2162 has been RUNNING for 57 min, so it is skipped under the 23c rule.
  - The 42 items are in "ours" and have no Slurm job.
- **csi-umi-q4.** Job 2152 runs on <ws-node> until its limit at 06:28Z.
  - It does not have the tnft-post10- prefix, so the policy ignores it and the deploy never touches it.
  - The wave does not change lane-0 queue depth, queue mode or nice, so the controller interacts with it exactly as before.
- **Live pins.** At 03:27Z all 8 spec live_sha256 values matched the cluster. HOLD and DONE were absent, and ENABLED was present.
- **Dry run, re-run by me: PASS.**
  - precheck PASS (42 items, no traces);
  - verify-items PASS (0 items, 4 skipped);
  - pending PASS;
  - simulate gave 127 identical decisions out of 127;
  - fake activation produced plan 77cdc64f;
  - a duplicate deploy was refused ("not this wave's pins");
  - rollback-check PASS, then restore gave state "before" with SHA256SUMS OK.

### 4. Semantics — PASS (with N1)
- **Nothing is removed.** No item is removed or held, and the item count stays 551.
- **Deferred items can still run.** They run when nothing kept is ready on their lane: the selection loop goes through `sorted(plan["items"], key=priority)` and launches the first eligible item while there is a free slot.
- **Risk.** It is quantified under N1. The answer to "can RSF_p8bstd_s44 block a later P3E CK / STATS?" is yes, but not by preemption. It happens when p8bstd_s44 holds one of the two lane-1 slots at the moment the CK becomes ready. The realistic cost is about 161 min plus whatever is queued; the tail cost is the 20 h limit.
- **Recommendation.** Use a hold_set wave next; see N1.

### 5. Spec consistency — PASS
- **Hashes.**
  - spec sha 511f5224… equals EXPECTED spec_sha256.
  - live_sha256 (8 files) equals the live snapshot and the cluster.
  - p24.py and the deploy, wsl-deploy and rollback scripts are byte-identical to 26m's.
  - new/gates.py equals the live gates.py (bc6050df…).
  - code_after equals the live pins, and changed_code is [].
- **Bundle.**
  - reviewed/expr4_phase3_w27p_v1 checks against its own SHA256SUMS: 735 files plus SHA256SUMS, no bytecode.
  - Its manifest is 4505c301…, byte-identical to 26m's bundle (diff -rq is empty).
  - The source worktree w27p_src is clean at c5798f4.
- **Diff against the 26m spec.** Outside note and priority_set, the 27p spec differs from 26m's only in wave, bundle, expected, report, base_plan, previous and the two live pins (plan.json and SHA256SUMS = 26m's post-deploy values).
- **Note.** Accurate: the ranges, the count of 42, relative order kept, no remove or hold, priority not pinned (EXPR4_ITEM_KEYS), and the rebuilt c5798f4 bundle that no item pins. See N5 for one slightly strong phrase.
- **math / literature / dataset: PASS.** No experiment configuration, code or data changes, and the LOCK pin (9564152b…) is checked by precheck.
- **resume: PASS.** Rollback is tested, and any deferred item can be restored or re-prioritised by a later priority wave because no ledger is edited.
