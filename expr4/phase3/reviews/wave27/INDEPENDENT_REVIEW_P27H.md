DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 4505c30126a5bb3e8796ceaf8b195ed3334baf1f7718808cbf848e18cf49b6ed (735 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2

# Independent review: wave 27h (hold the 42 deferred items; v1 DDPO 152-155 -> 110-113; p24 hold_set)

Reviewer: a separate Claude agent. I did not write this wave. Everything was read-only:
- one read-only SSH connection to the live controller at 03:46:16Z;
- the dry run, re-run by me (it writes only to a WSL mktemp tree);
- my extra tests, run on a scratch copy of the candidate. Nothing in phase24_candidate/ was written except this report.

**Verdict: ADOPT, no blockers.**
- The plan changes exactly 42 `hold` fields and 4 `priority` fields. Nothing else changes, and the bytes and format are reproduced exactly.
- The p24 `hold_set` code is correct, and an empty hold_set behaves exactly as before.
- A held item cannot be submitted (main loop and resume path). Running and queued jobs and csi-umi-q4 are untouched.
- The holds can be released by a later `hold_set [reason, null]` wave, and the rollback script works.
- The V1D reorder is reasonable and matches the user's critical-path rule. Its cost is understated: P3E finishes about 2.2-2.9 h later, not "about 2 h" (N1).

## Blockers
None.

## Non-blocking findings

**N1. The P3E delay is about 2.2-2.9 h (central 2.8 h), not "about 2 h". V1D finishes about 7.7 h earlier. Total lane-0 work is unchanged.**

Measured runtimes (live results/*.json `elapsed_seconds`):

| Job | Runtime |
|---|---|
| P3E S5 | 67.8 / 67.8 / 68.3 min |
| P3E-type TEST | ≈9.4 min |
| CK S5 | 7.9 min |
| TEST_STATS | ≈1 min |
| v1 NFT formal | 42.1-43.5 min |
| v1 NFT smoke | 5.6 min |

The V1D yaml estimates are 10 min for the smoke and 55 min per formal run. The DDPO/NFT rollout ratio of 1.23 gives about 53 min. The project's own SCHEDULE_48H_20261221.md row 6 says about 2.9 h for the whole V1D chain.

I simulated lane 0 from t0 = the end of csi-umi-q4 (at the latest 06:28:33Z). The simulation uses one GPU, queue depth 2, 10-min cron ticks, Slurm FIFO, the real dependencies, plan order for priority ties, and holds skipped:

| smoke / formal (min) | Order | last P3E TEST ends | last V1D ends | lane 0 empty | busy |
|---|---|---|---|---|---|
| 10 / 53 | live (152-155) | t0+12.09 h | t0+15.10 h | t0+15.10 h | 14.90 h |
| 10 / 53 | 27h (110-113) | t0+14.90 h | t0+7.35 h | t0+14.90 h | 14.90 h |
| 6 / 43 | 27h | t0+14.33 h | t0+6.78 h | t0+14.33 h | 14.33 h |
| 10 / 55 | 27h | t0+15.00 h | t0+7.45 h | t0+15.00 h | 15.00 h |

- **Same remaining total: holds.** The same item set runs either way.
- **The new order fills the gaps.** In the live order, V1D's chain (smoke → s42 → s43/s44) leaves about 0.2 h of tick gaps at the tail. In the new order, P3E S5 jobs fill those gaps. The real sequence is interleaved, not "V1D all first": [2164] [2167] V1D_smoke, R1_s44_S5, V1D_s42, R2_s42_S5, V1D_s43, V1D_s44, then the remaining S5 and TEST jobs.
- **Tail risk.** If every V1D job ran to its Slurm limit (30 + 3×165 min), P3E would be delayed by up to about 8.75 h. A failed smoke or s42 stops the rest of the chain, which shortens the delay.

Please state the cost as about 2.5-3 h when reporting to the user or teammate.

**N2. The ws3 parallelism benefit is conditional on wave 27a, which is pinned to the same base plan.**
- 27a is not deployed. At 03:46Z the live plan was still 77cdc64f, and the last deploy was 27p (03:33:51Z).
- 27a's spec pins plan 77cdc64f. Once 27h is live, 27a's pins refuse, as designed. 27a then needs repin → rebuild → a new review on plan 21741c19.
- 27a's p24.py (lane-2 CLAP cache, the gates_neutral pending rule) and 27h's p24.py (hold_set) have diverged from the same 27p base. Merge them before the next wave that needs both.
- Without 27a, the gain is still real. V1D results arrive about 7.7 h earlier, along with the DDPO listening audio, because each formal job does its own r200 D100 EVD (P2_V1D_ddpo_formal_*.yaml).

**N3. Holds are strict, and releasing them means deploying a release wave.**
- Once the three tasks finish, lanes 0 and 1 idle until a release wave is deployed. This is the strict reading of 延後, which the 27p review (N1) left to the coordinator. Here it is chosen on purpose and recorded in the note.
- "releasable by the user (remove the hold)" has to be done with a wave, `hold_set {id: [<exact 214-char reason>, null]}`. A hand edit of plan.json breaks SHA256SUMS, and run.slurm's start check would then fail every job.
- I tested the release path: the key is removed, and the plan is byte-identical to the plan without the hold.
- **Rollback window.** rollback_phase24.sh refuses once any wave item has a trace. V1D_smoke will get a ticket at the first lane-0 free slot, about 68 min after 2164 starts. A later wave that changes plan.json also blocks it. After either, use a new wave instead of the rollback.
- **Controller end.** Held items never enter the ledger, so `finished` stays false until plan end. This is pre-existing behaviour, the same as with the existing holds (fair_long_pair_s43/s44, d1_gram).

**N4. Tool hardening (none of these is needed for this wave):**
- (a) neg_hold_set_27h.py passes on any SystemExit and does not check the reason. My extra cases do check the reason (below), and all refuse for the right reason.
- (b) There is no build-time refusal when a held item is a dependency (`after`, `after_ended`, `accept_from`, or the retry chain _r2.._r9) of an unheld, untraced item. That would strand the dependent silently. I checked this wave by hand: there are none, and no unheld item even mentions a held id.
- (c) There is no assert that `hold` and `priority` are not in `gates_after().EXPR4_ITEM_KEYS`. Today gates.py:687 excludes both, and all 551 item digests are unchanged base → new.
- (d) An item whose base hold is `""` cannot be targeted, because old must be null or non-empty. No such item exists.

**N5.** reviewed/expr4_phase3_w27h_v1 is the third byte-identical copy of the c5798f4 bundle. `diff -rq` against 27p's copy is empty, and w27p_src is clean at c5798f4. No item pins it, so it is clutter only, as with 27p N4.

**N6.** precheck prints the whole hold_set dict, about 10 KB per call and twice per deploy. This is log noise only.

**N7.** The new priorities 110-113 equal those of traced items (AR_dual/prop_d12_s43/s44, LR_hi_smoke). This is harmless: recorded items are skipped. No untraced lane-0 item other than V1D lies in 96-119, so V1D_smoke is the next lane-0 submission.

**FYI, outside this wave.** At 03:46Z, squeue %r again showed "InvalidAccount" for 2164, 2166 and 2167. The 27p review saw it at 03:27Z and saw it clear by 03:32Z. StartTimes are still set (06:28:33, 11:28:00, 22:35:03), so it is probably the same flapping. Worth a glance when csi-umi-q4 ends, to confirm 2164 actually starts.

## Evidence by check

### 1. p24 diff — PASS
- **Diff file.** p24_hold_set_27h.diff equals `diff -u p24_before_holdset.py p24.py`. p24_before_holdset.py and the deploy, wsl-deploy and rollback scripts are byte-identical to 27p's, which were reviewed.
- **Validation (load_spec).** hold_set must be a dict with e4x_-prefixed ID_RE keys, each value [old, new] of length 2. Each of old and new is null or a string with no surrounding blanks and 1-300 chars, and old != new. A missing key defaults to {}, so old specs still load.
- **make_plan.**
  - The base item must be unique and gate expr4, with `hold == old`. If old is null, the key must be absent: a present `"hold": null` or `""` is refused.
  - new = null deletes the key; otherwise the key is set.
  - The asserts strip only priority (priority_set ids) and hold (hold_set ids) and require everything else to be equal, including top-level keys. They also check each new value.
  - One item in both sets is handled, and both asserts hold.
- **EXPECTED.** Gains `hold_set`.
- **precheck.**
  - Refuses if EXPECTED hold_set differs from the spec.
  - Refuses any priority_set ∪ hold_set item with a job record, ticket, result or artifacts.
  - Re-runs under advance.lock and submit.lock (deploy_phase24.sh).
- **pending.** `ours` includes hold_set, so a Slurm job of a held item refuses the deploy.
- **rollback_check.** Covers hold_set.
- **check_holds.**
  - Loads HOME's advance and requires `advance.held(item) == "Held: <new>"`, or "" for a release, for every hold_set id.
  - It is called by both simulate and live-check, and returns [] at once when the hold_set is empty.
- **Empty hold_set.** Every new branch is a no-op, and the plan is byte-identical: the author's test, plus mine with a spec that has no hold_set key at all.
- **Author's tests.** I re-ran neg_hold_set_27h.py: 15/15 PASS.
- **My extra tests: 20/20 PASS.**

  Plan cases, 12/12 (make_plan / load_spec):
  - refused for the right reason:
    - base `"hold": null` with old null;
    - old/base mismatch;
    - duplicate id in the base;
    - hold value is a list;
    - hold_set value of length 3;
    - a whitespace-only reason;
    - an id with a bad character;
  - accepted:
    - reason change a → b;
    - release of an existing hold, which gives the base bytes exactly;
    - one item in both priority_set and hold_set;
    - an old spec without hold_set;
    - a reason with an internal newline (data only).

  Deploy-path cases, 8/8 (in WSL, on copies of live):
  - precheck refuses a held item that has a ticket, and one that has artifacts/;
  - pending refuses a queued Slurm job of a held item, and allows the real queue: 2164 PENDING, 2162 RUNNING > 2 min, csi-umi-q4 ignored;
  - rollback_check refuses once a held item has a result;
  - check_holds gives 0 failures on the generated plan, flags all 42 on the base plan, and flags one hold emptied to "".

### 2. Plan diff — PASS
- **Base plan.** base/27h/plan.json is byte-identical to live/plan.json, both 77cdc64f. The cluster still had 77cdc64f at 03:46:16Z.
- **Generated plan.** generated/27h/plan.json is 21741c19, which equals EXPECTED new_plan_sha256. The dry run's new-plan reproduced it.
- **Structure.** Both plans have 551 items in the same id order. Top-level keys and values are identical, and existing keys keep their order.
  - Exactly 46 items differ.
  - In 42 of them, only `hold` is added (absent → the reason string). This set equals the spec's hold_set, which equals 27p's priority_set: XM 6, REG 17, RUB-full 4, RSF s44 6, RSL 9; 27 on lane 0 and 15 on lane 1; priority 900-996.
  - In 4 of them, only `priority` changes, 152/153/154/155 → 110/111/112/113.
  - No item is in both sets.
- **Bytes.** The format is indent 1, ensure_ascii False, no trailing newline, the same as the base.
  - Line counts go from 26304 to 26346.
  - The diff is 46 removed lines (42 `}` and 4 priority lines) and 88 added lines (42 `},`, 42 `"hold": …` lines appended as the last key, and 4 priority lines).
- **Digests and holds.** e4_item_digest is unchanged for all 551 items. The pre-existing holds (fair_long_pair_s43/s44, d1_gram_s45_A6_2560) are unchanged.

### 3. Hold semantics and safety — PASS
- **How the controller treats a hold.** In live advance.py, held() is defined at lines 142-145.
  - Main loop (411-416): `reason = reason or held(item)`. If set, the gate is recorded and the loop continues, before the budget check, eligibility and launch.
  - Resume path (391-396): the same check runs before a bounded resume.
  - So a held item is never submitted. eligibility() does not read `hold`, which is why simulate reports 127/127 identical decisions while check_holds confirms 42/42 held.
- **No held item has started.** Live at 03:46Z, none of the 42 had a ledger job, ticket, result or artifacts.
- **Nothing that depends on a held item is stranded.** No unheld, untraced item depends on a held item, directly or through a retry chain.
- **Jobs and the Slurm queue are untouched.**
  - squeue at 03:46Z: 2164 R0_s44_S5, 2167 R1_s43_S5 and 2166 CK_R0_s43_S5 PENDING; 2162 RSF_p8bstd_s43 RUNNING (s43, not held); 2152 csi-umi-q4 RUNNING on <ws-node>.
  - Their plan rows are unchanged, and run_job reads only its own item (run_job.py:1054).
  - plan.json and SHA256SUMS are renamed back to back, the same as earlier no-code waves.
  - No scancel or sbatch is called by p24 or the scripts.
  - csi-umi-q4 has no tnft-post10- prefix, so the pending policy ignores it. Lane-0 queue depth, queue mode and nice are unchanged.
- **Release.** A later `hold_set [reason, null]` wave works (tested). Held items stay untraced, so its precheck passes. The dry-run rollback restores "before" with SHA256SUMS OK; see N3 for the window.
- **Dry run, re-run by me: PASS.**
  - precheck, verify-items (0 items, 4 skipped) and pending all PASS;
  - simulate: 127/127 identical decisions and 42/42 holds as specified;
  - fake activation produced plan 21741c19, and live hold showed 42/42;
  - a duplicate deploy was refused ("not this wave's pins");
  - rollback-check PASS, then restore gave state "before" with SHA256SUMS OK.

### 4. V1D reorder — PASS (see N1, N2)
- **Dependencies.**
  - V1D_smoke: P2_V1_smoke_5090 PASS, and P3X_TEST_R0/R1/R2_s44 PASS (prereg Gate F barrier). The live gate says "Dependencies passed; data LOCK pinned", so it is ready now.
  - formal_s42 needs the smoke, plus V1_smoke_5090 and V1_base_evd, both PASS. formal_s43/s44 need formal_s42.
  - So the chain becomes ready step by step, and the simulation models that.
  - PHASE2X_V1DDPO_PREREG.md §6 asks only for the barrier, not for P3E to finish first.
- **Lane and limits.** Lane 0, 30 + 3×165 min Slurm limits, queue mode. The budget is not binding: max_minutes is 1e6 and 37264 min are reserved.
- **Critical path.**
  - In the new order, the overall end of the three tasks is P3E TEST → TEST_STATS (about 1 min).
  - In the old order it was V1D s44 → (27a) V1C_TEST_DDPO_s44 → V1C_STATS_DDPO → human listening.
  - So the reorder shortens the overall finish and puts the work with the human-dependent downstream first. That is what 「排程看整體完成時間與依賴(短的下游依賴人工的工作優先)」 asks for.
- **No conflict with explicit instructions.** Both P3E and V1D are among the three named tasks. Nothing is stopped or cancelled. csi-umi-q4 is untouched. The deferred items are only held, with settings, reviews and results kept.
- **Should the reorder be removed?** No.

### 5. Spec — PASS
- **Hashes.**
  - The spec sha256 is 60f32f6e…, which equals EXPECTED spec_sha256.
  - All 8 live_sha256 pins equal the live snapshot (taken about 03:36Z) and the cluster at 03:46:16Z: plan 77cdc64f, SHA256SUMS 21dc8e4b, advance 0a253ff5, gates bc6050df, run_job 8a55dadc, run.slurm d0cb8d56, resource_guard 46dd4ca2, handoff 8dee0bce.
  - On the cluster, HOLD and DONE were absent and ENABLED was present. The 27h bundle and report were absent.
- **Live code.** new/gates.py equals live, code_after equals the pins, changed_code is [], and plan_set is {}.
- **Diff against the 27p spec.** Only wave, bundle, expected, report, base_plan, previous, note, the two live pins, priority_set and hold_set differ.
- **Bundle.** It verifies against its own SHA256SUMS (735 files plus SHA256SUMS) with no bytecode. The manifest is 4505c301…
- **Note.** Accurate. The one caveat is that "run in parallel with the P3E tail" for V1C test100 assumes 27a is rebuilt and deployed (N2).
- **math / literature / dataset: PASS.** No experiment configuration, code or data changes. The LOCK pin is checked by precheck.

**Not verified:**
- advance.main() was not executed; hold handling was checked by code inspection plus check_holds.
- The live per-item review files were not re-read. Digests are unchanged, and 27p verified 42/42.
- The V1D runtimes are estimates, because no V1D job has run yet.
