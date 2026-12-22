DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 4505c30126a5bb3e8796ceaf8b195ed3334baf1f7718808cbf848e18cf49b6ed (735 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2

# Independent review: wave 27r (release the 27h hold on 39 of 42 deferred items; 3 long items stay held)

I am a separate Claude agent and did not write this wave. Everything was read-only:
- two read-only SSH connections to the live controller, at 04:34:43Z and 04:43:40Z;
- the author's dry run, re-run by me (it writes only to a WSL mktemp tree);
- my own checks on scratch copies, including a discrete-event model of lanes 0/1.
Nothing in phase24_candidate/ was written except this report.

**Verdict: ADOPT, no blockers.** The plan change is exactly what the spec says: 39 `hold` keys removed, nothing else. It is safe for running and queued jobs, and the rollback works. In the expected timeline, no end point of the three tasks moves. Before deploying, read N1: 27r and 27a are pinned to the same live plan, so the deploy order matters.

## Blockers
None.

## Non-blocking findings

**N1. Deploy-order conflict with 27a/27b. Recommendation: deploy 27a, then 27b, then a repinned 27r.**
- 27r and 27a (`tmp/expr4_phase3_wave27a|27b/phase24_candidate/p25_spec_27a.json`) both pin live plan 21741c19. 27b pins the post-27a plan df359493. Whichever wave deploys first makes the other's pins refuse. That failure is safe, but it costs a repin, a rebuild and a new review.
- **If 27r goes first:**
  - 27a and 27b both need repin, rebuild and re-review.
  - A 27a deploy waiter started on the old pins would loop silently. deploy_waiter_phase24.sh treats state "unknown" as "wait" until its 48 h expiry.
  - Meanwhile ws3 stays idle, against 「不要讓她空轉」. P3EL listening audio (critical path), V1C and V1E are delayed.
- **If 27a goes first:** only 27r needs repin, rebuild and re-review. That is cheap, because the hold_set "old" values do not change.
- **Holding 27r back costs almost nothing:**
  - Without 27r, lane 1 already has work until about 07:05Z: 2162 until about 05:16Z, CK_R0_s43 and CK_R1_s42, then the three unheld live fillers RUB_r32a64g/k40s3/ema09_s44 (230-232, about 95 min measured).
  - 27r's first lane-1 filler would not start before about 06:37Z, and its first lane-0 filler not before about 21:20Z.
- **Cluster state at 04:43:40Z:** there is no `controller_deploy/p24_27a*`, `p24_27b*` or `p24_27r*` folder, and no waiter is running.
- If 27r is deployed first anyway, repin 27a and 27b before starting any waiter.

**N2. The released items run as fillers *during* the three-task window, not after it. The three tasks keep strict priority.**
- The note says the items fill a lane only when "nothing from the three tasks is ready". That is true per lane and per tick: advance.py:385 iterates `sorted(plan["items"], key=priority)`.
- On ws2, however, the 13 lane-1 releases (RSF s44 base/pooled/lr3e4/cref1e3 and the 9 RSL) are expected to run about 06:37-13:10/13:26Z. That is in the middle of the P3E window, which ends at about 21:30Z without 27b and about 23:50Z with it.
- The 26 lane-0 releases (XM, REG, RUB smoke_full/base4030/full_gate) cannot start before the last P3E TEST is submitted (see N4).
- So 「延後」 here means "lower priority", not "later in time". Say so in the user report (see section 3).

**N3. The XM/REG/RSL/RUB-full runtimes are not measurements of these items.**
- None of these 39 items has ever run on this controller.
- **RSF s44 is measured:** 8 siblings (base/pooled/lr3e4/cref1e3 × s42/s43) took 1571-1628 s, i.e. 26.2-27.1 min.
- **Analogous measured 5090 runs, 200 updates with EVD:**
  - NFT formal: 37.1-38.4 min (VAR_nft_formal_s42_5090_rep2/3)
  - REF dose: 36.7-37.1 min
  - DDPO kl02/lr3e4/b04: 39.7-42.5 min
  - So XM and the REG arms are more likely about 37-42 min than "34-36" and "28-30". The yaml estimates are XM 51 and REG arms 42.
- **Smoke and control jobs:** the yaml estimates are REG smoke 25, RUB smoke_full 25 and base4030 12. RUB_base4030_ws2 FAILed after 3.4 min (job 2100).
- RSL has never run, so 26.6 min is an analogy.
- No conclusion below changes. The worst-case bound for lane 0 becomes about 75-85 min instead of about 70.

**N4. Selection and delay. Expected delay to every three-task end point: 0 min. Worst cases are bounded as below.**

Ready if released now:
- lane 0: XM_nft_s42, XM_ddpo_s42, REG_smoke, RUB_smoke_full;
- lane 1: RSF_base/pooled/lr3e4/cref1e3_s44, RSL_lr3e4_c1/c1e2/lr2e4_s42.

Ready later, through their chains:
- REG: 5 s42 arms → ckpt_diag and 2 rep gates → 8 s43/s44 arms;
- XM s43/s44 (after XM s42 passes);
- RUB base4030 (after smoke_full);
- RSL s43/s44 ×6 (after the matching s42);
- RUB_full_gate never runs while pilot25 is held.

Model setup (scratch `sim.py`):
- one GPU per lane;
- queue depth 2 and max_active 4;
- cron ticks at :07/:17/…;
- Slurm FIFO, the real dependencies of the generated plan, and plan order for priority ties;
- 2162 ends at 05:16Z; csi-umi-q4 ends at its 06:28:33Z limit (also tried 05:35Z);
- measured P3E runtimes: S5 68, TEST 9.4, CK 7.9, STATS 1;
- both the author's and the yaml runtimes for the fillers;
- with and without 27b's V1E (lane 0, 114-117) and FIGS (lane 1, 84) present from now.

| End point | Held (live) | 27r | Δ |
|---|---|---|---|
| last P3E TEST (lane 0) | 21:23Z / 23:44Z with 27b | same | 0 |
| P3E TEST_STATS s44 (lane 1) | 21:28Z / 23:48Z | same | 0 |
| P3E MATCHED | 17:35Z / 19:54Z | same | 0 |
| V1D s44 | 13:49Z / 11:46Z | same | 0 |
| V1E s44 (27b) | – / 13:55Z | same | 0 |
| FIGS_P3E (27b) | – / 23:59Z | same | 0 |

- Δ = 0 in all 8 combinations of csi end, runtime profile and 27b presence.
- **Why lane 1 is unaffected at the end.** The 13 lane-1 fillers are used up by about 13:10-13:26Z. TEST_STATS, MATCHED and FIGS_P3E arrive at least 4 h later.
- **Why lane 0 is unaffected.**
  - 7 P3E S5 are ready now, and each seed's 4 TESTs become ready when that seed's last S5 ends.
  - So lane 0 has no tick with a free slot and no ready three-task item until the last P3E TEST has been submitted: about 21:17Z without 27b, about 23:44Z with it.
  - The first lane-0 filler can only start then.
- **CK checkpoints are delayed but not on the critical path.** Individual CKs start 18-45 min later than with the holds (CK_R0_s44 +23, CK_R1_s43 +41, CK_R1_s44 +23, CK_R2_s42 +18). No plan item depends on any P3E_CK_*_S5 (checked over all 551 items).
- **FIGS_V1C (27b)** follows V1C_STATS_DDPO on ws3, after V1D s44 at about 11:46Z, so it may land inside the lane-1 filler window. It then waits at most about 54 min (2 × 27). FIGS_V1E and FIGS_P3E land after the window.
- **Worst-case bounds** (no preemption, depth 2):
  - lane 1: an item that becomes ready while both slots hold fillers waits for the rest of the running filler plus the queued one. That is at most about 2 × 27 = 54 min. If both fillers ran to their 150-min Slurm limits, it is 300 min.
  - lane 0: P3E S5/TEST, V1D, and V1E if 27b is deployed before the P3E tail: 0.
  - lane 0, items that arrive after the tail (a late 27b, or `_rN` retries of failed three-task jobs): at most 2 fillers. That is about 75-85 min with analogous runtimes (about 70 with 35 min) and 297 min at the Slurm limits (XM 153 + 144).
  - ws3: no deferred items.
    - Pre-27a: max_active 4 equals lanes 0+1 at depth 2. ws3 has no ready e4x item.
    - Post-27a: max_active 5, and lane 2 holds at most 1 job in its strict chain, so it always has a slot.

**N5. Keeping the 3 long items held is reasonable but conservative. No other item needs a hold.**

Releasing all 3 as well also gives Δ = 0 on every end point in the model:
- lane-1 fillers end at about 17:24Z instead of 13:09Z;
- the worst CK wait is 93 min;
- lane-1 idle time between now and TEST_STATS falls from 9.5 h to 5.6 h (it is 15.3 h with the holds).

The holds are justified by the Slurm-limit tails, not by expected runtime:
- **RSF_p8bstd_s44:** measured 160.8 min (s42), but the limit is 1200 min. A long run could still cross TEST_STATS. Keep it held.
- **RUB_full_pilot25_s42:** limit 375 min, on lane 0. It could only start after the P3E tail, so holding it only protects late lane-0 arrivals. Keeping it held is fine.
- **RSF_ts39_s44:** measured 75.5-77.6 min, limit 480 min. Released now, it would run at about 08:30Z. Even at its full limit it would end around 16:30Z, before the earliest TEST_STATS (about 21:00Z). Releasing it now carries essentially no end-point risk. This is optional.

Every other released item has a limit of at most 153 min and an expected runtime of at most about 42 min, and the lane-0 ones cannot start before the P3E tail. The one exposure is lane-0 arrivals after the tail (N4). If a three-task retry or a late V1E wave is deployed after about 21Z, consider re-holding the not-yet-started lane-0 fillers in the same wave.

**N6. Rollback window.**
- rollback_phase24.sh refuses once any hold_set item has a trace, or once plan.json changes after the wave.
- The first ticket is expected at about 06:37Z, for RSF_base_s44 on lane 1. A 27a deploy would also close the window.
- After that, re-hold untraced items with a new `hold_set [null, reason]` wave.

**N7. Minor clutter, the same as 27h N5/N6.**
- reviewed/expr4_phase3_w27r_v1 is byte-identical to the 27h copy (`diff -rq` is empty), and no item pins it.
- precheck prints the whole 39-entry hold_set dict (about 10 KB) twice per deploy.

**N8. Context: the live plan already has lane-1 fillers.**
- RUB_r32a64g/k40s3/ema09_s44 (priority 230-232) are unheld and ready, with 37.1/24.9/32.8 min measured on their s42/s43 siblings.
- The user deferred "Rubric full pilot", not these ablation seeds, so they are outside the 42.
- 27r's lane-1 items queue behind them.

## Evidence by check

### 1. Plan diff — PASS
- **Base and generated plans.** base/27r/plan.json = live/plan.json = 21741c19. The cluster still served 21741c19 at 04:34:43Z and 04:43:40Z. generated/27r/plan.json = 02bb0651 = EXPECTED new_plan_sha256, and the dry run reproduced it.
- **My independent diff:**
  - Top-level keys and values are identical. Both plans have 551 items in the same id order.
  - Exactly 39 items differ, and each differs only in `hold`: the key is absent in the new plan.
  - The changed set equals the spec hold_set. Every base hold equals the spec's "old" value, and every 27r "old" equals 27h's "new" value.
- **Still held:**
  - the 3 kept items, with priorities 939/986/987 and the 27h reason unchanged;
  - the pre-existing fair_long_pair_s43/s44 and d1_gram_s45_A6_2560.
- **Bytes.**
  - Both files reproduce as `json.dumps(indent=1, ensure_ascii=False)` with no trailing newline.
  - The text diff is 78 removed lines (39 `"hold": …` and 39 `},`) and 39 added lines (`}`), with nothing else.
  - `e4_item_digest` is unchanged for 551/551 items, and gates.py:687 excludes priority and hold.
- **No priority override.** p24 review JSONs never carry `priority` (p24.py:940-950). 27p verified that all 42 live reviews are Claude-independent ADOPT without `priority`. So advance.priority() returns the plan priority, 900-996, for every released item.

### 2. Selection / delay — PASS (N2-N5)
See N4 and N5. Measured runtimes come from the cluster's results/*.json `elapsed_seconds` at 04:34Z and 04:43Z.

### 3. User instructions
- **The instructions in play:**
  - 「延後尚未開始的 XM、REG、Rubric full pilot、RSF/RSL，保留設定及既有結果」 and 「集中完成三項」;
  - newer: 「全部授權你部署 然後自主推進 多利用實驗室的gpu 不要讓她空轉」.
- **Consistent, and not a violation of an explicit instruction:**
  - 延後 means postpone, not cancel. The three tasks keep strict priority on every lane, and their modelled end times do not move.
  - Settings are kept: no yaml, item spec or digest changes.
  - Existing results are untouched. New runs write to their own `ext/<ID>/`.
  - The newest instruction explicitly asks for GPU use and autonomous deployment.
- **The risk that the user reads this as going against 「延後」 is real, moderate:**
  1. 「全部授權你部署」 was a reply to the 27a/27b schedule message. "全部" most naturally means those waves, so lifting 延後 is an inference from 「不要讓她空轉」.
  2. On ws2, 13 deferred jobs run today, about 06:40-13:20Z, during the three-task window and not after it (N2).
  3. Each CK checkpoint starts about 20-45 min later.
- **Recommendation for the next user report.** State plainly:
  - which 39 items were released and that they use only otherwise idle GPU time;
  - that the three tasks keep priority and their ETAs are unchanged;
  - that 3 long items stay held;
  - that any not-yet-started item can be re-held on request.

### 4. Safety — PASS
- **Live state.** At 04:34:43Z, none of the 42 items had a ticket, result, reviewed copy, artifact or log. HOLD and DONE are absent from after10, and remote-controller-v1 has DONE and ENABLED.
- **squeue at 04:43:40Z:**
  - 2164 R0_s44_S5, 2167 R1_s43_S5 and 2166 CK_R0_s43_S5 PENDING;
  - 2162 RSF_p8bstd_s43 RUNNING 2:08, not held because it is s43;
  - 2152 csi-umi-q4 RUNNING on <ws-node>.
- **Jobs are untouched.**
  - The rows of queued items are unchanged, and run_job re-reads only its own item.
  - plan.json and SHA256SUMS are renamed back to back, the same as earlier no-code waves.
  - No sbatch or scancel is issued.
  - csi-umi-q4 has no tnft-post10- prefix and is ignored.
- **Pending policy with the real 04:34Z rows**, on a scratch copy with queue tickets:
  - PASS, allowing 3 queued e4x; 2162 RUNNING > 2 min and csi-umi-q4 pass through.
  - Refused for the right reason: a queued Slurm job of a released item (XM_nft_s42), and one of a still-held item (RSF_ts39_s44).
- **precheck** refuses when a released item has a ticket.
- **held()** returns "" for 39/39 released items and "Held: …" for the 3 kept ones.
- **Gate chains are not triggered early** (gates.e4_payload:787-842):
  - `after` needs an accepted PASS and `after_ended` needs a terminal record. An untraced dependency means "waits for …".
  - REG_rep_gate_ddpo/nft need the s42 arms (`after`: mse+kl or wmse+mse; `after_ended`: ddpo_wmse_s42).
  - REG_ckpt_diag needs REG_smoke plus the 5 arms ended. REG s43/s44 need their rep gate PASS. XM s43/s44 need XM s42. RSL s43/s44 need their s42. RUB_base4030 needs smoke_full.
  - RUB_full_gate needs the held pilot25, so it shows "waits for e4x_P2X_RUB_full_pilot25_s42", as the note intends.
  - No other item in the plan depends on any of the 42, or on the 3 kept items.
- **Dry run, re-run by me: PASS.**
  - precheck, verify-items (0 items, 4 skipped) and pending all PASS;
  - simulate: 127/127 identical decisions and 39/39 holds as specified;
  - fake activation gave plan 02bb0651, and live hold showed 39/39;
  - a duplicate deploy was refused ("not this wave's pins");
  - rollback-check PASS, then restore gave state "before" with SHA256SUMS OK.
- **resume.** No generation or resume items are involved. Held and released items have no resume chain.

### 5. Spec — PASS
- **Hashes.** The spec sha256 is 5d124fc8…, which equals EXPECTED spec_sha256.
- **Live pins.** All 8 live_sha256 pins equal the cluster at 04:34:43Z: plan 21741c19, SHA256SUMS c21c7daf, advance 0a253ff5, gates bc6050df, run_job 8a55dadc, run.slurm d0cb8d56, resource_guard 46dd4ca2, handoff 8dee0bce. At 04:43:40Z plan and SHA256SUMS were still 21741c19 and c21c7daf.
- **No code change.** new/gates.py equals live, code_after equals the pins, changed_code is [] and plan_set is {}.
- **Tools.** p24.py and the deploy, wsl-deploy and rollback scripts are byte-identical to 27h's, which were reviewed.
- **Bundle.** It verifies against its own SHA256SUMS (735 files) with no bytecode. The manifest is 4505c301….
- **Diff against the 27h spec.** Only wave, bundle, expected, report, base_plan, previous, note, the plan.json/SHA256SUMS pins, priority_set (now {}) and hold_set (42 holds → 39 releases) differ. order_add is identical.
- **math / literature / dataset: PASS.** No experiment configuration, code or data changes, and precheck pins the LOCK.

**Not verified:**
- advance.main() was not executed. Ordering was checked by code reading plus my model, which is deterministic, has no failures, no foreign jobs and FIFO.
- 27b's bundle is not built, so the FIGS dependencies and V1E runtimes are inferred from its note.
- The XM/REG/RSL runtimes are analogies (N3).
- The live per-item review JSONs were not re-read; 27p verified them and no later wave rewrote them.
