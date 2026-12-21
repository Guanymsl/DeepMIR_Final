DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 0ba6d778fab05d463543b0f08c16dd38e331d8ba69ac20da21fc1c60a68dcfe4 (524 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2
# Independent review: wave 26h, Flow-SDE DDPO on ACE-Step v1 (commit 26edf5c, plan 1c68be13 -> dde7c34e)

Reviewer: a fresh-context Claude subagent, read-only. It did not run pytest, regenerate the golden file or touch the cluster. It relied on the lead's lab test summary lines and rc values as given.

## 1. Math: PASS
- `transition` is GCCA `GuidedPolicy.transition` bound without changes. I checked it against Flow-GRPO. With s = a·sqrt(t/(1−t')), mean = x(1+s²dt/2t) + v(1+s²(1−t)/2t)dt and std = s·sqrt(−dt). For dt<0 this is the Flow-GRPO SDE step, and with a=0 it reduces to x + v·dt. That matches the v1 Euler step: omega 0 gives a logistic scale of 1. The grid guard requires ts[0]=1, a strictly decreasing grid and ts[K−1]>0. My own spot checks agree with the prereg: the last-step std is .0063 on the v1 grid and .0141 on the 1.5 grid.
- log p uses `gaussian_logp_elements` (fp32 per element, fp64 sum through `.double().sum((1,2))`). Rollout and replay run the same sequence (velocity, transition, logp) at decoder batch 1, on the trajectory's own cond. The cond goes CPU and back, which is lossless.
- Seeds: x0 is the v1 sampler's own draw (`self.randn`, Generator(seed), bf16, then seq/fp32). The test intercepts that draw inside `_sample_latent`. ε_k comes from Generator(noise_seed(seed)) with shape [T,128] on the policy device, in step order. This is exactly `PolicyExtras.replay_noise`, and x0 uses a different generator, so the two streams never interleave.
- stds are Python floats, so ddpo.py's exact std equality check is meaningful. `timesteps == policy.ts` holds.
- The DDPO update is the unchanged formal `algorithms/ddpo.py` with the unchanged `train.ddpo` (verified in configs/expr4.yaml): kl_beta .04, clip 1e-4, LR 6e-4 (methods.ddpo), noise .7, one inner epoch, G 4, 4 timesteps per clip, 200 rounds, parity record/abort 1e-2/5e-2, first_pass_limit 5e-5. The KL term is the Flow-GRPO same-std form, (μθ−μref)²/(2std²), averaged per element.
- Prereg: the comparison is v1 DDPO vs `P2_V1_base_evd` on the same card, with v1 NFT and 1.5 cells as reference. That is sound as a descriptive 2×2. The claim scope is conservative: the doc says the result is not causal, that noise and KL are not matched, that CPU tests are not evidence, that every seed is reported (FAIL runs included), and that no tuning follow-ups will be added.

## 2. Code: PASS
- I diffed b9fea82 against 26edf5c. Formal files are untouched (ddpo.py, policy.py, policy_v1.py, train.py, run_ext.py, common.py all have an empty diff). Every new path is opt-in, behind `backend == acestep_v1` plus method ddpo. The new module is imported lazily in four places only (run, run_smoke, _code_record, tests). There is no new top-level import. `policy_config_problems` gates on the backend first, so 1.5 configs skip it.
- Golden test: all 175 b1ba8eb records must be equal (`{k: got.get(k) for k in gold} == gold`). b1ba8eb is the merge base. The extras rule in 26edf5c only exempts the P2_RSF_/P2_XM_/P2X_AR2_ prefixes from the "extras = exactly the 4 V1D ids" assertion. It does not weaken the 175-record check. None of those 26f/26g YAMLs use `backend`, so their resolution path is unchanged.
- Unvalidated overrides are refused. With ddpo plus backend, only {backend, seed, rounds, prompt_order, kl_beta, learning_rate} are allowed, and the PORTED_KEYS clash check still applies afterwards. The test covers 8 refused keys. The NFT v1 refusals are unchanged.
- The zero-parity gate is enforced. `_ddpo_log_checks` returns the key `ddpo_parity_events_le_max`. It is false unless every training_log row carries `ddpo_parity_events` (train.py LOG_FIELDS lines 33–38 write it) and their sum is ≤ 0. `run_smoke` copies every key without an underscore into `checks`, and any false check makes STATUS FAIL, which breaks the `accept` match. `ddpo_gates` keys other than parity_events_max raise, and `ddpo_gates` on a non-v1-DDPO smoke raises.
- Expected counts are correct. `expected_counts` gives R·P·G·tps = 200·1·4·4 = 3200 backward calls and 800 samples, with checkpoints and val_rounds at [0,50,100,150,200]. `plan()` raises if the YAML `expected` differs from that.
- The merged `_code_record` is correct. The V1D record sits inside the v1 block under `method == "ddpo"`, and the AR2 record follows independently (both parents compared). The test checks that v1 NFT = ext + V1 only and that 1.5 paths carry neither.
- `run_smoke` changes do not affect existing smokes. No existing train_variant smoke has v1 variants, `v1_smoke` passes its own policy, and an empty `variants` never reaches `run_smoke` because `run()` tests it for truthiness.
- Bundle: SHA256SUMS hashes to 0ba6d778… and lists 524 files. All 512 expr4/ files match the commit blobs, except 10 phase3/tables CSVs that differ only in line endings (CRLF), the same as the 26g bundle. p24.py and new/* are byte-identical to the 26g candidate and to the live controller files. The spec's live_sha256 values match the live snapshot.

## 3. Ordering and dependencies: PASS
- All 4 items carry `after_ended: [P3X_TEST_R0/R1/R2_s44]`. Those 3 items exist in the live plan (lane 0, prio 119), are not yet in the ledger, and are the last lane-0 Phase 3 items (STATS_s44 is lane 1). `gates.e4_pending` returns "waits" for a dependency that has no record, so the barrier is effective whatever the backfill order or queue depth.
- `after` dependencies: P2_V1_smoke_5090 is PASS (Slurm 1852) and P2_V1_base_evd is PASS (1857) in live/state.json. P2_V1D_smoke and s42 are new items in this plan.
- Gate R (s43/s44 run after s42 PASS) does not depend on any metric value. PASS means the run verified, the counts match and EVD completed. The only result-related way s42 can fail is through the trainer's catastrophic guards (silence, non-finite values, replay abort). Those are preregistered stop rules, not selection on GQ/M3, so I see no selection bias.

## 4. Plan: PASS
- 381 → 385 items. Exactly 4 were added (152–155, lane 0), none were removed or changed, the top-level keys are unchanged and live plan = base plan (1c68be13). The 26h spec is the 26g spec plus the same 4 order_add entries. `ready_at_deploy_if_lock_pinned` is empty, which is consistent with the barrier.
- Resources are within the lane-0 bounds (100 GB, 16 CPU, 600 min): 48/8/30 and 40/6/165. The time limits look sufficient. Per round, DDPO costs 200 SDE DiT calls plus 4 decodes, about the same as the v1 NFT rollout (6.58 s), plus about 48 forward and 16 backward passes. That is ≈10–11 s per round and ≈50 min with validation, EVD and load, so the 165-min limit is about 3×. The smoke (≈10 min) has a 30-min limit.

## 5. Safety: PASS
The added lines contain no credentials, usernames, hostnames or IPs. The only grep hits are the word "token" in technical prose and the test's own private-path regex. Paths with cluster names appear only in the uncommitted plan/spec, as in earlier waves.

## Notes (not blocking)
- N1: Section 5 of the impl doc warns that pulling the code would break resumes of in-flight runs. That does not apply to the controller, because `run_job.e4_run` runs each item in its own pinned bundle (`cwd=bundle`). It applies only if someone `git pull`s into a shared code tree that running jobs import from.
- N2: `test_ext_infer::test_handlers_cover_contract` fails before this change (stale HANDLERS list on b1ba8eb). It is not fixed here.
- N3: The 26h bundle also carries the b9fea82 AR2 gate amendment files (p2x_ar2_gate.py, AR2 prereg). They were not reviewed here. They are analysis-only and do not affect V1D items.
- N4: CUDA rollout/replay parity is measured only on the smoke's 48 transitions. The formal runs use the 1.5 rule: events are recorded at 1e-2 and the run aborts at 5e-2. Report the per-run `logprob_check_max` and event counts as the prereg requires.
- N5: If a barrier item ends REVIEW or MISSING, the V1D items stop and need a look. They are never started automatically in that case.
