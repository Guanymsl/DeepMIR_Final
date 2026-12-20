DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 8aaf50e61d491991b34b2ce11657aeeab765c7e34ddfcfdff827c59c26f7834c (362 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2
# Independent review, wave 25s (expr4_phase2_w25s_numerics_v1): numerical-consistency audit (refdev_unified, b3_linearity_replay, gate b3_numerical, fp32 B3 under a new ID)

Basis: ext/docs/PHASE2_W25S_NUMERICS_PREREG.md (with NUMERICAL_AUDIT_2026-12-20.md as background), commit 9cb6e10
(HEAD 11f1fd7 differs only in notes/), the candidate in tmp/expr4_phase2_wave25s/phase24_candidate and the live
snapshot in ../live. I did not write any of this code. I changed no repo or tmp file, did not touch git, did not
connect to the cluster and ran no GPU job. My own scripts and outputs are in this folder (manifest_check.py, toy_comb.py).

Why ADOPT and not ADOPT_WITH_CONDITIONS: `p24.py reviews` accepts only the literal line `DISPOSITION: ADOPT`
(p24.py:825). The 25r precedent is ADOPT with conditions in the body. Every condition below is about prereg wording
or how results are reported. None of them touches a code path that runs at deploy. No BLOCKER found.

## Findings (most severe first)

| # | Severity | Location | Failure scenario |
|---|---|---|---|
| F1 | MAJOR (interpretation; not a code bug) | ext/experiments/P2_B3FP32_DDPO_s42_R04.yaml:24 (lane 0 = RTX 5090); prereg §5.3 "同一個 … cohort"; ext/ddpo_checkpoint_step.py:799-806 (cohorts regenerated, never compared with the formal JSON) | The formal R04 B3 FAIL ran on lane 1 (RTX 5070 Ti; live state.json lane 1, YAML amendment A1). The fp32 item regenerates the bank and on-policy Flow-SDE cohorts at bf16 on the 5090. Cross-card bf16 rollouts are not bit-identical (the project's own cross-GPU results), so the cohort, M3 scores and advantages of the failing cell (\|g_pol\| 15x, cancellation 2.5) will almost surely differ. A PASS of the fp32 item then cannot separate "fp32 fixes the decomposition" from "the extreme cell did not recur on the 5090 cohort". The prereg's "same cohort" cannot hold as deployed. The output does record per-prompt `cohort_sha256`, so the check can be done afterwards. → condition C1. |
| F2 | MINOR | ext/ddpo_checkpoint_step.py:689-705 (half_output_* recorded, never gated); ext/num_refdev_unified.py:369 | If any vendored ACE-Step module casts explicitly to bf16/fp16 (a `.to(bfloat16)`, a cached bf16 tensor, an autocast decorator created at import time), the forward hooks count it in `half_output_calls`, but the item still PASSes and its numbers carry the label "fp32". → condition C2. |
| F3 | MINOR (robustness) | ext/num_refdev_unified.py:379-381, 386-388, 532 | Only OOM is tolerated in the fp32 part, as the prereg says. Any other fp32 error (for example a dtype mismatch from a bf16 tensor cached inside the DiT) is re-raised after all bf16 work is done. The JSON is written only at :532, so the bf16 classification (the main A result) is lost. A rerun would need a new ID and about 30 lane-1 minutes. The failure is clean (STATUS FAIL); there is no wrong result. Risk is low: attn_implementation is `sdpa`, which supports fp32. |
| F4 | MINOR (未驗證; fails safe) | ext/num_refdev_unified.py:433-436, 268 | The item runs on the 5070 Ti, but all five target runs trained on the 5090. It requires the live `frozen_hashes()` (persistent buffers included) to equal each run's frozen_hashes.json, and the run's `formal_train_fingerprint` to equal today's formal config. I could not check either equality across cards locally. If one differs, the item FAILs at provenance before any metric is computed. Cost: one lane-1 slot; no wrong result. |

Style comments (look odd, but I cannot name a way they break):
- S1. Lane-1 caps sum to 75+60+10 = 145 min = 2.42 h. Prereg §7 says "上限 2.4 h". The per-item caps equal the prereg §3 table exactly, so this is rounding in §7, not an overrun.
- S2. `counts['combined_gradients']` is `len(done)`, the same number as `replays` (num_b3_linearity.py:423-424). It is not an independent count.
- S3. "逐 LoRA 模組" is implemented per LoRA tensor (A and B separately; num_b3_linearity.py:150). That is finer than per module and equivalent for diagnosis.
- S4. `sanitize` / `jsonable` are duplicated in both new modules.
- S5. For `collect`, code_sha256 does not cover phase2_quality_gate.py (TRAINER_CODE["collect"] = ext/collect.py). This predates 25s. `gate_source_sha256` in STATUS.result covers it.

## Bundle, plan and controller (resume=PASS)
- Manifest. I recomputed it with p24's `manifest()` rule (manifest_check.py) and it equals reviewed/expr4_phase2_w25s_numerics_v1/SHA256SUMS. sha256(SHA256SUMS) = 8aaf50e61d491991b34b2ce11657aeeab765c7e34ddfcfdff827c59c26f7834c, 362 rows, which equals EXPECTED_P25S.json `bundle_manifest_sha256` / `bundle_files`. Non-text files: only ext/analysis/numaudit_toy/bank_msefwd.out (toy output text). Excluded: 5 cache, 55 results. A secret-pattern scan found no credentials. The blind-test hits are the pre-existing blind_test.py, INTERFACE.md and SPEC.md code and text, unchanged since 25r.
- Worktree match. All 350 expr4/ files in the bundle are byte-identical to the worktree, and the worktree expr4/ is clean at 9cb6e10/11f1fd7.
- Changes against the 25r bundle (expr4_phase2_w25r_gates_rubloo_v1):
  - CHANGED: ext/ddpo_checkpoint_step.py, ext/phase2_quality_gate.py, ext/run_ext.py.
  - ALSO CHANGED, not in commit 9cb6e10: docs PHASE2_W25R_PREREG.md §9 and PHASE2_W25R_RUB_LOO_PREREG.md §5. These are the 25r A1 amendments that close 25r conditions C1–C3, wording only.
  - ADDED: the 2 new modules, 4 YAMLs, the test, the prereg, NUMERICAL_AUDIT, ext/analysis/numaudit_toy/* and ext/report_pipeline/*. No 25s item executes report_pipeline/ or numaudit_toy/ (note N1).
  - Nothing removed. train.py, ext/train_variant.py, algorithms/*, temporal_nft/* are unchanged (prereg §6 holds).
- `python -B p24.py p25_spec_25s.json verify-items ../live` (Windows, read-only): PASS, 4 items. The 3 skips are the known ones (WS2_RC no prefix; NFT_exact s42/_v2 ambiguous). No file was created.
- Plan:
  - base/25s/plan.json = live/plan.json = 5f2d9d12 (the spec pin). generated/25s/plan.json = aad83f67 = EXPECTED new_plan_sha256.
  - The 292 old items are unchanged and in their original order, and the non-item keys are equal. The 4 items are appended. No duplicate ids. No id is a prefix of another id. Max id length is 26.
- Controller code. new/ equals live/ for all six controller files (controller_code_change false). p24.py (7dfa8317), deploy_phase24.sh, rollback_phase24.sh and deploy_p24_from_wsl.sh are byte-identical to 25r.
- Code isolation:
  - Each item runs from the bundle its reviews/<id>.json names (gates.review, gates.py:251-278).
  - Queued and running items keep their own bundles, so they never execute the 25s run_ext.py, ddpo_checkpoint_step.py or phase2_quality_gate.py.
  - Even under shared code the trainer is unaffected. The checkpoint code record (train.code_record / ext_code_record) does not contain run_ext.py or ddpo_checkpoint_step.py, so a training resume would not see a code mismatch. The train fingerprint is config-only.
  - The only effect of the run_ext.py edit is the run_ext STATUS `code_sha256` of items launched from this bundle. That digest is used for the idempotent PASS shortcut and in the 25r/Q4 same-runtime pair checks, which compare training runs of earlier bundles.
- Priorities and lanes (sorted scheduling, advance.py:385-437; QUEUE_DEPTH 2 per lane; max_active 4 = 2 x 2):
  - lane 1 at 85/86/87 collides with no lane-1 item. Lane-1 priorities are ...80, 81-84 (RUBLOO; 2 ATTEMPT, 2 "Dependencies passed"), then 106-109. The items run after the 4 LOO arms and before P2_DDPO_b02_s46 (109), as the prereg states. b02_s46 is delayed by about one hour of lane-1 time, which the prereg accepts.
  - lane 0 at 140 is after every lane-0 item (old max 139).
  - The lane-0 items at 85-87 (Q4 s45 gates) are on another lane. The per-lane cap stops the 25s items from taking lane-0 slots.
  - Nothing blocks: a WAITing item does not stop later items in the loop.
- Dependencies:
  - The gate's after = [replay]. The fp32 item's after = [gate]. Both are plan items, with no cycle.
  - refdev and replay have after []. Their inputs are already final in the live snapshot: the five NFT runs, R04_ddpo_rep5090 and P2_B3_DDPO_s42_formal are PASS, and P2_B3_DDPO_s42_R04 is FAIL on lane 1.
  - If the gate is NOT_CONFIRMED (STATUS FAIL), the fp32 item is "stopped: dependency …" forever. It holds no slot.
- Failure handling:
  - Every handler exception goes through run_ext's BaseException path: STATUS FAIL, process exit 1.
  - A replay guard is recorded, adds `ddpo_replay_guard` and breaks the counts, so the result is FAIL, not a hang.
  - M3 is closed in `finally`. No loops wait on external state.
  - Time caps 75/60/10/45 min against my CPU-side estimates of about 15-30 / 8-15 / <2 / 10-20 min. All have margin.

## A: refdev_unified (math=PASS, code=PASS)
- Prereg §4 is implemented as written:
  - Runs and rounds: 5 runs x {0,50,100,150,200}. The YAML must restate the code constants.
  - Bank: sorted train ids[i·N//K], K=8. One clean latent per prompt, from the reference adapter via `sample(old=True)` with old := reference, seed seed_for(BANK_KEY, id).
  - Grid: J=8, round(i·49/7) = 0,7,…,49, inside the trainer's randperm(50) support.
  - Noise: per (prompt, j) from a device Generator. Noising: x_t=(1−t)x0+tε, as in nft_update. The bank sha256 is recorded.
- Metrics:
  - `deviation_mean` is exactly tnft.objective.nft_loss's `reference_deviation` (objective.py:21-35, all frames valid), computed in fp32 on `.float()` velocities. The no_grad forward uses the same kernels as the trainer's no-grad ref/old calls.
  - D_sum, D_L2, D_rel, per-timestep values, ‖θ−θ_ref‖₂ and Σ‖BA‖_F follow the definitions. lora_alpha/r = 1, so ‖BA‖_F is the true delta norm.
  - v_ref is bit-identical across runs because every reference adapter has B = 0, so cross-run ratios compare like with like.
- Self-check: D_mean(round 0) == 0 exactly. Same code path and same LoRA values give identical deterministic forwards. A violation appends `round0_deviation_nonzero` and the STATUS is FAIL.
- Classification (num_refdev_unified.py:212-229):
  - R_bank = median(s42 x3)/max(s43, s44); R_own the same with D_mean_own.
  - O1 if R_bank ≥ 10; else O2 if R_bank < 3 and R_own ≥ 10; else O3 if both < 3; else PARTIAL. This is the prereg table in its order.
  - A 0/0 ratio gives nan, which falls through to PARTIAL; JSON-safe.
  - Logging consistency: mean of logged rounds 196-200 / D_mean_own(200), inside [1/5, 5] inclusive. training_log.csv is sha-checked against the accepted STATUS (train_variant `_outputs` records it).
- Implementer decisions I was asked to rule on:
  - (a) Own samples from `sample(old=True)` with the checkpoint's `old_lora`: ACCEPT. The logged value is computed on clips the trainer drew from the old (EMA) policy (train.py:368, diffusion_nft.py:49-53). So the old adapter, not θ, reproduces the distribution of the logged quantity. At round 200 the EMA decay is min(.5, .001·200) = .2, so old ≈ θ anyway. The one-step offset (log at θ_199, checkpoint θ_200) is already in prereg §8, and the sampler is written into the JSON. Report it as "trainer rollout policy (old adapter)".
  - (c) Fingerprint rule: ACCEPT. Each checkpoint's state fingerprint must equal its own run's resolved fingerprint (seed is the only allowed override, OVERRIDES_ALLOWED). META.fingerprint and META.round must equal the state. The formal fingerprint must be the same for all five runs and equal today's formal config. LoRA sha256 = META, frozen hashes = frozen_hashes.json, init sha = lora_init_sha256. This is stricter than the prereg wording and fails before any metric.
- fp32 part: rounds 100/200 after all bf16 work. floor_ref = mean deviation_mean(v_ref_bf16 − v_ref_fp32), plus floor_theta. OOM is recorded per run, or for all runs if it happens while casting, and the counts still match. See F3 for non-OOM errors.

## B: b3_linearity_replay + gate (math=PASS, code=PASS)
- Replay setup:
  - Targets R04/{100,200} and formal/{200}; prompts 066/187. Both must be the formal design's replayed prompts.
  - Formal YAML agreement is enforced: run dir, trainer digest, grid, rounds, inputs, no compute_precision.
  - The card must equal the formal FAIL's STATUS gpu (C.gpu_name on both sides).
  - Cohorts are regenerated with DB.cohort (checkpoint LoRA, B3 fixed seeds, M3, group advantages). checkpoint/cohort sha equality is recorded.
- Combined decomposition (num_b3_linearity.py:171-252) is the real ddpo_update (algorithms/ddpo.py:49-97) term for term:
  - Reference means are computed under no_grad + reference state; old log-probs in grad mode, detached.
  - The loss is ppo_loss(diff) + c·KL with KL = mean(μ−μ_ref)²/(2σ_j²), divided by nT = 16. It is accumulated in the real (clip, j) order, first assignment then in-place adds.
  - So under deterministic kernels g_comb(c) equals the real pre-clip `.grad` bit for bit. e_comb then differs from 0 only by the python-vs-foreach clip-norm rounding (~1e-7), far under C2's 1e-3.
  - The formal fact that e_sep(c=0) = 0 exactly in every B3 cell shows the backward is deterministic on these cards.
  - My own CPU toy (toy_comb.py: bf16 autocast, fp32 LoRA) gives e_comb = 0 exactly at every c and e_sep ≈ 4.6-4.8e-3, independent of c, which reproduces the prereg's premise.
- e_sep is the formal `reconstruction_error` (DB.replay_record), not a re-implementation. The recomputed copy is stored next to it.
- Gate (phase2_quality_gate.py:466-606):
  - Constants are code literals (.10692835304374099, ±20 %, 1e-3, 1e-6). The YAML must restate the wiring.
  - The formal input must be STATUS FAIL with `gradient_linearity`, JSON sha = STATUS record, and the failing-cell error == constant (exact) and > .05.
  - The replay input must be an accepted PASS with 6 cells.
  - C1/C2/C3 match prereg §5.2. A missing or non-finite value counts as not met.
  - NUMERICAL_CONFIRMED → PASS; otherwise FAIL `scientific_gate_not_qualified`, so the downstream item never starts.
  - The prereg dispatch is added before the existing modes. Every existing mode follows exactly the old path, which also matters for queued 25r gates (and they keep their own bundle anyway). 25r gate tests and B3 tests: 96 passed locally.

## fp32 corrected B3 (P2_B3FP32_DDPO_s42_R04)
- (b) Scope: ACCEPT as prereg-conformant. "Same cohort" requires the cohort to be generated at the formal numerics, so the rollouts (and M3, which runs in a subprocess and is not a DiT call) stay outside the scope. Inside fp32_numerics: every DiT call of the decomposition, the msefwd bank term, the real ddpo_update replays (ref means, old log-probs, gradients) and the manual/AdamW steps.
- Guard check: a bf16 rollout against an fp32 replay changes the parity gap by about κ_j·mean(Δv²) + O(Δμ/σ/√N), roughly ≤ 1e-3. That is under record_above 1e-2 and abort_above 5e-2. std is a python float from the time grid, so the exact `std != tr.stds[j]` check cannot trip. first_pass is 0 because old and joint are computed in the same scope.
- Tolerance .05 and all PASS rules are unchanged (YAML equals R04's except id/question/compute_precision/estimate/controller; tested). The output goes to its own ext folder and carries a `compute_precision` record. The analysis scripts use explicit item lists (ext/analysis/p2_ddpo_b3.py:31-48), so it cannot be merged into the bf16 main table by globbing. See F1 for the card/cohort confound.
- (d) The autocast patch is safe (tested here plus my reading):
  - It replaces `torch.amp.autocast_mode.autocast.__init__`. On the cluster torch this is the class behind `torch.autocast`, and the torch.cuda/cpu.amp subclasses call super().__init__. Locally torch 2.7.1: `torch.autocast is torch.amp.autocast_mode.autocast` is True.
  - Positional and keyword `enabled` are both forced off.
  - A probe raises if autocast is still enabled, so a failed patch FAILs cleanly instead of silently running bf16.
  - Restore runs in reverse order in `finally`: autocast regions, then __init__, then hooks, buffers (original objects) and parameters (bf16→fp32→bf16 is exact). The post-scope frozen-hash check would catch any bad restore.
  - The patch is process-global while active. The only other thread is ResourceMonitor (nvidia-smi/psutil, no autocast). M3 is a subprocess and is closed before the scope. Nothing in either process uses autocast after the scope.
- (2) Without compute_precision the formal path is unchanged:
  - `diagnostic_numerics(…, 'bf16_autocast')` yields None and enters nothing. The loop body is textually the same.
  - The `compute_precision` field and the STATUS extra are added only when the key is present.
  - No existing YAML has the key, and test_ddpo_b3_without_compute_precision_is_the_formal_path compares old and new JSON.

## Integrity and budget (safety=PASS)
- No code path writes to ext/P2_B3_DDPO_s42_R04, raises .05, relabels the formal FAIL, or substitutes the fp32 or replay result for a formal one. The gate only reads the formal record.
- Data: train prompts and existing checkpoints only. No D100 or final held-out data is used. The LOCK is verified in all three handlers.
- GPU: estimates are lane 1 30+20+3 = 53 min (prereg ≈ 0.9 h) and lane 0 15 min (≈ 0.25 h). Caps are 145 min (S1) and 45 min (0.75 h).
- literature=PASS: the KL/MSE identity κ_j = α_j²/(2σ_j²) and the NFT reference term are the reviewed formulas. No new method claims.

## Tests
- `pytest tests/test_phase2_w25s_numerics.py`: 63 passed.
- `tests/test_phase2_w25r_gates.py tests/test_ddpo_checkpoint_step.py tests/test_nft_checkpoint_step.py`: 96 passed.
- Both runs used -B and -p no:cacheprovider and wrote nothing. CPU fakes only, so GPU behaviour is unverified.

## Conditions (no executed code changes; close before the corresponding result is opened)
- C1 (F1). Before any fp32 result is opened, add a dated pre-result prereg amendment.
  - It states that P2_B3FP32 runs on the RTX 5090 and regenerates its cohorts there, so "同一個 cohort" holds only for seeds and protocol.
  - In the report, compare the item's on-policy `cohort_sha256` per (round, prompt) with the formal R04 JSON.
  - If any differ, label the row "fp32, RTX 5090, regenerated cohort (≠ formal)". Precision attribution then rests on the same-card replay plus the gate (C2 e_comb). The fp32 row is supportive only and must never be written as "the R04 FAIL was a bf16 artefact".
  - Optional, the author's choice: a pre-result amendment moving the item to lane 1. That keeps the same card, but fp32 OOM is not tolerated in ddpo_checkpoint_step, so it may FAIL on 16 GB.
- C2 (F2). Report any number as "fp32" only if the item's `numerics.half_output_calls == 0` (fp32 B3: STATUS.result.compute_precision.numerics; refdev: runs.<id>.fp32.numerics). Otherwise label it "fp32 (partial: N half-precision module outputs)".
- C3. Keep the prereg §5.3 reporting rules: a separate row, the formal R04 FAIL unchanged, R04 excluded from the 25q main analysis as registered. Also keep §8: s42 counts as one seed, and the bank is descriptive.
- D1 (deploy-time). The live snapshot is from before this review. At deploy, `precheck`/`verify-items` must pass against the then-current live plan. If live/plan.json is no longer 5f2d9d12, rebuild and re-review instead of forcing.
- N1. The deploy record should say that this bundle also carries the 25r A1 prereg amendments and ext/report_pipeline/*. No 25s item runs or reads them.

Not verified: GPU behaviour of all four items; cross-card equality of frozen hashes and the formal fingerprint (F4); the formal R04 JSON content beyond the caller-supplied fact that max_linearity_error = 0.10692835304374099 (the gate re-checks the failing cell exactly and FAILs if it differs).
