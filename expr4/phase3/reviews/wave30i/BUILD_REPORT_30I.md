# Wave 30i build report: fourth GPU (lane 3), qualification chain, XM priority

**Status: rev 2 DEPLOYED** by the main session at 2026-12-22T17:30:39Z (plan `ca2226e1`, rc 0), after review P30I (ADOPT WITH FIXES on rev 1) and its addendum. Not pushed by this build.

**Rev 2 vs rev 1** (review P30I fixes):
- **B1:** `W30I_WS4_SMOKE` has `after: [X00_devset, W30I_WS4_EVAL]` and no `after_ended`. SMOKE now needs EVAL PASS: an EVAL OOM, watchdog stop or parity FAIL never releases the training smoke.
- **m3:** both items request 12 GB host memory (≥ 1.8 × the measured 6.5 / 5.8 GB tree peaks). The watchdog stops at 12 GiB tree memory and hard-kills at 13 GiB. Its 14 GiB warning can no longer fire before the stop; the launcher is unchanged.
- **M1(a):** p24 `make_item` refuses any lane-3 item other than the two W30I items unless both are in its `after` (+7 lines, `diffs_30i/p24_30i_rev1_rev2.diff`).
- **Tests:** chain and mem assertions; `test_v1_ddpo` later-YAML allowlist gains `W29_` (stale since c55a46a) and `W30I_`.
- The rev-1 identifiers (8d72859, manifest eb6927da…, plan 0922bc1e…) are superseded.

## Identifiers

| | |
|---|---|
| branch / worktree | `codex/w30i-ws4` (local only) |
| bundle built from | commit `0d147f7` (rev 2; rev 1 was `8d72859`). Docs commit on top; not in the bundle. |
| bundle | `expr4_w30i_v1`, 1020 files, manifest `2353f3ba59aa1857d5c4c8c8f43ca63b6ecca55fcea601536050a43adf5c7ecb` (4 files differ from rev 1: the two W30I YAMLs and two tests) |
| plan | base `320a43de…` (live, wave 29) → new `ca2226e1ce504a79681eee2d825d078b735cf57ec1f8480de86b9f26804f14f6` (live since 17:30:39Z) |
| controller code after | advance.py `b954e343…`, gates.py `500826e6…`, run.slurm `374ddc6d…`. run_job / resource_guard / handoff unchanged. |
| spec / EXPECTED | `p25_spec_30i.json` `4e91b61b…` (rev 2: note only) / `EXPECTED_P30I.json` `4d8170d8…` (local only, review m8) |
| items | `e4x_W30I_WS4_EVAL` `144c7d47…`, `e4x_W30I_WS4_SMOKE` `8c18a0b8…` |
| launcher bundle | reviewed wave-27a watchdog launcher `expr4_w27a_launch_v1` (manifest `9323afe0…`), unchanged |
| live snapshot | 2026-12-22 16:10:27Z, read-only. SHA256SUMS OK, no HOLD, code = wave-29 pins. Re-checked at 16:39:36Z: plan and code pins unchanged. |

## Fourth-GPU facts (`<ws4-node>`)

These come from the **one** CPU-only fact sbatch allowed by the brief: job 2299, 1 CPU / 1 GB / ≤ 5 min, no GPU allocation. It ran 15:49–15:50Z. No other job was sent to the node.

- **OS and CPU:** Ubuntu 24.04.4, kernel 7.0.0-56 (the third GPU's node runs 7.0.0-38). Core Ultra 7 265K, 20 cores.
- **Memory:** MemTotal 30.7 GiB, MemAvailable 29.4 GiB when idle, swap 8 GiB. Slurm RealMemory 27000 MB, partition gpu.
- **GPU:** RTX 5070 Ti, 16303 MiB, driver 595.112.07, CUDA 13.2 (driver), compute capability 12.0, idle.
- **Disk:** local / 160 GB free, /shared 13 TB free. 512 MiB read from /shared in 2.5 s.
- **Software:** venv Python 3.12.3, torch 2.10.0+cu128 (cuDNN 91002), numpy 2.3.5, transformers 4.57.6, diffusers 0.37.1. RM venv Python 3.11.18, torch 2.8.0+cu128.
- **Access:** both pythons, ACE-Step checkpoints, CLAP checkpoint and hub, robust_rm, M3, torch_hub, and the P3EL / X01b manifests are all readable.
- **No node-local CLAP cache,** like the second and third GPUs, so the shared CLAP environment is used.
- **Slurm accounting is off** (no sacct).

## What 30i changes

1. **Controller, following the 27a pattern:**
   - `advance.py`: NODES gains the fourth node. An `expr4_stage` item on lane 3 gets `formal_boundary_seed = None` instead of calling `safe_boundary`.
     - Without this, every lane-3 launch returns "Phase B boundary still lacks complete evidence" forever, because `lane3_monday.json` cannot exist: lane 3 never ran the Phase-B weekend schedule. Checked live at 16:39Z, only `lane0/1/2_monday.json` exist.
     - The field is written into the ticket and read nowhere: grep over the controller, launcher and expr4 code.
     - Non-expr4 items on lane 3 still need the boundary.
   - `run.slurm`: the node array gains the fourth node.
   - `gates.py`: `EXPR4_LANES = (0, 1, 2, 3)` and `EXPR4_BOUNDS[3] = 16 GB / 8 CPUs / 600 min`, plus the message and comment.
   - Sanitized diffs: `diffs_30i/`.
2. **Plan:** `max_active` 5 → 6. Lanes 0–2 keep their capacity, and lane 3 holds at most one job (SMOKE waits for EVAL PASS).
3. **Two new lane-3 items,** priorities 10–11, mem 12 GB, 8 CPUs, shared CLAP; SMOKE runs only after EVAL PASS (rev 2, B1):
   - **`W30I_WS4_EVAL`:** gen_eval of ACE-Step 1.5 Base on D100 (k0, CFG 1, 50 steps, 100 clips, the test set untouched), with full scoring (M3 / CLAP / KL / FAD / spectral).
     - Gates: gpu_type 5070, dit_calls, design, and **byte parity.** The new opt-in `checks.sha_vs.gate: true` requires every one of the 100 Base clips to equal (wav sha256, verified on disk) the third GPU's Base clip in `P3EL_R1_s42_u200`.
     - That reference matched the second GPU on 12/12 prompts.
     - `cross_gpu` against `X01b_ctrl_5070` is informational.
   - **`W30I_WS4_SMOKE`:** the reviewed `P2_WS2_resume_smoke` recipe, unchanged: G4 DDPO and NFT, 3 rounds, resume test. It adds EVD of the NFT variant, so rollout, backward, checkpoint save/load and in-process evaluation all run on the card.
     - Limits: trainer reserved ≤ 12.8 GB, whole card ≤ 13.6 GB (= 12970 MiB, 79.6 %).
     - No experimental setting was changed to fit 16 GB.
   - A FAIL is never retried and blocks lane 3. Any later lane-3 work must carry `requires_pass: [W30I_WS4_EVAL, W30I_WS4_SMOKE]`.
4. **`priority_set`** (supported mechanism; priority is not pinned by the review digest). Fillers only, all still ≥ 900:

   | item | priority |
   |---|---|
   | XM DDPO s42 | 901 → 900 |
   | XM DDPO s43 | 951 → 901 |
   | XM DDPO s44 | 953 → 902 |
   | XM NFT s42 | 900 → 903 |

5. **p24.py:**
   - The shared CLAP environment is allowed on lane 3.
   - The pending-job exception for queued e4x jobs is widened from gates.py-only waves to waves changing only gates.py / advance.py / run.slurm, with the same `gates_neutral` check when gates.py changes.
   - It refuses if run_job.py or handoff.py imports advance.
   - Reasoning: a starting job imports only gates and handoff, and runs the batch script Slurm stored at submit. advance.py is read only by the tick, which deploy locks out.
6. **run_ext.py:** `checks.sha_vs.gate` (default false = the old informational behaviour). A non-bool value is refused before any clip is generated. The rule lives in `sha_vs_identical`.

## Items moved to the fourth GPU: none

Every remaining unstarted core item is pre-registered to its card:
- P3E and its tests: RTX 5090.
- Wave-28 training: SFT_PREREG:142, "Lane 0 (RTX 5090): all training".
- SFT / v1 tests: the third GPU.
- Statistics: lane 1.
- Wave 29: the second GPU (W29_PILOT_PREREG).
- REG and Rubric-full: RTX 5090.
- RSL: the second GPU.

p24 has no lane-change mechanism. Lane is in `EXPR4_ITEM_KEYS`, pinned by each item's review digest, and existing reviews are never edited. Cloning under new names is excluded because the names are referenced by preregistrations and `xm_score.py`. So 30i qualifies the fourth GPU and leaves it ready for future reviewed work.

**Wave-28 original-recipe trainings.** SFT_NFT / SFT_DDPO / BASE_MEANO / SFT_MEANO × 3 measure about 11 GB on a 5070 Ti (they would fit). Moving them would save **8.2 h** on W28 end and on all-done.
- **Not recommended:** SFT_PREREG pins all training to the 5090, and there is no training parity across cards. Same-seed rerun FAD variance is 13.4–15.4 on the 5070 Ti vs 4.4 on the 5090, so formal pairs would mix cards.

## XM decision: keep XM on the RTX 5090, run its DDPO seeds first among the fillers

**Why it stays on the 5090:**
- `XM_EPS_PREREG`'s statistic ρ = R / P_ε is self-normalized and effectively hardware-agnostic.
- Cross-card parity exists at the statistic level: same-seed DDPO s42 gives ρ .987 on the 5070 Ti vs .988 on the 5090, and d 17.607 vs 17.675 (0.4 %).
- Memory would fit: DDPO b04 measures 10.92 GB on a 5070 Ti.
- **But the source preregs pin the card:** 26f §B says "RTX 5090, lane 0 … same card as the formal DDPO/NFT and their Base", and the 26j table lists the XM replicates on RTX 5090 (0).
- p24 cannot move a lane without a new mechanism and review.
- The suggested fallback, moving the REG/RUB/RSF/RSL fillers off lane 0, is also blocked: REG and Rubric-full are pinned to the 5090, and RSF/RSL are not on lane 0.

**What 30i does:** the `priority_set` above. The three XM DDPO seeds run right after wave 28.

| | 3-card now | 30i |
|---|---|---|
| XM DDPO s42 | 12/25 10:12 TW | 12/25 09:33 TW |
| all three XM DDPO seeds | 12/25 19:58 TW | **12/25 11:32 TW** (8.4 h earlier; low case 7.6 h, high case 9.8 h) |

No non-filler item moves.

**Option for the user (not built).** Amending 26f §B / 26j to allow XM on the fourth GPU would finish all six XM runs by **12/23 04:59 TW**, 63 h earlier, and pull all-done in by 4.0 h. It needs a user decision, a new lane mechanism in p24 (or new-named items with the prereg and xm_score updated), and an independent review.

## ETA: 3-card vs 4-card (point case, Taiwan time; low / high cases in `ESTIMATE_30I.md`)

| milestone | 3-card now | 4-card 30i | saved |
|---|---|---|---|
| P3E test stats (3 seeds) | 12/23 08:38 | 12/23 08:38 | 0 |
| P3E figures / matched / same-card | 12/23 08:51 | 12/23 08:51 | 0 |
| W29 s42 gates | 12/23 14:28 | 12/23 14:28 | 0 |
| W29 all (incl. replication) | 12/23 22:09 | 12/23 22:09 | 0 |
| W28 SFT core stats | 12/24 04:50 | 12/24 04:50 | 0 |
| W28 MEANO stats (F1/F2) | 12/24 09:30 | 12/24 09:30 | 0 |
| W28 v1 P3E-recipe stats | 12/25 02:40 | 12/25 02:40 | 0 |
| W28 end (MATRIX_full) | 12/25 09:47 | 12/25 09:47 | 0 |
| XM DDPO s42 / 3 seeds | 12/25 10:12 / 19:58 | 12/25 09:33 / **11:32** | 0.7 h / **8.4 h** |
| XM all six | 12/25 19:58 | 12/25 19:58 | 0 |
| fourth-GPU qualification | – | deploy + ~30 min | – |
| all done | 12/26 01:46 | 12/26 01:46 | 0 |

**Critical path:** lane 0, 73.6 h of serial pre-registered RTX-5090 work (P3E → P3E tests → wave-28 trainings → fillers) with no idle gap. The other lanes are lightly loaded: lane 1 13.9 h, lane 2 5.0 h, lane 3 0.3 h. Without a prereg amendment, the fourth GPU cannot shorten it.

## Memory budgets and concurrency per node (planned; measured peaks are STATUS / launcher values)

| node | GPU budget (planned peak) | measured peaks | host RAM | controller concurrency |
|---|---|---|---|---|
| `<ws-node>` RTX 5090 32 GB | ≤ 25.6 GB | P3E recipe 15.4–17 GB; original recipe 11.5–12.2 GB; XS smoke + EVD 14.4 GB | RealMemory 110000 MB; requests 40–48 G; CPU analysis jobs (thread-capped) go only here; total requested ≤ 80 % | 1 GPU job running + 1 queued |
| `<ws2-node>` 5070 Ti 16 GB | ≤ 13.0 GiB (80 %) | trainings 10.87–11.2 GB (≈ 64–66 %); p3_test 7.6–7.9 GB; **P3E_CK up to 13486 MiB (82.7 %)** | RealMemory 55000 MB; request 40 G; RSS 6–7 GB | 1 running + 1 queued |
| `<ws3-node>` 5070 Ti 16 GB | ≤ 13.0 GiB; watchdog stop at 85 % | tests 8716 MiB (53.5 %); P3EL 9905 MiB (60.8 %); tree RSS 6.0–9.8 GiB | RealMemory 27000 MB; one job ≤ 16 GiB (watchdog stop); node MemAvailable stop < 6 GiB | 1 (strict chain) |
| `<ws4-node>` 5070 Ti 16 GB | ≤ 13.0 GiB; smoke gate 13.6 GB; watchdog stop at 85 % | expected: EVAL ≈ P3EL ≤ 10.4 GB; SMOKE ≈ 10.9 GB (ws2 analogue), RSS ≤ 6.5 GB | MemTotal 30.7 GiB, RealMemory 27000 MB; one job ≤ 16 GiB (≈ 52 % of RAM, < 20 GB node total); nothing else runs there | 1 (strict chain) |

Across all four nodes:
- One heavy job per GPU (one GPU per node, gres gpu:1). No distributed training.
- On OOM or a guard stop: FAIL with logs kept, never retried, never re-configured.

## Tests and dry runs (all on the 16:10:27Z snapshot)

- **Unit tests,** `tests/test_w30i_ws4.py` (9 tests; the smoke runs end to end on the real Trainer with fakes):
  - YAML lane / chain / hygiene;
  - the EVAL grid and its parity reference;
  - the smoke equals the ws2 recipe;
  - the `sha_vs_identical` rule;
  - fake gen_eval: the gate passes on identical bytes and fails on changed bytes and on a missing reference;
  - the default stays informational;
  - a non-bool gate is refused before generation.
- **Full expr4 suite** (at 8d72859, 49 min): 1026 passed, 6 skipped, 5 failed. Not caused by 30i, except the 2 extra
  entries in `test_v1_ddpo`, which rev 2 fixes:
  - `test_ext_infer::test_handlers_cover_contract` and the two `test_reg_match` float-equality tests also fail at base
    947acf0 (checked);
  - `test_trainer_common::test_run_cli_dry_run` passes from an ASCII path at both base and head. It fails only under
    the non-ASCII worktree path with `-X utf8` (subprocess stdout decodes to None);
  - `test_v1_ddpo::test_existing_yamls_resolve_byte_identically` was stale since wave 29 (9 `W29_` entries); 30i added
    `W30I_WS4_SMOKE/{ddpo_g4,nft_g4}`.
  - Rev 2: `test_w30i_ws4` (9) and `test_v1_ddpo` (11) pass.
- **Rev 2 rebuild:** dry run PASS (simulate 204/204 identical decisions; EVAL READY; SMOKE "waits for
  e4x_W30I_WS4_EVAL"); fake deploy, duplicate refusal and rollback PASS; negative / policy tests 19/19, including six M1
  cases; launch lane-3 11/11; watchdog simulation PASS.
- **Build:** 2 items, 4 skipped (the same pre-existing ambiguous / unordered YAMLs as earlier waves), 575 already deployed, changed code advance/gates/run.slurm.
- **dryrun.sh 30i** (fake stage, fake squeue with the 4 live queued e4x jobs):
  - precheck, verify-items and pending PASS: the 4 queued jobs are allowed, "gates.py verified neutral for them";
  - **simulate: 204 / 204 pre-existing unrecorded items give identical decisions;**
  - EVAL READY, SMOKE WAIT on EVAL;
  - fake deploy, duplicate refusal and rollback PASS;
  - SHA256SUMS verifies after rollback.
- **Policy negative tests** (`neg_pending30i.py`), 13/13:
  - a run_job.py change → refused;
  - a non-neutral gates.py (lane-0 bound lowered) → refused, naming the 2 lane-0 queued items;
  - advance + run.slurm only → allowed;
  - a non-e4x pending job → refused;
  - an e4x job without a ticket → refused;
  - run_job importing advance → refused;
  - nothing queued → PASS;
  - shared CLAP allowed on lanes 1/2/3, refused on lanes 0/4.
- **advance.launch, stubbed Slurm** (`launch_lane3_test30i.py`), 11/11:
  - a lane-3 expr4 item is submitted with `--nodelist=<ws4-node> --mem=16G --cpus-per-task=8 --gres=gpu:1`, a queue-mode sinfo on the fourth node, a ticket boundary of None, and no `safe_boundary` call;
  - a non-expr4 item on lane 3, and a lane-2 expr4 item, still require the boundary (old behaviour);
  - run.slurm maps lane 3 to the fourth node;
  - gates bounds for lane 3; lane 4 refused.
- **Watchdog, simulated memory pressure** for a lane-3 ticket (`watchdog_sim30i.sh`, the unchanged 27a launcher, fake nvidia-smi):
  - host tree memory ≥ request → stopped;
  - card 14000/16303 MiB (85.9 %) → stopped in 1 s;
  - card 12990 MiB (79.7 %) → runs to COMPLETED;
  - STOP_REQUEST → stopped;
  - the node-MemAvailable guard was not simulated.
- **Hygiene:** grep of the committed files finds no account, host, home or shared-user paths, local paths or emails. Diffs and the spec are sanitized (`<ws4-node>`, `<SHARED>`).

**Not verified before deploy (by design):**
- a real GPU run on the fourth card: that is the qualification itself;
- a real Slurm submission to the fourth node;
- run.slurm's hostname check on that node.

## Risks and open items

1. **P3E_CK on the second GPU** has peaked at 13486 MiB (82.7 %), above the user's 80 % planning budget though below 85 %.
   - These are deployed, pre-registered items. Five remain: R2_s43/s44_S5 and R3_s42/43/44_S5.
   - The S5 checkpoint evaluations have run safely many times at 14.04–14.14 GB whole card (torch 9.1 GB), with about 2.9 GB of headroom on the card. Over 20 P3E_CK runs passed in all.
   - They cannot be changed without a new review. Flagged for the coordinator: accept, or hold them, which delays the P3E statistics.
2. **The parity gate may FAIL:** the fourth node's kernel differs from the third's. That leaves lane 3 unqualified, with no retry and nothing else blocked. A human then decides whether a statistical (non-byte) parity standard is acceptable.
3. **Controller code change:**
   - Deploy needs the queued-jobs exception (tested).
   - The residual rename race remains: a job whose start-time `sha256sum --check` falls within the back-to-back renames ends REVIEW. The deploy names any job that started during it.
   - The first live lane-3 tick is the first real use of the advance.py change.
4. **Slurm does not enforce `--mem`.** Host protection is the polling watchdog, as on the third GPU.
5. **Lane 3 will sit idle after qualification** unless the user approves a prereg amendment (XM: −63 h; wave-28 original recipe: −8.2 h) or new reviewed work that fits 16 GB, for example the conditional eps × KL control.
6. **Pins:** if the live plan or code changes before deploy, p24 refuses; repin, rebuild and re-review.

## Deploy (main session, only after an ADOPT review)

The procedure is the same as for wave 29.

1. **Review file.** The reviewer writes `phase24_candidate/INDEPENDENT_REVIEW_P30I.md` with these header lines:
   - `DISPOSITION: ADOPT`
   - `CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS`
   - the manifest `2353f3ba…` (rev 2)
   - `REVIEWER: Claude-independent`
   - `AUTHOR: Claude`
   - `AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2`
2. **Deploy.** Run in WSL: `phase24_candidate/deploy_p24_from_wsl.sh p25_spec_30i.json <report sha256>`.
   - The deploy holds HOLD + advance.lock + submit.lock.
   - It re-runs precheck, pending and simulate under the locks.
   - It renames the 3 code files, then plan.json, then SHA256SUMS last.
   - It leaves a rollback script in `after10/`.
3. **If pending refuses** (for example, a non-e4x controller job is pending or a job is starting), use `start_deploy_waiter_from_wsl.sh`.
4. **After deploy.** The next tick should submit `e4x_W30I_WS4_EVAL` to the fourth node, and the qualification takes about 30 min.
   - Check its `checks.json` sha_vs (100/100 equal) and the launcher peaks.
   - Then check that the smoke's `*_le_12.8gb` / `*_le_13.6gb` checks pass.

## Wave 30i-Bp rev 2 (review P30IBP B1, fix (b)): third-GPU training qualification

- New item W30I_WS3_SMOKE: the exact W30I_WS4_SMOKE recipe on lane 2 (third GPU).
  - Real G4 DDPO + NFT, 3 rounds each, resume, EVD, `*_le_12.8gb` / `*_le_13.6gb` checks.
  - 12 GB / 8 CPUs, wave-27a watchdog launcher, priority 899, after [X00_devset].
- XM DDPO s42-s44 wait for its PASS (lane_set after_add).
- **Note (coordinator decision): the lane-2 inference-only rule is lifted for the three XM DDPO items only.**
  - It applies only after W30I_WS3_SMOKE PASSes.
  - ws3 has the same hardware as ws4 (RTX 5070 Ti 16 GB, about 27 GB node RAM), and ws4 has trained since W30I_WS4_SMOKE
    PASSed.
  - A smoke FAIL is not retried; XM DDPO then stays blocked until a reviewed change.
- p24 lane-2 analogue of the P30I M1 rule: a lane_set move to lane 2, or a new lane-2 training-type item, needs
  W30I_WS3_SMOKE in its after. Negative tests are included.
- Build: manifest ec288706…, spec cbe0a543…, plan 1542ffa9…; source bcbb77f, re-pinned to the 18:07:25Z snapshot (same plan
  ca2226e1 / SHA256SUMS 64341c4e).
- Results:
  - dry run PASS (193 identical decisions plus 6 moved items checked; fake deploy / duplicate / rollback PASS);
  - negative tests 11/11;
  - replay: 0 pre-existing items later in 12 cases, lane-2 slack 1.7-6.9 h, deploy by 21:30Z.
- Details: `wave30ibp/ETA_30IBP_REV2.md`.
