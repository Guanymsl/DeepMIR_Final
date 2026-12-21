# Deploy record — wave 26k (26j Part B replication gates + Phase 3 D100 evd)

## Deployment
- **When:** 2026-12-21T12:47:23Z.
- **Plan:** `d19b19a5` → `fa4c2a84165d6621…`, 542 items. Verified on the live controller at 12:47:39Z.
- **Bundle:** `expr4_phase3_w26k_v1`, manifest `8db39583…` (721 files).
- **Source:** `codex/w26k-deploy` e76e1f9. It merges `codex/w26j-partb-wip` 425cefc and `codex/p3-evd` 364bc7c onto integration tip 88a3774.
- **Controller code:** unchanged.
- **Pre-deploy checks:** precheck, verify-items (17), fake deploy, duplicate refusal and rollback dry run all PASS.

## Items (17)

**REG matched-shape replication gates**
- Spec: `ext/docs/PHASE2X_W26J_PREREG.md` Part B and `PHASE2X_REG_PREREG.md` §7. Lane 0.
- `P2X_REG_rep_gate_ddpo` (204): G1 HOLD check, then G2 T1–T4.
- `P2X_REG_rep_gate_nft` (205): G2 only.
- A gate PASS releases the s43/s44 replicates. The ddpo gate releases `ddpo_mse` and `ddpo_kl`; the nft gate releases `nft_wmse` and `nft_mse`. Priorities 206–213.
- Arm (c) `ddpo_wmse` is never replicated.

**AR2 replication gates**
- Spec: `PHASE2X_AR2_PREREG.md` §5 plus 修正 A1. Lane 1.
- `P2X_AR2_rep_gate_pirl` (214) and `P2X_AR2_rep_gate_piemadb` (215). Each calls the reviewed `ext/analysis/p2x_ar2_gate.py` `gate()`.
- A PASS releases that arm's s43/s44 replicates (216–219). These four files moved from `ext/gated/` to `ext/experiments/`; only `after`, priority and comment changed.

**Gates that do not qualify** end FAIL, and their replicates never start.

**`P3D_EVD_s42`**
- Lane 0, priority 900: it runs only when no other lane-0 item is ready.
- It runs D100 dev-set evd for the Phase 3 s42 R0/R1/R2 EMA u50 and raw u50 checkpoints, using the gen_eval model spec `p3:<ID>:<pick>`.
- Per-prompt seeds come from the same function as the 5090 Base evd `X01_cfg_1v7`. Dev set only; the TEST set is never read.
- Purpose:
  - a dev-set replication of the Phase 3 test finding (raw u50 low-pass drift);
  - audio for the human-evaluation session's request R1 (`final_project/deliverables_20261221/pair1_work/HUMAN_EVAL_REQUESTS.md`).
- The real checkpoints were checked read-only before deployment: r 8, α 8, `lora_scale` 1.0, sha256 equal to the P3_TEST records, and all 6 specs resolve.
- Ready at deployment.

## Reviews
- **`REVIEW_W26J_PARTB_CODE.md`:** line-by-line code review of the Part B gates. ADOPT, no blockers.
- **`INDEPENDENT_REVIEW_P26K.md`** (sha256 db30d782…): wave review covering the plan delta, bundle pinning and resume safety, P3D correctness and merge integrity. ADOPT, no blockers.
- **Non-blocking findings to act on later:**
  1. **Check the decision file when a gate FAILs.** A gate that crashes or times out also ends FAIL. After each of the four gates ends, check that `D100_GATE.json` / `AR2_GATE.json` exists. A FAIL without one is a crash. It needs a reviewed `_r2` retry and must not be reported as "did not replicate".
  2. **Stuck gates.** If an X or N arm FAILs, its gate WAITs indefinitely instead of ending FAIL. Nothing runs, but the item never finishes.
  3. **Error instead of a recorded decision.** D(N) = 0, a non-finite D, or a (c) arm whose STATUS stays RUNNING raises an error. No decision is recorded and nothing is released.
  4. **Different code_sha256 on replicates.** The replicates' STATUS `code_sha256` differs from their s42 sources because `gen.py` and `run_ext.py` are in CODE_FILES. The training-code record is unchanged. Compare training records, not this hash.
  5. **Stale test.** `test_ext_infer::test_handlers_cover_contract` is an old, stale assertion: it failed identically on 26j and on b1ba8eb. Update it in a later commit.

## Lab tests
- Merged tree, Linux lab host, CPU. All files rc 0 except the stale test:
  - test_w26j_rep_gates 107, test_p3_evd 18, test_reg_match 21, test_adaptive_reference_v2 43, test_phase2_w25r_gates 76, test_phase2_w25s_numerics 63, test_w26j_seed_reps 45;
  - test_phase3_ext 15, test_phase3_port 7, test_phase3_trainer 6, test_phase3_math 11, test_ext_train_yaml 135, test_rubric_port 52, test_v1_ddpo 11;
  - test_policy_v1 15, test_adaptive_reference_ctrl 55, test_reg_ckpt_diag 6, test_ext_train_variant 14 + 1 skipped.
- test_ext_infer: 1 known stale failure.

## Compute
- **Lane 0 if both REG gates PASS:** about 16 h at the time limits, nearer 8–10 h in practice. P3D adds about 20 min.
- **Lane 1 if both AR2 gates PASS:** about 5 h.
- All replicate work is conditional on its gate. It is not counted as confirmed GPU coverage.
