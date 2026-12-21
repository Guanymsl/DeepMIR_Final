# Deploy record — wave 26l (reference regularization vs the LR-3e-4 collapse)

- **Deployed:** 2026-12-21T13:22:17Z.
  - Plan `fa4c2a84` → `c5e3659681801fb2…`, 551 items, verified on the live controller at 13:22:26Z.
  - Bundle `expr4_phase3_w26l_v1`, manifest `4505c301…` (735 files), from `codex/w26l` c5798f4.
  - No code change.
  - Precheck, verify-items (9), fake deploy, duplicate refusal and rollback dry run all PASS.
- **Items (9), all on lane 1 (RTX 5070 Ti), priorities 238–246:**
  - `P2_RSL_lr3e4_c1`, `P2_RSL_lr3e4_c1e2` and `P2_RSL_lr2e4`, each at s42, s43 and s44.
  - The s43/s44 items wait for their own s42 arm, with no metric condition.
  - Prereg: `ext/docs/PHASE2X_W26L_PREREG.md`.
- **Review:** `INDEPENDENT_REVIEW_P26L.md`, ADOPT, no blockers.
  - Its non-blocking analysis-rule findings (S1–S5, C1, C2) are closed by amendment W26L-1.
  - W26L-1 was written 13:30Z, after the deployment and before any 26l arm started. It changes no arm.
  - The deployed bundle carries the prereg text without the amendment. The amendment is authoritative for the analysis.
- **Lab tests (Linux, CPU, all rc 0):**
  - test_w26l_rsl 19, test_ext_train_yaml 135, test_w26j_seed_reps 45, test_rubric_port 52, test_adaptive_reference_v2 43, test_reg_match 21;
  - test_phase2_w25r_gates 76, test_w26j_rep_gates 107, test_p3_evd 18, test_phase3_port 7, test_ext_train_variant 14 + 1 skipped, test_phase2_w25s_numerics 63.
- **Compute:** about 7.5 h on the 5070 Ti. Unconditional.
