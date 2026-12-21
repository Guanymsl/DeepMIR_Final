# Deploy record — wave 26g (Adaptive Reference V2, RTX 5070 Ti)

- **Deployed:** 2026-12-21T05:17:38Z. Plan `6bf6a7bc` → `1c68be13a7717d5c…` (381 items, verified on the live controller), bundle `expr4_phase3_w26g_v1` (manifest `667769b2…`, 512 files). Precheck, verify-items, fake deploy, duplicate refusal and rollback dry run all PASS. No controller change.
- **Items (7, lane 1, priorities 160–166):**
  - `P2X_AR2_smoke`.
  - Arms `P2X_AR2_pirl_d12_s42` and `P2X_AR2_piemadb_d12_s42`, which WAIT on the smoke.
  - Same-card controls `P2X_AR2_ctl_{c3,pi,dual,prop}`.
  - The gated s43/s44 YAMLs stay in `ext/gated/`, not deployed.
- **Code:**
  - New `ext/adaptive_ref_v2.py` and 23 opt-in lines in `ext/train_variant.py` (merge of `codex/x-ar2` 4af1a35).
  - Test fix 7422570: the deployed YAMLs carry their wave priorities instead of the 150 placeholder.
  - Lab Linux CPU on the merged tree (summary and rc read): v2 42 passed, ctrl 55, ext_train_variant 14 passed + 1 skipped, port 7, math 11, w25r 76, ext_train_yaml 135, all rc 0. The first lab run failed 1 test on the priority placeholder, so I fixed and re-ran it rather than ignoring it.
- **Review:** `INDEPENDENT_REVIEW_P26G.md` (sha256 9ca95f2e…), ADOPT. The reviewer reproduced the bundle against `git show 7422570` and ran v2 + ctrl locally (97 passed).
- **Required fix A1 (applied after deploy, before any V2 result; analysis script only, not part of any item):** `p2x_ar2_gate.py` now computes G2 from the logged `reference_deviation` 10-round box mean for every run, instead of each controller's own `dual_D`. G1 counts the rail as c ≥ 0.999·hi. Prereg amendment A1 and `test_gate_amendment_a1` were added; the lab run gave 43 passed, rc 0. The s43/s44 wave reviewer must confirm A1.
- **Effect:** about 5.3 GPU-h on the 5070 Ti after the four short 26f arms. Phase 3 lane-0 items are unaffected. A Phase 3 lane-1 item (priority 84) can wait at most two running arms (latency only).
