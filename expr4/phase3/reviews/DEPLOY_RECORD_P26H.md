# Deploy record — wave 26h (Flow-SDE DDPO on the ACE-Step v1 backend, RTX 5090)

- **Deployed:** 2026-12-21T05:57:47Z. Plan `1c68be13` → `dde7c34ee5ad02bb…` (385 items, verified on the live controller), bundle `expr4_phase3_w26h_v1` (manifest `0ba6d778…`, 524 files). Precheck, verify-items, fake deploy, duplicate refusal and rollback dry run all PASS. No controller change.
- **Items (4, lane 0, priorities 152–155):**
  - `P2_V1D_smoke` runs with the zero-parity gate (`ddpo_gates.parity_events_max 0`).
  - `P2_V1D_ddpo_formal_s42` runs after the smoke.
  - `P2_V1D_ddpo_formal_s43/s44` run after s42 PASS. This gate does not depend on any metric value.
  - Every item waits on `P3X_TEST_R{0,1,2}_s44` ending.
- **Code:**
  - Merge of `codex/x-v1ddpo` (791915f): new `algorithms/policy_v1_ddpo.py` plus opt-in routing in `ext/train_variant.py`.
  - The lead resolved a `_code_record` conflict with AR2.
  - Test commits: 4b73e33 (priorities) and 26edf5c (the golden-file extras rule for 26f/26g YAMLs; all 175 golden records still byte-identical).
  - Lab Linux CPU (summary and rc read): 16 test files rc 0, including v1_ddpo 11 and policy_v1 15.
  - `test_ext_infer` fails 1 of 22 (`test_handlers_cover_contract`). The lead reproduced the same failure on base b1ba8eb in the same lab directory, so it is pre-existing and not caused by this wave.
- **Review:** `INDEPENDENT_REVIEW_P26H.md` (sha256 dfa5cc8d…), ADOPT, no blockers. The reviewer checked the bundle against commit 26edf5c and the zero-parity gate path.
- **Effect:** about 2.9 GPU-h on the 5090 after the Phase 3 chain, the 26e gates and the 26f XM items.
