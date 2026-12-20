# Deploy record — wave 25s (expr4_phase2_w25s_numerics_v1)

- **Deployed:** 2026-12-20T16:07:54Z (12/21 00:07 Taiwan), via `deploy_p24_from_wsl.sh p25_spec_25s.json 09f87414…`.
- **Review:** `INDEPENDENT_REVIEW_P25S.md`, sha256 09f874144ee4256292a807c7a2e15f41b09b6d1121a18c8e5072674474faa52f.
  - DISPOSITION ADOPT, REVIEWER Claude-independent.
  - Conditions C1/C2 are recorded in `expr4/ext/docs/PHASE2_W25S_AMENDMENT_A1.md`, written before deployment.
- **Bundle:** manifest 8aaf50e61d49… (362 files), deployed unchanged. Code changed in the controller: none.
- **Plan:** 5f2d9d12 → aad83f67; 292 existing items unchanged plus 4 new.
- **Deploy-time checks:**
  - precheck PASS and verify-items PASS (3 pre-existing YAMLs skipped, as at review time);
  - simulate: 60 pre-existing items without a record give identical decisions;
  - queued jobs at deploy, left untouched: RUBLOO ts4 and LR nft lr6e4 weak (both PENDING).
- **Items:**

| item | lane | prio | decision at deploy |
|---|---|---|---|
| e4x_P2_NUMA_refdev_unified | 1 (RTX 5070 Ti) | 85 | READY |
| e4x_P2_NUMB_b3lin_replay | 1 | 86 | READY |
| e4x_P2_NUMB_b3lin_gate | 1 | 87 | WAIT (after replay) |
| e4x_P2_B3FP32_DDPO_s42_R04 | 0 (RTX 5090) | 140 | WAIT (after gate); runs after every lane-0 item with prio < 140 |

- **Rollback:** a rollback script and a pre-deploy backup exist in the controller directory (`<CTRL>/rollback-phase24-25s-20261220T160754Z.sh`).
