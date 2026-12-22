# Wave 30i records (built 2026-12-22, UTC; not deployed at the time of writing)

| wave | status | content | record |
|---|---|---|---|
| 30i | built, dry run PASS, awaiting independent review | fourth GPU as lane 3 (controller NODES / run.slurm / gates bounds), qualification chain W30I_WS4_EVAL (byte parity vs the third GPU) -> W30I_WS4_SMOKE (training + EVD memory peaks), max_active 5 -> 6, XM DDPO priority among fillers | `BUILD_REPORT_30I.md`, `ESTIMATE_30I.md`, `p25_spec_30i.json`, `diffs_30i/` |

## Rev 2 (deployed 2026-12-22T17:30:39Z) and wave 30i-Bp (built, not deployed)

- Rev 2 (commit 0d147f7, manifest 2353f3ba…, plan ca2226e1): review P30I fixes B1 (SMOKE after EVAL PASS), m3
  (12 GB), M1(a) (p24 refuses a lane-3 item without both W30I items in `after`). See BUILD_REPORT_30I.md.
- Wave 30i-Bp (commit d36b1cc, bundle expr4_w30ibp_v1, manifest 4e2bb1fb…, new plan 63e086e5…; spec
  `wave30ibp/p25_spec_30ibp.json`): XM_EPS_PREREG amendments 1 / 1b. p24 `lane_set` moves the six not-yet-started XM
  trainings: DDPO arm to lane 2 (third GPU; same-node Base = the Base clips of P3EL_R1_s42_u200), NFT arm to lane 3 after
  both W30I items and the new P2_WS4_base_evd. Each moved item gets a new review on this bundle; the superseded review is
  backed up and restored by the rollback. Replay: `wave30ibp/ETA_30IBP.md` (0 delay to existing items).
