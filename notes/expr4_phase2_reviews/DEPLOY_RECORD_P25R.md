# Deploy record — wave 25r (`expr4_phase2_w25r_gates_rubloo_v1`)

- Deployed: 2026-12-20T11:28:01Z, deploy rc=0.
- Bundle manifest: 1aa52f2f2af3ea24ba8bbea826d2ec2f8db1347a0e9e438e644a722604ef3240 (328 files), 22 items.
- Plan: base 0995e459 (after 25q) → 5f2d9d12. Existing code hashes changed: none.
- Independent review: `INDEPENDENT_REVIEW_P25R.md`, ADOPT 6/6, sha256 56e2547929fed502a3b13d1f33dc62ad4671c2f77f5021cc14557876f17cf3e5.
- Jobs that were queued at deploy and allowed: e4x_P2_AR_pi_d12_s43 (PENDING), e4x_P2_V1_smoke_ws2 (PENDING). No job was cancelled.
- Every new item was in WAIT state right after deploy (gates wait for their s42 cells or the v1 Base EVD; LOO waits for P2_B3_DDPO_smoke to end).
- The controller keeps a pre-deploy backup and a rollback script, both named `*-phase24-25r-20261220T112801Z` in the controller directory.

## D1 (deploy-time check required by the review)

Checked at 2026-12-20T11:27:27Z, just before deploy. Not one of the s42 inputs had a result, so nobody could have looked at one:

| Item | ext STATUS | Controller record |
|---|---|---|
| P2_LR_ddpo_lr1e4_s42 | none | none |
| P2_LR_ddpo_lr4e5_s42 | none | none |
| P2_LR_nft_lr6e4_weak_s42 | none | none |
| P2_LR_nft_lr6e4_strong_s42 | none | none |
| P2_V1_nft_formal_s42 | none | none |
| P2_V1_nft_strong_s42 | none | none |

## N2 (review note)

The bundle includes the 25q amendment A2 files (`ext/analysis/p2_ddpo_b3.py`, `ext/docs/PHASE2_DDPO_B3_PREREG.md`). Their content equals commit 5e320d7; only the line endings differ.

## Review conditions C1–C3

Closed on 2026-12-20, after deploy and before any gated or LOO result existed: `PHASE2_W25R_PREREG.md` §9 (A1) covers C3, and `PHASE2_W25R_RUB_LOO_PREREG.md` §5 (A1) covers C1 and C2. The amendments change wording only; thresholds, code and YAMLs are unchanged.
