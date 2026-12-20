# Wave 25s — amendment A1 (2026-12-20 ~16:20Z, written before deployment and before any 25s result)

Source: independent review `notes/expr4_phase2_reviews/INDEPENDENT_REVIEW_P25S.md` (ADOPT; conditions C1–C2 and
deploy check D1). Nothing executed changes: the reviewed bundle (manifest 8aaf50e6…, 362 files) is deployed as is.
This file amends only how results are read and reported (`PHASE2_W25S_NUMERICS_PREREG.md` stays unedited).

## C1 — the fp32 corrected B3 item runs on a different card from the formal R04

- **The cross-card problem:**
  - The formal `P2_B3_DDPO_s42_R04` ran on lane 1 (RTX 5070 Ti). `P2_B3FP32_DDPO_s42_R04` runs on lane 0 (RTX 5090),
    chosen because the fp32 decoder may not fit in 16 GB.
  - Its cohort is regenerated with bf16 rollouts on the 5090, so it is not guaranteed to be the same cohort as the
    formal run. Prereg §5.3 says "same cohort"; this deployment cannot guarantee that.
- **Reporting rule:** the fp32 item's report compares cohort_sha256 cell by cell with the formal R04.
  - Cells whose cohort differs are labelled "different cohort (cross-card)". They are never used to attribute the
    formal failure to bf16 precision.
  - Evidence that bf16 caused the formal failure can come only from the same-card replay (`P2_NUMB_b3lin_replay`,
    lane 1) together with gate condition C2 of `b3_numerical`.
- **Unchanged:** the formal R04 FAIL stays FAIL, and the tolerance stays .05.

## C2 — "fp32" label

- A number may be called fp32 only if its record shows `half_output_calls == 0`.
- Records with half_output_calls > 0 are reported as "mixed precision (uncaught bf16 casts)".

## D1 — deploy-time check

- precheck and verify-items are re-run against the live plan at deploy time. The deploy tool refuses if the live plan
  differs from the reviewed base.

## Noted, not changed

- **F3:** a non-OOM error in the fp32 part of `refdev_unified` fails the whole item and loses the bf16 results. A
  failure is reported as such and never silently retried.
- **F4:** if the 5070 Ti frozen-hash/fingerprint check fails, the item FAILs before computing anything. That is a
  hardware-fingerprint finding, not a result.
