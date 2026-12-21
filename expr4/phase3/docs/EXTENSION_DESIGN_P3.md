# Phase 3 conditional extension to 100 / 200 updates — design only, NOT deployed

Written 2026-12-20 16:05Z (12/21 00:05 Taiwan), before any Phase 3 result. The user asked for this design to be ready
in advance. It will not be deployed until two things exist: the official 50-update validation results, and
confirmation from the teammate and the user. The official Phase 3 budget (3 × 50 updates) is unchanged by this file.

## 1. When the extension may be proposed (all must hold)

1. All three arms finished S3 (update 50) with no prereg §5 stop rule triggered.
2. The A1.6 diagnosis was computed for every arm.
3. For R0, at least one of D-STEP or D-EMA holds.
4. If D-REF holds for an arm, the extension report must state that more updates at c_ref = 1 are expected to change
   that arm little. Changing c_ref is a different experiment, outside this design.
5. The teammate and the user confirm in writing. The confirmation is recorded in the deploy record.

The extension never applies to a single arm. All three arms are extended together, or none is.

## 2. Design

- **What continues:** the SAME runs resume from update 50, restoring raw weights, EMA, optimizer, RNG and counters.
  There is no restart and no change of any setting:
  - LR 4e-5, c_ref 1, EMA .99 (it keeps accumulating);
  - 4 × 4 batches, 4 timesteps, the same prompt schedule continued deterministically.
- **Stages:**
  - S4: updates 51–100. Checkpoints and validation at 75 and 100: EMA and raw in-chain on lane 0, plus a lane-1
    raw/EMA item.
  - S5: updates 101–200, run only if S4 passes and its own gate passes. Checkpoints and validation at 125, 150, 175
    and 200.
- **S4 → S5 gate (mechanical):** no stop rule triggered, AND (raw cumulative drift grew ≥ 10% from update 75 to 100,
  OR raw val M3 at 100 > at 50). Otherwise stop at 100: "plateau".
- **Test:** EMA at the final reached update (100 or 200), plus raw. The validation-selected rule of prereg §7 is
  applied to the extended checkpoint set. The 50-update test results stay as they are and are never replaced.
- **EMA expectation:** at update 100 the EMA keeps 0.99^100 = 0.366 of its weight on the init; at 200, 0.134. So EMA
  dilution falls with length, and any EMA-vs-raw gap should shrink. This is a prediction, recorded now.

## 3. Compute (estimate; will be replaced by the S1 throughput measurement)

Basis: Phase 2 formal NFT took about 72 min for 200 updates of 1 prompt × 4 clips × 4 timesteps on the RTX 5090, about
22 s per update. Phase 3 does 4× the rollout and backward work per update (16 clips), so about 86–90 s per update. Each
validation pass (20 clips plus scoring) is estimated at about 5 min per weight set.

| Step | Updates per arm | Rollouts per arm | Training per arm | Validation per arm (lane 0) | 3 arms, lane 0 |
|---|---|---|---|---|---|
| S4 (50 → 100) | 50 | 800 | ≈ 1.2 h | 2 ckpt × 2 weight sets ≈ 0.3 h | ≈ 4.5 h |
| S5 (100 → 200) | 100 | 1,600 | ≈ 2.4 h | 4 ckpt × 2 ≈ 0.7 h | ≈ 9.3 h |
| Test (final EMA + raw, 100 prompts) | — | — | — | ≈ 0.7 h | ≈ 2.0 h |

- **To 100:** about 6.5 h on the RTX 5090 (S4 + test).
- **To 200:** about 16 h in total (S4 + S5 + test).
- **Lane 1** (raw/EMA analysis items) adds about 0.5 h per arm-stage on the RTX 5070 Ti, in parallel, without delaying
  lane 0.
- **Extended budget:**
  - To 100: +150 optimizer updates, +2,400 rollouts, +9,600 sample-timestep terms.
  - To 200: a further +300, +4,800 and +19,200.
