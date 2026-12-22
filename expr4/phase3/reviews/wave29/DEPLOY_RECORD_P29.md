# Deploy record: wave 29 (method pilots: Lagrangian spectral constraint, FOA, shared control, random-direction probe)

- **Authorization (user, 2026-12-22 evening).**
  - Turn the math review's negative results into research questions.
  - Test the spectral-constraint Lagrangian and similar methods on independent quality, not only on reduced spectral degradation, and check whether the hack moves elsewhere.
  - Budget: 3.6 GPU-h certain + up to 8.4 conditional. New GPU experiments go after waves 27/28 and after already-deployed work. Deploy after independent review without asking.
- **Deployed.** 2026-12-22T14:02:28Z, deploy rc 0.
  - Plan `02d82489…` → `320a43de…`.
  - Bundle `expr4_w29_v1`, manifest `6efb62a05ee4e2159b3a7747d1d656029be9d120d19203fcc9ff48956e58b22f` (1010 files), branch `codex/w29-pilots` at 0d22acf, merged into `codex/expr4-phase3`.
  - No controller code, priority or hold change. No existing item changed.
- **Items.** 30, all on lane 1 (ws2) as one strict chain, priorities 997 (s42), 998 (probe) and 999 (replication):
  - s42: CTL (λ≡0 control), FOA, BASEF (anchor table), LAG, then EV_BASE / EV ×3 (D100 only), then GATE_FOA / GATE_LAG / GATE_ANY;
  - then PROBE (forward only);
  - then s43 / s44 replication, which needs the s42 gates through `requires_pass`.
- **No delay to deployed work.** The chain root waits (`after_ended`) for CARD_STATS, FIGS_P3E, P3E_MATCHED and W28B_STATS_ALG, a list derived from the live snapshot.
  - The reviewer re-ran the replay with and without wave 29 at ×0.9 / ×1 / ×1.15: 0 of 155 existing items start or end later.
  - The result still holds at 1.5× wave-29 durations.
- **Review.** `INDEPENDENT_REVIEW_P29.md`: ADOPT, with two medium reading-rule items. Both are answered by `expr4/phase3/docs/W29_PILOT_PREREG_AMENDMENT_1.md`, committed before any wave-29 job starts:
  - R1: definitions of "replicated" and "improves independent quality";
  - R2: hack / anti-hack labels for two-sided flags.
- **Prereg.** `expr4/phase3/docs/W29_PILOT_PREREG.md`. Deviations from the MATH_RESULTS design, each justified there:
  - the Lagrangian anchor is the paired Base centroid, because R4 is brighter than Base;
  - FOA uses one feature (centroid) within groups of 4, because three features leave 0 dof;
  - Pilot C is left out, because the training-audio / FAD-reference overlap check was not done;
  - the probe uses the DriftBank.
- **ETA (UTC; TW = +8):**

  | milestone | point | ×0.9 | ×1.15 |
  |---|---|---|---|
  | first job | 12/23 02:37Z | 01:07Z | 04:47Z |
  | s42 gates | 12/23 06:38Z | 05:07Z | 09:58Z |
  | probe | 12/23 07:02Z | 05:30Z | 10:24Z |
  | all incl. replication | 12/23 14:19Z | 12:47Z | 19:40Z |

  GPU-h: 3.60 certain, 6.78 conditional (budget 3.6 + 8.4).
- **Risks.**
  - A barrier item put on HOLD or stopped blocks wave 29.
  - The gate and anchor-table runtimes are estimates.
  - If MuQ is unavailable, diversity falls back to VGGish, as preregistered.
  - FOA loses an expected 1/3 of the within-group signal.
- **Rollback.** `rollback-phase24-29-*.sh`. It refuses once any wave-29 item has a record.
