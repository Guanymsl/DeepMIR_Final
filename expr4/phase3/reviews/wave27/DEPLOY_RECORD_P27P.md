# Deploy record: wave 27p (priority only: defer XM / REG / Rubric full pilot / RSF / RSL)

- **Authorization.** User chat, 2026-12-22, the three-task directive (received before this deploy): concentrate the remaining days on three tasks (ACE-Step 1.5 R0 vs R1 vs R2; ACE-Step v1 Base vs DDPO vs DiffusionNFT; v1 + Multi-Reward Mean Ensemble). The not-yet-started XM, REG, Rubric full pilot and RSF/RSL items are deferred, with their settings and existing results kept. Running experiments are not stopped, and the user's own Slurm job `csi-umi-q4` is not touched.
- **Deployed** 2026-12-22T03:33:51Z.
  - Plan `afd14a24…` → `77cdc64f…`, 551 items, unchanged count.
  - Live check: plan sha `77cdc64f`, `SHA256SUMS` OK, no HOLD file, cron entries intact.
- **Change.** 42 items without any trace (record, ticket, result, artifact or Slurm job) get `priority` +750, which keeps their relative order:
  - lane 0: XM s42–s44 (6), REG (17), Rubric full pilot (smoke_full, base4030_5090, full_pilot25_s42, full_gate), 150–213 → 900–963;
  - lane 1: RSF s44 (6), RSL (9), 229–246 → 979–996.
- **Unchanged.** No item was added or removed, no controller code, no plan value.
  - `priority` is not pinned by an item's review (`gates.EXPR4_ITEM_KEYS`), so all 42 item digests and reviews stay valid.
  - The wave bundle `expr4_phase3_w27p_v1` is a rebuild of the 26l/26m source, byte-identical (manifest `4505c301…`). No item pins it.
- **Kept and not deferred:** every P3E item, v1 DDPO (`P2_V1D_*`), Rubric capacity s44 (`r32a64g` / `k40s3` / `ema09`, which is not in the user's defer list), and the queued and running jobs.
- **Tests.**
  - Dry run PASS (fake deploy, duplicate refusal, rollback).
  - Simulation: 127 items without a record, identical decisions.
  - Pending-job policy at deploy: the 3 queued P3E jobs were allowed (items unchanged). `RSF_p8bstd_s43` was RUNNING.
- **Review.** `INDEPENDENT_REVIEW_P27P.md`, ADOPT, no blocker. Main non-blocking finding N1: a priority change is not a hold. When no kept item is ready, a ready deferred item can still take a free lane slot (the controller never preempts) and delay a P3E CK / TEST_STATS item that becomes ready later. Wave 27h addresses this with a `hold`.
- **Rollback.** The controller's `rollback-phase24-27p-*.sh` restores the old plan and SHA256SUMS. It refuses once any of the 42 items has a trace.
