# Deploy record: wave 26m (priority only: the Multi-Reward Ensemble listening audio first)

- **Authorization.** User chat on 2026-12-21, about 13:30Z. The user authorized raising `P3D_EVD_s42` through the existing controller, using a reviewed, safe priority change at the next GPU job switch point, with:
  - no interruption of running jobs;
  - no duplicates;
  - no resubmission.
- **Deployed.** 2026-12-21T13:40:04Z.
  - Plan `c5e36596` → `afd14a24156deaaf…`, 551 items, unchanged count.
  - Verified on the live controller at 13:40:12Z:
    - P3D priority = 10;
    - SHA256SUMS OK;
    - no HOLD;
    - cron = 2.
- **Change.** `e4x_P3D_EVD_s42`: priority 900 → 10. That is the whole plan diff: one field.
  - No new item, no code change, no plan value.
  - `priority` is not pinned by an item's review (`gates.EXPR4_ITEM_KEYS`). The item's 26k review, its digest (f144b289…), its bundle and its payload all stay valid.
  - The wave bundle `expr4_phase3_w26m_v1` is byte-identical to 26l's (manifest `4505c301…`). No item pins it.
- **Tool.** The deploy tool `p24.py` gains the optional spec key `priority_set {item: [old, new]}`. The diff is in `phase3/tools/p24_priority_set_26m.diff`. It is refused when:
  - the item has any trace;
  - a controller Slurm job of that name exists;
  - the old priority does not match.
  
  With an empty `priority_set`, the tool behaves exactly as in 26l.
- **Tests.**
  - Negative tests 9/9, run by the author and re-run by the reviewer.
  - Dry run PASS: fake deploy, duplicate refusal, rollback.
  - Simulation: 194 not-yet-run items with identical decisions.
- **Review.** `INDEPENDENT_REVIEW_P26M.md`, ADOPT, no blockers.
- **Switch point.**
  - At deploy, lane 0 was running `P3E_R1_s42_S4`, with `P3E_R2_s42_S4` already queued in Slurm. Neither was touched.
  - P3D takes the next freed lane-0 queue slot and runs after R2_S4.
  - Expected: P3D starts about 14:25Z and its audio is done about 14:50–15:00Z.
- **Why.** The listening audio is about 20 GPU minutes with a human-data dependency downstream. At priority 900 it would have waited behind more than 150 h of queued work.
  - User rule (2026-12-21): schedule for overall completion time and dependencies, not GPU utilization alone.
