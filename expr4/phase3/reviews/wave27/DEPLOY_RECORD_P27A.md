# Deploy record: wave 27a (third GPU, lane 2 = ws3: P3EL listening audio + V1C formal test100 incl. v1 DDPO)

- **Authorization.**
  - User chat 2026-12-22, the third-machine rules: watchdog 0.5–1 s, RAM 14 GiB warn / 16 GiB stop, VRAM 85 % stop of own job only, the required tests, "software, not cgroup", inference / evaluation first.
  - The three-task directive: add DDPO to the V1C formal test100, with identical generation / evaluation conditions and the training-parameter differences recorded.
  - 「全部授權你部署 然後自主推進」.
- **Deployed.** 2026-12-22T05:36:49Z.
  - Plan `02bb0651…` → `1337c88a…`.
  - gates.py replaced. `SHA256SUMS` OK, no HOLD file, cron entries intact.
  - The next tick (05:37:01Z) submitted `P3EL_R1_s42_u200`, which was RUNNING on ws3 at 05:37Z.
- **Change.**
  - gates.py adds lane 2 with `EXPR4_BOUNDS[2] = 16 GiB / 8 CPUs / 600 min`. The lane 0/1 bounds are byte-identical.
  - `max_active` goes 4 → 5. Each lane stays capped at 2 jobs.
  - New launcher bundle `expr4_w27a_launch_v1`: the memory watchdog.
  - Wave bundle `expr4_w27a_v1`, manifest `b59ec1b4…`, 783 files, from branch `codex/w27-ws3` at 0512abe.
  - 10 new items, all on lane 2, priority 11–20. They form one strict `after_ended` chain, so only one of our jobs runs on ws3 at a time:
    - `P3EL_R1_s42_u200`
    - `V1C_TEST_BASE`
    - `V1C_TEST_s42/s43/s44` (v1 NFT formal + c=1)
    - `V1C_TEST_STATS`
    - `V1C_TEST_DDPO_s42/s43/s44` (each after its `P2_V1D_ddpo_formal_s4X`)
    - `V1C_STATS_DDPO`
- **Watchdog** (software protection, NOT a cgroup hard limit; Slurm on this cluster does not enforce `--mem`).
  - Every 0.5 s it samples host memory (RSS + swap) of the job's whole process tree.
  - Thresholds:
    - warns at 14 GiB;
    - stops at 16 GiB (SIGTERM, then SIGKILL);
    - stops at VRAM ≥ 85 % (nvidia-smi, about 1 s);
    - stops at node MemAvailable < 6 GiB.
  - It signals only its own process group. There is no retry after OOM and no batch change.
  - ws3 smoke 3 measurements: memory stop at 16.5 GiB; SIGTERM-ignoring child SIGKILLed; spike caught in 1.0 s; VRAM stop at 88.1 %; orphans cleaned in 10.6 s after the launcher was killed; resume after a stop works.
- **Fixes found while building, both before any V1C result.**
  1. **Init seed (86d0607).** The s43/s44 v1 checkpoints would have failed the reference check. The test policy hard-coded LoRA init seed 42, but those runs used 43/44.
     - ext_state now uses the run's own seed from its resolved config, with three fingerprints that must agree.
     - The check itself is unchanged.
     - Test over {nft, ddpo} × {42, 43, 44}.
  2. **GPU peak (6058bd7, b8058af).**
     - V1C peaked at 84.6 % VRAM, because the v1 generator stayed resident while the scorers ran.
     - Every clip is now generated first, then the generator is freed, then scoring runs.
     - The peak is now 53.5 % (8.7 / 16.3 GiB), with RSS 8.1 GiB.
     - Real-clip invariance: CLAP / KL / M3 Δ = 0; Audiobox |Δ| ≤ 4.8e-7.
     - Batch sizes are unchanged.
- **Prereg.** `expr4/phase3/docs/V1C_PREREG.md` rev 1 (08:41 TW) predates the code and every smoke. Rev 2–4 are amendments before any V1C record; the decision rules are unchanged.
- **Tool.** p24 pending policy: a wave that changes only gates.py may deploy while queued e4x jobs exist, if `gates_neutral` shows the same five results per queued item under the old and new gates.
  - At deploy this was verified for `P3E_R1_s43_S5`.
  - The reviewer checked it on the real controller: 59 items, no difference.
  - Negative tests flagged exactly the right items.
- **Review.** `INDEPENDENT_REVIEW_P27A.md`, ADOPT, no blocker. Non-blocking N1–N9:
  - N1: the VRAM guard is inactive if nvidia-smi fails or hangs.
  - N2: a single clip generation can be retried in-process up to 2 times with the same seed.
  - N4: the prereg parameter table lacks rows for DDPO's Flow-SDE rollouts, the policy class and the DDPO stop guards.
  - N6: if V1D s42 fails, the DDPO test chain waits and needs a manual close-out.
  - N9: wording in BUILD_REPORT.
- **Expected times on ws3** (measured 1.7 s per clip to generate, 0.7 s per clip to score):

  | item | minutes |
  |---|---|
  | P3EL | ~15 |
  | V1C_TEST_BASE | ~5 |
  | V1C_TEST_s4X | ~9 each |
  | V1C_TEST_DDPO_s4X | ~5 each, after V1D training |
  | STATS items | ≤ 10 each |

- **Rollback.** `rollback-phase24-27a-*.sh`. It refuses once any 27a item has a record; P3EL got one at 05:37Z.
