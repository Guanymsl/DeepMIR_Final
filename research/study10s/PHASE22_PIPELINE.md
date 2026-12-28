# Phase 22: Track A formal pipeline (M3 reward, 10-s clips). Status 2026-12-16

**Live, no results yet.** Deployed 2026-12-16 03:57Z; fix phase 22b deployed 04:48Z; learning-rate screening has been running on both RTX 5070 Ti lanes since about
05:05Z. No screening score, checkpoint or training result has been produced or reviewed. Nothing here implies one.

Pre-registered rules: `docs/PREREG_P22_TRACK_A.md` (written before any screening data), `docs/SCREEN_GUARD_PREREG_2026-12-16.md`,
`docs/REWARD_HACKING_MONITOR_PREREG.md`. Authorization: `docs/M3_TRAINING_WAIVER_2026-12-16.md`. RM route: `M3_INTEGRATION.md`.

## 1. Design (19 items, seed 42, all through the single controller)

- **Lane 1** (one 5070 Ti) runs A3 (Standard NFT); **lane 2** (the other) runs A1 (Standard DDPO). One controller job per lane at a time.
- Per arm, in order:

| step | what |
|---|---|
| M3 smoke | Phase-20c harness with `--rm team`: forward determinism, resume from a mid-run state, rewind, abort probe; records VRAM and s/update |
| A0 screen reference (lane 1, shared) | untrained base, k = 0 on the 78 dev_screen_instr prompts, M3 scores, 2-prompt reproducibility check |
| LR screening, 3 runs per arm | 160 updates from the base, milestones 80/160; A3 lr {1e-5, 4e-5, 1e-4}, A1 lr {1e-4, 3e-4, 6e-4}; then k = 0 on 78 prompts from u160 (or the abort-time state) with M3 scores |
| Selection | computed once in the controller tick (`select_lr`), re-derived byte-for-byte before use; grid never extended; grid-edge pick reported |
| u160 panel + eval | dev_panel_instr, 20 prompts x k 0..15; M3, CLAP, Audiobox PQ/CE/CU/PC, MuQ-MuLan, diversity, bandwidth and silence metrics, flags against A0 |
| Formal run | exact fork of the selected screening run to 640 updates; launched only if the u160 eval is not DEGENERATE |
| u640 panel + eval | same as u160; any flag is only recorded |

- **Selection rule** (`train/screen_rules.py` v2.1, unchanged): eligible (guard OK, no ABORTED / UNSTABLE / TOO_SHORT / INCOMPLETE / MISSING_METRIC) and moving, best mean paired
  delta M3 versus A0, ties by paired bootstrap CI (B = 10 000), smallest lr among best and tied.
- **Collapse guard** (numeric, pre-registered with no Track A data): mean tail silence +0.50 s, share of clips with at least 3 s tail silence +0.10, silence fraction +0.05,
  clipping ratio +0.001, all versus A0; missing or non-finite quantity fails closed.
- **Not in Phase 22:** MQAScore, probe-set deviation report, a vocal-compliance model run (no 10-s pipeline yet). Audio is never regenerated or edited.
- **Environment pin:** subprocess transport, M3 revision pinned, rm file hashes and FREEZE verified, overlay route refused, writable locations restricted.
- **Estimates** (measured step times: A3 9.0 s/update, A1 11.3 s/update; generation 1.7 to 1.9 s/clip; M3 0.043 s/clip): each arm about 4 to 4.5 h in the expected case; worst
  case (all reservations) about 9 h per arm. The controller deadline is 2026-12-18 10:00 +08.

## 2. Review outcomes

- **Phase 22, independent review (separate Claude agent, not the author).** Round 1: REVISE (1 blocker, 2 major, 6 minor, 1 style). The blocker was a name clash in the eval driver that would
  have failed every u160 eval; the tests passed because none ran the eval entry point end to end. Major findings: a non-finite training stop was treated as a failed screen (ending the arm) instead of
  excluding that grid point as ABORTED; the DEGENERATE flag fired on metrics outside the pre-registration. All were fixed; round 2: **ADOPT** (math, code, literature, dataset, safety, resume checks PASS).
  Reviewer re-ran bundle tests 137/137 and controller tests 125/125.
- **Phase 22b, independent review: ADOPT** (0 blocker, 0 major, 1 minor, 3 style). The review confirmed the fix is minimal (3 bundle files) and found no further missing key between the launcher and the acceptance code.

## 3. What happened on 2026-12-16

1. The first two M3 smokes (t22_m3smoke_a3, _a1) **FAILED, and only because of a launcher bug**: the Phase 22 launcher never wrote `trainer_pin_ok`, which the smoke acceptance reads.
   The smoke's other checks passed on real M3 outputs. The A0 screen reference (separate item) PASSED.
2. Phase 22b: `trainer_pin_ok` starts False and is set True only after `install_tree` verified every pinned trainer file (a tampered pin is tested and fails); `elapsed_seconds` is written;
   retry items `_r2` were appended to the plan as new ids (old FAIL records untouched; no state edit). Pre-registration unchanged. Retry smokes **PASSED**.
3. Screening started on both lanes after the retries passed.
4. The 30-s Temporal track (Track B) continues separately on the RTX 5090.

## 4. Resume-test redesign (Phase 20c; v2 smokes PASS)

The Phase 20 smokes failed only `resume_parity`, with the other 17 checks passing. Cause: the sampling forward is bitwise deterministic, but the backward pass (and A1's grad-mode forward) is not, and
AdamW amplifies a roughly 3e-4 relative gradient difference into an O(lr) step difference. Two independent uninterrupted runs already differ by the size of the whole movement by update 4
(A3: max diff 3.30e-4 against movement 3.18e-4), so the old rule (difference at most 1 % of movement) cannot pass for any pair of runs; the FAIL is not evidence of a resume bug.

New test: resume from the same mid-run state the uninterrupted process passed through (snapshot at update 4, rewind, resume 4 to 8). It requires: bitwise equal rollout and reward fields at update 1 (forward determinism) and
update 5 (state restored); rows 1 to 4 kept exactly; gradient-norm relative difference at update 5 at most 1e-2 (A3) / 0.2 (A1, whose logged norm is the second DDPO pass); AdamW step count continued (A3 8, A1 16);
and resume-vs-uninterrupted parameter distance at most the rerun-noise distance. The v2 smokes (for example job 1515) passed under these rules.
