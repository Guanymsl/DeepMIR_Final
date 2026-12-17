# Overnight local research run plan (2026-12-12 23:50 → 2026-12-13 ~08:00)

Executor: Claude (local laptop only; Codex had no tokens tonight, per user at ~23:45 —
「codex 沒token 今晚本地的交給你安排」). Codex remains the only executor of the formal study.

## Hard boundaries kept tonight
- Nothing on the lab cluster was submitted, cancelled or modified. The only cluster access was
  read-only `ssh … python3 - < script` dumps of finished training logs and finished Audiobox
  scores, written to this directory (`results/full_logs_s45_s46.json`, `results/audiobox_existing.json`).
- No change to the formal branch, formal ledger, formal worker, `tnft/credit.py`, `train.py` or any
  running snapshot. `scripts/credit_ref.py` is a read-only copy of committed `tnft/credit.py` at
  TNFT HEAD 3a7abdf (`git show HEAD:tnft/credit.py`).
- Final confirmation prompts (frozen_candidate_list 301–600) were not read. All audio is the
  existing development regen subset (`laptop_regen`, s42/s45, 40 prompts each, from
  frozen_candidate_list[:300]).
- The RM was not modified. Reward corrections are offline aggregations of saved per-second scores.
- No downloads or installs (Audiobox and CLAP are not available locally → MuQ-MuLan, already
  cached, is used as the independent text–audio model; existing cluster Audiobox scores are read).
- No push. A local git repository in this directory only.
- GPU mutex: `../LAPTOP_GPU_LOCK.json` (owner `claude-overnight`). Every GPU scoring loop calls
  `common.guard()`; it yields if the lock owner changes, or if another process holds >300 MiB,
  pauses at ≥83 °C and aborts at ≥88 °C. Log: `RESOURCE_USAGE.jsonl`.
- Disk: no WAV is written; every perturbation is made in memory.

## Evidence labels used in every result
- **R** real RM / real audio (existing development regen clips).
- **E** real logged training rewards replayed offline (not training).
- **T** toy model with real `torch.optim.AdamW` (not the music model).
- **S** synthetic simulation.
Offline replay is not model training and cannot show final generation quality improves.

## Experiments
| ID | Question | Device | Status |
|---|---|---|---|
| E0 | Environment + RM throughput benchmark, smoke test (414 rows) | GPU | done |
| E1 | RM stress: loudness, fades/endings, noise/artifacts with shams, 1-s impulse matrix | GPU | done (7,086 scorings, 23:55–00:53) |
| E2 | Independent text–audio alignment (MuQ-MuLan) | GPU | **BLOCKED** (tokenizer not cached; no download) |
| E2b | Audiobox body/tail views on the same clips (existing cluster scores, read-only) | CPU | done |
| E3 | Reward-aggregation corrections, 2-fold by seed | CPU | done (final run with full E1) |
| E4 | Temporal-credit offline replay, 1,104 groups | CPU | done |
| E5 | Annealing triggers / Body Gate (toy, AdamW) / Adaptive λ (synthetic) | CPU | done |
| E6 | Credit reliability; A8 boundaries | CPU | done |
| E7 | Local regeneration of budget-1280 audio | GPU | not attempted (local ACE-Step generation never set up on this laptop; request filed to Codex) |
| E8 | Paired training-reward trajectories, 10 seeds | CPU | done (added during the night) |
| E9 | Online annealing triggers, held-out seeds | CPU | done (added) |
| E10 | Early-stopped A6 vs A3@2560 from saved scores | CPU | done (added) |
| P1 | λ-schedule patch + tests for Codex | CPU | done (6/6 tests); **superseded** by Codex c015f9d (02:14), see patches/README.md |

Timeline note: the post-E1 chain failed silently (FAILURE_LOG 10); E2b/E3-final/analysis/report were
finished 09:50–11:00 after the user asked to continue locally.

## Order
E0 → E1 (GPU) ∥ E4, E3-draft, E5, E6 (CPU) → E2 (GPU) + E3 final → analysis/figures →
results, handoff, ledger, report (Markdown + PDF) → local commit → release GPU lock.
