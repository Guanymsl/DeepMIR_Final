# Claude local research, 2026-12-12/13 (overnight + Phase II + Phase III)

Independent, review-only research deliverables for Temporal DiffusionNFT. Nothing here is applied to the
training code; Codex is the sole active executor. Start with [HANDOFF_TO_CODEX.md](HANDOFF_TO_CODEX.md)
(priorities, the seven requested items, tests, reproduction, privacy treatment, unsynced items).

- `overnight/` — overnight local research (RM tail-bias stress test, credit replay, training-log trajectories, triggers)
- `phase2/` — Local Research Phase II (RM counterfactuals, MuQ, position normalization, annealing, synthetic training, A12 Monte Carlo, patches)
- `verification/` — independent verification record, verifier checks, test outputs
- `phase3/` — Local Research Phase III (gradient-kernel theory K1–K4/R1/P1, pooled-std fairness math, real-gradient tail decomposition, synthetic flow-matching screens, weighted projection + `local_only` patches, persistent runner); start with `phase3/HANDOFF_P3_TO_CODEX.md`; it has its own `phase3/FILE_INDEX.md`
- `FILE_INDEX.md` — every published file with size and SHA-256
- `LOCAL_ONLY_MANIFEST.json` — items kept local (paths relative to the workspace) with SHA-256 / listing digests

MusicCaps clip ids in published results are pseudonymized (`mc_` + 12 hex of a keyed HMAC); the map stays local.
