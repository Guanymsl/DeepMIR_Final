# Study 6 — Adaptive Reference Constraint (global): pre-registered predictions (v1)

Frozen 2026-12-15, before any formal experiment and before the new team reward model (RM) exists. The sha256 of this
file is in `PREREG_HASH.txt`. Later changes go into a new versioned file with its own hash. Basis: `RECORD.md` §5
(including the corrections after the independent check), §7, §8.

## Stage 0 (no training)

- P6-0 [HYPOTHESIS]: the NFT deviation floor of the 10-s setting (median D over updates 2–20 of the free A3 run) is
  within a factor 2 of the 30-s floor 1.45e-4. Target rule (fixed now): ε10 = window-20 mean D of the free 10-s A3 run
  (same seed) at updates 621–640; Stage 1 proceeds only if ε10 ≥ 3 × floor (D7).

## Stage 1 — NFT, A6-like reward weighting, 640 updates, 2 seeds, matched seeds

Cells: (a) dual_reference_v3 unchanged (k 1, W 10, c_init = c_min = 1e-4, c_act 3, δ 0.05, c_max 100);
(b) log-PI with v3 activation (k_p 0.5, k_i 0.05, c_s 3, W 10); (c) decoupled v3 anchor only if it can be applied
without editing core training code. Active phase = activation update + 50 to update 640.

- P6-1 [HYPOTHESIS]: v3 oscillates: in each v3 run the window-10 D/ε crosses 1 at least 4 times in the active phase
  and max/min of c in the active phase is ≥ 10 (real 30-s runs: 14 / 20 crossings; c max/min 68 / 34).
- P6-2 [HYPOTHESIS]: v3 regulates a median-type statistic: active-phase mean D_u/ε ∈ [1.0, 1.4] and median D_u/ε
  ∈ [0.7, 1.1] (real: means 1.16 / 1.21, medians 0.81 / 0.88).
- P6-3 [HYPOTHESIS]: log-PI has a smaller active-phase SD of log(window-10 D/ε) than v3 by at least 25 % (seed means),
  and a smaller overshoot (max window-10 D/ε after activation). Note: the linear analysis with the trainer's
  one-update delay and W = 10 permits a proportional benefit only at small gains, so P6-3 can fail; a failure is
  recorded as evidence against the toy plant's gain calibration.
- P6-4 [HYPOTHESIS]: the AdamW update RMS in the active phase, relative to the free A6 run at the same updates, is
  < 0.9 for both coupled cells and within [0.9, 1.1] for the decoupled anchor (if run).
- P6-5 [HYPOTHESIS]: for two v3 runs, |log(final-20 mean ratio)| exceeds |log(active-phase mean ratio)| (final-20
  snapshots are noisier than active-phase means; F6).
- P6-6 [HYPOTHESIS]: at matched active-phase mean deviation (within ±15 %), held-out new-RM and Audiobox PQ scores of
  log-PI and v3 differ by less than 0.10 within-panel SD (toy model: same reward–deviation frontier).

## Stage 2 — DDPO (only if a deviation / KL proxy is logged)

- P6-7 [HYPOTHESIS]: a v2-type law (clip ±0.2) applied to DDPO overshoots (c max ≥ 10 × its value at first band entry),
  while v3 and log-PI keep ≥ 90 % of active-phase updates within [ε/2, 2ε] (own units). No absolute comparison with NFT.

## Analysis plan

Metrics computed from the logged per-update D_u and c_u (true-deviation metrics as in `s6_lib.band_metrics`, applied to
logged D); seed-paired comparisons; every seed reported. Matching between arms uses active-phase means, never a final-20
snapshot alone. Deviations are listed in `RECORD.md` §10.
