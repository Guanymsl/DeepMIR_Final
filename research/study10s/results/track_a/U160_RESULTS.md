# Track A u160 results (M3 reward; 10-s instrumental; dev_panel_instr 20 prompts × k=16; seed 42)

Sources:
- Controller results: t22_eval_a3_u160_r2 (A3, NFT, lr 1e-4) and t22_eval_a1_u160 (A1, DDPO, lr 6e-4).
- Paired vs A0: prompt-cluster bootstrap, B = 10000.
- These are single-training-seed results: the CI covers prompt and sampling variation, not training-seed variation.

Label: M3 (gate NOT_ACCEPTED; licence fields pending).

## LR screening (78 dev_screen_instr prompts, paired ΔM3 vs A0, pre-registered selection)

| arm | lr | ΔM3 | selected |
|---|---|---|---|
| A3 NFT | 1e-5 | +0.009 | |
| A3 NFT | 4e-5 | +0.116 | |
| A3 NFT | 1e-4 | +0.572 | yes (grid edge) |
| A1 DDPO | 1e-4 | −0.007 | |
| A1 DDPO | 3e-4 | −0.013 | |
| A1 DDPO | 6e-4 | +0.099 | yes (grid edge) |

## u160 dev-panel evaluation (paired mean Δ vs A0 [95% CI], d_z)

| metric | A3 (NFT 1e-4) | A1 (DDPO 6e-4) |
|---|---|---|
| M3 | **+0.613** [+0.510, +0.729], 2.41 | +0.085 [+0.013, +0.169], 0.47 |
| CLAP | −0.004 [−0.030, +0.021] | −0.020 [−0.036, −0.005], −0.55 |
| Audiobox PQ | +0.092 [+0.014, +0.177], 0.48 | −0.136 [−0.226, −0.043], −0.63 |
| Audiobox CE | +0.427 [+0.308, +0.558], 1.46 | −0.089 [−0.191, +0.012] |
| Audiobox CU | +0.258 [+0.174, +0.351], 1.25 | −0.256 [−0.348, −0.166], −1.20 |
| Audiobox PC | −0.140 [−0.226, −0.048], −0.66 | −0.057 [−0.121, −0.002] |
| MuQ-MuLan | −0.005 [−0.030, +0.019] | −0.029 [−0.048, −0.011], −0.68 |
| spectral centroid (Hz) | −723 [−844, −607], −2.61 | −126 [−185, −71], −0.93 |
| rolloff85 (Hz) | −1604 [−1839, −1370], −2.90 | −312 [−440, −195], −1.07 |
| hf_ratio (>4 kHz) | −0.020 [−0.028, −0.013], −1.13 | −0.005 [−0.009, −0.002], −0.55 |
| bw30 (Hz) | −1799 [−2131, −1474], −2.31 | −42 [−252, +144] |
| diversity ratio vs A0 | 0.82 | 1.00 |
| share of clips with bw30 < 4 kHz | 0.728 (A0: 0.519) | 0.487 (A0: 0.519) |

The table above is the evidence for the flags below.

## Monitor flags (REWARD_HACKING_MONITOR_PREREG)

- **A3**:
  - REWARD_RISES, OVEROPT_SUSPECT (bandwidth condition), **DEGENERATE** (bw30 rule: 72.8% ≥ 50%).
  - Per pre-registered decision N2, the formal A3 run (u640) is **not launched**.
- **A1**:
  - REWARD_RISES, OVEROPT_SUSPECT (CLAP, PQ/CE and bandwidth conditions), not DEGENERATE.
  - Formal A1 (u640) started automatically (job 1534, RTX 5070 Ti).

## Observations (not pre-registered; for discussion)

1. **A3 low-pass shift.** A3 raises M3 by 0.61 while shifting the spectrum strongly downward: centroid −0.7 kHz, rolloff −1.6 kHz, bw30 −1.8 kHz. This is consistent with the M3 validation finding (S5): low-pass 6 kHz +0.20, 4 kHz +0.25, CI > 0. M3 rewards low-passed audio, and NFT at lr 1e-4 found it.
2. **Audiobox agrees.** Audiobox CE/CU/PQ also rise for A3, while CLAP and MuQ text alignment stay flat. Either the Audiobox axes share the low-pass preference, or part of the change is a real quality gain. These cannot be separated without listening tests.
3. **A1's M3 gain does not transfer.** A1's small M3 gain (+0.085) comes with drops in PQ, CU, CLAP and MuQ, so it does not show up on any other metric.
4. **The DEGENERATE bandwidth rule is miscalibrated.** It is an absolute threshold, and A0 itself has 51.9% of clips below 4 kHz, so the untrained base model would already meet it.
   - A3 is stopped by this rule.
   - A3's bandwidth shift is large in relative terms as well (d_z −2.3, OVEROPT bandwidth condition met), so the stop is consistent with the substance.
   - The rule as written is still not a sound test.
   - Changing it now would be a post-hoc rule change: it needs the user's decision and must be recorded as a deviation.

## Decision recorded 2026-12-16 evening (FINAL MASTER DIRECTIVE V5 §3)

- **A3 stays stopped under the original protocol.** The pre-registered rule is not edited and A3 is not re-labelled PASS. `t22_formal_a3`, `t22_panel_a3_u640` and `t22_eval_a3_u640` are recorded as *Stopped by rule*. The A3 u160 checkpoint is kept and goes into the benchmark as "NFT u160 (stopped)". It is never presented as a u640 model.
- **The absolute DEGENERATE rule has a calibration flaw.** A0 itself has 51.9% of clips below 4 kHz, so the untrained base model would already trip the rule. This is listed in `docs/NEGATIVE_RESULTS.md`, the benchmark, the limitations and the team handoff.
- **A correction to the relative rule proposed earlier the same day.** The rule "share(A3) − share(A0) > 0.20" gives 0.728 − 0.519 = **+0.209 > 0.20**, so it would **also stop A3**. The earlier suggestion that A3 could resume under that rule was a logic error and is withdrawn.
  - The other directions agree. A3's paired bw30 change is −1799 Hz (CI excludes 0, d_z −2.31), and its centroid and rolloff drop just as clearly. Every reasonable relative criterion we checked points the same way as the original stop.
- **Any further NFT training needs a new experiment ID and a new, separately reviewed protocol, marked post-hoc / exploratory.** That covers continuation, a bandwidth-penalty ablation, or a lower learning rate. The design is in `docs/NFT_MONITOR_V2_DESIGN.md`. No such run has been launched. A research lead must approve its scope.
- **DDPO (A1) continues under the original rules.** OVEROPT_SUSPECT is a warning, not a stop. The formal run to u640 started automatically. No post-hoc stop conditions were added.
- **Update (2026-12-16 ~17:44 +08): the A1 formal run failed at update 349.** The trainer's built-in rollout/recompute parity check raised: the per-element log-prob gap was 0.0128, above its 1e-2 limit. This is an engineering failure, not a stop rule. No u640 checkpoint exists.
  - The gap is heavy-tailed sampling noise. The three A1 screens reached 6–8e-3, with their maxima at the same updates (27, 53, 114) across learning rates.
  - The PPO update uses the recomputed log-probs, so the gap never enters the gradient.
  - Training reward was still rising: window mean −0.52 over u320–348, against −1.35 at the end of the screen.
  - A retry (`t22_formal_a1_r2`, same seed, forked again from u160) records gaps in (1e-2, 5e-2] instead of aborting. It is recorded as an engineering deviation. It passed independent review (ADOPT) and was deployed 2026-12-16 18:51 +08; it has been running since 18:57 +08. Any r2 result must be reported together with the count and maximum of the tolerated gaps.
- **A1 screening training reward fell (−1.077 → −1.353, first vs last 20 updates) at lr 6e-4.** Its dev-screen ΔM3 was still +0.099. This is reported as observed, not explained.
- **Budget comparison.** NFT u160 vs DDPO u160 is the equal-budget comparison: both are 160 updates, G = 4, on the same GPU type (RTX 5070 Ti). DDPO u640 has 4× the updates. It must not be compared with NFT u160 to claim one algorithm is better without stating the different budgets and the stop rule.

Machine-generated numbers for all of the above: `results/auto/BENCHMARK_10S_AUTO.md` and `results/auto/benchmark_10s.json`. These are regenerated from controller outcomes.

## Update 2026-12-16 22:00 +08: A1 u640 and Best-of-N completed

The retry `t22_formal_a1_r2` PASSED at u640. Its per-update parity gap never exceeded the original 1e-2 limit (max 5.5e-3), so the relaxed tolerance was never used. u640 vs A0: M3 +0.680 [+0.525, +0.850], PQ +0.324, CE +0.645, CLAP −0.039, MuQ −0.069, diversity ratio 0.848. The Best-of-N study (N = 1…32, four models) is complete. See `results/PHASE22D_RESULTS.md` (zh-TW), `results/track_a/A1_U160_U640.md` and `results/bon/BON_RESULTS.md`.
