# Study 6 — Adaptive Reference Constraint, global (research record)

Scope: the GLOBAL reference-deviation constraint (one scalar deviation per update, one coefficient c). Temporal
shaping of the penalty is out of scope; the M23A6 run (temporal p = 2 shaping) appears only because it uses the same
global controller on the same unweighted global deviation.

Setting: ACE-Step 1.5 + LoRA, 10-s instrumental clips, whole-clip scalar reward; arms DiffusionNFT (A3) and DDPO (A1).
NFT deviation D = velocity MSE between the current and the LoRA-initial (reference) model, as logged
(`reference_deviation`). DDPO has no deviation log; its regulariser (transition KL) is in different units, and absolute
DDPO-KL and NFT-velocity-MSE values are not comparable (see `math/ddpo_vs_nft/DDPO_VS_NFT.md`, cited, not repeated).

Status 2026-12-15. Local CPU only (numpy). The school CPU cluster was unreachable. The GPU lock was not taken.
Real logs are **old RM, 30-s clips** (the course-project 10-s runs have not been trained yet); every real-data number
below carries that provenance.

Tags: [PROVEN], [STANDARD RESULT + cite], [HYPOTHESIS], [SYNTHETIC], [REAL-DATA old RM], [NEGATIVE], [INCONCLUSIVE].

Files: `scripts/s6_lib.py` (controllers, stability analysis, AdamW toy plant), `scripts/s6_checks.py` (relay and
windowed-PI checks added after the independent review), `scripts/s6_real.py` (F1–F7 on
`math/data/trainlog_noids.csv` with run metadata from `math/estimators/real_results.json`), `scripts/s6_sim.py`
(closed-loop simulation), `tests/test_s6.py`; results `results/s6_real_results.json`, `results/s6_sim_results.json`, `results/s6_checks_results.json`.

---

## 1. Research question

How should the global reference coefficient c be set during training: fixed (the formal protocol c = 1e-4), adaptive
(Ziegler-style KL controller), a target-deviation controller (the project's dual_reference_v2 / v3), projected dual
ascent (Lagrangian), or a P / PI controller on the global deviation? Criteria: stability, convergence to the target ε,
overshoot, interaction with AdamW, the reward-vs-deviation trade-off, and sensitivity to gain, window and measurement
noise — separately for NFT and DDPO.

Prior project facts (reused): PDA6 (v2, seed 46) overshot to c ≈ 141, collapsed D to ≈ 0.32 ε, inflated AdamW second
moments about 5× and left a quasi-frozen policy (TTR_PAIR_PREREG §1). PD3A6 (v3, p = 1, global) ended at final-20
mean 1.22 ε and M23A6 (v3, p = 2) at 0.74 ε; the pair's matching criterion C2 failed (ratio 0.611).

## 2. Literature review — known vs potentially novel

Verified by web search unless marked [UNVERIFIED].

Known:
- Adaptive KL coefficient for RL fine-tuning of language models: e_t = clip((KL_t − KL_target)/KL_target, −0.2, 0.2),
  β_{t+1} = β_t (1 + K_β e_t), K_β = 0.1 (Ziegler et al. 2019, §2.2; verified on ar5iv). PPO's adaptive KL penalty:
  β halved if d < d_targ/1.5, doubled if d > 1.5 d_targ (Schulman et al. 2017, arXiv 1707.06347).
- Lagrangian / dual methods for constrained RL: reward-constrained policy optimisation with two time-scales (Tessler
  et al., ICLR 2019); PID Lagrangian methods, which add proportional and derivative terms to damp the oscillation and
  overshoot of pure dual ascent (Stooke et al., ICML 2020); constrained RLHF with Lagrange multipliers for composite
  reward models (Moskovitz et al., ICLR 2024).
- KL / reference regularisation in diffusion RL: DPOK (Fan et al., NeurIPS 2023); conservative fine-tuning
  (Uehara et al., BRAID, NeurIPS 2024); DiffusionNFT (arXiv 2509.16117, ICLR 2026).
- Parameter-space anchoring to the initial weights: L2-SP (Li, Grandvalet & Davoine, ICML 2018); decoupled weight
  decay (Loshchilov & Hutter, AdamW, ICLR 2019) [STANDARD].
- Heavy-ball momentum on a quadratic is stable iff 0 < αλ < 2(1 + β) [STANDARD RESULT, Polyak 1964 — UNVERIFIED
  citation; the condition is re-derived and tested here].
- Discrete-time delayed negative feedback x_{t+1} = x_t − K x_{t−L} is stable iff 0 < K < 2 sin(π / (2(2L+1)))
  (Levin & May 1976; bound form confirmed through a secondary source; numerically re-derived here).

Potentially novel (to our knowledge; not verified as absent):
- (N1) Integrating-plant reading of the deviation constraint: while Adam's step is rate-limited, D behaves as a
  state that integrates the drift (it does not jump to the static equilibrium D*(c) ∝ c⁻²). A controller that is pure
  integral in log c then forms a double integrator, which is marginal without measurement windowing and unstable with
  W = 10; a small proportional term helps, but with W = 10 the stable PI region is small (§5 D4, corrected after the
  independent check). The real v3 runs show a sustained oscillation and the memory effect (§8).
- (N2) The coupled penalty gradient enters Adam's second moment, so a large c shrinks the effective learning rate of
  the reward gradient too (controller-induced freeze, the PDA6 failure). A decoupled anchor applied outside Adam
  avoids this (§5 D6).
- (N3) The v2 / v3 sign-agreement anti-windup rule makes the controller balance P(both above ε) = P(both below ε),
  i.e. it regulates a median-type statistic, not the mean (§5 D5).
- (N4) A final-20 snapshot of an oscillating loop is not a reliable matching statistic: the C2 failure (1.22 ε vs
  0.74 ε) sits at the 92nd percentile of same-update rolling ratios of the two runs, whose active-phase means are
  1.16 ε and 1.21 ε (§8 F6).

## 3. Formulation

Per-update loss L = L_policy + c_u · D(θ). After update u the controller sees D_u (mean deviation over the update's
NFT calls) and sets c_{u+1} from the windowed mean D̂_u = mean(D_{u−W+1..u}), W = 10, target ε (ε46 = 7.7e-4).
Control laws (all in `s6_lib.Ctl`; e = D̂/ε − 1):

| law | update |
|---|---|
| fixed | c = c0 (formal c0 = 1e-4) |
| Ziegler | c ← c (1 + 0.1 g clip(e, ±0.2)) |
| v2 | c ← clip(c · exp(g clip(e, ±0.2))); e := 0 if D̂ and D_u lie on opposite sides of ε (anti-windup) |
| v3 | c = c_min until D̂ > ε, then c = max(c, c_act = 3); afterwards c ← clip(c · exp(clip(e, ±0.05 g))), same anti-windup |
| dual ascent | c ← clip(c + g k_i c_s e), k_i = 0.05, c_s = 3 |
| PID Lagrangian | I ← max(0, I + e); c = clip(g c_s (k_p e + k_i I + k_d Δe)) |
| log-PI | I ← I + ℓ, ℓ = clip(log(D̂/ε), ±1); c = c_s exp(g (k_p ℓ + k_i I)) |
| v3 + P | log c = log c_I + 0.5 g clip(log(D̂/ε), ±1), c_I updated by v3 |
| decoupled anchor | v3 law, but the penalty acts as θ − θ_ref ← (1 − lr c κ)(θ − θ_ref) outside Adam |

In the simulations the dual, PID, log-PI and Ziegler laws use v3's activation rule (start at c = 3 at the first
crossing) so that all adaptive laws start from the same state. g = gain multiplier (sensitivity).

## 4. Assumptions

- A1 Measurement: D_u is a noisy, right-skewed estimate of the deviation (active-phase log-residual SD 0.58–0.65,
  lag-1 autocorrelation ≈ −0.07 to 0.03; §8 F3).
- A2 Free drift (c = 1e-4) follows a power law in u: excess ∝ u^2.66 (A3) and u^3.59 (A6) over updates 160–640 (§8 F1).
- A3 The penalty gradient is added to the policy gradient before AdamW (coupled), as in the trainer.
- A4 Toy plant (`s6_lib.run_plant`): N = 4000 coordinates, per-coordinate AdamW (β1 0.9, β2 0.999, ε 1e-8, wd 0.01,
  lr 1e-5), gradient = −signal + noise (noise SD 4.45e-6, the NFT per-coordinate RMS) + penalty, signal growing with u;
  D = floor + h · mean(δ²). Calibrated to F1 (excess at 640 and growth exponent) and to the real constant-c stretches
  (κ bracket); it is a qualitative model of the loop, not of the music model.
- A5 DDPO plant: same shape, gradient 20× smaller (F5), 2 AdamW steps per update, own deviation units; hypothetical
  because no DDPO deviation log exists.

## 5. Derivations

**D1 Inner loop: momentum on the penalty quadratic [PROVEN; test_adam_momentum_bound].** Freeze Adam's v̂ (step
scale α = lr/√v̂). On the penalty curvature λ = cκ, the EMA momentum gives e_{t+1} = (1 + β1 − K) e_t − β1 e_{t−1},
K = α λ (1 − β1). Characteristic z² − (1 + β1 − K) z + β1 = 0; Jury conditions give stability iff 0 < K < 2(1 + β1)
(3.8 for β1 = 0.9). The roots are complex for (1 − √β1)² < K < (1 + √β1)² (0.0026 < K < 3.79), with |z| = √β1 = 0.949:
the inner loop is underdamped over almost its entire stable range. Numerically max|z| = 0.9487 for K ∈ [0.1, 3.79]
and > 1 for K = 3.81.

**D2 Fixed-c equilibrium [PROVEN in the model; test_fixed_c_equilibrium_scaling].** With mean drift force s and
penalty gradient cκθ, the mean gradient vanishes at θ* = s/(cκ); Adam's stationary point (assuming slowly varying
v̂) is the same point and does not depend on lr. Hence D* − floor ∝ θ*² ∝ c⁻² (static plant gain
b = −d log D / d log c = 2). The test recovers θ* = 2/c to 2 % for lr ∈ {1e-3, 3e-4}.

**D3 Outer loop with a static plant [PROVEN numerically; test_window_one_static_bound, test_window_bound_decreases,
test_levin_may_matches_numeric].** Linearise in x = log c, y = log(D̂/ε): x_{u+1} = x_u + k · mean_{i<W} y_{u−i},
y = −b x (+ optional first-order lag τ). Maximum stable kb (characteristic roots, `s6_lib.max_stable_kb`):

| W | τ = 0 | τ = 5 | τ = 20 |
|---|---|---|---|
| 1 | 2.000 | 1.000 | 1.000 |
| 5 | 0.955 | 0.376 | 0.346 |
| 10 | 0.489 | 0.228 | 0.196 |
| 20 | 0.246 | 0.138 | 0.110 |

Pure delay L: numeric bound = 2 sin(π/(2(2L+1))) to 1e-8 for L = 1, 2, 5, 10, 20 (1.0, 0.618, 0.285, 0.149, 0.077).
Caveats (independent check): the τ columns use y_{u+1} = (1 − a) y_u − a b x_u, which adds a one-update delay (τ → 0
gives 1.0, not 2.0, at W = 1). In the trainer D_u is computed inside update u's loss, before that update's AdamW step,
so D_u depends on c_{u−1}: the relevant static W = 10 bound is 0.353 (W = 1: 1.0), not 0.489. For the static plant of D2, b = 2(1 − floor/D) ≈ 1.62 at ε46 = 5.3 × floor.

*Corrected after the independent check.* For the plain integral law (slope k = 1 while |e| is below the clip,
kb ≈ 1.6–2 ≫ 0.353–0.489 at W = 10) the loop is linearly unstable. The original claim that v2 / v3 are therefore unstable
was **wrong as stated**: it dropped the sign-agreement anti-windup rule (e := 0 when D̂ and D_u lie on opposite sides
of ε), which is scale-invariant and cannot be linearised away. Re-checked here (`s6_lib.relay_static_plant`,
test_anti_windup_static_plant_converges, `results/s6_checks_results.json`): on the static plant with W = 10, b = 2, no delay, no noise, v2 and v3 WITH
anti-windup converge (late peak-to-peak of log c 0.0), WITHOUT it they cycle (1.85 v2, 0.46 v3); with a one-update
plant delay the cycle returns even with anti-windup (0.79 v2, 0.18 v3). So v2 / v3 oscillate only through plant
delay, lag or noise. v3's linear range |e| < 0.05 is much narrower than the window-10 noise (≈ 0.19 in log), so in
practice v3 acts mostly as a relay. The "e^{0.2·10} ≈ 7.4× within one window" overshoot mechanism of v2 likewise
requires plant lag (the real plant has it: §8 F4 memory effect).

**D4 Integrating plant [PROVEN; test_integrating_plant_jury_conditions, test_integrating_loop_simulation_matches_roots].**
If D is far from its equilibrium (rate-limited Adam), linearise y_{u+1} = y_u + s − b(x_u − x*). A velocity-form PI
controller x_u = x_{u−1} + k_I e_u + k_P (e_u − e_{u−1}) gives z² + (bk_P + bk_I − 2) z + (1 − bk_P) = 0. Pure integral
(k_P = 0): the product of the roots is 1, so for 0 < bk_I < 4 the complex pair lies on |z| = 1 — sustained oscillation,
excited by noise (for bk_I > 4 the loop is unstable; corrected after the independent check, which found radius 2 at
bk_I = 4.5). PI: stable iff 0 < bk_P < 2, bk_I > 0 and 2bk_P + bk_I < 4 (unwindowed error).
*Windowing caveat (independent check, re-verified here with `s6_lib.radius_windowed_pi_integrating`,
test_windowed_pi_on_integrating_plant):* with the W = 10 moving average that every law uses, pure integral control
becomes unstable (radius 1.098 at bk_I = 0.1), and the PI region shrinks: at bk_I = 0.01 the largest stable bk_P is
0.435 (reviewer: ≈ 0.49 on a finer search); bk_I 0.1, bk_P 0.5: radius 0.707 at W = 1 but 1.075 at W = 10;
bk_I 0.01, bk_P 0.3: 0.975, stable. Prediction: integral-type laws in log c (v2, v3, Ziegler) oscillate on this plant;
a proportional term damps the oscillation only at small gains. A crude nonlinear check (`s6_lib.relay_integrating_plant`,
pure integrating plant, W = 10, noise SD 0.6, anti-windup on; `results/s6_checks_results.json`) agrees qualitatively:
log-D SD over the last 2000 steps for v3 is 8.8 (b = 0.02) and 40.4 (b = 0.1) without and 0.32 / 0.36 with
0.5·clip(log(D̂/ε), ±1) added to log c (v2: 31.5 / 161.5 vs 4.3 / 6.0). The pure-integrator amplitudes are not
realistic; only the comparison is.

**D5 What the sign-agreement rule regulates [HYPOTHESIS; derivation under i.i.d. noise].** In the saturated regime
Δ log c = +δ if D̂ > ε and D_u > ε, −δ if both are below, 0 otherwise. Stationarity of log c requires
P(both above) = P(both below), a median-type condition on (D̂, D_u). If D_u = D̄ · exp(ξ), ξ ~ N(−σ²/2, σ²) i.i.d.,
the controller holds the median of D_u near ε, so mean D_u ≈ ε · exp(σ²/2) (≈ 1.18–1.24 for σ = 0.58–0.65).

**D6 AdamW interaction [STANDARD RESULT for the mechanism + REAL-DATA scale].** Coupled: √v̂ ≈ √(E[(g_pol + cκδ)²]).
When the penalty term dominates, the reward gradient's effective step is ≈ lr · g_pol / (cκ|δ|), so reward learning
slows ∝ 1/c, and after c falls the inflated v̂ decays only with time constant 1/(1 − β2) = 1000 optimizer steps —
a frozen policy. Decoupled anchor: δ ← (1 − lr c κ) δ outside Adam is a contraction for 0 < lr c κ < 2 and leaves v̂
untouched; its equilibrium against the Adam drift step is δ* ≈ (m̂/√v̂)/(cκ), again D* ∝ c⁻². Adam's ε: per-coordinate
gradient RMS is ≈ 353–473 ε for NFT and ≈ 20 ε for DDPO (F5), so ε changes NFT steps by ≈ 0.2–0.3 % but DDPO steps by
≈ 5 % (consistent with `math/estimators/STABILITY.md`).

**D7 Infeasible targets [PROVEN, trivial].** D ≥ floor (≈ 1.45e-4 in bf16). If ε ≤ floor then e > 0 at every update,
D̂ and D_u are both above ε so anti-windup never engages, and every integral-type law drives c monotonically to c_max.
Any target must satisfy ε ≫ floor (ε46 = 7.7e-4 = 5.3 × floor). For 10-s clips the floor must be re-measured.

**D8 NFT vs DDPO.** Units, gradient scale (20×) and steps per update (1 vs 2) differ; only scale-free laws (error
D̂/ε − 1, control in log c, gains per update) transfer. Absolute ε, c and gains do not.

## 6. Predictions

Frozen in `PREDICTIONS_PREREG.md` (sha256 in `PREREG_HASH.txt`), written before any formal experiment.

## 7. Monte Carlo [SYNTHETIC]

Closed-loop simulation, 8 seeds per cell, measurement noise SD 0.6 (log), W = 10, gain 1, targets: NFT ε = 7.7e-4,
DDPO = its own free deviation at 640 / 3. Plants: A6-like (T = 640; real F1 calibration), A3-like (T = 1280, crosses
ε at update 613 vs 578 in the real A3 seed-46 run), DDPO-like. Metrics on the true (noise-free) deviation after
activation: fraction of updates in [ε/2, 2ε], overshoot = max window-10 D/ε, final-20 D/ε, log-deviation SD in the
active phase, band transitions, c max, AdamW step RMS relative to the free run. Mean ± SD over seeds
(`s6_sim_results.json → main`).

A6-like plant:

| law | in band | overshoot | final-20 /ε | log-dev SD | band exits | c max | Adam step rel. |
|---|---|---|---|---|---|---|---|
| fixed 1e-4 | 0.25 | 11.0 | 10.6 | – | – | 1e-4 | 1.00 |
| fixed best (c = 3.4, hindsight, from u = 0) | 0.26 | 1.00 | 0.98 | 0.50 | 1 | 3.4 | 0.45 |
| Ziegler (+activation) | 0.93 ± 0.11 | 1.93 ± 0.32 | 0.79 ± 0.30 | 0.36 ± 0.08 | 0.6 | 7.7 | 0.64 |
| v2 | 0.42 ± 0.07 | 2.29 ± 0.12 | 0.60 ± 0.13 | 0.82 ± 0.04 | 3.8 | 97 ± 24 | 0.60 |
| v3 | 0.81 ± 0.14 | 2.16 ± 0.30 | 0.90 ± 0.41 | 0.47 ± 0.13 | 2.5 | 12.1 ± 3.1 | 0.77 |
| dual ascent | 0.99 ± 0.03 | 1.67 ± 0.17 | 0.82 ± 0.20 | 0.32 ± 0.06 | 0.1 | 6.2 | 0.55 |
| PID Lagrangian | 1.00 ± 0.00 | 1.53 ± 0.15 | 1.04 ± 0.20 | 0.24 ± 0.06 | 0 | 5.8 | 0.46 |
| log-PI | 0.99 ± 0.02 | 1.64 ± 0.23 | 0.88 ± 0.13 | 0.27 ± 0.07 | 0.3 | 6.6 | 0.49 |
| v3 + P | 0.93 ± 0.06 | 1.96 ± 0.27 | 1.25 ± 0.34 | 0.36 ± 0.09 | 1.3 | 9.7 | 0.71 |
| decoupled v3 | 0.92 ± 0.08 | 1.94 ± 0.36 | 1.20 ± 0.19 | 0.33 ± 0.10 | 1.0 | 7.3 | 1.00 |

A3-like plant (T = 1280): same ordering; log-dev SD v3 0.41 ± 0.12, v2 0.60 ± 0.06 (c max 239 ± 100), PID 0.12 ± 0.04,
dual 0.14 ± 0.05, log-PI 0.16 ± 0.10, Ziegler 0.25 ± 0.09; in-band v3 0.88, PID / dual / log-PI ≥ 0.99.
DDPO-like plant: v2 again overshoots and collapses (c max 32 ± 10, final 0.24 ± 0.10 of target); v3 0.99 in band,
final 1.56 ± 0.25; PID 1.00, final 1.17 ± 0.13; log-dev SD 0.21–0.27 for all laws except v2 (0.86) and the hindsight
constant (1.39).

Sensitivity on the A6-like plant (log-dev SD; v3 / PID / log-PI): gain 0.5 → 0.36 / 0.14 / 0.29; gain 1 → 0.47 /
0.24 / 0.27; gain 2 → 0.57 / 0.32 / 0.29. Noise SD 0 → v3 still has 2.0 band exits and log-dev SD 0.51 (the
oscillation is intrinsic, D4), PID 0.15 with 0 exits; noise SD 1.0 → v3 in band 0.65, overshoot 3.35, PID 0.93 /
1.60. Window 20 → v3 band exits 3.4, in band 0.75 (more delay, D3); PID unchanged (1.00 in band).

Reward vs deviation in the toy: the ratio (J / J_free) / √(excess / excess_free) is 0.88–1.07 in the main grids and
0.87–1.09 including the sensitivity cells (seed means) — in this model all laws lie near the same reward–deviation frontier and differ only in how well they hold the target.
This is implied by the model (J is linear in displacement along the signal) and says nothing about the real reward.

## 8. Real-data offline analysis [REAL-DATA old RM, 30-s logs]

**F1 Free drift.** Excess deviation (D − run floor; floor median 1.44e-4) at update 640, lr 1e-5, 22 runs each:
A3 median 6.97e-4 (IQR 6.02e-4 to 8.61e-4), log-log slope vs u over 160–640 2.66 (IQR 2.57 to 2.94); A6 median
8.07e-3 (IQR 7.64e-3 to 1.17e-2), slope 3.59 (IQR 3.47 to 3.83). lr · u collapse (single A3 run at lr 4e-5): excess
7.19e-4 at u = 160 (lr·u = 0.0064) vs the lr 1e-5 median 6.97e-4 at u = 640 (same lr·u) — consistent with deviation
being a function of lr · u (Adam displacement ∝ lr × steps); one run, so [HYPOTHESIS-level support].

**F2 Controller replay** (exact reconstruction of c_u from the logged D sequence; it is not a counterfactual).
ε = 7.7e-4; activation at update 287 in all three runs.

| run | law | c max (update) | c final | anti-windup freezes | in band (per update / window-10) | overshoot win-10 | final-20 mean / median /ε |
|---|---|---|---|---|---|---|---|
| PDA6 | v2 | 141 (406) | 1e-4 (c_min for 177 updates) | 42 | 0.25 / 0.27 | 3.36 | 0.32 / 0.28 |
| PD3A6 | v3, p = 1 | 4.53 (384) | 3.40 | 121 | 0.61 / 0.93 | 2.47 | 1.22 / 0.76 |
| M23A6 | v3, p = 2 | 3.79 (596) | 1.11 | 115 | 0.69 / 0.94 | 2.98 | 0.74 / 0.58 |

c every 40 updates after activation (PD3A6): 2.19, 2.49, 2.84, 0.52, 0.09, 0.13, 0.46, 1.38; window-10 D/ε at the same
points: 1.15, 1.06, 0.68, 0.72, 0.65, 1.46, 1.64, 1.07 — one slow oscillation of c over ≈ 300 updates with D lagging,
as D3/D4 predict for an integral-type law on a plant with delay and memory. Active-phase c range: 0.067–4.53
(PD3A6), 0.112–3.79 (M23A6); window-10 D/ε crosses 1 14 and 20 times after activation + 50. The free A6 seed-46 run reaches 10.75 ε (final 20); the free A3 run 1.00 ε
(ε46 was defined from it).

**F3 Measurement noise and median tracking.** Active-phase log-residual SD of D_u: 0.40 (PDA6), 0.65 (PD3A6), 0.58
(M23A6). Sign balance after activation + 50: P(both above) / P(both below) = 0.345 / 0.309 (PD3A6), 0.332 / 0.336
(M23A6) — balanced, as D5 requires. Mean D_u/ε 1.16 and 1.21, median 0.81 and 0.88; median D̂/ε 1.13 and 1.03.
Lognormal prediction of mean/median from the residual SD: 1.24 and 1.18 (observed last-200 mean/median 1.46 and
1.40, larger because the oscillation adds to the noise). [REAL-DATA; supports D5 qualitatively]

**F4 Plant gain from closed-loop data [INCONCLUSIVE / NEGATIVE].** Regressing log(D_ctrl/D_free) (same seed) on
log c_{u−L} gives positive slopes (PD3A6 +0.31 at L = 0, CI 0.18 to 0.51; PDA6 +0.14), the opposite sign of the
plant's true effect, because c is set from D (feedback confounding). Closed-loop logs cannot identify the plant gain
this way. What can be read: constant-c stretches (c within ×1.5 for ≥ 30 updates): PD3A6 c ≈ 1.94 (308–357) →
D_ctrl/D_free 0.72; c ≈ 3.75 (367–398) → 0.37; c ≈ 0.083 (479–514) → 0.16. M23A6: 1.51 → 0.77; 0.64 → 0.46; 0.96 →
0.35; 0.14 → 0.18. The ratio keeps falling after c has dropped 45×: the deviation carries memory of past c, i.e. the
plant behaves as integrating on this time scale (supports D4).

**F5 Gradient scale vs Adam ε.** Median per-coordinate gradient RMS (gn/√5 505 024 LoRA parameters): NFT standard
3.53e-6 = 353 ε (67 runs), NFT temporal/variants 4.73e-6 = 473 ε (205 runs), DDPO 2.0e-7 = 20 ε (12 runs).

**F6 Final-20 snapshots in an oscillating loop.** Rolling 20-update means after update 357: PD3A6 q05–q95 0.54–1.78 ε
(median 1.18), M23A6 0.74–2.04 ε (median 1.06). Same-update ratio PD3A6/M23A6: median 0.83, q05 0.71, q95 1.74; the
observed final ratio 1.216/0.744 = 1.64 is exceeded at only 7.7 % of updates; active-phase means 1.16 ε vs 1.21 ε.
[REAL-DATA; interpretation that C2 failed because of oscillation phase rather than a steady-state difference is a
HYPOTHESIS]

**F7 Training reward (logged old-RM group mean, last 200 updates; the optimised proxy, not an evaluation).** Free A6
0.070; PD3A6 −0.017 (diff −0.087, block-bootstrap CI −0.125 to −0.055); M23A6 0.020 (−0.050, CI −0.076 to −0.027);
free A3 −0.094 (−0.164); PDA6 −0.193 (−0.263, CI −0.301 to −0.237). The v2 freeze cost more proxy reward than the A3
arm; the v3 runs kept 71 % (PD3A6) and 84 % (M23A6) of free A6's proxy-reward gain (last-200 mean minus first-100
mean) while
holding the deviation near ε46 (the free A3 end-point level).

## 9. GPU design (minimal, after the new RM arrives)

Stage 0 (no training): re-measure the NFT deviation floor for 10-s clips and set ε from the 10-s A3 run (same seed)
at update 640; check ε ≥ 3 × floor (D7).

Stage 1, NFT (A6-like reward weighting, 640 updates, 2 seeds, matched seeds): (a) v3 as is (reference); (b) log-PI
with v3 activation (k_p 0.5, k_i 0.05, c_s 3, W = 10); (c) decoupled v3 anchor if the trainer can apply a
parameter-space shrink outside AdamW without editing core code (otherwise drop). Primary metrics: log-deviation SD
after activation + 50, band exits, overshoot, AdamW step RMS relative to the free run; secondary: held-out new-RM and
Audiobox scores at matched mean deviation. Matching between arms on the ACTIVE-PHASE mean deviation, not on a final-20
snapshot (F6).

Stage 2, DDPO (only if a deviation / KL proxy is logged): v3 vs log-PI, 1 seed each, own units; no comparison of
absolute values with NFT.

## 10. Formal validation

Pending: needs the new RM.

## 11. Theory vs experiment

Pending: needs the new RM (and the Stage 0–2 runs of §9).

## 12. Conclusions and negative results (pre-RM)

1. The plain integral law in log c is linearly unstable for this loop (kb ≈ 1.6–2 vs bound 0.35 at W = 10 with the
   trainer's one-update measurement delay) and is a
   marginal / unstable double integrator when the plant integrates [PROVEN in the linearised models]. The project's
   v2 / v3 laws are rescued on a static, delay-free plant by their anti-windup rule, but oscillate once the plant has
   delay, lag or memory [PROVEN numerically for the relay model; corrected after the independent check]. The real v3
   runs oscillate: active-phase c ranges 0.067–4.53 (PD3A6) and 0.112–3.79 (M23A6), and window-10 D/ε crosses 1
   14 and 20 times after activation + 50 [REAL-DATA old RM].
2. Adding a proportional term (PID Lagrangian, log-PI, dual ascent from the activation point) holds the target with
   lower log-deviation spread than v3 (A6-like 0.24–0.32 vs 0.47; A3-like 0.12–0.16 vs 0.41; DDPO-like 0.21–0.26 vs
   0.27) and lower overshoot in all three toy plants, and PID / log-PI stay below v3 in every sensitivity setting
   [SYNTHETIC]. v3 + P recovers only part of the gain. The linear analysis says the benefit of a proportional term is
   limited to small gains when the error is windowed (W = 10), so the gains used here (k_p 0.5, k_i 0.05 in normalised
   units) must be re-checked on the real plant [HYPOTHESIS].
3. v2's ±0.2 clip with W = 10, together with plant lag, explains the PDA6 overshoot; the simulation reproduces it (c max ≈ 97 on the A6-like
   plant, D collapsing to ≈ 0.6 ε) [SYNTHETIC + REAL-DATA].
4. Coupled penalties shrink Adam's effective step (0.46–0.77 of free in the toy); the decoupled anchor keeps it at 1.0
   with similar tracking [SYNTHETIC]; whether this changes real reward is untested.
5. [NEGATIVE] Closed-loop logs cannot identify the plant gain by regression (feedback confounding, F4).
6. [HYPOTHESIS, REAL-DATA support] The 1.22 ε vs 0.74 ε final-20 difference of PD3A6 / M23A6 is an oscillation-phase
   snapshot; the active-phase means are 1.16 ε and 1.21 ε. Matching criteria should use active-phase means.
7. NFT and DDPO must use scale-free laws; DDPO's gradients are only ≈ 20 ε per coordinate, so Adam's ε is a ≈ 5 %
   damper there and ≈ 0.2–0.3 % for NFT [REAL-DATA].

## Independent check

Reviewer: **independent Claude agent** — one fresh, read-only subagent for all three studies (2026-12-15), asked to
re-derive the Study 5 penalty bias (T3, T3b; glance at T1, T5), the Study 6 stability conditions (D1, D3, D4) and the
Study 7 IW unbiasedness (P1, P2, P4, A2) before comparing with the records. Verdict, verbatim and complete:

```text
VERDICT STUDY 5 (penalty bias): CORRECT WITH CAVEATS
- I re-derived these myself and they match: T3 unconditional bias -k*sigma; conditional bias (1-w)(rhat-mu0) = sigma^2(rhat-mu0)/(tau^2+sigma^2); k_bias = sigma(rhat-mu0)/(tau^2+sigma^2); T3b iso-slope of m, drhat/dsigma = 2 sigma(rhat-mu0)/(tau^2+sigma^2), so k_rank = 2 k_bias. T1 (penalty acts only through sigma_j - group mean of sigma) and T5 (dE/dk = -Cov_pi(r,sigma)/beta) are also correct.
- The conditional formula holds exactly at the best-of-n winner, because selection depends only on the data. MC: bias 0.2287 vs predicted 0.2303 (sigma 0.5, n 4); 1.6625 vs 1.6581 (sigma 1, n 64).
- Disputed approximation: "selected rhat ≈ mu0 + sqrt(tau^2+sigma^2) sqrt(2 ln n)". This is asymptotic only and badly overestimates at practical n. E[max of n N(0,1)] = 1.03/1.77/2.34 vs sqrt(2 ln n) = 1.67/2.36/2.88 at n = 4/16/64, so k_bias comes out 61%/33%/23% too high. Exact (homoscedastic): E[k_bias at winner] = sigma*e_n/sqrt(tau^2+sigma^2), with e_n = E[max of n standard normals]. Growth like sqrt(2 ln n) is true only as n -> infinity.
- With homoscedastic sigma, k never changes which candidate is chosen, so "over/under-penalises" is about score calibration, not selection. k_bias and k_rank depend on (rhat, sigma), so no single k is matched across a heteroscedastic pool. k_rank is a local slope only (negative for rhat < mu0). The heteroscedastic remark is heuristic but holds qualitatively: winner mean sigma 0.84/1.10 vs pool 0.80; k* 0.71/1.61 vs 0.64/1.46 for homoscedastic sigma 0.8 (n 4/64).
VERDICT STUDY 6 (stability condition): CORRECT WITH CAVEATS (the conditions are right; one D3 claim is incorrect as stated)
- D1: re-derived from m = b1 m + (1-b1) lam e, e -= alpha m: e_{t+1} = (1+b1-K)e_t - b1 e_{t-1}, K = alpha lam (1-b1). Jury gives 0 < K < 2(1+b1). Roots are complex for (1-sqrt b1)^2 < K < (1+sqrt b1)^2 (0.00263, 3.797), with |z| = sqrt b1. Correct, assuming frozen v-hat and ignoring bias correction and decoupled weight decay.
- D3: I re-derived z^W - z^{W-1} + (kb/W)(z^{W-1}+...+1) = 0. Bounds 2.000/0.955/0.489/0.246 reproduced independently. The Levin-May bound 2cos(L pi/(2L+1)) = 2sin(pi/(2(2L+1))) is exact.
- D3 tau columns: the lag model y_{u+1} = (1-a)y_u - a b x_u adds an unstated one-update delay (tau -> 0+ gives a W=1 bound of 1.0, not 2.0). If the trainer logs D_u before update u's step, so D_u depends on c_{u-1}, the static W=10 bound is 0.353, not 0.489. Either way the direction of the conclusion holds.
- Linearisation inputs: slope k = 1 is legitimate while |e| is under the clip and e ≈ log(D-hat/eps). For "b ≈ 2": D2 gives d log(D - floor)/d log c = -2, so b = 2(1 - floor/D) ≈ 1.62 at eps46 = 5.3*floor; still far above 0.489. v3's linear range |e| < 0.05 is much narrower than the window noise (≈0.19 in log), so in practice v3 acts mostly as a relay.
- Disputed claim: "For v2 and v3 ... kb ≈ 2 >> 0.489 (W = 10): both are linearly unstable and settle into a saturated limit cycle". The linearisation drops the anti-windup rule (e := 0 when D-hat and D_u lie on opposite sides of eps). That rule depends only on signs, is scale-invariant and acts at every amplitude, so it cannot be linearised away. I simulated the exact D3 model (static plant, W=10, kb=2, no noise):
  - with anti-windup, v2 and v3 both converge to the set point (log c offset falls to 1e-16);
  - without it they cycle (late peak-to-peak in log c: 1.8 and 0.46);
  - with a one-update delay or lag tau = 5/20 the cycle persists, but anti-windup cuts its std by 1.5-2.7x (v2 0.69 -> 0.26 at delay 1).
  Corrected claim: "the plain integral law (no anti-windup) is unstable for kb > 0.489; v2/v3 oscillate only through plant delay, lag or noise." The "7.4x within one window" overshoot mechanism likewise needs plant lag.
- D4: re-derived z^2 + (bkP + bkI - 2)z + (1 - bkP) = 0 with e_u = y_u; the signs are consistent (y up -> x up -> y down). The Jury conditions 0 < bkP < 2, bkI > 0, 2bkP + bkI < 4 are correct: 0 mismatches against my own state-space model over 5000 random points, negative gains included.
- D4 caveats: pure integral control is marginal only for 0 < bkI < 4 (spectral radius 2 at bkI = 4.5), not "for any gain". D4 also uses the unwindowed error, while every law uses W=10. With W=10 the PI region shrinks to bkP < ~0.49 with bkI << bkP. Example: bkI 0.1, bkP 0.5 has radius 0.707 at W=1 but 1.075 at W=10. So "adding P damps it" holds only for small gains.
VERDICT STUDY 7 (IW unbiasedness): CORRECT WITH CAVEATS
- P1 is correct: unbiasedness, zero-support bias -sum_Z q_i gradJ_i, and unweighted bias sum (p_i - q_i) gradJ_i. The stated support condition is sufficient; the exact iff is sum_{i in Z} q_i gradJ_i = 0 (cancellation allowed). iw_weights in the code is stricter.
- Sign error: "Weight clipping at w_max reintroduces bias sum_i q_i (1 - min(1, w_max/w_i)) gradJ_i". In the record's own convention (bias = E - target) it should be -sum_i q_i (1 - min(1, w_max/w_i)) gradJ_i. Numeric check: E - truth = -0.00312, record formula +0.00312. Neither this formula nor the zero-support one is tested; test_iw_biased_without_support only checks that an exception is raised.
- P2 is correct (second moment, Cauchy-Schwarz, p* ∝ q sqrt(m2), minimum (sum q sqrt m2)^2). Var(sqrt m2)/E[m2] is the relative cut in the second moment; the variance cut is larger. Practical note: normalised advantages give sum_j a_j^2 ≈ G for non-degenerate groups, so m2 is roughly equal across prompts and p* ≈ q (zero on degenerate groups). A sampler ∝ sqrt(reward variance) is therefore not the P2 optimum for this trainer.
- P4 is correct: sum q^2/p_± = N^-2 Z_+ Z_- exactly, symmetric in the sign, ≈ exp(s^2/T^2) for Gaussian z regardless of its mean.
- A2: the caveat points the right way, but "holds only up to the per-group scale 1/(SD + 1e-4)" is inaccurate. Mean-centring alone gives exactly (G-1)/G gradJ_i (0.75), a uniform scale. Dividing by the same-sample popSD changes the direction too: exact enumeration (softmax bandit, G=4) gives cos(E g, gradJ) 0.979-0.996 and per-coordinate ratios 0.35-5.9. Better wording: let h_i = E[g_i|i]; P1/P2/P5 hold exactly with gradJ_i replaced by h_i, and "gradJ_q" then means the q-weighted trainer field, generally not the gradient of any objective. The record's last A2 sentence already implies this. Also, with an adaptive p_t, J_p is not a fixed objective.
CHECKS RUN:
- Tests: test_s5 12/12 PASS; test_s7 11/11 PASS; test_s6 8/8 PASS on the tests I ran (test_v3_replay skipped because it executes an external launcher file).
- S5 Monte Carlo: conditional bias at the best-of-n winner; E[max] vs sqrt(2 ln n); heteroscedastic winners (sigma ~ U(0.1, 1.5)).
- D1: own state-matrix spectral radii (0.94868 for K in [0.1, 3.79]; 1.065 at K = 3.81); Adam-form simulation decays at K = 0.5 and 3.7 and diverges at 3.85.
- D3: own companion-matrix bisection, with and without a one-update delay; tau table recomputed via s6_lib; nonlinear v2/v3 loop with and without anti-windup, delay 1, lag tau 5/20, lognormal noise SD 0.6.
- D4: own state-space vs Jury (5000 points); pure-integral radii; W=10 PI grid (24000 points).
- S7: clipping and zero-support bias numerics; exact enumeration of the group-normalised gradient (K=3 actions, G=4).
NOT CHECKED: test_v3_replay; D2, D5-D8, T2, T4, T6, P3, P5-P8 and best-of-n exactness beyond their passing tests; the Monte Carlo and real-data sections; whether the trainer logs D_u before or after the step (this decides 0.489 vs 0.353); the toy plant's calibration. No files were written.
```

Changes made in response (the records were edited after this review; `PREDICTIONS_PREREG.md` was written after it):
- Study 5: T3 now uses e_n = E[max of n standard normals] instead of √(2 ln n) (exact homoscedastic
  E[k_bias at the winner] = σ e_n/√(τ² + σ²)); added that a homoscedastic k changes calibration, not selection, that no
  single k is matched in a heteroscedastic pool, and that k_rank is local (negative for r̂ < μ0); the S5-A1 rough
  estimate was recomputed with e_n (0.24 / 0.54 / 0.84 instead of 0.39 / 0.67 / 0.94); N2 and conclusion 2 reworded.
- Study 6: D3 corrected — the plain integral law is unstable for kb > 0.489, but v2 / v3 WITH anti-windup converge on a
  static delay-free plant and oscillate only through delay, lag or noise (re-verified: `s6_lib.relay_static_plant`,
  test_anti_windup_static_plant_converges, `results/s6_checks_results.json`); τ-column delay caveat, b ≈ 1.62, relay
  behaviour of v3 and the plant-lag requirement of the v2 overshoot mechanism added. D4: marginality restricted to
  0 < bk_I < 4; windowed (W = 10) PI region added and re-verified (`radius_windowed_pi_integrating`,
  test_windowed_pi_on_integrating_plant); N1 and conclusions 1–3 softened.
- Study 7: clipping-bias sign corrected to −Σ q_i (1 − min(1, w_max/w_i)) ∇J_i; exact iff (cancellation) noted;
  zero-support and clipping bias formulas now tested (test_iw_zero_support_and_clipping_bias); P2 wording (second
  moment vs variance) and the practical note p* ≈ q under group normalisation added; A2 reworded with h_i = E[g_i | i].
- Open point the reviewer could not check: the trainer computes D_u inside the loss of update u (the reviewed
  launcher calls `observe` in the wrapped NFT loss, before that update's AdamW step), so D_u depends on c_{u−1}; the
  relevant static W = 10 bound is therefore 0.353 (re-computed here: 0.3528; W = 1: 1.0), not 0.489. The toy plant
  measures after the step, so its tracking is slightly optimistic.
- test_v3_replay (skipped by the reviewer because it executes the external launcher module) passes in my runs; it
  loads that module read-only with bytecode writing disabled.
