# INDEPENDENT_CHECK: DDPO_VS_NFT.md, objective transcription and AdamW derivation

- **Reviewer:** independent Claude agent. It was a fresh general-purpose subagent, read-only, with no access to this
  author's conclusions beyond the document under review.
- **Date:** 2026-12-15.
- **Scope given to the reviewer:**
  - (a) `DDPO_VS_NFT.md` §1 (code map) and §2 (objectives as implemented, gradients, units, side-by-side table),
    checked against `tnft/objective.py`, `tnft/ddpo.py`, `tnft/credit.py`, `tnft/generator.py`, `scripts/train.py`,
    `gcca_experiment/.../policy.py` and `rollout.yaml`;
  - (b) §5.1–5.4 (AdamW effective step).
- **Instruction:** read the code and write down the objectives *before* opening the document; derive the AdamW claims
  independently; small numpy checks allowed; no file writes.
- **Not in scope:** REAL-DATA inputs (gradient norms, parameter count, SNR), §3–§4 and §6–§8, the spec, and real_check.py.

## Verdict (verbatim)

> VERDICT: PASS WITH MINOR ISSUES. Every file:line citation and every core equation in §1, §2 and §5 checks out against the code and my own derivation. The problems are imprecise wording in §2.4 and §5.4, one claim in §5.4(iv) that is wrong about how Adam works, and a few notation nits.
>
> (a) transcription
> My own reading, done before opening the doc:
> - NFT, per (sample, t): ℓ = (C/β)·avg_e[w·l⁺ + (1−w)·l⁻] + λ·avg_e(v−v_ref)². The denominators d± are detached, computed in fp64 and clamped at ≥1e-5. Each call is backpropagated as ℓ/(G·J), followed by 1 clip, 1 AdamW step and 1 EMA update.
> - DDPO, per (sample, k): L = max(−Aρ, −A·clip(ρ)) + β_KL·avg_e(μ−μ_ref)²/(2σ²), where ρ = exp(per-element mean log-ratio). Each record is backpropagated as L/(G·J). Each of the 2 passes does zero_grad, clip and step.
> - The doc matches this on every point.
> 1. §1 code map: all citations OK. I checked each one: train.py 57, 420-421, 623, 629, 631, 636, 662-673, 678-684, 687-705, 708-710, 720-721; ddpo.py 27, 35-43, 62, 65-176, 85, 89-107, 110, 155-158, 166, 173; credit.py 53-60, 62-63, 121-126; generator.py 27, 60-69, 71-81, 84-96; objective.py 9-38; policy.py 79-83, 91-92, 286-315, 324-331, 376-425, 513-517; rollout.yaml:9 (noise_level 0.7); train10.py:165-171.
>    - Torch defaults confirmed in the installed torch 2.7.1: betas (0.9, 0.999), eps 1e-8, decoupled `param.mul_(1−lr·wd)`, eps added to √v̂ after bias correction.
>    - N = F·64 is OK: a real 30-s log has latent_shape [1,750,64]. The 10-s shape [1,250,64] comes only from TRAINING_PREP.
>    - w ∈ [0.327, 0.673] is OK: |a| ≤ √3 at G = 4, so neither the clamp nor the ±5 clip ever binds.
> 2. §1 old-policy row, "d = min(0.5, 0.001·update)": NIT. The code passes update+1, where update is the 0-based loop index (train.py:710), so the formula is right only if "update" is 1-based. "No EMA (train.py:684)": line 684 is just decay=None; the line that actually skips update_old is the guard at train.py:707.
> 3. §2.1, transcription of objective.py:24-36 and the averaging over G·J: OK.
>    - x̂± − x0 = t(u − v±) and d± = t·m±: OK.
>    - The expansion ℓ = (t/m)[Cβδ² − 2C(2w−1)δh] + λ·dev + const: OK, exact when m⁺ = m⁻. The doc states that condition; numpy error 9e-16.
>    - 2w−1 = a/C: OK (credit.py:122,126, unclamped at G = 4).
>    - Completed square and target v_old + (a/(Cβ))·h: OK.
> 4. §2.1 gradient: the general ∂ℓ/∂v and the δ=0 form −(2ta/m)·avg[h∇v] + 2λ·avg[(v−v_ref)∇v] are OK. Finite differences match to 5e-10. Independence of C and β at δ = 0 is OK.
> 5. §2.2 transition (μ, σ = s√|dt|, s at t = 1 using t_1, c_k = 1.245 or 1): OK.
>    - Δlog π = −w_k·δ·ξ − κ_k·δ², w_k = c_k√|dt|/s_k, κ_k = c_k²|dt|/(2s_k²), w_k² = 2κ_k: OK (numpy error 5e-15).
>    - kl = κ_k·avg(v−v_ref)²: OK and algebraically exact (rel. error 4e-16), since x_k and σ are shared.
>    - Per-element mean ratio with the 1/(F·C) factor, the PPO max/clip form, the pass-1 abort at |Δ̄| > ε/2, backprop as /(G·J), and 2×(clip + step): all OK.
>    - Grid constants: w_k ∈ [0.0286, 1.761] (ratio 61.6) and 0.04·κ_k ∈ [1.63e-5, 0.0620]: OK.
>    - NIT: in "(F·C)" the letter C means channels (64), but §1 defines C = adv_clip = 5. Should read F·64 = N.
> 6. §2.2 "At pass 1, ξ is exactly the rollout noise": slightly overstated. It is exact only up to the bf16 gap between rollout and recompute. The code's own comment (ddpo.py:59-62) measures that gap at about 1e-4 per element and allows up to 1e-2.
> 7. §2.2 gradient ρ·A·w_k·avg[ξ∇v]: OK at pass 1 only. At pass 2, ξ should be replaced by ξ + w_k·δ. The doc says this in its closing parenthetical, so this is OK.
> 8. §2.3: "ddpo_reference_transition_kl = mean over records" is OK but incomplete. Records come from both passes (ddpo.py:110,147,166), and each is evaluated at the parameters before that pass's step. The logged KL never sees the post-update θ and averages pre-step-1 and pre-step-2 values. This should be stated before the KL is used as a deviation metric. Same network with CFG off at guidance 1: OK (policy.py:284,302-304; train10.py:89 enforces guidance 1).
> 9. §2.4, "Σ_i A_i = 0, so there is no net proximal term": UNCLEAR, as worded it is wrong. The quadratic term is Σ_i A_i Σ_{k∈J_i} κ_k·avg δ². Each sample draws its own timesteps, and κ_k spans about 3800×. So Σ A_i = 0 does not cancel the term; it leaves an indefinite quadratic of random sign. Better wording: "no consistently positive proximal term". The other table entries are OK.
> 10. Nothing material is missing from either transcription. The parity check, the advantage clamp, the per-pass zero_grad (ddpo.py:111, implied) and the masked averaging are all covered or harmless.
>
> (b) AdamW
> 1. §5 update rule θ(1−ηλ_wd) − η·m̂/(√v̂+ε): OK. It matches the torch source, including decoupled decay scaled by lr.
> 2. §5.1, u₁ = g₁/(|g₁|+ε): OK. "Only LoRA-B gets gradient at step 1": OK, since B = 0 makes ∂/∂A = 0. But "every coordinate with g ≠ 0 moves by η" ignores ε. Coordinates with |g| ≈ ε move about η/2. The "Therefore" bullet "equal η gives equal step-1 displacement" contradicts the doc's own §5.2: DDPO coordinates at 14–20ε move 5–7% less already at step 1, and small-gradient coordinates move much less. Minor inconsistency.
> 3. §5.2, u(c·g; ε) = u(g; ε/c): OK, but only if c is constant over the whole Adam history; a clip factor that changes from step to step breaks it. Damping √v̂/(√v̂+ε) ≈ 1 − ε/r_g: OK to first order.
>    - Arithmetic checks: 277ε gives 0.36%; 14ε gives 6.7%; 20ε gives 4.8%.
>    - Caveat: r_g is taken as the across-coordinate RMS (gn/√P) at one step. By Jensen, the mean of ε/r_g over coordinates is larger, so 5–7% is a lower bound.
> 4. §5.3: Var m = σ²(1−β1)/(1+β1), RMS(u) ∈ [0.229, 1], E[u] = μ/√(μ²+σ²), displacement² ≈ η²(n²·SNR + n)/(1+SNR), and both regimes: all OK.
>    - Monte Carlo with i.i.d. Gaussian g matches within 2% at n = 320 and 3000. At n = 160 with pure noise it is +5%, an excess caused by the bias-corrected early steps.
>    - The justification is imprecise. For n = 160–320, 1−β2ⁿ is only 0.15–0.27, so bias corrections are not ≈ 1. v̂ averages roughly all n past steps, not about 1000. The results still hold because v̂ is unbiased under stationarity.
>    - Assumptions the doc does not state: (μ, σ) constant over the run, which fails early because A's gradient grows from 0 together with B; and ε negligible, which is off by about 5–7% for DDPO.
> 5. §5.4(i), "√2× to 2×": OK as a long-run statement in the noise regime. Simulation gives 1.40, 1.68 and 1.95 at correlation 0, 0.5 and 1 (predicted √(2(1+ρ))); the drift regime gives 2×. Literally, a single update moves about 2 steps, because consecutive Adam steps share 90% of m.
> 6. §5.4(iv), "a partly clipped update still has full step length; only a fully clipped one shrinks it": WRONG mechanism.
>    - Adam divides by the running √v̂ (≈ all past steps here), not by the current gradient. A transient step with its gradient scaled by (1−f) gives |u| ≈ 1 − 0.1·f. Simulation: 0.95 at f = 0.5 and 0.90 at f = 1.
>    - Sustained pass-2 reductions shrink the mean step. In simulation at SNR 1: −5% for a 50% cut and −22% for a 90% cut.
>    - Correct statement: clipping shortens steps in proportion to the clipped share of the momentum. The effect is weak, not zero.
>    - Also, "√v decays ×0.9995" holds for raw v. √v̂ decays about ×0.994–0.998 per zero-gradient step at n = 100–320. The qualitative conclusion stands.
> 7. §5.4(v), L = d·δ_step/(1−d): OK. It is the fixed point of ℓ = d(ℓ + δ), using the decay convention old ← d·old + (1−d)·θ (generator.py:95). d = 0.16 gives 0.19 and d = 0.5 gives 1. Approximations: quasi-static d (it ramps 0.001 per update, fine) and steady drift. For uncorrelated random steps the RMS lag would be d/√(1−d²) (0.16 and 0.58 at the same d), but Adam momentum makes steady drift a reasonable local model.
> 8. Omissions in §5 (minor): AdamW state is shared across DDPO's 2 passes, so momentum and bias-correction horizons last half as many updates as NFT's; weight decay is applied 2× per update (about η·0.01 per step, negligible).
>
> 未驗證
> - All REAL-DATA inputs: gn values, P = 5,505,024, the 17×/20× gaps, NFT SNR 0.005–0.079, and the "41% of coordinates move by η" figure. These come from real_check / STABILITY files outside my scope.
> - The cross-references to ESTIMATORS.md §6.2/§6.3, STABILITY.md §5 and TRAINING_PREP.md §3 beyond the latent shape.
> - Whether the finished runs actually used ddpo_10s.json / nft_10s.json (I did not inspect the logs).
> - bf16 numerical effects on the identities in practice. No GPU or training was run.

## Author's response: what was changed in `DDPO_VS_NFT.md` (and propagated)

| reviewer item | assessment | change |
|---|---|---|
| (a)2 EMA index / no-EMA line | real (nit) | §1 table: d = min(0.5, 0.001·(update+1)), with a 0-based loop index; the no-EMA guard is cited as `train.py:707` (`decay = None` at `:684`) |
| (a)5 "F·C" notation | real (nit) | §2.2: Δ̄ = (…)/(F·64) = (…)/N, noting that the code's C is the channel count |
| (a)6 "exactly the rollout noise" | real (overstated) | §2.2: "equals the rollout noise up to the bf16 rollout/recompute gap (≈ 1e-4 per element, ≤ 1e-2 enforced, `ddpo.py:59-62, 104-107`)" |
| (a)8 logged KL from both passes, pre-step | real (incomplete) | §2.3 now states that the logged KL averages pre-step-1 and pre-step-2 values and lags the saved adapter by one step. Spec §5 got the same note |
| (a)9 "Σ A = 0 ⇒ no net proximal term" | **real error** | §2.4: the quadratic is Σ_i A_i Σ_{k∈J_i} κ_k·avg δ². Per-sample timestep draws and the κ spread mean it does not cancel, leaving an indefinite random-sign quadratic. Reworded to "no consistently positive proximal term" |
| (b)2 step 1 ignores ε | real (inconsistency) | §5.1: "≈ η for \|g\| ≫ ε; ≈ η/2 at \|g\| ≈ ε". The "Therefore" bullet is qualified the same way |
| (b)3 constant c; Jensen | real | §5.2: scale invariance holds only for c constant over the Adam history; 5–7 % is now a lower bound (also in §0, §5.4(iii), REAL_CHECK §A and spec §3) |
| (b)4 imprecise justification and unstated assumptions | real | §5.3: bias-correction factors at n = 160–320 corrected; v̂ averages ≈ all n steps; unbiased under stationarity; constant (μ, σ) and negligible ε stated as assumptions; reviewer's Monte Carlo cited |
| (b)5 √2–2× wording | real (precision) | §5.4(i): √(2(1+ρ)) in the noise regime, 2× in drift, ≈ 2 steps within one update; reviewer's simulation cited |
| (b)6 clip and step length | **real error** | §5.4(iv) rewritten: Adam divides by the running √v̂, so clipping shortens steps roughly in proportion to the clipped share of the momentum (weak, not zero); reviewer's simulation numbers cited; √v̂ decay corrected to ≈ ×0.994–0.998 |
| (b)7 lag for random steps | addition | §5.4(v): RMS lag d/√(1−d²) for uncorrelated steps added |
| (b)8 shared Adam state, 2× weight decay | real omission | §5.4(i): added |

The conclusions of §5 do not change:
- lr is not comparable across the arms;
- gradient scale matters only through ε;
- what should be matched is common functional deviation and displacement.

The (b)6 correction weakens one sub-argument: the PPO clip now has a small, nonzero effect on step length. The overall
conclusion is unaffected.

The reviewer's 未驗證 items stay unverified by this check. The REAL-DATA inputs are reproducible from `real_check.py`
but were not independently re-derived.
