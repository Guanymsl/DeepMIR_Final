# Study 5 — Reward Uncertainty (research record)

Setting: ACE-Step 1.5 + LoRA, 10-s instrumental clips, whole-clip scalar reward, G = 4 rollouts per prompt,
group-normalised advantage a = (R − mean)/(popSD + 1e-4) clamped at ±5, AdamW. Arms DiffusionNFT (A3) and DDPO (A1).
The new team reward model (RM) has not been delivered; nothing here assumes it will have an ensemble, dropout or
calibration. Real-data work uses the **old RM** (frozen MERT features + MLP head with Dropout 0.3; checkpoint
`rm_head.pt`, sha256 prefix cd81ecea) as a reference only.

Status 2026-12-15. Local CPU only (numpy / torch CPU, HF offline, no downloads). The school CPU cluster was
unreachable. The GPU lock was not taken. Sections 10–11 are pending until the new RM arrives.

Tags: [PROVEN], [STANDARD RESULT + cite], [HYPOTHESIS], [SYNTHETIC], [REAL-DATA old RM], [NEGATIVE], [INCONCLUSIVE].

Files: `scripts/s5_lib.py` (transforms, exact best-of-n, KL tilt, random-feature proxy RMs), `scripts/s5_synthetic.py`
(S5-A, S5-B, S5-C), `scripts/s5_mcdropout_oldrm.py` (MC-dropout scoring of the A0 pool with the unmodified old-RM
scorer), `scripts/s5_real_oldrm.py` (R1–R3), `scripts/s5_rhoW_oldrm.py` (within-group σ̂ variation),
`tests/test_s5.py`; results `results/s5_synthetic_results.json`, `results/s5_real_oldrm_results.json`,
`results/s5_rhoW_oldrm.json`. The per-clip MC-dropout cache (row-aligned to the private baseline table, no ids)
is in `_private_cache/` and is not an output.

---

## 1. Research question

Should the training reward use the RM's scalar output as is, or an uncertainty-aware version: ensemble mean,
MC-dropout or bootstrap uncertainty, a confidence-aware reward (lower confidence bound r̂ − kσ̂, variance penalty,
worst-case over members, Bayesian shrinkage), or an uncertainty-aware advantage (down-weighting low-confidence
samples)? When does a k·σ penalty help, what bias does it introduce, and which of these can be implemented for
whatever architecture the new RM turns out to have?

## 2. Literature review — known vs potentially novel

Verified by web search on 2026-12-15 unless marked [UNVERIFIED].

Known:
- Reward-model overoptimisation follows a rise-then-fall curve in the optimisation pressure; for best-of-n,
  KL(BoN ‖ base) = log n − (n − 1)/n (Gao, Schulman & Hilton, ICML 2023).
- Reward-model ensembles with worst-case (WCO) or uncertainty-weighted (UWO, mean − λ·variance) objectives reduce
  overoptimisation (Coste et al., ICLR 2024). Ensembles help but do not eliminate reward hacking, because members
  share errors — "Helping or Herding?" (Eisenstein et al., arXiv 2312.09244).
- Heavy-tailed reward error can make KL regularisation insufficient: catastrophic Goodhart (Kwa et al., NeurIPS 2024).
- Uncertainty estimators: MC dropout as approximate Bayesian inference (Gal & Ghahramani, ICML 2016); deep ensembles
  (Lakshminarayanan et al., NeurIPS 2017); Bayesian reward models with Laplace-LoRA (Yang et al., arXiv 2402.13210).
  Dropout as an adaptive L2 penalty for linear models (Wager et al. 2013) [UNVERIFIED].
- Diffusion-model alignment: reward overoptimisation in diffusion fine-tuning, TDPO-R (Zhang et al., ICML 2024);
  conservative fine-tuning that penalises out-of-support generations, BRAID (Uehara et al., NeurIPS 2024); KL-
  regularised diffusion RL, DPOK (Fan et al., NeurIPS 2023).
- A survey-style "unifying lens" on reward uncertainty (arXiv 2606.09073) was found but its content was not checked
  [UNVERIFIED].

Potentially novel (to our knowledge; not verified as absent):
- (N1) With a group-normalised advantage, any uncertainty penalty that is constant within the G-group is annihilated
  exactly, and a common down-weighting factor is undone by Adam's scale invariance; only the within-group variation
  of σ̂ can act (§5 T1, T6). For the old RM, the within-prompt SD of the MC-dropout σ̂ is only 0.017 × the
  within-prompt SD of the score (ρ_W), so it has no effect (§8).
- (N2) Two different "right" k for an LCB under a Gaussian model: the k that removes the selection bias,
  k_bias = σ(r̂ − μ0)/(τ² + σ²), and the k that reproduces the Bayes ranking locally, k_rank = 2 k_bias; at the
  best-of-n winner both grow with optimisation pressure in proportion to e_n = E[max of n standard normals]
  (≈ √(2 ln n) only as n → ∞) (§5 T3, T3b).
- (N3) A local criterion for when a penalty helps under KL-tilted optimisation: d/dk E_{π_k}[r] = −Cov_{π_k}(r, σ̂)/β
  (exponential-family identity; elementary, possibly known in other contexts).

## 3. Formulation

Candidates x with true reward r(x), proxy r̂(x) (single RM or ensemble mean) and uncertainty σ̂(x). Transforms:
LCB r̂ − kσ̂; UWO r̂ − λσ̂²; WCO min_m r̂_m; Bayesian shrinkage m(r̂, σ̂) = μ0 + w(r̂ − μ0), w = τ²/(τ² + σ̂²);
confidence-aware advantage a_j · w_j. Optimisers studied: best-of-n over a pool (exact formula), KL tilt
π_β ∝ exp(score/β) over a pool, and a policy-gradient loop with G = 4 group-normalised advantage and Adam. Outcome:
true reward of what the optimiser selects / converges to, peak vs final (overoptimisation).

## 4. Assumptions

- A1 Gaussian model for the theory: r ~ N(μ0, τ²), r̂ | r ~ N(r, σ²) with σ known per candidate (T2, T3).
- A2 Ensemble members r̂_m = r + b + e_m: b shared by all members, e_m independent (T4).
- A3 Group-normalised advantage and AdamW as in the trainer (T1, T6).
- A4 Real data: "truth" proxies are Audiobox Aesthetics PQ / CE and CLAP on the A0 10-s baseline pool
  (10 instrumental prompts × 16 clips, within-prompt z-scores). They are evaluators, not ground truth; human labels
  were not available.

## 5. Derivations

**T1 Group-normalisation invariance [PROVEN; test_group_invariance_constant_sigma].** If σ̂_j = s for all j in a
group, (r̂_j − ks) − mean_j(r̂ − ks) = r̂_j − mean(r̂) and the SD is unchanged, so the advantage is identical for every
k. In general the penalty acts only through σ̂_j − mean_group(σ̂).

**T2 Bayes selection [PROVEN; test_posterior_shrink_matches_regression, test_bayes_selection_beats_lcb].** Under A1,
E[r | r̂, σ] = μ0 + τ²/(τ² + σ²)(r̂ − μ0), with posterior variance τ²σ²/(τ² + σ²). For picking one candidate,
E[r_selected | data] = m(r̂_selected, σ_selected), so argmax m maximises the expected true reward pointwise in the data;
no LCB with any k can do better on average.

**T3 Penalty bias [PROVEN; test_winners_curse_bias_and_matched_k].** Unconditionally E[r̂ − kσ − r] = −kσ: the LCB
is always pessimistic by kσ. Conditionally on the observed r̂ (which is what selection conditions on),
E[r̂ − r | r̂, σ] = (1 − w)(r̂ − μ0) = σ²(r̂ − μ0)/(τ² + σ²) (the winner's curse grows linearly in how extreme r̂ is),
so E[r̂ − kσ − r | r̂, σ] = σ²(r̂ − μ0)/(τ² + σ²) − kσ, which vanishes iff k = k_bias(r̂, σ) = σ(r̂ − μ0)/(τ² + σ²).
The conditional formula holds exactly at the best-of-n winner, because selection depends only on the data
(independent check: MC bias 0.2287 vs predicted 0.2303 at σ 0.5, n 4). *Corrected after the independent check:* with
homoscedastic σ the winner's r̂ − μ0 has mean √(τ² + σ²)·e_n with e_n = E[max of n standard normals] = 1.03, 1.77,
2.34, 3.04, 3.63 for n = 4, 16, 64, 512, 4096, so E[k_bias at the winner] = σ e_n/√(τ² + σ²). The earlier text used
the asymptotic √(2 ln n) (1.67, 2.36, 2.88, 3.53, 4.08), which overstates k_bias by 61 % / 33 % / 23 % at n = 4 / 16 /
64; growth like √(2 ln n) holds only as n → ∞. A fixed k is therefore mis-calibrated (too pessimistic at low pressure,
too lenient at high pressure) as a SCORE; with homoscedastic σ it never changes WHICH candidate is selected.
In a heteroscedastic pool k_bias and k_rank depend on (r̂, σ), so no single k is matched everywhere; winners tend to
have larger σ (reviewer MC: winner mean σ 0.84 / 1.10 vs pool 0.80 at n = 4 / 64), so the required k grows faster than
in the homoscedastic case.

**T3b Ranking-matched k [PROVEN; test_rank_matched_k_is_twice_bias_matched_k].** Iso-curves of m(r̂, σ) satisfy
dr̂/dσ = 2σ(r̂ − μ0)/(τ² + σ²); iso-curves of r̂ − kσ have slope k. The LCB that ranks like the Bayes rule near
(r̂, σ) therefore has k_rank = 2 k_bias. This is a local slope only (it is negative for r̂ < μ0, where the Bayes rule
prefers MORE uncertain candidates).

**T4 Shared errors are invisible [PROVEN, trivial].** Under A2 the member spread estimates Var(e) only; b enters
every member and the ensemble mean equally, so no transform of (members) can remove it. If Var(b) dominates, σ̂ is
uninformative about the actual error.

**T5 Local criterion under KL tilt [PROVEN; test_dE_dk_tilt_finite_difference].** For π_k ∝ exp((r̂ − kσ̂)/β) over a
pool, d/dk E_{π_k}[r] = −Cov_{π_k}(r, σ̂)/β. A small penalty helps iff, under the currently tilted distribution,
uncertainty is negatively correlated with true reward (high-σ̂ candidates are worse). If σ̂ grows with quality
(e.g. the RM is less certain about unusual but good outputs), the penalty hurts.

**T6 Adam scale invariance [PROVEN up to ε; test_adam_scale_invariance].** m_t/√v_t is invariant to multiplying all
gradients by c > 0, so a confidence weight that is common to an update has no effect; only relative weights inside
an update matter, and with G = 4 those are re-standardised by T1's group normalisation.

**BoN exactness [PROVEN; test_bon_exact_vs_bruteforce, test_bon_without_replacement_enumeration,
test_kl_bon_numeric].** E[truth of the best of n draws with replacement] = Σ_j ((j/N)^n − ((j−1)/N)^n) t_(j) over the
score-sorted pool; without replacement the weights are C(j−1, n−1)/C(N, n).

## 6. Predictions

Frozen in `PREDICTIONS_PREREG.md` (sha256 in `PREREG_HASH.txt`), written before any formal experiment.

## 7. Monte Carlo [SYNTHETIC]

**S5-A Gaussian pools (N = 200 000 candidates, M = 5 members, 10 replicates; exact best-of-n).** True r ~ N(0, 1).
Scenarios: A1 informative (independent member noise, lognormal heteroscedastic SD around 0.6); A2 shared error
dominant (shared lognormal error around 0.8 plus member noise 0.3); A3 heavy-tailed shared error (0.3 × Student-t,
df = 2); A4 σ tracks quality (member SD 0.6·e^{0.6 r}). σ̂ = member SD; "oracle shrink" uses the true error
variance (an upper bound on what σ buys; undefined for A3). True reward of the selected candidate:

| method | A1 n=16 | n=64 | n=512 | n=4096 | A2 n=4096 | A3 peak (n) / n=4096 | A4 n=4096 |
|---|---|---|---|---|---|---|---|
| single member | 1.21 | 1.23 | 0.85 | 0.60 | 0.44 | 1.07 (32) / 0.29 | 2.95 |
| ensemble mean | 1.60 | 2.01 | 2.16 | 1.59 | 0.45 | 1.40 (32) / 0.27 | 3.07 |
| WCO (min) | 1.59 | 2.14 | 2.79 | 3.24 | 0.44 | 1.44 (64) / 0.27 | 2.50 |
| UWO λ = 1 | 1.60 | 2.16 | 2.84 | 3.38 | 0.45 | 1.46 (64) / 0.27 | 2.19 |
| shrink (estimated) | 1.65 | 2.19 | 2.82 | 3.33 | 0.45 | 1.45 (32) / 0.27 | 2.34 |
| LCB k = 0.5 | 1.65 | 2.17 | 2.68 | 2.72 | 0.44 | 1.45 (32) / 0.27 | 2.83 |
| LCB k = 1 | 1.62 | 2.17 | 2.80 | 3.21 | 0.44 | 1.45 (64) / 0.27 | 2.58 |
| LCB k = 2 | 1.51 | 2.08 | 2.76 | 3.33 | 0.44 | 1.43 (64) / 0.27 | 2.19 |
| LCB k = 4 | 1.30 | 1.88 | 2.59 | 3.19 | 0.44 | 1.38 (64) / 0.28 | 1.70 |
| oracle shrink | 1.67 | 2.23 | 2.91 | 3.50 | 3.13 | – | 1.81 |

95 % CIs at n = 4096 are ±0.01 to ±0.08 (A3 up to ±0.09). Best LCB k (grid 0–4, median over replicates) in A1 rises with
n: 0.25 (n = 4, 8), 0.5 (16–64), 1.0 (128–512), 1.5 (1024, 4096), as T3 predicts. A rough homoscedastic T3b estimate
in member-SD units with the median member SD (σ_e = 0.6/√5 the error SD of the mean; k ≈ 2σ_e e_n / (√5 √(1 + σ_e²)))
gives ≈ 0.24, 0.54, 0.84 at n = 4, 64, 4096: close at small n, under-predicting at large n where the winners have
larger σ [HYPOTHESIS-level quantitative agreement]. (The pre-review version of this estimate used √(2 ln n) and gave
0.39, 0.67, 0.94.) Spearman(σ̂, |error|): A1 0.50, A2 0.002, A3 0.21, A4 0.43. In A2 every ensemble-based method equals the
single model (T4); in A3 every method collapses at large n (catastrophic-Goodhart regime); in A4 every penalty hurts
and the best k is 0 at every n ≥ 2 (T5), and the oracle shrinkage is the worst method (its Gaussian prior is
mis-specified when σ depends on r).

**S5-B learned proxy RMs (4-d world, nonlinear true reward, 150 noisy training labels, random-feature ridge
read-out; 20 replicates; best-of-n over a 400 000 pool).** Uncertainty from a seed ensemble (8 feature draws),
bootstrap ensemble (8 resamples) and MC dropout (p = 0.2, T = 32). σ̂ calibrated on held-out data (factor c: seed
ensemble 1.91, bootstrap 1.49, MC dropout 1.66). True reward of the selection, peak over n and at n = 4096 (95 % CI),
paired difference vs the single model at n = 4096:

| method | peak | n = 4096 | Δ vs single at 4096 |
|---|---|---|---|
| single | 1.46 [1.40, 1.51] | 1.10 [0.84, 1.31] | – |
| seed-ens mean | 1.53 | 1.32 [1.14, 1.48] | +0.23 [0.05, 0.43] |
| seed-ens LCB k = 1 / 2 | 1.59 / 1.62 | 1.53 / 1.60 | +0.44 [0.23, 0.68] / +0.50 [0.27, 0.78] |
| seed-ens shrink (cal.) | 1.64 [1.58, 1.70] | 1.62 [1.56, 1.69] | +0.53 [0.29, 0.81] |
| seed-ens WCO | 1.62 | 1.58 | +0.49 [0.26, 0.76] |
| bootstrap mean | 1.47 | 1.13 | +0.03 [−0.09, 0.18] |
| bootstrap LCB k = 2 | 1.51 | 1.45 | +0.35 [0.16, 0.56] |
| bootstrap shrink (cal.) | 1.53 | 1.49 | +0.39 [0.20, 0.60] |
| MC-dropout mean | 1.47 | 1.31 | +0.21 [−0.03, 0.48] |
| MC-dropout LCB k = 2 | 1.54 | 1.52 | +0.43 [0.20, 0.70] |
| MC-dropout shrink (cal.) | 1.57 [1.52, 1.62] | 1.57 [1.52, 1.62] | +0.47 [0.23, 0.75] |

Spearman(σ̂, |error|) overall / in the top 1 % by score: seed ensemble 0.35 / 0.27, bootstrap 0.33 / 0.30, MC
dropout 0.40 / 0.32. In this world all three uncertainty sources are informative, and penalties or shrinkage remove
most of the overoptimisation (peak − n4096: single 0.36, shrink 0.00–0.04); the gain at the peak itself is small
(+0.07 to +0.18). KL tilt gives the same picture (single: true 1.14 at KL 2.0, falling to 0.96 at KL 4.7; seed-ens
shrink 1.42 at KL 3.3).

**S5-C training loop (Gaussian policy over the S5-B world, G = 4 group-normalised advantage, Adam lr 0.05, policy SD
0.3, 800 updates, 20 replicates, proxy = seed ensemble).** Final true reward (95 % CI) and paired difference vs
single: single 1.26 [1.03, 1.40] (peak 1.45, overopt 0.19); ensemble mean 1.27 (+0.006 [−0.024, 0.028]); LCB k = 1
1.39 (+0.13 [−0.004, 0.37]); LCB k = 2 1.39 (+0.13 [−0.014, 0.39]); shrink 1.40 (+0.13 [−0.011, 0.40]); confidence
down-weighted advantage 1.25 (−0.015 [−0.068, 0.024]). Penalties cut the overoptimisation (0.07–0.08 vs 0.19) and the
drift from the start (1.22–1.26 vs 1.40) but the final-reward gain is [INCONCLUSIVE] at 20 replicates (CIs touch 0;
the benefit comes from a minority of replicates that drift far). Advantage down-weighting has no effect [NEGATIVE],
as T1 + T6 predict.

## 8. Real-data offline analysis [REAL-DATA old RM]

**MC-dropout scoring.** All 320 A0 clips (20 prompts × 16) scored with the unmodified old-RM scorer: deterministic
pass plus 64 passes with the head's dropout active (MERT features computed once). Sanity: deterministic output vs
the logged score max |Δ| 0.0035, median 0.0003. Instrumental subset (160 clips): MC SD median 0.066 (q10–q90 0.057–
0.083) = 0.107 × the within-prompt RM SD; Spearman(SD, RM) −0.62; Spearman(MC mean, deterministic) 0.9997.
Within-group variation ratio ρ_W = SD_within(σ̂)/SD_within(r̂): mean over the 10 prompts 0.0166 (range 0.013–0.023);
over random G = 4 subgroups median 0.016, q90 0.032 (all 20 prompts: 0.0156) (`results/s5_rhoW_oldrm.json`). By T1
this is the only part of σ̂ a penalty can act through.

**R1 Does σ̂ flag RM error?** Within-prompt z-scores; error = |z_RM − z_truth|. Alignment of the old RM with the truth
proxies (within-prompt Spearman): CE 0.75, CU 0.66, PC 0.56, PQ 0.55, CLAP 0.27, MuQ 0.04.

| truth | U = cross-family disagreement: ρ(U, error) (perm. p), partial given RM | U = MC-dropout SD: ρ (p), partial |
|---|---|---|
| PQ | 0.106 (0.19), 0.099 | 0.230 (0.0025), 0.044 |
| CE | 0.138 (0.084) | 0.027 |
| CLAP | 0.13 (0.083) | 0.034 |

(Disagreement = |z_RM − z_CLAP| for Audiobox truths and |z_RM − z_Audiobox mean| for the CLAP truth.) The MC SD's
correlation with PQ error is explained by its correlation with the RM score itself (partial 0.044). Error vs PQ by RM
quartile (low → high): 1.05, 0.69, 0.72, 0.56 — largest for the lowest-scored clips; no top-tail Goodhart in the
untrained base pool. All 20 prompts: disagreement vs PQ error ρ 0.187 (p 0.0005, partial 0.164).

Offline best-of-n per prompt (without replacement; n = 16 = all clips): mean truth z of the selected clip.

| scorer | PQ n=4 / n=16 | CE n=16 | CLAP n=16 |
|---|---|---|---|
| RM | 0.570 / 1.037 | 1.081 | 0.206 |
| RM − 1·z(disagree) | 0.414 / 0.697 | 0.791 | 0.360 |
| RM − 2·z(disagree) | 0.330 / 0.531 | 0.662 | 0.576 |
| RM − 1·MC-SD (RM-z units) | 0.566 / 1.037 | 1.081 | 0.206 |
| RM − 5·MC-SD | 0.563 / 1.037 | 1.081 | 0.206 |
| RM − 20·MC-SD | 0.548 / 0.969 | 1.105 | 0.613 |
| oracle (truth) | 0.890 / 1.257 | 1.335 | 1.776 |

Disagreement penalties hurt PQ selection (k = 1: −0.34 [−0.65, −0.09] across prompts, 1 prompt better / 7 worse;
k = 2: −0.51) and CE (k = 2: −0.42) [NEGATIVE]; they help CLAP selection (+0.15, +0.37), but CLAP is one of the
signals in the disagreement, so that gain is partly circular and not significant. The MC-dropout LCB never changes
the argmax for k ≤ 5 in any of the 10 prompts (k = 10 changes 1, k = 20 changes 2): the top-2 RM gaps are 0.01–0.46
while the SD differences are ≈ 0.01 (T1 in practice) [NEGATIVE].

**R2 Test-time-augmentation spread (16 exploratory clips; mild probes: white / pink noise at 30 / 20 dB SNR, 60-Hz hum,
±6 dB gain, 8-kHz low-pass).** TTA SD median 0.61 clean-SD units; Spearman(TTA SD, |error vs PQ|) −0.385, CI
[−0.81, 0.19] [INCONCLUSIVE]; Spearman(TTA SD, loop-exploit gain) −0.015 (loop gain mean 1.70 clean-SD units). TTA
spread does not predict which clips the old RM over-scores.

**R3 Trained policies vs A3 (26 panel cells, 30-s-trained policies; descriptive).** Spearman of ΔRM with ΔPQ 0.06,
ΔCE 0.28, ΔCLAP −0.43; 19 % of cells raise RM while lowering PQ; mean ΔPQ for A6 −0.236 with ΔRM −0.04. RM gains
transfer weakly to the truth proxies after training, which is the regime uncertainty penalties target, but the old
RM provides no usable σ̂ to test them.

**Implementability by RM architecture** (what the new RM might be; nothing assumed):

| possible RM form | seed / bootstrap ensemble | MC dropout | last-layer Laplace | TTA spread | cross-evaluator disagreement | calibrated shrinkage |
|---|---|---|---|---|---|---|
| frozen encoder + small head (like the old RM) | yes, cheap (retrain M heads on cached features) | only if the head has dropout and the adapter allows train mode for dropout (the current adapter asserts eval) | yes (head weights + training features) | yes | yes | yes, with held-out labels |
| fine-tuned encoder (end-to-end) | costly (M full models); LoRA ensembles possible | if dropout exists | last layer only | yes | yes | yes |
| pairwise Bradley–Terry scorer | as above (scalar outputs) | as above | as above | yes | yes | temperature on pair probabilities |
| multi-head / multi-attribute RM | heads measure different things — head disagreement is not error | as above | as above | yes | partly built in | per head |
| black-box / API scorer | no | no | no | yes (only option inside the RM) | yes | only marginal (conformal), which is constant within a group (T1: no effect) |

Whatever is used, the deciding quantity for training is the within-group variation of σ̂ relative to the within-group
spread of r̂ (T1), ρ_W; for the old RM's MC dropout ρ_W = 0.017.

## 9. GPU design (minimal, after the new RM arrives)

Stage 0 (no training; CPU or < 1 GPU-hour): score the A0 10-s pool with the new RM; build the cheapest σ̂ its
architecture allows (table above; head ensemble on cached features if possible, otherwise TTA); measure (i) the ratio
within-group SD(σ̂) / within-group SD(r̂), (ii) partial Spearman(σ̂, |error|) given r̂ against Audiobox PQ / CE (and
human labels if any), (iii) offline best-of-n with r̂ − kσ̂ and calibrated shrinkage. Gate G5-0: uncertainty-aware
training proceeds only if ratio (i) ≥ 0.05 and partial ρ (ii) ≥ 0.1 with permutation p < 0.05; otherwise record the
null and stop.

Stage 1 (only if G5-0 passes; NFT arm A3, 640 updates, 2 seeds, matched seeds): scalar reward vs calibrated
shrinkage reward (no free k; τ² and the calibration factor from Stage 0). Outcome: held-out Audiobox / CLAP /
listening scores and the proxy-minus-evaluator gap over training. DDPO only if Stage 1 shows an effect.

## 10. Formal validation

Pending: needs the new RM.

## 11. Theory vs experiment

Pending: needs the new RM (and the Stage 0/1 runs of §9).

## 12. Conclusions and negative results (pre-RM)

1. With group-normalised advantages, uncertainty acts only through its within-group variation; uniform
   confidence down-weighting is undone by Adam [PROVEN]; in the PG simulation it has no effect [NEGATIVE, SYNTHETIC].
2. An LCB is biased by −kσ unconditionally; the bias it should correct (winner's curse) grows with optimisation
   pressure, so the right k grows with n (∝ E[max of n normals] in the homoscedastic case; √(2 ln n) only
   asymptotically), and the ranking-matched k is locally twice the bias-matched k [PROVEN under the Gaussian model;
   corrected after the independent check]. Calibrated Bayesian shrinkage avoids choosing k and was the best or tied-best non-oracle
   method in S5-A1 and S5-B [SYNTHETIC].
3. Penalties help only when σ̂ tracks the actual error and is not positively related to true quality (T5); with
   shared errors (A2) ensembles add nothing, with heavy-tailed shared errors (A3) everything collapses, and when σ
   grows with quality (A4) penalties hurt [SYNTHETIC].
4. [NEGATIVE, REAL-DATA old RM] MC-dropout σ̂ of the old RM is nearly constant within a prompt and does not change any
   best-of-16 selection for k ≤ 5; its correlation with error is explained by the score itself.
5. [NEGATIVE, REAL-DATA] Cross-evaluator disagreement as a penalty lowers the PQ / CE quality of the selected clips.
6. [INCONCLUSIVE] TTA spread as an error signal (16 clips); final-reward gain of penalties in the PG loop (CIs touch 0).
7. Recommendation before the new RM: keep the scalar reward; decide on uncertainty-aware training only after the
   Stage 0 measurement of §9 [HYPOTHESIS until §10].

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
