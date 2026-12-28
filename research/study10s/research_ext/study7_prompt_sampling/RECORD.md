# Study 7 — Prompt Sampling Strategy (research record)

Setting: ACE-Step 1.5 + LoRA, 10-s instrumental-only clips, whole-clip scalar reward, one prompt per update, G = 4
rollouts per prompt, group-normalised advantage, AdamW. Arms DiffusionNFT (A3) and DDPO (A1). Training prompt set =
the 1335 instrumental prompts of the private policy-train split (`study10s_instrumental_splits_v1`, hash-verified).
Everything here was done without the new team reward model (RM). Sections 10–11 are pending until it arrives.

Status date 2026-12-15. Compute: local CPU only (numpy; CLAP text encoder on CPU from the local cache, no downloads).
The school CPU cluster was unreachable during this work. The GPU lock was not taken.

Claim tags: [PROVEN] (derivation in §5 plus a passing test), [STANDARD RESULT + cite], [HYPOTHESIS], [SYNTHETIC],
[REAL-DATA old RM] (or Audiobox / CLAP), [NEGATIVE], [INCONCLUSIVE].

Files: `scripts/s7_lib.py` (sampling maths and taxonomy), `scripts/s7_prompt_data.py` (prompt statistics, embeddings,
clusters, A0 baseline), `scripts/s7_sim.py` (MC-1, MC-2, OFF-1, OFF-2), `scripts/s7_extra.py` (MC-3, MC-4),
`tests/test_s7.py`; results in `results/s7_prompt_stats.json`, `results/s7_sim_results.json`,
`results/s7_extra_results.json`. Private caches (embeddings and cluster labels row-aligned to the private split) are
kept in `_private_cache/` and are not outputs. Outputs contain aggregates only (no ids, no captions).

---

## 1. Research question

Which prompt-sampling rule should the training loop use: uniform, difficulty-based (hard-first or easy-first),
curriculum, uncertainty / variance-based, learning-progress, or diversity-aware (stratified)? Two concerns:

- **Unbiasedness and variance**: a non-uniform sampler changes the objective being optimised unless it is corrected by
  importance weights (IW); IW restores the target objective but costs variance (and interacts with AdamW).
- **Collapse**: an adaptive sampler can feed back on itself and concentrate updates on a few easy, high-reward prompts
  (or on the cluster where the reward is easiest to exploit).

Sub-questions answered before the new RM: How are the instrumental prompts distributed (classification, taxonomy
coverage, embedding clusters)? How reliable is a per-prompt difficulty estimate from one G = 4 group with the
evaluators we have? What does the IW price look like for realistic samplers? Which samplers collapse in a dynamics
model with a hackable cluster?

## 2. Literature review — known vs potentially novel

Verified by web search on 2026-12-15 unless marked [UNVERIFIED].

Known:
- Prioritised experience replay: sampling ∝ priority^α with importance-sampling correction weights (q/p)^β, β annealed
  to 1 (Schaul et al., ICLR 2016). The bias / variance trade-off of partial correction is standard there.
- Importance sampling of training examples by (an upper bound of) the per-example gradient norm, variance reduction
  (Katharopoulos & Fleuret, ICML 2018); optimal sampling distributions from smoothness / gradient-norm constants in
  stochastic optimisation (Zhao & Zhang, ICML 2015 — the optimum there is stated through per-example smoothness or
  gradient-norm bounds, not exactly the second moment used here). Needell et al. 2014 weighted SGD [UNVERIFIED].
- Curriculum learning (Bengio et al., ICML 2009 [UNVERIFIED]); automated curriculum by learning progress as a bandit
  signal (Graves et al., ICML 2017); teacher–student curriculum (Matiisen et al. 2017 [UNVERIFIED]); absolute learning
  progress with Gaussian mixtures, ALP-GMM (Portelas et al., CoRL 2019); self-paced learning (Kumar et al., NeurIPS
  2010 [UNVERIFIED]).
- RL for LLMs: DAPO's dynamic sampling drops prompts whose G rewards have zero spread (group-normalised advantage is
  zero for them) (Yu et al. 2025); variance-based curriculum for RL on LLMs, VCRL (arXiv 2509.19803).
- Stratified sampling variance decomposition (Cochran, Sampling Techniques [UNVERIFIED citation; the identity itself
  is elementary and tested here]); Spearman–Brown reliability of a mean of G measurements (standard psychometrics).
- Kish effective sample size 1/E_p[w²] for normalised weights (standard).

Potentially novel (to our knowledge, not verified as absent from the literature):
- (N1) The closed form 1 + χ²(uniform ‖ softmax(±z/T)) = mean(e^{z/T})·mean(e^{−z/T}), which shows hard-first and
  easy-first samplers at the same temperature pay exactly the same IW variance price (§5 P4). Elementary algebra;
  claimed only as a useful observation.
- (N2) The sign of the sampler feedback as the collapse mechanism: easy-first (σ = +1) is a positive-feedback loop
  whose absorbing state is the cluster where the proxy rises fastest (which is where hacking is fastest);
  hard-first (σ = −1) converges to p_k ∝ 1/a_k (§5 P6). Related intuitions exist in the curriculum literature; the
  two-arm mean-field statement with the reward-hacking reading is ours.
- (N3) The empirical finding for this project that, with the old RM on 10-s clips, one G = 4 group carries zero
  information about prompt difficulty (ICC ≈ 0), so difficulty / learning-progress samplers driven by the old RM
  would be driven by noise (§8).

## 3. Formulation

Prompts i = 1..N (N = 1335), target distribution q (uniform), per-prompt objective J_i(θ) = E[reward | prompt i],
target objective J_q = Σ_i q_i J_i. At update t a sampler draws i ~ p_t, runs G rollouts and forms a group gradient
g_i (unbiased for ∇J_i under assumption A2). Estimators:

- unweighted: ĝ = g_i, E[ĝ] = Σ_i p_i ∇J_i = ∇J_p;
- importance-weighted: ĝ = w_i g_i with w_i = q_i / p_i.

Samplers (all on cluster level in MC-2, see A4): uniform (p = q); stratified (equal mass per CLAP-text cluster);
hard-first p ∝ exp(−R̄/T); easy-first p ∝ exp(+R̄/T); curriculum (easy → hard, sign flips at T/2); variance-based
p ∝ √(EMA variance); learning-progress p ∝ |ΔR̄| EMA; LP with a 30 % uniform floor (diversity guard). R̄ = EMA of
observed group-mean reward per cluster.

Metrics: true gain (mean over the target distribution and worst cluster), proxy-minus-true gap (hacking),
fraction of updates on the hackable cluster, effective number of clusters sampled, IW price 1 + χ², Kish ESS fraction.

## 4. Assumptions

- A1 Prompts drawn independently per update from p_t.
- A2 *Reworded after the independent check.* Let h_i = E[g_i | prompt i] be the trainer's mean per-prompt update
  direction. With a group-normalised advantage h_i is not ∇J_i: mean-centring alone gives exactly ((G − 1)/G)∇J_i
  (a uniform scale, 0.75 for G = 4), but dividing by the same-sample popSD also changes the direction (reviewer's
  exact enumeration, softmax bandit, G = 4: cos(h_i, ∇J_i) 0.979–0.996, per-coordinate ratios 0.35–5.9). All of P1,
  P2 and P5 hold exactly with ∇J_i replaced by h_i; "∇J_q" below then means the q-weighted trainer field Σ q_i h_i,
  which is generally not the gradient of any objective. With an adaptive p_t, J_p is not a fixed objective either.
- A3 AdamW with β1 = 0.9, β2 = 0.999 normalises per coordinate; the stationary point of the averaged update is
  approximately the zero of the mean gradient when v̂ varies slowly (used in P5; approximation, not exact).
- A4 640 updates × 1 prompt < 1335 prompts: each prompt is drawn ≈ 0.48 times in expectation, so per-prompt adaptive
  statistics cannot be learned; adaptive samplers must operate on clusters.
- A5 Real-data numbers use the old RM, Audiobox Aesthetics (PQ, CE) and CLAP on the A0 10-s baseline pool
  (10 instrumental prompts × 16 clips). They describe the evaluators, not the new RM.

## 5. Derivations

**P1 IW unbiasedness [PROVEN; test_iw_unbiased_exact, test_iw_unbiased_monte_carlo, test_iw_biased_without_support,
test_iw_zero_support_and_clipping_bias].** E_{i∼p}[w_i g_i] = Σ_i p_i (q_i/p_i) E[g_i] = Σ_i q_i ∇J_i = ∇J_q,
provided p_i > 0 for every i with q_i ∇J_i ≠ 0 (sufficient; the exact condition is Σ_{i∈Z} q_i ∇J_i = 0 over the
zero-support set Z, i.e. cancellation is allowed — `iw_weights` enforces the stricter sufficient condition). If p_i = 0
on a set Z with Σ_{i∈Z} q_i ∇J_i ≠ 0, the estimator has bias −Σ_{i∈Z} q_i ∇J_i. The unweighted estimator has mean
∇J_p, i.e. bias Σ_i (p_i − q_i) ∇J_i (test_unweighted_bias_formula): it optimises a different objective, J_p, not a
noisy version of J_q. Weight clipping at w_max introduces bias (E − target) = −Σ_i q_i (1 − min(1, w_max/w_i)) ∇J_i
(*sign corrected after the independent check*; the pre-review text had the opposite sign).

**P2 Variance and optimal sampler [PROVEN; test_optimal_sampler_minimises_second_moment].**
E_p‖w g‖² = Σ_i q_i² m2_i / p_i with m2_i = E‖g_i‖², and Var = Σ_i q_i² m2_i / p_i − ‖∇J_q‖². By Cauchy–Schwarz,
(Σ_i q_i √m2_i)² = (Σ_i √p_i · q_i √m2_i / √p_i)² ≤ (Σ_i p_i)(Σ_i q_i² m2_i / p_i), with equality iff
p_i ∝ q_i √m2_i. So the variance-optimal sampler is p* ∝ q √m2 and the minimum second moment is (Σ q_i √m2_i)².
For q uniform the relative cut in the SECOND MOMENT over uniform is 1 − (mean √m2)² / mean m2 = Var(√m2)/E[m2]
(the relative cut in variance is larger, since ‖∇J_q‖² is subtracted from both); it is large only when the per-prompt
gradient second moments are very unequal. Practical note (independent check): with group-normalised advantages
Σ_j a_j² ≈ G for every non-degenerate group, so m2 is roughly equal across prompts and p* ≈ q (zero on degenerate,
zero-spread groups); a sampler ∝ √(reward variance) is therefore NOT the P2 optimum for this trainer.

**P3 IW price [STANDARD RESULT].** With g ≡ 1, E_p[w²] = Σ q²/p = 1 + χ²(q‖p); the Kish ESS fraction of a batch of
IW samples is 1 / (1 + χ²).

**P4 Symmetry of hard-first / easy-first [PROVEN; test_chi2_symmetry_identity].** q uniform over N items,
p_± = softmax(±z/T), Z_± = Σ_j e^{±z_j/T}. Then Σ_i q_i² / p_±,i = N^{-2} Σ_i Z_± e^{∓z_i/T} = N^{-2} Z_± Z_∓
= mean(e^{z/T}) · mean(e^{−z/T}). The value is the same for both signs. For z ≈ N(0, s²) it is ≈ exp(s²/T²).

**P5 IW under AdamW [STANDARD RESULT approximation (A3) + SYNTHETIC check].** If v̂ varies slowly, Adam's averaged
update is ≈ −lr · E[ĝ] / √v̂, whose zero is the zero of E[ĝ]: ∇J_q with IW, ∇J_p without. IW therefore keeps the
correct stationary point, but heavy weights inflate v̂ ≈ E[w² g²] for all coordinates and so shrink the effective
step everywhere (variance turns into slower progress rather than into noise). MC-3 checks the stationary point;
MC-2 shows the slow-down.

**P6 Feedback sign (two-cluster mean field) [PROVEN for this model; test_feedback_sign; MC-4].**
Clusters 0, 1 with proxy-gain rates a_0, a_1 (a includes any exploitable part of the reward). R̄_k grows at
η a_k p_k; sampler p_0 = 1/(1 + exp(−σ Δ/T)) with Δ = R̄_0 − R̄_1. Then dΔ/dt = η (a_0 p_0 − a_1 (1 − p_0)).
- σ = −1 (hard-first): p_0 is decreasing in Δ, so the right-hand side is decreasing in Δ and Δ converges to the
  unique zero, where a_0 p_0 = a_1 p_1, i.e. p_k ∝ 1/a_k. Updates are allocated away from the fast (possibly hacked)
  cluster.
- σ = +1 (easy-first): p_0 is increasing in Δ; the zero Δ* (where p_0 = a_1/(a_0 + a_1)) is unstable. If a_0 > a_1,
  then at Δ = 0, dΔ/dt = η (a_0 − a_1)/2 > 0 and Δ → ∞, p_0 → 1: the sampler locks onto the cluster whose proxy rises
  fastest. If that cluster is the hackable one, training concentrates on hacking.
MC-4 (a_hack = 2, a_honest = 1): easy-first p_hack = 0.9996 after 50 steps and 1.0 at 400; hard-first converges to
0.3333 = (1/2)/(1/2 + 1), matching p ∝ 1/a.

**P7 Stratification [STANDARD RESULT; test_stratified_variance_identity].** For a mean over clusters with weights
w_c, means μ_c and within-variances σ_c²: Var_SRS = (Σ w_c σ_c² + Σ w_c (μ_c − μ)²)/n and Var_strat,prop =
Σ w_c σ_c²/n. Stratification removes only the between-cluster share.

**P8 Reliability of a difficulty estimate [STANDARD RESULT, Spearman–Brown].** With intraclass correlation ρ of the
reward across prompts, the reliability of a single G-rollout group mean as a prompt-difficulty estimate is
Gρ / (1 + (G − 1)ρ). With ρ ≤ 0 it is 0. OFF-1 below reproduces this formula on real data (PQ: ρ = 0.172 → 0.454;
measured 0.454).

## 6. Predictions

Frozen in `PREDICTIONS_PREREG.md` (sha256 in `PREREG_HASH.txt`), written before any formal experiment.

## 7. Monte Carlo [SYNTHETIC]

**MC-1 exact vs Monte Carlo (N = 200 prompts, d = 16, 200 000 draws; `s7_sim_results.json → mc1`).**

| sampler | unweighted bias exact / MC | IW bias MC (SE) | 1+χ² | ESS frac | max w | IW var exact / MC |
|---|---|---|---|---|---|---|
| uniform | 0 / 0.009 | 0.009 (0.009) | 1.00 | 1.00 | 1.0 | 16.79 / 16.79 |
| hard T=0.5 | 0.410 / 0.410 | 0.032 (0.042) | 40.0 | 0.025 | 2241 | 679 / 349 |
| easy T=0.5 | 0.512 / 0.515 | 0.053 (0.051) | 40.0 | 0.025 | 1262 | 673 / 526 |
| variance-prop | 0.072 / 0.076 | 0.011 (0.010) | 1.22 | 0.82 | 3.6 | 20.2 / 20.2 |
| stratified | 0.007 / 0.011 | 0.010 (0.009) | 1.02 | 0.98 | 1.24 | 17.2 / 17.2 |
| optimal p∝q√m2 | 0.006 / 0.013 | 0.010 (0.009) | 1.001 | 0.999 | 1.02 | 16.78 / 16.77 |
| hard T=0.5 + 20 % uniform | 0.328 / 0.325 | 0.012 (0.016) | 2.88 | 0.35 | 4.99 | 48.4 / 48.8 |

Reading: unweighted bias matches the exact formula; IW bias is within Monte Carlo error (P1). Hard and easy at the
same temperature have identical 1 + χ² (P4). Under the strongly tempered samplers the MC variance is far below the
exact variance (349 vs 679): the weight distribution is heavy-tailed and 200 000 draws under-sample the rare
large-weight prompts — the practical IW variance is erratic, not just large. The optimal sampler barely improves on
uniform here (16.78 vs 16.79) because the synthetic m2_i are not very unequal (P2). A 20 % uniform floor caps the
weights at 5 and recovers ESS 35 %.

**MC-2 cluster-level training dynamics (real k = 8 CLAP cluster sizes [259, 231, 200, 166, 157, 137, 104, 81];
20 replicates; T = 640 updates, G = 4; one cluster is hackable (proxy rises without true gain, and hacking slightly
damages true quality globally); the hackable cluster is chosen at random per replicate; scenarios: hack_easy
(hackable cluster is also the easiest), hack_not_easy, no_hack).** Paired differences vs uniform (mean, 95 % CI over
replicates), `s7_sim_results.json → mc2_paired_vs_uniform`:

| sampler (no IW) | hack_easy Δtrue mean | Δworst cluster | Δ(proxy − true) | no_hack Δtrue mean | Δworst |
|---|---|---|---|---|---|
| stratified | −0.022 [−0.065, 0.018] | +0.044 [−0.012, 0.096] | −0.048 [−0.11, 0.02] | −0.018 [−0.023, −0.014] | +0.047 [0.021, 0.072] |
| hard-first | **+0.133 [0.096, 0.168]** | +0.174 [0.110, 0.241] | −0.396 [−0.51, −0.28] | −0.063 [−0.075, −0.052] | +0.038 [0.003, 0.076] |
| easy-first | **−1.913 [−1.973, −1.861]** | −1.772 | +2.65 [2.25, 3.01] | −0.194 [−0.217, −0.174] | −0.130 |
| curriculum | −0.713 [−0.768, −0.663] | −0.613 | +0.98 | −0.032 [−0.042, −0.023] | +0.066 [0.045, 0.087] |
| variance | −0.024 [−0.073, 0.020] | +0.033 | −0.044 | −0.017 [−0.021, −0.013] | +0.040 [0.011, 0.067] |
| learning progress | −0.028 [−0.065, 0.007] | +0.036 | −0.039 | −0.021 [−0.027, −0.016] | +0.047 [0.025, 0.069] |
| LP + 30 % floor | −0.020 [−0.059, 0.015] | +0.041 | −0.047 | −0.019 [−0.024, −0.014] | +0.042 [0.018, 0.066] |

Further: easy-first put 96.7 % of updates on the hackable cluster in hack_easy (uniform 12.2 %), effective number of
clusters sampled 1.23 of 8. In hack_not_easy hard-first still helps (+0.100 [0.058, 0.138]) and easy-first still hurts
(−0.971 [−1.336, −0.616]). With IW plus the Adam-normalised variant (weights clipped at 5): easy-first damage shrinks
(hack_easy −0.734 [−0.820, −0.646]) but does not vanish (the sampler still spends its updates on the hackable
cluster; IW cannot undo where the updates go); curriculum becomes neutral (−0.011 [−0.038, 0.016]); hard-first loses
most of its mean benefit (+0.032 [−0.006, 0.067]); and with no hack every IW variant is worse than its unweighted
version in mean gain (hard-first −0.146 [−0.158, −0.135]) — the slow-down predicted by P5. Learning-progress ≈
uniform in every scenario: at G = 4 the per-cluster progress signal is dominated by noise.

**MC-3 Adam with / without IW on a 4-prompt quadratic (`s7_extra_results.json → mc3`, 10 seeds, 20 000 steps).**
Target minimiser (J_q) 0.5; sampler p = [0.55, 0.25, 0.15, 0.05] has J_p minimiser 0.6. Without IW the Adam iterate
sits at 0.601 (lr 1e-2) / 0.605 (lr 1e-3) = J_p minimiser; with IW at 0.506 / 0.515 (SD 0.047 / 0.030) = J_q
minimiser, i.e. IW keeps the correct stationary point under Adam (P5), at higher iterate noise (SD 0.047 vs 0.026
at lr 1e-2). Mixing 30 % uniform: 0.563 / 0.570 without IW, 0.488 / 0.502 with IW.

**MC-4 feedback sign:** see P6 (easy-first locks onto the fast cluster, hard-first converges to p ∝ 1/a).

## 8. Real-data offline analysis

**Prompt classification and splits [REAL-DATA, prompt text; aggregates].** Policy-train 2663 prompts: 1328 require
voice, 1335 instrumental (50.1 %); 151 instrumental prompts contain a negated vocal mention ("no vocals"-type).
Gradient-eval 240 → 100 instrumental (20 dev panel + 80 dev screen). All three split hashes reproduce
(`split_hash_checks` all true). Caption length (words) train: mean 42.8, median 40, q95 74; dev100 mean 46.4.

**Keyword taxonomy (v1, whole-word regex; `s7_lib.TAXONOMY`) on the 1335 training prompts.** Share with at least one
hit: genre 60.2 %, instrument 90.7 %, mood 59.0 %, tempo 20.8 %, recording-quality 43.9 %, voice words 11.2 % (mostly
negations, which the upstream instrumental filter already handled). Genre counts (17 categories): cinematic/game 250,
classical 151, electronic/dance 111, ambient/chill 89, world/traditional 84, country/folk 77, jazz 62, rock 59, pop
36, blues 35, R&B/soul/funk 31, latin 30, gospel/religious 25, metal/punk 23, hip-hop 16, marching/military 10,
reggae/ska 7; effective number of genres 11.9 of 17. Instruments (12): drums/percussion 498, bass 337, guitar 331,
piano/keys 272, woodwind/reed 268, strings 255, brass 197, synth 165, plucked-world 84, orchestra 84, mallet/bells 75,
turntable/samples 23; effective number 9.8 of 12. Recording quality: 422 prompts (31.6 %) describe low quality, 209
live recordings, 23 explicitly high quality. Implication: uniform sampling over prompts already gives broad genre
coverage; rare genres (reggae/ska 7, marching 10, hip-hop 16) get ≈ 3–8 draws in 640 updates.

**Embeddings and clusters [REAL-DATA; CLAP text encoder `laion/clap-htsat-unfused`, CPU].** Nearest-neighbour cosine
median 0.90; 5.5 % of prompts have a near-duplicate at cos ≥ 0.95; mean pairwise cos 0.41. k-means silhouette ≈ 0.18
for every k in {4, 6, 8, 10, 12, 16, 24}: the prompt set has weak cluster structure, so clusters are a coverage
device, not natural categories. k = 8 sizes [259, 231, 200, 166, 157, 137, 104, 81] (effective number 7.53); the
100 dev prompts differ from train in cluster distribution by TV 0.242.

**Baseline performance distribution (A0 10-s pool; 10 instrumental prompts × 16 clips).** Intraclass correlation
across prompts: old RM −0.024 (between-prompt SD 0.126 vs mean within-prompt SD 0.618), Audiobox PQ 0.172, CE 0.133,
CLAP 0.326, MuQ 0.376. Within-prompt Spearman old RM vs PQ: mean 0.545 (no prompt negative), vs CE 0.699, vs CLAP 0.304
(2 of 10 negative). All 20 prompts (with vocal prompts): old RM ICC 0.054. [REAL-DATA old RM] The old RM ranks clips
within a prompt reasonably but does not separate prompts: prompt "difficulty" under the old RM is not measurable.

**OFF-1 split-half reliability of one G = 4 group (4000 resamples).** Spearman between prompt means from 4 clips and
from the other 12: old RM −0.10 (reliability 0.0; probability that the hardest prompt is identified 0.0065 vs chance
0.10) [REAL-DATA old RM, NEGATIVE]; PQ 0.645 (reliability 0.454), CE 0.549 (0.380), CLAP 0.794 (0.659). The
Spearman–Brown prediction from the ICCs (0.454, 0.380, 0.659) matches (P8).

**OFF-2 IW price of tempered samplers built from the real A0 prompt means.** ESS fraction ≈ 0.80 at T = 2, ≈ 0.43 at
T = 1, ≈ 0.05–0.06 at T = 0.5, ≈ 0.0002–0.0004 at T = 0.25, identical for hard and easy at each T (P4), for old RM,
PQ and CE alike.

## 9. GPU design (minimal, after the new RM arrives)

Stage 0 (no training, CPU or < 1 GPU-hour): score the A0 10-s pool with the new RM; compute its ICC and the OFF-1
split-half reliability of one G = 4 group. Gate G7-0: if that reliability is < 0.3, difficulty-, variance- and
learning-progress samplers are dropped (their signal would be noise) and only uniform vs stratified is trained.

Stage 1 (NFT arm A3, 640 updates, matched seeds, 3 seeds per cell): uniform; stratified over the k = 8 CLAP-text
clusters (unweighted — the bias is Σ (p − q)∇J and KL(p ‖ q) = 0.064 for the k = 8 sizes); hard-first at cluster level with a
30 % uniform floor, unweighted (only if G7-0 passes). Primary metric: held-out dev-panel true-proxy scores (new RM,
Audiobox PQ / CE, CLAP) — mean and worst k = 8 cluster; collapse monitor: effective number of clusters sampled,
share of updates on the top cluster, proxy-minus-Audiobox gap. DDPO arm A1: uniform vs stratified only, if budget
allows. Never touch files named frozen_candidate_list.

## 10. Formal validation

Pending: needs the new RM.

## 11. Theory vs experiment

Pending: needs the new RM (and the Stage 0/1 runs of §9).

## 12. Conclusions and negative results (pre-RM)

1. IW is unbiased iff the sampler covers the support of q·∇J; without IW a non-uniform sampler optimises a different
   objective J_p [PROVEN]. Under AdamW, IW keeps the correct stationary point but slows progress through v̂ inflation
   [STANDARD RESULT approx + SYNTHETIC].
2. Hard-first and easy-first at the same temperature pay the same IW price; at T = 0.5 on real A0 prompt means the
   ESS fraction is ≈ 5 % [PROVEN + REAL-DATA].
3. Easy-first and easy→hard curriculum are collapse-prone: positive feedback concentrates updates on the cluster whose
   proxy rises fastest, which is the hackable one when it exists (MC-2: −1.91 true gain, 96.7 % of updates on the
   hackable cluster) [PROVEN in the two-arm model + SYNTHETIC]. Do not use them without a hard floor.
4. Hard-first helps only when a hackable cluster exists and costs mean gain otherwise (no_hack −0.063); stratified,
   variance and LP samplers are within ±0.03 of uniform in mean gain and slightly improve the worst cluster (+0.04 to
   +0.07 in no_hack) [SYNTHETIC].
5. [NEGATIVE, REAL-DATA old RM] With the old RM, one G = 4 group carries no information about prompt difficulty
   (ICC −0.024, split-half reliability 0). Any difficulty / LP sampler driven by the old RM would be noise-driven.
   PQ, CE and CLAP have reliability 0.38–0.66.
6. [NEGATIVE] Learning-progress sampling ≈ uniform at G = 4 in every simulated scenario; per-prompt adaptivity is
   impossible with 640 updates for 1335 prompts.
7. Recommendation before the new RM: uniform or cluster-stratified (unweighted) as the default; treat difficulty-based
   sampling as an experiment gated on the new RM's measured reliability [HYPOTHESIS until §10].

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
